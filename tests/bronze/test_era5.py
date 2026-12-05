"""ERA5 reader and bronze build, on small NetCDFs shaped like the CDS ones."""

import json
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import h5netcdf
import h5py
import numpy as np
import polars as pl
import pytest

from scripts.bronze.build import META_FILENAME, build_bronze, unclaimed_raw_files
from scripts.bronze.raw_formats import era5
from scripts.bronze.readers import Era5FormatError, Era5Grid, Era5Reader
from scripts.bronze.specs import SourceSpec
from scripts.utils.paths import DataPaths

GRID = Era5Grid(north=0, west=-46, south=-0.25, east=-45.5, step=0.25)  # 2 x 3
HOURS = 30 * 24  # September
SHAPE = (HOURS, 2, 3)
START = int(datetime(2026, 9, 1, tzinfo=UTC).timestamp())
MONTH = "era5_toy_2026_09"

KEYS = ("valid_time", "latitude", "longitude")
SPEC = SourceSpec(
    name="era5_toy",
    patterns=("era5_toy_????_??.zip",),
    companions=("era5_toy_????_??_i10fg.nc",),
    reader=Era5Reader(
        grid=GRID, members=("instant", "accum"), supplement_suffix="_i10fg.nc"
    ),
    schema={
        "valid_time": pl.Datetime("ms", "UTC"),
        "latitude": pl.Float64,
        "longitude": pl.Float64,
        "u100": pl.Float32,
        "i10fg": pl.Float32,
        "tp": pl.Float32,
        "expver_instant": pl.String,
        "expver_accum": pl.String,
        "expver_supplement": pl.String,
    },
    sort_keys=KEYS,
    unique_keys=KEYS,
    time_column="valid_time",
)

# Distinct per (time, lat, lon), so a transposed or shifted value is caught.
VALUES = np.arange(np.prod(SHAPE), dtype=np.float32).reshape(SHAPE)


def write_netcdf(
    path: Path,
    variables: dict[str, np.ndarray],
    *,
    times: np.ndarray | None = None,
    longitudes: np.ndarray = GRID.longitudes,
    units: dict[str, str] | None = None,
    level: float | None = None,
    expver: str = "0001",
) -> Path:
    times = START + 3600 * np.arange(HOURS) if times is None else times
    units = {**era5.UNITS, **(units or {})}
    path.parent.mkdir(parents=True, exist_ok=True)
    with h5netcdf.File(path, "w") as file:
        coordinates = {
            "valid_time": times,
            "latitude": GRID.latitudes,
            "longitude": longitudes,
        }
        if level is not None:
            coordinates["pressure_level"] = np.array([level])
        for name, values in coordinates.items():
            file.dimensions[name] = len(values)
            file.create_variable(name, (name,), data=values)
        file["valid_time"].attrs["units"] = era5.TIME_UNITS
        if level is not None:
            file["pressure_level"].attrs["units"] = "hPa"

        file.create_variable("number", (), data=np.int64(0))
        file.create_variable(
            "expver",
            ("valid_time",),
            data=np.array([expver] * len(times), dtype=object),
            dtype=h5py.string_dtype(),
        )
        dims = tuple(coordinates)
        dims = (dims[0], *dims[3:], *dims[1:3])
        for name, values in variables.items():
            shape = tuple(file.dimensions[d].size for d in dims)
            file.create_variable(name, dims, data=values.reshape(shape))
            file[name].attrs["units"] = units[name]
    return path


def write_month(folder: Path, instant: dict, accum: dict, **options) -> Path:
    members = {"instant": instant, "accum": accum}
    folder.mkdir(parents=True, exist_ok=True)
    archive_path = folder / f"{MONTH}.zip"
    with zipfile.ZipFile(archive_path, "w") as archive:
        for role, variables in members.items():
            member = write_netcdf(folder / "tmp" / role, variables, **options)
            archive.write(member, era5.MEMBERS[role])
            member.unlink()
    (folder / "tmp").rmdir()
    return archive_path


@pytest.fixture
def paths(tmp_path: Path) -> DataPaths:
    return DataPaths(tmp_path)


def folder_of(paths: DataPaths) -> Path:
    return paths.raw / SPEC.name


def read_bronze(paths: DataPaths) -> pl.DataFrame:
    return pl.read_parquet(paths.bronze / SPEC.name / "*.parquet")


def at(frame: pl.DataFrame, hour: int, latitude: float, longitude: float) -> dict:
    instant = datetime.fromtimestamp(START + 3600 * hour, tz=UTC)
    return frame.row(
        by_predicate=(pl.col("valid_time") == instant)
        & (pl.col("latitude") == latitude)
        & (pl.col("longitude") == longitude),
        named=True,
    )


def test_values_keep_their_time_and_place(paths):
    write_month(folder_of(paths), {"u100": VALUES, "i10fg": VALUES}, {"tp": -VALUES})
    build_bronze(SPEC, paths)
    frame = read_bronze(paths)

    assert frame.height == np.prod(SHAPE)
    assert frame.select(KEYS).equals(frame.select(KEYS).sort(KEYS))
    row = at(frame, hour=5, latitude=-0.25, longitude=-45.5)
    assert row["u100"] == VALUES[5, 1, 2]
    assert row["expver_supplement"] is None


def test_times_are_utc_and_accumulations_are_not_shifted(paths):
    write_month(folder_of(paths), {"u100": VALUES, "i10fg": VALUES}, {"tp": VALUES})
    build_bronze(SPEC, paths)
    frame = read_bronze(paths)

    assert frame["valid_time"].dtype == pl.Datetime("ms", "UTC")
    assert frame["valid_time"].min() == datetime(2026, 9, 1, 0, tzinfo=UTC)
    assert frame["valid_time"].max() == datetime(2026, 9, 30, 23, tzinfo=UTC)
    # The label stays the END of the accumulation hour; silver handles availability.
    assert at(frame, 1, 0.0, -46.0)["tp"] == VALUES[1, 0, 0]


def test_supplement_is_merged_hashed_and_claimed(paths):
    folder = folder_of(paths)
    write_month(folder, {"u100": VALUES}, {"tp": VALUES})
    supplement = folder / f"{MONTH}_i10fg.nc"
    write_netcdf(supplement, {"i10fg": VALUES}, expver="0005")

    build_bronze(SPEC, paths)
    row = at(read_bronze(paths), 2, 0.0, -45.75)
    assert (row["i10fg"], row["expver_supplement"]) == (VALUES[2, 0, 1], "0005")
    meta = json.loads((paths.bronze / SPEC.name / META_FILENAME).read_text())
    assert list(meta["parts"][0]["side_files"]) == [supplement.name]
    assert unclaimed_raw_files([SPEC], paths.raw) == {}

    assert build_bronze(SPEC, paths).status == "skipped"
    write_netcdf(supplement, {"i10fg": VALUES + 1}, expver="0005")
    assert build_bronze(SPEC, paths).status == "built"


def test_plain_netcdf_with_a_pressure_level(tmp_path):
    path = write_netcdf(tmp_path / f"{MONTH}.nc", {"u": VALUES}, level=850.0)
    frame = next(Era5Reader(grid=GRID).scan(path)).collect()

    assert frame.columns == [*KEYS, "pressure_level", "u", "expver_instant"]
    assert frame["pressure_level"].unique().to_list() == [850.0]
    assert np.array_equal(frame["u"].to_numpy(), VALUES.ravel())


def test_nan_is_kept(tmp_path):
    values = VALUES.copy()
    values[0, 0, 0] = np.nan
    path = write_netcdf(tmp_path / f"{MONTH}.nc", {"u100": values})
    frame = next(Era5Reader(grid=GRID).scan(path)).collect()

    assert frame["u100"].is_nan().sum() == 1
    assert frame["u100"].null_count() == 0


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"times": START + 3600 * np.arange(HOURS - 1)}, "every hour"),
        ({"times": START + 3600 * np.arange(1, HOURS + 1)}, "every hour"),
        ({"longitudes": GRID.longitudes + 0.25}, "longitude differs"),
        ({"units": {"u100": "km h**-1"}}, "units"),
    ],
)
def test_wrong_file_fails(tmp_path, options, message):
    hours = len(options.get("times", range(HOURS)))
    path = write_netcdf(tmp_path / f"{MONTH}.nc", {"u100": VALUES[:hours]}, **options)
    with pytest.raises(Era5FormatError, match=message):
        next(Era5Reader(grid=GRID).scan(path))


def test_variable_supplied_twice_fails(tmp_path):
    path = write_month(tmp_path, {"u100": VALUES, "i10fg": VALUES}, {"tp": VALUES})
    write_netcdf(tmp_path / f"{MONTH}_i10fg.nc", {"i10fg": VALUES})
    with pytest.raises(Era5FormatError, match="two files supply"):
        next(SPEC.reader.scan(path))


def test_supplement_on_another_grid_fails(tmp_path):
    path = write_month(tmp_path, {"u100": VALUES}, {"tp": VALUES})
    write_netcdf(
        tmp_path / f"{MONTH}_i10fg.nc",
        {"i10fg": VALUES},
        longitudes=GRID.longitudes + 0.25,
    )
    with pytest.raises(Era5FormatError, match="longitude differs"):
        next(SPEC.reader.scan(path))
