import json
from datetime import datetime

import plotly.graph_objects as go
import polars as pl

from scripts.eda.bronze import BRONZE_META_FILE, part_metadata, provenance, scan
from scripts.eda.figures import figure_dir, save_figure
from scripts.utils.paths import DataPaths


def test_save_figure_writes_under_the_layer_and_notebook(tmp_path):
    paths = DataPaths(tmp_path)
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1]))

    written = save_figure(fig, paths, "bronze", "01_nb", "line", formats=("html",))

    expected = tmp_path / "figures" / "bronze" / "01_nb" / "line.html"
    assert written == [expected]
    assert expected.read_text().count("cdn.plot.ly") >= 1
    assert figure_dir(paths, "bronze", "01_nb") == expected.parent


def _write_source(paths: DataPaths, source: str) -> None:
    folder = paths.bronze / source
    folder.mkdir(parents=True)
    pl.DataFrame({"a": [1, 2], "b": ["x", "y"]}).write_parquet(
        folder / "part-00000.parquet"
    )
    meta = {
        "rows": 2,
        "fingerprint": "abc",
        "built_at_utc": "2026-11-26T00:00:00+00:00",
        "git_commit": "deadbeef",
        "spec": {"ignored": True},
        "parts": [
            {
                "part": "part-00000.parquet",
                "rows": 2,
                "duplicate_key_rows": 1,
                "time_start": "2021-10-01T00:00:00",
                "time_end": "2021-10-31T23:30:00",
            }
        ],
    }
    (folder / BRONZE_META_FILE).write_text(json.dumps(meta))


def test_scan_reads_only_the_requested_columns(tmp_path):
    paths = DataPaths(tmp_path)
    _write_source(paths, "src")

    assert scan(paths, "src", ["b"]).collect().columns == ["b"]


def test_provenance_reports_the_build_of_each_source(tmp_path):
    paths = DataPaths(tmp_path)
    _write_source(paths, "src")

    table = provenance(paths, ["src"])

    assert table.columns == [
        "source",
        "rows",
        "fingerprint",
        "built_at_utc",
        "git_commit",
    ]
    assert table.row(0) == ("src", 2, "abc", "2026-11-26T00:00:00+00:00", "deadbeef")


def test_part_metadata_reads_per_part_counts_and_times(tmp_path):
    paths = DataPaths(tmp_path)
    _write_source(paths, "src")

    parts = part_metadata(paths, "src")

    assert parts["duplicate_key_rows"].to_list() == [1]
    assert parts["time_start"][0] == datetime(2021, 10, 1)


def test_part_metadata_reads_utc_times(tmp_path):
    folder = tmp_path / "bronze" / "utc"
    folder.mkdir(parents=True)
    part = {"part": "p", "rows": 1, "time_start": "2021-10-01T00:00:00+00:00"}
    part["time_end"] = "2021-10-01T23:00:00+00:00"
    (folder / BRONZE_META_FILE).write_text(json.dumps({"parts": [part]}))

    row = part_metadata(DataPaths(tmp_path), "utc").row(0, named=True)

    assert row["time_start"] == datetime(2021, 10, 1)
    assert row["time_end"] == datetime(2021, 10, 1, 23)
