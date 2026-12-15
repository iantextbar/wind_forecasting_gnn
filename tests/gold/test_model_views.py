"""S7: each covered model's inputs can be built from ``GoldStore`` alone.

These are sketches of the loader's adapters, not the adapters: they show that gold
holds everything each row of the plan's model table needs, in shapes that follow by
indexing and arithmetic. Windows, scalers, fill values and tensor order are choices
made here, never in gold.
"""

from __future__ import annotations

import numpy as np
import polars as pl
import pytest

from scripts.edges.geometry import alignment, wind_from_direction
from scripts.gold.store import GoldStore, GoldWriter
from scripts.silver.time import TIME_DTYPE, local_start

N = 3
LOOKBACK, HORIZON = 4, 2
FEATURES = (
    "capacity_factor",
    "capacity_mw",
    "share_present",
    "limited_share",
    "limited_share_cnf",
    "limited_share_ene",
    "limited_share_rel",
    "exists",
)


def origins(store: GoldStore) -> np.ndarray:
    """Origins whose window and targets stay inside the training split."""
    part = store.split("train")
    return np.arange(part.start + LOOKBACK - 1, part.stop - HORIZON)


def features(store: GoldStore) -> np.ndarray:
    """``[T, N, F]``: scaled on the training range's finite values, then 0-filled."""
    stacked = np.stack(
        [store.array(f"inputs/{name}").astype(np.float32) for name in FEATURES],
        axis=-1,
    )
    train = stacked[store.split("train")]
    mean = np.nanmean(train, axis=(0, 1))
    std = np.nanstd(train, axis=(0, 1))

    return np.nan_to_num((stacked - mean) / np.where(std > 0, std, 1))


def windows(store: GoldStore, x: np.ndarray) -> np.ndarray:
    """``[B, L, N, F]``."""
    return x[origins(store)[:, None] + np.arange(1 - LOOKBACK, 1)]


def targets(store: GoldStore, name: str) -> tuple[np.ndarray, np.ndarray]:
    """``[B, H, N]`` targets and their mask."""
    at = origins(store)[:, None] + np.arange(1, HORIZON + 1)
    y = store.array(f"targets/{name}")[at]

    return np.nan_to_num(y), np.isfinite(y)


def distance_kernel(store: GoldStore) -> np.ndarray:
    """``[N, N]`` Gaussian kernel of distance, [dst, src]."""
    distance = store.array("static/distance_km")

    return np.exp(-((distance / distance[distance > 0].std()) ** 2))


def wind(store: GoldStore) -> tuple[np.ndarray, np.ndarray]:
    return store.array("weather/u100"), store.array("weather/v100")


def prevailing_from(store: GoldStore) -> np.ndarray:
    """``[N]`` degrees: SIGEL's, else ERA5's mean direction over training."""
    u, v = wind(store)
    part = store.split("train")
    mean_u, mean_v = np.nanmean(u[part], axis=0), np.nanmean(v[part], axis=0)
    stand_in = np.degrees(np.arctan2(-mean_u, -mean_v)) % 360
    known = store.nodes["prevailing_from_deg"].to_numpy()

    return np.where(np.isnan(known), stand_in, known)


def bearing_parts(store: GoldStore) -> tuple[np.ndarray, np.ndarray]:
    bearing = np.radians(store.array("static/bearing_deg"))

    return np.sin(bearing), np.cos(bearing)


def calendar_keys(time: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Brasília month and hour of day, at the start of each labelled hour."""
    labels = pl.Series(time.astype("datetime64[us]")).cast(TIME_DTYPE)
    start = local_start(labels)

    return start.dt.month().to_numpy(), start.dt.hour().to_numpy()


# A group that starts late has no value in some month-hours of the short series.
@pytest.mark.filterwarnings("ignore:Mean of empty slice")
def test_persistence_climatology_and_ar(store):
    capacity_factor = store.array("inputs/capacity_factor")
    part = store.split("train")
    month, hour = calendar_keys(store.time[part])

    persistence = capacity_factor[origins(store)]
    climatology = {
        key: np.nanmean(capacity_factor[part][(month == key[0]) & (hour == key[1])], 0)
        for key in set(zip(month.tolist(), hour.tolist(), strict=True))
    }
    lags = capacity_factor[origins(store)[:, None] - np.arange(LOOKBACK)]
    y, mask = targets(store, "measured")

    assert persistence.shape == (len(origins(store)), N)
    assert all(mean.shape == (N,) for mean in climatology.values())
    assert lags.shape == (len(origins(store)), LOOKBACK, N)
    assert y.shape == mask.shape == (len(origins(store)), HORIZON, N)
    assert mask.any() and not mask.all()


def test_no_graph_and_graph_network_tensors(store):
    batch = len(origins(store))
    x = windows(store, features(store))
    y, mask = targets(store, "training")

    assert x.shape == (batch, LOOKBACK, N, len(FEATURES))  # MLP, LSTM, DCRNN, AGCRN
    assert x.transpose(0, 3, 2, 1).shape == (batch, len(FEATURES), N, LOOKBACK)  # GWN
    assert np.isfinite(x).all()
    assert y.shape == mask.shape == (batch, HORIZON, N)


def test_distance_graphs(store):
    kernel = distance_kernel(store)

    assert kernel.shape == (N, N)
    np.testing.assert_allclose(kernel, kernel.T)
    np.testing.assert_array_equal(np.diag(kernel), 1)


def test_fixed_direction_edges(store):
    from_deg = prevailing_from(store)
    u, v = wind_from_direction(from_deg)
    mask = alignment(u, v, *bearing_parts(store)) >= np.cos(np.radians(45))
    np.fill_diagonal(mask, True)  # self-loops, D-005

    assert np.isfinite(from_deg).all()  # the null SIGEL direction got a stand-in
    assert mask.shape == (N, N)
    # Group 1 lies due east of group 0: wind from the east blows from 1 to 0.
    assert store.nodes["longitude"][1] > store.nodes["longitude"][0]
    east = wind_from_direction(np.full(N, 90.0))
    assert alignment(*east, *bearing_parts(store))[0, 1] == pytest.approx(1, abs=1e-3)


def test_hourly_era5_edges(store):
    u, v = wind(store)
    at = origins(store)
    cosine = alignment(u[at], v[at], *bearing_parts(store))
    distance = store.array("static/distance_km")
    along = distance * cosine
    across = distance * np.sqrt(np.clip(1 - cosine**2, 0, 1))
    speed = np.hypot(u[at], v[at])
    decay = np.exp(-np.abs(along) / (3.6 * speed[:, None, :] + 1))

    assert cosine.shape == along.shape == across.shape == (len(at), N, N)
    assert decay.shape == (len(at), N, N)
    assert np.isfinite(cosine[:, ~np.eye(N, dtype=bool)]).all()


def test_weather_features_lagged_era5_and_local_hour(store):
    u, v = wind(store)
    lag = 5
    lagged = np.full_like(u, np.nan)
    lagged[lag:] = u[:-lag]
    _, hour = calendar_keys(store.time)
    calendar = np.broadcast_to(
        np.stack([np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24)], -1)[
            :, None, :
        ],
        (len(store.time), N, 2),
    )
    x = np.concatenate(
        [features(store), np.stack([u, v, lagged], -1), calendar], axis=-1
    )

    assert windows(store, x).shape == (
        len(origins(store)),
        LOOKBACK,
        N,
        len(FEATURES) + 5,
    )
    assert hour[0] == 0  # the first label, 04:00 UTC, closes 00:00–01:00 in Brasília


def test_a_cell_array_lives_beside_the_others(store, tmp_path):
    """Weather nodes (ladder 7) add a cell axis without touching any array."""
    cells = 5
    writer = GoldWriter(tmp_path / "gold")
    writer.add_axis("time", store.time)
    writer.add_axis("node", store.nodes)
    writer.add_axis("cell", np.arange(cells))
    for key in ("weather/u100", "inputs/capacity_factor"):
        writer.add_array(
            key, store.array(key), axes=("time", "node"), unit="-", description=key
        )
    writer.add_array(
        "cells/u100",
        np.zeros((len(store.time), cells), dtype=np.float32),
        axes=("time", "cell"),
        unit="m/s",
        description="u on grid cells",
    )
    writer.finish(splits={"train": store.split("train")})
    mixed = GoldStore.open(tmp_path / "gold")
    mixed.verify()

    assert mixed.info("cells/u100")["axes"] == ["time", "cell"]
    assert mixed.array("cells/u100").shape == (len(store.time), cells)
    np.testing.assert_array_equal(
        mixed.array("weather/u100"), store.array("weather/u100")
    )
