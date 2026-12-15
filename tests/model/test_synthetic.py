"""Synthetic gold: a valid gold folder that holds the planted lead and the quirks."""

from __future__ import annotations

import numpy as np
import pytest

from scripts.gold.checks import check_invariants
from scripts.gold.store import GoldFormatError

LEAD_PAIRS = (("NE_A", "NE_B"), ("NE_B", "NE_C"), ("NE_C", "NE_D"), ("S_A", "S_B"))


def lagged_corr(series: np.ndarray, lead: int, follow: int, lag: int) -> float:
    """Correlation of ``series[t, lead]`` with ``series[t + lag, follow]``."""
    x, y = series[:-lag, lead], series[lag:, follow]
    both = np.isfinite(x) & np.isfinite(y)

    return float(np.corrcoef(x[both], y[both])[0, 1])


def test_passes_verify_and_gold_invariants(synthetic_store):
    synthetic_store.verify()
    check_invariants(synthetic_store)


def test_tampering_is_caught(make_gold):
    store = make_gold()
    path = store.root / "targets" / "training.npy"
    array = np.load(path)
    array[0, 0] = 0.5
    np.save(path, array)

    with pytest.raises(GoldFormatError, match="checksum"):
        store.verify()


@pytest.mark.parametrize(("upwind", "downwind"), LEAD_PAIRS)
def test_planted_lead_shows(synthetic_store, synthetic_spec, upwind, downwind):
    ids = synthetic_store.nodes["stable_group"].to_list()
    lag = round(synthetic_spec.lead_hours(upwind, downwind))
    output = synthetic_store.array("targets/training")
    a, b = ids.index(upwind), ids.index(downwind)

    forward = lagged_corr(output, a, b, lag)
    reverse = lagged_corr(output, b, a, lag)

    assert lag >= 1
    assert forward > reverse + 0.05


def test_wind_blows_from_upwind_to_downwind(synthetic_store):
    # Nordeste: easterly (u < 0), Sul: southerly (v > 0), on average.
    regions = synthetic_store.nodes["region"].to_numpy()
    u = synthetic_store.array("weather/u100").mean(axis=0)
    v = synthetic_store.array("weather/v100").mean(axis=0)

    assert (u[regions == "Nordeste"] < 0).all()
    assert (v[regions == "Sul"] > 0).all()


def test_holds_the_quirks(synthetic_store, synthetic_spec):
    ids = synthetic_store.nodes["stable_group"].to_list()
    cf = synthetic_store.array("inputs/capacity_factor")
    measured = synthetic_store.array("targets/measured")
    training = synthetic_store.array("targets/training")
    exists = synthetic_store.array("inputs/exists")
    capacity = synthetic_store.array("inputs/capacity_mw")
    limited = synthetic_store.array("inputs/limited_share")
    share = synthetic_store.array("inputs/share_present")
    nodes = {n.id: n for n in synthetic_spec.nodes}

    late = ids.index("NE_E")
    start = nodes["NE_E"].start_hour
    assert not exists[:start, late].any() and exists[start:, late].all()
    assert np.isnan(cf[:start, late]).all()

    gaps = np.isnan(cf) & exists
    assert gaps.any(axis=0).all(), "every node has NaN gaps after it starts"

    curtailed = limited > 0
    assert curtailed[:, ids.index("NE_C")].any()
    assert np.isnan(measured[curtailed]).all()
    assert np.isfinite(training[curtailed]).all()
    parts = sum(
        synthetic_store.array(f"inputs/limited_share_{r}")
        for r in ("cnf", "ene", "rel")
    )
    np.testing.assert_allclose(parts, limited, atol=1e-6)

    assert ((share > 0) & (share < 1)).any(), "partial presence"

    step_hour, step_mw = nodes["NE_B"].capacity_step
    stepped = capacity[:, ids.index("NE_B")]
    assert stepped[step_hour - 1] < stepped[step_hour] == step_mw

    assert set(synthetic_store.nodes["region"]) == {"Nordeste", "Sul"}
    assert synthetic_store.nodes["prevailing_from_deg"].null_count() == 2
    assert list(synthetic_store.metadata["splits"]) == ["train", "validation", "test"]


def test_transform_changes_only_what_it_targets(make_gold, synthetic_store):
    def poison(key, array):
        return np.full_like(array, 9.0) if key == "weather/u100" else array

    poisoned = make_gold(transform=poison)

    assert (poisoned.array("weather/u100") == 9.0).all()
    np.testing.assert_array_equal(
        poisoned.array("targets/training"), synthetic_store.array("targets/training")
    )
