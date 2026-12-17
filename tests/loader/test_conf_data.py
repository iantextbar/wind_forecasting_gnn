"""The ``data`` config group composes and builds a source as committed."""

from __future__ import annotations

import pytest

from scripts.loader.fit import fit_loader
from scripts.loader.ranges import origins, run_ranges
from scripts.loader.source import GoldSource
from scripts.loader.transforms import capacity_history_names
from scripts.loader.view import GoldView

DEV_SIZE = 20


def test_the_dev_list_composes_with_its_rule(compose_data):
    nodes = compose_data("data/nodes=dev").nodes

    assert len(nodes.ids) == DEV_SIZE == len(set(nodes.ids))
    assert nodes.ids == sorted(nodes.ids)
    assert "15 km" in nodes.rule


@pytest.mark.parametrize("scale", ["cf_node_z", "mw_node_z"])
def test_a_composed_config_builds_a_source(
    compose_data, compose_probe, synthetic_store, scale
):
    data = compose_data(f"data.target_scale={scale}")
    run = compose_probe("run=tune").run
    view = GoldView(synthetic_store, data.nodes.ids)
    ranges = run_ranges(view, run.mode)

    fitted = fit_loader(view, ranges.fit, data)
    source = GoldSource.build(view, fitted, data)
    starts = origins(
        view,
        ranges.fit,
        data.lookback,
        data.horizon,
        require_target=True,
        scale=fitted.target_scale(),
    )
    batch = next(source.batches(starts, 16, shuffle=False, generator=None))

    batch.check(source.dims)
    assert source.dims.lookback == data.lookback
    assert source.feature_names == (
        *data.inputs,
        *capacity_history_names(data.capacity_history_half_lives_hours),
    )
