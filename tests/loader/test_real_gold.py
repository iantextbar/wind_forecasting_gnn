"""Loader exit criteria on the real gold (MODEL_PLAN M2); skipped without it.

Persistence through the loader reproduces gold S4, the dev list follows its rule,
full gold fits the device budget and a dev epoch's batches are fast on CPU.
"""

from __future__ import annotations

import logging
import time
from dataclasses import replace

import numpy as np
import pytest
import torch
from omegaconf import DictConfig

from scripts.conf.schema import DataConfig, NodesConfig
from scripts.gold.checks import gold_persistence
from scripts.loader.fit import fit_loader
from scripts.loader.ranges import origins, run_ranges
from scripts.loader.source import GoldSource
from scripts.loader.view import GoldView

logger = logging.getLogger(__name__)

HORIZONS = tuple(range(1, 13))
PERSISTENCE_TOLERANCE = 1e-5
CF = "inputs/capacity_factor"
SHARE = "inputs/share_present"
DEVICE_BUDGET_BYTES = 0.5 * 2**30
DEV_EPOCH_SECONDS = 10.0

# The dev list's rule (D-012), applied by `dev_nodes`.
DEV_STATES = ("RN", "CE")
DEV_COVERAGE = 0.9
DEV_SPACING_KM = 15.0
DEV_SIZE = 20
PAIR_BAND_KM = (100.0, 300.0)


@pytest.fixture(scope="module")
def real_config(compose_data) -> DataConfig:
    """``conf/data/gold.yaml`` as committed."""
    return compose_data()


@pytest.fixture(scope="module")
def dev_list(compose_data) -> NodesConfig:
    return compose_data("data/nodes=dev").nodes


def _dev_fit(view: GoldView, run: DictConfig) -> slice:
    """The fit range of a dev run (``conf/run/dev.yaml``)."""
    return run_ranges(view, "dev", fit_last_hours=run.fit_last_hours).fit


def dev_nodes(view: GoldView, fit: slice) -> list[str]:
    """D-012's dev groups: RN and CE groups whose training target is present in at
    least 90% of the dev fit hours, taken by descending coverage (ties by id) when
    at least 15 km from every group already taken, up to 20.

    The spacing keeps one group per farm cluster, so the list spreads along the
    RN → CE wind path instead of filling one cluster.
    """
    nodes = view.nodes
    coverage = np.isfinite(view.array("targets/training")[fit]).mean(axis=0)
    distance = view.array("static/distance_km")
    ids = nodes["stable_group"].to_list()
    states = nodes["state"].to_list()
    candidates = sorted(
        (
            i
            for i in range(len(ids))
            if states[i] in DEV_STATES and coverage[i] >= DEV_COVERAGE
        ),
        key=lambda i: (-coverage[i], ids[i]),
    )

    taken: list[int] = []
    for i in candidates:
        if len(taken) == DEV_SIZE:
            break
        if all(distance[i, j] >= DEV_SPACING_KM for j in taken):
            taken.append(i)

    return sorted(ids[i] for i in taken)


def test_dev_list_follows_its_rule(real_store, dev_list, compose_probe):
    view = GoldView(real_store)
    chosen = dev_nodes(view, _dev_fit(view, compose_probe("run=dev").run))
    dev = GoldView(real_store, chosen)
    distance = dev.array("static/distance_km")  # [dst, src]
    state = dev.nodes["state"].to_numpy()
    band = (distance >= PAIR_BAND_KM[0]) & (distance <= PAIR_BAND_KM[1])
    rn_to_ce = band & (state[:, None] == "CE") & (state[None, :] == "RN")
    states = dev.nodes["state"].value_counts().sort("state").rows()
    logger.info(
        "dev list: %d groups %s; %d pairs %g–%g km apart, %d of them RN → CE: %s",
        len(chosen),
        states,
        np.triu(band, k=1).sum(),
        *PAIR_BAND_KM,
        rn_to_ce.sum(),
        chosen,
    )

    assert dev_list.ids == chosen
    assert len(chosen) == DEV_SIZE and {s for s, _ in states} == set(DEV_STATES)
    assert rn_to_ce.any()


@pytest.mark.parametrize("scale", ["cf_node_z", "mw_node_z"])
def test_persistence_through_the_loader_reproduces_gold_s4(
    real_store, real_config, scale
):
    # The forecast goes model scale → CF through the source, as a model's would.
    view = GoldView(real_store)
    train = view.split("train")
    cfg = replace(real_config, lookback=1, target_scale=scale)
    fitted = fit_loader(view, train, cfg)
    source = GoldSource.build(view, fitted, cfg)
    cf = source.feature_names.index(CF)
    share = source.feature_names.index(SHARE)
    scaler = fitted.stats.channels[CF]
    mean, std = torch.as_tensor(scaler.mean), torch.as_tensor(scaler.std)
    # Every origin with at least one horizon inside train, as gold S4 pairs them.
    starts = origins(view, train, 1, 1, require_target=False)

    measured = view.array("targets/measured")
    squares, counts = np.zeros(len(HORIZONS)), np.zeros(len(HORIZONS), np.int64)

    for batch in source.batches(starts, 4096, shuffle=False, generator=None):
        last = batch.x[:, -1]
        persisted = last[..., cf] * std + mean  # [B, N] CF at the origin
        horizons = persisted[:, None, :].expand(-1, cfg.horizon, -1)
        pred = source.scale.to_model(horizons, source.gold.capacity[batch.origin])
        forecast = source.to_cf(pred, batch.origin).double().numpy()  # [B, H, N]
        forecast[~(last[..., share] > 0).numpy()[:, None, :].repeat(cfg.horizon, 1)] = (
            np.nan
        )
        origin = batch.origin.numpy()
        for k, h in enumerate(HORIZONS):
            inside = origin + h < train.stop
            error = measured[origin[inside] + h] - forecast[inside, h - 1]
            error = error[np.isfinite(error)]
            squares[k] += np.sum(error**2)
            counts[k] += error.size

    expected = gold_persistence(real_store, "train", HORIZONS)
    for k, (h, gold_pairs, gold_rmse) in enumerate(expected):
        rmse = float(np.sqrt(squares[k] / counts[k]))
        logger.info(
            "persistence %s h=%2d: loader %.7f, gold %.7f (|diff| %.1e), %d pairs",
            scale,
            h,
            rmse,
            gold_rmse,
            abs(rmse - gold_rmse),
            counts[k],
        )
        assert counts[k] == gold_pairs, h
        assert rmse == pytest.approx(gold_rmse, abs=PERSISTENCE_TOLERANCE), h


def test_full_gold_fits_the_device_budget(real_store, real_config):
    view = GoldView(real_store)
    fitted = fit_loader(view, view.split("train"), real_config)

    source = GoldSource.build(view, fitted, real_config)

    logger.info(
        "full gold on the device: %.1f MB (%d hours × %d nodes × %d channels)",
        source.gold.nbytes / 2**20,
        source.gold.hours,
        source.dims.nodes,
        source.dims.features,
    )
    assert source.gold.nbytes <= DEVICE_BUDGET_BYTES
    assert torch.isfinite(source.gold.x).all()
    missing = torch.as_tensor(np.isnan(view.array(CF)))
    share = source.gold.x[..., source.feature_names.index(SHARE)]
    assert (share[missing] == 0).all()


def test_a_dev_epoch_is_fast_on_cpu(real_store, real_config, dev_list, compose_probe):
    view = GoldView(real_store, dev_list.ids)
    cfg = compose_probe("run=dev")
    run, trainer = cfg.run, cfg.trainer
    ranges = run_ranges(view, "dev", fit_last_hours=run.fit_last_hours)
    fitted = fit_loader(view, ranges.fit, real_config)
    source = GoldSource.build(view, fitted, real_config)
    starts = origins(
        view,
        ranges.fit,
        real_config.lookback,
        real_config.horizon,
        require_target=True,
        scale=fitted.target_scale(),
    )
    generator = torch.Generator().manual_seed(run.seed)

    began = time.perf_counter()
    count = 0
    for batch in source.batches(
        starts, trainer.batch_size, shuffle=True, generator=generator
    ):
        count += batch.size
    seconds = time.perf_counter() - began

    logger.info(
        "dev epoch: %d origins in %d batches of %d, %.2f s on CPU",
        count,
        -(-count // trainer.batch_size),
        trainer.batch_size,
        seconds,
    )
    assert count == len(starts)
    assert seconds < DEV_EPOCH_SECONDS
