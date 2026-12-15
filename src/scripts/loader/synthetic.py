"""Synthetic gold for model tests, written through ``GoldWriter`` (MODEL_PLAN M1).

Two regions, each with its own wind. A latent weather signal is carried by the
wind across each region at a fixed speed, so a node's output follows the output
of the node upwind of it, after the travel time between them: the planted lead a
graph model should find. The ERA5 u/v at each node come from the same signal and
blow from upwind to downwind, so a wind-driven edge points the right way.

It also holds what real gold has and tests must survive: NaN gaps, a node that
starts late (short history), curtailed hours (limited shares, no measured target,
a training estimate), partial presence, and a capacity step.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import polars as pl

from scripts.gold.channels import CHANNELS, published_by_now
from scripts.gold.static import GEOMETRY, GROUP, NODE_COLUMNS, geometry
from scripts.gold.store import TIME_AXIS, GoldWriter
from scripts.loader.view import NODE_AXIS
from scripts.utils.geo import EARTH_RADIUS_KM

logger = logging.getLogger(__name__)

# Changes an hourly array (gold key, [T, N]) before it is written: tests use it to
# plant garbage outside a range and check that nothing reads it.
Transform = Callable[[str, np.ndarray], np.ndarray]


@dataclass(frozen=True)
class SyntheticNode:
    """One synthetic group.

    Attributes:
        id: ``stable_group``.
        region: ``Nordeste`` or ``Sul``, as in gold.
        latitude, longitude: decimal degrees.
        prevailing_from_deg: SIGEL direction; None needs the ERA5 stand-in.
        capacity_mw: installed capacity at the start.
        start_hour: first hour the group publishes (late start: short history).
        capacity_step: ``(hour, MW)``: capacity from that hour on.
        curtailed: whether some hours are limited by the operator.
    """

    id: str
    region: str
    latitude: float
    longitude: float
    prevailing_from_deg: float | None = None
    capacity_mw: float = 100.0
    start_hour: int = 0
    capacity_step: tuple[int, float] | None = None
    curtailed: bool = False


@dataclass(frozen=True)
class RegionWind:
    """The wind of one region: direction it blows from (degrees clockwise from
    north) and the speed at which it carries the latent signal (km/h)."""

    from_deg: float
    transport_kmh: float


def _default_nodes() -> tuple[SyntheticNode, ...]:
    # Nordeste: four nodes on a parallel ~55 km apart under an easterly wind, so
    # each leads the next one west by about 2 h; one more starts late. Sul: three
    # on a meridian under a southerly wind.
    return (
        SyntheticNode("NE_A", "Nordeste", -5.0, -35.0, 90.0),
        SyntheticNode(
            "NE_B", "Nordeste", -5.0, -35.5, 90.0, capacity_step=(700, 150.0)
        ),
        SyntheticNode("NE_C", "Nordeste", -5.0, -36.0, None, curtailed=True),
        SyntheticNode("NE_D", "Nordeste", -5.0, -36.5, 95.0, capacity_mw=60.0),
        SyntheticNode("NE_E", "Nordeste", -5.5, -35.75, 90.0, start_hour=1000),
        SyntheticNode("S_A", "Sul", -31.0, -52.0, 180.0),
        SyntheticNode("S_B", "Sul", -30.5, -52.0, 175.0, capacity_mw=40.0),
        SyntheticNode("S_C", "Sul", -30.0, -52.0, None),
    )


@dataclass(frozen=True)
class SyntheticSpec:
    """Shape and contents of a synthetic gold (``hours`` UTC hours from ``start``).

    Splits are consecutive, in hours: ``train``, ``validation``, then the rest.
    """

    nodes: tuple[SyntheticNode, ...] = field(default_factory=_default_nodes)
    winds: dict[str, RegionWind] = field(
        default_factory=lambda: {
            "Nordeste": RegionWind(90.0, 27.5),
            "Sul": RegionWind(180.0, 27.5),
        }
    )
    hours: int = 2000
    train_hours: int = 1200
    validation_hours: int = 400
    # 04:00 UTC labels the hour starting at local midnight (D-030).
    start: str = "2023-01-01T04:00:00"
    # Latent signal: AR(1) per region, unit variance.
    persistence: float = 0.97
    # Output: logistic of the signal plus a diurnal cycle, then noise (CF units).
    gain: float = 1.5
    diurnal_amplitude: float = 0.4
    noise: float = 0.03
    # ERA5 speed (m/s) = base + slope × signal; direction veers sinusoidally.
    speed_base: float = 7.0
    speed_slope: float = 2.5
    veer_deg: float = 20.0
    veer_period_hours: float = 120.0
    # Missing data and curtailment, as fractions of hours.
    gaps_per_node: int = 3
    gap_hours: tuple[int, int] = (6, 30)
    partial_share: float = 0.05
    curtailed_share: float = 0.08

    def lead_hours(self, upwind: str, downwind: str) -> float:
        """Planted travel time from ``upwind`` to ``downwind`` (hours)."""
        nodes = {n.id: n for n in self.nodes}
        a, b = nodes[upwind], nodes[downwind]
        if a.region != b.region:
            raise ValueError(f"{upwind} and {downwind} are in different regions")
        wind = self.winds[a.region]

        return (_along_km(b, wind) - _along_km(a, wind)) / wind.transport_kmh


def _along_km(node: SyntheticNode, wind: RegionWind) -> float:
    """Position (km) of ``node`` along the direction the wind travels: larger is
    further downwind. A local flat projection, exact enough over a region."""
    to_rad = np.radians((wind.from_deg + 180.0) % 360.0)
    north = EARTH_RADIUS_KM * np.radians(node.latitude)
    east = (
        EARTH_RADIUS_KM * np.radians(node.longitude) * np.cos(north / EARTH_RADIUS_KM)
    )

    return float(east * np.sin(to_rad) + north * np.cos(to_rad))


def write_synthetic_gold(
    root: Path,
    spec: SyntheticSpec | None = None,
    *,
    seed: int = 0,
    transform: Transform | None = None,
) -> str:
    """Write a synthetic gold into the empty folder ``root``; return its hash."""
    spec = spec or SyntheticSpec()
    rng = np.random.default_rng(seed)
    nodes = tuple(sorted(spec.nodes, key=lambda n: n.id))
    arrays = _hourly(spec, nodes, rng)
    if transform is not None:
        arrays = {key: transform(key, array) for key, array in arrays.items()}

    table = pl.DataFrame(
        {
            GROUP: [n.id for n in nodes],
            "region": [n.region for n in nodes],
            "state": ["RN" if n.region == "Nordeste" else "RS" for n in nodes],
            "latitude": [n.latitude for n in nodes],
            "longitude": [n.longitude for n in nodes],
            "position_source": ["synthetic"] * len(nodes),
            "prevailing_from_deg": [n.prevailing_from_deg for n in nodes],
        },
        schema_overrides={"prevailing_from_deg": pl.Float64},
    ).select(NODE_COLUMNS)

    start = np.datetime64(spec.start, "s")
    time = start + np.arange(spec.hours) * np.timedelta64(3600, "s")
    writer = GoldWriter(root)
    writer.add_axis(TIME_AXIS, time)
    writer.add_axis(NODE_AXIS, table)
    for channel in CHANNELS:
        writer.add_array(
            channel.key,
            arrays[channel.key],
            axes=channel.axes,
            unit=channel.unit,
            description=channel.description,
        )
    for name, array in geometry(table).items():
        writer.add_array(
            f"static/{name}",
            array,
            axes=(NODE_AXIS, NODE_AXIS),
            unit=GEOMETRY[name].unit,
            description=GEOMETRY[name].description,
        )

    train_end = spec.train_hours
    validation_end = train_end + spec.validation_hours
    splits = {
        "train": slice(0, train_end),
        "validation": slice(train_end, validation_end),
        "test": slice(validation_end, spec.hours),
    }
    content_hash = writer.finish(
        splits=splits, provenance={"source": "synthetic", "seed": seed}
    )
    logger.info(
        "synthetic gold: %d hours × %d nodes, hash %s",
        spec.hours,
        len(nodes),
        content_hash[:12],
    )
    return content_hash


def _hourly(
    spec: SyntheticSpec, nodes: tuple[SyntheticNode, ...], rng: np.random.Generator
) -> dict[str, np.ndarray]:
    """Every hourly gold array, ``[T, N]``, keyed like ``CHANNELS``."""
    hours, n = spec.hours, len(nodes)
    t = np.arange(hours, dtype=np.float64)

    # Each node sees its region's signal delayed by its distance along the wind.
    signal = np.empty((hours, n))
    from_deg = np.empty((hours, n))
    for region, wind in spec.winds.items():
        latent = _ar1(hours, spec.persistence, rng)
        for k, node in enumerate(nodes):
            if node.region == region:
                delay = _along_km(node, wind) / wind.transport_kmh
                delay -= min(
                    _along_km(m, wind) / wind.transport_kmh
                    for m in nodes
                    if m.region == region
                )
                signal[:, k] = np.interp(t - delay, t, latent)
                veer = np.sin(2 * np.pi * t / spec.veer_period_hours)
                from_deg[:, k] = wind.from_deg + spec.veer_deg * veer

    # Synthetic time starts at local midnight, so t mod 24 is the local hour.
    diurnal = spec.diurnal_amplitude * np.sin(2 * np.pi * (t % 24) / 24)[:, None]
    truth = 1 / (1 + np.exp(-(spec.gain * signal + diurnal)))
    truth = np.clip(truth + spec.noise * rng.standard_normal((hours, n)), 0.0, 1.0)

    speed = np.maximum(spec.speed_base + spec.speed_slope * signal, 0.0)
    radians = np.radians(from_deg)
    u, v = -speed * np.sin(radians), -speed * np.cos(radians)

    published = np.ones((hours, n), dtype=bool)
    capacity = np.empty((hours, n))
    for k, node in enumerate(nodes):
        published[: node.start_hour, k] = False
        capacity[:, k] = node.capacity_mw
        if node.capacity_step is not None:
            capacity[node.capacity_step[0] :, k] = node.capacity_step[1]
    capacity[~published] = np.nan

    value = published.copy()  # a value passing the rules exists
    for k in range(n):
        first = nodes[k].start_hour
        for _ in range(spec.gaps_per_node):
            length = int(rng.integers(*spec.gap_hours))
            begin = int(rng.integers(first, hours - length))
            value[begin : begin + length, k] = False

    limited = np.zeros((hours, n))
    for k, node in enumerate(nodes):
        if node.curtailed:
            hit = (rng.random(hours) < spec.curtailed_share) & value[:, k]
            limited[hit, k] = rng.uniform(0.3, 1.0, int(hit.sum()))
    reasons = rng.dirichlet(np.ones(3), size=(hours, n))
    is_limited = limited > 0

    share = np.where(value, 1.0, 0.0)
    partial = (rng.random((hours, n)) < spec.partial_share) & value
    share[partial] = 0.5

    observed = np.where(is_limited, truth * (1 - 0.5 * limited), truth)
    capacity_factor = np.where(value, observed, np.nan)
    measured = np.where(value & ~is_limited, truth, np.nan)
    training = np.where(value, truth, np.nan)

    f32 = np.float32
    return {
        "inputs/capacity_factor": capacity_factor.astype(f32),
        "inputs/capacity_mw": capacity.astype(f32),
        "inputs/share_present": share.astype(f32),
        "inputs/limited_share": limited.astype(f32),
        "inputs/limited_share_cnf": (limited * reasons[..., 0]).astype(f32),
        "inputs/limited_share_ene": (limited * reasons[..., 1]).astype(f32),
        "inputs/limited_share_rel": (limited * reasons[..., 2]).astype(f32),
        "inputs/exists": published_by_now(published.astype(f32)),
        "targets/measured": measured.astype(f32),
        "targets/training": training.astype(f32),
        "weather/u100": u.astype(f32),
        "weather/v100": v.astype(f32),
    }


def _ar1(hours: int, persistence: float, rng: np.random.Generator) -> np.ndarray:
    """``[hours]`` AR(1) series with unit stationary variance."""
    innovations = rng.standard_normal(hours) * np.sqrt(1 - persistence**2)
    series = np.empty(hours)
    series[0] = rng.standard_normal()
    for i in range(1, hours):
        series[i] = persistence * series[i - 1] + innovations[i]

    return series
