"""Every value the silver layer's rules depend on, in one place (D-038).

Each field names the decision that set it. Tests build variants with
``dataclasses.replace``; the build records the whole config in each table's
metadata and in its fingerprint, so changing a threshold rebuilds what depends on it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date, datetime


@dataclass(frozen=True)
class SilverConfig:
    """Silver-layer settings. Times named ``*_local`` are ONS clock (D-030)."""

    # --- Study period (D-020): ONS local time, [start, end). The test split ends
    # at 2026-11-01, so later rows feed no split and are left out.
    study_start_local: datetime = datetime(2021, 10, 1)
    study_end_local: datetime = datetime(2026, 11, 1)

    # --- Nodes (D-007) ---
    # One ONS node spelled two ways: the plant detail and the registry write
    # ``CJU_BA4ECLA``, the target ``BA4ECLA`` (``02`` §1). Plant-detail id → target
    # id. Explicit, not fuzzy: a near match can be a different node.
    node_aliases: tuple[tuple[str, str], ...] = (("CJU_BA4ECLA", "BA4ECLA"),)
    # Retired nodes reappear on this day for 24 rows with null generation and
    # capacity (``02`` §3); those rows are dropped.
    phantom_day: date = date(2025, 1, 3)
    # SIGEL codes an operating turbine as either of these (``02`` §8).
    sigel_operating: tuple[str, ...] = ("Sim", "Operação")
    # Plausible turbine rating, MW. SIGEL holds 67 values outside it that look like
    # unit slips (4,200 and 6,750: kW; 0.0042–0.025), almost all on turbines not
    # operating. Brazil's largest onshore models are about 7 MW; 0.1 MW is below
    # any utility-scale turbine.
    turbine_mw_range: tuple[float, float] = (0.1, 20.0)
    # States of the South region; every other node is under the northeast's trade
    # winds (``scripts.eda.matrices.node_regions``, D-037).
    south_states: tuple[str, ...] = ("RS", "SC", "PR")

    # --- Target cleaning (D-032) ---
    # Typical cut-in speed of modern turbines (3–4 m/s, manufacturers'
    # specifications, not this data): below it, zero output is explained.
    cut_in_ms: float = 3.0
    # Hourly mean wind above this does not occur at Brazilian wind sites; the plant
    # detail holds readings up to 1,082 m/s, which are sensor errors.
    max_plausible_wind_ms: float = 40.0
    # Output within this many MW of its limit counts as held at the limit: hourly
    # means of half-hourly values, published with three decimals or as whole MW.
    at_limit_tolerance_mw: float = 0.5
    # A run of one exact non-zero value this long or longer is stuck...
    stuck_min_hours: int = 3
    # ...unless it is at or above this share of capacity (rated output).
    rated_share: float = 0.95
    # Output may exceed capacity by this fraction (rounding of hourly means).
    capacity_slack: float = 0.02

    # --- ERA5 (D-003, D-034) ---
    # Searched in this order; a node takes its cells from the first grid that
    # contains it.
    era5_sources: tuple[str, ...] = ("era5_nordeste", "era5_sul")
    era5_wind: tuple[str, str] = ("u100", "v100")

    def describe(self) -> dict:
        """JSON-ready dict of every field, for metadata and fingerprints."""
        return {k: _jsonable(v) for k, v in asdict(self).items()}


def _jsonable(value: object) -> object:
    if isinstance(value, datetime | date):
        return value.isoformat()
    if isinstance(value, tuple):
        return [_jsonable(v) for v in value]
    return value
