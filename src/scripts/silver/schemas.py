"""Contracts of the silver tables, checked on every part before it is written (R1–R3).

Each model is strict: a column it does not declare fails the build, as in bronze.
Times are aware UTC with microseconds, labelled at the end of their interval
(``scripts.silver.time``). Ranges are physical bounds or bounds the build guarantees;
a value outside them is a bug or a data change worth stopping for.
"""

from __future__ import annotations

import pandera.polars as pa
import polars as pl
from pandera.engines.polars_engine import DateTime

UTC_TIME = {"dtype_kwargs": {"time_zone": "UTC", "time_unit": "us"}}

# Capacity factors of input values: D-032's causal rule removes output above
# capacity by more than the 2% slack, so inputs stay below this.
MAX_INPUT_CAPACITY_FACTOR = 1.02 + 1e-9


class _Strict:
    strict = True
    coerce = False


class NodeMembers(pa.DataFrameModel):
    node: pl.String
    stable_group: pl.String
    in_target: pl.Boolean
    first_time: DateTime = pa.Field(nullable=True, **UTC_TIME)
    last_time: DateTime = pa.Field(nullable=True, **UTC_TIME)

    class Config(_Strict):
        pass


class Plants(pa.DataFrameModel):
    plant: pl.String
    ceg_key: pl.String = pa.Field(nullable=True)
    stable_group: pl.String
    first_time: DateTime = pa.Field(**UTC_TIME)
    last_time: DateTime = pa.Field(**UTC_TIME)

    class Config(_Strict):
        pass


class Turbines(pa.DataFrameModel):
    ceg_key: pl.String
    turbine: pl.String = pa.Field(nullable=True)
    stable_group: pl.String = pa.Field(nullable=True)
    plant_first_time: DateTime = pa.Field(nullable=True, **UTC_TIME)
    operating: pl.Boolean
    rated_mw: pl.Float64 = pa.Field(nullable=True, gt=0)
    hub_height_m: pl.Float64 = pa.Field(nullable=True)
    rotor_diameter_m: pl.Float64 = pa.Field(nullable=True)
    latitude: pl.Float64 = pa.Field(nullable=True, ge=-90, le=90)
    longitude: pl.Float64 = pa.Field(nullable=True, ge=-180, le=180)
    updated_at: DateTime = pa.Field(nullable=True, **UTC_TIME)

    class Config(_Strict):
        pass


class Nodes(pa.DataFrameModel):
    stable_group: pl.String = pa.Field(unique=True)
    members: pl.UInt32 = pa.Field(ge=1)
    usable: pl.Boolean
    state: pl.String = pa.Field(nullable=True)
    region: pl.String = pa.Field(isin=["Nordeste", "Sul"])
    # Brazil spans about 5°N–34°S and 74°W–34°W.
    latitude: pl.Float64 = pa.Field(nullable=True, ge=-34, le=6)
    longitude: pl.Float64 = pa.Field(nullable=True, ge=-74, le=-34)
    position_source: pl.String = pa.Field(
        nullable=True, isin=["sigel_turbines", "ons_collector"]
    )
    turbines: pl.UInt32
    turbine_mw: pl.Float64 = pa.Field(nullable=True, ge=0)
    radius_km: pl.Float64 = pa.Field(nullable=True, ge=0)
    r90_km: pl.Float64 = pa.Field(nullable=True, ge=0)
    max_centre_shift_km: pl.Float64 = pa.Field(nullable=True, ge=0)
    prevailing_from_deg: pl.Float64 = pa.Field(nullable=True, ge=0, lt=360)
    direction_farms: pl.UInt32

    class Config(_Strict):
        pass


class OnsNodeHalfhour(pa.DataFrameModel):
    node: pl.String
    time: DateTime = pa.Field(**UTC_TIME)
    limited: pl.Boolean = pa.Field(nullable=True)
    limit_mw: pl.Float64 = pa.Field(nullable=True)
    reference_mw: pl.Float64 = pa.Field(nullable=True)
    output_mw: pl.Float64 = pa.Field(nullable=True)
    reason: pl.String = pa.Field(nullable=True)
    plants: pl.UInt32
    plants_valid_wind: pl.UInt32
    wind_sum_ms: pl.Float64 = pa.Field(ge=0)
    wind_readings: pl.UInt32

    class Config(_Strict):
        pass


class OnsNodeHour(pa.DataFrameModel):
    node: pl.String
    time: DateTime = pa.Field(**UTC_TIME)
    row_present: pl.Boolean
    generation_mw: pl.Float64 = pa.Field(nullable=True, ge=0)
    capacity_mw: pl.Float64 = pa.Field(nullable=True, ge=0)
    curtailment_known: pl.Boolean
    limited_halfhours: pl.UInt8 = pa.Field(nullable=True, le=2)
    limit_mw: pl.Float64 = pa.Field(nullable=True)
    wind_ms: pl.Float64 = pa.Field(nullable=True, ge=0)
    train_generation_mw: pl.Float64 = pa.Field(nullable=True, ge=0)
    zero_without_cause: pl.Boolean
    stuck_value: pl.Boolean
    stuck_value_causal: pl.Boolean
    above_capacity: pl.Boolean
    above_capacity_causal: pl.Boolean
    capacity_missing: pl.Boolean
    target_valid: pl.Boolean
    input_valid: pl.Boolean

    class Config(_Strict):
        pass


class NodeHour(pa.DataFrameModel):
    stable_group: pl.String
    time: DateTime = pa.Field(**UTC_TIME)
    members_expected: pl.UInt32
    members_published: pl.UInt32
    members_valid: pl.UInt32
    input_capacity_factor: pl.Float64 = pa.Field(
        nullable=True, ge=0, le=MAX_INPUT_CAPACITY_FACTOR
    )
    share_present: pl.Float64 = pa.Field(nullable=True, ge=0, le=1 + 1e-9)
    limited_share: pl.Float64 = pa.Field(nullable=True, ge=0, le=1 + 1e-9)
    # Not bounded above: D-032 keeps output above the current capacity when a
    # later capacity explains it (325 ONS-node hours in the EDA).
    target_capacity_factor: pl.Float64 = pa.Field(nullable=True, ge=0)
    target_capacity_factor_train: pl.Float64 = pa.Field(nullable=True, ge=0)

    class Config(_Strict):
        pass


class NodeWeatherHour(pa.DataFrameModel):
    stable_group: pl.String
    time: DateTime = pa.Field(**UTC_TIME)
    # m/s; ERA5 100 m wind beyond ±50 m/s does not occur over Brazil.
    u100: pl.Float32 = pa.Field(nullable=True, ge=-50, le=50)
    v100: pl.Float32 = pa.Field(nullable=True, ge=-50, le=50)

    class Config(_Strict):
        pass
