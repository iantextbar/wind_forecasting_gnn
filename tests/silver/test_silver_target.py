"""Target cleaning (D-032), training values (D-022), groups (D-007) and leakage."""

from __future__ import annotations

from dataclasses import replace
from datetime import UTC, datetime, timedelta

import pandera.polars as pa
import polars as pl
import pytest
from silver_synthetic import (
    CONFIG,
    HOURS,
    START,
    FakeReader,
    Node,
    bronze_frames,
    run_target_chain,
)

from scripts.silver import schemas
from scripts.silver.config import SilverConfig
from scripts.silver.nodes import DETAIL
from scripts.silver.schemas import INPUT_COLUMNS, TARGET_COLUMNS
from scripts.silver.splits import split_of
from scripts.silver.target import (
    _share,
    build_ons_node_halfhour,
    valid_wind_reading,
)
from scripts.silver.time import HALF_HOUR, study_window

REASON_COLUMNS = [f"limited_halfhours_{r}" for r in ("cnf", "ene", "rel")]
SHARE_COLUMNS = [f"limited_share_{r}" for r in ("cnf", "ene", "rel")]
# The month of ``START``, when the plant "P1" has a faulty anemometer.
P1_FAULTY = replace(CONFIG, faulty_wind_spans=(("P1", START.date(), START.date()),))


def ons_hour(network: list[Node], config=CONFIG) -> pl.DataFrame:
    return run_target_chain(network, config).silver_frames["ons_node_hour"]


def column(frame: pl.DataFrame, name: str) -> list:
    return frame[name].to_list()


def test_hours_are_labelled_at_their_utc_end(flat):
    frame = ons_hour([Node("A", flat, [100.0] * HOURS)])

    # Local 00:00–01:00 (UTC−3) is 03:00–04:00 UTC, labelled 04:00 (D-030, D-038).
    assert frame["time"][0] == datetime(2023, 1, 1, 4, tzinfo=UTC)
    assert frame["time"].dtype == pl.Datetime("us", "UTC")
    assert frame.height == HOURS


def test_first_half_hour_of_the_study_is_kept(flat):
    halfhours = run_target_chain([Node("A", flat, [100.0] * HOURS)]).silver_frames[
        "ons_node_halfhour"
    ]

    assert halfhours["time"].min() == datetime(2023, 1, 1, 3, 30, tzinfo=UTC)
    assert halfhours.height == 2 * HOURS
    assert ons_hour([Node("A", flat, [100.0] * HOURS)])["curtailment_known"].all()


def test_stuck_run_is_a_target_flag_from_its_start_and_an_input_flag_from_hour_3():
    gen = [10.0, 20.0, 30.0, 30.0, 30.0, 30.0, 40.0, 41, 42, 43, 44, 45]
    frame = ons_hour([Node("A", gen, [100.0] * HOURS)])

    stuck = [False, False, True, True, True, True] + [False] * 6
    causal = [False, False, False, False, True, True] + [False] * 6
    assert column(frame, "stuck_value") == stuck
    assert column(frame, "stuck_value_causal") == causal
    assert column(frame, "target_valid") == [not s for s in stuck]
    assert column(frame, "input_valid") == [not c for c in causal]


@pytest.mark.parametrize(
    ("gen", "limit"),
    [
        ([30.0] * 4, [30.0] * 4),  # held at its limit: the operator, not a sensor
        ([96.0] * 4, [None] * 4),  # at rated output (≥ 95% of capacity)
    ],
)
def test_explained_flat_runs_are_kept(gen, limit):
    pad = [10.0, 20.0]
    frame = ons_hour(
        [
            Node(
                "A",
                pad + gen + [50.0 + h for h in range(6)],
                [100.0] * HOURS,
                limit=[None, None, *limit, *[None] * 6],
            )
        ]
    )

    assert not frame["stuck_value"].any()
    assert not frame["stuck_value_causal"].any()


def test_zero_output_needs_a_cause():
    gen = [10.0, 11.0, 12.0, 0.0, 13.0, 0.0, 14.0, 0.0, 15.0, 0.0, 16.0, 17.0]
    limit = [None] * HOURS
    limit[5] = 0.0  # ordered to stop
    wind = [8.0] * HOURS
    wind[7] = 2.0  # calm, below cut-in
    wind[9] = None  # no reading
    frame = ons_hour([Node("A", gen, [100.0] * HOURS, limit=limit, wind=wind)])

    flagged = [h for h, f in enumerate(column(frame, "zero_without_cause")) if f]
    assert flagged == [3, 9]  # wind and no limit; no wind reading


def test_output_above_capacity_registered_later_is_a_target_but_not_an_input():
    cap = [100.0] * 6 + [200.0] * 6
    gen = [50.0, 50.0, 150.0, 50.0, 50.0, 50.0, 50.0, 50.0, 250.0, 50.0, 50.0, 50.0]
    frame = ons_hour([Node("A", gen, cap)])

    assert column(frame, "above_capacity")[2] is False  # 200 MW came later
    assert column(frame, "above_capacity_causal")[2] is True  # unknown at the time
    assert column(frame, "above_capacity")[8] is True  # above any capacity
    assert column(frame, "target_valid")[2] is True
    assert column(frame, "input_valid")[2] is False


def test_capacity_is_carried_forward_and_missing_only_before_the_first(flat):
    cap = [None, None, 100.0, None, *[120.0] * 8]
    frame = ons_hour([Node("A", flat, cap)])

    assert column(frame, "capacity_mw")[:5] == [None, None, 100.0, 100.0, 120.0]
    assert column(frame, "capacity_missing")[:4] == [True, True, False, False]


def test_negative_output_is_set_to_zero(flat):
    gen = list(flat)
    gen[4] = -1.2
    frame = ons_hour([Node("A", gen, [100.0] * HOURS)])

    assert column(frame, "generation_mw")[4] == 0.0


def test_training_value_follows_d022(flat):
    gen = list(flat)
    limit, reference = [None] * HOURS, list(flat)
    wind_valid, record = [True] * HOURS, [True] * HOURS
    gen[2], limit[2], reference[2] = 20.0, 20.0, 60.0  # estimate above output
    gen[4], limit[4], reference[4] = 20.0, 20.0, 10.0  # never below output
    gen[6], limit[6], wind_valid[6] = 20.0, 20.0, False  # a plant lacks valid wind
    gen[8], limit[8], reference[8] = 20.0, (None, 20.0), 60.0  # one half limited
    record[10] = False  # curtailment unknown
    frame = ons_hour(
        [
            Node(
                "A",
                gen,
                [100.0] * HOURS,
                limit=limit,
                reference=reference,
                wind_valid=wind_valid,
                record=record,
            )
        ]
    )

    train = column(frame, "train_generation_mw")
    assert train[0] == 50.0  # unlimited: measured output
    assert train[2] == 60.0
    assert train[4] == 20.0
    assert train[6] is None
    assert train[8] == pytest.approx((20.0 + 60.0) / 2)  # measured half + estimate
    assert train[10] is None
    assert column(frame, "limited_halfhours")[8] == 1
    assert column(frame, "curtailment_known")[10] is False
    assert column(frame, "limited_halfhours")[10] is None


def test_faulty_wind_list_is_the_56_months_found_on_train():
    months = pl.concat(
        pl.DataFrame(
            {"month": pl.date_range(first, last, "1mo", eager=True)}
        ).with_columns(plant=pl.lit(plant))
        for plant, first, last in SilverConfig().faulty_wind_spans
    )

    assert dict(months.group_by("plant").len().rows()) == {
        "BAEJAB": 21,
        "MAEDS2": 28,
        "PEEPF2": 5,
        "PISR03": 2,
    }
    assert not months.is_duplicated().any()
    last_hours = months.select(
        pl.col("month").dt.month_end().cast(pl.Datetime("us", "UTC")).alias("time")
    )
    assert last_hours.select(split_of())["split"].unique().to_list() == ["train"]


def test_faulty_wind_leaves_the_count_and_the_sum_but_not_the_plants(flat):
    capacity = [100.0] * HOURS
    frames = bronze_frames(
        [
            Node("A", flat, capacity, plant="P1", wind=[20.0] * HOURS),
            Node("B", flat, capacity, plant="P2", wind=[8.0] * HOURS),
        ]
    )
    # Both plants belong to node A; only P1's anemometer is faulty.
    frames[DETAIL] = frames[DETAIL].with_columns(id_ons_conjuntousina=pl.lit("A"))
    window = study_window(P1_FAULTY, HALF_HOUR)

    built = build_ons_node_halfhour(window, None, FakeReader(frames), P1_FAULTY)
    node = built.frame.filter(pl.col("node") == "A")

    assert node.height == 2 * HOURS
    assert node["plants"].unique().to_list() == [2]
    assert node["plants_valid_wind"].unique().to_list() == [1]
    assert node["wind_readings"].unique().to_list() == [1]
    assert node["wind_sum_ms"].unique().to_list() == [8.0]
    assert built.counts["wind_readings_dropped_as_faulty"] == 2 * HOURS
    # The fault check must keep seeing the readings (11_plant_wind_check).
    assert frames[DETAIL].select(valid_wind_reading(P1_FAULTY).all()).item()


def test_only_usable_readings_count_as_dropped_for_being_faulty(flat):
    wind = [8.0] * HOURS
    wind[0], wind[1] = None, 1082.0  # never usable, faulty month or not
    frames = bronze_frames([Node("A", flat, [100.0] * HOURS, plant="P1", wind=wind)])
    window = study_window(P1_FAULTY, HALF_HOUR)

    built = build_ons_node_halfhour(window, None, FakeReader(frames), P1_FAULTY)

    assert built.counts["wind_readings_dropped_as_faulty"] == 2 * (HOURS - 2)


def test_faulty_months_are_local():
    december = (START - timedelta(days=1)).replace(day=1).date()
    config = replace(
        CONFIG,
        study_start_local=START - timedelta(hours=2),
        faulty_wind_spans=(("P1", december, december),),
    )
    gen = [50.0 + h for h in range(4)]  # 22:00 to 02:00 local, across New Year
    node = Node("A", gen, [100.0] * 4, plant="P1", offset=-2)
    halfhours = run_target_chain([node], config).silver_frames["ons_node_halfhour"]

    faulty = halfhours.filter(pl.col("wind_readings") == 0)["time"]
    # Local midnight is 03:00 UTC: the last half-hour of December ends there.
    assert faulty.max() == datetime(2023, 1, 1, 3, tzinfo=UTC)
    assert faulty.len() == 4
    assert halfhours.height == 8


def test_faulty_wind_explains_no_zero_and_supports_no_estimate(flat):
    gen, limit, reference = list(flat), [None] * HOURS, list(flat)
    gen[3] = 0.0  # calm by the faulty reading
    gen[6], limit[6], reference[6] = 20.0, 20.0, 60.0
    wind = [8.0] * HOURS
    wind[3] = 1.0
    network = [
        Node(
            "A",
            gen,
            [100.0] * HOURS,
            limit=limit,
            reference=reference,
            wind=wind,
            plant="P1",
        )
    ]
    sound, faulty = ons_hour(network), ons_hour(network, P1_FAULTY)

    assert column(sound, "zero_without_cause")[3] is False
    assert column(faulty, "zero_without_cause")[3] is True
    assert column(sound, "train_generation_mw")[6] == 60.0
    assert column(faulty, "train_generation_mw")[6] is None
    assert column(faulty, "train_generation_mw")[0] == 50.0  # unlimited: measured


def test_limited_halfhours_are_split_by_reason(flat):
    limit, record = [None] * HOURS, [True] * HOURS
    reason = ["ENE"] * HOURS
    limit[2], reason[2] = 20.0, "CNF"
    limit[4], reason[4] = 20.0, ("REL", "ENE")
    limit[6], reason[6] = (None, 20.0), "REL"
    limit[8], record[8] = 20.0, False  # unknown
    node = Node("A", flat, [100.0] * HOURS, limit=limit, reason=reason, record=record)
    frame = ons_hour([node])

    rows = frame.select(REASON_COLUMNS).rows()
    assert rows[0] == (0, 0, 0)
    assert rows[2] == (2, 0, 0)
    assert rows[4] == (0, 1, 1)
    assert rows[6] == (0, 0, 1)
    assert rows[8] == (None, None, None)
    schemas.OnsNodeHour.validate(frame)


def test_a_new_reason_code_fails_the_contract(flat):
    limit = [None] * HOURS
    limit[2] = 20.0
    node = Node("A", flat, [100.0] * HOURS, limit=limit, reason=["NEW"] * HOURS)

    with pytest.raises(pa.errors.SchemaError, match="reasons_add_up"):
        schemas.OnsNodeHour.validate(ons_hour([node]))


def test_group_reason_shares_are_weighted_by_capacity_and_sum_to_the_total():
    limit_a, limit_b = [None] * HOURS, [None] * HOURS
    limit_a[4], limit_b[4] = 80.0, (None, 80.0)
    network = [
        Node(
            "A",
            [40.0 + h for h in range(HOURS)],
            [100.0] * HOURS,
            limit=limit_a,
            reason=[("CNF", "ENE")] * HOURS,
            plant="P1",
        ),
        Node(
            "B",
            [140.0 + h for h in range(HOURS)],
            [300.0] * HOURS,
            limit=limit_b,
            reason=["REL"] * HOURS,
            plant="P1",
        ),
    ]
    frame = run_target_chain(network).silver_frames["node_hour"]

    # Of 400 MW over two half-hours: A one half each CNF and ENE, B one half REL.
    assert frame.select(SHARE_COLUMNS).row(4) == pytest.approx(
        (50 / 400, 50 / 400, 150 / 400)
    )
    assert column(frame, "limited_share")[4] == pytest.approx(250 / 400)
    assert frame.select(SHARE_COLUMNS).row(3) == (0.0, 0.0, 0.0)
    schemas.NodeHour.validate(frame)


def test_a_share_a_rounding_step_from_one_is_exactly_one():
    parts = [1 - 1e-15, 1 + 1e-15, 1 - 1e-6, 0.5, 0.0]

    shares = pl.DataFrame({"part": parts, "whole": [1.0] * len(parts)}).select(
        _share(pl.col("part"), pl.col("whole"))
    )

    assert shares.to_series().to_list() == [1.0, 1.0, 1 - 1e-6, 0.5, 0.0]


def test_group_capacity_counts_the_members_that_published():
    published = [True] * HOURS
    published[4] = False  # B publishes no row at hour 4
    network = [
        Node("A", [40.0 + h for h in range(6)], [100.0] * 6, plant="P1"),
        Node(
            "B",
            [140.0 + h for h in range(5)],
            [300.0] * 5,
            published=published[1:6],
            plant="P1",
            offset=1,
        ),
    ]
    frame = run_target_chain(network).silver_frames["node_hour"]

    # A alone, both, both, both, B silent, both; then the group has retired.
    assert column(frame, "capacity_mw") == [100, 400, 400, 400, 100, 400, *[None] * 6]
    # MW = capacity factor × capacity on a scored hour.
    assert column(frame, "target_capacity_factor")[2] * 400 == pytest.approx(42 + 141)
    schemas.NodeHour.validate(frame)


def test_group_sums_present_members_and_scores_only_complete_hours():
    gen_a = [40.0 + h for h in range(HOURS)]
    gen_b = [140.0 + h for h in range(HOURS)]
    gen_b[3] = None  # B's value is missing at hour 3
    limit_a = [None] * HOURS
    limit_a[5] = 80.0  # A limited, so not in the main score at hour 5
    network = [
        Node("A", gen_a, [100.0] * HOURS, limit=limit_a, plant="P1"),
        # B starts at hour 2: before that the group has one expected member.
        Node("B", gen_b[2:], [300.0] * (HOURS - 2), plant="P1", offset=2),
    ]
    frame = run_target_chain(network).silver_frames["node_hour"]

    assert frame["stable_group"].unique().to_list() == ["A"]
    assert column(frame, "members_expected")[:3] == [1, 1, 2]
    assert column(frame, "input_capacity_factor")[0] == pytest.approx(0.40)
    assert column(frame, "target_capacity_factor")[0] == pytest.approx(
        0.40
    )  # A alone, complete
    assert column(frame, "input_capacity_factor")[2] == pytest.approx((42 + 142) / 400)
    assert column(frame, "target_capacity_factor")[2] == pytest.approx((42 + 142) / 400)

    # Hour 3: B missing. Inputs use A, with its share; no target.
    assert column(frame, "input_capacity_factor")[3] == pytest.approx(0.43)
    assert column(frame, "share_present")[3] == pytest.approx(100 / 400)
    assert column(frame, "target_capacity_factor")[3] is None
    assert column(frame, "target_capacity_factor_train")[3] is None

    # Hour 5: A limited on both half-hours; the estimate (here its output) trains.
    assert column(frame, "limited_share")[5] == pytest.approx(100 / 400)
    assert column(frame, "target_capacity_factor")[5] is None
    assert column(frame, "target_capacity_factor_train")[5] == pytest.approx(
        (45 + 145) / 400
    )


def test_a_silent_member_lowers_no_input_share_but_blocks_targets():
    published = [True] * HOURS
    published[4] = published[5] = False  # B publishes no row at hours 4-5
    limit_a = [None] * HOURS
    limit_a[4] = 80.0
    network = [
        Node(
            "A",
            [40.0 + h for h in range(HOURS)],
            [100.0] * HOURS,
            limit=limit_a,
            plant="P1",
        ),
        Node(
            "B",
            [140.0 + h for h in range(HOURS)],
            [300.0] * HOURS,
            published=published,
            plant="P1",
        ),
    ]
    frame = run_target_chain(network).silver_frames["node_hour"]

    # At T, a silent member cannot be told from a retired one: inputs see A only.
    assert column(frame, "members_expected")[4] == 2
    assert column(frame, "members_published")[4] == 1
    assert column(frame, "share_present")[4] == pytest.approx(1.0)
    assert column(frame, "limited_share")[4] == pytest.approx(1.0)
    assert column(frame, "input_capacity_factor")[5] == pytest.approx(0.45)
    # Targets may look ahead: B is expected over its span, so no score.
    assert column(frame, "target_capacity_factor")[5] is None
    assert column(frame, "target_capacity_factor_train")[5] is None
    assert column(frame, "target_capacity_factor")[6] == pytest.approx((46 + 146) / 400)


def test_node_hour_is_a_complete_grid_with_padding():
    network = [Node("A", [50.0 + h for h in range(6)], [100.0] * 6)]  # retires
    frame = run_target_chain(network).silver_frames["node_hour"]

    assert frame.height == HOURS
    assert column(frame, "members_expected")[6:] == [0] * 6
    assert frame["input_capacity_factor"][6:].null_count() == 6


# --- No leakage (CLAUDE.md, D-038) ----------------------------------------------


def leakage_network() -> list[Node]:
    """Look-ahead traps around hour 4: a stuck run starting at hour 3, capacity
    rising after it, an output above capacity that the later capacity explains,
    a node silent at hour 3 and retiring after hour 5. Limits have all three
    reasons, so the columns per reason are not just zeros."""
    gen = [40.0, 41.0, 42.0, 30.0, 30.0, 30.0, 30.0, 44.0, 45.0, 46.0, 47.0, 48.0]
    gen[2] = 110.0  # above 100 MW, explained by the 200 MW from hour 7
    cap = [100.0] * 7 + [200.0] * 5
    limit = [None] * HOURS
    limit[4] = 50.0
    return [
        Node("A", gen, cap, limit=limit, plant="P1"),
        # B is silent at hour 3 and retires after hour 5. Its limits are far above
        # its output, so no run of it counts as held at the limit.
        Node(
            "B",
            [10.0 + h for h in range(6)],
            [50.0] * 6,
            limit=[None, 40.0, None, None, None, (None, 40.0)],
            reason=["ENE", "CNF", "ENE", "ENE", "ENE", "REL"],
            published=[True, True, True, False, True, True],
            plant="P1",
        ),
    ]


def test_every_column_is_declared_as_input_or_target():
    tables = {"ons_node_hour": schemas.OnsNodeHour, "node_hour": schemas.NodeHour}
    keys = {"ons_node_hour": {"node", "time"}, "node_hour": {"stable_group", "time"}}

    for table, schema in tables.items():
        inputs, targets = set(INPUT_COLUMNS[table]), set(TARGET_COLUMNS[table])
        assert not inputs & targets
        assert inputs | targets | keys[table] == set(schema.to_schema().columns)


def test_leakage_network_exercises_every_reason():
    frames = run_target_chain(leakage_network()).silver_frames

    for table, columns in (
        ("ons_node_hour", REASON_COLUMNS),
        ("node_hour", SHARE_COLUMNS),
    ):
        assert all(frames[table][c].max() > 0 for c in columns)


@pytest.mark.parametrize("cut", range(1, HOURS))
def test_inputs_do_not_change_when_later_data_is_removed(cut):
    full = run_target_chain(leakage_network()).silver_frames
    config = replace(CONFIG, study_end_local=START + timedelta(hours=cut))
    truncated = run_target_chain(leakage_network(), config).silver_frames

    for table, columns in INPUT_COLUMNS.items():
        keys = (
            ["node", "time"] if table == "ons_node_hour" else ["stable_group", "time"]
        )
        expected = full[table].join(truncated[table].select(keys), on=keys, how="semi")
        assert truncated[table].height > 0
        assert (
            truncated[table]
            .select(*keys, *columns)
            .equals(expected.select(*keys, *columns))
        ), f"{table} inputs change when data after hour {cut} is removed"


def test_target_flags_do_look_ahead():
    """The decided D-032 forms use later hours, which is why inputs do not."""
    full = run_target_chain(leakage_network()).silver_frames["ons_node_hour"]
    config = replace(CONFIG, study_end_local=START + timedelta(hours=4))
    cut = run_target_chain(leakage_network(), config).silver_frames["ons_node_hour"]

    a_full = full.filter(pl.col("node") == "A")
    a_cut = cut.filter(pl.col("node") == "A")
    assert column(a_full, "stuck_value")[3] is True  # run of 4 from hour 3
    assert column(a_cut, "stuck_value")[3] is False  # only 1 hour of it known
    assert column(a_full, "above_capacity")[2] is False  # explained by hour 7
    assert column(a_cut, "above_capacity")[2] is True
