# Gold layer: architecture, components and exit criteria

**Status** (updated on `gold` at each merge):

| Component | Branch | Status |
|---|---|---|
| G0 decisions | `gold` | `Done` 2026-12-14 |
| G1 silver change | `gold-silver` | `Done` 2026-12-14 (merged straight to `main`, PR #7) |
| G2 store, G4 static arrays | `gold-store` | `Done` 2026-12-14 (merged into `gold`, PR #9) |
| G3 hourly arrays, G5 build and acceptance | `gold-build` | `Done` 2026-12-14 (merged into `gold`, PR #10) |

**Results**
- **G2:** the exit criteria are covered by `tests/gold/test_store.py`, which passes.
- **G4, on real silver:** 152 groups in silver's order; distance symmetric with a zero diagonal, within 0.0002 km of `eda.silver.group_pairs` over 11,476 pairs; bearing NaN only on the diagonal. Over 1,080 RN → CE pairs the median bearing is 300°, and 99.8% lie between west and north-west (247.5–337.5°). The due-east case is in `tests/gold/test_static.py`.
- **G3, on real silver:** 12 channels on 44,568 h × 152 groups; `exists` has 6,227,880 true hours. The truncation test is in `tests/gold/test_hourly.py`.
- **G5, on real silver:** the split lengths match; coverage is within 0.1 points of §4's table (`targets/training` on train reads 89.4%, not 89.5%).
- **S1–S8, on `gold` after PR #10** (content hash `9d41d2c7…`, format version 2, 478 tests pass):

| # | Result |
|---|---|
| S1 | All 12 channels equal silver on 6,774,336 group-hours, with matching nulls |
| S2 | Truncation test passes |
| S3 | Forced rebuilds gave the same content hash; an unchanged build was skipped |
| S4 | Persistence RMSE on train matches silver for h = 1–12 |
| S5 | A copy of the real gold verifies; a changed byte in it is caught |
| S6 | 33 s under the 2.2 GB cap; 292 MB on disk |
| S7 | `tests/gold/test_model_views.py` passes |
| S8 | D-040 is final; ROADMAP.md and CLAUDE.md are updated |

- **Changed after review:** `verify()` also checks the content hash (split ranges and axis labels); gold is verified before a build is skipped; silver built from an older version of its inputs is refused.

## Context
Silver is done and the gold design was confirmed with the professor (2026-12-11). Gold will be built in **several separate sessions**, so they need one spec that fixes the format, the interfaces between components, and what "done" means. Gold must serve every model in the paper unchanged.

G0 recorded the decisions (D-040 in [DECISIONS.md](DECISIONS.md)). G1–G5 run in three sessions, one per branch (§5), starting from this file. Approved by the user on 2026-12-14.

**In scope:** the silver change gold needs, and the gold arrays with their reader and checks.
**Out of scope (later plan):** PyTorch loader, scalers, edge builders, training loop, ERA5 grid-cell data (the format supports it), terrain data.

## 1. Decisions this plan rests on
| Topic | Decision | Where |
|---|---|---|
| Shape | Dense arrays on one hourly UTC axis, float32 | D-002 |
| Layout | **One `.npy` per channel**, `[T, N]`, found by name | D-040 (new) |
| Missing values | **NaN on disk.** The loader fits scalers on real values, scales, then fills 0; `share_present = 0` signals it | D-040, refines D-002 |
| Build | **A list of channels and one generic build**; all of gold is rebuilt and swapped in together | D-040 |
| Folds | One time axis, splits as metadata, **nothing fitted is stored** | D-002, D-020 |
| Windows | Sliced by index, never materialised | D-008 |
| Edges | Not stored: only ERA5 wind, distance and bearing | D-004 |
| Ramp-up | Not masked, not excluded from scoring; capacity in MW is stored as an input | D-032, D-039 |
| Faulty wind | Only the 56 flagged plant-months | D-032 |
| Curtailment reason | Three past-only input channels (CNF, ENE, REL) | D-018 |
| Target scale | **Open** (CF or MW); gold supports both | D-039 |

## 2. Architecture
**Principle:** what differs only in *values* is data (hourly channels, in a registry); what differs in *behaviour* is a function (node geometry).

```
silver/node_hour, node_weather_hour ──► hourly.py ─┐
silver/nodes ─────────────────────────► static.py ─┼► build.py ► checks.py ► swap ► gold/
channels.py (registry) ────────────────────────────┘                                │
                                                     store.py (reader) ◄────────────┘
```

Code in `src/scripts/gold/`, run with `uv run python -m scripts.gold [--force] [--save-log]`:

| Module | One responsibility |
|---|---|
| `channels.py` | `ChannelSpec` and the registry `CHANNELS` |
| `hourly.py` | silver long table → `[T, N]` array, for any spec |
| `static.py` | node table, distance and bearing |
| `store.py` | file format, metadata, and the reader `GoldStore` |
| `checks.py` | checks that must pass before the swap |
| `build.py`, `__main__.py` | order, fingerprint, staging, swap; command line |

### Files
T = 44,568 hours (2021-10-01 04:00 → 2026-11-01 03:00 UTC), N = 152 usable groups. About 0.3 GB.

```
gold/
  _gold_meta.json
  axes/time.npy            [T] datetime64[s], UTC, end of the hour
  axes/nodes.parquet       N rows; row k is column k of every array
  inputs/<channel>.npy     [T, N]
  targets/<channel>.npy    [T, N]
  weather/<channel>.npy    [T, N]
  static/<name>.npy        [N, N], indexed [dst, src]
```

| Array | Unit | Source in silver | Missing |
|---|---|---|---|
| `inputs/capacity_factor` | – | `input_capacity_factor` | NaN |
| `inputs/capacity_mw` | MW | `capacity_mw` (new) | NaN |
| `inputs/share_present` | 0–1 | `share_present` | 0 |
| `inputs/limited_share` | 0–1 | `limited_share` | 0 |
| `inputs/limited_share_{cnf,ene,rel}` | 0–1 | new columns | 0 |
| `inputs/exists` | bool | has published by t (running "or" of `members_published > 0`) | never |
| `targets/measured` | – | `target_capacity_factor` (main score) | NaN |
| `targets/training` | – | `target_capacity_factor_train` | NaN |
| `weather/u100`, `weather/v100` | m/s | `node_weather_hour` | NaN |
| `static/distance_km` | km | `nodes` positions | diagonal 0 |
| `static/bearing_deg` | ° from north, src → dst | `nodes` positions | diagonal NaN |

- **Shares are 0, not NaN, where silver is null:** nothing is present or known to be limited there (D-018, D-038).
- **`exists` uses only the past.** The earlier proposal, `members_expected > 0`, looks ahead (a span ends at the last row). They differ on 24 group-hours: `CJU_BAALV` has no expected member on 2022-05-31 (local), inside its span, and `exists` stays true there.
- **Node order:** `stable_group`, ascending. `nodes.parquet` holds `stable_group`, `region`, `state`, `latitude`, `longitude`, `position_source`, `prevailing_from_deg`.
- **The 7 groups without a SIGEL direction stay null.** ERA5's train-mean stand-in is fitted, so the edge builder computes it. *2026-12-15 (MODEL_PLAN, D-041):* it is computed in loader fitting with every other fitted value, on the run's fit range, and passed to the edge builder through `StaticContext.prevailing_from_deg`.
- **`[dst, src]`** matches D-006's edge masks. The EDA has four geometry versions, two of which disagree, so this one is tested.

### Model-agnostic by design
**Rule:** gold holds no choice that belongs to one model or one run: no window length, horizon, scaler, fill value, adjacency, calendar encoding or tensor order. Each model gets a thin adapter in the later loader; gold never changes for a model.

| Model | Reads from gold | Its adapter adds | Covered |
|---|---|---|---|
| Persistence variants, climatology, AR (D-024, D-025) | `capacity_factor`, `targets/`, `time` | month-hour means fitted on the training range | yes |
| No-graph MLP / LSTM (ladder 1) | `inputs/`, `targets/` | windows `[B, L, N, F]` | yes |
| DCRNN, AGCRN | + `distance_km` (DCRNN) | `[B, L, N, F]`, distance kernel | yes |
| Graph WaveNet | + `distance_km` (optional) | `[B, F, N, L]` | yes |
| Distance graphs (ladder 2, 3) | + `distance_km` | kernel, fixed or learned | yes |
| Fixed direction (ladder 4) | + `bearing_deg`, `prevailing_from_deg`, `weather/` | ERA5 train-mean direction for 7 groups | yes |
| Hourly ERA5 edges (ladder 5, 6) | + `weather/` | alignment, along- and crosswind distance, decay | yes |
| Weather as features (D-026); lagged ERA5 (D-023) | + `weather/`, `time` | local hour; a shift in time | yes |
| **Weather nodes (ladder 7, D-019); back-trajectories (D-036)** | **ERA5 on grid cells** | – | **not yet: data missing, format ready** |

- **Grid cells are added only after the 31 December go/no-go**, as a `cells/` folder with its own cell axis on the same time axis. For this, every array declares **named axes** (`("time", "node")`, later `("time", "cell")`), and the store never assumes `[T, N]`.
- **All models in a comparison get the same input channels** (D-018).
- **Published baselines** cannot skip a group before it exists: they see zeros there, and the same target mask applies to every model. Their tensor orders above are from memory; check them when adapting the code.

### Interfaces (fixed here, so sessions can work apart)
```python
@dataclass(frozen=True, kw_only=True)
class ChannelSpec:
    role: Literal["inputs", "targets", "weather"]
    name: str
    table: str            # silver table
    column: str           # silver column
    unit: str
    axes: tuple[str, ...] = ("time", "node")
    description: str
    null_value: float | None = None                          # None: keep NaN
    finish: Callable[[np.ndarray], np.ndarray] | None = None # past-only; `exists`

def hourly_array(spec, reader, time, nodes) -> np.ndarray          # [T, N]
def node_table(reader) -> pl.DataFrame                             # N rows
def geometry(nodes: pl.DataFrame) -> dict[str, np.ndarray]         # [N, N]

class GoldStore:                       # numpy + polars only, no torch
    open(root, mmap=True) -> GoldStore # refuses an unknown format version
    time; nodes; content_hash
    split(name) -> slice               # "train", "validation", "test"
    names(role) -> list[str]
    array("inputs/capacity_factor") -> np.ndarray   # read-only
    verify() -> None                   # checksums and content hash, e.g. after a copy
```

**`_gold_meta.json`:** format version; build fingerprint (silver fingerprints, registry, code hash); **`content_hash`** over the axis labels, all array checksums and the split index ranges (non-overlapping, in time order); per array its named axes, shape, dtype, unit, role, description, missing count and SHA-256; git commit; raw download-time ranges carried from silver.

Training runs record `content_hash`, not the build fingerprint: it changes only when the data or the splits do, so a comment edit does not invalidate checkpoints (D-015).

### Rules the later loader must follow
1. Fit scalers on finite values of the run's training range, scale, then fill 0.
2. Read `targets/` only as targets, and mask with `isfinite`.
3. At origin T use only indices ≤ T; drop samples whose targets cross a split boundary (D-020).
4. MW = `capacity_factor × capacity_mw`. For targets this is exact on every scored hour.
5. ERA5 is missing for the last 4 hours of test.

### Adding something later
- **Hourly channel:** a silver column and one registry entry.
- **Terrain:** a new `static/<name>.npy` of shape `[N]`, the same for every model.
- **Weather nodes (D-019):** `axes/cells.parquet` and a `cells/` folder; no existing array changes.

## 3. Definition of success
Gold is **done when all of these hold**, each checked by a command or a test:

| # | Criterion | Check |
|---|---|---|
| S1 | **Faithful** | Every value equals silver's as float32 on all 6,774,336 group-hours, and missing counts match |
| S2 | **No leakage** | Removing data after T changes no input or weather value at or before T; nothing fitted is stored; inputs and targets are in separate folders |
| S3 | **Reproducible** | Two forced builds give the same `content_hash`; an unchanged build is skipped |
| S4 | **Usable alone** | Persistence RMSE for h = 1–12 on train, computed only through `GoldStore`, matches a direct silver query within 1e-5 |
| S5 | **Portable** | `verify()` passes on a copy in another folder and fails on a changed byte |
| S6 | **Affordable** | Build under 2 min and the 2.2 GB cap; under 0.5 GB on disk |
| S7 | **Model-agnostic** | For every covered row of the model table, a test builds that model's inputs from `GoldStore` alone, with the right shapes and no change to gold; a synthetic `("time", "cell")` array is stored and read beside the others |
| S8 | **Documented** | D-040 is final, the roadmap is updated, and CLAUDE.md has the build command |

## 4. Components
```
G0 decisions ─┬► G1 silver change ──► G3 hourly arrays ─┐
              └► G2 store ─┬────────► G3                ├► G5 build and acceptance
                           └────────► G4 static arrays ─┘
```
They are grouped into three branches, one session each (§5): **G1**, then or alongside it **G2 + G4**, then **G3 + G5**.

**Every component also needs:** `ruff format`, `ruff check` and `pytest` pass; tests run on synthetic data; the work is committed on its branch and merged into `gold` as in §5.

### G0 · Record the decisions (done)
This file, D-040, and the amendments to D-002, D-018, D-032 and D-039.

### G1 · Silver change and rebuild
Files: `src/scripts/silver/{config,target,schemas}.py`, new `silver/splits.py`, `tests/silver/`.
1. **Before any edit,** save the baseline to the scratchpad: the 8 metadata files and the `ons_node_hour` rows of the four plants' nodes.
2. **Faulty wind:** list the 56 plant-months in `SilverConfig` and apply them in `build_ons_node_halfhour`, to both the valid-wind count and the wind sum. **Do not put them in `valid_wind_reading`:** notebook 11 uses it to detect the faults and would stop seeing them.
   - Months are local (ONS clock), matched by plant and month:
   - `BAEJAB` (21): 2022-07…2023-02, 2023-04, 2023-05, 2023-08…2024-03, 2024-07…2024-09
   - `MAEDS2` (28): 2021-10…2022-05, 2022-07…2023-06, 2023-09…2024-04
   - `PEEPF2` (5): 2022-02, 2022-03, 2022-10, 2023-01, 2023-02
   - `PISR03` (2): 2024-01, 2024-08
   - Caveat to record: 6 months inside `BAEJAB`'s fault stay valid, by the user's choice.
3. **Curtailment reason:** `limited_halfhours_{cnf,ene,rel}` in `ons_node_hour`, then `limited_share_{cnf,ene,rel}` in `node_hour`, weighted like `limited_share`.
4. **Capacity:** `capacity_mw` in `node_hour`, over the members that published at that hour (past only, like `share_present`).
5. **Shared definitions:** move `SPLITS` and `split_of` from `scripts.eda.silver` to `silver/splits.py` (re-exported, since ten notebooks may use them); declare input and target columns once in `schemas.py` and use that in the leakage test.

**Exit:**
- All 8 tables rebuild under the memory cap.
- Changes in `ons_node_hour` are confined to the listed plants' nodes and months, and equal what `plant_wind.faulty_impact` predicts from the baseline.
- The three reason shares sum to `limited_share` (within 1e-9) on every group-hour.
- `capacity_mw` is positive wherever an input or target exists.
- The leakage test covers the new columns.

### G2 · Storage format and reader
Files: `gold/store.py`, `gold/channels.py` (the `ChannelSpec` type only), `tests/gold/`. Needs no silver data.
- Write arrays, metadata and checksums to a staging folder; implement `GoldStore`.
- Reuse `utils.files.swap_into_place`, `utils.provenance.sha256_file` and `DataPaths.gold`.

**Exit:**
- A synthetic gold round-trips exactly (values, NaN, dtypes, order).
- `verify()` catches a changed byte, a missing file and a wrong shape.
- An unknown format version is refused, and arrays are read-only.
- Arrays on two different entity axes (node and cell) live in one store; a shape that disagrees with its axes is refused.
- Importing the reader does not import torch, scikit-learn or the EDA package.

### G3 · Hourly arrays (needs G1, G2)
Files: `gold/channels.py` (registry), `gold/hourly.py`.
- Read one monthly part at a time into a preallocated `[T, N]` array. Parts are already sorted by group and hour, so this is a reshape, **but check the keys** rather than assume the order.
- Cast to float32, null → NaN or the spec's `null_value`.

**Exit:**
- All 12 channels are built; a shuffled or incomplete part raises an error.
- S1 holds on the real data.
- `exists` has 6,227,880 true hours.
- `share_present == 0` exactly where `capacity_factor` is NaN.
- S2's truncation test passes from synthetic bronze through silver to gold (reuse `tests/silver/silver_synthetic.py`).

### G4 · Static arrays (needs G2)
Files: `gold/static.py`.
- Node table from silver `nodes` (usable only); geometry from `utils.geo.haversine_km` and `bearing_deg`.

**Exit:**
- 152 rows, in the same order as silver's group order.
- Distance is symmetric with a zero diagonal, and matches `eda.silver.group_pairs`.
- **Direction test:** for a source due east of a destination, `bearing_deg[dst, src]` is about 270°; a real RN → CE pair points west to north-west.

### G5 · Build, checks and acceptance (needs G1–G4)
Files: `gold/{build,checks,__main__}.py`.
- Run the checks on the staging folder; swap only if all pass, so a failed build leaves the old gold in place.
- Reproduce silver's coverage over active hours, within 0.1 points of notebook 08 (the rebuild moves it slightly):

| | train | validation | test |
|---|---|---|---|
| `targets/measured` | 83.8% | 57.9% | 55.2% |
| `targets/training` | 89.5% | 90.4% | 95.6% |
| `inputs/capacity_factor` | 96.0% | 98.5% | 98.2% |

- Split lengths: 27,048, 8,760 and 8,760 hours.

- **Model views** (`tests/gold/test_model_views.py`, S7): small numpy functions that build each covered model's inputs from a synthetic gold. They live in the tests, not the package: the real adapters belong to the loader plan. This proves the data is sufficient; that the models train is proved by the loader's smoke test.

**Exit:** S1–S8 all hold, reported with the command output. At the merge, the results go into this file and the build command into CLAUDE.md (S8). This closes the "shared gold layer" item of phase 5; the loader plan comes next.

## 5. Sessions and branches
**Three branches, one session each.** Five would add more merging than parallel work, because the gold components are small and depend on each other.

| Branch | Components | Starts from | May edit |
|---|---|---|---|
| `gold-silver` | G1 | `gold` after G0 | `src/scripts/silver/`, `src/scripts/eda/silver.py` (moved imports), `tests/silver/` |
| `gold-store` | G2, then G4 | `gold` after G0 | `src/scripts/gold/{store,channels,static}.py`, `tests/gold/` |
| `gold-build` | G3, then G5 | `gold` after both are merged | `src/scripts/gold/`, `tests/gold/`, `pyproject.toml` (test path) |

`gold-silver` and `gold-store` touch no common file, so they can run at the same time or one after the other. `gold` then goes to `main` in **one pull request**, as with bronze and silver.

### Start a branch
**One at a time (simplest):** in the main folder, `git switch -c gold-silver gold`.

**Two at once:** give the second branch its own folder (a git worktree), or the two sessions overwrite each other's files and fail each other's tests.
```
git worktree add ../wfg-gold-store -b gold-store gold
cd ../wfg-gold-store && uv sync
```
Data is not in git, so point the new folder at the existing data in its `.claude/settings.local.json` (gitignored), then open the folder in a new VS Code window:
```json
{"env": {"WIND_GNN_DATA_ROOT": "/home/ianba/wind_forecasting_gnn/src/data"}}
```

### Prompt for each session
> Read `src/docs/GOLD_PLAN.md`. You are on branch `<branch>`: implement `<components>` only, editing only the files §5 allows. Stop at the exit criteria and report each one with its output. Do not merge.

### Rules while branches are open
1. **Data is shared by all branches.** Only `gold-silver` runs `scripts.silver`, and only `gold-build` runs `scripts.gold`. After G1's rebuild, running `scripts.silver` from a branch without G1 would overwrite the new silver with the old version.
2. **`gold-store` and `gold-build` do not edit `silver/` or `utils/`:** silver's fingerprint covers both folders, so an edit there forces a rebuild.
3. **One heavy command at a time** (silver or gold build, real-data checks). The machine has 2 cores and 3.9 GB of RAM; close the other window if memory is short.
4. **Commit the code before the final build,** so the metadata records a clean commit rather than `-dirty`.
5. **Branches do not edit `GOLD_PLAN.md`, `DECISIONS.md`, `ROADMAP.md` or `CLAUDE.md`;** that avoids merge conflicts. They are updated on `gold` at each merge.
6. **A change to the spec is asked first,** then made on `gold` and recorded in D-040.

### Finish a branch
1. All exit criteria are met, and `/code-review` has run in a **fresh** session with its findings fixed.
2. In the main folder:
```
git switch gold
git merge --no-ff gold-silver
uv run pytest
```
3. On `gold`, set the component's status in `GOLD_PLAN.md` with its results, and commit.
4. If the other branch is still open, bring it up to date from its own folder: `git merge gold`.
5. Clean up: `git worktree remove ../wfg-gold-store` (if used) and `git branch -d gold-store`.

**After G5:** push `gold` and open one pull request to `main`. Pushing and opening it wait for the user's go.

**Schedule:** gold's window ended on 13 December. Target: G1 and G2 + G4 on the 14th and 15th, G3 + G5 on the 16th.

## 6. Verification
End to end, after G5:
```
uv run pytest
systemd-run --user --scope -p MemoryMax=2200M -p MemorySwapMax=0 uv run python -m scripts.silver
systemd-run --user --scope -p MemoryMax=2200M -p MemorySwapMax=0 uv run python -m scripts.gold --force
uv run python -m scripts.gold      # must report "up to date, skipped"
```
