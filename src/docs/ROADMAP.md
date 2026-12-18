# Roadmap

Phases from data to paper. Each phase has a target window, a status and exit criteria: the phase is done when everything in its exit criteria exists. Design choices are in [DECISIONS.md](DECISIONS.md) (`D-NNN`), tools in [TECHSTACK.md](TECHSTACK.md).

- **Goal:** IJCNN 2027 submission, deadline at the end of January 2027 (exact date to be confirmed).
- **Dates are targets, not commitments.** Move them when needed and note why in the phase.
- **Phase status:** `Not started` · `In progress` · `Done`. Update it at the end of each session.
- **Weather and other features** are prepared in every data phase (1–5) alongside the ONS data. Node features are not all decided yet.

## Current position
*Updated 2026-12-17.*

**M4 (training engine, PR #23) and M8 (MLP and LSTM baselines without a graph, PR #24) are done** ([MODEL_PLAN.md](MODEL_PLAN.md) has their reports). M5 + M7 (evaluation, fitted baselines) are built on `model-eval`, not yet merged. **Next:** merging `model-eval`, then M6 (runs: Hydra, W&B, environments) and wave 3.

*Previous update (2026-12-16):*

**M1 (foundation), M2 (loader) and M3 (edge builders and decays, PR #18) are done** (phase 5, [MODEL_PLAN.md](MODEL_PLAN.md): status table and exit-criteria reports): the foundation (PR #13) and the loader with its capacity history (PRs #16 and #17, post-merge review fixes included). On `model`, `uv run pytest` gives 650 passed, with the real gold. Through the loader, persistence reproduces gold's score within 1e-5, full gold takes 382 MB on the device and a dev epoch takes 0.4 s on CPU. **Next: the rest of wave 1**, M4 (training engine) and M5 + M7 (evaluation, fitted baselines), then the rest of waves 2 and 3.

**Process (2026-12-16):** PRs of the modelling stage go into `model`, not `main`; PRs #16 and #17 went into `main` by mistake, and `model` was brought up to date with it. `model` reaches `main` after M11, on the user's go.

**Schedule:** unchanged: the component waves Dec 16–21, integration Dec 22–23, phase 6 runs from about Dec 23. M1 finished a day early (Dec 15) and M2 on the first day of its wave (Dec 16).

*Previous update (2026-12-15):*

**Gold is merged into `main` (PR #12), and the plan for the rest of phase 5 is approved:** [MODEL_PLAN.md](MODEL_PLAN.md) (D-041) on branch `model`. It covers the loader, edge builders and decays, training loop, evaluation, Hydra and W&B runs on both machines, every baseline (five fitted, MLP, LSTM, Graph WaveNet, MTGNN, AGCRN, DCRNN) and a v0 of the proposed model, with a global definition of success (S1–S13) and exit criteria per component. **Next: M1 (foundation) on `model-foundation`**, then the components in three waves of 2–3 parallel worktree sessions.

**Decided with the user (2026-12-15):** PyG edge lists for the proposed model and dense PyTorch for the baselines (D-006, D-016 amended); edge builder and decay as separate choices, the learned decay mainly on the sparse wind graph (D-035, D-037 amended); four GNN baselines (D-025); einops as a core dependency. **Open:** StemGNN and FourierGNN as further baselines (D-025), to decide with the professor by Dec 19.

**Schedule:** M1 on Dec 16, the component waves Dec 16–21, integration Dec 22–23. Phase 6 runs therefore start around Dec 23 instead of Dec 14; phase 7 keeps the Jan 10 freeze and starts with v0 already built.

*Previous update (2026-12-14):*

**Phases 3 and 4 are done, and so are the gold arrays** (first part of phase 5): [GOLD_PLAN.md](GOLD_PLAN.md) (D-040) is met on branch `gold`, with its results there. `gold` still has to reach `main`. **Next: the plan for the rest of phase 5** (loader, edge builders, training loop, evaluation).

**Settled with the professor and the user (2026-12-11):** gold design (D-002, D-008), final runs refitted on train + validation (D-021), metrics by hour of day and season (D-022), capacity history as an input with ramp-up hours kept in scoring (D-032, D-039), a list of plant-months with faulty wind (D-032), and a test of terrain variables (D-018). **Added on 2026-12-14:** the gold layout and build (D-040) and the curtailment reason as an input (D-018). The target scale stays open (D-039).

**Schedule:** the gold arrays were finished on 14 December, against a target of 16 December. Phase 6 (baselines) was due to start on 14 December and waits for the loader and training loop.

*Previous update (2026-12-08):*

**Phase 4 (silver EDA) starts on branch `silver_eda`.** Phases 1–3 are merged into `main` (PRs #1–#4): bronze for 19 sources, the bronze EDA with its decisions, and silver. Two items stay open from earlier phases, neither blocking: the ONS download-date manifest (phase 1) and the compute budget D-015 (phase 2; proposed 2026-12-09, server access tested 2026-12-10, waits on the phase-5 smoke test). Next after the silver EDA: the paper-claim questions deferred until after silver (D-035–D-037, the D-019 upwind-ocean check), then gold.

**Schedule:** about one day behind the targets (silver finished Dec 7, one day past its window). The silver EDA's window (Dec 7–9) overlaps gold's (Dec 7–13), so gold starts as soon as the silver EDA's exit criteria are met.

Phase 2 (done except D-015, merged in PR #3, 2026-12-05). The EDA is organized by question (D-031): notebooks in `src/notebooks/`, code in `scripts.eda`, figures in `src/data/figures/`, per-source profiles from `python -m scripts.eda.profile`. Done: `01_time_conventions` (ONS timestamps are Brasília legal time and label the interval start, D-030 decided) `02_node_definition` (nodes are stable groups of ONS nodes, D-007 decided) `04_curtailment` (a mask would remove 43% of test node-hours, mostly in daylight; options for D-022 recorded) `03_target_quality` (cleaning rules masking 1.7–4.5% of node-hours, D-032 decided) and `05_inmet` (few usable stations near the farms, leaning no-go for D-019; INMET time convention and rules, D-033 proposed; ONS clock confirmed for 2021–2026) and `07_spatiotemporal_structure` (train only: leaders sit upwind of followers in 74–92% of node pairs, supporting directed weather edges).

`06_era5` (ERA5 covers every node and its clock checks out; bilinear and nearest cell nearly equal; leads follow the hourly direction weakly; D-034 decided) is also done.

**Open questions for the user** (to review together): none from the review sheet except D-015 (proposed 2026-12-09: ladder on the IME server, GNN baselines on Colab, plan size set by the phase-5 run time; server access tested 2026-12-10, waits on the phase-5 smoke test), in [EDA_DECISION_REVIEW.md](EDA_DECISION_REVIEW.md); every other item, including D-003, D-006 and D-021, is decided (2026-12-05). Proposed from the user's edge ideas (2026-12-05): D-035 (how edges use the wind), D-036 (back-trajectories), D-037 (the edge-source ablation). Pending the user's go: the upwind-ocean check for D-019. Deferred by the user until after silver (2026-12-05): how the paper shows the hourly-weather claim given `06` §6, D-037's core steps, D-035/D-036.

**Silver (phase 3) is done** and merged (PR #4, D-038): eight tables from `uv run python -m scripts.silver`, 2.5 min under the memory cap, with pandera contracts, a no-leakage test (inputs unchanged when later data is removed) and timezone tests; 208 tests pass. D-038's open points are settled (input shares count published members only; targets above capacity kept).

**Plan change (2026-11-24):** the weather data arrives later than phase 1 planned. Instead of waiting, the ONS + SIGEL stream (capacity factor, curtailment, registries, turbines) goes ahead through phases 2 and 3: bronze EDA, data decisions, silver. ERA5 and INMET join each phase when they arrive, so their work is the remaining half rather than the whole.

## Overview

| # | Phase | Target | Status |
|---|---|---|---|
| 1 | Bronze layer | Nov 23 – Nov 29 | `In progress` |
| 2 | Bronze EDA and data decisions | Nov 25 – Dec 3 (ONS + SIGEL first) | `In progress` |
| 3 | Silver layer | Nov 28 – Dec 6 (ONS + SIGEL first) | `Done` |
| 4 | Silver EDA | Dec 7 – Dec 9 | `Done` |
| 5 | Gold layer and infrastructure | Dec 7 – Dec 13 (gold arrays: done Dec 14; modelling code: Dec 16 – 23) | `In progress` |
| 6 | Baselines | Dec 23 – Dec 30 (was Dec 14 – 20) | `Not started` |
| 7 | Proposed model (iterated on validation) | Dec 23 – Jan 10 (v0 built in phase 5) | `Not started` |
| 8 | Edge-source comparison | Jan 11 – Jan 17 | `Not started` |
| 9 | Final evaluation on test | Jan 18 – Jan 24 | `Not started` |
| 10 | Writing and submission | Jan 25 – Jan 31 | `Not started` |

Start drafting the related-work, data and method sections in December, alongside phases 4–7.

## Phases

### 1. Bronze layer
- **Work:**
  - download the weather data into `raw/` (ERA5 per-node extracts per D-003, INMET), alongside the ONS data
  - a download-date manifest for every raw file
  - bronze per source: raw files concatenated with dtype/schema checks (D-001); outputs sorted (D-011)
- **Exit criteria:** bronze exists for every source, the manifest exists, and the bronze tests pass.
- **Progress (2026-11-24):** bronze pipeline built (D-028) with Parquet and ArcGIS readers; bronze exists for all ONS and SIGEL sources; 46 tests pass. Remaining: ERA5 and INMET readers and bronze, the ONS download-date manifest.
- **Progress (2026-11-26):** INMET readers and bronze built (D-028, 2026-11-26 entry): `inmet_horario` 82,187,136 rows, `inmet_estacoes` 9,617 rows, no duplicate keys. Readers now yield chunks, and specs declare a `TextEncoding`. 67 tests pass. Remaining: ERA5 reader and bronze, the ONS download-date manifest.
- **Progress (2026-12-03):** ERA5 reader and bronze built (D-028, 2026-12-03 entry): `era5_nordeste` 379,333,296 rows, `era5_sul` 191,378,160, `era5_contexto` and `era5_contexto_850` 1,477,190,448 each, no duplicate keys; 131 tests pass. Remaining: the ONS download-date manifest.

### 2. Bronze EDA and data decisions
- **Exit criteria:** each of these is recorded in DECISIONS.md:
  - node definition, plants or conjuntos, and therefore N (D-007); then the edge-builder format (D-006)
  - curtailment handling
  - the timezone convention of ONS `din_instante`
  - rules for invalid data (`flg_dadoventoinvalido`, INMET 9999/Null)
  - the number of INMET stations near the farms (feeds D-019)
  - the ERA5 leakage choice (D-023)
  - evaluation protocol confirmed: folds and seeds (D-021), horizon and metrics (D-022), compute budget (D-015)
- **Status of the exit criteria (2026-12-05):** all recorded except the compute budget (D-015), which waits on whether the university's server is available. Silver does not depend on it, so phase 3 starts.
- 2026-12-09: D-015 proposed (IME server brucutuvii with one RTX A6000 for the ladder, Colab for the GNN baselines); SSH access requested.
- 2026-12-10: IME server access tested and working (2× RTX A6000, CUDA 13.4, 420 GB `/var/fasttmp`, internet to PyPI, ONS S3 and W&B); D-015 stays `Proposed` until the phase-5 smoke test sets the plan's size.
- **Inputs found while building bronze (2026-11-24)**, all kept in bronze and counted in each source's `_bronze_meta.json`:
  - `fator_capacidade`: no duplicate `(id_ons, din_instante)`; empty strings read as null in `val_capacidadeinstalada` (66,118), `val_geracaoverificada` (1,656), `val_fatorcapacidade` (1,056) and `val_geracaoprogramada` (619,836). Since 2021-10 there are 204 wind nodes, most of them conjuntos with `ceg` = `"-"`.
  - repeated keys: `detalhamento_usina` 37,058 rows on `(id_ons, din_instante)`; `geracao_usina_horaria` 565,152 (the key may be wrong for old years); `intra_semihora` 50; `cadastro_modalidade_usina` 88 on `ceg`.
  - ONS timestamps are timezone-naive; monthly files run from 00:00 on the 1st to 23:00 (hourly) or 23:30 (semi-hourly) on the last day.
  - SIGEL: 525 turbines repeat `(CEG, DEN_AEG)`; 46 farm `CEG`s repeat across phases; 131 farms have several interference regions. Some farms' `LAT_DEC`/`LONG_DEC` are wildly out of range; the server's `geometry_x`/`geometry_y` look reliable. Turbine `OPERACAO` mixes vocabularies (`Sim`/`Não`, phase names, `1`).
  - Node → turbines: through `cadastro_relacionamento_usina_conjunto` (respecting its validity dates) and the ANEEL → ONS conversion of `CEG`, which must handle codes without a dash before the last two digits (e.g. `EOLCVBA055451-001`). A first check found 198 of 204 nodes with turbines.
  - Leakage: SIGEL is a current snapshot; time-varying use (turbine counts, capacity) must follow `INICIO_OPER` and membership dates.
- **Inputs found while building INMET bronze (2026-11-26)**, details in SOURCES.md:
  - 705 stations; missing measurements 9–14% of cells until 2018 and 14–46% after, highest in 2020–2022, when every file has a full year of rows (inactive stations apparently padded).
  - Whether `hora_utc` opens or closes the hour its values cover is unverified. It decides which observations are available at a forecast origin, so it is settled before silver uses INMET.
  - Station lines change between years (coordinates, altitude), so the station table has one row per station and year; silver picks positions per period. Foundation dates are text: `dd/mm/yy` from 2019, two-digit years to resolve against the 2009–2018 spelling.
  - Oddities: altitude `F`/`NULL` (read as null), `C891` in Antarctica, one file whose name's period disagrees with its rows (`B827`, 2025), an hourly mean wind speed of up to 43.4 m/s.
- **Findings from the bronze EDA (2026-11-27):**
  - **Time convention:** ONS timestamps are Brasília legal time (daylight saving until 2019) and label the interval start. Evidence and limits: D-030, notebook `01_time_conventions`.
  - **Curtailment grew enormously:** 1.0% of node half-hours in 2021 (Oct–Dec), 9.0% in 2023, 24.1% in 2024, about 40% in 2025–2026; estimated energy lost from 0.15% to about 20%. By split: 10.1% (train), 38.8% (validation), 41.0% (test) of node half-hours. Energy limits (ENE) fall in daylight, reliability limits (CNF) at night, and curtailment rises with wind up to about 10 m/s. Options for D-022 in `04_curtailment`.
  - **Conjuntos are not stable nodes:** 240 of 1,082 plants were published under more than one ONS node since 2021-10; conjuntos split, merge and change id. The membership registry can use other ids than the generation tables (`CJU_CESERX` vs `CJU_CESER`). Nodes are stable groups of ONS nodes (D-007, decided; `02_node_definition`).
  - **The target has almost no real gaps since 2021-10.** All 21 gaps longer than a week belong to retired nodes whose plants were producing under other nodes. These nodes then reappear on 2025-01-03 for 24 rows with null generation and capacity: those 552 rows are every null generation value of the study period. Over the whole period (2009 →), 98.6% of missing target hours are in gaps longer than a week; gaps of up to 3 h total 351 single hours, so filling short gaps would change almost nothing.
  - **Target defects (`03_target_quality`):** stuck values (runs of one exact value up to 75 days), zeros with wind and no limit, capacity factors up to 12.2, capacity missing at some nodes' start. Of 247,464 zero node-hours: 34% without a valid wind reading, 25% calm, 24% orders to stop, 14% wind and no limit. Proposed rules (D-032) mask 4.46% of train, 1.66% of validation and 1.95% of test node-hours.
  - **Duplicates (bronze profiles):** in the plant-detail table, 36,336 of the 37,058 duplicate keys differ in the conjunto: a plant listed under two conjuntos at once during a reorganization (2021-10 to 2023-03 mostly), so its real key includes the conjunto. All 565,152 duplicate keys of `geracao_usina_horaria` are in non-wind rows. The SIGEL duplicates are conflicting versions of a turbine, farm or region (no exact copies).
  - **Plant-detail value ranges:** measured wind speed up to 1,081.8 m/s and plant output up to 27,156 MW (outliers to bound in silver); negative output in 1,638 half-hours; `flg_dadoventoinvalido` = 1 in 18% of plant half-hours; `flg_geracaorestrita` = 1 in 23%.
  - **`disponibilidade_usina` has no wind plants** (thermal, hydro and nuclear only), so it plays no role.
  - **INMET (`05_inmet`):** 229 of 705 stations are usable (wind in at least 80% of the study period's hours); only 8% of nodes have one within 25 km and 17% within 50 km. INMET's hourly wind describes the time just before its label, so it is available at the label (D-033). The ONS clock holds in every year from 2021 to 2026 (D-030).
  - **Spatio-temporal structure (`07_spatiotemporal_structure`, train only):** leaders sit upwind of followers in 74.2% of 667 pairs (hourly anomalies) and 91.5% of 813 pairs (24 h smoothed); correlation falls from 0.87 under 10 km to 0.41 at 200–400 km; persistence beats climatology up to about 4 h; the anomaly memory fades within a week; the best upstream node still adds information at 4–8 h and beats the best downstream one at about 70% of nodes, so the main horizon band is 4–8 h (D-022).
  - **Edge checks (2026-12-05):** the hourly ERA5 graph differs from the fixed prevailing-direction graph in 7% of edge-hours in the northeast but 33% in the South (`06` §6); Rio Grande do Norte leads Ceará and Piauí, strongest at 200–300 km and h = 6–7, with a weaker 15–18 h signal at 400–500 km (`07` §5). Consequences in D-004, D-035 and D-037.
- **Ideas to evaluate:**
  - **Edge ideas from the user's notes (2026-12-05)**, recorded as D-035 (hard mask vs soft features, learned and wind-conditioned decay), D-036 (back-trajectories) and D-019 (ERA5 cells as weather nodes), ordered in the ablation D-037.
  - **Weather for regimes:** weather variables that switch between edge sets (e.g. trade-wind vs frontal regimes). Compatible with D-018, since weather still acts through edges. Optional.
  - **Turbine attributes as node features (deferred by the user, 2026-12-06):** capacity-weighted hub height, rotor diameter and specific power (rated power ÷ rotor area, which shapes the power curve), given to every model. They change over time per group as plants join (54 groups gained 312 plants), so each plant counts from its first plant-detail row; SIGEL keeps no history of turbine changes (its repeated records are plan-vs-built versions, not repowering). Cleaned values are in silver `turbines`.
- **Probabilistic output:** intervals by conformal prediction, or predictive distributions. Hourly errors are correlated, which breaks the exchangeability that split conformal assumes, so calibration must roll forward in time. Optional; outside the core paper.
  - **Wake-interference edges from SIGEL layer 1** (`Região de Interferência`). Each polygon is an area of about 5 × 6 km drawn around one farm from a wind rose (`NUM_PETALAS` sectors of 12 or 16), reaching furthest on the side the prevailing wind comes from (`DIRECAO_PREDO`). It marks where another farm could put this one in its wake. "Farm j has turbines inside farm i's region" defines a directed, sparse edge j → i that the wind's direction sets: a static, physically grounded edge source to compare with ERA5-driven edges (D-004), alongside a simpler variant using only each farm's `DIRECAO_PREDO`. To check: how many node pairs it connects once farms are mapped to nodes, and whether it is too sparse at the conjunto level. Data quirks: 188 regions have no direction, one has an invalid value (30545), one has no polygon.

### 3. Silver layer
- **Work:** cleaned, validated, time-aligned data and features (D-001), following the phase-2 decisions.
- **Exit criteria:** silver exists; pandera checks pass at the bronze → silver boundary; the no-leakage and timezone tests pass.
- **Progress (2026-12-07):** every exit criterion is met (D-038): tables `node_members`, `plants`, `turbines`, `nodes`, `ons_node_halfhour`, `ons_node_hour`, `node_hour`, `node_weather_hour`; D-032's numbers reproduced; ERA5 aligned with measured wind. Open points settled the same day. One day past the target window (Dec 6). Merged into `main` (PR #4).

### 4. Silver EDA
- **Exit criteria:** descriptive statistics and the paper's data figures: a map of the plants, capacity-factor distributions, wind roses, how often curtailment happens.
- **Progress (2026-12-08):** started on branch `silver_eda`; questions being chosen with the user.
- **Done (2026-12-10):** `08_silver_eda` (silver checks, the paper's data figures, train-only questions 10–16) and `09_silver_spatial_decay` (train only: how shared variation fades with distance, evidence for D-035's kernel).
- **Questions not yet asked (2026-12-10).** Train only where the answer shapes the model (D-031).
  - **Individual nodes:**
    - Commissioning ramp-up: does a group's capacity factor sag for weeks after a capacity step (capacity registered before every turbine runs)?
    - Level shifts: is each group's power curve stable across its capacity steps, or does a plant joining change how the group responds to the same wind?
    - Partial outages that D-032 misses: long stretches well below the group's own power curve without reaching zero (power-curve residuals per group and month).
    - Misplaced groups: which groups correlate with their neighbours much less than `09`'s decay curve predicts? Start with the 8 positioned from collector coordinates.
    - Groups without a SIGEL direction (7, e.g. `CEEMAU`, `CJU_RSVIA3`): can ERA5's train-mean direction stand in for the fixed-direction edges (D-004)? `06` compared the two per ONS node, not per group.
    - Night against day: does the ERA5-to-output relation change between night and day (a night-time low-level jet)?
    - **Plant-level wind check, terrain or faulty sensor** (`08` §4 recommendation): compare each plant's measured wind with its own output (plant detail). Measured wind that tracks output while ERA5 does not is a site effect and stays valid; wind that tracks neither marks a faulty sensor. Decide afterwards whether a silver rule (D-032/D-038) is needed or the few plants can be listed; either way before gold freezes the training target, since measured wind drives ONS's estimate and D-032's zero-output rule.
  - **Interactions between nodes:**
    - Many sources at once: a regularised regression on all upwind groups at 4 and 8 h, a ceiling for what any graph can add, and how many neighbours it takes.
    - Hourly direction: does a source's gain depend on the hourly ERA5 alignment beyond the fixed SIGEL direction, especially where they disagree? (the hourly-weather claim deferred until after silver)
    - The South: `09` covers the northeast only; a descriptive answer for the 13 southern groups.
    - Shared curtailment: do limits hit groups together by grid area rather than weather? A graph could learn to spread curtailment instead of wind.
    - Upwind gain on the real inputs: does `09`'s gain survive with curtailed output plus `limited_share` as inputs instead of the training target?
    - 850 hPa: do the context grid's 850 hPa winds explain `09`'s delays (≈ 2.5× the 100 m speed) better? If so, silver needs a per-group 850 hPa table.
    - Ramps: do upwind sources help more during ramps than on average?
    - Simultaneous input gaps: are input gaps independent across groups, or do publication outages hit many at once?
  - **Gold:**
    - Short train history: 5 usable groups have no train hours, 8 fewer than 12 months, 10 between 12 and 24. Fallback for climatologies, scalers and the headline baseline, and whether those groups are scored.
    - Targets across split boundaries: training origins in the last 12 h before validation have targets inside it (and likewise validation → test).
    - Three kinds of missing: a group that does not exist yet (excluded from attention), no data, and a value masked by D-032 share one null in silver.
    - The model-selection metric for early stopping and tuning (main score covers ~58% of validation, mostly at night).
    - Curtailment reason (CNF vs ENE) as an input, if limits persist differently by reason on train.
    - Origins without any scoreable target at any horizon: index only origins with at least one.
    - Dev-mode subset (D-012): a spatial cluster with upwind–downwind pairs 100–300 km apart.
  - **Upwind-ocean check (D-019):** go given by the user (2026-12-10), to run after gold and before phase 7.
- **Answered (2026-12-11), train only, notebooks `10`–`16`.** Each item below was a proposal when written. Decided since: no ramp-up mask, the faulty-wind list (D-032), and the curtailment reason as an input (D-018). The others still wait for the user.
  - `10_node_behaviour`: **commissioning ramp-up** is a target defect D-032 misses: 91% of newly registered capacity produces nothing in weeks 0–3, 49% in weeks 8–11, ~0 from week 26 (5.5% of train target hours, 39 groups). Proposed: a target mask after large capacity steps (D-032/D-038). No level shifts once the ramp-up is removed. Long low-output runs outside the ramp-up: 1.2% of train hours (optional mask). Northeast output is higher at night at the same ERA5 speed (proposed: local hour for D-026 and D-035).
  - `11_plant_wind_check`: the terrain explanation holds; measured wind explains each plant's own output far better than ERA5 (median R² 0.87 vs 0.59). Only 4 faulty sensors in train (`BAEJAB`, `MAEDS2`, `PEEPF2`, `PISR03`), touching 1.1% of limited hours with a training value. Proposed: a short documented list of plant-months with invalid wind, plus a constant-reading check (D-032/D-038). Owner-sourced wind grows in validation and test: check before the test evaluation.
  - `12_positions_and_directions`: no group looks misplaced; the 7 outliers are noisy nodes (poor power curves). Proposed: ERA5's train-mean direction for the 7 groups without a SIGEL direction (D-004); in the South neither stand-in is reliable.
  - `13_graph_ceiling`: a linear model on all sources adds a median R² 0.062 (4 h) / 0.074 (8 h) over own history, ~6× one source; 20 nearest sources give 75–85% of it; with the real (curtailed) inputs about 0.04. Sources help most on ramps. Proposed: ~20+ neighbours or the whole region with learned weights, direction as a weight not a hard mask (D-035/D-037); a ramp-hour metric (D-022).
  - `14_hourly_direction`: in the northeast the hourly direction adds nothing over SIGEL; influence follows the usual trade-wind path. In the South signals move south-west to north-east with fronts, against SIGEL (13 nodes: descriptive only). 850 hPa does not explain the delays: no 850 hPa table. Proposed: rest the hourly-weather claim on speed, the South and weather nodes (D-035/D-037).
  - `15_shared_curtailment_and_gaps`: curtailment is largely grid-wide (66% of limited group-hours fall in hours with over half the groups limited), so a graph could spread it. Proposed: also score each ladder step on origins without nearby limits, and give edges the source's `limited_share`. The reason changes how long a limit lasts (CNF persists, ENE does not): proposed as three past-only input channels (D-018/D-038). Input gaps cluster but no global outage indicator is needed.
  - `16_cross_region` (2026-12-15): the South and the northeast do not help forecast each other at 0–72 h (regional |r| ≤ 0.048, inside the weekly-shift null; adding the other region gains < 0.0001 R² at 4–8 h). The exception is an inland Bahia cluster ≤ 1,800 km from the South (+0.0094 at 8 h, above every placebo), fading to +0.0046 at 1,800–2,200 km. Under one shared penalty, northeast sources cost South targets 0.017–0.018. Proposed: a same-region mask on every edge builder; the long-range signal goes to weather nodes (D-035/D-037, D-019).

### 5. Gold layer and infrastructure
- **Exit criteria:**
  - one shared gold layer (D-002) with the splits of D-020
  - edge builders behind one interface (D-004, D-006), self-loops included (D-005)
  - a loader that slices windows by index (D-008)
  - the shared training loop (D-017) with precision picked from the GPU (D-009)
  - evaluation code with masked metrics (D-022)
  - dev mode (D-012)
  - run logging (D-011) and skippable runs (D-013)
  - a smoke test running end to end in dev mode
- **Gold arrays: done (2026-12-14), [GOLD_PLAN.md](GOLD_PLAN.md) is the spec.** Where the notes below differ, it prevails. This covers the shared gold layer.
- **The other exit criteria: [MODEL_PLAN.md](MODEL_PLAN.md) is the spec** (2026-12-15, D-041), with its components M1–M11 and success criteria S1–S13; it also builds the baselines' and v0's model code, so phases 6 and 7 start with their code done. Where the notes below differ, it prevails.
- **Design discussed with the user (2026-12-10/11), before any gold code.** Decided entries are in DECISIONS.md; the rest waits for the user.
  - **Decided:** drop samples whose targets cross a split boundary (D-020); train only on origins with at least one valid target in 1–12 h, evaluate every origin (D-008); early stopping on the training-target loss, design choices on the main score (D-022); metrics also by season (D-022); dev subset of ~20 groups from RN into CE over the last train year (D-012).
  - **Decided (2026-12-11, D-002): gold is fold-agnostic.** One hourly time axis over the whole study period with the split dates as metadata; nothing fitted stored in the arrays (scalers, climatologies and the regional fallback are computed by the loader from the run's training range, extending D-001); sample indexes built at run start from the masks and the run's ranges (D-008). So the refit on train + validation (D-021) needs no second gold.
  - **Decided (2026-12-11, D-002): masks.** A per-group "exists" mask (true once the group has published a row, D-040), so attention and messages ignore groups not yet built. Missing inputs are NaN on disk and filled with 0 by the loader after scaling (D-040), with `share_present` as the missing signal (it is 0 exactly where `input_capacity_factor` is null, `15` Q3); no separate flag and no global outage indicator.
  - **Decided (2026-12-11, D-002): precision.** Gold is ~0.3 GB in float32 (152 groups × 44,568 h × 12 channels), so D-014's fp16 is unnecessary; keep float32, at least for targets.
  - D-002 (dense arrays + masks) and D-008 (windows by index) are decided (2026-12-11); D-014 stays `Proposed` with D-015.
  - **Groups with little train history** (5 without train hours, 8 under 12 months, 10 under 24): regional statistics (region × month × hour) as fallback for anything fitted per group; report them separately; avoid learned per-node embeddings, which would stay untrained for them. A loader question, not a gold one.
  - **Decided (2026-12-11, D-021):** final runs refit on train + validation, every baseline the same way, with the number of epochs fixed from the run fitted on train alone. Rolling origins stay optional.
  - **How each model reads gold:** one model-neutral gold with an adapter per model. Published GNN baselines (Graph WaveNet, AGCRN, DCRNN) need zero-filled inputs and loss masking and cannot drop non-existent groups by hour; which edges they get is still open (D-025). ERA5 u/v need train-fitted scaling; the weather-as-features control (D-026) reads the same ERA5 arrays.
  - **Edges are not stored** (D-004): gold holds hourly ERA5 u/v per group and static distance and bearing matrices; edge builders compute edges on the GPU. Phase 5 builds the distance kernel, the fixed prevailing direction (with ERA5's train-mean direction for the 7 groups without SIGEL's, if adopted from `12`) and the hourly hard mask; the soft wind-conditioned edges are phase 7.
  - **Inputs from `10`–`15`:** the curtailment reason as three past-only channels (`15`) is decided (D-018, 2026-12-14). Pending the user: local hour for the weather-as-features control and the wind-conditioned edges (`10`). No 850 hPa channel (`14`).
  - **Silver change before gold (decided 2026-12-11, done 2026-12-14):** the list of 56 plant-months with faulty wind (D-032) and a capacity column (MW) in `node_hour` (D-039). No ramp-up mask: capacity history is an input instead.
  - **Terrain variables (D-018):** a later test as static node features `[N, F]`, the same for every model in a comparison; gold does not wait for them.
  - **Silver/utils cleanups still open** (from the 2026-12-11 code review; any edit there changes silver's code hash; split dates and the input/target column roles were done with G1; the local-time label helper and the edge-geometry module on 2026-12-15): other time-label helpers into `scripts.silver`; one ERA5 interpolation shared with the EDA; collector coordinates kept in `nodes`; the schema's capacity bound derived from config. The EDA keeps its own direction code, which in places takes upwind from the destination's wind; edge builders use `scripts.edges.geometry` (the source's, D-004).

### 6. Baselines
- **Work:** the simple baselines first (D-024), then the further baselines (D-025): MLP, LSTM, and the GNN baselines Graph WaveNet, MTGNN, AGCRN and DCRNN (StemGNN and FourierGNN if decided). Their code comes from MODEL_PLAN. Decide which edges the GNN baselines get (their learned adjacency, or a builder and decay by config).
- **Exit criteria:** validation results for every baseline, logged in W&B.

### 7. Proposed model
- **Work:** build and iterate on validation only (D-027). Every variant tried is logged in W&B.
- **Dec 31: go/no-go for the weather-node variant (D-019, ERA5 cells since 2026-12-05).** It goes ahead only if the farms-only model works by then.
- **Jan 10: design freeze (D-027).**
- **Exit criteria:** the frozen model and its config.

### 8. Edge-source comparison
- **Work:**
  - the proposed model with each edge source of the ablation (D-037: distance, fixed prevailing direction, hourly ERA5 hard and soft, weather nodes, …) × seeds (D-021)
  - the ERA5-lag sensitivity run of each weather-driven model (D-023)
  - the weather-as-features control (D-026), required
  - final runs of every baseline with all seeds
- **Exit criteria:** every run is complete on validation.

### 9. Final evaluation on test
- **Work:** the test set is evaluated once (D-027).
- **Exit criteria:** tables and figures of mean ± spread across seeds (D-011), per horizon, with skill against the strongest simple baseline per horizon, headline averaged over 4–8 h (D-022).

### 10. Writing and submission
- **Exit criteria:** the paper is submitted.

## If time runs short
Cut in this order:
1. rolling-origin folds (D-021)
2. the number of GNN baselines, from 4 down to 2: DCRNN first, then MTGNN (D-025)
3. extra node features
4. the weather-node variant (D-019) and back-trajectory edges (D-036)
