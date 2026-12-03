# Roadmap

Phases from data to paper. Each phase has a target window, a status and exit criteria: the phase is done when everything in its exit criteria exists. Design choices are in [DECISIONS.md](DECISIONS.md) (`D-NNN`), tools in [TECHSTACK.md](TECHSTACK.md).

- **Goal:** IJCNN 2027 submission, deadline at the end of January 2027 (exact date to be confirmed).
- **Dates are targets, not commitments.** Move them when needed and note why in the phase.
- **Phase status:** `Not started` · `In progress` · `Done`. Update it at the end of each session.
- **Weather and other features** are prepared in every data phase (1–5) alongside the ONS data. Node features are not all decided yet.

## Current position
*Updated 2026-11-27.*

Phase 1 is done except the ONS download-date manifest. Bronze exists for 19 sources (D-028), ERA5 included since 2026-12-03; the ONS, SIGEL and INMET code is merged into `main` (PRs #1 and #2).

Phase 2 is in progress on branch `bronze_eda`. The EDA is organized by question (D-031): notebooks in `src/notebooks/`, code in `scripts.eda`, figures in `src/data/figures/`, per-source profiles from `python -m scripts.eda.profile`. Done: `01_time_conventions` (ONS timestamps are Brasília legal time and label the interval start, D-030 proposed) `02_node_definition` (nodes are stable groups of ONS nodes, N = 156, D-007 proposed) `04_curtailment` (a mask would remove 43% of test node-hours, mostly in daylight; options for D-022 recorded) `03_target_quality` (cleaning rules masking 1.7–4.5% of node-hours, D-032 proposed) and `05_inmet` (few usable stations near the farms, leaning no-go for D-019; INMET time convention and rules, D-033 proposed; ONS clock confirmed for 2021–2026) and `07_spatiotemporal_structure` (train only: leaders sit upwind of followers in 74–92% of node pairs, supporting directed weather edges).

**Open questions for the user** (to review together): D-007, D-019, D-022, D-030, D-032, D-033, grouped with their evidence and options in [EDA_DECISION_REVIEW.md](EDA_DECISION_REVIEW.md).

**Next session:** review the open decisions with the user; `06_era5` once the download lands in `raw/` (not there on 2026-11-29). With ERA5, repeat the upwind test with hourly wind directions instead of fixed prevailing ones.

**Plan change (2026-11-24):** the weather data arrives later than phase 1 planned. Instead of waiting, the ONS + SIGEL stream (capacity factor, curtailment, registries, turbines) goes ahead through phases 2 and 3: bronze EDA, data decisions, silver. ERA5 and INMET join each phase when they arrive, so their work is the remaining half rather than the whole.

## Overview

| # | Phase | Target | Status |
|---|---|---|---|
| 1 | Bronze layer | Nov 23 – Nov 29 | `In progress` |
| 2 | Bronze EDA and data decisions | Nov 25 – Dec 3 (ONS + SIGEL first) | `In progress` |
| 3 | Silver layer | Nov 28 – Dec 6 (ONS + SIGEL first) | `Not started` |
| 4 | Silver EDA | Dec 7 – Dec 9 | `Not started` |
| 5 | Gold layer and infrastructure | Dec 7 – Dec 13 | `Not started` |
| 6 | Baselines | Dec 14 – Dec 20 | `Not started` |
| 7 | Proposed model (iterated on validation) | Dec 21 – Jan 10 | `Not started` |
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
  - **Conjuntos are not stable nodes:** 240 of 1,082 plants were published under more than one ONS node since 2021-10; conjuntos split, merge and change id. The membership registry can use other ids than the generation tables (`CJU_CESERX` vs `CJU_CESER`). Proposal: stable groups of ONS nodes, N = 156 (D-007, `02_node_definition`).
  - **The target has almost no real gaps since 2021-10.** All 21 gaps longer than a week belong to retired nodes whose plants were producing under other nodes. These nodes then reappear on 2025-01-03 for 24 rows with null generation and capacity: those 552 rows are every null generation value of the study period. Over the whole period (2009 →), 98.6% of missing target hours are in gaps longer than a week; gaps of up to 3 h total 351 single hours, so filling short gaps would change almost nothing.
  - **Target defects (`03_target_quality`):** stuck values (runs of one exact value up to 75 days), zeros with wind and no limit, capacity factors up to 12.2, capacity missing at some nodes' start. Of 247,464 zero node-hours: 34% without a valid wind reading, 25% calm, 24% orders to stop, 14% wind and no limit. Proposed rules (D-032) mask 4.46% of train, 1.66% of validation and 1.95% of test node-hours.
  - **Duplicates (bronze profiles):** in the plant-detail table, 36,336 of the 37,058 duplicate keys differ in the conjunto: a plant listed under two conjuntos at once during a reorganization (2021-10 to 2023-03 mostly), so its real key includes the conjunto. All 565,152 duplicate keys of `geracao_usina_horaria` are in non-wind rows. The SIGEL duplicates are conflicting versions of a turbine, farm or region (no exact copies).
  - **Plant-detail value ranges:** measured wind speed up to 1,081.8 m/s and plant output up to 27,156 MW (outliers to bound in silver); negative output in 1,638 half-hours; `flg_dadoventoinvalido` = 1 in 18% of plant half-hours; `flg_geracaorestrita` = 1 in 23%.
  - **`disponibilidade_usina` has no wind plants** (thermal, hydro and nuclear only), so it plays no role.
  - **INMET (`05_inmet`):** 229 of 705 stations are usable (wind in at least 80% of the study period's hours); only 8% of nodes have one within 25 km and 17% within 50 km. INMET's hourly wind describes the time just before its label, so it is available at the label (D-033). The ONS clock holds in every year from 2021 to 2026 (D-030).
  - **Spatio-temporal structure (`07_spatiotemporal_structure`, train only):** leaders sit upwind of followers in 74.2% of 667 pairs (hourly anomalies) and 91.5% of 813 pairs (24 h smoothed); correlation falls from 0.87 under 10 km to 0.41 at 200–400 km; persistence beats climatology up to about 4 h; the anomaly memory fades within a week.
- **Ideas to evaluate:**
  - **Wake-interference edges from SIGEL layer 1** (`Região de Interferência`). Each polygon is an area of about 5 × 6 km drawn around one farm from a wind rose (`NUM_PETALAS` sectors of 12 or 16), reaching furthest on the side the prevailing wind comes from (`DIRECAO_PREDO`). It marks where another farm could put this one in its wake. "Farm j has turbines inside farm i's region" defines a directed, sparse edge j → i that the wind's direction sets: a static, physically grounded edge source to compare with ERA5-driven edges (D-004), alongside a simpler variant using only each farm's `DIRECAO_PREDO`. To check: how many node pairs it connects once farms are mapped to nodes, and whether it is too sparse at the conjunto level. Data quirks: 188 regions have no direction, one has an invalid value (30545), one has no polygon.

### 3. Silver layer
- **Work:** cleaned, validated, time-aligned data and features (D-001), following the phase-2 decisions.
- **Exit criteria:** silver exists; pandera checks pass at the bronze → silver boundary; the no-leakage and timezone tests pass.

### 4. Silver EDA
- **Exit criteria:** descriptive statistics and the paper's data figures: a map of the plants, capacity-factor distributions, wind roses, how often curtailment happens.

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

### 6. Baselines
- **Work:** the simple baselines first (D-024), then the further baselines (D-025). Decide which edges the GNN baselines get.
- **Exit criteria:** validation results for every baseline, logged in W&B.

### 7. Proposed model
- **Work:** build and iterate on validation only (D-027). Every variant tried is logged in W&B.
- **Dec 31: go/no-go for the heterogeneous farm + station variant (D-019).** It goes ahead only if the farms-only model works by then.
- **Jan 10: design freeze (D-027).**
- **Exit criteria:** the frozen model and its config.

### 8. Edge-source comparison
- **Work:**
  - the proposed model with each edge source (weather, distance-based, fully connected, …) × seeds (D-021)
  - the weather-as-features control (D-026), required
  - final runs of every baseline with all seeds
- **Exit criteria:** every run is complete on validation.

### 9. Final evaluation on test
- **Work:** the test set is evaluated once (D-027).
- **Exit criteria:** tables and figures of mean ± spread across seeds (D-011), per horizon, with skill against persistence (D-022).

### 10. Writing and submission
- **Exit criteria:** the paper is submitted.

## If time runs short
Cut in this order:
1. rolling-origin folds (D-021)
2. the number of GNN baselines, down to 2 (D-025)
3. extra node features
4. the heterogeneous graph (D-019)
