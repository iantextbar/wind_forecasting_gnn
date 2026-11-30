# Decisions from the bronze EDA: review sheet

The decisions the bronze EDA (phase 2) prepared, grouped by theme and ordered so that each group only depends on the ones above it. Read with the notebooks in `src/notebooks/`. Each entry has the question, the evidence (notebook and section), the options, the recommendation, and a line for your decision.

Once a decision is taken, record it in [DECISIONS.md](DECISIONS.md) (status change plus a dated line) and tick it here. This sheet is a working document; DECISIONS.md stays the record.

**Suggested reading order:** `01` → `02` → `03` → `04` → `05` → `07`. Each notebook ends with a findings cell.

## Summary

| # | Decision | Question | Recommendation | Notebook | Blocks |
|---|---|---|---|---|---|
| 1.1 | D-030 | Clock and labels of ONS timestamps | Brasília legal time, interval start | 01, 05 | every join with weather |
| 1.2 | D-033 (time) | What an INMET timestamp means | describes the period just before it; available at it | 05 | INMET use |
| 2.1 | D-007 | What a node is | stable groups of ONS nodes, N = 156 | 02 | D-006, gold |
| 2.2 | D-007 (details) | Groups with members missing; ids; position | mask partial hours; link by name; capacity-weighted coordinates | 02 | silver |
| 3.1 | D-032 | Target cleaning rules and thresholds | accept as proposed | 03 | silver |
| 3.2 | D-022 (masking) | What to do with curtailed steps | A: mask, report by hour and split | 04 | silver, metrics |
| 3.3 | D-018 (amend) | Past curtailment as a node input | yes, for every model | 04 | gold, models |
| 3.4 | D-020 | Keep the splits despite the curtailment shift | keep; report the shift | 04 | everything downstream |
| 3.5 | D-022 (horizon) | Main horizon | h = 1–6 h | 07 | metrics |
| 4.1 | D-019 | Heterogeneous farm + station graph | no-go | 05 | phase 7 plan |
| 4.2 | D-023 | ERA5 reanalysis leakage | state the assumption; lagged-ERA5 run if compute allows | 05 | silver |
| 4.3 | D-033 (rules) | INMET invalid-data rules | accept (low stakes if 4.1 is no-go) | 05 | INMET use |
| 4.4 | D-004 (edge set) | Add a prevailing-direction edge source | yes | 07 | phase 8 |
| 5 | D-006, D-015, D-021 | Not answered by the EDA | decide after 2.1 | — | phase 5 |

---

## 1. Time conventions

These come first because every join between ONS data and weather depends on them. Both are well supported; mostly they need confirming.

### 1.1 D-030: clock and labels of ONS timestamps
- **Question:** is `din_instante` Brasília legal time or UTC, and does it label the start or the end of the interval it averages?
- **Evidence:**
  - `01` §1: the 2023-08-15 blackout falls in the interval starting at its Brasília time in all four generation tables; under UTC it would fall 3 h later. The size of the first fall fits start labels (half-hourly 0.76–0.77, hourly 0.37–0.38).
  - `01` §2: both long hourly tables skip 00:00 on every daylight-saving start date (10 of 10, 13 of 13), with no other irregular days.
  - `01` §3: 99.998% of intra-semihour curtailment events lie in the 30 min after their label.
  - `05` §2: INMET (UTC) best matches the plants' wind at an offset of −30 or 0 min in every year from 2021 to 2026; a wrong clock would move it by 180 min.
- **Consequence:** a value labelled t covers [t, t + step) and is available only at t + step. At a forecast origin T, the latest usable value is labelled T − step.
- **Options:** confirm; confirm and also ask ONS in writing, to cite in the paper.
- **Recommendation:** confirm, and send ONS the question anyway: a written answer is a stronger citation than our inference.
- **Your decision:**

### 1.2 D-033 (time part): what an INMET timestamp means
- **Question:** does an INMET value labelled `L` (UTC) describe the hour before `L`, a moment, or the hour after?
- **Evidence:** `05` §2: INMET wind at `L` best matches the plants' wind in `[L − 30 min, L)` (0.560), then `[L, L + 30 min)` (0.558), then `[L − 60, L − 30)` (0.555). A mean of the hour after `L` is ruled out. The extreme columns are named "in the previous hour".
- **Recommendation:** an observation labelled `L` describes the period just before `L` and is available at `L`.
- **Your decision:**

---

## 2. What a node is

Everything model-side (gold shape, edge format, memory) follows from N.

### 2.1 D-007: the node definition
- **Question:** are nodes ONS nodes as published, stable groups of them, or plants?
- **Evidence (`02`):**
  - §1–2: 240 of 1,082 plants were published under more than one ONS node since 2021-10; conjuntos split, merge and change id.
  - §3: every long gap in the target is a retired node whose plants kept producing elsewhere, plus a phantom day (2025-01-03).
  - §4: stable groups give 156 nodes, at most 152 active in a month; 139 are a single ONS node, 17 merge 2–7 nodes.
  - §5: plant-level output matches the target within 1% of capacity on only 95.2% of node-hours (34 nodes under 90%); two explanations tested and rejected, cause open.
  - §7: dense attention needs about 1 GB per layer at N = 156, 1.8 GB at 204, 50 GB at 1,082 (D-007's sizes).

| Option | N | For | Against |
|---|---|---|---|
| ONS nodes as published | 204 (≤ 163 active) | the target as ONS publishes it | a node's capacity factor jumps when ONS reorganizes it |
| **Stable groups** | **156 (≤ 152 active)** | same plants over the whole period; target still from `fator_capacidade` | 17 groups merge conjuntos ONS operates separately today |
| Plants | 1,082 | finest, stable | target from the plant detail (95% agreement); dense attention infeasible |
| Current conjuntos, back-cast from plant detail | about 160 | today's grid structure | inherits the plant-detail disagreement for past years |

- **Recommendation:** stable groups.
- **Affects:** D-006 (with N ≈ 156, a dense `[B, T, N, N]` format is affordable), gold padding (D-002), silver's target construction.
- **Your decision:**

### 2.2 D-007 details (if stable groups)
- **a. Hours when only some member nodes have a row** (mostly around a reorganization).
  - Options: mask the group-hour; or sum the members present and divide by their capacity.
  - Recommendation: mask. It is simpler and never mixes partial plant sets. Silver should count how many hours this masks, and revisit if it is many.
- **b. `BA4ECLA` (target) and `CJU_BA4ECLA` (plant detail and registry)** are the same node under two spellings (`02` §1). Recommendation: link them by an explicit alias table in silver, not by fuzzy matching.
- **c. Group position** (for edges).
  - Options: capacity-weighted mean of the members' collector coordinates (`fator_capacidade`, CLAUDE.md's rule); or the centroid of the members' SIGEL turbines, which respects commissioning dates.
  - Recommendation: collector coordinates. SIGEL is a current snapshot, and every group with plant detail has turbines, so it remains a fallback.
- **Your decisions:** a: ___ b: ___ c: ___

---

## 3. The target

Decide 3.1 and 3.2 together: silver applies both, and their masks add up.

### 3.1 D-032: target cleaning rules
- **Question:** which target values does silver mask, and with which thresholds?
- **Evidence (`03`):**
  - §1–2: stuck values (one exact value for up to 75 days, with wind present); 80% to 99.6% of runs of 3 h or more are explained neither by a limit nor by rated output.
  - §2: zero output causes: 34% no valid wind reading, 25% calm, 24% orders to stop, 14% wind with no limit.
  - §3: 1,803 node-hours above any later capacity (capacity factor up to 12.2).
  - §4: capacity missing in 6,792 hours, mostly at a node's start.
- **Proposal:** mask stuck values (≥ 3 h, not at a limit, not at ≥ 95% of capacity); zeros without cause; output above every later capacity (by 2%); missing capacity with no earlier value. Effect: 4.46% of train, 1.66% of validation, 1.95% of test node-hours.
- **Judgement calls to confirm:**
  - the 3 h stuck threshold (two-hour ties stay unmasked: 74% unexplained, some natural);
  - masking zeros with no valid wind reading (9,231 of those hours are in runs of 3 h or less, possibly calm);
  - the 95% rated share and the 2% capacity slack.
- **Recommendation:** accept as proposed.
- **Your decision:**

### 3.2 D-022 (masking): curtailed steps
- **Question:** what do the loss and the metrics do with steps whose output ONS limited?
- **Evidence (`04`):**
  - §2: a mask removes 10.7% of train, 40.6% of validation and 43.0% of test node-hours.
  - §3: energy limits fall in daylight; about 85% of test node half-hours between 09 h and 13 h are limited, so a masked test is mostly night hours.
  - §4: curtailment rises with wind up to about 10 m/s, so masking removes windier hours.
  - §5: ONS's unconstrained estimate misses measured output by 13.5–20.6 MW on unlimited half-hours (mean output 68–92 MW).

| Option | Scored against | Cost |
|---|---|---|
| **A. Mask curtailed steps** | measured, weather-driven output | test is 43% masked, mostly night; report by hour of day and split, with the share scored |
| B. ONS's estimate on curtailed steps | a model, on 40% of test steps | errors of 15–30% of mean output where checkable |
| C. Output including curtailment | measured output | the model must predict operator decisions; conflicts with CLAUDE.md |

- **Recommendation:** A, with stratified reporting.
- **To check first:** whether `val_geracaolimitada` is published in real time, or only after the fact. The data dictionary says the limit is set in real time; that is not the same as being published then.
- **Your decision:**

### 3.3 D-018 (amendment): past curtailment as an input
- **Question:** may every model receive each node's past curtailment flag as an input channel?
- **Why it needs a decision:** D-018 says nodes carry only past generation and capacity factor. A past output of zero means something else under an order to stop than in a calm, and only the flag tells the two apart.
- **Recommendation:** yes, for every model including the baselines, so the graph stays the only difference (D-018's purpose). Only past flags (≤ the forecast origin); subject to the real-time check in 3.2.
- **Your decision:**

### 3.4 D-020: keep the splits?
- **Question:** the splits come from different regimes: curtailment of 10.1% (train), 38.8% (validation) and 41.0% (test) of node half-hours, with reliability limits dominating train and energy limits test (`04` §2). Change the splits?
- **Options:**
  - keep them and report the shift;
  - move test earlier: any recent year is heavily curtailed, and an earlier test year cuts training to about a year.
- **Recommendation:** keep; with option A the scored steps are uncurtailed in every split, and the shift is reported, not hidden.
- **Your decision:**

### 3.5 D-022 (horizon): main horizon
- **Evidence:** `07` §1: persistence beats the month-and-hour climatology up to about 4 h (RMSE 0.094 at 1 h, 0.264 at 6 h, climatology 0.217); with the daily cycle added back, up to about 7–8 h. The anomaly memory falls below 1/e at 27 h, and to 0.05 at 168 h.
- **Recommendation:** keep h = 1–6 h as the main result, reported per horizon; the 168 h input window (D-007) covers the memory.
- **Your decision:**

---

## 4. Weather sources and graph variants

### 4.1 D-019: heterogeneous farm + station graph
- **Question:** build the variant with INMET stations as a second node type?
- **Evidence:** `05` §1: 229 of 705 stations are usable (wind in ≥ 80% of the study period's hours). Only 16 of 202 nodes (8%) have one within 25 km and 35 (17%) within 50 km, through 4 and 10 distinct stations. Stations within 100 km of a node miss 37% of their hours. The map shows the northeast coastal clusters almost bare.
- **Options:**
  - no-go;
  - go with the stations available;
  - replace stations with ERA5 grid cells as the second node type (a new idea, not evaluated).
- **Recommendation:** no-go for INMET stations. The ERA5-cell variant could be noted as future work.
- **Your decision:**

### 4.2 D-023: ERA5 reanalysis leakage
- **Question:** ERA5 at t assimilates observations made after t. How does the paper handle it?
- **Evidence:** `05` §1 rules out INMET as the live weather source (too sparse), which removes D-023's third option.
- **Options:**
  - state it as an assumption;
  - lag the ERA5 inputs;
  - both: assume in the main runs, and add a lagged sensitivity run.
- **Recommendation:** both, if the compute budget (D-015) allows; otherwise state it. Decide before silver.
- **Your decision:**

### 4.3 D-033 (rules): INMET invalid data
- **Evidence:** `05` §3–4: near the farms, no speed above 40 m/s and no direction out of range; north written as both 0° and 360°; stuck readings 0.06%; missing data 37.3%.
- **Proposal:**
  - mask missing values, out-of-range values, and non-calm stuck runs of ≥ 3 h;
  - convert to `u`/`v`, with calm giving `u = v = 0`;
  - a station is usable with ≥ 80% coverage.
- **Recommendation:** accept. Low stakes if 4.1 is no-go: INMET is then used only for checks.
- **Your decision:**

### 4.4 D-004 (edge sources): add a prevailing-direction edge source
- **Question:** add a static edge source built from each farm's prevailing wind direction (SIGEL `DIRECAO_PREDO`) to the edge-source comparison?
- **Evidence:** `07` §3: among node pairs 20–300 km apart with a lead, the leader is upwind of the follower in 74.2% of 667 pairs (hourly anomalies) and 91.5% of 813 pairs (24 h smoothed). The prevailing direction already explains most leads. That makes it the natural "fixed direction" counterpart to ERA5's time-varying direction: it tests whether hourly weather adds anything over climatology.
- **Related idea (ROADMAP):** wake-interference edges from SIGEL's interference regions, a second static, physically grounded source.
- **Recommendation:** add the prevailing-direction source; keep wake edges optional.
- **Your decision:**

---

## 5. Phase-2 exit criteria the EDA does not answer

- **D-006, edge-builder format:** follows from 2.1. With N ≈ 156, dense `[B, T, N, N]` costs about 1 GB per attention layer, so the simpler dense format is affordable; top-k remains the fallback.
- **D-015, compute budget, and D-021, folds and seeds:** budget questions, not data questions.
- **ERA5 (`06_era5`):** waits for the download. It will also repeat the upwind test of 4.4 with hourly wind directions.
