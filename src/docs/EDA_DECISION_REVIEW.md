# Decisions from the bronze EDA: review sheet

The decisions the bronze EDA (phase 2) prepared, grouped by theme and ordered so that each group only depends on the ones above it. Read with the notebooks in `src/notebooks/`. Each entry has the question, the evidence (notebook and section), the options, the recommendation, and a line for your decision.

Once a decision is taken, record it in [DECISIONS.md](DECISIONS.md) (status change plus a dated line) and tick it here. This sheet is a working document; DECISIONS.md stays the record.

**Suggested reading order:** `01` → `02` → `03` → `04` → `05` → `07` → `06`. Each notebook ends with a findings cell.

## Summary

| # | Decision | Question | Recommendation | Notebook | Blocks | Decided |
|---|---|---|---|---|---|---|
| 1.1 | D-030 | Clock and labels of ONS timestamps | Brasília legal time, interval start | 01, 05 | every join with weather | ✓ as recommended |
| 1.2 | D-033 (time) | What an INMET timestamp means | describes the period just before it; available at it | 05 | INMET use | ✓ as recommended |
| 2.1 | D-007 | What a node is | stable groups of ONS nodes, N = 155 (152 usable) | 02 | D-006, gold | ✓ stable groups |
| 2.2 | D-007 (details) | Groups with members missing; ids; position | mask partial hours; link by name; capacity-weighted coordinates | 02 | silver | ✓ amended |
| 3.1 | D-032 | Target cleaning rules and thresholds | accept as proposed | 03 | silver | ✓ as recommended |
| 3.2 | D-022 (masking) | What to do with curtailed steps | A: mask, report by hour and split | 04 | silver, metrics | ✓ ONS's estimate where wind is valid |
| 3.3 | D-018 (amend) | Past curtailment as a node input | yes, for every model | 04 | gold, models | ✓ yes; availability stated with D-023 as one hindcast assumption |
| 3.4 | D-020 | Keep the splits despite the curtailment shift | keep; report the shift | 04 | everything downstream | ✓ as recommended |
| 3.5 | D-022 (horizon) | Main horizon | h = 1–6 h | 07 | metrics | ✓ main band 4–8 h, report 1–12 h |
| 4.1 | D-019 | Heterogeneous farm + station graph | no-go | 05 | phase 7 plan | ✓ no stations; ERA5 cells as weather nodes |
| 4.2 | D-023 | ERA5 reanalysis leakage | state the assumption; lagged-ERA5 run if compute allows | 05, 06 | silver | ✓ both, lag ≈ 12 h (not 120 h) |
| 4.3 | D-033 (rules) | INMET invalid-data rules | accept (low stakes if 4.1 is no-go) | 05 | INMET use | ✓ as recommended |
| 4.4 | D-004 (edge set) | Add a prevailing-direction edge source | yes | 07 | phase 8 | ✓ yes, as an ablation step (D-037) |
| 4.5 | D-003 | From ERA5 grid to node | bilinear, extracted in silver | 06 | silver, edges | ✓ as recommended, at the turbine centre |
| 4.6 | D-034 | ERA5 time, preliminary data, products | accept as proposed | 06 | silver, test evaluation | ✓ a, b as recommended; c context grids used (D-019) |
| 5 | D-006, D-015, D-021 | Not answered by the EDA | decide after 2.1 | — | phase 5 | ✓ D-006 dense; D-021 1/3/5 seeds + Diebold–Mariano; D-015 proposed 2026-12-09 (IME server + Colab split) |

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
- **Your decision:** confirmed (2026-12-04). ONS did not answer the email.

### 1.2 D-033 (time part): what an INMET timestamp means
- **Question:** does an INMET value labelled `L` (UTC) describe the hour before `L`, a moment, or the hour after?
- **Evidence:** `05` §2: INMET wind at `L` best matches the plants' wind in `[L − 30 min, L)` (0.560), then `[L, L + 30 min)` (0.558), then `[L − 60, L − 30)` (0.555). A mean of the hour after `L` is ruled out. The extreme columns are named "in the previous hour".
- **Recommendation:** an observation labelled `L` describes the period just before `L` and is available at `L`.
- **Your decision:** as recommended (2026-12-05). INMET is used only for checks (4.1).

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
- **Your decision:** stable groups (2026-12-04). Later checks and corrections are in D-007.

### 2.2 D-007 details (if stable groups)
- **a. Hours when only some member nodes have a row** (mostly around a reorganization).
  - Options: mask the group-hour; or sum the members present and divide by their capacity.
  - Recommendation: mask. It is simpler and never mixes partial plant sets. Silver should count how many hours this masks, and revisit if it is many.
- **b. `BA4ECLA` (target) and `CJU_BA4ECLA` (plant detail and registry)** are the same node under two spellings (`02` §1). Recommendation: link them by an explicit alias table in silver, not by fuzzy matching.
- **c. Group position** (for edges).
  - Options: capacity-weighted mean of the members' collector coordinates (`fator_capacidade`, CLAUDE.md's rule); or the centroid of the members' SIGEL turbines, which respects commissioning dates.
  - Recommendation: collector coordinates. SIGEL is a current snapshot, and every group with plant detail has turbines, so it remains a fallback.
- **Your decisions** (2026-12-04, recorded in D-007): a: inputs use the members present plus the share of capacity present; target scored only when complete. b: explicit alias table. c: capacity-weighted turbine centre, for position and wind.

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
- **Your decision** (2026-12-04, recorded in D-032): accepted as proposed.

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
- **Your decision** (2026-12-04, recorded in D-022): B, restricted to half-hours where every plant has valid wind; other curtailed half-hours masked from training. Main result on measured, uncurtailed hours; second result on all hours with the estimate.

### 3.3 D-018 (amendment): past curtailment as an input
- **Question:** may every model receive each node's past curtailment flag as an input channel?
- **Why it needs a decision:** D-018 says nodes carry only past generation and capacity factor. A past output of zero means something else under an order to stop than in a calm, and only the flag tells the two apart.
- **Recommendation:** yes, for every model including the baselines, so the graph stays the only difference (D-018's purpose). Only past flags (≤ the forecast origin); subject to the real-time check in 3.2.
- **Your decision** (2026-12-04): yes, for every model. The real-time publication check is still open. 2026-12-05: stated together with ERA5 at t (D-023) as one hindcast assumption.

### 3.4 D-020: keep the splits?
- **Question:** the splits come from different regimes: curtailment of 10.1% (train), 38.8% (validation) and 41.0% (test) of node half-hours, with reliability limits dominating train and energy limits test (`04` §2). Change the splits?
- **Options:**
  - keep them and report the shift;
  - move test earlier: any recent year is heavily curtailed, and an earlier test year cuts training to about a year.
- **Recommendation:** keep; with option A the scored steps are uncurtailed in every split, and the shift is reported, not hidden.
- **Your decision** (2026-12-04, recorded in D-020): keep the splits and report the shift. Since 3.2 the target is available power, so the shift is in the curtailment input flag and in which hours are scored. Rolling origins within the test year stay optional (D-021).

### 3.5 D-022 (horizon): main horizon
- **Evidence:** `07` §1: persistence beats the month-and-hour climatology up to about 4 h (RMSE 0.094 at 1 h, 0.264 at 6 h, climatology 0.217); with the daily cycle added back, up to about 7–8 h. The anomaly memory falls below 1/e at 27 h, and to 0.05 at 168 h.
- **Recommendation:** keep h = 1–6 h as the main result, reported per horizon; the 168 h input window (D-007) covers the memory.
- **Added after review (`07` §4):** `07_spatiotemporal_structure` §4 (train, best node chosen on the first half and scored on the second): beyond a node's own anomaly at t, the best upstream node's anomaly at t adds a median 0.03 R² at 4–10 h, about 5% of the variance the node's own history leaves (own R² 0.45 at 4 h, 0.24 at 8 h). The best upstream node beats the best downstream one at 74–75% of 68 nodes at 2–4 h, 68–71% at 5–8 h and 60–62% at 9–12 h (50% if direction did not matter). It stays about 100 km away instead of moving farther as h grows, so the signal at 4–8 h is not plain advection from far upstream (*inference*). Single best node, linear, static SIGEL direction: a graph combining many nodes may gain more (not tested).
- **Your decision** (2026-12-04, recorded in D-022): main band 4–8 h, results for 1–12 h; headline skill against persistence with the daily cycle added back, averaged over 4–8 h. No weather forecasts.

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
- **Added in review:** 80% of SIGEL prevailing directions are 90–135° (from the east to south-east), so the northeast's upwind side is the Atlantic: no stations there, and the inland ones are mostly downwind. Distant upwind weather has to come from ERA5's context grids (4.6c).
- **Your decision:** no stations; the second node type is ERA5 grid cells (2026-12-05). Before committing, an EDA check that upwind ocean cells help at 4–8 h, run only after asking (D-019).

### 4.2 D-023: ERA5 reanalysis leakage
- **Question:** ERA5 at t assimilates observations made after t. How does the paper handle it?
- **Evidence:** `05` §1 rules out INMET as the live weather source (too sparse), which removes D-023's third option.
- **Options:**
  - state it as an assumption;
  - lag the ERA5 inputs;
  - both: assume in the main runs, and add a lagged sensitivity run.
- **Added by `06` §4 (train):**

| ERA5 lag | 0 | 1 h | 3 h | 6 h | 120 h |
|---|---|---|---|---|---|
| Speed correlation with measured wind | 0.81 | 0.80 | 0.73 | 0.59 | 0.38 |
| Median direction change (°) | 0 | 2.6 | 6.7 | 10.8 | 10.9 |
| 90th percentile (°) | 0 | 8.1 | 20.0 | 32.3 | 41.2 |

- **What a lag stands for:** ERA5's preliminary release is about 5 days late (from ECMWF's documentation as I know it, not checked here or measured), so only a lag of about 120 h would imitate operational use of ERA5. A short lag removes little information and does not make the setup operational.
- **Recommendation:** both, if the compute budget (D-015) allows, with the sensitivity run at 120 h; otherwise state the assumption. Decide before silver.
- **Revised in review:** the run that answers leakage lags ERA5 by its assimilation window (about 12 h, to be checked), so that no observation after t reaches the edges. 120 h imitates the publication delay but mostly reproduces the fixed-direction edges.
- **Your decision:** both (2026-12-05): the assumption in the main runs, a sensitivity run with the ≈ 12 h lag for each weather-driven model (D-023).

### 4.3 D-033 (rules): INMET invalid data
- **Evidence:** `05` §3–4: near the farms, no speed above 40 m/s and no direction out of range; north written as both 0° and 360°; stuck readings 0.06%; missing data 37.3%.
- **Proposal:**
  - mask missing values, out-of-range values, and non-calm stuck runs of ≥ 3 h;
  - convert to `u`/`v`, with calm giving `u = v = 0`;
  - a station is usable with ≥ 80% coverage.
- **Recommendation:** accept. Low stakes if 4.1 is no-go: INMET is then used only for checks.
- **Your decision:** accepted (2026-12-05).

### 4.4 D-004 (edge sources): add a prevailing-direction edge source
- **Question:** add a static edge source built from each farm's prevailing wind direction (SIGEL `DIRECAO_PREDO`) to the edge-source comparison?
- **Evidence:** `07` §3: among node pairs 20–300 km apart with a lead, the leader is upwind of the follower in 74.2% of 667 pairs (hourly anomalies) and 91.5% of 813 pairs (24 h smoothed). The prevailing direction already explains most leads. That makes it the natural "fixed direction" counterpart to ERA5's time-varying direction: it tests whether hourly weather adds anything over climatology.
- **Related idea (ROADMAP):** wake-interference edges from SIGEL's interference regions, a second static, physically grounded source.
- **Added by `06` §5 (train):** ERA5's hourly direction is steady (0.88) and within a median 8° of SIGEL's. Conditioned on it, the lead between nodes follows the wind, weakly: median 1 h asymmetry +0.020 aligned, −0.017 reversed. So the static source is a demanding baseline, and the gain from hourly direction may be small (*inference*).
- **Recommendation:** add the prevailing-direction source; keep wake edges optional.
- **Your decision:** added as a step of the edge-source ablation (2026-12-05; D-004, D-037). The user's edge ideas are recorded as D-035 (how edges use the wind) and D-036 (back-trajectories).

### 4.5 D-003: from the ERA5 grid to a node
- **Question:** how does a node get its wind, and where is it extracted? D-003 planned 4-cell extracts in `raw/`; full regional grids landed instead.
- **Evidence (`06` §1, §3):** all 202 nodes are inside the 0.25° boxes. Bilinear vs nearest cell: median correlation 0.813 vs 0.811, bilinear higher at 61% of nodes, lower RMSE at 48%. Nodes have 90 distinct nearest cells; 156 of 202 share theirs, up to 9 on one cell. ERA5 reads 1.35 m/s below the measured wind (median bias).
- **Options:** bilinear on `u`/`v`; nearest cell.
- **Recommendation:** bilinear on `u`/`v`, extracted in silver from bronze. The gain is negligible; the reason is that it varies smoothly with position, so nodes sharing a cell still differ slightly. No bias correction: wind only builds edges (D-018), though a learned or speed-dependent edge rule would see the low bias.
- **Limit to state in the paper:** between close neighbours, ERA5 edges rest on geometry, not on different winds.
- **Revised in review:** clearer wording: for farms closer than ERA5's resolution, edges follow the regional wind direction; local differences in wind between them are not represented.
- **Your decision:** as recommended (2026-12-05): bilinear on `u`/`v` at each group's turbine centre, in silver (D-003).

### 4.6 D-034: ERA5 time, preliminary data and products
- **Evidence (`06` §1–2):** against measured wind, offsets of −30 and 0 min are best and nearly tied in every year, as expected of a UTC value at `t`. The only non-finite values are 13 `sshf` cells. ERA5T (preliminary) values occur only in 2026-10, inside the test split.
- **a. Time:** values with `valid_time` ≤ T are inputs at origin T (subject to 4.2); `sshf`/`tp` cover the hour ending at `valid_time`.
- **b. 2026-10:** re-download once final, before the single test evaluation (D-027); or keep ERA5T and say so; or end the test split at 2026-09.
  - Recommendation: re-download.
- **c. Context grids (`contexto`, `contexto_850`):** leave in bronze until an experiment needs them; or plan a use now.
  - Recommendation: leave them. Weather only builds edges (D-018), and edges are between nodes.
- **Your decisions:** a: **as recommended** (2026-12-05) b: **re-download** (2026-12-05; keep ERA5T and say so if the final data is late) c: **use them** (2026-12-05): they cover the Atlantic upwind of the northeast and feed the ERA5-cell node type (D-019, D-034).

---

## 5. Phase-2 exit criteria the EDA does not answer

- **D-006, edge-builder format:** follows from 2.1. With N ≈ 156, dense `[B, T, N, N]` costs about 1 GB per attention layer, so the simpler dense format is affordable; top-k remains the fallback.
- **D-015, compute budget, and D-021, folds and seeds:** budget questions, not data questions.
- **Your decisions** (2026-12-05):
  - D-006: dense per relation, time axis of length T or 1, only farm → farm built now.
  - D-021: 1 seed for tuning, 3 for final runs, 5 where a gap is within the seed spread; Diebold–Mariano tests on the test errors.
  - D-015: deferred until the user knows whether the university's server is available (now: Colab Pro, L4).
  - 2026-12-09: D-015 proposed: the IME server (one RTX A6000) runs the ladder and its controls, Colab the GNN baselines; the plan's size follows the phase-5 run time. Server access tested 2026-12-10; waits on the phase-5 smoke test.
- **ERA5 (`06_era5`):** done; see 4.2, 4.4, 4.5 and 4.6. Not examined: the context grids beyond their value ranges, 10 m wind and the other surface variables beyond their ranges, and the match for stable node groups (2.1) instead of ONS nodes.
