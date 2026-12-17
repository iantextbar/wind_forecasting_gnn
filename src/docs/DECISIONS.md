# Decisions

Design decisions about data layers, models, efficiency and experiments. Tool and library choices are in [TECHSTACK.md](TECHSTACK.md).

**Status:** `Decided` · `Proposed` (recommended, waiting for the user's confirmation) · `Open` (not decided yet).

**How to edit:**
- Add new entries at the end of their section, with the next free ID. Never renumber.
- When a status changes, edit it in place and add a dated line, e.g. `- 2026-12-01: Proposed → Decided (reason)`.

## Data layers

### D-001 Medallion layer definitions
`Decided` · 2026-11-21
- **raw:** files exactly as downloaded, possibly many files per source. Immutable. Every source, weather included (ERA5 per-node extracts, INMET, any future one), lands in `raw/<source>/` with its download date recorded.
- **bronze:** the raw files of a source concatenated, with sanity checks while concatenating (dtypes, schema, schema drift between files).
- **silver:** preprocessed data and feature engineering.
- **gold:** aggregations of silver, ready for the model. Storage format: D-002.
- **Note:** silver features may only use data available at each row's own timestamp (CLAUDE.md no-leakage rule). Anything fitted on data (scalers, fitted graphs) is fitted per training fold, not in silver.

### D-002 Gold layer as dense arrays
`Decided` · 2026-12-11 (proposed 2026-11-21)
- **Decision:** gold = arrays on a regular time grid, `[T, N, F]` (`.npy`/memmap or Zarr), plus a missing-data mask. Parquet is used up to silver only.
- **Why:** windows are contiguous zero-copy slices (`torch.from_numpy`, memmap); the CPU does no per-sample pivoting or filtering (Colab has few cores); missing values are explicit, so loss and metrics are masked consistently.
- **Trade-off:** larger on disk than Parquet. Nodes commissioned after the start date add padding, which the mask covers.
- **Revisit if:** disk or Drive space binds → Zarr with compression.
- 2026-12-11: Proposed → Decided by the user (gold design confirmed with the professor):
  - **Fold-agnostic:** one hourly axis over the whole study period, split dates as metadata. Nothing fitted is stored; the loader fits scalers, climatologies and the regional fallback on the run's training range.
  - **Masks:** a per-group "exists" mask (`members_expected > 0`); missing inputs are filled with 0, and `share_present` signals them.
  - **Precision:** float32 (about 0.2 GB), not fp16.
  - **Capacity is stored in MW** next to the capacity factor (D-039).
- 2026-12-14: refined by D-040: one `.npy` per channel; missing inputs stay NaN on disk and the loader fills the 0; the "exists" mask is defined from past rows only; the size is about 0.3 GB, not 0.2.

### D-003 ERA5 point extraction
`Decided` · 2026-12-05 (proposed 2026-11-21, amended)
- **Decision:** extract the 4 grid cells around each node (the ones bilinear interpolation needs) once, store them in `raw/` (D-001) and cache them on Drive.
- **Why:** the full grid is far larger than what the nodes need.
- **Trade-off:** the CDS API queue is slow, and a Zarr store chunked by time is slow to read as point series.
- 2026-12-03: what landed in `raw/` is full regional grids, not per-node extracts (`raw/SOURCES.md`), and bronze keeps every cell (D-028). Proposal: extract each node's 4 cells in silver. Status unchanged, to be confirmed.
- 2026-12-03: `06_era5`: bilinear and nearest cell are nearly equal against measured wind (median correlation 0.813 vs 0.811, train). The 202 nodes have 90 distinct nearest cells, and 156 share theirs.
- 2026-12-04: the point to interpolate at is the node's turbine centre (D-007). The extraction method above is still to be confirmed.
- 2026-12-05: **decided by the user** (review sheet 4.5), replacing the `raw/` extracts above: silver interpolates `u` and `v` bilinearly from the 4 surrounding bronze cells at each stable group's capacity-weighted turbine centre (D-007); never angles. No bias correction (ERA5 reads a median 1.35 m/s below measured wind; weather only builds edges, D-018).
  - **Why bilinear:** nearly equal to the nearest cell against measured wind, but it varies smoothly with position, so nodes that share a cell (156 of 202) do not get identical winds.
  - **Limit to state in the paper:** ERA5 resolves features of several grid lengths (0.25° ≈ 28 km per cell; effective resolution about 100 km or more, *from memory, unchecked*). For farms closer than that, edges follow the regional wind direction: which of i → j or j → i is on is set by the bearing between them, and local differences in wind between them (terrain, sea breeze, wakes) are not represented. Bilinear blending smooths, it does not add that information.
- 2026-12-07: implemented in silver (`node_weather_hour`, D-038) at each usable group's fixed centre. Against the groups' measured wind, the median correlation is 0.812, as in `06`.
- 2026-12-09: the limit above, measured (`08_silver_eda` §16): below 20 km, ERA5 speed correlates at r ≥ 0.99 between groups; 120 of 152 groups have another within 23.7 km, the distance air moves in one hour. Consequences for edges and the within-cluster idea: D-035.

### D-028 Bronze ingestion architecture
`Decided` · 2026-11-24
- **Decision:** one generic build pipeline, configured per source by a declarative spec.
  - **`SourceSpec`** (one per source, in a registry `SOURCES: dict[str, SourceSpec]`): file patterns, target schema, text encoding (null tokens, decimal separator, date/time formats), sort keys, the keys expected to be unique, the time column, and a reader.
  - **Readers**, one class per **file format** (not per source), behind a `RawReader` protocol: `ParquetReader` for all ONS sources, `ArcGisQueryReader` for SIGEL, `InmetObservationReader` and `InmetStationReader` for INMET; an ERA5 reader is added when that data lands. The spec holds a reader instance, so the pipeline never branches on file type.
  - **Pipeline:** `build_bronze(spec, paths)` and `build_all(names)`. They receive everything they use (dependency injection).
  - **Layout:** code in `src/scripts/bronze/` (`readers.py`, `raw_formats/`, `schemas.py` for column dtypes, `specs.py` for everything else per source, `casting.py`, `build.py`, `__main__.py`); reusable checks, paths and logging in `src/scripts/utils/`.
    - **Format descriptions vs reading code:** what a raw format looks like (header spellings, field-type tables, file-name patterns) is data, in `raw_formats/<format>.py`, constants only. All reading code is in `readers.py`, which refers to them as `<format>.<NAME>`. A format gets a description module only when it has something to describe (Parquet has none). Why: the likely change, a source spelling its files differently, is then a one-line edit in a file of spellings that can be checked against a raw file, and the layout states the rule. The directory is named `raw_formats`, not `formats`, because `TextEncoding.formats` already means date/time formats (2026-11-26).
- **Processing:** one raw file at a time: read → cast to the spec's schema → check → stable sort by the sort keys → write one part. Peak memory is one raw file, not the whole source.
- **Output:** a directory of sorted parts per source, `bronze/<source>/part-NNNNN.parquet`, numbered in time order, plus `_bronze_meta.json` (input files with sha256, rows, casts, null-token counts, duplicate counts, time ranges, git commit, Polars version). `pl.scan_parquet("bronze/<source>/*.parquet")` reads it as one table.
  - The raw files split each source by time period without overlap, so time-ordered parts give a globally sorted source without a global sort (D-011). The build fails if two parts' time ranges overlap.
  - A source is rebuilt into a temporary directory and swapped in only when complete. It is skipped when its spec and input hashes match the existing metadata.
- **Casting rules:** every column must be declared; a missing or unexpected column fails the build (schema drift is caught, never silently passed on). Strings become numbers, dates or times only through strict casts: an unparseable value fails the build. The exceptions are each source's declared null tokens (by default the empty string `""`, ONS's encoding of a missing number): they become null only where text becomes a typed value, and are counted in the metadata.
- **Bronze reports, silver decides:** duplicate keys, invalid-data flags, the `Eólica` filter and timezone handling are left to silver. Bronze only counts duplicates. Timestamps stay timezone-naive and unchanged.
- **Execution:** sequential; Polars multithreads within each file. The work is CPU- and memory-bound on a 2-core, 3 GB WSL machine, so running sources in parallel would compete for cores and multiply peak memory. Sources share no state, so a process pool can be added if the pipeline moves to a larger machine.
- **Not adopted: Delta Lake.** Its atomic commits, schema enforcement and upserts are already covered (single writer + directory swap, spec casts, part rebuilds). Its time travel would pin bronze versions, but training reads gold (D-002) and provenance is in the metadata. It would add a dependency, disk used by old versions, and force every reader through `scan_delta`. **Revisit if:** several writers, or the need to roll bronze back to an earlier version.
- **Revisit if:** a source needs different processing *steps* (not just different values): add an optional per-spec transform hook then, not before.
- 2026-11-24: second reader added, `ArcGisQueryReader`, for the ANEEL SIGEL snapshot (JSON query responses). Column dtypes come from each response's `fields` list, converted strictly. Point geometry becomes `geometry_x`/`geometry_y`; other geometry is kept as JSON text. Specs gained `raw_folder` (several sources share one dated snapshot folder, which the spec pins) and `companions` (expected non-data files). The unclaimed-file check moved to `build_all`, across all specs. Sources without a time column count duplicate keys across all their parts, since pages can repeat a key.
- 2026-11-26: INMET added as two sources read from the same yearly archives (`raw/inmet/<YYYY>.zip`): `inmet_horario` (hourly observations, one part per year) and `inmet_estacoes` (the station lines of each CSV, one row per station and year, since coordinates and altitude change between years). Three generic changes:
  - **Readers yield chunks** (`RawReader.scan` returns an iterator). An INMET archive yields one chunk per station CSV, and each is cast before the next is decompressed: a year of INMET as text does not fit in memory. Parquet and ArcGIS readers yield one chunk, as before.
  - **`TextEncoding`** per spec groups how a source writes values as text: null tokens (default `("",)`; INMET observations add `"-9999"`, stations `"F"` and `"NULL"`), the decimal separator, and date/time formats. Tokens are counted per column and token (`null_tokens_to_null` replaces `empty_strings_to_null`). A column may list several formats: the one that parses a chunk's first value is applied strictly to the whole chunk, so mixed or ambiguous formats fail instead of being parsed value by value. A `.` in a number under a `,` separator fails.
  - **Float32 guard:** a text value cast to Float32 must have at most 6 significant digits, which Float32 holds exactly. INMET measurements are Float32: a year as Float64 peaked at 2.5 GB during the sort against 1.5 GB (2018, measured 2026-11-26), with ~2 GB free when VS Code is open. Silver casts to Float64 before arithmetic that accumulates error.
  - The INMET readers (in `readers.py`, format description in `raw_formats/inmet.py`) only take the format apart (archive layout, the three spellings of the station keys and of the column header, columns named by position, row shape, station code against the file name); values stay text for the cast. Station foundation dates stay text: the newer `dd/mm/yy` spelling has two-digit years, resolved in silver.
- 2026-12-03: ERA5 added as four sources (`era5_nordeste`, `era5_sul`, `era5_contexto`, `era5_contexto_850`; their months overlap in time, so they can't share one), read by `Era5Reader` (format description in `raw_formats/era5.py`).
  - **Long table, all grid cells:** one row per (`valid_time` UTC, `latitude`, `longitude`). Chosen over a gridded Zarr layer, which would need a second build and metadata path, and over keeping only cells near farms, which would change content and depend on the node definition (D-007).
  - **Checks in the reader:** exact grid of the CDS request, every hour of the month, units. NaN is kept. `expver` is kept per file (`expver_instant`, `_accum`, `_supplement`) because preliminary (ERA5T) and final values mix within one hour.
  - **Side files:** `RawReader.side_files` lists further files a raw file is read with (here `i10fg` of 2026-10); the build hashes them and records them in the part metadata.
  - **Duplicate counting:** parts sorted by their unique keys are now counted by comparing neighbouring rows. The hash-based count took a `contexto` month from 1.5 to 2.4 GB peak and was killed under the 2.2 GB cap; the new one peaks at 1.35 GB.

### D-030 Time convention of ONS timestamps
`Decided` · 2026-11-27
- **Decision:** ONS `din_instante` is Brasília legal time (`America/Sao_Paulo`), and each timestamp labels the **start** of the interval it averages. Silver localizes it to `America/Sao_Paulo` and converts it to UTC, the clock of ERA5 and INMET. The study period (2021-10 →) has no daylight saving, so there this is a fixed UTC−3.
- **Availability:** a value labelled t covers [t, t + step), so it is fully observed only at t + step. At a forecast origin T, the latest usable value is labelled T − step. Treating the label as the observation time leaks one step.
- **Evidence** (notebook `01_time_conventions`):
  - **2023-08-15 blackout** (ONS report "RAP 2023.08.15 08h30min"): in all four generation tables (`fator_capacidade`, `geracao_usina_horaria`, both constrained-off tables), wind output first falls in the interval that starts at the event's Brasília time; under UTC the fall would come 3 h later. The size of the fall fits start labels: half-hourly first falls of 0.76–0.77 against a full fall of 0.83, hourly ones of 0.37–0.38 (the event is halfway through the hour). Measured wind speed did not drop.
  - **Daylight saving:** `fator_capacidade` and `geracao_usina_horaria` skip 00:00 on every daylight-saving start date in their span (10 of 10 and 13 of 13), with no other irregular days. On the days the clocks went back, the repeated 23:00 has one row per node: one of the two hours was dropped or merged.
  - **Intra-semihour curtailment:** 99.998% of curtailment start and end times fall within the 30 min after their label. 99 exceptions: 97 in 2023-09, filed under the previous half-hour; one with start and end swapped.
- **Limits:** the event fixes 2023 and the daylight-saving check fixes 2006–2019 for two tables; other years assume the convention did not change. To check per year by lag correlation with INMET, after removing the daily cycle, once stations are matched to nodes (`05_inmet`). `disponibilidade_usina` and `previsao_vs_programado` are not checked yet. A written statement from ONS would make the convention citable.
- **Before 2019:** the repeated hour at the end of daylight saving is unreliable. Outside the study period.
- 2026-11-29: `05_inmet` checked the clock in every year from 2021 to 2026: the plants' measured wind best matches INMET (UTC) at an offset of −30 or 0 min each year; a wrong clock would move it by 180 min. The "other years" limit above is resolved for the study period.
- 2026-12-04: Proposed → Decided by the user on the evidence above. ONS did not answer the email asking to confirm the convention.
- 2026-12-07: silver relabels every value to the **end** of its interval, in UTC (D-038, chosen by the user), so one rule holds for every source: at origin T, a value is an input iff its label is ≤ T. Tested on the 2023-08-15 blackout's half-hour (08:30 local → label 12:00 UTC).

### D-032 Target cleaning rules
`Decided` · 2026-11-29
- **Decision:** silver masks a node-hour of the target (`fator_capacidade`, per ONS node, before grouping into stable groups, D-007) when any of these holds:
  - **stuck value:** it is in a run of 3 h or more of one exact non-zero value that is neither held at an output limit (both half-hours limited, output within 0.5 MW of the limit) nor at 95% or more of capacity;
  - **zero without cause:** output is 0 with no order to stop (limit 0 MW) and no calm (mean valid measured wind below the 3 m/s cut-in), i.e. wind with no limit, or no valid wind reading;
  - **above capacity:** output exceeds the node's capacity at every later hour by more than 2%;
  - **capacity missing:** no capacity, and none earlier in the study period to carry forward.
- **Kept:** calm zeros (real output); curtailment, including orders to stop (D-022); capacity carried forward from the last known value (past only); negative output (6 hours, at least −1.17 MW) set to 0. The 2025-01-03 phantom rows are dropped (D-007).
- **Effect:** masks 4.46% of train node-hours, 1.66% of validation and 1.95% of test.
- **Why:** each rule targets a value that the evidence (curtailment limits, measured wind, later capacity) cannot explain as weather-driven output. The longest stuck run lasts 75 days; capacity factors reach 12.2.
- **Thresholds:** 3 h, 95% and 2% are judgement calls; the notebook shows the counts by run length. Two-hour ties stay unmasked (74% unexplained, but some natural).
- **Evidence:** notebook `03_target_quality`; code `scripts.eda.target`.
- 2026-12-04: Proposed → Decided by the user, rules and thresholds as proposed. A masked value counts as missing: in past inputs it lowers the share of capacity present (D-018 amendment); as a target it is not scored.
- 2026-12-06: **inputs use causal forms** (decided by the user, D-038): stuck runs and output above capacity are decided with later hours, which an input at T may not use. The target mask applies the rules as above; the input mask flags a stuck run from its third hour and output above the capacity known so far.
- 2026-12-07: silver reproduces the masked shares at the ONS-node level, except validation (1.62% instead of 1.66%): the EDA masked `CJU_BACLA`'s 720 hours of missing capacity, which have an earlier value to carry forward, so by the rule above they are kept. Details in D-038.
- 2026-12-11: **commissioning ramp-up is not masked** (decided by the user). New capacity is registered months before it produces (`10_node_behaviour`; 5.5% of train target hours, 39 groups), so the capacity factor sags. Those hours stay in training and in scoring; the models get capacity history as an input instead (D-039). Consequence, to state in the paper: the scores include a drop that is not weather, on the same hours for every model.
- 2026-12-11: **faulty anemometers** (decided by the user): silver treats the measured wind of a documented list of plant-months as invalid, so it counts neither for the zero-without-cause rule nor for accepting ONS's estimate as training value (D-022).
  - **List:** the 56 train plant-months that `11_plant_wind_check` §4 flags at the four plants classed faulty: `MAEDS2` 28, `BAEJAB` 21, `PEEPF2` 5, `PISR03` 2.
  - **Why a list, not the monthly rule:** the rule's other flags fall mostly on sound plants and node-wide events.
  - **Not yet implemented:** needs a silver rebuild. It is drawn from train only; validation and test faults are not covered. A constant-reading check is still a proposal.
- 2026-12-14: **implemented** (GOLD_PLAN G1, `SilverConfig.faulty_wind_spans`). Notebook `11` measures the impact on a copy of silver built without the list (`plant_wind.build_unfiltered_silver`).
- 2026-12-14: **a within-train exception to the no-leakage rule, accepted.** The listed months were chosen from whole-month statistics, and the list also reaches inputs (through the zero-without-cause rule), so an input early in a listed month can depend on later hours of that month. It is a data-quality screen fitted within train: validation and test have no listed month. To state in the paper. Rejected: applying the list only to the training value and the target mask.
- 2026-12-14: the faulty-wind list is **only the 56 flagged plant-months** (confirmed by the user; months in GOLD_PLAN.md, G1). Known limit: in `BAEJAB`'s fault (2022-07 → 2024-09) the rule skips 6 months where ERA5 also fits poorly, although the sensor's own R² stays at 0.11–0.32 there. Their wind stays valid. Rejected: filling the two long faults as continuous spans (65 plant-months).

### D-033 INMET time convention and invalid data
`Decided` · 2026-11-29
- **Time:** an INMET observation labelled `L` (UTC, `data` + `hora_utc`) describes the period just before `L` and is available at `L`. Evidence: INMET wind at `L` best matches the plants' measured wind in `[L − 30 min, L)`, then `[L, L + 30 min)`, then `[L − 60, L − 30)`; the extreme columns are named "in the previous hour" (`NA HORA ANT.`).
- **Mask:** missing speed or direction (including direction without speed); speed above 40 m/s or negative; direction outside 0–360°; a non-calm (speed, direction) pair repeated for 3 h or more.
- **Convert:** speed and direction to `u`/`v` (meteorological convention); calm gives `u = v = 0`; 0° and 360° both mean north.
- **Usable station:** at least 80% of the study period's hours with speed and direction (229 of 705 stations).
- **Effect:** near the farms (stations within 100 km), 37.35% of station-hours masked, almost all missing data; stuck readings are 0.06%.
- **Evidence:** notebook `05_inmet`; code `scripts.eda.stations`.
- 2026-12-05: Proposed → Decided by the user, time convention and rules as proposed. Low stakes: with D-019 using ERA5 cells instead of stations, INMET serves only for checks.

### D-034 ERA5 time convention, values and products
`Decided` · 2026-12-05 (proposed 2026-12-03)
- **Time:** `valid_time` is UTC. Instantaneous variables describe the moment `valid_time`; `sshf` and `tp` cover the hour ending at it. At a forecast origin T (UTC), values with `valid_time` ≤ T are inputs, subject to D-023.
- **Values:** NaN (13 `sshf` cells) is masked. Preliminary ERA5T values (`expver` 0005, only 2026-10) are used, and re-downloaded once final, before the test evaluation.
- **Products:** silver takes `u100`/`v100` from `era5_nordeste` and `era5_sul` only. The context grids stay in bronze until an experiment needs them (weather is used only for edges, D-018). Amended 2026-12-05 (below): the context grids feed the weather-node variant.
- **Evidence:** notebook `06_era5`; code `scripts.eda.era5`.
- 2026-12-05: **products amended by the user** (review sheet 4.6c): the context grids are not left unused. `era5_contexto` (`u100`, `v100`, `msl`) and `era5_contexto_850` (`u`, `v` at 850 hPa), 0.5° over 5°N–45°S and 70°W–0°, cover the South Atlantic upwind of the farms, where there are no farms or stations. They feed the weather-node variant (D-019). Time and preliminary data (a, b) are still to be confirmed.
- 2026-12-05: **time and preliminary data accepted by the user** (review sheet 4.6a–b): values with `valid_time` ≤ T are inputs at origin T (under D-023's assumption). 2026-10 (ERA5T) is re-downloaded once final, before the single test evaluation (D-027); if the final data is not out in time, ERA5T is kept and the paper says so. *Unchecked, from memory:* final ERA5 follows ERA5T by 2–3 months, so October's should appear around early January.

### D-038 Silver layer design
`Decided` · 2026-12-07 (discussed with the user 2026-12-05/06)
- **Requirements** (each checked by the build or a test):
  - R1: gold-facing tables hold every (entity, hour) of the study period once; a gap is a row with nulls.
  - R2: times are UTC.
  - R3: inputs are causal: an input at T does not change when data after T is removed.
  - R4: every dropped row or masked value is counted by reason, in the log and the metadata.
  - R5: deterministic output, sorted by keys.
  - R6: metadata records inputs and their fingerprints, raw modification times, config, code hash and git commit.
  - R7: the build stays under the 2.2 GB memory cap.
  - R8: unchanged tables are skipped.
  - R9: every threshold sits in one config object.
  - R10: silver reproduces the EDA's numbers.
  - R11: nothing is fitted on data (scalers and climatologies are fitted on train, later).
- **Time convention** (option B, chosen by the user): every silver `time` is the UTC instant at which a value becomes complete, i.e. the end of its interval (ONS: start + step; ERA5 `valid_time` unchanged). At origin T a value is an input iff `time ≤ T`, for every source; the target for horizon h is the value labelled T + h.
- **Storage:** Parquet, long, one directory per table with `_silver_meta.json`. Tables built in parts keep their parts (one per UTC month, or per batch of 20 ONS nodes). Missing values are null, never NaN (the build rejects NaN: Polars orders it above every number, so range checks miss it).
- **Tables** (one grain each):
  - `node_members`: ONS node → stable group, and its span (first and last target hour).
  - `plants`: plant → CEG, group, first and last half-hour in the plant detail.
  - `turbines`: SIGEL turbines, one current record each.
  - `nodes`: one row per group: usable, region, fixed position, spread, centre shift, prevailing direction.
  - `ons_node_halfhour`: curtailment and measured wind per ONS node and half-hour.
  - `ons_node_hour`: the target per ONS node, on a complete grid within its span, with each D-032 rule as a flag and the D-022 training value.
  - `node_hour`: per group and hour (complete grid): `input_capacity_factor`, `share_present`, `limited_share` (inputs), `target_capacity_factor` (main score), `target_capacity_factor_train` (training and second score). A value is null where it may not be used; there are no separate masks.
  - `node_weather_hour`: ERA5 `u100`/`v100` per group and hour.
- **Architecture:** bronze's pattern (one generic pipeline, a declarative spec per source) fits sources that differ in *values*. Silver's tables differ in *behaviour* and depend on one another, so silver is a small dependency graph of tables. Each table is a pure transform registered in `scripts.silver.tables` with its inputs, pandera schema and keys; one harness (`scripts.silver.build`) does all I/O (build order by `graphlib`, skipping, validation, atomic writes, metadata). Builds read only through an injected `Reader`, so tests run on in-memory frames. Two build shapes: whole-table, or parted (months, or node batches for per-node series rules). Rejected: Dagster/Kedro/Hamilton (only the ordering would be used); a class hierarchy (only the harness is shared).
- **Code layout:** `src/scripts/silver/` (`config`, `time`, `build`, `tables`, `schemas`, `nodes`, `target`, `weather`, `__main__`); reusable geometry in `scripts.utils.geo`. Rules used by both the EDA and silver live in silver; `scripts.eda` imports them (one implementation per rule).
- **Decided with the user (2026-12-06):**
  - **Inputs use causal rules.** D-032's stuck-run and above-capacity rules look ahead (a run's later hours, all later capacity). The target mask uses them as decided; the input mask uses causal forms: a stuck run from its third hour, output above the capacity known so far.
  - **Hourly training value on limited hours** (D-022 is per half-hour; the target is hourly): the larger of the published hourly output and the mean of the two half-hours, a limited half-hour contributing ONS's estimate and the other its measured output. Null if a limited half-hour lacks valid wind at some plant.
  - **Expected members:** an ONS node is expected from its first to its last target row. Capacity is carried into missing hours.
  - **No curtailment record** (1.2% of node-hours, in blocks): unknown, not unlimited. Neither target is scored there; the input `limited_share` counts it as 0; the zero-output rule reads it as no limit, as the EDA did.
  - **Fixed centre** per group (today's operating turbines). Measured: the month-by-month centre moves a median 0 km from it, 90% within 2.8 km, at most 8.3 km, against ERA5's ~28 km cell.
  - **Turbine attributes** (hub height, rotor diameter, specific power) are not node features for now; deferred by the user (ROADMAP ideas). They are kept, cleaned, in `turbines`.
- **Results of the first build** (bronze of 2026-12-03; 2.5 min, peak 0.93 GB):
  - 153 groups with target rows, 152 usable: `CJU_BAPND` and `CJU_BAVDB` exist only as phantom rows and drop out; `CJU_PISR0B` has no capacity. 144 groups positioned by turbines, 8 by collector coordinates.
  - D-032 at the ONS-node level, masked target: 4.46% (train), 1.62% (validation), 1.95% (test). This reproduces the EDA except two deliberate changes: `CJU_BACLA`'s 720 validation hours are carried forward, as D-032's text says (the EDA masked them), and the `BA4ECLA` alias gives 2 zero hours their wind. The causal input forms mask 4.24%, 1.49% and 1.81%.
  - Group level, over active group-hours: main score on 83.8% (train), 57.9% (validation) and 55.2% (test); training target null on 10.5%, 9.6% and 4.4%; input `input_capacity_factor` null on 4.0%, 1.5% and 1.8%.
  - Time check on real data: measured wind labelled t correlates best with ERA5 at t and t − 1 h (median r 0.812 and 0.811, the `06` value), as an hourly mean ending at t should.
- **Revisit if:** ONS revisions make full rebuilds slow (now 2.5 min): rebuild changed months only, from per-part fingerprints.
- 2026-12-14: **shares within 1e-9 of 1 are stored as exactly 1** (`share_present`, `limited_share*`). Capacity sums add in a varying order, so a complete share could land a rounding step off 1, and which hours did changed between builds. Other float columns can still differ between builds at about 1e-13, so R5 holds to rounding, not bit for bit.
- 2026-12-07: **targets above capacity are kept as they are** (decided by the user): 746 group-hours (0.01%) have `target_capacity_factor_train` > 1.02, 695 of them on limited hours where ONS's estimate exceeds installed capacity (24 exceed 1.1); `target_capacity_factor` reaches 1.69 on the 325 ONS-node hours D-032 keeps because a later capacity explains them. Capping would invent values, and the hours are too few to matter.
- 2026-12-07: **input shares count published members only** (decided by the user). Counting a member as expected until its last row told the inputs whether a silent member comes back. Now `share_present` and `limited_share` divide by the capacity of the members with a row at that hour (`members_published`); a D-032 mask still lowers the share (216,352 node-hours), a member with no row does not. Rejected: counting members, because reorganizations change counts with nothing missing (49 members stop while their group continues, in 17 groups); counting members from their first row on, because retired members would stay expected (1.06M member-hours); a timeout after the last row, because it would wrongly lower the share for K hours after each of those 49 stops to catch two gaps. Cost, to state in the paper: a silent member is not signalled in the inputs (`CJU_BACLA` 144 h, `CJU_CEESTI` 24 h). Targets keep the span rule, so neither is scored during a gap. Input shares below 1 fall from 4.55% to 4.45% of active train group-hours; targets are unchanged.

### D-039 Target scale and capacity history
`Open` (target scale) · `Decided` (capacity history, and its form on 2026-12-15) · 2026-12-11
- **Question (from the professor):** forecast output in MW, normalized like any network input, with capacity history or a moving average as inputs, instead of the capacity factor (CF)?
- **Capacity history as an input** (decided by the user): every model gets it, known up to the origin. It lets a model discount the ramp-up sag (D-032). Its form is open (e.g. capacity relative to the node's train mean, share added in the last weeks): gold stores capacity in MW and the loader derives the features.
- **Target scale** (recommended, not decided): keep CF, z-scored per node on the run's training range. Metrics stay in CF (D-022).
- **Why:** with constant capacity, z-scored MW and z-scored CF are the same numbers. They differ when capacity changes, for nodes without history, and when members are missing: summed MW then drops as if the wind had fallen, while CF is taken over the members present.
- **Evidence** (quick check, train only: fit 2021-10 → 2023-10, scored 2023-11 → 2024-10, 6 h ahead, pooled MLP without a graph, 3 seeds, hours with every member present; a throwaway script, not in a notebook). RMSE in CF, all groups / smallest 25%:
  - CF, z-score per node: 0.186 / 0.190; MW, z-score per node: 0.186 / 0.191 (a tie);
  - MW, one z-score for all nodes: 0.196 / 0.213 (the 15 largest groups would carry about 55% of the squared loss);
  - MW divided by its 30-day mean: 0.217 / 0.196, unstable across seeds.
- **Capacity drift:** capacity is more than 25% above its train mean in about 12% of active group-hours in validation and in test, so a per-node MW scaler goes stale there.
- **Requires:** a capacity column in silver's `node_hour`, which has none.
- 2026-12-14: `node_hour` has `capacity_mw` (GOLD_PLAN G1).
- **Revisit if:** the target scale matters once the graph is in the model (not tested).
- 2026-12-14: **the target scale is left open by the user**, to be compared once the first real model runs. Gold stores both CF and capacity in MW (D-040), so the choice is a loader setting.
- 2026-12-15: **the capacity input is not z-scored** (code-review fix on `model`). Over dev's one-year fit range, capacity is constant for 129 of 152 groups. Their std then falls to the `1e-3` MW floor, and a later step reaches z ≈ 3 × 10⁵ in validation. The loader scales it as `capacity / fit-range mean − 1` (`StatsConfig.relative`), the first form listed above. A short-history group takes its region's pooled mean, like every other fitted value.
- 2026-12-15: **form of the capacity history decided by the user** (code-review follow-up). A window of raw capacity cannot show the sag, which lasts months (`10_node_behaviour`: the share of new capacity not producing is 91% in weeks 0–3 after a step, 49% in weeks 8–11, 13% in weeks 16–25, about 0 from week 26), and a 168 h lookback sees only a step of the last week. The loader derives, from capacity known at each hour:
  - `capacity / EMA − 1` for exponential moving averages with half-lives of 4 and 12 weeks (`data.capacity_history_half_lives_hours`): the share added recently, large after a step, fading as the average catches up. The two let a model tell a fresh step from an older one. The values are read off the table above, not fitted.
  - a history length (0 → 1 over 4 half-lives of the longest average): how far to trust the averages. It stands in for the first months of a node, whose averages have no reference yet.
  - **No origin is dropped for it:** it is computed once over gold's whole axis from each node's first published capacity, using hours ≤ t only; a late node reads 0 until it publishes. A full trailing window would have cost the first W hours of train in tune and final runs, and late nodes more. Rejected: a moving std, which is 0 over most windows, like the z-score above.
  - The raw `inputs/capacity_mw` channel stays, scaled relative to the fit mean.
  - **Open:** the half-lives are read off the table, not fitted (config values, tune later); the raw channel could be dropped in an ablation; how many groups have a history too short for the averages is not measured (the history-length channel stands in). Code: branch `model-capacity`, stacked on `model-loader`; plan: `MODEL_PLAN.md` (M2).
- 2026-12-16: **fixes from the post-merge review of the loader** (branch `loader-review-fixes`):
  - With the MW scale, a short-history group borrows its region's target statistics in CF and applies them at its own capacity. Pooled in MW, a neutral forecast was CF 0.73 for a 112 MW group and 0.15 for a 549 MW one. A target at an origin before the group's first capacity is masked, unless its statistics are in CF, where the capacity cancels.
  - A group with a capacity in gold's first 24 h is settled: history length 1. On real gold 115 groups publish at hour 0 and the next at hour 1,320.
  - The history holds a node's capacity level until the published capacity has stayed above or below it for more than 31 days (`data.capacity_history_dip_hours`). A dip that short and its recovery are not new capacity; a rise is seen at once, but one that ends that soon is not held and is removed from the averages (a trailing maximum, used first, held a 24 h spike at `CJU_PISBA` for a month); a drop that lasts is seen a month late. The MW conversion still uses the published capacity. Rejected: carrying a silent member's capacity forward. Gold has one silent-member episode (`BA4ECLA`, 144 h), an ONS id merge where the published sum is already right and carrying would double count 327 MW.

### D-040 Gold layout and build
`Decided` · 2026-12-14
- **Decision** (by the user; full spec, components and exit criteria in [GOLD_PLAN.md](GOLD_PLAN.md)):
  - **One `.npy` per channel**, found by name, in `inputs/`, `targets/`, `weather/` and `static/`. Why: experiments differ in which channels they use, a name cannot be mistaken for another by position, and adding a channel rewrites no other file. Rejected: one stacked array per role (channels by position); Zarr (a dependency and chunk tuning, for data that fits in memory).
  - **NaN on disk where there is no value.** The loader fits scalers on real values, scales, then fills 0. Why: a 0 stored before z-scoring would become a strongly negative value, like a calm, and a forgotten mask would train on it silently. Models still see 0 with `share_present` = 0 (D-002). Shares are stored as 0 where silver has none.
  - **A registry of channels and one generic build.** All of gold is rebuilt and swapped in together, so its arrays always come from the same silver. Runs record a hash of the content (D-015), which does not change when only code does. Rejected: a build and a fingerprint per array, as in silver.
  - **`exists` from the past only:** true once a group has published a row. `members_expected > 0` looks ahead, since a member's span ends at its last row. They differ only on 24 group-hours, a day inside `CJU_BAALV`'s span with no expected member (2022-05-31), where `exists` stays true.
  - **Pairwise arrays are `[dst, src]`,** as D-006's edge masks; bearings go from source to destination.
  - **Model-agnostic:** gold holds no choice that belongs to one model or run (window, horizon, scaler, fill value, adjacency, calendar encoding, tensor order). It covers every baseline, control and ladder step 1–6.
  - **Not covered yet:** weather nodes (D-019, ladder step 7) and back-trajectories (D-036) need ERA5 on grid cells. Arrays declare named axes, so cells can be added without changing the others, after the go/no-go of 31 December.
- **Trade-off:** the loader stacks channels at run start instead of slicing one file.
- **Revisit if:** the channels no longer fit in memory.

## Graph and model

### D-004 Weather-driven edges computed on the fly
`Proposed` · 2026-11-21
- **Decision:** store per-node weather `[T, N, F_w]` (used only to build edges, D-018) and static pairwise geometry `[N, N]` (distance, bearing). Compute edge features, such as wind–bearing alignment, on the GPU for each batch.
- **Why:**
  - Stored time-varying edges grow with T·N² per feature.
  - Each edge-source ablation would need its own stored copy.
  - Edges with learned parameters (e.g. learned distance decay) can't be precomputed.
  - Computing them is cheap and usually faster than reading them back.
- **Exception:** store edges that are expensive to compute and fixed: correlation- or Granger-based graphs fitted on training data, and sparse top-k edges if computing them becomes a bottleneck.
- 2026-11-29: evidence for directed weather edges (`07_spatiotemporal_structure`, train only). Among node pairs 20–300 km apart where one node's capacity-factor anomaly leads the other's, the leader is upwind (SIGEL prevailing direction) in 74.2% of 667 pairs on hourly anomalies and in 91.5% of 813 pairs on 24 h smoothed anomalies (50% expected if the lead were unrelated to the wind). Leads are 1–3 h, at implied speeds of 60–100 km/h, faster than the hub-height wind (*inference:* weather systems moving faster than the local wind, or the 1 h resolution). A static edge source from each farm's prevailing direction is therefore a strong comparison for the ERA5-driven edges.
- 2026-12-03: `06_era5` (train): the lead between nodes follows ERA5's hourly direction, weakly (median 1 h lead asymmetry +0.020 with the wind from i to j, −0.017 reversed). The direction is steady (0.88) and within a median 8° of SIGEL's, so hourly and prevailing-direction edges will often agree.
- 2026-12-05: **fixed prevailing-direction edge source added** (decided by the user, review sheet 4.4). i → j when j lies within 45° of where i's prevailing wind (SIGEL `DIRECAO_PREDO`, circular mean over the node's farms) blows to; one graph, computed once. It is the comparison that isolates the paper's claim: hourly weather beats the usual wind direction, which needs no weather data. A learned static adjacency can absorb any fixed pattern, so only the part of the weather graph that changes hour to hour can show a gain over it. Wake-interference edges (ROADMAP ideas) stay optional. How edges use the wind: D-035; the full ablation: D-037.
- 2026-12-05: `06_era5` §6 (train, windy hours, hard 45° rule, pairs 20–300 km in one region): the hourly ERA5 edge differs from the fixed SIGEL edge in **7.1% of the northeast's edge-hours** (7,014 ordered pairs; median pair 1.9%) and **33% of the South's** (41 pairs; median 25.6%). Per node, the hourly direction is more than 45° from its mean in 3.9% of hours in the northeast (steadiness 0.88) and 50% in the South (0.29). In the northeast, with 93% of the nodes, a hard mask can add little over the fixed direction; a gain from hourly weather has to come from speed (D-035), the South, or weather nodes (D-019). Report by region (D-037).

### D-005 Always add self-loops
`Proposed` · 2026-11-21
- **Decision:** every node always has an edge to itself.
- **Why:** a node with no active incoming edges otherwise gets a softmax over a row that is entirely −∞, which returns NaN.
- **Requires:** a test for the case of a node with no incoming edges.

### D-006 Edge-builder output format
`Decided` · 2026-12-05 (open since 2026-11-21)
- **Options:** dense mask/adjacency `[B, T, N, N]`, or top-k neighbour indices and weights `[B, T, N, k]`.
- **Constraint:** every edge source must produce the same format, so fix it early. Depends on D-007.
- **Constraint:** the format must also cover edges between two node types (D-019): one tensor per relation, of shape `[B, T, N_dst, N_src]` (or top-k per relation). A farms-only format would have to be redone.
- 2026-12-05: with ERA5 cells as the second node type (D-019), the relations are farm → farm (152 × 152, dense), cell → farm (152 × a few hundred to about 1,000 cells, dense is about 0.5 GB per layer at B = 32, T = 24, 4 heads) and cell → cell (local neighbours only: dense over 1,000 cells would be about 6 GB per layer). So the format must allow a dense relation and a fixed-neighbour one side by side.
- 2026-12-05: **decided by the user:**
  - **Dense, not top-k.** Every edge source returns `Edges(mask: [B, T', N_dst, N_src] bool, features: [B, T', N_dst, N_src, F] | None)`; a missing edge becomes −∞ before the softmax. At B = 32, a 168 h window and N = 152: mask 124 MB, attention scores about 1 GB per layer (4 heads, fp16). Why: it fits an L4, the layers stay plain tensor code (D-016), and learned attenuation over all pairs (D-035) needs every pair present, which top-k would cut before the decay sees it.
  - **Time axis kept, of length T' = T or 1:** one graph per input hour, or one graph from the weather at the forecast origin (both allowed by D-018). Edge features are computed on the GPU per batch (D-004), never stored: about 6 features per pair cost about 1.5 GB at T' = 168 and about 9 MB at T' = 1. The model design (phase 7) chooses; builders do not change.
  - **One entry per relation:** the graph is a mapping from relation name to its edges (`"farm→farm"` now). Only dense `Edges` and `farm→farm` are built now, because the heterogeneous graph (D-019) is an idea, not a decision. If it goes ahead, a `NeighbourEdges` type (each cell's fixed nearby cells) is added for cell → cell, where dense would need about 6 GB per layer.

- 2026-12-15: **amended by the user (MODEL_PLAN §A.1, D-041): farm → farm edges are a PyG edge list, not a dense mask.** `Edges(index: [2, E], features: [E, F], feature_names, graphs = B·T', nodes = N)`, the B·T' graphs of a batch forming one graph (node n of graph g = b·T' + t at flat index g·N + n); `to_dense()` gives the `[B, T', N_dst, N_src]` mask for tests and fixed-graph consumers. One entry per relation stays (`"farm→farm"`). The planned `NeighbourEdges` type for D-019 is no longer needed: an edge list covers cell → cell.
  - **Why:** sparsity from the wind is the point of the proposed model. Measured on gold (1,127 train hours, one per day): the hourly ERA5 hard mask links a median 12.7% of node pairs (10th–90th percentile 10.7–19.9%), about 22 incoming edges per node; the fixed prevailing direction 10.9%; 21.8% among pairs under 100 km. GATv2-style attention needs a vector per edge, and the graph differs per sample and hour, so an edge list computes only the edges that are on. Estimated activation memory per attention layer (B = 32, N = 152, 4 heads × 64, bf16): about 0.4 GB dense vs 0.05 GB as an edge list at T' = 1; about 64 GB (infeasible) vs 8 GB at T' = 168. The estimate is replaced by M10's measurement.
  - **Unchanged:** a missing edge is the same model as a blocked pair (−∞ before the softmax); edges are computed per batch on the GPU (D-004), never stored; T' = 1 or L.
  - **Learned attenuation over all pairs** (the reason given above for dense) is kept as the `full` edge builder with a learned decay, an ablation (D-035 amendment).
- 2026-12-16: the densities above were measured at one hour of the day (one sample per day lands on 04:00 UTC). Over all train hours the hourly mask links a median 13.9% of pairs (10th–90th percentile 10.9–23.2%), about 24 incoming edges per node, and the prevailing graph 11.3% over all 152 groups (M3, PR #18; MODEL_PLAN §A.1). The conclusion is unchanged.

### D-007 Number of nodes N, and dense vs. top-k attention
`Decided` · 2026-11-21
- **Question:** how many nodes N (plants or conjuntos) the model will have.
- **Memory:** attention scores grow with B·T·N²·heads per layer. At fp16 with batch 32, a 168 h window and 4 heads: ~1.7 GB per layer at N = 200, ~11 GB at N = 500.
- **Mitigations:** top-k neighbours in fixed-shape tensors (memory grows with N·k), or compressing the time axis before spatial mixing (as Graph WaveNet does).
- 2026-11-29: window length (`07_spatiotemporal_structure`): the anomaly autocorrelation is 0.92 at 1 h, 0.42 at 24 h and 0.05 at 168 h (below 1/e from 27 h), so a 168 h input window covers the target's memory.
- **Node definition: stable groups of ONS nodes.** `02_node_definition` counts 155 after linking `BA4ECLA` (at most 152 active in a month, 152 with target capacity). Two ONS nodes are in one group when some plant was published under both, directly or through a chain of plants (`scripts.eda.nodes.stable_groups`, from the plant-detail table's plant → conjunto history). Plants never move between groups, but newly commissioned plants join them.
  - **Target:** hourly generation and installed capacity summed over the group's member nodes in `fator_capacidade`, so the target stays the published one. Position: capacity-weighted centre of the group's SIGEL turbines (amended 2026-12-04, below).
  - **Why:** ONS conjuntos are reorganized (240 of 1,082 plants were published under more than one node since 2021-10), so an ONS node's capacity factor is not comparable across a reorganization. Plants would be stable but give N = 1,082, about 50 GB per dense attention layer at the sizes above; stable groups need about 1 GB, so dense attention stays possible. Plant-level output also reproduces the target only approximately (95.2% of node-hours within 1% of capacity; cause open).
  - **Price:** 17 groups merge several ONS node ids, so for earlier periods the graph is coarser than what ONS operated then.
  - **Evidence:** notebook `02_node_definition`.
- 2026-11-27: Open → Proposed (stable groups), waiting for the user's confirmation.
- 2026-12-04: Proposed → Decided by the user (stable groups). Reasons, in order of weight: the conjunto is the level ONS operates at (*not verified against ONS documents*); the target is published at that level, and plant detail reproduces it only approximately; groups stay comparable across reorganizations; lower cost. Cost alone does not justify it, since top-k edges would make plants affordable. ONS nodes as published (N = 204, about 1.8 GB per layer) were also affordable.
- 2026-12-04: checks on data through 2026-11-19. Each group's plants are now under one ONS node (`CJU_CESEM` and `CJU_CESERA` merged into `CJU_CEESER` on 2026-10-29). `BA4ECLA` (target) is `CJU_BA4ECLA`, a member of the `BACLA2X` group, so the alias leaves 155 groups; `CJU_BAPND`, `CJU_BAVDB` and `CJU_PISR0B` have no installed capacity in the study period, leaving about 152 usable. `RNESF4` moved into `CJU_RNMNR` in 2023 and has no earlier target rows. 54 groups gained plants after their first (312 plants). Reproduced in `02_node_definition` §8 (`scripts.eda.nodes.group_composition`); 75 registry wind plants never appear in the plant detail, 62 of them in a target conjunto.
- 2026-12-06: **fixed position** (the user's choice, D-038): one centre per group from today's operating turbines, not one per period. Measured in silver: the centre of the turbines whose plants had joined by each month lies a median 0 km from it, 90% within 2.8 km, at most 8.3 km (ERA5 cells are ~28 km). Expected members (for the share present and complete targets) are a node's span in the target.
- 2026-12-07: silver counts 153 groups with target rows, 152 usable; `CJU_BAPND` and `CJU_BAVDB` exist only as phantom rows and drop out with them.
- 2026-12-04: **dense attention** (decided by the user). At about 152 nodes it is affordable, and top-k would add a choice of k for little expected gain (*judgement, not tested*).
- 2026-12-04: **group details** (decided by the user).
  - **Members missing:** past inputs use capacity factor over the members present, plus the share of expected capacity present (D-018). Expected means the members that exist at that date, not every id the group ever had. The target is scored only when all expected capacity is present. How many hours this masks is not yet counted.
  - **Ids:** `BA4ECLA` and `CJU_BA4ECLA` are linked by an explicit alias table.
  - **Position:** capacity-weighted centre of the group's turbines, filtered by commissioning date (SIGEL is a current snapshot); ERA5 `u`/`v` are read at that point. Groups without turbines fall back to collector coordinates. `02_node_definition` §8 (`scripts.eda.nodes.turbine_centres`; operating = `OPERACAO` in `Sim`, `Operação`, a field coded inconsistently): 144 groups, farthest turbine from the centre a median 7.1 km, 90% within 16.2 km, maximum 56.5 km; collector coordinates are a median 2.1 km from the centre, 90% within 9.6 km, maximum 49.3 km.

### D-016 GNN layers on dense tensors
`Decided` · 2026-12-15 (proposed 2026-11-21; amended below: PyG edge lists for the proposed model)
- **Decision:** GNN layers are written in plain PyTorch and operate on dense tensors, in the format fixed by D-006.
- **Why:** small graphs whose edges change at every step batch naturally as tensors. Most reference models (Graph WaveNet, AGCRN, MTGNN, StemGNN, FourierGNN) are written this way, and custom layers (masked attention, learned distance decay) are short.
- **Trade-off:** GATv2-style attention and heterogeneous graphs (e.g. station → plant) must be written by hand.

- 2026-12-15: **amended by the user (D-041, MODEL_PLAN §A.1):** the proposed model's graph layers use PyTorch Geometric on edge lists (D-006 amendment); the GNN baselines stay plain dense PyTorch as published (one graph shared by every sample and hour, one scalar per pair, learned adjacencies positive on every pair, so a dense A·X is cheaper and keeps the official structure for D-017's fidelity check). `torch_geometric` is a core dependency without compiled extensions. Status: Proposed → Decided.

### D-018 Weather is used only to build edges
`Decided` · 2026-11-21
- **Decision:** farm nodes carry no weather features. Their features are past generation and capacity factor. Weather enters the model only through the edges it builds.
- **Why:** every model then sees the same node features, so the graph is the only difference between the proposed model and the baselines. That is the paper's claim.
- **Leakage:** edges used to forecast t+1…t+h may only use weather up to t. They are built from the input window, or fixed at the forecast origin for the whole horizon.
- **Wind direction:** ONS gives wind speed but no direction, so direction comes from ERA5 (u/v at 100 m) or INMET stations. Interpolate u/v, never angles.
- **Requires:** the weather-as-features control (D-026).
- 2026-12-04: amended by the user: every model also gets, as a node feature, the share of the node's expected capacity present at each past hour (members without a row, and values removed by D-032). It is never an input for hours after the forecast origin.
- 2026-12-04: amended by the user: every model also gets each node's past curtailment flag as an input channel (only up to the forecast origin). Open: whether ONS publishes the limit in real time or only after the fact.
- 2026-12-05: farm nodes still carry no weather. The weather-node variant (D-019) adds a second node type, ERA5 cells, that carries weather as its features; weather still reaches farms only through edges. Proposed: state the curtailment-flag availability together with the ERA5 assumption (D-023), as one hindcast assumption.
- 2026-12-05: **accepted by the user**: the paper states one hindcast assumption covering both the past curtailment flag and ERA5 at t (D-023): inputs are used as published after the fact. Whether ONS publishes the limit in real time is still worth checking, because it decides how the assumption is worded, not the design.
- 2026-12-11: amended by the user: every model also gets **capacity history** as an input (D-039).
- 2026-12-11: **terrain variables to be tested as static node features** (suggested by the professor: they do not change, but may help tell nodes apart). Every model in a comparison gets them or none does, otherwise their effect mixes with that of the edges. With 152 nodes they can also act as a node identifier (*inference*), so a gain does not by itself show that terrain matters. Variables and source are open; gold does not wait for them.
- 2026-12-14: **the reason of the current curtailment is an input** (decided by the user): three past-only channels, the share of the group's capacity limited for reliability (CNF), oversupply (ENE) and external (REL) reasons. Every model gets them. Evidence: `15_shared_curtailment_and_gaps` (the reason lowers the log loss of predicting later curtailment by 4–5% at 4–8 h). Silver columns: GOLD_PLAN.md, G1.

### D-019 Heterogeneous farm + weather-station graph
`Decided` · 2026-11-21 (reworked 2026-12-05: ERA5 cells instead of stations)
- **Idea:** a variant with two node types, wind farms and INMET weather stations. Stations carry weather observations as node features, and station → farm edges follow the upwind direction. Here D-018 applies to farm nodes only.
- **Why:** INMET observations are real measurements, available at the time they're reported (no reanalysis leakage, D-023). Upwind stations see a weather change before the farm does.
- **Trade-off:** message passing between two node types is written by hand (D-016). INMET has gaps, 9999 codes and station outages, so station features need a mask. Gold gains station features `[T, S, F_s]` with a mask, and farm–station geometry `[N, S]`.
- **Requires:** its own control: a farms-only graph whose nodes get the same station data as inputs.
- **Go/no-go:** build the farms-only model first; add this variant only if that model works by the date in ROADMAP.md. The number of INMET stations near the farms (bronze EDA) decides whether it's worth it.
- 2026-11-29: `05_inmet`: of 202 nodes, 16 (8%) have a usable INMET station (wind present in at least 80% of the study period's hours) within 25 km, 35 (17%) within 50 km and 74 (37%) within 100 km, through 4, 10 and 22 distinct stations; the stations near the farms miss 37% of their hours. A station-to-farm graph would reach a minority of nodes through few stations. Leaning no-go; the decision stays with the user.
- 2026-12-05: **decided by the user: no INMET stations; the second node type is ERA5 grid cells** (review sheet 4.1, 4.6c).
  - **Why not stations:** besides the sparse coverage, 80% of SIGEL prevailing directions are 90–135° (from the east to south-east), so the northeast's upwind side is the Atlantic, which has no stations; the inland stations are mostly downwind. Distant upwind weather has to come from ERA5.
  - **Variant:** cells from the context grids (D-034) carry ERA5 weather as node features; cell → farm edges follow the flow (alignment and speed, lag ≈ distance / speed); cell → cell edges are local only (D-006). Farm nodes stay weather-free (D-018). Cells are thinned to a few hundred to about 1,000: a coarser grid, the cells upwind of the farms, or those that back-trajectories pick (D-036). This also replaces interpolating weather to farms with a learned mapping.
  - **Control:** the farms-only model with the same cell data as inputs.
  - **Leakage:** as D-023.
  - **Before committing:** an EDA check that the wind over upwind ocean cells at t helps predict a node at t + 4…8 h, and whether the best distance grows with h. Run only after asking the user. If it shows nothing, the variant becomes future work.
  - 2026-12-10: **go given by the user** for the upwind-ocean check; it runs after gold and before phase 7 (ROADMAP phase 4).
  - **Go/no-go:** unchanged (ROADMAP phase 7): only if the farms-only model works by then.
  - **Precedent named by the user:** Wang F. et al. (2022), a hierarchical directed graph with wind-speed and power nodes (not checked here).

### D-035 How weather edges use the wind
`Proposed` · 2026-12-05
- **Idea (the user's):** i → j when the wind at i blows toward j. Plain GAT cannot work out distance from coordinates given as node features, so geometry enters as edge features: distance and bearing (static), alignment cos θ between the wind and the bearing i → j (hourly), and travel time τ ≈ distance / (speed · cos θ). The clean test: a **hard mask** (edge on or off by alignment) against **soft edge features** that attention learns to use.
- **Travel time:** τ blows up as cos θ → 0 and turns negative against the wind. Feed the along-wind distance d·cos θ, the crosswind distance d·sin θ and the speed, and use τ only where cos θ is clearly positive. The delay can enter as a feature or by reading i's history at t − τ.
- **Learned attenuation instead of a cutoff** (the user's): keep distant edges and learn how fast influence fades, simplest first:
  - a kernel `w = exp(−(d/ℓ)^p)` with ℓ and p learned (DCRNN's kernel, not fixed);
  - a small MLP on a radial-basis expansion of distance (as in SchNet), optionally constrained to decrease;
  - **wind-conditioned decay:** ℓ depends on speed and alignment, so influence fades slowly along the wind and fast across it. This is the soft form of the hard mask, so one edge function covers the mask, the fixed direction and the hourly wind as special cases.
- **Design points:**
  - Softmax gives only relative weights: a node whose neighbours are all far still gives them total weight 1. Apply the decay as a gate outside the softmax (`h_i' = Σ α_ij · w_ij · W h_j`) and keep the self-loop (D-005) so distant neighbours compete with the node's own history.
  - No cutoff means a fully connected graph: affordable with dense attention over 152 nodes (D-007). The 2,000 km South–northeast pairs are left for the decay to switch off.
  - A learned static adjacency (Graph WaveNet style) can absorb any fixed decay; the ablation (D-037) must show what the wind-conditioned part adds.
- **Evidence so far** (train):
  - Leads between nodes imply 60–100 km/h, faster than the hub-height wind (`07` §3). *Inference:* the 850 hPa wind, which carries weather systems, may time edges better than the 100 m wind.
  - In the northeast, ERA5's hourly direction stays within a median 8° of SIGEL's (`06` §5). *Inference:* there, speed varies more than direction, so if hourly weather helps it will show in the soft form rather than the hard mask.
  - `07` §5: Rio Grande do Norte leads Ceará and Piauí. The forward-minus-reverse gain peaks at h = 6–7 for pairs 200–300 km apart (+0.033 R², 90% of 88 pairs); a weaker one (+0.012 R²) peaks at h = 15–18 for 400–500 km, about 28 km/h. Most of the shared variation arrives within a few hours.
- 2026-12-09: **neighbouring groups** (`08_silver_eda` §16, train). Groups are conjuntos linked by plants, with no geographic criterion (D-007), so neighbours a few km apart stay separate nodes. Half of the 152 positioned groups have another within 10.5 km; 120 have one within 23.7 km, the distance the air moves in one hour at the median ERA5 100 m speed (6.6 m/s). Median r per pair, by distance (< 5 km, 10–20 km, 20–30 km, 50–100 km):
  - ERA5 100 m speed: 0.9996, 0.993, 0.98, 0.91. Below about 20 km both nodes get the same weather.
  - Capacity factor: 0.93, 0.87, 0.81, 0.61.
  - Hourly change of capacity factor: 0.78, 0.58, 0.44, 0.17. Close pairs still differ locally (wakes, terrain, turbines, outages, curtailment per conjunto; *inference*), which ERA5 cannot resolve.
  - **Limit to state in the paper** (extends D-003's): below the one-step distance, any upwind-to-downwind delay is shorter than the 1 h resolution, so the data cannot tell which way the edge should point. A wind-driven edge between two such groups gets its direction from their bearing, and its hour-to-hour flips carry no information. The weather systems behind `07`'s leads move at 60–100 km/h, so the one-step distance for them may be several times larger (*inference*).
- 2026-12-09: **idea (the user's): undirected edges within a cluster.** Groups that share their weather at ERA5's resolution get a plain undirected edge, with no wind conditioning; wind-driven directed edges apply only beyond that distance.
  - **Why:** for such pairs the direction is unobservable (above), while a neighbour's output is a strong second reading of the same wind (hourly-change r 0.6–0.8 below 10 km). An undirected edge keeps that information without hourly direction noise.
  - **Pairs, not cluster labels:** clusters chain. Linking every pair closer than 23.7 km (single linkage) gives 53 components, the largest with 39 groups along the RN coast, so a partition into clusters would join groups 100 km apart. The rule is applied to each pair by distance.
  - **Forms:**
    - **Hard:** below a threshold d₀, an undirected edge in both directions with distance as its only edge feature; beyond d₀, the D-035 edge.
    - **Soft:** within the wind-conditioned decay, the alignment term fades in with distance, e.g. cos θ weighted by `1 − exp(−d/d₀)`, so near pairs act undirected and far ones directed. The hard form is its limit. d₀ fixed or learned.
  - **Choice of d₀:** the one-step distance (23.7 km), one ERA5 cell (0.25° ≈ 28 km), or learned. Fit and select on train and validation only (D-020).
  - **Also applies to** the fixed prevailing-direction source (D-004): its 45° rule sets close pairs' direction by bearing in the same way.
  - **Test:** in the ablation (D-037), hourly ERA5 with and without the within-cluster rule. *Hypothesis:* it helps the hard mask most, as the hard mask is the form that switches edges on and off by bearing.
  - **Status:** idea, not decided; to settle in phase 7 with the forms above.
- **Status:** proposed for phase 7; the choice between forms is made on validation.

- 2026-12-15: **amended by the user (D-041, MODEL_PLAN §A.2): the edge set and the decay are separate choices.** Edge builders (`none`, `full`, `distance_topk`, `prevailing`, `hourly_hard`) decide which edges exist; decays (`none`, `distance_kernel`, `learned_distance`, and `wind_conditioned` in phase 7) give a weight w ∈ [0, 1] per existing edge, 1 on self-loops, applied as a gate outside the softmax. Any decay combines with any builder by config. The learned decay's main use is **on the sparse wind graph**; the fully connected form (`full` + decay, "no cutoff" above) is an ablation. Dense attention over all pairs is no longer the plan (D-006 amendment); the full graph is affordable at T' = 1 (739k edges per batch of 32), and per hour it would need dot-product attention or a cut-off on the decay, a phase-7 choice.
  - **Hourly wind features on edges are configured** (`edges.wind_features`), never automatic: off for ladder steps 1–4, so those steps use no hourly weather through the edge set, the decay or attention.
- 2026-12-16: **decided with the user, after `16_cross_region`: each region's farm graph is built on its own**, with no edge between the Northeast and the South. This replaces "the 2,000 km South–northeast pairs are left for the decay to switch off" above. Model weights and the kernel width are shared; `distance_topk` takes a k per region (22 and 3), because one shared k would make the 13-node South nearly fully connected in step 2 and not in step 5. `edges.per_region=false` is the sensitivity run.

### D-036 Path-consistent edges from back-trajectories
`Proposed` · 2026-12-05
- **Idea (suggested in the user's notes):** from each farm, trace the air backwards through the hourly ERA5 wind field for H hours. The cells and farms the air passed through become sources, with lag = travel time. An edge exists only if the flow was consistent along the whole path, not just aligned at the two ends. This sets the method apart from endpoint-alignment methods (WD-STGNN, DGTK-Net, as named in the notes; not checked here).
- **Leakage:** a back-trajectory from j at t shows where the air now at j came from. To forecast t + h, the relevant air is what will reach j by t + h, which needs winds after t. Use the wind field frozen at t, traced back for h hours: only data up to t, under a stated frozen-field assumption. Required test: changing winds after t does not change the edges.
- **Level:** 100 m (friction slows it) or 850 hPa (moves with weather systems); compare.
- **Cost:** cheap and without learned parameters, so it can be precomputed and stored sparse (the D-004 exception).
- **Expected (*inference*):** under the northeast's steady trades, paths are nearly straight, so path consistency and endpoint alignment mostly agree there; they should differ where the flow curves (the South's fronts). Over the northeast, trajectories end in ocean cells, so the method pairs with D-019: trajectories choose which cells connect to each farm, which also thins the cells.

## Training and efficiency

### D-008 Windows sliced by index
`Decided` · 2026-12-11 (proposed 2026-11-21)
- **Decision:** store each series once and slice windows by start index; never materialise windows in advance. If the gold tensors fit in GPU memory, keep them there and slice on the GPU.
- **Why:** removes duplicate storage and the CPU data loader as a bottleneck.
- 2026-12-10: **which origins** (decided by the user): training uses only origins with at least one valid target among horizons 1–12; evaluation keeps every origin and lets the masks decide what is scored.
- 2026-12-11: Proposed → Decided by the user, with the gold design (D-002).

### D-009 Precision picked from the detected GPU
`Proposed` · 2026-11-21
- **Decision:** bf16 autocast on L4/A100; fp16 autocast with a gradient scaler on T4. Select it from the detected GPU, never hard-code it.
- **Why:** sessions may fall back to a T4, which has no bf16 support.
- 2026-12-09: amendment proposed with D-015: **final runs refuse a GPU without bf16** (e.g. a T4) instead of falling back to fp16, so every final result is trained in the same precision whether it ran on Colab or the IME server (RTX A6000, bf16). Dev and tuning runs keep the fallback.

### D-010 `torch.compile` deferred
`Proposed` · 2026-11-21
- **Decision:** try `torch.compile` only once the model is stable.
- **Why:** recompiles and compile errors slow down iteration. Fixed shapes (e.g. top-k) avoid recompiles.

### D-011 Statistical reproducibility
`Decided` · 2026-11-21
- **Decision:** training results are reproducible statistically, not bit for bit.
  - Fix every seed: Python, NumPy, torch and the DataLoader workers.
  - Don't force deterministic GPU algorithms.
  - Run every configuration with several seeds (how many: D-021) and report mean ± spread.
  - Compare edge sources on the same set of seeds. Don't claim a difference smaller than the seed spread.
- **Why:** bit-exact reruns hold only on the same GPU model, driver and torch/CUDA versions. Colab guarantees none of these: L4, A100 or T4 depending on the day, a preinstalled torch that changes over time, and bf16 vs. fp16 by GPU (D-009). Forcing determinism would also slow training, and operations without a deterministic implementation raise errors.
- **Scope:** training only. The data pipeline must be exactly reproducible: sort outputs before writing each layer, because Polars `group_by` doesn't keep row order unless given `maintain_order=True`.
- **Requires:** each run logs the GPU model, torch/CUDA versions, seed, git commit and config.
- **Debug flag:** a config option turns on deterministic algorithms (`torch.use_deterministic_algorithms(True)`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`) on one machine. It is for checking that a refactor didn't change results or for chasing a NaN, never for reported results.
- 2026-11-21: Proposed → Decided (the user wants statistical reproducibility).

- 2026-12-15: **note (D-041):** per-edge aggregation on the GPU (PyG's scatter) uses atomic additions, which are not bit-reproducible; this is within the statistical reproducibility above. The deterministic debug flag still gives identical results on CPU, where M4's resume test runs.

### D-017 Training loop and models written in-house
`Decided` · 2026-11-21
- **Decision:** one shared plain-PyTorch training loop for all models, and every model written in-house. Baselines (Graph WaveNet, AGCRN, DCRNN, …) are adapted from their official implementations.
- **Why:** every model runs under the same loop, so a comparison differs only by the model.
- **Requires:** check each baseline's licence and credit the source in the code.

### D-041 Modelling code architecture
`Decided` · 2026-12-15
- **Decision** (by the user; full spec, interfaces, components and exit criteria in [MODEL_PLAN.md](MODEL_PLAN.md)):
  - **Packages under `src/scripts/`, one responsibility each:** `loader/` (gold view, ranges and origins, fitted statistics, transforms, batches), `edges/` (edge types, builders, decays), `models/` (`fitted/`, `nograph/`, `gnn/`, `proposed/`), `engine/` (loop, losses, precision, checkpoints, tracker protocol), `evaluation/` (numpy and polars, no torch), `train/` (entry point `python -m scripts.train [-m]`), `conf/` (Hydra YAML).
  - **Fitting in one place:** every fitted value (scalers, target scale, climatologies, the regional fallback, the ERA5 stand-in direction for the 7 groups without SIGEL's) is fitted in loader fitting on the run's fit range only.
  - **Edges:** PyG edge lists for the proposed model, dense for the baselines (D-006, D-016 amendments); edge builder and decay are separate config groups (D-035 amendment).
  - **Config:** Hydra Compose API only, YAML inside the package, dataclass schemas; objects built by `_target_` + `instantiate`, with no central registry, so parallel branches add files and never edit a shared one.
  - **Tracking:** W&B, one project for both machines; run id = run key; checkpoints and forecasts as artifacts with aliases `latest`, `best`, `final`.
  - **Install:** core dependencies `hydra-core`, `omegaconf`, `wandb`, `einops`, `torch_geometric` (no compiled extensions); torch through uv extras (`cpu` locally, `cu128` on the IME server); Colab keeps its preinstalled torch (`pip install -e .`).
  - **Robust to the ablations:** every ladder step and control is a config preset, a test checks that consecutive steps differ only in the intended keys, and every decay passes one shared contract suite (MODEL_PLAN S12).
- **Rejected:**
  - Lightning, tsl or BasicTS as the framework: D-017 wants an in-house loop, and none handles per-sample, per-hour edges. Their patterns are borrowed (MODEL_PLAN §A.3), no code taken.
  - PyG Temporal for the baselines: reimplementations, not the official code; last release March 2025.
  - Dense masks for the proposed model (the previous D-006); `@hydra.main` (CLAUDE.md); central registries; edges stored on disk (D-004).
- **Trade-off:** two graph formats (edge lists and dense matrices), bridged by `Edges.to_dense()` and `dense_weights()`.
- **Revisit if:** M10's measured memory shows the edge list gives no gain at T' = 1 and per-hour propagation is dropped.
- 2026-12-16: **M1 and M2 are built and merged** (MODEL_PLAN's status table and reports). The input channels are groups behind one interface (`loader/features.py`): a new variant is a new class there, with no branch in the device code. **PRs of this stage go into `model`, not `main`** (#16 and #17 went into `main` by mistake; `model` was brought up to date with it).


## Experiments and infrastructure

### D-012 Dev mode and tuning budget
`Proposed` · 2026-11-21
- **Decision:** a dev-mode config with a small subset (~20 nodes × 1 year) for fast iteration and smoke tests. Tune hyperparameters on one fold with early stopping (ASHA/Hyperband). Run all folds × seeds only for final results.
- 2026-12-10: **dev subset** (agreed with the user): about 20 northeast groups from Rio Grande do Norte into Ceará, so it holds upwind–downwind pairs 100–300 km apart (`07` §5, `09` §6), over the last train year (2023-11 → 2024-10, the most curtailed one). Purpose: smoke tests and debugging, including a check that reversing the edge directions costs accuracy there (if nothing changes, the edges are not wired in). No design choice is made on it. The group list is fixed in phase 5.

- 2026-12-15: the dev group list is fixed in MODEL_PLAN's M2 and committed as `conf/data/nodes/dev.yaml`, with its selection rule and output.

### D-013 Running experiments on Colab
`Proposed` · 2026-11-21
- **Decision:**
  - Hydra multirun for small fixed grids (e.g. edge source × seed).
  - W&B sweeps for hyperparameter search: the sweep state lives on W&B's servers and survives disconnects.
  - Notebooks stay thin and run `!python -m <pkg>.train -m …` as a subprocess.
- **Why:** Colab sessions time out, and Hydra doesn't resume an interrupted multirun.
- **Requires:** every run is skippable. A run exits early if it already completed (a completion marker on Drive, or a finished W&B run with the same config).

- 2026-12-15: **amended (D-041):** Hydra is used only through the Compose API, so "Hydra multirun" means `python -m scripts.train -m …`: the grid is expanded with Hydra's override parser and run sequentially, each run skipped if its run key is done. The completion marker is a `DONE` file in the run folder; the W&B run id is the run key, so a resumed run continues the same W&B run.

### D-014 Where things run
`Proposed` · 2026-11-21
- **Decision:** run the data pipeline where RAM is largest and the disk persists (probably the local machine). Train on Colab, reading the gold layer from Drive.
- **Requires:** a compact gold layer (fp16, only the variables used) because of the 15 GB Drive limit.
- 2026-12-09: training is split between Colab and the IME server (D-015). On the server the gold layer is copied to `/var/fasttmp` (local SSD; the network home must not be used for program I/O) and checkpoints go to the home directory.
- 2026-12-11: the fp16 requirement is dropped: gold is about 0.2 GB in float32 (D-002). Where things run is still `Proposed` (D-015).

### D-015 Experiment compute budget
`Proposed` · 2026-12-09 (opened 2026-11-21; server access tested 2026-12-10; waits on the phase-5 smoke test)
- **Question:** the number of ablations × seeds × folds the compute allows.
- **Where:** to be set in ROADMAP.md (phase 2). D-012, D-013 and D-021 depend on it.
- 2026-12-05: **deferred by the user.** Current means: Colab Pro (basic tier) on an L4. The user is checking whether training can run on the university's server, which would change the budget a lot; decide once that is known. D-021's seed count and D-037's core steps wait with it.
- 2026-12-09: **university server found** (IME wiki `servicos:processamento`, read 2026-12-09). brucutuvii: Threadripper PRO 7955WX, 440 GB RAM, 2× RTX A6000 (48 GB each per NVIDIA's spec; the wiki doesn't say). brucutuvi: 2× Xeon Gold 6148, 512 GB RAM, Tesla V100 (count and memory not stated). Rules: one GPU per user, a process may be killed after 168 h or if it uses all of a GPU, per-user CPU/RAM limits (numbers not given), no job scheduler (shared on an honour basis), data I/O on `/var/tmp` or `/var/fasttmp` (SSD), never the network home. Access: SSH authorization requested from `admin@ime.usp.br`, via `shell.ime.usp.br`. Unknown, asked of the admins: several processes on one GPU, `/var/fasttmp` space and cleaning, internet access (uv/pip, S3, W&B), driver/CUDA version.
- 2026-12-09: **proposal** (agreed with the user; the access questions are answered below, 2026-12-10):
  - **What binds:** phase 8's single week (Jan 11–17), not money. Final runs: core 12 configurations × 3 seeds = 36 runs (ladder 1, 2, 4, 6, 7; D-026; 3 GNN baselines; the D-023 lag of 6, 7 and D-026); full 15 × 5 = 75 (adds ladder 3, 5 and the lag of 5).
  - **Capacity** (*estimates*): Colab Pro basic ≈ 50–60 L4-hours a month (from memory of Colab's pricing, not checked); the server ≈ 168 A6000-hours a week. The core plan needs ≤ ~1.5 h per run on Colab alone, ≤ ~4.5 h on one A6000 run sequentially.
  - **Rule:** the phase-5 smoke test measures one full-data run. If the full plan fits in 5 days, run it; otherwise the core plan with D-021's extra seeds where a gap is within the seed spread. Two days are kept in reserve for killed runs or a busy GPU.
  - **Split by comparison, not by cost:** runs compared directly share hardware. The IME server runs the whole ladder (D-037), its controls (D-026, the D-023 lag runs) and all their seeds, plus tuning of the proposed model. Colab runs development, dev-mode smoke tests, baseline tuning and the final runs of the GNN baselines (D-025). Phase 9 evaluates every checkpoint on test once, in one place. **Why:** the ladder's paired gaps may be small (D-004: 7% of northeast edge-hours differ), so precision or kernel differences must not enter them; the baseline comparison expects larger gaps. Colab adds few GPU-hours, but keeps the baselines from queueing behind the ladder in phase 8.
  - **Requires:** final runs refuse a GPU without bf16 (D-009 amendment); final runs record the git commit and a gold-layer fingerprint (D-011), and evaluation refuses a checkpoint whose fingerprint differs; one W&B project for both machines (`wandb sync` afterwards if the server has no internet); resumable, skippable runs (D-013).
  - **Check (phase 6):** one baseline configuration × 3 seeds on both machines; the gap between machines must be small against the seed spread, or the baselines' final runs move to the server too.
  - **D-014 on the server:** the gold layer is copied to `/var/fasttmp`, checkpoints and run records go to the home directory; Drive is not needed there.
- 2026-12-10: **server access tested** (the user's account works; first attempts the same day were refused until it was activated). Checked on brucutuvii: Debian 13, 2× RTX A6000 48 GB (idle), driver 620.70, CUDA 13.4/13.5, 32 threads, 443 GB RAM, `/var/fasttmp` 420 GB free, system Python 3.13 and no `uv`, internet to PyPI, the ONS S3 bucket and W&B works. Answered: internet access, driver/CUDA, `/var/fasttmp` space, GPU memory. Still open, to find out by testing: several processes on one GPU, the `/var/fasttmp` cleaning policy. Status stays `Proposed`: the plan's size is set by the phase-5 smoke test (the rule above), and the split is decided with it. Credentials are in the gitignored `.env`, never in commands or commits.

### D-029 Optional run logs by step
`Decided` · 2026-11-24
- **Decision:** every entry point logs to the terminal. With `--save-log`, it also writes the full log, DEBUG included, to `src/logs/<step>/<UTC timestamp>.log`, where the step is a relative path such as `data/bronze`, `data/silver` or `model/DCRNN`. Timestamps are UTC in file names and log lines. Outputs name the log of the run that built them (`run_log` in `_bronze_meta.json`).
- **Why:** costly steps (full rebuilds, training) need a record that outlives the terminal; quick runs don't. Grouping by step keeps data and model logs apart.
- **Colab:** set `$WIND_GNN_LOG_ROOT` to a Drive folder, since the runtime's disk is wiped when a session ends.
- **Code:** `scripts.utils.log` (`setup_logging`, `new_log_file`) and `scripts.utils.paths.resolve_log_root`. `src/logs/` is gitignored.

### D-031 How the EDA is organized
`Decided` · 2026-11-27
- **Decision:** one notebook per question, not per source, in `src/notebooks/` (`01_time_conventions`, `02_node_definition`, `03_target_quality`, `04_curtailment`, `05_inmet`, `06_era5`, `07_spatiotemporal_structure`). Each ends with the decision it supports, recorded here. Queries and checks live in `scripts.eda` (tested); notebooks only call them and plot. Per-source health profiling (nulls, missing rows, duplicates, ranges) is a script, not a notebook.
- **Why:** most phase-2 decisions need several sources at once (curtailment: capacity factor + both constrained-off tables; node definition: capacity factor + registry + SIGEL). Code in the package can be tested and reused by silver's validation.
- **Plots:** plotly. Notebooks are committed with their outputs, after a clean run, and show the git commit and the bronze fingerprints. The renderer also embeds a PNG, because GitHub does not show interactive plotly output. Exports go to `src/data/figures/<layer>/<notebook>/` (HTML and PNG; gitignored, rebuilt by rerunning).
- **Memory:** every query selects its columns up front and streams (`collect(engine="streaming")`). Two queries crashed the 3 GB WSL machine: a full read of the 83M-row plant-detail table, and a `group_by` over (plant, half-hour) on it (tens of millions of groups; streaming does not help when the result itself is that large). Such counts come from part-by-part processing or from what bronze already recorded (`scripts.eda.bronze.part_metadata`). Notebooks run under a memory cap, so a runaway query kills the kernel and not WSL: `systemd-run --user --scope -p MemoryMax=2200M -p MemorySwapMax=0 uv run jupyter nbconvert ...`.
- **Profiles:** `uv run python -m scripts.eda.profile [--source NAME]` writes `src/data/profiles/bronze/<source>.{md,json}` and `index.md` (gitignored): column statistics, monthly coverage, gaps on each entity's grid by length, and duplicate keys split into exact copies and conflicting rows, with the columns in which they differ. Mixed-type tables are profiled on their wind rows only.
- **Data snooping:** quality checks may use every period. Anything that shapes the model (window length, features, correlation graphs) is analysed on train only (D-020).
- **Dependencies:** `plotly`, `kaleido` (PNG export, uses the local Chrome), `ipykernel`, `nbconvert`, in the `eda` dependency group. Local `uv` installs it by default; `pip install` on Colab does not.

## Evaluation and baselines

### D-020 Study period and splits
`Decided` · 2026-11-21
- **Decision:** the study period starts in 2021-10. Splits are chronological, one full year for each evaluation split:
  - train: 2021-10 → 2024-10
  - validation: 2024-11 → 2025-10
  - test: 2025-11 → 2026-10
- **Why:** curtailment information (`flg_geracaorestrita`, curtailment reasons) exists only from 2021-10, and curtailment must be handled explicitly. Full years cover the whole seasonal cycle, including the northeast's strong wind season (roughly Jul–Nov).
- **Requires:** everything fitted on data (scalers, correlation graphs) is fitted on train only.
- 2026-11-27: finding (bronze EDA): curtailment grew from 1.0% of node half-hours in 2021 (Oct–Dec) to 1.5% (2022), 9.0% (2023), 24.1% (2024), 41.3% (2025) and 40.0% (2026 to date); estimated energy lost went from 0.15% to about 20%. Validation and test are far more curtailed than train. Status unchanged; revisit with `04_curtailment`.
- 2026-11-27: `04_curtailment`: the splits also differ in *why* output is limited: reliability limits (CNF) dominate train (58% of limited half-hours), energy limits (ENE, in daylight) dominate test (65%). Status unchanged; whether this needs a different split depends on D-022.
- 2026-12-04: kept by the user after `04_curtailment` and D-022. With available power as the target, the target means the same in every split; what still shifts is the past curtailment flag (10.1% of train half-hours, 41.0% of test) and which hours the main score uses (test daylight under-represented). The shift is reported, with metrics by hour of day. Rejected: an earlier test year (shrinks train to about two years and tests a past regime) and random or blocked splits (neighbouring hours leak between splits). Rolling origins within the test year stay optional (D-021).
- 2026-12-10: **boundaries** (decided by the user): a training sample whose forecast targets fall in validation is dropped, and likewise a validation sample whose targets fall in test. Inputs may reach back across a boundary (past data). Cost: 12 h of origins per boundary.
- 2026-12-11: final runs are refitted on train + validation before the test evaluation (D-021).

### D-021 Folds and seeds
`Decided` · 2026-12-05 (proposed 2026-11-21; seed count may rise with D-015)
- **Decision:** one chronological split (D-020) with 5 seeds. Add rolling-origin folds only if the compute budget (D-015) allows.
- **Why:** the deadline; seed spread is what D-011 reports.
- 2026-12-04: the optional addition is rolling origins within the test year (e.g. four quarters, retraining before each), at about 4× the runs. It shows stability over time; it does not change which hours are curtailed.
- 2026-12-05: **decided by the user** (amends the 5 seeds above):
  - **Tuning** (phase 7, on validation): 1 seed per configuration.
  - **Final runs** (the D-037 ladder, controls and baselines): 3 seeds, the same seeds for every model, so edge sources are compared on paired differences. A comparison whose gap is within the seed spread gets 2 more seeds (5 in total). If the university's server becomes available (D-015), all final runs may use 5.
  - **Diebold–Mariano test** on the test-period errors for the key pairs of the ladder (each step against the one before, and the proposed model against the strongest baseline), per horizon band, with a variance estimate that allows for autocorrelated errors (forecast errors overlap across horizons and hours). It gives significance from variation over time; the seeds give it from training randomness. Both are reported.
  - **Why:** the gaps the paper claims are likely small (in the northeast the hourly and fixed graphs agree in 93% of edge-hours, D-004), and D-011 forbids claiming a gap smaller than the seed spread, which needs more than one seed to measure. Seeds multiply the cost, so they are spent only on final runs.
  - Folds: one chronological split (D-020); rolling origins stay optional.
- 2026-12-11: **final runs refit on train + validation** (decided by the user, confirmed by the professor). The design is chosen on validation as before; each final run is then retrained on train + validation and evaluated once on test (D-027).
  - **Why:** the final model sees validation's curtailment regime (about 40% of hours, against 10% in train) and 4 of the 5 groups without train hours.
  - **Cost:** about a third more run time, and no early stopping: the number of epochs is fixed from the run fitted on train alone. Scalers and climatologies are refitted on the same range.
  - **Requires:** every baseline is refitted the same way.

### D-022 Horizon and metrics
`Decided` · 2026-11-21
- **Horizon:** h = 1…12 h, reported per horizon; the main result is the band 4–8 h (amended 2026-12-04, below). h stays configurable.
- **Metrics:** MAE and RMSE on capacity factor, which is comparable across nodes, per horizon; plus a skill score against the strongest simple baseline at each horizon (amended 2026-12-04, below).
- **Masking:** missing time steps are masked out of both the loss and the metrics. Curtailed steps: see the 2026-12-04 entry below (amended).
- 2026-11-29: horizon (`07_spatiotemporal_structure`, train): persistence beats the month-and-hour climatology up to about 4 h (RMSE 0.094 at 1 h, 0.264 at 6 h, climatology 0.217); persistence with the daily cycle added back, up to about 7–8 h. This supports h = 1–6 h as the main result.
- 2026-11-27: finding (bronze EDA): masking curtailed steps would remove about 40% of validation and test targets. If curtailment happens mostly in windy hours (to check in `04_curtailment`), masking biases the evaluation toward calm conditions. Compare with predicting the unconstrained output (`val_geracaoreferencia`, an ONS estimate).
- 2026-11-27: `04_curtailment` results. A mask on the hourly target removes 10.7% of train, 40.6% of validation and 43.0% of test node-hours. Curtailment is concentrated in daylight (energy limits, ENE): about 85% of test node half-hours between 09 h and 13 h are limited, so a masked test is mostly night hours. It also rises with wind up to about 10 m/s (train: 2% at 1–2 m/s, 20% at 10–11 m/s). ONS's unconstrained estimate (`val_geracaoreferencia`) misses measured output by 13.5–20.6 MW on average where no limit applies (mean output 68–92 MW), so it is a poor stand-in target. Options: **A** mask curtailed steps and report metrics by hour of day and split with the share scored (recommended); **B** use the unconstrained estimate as target on curtailed steps; **C** forecast output including curtailment. Past curtailment enters as an input channel in every option (the limit is set in real time). Waiting for the user's decision.
- 2026-12-04: **curtailed steps** (decided by the user; option B, restricted). Masking every curtailed step was rejected: it removes 39–43% of validation and test, mostly in daylight.
  - **Training target:** on a curtailed half-hour where every plant of the ONS node has valid measured wind (`flg_dadoventoinvalido` = 0), the target is ONS's estimate `val_geracaoreferencia`, never below measured output. Other curtailed half-hours are masked. About 4% of train and 7% of validation targets are masked instead of 10% and 39% (ONS-node half-hours; likely higher after aggregation to hours and stable groups, not yet counted).
  - **Inputs:** measured output plus the past curtailment flag (D-018 amendment); the estimate is never an input.
  - **Evaluation:** the main result is scored on measured, uncurtailed hours only. A second result scores all hours with the estimate on curtailed ones, labelled as such, and is reported by hour of day.
  - **Evidence** (`04_curtailment` §5, `scripts.eda.curtailment`; train and validation only, unlimited half-hours where the estimate can be checked): with all wind valid, the estimate's bias is +1.0 MW (train) and +2.7 MW (validation), mean absolute error 9.6 and 12.1 MW (mean output 67 and 95 MW). With some wind missing it is −26.5 and −19.6 MW, error 28.9 and 24.8 MW. Cause, from ONS procedure RO-AO.BR.13 Rev. 09 (18/06/2026), item 5.2.2.5: a plant with failed wind or availability data is left out of its conjunto's estimate. The estimate comes from each plant's wind-to-power curve applied to measured wind every half-hour (items 4.10, 5.2.2.2); new plants without a curve use past generation (5.2.2.7). Per-node bias corrections fitted on train made validation worse (15.4 → 23.7 MW), and summed plant estimates (`val_geracaoestimada`) match the node estimate.
  - **Limits:** accuracy is checked only on unlimited half-hours; it is assumed, not shown, during limits. Whether older data was recalculated under the current revision is unknown. The curve-fitting rules (Submódulo 2.4) were not read.
  - **Check:** training on the estimate should not raise error on measured, uncurtailed test hours; compare with the plain mask.
- 2026-12-06: **hourly rule and unknown hours** (decided by the user, D-038). A limited hour's training value is the larger of the published output and the mean of its half-hours (estimate on limited ones, measured output on the other); null if a limited half-hour lacks valid wind. Node-hours with no curtailment record (1.2%) are unknown: neither target is scored.
- 2026-12-07: counted at the group level (D-038): the main score covers 83.8% of active group-hours in train, 57.9% in validation and 55.2% in test; the training target is null on 10.5%, 9.6% and 4.4%. Open: 746 group-hours whose training target exceeds capacity (the estimate above installed capacity).
- 2026-12-10: **metrics by season** (decided by the user, `08_silver_eda` §8): results are also reported per meteorological season (DJF, MAM, JJA, SON), as they are by hour of day. Curtailment is seasonal (northeast limits peak in Jul–Oct), so the main score keeps fewer windy-month hours and, within a month, the calmer ones; a single overall score is weighted toward calm months. Seasons rather than months keep enough hours per cell for the Diebold–Mariano tests (D-021).
- 2026-12-10: **model selection** (decided by the user): early stopping uses the training-target loss on validation (the loss being optimized, on ~90% of validation hours); design choices in phase 7 are compared on the main score, with the training-target score as a check. Why: the main score covers ~58% of validation, mostly at night (`08_silver_eda` §8), so it is too sparse and noisy to stop on.
- 2026-12-04: **horizon** (decided by the user, before any model result). Main band 4–8 h; results reported for 1–12 h, which costs nothing since the model forecasts all horizons at once. Below about 4 h persistence leaves little to gain; 4–8 h is intraday. Headline: skill against persistence with the daily cycle added back (`CF(t) − mean(t) + mean(t + h)`, means per node, month and hour, fitted on train), the best simple forecast at 4–8 h (`07` §1), averaged over 4–8 h. No weather forecasts as inputs: day-ahead is out of scope.
  - **Evidence:** `07_spatiotemporal_structure` §4 (train, best node chosen on the first half and scored on the second): beyond a node's own anomaly at t, the best upstream node's anomaly at t adds a median 0.03 R² at 4–10 h, about 5% of the variance the node's own history leaves (own R² 0.45 at 4 h, 0.24 at 8 h). The best upstream node beats the best downstream one at 74–75% of 68 nodes at 2–4 h, 68–71% at 5–8 h and 60–62% at 9–12 h (50% if direction did not matter). It stays about 100 km away instead of moving farther as h grows, so the signal at 4–8 h is not plain advection from far upstream (*inference*). Single best node, linear, static SIGEL direction: a graph combining many nodes may gain more (not tested).
- 2026-12-04: Proposed → Decided (horizon, metrics and curtailed steps).
- 2026-12-11: results by hour of day and by season confirmed by the professor. The other proposed metrics (ramp hours, censored score, no curtailed neighbour, capacity-weighted error) are decided later: they come from the same forecasts, so they cost no extra runs.

### D-023 ERA5 reanalysis leakage
`Decided` · 2026-11-21
- **Problem:** ERA5 is a reanalysis. Its value at time t comes from data assimilation over a window that can include observations made after t, and its public release lags by days. Using ERA5 at t as "available at t" can leak a little future information, through the edges (D-018) as much as through inputs.
- **Options:** state it as an assumption in the paper; lag the ERA5 inputs; use INMET observations as the live weather source (see D-019).
- **Decide before:** the silver layer.
- 2026-11-29: `05_inmet`: INMET is too sparse near the farms to be the live weather source (see D-019's note), so ERA5 stays the weather source; the choice is between stating the assumption and lagging ERA5.
- 2026-12-03: `06_era5` (train): lagging ERA5 by 1, 3, 6 and 120 h lowers its speed correlation with measured wind from 0.81 to 0.80, 0.73, 0.59 and 0.38; the median direction change is 2.6°, 6.7°, 10.8° and 10.9°.
- 2026-12-05: **Open → Decided by the user: both.**
  - **Main runs:** ERA5 at t is an input at origin t, stated as an assumption: the study is a hindcast that uses data as published after the fact. Stated together with the curtailment-flag availability (D-018) as one assumption (accepted 2026-12-05).
  - **Sensitivity run:** each weather-driven model is rerun with ERA5 lagged by the length of ERA5's assimilation window, so that no observation made after t can reach the edges. About 12 h, from memory of ECMWF's documentation; to be checked before the run. If the gain of hourly weather edges over the fixed-direction edges (D-004) survives the lag, leakage did not produce it.
  - **Why it matters:** leakage would help exactly the weather-driven edges and the weather-as-features control (D-026), not the distance or fixed-direction baselines, so it would inflate the gap the paper claims.
  - **Rejected:** a 120 h lag. It imitates ERA5's publication delay, but weather 5 days old is close to the usual wind (speed correlation 0.38), so that run would mostly reproduce the fixed-direction source and say little about leakage.
  - **Cost:** one extra configuration per weather-driven model (D-015).
- 2026-12-15: **implemented in the loader** (M2, `transforms.lagged`): gold's wind array is shifted k hours later, with NaN in front. The first k origins read NaN wind, and no index wraps to gold's last hours, which are test data (a code-review finding on `ranges.origins`, which therefore takes no lag). Test: `test_lagged_wind_before_gold_is_nan`.

### D-024 Simple baselines
`Decided` · 2026-11-21
- **Decision:** persistence, diurnal persistence (the same hour yesterday), and per-node linear AR(p) on lagged values.
- **Why:** at short horizons persistence is hard to beat, and reviewers check it first. These baselines also catch pipeline bugs.
- 2026-12-04: add persistence with the daily cycle added back (`CF(t) − mean(t) + mean(t + h)`, means per node, month and hour, fitted on train): the strongest simple forecast at 4–8 h (`07` §1) and the headline reference of D-022.

### D-025 Further baselines
`Proposed` · 2026-11-21
- **Decision:**
  - Climatology: the average for that hour and month at that node.
  - A deep model with no graph: a per-node MLP or LSTM on the same node features. It shows whether the graph adds anything at all.
  - 2–3 GNN baselines from D-017.
  - Optional: ONS's own forecast (`previsao_vs_programado`) as an operational reference. It's keyed by `cod_usinapdp` and made day-ahead, so it may only be comparable for aggregates.
- **Open within it:** which edges the GNN baselines get (fully connected, distance-based, or their own learned adjacency).
- **Optional:** variants of AR and the no-graph model with weather inputs (ARX).
- 2026-12-04: include a distance-based graph with about the same number of neighbours as the weather-driven graph, to separate the effect of sparsity from that of wind direction (agreed with the user).

- 2026-12-15: **scope set by the user (D-041):** four GNN baselines, adapted from their official MIT code: Graph WaveNet, MTGNN, AGCRN and DCRNN. DCRNN is the first to cut, then MTGNN (ROADMAP's cut list). Their edges: their published learned adjacency, or `dense_weights` of an edge builder and decay, by config.
  - **Candidates, `Open`** (sent by the professor): StemGNN and FourierGNN. Facts (checked 2026-12-15): both are univariate as published (`[B, L, N]`) and learn their dependencies without a given graph; StemGNN's repo has no licence file and calls `torch.rfft`/`irfft`, removed from current PyTorch, so it would be reimplemented from the paper; FourierGNN is MIT and hardcodes `cuda:0`. To decide by Dec 19 on: what each adds beyond the learned-graph baselines already chosen; its adaptation cost; D-015's run budget (each GNN baseline costs 3 final seeds). Built as MODEL_PLAN's gated component M9c only if chosen.

### D-026 Weather-as-features control
`Decided` · 2026-11-21
- **Decision:** a required experiment: the proposed model with weather as node features and non-weather edges (distance-based or fully connected).
- **Why:** it answers the obvious reviewer question: does weather help because it shapes the graph, or would it help just as much as a plain input? If weather edges beat this control, the paper's claim stands.

### D-027 Design freeze and a single test evaluation
`Decided` · 2026-11-21
- **Decision:** model development iterates on validation only, up to a design freeze (date in ROADMAP.md). After the freeze: no architecture changes, only the final runs. The test set is evaluated once, after the freeze. A poor test result is reported; it doesn't reopen development.
- **Requires:** every variant tried is logged in W&B, so the paper can say honestly what was explored.

### D-037 Edge-source ablation
`Proposed` · 2026-12-05
- **Decision:** the paper's main experiment is a ladder in which each step adds one thing:
  1. no graph (D-025);
  2. distance, fixed kernel, with a matched number of neighbours (D-025);
  3. learned distance decay (D-035);
  4. fixed prevailing direction (D-004);
  5. hourly ERA5, hard mask (D-035);
  6. hourly ERA5, soft features with wind-conditioned decay (D-035);
  7. plus weather nodes, with cells chosen by back-trajectories (D-019, D-036).
- **Controls:** weather as node features (D-026); a GNN with a learned adjacency (D-025); ERA5 lagged by the assimilation window (D-023).
- 2026-12-09: candidate variant of steps 5–6: undirected edges between groups closer than d₀ (D-035, idea, not decided).
- **Core vs optional:** proposed core 1, 2, 4, 6 and 7; optional 3 and 5. The compute budget decides (D-015): each step runs with every seed (D-021).
- **Report by region** (northeast vs South): the trade winds keep the northeast's graph nearly static, while fronts make the South's vary (the user's hypothesis, confirmed by `06` §6: the hourly edge differs from the fixed one in 7% of edge-hours in the northeast and 33% in the South). A pooled score is dominated by the northeast (93% of nodes), where steps 4 and 5 will be close. The South has 13 nodes, so its result is noisy.
- **Scope (*inference*):** steps 6 and 7 are new model code in phase 7, which ends on Jan 10 (ROADMAP). If time runs short, 7 is the first to go, as D-019 already is.
- 2026-12-15: **written as edge builder × decay** (D-035 amendment, MODEL_PLAN §A.2). Which pairing is reported per step is settled in phase 7; the code allows every pairing:

| Step | Edge builder | Decay | Wind features |
|---|---|---|---|
| 1 no graph | `none` | `none` | off |
| 2 distance | `distance_topk` | `distance_kernel` | off |
| 3 learned distance | `distance_topk` or `full` | `learned_distance` | off |
| 4 fixed direction | `prevailing` | `none` or `learned_distance` | off |
| 5 hourly hard | `hourly_hard` | `none` | on |
| 6 hourly soft (main) | `hourly_hard` | `wind_conditioned` | on |
| 6 ablation | `full` | `wind_conditioned` | on |
