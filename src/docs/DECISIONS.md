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
`Proposed` · 2026-11-21
- **Decision:** gold = arrays on a regular time grid, `[T, N, F]` (`.npy`/memmap or Zarr), plus a missing-data mask. Parquet is used up to silver only.
- **Why:** windows are contiguous zero-copy slices (`torch.from_numpy`, memmap); the CPU does no per-sample pivoting or filtering (Colab has few cores); missing values are explicit, so loss and metrics are masked consistently.
- **Trade-off:** larger on disk than Parquet. Nodes commissioned after the start date add padding, which the mask covers.
- **Revisit if:** disk or Drive space binds → Zarr with compression.

### D-003 ERA5 point extraction
`Proposed` · 2026-11-21
- **Decision:** extract the 4 grid cells around each node (the ones bilinear interpolation needs) once, store them in `raw/` (D-001) and cache them on Drive.
- **Why:** the full grid is far larger than what the nodes need.
- **Trade-off:** the CDS API queue is slow, and a Zarr store chunked by time is slow to read as point series.
- 2026-12-03: what landed in `raw/` is full regional grids, not per-node extracts (`raw/SOURCES.md`), and bronze keeps every cell (D-028). Proposal: extract each node's 4 cells in silver. Status unchanged, to be confirmed.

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
`Proposed` · 2026-11-27
- **Decision:** ONS `din_instante` is Brasília legal time (`America/Sao_Paulo`), and each timestamp labels the **start** of the interval it averages. Silver localizes it to `America/Sao_Paulo` and converts it to UTC, the clock of ERA5 and INMET. The study period (2021-10 →) has no daylight saving, so there this is a fixed UTC−3.
- **Availability:** a value labelled t covers [t, t + step), so it is fully observed only at t + step. At a forecast origin T, the latest usable value is labelled T − step. Treating the label as the observation time leaks one step.
- **Evidence** (notebook `01_time_conventions`):
  - **2023-08-15 blackout** (ONS report "RAP 2023.08.15 08h30min"): in all four generation tables (`fator_capacidade`, `geracao_usina_horaria`, both constrained-off tables), wind output first falls in the interval that starts at the event's Brasília time; under UTC the fall would come 3 h later. The size of the fall fits start labels: half-hourly first falls of 0.76–0.77 against a full fall of 0.83, hourly ones of 0.37–0.38 (the event is halfway through the hour). Measured wind speed did not drop.
  - **Daylight saving:** `fator_capacidade` and `geracao_usina_horaria` skip 00:00 on every daylight-saving start date in their span (10 of 10 and 13 of 13), with no other irregular days. On the days the clocks went back, the repeated 23:00 has one row per node: one of the two hours was dropped or merged.
  - **Intra-semihour curtailment:** 99.998% of curtailment start and end times fall within the 30 min after their label. 99 exceptions: 97 in 2023-09, filed under the previous half-hour; one with start and end swapped.
- **Limits:** the event fixes 2023 and the daylight-saving check fixes 2006–2019 for two tables; other years assume the convention did not change. To check per year by lag correlation with INMET, after removing the daily cycle, once stations are matched to nodes (`05_inmet`). `disponibilidade_usina` and `previsao_vs_programado` are not checked yet. A written statement from ONS would make the convention citable.
- **Before 2019:** the repeated hour at the end of daylight saving is unreliable. Outside the study period.
- 2026-11-29: `05_inmet` checked the clock in every year from 2021 to 2026: the plants' measured wind best matches INMET (UTC) at an offset of −30 or 0 min each year; a wrong clock would move it by 180 min. The "other years" limit above is resolved for the study period.

### D-032 Target cleaning rules
`Proposed` · 2026-11-29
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

### D-033 INMET time convention and invalid data
`Proposed` · 2026-11-29
- **Time:** an INMET observation labelled `L` (UTC, `data` + `hora_utc`) describes the period just before `L` and is available at `L`. Evidence: INMET wind at `L` best matches the plants' measured wind in `[L − 30 min, L)`, then `[L, L + 30 min)`, then `[L − 60, L − 30)`; the extreme columns are named "in the previous hour" (`NA HORA ANT.`).
- **Mask:** missing speed or direction (including direction without speed); speed above 40 m/s or negative; direction outside 0–360°; a non-calm (speed, direction) pair repeated for 3 h or more.
- **Convert:** speed and direction to `u`/`v` (meteorological convention); calm gives `u = v = 0`; 0° and 360° both mean north.
- **Usable station:** at least 80% of the study period's hours with speed and direction (229 of 705 stations).
- **Effect:** near the farms (stations within 100 km), 37.35% of station-hours masked, almost all missing data; stuck readings are 0.06%.
- **Evidence:** notebook `05_inmet`; code `scripts.eda.stations`.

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

### D-005 Always add self-loops
`Proposed` · 2026-11-21
- **Decision:** every node always has an edge to itself.
- **Why:** a node with no active incoming edges otherwise gets a softmax over a row that is entirely −∞, which returns NaN.
- **Requires:** a test for the case of a node with no incoming edges.

### D-006 Edge-builder output format
`Open` · 2026-11-21
- **Options:** dense mask/adjacency `[B, T, N, N]`, or top-k neighbour indices and weights `[B, T, N, k]`.
- **Constraint:** every edge source must produce the same format, so fix it early. Depends on D-007.
- **Constraint:** the format must also cover edges between two node types (D-019): one tensor per relation, of shape `[B, T, N_dst, N_src]` (or top-k per relation). A farms-only format would have to be redone.

### D-007 Number of nodes N, and dense vs. top-k attention
`Proposed` · 2026-11-21
- **Question:** how many nodes N (plants or conjuntos) the model will have.
- **Memory:** attention scores grow with B·T·N²·heads per layer. At fp16 with batch 32, a 168 h window and 4 heads: ~1.7 GB per layer at N = 200, ~11 GB at N = 500.
- **Mitigations:** top-k neighbours in fixed-shape tensors (memory grows with N·k), or compressing the time axis before spatial mixing (as Graph WaveNet does).
- 2026-11-29: window length (`07_spatiotemporal_structure`): the anomaly autocorrelation is 0.92 at 1 h, 0.42 at 24 h and 0.05 at 168 h (below 1/e from 27 h), so a 168 h input window covers the target's memory.
- **Proposal (2026-11-27): nodes are stable groups of ONS nodes, N = 156** (at most 152 active in a month). Two ONS nodes are in one group when some plant was published under both, directly or through a chain of plants (`scripts.eda.nodes.stable_groups`, from the plant-detail table's plant → conjunto history). A group holds the same plants for the whole study period.
  - **Target:** hourly generation and installed capacity summed over the group's member nodes in `fator_capacidade`, so the target stays the published one. Position: capacity-weighted collector coordinates of the members, optionally refined with SIGEL turbines (every group with plant detail has turbines).
  - **Why:** ONS conjuntos are reorganized (240 of 1,082 plants were published under more than one node since 2021-10), so an ONS node's capacity factor is not comparable across a reorganization. Plants would be stable but give N = 1,082, about 50 GB per dense attention layer at the sizes above; stable groups need about 1 GB, so dense attention stays possible. Plant-level output also reproduces the target only approximately (95.2% of node-hours within 1% of capacity; cause open).
  - **Price:** 17 groups merge 2–7 ONS nodes, some of which ONS operates separately today, so the graph is coarser there than the grid.
  - **Evidence:** notebook `02_node_definition`.
- 2026-11-27: Open → Proposed (stable groups), waiting for the user's confirmation.

### D-016 GNN layers on dense tensors
`Proposed` · 2026-11-21
- **Decision:** GNN layers are written in plain PyTorch and operate on dense tensors, in the format fixed by D-006.
- **Why:** small graphs whose edges change at every step batch naturally as tensors. Most reference models (Graph WaveNet, AGCRN, MTGNN, StemGNN, FourierGNN) are written this way, and custom layers (masked attention, learned distance decay) are short.
- **Trade-off:** GATv2-style attention and heterogeneous graphs (e.g. station → plant) must be written by hand.

### D-018 Weather is used only to build edges
`Decided` · 2026-11-21
- **Decision:** farm nodes carry no weather features. Their features are past generation and capacity factor. Weather enters the model only through the edges it builds.
- **Why:** every model then sees the same node features, so the graph is the only difference between the proposed model and the baselines. That is the paper's claim.
- **Leakage:** edges used to forecast t+1…t+h may only use weather up to t. They are built from the input window, or fixed at the forecast origin for the whole horizon.
- **Wind direction:** ONS gives wind speed but no direction, so direction comes from ERA5 (u/v at 100 m) or INMET stations. Interpolate u/v, never angles.
- **Requires:** the weather-as-features control (D-026).

### D-019 Heterogeneous farm + weather-station graph
`Open` · 2026-11-21
- **Idea:** a variant with two node types, wind farms and INMET weather stations. Stations carry weather observations as node features, and station → farm edges follow the upwind direction. Here D-018 applies to farm nodes only.
- **Why:** INMET observations are real measurements, available at the time they're reported (no reanalysis leakage, D-023). Upwind stations see a weather change before the farm does.
- **Trade-off:** message passing between two node types is written by hand (D-016). INMET has gaps, 9999 codes and station outages, so station features need a mask. Gold gains station features `[T, S, F_s]` with a mask, and farm–station geometry `[N, S]`.
- **Requires:** its own control: a farms-only graph whose nodes get the same station data as inputs.
- **Go/no-go:** build the farms-only model first; add this variant only if that model works by the date in ROADMAP.md. The number of INMET stations near the farms (bronze EDA) decides whether it's worth it.
- 2026-11-29: `05_inmet`: of 202 nodes, 16 (8%) have a usable INMET station (wind present in at least 80% of the study period's hours) within 25 km, 35 (17%) within 50 km and 74 (37%) within 100 km, through 4, 10 and 22 distinct stations; the stations near the farms miss 37% of their hours. A station-to-farm graph would reach a minority of nodes through few stations. Leaning no-go; the decision stays with the user.

## Training and efficiency

### D-008 Windows sliced by index
`Proposed` · 2026-11-21
- **Decision:** store each series once and slice windows by start index; never materialise windows in advance. If the gold tensors fit in GPU memory, keep them there and slice on the GPU.
- **Why:** removes duplicate storage and the CPU data loader as a bottleneck.

### D-009 Precision picked from the detected GPU
`Proposed` · 2026-11-21
- **Decision:** bf16 autocast on L4/A100; fp16 autocast with a gradient scaler on T4. Select it from the detected GPU, never hard-code it.
- **Why:** sessions may fall back to a T4, which has no bf16 support.

### D-010 `torch.compile` deferred
`Proposed` · 2026-11-21
- **Decision:** try `torch.compile` only once the model is stable.
- **Why:** recompiles and compile errors slow down iteration. Fixed shapes (e.g. top-k) avoid recompiles.

### D-011 Statistical reproducibility
`Decided` · 2026-11-21
- **Decision:** training results are reproducible statistically, not bit for bit.
  - Fix every seed: Python, NumPy, torch and the DataLoader workers.
  - Don't force deterministic GPU algorithms.
  - Run every configuration with several seeds (how many: D-015) and report mean ± spread.
  - Compare edge sources on the same set of seeds. Don't claim a difference smaller than the seed spread.
- **Why:** bit-exact reruns hold only on the same GPU model, driver and torch/CUDA versions. Colab guarantees none of these: L4, A100 or T4 depending on the day, a preinstalled torch that changes over time, and bf16 vs. fp16 by GPU (D-009). Forcing determinism would also slow training, and operations without a deterministic implementation raise errors.
- **Scope:** training only. The data pipeline must be exactly reproducible: sort outputs before writing each layer, because Polars `group_by` doesn't keep row order unless given `maintain_order=True`.
- **Requires:** each run logs the GPU model, torch/CUDA versions, seed, git commit and config.
- **Debug flag:** a config option turns on deterministic algorithms (`torch.use_deterministic_algorithms(True)`, `cudnn.deterministic=True`, `cudnn.benchmark=False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`) on one machine. It is for checking that a refactor didn't change results or for chasing a NaN, never for reported results.
- 2026-11-21: Proposed → Decided (the user wants statistical reproducibility).

### D-017 Training loop and models written in-house
`Decided` · 2026-11-21
- **Decision:** one shared plain-PyTorch training loop for all models, and every model written in-house. Baselines (Graph WaveNet, AGCRN, DCRNN, …) are adapted from their official implementations.
- **Why:** every model runs under the same loop, so a comparison differs only by the model.
- **Requires:** check each baseline's licence and credit the source in the code.

## Experiments and infrastructure

### D-012 Dev mode and tuning budget
`Proposed` · 2026-11-21
- **Decision:** a dev-mode config with a small subset (~20 nodes × 1 year) for fast iteration and smoke tests. Tune hyperparameters on one fold with early stopping (ASHA/Hyperband). Run all folds × seeds only for final results.

### D-013 Running experiments on Colab
`Proposed` · 2026-11-21
- **Decision:**
  - Hydra multirun for small fixed grids (e.g. edge source × seed).
  - W&B sweeps for hyperparameter search: the sweep state lives on W&B's servers and survives disconnects.
  - Notebooks stay thin and run `!python -m <pkg>.train -m …` as a subprocess.
- **Why:** Colab sessions time out, and Hydra doesn't resume an interrupted multirun.
- **Requires:** every run is skippable. A run exits early if it already completed (a completion marker on Drive, or a finished W&B run with the same config).

### D-014 Where things run
`Proposed` · 2026-11-21
- **Decision:** run the data pipeline where RAM is largest and the disk persists (probably the local machine). Train on Colab, reading the gold layer from Drive.
- **Requires:** a compact gold layer (fp16, only the variables used) because of the 15 GB Drive limit.

### D-015 Experiment compute budget
`Open` · 2026-11-21
- **Question:** the number of ablations × seeds × folds the compute allows.
- **Where:** to be set in ROADMAP.md (phase 2). D-012, D-013 and D-021 depend on it.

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

### D-021 Folds and seeds
`Proposed` · 2026-11-21
- **Decision:** one chronological split (D-020) with 5 seeds. Add rolling-origin folds only if the compute budget (D-015) allows.
- **Why:** the deadline; seed spread is what D-011 reports.

### D-022 Horizon and metrics
`Proposed` · 2026-11-21
- **Horizon:** h = 1…6 h is the main result, reported per horizon; h stays configurable. Without observed weather after t as an input, skill over persistence shrinks after a few hours.
- **Metrics:** MAE and RMSE on capacity factor, which is comparable across nodes, per horizon; plus a skill score against persistence.
- **Masking:** curtailed and missing time steps are masked out of both the loss and the metrics.
- 2026-11-29: horizon (`07_spatiotemporal_structure`, train): persistence beats the month-and-hour climatology up to about 4 h (RMSE 0.094 at 1 h, 0.264 at 6 h, climatology 0.217); persistence with the daily cycle added back, up to about 7–8 h. This supports h = 1–6 h as the main result.
- 2026-11-27: finding (bronze EDA): masking curtailed steps would remove about 40% of validation and test targets. If curtailment happens mostly in windy hours (to check in `04_curtailment`), masking biases the evaluation toward calm conditions. Compare with predicting the unconstrained output (`val_geracaoreferencia`, an ONS estimate).
- 2026-11-27: `04_curtailment` results. A mask on the hourly target removes 10.7% of train, 40.6% of validation and 43.0% of test node-hours. Curtailment is concentrated in daylight (energy limits, ENE): about 85% of test node half-hours between 09 h and 13 h are limited, so a masked test is mostly night hours. It also rises with wind up to about 10 m/s (train: 2% at 1–2 m/s, 20% at 10–11 m/s). ONS's unconstrained estimate (`val_geracaoreferencia`) misses measured output by 13.5–20.6 MW on average where no limit applies (mean output 68–92 MW), so it is a poor stand-in target. Options: **A** mask curtailed steps and report metrics by hour of day and split with the share scored (recommended); **B** use the unconstrained estimate as target on curtailed steps; **C** forecast output including curtailment. Past curtailment enters as an input channel in every option (the limit is set in real time). Waiting for the user's decision.

### D-023 ERA5 reanalysis leakage
`Open` · 2026-11-21
- **Problem:** ERA5 is a reanalysis. Its value at time t comes from data assimilation over a window that can include observations made after t, and its public release lags by days. Using ERA5 at t as "available at t" can leak a little future information, through the edges (D-018) as much as through inputs.
- **Options:** state it as an assumption in the paper; lag the ERA5 inputs; use INMET observations as the live weather source (see D-019).
- **Decide before:** the silver layer.
- 2026-11-29: `05_inmet`: INMET is too sparse near the farms to be the live weather source (see D-019's note), so ERA5 stays the weather source; the choice is between stating the assumption and lagging ERA5.

### D-024 Simple baselines
`Decided` · 2026-11-21
- **Decision:** persistence, diurnal persistence (the same hour yesterday), and per-node linear AR(p) on lagged values.
- **Why:** at short horizons persistence is hard to beat, and reviewers check it first. These baselines also catch pipeline bugs.

### D-025 Further baselines
`Proposed` · 2026-11-21
- **Decision:**
  - Climatology: the average for that hour and month at that node.
  - A deep model with no graph: a per-node MLP or LSTM on the same node features. It shows whether the graph adds anything at all.
  - 2–3 GNN baselines from D-017.
  - Optional: ONS's own forecast (`previsao_vs_programado`) as an operational reference. It's keyed by `cod_usinapdp` and made day-ahead, so it may only be comparable for aggregates.
- **Open within it:** which edges the GNN baselines get (fully connected, distance-based, or their own learned adjacency).
- **Optional:** variants of AR and the no-graph model with weather inputs (ARX).

### D-026 Weather-as-features control
`Decided` · 2026-11-21
- **Decision:** a required experiment: the proposed model with weather as node features and non-weather edges (distance-based or fully connected).
- **Why:** it answers the obvious reviewer question: does weather help because it shapes the graph, or would it help just as much as a plain input? If weather edges beat this control, the paper's claim stands.

### D-027 Design freeze and a single test evaluation
`Decided` · 2026-11-21
- **Decision:** model development iterates on validation only, up to a design freeze (date in ROADMAP.md). After the freeze: no architecture changes, only the final runs. The test set is evaluated once, after the freeze. A poor test result is reported; it doesn't reopen development.
- **Requires:** every variant tried is logged in W&B, so the paper can say honestly what was explored.
