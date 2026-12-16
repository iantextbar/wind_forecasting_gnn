# CLAUDE.md: GNN wind-power forecasting (IJCNN 2027 paper)

Research code for a paper. Results must be reproducible and defensible to reviewers. Correctness and no leakage come before speed of iteration.

## Problem
Forecast **hourly wind-power output per node** in the Brazilian grid with a spatio-temporal GNN whose **directed, sparse edges are driven by weather** (i → j when the flow at i points toward j).

- **Nodes:** wind plants or plant clusters ("conjuntos"), identified by ONS `id_ons`.
- **Target:** capacity factor = generation / installed capacity, using installed capacity at that time (it changes as turbines are added).
- **Output:** forecasts for t+1 … t+h for every node. Main horizon band 4–8 h, results reported for 1–12 h (D-022); keep h configurable.
- **Edge construction must be swappable**: comparing edge sources is the paper's main experiment.
- **No leakage:** every input must be available at the forecast origin t. Observed weather after t is never an input.
- **Curtailment** (output limited by the grid operator) is not weather-driven and must be handled explicitly, never silently left in the target.

## Data
ONS open data: dados.ons.org.br, S3 bucket `ons-aws-prod-opendata` (use Parquet). ONS revises published values, so record the download date of every raw file. No download-date manifest exists yet.

All data lives under `src/data/` (gitignored; the root is configurable, see `scripts.utils.paths`). Raw files are in `src/data/raw/<folder>/`, one folder per dataset, each with the ONS data dictionary PDF (`DicionarioDados_*.pdf`).

### Core datasets
| Local folder (dataset slug) | Key fields | Resolution / period | Notes |
|---|---|---|---|
| `fator_capacidade_geracao_eolica_solar` (`fator-capacidade-2`) | `id_ons`, `nom_usina_conjunto`, `nom_tipousina` (filter to `"Eólica"`; also contains `"Solar"`), `din_instante`, `val_geracaoverificada` (MWmed), `val_capacidadeinstalada`, `val_latitudesecoletora` / `val_longitudesecoletora` | Hourly, 2009→ | Main target dataset. Node position is the capacity-weighted turbine centre (SIGEL, D-007); the fallback is these collector, not connection-point, coordinates. Two file schemes: yearly `FATOR_CAPACIDADE_YYYY` (2009–2021) and monthly `FATOR_CAPACIDADE-2_YYYY_MM` (2022→). **Numeric `val_*` columns are decimal strings** (e.g. `"0E-8"`): cast explicitly in bronze. |
| `constrained_off_eolica_detalhamento_usina` (`restricao_coff_eolica_detail`) | `id_ons`, `id_ons_conjuntousina`, `din_instante`, `val_ventoverificado` (m/s), `flg_dadoventoinvalido`, `val_geracaoverificada`, `val_geracaoreferenciafinal`, `flg_geracaorestrita` | Semi-hourly, Oct 2021→ | Per-plant generation and measured wind **speed (no direction)**. JSON data dictionary is outdated; trust the file schema. |
| `constrained_off_eolica_usina_conjunto` (`restricao_coff_eolica_usi`) | `val_geracao`, `val_geracaoreferencia`, `val_disponibilidade`, `cod_razaorestricao` / `dsc_restricao` (curtailment reason) | Semi-hourly, Oct 2021→ | Curtailment information. |

### Other downloaded datasets (role not yet decided)
- `constrained_off_eolica_intra_semihora`: sub-semi-hourly curtailment events (`hor_inicial`, `hor_final`, `num_minutosrestricao`), Oct 2021→.
- `geracao_usina_horaria`: hourly generation for all plant types, 2000→. `val_geracao` is a string in old files and a double in new ones (schema drift).
- `disponibilidade_usina`: plant availability (`val_potenciainstalada`, `val_dispoperacional`). Has a gap: 2015_01–02, then 2023→. **No wind plants** (thermal, hydro, nuclear only), so not used.
- `previsao_vs_programado_eolica_solar`: ONS's own forecast vs. scheduled values, daily files from Oct 2024; a possible baseline. Keyed by `cod_usinapdp`, not `id_ons`.
- `cadastro_*`: static registries (installed capacity per generating unit, operating mode, plant ↔ conjunto membership with validity dates). Membership changes over time, so join on the validity interval.
- `aneel_sigel_eolicas/<UTC stamp>/` (not ONS): ANEEL SIGEL snapshot of turbines (rated power, hub height, rotor diameter, location), farms by licensing phase (incl. start of operation), and per-farm wake-interference regions with prevailing wind direction. Current state only, so time-varying use must respect commissioning dates. Links to ONS nodes via `CEG` → `cadastro_relacionamento_usina_conjunto`. Bronze: `sigel_aerogeradores`, `sigel_parques`, `sigel_regiao_interferencia`.

### Weather
- **ERA5:** hourly, 0.25°, includes 100 m u/v wind. ERA5 at t is treated as available at t (a stated hindcast assumption), with a lagged sensitivity run (D-023). The 0.5° context grids (`contexto`, `contexto_850`) cover the Atlantic upwind of the northeast and feed the weather-node variant (D-019).
- **INMET stations:** hourly, 10 m wind speed and direction. Missing values coded 9999/Null; timestamps in UTC. Interpolate **u/v components, never angles**. Used only for checks (D-019, D-033).

Check every source's timezone convention before joining. ONS `din_instante` is timezone-naive: it is Brasília legal time (`America/Sao_Paulo`, daylight saving until 2019) and labels the **start** of its interval, so a value labelled t is only available at t + step (D-030, `src/notebooks/01_time_conventions.ipynb`).

## Code conventions
- **Modularity:** pipeline stages are separate modules with clear inputs and outputs. Parts that vary across experiments sit behind small interfaces (e.g. edge builders); add a variant as a new implementation, not as `if` branches. One responsibility per class or function; inject dependencies instead of constructing them deep inside. Add an abstraction only when a second implementation exists or is planned.
- **Data layers (Medallion):** `src/data/raw/` is immutable. `src/data/bronze/` = each source's raw files concatenated into a uniform typed format, with sanity checks (dtypes, schema) while concatenating, content unchanged (design: D-028); `src/data/silver/` = cleaned, validated, time-aligned, plus feature engineering; `src/data/gold/` = model-ready. Only code writes the layers below raw.
- **No boilerplate:** no copied scripts or duplicated helpers; experiments differ by configuration, not code. No magic numbers.
- **Comments:** explain *why* (physical reasoning, data quirks, leakage concerns), not *what*. Docstrings state **units** and **tensor shapes**. Use type hints.
- **Logging:** use a logger, never print. Log pipeline steps, dataset sizes, and how many rows each step drops and why. Each run records its config, git commit, seed, GPU model, torch/CUDA versions and data download dates. Saving a run's log is optional (`--save-log` on each entry point, via `scripts.utils.log`): files go to `src/logs/<step>/<UTC timestamp>.log`, with steps like `data/bronze`, `data/silver`, `model/DCRNN`, and record DEBUG even when the terminal shows INFO. On Colab, set `WIND_GNN_LOG_ROOT` to a Drive folder.
- **Tests:** cover data transforms, always including a no-leakage test and timezone alignment. Validate data at layer boundaries (schema, ranges, no duplicate (node, time) pairs).

## Tooling
- Python 3.12, managed with `uv` (`uv add <pkg>`, `uv run <cmd>`); dependencies are in `pyproject.toml`.
- Code lives in `src/scripts/` and installs as the package `scripts`: one folder per pipeline stage (e.g. `bronze/`), reusable modules in `utils/`. Tests are in `tests/` (`uv run pytest`).
- Build bronze: `uv run python -m scripts.bronze [--source NAME] [--force] [--save-log]`.
- Build silver: `uv run python -m scripts.silver [--table NAME] [--force] [--save-log]` (D-038). Tables are registered in `scripts.silver.tables`; thresholds live in `scripts.silver.config`. Silver times are UTC labels at the **end** of each interval, so at origin T a value is an input iff `time <= T`. Calendar keys (hour, month, season) come from `scripts.silver.time.local_start`, the local time at which the hour begins. Which way a wind edge points comes from `scripts.edges.geometry` (the source's wind, D-004).
- Model loader (D-041, `src/docs/MODEL_PLAN.md`): `scripts.loader` reads gold through `GoldView` and puts a run on the device with `GoldSource`. Everything fitted (scalers, target scale, climatology, regional fallback) is fitted in `scripts.loader.fit` on the run's fit range only. Input channels are groups in `scripts.loader.features`: add a variant as a new group, not a branch. Capacity enters as capacity history, never as a per-node z-score (D-039). A new channel goes through a feature group, so the ERA5 lag (D-023) applies to weather and the score target `targets/measured` never reaches a batch.
- Modelling-stage branches (`model-*`) open their PRs into `model`, not `main`; `model` reaches `main` after the integration step (M11), when the user says so.
- Build gold: `uv run python -m scripts.gold [--force] [--save-log]` (D-040). All arrays are rebuilt together from silver; channels are registered in `scripts.gold.channels`. Read gold through `scripts.gold.store.GoldStore`, and call `verify()` after copying it to another machine.
- EDA (D-031): one notebook per question in `src/notebooks/`, committed with outputs after a clean run; queries in `scripts.eda`; plotly figures exported to `src/data/figures/<layer>/<notebook>/`. Queries select columns and stream, and never group a large table by (entity, time): the local machine has 3 GB of RAM. Execute under a memory cap so a runaway query kills the kernel, not WSL: `systemd-run --user --scope -p MemoryMax=2200M -p MemorySwapMax=0 uv run jupyter nbconvert --to notebook --execute --inplace <nb>`. Per-source profiles: `uv run python -m scripts.eda.profile`.
- Style: PEP 8 via `ruff`, line length 88 (config in `pyproject.toml`). Run `uv run ruff format` and `uv run ruff check` before finishing a change. Inside functions, separate logical steps (read, check, transform, write) with a blank line.

## Training runs on Colab
The data pipeline runs locally; model training runs in Colab, which cannot read local files.
- **Paths:** never hardcode paths. Resolve every data and output location from one configurable root, so the same code works locally and under `/content`.
- **Data in Colab:** download ONS and ERA5 directly into the runtime (both are on public cloud storage), or keep `src/data/gold/` on Drive and copy it to `/content` at the start of each session. Never train reading from Drive directly, because it is slow.
- **Ephemeral runtime:** write checkpoints and run records to Drive so they survive disconnects. Training must be able to resume from a checkpoint.
- **Hydra:** use the Compose API (`hydra.initialize` / `hydra.compose`), not `@hydra.main`. `@hydra.main` parses `sys.argv` and changes the working directory, which breaks in notebooks.
- **Install:** the package must install in Colab with plain `pip install` from the repo; keep anything that only works locally out of the core dependencies.
