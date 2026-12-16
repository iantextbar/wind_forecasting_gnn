# Tech stack

The libraries and compute this project uses. Design rules are in [DECISIONS.md](DECISIONS.md); `D-NNN` refers to an entry there.

**Status:** `Decided` · `Proposed` (recommended, waiting for the user's confirmation) · `Open` (not decided yet).

## Libraries

| Purpose | Library | Status | Why | Trade-off |
|---|---|---|---|---|
| Deep learning | PyTorch | `Decided` | The training loop, models and GNN layers are written on it (D-016, D-017). | — |
| Tensor reshaping | `einops` (MIT, no dependencies of its own) | `Decided` (2026-12-15, D-041) | Readable switching between temporal, spatial and PyG's flat node axes, with run-time shape checks; it compiles to the same torch operations, so it changes clarity, not speed. **Scope:** reshapes, permutes, repeats and named-axis `einsum` over several axes in model, edge and loader code, with axis names matching the docstrings (`b l n f`); single-axis operations stay plain torch; not inside code adapted from the GNN baselines (only in their adapters), so the fidelity check compares like with like. | A notation to learn. |
| Shape annotations | `jaxtyping` | Considered, not adopted (2026-12-15) | Would make docstring shapes checked at run time. | Licence to check and a type-checking dependency; einops' checks and the tests cover shapes for now. Revisit if shape bugs appear. |
| Graph layers | PyTorch Geometric (MIT), without compiled extensions (`pyg-lib`, `torch-scatter`) | `Decided` (2026-12-15, D-016, D-006) | Edge lists for the proposed model, whose wind-driven graph is sparse (median 13.9% of pairs), carries a vector per edge and differs per sample and hour; `GATv2Conv` and per-edge softmax and scatter. The GNN baselines stay dense PyTorch (MODEL_PLAN §A.1). | Per-edge aggregation on the GPU is not bit-reproducible (D-011). |
| Configs | Hydra, structured (dataclass) configs | `Decided` (2026-12-15, D-041) | Config groups map onto ablations (`edges=…`, `edges/decay=…`); each run gets a folder with its resolved config and log. Compose API only, `_target_` + `instantiate`, YAML in `scripts/conf/`. Usage on Colab: D-013. | Built for command-line scripts: the notebook API has no multirun, and an interrupted multirun doesn't resume. |
| Tabular data | Polars, lazy API scanning Parquet | `Proposed` | Fast on one machine; filtering and column selection happen before loading, which matters with little RAM. | API differs from pandas. Libraries that expect pandas need a conversion through Arrow, which is cheap. |
| Gridded data | h5netcdf (h5py) | `Decided` | Reads the monthly ERA5 NetCDFs downloaded from the CDS; bronze turns them into long Parquet, handled in Polars from there (D-028). | The long table is larger than the NetCDF. |
| Data validation | `pandera`, Polars backend | `Decided` | Validates whole columns at layer boundaries, LazyFrames included (Polars support since v0.19, checked 2026-11-21). In use since 2026-12-07 (0.36): every silver part is checked against a strict model (D-038). | Timezone-aware datetimes are declared through `polars_engine.DateTime` with `dtype_kwargs`. |
| Logging | Standard-library `logging`, set up by `scripts.utils.log` | `Decided` | Third-party libraries log through it too. Saving a run's log is optional, in `src/logs/<step>/` (D-029). Hydra's own log files come only with `@hydra.main`, which D-013 rules out. | — |
| Experiment tracking | Weights & Biases: runs, sweeps, Artifacts for checkpoints and forecasts (aliases `latest`, `best`, `final`) | `Decided` (2026-12-15, D-041) | Works from Colab with no server to run; its storage outlives the runtime. | A cloud account and some lock-in. |
| Environment | `uv` + `pyproject.toml` + lockfile. Torch through uv extras: `cpu` locally, `cu128` on the IME server (`[tool.uv] conflicts` plus indexes). On Colab: `git clone` + `pip install -e .` over the preinstalled torch | `Decided` (2026-12-15, D-041) | The same environment locally, on the IME server and on Colab. | Setup at the start of each session. Colab's preinstalled torch changes over time, so each run logs its torch/CUDA versions (D-011). |
| Code quality | `ruff` (lint and format; PEP 8, line length 88, config in `pyproject.toml`), `pytest` | `Decided` | Standard and fast. In use since 2026-11-24. | — |
| Code quality | pre-commit hooks running `ruff` | `Proposed` | Keeps new code formatted without remembering to run it. | One more tool to install. |

## Compute

### Hardware
- **Colab Pro through the Colab extension in VS Code** (`Decided`): L4/A100 GPUs when available, T4 as fallback. Precision follows the detected GPU (D-009). From 2026-12-09 (proposed, D-015): also the IME server brucutuvii (RTX A6000) for the ladder's final runs; Colab keeps development, baseline tuning and the GNN baselines' final runs.

### Colab limits and how the design answers them
| Limit | Consequence |
|---|---|
| The runtime can't read local files (checked 2026-11-21). | Upload with the "Upload to Colab" command, or fetch data inside the runtime. Training reads the gold layer from Drive (D-014). |
| The disk is wiped when the session ends, and sessions time out. | Runs are skippable and resumable from Drive/W&B (D-013). |
| Few CPU cores, limited RAM. | Lazy scans before loading; no per-sample pivoting on the CPU (D-002, D-008). The data pipeline runs where RAM is largest (D-014). |
| Free Drive storage is 15 GB, and reading from it is slow. | A compact gold layer: fp16, only the variables used (D-014). |

### Scale
- **Data:** ONS tables have up to ~100M rows. ERA5 is gridded, ~17 years, hourly, so only the cells around each node are extracted (D-003).
- **Graph:** tens to a few hundred nodes, with edges that change at every time step. Attention memory grows with N² (D-007).
