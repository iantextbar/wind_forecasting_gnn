# Modelling stage: architecture, components and exit criteria

**Status** (updated on `model` at each merge):

| Component | Branch | Status |
|---|---|---|
| M0 decisions | `model` | `Done` 2026-12-15 |
| M1 foundation | `model-foundation` | `Done` 2026-12-15 (PR #13) |
| M2 loader | `model-loader` | `Done` 2026-12-16 (PRs #16, #17, merged into `main` by mistake and brought into `model` the same day; review fixes in PR #20) |
| M3 edge builders and decays | `model-edges` | `Done` 2026-12-16 (PR #18) |
| M4 training engine | `model-train` | `Done` 2026-12-17 (PR #23) |
| M5 evaluation, M7 fitted baselines | `model-eval` | `Not started` |
| M6 runs: Hydra, W&B, environments | `model-runs` | `Not started` |
| M8 no-graph neural baselines | `model-nograph` | `Done` 2026-12-17 (PR #24) |
| M9 GNN baselines (Graph WaveNet, MTGNN) | `model-gnn-conv` | `Not started` |
| M9 GNN baselines (AGCRN, DCRNN) | `model-gnn-rnn` | `Not started` |
| M9c spectral candidates (StemGNN, FourierGNN) | `model-gnn-spectral` | `Open`: waits on D-025, due Dec 19 |
| M10 proposed v0 | `model-proposed` | `Not started` |
| M11 integration and acceptance | `model` | `Not started` |

**Results:** each merge adds its component's exit-criteria report here.

- **M1 foundation** (2026-12-15, PR #13; `uv run pytest` on `model` after the merge: 558 passed). Every exit criterion of §E is met:
  - *Install:* `uv sync --extra cpu` works. `pip install -e .` leaves a preinstalled torch alone: only the `cpu`/`cu128` extras require torch, and no core dependency does (`uv tree --invert --package torch`; read from the dependency tree, not yet run on Colab, so M6 confirms it there). `torch_geometric` runs `GATv2Conv` forward and backward without compiled extensions. The numpy side imports with torch blocked, and a fitted model's config composes with torch blocked (`tests/model/test_install.py`).
  - *Synthetic gold:* passes `verify()`; the planted upwind→downwind lagged correlation is above the reverse (`test_synthetic.py`).
  - *Ranges and origins, stats, calendar:* each criterion has its own test (`test_view_ranges.py`, `test_stats_calendar.py`).
  - *Edges:* `check_edges` rejects a missing self-loop, `to_dense()` round-trips the hand-made 2 × 2 mask, and the flat order g·N + n matches `flatten_nodes` (`test_edges_base.py`). The module docstring of `edges/base.py` states §A.1 with the measured densities (a test checks it).
  - *Config:* `compose(["model=…"])` validates; unknown keys and a missing model fail clearly (`test_conf.py`).
  - *Code review* fixed three findings (33e7a9a). Later components must follow the rules they set: M6 builds `edges` and `decay` only for a model that takes them (`scripts.conf.takes`, the rule `validate` uses); an M9 baseline with a learned decay calls `dense_weights` in `forward`, not once in `__init__`, since the matrix now carries the decay's gradient; an M3 builder that reads the wind declares `reads_wind = True` in its class body.
- **M2 loader** (2026-12-16, PRs #16 and #17; `uv run pytest` on `model` after the update: 650 passed, none skipped, real gold included). Every exit criterion of §E is met:
  - *Truncation, fitting, target:* garbage after T leaves `x`, `exists`, `wind` and `calendar` at origin T unchanged and `y` reads only T+1..T+H (`test_truncation`). `FitStats` does not change with data outside the fit range (`test_fit.py`). The score target `targets/measured` is never read, and a key that is not an input, or a target other than `targets/training`, is refused before it is read (`test_review_fixes.py`).
  - *Inputs:* `x` is finite, 0 where a value is missing, with `share_present` = 0 there. The target round trip holds within 1e-6, and MW converts back with the capacity at the origin (`test_transforms.py`, `test_source.py`).
  - *D-023, D-026:* with lag k the wind at T is gold's at T − k, and the first k origins read NaN, never gold's last hours (`test_era5_lag_reads_wind_k_hours_back`, `test_lagged_wind_before_gold_is_nan`). Weather and local hour can be enabled as features.
  - *Real gold:* persistence through the loader reproduces gold S4 within 1e-5. Full gold on the device takes 381.9 MB (44,568 h × 152 nodes × 10 channels, budget 512 MB). A dev epoch is 8,748 origins in 274 batches on CPU, 0.38 s (budget 10 s). The dev list composes with its rule (D-012).
  - *Capacity history (D-039):* capacity is scaled as `x / fit mean − 1`, not z-scored: a z-score put a later step at 3 × 10⁵ on real gold. Two EMA channels (4 and 12 weeks) and a history length are causal (a truncation test) and drop no origin. A short-history group borrows its target statistics in capacity factor, and an MW target before its first capacity is masked.
  - *Code reviews:* the post-merge review found six things, fixed in 7d1a79c: non-input keys in `data.inputs` could skip the ERA5 lag, MW statistics for short-history groups, targets before a group's first capacity, empty origins, groups publishing at gold's start, and dips read as new capacity. The input groups now sit behind one interface (`loader/features.py`). Later components follow it: a new input group is a class there, not a branch in `device.py`.
  - *Second review* (of #17), fixed in PR #20 (`uv run pytest`: 873 passed, 1 skipped, real gold included):
    - the capacity history's trailing maximum held a 24 h spike at `CJU_PISBA` for a month. A level now moves only after capacity has stayed above or below it for more than `capacity_history_dip_hours`, and a shorter rise leaves nothing in the averages. On real gold 0.26% of node-hours move by more than 0.01;
    - `mw_node_z` could produce training batches with every target masked, so training origins now depend on the target scale;
    - `targets/measured` could be fitted on through `stats.scaled` or `stats.relative`, now refused;
    - checked, no change: capacity rises in gold's first week look like real commissioning (the member publishes throughout, and the steps are whole multiples of the turbine rating).
  - **For M6:** select training origins with `origins(..., require_target=True, scale=fitted.target_scale())`. Without `scale` it raises.
  - *Process:* PRs of this stage go into `model`, not `main` (#16 and #17 went into `main` by mistake and were fast-forwarded into `model`). A branch opened before this (M3, `model-edges`) merges `model` before its PR.
- **M3 edge builders and decays** (2026-12-16, PR #18; `uv run pytest` on the merged tree: 861 passed, 1 skipped by design, real gold included). Every exit criterion of §E is met:
  - *Edge lists, direction, separation:* every builder × option passes `check_edges`, features exist only for edges that are on, and the hourly mask is decided in chunks. The direction, calm/NaN, origin-slice and `wind_features=false` criteria each have a test (`tests/edges/test_builders.py`).
  - *Decays:* `none`, `distance_kernel`, `learned_distance` and a test-only toy wind decay pass `tests/edges/decay_contract.py`. The one skip is the "reads no wind" check on the toy, which declares a wind feature.
  - *Real gold* (9d41d2c7ea30, `python -m scripts.edges.builders.measure` at 7b22d04, all 27,048 train hours): `hourly_hard` links a median **13.9%** of pairs (p10–p90 10.9–23.2%), mean in-degree 23.7. The 12.7% of the exit criterion reproduced, but it was measured at one hour of the day (04:00 UTC) and the graph's size has a daily cycle. `prevailing` links 11.3% over all 152 groups and 10.9% over the 145 with a SIGEL direction. §A.1 is corrected.
  - *Per region* (notebook 16, D-035): each region's graph is built on its own. `matched_k` gives k = 22 (Nordeste) and 3 (Sul), and the kernel width is 101 km. `edges.per_region=false` (with `edges.k=24` for `distance_topk`) is the cross-region sensitivity run.
  - *Cost at B = 32, N = 152* (index + features): at T' = 1, at most 17 MiB (`full`); at T' = 168, `hourly_hard` 17.2M edges and 722 MiB, `distance_topk` 17.5M edges and 466 MiB, `full` 105M edges and 2.7 GiB.
  - *Code review* found six things. Four fixed before the merge: `cross_km` on calm or missing wind, the one-hour sample behind k and the kernel width, unstable distance ties, a duplicated test helper. **The other two are for M6:**
    - call `check_pairing(builder, decay)` where the run builds them or in config validation (today a wind decay without wind features fails only at the first batch), and build edges as `instantiate(cfg.edges, _partial_=True)(context)` (a plain `instantiate` turns `StaticContext` into a DictConfig);
    - give the dev subset its own `distance_topk` k: it has 20 Northeast nodes, so the committed k = 22 makes step 2 fully connected there.
- **M4 training engine** (2026-12-17, PR #23; `uv run pytest` on `model-train` over `model` b4c0568: 947 passed, 1 skipped by design (M3's toy wind decay declares a wind feature), real gold included; the 74 engine tests run in 13 s). Every exit criterion of §E is met, on synthetic gold with a stand-in linear forecaster (`tests/engine/engine_models.py`):
  - *Overfitting, masked cells:* four origins, 150 epochs reach under 0.1% of the first epoch's loss (`test_overfits_a_tiny_problem`). Masked cells get zero gradient, in hand-made tensors and on a real batch (`test_losses.py`). A batch with no scored cell gives loss 0, not NaN.
  - *Stopping (D-021):* early stopping returns the best epoch's weights, checked against a validation loss computed in the test. Fixed-epoch mode runs exactly N epochs with no select range, and a stopping mode that does not match the ranges is refused.
  - *Resume after a kill:* the weights and the per-epoch history equal those of an uninterrupted run, killed at each of three points (mid-epoch in epoch 1, during that epoch's validation, and mid-epoch in epoch 3), with dropout and a milestone scheduler so that every checkpointed state matters. Checkpoints are written atomically, at each epoch and each `checkpoint_minutes` (a fake clock), and hold the model, optimizer, scheduler, scaler, random-number states and the loop's position. A finished run returns without training. This is on the CPU with deterministic algorithms (D-011); it is not claimed for a GPU.
  - *Precision (D-009, D-015):* `auto` picks bf16 on L4, A100 and A6000, fp16 with a gradient scaler on a T4, and fp32 on the CPU. `require_bf16` refuses a T4 and any setting that contradicts it. The device's capabilities are a value (`DeviceCaps`), so a T4 and an A100 are tested on a machine with neither; `detect` is tested with `torch.cuda` patched. bf16 and fp16 autocast train with finite losses on the CPU.
  - *Seed, non-finite loss, tracker:* the same seed gives the same shuffle order (a new one each epoch, a permutation of the fit origins), and another seed another order. A non-finite loss raises `NonFiniteLossError` naming the epoch and step (`at epoch 2, step 3`). The tracker receives `train_loss`, `val_loss`, `lr`, `samples_per_s`, `epoch_seconds` and the epoch's peak memory per epoch (`peak_memory_mb` on a GPU, `peak_rss_mb` on the CPU), and a summary.
  - *No model-specific code:* the engine imports nothing from a particular model, and never prints (both by `ast` checks).
  - *Decisions the engine carries* (asked and decided with the user on 2026-12-16): masked MSE on the training target for every model (D-017, `trainer.loss`); a constant learning rate by default (`trainer.scheduler: null`), so a refit sees the same rate at every epoch as its tune run; an epoch-stepped scheduler can be set, and `ReduceLROnPlateau` is refused because a refit has no validation loss.
  - *Not covered:* no run on real gold or on a GPU, and no throughput benchmark; the precision criteria are on mocked capabilities, as the spec says. On the CPU `peak_rss_mb` is the process's peak resident memory since it started, not per epoch, which is why it has its own key. M6 confirms the loop on a GPU.
  - *Code review* (high) found nine things. Fixed, each with a test that fails without it (`tests/engine/test_engine_review_fixes.py`):
    - a finite loss with a non-finite gradient wrote NaN into the weights in bf16 and fp32 (the fp16 scaler drops such a step itself), and a checkpoint taken right after made every resume fail. The gradient norm is now checked before the step, and non-finite weights are never checkpointed;
    - `last.pt` now records what the run is (the trainer settings that shape it, the loss and scheduler nodes, a hash of the fit and select origins), and a resume under another one is refused. A changed `lr` was silently overruled by the restored optimizer state, and a changed `batch_size` made the saved step count mean something else. `checkpoint_minutes`, `precision` and `require_bf16` may change;
    - checkpoints are read with `weights_only=True` (NumPy's random state is stored as plain lists), so a file replaced in a shared Drive folder cannot run code;
    - a batch with no scored cell skips the optimizer step instead of applying momentum and weight decay;
    - the CPU's peak-memory metric has its own key; the `TrainerConfig` docstring no longer asks for `_partial_`;
    - a resumed epoch's throughput no longer counts the time spent rebuilding its finished batches (about 6 s for a full epoch of full gold on the CPU, 840 steps of 32; measured).

    **Left open, for the user or M6:** validation runs in the training precision while scores use fp32, so early stopping compares rounded losses. Measured on the dev list with a stand-in linear model on the CPU (10 epochs): bf16 and fp32 validation losses differ by 0.001% at the median and 0.012% at most, against epoch-to-epoch changes of 1.3% or more, and pick the same best epoch. Kept; revisit if a real model's curve flattens to differences near 0.1%. Also, `seed_everything(deterministic=True)` has no effect once CUDA is initialised (a debug flag only, D-011), so M6 calls it before anything uses the GPU or exports `CUBLAS_WORKSPACE_CONFIG` at launch.
  - Rebasing onto `model` after PR #20 needed `scale=fitted.target_scale()` in the two `origins` calls of `tests/engine/conftest.py`.
  - **For M6:** pass `train` a `Tracker` (the W&B one, with the run key as its id, so a resumed run continues the same record) and the `trainer` config; build the origins as `{"fit": …, "select": …}` with `origins(…, require_target=True, scale=fitted.target_scale())`; a fixed-epoch refit passes no `select`. `trainer.loss` and `trainer.scheduler` are `_target_` nodes the engine instantiates, so a model needs no code to change them.
- **M8 no-graph neural baselines** (2026-12-17, PR #24; `uv run pytest` on the tree with M4: 976 passed, 6 skipped. One skip is by design and five are real-gold tests with no gold in the worktree; with `WIND_GNN_DATA_ROOT` set, the M8 and real-gold tests give 38 passed). Every exit criterion of §E is met (`tests/nograph/test_nograph.py`):
  - *Shapes, node independence, overfitting:* `[B, H, N]` from synthetic batches; perturbing one node leaves every other's forecast unchanged, and no gradient crosses nodes in training mode; both models overfit a tiny problem.
  - *Wind and calendar:* neither field is read, gold wind reaches a forecast only with `data.weather_features`, and data after the origin leaves the forecast unchanged.
  - *No graph:* a builder or decay other than `none` is refused, so a run can't be recorded with a graph it never saw.
  - `mlp.yaml` and `lstm.yaml` hold starting values, not tuned.
  - *Code review* (high) found no bug in the models and three minor things, all fixed: the no-leakage test now first checks that the data after the origin really differs, so it cannot pass vacuously; the batch and garbage-transform helpers that M8 and the loader tests each copied are shared in `tests/model/helpers.py` (`model.helpers`); and in this file the M2 and M4 reports moved under Results. bf16 autocast of `nn.LSTM` was checked on the CPU only; M6 confirms it on a GPU.
  - **For M6:** MLP and LSTM read only `batch.x`, never `batch.calendar` (hour of day only with `data.local_hour_feature=true`), and refuse any builder or decay but `none`, so a sweep pairs them with `edges=none edges/decay=none`.

## Context
Gold is finished and merged into `main` (PR #12, [GOLD_PLAN.md](GOLD_PLAN.md), D-040). What remains of ROADMAP phase 5 is the loader, edge builders, training loop, masked evaluation, dev mode, run logging and skipping, and an end-to-end smoke test. Phases 6 (baselines) and 7 (proposed model) then need the model code.

These components are built in **parallel sessions**, one per branch (§F), starting from this file. Like GOLD_PLAN.md for gold, they need one spec that fixes the interfaces between them, a global definition of success (§D) and exit criteria per component (§E). Approved by the user on 2026-12-15; the decisions are D-041 in [DECISIONS.md](DECISIONS.md).

**Global success** (the user's definition): all training code exists (models, data transforms, loaders, training loop, evaluation), and it
- reads gold and runs smoothly;
- trains on both the IME server and Colab;
- uses W&B for model versioning and logs correctly;
- is called through Hydra;
- is robust to the ablations, especially in the proposed model and its learned edge decays: every ablation is a config change, never a code change, and a new decay (phase 7's included) plugs in and passes the same checks as the existing ones (S12).

**In scope:** every baseline (D-024, D-025: five fitted, MLP, LSTM, Graph WaveNet, MTGNN, AGCRN, DCRNN); a working **v0 of the proposed model**; edge builders and decays for ladder steps 1–5 and the wind features of step 6 (D-037).

**Out of scope (phase 7):** the wind-conditioned decay (it plugs in as a class and a YAML), per-hour propagation, weather nodes (D-019), back-trajectories (D-036). StemGNN and FourierGNN are gated on D-025 (M9c).

## A. Decisions the plan rests on
| Topic | Rule | Where |
|---|---|---|
| Data | Read gold only through `GoldStore`; `verify()` at run start; record `content_hash` | D-040, D-015 |
| Fitting | **Everything fitted is fitted in one place, loader fitting, on the run's fit range only:** scalers, target scale, month × hour means, the regional fallback for short history, the ERA5 stand-in for the 7 groups without a SIGEL direction | D-002, D-020 |
| Windows | Gold on the device, windows sliced by origin index. Training origins need at least one finite training target in 1..H; evaluation keeps every origin; a sample's targets stay inside its origin's range | D-008, D-020 |
| Inputs | The same channels for every model in a comparison, capacity history included (capacity relative to its fit mean, moving averages of capacity, how long the node has had a history). Weather reaches the model only through edges, except in the D-026 control. ERA5 lag is a loader option | D-018, D-023, D-026, D-039 |
| Targets | Loss on `targets/training`. Main score on `targets/measured`, which never enters a batch. Target scale is a loader setting (CF z-scored per node by default; MW as an option) | D-022, D-039 |
| Edges | PyG edge lists for the proposed model (§A.1); edge builder and decay are separate config groups (§A.2); self-loops always; "upwind" only from `scripts.edges.geometry`; `[dst, src]` for dense matrices | D-004–D-006, D-035 |
| Loop | One in-house loop. Early stopping on the validation training-target loss. Final runs refit on train + validation for a fixed number of epochs | D-017, D-022, D-021 |
| Precision | bf16 / fp16 with a scaler / fp32, picked from the device; final runs refuse a GPU without bf16 | D-009, D-015 |
| Reproducibility | Statistical, with a deterministic debug flag | D-011 |
| Test set | Scored only with `run=final` and `run.allow_test=true` | D-027 |
| Config | Hydra **Compose API** (never `@hydra.main`), YAML groups inside the package (`scripts/conf/`), dataclass schemas for validation. Objects built by `_target_` + `instantiate`, with no central registry, so parallel branches add files and never edit a shared one. `-m` grids expanded with Hydra's override parser | CLAUDE.md, D-013 |
| Tracking | W&B, one project for both machines; W&B run id = run key; checkpoints and forecasts as artifacts with aliases `latest`, `best`, `final` | D-013, D-015, D-027 |
| Install | Core dependencies: `hydra-core`, `omegaconf`, `wandb`, `einops` (MIT, no dependencies of its own), `torch_geometric` (pure Python, no `pyg-lib`/`torch-scatter`). Torch through uv extras: `cpu` locally, `cu128` on the IME server (`[tool.uv] conflicts` plus indexes). Colab keeps its preinstalled torch (`pip install -e .`) | CLAUDE.md |
| Data fingerprints | Model code never edits `scripts/{bronze,silver,gold,utils}/`: gold's code hash covers `gold/`, `silver/` and `utils/` (`gold/build.py:49`) | D-040 |

### A.1 Why PyG for the proposed model, but not for the baselines
**The principle.**
- A graph layer costs (work per edge) × (edges it computes).
- A **dense** layer computes all N² pairs, then blocks those that are off.
- An **edge list** computes only the edges that are on. It pays for an index (16 bytes per edge) and for summing messages edge by edge.
- Both give the **same model**: a blocked pair gets −∞ before the softmax, exactly as a missing edge would. The choice is only about cost.

The edge list wins when three conditions hold together:
1. the graph is sparse;
2. each edge needs expensive work (a vector, not one number);
3. the graph differs per sample and per hour, so nothing can be shared across a batch.

**The proposed model meets all three:**
1. **Sparse because of the wind.** Measured on gold over all 27,048 train hours, as shares of all ordered pairs of the 152 nodes (M3, 2026-12-16):
   - the hourly ERA5 hard mask links a median **13.9%** of node pairs (10th–90th percentile 10.9–23.2%), about **24 incoming edges per node** on average;
   - the fixed-direction graph links 11.3% (10.9% among the 145 groups with a SIGEL direction).

   Runs build each region's graph on its own (D-035), which drops the pairs between regions from these counts.
2. **A vector per edge.** GATv2-style attention builds one from both nodes and the edge's features.
3. **Different per sample and hour.** The edges follow each origin's, or each input hour's, wind.

The learned decay keeps this sparsity: it weighs the edges that exist; it does not add any (§A.2).

Estimated activation memory per attention layer (B = 32, N = 152, 4 heads × 64 channels, bf16, computed at a 12.7% density):

| Graph | Dense | Edge list |
|---|---|---|
| at the origin (T' = 1) | ~0.4 GB | ~0.05 GB |
| per input hour (T' = 168) | **~64 GB, infeasible** | **~8 GB, feasible on the A6000** |

**The baselines meet none of the three:**
1. **No zeros to skip.** Graph WaveNet's and AGCRN's learned adjacency (`softmax(ReLU(E₁E₂ᵀ))`) is positive on every pair. DCRNN's distance kernel keeps most pairs. MTGNN's top-k is still one small matrix.
2. **One number per pair.** Each edge carries a scalar weight.
3. **One graph for every sample and hour.** Propagation is one product A·X with a `[152, 152]` matrix shared by the batch. Dense matrix products run it on the GPU's fastest units; an edge list would only add index and scatter overhead.

Rewriting the baselines onto edge lists would also move them away from their official code (D-017).

**Limits:**
- Only the decay's **fully connected ablation** has nothing to skip. It is affordable at the origin (624k edges per batch, each region on its own). Per hour (105M edges) it needs dot-product attention or a cut-off on the decay; that is phase 7's choice.
- The table is an estimate from tensor sizes. M10 measures it, and the measured numbers replace it.

### A.2 Edge builder and decay: two separate choices
"Which edges exist" and "how much each edge counts" vary independently, so they are two config groups. Any decay combines with any edge builder, with no code per combination.

| Group | Options (built now) | Returns |
|---|---|---|
| `edges`: which edges exist | `none` (self-loops only), `full`, `distance_topk` (k matched to the wind graph), `prevailing`, `hourly_hard` | an edge list, with features only on edges that are on |
| `edges/decay`: how much each edge counts | `none` (w = 1), `distance_kernel` (fixed Gaussian), `learned_distance` (ℓ, p learned). Phase 7 adds `wind_conditioned` | a weight w ∈ [0, 1] per edge, from that edge's features; w = 1 on self-loops, so a node's own history is never decayed away |

- **The model applies w as a gate outside the softmax** (D-035): h_i' = Σ_j α_ij · w_ij · W h_j. The softmax cannot renormalise it away.
- **Edge features are configured, never automatic:**
  - Distance and bearing are always attached.
  - Hourly wind features (alignment, along-wind and crosswind distance, source speed) only with `edges.wind_features=true`. They are **off for ladder steps 1–4**, so those steps use no hourly weather, whether through the edge set, the decay or attention.
  - A decay that needs wind features refuses an edge set without them; config validation catches it.

**The ladder (D-037) as edge builder × decay.** Which pairing is reported per step is settled in phase 7; the code allows every pairing.

| Step | Edge builder | Decay | Wind features |
|---|---|---|---|
| 1 no graph | `none` | `none` | off |
| 2 distance | `distance_topk` | `distance_kernel` | off |
| 3 learned distance | `distance_topk` or `full` | `learned_distance` | off |
| 4 fixed direction | `prevailing` | `none` or `learned_distance` | off |
| 5 hourly hard | `hourly_hard` | `none` | on |
| 6 hourly soft (main) | **`hourly_hard`** | `wind_conditioned` | on |
| 6 ablation | `full` | `wind_conditioned` | on |

### A.3 Borrowed and rejected
**Patterns borrowed, no code taken** (MIT unless noted):
- tsl: origin/window/horizon indexing, scalers fitted on the fit range.
- LargeST: the shape of its training engine. Its `masked_mae` treats a label of 0 as missing, but calm zeros are real output here, so masks are explicit.
- lightning-hydra-template (no licence file, so ideas only): config groups.
- BasicTS (Apache-2.0): runner shape.

**Rejected:**
- Lightning, tsl or BasicTS as the framework: D-017 wants an in-house loop, and none of them handles per-sample, per-hour edges.
- PyG Temporal for the baselines: reimplementations rather than official code; last release March 2025.
- Dense masks for the proposed model (the previous D-006).
- `@hydra.main`.
- Central registries.
- Edges stored on disk.

## B. Architecture
New packages under `src/scripts/`, one responsibility each:

| Package | Responsibility | Needs |
|---|---|---|
| `loader/` | `GoldView` (node subset), ranges and origins, fitted statistics, feature and target transforms, device tensors, `BatchSource`, calendar keys, synthetic gold | numpy (view, ranges, stats); torch (device, source) |
| `edges/` (has `geometry.py`) | `Edges` types, edge builders, decays, `to_dense` for fixed-graph consumers | torch + PyG |
| `models/` | `fitted/` (persistence ×3, climatology, AR), `nograph/` (MLP, LSTM), `gnn/` (GWN, MTGNN, AGCRN, DCRNN), `proposed/` | fitted: numpy; gnn: torch; proposed: torch + PyG |
| `engine/` | training loop, losses, precision, checkpoints, seeds, `Tracker` protocol + `LogTracker` | torch |
| `evaluation/` | forecast files, masked metrics, breakdowns, skill, Diebold–Mariano; `python -m scripts.evaluation <run>` | numpy + polars, **no torch** |
| `train/` | Compose, run orchestration, run key and skip, run record, W&B tracker; `python -m scripts.train [-m] overrides [--save-log]` | torch |
| `conf/` | Hydra YAML: `config.yaml`; groups `data`, `model`, `edges`, `edges/decay`, `trainer`, `run` (dev/tune/final), `tracking` (log/wandb), `eval`, `experiment` | – |

**Run flow:**
1. Compose the config.
2. Open `GoldStore`, `verify()`, apply `GoldView`.
3. Resolve the ranges and compute `fit_stats`.
4. Instantiate the edge builder, the decay and the model.
5. Train (neural models) or fit (fitted models).
6. Predict on the evaluation origins and write `forecasts/<range>.npz` (CF).
7. `score` writes the metric tables.
8. The tracker logs the run, which is marked done.

**Run folder:**
```
<run_root>/<experiment>/<run_key>/
  config.yaml, record.json, checkpoints/{last,best}.pt
  forecasts/<range>.npz, metrics/<range>.parquet, DONE
```
- `run_root` comes from `WIND_GNN_RUN_ROOT`, resolved in `train/`.
- It is Drive on Colab, the home folder on the IME server, and by default `src/runs/` (gitignored).

## C. Interfaces (coded in M1; a change is asked first and made on `model`)
```python
# loader (numpy)
class GoldView                 # GoldStore + node subset: arrays [T, N_sel], static [N_sel, N_sel]; time indices stay gold's
@dataclass(frozen=True)
class RunRanges: fit: slice; select: slice | None; evaluate: slice   # tune: train/val/val; final: train+val/None/test
def origins(view, part, lookback, horizon, *, require_target: bool,
            scale: TargetScale | None = None) -> np.ndarray   # [O] gold time indices; scale required with require_target
def fit_stats(view, fit: slice, cfg) -> FitStats    # every fitted value; reads nothing outside `fit`

# loader (torch)
@dataclass(frozen=True)
class Batch:
    origin: Tensor    # [B] long, gold time index
    x: Tensor         # [B, L, N, F] scaled inputs, NaN → 0 (D-040)
    exists: Tensor    # [B, L, N] bool
    wind: Tensor      # [B, L, N, 2] ERA5 u, v (m/s) at times ≤ origin (minus the lag); may hold NaN
    calendar: Tensor  # [B, L, C] local hour and month encodings (silver.time.local_start)
    y: Tensor         # [B, H, N] training target in the model's scale, 0 where missing
    y_mask: Tensor    # [B, H, N] bool
@dataclass(frozen=True)
class Dims: nodes: int; features: int; lookback: int; horizon: int; calendar: int
@dataclass(frozen=True)
class StaticContext:   # on the device; [N] and [N, N] as [dst, src]
    node_ids; region; distance_km; sin_bearing; cos_bearing; prevailing_from_deg; fit_hours
class BatchSource(Protocol):
    def batches(self, origins, batch_size, *, shuffle, generator) -> Iterator[Batch]
    def to_cf(self, pred: Tensor, origin: Tensor) -> Tensor      # [B, H, N] in CF

# edges (PyG convention: the B·T' graphs of a batch form one graph; graph g = b·T' + t,
# node n of graph g has flat index g·N + n)
@dataclass(frozen=True)
class Edges:
    index: Tensor            # [2, E] long; row 0 source, row 1 destination (PyG `edge_index`)
    features: Tensor         # [E, F] for edges that are on only (PyG `edge_attr`)
    feature_names: tuple[str, ...]
    graphs: int              # B·T'
    nodes: int               # N
    def to_dense(self) -> Tensor        # [B, T', N_dst, N_src] bool, for tests and inspection
Graph = Mapping[str, Edges]                         # "farm→farm"
class EdgeBuilder(nn.Module):  def forward(self, batch: Batch) -> Graph      # built as (context, **params)
class EdgeDecay(nn.Module):    def forward(self, edges: Edges) -> Tensor     # [E] in [0, 1]; 1 on self-loops
def check_edges(edges: Edges) -> None   # a self-loop on every node of every graph; indices in range; finite features
def dense_weights(builder, decay, context) -> Tensor   # [N, N] for fixed-graph consumers (the GNN baselines)

# models
class NeuralForecaster(nn.Module):   # built as (dims, context, edges: EdgeBuilder | None, decay: EdgeDecay | None, **hparams)
    def forward(self, batch: Batch) -> Tensor        # [B, H, N] in the target scale
class FittedForecaster(Protocol):    # numpy only
    def fit(self, view, fit: slice) -> None
    def predict(self, view, origins, horizon) -> np.ndarray   # [O, H, N] CF, finite wherever scored

# engine
class Tracker(Protocol): start(key, config, record); log(metrics, step); summary(values);
                         table(name, frame); artifact(path, name, kind, aliases, metadata); finish(ok)
def train(model, source, origins, cfg, tracker, run_dir) -> TrainResult
def predict(model, source, origins, batch_size) -> np.ndarray      # [O, H, N] CF

# evaluation (numpy + polars)
@dataclass(frozen=True)
class Forecasts: values; origins; horizons; node_ids; content_hash; run_key; range_name
def score(forecasts, view, cfg, reference: Forecasts | None = None) -> pl.DataFrame   # long metric table
```

## D. Definition of success: the stage is done when all of these hold
| # | Criterion | Check |
|---|---|---|
| S1 | **Complete:** M1–M10 meet their exit criteria (M9c too, if decided). Every in-scope model exists: 5 fitted baselines, MLP, LSTM, 4 GNN baselines (plus any decided candidate), and proposed v0 with every edge builder × decay of §A.2. The D-026 and D-023 variants are config changes | component reports |
| S2 | **Uses gold:** reads only through `GoldStore`/`GoldView`, verifies at start, records `content_hash`; evaluation refuses forecasts with another hash | tests |
| S3 | **No leakage:** <br>• truncation tests through the loader, edges, decays and every model kind (output at origin T unchanged when data after T changes); <br>• fitted values unchanged by data outside the fit range; <br>• samples crossing a split boundary dropped; <br>• `targets/measured` never in a batch; <br>• steps 1–4 unchanged when hourly wind changes; <br>• test set gated | tests |
| S4 | **Runs smoothly:** `python -m scripts.train -m experiment=smoke` trains and scores every model and every edge builder × decay on the real dev subset, on CPU, under the 2.2 GB cap: finite losses and metrics, no errors | command output |
| S5 | **Both machines:** the same commit trains on Colab (L4/A100, thin notebook) and on the IME server (A6000, uv `cu128`), with precision picked per D-009; final mode refuses a GPU without bf16 | W&B runs tagged by host |
| S6 | **Resumable and skippable:** a run killed mid-training resumes from `last.pt` into the same W&B run; a completed run key is skipped; the same seed with the deterministic flag on CPU gives identical weights | tests + Colab demo |
| S7 | **Tracked and versioned:** each W&B run holds <br>• the resolved config; <br>• a run record (git commit, gold hash, seed, host, GPU, torch/CUDA, precision, data download dates); <br>• per-epoch metrics and metric tables; <br>• `model-<key>` and `forecasts-<key>` artifacts with aliases. <br>Offline mode followed by `wandb sync` works | W&B check |
| S8 | **Hydra:** CLI and in-notebook `compose()` give the same resolved config; model, edge builder, decay, data and trainer swap by override only; adding one = a module + a YAML; a W&B sweep runs through `${args_no_hyphens}` | tests |
| S9 | **Correct scores:** masked metrics match hand computations; persistence through the full pipeline reproduces gold S4 (train RMSE, h = 1–12, within 1e-5); D-022's breakdowns and the 4–8 h skill are present | tests + output |
| S10 | **Measured** on the IME server, full data: <br>• proposed v0 (`hourly_hard` + `learned_distance`, plus the `full` ablation at T' = 1); <br>• the slowest GNN baseline; <br>• the M10 benchmark on GPU. <br>Seconds per epoch, epochs and peak memory feed D-015's rule; the measured memory replaces §A.1's estimate | W&B |
| S11 | **Logged:** `logging` only; `--save-log` writes `src/logs/model/<model>/`; no `print` | grep + test |
| S12 | **Robust to the ablations** (D-037, D-026, D-023): <br>• **One preset per ablation.** Every ladder step, its fully connected ablation, `reverse`, the D-026 control and the D-023 lag runs is a preset in `conf/experiment/ablation/`, and runs with no code edit. <br>• **One change per step.** A test composes each preset and diffs its resolved config against the previous step: only the intended keys (edge builder, decay, `wind_features`, loader weather options) may differ. Seeds and every other setting are shared, so the steps form paired comparisons (D-021). <br>• **Robust in every combination.** Each builder × decay × T' (1, L) trains on synthetic data with finite losses and gradients, in fp32 and bf16 autocast, including calm or NaN wind and nodes with no neighbour but themselves. <br>• **One check suite for decays.** A reusable decay contract (`tests/edges/decay_contract.py`) is run on every decay: <br>&nbsp;&nbsp;– range [0, 1], and w = 1 on self-loops; <br>&nbsp;&nbsp;– gradients reach every parameter; parameters stay valid under extreme values; <br>&nbsp;&nbsp;– the sparse graph's weights equal the full graph's restricted to the same edges; <br>&nbsp;&nbsp;– no wind read unless declared; <br>&nbsp;&nbsp;– truncation-safe. <br>A toy wind-dependent decay, defined only in the tests, passes the suite and trains through the proposed model with no edit outside its own file. That proves phase 7's `wind_conditioned` plugs in the same way. <br>• **Learned decays are visible.** Their parameters (ℓ, p, …) are logged to W&B each epoch and saved with the checkpoint, so a learned decay can be reported and compared across seeds | tests + smoke sweep |
| S13 | **Documented:** D-041 final; ROADMAP phase 5 done; CLAUDE.md has the train, evaluate and setup commands; `src/docs/RUNNING.md` covers local, Colab and IME; §A.1's reasoning is in the code (M1, M9, M10) | review |

## E. Components and exit criteria
**Every component also needs:**
- `ruff format`/`check` and `pytest` pass; tests run on synthetic gold, on CPU.
- Docstrings with units and shapes; type hints; a logger, never `print`.
- Hyperparameters in its YAML (no magic numbers); dependencies injected.
- Changes over several axes use einops (`rearrange`, `reduce`, `repeat`, `einops.einsum`) with axis names that match the docstrings (`b l n f`, `b t n d`, …); single-axis operations stay plain torch; code adapted from the GNN baselines keeps its original form.
- A variant is a new class plus a YAML, never an `if` on a name.
- Only its allowed files are edited.
- `/code-review` in a fresh session, with its findings fixed.

**M0 · Decisions** (done 2026-12-15, on `model`): this file; D-041 and the dated amendments to D-006, D-011, D-012, D-013, D-016, D-025, D-035 and D-037 in DECISIONS.md; TECHSTACK.md and ROADMAP.md updated.

**M1 · Foundation** (branch `model-foundation`; sequential, and every other branch starts after it merges)

Files: `pyproject.toml`, `.gitignore`, the contract modules of every new package, `loader/{view,ranges,stats,calendar,synthetic}.py`, `edges/base.py` with the `none` builder and the `none` decay, `engine/tracker.py`, the `conf/` skeleton with schemas, `tests/model/conftest.py`.

The synthetic gold is written through `GoldWriter`: about 8 nodes in two regions over about 2,000 hours, with three splits. It contains:
- a planted upwind lead: a downwind node follows an upwind one with a lag;
- NaN gaps, a late-starting node, curtailment shares and capacity steps;
- ERA5 u/v consistent with the lead.

Exit:
- **Install:**
  - `uv sync --extra cpu` works;
  - `pip install -e .` over a preinstalled torch leaves torch untouched;
  - `torch_geometric` works without compiled extensions;
  - `GoldView`, ranges, stats, `evaluation` and `models.fitted` import without torch.
- **Synthetic gold:** passes `verify()`, and its lead shows: the upwind→downwind lagged correlation is above the reverse.
- **Ranges and origins:**
  - the boundary rule holds;
  - training origins have a finite training target that the target scale is defined for;
  - evaluation keeps every origin;
  - refit merges train and validation;
  - the test range is refused without `final` plus `allow_test`.
- **Stats** read only the fit range, and the regional fallback applies below the minimum hours.
- **Calendar:** the label 04:00 UTC is local hour 0.
- **Edges:**
  - `check_edges` rejects a missing self-loop;
  - `to_dense()` round-trips a hand-made 2-sample × 2-hour mask;
  - flat indices follow g·N + n, and `rearrange(h, "b t n d -> (b t n) d")` flattens node features in the same order as `Edges.index` (a test, so the model's flattening and the edge lists cannot drift apart).
- **§A.1 in the code:** `edges/base.py`'s module docstring states why the proposed model uses edge lists and the baselines dense matrices, with the measured densities and their source.
- **Config:** `compose(["model=…"])` validates; unknown keys fail; a missing model fails clearly.

**M2 · Loader** (`model-loader`): `loader/{fit,transforms,device,source}.py`, `conf/data/`, `tests/loader/`

Exit:
- **Truncation:** garbage after T leaves `x`, `exists`, `wind` and `calendar` at origin T unchanged, and `y` reads only T+1..T+H.
- `FitStats` is unchanged by data outside the fit range.
- The main-score target is never in a batch.
- `x` is finite, 0 where a value is missing, with `share_present` = 0 there.
- **Target transform:** the round trip holds within 1e-6. MW converts back to CF with the capacity at the origin (causal).
- **D-023:** with lag k, the wind at T equals gold's at T − k.
- **D-026:** weather and local hour can be enabled as features.
- Persistence through the loader reproduces gold S4 on real train within 1e-5.
- **Capacity history (D-039, `model-capacity`):**
  - capacity is scaled as `x / fit mean − 1`, never as a z-score: on real gold, a z-score put a later capacity step at 3 × 10⁵, because 129 of 152 groups have a constant capacity over a dev fit range;
  - the EMA channels and the history length read hours ≤ t only (a truncation test), are finite, and drop no origin: a late node reads 0 until it publishes;
  - a step shows as a jump in `capacity / EMA − 1`, fading at the half-life (`tests/loader/test_capacity_history.py`);
  - an excursion of at most `capacity_history_dip_hours` is not a change of level: a dip reads as no change, and a rise leaves nothing once it ends (`tests/loader/test_review_fixes.py`).
- **Dev list (D-012):** about 20 RN → CE groups with train history, pairs 100–300 km apart. It is committed in `conf/data/nodes/dev.yaml` with its selection rule and output.
- A dev epoch's batches take under 10 s on CPU, and full gold on the device takes ≤ 0.5 GB.

**Open after M2 (2026-12-16; the same list is in D-039):**
- The half-lives (4 and 12 weeks) are read off the ramp-up table of `10_node_behaviour`, not fitted. Tune later; they are config values.
- The raw `inputs/capacity_mw` channel stays beside the history channels. A stricter ablation could drop it.
- An ERA5 lag is applied by shifting gold's array with a NaN front (`transforms.lagged`), so the first k origins read NaN wind and no index wraps to the test period. `ranges.origins` takes no lag for that reason. Re-check if M4 builds windows another way.
- How many groups have a short history for the capacity averages is not measured. The history-length channel is how a model discounts them.

**M3 · Edge builders and decays** (`model-edges`): `edges/builders/`, `edges/decay/`, `conf/edges/`, `conf/edges/decay/`, `tests/edges/`
- **Builders:**
  - `full`;
  - `distance_topk` (k matched to the wind graph by a `matched_k` helper);
  - `prevailing`;
  - `hourly_hard` (T' = 1 or L).

  Each takes `reverse` and `wind_features`.
- **Decays:**
  - `distance_kernel` (fixed);
  - `learned_distance` (ℓ, p);
  - `dense_weights` for the baselines.

Exit:
- **Edge lists:**
  - every output passes `check_edges`;
  - features are computed only for edges that are on; a full `[B, T', N, N, F]` is never materialised;
  - deciding which edges are on uses one alignment number per pair (about 0.5 GB per batch at T' = 168), chunked in time if needed.
- **Direction:**
  - due east: under an easterly wind the edge points east → west, and flips with `reverse`;
  - a calm or NaN wind leaves only the self-loop;
  - at T' = 1, only the origin slice is read.
- **Separation (§A.2):**
  - a test runs every builder × decay pair;
  - a decay on the sparse graph equals the full graph's decay restricted to the same edges;
  - a decay needing wind features refuses a builder without them;
  - with `wind_features=false`, changing the hourly wind changes nothing for `none`, `full`, `distance_topk` and `prevailing`.
- **Decays:**
  - gradients reach ℓ and p, both positive by construction;
  - w(d = 0) = 1, and w = 1 on self-loops.
- **Decay contract (S12):**
  - M3 writes the reusable suite `tests/edges/decay_contract.py`; `none`, `distance_kernel` and `learned_distance` all pass it.
  - A toy wind-dependent decay defined in the tests passes it too. Adding it touches no file but its own.
  - Every learned decay exposes its parameters by name (e.g. `ell_km`, `p`), for logging.
- `matched_k` gives a mean in-degree within 1 of the target.
- Geometry comes only from `scripts.edges.geometry`.
- **Real gold:** `hourly_hard` reproduces a median 12.7% density, and `prevailing` 10.9%. If either differs, §A.1 is corrected at merge.
- Edge counts and memory at B = 32, T' = 1 and 168, N = 152 are logged per builder.

**M4 · Training engine** (`model-train`): `engine/{loop,losses,precision,checkpoint,seed}.py`, `conf/trainer/`, `tests/engine/`

Exit:
- Overfits a tiny synthetic problem, and masked cells get zero gradient.
- Early stopping restores the best weights; fixed-epoch mode runs exactly N epochs with no select range (D-021).
- **Resume after a kill** is identical to an uninterrupted run (deterministic, CPU). Checkpoints:
  - are written atomically, every epoch and every `checkpoint_minutes`;
  - hold the model, optimizer, scheduler, gradient scaler and random-number states.
- Precision follows mocked device capabilities, and `require_bf16` refuses a T4.
- The same seed gives the same shuffling order.
- A non-finite loss raises, naming the epoch and step.
- The tracker receives loss, learning rate, throughput and peak memory.
- No model-specific code.

**M5 · Evaluation and M7 · Fitted baselines** (`model-eval`)

Evaluation (`evaluation/`, `conf/eval/`, `tests/evaluation/`):
- Hand-computed metrics match; masked cells never count; `n` is reported.
- Main and second scores per horizon, plus the 4–8 h band.
- Breakdowns by local hour, season, region and short-history groups.
- **Skill:** computed on the intersection of masks; mismatched origins, nodes or hash are refused.
- A non-finite forecast on a scored cell raises.
- **Diebold–Mariano:** HAC variance with lag H − 1 and a normal approximation (no scipy), checked on a constructed case.
- No torch.
- `python -m scripts.evaluation <run>` recomputes the tables from saved forecasts.

Fitted baselines (`models/fitted/`, `conf/model/{persistence,diurnal_persistence,persistence_daily_cycle,climatology,ar}.yaml`):
- Each matches a direct numpy formula and passes the truncation test.
- Fitted on the fit range only, with the regional fallback.
- Finite wherever scored: a missing origin value falls back to climatology.
- AR(p) uses direct per-horizon least squares.
- **S9:** persistence on real train reproduces gold S4 through `score`.

**M6 · Runs: Hydra, W&B, environments** (`model-runs`): `train/`, `conf/{config,run,tracking,experiment}`, `src/colab/train.ipynb`, `src/docs/RUNNING.md`, `tests/train/`

Exit:
- `python -m scripts.train model=… data=synthetic run=dev` runs end to end (with stand-ins if wave 1 isn't merged), and a rerun is skipped.
- `-m` expands a grid and runs it sequentially, skipping finished runs.
- CLI and in-process `compose()` resolve the same config.
- **Run key:** the same semantic config, gold hash and seed give the same key; tracking and path keys don't change it.
- **W&B**, on a test project, online, then offline with a sync:
  - config, record, epochs and tables;
  - artifacts with `latest`/`best`, plus `final` on a refit;
  - a resumed run keeps its id;
  - a 2-trial sweep runs.
- `--save-log` writes to `model/<model>`.
- **Ablation presets (S12):**
  - `conf/experiment/ablation/` holds one preset per ladder step (and its fully connected ablation), `reverse`, the D-026 control and the D-023 lag;
  - the one-change-per-step diff test passes;
  - every preset composes, and runs through `-m` with a shared seed list.
- Secrets come only from the environment, `.env` or Colab secrets.
- **`RUNNING.md`** has the exact local, Colab and IME commands. On the IME server: uv installed in user space, gold on `/var/fasttmp`, runs in the home folder, inside `tmux`.

**M8 · No-graph neural baselines** (`model-nograph`): `models/nograph/{mlp,lstm}.py`

Exit:
- Shapes as specified.
- **Node independence:** perturbing node j leaves node i unchanged.
- Overfits a tiny problem.
- Reads no wind unless the D-026 features are on.

**M9 · GNN baselines** (`model-gnn-conv`: Graph WaveNet and MTGNN; `model-gnn-rnn`: AGCRN and DCRNN): `models/gnn/<name>.py`

Exit, for each model:
- **Credit header:** repo, commit and MIT text (D-017).
- **Deviations listed:** explicit masks instead of `null_val=0` (calm zeros are real output), the `[B, L, N, F]` adapter, horizon H.
- **Fidelity:** with the official repo cloned in the scratchpad, its weights loaded into the adapted module give the same output within 1e-5 (output reported), or each difference is documented.
- **Adjacency** from config: `dense_weights` of a builder and decay, or the published learned one. Groups that don't exist yet get zeros.
- **Dense PyTorch as published, no PyG.** The `models/gnn/__init__.py` docstring states why, as the converse of §A.1:
  - one graph shared by every sample and hour;
  - one scalar per pair;
  - learned adjacencies positive everywhere;
  - keeping the official structure is what makes the fidelity check possible.
- It trains on synthetic data, and on the planted lead the true graph beats the MLP (fixed seed).

**M9c · Spectral candidates: StemGNN, FourierGNN** (`model-gnn-spectral`; **starts only after the D-025 decision**, for the models chosen): `models/gnn/{stemgnn,fouriergnn}.py`, built as `(dims, context, edges=None)`.

Facts checked on 2026-12-15 (GitHub API and source):
- Both are univariate as published (`[B, L, N]`) and learn their dependencies without a given graph.
- StemGNN's repo has **no licence file**, and its code uses `torch.rfft`/`irfft`, which current PyTorch no longer has.
- FourierGNN is MIT, and hardcodes `cuda:0`.

Exit, beyond M9's:
- **Inputs:** the shared F channels enter through a learned linear embedding where the original embeds a scalar (D-018), listed as a deviation. A CF-only mode keeps the published form available.
- **StemGNN:** reimplemented from the paper (Cao et al., NeurIPS 2020) with `torch.fft`, with no code copied. Each block matches the paper's equations on a small hand-checked case.
- **FourierGNN:** adapted with a credit header and the hardcoded device removed. Fidelity as M9.
- Memory and time are logged at 152 × 168 tokens (FourierGNN's graph over all node-hours).

**M10 · Proposed v0** (`model-proposed`): `models/proposed/{encoder,attention,model,benchmark}.py`
- A per-node temporal encoder.
- GATv2-style attention on the PyG edge list: PyG's `GATv2Conv(edge_dim=F)`, or our own layer on PyG's per-edge softmax and scatter, with the decay gate outside the softmax.
- Self-loops kept; edges from groups that don't exist yet are filtered out at the source.
- It uses the graph at the origin, or the last slice when T' = L. Per-hour propagation is phase 7, and the edge-list format is what keeps it feasible.
- A per-node multi-horizon head with a residual connection.

Exit:
- **§A.1 in the code:** module docstrings state why this model uses PyG and the baselines don't:
  - the three conditions;
  - the measured densities and their source;
  - the cost table;
  - the decay on the sparse graph, and the limit of its fully connected ablation.

  A comment at the attention layer points there.
- **Measured, not estimated:** `benchmark.py` reports per-layer memory and time for the dense and edge-list forms at T' = 1. It runs on CPU here and on GPU in M11, with a reduced batch where the dense form doesn't fit.
- **Same model, other format:** with the gate off, our layer equals PyG's `GATv2Conv` on the same edges within 1e-5; if the layer is `GATv2Conv` itself, it equals a dense masked reference within 1e-5.
- **Swapping and combining:**
  - it runs with every builder × decay by config only;
  - all neighbour weights at 0 equal the `none` builder;
  - gradients reach the decay's parameters.
- **Graph rules:**
  - a self-loop-only node stays finite (D-005);
  - groups that don't exist yet never change outputs;
  - `reverse` changes outputs.
- On the planted lead (fixed seed), the true graph beats both the reversed graph and no graph.
- Forward and backward run at B = 32, L = 168, N = 152 on CPU, with the time logged.
- **Ablation robustness (S12), for the proposed model:**
  - Every builder × decay × T' (1, L) trains a few steps on synthetic data, in fp32 and bf16 autocast:
    - losses and gradients stay finite;
    - with calm or NaN wind, and with nodes that have only their self-loop.
  - The toy decay from M3 trains through the model with no edit to the model.
  - The learned decay's parameters reach the tracker every epoch and are saved in the checkpoint.
  - The model has no branch on the builder's or decay's name.

**M11 · Integration and acceptance** (on `model`, after every merge)
- S4: the smoke sweep.
- S12 on the real dev subset: every ablation preset in `conf/experiment/ablation/` runs from the same commit and appears in W&B as one group. The learned decays' parameters are visible per run.
- S5–S7 on Colab (L4), including a kill-and-resume demo.
- **IME server,** from the same commit:
  - a dev sweep;
  - the S10 full-data timings;
  - the M10 benchmark on GPU, whose numbers go into §A.1 and D-006.
- Docs (S13).
- PR `model` → `main` on the user's go.
- Then phase 6's cross-machine check (D-015).

## F. Sessions, branches, rules
```
M0 ─► M1 ─┬► wave 1: model-loader (M2) · model-train (M4) · model-eval (M5 + M7)
          ├► wave 2: model-runs (M6) · model-edges (M3) · model-nograph (M8)
          ├► wave 3: model-proposed (M10) · model-gnn-conv (M9) · model-gnn-rnn (M9) ─► M11
          └► if decided by Dec 19 (D-025): model-gnn-spectral (M9c)
```
- **Hard dependencies:** only M1 (before everything) and M11 (after everything).
- **Waves** reflect the 2–3 sessions this machine supports, plus soft dependencies:
  - M6 tests end to end against merged wave-1 code;
  - M10 runs every M3 builder and decay.

**Worktrees:**
- One per branch: `git worktree add ../wfg-<branch> -b <branch> model`, then `uv sync --extra cpu`.
- In each worktree's `.claude/settings.local.json`: `{"env": {"WIND_GNN_DATA_ROOT": "/home/ianba/wind_forecasting_gnn/src/data"}}`.

**Session prompt:**
> Read `src/docs/MODEL_PLAN.md`. You are on `<branch>`: implement `<components>` only, editing only the files §E allows. Stop at the exit criteria and report each one with its output. Do not merge.

**Rules:**
1. Contract files (from M1) are not edited on component branches. A change is asked first, made on `model`, and the other branches then merge `model`.
2. No edits to `scripts/{bronze,silver,gold,utils}/`, and no runs of `scripts.silver` or `scripts.gold`. Real gold is read-only.
3. New dependencies only in M1; otherwise ask.
4. One heavy command at a time on this machine.
5. MODEL_PLAN, DECISIONS, ROADMAP, TECHSTACK and CLAUDE.md change only on `model`, at merges.
6. Tests use `LogTracker` or W&B `mode=disabled`; dev runs go to the `-dev` W&B project.
7. Commit before any run that records the commit.

**Finishing a branch:**
1. Exit criteria met, and `/code-review` run in a fresh session.
2. `git switch model && git merge --no-ff <branch> && uv run pytest`.
3. Status and results go into MODEL_PLAN.
4. Open branches merge `model`.
5. Remove the worktree.

**Schedule (targets):**
- M1: Dec 16.
- Waves: Dec 16–21.
- M11: Dec 22–23.

Phase 6 runs start around Dec 23 instead of Dec 14–20. Phase 7 keeps the Jan 10 freeze and starts with v0 built.

**References consulted:**
- github.com/nnzhan/Graph-WaveNet, github.com/nnzhan/MTGNN, github.com/LeiBAI/AGCRN, github.com/liyaguang/DCRNN and github.com/chnsh/DCRNN_PyTorch (all MIT).
- github.com/aikunyi/FourierGNN (MIT); github.com/microsoft/StemGNN (no licence file).
- github.com/pyg-team/pytorch_geometric (MIT, 2.8.1 of 2026-10-06; its `DenseGATConv` takes no edge features).
- github.com/benedekrozemberczki/pytorch_geometric_temporal (MIT, 0.56.0 of 2025-03-28).
- github.com/liuxu77/LargeST, github.com/TorchSpatiotemporal/tsl (MIT); github.com/GestaltCogTeam/BasicTS (Apache-2.0); github.com/ashleve/lightning-hydra-template (no licence file).
- hydra.cc (Compose API); docs.wandb.ai (resuming runs, artifact aliases).
