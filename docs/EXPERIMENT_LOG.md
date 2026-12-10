# NadiJEPA Research & Experiment Log

> **Ordering:** Strictly **reverse-chronological (latest at the top)**. Every architectural decision, implementation milestone, bug, fix, forensic audit, and empirical result is recorded here so any future session can resume with full context.
>
> **Companion docs:** See [RESULTS.md](RESULTS.md) for full benchmark/X-Ray/per-seed tables, [AUDIT_AND_FIXES.md](AUDIT_AND_FIXES.md) for deep technical root-cause analyses of every code/training/planner bug, [EVAL_AND_PROBING.md](EVAL_AND_PROBING.md) for probing/eval schemas, and [KAGGLE_AND_RUNTIMES.md](KAGGLE_AND_RUNTIMES.md) for Colab/Kaggle execution playbooks.

---

## Current Status & Immediate Handoff (As of 2026-12-10)

- **Repository HEAD:** `99a310d` (`93` automated pytest tests: `92` CPU/T4 + `1` Ampere CUDA parity; `32` generated notebooks verified in sync).
- **Completed Empirical Runs (Saved Locally under `outputs/pusht/`):**
  1. **Official H-JEPA L=2 Baseline (`pusht_hjepa_l2`, seeds `42, 43, 44`, Colab `T4`, locked `uv.lock`):** **`34.7 ± 2.7%`** (`32.0%, 32.0%, 40.0%`), `39.0 TFLOPs/ep`, `~37 min` per 50-task eval.
  2. **NadiJEPA L=2 v1 (`pushtfull_6_nadijepa_l2`, seed `42`, 9 full epochs, `T1=32, clip_start_stride=5`, Colab `L4`):** **`10.0%` (5/50)**, `605.3 TFLOPs/ep`, `216.1 min` eval (`~24.1h` total training across 3 L4 sessions).
- **What Is Confirmed Working:**
  - Top-down AdaLN (`c_topdown`) cuts Level-1 prediction MSE in half on the trained Epoch-9 checkpoint (`0.0128` with both `a1 + c_td` vs. `0.0265` with `a1` only vs. `0.1668` with `c_td` only).
  - SIGReg & Effective Rank are completely healthy (`erank_level1 = 41.3`, `erank_level2 = 36.2`, `dim_std = 0.985`), `open_loop_nmse = 0.774` beats official H-JEPA `seed42` (`0.783`), and GD landscape is smoother (`gd_final / cost_gt = 1.34×` vs. `1.78×`).
  - Push-T simulator & renderer (`pymunk 7.4.0`, `pygame 2.6.1`, `opencv-python-headless 5.1.0`) replay `20/20` (`100%`) ground-truth expert trajectories (`0.12 px` / `0.0014 rad` error) and match saved frames at `cos = 0.9980` (L1) / `0.9983` (L2).
- **BLOCKER — 3 Verified Issues To Fix BEFORE Launching Any New Training Run:**
  1. **Router Saturation Collapse (`CosineRouter` + `compression_ratio_loss`):** Sharp `T_ratio = 0.10 < T_smooth = 0.25` + Step-300 `tau = 0.150` floor lock + `dechunk_weight = 1.0` vs. `ratio_weight = 0.02` caused `p_ratio` to saturate (`sigmoid'(+8.4) = 0.0002`, killing ratio-loss gradient) while `dechunk_loss` drove `75%+` of frames to `s_cos ≈ 0.99` (`F = 0.835`, `83%` `dt = 1` chunks, `L2 goal_mono = 0.439 < L1 = 0.505`).
     - **Fix:** Replace saturating `p_ratio` sigmoid with a non-saturating piecewise-linear anchor at `tau` (`p_ratio(tau) = 0.5`, derivative $\ge 0.5$ everywhere on `(0, 1)`), rebalance weights (`ratio_weight: 0.15`, `dechunk_weight: 0.5`), and recalibrate `tau` at end of Epoch 1 instead of Step 300.
  2. **Optimizer Step Starvation (`27,864` vs. Official H-JEPA's `119,628` steps):** Verified directly via `BatchNorm1d.num_batches_tracked`. With `T1 = 32, stride = 5` and `lr = 5e-5`, ViT had `4.3×` fewer weight updates (`L1 pre_proj block_ori = -1.244`, `L1 post_proj block_xy = -0.547`).
     - **Fix (choose Option A or C):**
       - **Option A *(recommended, faster)*:** `max_level1_frames: 16`, `clip_start_stride: 3`, `level1.lr: 8e-5` (`5.3` ViT frame-passes/raw frame, `~46.4k` steps = `1.67×` more updates, **`~21–22h` on Colab L4** / **`~7.5h` single commit on Kaggle FourRoom**).
       - **Option B *(same train time)*:** `max_level1_frames: 16`, `clip_start_stride: 2`, `7 epochs` (`~54.2k` steps, `~24h` L4).
       - **Option C *(max steps)*:** `max_level1_frames: 16`, `clip_start_stride: 2`, `9 epochs` (`~69.7k` steps = `2.5×` updates, `~30–32h` L4).
  3. **Planner Horizon Truncation & Level-2 Compute Blowup (`605.3 TFLOPs/ep`):** `h_dyn = min(lvl_cfg.horizon=8, ...)` truncated L2 reach to `51.6` steps (`< 75`-step goal) when `mean_dt = 1.29`, and `level2.num_samples = 400` (inherited from memoryless `HS = 1` H-JEPA) burned `591.3 TFLOPs/ep` under full-context RoPE (`HS = 1..8`) + `receding_horizon = 1`.
     - **Fix:** Allow `h_dyn` to scale up to `nadi_plan.h_cap` (`12`) when needed, and set `level2.num_samples: 100` (cutting compute from `605 → ~65–85 TFLOPs/ep`, under the paper's `100 TFLOPs` budget, and 50-task eval from `3.6h → ~35–45 min`).
- **Next Execution Order Once Fixes Are Implemented & Tested:**
  1. Implement all 3 fixes + update unit tests (`tests/`) + regenerate all 32 notebooks + verify `pytest`.
  2. Validate first on **free Kaggle `T4 x2` FourRoom** (`train/01_nadijepa_l2.ipynb` + `train/03_varclip_l2.ipynb`, `~7.5h` per run under Option A, pure-NumPy renderer immune to physics/render drift) + `eval/04_baseline_l2.ipynb`.
  3. Once FourRoom confirms healthy `F ∈ [0.45, 0.55]`, `L2 goal_mono > L1`, and strong planning success vs. Arm 1b/1a, re-run Push-T `01_nadijepa_l2` and `03_varclip_l2` on Colab `L4`.

---

## Empirical Results Scoreboard

### Push-T (`goal_offset_75_val.pt`, 50 tasks; Offline X-Ray on `pusht_expert_val.h5`, 40 episodes)

| Run / Arm | Seed | Train Steps | Success Rate | Mean Steps (Succ) | Compute / Ep | Eval Time (GPU) | Rollout NMSE | Goal Mono (L1 / L2 $\rho$) | `L1 pre` (`ag/bk/ori`) | `L1 post` (`ag/bk/ori`) | `L2 post` (`ag/bk/ori`) | Router `F` / `dt` / `tau` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Paper H-JEPA L=2 (Fig. 6)** | 42–44 | ~120k | **`45.3 ± 1.3%`** | — | `< 100 TFLOPs` | — | — | — | — | — | — | Fixed `0.50 / 2.00` |
| **Official H-JEPA L=2 (`04`)** | 42 | 119,628 | `32.0%` (16/50) | 73.19 | `38.7 TFLOPs` | 37.1m (`T4`) | `0.783` | `0.570 / 0.595` | `0.89 / 0.58 / +0.63` | `0.80 / +0.26 / -0.24` | `0.83 / +0.13 / -0.36` | Fixed `0.50 / 2.00` |
| **Official H-JEPA L=2 (`04`)** | 43 | 119,628 | `32.0%` (16/50) | 73.19 | `39.9 TFLOPs` | 36.2m (`T4`) | `0.640` | `0.565 / 0.580` | — | `0.50 / +0.33 / -0.17` | — | Fixed `0.50 / 2.00` |
| **Official H-JEPA L=2 (`04`)** | 44 | 119,628 | `40.0%` (20/50) | 76.70 | `38.5 TFLOPs` | 35.1m (`T4`) | `0.691` | `0.556 / 0.582` | — | `0.55 / +0.39 / -0.59` | — | Fixed `0.50 / 2.00` |
| **Official H-JEPA L=2 Mean** | 42–44 | 119,628 | **`34.7 ± 2.7%`** | `74.36` | **`39.0 TFLOPs`** | `36.1m` (`T4`) | `0.705` | `0.564 / 0.586` | — | `0.62 / +0.33 / -0.33` | — | Fixed `0.50 / 2.00` |
| **NadiJEPA L=2 v1 Ep 3** *(16ep/2t)* | 42 | ~9.3k | `0.0%` (0/2) | — | `441.4 TFLOPs` | 8.0m (`L4`) | `0.831` | `0.472 / —` | `0.73 / 0.47 / -2.81` | `0.13 / -0.20 / -4.40` | `-0.01 / -0.89 / -6.29` | `0.702 / 1.41 / 0.150` |
| **NadiJEPA L=2 v1 Ep 6** *(16ep/2t)* | 42 | ~18.6k | `0.0%` (0/2) | — | `365.6 TFLOPs` | 6.7m (`L4`) | `0.765` | `0.528 / —` | `0.71 / 0.42 / -3.15` | `0.22 / -0.52 / -6.14` | `0.12 / -1.54 / -9.66` | `0.751 / 1.34 / 0.150` |
| **NadiJEPA L=2 v1 Ep 9** *(full)* | 42 | **27,864** | **`10.0%` (5/50)** | `84.40` | **`605.3 TFLOPs`** | `216.1m` (`L4`) | **`0.774`** | `0.505 / 0.439` | `0.85 / 0.48 / -1.24` | `0.51 / -0.55 / -4.73` | `0.39 / -0.34 / -3.27` | **`0.774` (val `0.835`) / `1.29` / `0.150`** |

### Hardware Throughput Benchmarks (`CLIP_START_STRIDE = 5`, `T1 = 32`, `GLOBAL_BATCH_SIZE = 128`, Push-T NadiJEPA L=2)

| Runtime | Precision | Step Speed | VRAM | 1 Push-T Full Epoch (3,096 steps) | 9 Full Epochs | 50-Task Push-T Eval (H-JEPA L=2) |
|---|---|---:|---:|---:|---:|---:|
| **Colab `1× L4` (24 GB)** | `bf16-mixed` | `~2.7 s/step` | `6.5 / 23.0 GiB` | `~2.45–2.92h` *(measured)* | **`~24.1h`** *(measured)* | — |
| **Colab `1× T4` (15 GB)** | `16-mixed` | `~5.2 s/step` | `6.2 / 15.3 GiB` | `~4.5–5.0h` | `~45–62h` | **`~36.1 min`** *(measured FP32)* |

---

## Reverse-Chronological Log (Latest at Top)

### 2026-12-10 — Forensic Audit of Completed NadiJEPA L=2 v1 Push-T Run (`pushtfull_6_nadijepa_l2`, Seed 42)
- **Result:** Finished all 9 epochs (`27,864` steps, `~24.1h` across 3 Colab L4 sessions) + 50-task eval (`216.1 min`) + 40-ep Latent X-Ray. Scored **`10.0%` (5/50)** at **`605.3 TFLOPs/ep`** (vs. official H-JEPA `seed42` `32.0%` at `38.7 TFLOPs/ep`; solved tasks `[13, 24, 37, 41, 48]`, overlap = 3 with H-JEPA).
- **Direct Checkpoint Forensics (`epoch_{1,3,6,9}_object.ckpt`):**
  - **Router bimodal saturation collapse:** `s_cos` quantiles evolved from Ep 1 `[0.033, 0.109, 0.657, 0.864, 0.913]` → Ep 3 `[0.007, 0.023, 0.905, 0.971, 0.987]` → Ep 6 `[0.007, 0.492, 0.986, 0.994, 0.997]` → Ep 9 `[0.010, 0.907, 0.988, 0.996, 0.997]` while `tau` remained frozen at `0.150` from Step 300. Root cause: `T_ratio = 0.10` saturated `p_ratio` (`sigmoid'(+8.4) = 0.0002`, killing `ratio_loss` gradient) while softer `T_smooth = 0.25` + `dechunk_weight = 1.0` kept pushing `s_cos → 0.997`, driving `F = 0.835` (`83%` `dt = 1` chunks) and collapsing L2 abstraction (`L2 goal_mono = 0.439 < L1 = 0.505`).
  - **Optimizer step starvation:** `BatchNorm1d.num_batches_tracked` proved Official H-JEPA trained for `119,628` steps vs. NadiJEPA's `27,864` steps (`4.3×` fewer updates at the same `lr = 5e-5`), leaving `L1 pre_proj block_ori = -1.244` (vs. `+0.630`) and `L1 post_proj block_xy = -0.547` (vs. `+0.260`).
  - **Planner horizon truncation & compute blowup:** `h_dyn = min(8, ...)` capped L2 reach at `8 × 1.29 × 5 = 51.6` steps (`< 75`-step goal), L2 woke up on `806/900 = 89.6%` of ticks (`15.12` solves/ep), and `level2.num_samples = 400` under full-context RoPE burned `591.3 TFLOPs/ep` on L2 alone.
  - **Verified working components:** Top-down AdaLN (`||W_adaln|| = 5.977`, `c_td/a1 RMS = 0.634`) reduced L1 MSE from `0.0265` (`a1` only) → **`0.0128`** (`a1 + c_td`), while action-zeroing increased MSE to `0.1668`; `erank` (`41.3 / 36.2`) and `open_loop_nmse` (`0.774`) were healthy.
- **Decision:** Pause new GPU runs until all 3 issues (non-saturating `p_ratio` + loss rebalance + post-Ep-1 `tau` calibration; `T1 = 16, stride = 3` or `2` step budget; `h_cap = 12` + `level2.num_samples = 100`) are implemented, tested, and verified first on free Kaggle `T4 x2` FourRoom.

### 2026-12-10 — Kaggle `/kaggle/input` Auto-Discovery & `/tmp` Repo/Venv Move (`99a310d`)
- **Problem:** Cloning the repo and creating `.venv` under `/kaggle/working` consumed Kaggle's 20 GiB persistent output quota, and manually typing `/kaggle/input/<slug>` paths across multi-session commits was error-prone.
- **Fix (`99a310d`):** Moved Kaggle `REPO_DIR` and `.venv` to ephemeral `/tmp`, added automatic `/kaggle/input` checkpoint discovery in `scripts/notebook_runner.py`, regenerated all 20 Kaggle notebooks, updated `docs/KAGGLE_AND_RUNTIMES.md` & `README.md`, and expanded `tests/test_resumable_training.py` (total suite now **93 tests**).

### 2026-12-09 — Official Push-T H-JEPA L=2 3-Seed Baseline Eval & Local Physics/Renderer Verification (`01e85b4`)
- **Result:** Evaluated official pretrained `jepa-world-models/h-jepa` `pusht_hjepa_l2` across seeds `42, 43, 44` (`04_baseline_l2.ipynb`, Colab `T4`, pure FP32, 50 tasks/seed) → **`32.0%, 32.0%, 40.0%`** (**`34.7 ± 2.7%`**, `39.0 TFLOPs/ep`, `~36.1 min/seed`), vs. paper Figure 6 (`45.3 ± 1.3%`).
- **Audit & Local Reproduction Check (`sketchs/check_pusht_env.py`):**
  - Diffed entire eval path against upstream `d432ffe` → **zero behavioral diffs** in `pusht_l2.yaml`, `eval.py`, `planning_eval.py`, `hierarchical_solver.py`, `hjepa.py`, `jepa.py`, `gd.py`, `world.py`, and `envs/pusht/env.py`.
  - Verified seeds 42/43/44 solved independent task subsets (only 8–11 task overlap) and official checkpoints already use `transformers 5.x` (`ViTModel.layers`).
  - Replayed 20 ground-truth 75-step expert trajectories from `~/.stable_worldmodel/pusht_expert_val.h5` under both locked (`pymunk 7.4.0`, `cv2 5.1.0`) and older (`pymunk 7.2.0`, `cv2 4.11.0`) stacks: **both achieved `20/20 (100.0%)` GT replay** (`0.122 px / 0.0014 rad` vs. `0.060 px / 0.0003 rad`), pixel MAE `0.380` vs. `0.369`, and ViT embedding similarity `cos = 0.9980` (L1) / `0.9983` (L2). Ruled out a Reacher/MuJoCo-style broken renderer bug.
  - **Key scientific finding on official H-JEPA L=2:** Live-vs-saved pixel MSE (`0.0038`) is `~28%` of a 5-step real motion (`0.0138`), making borderline tasks sensitive to hardware/chunking RNG; moreover, official H-JEPA's `L1 pre_proj` encodes `block_ori R² = +0.630` and `block_xy R² = 0.580`, **but `L1 post_proj` and `L2 post_proj` drop `block_ori` to `-0.239 / -0.355` and `block_xy` to `0.260 / 0.134`** while keeping `agent_xy = 0.834`.
  - Verified `stable_worldmodel/envs/four_room/env.py` uses a **pure-NumPy renderer** (100% immune to simulator/renderer package drift).
- **Docs Sync (`01e85b4`):** Updated `README.md`, `docs/README.md`, `docs/TESTING.md`, `docs/TRAINING_AND_ABLATIONS.md`, `docs/EVAL_AND_PROBING.md`, `docs/KAGGLE_AND_RUNTIMES.md`, and `docs/nadiJEPA.md` (fixed `MAX_EPOCHS` typo `10 → 9`, broken Kaggle `train/`/`eval/` links, and recorded 3-seed baseline + measured L4/T4 timings).

### 2026-12-09 — Fix Top-Level `dynamic_chunking` Check in Resume Fingerprint (`ee53e92`)
- **Bug:** Resuming NadiJEPA L=2 on Colab T4 failed with `mamba_backend: expected='none', current='pytorch'`. Root cause: `h_jepa/main_hjepa.py` checked `nadi_cfg.get("dynamic_chunking")` instead of top-level `cfg.get("dynamic_chunking")`, writing `"mamba_backend": "none"` into `resume_fingerprint.json` while `ExperimentRunner` probed `"pytorch"`.
- **Fix (`ee53e92`):** Read `cfg.get("dynamic_chunking")` in `main_hjepa.py` and added Hydra-vs-Runner fingerprint parity test in `tests/test_resumable_training.py`. Confirmed clean multi-session Colab resume end-to-end.

### 2026-12-09 — Explicit Single-Responsibility Notebook Cells + Live & Tier A/B Diagnostics (`3a3a601`)
- **Bug Fixed Alongside Refactor:** `_probe_runtime_hardware()` in `scripts/notebook_runner.py` had a semicolon before a multi-line `if` in an inline `python -c` command, causing `CalledProcessError` (`SyntaxError`) during `download_data()`.
- **Decision & Implementation (`3a3a601`):**
  - Removed hidden validation/copy side effects from `download_data()`. Separated explicit notebook cells: `validate_resume_state()` (runs *before* pytest and data download), `restore_kaggle_input()`, pure `download_data()`, `train()`, `run_session_diagnostics()`, `run_eval()`, `run_xray()`, and `package_and_summarize()`.
  - Added stdlib `parse_training_metrics_csv()` for live training scalars in 30s polling lines + epoch-end train-vs-val summary tables.
  - Added `run_session_diagnostics()` (Tier B 2-task mini planning eval + Tier A 16-episode Latent X-Ray + `OK`/`WARNING` health report) on paused session checkpoints.
  - Regenerated all 32 notebooks and added live subprocess + diagnostics tests (`91 passed, 1 skipped`).

### 2026-12-08 — Strict Same-GPU Resumable Training & Split Kaggle `train/` + `eval/` Notebooks (`b2ed945`, `cb33609`)
- **Decision:** Never mix GPU types or precisions across resumed training sessions; never allow implicit `RESUME_MODE = "auto"`; split Kaggle FourRoom into separate `train/` and `eval/` notebooks for 12h "Save & Run All (Commit)" workflows; prune official pretrained baseline arms (`04`, `07`, `12`) from Kaggle `train/` (`cb33609`), leaving **32 total notebooks** (12 Colab Push-T + 8 Kaggle `train/` + 12 Kaggle `eval/`).
- **Implementation (`b2ed945`):**
  - `h_jepa/utils.py`: `GracefulSessionStop`, atomic JSON & torch checkpoint saves (`fsync` + `os.replace`), `resume_fingerprint.json` locking 8 keys (`gpu_name`, `gpu_count`, `precision`, `mamba_backend`, `global_batch_size`, `clip_start_stride`, `max_epochs`, `seed`), `ResumeCheckpoint` (`every_n_steps=500`, `every_n_minutes=15`, `max_session_minutes`, per-session `max_session_epochs`, DDP Rank-0 broadcast, orphan `.tmp` cleanup), completion-only final `*_object.ckpt` in `ModelObjectCallBack`, and `RouterThresholdCalibrationCallback` moved from `on_fit_start` → `on_train_start`.
  - `h_jepa/main_hjepa.py`: Strict `resume_mode: fresh | require`, fail-loud fingerprint verification before dataset loading, deterministic mid-epoch DataLoader re-seeding, and `train_status.json`.
  - Added `tests/test_resumable_training.py`.

### 2026-12-08 — Phase-Diverse `clip_start_stride = 5` & Validation VRAM Leak Fix (`0f8909b`)
- **Problem:** At `T1 = 32, clip_start_stride = 1`, each Push-T epoch had `4.57×` more ViT frame-passes than original H-JEPA (`T1 = 7`), making training prohibitively slow; additionally, validation steps retained raw `pixels*` tensors, causing a `+4.7 GiB` VRAM spike on T4.
- **Implementation (`0f8909b`):**
  - Set `clip_start_stride: 5` on all `T1 = 32` configs/notebooks with phase-diverse episode rotation (`ep % clip_start_stride` in `HDF5Dataset`) to match ViT FLOPs (`32/5 = 6.4` vs. `7/1 = 7.0`) with `0%` episode rejection. *(Later forensic audit on 2026-12-10 revealed this still cut optimizer weight updates by `4.3×`, motivating the planned `T1 = 16, stride = 3` or `2` adjustment.)*
  - Extended `_finalize_fit_output` to drop `pixels*` and detach non-`loss` tensors during **both** `"fit"` and `"validate"` (verified flat `6.2 GiB` VRAM on T4 and `6.5 GiB` on L4 across train & val).

### 2026-12-08 — Modular Notebook Runner & Numbered Per-Arm Notebooks (`445d542`, `a175f30`, `c66ef9f`)
- **Implementation:** Extracted token-free public downloader `scripts/data/download_dataset.py` (`jepa-world-models/h-jepa`, `quentinll/lewm-pusht`, `Hanifanrn/pusht-5k`), stdlib-only `scripts/notebook_runner.py` (`ExperimentRunner`), and deterministic generator `scripts/generate_notebooks.py` (`--check` zero-drift gate). Replaced monolithic notebooks with numbered `01`–`12` per-arm notebooks in recommended run order.

### 2026-12-08 — Routing & Ratio-Loss Upgrades + FourRoom Distractors Support (`2ad1b1e`)
- **Decision & Implementation:**
  - Added sequential outer-to-inner router threshold calibration (`[0.15, 0.75]` clamp, Step 0 + `recalibrate_step: 300`, non-trainable `tau` buffer), split-temperature sigmoids (`T_ratio = 0.10`, `T_smooth = 0.25`), DDP-global count-synced `compression_ratio_loss` ($\alpha_{\text{ratio}} = 0.02$), and training-free inference threshold slider (`nadi_plan.threshold_multiplier`). *(Note: 2026-12-10 full-run forensics later uncovered that `T_ratio = 0.10 < T_smooth = 0.25` + `tau = 0.150` floor caused gradient saturation in `p_ratio`.)*
  - Added full FourRoom Distractors train/eval configs (`fourroom_nadijepa_l{2,3}`, `fourroom_hjepa_varclip_l{2,3}`) and `distractor_teleport_immunity` probing in `scripts/probe_latents.py`.
  - Added `tests/test_routing_and_ratio_upgrades.py`.

### 2026-12-04 to 2026-12-05 — Runtime Hardening, Colab Support, T4 OOM Fix & Full Codebase Audit (`238f903` → `465a529`)
- **Major Bugs Caught & Fixed (see [AUDIT_AND_FIXES.md](AUDIT_AND_FIXES.md) for full details):**
  - **Soft-arrival gradient sign inversion (`081ee3c`):** Replaced Boltzmann average with monotonic LogSumExp smooth soft-min (`gamma = D * tau_temp`).
  - **Arm 1b vs. Arm 6 confounds (`081ee3c`):** Aligned `receding_horizon`, `JEPA.rollout` RoPE context (`HS = max_seq_len`), `level2.lr`, and unified FLOPs telemetry (`estimate_module_flops`).
  - **Arm 5 (`every_step_replan`) isolation & end-of-episode level-skip (`081ee3c`):** Gated `tau_plan` updates on `chunk_opened_levels`; preserved `_skipped_goal_level`.
  - **`16-mixed` AMP clipping (`cc83a7a`, `081ee3c`):** Deferred `clip_gradients()` into `GradClipModule.on_before_optimizer_step()` after `scaler.unscale_()`.
  - **Kaggle `T4 x2` CUDA OOM (`1d32d4d`):** Added 128-frame outer chunk-checkpointed ViT backbone (`ProjectedEncoder.encode_chunk_size`), `_finalize_fit_output`, and `gc.collect()` guard — bringing T4 VRAM from `13.21 GiB` OOM down to flat `~6.2 GiB` with bit-equivalent `BatchNorm1d` and gradients.
  - **`16-mixed` `svdvals` crash & DDP ratio deadlock (`edc2ff8`):** Guarded `compute_effective_rank` with `torch.isfinite` + `RuntimeError`, added per-step `_check_finite_step_losses`, and made `compression_ratio_loss` `dist.all_reduce` unconditional.
  - **Colab host-RAM OOM & token-free downloads (`e3ba3bd`, `465a529`):** Adaptive `NUM_WORKERS` / `PREFETCH_FACTOR` / `PIN_MEMORY` by host RAM, removed HF token requirement, added official Arm 1a pretrained evaluation support.

### 2026-12-02 — Core NadiJEPA Architecture Implementation (Phases 0–5: `5c8f62e` → `7d48ea7`)
- **Base:** Branched from upstream `kevinghst/H-JEPA` (`d432ffe`, `arXiv:2610.06805`).
- **Phase 0 (`bd3b3cc`):** Hardened DDP `SIGReg`, fork-safe `HDF5Dataset`, RoPE/masked `ARPredictor`, dual-backend `Mamba2Stack` (`mamba-ssm` CUDA + pure-PyTorch chunked SSD).
- **Phase 1 (`b8e212f`):** Variable-length clip loader (`min_level1_frames = 4`, `0%` episode rejection vs. `45%` dropped by fixed-window H-JEPA at $L=3$), masked `BatchNorm1d`, Arm 1b configs.
- **Phase 2 (`83a0b94`):** Pass-1 2-layer causal Mamba-2 outer encoder, `CosineRouter`, single-pass `CausalSegmentActionPooler`, `ScalarDurationHead`, fixed-shape DDP-safe ring buffers.
- **Phase 3 (`9f12d8b`):** Pass-2 `CausalResidualDechunker`, top-down AdaLN conditioning (`zero_proj_adaln`), dual-stream chunk-context residual (`zero_proj_in`), stage-specific LRs (`build_hjepa_param_groups`).
- **Phase 4 (`e408c16`):** `NadiHierarchicalSolver` with persistent Mamba-2 caches, lossless candidate state cloning, soft-arrival cost, and cascading asynchronous wakeup.
- **Phase 5 (`6bbfc9f`, `7d48ea7`):** Offline 3-in-1 Latent X-Ray + GD Landscape Audit (`scripts/probe_latents.py`) and structured `docs/` hub.
