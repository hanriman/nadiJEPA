# NadiJEPA Research & Experiment Log

> **Ordering:** Strictly **reverse-chronological (latest at the top)**. Every architectural decision, implementation milestone, bug, fix, forensic audit, and empirical result is recorded here so any future session can resume with full context.
>
> **Companion docs:** See [experiment_design.md](experiment_design.md) for the 12-arm design matrix, [RESULTS.md](RESULTS.md) for full benchmark/X-Ray/per-seed tables, [AUDIT_AND_FIXES.md](AUDIT_AND_FIXES.md) for deep technical root-cause analyses, [TRAINING_AND_EVAL.md](TRAINING_AND_EVAL.md) for training/eval/probing guides, and [KAGGLE_AND_RUNTIMES.md](KAGGLE_AND_RUNTIMES.md) for Colab/Kaggle/SLURM execution playbooks.

---

## Current Status & Immediate Handoff (As of 2026-12-14)

- **Results status — Post-§11.2/§11.3 FourRoom-Mini is a planning-accuracy & net-efficiency null; Push-T v3 validation is next:** Across 4 completed post-fix FourRoom-Mini evals (`outputs/kaggle/fourroom/`, seed 42, `n=50`): NadiJEPA `r=1.00` (**`44.0%`**, `173.2 TFLOPs/ep`, `393.7 TF/success`) vs. stride-3 VarClip `rh=1` (**`40.0%`**, `153.3 TFLOPs/ep`, `383.4 TF/success`; McNemar `p = 0.824`, 95% CI `[-14, +22] pts`). The `eval_extended` sweeps show `VarClip s=3 rh=2, L1_h=4` (`26.0%`, `81.9 TFLOPs/ep`, `315.0 TF/success`) halved **both L1 (`42 → 22`) and L2 (`38 → 19`)** calls (10-step open-loop blocks, so not L1-matched), while `NadiJEPA r=0.75` (`36.0%`, `167.3 TFLOPs/ep`, `464.7 TF/success`) raised `eval_tau` (`0.0765 → 0.0918`) but shifted compute into longer-horizon L1 planning (`L1 mean_h 4.43 → 5.11`, `L1 TFLOPs 78.4 → 103.2`) as `sched`+`surprise` absorbed part of the L2 savings (`19.0 → 17.1` calls). See [RESULTS.md](RESULTS.md) §4.4 and [AUDIT_AND_FIXES.md](AUDIT_AND_FIXES.md) §11.12.
- **Test & Notebook Status:** `153` passed, `1` skipped (Ampere CUDA test on Mac); `10` consolidated notebooks verified in sync via `scripts/generate_notebooks.py --check`. Public HF checkpoint repo live at [`Hanifanrn/nadijepa-checkpoints`](https://huggingface.co/Hanifanrn/nadijepa-checkpoints).
- **Completed Empirical Runs:**
  1. **Official H-JEPA L=2 Baseline on Push-T (`pusht_hjepa_l2`, seeds `42, 43, 44`, Colab `T4`):** **`34.7 ± 2.7%`** (`32.0%, 32.0%, 40.0%`), `39.0 TFLOPs/ep`, `~36.1 min` per 50-task eval.
  2. **NadiJEPA L=2 v1 on Push-T (`pushtfull_6_nadijepa_l2`, seed `42`, 9 ep, Colab `L4`):** **`10.0%` (5/50)**, `605.3 TFLOPs/ep`, `216.1 min` eval (`~24.1h` training).
  3. **NadiJEPA L=2 v2 on FourRoom-Mini (`fourroommini_6_nadijepa_l2`, seed `42`, `250k` transitions, 7 ep, `stride=2`, Kaggle `T4 x2`):** **`24.0%` (12/50)**, `399.5 TFLOPs/ep`, `218.6 min` eval (`5.4h` training, flat `5.4 GiB` VRAM). World model was strong (`L1 xy R² = 0.942`, `L2 xy R² = 0.844`, `open_loop_nmse = 0.130`, `distractor0_xy R² = -1.006`), **but forensic audit uncovered 4 remaining root causes**:
     - `CosineRouter` (`cos(q_t, k_{t-1})`) fires on 1st-order motion (`80.1% dt=1`) and merges on pauses (`dt=10..40`).
     - `BatchNorm1d(2048)` projector exploded in `eval()` during Ep 1–6 (`val_p1 = 732.6 → 903.6 → 0.021`, `d_std = 31.8`, `val_erank = 1.3`, `20.6×` val SIGReg mismatch), slamming `[recal_epoch1]` to `tau = 0.25`.
     - `CausalSegmentActionPooler`'s `LayerNorm(4)` collapsed 4D macro-actions onto a 2-DOF sphere $S^2$, bottlenecking variable-`dt` `P^(2)` prediction (`+38%` NMSE) and `ScalarDurationHead` (`R² = 0.527` vs `0.975` without `final_ln`).
     - `sched_fired` (`elapsed >= max(1, tau_plan)`) hijacked L2 on `98.1%` (`2,061/2,100`) of planning ticks.
  4. **NadiJEPA L=2 v3 on FourRoom-Mini (`fourroommini_6_nadijepa_l2`, seed `42`, commit `47982c2`, `250k` transitions, 7 ep, `stride=2`, Kaggle `T4 x2`) — pre-fix / provisional:** **`62.0%` (31/50)** (`+38.0 pts` / `2.58×` vs. v2 `24.0%`), **`166.35 TFLOPs/ep`** (`-58.4%` total; L2 `-76.1%` from `353.95 → 84.49 TFLOPs/ep`), **`17.5` L2 calls/ep (`41.6%` wakeup rate, `76.0%` router-driven)**, `~120.3 min` eval wall (`240.7 min` summed across `2× T4`), `~5.4h` training (flat `5.2 GiB` VRAM), **`9 / 9 [OK]`** health checks (`dt1 = 0.0%`, `TURN/STRAIGHT = 1.77×`, `mov_dt = 3.87`, `L1/L2 xy R² = 0.918 / 0.880`, `open_loop_nmse = 0.1023`, `d_std = 1.00–1.02` across all 7 epochs). **Caveat:** this checkpoint predates §11.2/§11.3 (`mean_dt = 3.984`, target `3.0`) and the planning reach is not horizon-matched to Arm 1b.
  5. **Matched Arm 1b Fixed-Stride s=2 Control on FourRoom-Mini (`fourroommini_1b_varclip_l2`, seed `42`, commit `add22b7`, `250k` transitions, 7 ep, `stride=2`, `BN+refresh`, `rh=1, L2 ns=100`, Kaggle `T4 x2`):** **`30.0%` (15/50)**, `194.73` mean steps, **`146.06 TFLOPs/ep`** (L1 `13.39`, L2 `132.67`; **`38.0` L2 calls/ep / `90.5%` wakeup rate**), `~108.4 min` eval wall (`216.8m` GPU-sum), `4h 52m` training (`~41.5 min/ep`). Archived in `outputs/archive_v1_v2/`.
  6. **NadiJEPA L=2 v3 Post-Fix on FourRoom-Mini (`fourroommini_6_nadijepa_l2`, seed `42`, post-§11.2/§11.3, `outputs/kaggle/fourroom/fourroommini_6_nadijepa_l2_seed42_artifacts/`):** **`44.0%` (22/50)**, `191.5` mean steps, **`173.21 TFLOPs/ep`** (L1 `78.44` at `L1_h=4`, L2 `94.77`; **`19.0` L2 calls/ep**, `mean_H = 8.19`), `val_loss = 1.150`, `val_p1 = 0.0252`, `val_p2 = 0.0514`, `erank = 45.1`, `d_std = 1.03`; X-Ray: `L1/L2 xy R² = 0.937 / 0.900`, `open_loop_nmse = 0.139`, `gd_cos = 0.659`, `mean_dt = 2.83`, `dt_floor (dt=2) = 72.8%`, `TURN/STRAIGHT = 1.245×`, `AUC = 0.665`.
  7. **Matched Arm 1b Fixed-Stride s=3 Control on FourRoom-Mini (`fourroommini_1b_varclip_s3_l2`, seed `42`, `outputs/kaggle/fourroom/fourroommini_1b_varclip_s3_l2_seed42_artifacts/`):** **`40.0%` (20/50)**, `189.3` mean steps, **`153.35 TFLOPs/ep`** (L1 `27.73` at `L1_h=3`, L2 `125.62`; **`38.0` L2 calls/ep**, `mean_H = 6.61`), `val_loss = 1.246`, `val_p1 = 0.0318`, `val_p2 = 0.0450`, `erank = 44.4`, `d_std = 1.04`; X-Ray: `L1/L2 xy R² = 0.960 / 0.956`, `open_loop_nmse = 0.141`, `gd_cos = 0.584`.
  8. **Completed `eval_extended` Sweeps on FourRoom-Mini (`outputs/kaggle/fourroom/.../eval_extended/`):**
     - `VarClip s=3 rh=2, L1_h=4`: **`26.0%` (13/50)**, `196.1` mean steps, **`81.89 TFLOPs/ep`** (`22.0` L1 calls/ep at `mean_h=3.73` = `23.87 TF`; `19.0` L2 calls/ep at `mean_h=6.37` = `58.02 TF`; `315.0 TF/success`). Note `HierarchicalSolver.receding_horizon=2` halved **both** L1 and L2 calls (10-step open-loop execution).
  9. **Push-T 10k Kaggle E2E Pilot (`pusht10k_e2e.ipynb`, `6_nadijepa_l2` vs. `1b_varclip_s3_l2`, seed `42`, 3 ep / `8,295` steps, `T1=16, stride=3`, Kaggle `T4 x2` `16-mixed`, `outputs/kaggle/pusht10k/`):**
     - **`6_nadijepa_l2`:** **`6.0%`** (3/50: `[9, 13, 26]`), **`55.92 TFLOPs/ep`** (L1: `18.0/ep`, `mean_H=4.52`, `1.209 TF/call`, `21.77 TF/ep`; L2: **`7.9/ep` / `43.8%` wakeup**, `mean_H=4.44`, `34.15 TF/ep`, **`90.4%` router-driven** post-init), `val_p1/p2 = 0.0307 / 0.0898`, `open_loop_nmse = 0.6122`, `GD cos = 0.727`, `L1 post ag/bk R² = 0.852 / 0.614`, `tau2 = 0.0883`, `mean_dt = 2.50` (`dt1 = 0%`), `contact_alignment = 0.440 / 0.351` (`1.25×`).
     - **`1b_varclip_s3_l2`:** **`0.0%`** (0/50), **`81.60 TFLOPs/ep`** (L1: `18.0/ep`, `mean_H=2.83`, `0.492 TF/call`, `8.86 TF/ep`; L2: `15.0/ep` / `83.3%` wakeup, `mean_H=4.80`, `72.74 TF/ep`), `val_p1/p2 = 0.0465 / 0.1219`, `open_loop_nmse = 0.6986`, `GD cos = 0.490`, `L1 post ag/bk R² = 0.769 / 0.342`.
     - **Takeaway:** Even at 3 epochs (~18% of `pusht_full` steps), NadiJEPA v3 outperformed `1b_varclip_s3_l2` on every metric while cutting total compute **`-31.5%`** (L2 compute **`-53.1%`**).
     - `NadiJEPA r=0.75 (L1_h=4)`: **`36.0%` (18/50)**, `181.7` mean steps, **`167.29 TFLOPs/ep`** (`42.0` L1 calls/ep at `mean_h=5.11` = `103.24 TF`; `17.06` L2 calls/ep at `mean_h=6.76` = `64.06 TF`; `464.7 TF/success`; `eval_tau=0.0918`). Also verified new Kaggle `probe_xray_r0p75_n50.json` (`dt_floor=0.728`, `AUC_ts=0.665`).
- **IMPLEMENTED & VERIFIED IN v3 (`ca1d99a`, `d853e59`, `d4befb2`, `47982c2`) — End-to-End Validated on Kaggle FourRoom-Mini:**
  1. **Refreshed `BatchNorm1d(2048)` Projector (`47982c2`, `h_jepa/utils.py`, `h_jepa/main_hjepa.py`):** Keeps H-JEPA's `norm: batchnorm` on all 8 Arm 1b & Arm 6 configs (preventing Step-0 collinear-background collapse seen under `LayerNorm`) paired with DDP-synced `refresh_batchnorm_stats()` (`BatchNormRefreshCallback`) before every `validate()`, router calibration, and checkpoint save (eliminating Ep 0–5 BN eval drift without `SyncBatchNorm` deadlock risk).
  2. **Angular `MomentumSurpriseRouter` + Causal `min_chunk_dt=2` Debounce (`h_jepa/models/dynamic_chunking.py`):** Predicts `y_hat_t = pred(h_{t-1})` without peeking at `a_{t-1}`, routes on linear angular surprise $\sin(\theta/2) = \sqrt{0.5(1 - \cos)} \in [0, 1]$, enforces causal `min_chunk_dt=2` (`dt=1 = 0%`), and tracks `tau` via DDP-synced EMA quantiles (`target_ratio: 3.0`, `threshold_clamp: [0.01, 0.90]`).
  3. **4-DOF `CausalSegmentActionPooler` (`final_ln: false` + `pre_out_ln`):** Normalizes the `128`-d hidden state before `out_proj` so the 4D macro-action keeps all 4 DOF (direction + duration/norm) while staying $O(1)$-bounded.
  4. **Planner `sched_fired` Floor/Slack + Wakeup Telemetry (`h_jepa/nadi_solver.py`):** `min_sched_steps: 2`, `sched_slack: 1`, and per-solve `wake_reason` (`router` / `sched` / `surprise`) logged in `planning_compute.json`.
  5. **X-Ray Motion/Turn/Pause Alignment (`scripts/probe_latents.py`, `scripts/notebook_runner.py`):** Every X-Ray now reports `dt1_fraction`, `motion_alignment` (`F(move/pause/turn/straight)`, `turn_over_straight_ratio`, `moving_chunks`, `speed_score_spearman`), and automatic `router_motion_l2` health flags.
  6. **Completed Kaggle `fourroom_mini_e2e` v3 Validation (`47982c2`):** Every single v3 fix held end-to-end across 7 epochs (`val_p1: 0.2474 → 0.0182`, `d_std = 1.00–1.02`), 40-ep X-Ray (`dt1=0%`, `TURN/STRAIGHT=1.77×`, `mov_dt=3.87`, `9/9 [OK]`), and 50-task planning (`62.0%` success, `166.35 TFLOPs/ep`, `76.0%` router-driven L2 wakeups).
- **Research Targets & Next Execution Order:**
  1. **Close FourRoom-Mini Evaluation:** With `r=1.00` (`44%`), `s=3 rh=1` (`40%`), `r=0.75` (`36%`), and `s=3 rh=2` (`26%` at half L1+L2 compute) complete, skip `rh=3`, `r=1.20`, and `tr45` on FourRoom-Mini: NadiJEPA moves compute from L2 into longer-horizon L1 planning rather than improving accuracy or net TFLOPs/success.
  2. **Validate Post-Fix v3 on Push-T Next (`pusht10k_e2e.ipynb`, 3 ep on Kaggle `2× T4`, ~8h):** Push-T's `10.0%` (`605 TFLOPs/ep`) on record is from **v1** (before `BN+refresh`, `MomentumSurprise`, `min_chunk_dt=2`, and 4-DOF pooler); test whether v3 resolves the Push-T collapse (`34.7 ± 2.7%` official H-JEPA anchor) before investing in harder benchmarks (AntMaze/Cube).
  3. *(Optional full-dataset Phase B runs on `fourroom_full` / `pusht_full` stay gated behind (2).)*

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

### 2026-12-14 — Completed `eval_extended` Kaggle Sweeps (`VarClip s=3 rh=2` `26.0%` & `NadiJEPA r=0.75` `36.0%`)
- **Completed `eval_extended` Kaggle Sweeps (`outputs/kaggle/fourroom/.../eval_extended/`):**
  - `VarClip s=3 rh=2, L1_h=4`: **`26.0%`** (13/50), `81.89 TFLOPs/ep` (`22.0` L1 / `19.0` L2 calls/ep; `315.0 TF/success`) — `receding_horizon=2` throttles **both** L1 and L2 in `HierarchicalSolver`, so this point uses half total compute (`McNemar p = 0.093` vs. `NadiJEPA r=1.00` at 2× compute).
  - `NadiJEPA r=0.75`: **`36.0%`** (18/50), `167.29 TFLOPs/ep` (`42.0` L1 / `17.06` L2 calls/ep; `464.7 TF/success`; `eval_tau=0.0918`) — raising `tau` cut router-only wakeups (`687 → 564`), but `sched`+`surprise` absorbed part of the slack while longer chunks inflated `L1 mean_h` (`4.43 → 5.11`, `L1 TFLOPs 78.4 → 103.2`); `McNemar p = 0.424` vs. `r=1.00`.
  - **Decision:** Close FourRoom-Mini (skip `rh=3`, `r=1.20`, `tr45`); validate **Push-T v3** next via `pusht10k_e2e.ipynb`.

### 2026-12-14 — Post-Fix FourRoom-Mini Null (`44.0%` vs. `40.0%`), Local Router Forensics, & Compute-Matched / Floor-Relief Sweep Configs
- **Completed Post-§11.2/§11.3 Paired Head-to-Head (`outputs/kaggle/fourroom/`):**
  - `fourroommini_6_nadijepa_l2` (**`44.0%`**, 22/50, `173.2 TFLOPs/ep`) vs. stride-3 `fourroommini_1b_varclip_s3_l2` (**`40.0%`**, 20/50, `153.3 TFLOPs/ep`): paired outcomes `both=11, NadiJEPA-only=11, control-only=9, neither=19` → **McNemar exact `p = 0.824`**, bootstrap 95% CI **`[-14, +22] pts`**. FourRoom-Mini is a planning-accuracy null; chasing 4 pts with more seeds is pointless (~2,400 tasks/arm needed for 80% power).
  - **Compute asymmetry identified:** NadiJEPA halved L2 calls (`19.0` vs. `38.0/ep`; L2 compute `94.8` vs. `125.6 TFLOPs/ep`) while improving GD action cosine (`0.659` vs. `0.584`), **but spent `2.83×` more on L1** (`78.4` vs. `27.7 TFLOPs/ep`) solely because `fourroom_nadijepa_l2.yaml` uses `level1.horizon=4` vs. `fourroom_varclip_s3_l2.yaml`'s `level1.horizon=3`.
- **Local Router Forensics (`scripts/probe_latents.py` on M4 Pro MPS, 40 val episodes):**
  - Extended `_compute_motion_alignment` + `_nadijepa_boundary_diagnostics` with `--device mps`, Mann-Whitney rank AUCs (`_rank_auc`), true Bayes lifts (`P(boundary | regime) / P(boundary)`), per-regime score means/medians, and `dt_floor_fraction` / `dt_mode` (`88` tests passing in `test_phase5_probe_and_notebook.py` + `test_routing_and_ratio_upgrades.py`).
  - **Findings:** `score_turn_vs_straight_auc = 0.6651` (`turn_score_mean=0.1273`, median `0.1106` vs. `straight_score_mean=0.0963`, median `0.0856`), `speed_score_spearman = +0.3671`, `TURN/STRAIGHT = 1.245×` vs. rate-matched random (`0.993 ± 0.043` across 20 draws at `min_dt=2, F≈0.348`). Thus selectivity is real (>5.8σ above chance), **but `tau = 0.0765` sits below the straight-motion median (`0.0856`)**, jamming **`72.8%` of chunks at `dt = 2`** (`mean_dt = 2.83`).
  - **Offline `threshold_multiplier` sweep on `router_s_cos_2`:** Because `calibrate_eval_thresholds` scales target rate (`target_f = r * f_base`), `r = 0.75` raises `tau_eval` to `0.0951` (> straight median `0.0856`), lifting `TURN/STRAIGHT` from `1.245×` → **`1.613×`** (`mean_dt = 3.64`, `dt_floor = 60.4%`) with zero retraining (`r = 0.50` → `1.946×`, `mean_dt = 5.16`).
- **Prepared Kaggle Sweep & Floor-Relief Configs (Hydra-compose verified):**
  - `h_jepa/config/eval/fourroom_varclip_s3_l2_rh2_h4.yaml` (`receding_horizon=2, L1_h=4`, ~19 L2 calls/ep)
  - `h_jepa/config/eval/fourroom_varclip_s3_l2_rh3_h4.yaml` (`receding_horizon=3, L1_h=4`, ~13 L2 calls/ep)
  - `h_jepa/config/eval/fourroom_nadijepa_l2_r075.yaml` (`threshold_multiplier=0.75`)
  - `h_jepa/config/eval/fourroom_nadijepa_l2_r120.yaml` (`threshold_multiplier=1.20`)
  - `h_jepa/config/train/fourroom_nadijepa_l2_tr45.yaml` (`target_ratio=4.5` floor-relief training arm)

### 2026-12-14 — Provisional Docs Pass, Streamlined 3-RQ Design, `CausalTransformerPredictor.attn_mask`, & GD `final_c` Fix (`e7c66cd`, `126 passed, 1 skipped`)
- **Audit Status & Docs Alignment:** Marked the pre-§11.2 FourRoom-Mini v3 `62.0%` (`47982c2`) result **pre-fix / provisional** across `RESULTS.md`, `AUDIT_AND_FIXES.md` (§11.10), `EXPERIMENT_LOG.md`, and `experiment_design.md`; fixed `H_L^max = max(horizon_L, H_cap)` in `nadiJEPA.md`; documented the FourRoom-Mini E2E `clip_start_stride=2` override, `min_chunk_dt=2` mechanical `dt1=0%`, and teleport boundary-rate sensitivity vs. literal immunity.
- **Streamlined 3-RQ Exploratory Experiment Design (`docs/experiment_design.md`):** Narrowed paper scope from 6 RQs / 12 arms (~28–32 runs) to **3 RQs** with a **Two-Tier Baseline Framing** (`1a` zero-training official anchor + `1b` matched fixed-stride control), **6 core training runs + 11 zero-training evals** (1 seed), executed in two phases: Phase A (`fourroom_mini` fast gate on Kaggle `T4 x2`) → Phase B (`fourroom_full` on Kaggle `T4 x2` + `pusht_full` on Colab `L4`/`A100`). Demoted `4b_uncalibrated_l2` and `3_no_dechunk_loss_l2` to optional appendix checks.
- **Code & Diagnostic Fixes (`e7c66cd`):**
  - `h_jepa/models/predictors/predictors.py`: Added optional `attn_mask=None` through `CausalTransformerPredictor`, `_CTTransformer`, `_CTConditionalBlock`, and `_CTAttention` (`is_causal=False` when masked), verified by `test_causal_transformer_predictor_attn_mask_and_padding_isolation`.
  - `scripts/probe_latents.py`: Moved `final_c` evaluation in `_gd_landscape_audit` after the optimization loop (`torch.no_grad()`) so `gd_final_mean` measures post-`opt.step()` cost, verified by `test_gd_landscape_audit_measures_final_c_after_last_opt_step`.
  - Full pytest suite: **`126 passed, 1 skipped`**.

### 2026-12-13 — Resolved Issue #2 (Post-Debounce Bisection Calibration, Slider `{0.75, 1.0, 1.20}`, & Targeted `1b_varclip_s3_l2` Control) (`115 passed, 1 skipped`)
- **Post-Debounce Exact Bisection (`h_jepa/models/dynamic_chunking.py`):**
  - Added shared `measure_post_debounce_rate`, `solve_post_debounce_tau`, `_pad_and_gather_2d_scores`, and `_stack_cached_2d_scores`.
  - Short-circuits to exact `torch.quantile(1 - target_rate)` when `min_chunk_dt <= 1` (e.g., Level 3); runs 16-step binary search over `clamp_range` measuring empirical rate over `t >= min_chunk_dt` (`t = 2..15` on `T1 = 16`, excluding deterministic cooldown slot `t = 1`) when `min_chunk_dt > 1`.
  - Wired into all 3 sites: `_update_tau_ema` (DDP 2D `(B_max, T_max)` padded `all_gather`, called unconditionally even on `T == 1` ranks), `calibrate_router_thresholds` (rank-0 2D gather + broadcast), and `calibrate_eval_thresholds` (exact `r == 1.0` identity; linear post-debounce scaling clamped below `1 / min_chunk_dt - 1e-3`).
- **Target Ratio, Slider & Selectivity Guardrail:**
  - Kept `target_ratio: 3.0` across all Push-T and FourRoom L2 configs (now landing cleanly at true post-debounce `mean_dt ≈ 3.0`).
  - Updated default slider sweep points from `{0.8, 1.0, 1.25}` → **`{0.75, 1.0, 1.20}`** (`mean_dt ∈ {4.0, 3.0, 2.5}`) and regenerated all 34 notebooks (`scripts/generate_notebooks.py --check` OK).
  - **X-Ray Selectivity Guardrail:** On the first post-fix `mean_dt = 3.0` run, verify event selectivity stays healthy (`TURN/STRAIGHT > 1.3×` on FourRoom, positive contact alignment on Push-T); `target_ratio = 3.5` is the fallback only if selectivity washes out.
- **Arm 1b Stride Policy & Targeted `1b_varclip_s3_l2` Scaffold:**
  - Kept `1b_varclip_l2` (`stride=2`) and `1b_varclip_l3` (`s2=s3=2`) unchanged as primary H-JEPA controls (no 12-arm matrix duplication).
  - Added targeted `stride=3` control configs (`{fourroom,pusht}_hjepa_varclip_s3_l2.yaml` + `{fourroom,pusht}_varclip_s3_l2.yaml` with `level1.horizon: 3`, `pre_decay_horizon: 3`) and registered `1b_varclip_s3_l2` in `ARM_SPECS` (outside `ARM_ORDER`) for isolated runs from `fourroom_mini_e2e.ipynb` / `pusht10k_e2e.ipynb`.
  - Added `extra_eval_overrides` and `eval_tag_suffix` to `ExperimentRunner` for clean zero-training FourRoom horizon-confound evals (`nadi_plan.h_cap=6 hierarchical_plan_config.level2.horizon=6`, `hierarchical_plan_config.level2.horizon=18/24`, `nadi_plan.every_step_replan=true`).
- **Active Runs Status:** Both Push-T runs (`1b_varclip_l2` and `6_nadijepa_l2`) were stopped on Kaggle so both launch together cleanly from this post-fix commit.

### 2026-12-13 — Full-Repo Audit Remediation (#1, #3 Option 3A, #4, #5, #6–#9) & Experiment Design Doc (`107 passed, 1 skipped`)
- **Fixed Bugs & Structural Issues (see `docs/AUDIT_AND_FIXES.md` §11):**
  - **#1 (High — Arm 4b):** `MomentumSurpriseRouter` (`h_jepa/models/dynamic_chunking.py`) now honors `calibrate_thresholds=false` and `use_split_temp_sigmoid=false` (`tau=0.5`, raw `p=s_cos`, EMA skipped), wired from `create_world_model` (`h_jepa/hjepa_utils.py`).
  - **#3 (High — Option 3A v3 Cleanup):** Because v3 `MomentumSurpriseRouter` intentionally detaches `y_hat`/`y_target` to prevent router hacking, skipped dead `compression_ratio_loss` DDP sync in `hjepa.py` (while still logging exact `boundary_rate_level{l}`), set `ratio_weight: 0.0` and `recalibrate_epoch: null` in all 4 NadiJEPA train configs, added `CosineRouter` `alpha_ratio <= 0` DDP guard in `hjepa_utils.py`, and reframed Arm 3 (`3_no_dechunk_loss_l2`) across `notebook_runner.py`, regenerated `10_ablation_no_dechunk_loss_l2.ipynb` notebooks, `docs/TRAINING_AND_EVAL.md`, and `docs/experiment_design.md`.
  - **#4 (High — Online `min_chunk_dt`):** `NadiHierarchicalSolver.step_online_cascade` (`h_jepa/nadi_solver.py`) now resets `cache.k_prev[1]` (`since_last = 0`) whenever `sched_fired` or `surprise_fired` opens a boundary, preventing OOD `dt=1` chunks on the next tick.
  - **#5 (High — Unchunked Eval Crash):** Removed stray `elif chunks and "eval_taus" in chunks[0]:` in the `eval.chunk_size=null` branch of `h_jepa/planning_eval.py`.
  - **#6–#9 (Medium/Structural):** Deterministic seeded `Subset` val permutation in `main_hjepa.py` (DDP-safe episode mixing), `L=3` `max_level1_frames: 16 -> 24` across all 4 L3 configs + generalized multi-level top-down AdaLN X-Ray rollout (`scripts/probe_latents.py`), upper `FusionEncoder` `proprio` propagation (`probe_latents.py`, `final_probing_decoding_eval.py`) + non-identity projector fail-loud check (`nadi_solver.py`), zero-`surp_loss` DDP touch on `router`+`outer_encoder`, `ProjectedEncoder` `_BatchNorm` `n_valid <= 1` guard (`jepa.py`), `action_cost_weight` arrival-cost parity (`nadi_solver.py`), and L3 `subgoal is None` skip guard (`nadi_solver.py`).
- **Open Item Remaining (#2 — Under Discussion):** `_update_tau_ema`, `calibrate_router_thresholds`, and `calibrate_eval_thresholds` take raw quantiles before `min_chunk_dt=2` debouncing (`target_ratio=3.0` → `mean_dt ≈ 4.0`), impacting `T1=16/24` L2 transition density, slider `r`, and FourRoom reach (`240` vs. Arm 1b `120` env steps). Full discussion context written to [`sketchs/issue2_context_for_gemini.md`](../sketchs/issue2_context_for_gemini.md).
- **Documentation & Verification:** Added [`docs/experiment_design.md`](experiment_design.md) covering all 12 arms and hypothesis table. All **`107` CPU/T4 pytest tests pass (`1 skipped`)** and `scripts/generate_notebooks.py --check` passes across all 34 notebooks.

### 2026-12-13 — Completed Training-Matched Arm 1b Control on FourRoom-Mini (`fourroommini_1b_varclip_l2`, Seed 42): `30.0%` vs. Pre-Fix NadiJEPA v3 `62.0%` (`+32.0 pts` / `2.07×`; Horizon Confound Remains)
- **Run Setup & Artifacts:** Kaggle `T4 x2`, `notebooks/kaggle/test/fourroom_mini_e2e.ipynb` (`ARM = "1b_varclip_l2"`), archived at `outputs/kaggle/fourroom/fourroommini_1b_varclip_l2_seed42_artifacts/` (finished `2026-12-12 18:00 UTC`). Training/data-matched to NadiJEPA v3: `250k` transitions, `T1 = 16`, `clip_start_stride = 2` (notebook override; YAML default `3`), `7` epochs (`6,503` optimizer steps, `4h 52m` train, `~41.5 min/ep`), `BatchNormRefreshCallback`, `RoPE`, and identical 50-task planning eval (`budget = 210`, `goal_offset = 60`, `L2_h = 12`, `receding_horizon = 1`, `L1/L2 num_samples = 100`, `n_steps = 90`). **Planning reach is not matched:** NadiJEPA's pre-fix `mean_H = 4.59 / 7.53` covers ~`240` env steps vs. Arm 1b's `1.95 / 6.61` ~`120`; see the pending horizon controls.
- **Training-Matched Head-to-Head (FourRoom-Mini, Seed 42, `6,503` Steps; planning reach confounded):**

  | Metric | Arm 1b: VarClip Control (`1b_varclip_l2`) | Arm 6: NadiJEPA v3 (`6_nadijepa_l2`, `47982c2`) | Delta (NadiJEPA v3 vs. Arm 1b) |
  | :--- | :---: | :---: | :---: |
  | **50-Task Planning Success** | **`30.0%` (`15 / 50`)** | **`62.0%` (`31 / 50`)** | **`+32.0 pts` (`2.07×`)** |
  | **Mean Steps (Success)** | `194.73` | **`185.68`** | **`-9.05` steps faster** |
  | **L2 Wakeups / Ep (`%` of 42 ticks)** | `38.0 / ep` (`90.5%`) | **`17.5 / ep` (`41.6%`, `76.0%` router)** | **`-53.9%` L2 calls** |
  | **L2 Planner Compute / Ep** | `132.67 TFLOPs` | **`84.49 TFLOPs`** | **`-36.3%` L2 compute** |
  | **L1 Planner Compute / Ep** | `13.39 TFLOPs` (`mean_H=1.95`) | `81.86 TFLOPs` (`mean_H=4.59`) | `+68.47` *(longer subgoal horizons)* |
  | **Total Planner Compute / Ep** | `146.06 TFLOPs` | `166.35 TFLOPs` | `+13.9%` *(nearly compute-matched)* |
  | **Eval Wall Time (`2× T4` sharded)** | `~108.4 min` (`216.8m` GPU-sum) | `~120.3 min` (`240.7m` GPU-sum) | Nearly identical |
  | **Val L1 / L2 Teacher-Forcing MSE** | `0.0394 / 0.0529` | **`0.0182`** `/ 0.0614` | **`2.16×` lower L1 val MSE** |
  | **Open-Loop Rollout NMSE (`h=1..20`)** | `0.2159` | **`0.1023`** | **`-52.6%` (`2.11×` lower error)** |
  | **Goal Monotonicity (`L1 / L2` $\rho$)** | `0.8800 / 0.9325` | **`0.9367`** `/ 0.9070` | **`+0.057` stronger L1** |
  | **GD Planned Cosine (`gt_planned`)** | `0.5957` (`gd_final=0.0562 < cost_gt=0.0841`) | **`0.7015`** (`gd_final=0.0547 < cost_gt=0.0781`) | **`+0.106`** |
  | **Ridge `xy R²` (`L1 pre / L1 post / L2 post`)** | `0.972 / 0.962 / 0.939` | `0.966 / 0.918 / 0.880` | Control has higher linear `xy R²`, yet scored lower in this pre-fix comparison |
  | **Distractor Filtering (`distractor0_xy R²`)** | `0.884 → 0.454 → -0.085` | **`0.896 → 0.145 → -1.451`** | **Stronger distractor invariance** |

- **7-Epoch Arm 1b Convergence Verification (`spt/runs/20261212/130741/dd8e9331370e/metrics.csv`):**
  - `BatchNormRefreshCallback` ran cleanly every epoch (`val d_std` locked at `1.01–1.07` L1 / `0.87–0.97` L2), `val_p1` dropped smoothly `0.2241 → 0.1541 → 0.0726 → 0.0516 → 0.0449 → 0.0404 → 0.0394`, `val_p2` `0.2312 → 0.2042 → 0.0963 → 0.0684 → 0.0595 → 0.0537 → 0.0529`, `val_erank = 14.9 / 12.1` (`fit_erank = 50.5 / 48.5`). Zero training bugs or collapse — the control is airtight.
- **Mechanistic Hypotheses for the `+32.0 pt` Gap (pending horizon controls):**
  1. **Adaptive temporal reach:** At `L2_h = 12`, fixed `stride = 2` covers at most `12 × 2 × 5 = 120` raw steps (short for FourRoom's `~185–195`-step cross-room closed-door detours), whereas pre-fix NadiJEPA v3 (`mean_dt = 3.98`, `mov_dt = 3.87`, `TURN/STRAIGHT = 1.77×`) reaches `~230+` raw steps with `53.9%` fewer L2 solves. This reach difference is itself the confound: the horizon controls (capped NadiJEPA, extended Arm 1b) are required to separate reach from routing quality.
  2. **2.1× better L1 dynamics (`val_p1: 0.0182` vs. `0.0394`, `NMSE: 0.102` vs. `0.216`):** Top-down AdaLN (`c_topdown`) + event-aligned macro-actions may stabilize multi-step Level-1 rollouts and improve GD action alignment (`cos: 0.702` vs. `0.596`); this is a candidate mechanism, not yet isolated from the horizon difference.
  3. **Decision on Arm 1a training:** Do **not** train original H-JEPA (`fourroom_hjepa_l2`) from scratch on `FourRoom-Mini` (Arm 1b is already the training-matched control, and official pretrained `1M` Arm 1a weights exist for eval-only anchoring; note `fourroom_l2.yaml` uses `receding_horizon=2, L2 num_samples=800` vs. our matched `receding_horizon=1, L2 num_samples=100`). Next focus: `pusht10k_e2e.ipynb` (NadiJEPA v3 vs. Arm 1b) to verify cross-domain generality.

### 2026-12-12 — Completed FourRoom-Mini v3 Run (`fourroommini_6_nadijepa_l2`, Seed 42, Commit `47982c2`) — Pre-Fix / Provisional: `62.0%` Success, `9/9 [OK]`
- **Run Setup:** Kaggle `T4 x2`, `notebooks/kaggle/test/fourroom_mini_e2e.ipynb`, `DATASET_MODE = "fourroom_mini"` (`250k` transitions), `T1 = 16`, `stride = 2` (notebook `clip_start_stride=2` override; YAML default `3`), `7` epochs (`6,503` optimizer steps, `929` steps/ep, `~46.5 min/ep`, `~5.4h` total train, flat `5.2 GiB` VRAM), followed by 50-task sharded planning eval (`~120.3 min` wall / `240.7 min` summed across 2 GPUs) and 40-episode Latent X-Ray. **Pre-fix caveat:** this run predates §11.2 post-debounce calibration (`mean_dt = 3.984` vs. target `3.0`) and §11.3 (`ratio_weight=0.15`, `recalibrate_epoch=1`); the post-fix rerun is pending, and the artifact is not in the repo.
- **v2 vs. v3 Head-to-Head (Identical Dataset, Seed, Epochs & Steps):**

  | Metric | FourRoom-Mini v2 (`1db2940`) | FourRoom-Mini v3 (`47982c2`) | Delta |
  | :--- | :---: | :---: | :---: |
  | **50-Task Planning Success** | `24.0%` (`12 / 50`) | **`62.0%` (`31 / 50`)** | **`+38.0 pts` (`2.58×`)** |
  | **Mean Steps (Success)** | `187.7` | `185.68` | `-2.0` |
  | **Total Planner Compute / Ep** | `399.50 TFLOPs` | **`166.35 TFLOPs`** | **`-58.4%` (`2.4×` cheaper)** |
  | **Level-2 Compute / Ep** | `353.95 TFLOPs` | **`84.49 TFLOPs`** | **`-76.1%` (`4.2×` cheaper)** |
  | **Level-1 Compute / Ep** | `45.55 TFLOPs` (`42.0/ep`) | `81.86 TFLOPs` (`42.0/ep`) | `+79.7%` *(longer L1 subgoal chunks)* |
  | **L2 Wakeup Rate (Calls / Ep)** | `95.8%` (`40.2 / ep`) | **`41.6%` (`17.5 / ep`)** | **`-56.5%` calls** |
  | **L2 Wakeup Driver (`router` vs `sched`)** | `98.1%` `sched` | **`76.0%` `router`** (`626/824`; pure `sched` `16.6%`) | Router-led |
  | **X-Ray `dt=1` Fraction / `mean_dt`** | `80.1%` / `1.63` | **`0.0%` / `3.98`** (`mov_dt = 3.87`) | Degeneracy gone |
  | **Motion Selectivity (`TURN / STRAIGHT`)** | Anti-aligned (`< 1.0×`) | **`1.77×`** (`F(turn)=0.389` vs `F(str)=0.219`, `F(pau)=0.085`) | Semantic |
  | **Open-Loop Rollout NMSE (`h=1..20`)** | `0.130` | **`0.1023`** | **`-21.3%`** |
  | **Ridge `xy R²` (`L1 pre / L1 post / L2 post`)** | `0.942 / 0.917 / 0.844` | **`0.966 / 0.918 / 0.880`** | Stronger L2 |
  | **GD Planned Cosine (`gt_planned`)** | `0.597` | **`0.7015`** (`gd_final=0.0547 < cost_gt=0.0781`) | **`+0.105`** |
  | **Automated Health Checks** | Multiple warnings | **`9 / 9 [OK]`** | Clean |

- **7-Epoch Training Curve (`spt/runs/20261212/040643/e0be25e0d9df/metrics.csv`):**
  - `BatchNormRefreshCallback` completely eliminated Ep 1–6 BN eval drift (`d_std` stayed locked at `1.00–1.02` every epoch):
    - Ep 1: `tr_loss=2.6784, val_loss=13.1055, val_p1=0.2474, val_p2=0.3858, erank=12.7, d_std=1.02, surp2=0.179, dec2=0.163, F_l2=0.201, clen=4.10, tau2=0.236`
    - Ep 2: `tr_loss=1.6915, val_loss=15.3772, val_p1=0.0830, val_p2=0.2121, erank=12.2, d_std=1.01, surp2=0.068, dec2=0.094, F_l2=0.181, clen=4.18, tau2=0.146`
    - Ep 3: `tr_loss=1.2772, val_loss=15.3346, val_p1=0.0390, val_p2=0.1004, erank=11.1, d_std=1.00, surp2=0.043, dec2=0.068, F_l2=0.191, clen=4.03, tau2=0.109`
    - Ep 4: `tr_loss=1.1728, val_loss=14.6614, val_p1=0.0285, val_p2=0.0739, erank=11.2, d_std=1.00, surp2=0.039, dec2=0.068, F_l2=0.186, clen=3.99, tau2=0.101`
    - Ep 5: `tr_loss=1.1600, val_loss=14.5050, val_p1=0.0223, val_p2=0.0676, erank=11.2, d_std=1.00, surp2=0.038, dec2=0.069, F_l2=0.182, clen=4.12, tau2=0.098`
    - Ep 6: `tr_loss=1.0684, val_loss=14.3471, val_p1=0.0190, val_p2=0.0618, erank=11.2, d_std=1.00, surp2=0.038, dec2=0.070, F_l2=0.178, clen=4.15, tau2=0.096`
    - Ep 7: `tr_loss=1.0861, val_loss=14.2361, val_p1=0.0182, val_p2=0.0614, erank=11.2, d_std=1.00, surp2=0.038, dec2=0.069, F_l2=0.182, clen=4.10, tau2=0.095`
- **Detailed Wakeup & X-Ray Notes:**
  - L2 `wake_reasons` (`874` total = `50` init + `824` post-init): `router: 558`, `sched: 137`, `surprise: 60`, `router+sched: 43`, `router+surprise: 25`, `sched+surprise: 1`.
  - Chunk length distribution (`dt_2_to_5 = 85.5%`: `dt=2: 426, 3: 119, 4: 54, 5: 34`; `dt_ge_10 = 7.7%`; `pause_chunks mean_dt = 6.50`; `speed_score_spearman = +0.391`; `distractor0_xy R²: 0.8957 → 0.1446 → -1.4510`; `goal_monotonicity = 0.9367 / 0.9070`; `distractor_teleport_immunity = 0.290 vs 0.226`).
  - Note on `L1` compute (`45.55 → 81.86 TFLOPs/ep`): because L2 chunks are now `~4×` longer (`mean_dt = 3.98` vs `1.63`), L1 plans slightly longer subgoal horizons (`mean_H = 4.59`) to reach each L2 waypoint — a direct, expected consequence of true temporal abstraction that is more than paid for by L2's `4.2×` compute reduction.

### 2026-12-12 — Kaggle E2E Test Suite, Pre-Run Audit, `LayerNorm` Collapse Diagnosis & `BatchNormRefreshCallback` (`ca14d7b`..`47982c2`)
- **Live Kaggle Catch — `LayerNorm(2048)` Step-0 Collapse → Fixed with `BatchNorm1d` + `BatchNormRefreshCallback` (`47982c2`):**
  - **What happened:** First Kaggle `fourroom_mini_e2e.ipynb` run with `norm: layernorm` immediately collapsed (`step 49–349`: `erank = 1.3 → 1.6`, `pred1 = 0.025 → 0.002`, `loss = 12.97 → 18.22`). Live `summary.json` polling caught this in 10 minutes instead of 5 hours.
  - **CPU reproduction (FourRoom-like static-background clips):** Untrained ViT `[CLS]` tokens are >99% collinear across the batch without cross-batch mean subtraction:
    - `norm=layernorm`: Step 0 `er1 = 2.11, b_std = 0.0136` → Step 7 `er1 = 1.49, b_std = 0.0033` (collapsed).
    - `norm=none`: Step 0 `er1 = 2.11, b_std = 0.0074` → Step 14 `er1 = 1.43, b_std = 0.0014` (collapsed).
    - `norm=layernorm + sadl_supply_loss (w=1.0)`: Step 14 `er1 = 1.68, b_std = 0.0034` (still collapsed); `w=5.0` crawled to `er1 = 5.89` while pushing `pred1` up (`0.0569 → 0.1123`).
    - `norm=batchnorm` (H-JEPA default): Step 0 `er1 = 21.93, b_std = 0.3400` → Step 7 `er1 = 19.89, b_std = 0.3916` (healthy from Step 0).
  - **Fix (`47982c2`):** Reverted all 8 Arm 1b & Arm 6 train configs to `projector.norm: batchnorm` and added side-effect-free, DDP-synced cumulative `refresh_batchnorm_stats()` + `BatchNormRefreshCallback` (`h_jepa/utils.py`, `h_jepa/main_hjepa.py`, `n_valid == 1` BN guard in `h_jepa/models/jepa.py`) running on `on_validation_start` and inside `RouterThresholdCalibrationCallback` (fixing Ep 0–5 `eval()` drift immediately on CPU: `er1: 3.03 → 19.77`, `p1: 0.0652 → 0.0311`, without `SyncBatchNorm` `K_2=1` deadlock risk).
  - **Live Kaggle Verification (Post-`47982c2`, `fourroom_mini_e2e.ipynb`):** Immediate recovery from Step 49–249:
    - `step=49`: `loss=9.430, pred1=0.219, erank=53.7, F2=0.00, clen=16.0, tau2=0.662`
    - `step=99`: `loss=5.087, pred1=0.399, pred2=0.210, surp2=0.104, dec2=0.073, erank=13.4, F2=0.11, clen=3.0, tau2=0.508`
    - `step=149`: `loss=4.242, pred1=0.315, pred2=0.256, surp2=0.120, dec2=0.114, erank=17.6, F2=0.12, clen=4.0, tau2=0.427`
    - `step=199`: `loss=4.311, pred1=0.381, pred2=0.331, surp2=0.193, dec2=0.143, erank=16.6, F2=0.19, clen=3.4, tau2=0.386`
    - `step=249`: `loss=3.798, pred1=0.299, pred2=0.341, surp2=0.154, dec2=0.138, erank=19.5, F2=0.17, clen=3.9, tau2=0.346`, flat VRAM `5.2 GiB`.
- **v2 FourRoom-Mini Compute Forensics (`planning_compute.json`):** Confirmed **`353.95 / 399.50 TFLOPs/ep` (`88.6%`)** came from Level 2 alone (`40.2` calls/ep × `8.800 TFLOPs/call`, `mean_H = 9.93`, `mean_iters = 48.4`, `95.8%` wakeup rate vs. Level 1's `42.0` calls/ep × `1.084 = 45.55 TFLOPs/ep`). With v3 reducing L2 wakeups ~3× (`~12–14` calls/ep), projected FourRoom compute drops to `~130–165 TFLOPs/ep` (`~85–105` at `level2.num_samples=50`) and Push-T to `~70–90 TFLOPs/ep`.
- **All-in-One Kaggle Test Suite (`ca14d7b`, `a576be1`, `1ed2c03`, `f21dc3d`):** Added `notebooks/kaggle/test/fourroom_mini_e2e.ipynb` (`fourroom_mini`, `TOTAL_TRANSITIONS = None` → `250k` default, `stride=2`, `7 ep`) and `notebooks/kaggle/test/pusht10k_e2e.ipynb` (`Hanifanrn/pusht-10k`, `10,000` episodes / `1.25M` transitions, `7.76 GB` `.zst` pre-augmented with `block_ori`, `stride=3`, `3 ep` = `~8.3k` steps, ~8–8.5h total including 50-task eval + 40-ep X-Ray + zip). Both run `ExperimentRunner(platform="kaggle", mode="full", ...)` (`Train → Eval → X-Ray → Zip` in 10 cells, `MAX_SESSION_MINUTES = None`) and output a single lean `*_artifacts.zip` into `/kaggle/working/`. Added `DATASET_MODE = "pusht10k"` (with SHA-256 verification before `unzstd --rm`) and `total_transitions` support to `ExperimentRunner` (`data.dataset.total_transitions` on FourRoom, `+data.dataset.total_transitions` on Push-T, with `_n{N}` checkpoint isolation).
- **Pre-Run Validation & Audit Fixes (`f22802f`):** Verified all `100` pytest tests (`99 passed, 1 skipped`), Hydra train/eval composition across `fourroom`/`pusht` arms, headless `swm/PushT-v1` EGL reset, `Hanifanrn/pusht-5k` sizes (`9.770 GB` train + `0.016 GB` val), and v3 `MomentumSurpriseRouter` / `LayerNorm(2048)` / `k_prev` wiring. Caught and fixed two real issues:
  1. **Live 30s scalar polling (`scripts/notebook_runner.py`):** Added `parse_training_summary_json()` to merge live `spt/runs/**/summary.json` metrics into the 30s polling line (since `RegistryLogger` buffers `metrics.csv`), fixed `tau2` key lookup (`fit/router_tau_2` / `validate/router_tau_2`), and added v3 `surp2` (`fit/surp_loss_level2`).
  2. **`pusht5k` interactive re-run SHA-256 guard (`scripts/data/download_dataset.py`):** Wrote `.pusht5k_sha256_verified` after initial checksum verification so re-running Cell 5 after `add_block_ori` modifies `pusht_expert_{train,val}.h5` in-place no longer raises a false `SHA-256 mismatch`.

### 2026-12-11 — NadiJEPA v3 Fixes & Zero-GPU Real-FourRoom Verification (`ca1d99a`, `d853e59`, `d4befb2`)
- **Motivation:** Before spending more GPU hours after the FourRoom-Mini v2 forensic audit, we proved on CPU that `CosineRouter` (`cos(q_t, k_{t-1})`) is structurally biased against continuous-control merging (`F(STRAIGHT)=0.69`, `F(PAUSE)=0.06`, `TURN/STRAIGHT=0.80×`, `COLLIDE/STRAIGHT=0.51×`) and that adding an anti-burst penalty only turns it into a blind fixed-period metronome (`TURN/STRAIGHT=0.50–0.75×`).
- **Diagnostic Upgrade (`ca1d99a`):** Added scale-invariant `motion_alignment` (`F(moving/pause/straight/turn/stop_start)`, `turn_over_straight_ratio`, `moving_chunks`, `speed_score_spearman`) and `dt1_fraction` / `dt_2_to_5_fraction` / `dt_ge_10_fraction` to `scripts/probe_latents.py`, plus `router_motion_l2` automatic health flags (`WARNING` on `dt1 > 65%` or anti-aligned `sel < 1.0×`) in `scripts/notebook_runner.py`.
- **v3 Core Fixes (`d853e59`, `d4befb2`):**
  1. **`LayerNorm(2048)` MLP projector** (`h_jepa/models/module.py` + all 8 VarClip & NadiJEPA train configs): eliminates `BatchNorm1d` train/eval running-stats explosion while keeping the final linear output unconstrained for `SIGReg`.
  2. **Angular `MomentumSurpriseRouter` + causal `min_chunk_dt=2`** (`h_jepa/models/dynamic_chunking.py`, `hjepa.py`, `hjepa_utils.py`): predicts `y_hat_t = pred(h_{t-1})` without `a_{t-1}` (supervised by `surp_loss_level{l}`, `surprise_weight: 0.5`), routes on linear angular distance $\sin(\theta/2) = \sqrt{0.5(1-\cos)} \in [0,1]$ (preventing quadratic `0.005` floor collapse), enforces causal `min_chunk_dt=2` (`dt=1 = 0%`), and updates `tau` via DDP-synced EMA quantiles (`target_ratio: 3.0`, `threshold_clamp: [0.01, 0.90]`). Bit-for-bit parallel vs. online `step()` parity verified.
  3. **4-DOF `CausalSegmentActionPooler` (`final_ln: false` + `pre_out_ln`):** Real-FourRoom stress testing revealed `LayerNorm(4)` projected 4D macro-actions onto a 2-DOF sphere $S^2$, crippling `ScalarDurationHead` (`R² = +0.527 → +0.975`, MAE `0.63 → 0.16`) and `P^(2)` NMSE (`0.1203 → 0.0874`). Replacing post-output `LayerNorm(4)` with pre-output `LayerNorm(d_model)` restores all 4 DOF while staying $O(1)$-bounded for GD planning.
  4. **Planner `sched_fired` floor/slack & wakeup telemetry (`h_jepa/nadi_solver.py`):** Respects `max(min_sched_steps, router.min_chunk_dt, tau_plan + sched_slack)` (`min_sched_steps: 2`, `sched_slack: 1` in all 4 NadiJEPA eval configs) and logs `wake_reason` (`router` / `sched` / `surprise` / `init` / `every_step` / `horizon_decay`) in `planning_compute.json`.
- **Zero-GPU Real-FourRoom Verification:**
  - Jointly trained state-MLP `HJEPA` L=2 (`embed_dim=64`, 350 steps) on `180` real `swm/FourRoomDistractors-v0` trajectories (`50% expert action_noise=1.0 + 50% explore`, `frameskip=5`): NadiJEPA v3 converged cleanly (`tau=0.0920`, `F=0.173`, `mov_dt=3.40`, `dt1=0%`, `TURN/STRAIGHT=2.27×`, `dur R²=+0.731`).
  - Real 8-task closed-loop cross-room showdown (`eval_budget=180`, `H_2=10`, `num_samples=24`, `AdamW(lr=0.1)`): **NadiJEPA v3 solved `50.0%` (4/8, mean dist `28.2px`, `L2=15.4` calls/ep = `43.9%` wakeups, `router:75 / sched:32 / surprise:29`, `768s`)** vs. **Fixed-Stride `stride=2` `0.0%` (0/8, mean dist `95.7px`, `L2=32.0` calls/ep = `88.9%` wakeups, `1080s`)**.
  - Full test suite: **`99 passed, 1 skipped`**, `generate_notebooks.py --check` passed.

### 2026-12-11 — FourRoom-Mini Support, Live CSV Polling Fix & FourRoom-Mini v2 Forensic Audit (`e8c756c`, `70272ef`, `1db2940`)
- **Infra (`e8c756c`, `70272ef`, `1db2940`):** Added `DATASET_MODE = "fourroom_mini"` (`250k` transitions, isolated `fourroommini_*` checkpoints) across `download_dataset.py`, `notebook_runner.py`, and all 20 Kaggle notebooks; fixed `parse_training_metrics_csv()` to read `spt/runs/**/metrics.csv` and `_step`/`_epoch` suffixes from `spt.Manager`'s `RegistryLogger`.
- **Completed Empirical Run (`fourroommini_6_nadijepa_l2`, Seed 42, 7 ep = `6,503` steps, `stride=2`, `5.4h` Kaggle `T4 x2`):**
  - **Planning Eval (`50` tasks, `218.6 min` on 2× T4):** **`24.0%` (12/50)**, `steps_to_success = 187.7`, **`399.50 TFLOPs/ep`** (`L1: 45.55`, `L2: 353.95`, `L2` woke up on **`98.1%`** = `2,061/2,100` ticks).
  - **Latent X-Ray (40 val ep):** Strong world model (`L1 pre/post xy R² = 0.942 / 0.917`, `L2 post xy R² = 0.844`, `distractor0_xy R² = 0.683 → 0.096 → -1.006`, `open_loop_nmse = 0.130`, `goal_mono = 0.928 / 0.922`, `distractor_teleport_immunity = 0.601 vs 0.586`).
  - **Forensic Root Causes Uncovered:**
    1. `dt_histogram` (`1,852` chunks) was severely bimodal despite `F = 0.523 / 0.588`: **`80.1%` (`1,483`) had `dt = 1`** alongside `21` stall chunks (`dt = 10..40`, `35×` more than i.i.d. random) — proving `CosineRouter` fires on motion and merges on standstills.
    2. `metrics.csv` exposed live **`BatchNorm1d(2048)` eval-mode explosion** across Epochs 1–6 (`val_p1 = 732.6 → 903.6 → 327.0 → 285.9 → 15.3 → 9.75 → 0.0206`, `d_std = 28.3 → 31.8 → 1.00`, `val_erank = 1.3 → 13.2`, and `20.6×` train/val `SIGReg` mismatch even at Ep 7), which caused `[recal_epoch1]` to slam `tau` onto the `0.25` floor.
    3. `sched_fired` (`elapsed >= max(1, tau_plan)`) with `tau_plan = 1` overrode the router on `98.1%` of ticks.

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
