# NadiJEPA Benchmark Results

> **Living scoreboard** comparing **NadiJEPA** against **Fixed-Stride Variable-Clip Control (Arm 1b)**, **Official H-JEPA / LeWM Baselines (Arm 1a)**, and **Component Ablations (Arms 2–5)** on **Push-T** (`goal_offset_75_val.pt`, 50 tasks) and **FourRoom Distractors** (`fourroom_tp35_cross2_goal75_n50_d1.pt`, 50 tasks).
>
> All reproduced runs use the locked [uv.lock](../uv.lock) environment (`torch==2.7.1`, `gymnasium==1.2.3`, `pymunk==7.4.0`, `pygame==2.6.1`, `opencv-python-headless==5.1.0.95`, `transformers==5.25.1`). See [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) for chronological history and [AUDIT_AND_FIXES.md](AUDIT_AND_FIXES.md) for forensic notes.

---

## 1. Push-T — Main Planning & Compute Comparison (50 Fixed Tasks, `goal_offset=75`, `budget=90`)

| Notebook | Arm / Model | Setting / Status | Seeds | Train Steps | Success Rate (%) | Mean Steps (Success) | Planner Compute (TFLOPs / Ep) | L2 Wakeup Rate | Eval Time / Seed (GPU) |
| :---: | :--- | :--- | :---: | ---: | :---: | :---: | :---: | :---: | :---: |
| — | **Paper Ref: Flat LeWM (L=1)** | H-JEPA Fig. 6 (`arXiv:2610.06805`) | 42–44 | ~120k | `40.0 ± 2.3` | — | `< 100` | — | — |
| — | **Paper Ref: H-JEPA (L=2)** | H-JEPA Fig. 6 (`arXiv:2610.06805`) | 42–44 | ~120k | `45.3 ± 1.3` | — | `< 100` | Fixed `70%` | — |
| — | **Paper Ref: H-JEPA (L=3)** | H-JEPA Fig. 6 (`arXiv:2610.06805`) | 42–44 | ~120k | `17.3 ± 3.5` | — | `< 100` | — | — |
| `04` | **Arm 1a: Official H-JEPA (L=2)** | Official pretrained ckpt (FP32) | **42–44** | 119,628 | **`34.7 ± 2.7`** | `74.36` | **`39.0`** | Fixed `70.0%` (7/10) | `36.1m` (`T4`) |
| `07` | **Arm 1a: Official H-JEPA (L=3)** | Official pretrained ckpt (FP32) | 42–44 | — | *TBD* | *TBD* | *TBD* | — | *TBD* |
| `12` | **Arm 1a: Official Flat LeWM (L=1)** | Official pretrained ckpt (FP32) | 42–44 | — | *TBD* | *TBD* | *TBD* | N/A | *TBD* |
| `03` | **Arm 1b: VarClip Control (L=2)** | Fixed `s=2` + varclip + RoPE | 42–44 | — | *TBD* | *TBD* | *TBD* | — | *TBD* |
| `01` | **Arm 6: NadiJEPA (L=2) — v1 *(pre-fix)*** | `T1=32, s=5`, 9 ep *(router sat. bug)* | **42** | 27,864 | **`10.0`** (5/50) | `84.40` | `605.3` *(L1: 14.0, L2: 591.3)* | `89.6%` (806/900) | `216.1m` (`L4`) |
| `01` | **Arm 6: NadiJEPA (L=2) — v2 *(post-fix)*** | Non-sat. `p_ratio` + `T1=16` + `L2=100` | 42–44 | — | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `02` | **Arm 5: Every-Step Replan (L=2)** | Eval-only on `01` v2 ckpt | 42–44 | 0 | *TBD* | *TBD* | *TBD* | `100%` | *TBD* |
| `05` | **Arm 6: NadiJEPA (L=3) — v2** | 3-level recursive DC | 42–44 | — | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `06` | **Arm 1b: VarClip Control (L=3)** | Fixed `s2=s3=2` + varclip + RoPE | 42–44 | — | *TBD* | *TBD* | *TBD* | — | *TBD* |

### 1.1 Push-T Per-Seed Breakdown (`outputs/pusht/`)

| Model | Seed | Success Rate | Solved / 50 | Mean Steps (Success) | Eval Time | TFLOPs / Ep | Solved Task Indices |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `pusht_hjepa_l2` (Official `04`) | **42** | `32.0%` | 16 / 50 | `73.19` | `37.1m` (`T4`) | `38.7` | `[3, 4, 8, 9, 10, 13, 14, 15, 22, 23, 25, 29, 33, 37, 41, 42]` |
| `pusht_hjepa_l2` (Official `04`) | **43** | `32.0%` | 16 / 50 | `73.19` | `36.2m` (`T4`) | `39.9` | `[4, 9, 10, 14, 24, 25, 26, 29, 33, 34, 36, 37, 41, 42, 47, 48]` |
| `pusht_hjepa_l2` (Official `04`) | **44** | `40.0%` | 20 / 50 | `76.70` | `35.1m` (`T4`) | `38.5` | `[1, 3, 7, 9, 10, 15, 19, 25, 26, 28, 29, 31, 33, 34, 36, 37, 44, 47, 48, 49]` |
| `pushtfull_6_nadijepa_l2` (v1 `01`) | **42** | `10.0%` | 5 / 50 | `84.40` | `216.1m` (`L4`) | `605.3` | `[13, 24, 37, 41, 48]` *(3 overlap with H-JEPA seed 42)* |

---

## 2. Push-T — Offline Latent X-Ray, Probing & Router Diagnostics (`pusht_expert_val.h5`)

### 2.1 Rollout, Goal Monotonicity, GD Landscape & Linear State Probes (`40 episodes` unless noted)

| Run | Seed | Rollout NMSE ($h=1..20$) | Goal Mono (L1 / L2 $\rho$) | GD `cost_gt` / `gd_final` (`ratio`) | GD Cosine (`gt_planned`) | `hit_max_iters` | `L1 pre` (`ag / bk / ori` $R^2$) | `L1 post` (`ag / bk / ori` $R^2$) | `L2 post` (`ag / bk / ori` $R^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Official H-JEPA L=2** | 42 | `0.783` | `0.570 / 0.595` | `0.074 / 0.131` (`1.78×`) | `0.758` | `1.5%` | `0.886 / 0.580 / +0.630` | `0.795 / +0.260 / -0.239` | `0.834 / +0.134 / -0.355` |
| **Official H-JEPA L=2** | 43 | `0.640` | `0.565 / 0.580` | `0.052 / 0.092` (`1.78×`) | `0.768` | `2.5%` | — | `0.502 / +0.332 / -0.170` | — |
| **Official H-JEPA L=2** | 44 | `0.691` | `0.556 / 0.582` | `0.066 / 0.129` (`1.95×`) | `0.741` | `2.4%` | — | `0.550 / +0.391 / -0.589` | — |
| **Official H-JEPA Mean** | 42–44 | **`0.705`** | **`0.564 / 0.586`** | `0.064 / 0.117` (`1.83×`) | **`0.756`** | `2.1%` | — | `0.616 / +0.328 / -0.333` | — |
| **NadiJEPA L=2 v1 Ep 3** *(16 ep)* | 42 | `0.831` | `0.472 / —` | `0.140 / 0.057` (`0.40×`) | `0.505` | `7.8%` | `0.734 / 0.472 / -2.806` | `0.126 / -0.203 / -4.395` | `-0.009 / -0.890 / -6.289` |
| **NadiJEPA L=2 v1 Ep 6** *(16 ep)* | 42 | `0.765` | `0.528 / —` | `0.063 / 0.069` (`1.08×`) | `0.706` | `3.8%` | `0.709 / 0.417 / -3.148` | `0.223 / -0.519 / -6.141` | `0.120 / -1.543 / -9.655` |
| **NadiJEPA L=2 v1 Ep 9** *(40 ep)* | 42 | **`0.774`** | `0.505 / 0.439` | `0.051 / 0.068` (`1.34×`) | `0.720` | `9.9%` | `0.850 / 0.481 / -1.244` | `0.513 / -0.547 / -4.732` | `0.394 / -0.338 / -3.271` |

### 2.2 NadiJEPA L=2 v1 Router Trajectory & Top-Down AdaLN Verification (`seed42`)

| Checkpoint | `tau` | Val `F_l2` | X-Ray `F_l2` | `mean_dt` (`std`) | `s_cos` Quantiles `[10, 25, 50, 75, 90]%` | Contact Alignment (`onset / bg`) | `erank` (`L1 / L2`) | `||W_adaln||` / `||W_in||` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Epoch 1** | `0.150` | — | `0.701` *(8 ep)* | `1.39` | `[0.033, 0.109, 0.657, 0.864, 0.913]` | — | — | `3.38 / 1.88` |
| **Epoch 3** | `0.150` | `0.736` | `0.702` *(16 ep)* | `1.41` (`1.09`) | `[0.007, 0.023, 0.905, 0.971, 0.987]` | `0.649 / 0.714` | `35.5 / 31.2` | `4.79 / 2.46` |
| **Epoch 6** | `0.150` | `0.803` | `0.751` *(16 ep)* | `1.34` (`0.92`) | `[0.007, 0.492, 0.986, 0.994, 0.997]` | `0.753 / 0.746` | `40.2 / 35.4` | `5.78 / 2.70` |
| **Epoch 9** | `0.150` | `0.835` | `0.774` *(40 ep)* | `1.29` (`0.84`) | `[0.010, 0.907, 0.988, 0.996, 0.997]` | **`0.790 / 0.767`** | **`41.3 / 36.2`** | `5.98 / 2.74` |

**Direct Conditioning Ablation on Trained NadiJEPA L=2 v1 Epoch-9 Checkpoint (Validation L1 Teacher-Forced MSE):**
- **`a1 + zero_proj_adaln(c_topdown)` (full):** **`0.0128`** *(RMS ratio `||c_td|| / ||a1|| = 0.634`)*
- **`a1` only (`c_topdown = 0`):** **`0.0265`** *(2.07× worse without top-down AdaLN)*
- **`c_topdown` only (`a1 = 0`):** `0.1668`
- **Zero conditioning:** `0.1658`

---

## 3. Push-T — Component Ablations & Inference Threshold Slider Sweeps (L=2)

| Notebook | Ablation / Sweep | Status | Seed | Success Rate (%) | TFLOPs / Ep | Router `F_l2` | `mean_dt` | Rollout NMSE |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `08` | **Arm 4b: Uncalibrated Fixed `tau=0.5`** | Pending (post-fix) | 42 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `09` | **Arm 2: No Top-Down AdaLN** | Pending (post-fix) | 42 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `10` | **Arm 3: No `L_dechunk` Loss (`dechunk_weight=0`)** | Pending (post-fix) | 42 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `11` | **Arm 4: Pointwise-Only Upper Input (`no H_chk`)** | Pending (post-fix) | 42 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `01` | **Slider Sweep `r = 0.8`** (`THRESHOLD_MULTIPLIER=0.8`) | Pending (v2 ckpt) | 42 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `01` | **Slider Sweep `r = 1.0`** (`THRESHOLD_MULTIPLIER=1.0`) | Pending (v2 ckpt) | 42 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `01` | **Slider Sweep `r = 1.25`** (`THRESHOLD_MULTIPLIER=1.25`) | Pending (v2 ckpt) | 42 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

---

## 4. FourRoom Distractors — Main Planning & Compute Comparison (Kaggle `T4 x2`, 50 Fixed Tasks)

| Notebook | Arm / Model | Setting / Status | Seeds | Success Rate (%) | Planner Compute (TFLOPs / Ep) | Router `F` / `mean_dt` | Distractor Teleport Immunity |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| — | **Paper Ref: Flat LeWM (L=1)** | H-JEPA Fig. 6 (`arXiv:2610.06805`) | 42–44 | `40.7 ± 6.8` | — | N/A | — |
| — | **Paper Ref: H-JEPA (L=2)** | H-JEPA Fig. 6 (`arXiv:2610.06805`) | 42–44 | `81.3 ± 6.7` | — | Fixed `0.50 / 2.00` | — |
| — | **Paper Ref: H-JEPA (L=3)** | H-JEPA Fig. 6 (`arXiv:2610.06805`) | 42–44 | `96.0 ± 1.1` | — | Fixed `0.50 / 2.00` | — |
| `eval/04` | **Arm 1a: Official H-JEPA (L=2)** | Official pretrained ckpt | 42–44 | *TBD* | *TBD* | Fixed `0.50 / 2.00` | — |
| `eval/07` | **Arm 1a: Official H-JEPA (L=3)** | Official pretrained ckpt | 42–44 | *TBD* | *TBD* | Fixed `0.50 / 2.00` | — |
| `eval/12` | **Arm 1a: Official Flat LeWM (L=1)** | Official pretrained ckpt | 42–44 | *TBD* | *TBD* | N/A | — |
| `03` | **Arm 1b: VarClip Control (L=2)** | Pending (post-fix, Kaggle `T4 x2`) | 42–44 | *TBD* | *TBD* | Fixed `0.50 / 2.00` | — |
| `01` | **Arm 6: NadiJEPA (L=2) — v2** | Pending (post-fix, Kaggle `T4 x2`) | 42–44 | *TBD* | *TBD* | *TBD* | *TBD* |
| `eval/02` | **Arm 5: Every-Step Replan (L=2)** | Eval-only on `01` v2 ckpt | 42–44 | *TBD* | *TBD* | *TBD* | — |
| `06` | **Arm 1b: VarClip Control (L=3)** | Pending (post-fix) | 42–44 | *TBD* | *TBD* | Fixed `0.50 / 2.00` | — |
| `05` | **Arm 6: NadiJEPA (L=3) — v2** | Pending (post-fix) | 42–44 | *TBD* | *TBD* | *TBD* | *TBD* |

---

## 5. Simulator & Environment Verification Benchmarks

### 5.1 Push-T Physics & Rendering Parity (`pusht_expert_val.h5`, 20 Episodes × 75-Step Expert Replay)

| Dependency Stack | GT Expert Replay Success | 75-Step Final Pos Error (`< 20 px`) | 75-Step Final Angle Error (`< 0.349 rad`) | Frame-0 Pixel MAE | Live vs. Saved ViT Cosine (`L1 / L2`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Locked (`pymunk 7.4.0`, `cv2 5.1.0`, `pygame 2.6.1`)** | **`20 / 20` (`100.0%`)** | `0.122 px` | `0.0014 rad` | `0.380` | `0.9980 / 0.9983` |
| **Older (`pymunk 7.2.0`, `cv2 4.11.0`, `pygame 2.6.1`)** | **`20 / 20` (`100.0%`)** | `0.060 px` | `0.0003 rad` | `0.369` | — |

### 5.2 Measured Cloud Runtime Speeds (`GLOBAL_BATCH_SIZE = 128`, Push-T `pusht_full`)

| Runtime | Config | Precision | Step Time | Peak VRAM | Measured 1-Epoch Time | Total 9-Epoch Train | 50-Task Eval |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Colab `1× L4` (24 GB)** | NadiJEPA L=2 (`T1=32, s=5`) | `bf16-mixed` | `~2.7 s/step` | `6.5 / 23.0 GiB` | `2.45–2.92h` (3,096 steps) | `~24.1h` | `216.1m` *(v1 pre-fix)* |
| **Colab `1× T4` (15 GB)** | NadiJEPA L=2 (`T1=32, s=5`) | `16-mixed` | `~5.2 s/step` | `6.2 / 15.3 GiB` | `~4.5–5.0h` (3,096 steps) | `~45–62h` | `36.1m` *(Official H-JEPA FP32)* |
