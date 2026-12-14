# NadiJEPA Benchmark Results

> **Living scoreboard** comparing **NadiJEPA** against **Fixed-Stride Variable-Clip Control (Arm 1b)**, **Official H-JEPA / LeWM Baselines (Arm 1a)**, and **Component Ablations (Arms 2–5)** on **Push-T** (`goal_offset_75_val.pt`, 50 tasks) and **FourRoom Distractors** (`fourroom_tp35_cross2_goal75_n50_d1.pt`, 50 tasks).
>
> All reproduced runs use the locked [uv.lock](../uv.lock) environment (`torch==2.7.1`, `gymnasium==1.2.3`, `pymunk==7.4.0`, `pygame==2.6.1`, `opencv-python-headless==5.1.0.95`, `transformers==5.25.1`). See [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) for chronological history and [AUDIT_AND_FIXES.md](AUDIT_AND_FIXES.md) for forensic notes.
>
> **Status (2026-12-14) — Post-§11.2/§11.3 FourRoom-Mini Head-to-Head (`44.0%` vs. `40.0%`) is a statistical null; pre-fix v3 `62.0%` remains provisional.** The completed post-fix NadiJEPA L=2 (`44.0%`, `22/50`) and stride-3 VarClip control (`40.0%`, `20/50`) runs under `outputs/kaggle/fourroom/` show no detectable success-rate difference (McNemar exact `p = 0.824`, bootstrap 95% CI `[-14, +22] pts`), and NadiJEPA's total compute is slightly higher (`173.2` vs. `153.3 TFLOPs/ep`) primarily because `level1.horizon` differs (`4` vs. `3`). Local router forensics show the router is genuinely turn-selective (`AUC = 0.665`; `T/S = 1.245` vs. rate-matched random `0.993 ± 0.043`), but `tau = 0.0765` sits below the straight-motion score median (`0.0856`), saturating the `dt = 2` cooldown floor (`72.8%`). Meanwhile, the earlier v3 `62.0%` (`47982c2`, `mean_dt = 3.984`) remains pre-fix / horizon-confounded, and the v2 archive lives under `outputs/archive_v1_v2/`. Completed `eval_extended` sweeps (`r=0.75`: `36.0%` / `167.3 TF/ep`; `VarClip s=3 rh=2`: `26.0%` / `81.9 TF/ep` with halved L1+L2 calls) close FourRoom-Mini; next step is Push-T v3 validation. See §4.4 and [AUDIT_AND_FIXES.md](AUDIT_AND_FIXES.md) §11.12.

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
| `01` | **Arm 6: NadiJEPA (L=2) — v3 *(ready)*** | `BN+refresh` + angular `MomentumSurprise` + `min_dt=2` + 4-DOF pooler | 42–44 | — | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `02` | **Arm 5: Every-Step Replan (L=2)** | Eval-only on `01` v3 ckpt | 42–44 | 0 | *TBD* | *TBD* | *TBD* | `100%` | *TBD* |
| `05` | **Arm 6: NadiJEPA (L=3) — v3** | 3-level recursive DC | 42–44 | — | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `06` | **Arm 1b: VarClip Control (L=3)** | Fixed `s2=s3=2` + varclip + RoPE | 42–44 | — | *TBD* | *TBD* | *TBD* | — | *TBD* |

### 1.1 Push-T Per-Seed Breakdown (`outputs/pusht/`)

| Model | Seed | Success Rate | Solved / 50 | Mean Steps (Success) | Eval Time | TFLOPs / Ep | Solved Task Indices |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `pusht_hjepa_l2` (Official `04`) | **42** | `32.0%` | 16 / 50 | `73.19` | `37.1m` (`T4`) | `38.7` | `[3, 4, 8, 9, 10, 13, 14, 15, 22, 23, 25, 29, 33, 37, 41, 42]` |
| `pusht_hjepa_l2` (Official `04`) | **43** | `32.0%` | 16 / 50 | `73.19` | `36.2m` (`T4`) | `39.9` | `[4, 9, 10, 14, 24, 25, 26, 29, 33, 34, 36, 37, 41, 42, 47, 48]` |
| `pusht_hjepa_l2` (Official `04`) | **44** | `40.0%` | 20 / 50 | `76.70` | `35.1m` (`T4`) | `38.5` | `[1, 3, 7, 9, 10, 15, 19, 25, 26, 28, 29, 31, 33, 34, 36, 37, 44, 47, 48, 49]` |
| `pushtfull_6_nadijepa_l2` (v1 `01`) | **42** | `10.0%` | 5 / 50 | `84.40` | `216.1m` (`L4`) | `605.3` | `[13, 24, 37, 41, 48]` *(3 overlap with H-JEPA seed 42)* |

### 1.2 Push-T 10k Kaggle E2E Pilot (`pusht10k_e2e.ipynb`, 3 Epochs / `8,295` Steps, `T4 x2` `16-mixed`, Seed 42)

| Model (`T1=16, clip_start_stride=3`) | Success Rate | Mean Steps (Succ) | Total Compute (`TFLOPs/ep`) | L1 (`Calls`, `mean_H`, `TF/ep`) | L2 (`Calls / Wake%`, `mean_H`, `TF/ep`) | `val_p1` / `val_p2` | Open-Loop NMSE | Goal Mono ($\rho$ L1/L2) | GD Cosine | `L1 post` (`ag / bk / ori` $R^2$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Arm 1b Stride-3 (`1b_varclip_s3_l2`)** | `0.0%` (0/50) | — | `81.60` | `18.0`, `2.83`, `8.86` | `15.0 / 83.3%`, `4.80`, `72.74` | `0.0465 / 0.1219` | `0.6986` | `0.492 / 0.488` | `0.490` | `0.769 / 0.342 / -1.961` |
| **Arm 6 NadiJEPA v3 (`6_nadijepa_l2`)** | **`6.0%`** (3/50: `[9, 13, 26]`) | `87.00` | **`55.92`** (`-31.5%`) | `18.0`, `4.52`, `21.77` | **`7.9 / 43.8%`**, `4.44`, **`34.15`** (`-53.1%`) | **`0.0307 / 0.0898`** | **`0.6122`** | **`0.573 / 0.530`** | **`0.727`** | **`0.852 / 0.614 / -0.536`** |

*(NadiJEPA v3 `pusht10k` router telemetry: `tau2 = 0.0883`, `F_l2 = 0.388`, `mean_dt = 2.50`, `dt1 = 0.0%`, `dt_2_to_5 = 94.9%`, `dt >= 10 = 0.0%`, `contact_alignment` `onset = 0.440` vs `background = 0.351` [`1.25×`], `90.4%` post-init L2 wakeups router-driven, `erank = 43.2`, `d_std = 0.95`. Both runs trained only 3 epochs / `8,295` steps [~18% of the 9-epoch `pusht_full` schedule].)*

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
| `01` | **Slider Sweep `r = 0.75`** (`THRESHOLD_MULTIPLIER=0.75`, `mean_dt ≈ 4.0`) | Pending (v3 post-fix) | 42 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `01` | **Slider Sweep `r = 1.0`** (`THRESHOLD_MULTIPLIER=1.0`, `mean_dt ≈ 3.0`) | Pending (v3 post-fix) | 42 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |
| `01` | **Slider Sweep `r = 1.20`** (`THRESHOLD_MULTIPLIER=1.20`, `mean_dt ≈ 2.5`) | Pending (v3 post-fix) | 42 | *TBD* | *TBD* | *TBD* | *TBD* | *TBD* |

---

## 4. FourRoom Distractors — Main Planning & Compute Comparison (Kaggle `T4 x2`, 50 Fixed Tasks)

| Notebook | Arm / Model | Setting / Status | Seeds | Success Rate (%) | Planner Compute (TFLOPs / Ep) | Router `F` / `mean_dt` | Distractor Teleport Rate (teleport / background) |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| — | **Paper Ref: Flat LeWM (L=1)** | H-JEPA Fig. 6 (`arXiv:2610.06805`) | 42–44 | `40.7 ± 6.8` | — | N/A | — |
| — | **Paper Ref: H-JEPA (L=2)** | H-JEPA Fig. 6 (`arXiv:2610.06805`) | 42–44 | `81.3 ± 6.7` | — | Fixed `0.50 / 2.00` | — |
| — | **Paper Ref: H-JEPA (L=3)** | H-JEPA Fig. 6 (`arXiv:2610.06805`) | 42–44 | `96.0 ± 1.1` | — | Fixed `0.50 / 2.00` | — |
| `eval/04` | **Arm 1a: Official H-JEPA (L=2)** | Official pretrained ckpt | 42–44 | *TBD* | *TBD* | Fixed `0.50 / 2.00` | — |
| `eval/07` | **Arm 1a: Official H-JEPA (L=3)** | Official pretrained ckpt | 42–44 | *TBD* | *TBD* | Fixed `0.50 / 2.00` | — |
| `eval/12` | **Arm 1a: Official Flat LeWM (L=1)** | Official pretrained ckpt | 42–44 | *TBD* | *TBD* | N/A | — |
| `test` | **Arm 1b: VarClip Control s=2 (L=2) *(FourRoom-Mini 250k)*** | `T1=16, s=2`, 7 ep (`6,503` steps, v3 `BN+refresh`, `RoPE`, `rh=1, L1_h=2, L2 ns=100`; `outputs/archive_v1_v2/`) | **42** | **`30.0`** (15/50) | **`146.06`** *(L1: `42.0×0.319=13.4`, L2: `38.0×3.491=132.7`; `90.5%` L2 wake)* | Fixed `0.50 / 2.00` | — |
| `test` | **Arm 1b: VarClip Control s=3 (L=2) *(FourRoom-Mini 250k)*** | `T1=16, s=2` *(E2E)*, eval `s2=3`, 7 ep (`6,503` steps, `rh=1, L1_h=3, L2 ns=100`; `outputs/kaggle/fourroom/`) | **42** | **`40.0`** (20/50) | **`153.35`** *(L1: `42.0×0.660=27.7`, L2: `38.0×3.306=125.6`; `90.5%` L2 wake)* | Fixed `0.333 / 3.00` | — |
| `eval` | **Arm 1b: VarClip s=3 `rh=2, L1_h=4`** | Eval-only on above ckpt (`receding_horizon=2, L1_h=4`, throttles L1+L2 to 22/19 calls) | **42** | **`26.0`** (13/50) | **`81.89`** *(L1: `22.0×1.085=23.9`, L2: `19.0×3.054=58.0`)* | Fixed `0.333 / 3.00` | — |
| `03` | **Arm 1b: VarClip Control (L=2) *(FourRoom-Full 1M)*** | Pending (v3 `BN+refresh`, Kaggle `T4 x2`) | 42–44 | *TBD* | *TBD* | Fixed `0.50 / 2.00` | — |
| `01` | **Arm 6: NadiJEPA (L=2) — v2 *(FourRoom-Mini 250k)*** | `T1=16, s=2`, 7 ep (`6,503` steps, `CosineRouter` + `BN`; `outputs/archive_v1_v2/`) | **42** | **`24.0`** (12/50) | `399.5` *(L1: `42.0×1.084=45.6`, L2: `40.2×8.800=354.0`; `95.8%` L2 wake)* | `0.588 / 1.63` *(`80.1% dt=1`, `tau=0.25`)* | `0.601 vs 0.586` *(mild sensitivity)* |
| `test` | **Arm 6: NadiJEPA (L=2) — v3 *(FourRoom-Mini 250k, pre-fix, provisional)*** | `T1=16, s=2` *(notebook `clip_start_stride=2` override; YAML default `3`)*, 7 ep (`6,503` steps, `BN+refresh` + `MomentumSurprise` + `min_dt=2` + 4-DOF + `sched_slack=1`; pre-§11.2 calibration, `mean_dt=3.98`, `ratio_weight=0.15`, `recalibrate_epoch=1`) | **42** | **`62.0`** (31/50) | **`166.35`** *(L1: `42.0×1.949=81.9`, L2: `17.5×4.833=84.5`; `41.6%` L2 wake, `76.0%` router)* | **`0.234 / 3.98`** *(`0.0% dt=1`, `sel=1.77×`, `mov_dt=3.87`, `tau=0.095`)* | `0.290 vs 0.226` *(mild sensitivity, not immunity)* |
| `test` | **Arm 6: NadiJEPA (L=2) — v3 post-fix *(FourRoom-Mini 250k)*** | Current `main` (post-§11.2/§11.3: post-debounce `tau`, `ratio_weight=0.0`, `recalibrate_epoch=null`, `L1_h=4`; `outputs/kaggle/fourroom/`) | **42** | **`44.0`** (22/50) | **`173.21`** *(L1: `42.0×1.868=78.4`, L2: `19.0×4.983=94.8`; `45.3%` L2 wake)* | **`0.348 / 2.83`** *(`0.0% dt=1`, `72.8% dt=2` floor, `sel=1.245×`, `AUC=0.665`, `tau=0.0765`)* | `0.439 vs 0.330` *(mild sensitivity)* |
| `eval` | **Arm 6: NadiJEPA `r=0.75` (`L1_h=4`)** | Eval-only on above ckpt (`threshold_multiplier=0.75`, `eval_tau=0.0918`) | **42** | **`36.0`** (18/50) | **`167.29`** *(L1: `42.0×2.458=103.2`, L2: `17.1×3.755=64.1`; `40.6%` L2 wake)* | `eval_tau=0.0918` *(base X-Ray `0.348 / 2.83`)* | — |
| `eval` | **Arm 6 v3 (pre-fix ckpt) — capped-horizon control** | Zero-training eval: `nadi_plan.h_cap=6` + `hierarchical_plan_config.level2.horizon=6` (`~120` env-step reach) | 42 | *TBD (pending)* | *TBD* | *TBD* | *TBD* |
| `eval` | **Arm 1b — extended-horizon control** | Zero-training eval: `hierarchical_plan_config.level2.horizon=24` (`~240` env-step reach) | 42 | *TBD (pending)* | *TBD* | Fixed `0.50 / 2.00` | *TBD* |
| `01` | **Arm 6: NadiJEPA (L=2) — v3 *(FourRoom-Full 1M)*** | Pending (`BN+refresh` + angular `MomentumSurprise` + `min_dt=2` + 4-DOF pooler + `sched_slack=1`) | 42–44 | *TBD* | *TBD* | *TBD* | *TBD* |
| `eval/02` | **Arm 5: Every-Step Replan (L=2)** | Eval-only on `01` v3 ckpt | 42–44 | *TBD* | *TBD* | *TBD* | — |
| `06` | **Arm 1b: VarClip Control (L=3)** | Pending (v3 `BN+refresh`) | 42–44 | *TBD* | *TBD* | Fixed `0.50 / 2.00` | — |
| `05` | **Arm 6: NadiJEPA (L=3) — v3** | Pending (v3) | 42–44 | *TBD* | *TBD* | *TBD* | *TBD* |

### 4.1 FourRoom-Mini v2 Latent X-Ray (`fourroommini_6_nadijepa_l2`, Seed 42, 40 Val Ep)
- **State Probing & Abstraction:** `L1 pre_proj xy R² = 0.942`, `L1 post_proj xy R² = 0.917`, `L2 post_proj xy R² = 0.844`; selective distractor filtering drops `distractor0_xy R²` from `0.683` (`L1 pre`) → `0.096` (`L1 post`) → `-1.006` (`L2 post`).
- **Rollout & Monotonicity:** `open_loop_nmse = 0.130` (`h=1..20`), `goal_monotonicity` Spearman $\rho = 0.928$ (L1) / `0.922` (L2), `gd_landscape_audit`: `gd_final = 0.045 < cost_gt = 0.076`, `cos = 0.597`.
- **Root-Cause Failure Signals:** `80.1%` (`1,483 / 1,852`) of L2 chunks had `dt = 1` alongside `21` stall chunks (`dt = 10..40`); `BatchNorm1d` eval drift caused `val_p1 = 732 → 903 → 0.021` (Ep 1–7) and `20.6×` val SIGReg mismatch; `sched_fired` woke L2 on `98.1%` of ticks (`steps_to_success = 187.7`).

### 4.2 FourRoom-Mini v3 Head-to-Head (`6_nadijepa_l2` vs. Training-Matched `1b_varclip_l2`, Seed 42) — **Pre-Fix, Provisional**

> **Status — pre-fix, provisional.** This comparison uses the pre-§11.2 checkpoint (`47982c2`, `mean_dt = 3.984`, `ratio_weight=0.15`, `recalibrate_epoch=1`). The current `main` configs use post-debounce `solve_post_debounce_tau`, `ratio_weight=0.0`, and `recalibrate_epoch=null`, and have **not** yet produced a `62%` result in this repo. The training/data setup is matched, but the **planning horizon is not**: at `L2_h=12`, NadiJEPA's `mean_H = 4.59` (L1) / `7.53` (L2) reaches roughly `240` raw env steps, while Arm 1b's `1.95 / 6.61` reaches roughly `120`. Zero-training horizon controls (`h_cap=6` + `level2.horizon=6` on NadiJEPA; `level2.horizon=24` on Arm 1b) are scaffolded but **pending**. Until those controls and the post-fix rerun land, the `+32.0 pts` gap is provisional evidence, not an unconfounded dynamic-chunking gain. Historical numbers are retained unchanged below.
- **Training-Matched Setup (`250k` transitions, `7` ep / `6,503` steps, `T1=16, s=2` notebook override (YAML default `3`), `BN+refresh`, `RoPE`, `rh=1, L1=L2 ns=100, L2_h=12`, 50 fixed tasks):**
  - **In the pre-fix comparison, NadiJEPA v3 (`6_nadijepa_l2`, `47982c2`) scored `+32.0 pts` over Arm 1b (`1b_varclip_l2`, `add22b7`) (`62.0%` [31/50] vs. `30.0%` [15/50], `2.07×`), with `-53.9%` fewer L2 planning calls (`17.5` vs. `38.0/ep`), `-36.3%` lower L2 compute (`84.49` vs. `132.67 TFLOPs/ep`), `2.11×` lower open-loop rollout NMSE (`0.1023` vs. `0.2159`), `2.16×` lower L1 validation MSE (`0.0182` vs. `0.0394`), and stronger distractor filtering (`L1 post distractor0_xy R²: 0.145` vs. `0.454`, `L2 post: -1.451` vs. `-0.085`). Treat the success/compute deltas as provisional until the horizon controls above are run.**
  - **Arm 1b VarClip Control Details (`outputs/kaggle/fourroom/fourroommini_1b_varclip_l2_seed42_artifacts`):**
    - **Planning Eval (`50` tasks, `~108.4 min` wall / `216.8 min` GPU-sum across `2× T4`):** **`30.0%` (15/50)**, `steps_to_success_success_only = 194.73`, solved indices `[0, 1, 3, 6, 9, 10, 15, 21, 23, 32, 38, 44, 45, 46, 47]`.
    - **Planner Compute (`planning_compute.json`, `4,000` records):** **Total `146.06 TFLOPs/ep`** — **L1:** `2,100` calls (`42.0/ep`), `0.319 TFLOPs/call`, `mean_H = 1.95`, `mean_iters = 36.6`, `13.39 TFLOPs/ep`; **L2:** `1,900` calls (`38.0/ep`, `90.5%` wakeup rate), `3.491 TFLOPs/call`, `mean_H = 6.61`, `mean_iters = 38.3`, `132.67 TFLOPs/ep`.
    - **Offline Latent X-Ray (`probe_xray_n50.json`, 40 Val Ep):** `L1 pre_proj xy R² = 0.9718` (`distractor0_xy = 0.8836`) → `L1 post_proj xy R² = 0.9622` (`distractor0_xy = 0.4535`) → `L2 post_proj xy R² = 0.9390` (`distractor0_xy = -0.0854`, `min_distractor_dist = -0.3412`); `open_loop_nmse = 0.2159` (`h=1..20`); `goal_monotonicity` Spearman $\rho = 0.8800$ (`pearson_r = 0.8533`, L1) / `0.9325` (`pearson_r = 0.9106`, L2); `gd_landscape_audit` (`n=8`): `cost_gt = 0.0841`, `gd_final = 0.0562`, `init_grad_norm = 0.1816`, `gt_planned_cosine = 0.5957`, `hit_max_iters = 3.13%`.
    - **7-Epoch Convergence (`4h 52m`, `~41.5 min/ep`, `6,503` steps, `BatchNormRefreshCallback`):** Clean, zero-collapse convergence (`val_p1: 0.2241 → 0.0394`, `val_p2: 0.2312 → 0.0529`, `val_erank = 14.9 / 12.1`, `fit_erank = 50.5 / 48.5`, `val d_std = 1.02 / 0.97`), confirming Arm 1b is a healthy, well-converged baseline (with slightly higher linear `xy R²` than NadiJEPA, yet scoring `-32.0 pts` lower in this comparison; fixed-stride horizon reach is the leading hypothesis, pending the horizon controls above).
  - **NadiJEPA v3 Details (`fourroommini_6_nadijepa_l2`, Seed 42, Commit `47982c2`, pre-fix/provisional):**
- **Planning Eval (`50` tasks, `~120.3 min` wall / `240.7 min` summed across `2× T4`):** **`62.0%` (31/50)** (`+38.0 pts` / `2.58×` vs. v2 `24.0%`), `steps_to_success_success_only = 185.68` (budget `210`), `eval_taus.level2 = 0.095175`, **`9 / 9 [OK]`** automated health checks.
- **Planner Compute & Wakeup Telemetry (`planning_compute.json`, `2,974` records):**
  - **Total: `166.35 TFLOPs/ep`** (`-58.4%` / `2.4×` cheaper vs. v2 `399.50 TFLOPs/ep`).
  - **Level 1:** `2,100` calls (`42.0/ep`), `1.949 TFLOPs/call`, `mean_H = 4.59`, `mean_iters = 44.2`, **`81.86 TFLOPs/ep`** (`153.4 min` sum wall).
  - **Level 2:** `874` calls (**`17.5/ep`**, **`41.6%`** wakeup rate vs. v2 `40.2/ep` / `95.8%`), `4.833 TFLOPs/call`, `mean_H = 7.53`, `mean_iters = 43.9`, **`84.49 TFLOPs/ep`** (`-76.1%` / `4.2×` cheaper vs. v2 `353.95`; `83.9 min` sum wall).
  - **L2 `wake_reasons`:** `init: 50`, `router: 558`, `sched: 137`, `router+sched: 43`, `router+surprise: 25`, `surprise: 60`, `sched+surprise: 1` → **`router` participated in `626 / 824 = 76.0%`** of post-init L2 wakeups (pure `router`: `67.7%`; pure `sched`: `16.6%` vs. v2's `98.1%`).
- **Offline Latent X-Ray (`probe_xray_n50.json`, 40 Val Ep):**
  - **State Probing & Distractor Abstraction:** `L1 pre_proj xy R² = 0.9656` (`distractor0_xy = 0.8957`) → `L1 post_proj xy R² = 0.9184` (`distractor0_xy = 0.1446`) → `L2 post_proj xy R² = 0.8804` (`distractor0_xy = -1.4510`, `min_distractor_dist = -1.3431`).
  - **Rollout, Monotonicity & GD Landscape:** `open_loop_nmse = 0.1023` (`h=1..20`, `-21%` vs. v2 `0.130`); `goal_monotonicity` Spearman $\rho = 0.9367$ (`pearson_r = 0.8824`, L1) / `0.9070` (`pearson_r = 0.8502`, L2); `gd_landscape_audit` (`n=8`): `cost_gt = 0.0781`, `gd_final = 0.0547`, `init_grad_norm = 0.2517`, `gt_planned_cosine = 0.7015` (vs. v2 `0.597`), `hit_max_iters = 8.88%`.
  - **Boundaries & Motion Alignment:** `tau = 0.0952`, `F = 0.2342`, `mean_chunk_dt = 3.984` (`std = 5.037`, `min = 2`, `max = 75`), **`dt1_fraction = 0.0%`** (vs. v2 `80.1%`), `dt_2_to_5 = 85.5%` (`dt=2: 426, 3: 119, 4: 54, 5: 34`), `dt_ge_10 = 7.7%`; `F(moving) = 0.255` (`2,771`), `F(pause) = 0.085` (`389`, `3.01×` moving/pause), `F(turn) = 0.389` (`671`) vs. `F(straight) = 0.219` (`1,939`) → **`turn_over_straight_ratio = 1.77×`**, `F(stop_start) = 0.141` (`248`), `speed_score_spearman = +0.391`; `moving_chunks` (`n=708`): **`mean_dt = 3.87`** (`dt1 = 0.0%`, `dt_2_to_5 = 86.6%`, `dt_ge_10 = 7.1%`); `pause_chunks` (`n=32`): `mean_dt = 6.50`; distractor teleport boundary rate `0.290` (`396`) vs. `0.226` (`2,764`) *(mild sensitivity, not immunity)*. Note `dt1_fraction = 0.0%` is mechanically enforced by `min_chunk_dt=2`, not an emergent router property; and `mean_chunk_dt = 3.984` predates the §11.2 post-debounce calibration (post-fix target `≈3.0`).
- **7-Epoch Convergence (`BatchNormRefreshCallback`, `6,503` steps, `~46.5 min/ep`, flat `5.2 GiB` VRAM):** `val_p1` dropped monotonically from **`0.2474 → 0.0830 → 0.0390 → 0.0285 → 0.0223 → 0.0190 → 0.0182`** (vs. v2's BN explosion `732 → 903 → 0.021`), `val_p2` `0.3858 → 0.0614`, `d_std` stayed locked at **`1.02 → 1.00`**, `erank = 12.7 → 11.2`, `surp2 = 0.179 → 0.038`, `dec2 = 0.163 → 0.069`, `F_l2 = 0.201 → 0.182`, `clen = 4.10`, `tau2 = 0.236 → 0.095`.

### 4.3 Zero-GPU Real-FourRoom v3 Verification (`swm/FourRoomDistractors-v0`, State-MLP Backbone, 8 Cross-Room Tasks, `H_2=10`)

| Model (`embed_dim=64`, 350 steps, `50/50 expert+explore`) | Cross-Room Success | Mean Final Dist | L2 Calls / Ep (`Wakeup %`) | Wall Time (CPU) | Router / Motion X-Ray |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Fixed-Stride H-JEPA (`stride=2`)** | `0.0%` (0/8) | `95.7 px` | `32.0` (`88.9%`) | `1080.2 s` | Fixed `F=0.50, dt=2.0` |
| **NadiJEPA v3 (`MomentumSurprise` + 4-DOF Pooler)** | **`50.0%` (4/8)** | **`28.2 px`** | **`15.4` (`43.9%`)** | **`768.2 s`** | **`[OK]`** `F=0.173`, `mov_dt=3.40`, `dt1=0%`, `sel=2.27×`, `tau=0.092`, `dur R²=+0.731` |

*(Wakeup breakdown for NadiJEPA v3: `router = 75 (55%)`, `sched = 32 (24%)`, `surprise = 29 (21%)`. At matched `H_2 = 10`, NadiJEPA's `mean_dt = 3.40` reaches `170` raw steps vs. Fixed-Stride's `100` raw steps at less than half the L2 replanning calls.)*

### 4.4 Post-§11.2/§11.3 FourRoom-Mini Head-to-Head (`6_nadijepa_l2` vs. `1b_varclip_s3_l2`, Seed 42), Budget/Rate Sweeps & Local Forensics

> **Verdict (2026-12-14):** Treat FourRoom-Mini as a **null result on both planning accuracy and net compute efficiency**. At matched `42` L1 calls/ep, NadiJEPA (`44.0%`, `173.2 TFLOPs/ep`, `393.7 TF/success`) is statistically indistinguishable from stride-3 VarClip (`40.0%`, `153.3 TFLOPs/ep`, `383.4 TF/success`; McNemar `p = 0.824`, 95% CI `[-14, +22] pts`). Furthermore, the completed `eval_extended` sweeps show: (1) `VarClip rh=2` (`26.0%`, `81.9 TFLOPs/ep`, `315.0 TF/success`) throttled **both L1 and L2** (`22` L1 calls/ep, 10-step open-loop blocks) rather than isolating L2 wakeups; (2) `NadiJEPA r=0.75` (`36.0%`, `167.3 TFLOPs/ep`, `464.7 TF/success`) raised `eval_tau` (`0.0765 → 0.0918`), **but shifted compute into longer-horizon L1 planning** (`L1 mean_h 4.43 → 5.11`, `L1 TFLOPs 78.4 → 103.2`) while `sched`+`surprise` kept L2 calls at `17.1/ep`. Skip further FourRoom-Mini sweeps (`rh=3`, `r=1.20`, `tr45`) and validate **Push-T v3** next (`pusht10k_e2e.ipynb`).

- **Paired 50-Task Outcomes (`outputs/kaggle/fourroom/`):**
  - `NadiJEPA r=1.00` (22/50) vs. `VarClip s=3 rh=1` (20/50): `both=11, NadiJEPA-only=11, control_s3-only=9, neither=19` → **McNemar `p = 0.824`**, 95% CI `[-14, +22] pts`.
  - `NadiJEPA r=1.00` (22/50) vs. `VarClip s=3 rh=2` (13/50): `both=6, A_only=16, B_only=7, neither=21` → **McNemar `p = 0.093`**, 95% CI `[+0, +36] pts` *(note: `2×` total compute & `42` vs `22` L1 calls/ep)*.
  - `NadiJEPA r=0.75` (18/50) vs. `NadiJEPA r=1.00` (22/50): `both=13, A_only=5, B_only=9, neither=23` → **McNemar `p = 0.424`**, 95% CI `[-22, +6] pts`.
  - `NadiJEPA r=0.75` (18/50) vs. `VarClip s=3 rh=2` (13/50): `both=5, A_only=13, B_only=8, neither=24` → **McNemar `p = 0.383`**, 95% CI `[-8, +28] pts`.
- **Compute & `level1.horizon` Decomposition across All 4 Runs (`planning_compute.json`):**

  | Metric | `VarClip s=3 rh=2` (`L1_h=4`) | `VarClip s=3 rh=1` (`L1_h=3`) | `NadiJEPA r=0.75` (`L1_h=4`) | `NadiJEPA r=1.00` (`L1_h=4`) |
  | :--- | :---: | :---: | :---: | :---: |
  | **50-Task Planning Success** | `26.0%` (`13 / 50`) | `40.0%` (`20 / 50`) | `36.0%` (`18 / 50`) | **`44.0%`** (`22 / 50`) |
  | **Mean Steps (Success)** | `196.1` | `189.3` | **`181.7`** | `191.5` |
  | **L2 Calls / Ep (`mean_H`)** | `19.0` (`6.37`) | `38.0` (`6.61`) | **`17.1`** (`6.76`) | `19.0` (`8.19`) |
  | **L1 Calls / Ep (`mean_H`)** | `22.0` (`3.73`) | `42.0` (`2.88`) | `42.0` (`5.11`) | `42.0` (`4.43`) |
  | **L1 / L2 / Total TFLOPs/ep** | `23.9 / 58.0 /` **`81.9`** | `27.7 / 125.6 /` **`153.3`** | `103.2 / 64.1 / 167.3` | `78.4 / 94.8 / 173.2` |
  | **TFLOPs / Success** | **`315.0`** | `383.4` | `464.7` | `393.7` |
  | **L2 Wake Reasons** | Fixed (`rh=2`) | Fixed (`rh=1`) | `router: 564, sched: 91, surp: 83, combo: 65, init: 50` | `router: 687, sched: 68, surp: 74, combo: 72, init: 50` |
  | **X-Ray (`L1/L2 xy R²`, `NMSE`, `GD cos`)** | `0.960 / 0.956`, `0.141`, `0.584` | `0.960 / 0.956`, `0.141`, `0.584` | `0.937 / 0.900`, `0.139`, **`0.659`** | `0.937 / 0.900`, `0.139`, **`0.659`** |

- **Local Router Forensics (`scripts/probe_latents.py` on M4 Pro MPS, 40 episodes of `fourroom_tp35_d1_val.h5`):**
  - **Genuine turn selectivity:** `score_turn_vs_straight_auc = 0.6651` (`turn_score_mean = 0.1273`, median `0.1106` vs. `straight_score_mean = 0.0963`, median `0.0856`), `speed_score_spearman = +0.3671`, `score_pause_vs_moving_auc = 0.3026` (`pause_score_mean = 0.0765`, median `0.0679` vs. `moving_score_mean = 0.1038`, median `0.0920`), `score_stop_start_vs_straight_auc = 0.3962`.
  - **Bayes lift (`P(boundary | regime) / P(boundary)`, random = 1.0):** `turn_lift = 1.171`, `straight_lift = 0.941`, `stop_start_lift = 0.817`, `moving_lift = 1.065`, `pause_lift = 0.539`.
  - **Rate-matched random control (20 draws, `min_chunk_dt=2`, `F ≈ 0.348`):** random `TURN/STRAIGHT = 0.993 ± 0.043` vs. NadiJEPA **`1.245`** (`>5.8σ` above chance); random `dt_floor_fraction = 53.5%` vs. NadiJEPA **`72.8%`** (`dt=2: 791`, `dt=3: 121`, `dt<=3: 84.0%`, `mean_dt = 2.83`).
  - **Root cause of floor saturation:** `tau = 0.0765` sits **below** `straight_score_median = 0.0856` and `moving_score_median = 0.0920`, so normal straight frames fire immediately once the 2-frame cooldown clears.
  - **Offline `threshold_multiplier` (`r`) sweep on `router_s_cos_2` (`solve_post_debounce_tau`, `min_dt=2`):**
    - `r = 0.50` (`tau=0.1152`): `F=0.172`, `mean_dt=5.16`, `dt_floor=47.2%`, **`TURN/STRAIGHT = 1.946×`**, `turn_lift=1.565`
    - **`r = 0.75`** (`tau=0.0951`): `F=0.258`, `mean_dt=3.64`, `dt_floor=60.4%`, **`TURN/STRAIGHT = 1.613×`**, `turn_lift=1.394`
    - `r = 1.00` (`tau=0.0765`): `F=0.344`, `mean_dt=2.83`, `dt_floor=72.8%`, `TURN/STRAIGHT = 1.245×`, `turn_lift=1.171`
    - **`r = 1.20`** (`tau=0.0652`): `F=0.412`, `mean_dt=2.39`, `dt_floor=83.3%`, `TURN/STRAIGHT = 1.142×`, `turn_lift=1.102`
  - **Prepared Kaggle follow-up configs:** `eval/fourroom_varclip_s3_l2_rh2_h4.yaml`, `eval/fourroom_varclip_s3_l2_rh3_h4.yaml` (control matched at `level1.horizon=4`, `~19` and `~13` L2 calls/ep), `eval/fourroom_nadijepa_l2_r075.yaml`, `eval/fourroom_nadijepa_l2_r120.yaml`, and floor-relief training config `train/fourroom_nadijepa_l2_tr45.yaml` (`target_ratio=4.5`).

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
| **Kaggle `2× T4` (15 GB × 2)** | Arm 1b VarClip L=2 FourRoom-Mini (`T1=16, s=2`) | `16-mixed` | `~2.5 s/step` | `~5.0 / 15.3 GiB` | `~41.5 min` (929 steps) | `~4.9h` (7 ep) | **`~108.4m`** wall (`216.8m` GPU-sum) |
| **Kaggle `2× T4` (15 GB × 2)** | NadiJEPA L=2 FourRoom-Mini (`T1=16, s=2`) | `16-mixed` | `~2.5–3.0 s/step` | `5.2–5.4 / 15.3 GiB` | `~46.5 min` (929 steps) | `~5.4h` (7 ep) | `218.6m` *(v2)* / **`~120.3m`** wall (`240.7m` GPU-sum, *v3*) |
