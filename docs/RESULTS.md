# NadiJEPA Benchmark Results

> **Living scoreboard** comparing **NadiJEPA** against **Fixed-Stride Variable-Clip Control (Arm 1b)**, **Official H-JEPA / LeWM Baselines (Arm 1a)**, and **Component Ablations (Arms 2–5)** on **Push-T** (`goal_offset_75_val.pt`, 50 tasks) and **FourRoom Distractors** (`fourroom_tp35_cross2_goal75_n50_d1.pt`, 50 tasks).
>
> All reproduced runs use the locked [uv.lock](../uv.lock) environment (`torch==2.7.1`, `gymnasium==1.2.3`, `pymunk==7.4.0`, `pygame==2.6.1`, `opencv-python-headless==5.1.0.95`, `transformers==5.25.1`). See [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) for chronological history and [AUDIT_AND_FIXES.md](AUDIT_AND_FIXES.md) for forensic notes.
>
> **Status (2026-12-13) — FourRoom-Mini v3 `62.0%` is pre-fix / provisional.** The `62.0%` NadiJEPA v3 result (`47982c2`) predates the §11.2 post-debounce calibration fix and the §11.3 config cleanup: it ran at `mean_dt = 3.984` (target `3.0`), used `ratio_weight=0.15` (inert under the detached router) and `recalibrate_epoch=1`, and has no v3 artifact checked into this repo (the archived `fourroommini_6_nadijepa_l2_seed42_artifacts/` is the v2 run). The `62.0%` vs. `30.0%` head-to-head is also planning-horizon-confounded (NadiJEPA `mean_H = 4.59 / 7.53` vs. Arm 1b `1.95 / 6.61` at `L2_h = 12`, i.e. roughly `240` vs. `120` raw env steps). Treat the `+32.0 pts` gap as provisional until the post-fix rerun and zero-training horizon controls below are complete.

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
| `test` | **Arm 1b: VarClip Control (L=2) *(FourRoom-Mini 250k)*** | `T1=16, s=2`, 7 ep (`6,503` steps, v3 `BN+refresh`, `RoPE`, `rh=1, L2 ns=100`) | **42** | **`30.0`** (15/50) | **`146.06`** *(L1: `42.0×0.319=13.4`, L2: `38.0×3.491=132.7`; `90.5%` L2 wake)* | Fixed `0.50 / 2.00` | — |
| `03` | **Arm 1b: VarClip Control (L=2) *(FourRoom-Full 1M)*** | Pending (v3 `BN+refresh`, Kaggle `T4 x2`) | 42–44 | *TBD* | *TBD* | Fixed `0.50 / 2.00` | — |
| `01` | **Arm 6: NadiJEPA (L=2) — v2 *(FourRoom-Mini 250k)*** | `T1=16, s=2`, 7 ep (`6,503` steps, `CosineRouter` + `BN`) | **42** | **`24.0`** (12/50) | `399.5` *(L1: `42.0×1.084=45.6`, L2: `40.2×8.800=354.0`; `95.8%` L2 wake)* | `0.588 / 1.63` *(`80.1% dt=1`, `tau=0.25`)* | `0.601 vs 0.586` *(mild sensitivity)* |
| `test` | **Arm 6: NadiJEPA (L=2) — v3 *(FourRoom-Mini 250k, pre-fix, provisional)*** | `T1=16, s=2` *(notebook `clip_start_stride=2` override; YAML default `3`)*, 7 ep (`6,503` steps, `BN+refresh` + `MomentumSurprise` + `min_dt=2` + 4-DOF + `sched_slack=1`; pre-§11.2 calibration, `mean_dt=3.98`, `ratio_weight=0.15`, `recalibrate_epoch=1`) | **42** | **`62.0`** (31/50) | **`166.35`** *(L1: `42.0×1.949=81.9`, L2: `17.5×4.833=84.5`; `41.6%` L2 wake, `76.0%` router)* | **`0.234 / 3.98`** *(`0.0% dt=1`, `sel=1.77×`, `mov_dt=3.87`, `tau=0.095`)* | `0.290 vs 0.226` *(mild sensitivity, not immunity)* |
| `test` | **Arm 6: NadiJEPA (L=2) — v3 post-fix** | Current `main` (post-§11.2/§11.3: post-debounce `tau`, `ratio_weight=0.0`, `recalibrate_epoch=null`, target `mean_dt≈3.0`) | 42 | *TBD* | *TBD* | *TBD* | *TBD* |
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
