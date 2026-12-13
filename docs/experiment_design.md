# NadiJEPA Experiment Design

This document defines the **12 experimental arms** in NadiJEPA, what scientific hypothesis each arm isolates, the exact Hydra configs and overrides that implement them in [`scripts/notebook_runner.py`](../scripts/notebook_runner.py), and the **full experiment matrix** across **Push-T** and **FourRoom Distractors**.

For live benchmark numbers see [RESULTS.md](RESULTS.md); for implementation details see [TRAINING_AND_EVAL.md](TRAINING_AND_EVAL.md) and [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Research Questions & Arm Mapping

| ID | Research Question | Arms Compared | What Answers the Question (Success / Evidence Criterion) |
| :--- | :--- | :--- | :--- |
| **RQ1** | **Does event-driven dynamic chunking outperform fixed-stride hierarchical planning under matched training/data conditions?** | **`6_nadijepa_l2`** *(01)* vs. **`1b_varclip_l2`** *(03)* *(+ **`1a_baseline_l2`** *(04)* & **`1a_lewm`** *(12)* as official paper anchors)* | `6_nadijepa_l2` beats `1b_varclip_l2` in planning success rate, open-loop rollout NMSE, and L2 planner calls/compute under matched `T1=16`, `RoPE`, `BN+refresh`, LR schedules, and **matched planning reach**; plus X-Ray motion alignment (`TURN/STRAIGHT > 1×`, `dt1 ≈ 0%`) and distractor filtering. The current FourRoom-Mini head-to-head is **training-matched but not reach-matched** (FourRoom-Mini E2E notebooks override `clip_start_stride=2` vs. the YAML `3`), so horizon controls are required before attributing the success gap to routing. |
| **RQ2** | **Does recursive dynamic chunking rescue deep ($L=3$) hierarchies where fixed-stride H-JEPA collapses (e.g., Push-T $17.3\%$)?** | **`6_nadijepa_l3`** *(05)* vs. **`1b_varclip_l3`** *(06)* & **`1a_baseline_l3`** *(07)* | `6_nadijepa_l3` avoids L=3 degradation relative to `1b_varclip_l3` and `1a_baseline_l3` while keeping `L=3` X-Ray rollout NMSE and goal monotonicity coherent across levels `3 -> 2 -> 1`. |
| **RQ3** | **Does asynchronous event-triggered planning cut planner FLOPs without hurting task performance?** | **`6_nadijepa_l2`** *(01)* vs. **`5_every_step_replan_l2`** *(02)* *(eval-only on Run 01)* | `6_nadijepa_l2` retains `≥ 95%` of `5_every_step_replan_l2`'s success rate while triggering substantially fewer L2 replans (`~40–60%` wakeup rate vs. `100%`) and lower L2 TFLOPs/episode. |
| **RQ4** | **Are all core NadiJEPA architectural components necessary?** | **`6_nadijepa_l2`** *(01)* vs.:<br>• **`2_no_adaln_l2`** *(09)*<br>• **`3_no_dechunk_loss_l2`** *(10)*<br>• **`4_pointwise_only_l2`** *(11)* | • **Arm 2:** isolates slow-to-fast AdaLN modulation at Level 1 (`use_topdown_adaln=false`).<br>• **Arm 3:** isolates direct $\mathcal{L}_{\text{dechunk}}$ supervision on `ResidualDechunker` vs. $\mathcal{L}_{\text{pred}}^{(1)}$ alone (`dechunk_weight=0.0`).<br>• **Arm 4:** isolates intra-chunk `H_chk` context residual at Level 2 vs. boundary states alone (`use_chunk_context_residual=false`). |
| **RQ5** | **Is calibrated, split-temperature routing needed over an uncalibrated fixed threshold?** | **`6_nadijepa_l2`** *(01)* vs. **`4b_uncalibrated_l2`** *(08)* | `6_nadijepa_l2` prevents over/under-segmentation and maintains target chunk rates (`mean_dt`) and planning performance compared to fixed `tau = 0.5` without calibration (`calibrate_thresholds=false`, `use_split_temp_sigmoid=false`). |
| **RQ6** | **Can a single trained checkpoint trade off compute vs. planning performance smoothly at inference time?** | **`6_nadijepa_l2`** *(01)* with **`THRESHOLD_MULTIPLIER ∈ {0.75, 1.0, 1.20}`** | Sweeping `r` (`0.75 -> 1.0 -> 1.20`, targeting `mean_dt ∈ {4.0, 3.0, 2.5}`) produces a clean monotonic Pareto curve between L2 wakeup rate / planner TFLOPs and task success without retraining. |

---

## 1. Experimental Philosophy: Unconfounded Attribution

Comparing a new hierarchical world model directly against an original upstream baseline (`Arm 1a`) mixes **engineering/loader differences** (longer variable-length clips, `0%` episode rejection, RoPE, `1%` warmup, `BatchNormRefreshCallback`, clip-start stride) with the **core algorithmic claims** (dynamic Mamba-2 chunking, residual dechunking, top-down AdaLN conditioning, and cascading event-triggered replanning).

To prevent false attribution, the study is structured into four groups:

1. **Arm 1a — Official Paper Baselines (`L=1, 2, 3`):** Evaluates the unmodified upstream `jepa-world-models/h-jepa` checkpoints (`LeWM` flat `L=1`, `H-JEPA L=2`, `H-JEPA L=3`) to anchor our eval harness and compute/FLOP accounting against the H-JEPA paper.
2. **Arm 1b — Fixed-Stride Variable-Clip Control (`L=2, 3`):** Uses the **exact same** variable-length dataloader ($T_1=16$ for $L=2$, $T_1=24$ for $L=3$, `min_level1_frames=4`, `clip_start_stride=3`), `0%` episode rejection, `RoPE`, `BatchNorm1d + BatchNormRefreshCallback`, `1%` LR warmup, and matched Level-1/Level-2 LRs as NadiJEPA—**but keeps fixed temporal strides ($s_\ell = 2$)**. Any gap between **Arm 6** and **Arm 1b** is attributable to NadiJEPA's dynamic chunking and top-down U-Net architecture **only after planning reach/horizon is matched**; the current FourRoom-Mini head-to-head is training-matched but reach-confounded, so the zero-training horizon controls below are mandatory before making that attribution.
3. **Arm 6 — Full NadiJEPA (`L=2, 3`):** Adds Mamba-2 Dynamic Chunking (`MomentumSurpriseRouter`), Causal Segment-Masked action pooling, `ResidualDechunker`, dual-stream `H_chk` context residual, top-down AdaLN conditioning, and event-triggered cascading planning.
4. **Arms 2–5 & 4b — Causal Component & Planner Ablations (`L=2`):** Toggle exactly one mechanism at a time relative to `6_nadijepa_l2` (or evaluate the trained `6_nadijepa_l2` checkpoint under a different planner policy in Arm 5) to verify that every component is necessary.

---

## 2. Master Experiment Table (All 12 Arms)

All 12 arms exist for both **Push-T** (`notebooks/colab/pusht/01..12`) and **FourRoom Distractors** (`notebooks/kaggle/fourroom/{train,eval}/01..12`), plus the all-in-one E2E test notebooks ([`pusht10k_e2e.ipynb`](../notebooks/kaggle/test/pusht10k_e2e.ipynb), [`fourroom_mini_e2e.ipynb`](../notebooks/kaggle/test/fourroom_mini_e2e.ipynb)).

| Run # | Arm ID | Group | $L$ | Train Config (`h_jepa/config/train/`) | Eval Config (`h_jepa/config/eval/`) | Key Overrides / Setting | Primary Hypothesis / Question Answered | Train Cost |
| :---: | :--- | :--- | :---: | :--- | :--- | :--- | :--- | :--- |
| **01** | `6_nadijepa_l2` | **Proposed** | 2 | `{env}_nadijepa_l2` | `{env}_nadijepa_l2` | Full NadiJEPA (`MomentumSurprise`, `min_dt=2`, AdaLN, `H_chk`, cascading planner) | Does adaptive dynamic chunking + top-down AdaLN outperform fixed-stride planning at lower/equal compute? | Full (`9` ep Push-T / `7` ep FourRoom) |
| **02** | `5_every_step_replan_l2` | **Planner Ablation** | 2 | *(loads Run 01 ckpt)* | `{env}_nadijepa_l2` | `nadi_plan.every_step_replan=true` | How much planner FLOPs does event-triggered cascading wakeup save vs. replanning L2 every step, and does it hurt success rate? | **0** (Eval-only on Run 01) |
| **03** | `1b_varclip_l2` | **Control** | 2 | `{env}_hjepa_varclip_l2` | `{env}_varclip_l2` | Fixed stride $s_2=2$, matched $T_1=16$, `clip_start_stride=3` (FourRoom-Mini E2E notebooks override to `2`), `RoPE`, `BN+refresh` | **Mandatory control:** isolates NadiJEPA gains from loader, clip length, RoPE, warmup, and BN fixes. | Full |
| **04** | `1a_baseline_l2` | **Baseline** | 2 | `{env}_hjepa_l2` | `{env}_l2` | Official pretrained ckpt (`jepa-world-models/h-jepa`, fixed $T_1=7$, $s_2=2$) | Paper-parity reference for unmodified 2-level H-JEPA. | **0** (Pretrained; optional train) |
| **05** | `6_nadijepa_l3` | **Proposed** | 3 | `{env}_nadijepa_l3` | `{env}_nadijepa_l3` | 3-level recursive U-Net (`L3 -> L2 -> L1`, $T_1=24$, `N2=3.0`, `N3=2.0`) | Does recursive dynamic chunking prevent the L=3 collapse seen in fixed-stride H-JEPA on Push-T (`17.3%`)? | Full |
| **06** | `1b_varclip_l3` | **Control** | 3 | `{env}_hjepa_varclip_l3` | `{env}_varclip_l3` | Fixed strides $s_2=s_3=2$, matched $T_1=24$, `clip_start_stride=3`, `RoPE` | **Mandatory L=3 control:** isolates recursive dynamic chunking from longer clips / RoPE / BN. | Full |
| **07** | `1a_baseline_l3` | **Baseline** | 3 | `{env}_hjepa_l3` | `{env}_l3` | Official pretrained ckpt (fixed $T_1=13$, $s_2=s_3=2$) | Paper-parity reference for unmodified 3-level H-JEPA. | **0** (Pretrained; optional train) |
| **08** | `4b_uncalibrated_l2` | **Ablation** | 2 | `{env}_nadijepa_l2` | `{env}_nadijepa_l2` | `nadijepa.calibrate_thresholds=false`, `nadijepa.use_split_temp_sigmoid=false` | Tests whether threshold calibration & split-temp sigmoid are needed to prevent router collapse/saturation. | Full |
| **09** | `2_no_adaln_l2` | **Ablation** | 2 | `{env}_nadijepa_l2` | `{env}_nadijepa_l2` | `nadijepa.use_topdown_adaln=false` | Tests whether slow-to-fast AdaLN conditioning at L1 improves rollout accuracy & planning success beyond chunking alone. | Full |
| **10** | `3_no_dechunk_loss_l2` | **Ablation** | 2 | `{env}_nadijepa_l2` | `{env}_nadijepa_l2` | `nadijepa.dechunk_weight=0.0` | Tests whether direct $\mathcal{L}_{\text{dechunk}}$ supervision is needed for `ResidualDechunker`'s top-down AdaLN context (vs. $\mathcal{L}_{\text{pred}}^{(1)}$ alone). | Full |
| **11** | `4_pointwise_only_l2` | **Ablation** | 2 | `{env}_nadijepa_l2` | `{env}_nadijepa_l2` | `nadijepa.use_chunk_context_residual=false` | Tests whether the dual-stream `zero_proj_in(H_chk)` context residual helps upper-level planning over pointwise boundary states alone. | Full |
| **12** | `1a_lewm` | **Baseline** | 1 | `{env}_lewm` | `{env}_flat` | Official pretrained flat LeWM (`L=1`) | Single-level non-hierarchical baseline reference. | **0** (Pretrained; optional train) |

### Additional Inference-Only Sweeps (Zero Training Cost)

| Sweep | Base Checkpoint | Override | Question Answered |
| :--- | :--- | :--- | :--- |
| **Threshold Slider ($r \in \{0.75, 1.0, 1.20\}$)** | `6_nadijepa_l2` (Run 01) | `THRESHOLD_MULTIPLIER={0.75, 1.0, 1.20}` (`nadi_plan.threshold_multiplier`) | Can a single trained NadiJEPA model trade off compute (L2 wakeup rate) vs. planning horizon/accuracy smoothly at test time (`mean_dt ∈ {4.0, 3.0, 2.5}`)? |
| **Zero-Training Horizon Controls (FourRoom) — PENDING** | `6_nadijepa_l2` / `1b_varclip_l2` | Capped NadiJEPA: `nadi_plan.h_cap=6 hierarchical_plan_config.level2.horizon=6` (`8` at post-fix `mean_dt=3.0`); Extended Arm 1b: `hierarchical_plan_config.level2.horizon={18, 24}` | Isolates adaptive chunking + L1 dynamics gains from planning-horizon reach (`120` vs. `180/240` env steps) at zero training cost. Scaffolded in `ExperimentRunner(extra_eval_overrides=...)`; **not yet run** as of 2026-12-13. |

---

## 3. Detailed Breakdown: What Each Arm Is For

### A. Proposed Model (`Arm 6`)
- **`6_nadijepa_l2` (Run 01):** The primary 2-level NadiJEPA system. Replaces fixed stride $s_2=2$ with `MomentumSurpriseRouter` (action-free prediction error in angular space, `min_chunk_dt=2`, `target_ratio=3.0`), variable-duration `CausalSegmentActionEncoder` (`output_dim=4`), `ResidualDechunker`, dual-stream `H_chk` context residual, top-down AdaLN conditioning (`zero_proj_adaln`), and event-triggered cascading planning (`NadiHierarchicalSolver`).
- **`6_nadijepa_l3` (Run 05):** Extends the recursive U-Net to 3 levels (`L3 -> L2 -> L1`) using $T_1=24$ clips. Specifically tests whether adaptive temporal abstraction rescues 3-level planning (where fixed-stride H-JEPA drops sharply on Push-T).

### B. Controls & Baselines (`Arm 1b` & `Arm 1a`)
- **`1b_varclip_l2` (Run 03) & `1b_varclip_l3` (Run 06):** The **primary comparison arms** for proving NadiJEPA's claim. Because NadiJEPA uses longer variable-length clips ($T_1=16$ / $24$ with `0%` episode rejection), `clip_start_stride=3`, `RoPE`, `1%` warmup, and `BatchNormRefreshCallback`, comparing directly to `1a_baseline` would be confounded. Arm 1b matches all of those training/data conditions while keeping **canonical H-JEPA fixed stride $s_\ell=2$**.
- **`1b_varclip_s3_l2` (Targeted Compression-Matched Control — `ARM_SPECS` only, not duplicated into the 12-arm matrix):** Fixed stride $s_2=3$ (`{env}_hjepa_varclip_s3_l2` / `{env}_varclip_s3_l2`, `T1=16` → `6` L2 states / `5` complete 3-tick transitions, `level1.horizon=3`, `180`-step FourRoom reach at `L2_h=12`). Used primarily on FourRoom to match NadiJEPA's post-fix `mean_dt = 3.0` compression and lookahead reach without bloating the 12-arm matrix.
- **`1a_baseline_l2` (Run 04), `1a_baseline_l3` (Run 07), `1a_lewm` (Run 12):** Official pretrained `jepa-world-models/h-jepa` models evaluated in our exact environment/compute harness to verify reproducibility against published numbers.

### C. Planner & Component Ablations (`Arms 2, 3, 4, 4b, 5`)
- **`5_every_step_replan_l2` (Run 02):** Eval-only ablation on Run 01's checkpoint. Forces Level-2 replanning on every environment tick (`nadi_plan.every_step_replan=true`) instead of waiting for router boundary / surprise / schedule wakeups. Quantifies the **exact FLOPs saved** by asynchronous cascading replanning and checks whether skipping intermediate L2 replans preserves (or even improves) success rate.
- **`2_no_adaln_l2` (Run 09):** Keeps dynamic chunking, `ResidualDechunker`, and $\mathcal{L}_{\text{dechunk}}$, but sets `nadijepa.use_topdown_adaln=false` so Level 1 receives no slow-to-fast conditioning from Level 2. Isolates the value of top-down context modulation.
- **`4_pointwise_only_l2` (Run 11):** Keeps dynamic chunking and top-down AdaLN, but removes the causal chunk context residual (`zero_proj_in(H_chk)`) into Level 2 (`nadijepa.use_chunk_context_residual=false`). Tests whether Level 2 needs summarized intra-chunk history in addition to the boundary frame $Y_t^{(1)}$.
- **`4b_uncalibrated_l2` (Run 08):** Disables quantile threshold calibration and split-temperature sigmoids (`calibrate_thresholds=false`, `use_split_temp_sigmoid=false`) to test fixed-threshold routing stability.
- **`3_no_dechunk_loss_l2` (Run 10):** Sets `nadijepa.dechunk_weight=0.0` to test whether direct $\mathcal{L}_{\text{dechunk}}$ supervision is needed to train `ResidualDechunker`'s top-down AdaLN context (`c_cur`), versus learning solely through downstream $\mathcal{L}_{\text{pred}}^{(1)}$ via AdaLN.

---

## 4. Pre-Launch Checklist & Post-Fix Guardrails

> [!NOTE]
> **All High-Severity Audit Issues (#1–#5) are now resolved:**
> - **Issue #2 (`min_chunk_dt=2` quantile offset — FIXED):** `_update_tau_ema`, `calibrate_router_thresholds`, and `calibrate_eval_thresholds` now use exact 16-step post-debounce bisection (`solve_post_debounce_tau`) over `t >= min_chunk_dt`, so `target_ratio=3.0` cleanly produces true post-debounce `mean_dt ≈ 3.0` and slider `r ∈ {0.75, 1.0, 1.20}` maps linearly to `mean_dt ∈ {4.0, 3.0, 2.5}`.
> - **X-Ray Selectivity Guardrail:** On the first post-fix `mean_dt = 3.0` run, confirm event selectivity stays healthy (`TURN/STRAIGHT > 1.3×` on FourRoom; positive contact alignment on Push-T). Use `target_ratio = 3.5` as a fallback **only** if selectivity washes out.
> - **Arm 1b Stride & Horizon Control Policy:** Keep `1b_varclip_l2` (`stride=2`) as the primary H-JEPA control on Push-T and FourRoom; supplement FourRoom with zero-training horizon-matched evals (`h_cap=6` + `level2.horizon=6` on NadiJEPA v3, `level2.horizon={18, 24}` on `1b_varclip_l2`) and the targeted `1b_varclip_s3_l2` (`stride=3`) control.

---

## 5. Benchmarks, Dataset Modes & Metrics

### Environments & Eval Suites
- **Push-T (`pusht`):**
  - **Train datasets:** `pusht_full` (`18,487` episodes, paper parity), `pusht10k` (`Hanifanrn/pusht-10k`, fast E2E test), `pusht5k` (`Hanifanrn/pusht-5k`).
  - **Planning benchmark:** `goal_offset_75_val.pt` — `50` fixed tasks, `budget=90` env steps (`frameskip=5`, `18` planning ticks max).
- **FourRoom Distractors (`fourroom`):**
  - **Train datasets:** `fourroom_full` (`1M` transitions, `fourroom_tp35_d1.h5`), `fourroom_mini` (`250k` deterministic transitions, fast E2E A/B).
  - **Planning benchmark:** `fourroom_tp35_cross2_goal75_n50_d1.pt` — `50` fixed tasks with moving distractor, `budget=210` env steps (`frameskip=5`, `42` planning ticks max).

### Evaluation Metrics Reported per Arm
1. **Task Success:** `success_rate` (`%` over 50 tasks) and `mean_steps_to_success` (solved tasks).
2. **Compute & Wakeups (`planning_compute.json`):** Total `TFLOPs / episode` (broken down into L1 vs. L2/L3), calls per episode, L2 wakeup rate (`%`), and `wake_reasons` (`router`, `sched`, `surprise`, `init`).
3. **Offline Latent X-Ray (`probe_latents.py`):**
   - Open-loop rollout NMSE ($h=1..20$)
   - Goal monotonicity ($\rho$, Spearman/Pearson) & GD landscape audit (`cost_gt` vs `gd_final`, `gt_planned_cosine`)
   - Linear state probes ($R^2$ for Push-T `agent_xy`, `block_xy`, `block_ori`; FourRoom `xy`, `distractor0_xy`, `min_distractor_dist`)
   - Router diagnostics: `F` (boundary rate), `mean_chunk_dt`, `dt1_fraction`, `tau`, `contact_alignment` (Push-T), `motion_alignment` & `distractor_teleport_immunity` (FourRoom), and `erank` (`L1`, `L2`).

---

## 6. Recommended Run Order

1. **Fast Sanity / E2E Check:** `pusht10k_e2e.ipynb` / `fourroom_mini_e2e.ipynb` comparing `1b_varclip_l2` vs. `6_nadijepa_l2` (seed `42`).
2. **Core Hypothesis (`L=2`, 3 seeds `42–44`):**
   - `1b_varclip_l2` (Run 03) vs. `6_nadijepa_l2` (Run 01)
   - `5_every_step_replan_l2` (Run 02, eval-only on Run 01)
   - `1a_baseline_l2` (Run 04) & `1a_lewm` (Run 12) (eval-only on official pretrained checkpoints)
3. **3-Level Hierarchy (`L=3`, seeds `42–44`):**
   - `6_nadijepa_l3` (Run 05) vs. `1b_varclip_l3` (Run 06) & `1a_baseline_l3` (Run 07)
4. **Component Ablations & Slider Sweeps (`L=2`, seed `42`):**
   - `2_no_adaln_l2` (Run 09), `4_pointwise_only_l2` (Run 11), `4b_uncalibrated_l2` (Run 08), `3_no_dechunk_loss_l2` (Run 10), and `THRESHOLD_MULTIPLIER ∈ {0.75, 1.20}` on Run 01.
