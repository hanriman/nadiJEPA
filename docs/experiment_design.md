# NadiJEPA Experiment Design & Research Flow

A practical guide to **what each experiment proves, which model arm answers each Research Question, and which notebook runs each step**. For live benchmark numbers, see [RESULTS.md](RESULTS.md); for CLI commands and hyperparameters, see [TRAINING_AND_EVAL.md](TRAINING_AND_EVAL.md); for module architecture, see [ARCHITECTURE.md](ARCHITECTURE.md).

---

## 1. Big-Picture Research Flow

We use a **Two-Tier Baseline Framing** across **FourRoom Distractors** and **Push-T**:
- **Official Anchors (`Arm 1a`, zero retraining):** Evaluate downloaded unmodified upstream `jepa-world-models/h-jepa` checkpoints (`Flat LeWM L=1`, `H-JEPA L=2`) in our exact simulator and FLOPs harness.
- **Controlled Fixed-Stride Twins (`Arm 1b`):** Match NadiJEPA's variable-length loader ($T_1=16$, `0%` episode rejection), `RoPE`, `BatchNorm1d + BatchNormRefreshCallback`, `1%` LR warmup, `clip_start_stride`, LRs, and 4-DOF/128-d action pooler (`final_ln=false`)—varying **only fixed temporal strides ($s=2$ or $s=3$) vs. NadiJEPA's adaptive Mamba-2 chunking + top-down AdaLN U-Net + asynchronous event-triggered planner**.

```mermaid
flowchart TD
    subgraph S0["Stage 0 — FourRoom-Mini Fast Gate (Kaggle T4 x2 16-mixed, 250k, Seed 42)"]
        S0A["1. Full NadiJEPA L=2<br/>ARM='6_nadijepa_l2'<br/>fourroom_mini_e2e.ipynb"] --> S0B["Check Post-Fix Gates:<br/>mean_dt ~ 3.0, dt1 = 0%, TURN/STRAIGHT > 1.3x, SR%"]
        S0B --> S0C["2. Controls: Fixed s=2 & Fixed s=3 + Official 1a<br/>ARM='1b_varclip_l2' & '1b_varclip_s3_l2'<br/>+ SKIP_TRAINING Horizon Controls & 1a Anchors"]
    end

    S0C -->|"Gates Pass (< 1 Day)"| S1

    subgraph S1["Stage 1 — Full Paper Benchmarks (Colab L4/A100 bf16-mixed, Seed 42)"]
        S1A["FourRoom Full (1M, Colab L4/A100 bf16-mixed)<br/>RQ1: Full NadiJEPA, Fixed s=2, Fixed s=3, Horizon Ctrls, 1a Anchors<br/>RQ3: No-AdaLN & Pointwise-Only Ablations<br/>fourroom_train.ipynb -> verify diag -> fourroom_eval.ipynb"]
        S1B["Push-T Full (18.5k eps, Colab L4/A100 bf16-mixed)<br/>RQ1: Full NadiJEPA, Fixed s=2 (+ s=3), Official 1a Anchors<br/>pusht_train.ipynb -> verify diag -> pusht_eval.ipynb"]
        S1C["RQ2 Compute & Slider Sweeps (0 Extra Training)<br/>RUN_EVERY_STEP_REPLAN & SLIDER_SWEEP=(0.75, 1.20)<br/>fourroom_eval.ipynb / pusht_eval.ipynb"]
        S1A --> S1C
        S1B --> S1C
    end

    S1C --> S2["Stage 2 — Optional Extensions (Seeds 43, 44 + L=3 Case Study)<br/>Multi-seed RQ1 + 6_nadijepa_l3 vs 1b_varclip_l3 & 1a_baseline_l3<br/>fourroom_{train,eval}.ipynb / pusht_{train,eval}.ipynb"]
```

### Why This Order?
1. **Stage 0 (FourRoom-Mini Gate, Kaggle `T4 x2`, Seed 42):** Validates post-fix routing (`mean_dt ≈ 3.0`, `dt1 = 0%`, `TURN/STRAIGHT > 1.3×`) and separates **planning-reach gains** (`s=3` / horizon controls) from **adaptive boundary + top-down dynamics gains** in `< 1` day on Kaggle `fourroom_mini` before spending Colab full-dataset hours. *(Kaggle uses `16-mixed` FP16 and is kept strictly for Stage 0 / fast E2E tests.)*
2. **Stage 1 (Full-Data Proof, Colab `L4`/`A100` `bf16-mixed`, Seed 42):** Runs the full `1M` FourRoom and `18.5k`-episode Push-T head-to-head in **exact `bf16-mixed` precision parity with Official H-JEPA** (**RQ1**), zero-training asynchronous compute & threshold-slider sweeps (**RQ2**), and surgical mechanism ablations (**RQ3**: AdaLN vs. `H_chk` on FourRoom). Splitting `*_train.ipynb` → `*_eval.ipynb` lets you verify training convergence & session health before launching detailed FP32 evaluation + X-Ray.
3. **Stage 2 (Optional Scaling):** Scales **RQ1** to seeds `43, 44` (`mean ± SE`) and tests whether adaptive chunking prevents 3-level planning collapse (`L=3`).

---

## 2. Research Questions & Which Arms Answer Them

| RQ | Research Question | Arms Compared (Human Name → Exact `ARM` ID) | Primary Evidence / Success Criterion | Parameterized Notebook(s) |
| :--- | :--- | :--- | :--- | :--- |
| **RQ1** | **Event-Driven vs. Fixed-Stride Abstraction:** Do learned event boundaries outperform fixed strides under matched training, action-pooler DOF, and planning reach? | • **Full NadiJEPA L=2** (`6_nadijepa_l2`)<br>• **Fixed Stride s=2** (`1b_varclip_l2`, canonical stride)<br>• **Fixed Stride s=3** (`1b_varclip_s3_l2`, compression/reach twin)<br>• **Horizon Controls** (`h_cap=8` on Arm 6; `level2.horizon=24` on s=2)<br>• **Official Anchors** (`1a_baseline_l2`, `1a_lewm` — zero train) | • 50-task Planning `success_rate` (%)<br>• L1 open-loop rollout NMSE ($h=1..20$) & GD cosine<br>• Router motion selectivity (`TURN/STRAIGHT > 1×`)<br>• Linear `RidgeCV` distractor attenuation | • [`fourroom_mini_e2e.ipynb`](../notebooks/kaggle/test/fourroom_mini_e2e.ipynb) *(Stage 0)*<br>• [`fourroom_train.ipynb`](../notebooks/colab/fourroom/fourroom_train.ipynb) → [`fourroom_eval.ipynb`](../notebooks/colab/fourroom/fourroom_eval.ipynb)<br>• [`pusht_train.ipynb`](../notebooks/colab/pusht/pusht_train.ipynb) → [`pusht_eval.ipynb`](../notebooks/colab/pusht/pusht_eval.ipynb) |
| **RQ2** | **Asynchronous Compute Savings & Test-Time Slider:** Does event-triggered wakeup cut upper-level compute without losing accuracy, and trade compute smoothly at inference? | **Zero extra training on `6_nadijepa_l2`:**<br>• **Cascading Default (`r=1.0`)** (`6_nadijepa_l2`)<br>• **Every-Step Replan** (`5_every_step_replan_l2` / `RUN_EVERY_STEP_REPLAN=True`)<br>• **Threshold Slider** (`SLIDER_SWEEP=(0.75, 1.20)` -> `mean_dt ∈ {4.0, 3.0, 2.5}`) | • Retains `≥ 95%` of `5_every_step_replan_l2`'s SR at `~40–60%` vs `100%` L2 wakeups<br>• Total & L2 `TFLOPs/ep` + `wake_reasons`<br>• Monotonic compute–accuracy slider curve | • [`fourroom_eval.ipynb`](../notebooks/colab/fourroom/fourroom_eval.ipynb)<br>• [`pusht_eval.ipynb`](../notebooks/colab/pusht/pusht_eval.ipynb) |
| **RQ3** | **Recursive U-Net Mechanism Ablations:** Which architectural feedbacks drive NadiJEPA's gains? | **Trained on FourRoom (`1M`, seed `42`):**<br>• **Full NadiJEPA** (`6_nadijepa_l2`)<br>• **No Top-Down AdaLN** (`2_no_adaln_l2`, `use_topdown_adaln=false`)<br>• **Pointwise-Only L2** (`4_pointwise_only_l2`, `use_chunk_context_residual=false`) | • **No-AdaLN:** isolates slow-to-fast AdaLN modulation at Level 1<br>• **Pointwise-Only:** isolates intra-chunk `H_chk` context residual at Level 2 | • [`fourroom_train.ipynb`](../notebooks/colab/fourroom/fourroom_train.ipynb) → [`fourroom_eval.ipynb`](../notebooks/colab/fourroom/fourroom_eval.ipynb) |

*(Optional appendix & generalization checks already implemented in code & selectable via `ARM`: **`4b_uncalibrated_l2`** [disables EMA calibration at fixed angular `tau=0.20`], **`3_no_dechunk_loss_l2`** [`dechunk_weight=0.0`], **`6_nadijepa_l3` / `1b_varclip_l3` / `1a_baseline_l3`** [3-level depth case study], and optional **Visual AntMaze** / **OGBench Cube** generalization runs via `notebooks/colab/ant/` & `notebooks/colab/cube/`.)*

---

## 3. Master Experiment Matrix & Exact Notebook Settings

### A. Stage 0 — FourRoom-Mini Fast Gate (Kaggle `T4 x2` `16-mixed`, `250k` Transitions, Seed `42`)

| Status | Run # | Role | `ARM` ID | Budget | Exact Notebook & Cell-1 Settings |
| :---: | :---: | :--- | :--- | :--- | :--- |
| `✅ 44.0%` *(r=0.75: `36.0%`)* | **G1** | **Full NadiJEPA (L=2)** | `6_nadijepa_l2` | `7 ep` (~7.5h) | [`fourroom_mini_e2e.ipynb`](../notebooks/kaggle/test/fourroom_mini_e2e.ipynb): `ARM="6_nadijepa_l2"`, `DATASET_MODE="fourroom_mini"`, `CLIP_START_STRIDE=2` |
| `--` *(pre-C2 `30.0%`)* | **G2** | **Fixed Stride s=2 (Control)** | `1b_varclip_l2` | `7 ep` (~7h) | [`fourroom_mini_e2e.ipynb`](../notebooks/kaggle/test/fourroom_mini_e2e.ipynb): `ARM="1b_varclip_l2"`, `DATASET_MODE="fourroom_mini"`, `CLIP_START_STRIDE=2` |
| `✅ 40.0%` *(rh=2: `26.0%`)* | **G3** | **Fixed Stride s=3 (Reach Twin)** | `1b_varclip_s3_l2` | `7 ep` (~7h) | [`fourroom_mini_e2e.ipynb`](../notebooks/kaggle/test/fourroom_mini_e2e.ipynb): `ARM="1b_varclip_s3_l2"`, `DATASET_MODE="fourroom_mini"`, `CLIP_START_STRIDE=2` |
| `--` | **G4** | **Horizon Controls (Zero Train)** | `6_nadijepa_l2` / `1b_varclip_l2` | Eval only (~2h) | Attach G1/G2 output under Add Input in [`fourroom_mini_e2e.ipynb`](../notebooks/kaggle/test/fourroom_mini_e2e.ipynb) (`SKIP_TRAINING=True`, `DATASET_MODE="fourroom_mini"`):<br>• Capped Arm 6: `EXTRA_EVAL_OVERRIDES=("nadi_plan.h_cap=8","hierarchical_plan_config.level2.horizon=8")`, `EVAL_TAG_SUFFIX="hcap8"`<br>• Extended Arm 1b: `EXTRA_EVAL_OVERRIDES=("hierarchical_plan_config.level2.horizon=24",)`, `EVAL_TAG_SUFFIX="h24"` |
| `--` | **G5** | **Official `1a` Anchors (Zero Train)** | `1a_baseline_l2`, `1a_lewm` | Eval only (~1h) | [`fourroom_mini_e2e.ipynb`](../notebooks/kaggle/test/fourroom_mini_e2e.ipynb): leave Add Input empty (`TRAIN_FROM_SCRATCH=False`), `DATASET_MODE="fourroom_mini"`, run with `ARM="1a_baseline_l2"` then `"1a_lewm"` |
| `✅ 6_nadijepa_l2 (6.0%)`<br>`✅ 1b_varclip_s3_l2 (0.0%)` | *(opt)* | **Push-T 10k E2E Pilot** | `6_nadijepa_l2`, `1b_varclip_s3_l2` | `3 ep` (~8h) | [`pusht10k_e2e.ipynb`](../notebooks/kaggle/test/pusht10k_e2e.ipynb): `ARM="6_nadijepa_l2"` / `"1b_varclip_s3_l2"`, `DATASET_MODE="pusht10k"`, `MAX_EPOCHS=3` |

### B. Stages 1 & 2 — Full Paper Matrix (`fourroom_full` 1M & `pusht_full` 18.5k eps on Colab `L4`/`A100` `bf16-mixed`)

**Core Exploratory Budget (Seed 42):** **7 training runs** (4 FourRoom + 3 Push-T) + **10 zero-training evals** — all trained in **`bf16-mixed` precision parity with Official H-JEPA** via `*_train.ipynb`, verified via diagnostics, then evaluated in `*_eval.ipynb`.

| Status | Stage | Benchmark & Platform | Arm Name (Human) | Exact `ARM` ID | Train / Eval Specs | Exact Notebook & Cell-2 Settings |
| :---: | :---: | :--- | :--- | :--- | :--- | :--- |
| `--` | **Stage 1** | **FourRoom** (Colab `L4`/`A100`) | **Full NadiJEPA (L=2)** | `6_nadijepa_l2` | `7 ep`, `s=3`, Seed `42` *(+ `43, 44` in Stage 2)* | Train: [`fourroom_train.ipynb`](../notebooks/colab/fourroom/fourroom_train.ipynb) (`ARM="6_nadijepa_l2"`, `DATASET_MODE="fourroom_full"`) → Eval: [`fourroom_eval.ipynb`](../notebooks/colab/fourroom/fourroom_eval.ipynb) |
| `--` | **Stage 1** | **FourRoom** (Colab `L4`/`A100`) | **Fixed Stride s=2 (Ctrl)** | `1b_varclip_l2` | `7 ep`, `s=3`, Seed `42` *(+ `43, 44` in Stage 2)* | Train: `fourroom_train.ipynb` (`ARM="1b_varclip_l2"`) → Eval: `fourroom_eval.ipynb` |
| `--` | **Stage 1** | **FourRoom** (Colab `L4`/`A100`) | **Fixed Stride s=3 (Ctrl)** | `1b_varclip_s3_l2` | `7 ep`, `s=3`, Seed `42` | Train: `fourroom_train.ipynb` (`ARM="1b_varclip_s3_l2"`) → Eval: `fourroom_eval.ipynb` |
| `--` | **Stage 1** | **FourRoom** (Colab `L4`/`A100`) | **Horizon Controls** | `6_nadijepa_l2` / `1b_varclip_l2` | **0 train**, Seed `42` | `fourroom_eval.ipynb`: set `EXTRA_EVAL_OVERRIDES` + `EVAL_TAG_SUFFIX` (as in **G4** above) |
| `--` | **Stage 1** | **FourRoom** (Colab `T4` / `L4`) | **Official H-JEPA / LeWM** | `1a_baseline_l2`, `1a_lewm` | **0 train**, Seed `42` | `fourroom_eval.ipynb`: `ARM="1a_baseline_l2"` then `"1a_lewm"` |
| `--` | **Stage 1** | **FourRoom** (Colab `L4`/`A100`) | **No Top-Down AdaLN** *(RQ3)* | `2_no_adaln_l2` | `7 ep`, Seed `42` | Train: `fourroom_train.ipynb` (`ARM="2_no_adaln_l2"`) → Eval: `fourroom_eval.ipynb` |
| `--` | **Stage 1** | **FourRoom** (Colab `L4`/`A100`) | **Pointwise-Only L2** *(RQ3)* | `4_pointwise_only_l2` | `7 ep`, Seed `42` | Train: `fourroom_train.ipynb` (`ARM="4_pointwise_only_l2"`) → Eval: `fourroom_eval.ipynb` |
| `--` | **Stage 1** | **FourRoom** (Colab `L4`/`A100`) | **Every-Step & Slider `0.75/1.20`** *(RQ2)* | `5_every_step_replan_l2` & `6_nadijepa_l2` | **0 train** (reuses `6_nadijepa_l2` ckpt) | `fourroom_eval.ipynb`: set `RUN_EVERY_STEP_REPLAN=True`, `SLIDER_SWEEP=(0.75, 1.20)` on `"6_nadijepa_l2"` (or run `"5_every_step_replan_l2"` directly) |
| `--` *(v1 `10.0%`)* | **Stage 1** | **Push-T** (Colab `L4`/`A100`) | **Full NadiJEPA (L=2)** | `6_nadijepa_l2` | `9 ep`, `s=3`, Seed `42` *(+ `43, 44` in Stage 2)* | Train: [`pusht_train.ipynb`](../notebooks/colab/pusht/pusht_train.ipynb) (`ARM="6_nadijepa_l2"`, `DATASET_MODE="pusht_full"`) → Eval: [`pusht_eval.ipynb`](../notebooks/colab/pusht/pusht_eval.ipynb) |
| `--` | **Stage 1** | **Push-T** (Colab `L4`/`A100`) | **Fixed Stride s=2 & s=3 (Ctrls)** | `1b_varclip_l2`, `1b_varclip_s3_l2` | `9 ep`, `s=3`, Seed `42` | Train: `pusht_train.ipynb` (`ARM="1b_varclip_l2"` / `"1b_varclip_s3_l2"`) → Eval: `pusht_eval.ipynb` |
| `✅ 1a_baseline_l2` (`34.7 ± 2.7%`)<br>`-- 1a_lewm` | **Stage 1** | **Push-T** (Colab `T4` / `L4`) | **Official H-JEPA / LeWM** | `1a_baseline_l2`, `1a_lewm` | **0 train**, Seeds `42–44` / `42` | `pusht_eval.ipynb`: `ARM="1a_lewm"` |
| `--` | **Stage 1** | **Push-T** (Colab `L4`/`A100`) | **Every-Step & Slider `0.75/1.20`** *(RQ2)* | `5_every_step_replan_l2` & `6_nadijepa_l2` | **0 train** (reuses `6_nadijepa_l2` ckpt) | `pusht_eval.ipynb`: set `RUN_EVERY_STEP_REPLAN=True`, `SLIDER_SWEEP=(0.75, 1.20)` on `"6_nadijepa_l2"` (or run `"5_every_step_replan_l2"` directly) |
| `--` | **Stage 2** | Both Envs | **Optional `L=3` Depth Study** | `6_nadijepa_l3`, `1b_varclip_l3`, `1a_baseline_l3` | `7/9 ep`, Seed `42` *(1a: 0 train)* | Same Colab `*_train.ipynb` → `*_eval.ipynb` (`ARM="6_nadijepa_l3"`, `"1b_varclip_l3"`, `"1a_baseline_l3"`) |
| `--` | *(appx)* | Either Env | **Optional Appendix Ablations** | `4b_uncalibrated_l2`, `3_no_dechunk_loss_l2` | `7/9 ep`, Seed `42` | `4b` fixes angular `tau=0.20` (`calibrate_thresholds=false`); `3` sets `dechunk_weight=0.0` |

---

## 4. Notebook Directory Guide (10 Consolidated Notebooks)

Generated deterministically by [`scripts/generate_notebooks.py`](../scripts/generate_notebooks.py) and backed by [`scripts/notebook_runner.py`](../scripts/notebook_runner.py):

| Notebook | Platform & Precision | Role | When to Run |
| :--- | :--- | :--- | :--- |
| [`fourroom_mini_e2e.ipynb`](../notebooks/kaggle/test/fourroom_mini_e2e.ipynb) | Kaggle `T4 x2` (`16-mixed`) | All-in-one FourRoom Mini (`250k`) `Train -> Eval -> X-Ray -> Zip` *(supports `SKIP_TRAINING=True`)* | **Stage 0 Fast Gate** (before `1M` FourRoom Colab runs) |
| [`pusht10k_e2e.ipynb`](../notebooks/kaggle/test/pusht10k_e2e.ipynb) | Kaggle `T4 x2` (`16-mixed`) | All-in-one Push-T 10k (`3 ep`) `Train -> Eval -> X-Ray -> Zip` | Optional Push-T Kaggle pipeline pilot |
| [`fourroom_train.ipynb`](../notebooks/colab/fourroom/fourroom_train.ipynb) | Colab `L4`/`A100` (`bf16-mixed`) | Parameterized FourRoom trainer (`mode="train"`, Drive resume + Tier A/B gate) | **Stages 1 & 2** Full FourRoom (`1M`) training |
| [`fourroom_eval.ipynb`](../notebooks/colab/fourroom/fourroom_eval.ipynb) | Colab `L4`/`T4` (FP32 eval) | Parameterized FourRoom evaluator (`mode="eval"`, `RUN_EVERY_STEP_REPLAN`, `SLIDER_SWEEP`, detailed Compute/X-Ray report) | **Stages 1 & 2** Full FourRoom eval (`1a`, trained, RQ2, horizon controls) |
| [`pusht_train.ipynb`](../notebooks/colab/pusht/pusht_train.ipynb) | Colab `L4`/`A100` (`bf16-mixed`) | Parameterized Push-T trainer (`mode="train"`, Drive resume + Tier A/B gate) | **Stages 1 & 2** Full Push-T (`18.5k` eps) training |
| [`pusht_eval.ipynb`](../notebooks/colab/pusht/pusht_eval.ipynb) | Colab `L4`/`T4` (FP32 eval) | Parameterized Push-T evaluator (`mode="eval"`, `RUN_EVERY_STEP_REPLAN`, `SLIDER_SWEEP`, detailed Compute/X-Ray report) | **Stages 1 & 2** Full Push-T eval (`1a`, trained, RQ2) |
| [`ant_train.ipynb`](../notebooks/colab/ant/ant_train.ipynb) | Colab `L4`/`A100` (`bf16-mixed`) | Parameterized Visual AntMaze trainer (`mode="train"`, `ant_full` 25k eps / `ant_mini`, `FusionEncoder`) | Optional Visual AntMaze generalization training |
| [`ant_eval.ipynb`](../notebooks/colab/ant/ant_eval.ipynb) | Colab `L4`/`T4` (FP32 + `egl`) | Parameterized Visual AntMaze evaluator (`mode="eval"`, `--skip-train-h5`, `1a`, RQ2, detailed Compute/X-Ray report) | Optional Visual AntMaze generalization eval |
| [`cube_train.ipynb`](../notebooks/colab/cube/cube_train.ipynb) | Colab `L4`/`A100` (`bf16-mixed`) | Parameterized OGBench Cube trainer (`mode="train"`, `cube_full` 9.8k train eps / `cube_mini`) | Optional OGBench Cube generalization training |
| [`cube_eval.ipynb`](../notebooks/colab/cube/cube_eval.ipynb) | Colab `L4`/`T4` (FP32 + `egl`) | Parameterized OGBench Cube evaluator (`mode="eval"`, `1a`, RQ2, detailed Compute/X-Ray report) | Optional OGBench Cube generalization eval |

---

## 5. Benchmarks, Guardrails & Reported Metrics

- **Environments:**
  - **Push-T (`pusht`):** `pusht_full` (`18,487` episodes) / `pusht10k` (`10k` eps) / `pusht5k`; eval on `goal_offset_75_val.pt` (`50` fixed tasks, `budget=90`, `frameskip=5`).
  - **FourRoom Distractors (`fourroom`):** `fourroom_full` (`1M` transitions) / `fourroom_mini` (`250k` deterministic transitions); eval on `fourroom_tp35_cross2_goal75_n50_d1.pt` (`50` fixed cross-2-door tasks, `budget=210`, `frameskip=5`).
- **Metrics:** Planning `success_rate` (%) & `steps_to_success`, `planning_compute.json` (`total` & per-level `TFLOPs/ep`, L2 wakeup rate, `wake_reasons`), and [`probe_latents.py`](../scripts/probe_latents.py) X-Ray (open-loop NMSE $h=1..20$, goal monotonicity, GD landscape cosine, linear state/distractor `RidgeCV` $R^2$, and `motion_alignment` `TURN/STRAIGHT`).
- **Guardrails:** Post-§11.2 post-debounce bisection (`solve_post_debounce_tau`) hits `mean_dt ≈ 3.0` with `dt1 = 0%` at `target_ratio = 3.0` and linear slider scaling (`mean_dt ∈ {4.0, 3.0, 2.5}`); confirm `TURN/STRAIGHT > 1.3×` on FourRoom Stage 0 (`target_ratio = 3.5` fallback only if selectivity washes out). Both Arm 1b (`s=2` & `s=3`) and Arm 6 share the upgraded 4-DOF/128-d unconstrained action pooler (`final_ln=false`).
