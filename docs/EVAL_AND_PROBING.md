# Evaluation, Compute Telemetry & Offline Latent X-Ray

---

## 1. Standalone & Sharded Planning Evaluation (`h_jepa/eval.py`)

`eval.py` (and training-end `PlanningEvalCallback`, whose `load_eval_config()` recursively resolves Hydra `defaults:` lists) automatically detects `model.dynamic_chunking == True` and dispatches to `NadiHierarchicalSolver` (keeping unmodified `HierarchicalSolver` for baseline H-JEPA and Arm 1b checkpoints).

### Single-GPU Evaluation
```bash
cd h_jepa
uv run python eval.py \
  --config-name pusht_nadijepa_l2 \
  seed=42 \
  policy="$HJEPA_HOME/ckpts/pusht/pusht_nadijepa_l2/seed42/pusht_nadijepa_l2_object.ckpt" \
  eval.num_eval=50 \
  output.dir=eval_cascading
```

### Ablation Arm 5: Every-Step vs. Cascading Replanning (Same Checkpoint)
```bash
uv run python eval.py \
  --config-name pusht_nadijepa_l2 \
  seed=42 \
  policy="$HJEPA_HOME/ckpts/pusht/pusht_nadijepa_l2/seed42/pusht_nadijepa_l2_object.ckpt" \
  eval.num_eval=50 \
  nadi_plan.every_step_replan=true \
  output.dir=eval_everystep
```

### Inference-Time Threshold Slider (Success Rate vs. TFLOPs Pareto Sweep)
Sweep nominal wakeup-rate multipliers $r \in \{0.8, 1.0, 1.25\}$ on a single trained checkpoint without retraining. Whenever `nadi_plan.threshold_multiplier != 1.0`, pass `nadi_plan.eval_calibration_dataset` explicitly to calibrate $\tau_\ell^{\text{eval}}$ on validation clips:
```bash
for R in 0.8 1.25; do
  uv run python eval.py \
    --config-name pusht_nadijepa_l2 \
    seed=42 \
    policy="$HJEPA_HOME/ckpts/pusht/pusht_nadijepa_l2/seed42/pusht_nadijepa_l2_object.ckpt" \
    eval.num_eval=50 \
    nadi_plan.threshold_multiplier=$R \
    nadi_plan.eval_calibration_dataset="$HJEPA_HOME/pusht_expert_val.h5" \
    output.dir="eval_r${R}"
done
```

### Sharded 2-GPU Evaluation (Kaggle `T4 x2` / Multi-GPU)
Pass `hydra.output_subdir=null hydra.run.dir=.` so concurrent shards never race on Hydra's log directory:

```bash
OUT_DIR="$HJEPA_HOME/ckpts/pusht/pusht_nadijepa_l2/seed42/eval_sharded"

CUDA_VISIBLE_DEVICES=0 uv run python eval.py \
  --config-name pusht_nadijepa_l2 hydra.output_subdir=null hydra.run.dir=. \
  policy="$CKPT" eval.num_eval=50 +eval.num_shards=2 +eval.shard_idx=0 output.dir="$OUT_DIR" &

CUDA_VISIBLE_DEVICES=1 uv run python eval.py \
  --config-name pusht_nadijepa_l2 hydra.output_subdir=null hydra.run.dir=. \
  policy="$CKPT" eval.num_eval=50 +eval.num_shards=2 +eval.shard_idx=1 output.dir="$OUT_DIR" &
wait

# Instant aggregation pass writes metrics.yaml + planning_compute.json from completed chunks/
CUDA_VISIBLE_DEVICES=0 uv run python eval.py \
  --config-name pusht_nadijepa_l2 hydra.output_subdir=null hydra.run.dir=. \
  policy="$CKPT" eval.num_eval=50 output.dir="$OUT_DIR"
```

### Logged Compute Telemetry (`planning_compute.json`)
Every solve record logs:
- `level`, `horizon`, `num_samples`, `n_iters`, `wall_clock`, `wall_clock_per_env`
- `hit_max_iters` (binary per-env indicator of GD budget saturation)
- `predictor_calls` (exact autoregressive predictor invocations)
- `estimated_tflops` (planner TFLOPs for Compute Pareto curves)
- `highest_replan_level` (tracks cascading wakeup depth per tick)

---

## 2. Offline 3-in-1 Latent X-Ray + GD Landscape Audit (`scripts/probe_latents.py`)

Run zero-env-cost offline diagnostics on any frozen checkpoint over a held-out validation `.h5` file:

```bash
uv run python scripts/probe_latents.py \
  --ckpt "$HJEPA_HOME/ckpts/pusht/pusht_nadijepa_l2/seed42/pusht_nadijepa_l2_object.ckpt" \
  --h5 "$HJEPA_HOME/pusht_expert_val.h5" \
  --device auto \
  --max-episodes 40 \
  --planning-compute "$OUT_DIR/planning_compute.json" \
  --out "$HJEPA_HOME/ckpts/pusht/pusht_nadijepa_l2/seed42/probe_xray.json"
```

*(Note: All per-arm notebooks under [`notebooks/kaggle/fourroom/eval/`](../notebooks/kaggle/fourroom/eval/) and [`notebooks/colab/pusht/`](../notebooks/colab/pusht/) execute `runner.run_eval()` and `runner.run_xray()` in separate cells and automatically write tagged filenames `probe_xray_{eval_tag}n{num_eval}.json`, e.g. `probe_xray_n50.json` and `probe_xray_everystep_n50.json`. During paused multi-session training runs, `runner.run_session_diagnostics()` also runs fast Tier B 2-task mini planning eval + Tier A 16-episode Latent X-Ray + `OK`/`WARNING` health flags under `session_diagnostics/`.)*

### Report Schema (`probe_xray.json`)
1. **`ridge_probes`:** Episode-disjoint closed-form `RidgeCV` (per-column variance `R²`, `NMSE`, `macro_nmse`, optimal `alpha`, finite-row filtered) on `pre_proj` and `post_proj` features across all levels for Push-T (`agent_xy`, `block_xy`, `block_ori`, `agent_vel`, `state`) or FourRoom Distractors (`xy`, `distractor0_xy`, `min_distractor_dist`, `state`).
2. **`open_loop_rollout`:** Multi-step Level-1 open-loop rollout `mse` and `nmse` for horizons `h = 1..20` plus `mean_nmse` (automatically conditioning on NadiJEPA's Level `2 -> 1` top-down AdaLN context when `use_topdown_adaln` is enabled).
3. **`goal_monotonicity`:** Per-level Pearson $r$ and Spearman $\rho$ between latent distance $\|z_{t+\Delta t}^{(\ell)} - z_t^{(\ell)}\|_2$ and spatial distance $\|s_{t+\Delta t} - s_t\|_2$ across $\Delta t \in \{5, 15, 30, 50, 75\}$ raw steps.
4. **`gd_landscape_audit`:** Ground-truth action cost `cost_gt_mean`, converged AdamW `gd_final_mean`, initial $\|\partial \mathcal{C}/\partial a\|$ (`init_grad_norm_mean`), planned-vs-GT direction cosine similarity (`gt_planned_cosine_mean`) executed under `sdpa_kernel(SDPBackend.MATH)` with NadiJEPA top-down AdaLN conditioning, plus `hit_max_iters_fraction` and `total_tflops` when `--planning-compute` is provided.
5. **`nadijepa_boundaries`:** Empirical boundary rate $F_\ell$, calibrated threshold $\tau_\ell$, chunk duration $\Delta t_k^{(\ell)}$ statistics & exact histogram per upper level evaluated across full episodes, Push-T block-motion onset boundary rate vs. background boundary rate (`contact_alignment`), and FourRoom distractor-teleport boundary rate vs. non-teleport rate (`distractor_teleport_immunity` when `distractor0_xy` is present).

### Diagnostic Comparison Checklist (`Arm 6` vs. `Arm 5` vs. `Arm 1b`)
- **Planning Efficiency (`metrics.yaml` + `planning_compute.json`):** `6_nadijepa_l2` should match or beat `5_every_step_replan_l2` and `1b_varclip_l2` on Push-T `success_rate` while reducing `total_tflops` and `predictor_calls`, with `highest_replan_level` showing non-trivial async gating and `hit_max_iters_fraction` remaining controlled.
- **State Encoding & Rollout (`ridge_probes` + `open_loop_rollout`):** Compare `macro_nmse` and `R²` on `block_xy`/`block_ori`/`agent_xy` plus horizon-20 `mean_nmse` against `1b_varclip_l2` to verify dynamic chunking + top-down AdaLN preserves or improves state geometry and rollout stability.
- **Planning Geometry & Event Alignment (`goal_monotonicity` + `gd_landscape_audit` + `nadijepa_boundaries`):** Healthy models show positive goal-distance correlations ($\rho, r$), negative or lower `gd_final_mean` relative to `cost_gt_mean` with coherent `gt_planned_cosine_mean`, empirical boundary rate near `0.5` without `0`/`1` collapse, and elevated `contact_alignment` around block-motion onsets.

---

## 3. Reproduced Push-T Official Baseline Reference (`04_baseline_l2`, Locked `uv.lock`, Colab `T4`)

Measured 3-seed reproduction of the official pretrained `jepa-world-models/h-jepa` `pusht_hjepa_l2` checkpoints (`goal_offset_75_val.pt`, 50 tasks/seed, pure FP32 on Colab `T4`, locked `uv.lock`):

| Seed | Success Rate | Mean Steps (Success) | Rollout NMSE | Goal Mono (L1 / L2 $\rho$) | `agent_xy` / `block_xy` $R^2$ (`L1 post_proj`) | GD Cosine | Compute / Ep |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **42** | `32.0%` (16/50) | `73.19` | `0.783` | `0.570 / 0.595` | `0.795 / 0.260` | `0.758` | `38.7 TFLOPs` |
| **43** | `32.0%` (16/50) | `73.19` | `0.640` | `0.565 / 0.580` | `0.502 / 0.332` | `0.768` | `39.9 TFLOPs` |
| **44** | `40.0%` (20/50) | `76.70` | `0.691` | `0.556 / 0.582` | `0.550 / 0.391` | `0.741` | `38.5 TFLOPs` |
| **Mean ± SE** | **`34.7 ± 2.7%`** | **`74.36`** | **`0.705`** | **`0.564 / 0.586`** | **`0.616 / 0.328`** | **`0.756`** | **`39.0 TFLOPs`** |
| **NadiJEPA L=2 v1 (`seed42`, pre-fix)** | **`10.0%`** (5/50) | `84.40` | `0.774` | `0.505 / 0.439` | `0.513 / -0.547` | `0.720` | `605.3 TFLOPs` |

- **Environment Verification:** Replaying 20 ground-truth 75-step expert trajectories from `pusht_expert_val.h5` achieves `20/20` (`100.0%`) success (`0.12 px` / `0.0014 rad` error under `pymunk 7.4.0`), and live-rendered vs. saved frames achieve `cos = 0.9980` (L1) / `0.9983` (L2) on the official ViT encoder.
- **Key Baseline Bottleneck Observed:** On `seed42`, `L1 pre_proj` (raw ViT CLS) encodes `block_xy R² = 0.580` and `block_ori R² = +0.630`, but the projection head and fixed-stride Level 2 discard orientation and compress block position (`L1 post_proj`: `block_xy = 0.260`, `block_ori = -0.239`; `L2 post_proj`: `block_xy = 0.134`, `block_ori = -0.355`) while keeping `agent_xy = 0.834`. Evaluating all Push-T arms under this same locked `uv.lock` + `T4` runtime guarantees an exact apples-to-apples comparison.
- **NadiJEPA v1 Post-Mortem:** Full forensic analysis of why NadiJEPA v1 (`seed42`) scored `10.0%` at `605.3 TFLOPs/ep` (router saturation collapse `F=0.835` / `s_cos≈0.99`, `4.3×` fewer optimizer steps, and `h_dyn=8` / `num_samples=400` compute blowup — while top-down AdaLN halved L1 MSE from `0.0265 → 0.0128`) is documented in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md) and [AUDIT_AND_FIXES.md](AUDIT_AND_FIXES.md#9-empirical-push-t-forensic-audit-2026-12-09--2026-12-10--open-issues-before-next-run).
