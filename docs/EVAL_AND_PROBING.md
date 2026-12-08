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

*(Note: [`notebooks/kaggle/kaggle_fourroom_nadijepa.ipynb`](../notebooks/kaggle/kaggle_fourroom_nadijepa.ipynb) and [`notebooks/colab/colab_pusht_nadijepa.ipynb`](../notebooks/colab/colab_pusht_nadijepa.ipynb) automatically write tagged filenames `probe_xray_{eval_tag}n{num_eval}.json`, e.g. `probe_xray_n50.json` and `probe_xray_everystep_n50.json`.)*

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
