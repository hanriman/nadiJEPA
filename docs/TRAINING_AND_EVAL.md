# Training, Ablations & Evaluation Guide

All NadiJEPA modules are gated behind Hydra configuration flags so unmodified **H-JEPA (Arm 1a)**, **Fixed-Stride Variable-Clip Control (Arm 1b)**, **Full NadiJEPA (Arm 6)**, and component ablations (**Arms 2–5 & 4b**) run from the exact same codebase. See [experiment_design.md](experiment_design.md) for the full 12-arm experiment table and [RESULTS.md](RESULTS.md) for all benchmark tables, X-Ray probes, and baseline references.

---

## 1. Environment Setup with `uv` & Training Configs

Requires Python `3.11` (`pyproject.toml` pins `>=3.11,<3.12` and `torch==2.7.1`). Set `HJEPA_HOME` to the directory holding your `.h5` datasets (`ckpts/` is written under `$HJEPA_HOME/ckpts/`).

```bash
# Push-T / lightweight training + dev (uses opencv-python-headless; skips mujoco/jax)
uv sync --python 3.11 --extra train --extra pusht --group dev

# Full environment suite (adds MuJoCo, dm_control, OGBench, JAX/Flax for Cube & AntMaze)
uv sync --python 3.11 --extra train --extra env --group dev

export HJEPA_HOME=/path/to/hjepa_data
```

| Config File (`h_jepa/config/train/`) | Arm | Description |
| :--- | :---: | :--- |
| `pusht_hjepa_l{2,3}.yaml` | **1a** | Official baseline Push-T H-JEPA ($L=2,3$, fixed stride $s_\ell=2$, fixed clip) |
| `pusht_hjepa_varclip_l{2,3}.yaml` | **1b** | Push-T fixed-stride H-JEPA ($L=2,3$, $s_\ell=2$) + padded variable-clip loader ($T_1=16$ at $L=2$, $T_1=24$ at $L=3$, `clip_start_stride=3`, `level1.lr=8e-5`, 0% rejection, `use_rope=true`, `warmup_ratio=0.01`, `BN+refresh`) |
| `pusht_hjepa_varclip_s3_l2.yaml` | **1b (s3)** | Targeted Push-T compression-matched Arm 1b ($L=2$, $s_2=3$, $T_1=16$ → `6` states / `5` transitions, `level1.horizon=3`) |
| `pusht_nadijepa_l{2,3}.yaml` | **6** | Full Push-T NadiJEPA v3 ($L=2,3$, Step-0 + EMA post-debounce bisection `MomentumSurpriseRouter`, CausalSeg $A^{(\ell)}$, Residual $\mathcal{D}_{\text{hnet}}^{(\ell)}$, AdaLN, `use_rope=true`, `BN+refresh`, `ratio_weight=0.0`) |
| `fourroom_hjepa_l{2,3}.yaml` | **1a** | Official baseline FourRoom Distractors H-JEPA ($L=2,3$, `sigreg.weight=0.18`, `max_epochs=7`) |
| `fourroom_hjepa_varclip_l{2,3}.yaml` | **1b** | FourRoom fixed-stride H-JEPA ($L=2,3$, $s_\ell=2$) + padded variable-clip loader ($T_1=16$ at $L=2$, $T_1=24$ at $L=3$, `clip_start_stride=3`, `level1.lr=8e-5`, `use_rope=true`, `warmup_ratio=0.01`, `BN+refresh`) |
| `fourroom_hjepa_varclip_s3_l2.yaml` | **1b (s3)** | Targeted FourRoom compression/reach-matched Arm 1b ($L=2$, $s_2=3$, $T_1=16$ → `6` states / `5` transitions, `level1.horizon=3`, `180`-step reach at `L2_h=12`) |
| `fourroom_nadijepa_l{2,3}.yaml` | **6** | Full FourRoom NadiJEPA v3 ($L=2,3$, Step-0 + EMA post-debounce bisection `MomentumSurpriseRouter`, `ratio_weight=0.0`, `use_rope=true`, `BN+refresh`) |

---

## 2. Running All 6 Unconfounded Ablation Arms

Run commands from `h_jepa/`:

```bash
cd h_jepa

# Arm 1a: Standard H-JEPA baseline (L=2)
uv run python main_hjepa.py --config-name pusht_hjepa_l2 seed=42

# Arm 1b: Fixed-Stride + Variable-Clip Control (matched T1=16, stride=3, level1.lr=8e-5)
uv run python main_hjepa.py --config-name pusht_hjepa_varclip_l2 seed=42
uv run python main_hjepa.py --config-name pusht_hjepa_varclip_l3 seed=42

# Arm 2: No Top-Down AdaLN Feedback (keeps D_hnet + L_dechunk for training, disables AdaLN gate)
uv run python main_hjepa.py --config-name pusht_nadijepa_l2 \
  output_model_name=pusht_nadijepa_l2_no_adaln \
  nadijepa.use_topdown_adaln=false seed=42

# Arm 3: No Bottleneck Dechunker Loss (tests direct L_dechunk supervision of ResidualDechunker vs. L_pred^(1) alone)
uv run python main_hjepa.py --config-name pusht_nadijepa_l2 \
  output_model_name=pusht_nadijepa_l2_no_dechunk \
  nadijepa.dechunk_weight=0.0 seed=42

# Arm 4: Pointwise-Only Upper Input (removes dual-stream zero_proj_in(H_chk) residual)
uv run python main_hjepa.py --config-name pusht_nadijepa_l2 \
  output_model_name=pusht_nadijepa_l2_pointwise \
  nadijepa.use_chunk_context_residual=false seed=42

# Arm 4b: Uncalibrated Fixed Threshold (tau = 0.20, keeps split-temp angular routing)
uv run python main_hjepa.py --config-name pusht_nadijepa_l2 \
  output_model_name=pusht_nadijepa_l2_uncalibrated \
  nadijepa.calibrate_thresholds=false seed=42

# Arm 6: Full NadiJEPA v2 (L=2 and L=3, 3 seeds: 42, 43, 44)
uv run python main_hjepa.py --config-name pusht_nadijepa_l2 seed=42
uv run python main_hjepa.py --config-name pusht_nadijepa_l3 seed=42
```

*(Arm 5 — Every-Step vs. Cascading Replanning — evaluates the trained Arm 6 checkpoint with `nadi_plan.every_step_replan=true`.)*

---

## 3. Key Hyperparameters & Schedules (v3)

### Default NadiJEPA Loss Weights & Calibration
| Term | Hydra Key | Default | Notes |
| :--- | :--- | :---: | :--- |
| Projector hidden norm | `level{l}.*.projector.norm` | `batchnorm` | `BatchNorm1d(2048)` on all arms + DDP-synced `refresh_batchnorm_stats()` before `validate()` / router calibration / checkpoint save (`layernorm` / `none` still configurable) |
| Router architecture | `nadijepa.router_type` | `momentum_surprise` | Action-free $\hat{y}_t = \text{pred}(h_{t-1})$, angular score $\sin(\theta/2)$, causal `min_chunk_dt=2` at L2 (`1` at L3) |
| Latent prediction $\mathcal{L}_{\text{pred}}^{(\ell)}$ | `level{l}.loss.embed.pred.weight` | `1.0` | Masked teacher-forced MSE over valid transitions |
| Masked `SIGReg` $\lambda_{\text{sig}}$ | `level{l}.loss.embed.sigreg.weight` | `0.09` (`0.18` FourRoom) | `float32`, per-timestep masked DDP matching baseline `(T, B, D)` scale, `n_min=16` |
| Bottleneck dechunker $\alpha_{\text{dec}}$ | `nadijepa.dechunk_weight` | `0.5` | Masked MSE vs `sg[Y^(l)]` |
| Momentum surprise $\alpha_{\text{surp}}$ | `nadijepa.surprise_weight` | `0.5` | Self-supervised MSE of $\hat{y}_t = \text{pred}(h_{t-1})$ vs `sg[Y_t^(l)]` |
| Compression ratio $\alpha_{\text{ratio}}$ | `nadijepa.ratio_weight` | `0.0` (`0.15` cosine) | `0.0` for decoupled `MomentumSurpriseRouter` (ratio tracked via EMA quantile `tau`); `float32` DDP-global H-Net ratio loss for legacy `cosine` |
| Router threshold calibration | `nadijepa.calibrate_thresholds` | `true` | Step-0 quantile calibration + continuous DDP-synced EMA tracker (`tau_ema_momentum=0.02`, `recalibrate_epoch=null`, `threshold_clamp=[0.01, 0.90]`) |
| Split-temperature router | `nadijepa.use_split_temp_sigmoid` | `true` | Non-saturating piecewise-linear `p_ratio` (`ratio_prob_mode: piecewise_linear`); `tau`-adaptive smooth sigmoid for EMA + STE |
| Action pooler readout | `level{l}.action_encoder.final_ln` | `false` | Pre-output `LayerNorm(d_model)` + 4-DOF unconstrained linear `out_proj` for variable-`dt` chunks |
| Log-duration head $\alpha_{\text{dur}}$ | `nadijepa.dur_weight` | `0.05` | Masked Smooth-L1 ($\beta=0.2$) in log-duration space |
| Optional SADL supply guard | `level{l}.sadl.enabled` | `false` (`weight: 0.01`) | Enable only if `erank_min` shows collapse |

### Stage-Specific Learning Rates (`build_hjepa_param_groups`)
- **Level 1 WM (`level1_wm`):** `8e-5` (Option A matched with `clip_start_stride=3` on both Arm 6 & Arm 1b)
- **Level 2 H-Net (`level2_hnet`):** `1e-4` (`outer_encoder`, `router`, `dechunker`, `zero_proj_in`, `zero_proj_adaln`)
- **Level 3+ H-Net (`level{l}_hnet`):** Auto-scaled by $1 / \sqrt{N_{\ell-1}}$ (`~7.07e-5` at $N_2 = 2.0$)
- **Level 2 WM (`level2_wm`):** `1.5e-5` (`E^(2), A^(2), F^(2), D^(2)`)
- **Level 3+ WM (`level{l}_wm`):** `1.0e-5`
- **Scheduler & Clipping:** 1% linear warmup + cosine decay stepped per **optimizer step** (`interval="step"`); `GradClipModule` defers `clip_gradients()` to `on_before_optimizer_step()` when `GradScaler` is active under `16-mixed`.

### Clip Budget (`max_level1_frames: 16` at $L=2$, `24` at $L=3$, `clip_start_stride: 3`)
- At $T_1 = 16$ (`80` raw frames — covering the full `75`-step Push-T/FourRoom horizon, ~8 Level-2 chunks, and ~4 Level-3 chunks with `min_level1_frames = 4` = 0% episode rejection), `clip_start_stride = 3` rotates the phase `ep % 3` across episodes, providing `1.67×` more optimizer updates than `T1=32, stride=5` (`~46.4k` Push-T steps / `~18.2k` FourRoom steps) while running `~10–15%` faster.
- Official Arm 1a keeps unmodified `T1 = 7` ($L=2$) / `T1 = 13` ($L=3$) with `CLIP_START_STRIDE = 1`. Override `CLIP_START_STRIDE = 2` or `1` in notebook Cell 1/2 if you want denser optimizer steps at proportionally higher compute (note: the FourRoom-Mini E2E notebook `fourroom_mini_e2e.ipynb` overrides `clip_start_stride=2`, whereas the YAML configs default to `3`).

---

## 4. Phased Validation Roadmap (Stages 0 → 1 → 2)

1. **Stage 0 — FourRoom-Mini Fast Gate on Kaggle `T4 x2` (`16-mixed`, [`fourroom_mini_e2e.ipynb`](../notebooks/kaggle/test/fourroom_mini_e2e.ipynb)):** Run `ARM = "6_nadijepa_l2"`, `"1b_varclip_l2"` (`s=2`), and `"1b_varclip_s3_l2"` (`s=3`) (`DATASET_MODE = "fourroom_mini"`, `250k` transitions, `~7.5h` each in 1 commit), plus zero-training horizon controls (`SKIP_TRAINING=True` + `EXTRA_EVAL_OVERRIDES`) and official `1a` anchors (`TRAIN_FROM_SCRATCH=False`). Confirm post-§11.2 calibration (`mean_dt ≈ 3.0`, `dt1 = 0%`, `TURN/STRAIGHT > 1.3×`, flat VRAM `~5.2–5.4 GiB`) before full-dataset runs. *(For a minutes-long smoke test first, set `MAX_EPOCHS=1`, `TRAIN_STEPS_PER_EPOCH=50`, `EVAL_NUM_TASKS=2`, `PROBE_MAX_EPISODES=8`.)*
2. **Stage 1A — Full FourRoom on Colab `L4`/`A100` (`bf16-mixed`, `DATASET_MODE = "fourroom_full"`, `1M` transitions):**
   - Train in [`fourroom_train.ipynb`](../notebooks/colab/fourroom/fourroom_train.ipynb) (`bf16-mixed` parity with Official H-JEPA `base/fourroom.yaml`, persistent Google Drive checkpoints + Tier A/B post-session diagnostics): `ARM = "6_nadijepa_l2"`, `"1b_varclip_l2"`, `"1b_varclip_s3_l2"`, `"2_no_adaln_l2"`, `"4_pointwise_only_l2"`.
   - Once training quality is verified, run detailed 50-task FP32 eval + X-Ray + RQ2/horizon sweeps in [`fourroom_eval.ipynb`](../notebooks/colab/fourroom/fourroom_eval.ipynb) (including zero-train `1a_baseline_l2` / `1a_lewm`, `RUN_EVERY_STEP_REPLAN=True`, `SLIDER_SWEEP=(0.75, 1.20)`, and `EXTRA_EVAL_OVERRIDES`).
3. **Stage 1B — Full Push-T on Colab `L4`/`A100` (`bf16-mixed`, `DATASET_MODE = "pusht_full"`):** Train `ARM = "6_nadijepa_l2"`, `"1b_varclip_l2"`, and `"1b_varclip_s3_l2"` in [`pusht_train.ipynb`](../notebooks/colab/pusht/pusht_train.ipynb); run 50-task Planning Eval, `RUN_EVERY_STEP_REPLAN`, `SLIDER_SWEEP=(0.75, 1.20)`, `"1a_lewm"`, and detailed Compute/X-Ray reporting in [`pusht_eval.ipynb`](../notebooks/colab/pusht/pusht_eval.ipynb) (`1a_baseline_l2` is already completed). *(Stage 2 optional upgrades: seeds `43, 44` on RQ1, or 1-seed `L=3` via `ARM = "6_nadijepa_l3" / "1b_varclip_l3" / "1a_baseline_l3"`.)*

---

## 5. Standalone, Sharded Eval & Inference Threshold Slider (`h_jepa/eval.py`)

`eval.py` (and `PlanningEvalCallback` via `load_eval_config()`) automatically dispatches `model.dynamic_chunking == True` to `NadiHierarchicalSolver` (with top-level `h_dyn` scaled up to `max(horizon, h_cap=12)` and upper `num_samples=100` across NadiJEPA & VarClip eval configs to stay under `100 TFLOPs/ep`).

```bash
cd h_jepa

# Cascading event-triggered planning (default r = 1.0 uses stored checkpoint tau directly)
uv run python eval.py --config-name pusht_nadijepa_l2 seed=42 \
  policy="$HJEPA_HOME/ckpts/pusht/pusht_nadijepa_l2/seed42/pusht_nadijepa_l2_object.ckpt" \
  eval.num_eval=50 output.dir=eval_cascading

# Arm 5: Every-step replanning ablation (same checkpoint)
uv run python eval.py --config-name pusht_nadijepa_l2 seed=42 \
  policy="$HJEPA_HOME/ckpts/pusht/pusht_nadijepa_l2/seed42/pusht_nadijepa_l2_object.ckpt" \
  eval.num_eval=50 nadi_plan.every_step_replan=true output.dir=eval_everystep

# Inference-time threshold slider sweep (r != 1.0 scales target boundary rate: target_f = r * f_base, so smaller r raises tau_eval and lengthens chunks)
for R in 0.75 1.20; do
  uv run python eval.py --config-name pusht_nadijepa_l2 seed=42 \
    policy="$HJEPA_HOME/ckpts/pusht/pusht_nadijepa_l2/seed42/pusht_nadijepa_l2_object.ckpt" \
    eval.num_eval=50 nadi_plan.threshold_multiplier=$R \
    nadi_plan.eval_calibration_dataset="$HJEPA_HOME/pusht_expert_val.h5" \
    output.dir="eval_r${R}"
done

# FourRoom compute-matched control & NadiJEPA rate-sweep configs (match level1.horizon=4 across arms):
# 1) Control matched to ~19 L2 calls/ep (rh=2) and ~13 L2 calls/ep (rh=3) at L1_h=4:
uv run python eval.py --config-name fourroom_varclip_s3_l2_rh2_h4 seed=42 policy="$VARCLIP_S3_CKPT" eval.num_eval=50 output.dir=eval_s3_rh2_h4
uv run python eval.py --config-name fourroom_varclip_s3_l2_rh3_h4 seed=42 policy="$VARCLIP_S3_CKPT" eval.num_eval=50 output.dir=eval_s3_rh3_h4
# 2) NadiJEPA rate sweeps (r=0.75 eases dt=2 floor saturation -> T/S ~ 1.61x; r=1.20 -> denser wakeups):
uv run python eval.py --config-name fourroom_nadijepa_l2_r075 seed=42 policy="$NADI_CKPT" eval.num_eval=50 \
  nadi_plan.eval_calibration_dataset="$HJEPA_HOME/fourroom_tp35_d1_val.h5" output.dir=eval_nadi_r075
uv run python eval.py --config-name fourroom_nadijepa_l2_r120 seed=42 policy="$NADI_CKPT" eval.num_eval=50 \
  nadi_plan.eval_calibration_dataset="$HJEPA_HOME/fourroom_tp35_d1_val.h5" output.dir=eval_nadi_r120
# 3) Floor-relief training arm (target_ratio=4.5 instead of 3.0):
# uv run python main_hjepa.py --config-name fourroom_nadijepa_l2_tr45 seed=42
# 4) Kaggle eval-only via public HF checkpoints (`SKIP_TRAINING=True`, `EVAL_HF_REPO="Hanifanrn/nadijepa-checkpoints"`):
#    See https://huggingface.co/Hanifanrn/nadijepa-checkpoints (or `--hf-ckpt-repo` / `--hf-ckpt-subdir` in `download_dataset.py`).

# Zero-training FourRoom horizon-confound eval overrides (pass BOTH h_cap & level2.horizon when capping NadiJEPA):
# 1) Capped NadiJEPA v3 (mean_dt=3.98 pre-fix ckpt -> 120 env steps; use 8 for post-fix mean_dt=3.0 ckpts):
uv run python eval.py --config-name fourroom_nadijepa_l2 seed=42 \
  policy="$NADI_CKPT" eval.num_eval=50 \
  nadi_plan.h_cap=6 hierarchical_plan_config.level2.horizon=6 \
  output.dir=eval_capped_h6

# 2) Extended Arm 1b (stride=2 -> 180 or 240 env-step reach; fits inside max_seq_len=32):
uv run python eval.py --config-name fourroom_varclip_l2 seed=42 \
  policy="$VARCLIP_CKPT" eval.num_eval=50 \
  hierarchical_plan_config.level2.horizon=24 \
  output.dir=eval_extended_h24
```

### Sharded 2-GPU Evaluation (Kaggle `T4 x2` / Multi-GPU)
Pass `hydra.output_subdir=null hydra.run.dir=.` so concurrent shards never race on Hydra's log directory:
```bash
OUT_DIR="$HJEPA_HOME/ckpts/pusht/pusht_nadijepa_l2/seed42/eval_sharded"
CUDA_VISIBLE_DEVICES=0 uv run python eval.py --config-name pusht_nadijepa_l2 hydra.output_subdir=null hydra.run.dir=. \
  policy="$CKPT" eval.num_eval=50 +eval.num_shards=2 +eval.shard_idx=0 output.dir="$OUT_DIR" &
CUDA_VISIBLE_DEVICES=1 uv run python eval.py --config-name pusht_nadijepa_l2 hydra.output_subdir=null hydra.run.dir=. \
  policy="$CKPT" eval.num_eval=50 +eval.num_shards=2 +eval.shard_idx=1 output.dir="$OUT_DIR" &
wait
CUDA_VISIBLE_DEVICES=0 uv run python eval.py --config-name pusht_nadijepa_l2 hydra.output_subdir=null hydra.run.dir=. \
  policy="$CKPT" eval.num_eval=50 output.dir="$OUT_DIR"
```

### Compute Telemetry (`planning_compute.json`)
Logs `level`, `horizon`, `num_samples`, `n_iters`, `wall_clock`, `wall_clock_per_env`, `hit_max_iters`, `predictor_calls`, `estimated_tflops`, `highest_replan_level`, and upper-level `wake_reason` (`init`, `router`, `sched`, `surprise`, `every_step`, `horizon_decay`). NadiJEPA v3 eval configs also set `min_sched_steps: 2` and `sched_slack: 1` so `sched_fired` acts as a safety timeout rather than overriding the router.

---

## 6. Offline 3-in-1 Latent X-Ray + GD Landscape Audit (`scripts/probe_latents.py`)

```bash
uv run python scripts/probe_latents.py \
  --ckpt "$HJEPA_HOME/ckpts/pusht/pusht_nadijepa_l2/seed42/pusht_nadijepa_l2_object.ckpt" \
  --h5 "$HJEPA_HOME/pusht_expert_val.h5" \
  --device auto --max-episodes 40 \
  --planning-compute "$OUT_DIR/planning_compute.json" \
  --out "$HJEPA_HOME/ckpts/pusht/pusht_nadijepa_l2/seed42/probe_xray.json"
```

*(Per-arm notebooks automatically run this in a dedicated cell and save `probe_xray_{eval_tag}n{num_eval}.json`, plus fast 16-episode Tier A + 2-task Tier B reports under `session_diagnostics/` on paused sessions.)*

### `probe_xray.json` Schema
1. **`ridge_probes`:** Episode-disjoint closed-form `RidgeCV` (`R²`, `NMSE`, `macro_nmse`, optimal `alpha`) on `pre_proj` and `post_proj` features for Push-T (`agent_xy`, `block_xy`, `block_ori`, `agent_vel`, `state`) and FourRoom (`xy`, `distractor0_xy`, `min_distractor_dist`, `state`).
2. **`open_loop_rollout`:** Level-1 rollout `mse` / `nmse` for `h = 1..20` plus `mean_nmse` (including `2 -> 1` AdaLN conditioning when enabled).
3. **`goal_monotonicity`:** Per-level Pearson $r$ and Spearman $\rho$ across $\Delta t \in \{5, 15, 30, 50, 75\}$ raw steps.
4. **`gd_landscape_audit`:** `cost_gt_mean`, `gd_final_mean`, `init_grad_norm_mean`, `gt_planned_cosine_mean` (`SDPBackend.MATH`), `hit_max_iters_fraction`, and `total_tflops`.
5. **`nadijepa_boundaries`:** Boundary rate $F_\ell$, calibrated/EMA threshold $\tau_\ell$, `router_min_chunk_dt`, chunk duration $\Delta t_k^{(\ell)}$ histogram + `dt_mode`, `dt_floor_fraction` (`dt <= min_chunk_dt`), `dt1_fraction`/`dt_2_to_5_fraction`/`dt_ge_10_fraction` *(note: `dt1_fraction = 0%` is mechanically enforced by `min_chunk_dt=2`, not an emergent router property)*, scale-invariant **`motion_alignment`** (`F(moving/pause/straight/turn/stop_start)`, `turn_over_straight_ratio`, true Bayes lifts `*_lift`, Mann-Whitney AUCs `score_turn_vs_straight_auc` / `score_pause_vs_moving_auc` / `score_stop_start_vs_straight_auc`, per-regime score means/medians, `moving_chunks` vs. `pause_chunks`, `speed_score_spearman`), Push-T `contact_alignment`, and FourRoom `distractor_teleport_immunity` *(key name retained in JSON; reports teleport vs. background boundary rate, i.e., sensitivity rather than literal immunity)*. (`--device` supports `auto`, `cuda`, `mps`, `cpu`; `notebook_runner.py` flags `WARNING` on `dt1 > 65%` or anti-aligned `sel < 1.0×` via `router_motion_l2`.)
