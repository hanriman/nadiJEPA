# Training & Ablation Guide

All NadiJEPA modules are gated behind Hydra configuration flags so unmodified **H-JEPA**, **Arm 1b (Fixed-Stride + Variable-Clip Control)**, **Full NadiJEPA**, and all ablations run from the exact same codebase.

---

## 1. Environment Setup with `uv`

Requires Python `3.11` (`pyproject.toml` pins `>=3.11,<3.12` and `torch==2.7.1`).

```bash
# Push-T / lightweight training + dev (uses opencv-python-headless; skips mujoco/jax)
uv sync --python 3.11 --extra train --extra pusht --group dev

# Full environment suite (adds MuJoCo, dm_control, OGBench, JAX/Flax for Cube & AntMaze)
uv sync --python 3.11 --extra train --extra env --group dev
```

Set `HJEPA_HOME` to the directory containing your `.h5` datasets (`ckpts/` will be written under `$HJEPA_HOME/ckpts/`):

```bash
export HJEPA_HOME=/path/to/hjepa_data
```

---

## 2. Available Push-T & FourRoom Distractors Configs

| Config File | Arm | Description |
| :--- | :---: | :--- |
| `h_jepa/config/train/pusht_hjepa_l{2,3}.yaml` | **1a** | Official baseline Push-T H-JEPA ($L=2,3$, fixed stride $s_\ell=2$, fixed clip) |
| `h_jepa/config/train/pusht_hjepa_varclip_l{2,3}.yaml` | **1b** | Push-T fixed-stride H-JEPA ($L=2,3$) + padded variable-clip loader ($T_1=16$, `clip_start_stride=3`, `level1.lr=8e-5`, 0% rejection, `use_rope=true`, `warmup_ratio=0.01`) |
| `h_jepa/config/train/pusht_nadijepa_l{2,3}.yaml` | **6** | Full Push-T NadiJEPA ($L=2,3$, Epoch-1 calibrated piecewise-linear Mamba-2 DC, CausalSeg $A^{(\ell)}$, Residual $\mathcal{D}_{\text{hnet}}^{(\ell)}$, AdaLN, `use_rope=true`) |
| `h_jepa/config/train/fourroom_hjepa_l{2,3}.yaml` | **1a** | Official baseline FourRoom Distractors H-JEPA ($L=2,3$, `sigreg.weight=0.18`, `max_epochs=7`) |
| `h_jepa/config/train/fourroom_hjepa_varclip_l{2,3}.yaml` | **1b** | FourRoom fixed-stride H-JEPA ($L=2,3$) + padded variable-clip loader ($T_1=16$, `clip_start_stride=3`, `level1.lr=8e-5`, `use_rope=true`, `warmup_ratio=0.01`) |
| `h_jepa/config/train/fourroom_nadijepa_l{2,3}.yaml` | **6** | Full FourRoom NadiJEPA ($L=2,3$, Epoch-1 calibrated piecewise-linear Mamba-2 DC, `ratio_weight=0.15`, `use_rope=true`) |

---

## 3. Running All 6 Unconfounded Ablation Arms

Run commands from `h_jepa/` (with `HJEPA_HOME` exported):

```bash
cd h_jepa

# Arm 1a: Standard H-JEPA baseline (L=2)
uv run python main_hjepa.py --config-name pusht_hjepa_l2 seed=42

# Arm 1b: Fixed-Stride + Variable-Clip Control (mandatory control isolating 0% episode rejection)
uv run python main_hjepa.py --config-name pusht_hjepa_varclip_l2 seed=42
uv run python main_hjepa.py --config-name pusht_hjepa_varclip_l3 seed=42

# Arm 2: No Top-Down AdaLN Feedback (keeps D_hnet + L_dechunk for training, disables AdaLN gate)
uv run python main_hjepa.py --config-name pusht_nadijepa_l2 \
  output_model_name=pusht_nadijepa_l2_no_adaln \
  nadijepa.use_topdown_adaln=false seed=42

# Arm 3: No Bottleneck Dechunker Loss (proves L_dechunk prevents lazy router collapse)
uv run python main_hjepa.py --config-name pusht_nadijepa_l2 \
  output_model_name=pusht_nadijepa_l2_no_dechunk \
  nadijepa.dechunk_weight=0.0 seed=42

# Arm 4: Pointwise-Only Upper Input (removes dual-stream zero_proj_in(H_chk) residual)
uv run python main_hjepa.py --config-name pusht_nadijepa_l2 \
  output_model_name=pusht_nadijepa_l2_pointwise \
  nadijepa.use_chunk_context_residual=false seed=42

# Arm 4b: Uncalibrated Fixed Threshold (tau = 0.5, single raw s_cos routing fallback)
uv run python main_hjepa.py --config-name pusht_nadijepa_l2 \
  output_model_name=pusht_nadijepa_l2_uncalibrated \
  nadijepa.calibrate_thresholds=false \
  nadijepa.use_split_temp_sigmoid=false seed=42

# Arm 6: Full NadiJEPA (L=2 and L=3, 3 seeds: 42, 43, 44)
uv run python main_hjepa.py --config-name pusht_nadijepa_l2 seed=42
uv run python main_hjepa.py --config-name pusht_nadijepa_l3 seed=42
```

*(Arm 5 — Every-Step vs. Cascading Replanning — uses the exact same trained Arm 6 checkpoint with `nadi_plan.every_step_replan=true` at eval time; see [EVAL_AND_PROBING.md](EVAL_AND_PROBING.md).)*

---

## 4. Key Hyperparameters & Stage-Specific Optimization

### Default NadiJEPA Loss Weights
| Term | Hydra Key | Default | Notes |
| :--- | :--- | :---: | :--- |
| Latent prediction $\mathcal{L}_{\text{pred}}^{(\ell)}$ | `level{l}.loss.embed.pred.weight` | `1.0` | Masked teacher-forced MSE over valid transitions |
| Masked `SIGReg` $\lambda_{\text{sig}}$ | `level{l}.loss.embed.sigreg.weight` | `0.09` (`0.18` FourRoom) | `float32`, per-timestep masked DDP matching baseline `(T, B, D)` scale, `n_min=16` |
| Bottleneck dechunker $\alpha_{\text{dec}}$ | `nadijepa.dechunk_weight` | `0.5` | Masked MSE vs `sg[Y^(l)]` (rebalanced from `1.0` in v2) |
| Compression ratio $\alpha_{\text{ratio}}$ | `nadijepa.ratio_weight` | `0.15` | `float32` DDP-global count-synced H-Net ratio loss ($N_\ell = 2.0$, piecewise-linear `p_ratio` ramp) |
| Router threshold calibration | `nadijepa.calibrate_thresholds` | `true` | Clamped sequential outer-to-inner calibration (`calibration_clips=1024`, `threshold_clamp=[0.25, 0.75]`, `recalibrate_epoch=1`) |
| Split-temperature router | `nadijepa.use_split_temp_sigmoid` | `true` | Non-saturating piecewise-linear `p_ratio` for $\mathcal{L}_{\text{ratio}}$; `t_smooth=0.25` sigmoid for EMA + STE (`false` reverts to raw $s^{\text{cos}}, \tau=0.5$) |
| Log-duration head $\alpha_{\text{dur}}$ | `nadijepa.dur_weight` | `0.05` | Masked Smooth-L1 ($\beta=0.2$) in log-duration space |
| Optional SADL supply guard | `level{l}.sadl.enabled` | `false` (`weight: 0.01`) | Enable only if `erank_min` shows collapse |

### Stage-Specific Learning Rates (`build_hjepa_param_groups`)
- **Level 1 WM (`level1_wm`):** `8e-5` (Option A matched with `clip_start_stride=3` on both Arm 6 & Arm 1b)
- **Level 2 H-Net (`level2_hnet`):** `1e-4` (`outer_encoder`, `router`, `dechunker`, `zero_proj_in`, `zero_proj_adaln`)
- **Level 3+ H-Net (`level{l}_hnet`):** Auto-scaled by $1 / \sqrt{N_{\ell-1}}$ (`~7.07e-5` at $N_2 = 2.0$)
- **Level 2 WM (`level2_wm`):** `1.5e-5` (`E^(2), A^(2), F^(2), D^(2)`)
- **Level 3+ WM (`level{l}_wm`):** `1.0e-5`
- **Scheduler:** 1% linear warmup + cosine decay stepped per **optimizer step** (`interval="step"` whenever `optimizer.warmup_ratio` is set).
- **`16-mixed` AMP Gradient Clipping:** `GradClipModule` defers `clip_gradients()` to `on_before_optimizer_step()` when `GradScaler` is active so both global and `grad_clip_per_level` clipping operate on unscaled gradients after `scaler.unscale_(optimizer)`.
- **Fresh Checkpoints for `use_rope: true`:** Arm 1b (`pusht_hjepa_varclip_l{2,3}.yaml`) and NadiJEPA (`pusht_nadijepa_l{2,3}.yaml`) configs enable `use_rope: true` (`ARPredictor` without learned `pos_embedding`); always train fresh checkpoints rather than loading legacy non-RoPE checkpoints.

### Controlling Epoch Runtime & Compute Fairness via `clip_start_stride`
- **v2 Option A default (`max_level1_frames: 16`, `clip_start_stride: 3` on all Arm 6 & Arm 1b configs & notebooks):** At $T_1 = 16$ (`80` raw frames — still covering the full 75-step Push-T and FourRoom horizons with 0% episode rejection), setting `clip_start_stride = 3` gives `1.67×` more optimizer updates (`~46.4k` Push-T steps, `~18.2k` FourRoom steps) while running `~10–15%` faster than `T1=32, stride=5` (`~20–21h` on Colab `L4` for Push-T; `~6.5–7.5h` in a single Kaggle `T4 x2` commit for FourRoom).
- **Phase-diverse episode rotation (`ep % clip_start_stride`):** `HDF5Dataset` rotates the starting frame offset across episodes (with a safe `0` fallback on exact-span short episodes), so `clip_start_stride = 3` covers all 3 sub-frameskip phases (`0..2`) while retaining 100% of episodes (0% rejection).
- **Original Arm 1a (`T1 = 7`) & optional dense sweeps:** Arm 1a (`04_baseline_l2`, `07_baseline_l3`, `12_baseline_lewm_l1`) keeps `CLIP_START_STRIDE = 1`. You can override `data.dataset.clip_start_stride=2` or `1` if you want even more optimizer steps.

---

## 5. Recommended Phased Validation Roadmap

1. **Stage 1 — Fast End-to-End Smoke Test ("Run All"):** Open [`notebooks/kaggle/fourroom/train/01_nadijepa_l2.ipynb`](../notebooks/kaggle/fourroom/train/01_nadijepa_l2.ipynb) (official FourRoom) or [`notebooks/colab/pusht/01_nadijepa_l2.ipynb`](../notebooks/colab/pusht/01_nadijepa_l2.ipynb) (with `DATASET_MODE="pusht5k"` or `"pusht_full"`), set `MAX_EPOCHS = 1`, `TRAIN_STEPS_PER_EPOCH = 100`, `VAL_STEPS_PER_EPOCH = 10`, `EVAL_NUM_TASKS = 2`, `PROBE_MAX_EPISODES = 8`, and click **Run All**. Verify health gates: finite monotonic loss decay without NaN aborts, calibrated $\tau_\ell \in [0.15, 0.75]$, stable non-collapsing `erank_min`, finite non-degenerate `nadijepa_boundaries`, flat VRAM (~6.2–6.5 GiB across train & val), and clean `train.log` / `eval_shard*.log` (saved in an isolated `*_s100` folder).
2. **Stage 2 — Core 4-Arm FourRoom Comparison (Kaggle `T4 x2`, split `train/` + `eval/`, `CLIP_START_STRIDE=5`, `MAX_EPOCHS=7`, `TRAIN_STEPS_PER_EPOCH="all"`):**
   - Run [`train/01_nadijepa_l2.ipynb`](../notebooks/kaggle/fourroom/train/01_nadijepa_l2.ipynb) (7-epoch commit with 11h graceful pause if needed) → attach output to [`eval/01_nadijepa_l2.ipynb`](../notebooks/kaggle/fourroom/eval/01_nadijepa_l2.ipynb) (50-task sharded eval → X-Ray → zip).
   - Attach `train/01`'s output to [`eval/02_every_step_replan_l2.ipynb`](../notebooks/kaggle/fourroom/eval/02_every_step_replan_l2.ipynb) (eval-only, zero extra training cost) to quantify event-triggered wakeup FLOP/call savings.
   - Run [`train/03_varclip_l2.ipynb`](../notebooks/kaggle/fourroom/train/03_varclip_l2.ipynb) → [`eval/03_varclip_l2.ipynb`](../notebooks/kaggle/fourroom/eval/03_varclip_l2.ipynb) (mandatory fixed-stride control) and [`eval/04_baseline_l2.ipynb`](../notebooks/kaggle/fourroom/eval/04_baseline_l2.ipynb) (official pretrained baseline, 0 training compute).
   - Follow sequentially with `05`–`07` ($L=3$ depth scaling) and `08`–`12` (1-seed component ablations + official LeWM $L=1$ anchor in `eval/12_baseline_lewm_l1.ipynb`) plus threshold-slider sweeps (`THRESHOLD_MULTIPLIER` in `[0.8, 1.0, 1.25]`).
3. **Stage 3 — Quantitative & X-Ray Audit:** Compare `metrics.yaml` (`success_rate`), `planning_compute.json` (`total_tflops`, `predictor_calls`, `hit_max_iters_fraction`, `highest_replan_level`), and `probe_xray_*.json` (`ridge_probes`, `open_loop_rollout`, `goal_monotonicity`, `gd_landscape_audit`, `nadijepa_boundaries.contact_alignment` on Push-T / `nadijepa_boundaries.distractor_teleport_immunity` on FourRoom)—see [EVAL_AND_PROBING.md](EVAL_AND_PROBING.md).
4. **Stage 4 — Lean Push-T Multi-Session Sweeps (Colab `L4`/`A100` + `T4` Evals, or SLURM):** Run the core 4-arm Push-T matrix [`notebooks/colab/pusht/`](../notebooks/colab/pusht/) `01` → `04` (only **2 training runs**: `01_nadijepa_l2` + `03_varclip_l2`, plus free evals `02_every_step_replan_l2`, `04_baseline_l2`, `07_baseline_l3`, `12_baseline_lewm_l1`, and `THRESHOLD_MULTIPLIER = 0.8, 1.25` sweeps) at `DATASET_MODE="pusht_full"`, `CLIP_START_STRIDE=5`, `MAX_EPOCHS=9`, `TRAIN_STEPS_PER_EPOCH="all"`, `EVAL_NUM_TASKS=50`, seeds `42, 43, 44`. On Colab `L4`, train in clean 2-epoch chunks (`MAX_SESSION_EPOCHS = 2`, ~6.4h/session, `RESUME_MODE = "fresh"` in Session 1 → `RESUME_MODE = "require"` in Sessions 2–5 on the same `L4` GPU) and inspect the automatic Tier A + Tier B post-session diagnostic report after each chunk; run standalone FP32 eval notebooks (`04`, `07`, `12`, `02`) in parallel on `T4` (~37 min/50 tasks).
