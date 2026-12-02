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

## 2. Available Push-T Configs

| Config File | Arm | Description |
| :--- | :---: | :--- |
| `h_jepa/config/train/pusht_hjepa_l2.yaml` | **1a** | Official baseline H-JEPA ($L=2$, fixed stride $s_2=2$, fixed clip) |
| `h_jepa/config/train/pusht_hjepa_l3.yaml` | **1a** | Official baseline H-JEPA ($L=3$, fixed stride $s_2=s_3=2$, fixed clip) |
| `h_jepa/config/train/pusht_hjepa_varclip_l2.yaml` | **1b** | Fixed-stride H-JEPA ($L=2$) + padded variable-clip loader ($T_1=32$, 0% rejection, `use_rope=true`, `warmup_ratio=0.01`) |
| `h_jepa/config/train/pusht_hjepa_varclip_l3.yaml` | **1b** | Fixed-stride H-JEPA ($L=3$) + padded variable-clip loader ($T_1=32$, 0% rejection, `use_rope=true`, `warmup_ratio=0.01`) |
| `h_jepa/config/train/pusht_nadijepa_l2.yaml` | **6** | Full NadiJEPA ($L=2$, Mamba-2 DC, CausalSeg $A^{(2)}$, Residual $\mathcal{D}_{\text{hnet}}^{(2)}$, AdaLN, `use_rope=true`) |
| `h_jepa/config/train/pusht_nadijepa_l3.yaml` | **6** | Full NadiJEPA ($L=3$, recursive 2-stage DC + top-down AdaLN cascade, `use_rope=true`) |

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
| Bottleneck dechunker $\alpha_{\text{dec}}$ | `nadijepa.dechunk_weight` | `1.0` | Masked MSE vs `sg[Y^(l)]` |
| Compression ratio $\alpha_{\text{ratio}}$ | `nadijepa.ratio_weight` | `0.03` | `float32` H-Net ratio loss ($N_\ell = 2.0$) |
| Log-duration head $\alpha_{\text{dur}}$ | `nadijepa.dur_weight` | `0.05` | Masked Smooth-L1 ($\beta=0.2$) in log-duration space |
| Optional SADL supply guard | `level{l}.sadl.enabled` | `false` (`weight: 0.01`) | Enable only if `erank_min` shows collapse |

### Stage-Specific Learning Rates (`build_hjepa_param_groups`)
- **Level 1 WM (`level1_wm`):** `5e-5`
- **Level 2 H-Net (`level2_hnet`):** `1e-4` (`outer_encoder`, `router`, `dechunker`, `zero_proj_in`, `zero_proj_adaln`)
- **Level 3+ H-Net (`level{l}_hnet`):** Auto-scaled by $1 / \sqrt{N_{\ell-1}}$ (`~7.07e-5` at $N_2 = 2.0$)
- **Level 2 WM (`level2_wm`):** `1.5e-5` (`E^(2), A^(2), F^(2), D^(2)`)
- **Level 3+ WM (`level{l}_wm`):** `1.0e-5`
- **Scheduler:** 1% linear warmup + cosine decay stepped per **optimizer step** (`interval="step"` whenever `optimizer.warmup_ratio` is set).

### Controlling Epoch Runtime via `clip_start_stride`
- **Publication runs (Colab `A100` / SLURM):** Keep `data.dataset.clip_start_stride=1` (exact dense sliding window parity with H-JEPA).
- **Fast Kaggle `T4 x2` prototyping (`Hanifanrn/pusht-5k`):** Pass `data.dataset.clip_start_stride=5` so all 9 epochs at $T_1 = 32$ fit comfortably inside a single 12-hour Kaggle session while retaining 100% of episodes (0% rejection).
