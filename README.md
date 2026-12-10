# NadiJEPA: Pure-U-Net Temporal H-Net Hierarchical JEPA

> **NadiJEPA** (*nadi* — Indonesian for *pulse / heartbeat / adaptive rhythm*) extends [`kevinghst/H-JEPA`](https://github.com/kevinghst/H-JEPA) by replacing fixed upper-level temporal strides with end-to-end **calibrated split-temperature Mamba-2 Dynamic Chunking**, **Causal Segment-Masked Transformer** action pooling, **top-down residual Mamba-2 dechunking** into predictor AdaLN gates, **DDP-global count-synced compression budgeting**, and **cascading asynchronous event-triggered planning** with a training-free **inference-time threshold slider**—while keeping unmodified baseline H-JEPA (Arm 1a) and fixed-stride variable-clip controls (Arm 1b) runnable behind Hydra flags.

---

## Key Capabilities

- **Calibrated Split-Temperature Mamba-2 Routing ($\ell \ge 2$):** Outer 2-layer causal Mamba-2 encoders and cosine dissimilarity routers ($s_t^{\text{cos}} \in [0, 1]$) with sequential outer-to-inner quantile threshold calibration ($\tau_\ell \in [0.15, 0.75]$ at Step 0 and `recalibrate_step: 300`, stored as non-trainable buffers) and split-temperature sigmoids ($T_{\text{ratio}} = 0.10$ for $\mathcal{L}_{\text{ratio}}$; $T_{\text{smooth}} = 0.25$ for Causal EMA + STE dechunking).
- **Unbounded Action Pooling & Duration Prediction:** Single-pass 1-layer Causal Segment-Masked Transformer ($A^{(\ell)}$) with sinusoidal intra-chunk positions and native PyTorch SDPA (zero jagged `cu_seqlens` packing), paired with a scalar log-duration head $D^{(\ell)}$.
- **Top-Down Slow-to-Fast Feedback:** Strictly causal EMA smoothing and a 1-layer residual Mamba-2 dechunker ($\mathcal{D}_{\text{hnet}}^{(\ell)}$) extrapolate active chunk anchors into lower-level predictor AdaLN conditioning gates with exact train–test parity.
- **DDP-Invariant Compression & Anti-Collapse:** Global count-synced $\mathcal{L}_{\text{ratio}}^{(\ell)}$ ($\alpha_{\text{ratio}} = 0.02$) and per-timestep masked DDP `SIGReg` match single-GPU global-batch gradients across uneven clip lengths and dynamic chunk counts.
- **Cascading Async Planner & Compute Pareto Slider:** Persistent multi-level Mamba-2 caches wake upper levels only on router pulses, scheduled arrivals, or slow-space surprise, and sweep Success Rate vs. Planner TFLOPs at test time via `nadi_plan.threshold_multiplier` ($r \in [0.8, 1.25]$) without retraining.
- **Multi-Runtime Portability & Same-GPU Resumable Training:** Runs identically across **Kaggle `T4 x2`** (`16-mixed`, pure-PyTorch SSD fallback, chunked ViT grad checkpointing, 11h graceful commit pauses), **Google Colab `T4`/`L4`/`A100`** (Drive-persisted multi-session chunks), and **Linux/SLURM** clusters (`bf16-mixed`, optional `mamba-ssm` CUDA kernels) with `GLOBAL_BATCH_SIZE = 128`, fail-loud `RESUME_MODE = "fresh" | "require"` hardware/schedule locks, live metric polling, and post-session Tier A/B diagnostics.

---

## Quickstart (`uv`)

Requires Python `3.11` (`torch==2.7.1`).

```bash
git clone https://github.com/hanriman/nadiJEPA.git && cd nadiJEPA

# Push-T / lightweight training + dev
uv sync --python 3.11 --extra train --extra pusht --group dev

# (Optional) Full benchmark environments (FourRoom, OGBench Cube, Visual AntMaze)
uv sync --python 3.11 --extra train --extra env --group dev

# Run the full test suite (Phase 0-5 + routing/ratio-loss upgrades)
uv run pytest tests/ -v
```

### Turnkey Per-Arm Cloud Notebooks (32 Total, Numbered `01`–`12` in Run Order)
- **Kaggle `T4 x2` — Official FourRoom Distractors (Split `train/` & `eval/`):**
  - **Training (8 trainable arms):** [`notebooks/kaggle/fourroom/train/`](notebooks/kaggle/fourroom/train/) (`01`, `03`, `05`, `06`, `08`–`11`; 11h graceful commit pause + multi-session resume via `RESUME_MODE = "require"` with automatic `/kaggle/input` discovery)
  - **Evaluation (all 12 arms, incl. official pretrained `04`/`07`/`12` & eval-only `02`):** [`notebooks/kaggle/fourroom/eval/`](notebooks/kaggle/fourroom/eval/) (start with [`eval/04_baseline_l2.ipynb`](notebooks/kaggle/fourroom/eval/04_baseline_l2.ipynb) or [`train/01_nadijepa_l2.ipynb`](notebooks/kaggle/fourroom/train/01_nadijepa_l2.ipynb) → [`eval/01_nadijepa_l2.ipynb`](notebooks/kaggle/fourroom/eval/01_nadijepa_l2.ipynb))
- **Google Colab (`T4` / `L4` / `A100` + Drive) — Official Push-T / `pusht5k` (12 arms `01`–`12`):** [`notebooks/colab/pusht/`](notebooks/colab/pusht/) (lean core matrix: [`01_nadijepa_l2.ipynb`](notebooks/colab/pusht/01_nadijepa_l2.ipynb) → [`02_every_step_replan_l2.ipynb`](notebooks/colab/pusht/02_every_step_replan_l2.ipynb) → [`03_varclip_l2.ipynb`](notebooks/colab/pusht/03_varclip_l2.ipynb) → [`04_baseline_l2.ipynb`](notebooks/colab/pusht/04_baseline_l2.ipynb); defaults to compute-fair `CLIP_START_STRIDE = 5` on `T1 = 32` arms, explicit single-responsibility cells, strict same-GPU `RESUME_MODE`, and Tier A/B post-session diagnostics)

---

## Data Setup (Push-T & FourRoom Distractors)

Export `HJEPA_HOME` to store datasets and checkpoints:

```bash
export HJEPA_HOME=/path/to/hjepa_data
mkdir -p "$HJEPA_HOME"
```

- **Official FourRoom Distractors (4.06 GB train + 0.16 GB val — fits natively on Kaggle):**
  ```bash
  hf download jepa-world-models/h-jepa fourroom_tp35_d1.h5 fourroom_tp35_d1_val.h5 SHA256SUMS \
    --repo-type dataset --local-dir "$HJEPA_HOME"
  ```
- **Full Push-T (18,487 episodes, publication parity — default in Colab notebook):**
  ```bash
  hf download quentinll/lewm-pusht --repo-type dataset --local-dir "$HJEPA_HOME" --include "*.zst"
  hf download jepa-world-models/h-jepa pusht_expert_val.h5 --repo-type dataset --local-dir "$HJEPA_HOME"
  unzstd "$HJEPA_HOME/pusht_expert_train.h5.zst"
  uv run python scripts/data/add_pusht_block_ori.py "$HJEPA_HOME/pusht_expert_train.h5"
  ```
- **Fast Smoke/Prototype Push-T (`Hanifanrn/pusht-5k`, 5,000 episodes — optional smoke-test dataset in Colab):**
  ```bash
  hf download Hanifanrn/pusht-5k --repo-type dataset --local-dir "$HJEPA_HOME" \
    --include "pusht_expert_train.h5" --include "pusht_expert_val.h5"
  ```
- **Fixed 50-task Evaluation Trajectories (Push-T & FourRoom):**
  ```bash
  cd h_jepa
  hf download jepa-world-models/h-jepa --repo-type dataset --local-dir assets --include "eval_trajs/*"
  ```

---

## Training, Evaluation & Diagnostics

Run training and evaluation commands from `h_jepa/`:

### 1. Training
```bash
cd h_jepa

# Full NadiJEPA (L=2 and L=3; calibrated split-temp routing, alpha_ratio=0.02)
uv run python main_hjepa.py --config-name pusht_nadijepa_l2 seed=42
uv run python main_hjepa.py --config-name pusht_nadijepa_l3 seed=42
uv run python main_hjepa.py --config-name fourroom_nadijepa_l2 seed=42
uv run python main_hjepa.py --config-name fourroom_nadijepa_l3 seed=42

# Mandatory Control (Arm 1b: fixed-stride H-JEPA + variable-length T1=32 loader, 0% episode rejection)
uv run python main_hjepa.py --config-name pusht_hjepa_varclip_l2 seed=42
uv run python main_hjepa.py --config-name pusht_hjepa_varclip_l3 seed=42
uv run python main_hjepa.py --config-name fourroom_hjepa_varclip_l2 seed=42
uv run python main_hjepa.py --config-name fourroom_hjepa_varclip_l3 seed=42

# Ablation: Uncalibrated fixed threshold (tau=0.5, raw s_cos routing fallback)
uv run python main_hjepa.py --config-name pusht_nadijepa_l2 \
  output_model_name=pusht_nadijepa_l2_uncalibrated \
  nadijepa.calibrate_thresholds=false \
  nadijepa.use_split_temp_sigmoid=false seed=42
```

### 2. Planning Evaluation & Inference Threshold Slider ($r$)
```bash
CKPT="$HJEPA_HOME/ckpts/pusht/pusht_nadijepa_l2/seed42/pusht_nadijepa_l2_object.ckpt"

# Cascading event-triggered planning (default r = 1.0 uses stored checkpoint tau directly)
uv run python eval.py --config-name pusht_nadijepa_l2 seed=42 \
  policy="$CKPT" eval.num_eval=50 output.dir=eval_cascading

# Every-step replanning ablation (reuses the same checkpoint)
uv run python eval.py --config-name pusht_nadijepa_l2 seed=42 \
  policy="$CKPT" eval.num_eval=50 nadi_plan.every_step_replan=true output.dir=eval_everystep

# Inference-time threshold slider sweep (r != 1.0 requires explicit eval_calibration_dataset)
for R in 0.8 1.25; do
  uv run python eval.py --config-name pusht_nadijepa_l2 seed=42 \
    policy="$CKPT" eval.num_eval=50 \
    nadi_plan.threshold_multiplier=$R \
    nadi_plan.eval_calibration_dataset="$HJEPA_HOME/pusht_expert_val.h5" \
    output.dir="eval_r${R}"
done
```

### 3. Offline 3-in-1 Latent X-Ray & Boundary Diagnostics
```bash
uv run python scripts/probe_latents.py \
  --ckpt "$CKPT" \
  --h5 "$HJEPA_HOME/pusht_expert_val.h5" \
  --max-episodes 40 \
  --planning-compute "$HJEPA_HOME/ckpts/pusht/pusht_nadijepa_l2/seed42/eval_cascading/planning_compute.json" \
  --out "$HJEPA_HOME/ckpts/pusht/pusht_nadijepa_l2/seed42/probe_xray.json"
```

---

## Documentation Hub

| Document | Contents |
| :--- | :--- |
| [`docs/README.md`](docs/README.md) | Documentation index & 60-second quickstart |
| [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) | Reverse-chronological research & experiment log (latest at top: decisions, bugs, fixes & next steps) |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Dedicated living benchmark tables (Push-T & FourRoom planning, X-Ray probes, compute & hardware speeds) |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Codebase module map, two-pass U-Net dataflow, Mamba-2 parity & planner design |
| [`docs/TRAINING_AND_ABLATIONS.md`](docs/TRAINING_AND_ABLATIONS.md) | Full ablation matrix (Arms 1a–6), stage-specific LRs, AMP/RoPE settings |
| [`docs/EVAL_AND_PROBING.md`](docs/EVAL_AND_PROBING.md) | Sharded multi-GPU eval, threshold slider sweeps, `planning_compute.json`, and `probe_latents.py` |
| [`docs/KAGGLE_AND_RUNTIMES.md`](docs/KAGGLE_AND_RUNTIMES.md) | Kaggle `T4 x2`, Google Colab, and Linux/SLURM runtime playbooks |
| [`docs/TESTING.md`](docs/TESTING.md) | Automated `pytest` verification suite (93 tests: Phase 0–5, routing/ratio-loss upgrades, and resumable training / diagnostics) |
| [`docs/AUDIT_AND_FIXES.md`](docs/AUDIT_AND_FIXES.md) | Repository & empirical forensic audit log (resolved fixes + open pre-run blockers) |
| [`docs/nadiJEPA.md`](docs/nadiJEPA.md) | Complete unified technical specification (Mamba-2 DC, clamped calibration, split-temp routing, DDP ratio sync, inference slider, and multi-runtime playbook) |
| [`docs/SLURM.md`](docs/SLURM.md) | SLURM cluster launch reference |

---

## Attribution & License

Built on top of [`kevinghst/H-JEPA`](https://github.com/kevinghst/H-JEPA) ([arXiv:2610.06805](https://arxiv.org/abs/2610.06805)), [`galilai-group/stable-worldmodel`](https://github.com/galilai-group/stable-worldmodel), [`lucas-maes/le-wm`](https://github.com/lucas-maes/le-wm), and the Dynamic Chunking / Mamba-2 formulations from [`goombalab/hnet`](https://github.com/goombalab/hnet) and [`state-spaces/mamba`](https://github.com/state-spaces/mamba).

Licensed under the MIT License (see [`LICENSE`](LICENSE)).
