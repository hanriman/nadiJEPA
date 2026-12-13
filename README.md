# NadiJEPA: Pure-U-Net Temporal H-Net Hierarchical JEPA

> **NadiJEPA** (*nadi* — Indonesian for *pulse / heartbeat / adaptive rhythm*) extends [`kevinghst/H-JEPA`](https://github.com/kevinghst/H-JEPA) by replacing fixed upper-level temporal strides with jointly trained **Mamba-2 Dynamic Chunking** (v3 `MomentumSurpriseRouter` with detached surprise scoring and EMA quantile calibration; legacy `CosineRouter` with `L_ratio` gradients), **Causal Segment-Masked Transformer** action pooling, **top-down residual Mamba-2 dechunking** into predictor AdaLN gates, and **cascading asynchronous event-triggered planning** with a training-free **inference-time threshold slider**—while keeping unmodified baseline H-JEPA (Arm 1a) and fixed-stride variable-clip controls (Arm 1b) runnable behind Hydra flags.

---

## Key Capabilities

- **Angular Momentum-Surprise Mamba-2 Routing ($\ell \ge 2$, v3):** Outer 2-layer causal Mamba-2 encoders feed `MomentumSurpriseRouter`, predicting $\hat{y}_t = \text{pred}(h_{t-1})$ without peeking at $a_{t-1}$ and routing on linear angular surprise $\sin(\theta/2) = \sqrt{0.5(1 - \cos)} \in [0, 1]$ with causal `min_chunk_dt=2` debounce (`dt=1 = 0%`) and DDP-synced EMA quantile threshold tracking ($\tau_\ell \in [0.01, 0.90]$, `target_ratio: 3.0` on L2). Legacy v1/v2 `CosineRouter` checkpoints remain supported.
- **4-DOF Unbounded Action Pooling & Duration Prediction:** Single-pass 1-layer Causal Segment-Masked Transformer ($A^{(\ell)}$) with sinusoidal intra-chunk positions, pre-output `LayerNorm(d_model)` + unconstrained 4-DOF linear readout (`final_ln: false`, preserving direction + duration/norm for variable-length chunks), and native PyTorch SDPA, paired with a scalar log-duration head $D^{(\ell)}$.
- **Refreshed `BatchNorm1d` Projectors & Top-Down Slow-to-Fast Feedback:** Variable-clip Arm 1b and NadiJEPA configs keep H-JEPA's `BatchNorm1d(2048)` projectors (preventing Step-0 collinear-background collapse on static-scene ViTs) paired with DDP-synced `refresh_batchnorm_stats()` (`BatchNormRefreshCallback`, zero train/eval drift); strictly causal EMA smoothing and a 1-layer residual Mamba-2 dechunker ($\mathcal{D}_{\text{hnet}}^{(\ell)}$) extrapolate active chunk anchors into lower-level predictor AdaLN gates with exact train–test parity.
- **DDP-Invariant Calibration & Anti-Collapse:** `MomentumSurpriseRouter` decouples boundary scoring from $\mathcal{L}_{\text{ratio}}$ (`ratio_weight = 0.0`, tracking compression via DDP-synced EMA quantiles; legacy `CosineRouter` keeps global count-synced $\mathcal{L}_{\text{ratio}}^{(\ell)}$) alongside per-timestep masked DDP `SIGReg` matching single-GPU global-batch gradients across uneven clip lengths and dynamic chunk counts.
- **Cascading Async Planner, Wakeup Telemetry & Compute Pareto Slider:** Persistent multi-level Mamba-2 caches wake upper levels on router pulses, `sched_fired` timeouts (`min_sched_steps=2, sched_slack=1`), or slow-space surprise (`wake_reason` logged in `planning_compute.json`), and sweep Success Rate vs. Planner TFLOPs at test time via `nadi_plan.threshold_multiplier` without retraining.
- **Motion-Aligned Latent X-Ray & Multi-Runtime Portability:** `scripts/probe_latents.py` measures per-regime `motion_alignment` (`F(move/pause/turn/straight)`, `mov_dt1%`, `speed_score_spearman`), Push-T contact alignment, and FourRoom distractor-teleport boundary rate (`distractor_teleport_immunity`). Runs identically across **Kaggle `T4 x2`** (`16-mixed`, pure-PyTorch SSD fallback, chunked ViT grad checkpointing, `fourroom_full` / `fourroom_mini`), **Google Colab `T4`/`L4`/`A100`**, and **Linux/SLURM** clusters with fail-loud `RESUME_MODE = "fresh" | "require"` locks and live `spt/runs/**/metrics.csv` polling.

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

### Turnkey Cloud Notebooks (34 Total)
- **Kaggle `T4 x2` — End-to-End Small-Dataset Tests (`notebooks/kaggle/test/`):** Single-notebook `Train → Eval → X-Ray → Zip` pipelines producing one downloadable `*_artifacts.zip` in `/kaggle/working/` ([`fourroom_mini_e2e.ipynb`](notebooks/kaggle/test/fourroom_mini_e2e.ipynb) for `fourroom_mini` `250k`, and [`pusht10k_e2e.ipynb`](notebooks/kaggle/test/pusht10k_e2e.ipynb) for `Hanifanrn/pusht-10k` `10k` episodes / `3 ep` with `DATASET_MODE = "pusht10k" | "pusht5k"` and optional `TOTAL_TRANSITIONS` sub-capping).
- **Kaggle `T4 x2` — Official FourRoom Distractors (Split `train/` & `eval/`):**
  - **Training (8 trainable arms):** [`notebooks/kaggle/fourroom/train/`](notebooks/kaggle/fourroom/train/) (`01`, `03`, `05`, `06`, `08`–`11`; 11h graceful commit pause + multi-session resume via `RESUME_MODE = "require"` with automatic `/kaggle/input` discovery)
  - **Evaluation (all 12 arms, incl. official pretrained `04`/`07`/`12` & eval-only `02`):** [`notebooks/kaggle/fourroom/eval/`](notebooks/kaggle/fourroom/eval/) (start with [`eval/04_baseline_l2.ipynb`](notebooks/kaggle/fourroom/eval/04_baseline_l2.ipynb) or [`train/01_nadijepa_l2.ipynb`](notebooks/kaggle/fourroom/train/01_nadijepa_l2.ipynb) → [`eval/01_nadijepa_l2.ipynb`](notebooks/kaggle/fourroom/eval/01_nadijepa_l2.ipynb))
- **Google Colab (`T4` / `L4` / `A100` + Drive) — Official Push-T / `pusht5k` (12 arms `01`–`12`):** [`notebooks/colab/pusht/`](notebooks/colab/pusht/) (lean core matrix: [`01_nadijepa_l2.ipynb`](notebooks/colab/pusht/01_nadijepa_l2.ipynb) → [`02_every_step_replan_l2.ipynb`](notebooks/colab/pusht/02_every_step_replan_l2.ipynb) → [`03_varclip_l2.ipynb`](notebooks/colab/pusht/03_varclip_l2.ipynb) → [`04_baseline_l2.ipynb`](notebooks/colab/pusht/04_baseline_l2.ipynb); defaults to v2 Option A `T1 = 16`, `CLIP_START_STRIDE = 3`, `level1.lr = 8e-5`, explicit single-responsibility cells, strict same-GPU `RESUME_MODE`, and Tier A/B post-session diagnostics)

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

# Full NadiJEPA v3 (L=2 and L=3; Step-0 + EMA-calibrated MomentumSurpriseRouter, BN+refresh)
uv run python main_hjepa.py --config-name pusht_nadijepa_l2 seed=42
uv run python main_hjepa.py --config-name pusht_nadijepa_l3 seed=42
uv run python main_hjepa.py --config-name fourroom_nadijepa_l2 seed=42
uv run python main_hjepa.py --config-name fourroom_nadijepa_l3 seed=42

# Mandatory Control (Arm 1b: fixed-stride H-JEPA + variable-length T1=16, stride=3 loader, 0% episode rejection)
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

# Inference-time threshold slider sweep (r != 1.0 requires explicit eval_calibration_dataset; maps to mean_dt in {4.0, 3.0, 2.5})
for R in 0.75 1.20; do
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
| [`docs/experiment_design.md`](docs/experiment_design.md) | 12-arm experiment matrix (`1a`, `1b`, `2–6`, `4b`), hypotheses, configs & caveats |
| [`docs/EXPERIMENT_LOG.md`](docs/EXPERIMENT_LOG.md) | Reverse-chronological research & experiment log (latest at top: decisions, bugs, fixes & next steps) |
| [`docs/RESULTS.md`](docs/RESULTS.md) | Dedicated living benchmark tables (Push-T & FourRoom planning, X-Ray probes, compute & hardware speeds) |
| [`docs/AUDIT_AND_FIXES.md`](docs/AUDIT_AND_FIXES.md) | Repository & empirical forensic audit log (resolved fixes + v2/v3/full-repo audit fixes) |
| [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) | Codebase module map, two-pass U-Net dataflow, Mamba-2 parity, planner design & **116-test** `pytest` verification suite |
| [`docs/TRAINING_AND_EVAL.md`](docs/TRAINING_AND_EVAL.md) | Ablation matrix (Arms 1a–6), v3 schedules (`T1=16/24`, `stride=3`, `level1.lr=8e-5`), sharded eval, threshold slider & `probe_latents.py` X-Ray |
| [`docs/KAGGLE_AND_RUNTIMES.md`](docs/KAGGLE_AND_RUNTIMES.md) | Kaggle `T4 x2`, Google Colab, and Linux/SLURM runtime playbooks |
| [`docs/nadiJEPA.md`](docs/nadiJEPA.md) | Complete unified technical specification (Phases 0–5 + v2 amendments) |

---

## Attribution & License

Built on top of [`kevinghst/H-JEPA`](https://github.com/kevinghst/H-JEPA) ([arXiv:2610.06805](https://arxiv.org/abs/2610.06805)), [`galilai-group/stable-worldmodel`](https://github.com/galilai-group/stable-worldmodel), [`lucas-maes/le-wm`](https://github.com/lucas-maes/le-wm), and the Dynamic Chunking / Mamba-2 formulations from [`goombalab/hnet`](https://github.com/goombalab/hnet) and [`state-spaces/mamba`](https://github.com/state-spaces/mamba).

Licensed under the MIT License (see [`LICENSE`](LICENSE)).
