# NadiJEPA Documentation

Welcome to the **NadiJEPA** (*Pure-U-Net Temporal H-Net Hierarchical JEPA*) documentation hub.

NadiJEPA extends [`kevinghst/H-JEPA`](https://github.com/kevinghst/H-JEPA) by replacing fixed temporal strides with end-to-end **Mamba-2 Dynamic Chunking**, **Causal Segment-Masked Transformer** action pooling, **top-down residual Mamba-2 dechunking** into predictor AdaLN gates, and **cascading asynchronous event-triggered planning**—while keeping unmodified baseline H-JEPA and fixed-stride variable-clip controls 100% runnable behind Hydra flags.

---

## Documentation Map

| Document | Purpose |
| :--- | :--- |
| **[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)** | **Start here to resume research:** reverse-chronological log (latest at top) of all implementations, decisions, bugs, fixes, forensic checkpoint audits, empirical results scoreboard, and immediate open fixes before the next training run. |
| **[RESULTS.md](RESULTS.md)** | Dedicated living benchmark tables across Push-T and FourRoom Distractors (paper references, reproduced official baselines, NadiJEPA arms, per-seed breakdowns, Latent X-Ray probes, AdaLN ablations, and hardware speed benchmarks). |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | Grounded codebase module map, two-pass recursive U-Net dataflow, dual-backend Mamba-2 state-dict parity, stop-gradient / DDP contracts, and event-space planner design. |
| **[TRAINING_AND_ABLATIONS.md](TRAINING_AND_ABLATIONS.md)** | `uv` installation, Hydra training configs, CLI commands for all unconfounded ablation arms (1a, 1b, 2–6, including uncalibrated fixed-$\tau$), stage-specific LR schedules, `16-mixed` AMP / RoPE notes, and phased Kaggle-to-A100 validation roadmap. |
| **[KAGGLE_AND_RUNTIMES.md](KAGGLE_AND_RUNTIMES.md)** | Multi-runtime playbook for **Kaggle `T4 x2` (FourRoom Distractors)**, **Google Colab `L4`/`A100` (Push-T / `pusht5k`)**, and **Linux/SLURM** clusters (adaptive precision, ViT grad checkpointing, NCCL guards, pipe-safe polling). |
| **[EVAL_AND_PROBING.md](EVAL_AND_PROBING.md)** | Sharded multi-GPU planning evaluation (`eval.py`), inference-time threshold slider ($r \in [0.8, 1.25]$), `planning_compute.json` telemetry, and the Offline 3-in-1 Latent X-Ray + GD Landscape Audit (`scripts/probe_latents.py`). |
| **[TESTING.md](TESTING.md)** | Full Phase 0–5, routing/ratio-loss upgrade, and resumable-training `pytest` verification suite (93 tests: 92 run on CPU/T4 + 1 Ampere CUDA parity test, including 2-rank `gloo` DDP global ratio sync & SIGReg, split-temperature gradient separation, threshold calibration & slider parity, strict same-GPU resume lock / graceful session stop / Kaggle `/kaggle/input` auto-discovery / live & Tier A+B diagnostics, `ExperimentRunner` + 32 per-arm notebook drift/guardrail checks, FourRoom & Push-T Hydra config / probing / download helper tests, `16-mixed` AMP clipping, chunk-checkpointed ViT parity, and planner wakeup). |
| **[AUDIT_AND_FIXES.md](AUDIT_AND_FIXES.md)** | Codebase & empirical forensic audit log documenting all planner, control-parity, DDP, runtime, and Push-T training/router issues (resolved & open), why each invalidates results, fixes applied/planned, and regression tests. |
| **[nadiJEPA.md](nadiJEPA.md)** | Complete unified mathematical & engineering specification (clamped sequential calibration, split-temperature routing, DDP count-synced $\mathcal{L}_{\text{ratio}}$, inference threshold slider, post-audit hardening, and multi-runtime playbook). |
| **[SLURM.md](SLURM.md)** | SLURM cluster launcher reference. |

---

## 60-Second Quickstart (`uv`)

```bash
git clone https://github.com/hanriman/nadiJEPA.git && cd nadiJEPA
uv sync --python 3.11 --extra train --extra pusht --group dev

# Verify all Phase 0–5 unit & 2-rank gloo DDP tests
uv run pytest tests/ -v

# Train NadiJEPA L=2 on Push-T (requires HJEPA_HOME with pusht_expert_{train,val}.h5)
cd h_jepa
uv run python main_hjepa.py --config-name pusht_nadijepa_l2 seed=42
```

For zero-setup GPU experimentation (32 modular per-arm notebooks numbered `01`–`12` in run order, backed by `scripts/notebook_runner.py`):
- **Kaggle `T4 x2` (Official FourRoom Distractors, split `train/` + `eval/`):** [`notebooks/kaggle/fourroom/train/`](../notebooks/kaggle/fourroom/train/) (8 trainable arms; start with [`train/01_nadijepa_l2.ipynb`](../notebooks/kaggle/fourroom/train/01_nadijepa_l2.ipynb)) and [`notebooks/kaggle/fourroom/eval/`](../notebooks/kaggle/fourroom/eval/) (all 12 eval arms, including official pretrained [`eval/04_baseline_l2.ipynb`](../notebooks/kaggle/fourroom/eval/04_baseline_l2.ipynb))
- **Google Colab (Official Push-T or `pusht5k`, `01`–`12`, Google Drive output):** [`notebooks/colab/pusht/`](../notebooks/colab/pusht/) (start with [`01_nadijepa_l2.ipynb`](../notebooks/colab/pusht/01_nadijepa_l2.ipynb) or [`04_baseline_l2.ipynb`](../notebooks/colab/pusht/04_baseline_l2.ipynb))
