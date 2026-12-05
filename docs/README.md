# NadiJEPA Documentation

Welcome to the **NadiJEPA** (*Pure-U-Net Temporal H-Net Hierarchical JEPA*) documentation hub.

NadiJEPA extends [`kevinghst/H-JEPA`](https://github.com/kevinghst/H-JEPA) by replacing fixed temporal strides with end-to-end **Mamba-2 Dynamic Chunking**, **Causal Segment-Masked Transformer** action pooling, **top-down residual Mamba-2 dechunking** into predictor AdaLN gates, and **cascading asynchronous event-triggered planning**—while keeping unmodified baseline H-JEPA and fixed-stride variable-clip controls 100% runnable behind Hydra flags.

---

## Documentation Map

| Document | Purpose |
| :--- | :--- |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | Grounded codebase module map, two-pass recursive U-Net dataflow, dual-backend Mamba-2 state-dict parity, stop-gradient / DDP contracts, and event-space planner design. |
| **[TRAINING_AND_ABLATIONS.md](TRAINING_AND_ABLATIONS.md)** | `uv` installation, Hydra training configs, CLI commands for all 6 unconfounded ablation arms (1a, 1b, 2–6), stage-specific LR schedules, `16-mixed` AMP / RoPE notes, and phased Kaggle-to-A100 validation roadmap. |
| **[KAGGLE_AND_RUNTIMES.md](KAGGLE_AND_RUNTIMES.md)** | Multi-runtime playbook for **Kaggle `T4 x2` (`Hanifanrn/pusht-5k`)**, **Google Colab `L4`/`A100`**, and **Linux/SLURM** clusters (adaptive precision, ViT grad checkpointing, NCCL guards, pipe-safe polling). |
| **[EVAL_AND_PROBING.md](EVAL_AND_PROBING.md)** | Sharded multi-GPU planning evaluation (`eval.py`), `planning_compute.json` telemetry, and the Offline 3-in-1 Latent X-Ray + GD Landscape Audit (`scripts/probe_latents.py`). |
| **[TESTING.md](TESTING.md)** | Full Phase 0–5 `pytest` verification suite (66 tests including 2-rank `gloo` DDP, `16-mixed` AMP clipping & non-finite guards, chunk-checkpointed ViT parity, $K_\ell=1$ degenerate batches, `BatchNorm1d` padding invariance, causality, gradient isolation, and planner wakeup). |
| **[AUDIT_AND_FIXES.md](AUDIT_AND_FIXES.md)** | Codebase audit log documenting all planner, control-parity, DDP, and probing bugs found, why each could invalidate results, fixes applied, and regression tests. |
| **[nadiJEPA.md](nadiJEPA.md)** | Complete mathematical & engineering specification with post-audit hardening amendments. |
| **[RESULTS.md](RESULTS.md)** | Upstream H-JEPA published benchmark reference tables. |
| **[SLURM.md](SLURM.md)** | Upstream H-JEPA SLURM launcher reference. |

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

For zero-setup GPU experimentation:
- **Kaggle `T4 x2` (`Hanifanrn/pusht-5k`):** [`notebooks/kaggle/kaggle_pusht5k_nadijepa.ipynb`](../notebooks/kaggle/kaggle_pusht5k_nadijepa.ipynb)
- **Google Colab (with Google Drive output):** [`notebooks/colab/colab_pusht_nadijepa.ipynb`](../notebooks/colab/colab_pusht_nadijepa.ipynb)
