# NadiJEPA Documentation

Welcome to the **NadiJEPA** (*Pure-U-Net Temporal H-Net Hierarchical JEPA*) documentation hub.

NadiJEPA extends [`kevinghst/H-JEPA`](https://github.com/kevinghst/H-JEPA) by replacing fixed temporal strides with jointly trained **Mamba-2 Dynamic Chunking** (detached Momentum-Surprise scoring + EMA quantile calibration in v3; legacy `CosineRouter` retains `L_ratio` gradients), **Causal Segment-Masked Transformer** action pooling, **top-down residual Mamba-2 dechunking** into predictor AdaLN gates, and **cascading asynchronous event-triggered planning**—while keeping unmodified baseline H-JEPA and fixed-stride variable-clip controls 100% runnable behind Hydra flags.

---

## Documentation Map

| Document | Purpose |
| :--- | :--- |
| **[experiment_design.md](experiment_design.md)** | Streamlined **3-RQ exploratory design** with **Two-Tier Baseline Framing** (`1a` zero-training official anchor + `1b` matched control), Two-Phase execution plan (`fourroom_mini` gate → `fourroom_full` + `pusht_full`), and 12-arm config reference. |
| **[EXPERIMENT_LOG.md](EXPERIMENT_LOG.md)** | **Start here to resume research:** reverse-chronological log (latest at top) of all implementations, decisions, bugs, fixes, forensic checkpoint audits, and handoff status. |
| **[RESULTS.md](RESULTS.md)** | Dedicated living benchmark tables across Push-T and FourRoom Distractors (paper references, reproduced official baselines, NadiJEPA arms, per-seed breakdowns, Latent X-Ray probes, AdaLN ablations, and hardware speed benchmarks). |
| **[AUDIT_AND_FIXES.md](AUDIT_AND_FIXES.md)** | Codebase & empirical forensic audit log documenting all planner, control-parity, DDP, runtime, Push-T v1 (`§9`), FourRoom-Mini v2 / NadiJEPA v3 (`§10`), and full-repo remediation (`§11`) root causes and fixes. |
| **[ARCHITECTURE.md](ARCHITECTURE.md)** | Grounded codebase module map, two-pass recursive U-Net dataflow, dual-backend Mamba-2 state-dict parity, DDP/AMP contracts, event-space planner, and full **127-test** `pytest` verification suite (`126 passed, 1 skipped`). |
| **[TRAINING_AND_EVAL.md](TRAINING_AND_EVAL.md)** | `uv` setup, Hydra configs, all 12 experimental arms (`1a`, `1b`, `2–6`, `4b`) + targeted `1b_varclip_s3_l2`, v3 schedules (`BatchNorm1d` + `BatchNormRefreshCallback`, `MomentumSurpriseRouter`, `T1=16/24`, `stride=3`, `ratio_weight=0.0`), phased validation roadmap, sharded multi-GPU `eval.py`, threshold slider ($r \in \{0.75, 1.0, 1.20\}$), `planning_compute.json` (`wake_reason`), and `probe_latents.py` X-Ray schema (`motion_alignment`). |
| **[KAGGLE_AND_RUNTIMES.md](KAGGLE_AND_RUNTIMES.md)** | Multi-runtime playbook for **Kaggle `T4 x2` (FourRoom)**, **Google Colab `L4`/`A100` (Push-T / `pusht5k`)**, and **Linux/SLURM** clusters. |
| **[nadiJEPA.md](nadiJEPA.md)** | Complete unified mathematical & engineering specification (Phases 0–5 + v2/v3 amendments). |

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

For zero-setup GPU experimentation (**6 consolidated parameterized notebooks** backed by `scripts/notebook_runner.py`, see [experiment_design.md](experiment_design.md#4-notebook-directory-guide-6-consolidated-notebooks)):
- **Kaggle `T4 x2` (`16-mixed`) Stage 0 Mini & E2E Tests (`notebooks/kaggle/test/`):** [`fourroom_mini_e2e.ipynb`](../notebooks/kaggle/test/fourroom_mini_e2e.ipynb) (`fourroom_mini` `250k`) and [`pusht10k_e2e.ipynb`](../notebooks/kaggle/test/pusht10k_e2e.ipynb) (`Hanifanrn/pusht-10k`) run `Train → Eval → X-Ray → Zip` in one commit.
- **Google Colab (`L4` / `A100` `bf16-mixed` + Drive) Official Full FourRoom (`notebooks/colab/fourroom/`):** [`fourroom_train.ipynb`](../notebooks/colab/fourroom/fourroom_train.ipynb) trains any FourRoom `ARM` (`1M` transitions) in `bf16-mixed` parity with Official H-JEPA + Tier A/B gate; [`fourroom_eval.ipynb`](../notebooks/colab/fourroom/fourroom_eval.ipynb) runs 50-task FP32 eval, detailed compute/X-Ray reporting, RQ2 sweeps, and `1a` anchors.
- **Google Colab (`L4` / `A100` `bf16-mixed` + Drive) Official Full Push-T (`notebooks/colab/pusht/`):** [`pusht_train.ipynb`](../notebooks/colab/pusht/pusht_train.ipynb) trains any Push-T `ARM` with Drive resume + diagnostics; [`pusht_eval.ipynb`](../notebooks/colab/pusht/pusht_eval.ipynb) runs eval, RQ2 sweeps, `1a` anchors, and detailed Compute/X-Ray reporting.
