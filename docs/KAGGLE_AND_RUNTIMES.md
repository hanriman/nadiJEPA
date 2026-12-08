# Multi-Runtime Playbook (Kaggle `T4 x2`, Google Colab, Linux/SLURM)

NadiJEPA is 100% runtime-agnostic: the exact same codebase and checkpoint format run seamlessly across **Kaggle `T4 x2`**, **Google Colab `L4`/`A100`**, and **Linux/SLURM** clusters.

---

## 1. Runtime Tier Matrix

| Tier | Hardware | Precision (`trainer.precision=auto`) | Mamba-2 (`mamba_backend=auto`) | ViT Checkpointing (`grad_checkpointing=auto`) | Batch Split (`GLOBAL_BATCH_SIZE=128`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Kaggle** *(test/prototype)* | `T4 x2` (15 GB × 2, 12h cap) | `16-mixed` | `pytorch` (chunked SSD) | `encode_chunk_size=128` (`use_reentrant=False`, `< 60 GB`) | `64 / GPU` × 2 GPUs |
| **Google Colab** *(full runs)* | `L4 24 GB` / `A100 40 GB` | `bf16-mixed` | `cuda` (if `mamba-ssm` installed) else `pytorch` | `encode_chunk_size=128` (`use_reentrant=False`, `< 60 GB`) | `128 / GPU` × 1 GPU |
| **Google Colab / Cluster** | `A100 80 GB` / `H100` | `bf16-mixed` | `cuda` (`mamba-ssm`) | `false` (`>= 60 GB`, fastest) | `128 // N_gpus` |

---

## 2. Running on Kaggle `T4 x2` with Official FourRoom Distractors

Use the turnkey notebook **[`notebooks/kaggle/kaggle_fourroom_nadijepa.ipynb`](../notebooks/kaggle/kaggle_fourroom_nadijepa.ipynb)**:

1. **Create / import notebook on Kaggle:** Upload `notebooks/kaggle/kaggle_fourroom_nadijepa.ipynb`.
2. **Notebook Settings:**
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `On` (no tokens or secrets required; public downloads from `jepa-world-models/h-jepa` proceed anonymously)
3. **Why FourRoom Distractors on Kaggle:**
   - The official full FourRoom Distractors dataset (`fourroom_tp35_d1.h5` **4.06 GB** + `fourroom_tp35_d1_val.h5` **0.16 GB** + `fourroom_tp35_cross2_goal75_n50_d1.pt` **0.57 GB**) fits natively inside Kaggle's fast local `/tmp` storage with zero subsetting and requires no MuJoCo/JAX dependencies.
4. **Notebook Flow (Separated Smoke Gate, Actual Training, Per-Cell Timing & Final Zip):**
   - **Cell 1 (Start Timer & Config):** Records `NOTEBOOK_T0` / UTC start timestamp, defines `cell_timer()` / `CELL_TIMINGS`, and selects `ARM` (defaults to `"6_nadijepa_l2"`; one-line switch for official Arm 1a `"1a_lewm"`, `"1a_baseline_l2"`, `"1a_baseline_l3"` with `USE_OFFICIAL_HJEPA_CKPT = True`, mandatory controls `"1b_varclip_l2"`, `"1b_varclip_l3"`, `"6_nadijepa_l3"`, and ablations `"2_no_adaln_l2"` through `"5_every_step_replan_l2"` — Arm 5 automatically reuses Arm 6's trained checkpoint directory and writes to a separate `planning_eval_everystep_*` folder).
   - **Cells 2–5:** Clone repo & idempotent `uv` setup, pre-flight `pytest` gate, download official FourRoom HDF5 + 50-task eval trajectories from `jepa-world-models/h-jepa`, and define shared `run_training()` / `run_eval_and_xray()` helpers.
   - **Cell 6 (Pre-Run Test Gate):** Self-contained 1-epoch sanity check (`100` train batches, `10` val batches, `2` eval tasks, `8` probe episodes) in an isolated `*_test` directory before full training (skip Cell 6 manually to jump straight to Cell 7; automatically skipped when `SKIP_TRAINING = True`).
   - **Cell 7 (Full Training):** Full 7-epoch FourRoom Distractors run over 100% of batches per epoch (or capped via `LIMIT_TRAIN_BATCHES` / `LIMIT_VAL_BATCHES`; `CLIP_START_STRIDE = 5` applied consistently across Arm 1a and Arms 1b/6 to fit cleanly in one 12h Kaggle `T4 x2` session, `GLOBAL_BATCH_SIZE = 128`; set `CLIP_START_STRIDE = 1` for dense paper-parity sliding windows).
   - **Cell 8 (Full Eval & X-Ray):** Sharded 2-GPU FourRoom planning eval (`EVAL_NUM_TASKS = 50`, toggleable to `20`) + Offline Latent X-Ray (`probe_latents.py` with FourRoom `xy`/`distractor0_xy`/`min_distractor_dist` probes and distractor-teleport boundary immunity).
   - **Cell 9 (Final Zip & Timing Summary):** Packages the lean artifact `.zip` (including `logs/train*.log` and `logs/eval*.log`, excluding `*_epoch_*_object.ckpt`, `last.ckpt`, and `lightning_resume/*`) and prints notebook start/end timestamps plus every cell's wall-clock duration.
5. **What the notebook & training loop enforce automatically:**
   - **`16-mixed` AMP gradient clipping parity:** `GradClipModule` in `h_jepa/main_hjepa.py` defers `clip_gradients()` into `on_before_optimizer_step()` whenever `GradScaler` is active so gradients are clipped *after* `scaler.unscale_()` rather than while scaled by `65536x`.
   - **Idempotent `uv` setup:** Guards `.venv` creation with `if not os.path.exists(VENV_PY):`.
   - **Pre-flight `pytest` gate:** Runs `uv run pytest tests/ -v` *before* downloading FourRoom HDF5 files.
   - **Dataset integrity:** Downloads `fourroom_tp35_d1.h5`, `fourroom_tp35_d1_val.h5`, and `SHA256SUMS` to `/tmp/hjepa_data`, verifies SHA-256, fetches `eval_trajs/fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt` into `h_jepa/assets`, and symlinks `/tmp/hjepa_data/ckpts -> /kaggle/working/ckpts`.
   - **Container-safe `T4 x2` DDP:** Sets `NCCL_P2P_DISABLE=1`, `NCCL_SHM_DISABLE=1`, `NCCL_IB_DISABLE=1`, `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, `PYTHONFAULTHANDLER=1`, `+trainer.strategy=ddp`, `+ddp_timeout_sec=600`, `loader.prefetch_factor=2`, and explicitly unsets `PYTORCH_CUDA_ALLOC_CONF` (avoiding PyTorch 2.x + NCCL `expandable_segments` deadlocks).
   - **Pipe-safe execution & live VRAM/error diagnostics:** Redirects training and sharded eval output to log files (`train.log`, `eval_shard{0,1}.log`) with `+trainer.enable_progress_bar=false`, polling `summary.json` `step`/`epoch` plus `nvidia-smi` per-GPU VRAM (`vram=[.../15360]MiB`) every 30s and `chunks/tasks_*.json` every 10s to prevent Jupyter 64 KB pipe deadlocks. Copies `train*.log` into `run_dir` on exit, and strips `TCPStore`/`heartbeatMonitor` noise on failure to surface Rank 0's first traceback and last 100 filtered lines directly.
   - **T4 VRAM & `BatchNorm1d` parity hardening:** Under `grad_checkpointing=auto` on `< 60 GB` GPUs, `ProjectedEncoder` chunks the ViT backbone across `128` valid frames at a time with outer `use_reentrant=False` checkpointing while still running the MLP/`BatchNorm1d` projector once over the full batch, `_finalize_fit_output` drops raw `pixels*` and detaches non-`loss` tensors, and `GradClipModule.on_train_batch_start` invokes `gc.collect()` if residual allocated CUDA memory exceeds `2 GiB`—keeping `GLOBAL_BATCH_SIZE=128` (`64 / GPU`) invariant without cyclic-GC VRAM buildup.
   - **Lean artifact zipping:** Dedicated final cell excludes `*_epoch_*_object.ckpt`, `*/checkpoints/last.ckpt`, and `*/lightning_resume/*`.

> **Recommended 3-Arm Kaggle Order (FourRoom Distractors):**
> 1. Run `ARM = "6_nadijepa_l2"` end-to-end (`Cell 6` smoke gate → `Cell 7` 7-epoch train → `Cell 8` 50-task sharded eval + X-Ray → `Cell 9` `.zip`).
> 2. Switch to `ARM = "5_every_step_replan_l2"` with `SKIP_TRAINING = True` (automatically reuses Arm 6's trained checkpoint for zero-training eval/compute comparison and skips Cell 6).
> 3. Run `ARM = "1b_varclip_l2"` as the fixed-stride variable-clip control (`7` epochs), and evaluate `ARM = "1a_baseline_l2"` with `USE_OFFICIAL_HJEPA_CKPT = True` (0 training compute). Download each Cell 9 `.zip` archive before the 12-hour session expires.

---

## 3. Running on Google Colab (`T4` / `L4` / `A100`) for Push-T

Use the turnkey Colab notebook **[`notebooks/colab/colab_pusht_nadijepa.ipynb`](../notebooks/colab/colab_pusht_nadijepa.ipynb)** (no tokens or secrets required):

- Mounts Google Drive in Cell 1 and stores all persistent checkpoints, eval metrics, Latent X-Ray reports, logs, and lean `.zip` archives under `/content/drive/MyDrive/Document/research/nadiJEPA` (`ckpts/` and `artifacts/`), while keeping `.h5` datasets on fast local Colab SSD (`/content/hjepa_data_{DATASET_MODE}`).
- Single clean `DATASET_MODE` selector: defaults to `"pusht_full"` (original 18,487-episode `quentinll/lewm-pusht` + `jepa-world-models/h-jepa`, `CLIP_START_STRIDE = 1`, `EVAL_NUM_TASKS = 50`) for full training; switch to `"pusht5k"` (`Hanifanrn/pusht-5k`) for a fast 5,000-episode test/prototype run (stored in a separate SSD folder so switching modes never collides).
- Full training runs 100% of batches per epoch by default (`LIMIT_TRAIN_BATCHES = None`, `LIMIT_VAL_BATCHES = None`), preceded by a self-contained **Cell 8 Pre-Run Test Gate** (`1` epoch, `100` train batches, `10` val batches, `2` eval tasks) that you can run before Cell 9 or skip directly.
- Defaults to `USE_OFFICIAL_HJEPA_CKPT = True`: selecting `"1a_lewm"`, `"1a_baseline_l2"`, or `"1a_baseline_l3"` automatically downloads the official pretrained checkpoint + `normalizer.pt` from `jepa-world-models/h-jepa`, skips training (0 training compute), and skips downloading the training HDF5.

For manual CLI runs on Colab:

```bash
# 1. Mount Google Drive for persistent checkpoints, keep datasets on fast local SSD /content/hjepa_data
export HJEPA_HOME=/content/hjepa_data
mkdir -p "$HJEPA_HOME" /content/drive/MyDrive/Document/research/nadiJEPA/ckpts
ln -sfn /content/drive/MyDrive/Document/research/nadiJEPA/ckpts "$HJEPA_HOME/ckpts"

# 2. Clone & install with uv (optionally install mamba-ssm wheel for Ampere+ CUDA acceleration)
git clone https://github.com/hanriman/nadiJEPA.git && cd nadiJEPA
uv sync --python 3.11 --extra train --extra pusht --group dev

# 3. Full 1-GPU training (GLOBAL_BATCH_SIZE=128, clip_start_stride=1, bf16-mixed, NO DDP overhead)
cd h_jepa
uv run python main_hjepa.py \
  --config-name pusht_nadijepa_l2 \
  seed=42 \
  loader.batch_size=128 \
  trainer.devices=1 \
  trainer.precision=auto \
  level1.encoder.grad_checkpointing=auto \
  nadijepa.mamba_backend=auto
```

---

## 4. Running on Multi-GPU Linux / SLURM Clusters

- **Do NOT** disable NCCL P2P/SHM on NVLink clusters.
- When `SLURM_JOB_ID` is present, `main_hjepa.py` automatically enables `spt` requeue checkpointing (while keeping it off on Kaggle/Colab to avoid 266 MiB/epoch `last.ckpt` bloat).
- Keep `GLOBAL_BATCH_SIZE = 128` invariant across $N$ GPUs by passing `loader.batch_size=$((128 / N))`.
- See [SLURM.md](SLURM.md) for upstream `submitit` launcher examples.
