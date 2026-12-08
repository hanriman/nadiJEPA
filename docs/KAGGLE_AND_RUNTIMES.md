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

## 2. Running on Kaggle `T4 x2` with Official FourRoom Distractors (12 Per-Arm Notebooks, Ordered `01`–`12`)

Run notebooks top-to-bottom from **[`notebooks/kaggle/fourroom/`](../notebooks/kaggle/fourroom/)** (`01_nadijepa_l2.ipynb` through `12_baseline_lewm_l1.ipynb`) — all backed by the shared stdlib-only runner [`scripts/notebook_runner.py`](../scripts/notebook_runner.py):

1. **Create / import notebook on Kaggle:** Upload `notebooks/kaggle/fourroom/01_nadijepa_l2.ipynb` first.
2. **Notebook Settings:**
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `On` (no tokens or secrets required; public downloads from `jepa-world-models/h-jepa` proceed anonymously)
3. **Why FourRoom Distractors on Kaggle:**
   - The official full FourRoom Distractors dataset (`fourroom_tp35_d1.h5` **4.06 GB** + `fourroom_tp35_d1_val.h5` **0.16 GB** + `fourroom_tp35_cross2_goal75_n50_d1.pt` **0.57 GB**) fits natively inside Kaggle's fast local `/tmp` storage with zero subsetting and requires no MuJoCo/JAX dependencies.
4. **Simple "Run All" Notebook Flow (5–6 Short Cells):**
   - **Cell 1 (Edit Settings Here):** Clean per-arm config (`SEED`, `MAX_EPOCHS = 7`, `TRAIN_STEPS_PER_EPOCH = "all"`, `VAL_STEPS_PER_EPOCH = "all"`, `CLIP_START_STRIDE = 5`, `GLOBAL_BATCH_SIZE = 128`, `EVAL_NUM_TASKS = 50`, `THRESHOLD_MULTIPLIER = 1.0`, `PROBE_MAX_EPISODES = 40`). To run a ~2-minute end-to-end test, simply set `MAX_EPOCHS = 1`, `TRAIN_STEPS_PER_EPOCH = 100`, `VAL_STEPS_PER_EPOCH = 10`, `EVAL_NUM_TASKS = 2`, `PROBE_MAX_EPISODES = 8` and click **Run All** (partial step-capped runs auto-save into an isolated `*_s100` folder with `resume_every_n_steps=0` so they never overwrite full runs).
   - **Cell 2 (Setup & Pre-Flight):** Clones/pulls repo, initializes `ExperimentRunner`, installs `uv`/`.venv`, and runs `uv run pytest tests/ -v`.
   - **Cell 3 (Download Data):** Calls `runner.download_data()` → [`scripts/data/download_dataset.py`](../scripts/data/download_dataset.py) (verifies SHA-256; skips `fourroom_tp35_d1.h5` automatically on official Arm 1a / Arm 5).
   - **Cell 4 (Train — omitted on Arm 5):** Calls `runner.train()` (`T4 x2` DDP, `GLOBAL_BATCH_SIZE = 128`, `16-mixed`, 30s VRAM polling). Official Arm 1a notebooks default `TRAIN_FROM_SCRATCH = False` (auto-skipped; 0 training compute).
   - **Cell 5 (Eval & X-Ray):** Calls `runner.eval_and_xray()` (sharded 2-GPU FourRoom planning eval + `probe_latents.py` with `xy`/`distractor0_xy`/`min_distractor_dist` probes & distractor-teleport boundary immunity).
   - **Cell 6 (Zip & Summary):** Calls `runner.package_and_summarize(...)` (lean `.zip` excluding `*_epoch_*_object.ckpt`, `last.ckpt`, `lightning_resume/*` + per-cell timing table).
5. **What `ExperimentRunner` & the training loop enforce automatically:**
   - **`16-mixed` AMP gradient clipping parity:** `GradClipModule` in `h_jepa/main_hjepa.py` defers `clip_gradients()` into `on_before_optimizer_step()` whenever `GradScaler` is active so gradients are clipped *after* `scaler.unscale_()` rather than while scaled by `65536x`.
   - **Idempotent `uv` setup:** Guards `.venv` creation with `if not os.path.exists(self.venv_py):`.
   - **Pre-flight `pytest` gate:** Runs `uv run pytest tests/ -v` *before* downloading FourRoom HDF5 files.
   - **Container-safe `T4 x2` DDP:** Sets `NCCL_P2P_DISABLE=1`, `NCCL_SHM_DISABLE=1`, `NCCL_IB_DISABLE=1`, `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, `PYTHONFAULTHANDLER=1`, `+trainer.strategy=ddp`, `+ddp_timeout_sec=600`, `loader.prefetch_factor=2`, and explicitly unsets `PYTORCH_CUDA_ALLOC_CONF` (avoiding PyTorch 2.x + NCCL `expandable_segments` deadlocks).
   - **Pipe-safe execution & live VRAM/error diagnostics:** Redirects training and sharded eval output to log files (`train.log`, `eval_shard{0,1}.log`) with `+trainer.enable_progress_bar=false`, polling `summary.json` `step`/`epoch` plus `nvidia-smi` per-GPU VRAM (`vram=[.../15360]MiB`) every 30s and `chunks/tasks_*.json` every 10s to prevent Jupyter 64 KB pipe deadlocks. Copies `train.log` into `run_dir` on exit, and strips `TCPStore`/`heartbeatMonitor` noise on failure to surface Rank 0's first traceback and last 100 filtered lines directly.
   - **T4 VRAM & `BatchNorm1d` parity hardening:** Under `grad_checkpointing=auto` on `< 60 GB` GPUs, `ProjectedEncoder` chunks the ViT backbone across `128` valid frames at a time with outer `use_reentrant=False` checkpointing while still running the MLP/`BatchNorm1d` projector once over the full batch, `_finalize_fit_output` drops raw `pixels*` and detaches non-`loss` tensors during **both training and validation** (keeping T4 VRAM flat at `~6.3 GiB` without `+4.7 GiB` validation spikes), and `GradClipModule.on_train_batch_start` invokes `gc.collect()` if residual allocated CUDA memory exceeds `2 GiB`—keeping `GLOBAL_BATCH_SIZE=128` (`64 / GPU`) invariant without cyclic-GC VRAM buildup.
   - **Lean artifact zipping:** Excludes `*_epoch_*_object.ckpt`, `*/checkpoints/last.ckpt`, and `*/lightning_resume/*`.

> **Recommended Run Order (Matches Filenames `01` → `12`):**
> 1. `01_nadijepa_l2.ipynb` (first a quick `MAX_EPOCHS=1, TRAIN_STEPS_PER_EPOCH=100, VAL_STEPS_PER_EPOCH=10, EVAL_NUM_TASKS=2` **Run All**, then full `MAX_EPOCHS=7, TRAIN_STEPS_PER_EPOCH="all", EVAL_NUM_TASKS=50`).
> 2. `02_every_step_replan_l2.ipynb` (eval-only; reuses `01`'s trained checkpoint for zero-training eval/compute comparison).
> 3. `03_varclip_l2.ipynb` (mandatory fixed-stride control) and `04_baseline_l2.ipynb` (`TRAIN_FROM_SCRATCH = False`, official pretrained checkpoint).
> 4. Continue sequentially through `05`–`07` (L=3 depth scaling) and `08`–`12` (ablations + LeWM L=1 anchor). Download each `.zip` archive before the 12-hour session expires.

---

## 3. Running on Google Colab (`T4` / `L4` / `A100`) for Push-T (12 Per-Arm Notebooks, Ordered `01`–`12`)

Run notebooks top-to-bottom from **[`notebooks/colab/pusht/`](../notebooks/colab/pusht/)** (same `01`–`12` filenames as Kaggle, powered by [`scripts/notebook_runner.py`](../scripts/notebook_runner.py), zero tokens required):

- Mounts Google Drive in Cell 1 and stores all persistent checkpoints, eval metrics, Latent X-Ray reports, logs, and lean `.zip` archives under `/content/drive/MyDrive/Document/research/nadiJEPA` (`ckpts/` and `artifacts/`), while keeping `.h5` datasets on fast local Colab SSD (`/content/hjepa_data_{DATASET_MODE}`).
- Single clean `DATASET_MODE` selector: defaults to `"pusht_full"` (original 18,487-episode `quentinll/lewm-pusht` + `jepa-world-models/h-jepa`, `EVAL_NUM_TASKS = 50`) for full training; switch to `"pusht5k"` (`Hanifanrn/pusht-5k`) for a fast 5,000-episode test/prototype run (stored in a separate SSD folder so switching modes never collides).
- Compute-fair `CLIP_START_STRIDE` defaults: all `T1 = 32` arms (`01, 03, 05, 06, 08–11`) default to **`CLIP_START_STRIDE = 5`** (with `ep % 5` phase rotation in `HDF5Dataset`, giving `32/5 = 6.4` ViT frame-passes/raw frame/epoch vs. original H-JEPA's `7/1 = 7.0`—**5× faster** and ~6–9.5h on `A100 80 GB`), while Arm 1a (`04, 07, 12`, `T1 = 7`) defaults to `CLIP_START_STRIDE = 1`.
- **Lean Push-T Colab Matrix:** You only need **2 paid A100 training runs** (`01_nadijepa_l2.ipynb` + `03_varclip_l2.ipynb`) plus **free evals** (`02_every_step_replan_l2.ipynb`, `04_baseline_l2.ipynb`, `12_baseline_lewm_l1.ipynb`, and `THRESHOLD_MULTIPLIER = 0.8, 1.25` slider sweeps); run `L=3` depth scaling and 1-seed ablations (`05`–`11`) on FourRoom using free Kaggle `T4 x2`.
- Full training runs 100% of steps per epoch by default (`TRAIN_STEPS_PER_EPOCH = "all"`, `VAL_STEPS_PER_EPOCH = "all"`). To verify end-to-end before a long run, set `MAX_EPOCHS = 1`, `TRAIN_STEPS_PER_EPOCH = 100`, `VAL_STEPS_PER_EPOCH = 10`, `EVAL_NUM_TASKS = 2`, `PROBE_MAX_EPISODES = 8` and click **Run All** (auto-isolated into `*_s100/`).
- Official Arm 1a notebooks (`04_baseline_l2.ipynb`, `07_baseline_l3.ipynb`, `12_baseline_lewm_l1.ipynb`) default to `TRAIN_FROM_SCRATCH = False` (downloads official pretrained checkpoint + `normalizer.pt` from `jepa-world-models/h-jepa`, 0 training compute). `02_every_step_replan_l2.ipynb` omits the training cell entirely and reuses `01_nadijepa_l2.ipynb`'s checkpoint on Google Drive.
- Regenerate or check notebook sync at any time with `uv run python scripts/generate_notebooks.py --check`.

For manual CLI runs on Colab:

```bash
# 1. Mount Google Drive for persistent checkpoints, keep datasets on fast local SSD /content/hjepa_data
export HJEPA_HOME=/content/hjepa_data
mkdir -p "$HJEPA_HOME" /content/drive/MyDrive/Document/research/nadiJEPA/ckpts
ln -sfn /content/drive/MyDrive/Document/research/nadiJEPA/ckpts "$HJEPA_HOME/ckpts"

# 2. Clone & install with uv (optionally install mamba-ssm wheel for Ampere+ CUDA acceleration)
git clone https://github.com/hanriman/nadiJEPA.git && cd nadiJEPA
uv sync --python 3.11 --extra train --extra pusht --group dev

# 3. Full 1-GPU training (GLOBAL_BATCH_SIZE=128, clip_start_stride=5 compute-matched, bf16-mixed, NO DDP overhead)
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
