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

## 2. Running on Kaggle `T4 x2` with Official FourRoom Distractors (Split `train/` & `eval/` Notebooks)

Kaggle notebooks are split into dedicated training and evaluation folders under **[`notebooks/kaggle/fourroom/`](../notebooks/kaggle/fourroom/)** — **8 training notebooks** (`train/` for the 8 trainable arms `01`, `03`, `05`, `06`, `08`, `09`, `10`, `11`; official H-JEPA/LeWM baselines `04`, `07`, `12` use official pretrained checkpoints directly in `eval/` and `02` reuses `01`'s checkpoint) and **12 evaluation notebooks** (`eval/01_nadijepa_l2.ipynb` through `eval/12_baseline_lewm_l1.ipynb`) — all powered by [`scripts/notebook_runner.py`](../scripts/notebook_runner.py):

1. **Notebook Settings (both `train/` and `eval/`):**
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `On` (zero tokens or secrets required; public downloads from `jepa-world-models/h-jepa` proceed anonymously)
2. **Why Split `train/` & `eval/` for Kaggle "Save & Run All (Commit)":**
   - Kaggle commits have a hard **12-hour** wall-clock timeout. Every `train/` notebook sets **`MAX_SESSION_MINUTES = None`** (control per-session duration cleanly via `MAX_EPOCHS` or `MAX_SESSION_EPOCHS`) and **`RESUME_EVERY_N_MINUTES = 15`** so pausing commits `/kaggle/working/ckpts/.../lightning_resume/last.ckpt` + `resume_fingerprint.json` + `train_status.json`.
   - **Session 1 (`train/`):** Keep `RESUME_MODE = "fresh"` with no prior output attached under **Add Input**, and click **Save & Run All** (`CLIP_START_STRIDE = 3`, `T1 = 16` typically finishes 7 FourRoom epochs in a single `~6.5–8h` commit).
   - **Session 2+ (`train/`, if paused):** Attach the previous version's output under **Add Input**, set `RESUME_MODE = "require"`, and click **Save & Run All** (input path is auto-discovered from `/kaggle/input`). Validation runs **before** downloading the 4.06 GB FourRoom HDF5 and fails loud if `last.ckpt` is missing, multiple conflicting inputs are attached, or hardware/schedule parameters changed.
   - **Evaluation (`eval/`):** Once `train/` reports `TRAINING COMPLETE`, attach its output under **Add Input** to the matching `eval/<arm>.ipynb` notebook (auto-discovers the checkpoint, skips downloading the 4.06 GB training HDF5, verifies `*_object.ckpt` **before** downloading val data, runs 2-GPU sharded Planning Eval + Offline Latent X-Ray, and writes the lean artifact `.zip`). For official pretrained Arm 1a baselines (`eval/04_baseline_l2.ipynb`, `eval/07_baseline_l3.ipynb`, `eval/12_baseline_lewm_l1.ipynb`), leave **Add Input** empty to download the official checkpoint directly (0 training compute).
3. **Training Notebook Flow (`train/`, 8 Single-Responsibility Cells):**
   - **Cell 1 (Edit Settings Here):** `SEED`, `DATASET_MODE = "fourroom_full"` (1M transitions, paper parity) or `"fourroom_mini"` (`250,000` deterministic transitions with isolated `fourroommini_*` checkpoints for fast `~2.5–3.5h` A/B checks; recommend `CLIP_START_STRIDE = 2, MAX_EPOCHS = 10`), `MAX_EPOCHS = 7` (keep fixed across resumed sessions for exact cosine LR), `TRAIN_STEPS_PER_EPOCH = "all"`, `VAL_STEPS_PER_EPOCH = "all"`, `CLIP_START_STRIDE = 3`, `GLOBAL_BATCH_SIZE = 128`, `RESUME_MODE = "fresh" | "require"`, `RESUME_EVERY_N_MINUTES = 15`, `MAX_SESSION_MINUTES = None`, `MAX_SESSION_EPOCHS = None`, `SESSION_XRAY_EPISODES = 16`, `SESSION_EVAL_TASKS = 2`.
   - **Cell 2 (Setup):** Clones/pulls repo, initializes `ExperimentRunner(mode="train")`, and runs `runner.setup_env()`.
   - **Cell 3 (Validate & Restore):** Explicit fail-loud resume/hardware check (`runner.validate_resume_state()`) + Kaggle input restore (`runner.restore_kaggle_input()`) — runs *before* pytest and *before* downloading data.
   - **Cell 4 (Pre-Flight):** Runs `runner.run_preflight_tests()`.
   - **Cell 5 (Download Data):** Pure dataset download (`runner.download_data()` → `fourroom_tp35_d1.h5` 4.06 GB).
   - **Cell 6 (Train):** Runs `runner.train()` (`T4 x2` DDP, `GLOBAL_BATCH_SIZE = 128`, `16-mixed`, live scalar polling + epoch-end summary table, 15-min atomic resume saves).
   - **Cell 7 (Post-Session Diagnostics):** Runs `runner.run_session_diagnostics()` — Tier B 2-task mini planning eval + Tier A 16-episode Latent X-Ray + automatic `OK`/`WARNING` health flags (on paused epoch checkpoint OR final checkpoint on Kaggle `train/`).
   - **Cell 8 (Commit Summary):** Calls `runner.summarize_train_session(...)` printing exact next-step instructions (`PAUSED` vs `COMPLETED`) and session timings.
4. **Evaluation Notebook Flow (`eval/`, 8 Single-Responsibility Cells):**
   - **Cell 1 (Edit Settings Here):** `SEED`, `DATASET_MODE = "fourroom_full" | "fourroom_mini"` (must match the training notebook so `/kaggle/input` auto-discovers `fourroom_*` vs. `fourroommini_*`), `EVAL_NUM_TASKS = 50`, `THRESHOLD_MULTIPLIER = 1.0`, `PROBE_MAX_EPISODES = 40`.
   - **Cell 2 (Setup):** Clones/pulls repo, initializes `ExperimentRunner(mode="eval")`, and runs `runner.setup_env()`.
   - **Cell 3 (Verify & Restore):** Explicit checkpoint verification (`runner.validate_resume_state()`) + Kaggle input restore (`runner.restore_kaggle_input()`).
   - **Cell 4 (Pre-Flight):** Runs `runner.run_preflight_tests()`.
   - **Cell 5 (Download Val Data):** Pure val HDF5 + 50-task eval suite download (skips 4.06 GB training HDF5).
   - **Cell 6 (Planning Eval):** Sharded 2-GPU FourRoom planning eval (`runner.run_eval()`).
   - **Cell 7 (Latent X-Ray):** Offline 3-in-1 Latent X-Ray (`runner.run_xray()`).
   - **Cell 8 (Zip & Summary):** Lean artifact `.zip` (including lightweight `session_diagnostics/` JSON/YAML reports) + per-cell timing summary.
5. **What `ExperimentRunner` & the training loop enforce automatically:**
   - **`16-mixed` AMP gradient clipping parity:** `GradClipModule` in `h_jepa/main_hjepa.py` defers `clip_gradients()` into `on_before_optimizer_step()` whenever `GradScaler` is active so gradients are clipped *after* `scaler.unscale_()` rather than while scaled by `65536x`.
   - **Idempotent `uv` setup:** Guards `.venv` creation with `if not os.path.exists(self.venv_py):`.
   - **Pre-flight `pytest` gate:** Runs `uv run pytest tests/ -v` *before* downloading FourRoom HDF5 files.
   - **Container-safe `T4 x2` DDP:** Sets `NCCL_P2P_DISABLE=1`, `NCCL_SHM_DISABLE=1`, `NCCL_IB_DISABLE=1`, `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, `PYTHONFAULTHANDLER=1`, `+trainer.strategy=ddp`, `+ddp_timeout_sec=600`, `loader.prefetch_factor=2`, and explicitly unsets `PYTORCH_CUDA_ALLOC_CONF` (avoiding PyTorch 2.x + NCCL `expandable_segments` deadlocks).
   - **Pipe-safe execution & live VRAM/scalar/error diagnostics:** Redirects training and sharded eval output to log files (`train.log`, `eval_shard{0,1}.log`) with `+trainer.enable_progress_bar=false`, polling live `spt/runs/**/summary.json` (`step`, `epoch`, `loss`, `pred1`, `pred2`, `surp2`, `dec2`, `erank`, `F2`, `clen`, `tau2` via `fit/router_tau_2`) merged with `metrics.csv` plus `nvidia-smi` per-GPU VRAM (`vram=[.../15360]MiB`) every 30s and `chunks/tasks_*.json` every 10s to prevent Jupyter 64 KB pipe deadlocks. Copies `train.log` into `run_dir` on exit, and strips `TCPStore`/`heartbeatMonitor` noise on failure to surface Rank 0's first traceback and last 100 filtered lines directly.
   - **T4 VRAM & projector parity hardening:** Under `grad_checkpointing=auto` on `< 60 GB` GPUs, `ProjectedEncoder` chunks the ViT backbone across `128` valid frames at a time with outer `use_reentrant=False` checkpointing while still running the `BatchNorm1d` MLP projector once over the full batch, `BatchNormRefreshCallback` runs a ~2s `no_grad()` DDP-synced cumulative BN running-stats refresh before every `validate()` / router calibration / checkpoint dump (zero Ep 0–5 `val_p1` drift and zero Step-0 collinear-background collapse), `_finalize_fit_output` drops raw `pixels*` and detaches non-`loss` tensors during **both training and validation** (keeping Kaggle `T4 x2` VRAM flat at `~5.4 GiB` on FourRoom and `~6.3 GiB` on Push-T without validation spikes), and `GradClipModule.on_train_batch_start` invokes `gc.collect()` if residual allocated CUDA memory exceeds `2 GiB`—keeping `GLOBAL_BATCH_SIZE=128` (`64 / GPU`) invariant without cyclic-GC VRAM buildup.
   - **Lean artifact zipping:** Excludes `*_epoch_*_object.ckpt`, `*/checkpoints/last.ckpt`, and `*/lightning_resume/*`.

> **Recommended Run Order (Matches Filenames `01` → `12`):**
> 1. `01_nadijepa_l2.ipynb` (first a quick `MAX_EPOCHS=1, TRAIN_STEPS_PER_EPOCH=100, VAL_STEPS_PER_EPOCH=10, EVAL_NUM_TASKS=2` **Run All**, then full `MAX_EPOCHS=7, TRAIN_STEPS_PER_EPOCH="all", EVAL_NUM_TASKS=50`).
> 2. `02_every_step_replan_l2.ipynb` (eval-only; reuses `01`'s trained checkpoint for zero-training eval/compute comparison).
> 3. `03_varclip_l2.ipynb` (mandatory fixed-stride control) and `04_baseline_l2.ipynb` (`TRAIN_FROM_SCRATCH = False`, official pretrained checkpoint).
> 4. Continue sequentially through `05`–`07` (L=3 depth scaling) and `08`–`12` (ablations + LeWM L=1 anchor). Download each `.zip` archive before the 12-hour session expires.

### 2.1 Single-Notebook End-to-End Small-Dataset Tests (`notebooks/kaggle/test/`)

For rapid single-commit experiments on small datasets (`Train → Eval → X-Ray → Zip` in **10 cells** with `ExperimentRunner(..., mode="full")`), use [`notebooks/kaggle/test/`](../notebooks/kaggle/test/):
- **[`fourroom_mini_e2e.ipynb`](../notebooks/kaggle/test/fourroom_mini_e2e.ipynb):** Defaults to `ENV = "fourroom"`, `ARM = "6_nadijepa_l2"`, `DATASET_MODE = "fourroom_mini"`, `TOTAL_TRANSITIONS = None` (auto-resolves to `250_000` for `fourroom_mini`, or `1_000_000` if switched to `fourroom_full`), `CLIP_START_STRIDE = 2`, `MAX_EPOCHS = 7`, `MAX_SESSION_MINUTES = None`.
- **[`pusht10k_e2e.ipynb`](../notebooks/kaggle/test/pusht10k_e2e.ipynb):** Defaults to `ENV = "pusht"`, `ARM = "6_nadijepa_l2"`, `DATASET_MODE = "pusht10k"` (`Hanifanrn/pusht-10k`, `10,000` episodes / `1.25M` transitions, `7.76 GB` `.zst` pre-augmented with `block_ori`; also supports `"pusht5k"` or `"pusht_full"`), `TOTAL_TRANSITIONS = None` (or set e.g. `250_000` / `10_000` to sub-cap into `*_n{TOTAL_TRANSITIONS}`), `CLIP_START_STRIDE = 3`, `MAX_EPOCHS = 3` (`~8.3k` steps, ~8–8.5h total including Eval/X-Ray/Zip), `MAX_SESSION_MINUTES = None`.
- **Single Download:** Cell 10 writes a lean `*_artifacts.zip` directly into `/kaggle/working/` (checkpoints, TensorBoard/CSV logs, `eval/`, `xray/`), omitting `*_epoch_*_object.ckpt` and `lightning_resume/*`. Both notebooks also allow switching `ARM` (e.g., `"1b_varclip_l2"`).

---

## 3. Running on Google Colab (`T4` / `L4` / `A100`) for Push-T (12 Per-Arm Notebooks, Ordered `01`–`12`)

Run notebooks top-to-bottom from **[`notebooks/colab/pusht/`](../notebooks/colab/pusht/)** (same `01`–`12` filenames as Kaggle, powered by [`scripts/notebook_runner.py`](../scripts/notebook_runner.py), zero tokens required):

- Mounts Google Drive in Cell 1 (fails loud if `/content/drive/MyDrive` is not mounted) and stores all persistent checkpoints, eval metrics, Latent X-Ray reports, session logs, and lean `.zip` archives under `/content/drive/MyDrive/Document/research/nadiJEPA` (`ckpts/` and `artifacts/`), while keeping `.h5` datasets on fast local Colab SSD (`/content/hjepa_data_{DATASET_MODE}`).
- **Strict Same-GPU Multi-Session Resume (No GPU Mixing, Validated Before Download):**
  - Keep `MAX_EPOCHS` fixed to the final target (`9` for Push-T) across every session to preserve the exact `LinearWarmupCosineAnnealingLR` schedule.
  - Control per-session duration with `MAX_SESSION_EPOCHS` (per-session count, e.g. `MAX_SESSION_EPOCHS = 2` for ~6.4h `L4` chunks — leave it as `2` every session!) and/or `MAX_SESSION_MINUTES`; `RESUME_EVERY_N_MINUTES = 15` saves atomic Drive checkpoints in the background so unexpected disconnects lose ≤15 min.
  - **Session 1:** `RESUME_MODE = "fresh"` (fails loud *before* downloading data if checkpoints already exist in `RUN_DIR`, preventing accidental overwrite).
  - **Session 2+:** Switch to `RESUME_MODE = "require"` and reconnect to the **same GPU type** (`L4` → `L4`, `T4` → `T4`). Dedicated **Cell 4 (`runner.validate_resume_state()`)** checks `lightning_resume/last.ckpt` and `resume_fingerprint.json` (`gpu_name`, `gpu_count`, `precision`, `mamba_backend`, `global_batch_size`, `clip_start_stride`, `max_epochs`, `seed`) and fails loud *before* pre-flight pytest and *before* downloading Push-T.
  - **Live & Post-Session Diagnostics:** `runner.train()` reads `spt/runs/**/metrics.csv` and surfaces live scalars (`loss`, `pred1`, `pred2`, `erank`, `F2`, `clen`, `dec2`, `rat2`, `tau2`) in every 30s status line plus an epoch-end train-vs-val summary table; when a session pauses (`MAX_SESSION_EPOCHS` / `MAX_SESSION_MINUTES`), dedicated **Cell 8 (`runner.run_session_diagnostics()`)** runs Tier B (2-task mini planning eval) + Tier A (16-episode Latent X-Ray with `router_motion_l2` motion/turn/pause health flags) + `OK`/`WARNING` health flags on the latest `*_epoch_{e}_object.ckpt`, while Cells 9–11 cleanly skip final eval/X-Ray/zip. Once the final epoch finishes (`9/9`), Cells 9–11 automatically run final `run_eval()`, `run_xray()`, and `package_and_summarize()` (including lightweight `session_diagnostics/` reports in the `.zip`).
- **Measured & Estimated Cloud Benchmarks (`GLOBAL_BATCH_SIZE = 128`, NadiJEPA L=2):**
  - **Measured FourRoom-Mini v2 (`fourroom_mini`, `CLIP_START_STRIDE=2`, 7 ep, Kaggle `T4 x2` `16-mixed`):** `~2.92 s/step` (`6,503` steps), flat `~5.4 / 15.3 GiB` VRAM, `5.4h` training (`last.ckpt` 203.5 MiB saved in `1.49s`).
  - **Measured Push-T v1 (`T1=32, CLIP_START_STRIDE=5`, Colab `L4` 24 GB, `bf16-mixed`):** `~2.7 s/step`, `~6.5 / 23.0 GiB` VRAM, `24.1h` total over 9 full epochs (`27,864` optimizer steps across 3 L4 sessions).
  - **Expected v3 (`T1=16, CLIP_START_STRIDE=3`, Colab `L4`):** `~46,440` Push-T steps (`1.67×` more updates), estimated `~20–24h` total (`~3–4` L4 sessions with `MAX_SESSION_EPOCHS = 2`). *(Optionally use `CLIP_START_STRIDE = 2` for `~69.7k` steps / `~33–36h`, or `1` for `~139k` steps / `~60–72h`.)*
  - **Colab `T4` (15 GB, `16-mixed`):** **50-task FP32 Push-T Planning Eval (`04_baseline_l2`) measured `~36.1 min/seed`** (`eval.py` runs pure IEEE `float32` without autocast, so running standalone Push-T evals on `T4` in parallel while reserving `L4` for training preserves FP32 math parity and uniform wall-clock eval timings).
- Single clean `DATASET_MODE` selector: defaults to `"pusht_full"` (original 18,487-episode `quentinll/lewm-pusht` + `jepa-world-models/h-jepa`, `EVAL_NUM_TASKS = 50`) for full training; switch to `"pusht5k"` (`Hanifanrn/pusht-5k`) only for quick code smoke tests (stored in a separate SSD folder and isolated `*_s100` Drive folder so smoke runs never collide with full runs).
- Default `CLIP_START_STRIDE`: all v3 variable-clip arms (`01, 03, 05, 06, 08–11`) default to **`CLIP_START_STRIDE = 3`** (`max_level1_frames = 16` with `ep % 3` phase rotation in `HDF5Dataset`), while Arm 1a (`04, 07, 12`) defaults to `CLIP_START_STRIDE = 1`.
- Official Arm 1a notebooks (`04_baseline_l2.ipynb`, `07_baseline_l3.ipynb`, `12_baseline_lewm_l1.ipynb`) default to `TRAIN_FROM_SCRATCH = False` (downloads official pretrained checkpoint + `normalizer.pt` from `jepa-world-models/h-jepa`, 0 training compute). `02_every_step_replan_l2.ipynb` omits the training cell entirely and reuses `01_nadijepa_l2.ipynb`'s checkpoint on Google Drive.
- Regenerate or check sync across all 32 notebooks at any time with `uv run python scripts/generate_notebooks.py --check`.

For manual CLI runs on Colab:

```bash
# 1. Mount Google Drive for persistent checkpoints, keep datasets on fast local SSD /content/hjepa_data
export HJEPA_HOME=/content/hjepa_data
mkdir -p "$HJEPA_HOME" /content/drive/MyDrive/Document/research/nadiJEPA/ckpts
ln -sfn /content/drive/MyDrive/Document/research/nadiJEPA/ckpts "$HJEPA_HOME/ckpts"

# 2. Clone & install with uv (optionally install mamba-ssm wheel for Ampere+ CUDA acceleration)
git clone https://github.com/hanriman/nadiJEPA.git && cd nadiJEPA
uv sync --python 3.11 --extra train --extra pusht --group dev

# 3. Full 1-GPU training (GLOBAL_BATCH_SIZE=128, v2 Option A T1=16 / stride=3, bf16-mixed, NO DDP overhead)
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
- Set cluster options in `scripts/slurm/local.yaml` (gitignored), overriding `scripts/slurm/default.yaml` (`venv`, `partition`, `account`, `qos`), and launch from `h_jepa/`:

```bash
# One job per seed: $HJEPA_HOME/ckpts/<env>/<sweep>_<timestamp>/<model>/seed<seed>/
python scripts/slurm/launch.py train --config-name pusht_nadijepa_l2 --sweep my_sweep --seeds 42,43,44
# Relaunch one run from lightning_resume/last.ckpt
python scripts/slurm/launch.py resume <run_dir>
# One eval.py job per saved epoch checkpoint: <run_dir>/eval_epoch/epoch_<N>/
python scripts/slurm/launch.py eval <sweep_dir|run_dir> --epochs last
```

Use `--grid key=v1,v2` (repeatable) for Hydra grids and `--dry` to preview submissions. Sweeps run from a submission-time repo copy (`<sweep_dir>/code`); wall-clock limits are controlled by `time` (training) and `eval.time_by_env` (eval), or overridden via `--time`.
