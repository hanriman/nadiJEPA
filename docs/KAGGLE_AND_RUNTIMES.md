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

## 2. Running Stage 0 Mini & Fast E2E Tests on Kaggle `T4 x2` (`notebooks/kaggle/test/`)

> **Why Kaggle is test-only (`16-mixed`):** Kaggle `T4 x2` (`sm_75`) lacks native `bfloat16`, so `trainer.precision="auto"` automatically uses `16-mixed` (`GradScaler`). Full paper runs for **both** `fourroom_full` (`1M`) and `pusht_full` (`18.5k` eps) therefore run on **Google Colab (`L4` / `A100`)** in native `bf16-mixed`—matching Official H-JEPA (`base/fourroom.yaml` and `base/pusht.yaml`). Reserve Kaggle `T4 x2` strictly for **Stage 0 fast gates and small-dataset E2E pipelines** under [`notebooks/kaggle/test/`](../notebooks/kaggle/test/).

1. **Notebook Settings (both E2E test notebooks):**
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `On` (zero tokens or secrets required; public downloads from `jepa-world-models/h-jepa` proceed anonymously)
2. **Available End-to-End Kaggle Notebooks (10 Cells, `mode="full"`, `Train → Eval → X-Ray → Zip`):**
   - **[`fourroom_mini_e2e.ipynb`](../notebooks/kaggle/test/fourroom_mini_e2e.ipynb):** Defaults to `ENV = "fourroom"`, `ARM = "6_nadijepa_l2"`, `DATASET_MODE = "fourroom_mini"` (`250,000` deterministic transitions), `TOTAL_TRANSITIONS = None`, `CLIP_START_STRIDE = 2`, `MAX_EPOCHS = 7`, `MAX_SESSION_MINUTES = None`, `SKIP_TRAINING = False`, `THRESHOLD_MULTIPLIER = 1.0`, `EXTRA_EVAL_OVERRIDES = ()`, `EVAL_TAG_SUFFIX = ""`. Run `"6_nadijepa_l2"`, `"1b_varclip_l2"`, and `"1b_varclip_s3_l2"` here for Stage 0 (`~7.5h` each in 1 commit); attach the checkpoint under **Add Input** with `SKIP_TRAINING = True` + `EXTRA_EVAL_OVERRIDES` for mini horizon controls, or run `"1a_baseline_l2"` / `"1a_lewm"` (`TRAIN_FROM_SCRATCH = False`).
   - **[`pusht10k_e2e.ipynb`](../notebooks/kaggle/test/pusht10k_e2e.ipynb):** Defaults to `ENV = "pusht"`, `ARM = "6_nadijepa_l2"`, `DATASET_MODE = "pusht10k"` (`Hanifanrn/pusht-10k`, `10,000` episodes / `1.25M` transitions, `7.76 GB` `.zst` pre-augmented with `block_ori`; also supports `"pusht5k"`), `TOTAL_TRANSITIONS = None` (or set e.g. `250_000` / `10_000` to sub-cap into `*_n{TOTAL_TRANSITIONS}`), `CLIP_START_STRIDE = 3`, `MAX_EPOCHS = 3` (`~8.3k` steps, ~8–8.5h total including Eval/X-Ray/Zip), `MAX_SESSION_MINUTES = None`.
3. **Kaggle E2E Flow (10 Single-Responsibility Cells):**
   - **Cell 1 (Edit Settings Here):** `ARM`, `SEED`, `DATASET_MODE`, `MAX_EPOCHS`, `CLIP_START_STRIDE`, `SKIP_TRAINING`, `EVAL_NUM_TASKS`, `THRESHOLD_MULTIPLIER`, `EXTRA_EVAL_OVERRIDES`, `EVAL_TAG_SUFFIX`, `RESUME_MODE`.
   - **Cell 2 (Setup):** Clones/pulls repo into `/tmp/nadiJEPA`, initializes `ExperimentRunner(mode="full")`, and runs `runner.setup_env()`.
   - **Cell 3 (Validate & Restore):** Explicit fail-loud resume/hardware check (`runner.validate_resume_state()`) + Kaggle input restore (`runner.restore_kaggle_input()`) *before* pytest and *before* downloading data.
   - **Cell 4 (Pre-Flight):** Runs `runner.run_preflight_tests()`.
   - **Cell 5 (Download Data):** Pure dataset download (`runner.download_data()`, skipping the training HDF5 when `SKIP_TRAINING=True` or `1a_*`).
   - **Cell 6 (Train):** Runs `runner.train()` (`T4 x2` DDP, `GLOBAL_BATCH_SIZE = 128`, `16-mixed`, live scalar polling + epoch summary table, 15-min atomic resume saves).
   - **Cell 7 (Session Diagnostics):** Runs `runner.run_session_diagnostics()` (Tier B 2-task mini eval + Tier A 16-episode Latent X-Ray + `OK`/`WARNING` flags).
   - **Cell 8 (Planning Eval):** Sharded 2-GPU planning eval (`runner.run_eval()`).
   - **Cell 9 (Latent X-Ray):** Offline 3-in-1 Latent X-Ray (`runner.run_xray()`).
   - **Cell 10 (Zip & Summary):** Writes one lean `*_artifacts.zip` directly into `/kaggle/working/` (excluding `*_epoch_*_object.ckpt`, `*/checkpoints/last.ckpt`, and `*/lightning_resume/*`) + per-cell timing summary.
4. **What `ExperimentRunner` & the training loop enforce automatically on Kaggle `T4 x2`:**
   - **`16-mixed` AMP gradient clipping parity:** `GradClipModule` in `h_jepa/main_hjepa.py` defers `clip_gradients()` into `on_before_optimizer_step()` whenever `GradScaler` is active so gradients are clipped *after* `scaler.unscale_()` rather than while scaled by `65536x`.
   - **Idempotent `uv` setup & Pre-flight gate:** Guards `.venv` creation with `if not os.path.exists(self.venv_py):` and runs `uv run pytest tests/ -v` *before* downloading HDF5 files.
   - **Container-safe `T4 x2` DDP:** Sets `NCCL_P2P_DISABLE=1`, `NCCL_SHM_DISABLE=1`, `NCCL_IB_DISABLE=1`, `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, `PYTHONFAULTHANDLER=1`, `+trainer.strategy=ddp`, `+ddp_timeout_sec=600`, `loader.prefetch_factor=2`, and explicitly unsets `PYTORCH_CUDA_ALLOC_CONF` (avoiding PyTorch 2.x + NCCL `expandable_segments` deadlocks).
   - **Pipe-safe execution & live VRAM/scalar/error diagnostics:** Redirects training and sharded eval output to log files (`train.log`, `eval_shard{0,1}.log`) with `+trainer.enable_progress_bar=false`, polling live scalars + `nvidia-smi` per-GPU VRAM (`vram=[.../15360]MiB`) every 30s and `chunks/tasks_*.json` every 10s to prevent Jupyter 64 KB pipe deadlocks.
   - **T4 VRAM & projector parity hardening:** Under `grad_checkpointing=auto` on `< 60 GB` GPUs, `ProjectedEncoder` chunks the ViT backbone across `128` valid frames with outer `use_reentrant=False` checkpointing while keeping `BatchNorm1d` + `BatchNormRefreshCallback` over the full batch, and `_finalize_fit_output` drops raw `pixels*` during both training and validation (`~5.4 GiB` FourRoom / `~6.3 GiB` Push-T).

> **Stage 0 First:** Complete Stage 0 (`fourroom_mini_e2e.ipynb`: `6_nadijepa_l2`, `1b_varclip_l2`, `1b_varclip_s3_l2` + mini horizon/1a checks) before launching Stage 1 full paper runs on Google Colab `L4`/`A100`.

---

## 3. Running Full Paper Benchmarks on Google Colab (`L4` / `A100`, `bf16-mixed`)

Run all **Stage 1 & Stage 2 full paper experiments** on **Google Colab** using dedicated **Train** and **Eval** notebooks per environment powered by [`scripts/notebook_runner.py`](../scripts/notebook_runner.py) (zero tokens required):

- **Training Notebooks (9 cells, `mode="train"`, `L4` / `A100` `bf16-mixed` matching Official H-JEPA):**
  - **FourRoom Distractors (`1M` transitions):** [`notebooks/colab/fourroom/fourroom_train.ipynb`](../notebooks/colab/fourroom/fourroom_train.ipynb) (`ENV = "fourroom"`, `DATASET_MODE = "fourroom_full"`, `MAX_EPOCHS = "auto"` → `7`).
  - **Push-T (`18,487` episodes):** [`notebooks/colab/pusht/pusht_train.ipynb`](../notebooks/colab/pusht/pusht_train.ipynb) (`ENV = "pusht"`, `DATASET_MODE = "pusht_full"`, `MAX_EPOCHS = "auto"` → `9`).
  - **Visual AntMaze (`25k` episodes):** [`notebooks/colab/ant/ant_train.ipynb`](../notebooks/colab/ant/ant_train.ipynb) (`ENV = "ant"`, `DATASET_MODE = "ant_full"`, `MAX_EPOCHS = "auto"` → `5`).
  - **OGBench Cube (`9,800` train episodes):** [`notebooks/colab/cube/cube_train.ipynb`](../notebooks/colab/cube/cube_train.ipynb) (`ENV = "cube"`, `DATASET_MODE = "cube_full"`, `MAX_EPOCHS = "auto"` → `8`).
  - Ends with **Cell 8 (`runner.run_session_diagnostics()`)** (Tier B 2-task mini eval + Tier A 16-ep X-Ray + `[OK]/[WARNING]` health flags) and **Cell 9 (`runner.summarize_train_session()`)** so you confirm training convergence **before** spending hours on full evaluation.
- **Evaluation Notebooks (9 cells, `mode="eval"`, zero training, FP32 math parity):**
  - **FourRoom Eval:** [`notebooks/colab/fourroom/fourroom_eval.ipynb`](../notebooks/colab/fourroom/fourroom_eval.ipynb) | **Push-T Eval:** [`notebooks/colab/pusht/pusht_eval.ipynb`](../notebooks/colab/pusht/pusht_eval.ipynb) | **AntMaze Eval:** [`notebooks/colab/ant/ant_eval.ipynb`](../notebooks/colab/ant/ant_eval.ipynb) | **Cube Eval:** [`notebooks/colab/cube/cube_eval.ipynb`](../notebooks/colab/cube/cube_eval.ipynb).
  - Automatically verifies your trained `*_object.ckpt` on Drive **before** downloading val data, passes `--skip-train-h5` (skips downloading the large training HDF5 where applicable), sets `MUJOCO_GL=egl` + `--extra env` for AntMaze/Cube, runs **Cell 7 (`runner.run_eval_suite()`)** (main 50-task Planning Eval plus optional `RUN_EVERY_STEP_REPLAN = True` and `SLIDER_SWEEP = (0.75, 1.20)` side-by-side comparison), prints and saves **Cell 8 (`runner.print_detailed_eval_report()`)** (full `metrics.yaml` + `planning_compute.json` TFLOPs/wakeup breakdown + full X-Ray `ridge_probes`/`motion_alignment`/`teleport`/`gd_landscape`/health report), and packages a lean `.zip` to Drive in **Cell 9**.

- **Drive Storage & Strict Same-GPU Multi-Session Resume (No GPU Mixing, Validated Before Download):**
  - All notebooks mount Google Drive in Cell 1 (failing loud if `/content/drive/MyDrive` is not mounted) and store checkpoints, eval metrics, `eval_report_*.txt`, Latent X-Ray reports, session logs, and lean `.zip` archives under `/content/drive/MyDrive/Document/research/nadiJEPA` (`ckpts/` and `artifacts/`), keeping `.h5` datasets on fast local Colab SSD (`/content/hjepa_data_{DATASET_MODE}`).
  - In `*_train.ipynb`, keep `MAX_EPOCHS = "auto"` (`7` FourRoom, `9` Push-T) fixed across every session to preserve the exact `LinearWarmupCosineAnnealingLR` schedule.
  - Control per-session duration with `MAX_SESSION_EPOCHS` (e.g. `2` per `L4` session) and/or `MAX_SESSION_MINUTES`; `RESUME_EVERY_N_MINUTES = 15` saves atomic Drive checkpoints in the background so unexpected disconnects lose ≤15 min.
  - **Session 1 (`*_train.ipynb`):** `RESUME_MODE = "fresh"` (fails loud *before* downloading data if checkpoints already exist in `RUN_DIR`, preventing accidental overwrite).
  - **Session 2+ (`*_train.ipynb`):** Switch to `RESUME_MODE = "require"` and reconnect to the **same GPU type** (`L4` → `L4`, `A100` → `A100`). Dedicated **Cell 4 (`runner.validate_resume_state()`)** checks `lightning_resume/last.ckpt` and `resume_fingerprint.json` (`gpu_name`, `gpu_count`, `precision`, `mamba_backend`, `global_batch_size`, `clip_start_stride`, `max_epochs`, `seed`) and fails loud *before* pre-flight pytest and *before* downloading data.
- **Measured & Estimated Cloud Benchmarks (`GLOBAL_BATCH_SIZE = 128`, NadiJEPA L=2):**
  - **Measured FourRoom-Mini v2 (`fourroom_mini`, `CLIP_START_STRIDE=2`, 7 ep, Kaggle `T4 x2` `16-mixed`):** `~2.92 s/step` (`6,503` steps), flat `~5.4 / 15.3 GiB` VRAM, `5.4h` training (`last.ckpt` 203.5 MiB saved in `1.49s`). `fourroom_full` (`1M`, `stride=3`, 7 ep = `~18.2k` steps) on Colab `L4` (`bf16-mixed`, 1 GPU, zero DDP overhead) is estimated around `~10–13h` total (`~2` `L4` sessions).
  - **Measured Push-T v1 (`T1=32, CLIP_START_STRIDE=5`, Colab `L4` 24 GB, `bf16-mixed`):** `~2.7 s/step`, `~6.5 / 23.0 GiB` VRAM, `24.1h` total over 9 full epochs (`27,864` optimizer steps across 3 L4 sessions).
  - **Expected Push-T v3 (`T1=16, CLIP_START_STRIDE=3`, Colab `L4`):** `~46,440` Push-T steps (`1.67×` more updates), estimated `~20–24h` total (`~3–4` L4 sessions with `MAX_SESSION_EPOCHS = 2`). *(Optionally use `CLIP_START_STRIDE = 2` for `~69.7k` steps / `~33–36h`, or `1` for `~139k` steps / `~60–72h`.)*
  - **Colab `T4` vs `L4` for `*_eval.ipynb` (`eval.py` always runs IEEE `float32`):** Light **`1a_*`** evals (`39 TFLOPs/ep`) finished in **`~36.1 min/seed`** on `1× T4` (so `T4` is ideal for `1a_baseline_*` / `1a_lewm`). Heavy **NadiJEPA** 50-task evals (`~166 TFLOPs/ep` on FourRoom) took `~120 min` across `2× T4` (`~241 min` GPU-sum), so running heavy 50-task NadiJEPA evals on **`L4`** avoids `~3–4h` `1× T4` session-timeout risk. *(Also keep the default `uv sync` install so `PurePyTorchMamba2` weights remain portable across `L4`/`A100`/`T4`.)*
- Clean `DATASET_MODE` selection: `fourroom_{train,eval}.ipynb` default to `"fourroom_full"` (also `"fourroom_mini"`); `pusht_{train,eval}.ipynb` default to `"pusht_full"` (`18,487` eps; also `"pusht5k"` / `"pusht10k"`); `ant_{train,eval}.ipynb` default to `"ant_full"` (also `"ant_mini"`); `cube_{train,eval}.ipynb` default to `"cube_full"` (also `"cube_mini"`), all isolated in separate SSD & Drive folders so mini tests never collide with full runs.
- Default `CLIP_START_STRIDE = "auto"` in `*_train.ipynb`: resolves to **`3`** on all v3 / Arm 1b runs (`max_level1_frames = 16` with `ep % 3` phase rotation in `HDF5Dataset`) and **`1`** on Arm 1a (`1a_baseline_l2`, `1a_baseline_l3`, `1a_lewm`).
- Official Arm 1a baselines (`ARM = "1a_baseline_l2"`, `"1a_baseline_l3"`, `"1a_lewm"`), `"5_every_step_replan_l2"`, `SLIDER_SWEEP = (0.75, 1.20)`, and horizon controls (`EXTRA_EVAL_OVERRIDES`) all run directly in **`*_eval.ipynb`** with 0 training compute.
- Regenerate or check sync across all 10 consolidated notebooks at any time with `uv run python scripts/generate_notebooks.py --check`.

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
