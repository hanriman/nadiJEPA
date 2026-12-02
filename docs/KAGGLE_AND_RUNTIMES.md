# Multi-Runtime Playbook (Kaggle `T4 x2`, Google Colab, Linux/SLURM)

NadiJEPA is 100% runtime-agnostic: the exact same codebase and checkpoint format run seamlessly across **Kaggle `T4 x2`**, **Google Colab `L4`/`A100`**, and **Linux/SLURM** clusters.

---

## 1. Runtime Tier Matrix

| Tier | Hardware | Precision (`trainer.precision=auto`) | Mamba-2 (`mamba_backend=auto`) | ViT Checkpointing (`grad_checkpointing=auto`) | Batch Split (`GLOBAL_BATCH_SIZE=128`) |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Kaggle** *(test/prototype)* | `T4 x2` (15 GB × 2, 12h cap) | `16-mixed` | `pytorch` (chunked SSD) | `true` (`use_reentrant=False`) | `64 / GPU` × 2 GPUs |
| **Google Colab** *(full runs)* | `L4 24 GB` / `A100 40 GB` | `bf16-mixed` | `cuda` (if `mamba-ssm` installed) else `pytorch` | `true` (`< 60 GB`) | `128 / GPU` × 1 GPU |
| **Google Colab / Cluster** | `A100 80 GB` / `H100` | `bf16-mixed` | `cuda` (`mamba-ssm`) | `false` (`>= 60 GB`, fastest) | `128 // N_gpus` |

---

## 2. Running on Kaggle `T4 x2` with `Hanifanrn/pusht-5k`

Use the turnkey notebook **[`notebooks/kaggle_pusht5k_nadijepa.ipynb`](../notebooks/kaggle_pusht5k_nadijepa.ipynb)**:

1. **Create / import notebook on Kaggle:** Upload `notebooks/kaggle_pusht5k_nadijepa.ipynb`.
2. **Notebook Settings:**
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `On`
   - **Secrets:** Add `HF_TOKEN` under *Add-ons → Secrets* (loaded at runtime via `kaggle_secrets.UserSecretsClient`; never hardcoded).
3. **Cell 1 Configuration:**
   - Select `ARM` (defaults to `"6_nadijepa_l2"`; one-line switch for `"1a_baseline_l2"`, `"1b_varclip_l2"`, `"1b_varclip_l3"`, `"6_nadijepa_l3"`, and ablations `"2_no_adaln_l2"` through `"5_every_step_replan_l2"` — Arm 5 automatically reuses Arm 6's trained checkpoint directory and writes to a separate `planning_eval_everystep_*` folder).
   - Start with `SMOKE_TEST = True` to run the **3-minute pre-flight smoke gate** (`1` epoch, `100` train batches, `10` val batches, `2` eval tasks) before launching a multi-hour run.
   - Flip `SMOKE_TEST = False` for the full 9-epoch `Hanifanrn/pusht-5k` run (`CLIP_START_STRIDE = 5` applied consistently across Arm 1a and Arms 1b/6, `EVAL_NUM_TASKS = 20`, toggleable to `50`).
   - Optionally set `UPLOAD_TO_HF = True` and `HF_CKPT_REPO = "Hanifanrn/nadijepa-ckpts"` to push final weights, `normalizer.pt`, `config.yaml`, `metrics.yaml`, `planning_compute.json`, and `probe_xray.json` to a private Hugging Face repo.
4. **What the notebook enforces automatically:**
   - **Idempotent `uv` setup:** Guards `.venv` creation with `if not os.path.exists(VENV_PY):`.
   - **Pre-flight `pytest` gate:** Runs `uv run pytest tests/ -v` *before* downloading 9.1 GiB of `Hanifanrn/pusht-5k`.
   - **Dataset integrity:** Downloads `pusht_expert_train.h5`, `pusht_expert_val.h5`, and `SHA256SUMS` to `/tmp/hjepa_data`, verifies SHA-256, ensures `block_ori` exists (auto-running `scripts/data/add_pusht_block_ori.py` if missing), fetches `goal_offset_75_val.pt`, and symlinks `/tmp/hjepa_data/ckpts -> /kaggle/working/ckpts`.
   - **Container-safe `T4 x2` DDP:** Sets `NCCL_P2P_DISABLE=1`, `NCCL_SHM_DISABLE=1`, `NCCL_IB_DISABLE=1`, `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, `PYTHONFAULTHANDLER=1`, `+trainer.strategy=ddp`, `+ddp_timeout_sec=600`, `loader.prefetch_factor=2`, and explicitly unsets `PYTORCH_CUDA_ALLOC_CONF` (avoiding PyTorch 2.x + NCCL `expandable_segments` deadlocks).
   - **Pipe-safe execution:** Redirects training and sharded eval output to log files (`train.log`, `eval_shard{0,1}.log`) with `+trainer.enable_progress_bar=false`, polling `summary.json` (30s) and `chunks/tasks_*.json` (10s) to prevent Jupyter 64 KB pipe deadlocks.
   - **Lean artifact zipping:** Excludes `*_epoch_*_object.ckpt`, `*/checkpoints/last.ckpt`, and `*/lightning_resume/*`.

> **Dataset Transparency:** Always report `Hanifanrn/pusht-5k` runs explicitly as 5k-episode subset prototypes. Run final publication 3-seed sweeps on the full 18,487-episode Push-T dataset (`quentinll/lewm-pusht` + `jepa-world-models/h-jepa`).

---

## 3. Running Full Sweeps on Google Colab (`L4` / `A100`)

```bash
# 1. Mount Google Drive for persistent checkpoints, keep datasets on fast local SSD /content/hjepa_data
export HJEPA_HOME=/content/hjepa_data
mkdir -p "$HJEPA_HOME" /content/drive/MyDrive/NadiJEPA/ckpts
ln -sfn /content/drive/MyDrive/NadiJEPA/ckpts "$HJEPA_HOME/ckpts"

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
