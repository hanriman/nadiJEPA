"""Deterministically generate the 10 consolidated NadiJEPA notebooks:
- 8 Google Colab (`L4`/`A100` `bf16-mixed` + Drive) split Train & Eval notebooks:
  - `notebooks/colab/fourroom/fourroom_train.ipynb` & `fourroom_eval.ipynb` (FourRoom full 1M paper runs)
  - `notebooks/colab/pusht/pusht_train.ipynb` & `pusht_eval.ipynb` (Push-T full 18.5k paper runs)
  - `notebooks/colab/ant/ant_train.ipynb` & `ant_eval.ipynb` (Visual AntMaze 25k eps paper runs)
  - `notebooks/colab/cube/cube_train.ipynb` & `cube_eval.ipynb` (OGBench Cube 9.8k eps paper runs)
- 2 Kaggle (`T4 x2`) end-to-end mini/pilot test notebooks under `notebooks/kaggle/test/`:
  - `notebooks/kaggle/test/fourroom_mini_e2e.ipynb` (`fourroom_mini` 250k Stage-0 gate)
  - `notebooks/kaggle/test/pusht10k_e2e.ipynb` (`pusht10k` pilot test)

Usage:
    python scripts/generate_notebooks.py           # Generate all 10 notebooks & prune stale files
    python scripts/generate_notebooks.py --check   # Verify checked-in notebooks match generator output
"""

from __future__ import annotations

import argparse
import ast
import hashlib
from pathlib import Path
import sys

import nbformat as nbf

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _det_cell_id(key: str) -> str:
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]


def _md_cell(key: str, source: str):
    cell = nbf.v4.new_markdown_cell(source.strip("\n"))
    cell["id"] = _det_cell_id(key)
    return cell


def _code_cell(key: str, source: str):
    cleaned = source.strip("\n")
    ast.parse(cleaned, filename=key)
    cell = nbf.v4.new_code_cell(cleaned)
    cell["id"] = _det_cell_id(key)
    return cell


COLAB_SPECS: tuple[dict[str, str], ...] = (
    {
        "env": "fourroom",
        "env_label": "FourRoom Distractors",
        "train_filename": "fourroom_train.ipynb",
        "eval_filename": "fourroom_eval.ipynb",
        "dataset_mode": "fourroom_full",
        "dataset_options": '"fourroom_full" (1M transitions, paper parity) | "fourroom_mini" (250k fast A/B)',
        "epochs_comment": '"auto" (7 for FourRoom) | int (e.g. 1 for a quick smoke test)',
        "extra_override_example": 'e.g. ("nadi_plan.h_cap=8",) or ("hierarchical_plan_config.level2.horizon=24",)',
        "session_hint": "~3-4h/epoch on L4 in exact paper bf16-mixed precision",
        "download_desc": "Download official FourRoom Distractors dataset (`1M`) & 50-task eval trajectories",
        "download_val_desc": "Download FourRoom val HDF5 & 50-task eval trajectories (`--skip-train-h5` automatic)",
    },
    {
        "env": "pusht",
        "env_label": "Push-T",
        "train_filename": "pusht_train.ipynb",
        "eval_filename": "pusht_eval.ipynb",
        "dataset_mode": "pusht_full",
        "dataset_options": '"pusht_full" (18,487-ep paper parity) | "pusht10k" (10k-ep) | "pusht5k" (5k-ep)',
        "epochs_comment": '"auto" (9 for Push-T) | int (e.g. 1 for a quick smoke test)',
        "extra_override_example": 'e.g. ("nadi_plan.h_cap=8",)',
        "session_hint": "e.g. MAX_SESSION_EPOCHS = 2 for ~6.4h L4 chunks in bf16-mixed",
        "download_desc": "Download public Push-T dataset & 50-task eval trajectories",
        "download_val_desc": "Download Push-T val HDF5 & 50-task eval trajectories (`--skip-train-h5` automatic)",
    },
    {
        "env": "ant",
        "env_label": "Visual AntMaze",
        "train_filename": "ant_train.ipynb",
        "eval_filename": "ant_eval.ipynb",
        "dataset_mode": "ant_full",
        "dataset_options": '"ant_full" (25k eps, paper parity) | "ant_mini" (250k transitions fast A/B)',
        "epochs_comment": '"auto" (5 for AntMaze) | int (e.g. 1 for a quick smoke test)',
        "extra_override_example": 'e.g. ("nadi_plan.h_cap=8",) or ("hierarchical_plan_config.level2.horizon=14",)',
        "session_hint": "e.g. MAX_SESSION_EPOCHS = 2 on L4 in exact paper bf16-mixed precision",
        "download_desc": "Download official Visual AntMaze dataset & 50-task eval trajectories",
        "download_val_desc": "Download Visual AntMaze val HDF5 & 50-task eval trajectories (`--skip-train-h5` automatic)",
    },
    {
        "env": "cube",
        "env_label": "OGBench Cube",
        "train_filename": "cube_train.ipynb",
        "eval_filename": "cube_eval.ipynb",
        "dataset_mode": "cube_full",
        "dataset_options": '"cube_full" (9,800 train / 200 val eps, paper parity) | "cube_mini" (250k transitions fast A/B)',
        "epochs_comment": '"auto" (8 for Cube) | int (e.g. 1 for a quick smoke test)',
        "extra_override_example": 'e.g. ("nadi_plan.h_cap=4",)',
        "session_hint": "e.g. MAX_SESSION_EPOCHS = 2 on L4 in exact paper bf16-mixed precision",
        "download_desc": "Download & split OGBench Cube dataset + 50-task eval trajectories",
        "download_val_desc": "Download OGBench Cube val HDF5 & 50-task eval trajectories",
    },
)


def _colab_startup_cell(key: str):
    return _code_cell(
        key,
        """import datetime
import time
from pathlib import Path
import torch

NOTEBOOK_START_TIME = time.time()
NOTEBOOK_START_STR = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
FRACTION_TRAIN_TIMES = {}
print(f'⏱️ Session Start Time: {NOTEBOOK_START_STR}')

print('=' * 60)
print('GPU Accelerator Status:')
if torch.cuda.is_available():
    print(f'Device: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB')
else:
    print('WARNING: CUDA not detected! Check Colab Runtime -> Change runtime type -> GPU.')
print('=' * 60)

from google.colab import drive
drive_mounted = Path('/content/drive/MyDrive').exists()
if not drive_mounted:
    drive.mount('/content/drive', force_remount=False)
print(f'Google Drive mounted: {Path("/content/drive/MyDrive").exists()}')""",
    )


def _colab_train_config_source(cfg: dict[str, str]) -> str:
    return f"""# === Cell 2: User Configuration — {cfg['env_label']} Training Notebook (Trainable Arms) ===

REPO_URL = "https://github.com/hanriman/nadiJEPA.git"
REPO_BRANCH = "main"

# Trainable Arm & Dataset Selection ({cfg['env_label']}):
#   Main L=2   : "6_nadijepa_l2" (Full NadiJEPA) | "1b_varclip_l2" (Control s=2) | "1b_varclip_s3_l2" (Control s=3)
#   Ablations  : "2_no_adaln_l2" | "4_pointwise_only_l2" | "4b_uncalibrated_l2" | "3_no_dechunk_loss_l2"
#   L=3        : "6_nadijepa_l3" | "1b_varclip_l3"
#   (Zero-train 1a baselines, Arm 5 every-step replan, and slider/horizon evals run in {cfg['eval_filename']})
ARM = "6_nadijepa_l2"
SEED = 42                      # 42 | 43 | 44
DATASET_MODE = "{cfg['dataset_mode']}" # {cfg['dataset_options']}
TOTAL_TRANSITIONS = None       # None (DATASET_MODE default) | int (custom transition cap)

# Training Schedule (keep MAX_EPOCHS fixed across resumed sessions for cosine LR)
TRAIN_FROM_SCRATCH = False     # Only applies if selecting 1a_* explicitly
MAX_EPOCHS = "auto"            # {cfg['epochs_comment']}
TRAIN_STEPS_PER_EPOCH = "all"  # "all" (full dataset) | int (e.g. 100 steps for a ~2-min test)
VAL_STEPS_PER_EPOCH = "all"    # "all" (full val set) | int (e.g. 10 steps for a quick test)
CLIP_START_STRIDE = "auto"     # "auto" (3 for varclip/nadi, 1 for 1a) | int override
GLOBAL_BATCH_SIZE = 128        # Clips per optimizer step (keep 128 for SIGReg parity)

# Multi-Session Resume & Post-Session Diagnostics (validated BEFORE pre-flight tests & data download)
RESUME_MODE = "fresh"          # "fresh" (Session 1; fails if ckpt exists) | "require" (Session 2+; fails if missing/wrong GPU)
RESUME_EVERY_N_MINUTES = 15    # Background Drive safety checkpoint interval in minutes
MAX_SESSION_EPOCHS = None      # Optional per-session epoch cap ({cfg['session_hint']})
MAX_SESSION_MINUTES = None     # Optional wall-clock pause cap in minutes (e.g. 360)
SESSION_XRAY_EPISODES = 16     # Tier A fast Latent X-Ray on paused/final session checkpoint (0 = off)
SESSION_EVAL_TASKS = 2         # Tier B mini planning eval on paused/final session checkpoint (0 = off)
RUN_PREFLIGHT_TESTS = True     # Run pytest suite before downloading data

# Hardware & DataLoader Overrides (L4 / A100 uses bf16-mixed matching Official H-JEPA paper precision)
PRECISION = "auto"             # "auto" (bf16-mixed on L4/A100, 16-mixed on T4) | "bf16-mixed" | "16-mixed"
GRAD_CHECKPOINTING = "auto"    # "auto" (chunked ViT on <60 GB GPUs, off on A100-80G) | "true" | "false"
MAMBA_BACKEND = "auto"         # "auto" (CUDA mamba-ssm on Ampere+ if installed, else PyTorch SSD) | "pytorch" | "cuda"
NUM_WORKERS = "auto"           # "auto" (adapts to Colab host RAM) | 0 | 1 | 2 | 4
PREFETCH_FACTOR = "auto"       # "auto" | 1 | 2
PIN_MEMORY = "auto"            # "auto" | True | False

# Google Drive Output & Logging
DRIVE_OUTPUT_SUBDIR = "Document/research/nadiJEPA"
USE_WANDB = False"""


def _colab_train_setup_source(cfg: dict[str, str]) -> str:
    return f'''# === Cell 3: Clone Repo, Setup `uv` & Initialize Training Runner ===
import subprocess
import sys

WORK_ROOT = Path("/content") if Path("/content").exists() else Path.cwd() / "_colab_local"
WORK_ROOT.mkdir(parents=True, exist_ok=True)
REPO_DIR = WORK_ROOT / "nadiJEPA"

if not (REPO_DIR / ".git").exists():
    subprocess.run(["git", "clone", "--branch", REPO_BRANCH, REPO_URL, str(REPO_DIR)], check=True)
else:
    subprocess.run(["git", "fetch", "origin", REPO_BRANCH], cwd=REPO_DIR, check=True)
    subprocess.run(["git", "checkout", REPO_BRANCH], cwd=REPO_DIR, check=True)
    subprocess.run(["git", "pull", "--ff-only", "origin", REPO_BRANCH], cwd=REPO_DIR, check=True)

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.notebook_runner import ExperimentRunner

runner = ExperimentRunner(
    platform="colab",
    mode="train",
    env="{cfg['env']}",
    arm=ARM,
    repo_dir=REPO_DIR,
    seed=SEED,
    dataset_mode=DATASET_MODE,
    total_transitions=TOTAL_TRANSITIONS,
    train_from_scratch=TRAIN_FROM_SCRATCH,
    max_epochs=MAX_EPOCHS,
    train_steps_per_epoch=TRAIN_STEPS_PER_EPOCH,
    val_steps_per_epoch=VAL_STEPS_PER_EPOCH,
    clip_start_stride=CLIP_START_STRIDE,
    global_batch_size=GLOBAL_BATCH_SIZE,
    resume_mode=RESUME_MODE,
    resume_every_n_minutes=RESUME_EVERY_N_MINUTES,
    max_session_epochs=MAX_SESSION_EPOCHS,
    max_session_minutes=MAX_SESSION_MINUTES,
    session_xray_episodes=SESSION_XRAY_EPISODES,
    session_eval_tasks=SESSION_EVAL_TASKS,
    run_preflight_tests=RUN_PREFLIGHT_TESTS,
    precision=PRECISION,
    grad_checkpointing=GRAD_CHECKPOINTING,
    mamba_backend=MAMBA_BACKEND,
    num_workers=NUM_WORKERS,
    prefetch_factor=PREFETCH_FACTOR,
    pin_memory=PIN_MEMORY,
    drive_output_subdir=DRIVE_OUTPUT_SUBDIR,
    use_wandb=USE_WANDB,
)
runner.setup_env()'''


def _colab_eval_config_source(cfg: dict[str, str]) -> str:
    return f"""# === Cell 2: User Configuration — {cfg['env_label']} Evaluation & X-Ray Notebook ===

REPO_URL = "https://github.com/hanriman/nadiJEPA.git"
REPO_BRANCH = "main"

# Arm & Dataset Selection ({cfg['env_label']}):
#   Trained    : "6_nadijepa_l2" | "1b_varclip_l2" | "1b_varclip_s3_l2" | "2_no_adaln_l2" | "4_pointwise_only_l2" | "6_nadijepa_l3" | "1b_varclip_l3"
#   Zero-train : "1a_baseline_l2" | "1a_lewm" | "1a_baseline_l3" | "5_every_step_replan_l2"
ARM = "6_nadijepa_l2"
SEED = 42                      # 42 | 43 | 44
DATASET_MODE = "{cfg['dataset_mode']}" # {cfg['dataset_options']}
TOTAL_TRANSITIONS = None       # Match training notebook (usually None)

# Planning Evaluation, X-Ray & Optional RQ2 / Horizon Sweeps
EVAL_NUM_TASKS = 50            # 50 (full paper benchmark) | 20 | 2 (quick test)
PROBE_MAX_EPISODES = 40        # Validation episodes for Offline Latent X-Ray: 40 (full) | 8 (quick test)
THRESHOLD_MULTIPLIER = 1.0     # Inference slider r (1.0 uses checkpoint tau directly)
EXTRA_EVAL_OVERRIDES = ()      # Optional Hydra eval overrides, {cfg['extra_override_example']}
EVAL_TAG_SUFFIX = ""           # Optional output subdir tag, e.g. "hcap8" -> planning_eval_hcap8_n50
RUN_EVERY_STEP_REPLAN = False  # True to also run Arm 5 (every_step_replan=true) on the same checkpoint
SLIDER_SWEEP = ()              # Optional tuple of extra slider multipliers, e.g. (0.75, 1.20)
EVAL_HF_REPO = None            # Optional public HF model repo to pull *_object.ckpt from (e.g. "Hanifanrn/nadijepa-checkpoints")
EVAL_HF_SUBDIR = None          # Optional subfolder inside EVAL_HF_REPO (None -> <DATASET_MODE>/<ARM>/seed<SEED>)
RUN_PREFLIGHT_TESTS = True     # Run pytest suite before downloading val data

# Google Drive Output & Logging (reads trained *_object.ckpt & saves eval/xray/report/.zip here)
DRIVE_OUTPUT_SUBDIR = "Document/research/nadiJEPA\""""


def _colab_eval_setup_source(cfg: dict[str, str]) -> str:
    return f'''# === Cell 3: Clone Repo, Setup `uv` & Initialize Eval Runner ===
import subprocess
import sys

WORK_ROOT = Path("/content") if Path("/content").exists() else Path.cwd() / "_colab_local"
WORK_ROOT.mkdir(parents=True, exist_ok=True)
REPO_DIR = WORK_ROOT / "nadiJEPA"

if not (REPO_DIR / ".git").exists():
    subprocess.run(["git", "clone", "--branch", REPO_BRANCH, REPO_URL, str(REPO_DIR)], check=True)
else:
    subprocess.run(["git", "fetch", "origin", REPO_BRANCH], cwd=REPO_DIR, check=True)
    subprocess.run(["git", "checkout", REPO_BRANCH], cwd=REPO_DIR, check=True)
    subprocess.run(["git", "pull", "--ff-only", "origin", REPO_BRANCH], cwd=REPO_DIR, check=True)

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.notebook_runner import ExperimentRunner

runner = ExperimentRunner(
    platform="colab",
    mode="eval",
    env="{cfg['env']}",
    arm=ARM,
    repo_dir=REPO_DIR,
    seed=SEED,
    dataset_mode=DATASET_MODE,
    total_transitions=TOTAL_TRANSITIONS,
    eval_num_tasks=EVAL_NUM_TASKS,
    threshold_multiplier=THRESHOLD_MULTIPLIER,
    extra_eval_overrides=EXTRA_EVAL_OVERRIDES,
    eval_tag_suffix=EVAL_TAG_SUFFIX,
    hf_ckpt_repo=EVAL_HF_REPO,
    hf_ckpt_subdir=EVAL_HF_SUBDIR,
    probe_max_episodes=PROBE_MAX_EPISODES,
    run_preflight_tests=RUN_PREFLIGHT_TESTS,
    drive_output_subdir=DRIVE_OUTPUT_SUBDIR,
)
runner.setup_env()'''


def build_colab_train_notebook(cfg: dict[str, str]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    env = cfg["env"]
    prefix = f"colab_{env}_train"
    nb.cells = [
        _md_cell(
            f"{prefix}_md",
            f"""# NadiJEPA (Colab `L4`/`A100` `bf16-mixed`) — {cfg['env_label']} Training Notebook

Dedicated **training-only** Google Colab notebook covering every trainable **{cfg['env_label']}** arm in [`docs/experiment_design.md`](../../../docs/experiment_design.md) in **exact `bf16-mixed` precision parity** with Official H-JEPA:
- **Main Controls & Proposed (`RQ1`):** `ARM = "6_nadijepa_l2"` vs. `"1b_varclip_l2"` (`s=2`) & `"1b_varclip_s3_l2"` (`s=3`).
- **Ablations & Depth Scaling (`RQ3` / optional `L=3`):** `"2_no_adaln_l2"`, `"4_pointwise_only_l2"`, `"4b_uncalibrated_l2"`, `"3_no_dechunk_loss_l2"`, `"6_nadijepa_l3"`, `"1b_varclip_l3"`.

> **Verify Training Quality Before Full Eval:** This notebook ends with post-session health diagnostics (`run_session_diagnostics()`) and prints a session summary. Once `TRAINING COMPLETE` is verified, open [`{cfg['eval_filename']}`](./{cfg['eval_filename']}) (Zero training compute; `--skip-train-h5` automatic) to run 50-task Planning Eval, detailed Compute/X-Ray reporting, RQ2 sweeps, and `.zip` packaging.
>
> **Persistent Multi-Session Resume:** Checkpoints persist on Google Drive (`/content/drive/MyDrive/Document/research/nadiJEPA`). Keep `MAX_EPOCHS` fixed across sessions ({cfg['session_hint']}), use `RESUME_MODE = "fresh"` on Session 1 and `RESUME_MODE = "require"` on Session 2+ (same GPU required). Zero tokens needed.

### Notebook Flow (9 Cells)
1. **Cell 1:** Session start timestamp, GPU check, and Google Drive mount.
2. **Cell 2 *(Edit Here)*:** Select trainable `ARM`, `SEED`, `DATASET_MODE`, training/resume caps, and hardware overrides.
3. **Cell 3:** Clone/update repo, setup `uv` Python 3.11 environment, and initialize `ExperimentRunner(..., mode="train")`.
4. **Cell 4:** Fail-loud resume/checkpoint & same-GPU fingerprint validation (`runner.validate_resume_state()`).
5. **Cell 5:** Pre-flight `pytest` gate (`runner.run_preflight_tests()`).
6. **Cell 6:** {cfg['download_desc']} (`runner.download_data()`).
7. **Cell 7:** Train model in `bf16-mixed` with 15-min atomic Drive resume checkpoints (`runner.train()`).
8. **Cell 8:** Post-session diagnostics (Tier B 2-task eval + Tier A 16-ep X-Ray + `[OK]/[WARNING]` health flags).
9. **Cell 9:** Print session summary (`PAUSED` vs `TRAINING COMPLETE`) and next-step instructions for [`{cfg['eval_filename']}`](./{cfg['eval_filename']}).""",
        ),
        _colab_startup_cell(f"{prefix}_c1"),
        _code_cell(f"{prefix}_c2", _colab_train_config_source(cfg)),
        _code_cell(f"{prefix}_c3", _colab_train_setup_source(cfg)),
        _code_cell(
            f"{prefix}_c4_validate",
            "# === Cell 4: Validate Resume State & Hardware Lock (Fail Loud Before Pre-Flight & Download) ===\nrunner.validate_resume_state()",
        ),
        _code_cell(
            f"{prefix}_c5_pytest",
            "# === Cell 5: Pre-Flight pytest Gate ===\nrunner.run_preflight_tests()",
        ),
        _code_cell(
            f"{prefix}_c6_download",
            f"# === Cell 6: {cfg['download_desc']} ===\nrunner.download_data()",
        ),
        _code_cell(
            f"{prefix}_c7_train",
            "# === Cell 7: Train ===\nrunner.train(fraction_train_times=FRACTION_TRAIN_TIMES)",
        ),
        _code_cell(
            f"{prefix}_c8_diag",
            "# === Cell 8: Post-Session Diagnostics (Tier B Mini Eval + Tier A Latent X-Ray Gate) ===\nSESSION_DIAG = runner.run_session_diagnostics()",
        ),
        _code_cell(
            f"{prefix}_c9_summary",
            """# === Cell 9: Print Training Session Summary & Next Steps ===
SESSION_STATUS = runner.summarize_train_session(
    session_start_time=NOTEBOOK_START_TIME,
    session_start_str=NOTEBOOK_START_STR,
)""",
        ),
    ]
    return nb


def build_colab_eval_notebook(cfg: dict[str, str]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    env = cfg["env"]
    prefix = f"colab_{env}_eval"
    nb.cells = [
        _md_cell(
            f"{prefix}_md",
            f"""# NadiJEPA (Colab FP32 Evaluation & X-Ray) — {cfg['env_label']} Eval Notebook

Dedicated **evaluation-only** Google Colab notebook for trained checkpoints saved on Google Drive by [`{cfg['train_filename']}`](./{cfg['train_filename']}), plus zero-training baselines & sweeps:
- **Main Eval:** Set `ARM`, `SEED`, and `DATASET_MODE` matching your trained checkpoint (`"6_nadijepa_l2"`, `"1b_varclip_l2"`, `"1b_varclip_s3_l2"`, `"2_no_adaln_l2"`, `"4_pointwise_only_l2"`, `"6_nadijepa_l3"`, etc.).
- **Official Anchors (`1a`):** `ARM = "1a_baseline_l2"`, `"1a_lewm"`, or `"1a_baseline_l3"` downloads upstream checkpoints automatically.
- **RQ2 & Horizon Controls:** Set `RUN_EVERY_STEP_REPLAN = True`, `SLIDER_SWEEP = (0.75, 1.20)`, or `EXTRA_EVAL_OVERRIDES` + `EVAL_TAG_SUFFIX`.

> **Safe & Zero-Waste:** `mode="eval"` has no training step, verifies your final `*_object.ckpt` on Drive **before** downloading val data, and passes `--skip-train-h5` automatically. `eval.py` runs pure IEEE FP32 across `L4`/`A100`/`T4` (note: light `1a_*` runs fast on `T4` ~36m, while full 50-task NadiJEPA evals are much faster on `L4` ~1–1.5h vs ~3–4h on `1× T4`).

### Notebook Flow (9 Cells)
1. **Cell 1:** Session start timestamp, GPU check, and Google Drive mount.
2. **Cell 2 *(Edit Here)*:** Select `ARM`, `SEED`, `DATASET_MODE`, task counts, slider/horizon controls, and optional `RUN_EVERY_STEP_REPLAN` / `SLIDER_SWEEP`.
3. **Cell 3:** Clone/update repo, setup `uv` Python 3.11 environment, and initialize `ExperimentRunner(..., mode="eval")`.
4. **Cell 4:** Fail-loud checkpoint check on Google Drive (`runner.validate_resume_state()`).
5. **Cell 5:** Pre-flight `pytest` gate (`runner.run_preflight_tests()`).
6. **Cell 6:** {cfg['download_val_desc']} (`runner.download_data()`).
7. **Cell 7:** Run 50-task {cfg['env_label']} Planning Eval + optional RQ2 sweeps (`runner.run_eval_suite(...)`).
8. **Cell 8:** Offline Latent X-Ray (`runner.run_xray()`) + Detailed Eval/Compute/X-Ray Report (`runner.print_detailed_eval_report(...)`).
9. **Cell 9:** Package lean artifact `.zip` (including `eval_report_*.txt`) to Google Drive and print timing summary.""",
        ),
        _colab_startup_cell(f"{prefix}_c1"),
        _code_cell(f"{prefix}_c2", _colab_eval_config_source(cfg)),
        _code_cell(f"{prefix}_c3", _colab_eval_setup_source(cfg)),
        _code_cell(
            f"{prefix}_c4_validate",
            "# === Cell 4: Verify Trained Checkpoint on Google Drive (Before Download) ===\nrunner.validate_resume_state()",
        ),
        _code_cell(
            f"{prefix}_c5_pytest",
            "# === Cell 5: Pre-Flight pytest Gate ===\nrunner.run_preflight_tests()",
        ),
        _code_cell(
            f"{prefix}_c6_download",
            f"# === Cell 6: {cfg['download_val_desc']} ===\nrunner.download_data()",
        ),
        _code_cell(
            f"{prefix}_c7_eval",
            f"""# === Cell 7: {cfg['env_label']} Planning Eval Suite ===
EVAL_RESULTS = runner.run_eval_suite(
    run_main=True,
    run_every_step_replan=RUN_EVERY_STEP_REPLAN,
    slider_multipliers=SLIDER_SWEEP,
)
MAIN_RES = EVAL_RESULTS[0] if EVAL_RESULTS else {{}}
CKPT_PATH = MAIN_RES.get("ckpt_path")
EVAL_OUT_DIR = MAIN_RES.get("eval_out_dir")""",
        ),
        _code_cell(
            f"{prefix}_c8_xray_report",
            """# === Cell 8: Offline Latent X-Ray & Detailed Eval/Compute Report ===
XRAY_OUT = runner.run_xray(ckpt_path=CKPT_PATH, eval_out_dir=EVAL_OUT_DIR)
EVAL_REPORT = runner.print_detailed_eval_report(eval_out_dir=EVAL_OUT_DIR, xray_path=XRAY_OUT)""",
        ),
        _code_cell(
            f"{prefix}_c9_zip",
            """# === Cell 9: Package Lean Artifact `.zip` to Google Drive & Timing Summary ===
ZIP_PATH = runner.package_and_summarize(
    session_start_time=NOTEBOOK_START_TIME,
    session_start_str=NOTEBOOK_START_STR,
)""",
        ),
    ]
    return nb


KAGGLE_TEST_SPECS: tuple[dict[str, object], ...] = (
    {
        "filename": "fourroom_mini_e2e.ipynb",
        "title": "FourRoom Mini Stage-0 Gate / E2E Test (Train -> Eval -> X-Ray -> Zip)",
        "description": (
            "Single-notebook Kaggle `T4 x2` **Stage 0 Mini Gate** on **FourRoom Mini** (`250k` transitions by default), "
            "running training, 50-task planning evaluation, 40-episode Latent X-Ray, and lean `.zip` packaging in one commit "
            "(also supports re-evaluating with `SKIP_TRAINING=True` + `THRESHOLD_MULTIPLIER` / `EXTRA_EVAL_OVERRIDES`)."
        ),
        "env": "fourroom",
        "arm": "6_nadijepa_l2",
        "dataset_mode": "fourroom_mini",
        "dataset_options_comment": '"fourroom_mini" (250k transitions) | "fourroom_full" (1M)',
        "total_transitions": None,
        "transitions_comment": "None (uses DATASET_MODE default: 250k for fourroom_mini, 1M for fourroom_full) | int (custom cap)",
        "max_epochs": 7,
        "epochs_comment": "7 (FourRoom Mini standard) | 2 (quick E2E smoke test)",
        "clip_start_stride": 2,
        "stride_comment": "2 (FourRoom Mini denser sampling) | 3 (faster) | 1 (dense T1=7)",
        "download_desc": "Download FourRoom Distractors dataset & eval suite",
    },
    {
        "filename": "pusht10k_e2e.ipynb",
        "title": "Push-T 10k Mini / E2E Pilot (Train -> Eval -> X-Ray -> Zip)",
        "description": (
            "Single-notebook Kaggle `T4 x2` mini/pilot validation on **`Hanifanrn/pusht-10k`** "
            "(`10,000` episodes, `1.25M` transitions, pre-augmented with `block_ori`, `7.76 GB` `.zst` download) "
            "with `MAX_EPOCHS = 3` (`~8.3k` steps, ~8-8.5h total including 50-task eval + 40-ep X-Ray + lean `.zip`)."
        ),
        "env": "pusht",
        "arm": "6_nadijepa_l2",
        "dataset_mode": "pusht10k",
        "dataset_options_comment": '"pusht10k" (Hanifanrn/pusht-10k, 10k eps) | "pusht5k" (5k eps) | "pusht_full" (18.6k eps)',
        "total_transitions": None,
        "transitions_comment": "None (full 10k eps / 1.25M transitions) | 250_000 (fast sub-cap) | 10_000 (micro-test)",
        "max_epochs": 3,
        "epochs_comment": "3 (~8.3k steps, ~7h train + ~1.2h eval/xray) | 4 (~9h train) | 1 (quick smoke test)",
        "clip_start_stride": 3,
        "stride_comment": "3 (Option A: T1=16, ~2.77k steps/ep) | 4 (~2.08k steps/ep, fits 4 ep) | 1 (dense)",
        "download_desc": "Download public Push-T 10k dataset (.zst) & 50-task eval trajectories",
    },
)


def _kaggle_test_config_source(cfg: dict[str, object]) -> str:
    lines = [
        f"# === Cell 1: Session Start & End-to-End Configuration — {cfg['title']} ===",
        "import datetime",
        "import time",
        "from pathlib import Path",
        "",
        "NOTEBOOK_START_TIME = time.time()",
        "NOTEBOOK_START_STR = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')",
        "print(f'=== Kaggle E2E Test Session Started: {NOTEBOOK_START_STR} ===')",
        "",
        'REPO_URL = "https://github.com/hanriman/nadiJEPA.git"',
        'REPO_BRANCH = "main"',
        "",
        "# Target Environment, Model Arm & Small Dataset",
        f'ENV = "{cfg["env"]}"                  # "fourroom" | "pusht"',
        f'ARM = "{cfg["arm"]}"          # "6_nadijepa_l2" | "1b_varclip_l2" | "1b_varclip_s3_l2" | any arm in ARM_SPECS[ENV]',
        "SEED = 42                      # 42 | 43 | 44",
        f'DATASET_MODE = "{cfg["dataset_mode"]}" # {cfg["dataset_options_comment"]}',
        f"TOTAL_TRANSITIONS = {cfg['total_transitions']!r}     # {cfg['transitions_comment']}",
        "",
        "# Training Schedule (fits inside 1 Kaggle commit with margin for Eval + X-Ray + Zip)",
        "TRAIN_FROM_SCRATCH = False     # Only applies to 1a_* arms: False downloads official ckpt",
        f"MAX_EPOCHS = {cfg['max_epochs']}                 # {cfg['epochs_comment']}",
        'TRAIN_STEPS_PER_EPOCH = "all"  # "all" (full dataset) | int (e.g. 50 for a ~1-min smoke test)',
        'VAL_STEPS_PER_EPOCH = "all"    # "all" (full val set) | int (e.g. 10 for a quick test)',
        f"CLIP_START_STRIDE = {cfg['clip_start_stride']}          # {cfg['stride_comment']}",
        "GLOBAL_BATCH_SIZE = 128        # Clips per optimizer step (64/GPU x 2 T4s = 128)",
        "",
        "# Multi-Session Safeguards & Eval / Slider / Horizon Controls",
        "SKIP_TRAINING = False          # True = skip training & evaluate restored/HF checkpoint",
        'EVAL_HF_REPO = None            # Optional public HF repo when SKIP_TRAINING=True (e.g. "Hanifanrn/nadijepa-checkpoints")',
        'EVAL_HF_SUBDIR = None          # Optional subfolder inside EVAL_HF_REPO (None -> <DATASET_MODE>/<ARM>/seed<SEED>)',
        'RESUME_MODE = "fresh"          # "fresh" | "require" (auto-discovers attached Kaggle input)',
        "RESUME_EVERY_N_MINUTES = 15    # Periodic full-state resume checkpoint interval in minutes",
        "MAX_SESSION_MINUTES = None     # Disabled by default (control per-session length via MAX_EPOCHS / MAX_SESSION_EPOCHS)",
        "MAX_SESSION_EPOCHS = None      # Optional per-session epoch cap (keeps MAX_EPOCHS LR curve intact)",
        "SESSION_XRAY_EPISODES = 16     # Interim Tier A X-Ray if paused before completion (0 = off)",
        "SESSION_EVAL_TASKS = 2         # Interim Tier B eval if paused before completion (0 = off)",
        "EVAL_NUM_TASKS = 50            # 50 (full benchmark) | 20 | 2 (quick test)",
        "THRESHOLD_MULTIPLIER = 1.0     # Inference slider r in {0.75, 1.0, 1.20} (only used for NadiJEPA arms)",
        'EXTRA_EVAL_OVERRIDES = ()      # Optional Hydra eval overrides, e.g. ("nadi_plan.h_cap=8",)',
        'EVAL_TAG_SUFFIX = ""           # Optional eval output tag, e.g. "hcap8"',
        "PROBE_MAX_EPISODES = 40        # Validation episodes for Offline Latent X-Ray: 40 (full) | 8 (quick test)",
        "",
        "RUN_PREFLIGHT_TESTS = True     # Run pytest suite before downloading data",
        "USE_WANDB = False",
    ]
    return "\n".join(lines)


def _kaggle_test_setup_source() -> str:
    return '''# === Cell 2: Clone Repo, Setup `uv` & Initialize End-to-End Runner ===
import subprocess
import sys

IS_KAGGLE = Path("/kaggle/working").exists()
WORK_ROOT = Path("/kaggle/working") if IS_KAGGLE else Path.cwd() / "_kaggle_local"
WORK_ROOT.mkdir(parents=True, exist_ok=True)
# Keep repo + ~6 GB .venv in ephemeral /tmp on Kaggle so they are NOT committed into /kaggle/working output
REPO_DIR = Path("/tmp/nadiJEPA") if IS_KAGGLE else WORK_ROOT / "nadiJEPA"

if not (REPO_DIR / ".git").exists():
    subprocess.run(["git", "clone", "--branch", REPO_BRANCH, REPO_URL, str(REPO_DIR)], check=True)
else:
    subprocess.run(["git", "fetch", "origin", REPO_BRANCH], cwd=REPO_DIR, check=True)
    subprocess.run(["git", "checkout", REPO_BRANCH], cwd=REPO_DIR, check=True)
    subprocess.run(["git", "pull", "--ff-only", "origin", REPO_BRANCH], cwd=REPO_DIR, check=True)

if str(REPO_DIR) not in sys.path:
    sys.path.insert(0, str(REPO_DIR))

from scripts.notebook_runner import ExperimentRunner

runner = ExperimentRunner(
    platform="kaggle",
    mode="full",
    env=ENV,
    arm=ARM,
    repo_dir=REPO_DIR,
    seed=SEED,
    dataset_mode=DATASET_MODE,
    total_transitions=TOTAL_TRANSITIONS,
    train_from_scratch=TRAIN_FROM_SCRATCH,
    max_epochs=MAX_EPOCHS,
    train_steps_per_epoch=TRAIN_STEPS_PER_EPOCH,
    val_steps_per_epoch=VAL_STEPS_PER_EPOCH,
    clip_start_stride=CLIP_START_STRIDE,
    global_batch_size=GLOBAL_BATCH_SIZE,
    skip_training=SKIP_TRAINING,
    resume_mode=RESUME_MODE,
    resume_every_n_minutes=RESUME_EVERY_N_MINUTES,
    max_session_minutes=MAX_SESSION_MINUTES,
    max_session_epochs=MAX_SESSION_EPOCHS,
    session_xray_episodes=SESSION_XRAY_EPISODES,
    session_eval_tasks=SESSION_EVAL_TASKS,
    eval_num_tasks=EVAL_NUM_TASKS,
    threshold_multiplier=THRESHOLD_MULTIPLIER,
    extra_eval_overrides=EXTRA_EVAL_OVERRIDES,
    eval_tag_suffix=EVAL_TAG_SUFFIX,
    hf_ckpt_repo=EVAL_HF_REPO,
    hf_ckpt_subdir=EVAL_HF_SUBDIR,
    probe_max_episodes=PROBE_MAX_EPISODES,
    run_preflight_tests=RUN_PREFLIGHT_TESTS,
    use_wandb=USE_WANDB,
)
runner.setup_env()'''


def build_kaggle_test_notebook(cfg: dict[str, object]) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    stem = Path(str(cfg["filename"])).stem
    prefix = f"kaggle_test_{stem}"
    cells = [
        _md_cell(
            f"{prefix}_md",
            f"""# NadiJEPA (Kaggle `T4 x2` Mini / E2E Test) — {cfg['title']}

{cfg['description']}

> **All-in-One Kaggle Workflow ("Save & Run All"):** Select **Accelerator: GPU T4 x2** and **Internet: On** (zero tokens or secrets required).
> - **Precision Note:** Kaggle `T4` runs `16-mixed` (FP16). Use Kaggle for fast **Mini / Stage-0** checks, and run full publication training (`fourroom_full` / `pusht_full`) on **Colab `L4`/`A100` (`bf16-mixed`)** so training precision matches Official H-JEPA.
> - **One Downloadable Output:** Cell 10 writes a single lean `*_artifacts.zip` directly into `/kaggle/working/` containing checkpoints, TensorBoard/CSV logs, `eval/` results, and `xray/` reports (excluding heavy `*_epoch_*_object.ckpt` and `lightning_resume/*` files).

### Notebook Flow
1. **Cell 1 *(Edit Here)*:** Environment, arm, small dataset (`DATASET_MODE` / `TOTAL_TRANSITIONS`), epochs/stride, and eval/X-Ray/slider/horizon settings.
2. **Cell 2:** Clone/update repo, setup `uv` Python 3.11, and initialize `ExperimentRunner(..., mode="full")`.
3. **Cell 3:** Validate resume state & restore any attached Kaggle input (`runner.validate_resume_state()` + `runner.restore_kaggle_input()`).
4. **Cell 4:** Pre-flight `pytest` gate (`runner.run_preflight_tests()`).
5. **Cell 5:** {cfg['download_desc']} (`runner.download_data()`).
6. **Cell 6:** Train on `T4 x2` DDP with live scalar polling and 15-min resume checkpoints (`runner.train()`).
7. **Cell 7:** Post-session diagnostics (runs Tier A+B only if paused early; auto-skipped when training completes).
8. **Cell 8:** Full Planning Evaluation (`runner.run_eval()`).
9. **Cell 9:** Offline Latent X-Ray (`runner.run_xray()`).
10. **Cell 10:** Package lean `*_artifacts.zip` to `/kaggle/working/` & print session timing summary.""",
        ),
        _code_cell(f"{prefix}_c1", _kaggle_test_config_source(cfg)),
        _code_cell(f"{prefix}_c2", _kaggle_test_setup_source()),
        _code_cell(
            f"{prefix}_c3_validate",
            "# === Cell 3: Validate Resume State & Restore Kaggle Input ===\nrunner.validate_resume_state()\nrunner.restore_kaggle_input()",
        ),
        _code_cell(
            f"{prefix}_c4_pytest",
            "# === Cell 4: Pre-Flight pytest Gate ===\nrunner.run_preflight_tests()",
        ),
        _code_cell(
            f"{prefix}_c5_download",
            f"# === Cell 5: {cfg['download_desc']} ===\nrunner.download_data()",
        ),
        _code_cell(f"{prefix}_c6_train", "# === Cell 6: Train on T4 x2 DDP ===\nrunner.train()"),
        _code_cell(
            f"{prefix}_c7_diag",
            "# === Cell 7: Post-Session Diagnostics (Paused Runs Only) ===\nSESSION_DIAG = runner.run_session_diagnostics()",
        ),
        _code_cell(
            f"{prefix}_c8_eval",
            "# === Cell 8: Planning Evaluation ===\nCKPT_PATH, EVAL_OUT_DIR = runner.run_eval()",
        ),
        _code_cell(
            f"{prefix}_c9_xray",
            "# === Cell 9: Offline Latent X-Ray ===\nXRAY_OUT = runner.run_xray(ckpt_path=CKPT_PATH, eval_out_dir=EVAL_OUT_DIR)",
        ),
        _code_cell(
            f"{prefix}_c10_zip",
            """# === Cell 10: Package Lean Artifact `.zip` & Timing Summary ===
ZIP_PATH = runner.package_and_summarize(
    session_start_time=NOTEBOOK_START_TIME,
    session_start_str=NOTEBOOK_START_STR,
)""",
        ),
    ]
    nb.cells = cells
    return nb


def generate_all_notebooks(*, check: bool = False) -> list[Path]:
    targets: list[tuple[Path, nbf.NotebookNode]] = []

    for colab_cfg in COLAB_SPECS:
        train_nb = build_colab_train_notebook(colab_cfg)
        nbf.validate(train_nb)
        targets.append(
            (REPO_ROOT / "notebooks" / "colab" / colab_cfg["env"] / colab_cfg["train_filename"], train_nb)
        )
        eval_nb = build_colab_eval_notebook(colab_cfg)
        nbf.validate(eval_nb)
        targets.append(
            (REPO_ROOT / "notebooks" / "colab" / colab_cfg["env"] / colab_cfg["eval_filename"], eval_nb)
        )

    for test_cfg in KAGGLE_TEST_SPECS:
        kaggle_test_nb = build_kaggle_test_notebook(test_cfg)
        nbf.validate(kaggle_test_nb)
        targets.append((REPO_ROOT / "notebooks" / "kaggle" / "test" / str(test_cfg["filename"]), kaggle_test_nb))

    expected_set = {p.resolve() for p, _ in targets}
    existing_ipynbs = {p.resolve() for p in (REPO_ROOT / "notebooks").rglob("*.ipynb")}
    stale = sorted(existing_ipynbs - expected_set)

    mismatches: list[Path] = []
    written: list[Path] = []
    for path, nb in targets:
        expected_text = nbf.writes(nb, version=4)
        if not expected_text.endswith("\n"):
            expected_text += "\n"
        if check:
            if not path.is_file() or path.read_text(encoding="utf-8") != expected_text:
                mismatches.append(path)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(expected_text, encoding="utf-8")
            written.append(path)

    if check:
        if mismatches or stale:
            parts = []
            if mismatches:
                parts.append(
                    f"drift in {len(mismatches)} file(s): "
                    + ", ".join(str(p.relative_to(REPO_ROOT)) for p in mismatches)
                )
            if stale:
                parts.append(
                    f"{len(stale)} stale notebook(s) on disk: "
                    + ", ".join(str(p.relative_to(REPO_ROOT)) for p in stale)
                )
            raise SystemExit(
                "; ".join(parts) + ". Run `python scripts/generate_notebooks.py` to sync."
            )
        print(f"OK: All {len(targets)} generated notebooks match on disk (zero stale files).")
    else:
        for stale_path in stale:
            stale_path.unlink()
        for obsolete_dir in (
            REPO_ROOT / "notebooks" / "kaggle" / "fourroom" / "train",
            REPO_ROOT / "notebooks" / "kaggle" / "fourroom" / "eval",
            REPO_ROOT / "notebooks" / "kaggle" / "fourroom",
        ):
            if obsolete_dir.is_dir() and not any(obsolete_dir.iterdir()):
                obsolete_dir.rmdir()
        print(
            f"Generated {len(written)} consolidated notebooks "
            "(8 Colab Train/Eval + 2 Kaggle Mini/E2E tests) "
            f"and removed {len(stale)} stale notebook(s)."
        )
    return [p for p, _ in targets]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify all 10 consolidated NadiJEPA notebooks.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if any notebook differs from generator output.")
    args = parser.parse_args()
    generate_all_notebooks(check=args.check)


if __name__ == "__main__":
    main()
