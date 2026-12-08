"""Deterministically generate all 24 per-arm NadiJEPA notebooks (12 Colab Push-T + 12 Kaggle FourRoom).

Usage:
    python scripts/generate_notebooks.py           # Generate / overwrite all 24 notebooks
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

from scripts.notebook_runner import ARM_ORDER, ARM_SPECS, ArmSpec  # noqa: E402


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


def _colab_config_source(spec: ArmSpec) -> str:
    lines = [
        f"# === Cell 2: User Configuration — {spec.title} ===",
        "",
        'REPO_URL = "https://github.com/hanriman/nadiJEPA.git"',
        'REPO_BRANCH = "main"',
        "",
        "SEED = 42                      # 42 | 43 | 44 (official H-JEPA checkpoints exist for 42, 43, 44)",
        'DATASET_MODE = "pusht_full"    # "pusht_full" (18,487-ep paper parity) | "pusht5k" (5k-ep fast test)',
    ]

    if spec.arm_kind == "official_1a":
        lines.extend(
            [
                "",
                "# Official Pretrained Checkpoint vs. Train From Scratch",
                "TRAIN_FROM_SCRATCH = False     # False = download official jepa-world-models/h-jepa ckpt (0 train compute)",
                f"MAX_EPOCHS = {spec.default_epochs}                 # Used only when TRAIN_FROM_SCRATCH = True",
                'TRAIN_STEPS_PER_EPOCH = "all"  # "all" (full dataset) | int (e.g. 100 steps for a ~2-min test)',
                'VAL_STEPS_PER_EPOCH = "all"    # "all" (full val set) | int (e.g. 10 steps for a quick test)',
                "CLIP_START_STRIDE = 1          # 1 (paper parity) | 5 (5x fewer clips/epoch)",
                "GLOBAL_BATCH_SIZE = 128        # Clips per optimizer step (keep 128 for SIGReg parity)",
            ]
        )
    elif spec.arm_kind == "trainable":
        lines.extend(
            [
                "",
                "# Training Schedule (for a ~2-min end-to-end test: MAX_EPOCHS=1, TRAIN_STEPS_PER_EPOCH=100, VAL_STEPS_PER_EPOCH=10, EVAL_NUM_TASKS=2)",
                f"MAX_EPOCHS = {spec.default_epochs}                 # {spec.default_epochs} (Push-T standard) | 1 (quick test)",
                'TRAIN_STEPS_PER_EPOCH = "all"  # "all" (full dataset) | int (e.g. 100 steps for a ~2-min test)',
                'VAL_STEPS_PER_EPOCH = "all"    # "all" (full val set) | int (e.g. 10 steps for a quick test)',
                "CLIP_START_STRIDE = 1          # 1 (paper parity) | 5 (5x fewer clips/epoch)",
                "GLOBAL_BATCH_SIZE = 128        # Clips per optimizer step (keep 128 for SIGReg parity)",
                "SKIP_TRAINING = False          # True to skip training and evaluate an existing checkpoint on Drive",
            ]
        )

    lines.extend(
        [
            "",
            "# Evaluation & Probing",
            "EVAL_NUM_TASKS = 50            # 50 (full paper benchmark) | 20 | 2 (quick test)",
        ]
    )
    if spec.is_nadi:
        lines.append(
            "THRESHOLD_MULTIPLIER = 1.0     # Inference slider r in [0.8, 1.25] (1.0 uses checkpoint tau directly)"
        )
    lines.extend(
        [
            "PROBE_MAX_EPISODES = 40        # Validation episodes for Offline Latent X-Ray: 40 (full) | 8 (quick test)",
            "RUN_PREFLIGHT_TESTS = True     # Run pytest suite before downloading data",
        ]
    )

    if spec.arm_kind != "eval_only_arm5":
        lines.extend(
            [
                "",
                "# Hardware & DataLoader Overrides",
                'PRECISION = "auto"             # "auto" (bf16-mixed on L4/A100, 16-mixed on T4) | "bf16-mixed" | "16-mixed"',
                'GRAD_CHECKPOINTING = "auto"    # "auto" (chunked ViT on <60 GB GPUs, off on A100-80G) | "true" | "false"',
            ]
        )
        if spec.is_nadi:
            lines.append(
                'MAMBA_BACKEND = "auto"         # "auto" (CUDA mamba-ssm on Ampere+ if installed, else PyTorch SSD) | "pytorch" | "cuda"'
            )
        lines.extend(
            [
                'NUM_WORKERS = "auto"           # "auto" (adapts to Colab host RAM) | 0 | 1 | 2 | 4',
                'PREFETCH_FACTOR = "auto"       # "auto" | 1 | 2',
                'PIN_MEMORY = "auto"            # "auto" | True | False',
            ]
        )

    lines.extend(
        [
            "",
            "# Google Drive Output & Logging",
            'DRIVE_OUTPUT_SUBDIR = "Document/research/nadiJEPA"',
            "USE_WANDB = False",
        ]
    )
    return "\n".join(lines)


def _colab_setup_source(spec: ArmSpec) -> str:
    runner_kwargs = [
        '    platform="colab",',
        '    env="pusht",',
        f'    arm="{spec.arm}",',
        "    repo_dir=REPO_DIR,",
        "    seed=SEED,",
        "    dataset_mode=DATASET_MODE,",
    ]
    if spec.arm_kind == "official_1a":
        runner_kwargs.extend(
            [
                "    train_from_scratch=TRAIN_FROM_SCRATCH,",
                "    max_epochs=MAX_EPOCHS,",
                "    train_steps_per_epoch=TRAIN_STEPS_PER_EPOCH,",
                "    val_steps_per_epoch=VAL_STEPS_PER_EPOCH,",
                "    clip_start_stride=CLIP_START_STRIDE,",
                "    global_batch_size=GLOBAL_BATCH_SIZE,",
            ]
        )
    elif spec.arm_kind == "trainable":
        runner_kwargs.extend(
            [
                "    max_epochs=MAX_EPOCHS,",
                "    train_steps_per_epoch=TRAIN_STEPS_PER_EPOCH,",
                "    val_steps_per_epoch=VAL_STEPS_PER_EPOCH,",
                "    clip_start_stride=CLIP_START_STRIDE,",
                "    global_batch_size=GLOBAL_BATCH_SIZE,",
                "    skip_training=SKIP_TRAINING,",
            ]
        )
    runner_kwargs.append("    eval_num_tasks=EVAL_NUM_TASKS,")
    if spec.is_nadi:
        runner_kwargs.append("    threshold_multiplier=THRESHOLD_MULTIPLIER,")
    runner_kwargs.extend(
        [
            "    probe_max_episodes=PROBE_MAX_EPISODES,",
            "    run_preflight_tests=RUN_PREFLIGHT_TESTS,",
        ]
    )
    if spec.arm_kind != "eval_only_arm5":
        runner_kwargs.extend(
            [
                "    precision=PRECISION,",
                "    grad_checkpointing=GRAD_CHECKPOINTING,",
            ]
        )
        if spec.is_nadi:
            runner_kwargs.append("    mamba_backend=MAMBA_BACKEND,")
        runner_kwargs.extend(
            [
                "    num_workers=NUM_WORKERS,",
                "    prefetch_factor=PREFETCH_FACTOR,",
                "    pin_memory=PIN_MEMORY,",
            ]
        )
    runner_kwargs.extend(
        [
            "    drive_output_subdir=DRIVE_OUTPUT_SUBDIR,",
            "    use_wandb=USE_WANDB,",
        ]
    )
    kwargs_block = "\n".join(runner_kwargs)
    return f'''# === Cell 3: Clone Repo, Setup `uv`, Initialize Runner & Pre-Flight Tests ===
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
{kwargs_block}
)
runner.setup_env()
runner.run_preflight_tests()'''


def build_colab_notebook(spec: ArmSpec) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }

    if spec.arm_kind == "eval_only_arm5":
        quick_tip = (
            "This arm is **eval-only**: it automatically loads your trained `6_nadijepa_l2` checkpoint "
            "from Google Drive and runs every-step replanning (`nadi_plan.every_step_replan=true`). "
            "For a quick test, set `EVAL_NUM_TASKS = 2` and `PROBE_MAX_EPISODES = 8` and click **Run All**."
        )
        flow_steps = (
            "1. **Cell 1:** Session start timestamp, GPU check, and Google Drive mount.\n"
            "2. **Cell 2 *(Edit Here)*:** Seed, dataset mode, and eval settings.\n"
            "3. **Cell 3:** Clone/update repo, `uv` Python 3.11 setup, and pre-flight `pytest` gate.\n"
            "4. **Cell 4:** Download Push-T validation & eval trajectories (skips training HDF5).\n"
            "5. **Cell 5:** Every-step Push-T planning eval + Offline Latent X-Ray (`probe_latents.py`).\n"
            "6. **Cell 6:** Package lean artifact `.zip` to Google Drive and print timing summary."
        )
    elif spec.arm_kind == "official_1a":
        quick_tip = (
            "Defaults to `TRAIN_FROM_SCRATCH = False`, which downloads the official pretrained checkpoint "
            "from `jepa-world-models/h-jepa` (0 training compute) and skips the training HDF5. "
            "Set `TRAIN_FROM_SCRATCH = True` (and e.g. `MAX_EPOCHS = 1`, `TRAIN_STEPS_PER_EPOCH = 100`, "
            "`VAL_STEPS_PER_EPOCH = 10`, `EVAL_NUM_TASKS = 2`) and click **Run All** to test training end-to-end."
        )
        flow_steps = (
            "1. **Cell 1:** Session start timestamp, GPU check, and Google Drive mount.\n"
            "2. **Cell 2 *(Edit Here)*:** Seed, dataset mode, official vs. scratch toggle, and eval settings.\n"
            "3. **Cell 3:** Clone/update repo, `uv` Python 3.11 setup, and pre-flight `pytest` gate.\n"
            "4. **Cell 4:** Download official pretrained checkpoint (or training HDF5 if `TRAIN_FROM_SCRATCH=True`) + eval tasks.\n"
            "5. **Cell 5:** Train (auto-skipped when `TRAIN_FROM_SCRATCH=False`).\n"
            "6. **Cell 6:** Push-T planning eval + Offline Latent X-Ray (`probe_latents.py`).\n"
            "7. **Cell 7:** Package lean artifact `.zip` to Google Drive and print timing summary."
        )
    else:
        quick_tip = (
            "**Just click Run All:** By default, this notebook runs full training (`TRAIN_STEPS_PER_EPOCH = \"all\"`, "
            "`VAL_STEPS_PER_EPOCH = \"all\"`). For a ~2-minute end-to-end test, edit Cell 2 to "
            "`MAX_EPOCHS = 1`, `TRAIN_STEPS_PER_EPOCH = 100`, `VAL_STEPS_PER_EPOCH = 10`, `EVAL_NUM_TASKS = 2`, "
            "`PROBE_MAX_EPISODES = 8` (optionally `DATASET_MODE = \"pusht5k\"`) and click **Run All**—it runs the "
            "exact same training → eval → X-Ray → zip pipeline into an isolated `*_s100` folder."
        )
        flow_steps = (
            "1. **Cell 1:** Session start timestamp, GPU check, and Google Drive mount.\n"
            "2. **Cell 2 *(Edit Here)*:** Seed, dataset mode, epochs/steps, and eval settings.\n"
            "3. **Cell 3:** Clone/update repo, `uv` Python 3.11 setup, and pre-flight `pytest` gate.\n"
            "4. **Cell 4:** Download public Push-T dataset & 50-task eval suite to local SSD.\n"
            "5. **Cell 5:** Train model (checkpoints saved directly to Google Drive).\n"
            "6. **Cell 6:** Push-T planning eval + Offline Latent X-Ray (`probe_latents.py`).\n"
            "7. **Cell 7:** Package lean artifact `.zip` to Google Drive and print timing summary."
        )

    prefix = f"colab_pusht_{spec.arm}"
    cells = [
        _md_cell(
            f"{prefix}_md",
            f"""# NadiJEPA (Colab) — {spec.title}

{spec.description}

> **Persistent Output:** Checkpoints, logs, eval metrics, Latent X-Ray reports, and lean `.zip` archives are saved to Google Drive under `/content/drive/MyDrive/Document/research/nadiJEPA`. All downloads are public and token-free.
>
> {quick_tip}

### Notebook Flow
{flow_steps}""",
        ),
        _colab_startup_cell(f"{prefix}_c1"),
        _code_cell(f"{prefix}_c2", _colab_config_source(spec)),
        _code_cell(f"{prefix}_c3", _colab_setup_source(spec)),
        _code_cell(f"{prefix}_c4", "# === Cell 4: Download Public Push-T Dataset & Eval Trajectories ===\nrunner.download_data()"),
    ]

    if spec.arm_kind != "eval_only_arm5":
        cells.append(
            _code_cell(
                f"{prefix}_c5_train",
                "# === Cell 5: Train ===\nrunner.train(fraction_train_times=FRACTION_TRAIN_TIMES)",
            )
        )
        eval_num, zip_num = 6, 7
    else:
        eval_num, zip_num = 5, 6

    cells.append(
        _code_cell(
            f"{prefix}_c{eval_num}_eval",
            f"# === Cell {eval_num}: Push-T Planning Eval & Offline Latent X-Ray ===\nCKPT_PATH, EVAL_OUT_DIR, XRAY_OUT = runner.eval_and_xray()",
        )
    )
    cells.append(
        _code_cell(
            f"{prefix}_c{zip_num}_zip",
            f"""# === Cell {zip_num}: Package Lean Artifact `.zip` to Google Drive & Timing Summary ===
ZIP_PATH = runner.package_and_summarize(
    session_start_time=NOTEBOOK_START_TIME,
    session_start_str=NOTEBOOK_START_STR,
    fraction_train_times=FRACTION_TRAIN_TIMES,
)""",
        )
    )

    nb.cells = cells
    return nb


def _kaggle_config_source(spec: ArmSpec) -> str:
    lines = [
        f"# === Cell 1: Session Start & User Configuration — {spec.title} ===",
        "import datetime",
        "import time",
        "from pathlib import Path",
        "",
        "NOTEBOOK_START_TIME = time.time()",
        "NOTEBOOK_START_STR = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')",
        "print(f'=== Notebook Started: {NOTEBOOK_START_STR} ===')",
        "",
        'REPO_URL = "https://github.com/hanriman/nadiJEPA.git"',
        'REPO_BRANCH = "main"',
        "",
        "SEED = 42                      # 42 | 43 | 44 (official FourRoom checkpoints exist for 42, 43, 44)",
    ]

    if spec.arm_kind == "official_1a":
        lines.extend(
            [
                "",
                "# Official Pretrained Checkpoint vs. Train From Scratch",
                "TRAIN_FROM_SCRATCH = False     # False = download official jepa-world-models/h-jepa ckpt (0 train compute)",
                f"MAX_EPOCHS = {spec.default_epochs}                 # Used only when TRAIN_FROM_SCRATCH = True",
                'TRAIN_STEPS_PER_EPOCH = "all"  # "all" (full dataset) | int (e.g. 100 steps for a ~2-min test)',
                'VAL_STEPS_PER_EPOCH = "all"    # "all" (full val set) | int (e.g. 10 steps for a quick test)',
                "CLIP_START_STRIDE = 5          # 5 fits inside one 12h Kaggle T4 x2 session (set 1 for dense sliding windows)",
                "GLOBAL_BATCH_SIZE = 128        # Clips per optimizer step (64/GPU x 2 T4s = 128)",
            ]
        )
    elif spec.arm_kind == "trainable":
        lines.extend(
            [
                "",
                "# Training Schedule (for a ~2-min end-to-end test: MAX_EPOCHS=1, TRAIN_STEPS_PER_EPOCH=100, VAL_STEPS_PER_EPOCH=10, EVAL_NUM_TASKS=2)",
                f"MAX_EPOCHS = {spec.default_epochs}                 # {spec.default_epochs} (FourRoom standard) | 1 (quick test)",
                'TRAIN_STEPS_PER_EPOCH = "all"  # "all" (full dataset) | int (e.g. 100 steps for a ~2-min test)',
                'VAL_STEPS_PER_EPOCH = "all"    # "all" (full val set) | int (e.g. 10 steps for a quick test)',
                "CLIP_START_STRIDE = 5          # 5 fits 7 epochs inside one 12h Kaggle T4 x2 session (set 1 for dense sliding windows)",
                "GLOBAL_BATCH_SIZE = 128        # Clips per optimizer step (64/GPU x 2 T4s = 128)",
                "SKIP_TRAINING = False          # True for eval-only (optionally with RESUME_FROM_KAGGLE_INPUT)",
            ]
        )

    lines.extend(
        [
            "",
            "# Evaluation & Probing",
            "EVAL_NUM_TASKS = 50            # 50 (full FourRoom benchmark) | 20 | 2 (quick test)",
        ]
    )
    if spec.is_nadi:
        lines.append(
            "THRESHOLD_MULTIPLIER = 1.0     # Inference slider r in [0.8, 1.25] (1.0 uses checkpoint tau directly)"
        )
    lines.extend(
        [
            "PROBE_MAX_EPISODES = 40        # Validation episodes for Offline Latent X-Ray: 40 (full) | 8 (quick test)",
            "RUN_PREFLIGHT_TESTS = True     # Run pytest suite before downloading data",
            'RESUME_FROM_KAGGLE_INPUT = None  # Optional: "/kaggle/input/nadijepa-run/ckpts/fourroom/.../seed42"',
            "USE_WANDB = False",
        ]
    )
    return "\n".join(lines)


def _kaggle_setup_source(spec: ArmSpec) -> str:
    runner_kwargs = [
        '    platform="kaggle",',
        '    env="fourroom",',
        f'    arm="{spec.arm}",',
        "    repo_dir=REPO_DIR,",
        "    seed=SEED,",
        '    dataset_mode="fourroom_full",',
    ]
    if spec.arm_kind == "official_1a":
        runner_kwargs.extend(
            [
                "    train_from_scratch=TRAIN_FROM_SCRATCH,",
                "    max_epochs=MAX_EPOCHS,",
                "    train_steps_per_epoch=TRAIN_STEPS_PER_EPOCH,",
                "    val_steps_per_epoch=VAL_STEPS_PER_EPOCH,",
                "    clip_start_stride=CLIP_START_STRIDE,",
                "    global_batch_size=GLOBAL_BATCH_SIZE,",
            ]
        )
    elif spec.arm_kind == "trainable":
        runner_kwargs.extend(
            [
                "    max_epochs=MAX_EPOCHS,",
                "    train_steps_per_epoch=TRAIN_STEPS_PER_EPOCH,",
                "    val_steps_per_epoch=VAL_STEPS_PER_EPOCH,",
                "    clip_start_stride=CLIP_START_STRIDE,",
                "    global_batch_size=GLOBAL_BATCH_SIZE,",
                "    skip_training=SKIP_TRAINING,",
            ]
        )
    runner_kwargs.append("    eval_num_tasks=EVAL_NUM_TASKS,")
    if spec.is_nadi:
        runner_kwargs.append("    threshold_multiplier=THRESHOLD_MULTIPLIER,")
    runner_kwargs.extend(
        [
            "    probe_max_episodes=PROBE_MAX_EPISODES,",
            "    run_preflight_tests=RUN_PREFLIGHT_TESTS,",
            "    resume_from_kaggle_input=RESUME_FROM_KAGGLE_INPUT,",
            "    use_wandb=USE_WANDB,",
        ]
    )
    kwargs_block = "\n".join(runner_kwargs)
    return f'''# === Cell 2: Clone Repo, Setup `uv`, Initialize Runner & Pre-Flight Tests ===
import subprocess
import sys

IS_KAGGLE = Path("/kaggle/working").exists()
WORK_ROOT = Path("/kaggle/working") if IS_KAGGLE else Path.cwd() / "_kaggle_local"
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
{kwargs_block}
)
runner.setup_env()
runner.run_preflight_tests()'''


def build_kaggle_notebook(spec: ArmSpec) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }

    if spec.arm_kind == "eval_only_arm5":
        quick_tip = (
            "This arm is **eval-only**: attach or point `RESUME_FROM_KAGGLE_INPUT` to your trained "
            "`6_nadijepa_l2` checkpoint (or reuse it in `/kaggle/working/ckpts`) to run every-step "
            "replanning (`nadi_plan.every_step_replan=true`)."
        )
        flow_steps = (
            "1. **Cell 1 *(Edit Here)*:** Session timestamp, seed, and eval settings.\n"
            "2. **Cell 2:** Clone/update repo, `uv` Python 3.11 setup, and pre-flight `pytest` gate.\n"
            "3. **Cell 3:** Download official FourRoom val HDF5 + 50-task eval suite (skips training HDF5).\n"
            "4. **Cell 4:** Sharded 2-GPU every-step FourRoom eval + Offline Latent X-Ray (`probe_latents.py`).\n"
            "5. **Cell 5:** Package lean artifact `.zip` and print timing summary."
        )
    elif spec.arm_kind == "official_1a":
        quick_tip = (
            "Defaults to `TRAIN_FROM_SCRATCH = False`, which downloads the official pretrained FourRoom "
            "checkpoint from `jepa-world-models/h-jepa` (0 training compute) and skips downloading `fourroom_tp35_d1.h5`. "
            "Set `TRAIN_FROM_SCRATCH = True` to train from scratch."
        )
        flow_steps = (
            "1. **Cell 1 *(Edit Here)*:** Session timestamp, seed, official vs. scratch toggle, and eval settings.\n"
            "2. **Cell 2:** Clone/update repo, `uv` Python 3.11 setup, and pre-flight `pytest` gate.\n"
            "3. **Cell 3:** Download official pretrained checkpoint (or training HDF5) + FourRoom 50-task eval suite.\n"
            "4. **Cell 4:** Train on `T4 x2` DDP (auto-skipped when `TRAIN_FROM_SCRATCH=False`).\n"
            "5. **Cell 5:** Sharded 2-GPU FourRoom eval + Offline Latent X-Ray (`probe_latents.py`).\n"
            "6. **Cell 6:** Package lean artifact `.zip` and print timing summary."
        )
    else:
        quick_tip = (
            "**Just click Run All:** By default, this notebook runs full 7-epoch training on the official "
            "FourRoom Distractors dataset (`fourroom_tp35_d1.h5`, 4.06 GB). For a ~2-minute end-to-end test, "
            "edit Cell 1 to `MAX_EPOCHS = 1`, `TRAIN_STEPS_PER_EPOCH = 100`, `VAL_STEPS_PER_EPOCH = 10`, "
            "`EVAL_NUM_TASKS = 2`, `PROBE_MAX_EPISODES = 8` and click **Run All**."
        )
        flow_steps = (
            "1. **Cell 1 *(Edit Here)*:** Session timestamp, seed, epochs/steps, and eval settings.\n"
            "2. **Cell 2:** Clone/update repo, `uv` Python 3.11 setup, and pre-flight `pytest` gate.\n"
            "3. **Cell 3:** Download official FourRoom Distractors dataset (4.06 GB) & 50-task eval suite.\n"
            "4. **Cell 4:** Train on `T4 x2` DDP (`GLOBAL_BATCH_SIZE=128`, `16-mixed`, 30s VRAM polling).\n"
            "5. **Cell 5:** Sharded 2-GPU FourRoom eval + Offline Latent X-Ray (`probe_latents.py`).\n"
            "6. **Cell 6:** Package lean artifact `.zip` and print timing summary."
        )

    prefix = f"kaggle_fourroom_{spec.arm}"
    cells = [
        _md_cell(
            f"{prefix}_md",
            f"""# NadiJEPA (Kaggle `T4 x2`) — {spec.title}

{spec.description}

> **Kaggle Setup:** Select **Accelerator: GPU T4 x2** and **Internet: On** (zero tokens or secrets required; official FourRoom Distractors data is 4.06 GB and downloads anonymously from `jepa-world-models/h-jepa`).
>
> {quick_tip}

### Notebook Flow
{flow_steps}""",
        ),
        _code_cell(f"{prefix}_c1", _kaggle_config_source(spec)),
        _code_cell(f"{prefix}_c2", _kaggle_setup_source(spec)),
        _code_cell(
            f"{prefix}_c3",
            "# === Cell 3: Download Official FourRoom Distractors Dataset & Eval Suite ===\nrunner.download_data()",
        ),
    ]

    if spec.arm_kind != "eval_only_arm5":
        cells.append(_code_cell(f"{prefix}_c4_train", "# === Cell 4: Train on T4 x2 DDP ===\nrunner.train()"))
        eval_num, zip_num = 5, 6
    else:
        eval_num, zip_num = 4, 5

    cells.append(
        _code_cell(
            f"{prefix}_c{eval_num}_eval",
            f"# === Cell {eval_num}: Sharded 2-GPU FourRoom Eval & Offline Latent X-Ray ===\nCKPT_PATH, EVAL_OUT_DIR, XRAY_OUT = runner.eval_and_xray()",
        )
    )
    cells.append(
        _code_cell(
            f"{prefix}_c{zip_num}_zip",
            f"""# === Cell {zip_num}: Package Lean Artifact `.zip` & Timing Summary ===
ZIP_PATH = runner.package_and_summarize(
    session_start_time=NOTEBOOK_START_TIME,
    session_start_str=NOTEBOOK_START_STR,
)""",
        )
    )

    nb.cells = cells
    return nb


def generate_all_notebooks(*, check: bool = False) -> list[Path]:
    targets: list[tuple[Path, nbf.NotebookNode]] = []
    for arm in ARM_ORDER:
        colab_spec = ARM_SPECS["pusht"][arm]
        colab_nb = build_colab_notebook(colab_spec)
        nbf.validate(colab_nb)
        targets.append((REPO_ROOT / "notebooks" / "colab" / "pusht" / colab_spec.notebook_filename, colab_nb))

        kaggle_spec = ARM_SPECS["fourroom"][arm]
        kaggle_nb = build_kaggle_notebook(kaggle_spec)
        nbf.validate(kaggle_nb)
        targets.append((REPO_ROOT / "notebooks" / "kaggle" / "fourroom" / kaggle_spec.notebook_filename, kaggle_nb))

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
        if mismatches:
            rel = ", ".join(str(p.relative_to(REPO_ROOT)) for p in mismatches)
            raise SystemExit(
                f"Notebook drift detected in {len(mismatches)} file(s): {rel}. "
                "Run `python scripts/generate_notebooks.py` to regenerate."
            )
        print(f"OK: All {len(targets)} generated notebooks match on disk.")
    else:
        print(f"Generated {len(written)} notebooks (12 Colab Push-T + 12 Kaggle FourRoom).")
    return [p for p, _ in targets]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify all 24 per-arm NadiJEPA notebooks.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if any notebook differs from generator output.")
    args = parser.parse_args()
    generate_all_notebooks(check=args.check)


if __name__ == "__main__":
    main()
