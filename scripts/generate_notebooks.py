"""Deterministically generate all 34 NadiJEPA notebooks:
- 12 Colab Push-T notebooks under `notebooks/colab/pusht/`
- 8 Kaggle FourRoom training notebooks under `notebooks/kaggle/fourroom/train/` (trainable arms only; official baselines use pretrained checkpoints in `eval/`)
- 12 Kaggle FourRoom evaluation notebooks under `notebooks/kaggle/fourroom/eval/`
- 2 Kaggle end-to-end mini/small test notebooks under `notebooks/kaggle/test/` (`Train -> Eval -> X-Ray -> Zip`)

Usage:
    python scripts/generate_notebooks.py           # Generate / overwrite all 34 notebooks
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
        'DATASET_MODE = "pusht_full"    # "pusht_full" (18,487-ep paper parity) | "pusht10k" (10k-ep) | "pusht5k" (5k-ep)',
    ]

    if spec.arm_kind == "official_1a":
        lines.extend(
            [
                "",
                "# Official Pretrained Checkpoint vs. Train From Scratch",
                "TRAIN_FROM_SCRATCH = False     # False = download official jepa-world-models/h-jepa ckpt (0 train compute)",
                f"MAX_EPOCHS = {spec.default_epochs}                 # Total target epochs (keep FIXED across resumed sessions for cosine LR)",
                'TRAIN_STEPS_PER_EPOCH = "all"  # "all" (full dataset) | int (e.g. 100 steps for a ~2-min test)',
                'VAL_STEPS_PER_EPOCH = "all"    # "all" (full val set) | int (e.g. 10 steps for a quick test)',
                "CLIP_START_STRIDE = 1          # 1 (exact original H-JEPA T1=7 paper setting)",
                "GLOBAL_BATCH_SIZE = 128        # Clips per optimizer step (keep 128 for SIGReg parity)",
                "",
                "# Multi-Session Resume & Post-Session Diagnostics (validated BEFORE pre-flight tests & data download)",
                'RESUME_MODE = "fresh"          # "fresh" (Session 1; fails if ckpt exists) | "require" (Session 2+; fails if missing/wrong GPU)',
                "RESUME_EVERY_N_MINUTES = 15    # Background Drive safety checkpoint interval in minutes",
                "MAX_SESSION_EPOCHS = None      # Optional per-session epoch cap (e.g. 2 for ~6.4h L4 chunks; keeps MAX_EPOCHS LR curve)",
                "MAX_SESSION_MINUTES = None     # Optional wall-clock pause cap in minutes (e.g. 360)",
                "SESSION_XRAY_EPISODES = 16     # Tier A fast Latent X-Ray on paused session checkpoints (0 = off)",
                "SESSION_EVAL_TASKS = 2         # Tier B mini planning eval on paused session checkpoints (0 = off)",
            ]
        )
    elif spec.arm_kind == "trainable":
        lines.extend(
            [
                "",
                "# Training Schedule (for a ~2-min end-to-end test: MAX_EPOCHS=1, TRAIN_STEPS_PER_EPOCH=100, VAL_STEPS_PER_EPOCH=10, EVAL_NUM_TASKS=2)",
                f"MAX_EPOCHS = {spec.default_epochs}                 # {spec.default_epochs} (Push-T standard — keep FIXED across resumed sessions for cosine LR)",
                'TRAIN_STEPS_PER_EPOCH = "all"  # "all" (full dataset) | int (e.g. 100 steps for a ~2-min test)',
                'VAL_STEPS_PER_EPOCH = "all"    # "all" (full val set) | int (e.g. 10 steps for a quick test)',
                "CLIP_START_STRIDE = 3          # 3 (Option A: T1=16, 1.67x more updates & faster than stride=5) | 1 (dense)",
                "GLOBAL_BATCH_SIZE = 128        # Clips per optimizer step (keep 128 for SIGReg parity)",
                "SKIP_TRAINING = False          # True to skip training and evaluate an existing checkpoint on Drive",
                "",
                "# Multi-Session Resume & Post-Session Diagnostics (validated BEFORE pre-flight tests & data download)",
                'RESUME_MODE = "fresh"          # "fresh" (Session 1; fails if ckpt exists) | "require" (Session 2+; fails if missing/wrong GPU)',
                "RESUME_EVERY_N_MINUTES = 15    # Background Drive safety checkpoint interval in minutes",
                "MAX_SESSION_EPOCHS = None      # Optional per-session epoch cap (e.g. 2 for ~6.4h L4 chunks; keeps MAX_EPOCHS LR curve)",
                "MAX_SESSION_MINUTES = None     # Optional wall-clock pause cap in minutes (e.g. 360)",
                "SESSION_XRAY_EPISODES = 16     # Tier A fast Latent X-Ray on paused session checkpoints (0 = off)",
                "SESSION_EVAL_TASKS = 2         # Tier B mini planning eval on paused session checkpoints (0 = off)",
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
            "THRESHOLD_MULTIPLIER = 1.0     # Inference slider r in [0.75, 1.20] (1.0 uses checkpoint tau directly)"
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
                "    resume_mode=RESUME_MODE,",
                "    resume_every_n_minutes=RESUME_EVERY_N_MINUTES,",
                "    max_session_epochs=MAX_SESSION_EPOCHS,",
                "    max_session_minutes=MAX_SESSION_MINUTES,",
                "    session_xray_episodes=SESSION_XRAY_EPISODES,",
                "    session_eval_tasks=SESSION_EVAL_TASKS,",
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
                "    resume_mode=RESUME_MODE,",
                "    resume_every_n_minutes=RESUME_EVERY_N_MINUTES,",
                "    max_session_epochs=MAX_SESSION_EPOCHS,",
                "    max_session_minutes=MAX_SESSION_MINUTES,",
                "    session_xray_episodes=SESSION_XRAY_EPISODES,",
                "    session_eval_tasks=SESSION_EVAL_TASKS,",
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
    return f'''# === Cell 3: Clone Repo, Setup `uv` & Initialize Runner ===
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
runner.setup_env()'''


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
            "3. **Cell 3:** Clone/update repo & `uv` Python 3.11 environment setup.\n"
            "4. **Cell 4:** Fail-loud checkpoint validation (`runner.validate_resume_state()`).\n"
            "5. **Cell 5:** Pre-flight `pytest` gate (`runner.run_preflight_tests()`).\n"
            "6. **Cell 6:** Download Push-T validation & eval trajectories (skips training HDF5).\n"
            "7. **Cell 7:** Every-step Push-T Planning Eval (`runner.run_eval()`).\n"
            "8. **Cell 8:** Offline Latent X-Ray (`runner.run_xray()`).\n"
            "9. **Cell 9:** Package lean artifact `.zip` to Google Drive and print timing summary."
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
            "3. **Cell 3:** Clone/update repo & `uv` Python 3.11 environment setup.\n"
            "4. **Cell 4:** Fail-loud resume & hardware lock validation (`runner.validate_resume_state()`).\n"
            "5. **Cell 5:** Pre-flight `pytest` gate (`runner.run_preflight_tests()`).\n"
            "6. **Cell 6:** Download official pretrained checkpoint (or training HDF5 if `TRAIN_FROM_SCRATCH=True`) + eval tasks.\n"
            "7. **Cell 7:** Train (auto-skipped when `TRAIN_FROM_SCRATCH=False`).\n"
            "8. **Cell 8:** Post-session diagnostics — Tier B 2-task eval + Tier A Latent X-Ray on paused runs.\n"
            "9. **Cell 9:** Push-T Planning Eval (`runner.run_eval()`).\n"
            "10. **Cell 10:** Offline Latent X-Ray (`runner.run_xray()`).\n"
            "11. **Cell 11:** Package lean artifact `.zip` to Google Drive and print timing summary."
        )
    else:
        quick_tip = (
            "**Multi-Session Resume (No GPU Mixing):** Keep `MAX_EPOCHS` fixed across all sessions (for exact cosine LR) "
            "and optionally set `MAX_SESSION_EPOCHS = 2` (~6.4h/session on L4). Use `RESUME_MODE = \"fresh\"` on Session 1, "
            "then switch to `RESUME_MODE = \"require\"` on Session 2+ (validated in **Cell 4** before pytest & data download). "
            "Each paused session runs Tier A (16-ep X-Ray) + Tier B (2-task eval) health checks automatically."
        )
        flow_steps = (
            "1. **Cell 1:** Session start timestamp, GPU check, and Google Drive mount.\n"
            "2. **Cell 2 *(Edit Here)*:** Seed, dataset mode, epochs/resume/diagnostic settings, and eval settings.\n"
            "3. **Cell 3:** Clone/update repo & `uv` Python 3.11 environment setup.\n"
            "4. **Cell 4:** Fail-loud resume & same-GPU fingerprint validation (`runner.validate_resume_state()`).\n"
            "5. **Cell 5:** Pre-flight `pytest` gate (`runner.run_preflight_tests()`).\n"
            "6. **Cell 6:** Download public Push-T dataset & 50-task eval suite to local SSD (`runner.download_data()`).\n"
            "7. **Cell 7:** Train model with live scalar polling, epoch summary table, and 15-min Drive checkpoints.\n"
            "8. **Cell 8:** Post-session diagnostics — Tier B 2-task mini eval + Tier A 16-ep Latent X-Ray + health flags (paused runs).\n"
            "9. **Cell 9:** Final Push-T Planning Eval (`runner.run_eval()`, skipped cleanly if paused).\n"
            "10. **Cell 10:** Final Offline Latent X-Ray (`runner.run_xray()`, skipped cleanly if paused).\n"
            "11. **Cell 11:** Package lean artifact `.zip` (incl. `session_diagnostics/`) and print timing summary."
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
            "# === Cell 6: Download Public Push-T Dataset & Eval Trajectories ===\nrunner.download_data()",
        ),
    ]

    if spec.arm_kind != "eval_only_arm5":
        cells.append(
            _code_cell(
                f"{prefix}_c7_train",
                "# === Cell 7: Train ===\nrunner.train(fraction_train_times=FRACTION_TRAIN_TIMES)",
            )
        )
        cells.append(
            _code_cell(
                f"{prefix}_c8_diag",
                "# === Cell 8: Post-Session Diagnostics (Tier B Mini Eval + Tier A Latent X-Ray) ===\nSESSION_DIAG = runner.run_session_diagnostics()",
            )
        )
        eval_num, xray_num, zip_num = 9, 10, 11
    else:
        eval_num, xray_num, zip_num = 7, 8, 9

    cells.append(
        _code_cell(
            f"{prefix}_c{eval_num}_eval",
            f"# === Cell {eval_num}: Push-T Planning Eval ===\nCKPT_PATH, EVAL_OUT_DIR = runner.run_eval()",
        )
    )
    cells.append(
        _code_cell(
            f"{prefix}_c{xray_num}_xray",
            f"# === Cell {xray_num}: Offline Latent X-Ray ===\nXRAY_OUT = runner.run_xray(ckpt_path=CKPT_PATH, eval_out_dir=EVAL_OUT_DIR)",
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


def _kaggle_train_config_source(spec: ArmSpec) -> str:
    default_stride = 1 if spec.arm_kind == "official_1a" else 3
    stride_comment = (
        "1 (exact original H-JEPA T1=7 paper setting)"
        if spec.arm_kind == "official_1a"
        else "3 (Option A: T1=16, 1.67x more updates & fits one 12h Kaggle T4 x2 session) | 1 (dense)"
    )
    lines = [
        f"# === Cell 1: Session Start & Training Configuration — {spec.title} ===",
        "import datetime",
        "import time",
        "from pathlib import Path",
        "",
        "NOTEBOOK_START_TIME = time.time()",
        "NOTEBOOK_START_STR = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')",
        "print(f'=== Kaggle Train Session Started: {NOTEBOOK_START_STR} ===')",
        "",
        'REPO_URL = "https://github.com/hanriman/nadiJEPA.git"',
        'REPO_BRANCH = "main"',
        "",
        "SEED = 42                      # 42 | 43 | 44",
        'DATASET_MODE = "fourroom_full" # "fourroom_full" (1M, paper parity) | "fourroom_mini" (250k fast A/B; recommend stride=2, 8-10 ep)',
        "",
        "# Training Schedule (keep MAX_EPOCHS fixed across resumed Kaggle commits for exact cosine LR)",
        f"MAX_EPOCHS = {spec.default_epochs}                 # {spec.default_epochs} (FourRoom standard) | 1 (quick test)",
        'TRAIN_STEPS_PER_EPOCH = "all"  # "all" (full dataset) | int (e.g. 100 steps for a ~2-min test)',
        'VAL_STEPS_PER_EPOCH = "all"    # "all" (full val set) | int (e.g. 10 steps for a quick test)',
        f"CLIP_START_STRIDE = {default_stride}          # {stride_comment}",
        "GLOBAL_BATCH_SIZE = 128        # Clips per optimizer step (64/GPU x 2 T4s = 128)",
        "",
        "# Multi-Session Kaggle 'Save & Run All (Commit)' Controls (validated in Cell 3 BEFORE pytest & download)",
        'RESUME_MODE = "fresh"          # "fresh" (Session 1) | "require" (Session 2+; auto-discovers attached Kaggle input)',
        "RESUME_EVERY_N_MINUTES = 15    # Periodic full-state resume checkpoint interval in minutes",
        "MAX_SESSION_MINUTES = None     # Disabled by default (control per-session length via MAX_EPOCHS / MAX_SESSION_EPOCHS)",
        "MAX_SESSION_EPOCHS = None      # Optional per-session epoch cap (keeps MAX_EPOCHS LR curve intact)",
        "",
        "# Post-Session Diagnostics (~2-3 min inside Kaggle's 60-min safety margin)",
        "SESSION_XRAY_EPISODES = 16     # Tier A fast Latent X-Ray (0 = off)",
        "SESSION_EVAL_TASKS = 2         # Tier B mini planning eval (0 = off)",
        "",
        "RUN_PREFLIGHT_TESTS = True     # Run pytest suite before downloading data",
        "USE_WANDB = False",
    ]
    return "\n".join(lines)


def _kaggle_train_setup_source(spec: ArmSpec) -> str:
    runner_kwargs = [
        '    platform="kaggle",',
        '    mode="train",',
        '    env="fourroom",',
        f'    arm="{spec.arm}",',
        "    repo_dir=REPO_DIR,",
        "    seed=SEED,",
        "    dataset_mode=DATASET_MODE,",
    ]
    if spec.arm_kind == "official_1a":
        runner_kwargs.append("    train_from_scratch=True,")
    runner_kwargs.extend(
        [
            "    max_epochs=MAX_EPOCHS,",
            "    train_steps_per_epoch=TRAIN_STEPS_PER_EPOCH,",
            "    val_steps_per_epoch=VAL_STEPS_PER_EPOCH,",
            "    clip_start_stride=CLIP_START_STRIDE,",
            "    global_batch_size=GLOBAL_BATCH_SIZE,",
            "    resume_mode=RESUME_MODE,",
            "    resume_every_n_minutes=RESUME_EVERY_N_MINUTES,",
            "    max_session_minutes=MAX_SESSION_MINUTES,",
            "    max_session_epochs=MAX_SESSION_EPOCHS,",
            "    session_xray_episodes=SESSION_XRAY_EPISODES,",
            "    session_eval_tasks=SESSION_EVAL_TASKS,",
            "    run_preflight_tests=RUN_PREFLIGHT_TESTS,",
            "    use_wandb=USE_WANDB,",
        ]
    )
    kwargs_block = "\n".join(runner_kwargs)
    return f'''# === Cell 2: Clone Repo, Setup `uv` & Initialize Runner ===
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
{kwargs_block}
)
runner.setup_env()'''


def build_kaggle_train_notebook(spec: ArmSpec) -> nbf.NotebookNode:
    assert spec.arm_kind != "eval_only_arm5"
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    prefix = f"kaggle_fourroom_train_{spec.arm}"
    cells = [
        _md_cell(
            f"{prefix}_md",
            f"""# NadiJEPA (Kaggle `T4 x2` Train) — {spec.title}

{spec.description}

> **Kaggle Commit Workflow ("Save & Run All"):** Select **Accelerator: GPU T4 x2** and **Internet: On** (zero tokens or secrets required).
> - **Session 1:** Keep `RESUME_MODE = "fresh"` with no prior run attached under **Add Input**, then click **Save & Run All**. Control per-session duration with `MAX_EPOCHS` or `MAX_SESSION_EPOCHS` (`MAX_SESSION_MINUTES = None` by default); pausing cleanly commits `lightning_resume/last.ckpt` + `resume_fingerprint.json`.
> - **Session 2+:** Attach the previous version's output under **Add Input**, set `RESUME_MODE = "require"`, and click **Save & Run All** (input path is auto-discovered). **Cell 3** validates resume state & hardware lock *before* pytest and dataset download.
> - **Diagnostics Included:** Cell 7 runs fast Tier B (2-task eval) + Tier A (16-ep Latent X-Ray) + `OK`/`WARNING` health flags right before commit.
> - **When Complete:** Attach this notebook's output to `notebooks/kaggle/fourroom/eval/{spec.notebook_filename}` to run full 50-task 2-GPU Planning Eval, 40-ep Latent X-Ray, and `.zip` packaging.

### Notebook Flow
1. **Cell 1 *(Edit Here)*:** Seed, epochs/stride, `RESUME_MODE`, and diagnostic settings.
2. **Cell 2:** Clone/update repo & `uv` Python 3.11 environment setup (`runner.setup_env()`).
3. **Cell 3:** Fail-loud resume/hardware check & explicit Kaggle input restore (`validate_resume_state()` + `restore_kaggle_input()`).
4. **Cell 4:** Pre-flight `pytest` gate (`runner.run_preflight_tests()`).
5. **Cell 5:** Download official FourRoom Distractors dataset (4.06 GB, `runner.download_data()`).
6. **Cell 6:** Train on `T4 x2` DDP with live scalar polling, epoch summary table, and 15-min resume saves.
7. **Cell 7:** Post-session diagnostics — Tier B 2-task eval + Tier A 16-ep X-Ray + health report (`runner.run_session_diagnostics()`).
8. **Cell 8:** Print commit status (`PAUSED` vs `COMPLETED`) and session timing summary.""",
        ),
        _code_cell(f"{prefix}_c1", _kaggle_train_config_source(spec)),
        _code_cell(f"{prefix}_c2", _kaggle_train_setup_source(spec)),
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
            "# === Cell 5: Download Official FourRoom Distractors Dataset ===\nrunner.download_data()",
        ),
        _code_cell(f"{prefix}_c6_train", "# === Cell 6: Train on T4 x2 DDP ===\nrunner.train()"),
        _code_cell(
            f"{prefix}_c7_diag",
            "# === Cell 7: Post-Session Diagnostics (Tier B Mini Eval + Tier A Latent X-Ray) ===\nSESSION_DIAG = runner.run_session_diagnostics()",
        ),
        _code_cell(
            f"{prefix}_c8_summary",
            """# === Cell 8: Training Commit & Resume Summary ===
runner.summarize_train_session(
    session_start_time=NOTEBOOK_START_TIME,
    session_start_str=NOTEBOOK_START_STR,
)""",
        ),
    ]
    nb.cells = cells
    return nb


def _kaggle_eval_config_source(spec: ArmSpec) -> str:
    lines = [
        f"# === Cell 1: Session Start & Evaluation Configuration — {spec.title} ===",
        "import datetime",
        "import time",
        "from pathlib import Path",
        "",
        "NOTEBOOK_START_TIME = time.time()",
        "NOTEBOOK_START_STR = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')",
        "print(f'=== Kaggle Eval Session Started: {NOTEBOOK_START_STR} ===')",
        "",
        'REPO_URL = "https://github.com/hanriman/nadiJEPA.git"',
        'REPO_BRANCH = "main"',
        "",
        "SEED = 42                      # 42 | 43 | 44 (official FourRoom checkpoints exist for 42, 43, 44)",
        'DATASET_MODE = "fourroom_full" # "fourroom_full" (1M) | "fourroom_mini" (250k fast A/B — must match training notebook)',
        "",
        "# Evaluation & Probing (trained checkpoint is auto-discovered from Kaggle 'Add Input' in Cell 3)",
        "EVAL_NUM_TASKS = 50            # 50 (full FourRoom benchmark) | 20 | 2 (quick test)",
    ]
    if spec.is_nadi:
        lines.append(
            "THRESHOLD_MULTIPLIER = 1.0     # Inference slider r in [0.75, 1.20] (1.0 uses checkpoint tau directly)"
        )
    lines.extend(
        [
            "PROBE_MAX_EPISODES = 40        # Validation episodes for Offline Latent X-Ray: 40 (full) | 8 (quick test)",
            "RUN_PREFLIGHT_TESTS = True     # Run pytest suite before downloading data",
        ]
    )
    return "\n".join(lines)


def _kaggle_eval_setup_source(spec: ArmSpec) -> str:
    runner_kwargs = [
        '    platform="kaggle",',
        '    mode="eval",',
        '    env="fourroom",',
        f'    arm="{spec.arm}",',
        "    repo_dir=REPO_DIR,",
        "    seed=SEED,",
        "    dataset_mode=DATASET_MODE,",
        "    eval_num_tasks=EVAL_NUM_TASKS,",
    ]
    if spec.is_nadi:
        runner_kwargs.append("    threshold_multiplier=THRESHOLD_MULTIPLIER,")
    runner_kwargs.extend(
        [
            "    probe_max_episodes=PROBE_MAX_EPISODES,",
            "    run_preflight_tests=RUN_PREFLIGHT_TESTS,",
        ]
    )
    kwargs_block = "\n".join(runner_kwargs)
    return f'''# === Cell 2: Clone Repo, Setup `uv` & Initialize Runner ===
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
{kwargs_block}
)
runner.setup_env()'''


def build_kaggle_eval_notebook(spec: ArmSpec) -> nbf.NotebookNode:
    nb = nbf.v4.new_notebook()
    nb.metadata = {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
    }
    if spec.arm_kind == "official_1a":
        eval_note = (
            "Leave **Add Input** empty to automatically download and evaluate the official pretrained "
            "FourRoom checkpoint from `jepa-world-models/h-jepa` (0 training compute), or attach your "
            "from-scratch training notebook output under **Add Input** (auto-discovered in **Cell 3**)."
        )
    elif spec.arm_kind == "eval_only_arm5":
        eval_note = (
            "Attach your finished `train/01_nadijepa_l2.ipynb` output under **Add Input** "
            "(auto-discovered in **Cell 3**) to evaluate it with every-step replanning (`nadi_plan.every_step_replan=true`)."
        )
    else:
        eval_note = (
            f"Attach your finished `train/{spec.notebook_filename}` output under **Add Input** "
            "(auto-discovered & verified in **Cell 3** before pytest & val HDF5 download). Skips the 4.06 GB training HDF5."
        )

    prefix = f"kaggle_fourroom_eval_{spec.arm}"
    cells = [
        _md_cell(
            f"{prefix}_md",
            f"""# NadiJEPA (Kaggle `T4 x2` Eval) — {spec.title}

{spec.description}

> **Kaggle Eval Notebook:** Select **Accelerator: GPU T4 x2** (for 2x faster sharded eval) and **Internet: On**.
> {eval_note}

### Notebook Flow
1. **Cell 1 *(Edit Here)*:** Seed and eval/X-Ray settings.
2. **Cell 2:** Clone/update repo & `uv` Python 3.11 environment setup (`runner.setup_env()`).
3. **Cell 3:** Verify trained checkpoint & restore Kaggle input (`validate_resume_state()` + `restore_kaggle_input()`).
4. **Cell 4:** Pre-flight `pytest` gate (`runner.run_preflight_tests()`).
5. **Cell 5:** Download FourRoom val HDF5 + 50-task eval suite (skips training HDF5, `runner.download_data()`).
6. **Cell 6:** Sharded 2-GPU FourRoom Planning Eval (`runner.run_eval()`).
7. **Cell 7:** Offline Latent X-Ray (`runner.run_xray()`).
8. **Cell 8:** Package lean artifact `.zip` and print timing summary.""",
        ),
        _code_cell(f"{prefix}_c1", _kaggle_eval_config_source(spec)),
        _code_cell(f"{prefix}_c2", _kaggle_eval_setup_source(spec)),
        _code_cell(
            f"{prefix}_c3_validate",
            "# === Cell 3: Verify Checkpoint & Restore Kaggle Input ===\nrunner.validate_resume_state()\nrunner.restore_kaggle_input()",
        ),
        _code_cell(
            f"{prefix}_c4_pytest",
            "# === Cell 4: Pre-Flight pytest Gate ===\nrunner.run_preflight_tests()",
        ),
        _code_cell(
            f"{prefix}_c5_download",
            "# === Cell 5: Download FourRoom Val HDF5 & Eval Suite ===\nrunner.download_data()",
        ),
        _code_cell(
            f"{prefix}_c6_eval",
            "# === Cell 6: Sharded 2-GPU FourRoom Planning Eval ===\nCKPT_PATH, EVAL_OUT_DIR = runner.run_eval()",
        ),
        _code_cell(
            f"{prefix}_c7_xray",
            "# === Cell 7: Offline Latent X-Ray ===\nXRAY_OUT = runner.run_xray(ckpt_path=CKPT_PATH, eval_out_dir=EVAL_OUT_DIR)",
        ),
        _code_cell(
            f"{prefix}_c8_zip",
            """# === Cell 8: Package Lean Artifact `.zip` & Timing Summary ===
ZIP_PATH = runner.package_and_summarize(
    session_start_time=NOTEBOOK_START_TIME,
    session_start_str=NOTEBOOK_START_STR,
)""",
        ),
    ]
    nb.cells = cells
    return nb


KAGGLE_TEST_SPECS: tuple[dict[str, object], ...] = (
    {
        "filename": "fourroom_mini_e2e.ipynb",
        "title": "FourRoom Mini End-to-End Test (Train -> Eval -> X-Ray -> Zip)",
        "description": (
            "Single-notebook Kaggle `T4 x2` end-to-end validation on **FourRoom Mini** (`250k` transitions by default), "
            "running training, 50-task planning evaluation, 40-episode Latent X-Ray, and lean `.zip` packaging in one commit."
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
        "title": "Push-T 10k End-to-End Test (Train -> Eval -> X-Ray -> Zip)",
        "description": (
            "Single-notebook Kaggle `T4 x2` end-to-end validation on **`Hanifanrn/pusht-10k`** "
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
        f"MAX_EPOCHS = {cfg['max_epochs']}                 # {cfg['epochs_comment']}",
        'TRAIN_STEPS_PER_EPOCH = "all"  # "all" (full dataset) | int (e.g. 50 for a ~1-min smoke test)',
        'VAL_STEPS_PER_EPOCH = "all"    # "all" (full val set) | int (e.g. 10 for a quick test)',
        f"CLIP_START_STRIDE = {cfg['clip_start_stride']}          # {cfg['stride_comment']}",
        "GLOBAL_BATCH_SIZE = 128        # Clips per optimizer step (64/GPU x 2 T4s = 128)",
        "",
        "# Multi-Session Safeguards & Eval / X-Ray Controls",
        "SKIP_TRAINING = False          # True = skip training & evaluate restored checkpoint",
        'RESUME_MODE = "fresh"          # "fresh" | "require" (auto-discovers attached Kaggle input)',
        "RESUME_EVERY_N_MINUTES = 15    # Periodic full-state resume checkpoint interval in minutes",
        "MAX_SESSION_MINUTES = None     # Disabled by default (control per-session length via MAX_EPOCHS / MAX_SESSION_EPOCHS)",
        "MAX_SESSION_EPOCHS = None      # Optional per-session epoch cap (keeps MAX_EPOCHS LR curve intact)",
        "SESSION_XRAY_EPISODES = 16     # Interim Tier A X-Ray if paused before completion (0 = off)",
        "SESSION_EVAL_TASKS = 2         # Interim Tier B eval if paused before completion (0 = off)",
        "EVAL_NUM_TASKS = 50            # 50 (full benchmark) | 20 | 2 (quick test)",
        "THRESHOLD_MULTIPLIER = 1.0     # Inference slider r in [0.75, 1.20] (only used for NadiJEPA arms)",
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
            f"""# NadiJEPA (Kaggle `T4 x2` E2E Test) — {cfg['title']}

{cfg['description']}

> **All-in-One Kaggle Workflow ("Save & Run All"):** Select **Accelerator: GPU T4 x2** and **Internet: On** (zero tokens or secrets required).
> - **One Downloadable Output:** Cell 10 writes a single lean `*_artifacts.zip` directly into `/kaggle/working/` containing checkpoints, TensorBoard/CSV logs, `eval/` results, and `xray/` reports (excluding heavy `*_epoch_*_object.ckpt` and `lightning_resume/*` files).
> - **Epoch-Controlled Sessions:** `MAX_SESSION_MINUTES = None` by default — control run duration cleanly via `MAX_EPOCHS` (or `MAX_SESSION_EPOCHS` to pause across commits). If training pauses early, attach the commit output under **Add Input** and re-run with `RESUME_MODE = "require"`.

### Notebook Flow
1. **Cell 1 *(Edit Here)*:** Environment, arm, small dataset (`DATASET_MODE` / `TOTAL_TRANSITIONS`), epochs/stride, and eval/X-Ray counts.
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
    for arm in ARM_ORDER:
        colab_spec = ARM_SPECS["pusht"][arm]
        colab_nb = build_colab_notebook(colab_spec)
        nbf.validate(colab_nb)
        targets.append((REPO_ROOT / "notebooks" / "colab" / "pusht" / colab_spec.notebook_filename, colab_nb))

        kaggle_spec = ARM_SPECS["fourroom"][arm]
        if kaggle_spec.arm_kind == "trainable":
            kaggle_train_nb = build_kaggle_train_notebook(kaggle_spec)
            nbf.validate(kaggle_train_nb)
            targets.append(
                (REPO_ROOT / "notebooks" / "kaggle" / "fourroom" / "train" / kaggle_spec.notebook_filename, kaggle_train_nb)
            )
        kaggle_eval_nb = build_kaggle_eval_notebook(kaggle_spec)
        nbf.validate(kaggle_eval_nb)
        targets.append(
            (REPO_ROOT / "notebooks" / "kaggle" / "fourroom" / "eval" / kaggle_spec.notebook_filename, kaggle_eval_nb)
        )

    for test_cfg in KAGGLE_TEST_SPECS:
        kaggle_test_nb = build_kaggle_test_notebook(test_cfg)
        nbf.validate(kaggle_test_nb)
        targets.append((REPO_ROOT / "notebooks" / "kaggle" / "test" / str(test_cfg["filename"]), kaggle_test_nb))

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
        print(
            f"Generated {len(written)} notebooks "
            "(12 Colab Push-T + 8 Kaggle FourRoom train + 12 Kaggle FourRoom eval + 2 Kaggle E2E test)."
        )
    return [p for p, _ in targets]


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or verify all 34 NadiJEPA notebooks.")
    parser.add_argument("--check", action="store_true", help="Exit non-zero if any notebook differs from generator output.")
    args = parser.parse_args()
    generate_all_notebooks(check=args.check)


if __name__ == "__main__":
    main()
