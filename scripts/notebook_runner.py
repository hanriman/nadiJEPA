"""Shared stdlib-only notebook runner for NadiJEPA Colab (Push-T) and Kaggle (FourRoom) notebooks.

Every per-arm notebook stays ultra-thin (~5-7 cells) and delegates environment setup, pre-flight
pytest gating, dataset downloading, training with live VRAM/RAM polling and DDP/NCCL guards,
sharded planning evaluation, Offline Latent X-Ray probing, lean artifact zipping, and timing
summaries to `ExperimentRunner`.

This module intentionally uses ONLY the Python standard library so Colab/Kaggle system kernels
can import it immediately after `git clone`, while all ML commands run inside `.venv/bin/python`.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import glob
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time
import zipfile


@dataclass(frozen=True)
class ArmSpec:
    arm: str
    env: str
    run_order: int
    notebook_filename: str
    title: str
    description: str
    train_cfg: str
    eval_cfg: str
    train_overrides: tuple[str, ...] = ()
    eval_overrides: tuple[str, ...] = ()
    arm_kind: str = "trainable"  # "trainable" | "official_1a" | "eval_only_arm5"
    is_nadi: bool = True
    is_varclip_or_nadi: bool = True
    default_epochs: int = 9


def _build_arm_specs() -> dict[str, dict[str, ArmSpec]]:
    specs: dict[str, dict[str, ArmSpec]] = {}
    for env, env_label, default_epochs in (
        ("pusht", "Push-T", 9),
        ("fourroom", "FourRoom Distractors", 7),
    ):
        lewm_epochs = 10 if env == "fourroom" else default_epochs
        specs[env] = {
            "6_nadijepa_l2": ArmSpec(
                arm="6_nadijepa_l2",
                env=env,
                run_order=1,
                notebook_filename="01_nadijepa_l2.ipynb",
                title=f"Run 01/12 — {env_label} — Arm 6: Full NadiJEPA (L=2)",
                description=(
                    f"Full 2-level NadiJEPA on {env_label}: calibrated split-temp Mamba-2 Dynamic Chunking, "
                    "Causal Segment-Masked action pooler, residual dechunker AdaLN feedback, and DDP ratio-loss sync."
                ),
                train_cfg=f"{env}_nadijepa_l2",
                eval_cfg=f"{env}_nadijepa_l2",
                arm_kind="trainable",
                is_nadi=True,
                is_varclip_or_nadi=True,
                default_epochs=default_epochs,
            ),
            "5_every_step_replan_l2": ArmSpec(
                arm="5_every_step_replan_l2",
                env=env,
                run_order=2,
                notebook_filename="02_every_step_replan_l2.ipynb",
                title=f"Run 02/12 — {env_label} — Arm 5: Every-Step Replanning (Eval-Only on Run 01 Ckpt)",
                description=(
                    f"Zero-training eval ablation on {env_label}: loads the trained `6_nadijepa_l2` (Run 01) checkpoint "
                    "and evaluates with `nadi_plan.every_step_replan=true` to quantify cascading wakeup FLOP savings."
                ),
                train_cfg=f"{env}_nadijepa_l2",
                eval_cfg=f"{env}_nadijepa_l2",
                eval_overrides=("nadi_plan.every_step_replan=true",),
                arm_kind="eval_only_arm5",
                is_nadi=True,
                is_varclip_or_nadi=True,
                default_epochs=default_epochs,
            ),
            "1b_varclip_l2": ArmSpec(
                arm="1b_varclip_l2",
                env=env,
                run_order=3,
                notebook_filename="03_varclip_l2.ipynb",
                title=f"Run 03/12 — {env_label} — Arm 1b: Fixed-Stride Variable-Clip Control (L=2)",
                description=(
                    f"Mandatory unconfounded control on {env_label}: fixed stride s2=2 + variable-length T1=32 loader "
                    "(0% episode rejection) + RoPE + 1% warmup, isolating dynamic chunking gains."
                ),
                train_cfg=f"{env}_hjepa_varclip_l2",
                eval_cfg=f"{env}_varclip_l2",
                arm_kind="trainable",
                is_nadi=False,
                is_varclip_or_nadi=True,
                default_epochs=default_epochs,
            ),
            "1a_baseline_l2": ArmSpec(
                arm="1a_baseline_l2",
                env=env,
                run_order=4,
                notebook_filename="04_baseline_l2.ipynb",
                title=f"Run 04/12 — {env_label} — Arm 1a: Official H-JEPA Baseline (L=2)",
                description=(
                    f"Evaluate (or optionally train from scratch) the unmodified fixed-stride L=2 H-JEPA baseline on {env_label}. "
                    "Defaults to downloading the official pretrained checkpoint from `jepa-world-models/h-jepa`."
                ),
                train_cfg=f"{env}_hjepa_l2",
                eval_cfg=f"{env}_l2",
                arm_kind="official_1a",
                is_nadi=False,
                is_varclip_or_nadi=False,
                default_epochs=default_epochs,
            ),
            "6_nadijepa_l3": ArmSpec(
                arm="6_nadijepa_l3",
                env=env,
                run_order=5,
                notebook_filename="05_nadijepa_l3.ipynb",
                title=f"Run 05/12 — {env_label} — Arm 6: Full NadiJEPA (L=3)",
                description=(
                    f"Full 3-level recursive NadiJEPA on {env_label}: 2-stage Mamba-2 Dynamic Chunking "
                    "and top-down AdaLN cascade across levels 3 -> 2 -> 1."
                ),
                train_cfg=f"{env}_nadijepa_l3",
                eval_cfg=f"{env}_nadijepa_l3",
                arm_kind="trainable",
                is_nadi=True,
                is_varclip_or_nadi=True,
                default_epochs=default_epochs,
            ),
            "1b_varclip_l3": ArmSpec(
                arm="1b_varclip_l3",
                env=env,
                run_order=6,
                notebook_filename="06_varclip_l3.ipynb",
                title=f"Run 06/12 — {env_label} — Arm 1b: Fixed-Stride Variable-Clip Control (L=3)",
                description=(
                    f"Mandatory 3-level control on {env_label}: fixed stride s2=s3=2 + variable-length T1=32 loader "
                    "(0% episode rejection) + RoPE + 1% warmup."
                ),
                train_cfg=f"{env}_hjepa_varclip_l3",
                eval_cfg=f"{env}_varclip_l3",
                arm_kind="trainable",
                is_nadi=False,
                is_varclip_or_nadi=True,
                default_epochs=default_epochs,
            ),
            "1a_baseline_l3": ArmSpec(
                arm="1a_baseline_l3",
                env=env,
                run_order=7,
                notebook_filename="07_baseline_l3.ipynb",
                title=f"Run 07/12 — {env_label} — Arm 1a: Official H-JEPA Baseline (L=3)",
                description=(
                    f"Evaluate (or optionally train from scratch) the unmodified fixed-stride L=3 H-JEPA baseline on {env_label}. "
                    "Defaults to downloading the official pretrained checkpoint from `jepa-world-models/h-jepa`."
                ),
                train_cfg=f"{env}_hjepa_l3",
                eval_cfg=f"{env}_l3",
                arm_kind="official_1a",
                is_nadi=False,
                is_varclip_or_nadi=False,
                default_epochs=default_epochs,
            ),
            "4b_uncalibrated_l2": ArmSpec(
                arm="4b_uncalibrated_l2",
                env=env,
                run_order=8,
                notebook_filename="08_ablation_uncalibrated_l2.ipynb",
                title=f"Run 08/12 — {env_label} — Arm 4b Ablation: Uncalibrated Fixed tau=0.5 (L=2)",
                description=(
                    f"Ablation on {env_label}: disables sequential threshold calibration and split-temperature sigmoids "
                    "(`nadijepa.calibrate_thresholds=false`, `nadijepa.use_split_temp_sigmoid=false`)."
                ),
                train_cfg=f"{env}_nadijepa_l2",
                eval_cfg=f"{env}_nadijepa_l2",
                train_overrides=(
                    "nadijepa.calibrate_thresholds=false",
                    "nadijepa.use_split_temp_sigmoid=false",
                ),
                arm_kind="trainable",
                is_nadi=True,
                is_varclip_or_nadi=True,
                default_epochs=default_epochs,
            ),
            "2_no_adaln_l2": ArmSpec(
                arm="2_no_adaln_l2",
                env=env,
                run_order=9,
                notebook_filename="09_ablation_no_adaln_l2.ipynb",
                title=f"Run 09/12 — {env_label} — Arm 2 Ablation: No Top-Down AdaLN (L=2)",
                description=(
                    f"Ablation on {env_label}: keeps Mamba-2 dynamic chunking and L_dechunk bottleneck, "
                    "but disables slow-to-fast AdaLN conditioning (`nadijepa.use_topdown_adaln=false`)."
                ),
                train_cfg=f"{env}_nadijepa_l2",
                eval_cfg=f"{env}_nadijepa_l2",
                train_overrides=("nadijepa.use_topdown_adaln=false",),
                arm_kind="trainable",
                is_nadi=True,
                is_varclip_or_nadi=True,
                default_epochs=default_epochs,
            ),
            "3_no_dechunk_loss_l2": ArmSpec(
                arm="3_no_dechunk_loss_l2",
                env=env,
                run_order=10,
                notebook_filename="10_ablation_no_dechunk_loss_l2.ipynb",
                title=f"Run 10/12 — {env_label} — Arm 3 Ablation: No L_dechunk Loss (L=2)",
                description=(
                    f"Ablation on {env_label}: sets `nadijepa.dechunk_weight=0.0` to test whether "
                    "the bottleneck dechunker loss prevents lazy router collapse."
                ),
                train_cfg=f"{env}_nadijepa_l2",
                eval_cfg=f"{env}_nadijepa_l2",
                train_overrides=("nadijepa.dechunk_weight=0.0",),
                arm_kind="trainable",
                is_nadi=True,
                is_varclip_or_nadi=True,
                default_epochs=default_epochs,
            ),
            "4_pointwise_only_l2": ArmSpec(
                arm="4_pointwise_only_l2",
                env=env,
                run_order=11,
                notebook_filename="11_ablation_pointwise_only_l2.ipynb",
                title=f"Run 11/12 — {env_label} — Arm 4 Ablation: Pointwise-Only Upper Input (L=2)",
                description=(
                    f"Ablation on {env_label}: disables the dual-stream `zero_proj_in(H_chk)` context residual "
                    "(`nadijepa.use_chunk_context_residual=false`)."
                ),
                train_cfg=f"{env}_nadijepa_l2",
                eval_cfg=f"{env}_nadijepa_l2",
                train_overrides=("nadijepa.use_chunk_context_residual=false",),
                arm_kind="trainable",
                is_nadi=True,
                is_varclip_or_nadi=True,
                default_epochs=default_epochs,
            ),
            "1a_lewm": ArmSpec(
                arm="1a_lewm",
                env=env,
                run_order=12,
                notebook_filename="12_baseline_lewm_l1.ipynb",
                title=f"Run 12/12 — {env_label} — Arm 1a: Official Flat LeWM Baseline (L=1)",
                description=(
                    f"Evaluate (or optionally train from scratch) the flat L=1 LeWM baseline on {env_label}. "
                    "Defaults to downloading the official pretrained checkpoint from `jepa-world-models/h-jepa`."
                ),
                train_cfg=f"{env}_lewm",
                eval_cfg=f"{env}_flat",
                arm_kind="official_1a",
                is_nadi=False,
                is_varclip_or_nadi=False,
                default_epochs=lewm_epochs,
            ),
        }
    return specs


ARM_SPECS: dict[str, dict[str, ArmSpec]] = _build_arm_specs()
ARM_ORDER: tuple[str, ...] = (
    "6_nadijepa_l2",
    "5_every_step_replan_l2",
    "1b_varclip_l2",
    "1a_baseline_l2",
    "6_nadijepa_l3",
    "1b_varclip_l3",
    "1a_baseline_l3",
    "4b_uncalibrated_l2",
    "2_no_adaln_l2",
    "3_no_dechunk_loss_l2",
    "4_pointwise_only_l2",
    "1a_lewm",
)


def fmt_duration(seconds: float) -> str:
    seconds = max(0.0, float(seconds))
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    frac = seconds - int(seconds)
    if h > 0:
        return f"{h:d}h {m:02d}m {s + frac:04.1f}s"
    if m > 0:
        return f"{m:d}m {s + frac:04.1f}s"
    return f"{seconds:.2f}s"


def parse_step_limit(value: str | int | None, name: str = "TRAIN_STEPS_PER_EPOCH") -> int | None:
    """Parse `'all'` / `None` -> None (full epoch) or a positive integer step cap."""
    if value is None:
        return None
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in ("all", "full", "none", ""):
            return None
        if cleaned.isdigit() and int(cleaned) > 0:
            return int(cleaned)
        raise ValueError(f"{name} must be 'all' or a positive int, got {value!r}")
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be 'all' or a positive int, got {value!r}")
    return int(value)


def _filter_tcpstore_noise(lines: list[str]) -> list[str]:
    return [
        line
        for line in lines
        if "TCPStore.cpp" not in line
        and "should dump" not in line
        and "heartbeatMonitor" not in line
        and "sendBytes" not in line
        and "Exception raised from sendBytes" not in line
        and not line.lstrip().startswith("frame #")
    ]


def _gpu_mem_status() -> str:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=5,
        )
        vals = []
        for row in out.strip().splitlines():
            parts = [p.strip() for p in row.split(",")]
            if len(parts) == 2:
                vals.append(f"{parts[0]}/{parts[1]}")
        return f" vram=[{', '.join(vals)}]MiB" if vals else ""
    except Exception:
        return ""


def _host_ram_gib() -> float:
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return (pages * page_size) / (1024**3)
    except Exception:
        pass
    return 12.0


def _host_mem_status() -> str:
    parts = []
    try:
        meminfo = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            if ":" in line:
                k, v = line.split(":", 1)
                meminfo[k.strip()] = int(v.strip().split()[0])
        tot_kib = meminfo.get("MemTotal", 0)
        avail_kib = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
        if tot_kib > 0:
            used_gib = (tot_kib - avail_kib) / (1024**2)
            tot_gib = tot_kib / (1024**2)
            parts.append(f"ram={used_gib:.1f}/{tot_gib:.1f}GiB")
    except Exception:
        pass
    try:
        if Path("/dev/shm").exists():
            du = shutil.disk_usage("/dev/shm")
            parts.append(f"shm={du.used / (1024**3):.1f}/{du.total / (1024**3):.1f}GiB")
    except Exception:
        pass
    return (" " + " ".join(parts)) if parts else ""


def _run(cmd: list[str], cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    print("+", " ".join(cmd))
    subprocess.run(cmd, cwd=cwd, env=env, check=True)


class ExperimentRunner:
    """Unified runner for all 12 Push-T (Colab) and 12 FourRoom (Kaggle) arm notebooks."""

    def __init__(
        self,
        *,
        platform: str,
        env: str,
        arm: str,
        repo_dir: Path,
        seed: int = 42,
        dataset_mode: str | None = None,
        train_from_scratch: bool = False,
        max_epochs: int | None = None,
        train_steps_per_epoch: str | int | None = "all",
        val_steps_per_epoch: str | int | None = "all",
        clip_start_stride: int | None = None,
        global_batch_size: int = 128,
        skip_training: bool = False,
        eval_num_tasks: int = 50,
        threshold_multiplier: float = 1.0,
        probe_max_episodes: int = 40,
        run_preflight_tests: bool = True,
        precision: str = "auto",
        grad_checkpointing: str = "auto",
        mamba_backend: str = "auto",
        num_workers: str | int = "auto",
        prefetch_factor: str | int | None = "auto",
        pin_memory: str | bool = "auto",
        drive_output_subdir: str = "Document/research/nadiJEPA",
        resume_from_kaggle_input: str | None = None,
        use_wandb: bool = False,
        work_root: Path | None = None,
        project_out_dir: Path | None = None,
    ) -> None:
        if platform not in ("colab", "kaggle"):
            raise ValueError(f"Unsupported platform={platform!r}; expected 'colab' or 'kaggle'.")
        if env not in ARM_SPECS:
            raise ValueError(f"Unsupported env={env!r}; expected one of {list(ARM_SPECS)}.")
        if arm not in ARM_SPECS[env]:
            raise ValueError(f"Unknown arm={arm!r} for env={env!r}.")

        self.platform = platform
        self.env = env
        self.arm = arm
        self.spec = ARM_SPECS[env][arm]
        self.repo_dir = Path(repo_dir)
        self.venv_py = self.repo_dir / ".venv" / "bin" / "python"
        self.seed = int(seed)

        if env == "pusht":
            self.dataset_mode = dataset_mode or "pusht_full"
            if self.dataset_mode not in ("pusht_full", "pusht5k"):
                raise ValueError(f"Invalid DATASET_MODE={self.dataset_mode!r}; expected 'pusht_full' or 'pusht5k'.")
            self.val_h5_name = "pusht_expert_val.h5"
        else:
            self.dataset_mode = dataset_mode or "fourroom_full"
            if self.dataset_mode != "fourroom_full":
                raise ValueError(f"Invalid DATASET_MODE={self.dataset_mode!r}; expected 'fourroom_full'.")
            self.val_h5_name = "fourroom_tp35_d1_val.h5"

        self.train_from_scratch = bool(train_from_scratch)
        self.is_official_1a = self.spec.arm_kind == "official_1a" and not self.train_from_scratch
        if self.is_official_1a and self.seed not in (42, 43, 44):
            raise ValueError(
                f"Official H-JEPA checkpoints exist for seeds (42, 43, 44), got SEED={self.seed}."
            )

        self.max_epochs = int(self.spec.default_epochs if max_epochs is None else max_epochs)
        self.train_step_limit = parse_step_limit(train_steps_per_epoch, "TRAIN_STEPS_PER_EPOCH")
        self.val_step_limit = parse_step_limit(val_steps_per_epoch, "VAL_STEPS_PER_EPOCH")
        self.clip_start_stride = int(
            (5 if self.spec.is_varclip_or_nadi else 1)
            if clip_start_stride is None
            else clip_start_stride
        )
        self.global_batch_size = int(global_batch_size)
        self.eval_num_tasks = int(eval_num_tasks)
        self.threshold_multiplier = float(threshold_multiplier)
        self.probe_max_episodes = int(probe_max_episodes)
        self.run_preflight_tests_flag = bool(run_preflight_tests)
        self.precision = str(precision)
        self.grad_checkpointing = str(grad_checkpointing)
        self.mamba_backend = str(mamba_backend)
        self.num_workers = num_workers
        self.prefetch_factor = prefetch_factor
        self.pin_memory = pin_memory
        self.drive_output_subdir = str(drive_output_subdir)
        self.resume_from_kaggle_input = resume_from_kaggle_input
        self.use_wandb = bool(use_wandb)
        self.cell_timings: list[tuple[str, float]] = []

        # Resolve platform storage layout
        if platform == "colab":
            drive_root = Path("/content/drive/MyDrive")
            is_colab = drive_root.exists()
            self.work_root = (
                Path(work_root)
                if work_root is not None
                else (Path("/content") if Path("/content").exists() else Path.cwd() / "_colab_local")
            )
            self.project_out_dir = (
                Path(project_out_dir)
                if project_out_dir is not None
                else (
                    drive_root / self.drive_output_subdir
                    if is_colab
                    else Path.cwd() / "_colab_local" / self.drive_output_subdir
                )
            )
            # Separate SSD dir per DATASET_MODE so switching pusht5k <-> pusht_full never collides
            self.data_dir = self.work_root / f"hjepa_data_{self.dataset_mode}"
            self.log_dir = self.work_root / "logs"
            self.ckpt_store = self.project_out_dir / "ckpts"
            self.archive_dir = self.project_out_dir / "artifacts"
        else:
            is_kaggle = Path("/kaggle/working").exists()
            self.work_root = (
                Path(work_root)
                if work_root is not None
                else (Path("/kaggle/working") if is_kaggle else Path.cwd() / "_kaggle_local")
            )
            self.project_out_dir = (
                Path(project_out_dir) if project_out_dir is not None else self.work_root
            )
            self.data_dir = Path("/tmp/hjepa_data") if (is_kaggle and work_root is None) else self.work_root / "hjepa_data"
            self.log_dir = self.work_root
            self.ckpt_store = self.project_out_dir / "ckpts"
            self.archive_dir = self.project_out_dir

        for d in (self.work_root, self.log_dir, self.project_out_dir, self.ckpt_store, self.archive_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Resolve model name, checkpoint directory, and eval-only skip_training state
        if self.is_official_1a:
            self.model_name = self.spec.train_cfg
            self.skip_training = True
        else:
            ckpt_arm = "6_nadijepa_l2" if self.spec.arm_kind == "eval_only_arm5" else self.arm
            if self.env == "pusht":
                prefix = "pusht5k" if self.dataset_mode == "pusht5k" else "pushtfull"
            else:
                prefix = "fourroom"
            base_name = f"{prefix}_{ckpt_arm}"
            # Auto-isolate partial step-capped tests (e.g. TRAIN_STEPS_PER_EPOCH=100) so they never
            # overwrite or leave a partial lightning_resume/last.ckpt in your full-run directory.
            if self.spec.arm_kind != "eval_only_arm5" and self.train_step_limit is not None:
                base_name = f"{base_name}_s{self.train_step_limit}"
            self.model_name = base_name
            self.skip_training = bool(skip_training or self.spec.arm_kind == "eval_only_arm5")

        self.run_dir = self.ckpt_store / self.env / self.model_name / f"seed{self.seed}"

        self.eval_overrides = list(self.spec.eval_overrides)
        if self.threshold_multiplier != 1.0 and self.spec.is_nadi:
            self.eval_overrides.extend(
                [
                    f"nadi_plan.threshold_multiplier={self.threshold_multiplier}",
                    f"nadi_plan.eval_calibration_dataset={self.data_dir / self.val_h5_name}",
                ]
            )

        print(f"=== {self.spec.title} ===")
        print(
            f"platform={self.platform} | env={self.env} | arm={self.arm} | "
            f"dataset_mode={self.dataset_mode} | seed={self.seed}"
        )
        print(
            f"train_cfg={self.spec.train_cfg} | eval_cfg={self.spec.eval_cfg} | "
            f"skip_training={self.skip_training} | official_1a={self.is_official_1a}"
        )
        print(f"DATA_DIR={self.data_dir}")
        print(f"RUN_DIR ={self.run_dir}")

    @contextmanager
    def cell_timer(self, name: str):
        start_dt = datetime.now(timezone.utc)
        t0 = time.perf_counter()
        print(f"[TIMER START] {name} | {start_dt:%Y-%m-%d %H:%M:%S UTC}")
        try:
            yield
        finally:
            elapsed = time.perf_counter() - t0
            end_dt = datetime.now(timezone.utc)
            self.cell_timings.append((name, elapsed))
            print(f"[TIMER END]   {name} | {end_dt:%Y-%m-%d %H:%M:%S UTC} | elapsed={fmt_duration(elapsed)}")

    def gpu_count(self) -> int:
        return int(
            subprocess.check_output(
                [str(self.venv_py), "-c", "import torch; print(torch.cuda.device_count())"],
                text=True,
            ).strip()
        )

    def setup_env(self) -> None:
        """Install `uv` if missing, idempotently sync `.venv`, and print GPU info."""
        with self.cell_timer("Setup uv & Python 3.11 Environment"):
            if shutil.which("uv") is None:
                _run(["bash", "-lc", "curl -LsSf https://astral.sh/uv/install.sh | sh"])
                os.environ["PATH"] = f"{Path.home() / '.local/bin'}:{os.environ['PATH']}"
            assert shutil.which("uv") is not None, "Failed to install uv!"
            _run(["uv", "--version"])

            if not os.path.exists(self.venv_py):
                _run(
                    ["uv", "sync", "--python", "3.11", "--extra", "train", "--extra", "pusht", "--group", "dev"],
                    cwd=self.repo_dir,
                )
            else:
                print(f"Reusing existing uv venv at {self.venv_py}")

            _run(
                [
                    str(self.venv_py),
                    "-c",
                    (
                        "import torch; "
                        "print('torch:', torch.__version__, 'cuda:', torch.cuda.is_available(), "
                        "'devices:', torch.cuda.device_count()); "
                        "[print(f'  GPU {i}:', torch.cuda.get_device_name(i), torch.cuda.get_device_capability(i)) "
                        "for i in range(torch.cuda.device_count())]"
                    ),
                ],
                cwd=self.repo_dir,
            )

    def run_preflight_tests(self) -> None:
        """Run pytest verification gate before dataset downloads."""
        with self.cell_timer("Pre-Flight pytest Gate"):
            if not self.run_preflight_tests_flag:
                print("RUN_PREFLIGHT_TESTS=False -> skipping pre-flight pytest gate.")
                return
            _run(["uv", "run", "pytest", "tests/", "-v"], cwd=self.repo_dir)

    def download_data(self) -> None:
        """Symlink `DATA_DIR/ckpts -> CKPT_STORE` and download public dataset / eval assets."""
        with self.cell_timer("Dataset Download & Verification"):
            self.data_dir.mkdir(parents=True, exist_ok=True)
            self.ckpt_store.mkdir(parents=True, exist_ok=True)

            ckpts_link = self.data_dir / "ckpts"
            if ckpts_link.is_symlink():
                ckpts_link.unlink()
            if not ckpts_link.exists():
                ckpts_link.symlink_to(self.ckpt_store)
            os.environ["HJEPA_HOME"] = str(self.data_dir)
            print(f"HJEPA_HOME={self.data_dir} (ckpts -> {self.ckpt_store})")

            dl_cmd = [
                str(self.venv_py),
                str(self.repo_dir / "scripts/data/download_dataset.py"),
                "--env",
                self.env,
                "--dataset-mode",
                self.dataset_mode,
                "--data-dir",
                str(self.data_dir),
                "--assets-dir",
                str(self.repo_dir / "h_jepa" / "assets"),
                "--ckpt-store",
                str(self.ckpt_store),
                "--seed",
                str(self.seed),
            ]
            if self.is_official_1a:
                dl_cmd.extend(["--official-ckpt", self.spec.train_cfg])
            if self.skip_training:
                dl_cmd.append("--skip-train-h5")
            _run(dl_cmd, cwd=self.repo_dir)

            if self.platform == "kaggle" and self.skip_training and self.resume_from_kaggle_input:
                self.run_dir.mkdir(parents=True, exist_ok=True)
                src = Path(self.resume_from_kaggle_input)
                for item in src.iterdir():
                    dst = self.run_dir / item.name
                    if item.is_file() and not dst.exists():
                        shutil.copy2(item, dst)
                print(f"Restored artifacts from {src} -> {self.run_dir}")

    def build_train_command(self, n_gpus: int) -> tuple[list[str], dict[str, str]]:
        """Build the `main_hjepa.py` subprocess command and environment dict."""
        actual_devices = max(1, int(n_gpus))
        per_gpu_bs = max(1, self.global_batch_size // actual_devices)

        if self.platform == "colab":
            ram_gib = _host_ram_gib()
            if self.num_workers == "auto":
                nw = 1 if ram_gib < 24.0 else (2 if ram_gib < 48.0 else min(4, max(2, os.cpu_count() or 2)))
            else:
                nw = max(0, int(self.num_workers))
            if self.prefetch_factor == "auto":
                pf = None if nw == 0 else (1 if ram_gib < 48.0 else 2)
            else:
                pf = None if nw == 0 or self.prefetch_factor is None else int(self.prefetch_factor)
            pin_mem = (ram_gib >= 24.0) if self.pin_memory == "auto" else bool(self.pin_memory)
            pers_workers = False if nw == 0 else (ram_gib >= 24.0 if self.num_workers == "auto" else True)
            print(
                f"Host RAM={ram_gib:.1f} GiB -> loader: num_workers={nw}, "
                f"prefetch_factor={pf}, pin_memory={pin_mem}, persistent_workers={pers_workers}"
            )
        else:
            nw = 2 if self.num_workers == "auto" else max(0, int(self.num_workers))
            pf = (None if nw == 0 else 2) if self.prefetch_factor == "auto" else (
                None if nw == 0 or self.prefetch_factor is None else int(self.prefetch_factor)
            )
            pin_mem = True if self.pin_memory == "auto" else bool(self.pin_memory)
            pers_workers = nw > 0

        env = os.environ.copy()
        env["HJEPA_HOME"] = str(self.data_dir)
        env["PYTHONUNBUFFERED"] = "1"
        env["PYTHONFAULTHANDLER"] = "1"
        # NEVER set expandable_segments:True under DDP (PyTorch 2.x + NCCL deadlock trigger)
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)

        cmd = [
            str(self.venv_py),
            "main_hjepa.py",
            "--config-name",
            self.spec.train_cfg,
            f"output_model_name={self.model_name}",
            f"seed={self.seed}",
            f"loader.batch_size={per_gpu_bs}",
            f"num_workers={nw}",
            "loader.prefetch_factor=null" if pf is None else f"loader.prefetch_factor={pf}",
            f"loader.pin_memory={str(pin_mem).lower()}",
            f"loader.persistent_workers={str(pers_workers).lower()}",
            f"trainer.precision={self.precision}",
            f"trainer.devices={actual_devices}" if n_gpus > 0 else "trainer.accelerator=cpu",
            f"level1.encoder.grad_checkpointing={self.grad_checkpointing}",
            "+trainer.enable_progress_bar=false",
            "planning_eval.enabled=false",
            "final_probing_decoding_eval.enabled=false",
            f"wandb.enabled={str(self.use_wandb).lower()}",
            f"trainer.max_epochs={self.max_epochs}",
        ]

        if n_gpus > 1:
            if self.platform == "kaggle":
                # Container-scoped PCIe NCCL guards for Kaggle T4 x2 (never applied on 1-GPU Colab)
                env["NCCL_P2P_DISABLE"] = "1"
                env["NCCL_SHM_DISABLE"] = "1"
                env["NCCL_IB_DISABLE"] = "1"
            env["TORCH_NCCL_ASYNC_ERROR_HANDLING"] = "1"
            cmd.extend(["+trainer.strategy=ddp", "+ddp_timeout_sec=600"])

        if self.spec.is_varclip_or_nadi:
            cmd.append(f"data.dataset.clip_start_stride={self.clip_start_stride}")
        else:
            cmd.append(f"+data.dataset.clip_start_stride={self.clip_start_stride}")

        if self.spec.is_nadi:
            cmd.append(f"nadijepa.mamba_backend={self.mamba_backend}")

        if self.train_step_limit is not None:
            cmd.append(f"+trainer.limit_train_batches={self.train_step_limit}")
            cmd.append("resume_every_n_steps=0")
        if self.val_step_limit is not None:
            cmd.append(f"+trainer.limit_val_batches={self.val_step_limit}")

        cmd.extend(self.spec.train_overrides)
        return cmd, env

    def train(self, *, fraction_train_times: dict[str, float] | None = None) -> None:
        """Execute training subprocess with pipe-safe 30s polling and filtered error dumps."""
        with self.cell_timer("Training"):
            if self.skip_training:
                print("skip_training=True -> skipping training.")
                return

            n_gpus = self.gpu_count()
            cmd, env = self.build_train_command(n_gpus)
            log_path = self.log_dir / "train.log"

            print("Launching training subprocess ->", log_path)
            print("Command:", " ".join(cmd))

            seen_lines = 0
            t0 = time.time()
            with open(log_path, "w") as log_f:
                proc = subprocess.Popen(
                    cmd,
                    cwd=self.repo_dir / "h_jepa",
                    env=env,
                    stdout=log_f,
                    stderr=subprocess.STDOUT,
                )

                while proc.poll() is None:
                    time.sleep(30)
                    elapsed_s = time.time() - t0
                    summaries = sorted(
                        glob.glob(str(self.run_dir / "spt" / "runs" / "**" / "summary.json"), recursive=True)
                    )
                    status = f"[{fmt_duration(elapsed_s)}] running..."
                    if summaries:
                        try:
                            sdata = json.loads(Path(summaries[-1]).read_text())
                            status += f" step={sdata.get('step')} epoch={sdata.get('epoch')}"
                        except Exception:
                            pass
                    status += _gpu_mem_status()
                    if self.platform == "colab":
                        status += _host_mem_status()
                    lines = log_path.read_text(errors="replace").splitlines()
                    new_lines = _filter_tcpstore_noise(lines[seen_lines:])
                    seen_lines = len(lines)
                    print(status)
                    for line in new_lines[-5:]:
                        print("  |", line)

                rc = proc.returncode

            elapsed_total = time.time() - t0
            if fraction_train_times is not None:
                fraction_train_times[self.model_name] = elapsed_total
            print(f"Training exited with code {rc} in {fmt_duration(elapsed_total)}.")

            try:
                if self.run_dir.exists() and log_path.resolve() != (self.run_dir / log_path.name).resolve():
                    shutil.copy2(log_path, self.run_dir / log_path.name)
            except Exception:
                pass

            if rc != 0:
                filtered = _filter_tcpstore_noise(log_path.read_text(errors="replace").splitlines())
                err_pat = re.compile(
                    r"Traceback \(most recent call last\):|OutOfMemoryError|RuntimeError|ValueError|LinAlgError|Error:|Killed|SIGKILL"
                )
                first_idx = next((i for i, ln in enumerate(filtered) if err_pat.search(ln)), None)
                if first_idx is not None:
                    print(f"=== FIRST FILTERED ERROR BLOCK IN {log_path.name} ===")
                    print("\n".join(filtered[max(0, first_idx - 5) : first_idx + 50]))
                print(f"=== LAST 100 FILTERED LINES OF {log_path.name} ===")
                print("\n".join(filtered[-100:]))
                if rc == -9 and self.platform == "colab":
                    print(
                        "SIGKILL (-9): Linux OOM killer terminated training (host RAM or /dev/shm exhaustion). "
                        "Use Colab High-RAM runtime or keep NUM_WORKERS=1 / PREFETCH_FACTOR=1 / PIN_MEMORY=False."
                    )
                raise RuntimeError(f"Training failed with exit code {rc}")

    def locate_final_ckpt(self) -> Path:
        ckpts = sorted(p for p in self.run_dir.glob("*_object.ckpt") if "_epoch_" not in p.name)
        assert ckpts, (
            f"No final *_object.ckpt found in {self.run_dir}! "
            + (
                "For Arm 5 (every_step_replan), run Arm 6 (6_nadijepa_l2) first so its checkpoint exists."
                if self.spec.arm_kind == "eval_only_arm5"
                else ""
            )
        )
        return ckpts[-1]

    def eval_and_xray(self) -> tuple[Path, Path, Path]:
        """Run (sharded) planning evaluation + Offline 3-in-1 Latent X-Ray (`probe_latents.py`)."""
        with self.cell_timer("Planning Eval & Offline Latent X-Ray"):
            ckpt_path = self.locate_final_ckpt()
            print("Evaluating checkpoint:", ckpt_path)

            eval_tag = "everystep_" if self.spec.arm_kind == "eval_only_arm5" else ""
            if self.threshold_multiplier != 1.0 and self.spec.is_nadi:
                eval_tag += f"r{str(self.threshold_multiplier).replace('.', 'p')}_"

            n_gpus = self.gpu_count()
            num_shards = max(1, n_gpus)
            eval_out_dir = self.run_dir / f"planning_eval_{eval_tag}n{self.eval_num_tasks}"
            eval_out_dir.mkdir(parents=True, exist_ok=True)

            if num_shards == 1:
                log_path = self.log_dir / "eval_shard0.log"
                e_env = os.environ.copy()
                e_env["HJEPA_HOME"] = str(self.data_dir)
                if n_gpus > 0:
                    e_env["CUDA_VISIBLE_DEVICES"] = "0"
                e_cmd = [
                    str(self.venv_py),
                    "eval.py",
                    "--config-name",
                    self.spec.eval_cfg,
                    "hydra.output_subdir=null",
                    "hydra.run.dir=.",
                    f"seed={self.seed}",
                    f"policy={ckpt_path}",
                    f"eval.num_eval={self.eval_num_tasks}",
                    f"output.dir={eval_out_dir}",
                    *self.eval_overrides,
                ]
                with open(log_path, "w") as lf:
                    proc = subprocess.Popen(
                        e_cmd, cwd=self.repo_dir / "h_jepa", env=e_env, stdout=lf, stderr=subprocess.STDOUT
                    )
                    while proc.poll() is None:
                        time.sleep(10)
                        done_chunks = len(list((eval_out_dir / "chunks").glob("tasks_*.json")))
                        print(f"Eval progress: {done_chunks}/{self.eval_num_tasks} chunk(s) completed...")
                if self.run_dir.exists() and log_path.resolve() != (self.run_dir / log_path.name).resolve():
                    shutil.copy2(log_path, self.run_dir / log_path.name)
                if proc.returncode != 0:
                    print(f"=== Eval failed (rc={proc.returncode}) ===")
                    print("\n".join(log_path.read_text().splitlines()[-40:]))
                    raise RuntimeError("Eval failed!")
            else:
                procs = []
                for shard_idx in range(num_shards):
                    s_env = os.environ.copy()
                    s_env["HJEPA_HOME"] = str(self.data_dir)
                    s_env["CUDA_VISIBLE_DEVICES"] = str(shard_idx)
                    s_cmd = [
                        str(self.venv_py),
                        "eval.py",
                        "--config-name",
                        self.spec.eval_cfg,
                        "hydra.output_subdir=null",
                        "hydra.run.dir=.",
                        f"seed={self.seed}",
                        f"policy={ckpt_path}",
                        f"eval.num_eval={self.eval_num_tasks}",
                        f"+eval.num_shards={num_shards}",
                        f"+eval.shard_idx={shard_idx}",
                        f"output.dir={eval_out_dir}",
                        *self.eval_overrides,
                    ]
                    log_path = self.log_dir / f"eval_shard{shard_idx}.log"
                    lf = open(log_path, "w")
                    procs.append(
                        (
                            shard_idx,
                            log_path,
                            lf,
                            subprocess.Popen(
                                s_cmd,
                                cwd=self.repo_dir / "h_jepa",
                                env=s_env,
                                stdout=lf,
                                stderr=subprocess.STDOUT,
                            ),
                        )
                    )

                while any(p.poll() is None for _, _, _, p in procs):
                    time.sleep(10)
                    done_chunks = len(list((eval_out_dir / "chunks").glob("tasks_*.json")))
                    print(f"Eval progress: {done_chunks}/{self.eval_num_tasks} chunk(s) completed...")

                for shard_idx, log_path, lf, p in procs:
                    lf.close()
                    if self.run_dir.exists() and log_path.resolve() != (self.run_dir / log_path.name).resolve():
                        shutil.copy2(log_path, self.run_dir / log_path.name)
                    if p.returncode != 0:
                        print(f"=== Shard {shard_idx} failed (rc={p.returncode}) ===")
                        print("\n".join(log_path.read_text().splitlines()[-40:]))
                        raise RuntimeError(f"Eval shard {shard_idx} failed!")

                if not (eval_out_dir / "metrics.yaml").exists():
                    agg_env = os.environ.copy()
                    agg_env["HJEPA_HOME"] = str(self.data_dir)
                    agg_env["CUDA_VISIBLE_DEVICES"] = "0"
                    _run(
                        [
                            str(self.venv_py),
                            "eval.py",
                            "--config-name",
                            self.spec.eval_cfg,
                            "hydra.output_subdir=null",
                            "hydra.run.dir=.",
                            f"seed={self.seed}",
                            f"policy={ckpt_path}",
                            f"eval.num_eval={self.eval_num_tasks}",
                            f"output.dir={eval_out_dir}",
                            *self.eval_overrides,
                        ],
                        cwd=self.repo_dir / "h_jepa",
                        env=agg_env,
                    )

            if (eval_out_dir / "metrics.yaml").exists():
                print(f"\n=== {self.env.upper()} Planning Metrics ===")
                print((eval_out_dir / "metrics.yaml").read_text())

            xray_out = self.run_dir / f"probe_xray_{eval_tag}n{self.eval_num_tasks}.json"
            probe_cmd = [
                str(self.venv_py),
                str(self.repo_dir / "scripts/probe_latents.py"),
                "--ckpt",
                str(ckpt_path),
                "--h5",
                str(self.data_dir / self.val_h5_name),
                "--device",
                "auto",
                "--max-episodes",
                str(self.probe_max_episodes),
                "--out",
                str(xray_out),
            ]
            pc_json = eval_out_dir / "planning_compute.json"
            if pc_json.exists():
                probe_cmd.extend(["--planning-compute", str(pc_json)])
            _run(probe_cmd, cwd=self.repo_dir)

            xray = json.loads(xray_out.read_text())
            print("\n=== Latent X-Ray Summary ===")
            print("Open-loop rollout mean NMSE:", xray["open_loop_rollout"]["mean_nmse"])
            print("GD Landscape Audit:", json.dumps(xray["gd_landscape_audit"], indent=2))
            print("NadiJEPA Boundaries:", json.dumps(xray["nadijepa_boundaries"], indent=2))
            return ckpt_path, eval_out_dir, xray_out

    def package_and_summarize(
        self,
        *,
        session_start_time: float,
        session_start_str: str,
        fraction_train_times: dict[str, float] | None = None,
    ) -> Path:
        """Package lean artifact `.zip` and print session start/end + per-cell timing summary."""
        with self.cell_timer("Zip Artifacts"):
            self.locate_final_ckpt()
            self.archive_dir.mkdir(parents=True, exist_ok=True)
            zip_tag = "everystep_" if self.spec.arm_kind == "eval_only_arm5" else ""
            zip_path = self.archive_dir / f"{self.model_name}_{zip_tag}seed{self.seed}_artifacts.zip"
            with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                for p in sorted(self.run_dir.rglob("*")):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(self.run_dir).as_posix()
                    # Exclude *_epoch_*_object.ckpt, last.ckpt, and lightning_resume/* from lean archive
                    if "_epoch_" in p.name and p.name.endswith("_object.ckpt"):
                        continue
                    if (
                        rel.startswith("lightning_resume/")
                        or rel.endswith("/checkpoints/last.ckpt")
                        or p.name == "last.ckpt"
                    ):
                        continue
                    zf.write(p, arcname=rel)
                for log_file in sorted(self.log_dir.glob("*.log")):
                    if log_file.is_file():
                        zf.write(log_file, arcname=f"logs/{log_file.name}")

            print(f"Saved lean artifact archive: {zip_path} ({zip_path.stat().st_size / 1e6:.1f} MB)")

        end_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        total_sec = time.time() - session_start_time
        print("\n" + "=" * 68)
        print(f"Output Dir    : {self.project_out_dir}")
        print(f"Session Start : {session_start_str}")
        print(f"Session End   : {end_str}")
        print("-" * 68)
        for cell_name, cell_sec in self.cell_timings:
            print(f"  {cell_name:<45s} {fmt_duration(cell_sec):>18s}")
        if fraction_train_times:
            print("-" * 68)
            for k, v in fraction_train_times.items():
                print(f"  [train] {k:<39s} {fmt_duration(v):>18s}")
        print("-" * 68)
        print(f"  {'TOTAL NOTEBOOK WALL TIME':<45s} {fmt_duration(total_sec):>18s}")
        print("=" * 68)
        return zip_path
