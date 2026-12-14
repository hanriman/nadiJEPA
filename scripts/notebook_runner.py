"""Shared stdlib-only notebook runner for NadiJEPA Colab (Train/Eval) and Kaggle (Mini/E2E) notebooks.

Every per-arm notebook stays ultra-thin (~5-7 cells) and delegates environment setup, pre-flight
pytest gating, dataset downloading, training with live VRAM/RAM polling and DDP/NCCL guards,
sharded planning evaluation, Offline Latent X-Ray probing, lean artifact zipping, and timing
summaries to `ExperimentRunner`.

This module intentionally uses ONLY the Python standard library so Colab/Kaggle system kernels
can import it immediately after `git clone`, while all ML commands run inside `.venv/bin/python`.
"""

from __future__ import annotations

from contextlib import contextmanager
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
import glob
import json
import math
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
        ("ant", "Visual AntMaze", 5),
        ("cube", "OGBench Cube", 8),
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
                    f"Full 2-level NadiJEPA on {env_label}: EMA-calibrated MomentumSurprise Mamba-2 Dynamic Chunking, "
                    "Causal Segment-Masked 4-DOF action pooler, and residual dechunker AdaLN feedback."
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
                    f"Mandatory unconfounded control on {env_label}: fixed stride s2=2 + variable-length T1=16 loader "
                    "(0% episode rejection) + RoPE + 1% warmup, isolating dynamic chunking gains."
                ),
                train_cfg=f"{env}_hjepa_varclip_l2",
                eval_cfg=f"{env}_varclip_l2",
                arm_kind="trainable",
                is_nadi=False,
                is_varclip_or_nadi=True,
                default_epochs=default_epochs,
            ),
            "1b_varclip_s3_l2": ArmSpec(
                arm="1b_varclip_s3_l2",
                env=env,
                run_order=3,
                notebook_filename="",
                title=f"Targeted Control — {env_label} — Arm 1b (stride=3): Compression-Matched Fixed-Stride Control (L=2)",
                description=(
                    f"Targeted compression/reach-matched fixed-stride control on {env_label}: fixed stride s2=3 "
                    "(6 L2 states / 5 complete 3-tick transitions on T1=16; 180-step FourRoom reach at L2_h=12) "
                    "+ variable-length loader + RoPE + 1% warmup + BN refresh."
                ),
                train_cfg=f"{env}_hjepa_varclip_s3_l2",
                eval_cfg=f"{env}_varclip_s3_l2",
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
                    f"Mandatory 3-level control on {env_label}: fixed stride s2=s3=2 + variable-length T1=24 loader "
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
                title=f"Run 08/12 — {env_label} — Arm 4b Ablation: Uncalibrated Fixed tau=0.20 (L=2)",
                description=(
                    f"Ablation on {env_label}: disables EMA threshold calibration "
                    "(`nadijepa.calibrate_thresholds=false`) while keeping split-temp angular routing at fixed tau=0.20."
                ),
                train_cfg=f"{env}_nadijepa_l2",
                eval_cfg=f"{env}_nadijepa_l2",
                train_overrides=(
                    "nadijepa.calibrate_thresholds=false",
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
                    f"Ablation on {env_label}: sets `nadijepa.dechunk_weight=0.0` to test whether direct "
                    "L_dechunk supervision is needed for ResidualDechunker's top-down AdaLN context (vs. L_pred^(1) alone)."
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


def _safe_float(val: object) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _parse_simple_yaml_scalars(path: Path) -> dict[str, float]:
    """Parse flat `key: numeric_value` lines from metrics.yaml using stdlib only."""
    if not path.is_file():
        return {}
    out: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"^([A-Za-z0-9_./-]+)\s*:\s*([-+0-9.eE]+)\s*$", line.strip())
        if m:
            f = _safe_float(m.group(2))
            if f is not None:
                out[m.group(1)] = f
    return out


def parse_training_metrics_csv(
    run_dir: Path,
    *,
    since_ts: float | None = None,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Read newest spt `RegistryLogger` or Lightning `CSVLogger` `metrics.csv` into `(latest_scalars, per_epoch_rows)`."""
    patterns = (
        str(Path(run_dir) / "spt" / "runs" / "**" / "metrics.csv"),
        str(Path(run_dir) / "lightning_logs" / "version_*" / "metrics.csv"),
    )
    found: list[Path] = []
    for pat in patterns:
        found.extend(Path(p) for p in glob.glob(pat, recursive=True))
    csv_files = sorted(found, key=lambda p: p.stat().st_mtime)
    if since_ts is not None:
        fresh = [p for p in csv_files if p.stat().st_mtime >= since_ts - 1.0]
        if fresh:
            csv_files = fresh
    if not csv_files:
        return {}, []

    latest: dict[str, float] = {}
    by_epoch: dict[int, dict[str, float]] = {}
    try:
        with csv_files[-1].open("r", encoding="utf-8", errors="replace", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                ep_val = _safe_float(row.get("epoch"))
                ep_idx = int(ep_val) if ep_val is not None else None
                for k, v in row.items():
                    if not k:
                        continue
                    fv = _safe_float(v)
                    if fv is None:
                        continue
                    latest[k] = fv
                    if ep_idx is not None:
                        by_epoch.setdefault(ep_idx, {"epoch": float(ep_idx)})[k] = fv
    except Exception:
        return {}, []

    epoch_rows = [by_epoch[ep] for ep in sorted(by_epoch)]
    return latest, epoch_rows


def parse_training_summary_json(
    run_dir: Path,
    *,
    since_ts: float | None = None,
) -> tuple[dict[str, object], dict[str, float]]:
    """Read newest spt `summary.json` into `(meta_dict, scalar_metrics_dict)`.

    `stable_pretraining`'s `RegistryLogger` updates `summary.json` live every log step
    while buffering `metrics.csv`, so reading `summary.json` ensures live 30s polling
    displays losses, erank, boundary rate, chunk length, and tau2 immediately.
    """
    found = [
        Path(p)
        for p in glob.glob(
            str(Path(run_dir) / "spt" / "runs" / "**" / "summary.json"),
            recursive=True,
        )
    ]
    json_files = sorted(found, key=lambda p: p.stat().st_mtime)
    if since_ts is not None:
        fresh = [p for p in json_files if p.stat().st_mtime >= since_ts - 1.0]
        json_files = fresh
    if not json_files:
        return {}, {}
    try:
        sdata = json.loads(json_files[-1].read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return {}, {}
    if not isinstance(sdata, dict):
        return {}, {}
    metrics: dict[str, float] = {}
    raw_metrics = sdata.get("metrics")
    if isinstance(raw_metrics, dict):
        for k, v in raw_metrics.items():
            fv = _safe_float(v)
            if fv is not None:
                metrics[str(k)] = fv
    return sdata, metrics


def _pick_metric(d: dict[str, float], *keys: str) -> float | None:
    for k in keys:
        for cand in (k, f"{k}_epoch", f"{k}_step"):
            if cand in d and math.isfinite(d[cand]):
                return d[cand]
    return None


def format_live_metrics_snippet(latest: dict[str, float]) -> str:
    """Build a compact scalar tail for the 30s training polling line."""
    if not latest:
        return ""
    parts: list[str] = []
    specs = (
        ("loss", ("fit/loss",), ".3f"),
        ("pred1", ("fit/pred_loss_level1", "fit/teacher_forcing_loss_level1"), ".3f"),
        ("pred2", ("fit/pred_loss_level2", "fit/teacher_forcing_loss_level2"), ".3f"),
        ("surp2", ("fit/surp_loss_level2", "validate/surp_loss_level2"), ".3f"),
        ("dec2", ("fit/dechunk_loss_level2",), ".3f"),
        ("rat2", ("fit/ratio_loss_level2",), ".3f"),
        ("erank", ("fit/erank_min", "validate/erank_min", "fit/erank_level1"), ".1f"),
        ("F2", ("fit/boundary_rate_level2", "validate/boundary_rate_level2"), ".2f"),
        ("clen", ("fit/mean_chunk_len_level2", "validate/mean_chunk_len_level2"), ".1f"),
        ("tau2", ("fit/router_tau_2", "validate/router_tau_2", "fit/router_tau_level2", "validate/router_tau_level2"), ".3f"),
    )
    for label, keys, fmt in specs:
        val = _pick_metric(latest, *keys)
        if val is not None:
            parts.append(f"{label}={format(val, fmt)}")
    return (" " + " ".join(parts)) if parts else ""


def format_epoch_summary_table(epoch_rows: list[dict[str, float]]) -> str:
    """Format a compact train-vs-val epoch diagnostic table from `metrics.csv` rows."""
    if not epoch_rows:
        return ""
    has_router = any(
        _pick_metric(r, "fit/boundary_rate_level2", "validate/boundary_rate_level2") is not None
        for r in epoch_rows
    )
    has_surp = any(
        _pick_metric(r, "fit/surp_loss_level2", "validate/surp_loss_level2") is not None
        for r in epoch_rows
    )
    cols = [
        ("ep", 4, lambda r: f"{int(r['epoch']) + 1}"),
        ("tr_loss", 8, lambda r: _fmt_opt(_pick_metric(r, "fit/loss"), ".4f")),
        ("val_loss", 8, lambda r: _fmt_opt(_pick_metric(r, "validate/loss"), ".4f")),
        ("val_p1", 8, lambda r: _fmt_opt(_pick_metric(r, "validate/teacher_forcing_loss_level1", "validate/pred_loss_level1"), ".4f")),
        ("val_p2", 8, lambda r: _fmt_opt(_pick_metric(r, "validate/teacher_forcing_loss_level2", "validate/pred_loss_level2"), ".4f")),
        ("erank", 7, lambda r: _fmt_opt(_pick_metric(r, "validate/erank_min", "fit/erank_min", "validate/erank_level1"), ".1f")),
        ("d_std", 7, lambda r: _fmt_opt(_pick_metric(r, "validate/dim_std_loss_level1", "fit/dim_std_loss_level1"), ".2f")),
    ]
    if has_router:
        if has_surp:
            cols.append(
                ("surp2", 6, lambda r: _fmt_opt(_pick_metric(r, "validate/surp_loss_level2", "fit/surp_loss_level2"), ".3f"))
            )
        cols.extend(
            [
                ("dec2", 6, lambda r: _fmt_opt(_pick_metric(r, "validate/dechunk_loss_level2", "fit/dechunk_loss_level2"), ".3f")),
                ("rat2", 6, lambda r: _fmt_opt(_pick_metric(r, "validate/ratio_loss_level2", "fit/ratio_loss_level2"), ".3f")),
                ("F_l2", 6, lambda r: _fmt_opt(_pick_metric(r, "validate/boundary_rate_level2", "fit/boundary_rate_level2"), ".3f")),
                ("clen", 6, lambda r: _fmt_opt(_pick_metric(r, "validate/mean_chunk_len_level2", "fit/mean_chunk_len_level2"), ".2f")),
                ("tau2", 6, lambda r: _fmt_opt(_pick_metric(r, "fit/router_tau_2", "validate/router_tau_2", "fit/router_tau_level2", "validate/router_tau_level2"), ".3f")),
            ]
        )
    header = " | ".join(f"{name:>{w}}" for name, w, _ in cols)
    sep = "-" * len(header)
    lines = ["=== Training Epoch Diagnostics ===", header, sep]
    for row in epoch_rows:
        lines.append(" | ".join(f"{fn(row):>{w}}" for _, w, fn in cols))
    lines.append(sep)
    return "\n".join(lines)


def _fmt_opt(val: float | None, fmt: str) -> str:
    return "-" if val is None else format(val, fmt)


def _parse_metrics_yaml(path: Path) -> dict[str, object]:
    """Parse scalars, boolean lists (`episode_successes`), and nested dicts (`eval_taus`) using stdlib only."""
    if not path.is_file():
        return {}
    out: dict[str, object] = {}
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    current_list_key: str | None = None
    current_dict_key: str | None = None
    for raw in lines:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        indent = len(raw) - len(raw.lstrip(" "))
        if current_list_key is not None and stripped.startswith("- "):
            item = stripped[2:].strip().lower()
            target_list = out.setdefault(current_list_key, [])
            if isinstance(target_list, list):
                if item == "true":
                    target_list.append(True)
                elif item == "false":
                    target_list.append(False)
                else:
                    fv = _safe_float(item)
                    target_list.append(fv if fv is not None else item)
            continue
        if indent > 0 and current_dict_key is not None and ":" in stripped:
            sk, _, sv = stripped.partition(":")
            sk = sk.strip()
            sv = sv.strip()
            fv = _safe_float(sv)
            target_dict = out.setdefault(current_dict_key, {})
            if isinstance(target_dict, dict):
                target_dict[sk] = fv if fv is not None else sv
            continue
        current_list_key = None
        current_dict_key = None
        m = re.match(r"^([A-Za-z0-9_./-]+)\s*:\s*(.*)$", stripped)
        if not m:
            continue
        key, val = m.group(1), m.group(2).strip()
        if val == "":
            # Peek whether next lines are `- item` or `k: v`; decide dynamically on child lines
            current_list_key = key
            current_dict_key = key
            continue
        if val.startswith("[") and val.endswith("]"):
            inner = [x.strip() for x in val[1:-1].split(",") if x.strip()]
            parsed_items = []
            for x in inner:
                xl = x.lower()
                if xl == "true":
                    parsed_items.append(True)
                elif xl == "false":
                    parsed_items.append(False)
                else:
                    fv = _safe_float(x)
                    parsed_items.append(fv if fv is not None else x)
            out[key] = parsed_items
        elif val.lower() in ("true", "false"):
            out[key] = val.lower() == "true"
        elif val.lower() in ("null", "none", "~"):
            out[key] = None
        else:
            fv = _safe_float(val)
            out[key] = fv if fv is not None else val.strip("'\"")
    return out


def summarize_planning_compute(
    eval_out_dir: Path | None,
    *,
    num_episodes: int | None = None,
) -> dict[str, object]:
    """Aggregate per-level TFLOPs, calls/ep, wakeup rate, horizon, and wake reasons from planning_compute.json."""
    if eval_out_dir is None:
        return {}
    pc_path = Path(eval_out_dir) / "planning_compute.json"
    if not pc_path.is_file():
        return {}
    try:
        records = json.loads(pc_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return {}
    if not isinstance(records, list) or not records:
        return {}

    n_eps = num_episodes
    if n_eps is None or n_eps <= 0:
        metrics_data = _parse_metrics_yaml(Path(eval_out_dir) / "metrics.yaml")
        ep_succ = metrics_data.get("episode_successes")
        if isinstance(ep_succ, list) and len(ep_succ) > 0:
            n_eps = len(ep_succ)
        else:
            n_eps = 1

    grouped: dict[int, list[dict]] = {}
    for rec in records:
        if not isinstance(rec, dict):
            continue
        lvl = int(rec.get("level", 1) or 1)
        grouped.setdefault(lvl, []).append(rec)
    if not grouped:
        return {}

    l1_calls = len(grouped.get(1, []))
    levels_summary: dict[int, dict[str, object]] = {}
    wake_reasons_all: dict[int, dict[str, int]] = {}
    total_tflops = 0.0
    total_wall_s = 0.0

    for lvl in sorted(grouped):
        recs = grouped[lvl]
        n_calls = len(recs)
        horizons = [float(r["horizon"]) for r in recs if _safe_float(r.get("horizon")) is not None]
        tflops_list = [float(r.get("estimated_tflops", 0.0) or 0.0) for r in recs]
        wall_list = [float(r.get("wall_clock", 0.0) or 0.0) for r in recs]
        iters_flat = [int(x) for r in recs for x in (r.get("n_iters") or [])]
        hits_flat = [int(x) for r in recs for x in (r.get("hit_max_iters") or [])]

        lvl_tflops = float(sum(tflops_list))
        lvl_wall = float(sum(wall_list))
        total_tflops += lvl_tflops
        total_wall_s += lvl_wall

        wakeup_rate = (n_calls / l1_calls) if (lvl >= 2 and l1_calls > 0) else (1.0 if lvl == 1 else None)
        entry: dict[str, object] = {
            "total_calls": n_calls,
            "calls_per_ep": n_calls / n_eps,
            "wakeup_rate": wakeup_rate,
            "mean_horizon": (sum(horizons) / len(horizons)) if horizons else None,
            "mean_iters": (sum(iters_flat) / len(iters_flat)) if iters_flat else None,
            "hit_max_iters_frac": (sum(hits_flat) / len(hits_flat)) if hits_flat else None,
            "total_tflops": lvl_tflops,
            "tflops_per_call": (lvl_tflops / n_calls) if n_calls > 0 else 0.0,
            "tflops_per_ep": lvl_tflops / n_eps,
            "total_wall_s": lvl_wall,
        }

        wr_counts: dict[str, int] = {}
        for r in recs:
            wr = r.get("wake_reason")
            if isinstance(wr, str) and wr:
                wr_counts[wr] = wr_counts.get(wr, 0) + 1
        if wr_counts:
            wake_reasons_all[lvl] = wr_counts
            post_init_total = sum(v for k, v in wr_counts.items() if k != "init")
            router_hits = sum(v for k, v in wr_counts.items() if k != "init" and "router" in k)
            entry["router_participating_frac"] = (
                router_hits / post_init_total if post_init_total > 0 else None
            )
            entry["wake_reasons"] = wr_counts

        levels_summary[lvl] = entry

    return {
        "num_episodes": int(n_eps),
        "total_tflops": total_tflops,
        "tflops_per_ep": total_tflops / n_eps,
        "total_wall_s": total_wall_s,
        "levels": levels_summary,
        "wake_reasons": wake_reasons_all,
    }


def format_detailed_eval_report(
    eval_out_dir: Path | None,
    xray_path: Path | None,
    *,
    latest_csv: dict[str, float] | None = None,
) -> str:
    """Format a multi-section Planning + Compute + Wakeup + X-Ray + Health report."""
    lines: list[str] = ["=" * 76, "=== Detailed Evaluation, Compute & Latent X-Ray Report ===", "=" * 76]
    eval_metrics_raw: dict[str, object] = {}
    eval_scalars: dict[str, float] = {}
    compute: dict[str, object] = {}

    if eval_out_dir is not None:
        m_path = Path(eval_out_dir) / "metrics.yaml"
        eval_metrics_raw = _parse_metrics_yaml(m_path)
        eval_scalars = _parse_simple_yaml_scalars(m_path)
        compute = summarize_planning_compute(Path(eval_out_dir))

    # Section A: Planning Summary
    if eval_metrics_raw:
        sr = _safe_float(eval_metrics_raw.get("success_rate"))
        ep_succ = eval_metrics_raw.get("episode_successes")
        n_tasks = len(ep_succ) if isinstance(ep_succ, list) and ep_succ else compute.get("num_episodes")
        solved_idxs = (
            [i for i, ok in enumerate(ep_succ) if ok]
            if isinstance(ep_succ, list)
            else []
        )
        steps_ok = _safe_float(eval_metrics_raw.get("steps_to_success_success_only"))
        eval_sec = _safe_float(eval_metrics_raw.get("evaluation_time"))
        t_mult = _safe_float(eval_metrics_raw.get("threshold_multiplier"))
        eval_taus = eval_metrics_raw.get("eval_taus")
        lines.append("[1. Planning Performance]")
        if sr is not None:
            solved_part = (
                f" ({len(solved_idxs)}/{n_tasks} solved)"
                if isinstance(n_tasks, int) and n_tasks > 0 and isinstance(ep_succ, list)
                else ""
            )
            lines.append(f"  Success Rate          : {sr:.1f}%{solved_part}")
        if steps_ok is not None:
            lines.append(f"  Mean Steps (Success)  : {steps_ok:.2f}")
        if eval_sec is not None:
            lines.append(f"  Eval Wall Time        : {fmt_duration(eval_sec)}")
        if t_mult is not None or isinstance(eval_taus, dict):
            tau_s = (
                ", ".join(f"{k}={_fmt_opt(_safe_float(v), '.4f')}" for k, v in sorted(eval_taus.items()))
                if isinstance(eval_taus, dict)
                else "-"
            )
            lines.append(f"  Slider Multiplier     : {_fmt_opt(t_mult, '.2f')} | eval_taus: {tau_s}")
        if solved_idxs:
            lines.append(f"  Solved Task Indices   : {solved_idxs}")

    # Section B: Compute & Wakeup Telemetry
    if compute:
        lines.append("\n[2. Planner Compute & Wakeup Telemetry]")
        lines.append(
            f"  Total Compute         : {float(compute['tflops_per_ep']):.2f} TFLOPs/ep "
            f"({float(compute['total_tflops']):.1f} total over {compute['num_episodes']} ep, "
            f"solver wall={fmt_duration(float(compute['total_wall_s']))})"
        )
        hdr = f"  {'Lvl':>3} | {'Calls/ep':>8} | {'Wake%':>7} | {'mean_H':>6} | {'Iters':>6} | {'HitMax%':>7} | {'TF/call':>7} | {'TF/ep':>7}"
        lines.append(hdr)
        lines.append("  " + "-" * (len(hdr) - 2))
        levels = compute.get("levels") or {}
        if isinstance(levels, dict):
            for lvl in sorted(levels):
                info = levels[lvl]
                wake_pct = f"{100.0 * info['wakeup_rate']:.1f}%" if info.get("wakeup_rate") is not None else "-"
                hit_pct = (
                    f"{100.0 * info['hit_max_iters_frac']:.1f}%"
                    if info.get("hit_max_iters_frac") is not None
                    else "-"
                )
                lines.append(
                    f"  L{lvl:<2} | {info['calls_per_ep']:>8.1f} | {wake_pct:>7} | "
                    f"{_fmt_opt(_safe_float(info.get('mean_horizon')), '.2f'):>6} | "
                    f"{_fmt_opt(_safe_float(info.get('mean_iters')), '.1f'):>6} | "
                    f"{hit_pct:>7} | {info['tflops_per_call']:>7.3f} | {info['tflops_per_ep']:>7.2f}"
                )
            for lvl in sorted(levels):
                info = levels[lvl]
                wr = info.get("wake_reasons")
                if isinstance(wr, dict) and wr:
                    wr_str = ", ".join(f"{k}={v}" for k, v in sorted(wr.items()))
                    r_frac = info.get("router_participating_frac")
                    r_note = f" | router-driven(post-init)={100.0 * r_frac:.1f}%" if r_frac is not None else ""
                    lines.append(f"  L{lvl} Wake Reasons      : {wr_str}{r_note}")

    # Section C: Offline Latent X-Ray
    xray_data: dict | None = None
    if xray_path is not None and Path(xray_path).is_file():
        try:
            xray_data = json.loads(Path(xray_path).read_text(encoding="utf-8", errors="replace"))
        except Exception:
            xray_data = None
    if isinstance(xray_data, dict):
        lines.append("\n[3. Offline Latent X-Ray Diagnostics]")
        ol = xray_data.get("open_loop_rollout") or {}
        gm = xray_data.get("goal_monotonicity") or {}
        gd = xray_data.get("gd_landscape_audit") or {}
        if ol:
            lines.append(f"  Open-Loop NMSE        : {_fmt_opt(_safe_float(ol.get('mean_nmse')), '.4f')}")
        if gm:
            gm_parts = []
            for lk in sorted(gm):
                if isinstance(gm[lk], dict):
                    gm_parts.append(
                        f"{lk}: rho={_fmt_opt(_safe_float(gm[lk].get('spearman_rho')), '.3f')} "
                        f"(r={_fmt_opt(_safe_float(gm[lk].get('pearson_r')), '.3f')})"
                    )
            if gm_parts:
                lines.append(f"  Goal Monotonicity     : {' | '.join(gm_parts)}")
        if gd:
            c_gt = _safe_float(gd.get("cost_gt_mean"))
            gd_fin = _safe_float(gd.get("gd_final_mean"))
            ratio = (gd_fin / c_gt) if (c_gt is not None and c_gt > 0 and gd_fin is not None) else None
            lines.append(
                f"  GD Landscape          : cost_gt={_fmt_opt(c_gt, '.4f')}, gd_final={_fmt_opt(gd_fin, '.4f')} "
                f"(ratio={_fmt_opt(ratio, '.2f')}x), cos={_fmt_opt(_safe_float(gd.get('gt_planned_cosine_mean')), '.3f')}, "
                f"hit_max={_fmt_opt(_safe_float(gd.get('hit_max_iters_fraction')), '.3f')}"
            )

        rp = xray_data.get("ridge_probes") or {}
        if isinstance(rp, dict) and rp:
            lines.append("  Linear Ridge Probes (R^2):")
            for lvl_key in sorted(rp):
                stage_map = rp[lvl_key]
                if not isinstance(stage_map, dict):
                    continue
                for stage_key in ("pre_proj", "post_proj"):
                    targets = stage_map.get(stage_key)
                    if not isinstance(targets, dict) or not targets:
                        continue
                    t_str = ", ".join(
                        f"{tk}={_fmt_opt(_safe_float((tv or {}).get('r2')), '.3f')}"
                        for tk, tv in sorted(targets.items())
                        if isinstance(tv, dict)
                    )
                    if t_str:
                        lines.append(f"    {lvl_key}.{stage_key:<9s}: {t_str}")

        nb = xray_data.get("nadijepa_boundaries") or {}
        if isinstance(nb, dict) and nb.get("enabled"):
            lvls = nb.get("levels") or {}
            for lk in sorted(lvls):
                info = lvls[lk]
                if not isinstance(info, dict):
                    continue
                lines.append(
                    f"  Router ({lk})         : tau={_fmt_opt(_safe_float(info.get('tau')), '.4f')}, "
                    f"F={_fmt_opt(_safe_float(info.get('mean_boundary_rate')), '.3f')}, "
                    f"mean_dt={_fmt_opt(_safe_float(info.get('mean_chunk_dt')), '.2f')}, "
                    f"dt1={_fmt_opt(_safe_float(info.get('dt1_fraction')), '.3f')}, "
                    f"dt2_5={_fmt_opt(_safe_float(info.get('dt_2_to_5_fraction')), '.3f')}, "
                    f"dt>=10={_fmt_opt(_safe_float(info.get('dt_ge_10_fraction')), '.3f')}"
                )
            ma = nb.get("motion_alignment") or {}
            if isinstance(ma, dict) and ma:
                mov_dt = _safe_float(((ma.get("moving_chunks") or {}).get("mean_dt")))
                pau_dt = _safe_float(((ma.get("pause_chunks") or {}).get("mean_dt")))
                lines.append(
                    f"  Motion Alignment      : F(mov/pau)={_fmt_opt(_safe_float(ma.get('moving_boundary_rate')), '.3f')}/"
                    f"{_fmt_opt(_safe_float(ma.get('pause_boundary_rate')), '.3f')}, "
                    f"F(trn/str)={_fmt_opt(_safe_float(ma.get('turn_boundary_rate')), '.3f')}/"
                    f"{_fmt_opt(_safe_float(ma.get('straight_boundary_rate')), '.3f')}, "
                    f"TURN/STR={_fmt_opt(_safe_float(ma.get('turn_over_straight_ratio')), '.2f')}x, "
                    f"mov_dt={_fmt_opt(mov_dt, '.2f')}, pau_dt={_fmt_opt(pau_dt, '.2f')}, "
                    f"speed_rho={_fmt_opt(_safe_float(ma.get('speed_score_spearman')), '+.3f')}"
                )
            tp = nb.get("distractor_teleport_immunity") or {}
            if isinstance(tp, dict) and tp:
                lines.append(
                    f"  Teleport Boundary     : tp={_fmt_opt(_safe_float(tp.get('teleport_boundary_rate')), '.3f')} "
                    f"vs non_tp={_fmt_opt(_safe_float(tp.get('non_teleport_boundary_rate')), '.3f')}"
                )

    # Section D: Automated Health Checks
    checks = evaluate_diagnostic_health(xray_data, eval_scalars, latest_csv)
    if checks:
        lines.append("\n[4. Automated Diagnostic Health Checks]")
        for level, name, detail in checks:
            icon = "✅" if level == "OK" else "⚠️ "
            lines.append(f"  {icon} [{level:<7s}] {name:<22s} {detail}")

    lines.append("=" * 76)
    return "\n".join(lines)


def evaluate_diagnostic_health(
    xray: dict | None,
    eval_metrics: dict[str, float] | None,
    latest_csv: dict[str, float] | None,
    *,
    epoch: int | None = None,
) -> list[tuple[str, str, str]]:
    """Return `[(status, check_name, detail)]` health flags (`'OK'` or `'WARNING'`)."""
    checks: list[tuple[str, str, str]] = []
    csv_m = latest_csv or {}

    # 1. Effective rank (collapse detector)
    erank = _pick_metric(csv_m, "validate/erank_min", "fit/erank_min", "validate/erank_level1", "fit/erank_level1")
    if erank is not None:
        status = "WARNING" if erank < 5.0 else "OK"
        checks.append((status, "erank_min", f"{erank:.2f} (healthy >= 5.0; <5 signals collapse)"))

    # 2. SIGReg dimension std
    d_std = _pick_metric(csv_m, "validate/dim_std_loss_level1", "fit/dim_std_loss_level1")
    if d_std is not None:
        status = "WARNING" if d_std < 0.1 else "OK"
        checks.append((status, "dim_std", f"{d_std:.3f} (healthy ~0.8-1.2)"))

    if xray:
        # 3. NadiJEPA router boundary rate & merging health
        nb = xray.get("nadijepa_boundaries") or {}
        if nb.get("enabled"):
            for lvl_name, info in sorted((nb.get("levels") or {}).items()):
                rate = _safe_float(info.get("mean_boundary_rate"))
                dt = _safe_float(info.get("mean_chunk_dt"))
                tau = _safe_float(info.get("tau"))
                dt1 = _safe_float(info.get("dt1_fraction"))
                if rate is None:
                    checks.append(("WARNING", f"router_{lvl_name}", "non-finite boundary rate"))
                else:
                    bad = rate < 0.05 or rate > 0.70 or (dt1 is not None and dt1 > 0.65)
                    status = "WARNING" if bad else "OK"
                    dt1_part = f", dt1={100.0 * dt1:.0f}%" if dt1 is not None else ""
                    checks.append(
                        (
                            status,
                            f"router_{lvl_name}",
                            f"F={rate:.3f}, mean_dt={_fmt_opt(dt, '.2f')}{dt1_part}, tau={_fmt_opt(tau, '.3f')} (healthy F in [0.05, 0.70], dt1 <= 65%)",
                        )
                    )
            ma = nb.get("motion_alignment") or {}
            f_mov = _safe_float(ma.get("moving_boundary_rate"))
            f_pau = _safe_float(ma.get("pause_boundary_rate"))
            f_str = _safe_float(ma.get("straight_boundary_rate"))
            f_trn = _safe_float(ma.get("turn_boundary_rate"))
            trn_ratio = _safe_float(ma.get("turn_over_straight_ratio"))
            sp_rho = _safe_float(ma.get("speed_score_spearman"))
            mov_chk = ma.get("moving_chunks") or {}
            mov_dt1 = _safe_float(mov_chk.get("dt1_fraction"))
            mov_mean_dt = _safe_float(mov_chk.get("mean_dt"))
            if f_mov is not None:
                bad_motion = (mov_dt1 is not None and mov_dt1 > 0.65) or (
                    trn_ratio is not None
                    and int(ma.get("turn_frames", 0)) >= 10
                    and int(ma.get("straight_frames", 0)) >= 10
                    and trn_ratio < 1.0
                )
                parts = [f"F(mov)={f_mov:.2f}"]
                if f_pau is not None:
                    parts.append(f"F(pau)={f_pau:.2f}")
                if f_str is not None and f_trn is not None:
                    parts.append(f"F(trn/str)={f_trn:.2f}/{f_str:.2f}")
                if trn_ratio is not None:
                    parts.append(f"sel={trn_ratio:.2f}x")
                if mov_mean_dt is not None:
                    dt1_s = f", mov_dt1={100.0 * mov_dt1:.0f}%" if mov_dt1 is not None else ""
                    parts.append(f"mov_dt={mov_mean_dt:.2f}{dt1_s}")
                if sp_rho is not None:
                    parts.append(f"speed_rho={sp_rho:+.2f}")
                checks.append(("WARNING" if bad_motion else "OK", "router_motion_l2", ", ".join(parts)))

        # 4. Linear state probing R^2
        l1_probes = ((xray.get("ridge_probes") or {}).get("level1") or {}).get("post_proj") or {}
        pos_keys = [
            k
            for k in ("agent_xy", "block_xy", "xy", "block_pos", "effector_pos")
            if k in l1_probes
        ]
        if pos_keys:
            r2_vals = {k: _safe_float((l1_probes[k] or {}).get("r2")) for k in pos_keys}
            primary = r2_vals[pos_keys[0]]
            bad = primary is None or (epoch is not None and epoch >= 2 and primary < 0.15)
            detail = ", ".join(f"{k}={_fmt_opt(v, '.3f')}" for k, v in r2_vals.items())
            checks.append(("WARNING" if bad else "OK", "state_probe_r2", detail))

        # 5. Open-loop rollout NMSE
        nmse = _safe_float((xray.get("open_loop_rollout") or {}).get("mean_nmse"))
        if nmse is not None:
            status = "WARNING" if nmse > 2.5 else "OK"
            checks.append((status, "open_loop_nmse", f"{nmse:.4f} (healthy <= 2.5)"))
        elif "open_loop_rollout" in xray:
            checks.append(("WARNING", "open_loop_nmse", "non-finite NMSE"))

        # 6. Goal-distance monotonicity
        rho = _safe_float(((xray.get("goal_monotonicity") or {}).get("level1") or {}).get("spearman_rho"))
        if rho is not None:
            status = "WARNING" if rho <= 0.0 else "OK"
            checks.append((status, "goal_monotonicity", f"spearman_rho={rho:.3f} (healthy > 0.0)"))
        elif "goal_monotonicity" in xray:
            checks.append(("WARNING", "goal_monotonicity", "non-finite Spearman rho"))

        # 7. GD planning-landscape audit
        gd = xray.get("gd_landscape_audit") or {}
        if gd:
            gn = _safe_float(gd.get("init_grad_norm_mean"))
            c_gt = _safe_float(gd.get("cost_gt_mean"))
            gd_fin = _safe_float(gd.get("gd_final_mean"))
            cos = _safe_float(gd.get("gt_planned_cosine_mean"))
            bad = gn is None or gn <= 0.0 or gd_fin is None
            checks.append(
                (
                    "WARNING" if bad else "OK",
                    "gd_landscape",
                    f"||dC/da||={_fmt_opt(gn, '.4g')}, gd_final={_fmt_opt(gd_fin, '.4f')}, "
                    f"cost_gt={_fmt_opt(c_gt, '.4f')}, cos={_fmt_opt(cos, '.3f')}",
                )
            )

    # 8. Mini planning eval
    if eval_metrics:
        sr = _pick_metric(eval_metrics, "success_rate", "eval/success_rate")
        if sr is not None:
            checks.append(("OK", "mini_planning_eval", f"success_rate={sr:.3f}"))

    return checks


class ExperimentRunner:
    """Unified runner for Colab Train/Eval and Kaggle Mini/E2E NadiJEPA notebooks."""

    FOURROOM_MINI_TRANSITIONS = 250_000

    LOCKED_FINGERPRINT_KEYS = (
        "gpu_name",
        "gpu_count",
        "precision",
        "mamba_backend",
        "global_batch_size",
        "clip_start_stride",
        "max_epochs",
        "seed",
    )

    def __init__(
        self,
        *,
        platform: str,
        env: str,
        arm: str,
        repo_dir: Path,
        seed: int = 42,
        dataset_mode: str | None = None,
        total_transitions: int | None = None,
        train_from_scratch: bool = False,
        max_epochs: int | str | None = None,
        train_steps_per_epoch: str | int | None = "all",
        val_steps_per_epoch: str | int | None = "all",
        clip_start_stride: int | str | None = None,
        global_batch_size: int = 128,
        skip_training: bool = False,
        mode: str = "full",
        resume_mode: str = "fresh",
        resume_every_n_minutes: float = 15.0,
        resume_every_n_steps: int = 500,
        max_session_minutes: float | None = None,
        max_session_epochs: int | None = None,
        session_xray_episodes: int = 16,
        session_eval_tasks: int = 2,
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
        kaggle_input_root: Path | None = None,
        use_wandb: bool = False,
        work_root: Path | None = None,
        project_out_dir: Path | None = None,
        extra_eval_overrides: tuple[str, ...] | list[str] = (),
        eval_tag_suffix: str = "",
        hf_ckpt_repo: str | None = None,
        hf_ckpt_subdir: str | None = None,
    ) -> None:
        if platform not in ("colab", "kaggle"):
            raise ValueError(f"Unsupported platform={platform!r}; expected 'colab' or 'kaggle'.")
        if env not in ARM_SPECS:
            raise ValueError(f"Unsupported env={env!r}; expected one of {list(ARM_SPECS)}.")
        if arm not in ARM_SPECS[env]:
            raise ValueError(f"Unknown arm={arm!r} for env={env!r}.")
        if mode not in ("full", "train", "eval"):
            raise ValueError(f"Unsupported mode={mode!r}; expected 'full', 'train', or 'eval'.")
        resume_mode_norm = str(resume_mode).strip().lower()
        if resume_mode_norm not in ("fresh", "require"):
            raise ValueError(
                f"Unsupported RESUME_MODE={resume_mode!r}; expected 'fresh' or 'require' (auto is disabled)."
            )

        self.platform = platform
        self.env = env
        self.arm = arm
        self.mode = mode
        self.spec = ARM_SPECS[env][arm]
        if self.mode == "train" and self.spec.arm_kind == "eval_only_arm5":
            raise ValueError(
                f"Arm {arm!r} is eval-only and cannot be run in mode='train'; use the eval notebook instead."
            )
        self.repo_dir = Path(repo_dir)
        self.venv_py = self.repo_dir / ".venv" / "bin" / "python"
        self.seed = int(seed)
        self.resume_mode = resume_mode_norm
        self.resume_every_n_minutes = float(resume_every_n_minutes)
        self.resume_every_n_steps = int(resume_every_n_steps)
        self.max_session_minutes = (
            None
            if max_session_minutes is None or float(max_session_minutes) <= 0
            else float(max_session_minutes)
        )
        self.max_session_epochs = (
            None
            if max_session_epochs is None or int(max_session_epochs) <= 0
            else int(max_session_epochs)
        )
        self.session_xray_episodes = max(0, int(session_xray_episodes or 0))
        self.session_eval_tasks = max(0, int(session_eval_tasks or 0))
        self._validated_resume: dict | None = None

        if env == "pusht":
            self.dataset_mode = dataset_mode or "pusht_full"
            if self.dataset_mode not in ("pusht_full", "pusht10k", "pusht5k"):
                raise ValueError(
                    f"Invalid DATASET_MODE={self.dataset_mode!r}; expected 'pusht_full', 'pusht10k', or 'pusht5k'."
                )
            self.val_h5_name = "pusht_expert_val.h5"
        elif env == "fourroom":
            self.dataset_mode = dataset_mode or "fourroom_full"
            if self.dataset_mode not in ("fourroom_full", "fourroom_mini"):
                raise ValueError(
                    f"Invalid DATASET_MODE={self.dataset_mode!r}; expected 'fourroom_full' or 'fourroom_mini'."
                )
            self.val_h5_name = "fourroom_tp35_d1_val.h5"
        elif env == "ant":
            self.dataset_mode = dataset_mode or "ant_full"
            if self.dataset_mode not in ("ant_full", "ant_mini"):
                raise ValueError(
                    f"Invalid DATASET_MODE={self.dataset_mode!r}; expected 'ant_full' or 'ant_mini'."
                )
            self.val_h5_name = "visual_antmaze_medium_stitch_val.h5"
        else:
            self.dataset_mode = dataset_mode or "cube_full"
            if self.dataset_mode not in ("cube_full", "cube_mini"):
                raise ValueError(
                    f"Invalid DATASET_MODE={self.dataset_mode!r}; expected 'cube_full' or 'cube_mini'."
                )
            self.val_h5_name = "cube_single_expert_val.h5"

        is_mini_mode = (
            (self.env == "fourroom" and self.dataset_mode == "fourroom_mini")
            or (self.env == "ant" and self.dataset_mode == "ant_mini")
            or (self.env == "cube" and self.dataset_mode == "cube_mini")
        )
        if total_transitions is not None:
            if int(total_transitions) <= 0:
                raise ValueError(f"total_transitions must be positive, got {total_transitions!r}")
            self.total_transitions: int | None = int(total_transitions)
            self._custom_total_transitions = not (
                is_mini_mode and self.total_transitions == self.FOURROOM_MINI_TRANSITIONS
            )
        elif is_mini_mode:
            self.total_transitions = self.FOURROOM_MINI_TRANSITIONS
            self._custom_total_transitions = False
        else:
            self.total_transitions = None
            self._custom_total_transitions = False

        self.train_from_scratch = bool(train_from_scratch)
        raw_kag_in = None if resume_from_kaggle_input is None else str(resume_from_kaggle_input).strip()
        self.resume_from_kaggle_input = (
            None if (not raw_kag_in or raw_kag_in.lower() in ("none", "auto")) else raw_kag_in
        )
        self.kaggle_input_root = (
            Path(kaggle_input_root) if kaggle_input_root is not None else Path("/kaggle/input")
        )
        self._resolved_kaggle_input: Path | None = None
        has_attached_custom_1a = False
        if (
            self.platform == "kaggle"
            and self.mode == "eval"
            and self.spec.arm_kind == "official_1a"
            and not self.train_from_scratch
            and not self.resume_from_kaggle_input
        ):
            custom_1a_prefix = "fourroommini" if self.dataset_mode == "fourroom_mini" else "fourroom"
            custom_1a_name = f"{custom_1a_prefix}_{self.arm}"
            has_attached_custom_1a = bool(
                self._discover_kaggle_input_dirs(kind="eval", model_name=custom_1a_name)
            )
        self.is_official_1a = (
            self.spec.arm_kind == "official_1a"
            and not self.train_from_scratch
            and not (self.mode == "eval" and (bool(self.resume_from_kaggle_input) or has_attached_custom_1a))
        )
        if self.is_official_1a and self.seed not in (42, 43, 44):
            raise ValueError(
                f"Official H-JEPA checkpoints exist for seeds (42, 43, 44), got SEED={self.seed}."
            )

        self.max_epochs = int(
            self.spec.default_epochs
            if (max_epochs is None or str(max_epochs).strip().lower() == "auto")
            else max_epochs
        )
        self.train_step_limit = parse_step_limit(train_steps_per_epoch, "TRAIN_STEPS_PER_EPOCH")
        self.val_step_limit = parse_step_limit(val_steps_per_epoch, "VAL_STEPS_PER_EPOCH")
        self.clip_start_stride = int(
            (3 if self.spec.is_varclip_or_nadi else 1)
            if (clip_start_stride is None or str(clip_start_stride).strip().lower() == "auto")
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
        self.use_wandb = bool(use_wandb)
        self.cell_timings: list[tuple[str, float]] = []

        # Resolve platform storage layout
        if platform == "colab":
            drive_root = Path("/content/drive/MyDrive")
            is_colab_runtime = Path("/content").exists()
            if project_out_dir is None and is_colab_runtime and not drive_root.exists():
                raise RuntimeError(
                    "Google Drive is not mounted at /content/drive/MyDrive! "
                    "Run Cell 1 to mount Google Drive before continuing so checkpoints persist across sessions."
                )
            self.work_root = (
                Path(work_root)
                if work_root is not None
                else (Path("/content") if is_colab_runtime else Path.cwd() / "_colab_local")
            )
            self.project_out_dir = (
                Path(project_out_dir)
                if project_out_dir is not None
                else (
                    drive_root / self.drive_output_subdir
                    if drive_root.exists()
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
                if self.dataset_mode == "pusht5k":
                    prefix = "pusht5k"
                elif self.dataset_mode == "pusht10k":
                    prefix = "pusht10k"
                else:
                    prefix = "pushtfull"
            elif self.env == "fourroom":
                prefix = "fourroommini" if self.dataset_mode == "fourroom_mini" else "fourroom"
            elif self.env == "ant":
                prefix = "antmini" if self.dataset_mode == "ant_mini" else "ant"
            else:
                prefix = "cubemini" if self.dataset_mode == "cube_mini" else "cube"
            base_name = f"{prefix}_{ckpt_arm}"
            if self._custom_total_transitions and self.total_transitions is not None:
                base_name = f"{base_name}_n{self.total_transitions}"
            # Auto-isolate partial step-capped tests (e.g. TRAIN_STEPS_PER_EPOCH=100) so they never
            # overwrite or leave a partial lightning_resume/last.ckpt in your full-run directory.
            if self.spec.arm_kind != "eval_only_arm5" and self.train_step_limit is not None:
                base_name = f"{base_name}_s{self.train_step_limit}"
            self.model_name = base_name
            self.skip_training = bool(
                skip_training or self.mode == "eval" or self.spec.arm_kind == "eval_only_arm5"
            )

        self.run_dir = self.ckpt_store / self.env / self.model_name / f"seed{self.seed}"
        self.hf_ckpt_repo = str(hf_ckpt_repo).strip() or None if hf_ckpt_repo else None
        self.hf_ckpt_subdir = str(hf_ckpt_subdir).strip("/") or None if hf_ckpt_subdir else None
        if self.hf_ckpt_repo and not self.skip_training:
            raise ValueError(
                "hf_ckpt_repo is for eval-only runs (set SKIP_TRAINING=True or mode='eval')."
            )

        self.eval_overrides = list(self.spec.eval_overrides)
        if self.threshold_multiplier != 1.0 and self.spec.is_nadi:
            self.eval_overrides.extend(
                [
                    f"nadi_plan.threshold_multiplier={self.threshold_multiplier}",
                    f"nadi_plan.eval_calibration_dataset={self.data_dir / self.val_h5_name}",
                ]
            )
        if extra_eval_overrides:
            self.eval_overrides.extend(str(o) for o in extra_eval_overrides if str(o).strip())
        self.eval_tag_suffix = str(eval_tag_suffix or "").strip().strip("_")

        print(f"=== {self.spec.title} ===")
        print(
            f"platform={self.platform} | mode={self.mode} | env={self.env} | arm={self.arm} | "
            f"dataset_mode={self.dataset_mode} | seed={self.seed}"
        )
        print(
            f"train_cfg={self.spec.train_cfg} | eval_cfg={self.spec.eval_cfg} | "
            f"skip_training={self.skip_training} | official_1a={self.is_official_1a} | "
            f"resume_mode={self.resume_mode}"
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
                env_extra = "env" if self.env in ("ant", "cube") else "pusht"
                _run(
                    ["uv", "sync", "--python", "3.11", "--extra", "train", "--extra", env_extra, "--group", "dev"],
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

    def _probe_runtime_hardware(self) -> dict:
        """Query GPU name, count, resolved precision, and resolved mamba backend via `.venv`."""
        script = "\n".join(
            [
                "import json, sys, torch",
                f"sys.path.insert(0, {str(self.repo_dir / 'h_jepa')!r})",
                f"prec = {self.precision!r}",
                "if prec.lower() == 'auto':",
                "    if not torch.cuda.is_available():",
                "        prec = '32-true'",
                "    else:",
                "        maj, _ = torch.cuda.get_device_capability(0)",
                "        prec = 'bf16-mixed' if (maj >= 8 and torch.cuda.is_bf16_supported(including_emulation=False)) else '16-mixed'",
                f"is_nadi = {bool(self.spec.is_nadi)!r}",
                "if is_nadi:",
                "    from models.mamba2_wrapper import resolve_mamba_backend",
                f"    mb = resolve_mamba_backend({self.mamba_backend!r})",
                "else:",
                "    mb = 'none'",
                "n = torch.cuda.device_count() if torch.cuda.is_available() else 0",
                "name = str(torch.cuda.get_device_name(0)) if n > 0 else 'cpu'",
                "print(json.dumps({'gpu_name': name, 'gpu_count': n, 'precision': prec, 'mamba_backend': mb}))",
            ]
        )
        out = subprocess.check_output([str(self.venv_py), "-c", script], text=True).strip()
        return json.loads(out.splitlines()[-1])

    def _iter_kaggle_input_roots(self, max_depth: int = 3) -> list[Path]:
        """Return bounded candidate mount roots under `/kaggle/input` (depth 1..3).

        Covers both classic `/kaggle/input/<slug>` and newer `/kaggle/input/notebooks/<user>/<slug>`
        / `/kaggle/input/datasets/<user>/<slug>` layouts without walking inside large datasets.
        """
        root = self.kaggle_input_root
        if not root.is_dir():
            return []
        skip_names = {"ckpts", "lightning_resume", "session_diagnostics", "spt", "lightning_logs", "logs"}
        bases: list[Path] = []
        queue: list[tuple[Path, int]] = [(root, 0)]
        while queue:
            cur, depth = queue.pop(0)
            if depth > 0:
                bases.append(cur)
            if depth >= max_depth:
                continue
            try:
                children = sorted(p for p in cur.iterdir() if p.is_dir() and not p.name.startswith("."))
            except OSError:
                continue
            for child in children:
                if child.name in skip_names:
                    continue
                queue.append((child, depth + 1))
        return bases

    def _has_run_artifacts(self, directory: Path, *, kind: str) -> bool:
        if not directory.is_dir():
            return False
        has_last = (directory / "lightning_resume" / "last.ckpt").is_file()
        has_fp = (directory / "resume_fingerprint.json").is_file()
        has_final = bool(self._final_ckpt_candidates(directory))
        if kind == "eval":
            return has_final or has_last
        return has_last or has_fp or has_final

    def _discover_kaggle_input_dirs(
        self,
        *,
        kind: str,
        model_name: str | None = None,
        allow_step_capped_fallback: bool | None = None,
    ) -> list[Path]:
        """Auto-discover matching run directories under `self.kaggle_input_root`."""
        target_model = self.model_name if model_name is None else model_name
        rel_seed = Path(self.env) / target_model / f"seed{self.seed}"
        if allow_step_capped_fallback is None:
            allow_step_capped_fallback = kind == "eval"

        bases = self._iter_kaggle_input_roots(max_depth=3)
        exact: list[Path] = []
        seen: set[Path] = set()
        for base in bases:
            for candidate in (base / "ckpts" / rel_seed, base / rel_seed):
                if self._has_run_artifacts(candidate, kind=kind):
                    resolved = candidate.resolve()
                    if resolved not in seen:
                        seen.add(resolved)
                        exact.append(candidate)
        if exact or not allow_step_capped_fallback:
            return exact

        # Eval fallback: allow discovering a step-capped smoke-test run (e.g. fourroom_6_nadijepa_l2_s50/seed42)
        smoke_pat = re.compile(rf"^{re.escape(target_model)}_s\d+$")
        smoke_matches: list[Path] = []
        for base in bases:
            for env_dir in (base / "ckpts" / self.env, base / self.env):
                if not env_dir.is_dir():
                    continue
                try:
                    model_dirs = sorted(p for p in env_dir.iterdir() if p.is_dir() and smoke_pat.match(p.name))
                except OSError:
                    continue
                for mdir in model_dirs:
                    candidate = mdir / f"seed{self.seed}"
                    if self._has_run_artifacts(candidate, kind=kind):
                        resolved = candidate.resolve()
                        if resolved not in seen:
                            seen.add(resolved)
                            smoke_matches.append(candidate)
        return smoke_matches

    def _resolve_kaggle_input_dir(self, *, kind: str = "resume") -> Path | None:
        if self.resume_from_kaggle_input:
            src = Path(self.resume_from_kaggle_input)
            if not src.exists():
                raise FileNotFoundError(
                    f"RESUME_FROM_KAGGLE_INPUT path does not exist: {src}. "
                    "Attach your previous Kaggle notebook output under 'Add Input' and verify the path."
                )
            rel_seed = Path(self.env) / self.model_name / f"seed{self.seed}"
            for candidate in (src / "ckpts" / rel_seed, src / rel_seed, src):
                if candidate.is_dir():
                    if candidate != src or self._has_run_artifacts(candidate, kind=kind):
                        return candidate
            if kind == "eval":
                smoke_pat = re.compile(rf"^{re.escape(self.model_name)}_s\d+$")
                smoke_matches: list[Path] = []
                for env_dir in (src / "ckpts" / self.env, src / self.env):
                    if not env_dir.is_dir():
                        continue
                    for mdir in sorted(p for p in env_dir.iterdir() if p.is_dir() and smoke_pat.match(p.name)):
                        cand = mdir / f"seed{self.seed}"
                        if self._has_run_artifacts(cand, kind=kind):
                            smoke_matches.append(cand)
                if len(smoke_matches) == 1:
                    return smoke_matches[0]
            return src

        matches = self._discover_kaggle_input_dirs(kind=kind)
        if not matches:
            return None
        if len(matches) > 1:
            listed = "\n".join(f"  - {m}" for m in matches)
            raise RuntimeError(
                f"[RESUME VALIDATION FAILED] Multiple matching Kaggle input checkpoints found under "
                f"{self.kaggle_input_root} for {self.env}/{self.model_name}/seed{self.seed}:\n"
                f"{listed}\n"
                "Attach only a single previous notebook output under Kaggle 'Add Input' (detach older versions)."
            )
        return matches[0]

    def _read_train_status(self, directory: Path | None = None) -> dict | None:
        base = self.run_dir if directory is None else Path(directory)
        p = base / "train_status.json"
        if not p.is_file():
            return None
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return None

    def _final_ckpt_candidates(self, directory: Path | None = None) -> list[Path]:
        base = self.run_dir if directory is None else Path(directory)
        if not base.is_dir():
            return []
        return sorted(p for p in base.glob("*_object.ckpt") if "_epoch_" not in p.name)

    def _is_training_completed(self, directory: Path | None = None) -> bool:
        base = self.run_dir if directory is None else Path(directory)
        if not self._final_ckpt_candidates(base):
            return False
        st = self._read_train_status(base)
        if st is not None:
            return st.get("status") == "completed" and int(st.get("max_epochs", self.max_epochs)) == self.max_epochs
        # Fallback if final *_object.ckpt exists without train_status.json (e.g. legacy/official ckpt)
        return not (base / "lightning_resume" / "last.ckpt").is_file()

    def is_training_paused(self) -> bool:
        if self.skip_training:
            return False
        st = self._read_train_status(self.run_dir)
        return bool(
            st is not None
            and st.get("status") == "paused"
            and not self._final_ckpt_candidates(self.run_dir)
        )

    def _compare_fingerprints(self, saved_fp: dict, current_fp: dict, source_dir: Path) -> None:
        mismatches: list[str] = []
        for key in self.LOCKED_FINGERPRINT_KEYS:
            if key not in saved_fp:
                continue
            if saved_fp[key] != current_fp.get(key):
                mismatches.append(f"  - {key}: expected={saved_fp[key]!r}, current={current_fp.get(key)!r}")
        if not mismatches:
            return
        hints: list[str] = []
        hw_keys = ("gpu_name", "gpu_count", "precision", "mamba_backend")
        if any(saved_fp.get(k) != current_fp.get(k) for k in hw_keys if k in saved_fp):
            hints.append(
                f"Mixing GPUs/precisions on resume is disabled. Reconnect to "
                f"{saved_fp.get('gpu_name', '?')} ({saved_fp.get('gpu_count', '?')} device(s), "
                f"precision={saved_fp.get('precision', '?')}) to resume this run."
            )
        if "max_epochs" in saved_fp and saved_fp.get("max_epochs") != current_fp.get("max_epochs"):
            hints.append(
                f"Keep MAX_EPOCHS fixed to {saved_fp['max_epochs']} to preserve the cosine LR schedule; "
                "use MAX_SESSION_EPOCHS or MAX_SESSION_MINUTES to control per-session length."
            )
        hint_block = ("\n" + "\n".join(hints)) if hints else ""
        raise RuntimeError(
            f"[RESUME VALIDATION FAILED] Resume fingerprint mismatch in {source_dir}!\n"
            + "\n".join(mismatches)
            + hint_block
        )

    def validate_resume_state(self, *, hardware_info: dict | None = None) -> dict:
        """Fail-loud validation of checkpoint directory, RESUME_MODE, and exact GPU/schedule fingerprint."""
        with self.cell_timer("Validate Resume & Hardware Lock"):
            result = self._validate_resume_state_impl(hardware_info=hardware_info)
            self._validated_resume = result
            return result

    def _resolved_hf_ckpt_subdir(self) -> str:
        if self.hf_ckpt_subdir:
            return self.hf_ckpt_subdir
        ckpt_arm = "6_nadijepa_l2" if self.spec.arm_kind == "eval_only_arm5" else self.arm
        return f"{self.dataset_mode}/{ckpt_arm}/seed{self.seed}"

    def _validate_resume_state_impl(self, *, hardware_info: dict | None = None) -> dict:
        if self.skip_training:
            if self.is_official_1a:
                print("[RESUME VALIDATION] Official pretrained H-JEPA checkpoint will be downloaded.")
                return {"action": "eval_official"}
            if self.hf_ckpt_repo:
                local_ckpts = self._final_ckpt_candidates(self.run_dir)
                if local_ckpts:
                    print(f"[RESUME VALIDATION PASSED] Cached HF eval checkpoint verified: {local_ckpts[-1]}")
                    return {"action": "eval_local", "source_dir": str(self.run_dir), "ckpt": str(local_ckpts[-1])}
                subdir = self._resolved_hf_ckpt_subdir()
                print(
                    f"[RESUME VALIDATION] Checkpoint will be downloaded from Hugging Face: "
                    f"{self.hf_ckpt_repo}/{subdir}/{self.model_name}_object.ckpt"
                )
                return {"action": "eval_hf", "repo_id": self.hf_ckpt_repo, "subdir": subdir}
            if self.platform == "kaggle":
                local_ckpts = self._final_ckpt_candidates(self.run_dir)
                if local_ckpts and not self.resume_from_kaggle_input:
                    check_dir = self.run_dir
                    discovered = None
                else:
                    discovered = self._resolve_kaggle_input_dir(kind="eval")
                    check_dir = discovered if discovered is not None else self.run_dir
                ckpts = self._final_ckpt_candidates(check_dir)
                if not ckpts:
                    if discovered is None:
                        raise RuntimeError(
                            f"[RESUME VALIDATION FAILED] No final *_object.ckpt found in {self.run_dir} "
                            f"or under {self.kaggle_input_root} (expected ckpts/{self.env}/{self.model_name}/seed{self.seed})! "
                            "Attach your completed Kaggle training notebook output under 'Add Input'."
                        )
                    raise RuntimeError(
                        f"[RESUME VALIDATION FAILED] No final *_object.ckpt found in {check_dir}! "
                        "Make sure your attached Kaggle training notebook completed training (status='completed')."
                    )
                self._resolved_kaggle_input = check_dir
                print(f"[RESUME VALIDATION PASSED] Eval checkpoint verified: {ckpts[-1]}")
                return {"action": "eval_restore", "source_dir": str(check_dir), "ckpt": str(ckpts[-1])}
            # Colab SKIP_TRAINING=True or eval_only_arm5
            ckpts = self._final_ckpt_candidates(self.run_dir)
            if not ckpts:
                raise RuntimeError(
                    f"[RESUME VALIDATION FAILED] No final *_object.ckpt found in {self.run_dir}! "
                    + (
                        "For Arm 5 (every_step_replan), train Arm 6 ('6_nadijepa_l2') first."
                        if self.spec.arm_kind == "eval_only_arm5"
                        else "Train the model first or set SKIP_TRAINING=False."
                    )
                )
            print(f"[RESUME VALIDATION PASSED] Eval checkpoint verified: {ckpts[-1]}")
            return {"action": "eval_local", "source_dir": str(self.run_dir), "ckpt": str(ckpts[-1])}

        # Training mode: strict RESUME_MODE in ("fresh", "require")
        local_last = self.run_dir / "lightning_resume" / "last.ckpt"
        local_finals = self._final_ckpt_candidates(self.run_dir)

        if self.resume_mode == "fresh":
            if self.platform == "kaggle":
                if self.resume_from_kaggle_input:
                    raise RuntimeError(
                        "[RESUME VALIDATION FAILED] RESUME_MODE='fresh' cannot be used with RESUME_FROM_KAGGLE_INPUT! "
                        "Set RESUME_MODE='require' to resume from Kaggle input, or set RESUME_FROM_KAGGLE_INPUT=None."
                    )
                attached = self._discover_kaggle_input_dirs(kind="resume")
                if attached:
                    listed = ", ".join(str(p) for p in attached)
                    raise RuntimeError(
                        f"[RESUME VALIDATION FAILED] RESUME_MODE='fresh', but an attached Kaggle input already "
                        f"contains a checkpoint for this run: {listed}. "
                        "Set RESUME_MODE='require' to continue training, or detach the previous notebook under Kaggle 'Add Input' to start fresh."
                    )
            existing = ([local_last] if local_last.is_file() else []) + local_finals
            if existing:
                rel_list = [str(p.relative_to(self.run_dir)) for p in existing]
                raise RuntimeError(
                    f"[RESUME VALIDATION FAILED] RESUME_MODE='fresh', but existing checkpoint(s) already "
                    f"exist in {self.run_dir}: {rel_list}. Refusing to overwrite prior training progress! "
                    "Set RESUME_MODE='require' to continue training, or delete that directory to start over."
                )
            print(f"🆕 [RESUME VALIDATION PASSED] RESUME_MODE='fresh' | Clean RUN_DIR={self.run_dir}")
            return {"action": "fresh", "run_dir": str(self.run_dir)}

        # RESUME_MODE == "require"
        if self.platform == "kaggle":
            if local_last.is_file() and not self.resume_from_kaggle_input:
                check_dir = self.run_dir
            else:
                discovered = self._resolve_kaggle_input_dir(kind="resume")
                if discovered is not None:
                    check_dir = discovered
                else:
                    raise RuntimeError(
                        f"[RESUME VALIDATION FAILED] RESUME_MODE='require' on Kaggle could not find a prior "
                        f"checkpoint under {self.kaggle_input_root} for ckpts/{self.env}/{self.model_name}/seed{self.seed}! "
                        "Attach your previous training notebook's output under Kaggle 'Add Input' "
                        "(containing lightning_resume/last.ckpt and resume_fingerprint.json)."
                    )
            self._resolved_kaggle_input = check_dir
        else:
            check_dir = self.run_dir

        last_ckpt = check_dir / "lightning_resume" / "last.ckpt"
        fp_path = check_dir / "resume_fingerprint.json"
        if not last_ckpt.is_file():
            raise RuntimeError(
                f"[RESUME VALIDATION FAILED] RESUME_MODE='require', but no resume checkpoint was found at "
                f"{last_ckpt}! Double-check DRIVE_OUTPUT_SUBDIR, DATASET_MODE, SEED, and notebook arm "
                "(or RESUME_FROM_KAGGLE_INPUT on Kaggle)."
            )
        if not fp_path.is_file():
            raise RuntimeError(
                f"[RESUME VALIDATION FAILED] RESUME_MODE='require', but {fp_path} is missing! "
                "Refusing to assume GPU/schedule compatibility without a locked fingerprint."
            )

        saved_fp = json.loads(fp_path.read_text(encoding="utf-8"))
        hw = hardware_info if hardware_info is not None else self._probe_runtime_hardware()
        current_fp = {
            "gpu_name": hw["gpu_name"],
            "gpu_count": int(hw["gpu_count"]),
            "precision": str(hw["precision"]),
            "mamba_backend": str(hw["mamba_backend"]),
            "global_batch_size": int(self.global_batch_size),
            "clip_start_stride": int(self.clip_start_stride),
            "max_epochs": int(self.max_epochs),
            "seed": int(self.seed),
        }
        self._compare_fingerprints(saved_fp, current_fp, check_dir)

        status_data = self._read_train_status(check_dir)
        already_completed = self._is_training_completed(check_dir)
        epoch_ckpts = sorted(p.name for p in check_dir.glob("*_epoch_*_object.ckpt"))
        size_mb = last_ckpt.stat().st_size / (1024 * 1024)
        print("=" * 68)
        print("🔄 [RESUME VALIDATION PASSED] RESUME_MODE='require'")
        print(f"  Source Dir  : {check_dir}")
        print(f"  Resume Ckpt : {last_ckpt.name} ({size_mb:.1f} MiB)")
        print(
            f"  Locked GPU  : {saved_fp['gpu_name']} "
            f"({saved_fp['gpu_count']} device(s), precision={saved_fp['precision']}, "
            f"mamba={saved_fp['mamba_backend']})"
        )
        if status_data:
            print(
                f"  Last Status : {status_data.get('status')} | "
                f"epoch={status_data.get('epoch')}/{status_data.get('max_epochs')} | "
                f"global_step={status_data.get('global_step')} | "
                f"updated={status_data.get('updated_utc')}"
            )
        if epoch_ckpts:
            print(f"  Epoch Ckpts : {epoch_ckpts}")
        if already_completed:
            print("  -> Training ALREADY COMPLETED! download_data() will skip training HDF5 & jump to Eval.")
        print("=" * 68)
        return {
            "action": "completed" if already_completed else "resume",
            "source_dir": str(check_dir),
            "fingerprint": saved_fp,
            "status": status_data,
        }

    def restore_kaggle_input(self) -> list[str]:
        """Copy checkpoints, resume state, and prior diagnostics from the attached Kaggle input into `RUN_DIR`."""
        with self.cell_timer("Restore Kaggle Input"):
            if self.platform != "kaggle":
                print("Non-Kaggle platform -> skipping Kaggle input restore.")
                return []
            if self.skip_training and self.is_official_1a:
                print("Official pretrained checkpoint mode -> skipping Kaggle input restore.")
                return []
            if self.skip_training and self.hf_ckpt_repo:
                print("Hugging Face checkpoint mode -> skipping Kaggle input restore.")
                return []
            if not self.skip_training and self.resume_mode == "fresh":
                print("RESUME_MODE='fresh' -> skipping Kaggle input restore.")
                return []
            kind = "eval" if self.skip_training else "resume"
            src = (
                self._resolved_kaggle_input
                if self._resolved_kaggle_input is not None
                else self._resolve_kaggle_input_dir(kind=kind)
            )
            if src is None:
                print("No attached Kaggle input found -> skipping Kaggle input restore.")
                return []
            if src.resolve() == self.run_dir.resolve():
                print(f"Kaggle input already at {self.run_dir} -> nothing to copy.")
                return []
            self.run_dir.mkdir(parents=True, exist_ok=True)
            copied: list[str] = []
            # Top-level run artifacts (checkpoints, config, normalizer, fingerprint, status)
            for item in sorted(src.iterdir()):
                if not item.is_file():
                    continue
                dst = self.run_dir / item.name
                if not dst.exists():
                    shutil.copy2(item, dst)
                    copied.append(item.name)
            # Full lightning_resume/last.ckpt for multi-session training
            src_resume = src / "lightning_resume" / "last.ckpt"
            if src_resume.is_file():
                dst_resume = self.run_dir / "lightning_resume" / "last.ckpt"
                dst_resume.parent.mkdir(parents=True, exist_ok=True)
                if not dst_resume.exists():
                    shutil.copy2(src_resume, dst_resume)
                    copied.append("lightning_resume/last.ckpt")
            # Prior lightweight session diagnostics
            src_diag = src / "session_diagnostics"
            if src_diag.is_dir():
                for p in sorted(src_diag.rglob("*")):
                    if not p.is_file():
                        continue
                    rel = p.relative_to(src)
                    dst = self.run_dir / rel
                    if not dst.exists():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(p, dst)
                        copied.append(rel.as_posix())
            print(f"Restored Kaggle input artifacts from {src} -> {self.run_dir}: {copied}")
            return copied

    def _copy_kaggle_input_artifacts(self) -> list[str]:
        return self.restore_kaggle_input()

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

            already_done = bool(
                self._validated_resume is not None
                and self._validated_resume.get("action") == "completed"
            )
            skip_train_h5 = bool(self.skip_training or already_done)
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
            elif self.hf_ckpt_repo:
                dl_cmd.extend(
                    [
                        "--hf-ckpt-repo",
                        self.hf_ckpt_repo,
                        "--hf-ckpt-subdir",
                        self._resolved_hf_ckpt_subdir(),
                        "--hf-model-name",
                        self.model_name,
                    ]
                )
            if skip_train_h5:
                dl_cmd.append("--skip-train-h5")
            _run(dl_cmd, cwd=self.repo_dir)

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

        gc_key = (
            "level1.encoder.pixel_encoder.encoder.grad_checkpointing"
            if self.env == "ant"
            else "level1.encoder.grad_checkpointing"
        )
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
            f"{gc_key}={self.grad_checkpointing}",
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

        if self.total_transitions is not None:
            key = "data.dataset.total_transitions" if self.env == "fourroom" else "+data.dataset.total_transitions"
            cmd.append(f"{key}={self.total_transitions}")

        if self.spec.is_nadi:
            cmd.append(f"nadijepa.mamba_backend={self.mamba_backend}")

        cmd.append(f"resume_mode={self.resume_mode}")
        cmd.append(f"resume_every_n_steps={self.resume_every_n_steps}")
        cmd.append(f"resume_every_n_minutes={self.resume_every_n_minutes}")
        if self.max_session_minutes is not None:
            cmd.append(f"max_session_minutes={self.max_session_minutes}")
        if self.max_session_epochs is not None:
            cmd.append(f"max_session_epochs={self.max_session_epochs}")

        if self.train_step_limit is not None:
            cmd.append(f"+trainer.limit_train_batches={self.train_step_limit}")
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

            if self.resume_mode == "require" and self._is_training_completed(self.run_dir):
                ckpts = self._final_ckpt_candidates(self.run_dir)
                print(
                    f"✅ Training already completed for {self.run_dir} "
                    f"(final checkpoint: {ckpts[-1].name}) -> skipping directly to Eval."
                )
                return

            n_gpus = self.gpu_count()
            cmd, env = self.build_train_command(n_gpus)
            log_path = self.log_dir / "train.log"
            session_ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")

            print("Launching training subprocess ->", log_path)
            print("Command:", " ".join(cmd))

            seen_lines = 0
            last_printed_val_epoch = -1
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
                    sdata, summary_metrics = parse_training_summary_json(self.run_dir, since_ts=t0)
                    latest_csv, epoch_rows = parse_training_metrics_csv(self.run_dir, since_ts=t0)
                    live_metrics = {**latest_csv, **summary_metrics}
                    status = f"[{fmt_duration(elapsed_s)}] running..."
                    if sdata:
                        status += f" step={sdata.get('step')} epoch={sdata.get('epoch')}"
                    status += format_live_metrics_snippet(live_metrics)
                    status += _gpu_mem_status()
                    if self.platform == "colab":
                        status += _host_mem_status()
                    lines = log_path.read_text(errors="replace").splitlines()
                    new_lines = _filter_tcpstore_noise(lines[seen_lines:])
                    seen_lines = len(lines)
                    print(status)
                    for line in new_lines[-5:]:
                        print("  |", line)
                    val_epochs = [
                        int(r["epoch"])
                        for r in epoch_rows
                        if any(k.startswith("validate/") for k in r)
                    ]
                    if val_epochs and val_epochs[-1] > last_printed_val_epoch:
                        last_printed_val_epoch = val_epochs[-1]
                        table = format_epoch_summary_table(epoch_rows)
                        if table:
                            print(table)

                rc = proc.returncode

            elapsed_total = time.time() - t0
            if fraction_train_times is not None:
                fraction_train_times[self.model_name] = elapsed_total
            print(f"Training exited with code {rc} in {fmt_duration(elapsed_total)}.")

            try:
                if self.run_dir.exists():
                    if log_path.resolve() != (self.run_dir / log_path.name).resolve():
                        shutil.copy2(log_path, self.run_dir / log_path.name)
                    hist_dir = self.run_dir / "logs"
                    hist_dir.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(log_path, hist_dir / f"train_session_{session_ts}.log")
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

            _, final_epoch_rows = parse_training_metrics_csv(self.run_dir, since_ts=t0)
            final_table = format_epoch_summary_table(final_epoch_rows)
            if final_table:
                print(final_table)

            st = self._read_train_status(self.run_dir)
            if st and st.get("status") == "paused":
                print("=" * 68)
                print(
                    f"⏸️  TRAINING PAUSED CLEANLY ({st.get('reason')}, boundary={st.get('boundary')}) "
                    f"at epoch {st.get('epoch')}/{st.get('max_epochs')}, global_step={st.get('global_step')}."
                )
                print(f"   Resume checkpoint saved at: {self.run_dir / 'lightning_resume' / 'last.ckpt'}")
                print("   Next session: reconnect to the SAME GPU, set RESUME_MODE = 'require', and Run All.")
                print("=" * 68)
            elif st and st.get("status") == "completed":
                print(
                    f"✅ TRAINING COMPLETED at epoch {st.get('epoch')}/{st.get('max_epochs')} "
                    f"(global_step={st.get('global_step')})."
                )

    def _locate_latest_epoch_ckpt(self) -> tuple[int, Path] | None:
        if not self.run_dir.is_dir():
            return None
        matches: list[tuple[int, Path]] = []
        for p in self.run_dir.glob("*_epoch_*_object.ckpt"):
            m = re.search(r"_epoch_(\d+)_object\.ckpt$", p.name)
            if m:
                matches.append((int(m.group(1)), p))
        if not matches:
            return None
        matches.sort(key=lambda pair: pair[0])
        return matches[-1]

    def _eval_tag(self) -> str:
        eval_tag = "everystep_" if self.spec.arm_kind == "eval_only_arm5" else ""
        if self.threshold_multiplier != 1.0 and self.spec.is_nadi:
            eval_tag += f"r{str(self.threshold_multiplier).replace('.', 'p')}_"
        if getattr(self, "eval_tag_suffix", ""):
            eval_tag += f"{self.eval_tag_suffix}_"
        return eval_tag

    def _run_planning_eval_for_ckpt(
        self,
        *,
        ckpt_path: Path,
        eval_out_dir: Path,
        num_tasks: int,
        log_prefix: str = "eval",
        overrides_override: list[str] | tuple[str, ...] | None = None,
    ) -> Path:
        n_gpus = self.gpu_count()
        num_shards = max(1, min(n_gpus, int(num_tasks))) if n_gpus > 0 else 1
        eval_out_dir.mkdir(parents=True, exist_ok=True)
        active_overrides = (
            list(overrides_override) if overrides_override is not None else list(self.eval_overrides)
        )

        if num_shards == 1:
            log_path = self.log_dir / f"{log_prefix}_shard0.log"
            e_env = os.environ.copy()
            e_env["HJEPA_HOME"] = str(self.data_dir)
            if self.env in ("ant", "cube"):
                e_env.setdefault("MUJOCO_GL", "egl")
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
                f"eval.num_eval={num_tasks}",
                f"output.dir={eval_out_dir}",
                *active_overrides,
            ]
            with open(log_path, "w") as lf:
                proc = subprocess.Popen(
                    e_cmd, cwd=self.repo_dir / "h_jepa", env=e_env, stdout=lf, stderr=subprocess.STDOUT
                )
                while proc.poll() is None:
                    time.sleep(10)
                    done_chunks = len(list((eval_out_dir / "chunks").glob("tasks_*.json")))
                    print(f"Eval progress: {done_chunks}/{num_tasks} chunk(s) completed...")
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
                if self.env in ("ant", "cube"):
                    s_env.setdefault("MUJOCO_GL", "egl")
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
                    f"eval.num_eval={num_tasks}",
                    f"+eval.num_shards={num_shards}",
                    f"+eval.shard_idx={shard_idx}",
                    f"output.dir={eval_out_dir}",
                    *active_overrides,
                ]
                log_path = self.log_dir / f"{log_prefix}_shard{shard_idx}.log"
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
                print(f"Eval progress: {done_chunks}/{num_tasks} chunk(s) completed...")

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
                if self.env in ("ant", "cube"):
                    agg_env.setdefault("MUJOCO_GL", "egl")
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
                        f"eval.num_eval={num_tasks}",
                        f"output.dir={eval_out_dir}",
                        *active_overrides,
                    ],
                    cwd=self.repo_dir / "h_jepa",
                    env=agg_env,
                )

        if (eval_out_dir / "metrics.yaml").exists():
            print(f"\n=== {self.env.upper()} Planning Metrics ({num_tasks} tasks) ===")
            print((eval_out_dir / "metrics.yaml").read_text())
        return eval_out_dir

    def _run_probe_latents_for_ckpt(
        self,
        *,
        ckpt_path: Path,
        xray_out: Path,
        max_episodes: int,
        eval_out_dir: Path | None = None,
    ) -> dict:
        xray_out.parent.mkdir(parents=True, exist_ok=True)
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
            str(max_episodes),
            "--out",
            str(xray_out),
        ]
        if eval_out_dir is not None:
            pc_json = Path(eval_out_dir) / "planning_compute.json"
            if pc_json.exists():
                probe_cmd.extend(["--planning-compute", str(pc_json)])
        _run(probe_cmd, cwd=self.repo_dir)

        xray = json.loads(xray_out.read_text())
        print("\n=== Latent X-Ray Summary ===")
        print("Open-loop rollout mean NMSE:", xray["open_loop_rollout"]["mean_nmse"])
        print("GD Landscape Audit:", json.dumps(xray["gd_landscape_audit"], indent=2))
        print("NadiJEPA Boundaries:", json.dumps(xray["nadijepa_boundaries"], indent=2))
        return xray

    def run_session_diagnostics(self) -> dict | None:
        """Run fast Tier B (2-task eval) + Tier A (Latent X-Ray) health checks after a session."""
        with self.cell_timer("Post-Session Diagnostics (Tier A + Tier B)"):
            if self.skip_training:
                print("skip_training=True -> skipping post-session diagnostics.")
                return None
            if self.session_xray_episodes == 0 and self.session_eval_tasks == 0:
                print("SESSION_XRAY_EPISODES=0 & SESSION_EVAL_TASKS=0 -> skipping post-session diagnostics.")
                return None

            completed = self._is_training_completed(self.run_dir)
            if completed and self.mode == "full":
                print(
                    "✅ Training completed -> full run_eval() & run_xray() run next; "
                    "skipping interim post-session diagnostics."
                )
                return None

            epoch_num: int | None = None
            if completed and self.mode == "train":
                ckpt_path = self.locate_final_ckpt()
                tag = "final"
                st = self._read_train_status(self.run_dir) or {}
                epoch_num = int(st.get("epoch", self.max_epochs))
            else:
                latest_ep = self._locate_latest_epoch_ckpt()
                if latest_ep is None:
                    print(
                        "⏸️  No completed epoch checkpoint (*_epoch_*_object.ckpt) found yet -> "
                        "skipping post-session diagnostics."
                    )
                    return None
                epoch_num, ckpt_path = latest_ep
                tag = f"epoch_{epoch_num}"

            diag_dir = self.run_dir / "session_diagnostics"
            diag_dir.mkdir(parents=True, exist_ok=True)
            mini_eval_dir = (
                diag_dir / f"planning_eval_{tag}_n{self.session_eval_tasks}"
                if self.session_eval_tasks > 0
                else None
            )
            xray_out = (
                diag_dir / f"probe_xray_{tag}.json"
                if self.session_xray_episodes > 0
                else None
            )

            eval_metrics: dict[str, float] = {}
            if mini_eval_dir is not None:
                metrics_yaml = mini_eval_dir / "metrics.yaml"
                if metrics_yaml.is_file():
                    print(f"Reusing cached mini planning eval: {metrics_yaml}")
                else:
                    print(f"[Tier B] Running {self.session_eval_tasks}-task mini planning eval on {ckpt_path.name}...")
                    self._run_planning_eval_for_ckpt(
                        ckpt_path=ckpt_path,
                        eval_out_dir=mini_eval_dir,
                        num_tasks=self.session_eval_tasks,
                        log_prefix=f"diag_{tag}",
                    )
                eval_metrics = _parse_simple_yaml_scalars(metrics_yaml)

            xray_data: dict | None = None
            if xray_out is not None:
                if xray_out.is_file():
                    print(f"Reusing cached Latent X-Ray: {xray_out}")
                    xray_data = json.loads(xray_out.read_text(encoding="utf-8"))
                else:
                    print(
                        f"[Tier A] Running {self.session_xray_episodes}-episode Latent X-Ray on {ckpt_path.name}..."
                    )
                    xray_data = self._run_probe_latents_for_ckpt(
                        ckpt_path=ckpt_path,
                        xray_out=xray_out,
                        max_episodes=self.session_xray_episodes,
                        eval_out_dir=mini_eval_dir,
                    )

            latest_csv, _ = parse_training_metrics_csv(self.run_dir)
            checks = evaluate_diagnostic_health(
                xray_data, eval_metrics, latest_csv, epoch=epoch_num
            )
            print("\n" + "=" * 68)
            print(f"=== Session Diagnostic Health Report ({tag}: {ckpt_path.name}) ===")
            for level, name, detail in checks:
                icon = "✅" if level == "OK" else "⚠️ "
                print(f"  {icon} [{level:<7s}] {name:<22s} {detail}")
            if not checks:
                print("  (no diagnostic metrics recorded)")
            print("=" * 68)
            return {
                "tag": tag,
                "ckpt": str(ckpt_path),
                "eval_dir": str(mini_eval_dir) if mini_eval_dir else None,
                "xray_path": str(xray_out) if xray_out else None,
                "health_checks": checks,
            }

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

    def _detected_gpu_name(self) -> str:
        try:
            hw = self.detect_hardware_info()
            return str(hw.get("gpu_name", ""))
        except Exception:
            return ""

    def run_eval(self) -> tuple[Path | None, Path | None]:
        """Run (sharded) planning evaluation on the final completed checkpoint."""
        with self.cell_timer("Planning Eval"):
            if self.is_training_paused():
                st = self._read_train_status(self.run_dir) or {}
                print(
                    f"⏸️  Skipping final Planning Eval: training paused cleanly at "
                    f"epoch {st.get('epoch')}/{st.get('max_epochs')} (step {st.get('global_step')}) "
                    f"[see {self.run_dir / 'train_status.json'}]. "
                    "Reconnect to the same GPU with RESUME_MODE='require' and click Run All to continue."
                )
                return None, None
            if (
                self.platform == "colab"
                and self.spec.is_nadi
                and int(self.eval_num_tasks) >= 20
                and "T4" in self._detected_gpu_name().upper()
            ):
                print(
                    "ℹ️  Running NadiJEPA 50-task FP32 eval on 1× T4: math matches L4/A100, "
                    "but expect ~3-4h wall time (L4 is faster for full NadiJEPA evals)."
                )
            ckpt_path = self.locate_final_ckpt()
            print("Evaluating checkpoint:", ckpt_path)
            eval_tag = self._eval_tag()
            eval_out_dir = self.run_dir / f"planning_eval_{eval_tag}n{self.eval_num_tasks}"
            self._run_planning_eval_for_ckpt(
                ckpt_path=ckpt_path,
                eval_out_dir=eval_out_dir,
                num_tasks=self.eval_num_tasks,
                log_prefix="eval",
            )
            return ckpt_path, eval_out_dir

    def run_eval_suite(
        self,
        *,
        run_main: bool = True,
        run_every_step_replan: bool = False,
        slider_multipliers: tuple[float, ...] | list[float] = (),
    ) -> list[dict[str, object]]:
        """Run main Planning Eval plus optional Arm 5 every-step replan and threshold slider sweeps."""
        results: list[dict[str, object]] = []
        ckpt_path: Path | None = None

        if run_main:
            ckpt_path, main_dir = self.run_eval()
            if main_dir is not None:
                results.append(
                    {
                        "tag": self._eval_tag().rstrip("_") or "main",
                        "ckpt_path": ckpt_path,
                        "eval_out_dir": main_dir,
                        "metrics": _parse_metrics_yaml(main_dir / "metrics.yaml"),
                        "compute": summarize_planning_compute(main_dir),
                    }
                )
        elif not self.is_training_paused():
            ckpt_path = self.locate_final_ckpt()

        if ckpt_path is None:
            return results

        if run_every_step_replan:
            if not self.spec.is_nadi:
                print(f"Skipping RUN_EVERY_STEP_REPLAN: arm={self.arm!r} is not dynamic-chunking.")
            elif self.arm == "5_every_step_replan_l2":
                print("Skipping extra every_step_replan run: main run is already 5_every_step_replan_l2.")
            else:
                with self.cell_timer("Planning Eval (Arm 5 Every-Step Replan)"):
                    out_dir = self.run_dir / f"planning_eval_everystep_n{self.eval_num_tasks}"
                    base_ov = [
                        o
                        for o in self.spec.eval_overrides
                        if not o.startswith("nadi_plan.every_step_replan=")
                    ]
                    base_ov.append("nadi_plan.every_step_replan=true")
                    self._run_planning_eval_for_ckpt(
                        ckpt_path=ckpt_path,
                        eval_out_dir=out_dir,
                        num_tasks=self.eval_num_tasks,
                        log_prefix="eval_everystep",
                        overrides_override=base_ov,
                    )
                    results.append(
                        {
                            "tag": "everystep",
                            "ckpt_path": ckpt_path,
                            "eval_out_dir": out_dir,
                            "metrics": _parse_metrics_yaml(out_dir / "metrics.yaml"),
                            "compute": summarize_planning_compute(out_dir),
                        }
                    )

        for r_raw in slider_multipliers or ():
            r_val = float(r_raw)
            if not self.spec.is_nadi:
                print(f"Skipping slider r={r_val:.2f}: arm={self.arm!r} is not dynamic-chunking.")
                continue
            if run_main and abs(r_val - float(self.threshold_multiplier)) < 1e-6:
                continue
            tag = f"r{r_val:.2f}"
            with self.cell_timer(f"Planning Eval (Slider {tag})"):
                out_dir = self.run_dir / f"planning_eval_{tag}_n{self.eval_num_tasks}"
                sl_ov = list(self.spec.eval_overrides)
                if abs(r_val - 1.0) >= 1e-6:
                    sl_ov.extend(
                        [
                            f"nadi_plan.threshold_multiplier={r_val}",
                            f"nadi_plan.eval_calibration_dataset={self.data_dir / self.val_h5_name}",
                        ]
                    )
                self._run_planning_eval_for_ckpt(
                    ckpt_path=ckpt_path,
                    eval_out_dir=out_dir,
                    num_tasks=self.eval_num_tasks,
                    log_prefix=f"eval_{tag}",
                    overrides_override=sl_ov,
                )
                results.append(
                    {
                        "tag": tag,
                        "ckpt_path": ckpt_path,
                        "eval_out_dir": out_dir,
                        "metrics": _parse_metrics_yaml(out_dir / "metrics.yaml"),
                        "compute": summarize_planning_compute(out_dir),
                    }
                )

        if len(results) > 1:
            print("\n=== Eval Suite Side-by-Side Comparison ===")
            hdr = f"{'Tag':<14} | {'SR %':>6} | {'Steps':>7} | {'Total TF/ep':>11} | {'L2 TF/ep':>9} | {'L2 Wake%':>8}"
            print(hdr)
            print("-" * len(hdr))
            for item in results:
                m = item.get("metrics") or {}
                c = item.get("compute") or {}
                lvls = (c.get("levels") or {}) if isinstance(c, dict) else {}
                l2 = lvls.get(2) or {}
                sr_s = _fmt_opt(_safe_float(m.get("success_rate")), ".1f")
                st_s = _fmt_opt(_safe_float(m.get("steps_to_success_success_only")), ".2f")
                tot_s = _fmt_opt(_safe_float(c.get("tflops_per_ep") if isinstance(c, dict) else None), ".2f")
                l2_tf = _fmt_opt(_safe_float(l2.get("tflops_per_ep")), ".2f")
                l2_wk = (
                    f"{100.0 * float(l2['wakeup_rate']):.1f}%"
                    if _safe_float(l2.get("wakeup_rate")) is not None
                    else "-"
                )
                print(
                    f"{str(item['tag']):<14} | {sr_s:>6} | {st_s:>7} | {tot_s:>11} | {l2_tf:>9} | {l2_wk:>8}"
                )
            print("-" * len(hdr))

        return results

    def print_detailed_eval_report(
        self,
        *,
        eval_out_dir: Path | None = None,
        xray_path: Path | None = None,
    ) -> str:
        """Print and persist a comprehensive Planning + Compute + Wakeup + X-Ray report."""
        eval_tag = self._eval_tag()
        if eval_out_dir is None:
            cand = self.run_dir / f"planning_eval_{eval_tag}n{self.eval_num_tasks}"
            eval_out_dir = cand if cand.is_dir() else None
        if xray_path is None:
            cand_x = self.run_dir / f"probe_xray_{eval_tag}n{self.eval_num_tasks}.json"
            xray_path = cand_x if cand_x.is_file() else None
        latest_csv, _ = parse_training_metrics_csv(self.run_dir)
        report_text = format_detailed_eval_report(
            eval_out_dir,
            xray_path,
            latest_csv=latest_csv or None,
        )
        print("\n" + report_text)
        report_path = self.run_dir / f"eval_report_{eval_tag}n{self.eval_num_tasks}.txt"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(report_text + "\n", encoding="utf-8")
        print(f"Saved detailed eval report: {report_path}")
        return report_text

    def run_xray(
        self,
        *,
        ckpt_path: Path | None = None,
        eval_out_dir: Path | None = None,
    ) -> Path | None:
        """Run Offline 3-in-1 Latent X-Ray (`probe_latents.py`) on the final completed checkpoint."""
        with self.cell_timer("Offline Latent X-Ray"):
            if self.is_training_paused():
                st = self._read_train_status(self.run_dir) or {}
                print(
                    f"⏸️  Skipping final Latent X-Ray: training paused cleanly at "
                    f"epoch {st.get('epoch')}/{st.get('max_epochs')} (step {st.get('global_step')}) "
                    f"[see {self.run_dir / 'train_status.json'}]."
                )
                return None
            ckpt = ckpt_path if ckpt_path is not None else self.locate_final_ckpt()
            eval_tag = self._eval_tag()
            if eval_out_dir is None:
                candidate = self.run_dir / f"planning_eval_{eval_tag}n{self.eval_num_tasks}"
                eval_out_dir = candidate if candidate.is_dir() else None
            xray_out = self.run_dir / f"probe_xray_{eval_tag}n{self.eval_num_tasks}.json"
            self._run_probe_latents_for_ckpt(
                ckpt_path=ckpt,
                xray_out=xray_out,
                max_episodes=self.probe_max_episodes,
                eval_out_dir=eval_out_dir,
            )
            return xray_out

    def eval_and_xray(self) -> tuple[Path | None, Path | None, Path | None]:
        """Backward-compatible wrapper calling `run_eval()` followed by `run_xray()`."""
        ckpt_path, eval_out_dir = self.run_eval()
        if ckpt_path is None:
            return None, None, None
        xray_out = self.run_xray(ckpt_path=ckpt_path, eval_out_dir=eval_out_dir)
        return ckpt_path, eval_out_dir, xray_out

    def summarize_train_session(
        self,
        *,
        session_start_time: float,
        session_start_str: str,
    ) -> dict | None:
        """Print Kaggle training commit summary (paused vs completed) and cell timings."""
        st = self._read_train_status(self.run_dir)
        end_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        total_sec = time.time() - session_start_time
        print("\n" + "=" * 68)
        print(f"Run Dir       : {self.run_dir}")
        print(f"Session Start : {session_start_str}")
        print(f"Session End   : {end_str}")
        if st and st.get("status") == "paused":
            print(
                f"Status        : ⏸️  PAUSED ({st.get('reason')}, boundary={st.get('boundary')}) "
                f"at epoch {st.get('epoch')}/{st.get('max_epochs')}, step={st.get('global_step')}"
            )
            if self.platform == "colab":
                print(
                    "Next Step     : Reconnect to the same GPU type, set RESUME_MODE='require', "
                    "and click 'Run All' to continue training (checkpoint persisted on Google Drive)."
                )
            else:
                print(
                    "Next Step     : Attach this notebook's output under Kaggle 'Add Input', set RESUME_MODE='require',"
                )
                print("                and click 'Save & Run All' to continue training (input is auto-discovered).")
        elif self._is_training_completed(self.run_dir):
            final_ckpt = self.locate_final_ckpt()
            print(f"Status        : ✅ TRAINING COMPLETE ({final_ckpt.name})")
            if self.platform == "colab":
                print(
                    f"Next Step     : Open notebooks/colab/{self.env}/{self.env}_eval.ipynb "
                    f"(with ARM={self.arm!r}, SEED={self.seed}, DATASET_MODE={self.dataset_mode!r}) "
                    "to run full Eval & detailed X-Ray."
                )
            else:
                print(
                    f"Next Step     : Run Eval & X-Ray in this notebook with "
                    f"SKIP_TRAINING=True (ARM={self.arm!r})."
                )
        else:
            print(f"Status        : {st.get('status') if st else 'unknown'}")
        print("-" * 68)
        for cell_name, cell_sec in self.cell_timings:
            print(f"  {cell_name:<45s} {fmt_duration(cell_sec):>18s}")
        print("-" * 68)
        print(f"  {'TOTAL NOTEBOOK WALL TIME':<45s} {fmt_duration(total_sec):>18s}")
        print("=" * 68)
        return st

    def package_and_summarize(
        self,
        *,
        session_start_time: float,
        session_start_str: str,
        fraction_train_times: dict[str, float] | None = None,
    ) -> Path | None:
        """Package lean artifact `.zip` and print session start/end + per-cell timing summary."""
        zip_path: Path | None = None
        if self.is_training_paused():
            st = self._read_train_status(self.run_dir) or {}
            print(
                f"⏸️  Skipping artifact .zip: training paused at epoch "
                f"{st.get('epoch')}/{st.get('max_epochs')} (step {st.get('global_step')}). "
                f"Resume checkpoint is persisted at {self.run_dir / 'lightning_resume' / 'last.ckpt'}."
            )
        else:
            with self.cell_timer("Zip Artifacts"):
                self.locate_final_ckpt()
                self.archive_dir.mkdir(parents=True, exist_ok=True)
                zip_tag = self._eval_tag()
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
                            or (rel.startswith("session_diagnostics/") and p.suffix == ".ckpt")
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
