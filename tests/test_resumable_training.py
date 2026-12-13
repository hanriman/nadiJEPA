"""Unit & integration tests for strict fail-loud resumable training and split Kaggle train/eval workflows."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import lightning as pl
import pytest
import stable_pretraining as spt
import torch
import torch.nn as nn
from lightning.pytorch.callbacks import Callback
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "h_jepa") not in sys.path:
    sys.path.insert(0, str(ROOT / "h_jepa"))

from main_hjepa import GradClipModule, ResumableManager  # noqa: E402
from scripts.notebook_runner import (  # noqa: E402
    ExperimentRunner,
    evaluate_diagnostic_health,
    format_epoch_summary_table,
    format_live_metrics_snippet,
    parse_training_metrics_csv,
)
from utils import (  # noqa: E402
    GracefulSessionStop,
    ModelObjectCallBack,
    RESUME_FINGERPRINT_FILENAME,
    ResumeCheckpoint,
    RouterThresholdCalibrationCallback,
    TRAIN_STATUS_FILENAME,
    peek_resume_checkpoint_meta,
    validate_resume_fingerprint,
    write_resume_fingerprint,
    write_train_status,
)


class _ToyDataset(torch.utils.data.Dataset):
    def __init__(self, n: int = 40, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        self.x = torch.randn(n, 4, generator=gen)
        self.y = torch.randn(n, 2, generator=gen)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return {"x": self.x[i], "y": self.y[i]}


def _make_toy_module():
    torch.manual_seed(123)
    model = nn.Sequential(nn.Linear(4, 8), nn.ReLU(), nn.Linear(8, 2))

    def fwd(self, batch, stage):
        pred = self.model(batch["x"])
        return {"loss": ((pred - batch["y"]) ** 2).mean()}

    def sched(optimizer, module):
        total = int(module.trainer.estimated_stepping_batches)
        return spt.optim.create_scheduler(
            optimizer,
            {
                "type": "LinearWarmupCosineAnnealingLR",
                "warmup_steps": max(1, round(0.1 * total)),
                "max_steps": total,
            },
            module,
        )

    opt = {
        "model_opt": {
            "modules": "model",
            "optimizer": {"type": "AdamW", "lr": 1e-2},
            "scheduler": sched,
            "interval": "step",
        }
    }
    return GradClipModule(model=model, forward=fwd, optim=opt)


class _TraceCallback(Callback):
    def __init__(self):
        self.events: list[tuple] = []

    def on_train_start(self, trainer, pl_module):
        self.events.append(("start", int(trainer.current_epoch), int(trainer.global_step)))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        lr = float(trainer.optimizers[0].param_groups[0]["lr"])
        self.events.append(("batch", int(trainer.current_epoch), int(batch_idx), int(trainer.global_step), round(lr, 6)))

    def on_train_epoch_end(self, trainer, pl_module):
        self.events.append(("ep_end", int(trainer.current_epoch), int(trainer.global_step)))


class _HardKillAfterStep(Exception):
    pass


class _HardKillCallback(Callback):
    def __init__(self, target_step: int):
        self.target_step = target_step

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if int(trainer.global_step) >= self.target_step:
            raise _HardKillAfterStep("simulated disconnect")


def _make_fp(
    *,
    gpu_name: str = "NVIDIA L4",
    gpu_count: int = 1,
    precision: str = "bf16-mixed",
    mamba_backend: str = "pytorch",
    global_batch_size: int = 128,
    clip_start_stride: int = 3,
    max_epochs: int = 10,
    seed: int = 42,
) -> dict:
    return {
        "gpu_name": gpu_name,
        "gpu_count": gpu_count,
        "precision": precision,
        "mamba_backend": mamba_backend,
        "global_batch_size": global_batch_size,
        "clip_start_stride": clip_start_stride,
        "max_epochs": max_epochs,
        "seed": seed,
    }


def test_fingerprint_validation_fails_loud_on_gpu_or_schedule_mismatch():
    base = _make_fp()
    # Exact match passes
    validate_resume_fingerprint(base, dict(base))

    # GPU mismatch (L4 -> T4) fails loud
    with pytest.raises(RuntimeError, match="GPU/precision mixing on resume is disabled"):
        validate_resume_fingerprint(base, _make_fp(gpu_name="Tesla T4", precision="16-mixed"))

    # Device count mismatch fails loud
    with pytest.raises(RuntimeError, match="gpu_count"):
        validate_resume_fingerprint(base, _make_fp(gpu_count=2))

    # max_epochs mismatch fails loud with cosine LR hint
    with pytest.raises(RuntimeError, match="LinearWarmupCosineAnnealingLR"):
        validate_resume_fingerprint(base, _make_fp(max_epochs=6))

    # clip_start_stride / global_batch_size / seed mismatch fails loud
    with pytest.raises(RuntimeError, match="clip_start_stride"):
        validate_resume_fingerprint(base, _make_fp(clip_start_stride=1))
    with pytest.raises(RuntimeError, match="global_batch_size"):
        validate_resume_fingerprint(base, _make_fp(global_batch_size=64))
    with pytest.raises(RuntimeError, match="seed"):
        validate_resume_fingerprint(base, _make_fp(seed=43))


def test_runner_rejects_auto_and_validates_fresh_vs_require_before_download(tmp_path: Path):
    # "auto" is strictly forbidden
    for bad_mode in ("auto", "overwrite", "invalid"):
        with pytest.raises(ValueError, match="auto is disabled"):
            ExperimentRunner(
                platform="colab",
                env="pusht",
                arm="6_nadijepa_l2",
                repo_dir=ROOT,
                resume_mode=bad_mode,
                work_root=tmp_path / "work",
                project_out_dir=tmp_path / "drive",
            )

    hw_l4 = {"gpu_name": "NVIDIA L4", "gpu_count": 1, "precision": "bf16-mixed", "mamba_backend": "pytorch"}
    hw_t4 = {"gpu_name": "Tesla T4", "gpu_count": 1, "precision": "16-mixed", "mamba_backend": "pytorch"}

    # 1) Fresh mode on clean dir passes
    r_fresh = ExperimentRunner(
        platform="colab",
        env="pusht",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        dataset_mode="pusht_full",
        max_epochs=10,
        resume_mode="fresh",
        work_root=tmp_path / "work",
        project_out_dir=tmp_path / "drive",
    )
    res_fresh = r_fresh.validate_resume_state(hardware_info=hw_l4)
    assert res_fresh["action"] == "fresh"

    # 2) Require mode on empty dir fails loud BEFORE download
    r_req = ExperimentRunner(
        platform="colab",
        env="pusht",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        dataset_mode="pusht_full",
        max_epochs=10,
        resume_mode="require",
        work_root=tmp_path / "work",
        project_out_dir=tmp_path / "drive",
    )
    with pytest.raises(RuntimeError, match="no resume checkpoint was found"):
        r_req.validate_resume_state(hardware_info=hw_l4)

    # Create last.ckpt without fingerprint -> require fails loud
    last_ckpt = r_req.run_dir / "lightning_resume" / "last.ckpt"
    last_ckpt.parent.mkdir(parents=True, exist_ok=True)
    last_ckpt.write_bytes(b"dummy-ckpt")
    with pytest.raises(RuntimeError, match="resume_fingerprint.json is missing"):
        r_req.validate_resume_state(hardware_info=hw_l4)

    # Write L4 fingerprint -> fresh now fails loud (protects against accidental overwrite!)
    write_resume_fingerprint(r_req.run_dir, _make_fp(max_epochs=10))
    write_train_status(r_req.run_dir, status="paused", epoch=2, global_step=8520, max_epochs=10, reason="max_session_epochs", boundary="epoch_end")
    with pytest.raises(RuntimeError, match="Refusing to overwrite prior training progress"):
        r_fresh.validate_resume_state(hardware_info=hw_l4)

    # Require on T4 fails loud (no GPU mixing!)
    with pytest.raises(RuntimeError, match="Mixing GPUs/precisions on resume is disabled"):
        r_req.validate_resume_state(hardware_info=hw_t4)

    # Require on L4 with changed max_epochs fails loud
    r_bad_ep = ExperimentRunner(
        platform="colab",
        env="pusht",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        dataset_mode="pusht_full",
        max_epochs=6,
        resume_mode="require",
        work_root=tmp_path / "work",
        project_out_dir=tmp_path / "drive",
    )
    with pytest.raises(RuntimeError, match="Keep MAX_EPOCHS fixed to 10"):
        r_bad_ep.validate_resume_state(hardware_info=hw_l4)

    # Require on matching L4 succeeds!
    res_ok = r_req.validate_resume_state(hardware_info=hw_l4)
    assert res_ok["action"] == "resume"

    # Paused Colab run skips run_eval, run_xray, and package_and_summarize cleanly without crashing
    assert r_req.is_training_paused() is True
    assert r_req.run_eval() == (None, None)
    assert r_req.run_xray() is None
    assert r_req.eval_and_xray() == (None, None, None)
    assert r_req.package_and_summarize(session_start_time=time.time(), session_start_str="2026-12-08 00:00:00") is None

    # Once completed with final *_object.ckpt, validate_resume_state reports "completed"
    (r_req.run_dir / f"{r_req.model_name}_object.ckpt").write_bytes(b"final-model")
    write_train_status(r_req.run_dir, status="completed", epoch=10, global_step=42600, max_epochs=10, boundary="completed")
    res_done = r_req.validate_resume_state(hardware_info=hw_l4)
    assert res_done["action"] == "completed"
    assert r_req.is_training_paused() is False

    # Real subprocess probe (_probe_runtime_hardware) must execute cleanly with zero SyntaxError
    # AND match main_hjepa.py's Hydra config fingerprint resolution for NadiJEPA!
    probed = r_req._probe_runtime_hardware()
    assert set(probed.keys()) == {"gpu_name", "gpu_count", "precision", "mamba_backend"}
    assert probed["mamba_backend"] in ("pytorch", "cuda")

    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from hjepa_utils import resolve_nadi_cfg
    from models.mamba2_wrapper import resolve_mamba_backend

    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)
    with initialize_config_dir(version_base=None, config_dir=str((ROOT / "h_jepa" / "config" / "train").resolve())):
        cfg_nadi = compose(config_name="pusht_nadijepa_l2")
    nadi_cfg = resolve_nadi_cfg(cfg_nadi)
    is_dc = bool(cfg_nadi.get("dynamic_chunking", False)) or bool(nadi_cfg.get("dynamic_chunking", False))
    assert is_dc is True
    assert resolve_mamba_backend(str(nadi_cfg.get("mamba_backend", "auto"))) == probed["mamba_backend"]


def test_kaggle_train_and_eval_split_restore_and_pre_download_checks(tmp_path: Path):
    hw_kag = {"gpu_name": "Tesla T4", "gpu_count": 2, "precision": "16-mixed", "mamba_backend": "pytorch"}

    # Build a simulated Kaggle Version 1 output dataset root
    kaggle_ds_root = tmp_path / "kaggle_input" / "nadijepa-fourroom-train-v1"
    seed_dir = kaggle_ds_root / "ckpts" / "fourroom" / "fourroom_6_nadijepa_l2" / "seed42"
    (seed_dir / "lightning_resume").mkdir(parents=True, exist_ok=True)
    (seed_dir / "lightning_resume" / "last.ckpt").write_bytes(b"kag-last-ckpt")
    (seed_dir / "normalizer.pt").write_bytes(b"norm")
    (seed_dir / "config.yaml").write_text("seed: 42\n")
    write_resume_fingerprint(
        seed_dir,
        _make_fp(gpu_name="Tesla T4", gpu_count=2, precision="16-mixed", max_epochs=7, clip_start_stride=3),
    )
    write_train_status(seed_dir, status="paused", epoch=4, global_step=6120, max_epochs=7, reason="max_session_minutes", boundary="mid_epoch")

    # 1) Fresh + RESUME_FROM_KAGGLE_INPUT fails loud
    r_bad = ExperimentRunner(
        platform="kaggle",
        mode="train",
        env="fourroom",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        resume_mode="fresh",
        resume_from_kaggle_input=str(kaggle_ds_root),
        work_root=tmp_path / "kag_work_bad",
    )
    with pytest.raises(RuntimeError, match="cannot be used with RESUME_FROM_KAGGLE_INPUT"):
        r_bad.validate_resume_state(hardware_info=hw_kag)

    # 2) Require without any attached Kaggle input fails loud
    empty_kag_in = tmp_path / "empty_kaggle_input"
    empty_kag_in.mkdir(parents=True, exist_ok=True)
    r_missing = ExperimentRunner(
        platform="kaggle",
        mode="train",
        env="fourroom",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        resume_mode="require",
        resume_from_kaggle_input=None,
        kaggle_input_root=empty_kag_in,
        work_root=tmp_path / "kag_work_missing",
    )
    with pytest.raises(RuntimeError, match="could not find a prior checkpoint"):
        r_missing.validate_resume_state(hardware_info=hw_kag)

    # 3) Require with dataset root auto-resolves nested ckpts/fourroom/.../seed42 & copies lightning_resume/last.ckpt + session_diagnostics
    (seed_dir / "session_diagnostics").mkdir(parents=True, exist_ok=True)
    (seed_dir / "session_diagnostics" / "probe_xray_epoch_4.json").write_text('{"ok": true}')
    r_train_s2 = ExperimentRunner(
        platform="kaggle",
        mode="train",
        env="fourroom",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        resume_mode="require",
        max_session_minutes=660,
        resume_from_kaggle_input=str(kaggle_ds_root),
        work_root=tmp_path / "kag_work_s2",
    )
    chk = r_train_s2.validate_resume_state(hardware_info=hw_kag)
    assert chk["action"] == "resume"
    copied = r_train_s2.restore_kaggle_input()
    assert "lightning_resume/last.ckpt" in copied
    assert "session_diagnostics/probe_xray_epoch_4.json" in copied
    assert (r_train_s2.run_dir / "lightning_resume" / "last.ckpt").read_bytes() == b"kag-last-ckpt"
    assert (r_train_s2.run_dir / RESUME_FINGERPRINT_FILENAME).is_file()
    assert (r_train_s2.run_dir / "normalizer.pt").is_file()
    assert (r_train_s2.run_dir / TRAIN_STATUS_FILENAME).is_file()
    assert (r_train_s2.run_dir / "session_diagnostics" / "probe_xray_epoch_4.json").is_file()
    cmd, _ = r_train_s2.build_train_command(n_gpus=2)
    assert "resume_mode=require" in cmd
    assert "max_session_minutes=660.0" in cmd

    # 4) Kaggle eval notebook fails loud if input only has paused last.ckpt (no final *_object.ckpt)
    r_eval = ExperimentRunner(
        platform="kaggle",
        mode="eval",
        env="fourroom",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        resume_from_kaggle_input=str(kaggle_ds_root),
        work_root=tmp_path / "kag_eval_work",
    )
    with pytest.raises(RuntimeError, match="No final \\*_object.ckpt found"):
        r_eval.validate_resume_state(hardware_info=hw_kag)

    # Add final *_object.ckpt -> eval validation passes & copies final ckpt (works for Arm 5 too!)
    (seed_dir / "fourroom_6_nadijepa_l2_object.ckpt").write_bytes(b"final-fourroom-model")
    ev_chk = r_eval.validate_resume_state(hardware_info=hw_kag)
    assert ev_chk["action"] == "eval_restore"
    r_eval._copy_kaggle_input_artifacts()
    assert (r_eval.run_dir / "fourroom_6_nadijepa_l2_object.ckpt").read_bytes() == b"final-fourroom-model"

    r_eval_arm5 = ExperimentRunner(
        platform="kaggle",
        mode="eval",
        env="fourroom",
        arm="5_every_step_replan_l2",
        repo_dir=ROOT,
        resume_from_kaggle_input=str(kaggle_ds_root),
        work_root=tmp_path / "kag_eval_arm5",
    )
    assert r_eval_arm5.validate_resume_state(hardware_info=hw_kag)["action"] == "eval_restore"

    # Official 1a eval without input uses official pretrained ckpt; with input evaluates scratch ckpt
    r_eval_1a_off = ExperimentRunner(
        platform="kaggle",
        mode="eval",
        env="fourroom",
        arm="1a_baseline_l2",
        repo_dir=ROOT,
        kaggle_input_root=empty_kag_in,
        work_root=tmp_path / "kag_eval_1a_off",
    )
    assert r_eval_1a_off.is_official_1a is True
    assert r_eval_1a_off.validate_resume_state()["action"] == "eval_official"


def test_kaggle_input_auto_discovery_train_eval_and_guardrails(tmp_path: Path):
    hw_kag = {"gpu_name": "Tesla T4", "gpu_count": 2, "precision": "16-mixed", "mamba_backend": "pytorch"}

    # Simulate Kaggle's newer /kaggle/input/notebooks/<user>/<slug>/ckpts/... layout (step-capped smoke test _s50)
    kag_in = tmp_path / "kaggle_input"
    pt1_seed = (
        kag_in
        / "notebooks"
        / "rightfel"
        / "nadijepa-kaggle-t4-x2-train-pt-1"
        / "ckpts"
        / "fourroom"
        / "fourroom_6_nadijepa_l2_s50"
        / "seed42"
    )
    (pt1_seed / "lightning_resume").mkdir(parents=True, exist_ok=True)
    (pt1_seed / "lightning_resume" / "last.ckpt").write_bytes(b"pt1-last-ckpt")
    (pt1_seed / "normalizer.pt").write_bytes(b"norm")
    (pt1_seed / "config.yaml").write_text("seed: 42\n")
    (pt1_seed / "session_diagnostics").mkdir(parents=True, exist_ok=True)
    (pt1_seed / "session_diagnostics" / "probe_xray_epoch_1.json").write_text('{"ok": true}')
    write_resume_fingerprint(
        pt1_seed,
        _make_fp(gpu_name="Tesla T4", gpu_count=2, precision="16-mixed", max_epochs=2, clip_start_stride=3),
    )
    write_train_status(
        pt1_seed,
        status="paused",
        epoch=1,
        global_step=50,
        max_epochs=2,
        reason="max_session_epochs",
        boundary="epoch_end",
    )

    # 1) RESUME_MODE='fresh' fails loud when a matching checkpoint is attached under /kaggle/input
    r_fresh_conflict = ExperimentRunner(
        platform="kaggle",
        mode="train",
        env="fourroom",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        max_epochs=2,
        train_steps_per_epoch=50,
        resume_mode="fresh",
        kaggle_input_root=kag_in,
        work_root=tmp_path / "work_fresh_conflict",
    )
    with pytest.raises(RuntimeError, match="attached Kaggle input already contains a checkpoint"):
        r_fresh_conflict.validate_resume_state(hardware_info=hw_kag)

    # 2) RESUME_MODE='require' auto-discovers /kaggle/input/notebooks/<user>/<slug>/ckpts/... with ZERO manual path
    r_train_pt2 = ExperimentRunner(
        platform="kaggle",
        mode="train",
        env="fourroom",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        max_epochs=2,
        train_steps_per_epoch=50,
        resume_mode="require",
        kaggle_input_root=kag_in,
        work_root=tmp_path / "work_pt2",
    )
    res = r_train_pt2.validate_resume_state(hardware_info=hw_kag)
    assert res["action"] == "resume"
    assert Path(res["source_dir"]) == pt1_seed
    copied = r_train_pt2.restore_kaggle_input()
    assert "lightning_resume/last.ckpt" in copied
    assert "session_diagnostics/probe_xray_epoch_1.json" in copied
    assert (r_train_pt2.run_dir / "lightning_resume" / "last.ckpt").read_bytes() == b"pt1-last-ckpt"

    # 3) Eval notebook fails loud when attached input is still paused (no final *_object.ckpt)
    r_eval_paused = ExperimentRunner(
        platform="kaggle",
        mode="eval",
        env="fourroom",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        kaggle_input_root=kag_in,
        work_root=tmp_path / "work_eval_paused",
    )
    with pytest.raises(RuntimeError, match="No final \\*_object.ckpt found"):
        r_eval_paused.validate_resume_state(hardware_info=hw_kag)

    # 4) Multiple matching inputs attached at once -> fails loud with clear ambiguity error
    pt2_dup = (
        kag_in
        / "nadijepa-kaggle-t4-x2-train-pt-2"
        / "ckpts"
        / "fourroom"
        / "fourroom_6_nadijepa_l2_s50"
        / "seed42"
    )
    (pt2_dup / "lightning_resume").mkdir(parents=True, exist_ok=True)
    (pt2_dup / "lightning_resume" / "last.ckpt").write_bytes(b"pt2-last-ckpt")
    write_resume_fingerprint(
        pt2_dup,
        _make_fp(gpu_name="Tesla T4", gpu_count=2, precision="16-mixed", max_epochs=2, clip_start_stride=5),
    )
    r_ambig = ExperimentRunner(
        platform="kaggle",
        mode="train",
        env="fourroom",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        max_epochs=2,
        train_steps_per_epoch=50,
        resume_mode="require",
        kaggle_input_root=kag_in,
        work_root=tmp_path / "work_ambig",
    )
    with pytest.raises(RuntimeError, match="Multiple matching Kaggle input checkpoints found"):
        r_ambig.validate_resume_state(hardware_info=hw_kag)

    # 5) Eval notebook auto-discovers a completed _s50 smoke-test checkpoint (and works for Arm 5 too!)
    kag_eval_in = tmp_path / "kaggle_input_eval_smoke"
    done_smoke = (
        kag_eval_in
        / "notebooks"
        / "rightfel"
        / "nadijepa-kaggle-t4-x2-train-pt-2"
        / "ckpts"
        / "fourroom"
        / "fourroom_6_nadijepa_l2_s50"
        / "seed42"
    )
    done_smoke.mkdir(parents=True, exist_ok=True)
    (done_smoke / "fourroom_6_nadijepa_l2_s50_object.ckpt").write_bytes(b"smoke-final-ckpt")
    (done_smoke / "normalizer.pt").write_bytes(b"norm")
    (done_smoke / "config.yaml").write_text("seed: 42\n")

    r_eval_smoke = ExperimentRunner(
        platform="kaggle",
        mode="eval",
        env="fourroom",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        kaggle_input_root=kag_eval_in,
        work_root=tmp_path / "work_eval_smoke",
    )
    ev_res = r_eval_smoke.validate_resume_state(hardware_info=hw_kag)
    assert ev_res["action"] == "eval_restore"
    assert Path(ev_res["source_dir"]) == done_smoke
    r_eval_smoke.restore_kaggle_input()
    assert r_eval_smoke.locate_final_ckpt().name == "fourroom_6_nadijepa_l2_s50_object.ckpt"

    r_eval_arm5_auto = ExperimentRunner(
        platform="kaggle",
        mode="eval",
        env="fourroom",
        arm="5_every_step_replan_l2",
        repo_dir=ROOT,
        kaggle_input_root=kag_eval_in,
        work_root=tmp_path / "work_eval_arm5_auto",
    )
    assert r_eval_arm5_auto.validate_resume_state(hardware_info=hw_kag)["action"] == "eval_restore"

    # 6) Official 1a eval auto-discovers attached from-scratch 1a checkpoint instead of downloading official ckpt
    kag_1a_in = tmp_path / "kaggle_input_1a_custom"
    custom_1a = kag_1a_in / "my-1a-run" / "ckpts" / "fourroom" / "fourroom_1a_baseline_l2" / "seed42"
    custom_1a.mkdir(parents=True, exist_ok=True)
    (custom_1a / "fourroom_1a_baseline_l2_object.ckpt").write_bytes(b"custom-1a-ckpt")
    r_eval_1a_custom = ExperimentRunner(
        platform="kaggle",
        mode="eval",
        env="fourroom",
        arm="1a_baseline_l2",
        repo_dir=ROOT,
        kaggle_input_root=kag_1a_in,
        work_root=tmp_path / "work_eval_1a_custom",
    )
    assert r_eval_1a_custom.is_official_1a is False
    assert r_eval_1a_custom.validate_resume_state(hardware_info=hw_kag)["action"] == "eval_restore"


def test_mid_epoch_hard_kill_and_resume_exact_lr_continuity(tmp_path: Path):
    run_dir = tmp_path / "mid_epoch_run"
    rf = run_dir / "lightning_resume" / "last.ckpt"
    spt.set(cache_dir=str(run_dir / "spt"), requeue_checkpoint=False)

    # Session 1: hard kill right after step 3 of 5 in epoch 0 (max_epochs=2 -> 10 total steps)
    tr1 = _TraceCallback()
    t1 = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[
            ModelObjectCallBack(run_dir, "toy", epoch_interval=1),
            ResumeCheckpoint(rf, every_n=3, every_n_minutes=0),
            _HardKillCallback(3),
            tr1,
        ],
    )
    dm1 = spt.data.DataModule(
        train=DataLoader(_ToyDataset(), batch_size=8, shuffle=False),
        val=DataLoader(_ToyDataset(), batch_size=8, shuffle=False),
    )
    with pytest.raises(_HardKillAfterStep):
        ResumableManager(resume_file=None, trainer=t1, module=_make_toy_module(), data=dm1, seed=42)()

    assert rf.is_file()
    assert not (run_dir / "toy_object.ckpt").exists()  # No premature final ckpt!
    meta = peek_resume_checkpoint_meta(rf)
    assert meta["epoch"] == 0 and meta["global_step"] == 3 and meta["current_batch_processed"] == 3

    # Session 2: resume from mid-epoch last.ckpt to completion
    tr2 = _TraceCallback()
    t2 = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[
            ModelObjectCallBack(run_dir, "toy", epoch_interval=1),
            ResumeCheckpoint(rf, every_n=3, every_n_minutes=0),
            tr2,
        ],
    )
    dm2 = spt.data.DataModule(
        train=DataLoader(_ToyDataset(), batch_size=8, shuffle=False),
        val=DataLoader(_ToyDataset(), batch_size=8, shuffle=False),
    )
    ResumableManager(resume_file=rf, trainer=t2, module=_make_toy_module(), data=dm2, seed=42)()

    # Exact continuation: epoch 0 batches 3, 4 (steps 4, 5) then epoch 1 batches 0..4 (steps 6..10)
    batches_s2 = [e for e in tr2.events if e[0] == "batch"]
    assert [(b[1], b[2], b[3]) for b in batches_s2] == [
        (0, 3, 4),
        (0, 4, 5),
        (1, 0, 6),
        (1, 1, 7),
        (1, 2, 8),
        (1, 3, 9),
        (1, 4, 10),
    ]
    # Monotonic cosine LR decay across the resume seam
    lrs_s1 = [e[4] for e in tr1.events if e[0] == "batch"]
    lrs_s2 = [e[4] for e in batches_s2]
    assert lrs_s2[0] < lrs_s1[-1]
    assert lrs_s2[-1] == pytest.approx(0.0, abs=1e-6)
    assert (run_dir / "toy_epoch_1_object.ckpt").is_file()
    assert (run_dir / "toy_epoch_2_object.ckpt").is_file()
    assert (run_dir / "toy_object.ckpt").is_file()

    # Session 3: re-running after completion executes 0 batches
    tr3 = _TraceCallback()
    t3 = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[
            ModelObjectCallBack(run_dir, "toy", epoch_interval=1),
            ResumeCheckpoint(rf, every_n=3, every_n_minutes=0),
            tr3,
        ],
    )
    dm3 = spt.data.DataModule(
        train=DataLoader(_ToyDataset(), batch_size=8, shuffle=False),
        val=DataLoader(_ToyDataset(), batch_size=8, shuffle=False),
    )
    ResumableManager(resume_file=rf, trainer=t3, module=_make_toy_module(), data=dm3, seed=42)()
    assert [e for e in tr3.events if e[0] == "batch"] == []


def test_per_session_max_session_epochs_and_max_session_minutes_pause_resume(tmp_path: Path):
    # 1) Per-session MAX_SESSION_EPOCHS = 2 across MAX_EPOCHS = 4 (unchanged across sessions!)
    run_dir = tmp_path / "epoch_budget_run"
    rf = run_dir / "lightning_resume" / "last.ckpt"
    spt.set(cache_dir=str(run_dir / "spt"), requeue_checkpoint=False)

    tr1 = _TraceCallback()
    t1 = pl.Trainer(
        max_epochs=4,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[
            ModelObjectCallBack(run_dir, "m", epoch_interval=1),
            ResumeCheckpoint(rf, every_n=0, every_n_minutes=0, max_session_epochs=2),
            tr1,
        ],
    )
    with pytest.raises(GracefulSessionStop) as exc1:
        ResumableManager(
            resume_file=None,
            trainer=t1,
            module=_make_toy_module(),
            data=spt.data.DataModule(train=DataLoader(_ToyDataset(), batch_size=8), val=DataLoader(_ToyDataset(), batch_size=8)),
            seed=42,
        )()
    assert exc1.value.reason == "max_session_epochs"
    assert exc1.value.boundary == "epoch_end"
    assert exc1.value.epoch == 2
    assert (run_dir / "m_epoch_1_object.ckpt").is_file()
    assert (run_dir / "m_epoch_2_object.ckpt").is_file()
    assert not (run_dir / "m_object.ckpt").exists()  # Must NOT save premature final ckpt!

    # Session 2: keep max_session_epochs=2 unchanged -> finishes epochs 2 & 3 (4/4 total) and saves final ckpt!
    tr2 = _TraceCallback()
    t2 = pl.Trainer(
        max_epochs=4,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[
            ModelObjectCallBack(run_dir, "m", epoch_interval=1),
            ResumeCheckpoint(rf, every_n=0, every_n_minutes=0, max_session_epochs=2),
            tr2,
        ],
    )
    ResumableManager(
        resume_file=rf,
        trainer=t2,
        module=_make_toy_module(),
        data=spt.data.DataModule(train=DataLoader(_ToyDataset(), batch_size=8), val=DataLoader(_ToyDataset(), batch_size=8)),
        seed=42,
    )()
    epochs_s2 = sorted({e[1] for e in tr2.events if e[0] == "batch"})
    assert epochs_s2 == [2, 3]
    assert (run_dir / "m_epoch_4_object.ckpt").is_file()
    assert (run_dir / "m_object.ckpt").is_file()

    # 2) Wall-clock MAX_SESSION_MINUTES mid-epoch graceful pause
    run_dir_min = tmp_path / "min_budget_run"
    rf_min = run_dir_min / "lightning_resume" / "last.ckpt"
    spt.set(cache_dir=str(run_dir_min / "spt"), requeue_checkpoint=False)
    cb_min = ResumeCheckpoint(rf_min, every_n=0, every_n_minutes=0, max_session_minutes=1e-9)
    t_min = pl.Trainer(
        max_epochs=2,
        accelerator="cpu",
        devices=1,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        callbacks=[ModelObjectCallBack(run_dir_min, "tm", epoch_interval=1), cb_min],
    )
    with pytest.raises(GracefulSessionStop) as exc_min:
        ResumableManager(
            resume_file=None,
            trainer=t_min,
            module=_make_toy_module(),
            data=spt.data.DataModule(train=DataLoader(_ToyDataset(), batch_size=8), val=DataLoader(_ToyDataset(), batch_size=8)),
            seed=42,
        )()
    assert exc_min.value.reason == "max_session_minutes"
    assert exc_min.value.boundary == "mid_epoch"
    assert exc_min.value.global_step == 1
    assert rf_min.is_file()
    assert not (run_dir_min / "tm_object.ckpt").exists()


def test_router_calibration_callback_skips_recalibration_on_resume():
    # Minimal mock verifying on_train_start skips init calibration when global_step > 0 or state restored
    calls: list[str] = []

    class _CountingCal(RouterThresholdCalibrationCallback):
        def _run_calibration(self, trainer, pl_module, tag: str):
            calls.append(tag)
            self.calibration_count += 1
            return {2: 0.42}

    cb = _CountingCal(train_dataset=_ToyDataset(16), batch_size=4, recalibrate_step=3)
    dummy_mod = SimpleNamespace(model=SimpleNamespace(dynamic_chunking=True))

    # Fresh start at step 0 -> runs init calibration once
    cb.on_train_start(SimpleNamespace(global_step=0), dummy_mod)
    assert calls == ["init"]
    saved = cb.state_dict()
    assert saved["initial_done"] is True and saved["recal_done"] is False

    # Resume at step 2 (< recalibrate_step=3): must NOT re-run init, then runs recal at step 3
    cb_resumed = _CountingCal(train_dataset=_ToyDataset(16), batch_size=4, recalibrate_step=3)
    cb_resumed.load_state_dict(saved)
    cb_resumed.on_train_start(SimpleNamespace(global_step=2), dummy_mod)
    assert calls == ["init"]  # No duplicate init!
    cb_resumed.on_train_batch_end(SimpleNamespace(global_step=3), dummy_mod, None, None, 2)
    assert calls == ["init", "recal"]

    # Resume at step 5 (>= recalibrate_step=3): skips BOTH init and recal
    cb_late = _CountingCal(train_dataset=_ToyDataset(16), batch_size=4, recalibrate_step=3)
    cb_late.on_train_start(SimpleNamespace(global_step=5), dummy_mod)
    cb_late.on_train_batch_end(SimpleNamespace(global_step=6), dummy_mod, None, None, 5)
    assert calls == ["init", "recal"]

    # Epoch-based recalibration: mid-Epoch-1 resume still fires at Epoch-1 end; Epoch-2 resume skips both
    ep_calls: list[str] = []

    class _CountingEpochCal(RouterThresholdCalibrationCallback):
        def _run_calibration(self, trainer, pl_module, tag: str):
            ep_calls.append(tag)
            self.calibration_count += 1
            return {2: 0.42}

    cb_ep = _CountingEpochCal(train_dataset=_ToyDataset(16), batch_size=4, recalibrate_step=None, recalibrate_epoch=1)
    cb_ep.on_train_start(SimpleNamespace(global_step=0, current_epoch=0), dummy_mod)
    saved_ep = cb_ep.state_dict()

    cb_ep_mid = _CountingEpochCal(train_dataset=_ToyDataset(16), batch_size=4, recalibrate_step=None, recalibrate_epoch=1)
    cb_ep_mid.load_state_dict(saved_ep)
    cb_ep_mid.on_train_start(SimpleNamespace(global_step=10, current_epoch=0), dummy_mod)
    assert ep_calls == ["init"]
    cb_ep_mid.on_train_epoch_end(SimpleNamespace(global_step=20, current_epoch=0), dummy_mod)
    assert ep_calls == ["init", "recal_epoch1"]

    cb_ep_late = _CountingEpochCal(train_dataset=_ToyDataset(16), batch_size=4, recalibrate_step=None, recalibrate_epoch=1)
    cb_ep_late.on_train_start(SimpleNamespace(global_step=40, current_epoch=1), dummy_mod)
    cb_ep_late.on_train_epoch_end(SimpleNamespace(global_step=80, current_epoch=1), dummy_mod)
    assert ep_calls == ["init", "recal_epoch1"]


def test_live_csv_parsing_health_flags_and_session_diagnostics_routing(tmp_path: Path, monkeypatch):
    # 1) CSVLogger parsing, live scalar snippet, and epoch summary table
    run_dir = tmp_path / "run"
    csv_path = run_dir / "lightning_logs" / "version_0" / "metrics.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    csv_path.write_text(
        "epoch,step,fit/loss,fit/pred_loss_level1,fit/pred_loss_level2,fit/erank_min,"
        "fit/dim_std_loss_level1,fit/boundary_rate_level2,fit/mean_chunk_len_level2,fit/router_tau_level2,"
        "validate/loss,validate/teacher_forcing_loss_level1,validate/teacher_forcing_loss_level2\n"
        "0,50,0.45,0.20,0.12,35.4,1.02,0.26,3.8,0.44,,,\n"
        "0,100,,,,,,, , ,0.31,0.15,0.09\n"
        "1,200,0.30,0.13,0.08,41.2,0.98,0.25,4.0,0.43,0.24,0.11,0.07\n",
        encoding="utf-8",
    )
    latest, ep_rows = parse_training_metrics_csv(run_dir)
    assert len(ep_rows) == 2
    assert latest["fit/erank_min"] == pytest.approx(41.2)
    snippet = format_live_metrics_snippet(latest)
    for tok in ("loss=0.300", "pred1=0.130", "erank=41.2", "F2=0.25", "clen=4.0", "tau2=0.43"):
        assert tok in snippet
    table = format_epoch_summary_table(ep_rows)
    assert "Training Epoch Diagnostics" in table and "F_l2" in table and "0.2400" in table

    # 1b) spt RegistryLogger writes metrics.csv under spt/runs/<run_id>/metrics.csv with _step/_epoch suffixes
    spt_run = tmp_path / "spt_run"
    spt_csv = spt_run / "spt" / "runs" / "abc123" / "metrics.csv"
    spt_csv.parent.mkdir(parents=True, exist_ok=True)
    spt_csv.write_text(
        "epoch,step,fit/loss_step,fit/pred_loss_level1_step,fit/dechunk_loss_level2_step,fit/ratio_loss_level2_step,"
        "fit/boundary_rate_level2_step,fit/router_tau_level2_step,validate/loss_epoch,validate/boundary_rate_level2_epoch\n"
        "0,99,0.52,0.18,0.09,0.04,0.48,0.41,,\n"
        "0,99,,,,,,,0.39,0.51\n",
        encoding="utf-8",
    )
    spt_latest, spt_rows = parse_training_metrics_csv(spt_run)
    assert len(spt_rows) == 1
    spt_snip = format_live_metrics_snippet(spt_latest)
    for tok in ("loss=0.520", "pred1=0.180", "dec2=0.090", "rat2=0.040", "F2=0.48", "tau2=0.41"):
        assert tok in spt_snip
    spt_table = format_epoch_summary_table(spt_rows)
    assert "dec2" in spt_table and "rat2" in spt_table and "0.510" in spt_table

    # 1c) Live spt summary.json fallback (written before metrics.csv flushes) + fit/router_tau_2 & surp2
    from scripts.notebook_runner import parse_training_summary_json

    live_run = tmp_path / "spt_live_only"
    live_sum = live_run / "spt" / "runs" / "20261212" / "010101" / "abc123" / "summary.json"
    live_sum.parent.mkdir(parents=True, exist_ok=True)
    live_sum.write_text(
        json.dumps(
            {
                "step": 149,
                "epoch": 0,
                "metrics": {
                    "fit/loss": 0.912,
                    "fit/pred_loss_level1": 0.310,
                    "fit/surp_loss_level2": 0.062,
                    "fit/boundary_rate_level2": 0.31,
                    "fit/mean_chunk_len_level2": 3.2,
                    "fit/router_tau_2": 0.145,
                },
            }
        ),
        encoding="utf-8",
    )
    smeta, smetrics = parse_training_summary_json(live_run)
    assert smeta["step"] == 149 and smeta["epoch"] == 0
    live_snip = format_live_metrics_snippet(smetrics)
    for tok in ("loss=0.912", "pred1=0.310", "surp2=0.062", "F2=0.31", "clen=3.2", "tau2=0.145"):
        assert tok in live_snip

    # 2) Health flag evaluation (healthy vs collapsed/red-flag)
    healthy_xray = {
        "ridge_probes": {"level1": {"post_proj": {"agent_xy": {"r2": 0.82}, "block_xy": {"r2": 0.74}}}},
        "open_loop_rollout": {"mean_nmse": 0.42},
        "goal_monotonicity": {"level1": {"spearman_rho": 0.78}},
        "gd_landscape_audit": {"init_grad_norm_mean": 0.15, "gd_final_mean": 0.08, "cost_gt_mean": 0.09, "gt_planned_cosine_mean": 0.6},
        "nadijepa_boundaries": {"enabled": True, "levels": {"level2": {"mean_boundary_rate": 0.25, "mean_chunk_dt": 4.0, "tau": 0.44}}},
    }
    ok_checks = evaluate_diagnostic_health(healthy_xray, {"success_rate": 0.5}, latest, epoch=2)
    assert ok_checks and all(lvl == "OK" for lvl, _, _ in ok_checks)

    bad_xray = {
        "ridge_probes": {"level1": {"post_proj": {"agent_xy": {"r2": 0.05}}}},
        "open_loop_rollout": {"mean_nmse": 4.1},
        "goal_monotonicity": {"level1": {"spearman_rho": -0.1}},
        "gd_landscape_audit": {"init_grad_norm_mean": 0.0, "gd_final_mean": 1.0, "cost_gt_mean": 0.5, "gt_planned_cosine_mean": 0.0},
        "nadijepa_boundaries": {"enabled": True, "levels": {"level2": {"mean_boundary_rate": 0.01, "mean_chunk_dt": 32.0, "tau": 0.75}}},
    }
    bad_csv = {"fit/erank_min": 2.1, "fit/dim_std_loss_level1": 0.02}
    bad_checks = evaluate_diagnostic_health(bad_xray, None, bad_csv, epoch=2)
    assert {name for lvl, name, _ in bad_checks if lvl == "WARNING"} == {
        "erank_min",
        "dim_std",
        "router_level2",
        "state_probe_r2",
        "open_loop_nmse",
        "goal_monotonicity",
        "gd_landscape",
    }

    # 3) _locate_latest_epoch_ckpt numeric sort (epoch_10 > epoch_2) + run_session_diagnostics routing
    r_colab = ExperimentRunner(
        platform="colab",
        env="pusht",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        max_epochs=10,
        session_xray_episodes=16,
        session_eval_tasks=2,
        work_root=tmp_path / "cw",
        project_out_dir=tmp_path / "cd",
    )
    r_colab.run_dir.mkdir(parents=True, exist_ok=True)
    # No epoch checkpoint yet -> skips cleanly
    assert r_colab.run_session_diagnostics() is None

    (r_colab.run_dir / f"{r_colab.model_name}_epoch_2_object.ckpt").write_bytes(b"e2")
    (r_colab.run_dir / f"{r_colab.model_name}_epoch_10_object.ckpt").write_bytes(b"e10")
    ep_num, ep_path = r_colab._locate_latest_epoch_ckpt()
    assert ep_num == 10 and ep_path.name.endswith("_epoch_10_object.ckpt")

    # Mock Tier B and Tier A execution on paused Colab session
    write_train_status(r_colab.run_dir, status="paused", epoch=2, global_step=8000, max_epochs=10, reason="max_session_epochs", boundary="epoch_end")
    calls_made: list[tuple[str, str]] = []

    def fake_eval(*, ckpt_path, eval_out_dir, num_tasks, log_prefix="eval"):
        calls_made.append(("eval", f"{ckpt_path.name}:{num_tasks}"))
        eval_out_dir.mkdir(parents=True, exist_ok=True)
        (eval_out_dir / "metrics.yaml").write_text("success_rate: 0.5\n")
        return eval_out_dir

    def fake_xray(*, ckpt_path, xray_out, max_episodes, eval_out_dir=None):
        calls_made.append(("xray", f"{ckpt_path.name}:{max_episodes}"))
        xray_out.parent.mkdir(parents=True, exist_ok=True)
        xray_out.write_text(json.dumps(healthy_xray))
        return healthy_xray

    monkeypatch.setattr(r_colab, "_run_planning_eval_for_ckpt", fake_eval)
    monkeypatch.setattr(r_colab, "_run_probe_latents_for_ckpt", fake_xray)

    res1 = r_colab.run_session_diagnostics()
    assert res1 is not None and res1["tag"] == "epoch_10"
    assert calls_made == [
        ("eval", f"{r_colab.model_name}_epoch_10_object.ckpt:2"),
        ("xray", f"{r_colab.model_name}_epoch_10_object.ckpt:16"),
    ]
    # Re-running on same epoch reuses cache (0 duplicate calls!)
    res2 = r_colab.run_session_diagnostics()
    assert res2 is not None and len(calls_made) == 2

    # Completed Colab run skips interim diagnostics (full run_eval + run_xray run next)
    (r_colab.run_dir / f"{r_colab.model_name}_object.ckpt").write_bytes(b"final")
    write_train_status(r_colab.run_dir, status="completed", epoch=10, global_step=40000, max_epochs=10, boundary="completed")
    assert r_colab.run_session_diagnostics() is None

    # Completed Kaggle train/ run DOES diagnose final *_object.ckpt
    r_kag_train = ExperimentRunner(
        platform="kaggle",
        mode="train",
        env="fourroom",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        max_epochs=7,
        session_xray_episodes=16,
        session_eval_tasks=2,
        work_root=tmp_path / "kw",
    )
    r_kag_train.run_dir.mkdir(parents=True, exist_ok=True)
    (r_kag_train.run_dir / f"{r_kag_train.model_name}_object.ckpt").write_bytes(b"kag-final")
    write_train_status(r_kag_train.run_dir, status="completed", epoch=7, global_step=10000, max_epochs=7, boundary="completed")
    kag_calls: list[str] = []
    monkeypatch.setattr(
        r_kag_train,
        "_run_planning_eval_for_ckpt",
        lambda *, ckpt_path, eval_out_dir, num_tasks, log_prefix="eval": (
            kag_calls.append(f"eval:{ckpt_path.name}:{num_tasks}"),
            eval_out_dir.mkdir(parents=True, exist_ok=True),
            (eval_out_dir / "metrics.yaml").write_text("success_rate: 1.0\n"),
            eval_out_dir,
        )[-1],
    )
    monkeypatch.setattr(
        r_kag_train,
        "_run_probe_latents_for_ckpt",
        lambda *, ckpt_path, xray_out, max_episodes, eval_out_dir=None: (
            kag_calls.append(f"xray:{ckpt_path.name}:{max_episodes}"),
            xray_out.parent.mkdir(parents=True, exist_ok=True),
            xray_out.write_text(json.dumps(healthy_xray)),
            healthy_xray,
        )[-1],
    )
    res_kag = r_kag_train.run_session_diagnostics()
    assert res_kag is not None and res_kag["tag"] == "final"
    assert kag_calls == [
        f"eval:{r_kag_train.model_name}_object.ckpt:2",
        f"xray:{r_kag_train.model_name}_object.ckpt:16",
    ]


def test_resumable_distributed_sampler_mid_epoch_exact_no_duplicates():
    """M1: ResumableDistributedSampler visits exact unseen remaining batches across single-GPU and 2-rank DDP."""
    from torch.utils.data.distributed import DistributedSampler
    from utils import ResumableDistributedSampler

    class _IdxDataset(torch.utils.data.Dataset):
        def __init__(self, n: int):
            self.n = n

        def __len__(self):
            return self.n

        def __getitem__(self, idx):
            return int(idx)

    ds = _IdxDataset(64)
    batch_size = 8

    for world_size in (1, 2):
        # Verify Lightning sees ResumableDistributedSampler as a DistributedSampler (won't replace it)
        probe_sampler = ResumableDistributedSampler(ds, shuffle=True, seed=42, drop_last=True)
        assert isinstance(probe_sampler, DistributedSampler)

        for rank in range(world_size):
            base_sampler = ResumableDistributedSampler(
                ds, num_replicas=world_size, rank=rank, shuffle=True, seed=42, drop_last=True
            )
            base_sampler.set_epoch(0)
            base_batches = list(DataLoader(ds, batch_size=batch_size, sampler=base_sampler, drop_last=True))

            # Pause mid-epoch after k=2 batches
            k = 2
            seen_prefix = [b.tolist() for b in base_batches[:k]]

            resumed_sampler = ResumableDistributedSampler(
                ds,
                num_replicas=world_size,
                rank=rank,
                shuffle=True,
                seed=42,
                drop_last=True,
                resume_epoch=0,
                resume_sample_offset=k * batch_size,
            )
            assert len(resumed_sampler) == len(base_sampler)
            resumed_sampler.set_epoch(0)
            resumed_iter = list(
                DataLoader(ds, batch_size=batch_size, sampler=resumed_sampler, drop_last=True)
            )
            remaining = len(base_batches) - k
            resumed_tail = [b.tolist() for b in resumed_iter[:remaining]]

            assert resumed_tail == [b.tolist() for b in base_batches[k:]]
            all_seen = [x for b in (seen_prefix + resumed_tail) for x in b]
            assert len(all_seen) == len(set(all_seen)), "Duplicate samples processed on mid-epoch resume!"

            # Epoch 1 must resume normal unrotated shuffle order
            base_sampler.set_epoch(1)
            resumed_sampler.set_epoch(1)
            ep1_base = [b.tolist() for b in DataLoader(ds, batch_size=batch_size, sampler=base_sampler, drop_last=True)]
            ep1_resumed = [b.tolist() for b in DataLoader(ds, batch_size=batch_size, sampler=resumed_sampler, drop_last=True)]
            assert ep1_resumed == ep1_base
