"""Phase 5 Exit Criteria: Offline Latent X-Ray probe_latents.py, Kaggle notebook & Hydra configs."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re

import h5py
from hydra import compose, initialize_config_dir
import nbformat
import numpy as np
import pytest
import torch

from hjepa_utils import create_world_model
from scripts.probe_latents import run_probe_latents
from tests.test_phase3_pass2_unet import _make_nadijepa_cfg

ROOT = Path(__file__).resolve().parent.parent


def _write_pusht_val_h5(path: Path, n_eps: int = 6, ep_len: int = 45, img_size: int = 32) -> None:
    lengths = [ep_len] * n_eps
    offsets = np.cumsum([0] + lengths[:-1]).astype(np.int64)
    total = sum(lengths)
    rng = np.random.default_rng(42)

    pixels = rng.integers(0, 255, size=(total, img_size, img_size, 3), dtype=np.uint8)
    actions = rng.standard_normal((total, 2)).astype(np.float32)
    # Create smooth state trajectory with a block-motion onset halfway through each episode
    state = np.zeros((total, 7), dtype=np.float32)
    block_ori = np.zeros((total, 1), dtype=np.float32)
    for ep in range(n_eps):
        o = offsets[ep]
        t = np.linspace(0.0, 1.0, ep_len, dtype=np.float32)
        state[o : o + ep_len, 0] = t + 0.05 * ep
        state[o : o + ep_len, 1] = 0.5 * t
        # Block stays stationary for first half, then moves (simulating contact onset)
        mid = ep_len // 2
        state[o + mid : o + ep_len, 2] = np.linspace(0.0, 0.4, ep_len - mid)
        state[o + mid : o + ep_len, 3] = np.linspace(0.0, 0.2, ep_len - mid)
        state[o : o + ep_len, 5:7] = rng.standard_normal((ep_len, 2)).astype(np.float32) * 0.1
        block_ori[o : o + ep_len, 0] = np.sin(t)

    with h5py.File(path, "w") as f:
        f.create_dataset("ep_len", data=np.asarray(lengths, dtype=np.int64))
        f.create_dataset("ep_offset", data=offsets)
        f.create_dataset("pixels", data=pixels, chunks=(1, img_size, img_size, 3))
        f.create_dataset("action", data=actions)
        f.create_dataset("state", data=state)
        f.create_dataset("block_ori", data=block_ori)


def test_probe_latents_end_to_end_nadijepa(tmp_path: Path):
    torch.manual_seed(0)
    h5_path = tmp_path / "pusht_expert_val.h5"
    _write_pusht_val_h5(h5_path, n_eps=6, ep_len=45, img_size=32)

    cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    model, _ = create_world_model(cfg)
    for lvl in (1, 2):
        for block in model.get_level(lvl).predictor.predictor.transformer.layers:
            torch.nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.1)
    model.eval()

    ckpt_path = tmp_path / "pusht5k_nadijepa_l2_object.ckpt"
    torch.save(model, ckpt_path)

    pc_path = tmp_path / "planning_compute.json"
    pc_path.write_text(
        json.dumps(
            [
                {"level": 1, "hit_max_iters": [0], "estimated_tflops": 0.05},
                {"level": 2, "hit_max_iters": [1], "estimated_tflops": 0.02},
            ]
        )
    )
    out_json = tmp_path / "probe_xray.json"

    report = run_probe_latents(
        ckpt_path=ckpt_path,
        h5_path=h5_path,
        device="cpu",
        frameskip=5,
        max_episodes=6,
        max_horizon=6,
        gd_steps=4,
        planning_compute_path=pc_path,
        out_path=out_json,
    )

    assert out_json.is_file()
    assert report["dynamic_chunking"] is True
    assert report["episodes_evaluated"] == 6
    assert "agent_xy" in report["ridge_probes"]["level1"]["pre_proj"]
    assert "block_xy" in report["ridge_probes"]["level2"]["post_proj"]
    assert "block_ori" in report["ridge_probes"]["level1"]["post_proj"]
    assert "1" in report["open_loop_rollout"]["horizons"]
    assert np.isfinite(report["open_loop_rollout"]["mean_nmse"])
    assert "level1" in report["goal_monotonicity"] and "level2" in report["goal_monotonicity"]
    assert report["gd_landscape_audit"]["n_audited"] > 0
    assert report["gd_landscape_audit"]["hit_max_iters_fraction"] == pytest.approx(0.5)
    assert report["nadijepa_boundaries"]["enabled"] is True
    assert "level2" in report["nadijepa_boundaries"]["levels"]
    assert "dt1_fraction" in report["nadijepa_boundaries"]["levels"]["level2"]
    assert "dt_floor_fraction" in report["nadijepa_boundaries"]["levels"]["level2"]
    assert "dt_mode" in report["nadijepa_boundaries"]["levels"]["level2"]
    assert "motion_alignment" in report["nadijepa_boundaries"]
    assert report["nadijepa_boundaries"]["motion_alignment"]["moving_frames"] > 0
    assert report["nadijepa_boundaries"]["contact_alignment"]["onset_frames"] > 0


def test_kaggle_notebook_schema_syntax_and_guardrails():
    from scripts.generate_notebooks import generate_all_notebooks

    assert not (ROOT / "notebooks" / "kaggle_pusht5k_nadijepa.ipynb").exists()
    assert not (ROOT / "notebooks" / "kaggle" / "kaggle_pusht5k_nadijepa.ipynb").exists()
    assert not (ROOT / "notebooks" / "kaggle" / "kaggle_fourroom_nadijepa.ipynb").exists()
    assert not (ROOT / "notebooks" / "kaggle" / "fourroom").exists()

    # Zero drift & zero stale files across all 10 consolidated notebooks
    generate_all_notebooks(check=True)

    # Shared runner module operational guardrails
    runner_src = (ROOT / "scripts" / "notebook_runner.py").read_text()
    for forbidden in ("HF_TOKEN", "UserSecretsClient", "userdata", "UPLOAD_TO_HF", "HF_CKPT_REPO", "HfApi"):
        assert forbidden not in runner_src, f"Forbidden HF token/upload symbol in notebook_runner.py: {forbidden}"
    assert re.search(r"hf_[A-Za-z0-9]{20,}", runner_src) is None
    assert 'env.pop("PYTORCH_CUDA_ALLOC_CONF", None)' in runner_src
    assert "if not os.path.exists(self.venv_py):" in runner_src
    assert "scripts/data/download_dataset.py" in runner_src
    assert "probe_latents.py" in runner_src
    assert "lightning_resume/" in runner_src
    assert "TCPStore.cpp" in runner_src
    assert "memory.used,memory.total" in runner_src
    assert "_host_ram_gib" in runner_src and "_host_mem_status" in runner_src
    assert "loader.pin_memory=" in runner_src
    assert "zipfile.ZipFile" in runner_src
    assert "validate_resume_state" in runner_src
    assert "notebooks/kaggle/fourroom/" not in runner_src

    # 2 Kaggle end-to-end test notebooks ONLY (Stage 0 mini & fast E2E pipelines)
    expected_kaggle_test = {
        "fourroom_mini_e2e.ipynb": ('ENV = "fourroom"', 'DATASET_MODE = "fourroom_mini"', "TOTAL_TRANSITIONS = None", 'CLIP_START_STRIDE = 2'),
        "pusht10k_e2e.ipynb": ('ENV = "pusht"', 'DATASET_MODE = "pusht10k"', "TOTAL_TRANSITIONS = None", 'CLIP_START_STRIDE = 3'),
    }
    actual_kaggle_files = sorted(str(p.relative_to(ROOT / "notebooks" / "kaggle")) for p in (ROOT / "notebooks" / "kaggle").rglob("*.ipynb"))
    assert actual_kaggle_files == ["test/fourroom_mini_e2e.ipynb", "test/pusht10k_e2e.ipynb"]
    for nb_name, (exp_env, exp_ds, exp_trans, exp_stride) in expected_kaggle_test.items():
        nb_path = ROOT / "notebooks" / "kaggle" / "test" / nb_name
        nb = nbformat.read(nb_path, as_version=4)
        nbformat.validate(nb)

        code_cells = [c for c in nb.cells if c.cell_type == "code"]
        assert len(code_cells) == 10, f"test/{nb_name}: expected 10 code cells"

        full_source = "\n".join(c.source for c in code_cells)
        for idx, cell in enumerate(code_cells):
            ast.parse(cell.source, filename=f"kaggle_test_{nb_name}_cell_{idx}")

        for forbidden in ("HF_TOKEN", "UserSecretsClient", "UPLOAD_TO_HF", "HF_CKPT_REPO", "HfApi"):
            assert forbidden not in full_source
        assert re.search(r"hf_[A-Za-z0-9]{20,}", full_source) is None
        for clutter in ("RUN_SMOKE_TEST", "SMOKE_DATASET_MODE", "LIMIT_TRAIN_BATCHES", "dl_script"):
            assert clutter not in full_source
        assert "ExperimentRunner" in full_source
        assert 'mode="full"' in full_source
        assert "total_transitions=TOTAL_TRANSITIONS" in full_source
        assert "extra_eval_overrides=EXTRA_EVAL_OVERRIDES" in full_source
        assert exp_env in code_cells[0].source
        assert exp_ds in code_cells[0].source
        assert exp_trans in code_cells[0].source
        assert exp_stride in code_cells[0].source
        assert "MAX_SESSION_MINUTES = None" in code_cells[0].source
        assert "SKIP_TRAINING = False" in code_cells[0].source
        assert "EXTRA_EVAL_OVERRIDES = ()" in code_cells[0].source
        assert "runner.setup_env()" in code_cells[1].source
        assert 'REPO_DIR = Path("/tmp/nadiJEPA") if IS_KAGGLE' in code_cells[1].source
        assert "runner.validate_resume_state()" in code_cells[2].source
        assert "runner.restore_kaggle_input()" in code_cells[2].source
        assert "runner.run_preflight_tests()" in code_cells[3].source
        assert "runner.download_data()" in code_cells[4].source
        assert "runner.train()" in code_cells[5].source
        assert "runner.run_session_diagnostics()" in code_cells[6].source
        assert "runner.run_eval()" in code_cells[7].source
        assert "runner.run_xray(" in code_cells[8].source
        assert "runner.package_and_summarize(" in code_cells[9].source

    # Verify download_data() has no hidden validate_resume_state() or _copy_kaggle_input_artifacts()
    import inspect
    from scripts.notebook_runner import ExperimentRunner

    dl_src = inspect.getsource(ExperimentRunner.download_data)
    assert "validate_resume_state" not in dl_src
    assert "_copy_kaggle_input_artifacts" not in dl_src
    assert "restore_kaggle_input" not in dl_src


def test_colab_notebook_schema_syntax_and_guardrails():
    assert not (ROOT / "notebooks" / "colab" / "colab_pusht_nadijepa.ipynb").exists()
    assert not (ROOT / "notebooks" / "colab" / "fourroom" / "fourroom_nadijepa.ipynb").exists()
    assert not (ROOT / "notebooks" / "colab" / "pusht" / "pusht_nadijepa.ipynb").exists()

    actual_colab_files = sorted(
        str(p.relative_to(ROOT / "notebooks" / "colab"))
        for p in (ROOT / "notebooks" / "colab").rglob("*.ipynb")
    )
    assert actual_colab_files == [
        "ant/ant_eval.ipynb",
        "ant/ant_train.ipynb",
        "cube/cube_eval.ipynb",
        "cube/cube_train.ipynb",
        "fourroom/fourroom_eval.ipynb",
        "fourroom/fourroom_train.ipynb",
        "pusht/pusht_eval.ipynb",
        "pusht/pusht_train.ipynb",
    ]

    expected_envs = [
        ("fourroom", "fourroom_full"),
        ("pusht", "pusht_full"),
        ("ant", "ant_full"),
        ("cube", "cube_full"),
    ]
    for colab_env, exp_ds in expected_envs:
        # 1. Colab Train notebook (9 code cells, mode="train", no full eval/xray)
        train_path = ROOT / "notebooks" / "colab" / colab_env / f"{colab_env}_train.ipynb"
        train_nb = nbformat.read(train_path, as_version=4)
        nbformat.validate(train_nb)
        train_cells = [c for c in train_nb.cells if c.cell_type == "code"]
        assert len(train_cells) == 9, f"{colab_env}_train: expected 9 code cells"
        train_src = "\n".join(c.source for c in train_cells)
        for idx, cell in enumerate(train_cells):
            ast.parse(cell.source, filename=f"colab_{colab_env}_train_cell_{idx}")

        tc1 = train_cells[0].source
        for expected in (
            "NOTEBOOK_START_TIME",
            "NOTEBOOK_START_STR",
            "FRACTION_TRAIN_TIMES",
            "torch.cuda.get_device_name(0)",
            "from google.colab import drive",
            "drive.mount('/content/drive', force_remount=False)",
        ):
            assert expected in tc1, f"Missing startup check in Colab {colab_env}_train Cell 1: {expected}"

        tc2 = train_cells[1].source
        assert "def " not in tc2
        for expected in (
            'ARM = "6_nadijepa_l2"',
            "1b_varclip_s3_l2",
            f'DATASET_MODE = "{exp_ds}"',
            'MAX_EPOCHS = "auto"',
            'CLIP_START_STRIDE = "auto"',
            'RESUME_MODE = "fresh"',
            "SESSION_XRAY_EPISODES = 16",
            "SESSION_EVAL_TASKS = 2",
            'PRECISION = "auto"',
            'NUM_WORKERS = "auto"',
            'DRIVE_OUTPUT_SUBDIR = "Document/research/nadiJEPA"',
        ):
            assert expected in tc2, f"Missing expected config knob in Colab {colab_env}_train Cell 2: {expected}"
        for clutter in ("RUN_SMOKE_TEST", "SMOKE_DATASET_MODE", "SMOKE_TRAIN_BATCHES", "LIMIT_TRAIN_BATCHES", "dl_script"):
            assert clutter not in train_src
        assert "Document/research/nadiJEPA" in train_src
        assert "foveaJEPA" not in train_src
        for forbidden in ("HF_TOKEN", "UserSecretsClient", "userdata", "UPLOAD_TO_HF", "HF_CKPT_REPO", "HfApi"):
            assert forbidden not in train_src
        assert re.search(r"hf_[A-Za-z0-9]{20,}", train_src) is None

        assert "ExperimentRunner" in train_src
        assert 'mode="train"' in train_src and "arm=ARM" in train_src and f'env="{colab_env}"' in train_src
        assert "runner.setup_env()" in train_cells[2].source
        assert "runner.validate_resume_state()" in train_cells[3].source
        assert "runner.run_preflight_tests()" in train_cells[4].source
        assert "runner.download_data()" in train_cells[5].source
        assert "runner.train(" in train_cells[6].source
        assert "runner.run_session_diagnostics()" in train_cells[7].source
        assert "runner.summarize_train_session(" in train_cells[8].source
        assert "runner.run_eval(" not in train_src
        assert "runner.run_xray(" not in train_src

        # 2. Colab Eval notebook (9 code cells, mode="eval", detailed compute/X-Ray report, no training)
        eval_path = ROOT / "notebooks" / "colab" / colab_env / f"{colab_env}_eval.ipynb"
        eval_nb = nbformat.read(eval_path, as_version=4)
        nbformat.validate(eval_nb)
        eval_cells = [c for c in eval_nb.cells if c.cell_type == "code"]
        assert len(eval_cells) == 9, f"{colab_env}_eval: expected 9 code cells"
        eval_src = "\n".join(c.source for c in eval_cells)
        for idx, cell in enumerate(eval_cells):
            ast.parse(cell.source, filename=f"colab_{colab_env}_eval_cell_{idx}")

        ec1 = eval_cells[0].source
        for expected in (
            "NOTEBOOK_START_TIME",
            "NOTEBOOK_START_STR",
            "torch.cuda.get_device_name(0)",
            "from google.colab import drive",
            "drive.mount('/content/drive', force_remount=False)",
        ):
            assert expected in ec1, f"Missing startup check in Colab {colab_env}_eval Cell 1: {expected}"

        ec2 = eval_cells[1].source
        assert "def " not in ec2
        for expected in (
            'ARM = "6_nadijepa_l2"',
            "1b_varclip_s3_l2",
            f'DATASET_MODE = "{exp_ds}"',
            "EVAL_NUM_TASKS = 50",
            "PROBE_MAX_EPISODES = 40",
            "THRESHOLD_MULTIPLIER = 1.0",
            "EXTRA_EVAL_OVERRIDES = ()",
            'EVAL_TAG_SUFFIX = ""',
            "RUN_EVERY_STEP_REPLAN = False",
            "SLIDER_SWEEP = ()",
            'DRIVE_OUTPUT_SUBDIR = "Document/research/nadiJEPA"',
        ):
            assert expected in ec2, f"Missing expected config knob in Colab {colab_env}_eval Cell 2: {expected}"
        for clutter in ("RUN_SMOKE_TEST", "SMOKE_DATASET_MODE", "SMOKE_TRAIN_BATCHES", "LIMIT_TRAIN_BATCHES", "dl_script"):
            assert clutter not in eval_src
        for forbidden in ("HF_TOKEN", "UserSecretsClient", "userdata", "UPLOAD_TO_HF", "HF_CKPT_REPO", "HfApi"):
            assert forbidden not in eval_src
        assert re.search(r"hf_[A-Za-z0-9]{20,}", eval_src) is None

        assert "ExperimentRunner" in eval_src
        assert 'mode="eval"' in eval_src and "arm=ARM" in eval_src and f'env="{colab_env}"' in eval_src
        assert "extra_eval_overrides=EXTRA_EVAL_OVERRIDES" in eval_src
        assert "runner.setup_env()" in eval_cells[2].source
        assert "runner.validate_resume_state()" in eval_cells[3].source
        assert "runner.run_preflight_tests()" in eval_cells[4].source
        assert "runner.download_data()" in eval_cells[5].source
        assert "runner.run_eval_suite(" in eval_cells[6].source
        assert "runner.run_xray(" in eval_cells[7].source
        assert "runner.print_detailed_eval_report(" in eval_cells[7].source
        assert "runner.package_and_summarize(" in eval_cells[8].source
        assert "runner.train(" not in eval_src


def test_detailed_eval_report_and_planning_compute_summary(tmp_path: Path, capsys):
    from scripts.notebook_runner import (
        ExperimentRunner,
        format_detailed_eval_report,
        summarize_planning_compute,
    )

    eval_dir = tmp_path / "planning_eval_n4"
    eval_dir.mkdir(parents=True)
    (eval_dir / "metrics.yaml").write_text(
        "\n".join(
            [
                "success_rate: 75.0",
                "steps_to_success_success_only: 142.5",
                "evaluation_time: 120.0",
                "threshold_multiplier: 1.0",
                "episode_successes:",
                "- true",
                "- false",
                "- true",
                "- true",
                "eval_taus:",
                "  level2: 0.0952",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    solve_records = [
        {
            "level": 1,
            "horizon": 4,
            "n_iters": [20],
            "hit_max_iters": [0],
            "estimated_tflops": 2.0,
            "wall_clock": 1.5,
        },
        {
            "level": 1,
            "horizon": 5,
            "n_iters": [30],
            "hit_max_iters": [1],
            "estimated_tflops": 2.0,
            "wall_clock": 1.5,
        },
        {
            "level": 2,
            "horizon": 8,
            "n_iters": [25],
            "hit_max_iters": [0],
            "estimated_tflops": 6.0,
            "wall_clock": 3.0,
            "wake_reason": "init",
        },
        {
            "level": 2,
            "horizon": 7,
            "n_iters": [35],
            "hit_max_iters": [0],
            "estimated_tflops": 6.0,
            "wall_clock": 3.0,
            "wake_reason": "router",
        },
        {
            "level": 2,
            "horizon": 6,
            "n_iters": [40],
            "hit_max_iters": [1],
            "estimated_tflops": 6.0,
            "wall_clock": 3.0,
            "wake_reason": "sched",
        },
    ]
    (eval_dir / "planning_compute.json").write_text(json.dumps(solve_records), encoding="utf-8")

    compute = summarize_planning_compute(eval_dir)
    assert compute["num_episodes"] == 4
    assert compute["total_tflops"] == pytest.approx(22.0)
    assert compute["tflops_per_ep"] == pytest.approx(5.5)
    assert compute["levels"][1]["total_calls"] == 2
    assert compute["levels"][1]["calls_per_ep"] == pytest.approx(0.5)
    assert compute["levels"][1]["mean_horizon"] == pytest.approx(4.5)
    assert compute["levels"][2]["total_calls"] == 3
    assert compute["levels"][2]["wakeup_rate"] == pytest.approx(1.5)
    assert compute["levels"][2]["tflops_per_ep"] == pytest.approx(4.5)
    assert compute["levels"][2]["router_participating_frac"] == pytest.approx(0.5)

    xray_path = tmp_path / "probe_xray_n4.json"
    xray_payload = {
        "open_loop_rollout": {"mean_nmse": 0.105},
        "goal_monotonicity": {
            "level1": {"spearman_rho": 0.93, "pearson_r": 0.89},
            "level2": {"spearman_rho": 0.90, "pearson_r": 0.85},
        },
        "gd_landscape_audit": {
            "cost_gt_mean": 0.08,
            "gd_final_mean": 0.05,
            "init_grad_norm_mean": 0.25,
            "gt_planned_cosine_mean": 0.72,
            "hit_max_iters_fraction": 0.05,
        },
        "ridge_probes": {
            "level1": {
                "pre_proj": {"xy": {"r2": 0.96}, "distractor0_xy": {"r2": 0.88}},
                "post_proj": {"xy": {"r2": 0.92}, "distractor0_xy": {"r2": 0.14}},
            },
            "level2": {"post_proj": {"xy": {"r2": 0.89}, "distractor0_xy": {"r2": -1.2}}},
        },
        "nadijepa_boundaries": {
            "enabled": True,
            "levels": {
                "level2": {
                    "tau": 0.11,
                    "mean_boundary_rate": 0.33,
                    "mean_chunk_dt": 3.01,
                    "dt1_fraction": 0.0,
                    "dt_2_to_5_fraction": 0.88,
                    "dt_ge_10_fraction": 0.03,
                }
            },
            "motion_alignment": {
                "moving_boundary_rate": 0.35,
                "pause_boundary_rate": 0.10,
                "turn_boundary_rate": 0.45,
                "straight_boundary_rate": 0.25,
                "turn_over_straight_ratio": 1.80,
                "turn_frames": 100,
                "straight_frames": 200,
                "speed_score_spearman": 0.41,
                "moving_chunks": {"mean_dt": 2.95, "dt1_fraction": 0.0},
                "pause_chunks": {"mean_dt": 5.50},
            },
            "distractor_teleport_immunity": {
                "teleport_boundary_rate": 0.28,
                "non_teleport_boundary_rate": 0.24,
            },
        },
    }
    xray_path.write_text(json.dumps(xray_payload), encoding="utf-8")

    report = format_detailed_eval_report(eval_dir, xray_path)
    assert "75.0% (3/4 solved)" in report
    assert "5.50 TFLOPs/ep" in report
    assert "router-driven(post-init)=50.0%" in report
    assert "Open-Loop NMSE" in report and "0.1050" in report
    assert "Linear Ridge Probes (R^2):" in report
    assert "TURN/STR=1.80x" in report
    assert "[OK" in report

    # Verify ExperimentRunner.print_detailed_eval_report saves report file and mode='eval' sets skip_training
    r_eval = ExperimentRunner(
        platform="colab",
        mode="eval",
        env="fourroom",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        eval_num_tasks=4,
        work_root=tmp_path / "cw",
        project_out_dir=tmp_path / "cd",
    )
    assert r_eval.skip_training is True
    r_eval.print_detailed_eval_report(eval_out_dir=eval_dir, xray_path=xray_path)
    assert (r_eval.run_dir / "eval_report_n4.txt").is_file()

    # Verify Colab train summarize_train_session emits Colab-specific Drive & *_eval.ipynb messages
    r_train = ExperimentRunner(
        platform="colab",
        mode="train",
        env="pusht",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        work_root=tmp_path / "cw2",
        project_out_dir=tmp_path / "cd2",
    )
    r_train.run_dir.mkdir(parents=True, exist_ok=True)
    (r_train.run_dir / "train_status.json").write_text(
        json.dumps({"status": "paused", "reason": "max_session_epochs", "epoch": 2, "max_epochs": 9, "global_step": 100}),
        encoding="utf-8",
    )
    capsys.readouterr()
    r_train.summarize_train_session(session_start_time=0.0, session_start_str="2026-12-14 00:00:00")
    out_paused = capsys.readouterr().out
    assert "Google Drive" in out_paused and "Kaggle" not in out_paused

    (r_train.run_dir / "train_status.json").write_text(
        json.dumps({"status": "completed", "reason": "finished", "epoch": 9, "max_epochs": 9, "global_step": 900}),
        encoding="utf-8",
    )
    (r_train.run_dir / "pushtfull_6_nadijepa_l2_object.ckpt").write_bytes(b"ckpt")
    r_train.summarize_train_session(session_start_time=0.0, session_start_str="2026-12-14 00:00:00")
    out_done = capsys.readouterr().out
    assert "notebooks/colab/pusht/pusht_eval.ipynb" in out_done


def test_experiment_runner_paths_step_limits_and_commands(tmp_path: Path):
    from scripts.notebook_runner import ExperimentRunner, parse_step_limit

    assert parse_step_limit("all") is None
    assert parse_step_limit(None) is None
    assert parse_step_limit(100) == 100
    assert parse_step_limit("50") == 50
    for bad in (0, -5, True, "invalid"):
        with pytest.raises(ValueError):
            parse_step_limit(bad)

    # 1. Colab Push-T full run vs partial step-capped test run isolation
    r_full = ExperimentRunner(
        platform="colab",
        env="pusht",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        dataset_mode="pusht_full",
        train_steps_per_epoch="all",
        val_steps_per_epoch="all",
        threshold_multiplier=1.25,
        work_root=tmp_path / "colab_work",
        project_out_dir=tmp_path / "colab_drive",
    )
    assert r_full.data_dir.name == "hjepa_data_pusht_full"
    assert r_full.model_name == "pushtfull_6_nadijepa_l2"
    assert any("nadi_plan.threshold_multiplier=1.25" in x for x in r_full.eval_overrides)
    assert any("nadi_plan.eval_calibration_dataset=" in x and "pusht_expert_val.h5" in x for x in r_full.eval_overrides)
    cmd_1gpu, env_1gpu = r_full.build_train_command(n_gpus=1)
    assert "loader.batch_size=128" in cmd_1gpu
    assert "+trainer.limit_train_batches=" not in " ".join(cmd_1gpu)
    assert "NCCL_P2P_DISABLE" not in env_1gpu
    assert "PYTORCH_CUDA_ALLOC_CONF" not in env_1gpu

    r_test = ExperimentRunner(
        platform="colab",
        env="pusht",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        dataset_mode="pusht5k",
        max_epochs=1,
        train_steps_per_epoch=100,
        val_steps_per_epoch=10,
        work_root=tmp_path / "colab_work",
        project_out_dir=tmp_path / "colab_drive",
    )
    assert r_test.data_dir.name == "hjepa_data_pusht5k"
    assert r_test.model_name == "pusht5k_6_nadijepa_l2_s100"
    cmd_test, _ = r_test.build_train_command(n_gpus=1)
    assert "+trainer.limit_train_batches=100" in cmd_test
    assert "+trainer.limit_val_batches=10" in cmd_test
    assert "resume_mode=fresh" in cmd_test
    assert "resume_every_n_minutes=15.0" in cmd_test

    # 1b. Colab FourRoom full run (bf16-mixed L4/A100 target)
    r_colab_fr = ExperimentRunner(
        platform="colab",
        env="fourroom",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        dataset_mode="fourroom_full",
        work_root=tmp_path / "colab_work",
        project_out_dir=tmp_path / "colab_drive",
    )
    assert r_colab_fr.data_dir.name == "hjepa_data_fourroom_full"
    assert r_colab_fr.model_name == "fourroom_6_nadijepa_l2"
    assert r_colab_fr.max_epochs == 7
    assert r_colab_fr.clip_start_stride == 3
    cmd_fr_colab, _ = r_colab_fr.build_train_command(n_gpus=1)
    assert "loader.batch_size=128" in cmd_fr_colab
    assert "trainer.precision=auto" in cmd_fr_colab
    assert "data.dataset.clip_start_stride=3" in cmd_fr_colab

    # 1c. Colab AntMaze & Cube full runs (FusionEncoder grad_checkpointing vs standard ProjectedEncoder)
    r_colab_ant = ExperimentRunner(
        platform="colab",
        mode="train",
        env="ant",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        dataset_mode="ant_full",
        work_root=tmp_path / "colab_work",
        project_out_dir=tmp_path / "colab_drive",
    )
    assert r_colab_ant.data_dir.name == "hjepa_data_ant_full"
    assert r_colab_ant.model_name == "ant_6_nadijepa_l2"
    assert r_colab_ant.max_epochs == 5
    cmd_ant, _ = r_colab_ant.build_train_command(n_gpus=1)
    assert "level1.encoder.pixel_encoder.encoder.grad_checkpointing=auto" in cmd_ant

    r_colab_cube = ExperimentRunner(
        platform="colab",
        mode="train",
        env="cube",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        dataset_mode="cube_full",
        work_root=tmp_path / "colab_work",
        project_out_dir=tmp_path / "colab_drive",
    )
    assert r_colab_cube.data_dir.name == "hjepa_data_cube_full"
    assert r_colab_cube.model_name == "cube_6_nadijepa_l2"
    assert r_colab_cube.max_epochs == 8
    cmd_cube, _ = r_colab_cube.build_train_command(n_gpus=1)
    assert "level1.encoder.grad_checkpointing=auto" in cmd_cube

    # 2. Kaggle FourRoom 2-GPU DDP command & Arm 5 / Arm 1a behavior
    r_kag = ExperimentRunner(
        platform="kaggle",
        env="fourroom",
        arm="4b_uncalibrated_l2",
        repo_dir=ROOT,
        work_root=tmp_path / "kag_work",
    )
    cmd_2gpu, env_2gpu = r_kag.build_train_command(n_gpus=2)
    assert "loader.batch_size=64" in cmd_2gpu
    assert "+trainer.strategy=ddp" in cmd_2gpu
    assert env_2gpu["NCCL_P2P_DISABLE"] == "1"
    assert "nadijepa.calibrate_thresholds=false" in cmd_2gpu
    assert "nadijepa.use_split_temp_sigmoid=false" not in cmd_2gpu

    r_arm5 = ExperimentRunner(
        platform="kaggle",
        env="fourroom",
        arm="5_every_step_replan_l2",
        repo_dir=ROOT,
        work_root=tmp_path / "kag_work",
    )
    assert r_arm5.skip_training is True
    assert r_arm5.model_name == "fourroom_6_nadijepa_l2"
    assert "nadi_plan.every_step_replan=true" in r_arm5.eval_overrides

    r_1a = ExperimentRunner(
        platform="kaggle",
        env="fourroom",
        arm="1a_baseline_l2",
        repo_dir=ROOT,
        train_from_scratch=False,
        work_root=tmp_path / "kag_work",
    )
    assert r_1a.is_official_1a is True and r_1a.skip_training is True
    assert r_1a.model_name == "fourroom_hjepa_l2"

    # 3. FourRoom mini (250k transitions) isolates checkpoint dir and appends total_transitions override
    r_fr_mini = ExperimentRunner(
        platform="kaggle",
        mode="train",
        env="fourroom",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        dataset_mode="fourroom_mini",
        clip_start_stride=2,
        max_epochs=10,
        work_root=tmp_path / "kag_work_mini",
    )
    assert r_fr_mini.model_name == "fourroommini_6_nadijepa_l2"
    cmd_mini, _ = r_fr_mini.build_train_command(n_gpus=2)
    assert "data.dataset.total_transitions=250000" in cmd_mini
    assert "data.dataset.clip_start_stride=2" in cmd_mini
    assert "trainer.max_epochs=10" in cmd_mini

    r_fr_mini_arm5 = ExperimentRunner(
        platform="kaggle",
        mode="eval",
        env="fourroom",
        arm="5_every_step_replan_l2",
        repo_dir=ROOT,
        dataset_mode="fourroom_mini",
        work_root=tmp_path / "kag_work_mini",
    )
    assert r_fr_mini_arm5.model_name == "fourroommini_6_nadijepa_l2"

    # Parameterized "auto" resolution for max_epochs and clip_start_stride
    r_auto_pusht = ExperimentRunner(
        platform="colab",
        env="pusht",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        max_epochs="auto",
        clip_start_stride="auto",
        work_root=tmp_path / "colab_auto",
        project_out_dir=tmp_path / "colab_auto_drv",
    )
    assert r_auto_pusht.max_epochs == 9 and r_auto_pusht.clip_start_stride == 3

    r_auto_1a = ExperimentRunner(
        platform="kaggle",
        mode="train",
        env="fourroom",
        arm="1a_baseline_l2",
        repo_dir=ROOT,
        train_from_scratch=True,
        max_epochs="auto",
        clip_start_stride="auto",
        work_root=tmp_path / "kag_auto_1a",
    )
    assert r_auto_1a.max_epochs == 7 and r_auto_1a.clip_start_stride == 1

    # 4. Kaggle end-to-end test mode ("full") with explicit total_transitions sub-capping
    r_kag_fr_e2e = ExperimentRunner(
        platform="kaggle",
        mode="full",
        env="fourroom",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        dataset_mode="fourroom_mini",
        total_transitions=100_000,
        clip_start_stride=2,
        max_epochs=7,
        work_root=tmp_path / "kag_e2e_fr",
    )
    assert r_kag_fr_e2e.model_name == "fourroommini_6_nadijepa_l2_n100000"
    cmd_fr_e2e, _ = r_kag_fr_e2e.build_train_command(n_gpus=2)
    assert "data.dataset.total_transitions=100000" in cmd_fr_e2e
    assert "+trainer.strategy=ddp" in cmd_fr_e2e

    r_kag_pusht_e2e = ExperimentRunner(
        platform="kaggle",
        mode="full",
        env="pusht",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        dataset_mode="pusht5k",
        total_transitions=10_000,
        clip_start_stride=3,
        max_epochs=5,
        work_root=tmp_path / "kag_e2e_pt",
    )
    assert r_kag_pusht_e2e.data_dir.name == "hjepa_data"
    assert r_kag_pusht_e2e.model_name == "pusht5k_6_nadijepa_l2_n10000"
    cmd_pt_e2e, _ = r_kag_pusht_e2e.build_train_command(n_gpus=2)
    assert "+data.dataset.total_transitions=10000" in cmd_pt_e2e
    assert "+trainer.strategy=ddp" in cmd_pt_e2e

    r_kag_pusht10k = ExperimentRunner(
        platform="kaggle",
        mode="full",
        env="pusht",
        arm="6_nadijepa_l2",
        repo_dir=ROOT,
        dataset_mode="pusht10k",
        total_transitions=None,
        clip_start_stride=3,
        max_epochs=3,
        work_root=tmp_path / "kag_e2e_pt10k",
    )
    assert r_kag_pusht10k.model_name == "pusht10k_6_nadijepa_l2"
    cmd_pt10k, _ = r_kag_pusht10k.build_train_command(n_gpus=2)
    assert not any("total_transitions" in x for x in cmd_pt10k)
    assert "trainer.max_epochs=3" in cmd_pt10k
    assert "+trainer.strategy=ddp" in cmd_pt10k


@pytest.mark.parametrize(
    "config_name,expected_env",
    [
        ("pusht_hjepa_l2", "pusht"),
        ("pusht_hjepa_varclip_l2", "pusht"),
        ("pusht_hjepa_varclip_s3_l2", "pusht"),
        ("pusht_hjepa_varclip_l3", "pusht"),
        ("pusht_nadijepa_l2", "pusht"),
        ("pusht_nadijepa_l3", "pusht"),
        ("fourroom_hjepa_l2", "fourroom"),
        ("fourroom_hjepa_varclip_l2", "fourroom"),
        ("fourroom_hjepa_varclip_s3_l2", "fourroom"),
        ("fourroom_hjepa_varclip_l3", "fourroom"),
        ("fourroom_nadijepa_l2", "fourroom"),
        ("fourroom_nadijepa_l3", "fourroom"),
        ("ant_hjepa_l2", "ant"),
        ("ant_hjepa_varclip_l2", "ant"),
        ("ant_hjepa_varclip_s3_l2", "ant"),
        ("ant_hjepa_varclip_l3", "ant"),
        ("ant_nadijepa_l2", "ant"),
        ("ant_nadijepa_l3", "ant"),
        ("cube_hjepa_l2", "cube"),
        ("cube_hjepa_varclip_l2", "cube"),
        ("cube_hjepa_varclip_s3_l2", "cube"),
        ("cube_hjepa_varclip_l3", "cube"),
        ("cube_nadijepa_l2", "cube"),
        ("cube_nadijepa_l3", "cube"),
    ],
)
def test_hydra_train_configs_compose_cleanly(config_name: str, expected_env: str):
    from omegaconf import OmegaConf

    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)
    cfg_dir = str((ROOT / "h_jepa" / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name=config_name)
        assert cfg.env == expected_env
        if expected_env == "ant":
            assert cfg.level1.encoder.pixel_encoder.encoder.use_mask_token is False
        else:
            assert cfg.level1.encoder.use_mask_token is False


@pytest.mark.parametrize(
    "config_name,expected_env_name",
    [
        ("pusht_l2", "swm/PushT-v1"),
        ("pusht_varclip_l2", "swm/PushT-v1"),
        ("pusht_varclip_s3_l2", "swm/PushT-v1"),
        ("pusht_varclip_l3", "swm/PushT-v1"),
        ("pusht_nadijepa_l2", "swm/PushT-v1"),
        ("pusht_nadijepa_l3", "swm/PushT-v1"),
        ("fourroom_l2", "swm/FourRoomDistractors-v0"),
        ("fourroom_varclip_l2", "swm/FourRoomDistractors-v0"),
        ("fourroom_varclip_s3_l2", "swm/FourRoomDistractors-v0"),
        ("fourroom_varclip_l3", "swm/FourRoomDistractors-v0"),
        ("fourroom_nadijepa_l2", "swm/FourRoomDistractors-v0"),
        ("fourroom_nadijepa_l3", "swm/FourRoomDistractors-v0"),
        ("ant_l2", "swm/OGBAntMaze-v0"),
        ("ant_varclip_l2", "swm/OGBAntMaze-v0"),
        ("ant_varclip_s3_l2", "swm/OGBAntMaze-v0"),
        ("ant_varclip_l3", "swm/OGBAntMaze-v0"),
        ("ant_nadijepa_l2", "swm/OGBAntMaze-v0"),
        ("ant_nadijepa_l3", "swm/OGBAntMaze-v0"),
        ("cube_l2", "swm/OGBCube-v0"),
        ("cube_varclip_l2", "swm/OGBCube-v0"),
        ("cube_varclip_s3_l2", "swm/OGBCube-v0"),
        ("cube_varclip_l3", "swm/OGBCube-v0"),
        ("cube_nadijepa_l2", "swm/OGBCube-v0"),
        ("cube_nadijepa_l3", "swm/OGBCube-v0"),
    ],
)
def test_hydra_eval_configs_compose_cleanly(config_name: str, expected_env_name: str):
    from planning_eval import load_eval_config

    cfg_dir = str((ROOT / "h_jepa" / "config" / "eval").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name=config_name)
        assert cfg.world.env_name == expected_env_name

        # PlanningEvalCallback calls load_eval_config() INSIDE an active Hydra context!
        loaded = load_eval_config(config_name=config_name)
        assert loaded.world.env_name == expected_env_name
        assert "solvers" in loaded.solver
        assert "eval_budget" in loaded.eval
        if "nadijepa" in config_name:
            assert "nadi_plan" in loaded
            assert int(loaded.hierarchical_plan_config.receding_horizon) == 1
        if "varclip" in config_name:
            assert int(loaded.hierarchical_plan_config.receding_horizon) == 1
        if "nadijepa" in config_name or "varclip" in config_name:
            if config_name.endswith("_l2"):
                assert int(loaded.solver.solvers.level2.num_samples) == 100
            else:
                assert int(loaded.solver.solvers.level3.num_samples) == 100
                if config_name.startswith(("fourroom_", "ant_", "cube_")):
                    assert int(loaded.solver.solvers.level2.num_samples) == 100
        if config_name == "pusht_l2":
            assert int(loaded.solver.solvers.level2.num_samples) == 400
        if config_name == "fourroom_l2":
            assert int(loaded.solver.solvers.level2.num_samples) == 800
        if config_name == "pusht_varclip_l3":
            assert float(loaded.hierarchical_plan_config.level2.action_cost_weight) == pytest.approx(0.2)
        if config_name.startswith("fourroom_nadijepa"):
            assert float(loaded.hierarchical_plan_config.level1.action_cost_weight) == pytest.approx(0.0)
            assert loaded.hierarchical_plan_config.level2.horizon_one_goal_cost_space == "upper"


def test_arm1b_and_nadijepa_train_configs_aligned():
    from omegaconf import OmegaConf

    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)
    cfg_dir = str((ROOT / "h_jepa" / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        for name in (
            "pusht_hjepa_varclip_l2",
            "pusht_hjepa_varclip_l3",
            "pusht_nadijepa_l2",
            "pusht_nadijepa_l3",
            "fourroom_hjepa_varclip_l2",
            "fourroom_hjepa_varclip_l3",
            "fourroom_nadijepa_l2",
            "fourroom_nadijepa_l3",
            "ant_hjepa_varclip_l2",
            "ant_hjepa_varclip_l3",
            "ant_nadijepa_l2",
            "ant_nadijepa_l3",
            "cube_hjepa_varclip_l2",
            "cube_hjepa_varclip_l3",
            "cube_nadijepa_l2",
            "cube_nadijepa_l3",
        ):
            cfg = compose(config_name=name)
            assert float(cfg.optimizer.warmup_ratio) == pytest.approx(0.01)
            assert float(cfg.optimizer.lr) == pytest.approx(8.0e-5)
            assert float(cfg.level1.lr) == pytest.approx(8.0e-5)
            assert cfg.level1.predictor.use_rope is True
            assert cfg.level2.predictor.use_rope is True
            assert float(cfg.level2.lr) == pytest.approx(1.5e-5)
            if name.startswith("ant_"):
                assert cfg.level1.encoder.pixel_encoder.projector.norm == "batchnorm"
            else:
                assert cfg.level1.encoder.projector.norm == "batchnorm"
            assert cfg.level1.predictor.projector.norm == "batchnorm"
            assert cfg.level2.predictor.projector.norm == "batchnorm"
            if int(cfg.num_levels) >= 3:
                assert cfg.level3.predictor.projector.norm == "batchnorm"
            expected_t1 = 24 if int(cfg.num_levels) >= 3 else 16
            assert int(cfg.data.dataset.max_level1_frames) == expected_t1
            assert int(cfg.data.dataset.clip_start_stride) == 3
            if "nadijepa" in name:
                assert cfg.nadijepa.router_type == "momentum_surprise"
                assert int(cfg.nadijepa.min_chunk_dt) == 2
                assert float(cfg.nadijepa.surprise_weight) == pytest.approx(0.5)
                assert float(cfg.nadijepa.ratio_weight) == pytest.approx(0.0)
                assert float(cfg.nadijepa.dechunk_weight) == pytest.approx(0.5)
                assert cfg.nadijepa.ratio_prob_mode == "piecewise_linear"
                assert list(cfg.nadijepa.threshold_clamp) == [0.01, 0.90]
                assert cfg.level2.action_encoder.final_ln is False
                assert float(cfg.level2.dc.target_ratio) == pytest.approx(3.0)
                assert int(cfg.level2.dc.min_chunk_dt) == 2
                assert cfg.nadijepa.recalibrate_step is None
                assert cfg.nadijepa.recalibrate_epoch is None
                assert cfg.nadijepa.calibrate_thresholds is True
                assert cfg.nadijepa.use_split_temp_sigmoid is True


def test_jepa_rollout_uses_full_context_when_rope_enabled():
    from tests.test_phase0_baseline_smoke import _make_pusht_l2_smoke_cfg

    torch.manual_seed(0)
    cfg = _make_pusht_l2_smoke_cfg()
    cfg.level1.predictor.use_rope = True
    cfg.level1.predictor.max_seq_len = 32
    model, _ = create_world_model(cfg)
    for block in model.get_level(1).predictor.predictor.transformer.layers:
        torch.nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.1)
    model.eval()
    jepa1 = model.get_level(1)

    B, S, H = 1, 1, 5
    z0 = torch.randn(B, S, 1, 64)
    pix = torch.randn(B, S, 1, 3, 32, 32)
    act = torch.randn(B, S, H, 10)
    out_auto = jepa1.rollout({"embed_0": z0, "pixels": pix}, act)["predicted_embed_0"]
    out_full = jepa1.rollout({"embed_0": z0, "pixels": pix}, act, history_size=32)["predicted_embed_0"]
    out_hs1 = jepa1.rollout({"embed_0": z0, "pixels": pix}, act, history_size=1)["predicted_embed_0"]
    assert torch.allclose(out_auto, out_full, atol=1e-6)
    assert not torch.allclose(out_auto, out_hs1, atol=1e-5)


def test_ridge_probe_multicol_r2_not_inflated_by_mean_offsets():
    """Uninformative features predicting columns with distinct means [250, 0] must yield R^2 <= 0."""
    from scripts.probe_latents import _ridge_probe

    rng = np.random.default_rng(0)
    X_tr = rng.standard_normal((100, 16)).astype(np.float32)
    X_va = rng.standard_normal((100, 16)).astype(np.float32)
    y_tr = np.column_stack([250.0 + rng.standard_normal(100), rng.standard_normal(100)]).astype(np.float32)
    y_va = np.column_stack([250.0 + rng.standard_normal(100), rng.standard_normal(100)]).astype(np.float32)

    res = _ridge_probe(X_tr, y_tr, X_va, y_va)
    assert res["r2"] < 0.1, f"Fake inflated R^2={res['r2']} from between-column mean offsets!"
    assert res["nmse"] > 0.9
    assert "macro_nmse" in res and res["macro_nmse"] > 0.9


def _strip_post_upstream_attrs(model: torch.nn.Module) -> None:
    """Mutate a model in-place to mimic an upstream pickled H-JEPA/LeWM checkpoint."""
    from models.jepa import ProjectedEncoder
    from models.module import Attention
    from models.predictors.predictors import ARPredictor

    for mod in model.modules():
        if isinstance(mod, Attention) and hasattr(mod, "use_rope"):
            delattr(mod, "use_rope")
        if isinstance(mod, ARPredictor):
            for attr in ("use_rope", "max_seq_len"):
                if hasattr(mod, attr):
                    delattr(mod, attr)
        if isinstance(mod, ProjectedEncoder) and hasattr(mod, "encode_chunk_size"):
            delattr(mod, "encode_chunk_size")

    for attr in ("dynamic_chunking", "use_topdown_adaln", "use_chunk_context_residual", "dc_stages"):
        if hasattr(model, attr):
            delattr(model, attr)

    jepas = list(model.jepas) if hasattr(model, "jepas") else [model]
    for j in jepas:
        for buf_name in ("duration_queue", "queue_len", "queue_ptr"):
            if buf_name in j._buffers:
                j._buffers.pop(buf_name, None)


def test_legacy_upstream_pickled_hjepa_and_flat_jepa_compatibility(tmp_path: Path):
    """Simulate loading upstream jepa-world-models/h-jepa *_object.ckpt files without new attrs."""
    from omegaconf import OmegaConf
    from hierarchical_solver import HierarchicalSolver, LevelCostModel, build_hierarchical_solver
    from tests.test_phase0_baseline_smoke import _make_pusht_l2_smoke_cfg

    torch.manual_seed(0)
    h5_path = tmp_path / "pusht_expert_val.h5"
    _write_pusht_val_h5(h5_path, n_eps=6, ep_len=45, img_size=32)

    # 1. Legacy 2-level H-JEPA checkpoint
    cfg = _make_pusht_l2_smoke_cfg()
    model_l2, _ = create_world_model(cfg)
    _strip_post_upstream_attrs(model_l2)
    l2_ckpt = tmp_path / "pusht_hjepa_l2_object.ckpt"
    torch.save(model_l2, l2_ckpt)

    reloaded_l2 = torch.load(l2_ckpt, map_location="cpu", weights_only=False).eval()
    j1 = reloaded_l2.get_level(1)
    j2 = reloaded_l2.get_level(2)
    pix = torch.randn(1, 1, 1, 3, 32, 32)
    goal = torch.randn(1, 1, 1, 3, 32, 32)
    act = torch.randn(1, 2, 4, 10)
    flat_cost = j1.get_cost({"pixels": pix, "goal": goal, "action": torch.randn(1, 1, 1, 10)}, act)
    assert flat_cost.shape == (1, 2) and torch.isfinite(flat_cost).all()

    goal_l1 = j1.encode({"pixels": goal[:, 0]})["embed_0"]
    goal_l2 = j2.encode({"state_in": goal_l1}, key="state_in")["embed_0"].unsqueeze(1)
    cost_model = LevelCostModel(model=j1, upper_models=[j2])
    cost = cost_model.get_cost({"pixels": pix, "goal_embed_0": goal_l2}, act)
    assert cost.shape == (1, 2) and torch.isfinite(cost).all()

    solver_cfg = OmegaConf.create(
        {
            "solver": {
                "solvers": {
                    "level1": {
                        "_target_": "stable_worldmodel.solver.GradientSolver",
                        "n_steps": 2,
                        "batch_size": 1,
                        "var_scale": 1.0,
                        "num_samples": 4,
                        "action_noise": 0.0,
                        "device": "cpu",
                        "seed": 42,
                    },
                    "level2": {
                        "_target_": "stable_worldmodel.solver.GradientSolver",
                        "n_steps": 2,
                        "batch_size": 1,
                        "var_scale": 1.0,
                        "num_samples": 4,
                        "action_noise": 0.0,
                        "device": "cpu",
                        "seed": 42,
                    },
                }
            }
        }
    )
    solver = build_hierarchical_solver(solver_cfg, reloaded_l2)
    assert type(solver) is HierarchicalSolver

    report_l2 = run_probe_latents(
        ckpt_path=l2_ckpt,
        h5_path=h5_path,
        device="cpu",
        frameskip=5,
        max_episodes=4,
        max_horizon=4,
        gd_steps=2,
    )
    assert report_l2["dynamic_chunking"] is False
    assert report_l2["num_levels"] == 2
    assert "level2" in report_l2["ridge_probes"]

    # 2. Legacy flat LeWM (bare JEPA) checkpoint
    flat_jepa = model_l2.get_level(1)
    _strip_post_upstream_attrs(flat_jepa)
    flat_ckpt = tmp_path / "pusht_lewm_object.ckpt"
    torch.save(flat_jepa, flat_ckpt)

    report_flat = run_probe_latents(
        ckpt_path=flat_ckpt,
        h5_path=h5_path,
        device="cpu",
        frameskip=5,
        max_episodes=4,
        max_horizon=4,
        gd_steps=2,
    )
    assert report_flat["num_levels"] == 1
    assert report_flat["dynamic_chunking"] is False
    assert np.isfinite(report_flat["open_loop_rollout"]["mean_nmse"])


def test_probe_latents_fourroom_distractors_teleport_immunity(tmp_path: Path):
    """Verify probe_latents.py probes FourRoom columns (xy, distractor0_xy, min_distractor_dist) and teleport immunity."""
    torch.manual_seed(0)
    h5_path = tmp_path / "fourroom_tp35_d1_val.h5"
    n_eps, ep_len, img_size = 6, 45, 32
    lengths = [ep_len] * n_eps
    offsets = np.cumsum([0] + lengths[:-1]).astype(np.int64)
    total = sum(lengths)
    rng = np.random.default_rng(7)

    pixels = rng.integers(0, 255, size=(total, img_size, img_size, 3), dtype=np.uint8)
    actions = rng.standard_normal((total, 2)).astype(np.float32)
    xy = np.zeros((total, 2), dtype=np.float32)
    dist_xy = np.zeros((total, 2), dtype=np.float32)
    min_dist = np.zeros((total,), dtype=np.float32)
    for ep in range(n_eps):
        o = offsets[ep]
        t = np.linspace(20.0, 200.0, ep_len, dtype=np.float32)
        xy[o : o + ep_len, 0] = t
        xy[o : o + ep_len, 1] = 50.0 + 0.2 * t
        mid = ep_len // 2
        dist_xy[o : o + mid, :] = 30.0
        dist_xy[o + mid : o + ep_len, :] = 180.0  # teleport jump > 25 px
        min_dist[o : o + ep_len] = np.linalg.norm(xy[o : o + ep_len] - dist_xy[o : o + ep_len], axis=-1)

    with h5py.File(h5_path, "w") as f:
        f.create_dataset("ep_len", data=np.asarray(lengths, dtype=np.int64))
        f.create_dataset("ep_offset", data=offsets)
        f.create_dataset("pixels", data=pixels, chunks=(1, img_size, img_size, 3))
        f.create_dataset("action", data=actions)
        f.create_dataset("xy", data=xy)
        f.create_dataset("distractor0_xy", data=dist_xy)
        f.create_dataset("min_distractor_dist", data=min_dist)

    cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    model, _ = create_world_model(cfg)
    model.eval()
    ckpt_path = tmp_path / "fourroom_nadijepa_l2_object.ckpt"
    torch.save(model, ckpt_path)

    report = run_probe_latents(
        ckpt_path=ckpt_path,
        h5_path=h5_path,
        device="cpu",
        frameskip=5,
        max_episodes=6,
        max_horizon=4,
        gd_steps=2,
    )
    assert "xy" in report["ridge_probes"]["level1"]["post_proj"]
    assert "distractor0_xy" in report["ridge_probes"]["level2"]["post_proj"]
    assert "min_distractor_dist" in report["ridge_probes"]["level1"]["post_proj"]
    tp = report["nadijepa_boundaries"]["distractor_teleport_immunity"]
    assert tp["teleport_frames"] > 0
    assert tp["non_teleport_frames"] > 0
    ma = report["nadijepa_boundaries"]["motion_alignment"]
    assert ma["moving_frames"] > 0
    assert ma["straight_frames"] > 0
    assert "dt1_fraction" in report["nadijepa_boundaries"]["levels"]["level2"]


def test_probe_latents_antmaze_proprio_and_cube_observation(tmp_path: Path):
    """Verify probe_latents handles AntMaze qpos[:,2:]+qvel merge and Cube observation targets."""
    from hjepa_utils import create_world_model
    from scripts.probe_latents import run_probe_latents

    torch.manual_seed(0)
    n_eps, steps_per_ep = 4, 25
    total = n_eps * steps_per_ep
    lengths = [steps_per_ep] * n_eps
    offsets = np.cumsum([0] + lengths[:-1], dtype=np.int64)
    img_size = 32
    pixels = np.random.randint(0, 255, size=(total, img_size, img_size, 3), dtype=np.uint8)
    actions = np.random.randn(total, 2).astype(np.float32)

    # 1. AntMaze HDF5 without explicit 'proprio' column (has qpos + qvel + xy)
    ant_h5 = tmp_path / "ant_val.h5"
    with h5py.File(ant_h5, "w") as f:
        f.create_dataset("ep_len", data=np.asarray(lengths, dtype=np.int64))
        f.create_dataset("ep_offset", data=offsets)
        f.create_dataset("pixels", data=pixels, chunks=(1, img_size, img_size, 3))
        f.create_dataset("action", data=actions)
        f.create_dataset("xy", data=np.random.randn(total, 2).astype(np.float32))
        f.create_dataset("qpos", data=np.random.randn(total, 15).astype(np.float32))
        f.create_dataset("qvel", data=np.random.randn(total, 14).astype(np.float32))

    ant_cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    ant_cfg.level1.wm.use_proprio = True
    ant_cfg.level1.wm.proprio_dim = 27
    ant_cfg.level1.wm.proprio_emb_dim = 16
    ant_cfg.level1.encoder = {
        "projector": {"type": "identity"},
        "pixel_encoder": {
            "encoder": {"type": "vit", "scale": "tiny"},
            "projector": {"type": "mlp", "output_dim": 48, "norm": "batchnorm"},
        },
        "proprio_encoder": {
            "encoder": {"type": "mlp", "hidden_dim": 32, "output_dim": 16},
            "projector": {"type": "identity"},
        },
    }
    ant_model, _ = create_world_model(ant_cfg)
    ant_model.eval()
    ant_ckpt = tmp_path / "ant_nadijepa_l2_object.ckpt"
    torch.save(ant_model, ant_ckpt)
    ant_report = run_probe_latents(
        ckpt_path=ant_ckpt, h5_path=ant_h5, device="cpu", frameskip=5, max_episodes=4, max_horizon=2, gd_steps=1
    )
    assert "xy" in ant_report["ridge_probes"]["level1"]["post_proj"]

    # 2. Cube HDF5 with 'observation' column (28+ dims, no 'state' or 'xy')
    cube_h5 = tmp_path / "cube_val.h5"
    obs = np.random.randn(total, 28).astype(np.float32)
    with h5py.File(cube_h5, "w") as f:
        f.create_dataset("ep_len", data=np.asarray(lengths, dtype=np.int64))
        f.create_dataset("ep_offset", data=offsets)
        f.create_dataset("pixels", data=pixels, chunks=(1, img_size, img_size, 3))
        f.create_dataset("action", data=actions)
        f.create_dataset("observation", data=obs)

    cube_cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    cube_model, _ = create_world_model(cube_cfg)
    cube_model.eval()
    cube_ckpt = tmp_path / "cube_nadijepa_l2_object.ckpt"
    torch.save(cube_model, cube_ckpt)
    cube_report = run_probe_latents(
        ckpt_path=cube_ckpt, h5_path=cube_h5, device="cpu", frameskip=5, max_episodes=4, max_horizon=2, gd_steps=1
    )
    l1_post = cube_report["ridge_probes"]["level1"]["post_proj"]
    assert "block_pos" in l1_post and "effector_pos" in l1_post and "block_ori" in l1_post


def test_download_dataset_script_modes_checksums_and_official_ckpt(tmp_path: Path, monkeypatch):
    """Verify scripts/data/download_dataset.py across fourroom, pusht5k, pusht10k, pusht_full, official ckpt, and SHA-256."""
    import hashlib
    from scripts.data import download_dataset as dl_mod
    from scripts.data.download_dataset import download_dataset_assets, verify_sha256sums

    script_src = (ROOT / "scripts" / "data" / "download_dataset.py").read_text()
    for forbidden in ("HF_TOKEN", "UserSecretsClient", "HfApi"):
        assert forbidden not in script_src
    assert re.search(r"hf_[A-Za-z0-9]{20,}", script_src) is None
    assert "unzstd" in script_src and '"--rm"' in script_src

    calls: list[tuple[str, str, str]] = []

    def _fake_download(*, repo_id: str, repo_type: str, filename: str, local_dir: str):
        calls.append((repo_id, repo_type, filename))
        dst = Path(local_dir) / filename
        dst.parent.mkdir(parents=True, exist_ok=True)
        if filename == "SHA256SUMS":
            lines = []
            for pat in ("*.h5", "*.h5.zst"):
                for p in sorted(Path(local_dir).glob(pat)):
                    digest = hashlib.sha256(p.read_bytes()).hexdigest()
                    lines.append(f"{digest}  {p.name}")
            dst.write_text("\n".join(lines) + "\n")
        elif filename.endswith(".h5") and "pusht" in filename:
            with h5py.File(dst, "w") as f:
                st = np.zeros((10, 7), dtype=np.float32)
                st[:, 4] = np.linspace(-1.0, 1.0, 10, dtype=np.float32)
                f.create_dataset("state", data=st)
        else:
            dst.write_bytes(b"stub-bytes")
        return str(dst)

    # 1. FourRoom full + official ckpt + skip_train_h5
    fr_data = tmp_path / "fr_data"
    fr_assets = tmp_path / "fr_assets"
    fr_ckpts = tmp_path / "fr_ckpts"
    download_dataset_assets(
        env="fourroom",
        dataset_mode="fourroom_full",
        data_dir=fr_data,
        assets_dir=fr_assets,
        ckpt_store=fr_ckpts,
        official_ckpt="fourroom_hjepa_l2",
        seed=42,
        skip_train_h5=True,
        downloader=_fake_download,
    )
    assert ("jepa-world-models/h-jepa", "model", "fourroom/fourroom_hjepa_l2/seed42/fourroom_hjepa_l2_object.ckpt") in calls
    assert ("jepa-world-models/h-jepa", "model", "fourroom/fourroom_hjepa_l2/seed42/normalizer.pt") in calls
    assert ("jepa-world-models/h-jepa", "dataset", "fourroom_tp35_d1_val.h5") in calls
    assert ("jepa-world-models/h-jepa", "dataset", "fourroom_tp35_d1.h5") not in calls
    assert ("jepa-world-models/h-jepa", "dataset", "eval_trajs/fourroom/fourroom_tp35_cross2_goal75_n50_d1.pt") in calls

    # Corrupt checksum must raise ValueError
    (fr_data / "fourroom_tp35_d1_val.h5").write_bytes(b"corrupted")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        verify_sha256sums(fr_data)

    # 1b. FourRoom mini uses the exact same official HDF5 files (subsetting happens via total_transitions)
    calls.clear()
    fr_mini_data = tmp_path / "fr_mini_data"
    download_dataset_assets(
        env="fourroom",
        dataset_mode="fourroom_mini",
        data_dir=fr_mini_data,
        assets_dir=fr_assets,
        downloader=_fake_download,
    )
    assert ("jepa-world-models/h-jepa", "dataset", "fourroom_tp35_d1.h5") in calls
    assert ("jepa-world-models/h-jepa", "dataset", "fourroom_tp35_d1_val.h5") in calls
    assert '"fourroom_mini"' in script_src  # CLI argparse choices includes fourroom_mini

    # 2. Push-T pusht5k auto-adds block_ori
    calls.clear()
    pt_data = tmp_path / "pt5k_data"
    pt_assets = tmp_path / "pt_assets"
    download_dataset_assets(
        env="pusht",
        dataset_mode="pusht5k",
        data_dir=pt_data,
        assets_dir=pt_assets,
        downloader=_fake_download,
    )
    assert ("Hanifanrn/pusht-5k", "dataset", "pusht_expert_train.h5") in calls
    assert ("Hanifanrn/pusht-5k", "dataset", "pusht_expert_val.h5") in calls
    assert ("jepa-world-models/h-jepa", "dataset", "eval_trajs/pusht/goal_offset_75_val.pt") in calls
    with h5py.File(pt_data / "pusht_expert_train.h5", "r") as f:
        assert "block_ori" in f and f["block_ori"].shape == (10, 2)

    # Re-running pusht5k on already-patched cache must NOT fail SHA-256 verification
    calls.clear()
    download_dataset_assets(
        env="pusht",
        dataset_mode="pusht5k",
        data_dir=pt_data,
        assets_dir=pt_assets,
        downloader=_fake_download,
    )
    assert calls == []

    # 3. Push-T pusht10k downloads .h5.zst, verifies SHA-256 BEFORE decompressing, and re-runs cleanly
    decompressed: list[str] = []

    def _fake_decompress(zst_path: Path, data_dir: Path) -> None:
        decompressed.append(zst_path.name)
        assert (data_dir / ".pusht10k_sha256_verified").is_file()
        out_h5 = data_dir / zst_path.name[:-4]
        with h5py.File(out_h5, "w") as f:
            st = np.zeros((10, 7), dtype=np.float32)
            st[:, 4] = np.linspace(-1.0, 1.0, 10, dtype=np.float32)
            f.create_dataset("state", data=st)
            f.create_dataset("block_ori", data=np.stack([np.cos(st[:, 4]), np.sin(st[:, 4])], axis=1))
        zst_path.unlink()

    monkeypatch.setattr(dl_mod, "_decompress_zst", _fake_decompress)
    calls.clear()
    pt10k_data = tmp_path / "pt10k_data"
    download_dataset_assets(
        env="pusht",
        dataset_mode="pusht10k",
        data_dir=pt10k_data,
        assets_dir=pt_assets,
        downloader=_fake_download,
    )
    assert ("Hanifanrn/pusht-10k", "dataset", "pusht_expert_train.h5.zst") in calls
    assert ("Hanifanrn/pusht-10k", "dataset", "pusht_expert_val.h5") in calls
    assert ("Hanifanrn/pusht-10k", "dataset", "SHA256SUMS") in calls
    assert decompressed == ["pusht_expert_train.h5.zst"]
    assert (pt10k_data / "pusht_expert_train.h5").is_file()
    assert not (pt10k_data / "pusht_expert_train.h5.zst").exists()
    assert '"pusht10k"' in script_src

    # Re-running pusht10k on decompressed cache skips re-download & re-hash cleanly
    calls.clear()
    decompressed.clear()
    download_dataset_assets(
        env="pusht",
        dataset_mode="pusht10k",
        data_dir=pt10k_data,
        assets_dir=pt_assets,
        downloader=_fake_download,
    )
    assert calls == [] and decompressed == []

    # 4. Visual AntMaze download (full & skip_train_h5=True)
    calls.clear()
    ant_data = tmp_path / "ant_data"
    ant_assets = tmp_path / "ant_assets"
    download_dataset_assets(
        env="ant",
        dataset_mode="ant_full",
        data_dir=ant_data,
        assets_dir=ant_assets,
        skip_train_h5=False,
        downloader=_fake_download,
    )
    assert ("jepa-world-models/h-jepa", "dataset", "visual_antmaze_medium_explore_stitch_train.h5") in calls
    assert ("jepa-world-models/h-jepa", "dataset", "visual_antmaze_medium_stitch_val.h5") in calls
    assert ("jepa-world-models/h-jepa", "dataset", "eval_trajs/ant/expert_grid_d3_n50.pt") in calls

    calls.clear()
    ant_eval_data = tmp_path / "ant_eval_data"
    download_dataset_assets(
        env="ant",
        dataset_mode="ant_full",
        data_dir=ant_eval_data,
        assets_dir=ant_assets,
        skip_train_h5=True,
        downloader=_fake_download,
    )
    assert ("jepa-world-models/h-jepa", "dataset", "visual_antmaze_medium_explore_stitch_train.h5") not in calls
    assert ("jepa-world-models/h-jepa", "dataset", "visual_antmaze_medium_stitch_val.h5") in calls

    # 5. OGBench Cube cached splits skip download & fetch eval trajs
    calls.clear()
    cube_data = tmp_path / "cube_data"
    cube_assets = tmp_path / "cube_assets"
    cube_data.mkdir(parents=True)
    (cube_data / "cube_single_expert_train.h5").write_bytes(b"train")
    (cube_data / "cube_single_expert_val.h5").write_bytes(b"val")
    download_dataset_assets(
        env="cube",
        dataset_mode="cube_full",
        data_dir=cube_data,
        assets_dir=cube_assets,
        downloader=_fake_download,
    )
    assert ("quentinll/lewm-cube", "dataset", "cube_single_expert.tar.zst") not in calls
    assert ("jepa-world-models/h-jepa", "dataset", "eval_trajs/ogbench/goal_offset_20_pickup_val.pt") in calls


def test_motion_alignment_diagnostics_and_health_flags():
    """Verify motion/turn/pause alignment detects both event-aligned merging and dt=1 pause cheating."""
    from scripts.notebook_runner import evaluate_diagnostic_health
    from scripts.probe_latents import _compute_motion_alignment

    # Build a 20-step trajectory:
    # t=0..4: move +x (4 straight steps: t=1..4; t=2,3,4 are STRAIGHT)
    # t=5..8: 90-deg turn to +y (t=5 is TURN; t=6,7,8 are STRAIGHT)
    # t=9..13: pause (t=9 is STOP_START; t=10..13 are PAUSE)
    # t=14..18: resume +x (t=14 is STOP_START; t=15..18 are STRAIGHT)
    # t=19: 90-deg turn to -y (t=19 is TURN)
    pts = [(0.0, 0.0)]
    for _ in range(4):
        pts.append((pts[-1][0] + 1.0, pts[-1][1]))
    for _ in range(4):
        pts.append((pts[-1][0], pts[-1][1] + 1.0))
    for _ in range(5):
        pts.append((pts[-1][0], pts[-1][1]))
    for _ in range(5):
        pts.append((pts[-1][0] + 1.0, pts[-1][1]))
    pts.append((pts[-1][0], pts[-1][1] - 1.0))
    xy = np.asarray(pts, dtype=np.float32)  # (20, 2)

    # Case A: Ideal event-aligned router (fires at t=0, turns t=5,19, and stop/start t=9,14)
    b_good = np.zeros(len(xy), dtype=bool)
    b_good[[0, 5, 9, 14, 19]] = True
    s_good = np.where(b_good, 0.8, 0.1).astype(np.float32)
    ma_good = _compute_motion_alignment([(xy, b_good, s_good)])
    assert ma_good["turn_frames"] == 2
    assert ma_good["turn_boundary_rate"] == pytest.approx(1.0)
    assert ma_good["straight_boundary_rate"] == pytest.approx(0.0)
    assert ma_good["pause_frames"] == 5
    assert ma_good["stop_start_frames"] == 2
    assert ma_good["stop_start_boundary_rate"] == pytest.approx(1.0)
    assert ma_good["moving_chunks"]["dt1_fraction"] == pytest.approx(0.0)
    assert ma_good["moving_chunks"]["mean_dt"] >= 4.0
    assert ma_good["turn_score_mean"] == pytest.approx(0.8, abs=1e-5)
    assert ma_good["straight_score_mean"] == pytest.approx(0.1, abs=1e-5)
    assert ma_good["score_turn_vs_straight_auc"] == pytest.approx(1.0)
    assert ma_good["score_stop_start_vs_straight_auc"] == pytest.approx(1.0)
    assert ma_good["turn_lift"] > ma_good["straight_lift"]

    # Case B: Speedometer / pause-cheating router (fires dt=1 on moving, silent on pauses)
    disp = np.linalg.norm(np.diff(xy, axis=0), axis=-1)
    b_cheat = np.zeros(len(xy), dtype=bool)
    b_cheat[0] = True
    b_cheat[1:] = disp > 0.5
    s_cheat = np.concatenate([[1.0], disp]).astype(np.float32)
    ma_cheat = _compute_motion_alignment([(xy, b_cheat, s_cheat)])
    assert ma_cheat["moving_boundary_rate"] == pytest.approx(1.0)
    assert ma_cheat["pause_boundary_rate"] == pytest.approx(0.0)
    assert ma_cheat["moving_chunks"]["dt1_fraction"] == pytest.approx(1.0)
    assert ma_cheat["speed_score_spearman"] > 0.5
    assert ma_cheat["score_pause_vs_moving_auc"] == pytest.approx(0.0)
    assert ma_cheat["moving_lift"] > ma_cheat["pause_lift"]

    # Health flags should mark WARNING for dt1 > 65% and anti-aligned turn/straight ratio
    xray_cheat = {
        "nadijepa_boundaries": {
            "enabled": True,
            "levels": {
                "level2": {
                    "mean_boundary_rate": 0.55,
                    "mean_chunk_dt": 1.63,
                    "dt1_fraction": 0.80,
                    "tau": 0.25,
                }
            },
            "motion_alignment": ma_cheat,
        }
    }
    flags = {
        name: (status, msg)
        for status, name, msg in evaluate_diagnostic_health(xray_cheat, None, None)
    }
    assert flags["router_level2"][0] == "WARNING"
    assert "dt1=80%" in flags["router_level2"][1]
    assert flags["router_motion_l2"][0] == "WARNING"
    assert "mov_dt1=100%" in flags["router_motion_l2"][1]


def test_val_dataloader_deterministic_seeded_permutation():
    """#6: Validation loader must deterministically permute clips across episodes (DDP-safe)."""
    from omegaconf import OmegaConf
    from torch.utils.data import TensorDataset
    from main_hjepa import _build_val_dataloader

    ds = TensorDataset(torch.arange(64))
    cfg = OmegaConf.create(
        {
            "seed": 42,
            "loader": {
                "batch_size": 16,
                "num_workers": 0,
                "drop_last": True,
                "persistent_workers": True,
                "prefetch_factor": 4,
                "pin_memory": False,
                "shuffle": True,
            },
        }
    )
    dl1 = _build_val_dataloader(ds, cfg)
    dl2 = _build_val_dataloader(ds, cfg)
    seq1 = torch.cat([b[0] for b in dl1]).tolist()
    seq2 = torch.cat([b[0] for b in dl2]).tolist()
    assert seq1 == seq2, "Seeded val permutation must be deterministic"
    assert sorted(seq1) == list(range(64)), "All validation clips must be covered once"
    assert seq1 != list(range(64)), "Validation loader must not iterate sequentially by episode"


def test_l3_rollout_xray_uses_level3_topdown_adaln():
    """#7: _compute_rollout_metrics on L=3 NadiJEPA must cascade into Level 3 top-down AdaLN."""
    from scripts.probe_latents import _compute_rollout_metrics

    torch.manual_seed(5)
    cfg = _make_nadijepa_cfg(num_levels=3, embed_dim=64)
    model, _ = create_world_model(cfg)
    for lvl in (1, 2, 3):
        for block in model.get_level(lvl).predictor.predictor.transformer.layers:
            torch.nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.2)
    # Force frequent L2 boundaries so L2 predictor + L3 top-down AdaLN actually fire during rollout
    for lvl in (2, 3):
        st = model.get_dc_stage(lvl)
        st.router.tau.fill_(0.0)
        torch.nn.init.normal_(st.dechunker.zero_proj_pred.weight, std=0.5)
        torch.nn.init.normal_(st.dechunker.zero_proj_dec.weight, std=0.2)
        torch.nn.init.normal_(st.zero_proj_adaln.weight, std=0.5)
    model.eval()

    ep_z1 = [torch.randn(12, 64)]
    ep_a1 = [torch.randn(12, 64)]
    res_with_l3 = _compute_rollout_metrics(model, ep_z1, ep_a1, max_horizon=10)

    # Zero out Level 3's AdaLN projection -> rollout MSE must change once L2 fires & queries L3 c_cur
    with torch.no_grad():
        model.get_dc_stage(3).zero_proj_adaln.weight.zero_()
        model.get_dc_stage(3).zero_proj_adaln.bias.zero_()
    res_no_l3 = _compute_rollout_metrics(model, ep_z1, ep_a1, max_horizon=10)

    assert np.isfinite(res_with_l3["mean_nmse"]) and np.isfinite(res_no_l3["mean_nmse"])
    assert not np.isclose(res_with_l3["mean_nmse"], res_no_l3["mean_nmse"], rtol=1e-6, atol=1e-7), (
        "L=3 open-loop rollout X-Ray ignored Level-3 top-down AdaLN!"
    )


def test_upper_fusion_encoder_probing_and_solver_guards():
    """#8: Upper-level FusionEncoder works in probe_latents & final_probing_decoding_eval, and fails loud on non-identity projector in nadi_solver."""
    from final_probing_decoding_eval import _dense_encode_no_stride
    from models.hjepa import HJEPA
    from models.jepa import FusionEncoder, JEPA, ProjectedEncoder
    from nadi_solver import _encode_upper_state
    from scripts.probe_latents import _encode_episode_features

    class _MockPixEnc(torch.nn.Module):
        def __init__(self, out_dim: int):
            super().__init__()
            self.net = torch.nn.Sequential(torch.nn.Flatten(), torch.nn.Linear(3 * 8 * 8, out_dim))

        def forward(self, x: torch.Tensor, interpolate_pos_encoding: bool = True) -> torch.Tensor:
            return self.net(x)

    def _make_fusion_jepa(level: int, pix_in: int, pro_in: int, pix_out: int, pro_out: int, non_id_proj: bool = False):
        if level == 1:
            pix_enc = ProjectedEncoder(_MockPixEnc(pix_out), torch.nn.Identity())
        else:
            pix_enc = ProjectedEncoder(torch.nn.Linear(pix_in, pix_out), torch.nn.Identity())
        pro_enc = ProjectedEncoder(torch.nn.Linear(pro_in, pro_out), torch.nn.Identity())
        proj = torch.nn.Linear(pix_out + pro_out, pix_out + pro_out) if non_id_proj else torch.nn.Identity()
        enc = FusionEncoder(
            pixel_encoder=pix_enc,
            proprio_encoder=pro_enc,
            projector=proj,
            proprio_key="proprio" if level == 1 else "proprio_input",
        )
        return JEPA(
            encoder=enc,
            predictor=torch.nn.Identity(),
            action_embed=torch.nn.Identity(),
            level=level,
        )

    j1 = _make_fusion_jepa(1, 0, 6, 12, 4, non_id_proj=False)
    j2 = _make_fusion_jepa(2, 12, 4, 10, 6, non_id_proj=False)
    model = HJEPA([j1, j2])
    model.pixel_embed_dims = {1: 12, 2: 10}
    model.proprio_embed_dims = {1: 4, 2: 6}
    model.eval()

    pix = torch.randn(4, 3, 8, 8)
    pro = torch.randn(4, 6)
    feats = _encode_episode_features(model, pix, proprio_t=pro)
    assert feats[1]["post_proj"].shape == (4, 16)
    assert feats[2]["post_proj"].shape == (4, 16)

    dense_out = _dense_encode_no_stride(
        model, {"pixels_level1": pix.unsqueeze(0), "proprio_level1": pro.unsqueeze(0)}
    )
    assert dense_out["embed_2"].shape == (1, 4, 16)
    assert torch.allclose(dense_out["embed_2"][0], feats[2]["post_proj"], atol=1e-5)

    # _encode_upper_state matches when level 1 has Identity projector
    y2_solver = _encode_upper_state(model, 2, feats[1]["post_proj"])
    assert torch.allclose(y2_solver, feats[2]["post_proj"], atol=1e-5)

    # Non-identity projector at level 1 must fail loud instead of silently slicing mixed features
    j1_nonid = _make_fusion_jepa(1, 0, 6, 12, 4, non_id_proj=True)
    model_bad = HJEPA([j1_nonid, j2])
    model_bad.pixel_embed_dims = {1: 12, 2: 10}
    model_bad.proprio_embed_dims = {1: 4, 2: 6}
    with pytest.raises(ValueError, match="nn.Identity"):
        _encode_upper_state(model_bad, 2, torch.randn(2, 16))


def test_projected_encoder_bn_single_valid_and_zero_surp_ddp_touch():
    """#9a/#9b: ProjectedEncoder BN handles n_valid <= 1 cleanly; surprise_weight=0 + no H_chk touches outer_encoder."""
    from hjepa_utils import _nadijepa_forward
    from models.jepa import ProjectedEncoder
    from models.module import build_projector

    # 9b: ProjectedEncoder with BatchNorm1d in train mode handles n_valid == 1 and n_valid == 0
    pe = ProjectedEncoder(
        torch.nn.Linear(8, 16),
        build_projector({"type": "mlp", "hidden_dim": 16, "norm": "batchnorm"}, input_dim=16, output_dim=8),
    )
    pe.train()
    x = torch.randn(2, 3, 8)
    vm_one = torch.tensor([[True, False, False], [False, False, False]])
    out_one = pe.encode_info({"s": x}, key="s", valid_mask=vm_one)["embed"]
    assert out_one.shape == (6, 8) and torch.isfinite(out_one).all()
    vm_zero = torch.zeros(2, 3, dtype=torch.bool)
    out_zero = pe.encode_info({"s": x}, key="s", valid_mask=vm_zero)["embed"]
    assert out_zero.shape == (6, 8) and torch.isfinite(out_zero).all()
    assert pe.projector.training is True

    # 9a: MomentumSurpriseRouter with surprise_weight=0 and use_chunk_context_residual=False must still grad-touch outer_encoder
    cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    cfg.nadijepa.router_type = "momentum_surprise"
    cfg.nadijepa.surprise_weight = 0.0
    cfg.nadijepa.use_chunk_context_residual = False
    model, losses = create_world_model(cfg)

    class _Wrap(torch.nn.Module):
        def __init__(self, m, ls):
            super().__init__()
            self.model = m
            for k, v in ls.items():
                setattr(self, k, v)
            self.trainer = None

        def log_dict(self, *args, **kwargs):
            pass

    wrap = _Wrap(model, losses)
    batch = {
        "pixels_level1": torch.randn(2, 6, 3, 32, 32),
        "action_level1": torch.randn(2, 6, 10),
        "valid_mask_level1": torch.ones(2, 6, dtype=torch.bool),
    }
    out = _nadijepa_forward(wrap, batch, "fit", cfg)
    out["loss"].backward()
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, f"Unused parameters under surprise_weight=0 & no H_chk: {unused}"


def test_run_planning_eval_unchunked_non_nadi_no_unbound_chunks(tmp_path: Path, monkeypatch):
    """#5 fix: unchunked run_planning_eval (eval.chunk_size=None) on non-NadiJEPA must not raise UnboundLocalError."""
    import planning_eval
    from omegaconf import OmegaConf

    traj_path = tmp_path / "dummy_trajs.pt"
    torch.save({"episodes": []}, traj_path)

    class _FakeWorld:
        def __init__(self, *args, **kwargs):
            self.policy = None

        def set_policy(self, policy):
            self.policy = policy

        def evaluate_from_dataset(self, *args, **kwargs):
            return {"success_rate": 50.0, "episode_successes": [True, False]}

        def close(self):
            pass

    fake_model = type("DummyFlatModel", (), {"dynamic_chunking": False})()
    monkeypatch.setattr(planning_eval.swm, "World", _FakeWorld)
    monkeypatch.setattr(planning_eval, "_build_policy", lambda *a, **kw: type("P", (), {"solver": None})())
    monkeypatch.setattr(planning_eval, "_build_eval_process_from_policy_normalizer", lambda *a, **kw: {})
    monkeypatch.setattr(planning_eval, "load_model", lambda *a, **kw: fake_model)

    cfg = OmegaConf.create(
        {
            "seed": 42,
            "cache_dir": None,
            "policy": "plan",
            "load_eval_trajs_path": str(traj_path),
            "dump_eval_trajs_path": None,
            "world": {"max_episode_steps": 10},
            "eval": {
                "img_size": 32,
                "eval_budget": 10,
                "goal_offset_steps": 5,
                "chunk_size": None,
                "callables": {},
                "dataset_name": "dummy",
            },
        }
    )
    out = planning_eval.run_planning_eval(cfg, results_dir=tmp_path)
    assert out["success_rate"] == pytest.approx(50.0)
    assert (tmp_path / "metrics.yaml").is_file()


def test_arm1b_stride3_varclip_t16_geometry_solver_and_runner_isolation(tmp_path: Path):
    """#2/#3: Fixed stride=3 Arm 1b on T1=16 produces 6 L2 states / 5 transitions, aligns HierarchicalSolver, and isolates runner dirs."""
    import gymnasium as gym
    from omegaconf import OmegaConf
    from hierarchical_solver import HierarchicalSolver, LevelCostModel
    from hjepa_utils import hjepa_forward
    from scripts.notebook_runner import ARM_ORDER, ARM_SPECS, ExperimentRunner
    from stable_worldmodel.policy import HierarchicalPlanConfig, PlanConfig
    from stable_worldmodel.solver.gd import GradientSolver
    from tests.test_phase0_baseline_smoke import _make_pusht_l2_smoke_cfg

    # 1. Config geometry & forward/backward on T1=16 with level2.stride=3 -> 6 L2 states / 5 transitions
    cfg = _make_pusht_l2_smoke_cfg()
    cfg.level2.stride = 3
    cfg.level2.action_encoder.max_chunk = 4
    cfg.data.dataset.variable_length = True
    cfg.data.dataset.max_level1_frames = 16
    cfg.data.dataset.min_level1_frames = 4
    cfg.level1.predictor.use_rope = True
    cfg.level1.predictor.max_seq_len = 32
    cfg.level2.predictor.use_rope = True
    cfg.level2.predictor.max_seq_len = 32

    model, losses = create_world_model(cfg)
    assert model.get_level(2).temporal_stride == 3
    model.train()
    batch = {
        "pixels_level1": torch.randn(2, 16, 3, 32, 32),
        "action_level1": torch.randn(2, 16, 10),
        "valid_mask_level1": torch.ones(2, 16, dtype=torch.bool),
    }
    enc_out = model.encode_hierarchical(batch)
    assert enc_out["embed_2"].shape[1] == 6, f"Expected 6 L2 states on T1=16 s=3, got {enc_out['embed_2'].shape}"
    assert enc_out["action_2"].shape[1] == 6
    assert enc_out["valid_mask_2"].all()

    class _Wrap(torch.nn.Module):
        def __init__(self, m, ls):
            super().__init__()
            self.model = m
            for k, v in ls.items():
                setattr(self, k, v)
            self.trainer = None

        def log_dict(self, *args, **kwargs):
            pass

    wrap = _Wrap(model, losses)
    out = hjepa_forward(wrap, batch, "fit", cfg, normalize_batch=lambda b: None)
    assert out["mse_loss_level2"].isfinite()
    out["loss"].backward()
    unused = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused, f"Unused params in stride=3 Arm 1b: {unused}"

    # 2. HierarchicalSolver with level1.horizon=3 and upper temporal_stride=3 aligns cleanly (1 subgoal)
    model.eval()
    j1, j2 = model.get_level(1), model.get_level(2)
    solvers = {
        1: GradientSolver(model=LevelCostModel(model=j1, upper_models=[j2]), n_steps=1, min_its=1, batch_size=1, num_samples=2, device="cpu"),
        2: GradientSolver(model=LevelCostModel(model=j2, upper_models=[]), n_steps=1, min_its=1, batch_size=1, num_samples=2, device="cpu"),
    }
    h_solver = HierarchicalSolver(level_models=[j1, j2], level_solvers=solvers)
    plan_cfg = HierarchicalPlanConfig(
        receding_horizon=1,
        levels=(
            PlanConfig(receding_horizon=1, horizon=3, pre_decay_horizon=3, action_block=5, cost_last_n=2, action_cost_weight=0.0),
            PlanConfig(receding_horizon=1, horizon=12, action_block=1, action_dim=4, num_subgoals=1, cost_last_n=1, action_cost_weight=0.0, horizon_one_goal_cost_space="upper"),
        ),
    )
    h_solver.configure(action_space=gym.spaces.Box(low=-1.0, high=1.0, shape=(1, 2), dtype=np.float32), n_envs=1, config=plan_cfg)
    obs = torch.randn(1, 1, 1, 3, 32, 32)
    goal = torch.randn(1, 1, 1, 3, 32, 32)
    res = h_solver.solve({"pixels": obs, "goal": goal}, steps_taken=0, eval_budget=210)
    assert "actions" in res

    # 3. Runner registration: in ARM_SPECS (not ARM_ORDER), isolated from 1b_varclip_l2, extra_eval_overrides wired
    assert "1b_varclip_s3_l2" not in ARM_ORDER
    assert "1b_varclip_s3_l2" in ARM_SPECS["fourroom"] and "1b_varclip_s3_l2" in ARM_SPECS["pusht"]
    r_s2 = ExperimentRunner(
        platform="kaggle", mode="full", env="fourroom", arm="1b_varclip_l2",
        repo_dir=ROOT, dataset_mode="fourroom_mini", work_root=tmp_path / "w", project_out_dir=tmp_path / "p",
        extra_eval_overrides=("hierarchical_plan_config.level2.horizon=24",),
        eval_tag_suffix="h24",
    )
    r_s3 = ExperimentRunner(
        platform="kaggle", mode="full", env="fourroom", arm="1b_varclip_s3_l2",
        repo_dir=ROOT, dataset_mode="fourroom_mini", work_root=tmp_path / "w", project_out_dir=tmp_path / "p",
    )
    assert r_s3.run_dir != r_s2.run_dir
    assert r_s3.model_name == "fourroommini_1b_varclip_s3_l2"
    assert r_s3.spec.train_cfg == "fourroom_hjepa_varclip_s3_l2"
    assert r_s3.spec.eval_cfg == "fourroom_varclip_s3_l2"
    assert "hierarchical_plan_config.level2.horizon=24" in r_s2.eval_overrides
    assert r_s2._eval_tag() == "h24_"


def test_gd_landscape_audit_measures_final_c_after_last_opt_step():
    from scripts.probe_latents import _gd_landscape_audit

    torch.manual_seed(0)
    D, A_RAW, H = 8, 2, 3

    class _DummyJepa1(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.action_proj = torch.nn.Linear(A_RAW, D, bias=False)
            self.predictor = torch.nn.Identity()
            self.predictor.num_frames = 4

        def action_embed(self, a: torch.Tensor) -> torch.Tensor:
            return self.action_proj(a)

        def predict(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
            return x[:, -1:] + c[:, -1:]

    class _DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.levels = torch.nn.ModuleList([_DummyJepa1()])

        def get_level(self, level: int) -> torch.nn.Module:
            return self.levels[level - 1]

    model = _DummyModel().eval()
    z_seq = torch.randn(H + 2, D)
    a_gt = torch.randn(H + 1, A_RAW)
    # Zero-action initial cost before the single GD step:
    with torch.no_grad():
        cur = z_seq[0].unsqueeze(0).unsqueeze(0)
        c_zero = torch.nn.functional.mse_loss(cur[0, -1], z_seq[H]).item()

    audit = _gd_landscape_audit(
        model, [z_seq], [a_gt], horizon=H, gd_steps=1, lr=0.2, max_samples=1
    )
    assert audit["n_audited"] == 1
    assert audit["gd_final_mean"] < c_zero - 1e-3, (
        f"Expected gd_final_mean ({audit['gd_final_mean']}) to reflect post-step cost (< c_zero={c_zero})"
    )


def test_hf_ckpt_repo_download_and_runner_eval_validation(tmp_path):
    import hashlib
    from scripts.data.download_dataset import download_dataset_assets
    from scripts.notebook_runner import ExperimentRunner

    with pytest.raises(ValueError, match="hf_ckpt_repo"):
        ExperimentRunner(
            platform="kaggle", mode="full", env="fourroom", arm="1b_varclip_s3_l2",
            repo_dir=ROOT, dataset_mode="fourroom_mini", skip_training=False,
            hf_ckpt_repo="Hanifanrn/nadijepa-checkpoints",
            work_root=tmp_path / "w", project_out_dir=tmp_path / "p",
        )

    runner = ExperimentRunner(
        platform="kaggle", mode="full", env="fourroom", arm="1b_varclip_s3_l2",
        repo_dir=ROOT, dataset_mode="fourroom_mini", skip_training=True,
        hf_ckpt_repo="Hanifanrn/nadijepa-checkpoints",
        work_root=tmp_path / "w", project_out_dir=tmp_path / "p",
    )
    res = runner.validate_resume_state()
    assert res["action"] == "eval_hf"
    assert res["subdir"] == "fourroom_mini/1b_varclip_s3_l2/seed42"
    assert runner.restore_kaggle_input() == []

    # Verify download_dataset_assets stages and places custom HF checkpoints in ckpt_store/env/model/seed42
    data_dir = tmp_path / "data"
    assets_dir = tmp_path / "assets"
    ckpt_store = tmp_path / "ckpts"
    data_dir.mkdir()
    val_bytes = b"dummy-val-h5"
    (data_dir / "fourroom_tp35_d1_val.h5").write_bytes(val_bytes)
    (data_dir / "SHA256SUMS").write_text(f"{hashlib.sha256(val_bytes).hexdigest()}  fourroom_tp35_d1_val.h5\n")
    (assets_dir / "eval_trajs" / "fourroom").mkdir(parents=True)
    (assets_dir / "eval_trajs" / "fourroom" / "fourroom_tp35_cross2_goal75_n50_d1.pt").write_bytes(b"pt")

    downloaded_calls = []

    def _fake_downloader(*, repo_id, repo_type, filename, local_dir):
        downloaded_calls.append((repo_id, repo_type, filename))
        out = Path(local_dir) / filename
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"ckpt-bytes")
        return str(out)

    download_dataset_assets(
        env="fourroom",
        data_dir=data_dir,
        assets_dir=assets_dir,
        dataset_mode="fourroom_mini",
        ckpt_store=ckpt_store,
        hf_ckpt_repo="Hanifanrn/nadijepa-checkpoints",
        hf_ckpt_subdir="fourroom_mini/1b_varclip_s3_l2/seed42",
        hf_model_name="fourroommini_1b_varclip_s3_l2",
        seed=42,
        skip_train_h5=True,
        downloader=_fake_downloader,
    )
    dest = ckpt_store / "fourroom" / "fourroommini_1b_varclip_s3_l2" / "seed42"
    assert (dest / "fourroommini_1b_varclip_s3_l2_object.ckpt").is_file()
    assert (dest / "normalizer.pt").is_file()
    assert (
        "Hanifanrn/nadijepa-checkpoints",
        "model",
        "fourroom_mini/1b_varclip_s3_l2/seed42/fourroommini_1b_varclip_s3_l2_object.ckpt",
    ) in downloaded_calls

