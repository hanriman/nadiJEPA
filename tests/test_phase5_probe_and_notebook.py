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
    assert report["nadijepa_boundaries"]["contact_alignment"]["onset_frames"] > 0


def test_kaggle_notebook_schema_syntax_and_guardrails():
    nb_path = ROOT / "notebooks" / "kaggle_pusht5k_nadijepa.ipynb"
    assert nb_path.is_file()
    nb = nbformat.read(nb_path, as_version=4)
    nbformat.validate(nb)

    code_cells = [c for c in nb.cells if c.cell_type == "code"]
    assert len(code_cells) >= 9

    full_source = "\n".join(c.source for c in code_cells)
    for idx, cell in enumerate(code_cells):
        ast.parse(cell.source, filename=f"cell_{idx}")

    # Mandatory operational guardrails from docs/nadiJEPA.md Section 8
    assert "Hanifanrn/pusht-5k" in full_source
    assert "https://github.com/hanriman/nadiJEPA.git" in full_source
    assert "if not os.path.exists(VENV_PY):" in full_source
    assert "uv" in full_source
    assert "UserSecretsClient" in full_source
    assert re.search(r"hf_[A-Za-z0-9]{20,}", full_source) is None  # never hardcode a Hugging Face token!
    assert 'env.pop("PYTORCH_CUDA_ALLOC_CONF", None)' in full_source
    assert "GLOBAL_BATCH_SIZE = 128" in full_source
    assert "CLIP_START_STRIDE = 5" in full_source
    assert "UPLOAD_TO_HF" in full_source
    assert "probe_latents.py" in full_source
    assert "lightning_resume/" in full_source
    assert "TCPStore.cpp" in full_source
    assert "memory.used,memory.total" in full_source

    # Separated smoke test vs. actual training cells, per-cell + notebook timing, and final zip cell
    assert "NOTEBOOK_T0" in code_cells[0].source
    assert "cell_timer" in code_cells[0].source
    assert "CELL_TIMINGS" in code_cells[0].source
    smoke_cells = [c for c in code_cells if "smoke=True" in c.source]
    train_cells = [c for c in code_cells if "smoke=False" in c.source]
    assert len(smoke_cells) == 1 and len(train_cells) == 1
    assert smoke_cells[0] is not train_cells[0]
    assert "zipfile.ZipFile" in code_cells[-1].source
    assert "CELL_TIMINGS" in code_cells[-1].source
    assert "NOTEBOOK_END_UTC" in code_cells[-1].source


@pytest.mark.parametrize(
    "config_name",
    [
        "pusht_hjepa_l2",
        "pusht_hjepa_varclip_l2",
        "pusht_hjepa_varclip_l3",
        "pusht_nadijepa_l2",
        "pusht_nadijepa_l3",
    ],
)
def test_hydra_train_configs_compose_cleanly(config_name: str):
    from omegaconf import OmegaConf

    if not OmegaConf.has_resolver("eval"):
        OmegaConf.register_new_resolver("eval", eval)
    cfg_dir = str((ROOT / "h_jepa" / "config" / "train").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name=config_name)
        assert cfg.env == "pusht"
        assert cfg.level1.encoder.use_mask_token is False


@pytest.mark.parametrize(
    "config_name",
    ["pusht_l2", "pusht_varclip_l2", "pusht_varclip_l3", "pusht_nadijepa_l2", "pusht_nadijepa_l3"],
)
def test_hydra_eval_configs_compose_cleanly(config_name: str):
    from planning_eval import load_eval_config

    cfg_dir = str((ROOT / "h_jepa" / "config" / "eval").resolve())
    with initialize_config_dir(version_base=None, config_dir=cfg_dir):
        cfg = compose(config_name=config_name)
        assert cfg.world.env_name == "swm/PushT-v1"

        # PlanningEvalCallback calls load_eval_config() INSIDE an active Hydra context!
        loaded = load_eval_config(config_name=config_name)
        assert loaded.world.env_name == "swm/PushT-v1"
        assert "solvers" in loaded.solver
        assert "eval_budget" in loaded.eval
        if "nadijepa" in config_name:
            assert "nadi_plan" in loaded
            assert int(loaded.hierarchical_plan_config.receding_horizon) == 1
        if "varclip" in config_name:
            assert int(loaded.hierarchical_plan_config.receding_horizon) == 1
        if config_name == "pusht_varclip_l3":
            assert float(loaded.hierarchical_plan_config.level2.action_cost_weight) == pytest.approx(0.2)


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
        ):
            cfg = compose(config_name=name)
            assert float(cfg.optimizer.warmup_ratio) == pytest.approx(0.01)
            assert cfg.level1.predictor.use_rope is True
            assert cfg.level2.predictor.use_rope is True
            assert float(cfg.level2.lr) == pytest.approx(1.5e-5)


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
