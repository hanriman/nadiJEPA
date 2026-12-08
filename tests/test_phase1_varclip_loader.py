"""Phase 1 Exit Criteria: Variable-length clip loader (0% Push-T rejection), masked MSE, masked DDP SIGReg."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from omegaconf import OmegaConf
import torch
import torch.nn.functional as F

from hjepa_utils import create_world_model, hjepa_forward, masked_mse_loss
from loss import SIGReg
from stable_worldmodel.data.dataset import HDF5Dataset


class _DummyTrainerModule(torch.nn.Module):
    def __init__(self, model, losses):
        super().__init__()
        self.model = model
        for k, v in losses.items():
            setattr(self, k, v)
        self.logged = {}

    def log_dict(self, d, **kwargs):
        self.logged.update(d)


def _write_varlen_h5(path: Path, ep_lengths: list[int], img_size: int = 16) -> None:
    total = sum(ep_lengths)
    offsets = np.cumsum([0] + ep_lengths[:-1]).astype(np.int64)
    rng = np.random.default_rng(7)
    with h5py.File(path, "w") as f:
        f.create_dataset("ep_len", data=np.asarray(ep_lengths, dtype=np.int64))
        f.create_dataset("ep_offset", data=offsets)
        pixels = rng.integers(0, 255, size=(total, img_size, img_size, 3), dtype=np.uint8)
        f.create_dataset("pixels", data=pixels, chunks=(1, img_size, img_size, 3))
        f.create_dataset("action", data=rng.standard_normal((total, 2)).astype(np.float32))
        f.create_dataset("state", data=rng.standard_normal((total, 7)).astype(np.float32))


def test_zero_percent_pusht_episode_rejection_at_l2_l3(tmp_path: Path):
    # Push-T L=3 fixed span requires (4-1)*2*2 + 1 = 13 L1 frames = 65 raw steps.
    # Construct 20 episodes where 45% (9/20) are 20..62 steps long (< 65), including exact min_span=20 at ep=1.
    ep_lengths = [25, 20, 35, 40, 45, 50, 55, 60, 62] + [80, 90, 100, 120, 150, 180, 200, 95, 110, 130, 175]
    _write_varlen_h5(tmp_path / "pusht_mix.h5", ep_lengths)

    level_cfg = {
        "level1": {"frameskip": 5, "num_steps": 4},
        "level2": {"frameskip": 2, "num_steps": 4, "window_size": 1},
        "level3": {"frameskip": 2, "num_steps": 4, "window_size": 1},
    }

    # Baseline fixed-window loader drops all 9 short episodes (45% rejected!)
    ds_fixed = HDF5Dataset(
        name="pusht_mix",
        cache_dir=tmp_path,
        keys_to_load=["pixels", "action", "state"],
        keys_to_cache=["action", "state"],
        variable_length=False,
        **level_cfg,
    )
    fixed_eps = {ep for ep, _ in ds_fixed.clip_indices}
    assert len(fixed_eps) == 11  # 9 short episodes dropped

    # Variable-length loader retains 100% of episodes (0% rejection!)
    ds_var = HDF5Dataset(
        name="pusht_mix",
        cache_dir=tmp_path,
        keys_to_load=["pixels", "action", "state"],
        keys_to_cache=["action", "state"],
        variable_length=True,
        max_level1_frames=32,
        min_level1_frames=4,
        clip_start_stride=1,
        **level_cfg,
    )
    assert isinstance(ds_var.clip_indices, np.ndarray)
    assert ds_var.clip_indices.dtype == np.int32
    assert ds_var.clip_indices.ndim == 2 and ds_var.clip_indices.shape[1] == 2
    var_eps = {int(ep) for ep, _ in ds_var.clip_indices}
    assert len(var_eps) == len(ep_lengths)

    # Strided starts also retain 100% of episodes while shrinking epoch size cleanly
    ds_strided = HDF5Dataset(
        name="pusht_mix",
        cache_dir=tmp_path,
        keys_to_load=["pixels", "action", "state"],
        keys_to_cache=["action", "state"],
        variable_length=True,
        max_level1_frames=32,
        min_level1_frames=4,
        clip_start_stride=5,
        **level_cfg,
    )
    assert len({int(ep) for ep, _ in ds_strided.clip_indices}) == len(ep_lengths)
    assert len(ds_strided) < len(ds_var)
    # Phase rotation (ep % clip_start_stride) covers all 5 sub-frameskip phases while preserving exact-span ep=1
    assert {int(start) % 5 for _, start in ds_strided.clip_indices} == {0, 1, 2, 3, 4}
    ep1_starts = [int(start) for ep, start in ds_strided.clip_indices if int(ep) == 1]
    assert ep1_starts == [0]

    # Check right-aligned padding & boolean valid_mask on a short episode (ep 0, len=25 -> 5 L1 frames)
    sample = ds_var[0]
    assert sample["pixels_level1"].shape == (32, 3, 16, 16)
    assert sample["action_level1"].shape == (32, 10)
    assert sample["valid_mask_level1"].shape == (32,)
    assert sample["valid_mask_level1"].dtype == torch.bool
    assert int(sample["valid_mask_level1"].sum().item()) == 5
    assert torch.all(sample["pixels_level1"][5:] == 0)
    assert torch.all(sample["action_level1"][5:] == 0)


def _make_l3_varclip_cfg():
    upper_level = {
        "lr": 1e-5,
        "stride": 2,
        "window_size": 1,
        "wm": {
            "history_size": 3,
            "rollout_n": 1,
            "rollout_loss_weight": 1.0,
            "embed_dim": 64,
            "use_proprio": False,
        },
        "encoder": {
            "type": "latent_mlp",
            "input_dim": 64,
            "hidden_dim": 128,
            "final_ln": False,
            "output_dim": 64,
            "projector": {"type": "identity"},
        },
        "action_encoder": {"output_dim": 4, "input_dim": 64, "max_chunk": 3, "queue_size": 100},
        "action_embed": {"patch_embed": False, "input_dim": 4},
        "predictor": {
            "depth": 2,
            "heads": 4,
            "mlp_dim": 128,
            "dim_head": 16,
            "dropout": 0.0,
            "emb_dropout": 0.0,
            "hidden_dim": 64,
            "max_seq_len": 32,
            "projector": {"type": "mlp"},
        },
        "loss": {"embed": {"sigreg": {"enabled": True, "weight": 0.09, "num_proj": 64}}},
    }
    return OmegaConf.create(
        {
            "num_levels": 3,
            "img_size": 32,
            "patch_size": 8,
            "data": {
                "dataset": {
                    "variable_length": True,
                    "max_level1_frames": 32,
                    "min_level1_frames": 4,
                    "level1": {"frameskip": 5, "num_steps": 4},
                    "level2": {"frameskip": 2, "num_steps": 4, "window_size": 1},
                    "level3": {"frameskip": 2, "num_steps": 4, "window_size": 1},
                }
            },
            "trainer": {"precision": "32-true"},
            "level1": {
                "lr": 5e-5,
                "wm": {
                    "history_size": 3,
                    "rollout_n": 1,
                    "rollout_loss_weight": 1.0,
                    "embed_dim": 64,
                    "use_proprio": False,
                    "action_dim": 2,
                },
                "encoder": {
                    "type": "vit",
                    "scale": "tiny",
                    "use_mask_token": False,
                    "grad_checkpointing": False,
                    "projector": {"type": "mlp"},
                },
                "predictor": {
                    "depth": 2,
                    "heads": 4,
                    "mlp_dim": 128,
                    "dim_head": 16,
                    "dropout": 0.0,
                    "emb_dropout": 0.0,
                    "hidden_dim": 64,
                    "max_seq_len": 32,
                    "projector": {"type": "mlp"},
                },
                "loss": {"embed": {"sigreg": {"enabled": True, "weight": 0.09, "num_proj": 64}}},
            },
            "level2": upper_level,
            "level3": upper_level,
        }
    )


def test_varclip_l3_80pct_short_batch_no_nans_and_zero_unused_params():
    torch.manual_seed(0)
    cfg = _make_l3_varclip_cfg()
    world_model, losses = create_world_model(cfg)
    module = _DummyTrainerModule(world_model, losses)

    B, T = 5, 32
    pixels = torch.randn(B, T, 3, 32, 32)
    actions = torch.randn(B, T, 10)
    valid_mask = torch.zeros(B, T, dtype=torch.bool)
    # 80% of batch (4/5 clips) has only 4 valid L1 frames (< L3 transition span of 5 L1 frames)
    valid_mask[0, :4] = True
    valid_mask[1, :4] = True
    valid_mask[2, :4] = True
    valid_mask[3, :4] = True
    # Only 1 clip has full 32 frames
    valid_mask[4, :32] = True

    out = hjepa_forward(
        module,
        {"pixels_level1": pixels, "action_level1": actions, "valid_mask_level1": valid_mask},
        "fit",
        cfg,
        normalize_batch=lambda b: None,
    )
    assert torch.isfinite(out["loss"])
    assert "erank_min" in out and torch.isfinite(out["erank_min"])
    out["loss"].backward()
    for name, p in world_model.named_parameters():
        if p.requires_grad:
            assert p.grad is not None, f"Missing grad on {name}"
            assert torch.isfinite(p.grad).all(), f"Non-finite grad on {name}"


def test_masked_mse_and_sigreg_unpadded_equivalence():
    torch.manual_seed(123)
    B, T, D = 16, 32, 32
    pred = torch.randn(B, T - 1, D, requires_grad=True)
    tgt = torch.randn(B, T - 1, D)
    all_true = torch.ones(B, T - 1, dtype=torch.bool)

    loss_masked = masked_mse_loss(pred, tgt, all_true)
    loss_ref = F.mse_loss(pred, tgt)
    assert abs(float(loss_masked.item()) - float(loss_ref.item())) < 1e-6

    # Unpadded 3D masked SIGReg MUST match baseline (T, B, D) SIGReg exactly (no T-fold inflation!)
    sigreg = SIGReg(knots=17, num_proj=128, n_min=16)
    A = torch.randn(D, 128)
    A = A / A.norm(p=2, dim=0)
    z1 = torch.randn(B, T, D, requires_grad=True)
    z2 = z1.detach().clone().requires_grad_(True)
    s_masked = sigreg(z1, mask=torch.ones(B, T, dtype=torch.bool), proj_matrix=A)
    s_baseline = sigreg(z2.transpose(0, 1), proj_matrix=A)
    assert abs(float(s_masked.item()) - float(s_baseline.item())) < 1e-5
    s_masked.backward()
    s_baseline.backward()
    assert torch.allclose(z1.grad, z2.grad, atol=1e-5, rtol=1e-5)

    # 2D flat masked SIGReg still matches unmasked 2D flat SIGReg
    z_flat = torch.randn(B * 2, D)
    s_flat_masked = sigreg(z_flat, mask=torch.ones(B * 2, dtype=torch.bool), proj_matrix=A)
    s_flat = sigreg(z_flat, proj_matrix=A)
    assert abs(float(s_flat_masked.item()) - float(s_flat.item())) < 1e-5


def test_projected_predictor_batchnorm_padding_invariance():
    """Padded positions must never pollute ProjectedPredictor's BatchNorm1d outputs or running stats."""
    from models.jepa import ProjectedPredictor
    from models.module import build_causal_padding_mask, build_projector
    from models.predictors.predictors import ARPredictor

    torch.manual_seed(55)
    B, T, D = 4, 10, 32
    pred_a = ProjectedPredictor(
        ARPredictor(num_frames=3, depth=1, heads=4, mlp_dim=64, input_dim=D, hidden_dim=D, dim_head=8, max_seq_len=16),
        build_projector({"type": "mlp"}, input_dim=D, output_dim=D),
    ).train()
    pred_b = ProjectedPredictor(
        ARPredictor(num_frames=3, depth=1, heads=4, mlp_dim=64, input_dim=D, hidden_dim=D, dim_head=8, max_seq_len=16),
        build_projector({"type": "mlp"}, input_dim=D, output_dim=D),
    ).train()
    pred_b.load_state_dict(pred_a.state_dict())

    vm = torch.zeros(B, T, dtype=torch.bool)
    vm[0, :4] = True
    vm[1, :7] = True
    vm[2, :5] = True
    vm[3, :10] = True
    attn_mask = build_causal_padding_mask(vm)

    emb_a = torch.randn(B, T, D)
    act_a = torch.randn(B, T, D)
    emb_b = emb_a.clone()
    act_b = act_a.clone()
    emb_b[~vm] = 1e3
    act_b[~vm] = -1e3

    out_a = pred_a(emb_a, act_a, attn_mask=attn_mask, valid_mask=vm)
    out_b = pred_b(emb_b, act_b, attn_mask=attn_mask, valid_mask=vm)
    assert torch.allclose(out_a[vm], out_b[vm], atol=1e-5, rtol=1e-5)
    assert torch.all(out_a[~vm] == 0.0)
    assert torch.all(out_b[~vm] == 0.0)

    bn_a = next(m for m in pred_a.projector.modules() if isinstance(m, torch.nn.BatchNorm1d))
    bn_b = next(m for m in pred_b.projector.modules() if isinstance(m, torch.nn.BatchNorm1d))
    assert torch.allclose(bn_a.running_mean, bn_b.running_mean, atol=1e-6)
    assert torch.allclose(bn_a.running_var, bn_b.running_var, atol=1e-6)


def test_arm1b_ring_buffer_excludes_padded_short_clip_l3_actions():
    """Short clips (< L3 transition span) must NOT push padded macro-actions into L3's queue."""
    torch.manual_seed(17)
    cfg = _make_l3_varclip_cfg()
    world_model, losses = create_world_model(cfg)
    world_model.train()
    module = _DummyTrainerModule(world_model, losses)

    B, T = 4, 32
    pixels = torch.randn(B, T, 3, 32, 32)
    actions = torch.randn(B, T, 10)
    valid_mask = torch.zeros(B, T, dtype=torch.bool)
    valid_mask[:, :4] = True  # Only 4 L1 frames -> valid L2 transition, ZERO valid L3 transitions

    hjepa_forward(
        module,
        {"pixels_level1": pixels, "action_level1": actions, "valid_mask_level1": valid_mask},
        "fit",
        cfg,
        normalize_batch=lambda b: None,
    )
    assert world_model.get_level(2).get_latent_action_queue() is not None
    assert world_model.get_level(3).get_latent_action_queue() is None
