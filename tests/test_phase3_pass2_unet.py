"""Phase 3 Exit Criteria: Pass-2 causality, gradient audit, pointwise goals, 2-rank DDP (normal & K=1), convergence."""

from __future__ import annotations

from datetime import timedelta
import math
import os
from pathlib import Path
import sys
import warnings

from omegaconf import OmegaConf
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

ROOT = Path(__file__).resolve().parent.parent
HJEPA_DIR = ROOT / "h_jepa"
for _p in (str(ROOT), str(HJEPA_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from hjepa_utils import create_world_model, hjepa_forward  # noqa: E402
from main_hjepa import build_hjepa_param_groups  # noqa: E402


class _DummyTrainerModule(torch.nn.Module):
    def __init__(self, model, losses):
        super().__init__()
        self.model = model
        for k, v in losses.items():
            setattr(self, k, v)
        self.logged = {}

    def log_dict(self, d, **kwargs):
        self.logged.update(d)


def _make_nadijepa_cfg(num_levels: int = 2, embed_dim: int = 64, use_topdown_adaln: bool = True):
    upper = {
        "lr": 1.5e-5,
        "stride": 2,
        "window_size": 1,
        "dc": {"target_ratio": 2.0},
        "wm": {
            "history_size": 3,
            "rollout_n": 1,
            "rollout_loss_weight": 1.0,
            "embed_dim": embed_dim,
            "use_proprio": False,
        },
        "encoder": {
            "type": "latent_mlp",
            "input_dim": embed_dim,
            "hidden_dim": 128,
            "final_ln": False,
            "output_dim": embed_dim,
            "projector": {"type": "identity"},
        },
        "action_encoder": {
            "type": "causal_segment",
            "output_dim": 4,
            "input_dim": embed_dim,
            "d_model": 64,
            "nhead": 4,
            "ffn_dim": 128,
            "queue_size": 128,
        },
        "action_embed": {"patch_embed": False, "input_dim": 4},
        "predictor": {
            "depth": 2,
            "heads": 4,
            "mlp_dim": 128,
            "dim_head": 16,
            "dropout": 0.0,
            "emb_dropout": 0.0,
            "hidden_dim": embed_dim,
            "max_seq_len": 32,
            "projector": {"type": "identity"},
        },
        "loss": {"embed": {"sigreg": {"enabled": True, "weight": 0.09, "num_proj": 64, "n_min": 4}}},
    }
    cfg = {
        "num_levels": num_levels,
        "dynamic_chunking": True,
        "img_size": 32,
        "patch_size": 8,
        "nadijepa": {
            "mamba_backend": "pytorch",
            "target_ratio": 2.0,
            "enc_layers": 2,
            "dec_layers": 1,
            "d_state": 16,
            "d_conv": 4,
            "expand": 2,
            "headdim": 32,
            "ngroups": 1,
            "chunk_size": 32,
            "dechunk_weight": 1.0,
            "ratio_weight": 0.03,
            "dur_weight": 0.05,
            "hnet_lr": 1.0e-4,
            "use_topdown_adaln": use_topdown_adaln,
            "use_chunk_context_residual": True,
        },
        "data": {
            "dataset": {
                "variable_length": True,
                "max_level1_frames": 32,
                "min_level1_frames": 4,
                "level1": {"frameskip": 5, "num_steps": 4},
            }
        },
        "trainer": {"precision": "32-true"},
        "optimizer": {"lr": 5e-5},
        "level1": {
            "lr": 5e-5,
            "wm": {
                "history_size": 3,
                "rollout_n": 1,
                "rollout_loss_weight": 1.0,
                "embed_dim": embed_dim,
                "use_proprio": False,
                "action_dim": 2,
            },
            "encoder": {
                "type": "vit",
                "scale": "tiny",
                "use_mask_token": False,
                "grad_checkpointing": False,
                "projector": {"type": "layernorm"},
            },
            "predictor": {
                "depth": 2,
                "heads": 4,
                "mlp_dim": 128,
                "dim_head": 16,
                "dropout": 0.0,
                "emb_dropout": 0.0,
                "hidden_dim": embed_dim,
                "max_seq_len": 32,
                "projector": {"type": "identity"},
            },
            "loss": {"embed": {"sigreg": {"enabled": True, "weight": 0.09, "num_proj": 64, "n_min": 4}}},
        },
    }
    # For small embed_dim=64, Vit-Tiny hidden_size=192 -> project 192 -> embed_dim with mlp (no BN issues in eval)
    cfg["level1"]["encoder"]["projector"] = {"type": "mlp"}
    cfg["level1"]["predictor"]["projector"] = {"type": "mlp"}
    for lvl in range(2, num_levels + 1):
        lvl_copy = OmegaConf.to_container(OmegaConf.create(upper), resolve=True)
        lvl_copy["lr"] = 1.5e-5 if lvl == 2 else 1.0e-5
        cfg[f"level{lvl}"] = lvl_copy
        cfg["data"]["dataset"][f"level{lvl}"] = {"frameskip": 2, "num_steps": 4, "window_size": 1}
    return OmegaConf.create(cfg)


@pytest.mark.parametrize("num_levels", [2, 3])
def test_pass2_strict_causality(num_levels: int):
    torch.manual_seed(11)
    cfg = _make_nadijepa_cfg(num_levels=num_levels, embed_dim=64)
    model, _ = create_world_model(cfg)
    # Give non-zero weights to zero-init projections so AdaLN & dechunker are actively exercised
    for lvl in range(2, num_levels + 1):
        st = model.get_dc_stage(lvl)
        torch.nn.init.normal_(st.zero_proj_in.weight, std=0.1)
        torch.nn.init.normal_(st.zero_proj_adaln.weight, std=0.1)
        torch.nn.init.normal_(st.dechunker.zero_proj_pred.weight, std=0.1)
        torch.nn.init.normal_(st.dechunker.zero_proj_dec.weight, std=0.1)
    model.eval()

    B, T = 2, 16
    pix1 = torch.randn(B, T, 3, 32, 32)
    act1 = torch.randn(B, T, 10)
    vm = torch.ones(B, T, dtype=torch.bool)

    t_cut = 7
    pix2 = pix1.clone()
    act2 = act1.clone()
    pix2[:, t_cut + 1 :] += 10.0
    act2[:, t_cut + 1 :] -= 10.0

    with torch.no_grad():
        out1 = model.forward_dynamic_chunking(
            {"pixels_level1": pix1, "action_level1": act1, "valid_mask_level1": vm}
        )
        out2 = model.forward_dynamic_chunking(
            {"pixels_level1": pix2, "action_level1": act2, "valid_mask_level1": vm}
        )

    # Level 1 predictions up to index t_cut (predicting frames 1..t_cut+1 from inputs <= t_cut)
    # Use 1e-5 tol to allow 1-ULP (~1e-7) SDPA sequence-length rounding when K_l changes after t_cut
    assert torch.allclose(
        out1["c_topdown_2_to_1"][:, : t_cut + 1],
        out2["c_topdown_2_to_1"][:, : t_cut + 1],
        atol=1e-5,
        rtol=1e-5,
    )
    assert torch.allclose(
        out1["pred_1"][:, : t_cut + 1],
        out2["pred_1"][:, : t_cut + 1],
        atol=1e-5,
        rtol=1e-5,
    )

    # Check u_bar_{<= k(t_cut)} at level 2
    k_cut_2 = int(out1["router_b_2"][0, : t_cut + 1].sum().item())
    assert torch.allclose(
        out1["u_bar_2"][0, :k_cut_2], out2["u_bar_2"][0, :k_cut_2], atol=1e-5, rtol=1e-5
    )

    if num_levels == 3:
        # Level 2 chunks strictly inside prefix <= t_cut have index < k_cut_2
        assert torch.allclose(
            out1["c_topdown_3_to_2"][0, :k_cut_2],
            out2["c_topdown_3_to_2"][0, :k_cut_2],
            atol=1e-5,
            rtol=1e-5,
        )
        if k_cut_2 >= 2:
            assert torch.allclose(
                out1["pred_2"][0, : k_cut_2 - 1],
                out2["pred_2"][0, : k_cut_2 - 1],
                atol=1e-5,
                rtol=1e-5,
            )
        k_cut_3 = int(out1["router_b_3"][0, :k_cut_2].sum().item())
        assert torch.allclose(
            out1["u_bar_3"][0, :k_cut_3], out2["u_bar_3"][0, :k_cut_3], atol=1e-5, rtol=1e-5
        )


def test_gradient_audit_dechunk_and_ratio_isolated_from_state_encoders():
    torch.manual_seed(3)
    cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    model, _ = create_world_model(cfg)
    # Use eval mode for BatchNorm stability in tiny batch while keeping grads active
    model.train()

    B, T = 4, 16
    batch = {
        "pixels_level1": torch.randn(B, T, 3, 32, 32),
        "action_level1": torch.randn(B, T, 10),
        "valid_mask_level1": torch.ones(B, T, dtype=torch.bool),
    }

    # 1) Backward L_dechunk alone -> MUST give non-zero grad into W_q, W_k, E_hnet, D_hnet
    #    and IDENTICALLY ZERO grad into E^(1) and E^(2)!
    out = model.forward_dynamic_chunking(batch)
    stage2 = model.get_dc_stage(2)
    out["dechunk_loss_level2"].backward()

    assert stage2.router.W_q.weight.grad is not None
    assert stage2.router.W_q.weight.grad.abs().sum().item() > 0.0
    assert stage2.router.W_k.weight.grad is not None
    assert stage2.router.W_k.weight.grad.abs().sum().item() > 0.0
    enc_grad_sum = sum(
        p.grad.abs().sum().item()
        for p in stage2.outer_encoder.parameters()
        if p.grad is not None
    )
    assert enc_grad_sum > 0.0
    # zero_proj_dec receives immediate non-zero grad from L_dechunk even at step 0!
    assert stage2.dechunker.zero_proj_dec.weight.grad is not None
    assert stage2.dechunker.zero_proj_dec.weight.grad.abs().sum().item() > 0.0

    for lvl in (1, 2):
        for name, p in model.get_level(lvl).encoder.named_parameters():
            assert p.grad is None or torch.all(p.grad == 0.0), (
                f"L_dechunk leaked gradient into E^({lvl}).{name}!"
            )

    # 2) Backward L_ratio alone -> IDENTICALLY ZERO grad into E^(1..2)
    model.zero_grad()
    out = model.forward_dynamic_chunking(batch)
    out["ratio_loss_level2"].backward()
    assert stage2.router.W_q.weight.grad.abs().sum().item() > 0.0
    for lvl in (1, 2):
        for name, p in model.get_level(lvl).encoder.named_parameters():
            assert p.grad is None or torch.all(p.grad == 0.0), (
                f"L_ratio leaked gradient into E^({lvl}).{name}!"
            )


def test_pointwise_single_frame_goal_consistency():
    torch.manual_seed(5)
    cfg = _make_nadijepa_cfg(num_levels=3, embed_dim=64)
    model, _ = create_world_model(cfg)
    model.eval()

    B, T = 2, 6
    pix = torch.randn(B, T, 3, 32, 32)
    with torch.no_grad():
        batched = model.encode_pointwise_all_levels(pix)
        single = model.encode_pointwise_all_levels(pix[:, 3])

    for lvl in (1, 2, 3):
        diff = (batched[lvl][:, 3] - single[lvl]).abs().max().item()
        assert diff < 1e-6, f"Level {lvl} single-frame goal mismatch: {diff}"


def test_stage_specific_lr_param_groups():
    cfg = _make_nadijepa_cfg(num_levels=3, embed_dim=64)
    model, _ = create_world_model(cfg)
    groups = build_hjepa_param_groups(model, cfg)
    by_name = {g["name"]: g for g in groups}

    assert set(by_name.keys()) == {"level1_wm", "level2_hnet", "level2_wm", "level3_hnet", "level3_wm"}
    assert abs(by_name["level1_wm"]["lr"] - 5e-5) < 1e-12
    assert abs(by_name["level2_hnet"]["lr"] - 1e-4) < 1e-12
    assert abs(by_name["level3_hnet"]["lr"] - (1e-4 / math.sqrt(2.0))) < 1e-12
    assert abs(by_name["level2_wm"]["lr"] - 1.5e-5) < 1e-12
    assert abs(by_name["level3_wm"]["lr"] - 1.0e-5) < 1e-12

    # Every trainable parameter must appear in exactly one group
    grouped_ids = [id(p) for g in groups for p in g["params"]]
    model_ids = [id(p) for p in model.parameters() if p.requires_grad]
    assert len(grouped_ids) == len(set(grouped_ids)) == len(model_ids)


def _ddp_nadijepa_worker(rank: int, world_size: int, init_file: str, out_file: str):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(77)
        cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
        world_model, losses = create_world_model(cfg)
        ddp_model = DDP(world_model, find_unused_parameters=False)

        # Wrapper exposing .model = ddp_model and forwarding dynamic_chunking via module
        class _DDPWrap(torch.nn.Module):
            def __init__(self, m, ls):
                super().__init__()
                self.model = m
                for k, v in ls.items():
                    setattr(self, k, v)
                self.logged = {}

            def log_dict(self, d, **kwargs):
                self.logged.update(d)

        # Helper to run DDP forward through ddp_model.forward
        class _ForwardProxy(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, batch, forced_boundaries=None):
                return self.inner.forward_dynamic_chunking(batch, forced_boundaries=forced_boundaries)

        proxy = DDP(_ForwardProxy(world_model), find_unused_parameters=False)
        B, T = 4, 12

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            # 1) Normal dynamic batch
            batch1 = {
                "pixels_level1": torch.randn(B, T, 3, 32, 32),
                "action_level1": torch.randn(B, T, 10),
                "valid_mask_level1": torch.ones(B, T, dtype=torch.bool),
            }
            out1 = proxy(batch1)
            loss1 = (
                out1["dechunk_loss_level2"]
                + out1["ratio_loss_level2"]
                + out1["dur_loss_level2"]
                + out1["pred_1"].square().mean()
                + out1["pred_2"].square().mean()
                + losses["sigreg_level1"](out1["embed_1"], mask=out1["valid_mask_1"])
                + losses["sigreg_level2"](out1["embed_2"], mask=out1["valid_mask_2"])
            )
            # Touch any zero-init projections if needed
            for p in world_model.parameters():
                if p.requires_grad:
                    loss1 = loss1 + p.sum() * 0.0
            loss1.backward()
            proxy.zero_grad()

            # 2) Degenerate K_2 = 1 batch (no clip fires a 2nd boundary!)
            b_k1 = torch.zeros(B, T, dtype=torch.bool)
            b_k1[:, 0] = True
            out2 = proxy(batch1, forced_boundaries={2: b_k1})
            assert out2["embed_2"].size(1) == 1
            loss2 = (
                out2["dechunk_loss_level2"]
                + out2["ratio_loss_level2"]
                + out2["dur_loss_level2"]
                + out2["pred_1"].square().mean()
                + losses["sigreg_level1"](out2["embed_1"], mask=out2["valid_mask_1"])
                + losses["sigreg_level2"](out2["embed_2"], mask=out2["valid_mask_2"])
            )
            for p in world_model.parameters():
                if p.requires_grad:
                    loss2 = loss2 + p.sum() * 0.0
            loss2.backward()

        c10d_warns = [str(w.message) for w in caught if "allreduce_" in str(w.message)]
        if rank == 0:
            torch.save({"c10d_warns": c10d_warns, "ok": True}, out_file)
    finally:
        dist.destroy_process_group()


def test_nadijepa_2rank_ddp_normal_and_k1(tmp_path: Path):
    init_file = str(tmp_path / "nadi_ddp_init")
    out_file = str(tmp_path / "nadi_ddp_out.pt")
    mp.spawn(_ddp_nadijepa_worker, args=(2, init_file, out_file), nprocs=2, join=True)
    res = torch.load(out_file, map_location="cpu", weights_only=False)
    assert res["ok"] is True
    assert res["c10d_warns"] == []


@pytest.mark.parametrize("num_levels", [2, 3])
def test_nadijepa_convergence_smoke(num_levels: int):
    """Short synthetic optimization verifying L_dechunk & total loss decrease and erank stays healthy."""
    torch.manual_seed(42)
    cfg = _make_nadijepa_cfg(num_levels=num_levels, embed_dim=64)
    cfg.nadijepa.hnet_lr = 1.0e-3
    model, losses = create_world_model(cfg)
    module = _DummyTrainerModule(model, losses)
    opt = torch.optim.AdamW(build_hjepa_param_groups(model, cfg), weight_decay=1e-3)

    # Piecewise-constant synthetic trajectory with distinct regime shifts (simulates events)
    B, T = 4, 16
    pix = torch.zeros(B, T, 3, 32, 32)
    for b_i in range(B):
        for seg in range(4):
            val = torch.randn(1, 3, 32, 32)
            pix[b_i, seg * 4 : (seg + 1) * 4] = val + 0.05 * torch.randn(4, 3, 32, 32)
    act = torch.randn(B, T, 10)
    vm = torch.ones(B, T, dtype=torch.bool)
    batch = {"pixels_level1": pix, "action_level1": act, "valid_mask_level1": vm}

    total_hist, dechunk_hist = [], []
    for _ in range(12):
        opt.zero_grad()
        out = hjepa_forward(module, batch, "fit", cfg, normalize_batch=lambda b: None)
        assert torch.isfinite(out["loss"])
        out["loss"].backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_hist.append(float(out["loss"].item()))
        dechunk_hist.append(float(out["dechunk_loss_level2"].item()))

    # L_dechunk decreases cleanly from step 0, total loss decreases after all levels activate,
    # and erank + boundary rates stay non-collapsed.
    assert dechunk_hist[-1] < dechunk_hist[0], f"L_dechunk did not decrease: {dechunk_hist}"
    assert total_hist[-1] < max(total_hist[: len(total_hist) // 2 + 1]), (
        f"Total loss did not decrease after activation: {total_hist}"
    )
    assert float(out["erank_min"].item()) > 1.0
    for lvl in range(2, num_levels + 1):
        rate = float(out[f"boundary_rate_level{lvl}"].item())
        assert 0.0 < rate < 1.0, f"Collapsed boundary rate at level {lvl}: {rate}"


def _ddp_ratio_uneven_worker(rank: int, world_size: int, init_file: str, out_file: str):
    from models.dynamic_chunking import compression_ratio_loss

    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        if rank == 0:
            # Degenerate T == 1 rank must still participate in all_reduce without deadlocking.
            p = torch.ones((2, 1), dtype=torch.float32, requires_grad=True)
            b = torch.ones((2, 1), dtype=torch.bool)
            vm = torch.ones((2, 1), dtype=torch.bool)
        else:
            p = torch.full((2, 5), 0.25, dtype=torch.float32, requires_grad=True)
            b = torch.tensor(
                [[True, True, False, False, True], [True, False, True, False, False]],
                dtype=torch.bool,
            )
            vm = torch.ones((2, 5), dtype=torch.bool)

        loss, emp_rate = compression_ratio_loss(p, b, valid_mask=vm, target_ratio=2.0)
        loss.backward()
        grad_norm = float(p.grad.norm().item()) if p.grad is not None else 0.0
        torch.save(
            {
                "loss": float(loss.item()),
                "emp_rate": float(emp_rate.item()),
                "grad_norm": grad_norm,
            },
            f"{out_file}.rank{rank}",
        )
    finally:
        dist.destroy_process_group()


def test_ddp_compression_ratio_loss_uneven_rank_t1_no_deadlock(tmp_path: Path):
    init_file = str(tmp_path / "ratio_ddp_init")
    out_file = str(tmp_path / "ratio_ddp_out")
    mp.spawn(_ddp_ratio_uneven_worker, args=(2, init_file, out_file), nprocs=2, join=True)
    r0 = torch.load(f"{out_file}.rank0", map_location="cpu", weights_only=False)
    r1 = torch.load(f"{out_file}.rank1", map_location="cpu", weights_only=False)
    # Rank 1 has 8 transition positions with 3 boundaries -> global F_l = 3 / 8 = 0.375
    assert r0["emp_rate"] == pytest.approx(0.375)
    assert r1["emp_rate"] == pytest.approx(0.375)
    # Upgrade 2 global count sync: both ranks compute the identical global scalar loss,
    # while Rank 0 (T == 1) contributes zero local gradient.
    assert r0["loss"] == pytest.approx(r1["loss"], rel=1e-5, abs=1e-6)
    assert math.isfinite(r1["loss"]) and r1["loss"] > 0.0
    assert r0["grad_norm"] == pytest.approx(0.0)
    assert r1["grad_norm"] > 0.0


def _ddp_chunked_vit_uneven_worker(rank: int, world_size: int, init_file: str, out_file: str):
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=30),
    )
    try:
        torch.manual_seed(99)
        cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
        cfg.level1.encoder.encode_chunk_size = 4
        world_model, losses = create_world_model(cfg)
        assert world_model.get_level(1).encoder.encode_chunk_size == 4

        class _ForwardProxy(torch.nn.Module):
            def __init__(self, inner):
                super().__init__()
                self.inner = inner

            def forward(self, batch):
                return self.inner.forward_dynamic_chunking(batch)

        proxy = DDP(_ForwardProxy(world_model), find_unused_parameters=False)
        B, T = 2, 8
        torch.manual_seed(1000 + rank)
        vm = torch.zeros(B, T, dtype=torch.bool)
        if rank == 0:
            # 5 valid frames -> 2 chunks (4, 1)
            vm[0, :3] = True
            vm[1, :2] = True
        else:
            # 14 valid frames -> 4 chunks (4, 4, 4, 2)
            vm[0, :7] = True
            vm[1, :7] = True

        batch = {
            "pixels_level1": torch.randn(B, T, 3, 32, 32),
            "action_level1": torch.randn(B, T, 10),
            "valid_mask_level1": vm,
        }
        out = proxy(batch)
        loss = (
            out["dechunk_loss_level2"]
            + out["ratio_loss_level2"]
            + out["dur_loss_level2"]
            + out["pred_1"].square().mean()
            + out["pred_2"].square().mean()
            + losses["sigreg_level1"](out["embed_1"], mask=out["valid_mask_1"])
            + losses["sigreg_level2"](out["embed_2"], mask=out["valid_mask_2"])
        )
        for p in world_model.parameters():
            if p.requires_grad:
                loss = loss + p.sum() * 0.0
        loss.backward()

        missing_or_nan = [
            name
            for name, p in world_model.named_parameters()
            if p.requires_grad and (p.grad is None or not bool(torch.isfinite(p.grad).all().item()))
        ]
        # Verify identical synchronized parameter gradient norm across ranks
        l1_proj_grad = world_model.get_level(1).encoder.encoder.embeddings.patch_embeddings.projection.weight.grad
        torch.save(
            {
                "missing_or_nan": missing_or_nan,
                "proj_grad_norm": float(l1_proj_grad.norm().item()),
            },
            f"{out_file}.rank{rank}",
        )
    finally:
        dist.destroy_process_group()


def test_ddp_chunked_vit_uneven_chunk_counts_no_ready_twice_error(tmp_path: Path):
    init_file = str(tmp_path / "chunk_vit_ddp_init")
    out_file = str(tmp_path / "chunk_vit_ddp_out")
    mp.spawn(_ddp_chunked_vit_uneven_worker, args=(2, init_file, out_file), nprocs=2, join=True)
    r0 = torch.load(f"{out_file}.rank0", map_location="cpu", weights_only=False)
    r1 = torch.load(f"{out_file}.rank1", map_location="cpu", weights_only=False)
    assert r0["missing_or_nan"] == []
    assert r1["missing_or_nan"] == []
    assert r0["proj_grad_norm"] == pytest.approx(r1["proj_grad_norm"], rel=1e-5, abs=1e-6)
    assert r0["proj_grad_norm"] > 0.0
