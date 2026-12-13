"""Automated Exit Criteria for Temporal H-Net Routing & Ratio-Loss Upgrades (docs/nadiJEPA.md).

Covers all 4 required tests:
  1. Calibration, Clamp, Recalibrate Step & Checkpoint Round-Trip Test
  2. Split-Temperature Gradient Separation Test
  3. DDP Global Ratio-Loss Equivalence Test (Forward + Backward)
  4. Inference Threshold Slider & Online Parity Test
"""

from __future__ import annotations

from datetime import timedelta
import logging
import os
from pathlib import Path
import sys
from types import SimpleNamespace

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

from hjepa_utils import create_world_model, hjepa_forward, resolve_nadi_cfg  # noqa: E402
from models.dynamic_chunking import (  # noqa: E402
    CosineRouter,
    MomentumSurpriseRouter,
    OuterMambaEncoder,
    calibrate_eval_thresholds,
    calibrate_router_thresholds,
    compression_ratio_loss,
    measure_post_debounce_rate,
    shift_prev_actions,
    solve_post_debounce_tau,
)
from nadi_solver import NadiHierarchicalSolver, NadiLevelCostModel  # noqa: E402
from planning_eval import _configure_eval_threshold_slider  # noqa: E402
from stable_worldmodel.policy import HierarchicalPlanConfig, PlanConfig  # noqa: E402
from stable_worldmodel.solver.gd import GradientSolver  # noqa: E402
from tests.test_phase3_pass2_unet import _DummyTrainerModule, _make_nadijepa_cfg  # noqa: E402
from utils import RouterThresholdCalibrationCallback  # noqa: E402


class _SyntheticClipDataset(torch.utils.data.Dataset):
    """Deterministic variable-regime synthetic dataset producing unclamped cosine spreads."""

    def __init__(self, n_clips: int = 16, T: int = 20, img_size: int = 32, seed: int = 0):
        gen = torch.Generator().manual_seed(seed)
        self.clips = []
        for i in range(n_clips):
            pix = torch.zeros(T, 3, img_size, img_size)
            # Mix smooth segments and sudden regime jumps so s_cos spans a broad range in (0.15, 0.75)
            cur = torch.randn(3, img_size, img_size, generator=gen)
            for t in range(T):
                if t % 3 == 0:
                    cur = torch.randn(3, img_size, img_size, generator=gen)
                else:
                    cur = cur + 0.6 * torch.randn(3, img_size, img_size, generator=gen)
                pix[t] = cur
            act = torch.randn(T, 10, generator=gen)
            vm = torch.ones(T, dtype=torch.bool)
            if i % 4 == 3:
                vm[T - 4 :] = False
            self.clips.append(
                {"pixels_level1": pix, "action_level1": act, "valid_mask_level1": vm}
            )

    def __len__(self) -> int:
        return len(self.clips)

    def __getitem__(self, idx: int) -> dict:
        return self.clips[idx]


def test_calibration_clamp_recalibrate_and_checkpoint_roundtrip():
    """Test 1: Sequential calibration, clamp [0.15, 0.75], target 1/N_l +/- 0.03,
    state_dict round-trip, b == (p_ratio >= 0.5) == (p_smooth >= 0.5), recalibrate_step=once,
    and legacy use_split_temp_sigmoid=False fallback.
    """
    torch.manual_seed(101)
    cfg = _make_nadijepa_cfg(num_levels=3, embed_dim=64)
    cfg.nadijepa.ratio_weight = 0.02
    cfg.nadijepa.use_split_temp_sigmoid = True
    cfg.nadijepa.t_ratio = 0.10
    cfg.nadijepa.t_smooth = 0.25
    model, losses = create_world_model(cfg)

    # Verify non-trainable tau buffers exist and start at 0.5
    for lvl in (2, 3):
        stage = model.get_dc_stage(lvl)
        assert stage.tau.requires_grad is False
        assert float(stage.tau.item()) == pytest.approx(0.5)

    ds = _SyntheticClipDataset(n_clips=24, T=20, img_size=32, seed=7)
    loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False)

    # 1a) Sequential calibration across L=2, 3 with clamp [0.15, 0.75]
    taus = calibrate_router_thresholds(
        model,
        loader,
        num_clips=24,
        clamp_range=(0.15, 0.75),
    )
    assert set(taus.keys()) == {2, 3}
    for lvl in (2, 3):
        assert 0.15 - 1e-6 <= taus[lvl] <= 0.75 + 1e-6
        assert float(model.get_dc_stage(lvl).tau.item()) == pytest.approx(taus[lvl])
        assert model.get_dc_stage(lvl).tau.requires_grad is False

    # 1b) Unclamped regime: perturb W_q/W_k slightly so s_cos spans broadly around 0.4-0.6
    #     and verify BOTH L=2 and L=3 calibrate strictly inside (0.15, 0.75) and hit 1/N_l +/- 0.03!
    for lvl in (2, 3):
        st = model.get_dc_stage(lvl)
        torch.nn.init.orthogonal_(st.router.W_q.weight)
        torch.nn.init.orthogonal_(st.router.W_k.weight)
    taus = calibrate_router_thresholds(
        model,
        loader,
        num_clips=24,
        clamp_range=(0.15, 0.75),
    )
    for lvl in (2, 3):
        assert 0.15 + 1e-4 < taus[lvl] < 0.75 - 1e-4, f"Expected unclamped tau at level {lvl}, got {taus[lvl]}"

    # Check empirical boundary rates and exact equivalence b == (p_ratio >= 0.5) == (p_smooth >= 0.5)
    model.eval()
    all_batches = list(loader)
    rates_by_level: dict[int, list[torch.Tensor]] = {2: [], 3: []}
    with torch.no_grad():
        for batch in all_batches:
            out = model.forward_dynamic_chunking(batch)
            for lvl in (2, 3):
                vm_prev = out[f"valid_mask_{lvl - 1}"]
                b_l = out[f"router_b_{lvl}"]
                p_r = out[f"router_p_ratio_{lvl}"]
                p_s = out[f"router_p_smooth_{lvl}"]
                # Equivalence on ALL valid frames (including t=0 where p_ratio=p_smooth=1.0, b=True)
                assert torch.equal(b_l[vm_prev], (p_r[vm_prev] >= 0.5))
                assert torch.equal(b_l[vm_prev], (p_s[vm_prev] >= 0.5))
                if vm_prev.size(1) > 1:
                    vm_rest = vm_prev[:, 1:]
                    if vm_rest.any():
                        rates_by_level[lvl].append(b_l[:, 1:][vm_rest].float())

    for lvl in (2, 3):
        emp_rate = float(torch.cat(rates_by_level[lvl]).mean().item())
        target_rate = 1.0 / float(model.get_dc_stage(lvl).target_ratio)
        assert abs(emp_rate - target_rate) <= 0.03, (
            f"Level {lvl} unclamped tau={taus[lvl]:.4f} gave emp_rate={emp_rate:.4f} vs {target_rate:.4f}"
        )

    # Verify clamp guard forces extreme near-zero dissimilarity into [0.15, 0.75]
    const_batch = {
        "pixels_level1": torch.ones(4, 16, 3, 32, 32),
        "action_level1": torch.zeros(4, 16, 10),
        "valid_mask_level1": torch.ones(4, 16, dtype=torch.bool),
    }
    clamped_taus = calibrate_router_thresholds(
        model, [const_batch], num_clips=4, clamp_range=(0.15, 0.75)
    )
    for lvl in (2, 3):
        assert 0.15 - 1e-6 <= clamped_taus[lvl] <= 0.75 + 1e-6

    # Re-calibrate on real synthetic loader so tau is distinct from 0.5 for state_dict round-trip
    taus = calibrate_router_thresholds(model, loader, num_clips=24, clamp_range=(0.15, 0.75))

    # 2) Checkpoint state_dict round-trip (strict=True) + legacy checkpoint missing tau
    sd = model.state_dict()
    fresh_model, _ = create_world_model(cfg)
    fresh_model.load_state_dict(sd, strict=True)
    for lvl in (2, 3):
        assert torch.equal(fresh_model.get_dc_stage(lvl).tau, model.get_dc_stage(lvl).tau)

    legacy_sd = {k: v for k, v in sd.items() if not k.endswith(".router.tau")}
    legacy_model, _ = create_world_model(cfg)
    legacy_model.load_state_dict(legacy_sd, strict=True)
    for lvl in (2, 3):
        assert float(legacy_model.get_dc_stage(lvl).tau.item()) == pytest.approx(0.5)

    # 3) recalibrate_step fires strictly once and tau stays frozen on subsequent optimizer steps
    cb = RouterThresholdCalibrationCallback(
        train_dataset=ds,
        batch_size=8,
        calibration_clips=24,
        clamp_range=(0.15, 0.75),
        recalibrate_step=2,
        seed=42,
    )
    module = _DummyTrainerModule(model, losses)
    trainer = SimpleNamespace(global_step=0, is_global_zero=True, logger=None, precision="32-true")
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)

    cb.on_train_start(trainer, module)
    assert cb.calibration_count == 1
    tau_after_init = {lvl: float(model.get_dc_stage(lvl).tau.item()) for lvl in (2, 3)}

    for step in range(1, 5):
        model.train()
        opt.zero_grad()
        out = hjepa_forward(module, all_batches[step % len(all_batches)], "fit", cfg, normalize_batch=lambda b: None)
        out["loss"].backward()
        opt.step()
        trainer.global_step = step
        cb.on_train_batch_end(trainer, module, out, all_batches[0], step)

        if step == 1:
            assert cb.calibration_count == 1
            for lvl in (2, 3):
                assert float(model.get_dc_stage(lvl).tau.item()) == pytest.approx(tau_after_init[lvl])
        elif step == 2:
            assert cb.calibration_count == 2
            tau_after_recal = {lvl: float(model.get_dc_stage(lvl).tau.item()) for lvl in (2, 3)}
        else:
            assert cb.calibration_count == 2  # never fires again
            for lvl in (2, 3):
                assert float(model.get_dc_stage(lvl).tau.item()) == pytest.approx(tau_after_recal[lvl])
                assert model.get_dc_stage(lvl).tau.requires_grad is False

    # 4) Legacy ablation fallback: use_split_temp_sigmoid=False -> p_ratio == p_smooth == s_cos, tau=0.5
    cfg_legacy = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    cfg_legacy.nadijepa.use_split_temp_sigmoid = False
    m_leg, _ = create_world_model(cfg_legacy)
    m_leg.eval()
    with torch.no_grad():
        out_leg = m_leg.forward_dynamic_chunking(all_batches[0])
    assert torch.equal(out_leg["router_p_ratio_2"], out_leg["router_s_cos_2"])
    assert torch.equal(out_leg["router_p_smooth_2"], out_leg["router_s_cos_2"])
    assert float(out_leg["router_tau_2"].item()) == pytest.approx(0.5)

    # 5) hnet_temporal alias resolution check
    alias_cfg = OmegaConf.create(
        {"hnet_temporal": {"loss_weights": {"alpha_ratio": 0.02}, "t_ratio": 0.10, "t_smooth": 0.25}}
    )
    resolved = resolve_nadi_cfg(alias_cfg)
    assert resolved["ratio_weight"] == pytest.approx(0.02)
    assert resolved["t_ratio"] == pytest.approx(0.10)
    assert resolved["t_smooth"] == pytest.approx(0.25)


def test_split_temperature_gradient_separation():
    """Test 2: L_ratio flows strictly through t_ratio=0.10, L_dechunk flows strictly through
    t_smooth=0.25, and W_q / W_k retain strictly non-zero well-conditioned gradients even when
    |s_cos - tau| = 0.30.
    """
    torch.manual_seed(17)
    B, T, D = 2, 12, 32

    # Construct orthogonal unit vectors rotated by angle theta so cos_sim = cos(theta)
    # and s_cos = 0.5 * (1 - cos_sim) = 0.20 (so |s_cos - tau| = |0.20 - 0.50| = 0.30!).
    # cos(theta) = 1 - 2 * 0.20 = 0.60, sin(theta) = 0.80.
    e0 = torch.zeros(D)
    e1 = torch.zeros(D)
    e0[0] = 1.0
    e1[1] = 1.0
    h = torch.zeros(B, T, D)
    for t in range(T):
        # Alternate angles so every adjacent pair (t-1, t) has cos_sim == 0.60 -> s_cos == 0.20
        h[:, t] = e0 if (t % 2 == 0) else (0.6 * e0 + 0.8 * e1)

    vm = torch.ones(B, T, dtype=torch.bool)

    # (a) Verify exact temperature wiring by comparing gradients at (0.10, 0.25) vs perturbed sibling temp
    #     (Explicitly test ratio_prob_mode="sigmoid" for legacy t_ratio ablation; piecewise_linear is tested separately.)
    def _grad_from_ratio(t_ratio: float, t_smooth: float) -> torch.Tensor:
        r = CosineRouter(
            d_model=D,
            use_split_temp_sigmoid=True,
            t_ratio=t_ratio,
            t_smooth=t_smooth,
            ratio_prob_mode="sigmoid",
        )
        r.tau.fill_(0.5)
        out = r.forward_detailed(h, valid_mask=vm)
        assert torch.allclose(out.s_cos[:, 1:], torch.full((B, T - 1), 0.20), atol=1e-5)
        loss, _ = compression_ratio_loss(out.p_ratio, out.b, valid_mask=vm, target_ratio=2.0)
        loss.backward()
        return r.W_q.weight.grad.detach().clone(), r.W_k.weight.grad.detach().clone()

    def _grad_from_dechunk(t_ratio: float, t_smooth: float) -> tuple[torch.Tensor, torch.Tensor]:
        cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=D)
        cfg.nadijepa.t_ratio = t_ratio
        cfg.nadijepa.t_smooth = t_smooth
        torch.manual_seed(55)
        stage_r = CosineRouter(
            d_model=D,
            use_split_temp_sigmoid=True,
            t_ratio=t_ratio,
            t_smooth=t_smooth,
            ratio_prob_mode="piecewise_linear",
        )
        stage_r.tau.fill_(0.5)
        from models.dynamic_chunking import ResidualDechunker, gather_and_pad

        torch.manual_seed(55)
        dechunker = ResidualDechunker(d_model=D, action_dim_prev=D, num_layers=1, d_state=8, headdim=16, mamba_backend="pytorch")
        out = stage_r.forward_detailed(h, valid_mask=vm)
        y = torch.randn(B, T, D, generator=torch.Generator().manual_seed(9))
        a_prev = torch.randn(B, T, D, generator=torch.Generator().manual_seed(10))
        gathered = gather_and_pad(y, h, out.p_smooth, out.b, valid_mask=vm)
        _, _, loss_dec = dechunker(
            z_chk=gathered.z_chk,
            z_hat=None,
            p_chk=gathered.p_chk,
            p_full=out.p_smooth,
            b_full=out.b,
            a_prev_full=a_prev,
            valid_mask_prev=vm,
            y_target_full=y,
        )
        loss_dec.backward()
        return stage_r.W_q.weight.grad.detach().clone(), stage_r.W_k.weight.grad.detach().clone()

    gq_r1, gk_r1 = _grad_from_ratio(0.10, 0.25)
    gq_r2, gk_r2 = _grad_from_ratio(0.10, 0.90)  # changing t_smooth MUST NOT affect L_ratio grad
    gq_r3, _ = _grad_from_ratio(0.25, 0.25)      # changing t_ratio MUST change L_ratio grad
    assert torch.allclose(gq_r1, gq_r2, atol=1e-7)
    assert torch.allclose(gk_r1, gk_r2, atol=1e-7)
    assert not torch.allclose(gq_r1, gq_r3)

    gq_d1, gk_d1 = _grad_from_dechunk(0.10, 0.25)
    gq_d2, gk_d2 = _grad_from_dechunk(0.90, 0.25)  # changing t_ratio MUST NOT affect L_dechunk grad
    gq_d3, _ = _grad_from_dechunk(0.10, 0.10)      # changing t_smooth MUST change L_dechunk grad
    assert torch.allclose(gq_d1, gq_d2, atol=1e-7)
    assert torch.allclose(gk_d1, gk_d2, atol=1e-7)
    assert not torch.allclose(gq_d1, gq_d3)

    # (b) At |s_cos - tau| = 0.30, both W_q and W_k have strictly non-zero finite gradients
    #     from L_ratio and L_dechunk, and t_smooth=0.25 is better conditioned than t_ratio=0.10!
    assert gq_r1.abs().sum().item() > 0.0 and gk_r1.abs().sum().item() > 0.0
    assert gq_d1.abs().sum().item() > 0.0 and gk_d1.abs().sum().item() > 0.0
    assert torch.isfinite(gq_d1).all() and torch.isfinite(gk_d1).all()
    # At |s - tau| = 0.30: sigmoid'(3.0)/0.10 = 0.4517 vs sigmoid'(1.2)/0.25 = 0.7099
    assert gq_d1.norm().item() > gq_d3.norm().item()


def _ddp_global_ratio_worker(
    rank: int,
    world_size: int,
    init_file: str,
    out_file: str,
    h_full: torch.Tensor,
    vm_full: torch.Tensor,
    split_idx: int,
    tau_val: float,
):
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
        torch.manual_seed(1234)
        D = h_full.size(-1)
        router = CosineRouter(d_model=D, use_split_temp_sigmoid=True, t_ratio=0.10, t_smooth=0.25)
        router.tau.fill_(tau_val)
        ddp_router = DDP(router)

        if rank == 0:
            h_shard = h_full[:split_idx]
            vm_shard = vm_full[:split_idx]
        else:
            # Uneven sequence truncation + uneven batch size to simulate uneven dynamic chunk counts K_l
            h_shard = h_full[split_idx:, :11]
            vm_shard = vm_full[split_idx:, :11]

        out = ddp_router(h_shard, valid_mask=vm_shard, return_details=True)
        loss, emp_rate = compression_ratio_loss(
            out.p_ratio, out.b, valid_mask=vm_shard, target_ratio=2.0
        )
        loss.backward()

        torch.save(
            {
                "loss": float(loss.item()),
                "emp_rate": float(emp_rate.item()),
                "wq_grad": router.W_q.weight.grad.detach().clone(),
                "wk_grad": router.W_k.weight.grad.detach().clone(),
            },
            f"{out_file}.rank{rank}",
        )
    finally:
        dist.destroy_process_group()


def test_ddp_global_ratio_loss_forward_and_backward_equivalence(tmp_path: Path):
    """Test 3: 2-rank DDP split with uneven valid lengths and uneven chunk counts matches
    single-GPU full-batch scalar L_ratio and averaged W_q/W_k gradients to within 1e-5 in float32.
    """
    torch.manual_seed(2026)
    B, T, D = 6, 16, 32
    split_idx = 2  # Rank 0 gets 2 clips (len 16), Rank 1 gets 4 clips (truncated len 11)
    h_full = torch.randn(B, T, D)
    vm_full = torch.zeros(B, T, dtype=torch.bool)
    # Uneven valid prefix lengths across every clip
    valid_lens = [16, 7, 11, 5, 9, 4]
    for i, L in enumerate(valid_lens):
        vm_full[i, :L] = True

    tau_val = 0.42

    # Reference single-GPU full-batch pass
    torch.manual_seed(1234)
    ref_router = CosineRouter(d_model=D, use_split_temp_sigmoid=True, t_ratio=0.10, t_smooth=0.25)
    ref_router.tau.fill_(tau_val)
    ref_out = ref_router.forward_detailed(h_full, valid_mask=vm_full)
    ref_loss, ref_rate = compression_ratio_loss(
        ref_out.p_ratio, ref_out.b, valid_mask=vm_full, target_ratio=2.0
    )
    ref_loss.backward()
    ref_wq_grad = ref_router.W_q.weight.grad.detach().clone()
    ref_wk_grad = ref_router.W_k.weight.grad.detach().clone()

    init_file = str(tmp_path / "ddp_global_ratio_init")
    out_file = str(tmp_path / "ddp_global_ratio_out")
    mp.spawn(
        _ddp_global_ratio_worker,
        args=(2, init_file, out_file, h_full, vm_full, split_idx, tau_val),
        nprocs=2,
        join=True,
    )
    r0 = torch.load(f"{out_file}.rank0", map_location="cpu", weights_only=False)
    r1 = torch.load(f"{out_file}.rank1", map_location="cpu", weights_only=False)

    # Scalar loss & empirical rate match single-GPU reference identically on both ranks
    for r in (r0, r1):
        assert abs(r["loss"] - float(ref_loss.item())) < 1e-5
        assert abs(r["emp_rate"] - float(ref_rate.item())) < 1e-5
        assert torch.allclose(r["wq_grad"], ref_wq_grad, atol=1e-5, rtol=1e-5)
        assert torch.allclose(r["wk_grad"], ref_wk_grad, atol=1e-5, rtol=1e-5)


def test_inference_threshold_slider_and_online_parity(caplog):
    """Test 4: calibrate_eval_thresholds at r=1.0 returns stored tau identically, warns outside
    [0.7, 1.4], sweeping r in [0.8, 1.0, 1.25] monotonically increases boundary/wakeup counts
    without NaNs, enforces explicit eval_calibration_dataset in planning_eval, and online step
    (s_cos, b_step, p_smooth_step) matches full-sequence parallel outputs to < 1e-4 in float32.
    """
    torch.manual_seed(77)
    cfg = _make_nadijepa_cfg(num_levels=3, embed_dim=64)
    model, _ = create_world_model(cfg)
    model.eval()

    ds = _SyntheticClipDataset(n_clips=16, T=20, img_size=32, seed=99)
    val_loader = torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False)

    # Calibrate training thresholds first
    train_taus = calibrate_router_thresholds(model, val_loader, num_clips=16, clamp_range=(0.15, 0.75))

    # 1) r == 1.0 returns stored tau identically (even with dataloader=None)
    taus_r1 = calibrate_eval_thresholds(model, None, multiplier=1.0, apply_to_model=True)
    for lvl in (2, 3):
        assert taus_r1[lvl] == pytest.approx(train_taus[lvl], abs=0.0)
        assert model.get_dc_stage(lvl).router.eval_tau is None

    # 2) Warning logged when r < 0.7 or r > 1.4
    with caplog.at_level(logging.WARNING):
        calibrate_eval_thresholds(model, val_loader, multiplier=1.5, apply_to_model=False)
    assert any("outside recommended" in rec.message for rec in caplog.records)

    # 3) Explicit eval_calibration_dataset required in planning_eval when r != 1.0
    bad_eval_cfg = OmegaConf.create(
        {
            "seed": 42,
            "nadi_plan": {"threshold_multiplier": 1.25, "eval_calibration_dataset": None},
            "hierarchical_plan_config": {"level1": {"action_block": 5}},
        }
    )
    with pytest.raises(ValueError, match="eval_calibration_dataset must be explicitly set"):
        _configure_eval_threshold_slider(bad_eval_cfg, model)

    # 4) Sweeping r in [0.8, 1.0, 1.25] monotonically increases empirical boundary & wakeup counts
    val_batches = list(val_loader)
    l2_counts = []
    l3_counts = []
    online_wakeups = []

    # Build lightweight L=3 solver for closed-loop wakeup monotonicity check
    model.train()
    for lvl in (2, 3):
        model.get_level(lvl)._update_latent_action_queue(
            torch.randn(16, 1, 4),
            durations=torch.full((16, 1), 2.0),
            valid_mask=torch.ones(16, 1, dtype=torch.bool),
        )
    model.eval()

    for r in (0.8, 1.0, 1.25):
        eval_taus = calibrate_eval_thresholds(model, val_batches, multiplier=r, apply_to_model=True)
        # Higher r -> lower threshold tau_eval (more frequent firing)
        c2, c3 = 0, 0
        with torch.no_grad():
            for batch in val_batches:
                out = model.forward_dynamic_chunking(batch)
                assert torch.isfinite(out["router_p_smooth_2"]).all()
                assert torch.isfinite(out["router_p_smooth_3"]).all()
                c2 += int(out["router_b_2"][:, 1:].sum().item())
                c3 += int(out["router_b_3"][:, 1:].sum().item())
        l2_counts.append(c2)
        l3_counts.append(c3)

        # Also count online cascading wakeups on a trajectory via NadiHierarchicalSolver
        solvers = {
            lvl: GradientSolver(
                model=NadiLevelCostModel(hjepa=model, level=lvl),
                n_steps=1,
                min_its=1,
                batch_size=1,
                num_samples=1,
                device="cpu",
            )
            for lvl in (1, 2, 3)
        }
        ns = NadiHierarchicalSolver(
            hjepa=model, level_solvers=solvers, surprise_kappa=float("inf")
        )
        ns._config = HierarchicalPlanConfig(
            receding_horizon=1,
            levels=(
                PlanConfig(horizon=4, receding_horizon=1, action_block=5),
                PlanConfig(horizon=4, receding_horizon=1, action_block=1, action_dim=4),
                PlanConfig(horizon=4, receding_horizon=1, action_block=1, action_dim=4),
            ),
        )
        wakes = 0
        with torch.no_grad():
            for clip_idx in range(4):
                clip = ds[clip_idx]
                pix = clip["pixels_level1"].unsqueeze(0)
                act = clip["action_level1"].unsqueeze(0)
                vm = clip["valid_mask_level1"].unsqueeze(0)
                par_c = model.forward_dynamic_chunking(
                    {"pixels_level1": pix, "action_level1": act, "valid_mask_level1": vm}
                )
                obs0 = model.encode_pointwise_all_levels(pix[:, 0])
                ns._init_episode_caches(obs0)
                T_valid = int(vm.sum().item())
                for t in range(1, T_valid):
                    ns.caches[2].tau_plan = 999
                    ns.caches[3].tau_plan = 999
                    cl = ns.step_online_cascade(par_c["embed_1"][:, t], par_c["action_1"][:, t - 1])
                    if cl >= 2:
                        wakes += 1
        online_wakeups.append(wakes)

    assert l2_counts[0] <= l2_counts[1] <= l2_counts[2] and l2_counts[0] < l2_counts[2], (
        f"Expected monotonic L2 boundary counts across r=[0.8, 1.0, 1.25], got {l2_counts}"
    )
    assert l3_counts[0] <= l3_counts[1] <= l3_counts[2], (
        f"Expected monotonic L3 boundary counts across r=[0.8, 1.0, 1.25], got {l3_counts}"
    )
    assert online_wakeups[0] <= online_wakeups[1] <= online_wakeups[2], (
        f"Expected monotonic online wakeups across r=[0.8, 1.0, 1.25], got {online_wakeups}"
    )

    # 5) Online step-by-step parity for s_cos, b_step, p_smooth_step against parallel forward (< 1e-4)
    # Test with non-trivial shifted eval_tau (from r=1.25)
    stage2 = model.get_dc_stage(2)
    B, T, D, D_a = 2, 18, 64, 64
    y_test = torch.randn(B, T, D)
    a_test = torch.randn(B, T - 1, D_a)
    a_prev = shift_prev_actions(a_test, T)
    with torch.no_grad():
        h_par = stage2.outer_encoder(y_test, a_prev)
        par_out = stage2.router.forward_detailed(h_par)

        enc_cache = stage2.outer_encoder.allocate_inference_cache(B)
        k_prev = None
        s_steps, p_steps, b_steps = [], [], []
        for t in range(T):
            h_t, enc_cache = stage2.outer_encoder.step(y_test[:, t], a_prev[:, t], enc_cache)
            s_t, _, p_s_t, b_t, k_prev = stage2.router.step(h_t, k_prev, return_details=True)
            s_steps.append(s_t)
            p_steps.append(p_s_t)
            b_steps.append(b_t)
        s_seq = torch.stack(s_steps, dim=1)
        p_seq = torch.stack(p_steps, dim=1)
        b_seq = torch.stack(b_steps, dim=1)

    assert (par_out.s_cos - s_seq).abs().max().item() < 1e-4
    assert (par_out.p_smooth - p_seq).abs().max().item() < 1e-4
    assert torch.equal(par_out.b, b_seq)


def test_piecewise_linear_ratio_ramp_non_saturation_and_legacy_fallback():
    """Verify Fix 1: piecewise_linear p_ratio anchors at tau (p=0.5), avoids saturation at s=0.99,
    matches online step() parity, and falls back to sigmoid when ratio_prob_mode is missing (v1 ckpt).
    """
    torch.manual_seed(33)
    B, T, D = 2, 10, 32

    # Construct adjacent pairs with s_cos == 0.99 (cos_sim = -0.98) to test extreme saturation!
    e0 = torch.zeros(D)
    e1 = torch.zeros(D)
    e0[0] = 1.0
    e1[1] = 1.0
    cos_t = -0.98
    sin_t = (1.0 - cos_t**2) ** 0.5
    h = torch.zeros(B, T, D)
    for t in range(T):
        if t % 2 == 0:
            h[:, t] = e0
        else:
            # Flip sign on odd pairs relative to previous so every step has cos_sim = -0.98 -> s_cos = 0.99
            h[:, t] = cos_t * e0 + sin_t * e1
        # Simpler: alternate between +v and rotated v?Wait: (t=1->t=2) is (cos e0 + sin e1) vs e0 -> cos_sim = cos_t!
        # Every adjacent pair has dot product = cos_t = -0.98!
    vm = torch.ones(B, T, dtype=torch.bool)

    r_pw = CosineRouter(d_model=D, use_split_temp_sigmoid=True, ratio_prob_mode="piecewise_linear")
    r_sig = CosineRouter(d_model=D, use_split_temp_sigmoid=True, t_ratio=0.10, ratio_prob_mode="sigmoid")
    r_pw.tau.fill_(0.25)
    r_sig.tau.fill_(0.25)

    out_pw = r_pw.forward_detailed(h, valid_mask=vm)
    assert torch.allclose(out_pw.s_cos[:, 1:], torch.full((B, T - 1), 0.99), atol=1e-4)
    # Piecewise linear p_ratio(0.99) with tau=0.25 = 0.5 + 0.5*(0.99-0.25)/0.75 = 0.9933
    assert torch.allclose(out_pw.p_ratio[:, 1:], torch.full((B, T - 1), 0.5 + 0.5 * (0.99 - 0.25) / 0.75), atol=1e-4)
    assert torch.equal(out_pw.b, out_pw.p_ratio >= 0.5)

    loss_pw, _ = compression_ratio_loss(out_pw.p_ratio, out_pw.b, valid_mask=vm, target_ratio=2.0)
    loss_pw.backward()
    grad_pw = r_pw.W_q.weight.grad.norm().item()

    out_sig = r_sig.forward_detailed(h, valid_mask=vm)
    loss_sig, _ = compression_ratio_loss(out_sig.p_ratio, out_sig.b, valid_mask=vm, target_ratio=2.0)
    loss_sig.backward()
    grad_sig = r_sig.W_q.weight.grad.norm().item()

    # Piecewise-linear slope at s=0.99 is 0.667 vs sigmoid'(7.4)/0.10 = 0.0061 -> >100x stronger gradient!
    assert grad_pw > 50.0 * grad_sig, f"Expected >50x stronger recovery grad, got pw={grad_pw:.4g} vs sig={grad_sig:.4g}"

    # Verify step() matches forward_detailed() for p_ratio in piecewise_linear mode
    k_prev = None
    p_ratios_step = []
    with torch.no_grad():
        for t in range(T):
            _, p_r_t, _, _, k_prev = r_pw.step(h[:, t], k_prev, return_details=True)
            p_ratios_step.append(p_r_t)
    assert torch.allclose(torch.stack(p_ratios_step, dim=1), out_pw.p_ratio, atol=1e-5)

    # Legacy pickled v1 checkpoint compatibility: missing ratio_prob_mode attribute falls back to sigmoid
    delattr(r_pw, "ratio_prob_mode")
    with torch.no_grad():
        out_legacy = r_pw.forward_detailed(h, valid_mask=vm)
    assert torch.allclose(out_legacy.p_ratio, out_sig.p_ratio, atol=1e-6)


def test_recalibrate_epoch_fires_once_at_epoch1_end():
    """Verify Fix 1: recalibrate_epoch=1 fires once at on_train_epoch_end(epoch=0) and stays frozen."""
    torch.manual_seed(11)
    cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    model, losses = create_world_model(cfg)
    ds = _SyntheticClipDataset(n_clips=16, T=16, img_size=32, seed=5)
    cb = RouterThresholdCalibrationCallback(
        train_dataset=ds,
        batch_size=8,
        calibration_clips=16,
        clamp_range=(0.25, 0.75),
        recalibrate_step=None,
        recalibrate_epoch=1,
        seed=42,
    )
    module = _DummyTrainerModule(model, losses)
    trainer = SimpleNamespace(global_step=0, current_epoch=0, is_global_zero=True, logger=None, precision="32-true")

    cb.on_train_start(trainer, module)
    assert cb.calibration_count == 1
    assert 0.25 - 1e-6 <= float(model.get_dc_stage(2).tau.item()) <= 0.75 + 1e-6

    # Mid-epoch batch_end must NOT trigger recalibration when recalibrate_step is None
    trainer.global_step = 50
    cb.on_train_batch_end(trainer, module, None, None, 0)
    assert cb.calibration_count == 1

    # End of Epoch 1 (current_epoch=0 -> completed_epochs=1) triggers recalibration once
    cb.on_train_epoch_end(trainer, module)
    assert cb.calibration_count == 2
    assert cb._recal_done is True

    # End of Epoch 2 (current_epoch=1 -> completed_epochs=2) must NOT fire again
    trainer.current_epoch = 1
    cb.on_train_epoch_end(trainer, module)
    assert cb.calibration_count == 2


def test_layernorm_projector_has_zero_train_eval_drift():
    """Verify v3 LayerNorm(2048) MLP projector has no BatchNorm1d and zero train/eval output drift."""
    from models.module import build_projector

    proj_ln = build_projector({"type": "mlp", "norm": "layernorm"}, input_dim=192, output_dim=192)
    assert any(isinstance(m, torch.nn.LayerNorm) for m in proj_ln.modules())
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in proj_ln.modules())

    # Default remains BatchNorm1d for backward compatibility with official Arm 1a
    proj_bn = build_projector({"type": "mlp"}, input_dim=192, output_dim=192)
    assert any(isinstance(m, torch.nn.BatchNorm1d) for m in proj_bn.modules())

    torch.manual_seed(0)
    x = torch.randn(4, 192)
    proj_ln.train()
    y_train = proj_ln(x)
    proj_ln.eval()
    y_eval = proj_ln(x)
    assert torch.allclose(y_train, y_eval, atol=1e-6)


def test_refresh_batchnorm_stats_fixes_eval_drift_without_side_effects():
    """Verify refresh_batchnorm_stats eliminates BN eval drift without touching router tau or action queue."""
    from types import SimpleNamespace
    from utils import BatchNormRefreshCallback, refresh_batchnorm_stats

    torch.manual_seed(21)
    cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    cfg.level1.encoder.projector.norm = "batchnorm"
    cfg.level1.predictor.projector.norm = "batchnorm"
    cfg.level2.predictor.projector.norm = "batchnorm"
    cfg.nadijepa.router_type = "momentum_surprise"
    cfg.nadijepa.min_chunk_dt = 2
    cfg.level2.dc.min_chunk_dt = 2

    model, _ = create_world_model(cfg)
    bn_layers = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    assert len(bn_layers) >= 2

    ds = _SyntheticClipDataset(n_clips=8, T=10, img_size=32, seed=11)
    batch = {
        "pixels_level1": torch.stack([ds[i]["pixels_level1"] for i in range(4)], dim=0),
        "action_level1": torch.stack([ds[i]["action_level1"] for i in range(4)], dim=0),
        "valid_mask_level1": torch.stack([ds[i]["valid_mask_level1"] for i in range(4)], dim=0),
    }

    # Simulate severe Ep 0-5 stale BN running stats
    for bn in bn_layers:
        bn.running_mean.fill_(15.0)
        bn.running_var.fill_(0.01)

    stage2 = model.get_dc_stage(2)
    tau_before = stage2.router.tau.clone()
    q_before = model.get_level(2).latent_action_queue.clone()
    orig_momenta = [bn.momentum for bn in bn_layers]

    model.eval()
    with torch.no_grad():
        z_stale = model.forward_dynamic_chunking(batch)["embed_1"]

    n_run = refresh_batchnorm_stats(model, [batch], max_batches=2)
    assert n_run == 1

    # Zero side effects on router tau, action queue, training flags, and BN momentum
    assert torch.equal(stage2.router.tau, tau_before)
    assert torch.equal(model.get_level(2).latent_action_queue, q_before)
    assert [bn.momentum for bn in bn_layers] == orig_momenta
    assert all(not m.training for m in model.modules())

    # After refresh, eval() matches batch-normalized forward cleanly and restores full rank
    with torch.no_grad():
        z_fresh = model.forward_dynamic_chunking(batch)["embed_1"]
    from loss import compute_effective_rank

    er_stale = float(compute_effective_rank(z_stale, mask=batch["valid_mask_level1"], center=False).item())
    er_fresh = float(compute_effective_rank(z_fresh, mask=batch["valid_mask_level1"], center=False).item())
    assert er_stale < 2.0
    assert er_fresh > 10.0
    assert float(z_fresh.std().item()) > 10.0 * float(z_stale.std().item())

    # Callback skips sanity_checking and runs on real validation start
    cb = BatchNormRefreshCallback(train_dataset=ds, batch_size=4, max_batches=2, seed=42)
    pl_mod = SimpleNamespace(model=model)
    cb.on_validation_start(SimpleNamespace(sanity_checking=True, current_epoch=0, precision="32-true", is_global_zero=True), pl_mod)
    assert cb.refresh_count == 0
    cb.on_validation_start(SimpleNamespace(sanity_checking=False, current_epoch=0, precision="32-true", is_global_zero=True), pl_mod)
    assert cb.refresh_count == 1


def test_momentum_surprise_router_parallel_online_parity_and_min_dt():
    """Verify MomentumSurpriseRouter parallel/step parity, min_dt=2 zero-dt1 invariant, and EMA tau."""
    from models.dynamic_chunking import MomentumSurpriseRouter, apply_causal_min_dt

    torch.manual_seed(7)
    B, T, D = 3, 12, 32
    router = MomentumSurpriseRouter(
        d_model=D,
        min_chunk_dt=2,
        target_ratio=3.0,
        tau_ema_momentum=0.1,
    )
    h = torch.randn(B, T, D, requires_grad=True)
    y = torch.randn(B, T, D, requires_grad=True)
    vm = torch.ones(B, T, dtype=torch.bool)
    vm[2, -3:] = False

    # 1. Training mode updates EMA tau and flows gradients to pred + h, NOT to y
    tau_before = float(router.tau.item())
    router.train()
    out_tr = router.forward_detailed(h, valid_mask=vm, y_target=y)
    assert out_tr.aux_loss is not None and out_tr.aux_loss.requires_grad
    assert float(router.tau.item()) != tau_before
    out_tr.aux_loss.backward()
    assert h.grad is not None and h.grad.abs().sum().item() > 0.0
    assert y.grad is None  # y_target must stay detached!
    assert all(p.grad is not None for p in router.pred.parameters())

    # 2. min_dt=2 enforces zero dt=1 chunks even when tau=0 (every step above threshold)
    router.eval()
    tau_frozen = float(router.tau.item())
    with torch.no_grad():
        out_all_high = router.forward_detailed(h.detach(), valid_mask=vm, tau_override=0.0, y_target=y.detach())
    assert float(router.tau.item()) == tau_frozen  # frozen in eval()
    for i in range(B):
        idx = torch.nonzero(out_all_high.b[i], as_tuple=False).squeeze(-1).tolist()
        dts = [idx[k + 1] - idx[k] for k in range(len(idx) - 1)]
        assert all(d >= 2 for d in dts), f"Found dt < 2 with min_chunk_dt=2: {dts}"

    # 3. Bit-for-bit parallel vs online step() parity on full valid sequence
    vm_full = torch.ones(B, T, dtype=torch.bool)
    with torch.no_grad():
        out_par = router.forward_detailed(h.detach(), valid_mask=vm_full, y_target=y.detach())
        state = None
        s_steps, p_r_steps, p_s_steps, b_steps = [], [], [], []
        for t in range(T):
            s_t, p_r_t, p_s_t, b_t, state = router.step(
                h.detach()[:, t], state, y_t=y.detach()[:, t], return_details=True
            )
            s_steps.append(s_t)
            p_r_steps.append(p_r_t)
            p_s_steps.append(p_s_t)
            b_steps.append(b_t)
    assert torch.allclose(torch.stack(s_steps, dim=1), out_par.s_cos, atol=1e-6)
    assert torch.allclose(torch.stack(p_r_steps, dim=1), out_par.p_ratio, atol=1e-6)
    assert torch.allclose(torch.stack(p_s_steps, dim=1), out_par.p_smooth, atol=1e-6)
    assert torch.equal(torch.stack(b_steps, dim=1), out_par.b)

    # Sanity check apply_causal_min_dt helper directly
    b_ones = torch.ones(1, 6, dtype=torch.bool)
    b_deb = apply_causal_min_dt(b_ones, b_ones, min_dt=2)
    assert b_deb[0].tolist() == [True, False, True, False, True, False]


def test_momentum_surprise_end_to_end_hjepa_and_nadi_solver_sched_floor():
    """Verify full v3 HJEPA (LayerNorm + MomentumSurpriseRouter + min_dt=2) train, calibrate & NadiSolver."""
    from models.dynamic_chunking import MomentumSurpriseRouter
    from nadi_solver import NadiHierarchicalSolver, NadiLevelCostModel

    torch.manual_seed(13)
    cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    cfg.level1.encoder.projector.norm = "layernorm"
    cfg.level1.predictor.projector.norm = "layernorm"
    cfg.level2.predictor.projector.norm = "layernorm"
    cfg.nadijepa.router_type = "momentum_surprise"
    cfg.nadijepa.min_chunk_dt = 2
    cfg.nadijepa.surprise_weight = 0.5
    cfg.nadijepa.threshold_clamp = [0.005, 0.85]
    cfg.level2.dc.target_ratio = 3.0
    cfg.level2.dc.min_chunk_dt = 2

    model, losses = create_world_model(cfg)
    assert isinstance(model.get_dc_stage(2).router, MomentumSurpriseRouter)
    assert not any(isinstance(m, torch.nn.BatchNorm1d) for m in model.modules())

    # 1. Calibrate + forward/backward pass with zero unused params
    ds = _SyntheticClipDataset(n_clips=8, T=12, img_size=32, seed=9)
    batch = {
        "pixels_level1": torch.stack([ds[i]["pixels_level1"] for i in range(4)], dim=0),
        "action_level1": torch.stack([ds[i]["action_level1"] for i in range(4)], dim=0),
        "valid_mask_level1": torch.stack([ds[i]["valid_mask_level1"] for i in range(4)], dim=0),
    }
    taus = calibrate_router_thresholds(model, [batch], num_clips=4, clamp_range=(0.005, 0.85))
    assert 0.005 - 1e-6 <= taus[2] <= 0.85 + 1e-6

    model.train()
    module = _DummyTrainerModule(model, losses)
    out = hjepa_forward(module, batch, "fit", cfg, normalize_batch=lambda b: None)
    assert "surp_loss_level2" in out and torch.isfinite(out["surp_loss_level2"])
    out["loss"].backward()
    for name, p in model.get_dc_stage(2).router.named_parameters():
        assert p.grad is not None, f"Missing grad on MomentumSurpriseRouter.{name}"

    # 2. NadiHierarchicalSolver online cascade + sched_floor / sched_slack + wake_reason telemetry
    model.eval()
    import gymnasium as gym
    import numpy as np

    level_solvers = {}
    for lvl in (1, 2):
        cm = NadiLevelCostModel(hjepa=model, level=lvl)
        level_solvers[lvl] = GradientSolver(
            model=cm,
            batch_size=2,
            num_samples=2,
            n_steps=1,
            min_its=1,
            device="cpu",
        )
    solver = NadiHierarchicalSolver(
        hjepa=model,
        level_solvers=level_solvers,
        min_sched_steps=2,
        sched_slack=1,
        surprise_kappa=float("inf"),
    )
    plan_cfg = HierarchicalPlanConfig(
        receding_horizon=1,
        levels=(
            PlanConfig(receding_horizon=1, horizon=3, pre_decay_horizon=3, action_block=5, cost_last_n=1, action_cost_weight=0.0),
            PlanConfig(receding_horizon=1, horizon=4, action_block=1, action_dim=4, cost_last_n=1, action_cost_weight=0.0, horizon_one_goal_cost_space="upper"),
        ),
    )
    act_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1, 2), dtype=np.float32)
    solver.configure(action_space=act_space, n_envs=1, config=plan_cfg)

    obs = torch.randn(1, 1, 3, 32, 32)
    goal = torch.randn(1, 1, 3, 32, 32)
    res0 = solver.solve({"pixels": obs, "goal": goal}, steps_taken=0, eval_budget=40)
    assert res0["highest_replan_level"] == 2
    assert solver.caches[2].tau_plan >= 2  # respects min_sched_steps=2 & min_chunk_dt=2
    assert solver.level_solvers[2].solve_records[-1]["wake_reason"] == "init"

    # Force tau_plan=2 with sched_slack=1 -> sched_threshold=3; with router suppressed:
    # step 1 (elapsed=1): stays in chunk (cascade=1)
    # step 2 (elapsed=2): stays in chunk (cascade=1)
    # step 3 (elapsed=3): sched_fired wakes L2 (cascade=2, wake_reason='sched')
    solver.caches[2].tau_plan = 2
    r1 = solver.solve({"pixels": obs, "goal": goal}, steps_taken=5, eval_budget=40, forced_router_pulse={2: False})
    r2 = solver.solve({"pixels": obs, "goal": goal}, steps_taken=10, eval_budget=40, forced_router_pulse={2: False})
    r3 = solver.solve({"pixels": obs, "goal": goal}, steps_taken=15, eval_budget=40, forced_router_pulse={2: False})
    assert r1["highest_replan_level"] == 1
    assert r2["highest_replan_level"] == 1
    assert r3["highest_replan_level"] == 2
    assert solver.wake_reason_counts[2]["sched"] == 1
    assert solver.level_solvers[2].solve_records[-1]["wake_reason"] == "sched"

    # #4 fix check: sched boundary must reset MomentumSurpriseRouter since_last counter so next tick cannot fire dt=1!
    assert int(solver.caches[2].k_prev[1].item()) == 0
    model.get_dc_stage(2).router.tau.fill_(0.0)
    r4 = solver.solve({"pixels": obs, "goal": goal}, steps_taken=20, eval_budget=40)
    assert r4["highest_replan_level"] == 1
    r5 = solver.solve({"pixels": obs, "goal": goal}, steps_taken=25, eval_budget=40)
    assert r5["highest_replan_level"] == 2
    assert solver.level_solvers[2].solve_records[-1]["wake_reason"] == "router"


def test_momentum_surprise_uncalibrated_arm4b_and_calibrate_flag():
    """#1 fix: MomentumSurpriseRouter honors use_split_temp_sigmoid=False (tau=0.5) and calibrate_thresholds=False."""
    torch.manual_seed(21)

    # 1. Arm 4b: calibrate_thresholds=False & use_split_temp_sigmoid=False -> fixed tau=0.5, raw p=s_cos
    cfg_4b = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    cfg_4b.nadijepa.router_type = "momentum_surprise"
    cfg_4b.nadijepa.calibrate_thresholds = False
    cfg_4b.nadijepa.use_split_temp_sigmoid = False
    cfg_4b.nadijepa.tau_ema_momentum = 0.25
    model_4b, _ = create_world_model(cfg_4b)
    router_4b = model_4b.get_dc_stage(2).router
    assert isinstance(router_4b, MomentumSurpriseRouter)
    assert float(router_4b.tau.item()) == pytest.approx(0.5)
    assert float(router_4b.active_tau.item()) == pytest.approx(0.5)

    B, T, D = 2, 8, 64
    h = torch.randn(B, T, D)
    y = torch.randn(B, T, D)
    vm = torch.ones(B, T, dtype=torch.bool)
    router_4b.train()
    out_4b = router_4b.forward_detailed(h, valid_mask=vm, y_target=y)
    assert float(router_4b.tau.item()) == pytest.approx(0.5)
    assert float(out_4b.tau.item()) == pytest.approx(0.5)
    assert torch.allclose(out_4b.p_ratio, out_4b.s_cos, atol=1e-6)
    assert torch.allclose(out_4b.p_smooth, out_4b.s_cos, atol=1e-6)

    # calibrate_router_thresholds must skip and preserve tau=0.5
    ds = _SyntheticClipDataset(n_clips=4, T=8, img_size=32, seed=3)
    batch = {
        "pixels_level1": torch.stack([ds[i]["pixels_level1"] for i in range(4)], dim=0),
        "action_level1": torch.stack([ds[i]["action_level1"] for i in range(4)], dim=0),
        "valid_mask_level1": torch.stack([ds[i]["valid_mask_level1"] for i in range(4)], dim=0),
    }
    taus = calibrate_router_thresholds(model_4b, [batch], num_clips=4)
    assert taus[2] == pytest.approx(0.5)

    # Bit-for-bit parallel vs step() parity under use_split_temp_sigmoid=False
    router_4b.eval()
    with torch.no_grad():
        state = None
        s_steps, p_r_steps, p_s_steps, b_steps = [], [], [], []
        for t in range(T):
            s_t, p_r_t, p_s_t, b_t, state = router_4b.step(
                h[:, t], state, y_t=y[:, t], return_details=True
            )
            s_steps.append(s_t)
            p_r_steps.append(p_r_t)
            p_s_steps.append(p_s_t)
            b_steps.append(b_t)
    assert torch.allclose(torch.stack(p_r_steps, dim=1), out_4b.p_ratio, atol=1e-6)
    assert torch.allclose(torch.stack(p_s_steps, dim=1), out_4b.p_smooth, atol=1e-6)
    assert torch.equal(torch.stack(b_steps, dim=1), out_4b.b)

    # 2. calibrate_thresholds=False with use_split_temp_sigmoid=True keeps initial tau=0.20 frozen
    cfg_nocal = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    cfg_nocal.nadijepa.router_type = "momentum_surprise"
    cfg_nocal.nadijepa.calibrate_thresholds = False
    cfg_nocal.nadijepa.use_split_temp_sigmoid = True
    cfg_nocal.nadijepa.tau_ema_momentum = 0.25
    model_nocal, _ = create_world_model(cfg_nocal)
    router_nocal = model_nocal.get_dc_stage(2).router
    assert float(router_nocal.tau.item()) == pytest.approx(0.20)
    router_nocal.train()
    _ = router_nocal.forward_detailed(h, valid_mask=vm, y_target=y)
    assert float(router_nocal.tau.item()) == pytest.approx(0.20)


def test_option3a_momentum_surprise_zero_ratio_loss_and_cosine_ddp_guard():
    """#3 Option 3A: momentum_surprise sets ratio_loss=0 while keeping boundary_rate, and cosine ratio_weight=0 stays DDP-safe."""
    torch.manual_seed(31)
    ds = _SyntheticClipDataset(n_clips=4, T=8, img_size=32, seed=11)
    batch = {
        "pixels_level1": torch.stack([ds[i]["pixels_level1"] for i in range(4)], dim=0),
        "action_level1": torch.stack([ds[i]["action_level1"] for i in range(4)], dim=0),
        "valid_mask_level1": torch.stack([ds[i]["valid_mask_level1"] for i in range(4)], dim=0),
    }

    # 1. MomentumSurpriseRouter with ratio_weight=0.0 skips compression_ratio_loss & logs accurate boundary_rate_level2
    cfg_ms = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    cfg_ms.nadijepa.router_type = "momentum_surprise"
    cfg_ms.nadijepa.ratio_weight = 0.0
    model_ms, losses_ms = create_world_model(cfg_ms)
    model_ms.train()
    mod_ms = _DummyTrainerModule(model_ms, losses_ms)
    out_ms = hjepa_forward(mod_ms, dict(batch), "fit", cfg_ms, normalize_batch=lambda b: None)
    assert float(out_ms["ratio_loss_level2"].item()) == pytest.approx(0.0)
    assert not out_ms["ratio_loss_level2"].requires_grad
    b_dense = out_ms["router_b_2"]
    vm_l1 = out_ms["valid_mask_1"]
    expected_rate = float(
        (b_dense[:, 1:].float() * vm_l1[:, 1:].float()).sum().item()
        / vm_l1[:, 1:].float().sum().item()
    )
    assert float(out_ms["boundary_rate_level2"].item()) == pytest.approx(expected_rate, abs=1e-6)
    out_ms["loss"].backward()
    unused_ms = [n for n, p in model_ms.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused_ms, f"Unused params in momentum_surprise ratio_weight=0.0: {unused_ms}"

    # 2. CosineRouter with ratio_weight=0.0 and dechunk_weight=0.0 stays DDP-safe via router zero-touch
    cfg_cos = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    cfg_cos.nadijepa.router_type = "cosine"
    cfg_cos.nadijepa.ratio_weight = 0.0
    cfg_cos.nadijepa.dechunk_weight = 0.0
    model_cos, losses_cos = create_world_model(cfg_cos)
    model_cos.train()
    mod_cos = _DummyTrainerModule(model_cos, losses_cos)
    out_cos = hjepa_forward(mod_cos, dict(batch), "fit", cfg_cos, normalize_batch=lambda b: None)
    out_cos["loss"].backward()
    unused_cos = [n for n, p in model_cos.named_parameters() if p.requires_grad and p.grad is None]
    assert not unused_cos, f"Unused params in cosine ratio_weight=0.0 + dechunk_weight=0.0: {unused_cos}"


def test_solve_post_debounce_tau_iid_autocorr_finite_t_and_min_dt1():
    """#2 fix: solve_post_debounce_tau matches raw quantile at min_dt=1 and hits exact target rate at min_dt=2."""
    torch.manual_seed(42)

    # 1. min_chunk_dt=1 short-circuits to exact torch.quantile(1 - target_rate)
    B, T = 64, 16
    s_iid = torch.rand(B, T)
    s_iid[:, 0] = 1.0
    vm = torch.ones(B, T, dtype=torch.bool)
    tau_dt1 = solve_post_debounce_tau(
        s_iid, vm, target_rate=1.0 / 3.0, min_chunk_dt=1, clamp_range=(0.01, 0.90)
    )
    expected_q = float(torch.quantile(s_iid[:, 1:].reshape(-1), 1.0 - 1.0 / 3.0).clamp(0.01, 0.90).item())
    assert tau_dt1 == pytest.approx(expected_q, abs=1e-6)

    # 2. min_chunk_dt=2 on i.i.d. scores: post-debounce rate over t>=2 matches 1/3 (whereas raw quantile gives ~0.25)
    tau_iid = solve_post_debounce_tau(
        s_iid, vm, target_rate=1.0 / 3.0, min_chunk_dt=2, clamp_range=(0.01, 0.90)
    )
    rate_iid = measure_post_debounce_rate(s_iid, vm, tau_iid, min_chunk_dt=2)
    assert abs(rate_iid - 1.0 / 3.0) < 0.015, f"Expected post-debounce rate ~0.333 on i.i.d., got {rate_iid}"
    assert tau_iid < expected_q - 0.05  # bisected tau must be lower than raw quantile to compensate for cooldown

    # 3. min_chunk_dt=2 on strongly temporally autocorrelated AR(1) scores (rho=0.85)
    B_ac, T_ac = 128, 16
    z = torch.zeros(B_ac, T_ac)
    z[:, 0] = torch.randn(B_ac)
    for t in range(1, T_ac):
        z[:, t] = 0.85 * z[:, t - 1] + (1.0 - 0.85**2) ** 0.5 * torch.randn(B_ac)
    s_ac = torch.sigmoid(z)
    s_ac[:, 0] = 1.0
    vm_ac = torch.ones(B_ac, T_ac, dtype=torch.bool)
    tau_ac = solve_post_debounce_tau(
        s_ac, vm_ac, target_rate=1.0 / 3.0, min_chunk_dt=2, clamp_range=(0.01, 0.90)
    )
    rate_ac = measure_post_debounce_rate(s_ac, vm_ac, tau_ac, min_chunk_dt=2)
    assert abs(rate_ac - 1.0 / 3.0) < 0.02, f"Expected post-debounce rate ~0.333 on AR(1), got {rate_ac}"

    # 4. Finite-T (T=16) measurement excludes forced cooldown slot t=1:
    # Even when s[:, 1] = 1.0 everywhere and s[:, 2:] = 1.0 everywhere, b[:, 1] is forced False,
    # b[:, 2::2] are True (7 out of 14 slots in t=2..15 -> exact 0.50, NOT 7/15=0.4667!).
    s_ones = torch.ones(4, 16)
    vm_ones = torch.ones(4, 16, dtype=torch.bool)
    rate_max = measure_post_debounce_rate(s_ones, vm_ones, tau=0.5, min_chunk_dt=2)
    assert rate_max == pytest.approx(0.5, abs=1e-6)


def _ddp_tau_ema_worker(
    rank: int,
    world_size: int,
    init_file: str,
    out_file: str,
    h_full: torch.Tensor,
    y_full: torch.Tensor,
    vm_full: torch.Tensor,
    split_idx: int,
):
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
        torch.manual_seed(909)
        D = h_full.size(-1)
        router = MomentumSurpriseRouter(
            d_model=D,
            min_chunk_dt=2,
            target_ratio=3.0,
            tau_ema_momentum=0.25,
            tau_clamp=(0.01, 0.90),
        )
        router.train()
        if rank == 0:
            h_s = h_full[:split_idx]
            y_s = y_full[:split_idx]
            vm_s = vm_full[:split_idx]
        else:
            # Uneven batch size & truncated sequence length T=10 vs T=16
            h_s = h_full[split_idx:, :10]
            y_s = y_full[split_idx:, :10]
            vm_s = vm_full[split_idx:, :10]

        _ = router.forward_detailed(h_s, valid_mask=vm_s, y_target=y_s)
        # Second pass with rank 1 degenerate T=1 to guarantee zero DDP deadlock
        if rank == 0:
            _ = router.forward_detailed(h_s, valid_mask=vm_s, y_target=y_s)
        else:
            _ = router.forward_detailed(h_s[:, :1], valid_mask=vm_s[:, :1], y_target=y_s[:, :1])

        torch.save({"tau": float(router.tau.item())}, f"{out_file}.rank{rank}")
    finally:
        dist.destroy_process_group()


def test_ddp_update_tau_ema_post_debounce_global_parity_and_uneven_shapes(tmp_path: Path):
    """#2 fix: 2-rank DDP _update_tau_ema matches single-process global post-debounce bisection with uneven (B, T) and T=1."""
    torch.manual_seed(2027)
    B, T, D = 8, 16, 32
    split_idx = 3  # Rank 0 gets 3 clips (T=16), Rank 1 gets 5 clips (T=10)
    h_full = torch.randn(B, T, D)
    y_full = torch.randn(B, T, D)
    vm_full = torch.zeros(B, T, dtype=torch.bool)
    lens = [16, 12, 16, 10, 8, 10, 6, 9]
    for i, L in enumerate(lens):
        vm_full[i, :L] = True

    init_file = str(tmp_path / "ddp_tau_ema_init")
    out_file = str(tmp_path / "ddp_tau_ema_out")
    mp.spawn(
        _ddp_tau_ema_worker,
        args=(2, init_file, out_file, h_full, y_full, vm_full, split_idx),
        nprocs=2,
        join=True,
    )
    r0 = torch.load(f"{out_file}.rank0", weights_only=False)
    r1 = torch.load(f"{out_file}.rank1", weights_only=False)
    assert r0["tau"] == pytest.approx(r1["tau"], abs=1e-7)

    # Compare against exact single-process reference on the identical global padded batch
    torch.manual_seed(909)
    ref_router = MomentumSurpriseRouter(
        d_model=D,
        min_chunk_dt=2,
        target_ratio=3.0,
        tau_ema_momentum=0.25,
        tau_clamp=(0.01, 0.90),
    )
    ref_router.train()
    # Pass 1: global batch (all clips with rank 1 clipped at T=10)
    vm_pass1 = vm_full.clone()
    vm_pass1[split_idx:, 10:] = False
    _ = ref_router.forward_detailed(h_full, valid_mask=vm_pass1, y_target=y_full)
    # Pass 2: rank 0 has clips [:split_idx], rank 1 has T=1 (no t>=1 scores)
    vm_pass2 = vm_full.clone()
    vm_pass2[split_idx:, 1:] = False
    _ = ref_router.forward_detailed(h_full, valid_mask=vm_pass2, y_target=y_full)
    assert r0["tau"] == pytest.approx(float(ref_router.tau.item()), abs=1e-5)


def test_calibrate_eval_thresholds_post_debounce_r1_identity_and_linear_slider():
    """#2 fix: calibrate_eval_thresholds keeps r=1.0 identity and linearly scales post-debounce rate at r in {0.75, 1.20}."""
    torch.manual_seed(88)
    cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    cfg.nadijepa.router_type = "momentum_surprise"
    cfg.nadijepa.min_chunk_dt = 2
    cfg.level2.dc.target_ratio = 3.0
    cfg.level2.dc.min_chunk_dt = 2
    model, _ = create_world_model(cfg)
    model.eval()

    ds = _SyntheticClipDataset(n_clips=24, T=16, img_size=32, seed=44)
    val_batches = list(torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False))

    # Step-0 post-debounce calibration should hit ~1/3 post-debounce rate
    cal_taus = calibrate_router_thresholds(model, val_batches, num_clips=24, clamp_range=(0.01, 0.90))
    tau_ckpt = cal_taus[2]

    # Collect 2D validation scores once to inspect post-debounce rates directly
    def _measure_model_rate(m) -> float:
        s_list, vm_list = [], []
        with torch.no_grad():
            for b in val_batches:
                out = m.forward_dynamic_chunking(b)
                s_list.append(out["router_s_cos_2"])
                vm_list.append(out["valid_mask_1"])
        s_all = torch.cat(s_list, dim=0)
        vm_all = torch.cat(vm_list, dim=0)
        tau_active = float(m.get_dc_stage(2).router.active_tau.item())
        return measure_post_debounce_rate(s_all, vm_all, tau_active, min_chunk_dt=2)

    # 1. r == 1.0 exact identity (zero discontinuity)
    taus_r1 = calibrate_eval_thresholds(model, None, multiplier=1.0, apply_to_model=True)
    assert taus_r1[2] == pytest.approx(tau_ckpt, abs=0.0)
    assert model.get_dc_stage(2).router.eval_tau is None
    f_base = _measure_model_rate(model)
    assert abs(f_base - 1.0 / 3.0) < 0.03

    # 2. r = 0.75 and r = 1.20 linearly scale true post-debounce rate
    taus_075 = calibrate_eval_thresholds(model, val_batches, multiplier=0.75, apply_to_model=True)
    f_075 = _measure_model_rate(model)
    taus_120 = calibrate_eval_thresholds(model, val_batches, multiplier=1.20, apply_to_model=True)
    f_120 = _measure_model_rate(model)

    assert taus_075[2] > tau_ckpt > taus_120[2]
    assert f_075 < f_base < f_120
    assert abs(f_075 - 0.75 * f_base) < 0.03, f"Expected f(0.75)≈{0.75 * f_base:.3f}, got {f_075:.3f}"
    assert abs(f_120 - 1.20 * f_base) < 0.03, f"Expected f(1.20)≈{1.20 * f_base:.3f}, got {f_120:.3f}"

    # 3. Extreme r clamps safely below 1 / min_chunk_dt (0.5)
    calibrate_eval_thresholds(model, val_batches, multiplier=2.5, apply_to_model=True)
    f_hi = _measure_model_rate(model)
    assert f_hi <= 0.5 + 1e-6


def test_slider_scales_solver_duration_horizon_and_tau_plan():
    """H1: NadiHierarchicalSolver scales _empirical_mean_duration, expected_dur, and tau_plan with slider r."""
    import gymnasium as gym
    import numpy as np
    from planning_eval import _restore_eval_taus

    torch.manual_seed(101)
    cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    cfg.nadijepa.router_type = "momentum_surprise"
    cfg.nadijepa.min_chunk_dt = 2
    cfg.level2.dc.target_ratio = 3.0
    cfg.level2.dc.min_chunk_dt = 2
    model, _ = create_world_model(cfg)
    model.train()
    # Populate L2 latent_action & duration queues with mean_dur = 3.0
    model.get_level(2)._update_latent_action_queue(
        torch.randn(16, 1, 4), durations=torch.full((16, 1), 3.0)
    )
    model.eval()

    ds = _SyntheticClipDataset(n_clips=16, T=16, img_size=32, seed=19)
    val_batches = list(torch.utils.data.DataLoader(ds, batch_size=8, shuffle=False))
    calibrate_router_thresholds(model, val_batches, num_clips=16, clamp_range=(0.01, 0.90))

    def _make_solver(mult: float) -> NadiHierarchicalSolver:
        solvers = {
            lvl: GradientSolver(
                model=NadiLevelCostModel(hjepa=model, level=lvl),
                n_steps=2,
                min_its=1,
                batch_size=1,
                num_samples=4,
                device="cpu",
            )
            for lvl in (1, 2)
        }
        ns = NadiHierarchicalSolver(
            hjepa=model,
            level_solvers=solvers,
            h_cap=12,
            min_sched_steps=2,
            threshold_multiplier=mult,
        )
        ns.configure(
            action_space=gym.spaces.Box(-1.0, 1.0, shape=(1, 2), dtype=np.float32),
            n_envs=1,
            config=HierarchicalPlanConfig(
                receding_horizon=1,
                levels=(
                    PlanConfig(horizon=4, receding_horizon=1, action_block=5, cost_last_n=1),
                    PlanConfig(horizon=12, receding_horizon=1, action_block=1, action_dim=4, cost_last_n=1),
                ),
            ),
        )
        return ns

    pix0 = torch.randn(1, 1, 1, 3, 32, 32)
    goal0 = torch.randn(1, 1, 1, 3, 32, 32)

    # 1. Baseline r=1.0
    calibrate_eval_thresholds(model, None, multiplier=1.0, apply_to_model=True)
    assert model.get_dc_stage(2).router.eval_duration_scale is None
    s1 = _make_solver(1.0)
    dur_1 = s1._empirical_mean_duration(2)
    assert dur_1 == pytest.approx(3.0, abs=1e-5)
    s1.solve(info_dict={"pixels": pix0, "goal": goal0}, steps_taken=0, eval_budget=210)
    exp_1 = s1.caches[2].expected_dur

    # 2. Coarser slider r=0.75 -> eval_duration_scale > 1.0 -> higher bar_real & scaled expected_dur
    calibrate_eval_thresholds(model, val_batches, multiplier=0.75, apply_to_model=True)
    scale_075 = model.get_dc_stage(2).router.eval_duration_scale
    assert scale_075 is not None and scale_075 > 1.0
    s075 = _make_solver(0.75)
    dur_075 = s075._empirical_mean_duration(2)
    assert dur_075 == pytest.approx(max(2.0, 3.0 * scale_075), abs=1e-5)
    assert dur_075 > dur_1
    s075.solve(info_dict={"pixels": pix0, "goal": goal0}, steps_taken=0, eval_budget=210)
    with torch.no_grad():
        y0_2 = model.encode_pointwise_all_levels(pix0[:, 0, 0])
        raw_dur_075 = float(
            model.get_dc_stage(2).duration_head(y0_2[2], s075.caches[2].target_macro_action).mean().item()
        )
    assert s075.caches[2].expected_dur == pytest.approx(max(2.0, raw_dur_075 * scale_075), abs=1e-5)
    assert s075.caches[2].expected_dur > exp_1

    # 3. Restore clears eval_tau and eval_duration_scale
    _restore_eval_taus(model, {2: (None, None)})
    assert model.get_dc_stage(2).router.eval_tau is None
    assert model.get_dc_stage(2).router.eval_duration_scale is None

    # 4. Finer fallback when no router scale is set (direct threshold_multiplier=1.20)
    s120 = _make_solver(1.20)
    assert s120._empirical_mean_duration(2) == pytest.approx(3.0 / 1.20, abs=1e-5)


def test_arm4b_fixed_tau_and_empty_queue_runtime_error():
    """H2: Arm 4b (calibrate_thresholds=False) freezes angular tau=0.20, supports fixed_tau, and guards empty queue."""
    torch.manual_seed(404)
    cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    cfg.nadijepa.router_type = "momentum_surprise"
    cfg.nadijepa.calibrate_thresholds = False
    cfg.nadijepa.use_split_temp_sigmoid = True
    cfg.nadijepa.min_chunk_dt = 2

    model, losses = create_world_model(cfg)
    assert float(model.get_dc_stage(2).router.tau.item()) == pytest.approx(0.20)
    model.train()
    module = _DummyTrainerModule(model, losses)

    ds = _SyntheticClipDataset(n_clips=4, T=16, img_size=32, seed=7)
    batch = {
        "pixels_level1": torch.stack([ds[i]["pixels_level1"] for i in range(4)], dim=0),
        "action_level1": torch.stack([ds[i]["action_level1"] for i in range(4)], dim=0),
        "valid_mask_level1": torch.stack([ds[i]["valid_mask_level1"] for i in range(4)], dim=0),
    }

    # Explicit empty upper queue must raise RuntimeError (not bare AssertionError)
    import gymnasium as gym
    import numpy as np

    gd_empty = GradientSolver(
        model=NadiLevelCostModel(hjepa=model, level=2),
        n_steps=1,
        batch_size=1,
        num_samples=2,
        device="cpu",
    )
    gd_empty.configure(
        action_space=gym.spaces.Box(-1.0, 1.0, shape=(1, 2), dtype=np.float32),
        n_envs=1,
        config=PlanConfig(horizon=2, receding_horizon=1, action_block=1, action_dim=4),
        level=2,
    )
    with pytest.raises(RuntimeError, match="latent_action_queue priors"):
        gd_empty.init_action(planning_horizon=2)

    out = hjepa_forward(module, batch, "fit", cfg, normalize_batch=lambda b: None)
    assert float(model.get_dc_stage(2).router.tau.item()) == pytest.approx(0.20)
    assert out["embed_2"].size(1) >= 2
    assert model.get_level(2).get_latent_action_queue() is not None

    # Optional explicit fixed_tau overrides default tau even if split_temp=False
    cfg_ft = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    cfg_ft.nadijepa.router_type = "momentum_surprise"
    cfg_ft.nadijepa.calibrate_thresholds = False
    cfg_ft.nadijepa.use_split_temp_sigmoid = False
    cfg_ft.nadijepa.fixed_tau = 0.18
    m_ft, _ = create_world_model(cfg_ft)
    r_ft = m_ft.get_dc_stage(2).router
    assert float(r_ft.tau.item()) == pytest.approx(0.18)
    assert float(r_ft.active_tau.item()) == pytest.approx(0.18)


def test_eval_slider_calibration_with_keys_to_merge_antmaze(tmp_path: Path):
    """H3: _configure_eval_threshold_slider handles AntMaze keys_to_merge without crashing on missing raw proprio."""
    import h5py
    import numpy as np
    from data import build_normalizer_artifact
    from stable_worldmodel.data.dataset import HDF5Dataset

    torch.manual_seed(55)
    h5_dir = tmp_path / "h5"
    h5_dir.mkdir(parents=True, exist_ok=True)
    ds_name = "ant_synth_val"
    ep_lengths = [20, 20, 20, 20]
    total = sum(ep_lengths)
    offsets = np.cumsum([0] + ep_lengths[:-1]).astype(np.int64)
    rng = np.random.default_rng(12)
    with h5py.File(h5_dir / f"{ds_name}.h5", "w") as f:
        f.create_dataset("ep_len", data=np.asarray(ep_lengths, dtype=np.int64))
        f.create_dataset("ep_offset", data=offsets)
        f.create_dataset("pixels", data=rng.integers(0, 255, size=(total, 32, 32, 3), dtype=np.uint8))
        f.create_dataset("action", data=rng.normal(size=(total, 2)).astype(np.float32))
        f.create_dataset("qpos", data=rng.normal(size=(total, 6)).astype(np.float32))
        f.create_dataset("qvel", data=rng.normal(size=(total, 2)).astype(np.float32))

    # Build L=2 FusionEncoder NadiJEPA model (proprio = qpos[2:] (4) + qvel (2) = 6)
    cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    cfg.level1.wm.use_proprio = True
    cfg.level1.wm.proprio_dim = 6
    cfg.level1.wm.proprio_emb_dim = 16
    cfg.level1.encoder = OmegaConf.create(
        {
            "projector": {"type": "identity"},
            "pixel_encoder": {
                "encoder": {
                    "type": "vit",
                    "scale": "tiny",
                    "use_mask_token": False,
                    "grad_checkpointing": False,
                },
                "projector": {"type": "mlp", "output_dim": 48},
            },
            "proprio_encoder": {
                "encoder": {"type": "mlp", "hidden_dim": 32, "output_dim": 16},
                "projector": {"type": "identity"},
            },
        }
    )
    cfg.data = OmegaConf.create(
        {
            "dataset": {
                "name": ds_name,
                "keys_to_load": ["pixels", "action", "qpos", "qvel", "proprio"],
                "keys_to_cache": ["action", "qpos", "qvel"],
                "keys_to_merge": {"proprio": [{"key": "qpos", "start": 2}, "qvel"]},
                "level1": {"frameskip": 1, "num_steps": 4},
                "variable_length": True,
                "max_level1_frames": 16,
                "min_level1_frames": 4,
            }
        }
    )
    train_ds = HDF5Dataset(
        name=ds_name,
        keys_to_load=["pixels", "action", "qpos", "qvel"],
        keys_to_cache=["action", "qpos", "qvel"],
        keys_to_merge={"proprio": [{"key": "qpos", "start": 2}, "qvel"]},
        cache_dir=h5_dir,
        level1={"frameskip": 1, "num_steps": 4},
        variable_length=True,
        max_level1_frames=16,
        min_level1_frames=4,
    )
    model, _ = create_world_model(cfg)
    model.normalizer_artifact = build_normalizer_artifact(cfg, train_ds)
    assert "keys_to_merge" in model.normalizer_artifact["metadata"]

    eval_cfg = OmegaConf.create(
        {
            "cache_dir": str(h5_dir),
            "seed": 42,
            "policy": "random",
            "dataset": {
                "keys_to_merge": {"proprio": [{"key": "qpos", "start": 2}, "qvel"]},
            },
            "hierarchical_plan_config": {"level1": {"action_block": 1}},
            "nadi_plan": {
                "threshold_multiplier": 0.75,
                "eval_calibration_dataset": str(h5_dir / f"{ds_name}.h5"),
                "eval_calibration_clips": 4,
                "eval_calibration_max_frames": 16,
            },
        }
    )
    mult, eval_taus, prev_state = _configure_eval_threshold_slider(eval_cfg, model)
    assert mult == pytest.approx(0.75)
    assert 2 in eval_taus
    assert model.get_dc_stage(2).router.eval_tau is not None
    assert model.get_dc_stage(2).router.eval_duration_scale is not None
    assert 2 in prev_state


def test_boundary_rate_logged_window_matches_post_debounce_rate():
    """L1a: Logged boundary_rate_level2 matches measure_post_debounce_rate over t >= min_chunk_dt."""
    torch.manual_seed(91)
    cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    cfg.nadijepa.router_type = "momentum_surprise"
    cfg.nadijepa.min_chunk_dt = 2
    cfg.level2.dc.min_chunk_dt = 2
    model, _ = create_world_model(cfg)
    model.eval()

    ds = _SyntheticClipDataset(n_clips=6, T=16, img_size=32, seed=5)
    batch = {
        "pixels_level1": torch.stack([ds[i]["pixels_level1"] for i in range(6)], dim=0),
        "action_level1": torch.stack([ds[i]["action_level1"] for i in range(6)], dim=0),
        "valid_mask_level1": torch.stack([ds[i]["valid_mask_level1"] for i in range(6)], dim=0),
    }
    with torch.no_grad():
        out = model.forward_dynamic_chunking(batch)
    logged = float(out["boundary_rate_level2"].item())
    ref = measure_post_debounce_rate(
        out["router_s_cos_2"],
        out["valid_mask_1"],
        model.get_dc_stage(2).router.active_tau,
        min_chunk_dt=2,
    )
    assert logged == pytest.approx(ref, abs=1e-6)


def test_solve_post_debounce_tau_on_device_exact_parity():
    """L1b: Vectorized on-device solve_post_debounce_tau matches scalar measure_post_debounce_rate bisection."""
    torch.manual_seed(77)
    for min_dt in (1, 2, 3):
        s = torch.rand(12, 18) * 0.5
        s[:, 0] = 1.0
        vm = torch.ones(12, 18, dtype=torch.bool)
        vm[:3, 7:] = False  # variable-length tail padding
        lo, hi = 0.01, 0.90
        target_rate = 1.0 / 3.0

        tau_fast = solve_post_debounce_tau(
            s, vm, target_rate=target_rate, min_chunk_dt=min_dt, clamp_range=(lo, hi), num_iters=16
        )

        if min_dt <= 1:
            valid_s = s[:, 1:][vm[:, 1:]]
            tau_ref = float(min(hi, max(lo, float(torch.quantile(valid_s, 1.0 - target_rate).item()))))
        else:
            lo_b, hi_b = lo, hi
            max_rate = max(1e-4, (1.0 / float(min_dt)) - 1e-3)
            target_f = min(max_rate, max(1e-4, target_rate))
            for _ in range(16):
                mid = 0.5 * (lo_b + hi_b)
                r = measure_post_debounce_rate(s, vm, mid, min_chunk_dt=min_dt)
                if r > target_f:
                    lo_b = mid
                else:
                    hi_b = mid
            tau_ref = float(min(hi, max(lo, 0.5 * (lo_b + hi_b))))

        assert tau_fast == pytest.approx(tau_ref, abs=1e-6)
