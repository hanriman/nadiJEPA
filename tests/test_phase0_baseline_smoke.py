"""Phase 0 Exit Criterion: Unmodified H-JEPA L=2 smoke forward/backward with zero unused params."""

from __future__ import annotations

from pathlib import Path
from omegaconf import OmegaConf
import pytest
import torch

from hjepa_utils import create_world_model, hjepa_forward


class _DummyTrainerModule(torch.nn.Module):
    def __init__(self, model, losses):
        super().__init__()
        self.model = model
        for k, v in losses.items():
            setattr(self, k, v)
        self.logged = {}

    def log_dict(self, d, **kwargs):
        self.logged.update(d)


def _make_pusht_l2_smoke_cfg():
    return OmegaConf.create(
        {
            "num_levels": 2,
            "img_size": 32,
            "patch_size": 8,
            "data": {
                "dataset": {
                    "level1": {"frameskip": 5, "num_steps": 4},
                    "level2": {"frameskip": 2, "num_steps": 4, "window_size": 1},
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
                    "projector": {"type": "mlp"},
                },
                "loss": {"embed": {"sigreg": {"enabled": True, "weight": 0.09, "num_proj": 64}}},
            },
            "level2": {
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
                "action_encoder": {
                    "output_dim": 4,
                    "input_dim": 64,
                    "max_chunk": 3,
                    "queue_size": 100,
                },
                "action_embed": {"patch_embed": False, "input_dim": 4},
                "predictor": {
                    "depth": 2,
                    "heads": 4,
                    "mlp_dim": 128,
                    "dim_head": 16,
                    "dropout": 0.0,
                    "emb_dropout": 0.0,
                    "hidden_dim": 64,
                    "projector": {"type": "mlp"},
                },
                "loss": {"embed": {"sigreg": {"enabled": True, "weight": 0.09, "num_proj": 64}}},
            },
        }
    )


def test_unmodified_hjepa_l2_smoke_zero_unused_params():
    torch.manual_seed(42)
    cfg = _make_pusht_l2_smoke_cfg()
    world_model, losses = create_world_model(cfg)
    module = _DummyTrainerModule(world_model, losses)

    # Level-2 needs 7 level-1 frames for num_steps=4, stride=2
    batch = {
        "pixels_level1": torch.randn(4, 7, 3, 32, 32),
        "action_level1": torch.randn(4, 7, 10),
    }

    out = hjepa_forward(module, batch, "fit", cfg, normalize_batch=lambda b: None)
    assert torch.isfinite(out["loss"])
    assert "erank_min" in out and torch.isfinite(out["erank_min"])

    out["loss"].backward()
    unused = [
        name for name, p in world_model.named_parameters() if p.requires_grad and p.grad is None
    ]
    assert unused == [], f"Unused parameters in baseline H-JEPA L=2: {unused}"


def test_grad_clip_module_defers_clipping_until_after_amp_unscale():
    """Under 16-mixed AMP, GradClipModule must NOT clip GradScaler-scaled gradients before unscale_()."""
    from lightning.pytorch.plugins.precision.precision import Precision
    from main_hjepa import GradClipModule

    class _FakeTrainer:
        def __init__(self, with_scaler: bool):
            plugin = Precision()
            plugin.scaler = object() if with_scaler else None
            self.precision_plugin = plugin
            self.gradient_clip_val = 1.0
            self.gradient_clip_algorithm = "norm"

    for per_level in (False, True):
        p1 = torch.nn.Parameter(torch.zeros(4))
        p2 = torch.nn.Parameter(torch.zeros(4))
        mod = GradClipModule(model=torch.nn.Identity(), forward=lambda s, b, st: {})
        mod._train_cfg = {"grad_clip_per_level": per_level}
        mod._trainer = _FakeTrainer(with_scaler=True)

        opt = torch.optim.SGD([{"params": [p1]}, {"params": [p2]}], lr=0.1)
        scale = 65536.0
        # True unscaled norm of each param group is 10.0; scaled norm is 655360.0
        p1.grad = torch.tensor([10.0, 0.0, 0.0, 0.0]) * scale
        p2.grad = torch.tensor([10.0, 0.0, 0.0, 0.0]) * scale

        # 1) spt.Module.training_step calls clip_gradients() BEFORE opt.step() -> MUST defer!
        mod.clip_gradients(opt, gradient_clip_val=1.0, gradient_clip_algorithm="norm")
        assert float(p1.grad.norm().item()) == scale * 10.0
        assert float(p2.grad.norm().item()) == scale * 10.0

        # 2) Simulate Lightning scaler.unscale_(opt), then on_before_optimizer_step(opt)
        p1.grad.div_(scale)
        p2.grad.div_(scale)
        mod.on_before_optimizer_step(opt)

        if per_level:
            assert abs(float(p1.grad.norm().item()) - 1.0) < 1e-5
            assert abs(float(p2.grad.norm().item()) - 1.0) < 1e-5
        else:
            total_norm = float(torch.sqrt(p1.grad.square().sum() + p2.grad.square().sum()).item())
            assert abs(total_norm - 1.0) < 1e-5

        # 3) Without GradScaler (bf16-mixed / 32-true), clip_gradients() clips immediately
        mod._trainer = _FakeTrainer(with_scaler=False)
        p1.grad = torch.tensor([10.0, 0.0, 0.0, 0.0])
        p2.grad = torch.tensor([10.0, 0.0, 0.0, 0.0])
        mod.clip_gradients(opt, gradient_clip_val=1.0, gradient_clip_algorithm="norm")
        if per_level:
            assert abs(float(p1.grad.norm().item()) - 1.0) < 1e-5
            assert abs(float(p2.grad.norm().item()) - 1.0) < 1e-5
        else:
            total_norm = float(torch.sqrt(p1.grad.square().sum() + p2.grad.square().sum()).item())
            assert abs(total_norm - 1.0) < 1e-5


def test_grad_clip_module_real_lightning_mixed_precision_manual_opt(tmp_path: Path):
    """Verify GradClipModule actually clips unscaled gradients inside real spt.Module + MixedPrecision."""
    import lightning as pl
    from lightning.pytorch.plugins.precision import MixedPrecision
    import stable_pretraining as spt
    from main_hjepa import GradClipModule

    spt.set(cache_dir=str(tmp_path / "spt"))
    norms = []

    class _ProbeGradClipModule(GradClipModule):
        def on_before_optimizer_step(self, optimizer):
            norms.append(("before_clip", float(self.model.weight.grad.norm().item())))
            super().on_before_optimizer_step(optimizer)
            norms.append(("after_clip", float(self.model.weight.grad.norm().item())))

    layer = torch.nn.Linear(4, 4, bias=False)

    def fwd(self, batch, stage):
        return {"loss": self.model(batch["x"]).sum()}

    mod = _ProbeGradClipModule(
        model=layer,
        forward=fwd,
        optim={"opt": {"modules": "model", "optimizer": "SGD"}},
    )
    mp = MixedPrecision("16-mixed", "cpu", scaler=torch.amp.GradScaler("cpu", init_scale=1024.0))
    trainer = pl.Trainer(
        default_root_dir=str(tmp_path),
        max_epochs=1,
        accelerator="cpu",
        plugins=[mp],
        gradient_clip_val=1.0,
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
    )
    loader = torch.utils.data.DataLoader([{"x": torch.ones(4)} for _ in range(2)], batch_size=2)
    trainer.fit(mod, loader)
    assert len(norms) == 2
    assert norms[0] == ("before_clip", pytest.approx(8.0, rel=1e-4))
    assert norms[1] == ("after_clip", pytest.approx(1.0, rel=1e-4))


def test_compute_effective_rank_nonfinite_returns_nan_without_crashing():
    from loss import compute_effective_rank

    x_nan = torch.randn(8, 16)
    x_nan[3, 4] = float("nan")
    out_nan = compute_effective_rank(x_nan)
    assert torch.isnan(out_nan)

    x_inf = torch.randn(8, 16)
    x_inf[0, 0] = float("inf")
    out_inf = compute_effective_rank(x_inf)
    assert torch.isnan(out_inf)


def test_check_finite_step_losses_counts_per_step_not_per_level():
    from hjepa_utils import _check_finite_step_losses

    mod = torch.nn.Linear(2, 2)
    cfg = OmegaConf.create({"trainer": {"precision": "16-mixed"}})
    finite = torch.tensor(1.0)
    nan = torch.tensor(float("nan"))

    # Even with multiple non-finite levels on one step, streak increments by 1 per step.
    for expected_streak in range(1, 5):
        assert _check_finite_step_losses(mod, [(1, finite), (2, nan), (3, nan)], "fit", cfg) is False
        assert mod._nonfinite_fit_streak == expected_streak

    # A clean step resets the streak.
    assert _check_finite_step_losses(mod, [(1, finite), (2, finite), (3, finite)], "fit", cfg) is True
    assert mod._nonfinite_fit_streak == 0

    # 5 consecutive non-finite fit steps under 16-mixed must raise ValueError.
    for _ in range(4):
        assert _check_finite_step_losses(mod, [(1, finite), (2, nan)], "fit", cfg) is False
    with pytest.raises(ValueError, match="5 consecutive 16-mixed fit steps"):
        _check_finite_step_losses(mod, [(1, finite), (2, nan)], "fit", cfg)
