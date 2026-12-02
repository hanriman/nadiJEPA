"""Phase 0 Exit Criterion: Unmodified H-JEPA L=2 smoke forward/backward with zero unused params."""

from __future__ import annotations

from omegaconf import OmegaConf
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
