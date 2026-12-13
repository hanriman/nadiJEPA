"""NadiJEPA Event-Space Hierarchical Planner with Persistent Mamba-2 Caches & Cascading Wakeup.

Implements Section 5 of docs/nadiJEPA.md:
- Persistent multi-level Mamba-2 inference caches (outer encoder & residual dechunker) with
  lossless SSM state cloning for parallel candidate rollouts.
- Dynamic top-level horizon decay using empirical duration ring buffers.
- Single-pass CausalSegmentActionPooler prefix macro-actions over [sg[a_exec], a_cand].
- Smooth Gaussian-prior Soft-Arrival Cost (no argmax discontinuity).
- Recursive cascading asynchronous wakeup (levels > l stay asleep when level l does not pulse),
  plus an `every_step_replan` toggle for Ablation Arm 5 and per-solve compute instrumentation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import time
from typing import Any

import gymnasium as gym
import hydra
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from models.mamba2_wrapper import Mamba2Cache


def _encode_upper_state(
    hjepa: nn.Module,
    target_level: int,
    z_lower: torch.Tensor,
) -> torch.Tensor:
    """Encode states from level (target_level - 1) to target_level for both ProjectedEncoder & FusionEncoder.

    Args:
        z_lower: (..., d_{target_level - 1})
    Returns:
        y_upper: (..., d_{target_level})
    """
    jepa_l = hjepa.get_level(target_level)
    enc = jepa_l.encoder
    lead_shape = z_lower.shape[:-1]
    flat = z_lower.reshape(-1, z_lower.size(-1))
    if hasattr(enc, "pixel_encoder") and hasattr(enc, "proprio_encoder"):
        prev_enc = hjepa.get_level(target_level - 1).encoder
        prev_proj = getattr(prev_enc, "projector", None)
        if prev_proj is not None and not isinstance(prev_proj, nn.Identity):
            raise ValueError(
                f"Upper-level FusionEncoder at level {target_level} requires level "
                f"{target_level - 1}'s FusionEncoder projector to be nn.Identity so "
                "predicted embeddings retain separable [pixel | proprio] streams; "
                f"got {type(prev_proj).__name__}."
            )
        pixel_dims = getattr(hjepa, "pixel_embed_dims", None) or {}
        proprio_dims = getattr(hjepa, "proprio_embed_dims", None) or {}
        if (target_level - 1) in pixel_dims:
            pixel_dim = int(pixel_dims[target_level - 1])
        else:
            # Fallback: infer from pixel_encoder's base encoder input_dim
            pixel_dim = int(getattr(enc.pixel_encoder.encoder, "input_dim", flat.size(-1) // 2))
        proprio_dim = (
            int(proprio_dims[target_level - 1])
            if (target_level - 1) in proprio_dims
            else int(getattr(enc.proprio_encoder.encoder, "input_dim", flat.size(-1) - pixel_dim))
        )
        if flat.size(-1) != pixel_dim + proprio_dim:
            raise ValueError(
                f"Upper-level FusionEncoder at level {target_level} expects concatenated "
                f"[pixel ({pixel_dim}) | proprio ({proprio_dim})] dim={pixel_dim + proprio_dim}, "
                f"but got z_lower dim={flat.size(-1)}."
            )
        pix_in = flat[:, :pixel_dim].unsqueeze(1)
        pro_in = flat[:, pixel_dim:].unsqueeze(1)
        out = enc.encode_info(
            {"state_in": pix_in, enc.proprio_key: pro_in},
            key="state_in",
            allow_cls_token=True,
        )["embed"]
    else:
        out = enc(flat, allow_cls_token=True)
    return out.reshape(*lead_shape, -1)


def compute_soft_arrival_cost(
    z_lifted: torch.Tensor,
    subgoal: torch.Tensor,
    *,
    expected_dur: float,
    elapsed: int = 0,
    sigma_dur: float = 1.5,
    tau_temp: float = 0.25,
    beta: float = 0.0,
    pred_macro_actions: torch.Tensor | None = None,
    target_macro_action: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Smooth Gaussian-prior Soft-Arrival Cost C^(l-1)(a_{0:H-1}).

    Args:
        z_lifted: (B, S, H, d_upper) predicted lower states lifted pointwise via E^(l).
        subgoal: (B, 1, 1, d_upper) or (B, d_upper) target event subgoal z_hat_1^(l),*.
        expected_dur: Scalar expected chunk duration Delta_hat_0^(l) in level-(l-1) steps.
        elapsed: Already-executed steps e^(l) inside the current active chunk.
        sigma_dur: Gaussian arrival prior width (default 1.5).
        tau_temp: Soft-arrival temperature (default 0.25).
        beta: Action-consistency weight (0.2 on Push-T/Cube; 0.0 on FourRoom/AntMaze).
        pred_macro_actions: Optional (B, S, H, d_act) single-pass prefix macro-actions.
        target_macro_action: Optional (B, 1, 1, d_act) or (B, d_act) target macro-action.

    Returns:
        cost: (B, S) differentiable scalar cost per candidate sample.
        weights: (B, S, H) normalized arrival probabilities w_tau.
    """
    B, S, H, D = z_lifted.shape
    sg = subgoal.detach()
    if sg.ndim == 2:
        sg = sg.view(B, 1, 1, -1)
    elif sg.ndim == 3:
        # Either (B, S, D) from GradientSolver._expand_info_dict_for_samples or (B, 1, D)
        sg = sg.unsqueeze(2)

    d_tau = (z_lifted - sg).square().sum(dim=-1)  # (B, S, H)
    term = d_tau
    if float(beta) > 0.0 and pred_macro_actions is not None and target_macro_action is not None:
        ta = target_macro_action.detach()
        if ta.ndim == 2:
            ta = ta.view(B, 1, 1, -1)
        elif ta.ndim == 3:
            ta = ta.unsqueeze(2)
        act_dist = (pred_macro_actions - ta).square().sum(dim=-1)
        term = term + float(beta) * act_dist

    # Exact smooth soft-min (LogSumExp) over term_tau:
    # dC / d(term_k) = weights_k > 0 strictly everywhere (zero gradient sign inversion at large D).
    gamma = float(max(1, D)) * max(1e-6, float(tau_temp))
    taus = torch.arange(1, H + 1, device=z_lifted.device, dtype=z_lifted.dtype)
    log_pi_raw = -((taus + float(elapsed) - float(expected_dur)) ** 2) / (2.0 * float(sigma_dur) ** 2)
    log_pi = F.log_softmax(log_pi_raw, dim=-1)
    logits = log_pi.view(1, 1, H) - term / gamma
    weights = F.softmax(logits, dim=-1)  # (B, S, H)
    cost = -gamma * torch.logsumexp(logits, dim=-1)  # (B, S)
    return cost, weights


@dataclass
class LevelInferenceCache:
    """Persistent closed-loop recurrent inference state for an upper level l >= 2."""

    level: int
    enc_cache: Mamba2Cache
    dec_cache: Mamba2Cache
    k_prev: torch.Tensor | None = None
    h_cur: torch.Tensor | None = None
    u_bar_cur: torch.Tensor | None = None
    c_cur: torch.Tensor | None = None
    z_chunk_start: torch.Tensor | None = None
    h_chunk_start: torch.Tensor | None = None
    a_exec_buf: list[torch.Tensor] = field(default_factory=list)
    plan_a_exec_buf: list[torch.Tensor] = field(default_factory=list)
    subgoal: torch.Tensor | None = None
    target_macro_action: torch.Tensor | None = None
    expected_dur: float = 2.0
    tau_plan: int = 2
    elapsed: int = 0
    plan_elapsed: int = 0
    last_pred_z_lower: torch.Tensor | None = None
    surprise_history: list[float] = field(default_factory=list)
    z_chunk_hist: list[torch.Tensor] = field(default_factory=list)
    h_chunk_hist: list[torch.Tensor] = field(default_factory=list)
    cond_chunk_hist: list[torch.Tensor] = field(default_factory=list)


def estimate_module_flops(module: nn.Module, tokens: int, with_grad: bool = True) -> float:
    """Estimate FLOPs for a module call over `tokens` positions (~6x params with grad, ~2x fwd)."""
    n_params = sum(p.numel() for p in module.parameters())
    mult = 6 if with_grad else 2
    return float(mult * n_params * max(1, int(tokens)))


def _estimate_predictor_flops(jepa: nn.Module, batch_samples: int, horizon: int) -> float:
    """Estimate FLOPs (in FLOPs) for one predictor call of length H."""
    return estimate_module_flops(
        jepa.predictor, batch_samples * max(1, horizon), with_grad=torch.is_grad_enabled()
    )


class NadiLevelCostModel(nn.Module):
    """Per-level Costable adapter for NadiJEPA planning with top-down AdaLN & soft-arrival cost."""

    def __init__(
        self,
        hjepa: nn.Module,
        level: int,
        *,
        sigma_dur: float = 1.5,
        tau_temp: float = 0.25,
    ):
        super().__init__()
        self.hjepa = hjepa
        self.level = int(level)
        self.model = hjepa.get_level(self.level)
        self.sigma_dur = float(sigma_dur)
        self.tau_temp = float(tau_temp)
        self.predictor_calls: int = 0
        self.estimated_flops: float = 0.0
        self._last_soft_arrival_weights: torch.Tensor | None = None

    def reset_compute_counters(self) -> None:
        self.predictor_calls = 0
        self.estimated_flops = 0.0
        self._last_soft_arrival_weights = None

    def get_latent_action_queue(self) -> torch.Tensor | None:
        return self.model.get_latent_action_queue()

    def _lift_pointwise_to_level(self, states: torch.Tensor, target_level: int) -> torch.Tensor:
        """Lift states (B, S, H, d) from self.level to target_level pointwise via E^(l)."""
        cur = states
        for lvl in range(self.level + 1, target_level + 1):
            cur = _encode_upper_state(self.hjepa, lvl, cur)
        return cur

    def _extract_upper_dec_context(
        self,
        info_dict: dict,
        B: int,
        S: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, Mamba2Cache] | None:
        """Extract batch-sliced (u_bar, c0, dec_cache) of shape (B*S, ...) for top-down rollout."""
        # Preferred path: tensor keys expanded & sliced automatically by GradientSolver
        if "upper_u_bar" in info_dict and "upper_c_cur" in info_dict:
            u_raw = info_dict["upper_u_bar"].detach().to(device)
            c_raw = info_dict["upper_c_cur"].detach().to(device)
            if u_raw.ndim == 2:
                u_bar = u_raw.repeat_interleave(S, dim=0)
                c0 = c_raw.repeat_interleave(S, dim=0)
            else:
                u_bar = u_raw.reshape(B * S, -1)
                c0 = c_raw.reshape(B * S, -1)
            n_layers = int(info_dict.get("upper_dec_num_layers", 0))
            conv_states, ssm_states = [], []
            for i in range(n_layers):
                cs = info_dict[f"upper_dec_conv_{i}"].detach().to(device)
                ss = info_dict[f"upper_dec_ssm_{i}"].detach().to(device)
                if cs.ndim == 3:
                    cs = cs.repeat_interleave(S, dim=0)
                    ss = ss.repeat_interleave(S, dim=0)
                else:
                    cs = cs.reshape(B * S, *cs.shape[2:])
                    ss = ss.reshape(B * S, *ss.shape[2:])
                conv_states.append(cs.clone())
                ssm_states.append(ss.clone())
            return u_bar, c0, Mamba2Cache(conv_states=conv_states, ssm_states=ssm_states)

        # Fallback path: direct LevelInferenceCache (used by standalone callers/unit tests)
        upper_cache: LevelInferenceCache | None = info_dict.get("upper_cache", None)
        if (
            upper_cache is None
            or upper_cache.u_bar_cur is None
            or upper_cache.c_cur is None
        ):
            return None
        dec_cache = upper_cache.dec_cache.detach_clone().expand_batch(S)
        u_bar = upper_cache.u_bar_cur.detach().to(device).repeat_interleave(S, dim=0)
        c0 = upper_cache.c_cur.detach().to(device).repeat_interleave(S, dim=0)
        return u_bar, c0, dec_cache

    def rollout(self, info_dict: dict, action_candidates: torch.Tensor) -> dict:
        """Roll out F^(l) over H steps with live h_0 residual (l>=2) and top-down AdaLN context."""
        B, S, H, _ = action_candidates.shape
        device = action_candidates.device
        jepa = self.model

        # embed_0 has shape (B, S, 1, d) from GradientSolver._expand_info_dict_for_samples
        z0 = info_dict["embed_0"].to(device)
        if z0.ndim == 3:
            z0 = z0.unsqueeze(2)
        z_seq = z0.reshape(B * S, 1, -1)  # (BS, 1, d)

        act_flat = action_candidates.reshape(B * S, H, -1)
        act_emb = jepa.action_embed(act_flat)  # (BS, H, d)
        with_grad = torch.is_grad_enabled()
        self.estimated_flops += estimate_module_flops(jepa.action_embed, B * S * H, with_grad=with_grad)

        # Optional dual-stream live h_0 residual on step k=0 ONLY (m_drop_0=1, m_drop_{k>=1}=0)
        h0_live = info_dict.get("h0_live", None)
        use_h0 = (
            self.level >= 2
            and bool(getattr(self.hjepa, "use_chunk_context_residual", False))
            and h0_live is not None
        )
        if use_h0:
            stage = self.hjepa.get_dc_stage(self.level)
            h0 = h0_live.to(device)
            if h0.ndim == 2:
                h0 = h0.unsqueeze(1).expand(B, S, -1)
            elif h0.ndim == 3 and h0.size(1) == 1:
                h0 = h0.expand(B, S, -1)
            h0_res = stage.zero_proj_in(h0.reshape(B * S, 1, -1))
        else:
            h0_res = None

        # Top-down causal context rollout via cloned residual Mamba-2 dechunker (exact train-test parity)
        c_topdown_seq = None
        if self.level < self.hjepa.num_levels and bool(
            getattr(self.hjepa, "use_topdown_adaln", False)
        ):
            upper_ctx = self._extract_upper_dec_context(info_dict, B, S, device)
            if upper_ctx is not None:
                u_bar, c0, dec_cache = upper_ctx
                upper_stage = self.hjepa.get_dc_stage(self.level + 1)
                c_list = [c0]
                for tau in range(1, H):
                    c_tau, dec_cache = upper_stage.dechunker.step_dechunk(
                        u_bar, act_emb[:, tau - 1], dec_cache
                    )
                    c_list.append(c_tau)
                c_topdown_seq = upper_stage.zero_proj_adaln(torch.stack(c_list, dim=1))  # (BS, H, d)
                if H > 1:
                    self.estimated_flops += estimate_module_flops(
                        upper_stage.dechunker, B * S * (H - 1), with_grad=with_grad
                    )
                self.estimated_flops += estimate_module_flops(
                    upper_stage.zero_proj_adaln, B * S * H, with_grad=with_grad
                )

        cond_full = act_emb if c_topdown_seq is None else (act_emb + c_topdown_seq)

        # Autoregressive rollout across t = 0 .. H - 1
        max_ctx = getattr(getattr(jepa.predictor, "predictor", jepa.predictor), "max_seq_len", 32)
        for t in range(H):
            ctx_len = min(z_seq.size(1), int(max_ctx))
            x_in = z_seq[:, -ctx_len:]
            c_in = cond_full[:, max(0, t + 1 - ctx_len) : t + 1]
            if h0_res is not None and z_seq.size(1) <= int(max_ctx):
                # Inject live h_0 residual strictly at index 0; future imagined steps use m_drop=0
                x_in = x_in.clone()
                x_in[:, 0:1] = x_in[:, 0:1] + h0_res
            pred_step = jepa.predict(x_in, c_in)[:, -1:]  # (BS, 1, d)
            z_seq = torch.cat([z_seq, pred_step], dim=1)
            self.predictor_calls += 1
            self.estimated_flops += estimate_module_flops(
                jepa.predictor, B * S * ctx_len, with_grad=with_grad
            )

        out = dict(info_dict)
        out["predicted_embed_0"] = z_seq.reshape(B, S, H + 1, -1)
        out["_act_emb_rollout"] = act_emb.reshape(B, S, H, -1)
        return out

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        out = self.rollout(info_dict, action_candidates)
        pred_states = out["predicted_embed_0"][:, :, 1:, :]  # (B, S, H, d)
        B, S, H, _ = pred_states.shape
        with_grad = torch.is_grad_enabled()

        use_soft_arrival = bool(info_dict.get("use_soft_arrival", False))
        if use_soft_arrival:
            upper_level = self.level + 1
            z_lifted = self._lift_pointwise_to_level(pred_states, upper_level)
            for lvl in range(self.level + 1, upper_level + 1):
                self.estimated_flops += estimate_module_flops(
                    self.hjepa.get_level(lvl).encoder, B * S * H, with_grad=with_grad
                )
            subgoal = info_dict["subgoal_state"]  # (B, d_upper)
            expected_dur = float(info_dict.get("expected_dur", 2.0))
            elapsed = int(info_dict.get("elapsed", 0))
            beta = float(info_dict.get("action_cost_weight", 0.0))

            pred_macro = None
            target_macro = info_dict.get("target_macro_action", None)
            if beta > 0.0 and target_macro is not None:
                # Single-pass parallel CausalSegmentActionPooler over [sg[a_exec], a_cand]
                upper_jepa = self.hjepa.get_level(upper_level)
                act_cand_emb = out["_act_emb_rollout"].reshape(B * S, H, -1)
                a_exec_tensor = info_dict.get("a_exec_tensor", None)
                if a_exec_tensor is not None and a_exec_tensor.numel() > 0:
                    if a_exec_tensor.ndim == 4:
                        # Expanded by GradientSolver to (B, S, e, d)
                        e = a_exec_tensor.size(2)
                        a_exec_exp = (
                            a_exec_tensor.detach()
                            .to(act_cand_emb.device, dtype=act_cand_emb.dtype)
                            .reshape(B * S, e, -1)
                        )
                    else:
                        e = a_exec_tensor.size(1)
                        a_exec_exp = (
                            a_exec_tensor.detach()
                            .to(act_cand_emb.device, dtype=act_cand_emb.dtype)
                            .repeat_interleave(S, dim=0)
                        )
                    a_full = torch.cat([a_exec_exp, act_cand_emb], dim=1)  # (BS, e+H, d)
                else:
                    e = 0
                    a_full = act_cand_emb
                a_pref = upper_jepa.action_encoder.forward_prefix(a_full)  # (BS, e+H, d_act)
                self.estimated_flops += estimate_module_flops(
                    upper_jepa.action_encoder, B * S * (e + H), with_grad=with_grad
                )
                pred_macro = a_pref[:, e : e + H, :].reshape(B, S, H, -1)

            cost, weights = compute_soft_arrival_cost(
                z_lifted,
                subgoal,
                expected_dur=expected_dur,
                elapsed=elapsed,
                sigma_dur=self.sigma_dur,
                tau_temp=self.tau_temp,
                beta=beta,
                pred_macro_actions=pred_macro,
                target_macro_action=target_macro,
            )
            self._last_soft_arrival_weights = weights.detach()
            info_dict["_last_soft_arrival_weights"] = weights.detach()
            return cost

        # Top-level (or skipped-level direct goal) terminal / last-N MSE cost
        goal_level = int(info_dict.get("goal_embed_0_level", self.level))
        if goal_level > self.level:
            pred_for_cost = self._lift_pointwise_to_level(pred_states, goal_level)
            for lvl in range(self.level + 1, goal_level + 1):
                self.estimated_flops += estimate_module_flops(
                    self.hjepa.get_level(lvl).encoder, B * S * H, with_grad=with_grad
                )
        else:
            pred_for_cost = pred_states

        cost_last_n = max(1, int(info_dict.get("cost_last_n", 1)))
        cost_window = min(cost_last_n, pred_for_cost.size(2))
        pred_win = pred_for_cost[:, :, -cost_window:, :]
        goal_emb = info_dict["goal_embed_0"].to(pred_win.device)
        if goal_emb.ndim == 2:
            goal_emb = goal_emb.view(B, 1, 1, -1)
        elif goal_emb.ndim == 3:
            goal_emb = goal_emb.unsqueeze(2)
        goal_emb = goal_emb.expand_as(pred_win).detach()
        cost = F.mse_loss(pred_win, goal_emb, reduction="none")
        return cost.sum(dim=tuple(range(2, cost.ndim)))


class NadiHierarchicalSolver:
    """Event-space hierarchical planner with persistent caches & cascading asynchronous wakeup."""

    def __init__(
        self,
        hjepa: nn.Module,
        level_solvers: dict[int, Any],
        *,
        h_cap: int = 12,
        sigma_dur: float = 1.5,
        tau_temp: float = 0.25,
        surprise_kappa: float = 3.0,
        every_step_replan: bool = False,
        threshold_multiplier: float = 1.0,
        min_sched_steps: int = 1,
        sched_slack: int = 0,
    ):
        self.hjepa = hjepa
        self.level_solvers = dict(level_solvers)
        self.level_models = [hjepa.get_level(l) for l in range(1, hjepa.num_levels + 1)]
        self.h_cap = int(h_cap)
        self.sigma_dur = float(sigma_dur)
        self.tau_temp = float(tau_temp)
        self.surprise_kappa = float(surprise_kappa)
        self.every_step_replan = bool(every_step_replan)
        self.threshold_multiplier = float(threshold_multiplier)
        self.min_sched_steps = max(1, int(min_sched_steps))
        self.sched_slack = max(0, int(sched_slack))

        self._n_envs: int | None = None
        self._action_dim: int | None = None
        self._config: Any = None
        self.caches: dict[int, LevelInferenceCache] = {}
        self.last_l1_action_emb: torch.Tensor | None = None
        self.last_l1_pred_next: torch.Tensor | None = None
        self.replan_counts: dict[int, int] = {l: 0 for l in range(1, hjepa.num_levels + 1)}
        self.wake_reason_counts: dict[int, dict[str, int]] = {
            l: {"router": 0, "sched": 0, "surprise": 0}
            for l in range(2, hjepa.num_levels + 1)
        }
        self._last_wake_reasons: dict[int, str] = {}
        self.episode_step_count: int = 0
        self._skipped_goal_level: int | None = None

    def configure(self, *, action_space: gym.Space, n_envs: int, config: Any) -> None:
        if int(n_envs) != 1:
            raise ValueError(
                "NadiHierarchicalSolver requires n_envs=1 (use eval.chunk_size=1) because "
                f"per-episode boundary pulses and chunk horizons are asynchronous; got n_envs={n_envs}."
            )
        if int(getattr(config, "receding_horizon", 1)) != 1:
            raise ValueError(
                "NadiHierarchicalSolver requires receding_horizon=1 so persistent Mamba-2 caches "
                f"advance in lockstep with every executed Level-1 block; got {config.receding_horizon}."
            )
        self._n_envs = int(n_envs)
        self._config = config
        self._action_dim = int(np.prod(action_space.shape[1:]))
        for level in sorted(self.level_solvers):
            self.level_solvers[level].configure(
                action_space=action_space,
                n_envs=n_envs,
                config=self._level_plan_config(level),
                level=level,
            )
        self.reset()

    def get_active_eval_taus(self) -> dict[int, float]:
        """Return active float32 inference thresholds per upper level l >= 2."""
        return {
            lvl: float(self.hjepa.get_dc_stage(lvl).router.active_tau.item())
            for lvl in range(2, self.hjepa.num_levels + 1)
        }

    def reset(self) -> None:
        """Reset all persistent multi-level inference caches for a fresh episode."""
        self.caches = {}
        self.last_l1_action_emb = None
        self.last_l1_pred_next = None
        self.replan_counts = {l: 0 for l in range(1, self.hjepa.num_levels + 1)}
        self.wake_reason_counts = {
            l: {"router": 0, "sched": 0, "surprise": 0}
            for l in range(2, self.hjepa.num_levels + 1)
        }
        self._last_wake_reasons = {}
        self.episode_step_count = 0
        self._skipped_goal_level = None

    def _sched_floor(self, level: int) -> int:
        stage = self.hjepa.get_dc_stage(level)
        router_min_dt = int(getattr(stage.router, "min_chunk_dt", 1))
        return max(1, int(self.min_sched_steps), router_min_dt)

    @property
    def n_envs(self) -> int:
        return self._n_envs

    @property
    def action_dim(self) -> int:
        return self._action_dim * self._level_plan_config(1).action_block

    @property
    def horizon(self) -> int:
        return self._level_plan_config(1).horizon

    def _level_plan_config(self, level: int) -> Any:
        return getattr(self._config, f"level{level}")

    def _duration_scale(self, level: int) -> float:
        stage = self.hjepa.get_dc_stage(level)
        router_scale = getattr(stage.router, "eval_duration_scale", None)
        if router_scale is not None and float(router_scale) > 0.0:
            return float(router_scale)
        if self.threshold_multiplier > 0.0 and self.threshold_multiplier != 1.0:
            return 1.0 / float(self.threshold_multiplier)
        return 1.0

    def _empirical_mean_duration(self, level: int) -> float:
        jepa = self.hjepa.get_level(level)
        stage = self.hjepa.get_dc_stage(level)
        min_dt = float(max(1, int(getattr(stage.router, "min_chunk_dt", 1))))
        dur_q = jepa.get_duration_queue()
        if dur_q is not None and dur_q.numel() > 0:
            base_dur = max(1.0, float(dur_q.float().mean().item()))
        else:
            base_dur = max(1.0, float(stage.target_ratio))
        return max(min_dt, base_dur * self._duration_scale(level))

    def _empirical_real_step_duration(self, level: int) -> float:
        base_block = int(self._level_plan_config(1).action_block)
        prod = float(base_block)
        for j in range(2, level + 1):
            prod *= self._empirical_mean_duration(j)
        return prod

    def _encode_pointwise_obs(self, info_dict: dict, key: str) -> dict[int, torch.Tensor]:
        device = next(self.hjepa.parameters()).device
        pix = info_dict[key]
        if not torch.is_tensor(pix):
            pix = torch.as_tensor(pix)
        pix = pix.to(device)
        if pix.ndim >= 6:
            pix = pix[:, 0]
        if pix.ndim == 5:
            pix = pix[:, -1]

        proprio_key = "goal_proprio" if key == "goal" else "proprio"
        proprio = info_dict.get(proprio_key, None)
        if proprio is not None:
            if not torch.is_tensor(proprio):
                proprio = torch.as_tensor(proprio)
            proprio = proprio.to(device)
            if proprio.ndim >= 4:
                proprio = proprio[:, 0]
            if proprio.ndim == 3:
                proprio = proprio[:, -1]

        with torch.no_grad():
            embeds = self.hjepa.encode_pointwise_all_levels(pix, proprio=proprio)
        return {lvl: z.detach() for lvl, z in embeds.items()}

    def _init_episode_caches(self, obs_embeds: dict[int, torch.Tensor]) -> None:
        """Initialize persistent caches at t = 0 across all upper levels l = 2..L."""
        B = obs_embeds[1].size(0)
        device = obs_embeds[1].device
        dtype = obs_embeds[1].dtype
        self.caches = {}
        for level in range(2, self.hjepa.num_levels + 1):
            stage = self.hjepa.get_dc_stage(level)
            y0 = obs_embeds[level]
            a_zero = torch.zeros(B, stage.outer_encoder.action_dim_prev, device=device, dtype=dtype)
            enc_cache = stage.outer_encoder.allocate_inference_cache(B, dtype=dtype)
            dec_cache = stage.dechunker.allocate_inference_cache(B, dtype=dtype)

            with torch.no_grad():
                from models.dynamic_chunking import router_step

                h0, enc_cache = stage.outer_encoder.step(y0, a_zero, enc_cache)
                p0, _, k0 = router_step(stage.router, h0, None, y_t=y0)
                u_bar0 = stage.dechunker.step_ema_anchor(None, y0, y0, p0)
                c0, dec_cache = stage.dechunker.step_dechunk(u_bar0, a_zero, dec_cache)

            self.caches[level] = LevelInferenceCache(
                level=level,
                enc_cache=enc_cache,
                dec_cache=dec_cache,
                k_prev=k0,
                h_cur=h0,
                u_bar_cur=u_bar0,
                c_cur=c0,
                z_chunk_start=y0.detach(),
                h_chunk_start=h0.detach(),
                a_exec_buf=[],
                plan_a_exec_buf=[],
                elapsed=0,
                plan_elapsed=0,
                z_chunk_hist=[y0.detach()],
                h_chunk_hist=[h0.detach()],
                cond_chunk_hist=[],
            )

    def step_online_cascade(
        self,
        z_new_l1: torch.Tensor,
        a_exec_l1_emb: torch.Tensor,
        *,
        forced_router_pulse: dict[int, bool] | None = None,
    ) -> int:
        """Execute Section 5.4 bottom-up asynchronous wakeup cascade.

        Note: `every_step_replan` is intentionally NOT OR'd into boundary detection here so
        Ablation Arm 5 preserves exact router chunk boundaries, EMA anchors, and Level-3
        Mamba-2 timescale while forcing full top-down replanning in `solve()`.

        Returns:
            cascade_level in {1, ..., L}
        """
        cascade_level = 1
        z_lower = z_new_l1
        a_exec_lower = a_exec_l1_emb

        with torch.no_grad():
            from models.dynamic_chunking import router_step

            self._last_wake_reasons = {}
            for level in range(2, self.hjepa.num_levels + 1):
                jepa_l = self.hjepa.get_level(level)
                stage = self.hjepa.get_dc_stage(level)
                cache = self.caches[level]

                y_l = _encode_upper_state(self.hjepa, level, z_lower)
                h_t, cache.enc_cache = stage.outer_encoder.step(y_l, a_exec_lower, cache.enc_cache)
                p_t, b_router, cache.k_prev = router_step(
                    stage.router, h_t, cache.k_prev, y_t=y_l
                )
                cache.h_cur = h_t

                cache.a_exec_buf.append(a_exec_lower.detach())
                cache.plan_a_exec_buf.append(a_exec_lower.detach())
                cache.elapsed += 1
                cache.plan_elapsed += 1

                if forced_router_pulse is not None and level in forced_router_pulse:
                    router_fired = bool(forced_router_pulse[level])
                else:
                    router_fired = bool(b_router.any().item())

                sched_threshold = max(
                    self._sched_floor(level), int(cache.tau_plan) + int(self.sched_slack)
                )
                sched_fired = cache.elapsed >= sched_threshold

                surprise_fired = False
                if (
                    math.isfinite(self.surprise_kappa)
                    and cache.last_pred_z_lower is not None
                ):
                    y_pred = _encode_upper_state(self.hjepa, level, cache.last_pred_z_lower)
                    err = float((y_l - y_pred).norm(p=2, dim=-1).mean().item())
                    if len(cache.surprise_history) >= 3:
                        mu = float(np.mean(cache.surprise_history))
                        sigma = float(np.std(cache.surprise_history))
                        if err > mu + self.surprise_kappa * max(sigma, 1e-6):
                            surprise_fired = True
                    cache.surprise_history.append(err)

                boundary_triggered = router_fired or sched_fired or surprise_fired
                if not boundary_triggered:
                    # Stay inside active chunk: step dechunker cache & stop cascading upward!
                    cache.c_cur, cache.dec_cache = stage.dechunker.step_dechunk(
                        cache.u_bar_cur, a_exec_lower, cache.dec_cache
                    )
                    break

                reasons = []
                if router_fired:
                    self.wake_reason_counts[level]["router"] += 1
                    reasons.append("router")
                if sched_fired:
                    self.wake_reason_counts[level]["sched"] += 1
                    reasons.append("sched")
                if surprise_fired:
                    self.wake_reason_counts[level]["surprise"] += 1
                    reasons.append("surprise")
                self._last_wake_reasons[level] = "+".join(reasons) if reasons else "none"

                # Boundary pulse triggered at level l -> wake level l and continue upward
                cascade_level = max(cascade_level, level)
                a_exec_seq = torch.stack(cache.a_exec_buf, dim=1)  # (B, e, d_{l-1})
                a_done_raw = jepa_l.action_encoder.forward_prefix(a_exec_seq)[:, -1]  # (B, d_act)
                a_done_emb = jepa_l.action_embed(a_done_raw)  # (B, d_l)

                # Compute z_hat from the ACTUAL executed macro-action a_done_emb over full chunk history (exact train parity)
                if cache.z_chunk_hist or cache.z_chunk_start is not None:
                    cond_actual = a_done_emb
                    if (
                        level < self.hjepa.num_levels
                        and bool(getattr(self.hjepa, "use_topdown_adaln", False))
                        and (level + 1) in self.caches
                        and self.caches[level + 1].c_cur is not None
                    ):
                        upper_st = self.hjepa.get_dc_stage(level + 1)
                        cond_actual = cond_actual + upper_st.zero_proj_adaln(
                            self.caches[level + 1].c_cur
                        )
                    cache.cond_chunk_hist.append(cond_actual.detach())
                    max_ctx = int(
                        getattr(getattr(jepa_l.predictor, "predictor", jepa_l.predictor), "max_seq_len", 32)
                    )
                    if cache.z_chunk_hist:
                        x_hist = torch.stack(cache.z_chunk_hist[-max_ctx:], dim=1)
                        cond_hist = torch.stack(cache.cond_chunk_hist[-max_ctx:], dim=1)
                        if (
                            bool(getattr(self.hjepa, "use_chunk_context_residual", False))
                            and len(cache.z_chunk_hist) <= max_ctx
                            and cache.h_chunk_hist
                        ):
                            x_hist = x_hist.clone()
                            x_hist[:, 0:1] = x_hist[:, 0:1] + stage.zero_proj_in(
                                cache.h_chunk_hist[0].unsqueeze(1)
                            )
                    else:
                        x_hist = cache.z_chunk_start.unsqueeze(1)
                        if (
                            bool(getattr(self.hjepa, "use_chunk_context_residual", False))
                            and cache.h_chunk_start is not None
                        ):
                            x_hist = x_hist + stage.zero_proj_in(cache.h_chunk_start.unsqueeze(1))
                        cond_hist = cond_actual.unsqueeze(1)
                    z_hat_actual = jepa_l.predict(x_hist, cond_hist)[:, -1]
                else:
                    z_hat_actual = cache.subgoal

                # If boundary was forced by sched/surprise while router p_t < 0.5, ensure EMA updates
                p_eff = p_t if router_fired else p_t.clamp_min(0.5)
                cache.u_bar_cur = stage.dechunker.step_ema_anchor(
                    cache.u_bar_cur, y_l, z_hat_actual, p_eff
                )
                cache.c_cur, cache.dec_cache = stage.dechunker.step_dechunk(
                    cache.u_bar_cur, a_exec_lower, cache.dec_cache
                )
                cache.z_chunk_start = y_l.detach()
                cache.h_chunk_start = h_t.detach()
                cache.z_chunk_hist.append(y_l.detach())
                cache.h_chunk_hist.append(h_t.detach())
                cache.elapsed = 0
                cache.plan_elapsed = 0
                cache.a_exec_buf = []
                cache.plan_a_exec_buf = []
                if (
                    getattr(stage.router, "router_type", "cosine") == "momentum_surprise"
                    and isinstance(cache.k_prev, tuple)
                    and len(cache.k_prev) == 2
                ):
                    cache.k_prev = (cache.k_prev[0], torch.zeros_like(cache.k_prev[1]))

                z_lower = y_l
                a_exec_lower = a_done_emb

        return cascade_level

    def __call__(self, *args: Any, **kwargs: Any) -> dict:
        return self.solve(*args, **kwargs)

    def solve(
        self,
        info_dict: dict,
        steps_taken: int,
        eval_budget: int,
        *,
        forced_router_pulse: dict[int, bool] | None = None,
    ) -> dict:
        if steps_taken == 0 or not self.caches:
            self.reset()

        obs_embeds = self._encode_pointwise_obs(info_dict, key="pixels")
        goal_embeds = self._encode_pointwise_obs(info_dict, key="goal")

        if self.episode_step_count == 0:
            self._init_episode_caches(obs_embeds)
            highest_replan_level = self.hjepa.num_levels
            chunk_opened_levels = set(range(2, self.hjepa.num_levels + 1))
        else:
            cascade_level = self.step_online_cascade(
                obs_embeds[1],
                self.last_l1_action_emb,
                forced_router_pulse=forced_router_pulse,
            )
            chunk_opened_levels = set(range(2, cascade_level + 1))
            # Arm 5 (every_step_replan=True) forces full top-down replan without altering chunk state
            highest_replan_level = (
                self.hjepa.num_levels if self.every_step_replan else cascade_level
            )

        self.episode_step_count += 1
        t_rem_env = max(1, int(eval_budget) - int(steps_taken))

        # Near episode end, wake any sleeping upper level whose dynamic horizon has shrunk to 1
        # and that still holds a stale active subgoal, so it executes the level-skip rule once
        # without forcing lower levels to replan every tick after the upper level is already skipped.
        for lvl in range(self.hjepa.num_levels, 1, -1):
            lvl_cfg = self._level_plan_config(lvl)
            bar_real = self._empirical_real_step_duration(lvl)
            h_max = max(int(lvl_cfg.horizon), self.h_cap)
            h_dyn = min(h_max, max(1, math.ceil(t_rem_env / bar_real)))
            if h_dyn == 1:
                if lvl in self.caches and self.caches[lvl].subgoal is not None:
                    highest_replan_level = max(highest_replan_level, lvl)
            else:
                break

        skipped_goal_level: int | None = (
            self._skipped_goal_level
            if (self._skipped_goal_level is not None and self._skipped_goal_level > highest_replan_level)
            else None
        )

        # Top-down replanning ONLY from highest_replan_level down to Level 1
        result_l1 = None
        for level in range(highest_replan_level, 0, -1):
            level_cfg = self._level_plan_config(level)
            solver = self.level_solvers[level]
            cost_model: NadiLevelCostModel = solver.model
            cost_model.reset_compute_counters()

            level_info = dict(info_dict)
            level_info["embed_0"] = obs_embeds[level].unsqueeze(1)  # (B, 1, d)
            level_info["action_cost_weight"] = float(level_cfg.action_cost_weight)
            if level >= 2 and level in self.caches:
                level_info["h0_live"] = self.caches[level].h_cur
            if level < self.hjepa.num_levels and (level + 1) in self.caches:
                uc = self.caches[level + 1]
                level_info["upper_cache"] = uc
                # Expose tensor fields so GradientSolver slices & expands cleanly when n_envs > batch_size
                if uc.u_bar_cur is not None and uc.c_cur is not None:
                    level_info["upper_u_bar"] = uc.u_bar_cur
                    level_info["upper_c_cur"] = uc.c_cur
                    level_info["upper_dec_num_layers"] = len(uc.dec_cache.conv_states)
                    for i, (cs, ss) in enumerate(zip(uc.dec_cache.conv_states, uc.dec_cache.ssm_states)):
                        level_info[f"upper_dec_conv_{i}"] = cs
                        level_info[f"upper_dec_ssm_{i}"] = ss

            has_upper_plan = (
                level < self.hjepa.num_levels
                and (level + 1) in self.caches
                and self.caches[level + 1].subgoal is not None
            )

            if level == self.hjepa.num_levels or not has_upper_plan:
                # Top-level (or all levels above skipped) dynamic horizon decay
                if level >= 2:
                    bar_real = self._empirical_real_step_duration(level)
                    h_max = max(int(level_cfg.horizon), self.h_cap)
                    h_dyn = min(h_max, max(1, math.ceil(t_rem_env / bar_real)))
                    if h_dyn == 1:
                        # H-JEPA level-skip rule
                        if level_cfg.horizon_one_goal_cost_space == "upper":
                            skipped_goal_level = skipped_goal_level or level
                            self._skipped_goal_level = skipped_goal_level
                        if level in self.caches:
                            self.caches[level].subgoal = None
                            self.caches[level].target_macro_action = None
                        continue
                    planning_horizon = h_dyn
                else:
                    base_block = int(self._level_plan_config(1).action_block)
                    t_rem_l1 = max(1, math.ceil(t_rem_env / base_block))
                    planning_horizon = min(int(level_cfg.horizon), t_rem_l1)

                goal_lvl = skipped_goal_level or level
                level_info["use_soft_arrival"] = False
                level_info["goal_embed_0"] = goal_embeds[goal_lvl].unsqueeze(1)
                level_info["goal_embed_0_level"] = goal_lvl
            else:
                # Lower-level subgoal tracking with smooth Gaussian-prior Soft-Arrival Cost
                upper_cache = self.caches[level + 1]
                bar_real_here = self._empirical_real_step_duration(level)
                t_rem_here = max(1, math.ceil(t_rem_env / bar_real_here))
                rem_chunk = math.ceil(upper_cache.expected_dur - upper_cache.plan_elapsed) + 2
                min_h = 2 if t_rem_here >= 2 else 1
                planning_horizon = int(
                    np.clip(rem_chunk, min_h, min(self.h_cap, t_rem_here))
                )
                level_info["use_soft_arrival"] = True
                level_info["goal_embed_0"] = upper_cache.subgoal.unsqueeze(1)
                level_info["subgoal_state"] = upper_cache.subgoal
                level_info["target_macro_action"] = upper_cache.target_macro_action
                level_info["expected_dur"] = upper_cache.expected_dur
                level_info["elapsed"] = upper_cache.plan_elapsed
                if upper_cache.plan_a_exec_buf:
                    level_info["a_exec_tensor"] = torch.stack(upper_cache.plan_a_exec_buf, dim=1)
                else:
                    level_info["a_exec_tensor"] = None

            self.replan_counts[level] += 1
            res = solver.solve(
                info_dict=level_info,
                planning_horizon=planning_horizon,
                steps_taken=steps_taken,
                eval_budget=eval_budget,
            )

            # Enrich latest GradientSolver solve_record with NadiJEPA compute & wakeup telemetry
            if solver.solve_records:
                rec = solver.solve_records[-1]
                rec["hit_max_iters"] = [int(it >= solver.n_steps) for it in rec["n_iters"]]
                rec["predictor_calls"] = int(cost_model.predictor_calls)
                rec["estimated_tflops"] = float(cost_model.estimated_flops / 1e12)
                rec["highest_replan_level"] = int(highest_replan_level)
                if level >= 2:
                    if self.episode_step_count == 1:
                        w_reason = "init"
                    elif level in self._last_wake_reasons:
                        w_reason = self._last_wake_reasons[level]
                    elif self.every_step_replan:
                        w_reason = "every_step"
                    else:
                        w_reason = "horizon_decay"
                    rec["wake_reason"] = w_reason

            # Update planned arrival step tau_plan at fresh handoff (plan_elapsed == 0) using
            # the WINNING optimized trajectory (works for all levels < num_levels and any batch_size).
            # In Arm 5 (every_step_replan=True), only update chunk-boundary state (tau_plan and
            # upper surprise trackers) when the boundary actually opened (`chunk_opened_levels`)
            # so sched_fired / surprise_fired never diverge from Arm 6.
            pred_z_here = res["predictions"]["predicted_embed_0"].to(obs_embeds[level].device)
            if (
                level < self.hjepa.num_levels
                and (level + 1) in self.caches
                and level_info.get("use_soft_arrival", False)
            ):
                upper_cache = self.caches[level + 1]
                if pred_z_here.size(1) > 1 and (level == 1 or level in chunk_opened_levels):
                    upper_cache.last_pred_z_lower = pred_z_here[:, 1].detach()
                if (
                    (level + 1) in chunk_opened_levels
                    and upper_cache.plan_elapsed == 0
                    and pred_z_here.size(1) > 1
                ):
                    with torch.no_grad():
                        z_win_lifted = cost_model._lift_pointwise_to_level(
                            pred_z_here[:, 1:].unsqueeze(1), level + 1
                        )  # (B, 1, H, d_upper)
                        beta_win = float(level_info.get("action_cost_weight", 0.0))
                        pred_macro_win = None
                        target_macro_win = upper_cache.target_macro_action
                        if beta_win > 0.0 and target_macro_win is not None:
                            a_win = res["actions"].to(obs_embeds[level].device)
                            a_win_emb = self.hjepa.get_level(level).action_embed(a_win)
                            upper_jepa = self.hjepa.get_level(level + 1)
                            pred_macro_win = upper_jepa.action_encoder.forward_prefix(
                                a_win_emb
                            ).unsqueeze(1)
                        _, win_weights = compute_soft_arrival_cost(
                            z_win_lifted,
                            upper_cache.subgoal,
                            expected_dur=upper_cache.expected_dur,
                            elapsed=0,
                            sigma_dur=self.sigma_dur,
                            tau_temp=self.tau_temp,
                            beta=beta_win,
                            pred_macro_actions=pred_macro_win,
                            target_macro_action=target_macro_win,
                        )
                        best_tau = int(win_weights.mean(dim=(0, 1)).argmax().item()) + 1
                        upper_cache.tau_plan = max(self._sched_floor(level + 1), best_tau)
            elif (
                level < self.hjepa.num_levels
                and (level + 1) in self.caches
                and pred_z_here.size(1) > 1
                and (level == 1 or level in chunk_opened_levels)
            ):
                self.caches[level + 1].last_pred_z_lower = pred_z_here[:, 1].detach()

            # Update upper-level subgoal handoff & predicted lower state
            if level >= 2:
                stage = self.hjepa.get_dc_stage(level)
                cache = self.caches[level]
                a_opt = res["actions"].to(obs_embeds[level].device)
                cache.subgoal = (
                    pred_z_here[:, 1].detach() if pred_z_here.size(1) > 1 else pred_z_here[:, 0].detach()
                )
                cache.target_macro_action = a_opt[:, 0].detach()
                with torch.no_grad():
                    dur_pred = stage.duration_head(obs_embeds[level], cache.target_macro_action)
                    raw_dur = float(dur_pred.mean().item())
                    cache.expected_dur = max(
                        float(self._sched_floor(level)),
                        raw_dur * self._duration_scale(level),
                    )
                if level in chunk_opened_levels:
                    cache.tau_plan = max(self._sched_floor(level), int(round(cache.expected_dur)))
                # Reset planning-relative prefix tracking for the fresh subgoal handoff
                cache.plan_elapsed = 0
                cache.plan_a_exec_buf = []
                skipped_goal_level = None
                if self._skipped_goal_level is not None and level >= self._skipped_goal_level:
                    self._skipped_goal_level = None
            else:
                result_l1 = res
                device = obs_embeds[1].device
                a0_l1 = res["actions"][:, 0:1].to(device)
                with torch.no_grad():
                    self.last_l1_action_emb = (
                        self.hjepa.get_level(1).action_embed(a0_l1)[:, 0].detach()
                    )

        return {
            "actions": result_l1["actions"],
            "highest_replan_level": highest_replan_level,
        }


def _resolve_nadi_plan_cfg(cfg: Any) -> dict:
    merged: dict = {}
    hnet_eval = (cfg.get("hnet_temporal", None) or {}).get("eval", None)
    if hnet_eval is not None:
        for k, v in hnet_eval.items():
            merged[k] = v
    nadi_plan = cfg.get("nadi_plan", None)
    if nadi_plan is not None:
        for k, v in nadi_plan.items():
            merged[k] = v
    return merged


def build_nadi_hierarchical_solver(cfg: Any, model: Any) -> NadiHierarchicalSolver:
    """Instantiate per-level GradientSolvers wrapped in NadiHierarchicalSolver."""
    nadi_plan_cfg = _resolve_nadi_plan_cfg(cfg)
    sigma_dur = float(nadi_plan_cfg.get("sigma_dur", nadi_plan_cfg.get("soft_arrival_sigma_dur", 1.5)))
    tau_temp = float(nadi_plan_cfg.get("tau_temp", nadi_plan_cfg.get("soft_arrival_temp", 0.25)))
    h_cap = int(nadi_plan_cfg.get("h_cap", nadi_plan_cfg.get("horizon_cap", 12)))
    raw_kappa = nadi_plan_cfg.get("surprise_kappa", nadi_plan_cfg.get("surprise_fallback_kappa", 3.0))
    surprise_kappa = float("inf") if raw_kappa is None else float(raw_kappa)
    replan_mode = str(nadi_plan_cfg.get("replan_mode", "cascading_event")).lower()
    every_step_replan = bool(
        nadi_plan_cfg.get("every_step_replan", replan_mode == "every_step")
    )
    threshold_multiplier = float(nadi_plan_cfg.get("threshold_multiplier", 1.0))
    min_sched_steps = int(nadi_plan_cfg.get("min_sched_steps", 2))
    sched_slack = int(nadi_plan_cfg.get("sched_slack", 1))

    level_solvers = {}
    for level in range(1, model.num_levels + 1):
        adapted_model = NadiLevelCostModel(
            hjepa=model,
            level=level,
            sigma_dur=sigma_dur,
            tau_temp=tau_temp,
        )
        level_solvers[level] = hydra.utils.instantiate(
            cfg.solver.solvers[f"level{level}"], model=adapted_model
        )

    return NadiHierarchicalSolver(
        hjepa=model,
        level_solvers=level_solvers,
        h_cap=h_cap,
        sigma_dur=sigma_dur,
        tau_temp=tau_temp,
        surprise_kappa=surprise_kappa,
        every_step_replan=every_step_replan,
        threshold_multiplier=threshold_multiplier,
        min_sched_steps=min_sched_steps,
        sched_slack=sched_slack,
    )
