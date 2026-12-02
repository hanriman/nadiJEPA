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
    B, S, H, _ = z_lifted.shape
    sg = subgoal.detach()
    if sg.ndim == 2:
        sg = sg.view(B, 1, 1, -1)
    elif sg.ndim == 3:
        # Either (B, S, D) from GradientSolver._expand_info_dict_for_samples or (B, 1, D)
        sg = sg.unsqueeze(2)

    d_tau = (z_lifted - sg).square().sum(dim=-1)  # (B, S, H)
    taus = torch.arange(1, H + 1, device=z_lifted.device, dtype=z_lifted.dtype)
    log_pi = -((taus + float(elapsed) - float(expected_dur)) ** 2) / (2.0 * float(sigma_dur) ** 2)
    logits = log_pi.view(1, 1, H) - d_tau / max(1e-6, float(tau_temp))
    weights = F.softmax(logits, dim=-1)  # (B, S, H)

    term = d_tau
    if float(beta) > 0.0 and pred_macro_actions is not None and target_macro_action is not None:
        ta = target_macro_action.detach()
        if ta.ndim == 2:
            ta = ta.view(B, 1, 1, -1)
        elif ta.ndim == 3:
            ta = ta.unsqueeze(2)
        act_dist = (pred_macro_actions - ta).square().sum(dim=-1)
        term = term + float(beta) * act_dist

    cost = (weights * term).sum(dim=-1)  # (B, S)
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
    a_exec_buf: list[torch.Tensor] = field(default_factory=list)
    subgoal: torch.Tensor | None = None
    target_macro_action: torch.Tensor | None = None
    expected_dur: float = 2.0
    tau_plan: int = 2
    elapsed: int = 0
    last_pred_z_lower: torch.Tensor | None = None
    surprise_history: list[float] = field(default_factory=list)


def _estimate_predictor_flops(jepa: nn.Module, batch_samples: int, horizon: int) -> float:
    """Rough FLOP estimate (in FLOPs) for one predictor rollout call of length H."""
    n_params = sum(p.numel() for p in jepa.predictor.parameters())
    # Forward + backward through autoregressive rollout ~ 6 * params * tokens
    return float(6 * n_params * batch_samples * max(1, horizon))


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

    def reset_compute_counters(self) -> None:
        self.predictor_calls = 0
        self.estimated_flops = 0.0

    def get_latent_action_queue(self) -> torch.Tensor | None:
        return self.model.get_latent_action_queue()

    def _lift_pointwise_to_level(self, states: torch.Tensor, target_level: int) -> torch.Tensor:
        """Lift states (B, S, H, d) from self.level to target_level pointwise via E^(l)."""
        cur = states
        B, S, H, _ = cur.shape
        for lvl in range(self.level + 1, target_level + 1):
            upper_jepa = self.hjepa.get_level(lvl)
            flat = cur.reshape(B * S * H, -1)
            encoded = upper_jepa.encoder(flat, allow_cls_token=True)
            cur = encoded.reshape(B, S, H, -1)
        return cur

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
        if (
            self.level < self.hjepa.num_levels
            and bool(getattr(self.hjepa, "use_topdown_adaln", False))
            and info_dict.get("upper_cache", None) is not None
        ):
            upper_cache: LevelInferenceCache = info_dict["upper_cache"]
            upper_stage = self.hjepa.get_dc_stage(self.level + 1)
            if upper_cache.u_bar_cur is not None and upper_cache.c_cur is not None:
                # Clone persistent SSM cache and expand to parallel candidates (B*S)
                dec_cache = upper_cache.dec_cache.detach_clone().expand_batch(S)
                u_bar = (
                    upper_cache.u_bar_cur.detach()
                    .to(device)
                    .repeat_interleave(S, dim=0)
                )  # (BS, d_upper)
                c0 = upper_cache.c_cur.detach().to(device).repeat_interleave(S, dim=0)
                c_list = [c0]
                for tau in range(1, H):
                    c_tau, dec_cache = upper_stage.dechunker.step_dechunk(
                        u_bar, act_emb[:, tau - 1], dec_cache
                    )
                    c_list.append(c_tau)
                c_topdown_seq = upper_stage.zero_proj_adaln(torch.stack(c_list, dim=1))  # (BS, H, d)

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
            self.estimated_flops += _estimate_predictor_flops(jepa, B * S, ctx_len)

        out = dict(info_dict)
        out["predicted_embed_0"] = z_seq.reshape(B, S, H + 1, -1)
        out["_act_emb_rollout"] = act_emb.reshape(B, S, H, -1)
        return out

    def get_cost(self, info_dict: dict, action_candidates: torch.Tensor) -> torch.Tensor:
        out = self.rollout(info_dict, action_candidates)
        pred_states = out["predicted_embed_0"][:, :, 1:, :]  # (B, S, H, d)
        B, S, H, _ = pred_states.shape

        use_soft_arrival = bool(info_dict.get("use_soft_arrival", False))
        if use_soft_arrival:
            upper_level = self.level + 1
            z_lifted = self._lift_pointwise_to_level(pred_states, upper_level)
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
            info_dict["_last_soft_arrival_weights"] = weights.detach()
            return cost

        # Top-level (or skipped-level direct goal) terminal / last-N MSE cost
        goal_level = int(info_dict.get("goal_embed_0_level", self.level))
        if goal_level > self.level:
            pred_for_cost = self._lift_pointwise_to_level(pred_states, goal_level)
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
    ):
        self.hjepa = hjepa
        self.level_solvers = dict(level_solvers)
        self.level_models = [hjepa.get_level(l) for l in range(1, hjepa.num_levels + 1)]
        self.h_cap = int(h_cap)
        self.sigma_dur = float(sigma_dur)
        self.tau_temp = float(tau_temp)
        self.surprise_kappa = float(surprise_kappa)
        self.every_step_replan = bool(every_step_replan)

        self._n_envs: int | None = None
        self._action_dim: int | None = None
        self._config: Any = None
        self.caches: dict[int, LevelInferenceCache] = {}
        self.last_l1_action_emb: torch.Tensor | None = None
        self.last_l1_pred_next: torch.Tensor | None = None
        self.replan_counts: dict[int, int] = {l: 0 for l in range(1, hjepa.num_levels + 1)}
        self.episode_step_count: int = 0

    def configure(self, *, action_space: gym.Space, n_envs: int, config: Any) -> None:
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

    def reset(self) -> None:
        """Reset all persistent multi-level inference caches for a fresh episode."""
        self.caches = {}
        self.last_l1_action_emb = None
        self.last_l1_pred_next = None
        self.replan_counts = {l: 0 for l in range(1, self.hjepa.num_levels + 1)}
        self.episode_step_count = 0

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

    def _empirical_mean_duration(self, level: int) -> float:
        jepa = self.hjepa.get_level(level)
        dur_q = jepa.get_duration_queue()
        if dur_q is not None and dur_q.numel() > 0:
            return max(1.0, float(dur_q.float().mean().item()))
        return max(1.0, float(self.hjepa.get_dc_stage(level).target_ratio))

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
                h0, enc_cache = stage.outer_encoder.step(y0, a_zero, enc_cache)
                p0, _, k0 = stage.router.step(h0, None)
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
                a_exec_buf=[],
                elapsed=0,
            )

    def step_online_cascade(
        self,
        z_new_l1: torch.Tensor,
        a_exec_l1_emb: torch.Tensor,
        *,
        forced_router_pulse: dict[int, bool] | None = None,
    ) -> int:
        """Execute Section 5.4 bottom-up asynchronous wakeup cascade.

        Returns:
            highest_replan_level in {1, ..., L}
        """
        highest_replan_level = 1
        z_lower = z_new_l1
        a_exec_lower = a_exec_l1_emb

        with torch.no_grad():
            for level in range(2, self.hjepa.num_levels + 1):
                jepa_l = self.hjepa.get_level(level)
                stage = self.hjepa.get_dc_stage(level)
                cache = self.caches[level]

                y_l = jepa_l.encoder(z_lower, allow_cls_token=True)
                h_t, cache.enc_cache = stage.outer_encoder.step(y_l, a_exec_lower, cache.enc_cache)
                p_t, b_router, cache.k_prev = stage.router.step(h_t, cache.k_prev)
                cache.h_cur = h_t

                cache.a_exec_buf.append(a_exec_lower.detach())
                cache.elapsed += 1

                if forced_router_pulse is not None and level in forced_router_pulse:
                    router_fired = bool(forced_router_pulse[level])
                else:
                    router_fired = bool(b_router.any().item())

                sched_fired = cache.elapsed >= max(1, int(cache.tau_plan))

                surprise_fired = False
                if (
                    math.isfinite(self.surprise_kappa)
                    and cache.last_pred_z_lower is not None
                ):
                    y_pred = jepa_l.encoder(cache.last_pred_z_lower, allow_cls_token=True)
                    err = float((y_l - y_pred).norm(p=2, dim=-1).mean().item())
                    if len(cache.surprise_history) >= 3:
                        mu = float(np.mean(cache.surprise_history))
                        sigma = float(np.std(cache.surprise_history))
                        if err > mu + self.surprise_kappa * max(sigma, 1e-6):
                            surprise_fired = True
                    cache.surprise_history.append(err)

                triggered = self.every_step_replan or router_fired or sched_fired or surprise_fired
                if not triggered:
                    # Stay inside active chunk: step dechunker cache & stop cascading upward!
                    cache.c_cur, cache.dec_cache = stage.dechunker.step_dechunk(
                        cache.u_bar_cur, a_exec_lower, cache.dec_cache
                    )
                    break

                # Boundary pulse triggered at level l -> wake level l and continue upward
                highest_replan_level = max(highest_replan_level, level)
                a_exec_seq = torch.stack(cache.a_exec_buf, dim=1)  # (B, e, d_{l-1})
                a_done_raw = jepa_l.action_encoder.forward_prefix(a_exec_seq)[:, -1]  # (B, d_act)
                a_done_emb = jepa_l.action_embed(a_done_raw)  # (B, d_l)

                cache.u_bar_cur = stage.dechunker.step_ema_anchor(
                    cache.u_bar_cur, y_l, cache.subgoal, p_t
                )
                cache.c_cur, cache.dec_cache = stage.dechunker.step_dechunk(
                    cache.u_bar_cur, a_exec_lower, cache.dec_cache
                )
                cache.elapsed = 0
                cache.a_exec_buf = []

                z_lower = y_l
                a_exec_lower = a_done_emb

        return highest_replan_level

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
        else:
            highest_replan_level = self.step_online_cascade(
                obs_embeds[1],
                self.last_l1_action_emb,
                forced_router_pulse=forced_router_pulse,
            )

        self.episode_step_count += 1
        t_rem_env = max(1, int(eval_budget) - int(steps_taken))
        skipped_goal_level: int | None = None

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
                level_info["upper_cache"] = self.caches[level + 1]

            has_upper_plan = (
                level < self.hjepa.num_levels
                and (level + 1) in self.caches
                and self.caches[level + 1].subgoal is not None
            )

            if level == self.hjepa.num_levels or not has_upper_plan:
                # Top-level (or all levels above skipped) dynamic horizon decay
                if level >= 2:
                    bar_real = self._empirical_real_step_duration(level)
                    h_dyn = min(int(level_cfg.horizon), max(1, math.ceil(t_rem_env / bar_real)))
                    if h_dyn == 1:
                        # H-JEPA level-skip rule
                        if level_cfg.horizon_one_goal_cost_space == "upper":
                            skipped_goal_level = skipped_goal_level or level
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
                t_rem_here = max(2, math.ceil(t_rem_env / bar_real_here))
                rem_chunk = math.ceil(upper_cache.expected_dur - upper_cache.elapsed) + 2
                planning_horizon = int(
                    np.clip(rem_chunk, 2, min(self.h_cap, t_rem_here))
                )
                level_info["use_soft_arrival"] = True
                level_info["goal_embed_0"] = upper_cache.subgoal.unsqueeze(1)
                level_info["subgoal_state"] = upper_cache.subgoal
                level_info["target_macro_action"] = upper_cache.target_macro_action
                level_info["expected_dur"] = upper_cache.expected_dur
                level_info["elapsed"] = upper_cache.elapsed
                if upper_cache.a_exec_buf:
                    level_info["a_exec_tensor"] = torch.stack(upper_cache.a_exec_buf, dim=1)
                else:
                    level_info["a_exec_tensor"] = None

            self.replan_counts[level] += 1
            res = solver.solve(
                info_dict=level_info,
                planning_horizon=planning_horizon,
                steps_taken=steps_taken,
                eval_budget=eval_budget,
            )

            # Enrich latest GradientSolver solve_record with NadiJEPA compute telemetry
            if solver.solve_records:
                rec = solver.solve_records[-1]
                rec["hit_max_iters"] = [int(it >= solver.n_steps) for it in rec["n_iters"]]
                rec["predictor_calls"] = int(cost_model.predictor_calls)
                rec["estimated_tflops"] = float(cost_model.estimated_flops / 1e12)
                rec["highest_replan_level"] = int(highest_replan_level)

            # Update upper-level subgoal handoff & predicted lower state
            if level >= 2:
                stage = self.hjepa.get_dc_stage(level)
                cache = self.caches[level]
                # Predicted first event subgoal z_hat_1^(l),* and macro-action a_0^(l),*
                pred_z = res["predictions"]["predicted_embed_0"].to(obs_embeds[level].device)
                a_opt = res["actions"].to(obs_embeds[level].device)
                cache.subgoal = pred_z[:, 1].detach() if pred_z.size(1) > 1 else pred_z[:, 0].detach()
                cache.target_macro_action = a_opt[:, 0].detach()
                with torch.no_grad():
                    dur_pred = stage.duration_head(obs_embeds[level], cache.target_macro_action)
                    cache.expected_dur = float(dur_pred.mean().item())
                cache.tau_plan = max(1, int(round(cache.expected_dur)))
                skipped_goal_level = None
            else:
                result_l1 = res
                # Update planned arrival step tau_plan at fresh handoff (e == 0)
                if 2 in self.caches and self.caches[2].elapsed == 0:
                    w = level_info.get("_last_soft_arrival_weights")
                    if torch.is_tensor(w) and w.numel() > 0:
                        best_tau = int(w.mean(dim=(0, 1)).argmax().item()) + 1
                        self.caches[2].tau_plan = max(1, best_tau)
                # Cache predicted next lower state & executed L1 action embedding for next tick
                device = obs_embeds[1].device
                a0_l1 = res["actions"][:, 0:1].to(device)
                with torch.no_grad():
                    self.last_l1_action_emb = self.hjepa.get_level(1).action_embed(a0_l1)[:, 0].detach()
                pred_l1 = res["predictions"]["predicted_embed_0"].to(device)
                if 2 in self.caches and pred_l1.size(1) > 1:
                    self.caches[2].last_pred_z_lower = pred_l1[:, 1].detach()

        return {
            "actions": result_l1["actions"],
            "highest_replan_level": highest_replan_level,
        }


def build_nadi_hierarchical_solver(cfg: Any, model: Any) -> NadiHierarchicalSolver:
    """Instantiate per-level GradientSolvers wrapped in NadiHierarchicalSolver."""
    nadi_plan_cfg = cfg.get("nadi_plan", {}) or {}
    sigma_dur = float(nadi_plan_cfg.get("sigma_dur", 1.5))
    tau_temp = float(nadi_plan_cfg.get("tau_temp", 0.25))
    h_cap = int(nadi_plan_cfg.get("h_cap", 12))
    surprise_kappa = float(nadi_plan_cfg.get("surprise_kappa", 3.0))
    every_step_replan = bool(nadi_plan_cfg.get("every_step_replan", False))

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
    )
