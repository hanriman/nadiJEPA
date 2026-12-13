"""Phase 4 Exit Criteria: Online cache/prefix parity, soft-arrival smoothness & prefix-lock, L=3 cascading wakeup."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
import torch

from hjepa_utils import create_world_model
from models.dynamic_chunking import shift_prev_actions
from nadi_solver import (
    LevelInferenceCache,
    NadiHierarchicalSolver,
    NadiLevelCostModel,
)
from stable_worldmodel.policy import HierarchicalPlanConfig, PlanConfig
from stable_worldmodel.solver.gd import GradientSolver
from tests.test_phase3_pass2_unet import _make_nadijepa_cfg


@pytest.mark.parametrize("num_levels", [2, 3])
def test_online_cache_and_prefix_parity(num_levels: int):
    """Stepping E_hnet & D_hnet online matches parallel training outputs within 1e-4;
    mid-chunk prefix macro-actions match segment-masked training outputs within 1e-6.
    """
    torch.manual_seed(21)
    cfg = _make_nadijepa_cfg(num_levels=num_levels, embed_dim=64)
    model, _ = create_world_model(cfg)
    # Activate zero-init projections so residual dechunker and EMA summaries are non-trivial
    for lvl in range(2, num_levels + 1):
        st = model.get_dc_stage(lvl)
        torch.nn.init.normal_(st.dechunker.zero_proj_pred.weight, std=0.1)
        torch.nn.init.normal_(st.dechunker.zero_proj_dec.weight, std=0.1)
    for lvl in range(1, model.num_levels + 1):
        for block in model.get_level(lvl).predictor.predictor.transformer.layers:
            torch.nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.1)
    model.eval()

    B, T = 1, 16
    pix = torch.randn(B, T, 3, 32, 32)
    act = torch.randn(B, T, 10)
    vm = torch.ones(B, T, dtype=torch.bool)

    with torch.no_grad():
        par = model.forward_dynamic_chunking(
            {"pixels_level1": pix, "action_level1": act, "valid_mask_level1": vm}
        )

        # Also test true NadiHierarchicalSolver.step_online_cascade end-to-end (with rolling z_hat_actual)
        if num_levels == 2:
            from nadi_solver import NadiHierarchicalSolver, NadiLevelCostModel
            from stable_worldmodel.policy import HierarchicalPlanConfig, PlanConfig
            from stable_worldmodel.solver.gd import GradientSolver

            cm1 = NadiLevelCostModel(hjepa=model, level=1)
            cm2 = NadiLevelCostModel(hjepa=model, level=2)
            # Populate L2 queue so GradientSolver could configure if needed
            model.train()
            model.get_level(2)._update_latent_action_queue(torch.randn(8, 1, 4), durations=torch.full((8, 1), 2.0))
            model.eval()
            solver_e2e = NadiHierarchicalSolver(
                hjepa=model,
                level_solvers={
                    1: GradientSolver(model=cm1, n_steps=1, min_its=1, batch_size=1, num_samples=1, device="cpu"),
                    2: GradientSolver(model=cm2, n_steps=1, min_its=1, batch_size=1, num_samples=1, device="cpu"),
                },
                surprise_kappa=float("inf"),
            )
            solver_e2e._config = HierarchicalPlanConfig(
                receding_horizon=1,
                levels=(
                    PlanConfig(horizon=4, receding_horizon=1, action_block=5),
                    PlanConfig(horizon=4, receding_horizon=1, action_block=1, action_dim=4),
                ),
            )
            obs0 = model.encode_pointwise_all_levels(pix[:, 0])
            solver_e2e._init_episode_caches(obs0)
            assert (solver_e2e.caches[2].c_cur - par["c_topdown_2_to_1"][:, 0]).abs().max().item() < 1e-4
            a1_all = par["action_1"]
            z1_all = par["embed_1"]
            for t in range(1, T):
                solver_e2e.caches[2].tau_plan = 999  # isolate router pulses
                solver_e2e.step_online_cascade(z1_all[:, t], a1_all[:, t - 1])
                c_diff_e2e = (solver_e2e.caches[2].c_cur - par["c_topdown_2_to_1"][:, t]).abs().max().item()
                assert c_diff_e2e < 1e-4, f"End-to-end step_online_cascade t={t} c_diff={c_diff_e2e:.6e}"

        # Verify online parity at every upper level l = 2 .. num_levels
        for lvl in range(2, num_levels + 1):
            stage = model.get_dc_stage(lvl)
            jepa_l = model.get_level(lvl)
            z_prev = par[f"embed_{lvl - 1}"]          # (1, T_prev, d)
            a_prev_raw = par[f"action_{lvl - 1}"]     # (1, T_act, d)
            T_prev = z_prev.size(1)
            a_prev_shifted = shift_prev_actions(a_prev_raw, T_prev)
            y_dense = jepa_l.encoder(z_prev.reshape(T_prev, -1), allow_cls_token=True).reshape(1, T_prev, -1)

            enc_cache = stage.outer_encoder.allocate_inference_cache(B)
            dec_cache = stage.dechunker.allocate_inference_cache(B)
            k_prev = None
            u_bar = None
            chunk_idx = 0
            z_hat_l = par[f"pred_{lvl}"]  # (1, K_l - 1, d)
            p_online, c_online = [], []

            for t in range(T_prev):
                h_t, enc_cache = stage.outer_encoder.step(y_dense[:, t], a_prev_shifted[:, t], enc_cache)
                p_t, b_t, k_prev = stage.router.step(h_t, k_prev)
                if t == 0 or bool(b_t.item()):
                    z_hat_k = y_dense[:, t] if chunk_idx == 0 else z_hat_l[:, chunk_idx - 1]
                    u_bar = stage.dechunker.step_ema_anchor(u_bar, y_dense[:, t], z_hat_k, p_t)
                    chunk_idx += 1
                c_t, dec_cache = stage.dechunker.step_dechunk(u_bar, a_prev_shifted[:, t], dec_cache)
                p_online.append(p_t)
                c_online.append(c_t)

            p_seq = torch.stack(p_online, dim=1)
            c_seq = torch.stack(c_online, dim=1)

            p_diff = (p_seq - par[f"router_p_{lvl}"]).abs().max().item()
            c_diff = (c_seq - par[f"c_topdown_{lvl}_to_{lvl - 1}"]).abs().max().item()
            assert p_diff < 1e-4, f"Level {lvl} online router p diff={p_diff:.6e}"
            assert c_diff < 1e-4, f"Level {lvl} online dechunker c diff={c_diff:.6e}"

            # Mid-chunk prefix macro-action parity (1e-6) against segment-masked training pass
            if T_prev >= 4:
                b_l = par[f"router_b_{lvl}"]
                t_idx_l = par[f"chunk_t_idx_{lvl}"]
                m_l = par[f"valid_mask_{lvl}"]
                _, a_pref_train = jepa_l.action_encoder(a_prev_raw, b_l, t_idx_l, m_l)
                # Take the first chunk's actions [0 .. t_next - 1]
                t_next = int(t_idx_l[0, 1].item()) if t_idx_l.size(1) >= 2 else (T_prev - 1)
                if t_next >= 2:
                    e = t_next // 2
                    a_exec = a_prev_raw[:, :e]
                    a_cand = a_prev_raw[:, e:t_next]
                    a_pref_plan = jepa_l.action_encoder.forward_prefix(
                        torch.cat([a_exec, a_cand], dim=1)
                    )
                    pref_diff = (a_pref_plan[:, e:] - a_pref_train[:, e:t_next]).abs().max().item()
                    assert pref_diff < 1e-6, f"Level {lvl} prefix macro-action diff={pref_diff:.6e}"


@pytest.mark.parametrize("beta", [0.0, 0.2])
@pytest.mark.parametrize("elapsed", [0, 2])
def test_soft_arrival_smoothness_and_prefix_lock(beta: float, elapsed: int):
    """Finite, continuous gradients across all candidate actions & identically zero grad into a_exec."""
    torch.manual_seed(7)
    cfg = _make_nadijepa_cfg(num_levels=2, embed_dim=64)
    model, _ = create_world_model(cfg)
    st2 = model.get_dc_stage(2)
    torch.nn.init.normal_(st2.zero_proj_adaln.weight, std=0.1)
    torch.nn.init.normal_(st2.dechunker.zero_proj_dec.weight, std=0.1)
    # Activate zero-init AdaLN modulation weights in ARPredictor (simulating a trained world model)
    for block in model.get_level(1).predictor.predictor.transformer.layers:
        torch.nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.1)
    for lvl in range(1, model.num_levels + 1):
        for block in model.get_level(lvl).predictor.predictor.transformer.layers:
            torch.nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.1)
    model.eval()

    cost_model = NadiLevelCostModel(hjepa=model, level=1, sigma_dur=1.5, tau_temp=0.25)

    B, S, H = 1, 4, 5
    z0 = torch.randn(B, S, 1, 64)
    subgoal = torch.randn(B, 64)
    target_macro = torch.randn(B, 4)

    dec_cache = st2.dechunker.allocate_inference_cache(B)
    u_bar = torch.randn(B, 64)
    c_cur, dec_cache = st2.dechunker.step_dechunk(u_bar, torch.zeros(B, 64), dec_cache)
    upper_cache = LevelInferenceCache(
        level=2,
        enc_cache=st2.outer_encoder.allocate_inference_cache(B),
        dec_cache=dec_cache,
        u_bar_cur=u_bar,
        c_cur=c_cur,
        elapsed=elapsed,
    )

    a_exec = torch.randn(B, elapsed, 64, requires_grad=True) if elapsed > 0 else None
    a_cand = torch.randn(B, S, H, 10, requires_grad=True)

    info = {
        "embed_0": z0,
        "use_soft_arrival": True,
        "subgoal_state": subgoal,
        "target_macro_action": target_macro,
        "expected_dur": 3.5,
        "elapsed": elapsed,
        "action_cost_weight": beta,
        "a_exec_tensor": a_exec,
        "upper_cache": upper_cache,
    }

    cost = cost_model.get_cost(info, a_cand)
    assert cost.shape == (B, S) and torch.isfinite(cost).all()
    cost.sum().backward()

    assert a_cand.grad is not None
    assert torch.isfinite(a_cand.grad).all()
    # Every candidate step contributes smooth non-zero gradient
    assert (a_cand.grad.abs().sum(dim=(0, 1, 3)) > 0).all()
    # Executed prefix MUST remain completely locked (identically zero or None gradient)
    if a_exec is not None:
        assert a_exec.grad is None or torch.all(a_exec.grad == 0.0)


def _build_l3_test_solver(every_step_replan: bool = False):
    torch.manual_seed(99)
    cfg = _make_nadijepa_cfg(num_levels=3, embed_dim=64)
    model, _ = create_world_model(cfg)
    model.train()
    # Populate upper empirical macro-action & duration ring buffers
    for lvl in (2, 3):
        jepa = model.get_level(lvl)
        jepa._update_latent_action_queue(
            torch.randn(32, 1, 4),
            durations=torch.full((32, 1), 2.5),
            valid_mask=torch.ones(32, 1, dtype=torch.bool),
        )
    for lvl in range(1, model.num_levels + 1):
        for block in model.get_level(lvl).predictor.predictor.transformer.layers:
            torch.nn.init.normal_(block.adaLN_modulation[-1].weight, std=0.1)
    model.eval()

    level_solvers = {}
    for lvl in (1, 2, 3):
        cm = NadiLevelCostModel(hjepa=model, level=lvl)
        level_solvers[lvl] = GradientSolver(
            model=cm,
            n_steps=2,
            min_its=1,
            batch_size=1,
            num_samples=2,
            action_noise=0.0,
            early_stop_patience=0,
            device="cpu",
            seed=42,
            optimizer_cls=torch.optim.AdamW,
            optimizer_kwargs={"lr": 0.05},
        )

    solver = NadiHierarchicalSolver(
        hjepa=model,
        level_solvers=level_solvers,
        h_cap=6,
        sigma_dur=1.5,
        tau_temp=0.25,
        surprise_kappa=float("inf"),  # isolate router pulses deterministically
        every_step_replan=every_step_replan,
    )

    plan_cfg = HierarchicalPlanConfig(
        receding_horizon=1,
        levels=(
            PlanConfig(horizon=4, receding_horizon=1, action_block=5, action_cost_weight=0.2),
            PlanConfig(horizon=4, receding_horizon=1, action_block=1, action_dim=4, action_cost_weight=0.2),
            PlanConfig(horizon=4, receding_horizon=1, action_block=1, action_dim=4),
        ),
    )
    action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1, 2), dtype=np.float32)
    solver.configure(action_space=action_space, n_envs=1, config=plan_cfg)
    return solver


def test_cascading_async_wakeup_l3_and_every_step_mode():
    solver = _build_l3_test_solver(every_step_replan=False)
    info = {
        "pixels": torch.randn(1, 1, 3, 32, 32),
        "goal": torch.randn(1, 1, 3, 32, 32),
    }

    # Step 0 (t=0): initial full Level 3 -> 2 -> 1 cascade
    out0 = solver.solve(info, steps_taken=0, eval_budget=90)
    assert out0["highest_replan_level"] == 3
    assert solver.replan_counts == {1: 1, 2: 1, 3: 1}
    # Give large tau_plan so scheduled completion does not mask router pulse test
    solver.caches[2].tau_plan = 10
    solver.caches[3].tau_plan = 10

    # Step 1: b2 = 0 -> runs ONLY Level 1; L2 & L3 stay asleep!
    out1 = solver.solve(info, steps_taken=5, eval_budget=90, forced_router_pulse={2: False, 3: True})
    assert out1["highest_replan_level"] == 1
    assert solver.replan_counts == {1: 2, 2: 1, 3: 1}

    # Step 2: b2 = 1, b3 = 0 -> wakes Level 2 -> 1 while Level 3 stays asleep!
    out2 = solver.solve(info, steps_taken=10, eval_budget=90, forced_router_pulse={2: True, 3: False})
    assert out2["highest_replan_level"] == 2
    assert solver.replan_counts == {1: 3, 2: 2, 3: 1}
    solver.caches[2].tau_plan = 10
    solver.caches[3].tau_plan = 10

    # Step 3: b2 = 1, b3 = 1 -> wakes FULL Level 3 -> 2 -> 1 cascade!
    out3 = solver.solve(info, steps_taken=15, eval_budget=90, forced_router_pulse={2: True, 3: True})
    assert out3["highest_replan_level"] == 3
    assert solver.replan_counts == {1: 4, 2: 3, 3: 2}

    # Verify compute telemetry is recorded on GradientSolver.solve_records
    rec_l1 = solver.level_solvers[1].solve_records[-1]
    assert "hit_max_iters" in rec_l1
    assert rec_l1["predictor_calls"] > 0
    assert rec_l1["estimated_tflops"] > 0.0
    assert rec_l1["highest_replan_level"] == 3

    # Arm 5: every_step_replan=True forces all levels to replan on every tick even when b2=0
    # WITHOUT corrupting chunk boundaries, EMA anchors, tau_plan, or Level 3's Mamba-2 cadence!
    solver_casc = _build_l3_test_solver(every_step_replan=False)
    solver_all = _build_l3_test_solver(every_step_replan=True)
    # Bias duration heads so natural tau_plan at step 0 is >= 3 without manual tau_plan override
    for s_obj in (solver_casc, solver_all):
        for lvl in (2, 3):
            torch.nn.init.constant_(s_obj.hjepa.get_dc_stage(lvl).duration_head.net[-1].bias, 4.0)
    solver_casc.solve(info, steps_taken=0, eval_budget=90)
    solver_all.solve(info, steps_taken=0, eval_budget=90)
    assert solver_casc.caches[2].tau_plan >= 3 and solver_casc.caches[3].tau_plan >= 3

    for step_idx in (1, 2):
        # Sync executed L1 action embedding so both solvers observe identical transition
        solver_all.last_l1_action_emb = solver_casc.last_l1_action_emb.clone()
        out_casc = solver_casc.solve(
            info, steps_taken=step_idx * 5, eval_budget=90, forced_router_pulse={2: False, 3: False}
        )
        out_all = solver_all.solve(
            info, steps_taken=step_idx * 5, eval_budget=90, forced_router_pulse={2: False, 3: False}
        )
        assert out_casc["highest_replan_level"] == 1
        assert out_all["highest_replan_level"] == 3
        assert solver_all.replan_counts == {1: step_idx + 1, 2: step_idx + 1, 3: step_idx + 1}
        # Chunk boundary state, tau_plan, and L3 Mamba-2 cache MUST remain identical between Arm 5 and Arm 6!
        assert solver_all.caches[2].tau_plan == solver_casc.caches[2].tau_plan
        assert solver_all.caches[3].tau_plan == solver_casc.caches[3].tau_plan
        assert solver_all.caches[2].elapsed == solver_casc.caches[2].elapsed
        assert len(solver_all.caches[2].a_exec_buf) == len(solver_casc.caches[2].a_exec_buf)
        assert torch.allclose(solver_all.caches[2].u_bar_cur, solver_casc.caches[2].u_bar_cur, atol=1e-6)
        for s_a, s_c in zip(
            solver_all.caches[3].enc_cache.ssm_states, solver_casc.caches[3].enc_cache.ssm_states
        ):
            assert torch.equal(s_a, s_c)


def test_soft_arrival_duration_prior_responsive_at_d192():
    """At d=192, soft-arrival logits must stay well-scaled so Gaussian prior pi(tau) guides arrival."""
    from nadi_solver import compute_soft_arrival_cost

    torch.manual_seed(12)
    B, S, H, D = 1, 8, 6, 192
    z_lifted = torch.randn(B, S, H, D)
    subgoal = torch.randn(B, D)

    _, w_early = compute_soft_arrival_cost(
        z_lifted, subgoal, expected_dur=1.5, elapsed=0, sigma_dur=1.5, tau_temp=0.25
    )
    _, w_late = compute_soft_arrival_cost(
        z_lifted, subgoal, expected_dur=5.5, elapsed=0, sigma_dur=1.5, tau_temp=0.25
    )
    taus = torch.arange(1, H + 1, dtype=w_early.dtype)
    mean_tau_early = float((w_early * taus).sum(dim=-1).mean().item())
    mean_tau_late = float((w_late * taus).sum(dim=-1).mean().item())
    # Entropy must be non-zero (no collapsed one-hot argmin) and expected arrival must shift cleanly
    entropy_early = float((-(w_early * w_early.clamp_min(1e-12).log()).sum(dim=-1)).mean().item())
    assert entropy_early > 0.2, f"Softmax collapsed at d=192: entropy={entropy_early:.4f}"
    assert mean_tau_late > mean_tau_early + 1.0, (
        f"Duration prior ineffective: early={mean_tau_early:.2f}, late={mean_tau_late:.2f}"
    )


def test_l3_tau_plan_surprise_and_multi_env_batch_slicing():
    """Verify L3 last_pred_z_lower + tau_plan updates, receding_horizon guard, and n_envs > batch_size."""
    solver = _build_l3_test_solver(every_step_replan=False)
    info = {
        "pixels": torch.randn(1, 1, 3, 32, 32),
        "goal": torch.randn(1, 1, 3, 32, 32),
    }
    solver.solve(info, steps_taken=0, eval_budget=90)
    assert solver.caches[2].last_pred_z_lower is not None
    assert solver.caches[3].last_pred_z_lower is not None
    assert solver.caches[2].tau_plan >= 1
    assert solver.caches[3].tau_plan >= 1

    # Multi-env NadiHierarchicalSolver must fail fast (asynchronous per-episode chunking)
    plan_cfg = HierarchicalPlanConfig(
        receding_horizon=1,
        levels=(
            PlanConfig(horizon=4, receding_horizon=1, action_block=5, action_cost_weight=0.2),
            PlanConfig(horizon=4, receding_horizon=1, action_block=1, action_dim=4, action_cost_weight=0.2),
            PlanConfig(horizon=4, receding_horizon=1, action_block=1, action_dim=4),
        ),
    )
    action_space_2 = gym.spaces.Box(low=-1.0, high=1.0, shape=(2, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="n_envs=1"):
        solver.configure(action_space=action_space_2, n_envs=2, config=plan_cfg)

    # NadiLevelCostModel + GradientSolver batch_size=1 still slices upper_cache cleanly when n_envs=2
    l1_solver = solver.level_solvers[1]
    l1_solver.configure(action_space=action_space_2, n_envs=2, config=plan_cfg.level1, level=1)
    st2 = solver.hjepa.get_dc_stage(2)
    dec_c = st2.dechunker.allocate_inference_cache(2)
    info2 = {
        "embed_0": torch.randn(2, 1, 64),
        "goal_embed_0": torch.randn(2, 1, 64),
        "use_soft_arrival": True,
        "subgoal_state": torch.randn(2, 64),
        "target_macro_action": torch.randn(2, 4),
        "expected_dur": 2.5,
        "elapsed": 0,
        "action_cost_weight": 0.2,
        "upper_u_bar": torch.randn(2, 64),
        "upper_c_cur": torch.randn(2, 64),
        "upper_dec_num_layers": len(dec_c.conv_states),
        **{f"upper_dec_conv_{i}": cs for i, cs in enumerate(dec_c.conv_states)},
        **{f"upper_dec_ssm_{i}": ss for i, ss in enumerate(dec_c.ssm_states)},
    }
    res2 = l1_solver.solve(info_dict=info2, planning_horizon=3, steps_taken=0, eval_budget=90)
    assert res2["actions"].shape == (2, 3, 10)

    # Misconfigured receding_horizon > 1 must fail fast
    bad_cfg = HierarchicalPlanConfig(
        receding_horizon=2,
        levels=(
            PlanConfig(horizon=4, receding_horizon=2, action_block=5),
            PlanConfig(horizon=4, receding_horizon=2, action_block=1, action_dim=4),
            PlanConfig(horizon=4, receding_horizon=2, action_block=1, action_dim=4),
        ),
    )
    action_space_1 = gym.spaces.Box(low=-1.0, high=1.0, shape=(1, 2), dtype=np.float32)
    with pytest.raises(ValueError, match="receding_horizon=1"):
        solver.configure(action_space=action_space_1, n_envs=1, config=bad_cfg)


def test_soft_arrival_cost_strictly_monotonic_positive_grad_at_d192():
    """LogSumExp soft-arrival cost must have strictly positive dC/d(d_tau) > 0 at EVERY tau (no sign inversion)."""
    from nadi_solver import compute_soft_arrival_cost

    torch.manual_seed(4)
    B, S, H, D = 1, 2, 5, 192
    subgoal = torch.zeros(B, D)
    # Set tau=0 far from subgoal (d_0 ~ 400 >> mean + D*tau_temp) and tau=1..4 near subgoal (d ~ 20)
    z_lifted = torch.randn(B, S, H, D) * 0.3
    z_lifted[:, :, 0, :] = 1.5  # ||1.5||^2 * 192 = 432
    z_lifted.requires_grad_(True)
    pred_macro = torch.randn(B, S, H, 4, requires_grad=True)
    target_macro = torch.zeros(B, 4)

    cost, weights = compute_soft_arrival_cost(
        z_lifted,
        subgoal,
        expected_dur=2.5,
        elapsed=0,
        sigma_dur=1.5,
        tau_temp=0.25,
        beta=0.2,
        pred_macro_actions=pred_macro,
        target_macro_action=target_macro,
    )
    assert (cost >= 0.0).all()
    cost.sum().backward()

    # Radial derivative along (z_tau - subgoal) must be strictly positive at EVERY tau (never inverted!)
    radial_grad = (z_lifted.grad * z_lifted.detach()).sum(dim=-1)  # (B, S, H)
    assert (radial_grad > 0.0).all(), f"Gradient sign inversion detected: {radial_grad}"
    act_radial_grad = (pred_macro.grad * pred_macro.detach()).sum(dim=-1)
    assert (act_radial_grad > 0.0).all()


def test_end_of_episode_level_skip_and_upper_goal_space_persistence():
    """Near episode end, sleeping L3 must level-skip and preserve horizon_one_goal_cost_space='upper'."""
    solver = _build_l3_test_solver(every_step_replan=False)
    upper_plan_cfg = HierarchicalPlanConfig(
        receding_horizon=1,
        levels=(
            PlanConfig(horizon=4, receding_horizon=1, action_block=5, action_cost_weight=0.2),
            PlanConfig(horizon=4, receding_horizon=1, action_block=1, action_dim=4, action_cost_weight=0.2),
            PlanConfig(
                horizon=4,
                receding_horizon=1,
                action_block=1,
                action_dim=4,
                horizon_one_goal_cost_space="upper",
            ),
        ),
    )
    action_space = gym.spaces.Box(low=-1.0, high=1.0, shape=(1, 2), dtype=np.float32)
    solver.configure(action_space=action_space, n_envs=1, config=upper_plan_cfg)

    info = {
        "pixels": torch.randn(1, 1, 3, 32, 32),
        "goal": torch.randn(1, 1, 3, 32, 32),
    }
    solver.solve(info, steps_taken=0, eval_budget=90)
    assert solver.caches[3].subgoal is not None

    # Near episode end (t_rem_env=10 <= bar_real(L3)=31.25): L3 must skip even if b2=1, b3=0!
    solver.solve(info, steps_taken=80, eval_budget=90, forced_router_pulse={2: True, 3: False})
    assert solver.caches[3].subgoal is None
    assert solver._skipped_goal_level == 3

    # On a subsequent tick where L2 replans again while L3 is still skipped, _skipped_goal_level=3 persists!
    solver.solve(info, steps_taken=85, eval_budget=90, forced_router_pulse={2: True, 3: False})
    assert solver._skipped_goal_level == 3

    # #9d: When L3 is already skipped (h_dyn(L3)==1, subgoal=None) while h_dyn(L2)>=2 and L2 did NOT pulse,
    # L2 must stay asleep (no wasted per-tick L2 replans near episode end).
    solver2 = _build_l3_test_solver(every_step_replan=False)
    solver2.configure(action_space=action_space, n_envs=1, config=upper_plan_cfg)
    solver2.solve(info, steps_taken=0, eval_budget=90)
    solver2.caches[2].tau_plan = 10
    solver2.caches[3].tau_plan = 10
    # t_rem_env = 25 <= bar_real(L3)=31.25 (h_dyn(3)=1) while > bar_real(L2)=12.5 (h_dyn(2)=2)
    solver2.solve(info, steps_taken=65, eval_budget=90, forced_router_pulse={2: False, 3: False})
    assert solver2.caches[3].subgoal is None
    assert solver2.caches[2].subgoal is not None
    assert solver2._skipped_goal_level == 3
    l2_replan_before = solver2.replan_counts[2]
    # Next tick (t_rem_env=20, still h_dyn(3)=1 & h_dyn(2)=2, L2 asleep): L2 must NOT replan!
    out_sleep = solver2.solve(info, steps_taken=70, eval_budget=90, forced_router_pulse={2: False, 3: False})
    assert out_sleep["highest_replan_level"] == 1
    assert solver2.replan_counts[2] == l2_replan_before
    assert solver2._skipped_goal_level == 3


def test_baseline_hierarchical_solver_logs_compute_telemetry():
    """HierarchicalSolver (Arms 1a/1b) must log identical FLOPs & hit_max_iters fields for Pareto comparison."""
    from hierarchical_solver import HierarchicalSolver, LevelCostModel
    from stable_worldmodel.policy import HierarchicalPlanConfig, PlanConfig
    from stable_worldmodel.solver.gd import GradientSolver
    from tests.test_phase0_baseline_smoke import _make_pusht_l2_smoke_cfg

    torch.manual_seed(1)
    cfg = _make_pusht_l2_smoke_cfg()
    model, _ = create_world_model(cfg)
    model.train()
    model.get_level(2)._update_latent_action_queue(torch.randn(16, 1, 4))
    model.eval()

    lms = [model.get_level(1), model.get_level(2)]
    solvers = {}
    for lvl, lm in enumerate(lms, start=1):
        cm = LevelCostModel(model=lm, upper_models=lms[lvl:])
        solvers[lvl] = GradientSolver(
            model=cm,
            n_steps=2,
            min_its=1,
            batch_size=1,
            num_samples=2,
            early_stop_patience=0,
            device="cpu",
            seed=42,
        )
    hs = HierarchicalSolver(level_solvers=solvers, level_models=lms)
    plan_cfg = HierarchicalPlanConfig(
        receding_horizon=1,
        levels=(
            PlanConfig(horizon=2, receding_horizon=1, action_block=5),
            PlanConfig(horizon=4, receding_horizon=1, action_block=1, action_dim=4),
        ),
    )
    hs.configure(
        action_space=gym.spaces.Box(low=-1.0, high=1.0, shape=(1, 2), dtype=np.float32),
        n_envs=1,
        config=plan_cfg,
    )
    info = {"pixels": torch.randn(1, 1, 3, 32, 32), "goal": torch.randn(1, 1, 3, 32, 32)}
    hs.solve(info, steps_taken=0, eval_budget=20)
    for lvl in (1, 2):
        rec = hs.level_solvers[lvl].solve_records[-1]
        assert "hit_max_iters" in rec
        assert rec["predictor_calls"] > 0
        assert rec["estimated_tflops"] > 0.0


def test_dynamic_top_level_horizon_stretches_to_h_cap():
    """Fix 3: When router fires frequently (bar_real small), top-level h_dyn stretches up to h_cap (e.g. 12 > horizon=8)."""
    solver = _build_l3_test_solver(every_step_replan=False)
    # Override L3 horizon=4 while h_cap=6, and make empirical duration = 1.0 L2 step (= 5 env steps)
    # With eval_budget=90, ceil(90 / 5) = 18 -> h_dyn should clamp to h_cap=6 (not horizon=4!).
    solver.hjepa.get_level(2).duration_queue.fill_(1.0)
    solver.hjepa.get_level(3).duration_queue.fill_(1.0)
    info = {
        "pixels": torch.randn(1, 1, 3, 32, 32),
        "goal": torch.randn(1, 1, 3, 32, 32),
    }
    solver.solve(info, steps_taken=0, eval_budget=90)
    l3_actions = solver.level_solvers[3].solve_records[-1]
    assert l3_actions["horizon"] == 6, (
        f"Expected top-level h_dyn to stretch to h_cap=6 (> configured horizon=4), got {l3_actions['horizon']}"
    )
