"""Phase 2 Exit Criteria: Pass-1 causality, segment isolation, unbounded spans, K=1, ring buffers."""

from __future__ import annotations

import torch

from models.dynamic_chunking import (
    CausalSegmentActionPooler,
    CosineRouter,
    OuterMambaEncoder,
    ScalarDurationHead,
    compression_ratio_loss,
    gather_and_pad,
    log_duration_loss,
    shift_prev_actions,
)
from models.jepa import JEPA


def test_pass1_strict_causality():
    torch.manual_seed(0)
    B, T, D, D_a = 2, 16, 192, 64
    enc = OuterMambaEncoder(d_model=D, action_dim_prev=D_a, num_layers=2, mamba_backend="pytorch").eval()
    router = CosineRouter(d_model=D).eval()
    pooler = CausalSegmentActionPooler(input_dim=D_a, output_dim=4, d_model=128, nhead=4, ffn_dim=256).eval()

    y1 = torch.randn(B, T, D)
    a1 = torch.randn(B, T - 1, D_a)
    vm = torch.ones(B, T, dtype=torch.bool)

    y2 = y1.clone()
    a2 = a1.clone()
    t_cut = 7
    # Perturb frame t_cut + 1 and action t_cut + 1
    y2[:, t_cut + 1 :] += 10.0
    a2[:, t_cut + 1 :] -= 10.0

    h1 = enc(y1, shift_prev_actions(a1, T), vm)
    p1, b1 = router(h1, vm)
    g1 = gather_and_pad(y1, h1, p1, b1, vm)
    _, a_pref1 = pooler(a1, b1, g1.t_idx, g1.chunk_mask)

    h2 = enc(y2, shift_prev_actions(a2, T), vm)
    p2, b2 = router(h2, vm)
    g2 = gather_and_pad(y2, h2, p2, b2, vm)
    _, a_pref2 = pooler(a2, b2, g2.t_idx, g2.chunk_mask)

    # Identically zero delta for all positions <= t_cut
    assert torch.equal(h1[:, : t_cut + 1], h2[:, : t_cut + 1])
    assert torch.equal(p1[:, : t_cut + 1], p2[:, : t_cut + 1])
    assert torch.equal(b1[:, : t_cut + 1], b2[:, : t_cut + 1])
    # Action a_pref at indices <= t_cut depends only on actions 0..t_cut and boundaries 0..t_cut
    assert torch.equal(a_pref1[:, : t_cut + 1], a_pref2[:, : t_cut + 1])


def test_action_pooler_segment_isolation_and_prefix_equivalence():
    torch.manual_seed(42)
    D_a = 32
    pooler = CausalSegmentActionPooler(input_dim=D_a, output_dim=4, d_model=128, nhead=4, ffn_dim=256).eval()

    # Synthetic boundaries b = [1, 0, 0, 1, 0, 1] (T = 6 frames -> 5 transition actions)
    # Segment 0: actions [0, 1, 2] (t_start=0, t_next=3 -> chunk-end index = 2)
    # Segment 1: actions [3, 4]    (t_start=3, t_next=5 -> chunk-end index = 4)
    b = torch.tensor([[True, False, False, True, False, True]])
    T = b.size(1)
    a = torch.randn(1, T - 1, D_a, requires_grad=True)
    y_dummy = torch.zeros(1, T, 8)
    p_dummy = b.float()
    gathered = gather_and_pad(y_dummy, y_dummy, p_dummy, b)
    assert gathered.t_idx.tolist() == [[0, 3, 5]]
    assert gathered.dt.tolist() == [[3, 2]]

    a_chk, a_pref = pooler(a, b, gathered.t_idx, gathered.chunk_mask)
    assert a_chk.shape == (1, 2, 4)

    # Standalone single-chunk causal passes on slice 0:3 and slice 3:5
    seg0_ref = pooler.forward_prefix(a[:, 0:3])
    seg1_ref = pooler.forward_prefix(a[:, 3:5])

    assert torch.allclose(a_pref[:, 2], seg0_ref[:, -1], atol=1e-6, rtol=1e-6)
    assert torch.allclose(a_pref[:, 4], seg1_ref[:, -1], atol=1e-6, rtol=1e-6)
    assert torch.allclose(a_chk[:, 0], seg0_ref[:, -1], atol=1e-6, rtol=1e-6)
    assert torch.allclose(a_chk[:, 1], seg1_ref[:, -1], atol=1e-6, rtol=1e-6)

    # Backwarding a_pref[:, 4] (segment 1) must produce IDENTICALLY ZERO gradient on a[:, 0:3] (segment 0).
    # Use non-uniform weights because sum(LayerNorm(x)) === 0 when gamma == 1.
    w = torch.tensor([1.0, -2.0, 0.5, 3.0])
    (a_pref[:, 4] * w).sum().backward()
    assert a.grad is not None
    assert torch.all(a.grad[:, 0:3] == 0.0)
    assert a.grad[:, 3:5].abs().sum().item() > 0.0


def test_unbounded_spans_and_degenerate_k1_batch():
    torch.manual_seed(1)
    B, T, D, D_a = 3, 32, 64, 32
    pooler = CausalSegmentActionPooler(input_dim=D_a, output_dim=4, d_model=128, nhead=4, ffn_dim=256)
    dur_head = ScalarDurationHead(state_dim=D, action_dim=4, hidden_dim=128)

    # (a) Mixed spans from dt=1 up to dt=25 in the same batch
    b = torch.zeros(B, T, dtype=torch.bool)
    b[:, 0] = True
    # Batch 0: dt = 25, then dt = 1, dt = 1
    b[0, [25, 26, 27]] = True
    # Batch 1: dt = 1, dt = 1, dt = 20
    b[1, [1, 2, 22]] = True
    # Batch 2: single boundary (K_b = 1) mixed with others
    vm = torch.ones(B, T, dtype=torch.bool)

    y = torch.randn(B, T, D, requires_grad=True)
    h = torch.randn(B, T, D, requires_grad=True)
    p = torch.rand(B, T, requires_grad=True)
    a = torch.randn(B, T - 1, D_a, requires_grad=True)

    gathered = gather_and_pad(y, h, p, b, vm)
    assert gathered.dt[0, 0].item() == 25
    assert gathered.dt[0, 1].item() == 1
    assert gathered.dt[1, 2].item() == 20
    assert not gathered.trans_mask[2].any()

    a_chk, _ = pooler(a, b, gathered.t_idx, gathered.chunk_mask)
    pred_dur = dur_head(gathered.z_chk[:, :-1], a_chk)
    assert (pred_dur > 1.0).all()
    loss_dur = log_duration_loss(pred_dur, gathered.dt, gathered.trans_mask)
    loss_ratio, emp_rate = compression_ratio_loss(p, b, vm, target_ratio=2.0)
    assert torch.isfinite(loss_dur) and torch.isfinite(loss_ratio) and torch.isfinite(emp_rate)

    (loss_dur + loss_ratio).backward()
    # Duration head detaches z_chk so y.grad must be None/zero from loss_dur + loss_ratio
    assert y.grad is None or torch.all(y.grad == 0.0)
    assert a.grad is not None and torch.isfinite(a.grad).all()
    assert p.grad is not None and torch.isfinite(p.grad).all()

    # (b) Degenerate K_l = 1 batch (no clip fires a second boundary)
    b_k1 = torch.zeros(B, T, dtype=torch.bool)
    b_k1[:, 0] = True
    p_k1 = torch.full((B, T), 0.1, requires_grad=True)
    g_k1 = gather_and_pad(y.detach(), h.detach(), p_k1, b_k1, vm)
    assert g_k1.z_chk.shape == (B, 1, D)
    assert g_k1.trans_mask.shape == (B, 0)
    a_chk_k1, a_pref_k1 = pooler(a.detach(), b_k1, g_k1.t_idx, g_k1.chunk_mask)
    assert a_chk_k1.shape == (B, 0, 4)
    assert a_pref_k1.shape == (B, T - 1, 4)
    loss_ratio_k1, emp_rate_k1 = compression_ratio_loss(p_k1, b_k1, vm, target_ratio=2.0)
    assert float(emp_rate_k1.item()) == 0.0
    loss_ratio_k1.backward()
    # When F=0, ratio loss pulls p upward -> negative gradient on p[:, 1:]
    assert (p_k1.grad[:, 1:] < 0).all()


def test_outer_encoder_and_router_online_step_parity():
    torch.manual_seed(9)
    B, T, D, D_a = 2, 18, 192, 32
    enc = OuterMambaEncoder(d_model=D, action_dim_prev=D_a, num_layers=2, mamba_backend="pytorch").eval()
    router = CosineRouter(d_model=D).eval()

    y = torch.randn(B, T, D)
    a = torch.randn(B, T - 1, D_a)
    a_prev = shift_prev_actions(a, T)

    with torch.no_grad():
        h_par = enc(y, a_prev)
        p_par, b_par = router(h_par)

        cache = enc.allocate_inference_cache(B)
        k_prev = None
        h_steps, p_steps, b_steps = [], [], []
        for t in range(T):
            h_t, cache = enc.step(y[:, t], a_prev[:, t], cache)
            p_t, b_t, k_prev = router.step(h_t, k_prev)
            h_steps.append(h_t)
            p_steps.append(p_t)
            b_steps.append(b_t)
        h_seq = torch.stack(h_steps, dim=1)
        p_seq = torch.stack(p_steps, dim=1)
        b_seq = torch.stack(b_steps, dim=1)

    assert (h_par - h_seq).abs().max().item() < 1e-4
    assert (p_par - p_seq).abs().max().item() < 1e-4
    assert torch.equal(b_par, b_seq)


def test_preallocated_fixed_shape_ring_buffers_and_strict_reload():
    jepa = JEPA(
        encoder=torch.nn.Identity(),
        predictor=torch.nn.Identity(),
        action_embed=torch.nn.Identity(),
        level=2,
        action_queue_size=16,
        action_queue_dim=4,
        temporal_stride=2,
    )
    assert jepa.latent_action_queue.shape == (16, 4)
    assert jepa.duration_queue.shape == (16,)
    assert int(jepa.queue_len.item()) == 0
    assert jepa.get_latent_action_queue() is None

    # Push 10 valid macro-actions + durations, then 10 more to wrap around ring buffer
    jepa.train()
    acts1 = torch.randn(5, 2, 4)
    durs1 = torch.full((5, 2), 3.0)
    mask1 = torch.ones(5, 2, dtype=torch.bool)
    jepa._update_latent_action_queue(acts1, durations=durs1, valid_mask=mask1)
    assert int(jepa.queue_len.item()) == 10
    assert jepa.get_latent_action_queue().shape == (10, 4)
    assert jepa.get_duration_queue().shape == (10,)

    acts2 = torch.randn(5, 2, 4)
    durs2 = torch.full((5, 2), 5.0)
    jepa._update_latent_action_queue(acts2, durations=durs2, valid_mask=mask1)
    assert int(jepa.queue_len.item()) == 16
    assert jepa.latent_action_queue.shape == (16, 4)  # shape NEVER mutated

    # Strict checkpoint reload into a fresh JEPA instance
    fresh = JEPA(
        encoder=torch.nn.Identity(),
        predictor=torch.nn.Identity(),
        action_embed=torch.nn.Identity(),
        level=2,
        action_queue_size=16,
        action_queue_dim=4,
        temporal_stride=2,
    )
    fresh.load_state_dict(jepa.state_dict(), strict=True)
    assert torch.equal(fresh.get_latent_action_queue(), jepa.get_latent_action_queue())
    assert torch.equal(fresh.get_duration_queue(), jepa.get_duration_queue())
