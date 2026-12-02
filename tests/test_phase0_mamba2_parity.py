"""Phase 0 Exit Criterion: Dual-backend Mamba-2 parallel-vs-step & causality parity."""

from __future__ import annotations

import pytest
import torch

from models.mamba2_wrapper import (
    Mamba2Stack,
    PurePyTorchMamba2,
    _CudaMamba2,
    resolve_mamba_backend,
)


@pytest.mark.parametrize("seqlen,chunk_size", [(24, 64), (50, 16), (32, 32)])
def test_mamba2_stack_parallel_vs_step_parity(seqlen: int, chunk_size: int):
    torch.manual_seed(42)
    B, D = 3, 192
    stack = Mamba2Stack(
        d_model=D,
        num_layers=2,
        d_state=64,
        d_conv=4,
        expand=2,
        headdim=64,
        ngroups=1,
        chunk_size=chunk_size,
        backend="pytorch",
    ).eval()

    x = torch.randn(B, seqlen, D)
    with torch.no_grad():
        y_par = stack(x)

        cache = stack.allocate_inference_cache(B, dtype=x.dtype)
        outs = []
        for t in range(seqlen):
            y_t, cache = stack.step(x[:, t], cache)
            outs.append(y_t)
        y_step = torch.stack(outs, dim=1)

    max_diff = (y_par - y_step).abs().max().item()
    assert max_diff < 1e-4, f"Parallel vs step max_diff={max_diff:.6e} >= 1e-4"


def test_mamba2_strict_causality_and_cache_cloning():
    torch.manual_seed(7)
    B, L, D = 2, 16, 192
    stack = Mamba2Stack(d_model=D, num_layers=2, d_state=64, headdim=64, backend="pytorch").eval()

    x1 = torch.randn(B, L, D)
    x2 = x1.clone()
    t_cut = 7
    x2[:, t_cut + 1 :] += 5.0

    y1 = stack(x1)
    y2 = stack(x2)
    assert torch.equal(y1[:, : t_cut + 1], y2[:, : t_cut + 1])

    # Verify cache cloning + batch expansion supports differentiable rollout
    cache = stack.allocate_inference_cache(B)
    for t in range(4):
        _, cache = stack.step(x1[:, t], cache)
    snap = cache.detach_clone()
    cand_cache = snap.expand_batch(3)
    cand_in = torch.randn(B * 3, D, requires_grad=True)
    cand_out, _ = stack.step(cand_in, cand_cache)
    cand_out.sum().backward()
    assert cand_in.grad is not None and torch.isfinite(cand_in.grad).all()


def test_mamba2_canonical_state_dict_keys():
    m = PurePyTorchMamba2(d_model=192, d_state=64, d_conv=4, expand=2, headdim=64, ngroups=1)
    expected_keys = {
        "in_proj.weight",
        "conv1d.weight",
        "conv1d.bias",
        "dt_bias",
        "A_log",
        "D",
        "norm.weight",
        "out_proj.weight",
    }
    assert set(m.state_dict().keys()) == expected_keys


def test_mamba2_cuda_vs_pytorch_parity_if_available():
    if _CudaMamba2 is None or not torch.cuda.is_available() or torch.cuda.get_device_capability(0)[0] < 8:
        pytest.skip("Ampere+ CUDA + mamba_ssm not available in this environment")
    assert resolve_mamba_backend("auto") == "cuda"
    torch.manual_seed(0)
    m_pt = PurePyTorchMamba2(d_model=192, d_state=64, d_conv=4, expand=2, headdim=64).cuda().eval()
    m_cu = _CudaMamba2(d_model=192, d_state=64, d_conv=4, expand=2, headdim=64).cuda().eval()
    m_cu.load_state_dict(m_pt.state_dict(), strict=True)
    x = torch.randn(2, 32, 192, device="cuda")
    with torch.no_grad():
        diff = (m_pt(x) - m_cu(x)).abs().max().item()
    assert diff < 1e-4, f"CUDA vs PyTorch Mamba2 max_diff={diff:.6e}"


def test_mamba2_differentiable_step_helper_works_under_grad():
    from models.mamba2_wrapper import Mamba2Block, _mamba2_step_differentiable

    torch.manual_seed(19)
    block = Mamba2Block(d_model=192, d_state=64, headdim=64, backend="pytorch").eval()
    c, s = block.allocate_inference_cache(2)
    x = torch.randn(2, 192, requires_grad=True)
    out_blk, c1, s1 = block.step(x, c, s)
    out_raw, c2, s2 = _mamba2_step_differentiable(block.mixer, block.norm(x), c, s)
    assert torch.allclose(out_blk, x + out_raw, atol=1e-6)
    assert torch.allclose(c1, c2, atol=1e-6)
    assert torch.allclose(s1, s2, atol=1e-6)
    out_blk.sum().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0
