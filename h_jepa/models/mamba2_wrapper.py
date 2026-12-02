"""Dual-backend Mamba-2 wrapper (mamba-ssm CUDA + weight-compatible pure-PyTorch SSD).

Guarantees:
- Identical parameter names and shapes between `PurePyTorchMamba2` and `mamba_ssm.Mamba2`
  so checkpoints transfer seamlessly across Kaggle T4 (SM 7.5), Colab L4/A100, and clusters.
- Parallel chunked SSD forward matches single-step `step()` cached inference to < 1e-4 in float32.
- Lossless cache cloning and batch expansion for parallel planner candidate rollouts.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

BackendType = Literal["auto", "cuda", "pytorch"]

try:
    from mamba_ssm import Mamba2 as _CudaMamba2  # type: ignore[import-not-found]
except Exception:
    _CudaMamba2 = None


def resolve_mamba_backend(backend: BackendType = "auto", device: torch.device | None = None) -> str:
    """Resolve `auto | cuda | pytorch` to a concrete backend (`cuda` or `pytorch`)."""
    mode = str(backend).lower()
    if mode not in ("auto", "cuda", "pytorch"):
        raise ValueError(f"Unsupported mamba_backend={backend!r}; expected 'auto', 'cuda', or 'pytorch'.")
    if mode == "pytorch":
        return "pytorch"
    cuda_ok = (
        _CudaMamba2 is not None
        and torch.cuda.is_available()
        and (device is None or device.type == "cuda")
        and torch.cuda.get_device_capability(0)[0] >= 8
    )
    if mode == "cuda":
        if not cuda_ok:
            raise RuntimeError(
                "mamba_backend='cuda' requested, but mamba_ssm.Mamba2 on Ampere+ CUDA is unavailable."
            )
        return "cuda"
    return "cuda" if cuda_ok else "pytorch"


class RMSNorm(nn.Module):
    """Standard RMSNorm in float32 for H-Net norm balancing."""

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_f = x.float()
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        return (x_f * rms).to(orig_dtype) * self.weight


def _rmsnorm_gated_functional(
    x: torch.Tensor,
    z: torch.Tensor | None,
    weight: torch.Tensor,
    eps: float = 1e-5,
    norm_before_gate: bool = False,
    group_size: int | None = None,
) -> torch.Tensor:
    """Pure-PyTorch differentiable RMSNormGated matching mamba_ssm's Triton kernel."""
    orig_dtype = x.dtype
    x_f = x.float()
    z_f = z.float() if z is not None else None

    if z_f is not None and not norm_before_gate:
        x_f = x_f * F.silu(z_f)

    d = x_f.size(-1)
    gs = int(group_size) if group_size is not None else d
    if gs < d and d % gs == 0:
        ngroups = d // gs
        xg = x_f.reshape(*x_f.shape[:-1], ngroups, gs)
        rms = torch.rsqrt(xg.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        x_norm = (xg * rms).reshape_as(x_f)
    else:
        rms = torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + float(eps))
        x_norm = x_f * rms

    out = x_norm * weight.float()
    if z_f is not None and norm_before_gate:
        out = out * F.silu(z_f)
    return out.to(orig_dtype)


def _mamba2_step_differentiable(
    mixer: nn.Module,
    hidden_states: torch.Tensor,
    conv_state: torch.Tensor,
    ssm_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Differentiable out-of-place single-step Mamba-2 recurrence for both PyTorch & CUDA mixers.

    Reads the canonical shared parameter names (`in_proj`, `conv1d`, `dt_bias`, `A_log`, `D`,
    `norm`, `out_proj`) so AdamW gradient planning on Ampere+ GPUs never hits non-differentiable
    in-place `mamba_ssm.Mamba2.step()` Triton/CUDA inference kernels.
    """
    squeeze_time = hidden_states.ndim == 2
    u = hidden_states.unsqueeze(1) if squeeze_time else hidden_states
    if u.size(1) != 1:
        raise ValueError(f"step() expects seqlen=1, got shape {tuple(hidden_states.shape)}")
    u_step = u[:, 0, :]  # (B, d_model)
    orig_dtype = u_step.dtype

    d_ssm = int(getattr(mixer, "d_ssm", mixer.d_inner))
    ngroups = int(mixer.ngroups)
    d_state = int(mixer.d_state)
    nheads = int(mixer.nheads)
    headdim = int(mixer.headdim)
    dt_limit = getattr(mixer, "dt_limit", (0.0, float("inf")))
    conv_dim = d_ssm + 2 * ngroups * d_state

    zxbcdt = mixer.in_proj(u_step)
    z, xBC, dt = torch.split(zxbcdt, [d_ssm, conv_dim, nheads], dim=-1)

    new_conv_state = torch.cat([conv_state[:, :, 1:], xBC.unsqueeze(-1)], dim=-1)
    w_conv = mixer.conv1d.weight[:, 0, :]  # (conv_dim, d_conv)
    xBC_conv = (new_conv_state * w_conv.unsqueeze(0)).sum(dim=-1)
    if mixer.conv1d.bias is not None:
        xBC_conv = xBC_conv + mixer.conv1d.bias
    xBC_conv = F.silu(xBC_conv)

    x, B_mat, C_mat = torch.split(
        xBC_conv,
        [d_ssm, ngroups * d_state, ngroups * d_state],
        dim=-1,
    )
    batch = u_step.size(0)
    x_h = x.reshape(batch, nheads, headdim).float()
    B_g = B_mat.reshape(batch, ngroups, d_state).float()
    C_g = C_mat.reshape(batch, ngroups, d_state).float()
    if nheads != ngroups:
        repeat_factor = nheads // ngroups
        B_h = B_g.repeat_interleave(repeat_factor, dim=-2)
        C_h = C_g.repeat_interleave(repeat_factor, dim=-2)
    else:
        B_h = B_g
        C_h = C_g

    dt_f = F.softplus(dt.float() + mixer.dt_bias.float())
    if dt_limit != (0.0, float("inf")):
        dt_f = dt_f.clamp(min=dt_limit[0], max=dt_limit[1])
    A = -torch.exp(mixer.A_log.float())  # (nheads,)
    dA = torch.exp(dt_f * A.unsqueeze(0))  # (B, H)
    dB = dt_f.unsqueeze(-1) * B_h  # (B, H, N)

    new_ssm_state = ssm_state.float() * dA[:, :, None, None] + x_h.unsqueeze(-1) * dB.unsqueeze(2)
    y = (new_ssm_state * C_h.unsqueeze(2)).sum(dim=-1) + x_h * mixer.D.float().view(1, nheads, 1)
    y = y.reshape(batch, d_ssm).to(orig_dtype)

    norm_mod = getattr(mixer, "norm", None)
    if norm_mod is not None:
        y = _rmsnorm_gated_functional(
            y,
            z,
            weight=norm_mod.weight,
            eps=float(getattr(norm_mod, "eps", 1e-5)),
            norm_before_gate=bool(getattr(norm_mod, "norm_before_gate", False)),
            group_size=getattr(norm_mod, "group_size", d_ssm // ngroups),
        )
    else:
        y = y * F.silu(z)

    out = mixer.out_proj(y)
    if not squeeze_time:
        out = out.unsqueeze(1)
    return out, new_conv_state, new_ssm_state


class RMSNormGatedPyTorch(nn.Module):
    """Weight-compatible pure-PyTorch equivalent of `mamba_ssm.ops.triton.layernorm_gated.RMSNorm`."""

    def __init__(
        self,
        d: int,
        eps: float = 1e-5,
        norm_before_gate: bool = False,
        group_size: int | None = None,
    ):
        super().__init__()
        self.eps = float(eps)
        self.norm_before_gate = bool(norm_before_gate)
        self.group_size = int(group_size) if group_size is not None else int(d)
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor, z: torch.Tensor | None = None) -> torch.Tensor:
        return _rmsnorm_gated_functional(
            x,
            z,
            weight=self.weight,
            eps=self.eps,
            norm_before_gate=self.norm_before_gate,
            group_size=self.group_size,
        )


def _segsum(x: torch.Tensor) -> torch.Tensor:
    """Stable segment sum for 1-semiseparable SSD decay matrix.

    Args:
        x: (..., T) log-decays (<= 0).
    Returns:
        (..., T, T) lower-triangular matrix where entry (i, j) = sum_{k=j+1}^i x_k for i >= j,
        and -inf for i < j.
    """
    T = x.size(-1)
    x_exp = x.unsqueeze(-1).expand(*x.shape, T)
    mask_strict = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=-1)
    x_exp = x_exp.masked_fill(~mask_strict, 0.0)
    x_segsum = torch.cumsum(x_exp, dim=-2)
    mask_lower = torch.tril(torch.ones(T, T, device=x.device, dtype=torch.bool), diagonal=0)
    return x_segsum.masked_fill(~mask_lower, -torch.inf)


def ssd_chunk_scan_pytorch(
    X: torch.Tensor,
    dt: torch.Tensor,
    A: torch.Tensor,
    B: torch.Tensor,
    C: torch.Tensor,
    chunk_size: int = 64,
    initial_states: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure-PyTorch chunked Structured State Space Duality (SSD) scan in float32.

    Matches `mamba_ssm.ops.triton.ssd_combined.mamba_chunk_scan_combined` and exact
    recurrent step-by-step updates:
        h_t = exp(dt_t * A) * h_{t-1} + dt_t * B_t * X_t
        y_t = sum_n h_{t, n} * C_{t, n}

    Args:
        X: (batch, seqlen, nheads, headdim)
        dt: (batch, seqlen, nheads) positive step sizes
        A: (nheads,) negative decay rates
        B: (batch, seqlen, nheads, d_state)
        C: (batch, seqlen, nheads, d_state)
        chunk_size: SSD chunk block size (padded internally if seqlen % chunk_size != 0)
        initial_states: Optional (batch, nheads, headdim, d_state)

    Returns:
        Y: (batch, seqlen, nheads, headdim) in float32
        final_state: (batch, nheads, headdim, d_state) in float32
    """
    batch, seqlen, nheads, headdim = X.shape
    d_state = B.size(-1)
    orig_seqlen = seqlen

    # Use single chunk whenever seqlen <= chunk_size (common for T_1 <= 32).
    eff_chunk = min(int(chunk_size), max(1, seqlen))
    pad_len = (eff_chunk - (seqlen % eff_chunk)) % eff_chunk

    X_f = (X.float() * dt.float().unsqueeze(-1))  # (B, L, H, P)
    dA = dt.float() * A.float().view(1, 1, nheads)  # (B, L, H)
    B_f = B.float()
    C_f = C.float()

    if pad_len > 0:
        X_f = F.pad(X_f, (0, 0, 0, 0, 0, pad_len))
        dA = F.pad(dA, (0, 0, 0, pad_len))
        B_f = F.pad(B_f, (0, 0, 0, 0, 0, pad_len))
        C_f = F.pad(C_f, (0, 0, 0, 0, 0, pad_len))
        seqlen = orig_seqlen + pad_len

    n_chunks = seqlen // eff_chunk
    X_c = X_f.reshape(batch, n_chunks, eff_chunk, nheads, headdim)
    dA_c = dA.reshape(batch, n_chunks, eff_chunk, nheads).permute(0, 3, 1, 2)  # (B, H, C, L)
    B_c = B_f.reshape(batch, n_chunks, eff_chunk, nheads, d_state)
    C_c = C_f.reshape(batch, n_chunks, eff_chunk, nheads, d_state)

    A_cumsum = torch.cumsum(dA_c, dim=-1)  # (B, H, C, L)

    # 1. Intra-chunk (diagonal block) outputs
    L_mat = torch.exp(_segsum(dA_c))  # (B, H, C, L, L)
    Y_diag = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", C_c, B_c, L_mat, X_c)

    # 2. Compute per-chunk final states (assuming zero initial state per chunk)
    decay_states = torch.exp(A_cumsum[..., -1:] - A_cumsum)  # (B, H, C, L)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", B_c, decay_states, X_c)

    # 3. Inter-chunk state recurrence
    if initial_states is None:
        init_s = torch.zeros(batch, nheads, headdim, d_state, device=X.device, dtype=torch.float32)
    else:
        init_s = initial_states.float()

    # Handle exact final state at orig_seqlen (before padding)
    if n_chunks == 1:
        prev_states = init_s.unsqueeze(1)  # (B, 1, H, P, N)
        # Final state at orig_seqlen - 1
        end_idx = orig_seqlen - 1
        dA_valid = dA_c[:, :, 0, :orig_seqlen]  # (B, H, L_valid)
        A_valid_cs = torch.cumsum(dA_valid, dim=-1)
        decay_init = torch.exp(A_valid_cs[:, :, -1])  # (B, H)
        decay_tok = torch.exp(A_valid_cs[:, :, -1:] - A_valid_cs)  # (B, H, L_valid)
        final_state = (
            init_s * decay_init[:, :, None, None]
            + torch.einsum(
                "blhn,bhl,blhp->bhpn",
                B_c[:, 0, :orig_seqlen],
                decay_tok,
                X_c[:, 0, :orig_seqlen],
            )
        )
    else:
        # Pad initial state at chunk index 0 and run inter-chunk SSD across chunks
        states_all = torch.cat([init_s.unsqueeze(1), states], dim=1)  # (B, C+1, H, P, N)
        chunk_decays = F.pad(A_cumsum[:, :, :, -1], (1, 0))  # (B, H, C+1)
        decay_chunk = torch.exp(_segsum(chunk_decays))  # (B, H, C+1, C+1)
        new_states = torch.einsum("bhzc,bchpn->bzhpn", decay_chunk, states_all)
        prev_states = new_states[:, :-1]  # (B, C, H, P, N)

        if pad_len == 0:
            final_state = new_states[:, -1]
        else:
            # Recompute final state up to the last valid token in the final chunk
            valid_in_last = orig_seqlen - (n_chunks - 1) * eff_chunk
            dA_last = dA_c[:, :, -1, :valid_in_last]
            A_last_cs = torch.cumsum(dA_last, dim=-1)
            decay_init = torch.exp(A_last_cs[:, :, -1])
            decay_tok = torch.exp(A_last_cs[:, :, -1:] - A_last_cs)
            final_state = (
                prev_states[:, -1] * decay_init[:, :, None, None]
                + torch.einsum(
                    "blhn,bhl,blhp->bhpn",
                    B_c[:, -1, :valid_in_last],
                    decay_tok,
                    X_c[:, -1, :valid_in_last],
                )
            )

    # 4. State-to-output conversion (off-diagonal blocks)
    state_decay_out = torch.exp(A_cumsum)  # (B, H, C, L)
    Y_off = torch.einsum("bclhn,bchpn,bhcl->bclhp", C_c, prev_states, state_decay_out)

    Y = (Y_diag + Y_off).reshape(batch, seqlen, nheads, headdim)
    if pad_len > 0:
        Y = Y[:, :orig_seqlen]
    return Y, final_state


class PurePyTorchMamba2(nn.Module):
    """Weight-compatible pure-PyTorch Mamba-2 block (exact state_dict parity with mamba_ssm.Mamba2)."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        ngroups: int = 1,
        A_init_range: tuple[float, float] = (1.0, 16.0),
        dt_min: float = 0.001,
        dt_max: float = 0.1,
        dt_init_floor: float = 1e-4,
        dt_limit: tuple[float, float] = (0.0, float("inf")),
        bias: bool = False,
        conv_bias: bool = True,
        chunk_size: int = 64,
        rmsnorm: bool = True,
        norm_before_gate: bool = False,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.d_state = int(d_state)
        self.d_conv = int(d_conv)
        self.expand = int(expand)
        self.d_inner = self.expand * self.d_model
        self.d_ssm = self.d_inner
        self.headdim = int(headdim)
        self.ngroups = int(ngroups)
        if self.d_ssm % self.headdim != 0:
            raise ValueError(
                f"d_inner={self.d_ssm} must be divisible by headdim={self.headdim}"
            )
        self.nheads = self.d_ssm // self.headdim
        if self.nheads % self.ngroups != 0:
            raise ValueError(
                f"nheads={self.nheads} must be divisible by ngroups={self.ngroups}"
            )
        self.dt_limit = dt_limit
        self.chunk_size = int(chunk_size)
        self.rmsnorm = bool(rmsnorm)
        self.norm_before_gate = bool(norm_before_gate)

        # Projection order matches mamba_ssm.Mamba2 exactly: [z, x, B, C, dt]
        d_in_proj = 2 * self.d_inner + 2 * self.ngroups * self.d_state + self.nheads
        self.in_proj = nn.Linear(self.d_model, d_in_proj, bias=bias)

        conv_dim = self.d_ssm + 2 * self.ngroups * self.d_state
        self.conv1d = nn.Conv1d(
            in_channels=conv_dim,
            out_channels=conv_dim,
            bias=conv_bias,
            kernel_size=self.d_conv,
            groups=conv_dim,
            padding=self.d_conv - 1,
        )

        # Initialize dt_bias via inverse softplus of log-uniform [dt_min, dt_max]
        dt = torch.exp(
            torch.rand(self.nheads) * (math.log(dt_max) - math.log(dt_min)) + math.log(dt_min)
        ).clamp(min=dt_init_floor)
        inv_dt = dt + torch.log(-torch.expm1(-dt))
        self.dt_bias = nn.Parameter(inv_dt)

        A = torch.empty(self.nheads, dtype=torch.float32).uniform_(*A_init_range)
        self.A_log = nn.Parameter(torch.log(A))
        self.D = nn.Parameter(torch.ones(self.nheads))

        if self.rmsnorm:
            self.norm = RMSNormGatedPyTorch(
                self.d_ssm,
                eps=1e-5,
                norm_before_gate=self.norm_before_gate,
                group_size=self.d_ssm // self.ngroups,
            )
        else:
            self.norm = None

        self.out_proj = nn.Linear(self.d_inner, self.d_model, bias=bias)

    def allocate_inference_cache(
        self, batch_size: int, max_seqlen: int = 1, dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device = self.out_proj.weight.device
        conv_dtype = self.conv1d.weight.dtype if dtype is None else dtype
        conv_dim = self.d_ssm + 2 * self.ngroups * self.d_state
        conv_state = torch.zeros(
            batch_size, conv_dim, self.d_conv, device=device, dtype=conv_dtype
        )
        ssm_state = torch.zeros(
            batch_size, self.nheads, self.headdim, self.d_state, device=device, dtype=torch.float32
        )
        return conv_state, ssm_state

    def _expand_groups(self, t: torch.Tensor) -> torch.Tensor:
        # t: (..., ngroups, d_state) -> (..., nheads, d_state)
        if self.nheads == self.ngroups:
            return t
        repeat_factor = self.nheads // self.ngroups
        return t.repeat_interleave(repeat_factor, dim=-2)

    def forward(
        self,
        u: torch.Tensor,
        conv_state: torch.Tensor | None = None,
        ssm_state: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            u: (B, L, d_model)
        Returns:
            out: (B, L, d_model)
        """
        batch, seqlen, _ = u.shape
        orig_dtype = u.dtype

        zxbcdt = self.in_proj(u)
        conv_dim = self.d_ssm + 2 * self.ngroups * self.d_state
        z, xBC, dt = torch.split(zxbcdt, [self.d_ssm, conv_dim, self.nheads], dim=-1)

        if conv_state is not None:
            xBC_t = xBC.transpose(1, 2)
            conv_state.copy_(F.pad(xBC_t, (self.d_conv - xBC_t.shape[-1], 0)).to(conv_state.dtype))

        xBC_conv = F.silu(self.conv1d(xBC.transpose(1, 2))[..., :seqlen].transpose(1, 2))
        x, B_mat, C_mat = torch.split(
            xBC_conv,
            [self.d_ssm, self.ngroups * self.d_state, self.ngroups * self.d_state],
            dim=-1,
        )

        x = x.reshape(batch, seqlen, self.nheads, self.headdim)
        B_mat = self._expand_groups(B_mat.reshape(batch, seqlen, self.ngroups, self.d_state))
        C_mat = self._expand_groups(C_mat.reshape(batch, seqlen, self.ngroups, self.d_state))

        dt_f = F.softplus(dt.float() + self.dt_bias.float())
        if self.dt_limit != (0.0, float("inf")):
            dt_f = dt_f.clamp(min=self.dt_limit[0], max=self.dt_limit[1])
        A = -torch.exp(self.A_log.float())

        y, final_state = ssd_chunk_scan_pytorch(
            x, dt_f, A, B_mat, C_mat, chunk_size=self.chunk_size, initial_states=ssm_state
        )
        if ssm_state is not None:
            ssm_state.copy_(final_state)

        y = y + x.float() * self.D.float().view(1, 1, self.nheads, 1)
        y = y.reshape(batch, seqlen, self.d_ssm).to(orig_dtype)

        if self.norm is not None:
            y = self.norm(y, z)
        else:
            y = y * F.silu(z)

        return self.out_proj(y)

    def step(
        self,
        hidden_states: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step recurrent Mamba-2 update (differentiable, out-of-place state updates)."""
        return _mamba2_step_differentiable(self, hidden_states, conv_state, ssm_state)


@dataclass
class Mamba2Cache:
    """Persistent multi-layer Mamba-2 inference cache supporting lossless cloning & expansion."""

    conv_states: list[torch.Tensor]
    ssm_states: list[torch.Tensor]

    def clone(self) -> Mamba2Cache:
        return Mamba2Cache(
            conv_states=[c.clone() for c in self.conv_states],
            ssm_states=[s.clone() for s in self.ssm_states],
        )

    def detach_clone(self) -> Mamba2Cache:
        return Mamba2Cache(
            conv_states=[c.detach().clone() for c in self.conv_states],
            ssm_states=[s.detach().clone() for s in self.ssm_states],
        )

    def expand_batch(self, repeats: int) -> Mamba2Cache:
        """Repeat each batch element `repeats` times for parallel candidate rollouts."""
        return Mamba2Cache(
            conv_states=[c.repeat_interleave(repeats, dim=0) for c in self.conv_states],
            ssm_states=[s.repeat_interleave(repeats, dim=0) for s in self.ssm_states],
        )


class Mamba2Block(nn.Module):
    """Pre-RMSNorm residual Mamba-2 layer with dual backend (`cuda` or `pytorch`)."""

    def __init__(
        self,
        d_model: int,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        ngroups: int = 1,
        chunk_size: int = 64,
        backend: BackendType = "auto",
    ):
        super().__init__()
        self.norm = RMSNorm(d_model)
        self.backend_name = resolve_mamba_backend(backend)
        if self.backend_name == "cuda":
            self.mixer = _CudaMamba2(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                headdim=headdim,
                ngroups=ngroups,
                chunk_size=chunk_size,
                rmsnorm=True,
                norm_before_gate=False,
            )
        else:
            self.mixer = PurePyTorchMamba2(
                d_model=d_model,
                d_state=d_state,
                d_conv=d_conv,
                expand=expand,
                headdim=headdim,
                ngroups=ngroups,
                chunk_size=chunk_size,
                rmsnorm=True,
                norm_before_gate=False,
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.mixer(self.norm(x))

    def allocate_inference_cache(
        self, batch_size: int, dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.mixer.allocate_inference_cache(batch_size, max_seqlen=1, dtype=dtype)

    def step(
        self,
        x_t: torch.Tensor,
        conv_state: torch.Tensor,
        ssm_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        h = self.norm(x_t)
        needs_grad = torch.is_grad_enabled() and (
            h.requires_grad or conv_state.requires_grad or ssm_state.requires_grad
        )
        if self.backend_name == "cuda" and not needs_grad:
            # mamba_ssm.Mamba2.step updates conv_state/ssm_state in-place; clone first for safety
            c_in = conv_state.clone()
            s_in = ssm_state.clone()
            squeeze_time = h.ndim == 2
            h_in = h.unsqueeze(1) if squeeze_time else h
            out, c_out, s_out = self.mixer.step(h_in, c_in, s_in)
            if squeeze_time:
                out = out[:, 0, :]
            return x_t + out, c_out, s_out
        out, c_out, s_out = _mamba2_step_differentiable(self.mixer, h, conv_state, ssm_state)
        return x_t + out, c_out, s_out


class Mamba2Stack(nn.Module):
    """Multi-layer causal Mamba-2 stack with pre-RMSNorm residuals and final RMSNorm."""

    def __init__(
        self,
        d_model: int,
        num_layers: int = 2,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        ngroups: int = 1,
        chunk_size: int = 64,
        backend: BackendType = "auto",
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.num_layers = int(num_layers)
        self.layers = nn.ModuleList(
            [
                Mamba2Block(
                    d_model=d_model,
                    d_state=d_state,
                    d_conv=d_conv,
                    expand=expand,
                    headdim=headdim,
                    ngroups=ngroups,
                    chunk_size=chunk_size,
                    backend=backend,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)

    @property
    def backend_name(self) -> str:
        return self.layers[0].backend_name if self.layers else "pytorch"

    def allocate_inference_cache(
        self, batch_size: int, dtype: torch.dtype | None = None
    ) -> Mamba2Cache:
        conv_states, ssm_states = [], []
        for layer in self.layers:
            c, s = layer.allocate_inference_cache(batch_size, dtype=dtype)
            conv_states.append(c)
            ssm_states.append(s)
        return Mamba2Cache(conv_states=conv_states, ssm_states=ssm_states)

    def forward(
        self,
        x: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            x: (B, L, d_model)
            valid_mask: Optional boolean mask (B, L); padded positions are zeroed before entering
                the causal stack so right-aligned padding never perturbs valid prefixes.
        """
        if valid_mask is not None:
            x = x * valid_mask.to(dtype=x.dtype).unsqueeze(-1)
        h = x
        for layer in self.layers:
            h = layer(h)
        h = self.final_norm(h)
        if valid_mask is not None:
            h = h * valid_mask.to(dtype=h.dtype).unsqueeze(-1)
        return h

    def step(
        self,
        x_t: torch.Tensor,
        cache: Mamba2Cache,
    ) -> tuple[torch.Tensor, Mamba2Cache]:
        """Single-step recurrent forward through all layers + final RMSNorm."""
        h = x_t
        new_conv, new_ssm = [], []
        for layer, c_state, s_state in zip(self.layers, cache.conv_states, cache.ssm_states):
            h, c_next, s_next = layer.step(h, c_state, s_state)
            new_conv.append(c_next)
            new_ssm.append(s_next)
        return self.final_norm(h), Mamba2Cache(conv_states=new_conv, ssm_states=new_ssm)
