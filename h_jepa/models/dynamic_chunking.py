"""NadiJEPA Dynamic Chunking modules (Pass 1 bottom-up chunking & Pass 2 dechunking).

Implements H-Net's end-to-end Dynamic Chunking adapted to rectangular padded batches
with boolean masks and native PyTorch SDPA (zero jagged cu_seqlens / varlen kernels).
"""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
import logging
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba2_wrapper import BackendType, Mamba2Cache, Mamba2Stack, RMSNorm

logger = logging.getLogger(__name__)


def shift_prev_actions(actions: torch.Tensor, seq_len: int) -> torch.Tensor:
    """Shift transition actions a_{0:T-2} so index t holds a_{t-1} with a_{-1} = 0.

    Args:
        actions: (B, T_act, d_a) where T_act >= seq_len - 1 (may equal seq_len or seq_len - 1).
        seq_len: Target state sequence length T.
    Returns:
        a_prev: (B, T, d_a) with a_prev[:, 0] == 0 and a_prev[:, t] == actions[:, t - 1] for t >= 1.
    """
    B, _, d_a = actions.shape
    zeros = actions.new_zeros((B, 1, d_a))
    if seq_len <= 1:
        return zeros[:, :seq_len]
    return torch.cat([zeros, actions[:, : seq_len - 1]], dim=1)


def sinusoidal_pos_encoding(rel_pos: torch.Tensor, dim: int, base: float = 10000.0) -> torch.Tensor:
    """Parameter-free sinusoidal intra-chunk positional encoding for unbounded rel_pos >= 0.

    Args:
        rel_pos: Integer tensor of shape (B, L).
        dim: Output feature dimension (even).
    Returns:
        pe: Float32 tensor of shape (B, L, dim).
    """
    half = dim // 2
    device = rel_pos.device
    inv_freq = torch.exp(
        -math.log(base) * torch.arange(0, half, device=device, dtype=torch.float32) / max(1, half)
    )  # (half,)
    angles = rel_pos.float().unsqueeze(-1) * inv_freq.view(1, 1, half)  # (B, L, half)
    pe = torch.cat([angles.sin(), angles.cos()], dim=-1)
    if pe.size(-1) < dim:
        pe = F.pad(pe, (0, dim - pe.size(-1)))
    return pe


class OuterMambaEncoder(nn.Module):
    """2-layer causal Mamba-2 outer encoder E_hnet^(l) with RMSNorm-balanced detached inputs."""

    def __init__(
        self,
        d_model: int,
        action_dim_prev: int,
        num_layers: int = 2,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        ngroups: int = 1,
        chunk_size: int = 64,
        mamba_backend: BackendType = "auto",
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.action_dim_prev = int(action_dim_prev)
        self.state_norm = RMSNorm(self.d_model)
        self.action_norm = RMSNorm(self.action_dim_prev)
        self.in_proj = nn.Linear(self.d_model + self.action_dim_prev, self.d_model)
        self.mamba = Mamba2Stack(
            d_model=self.d_model,
            num_layers=num_layers,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            headdim=headdim,
            ngroups=ngroups,
            chunk_size=chunk_size,
            backend=mamba_backend,
        )

    def _fuse_input(self, y: torch.Tensor, a_prev: torch.Tensor) -> torch.Tensor:
        # Stop-gradient on y and a_prev prevents routing losses from distorting E^(l) or A^(l-1).
        y_n = self.state_norm(y.detach())
        a_n = self.action_norm(a_prev.detach())
        return self.in_proj(torch.cat([y_n, a_n], dim=-1))

    def allocate_inference_cache(
        self, batch_size: int, dtype: torch.dtype | None = None
    ) -> Mamba2Cache:
        return self.mamba.allocate_inference_cache(batch_size, dtype=dtype)

    def forward(
        self,
        y: torch.Tensor,
        a_prev: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Args:
            y: (B, T, d_model) pointwise slow states Y^(l) = E^(l)(Z^(l-1)).
            a_prev: (B, T, action_dim_prev) shifted previous actions (a_{-1} = 0).
            valid_mask: Optional boolean mask (B, T).
        Returns:
            H: (B, T, d_model) contextual chunk representations.
        """
        x_enc = self._fuse_input(y, a_prev)
        return self.mamba(x_enc, valid_mask=valid_mask)

    def step(
        self,
        y_t: torch.Tensor,
        a_prev_t: torch.Tensor,
        cache: Mamba2Cache,
    ) -> tuple[torch.Tensor, Mamba2Cache]:
        """Single-step online update matching parallel forward."""
        x_t = self._fuse_input(y_t, a_prev_t)
        return self.mamba.step(x_t, cache)


@dataclass
class RouterOutput:
    """Detailed float32 outputs from CosineRouter / MomentumSurpriseRouter."""

    s_cos: torch.Tensor      # (B, T) routing score in [0, 1] (cosine change or momentum surprise)
    p_ratio: torch.Tensor    # (B, T) probability for L_ratio G_l
    p_smooth: torch.Tensor   # (B, T) gentle probability for EMA & STE (p_smooth[:, 0] == 1)
    b: torch.Tensor          # (B, T) bool discrete boundaries (b[:, 0] = vm[:, 0])
    tau: torch.Tensor        # scalar float32 threshold actually used
    aux_loss: torch.Tensor | None = None  # optional router self-supervised loss (e.g. momentum MSE)


def apply_causal_min_dt(
    b_raw: torch.Tensor,
    valid_mask: torch.Tensor,
    min_dt: int = 1,
) -> torch.Tensor:
    """Apply strictly causal refractory cooldown so consecutive boundaries are separated by >= min_dt."""
    vm = valid_mask.to(device=b_raw.device, dtype=torch.bool)
    b_bool = b_raw.to(dtype=torch.bool) & vm
    if b_bool.size(1) == 0:
        return b_bool
    if int(min_dt) <= 1 or b_bool.size(1) <= 1:
        out = b_bool.clone()
        out[:, 0] = vm[:, 0]
        return out

    B, T = b_bool.shape
    min_gap = int(min_dt)
    out = torch.zeros_like(b_bool)
    out[:, 0] = vm[:, 0]
    since_last = torch.zeros(B, device=b_bool.device, dtype=torch.long)
    zeros = torch.zeros_like(since_last)
    for t in range(1, T):
        since_last = since_last + 1
        fire = b_bool[:, t] & (since_last >= min_gap)
        out[:, t] = fire
        since_last = torch.where(fire, zeros, since_last)
    return out


@torch.no_grad()
def measure_post_debounce_rate(
    s_score: torch.Tensor,
    valid_mask: torch.Tensor,
    tau: float | torch.Tensor,
    min_chunk_dt: int = 1,
) -> float:
    """Measure empirical post-debounce boundary rate over `t >= min_chunk_dt` (fallback `t >= 1`).

    On finite-T clips (e.g. T=16), `b[:, 0]` is forced True and deterministically blocks
    `t = 1..min_chunk_dt-1` under causal debouncing. Excluding those deterministic cooldown slots
    yields an unbiased estimate of the active post-debounce firing rate.
    """
    if s_score.ndim != 2 or s_score.size(0) == 0 or s_score.size(1) <= 1:
        return 0.0
    s_f = s_score.detach().float()
    vm_b = valid_mask.detach().to(device=s_f.device, dtype=torch.bool)
    min_dt = max(1, int(min_chunk_dt))
    tau_f = float(tau.item()) if torch.is_tensor(tau) else float(tau)
    b = apply_causal_min_dt((s_f >= tau_f) & vm_b, vm_b, min_dt=min_dt)

    T = s_f.size(1)
    start_t = min_dt if T > min_dt else 1
    win_vm = vm_b[:, start_t:]
    denom = float(win_vm.sum().item())
    if denom <= 0.0 and start_t > 1:
        start_t = 1
        win_vm = vm_b[:, 1:]
        denom = float(win_vm.sum().item())
    if denom <= 0.0:
        return 0.0
    return float((b[:, start_t:] & win_vm).sum().item()) / denom


@torch.no_grad()
def solve_post_debounce_tau(
    s_score: torch.Tensor,
    valid_mask: torch.Tensor,
    target_rate: float,
    min_chunk_dt: int = 1,
    clamp_range: tuple[float, float] = (0.01, 0.90),
    num_iters: int = 16,
    fallback_tau: float | None = None,
) -> float:
    """Solve for threshold `tau` achieving post-debounce empirical firing rate `target_rate`.

    Short-circuits to exact `torch.quantile(1 - target_rate)` when `min_chunk_dt <= 1`.
    For `min_chunk_dt > 1`, runs `num_iters` steps of monotonic bisection over `clamp_range`
    using `measure_post_debounce_rate` (`t >= min_chunk_dt`).
    """
    lo, hi = float(clamp_range[0]), float(clamp_range[1])
    if lo > hi:
        raise ValueError(f"Invalid clamp_range={clamp_range}: low must be <= high")
    fb_raw = 0.5 * (lo + hi) if fallback_tau is None else float(fallback_tau)
    fb = float(min(hi, max(lo, fb_raw)))

    if s_score.ndim != 2 or s_score.size(0) == 0 or s_score.size(1) <= 1:
        return fb

    s_f = s_score.detach().float()
    vm_b = valid_mask.detach().to(device=s_f.device, dtype=torch.bool)
    min_dt = max(1, int(min_chunk_dt))

    if min_dt <= 1:
        valid_s = s_f[:, 1:][vm_b[:, 1:]]
        if valid_s.numel() == 0:
            return fb
        rate_c = float(min(1.0 - 1e-6, max(1e-6, float(target_rate))))
        tau_raw = float(torch.quantile(valid_s, 1.0 - rate_c).item())
        return float(min(hi, max(lo, tau_raw)))

    T = s_f.size(1)
    start_t = min_dt if T > min_dt else 1
    win_vm = vm_b[:, start_t:]
    denom_t = win_vm.sum()
    if int(denom_t.item()) <= 0 and start_t > 1:
        start_t = 1
        win_vm = vm_b[:, 1:]
        denom_t = win_vm.sum()
    if int(denom_t.item()) <= 0:
        return fb

    max_rate = max(1e-4, (1.0 / float(min_dt)) - 1e-3)
    target_f = float(min(max_rate, max(1e-4, float(target_rate))))
    denom_f = denom_t.float()
    target_t = s_f.new_tensor(target_f)
    lo_t = s_f.new_tensor(lo)
    hi_t = s_f.new_tensor(hi)
    for _ in range(int(num_iters)):
        mid_t = 0.5 * (lo_t + hi_t)
        b_mid = apply_causal_min_dt((s_f >= mid_t) & vm_b, vm_b, min_dt=min_dt)
        rate_t = (b_mid[:, start_t:] & win_vm).sum().float() / denom_f
        too_high = rate_t > target_t
        lo_t = torch.where(too_high, mid_t, lo_t)
        hi_t = torch.where(too_high, hi_t, mid_t)
    tau_out = float((0.5 * (lo_t + hi_t)).item())
    return float(min(hi, max(lo, tau_out)))


@torch.no_grad()
def _pad_and_gather_2d_scores(
    s_score: torch.Tensor,
    valid_mask: torch.Tensor,
    device: torch.device,
    *,
    rank0_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pad variable-shape 2D `(B, T)` scores + masks and all_gather across DDP ranks safely."""
    s_dev = s_score.detach().to(device=device, dtype=torch.float32)
    vm_dev = valid_mask.detach().to(device=device, dtype=torch.bool)
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return s_dev, vm_dev

    world_size = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()
    b_local = int(s_dev.size(0)) if s_dev.ndim == 2 else 0
    t_local = int(s_dev.size(1)) if s_dev.ndim == 2 else 0
    shape_t = torch.tensor([b_local, t_local], device=device, dtype=torch.long)
    torch.distributed.all_reduce(shape_t, op=torch.distributed.ReduceOp.MAX)
    b_max, t_max = int(shape_t[0].item()), int(shape_t[1].item())
    if b_max == 0 or t_max == 0:
        return (
            torch.empty((0, 0), device=device, dtype=torch.float32),
            torch.empty((0, 0), device=device, dtype=torch.bool),
        )

    s_pad = torch.zeros((b_max, t_max), device=device, dtype=torch.float32)
    vm_pad = torch.zeros((b_max, t_max), device=device, dtype=torch.bool)
    if b_local > 0 and t_local > 0:
        s_pad[:b_local, :t_local] = s_dev
        vm_pad[:b_local, :t_local] = vm_dev

    s_list = [torch.empty_like(s_pad) for _ in range(world_size)]
    vm_list = [torch.empty_like(vm_pad) for _ in range(world_size)]
    torch.distributed.all_gather(s_list, s_pad)
    torch.distributed.all_gather(vm_list, vm_pad)
    if rank0_only and rank != 0:
        return (
            torch.empty((0, 0), device=device, dtype=torch.float32),
            torch.empty((0, 0), device=device, dtype=torch.bool),
        )
    return torch.cat(s_list, dim=0), torch.cat(vm_list, dim=0)


@torch.no_grad()
def _stack_cached_2d_scores(
    cached_batches: list[dict[str, torch.Tensor | None]],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack variable-length `(B, T)` cached Pass-1 `s_cos` and `vm_prev` into a padded 2D tensor."""
    pairs = [
        (cb["s_cos"], cb["vm_prev"])
        for cb in cached_batches
        if cb.get("s_cos") is not None
        and cb.get("vm_prev") is not None
        and cb["s_cos"].size(0) > 0
        and cb["s_cos"].size(1) > 0
    ]
    if not pairs:
        return (
            torch.empty((0, 0), device=device, dtype=torch.float32),
            torch.empty((0, 0), device=device, dtype=torch.bool),
        )
    t_max = max(int(s.size(1)) for s, _ in pairs)
    b_total = sum(int(s.size(0)) for s, _ in pairs)
    s_out = torch.zeros((b_total, t_max), device=device, dtype=torch.float32)
    vm_out = torch.zeros((b_total, t_max), device=device, dtype=torch.bool)
    row = 0
    for s_b, vm_b in pairs:
        b_sz, t_sz = int(s_b.size(0)), int(s_b.size(1))
        s_out[row : row + b_sz, :t_sz] = s_b.to(device=device, dtype=torch.float32)
        vm_out[row : row + b_sz, :t_sz] = vm_b.to(device=device, dtype=torch.bool)
        row += b_sz
    return s_out, vm_out


def router_forward_detailed(
    router: nn.Module,
    h: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    *,
    y_target: torch.Tensor | None = None,
    tau_override: float | torch.Tensor | None = None,
) -> RouterOutput:
    """Dispatch forward_detailed cleanly for both v3 MomentumSurpriseRouter and legacy CosineRouter."""
    if getattr(router, "router_type", "cosine") == "momentum_surprise":
        return router.forward_detailed(
            h, valid_mask=valid_mask, tau_override=tau_override, y_target=y_target
        )
    return router.forward_detailed(h, valid_mask=valid_mask, tau_override=tau_override)


def router_step(
    router: nn.Module,
    h_t: torch.Tensor,
    prev_state,
    *,
    y_t: torch.Tensor | None = None,
    tau_override: float | torch.Tensor | None = None,
    return_details: bool = False,
):
    """Dispatch single-step online routing cleanly for v3 MomentumSurpriseRouter and legacy CosineRouter."""
    if getattr(router, "router_type", "cosine") == "momentum_surprise":
        return router.step(
            h_t,
            prev_state,
            y_t=y_t,
            tau_override=tau_override,
            return_details=return_details,
        )
    return router.step(
        h_t,
        prev_state,
        tau_override=tau_override,
        return_details=return_details,
    )


class CosineRouter(nn.Module):
    """Calibrated split-temperature H-Net cosine dissimilarity router operating in float32."""

    def __init__(
        self,
        d_model: int,
        eps: float = 1e-6,
        use_split_temp_sigmoid: bool = True,
        t_ratio: float = 0.10,
        t_smooth: float = 0.25,
        ratio_prob_mode: str = "piecewise_linear",
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.eps = float(eps)
        self.use_split_temp_sigmoid = bool(use_split_temp_sigmoid)
        self.t_ratio = float(t_ratio)
        self.t_smooth = float(t_smooth)
        if self.t_ratio <= 0.0 or self.t_smooth <= 0.0:
            raise ValueError(
                f"Router temperatures must be > 0, got t_ratio={t_ratio}, t_smooth={t_smooth}"
            )
        mode = str(ratio_prob_mode)
        if mode not in ("piecewise_linear", "sigmoid"):
            raise ValueError(
                f"ratio_prob_mode must be 'piecewise_linear' or 'sigmoid', got {ratio_prob_mode!r}"
            )
        self.ratio_prob_mode = mode
        self.W_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.W_k = nn.Linear(self.d_model, self.d_model, bias=False)
        # Identity initialization makes initial cosine dissimilarity track raw representational change
        nn.init.eye_(self.W_q.weight)
        nn.init.eye_(self.W_k.weight)
        # Non-trainable registered threshold buffer (serialized in checkpoints, updated by calibration)
        self.register_buffer("tau", torch.tensor(0.5, dtype=torch.float32))
        # Non-persistent runtime inference threshold & duration-scale overrides (Upgrade 3 slider)
        self.eval_tau: torch.Tensor | None = None
        self.eval_duration_scale: float | None = None

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):
        tau_key = prefix + "tau"
        if tau_key not in state_dict and "tau" in self._buffers:
            state_dict[tau_key] = torch.tensor(
                0.5, dtype=torch.float32, device=self._buffers["tau"].device
            )
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def set_eval_tau(self, value: float | torch.Tensor | None) -> None:
        """Set or clear the runtime inference threshold override (non-persistent)."""
        if value is None:
            self.eval_tau = None
            return
        dev = self.W_q.weight.device
        if torch.is_tensor(value):
            self.eval_tau = value.detach().to(device=dev, dtype=torch.float32).reshape(())
        else:
            self.eval_tau = torch.tensor(float(value), device=dev, dtype=torch.float32)

    def set_eval_duration_scale(self, scale: float | None) -> None:
        """Set or clear runtime inference mean-duration multiplier derived from eval slider r."""
        if scale is None:
            self.eval_duration_scale = None
            return
        val = float(scale)
        if val <= 0.0:
            raise ValueError(f"eval_duration_scale must be > 0, got {scale}")
        self.eval_duration_scale = val

    @property
    def active_tau(self) -> torch.Tensor:
        """Return active float32 threshold (eval_tau if set, else tau when split-temp, else 0.5)."""
        dev = self.W_q.weight.device
        eval_tau = getattr(self, "eval_tau", None)
        if eval_tau is not None:
            return eval_tau.to(device=dev, dtype=torch.float32).reshape(())
        if not bool(getattr(self, "use_split_temp_sigmoid", False)):
            return torch.tensor(0.5, device=dev, dtype=torch.float32)
        tau_buf = getattr(self, "tau", None)
        if torch.is_tensor(tau_buf):
            return tau_buf.to(device=dev, dtype=torch.float32).reshape(())
        return torch.tensor(0.5, device=dev, dtype=torch.float32)

    def _resolve_tau(
        self,
        tau_override: float | torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        if tau_override is not None:
            if torch.is_tensor(tau_override):
                return tau_override.detach().to(device=device, dtype=torch.float32).reshape(())
            return torch.tensor(float(tau_override), device=device, dtype=torch.float32)
        return self.active_tau.to(device=device, dtype=torch.float32)

    def _compute_ratio_prob(self, s_cos: torch.Tensor, tau: torch.Tensor, t_ratio: float) -> torch.Tensor:
        """Compute differentiable boundary probability p_ratio for L_ratio.

        Supports:
          - 'piecewise_linear': non-saturating ramp anchored at p_ratio(tau) = 0.5 with
            gradient >= 0.5 everywhere on (0, 1).
          - 'sigmoid': legacy sharp sigmoid((s_cos - tau) / t_ratio) for v1 checkpoints.
        """
        # Legacy pickled v1 checkpoints lack ratio_prob_mode; preserve their sigmoid semantics.
        mode = getattr(self, "ratio_prob_mode", "sigmoid")
        if mode == "sigmoid":
            return torch.sigmoid((s_cos - tau) / t_ratio)
        tau_safe = tau.clamp(1e-4, 1.0 - 1e-4)
        low = 0.5 * s_cos / tau_safe
        high = 0.5 + 0.5 * (s_cos - tau_safe) / (1.0 - tau_safe)
        return torch.where(s_cos <= tau_safe, low, high).clamp(0.0, 1.0)

    def forward_detailed(
        self,
        h: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        tau_override: float | torch.Tensor | None = None,
    ) -> RouterOutput:
        """Compute raw s_cos, split-temp (p_ratio, p_smooth), and discrete boundaries b in float32."""
        B, T, _ = h.shape
        device = h.device
        device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
        vm = (
            torch.ones(B, T, device=device, dtype=torch.bool)
            if valid_mask is None
            else valid_mask.to(device=device, dtype=torch.bool)
        )
        use_split = bool(getattr(self, "use_split_temp_sigmoid", False))
        t_ratio = float(getattr(self, "t_ratio", 0.10))
        t_smooth = float(getattr(self, "t_smooth", 0.25))
        tau_val = self._resolve_tau(tau_override, device=device)

        with torch.amp.autocast(device_type=device_type, enabled=False):
            h_f = h.float()
            q = F.linear(h_f, self.W_q.weight.float())
            k = F.linear(h_f, self.W_k.weight.float())
            q_norm = q / (q.norm(p=2, dim=-1, keepdim=True) + self.eps)
            k_norm = k / (k.norm(p=2, dim=-1, keepdim=True) + self.eps)

            ones0 = torch.ones(B, 1, device=device, dtype=torch.float32)
            if T > 1:
                cos_sim = (q_norm[:, 1:] * k_norm[:, :-1]).sum(dim=-1)
                s_rest = (0.5 * (1.0 - cos_sim)).clamp(0.0, 1.0)
                s_cos = torch.cat([ones0, s_rest], dim=1)
                if use_split:
                    p_ratio_rest = self._compute_ratio_prob(s_rest, tau_val, t_ratio)
                    p_smooth_rest = torch.sigmoid((s_rest - tau_val) / t_smooth)
                    p_ratio = torch.cat([ones0, p_ratio_rest], dim=1)
                    p_smooth = torch.cat([ones0, p_smooth_rest], dim=1)
                else:
                    p_ratio = s_cos
                    p_smooth = s_cos
            else:
                s_cos = ones0
                p_ratio = ones0
                p_smooth = ones0

            vm_f = vm.float()
            s_cos_masked = s_cos * vm_f
            p_ratio = p_ratio * vm_f
            p_smooth = p_smooth * vm_f

        b = (s_cos >= tau_val) & vm
        b[:, 0] = vm[:, 0]
        return RouterOutput(
            s_cos=s_cos_masked,
            p_ratio=p_ratio,
            p_smooth=p_smooth,
            b=b,
            tau=tau_val.detach(),
        )

    def forward(
        self,
        h: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        tau_override: float | torch.Tensor | None = None,
        return_details: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | RouterOutput:
        """
        Args:
            h: (B, T, d_model) contextual features from OuterMambaEncoder.
            valid_mask: Optional boolean mask (B, T).
            tau_override: Optional scalar threshold override.
            return_details: If True, return RouterOutput(s_cos, p_ratio, p_smooth, b, tau).
        Returns:
            (p_smooth, b) by default, or RouterOutput when return_details=True.
        """
        out = self.forward_detailed(h, valid_mask=valid_mask, tau_override=tau_override)
        if return_details:
            return out
        return out.p_smooth, out.b

    def step(
        self,
        h_t: torch.Tensor,
        k_prev: torch.Tensor | None,
        *,
        tau_override: float | torch.Tensor | None = None,
        return_details: bool = False,
    ) -> (
        tuple[torch.Tensor, torch.Tensor, torch.Tensor]
        | tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ):
        """Single-step online router evaluation using tau_eval (eval_tau if set else tau).

        Args:
            h_t: (B, d_model)
            k_prev: Optional (B, d_model) unit-normalized previous key (None at t = 0).
            tau_override: Optional scalar threshold override.
            return_details: If True, return (s_cos_t, p_ratio_t, p_smooth_t, b_t, k_norm).
        Returns:
            Default: (p_smooth_t, b_t, k_norm)
        """
        B = h_t.size(0)
        device = h_t.device
        device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
        use_split = bool(getattr(self, "use_split_temp_sigmoid", False))
        t_ratio = float(getattr(self, "t_ratio", 0.10))
        t_smooth = float(getattr(self, "t_smooth", 0.25))
        tau_eval = self._resolve_tau(tau_override, device=device)

        with torch.amp.autocast(device_type=device_type, enabled=False):
            h_f = h_t.float()
            q_t = F.linear(h_f, self.W_q.weight.float())
            k_t = F.linear(h_f, self.W_k.weight.float())
            q_norm = q_t / (q_t.norm(p=2, dim=-1, keepdim=True) + self.eps)
            k_norm = k_t / (k_t.norm(p=2, dim=-1, keepdim=True) + self.eps)
            if k_prev is None:
                s_cos_t = torch.ones(B, device=device, dtype=torch.float32)
                p_ratio_t = torch.ones(B, device=device, dtype=torch.float32)
                p_smooth_t = torch.ones(B, device=device, dtype=torch.float32)
                b_t = torch.ones(B, device=device, dtype=torch.bool)
            else:
                cos_sim = (q_norm * k_prev.float()).sum(dim=-1)
                s_cos_t = (0.5 * (1.0 - cos_sim)).clamp(0.0, 1.0)
                b_t = s_cos_t >= tau_eval
                if use_split:
                    p_ratio_t = self._compute_ratio_prob(s_cos_t, tau_eval, t_ratio)
                    p_smooth_t = torch.sigmoid((s_cos_t - tau_eval) / t_smooth)
                else:
                    p_ratio_t = s_cos_t
                    p_smooth_t = s_cos_t
        if return_details:
            return s_cos_t, p_ratio_t, p_smooth_t, b_t, k_norm
        return p_smooth_t, b_t, k_norm


class MomentumSurpriseRouter(nn.Module):
    """Causal 2nd-order momentum-surprise router for continuous-control dynamic chunking.

    Predicts the next slow state y_hat_t = pred(h_{t-1}) WITHOUT peeking at a_{t-1}.
    During smooth constant-velocity motion or steady pauses, momentum prediction is accurate
    (low surprise -> tokens merge). At turns, doorway decisions, wall collisions, or object
    contact onsets, prediction error spikes -> semantic event boundary.

    A causal `min_chunk_dt` cooldown suppresses 1-step post-turn conv echoes, and a DDP-synced
    EMA quantile buffer keeps `tau` tracking the target compression ratio as `pred` sharpens.
    """

    router_type: str = "momentum_surprise"

    def __init__(
        self,
        d_model: int,
        hidden_dim: int | None = None,
        eps: float = 1e-6,
        use_split_temp_sigmoid: bool = True,
        t_ratio: float = 0.10,
        t_smooth: float = 0.25,
        ratio_prob_mode: str = "piecewise_linear",
        min_chunk_dt: int = 2,
        target_ratio: float = 3.0,
        tau_ema_momentum: float = 0.02,
        tau_clamp: tuple[float, float] = (0.002, 0.90),
        calibrate_thresholds: bool = True,
        fixed_tau: float | None = None,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.hidden_dim = int(hidden_dim or d_model)
        self.eps = float(eps)
        self.use_split_temp_sigmoid = bool(use_split_temp_sigmoid)
        self.calibrate_thresholds = bool(calibrate_thresholds)
        self.fixed_tau = None if fixed_tau is None else float(fixed_tau)
        self.t_ratio = float(t_ratio)
        self.t_smooth = float(t_smooth)
        if self.t_ratio <= 0.0 or self.t_smooth <= 0.0:
            raise ValueError(
                f"Router temperatures must be > 0, got t_ratio={t_ratio}, t_smooth={t_smooth}"
            )
        mode = str(ratio_prob_mode)
        if mode not in ("piecewise_linear", "sigmoid"):
            raise ValueError(
                f"ratio_prob_mode must be 'piecewise_linear' or 'sigmoid', got {ratio_prob_mode!r}"
            )
        self.ratio_prob_mode = mode
        self.min_chunk_dt = max(1, int(min_chunk_dt))
        self.target_ratio = float(target_ratio)
        self.tau_ema_momentum = float(tau_ema_momentum)
        self.tau_clamp = (float(tau_clamp[0]), float(tau_clamp[1]))

        self.pred = nn.Sequential(
            nn.Linear(self.d_model, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.d_model),
        )
        tau_init = (
            self.fixed_tau
            if self.fixed_tau is not None
            else (0.20 if self.use_split_temp_sigmoid else 0.5)
        )
        self.register_buffer(
            "tau",
            torch.tensor(tau_init, dtype=torch.float32),
        )
        self.eval_tau: torch.Tensor | None = None
        self.eval_duration_scale: float | None = None

    def set_eval_tau(self, value: float | torch.Tensor | None) -> None:
        if value is None:
            self.eval_tau = None
            return
        dev = self.tau.device
        if torch.is_tensor(value):
            self.eval_tau = value.detach().to(device=dev, dtype=torch.float32).reshape(())
        else:
            self.eval_tau = torch.tensor(float(value), device=dev, dtype=torch.float32)

    def set_eval_duration_scale(self, scale: float | None) -> None:
        """Set or clear runtime inference mean-duration multiplier derived from eval slider r."""
        if scale is None:
            self.eval_duration_scale = None
            return
        val = float(scale)
        if val <= 0.0:
            raise ValueError(f"eval_duration_scale must be > 0, got {scale}")
        self.eval_duration_scale = val

    @property
    def active_tau(self) -> torch.Tensor:
        dev = self.tau.device
        eval_tau = getattr(self, "eval_tau", None)
        if eval_tau is not None:
            return eval_tau.to(device=dev, dtype=torch.float32).reshape(())
        if getattr(self, "fixed_tau", None) is not None:
            return self.tau.to(device=dev, dtype=torch.float32).reshape(())
        if not bool(getattr(self, "use_split_temp_sigmoid", True)):
            return torch.tensor(0.5, device=dev, dtype=torch.float32)
        return self.tau.to(device=dev, dtype=torch.float32).reshape(())

    def _resolve_tau(
        self,
        tau_override: float | torch.Tensor | None,
        device: torch.device,
    ) -> torch.Tensor:
        if tau_override is not None:
            if torch.is_tensor(tau_override):
                return tau_override.detach().to(device=device, dtype=torch.float32).reshape(())
            return torch.tensor(float(tau_override), device=device, dtype=torch.float32)
        return self.active_tau.to(device=device, dtype=torch.float32)

    def _compute_ratio_prob(self, s_score: torch.Tensor, tau: torch.Tensor, t_ratio: float) -> torch.Tensor:
        mode = getattr(self, "ratio_prob_mode", "piecewise_linear")
        if mode == "sigmoid":
            return torch.sigmoid((s_score - tau) / t_ratio)
        tau_safe = tau.clamp(1e-4, 1.0 - 1e-4)
        low = 0.5 * s_score / tau_safe
        high = 0.5 + 0.5 * (s_score - tau_safe) / (1.0 - tau_safe)
        return torch.where(s_score <= tau_safe, low, high).clamp(0.0, 1.0)

    def _smooth_prob(self, s_score: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        # Scale sigmoid temperature with tau so p_smooth remains well-calibrated as pred sharpens
        t_eff = torch.clamp(0.35 * tau, min=0.01, max=self.t_smooth)
        return torch.sigmoid((s_score - tau) / t_eff)

    @torch.no_grad()
    def _update_tau_ema(self, s_score: torch.Tensor, valid_mask: torch.Tensor) -> None:
        m = float(getattr(self, "tau_ema_momentum", 0.0))
        if (
            not self.training
            or getattr(self, "fixed_tau", None) is not None
            or not bool(getattr(self, "use_split_temp_sigmoid", True))
            or not bool(getattr(self, "calibrate_thresholds", True))
            or m <= 0.0
            or self.target_ratio <= 1.0
        ):
            return
        lo, hi = self.tau_clamp
        s_all, vm_all = _pad_and_gather_2d_scores(
            s_score, valid_mask, self.tau.device, rank0_only=False
        )
        tau_batch = solve_post_debounce_tau(
            s_all,
            vm_all,
            target_rate=1.0 / float(self.target_ratio),
            min_chunk_dt=int(self.min_chunk_dt),
            clamp_range=(lo, hi),
            fallback_tau=float(self.tau.item()),
        )
        self.tau.mul_(1.0 - m).add_(m * tau_batch).clamp_(lo, hi)

    def forward_detailed(
        self,
        h: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        tau_override: float | torch.Tensor | None = None,
        *,
        y_target: torch.Tensor | None = None,
    ) -> RouterOutput:
        """Compute momentum-surprise scores, self-supervised MSE aux_loss, and debounced boundaries."""
        if y_target is None:
            raise ValueError("MomentumSurpriseRouter.forward_detailed requires y_target (Y^(l)).")
        B, T, _ = h.shape
        device = h.device
        device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
        vm = (
            torch.ones(B, T, device=device, dtype=torch.bool)
            if valid_mask is None
            else valid_mask.to(device=device, dtype=torch.bool)
        )
        tau_val = self._resolve_tau(tau_override, device=device)

        with torch.amp.autocast(device_type=device_type, enabled=False):
            h_f = h.float()
            ones0 = torch.ones(B, 1, device=device, dtype=torch.float32)
            if T > 1:
                y_hat = self.pred(h_f[:, :-1])  # (B, T-1, d)
                y_tgt = y_target.detach().float()[:, 1:]  # (B, T-1, d)
                pair_vm = vm[:, :-1] & vm[:, 1:]
                sq_err = (y_hat - y_tgt).square().mean(dim=-1)
                w = pair_vm.float()
                denom = w.sum()
                aux_loss = (
                    (sq_err * w).sum() / denom
                    if float(denom.item()) > 0.0
                    else y_hat.sum() * 0.0
                )

                yh_det = y_hat.detach()
                yh_n = yh_det / (yh_det.norm(p=2, dim=-1, keepdim=True) + self.eps)
                yt_n = y_tgt / (y_tgt.norm(p=2, dim=-1, keepdim=True) + self.eps)
                cos_sim = (yh_n * yt_n).sum(dim=-1)
                # Linear angular distance sin(theta/2) = sqrt(0.5*(1-cos)) avoids quadratic floor collapse
                s_rest = torch.sqrt((0.5 * (1.0 - cos_sim)).clamp(0.0, 1.0) + 1e-12).clamp(0.0, 1.0)
                s_score = torch.cat([ones0, s_rest], dim=1)

                use_split = bool(getattr(self, "use_split_temp_sigmoid", True))
                if use_split:
                    p_ratio_rest = self._compute_ratio_prob(s_rest, tau_val, self.t_ratio)
                    p_smooth_rest = self._smooth_prob(s_rest, tau_val)
                    p_ratio = torch.cat([ones0, p_ratio_rest], dim=1)
                    p_smooth = torch.cat([ones0, p_smooth_rest], dim=1)
                else:
                    p_ratio = s_score
                    p_smooth = s_score

                b_raw = (s_score >= tau_val) & vm
                b = apply_causal_min_dt(b_raw, vm, self.min_chunk_dt)
            else:
                aux_loss = self.pred(h_f).sum() * 0.0
                s_score = ones0
                p_ratio = ones0
                p_smooth = ones0
                b = vm.clone()

            # Update tau AFTER computing boundaries (unconditionally across ranks so DDP never desyncs on T==1)
            if tau_override is None:
                self._update_tau_ema(s_score, vm)

            vm_f = vm.float()
            s_masked = s_score * vm_f
            p_ratio = p_ratio * vm_f
            p_smooth = p_smooth * vm_f

        return RouterOutput(
            s_cos=s_masked,
            p_ratio=p_ratio,
            p_smooth=p_smooth,
            b=b,
            tau=tau_val.detach(),
            aux_loss=aux_loss,
        )

    def forward(
        self,
        h: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
        *,
        y_target: torch.Tensor | None = None,
        tau_override: float | torch.Tensor | None = None,
        return_details: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | RouterOutput:
        out = self.forward_detailed(
            h, valid_mask=valid_mask, tau_override=tau_override, y_target=y_target
        )
        if return_details:
            return out
        return out.p_smooth, out.b

    def step(
        self,
        h_t: torch.Tensor,
        prev_state: tuple[torch.Tensor, torch.Tensor] | None = None,
        *,
        y_t: torch.Tensor | None = None,
        tau_override: float | torch.Tensor | None = None,
        return_details: bool = False,
    ):
        """Single-step online momentum-surprise routing matching parallel forward_detailed bit-for-bit."""
        B = h_t.size(0)
        device = h_t.device
        device_type = device.type if device.type in ("cuda", "cpu") else "cpu"
        tau_eval = self._resolve_tau(tau_override, device=device)

        with torch.amp.autocast(device_type=device_type, enabled=False):
            h_f = h_t.float()
            if prev_state is None:
                s_t = torch.ones(B, device=device, dtype=torch.float32)
                p_ratio_t = torch.ones(B, device=device, dtype=torch.float32)
                p_smooth_t = torch.ones(B, device=device, dtype=torch.float32)
                b_t = torch.ones(B, device=device, dtype=torch.bool)
                since_last_out = torch.zeros(B, device=device, dtype=torch.long)
            else:
                if y_t is None:
                    raise ValueError("MomentumSurpriseRouter.step requires y_t for t >= 1.")
                h_prev, since_last = prev_state
                y_hat_t = self.pred(h_prev.to(device=device, dtype=torch.float32))
                y_f = y_t.detach().float()
                yh_n = y_hat_t / (y_hat_t.norm(p=2, dim=-1, keepdim=True) + self.eps)
                yt_n = y_f / (y_f.norm(p=2, dim=-1, keepdim=True) + self.eps)
                cos_sim = (yh_n * yt_n).sum(dim=-1)
                s_t = torch.sqrt((0.5 * (1.0 - cos_sim)).clamp(0.0, 1.0) + 1e-12).clamp(0.0, 1.0)
                since_last_next = since_last.to(device=device, dtype=torch.long) + 1
                b_t = (s_t >= tau_eval) & (since_last_next >= int(self.min_chunk_dt))
                since_last_out = torch.where(b_t, torch.zeros_like(since_last_next), since_last_next)
                if bool(getattr(self, "use_split_temp_sigmoid", True)):
                    p_ratio_t = self._compute_ratio_prob(s_t, tau_eval, self.t_ratio)
                    p_smooth_t = self._smooth_prob(s_t, tau_eval)
                else:
                    p_ratio_t = s_t
                    p_smooth_t = s_t
            next_state = (h_f.detach(), since_last_out)

        if return_details:
            return s_t, p_ratio_t, p_smooth_t, b_t, next_state
        return p_smooth_t, b_t, next_state


@dataclass
class GatheredChunks:
    z_chk: torch.Tensor        # (B, K, d)
    h_chk: torch.Tensor        # (B, K, d)
    p_chk: torch.Tensor        # (B, K) float32
    chunk_mask: torch.Tensor   # (B, K) bool
    t_idx: torch.Tensor        # (B, K) long (0 on padded slots)
    trans_mask: torch.Tensor   # (B, K-1) bool
    dt: torch.Tensor           # (B, K-1) long (true spans >= 1, 0 on padded slots)


def gather_and_pad(
    y: torch.Tensor,
    h: torch.Tensor,
    p: torch.Tensor,
    b: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
) -> GatheredChunks:
    """Vectorized rectangular gather-and-pad of selected boundary tokens (no Python loops).

    Args:
        y: (B, T, d) pointwise slow states Y^(l)
        h: (B, T, d) outer Mamba-2 hidden states H^(l)
        p: (B, T) boundary probabilities
        b: (B, T) boolean boundary indicators
        valid_mask: Optional boolean mask (B, T)
    """
    B, T, D = y.shape
    device = y.device
    b_bool = b.to(device=device, dtype=torch.bool)
    if valid_mask is not None:
        b_bool = b_bool & valid_mask.to(device=device, dtype=torch.bool)

    counts = b_bool.long().sum(dim=1)  # (B,)
    K = max(1, int(counts.max().item()))

    # Stable sort packs all True boundary timestamps to the left in ascending order
    order = torch.argsort((~b_bool).to(torch.int8), dim=1, stable=True)
    t_idx_raw = order[:, :K]  # (B, K)
    chunk_mask = torch.arange(K, device=device).unsqueeze(0) < counts.unsqueeze(1)  # (B, K)
    t_idx = t_idx_raw.masked_fill(~chunk_mask, 0)

    idx_feat = t_idx.unsqueeze(-1).expand(-1, -1, D)
    m_feat = chunk_mask.unsqueeze(-1)
    z_chk = y.gather(1, idx_feat) * m_feat.to(dtype=y.dtype)
    h_chk = h.gather(1, idx_feat) * m_feat.to(dtype=h.dtype)
    p_chk = p.gather(1, t_idx) * chunk_mask.to(dtype=p.dtype)

    if K >= 2:
        trans_mask = chunk_mask[:, :-1] & chunk_mask[:, 1:]
        dt = (t_idx[:, 1:] - t_idx[:, :-1]).clamp_min(1) * trans_mask.long()
    else:
        trans_mask = torch.zeros(B, 0, device=device, dtype=torch.bool)
        dt = torch.zeros(B, 0, device=device, dtype=torch.long)

    return GatheredChunks(
        z_chk=z_chk,
        h_chk=h_chk,
        p_chk=p_chk,
        chunk_mask=chunk_mask,
        t_idx=t_idx,
        trans_mask=trans_mask,
        dt=dt,
    )


class CausalSegmentActionPooler(nn.Module):
    """1-layer Causal Segment-Masked Transformer action pooler A^(l).

    Pools unbounded variable-length action segments in one fused native SDPA pass
    (is_causal=False with explicit causal+segment boolean mask) and supports exact
    test-time prefix readout over [sg[a_exec], a_cand].
    """

    def __init__(
        self,
        input_dim: int,
        output_dim: int = 4,
        d_model: int = 128,
        nhead: int = 4,
        ffn_dim: int = 256,
        dropout: float = 0.0,
        final_ln: bool = True,
    ):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        if self.d_model % self.nhead != 0:
            raise ValueError(f"d_model={d_model} must be divisible by nhead={nhead}")
        self.head_dim = self.d_model // self.nhead
        self.dropout = float(dropout)
        self.use_final_ln = bool(final_ln)

        self.in_proj = nn.Linear(self.input_dim, self.d_model)
        # 1 pre-LN Transformer block using native PyTorch SDPA
        self.norm1 = nn.LayerNorm(self.d_model)
        self.qkv = nn.Linear(self.d_model, 3 * self.d_model, bias=False)
        self.attn_out = nn.Linear(self.d_model, self.d_model)
        self.norm2 = nn.LayerNorm(self.d_model)
        self.ffn = nn.Sequential(
            nn.Linear(self.d_model, int(ffn_dim)),
            nn.GELU(),
            nn.Dropout(self.dropout),
            nn.Linear(int(ffn_dim), self.d_model),
            nn.Dropout(self.dropout),
        )
        # When final_ln=False, normalize the d_model hidden representation BEFORE out_proj
        # so the low-dim macro-action keeps all output_dim degrees of freedom (direction + duration/norm)
        # without collapsing onto an (output_dim - 2)-sphere, while staying O(1)-bounded for GD planning.
        self.pre_out_ln = nn.Identity() if self.use_final_ln else nn.LayerNorm(self.d_model)
        self.out_proj = nn.Linear(self.d_model, self.output_dim)
        self.final_ln = (
            nn.LayerNorm(self.output_dim, elementwise_affine=True, eps=1e-6)
            if self.use_final_ln
            else nn.Identity()
        )

    def _run_transformer(
        self,
        actions: torch.Tensor,
        rel_pos: torch.Tensor,
        attn_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, L, _ = actions.shape
        pe = sinusoidal_pos_encoding(rel_pos, self.d_model).to(dtype=actions.dtype)
        x = self.in_proj(actions) + pe

        h = self.norm1(x)
        q, k, v = self.qkv(h).chunk(3, dim=-1)
        q = q.view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        k = k.view(B, L, self.nhead, self.head_dim).transpose(1, 2)
        v = v.view(B, L, self.nhead, self.head_dim).transpose(1, 2)

        drop = self.dropout if self.training else 0.0
        attn = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask, dropout_p=drop, is_causal=False
        )
        attn = attn.transpose(1, 2).reshape(B, L, self.d_model)
        x = x + self.attn_out(attn)
        x = x + self.ffn(self.norm2(x))
        pre_ln = getattr(self, "pre_out_ln", None)
        if pre_ln is not None:
            x = pre_ln(x)
        return self.final_ln(self.out_proj(x))

    @staticmethod
    def build_segment_metadata(
        b: torch.Tensor,
        t_idx: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute vectorized (chunk_id, rel_pos, seg_mask) over actions a_{0:T-2}.

        Args:
            b: (B, T) boolean boundaries (b[:, 0] = True for valid clips).
            t_idx: (B, K) boundary timestamps.
        Returns:
            chunk_id: (B, T-1) long segment ID per transition action
            rel_pos: (B, T-1) long intra-chunk relative index (0 .. dt_k - 1)
            seg_mask: (B, 1, T-1, T-1) bool causal segment mask (diagonal always True)
        """
        B, T = b.shape
        T_act = T - 1
        device = b.device
        chunk_id = (b[:, :T_act].long().cumsum(dim=1) - 1).clamp_min(0)  # (B, T-1)
        t_start = t_idx.gather(1, chunk_id.clamp_max(t_idx.size(1) - 1))
        pos = torch.arange(T_act, device=device).unsqueeze(0)
        rel_pos = (pos - t_start).clamp_min(0)

        idx = torch.arange(T_act, device=device)
        causal = idx.unsqueeze(0) <= idx.unsqueeze(1)  # (T_act, T_act): j <= i
        same_seg = chunk_id.unsqueeze(2) == chunk_id.unsqueeze(1)  # (B, T_act, T_act)
        seg_mask = (causal.unsqueeze(0) & same_seg).unsqueeze(1)  # (B, 1, T_act, T_act)
        return chunk_id, rel_pos, seg_mask

    def forward(
        self,
        actions: torch.Tensor,
        b: torch.Tensor,
        t_idx: torch.Tensor,
        chunk_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pool variable-length chunks in one fused GPU pass.

        Args:
            actions: (B, T_act, input_dim) where T_act >= T - 1 (uses actions[:, :T-1]).
            b: (B, T) boolean boundary indicators.
            t_idx: (B, K) gathered boundary indices.
            chunk_mask: (B, K) boolean chunk validity mask.
        Returns:
            a_chk: (B, K-1, output_dim) completed chunk macro-actions (empty if K == 1).
            a_pref: (B, T-1, output_dim) dense causal prefix macro-actions.
        """
        B, T = b.shape
        T_act = T - 1
        if T_act <= 0:
            empty = actions.new_zeros((B, 0, self.output_dim))
            return empty, empty

        act_in = actions[:, :T_act]
        _, rel_pos, seg_mask = self.build_segment_metadata(b, t_idx)
        a_pref = self._run_transformer(act_in, rel_pos, seg_mask)

        K = t_idx.size(1)
        if K < 2:
            a_chk = a_pref.new_zeros((B, 0, self.output_dim))
            return a_chk, a_pref

        trans_mask = chunk_mask[:, :-1] & chunk_mask[:, 1:]  # (B, K-1)
        end_idx = (t_idx[:, 1:] - 1).clamp(min=0, max=T_act - 1)  # (B, K-1)
        a_chk = a_pref.gather(1, end_idx.unsqueeze(-1).expand(-1, -1, self.output_dim))
        a_chk = a_chk * trans_mask.to(dtype=a_chk.dtype).unsqueeze(-1)
        return a_chk, a_pref

    def forward_prefix(self, actions_seq: torch.Tensor) -> torch.Tensor:
        """Single-pass causal prefix readout for planning over a single chunk [a_exec, a_cand].

        Args:
            actions_seq: (B, L, input_dim)
        Returns:
            a_pref: (B, L, output_dim) where position tau is macro-action of prefix 0..tau.
        """
        B, L, _ = actions_seq.shape
        device = actions_seq.device
        rel_pos = torch.arange(L, device=device).unsqueeze(0).expand(B, L)
        causal = torch.tril(torch.ones(L, L, device=device, dtype=torch.bool))
        mask = causal.unsqueeze(0).unsqueeze(1).expand(B, 1, L, L)
        return self._run_transformer(actions_seq, rel_pos, mask)


class ScalarDurationHead(nn.Module):
    """2-layer MLP predicting expected chunk duration D^(l)(sg[z_k], a_k) in (1, inf)."""

    def __init__(self, state_dim: int, action_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(int(state_dim) + int(action_dim), int(hidden_dim)),
            nn.GELU(),
            nn.Linear(int(hidden_dim), 1),
        )

    def forward(self, z_chk: torch.Tensor, a_chk: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_chk: (..., state_dim) starting chunk state(s) — detached internally.
            a_chk: (..., action_dim) macro-action(s).
        Returns:
            pred_dur: (...) expected duration strictly > 1.0 in float32/input dtype.
        """
        inp = torch.cat([z_chk.detach(), a_chk], dim=-1)
        return 1.0 + F.softplus(self.net(inp).squeeze(-1))


def log_duration_loss(
    pred_dur: torch.Tensor,
    true_dt: torch.Tensor,
    trans_mask: torch.Tensor,
    beta: float = 0.2,
) -> torch.Tensor:
    """Masked Smooth-L1 loss between log(pred_dur) and log(true_dt)."""
    device_type = pred_dur.device.type if pred_dur.device.type in ("cuda", "cpu") else "cpu"
    with torch.amp.autocast(device_type=device_type, enabled=False):
        log_pred = pred_dur.float().clamp_min(1e-4).log()
        log_true = true_dt.float().clamp_min(1.0).log()
        elem = F.smooth_l1_loss(log_pred, log_true, beta=float(beta), reduction="none")
        w = trans_mask.to(device=elem.device, dtype=torch.float32)
        denom = w.sum()
        if float(denom.item()) <= 0.0:
            return pred_dur.sum() * 0.0
        return (elem * w).sum() / denom


def compression_ratio_loss(
    p: torch.Tensor,
    b: torch.Tensor,
    valid_mask: torch.Tensor | None = None,
    target_ratio: float = 2.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """DDP-global count-synced H-Net compression ratio loss L_ratio^(l) in float32 (excluding t=0).

    Sums hard boundary counts, differentiable soft probability sums, and valid token counts across
    all DDP ranks before dividing, using exact gradient scaling so multi-GPU forward loss and
    averaged parameter gradients match a single-GPU global-batch pass identically.

    Returns:
        loss: scalar float32 tensor
        emp_rate: scalar float32 global empirical boundary rate F_l (detached)
    """
    N = float(target_ratio)
    if N <= 1.0:
        raise ValueError(f"target_ratio N must be > 1.0, got {target_ratio}")
    B, T = p.shape
    device_type = p.device.type if p.device.type in ("cuda", "cpu") else "cpu"
    is_dist = torch.distributed.is_available() and torch.distributed.is_initialized()
    with torch.amp.autocast(device_type=device_type, enabled=False):
        if T <= 1:
            hard_local = p.new_tensor(0.0, dtype=torch.float32)
            soft_local = p.float().sum() * 0.0
            count_local = p.new_tensor(0.0, dtype=torch.float32)
        else:
            mask = (
                torch.ones(B, T - 1, device=p.device, dtype=torch.float32)
                if valid_mask is None
                else valid_mask[:, 1:].to(device=p.device, dtype=torch.float32)
            )
            hard_local = (b[:, 1:].float() * mask).sum()
            soft_local = (p[:, 1:].float() * mask).sum()
            count_local = mask.sum()

        if is_dist:
            world_size = torch.distributed.get_world_size()
            with torch.no_grad():
                stats = torch.stack(
                    [hard_local.detach(), soft_local.detach(), count_local.detach()]
                )
                torch.distributed.all_reduce(stats, op=torch.distributed.ReduceOp.SUM)
                hard_global, soft_total_det, count_global = stats[0], stats[1], stats[2]
            soft_global = (
                float(world_size) * soft_local
                + (soft_total_det - float(world_size) * soft_local.detach())
            )
        else:
            hard_global = hard_local.detach()
            soft_global = soft_local
            count_global = count_local.detach()

        if float(count_global.item()) <= 0.0:
            return p.float().sum() * 0.0, p.new_tensor(0.0, dtype=torch.float32)

        denom_global = count_global.clamp_min(1.0)
        F_l = hard_global / denom_global
        G_l = soft_global / denom_global
        loss = (N / (N - 1.0)) * ((N - 1.0) * F_l * G_l + (1.0 - F_l) * (1.0 - G_l))
        return loss, F_l.detach()


def _zero_init_linear(in_features: int, out_features: int) -> nn.Linear:
    layer = nn.Linear(int(in_features), int(out_features))
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer


def causal_ema_smooth(
    u_tilde: torch.Tensor,
    p_chk: torch.Tensor,
) -> torch.Tensor:
    """Strictly causal EMA smoothing across gathered chunk anchors in float32.

    u_bar_0 = u_tilde_0
    u_bar_k = p_chk_k * u_tilde_k + (1 - p_chk_k) * u_bar_{k-1}   (k >= 1)
    """
    device_type = u_tilde.device.type if u_tilde.device.type in ("cuda", "cpu") else "cpu"
    orig_dtype = u_tilde.dtype
    with torch.amp.autocast(device_type=device_type, enabled=False):
        u_f = u_tilde.float()
        p_f = p_chk.float().unsqueeze(-1)  # (B, K, 1)
        K = u_f.size(1)
        if K == 0:
            return u_tilde
        bars = [u_f[:, 0]]
        cur = u_f[:, 0]
        for k in range(1, K):
            pk = p_f[:, k]
            cur = pk * u_f[:, k] + (1.0 - pk) * cur
            bars.append(cur)
        u_bar = torch.stack(bars, dim=1)
    return u_bar.to(orig_dtype)


class ResidualDechunker(nn.Module):
    """Causal EMA smoother, STE upsampler, and residual Mamba-2 dechunking decoder D_hnet^(l)."""

    def __init__(
        self,
        d_model: int,
        action_dim_prev: int,
        num_layers: int = 1,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        ngroups: int = 1,
        chunk_size: int = 64,
        mamba_backend: BackendType = "auto",
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.action_dim_prev = int(action_dim_prev)
        self.zero_proj_pred = _zero_init_linear(self.d_model, self.d_model)
        self.action_norm = RMSNorm(self.action_dim_prev)
        self.in_proj = nn.Linear(self.d_model + self.action_dim_prev, self.d_model)
        self.mamba = Mamba2Stack(
            d_model=self.d_model,
            num_layers=num_layers,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            headdim=headdim,
            ngroups=ngroups,
            chunk_size=chunk_size,
            backend=mamba_backend,
        )
        self.zero_proj_dec = _zero_init_linear(self.d_model, self.d_model)

    def allocate_inference_cache(
        self, batch_size: int, dtype: torch.dtype | None = None
    ) -> Mamba2Cache:
        return self.mamba.allocate_inference_cache(batch_size, dtype=dtype)

    def make_chunk_summary(
        self,
        z_chk: torch.Tensor,
        z_hat: torch.Tensor | None,
    ) -> torch.Tensor:
        """Strictly causal chunk summary u_tilde_k = sg[z_k] + zero_proj_pred(sg[z_hat_k])."""
        if z_hat is None or z_hat.size(1) == 0:
            z_hat_aligned = z_chk[:, :1]
        else:
            z_hat_aligned = torch.cat([z_chk[:, :1], z_hat], dim=1)
        return z_chk.detach() + self.zero_proj_pred(z_hat_aligned.detach())

    def step_ema_anchor(
        self,
        u_bar_prev: torch.Tensor | None,
        z_new: torch.Tensor,
        z_hat_new: torch.Tensor | None,
        p_new: torch.Tensor,
    ) -> torch.Tensor:
        """Single-step online EMA update when a boundary fires at level l."""
        z_hat_use = z_new if z_hat_new is None else z_hat_new
        u_tilde = z_new.detach() + self.zero_proj_pred(z_hat_use.detach())
        if u_bar_prev is None:
            return u_tilde
        orig_dtype = u_tilde.dtype
        p_f = p_new.float().unsqueeze(-1)
        u_bar = p_f * u_tilde.float() + (1.0 - p_f) * u_bar_prev.float()
        return u_bar.to(orig_dtype)

    def step_dechunk(
        self,
        u_bar_cur: torch.Tensor,
        a_prev_t: torch.Tensor,
        cache: Mamba2Cache,
    ) -> tuple[torch.Tensor, Mamba2Cache]:
        """Single-step online dechunking matching parallel forward (STE value == 1.0).

        Note: `a_prev_t` is NOT detached here during test-time candidate planning so gradients
        can flow cleanly from lower-level dynamics rollouts through AdaLN conditioning if desired,
        or callers can pass detached executed actions and differentiable candidate actions.
        """
        a_in = self.action_norm(a_prev_t)
        dec_in = self.in_proj(torch.cat([u_bar_cur, a_in], dim=-1))
        dec_out, next_cache = self.mamba.step(dec_in, cache)
        c_t = u_bar_cur + self.zero_proj_dec(dec_out)
        return c_t, next_cache

    def forward(
        self,
        z_chk: torch.Tensor,
        z_hat: torch.Tensor | None,
        p_chk: torch.Tensor,
        p_full: torch.Tensor,
        b_full: torch.Tensor,
        a_prev_full: torch.Tensor,
        valid_mask_prev: torch.Tensor | None,
        y_target_full: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Args:
            z_chk: (B, K, d) gathered boundary states
            z_hat: (B, K-1, d) predicted next boundary states (or empty when K == 1)
            p_chk: (B, K) boundary probabilities at selected chunks
            p_full: (B, T_prev) dense router probabilities
            b_full: (B, T_prev) dense boolean boundaries
            a_prev_full: (B, T_prev, d_a_prev) shifted lower actions (a_{-1} = 0)
            valid_mask_prev: Optional boolean mask (B, T_prev)
            y_target_full: Optional dense slow states Y^(l) (B, T_prev, d) for L_dechunk

        Returns:
            c_topdown: (B, T_prev, d) slow-to-fast context tensor
            u_bar: (B, K, d) causally smoothed chunk anchors
            loss_dechunk: scalar bottleneck MSE loss (0 if y_target_full is None)
        """
        B, T_prev = b_full.shape
        K = z_chk.size(1)
        vm = (
            torch.ones(B, T_prev, device=z_chk.device, dtype=torch.bool)
            if valid_mask_prev is None
            else valid_mask_prev.to(device=z_chk.device, dtype=torch.bool)
        )

        # 1. Strictly causal chunk summary & float32 causal EMA smoothing
        u_tilde = self.make_chunk_summary(z_chk, z_hat)
        u_bar = causal_ema_smooth(u_tilde, p_chk)

        # 2. Causal upsampling with STE confidence gate (exact zero-NaN form of p^b (1-p)^(1-b))
        chunk_id = (b_full.long().cumsum(dim=1) - 1).clamp(min=0, max=max(0, K - 1))
        u_up = u_bar.gather(1, chunk_id.unsqueeze(-1).expand(-1, -1, self.d_model))

        p_f = p_full.float()
        c_ste = torch.where(b_full.bool(), p_f, 1.0 - p_f)
        ste_scale = (c_ste + (1.0 - c_ste).detach()).to(dtype=u_up.dtype).unsqueeze(-1)
        z_tilde = ste_scale * u_up
        z_tilde = z_tilde * vm.to(dtype=z_tilde.dtype).unsqueeze(-1)

        # 3. Residual causal Mamba-2 extrapolator (no skip from uncompressed z^(l-1))
        a_norm = self.action_norm(a_prev_full.detach())
        dec_in = self.in_proj(torch.cat([z_tilde, a_norm], dim=-1))
        dec_out = self.mamba(dec_in, valid_mask=vm)
        c_topdown = z_tilde + self.zero_proj_dec(dec_out)
        c_topdown = c_topdown * vm.to(dtype=c_topdown.dtype).unsqueeze(-1)

        # 4. Bottleneck dechunking loss against detached Y^(l)
        if y_target_full is not None:
            sq_err = (c_topdown - y_target_full.detach()).square().mean(dim=-1)  # (B, T_prev)
            w = vm.to(dtype=sq_err.dtype)
            denom = w.sum()
            loss_dechunk = (
                (sq_err * w).sum() / denom if float(denom.item()) > 0.0 else c_topdown.sum() * 0.0
            )
        else:
            loss_dechunk = c_topdown.sum() * 0.0

        return c_topdown, u_bar, loss_dechunk


class DynamicChunkStage(nn.Module):
    """Complete dynamic chunking + residual dechunking stage for upper level l >= 2."""

    def __init__(
        self,
        level: int,
        d_model: int,
        d_prev: int,
        action_dim_prev: int,
        macro_action_dim: int = 4,
        target_ratio: float = 2.0,
        enc_layers: int = 2,
        dec_layers: int = 1,
        d_state: int = 64,
        d_conv: int = 4,
        expand: int = 2,
        headdim: int = 64,
        ngroups: int = 1,
        chunk_size: int = 64,
        duration_hidden_dim: int = 128,
        mamba_backend: BackendType = "auto",
        use_split_temp_sigmoid: bool = True,
        t_ratio: float = 0.10,
        t_smooth: float = 0.25,
        ratio_prob_mode: str = "piecewise_linear",
        router_type: str = "cosine",
        min_chunk_dt: int = 1,
        surprise_hidden_dim: int | None = None,
        tau_ema_momentum: float = 0.02,
        tau_clamp: tuple[float, float] = (0.002, 0.90),
        calibrate_thresholds: bool = True,
        fixed_tau: float | None = None,
    ):
        super().__init__()
        self.level = int(level)
        self.d_model = int(d_model)
        self.d_prev = int(d_prev)
        self.target_ratio = float(target_ratio)
        self.router_type = str(router_type).lower()

        self.outer_encoder = OuterMambaEncoder(
            d_model=d_model,
            action_dim_prev=action_dim_prev,
            num_layers=enc_layers,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            headdim=headdim,
            ngroups=ngroups,
            chunk_size=chunk_size,
            mamba_backend=mamba_backend,
        )
        if self.router_type == "momentum_surprise":
            self.router = MomentumSurpriseRouter(
                d_model=d_model,
                hidden_dim=surprise_hidden_dim,
                use_split_temp_sigmoid=use_split_temp_sigmoid,
                t_ratio=t_ratio,
                t_smooth=t_smooth,
                ratio_prob_mode=ratio_prob_mode,
                min_chunk_dt=min_chunk_dt,
                target_ratio=target_ratio,
                tau_ema_momentum=tau_ema_momentum,
                tau_clamp=tau_clamp,
                calibrate_thresholds=calibrate_thresholds,
                fixed_tau=fixed_tau,
            )
        elif self.router_type == "cosine":
            self.router = CosineRouter(
                d_model=d_model,
                use_split_temp_sigmoid=use_split_temp_sigmoid,
                t_ratio=t_ratio,
                t_smooth=t_smooth,
                ratio_prob_mode=ratio_prob_mode,
            )
        else:
            raise ValueError(
                f"Unsupported router_type={router_type!r}; expected 'cosine' or 'momentum_surprise'."
            )
        self.duration_head = ScalarDurationHead(
            state_dim=d_model, action_dim=macro_action_dim, hidden_dim=duration_hidden_dim
        )
        self.dechunker = ResidualDechunker(
            d_model=d_model,
            action_dim_prev=action_dim_prev,
            num_layers=dec_layers,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
            headdim=headdim,
            ngroups=ngroups,
            chunk_size=chunk_size,
            mamba_backend=mamba_backend,
        )
        # Strictly zero-initialized residuals (Section 4.2 norm balance & zero-init discipline)
        self.zero_proj_in = _zero_init_linear(d_model, d_model)
        self.zero_proj_adaln = _zero_init_linear(d_model, d_prev)

    @property
    def tau(self) -> torch.Tensor:
        """Non-trainable registered routing threshold buffer aliased from router.tau."""
        tau_buf = getattr(self.router, "tau", None)
        if torch.is_tensor(tau_buf):
            return tau_buf
        return torch.tensor(0.5, device=self.router.W_q.weight.device, dtype=torch.float32)

    def hnet_parameters(self):
        """Parameters belonging to H-Net outer routing/dechunking (stage-specific higher LR)."""
        for module in (
            self.outer_encoder,
            self.router,
            self.dechunker,
            self.zero_proj_in,
            self.zero_proj_adaln,
        ):
            yield from module.parameters()

    def wm_parameters(self):
        """Parameters belonging to upper world-model head (duration head)."""
        yield from self.duration_head.parameters()


def _gather_1d_scores_to_rank0(
    local_scores: torch.Tensor,
    device: torch.device,
) -> torch.Tensor:
    """Gather variable-length 1D float32 score tensors across all DDP ranks onto rank 0."""
    scores_dev = local_scores.to(device=device, dtype=torch.float32).reshape(-1)
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return scores_dev.cpu()

    world_size = torch.distributed.get_world_size()
    rank = torch.distributed.get_rank()
    n_local = torch.tensor([scores_dev.numel()], device=device, dtype=torch.long)
    size_list = [torch.zeros_like(n_local) for _ in range(world_size)]
    torch.distributed.all_gather(size_list, n_local)
    sizes = [int(s.item()) for s in size_list]
    max_n = max(sizes) if sizes else 0
    if max_n == 0:
        return torch.empty(0, dtype=torch.float32)

    if scores_dev.numel() < max_n:
        padded = F.pad(scores_dev, (0, max_n - scores_dev.numel()))
    else:
        padded = scores_dev
    gathered = [torch.empty(max_n, device=device, dtype=torch.float32) for _ in range(world_size)]
    torch.distributed.all_gather(gathered, padded)
    if rank != 0:
        return torch.empty(0, dtype=torch.float32)
    chunks = [g[:sz].cpu() for g, sz in zip(gathered, sizes) if sz > 0]
    return torch.cat(chunks, dim=0) if chunks else torch.empty(0, dtype=torch.float32)


def _slice_batch_dict(batch: dict, take: int) -> dict:
    sliced = {}
    for k, v in batch.items():
        if torch.is_tensor(v) and v.ndim >= 1:
            sliced[k] = v[:take]
        else:
            sliced[k] = v
    return sliced


@torch.no_grad()
def _collect_level1_calibration_streams(
    model: nn.Module,
    dataloader_or_batches: Iterable[dict],
    *,
    num_clips: int | None,
    normalize_batch: Callable[[dict], None] | None,
    device: torch.device,
) -> list[dict[str, torch.Tensor | None]]:
    """Run Level-1 encoding once across calibration batches and cache compact CPU embeddings."""
    streams: list[dict[str, torch.Tensor | None]] = []
    clips_seen = 0
    for raw_batch in dataloader_or_batches:
        if num_clips is not None and clips_seen >= int(num_clips):
            break
        batch_dev = {
            k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in raw_batch.items()
        }
        if normalize_batch is not None:
            normalize_batch(batch_dev)

        level_info = model._collect_level_info(batch_dev, 1)
        pixels = level_info["pixels"]
        B = int(pixels.size(0))
        if num_clips is not None and clips_seen + B > int(num_clips):
            take = int(num_clips) - clips_seen
            level_info = _slice_batch_dict(level_info, take)
            pixels = level_info["pixels"]
            B = take
        if B <= 0:
            break

        T1 = int(pixels.size(1))
        vm1 = level_info.get("valid_mask")
        if vm1 is None:
            vm1 = torch.ones(B, T1, device=device, dtype=torch.bool)
        else:
            vm1 = vm1.to(device=device, dtype=torch.bool)

        l1_in = {"pixels": pixels, "action": level_info["action"], "valid_mask": vm1}
        if "proprio" in level_info:
            l1_in["proprio"] = level_info["proprio"]
        l1_out = model.jepas[0].encode(l1_in, key="pixels")

        streams.append(
            {
                "embed": l1_out["embed_0"].detach().cpu(),
                "pixel_embed": (
                    l1_out["pixel_embed_0"].detach().cpu() if "pixel_embed_0" in l1_out else None
                ),
                "proprio_embed": (
                    l1_out["proprio_embed_0"].detach().cpu()
                    if "proprio_embed_0" in l1_out
                    else None
                ),
                "action": l1_out["action_0"].detach().cpu(),
                "valid_mask": vm1.detach().cpu(),
            }
        )
        clips_seen += B
    return streams


@torch.no_grad()
def _run_stage_pass1_for_calibration(
    model: nn.Module,
    level: int,
    prev_streams: list[dict[str, torch.Tensor | None]],
    device: torch.device,
) -> tuple[torch.Tensor, list[dict[str, torch.Tensor | None]]]:
    """Run Pass-1 encoder + cosine dissimilarity at `level`, returning valid s_cos scores and cache."""
    jepa = model.jepas[level - 1]
    stage = model.get_dc_stage(level)
    uses_proprio = model._level_uses_proprio(level)
    score_chunks: list[torch.Tensor] = []
    cached_batches: list[dict[str, torch.Tensor | None]] = []

    for prev in prev_streams:
        vm_prev = prev["valid_mask"].to(device=device, dtype=torch.bool)
        a_emb_prev = prev["action"].to(device=device)
        B, T_prev = vm_prev.shape

        if uses_proprio:
            enc_in = {
                "state_in": prev["pixel_embed"].to(device=device),
                jepa.encoder.proprio_key: prev["proprio_embed"].to(device=device),
            }
        else:
            enc_in = {"state_in": prev["embed"].to(device=device)}

        enc_out = jepa.encoder.encode_info(
            enc_in, key="state_in", allow_cls_token=True, valid_mask=vm_prev
        )
        y_dense = enc_out["embed"].reshape(B, T_prev, -1)
        y_pixel = (
            enc_out["pixel_embed"].reshape(B, T_prev, -1) if "pixel_embed" in enc_out else None
        )
        y_proprio = (
            enc_out["proprio_embed"].reshape(B, T_prev, -1) if "proprio_embed" in enc_out else None
        )

        a_prev_shifted = shift_prev_actions(a_emb_prev, T_prev)
        h_dense = stage.outer_encoder(y_dense, a_prev_shifted, valid_mask=vm_prev)
        r_out = router_forward_detailed(
            stage.router, h_dense, valid_mask=vm_prev, y_target=y_dense
        )

        if T_prev > 1:
            valid_rest = vm_prev[:, 1:]
            valid_scores = r_out.s_cos[:, 1:][valid_rest]
            if valid_scores.numel() > 0:
                score_chunks.append(valid_scores.float().cpu())

        cached_batches.append(
            {
                "y_dense": y_dense.detach().cpu(),
                "y_pixel": y_pixel.detach().cpu() if y_pixel is not None else None,
                "y_proprio": y_proprio.detach().cpu() if y_proprio is not None else None,
                "h_dense": h_dense.detach().cpu(),
                "s_cos": r_out.s_cos.detach().cpu(),
                "a_emb_prev": a_emb_prev.detach().cpu(),
                "vm_prev": vm_prev.detach().cpu(),
            }
        )

    local_scores = (
        torch.cat(score_chunks, dim=0) if score_chunks else torch.empty(0, dtype=torch.float32)
    )
    return local_scores, cached_batches


@torch.no_grad()
def _chunk_stage_streams_with_tau(
    model: nn.Module,
    level: int,
    cached_batches: list[dict[str, torch.Tensor | None]],
    tau_value: float,
    device: torch.device,
) -> list[dict[str, torch.Tensor | None]]:
    """Apply `tau_value` to cached Pass-1 outputs at `level` to produce inputs for `level + 1`."""
    jepa = model.jepas[level - 1]
    next_streams: list[dict[str, torch.Tensor | None]] = []
    tau_t = torch.tensor(float(tau_value), device=device, dtype=torch.float32)

    for cb in cached_batches:
        y_dense = cb["y_dense"].to(device=device)
        h_dense = cb["h_dense"].to(device=device)
        s_cos = cb["s_cos"].to(device=device, dtype=torch.float32)
        a_emb_prev = cb["a_emb_prev"].to(device=device)
        vm_prev = cb["vm_prev"].to(device=device, dtype=torch.bool)
        B = y_dense.size(0)

        b_raw = (s_cos >= tau_t) & vm_prev
        min_dt = int(getattr(model.get_dc_stage(level).router, "min_chunk_dt", 1))
        b_dense = apply_causal_min_dt(b_raw, vm_prev, min_dt=min_dt)

        gathered = gather_and_pad(y_dense, h_dense, s_cos, b_dense, valid_mask=vm_prev)
        K_l = gathered.z_chk.size(1)

        pix_chk = None
        if cb["y_pixel"] is not None:
            y_pix = cb["y_pixel"].to(device=device)
            idx_p = gathered.t_idx.unsqueeze(-1).expand(-1, -1, y_pix.size(-1))
            pix_chk = (y_pix.gather(1, idx_p) * gathered.chunk_mask.unsqueeze(-1)).detach().cpu()
        pro_chk = None
        if cb["y_proprio"] is not None:
            y_pro = cb["y_proprio"].to(device=device)
            idx_pr = gathered.t_idx.unsqueeze(-1).expand(-1, -1, y_pro.size(-1))
            pro_chk = (y_pro.gather(1, idx_pr) * gathered.chunk_mask.unsqueeze(-1)).detach().cpu()

        a_chk_raw, _ = jepa.action_encoder(
            a_emb_prev, b_dense, gathered.t_idx, gathered.chunk_mask
        )
        if K_l >= 2:
            a_emb_l = jepa.action_embed(a_chk_raw) * gathered.trans_mask.to(
                dtype=a_chk_raw.dtype
            ).unsqueeze(-1)
        else:
            a_emb_l = y_dense.new_zeros((B, 0, y_dense.size(-1)))

        next_streams.append(
            {
                "embed": gathered.z_chk.detach().cpu(),
                "pixel_embed": pix_chk,
                "proprio_embed": pro_chk,
                "action": a_emb_l.detach().cpu(),
                "valid_mask": gathered.chunk_mask.detach().cpu(),
            }
        )
    return next_streams


@torch.no_grad()
def calibrate_router_thresholds(
    model: nn.Module,
    dataloader_or_batches: Iterable[dict],
    *,
    num_clips: int | None = 1024,
    clamp_range: tuple[float, float] = (0.15, 0.75),
    normalize_batch: Callable[[dict], None] | None = None,
    device: torch.device | str | None = None,
) -> dict[int, float]:
    """Sequential outer-to-inner clamped quantile calibration of stage thresholds tau_l (l = 2..L).

    Switches model to eval() under torch.no_grad(), gathers all valid cosine dissimilarity scores
    s_cos (t >= 1) per stage l = 2..L (aggregating across DDP ranks on rank 0), sets
    tau_l = clip(quantile(s_cos, 1 - 1 / N_l), lo, hi), broadcasts stage.tau from rank 0 under DDP,
    and restores every submodule's original train/eval state.
    """
    if not getattr(model, "dynamic_chunking", False) or int(getattr(model, "num_levels", 1)) < 2:
        return {}

    lo, hi = float(clamp_range[0]), float(clamp_range[1])
    if lo > hi:
        raise ValueError(f"Invalid threshold_clamp={clamp_range}: low must be <= high")

    dev = (
        torch.device(device)
        if device is not None
        else next(model.parameters()).device
    )
    is_dist = torch.distributed.is_available() and torch.distributed.is_initialized()
    rank = torch.distributed.get_rank() if is_dist else 0

    # Check whether split-temp sigmoid is enabled; legacy mode keeps tau fixed at 0.5
    if not any(
        bool(getattr(model.get_dc_stage(lvl).router, "use_split_temp_sigmoid", False))
        for lvl in range(2, int(model.num_levels) + 1)
    ):
        logger.warning(
            "calibrate_router_thresholds skipped because use_split_temp_sigmoid=False (legacy tau=0.5)."
        )
        return {
            lvl: float(model.get_dc_stage(lvl).tau.item())
            for lvl in range(2, int(model.num_levels) + 1)
        }

    saved_modes = [(m, m.training) for m in model.modules()]
    calibrated: dict[int, float] = {}
    try:
        model.eval()
        streams = _collect_level1_calibration_streams(
            model,
            dataloader_or_batches,
            num_clips=num_clips,
            normalize_batch=normalize_batch,
            device=dev,
        )

        for level in range(2, int(model.num_levels) + 1):
            stage = model.get_dc_stage(level)
            _, cached_batches = _run_stage_pass1_for_calibration(
                model, level, streams, dev
            )
            s_local_2d, vm_local_2d = _stack_cached_2d_scores(cached_batches, dev)
            s_all_2d, vm_all_2d = _pad_and_gather_2d_scores(
                s_local_2d, vm_local_2d, dev, rank0_only=True
            )

            if rank == 0:
                if not bool(getattr(stage.router, "use_split_temp_sigmoid", True)):
                    tau_val = 0.5
                else:
                    min_dt = int(getattr(stage.router, "min_chunk_dt", 1))
                    tau_val = solve_post_debounce_tau(
                        s_all_2d,
                        vm_all_2d,
                        target_rate=1.0 / float(stage.target_ratio),
                        min_chunk_dt=min_dt,
                        clamp_range=(lo, hi),
                        fallback_tau=float(stage.tau.item()),
                    )
                stage.router.tau.fill_(tau_val)

            if is_dist:
                torch.distributed.broadcast(stage.tau, src=0)

            tau_final = float(stage.tau.item())
            calibrated[level] = tau_final
            if level < int(model.num_levels):
                streams = _chunk_stage_streams_with_tau(
                    model, level, cached_batches, tau_final, dev
                )
    finally:
        for m, was_training in saved_modes:
            m.train(was_training)

    return calibrated


@torch.no_grad()
def calibrate_eval_thresholds(
    model: nn.Module,
    dataloader_or_batches: Iterable[dict] | None,
    *,
    multiplier: float = 1.0,
    num_clips: int | None = None,
    normalize_batch: Callable[[dict], None] | None = None,
    device: torch.device | str | None = None,
    apply_to_model: bool = True,
) -> dict[int, float]:
    """Offline validation calibration of inference thresholds tau_eval for wakeup-rate multiplier r.

    Args:
        model: Frozen NadiJEPA HJEPA checkpoint.
        dataloader_or_batches: Validation clips (may be None when multiplier == 1.0).
        multiplier: Nominal wakeup-rate multiplier r (recommended [0.75, 1.20]; warns outside [0.7, 1.4]).
        num_clips: Optional cap on validation clips processed.
        normalize_batch: Optional uint8 image normalizer matching training.
        device: Target compute device (defaults to model parameter device).
        apply_to_model: If True, writes tau_eval onto each stage's router via set_eval_tau().
    Returns:
        dict mapping 1-based upper level l -> float tau_l^eval.
    """
    if not getattr(model, "dynamic_chunking", False) or int(getattr(model, "num_levels", 1)) < 2:
        return {}

    r = float(multiplier)
    if r <= 0.0:
        raise ValueError(f"threshold_multiplier r must be > 0, got {multiplier}")
    if r < 0.7 or r > 1.4:
        logger.warning(
            "Inference threshold_multiplier r=%.3f is outside recommended [0.7, 1.4] range; "
            "chunk spans may drift out of distribution.",
            r,
        )

    if r == 1.0:
        eval_taus: dict[int, float] = {}
        for level in range(2, int(model.num_levels) + 1):
            stage = model.get_dc_stage(level)
            tau_val = float(stage.tau.item())
            eval_taus[level] = tau_val
            if apply_to_model:
                stage.router.set_eval_tau(None)
                if hasattr(stage.router, "set_eval_duration_scale"):
                    stage.router.set_eval_duration_scale(None)
        return eval_taus

    if dataloader_or_batches is None:
        raise ValueError(
            "calibrate_eval_thresholds requires validation batches when multiplier != 1.0."
        )

    dev = (
        torch.device(device)
        if device is not None
        else next(model.parameters()).device
    )
    saved_modes = [(m, m.training) for m in model.modules()]
    eval_taus = {}
    try:
        model.eval()
        streams = _collect_level1_calibration_streams(
            model,
            dataloader_or_batches,
            num_clips=num_clips,
            normalize_batch=normalize_batch,
            device=dev,
        )

        for level in range(2, int(model.num_levels) + 1):
            stage = model.get_dc_stage(level)
            tau_train = float(stage.tau.item())
            min_dt = int(getattr(stage.router, "min_chunk_dt", 1))
            _, cached_batches = _run_stage_pass1_for_calibration(
                model, level, streams, dev
            )
            s_2d, vm_2d = _stack_cached_2d_scores(cached_batches, dev)
            if s_2d.size(0) > 0 and s_2d.size(1) > 1 and bool(vm_2d[:, 1:].any().item()):
                f_base = measure_post_debounce_rate(s_2d, vm_2d, tau_train, min_chunk_dt=min_dt)
                max_f = (1.0 / float(min_dt) - 1e-3) if min_dt > 1 else 0.95
                target_f = float(min(max_f, max(0.05, r * f_base)))
                tau_eval = solve_post_debounce_tau(
                    s_2d,
                    vm_2d,
                    target_rate=target_f,
                    min_chunk_dt=min_dt,
                    clamp_range=(0.0, 1.0),
                    fallback_tau=tau_train,
                )
                f_eval = measure_post_debounce_rate(s_2d, vm_2d, tau_eval, min_chunk_dt=min_dt)
                dur_scale = float(f_base / max(f_eval, 1e-4)) if f_base > 0.0 else (1.0 / r)
            else:
                tau_eval = tau_train
                dur_scale = 1.0 / r

            eval_taus[level] = tau_eval
            if apply_to_model:
                stage.router.set_eval_tau(tau_eval)
                if hasattr(stage.router, "set_eval_duration_scale"):
                    stage.router.set_eval_duration_scale(dur_scale)

            if level < int(model.num_levels):
                streams = _chunk_stage_streams_with_tau(
                    model, level, cached_batches, tau_eval, dev
                )
    finally:
        for m, was_training in saved_modes:
            m.train(was_training)

    return eval_taus

