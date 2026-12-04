"""NadiJEPA Dynamic Chunking modules (Pass 1 bottom-up chunking & Pass 2 dechunking).

Implements H-Net's end-to-end Dynamic Chunking adapted to rectangular padded batches
with boolean masks and native PyTorch SDPA (zero jagged cu_seqlens / varlen kernels).
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .mamba2_wrapper import BackendType, Mamba2Cache, Mamba2Stack, RMSNorm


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


class CosineRouter(nn.Module):
    """Pure H-Net cosine dissimilarity router operating in float32."""

    def __init__(self, d_model: int, eps: float = 1e-6):
        super().__init__()
        self.d_model = int(d_model)
        self.eps = float(eps)
        self.W_q = nn.Linear(self.d_model, self.d_model, bias=False)
        self.W_k = nn.Linear(self.d_model, self.d_model, bias=False)
        # Identity initialization makes initial cosine dissimilarity track raw representational change
        nn.init.eye_(self.W_q.weight)
        nn.init.eye_(self.W_k.weight)

    def forward(
        self,
        h: torch.Tensor,
        valid_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            h: (B, T, d_model) contextual features from OuterMambaEncoder.
            valid_mask: Optional boolean mask (B, T).
        Returns:
            p: (B, T) boundary probabilities in [0, 1] (float32), with p[:, 0] = 1.0.
            b: (B, T) boolean boundary indicators (b = (p >= 0.5) & valid_mask, b[:, 0] = m[:, 0]).
        """
        B, T, _ = h.shape
        device_type = h.device.type if h.device.type in ("cuda", "cpu") else "cpu"
        vm = (
            torch.ones(B, T, device=h.device, dtype=torch.bool)
            if valid_mask is None
            else valid_mask.to(device=h.device, dtype=torch.bool)
        )

        with torch.amp.autocast(device_type=device_type, enabled=False):
            h_f = h.float()
            q = F.linear(h_f, self.W_q.weight.float())
            k = F.linear(h_f, self.W_k.weight.float())
            q_norm = q / (q.norm(p=2, dim=-1, keepdim=True) + self.eps)
            k_norm = k / (k.norm(p=2, dim=-1, keepdim=True) + self.eps)

            p0 = torch.ones(B, 1, device=h.device, dtype=torch.float32)
            if T > 1:
                cos_sim = (q_norm[:, 1:] * k_norm[:, :-1]).sum(dim=-1)
                p_rest = (0.5 * (1.0 - cos_sim)).clamp(0.0, 1.0)
                p = torch.cat([p0, p_rest], dim=1)
            else:
                p = p0

            p = p * vm.float()

        b = (p >= 0.5) & vm
        b[:, 0] = vm[:, 0]
        return p, b

    def step(
        self,
        h_t: torch.Tensor,
        k_prev: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Single-step online router evaluation.

        Args:
            h_t: (B, d_model)
            k_prev: Optional (B, d_model) unit-normalized previous key (None at t = 0).
        Returns:
            p_t: (B,) float32 probability in [0, 1]
            b_t: (B,) bool boundary indicator
            k_t: (B, d_model) float32 unit-normalized key for next step
        """
        B = h_t.size(0)
        device_type = h_t.device.type if h_t.device.type in ("cuda", "cpu") else "cpu"
        with torch.amp.autocast(device_type=device_type, enabled=False):
            h_f = h_t.float()
            q_t = F.linear(h_f, self.W_q.weight.float())
            k_t = F.linear(h_f, self.W_k.weight.float())
            q_norm = q_t / (q_t.norm(p=2, dim=-1, keepdim=True) + self.eps)
            k_norm = k_t / (k_t.norm(p=2, dim=-1, keepdim=True) + self.eps)
            if k_prev is None:
                p_t = torch.ones(B, device=h_t.device, dtype=torch.float32)
                b_t = torch.ones(B, device=h_t.device, dtype=torch.bool)
            else:
                cos_sim = (q_norm * k_prev.float()).sum(dim=-1)
                p_t = (0.5 * (1.0 - cos_sim)).clamp(0.0, 1.0)
                b_t = p_t >= 0.5
        return p_t, b_t, k_norm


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
        self.out_proj = nn.Linear(self.d_model, self.output_dim)
        self.final_ln = nn.LayerNorm(self.output_dim, elementwise_affine=True, eps=1e-6)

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
    """H-Net compression ratio loss L_ratio^(l) in float32 (excluding forced t=0).

    Returns:
        loss: scalar float32 tensor
        emp_rate: scalar float32 empirical boundary rate F_l (detached)
    """
    N = float(target_ratio)
    if N <= 1.0:
        raise ValueError(f"target_ratio N must be > 1.0, got {target_ratio}")
    B, T = p.shape
    device_type = p.device.type if p.device.type in ("cuda", "cpu") else "cpu"
    is_dist = torch.distributed.is_available() and torch.distributed.is_initialized()
    with torch.amp.autocast(device_type=device_type, enabled=False):
        if T <= 1:
            vm = None
            denom = p.new_tensor(0.0, dtype=torch.float32)
            F_sum = p.new_tensor(0.0, dtype=torch.float32)
        else:
            vm = (
                torch.ones(B, T - 1, device=p.device, dtype=torch.float32)
                if valid_mask is None
                else valid_mask[:, 1:].to(device=p.device, dtype=torch.float32)
            )
            denom = vm.sum()
            F_sum = (vm * b[:, 1:].float()).sum()
        if is_dist:
            with torch.no_grad():
                stats = torch.stack([F_sum.detach(), denom.detach()])
                torch.distributed.all_reduce(stats)
                F_l = stats[0] / stats[1].clamp_min(1.0)
        else:
            F_l = F_sum / denom.clamp_min(1.0)
        if T <= 1 or float(denom.item()) <= 0.0:
            return p.float().sum() * 0.0, F_l.detach()
        G_l = (vm * p[:, 1:].float()).sum() / denom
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
    ):
        super().__init__()
        self.level = int(level)
        self.d_model = int(d_model)
        self.d_prev = int(d_prev)
        self.target_ratio = float(target_ratio)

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
        self.router = CosineRouter(d_model=d_model)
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

