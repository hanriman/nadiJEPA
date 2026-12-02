# NadiJEPA Architecture & Codebase Map

This guide maps every component of **NadiJEPA** to its exact module in the repository, documenting the two-pass recursive U-Net dataflow, dual-backend Mamba-2 portability, stop-gradient / DDP guarantees, and event-space planner mechanics.

---

## 1. Repository Module Map

| Layer | File | Key Symbols & Responsibilities |
| :--- | :--- | :--- |
| **Dual-Backend Mamba-2** | `h_jepa/models/mamba2_wrapper.py` | `PurePyTorchMamba2`, `Mamba2Block`, `Mamba2Stack`, `Mamba2Cache`, `RMSNorm`, `resolve_mamba_backend`. Weight-compatible pure-PyTorch chunked SSD scan (`float32` state) + `mamba_ssm.Mamba2` CUDA auto-dispatch. |
| **Dynamic Chunking (Pass 1 & 2)** | `h_jepa/models/dynamic_chunking.py` | `OuterMambaEncoder` ($\mathcal{E}_{\text{hnet}}^{(\ell)}$), `CosineRouter` ($W_q, W_k$), `gather_and_pad`, `CausalSegmentActionPooler` ($A^{(\ell)}$), `ScalarDurationHead` ($D^{(\ell)}$), `ResidualDechunker` ($\mathcal{D}_{\text{hnet}}^{(\ell)}$), `DynamicChunkStage`, `compression_ratio_loss`, `log_duration_loss`. |
| **Hierarchical Container** | `h_jepa/models/hjepa.py` | `HJEPA`: hosts `forward_dynamic_chunking()` (Pass 1 bottom-up + Pass 2 top-down), `encode_pointwise_all_levels()`, and backward-compatible `encode_hierarchical()` (baseline + Arm 1b masked fixed-stride). |
| **Per-Level JEPA & Buffers** | `h_jepa/models/jepa.py` | `JEPA`, `ProjectedEncoder`, `FusionEncoder`, `ProjectedPredictor`: valid-only masked encoding (preserves `BatchNorm1d` purity), explicit `attn_mask` forwarding, and pre-allocated fixed-shape `(4000, A_emb)` + `(4000,)` empirical ring buffers (`queue_len`, `queue_ptr`). |
| **Predictor & Masked SDPA** | `h_jepa/models/predictors/predictors.py`, `h_jepa/models/module.py` | `ARPredictor` (`max_seq_len=32`, optional `use_rope`), `Attention` (`is_causal=False` when `attn_mask` is passed), `build_causal_padding_mask`, `apply_rope_1d`. |
| **ViT Encoder** | `h_jepa/models/encoders/hf_vit.py` | `create_hf_vit`: `use_mask_token=False` (eliminates unused param for DDP) and `grad_checkpointing: auto \| true \| false` (`use_reentrant=False` on `< 60 GB` GPUs). |
| **Losses & Diagnostics** | `h_jepa/loss.py` | `SIGReg` (`float32`, rank-0 projection broadcast, single coalesced `no_grad` `all_reduce` + valid-count-weighted STE `W * n_r / N`), `compute_effective_rank` (uncentered RankMe), `sadl_supply_loss`. |
| **Forward Wiring & Factory** | `h_jepa/hjepa_utils.py`, `h_jepa/main_hjepa.py` | `create_world_model`, `hjepa_forward`, `_nadijepa_forward`, `build_hjepa_param_groups` (stage-specific LRs), `16-mixed` 5-step NaN guard, non-persistent `val` loader, atomic rank-0 artifact writes. |
| **Variable-Length HDF5 Loader** | `stable_worldmodel/data/dataset.py` | Fork-safe `HDF5Dataset` (`_h5_pid`, `__getstate__`, close after `merge_col`), per-frame indexed HDF5 reads, `variable_length=True` (`max_level1_frames=32`, `min_level1_frames=4`, `clip_start_stride`). |
| **Event-Space Planner** | `h_jepa/nadi_solver.py`, `h_jepa/hierarchical_solver.py` | `NadiHierarchicalSolver`, `NadiLevelCostModel`, `LevelInferenceCache`, `compute_soft_arrival_cost`; auto-dispatched from `build_hierarchical_solver` when `model.dynamic_chunking` is `True`. |
| **Evaluation & Probing** | `h_jepa/planning_eval.py`, `scripts/probe_latents.py` | Sharded chunked planning eval (`+eval.num_shards`, `+eval.shard_idx`, atomic writes) and Offline 3-in-1 Latent X-Ray + GD Landscape Audit. |

---

## 2. Two-Pass Recursive U-Net Dataflow

```mermaid
flowchart TB
    subgraph P1["Pass 1: Bottom-Up Encoding & Dynamic Chunking (ℓ = 1 → L)"]
        O["o_{0:T1-1}, a_{0:T1-2}, m^(1)"] --> E1["Pointwise ViT-Tiny E^(1) + A^(1)"]
        E1 --> Z1["Z^(1) [B, T1, d], A^(1) [B, T1, d]"]
        Z1 --> El["Pointwise MLP E^(ℓ) → Y^(ℓ)"]
        El --> Eenc["2-Layer Causal Mamba-2 E_hnet^(ℓ) on RMSNorm(sg[Y^(ℓ)], sg[A_prev^(ℓ-1)])"]
        Eenc --> Router["float32 CosineRouter → p^(ℓ), b^(ℓ) = (p ≥ 0.5) ∧ m^(ℓ-1)"]
        Router --> Gather["Vectorized gather_and_pad → Z^(ℓ), H_chk^(ℓ), p_chk^(ℓ), m^(ℓ), Δt^(ℓ)"]
        Router --> ActPool["1-Layer CausalSegmentActionPooler A^(ℓ) (SDPA is_causal=False) → A^(ℓ)"]
    end

    subgraph P2["Pass 2: Top-Down Prediction, Dechunking & AdaLN (ℓ = L → 1)"]
        Gather --> Fl["Masked Causal ARPredictor F^(ℓ) (+ optional zero_proj_in(H_chk^(ℓ)))"]
        ActPool --> Fl
        Fl --> EMA["Causal EMA Smooth ū^(ℓ) (float32) + STE Causal Upsample z̃^(ℓ)"]
        EMA --> Dec["1-Layer Causal Mamba-2 D_hnet^(ℓ) + zero_proj_dec → c^(ℓ → ℓ-1)"]
        Dec --> Ldec["L_dechunk^(ℓ) = MaskedMSE(c^(ℓ → ℓ-1), sg[Y^(ℓ)])"]
        Dec --> AdaLN["zero_proj_adaln(c^(ℓ → ℓ-1)) → F^(ℓ-1) AdaLN conditioning"]
    end
```

### Non-Negotiable Invariants
1. **Pointwise upper state space ($w_\ell = 1$):** Every upper encoder $E^{(\ell)}$ is an action-free pointwise MLP, so standalone test-time goal frames encode identically to batched frames (`encode_pointwise_all_levels` matches batched encoding to `< 1e-6`).
2. **Rectangular padded batching + native SDPA:** Zero jagged `cu_seqlens` packing and zero custom `flash_attn_varlen_func` kernels. Every masked attention call passes explicit boolean `attn_mask` with `is_causal=False` and forced `True` diagonals to prevent all-masked NaN rows.
3. **Strict causality:** Perturbing frame/action $t+1$ produces zero causal leakage into Pass-1 ($h_{\le t}, p_{\le t}, b_{\le t}, a_{\le t}^{\text{pref}}$) or Pass-2 ($\bar{u}_{\le k(t)}, c_{\le t}, \hat{z}_{\le t}$).
4. **Stop-gradient isolation:** $\mathcal{L}_{\text{dechunk}}^{(\ell)}$ and $\mathcal{L}_{\text{ratio}}^{(\ell)}$ train only the H-Net routing/dechunking stack and have **identically zero** gradient into $E^{(1 \dots \ell)}$.

---

## 3. Dual-Backend Mamba-2 Portability

`h_jepa/models/mamba2_wrapper.py` exposes `mamba_backend: auto | cuda | pytorch`:
- **`cuda`:** Auto-selected on Ampere+ GPUs (Colab `L4`/`A100`, Linux `A100`/`H100`) when `mamba_ssm` imports cleanly.
- **`pytorch`:** Auto-selected on Kaggle `T4` (Turing SM 7.5), CPU, or macOS. Uses a pure-PyTorch chunked Structured State Space Duality (SSD) scan in `float32` with identical parameter names (`in_proj`, `conv1d`, `dt_bias`, `A_log`, `D`, `norm.weight`, `out_proj`), so checkpoints transfer seamlessly between Kaggle, Colab, and clusters.
- **Default Mamba-2 hyperparameters:** `d_state=64`, `headdim=64`, `expand=2`, `d_conv=4`, `ngroups=1`, 2-layer outer encoder, 1-layer residual dechunker (all Hydra-configurable under `nadijepa.*` or `level{l}.dc.*`).

---

## 4. DDP & Masked `SIGReg` Math

Under `DDP(find_unused_parameters=False)`:
- **`SIGReg` (`h_jepa/loss.py`):** Runs in `float32`, broadcasts the random projection matrix $A$ from rank 0, packs `[n_r, n_r * cos_r, n_r * sin_r]` into a single `with torch.no_grad(): dist.all_reduce(...)`, and scales each rank's straight-through surrogate by `W * n_r / N_global`. This eliminates PyTorch 2.7 `c10d::allreduce_` autograd warnings and preserves exact global-batch gradient parity (`< 1e-5`) even when ranks hold uneven numbers of valid dynamic chunks.
- **Degenerate $K_\ell = 1$ batches & disabled ablation arms:** When a batch fires zero upper transitions ($K_\ell = 1$) or disables optional projections (`use_topdown_adaln=false`, `use_chunk_context_residual=false`, `dechunk_weight=0.0`), `_nadijepa_forward` attaches a zero-weighted parameter touch (`0.0 * sum(p.sum())`) to `total_loss` so DDP never stalls waiting for gradients.
- **Fixed-shape ring buffers:** `JEPA` pre-allocates `(4000, A_emb)` `latent_action_queue` and `(4000,)` `duration_queue` alongside scalar `queue_len` and `queue_ptr`, preventing DDP `broadcast_buffers` and strict `load_state_dict` shape clashes.

---

## 5. Event-Space Planner & Cascading Wakeup

In `h_jepa/nadi_solver.py`:
- **Persistent caches (`LevelInferenceCache`):** Maintained per upper level $\ell \ge 2$ (`enc_cache`, `dec_cache`, `k_prev`, `h_cur`, `u_bar_cur`, `c_cur`, `a_exec_buf`, active `subgoal`, `target_macro_action`, `expected_dur`, `tau_plan`, `elapsed`).
- **Train–test parity:** Candidate rollouts clone `dec_cache` and expand across $S$ samples (`dec_cache.detach_clone().expand_batch(S)`), stepping $\mathcal{D}_{\text{hnet}}^{(\ell)}$ with constant $\bar{u}_{\text{cur}}^{(\ell)}$ and candidate actions $a_{0:\tau-1}^{(\ell-1)}$.
- **Smooth Gaussian-prior Soft-Arrival Cost:** Evaluates all prefix macro-actions in one causal pass of $A^{(\ell)}([\operatorname{sg}[a_{\text{exec}}], a_{\text{cand}}])$ and weights state + action errors via `softmax(log_pi - d_tau / tau_temp)` ($\sigma_{\text{dur}} = 1.5, \tau_{\text{temp}} = 0.25, \beta_1 = 0.2$ on Push-T).
- **Cascading wakeup:** After executing one Level-1 block (5 env steps), levels step bottom-up ($\ell = 2 \dots L$); if level $\ell$ does not trigger (router $p \ge 0.5$, scheduled $e \ge \tau_{\text{plan}}$, or optional slow-space surprise $\kappa = 3.0$), cascading stops immediately and all levels $> \ell$ remain asleep. Setting `nadi_plan.every_step_replan=true` enables Ablation Arm 5.
