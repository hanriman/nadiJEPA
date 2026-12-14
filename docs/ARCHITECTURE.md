# NadiJEPA Architecture & Codebase Map

This guide maps every component of **NadiJEPA** to its exact module in the repository, documenting the two-pass recursive U-Net dataflow, dual-backend Mamba-2 portability, stop-gradient / DDP guarantees, and event-space planner mechanics.

---

## 1. Repository Module Map

| Layer | File | Key Symbols & Responsibilities |
| :--- | :--- | :--- |
| **Dual-Backend Mamba-2** | `h_jepa/models/mamba2_wrapper.py` | `PurePyTorchMamba2`, `Mamba2Block`, `Mamba2Stack`, `Mamba2Cache`, `RMSNorm`, `_mamba2_step_differentiable`, `resolve_mamba_backend`. Weight-compatible pure-PyTorch chunked SSD scan (`float32` state) + `mamba_ssm.Mamba2` CUDA auto-dispatch with automatic differentiable single-step fallback during GD planning. |
| **Dynamic Chunking (Pass 1 & 2)** | `h_jepa/models/dynamic_chunking.py` | `OuterMambaEncoder` ($\mathcal{E}_{\text{hnet}}^{(\ell)}$), `MomentumSurpriseRouter` (v3 default: 1-step action-free predictor $\hat{y}_t = \text{pred}(h_{t-1})$, angular surprise $\sin(\theta/2)$, causal `min_chunk_dt=2` debounce, DDP-synced EMA quantile `tau`), legacy `CosineRouter`, `router_forward_detailed`/`router_step`, `gather_and_pad`, `CausalSegmentActionPooler` ($A^{(\ell)}$ with `final_ln=False` + `pre_out_ln` 4-DOF readout), `ScalarDurationHead` ($D^{(\ell)}$), `ResidualDechunker` ($\mathcal{D}_{\text{hnet}}^{(\ell)}$), `DynamicChunkStage`, DDP-global `compression_ratio_loss`, `log_duration_loss`. |
| **Hierarchical Container** | `h_jepa/models/hjepa.py` | `HJEPA`: hosts `forward_dynamic_chunking()` (Pass 1 bottom-up + Pass 2 top-down), `encode_pointwise_all_levels()`, and backward-compatible `encode_hierarchical()` (baseline + Arm 1b masked fixed-stride). |
| **Per-Level JEPA & Buffers** | `h_jepa/models/jepa.py` | `JEPA`, `ProjectedEncoder` (optional `encode_chunk_size` chunk-checkpointed image backbone preserving full-batch `BatchNorm1d` projector parity), `FusionEncoder`, `ProjectedPredictor`: valid-only masked encoding AND masked predictor projection across all levels, explicit `attn_mask` forwarding, valid-transition-filtered Arm 1b ring-buffer updates, and pre-allocated fixed-shape `(4000, A_emb)` + `(4000,)` empirical ring buffers (`queue_len`, `queue_ptr`). |
| **Predictor & Masked SDPA** | `h_jepa/models/predictors/predictors.py`, `h_jepa/models/module.py` | `ARPredictor` (`max_seq_len=32`, `use_rope: true` on Arm 1b & NadiJEPA configs), `CausalTransformerPredictor` (optional `attn_mask` with `is_causal=False` when masked), `Attention` (`is_causal=False` when `attn_mask` is passed), `build_causal_padding_mask`, `apply_rope_1d`, `build_projector` (configurable `norm: batchnorm \| layernorm \| none`; Arm 1b & NadiJEPA use `BatchNorm1d` + `BatchNormRefreshCallback` to avoid both Step-0 static-background collapse and Ep 0–5 eval drift). |
| **ViT Encoder** | `h_jepa/models/encoders/hf_vit.py` | `create_hf_vit`, `resolve_vit_encode_chunk_size`: `use_mask_token=False` (eliminates unused param for DDP) and `grad_checkpointing: auto \| true \| false` (resolves to `encode_chunk_size=128` outer chunk checkpointing with inner layer checkpointing off on `< 60 GB` GPUs under `auto`). |
| **Losses & Diagnostics** | `h_jepa/loss.py` | `SIGReg` (`float32`, rank-0 projection broadcast, per-timestep masked Epps–Pulley matching baseline `(T, B, D)` scale with `T_max` sync & single coalesced `no_grad` `all_reduce`), `compute_effective_rank` (uncentered RankMe with `torch.isfinite` + cuSOLVER `RuntimeError` guard), `sadl_supply_loss`. |
| **Forward Wiring & Factory** | `h_jepa/hjepa_utils.py`, `h_jepa/main_hjepa.py`, `h_jepa/utils.py` | `create_world_model` (`_resolve_encoder_chunking`, `ratio_prob_mode`, `calibrate_thresholds`), `hjepa_forward`, `_nadijepa_forward`, `_finalize_fit_output` (drops `pixels*` and detaches non-`loss` tensors during both `"fit"` and `"validate"`), `build_hjepa_param_groups` (stage-specific LRs), `calibrate_router_thresholds` & `calibrate_eval_thresholds` (sequential outer-to-inner DDP-synced calibration), `RouterThresholdCalibrationCallback` (Step 0 + optional `recalibrate_epoch`, `null` under v3 `tau_ema_momentum > 0`, `[0.01, 0.90]` clamp, resume-safe), `GradClipModule` (deferred `16-mixed` AMP `GradScaler` clipping in `on_before_optimizer_step()` + between-step `gc.collect()` guard in `on_train_batch_start()`), per-step `_check_finite_step_losses` 5-step `16-mixed` guard before `erank`, `_build_val_dataloader` deterministic seeded `Subset` permutation (episode-mixed, DDP-safe), non-persistent `val` loader, atomic rank-0 artifact writes. |
| **Variable-Length HDF5 Loader** | `stable_worldmodel/data/dataset.py` | Fork-safe `HDF5Dataset` (`_h5_pid`, `__getstate__`, close after `merge_col`), per-frame indexed HDF5 reads, `variable_length=True` (`max_level1_frames=16` at $L=2$, `24` at $L=3$, `min_level1_frames=4`, phase-rotated `clip_start_stride=3` using `ep % stride` with exact-span `0` fallback for 0% rejection and full phase coverage). |
| **Event-Space Planner** | `h_jepa/nadi_solver.py`, `h_jepa/hierarchical_solver.py` | `NadiHierarchicalSolver`, `NadiLevelCostModel`, `LevelInferenceCache`, `compute_soft_arrival_cost`; auto-dispatched from `build_hierarchical_solver` when `model.dynamic_chunking` is `True`. |
| **Evaluation & Probing** | `h_jepa/planning_eval.py`, `scripts/probe_latents.py` | Sharded chunked planning eval (`+eval.num_shards`, `+eval.shard_idx`, atomic writes, `nadi_plan.threshold_multiplier` eval calibration + persisted `eval_taus`) and Offline 3-in-1 Latent X-Ray + GD Landscape Audit (motion/turn/pause `motion_alignment` & `dt1_fraction`, Push-T contact alignment, and FourRoom distractor-teleport boundary rate [`distractor_teleport_immunity`]). |

---

## 2. Two-Pass Recursive U-Net Dataflow

```mermaid
flowchart TB
    subgraph P1["Pass 1: Bottom-Up Encoding & Dynamic Chunking (ℓ = 1 → L)"]
        O["o_{0:T1-1}, a_{0:T1-2}, m^(1)"] --> E1["Pointwise ViT-Tiny E^(1) + A^(1)"]
        E1 --> Z1["Z^(1) [B, T1, d], A^(1) [B, T1, d]"]
        Z1 --> El["Pointwise MLP E^(ℓ) → Y^(ℓ)"]
        El --> Eenc["2-Layer Causal Mamba-2 E_hnet^(ℓ) on RMSNorm(sg[Y^(ℓ)], sg[A_prev^(ℓ-1)])"]
        Eenc --> Router["float32 MomentumSurpriseRouter (y_hat(h_{t-1}) angular sin(θ/2), EMA τ, causal min_dt=2) / legacy CosineRouter"]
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
- **`cuda`:** Auto-selected on Ampere+ GPUs (Colab `L4`/`A100`, Linux `A100`/`H100`) when `mamba_ssm` imports cleanly. Uses fused `mamba_ssm.Mamba2` forward and `@torch.no_grad()` `step()` kernels, and automatically dispatches to `_mamba2_step_differentiable` (reading the exact same parameters) whenever `torch.is_grad_enabled()` inside test-time GD planning.
- **`pytorch`:** Auto-selected on Kaggle `T4` (Turing SM 7.5), CPU, or macOS. Uses a pure-PyTorch chunked Structured State Space Duality (SSD) scan in `float32` with identical parameter names (`in_proj`, `conv1d`, `dt_bias`, `A_log`, `D`, `norm.weight`, `out_proj`), so checkpoints transfer seamlessly between Kaggle, Colab, and clusters.
- **Default Mamba-2 hyperparameters:** `d_state=64`, `headdim=64`, `expand=2`, `d_conv=4`, `ngroups=1`, 2-layer outer encoder, 1-layer residual dechunker (all Hydra-configurable under `nadijepa.*` or `level{l}.dc.*`).

---

## 4. DDP, 16-Mixed AMP & Masked `SIGReg` Math

Under `DDP(find_unused_parameters=False)` and `16-mixed` / `bf16-mixed` AMP:
- **`16-mixed` AMP gradient clipping (`GradClipModule`):** Under `16-mixed` (`precision_plugin.scaler is not None`), `spt.Module.training_step()` invokes `clip_gradients()` before `opt.step()`, while gradients are still multiplied by `GradScaler`'s loss scale (e.g., `65536x`). `GradClipModule` intercepts `clip_gradients()` when a `GradScaler` is active and defers clipping to `on_before_optimizer_step()`, ensuring `clip_grad_norm_` (both global and `grad_clip_per_level`) runs *after* Lightning calls `scaler.unscale_(optimizer)`.
- **`SIGReg` (`h_jepa/loss.py`):** Runs in `float32`, broadcasts the random projection matrix $A$ from rank 0, synchronizes dynamic `T_max` across ranks, and evaluates **per-timestep masked Epps–Pulley** across `(B, T, D)` using a single coalesced `with torch.no_grad(): dist.all_reduce(...)` + exact straight-through surrogate (`world_size / n_global_t`). Sparse tail timesteps ($n_{t,\text{global}} < n_{\min}$) pool into a single overflow bin capped at `B_global`. This eliminates $T$-fold loss inflation (matching baseline `(T, B, D)` scaling to `< 1e-5`), removes PyTorch 2.7 `c10d::allreduce_` autograd warnings, and preserves exact global-batch gradient parity even when ranks hold different dynamic chunk counts $K_\ell$.
- **Unconditional DDP collectives & uneven-chunk safety:** Under legacy `CosineRouter`, `compression_ratio_loss` unconditionally runs a single coalesced `no_grad` `dist.all_reduce` over `[hard_local, count_local, soft_local]` across ranks (even if a rank holds `T <= 1` or `denom == 0`) and reconstructs `soft_global = world_size * soft_local + (soft_total_det - world_size * soft_local.detach())` so multi-GPU gradients match single-GPU global-batch gradients identically. Under v3 `MomentumSurpriseRouter`, `forward_dynamic_chunking` skips `compression_ratio_loss` DDP sync cleanly (`ratio_loss = 0.0`, local `boundary_rate_level{l}` preserved) since routing is decoupled from `L_ratio`. Similarly, `ProjectedEncoder._encode_backbone_chunked` uses `use_reentrant=False` checkpointing safely even when different DDP ranks process different numbers of `128`-frame ViT chunks.
- **Degenerate $K_\ell = 1$ batches & disabled ablation arms:** When a batch fires zero upper transitions ($K_\ell = 1$) or disables optional projections (`use_topdown_adaln=false`, `use_chunk_context_residual=false`, `dechunk_weight=0.0`), `_nadijepa_forward` attaches a zero-weighted parameter touch (`0.0 * sum(p.sum())`) to `total_loss` so DDP never stalls waiting for gradients.
- **Fixed-shape ring buffers:** `JEPA` pre-allocates `(4000, A_emb)` `latent_action_queue` and `(4000,)` `duration_queue` alongside scalar `queue_len` and `queue_ptr`, preventing DDP `broadcast_buffers` and strict `load_state_dict` shape clashes. Both Arm 1b and NadiJEPA filter queue writes strictly to valid unpadded transitions.

---

## 5. Event-Space Planner & Cascading Wakeup

In `h_jepa/nadi_solver.py`:
- **Persistent caches (`LevelInferenceCache`):** Maintained per upper level $\ell \ge 2$ (`enc_cache`, `dec_cache`, `k_prev`, `h_cur`, `u_bar_cur`, `c_cur`, `z_chunk_start`, `h_chunk_start`, `a_exec_buf`, `plan_a_exec_buf`, active `subgoal`, `target_macro_action`, `expected_dur`, `tau_plan`, `elapsed`, `plan_elapsed`, `last_pred_z_lower`). Supports both `ProjectedEncoder` and `FusionEncoder` (Visual AntMaze), validates `receding_horizon == 1`, and exposes cache tensors in `level_info` so `GradientSolver` slices cleanly whenever `n_envs > batch_size`.
- **Train–test parity:** Candidate rollouts step $\mathcal{D}_{\text{hnet}}^{(\ell)}$ with constant $\bar{u}_{\text{cur}}^{(\ell)}$ and candidate actions $a_{0:\tau-1}^{(\ell-1)}$. On boundary transitions, `step_online_cascade` computes $\hat{z}_k$ from the *actual executed* macro-action $a_{\text{done}}^{(\ell)}$ to update $\bar{u}_{\text{cur}}^{(\ell)}$ with exact training parity.
- **Smooth Gaussian-prior Soft-Arrival Cost:** Evaluates all prefix macro-actions in one causal pass of $A^{(\ell)}([\operatorname{sg}[a_{\text{exec}}], a_{\text{cand}}])$ and computes the exact smooth soft-min $-\gamma \operatorname{logsumexp}_\tau(\log \tilde{\pi}(\tau) - \text{term}_\tau / \gamma)$ with $\gamma = D \cdot \tau_{\text{temp}}$ ($\sigma_{\text{dur}} = 1.5, \tau_{\text{temp}} = 0.25, \beta_1 = 0.2$ on Push-T), guaranteeing strictly positive $\partial \mathcal{C} / \partial \text{term}_k = w_k > 0$ at $D = 192, 384$ and updating `tau_plan` from the winning planned trajectory at every upper level.
- **Cascading wakeup, dynamic `h_cap`, `sched_fired` floor/slack, wakeup telemetry & Arm 5 isolation:** After executing one Level-1 block (5 env steps), levels step bottom-up ($\ell = 2 \dots L$); if level $\ell$ does not trigger (router $s_t \ge \tau_\ell^{\text{eval}}$, scheduled $e \ge \max(\text{min\_sched\_steps}, \text{min\_chunk\_dt}, \tau_{\text{plan}} + \text{sched\_slack})$ with `min_sched_steps=2, sched_slack=1`, or optional slow-space surprise $\kappa = 3.0$), cascading stops immediately and all levels $> \ell$ remain asleep. Every upper solve logs `wake_reason` (`router` / `sched` / `surprise` / `init` / `every_step` / `horizon_decay`) into `planning_compute.json` and `solver.wake_reason_counts`. Top-level `h_dyn` scales up to `max(int(level_cfg.horizon), self.h_cap)` (`12`) when `bar_real` is small instead of truncating at `horizon=8`. Setting `nadi_plan.threshold_multiplier` ($r \in [0.75, 1.20]$, mapping to `mean_dt ∈ {4.0, 3.0, 2.5}`) with an explicit `nadi_plan.eval_calibration_dataset` calibrates $\tau_\ell^{\text{eval}}$ via exact post-debounce bisection without retraining (`r = 1.0` uses the stored checkpoint $\tau_\ell$ directly). Setting `nadi_plan.every_step_replan=true` (Ablation Arm 5) forces full top-down replanning on every tick while preserving **identical** router chunk boundaries, EMA anchors, and Level-3 Mamba-2 cadence as Arm 6.

---

## 6. Automated Verification Suite (`tests/`, 127 Tests)

Every implementation phase, routing/ratio-loss upgrade, resumable training guard, and v2/v3 fix has automated exit-criteria tests under `tests/`. Run the full suite before launching GPU runs:

```bash
uv run pytest tests/ -v
```

| Phase | Test File | What It Verifies |
| :---: | :--- | :--- |
| **0** | `tests/test_phase0_sigreg_ddp.py` | 2-rank `gloo` DDP `SIGReg`: zero `c10d::allreduce_` warnings, `< 1e-5` exact global-batch forward & gradient parity across uneven/mismatched dynamic chunk lengths, `DDP(find_unused_parameters=False)`, `n_min` guard. |
| **0** | `tests/test_phase0_dataset_and_predictor.py` | Fork-safe multi-worker `HDF5Dataset`, per-frame indexed reads, extended `ARPredictor` (`max_seq_len=32`, explicit masks with `is_causal=False`, optional `use_rope`), zero unused ViT `mask_token`. |
| **0** | `tests/test_phase0_mamba2_parity.py` | Parallel SSD vs. single-step cached `Mamba2Stack` parity (`< 1e-4`), strict causality, cache cloning/expansion, differentiable step parity under autograd, canonical `mamba_ssm.Mamba2` state-dict keys (`pytorch` vs. `cuda` parity on Ampere+). |
| **0** | `tests/test_phase0_baseline_smoke.py` | Unmodified H-JEPA $L=2$ smoke train (`erank_min`, zero unused params), `GradClipModule` deferred `16-mixed` AMP clipping, non-finite `erank` & per-step loss guards, chunk-checkpointed `ProjectedEncoder` `BatchNorm1d`/grad parity, and `_finalize_fit_output` detachment/`pixels*` cleanup across `"fit"` and `"validate"`. |
| **1** | `tests/test_phase1_varclip_loader.py` | 0% Push-T episode rejection at $L=2,3$, phase-diverse `clip_start_stride`, zero NaNs when 80% of batch is shorter than Level-3 span, masked MSE & `SIGReg` equivalence, `ProjectedPredictor` `BatchNorm1d` padding invariance, and Arm 1b ring-buffer purity. |
| **2** | `tests/test_phase2_pass1_chunking.py` | Strict Pass-1 causality, `CausalSegmentActionPooler` segment isolation & `< 1e-6` prefix equivalence, unbounded spans ($\Delta t = 1\dots 25$), degenerate $K_\ell=1$ batch, online step parity (`< 1e-4`), fixed-shape ring buffer reload. |
| **3** | `tests/test_phase3_pass2_unet.py` | Pass-2 causality ($L=2, 3$), stop-gradient audit, goal consistency (`< 1e-6`), stage-specific LR groups, 2-rank `gloo` DDP (normal, $K_\ell=1$, uneven $T=1$ ratio sync, uneven chunked ViT), $L=2, 3$ convergence smoke tests. |
| **4** | `tests/test_phase4_planner.py` | End-to-end `step_online_cascade` & prefix parity ($L=2, 3$), smooth LogSumExp soft-arrival gradients & locked $a_{\text{exec}}$, $L=3$ cascading async wakeup & Arm 5 state preservation, dynamic top-level `h_dyn` stretching up to `h_cap`, end-of-episode level-skip persistence (without bumping skipped L3 when `subgoal is None`), `n_envs=1` guard, and unified `solve_records` compute telemetry. |
| **5** | `tests/test_phase5_probe_and_notebook.py` | End-to-end `probe_latents.py` (motion/turn/pause `motion_alignment` & `dt1_fraction`, Push-T contact alignment & FourRoom `distractor_teleport_immunity`, multi-level $L=3$ top-down AdaLN rollout cascade, upper `FusionEncoder` `proprio` propagation & solver guards), legacy pickled H-JEPA/LeWM checkpoint compatibility, multi-column `RidgeCV` `R²` check, `download_dataset.py` & `ExperimentRunner` tests (including `1b_varclip_s3_l2` isolation, `"auto"` epochs/stride & `extra_eval_overrides`), zero-drift & AST/token-free guardrails across all 10 consolidated parameterized notebooks, Hydra train/eval config composition (incl. `s3`), `_build_val_dataloader` deterministic permutation, `ProjectedEncoder` `_BatchNorm` `n_valid<=1` & zero-surprise DDP safety, unchunked non-NadiJEPA `run_planning_eval` regression, `stride=3` Arm 1b `T1=16` geometry/solver alignment, and Arm 1b/NadiJEPA v3 alignment (`BatchNorm1d` projector, `MomentumSurpriseRouter`, `min_chunk_dt=2`, `final_ln=False`, `T1=16/24`, `stride=3`, `level1.lr=8e-5`, `ratio_weight=0.0`, `recalibrate_epoch=null`, `num_samples=100`). |
| **Upgrades** | `tests/test_routing_and_ratio_upgrades.py` | Sequential router threshold calibration, clamp & checkpoint round-trip; exact post-debounce bisection `solve_post_debounce_tau` (i.i.d., AR(1) autocorrelated, finite-$T=16$ `t>=min_dt` window, `min_dt=1` quantile short-circuit), 2-rank `gloo` DDP `_update_tau_ema` uneven `(B, T)` / `T=1` parity, and `calibrate_eval_thresholds` `r=1.0` identity + `{0.75, 1.20}` linear slider scaling; `BatchNormRefreshCallback` / `refresh_batchnorm_stats()` zero-drift & zero-side-effect audit + `LayerNorm` option; `MomentumSurpriseRouter` bit-for-bit parallel vs. online `step()` parity, `min_chunk_dt=2` zero-`dt1` invariant, Arm 4b `calibrate_thresholds`/`use_split_temp_sigmoid` flags, EMA `tau`, end-to-end `HJEPA` + `NadiHierarchicalSolver` `sched_floor`/`sched_slack`, `k_prev[1]` boundary reset & `wake_reason` telemetry; Option 3A zero `ratio_loss` + `CosineRouter` `alpha_ratio<=0` DDP guard; `piecewise_linear` `p_ratio` non-saturation & legacy v1 `"sigmoid"` fallback; `recalibrate_epoch=1` single-fire guard; 2-rank `gloo` DDP global $\mathcal{L}_{\text{ratio}}$ parity; inference slider monotonicity & online step parity. |
| **Resume & Diag** | `tests/test_resumable_training.py` | Strict `RESUME_MODE = "fresh" \| "require"` validation (`auto` rejected), hardware/schedule fingerprint lock, `GracefulSessionStop`, completion-only `ModelObjectCallBack`, `/kaggle/input` auto-discovery & `/tmp` isolation, epoch-based & step-based calibration resume safety, live `spt/runs/**/metrics.csv` parsing/formatting, and Tier A+B `run_session_diagnostics()` health flags. |

- **126 CPU/T4 tests** pass on CPU (`gloo` DDP + pure-PyTorch Mamba-2). `test_mamba2_cuda_vs_pytorch_parity_if_available` automatically runs on Ampere+ CUDA GPUs with `mamba-ssm` installed and skips cleanly on CPU / Turing T4 (`126 passed, 1 skipped`).
