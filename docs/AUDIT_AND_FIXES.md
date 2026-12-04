# NadiJEPA Codebase Audit & Remediation Log

This document records every correctness bug, experimental confound, and diagnostic blind spot uncovered during the full-repository audit of **NadiJEPA**, **why** each issue could invalidate benchmark or ablation results, the exact fix applied, and the regression tests locking it down.

---

## Summary Table

| Severity | Component & Symbol | Root Cause | Impact if Unfixed | Fix & Verification |
| :--- | :--- | :--- | :--- | :--- |
| **Critical** | `h_jepa/nadi_solver.py`: `compute_soft_arrival_cost` | Un-detached Boltzmann average $\sum_\tau w_\tau \text{term}_\tau$ with large $D \cdot \tau_{\text{temp}} = 48$ | **Gradient sign inversion** ($\partial\mathcal{C}/\partial d_k < 0$) pushes planner *away* from subgoals whenever $\text{term}_k > \mathcal{C} + D\tau_{\text{temp}}$ | Replaced with exact LogSumExp smooth soft-min (`test_soft_arrival_cost_strictly_monotonic_positive_grad_at_d192`) |
| **Critical** | `h_jepa/models/jepa.py`, `hierarchical_solver.py`, `config/` | Arm 1b vs. Arm 6 had mismatched `receding_horizon`, `history_size=1` rollout truncation, L2 LR, L3 L2 `action_cost_weight`, and missing Arm 1a/1b FLOPs logging | Any Push-T comparison between Arm 1b and Arm 6 was confounded across 5 axes, and Compute Pareto could not compare baselines | Full causal `HS = max_seq_len` for `use_rope=True`, matched `pusht_varclip_l2/l3.yaml`, aligned `level2.lr=1.5e-5`, unified `estimate_module_flops` in `LevelCostModel` (`test_jepa_rollout_uses_full_context_when_rope_enabled`, `test_baseline_hierarchical_solver_logs_compute_telemetry`) |
| **Critical** | `h_jepa/nadi_solver.py`: `NadiHierarchicalSolver.solve` | Arm 5 (`every_step_replan=True`) overwrote `cache.tau_plan` and upper `last_pred_z_lower` on sleeping-level replan ticks | Prematurely triggered `sched_fired` / `surprise_fired`, altering chunk boundaries & L3 cadence vs. Arm 6 | Gated `tau_plan` and upper `last_pred_z_lower` updates on `chunk_opened_levels` (`test_cascading_async_wakeup_l3_and_every_step_mode`) |
| **Critical** | `h_jepa/nadi_solver.py`: `NadiHierarchicalSolver.solve` | Sleeping upper level did not level-skip near episode end (`t_rem_env <= bar_real`), and `_skipped_goal_level` was wiped by lower-level solves | Level 1 chased stale intermediate subgoals at episode end; `horizon_one_goal_cost_space='upper'` dropped back to lower space | Pre-check `h_dyn == 1` top-down to wake & skip; preserve `_skipped_goal_level` until a level $\ge$ skipped level plans (`test_end_of_episode_level_skip_and_upper_goal_space_persistence`) |
| **High** | `h_jepa/nadi_solver.py`: `step_online_cascade` | `z_hat_actual` computed from `T=1` chunk (`x_start` only) instead of full causal chunk history | Online `u_bar_cur` & `c_cur` drifted from training once `zero_proj_pred != 0` | Added rolling `z_chunk_hist` / `h_chunk_hist` / `cond_chunk_hist` up to `max_ctx` (`test_online_cache_and_prefix_parity`) |
| **High** | `h_jepa/nadi_solver.py`: `NadiHierarchicalSolver.configure` | Shared scalar `elapsed` / `tau_plan` and `b_router.any()` silently coupled envs when `n_envs > 1` | Running `eval.chunk_size > 1` or `null` corrupted per-episode caches | Enforced `n_envs == 1` guard in `NadiHierarchicalSolver.configure` (`test_l3_tau_plan_surprise_and_multi_env_batch_slicing`) |
| **High** | `h_jepa/main_hjepa.py`: `GradClipModule` | Audit checked whether manual optimization in `spt.Module` skipped `on_before_optimizer_step` under `16-mixed` | If skipped, `16-mixed` on Kaggle `T4 x2` would run unclipped | **Verified safe via inspection & live test:** Lightning's `MixedPrecision.optimizer_step` unscales and calls `on_before_optimizer_step` even in manual opt; added integration test |
| **Medium** | `h_jepa/models/dynamic_chunking.py`: `compression_ratio_loss` | `F_l` computed per-rank without DDP sync while `G_l` differentiated locally | $\mathbb{E}[F_r G_r] \ne \mathbb{E}[F]\mathbb{E}[G]$ bias under DDP on small dynamic $L=3$ counts | `all_reduce` global `(F_sum, denom)` in `no_grad` so `F_l` is exact global empirical rate |
| **Medium** | `h_jepa/hjepa_utils.py`: `_nadijepa_forward` | `erank_level{l}` for $\ell \ge 2$ measured `h_dense` (action-conditioned) instead of `embed_{l}` ($Z^{(\ell)}$) | Collapse of $E^{(2)} / E^{(3)}$ could go undetected by `erank_min` | `erank_level{l}` now measures `embed_{l}`; `h_dense` logged separately as `erank_h_level{l}` |
| **Medium** | `h_jepa/models/jepa.py`: `FusionEncoder.encode_info` | Padded rows passed through `self.projector` before zero-masking | Would pollute `BatchNorm1d` if `FusionEncoder` used an MLP projector | Filters to `valid_mask` rows before `self.projector` (matching `ProjectedEncoder`) |
| **Medium** | `scripts/probe_latents.py` | Crashed on `FusionEncoder`, froze `u_bar0` across 20-step open-loop rollouts, and reset Mamba-2 every 32 frames | Broken AntMaze probing; handicapped NadiJEPA rollout MSE; fake boundaries every 32 frames | Added `FusionEncoder` + `proprio` support, online router/EMA stepping in rollout eval, and full-episode pass when `use_rope=True` |
| **Medium** | `h_jepa/planning_eval.py`, `base/ant.yaml` | `load_model` hardcoded `.to("cuda")`; `base/ant.yaml` used `precision: bf16` | Crashed CPU eval; full `bf16` instead of `bf16-mixed` | Auto-selects `cuda`/`cpu` in `load_model`; updated `base/ant.yaml` to `bf16-mixed` |
| **Critical** | `h_jepa/models/jepa.py`, `hf_vit.py`, `hjepa_utils.py`, `main_hjepa.py` | Cyclic `_CheckpointFrame` / un-detached fit-output accumulation + monolithic up-to-2,048-frame ViT forward (`13.21 GiB` allocated) | `OutOfMemoryError` on Kaggle `T4 x2` (`per_gpu_bs=64`, `T1=32`) even when a single step only needed `~5.8 GiB` | 128-frame outer chunk-checkpointed ViT backbone (`ProjectedEncoder.encode_chunk_size`, `resolve_vit_encode_chunk_size`, exact full-batch `BatchNorm1d`), `_finalize_fit_output`, and `GradClipModule.on_train_batch_start` GC guard (`test_projected_encoder_chunked_checkpoint_matches_monolithic_grad_and_bn`, `test_fit_output_detaches_non_loss_tensors_and_drops_pixels`, `test_ddp_chunked_vit_uneven_chunk_counts_no_ready_twice_error`) |
| **High** | `h_jepa/loss.py`, `h_jepa/hjepa_utils.py` | Unguarded `torch.linalg.svdvals` ran at `step % 50 == 0` before finiteness check; `_nonfinite_fit_streak` incremented per level instead of per step | Transient `16-mixed` fp16 overflow at `step % 50 == 0` crashed cuSOLVER instead of letting `GradScaler` skip; triggered premature `ValueError` | Added `torch.isfinite` + `RuntimeError` guard in `compute_effective_rank`; replaced with per-step `_check_finite_step_losses` running before `erank` (`test_compute_effective_rank_nonfinite_returns_nan_without_crashing`, `test_check_finite_step_losses_counts_per_step_not_per_level`) |
| **High** | `h_jepa/models/dynamic_chunking.py` | `compression_ratio_loss` returned early on `T <= 1` or `denom <= 0` before `dist.all_reduce(stats)` | 2-GPU DDP collective desync/deadlock if one rank hit a $K_{\ell-1}=1$ or zero-transition batch | Made `dist.all_reduce` unconditional across all ranks (`test_ddp_compression_ratio_loss_uneven_rank_t1_no_deadlock`) |
| **Medium** | `notebooks/kaggle_pusht5k_nadijepa.ipynb` | Raw `train.log[-60:]` tail got drowned out by Rank 1 `TCPStore` `Broken pipe` shutdown noise | Root-cause Rank 0 exception or OOM hidden on DDP crash | Added `_filter_tcpstore_noise`, first error block + last 100 filtered lines dump, `run_dir` log copy, and 30s live `nvidia-smi` VRAM polling (`test_kaggle_notebook_schema_syntax_and_guardrails`) |

---

## Detailed Findings & Rationale

### 1. Non-Monotonic Gradient Sign Inversion in Soft-Arrival Cost

**Where:** `h_jepa/nadi_solver.py` (`compute_soft_arrival_cost`)

**What was wrong:**
The planner previously minimized a Boltzmann-weighted expectation:
$$\mathcal{C}_{\text{old}} = \sum_{\tau=1}^{H} w_\tau \left(d_\tau + \beta \|\tilde{a}_\tau - a_0^*\|_2^2\right), \qquad w = \operatorname{softmax}_\tau\!\left(\log \pi(\tau) - \frac{d_\tau}{D \cdot \tau_{\text{temp}}}\right)$$
without detaching $w_\tau$. Differentiating with respect to $d_k$ gives:
$$\frac{\partial \mathcal{C}_{\text{old}}}{\partial d_k} = w_k \left(1 - \frac{\text{term}_k - \mathcal{C}_{\text{old}}}{D \cdot \tau_{\text{temp}}}\right)$$

**Why it could invalidate results:**
For Push-T ($D = 192$, $\tau_{\text{temp}} = 0.25$), the temperature scale is $D \cdot \tau_{\text{temp}} = 48.0$. Under SIGReg ($\mathcal{N}(0, I_{192})$), unnormalized squared L2 distances $d_\tau = \|\hat{z}_\tau - g\|_2^2$ routinely range from $50$ to $380$. Whenever any step $k$ satisfies $\text{term}_k > \mathcal{C}_{\text{old}} + 48.0$, **$\partial \mathcal{C}_{\text{old}} / \partial d_k < 0$**. Gradient descent actively pushes $\hat{z}_k$ *away* from the subgoal in order to collapse $w_k \to 0$ and lower the weighted average—including at $\tau = 1$, which is the action actually executed in closed-loop MPC. Furthermore, the action-consistency term $\beta \|\tilde{a}_\tau - a_0^*\|_2^2$ was included in $\text{term}_\tau$ but omitted from the softmax `logits`.

**Fix:**
Replaced with the exact smooth soft-min (LogSumExp) over the combined cost $\text{term}_\tau = d_\tau + \beta \|\tilde{a}_\tau - a_0^*\|_2^2$, using normalized prior log-probabilities $\log \tilde{\pi} = \operatorname{log\_softmax}(\log \pi)$ and scale $\gamma = D \cdot \tau_{\text{temp}}$:
$$\mathcal{C} = -\gamma \operatorname{logsumexp}_{\tau=1}^{H}\!\left(\log \tilde{\pi}(\tau) - \frac{\text{term}_\tau}{\gamma}\right)$$
By calculus, $\partial \mathcal{C} / \partial \text{term}_k = w_k > 0$ strictly everywhere for every $\tau \in \{1, \dots, H\}$—guaranteed monotonic with zero sign inversions, while `cost >= 0` holds because $\sum_\tau \tilde{\pi}(\tau) = 1$.

---

### 2. Experimental Confounds Between Arm 1b (Control) and Arm 6 (NadiJEPA) & FLOPs Telemetry

**Where:** `h_jepa/models/jepa.py` (`JEPA.rollout`), `h_jepa/hierarchical_solver.py` (`HierarchicalSolver`, `LevelCostModel`), `h_jepa/nadi_solver.py` (`estimate_module_flops`, `NadiLevelCostModel`), `h_jepa/config/{train,eval}/pusht_*varclip*`, `notebooks/kaggle_pusht5k_nadijepa.ipynb`

**What was wrong:**
1. **2× replanning cadence asymmetry:** Arm 1b used `pusht_l2.yaml` / `pusht_l3.yaml` (`receding_horizon: 2`, replanning every 10 env steps = 9 solves/episode), while NadiJEPA used `receding_horizon: 1` (18 solves/episode).
2. **Rollout context truncation asymmetry:** `JEPA.rollout` defaulted to `history_size = 1`, feeding only a single frame to Arm 1b's RoPE predictor during planning, whereas `NadiLevelCostModel.rollout` fed full causal context up to `max_seq_len = 32`.
3. **Hyperparameter drift:** Arm 1b used `level2.lr = 1.0e-5` (inherited from `pusht_hjepa_l2/l3`) vs. `1.5e-5` in NadiJEPA, and `pusht_l3.yaml` had `level2.action_cost_weight = 0.0` vs. `0.2` in `pusht_nadijepa_l3.yaml`.
4. **Incomplete / asymmetric FLOPs accounting:** `HierarchicalSolver` did not log `estimated_tflops`, `predictor_calls`, or `hit_max_iters` into `solve_records`, while `NadiLevelCostModel` omitted `Mamba2_Dec`, `CausalSegmentActionPooler`, `action_embed`, and pointwise lifting $E^{(\ell)}$ FLOPs, and charged `6x` (fwd+bwd) on `torch.no_grad()` final rollouts.

**Fix:**
- `JEPA.rollout` now automatically uses `HS = max_seq_len` when `history_size is None` and the predictor has `use_rope=True` (preserving `HS = 1` bit-for-bit on unmodified baseline H-JEPA Arm 1a).
- Added matched Arm 1b eval configs `pusht_varclip_l2.yaml` and `pusht_varclip_l3.yaml` (`receding_horizon: 1`, `level2.action_cost_weight: 0.2` at $L=3$), aligned `level2.lr: 1.5e-5` in `pusht_hjepa_varclip_l2/l3.yaml`, and updated `notebooks/kaggle_pusht5k_nadijepa.ipynb`.
- Unified FLOPs instrumentation (`estimate_module_flops`) across both `LevelCostModel` and `NadiLevelCostModel`, respecting `torch.is_grad_enabled()` (`6x` vs. `2x`) and accounting for action embedders, encoders, poolers, and residual dechunkers.

---

### 3. Broken Arm 5 (`every_step_replan`) Isolation

**Where:** `h_jepa/nadi_solver.py` (`NadiHierarchicalSolver.solve`)

**What was wrong:**
In Ablation Arm 5 (`every_step_replan=True`), `solve()` forced upper levels $\ell \ge 2$ to replan on every tick and unconditionally overwrote `cache.tau_plan` (and `upper_cache.last_pred_z_lower`) with a new duration measured from `plan_elapsed = 0`. However, `step_online_cascade` triggers `sched_fired = cache.elapsed >= cache.tau_plan` using `cache.elapsed` (which counts from the actual chunk boundary). Thus, Arm 5 silently altered when `sched_fired` and `surprise_fired` fired—contaminating chunk boundaries, EMA anchors, and Level-3 Mamba-2 stepping relative to Arm 6.

**Fix:**
Tracked `chunk_opened_levels` (levels whose chunk boundary actually opened on the current tick) and restricted `cache.tau_plan` and upper `last_pred_z_lower` updates to `chunk_opened_levels`.

---

### 4. End-of-Episode Stale Subgoals & Wiped `horizon_one_goal_cost_space='upper'`

**Where:** `h_jepa/nadi_solver.py` (`NadiHierarchicalSolver.solve`)

**What was wrong:**
1. Near the end of an episode (`t_rem_env <= bar_real`), an upper level that did not fire a router boundary stayed asleep (`highest_replan_level = 1`), leaving Level 1 chasing a stale intermediate subgoal instead of executing the dynamic level-skip rule. Additionally, `t_rem_here` was clamped to `max(2, ...)` even when 1 step remained.
2. When Level 3 skipped with `horizon_one_goal_cost_space='upper'` (setting `self._skipped_goal_level = 3`), the next non-skipped lower level (`level = 2`) unconditionally executed `self._skipped_goal_level = None`, wiping the upper goal space on subsequent Level-2-only replans.

**Fix:**
Added a pre-check walking `lvl` from `num_levels` down to `2` to wake levels whose `h_dyn == 1`, allowed `min_h = 1` when `t_rem_here == 1`, and cleared `self._skipped_goal_level` only when `level >= self._skipped_goal_level`.

---

### 5. Online `z_hat_actual` Context Truncation & Multi-Env Cache Coupling

**Where:** `h_jepa/nadi_solver.py` (`LevelInferenceCache`, `step_online_cascade`, `configure`)

**What was wrong:**
- `step_online_cascade` called `jepa_l.predict(x_start, cond_actual)` on a single chunk (`T = 1`) instead of the causal chunk history `[z_0, ..., z_{k-1}]`, diverging from `forward_dynamic_chunking` once `zero_proj_pred` learns non-zero weights.
- `NadiHierarchicalSolver` maintained batch-shared scalar `elapsed` / `tau_plan` and `b_router.any()`, which would silently corrupt caches if invoked with `n_envs > 1`.

**Fix:**
- Added `z_chunk_hist`, `h_chunk_hist`, and `cond_chunk_hist` to `LevelInferenceCache` so `step_online_cascade` runs `jepa_l.predict` over the full causal history (up to `max_ctx` with `h_chunk_hist[0]` residual only at index `0`), matching training-time Pass 2.
- Enforced `n_envs == 1` in `NadiHierarchicalSolver.configure` (paired with `eval.chunk_size=1`).

---

### 6. `GradClipModule` Audit Under `16-mixed` AMP (`spt.Module` Manual Optimization)

**Where:** `h_jepa/main_hjepa.py` (`GradClipModule`)

**Audit result:**
We audited whether `spt.Module.training_step()` (manual optimization) bypassed `on_before_optimizer_step()` under Lightning `MixedPrecision("16-mixed")`. Direct inspection of `lightning.pytorch.plugins.precision.amp.MixedPrecision.optimizer_step` and live execution with `pl.Trainer` + `spt.Module` + `MixedPrecision` confirmed that Lightning **does** call `self.scaler.unscale_(optimizer)` and then `self._after_closure(model, optimizer)` (invoking `on_before_optimizer_step(optimizer)`) before `self.scaler.step(optimizer)`—even in manual optimization. Calling `scaler.unscale_()` inside `clip_gradients()` would in fact cause a double-unscale `RuntimeError`. We kept `GradClipModule`'s deferral intact and added a real `pl.Trainer` + `spt.Module` + `MixedPrecision` integration test in `tests/test_phase0_baseline_smoke.py`.

---

### 7. DDP Ratio Bias, `erank` Monitoring, `FusionEncoder` Masking, and `probe_latents.py`

- **DDP `compression_ratio_loss` (`h_jepa/models/dynamic_chunking.py`):** Synced global empirical boundary rate `F_l` via `no_grad` `all_reduce` so multi-GPU `L_ratio` gradients are unbiased across uneven dynamic chunk counts.
- **State `erank` monitoring (`h_jepa/hjepa_utils.py`):** Switched `erank_level{l}` for $\ell \ge 2$ to monitor `embed_{l}` ($Z^{(\ell)}$) directly, while logging `h_dense_{l}` as `erank_h_level{l}`.
- **`FusionEncoder.encode_info` (`h_jepa/models/jepa.py`):** Filtered out padded positions prior to `self.projector` when `valid_mask` is set so `BatchNorm1d` projectors remain padding-invariant.
- **`scripts/probe_latents.py`:** Added `FusionEncoder` + `proprio` support, stepped online Level-2 router/EMA during `h = 1..20` open-loop rollout evaluation instead of freezing `u_bar0`, and ran full-episode boundary diagnostics when `use_rope=True`.
- **CPU fallback & `bf16-mixed` (`h_jepa/planning_eval.py`, `h_jepa/config/train/base/ant.yaml`):** Replaced hardcoded `.to("cuda")` in `load_model` and changed `base/ant.yaml` from `bf16` to `bf16-mixed`.

---

### 8. Post-Audit Runtime Hardening (`16-mixed`, DDP Collectives, and T4 VRAM OOM)

1. **`OutOfMemoryError` on Kaggle `T4 x2` (`per_gpu_bs=64`, `max_level1_frames=32`):**
   - **What happened:** Even though a single ViT-Tiny microbatch (`~967` valid frames) only needed `~5.8 GiB`, GPU 0 climbed up to `13.21 GiB` allocated and crashed with `OutOfMemoryError` during `ViTLayer` checkpoint recomputation while GPU 1 was at `7.81 GiB`. Two mechanisms drove this: (a) Python reference cycles from `use_reentrant=False` `_CheckpointFrame` hooks combined with un-detached fit `output` tensors (`pixels_level1`, `embed_*`, `pred_*`) pinned dead graphs across steps until gen-2 `gc` happened to run; and (b) `ProjectedEncoder.encode_info` materialized a full float32 copy `x_valid` (`0.6–1.2 GiB`) and forwarded up to `2,048` frames through all 12 ViT layers simultaneously.
   - **Zero-math-change fix (`5c2b750`):**
     - Split `ProjectedEncoder._encode_backbone` from `self.projector`: when `grad_checkpointing=auto` activates on `< 60 GiB` GPUs, `resolve_vit_encode_chunk_size` sets `encode_chunk_size=128` on `ProjectedEncoder` and turns off inner 12-layer ViT checkpointing (keeping compute at 1× recomputation instead of nested 2×, while capping active ViT frame memory at `128` frames and indexing raw pixels per chunk). `self.projector` still runs **once** over the full `(n_valid, D)` hidden tensor so `BatchNorm1d` stats and gradients remain mathematically identical.
     - Added `_finalize_fit_output` in `h_jepa/hjepa_utils.py` to drop raw `pixels*` keys and detach non-`loss` tensors from `fit` return dicts, and added a zero-overhead `gc.collect()` guard in `GradClipModule.on_train_batch_start` whenever residual CUDA allocated memory exceeds `2 GiB`.
     - Verified bit-equivalent BN stats & parameter gradients (`test_projected_encoder_chunked_checkpoint_matches_monolithic_grad_and_bn`), fit-output detachment (`test_fit_output_detaches_non_loss_tensors_and_drops_pixels`), and uneven-chunk 2-rank DDP gradient parity (`test_ddp_chunked_vit_uneven_chunk_counts_no_ready_twice_error`).
2. **`16-mixed` `erank` / `svdvals` crash guard & DDP `compression_ratio_loss` collective sync (`82b3e13`):**
   - Moved step-level finiteness checking (`_check_finite_step_losses`, counting 1 increment per step rather than per level) *before* `compute_effective_rank`, guarded `torch.linalg.svdvals` against non-finite inputs and cuSOLVER `RuntimeError`, made `dist.all_reduce` in `compression_ratio_loss` unconditional across ranks even if one rank hits `T <= 1` or `denom == 0`, and added filtered Rank-0 traceback + `nvidia-smi` VRAM polling in `notebooks/kaggle_pusht5k_nadijepa.ipynb`.
