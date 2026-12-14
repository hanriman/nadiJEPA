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
| **High** | `h_jepa/hjepa_utils.py`: `_finalize_fit_output` | Validation step retained raw `pixels*` tensors in return dict | `+4.7 GiB` VRAM spike on T4 during validation | Extended `_finalize_fit_output` to drop `pixels*` and detach non-`loss` tensors during both `"fit"` and `"validate"` (`0f8909b`) |
| **Medium** | `scripts/notebook_runner.py`: `_probe_runtime_hardware` & `h_jepa/main_hjepa.py` | Inline `python -c` semicolon before multi-line `if` caused `SyntaxError`; `main_hjepa.py` checked `nadi_cfg.get("dynamic_chunking")` instead of top-level `cfg.get("dynamic_chunking")` | Crashed pre-download validation on Colab; recorded `mamba_backend="none"` vs `"pytorch"` mismatch on resume | Fixed newline-separated inline probe script (`3a3a601`) and top-level `cfg.get("dynamic_chunking")` (`ee53e92`) + live subprocess & Hydra-vs-Runner parity tests in `tests/test_resumable_training.py` |
| **Critical (FIXED v2)** | `h_jepa/models/dynamic_chunking.py`: `CosineRouter`, `compression_ratio_loss`, `RouterThresholdCalibrationCallback` | Sharp `T_ratio=0.10 < T_smooth=0.25` + Step-300 `tau=0.150` floor lock + `dechunk_weight=1.0` vs. `ratio_weight=0.02` | **Router bimodal saturation collapse:** `p_ratio` saturates (`sigmoid'(+8.4)=0.0002`, killing `L_ratio` grad) while `dechunk_loss` drives 75%+ frames to `s_cos≈0.99`, `F=0.835`, 83% `dt=1` chunks, `L2 goal_mono=0.439 < L1=0.505` | **Fixed (v2):** Non-saturating piecewise-linear `p_ratio` ramp anchored at `tau` (`ratio_prob_mode: piecewise_linear`, legacy `"sigmoid"` fallback for v1 ckpts), `ratio_weight: 0.15` / `dechunk_weight: 0.5`, `threshold_clamp: [0.25, 0.75]`, `recalibrate_epoch: 1` (see §9.1) |
| **Critical (FIXED v2)** | `h_jepa/config/train/{pusht,fourroom}_{nadijepa,hjepa_varclip}_l*.yaml` | `T1=32, clip_start_stride=5` matched ViT FLOPs (`6.4` vs `7.0`) but cut optimizer steps by `4.3×` (`27,864` vs `119,628` tracked BN steps at `lr=5e-5`) | Undertrained fine block geometry (`L1 pre_proj block_ori=-1.244` vs `+0.630`; `L1 post_proj block_xy=-0.547` vs `+0.260`) | **Fixed (v2):** Switched both Arm 6 & Arm 1b to Option A: `max_level1_frames: 16`, `clip_start_stride: 3`, `level1.lr: 8e-5` (`1.67×` more updates & `~10–15%` faster; see §9.2) |
| **High (FIXED v2)** | `h_jepa/nadi_solver.py` (`h_dyn`) & `h_jepa/config/eval/*_{nadijepa,varclip}_l*.yaml` | `h_dyn = min(lvl_cfg.horizon=8, ...)` truncated L2 reach to `51.6` steps (`< 75`) at `dt=1.29`; inherited `level2.num_samples=400` under full-context RoPE + `receding_horizon=1` | L2 cannot reach 75-step goal; burned `591.3 TFLOPs/ep` (`605.3` total, `3.6h` for 50 tasks) vs paper `<100 TFLOPs/ep` | **Fixed (v2):** Cap `h_dyn` by `max(int(lvl_cfg.horizon), self.h_cap)` (`12`); set upper `num_samples: 100` on NadiJEPA & VarClip eval configs (`<100 TFLOPs/ep`; see §9.3) |
| **Medium (FIXED)** | `scripts/notebook_runner.py`: `train()`, `format_live_metrics_snippet`, `format_epoch_summary_table` | `spt` `RegistryLogger` updates `summary.json` live while buffering `metrics.csv`, and logs `fit/router_tau_2` (not `fit/router_tau_level2`) | 30s live training poll showed zero losses/router metrics until flush; `tau2` printed `-`; v3 `surp_loss_level2` omitted | Added `parse_training_summary_json()` live merge into 30s poll, matched `fit/router_tau_2` & `validate/router_tau_2`, and added `surp2` (`f22802f`, `test_live_csv_parsing_health_flags_and_session_diagnostics_routing`) |
| **Medium (FIXED)** | `scripts/data/download_dataset.py`: `download_dataset_assets` (`pusht5k`) | `add_block_ori()` mutates `pusht_expert_{train,val}.h5` in-place after initial `verify_sha256sums()` | Re-running Cell 5 against cached `/tmp/hjepa_data` in an interactive session raised a false `SHA-256 mismatch` | Added `.pusht5k_sha256_verified` marker after first verification and only re-verify when an `.h5` is freshly downloaded or marker is missing (`f22802f`, `test_download_dataset_script_modes_checksums_and_official_ckpt`) |
| **High (FIXED)** | `h_jepa/models/dynamic_chunking.py`: `MomentumSurpriseRouter`, `h_jepa/hjepa_utils.py` | Ignored `calibrate_thresholds=false` and `use_split_temp_sigmoid=false` (`tau=0.20` + active `_update_tau_ema`) | Arm 4b (`08_ablation_uncalibrated_l2`) silently behaved identically to calibrated Arm 6 | Honored both flags in `MomentumSurpriseRouter` (`tau=0.5`, raw `p=s_cos`, EMA skipped; `test_momentum_surprise_uncalibrated_arm4b_and_calibrate_flag`, §11.1) |
| **High (FIXED)** | `h_jepa/models/dynamic_chunking.py`: `solve_post_debounce_tau`, `_update_tau_ema`, `calibrate_*_thresholds` | Pre-debounce `quantile(1 - 1/N)` before `min_chunk_dt=2` cooldown | `target_ratio=3.0` landed at `mean_dt ≈ 4.0`; fewer L2 clips at `T1=16/24`, biased slider `r`, FourRoom `240` vs Arm 1b `120` env-step horizon confound | Replaced all 3 call sites with shared 16-step post-debounce bisection `solve_post_debounce_tau` over `t >= min_chunk_dt` with 2D DDP `(B_max, T_max)` padding & `r=1.0` identity; updated slider to `{0.75, 1.0, 1.20}` (`mean_dt ∈ {4.0, 3.0, 2.5}`); scaffolded `1b_varclip_s3_l2` (`test_solve_post_debounce_tau_*`, `test_ddp_update_tau_ema_*`, `test_calibrate_eval_thresholds_post_debounce_*`, `test_arm1b_stride3_*`, §11.2) |
| **High (FIXED — Opt 3A)** | `h_jepa/models/hjepa.py`, `hjepa_utils.py`, `config/train/*_nadijepa_*.yaml`, `scripts/notebook_runner.py` | Intentional v3 detach in `MomentumSurpriseRouter` left dead `ratio_weight=0.15` DDP sync, redundant `recalibrate_epoch=1`, and stale Arm 3 wording | Wasted DDP sync / Ep-1 recalibration pass; Arm 3 claimed to test router collapse under `MomentumSurpriseRouter` | Skipped `compression_ratio_loss` DDP sync under `momentum_surprise` (preserving `boundary_rate`), set `ratio_weight=0.0` & `recalibrate_epoch=null`, reframed Arm 3, added `cosine` `alpha_ratio<=0` guard (`test_option3a_momentum_surprise_zero_ratio_loss_and_cosine_ddp_guard`, §11.3) |
| **High (FIXED)** | `h_jepa/nadi_solver.py`: `step_online_cascade` | `sched_fired` / `surprise_fired` did not reset `MomentumSurpriseRouter` `since_last` (`k_prev[1]`) | Next tick could immediately fire an OOD `dt=1` chunk despite `min_chunk_dt=2` | Zeroed `k_prev[1]` on every committed boundary (`test_momentum_surprise_end_to_end_hjepa_and_nadi_solver_sched_floor`, §11.4) |
| **High (FIXED)** | `h_jepa/planning_eval.py`: `run_planning_eval` | Stray `elif chunks and "eval_taus" in chunks[0]:` in unchunked branch | `UnboundLocalError: chunks` whenever `eval.chunk_size=null` on non-NadiJEPA models | Removed dead `elif chunks` branch in unchunked path (`test_run_planning_eval_unchunked_non_nadi_no_unbound_chunks`, §11.5) |
| **Medium (FIXED)** | `h_jepa/main_hjepa.py`: `_build_val_dataloader` | Sequential `shuffle=False` val loader correlated consecutive batches within the same episode | Inflated `val/loss` (~20×) and depressed `val/erank` (~4×) vs. train | Deterministic seeded `Subset` permutation (`seed+17`) keeping `shuffle=False` for DDP (`test_val_dataloader_deterministic_seeded_permutation`, §11.6) |
| **Medium (FIXED)** | `h_jepa/config/train/*_l3.yaml`, `scripts/probe_latents.py` | `L=3` train configs used `T1=16` instead of `24`; X-Ray `_compute_rollout_metrics` stopped cascading at L2 | Sparse L3 training transitions; L=3 X-Ray ignored Level-3 AdaLN conditioning | Raised `max_level1_frames: 24` across L3 configs; generalized rollout metrics across `2..num_levels` (`test_l3_rollout_xray_uses_level3_topdown_adaln`, §11.7) |
| **Medium (FIXED)** | `scripts/probe_latents.py`, `final_probing_decoding_eval.py`, `nadi_solver.py` | Upper `FusionEncoder` lacked `prev_proprio` propagation in probing and safety check on non-identity lower projectors in solver | Broken multi-level `FusionEncoder` probing or silent wrong feature slicing in `nadi_solver` | Propagated `pixel`/`proprio` streams across `2..L` and added fail-loud `ValueError` checks (`test_upper_fusion_encoder_probing_and_solver_guards`, §11.8) |
| **Medium (FIXED)** | `hjepa_utils.py`, `models/jepa.py`, `nadi_solver.py` | Zero `surp_weight` missed `outer_encoder` DDP touch; BN crashed on `n_valid <= 1`; arrival cost dropped `action_cost_weight`; L3 skip bumped `highest_replan_level` when `subgoal is None` | Rare DDP hang, BN single-sample crash, minor arrival-cost mismatch, wasted L2 replans after L3 skip | Fixed all 4 edge cases (`test_projected_encoder_bn_single_valid_and_zero_surp_ddp_touch`, `test_end_of_episode_level_skip_and_upper_goal_space_persistence`, §11.9) |
| **Low (FIXED)** | `h_jepa/models/predictors/predictors.py`: `CausalTransformerPredictor` | `forward(x, c)` lacked `attn_mask` support forwarded by `JEPA.predict`/`rollout` | Variable-length + `predictor_type: causal_transformer` would raise `TypeError` (DROID configs are fixed-length) | Added `attn_mask=None` through `_CTAttention`, `_CTConditionalBlock`, `_CTTransformer`, and `CausalTransformerPredictor` (`is_causal=False` when masked; `e7c66cd`, `test_causal_transformer_predictor_attn_mask_and_padding_isolation`, §11.11) |
| **Low (FIXED)** | `scripts/probe_latents.py`: `_gd_landscape_audit` | Captured `final_c` inside the loop *before* `opt.step()` | Off-by-one GD audit `gd_final_mean` diagnostic bias (one step stale vs. post-step `cos`) | Evaluates `final_c` after the loop with `torch.no_grad()` (`e7c66cd`, `test_gd_landscape_audit_measures_final_c_after_last_opt_step`, §11.11) |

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

---

### 9. Empirical Push-T Forensic Audit (`2026-12-09` – `2026-12-10`) & Open Issues Before Next Run

Full empirical results and chronological context are logged in [EXPERIMENT_LOG.md](EXPERIMENT_LOG.md). Direct forensic inspection of the completed 9-epoch `pushtfull_6_nadijepa_l2` (`seed42`: **`10.0%`**, `605.3 TFLOPs/ep`) vs. 3-seed official `pusht_hjepa_l2` (**`34.7 ± 2.7%`**, `39.0 TFLOPs/ep`) confirmed that **top-down AdaLN (`c_topdown`) genuinely helps** (zeroing `c_topdown` on the Epoch-9 checkpoint more than doubles L1 MSE: `0.0128 → 0.0265`, while zeroing `a1` raises MSE to `0.1668`) and **SIGReg/`erank` are healthy** (`41.3 / 36.2`), while uncovering **3 open bugs/bottlenecks to fix before the next training run**:

#### 9.1 Split-Temperature Router Saturation Collapse (**FIXED in v2**)
- **Where:** `h_jepa/models/dynamic_chunking.py` (`CosineRouter.forward_detailed`, `compression_ratio_loss`), `h_jepa/utils.py` (`RouterThresholdCalibrationCallback`), `h_jepa/config/train/*_nadijepa_l*.yaml`
- **Observed failure across saved checkpoints (`pushtfull_6_nadijepa_l2/seed42`):**
  ```text
  Ep 1: tau=0.150 | F=0.701 | s_cos q[10,25,50,75,90] = [0.033, 0.109, 0.657, 0.864, 0.913]
  Ep 3: tau=0.150 | F=0.680 | s_cos q[10,25,50,75,90] = [0.007, 0.023, 0.905, 0.971, 0.987]
  Ep 6: tau=0.150 | F=0.776 | s_cos q[10,25,50,75,90] = [0.007, 0.492, 0.986, 0.994, 0.997]
  Ep 9: tau=0.150 | F=0.796 | s_cos q[10,25,50,75,90] = [0.010, 0.907, 0.988, 0.996, 0.997]
  ```
- **Exact mechanism:**
  1. Calibration ran at Step 0 and Step 300 (while the ViT was still blurry), clamping `tau` at the lower floor `0.150` permanently.
  2. `p_ratio = sigmoid((s_cos - tau) / 0.10)` saturated much earlier than `p_smooth = sigmoid((s_cos - tau) / 0.25)`. Once `dechunk_loss` (`weight = 1.0`, which rewards firing boundaries every step to reset the EMA anchor) pushed `s_cos` above `~0.60`, `p_ratio` lost its gradient (`sigmoid'(+8.4) = 0.00023` at `s_cos = 0.988`), while `p_smooth` kept pushing 75%+ of tokens to `s_cos ≈ 0.99`.
  3. Validation `F_l2` climbed to `0.835` (`mean_dt = 1.19–1.29`, 83% `dt = 1` chunks), destroying Level-2 temporal abstraction (`L2 goal_mono = 0.439 < L1 = 0.505`) and saturating `s_cos` so tightly at `0.99` that even post-hoc `THRESHOLD_MULTIPLIER` cannot cleanly separate events.
- **Required Fix:**
  1. Replace the sharp saturating `p_ratio` sigmoid with a **non-saturating piecewise-linear ramp anchored at `tau`** (`p_ratio(tau) = 0.5`, linear on `[0, tau]` and `[tau, 1]`, guaranteeing $\partial p_{\text{ratio}} / \partial s_{\text{cos}} \ge 0.5$ everywhere on `(0, 1)`).
  2. Rebalance loss weights: `ratio_weight: 0.02 → 0.15` and `dechunk_weight: 1.0 → 0.5`.
  3. Recalibrate `tau` at the **end of Epoch 1** (instead of Step 300) so `tau` reflects trained ViT representations.

#### 9.2 Optimizer Step Starvation Under `T1 = 32, clip_start_stride = 5` (**FIXED in v2**)
- **Where:** `h_jepa/config/train/{pusht,fourroom}_{nadijepa,hjepa_varclip}_l*.yaml`, `scripts/notebook_runner.py`
- **Direct evidence (`BatchNorm1d.num_batches_tracked`):** Official `pusht_hjepa_l2` trained for **`119,628` steps** (`lr = 5e-5`), whereas `pushtfull_6_nadijepa_l2` trained for only **`27,864` steps** (`4.3×` fewer weight updates at `lr = 5e-5`), leaving `L1 pre_proj block_ori = -1.244` (vs. `+0.630`) and `L1 post_proj block_xy = -0.547` (vs. `+0.260`).
- **Required Fix:** Switch variable-clip arms to **`max_level1_frames: 16`** (`80` raw frames — still covers the full 75-step Push-T/FourRoom horizon, 8 L2 chunks, 4 L3 chunks, and 0% episode rejection) with **`clip_start_stride: 3` + `level1.lr: 8e-5`** (`~46.4k` steps, **~10% faster** at `~21–22h` L4 / `~7.5h` single Kaggle commit) or **`clip_start_stride: 2`** (`~69.7k` steps at 9 ep, `~30–32h` L4; or `~54.2k` steps at 7 ep, `~24h` L4).

#### 9.3 Planner Horizon Truncation & `605 TFLOPs/ep` Level-2 Compute Blowup (**FIXED in v2**)
- **Where:** `h_jepa/nadi_solver.py` (`h_dyn` cap), `h_jepa/config/eval/{pusht,fourroom}_nadijepa_l*.yaml`
- **Direct evidence:**
  1. `h_dyn = min(int(lvl_cfg.horizon), ceil(t_rem_env / bar_real))` truncated Level 2 at `8` chunks (`8 × 1.29 × 5 = 51.6` env steps — 23 steps short of the 75-step goal).
  2. Inheriting `level2.num_samples: 400` from memoryless `HS = 1` H-JEPA while using full-context RoPE (`HS = 1..8`) and `receding_horizon = 1` caused Level 2 to burn **`591.3 TFLOPs/ep`** (`605.3` total, `3.6h` for 50 tasks on L4; `L1` only used `14.0 TFLOPs/ep`).
- **Required Fix:** Cap `h_dyn` by `nadi_plan.h_cap` (`12`) instead of hard-truncating at `8`, and tune `level2.num_samples: 100` (bringing total eval compute at `F ≈ 0.50` down to **`~65–85 TFLOPs/ep`**, under the paper's `< 100 TFLOPs/ep` budget, and 50-task eval time from `3.6h → ~35–45 min`).

#### 9.4 Push-T Official Baseline Reproduction & Physics/Renderer Audit (**VERIFIED — No Fix Needed**)
- Verified across all 3 official `pusht_hjepa_l2` seeds (`34.7 ± 2.7%` vs. paper `45.3 ± 1.3%`) and local `sketchs/check_pusht_env.py`: `pymunk 7.4.0` + `cv2 5.1.0` replays `20/20` (`100.0%`) GT expert trajectories to `0.122 px` / `0.0014 rad` (matching `pymunk 7.2.0` + `cv2 4.11.0`'s `20/20`, `0.060 px` / `0.0003 rad`), live-vs-saved ViT cosine similarity is `0.9980` (L1) / `0.9983` (L2), official checkpoints already use `transformers 5.x`, and FourRoom (`stable_worldmodel/envs/four_room/env.py`) uses a pure-NumPy renderer (immune to package drift). Kept `uv.lock` locked across all arms for fair apples-to-apples comparisons.

---

### 10. FourRoom-Mini v2 Forensic Audit (`2026-12-11`) & NadiJEPA v3 Fixes (`ca1d99a`, `d853e59`, `d4befb2`)

Even with v2 Fixes 1–3 eliminating total router saturation collapse (`F = 0.523 / 0.588` vs. `0.835`), completing `fourroommini_6_nadijepa_l2` (seed `42`, `250k` transitions, `7` ep, `5.4h` on Kaggle `T4 x2` → **`24.0%`**, `399.5 TFLOPs/ep`) exposed **4 structural bottlenecks** in continuous control. All 4 were reproduced on CPU and fixed in **v3**:

#### 10.1 1st-Order `CosineRouter` Fires on Motion, Merges on Pauses (**FIXED in v3**)
- **Direct evidence (`probe_xray_n50.json`, 1,852 chunks):** Even at mean `F = 0.588`, **`80.1%` (`1,483`)** of chunks had `dt = 1` alongside a `dt = 10..40` stall tail (`21` chunks, `35×` more than an i.i.d. coin flip). Controlled CPU experiments proved raw $\cos(q_t, k_{t-1})$ peaks on smooth straight motion (`0.0522`), drops on wall collisions (`0.0016`) and pauses (`0.0001`), yielding anti-aligned turn selectivity (`TURN/STRAIGHT = 0.80×`). Adding an anti-burst loss merely creates a blind fixed-period metronome (`0.50–0.75×`).
- **v3 Fix (`d853e59`, `d4befb2`):** Replaced default routing with **`MomentumSurpriseRouter`** (`router_type: momentum_surprise`, `surprise_weight: 0.5`): predicts next slow state $\hat{y}_t = \text{pred}(h_{t-1})$ without peeking at $a_{t-1}$, routes on **linear angular distance** $\sin(\theta/2) = \sqrt{0.5(1 - \cos)}$ (preventing quadratic `0.005` floor collapse), applies causal cooldown `min_chunk_dt = 2` (`dt=1 = 0%`), and tracks `tau` smoothly via DDP-synced EMA quantiles (`target_ratio: 3.0` on L2, `threshold_clamp: [0.01, 0.90]`).

#### 10.2 `BatchNorm1d(2048)` Eval-Mode Explosion Under `SIGReg` (**FIXED in v3**)
- **Direct evidence (`metrics.csv`, Epochs 1–7):** While `tr_loss` dropped smoothly (`2.306 → 0.953`), `val_p1` exploded in `eval()` across Epochs 1–6 (`732.6 → 903.6 → 327.0 → 285.9 → 15.3 → 9.75 → 0.0206`, `d_std = 31.77`, `val_erank = 1.3`, and a `20.6×` train/val `SIGReg` mismatch at Ep 7), forcing `[recal_epoch1]` onto the `0.25` floor.
- **v3 Fix (`d853e59` → superseded by BN Refresh Fix):** Initially tried `LayerNorm(2048)` (`d853e59`), which on real FourRoom Kaggle training immediately collapsed at Step 0 (`erank = 1.3 → 1.6`, `pred1 = 0.002`, `loss = 18.2`; reproduced on CPU: `LayerNorm` `er1 = 2.11 → 1.49, b_std = 0.0136 → 0.0033` vs. `BatchNorm` `er1 = 21.93 → 19.89, b_std = 0.34 → 0.39`) because untrained ViT `[CLS]` tokens on >90% static-background frames are >99% collinear without cross-batch mean subtraction. **Final Fix:** Kept H-JEPA's `BatchNorm1d` (`projector.norm: batchnorm`) across all 8 Arm 1b & Arm 6 configs and added DDP-safe cumulative `refresh_batchnorm_stats()` + `BatchNormRefreshCallback` (`h_jepa/utils.py`, `h_jepa/main_hjepa.py`) running before every `validate()`, Step-0 / Epoch-1 router calibration, and checkpoint dump—eliminating Ep 0–5 BN eval drift (`eval er1: 3.03 → 19.77` on CPU) with zero `SyncBatchNorm` deadlock risk and zero router/queue side effects (`test_refresh_batchnorm_stats_fixes_eval_drift_without_side_effects`).

#### 10.3 `CausalSegmentActionPooler` `LayerNorm(4)` 2-DOF Sphere Bottleneck (**FIXED in v3**)
- **Direct evidence (`stress_test_real_fourroom.py`, 300 real FourRoom variable-`dt` chunks):** Post-output `LayerNorm(4)` projects 4D macro-actions onto a 2-DOF sphere $S^2$, erasing magnitude/duration cues: `ScalarDurationHead` `R² = +0.527` (`MAE = 0.63`) and `P^(2)` NMSE = `0.1203` vs. `R² = +0.975` (`MAE = 0.16`) and NMSE = `0.0874` without post-output `LayerNorm(4)`.
- **v3 Fix (`d4befb2`):** Added `final_ln: false` (normalizing the `d_model` hidden representation via `pre_out_ln` *before* `out_proj`) across all 4 NadiJEPA train configs, retaining all 4 DOF while staying $O(1)$-bounded for GD planning.

#### 10.4 Planner `sched_fired` Hijacking `98.1%` of Ticks & Blind X-Ray Metrics (**FIXED in v3**)
- **Direct evidence:** With `dt = 1` chunks setting `tau_plan = 1`, `sched_fired = elapsed >= max(1, tau_plan)` overrode the router on **`2,061 / 2,100` (`98.1%`)** ticks (`399.5 TFLOPs/ep`), while X-Ray only checked global `F`.
- **v3 Fix (`ca1d99a`, `d853e59`):** Added `nadi_plan.min_sched_steps=2` and `sched_slack=1` plus per-solve `wake_reason` logging in `nadi_solver.py`, and added per-regime `motion_alignment` (`F(move/pause/turn/straight)`, `mov_dt1%`, `speed_rho`) + `router_motion_l2` health flags in `scripts/probe_latents.py` / `notebook_runner.py`. On a real-`FourRoomDistractors-v0` state-MLP closed-loop check, L2 wakeups dropped `98.1% → 43.9%` (`55%` router-driven) with `50.0%` vs. `0.0%` cross-room success at `H_2 = 10`.

---

### 11. Full-Repository Codebase Audit (`2026-12-13`)

A post-v3 audit reviewed all core models, training/eval loops, planners, probing scripts, configs, and bundled `stable_worldmodel` code:

- **11.1 Arm 4b Flag Plumbing (`FIXED`):** `MomentumSurpriseRouter` ignored `calibrate_thresholds` and `use_split_temp_sigmoid`; both now control `tau` initialization (`0.5` vs `0.20`), `active_tau`, `_update_tau_ema`, and raw `p_ratio == p_smooth == s_cos` fallback (`test_momentum_surprise_uncalibrated_arm4b_and_calibrate_flag`).
- **11.2 `min_chunk_dt=2` Quantile Offset & Horizon Controls (`FIXED`):** Replaced pre-debounce `torch.quantile(1 - 1/N)` across `_update_tau_ema`, `calibrate_router_thresholds`, and `calibrate_eval_thresholds` with shared 16-step post-debounce bisection `solve_post_debounce_tau` (short-circuiting to exact `torch.quantile` when `min_chunk_dt <= 1`), measuring empirical rate over `t >= min_chunk_dt` to exclude deterministic `t = 1` cooldown on finite-$T$ clips (`T1 = 16`), with DDP 2D `(B_max, T_max)` padding & `all_gather` (and unconditional call on `T == 1` ranks so DDP never deadlocks). Kept `target_ratio = 3.0` (now true `mean_dt ≈ 3.0`), updated slider defaults to `{0.75, 1.0, 1.20}` (`mean_dt ∈ {4.0, 3.0, 2.5}`), scaffolded targeted `stride=3` Arm 1b control `1b_varclip_s3_l2` (6 states / 5 transitions on `T1 = 16`, `level1.horizon = 3`), and added `ExperimentRunner(extra_eval_overrides=..., eval_tag_suffix=...)` for zero-training FourRoom horizon controls (`test_solve_post_debounce_tau_iid_autocorr_finite_t_and_min_dt1`, `test_ddp_update_tau_ema_post_debounce_global_parity_and_uneven_shapes`, `test_calibrate_eval_thresholds_post_debounce_r1_identity_and_linear_slider`, `test_arm1b_stride3_varclip_t16_geometry_solver_and_runner_isolation`).
- **11.3 Decoupled Router & Option 3A Cleanup (`FIXED`):** `MomentumSurpriseRouter` deliberately detaches `y_hat`/`y_target` (preventing v1/v2 `L_dechunk` router hacking). Skipped the resulting zero-gradient `compression_ratio_loss` DDP `all_reduce` in `hjepa.py` while keeping `boundary_rate_level{l}`, set `ratio_weight: 0.0` and `recalibrate_epoch: null` across all 4 NadiJEPA train configs, added `CosineRouter` `alpha_ratio <= 0` DDP protection, and reframed Arm 3 (`3_no_dechunk_loss_l2`) to accurately describe testing direct `L_dechunk` supervision of `ResidualDechunker` vs. `L_pred^(1)` alone (`test_option3a_momentum_surprise_zero_ratio_loss_and_cosine_ddp_guard`).
- **11.4 Online `min_chunk_dt` Counter Reset (`FIXED`):** Reset `cache.k_prev[1]` (`since_last = 0`) in `NadiHierarchicalSolver.step_online_cascade` on `sched_fired` / `surprise_fired` boundaries (`test_momentum_surprise_end_to_end_hjepa_and_nadi_solver_sched_floor`).
- **11.5 Unchunked Eval Unbound `chunks` (`FIXED`):** Removed dead `elif chunks and "eval_taus" in chunks[0]:` in `run_planning_eval` (`eval.chunk_size=null`) (`test_run_planning_eval_unchunked_non_nadi_no_unbound_chunks`).
- **11.6–11.9 Medium & Structural Fixes (`FIXED`):**
  - `_build_val_dataloader` deterministic seeded `Subset` permutation in `main_hjepa.py` (`test_val_dataloader_deterministic_seeded_permutation`).
  - `L=3` `max_level1_frames: 24` across all 4 L3 configs + multi-level X-Ray rollout (`test_l3_rollout_xray_uses_level3_topdown_adaln`).
  - Multi-level `FusionEncoder` `proprio` propagation (`probe_latents.py`, `final_probing_decoding_eval.py`) + fail-loud projector guard (`nadi_solver.py`) (`test_upper_fusion_encoder_probing_and_solver_guards`).
  - Zero-`surp_weight` DDP `outer_encoder` touch, `ProjectedEncoder` `_BatchNorm` `n_valid <= 1` guard (`test_projected_encoder_bn_single_valid_and_zero_surp_ddp_touch`), `action_cost_weight` arrival-cost parity, and L3 `subgoal is None` skip check (`test_end_of_episode_level_skip_and_upper_goal_space_persistence`).

#### 11.10 Open Claim-Level Items & Results Status (`2026-12-13`)

This section records what the audit did **not** establish. These are evidence/claim-level caveats, not (yet) code changes:

- **FourRoom-Mini `62.0%` is pre-fix / provisional.** The headline run (`fourroommini_6_nadijepa_l2`, seed 42, commit `47982c2`) predates §11.2 and §11.3: it used pre-debounce calibration (`mean_dt = 3.984` instead of target `3.0`), `ratio_weight: 0.15` (inert because `MomentumSurpriseRouter` detaches its scores), and `recalibrate_epoch: 1`. The repo archive `outputs/archive_v1_v2/fourroommini_6_nadijepa_l2_seed42_artifacts/` holds the **v2** run (`24.0%`), while `outputs/kaggle/fourroom/fourroommini_6_nadijepa_l2_seed42_artifacts/` holds the **post-§11.2/§11.3** run (`44.0%`; see §11.12). Keep the historical `62.0%` number labeled provisional.
- **The `62.0%` vs. `30.0%` head-to-head is planning-horizon-confounded.** Training/data are matched (`250k` transitions, `T1=16`, `6,503` steps, `BN+refresh`, `RoPE`), but at `L2_h=12` NadiJEPA's `mean_H = 4.59` (L1) / `7.53` (L2) reaches roughly `240` raw env steps, while Arm 1b `s=2` (`outputs/archive_v1_v2/fourroommini_1b_varclip_l2_seed42_artifacts/`) reaches roughly `120`.
- **Mechanical/telemetry caveats that should not be over-read.** `dt1_fraction = 0%` is enforced by the causal `min_chunk_dt=2` debounce, not an emergent property of the router. The FourRoom "teleport immunity" metric is a boundary-rate comparison at distractor teleports vs. background (`0.439` vs. `0.330` in post-fix v3; `0.290` vs. `0.226` in pre-fix v3), i.e. mild sensitivity, not literal immunity.

#### 11.11 Post-Audit Code & Diagnostic Fixes (`2026-12-14`, `e7c66cd`)

- **`CausalTransformerPredictor.attn_mask` support (`h_jepa/models/predictors/predictors.py`):** Threaded `attn_mask=None` through `CausalTransformerPredictor`, `_CTTransformer`, `_CTConditionalBlock`, and `_CTAttention` (`is_causal=False` when `attn_mask` is provided, matching `Attention.forward`), verified by `test_causal_transformer_predictor_attn_mask_and_padding_isolation`.
- **GD landscape audit `final_c` off-by-one (`scripts/probe_latents.py`):** Moved `final_c` evaluation out of the optimization loop into the post-loop `with torch.no_grad():` block so `gd_final_mean` reflects the post-`opt.step()` action sequence rather than the pre-step iterate, verified by `test_gd_landscape_audit_measures_final_c_after_last_opt_step`. Full suite now **`127` tests (`126 passed, 1 skipped`)**.

#### 11.12 Post-Fix FourRoom-Mini Null, `level1.horizon` Asymmetry, & Floor-Saturation Diagnosis (`2026-12-14`)

- **Post-§11.2/§11.3 paired comparison (`outputs/kaggle/fourroom/`):** `fourroommini_6_nadijepa_l2` (`44.0%`, 22/50) vs. stride-3 `fourroommini_1b_varclip_s3_l2` (`40.0%`, 20/50) yields McNemar exact `p = 0.824` (`11` NadiJEPA-only vs. `9` control-only; bootstrap 95% CI `[-14, +22] pts`). FourRoom-Mini shows no detectable planning-accuracy advantage.
- **Unmatched `level1.horizon` confounds compute comparison:** NadiJEPA halves L2 wakeups (`19.0` vs. `38.0/ep`) and cuts L2 compute by `24.6%` (`94.8` vs. `125.6 TFLOPs/ep`), yet uses `+13.0%` higher total compute (`173.2` vs. `153.3 TFLOPs/ep`) solely because `fourroom_nadijepa_l2.yaml` sets `level1.horizon=4` while `fourroom_varclip_s3_l2.yaml` sets `level1.horizon=3` (`L1 compute: 78.4` vs. `27.7 TFLOPs/ep`). Prepared `eval/fourroom_varclip_s3_l2_rh{2,3}_h4.yaml` to match `level1.horizon=4`.
- **Floor saturation (`72.8%` at `dt=2`) explains weak `TURN/STRAIGHT = 1.245×`:** Local MPS X-Ray forensics (`scripts/probe_latents.py`) reveal genuine turn selectivity (`score_turn_vs_straight_auc = 0.665`, rate-matched random `T/S = 0.993 ± 0.043` vs. `1.245`), **but `tau = 0.0765 < straight_score_median (0.0856)`**, firing a boundary on most straight frames immediately after the 2-step cooldown. Raising `tau_eval` via `nadi_plan.threshold_multiplier = 0.75` (`eval/fourroom_nadijepa_l2_r075.yaml`) restores `TURN/STRAIGHT = 1.613×` offline; `train/fourroom_nadijepa_l2_tr45.yaml` (`target_ratio=4.5`) provides a floor-relief training arm.
- **Completed `eval_extended` Sweeps (`2026-12-14`, `outputs/kaggle/fourroom/.../eval_extended/`):**
  - `VarClip s=3 rh=2, L1_h=4` (`26.0%`, `81.9 TFLOPs/ep`, `315.0 TF/success`): `HierarchicalSolver._replanning_interval()` scales both L1 and L2 together (`22.0` L1 calls/ep, `19.0` L2 calls/ep, 10-step open-loop execution), so `rh=2` tests half total compute rather than L2-only throttling.
  - `NadiJEPA r=0.75` (`36.0%`, `167.3 TFLOPs/ep`, `464.7 TF/success`, `eval_tau=0.0918`): Raising `tau_eval` reduced router-only wakeups (`687 → 564`), but `sched` (`68 → 91`) + `surprise` (`74 → 83`) kept L2 calls at `17.1/ep`, while longer chunk durations stretched `L1 mean_h` (`4.43 → 5.11`) and inflated L1 compute (`78.4 → 103.2 TFLOPs/ep`). FourRoom-Mini is closed; next focus is Push-T v3 validation.
