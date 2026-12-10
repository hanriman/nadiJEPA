# Testing & Verification Suite

Every implementation phase (Phases 0–5, the Temporal H-Net Routing & Ratio-Loss Upgrades, and Multi-Session Resumable Training / Diagnostics) has dedicated automated exit-criteria tests under `tests/`. Always run the full suite via `uv` before launching multi-hour GPU runs.

```bash
# Run the complete verification suite
uv run pytest tests/ -v

# Run a specific phase or upgrade gate
uv run pytest tests/test_phase0_*.py -v
uv run pytest tests/test_phase1_varclip_loader.py -v
uv run pytest tests/test_phase2_pass1_chunking.py -v
uv run pytest tests/test_phase3_pass2_unet.py -v
uv run pytest tests/test_phase4_planner.py -v
uv run pytest tests/test_phase5_probe_and_notebook.py -v
uv run pytest tests/test_routing_and_ratio_upgrades.py -v
uv run pytest tests/test_resumable_training.py -v
```

---

## Test Matrix (93 Tests)

| Phase | Test File | What It Verifies |
| :---: | :--- | :--- |
| **0** | `tests/test_phase0_sigreg_ddp.py` | 2-rank `gloo` DDP `SIGReg`: zero `c10d::allreduce_` warnings, `< 1e-5` exact global-batch forward & gradient parity (equal batches, uneven masked ranks, and mismatched dynamic chunk lengths $T=3$ vs. $T=6$), `DDP(find_unused_parameters=False)`, `n_min` guard. |
| **0** | `tests/test_phase0_dataset_and_predictor.py` | Fork-safe multi-worker `HDF5Dataset`, per-frame indexed reads matching reference `[::frameskip]`, extended `ARPredictor` (`max_seq_len=32`, explicit boolean causal+padding masks with `is_causal=False`, optional `use_rope`), zero unused ViT `mask_token`. |
| **0** | `tests/test_phase0_mamba2_parity.py` | Parallel SSD vs. single-step cached `Mamba2Stack` parity (`< 1e-4` in `float32`, single & multi-chunk), strict causality, differentiable cache cloning/expansion, differentiable single-step helper parity under autograd, exact `mamba_ssm.Mamba2` state-dict keys (plus `pytorch` vs. `cuda` parity when Ampere+ CUDA is available). |
| **0** | `tests/test_phase0_baseline_smoke.py` | Unmodified H-JEPA $L=2$ smoke train with `erank_min` logging, zero unused parameters, `GradClipModule` deferred `16-mixed` AMP `GradScaler` unscaled gradient clipping (both unit tests and real `pl.Trainer` + `spt.Module` + `MixedPrecision` integration), non-finite `compute_effective_rank` & per-step `_check_finite_step_losses` guards, `ProjectedEncoder` chunk-checkpointed ViT gradient/`BatchNorm1d` exact parity, and `_finalize_fit_output` detachment/`pixels*` cleanup during both `"fit"` and `"validate"`. |
| **1** | `tests/test_phase1_varclip_loader.py` | 0% Push-T episode rejection at $L=2,3$ (vs. 45% dropped by fixed window, including exact `min_span=20` episodes), phase-diverse `clip_start_stride=5` covering all 5 sub-frameskip phases (`0..4`), zero NaN losses/grads when 80% of batch is shorter than Level-3 span, `< 1e-5` masked MSE & per-timestep `SIGReg` forward/gradient equivalence to baseline `(T, B, D)` at $T=32$, `ProjectedPredictor` `BatchNorm1d` padding invariance, and Arm 1b L3 ring-buffer purity on short clips. |
| **2** | `tests/test_phase2_pass1_chunking.py` | Strict Pass-1 causality, `CausalSegmentActionPooler` segment isolation & `< 1e-6` prefix equivalence with identically zero cross-segment gradients, unbounded spans ($\Delta t = 1\dots 25$), degenerate $K_\ell=1$ batch, online encoder/router step parity (`< 1e-4`), and fixed-shape ring buffer strict checkpoint reload. |
| **3** | `tests/test_phase3_pass2_unet.py` | Pass-2 causality ($L=2, 3$), stop-gradient audit ($\mathcal{L}_{\text{dechunk}}/\mathcal{L}_{\text{ratio}}$ non-zero into router/enc/dec and identically zero into $E^{(1\dots\ell)}$), single-frame vs. batched goal consistency (`< 1e-6`), stage-specific LR groups, 2-rank `gloo` DDP on normal + $K_\ell=1$ batches, uneven-rank $T=1$ DDP `compression_ratio_loss` sync, uneven-chunk-count 2-rank DDP chunked ViT parity, and $L=2, 3$ convergence smoke tests. |
| **4** | `tests/test_phase4_planner.py` | End-to-end `step_online_cascade` & prefix parity ($L=2, 3$: `< 1e-4` for Mamba-2/router/dechunker, `< 1e-6` for mid-chunk prefix macro-actions), smooth LogSumExp soft-arrival gradients & locked $a_{\text{exec}}$ (strictly positive $\partial\mathcal{C}/\partial d_\tau > 0$ at $d=192$), $L=3$ cascading async wakeup & multi-step Arm 5 recurrent-state/`tau_plan` preservation, end-of-episode level-skip & `horizon_one_goal_cost_space='upper'` persistence, `n_envs=1` guard + `NadiLevelCostModel` batch slicing, and unified `solve_records` compute telemetry across both `NadiHierarchicalSolver` and `HierarchicalSolver`. |
| **5** | `tests/test_phase5_probe_and_notebook.py` | End-to-end `scripts/probe_latents.py` on synthetic Push-T and FourRoom Distractors HDF5s (`xy`, `distractor0_xy`, `min_distractor_dist`, `distractor_teleport_immunity`), upstream pickled `HJEPA`/`JEPA` checkpoint backward-compatibility (`Attention.use_rope` guard, `LevelCostModel`, `probe_latents`), multi-column `RidgeCV` `R²` non-inflation check, `scripts/data/download_dataset.py` & `scripts/notebook_runner.py` unit tests, zero-drift check & `nbformat`/AST/token-free guardrails across all 32 per-arm notebooks (`12` `notebooks/colab/pusht/` + `8` `notebooks/kaggle/fourroom/train/` + `12` `notebooks/kaggle/fourroom/eval/`), `load_eval_config()` Hydra `defaults:` resolution across all Push-T and FourRoom train/eval configs, Arm 1b/NadiJEPA config parity, and `JEPA.rollout` RoPE context check. |
| **Upgrades** | `tests/test_routing_and_ratio_upgrades.py` | Sequential outer-to-inner router threshold calibration, `[0.15, 0.75]` clamp, one-time `recalibrate_step` + resume safety & checkpoint `tau` round-trip; split-temperature gradient separation (`p_ratio` $T=0.10$ strictly into $\mathcal{L}_{\text{ratio}}$, `p_smooth` $T=0.25$ strictly into EMA + STE, `use_split_temp_sigmoid=false` legacy fallback); 2-rank `gloo` DDP global count-synced $\mathcal{L}_{\text{ratio}}$ forward & backward gradient parity vs. single-GPU global batch; and inference-time threshold slider (`calibrate_eval_thresholds` identity at $r=1.0$, monotonic wakeup rate across $r \in \{0.8, 1.0, 1.25\}$, and online `CosineRouter.step` parity). |
| **Resume & Diag** | `tests/test_resumable_training.py` | Strict `RESUME_MODE = "fresh" \| "require"` fail-loud validation (`auto` rejected), hardware & schedule fingerprint lock (`resume_fingerprint.json`, Hydra-vs-Runner `mamba_backend` parity, live `_probe_runtime_hardware()` subprocess test), `GracefulSessionStop` (`max_session_epochs` / `max_session_minutes`), `ModelObjectCallBack` completion-only final `*_object.ckpt` & atomic writes, `/kaggle/input` auto-discovery & `/tmp` Kaggle repo/venv isolation, explicit single-responsibility notebook cell structure (`validate_resume_state`, `restore_kaggle_input`, pure `download_data`, split `run_eval` / `run_xray`), live `metrics.csv` parsing/formatting, and Tier A + Tier B `run_session_diagnostics()` health flags. |

---

## CPU vs. GPU Notes

- All 92 core tests run on CPU in ~75 seconds (using `gloo` DDP and the pure-PyTorch Mamba-2 backend).
- `test_mamba2_cuda_vs_pytorch_parity_if_available` automatically runs on Ampere+ CUDA GPUs with `mamba-ssm` installed and skips cleanly on CPU / Turing T4 (`92 passed, 1 skipped`).
