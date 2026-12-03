# Testing & Verification Suite

Every implementation phase (Phases 0–5) has dedicated automated exit-criteria tests under `tests/`. Always run the full suite via `uv` before launching multi-hour GPU runs.

```bash
# Run the complete Phase 0–5 suite
uv run pytest tests/ -v

# Run a specific phase gate
uv run pytest tests/test_phase0_*.py -v
uv run pytest tests/test_phase1_varclip_loader.py -v
uv run pytest tests/test_phase2_pass1_chunking.py -v
uv run pytest tests/test_phase3_pass2_unet.py -v
uv run pytest tests/test_phase4_planner.py -v
uv run pytest tests/test_phase5_probe_and_notebook.py -v
```

---

## Test Matrix (53 Tests)

| Phase | Test File | What It Verifies |
| :---: | :--- | :--- |
| **0** | `tests/test_phase0_sigreg_ddp.py` | 2-rank `gloo` DDP `SIGReg`: zero `c10d::allreduce_` warnings, `< 1e-5` exact global-batch forward & gradient parity (equal batches, uneven masked ranks, and mismatched dynamic chunk lengths $T=3$ vs. $T=6$), `DDP(find_unused_parameters=False)`, `n_min` guard. |
| **0** | `tests/test_phase0_dataset_and_predictor.py` | Fork-safe multi-worker `HDF5Dataset`, per-frame indexed reads matching reference `[::frameskip]`, extended `ARPredictor` (`max_seq_len=32`, explicit boolean causal+padding masks with `is_causal=False`, optional `use_rope`), zero unused ViT `mask_token`. |
| **0** | `tests/test_phase0_mamba2_parity.py` | Parallel SSD vs. single-step cached `Mamba2Stack` parity (`< 1e-4` in `float32`, single & multi-chunk), strict causality, differentiable cache cloning/expansion, differentiable single-step helper parity under autograd, exact `mamba_ssm.Mamba2` state-dict keys (plus `pytorch` vs. `cuda` parity when Ampere+ CUDA is available). |
| **0** | `tests/test_phase0_baseline_smoke.py` | Unmodified H-JEPA $L=2$ smoke train with `erank_min` logging, zero unused parameters, and `GradClipModule` deferred `16-mixed` AMP `GradScaler` unscaled gradient clipping (both global and `grad_clip_per_level`). |
| **1** | `tests/test_phase1_varclip_loader.py` | 0% Push-T episode rejection at $L=2,3$ (vs. 45% dropped by fixed window), `clip_start_stride`, zero NaN losses/grads when 80% of batch is shorter than Level-3 span, `< 1e-5` masked MSE & per-timestep `SIGReg` forward/gradient equivalence to baseline `(T, B, D)` at $T=32$, `ProjectedPredictor` `BatchNorm1d` padding invariance, and Arm 1b L3 ring-buffer purity on short clips. |
| **2** | `tests/test_phase2_pass1_chunking.py` | Strict Pass-1 causality, `CausalSegmentActionPooler` segment isolation & `< 1e-6` prefix equivalence with identically zero cross-segment gradients, unbounded spans ($\Delta t = 1\dots 25$), degenerate $K_\ell=1$ batch, online encoder/router step parity (`< 1e-4`), and fixed-shape ring buffer strict checkpoint reload. |
| **3** | `tests/test_phase3_pass2_unet.py` | Pass-2 causality ($L=2, 3$), stop-gradient audit ($\mathcal{L}_{\text{dechunk}}/\mathcal{L}_{\text{ratio}}$ non-zero into router/enc/dec and identically zero into $E^{(1\dots\ell)}$), single-frame vs. batched goal consistency (`< 1e-6`), stage-specific LR groups, 2-rank `gloo` DDP on normal + $K_\ell=1$ batches, and $L=2, 3$ convergence smoke tests. |
| **4** | `tests/test_phase4_planner.py` | Online cache & prefix parity ($L=2, 3$: `< 1e-4` for Mamba-2/router/dechunker, `< 1e-6` for mid-chunk prefix macro-actions), smooth soft-arrival gradients & locked $a_{\text{exec}}$ ($\beta \in \{0.0, 0.2\}, e \in \{0, 2\}$), non-degenerate soft-arrival duration prior at $d=192$, $L=3$ cascading async wakeup & Arm 5 recurrent-state preservation (`elapsed`, `a_exec_buf`, `u_bar_cur`, L3 `enc_cache`), L3 `tau_plan`/surprise updates, multi-env (`n_envs > batch_size`) slicing, `receding_horizon=1` guard, and `solve_records` compute telemetry. |
| **5** | `tests/test_phase5_probe_and_notebook.py` | End-to-end `scripts/probe_latents.py` on synthetic Push-T HDF5 + checkpoint, multi-column `RidgeCV` `R²` non-inflation check, Kaggle notebook `nbformat` v4 + AST + separated smoke/full training + per-cell/total timing + final zip + guardrail checks, `load_eval_config()` Hydra `defaults:` resolution inside active Hydra sessions, and Arm 1b/NadiJEPA config parity validation. |

---

## CPU vs. GPU Notes

- All 52 core tests run on CPU in ~95 seconds (using `gloo` DDP and the pure-PyTorch Mamba-2 backend).
- `test_mamba2_cuda_vs_pytorch_parity_if_available` automatically runs on Ampere+ CUDA GPUs with `mamba-ssm` installed and skips cleanly on CPU / Turing T4.
