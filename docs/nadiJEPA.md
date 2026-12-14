# NadiJEPA: Pure-U-Net Temporal H-Net Hierarchical JEPA — Implementation Specification

> **Project Name:** **`NadiJEPA`** (*nadi* — Indonesian for *pulse / heartbeat / adaptive rhythm*), reflecting learned content-adaptive event pulsing via jointly trained Mamba-2 Dynamic Chunking (in v3, the `MomentumSurpriseRouter` scores detached latent predictions and tracks its threshold via EMA quantiles rather than end-to-end `L_ratio` gradients), top-down slow-to-fast AdaLN feedback, and cascading multi-level asynchronous wakeup.
>
> **Instructions for Coding Agent:**
> * **Reference Codebase:** Clone and extend `git@github.com:kevinghst/H-JEPA.git`. Do not rewrite the repository from scratch; use the verified codebase symbol map, Phase 0 hardening checklist, and H-Net / Mamba-2 reference pointers in Sections 2.1–2.3 and integrate all additions cleanly behind Hydra configuration flags.
> * **Execution Discipline:** Execute Phases 0 through 5 strictly in order. Do not advance to the next phase until every automated exit criterion and unit test in the current phase passes.
> * **Backward Compatibility:** All new modules must be gated by config flags so unmodified baseline H-JEPA ($L = 1, 2, 3$) and fixed-stride variable-clip controls remain runnable from the exact same codebase.
> * **Multi-Runtime Portability:** All code must remain runtime-agnostic across **Google Colab (`L4` / `A100` full runs)**, **Kaggle (`T4 x2` fast test runs)**, and **standard Linux / SLURM clusters**—auto-adapting precision, Mamba-2 backend (`mamba-ssm` CUDA vs. pure-PyTorch chunked fallback), device count, and ViT activation checkpointing while keeping `GLOBAL_BATCH_SIZE = 128` invariant.

> **Post-Implementation Audit & Routing/Ratio-Loss Upgrade Amendments (Active in Repo):**
> 1. **Per-timestep masked DDP `SIGReg`:** Uses per-timestep `(B, T, D)` Epps–Pulley evaluation across synchronized `T_max` with a single coalesced `no_grad` `all_reduce` and a `B_global`-capped tail bin (matching baseline `(T, B, D)` scale instead of flattened row averaging).
> 2. **Masked `BatchNorm1d` & ring-buffer purity:** `ProjectedPredictor.forward()` filters tokens by `valid_mask` before `BatchNorm1d`, and Arm 1b's `_update_latent_action_queue()` filters strictly to valid unpadded transitions.
> 3. **RoPE, warmup & `16-mixed` AMP clipping parity:** `use_rope: true` is enabled across Arm 1b (`pusht_hjepa_varclip_l{2,3}.yaml`) and NadiJEPA (`pusht_nadijepa_l{2,3}.yaml`), `optimizer.warmup_ratio: 0.01` is set on Arm 1b, and `GradClipModule` defers gradient clipping into `on_before_optimizer_step()` whenever `GradScaler` is active so clipping runs after `scaler.unscale_(optimizer)`.
> 4. **Event-space planner & CUDA GD Mamba-2 parity:** Soft-arrival cost uses exact monotonic LogSumExp smooth soft-min with `gamma = D * tau_temp`, boundary EMA updates use exact executed-action `z_hat_actual` over rolling chunk history, Arm 5 (`every_step_replan`) preserves identical boundary state via `plan_elapsed` / `plan_a_exec_buf` / `chunk_opened_levels`, `NadiHierarchicalSolver` supports `FusionEncoder`, and `Mamba2Block.step()` auto-dispatches to `_mamba2_step_differentiable` when `torch.is_grad_enabled()` under Ampere+ CUDA GD planning.
> 5. **Clamped sequential calibration, split-temperature routing, DDP global ratio sync & inference slider:** Every upper stage $\ell \ge 2$ registers a non-trainable threshold buffer `tau` calibrated sequentially outer-to-inner ($\tau_\ell \in [0.15, 0.75]$ at Step 0 and one-time `recalibrate_step: 300`, DDP-sharded with rank-0 quantile + `dist.broadcast`), splits router probabilities into sharp $\hat{p}^{\text{ratio}}$ ($T_{\text{ratio}} = 0.10$, wired strictly to $\mathcal{L}_{\text{ratio}}$ with $\alpha_{\text{ratio}} = 0.02$) and gentle $\hat{p}^{\text{smooth}}$ ($T_{\text{smooth}} = 0.25$, wired strictly to Causal EMA + STE dechunking), computes DDP-global count-synced $\mathcal{L}_{\text{ratio}}^{(\ell)}$ with exact multi-GPU gradient scaling, and supports a training-free inference threshold slider (`nadi_plan.threshold_multiplier` $r \in [0.8, 1.25]$ with explicit `nadi_plan.eval_calibration_dataset` when $r \ne 1.0$).
> 6. **Consolidated Parameterized Colab (Train/Eval Split across FourRoom, Push-T, AntMaze, Cube) & Kaggle (Mini/E2E) notebooks, strict same-GPU resumable training, live + Tier A/B diagnostics & compute-fair `clip_start_stride`:** [`scripts/notebook_runner.py`](../scripts/notebook_runner.py) and [`scripts/generate_notebooks.py`](../scripts/generate_notebooks.py) back **10 parameterized notebooks** covering all arms — [`fourroom_train.ipynb`](../notebooks/colab/fourroom/fourroom_train.ipynb), [`fourroom_eval.ipynb`](../notebooks/colab/fourroom/fourroom_eval.ipynb), [`pusht_train.ipynb`](../notebooks/colab/pusht/pusht_train.ipynb), [`pusht_eval.ipynb`](../notebooks/colab/pusht/pusht_eval.ipynb), [`ant_train.ipynb`](../notebooks/colab/ant/ant_train.ipynb), [`ant_eval.ipynb`](../notebooks/colab/ant/ant_eval.ipynb), [`cube_train.ipynb`](../notebooks/colab/cube/cube_train.ipynb), [`cube_eval.ipynb`](../notebooks/colab/cube/cube_eval.ipynb), [`fourroom_mini_e2e.ipynb`](../notebooks/kaggle/test/fourroom_mini_e2e.ipynb), and [`pusht10k_e2e.ipynb`](../notebooks/kaggle/test/pusht10k_e2e.ipynb) — running token-free public downloads via [`scripts/data/download_dataset.py`](../scripts/data/download_dataset.py), phase-diverse `CLIP_START_STRIDE` (`3` on v3 `T1 = 16`, `1` on Arm 1a), validation `pixels*` VRAM cleanup in `_finalize_fit_output`, strict `RESUME_MODE = "fresh" | "require"` pre-download hardware/schedule fingerprint validation (`resume_fingerprint.json`, no GPU mixing), graceful per-session pauses (`MAX_SESSION_EPOCHS`, `MAX_SESSION_MINUTES`, 15-min atomic Drive/Kaggle safety saves), live `metrics.csv` polling + epoch summary tables, post-session Tier A (16-ep X-Ray) + Tier B (2-task mini eval) health diagnostics (`run_session_diagnostics()`), `RUN_EVERY_STEP_REPLAN` / `SLIDER_SWEEP` / `EXTRA_EVAL_OVERRIDES`, detailed Planning+Compute+Wakeup+X-Ray reporting (`print_detailed_eval_report()`), per-cell wall-clock timing, and lean `.zip` artifact archives (stored under `/content/drive/MyDrive/Document/research/nadiJEPA` on Colab).
> 7. **v2 Post-Push-T Forensic Upgrades (`68c7511`):** Following Push-T v1 forensics ([AUDIT_AND_FIXES.md](AUDIT_AND_FIXES.md) §9), updated default training/planning configs: (a) non-saturating piecewise-linear `p_ratio` ramp anchored at `tau` (`ratio_prob_mode: piecewise_linear`, preserving `"sigmoid"` fallback on legacy v1 checkpoints), rebalanced `ratio_weight: 0.15` / `dechunk_weight: 0.5`; (b) Option A step-budget update across Arm 6 & Arm 1b (`max_level1_frames: 16`, `clip_start_stride: 3`, `level1.lr: 8e-5`); and (c) top-level planner `h_dyn` scaled up to `max(horizon, h_cap=12)` with upper `num_samples: 100` in eval configs (`< 100 TFLOPs/ep`).
> 8. **v3 Continuous-Control Routing, Projector, Action-Pooler & Planner Upgrades (`ca1d99a`, `d853e59`, `d4befb2` + BN Refresh Fix):** Following FourRoom-Mini v2 forensics ([AUDIT_AND_FIXES.md](AUDIT_AND_FIXES.md) §10), resolved all 4 remaining continuous-control bottlenecks: (a) kept H-JEPA's **`BatchNorm1d(2048)`** (`projector.norm: batchnorm`; `layernorm`/`none` remain configurable) across all 8 Arm 1b & Arm 6 configs to avoid Step-0 static-background ViT collapse, paired with DDP-synced cumulative **`refresh_batchnorm_stats()`** (`BatchNormRefreshCallback`) before every `validate()`, router calibration, and checkpoint dump to eliminate Ep 0–5 BN eval drift; (b) introduced **`MomentumSurpriseRouter`** (`router_type: momentum_surprise`, `surprise_weight: 0.5`), predicting $\hat{y}_t = \text{pred}(h_{t-1})$ without $a_{t-1}$, routing on linear angular surprise $\sin(\theta/2) = \sqrt{0.5(1 - \cos)} \in [0, 1]$, enforcing causal `min_chunk_dt=2` debounce (`dt=1 = 0%`), and tracking `tau` via DDP-synced EMA quantiles (`target_ratio: 3.0` at L2, `threshold_clamp: [0.01, 0.90]`), while preserving legacy `CosineRouter` behind `router_type: cosine`; (c) updated `CausalSegmentActionPooler` to `final_ln: false` with pre-output `LayerNorm(d_model)` (`pre_out_ln`), restoring all 4 DOF (direction + duration/magnitude) for variable-length chunks; and (d) added `nadi_plan.min_sched_steps=2` and `sched_slack=1` plus per-solve `wake_reason` telemetry in `NadiHierarchicalSolver` and motion/turn/pause `motion_alignment` diagnostics in `scripts/probe_latents.py`.

---

## 1. Executive Overview & Architectural Thesis

**NadiJEPA** extends **H-JEPA** by replacing H-JEPA's fixed temporal strides ($s_\ell = 2$ on simulated benchmarks; $s_2 = 3$ on DROID) with **H-Net-inspired Dynamic Chunking (DC)**—upgraded in **v3** for continuous control with **action-free Momentum-Surprise angular routing (`min_chunk_dt=2` debounce, DDP-synced EMA `tau` calibration, and `ratio_weight=0.0` decoupled from `L_ratio`; legacy `CosineRouter` retains `piecewise_linear` `p_ratio`), 4-DOF `pre_out_ln` segment-masked action pooling, refreshed `BatchNorm1d(2048)` projectors, and an inference-time threshold slider**—turning the hierarchical world model into a recursive, autoregressive U-Net neural event tokenizer. Rather than stepping upper levels on arbitrary clock ticks or relying on hand-crafted velocity thresholds, each level transition learns via self-supervised latent momentum prediction ($\hat{y}_t = \text{pred}(h_{t-1})$) and bottleneck dechunking losses to emit adaptive event pulses (*nadi*) at physical regime shifts (contact onset, turns, wall collisions, doorway decisions, and subgoal arrivals), compresses variable-length spans using Mamba-2 and a 1-layer Causal Segment-Masked Transformer action pooler, and feeds slow-to-fast phase context back downward through a causal Mamba-2 dechunker.

### Six Target Capabilities Preserved (and Revised for Continuous Control in v3)

1. **Learned, self-supervised boundary detection *(v3 revision)*:** In continuous control, 1st-order `CosineRouter` ($\cos(q_t, k_{t-1})$) tracks state velocity (`80%` `dt=1` during smooth motion, silent only during pauses). v3 retains learned, angular routing over causal Mamba-2 representations while upgrading the score to **2nd-order latent momentum surprise** ($\sin(\theta/2)$ between $\hat{y}_t = \text{pred}(h_{t-1})$ and $y_t$, still action-free and zero-label) plus a 1-step causal debounce (`min_chunk_dt=2`). *(Legacy `router_type: cosine` remains available for ablation.)*
2. **Unbounded, content-adaptive compression ratios:** Vectorized boundary selection with no upper ceiling ($\Delta_{\max} = \infty$), a 4-DOF causal segment-masked Transformer action pooler (`final_ln=False` with `pre_out_ln` and sinusoidal intra-chunk positions), and a scalar log-duration head accommodate arbitrary span lengths ($\Delta t \ge 2$).
3. **Learned within-chunk sequence compression:** A 2-layer causal Mamba-2 outer encoder compresses variable-length lower trajectories, supplying momentum context to the router and an optional zero-initialized chunk-context residual to upper predictors while preserving pointwise prediction targets.
4. **True unsupervised event and skill discovery:** Emergent chunk boundaries remain 100% self-supervised (zero rewards or manual velocity labels) and align cleanly with turns, wall collisions, doorway crossings, and contact onsets.
5. **End-to-end multi-stage recursive scaling:** Identical chunking–prediction–dechunking stages nest recursively across arbitrary hierarchy depths ($\ell = 1 \dots L$) in two strictly parallel passes.
6. **Top-down slow-to-fast context feedback:** A single causal Mamba-2 dechunker upsamples smoothed upper-level chunk anchors into lower-level predictor AdaLN gates with exact train–test semantic parity.

### Non-Negotiable Architectural Invariants

* **Pointwise upper state target space ($w_\ell = 1$):** Upper state encoders $E^{(\ell)}$ remain action-free, single-frame 2-layer MLPs so standalone test-time goal images encode cleanly bottom-up as $g^{(\ell)} = E^{(\ell)}(\dots E^{(1)}(o_{\text{goal}}))$ and imagined lower rollouts lift cleanly into upper latent spaces.
* **Fixed Level-1 base timescale:** Level 1 stays locked to H-JEPA's base LeWM cadence—**5 real environment steps per Level-1 latent step** on simulated benchmarks (5 fps on DROID). Dynamic chunking begins strictly at Level $1 \to 2$ and recurses upward for $\ell \ge 2$.
* **Zero circular dependencies & exact train–test conditioning parity:** Because boundary routing predicts $y_t$ solely from upper causal history $h_{t-1}$ (never peeking at $a_{t-1}$ or lower-level planner rollouts $F^{(\ell-1)}$), Pass 1 (bottom-up chunking) and Pass 2 (top-down prediction + dechunking) execute in parallel with zero deadlock. Both training and test-time planning condition $F^{(\ell-1)}$ strictly on the *current active chunk's causal smoothed anchor* stepped forward with lower-level actions (never a future subgoal).
* **Rectangular padded batching & native fused attention:** All training and planning tensors remain fixed-shape rectangular batches with boolean masks—requiring zero jagged `cu_seqlens` packing, zero custom `flash_attn_varlen_func` kernels, and zero Python `for`-loops inside $A^{(\ell)}$.
* **Standard sequential predictor indexing by default:** Keep `use_timestamp_rope: false` inside $F^{(\ell \ge 2)}$ (standard sequential RoPE indices `0, 1, 2, ...`, never real-timestamp RoPE) so imagined planning rollouts never compound noisy Duration Head predictions into rotary coordinates.
* **Unconfounded simulated objective:** On single-scene simulated benchmarks (FourRoom Distractors, Push-T, OGBench Cube, Visual AntMaze), retain H-JEPA's no-EMA, no-stop-gradient latent prediction + SIGReg core with `BatchNorm1d(2048)` + `BatchNormRefreshCallback` identically across Arm 1b and Arm 6 without adding unablated Inverse Dynamics Modeling (IDM).

---

## 2. Grounded Reference Baseline (`kevinghst/H-JEPA`)

All base modules, per-environment dimensions, optimization defaults, and planning mechanics extend the published H-JEPA implementation:

* **Level-1 base world model (LeWM):** ViT-Tiny encoder $E^{(1)}$ with a single strided `Conv2d` patch projection forming a $16 \times 16$ patch grid (256 tokens), extracting only the global `[CLS]` token through a 1-hidden-layer BatchNorm MLP projector; on Visual AntMaze, the 256-d visual projection concatenates with a 128-d embedding of the 27-d proprioceptive state (2-layer MLP) to form a 384-d state. Primitive action encoder $A^{(1)}$ embeds 5-step control blocks; predictor $F^{(1)}$ is a 4-layer causal AdaLN Transformer (8 heads, width 192, FFN width 1024, context $c_1 = 3$) followed by an output MLP projector.
* **Upper levels ($\ell \ge 2$):** Pointwise 2-layer MLP state encoder $E^{(\ell)}$ (hidden width 384 on simulated tasks; 768 on DROID), 1-layer Transformer macro-action pooler $A^{(\ell)}$ outputting 4-d macro-actions on simulated tasks (8-d on DROID), and causal AdaLN Transformer predictor $F^{(\ell)}$ sharing environment-specific width and depth across upper levels.
* **Training & regularization:** Joint end-to-end training from scratch with global batch size 128 clips, AdamW, weight decay $10^{-3}$, 1% linear warmup + cosine decay, gradient clipping at $1.0$, native `bf16-mixed` on Ampere+ GPUs (or `16-mixed` on Turing/Pascal test GPUs), base peak LRs $5 \times 10^{-5}$ (Level 1) and $10^{-5}$ (upper levels), evaluated over 3 seeds (`42, 43, 44`). Anti-collapse uses SIGReg ($M = 1024$ random unit projections, Epps–Pulley quadrature over $[0, 3]$ with 17 trapezoidal knots).
* **Receding-horizon planner:** Top-down AdamW gradient optimization (up to 90 iterations with early stopping). Level 1 initializes from a standard Gaussian and scores the last 2 predicted states; upper levels track a 4,000-sample empirical ring buffer of training macro-actions, initialize candidates from a fitted per-dimension Gaussian (one candidate at the mean), clip candidates to the 2nd–98th percentiles per step, and score the terminal state. Push-T and Cube apply action-consistency $\beta_1 = 0.2$ and upper-level Gaussian noise $\sigma = 0.01$; FourRoom and AntMaze disable both.

| Parameter | FourRoom Distractors | Visual AntMaze | Push-T | OGBench Cube |
| :--- | :---: | :---: | :---: | :---: |
| **Frame size / patch size** | $224 / 14$ | $64 / 4$ | $224 / 14$ | $224 / 14$ |
| **Command / proprio dim** | $2 / \text{n/a}$ | $8 / 27$ | $2 / \text{n/a}$ | $5 / \text{n/a}$ |
| **Latent dimension $d$** | $192$ | $384$ | $192$ | $192$ |
| **Upper predictor layers / heads** | $4 / 8$ | $5 / 12$ | $6 / 16$ | $6 / 16$ |
| **Upper predictor width / FFN** | $192 / 1024$ | $224 / 1536$ | $192 / 2048$ | $192 / 2048$ |
| **SIGReg $\lambda_{\text{sig}}$ (H-JEPA)** | $0.18$ | $0.09$ | $0.09$ | $0.09$ |
| **H-JEPA training epochs** | $7$ | $5$ | $9$ | $8$ |
| **Action-consistency $\beta_1$ / noise $\sigma$** | $0.0 / 0.0$ | $0.0 / 0.0$ | $0.2 / 0.01$ | $0.2 / 0.01$ |

### 2.1 Verified `kevinghst/H-JEPA` Codebase Symbol Map & Positional-Encoding / SDPA Audit

A prior deep audit of `kevinghst/H-JEPA` established the exact module layout, positional-encoding semantics, and SDPA constraints so Phase 0 can verify rather than rediscover them:

| Component | Upstream File & Exact Symbols | Direct Implication for `NadiJEPA` |
| :--- | :--- | :--- |
| **Hierarchical container** | `h_jepa/models/hjepa.py`: `HJEPA` (`encode_hierarchical`, `_draw_crops_and_level1_frames`, `_encode_level1`, `_random_crop_level_outputs`, `_draw_crop_start`) | Hosts the Pass-1 bottom-up dynamic chunking loop and Pass-2 top-down prediction + dechunking loop (gated behind `dynamic_chunking: true`). |
| **Per-level JEPA & ring buffers** | `h_jepa/models/jepa.py`: `JEPA` (`encode`, `predict`, `rollout`, `criterion`, `get_cost`, `configure_action_queue`, `_update_latent_action_queue`, `_load_from_state_dict`); `ProjectedEncoder`; `FusionEncoder`; `ProjectedPredictor` | `latent_action_queue` is currently initialized as `torch.empty(0, 0)` and dynamically resized—for `(macro_action_queue, duration_queue)`, **pre-allocate fixed-shape `(4000, A_emb)` and `(4000,)` buffers + an integer `queue_len` buffer** so DDP `broadcast_buffers=True` and strict checkpoint reload never clash on dynamic shapes. |
| **Predictor, positional encoding & SDPA** | `h_jepa/models/predictors/predictors.py`: `ARPredictor`; `h_jepa/models/module.py`: `Transformer`, `ConditionalBlock`, `Attention` | **Confirmed:** `ARPredictor.pos_embedding` is fixed-length learned `nn.Parameter(torch.randn(1, num_frames, input_dim))` with `num_frames = 3`, and `Attention.forward` calls `F.scaled_dot_product_attention(..., is_causal=True)` with no padding mask. `NadiJEPA` **must** extend `ARPredictor` to `max_seq_len = T_max` (`32`) or RoPE, and pass explicit boolean causal+padding masks with **`is_causal=False`** (PyTorch SDPA raises `RuntimeError` if both `is_causal=True` and `attn_mask` are passed simultaneously!). |
| **Action pooler** | `h_jepa/models/encoders/seq_encoder.py`: `SequenceEncoder` | Keep intact for baseline / Arm 1b; add `CausalSegmentActionPooler` (sinusoidal `rel_pos`, 1-line causal segment mask $M$ with `is_causal=False` in SDPA, chunk-end gather) for `NadiJEPA`. |
| **ViT encoder factory** | `h_jepa/models/encoders/hf_vit.py`: `create_hf_vit` | Defaults to `use_mask_token=True` on simulated configs, creating 1 unused parameter (`mask_token`)—set `use_mask_token: false` (matching upstream `base/droid.yaml`). |
| **Loss, forward & training loop** | `h_jepa/loss.py` (`SIGReg`); `h_jepa/hjepa_utils.py` (`hjepa_forward`, `create_world_model`, `build_hjepa_param_groups`); `h_jepa/main_hjepa.py` (`GradClipModule`, `ResumableManager`, `run`) | Central wiring for masked $\mathcal{L}_{\text{pred}}$, valid-count-weighted masked DDP `SIGReg`, stage-specific LR groups, and rank-safe logging. |
| **HDF5 dataset** | `stable_worldmodel/data/dataset.py`: `HDF5Dataset` (`_setup_levels`, `_open`, `_load_slice_with_levels`, `_load_slice`, `merge_col`) | Extend behind `variable_length: true` to return padded $T_1 = 32$ clips and boolean `valid_mask`. |
| **Planner & evaluation** | `h_jepa/planning_eval.py` (`run_planning_eval`, `_run_chunked_eval`); `h_jepa/hierarchical_solver.py` (`HierarchicalSolver`, `LevelCostModel`); `stable_worldmodel/solver/gd.py` (`GradientSolver`) | Runs under `with torch.enable_grad(), sdpa_kernel(SDPBackend.MATH):` (preserve this context during `eval.py` for clean second-order/planning gradients through SDPA) and logs per-solve stats in `planning_compute.json`. |

### 2.2 Mandatory Upstream `H-JEPA` Bug Fixes (Phase 0 Hardening Checklist)

Empirical multi-GPU runs on `kevinghst/H-JEPA` uncovered genuine upstream bugs that silently corrupt DDP training, exhaust `/dev/shm`, or destroy I/O throughput on long clips ($T_1 = 32$). Patch **all** of these in Phase 0 before starting Phase 1:

1. **Broken DDP `SIGReg` projections, autograd violation & valid-count-weighted masked DDP (`h_jepa/loss.py`):**
   - Upstream drew `A = torch.randn(...)` independently per rank (averaging ECFs along different directions!), ran inside AMP without `float32` protection, and called in-place `torch.distributed.all_reduce(ecf)` directly on `requires_grad=True` tensors (triggering PyTorch 2.7's `c10d::allreduce_` autograd warning).
   - **Fix:** Execute `SIGReg` in `float32` (`autocast(enabled=False)`), call `dist.broadcast(A, src=0)`, and use a single coalesced `with torch.no_grad():` `all_reduce` + straight-through estimator (`cos = cos + (cos_global - cos.detach())`).
   - **Critical for `NadiJEPA` dynamic chunks under DDP:** Because each rank produces a different number of valid chunk tokens $n_r = \sum_{b,k} m_{b,k}^{(\ell)}$, weight the DDP ECF average by valid count (`all_reduce([n_r * cos_r, n_r * sin_r]) / all_reduce(n_r)`) rather than taking an unweighted rank mean.
2. **Fork-unsafe `h5py` & 100× strided-hyperslab trap (`stable_worldmodel/data/dataset.py`):**
   - Close `self.h5_file` after `merge_col()` in `__init__`, reset handles in `__getstate__`, and guard `_open()` with `_h5_pid`.
   - **Do NOT use `dset[g_start:g_end:frameskip]`** on chunked HDF5 (65–110× slower `libhdf5` scatter-gather path!). Use per-frame indexed reads `np.stack([dset[k] for k in range(int(g_start), int(g_end), int(frameskip))], axis=0)`—essential for loading $T_1 = 32$ frames per clip efficiently.
3. **Eliminate unused parameters for clean `DDP(find_unused_parameters=False)`:**
   - Set `use_mask_token: false` in `base/{pusht,fourroom,ant,cube}.yaml`.
   - **Degenerate $K_\ell = 1$ batch safeguard for `NadiJEPA` under `find_unused_parameters=False`:** On a rare batch where $K_\ell = 1$ (so $\mathcal{L}_{\text{pred}}^{(\ell)}$ and $\mathcal{L}_{\text{dur}}^{(\ell)}$ are skipped), attach a zero-weighted dummy scalar `0.0 * sum(p.sum() for p in skipped_modules.parameters())` to `total_loss` so `DDP(find_unused_parameters=False)` never hangs waiting for gradients on $F^{(\ell)}$, $A^{(\ell)}$, or $D^{(\ell)}$!
4. **Stop idle `val` DataLoader workers from exhausting `/dev/shm` (`h_jepa/main_hjepa.py`):**
   - At $T_1 = 32$ frames/clip (`~308 MB/batch` at `bs=64`!), keeping 4 persistent `val` workers alive after sanity validation would pin **`>3–5 GB` of `/dev/shm`** for the entire run. Always force `val_cfg["persistent_workers"] = False` and cap `val_cfg["prefetch_factor"] = min(2, ...)` when `num_workers > 0`.
5. **LR warmup interval, CUDA syncs, AMP safety & disk hygiene (`main_hjepa.py`, `hjepa_utils.py`, `hjepa.py`):**
   - Step LR scheduler on `"step"` (not `"epoch"`) whenever `warmup_ratio` is set.
   - Use `sync_dist=(stage != "fit")` in `self.log_dict` (~90% less per-step NCCL traffic).
   - Draw random crop offsets in `HJEPA._draw_crop_start` on CPU (zero CUDA `.item()` sync).
   - Make `level_loss.isnan()` `16-mixed` `GradScaler`-safe (abort after 5 consecutive non-finite fit steps while keeping strict immediate checks under `bf16-mixed`, `32-true`, and validation).
   - Compute **uncentered RankMe** effective rank (`center=False`) and throttle GPU SVD calls during `fit` to log steps (`_should_compute_erank`).
   - Guard `config.yaml` and `normalizer.pt` saves with `is_rank_zero` + atomic `os.replace`, and gate `spt.set(requeue_checkpoint=bool(os.environ.get("SLURM_JOB_ID")) and not resume_every)` to avoid 266 MiB/epoch `last.ckpt` bloat on Colab/Kaggle.

### 2.3 Upstream Reference Repositories for Dynamic Chunking & Mamba-2

Use these canonical repositories as implementation references for Phases 0–4 while strictly enforcing `NadiJEPA`'s architectural invariants:

* **Official H-Net (`goombalab/hnet` — https://github.com/goombalab/hnet):**
  * `hnet/modules/dc.py`: Canonical math & initialization for the cosine `RoutingModule` ($W_q, W_k$), boundary selection (`p >= 0.5`), `float32` compression ratio loss ($\mathcal{L}_{\text{ratio}}$), causal EMA smoothing, and STE upsampling (`DeChunkLayer`).
  * `hnet/models/hnet.py` & `hnet/models/mixer_seq.py`: Recursive multi-stage outer encoder → chunk → main network → dechunk → residual decoder structure, RMSNorm balancing, stage-specific LR modulation, and step-by-step recurrent inference caching.
  * **Guardrail:** `goombalab/hnet` packs variable-length batches into jagged `cu_seqlens` tensors for `flash_attn_varlen_func`. Port its DC math and caching semantics **without** adopting jagged packing—preserve `NadiJEPA`'s rectangular padded-batch + boolean-mask + native PyTorch SDPA invariant (Section 1).
* **Official Mamba-2 (`state-spaces/mamba` — https://github.com/state-spaces/mamba):**
  * `mamba_ssm/modules/mamba2.py`: Authoritative reference for `Mamba2` parameter names/shapes, `allocate_inference_cache`, and single-step `step()` state transitions so the pure-PyTorch fallback (Section 8.2) maintains weight compatibility and $10^{-4}$ numerical parity.
* **Pure-PyTorch Rectangular Reference (`lucidrains/h-net-dynamic-chunking` — https://github.com/lucidrains/h-net-dynamic-chunking):**
  * Useful secondary cross-check for clean, dependency-free rectangular PyTorch dynamic-chunking gather/scatter patterns.

---

## 3. Full Architectural Specification

### 3.1 Two-Pass Recursive U-Net Dataflow ($\ell = 1 \dots L$)

During training, every forward pass executes strictly in two parallel sweeps—bottom-up encoding/chunking ($\ell = 1 \to L$), followed by top-down prediction/dechunking ($\ell = L \to 1$):

```text
PASS 1: BOTTOM-UP ENCODING & UNBOUNDED DYNAMIC CHUNKING (ℓ = 1 → L)
  o_{0:T-1} ──► [ Pointwise ViT-Tiny E^(1) ] ──► Z^(1) [B, T, d],  valid_mask m^(1) [B, T]
  a_{0:T-2} ──► [ Primitive Action Enc A^(1) ] ──► A^(1) [B, T-1, d_{a,1}]

  For ℓ = 2 .. L:
    Y^(ℓ) = E^(ℓ)(Z^(ℓ-1))                                                [B, T_{ℓ-1}, d]
    X_enc = Linear([RMSNorm(sg[Y^(ℓ)]), RMSNorm(sg[A_prev^(ℓ-1)])])       [B, T_{ℓ-1}, d]  (A_{-1} = 0)
    H^(ℓ) = Mamba2_Enc^(ℓ)(X_enc)                                         [B, T_{ℓ-1}, d]
    s_score^(ℓ)  = MomentumSurprise(h^(ℓ), y^(ℓ)) = sin(θ/2)            [B, T_{ℓ-1}]     (float32, v3 default; or CosineRouter)
    p_ratio^(ℓ)  = piecewise_linear(s_score^(ℓ), τ_ℓ)                     [B, T_{ℓ-1}]     (anchored at p=0.5)
    p_smooth^(ℓ) = sigmoid((s_score^(ℓ) - τ_ℓ) / T_smooth_eff)            [B, T_{ℓ-1}]     (T_smooth_eff <= 0.25, p_0 = 1.0)
    b^(ℓ)        = apply_causal_min_dt((s_score^(ℓ) >= τ_ℓ) & m^(ℓ-1))    [B, T_{ℓ-1}]     (min_chunk_dt = 2 at L2)

    Z^(ℓ), H_chk^(ℓ), p_chk^(ℓ), m^(ℓ), t_idx^(ℓ) = gather_and_pad(..., p_smooth^(ℓ), ...) ──► [B, K_ℓ, d]
    chunk_id^(ℓ), rel_pos^(ℓ) = segment_metadata(b^(ℓ), t_idx^(ℓ))        ──► [B, T_{ℓ-1}-1]
    A_pref^(ℓ) = CausalSegTransformer_Act^(ℓ)(A^(ℓ-1), chunk_id, rel_pos) ──► [B, T_{ℓ-1}-1, d_{a,ℓ}]
    A^(ℓ)      = gather_chunk_ends(A_pref^(ℓ), t_idx^(ℓ)[:, 1:] - 1)      ──► [B, K_ℓ-1, d_{a,ℓ}]
    Δt^(ℓ)     = t_idx^(ℓ)[:, 1:] - t_idx^(ℓ)[:, :-1]                     ──► [B, K_ℓ-1]

PASS 2: TOP-DOWN PREDICTION, RESIDUAL DECHUNKING & SLOW-TO-FAST FEEDBACK (ℓ = L → 1)
  c_topdown^(L+1 → L) = None
  For ℓ = L down to 1:
    If K_ℓ >= 2:
      X_pred^(ℓ) = Z^(ℓ) + (m_drop · zero_proj_in^(ℓ)(H_chk^(ℓ)) if ℓ>=2 and dual_stream else 0)
      Ẑ^(ℓ) = F^(ℓ)(X_pred^(ℓ)[:, :-1], A^(ℓ), c_topdown^(ℓ+1 → ℓ), mask=m^(ℓ))  ──► [B, K_ℓ-1, d]
      Compute L_pred^(ℓ) + λ_sig · SIGReg(Z^(ℓ), mask=m^(ℓ))
    Else:
      Ẑ^(ℓ) = empty;  L_pred^(ℓ) = 0 (+ zero-weighted dummy touch for DDP);  compute λ_sig · SIGReg(Z^(ℓ), mask=m^(ℓ))

    If ℓ >= 2:
      Compute L_ratio^(ℓ)(p_ratio^(ℓ), b^(ℓ), mask=m^(ℓ-1))  [DDP global count all_reduce]
      Compute L_dur^(ℓ) = SmoothL1(log(Δt^(ℓ)), log(D^(ℓ)(sg[Z^(ℓ)[:, :-1]], A^(ℓ)))) if K_ℓ >= 2 else 0

      # Strictly causal chunk summary (zero future leakage)
      Ẑ_aligned = concat([Z^(ℓ)[:, :1], Ẑ^(ℓ)], dim=1)                             [B, K_ℓ, d]
      ũ^(ℓ) = sg[Z^(ℓ)] + zero_proj_pred^(ℓ)(sg[Ẑ_aligned])                        [B, K_ℓ, d]
      ū^(ℓ) = CausalEMA_Smooth(ũ^(ℓ), p_chk^(ℓ))                                   [B, K_ℓ, d]  (uses p_smooth)

      # Causal upsampling + STE confidence + residual Mamba-2 extrapolator
      z̃^(ℓ) = STE_Scale(p_smooth^(ℓ), b^(ℓ)) * Upsample_Causal(ū^(ℓ), b^(ℓ))       [B, T_{ℓ-1}, d]
      c^(ℓ → ℓ-1) = z̃^(ℓ) + zero_proj_dec^(ℓ)(Mamba2_Dec^(ℓ)([z̃^(ℓ), RMSNorm(sg[A_prev^(ℓ-1)])]))

      Compute L_dechunk^(ℓ) = MaskedMSE(c^(ℓ → ℓ-1), sg[Y^(ℓ)], mask=m^(ℓ-1))
      Pass c^(ℓ → ℓ-1) downward into F^(ℓ-1) via zero-initialized AdaLN gate
```

### 3.2 Module-by-Module Mathematical Definition

#### A. Pointwise Slow Stream ($E^{(\ell)}$) & Outer Mamba-2 Encoder ($\mathcal{E}_{\text{hnet}}^{(\ell)}$)

At every upper level $\ell \ge 2$, apply H-JEPA's pointwise 2-layer MLP state encoder $E^{(\ell)}$ to all lower-level states $z_t^{(\ell-1)}$ ($t = 0, \dots, T_{\ell-1}-1$) to produce the dense slow-space trajectory $y_t^{(\ell)} = E^{(\ell)}(z_t^{(\ell-1)})$. Because $E^{(\ell)}$ progressively attenuates uncontrollable visual distractors (e.g., FourRoom's teleporting blue dot) while preserving controllable ego/object coordinates, routing on $y_t^{(\ell)}$ reduces distractor sensitivity without hand-crafted filters (evaluated empirically via teleport vs. background boundary rate).

Form the RMSNorm-balanced encoder input with detached inputs so routing losses never distort $E^{(\ell)}$'s representation space:

$$x_{\text{enc}, t}^{(\ell)} = W_{\text{in}}^{(\ell)}\!\left[\operatorname{RMSNorm}\!\left(\operatorname{sg}\!\left[y_t^{(\ell)}\right]\right),\; \operatorname{RMSNorm}\!\left(\operatorname{sg}\!\left[a_{t-1}^{(\ell-1)}\right]\right)\right] \in \mathbb{R}^d, \qquad a_{-1}^{(\ell-1)} \equiv \mathbf{0}$$

Pass $x_{\text{enc}}^{(\ell)}$ through a **2-layer causal Mamba-2 stack** $\mathcal{E}_{\text{hnet}}^{(\ell)}$ (model width $d$, pre-RMSNorm residual blocks + final `RMSNorm` per H-Net's norm-balance rule; backed by `mamba-ssm` CUDA on Ampere+ GPUs and a weight-compatible pure-PyTorch chunked fallback on SM 7.5 / CPU / macOS, see Section 8.2) to produce contextual chunk representations $h_t^{(\ell)} \in \mathbb{R}^d$. On padded positions ($m_t^{(\ell-1)} = 0$), zero out $x_{\text{enc}, t}^{(\ell)}$ before entering $\mathcal{E}_{\text{hnet}}^{(\ell)}$; because padding is right-aligned and Mamba-2 is strictly causal, valid prefixes are completely unaffected.

#### B. Calibrated Routing (`MomentumSurpriseRouter` v3 & Legacy `CosineRouter`), Debounce & Unbounded Selection

Two causal float32 routers are supported via `nadijepa.router_type` (default `"momentum_surprise"` in v3; `"cosine"` preserved for legacy v1/v2 ablation and checkpoints):

1. **v3 Default — `MomentumSurpriseRouter` (Action-Free Predictive Surprise + Causal Debounce):**
   * Predicts the next pointwise slow state solely from past causal Mamba-2 context $h_{t-1}^{(\ell)}$ (**without** peeking at $a_{t-1}^{(\ell-1)}$):
     $$\hat{y}_t^{(\ell)} = \operatorname{MLP}_{\text{surp}}^{(\ell)}\!\left(h_{t-1}^{(\ell)}\right), \qquad \mathcal{L}_{\text{surp}}^{(\ell)} = \operatorname{MaskedMSE}\!\left(\hat{y}_t^{(\ell)},\; \operatorname{sg}\!\left[y_t^{(\ell)}\right]\right)$$
   * Computes bounded **linear angular surprise** in `float32` ($t \ge 1$; avoids quadratic $\theta^2/4$ floor collapse):
     $$s_t^{\text{surp}} = \sqrt{\frac{1}{2}\!\left(1 - \frac{\hat{y}_t^\top y_t}{\|\hat{y}_t\|_2 \|y_t\|_2 + \epsilon}\right)} = \sin\!\left(\frac{\theta_t}{2}\right) \in [0, 1]$$
   * Smoothly tracks the target quantile threshold during `.train()` (frozen in `.eval()`) via DDP-synced EMA quantile updates ($\tau_{\text{ema}} = 0.02$, clamped to `threshold_clamp: [0.01, 0.90]`, target compression $N_2 = 3.0$), after initial Step-0 / post-Epoch-1 calibration (`calibrate_router_thresholds`).
   * Enforces a causal refractory cooldown `min_chunk_dt = 2` (`apply_causal_min_dt`) to suppress 1-step post-turn conv echoes (`dt=1 = 0%`).
2. **Legacy Ablation — `CosineRouter` (`router_type: cosine`):**
   * Computes 1st-order cosine dissimilarity $s_t^{\text{cos}} = \frac{1}{2}\!\left(1 - q_t^\top k_{t-1} / (\|q_t\|\|k_{t-1}\| + \epsilon)\right) \in [0, 1]$ with identity-initialized $W_q, W_k$ and non-trainable calibrated buffer `tau`.
3. **Non-Saturating Ratio Ramp & Smooth EMA Gate (shared by both routers):**
   * $\hat{p}_t^{\text{ratio}}$ uses a non-saturating `piecewise_linear` ramp anchored at $\hat{p}^{\text{ratio}}(\tau_\ell) = 0.5$ (slope $\ge 0.5$ everywhere on $(0, 1)$; legacy `"sigmoid"` kept for pickled v1 checkpoints) wired strictly to $G_\ell$ of $\mathcal{L}_{\text{ratio}}^{(\ell)}$.
   * $\hat{p}_t^{\text{smooth}} = \sigma((s_t - \tau_\ell) / T_{\text{eff}})$ (with $T_{\text{eff}} = \operatorname{clip}(0.35\,\tau_\ell, 0.01, T_{\text{smooth}})$ in `MomentumSurpriseRouter`) feeds strictly into Causal EMA smoothing ($\bar{u}_k^{(\ell)}$) and STE confidence scaling ($c_t^{\text{ste}}$).
4. **Unbounded Vectorized Selection:**

$$b_t^{(\ell)} = \operatorname{CausalDebounce}_{\Delta_{\min}}\!\Big(\mathbb{I}\!\left(s_t \ge \tau_\ell\right) \cdot m_t^{(\ell-1)}\Big), \qquad b_0^{(\ell)} = m_0^{(\ell-1)}$$

For each batch item $b$, let $K_b = \sum_t b_{b, t}^{(\ell)}$ and $K_\ell = \max_b K_b$. Gather boundary timestamps $0 = t_{b, 0} < t_{b, 1} < \dots < t_{b, K_b - 1}$ into rectangular padded tensors of length $K_\ell$ with boolean `chunk_mask` $m_{b, k}^{(\ell)} = \mathbb{I}(k < K_b)$:

* Pointwise boundary states: $z_{b, k}^{(\ell)} = y_{b, t_{b, k}}^{(\ell)}$ (unblocked gradient path into $E^{(1 \dots \ell)}$).
* Within-chunk compressed summaries: $h_{b, k}^{(\ell)} = h_{b, t_{b, k}}^{(\ell)}$.
* Smooth boundary probabilities: $p_{\text{chk},\, b, k}^{(\ell)} = \hat{p}_{b, t_{b, k}}^{\text{smooth},\, (\ell)}$ (retaining gradient flow into the router).
* True integer spans: $\Delta t_{b, k}^{(\ell)} = t_{b, k+1} - t_{b, k} \ge 1$ (measured in level $\ell - 1$ steps; valid on transition mask $m_{b, k}^{\text{trans}} = m_{b, k}^{(\ell)} \cdot m_{b, k+1}^{(\ell)}$).

If $K_\ell = 1$ (a rare degenerate batch where no clip fires a second boundary), skip $\mathcal{L}_{\text{pred}}^{(\ell)}$ and $\mathcal{L}_{\text{dur}}^{(\ell)}$ for that step (attaching a zero-weighted dummy touch under DDP) while still executing $\mathcal{L}_{\text{ratio}}^{(\ell)}$ and $\mathcal{L}_{\text{dechunk}}^{(\ell)}$ so boundaries immediately recover. Trailing frames after $t_{b, K_b - 1}$ up to $L_b - 1$ do not form a completed upper transition, but still contribute to $\mathcal{L}_{\text{dechunk}}^{(\ell)}$ and $\mathcal{L}_{\text{pred}}^{(\ell-1)}$.

#### C. 1-Layer Causal Segment-Masked Transformer Action Pooler ($A^{(\ell)}$) & Scalar Duration Head ($D^{(\ell)}$)

Keep H-JEPA's 1-layer Transformer action-pooler family, upgraded to pool **unbounded variable-length chunks in one fused GPU pass** during training and **all arrival prefixes in one pass** during planning:

1. **Vectorized Segment Metadata:** Over lower-level actions $a_t^{(\ell-1)}$ ($t \in \{0, \dots, T_{\ell-1} - 2\}$, where $a_t$ transitions $t \to t+1$):

$$\text{chunk\_id}_t = \left(\sum_{j=0}^{t} b_j^{(\ell)}\right) - 1, \qquad t_{\text{start}, t} = t_{\text{idx}}[\text{chunk\_id}_t], \qquad \text{rel\_pos}_t = t - t_{\text{start}, t} \ge 0$$

Actions $\{a_{t_k}^{(\ell-1)}, \dots, a_{t_{k+1}-1}^{(\ell-1)}\}$ share `chunk_id == k` with intra-chunk relative positions $0, 1, \dots, \Delta t_k - 1$.
2. **Unbounded Sinusoidal Position Encoding:** Project $a_t^{(\ell-1)}$ to width $d_{\text{act}} = 128$ and add parameter-free sinusoidal positional encoding $\operatorname{SinEmb}(\text{rel\_pos}_t) \in \mathbb{R}^{d_{\text{act}}}$, supporting arbitrary chunk lengths up to $T_{\ell-1} - 1$ with no fixed positional table.
3. **1-Line Causal Segment Attention Mask:** Build boolean mask $M \in \{0, 1\}^{B \times 1 \times (T_{\ell-1}-1) \times (T_{\ell-1}-1)}$ where query $i$ attends to key $j$ if and only if:

$$M_{b, i, j} = (j \le i) \;\land\; \left(\text{chunk\_id}_{b, i} == \text{chunk\_id}_{b, j}\right)$$

Because padding is right-aligned and the diagonal $M_{b, i, i} \equiv \text{True}$ guarantees every row has at least one unmasked key, PyTorch native SDPA executes the entire batch in one fused kernel with zero NaNs (pass `attn_mask=M, is_causal=False` since causality is encoded in $M$).
4. **Causal Prefix Readout & Chunk-End Gather:** Apply one pre-LN Transformer block (width $d_{\text{act}} = 128$, 4 heads, FFN width 256) with attention mask $M$. Because `LayerNorm(4)` collapses variable-length chunk macro-actions onto a 2-DOF sphere $S^2$ (bottlenecking variable-`dt` duration & dynamics prediction), NadiJEPA v3 uses `final_ln: false` with **pre-output `LayerNorm(d_model)`** (`pre_out_ln`) followed by an unconstrained linear projection to $a_{b, t}^{\text{pref}} \in \mathbb{R}^4$ ($\mathbb{R}^8$ on DROID), preserving all 4 DOF (direction + magnitude/duration) while remaining $O(1)$-bounded. Gather completed chunk macro-actions at the final action of each completed chunk $k \to k+1$:

$$a_{b, k}^{(\ell)} = a_{b,\; t_{b, k+1} - 1}^{\text{pref}} \quad (k = 0, \dots, K_\ell - 2)$$

Clamp padded gather indices to $0$ before gathering and zero out invalid positions using $m_{b, k}^{\text{trans}}$.

The **Scalar Duration Head** $D^{(\ell)}$ is a 2-layer MLP (hidden width 128) mapping $[\operatorname{sg}[z_k^{(\ell)}],\; a_k^{(\ell)}]$ to expected chunk duration (in level $\ell - 1$ steps):

$$\hat{\Delta}_k^{(\ell)} = 1 + \operatorname{Softplus}\!\left(\operatorname{MLP}_{\text{dur}}^{(\ell)}\!\left(\left[\operatorname{sg}\!\left[z_k^{(\ell)}\right],\; a_k^{(\ell)}\right]\right)\right) \in (1, \infty)$$

Detaching $z_k^{(\ell)}$ prevents duration regression from distorting $E^{(\ell)}$'s latent geometry.

#### D. Dual-Stream Predictor Input & Masked Causal Predictor ($F^{(\ell)}$)

Upper predictors retain H-JEPA's exact AdaLN-conditioned causal Transformer dimensions (Section 2), upgraded from fixed `num_frames = 3` (verified in Section 2.1) to `max_seq_len = T_max` (or RoPE) and explicit boolean causal+padding masks via native PyTorch SDPA (`is_causal=False`, zero custom varlen kernels). To capture Goal #3 (within-chunk trajectory compression) without breaking single-frame goal encoding or multi-step imagined rollouts, form the predictor input with an optional zero-initialized residual (`use_chunk_context_residual: true`):

$$x_{\text{pred}, k}^{(\ell)} = z_k^{(\ell)} + m_{\text{drop}, k} \cdot \operatorname{zero\_proj}_{\text{in}}^{(\ell)}\!\left(h_k^{(\ell)}\right)$$

During training, sample $m_{\text{drop}, 0} \sim \operatorname{Bernoulli}(0.8)$ and $m_{\text{drop}, k \ge 1} \sim \operatorname{Bernoulli}(0.5)$. At test time, step $k = 0$ uses the live cached Mamba-2 state ($m_{\text{drop}, 0} = 1$), while imagined future steps $k \ge 1$ set $m_{\text{drop}, k} = 0$ and roll out purely in pointwise $z$-space. Prediction targets always remain pointwise $z_{k+1}^{(\ell)}$.

#### E. Causal EMA Smoothing, Residual Mamba-2 Dechunker ($\mathcal{D}_{\text{hnet}}^{(\ell)}$) & Top-Down AdaLN Feedback

During Pass 2 ($\ell = L$ down to $1$), once $F^{(\ell)}$ outputs $\hat{z}_{1:K_\ell-1}^{(\ell)}$, form the strictly causal chunk summary at boundary $k$:

$$\tilde{u}_k^{(\ell)} = \operatorname{sg}\!\left[z_k^{(\ell)}\right] + \operatorname{zero\_proj}_{\text{pred}}^{(\ell)}\!\left(\operatorname{sg}\!\left[\hat{z}_k^{(\ell)}\right]\right), \qquad \hat{z}_0^{(\ell)} \equiv z_0^{(\ell)}$$

Because $\hat{z}_k^{(\ell)}$ uses only chunks $< k$ and actions ending at $t_k - 1$, $\tilde{u}_k^{(\ell)}$ has zero future leakage.

1. **Causal EMA Smoothing (in `float32`, using $\hat{p}^{\text{smooth}}$):** Attenuate uncertain boundaries across the compressed chunk stream:

$$\bar{u}_0^{(\ell)} = \tilde{u}_0^{(\ell)}, \qquad \bar{u}_k^{(\ell)} = \hat{p}_{t_k}^{\text{smooth},\, (\ell)} \tilde{u}_k^{(\ell)} + \left(1 - \hat{p}_{t_k}^{\text{smooth},\, (\ell)}\right)\bar{u}_{k-1}^{(\ell)} \quad (k \ge 1)$$

2. **Causal Upsampling with Straight-Through Estimator (STE):** For every lower timestep $t \in \{0, \dots, T_{\ell-1}-1\}$, let $k(t) = \left(\sum_{j=0}^{t} b_j^{(\ell)}\right) - 1$ be the active chunk index:

$$c_t^{\text{ste}} = \left(\hat{p}_t^{\text{smooth},\, (\ell)}\right)^{b_t^{(\ell)}} \left(1 - \hat{p}_t^{\text{smooth},\, (\ell)}\right)^{1 - b_t^{(\ell)}}, \qquad \tilde{z}_t^{(\ell)} = \Big(c_t^{\text{ste}} + \operatorname{sg}\!\left[1 - c_t^{\text{ste}}\right]\Big) \cdot \bar{u}_{k(t)}^{(\ell)}$$

3. **Residual Mamba-2 Dechunking Decoder ($\mathcal{D}_{\text{hnet}}^{(\ell)}$):** Pass $[\tilde{z}_t^{(\ell)},\; \operatorname{RMSNorm}(\operatorname{sg}[a_{t-1}^{(\ell-1)}])]$ (with **no** skip connection to uncompressed $z_t^{(\ell-1)}$) through a 1-layer (configurable to 2-layer) causal Mamba-2 decoder $\mathcal{D}_{\text{hnet}}^{(\ell)}$ (width $d$, final `RMSNorm`) with a zero-initialized output projection:

$$c_t^{(\ell \to \ell-1)} = \tilde{z}_t^{(\ell)} + \operatorname{zero\_proj}_{\text{dec}}^{(\ell)}\!\left(\mathcal{D}_{\text{hnet}}^{(\ell)}\!\left(\left[\tilde{z}_t^{(\ell)},\; \operatorname{RMSNorm}\!\left(\operatorname{sg}\!\left[a_{t-1}^{(\ell-1)}\right]\right)\right]\right)\right) \in \mathbb{R}^d$$

4. **Dual Sink of $c_t^{(\ell \to \ell-1)}$:**
   * **Bottleneck Dechunking Loss (Train Only):** $\mathcal{L}_{\text{dechunk}}^{(\ell)} = \operatorname{MaskedMSE}\!\left(c_t^{(\ell \to \ell-1)},\; \operatorname{sg}\!\left[y_t^{(\ell)}\right],\; m^{(\ell-1)}\right)$. At initialization, $c_t^{(\ell \to \ell-1)} = \tilde{z}_t^{(\ell)}$, giving immediate well-signed router gradients (pushing $p_t$ upward whenever $y_t$ diverges from stale anchor $\bar{u}_{k(t)}$ under SIGReg isotropy); as $\mathcal{D}_{\text{hnet}}^{(\ell)}$ learns smooth action-conditioned extrapolation, steady motion incurs low MSE while physical regime shifts force boundaries.
   * **Top-Down AdaLN Feedback into $F^{(\ell-1)}$ (Train + Test):** Add $\operatorname{zero\_proj}_{\text{adaln}}^{(\ell)}\!\left(c_t^{(\ell \to \ell-1)}\right)$ into $F^{(\ell-1)}$'s AdaLN conditioning vector at timestep $t$ when predicting $\hat{z}_{t+1}^{(\ell-1)}$ (controlled by config flag `use_topdown_adaln: true`).

### 3.3 Exact Tensor Shape Trace ($B = 128$, $T_1 = 32$, $d = 192$, $L = 3$)

| Stage | Tensor(s) | Shape | Notes |
| :--- | :--- | :--- | :--- |
| **Level 1 Base** | `Z1`, `m1` | `[128, 32, 192]`, `[128, 32]` | Pointwise ViT-Tiny $E^{(1)}$; short episodes padded & masked |
| **Level 1 Actions** | `A1` | `[128, 31, d_a1]` | 5-step primitive action block embeddings |
| **L1 $\to$ L2 Pass 1** | `Y2`, `H2`, `p_ratio2`, `p_smooth2`, `b2` | `[128, 32, 192]`, `[128, 32, 192]`, `[128, 32]` × 3 | Pointwise $E^{(2)}$, 2-layer Mamba-2 $\mathcal{E}_{\text{hnet}}^{(2)}$, calibrated split-temp router |
| **L2 Gathered** | `Z2`, `H2_chk`, `m2` | `[128, K2, 192]`, `[128, K2, 192]`, `[128, K2]` | Rectangular padded ($K_2 \le 32$, avg $\approx 16$ at $N_2=2$) |
| **L2 Seg Actions** | `seg_mask_2`, `A2_pref` | `[128, 1, 31, 31]`, `[128, 31, 4]` | Single-pass 1-layer Causal Segment-Masked Transformer $A^{(2)}$ |
| **L2 Actions & Span** | `A2`, `dt2` | `[128, K2-1, 4]`, `[128, K2-1]` | Gathered at `t_idx[:, 1:] - 1` + integer spans $\Delta t_k^{(2)}$ |
| **L2 $\to$ L3 Pass 1** | `Y3`, `H3`, `p_ratio3`, `p_smooth3`, `b3` | `[128, K2, 192]`, `[128, K2, 192]`, `[128, K2]` × 3 | Identical recursive DC stage over Level-2 chunks |
| **L3 Gathered** | `Z3`, `A3`, `dt3` | `[128, K3, 192]`, `[128, K3-1, 4]`, `[128, K3-1]` | Rectangular padded ($K_3 \le K_2$, avg $\approx 8$ at $N_3=2$) |
| **Pass 2 (L3)** | `Z3_hat`, `u3_bar`, `c_3to2` | `[128, K3-1, 192]`, `[128, K3, 192]`, `[128, K2, 192]` | Predictor $F^{(3)}$ + EMA smooth + residual $\mathcal{D}_{\text{hnet}}^{(3)}$ |
| **Pass 2 (L2)** | `Z2_hat`, `u2_bar`, `c_2to1` | `[128, K2-1, 192]`, `[128, K2, 192]`, `[128, 32, 192]` | Predictor $F^{(2)}$ (with `c_3to2`) + residual $\mathcal{D}_{\text{hnet}}^{(2)}$ |
| **Pass 2 (L1)** | `Z1_hat` | `[128, 31, 192]` | Predictor $F^{(1)}$ conditioned on `A1` + `zero_proj(c_2to1[:, :-1])` |

### 3.4 Gradient Flow & Stop-Gradient Contract

| Loss Term | Modules Receiving Gradients | Blocked by `sg[·]` / Discrete Index | Responsibility |
| :--- | :--- | :--- | :--- |
| $\mathcal{L}_{\text{pred}}^{(\ell)}$ | $E^{(1 \dots \ell)},\; A^{(1 \dots \ell)},\; F^{(\ell)}$, plus $\mathcal{E}_{\text{hnet}}^{(\ell)}$ (if dual-stream), plus $\mathcal{D}_{\text{hnet}}^{(\ell+1)}$ & router$_{\ell+1}$ (via AdaLN) | Discrete boundary index $t_k$ | Multi-level JEPA dynamics + slow-to-fast feedback usefulness |
| $\text{SIGReg}(Z^{(\ell)}, m^{(\ell)})$ | $E^{(1 \dots \ell)}$ | Router, Mamba-2 encoders/decoders | Masked isotropic Gaussian anti-collapse across valid chunks |
| $\mathcal{L}_{\text{dechunk}}^{(\ell)}$ | $\mathcal{E}_{\text{hnet}}^{(\ell)},\; W_q^{(\ell)},\; W_k^{(\ell)},\; \mathcal{D}_{\text{hnet}}^{(\ell)},\; \text{zero\_proj}_{\text{dec}}^{(\ell)}$ | $E^{(1 \dots \ell)},\; F^{(\ell)},\; A^{(\ell-1)}$ | Dense per-step bottleneck gradient aligning boundaries to physical shifts |
| $\mathcal{L}_{\text{ratio}}^{(\ell)}$ | $\mathcal{E}_{\text{hnet}}^{(\ell)},\; W_q^{(\ell)},\; W_k^{(\ell)}$ | All world-model weights | Regulates empirical boundary rate to target compression $N_\ell$ |
| $\mathcal{L}_{\text{dur}}^{(\ell)}$ | $D^{(\ell)},\; A^{(\ell)}$ (lightweight) | $E^{(1 \dots \ell)}$ | Teaches $D^{(\ell)}$ to decode expected duration $\hat{\Delta}_k$ for planning |

---

## 4. Training Objective, Signal Propagation & Data Pipeline

### 4.1 Joint Training Loss

All $L$ levels train jointly end-to-end with no EMA target encoder and no stop-gradient on state prediction targets:

$$\mathcal{L}_{\text{total}} = \sum_{\ell=1}^{L} \Big(\mathcal{L}_{\text{pred}}^{(\ell)} + \lambda_{\text{sig}}^{(\ell)}\,\text{SIGReg}\!\left(Z^{(\ell)},\, m^{(\ell)}\right)\Big) + \sum_{\ell=2}^{L} \Big(\alpha_{\text{dec}}\,\mathcal{L}_{\text{dechunk}}^{(\ell)} + \alpha_{\text{ratio}}\,\mathcal{L}_{\text{ratio}}^{(\ell)} + \alpha_{\text{dur}}\,\mathcal{L}_{\text{dur}}^{(\ell)}\Big)$$

* **Masked Latent Prediction ($\mathcal{L}_{\text{pred}}^{(\ell)}$):** Teacher-forced one-step MSE averaged over all valid consecutive chunk transitions ($m_{b, k}^{\text{trans}} = 1$), normalized per valid transition so clips with more chunks do not dominate.
* **Masked SIGReg ($\text{SIGReg}(Z^{(\ell)}, m^{(\ell)})$):** Compute H-JEPA's $M = 1024$ sketched Epps–Pulley normality test in `float32` strictly over valid flattened rows $\{z_{b, k}^{(\ell)} : m_{b, k}^{(\ell)} = 1\}$ with valid-count-weighted DDP aggregation (Section 2.2). Guard with $N_{\min} = 16$ valid rows (returning `0.0` only on degenerate sparse batches).
* **DDP-Global Count-Synced Sharpened Compression Ratio Loss ($\mathcal{L}_{\text{ratio}}^{(\ell)}$, in `float32`):** Enforces target average compression ratio $N_\ell$ (default $N_\ell = 2.0$) across valid non-initial tokens ($t \ge 1$) using sharp $\hat{p}^{\text{ratio}}$ ($T_{\text{ratio}} = 0.10$). Under DDP, coalesce `[hard_local, soft_local, count_local]` in a single `no_grad` `all_reduce(SUM)` (clamping `count_global` *after* reduction so `T == 1` ranks never corrupt counts) and apply exact gradient scaling `soft_global = W * soft_local + (soft_total_det - W * soft_local.detach())` so multi-GPU forward loss and averaged gradients match single-GPU full-batch execution identically:

$$F_\ell = \frac{\sum_{\text{all devs}} \sum_{b, t \ge 1} m_{b, t}^{(\ell-1)} b_{b, t}^{(\ell)}}{\sum_{\text{all devs}} \sum_{b, t \ge 1} m_{b, t}^{(\ell-1)}}, \qquad G_\ell = \frac{\sum_{\text{all devs}} \sum_{b, t \ge 1} m_{b, t}^{(\ell-1)} \hat{p}_{b, t}^{\text{ratio},\, (\ell)}}{\sum_{\text{all devs}} \sum_{b, t \ge 1} m_{b, t}^{(\ell-1)}}$$

$$\mathcal{L}_{\text{ratio}}^{(\ell)} = \frac{N_\ell}{N_\ell - 1}\Big((N_\ell - 1) F_\ell G_\ell + (1 - F_\ell)(1 - G_\ell)\Big)$$

* **Bottleneck Dechunking Loss ($\mathcal{L}_{\text{dechunk}}^{(\ell)}$):** Masked MSE between $c_t^{(\ell \to \ell-1)}$ and $\operatorname{sg}[y_t^{(\ell)}]$ over valid tokens $m_{b, t}^{(\ell-1)} = 1$.
* **Log-Duration Loss ($\mathcal{L}_{\text{dur}}^{(\ell)}$):** Masked Smooth-L1 loss ($\beta_{\text{huber}} = 0.2$) between $\log \hat{\Delta}_k^{(\ell)}$ and $\log \Delta t_k^{(\ell)}$ over valid transitions $m_{b, k}^{\text{trans}} = 1$.
* **Default Loss Weights:** $\alpha_{\text{dec}} = 1.0$, $\alpha_{\text{ratio}} = 0.02$, $\alpha_{\text{dur}} = 0.05$; $\lambda_{\text{sig}}$ matches H-JEPA Table 4 ($0.18$ FourRoom; $0.09$ Push-T, Cube, AntMaze). IDM remains disabled on simulated benchmarks.

### 4.2 Signal Propagation & Optimization Stability

* **Optimizer & Precision:** AdamW, weight decay $10^{-3}$, 1% linear warmup + cosine decay (stepped per optimizer step), gradient norm clip $1.0$, native `bf16-mixed` on Ampere+ GPUs or `16-mixed` on Turing/Pascal test GPUs (keep cosine norms, causal EMA smoothing recursion, SIGReg, and ratio loss in `float32`).
* **Stage-Specific Learning Rate Modulation (H-Net Sec. 2.3):** Outer Mamba-2 + router stages process $N_\ell\times$ more tokens per step and dictate downstream boundaries, so they take higher peak LRs than inner predictors:
  * Level 1 world model ($E^{(1)}, A^{(1)}, F^{(1)}$): $5 \times 10^{-5}$
  * H-Net routing & dechunking stages ($\mathcal{E}_{\text{hnet}}^{(\ell)}, W_q^{(\ell)}, W_k^{(\ell)}, \mathcal{D}_{\text{hnet}}^{(\ell)}$): $1 \times 10^{-4}$ at $\ell = 2$, scaled by $1 / \sqrt{N_{\ell-1}}$ for $\ell \ge 3$
  * Upper world model ($E^{(\ell)}, A^{(\ell)}, F^{(\ell)}, D^{(\ell)}$): $1.5 \times 10^{-5}$ at $\ell = 2$; $1 \times 10^{-5}$ at $\ell \ge 3$.
* **Norm Balance & Zero-Init Discipline:** Apply `RMSNorm` to every branch entering $\mathcal{E}_{\text{hnet}}^{(\ell)}$ and $\mathcal{D}_{\text{hnet}}^{(\ell)}$ and at the end of each Mamba-2 stack. Strictly zero-initialize $\operatorname{zero\_proj}_{\text{in}}^{(\ell)}$, $\operatorname{zero\_proj}_{\text{pred}}^{(\ell)}$, $\operatorname{zero\_proj}_{\text{dec}}^{(\ell)}$, and $\operatorname{zero\_proj}_{\text{adaln}}^{(\ell)}$.
* **Effective Rank Monitoring & SADL Safety Guard:** Log uncentered RankMe pre-projector effective rank (`erank_min`, `center=False`) on $H^{(\ell)}$ across all levels every validation epoch (and throttled fit log steps). If FlashAttention/SDPA + SIGReg triggers paired rank collapse on any seed, enable the zero-parameter SADL supply regularizer ($\lambda_S = 0.01$, ~0.5%–0.8% overhead) behind a config flag.

### 4.3 Variable-Length Episode Data Loader

Standard H-JEPA rejects episodes shorter than $(n_L - 1)\prod_{\ell=2}^{L} s_\ell + 1$ Level-1 frames, discarding **42% of Push-T transitions at $L = 3$**. Replace fixed-window clip slicing with a **Variable-Length Episode Dataset** using fork-safe per-frame indexed HDF5 reads (Section 2.2):

* Sample clips of up to $T_1 = 32$ Level-1 frames truncated cleanly at episode boundaries, with minimum clip length $T_{\min} = 4$ Level-1 frames (0% Push-T episode rejection at $L = 2, 3$).
* Collate into fixed-shape rectangular tensors `frames [B, 32, C, H, W]`, `actions [B, 31, d_raw]`, and boolean `valid_mask [B, 32]` (right-aligned zero padding beyond `valid_len`).
* Every episode trains Level 1 and Level 2 on every epoch; Level 3 trains on all batch items producing $K_b^{(3)} \ge 2$ valid chunks (at $T_1 = 32, N_2 = N_3 = 2.0$, full clips average $\sim 8$ Level-3 chunks).

### 4.4 Canonical Config Schema (v3 `nadijepa` / `nadi_plan` + `hnet_temporal` Alias)

All routing, loss-weight, and inference-slider controls are exposed cleanly in the canonical Hydra blocks (`nadijepa:` in `config/train/*_nadijepa_l{2,3}.yaml`, `nadi_plan:` in `config/eval/*_nadijepa_l{2,3}.yaml`), with transparent Python fallback alias support for `hnet_temporal:` (`resolve_nadi_cfg` / `_resolve_nadi_plan_cfg`). All 8 variable-clip train configs (Arm 1b & Arm 6) keep `projector.norm: batchnorm` on Level 1 encoder/predictors and upper predictors (paired with `BatchNormRefreshCallback`):

```yaml
# Training config (nadijepa: block, v3)
nadijepa:
  mamba_backend: auto
  router_type: momentum_surprise      # momentum_surprise (v3) | cosine (legacy)
  min_chunk_dt: 2                     # causal debounce at L2 (1 at L3)
  tau_ema_momentum: 0.02              # DDP-synced EMA quantile tracker
  target_ratio: 3.0                   # N_2 = 3.0 on L2 (2.0 on L3)
  calibrate_thresholds: true          # Set false for fixed tau = 0.20 ablation (or set fixed_tau)
  fixed_tau: null                     # Optional explicit constant threshold override
  calibration_clips: 1024
  threshold_clamp: [0.01, 0.90]
  recalibrate_step: null
  recalibrate_epoch: null
  ratio_prob_mode: piecewise_linear   # Non-saturating ramp anchored at tau
  use_split_temp_sigmoid: true        # Set false to revert to raw score routing
  t_ratio: 0.10
  t_smooth: 0.25
  dechunk_weight: 0.5
  ratio_weight: 0.0
  dur_weight: 0.05
  surprise_weight: 0.5
  hnet_lr: 1.0e-04
  use_topdown_adaln: true
  use_chunk_context_residual: true

# Evaluation config (nadi_plan: block, v3)
nadi_plan:
  h_cap: 12
  sigma_dur: 1.5
  tau_temp: 0.25
  surprise_kappa: 3.0
  every_step_replan: false
  threshold_multiplier: 1.0           # Inference slider r in [0.8, 1.25]
  min_sched_steps: 2                  # Prevents sched_fired hijacking router at dt=1
  sched_slack: 1                      # sched threshold = max(floor, tau_plan + 1)
  eval_calibration_dataset: null      # Required explicitly whenever threshold_multiplier != 1.0
  eval_calibration_clips: 256
```

---

## 5. Test-Time Hierarchical Planning & Cascading Asynchronous Control

### 5.1 Persistent Recurrent Inference State (Per Upper Level $\ell = 2 \dots L$)

During closed-loop episode execution, maintain a lightweight inference cache per upper level $\ell \ge 2$:

* $\mathcal{E}_{\text{hnet}}^{(\ell)}$ Mamba-2 SSM step cache + previous router key $k_{\text{prev}}^{(\ell)}$.
* Causal EMA anchor $\bar{u}_{\text{cur}}^{(\ell)}$ (initialized at $t = 0$ from $z_0^{(\ell)}$).
* $\mathcal{D}_{\text{hnet}}^{(\ell)}$ Mamba-2 SSM step cache (supports lossless state cloning for parallel candidate rollouts).
* Executed lower-action prefix buffer $a_{\text{exec}}^{(\ell-1)}$ (list/tensor of the $e^{(\ell)}$ actions executed inside the current active level-$\ell$ chunk since its opening boundary $b^{(\ell)} = 1$).
* Active plan state: subgoal $\hat{z}_1^{(\ell),*}$, target macro-action $a_0^{(\ell),*}$, expected duration $\hat{\Delta}_0^{(\ell)}$, planned arrival step $\tau_{\text{plan}}^{(\ell)}$, and elapsed counter $e^{(\ell)}$.

Standalone current observations $o_{\text{now}}$ and goal snapshots $o_{\text{goal}}$ encode once bottom-up through pointwise encoders $E^{(1)} \to \dots \to E^{(L)}$ to yield $\{z_0^{(\ell)}\}$ and $\{g^{(\ell)}\}$.

### 5.2 Top-Level Planning ($\ell = L$) with Dynamic Horizon Decay

Maintain a **fixed-shape pre-allocated** 4,000-sample empirical ring buffer per upper level $\ell \ge 2$ storing training macro-actions `(4000, A_emb)` and chunk durations `(4000,)` alongside an integer `queue_len` buffer (serialized in checkpoints, DDP-safe) to compute Gaussian candidate initialization, 2nd–98th percentile clipping bounds, and the empirical real-step duration $\bar{\Delta}_\ell^{\text{real}} = 5 \cdot \prod_{j=2}^{\ell} \bar{\Delta}_j$.

* **Dynamic horizon decay:** Given remaining real episode steps $T_{\text{rem}}^{\text{env}}$ and $H_L^{\max} = \max(\text{horizon}_L,\; H_{\text{cap}})$ (default $H_{\text{cap}} = 12$), set $H_L = \min\!\left(H_L^{\max},\; \max\!\left(1,\; \lceil T_{\text{rem}}^{\text{env}} / \bar{\Delta}_L^{\text{real}} \rceil\right)\right)$, applying H-JEPA's level-skip rule whenever $H_\ell = 1$ (targeting the goal in the skipped upper space for FourRoom/AntMaze and the active space for Push-T/Cube).
* **Optimization:** Run H-JEPA's AdamW planner (up to 90 steps with early stopping) to minimize terminal goal distance $\|\hat{z}_{H_L}^{(L)} - g^{(L)}\|_2^2$ (using live $h_0^{(L)}$ on step $k = 0$ and $m_{\text{drop}, k} = 0$ on imagined steps $k \ge 1$).

### 5.3 Subgoal Handoff & Smooth Prefix-Weighted Soft-Arrival Cost ($\ell \to \ell - 1$)

Level $\ell$ hands three quantities down to level $\ell - 1$:

1. First optimized event subgoal: $\hat{z}_1^{(\ell),*} = F^{(\ell)}(x_{\text{pred}, 0}^{(\ell)}, a_0^{(\ell),*})$.
2. First optimized macro-action: $a_0^{(\ell),*}$.
3. Expected chunk duration (in level $\ell - 1$ steps): $\hat{\Delta}_0^{(\ell)} = D^{(\ell)}(\operatorname{sg}[z_0^{(\ell)}], a_0^{(\ell),*})$.

With $e = e^{(\ell)} \ge 0$ steps already executed inside the active chunk, set the remaining lower-level rollout horizon to:

$$H_{\ell-1} = \operatorname{clip}\!\left(\lceil \hat{\Delta}_0^{(\ell)} - e \rceil + 2,\; 2,\; \min\!\left(H_{\text{cap}},\, T_{\text{rem}}^{(\ell-1)}\right)\right)$$

(default $H_{\text{cap}} = 12$). On each AdamW iteration for candidate actions $a_{0:H_{\ell-1}-1}^{(\ell-1)}$:

1. **Top-down causal context rollout (exact train–test parity):** Clone $\mathcal{D}_{\text{hnet}}^{(\ell)}$'s cached SSM state and step it across $\tau = 0, \dots, H_{\ell-1}-1$ using constant active anchor $\bar{u}_{\text{cur}}^{(\ell)}$ and candidate actions $a_{0:\tau-1}^{(\ell-1)}$ to produce $c_\tau^{(\ell \to \ell-1)}$.
2. **Dynamics rollout & pointwise lifting:** Roll out $\hat{z}_{1:H_{\ell-1}}^{(\ell-1)}$ through $F^{(\ell-1)}$ conditioned on $(a_\tau^{(\ell-1)}, c_\tau^{(\ell \to \ell-1)})$ and lift every step pointwise via $E^{(\ell)}(\hat{z}_\tau^{(\ell-1)})$.
3. **Single-pass parallel Transformer prefix macro-actions:** Concatenate detached executed prefix with candidate suffix: $a_{\text{full}} = [\operatorname{sg}[a_{\text{exec}}^{(\ell-1)}],\; a_{0:H_{\ell-1}-1}^{(\ell-1)}]$ (length $e + H_{\ell-1}$, all `chunk_id = 0`, `rel_pos = 0 .. e + H_{ℓ-1} - 1`), and run **one causal pass** of $A^{(\ell)}$. Read out positions $e + \tau - 1$ ($\tau = 1, \dots, H_{\ell-1}$) to obtain all prefix macro-actions $\tilde{a}_\tau^{(\ell)}$ in parallel.
4. **Smooth Monotonic LogSumExp Soft-Arrival Cost (zero `argmax` discontinuity & zero gradient sign inversion):**

$$d_\tau = \left\|E^{(\ell)}\!\left(\hat{z}_\tau^{(\ell-1)}\right) - \hat{z}_1^{(\ell),*}\right\|_2^2, \qquad \text{term}_\tau = d_\tau + \beta_{\ell-1}\left\|\tilde{a}_\tau^{(\ell)} - a_0^{(\ell),*}\right\|_2^2$$

$$\log \tilde{\pi}(\tau) = \operatorname{log\_softmax}_\tau\!\left(-\frac{(\tau + e - \hat{\Delta}_0^{(\ell)})^2}{2\sigma_{\text{dur}}^2}\right), \qquad \gamma = D \cdot \tau_{\text{temp}}$$

$$\mathcal{C}^{(\ell-1)}\!\left(a_{0:H_{\ell-1}-1}^{(\ell-1)}\right) = -\gamma \operatorname{logsumexp}_{\tau=1}^{H_{\ell-1}}\!\left(\log \tilde{\pi}(\tau) - \frac{\text{term}_\tau}{\gamma}\right), \qquad w_\tau = \frac{\partial \mathcal{C}^{(\ell-1)}}{\partial \text{term}_\tau} > 0$$

Defaults: $\sigma_{\text{dur}} = 1.5$, $\tau_{\text{temp}} = 0.25$, $\beta_1 = 0.2$ on Push-T/Cube and $0.0$ on FourRoom/AntMaze. At a fresh handoff ($e = 0$), record $\tau_{\text{plan}}^{(\ell)} = \arg\max_\tau w_\tau$ from the converged winning plan.

### 5.4 Cascading Multi-Level Asynchronous Replanning & Inference Threshold Slider ($\ell = 2 \dots L$)

Mirroring H-Net's multi-stage autoregressive inference where higher stages only step when the stage directly below them emits a boundary pulse, closed-loop execution follows a recursive bottom-up wakeup cascade after executing 1 Level-1 primitive action block $a_0^{(1),*}$ (5 real env steps) and receiving $o_{t+1}$:

1. Encode $z_{t+1}^{(1)} = E^{(1)}(o_{t+1})$ and set `highest_replan_level = 1`.
2. Starting at $\ell = 2$:
   * Compute $y^{(\ell)} = E^{(\ell)}(z_{\text{new}}^{(\ell-1)})$, step $\mathcal{E}_{\text{hnet}}^{(\ell)}$ and $\mathcal{D}_{\text{hnet}}^{(\ell)}$ caches by 1 step, append the executed action to $a_{\text{exec}}^{(\ell-1)}$, and increment $e^{(\ell)} \leftarrow e^{(\ell)} + 1$.
   * Evaluate the online cosine router against inference threshold $\tau_\ell^{\text{eval}}$ (`eval_tau` if calibrated for multiplier $r \ne 1.0$, else stored training $\tau_\ell$):
     $$b_{\text{step}}^{(\ell)} = \mathbb{I}\!\left(s^{\text{cos}, (\ell)} \ge \tau_\ell^{\text{eval}}\right), \qquad \hat{p}_{\text{smooth},\,\text{step}}^{(\ell)} = \sigma\!\left(\frac{s^{\text{cos}, (\ell)} - \tau_\ell^{\text{eval}}}{T_{\text{smooth}}}\right)$$
     Offline validation calibration (`calibrate_eval_thresholds`) returns $\tau_\ell^{\text{eval}} \equiv \tau_\ell$ at $r = 1.0$, warns outside $[0.7, 1.4]$, and for $r \ne 1.0$ (requiring explicit `nadi_plan.eval_calibration_dataset`) sweeps validation clips sequentially ($\ell = 2 \to L$) setting $q_{\text{eval}} = \operatorname{clip}(r \cdot F_\ell^{\text{val}}, 0.05, 0.95)$ and $\tau_\ell^{\text{eval}} = \text{quantile}(s^{\text{cos}, (\ell)}, 1 - q_{\text{eval}})$.
   * Also check scheduled completion ($e^{(\ell)} \ge \tau_{\text{plan}}^{(\ell)}$) and optional slow-space surprise safety fallback ($\|y^{(\ell)} - E^{(\ell)}(\hat{z}_{\text{new}}^{(\ell-1)})\|_2 > \mu_u^{(\ell)} + \kappa\sigma_u^{(\ell)}$, default $\kappa = 3.0$, ablatable to $+\infty$).
   * **If no trigger fires:** **Stop cascading upward** (all levels $> \ell$ remain asleep; neither their caches nor their planners run).
   * **If triggered:** Set `highest_replan_level = max(highest_replan_level, ℓ)`, compute completed macro-action $a_{\text{done}}^{(\ell)} = A^{(\ell)}(a_{\text{exec}}^{(\ell-1)})$, update $\bar{u}_{\text{cur}}^{(\ell)}$ via the causal EMA recursion using $\hat{p}_{\text{smooth},\,\text{step}}^{(\ell)}$, reset $e^{(\ell)} \leftarrow 0$ and clear $a_{\text{exec}}^{(\ell-1)}$, set $z_{\text{new}}^{(\ell)} = y^{(\ell)}$, and **continue cascading upward to $\ell + 1$** (if $\ell < L$).
3. **Top-down replanning:** Run the top-down planner **only from `highest_replan_level` down to Level 1**, keeping any active subgoals from levels $> \text{highest\_replan\_level}$ unchanged.
   * For $L = 2$: mid-chunk steps run cheap Level-1-only suffix tracking; boundary steps run Level $2 \to 1$.
   * For $L = 3$: mid-event steps (`b2 = 0`) run Level 1 only; micro-event shifts (`b2 = 1, b3 = 0`) wake Level $2 \to 1$ while Level 3 sleeps; macro-skill shifts (`b2 = 1, b3 = 1`) wake the full Level $3 \to 2 \to 1$ cascade.

---

## 6. Phased Implementation Plan & Automated Exit Criteria

### Phase 0: Repository Hardening, Mamba-2 Backend & Baseline Verification

* **Objective:** Verify the symbol map in Section 2.1 against `git@github.com:kevinghst/H-JEPA.git`, apply all mandatory upstream bug fixes in Section 2.2, establish the dual-backend Mamba-2 wrapper, and confirm baseline reproducibility before modifying model logic.
* **Key Tasks:**
  * Apply all Section 2.2 patches (`SIGReg` DDP broadcast + coalesced straight-through `all_reduce` + `float32`, fork-safe per-frame `HDF5Dataset`, `use_mask_token: false`, non-persistent `val` loader, step-interval `warmup_ratio`, `sync_dist=(stage != "fit")`, CPU `_draw_crop_start`, `16-mixed` NaN guard, throttled uncentered RankMe `erank`, rank-0 atomic writes, SLURM-gated `requeue_checkpoint`, and sharded eval `+eval.num_shards` / `+eval.shard_idx`).
  * Extend `ARPredictor` (`h_jepa/models/predictors/predictors.py`) and `Attention` (`h_jepa/models/module.py`) from fixed `num_frames = 3` to `max_seq_len = 32` (or RoPE toggle) with explicit boolean causal+padding masks (`is_causal=False` in SDPA).
  * Implement the dual-backend Mamba-2 wrapper (`mamba-ssm` fast CUDA kernel on Ampere+ Colab/Linux; automatic pure-PyTorch chunked Mamba-2 fallback on SM 7.5 T4 / CPU / macOS, sharing identical state dicts and `allocate_inference_cache` / `step` API; Section 8.2).
  * Run a 1-epoch unmodified smoke train + 2-task eval on FourRoom Distractors ($L = 2$) and confirm loading of official checkpoints (`jepa-world-models/h-jepa`).
* **Exit Criteria:**
  * 2-rank `gloo` DDP unit test (`tmp_path`, 30s timeout) confirming zero `c10d::allreduce_` warnings, exact global-batch `SIGReg` gradient parity (`1e-5`), and clean `DDP(find_unused_parameters=False)`.
  * Unmodified FourRoom $L = 2$ smoke train + eval succeeds cleanly with zero unused-parameter warnings.
  * Standalone Mamba-2 parity unit test: step-by-step cached rollout matches full-sequence parallel forward pass to within $10^{-4}$ in `float32` (and pure-PyTorch backend matches `mamba-ssm` to within $10^{-4}$ when CUDA kernel is present).

### Phase 1: Variable-Length Clip Loader & Masked Training (Establishes Arm 1b)

* **Objective:** Eliminate Push-T $L = 3$ episode rejection and build the mandatory **Arm 1b (Fixed-Stride H-JEPA + Variable-Clip Loader)** control.
* **Key Tasks:**
  * Implement the variable-length episode dataset ($T_1 = 32$, $T_{\min} = 4$) returning padded clips and boolean `valid_mask` using per-frame indexed HDF5 reads.
  * Implement masked teacher-forced MSE and valid-count-weighted masked DDP `SIGReg` (with $N_{\min} = 16$ guard).
  * Add validation-time uncentered RankMe `erank_min` logging on pre-projector features $H^{(\ell)}$ per level (and optional SADL $\lambda_S = 0.01$ config flag).
* **Exit Criteria:**
  * Unit test confirming 0% Push-T episode rejection at $L = 2, 3$ (recovering the 42% lost transitions).
  * Unit test confirming zero NaN losses or gradients when 80% of a synthetic batch is shorter than the Level-3 span.
  * Equivalence test: on full unpadded clips, masked MSE and valid-count-weighted masked DDP `SIGReg` match baseline H-JEPA to within $10^{-5}$ (including uneven valid-row counts across 2 DDP ranks).

### Phase 2: Bottom-Up Mamba-2 Router, Causal Segment-Masked Action Pooler & Duration Head

* **Objective:** Implement Pass 1 (recursive bottom-up unbounded dynamic chunking) with strict causality, fused SDPA action pooling, and rectangular batching.
* **Key Tasks:**
  * Implement $\mathcal{E}_{\text{hnet}}^{(\ell)}$ (2-layer causal Mamba-2 with RMSNorm balancing and persistent inference cache), pure cosine router ($W_q, W_k$ in `float32`), vectorized `b = (p >= 0.5) & valid_mask`, and rectangular `gather_and_pad`.
  * Implement the **1-layer Causal Segment-Masked Transformer** action pooler $A^{(\ell)}$ with vectorized `chunk_id`, `rel_pos`, sinusoidal intra-chunk positions, causal segment attention mask $M$ (`is_causal=False` in SDPA), and chunk-end gather (gracefully handling $K_\ell = 1$).
  * Implement the scalar log-duration head $D^{(\ell)}$ and masked H-Net $\mathcal{L}_{\text{ratio}}^{(\ell)}$ (in `float32`).
  * Upgrade empirical ring buffers to pre-allocated fixed-shape `(4000, A_emb)` + `(4000,)` duration tensors + `queue_len` counter per level $\ell \ge 2$, serialized cleanly in checkpoints.
* **Exit Criteria:**
  * **Strict causality test:** Perturbing frame $t+1$ or action $t+1$ produces identically zero delta on $h_{\le t}^{(\ell)}$, $p_{\le t}^{(\ell)}$, $b_{\le t}^{(\ell)}$, and $a_{\le t}^{\text{pref}}$.
  * **Segment isolation & prefix equivalence test:** On synthetic boundaries `b = [1, 0, 0, 1, 0, 1]`, full-sequence masked output $a_2^{\text{pref}}$ matches a standalone causal pass of $A^{(\ell)}$ on slice $a_{0:2}$ to within $10^{-6}$, $a_4^{\text{pref}}$ matches slice $a_{3:4}$ to within $10^{-6}$, and backwarding $a_4^{\text{pref}}$ produces identically zero gradient on $a_{0:2}$.
  * **Unbounded span & degenerate batch test:** Clean forward/backward passes on (a) mixed spans from $\Delta t = 1$ up to $\Delta t = 25$ in the same batch, and (b) a synthetic $K_\ell = 1$ batch, with zero NaNs or shape errors.

### Phase 3: Top-Down Residual Dechunker, Slow-to-Fast AdaLN & Full Recursive U-Net Training

* **Objective:** Implement Pass 2 (top-down prediction, causal EMA smoothing, STE upsampling, residual Mamba-2 dechunking, and AdaLN injection) for arbitrary depth $L \ge 2$ and verify training stability.
* **Key Tasks:**
  * Implement causal EMA smoothing $\bar{u}_k^{(\ell)}$ (`float32`), causal upsampling with $\operatorname{STE}(c_t^{\text{ste}})$, residual Mamba-2 decoder $\mathcal{D}_{\text{hnet}}^{(\ell)}$ with `zero_proj_dec`, and bottleneck MSE $\mathcal{L}_{\text{dechunk}}^{(\ell)}$.
  * Wire `zero_proj_adaln` injection of $c_t^{(\ell \to \ell-1)}$ into $F^{(\ell-1)}$ (`use_topdown_adaln` flag) and optional `zero_proj_in` dual-stream chunk residual ($m_{\text{drop}}$) into $F^{(\ell)}$ (`use_chunk_context_residual` flag).
  * Implement stage-specific AdamW learning-rate parameter groups (Section 4.2) and the zero-weighted dummy touch on $K_\ell = 1$ batches for `DDP(find_unused_parameters=False)`.
* **Exit Criteria:**
  * **Pass-2 causality test ($L = 2$ and $L = 3$):** Perturbing frame $t+1$ produces identically zero delta on $\bar{u}_{\le k(t)}^{(\ell)}$, $c_{\le t}^{(\ell \to \ell-1)}$, and $\hat{z}_{\le t}^{(\ell-1)}$ at every level.
  * **Gradient audit test:** Confirm strictly non-zero gradients from $\mathcal{L}_{\text{dechunk}}^{(\ell)}$ into $(W_q^{(\ell)}, W_k^{(\ell)}, \mathcal{E}_{\text{hnet}}^{(\ell)}, \mathcal{D}_{\text{hnet}}^{(\ell)})$ and **identically zero** gradient from $\mathcal{L}_{\text{dechunk}}^{(\ell)}$ and $\mathcal{L}_{\text{ratio}}^{(\ell)}$ into $E^{(1 \dots \ell)}$.
  * **Pointwise goal consistency test:** Standalone single-frame encoding $E^{(L)}(\dots E^{(1)}(o_g))$ matches batched encoding to within $10^{-6}$.
  * **2-rank DDP test (normal + $K_\ell = 1$ batches):** Verify `DDP(find_unused_parameters=False)` completes cleanly on both normal and degenerate $K_\ell = 1$ batches with zero `c10d::allreduce_` warnings.
  * **FourRoom $L = 2$ & $L = 3$ convergence smoke tests:** Empirical boundary rates $F_2, F_3$ converge smoothly near $1 / N_\ell = 0.50 \pm 0.05$ without collapsing to $0$ or $1$, `erank_min` stays healthy, and $\mathcal{L}_{\text{dechunk}}^{(\ell)}$ decreases monotonically.

### Phase 4: Event-Space Planner, Persistent Caches & Cascading Asynchronous Execution

* **Objective:** Implement test-time planning with persistent multi-level Mamba-2 caches, executed-action prefix buffers, dynamic horizon decay, smooth soft-arrival optimization, and cascading asynchronous replanning.
* **Key Tasks:**
  * Implement persistent episode caches per upper level $\ell \ge 2$ with lossless SSM state cloning for parallel candidate rollouts.
  * Implement dynamic top-level horizon decay, single-pass causal Transformer prefix macro-actions over $[a_{\text{exec}}, a_{\text{cand}}]$, and the smooth Gaussian-prior Soft-Arrival Cost (Section 5.3).
  * Implement the recursive cascading asynchronous wakeup loop (Section 5.4) and instrument exact logging of per-level replan counts, per-solve GD iteration counts (`hit_max_iters`), predictor calls, and estimated planner TFLOPs per episode.
* **Exit Criteria:**
  * **Online cache & prefix parity test ($L = 2$ and $L = 3$):** Stepping $\mathcal{E}_{\text{hnet}}^{(\ell)}$ and $\mathcal{D}_{\text{hnet}}^{(\ell)}$ online reproduces full-sequence parallel outputs $p_t^{(\ell)}$ and $c_t^{(\ell \to \ell-1)}$ to within $10^{-4}$, and mid-chunk prefix macro-actions from $[a_{\text{exec}}, a_{\text{cand}}]$ match training-time segment-masked outputs to within $10^{-6}$.
  * **Smoothness & prefix-lock test:** Verify finite, continuous gradients of $\mathcal{C}^{(\ell-1)}$ across all candidate actions (and identically zero gradient into $a_{\text{exec}}^{(\ell-1)}$) for both $\beta_1 = 0$ and $\beta_1 = 0.2$ at $e = 0$ and mid-chunk $e > 0$.
  * **Cascading wakeup test ($L = 3$):** Verify on a synthetic trajectory that `b2 = 0` runs only Level 1; `b2 = 1, b3 = 0` wakes Level $2 \to 1$ while Level 3 stays asleep; `b2 = 1, b3 = 1` triggers full Level $3 \to 2 \to 1$ replanning; and forcing every-step mode replans all levels on every tick.

### Phase 5: Milestone-1 Benchmarks, Offline Latent X-Ray & Ablation Suite

* **Objective:** Execute publication-grade 3-seed sweeps (`42, 43, 44`) scoped to **Milestone 1: $L = 2, 3$ on FourRoom Distractors, Push-T, and OGBench Cube** ($T_1 = 32$, $N_2 = N_3 = 2.0$), before scaling to Milestone 2 ($L = 4$ Visual AntMaze).
* **Mandatory Diagnostics (verify on validation rollouts before full sweeps):**
  * **Fast Offline 3-in-1 Latent X-Ray + GD Landscape Audit (`scripts/probe_latents.py`):** Zero-GPU-cost evaluation on frozen checkpoints over held-out validation HDF5 episodes:
    1. *Episode-disjoint closed-form `RidgeCV` state probing* (`R²` and `NMSE` on `pre_proj` and `post_proj`; preloading non-pixel columns once and preferring `cuda` else `cpu` in auto mode).
    2. *Multi-step open-loop rollout MSE & NMSE* across horizons $h = 1 \dots 20$.
    3. *Latent-to-spatial goal-distance monotonicity* (Pearson $r$ and Spearman $\rho$ across $\Delta t \in \{5, 15, 30, 50, 75\}$).
    4. *GD planning-landscape audit:* Compare true-action cost `cost_gt` vs. converged AdamW `GD_final`, initial gradient norm $\|\partial \mathcal{C}/\partial a\|$, planned vs. GT direction cosine similarity, and `planning_compute.json` `hit_max_iters` fraction—explicitly testing whether top-down AdaLN feedback and soft-arrival cost smooth the planning landscape around maze doorways rather than creating sharper GD local minima.
  * **Distractor Sensitivity Check (FourRoom):** Compare boundary fire rate on frames where the blue distractor teleports against the background boundary rate (testing for low/mild sensitivity rather than literal immunity), while verifying boundary density peaks at doorway crossings and direction reversals.
  * **Selective Abstraction Probes (H-JEPA Fig. 4):** Verify ego-position probe NMSE stays near $0$ across levels while distractor NMSE rises monotonically.
  * **Physical Event Alignment & Unbounded Spans (Push-T & Cube):** Log Contact-Boundary IoU / Precision (do Level-2 boundaries concentrate at initial finger-to-block contact, slip events, and release moments?) and plot empirical histograms of learned chunk spans $\Delta t_k^{(2)}$ and $\Delta t_k^{(3)}$.
  * **Compute Pareto Curve:** Plot Planning Success Rate vs. Planner TFLOPs comparing Fixed-Stride H-JEPA, Every-Step `NadiJEPA`, and Cascading Event-Triggered `NadiJEPA`.

### Phase 5.5: Routing & Ratio-Loss Upgrade Exit Criteria (`tests/test_routing_and_ratio_upgrades.py`)

* **Calibration, Clamp, Recalibrate & Checkpoint Round-Trip Test:** Sequential calibration sets $\tau_\ell \in [0.15, 0.75]$ for $\ell = 2, 3$, matches $1/N_\ell \pm 0.03$ when unclamped, preserves exact `tau` across `state_dict()` save/load (with legacy fallback to `0.5`), enforces $b_t^{(\ell)} = 1 \iff \hat{p}_t^{\text{ratio}} \ge 0.5 \iff \hat{p}_t^{\text{smooth}} \ge 0.5$, fires `recalibrate_step` strictly once, and keeps `tau` frozen (`requires_grad == False`).
* **Split-Temperature Gradient Separation Test:** Verifies $\mathcal{L}_{\text{ratio}}$ flows strictly through `t_ratio = 0.10` and $\mathcal{L}_{\text{dechunk}}$ flows strictly through `t_smooth = 0.25`, retaining non-zero well-conditioned gradients on $W_q, W_k$ at $|s_t^{\text{cos}} - \tau_\ell| = 0.30$.
* **DDP Global Ratio-Loss Equivalence Test (Forward + Backward):** 2-rank DDP split with uneven `valid_mask` lengths and uneven chunk counts matches single-GPU full-batch scalar $\mathcal{L}_{\text{ratio}}^{(\ell)}$ and averaged $W_q, W_k$ gradients to within `1e-5` in `float32`.
* **Inference Threshold Slider & Online Parity Test:** Verifies `calibrate_eval_thresholds` at `r = 1.0` returns $\tau_\ell^{\text{eval}} == \tau_\ell$, warns outside `[0.7, 1.4]`, enforces explicit `eval_calibration_dataset` when `r != 1.0`, monotonically increases boundary/wakeup counts across `r in [0.8, 1.0, 1.25]`, and matches online step-by-step `(s_cos, b_step, p_smooth_step)` to full-sequence parallel outputs within `1e-4` in `float32`.

---

## 7. Unconfounded Publication-Grade Ablation Matrix

| Ablation Arm | Configuration Delta | Scientific Claim Isolated |
| :--- | :--- | :--- |
| **1a. Standard H-JEPA (Official)** | Fixed stride $s_\ell = 2$, original fixed-clip loader | Published reference frontier and Push-T $L = 3$ degradation baseline |
| **1b. Fixed-Stride + Variable-Clip Control (Mandatory)** | Fixed stride $s_\ell = 2$, padded variable-clip loader ($T_1 = 32$, 0% rejection) | Isolates gains from rescuing the 42% lost Push-T transitions vs. learned dynamic chunking |
| **2. No Top-Down AdaLN Feedback** | Keeps $\mathcal{D}_{\text{hnet}}^{(\ell)} + \mathcal{L}_{\text{dechunk}}^{(\ell)}$ for training, sets `use_topdown_adaln: false` | Isolates Goal #6 (slow-to-fast context feedback during dynamics rollout and planning) |
| **3. No Bottleneck Dechunker Loss** | Removes $\mathcal{L}_{\text{dechunk}}^{(\ell)}$ (router trained only via $\mathcal{L}_{\text{ratio}}^{(\ell)}$ + AdaLN feedback) | Proves the slow-space residual bottleneck prevents "lazy router" collapse |
| **4. Pointwise-Only Upper Input** | Sets `use_chunk_context_residual: false` (removes `zero_proj_in(H_chk)`) | Isolates Goal #3 (within-chunk Mamba-2 summary residual) vs. pure pointwise upper inputs |
| **4b. Uncalibrated Fixed Threshold** | Sets `calibrate_thresholds: false` ($\tau_\ell = 0.5$) and `use_split_temp_sigmoid: false` (raw $s^{\text{cos}}$) | Quantifies early-training stability from clamped threshold calibration + split temperatures |
| **5. Every-Step vs. Cascading Event Replanning + $r$ Sweep** | Same trained checkpoint; every-step replanning vs. router cascade swept across $r \in \{0.8, 1.0, 1.25\}$ | Quantifies test-time planner FLOP savings and the training-free compute Pareto slider |
| **6. Full `NadiJEPA`** | All components enabled (calibrated split-temp Mamba-2 router + Causal Segment-Masked Transformer $A^{(\ell)}$ + residual $\mathcal{D}_{\text{hnet}}$ + AdaLN + cascading event planner) | Complete 6/6 neural event tokenizer across FourRoom, Push-T, and Cube ($L = 2, 3$, 3 seeds) |

---

## 8. Multi-Runtime Execution Playbook (Colab Full Runs, Kaggle Test Runs, `mamba-ssm` Portability & Cluster CLI)

The codebase must remain **100% runtime-agnostic**—controlled via standard Hydra CLI flags (`main_hjepa.py`, `eval.py`, `scripts/probe_latents.py`) so the exact same implementation runs across Google Colab, Kaggle, and Linux/SLURM without platform-specific forks.

### 8.1 Runtime Tier Strategy

| Runtime Tier | Typical Hardware | Primary Role | Storage & Persistence Layout |
| :--- | :--- | :--- | :--- |
| **Kaggle** *(test runs)* | `T4 x2` (15 GB × 2, 12h cap) | Fast smoke tests, unit-test gates, 1-seed prototype checks (`pusht-5k`, `antmaze-10k`, short epochs) | Datasets in `/tmp/hjepa_data` (`HJEPA_HOME`); symlink `ckpts -> /kaggle/working/ckpts`; `SKIP_TRAINING=True` resume from `/kaggle/input/**` |
| **Google Colab** *(full runs)* | `L4 24 GB` or `A100 40/80 GB` (1 GPU) | Full-dataset $L = 2, 3$ training ($T_1 = 32$), native `bf16-mixed`, `mamba-ssm` CUDA kernels, 3-seed sweeps (`42, 43, 44`) | Datasets on fast local SSD `/content/hjepa_data` (`HJEPA_HOME`); mount Google Drive and symlink `ckpts -> /content/drive/MyDrive/NadiJEPA/ckpts` so checkpoints & eval chunks survive disconnects |
| **Linux / SLURM** *(scale)* | Multi-GPU `A100`/`H100` (NVLink) | Full 3-seed matrices, $L = 4$ Visual AntMaze, DROID | Native `$HJEPA_HOME`; `SLURM_JOB_ID` automatically enables `spt` requeue checkpointing |

### 8.2 Dual-Backend Mamba-2 Portability (`mamba-ssm` CUDA + Pure-PyTorch Fallback)

Because `mamba-ssm` CUDA extensions require strict PyTorch/CUDA ABI matching and frequently fail or time out compiling on Kaggle `T4` (Turing SM 7.5), local CPU, or macOS dev machines, wrap $\mathcal{E}_{\text{hnet}}^{(\ell)}$ and $\mathcal{D}_{\text{hnet}}^{(\ell)}$ behind a clean `mamba_backend: auto | cuda | pytorch` flag:

* **`cuda` (auto-selected on Colab `L4`/`A100` & Linux Ampere+ when `mamba-ssm` imports cleanly):** Uses fused `mamba_ssm.Mamba2` kernels and native `allocate_inference_cache` / `step`.
* **`pytorch` (auto-selected on SM 7.5 `T4`, CPU, or macOS when `mamba-ssm` is absent):** Pure-PyTorch chunked selective-SSM implementation with **identical parameter names/shapes** (checkpoints transfer seamlessly between Kaggle, Colab, and clusters!) and an explicit `step()` cache method.
* **Parity guarantee:** Phase 0's unit test verifies `pytorch` vs. `cuda` forward/backward and parallel-vs-step outputs match within $10^{-4}$ in `float32`.

### 8.3 Adaptive Precision, `GLOBAL_BATCH_SIZE = 128` & $T_1 = 32$ VRAM Scaling

* **Exact `SIGReg` batch invariance:** Always fix `GLOBAL_BATCH_SIZE = 128` (`per_gpu_bs = 128 // actual_devices`) across 1-GPU Colab (`128/GPU`), 2-GPU Kaggle (`64/GPU`), and $N$-GPU clusters so `SIGReg`'s global batch scaling ($n = 128$) stays identical across platforms.
* **Auto-detected precision:** Detect native `bf16` via `torch.cuda.get_device_capability(0)[0] >= 8 and torch.cuda.is_bf16_supported(including_emulation=False)` → `bf16-mixed` on Colab `L4`/`A100`/clusters, `16-mixed` on Kaggle `T4`/`P100` or Colab Free `T4`.
* **$T_1 = 32$ ViT VRAM budget (`224×224`, `global_bs = 128`):**
  * Uncheckpointed ViT-Tiny encodes `128 × 32 = 4,096` frames (`~45 GB` on 1 GPU) or `64 × 32 = 2,048` frames/GPU on 2 GPUs (`~25 GB`—OOM on 15 GB T4 and 24 GB L4!).
  * **Rule:** Expose `level1.encoder.grad_checkpointing: auto | true | false`. Keep ViT checkpointing **off** on `A100 80 GB` (fastest); automatically enable HF ViT block gradient checkpointing (`use_reentrant=False`, cutting ViT activation VRAM ~5× to `~7–9 GB/GPU` at `64/GPU` or `~14–16 GB` at `128/GPU`) on `A100 40 GB`, `L4 24 GB`, and Kaggle `T4 15 GB` so `T_1 = 32` fits comfortably while preserving exact `global_bs = 128`.

### 8.4 Hardened Multi-GPU DDP, Notebook & Evaluation Hygiene

* **Container-scoped NCCL guards (only when `actual_devices > 1` on PCIe containers such as Kaggle `T4 x2`):**
  * Set `NCCL_P2P_DISABLE=1`, `NCCL_SHM_DISABLE=1`, `NCCL_IB_DISABLE=1`, `TORCH_NCCL_ASYNC_ERROR_HANDLING=1`, `PYTHONFAULTHANDLER=1`, `loader.prefetch_factor=2`, `+trainer.strategy=ddp`, and `+ddp_timeout_sec=600`.
  * **Never** set `PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"` under DDP (documented PyTorch 2.x + NCCL deadlock trigger).
  * **Never** disable P2P/SHM on NVLink multi-GPU clusters or add DDP overhead on single-GPU Colab (`devices=1`).
* **Pipe-safe notebook execution & resumable evaluation:**
  * Redirect training and eval subprocess stdout/stderr to log files (`train.log`, `eval_shard*.log`) with `+trainer.enable_progress_bar=false`, polling `spt/runs/**/summary.json` (30s) and `chunks/tasks_*.json` (10s) to prevent Jupyter 64 KB stdout pipe deadlocks.
  * Pass `hydra.output_subdir=null hydra.run.dir=.` to `eval.py` so multi-GPU eval shards (`+eval.num_shards=2 +eval.shard_idx={0,1}`) never race on Hydra's output directory.
  * Guard `uv venv` with `if not os.path.exists(VENV_PY):` for clean interactive reruns; exclude `*_epoch_*_object.ckpt`, `*/checkpoints/last.ckpt`, and `*/lightning_resume/*` from packaged `.zip` archives.
* **Pre-run gates & dataset transparency:**
  * Always run the `pytest` suite (including 2-rank `gloo` DDP tests using `tmp_path` + 30s timeout and a $K_\ell = 1$ degenerate batch test) before dataset download, and run a **3-minute smoke-test gate** (`MAX_EPOCHS=1`, `LIMIT_TRAIN_BATCHES=100`, `LIMIT_VAL_BATCHES=10`, `NUM_EVAL=2`) before launching multi-hour runs.
  * When prototyping on subset datasets (`pusht-5k`, `antmaze-10k`) on Kaggle, label them explicitly as subsets and execute final publication sweeps on the official full datasets (`jepa-world-models/h-jepa`, `quentinll/lewm-cube`) on Colab `A100` or clusters.
