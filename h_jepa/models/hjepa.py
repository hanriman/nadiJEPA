"""HJEPA Model Implementation"""

from collections.abc import Sequence
import torch
from torch import nn


class HJEPA(nn.Module):
	"""Hierarchical container for multiple JEPA models.

	Args:
		jepas: Ordered JEPA modules where jepas[0] is level 1,
			jepas[1] is level 2, etc.
	"""

	def __init__(
		self,
		jepas: Sequence[nn.Module],
		dc_stages: Sequence[nn.Module] | None = None,
		dynamic_chunking: bool = False,
		use_topdown_adaln: bool = True,
		use_chunk_context_residual: bool = True,
	):
		super().__init__()

		if not isinstance(jepas, Sequence):
			raise TypeError("jepas must be a sequence of nn.Module instances")
		if len(jepas) == 0:
			raise ValueError("jepas must contain at least one JEPA module")

		non_modules = [i for i, module in enumerate(jepas) if not isinstance(module, nn.Module)]
		if non_modules:
			raise TypeError(
				"All entries in jepas must be nn.Module instances; "
				f"invalid indices: {non_modules}"
			)

		# ModuleList ensures every JEPA is registered as a submodule.
		self.jepas = nn.ModuleList(jepas)
		self.dynamic_chunking = bool(dynamic_chunking)
		self.use_topdown_adaln = bool(use_topdown_adaln)
		self.use_chunk_context_residual = bool(use_chunk_context_residual)
		self.dc_stages = nn.ModuleList(dc_stages) if dc_stages is not None else nn.ModuleList()

	def get_dc_stage(self, level: int) -> nn.Module:
		"""Get the DynamicChunkStage for 1-based upper level l >= 2."""
		if level < 2 or level > self.num_levels:
			raise IndexError(f"DC stage level must be in [2, {self.num_levels}], got {level}")
		return self.dc_stages[level - 2]

	def encode_pointwise_all_levels(
		self,
		pixels: torch.Tensor,
		proprio: torch.Tensor | None = None,
	) -> dict[int, torch.Tensor]:
		"""Pointwise single-frame or batched bottom-up state encoding E^(1)->...->E^(L).

		Args:
			pixels: (B, T, C, H, W) or (B, C, H, W)
			proprio: Optional (B, T, D_p) or (B, D_p)
		Returns:
			dict mapping 1-based level -> embedding tensor matching input rank.
		"""
		squeeze_t = pixels.ndim == 4
		pix = pixels.unsqueeze(1) if squeeze_t else pixels
		info = {"pixels": pix}
		if proprio is not None:
			info["proprio"] = proprio.unsqueeze(1) if squeeze_t else proprio

		l1_out = self.jepas[0].encode(info, key="pixels")
		embeds: dict[int, torch.Tensor] = {1: l1_out["embed_0"]}
		prev_pixel = l1_out.get("pixel_embed_0")
		prev_proprio = l1_out.get("proprio_embed_0")

		for level in range(2, self.num_levels + 1):
			jepa = self.jepas[level - 1]
			if self._level_uses_proprio(level):
				l_in = {
					"pixel_in": prev_pixel,
					jepa.encoder.proprio_key: prev_proprio,
				}
				l_out = jepa.encode(l_in, key="pixel_in", chunk_temporal_inputs=False)
				prev_pixel = l_out.get("pixel_embed_0")
				prev_proprio = l_out.get("proprio_embed_0")
			else:
				l_out = jepa.encode(
					{"state_in": embeds[level - 1]},
					key="state_in",
					chunk_temporal_inputs=False,
				)
			embeds[level] = l_out["embed_0"]

		if squeeze_t:
			return {lvl: z[:, 0] for lvl, z in embeds.items()}
		return embeds

	def forward_dynamic_chunking(
		self,
		info: dict,
		*,
		forced_boundaries: dict[int, torch.Tensor] | None = None,
	) -> dict:
		"""Execute NadiJEPA's strictly two-pass recursive U-Net forward (Pass 1 bottom-up, Pass 2 top-down)."""
		from .dynamic_chunking import (
			compression_ratio_loss,
			gather_and_pad,
			log_duration_loss,
			router_forward_detailed,
			shift_prev_actions,
		)
		from .module import build_causal_padding_mask

		level_info = self._collect_level_info(info, 1)
		self._add_level_target_aliases(level_info, 1)
		pixels = level_info["pixels"]
		B, T1 = pixels.shape[:2]
		device = pixels.device

		vm1 = level_info.get("valid_mask")
		if vm1 is None:
			vm1 = torch.ones(B, T1, device=device, dtype=torch.bool)
		else:
			vm1 = vm1.to(device=device, dtype=torch.bool)

		# ---------------- PASS 1: BOTTOM-UP ENCODING & DYNAMIC CHUNKING ----------------
		l1_in = {"pixels": pixels, "action": level_info["action"], "valid_mask": vm1}
		if "proprio" in level_info:
			l1_in["proprio"] = level_info["proprio"]
		l1_out = self.jepas[0].encode(l1_in, key="pixels")

		out: dict = dict(info)
		out["embed_1"] = l1_out["embed_0"]
		if "pixel_embed_0" in l1_out:
			out["pixel_embed_1"] = l1_out["pixel_embed_0"]
		if "proprio_embed_0" in l1_out:
			out["proprio_embed_1"] = l1_out["proprio_embed_0"]
		out["action_1"] = l1_out["action_0"]
		out["valid_mask_1"] = vm1

		stage_cache: dict[int, dict] = {}
		for level in range(2, self.num_levels + 1):
			jepa = self.jepas[level - 1]
			stage = self.get_dc_stage(level)
			vm_prev = out[f"valid_mask_{level - 1}"]
			a_emb_prev = out[f"action_{level - 1}"]
			T_prev = vm_prev.size(1)

			# Pointwise slow state Y^(l) = E^(l)(Z^(l-1)) over valid lower tokens
			if self._level_uses_proprio(level):
				enc_in = {
					"state_in": out[f"pixel_embed_{level - 1}"],
					jepa.encoder.proprio_key: out[f"proprio_embed_{level - 1}"],
				}
			else:
				enc_in = {"state_in": out[f"embed_{level - 1}"]}
			enc_out = jepa.encoder.encode_info(
				enc_in, key="state_in", allow_cls_token=True, valid_mask=vm_prev
			)
			y_dense = enc_out["embed"].reshape(B, T_prev, -1)
			y_pixel = (
				enc_out["pixel_embed"].reshape(B, T_prev, -1)
				if "pixel_embed" in enc_out
				else None
			)
			y_proprio = (
				enc_out["proprio_embed"].reshape(B, T_prev, -1)
				if "proprio_embed" in enc_out
				else None
			)

			# Outer Mamba-2 encoder + calibrated split-temp router (cosine or momentum_surprise)
			a_prev_shifted = shift_prev_actions(a_emb_prev, T_prev)
			h_dense = stage.outer_encoder(y_dense, a_prev_shifted, valid_mask=vm_prev)
			r_out = router_forward_detailed(
				stage.router, h_dense, valid_mask=vm_prev, y_target=y_dense
			)
			s_cos_dense = r_out.s_cos
			p_ratio_dense = r_out.p_ratio
			p_smooth_dense = r_out.p_smooth
			b_dense = r_out.b
			if r_out.aux_loss is not None:
				out[f"surp_loss_level{level}"] = r_out.aux_loss
			if forced_boundaries is not None and level in forced_boundaries:
				b_dense = forced_boundaries[level].to(device=device, dtype=torch.bool) & vm_prev

			gathered = gather_and_pad(y_dense, h_dense, p_smooth_dense, b_dense, valid_mask=vm_prev)
			K_l = gathered.z_chk.size(1)

			# Gather pixel/proprio streams too if fusion encoder is active
			if y_pixel is not None:
				idx_p = gathered.t_idx.unsqueeze(-1).expand(-1, -1, y_pixel.size(-1))
				out[f"pixel_embed_{level}"] = y_pixel.gather(1, idx_p) * gathered.chunk_mask.unsqueeze(-1)
			if y_proprio is not None:
				idx_pr = gathered.t_idx.unsqueeze(-1).expand(-1, -1, y_proprio.size(-1))
				out[f"proprio_embed_{level}"] = y_proprio.gather(1, idx_pr) * gathered.chunk_mask.unsqueeze(-1)

			# 1-layer Causal Segment-Masked Transformer action pooler A^(l)
			a_chk_raw, a_pref = jepa.action_encoder(
				a_emb_prev, b_dense, gathered.t_idx, gathered.chunk_mask
			)
			if K_l >= 2:
				jepa._update_latent_action_queue(
					a_chk_raw, durations=gathered.dt, valid_mask=gathered.trans_mask
				)
				a_emb_l = jepa.action_embed(a_chk_raw) * gathered.trans_mask.to(
					dtype=a_chk_raw.dtype
				).unsqueeze(-1)
			else:
				a_emb_l = y_dense.new_zeros((B, 0, y_dense.size(-1)))

			out[f"embed_{level}"] = gathered.z_chk
			out[f"action_{level}"] = a_emb_l
			out[f"macro_action_raw_{level}"] = a_chk_raw
			out[f"valid_mask_{level}"] = gathered.chunk_mask
			out[f"trans_mask_{level}"] = gathered.trans_mask
			out[f"router_s_cos_{level}"] = s_cos_dense
			out[f"router_p_ratio_{level}"] = p_ratio_dense
			out[f"router_p_smooth_{level}"] = p_smooth_dense
			out[f"router_p_{level}"] = p_smooth_dense
			out[f"router_b_{level}"] = b_dense
			out[f"router_tau_{level}"] = r_out.tau
			out[f"chunk_dt_{level}"] = gathered.dt
			out[f"chunk_t_idx_{level}"] = gathered.t_idx
			out[f"h_dense_{level}"] = h_dense

			stage_cache[level] = {
				"y_dense": y_dense,
				"a_prev_shifted": a_prev_shifted,
				"s_cos_dense": s_cos_dense,
				"p_ratio_dense": p_ratio_dense,
				"p_smooth_dense": p_smooth_dense,
				"b_dense": b_dense,
				"gathered": gathered,
				"a_chk_raw": a_chk_raw,
				"a_pref": a_pref,
			}

		# ---------------- PASS 2: TOP-DOWN PREDICTION, DECHUNKING & ADALN ----------------
		c_topdown: torch.Tensor | None = None
		upper_stage: nn.Module | None = None

		for level in range(self.num_levels, 0, -1):
			jepa = self.jepas[level - 1]
			z_l = out[f"embed_{level}"]
			a_l = out[f"action_{level}"]
			vm_l = out[f"valid_mask_{level}"]
			K_l = z_l.size(1)

			if K_l >= 2:
				trans_mask = vm_l[:, :-1] & vm_l[:, 1:]
				# Optional dual-stream chunk context residual (Section 3.2D)
				if level >= 2 and self.use_chunk_context_residual:
					stage = self.get_dc_stage(level)
					h_chk = stage_cache[level]["gathered"].h_chk[:, :-1]
					if self.training:
						m_drop = torch.empty(B, K_l - 1, 1, device=device, dtype=z_l.dtype)
						m_drop[:, 0:1] = (torch.rand(B, 1, 1, device=device) < 0.8).to(z_l.dtype)
						if K_l - 1 > 1:
							m_drop[:, 1:] = (torch.rand(B, K_l - 2, 1, device=device) < 0.5).to(z_l.dtype)
					else:
						m_drop = torch.zeros(B, K_l - 1, 1, device=device, dtype=z_l.dtype)
						m_drop[:, 0:1] = 1.0
					x_pred = z_l[:, :-1] + m_drop * stage.zero_proj_in(h_chk)
				else:
					x_pred = z_l[:, :-1]

				cond = a_l[:, : K_l - 1]
				if c_topdown is not None and upper_stage is not None and self.use_topdown_adaln:
					cond = cond + upper_stage.zero_proj_adaln(c_topdown[:, : K_l - 1])

				attn_mask = build_causal_padding_mask(vm_l[:, :-1])
				z_hat = jepa.predict(x_pred, cond, attn_mask=attn_mask, valid_mask=trans_mask)
			else:
				trans_mask = vm_l.new_zeros((B, 0))
				z_hat = z_l[:, :0]

			out[f"pred_{level}"] = z_hat
			out[f"trans_mask_{level}"] = trans_mask

			if level >= 2:
				stage = self.get_dc_stage(level)
				sc = stage_cache[level]
				gathered = sc["gathered"]
				vm_prev = out[f"valid_mask_{level - 1}"]

				if getattr(stage.router, "router_type", "cosine") == "momentum_surprise":
					b_dense = sc["b_dense"]
					min_dt = max(1, int(getattr(stage.router, "min_chunk_dt", 1)))
					if b_dense.size(1) > 1:
						start_t = min_dt if b_dense.size(1) > min_dt else 1
						m_emp = vm_prev[:, start_t:].to(device=b_dense.device, dtype=torch.float32)
						denom_emp = m_emp.sum()
						if float(denom_emp.item()) <= 0.0 and start_t > 1:
							start_t = 1
							m_emp = vm_prev[:, 1:].to(device=b_dense.device, dtype=torch.float32)
							denom_emp = m_emp.sum()
						emp_rate = (
							(b_dense[:, start_t:].float() * m_emp).sum() / denom_emp
							if float(denom_emp.item()) > 0.0
							else b_dense.new_tensor(0.0, dtype=torch.float32)
						).detach()
					else:
						emp_rate = b_dense.new_tensor(0.0, dtype=torch.float32)
					loss_ratio = sc["p_ratio_dense"].new_tensor(0.0, dtype=torch.float32)
				else:
					loss_ratio, emp_rate = compression_ratio_loss(
						sc["p_ratio_dense"], sc["b_dense"], vm_prev, target_ratio=stage.target_ratio
					)
				out[f"ratio_loss_level{level}"] = loss_ratio
				out[f"boundary_rate_level{level}"] = emp_rate

				if K_l >= 2 and bool(gathered.trans_mask.any().item()):
					pred_dur = stage.duration_head(z_l[:, :-1], sc["a_chk_raw"])
					loss_dur = log_duration_loss(pred_dur, gathered.dt, gathered.trans_mask)
					out[f"pred_dur_{level}"] = pred_dur
					w_dt = gathered.trans_mask.float()
					out[f"mean_chunk_len_level{level}"] = (
						(gathered.dt.float() * w_dt).sum() / w_dt.sum().clamp_min(1.0)
					).detach()
				else:
					loss_dur = z_l.sum() * 0.0
					for p in stage.duration_head.parameters():
						if p.requires_grad:
							loss_dur = loss_dur + p.sum() * 0.0
					out[f"mean_chunk_len_level{level}"] = z_l.new_tensor(float(vm_prev.size(1)))
				out[f"dur_loss_level{level}"] = loss_dur

				c_next, u_bar, loss_dechunk = stage.dechunker(
					z_chk=z_l,
					z_hat=z_hat,
					p_chk=gathered.p_chk,
					p_full=sc["p_smooth_dense"],
					b_full=sc["b_dense"],
					a_prev_full=sc["a_prev_shifted"],
					valid_mask_prev=vm_prev,
					y_target_full=sc["y_dense"],
				)
				out[f"u_bar_{level}"] = u_bar
				out[f"c_topdown_{level}_to_{level - 1}"] = c_next
				out[f"dechunk_loss_level{level}"] = loss_dechunk

				c_topdown = c_next
				upper_stage = stage

		return out

	@property
	def num_levels(self) -> int:
		"""Number of levels in the hierarchy."""
		return len(self.jepas)

	def get_level(self, level: int) -> nn.Module:
		"""Get a JEPA by 1-based level index (level=1 -> jepas[0])."""
		if level < 1 or level > self.num_levels:
			raise IndexError(
				f"level must be in [1, {self.num_levels}], got {level}"
			)
		return self.jepas[level - 1]

	def __getitem__(self, idx: int) -> nn.Module:
		"""Get a JEPA by 0-based index (idx=0 -> level 1)."""
		return self.jepas[idx]

	def __len__(self) -> int:
		"""Number of levels in the hierarchy."""
		return self.num_levels

	def _level_uses_proprio(self, level: int) -> bool:
		"""Whether this level encodes pixel and proprio streams with a fusion encoder."""
		encoder = getattr(self.jepas[level - 1], "encoder", None)
		return hasattr(encoder, "pixel_encoder") and hasattr(encoder, "proprio_encoder")

	def _get_level_input_key(self, level: int) -> str:
		"""Key of the previous level's output this level encodes: pixel_embed_{level-1}
		for fusion (proprio) levels, embed_{level-1} otherwise."""
		if self._level_uses_proprio(level):
			return f"pixel_embed_{level - 1}"
		return f"embed_{level - 1}"

	def _collect_level_info(self, info: dict, level: int) -> dict:
		"""Return the entries of info with a "_level{level}" suffix, with the suffix
		stripped (e.g. pixels_level1 -> pixels)."""
		suffix = f"_level{level}"
		level_info = {}
		for info_key, value in info.items():
			if info_key.endswith(suffix):
				level_info[info_key[: -len(suffix)]] = value
		return level_info

	def _add_level_target_aliases(self, info: dict, level: int) -> None:
		"""Keep suffixed target streams alongside unsuffixed encoder inputs."""
		for info_key, value in list(info.items()):
			if info_key.startswith("action"):
				continue
			if not torch.is_tensor(value) or value.ndim < 3:
				continue
			info[f"{info_key}_level{level}"] = value

	def _random_crop_level_outputs(
		self,
		output: dict,
		level: int,
		target_len: int,
		extra_keys: set[str] | None = None,
		start: int | None = None,
	) -> None:
		"""Crop this level's outputs in place to target_len time steps: embed/
		pixel_embed/proprio_embed/action_{level}, every "*_level{level}" key and
		extra_keys, all at the same offset (start, or a random one if None).
		Only tensors whose time length matches the level's are cropped."""
		target_len = int(target_len)
		if target_len <= 0:
			return

		level_keys = {
			f"embed_{level}",
			f"pixel_embed_{level}",
			f"proprio_embed_{level}",
			f"action_{level}",
		}
		ref_keys = [f"embed_{level}", f"action_{level}"]
		if extra_keys:
			level_keys.update(extra_keys)
			ref_keys.extend(sorted(extra_keys))

		ref = None
		for ref_key in ref_keys:
			value = output.get(ref_key)
			if torch.is_tensor(value) and value.ndim >= 3:
				ref = value
				break

		if ref is None or ref.size(1) <= target_len:
			return

		seq_len = ref.size(1)
		if start is None:
			start = self._draw_crop_start(seq_len, target_len, ref.device)
		indices = torch.arange(start, start + target_len, device=ref.device)
		suffix = f"_level{level}"

		for output_key, value in list(output.items()):
			if not torch.is_tensor(value) or value.ndim < 3:
				continue
			if value.size(1) != seq_len:
				continue
			if output_key in level_keys or output_key.endswith(suffix):
				output[output_key] = value.index_select(1, indices)

	def _draw_crop_start(self, seq_len: int, target_len: int, device) -> int:
		"""Uniformly draw the start of a target_len crop on CPU (avoids CUDA .item() sync)."""
		return int(torch.randint(0, seq_len - target_len + 1, (), device="cpu").item())

	def _level_geometry(self, level: int) -> tuple[int, int]:
		"""(stride, window_size) with which this level chunks the level below."""
		jepa = self.jepas[level - 1]
		return int(getattr(jepa, "temporal_stride", 1)), int(getattr(jepa, "temporal_window_size", 1))

	def _draw_crops_and_level1_frames(self, seq_len: int, max_level: int, device):
		"""Draw every level's crop start up front and return the level-1 frames
		that any kept step at any level reads (directly or through the windows
		of the levels in between). Frames outside this set would be cropped away
		unseen, so the level-1 encoder can skip them."""
		lengths = {1: int(seq_len)}
		for level in range(2, max_level + 1):
			stride, window = self._level_geometry(level)
			lengths[level] = (lengths[level - 1] - window) // stride + 1

		crop_starts = {}
		kept = {}
		for level in range(1, max_level + 1):
			target_len = getattr(self.jepas[level - 1], "target_length", None)
			if target_len is None or int(target_len) <= 0 or lengths[level] <= int(target_len):
				crop_starts[level] = None
				kept[level] = set(range(lengths[level]))
				continue
			start = self._draw_crop_start(lengths[level], int(target_len), device)
			crop_starts[level] = start
			kept[level] = set(range(start, start + int(target_len)))

		needed = set(kept[max_level])
		for level in range(max_level, 1, -1):
			stride, window = self._level_geometry(level)
			needed = kept[level - 1] | {t * stride + k for t in needed for k in range(window)}
		return crop_starts, sorted(needed)

	def _encode_level1(self, info: dict, key: str, frame_indices) -> None:
		"""Run the level-1 encoder on the given frames (all of them when dense) and
		scatter the results into zero-filled full-length embed_1 / pixel_embed_1 /
		proprio_embed_1.
		Actions are encoded on the full stream (cheap, and higher-level pooling
		needs every chunk)."""
		ref = info[key]
		idx = torch.as_tensor(frame_indices, device=ref.device, dtype=torch.long)
		sparse_info = dict(info)
		sparse_info[key] = ref.index_select(1, idx)
		if "proprio" in info:
			sparse_info["proprio"] = info["proprio"].index_select(1, idx)

		level_out = self.jepas[0].encode(sparse_info, key=key)

		seq_len = ref.size(1)
		for output_name in ("embed", "pixel_embed", "proprio_embed"):
			sparse = level_out.get(f"{output_name}_0")
			if sparse is None:
				continue
			full = sparse.new_zeros(sparse.size(0), seq_len, *sparse.shape[2:])
			full[:, idx] = sparse
			info[f"{output_name}_1"] = full
		if "action_0" in level_out:
			info["action_1"] = level_out["action_0"]

	def _store_chunked_state_outputs(
		self,
		info: dict,
		level_out: dict,
		level: int,
	) -> None:
		"""Copy the target streams that JEPA.encode chunked to this level's time
		steps (level_out's "*_level{level-1}" keys) into info as "*_level{level}"."""
		ref = level_out.get("embed_0")
		if not torch.is_tensor(ref) or ref.ndim < 3:
			return

		current_len = ref.size(1)
		previous_level_suffix = f"_level{level - 1}"
		for info_key, value in level_out.items():
			if (
				info_key.startswith("action")
				or info_key.startswith("embed_")
				or info_key.startswith("pixel_embed_")
				or info_key.startswith("proprio_embed_")
				or info_key.startswith("proprio_input")
			):
				continue
			if not torch.is_tensor(value) or value.ndim < 3:
				continue

			if not info_key.endswith(previous_level_suffix):
				continue
			base_key = info_key[: -len(previous_level_suffix)]
			output_key = f"{base_key}_level{level}"

			if value.size(1) != current_len:
				raise ValueError(
					f"Cannot store '{output_key}': source '{info_key}' has "
					f"time length {value.size(1)}, but level {level} embeddings "
					f"have time length {current_len}."
				)
			info[output_key] = value

	def encode_hierarchical(self, info: dict, sparse_level1_encode: bool = True) -> dict:
		"""Encode the level-1 sequence ("pixels_level1", "action_level1") through
		all levels and randomly crop each level's outputs to its target length.

		When `valid_mask_level1` is present (variable-length Arm 1b), runs dense masked
		encoding across all valid tokens without random cropping and propagates
		`valid_mask_{level}` upward.
		"""
		level_info = self._collect_level_info(info, 1)
		self._add_level_target_aliases(level_info, 1)
		level1_working_keys = set(level_info)

		has_valid_mask = "valid_mask" in level_info and torch.is_tensor(level_info["valid_mask"])
		seq_len = level_info["pixels"].size(1)
		if sparse_level1_encode and not has_valid_mask:
			crop_starts, frame_indices = self._draw_crops_and_level1_frames(
				seq_len, self.num_levels, level_info["pixels"].device
			)
		else:
			crop_starts, frame_indices = {}, range(seq_len)
		self._encode_level1(level_info, "pixels", frame_indices)
		if has_valid_mask:
			level_info["valid_mask_1"] = level_info["valid_mask"].to(dtype=torch.bool)

		for level in range(2, self.num_levels + 1):
			jepa = self.jepas[level - 1]
			level_info["action"] = level_info[f"action_{level - 1}"]
			if has_valid_mask:
				level_info["valid_mask"] = level_info[f"valid_mask_{level - 1}"]
			if self._level_uses_proprio(level):
				level_info[jepa.encoder.proprio_key] = level_info[f"proprio_embed_{level - 1}"]

			level_out = jepa.encode(
				level_info,
				key=self._get_level_input_key(level),
				chunk_temporal_inputs=True,
			)
			self._store_chunked_state_outputs(level_info, level_out, level)
			for output_name in ("embed", "pixel_embed", "proprio_embed"):
				if f"{output_name}_0" in level_out:
					level_info[f"{output_name}_{level}"] = level_out[f"{output_name}_0"]
			level_info[f"action_{level}"] = level_out["action_0"]
			if has_valid_mask and "valid_mask" in level_out:
				level_info[f"valid_mask_{level}"] = level_out["valid_mask"].to(dtype=torch.bool)

		output = dict(info)
		output.update(
			{
				output_key: value
				for output_key, value in level_info.items()
				if output_key not in level1_working_keys and output_key != "proprio_input"
			}
		)

		if not has_valid_mask:
			for level in range(1, self.num_levels + 1):
				target_len = getattr(self.jepas[level - 1], "target_length", None)
				if target_len is None:
					continue
				extra_keys = level1_working_keys if level == 1 else None
				self._random_crop_level_outputs(
					output,
					level=level,
					target_len=target_len,
					extra_keys=extra_keys,
					start=crop_starts.get(level),
				)

		return output
