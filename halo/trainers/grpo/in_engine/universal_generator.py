"""Model-agnostic live-weight ``torch.inference_mode()`` rollout generator and adaptive co-inference load balancer
across vLLM and trainer GPUs (or standalone ``use_vllm=false``) for Full-FT and PEFT/LoRA.
Supports independent per-row adaptive ``K=4..16`` prompt-span speculative decoding and certified ``HeadSniper``
greedy decode. Builds on MIT-licensed ``keell0renz/ov-grpo`` (https://github.com/keell0renz/ov-grpo)."""

from __future__ import annotations

import importlib
import inspect
import logging
import os
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import Cache
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.env import env_int, head_sniper_enabled, speculative_decode
from halo.kernels.head_sniper import HeadSniper
from halo.kernels.prompt_span_draft import AdaptivePromptSpanController, verify_deterministic_draft
from halo.models.attention.gpt_oss_sinks import uses_gpt_oss_sinks
from halo.models.attention.layout import has_sliding_window_layers
from halo.models.attention.selection import FLASH_MAX_HEAD_DIM, has_attention_logit_softcap
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM, resolve_head_transform
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model

logger = logging.getLogger(__name__)

_STATIC_FLASH_DECODE_ATTN = "halo_static_flash_decode"
_active_static_kv_cache: list[StaticFlashKVCache | None] = [None]
_flash_kvcache_fn_cache: dict[tuple[int, int], Any] = {}


def _resolve_flash_attn_with_kvcache(device: torch.device) -> Any:
    """Resolve pre-installed ``flash_attn_with_kvcache`` (FA3 on Hopper SM90, FA2 on Ampere/Blackwell)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return None
    cap = torch.cuda.get_device_capability(device)
    if cap in _flash_kvcache_fn_cache:
        return _flash_kvcache_fn_cache[cap]
    major = cap[0]
    if major < 8:
        _flash_kvcache_fn_cache[cap] = None
        return None
    candidates = ("flash_attn_interface", "flash_attn_3", "flash_attn") if major == 9 else ("flash_attn",)
    resolved: Any = None
    for mod_name in candidates:
        try:
            mod = importlib.import_module(mod_name)
            fn = getattr(mod, "flash_attn_with_kvcache", None)
            if callable(fn):
                resolved = fn
                break
        except Exception:
            continue
    _flash_kvcache_fn_cache[cap] = resolved
    return resolved


class StaticFlashKVCache(Cache):
    """Pre-allocated ``[B, max_len, H_kv, D]`` KV cache with per-row ``cache_seqlens`` O(1) rollback."""

    def __init__(
        self,
        *,
        prompt_lens: list[int],
        max_p: int,
        max_cache_len: int,
        device: torch.device,
    ) -> None:
        super().__init__(layers=[])
        self.prompt_lens = [int(x) for x in prompt_lens]
        self.bsz = len(self.prompt_lens)
        self.max_p = int(max_p)
        self.max_cache_len = int(max_cache_len)
        self.device = device
        self.decoding = False
        self._max_seen_tokens = 0
        self.cache_seqlens = torch.zeros((self.bsz,), dtype=torch.int32, device=device)
        self.k_buffers: list[torch.Tensor | None] = []
        self.v_buffers: list[torch.Tensor | None] = []
        self.pending_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    @property
    def is_initialized(self) -> bool:
        return any(buf is not None for buf in self.k_buffers)

    @property
    def is_sliding(self) -> list[bool]:
        return [False] * max(len(self.k_buffers), 1)

    @property
    def has_previous_state(self) -> bool:
        return self._max_seen_tokens > 0

    def get_seq_length(self, layer_idx: int = 0) -> int:
        del layer_idx
        return self._max_seen_tokens

    def get_max_cache_shape(self, layer_idx: int = 0) -> int:
        del layer_idx
        return self.max_cache_len

    def get_mask_sizes(self, cache_position: int | torch.Tensor, layer_idx: int) -> tuple[int, int]:
        del layer_idx
        q_len = int(cache_position) if isinstance(cache_position, int) else int(cache_position.shape[0])
        return self._max_seen_tokens + q_len, 0

    def mark_prefill_done(self) -> None:
        self.decoding = True
        self.cache_seqlens = torch.tensor(self.prompt_lens, dtype=torch.int32, device=self.device)
        self._max_seen_tokens = max(self.prompt_lens, default=0)

    def advance(self, keep_per_row: list[int]) -> None:
        """Advance per-row ``cache_seqlens`` in-place (O(1) speculative rollback with zero KV copy)."""
        if not keep_per_row:
            return
        delta = torch.tensor(keep_per_row, dtype=torch.int32, device=self.device)
        self.cache_seqlens.add_(delta)
        self._max_seen_tokens += max(keep_per_row)

    def crop(self, max_length: int) -> None:
        self.cache_seqlens.clamp_(max=int(max_length))
        self._max_seen_tokens = min(self._max_seen_tokens, int(max_length))

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del cache_kwargs, kwargs
        while len(self.k_buffers) <= layer_idx:
            self.k_buffers.append(None)
            self.v_buffers.append(None)

        if not self.decoding:
            bsz, n_kv, seq_len, head_dim = key_states.shape
            k_buf = torch.empty(
                (bsz, self.max_cache_len, n_kv, head_dim), dtype=key_states.dtype, device=key_states.device
            )
            v_buf = torch.empty_like(k_buf)
            k_bshd = key_states.transpose(1, 2)
            v_bshd = value_states.transpose(1, 2)
            for b, p_len in enumerate(self.prompt_lens):
                if p_len > 0:
                    start = seq_len - p_len
                    k_buf[b, :p_len].copy_(k_bshd[b, start:])
                    v_buf[b, :p_len].copy_(v_bshd[b, start:])
            self.k_buffers[layer_idx] = k_buf
            self.v_buffers[layer_idx] = v_buf
            return key_states, value_states

        k_buf = self.k_buffers[layer_idx]
        v_buf = self.v_buffers[layer_idx]
        assert k_buf is not None and v_buf is not None
        self.pending_kv[layer_idx] = (
            key_states.transpose(1, 2).contiguous(),
            value_states.transpose(1, 2).contiguous(),
        )
        return k_buf, v_buf


def _static_kv_sdpa_step(
    q_bshd: torch.Tensor,  # [B, q_len, H_q, D]
    k_buf: torch.Tensor,  # [B, max_len, H_kv, D]
    v_buf: torch.Tensor,  # [B, max_len, H_kv, D]
    k_new: torch.Tensor,  # [B, q_len, H_kv, D]
    v_new: torch.Tensor,  # [B, q_len, H_kv, D]
    cache_seqlens: torch.Tensor,  # [B] int32
    scaling: float,
) -> torch.Tensor:
    """Exact PyTorch SDPA equivalent of ``flash_attn_with_kvcache`` (CPU/FP32 verification & fallback)."""
    bsz, q_len, h_q, dim = q_bshd.shape
    h_kv = k_buf.shape[2]
    group = h_q // h_kv
    out = torch.empty((bsz, q_len, h_q, dim), dtype=q_bshd.dtype, device=q_bshd.device)
    seqlens_cpu = cache_seqlens.tolist()
    for b in range(bsz):
        l_prev = int(seqlens_cpu[b])
        l_tot = l_prev + q_len
        k_buf[b, l_prev:l_tot].copy_(k_new[b])
        v_buf[b, l_prev:l_tot].copy_(v_new[b])
        q_row = q_bshd[b : b + 1].transpose(1, 2)  # [1, H_q, q_len, D]
        k_row = k_buf[b : b + 1, :l_tot].transpose(1, 2)  # [1, H_kv, l_tot, D]
        v_row = v_buf[b : b + 1, :l_tot].transpose(1, 2)
        if group > 1:
            k_row = k_row.repeat_interleave(group, dim=1)
            v_row = v_row.repeat_interleave(group, dim=1)
        attn_mask: torch.Tensor | None = None
        if q_len > 1:
            q_pos = torch.arange(l_prev, l_tot, device=q_bshd.device).unsqueeze(1)
            k_pos = torch.arange(l_tot, device=q_bshd.device).unsqueeze(0)
            attn_mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
        row_out = F.scaled_dot_product_attention(q_row, k_row, v_row, attn_mask=attn_mask, scale=scaling)
        out[b] = row_out[0].transpose(0, 1)
    return out


def _static_flash_decode_attention(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    del attention_mask, dropout, kwargs
    cache = _active_static_kv_cache[0]
    assert cache is not None and cache.decoding
    layer_idx = int(getattr(module, "layer_idx", 0))
    k_new, v_new = cache.pending_kv.pop(layer_idx)
    q_bshd = query.transpose(1, 2).contiguous()
    scale = float(query.shape[-1] ** -0.5) if scaling is None else float(scaling)

    flash_kv_fn = _resolve_flash_attn_with_kvcache(q_bshd.device)
    if flash_kv_fn is not None and q_bshd.dtype in (torch.bfloat16, torch.float16):
        out = flash_kv_fn(
            q_bshd,
            key,
            value,
            k=k_new,
            v=v_new,
            cache_seqlens=cache.cache_seqlens,
            softmax_scale=scale,
            causal=True,
        )
        return out, None
    out = _static_kv_sdpa_step(q_bshd, key, value, k_new, v_new, cache.cache_seqlens, scale)
    return out, None


def _no_op_decode_mask(**_kwargs: Any) -> None:
    return None


def _ensure_static_flash_decode_registered() -> None:
    if _STATIC_FLASH_DECODE_ATTN not in ALL_ATTENTION_FUNCTIONS:
        ALL_ATTENTION_FUNCTIONS.register(_STATIC_FLASH_DECODE_ATTN, _static_flash_decode_attention)
    if _STATIC_FLASH_DECODE_ATTN not in ALL_MASK_ATTENTION_FUNCTIONS:
        ALL_MASK_ATTENTION_FUNCTIONS.register(_STATIC_FLASH_DECODE_ATTN, _no_op_decode_mask)


class CoInferenceLoadBalancer:
    """Closed-loop adaptive split controller balancing vLLM (GPU 0) and trainer GPUs (GPU 1..W)."""

    def __init__(self) -> None:
        self._vllm_sec_per_seq: float | None = None
        self._local_sec_per_seq: float | None = None
        self._ema_alpha = 0.45

    def choose_vllm_count(self, total_n: int, world_size: int) -> int:
        """Choose how many of ``total_n`` prompts go to vLLM (GPU 0); the rest split across ``world_size`` trainers."""
        override = env_int("HALO_CO_INFERENCE_VLLM_SEQS", -1)
        if override is not None and override >= 0:
            return min(total_n, int(override))
        if total_n <= 1:
            return total_n

        # Step 1 (cold start): balanced split across vLLM + trainer GPUs.
        if self._vllm_sec_per_seq is None or self._local_sec_per_seq is None:
            if world_size == 1:
                return max(1, total_n // 2)
            return max(1, total_n // (world_size + 1))

        s_v = max(self._vllm_sec_per_seq, 1e-4)
        s_l = max(self._local_sec_per_seq, 1e-4)
        # Minimize wall time max(k * s_v, ceil((total_n - k) / world_size) * s_l).
        # Keep k in [1, total_n - 1] whenever trainer-side work strictly reduces wall time vs vLLM-only.
        best_k = total_n
        best_t = total_n * s_v
        for k in range(1, total_n):
            rem = total_n - k
            per_rank = (rem + world_size - 1) // world_size
            t_est = max(k * s_v, per_rank * s_l)
            if t_est < best_t:
                best_t = t_est
                best_k = k
        return best_k

    def observe(self, *, n_vllm: int, t_vllm: float, n_local_max: int, t_local: float) -> None:
        """Update per-sequence wall-time EMA from observed step timings."""
        if n_vllm > 0 and t_vllm > 0.0:
            sv = t_vllm / float(n_vllm)
            self._vllm_sec_per_seq = (
                sv
                if self._vllm_sec_per_seq is None
                else (1.0 - self._ema_alpha) * self._vllm_sec_per_seq + self._ema_alpha * sv
            )
        if n_local_max > 0 and t_local > 0.0:
            sl = t_local / float(n_local_max)
            self._local_sec_per_seq = (
                sl
                if self._local_sec_per_seq is None
                else (1.0 - self._ema_alpha) * self._local_sec_per_seq + self._ema_alpha * sl
            )


class UniversalInEngineGenerator:
    """Live-weight ``torch.inference_mode()`` batched generator for any Halo Full-FT or PEFT/LoRA model."""

    def __init__(
        self,
        model: nn.Module,
        *,
        pad_token_id: int | None = None,
    ) -> None:
        self.model = model
        self.base_model = base_transformers_model(model)
        self.backbone = hidden_state_backbone(model)
        self.lm_head = model.get_output_embeddings()
        self.config = getattr(self.base_model, "config", getattr(model, "config", None))
        self.device = next(model.parameters()).device
        self._pad_token_id = resolve_pad_token_id(pad_token_id, self.config)
        self._supports_logits_to_keep = supports_forward_kwarg(self.base_model.forward, "logits_to_keep")
        self._supports_position_ids = supports_forward_kwarg(self.base_model.forward, "position_ids")
        self._backbone_supports_pos = (
            supports_forward_kwarg(self.backbone.forward, "position_ids") if self.backbone is not None else False
        )
        self._head_sniper: HeadSniper | None = None
        try:
            self._head_transform = resolve_head_transform(model)
        except Exception:
            self._head_transform = IDENTITY_HEAD_TRANSFORM

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids_list: list[list[int]],
        *,
        max_new_tokens: int,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        min_p: float = 0.0,
        repetition_penalty: float = 1.0,
        eos_token_ids: int | list[int] | set[int] | None = None,
        seed: int | None = None,
        use_speculative: bool | None = None,
        use_head_sniper: bool | None = None,
        use_static_kv: bool | None = None,
    ) -> dict[str, Any]:
        """Generate ``len(prompt_ids_list)`` completions with exact policy log-probabilities."""
        bsz = len(prompt_ids_list)
        if bsz == 0 or max_new_tokens <= 0:
            return {"completion_ids": [[] for _ in range(bsz)], "logprobs": [[] for _ in range(bsz)]}

        stop_set = resolve_stop_ids(eos_token_ids, self.config)
        gen_seed = (int.from_bytes(os.urandom(8), "little") & 0x7FFFFFFF) if seed is None else int(seed)
        rng = torch.Generator(device=self.device).manual_seed(gen_seed)

        # Left-pad prompts into a single batched prefill tensor [B, P_max].
        prompt_lens = [len(p) for p in prompt_ids_list]
        max_p = max(prompt_lens)
        input_ids = torch.full((bsz, max_p), self._pad_token_id, device=self.device, dtype=torch.long)  # [B, P]

        comp_tokens: list[list[int]] = [[] for _ in range(bsz)]
        comp_logps: list[list[float]] = [[] for _ in range(bsz)]
        history_seqs: list[list[int]] = [list(p) for p in prompt_ids_list]
        finished = [False] * bsz

        want_sniper = (
            (head_sniper_enabled() if use_head_sniper is None else bool(use_head_sniper))
            and temperature <= 1e-6
            and repetition_penalty == 1.0
        )
        sniper = self._get_head_sniper() if want_sniper else None
        want_spec = (
            (speculative_decode() if use_speculative is None else bool(use_speculative))
            and repetition_penalty == 1.0
            and max_new_tokens >= 4
            and (bsz == 1 or self._supports_position_ids)
        )
        span_ctrl = AdaptivePromptSpanController(bsz, k_min=4, k_max=16) if want_spec else None
        max_draft_k = 16 if want_spec else 0
        max_mask = max_p + 2 * max_new_tokens + max_draft_k + 16
        full_attn_mask = torch.ones((bsz, max_mask), device=self.device, dtype=torch.long)
        full_attn_mask[:, :max_p] = 0
        for b, p_ids in enumerate(prompt_ids_list):
            p_len = len(p_ids)
            if p_len > 0:
                input_ids[b, max_p - p_len :] = torch.tensor(p_ids, device=self.device, dtype=torch.long)
                full_attn_mask[b, max_p - p_len : max_p] = 1
        cur_mask_len = max_p
        prefill_mask = full_attn_mask[:, :max_p]

        want_static_kv = self._can_use_static_flash_kv() and (
            (_resolve_flash_attn_with_kvcache(self.device) is not None)
            if use_static_kv is None
            else bool(use_static_kv)
        )
        static_kv: StaticFlashKVCache | None = (
            StaticFlashKVCache(
                prompt_lens=prompt_lens,
                max_p=max_p,
                max_cache_len=max_p + max_new_tokens + max_draft_k + 16,
                device=self.device,
            )
            if want_static_kv
            else None
        )

        was_training = self.model.training
        prev_use_cache = getattr(self.config, "use_cache", None)
        saved_attn_impls: list[tuple[Any, Any]] = []
        self.model.eval()
        if self.config is not None and hasattr(self.config, "use_cache"):
            self.config.use_cache = True

        try:
            # Prefill pass: compute KV / Mamba-2 recurrent cache and first completion token distribution.
            prefill_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": prefill_mask,
                "use_cache": True,
            }
            if static_kv is not None:
                prefill_kwargs["past_key_values"] = static_kv
            if self._supports_position_ids:
                pos_ids = prefill_mask.cumsum(dim=-1) - 1
                pos_ids.masked_fill_(prefill_mask == 0, 0)
                prefill_kwargs["position_ids"] = pos_ids

            bump_forward_generation()
            if sniper is not None and self.backbone is not None:
                if not self._backbone_supports_pos:
                    prefill_kwargs.pop("position_ids", None)
                bb_out = self.backbone(**prefill_kwargs)
                last_h = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]
                past_kv = getattr(bb_out, "past_key_values", None)
                del bb_out
                toks, _, lps = sniper.certified_argmax(last_h[:, -1, :])
            else:
                if self._supports_logits_to_keep:
                    prefill_kwargs["logits_to_keep"] = 1
                out = self.model(**prefill_kwargs)
                logits = out.logits[:, -1, :]  # [B, V]
                past_kv = getattr(out, "past_key_values", None)
                del out
                toks, lps = sample_batch_tokens(
                    logits=logits,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                    min_p=min_p,
                    repetition_penalty=repetition_penalty,
                    history_seqs=history_seqs,
                    rng=rng,
                )

            use_static_active = static_kv is not None and static_kv.is_initialized and past_kv is static_kv
            if use_static_active and static_kv is not None:
                static_kv.mark_prefill_done()
                _ensure_static_flash_decode_registered()
                _active_static_kv_cache[0] = static_kv
                for cfg_obj in self._attn_impl_configs():
                    saved_attn_impls.append((cfg_obj, cfg_obj._attn_implementation))
                    cfg_obj._attn_implementation = _STATIC_FLASH_DECODE_ATTN

            cur_pos = prefill_mask.sum(dim=-1, keepdim=True)  # [B, 1] next token position per row
            tok_list = toks.tolist()
            lp_list = lps.tolist()
            all_done = True
            for b in range(bsz):
                t_id = int(tok_list[b])
                comp_tokens[b].append(t_id)
                comp_logps[b].append(float(lp_list[b]))
                history_seqs[b].append(t_id)
                if t_id in stop_set or len(comp_tokens[b]) >= max_new_tokens:
                    finished[b] = True
                else:
                    all_done = False

            lead_tokens = toks.unsqueeze(1)  # [B, 1]
            can_crop_cache = (
                span_ctrl is not None
                and past_kv is not None
                and hasattr(past_kv, "crop")
                and callable(past_kv.crop)
                and not hasattr(past_kv, "conv_states")
                and not hasattr(past_kv, "ssm_states")
            )

            while not all_done:
                rem_tokens = [max(0, max_new_tokens - len(comp_tokens[b])) for b in range(bsz)]
                k_step = 0
                drafts: list[list[int]] = []
                row_eff_k = [0] * bsz
                if can_crop_cache and span_ctrl is not None:
                    drafts, row_eff_k, k_step = span_ctrl.propose(history_seqs, finished, rem_tokens)

                if k_step > 0 and span_ctrl is not None and past_kv is not None:
                    prev_kv_len = cur_mask_len
                    q_len = 1 + k_step
                    draft_t = torch.tensor(drafts, device=self.device, dtype=torch.long)  # [B, k_step]
                    verify_ids = torch.cat([lead_tokens, draft_t], dim=1)  # [B, q_len]
                    verify_pos = cur_pos + torch.arange(q_len, device=self.device, dtype=torch.long).unsqueeze(0)

                    if use_static_active:
                        step_kwargs: dict[str, Any] = {
                            "input_ids": verify_ids,
                            "attention_mask": None,
                            "past_key_values": past_kv,
                            "position_ids": verify_pos,
                            "use_cache": True,
                        }
                    else:
                        if cur_mask_len + q_len > full_attn_mask.shape[1]:
                            extra = max(q_len + 64, full_attn_mask.shape[1])
                            full_attn_mask = torch.cat(
                                [full_attn_mask, torch.ones((bsz, extra), device=self.device, dtype=torch.long)], dim=1
                            )
                        full_attn_mask[:, cur_mask_len : cur_mask_len + q_len] = 1
                        step_kwargs = {
                            "input_ids": verify_ids,
                            "attention_mask": full_attn_mask[:, : cur_mask_len + q_len],
                            "past_key_values": past_kv,
                            "use_cache": True,
                        }
                        if self._supports_position_ids:
                            step_kwargs["position_ids"] = verify_pos

                    bump_forward_generation()
                    if sniper is not None and self.backbone is not None:
                        if not self._backbone_supports_pos:
                            step_kwargs.pop("position_ids", None)
                        bb_out = self.backbone(**step_kwargs)
                        last_h = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]
                        past_kv = getattr(bb_out, "past_key_values", past_kv)
                        del bb_out
                        sniper_ids, _, sniper_lps = sniper.certified_argmax(last_h[:, -q_len:, :])
                        sniper_ids_cpu = sniper_ids.tolist()
                        sniper_lps_cpu = sniper_lps.tolist()
                        logits_v = None
                    else:
                        if self._supports_logits_to_keep:
                            step_kwargs["logits_to_keep"] = q_len
                        out = self.model(**step_kwargs)
                        logits_v = out.logits[:, -q_len:, :].float()  # [B, q_len, V]
                        past_kv = getattr(out, "past_key_values", past_kv)
                        del out
                        sniper_ids_cpu = None
                        sniper_lps_cpu = None

                    keep_per_row = [0 if finished[b] else 1 for b in range(bsz)]
                    next_lead = lead_tokens.squeeze(1).tolist()
                    all_done = True
                    for b in range(bsz):
                        if finished[b]:
                            continue
                        eff_k = row_eff_k[b]
                        if sniper_ids_cpu is not None and sniper_lps_cpu is not None:
                            emitted_toks: list[int] = []
                            emitted_lps: list[float] = []
                            n_acc = 0
                            hit_stop = False
                            for j in range(eff_k):
                                t_star = int(sniper_ids_cpu[b][j])
                                d_tok = int(drafts[b][j])
                                if d_tok == t_star:
                                    emitted_toks.append(d_tok)
                                    emitted_lps.append(float(sniper_lps_cpu[b][j]))
                                    n_acc += 1
                                    if d_tok in stop_set:
                                        hit_stop = True
                                        break
                                else:
                                    emitted_toks.append(t_star)
                                    emitted_lps.append(float(sniper_lps_cpu[b][j]))
                                    hit_stop = t_star in stop_set
                                    break
                            else:
                                bonus = int(sniper_ids_cpu[b][eff_k])
                                emitted_toks.append(bonus)
                                emitted_lps.append(float(sniper_lps_cpu[b][eff_k]))
                                hit_stop = bonus in stop_set
                        else:
                            assert logits_v is not None
                            emitted_toks, emitted_lps, n_acc, hit_stop = verify_deterministic_draft(
                                logits_row=logits_v[b],
                                draft_row=drafts[b],
                                eff_k=eff_k,
                                temperature=temperature,
                                top_p=top_p,
                                top_k=top_k,
                                min_p=min_p,
                                rng=rng,
                                stop_set=stop_set,
                            )

                        span_ctrl.observe(b, eff_k, n_acc)
                        rem = max_new_tokens - len(comp_tokens[b])
                        if len(emitted_toks) > rem:
                            emitted_toks = emitted_toks[:rem]
                            emitted_lps = emitted_lps[:rem]
                            n_acc = min(n_acc, max(0, rem - 1))
                        comp_tokens[b].extend(emitted_toks)
                        comp_logps[b].extend(emitted_lps)
                        history_seqs[b].extend(emitted_toks)
                        next_lead[b] = emitted_toks[-1]
                        keep_per_row[b] = 1 + n_acc
                        if hit_stop or len(comp_tokens[b]) >= max_new_tokens:
                            finished[b] = True
                        else:
                            all_done = False

                    if use_static_active and static_kv is not None:
                        static_kv.advance(keep_per_row)
                        for b in range(bsz):
                            cur_pos[b, 0] += keep_per_row[b]
                    else:
                        max_keep = max(max(keep_per_row), 1)
                        past_kv.crop(prev_kv_len + max_keep)
                        full_attn_mask[:, prev_kv_len : prev_kv_len + max_keep] = 0
                        for b in range(bsz):
                            if keep_per_row[b] > 0:
                                full_attn_mask[b, prev_kv_len : prev_kv_len + keep_per_row[b]] = 1
                            cur_pos[b, 0] += keep_per_row[b]
                        cur_mask_len = prev_kv_len + max_keep
                    lead_tokens = torch.tensor(next_lead, device=self.device, dtype=torch.long).unsqueeze(1)
                    continue

                # Standard 1-token autoregressive decode step using live KV / Mamba cache.
                active_before = [0 if finished[b] else 1 for b in range(bsz)]
                if use_static_active:
                    step_kwargs = {
                        "input_ids": lead_tokens,
                        "attention_mask": None,
                        "past_key_values": past_kv,
                        "position_ids": cur_pos,
                        "use_cache": True,
                    }
                else:
                    if cur_mask_len + 1 > full_attn_mask.shape[1]:
                        extra = max(64, full_attn_mask.shape[1])
                        full_attn_mask = torch.cat(
                            [full_attn_mask, torch.ones((bsz, extra), device=self.device, dtype=torch.long)], dim=1
                        )
                    full_attn_mask[:, cur_mask_len] = 1
                    cur_mask_len += 1
                    step_kwargs = {
                        "input_ids": lead_tokens,
                        "attention_mask": full_attn_mask[:, :cur_mask_len],
                        "past_key_values": past_kv,
                        "use_cache": True,
                    }
                    if self._supports_position_ids:
                        step_kwargs["position_ids"] = cur_pos

                bump_forward_generation()
                if sniper is not None and self.backbone is not None:
                    if not self._backbone_supports_pos:
                        step_kwargs.pop("position_ids", None)
                    bb_out = self.backbone(**step_kwargs)
                    last_h = bb_out.last_hidden_state if hasattr(bb_out, "last_hidden_state") else bb_out[0]
                    past_kv = getattr(bb_out, "past_key_values", past_kv)
                    del bb_out
                    toks, _, lps = sniper.certified_argmax(last_h[:, -1, :])
                else:
                    if self._supports_logits_to_keep:
                        step_kwargs["logits_to_keep"] = 1
                    out = self.model(**step_kwargs)
                    logits = out.logits[:, -1, :]  # [B, V]
                    past_kv = getattr(out, "past_key_values", past_kv)
                    del out
                    toks, lps = sample_batch_tokens(
                        logits=logits,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        repetition_penalty=repetition_penalty,
                        history_seqs=history_seqs,
                        rng=rng,
                    )

                if use_static_active and static_kv is not None:
                    static_kv.advance(active_before)
                    cur_pos = cur_pos + torch.tensor(active_before, device=self.device, dtype=torch.long).unsqueeze(1)
                else:
                    cur_pos = cur_pos + 1
                lead_tokens = toks.unsqueeze(1)
                tok_list = toks.tolist()
                lp_list = lps.tolist()
                all_done = True
                for b in range(bsz):
                    if finished[b]:
                        continue
                    t_id = int(tok_list[b])
                    comp_tokens[b].append(t_id)
                    comp_logps[b].append(float(lp_list[b]))
                    history_seqs[b].append(t_id)
                    if t_id in stop_set or len(comp_tokens[b]) >= max_new_tokens:
                        finished[b] = True
                    else:
                        all_done = False
        finally:
            _active_static_kv_cache[0] = None
            for cfg_obj, prev_impl in saved_attn_impls:
                cfg_obj._attn_implementation = prev_impl
            if prev_use_cache is not None and self.config is not None:
                self.config.use_cache = prev_use_cache
            if was_training:
                self.model.train()

        return {"completion_ids": comp_tokens, "logprobs": comp_logps}

    def _attn_impl_configs(self) -> list[Any]:
        seen: set[int] = set()
        out: list[Any] = []
        for cfg_obj in (self.config, text_config(self.config) if self.config is not None else None):
            if cfg_obj is not None and hasattr(cfg_obj, "_attn_implementation") and id(cfg_obj) not in seen:
                seen.add(id(cfg_obj))
                out.append(cfg_obj)
        return out

    def _can_use_static_flash_kv(self) -> bool:
        if self.config is None or not self._supports_position_ids:
            return False
        if not self._attn_impl_configs():
            return False
        if (
            has_sliding_window_layers(self.config)
            or uses_gpt_oss_sinks(self.config)
            or has_attention_logit_softcap(self.config)
        ):
            return False
        tcfg = text_config(self.config)
        if any(getattr(tcfg, attr, None) for attr in ("mamba_n_heads", "ssm_state_size", "linear_num_key_heads")):
            return False
        layer_types = getattr(tcfg, "layer_types", None)
        if layer_types is not None and any(lt != "full_attention" for lt in layer_types):
            return False
        head_dim = int(
            getattr(tcfg, "head_dim", 0)
            or (getattr(tcfg, "hidden_size", 0) // max(int(getattr(tcfg, "num_attention_heads", 1) or 1), 1))
        )
        return 16 <= head_dim <= FLASH_MAX_HEAD_DIM

    def _get_head_sniper(self) -> HeadSniper | None:
        if self.backbone is None or self.lm_head is None:
            return None
        if hasattr(self.lm_head, "lora_A") or hasattr(self.lm_head, "base_layer"):
            return None
        weight = getattr(self.lm_head, "weight", None)
        if weight is None or hasattr(weight, "to_local"):
            return None
        if self._head_sniper is None:
            bias = getattr(self.lm_head, "bias", None)
            self._head_sniper = HeadSniper(
                weight,
                bias,
                hidden_scale=self._head_transform.hidden_scale,
                kept_vocab=self._head_transform.vocab_size,
            )
        return self._head_sniper


# --- internal ---


def supports_forward_kwarg(fn: Any, name: str) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False
    if name in sig.parameters:
        return True
    return any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())


def resolve_pad_token_id(pad_token_id: int | None, config: Any) -> int:
    if pad_token_id is not None:
        return int(pad_token_id)
    for attr in ("pad_token_id", "eos_token_id"):
        val = getattr(config, attr, None)
        if isinstance(val, int):
            return val
        if isinstance(val, (list, tuple)) and val:
            return int(val[0])
    return 0


def resolve_stop_ids(eos_token_ids: int | list[int] | set[int] | None, config: Any) -> set[int]:
    stop: set[int] = set()
    for raw in (eos_token_ids, getattr(config, "eos_token_id", None)):
        if isinstance(raw, int):
            stop.add(raw)
        elif isinstance(raw, (list, tuple, set)):
            stop.update(int(x) for x in raw)
    return stop


def sample_batch_tokens(
    *,
    logits: torch.Tensor,  # [B, V]
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    repetition_penalty: float,
    history_seqs: list[list[int]],
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample ``[B]`` tokens and return exact temperature-scaled policy log-probs ``[B]``."""
    bsz = logits.shape[0]
    logits_f = logits.float()  # [B, V]
    eff_temp = max(float(temperature), 1e-6)
    policy_logp = F.log_softmax(logits_f / eff_temp, dim=-1)  # [B, V] exact trainer logp

    if temperature <= 0.0:
        toks = logits_f.argmax(dim=-1)  # [B]
        lps = policy_logp.gather(1, toks.unsqueeze(1)).squeeze(1)
        return toks, lps

    sample_logits = logits_f.clone()
    if repetition_penalty != 1.0:
        for b in range(bsz):
            if not history_seqs[b]:
                continue
            seen = torch.tensor(list(set(history_seqs[b])), device=logits.device, dtype=torch.long)
            scores = sample_logits[b, seen]
            sample_logits[b, seen] = torch.where(scores < 0, scores * repetition_penalty, scores / repetition_penalty)

    sample_logits = sample_logits / eff_temp

    if top_k > 0 and top_k < sample_logits.shape[-1]:
        kth = torch.topk(sample_logits, k=top_k, dim=-1).values[:, -1:]
        sample_logits = sample_logits.masked_fill(sample_logits < kth, float("-inf"))

    if min_p > 0.0:
        probs_tmp = F.softmax(sample_logits, dim=-1)
        max_p = probs_tmp.max(dim=-1, keepdim=True).values
        sample_logits = sample_logits.masked_fill(probs_tmp < (min_p * max_p), float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(sample_logits, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > top_p
        remove[:, 1:] = remove[:, :-1].clone()
        remove[:, 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        sample_logits = torch.full_like(sample_logits, float("-inf"))
        sample_logits.scatter_(1, sorted_idx, sorted_logits)

    probs = F.softmax(sample_logits, dim=-1)  # [B, V]
    toks = torch.multinomial(probs, num_samples=1, generator=rng).squeeze(1)  # [B]
    lps = policy_logp.gather(1, toks.unsqueeze(1)).squeeze(1)  # [B] exact policy logp
    return toks, lps
