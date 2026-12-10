"""Model-agnostic live-weight ``torch.inference_mode()`` rollout generator and adaptive co-inference load balancer
across vLLM and trainer GPUs (or standalone ``use_vllm=false``) for Full-FT and PEFT/LoRA.
Builds on MIT-licensed ``keell0renz/ov-grpo`` (https://github.com/keell0renz/ov-grpo)."""

from __future__ import annotations

import inspect
import logging
import os
import threading
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers.cache_utils import Cache, CacheLayerMixin, DynamicCache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.env import env_int, muse_spec_lookup_enabled, spec_lookup_max_k
from halo.kernels.fused.prompt_lookup import prompt_lookup_draft_batch
from halo.models.introspection.unwrapping import base_transformers_model

logger = logging.getLogger(__name__)

_STATIC_FLASH_ATTN_NAME = "halo_static_flash_kv"
_static_flash_tls = threading.local()


def _resolve_flash_attn_with_kvcache() -> Any:
    """Return pre-installed ``flash_attn.flash_attn_with_kvcache`` if available, else ``None``."""
    try:
        from flash_attn import flash_attn_with_kvcache  # noqa: PLC0415

        return flash_attn_with_kvcache
    except Exception:
        return None


def _static_flash_kv_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Attention interface delegating prefill to the model's native backend and decode/verify to ``flash_attn_with_kvcache``."""
    state = getattr(_static_flash_tls, "state", None)
    if state is None:
        fallback = ALL_ATTENTION_FUNCTIONS["sdpa"]
        return fallback(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs)
    cache: StaticFlashKVCache = state["cache"]
    if cache.phase != "decode":
        return state["orig_attn_fn"](
            module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kwargs
        )
    layer_idx = int(getattr(module, "layer_idx", 0))
    layer: _StaticFlashLayer = cache.layers[layer_idx]
    scale = (query.shape[-1] ** -0.5) if scaling is None else float(scaling)
    out = state["flash_kv_fn"](
        query.transpose(1, 2).contiguous(),
        layer.k_cache,
        layer.v_cache,
        k=key.transpose(1, 2).contiguous(),
        v=value.transpose(1, 2).contiguous(),
        cache_seqlens=cache.cache_seqlens,
        softmax_scale=scale,
        causal=True,
    )
    return out, None


class _StaticFlashLayer(CacheLayerMixin):
    """Single full-attention layer backing :class:`StaticFlashKVCache` with preallocated ``[B, S_max, H_kv, D]`` KV."""

    is_sliding = False

    def __init__(self, owner: StaticFlashKVCache) -> None:
        super().__init__()
        self._owner = owner
        self.k_cache: torch.Tensor | None = None
        self.v_cache: torch.Tensor | None = None
        self.is_initialized = False

    def lazy_initialization(self, key_states: torch.Tensor) -> None:
        bsz, n_kv_heads, _, head_dim = key_states.shape
        shape = (bsz, self._owner.max_cache_len, n_kv_heads, head_dim)
        self.k_cache = torch.zeros(shape, device=key_states.device, dtype=key_states.dtype)
        self.v_cache = torch.zeros(shape, device=key_states.device, dtype=key_states.dtype)
        self.keys = self.k_cache
        self.values = self.v_cache
        self.is_initialized = True

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        *args: Any,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del args, kwargs
        if self._owner.phase == "prefill":
            if not self.is_initialized:
                self.lazy_initialization(key_states)
            assert self.k_cache is not None and self.v_cache is not None
            max_p = key_states.shape[2]
            for b, p_len in enumerate(self._owner.prompt_lens):
                if p_len > 0:
                    start = max_p - p_len
                    self.k_cache[b, :p_len].copy_(key_states[b, :, start:max_p, :].transpose(0, 1))
                    self.v_cache[b, :p_len].copy_(value_states[b, :, start:max_p, :].transpose(0, 1))
        return key_states, value_states

    def get_mask_sizes(self, cache_position: torch.Tensor) -> tuple[int, int]:
        query_length = (
            int(cache_position.shape[0]) if isinstance(cache_position, torch.Tensor) else int(cache_position)
        )
        if self._owner.phase == "prefill":
            return query_length, 0
        return self._owner.max_seqlen + query_length, 0

    def get_seq_length(self) -> int:
        return 0 if self._owner.phase == "prefill" else self._owner.max_seqlen

    def get_max_length(self) -> int | None:
        return self._owner.max_cache_len


class StaticFlashKVCache(Cache):
    """Preallocated static KV cache for ``flash_attn_with_kvcache`` with O(1) integer rollback on speculative rejects."""

    def __init__(
        self,
        *,
        num_layers: int,
        max_cache_len: int,
        prompt_lens: list[int],
        device: torch.device,
    ) -> None:
        self.phase: str = "prefill"
        self.prompt_lens: list[int] = list(prompt_lens)
        self.max_cache_len: int = int(max_cache_len)
        self._seqlens_cpu: list[int] = list(prompt_lens)
        self.max_seqlen: int = max(self._seqlens_cpu, default=0)
        self.cache_seqlens: torch.Tensor = torch.tensor(self._seqlens_cpu, device=device, dtype=torch.int32)
        super().__init__(layers=[_StaticFlashLayer(self) for _ in range(num_layers)])

    def all_layers_initialized(self) -> bool:
        return bool(self.layers) and all(layer.is_initialized for layer in self.layers)

    def advance(self, delta_per_row: list[int]) -> None:
        """Advance per-row ``cache_seqlens`` in O(1); rejected speculative slots are overwritten next step."""
        for b, d in enumerate(delta_per_row):
            if d > 0:
                self._seqlens_cpu[b] += int(d)
        self.max_seqlen = max(self._seqlens_cpu, default=0)
        self.cache_seqlens.copy_(torch.tensor(self._seqlens_cpu, device=self.cache_seqlens.device, dtype=torch.int32))


def can_use_static_flash_kv(
    base_model: nn.Module,
    config: Any,
    device: torch.device,
    flash_kv_fn: Any,
    *,
    allow_non_cuda: bool = False,
) -> bool:
    """Whether ``base_model`` qualifies for static preallocated ``flash_attn_with_kvcache`` full-attention decode."""
    if flash_kv_fn is None or config is None:
        return False
    if device.type != "cuda" and not allow_non_cuda:
        return False
    num_layers = getattr(config, "num_hidden_layers", None)
    if not isinstance(num_layers, int) or num_layers <= 0:
        return False
    layer_types = getattr(config, "layer_types", None)
    if layer_types is not None and any(lt != "full_attention" for lt in layer_types):
        return False
    sliding_window = getattr(config, "sliding_window", None)
    if sliding_window is not None and getattr(config, "use_sliding_window", True):
        return False
    if getattr(config, "attn_logit_softcapping", None) is not None:
        return False
    if getattr(config, "kv_lora_rank", None) is not None:
        return False
    if any(hasattr(m, "sinks") for m in base_model.modules()):
        return False
    orig_impl = getattr(config, "_attn_implementation", None)
    return isinstance(orig_impl, str) and orig_impl in ALL_ATTENTION_FUNCTIONS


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


class AdaptiveDraftController:
    """Adaptive prompt-lookup draft length controller: escalates ``4 -> 8 -> 16`` on full-match steps and applies a
    4-step cooldown (``cur_k = 0``) after 2 consecutive zero-draft-accept steps."""

    def __init__(self, max_k: int) -> None:
        self.max_k = max(0, int(max_k))
        self.base_k = min(4, self.max_k)
        self.cur_k = self.base_k
        self.zero_accept_streak = 0
        self.cooldown_steps = 0

    def next_k(self, max_rem: int) -> int:
        """Return the draft length to attempt on the upcoming step (``0`` during cooldown or near completion)."""
        if self.max_k <= 0 or max_rem <= 1:
            return 0
        if self.cooldown_steps > 0:
            self.cooldown_steps -= 1
            if self.cooldown_steps == 0:
                self.cur_k = self.base_k
                self.zero_accept_streak = 0
            return 0
        return min(self.cur_k, max_rem - 1)

    def observe(self, k_len: int, max_draft_acc: int) -> None:
        """Update ``cur_k`` and cooldown state from the batch's maximum accepted draft count."""
        if self.max_k <= 0 or k_len <= 0:
            return
        if max_draft_acc <= 0:
            self.zero_accept_streak += 1
            if self.zero_accept_streak >= 2:
                self.cooldown_steps = 4
                self.cur_k = 0
                self.zero_accept_streak = 0
            else:
                self.cur_k = max(self.base_k, self.cur_k // 2)
        else:
            self.zero_accept_streak = 0
            if max_draft_acc >= k_len and k_len == self.cur_k and self.cur_k < self.max_k:
                self.cur_k = min(self.max_k, self.cur_k * 2)
            elif max_draft_acc < (self.cur_k // 2) and self.cur_k > self.base_k:
                self.cur_k = max(self.base_k, self.cur_k // 2)


class UniversalInEngineGenerator:
    """Live-weight ``torch.inference_mode()`` batched generator with per-row left-compacted speculative lookup."""

    def __init__(
        self,
        model: nn.Module,
        *,
        pad_token_id: int | None = None,
        num_draft_tokens: int | None = None,
        flash_kv_fn: Any = None,
    ) -> None:
        self.model = model
        self.base_model = base_transformers_model(model)
        self.config = getattr(self.base_model, "config", getattr(model, "config", None))
        self.device = next(model.parameters()).device
        self._pad_token_id = resolve_pad_token_id(pad_token_id, self.config)
        self._max_draft_tokens = spec_lookup_max_k() if num_draft_tokens is None else max(0, int(num_draft_tokens))
        self._supports_logits_to_keep = supports_forward_kwarg(self.base_model.forward, "logits_to_keep")
        self._supports_position_ids = supports_forward_kwarg(self.base_model.forward, "position_ids")
        self._custom_flash_kv_fn = flash_kv_fn
        self._flash_kv_fn = flash_kv_fn if flash_kv_fn is not None else _resolve_flash_attn_with_kvcache()
        self._last_spec_stats: dict[str, int] = {
            "verify_calls": 0,
            "draft_accepted": 0,
            "tokens_emitted": 0,
            "used_static_flash_kv": 0,
        }

    @property
    def last_spec_stats(self) -> dict[str, int]:
        return dict(self._last_spec_stats)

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
        use_spec_lookup: bool | None = None,
    ) -> dict[str, Any]:
        """Generate ``len(prompt_ids_list)`` completions with exact policy log-probabilities."""
        bsz = len(prompt_ids_list)
        if bsz == 0 or max_new_tokens <= 0:
            return {"completion_ids": [[] for _ in range(bsz)], "logprobs": [[] for _ in range(bsz)]}

        stop_set = resolve_stop_ids(eos_token_ids, self.config)
        gen_seed = (int.from_bytes(os.urandom(8), "little") & 0x7FFFFFFF) if seed is None else int(seed)
        rng = torch.Generator(device=self.device).manual_seed(gen_seed)

        spec_on = (
            muse_spec_lookup_enabled() if use_spec_lookup is None else bool(use_spec_lookup)
        ) and self._max_draft_tokens > 0

        prompt_lens = [len(p) for p in prompt_ids_list]
        max_p = max(prompt_lens)
        max_hist = max_p + max_new_tokens + self._max_draft_tokens + 4
        input_ids = torch.full((bsz, max_p), self._pad_token_id, device=self.device, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_p), device=self.device, dtype=torch.long)
        history_buf = torch.zeros((bsz, max_hist), device=self.device, dtype=torch.long)
        seq_lens = torch.zeros((bsz,), device=self.device, dtype=torch.long)
        seq_lens_cpu: list[int] = [0] * bsz
        max_mask = max_p + 2 * max_new_tokens + self._max_draft_tokens + 16
        full_attn_mask = torch.ones((bsz, max_mask), device=self.device, dtype=torch.long)
        full_attn_mask[:, :max_p] = 0
        valid_lens: list[int] = list(prompt_lens)
        cur_mask_len = max_p

        for b, p_ids in enumerate(prompt_ids_list):
            p_len = len(p_ids)
            if p_len > 0:
                p_t = torch.tensor(p_ids, device=self.device, dtype=torch.long)
                input_ids[b, max_p - p_len :] = p_t
                attn_mask[b, max_p - p_len :] = 1
                full_attn_mask[b, max_p - p_len : max_p] = 1
                history_buf[b, :p_len] = p_t
                seq_lens[b] = p_len
                seq_lens_cpu[b] = p_len

        comp_tokens: list[list[int]] = [[] for _ in range(bsz)]
        comp_logps: list[list[float]] = [[] for _ in range(bsz)]
        history_seqs: list[list[int]] = [list(p) for p in prompt_ids_list]
        finished = [False] * bsz
        spec_verify_calls = 0
        spec_draft_accepted = 0
        tokens_emitted = 0
        draft_ctrl = AdaptiveDraftController(self._max_draft_tokens)

        was_training = self.model.training
        prev_use_cache = getattr(self.config, "use_cache", None)
        orig_attn_impl: str | None = None
        use_static_kv = False
        static_kv: StaticFlashKVCache | None = None
        self.model.eval()
        if self.config is not None and hasattr(self.config, "use_cache"):
            self.config.use_cache = True

        try:
            prefill_kwargs: dict[str, Any] = {
                "input_ids": input_ids,
                "attention_mask": attn_mask,
                "use_cache": True,
            }
            if self._supports_position_ids:
                pos_ids = attn_mask.cumsum(dim=-1) - 1
                pos_ids.masked_fill_(attn_mask == 0, 0)
                prefill_kwargs["position_ids"] = pos_ids
            if self._supports_logits_to_keep:
                prefill_kwargs["logits_to_keep"] = 1

            if can_use_static_flash_kv(
                self.base_model,
                self.config,
                self.device,
                self._flash_kv_fn,
                allow_non_cuda=self._custom_flash_kv_fn is not None,
            ):
                orig_attn_impl = self.config._attn_implementation
                if _STATIC_FLASH_ATTN_NAME not in ALL_ATTENTION_FUNCTIONS:
                    ALL_ATTENTION_FUNCTIONS.register(_STATIC_FLASH_ATTN_NAME, _static_flash_kv_attention_forward)
                static_kv = StaticFlashKVCache(
                    num_layers=int(self.config.num_hidden_layers),
                    max_cache_len=max_hist + 4,
                    prompt_lens=prompt_lens,
                    device=self.device,
                )
                # Keep config._attn_implementation at orig_attn_impl during prefill so create_causal_mask builds
                # the native mask for left-padded prompts; swap to _STATIC_FLASH_ATTN_NAME right after prefill.
                prefill_kwargs["past_key_values"] = static_kv

            bump_forward_generation()
            out = self.model(**prefill_kwargs)
            logits = out.logits[:, -1, :]  # [B, V]
            past_kv = getattr(out, "past_key_values", getattr(out, "cache", None))
            del out

            if static_kv is not None and past_kv is static_kv and static_kv.all_layers_initialized():
                static_kv.phase = "decode"
                _static_flash_tls.state = {
                    "cache": static_kv,
                    "flash_kv_fn": self._flash_kv_fn,
                    "orig_attn_fn": ALL_ATTENTION_FUNCTIONS[orig_attn_impl],
                }
                self.config._attn_implementation = _STATIC_FLASH_ATTN_NAME
                use_static_kv = True
            else:
                static_kv = None
                orig_attn_impl = None

            can_compact = spec_on and (use_static_kv or is_compactable_dynamic_cache(past_kv))
            if can_compact and not use_static_kv:
                enable_cache_past_recording(past_kv)
                past_kv.crop(0)

            cur_pos = attn_mask.sum(dim=-1, keepdim=True)  # [B, 1]
            cur_tok, cur_lp = sample_batch_tokens(
                logits=logits,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                history_seqs=history_seqs,
                rng=rng,
            )
            all_done, step_emitted = commit_single_step_tokens(
                cur_tok,
                cur_lp,
                comp_tokens,
                comp_logps,
                history_seqs,
                history_buf,
                seq_lens,
                seq_lens_cpu,
                finished,
                stop_set,
                max_new_tokens,
            )
            tokens_emitted += step_emitted

            while not all_done:
                max_rem = max((max_new_tokens - len(comp_tokens[b]) for b in range(bsz) if not finished[b]), default=0)
                if max_rem <= 0:
                    break
                k_try = draft_ctrl.next_k(max_rem) if can_compact else 0
                draft_toks: torch.Tensor | None = None
                fired_cpu: list[bool] = [False] * bsz
                if k_try > 0:
                    cand_draft, fired = prompt_lookup_draft_batch(history_buf, seq_lens, num_draft=k_try)
                    active_mask = torch.tensor([not f for f in finished], device=self.device, dtype=torch.bool)
                    active_fired = fired & active_mask
                    if bool(active_fired.any().item()):
                        fired_cpu = active_fired.tolist()
                        draft_toks = cand_draft.clone()
                        if not bool(active_fired.all().item()):
                            draft_toks[~active_fired] = self._pad_token_id

                if draft_toks is not None:
                    k_len = int(draft_toks.shape[1])
                    q_len = 1 + k_len
                    verify_ids = torch.cat([cur_tok.unsqueeze(1), draft_toks], dim=1)
                    verify_kwargs: dict[str, Any] = {
                        "input_ids": verify_ids,
                        "past_key_values": past_kv,
                        "use_cache": True,
                    }
                    if not use_static_kv:
                        if cur_mask_len + q_len > full_attn_mask.shape[1]:
                            extra = max(q_len + 64, full_attn_mask.shape[1])
                            full_attn_mask = torch.cat(
                                [full_attn_mask, torch.ones((bsz, extra), device=self.device, dtype=torch.long)], dim=1
                            )
                        full_attn_mask[:, cur_mask_len : cur_mask_len + q_len] = 1
                        verify_kwargs["attention_mask"] = full_attn_mask[:, : cur_mask_len + q_len]
                    if self._supports_position_ids:
                        offsets = torch.arange(q_len, device=self.device, dtype=torch.long).unsqueeze(0)
                        verify_kwargs["position_ids"] = cur_pos + offsets
                    if self._supports_logits_to_keep:
                        verify_kwargs["logits_to_keep"] = q_len

                    bump_forward_generation()
                    out = self.model(**verify_kwargs)
                    v_logits = out.logits[:, -q_len:, :]  # [B, 1 + k_len, V]
                    past_kv = getattr(out, "past_key_values", getattr(out, "cache", past_kv))
                    del out
                    spec_verify_calls += 1

                    res = verify_speculative_batch(
                        v_logits=v_logits,
                        draft_toks=draft_toks,
                        fired_cpu=fired_cpu,
                        finished=finished,
                        comp_tokens=comp_tokens,
                        comp_logps=comp_logps,
                        history_seqs=history_seqs,
                        history_buf=history_buf,
                        seq_lens=seq_lens,
                        seq_lens_cpu=seq_lens_cpu,
                        stop_set=stop_set,
                        max_new_tokens=max_new_tokens,
                        pad_token_id=self._pad_token_id,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        repetition_penalty=repetition_penalty,
                        rng=rng,
                    )
                    spec_draft_accepted += sum(res["draft_acc"])
                    tokens_emitted += res["emitted_total"]
                    draft_ctrl.observe(k_len, max(res["draft_acc"], default=0))

                    if use_static_kv and static_kv is not None:
                        kept = res["kept_kv"]
                        static_kv.advance(kept)
                        valid_lens = [v + k for v, k in zip(valid_lens, kept, strict=True)]
                    else:
                        valid_lens, cur_mask_len = compact_dynamic_cache_per_row(
                            past_kv,
                            prev_valid=valid_lens,
                            kept_kv=res["kept_kv"],
                            q_len=q_len,
                            old_cache_len=cur_mask_len,
                            full_attn_mask=full_attn_mask,
                        )
                    cur_pos = torch.tensor(valid_lens, device=self.device, dtype=torch.long).unsqueeze(1)
                    cur_tok = torch.tensor(res["next_tok"], device=self.device, dtype=torch.long)
                    all_done = all(finished)
                else:
                    next_ids = cur_tok.unsqueeze(1)  # [B, 1]
                    step_kwargs: dict[str, Any] = {
                        "input_ids": next_ids,
                        "past_key_values": past_kv,
                        "use_cache": True,
                    }
                    if not use_static_kv:
                        if cur_mask_len + 1 > full_attn_mask.shape[1]:
                            extra = max(64, full_attn_mask.shape[1])
                            full_attn_mask = torch.cat(
                                [full_attn_mask, torch.ones((bsz, extra), device=self.device, dtype=torch.long)], dim=1
                            )
                        full_attn_mask[:, cur_mask_len] = 1
                        cur_mask_len += 1
                        step_kwargs["attention_mask"] = full_attn_mask[:, :cur_mask_len]
                    if self._supports_position_ids:
                        step_kwargs["position_ids"] = cur_pos
                    if self._supports_logits_to_keep:
                        step_kwargs["logits_to_keep"] = 1

                    bump_forward_generation()
                    out = self.model(**step_kwargs)
                    logits = out.logits[:, -1, :]  # [B, V]
                    past_kv = getattr(out, "past_key_values", getattr(out, "cache", past_kv))
                    del out
                    if use_static_kv and static_kv is not None:
                        delta = [0 if f else 1 for f in finished]
                        static_kv.advance(delta)
                        valid_lens = [v + d for v, d in zip(valid_lens, delta, strict=True)]
                        cur_pos = torch.tensor(valid_lens, device=self.device, dtype=torch.long).unsqueeze(1)
                    else:
                        if can_compact:
                            past_kv.crop(0)
                        for b in range(bsz):
                            if not finished[b]:
                                valid_lens[b] += 1
                        cur_pos = cur_pos + 1

                    cur_tok, cur_lp = sample_batch_tokens(
                        logits=logits,
                        temperature=temperature,
                        top_p=top_p,
                        top_k=top_k,
                        min_p=min_p,
                        repetition_penalty=repetition_penalty,
                        history_seqs=history_seqs,
                        rng=rng,
                    )
                    all_done, step_emitted = commit_single_step_tokens(
                        cur_tok,
                        cur_lp,
                        comp_tokens,
                        comp_logps,
                        history_seqs,
                        history_buf,
                        seq_lens,
                        seq_lens_cpu,
                        finished,
                        stop_set,
                        max_new_tokens,
                    )
                    tokens_emitted += step_emitted
        finally:
            if orig_attn_impl is not None and self.config is not None:
                self.config._attn_implementation = orig_attn_impl
            _static_flash_tls.state = None
            if prev_use_cache is not None and self.config is not None:
                self.config.use_cache = prev_use_cache
            if was_training:
                self.model.train()

        self._last_spec_stats = {
            "verify_calls": spec_verify_calls,
            "draft_accepted": spec_draft_accepted,
            "tokens_emitted": tokens_emitted,
            "used_static_flash_kv": int(use_static_kv),
        }
        return {"completion_ids": comp_tokens, "logprobs": comp_logps}


# --- internal ---


def is_compactable_dynamic_cache(cache: Any) -> bool:
    """Whether ``cache`` is a ``DynamicCache`` whose layers expose ``keys``, ``values``, and ``crop``."""
    if not isinstance(cache, DynamicCache):
        return False
    layers = getattr(cache, "layers", None)
    if not layers:
        return False
    return all(hasattr(layer, "keys") and hasattr(layer, "values") and hasattr(layer, "crop") for layer in layers)


def enable_cache_past_recording(cache: Any) -> None:
    """Activate past-state recording on every sliding-window cache layer so speculative rollbacks stay lossless."""
    for layer in getattr(cache, "layers", ()):
        if hasattr(layer, "activate_past_recording"):
            layer.activate_past_recording()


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


def filtered_sampling_probs_1d(
    logits_f: torch.Tensor,  # [V] float32
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    repetition_penalty: float,
    history_seq: list[int],
) -> torch.Tensor:
    """Compute exact filtered sampling probabilities ``[V]`` matching :func:`sample_batch_tokens`."""
    eff_temp = max(float(temperature), 1e-6)
    sample_logits = logits_f.clone()
    if repetition_penalty != 1.0 and history_seq:
        seen = torch.tensor(list(set(history_seq)), device=logits_f.device, dtype=torch.long)
        scores = sample_logits[seen]
        sample_logits[seen] = torch.where(scores < 0, scores * repetition_penalty, scores / repetition_penalty)
    sample_logits = sample_logits / eff_temp

    if top_k > 0 and top_k < sample_logits.shape[-1]:
        kth = torch.topk(sample_logits, k=top_k, dim=-1).values[-1]
        sample_logits = sample_logits.masked_fill(sample_logits < kth, float("-inf"))

    if min_p > 0.0:
        probs_tmp = F.softmax(sample_logits, dim=-1)
        max_p = probs_tmp.max()
        sample_logits = sample_logits.masked_fill(probs_tmp < (min_p * max_p), float("-inf"))

    if 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(sample_logits, descending=True, dim=-1)
        sorted_probs = F.softmax(sorted_logits, dim=-1)
        cum_probs = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_probs > top_p
        remove[1:] = remove[:-1].clone()
        remove[0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        sample_logits = torch.full_like(sample_logits, float("-inf"))
        sample_logits.scatter_(0, sorted_idx, sorted_logits)

    return F.softmax(sample_logits, dim=-1)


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
    policy_logits = logits_f if temperature <= 0.0 else logits_f * (1.0 / max(float(temperature), 1e-6))
    policy_lse = torch.logsumexp(policy_logits, dim=-1, keepdim=True)

    if temperature <= 0.0:
        toks = logits_f.argmax(dim=-1)  # [B]
        lps = (policy_logits.gather(1, toks.unsqueeze(1)) - policy_lse).squeeze(1)
        return toks, lps

    eff_temp = max(float(temperature), 1e-6)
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
    lps = (policy_logits.gather(1, toks.unsqueeze(1)) - policy_lse).squeeze(1)
    return toks, lps


def commit_single_step_tokens(
    toks: torch.Tensor,
    lps: torch.Tensor,
    comp_tokens: list[list[int]],
    comp_logps: list[list[float]],
    history_seqs: list[list[int]],
    history_buf: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_cpu: list[int],
    finished: list[bool],
    stop_set: set[int],
    max_new_tokens: int,
) -> tuple[bool, int]:
    """Commit 1 token per active sequence; returns ``(all_done, emitted_count)``."""
    tok_list = toks.tolist()
    lp_list = lps.tolist()
    all_done = True
    emitted = 0
    write_rows: list[int] = []
    write_cols: list[int] = []
    max_cap = int(history_buf.shape[1])
    for b in range(len(finished)):
        if finished[b]:
            continue
        t_id = int(tok_list[b])
        comp_tokens[b].append(t_id)
        comp_logps[b].append(float(lp_list[b]))
        history_seqs[b].append(t_id)
        emitted += 1
        pos = seq_lens_cpu[b]
        if pos < max_cap:
            write_rows.append(b)
            write_cols.append(pos)
            seq_lens_cpu[b] = pos + 1
        if t_id in stop_set or len(comp_tokens[b]) >= max_new_tokens:
            finished[b] = True
        else:
            all_done = False
    if write_rows:
        r_idx = torch.tensor(write_rows, device=history_buf.device, dtype=torch.long)
        c_idx = torch.tensor(write_cols, device=history_buf.device, dtype=torch.long)
        history_buf[r_idx, c_idx] = toks[r_idx]
        seq_lens[r_idx] += 1
    return all_done, emitted


def verify_speculative_batch(
    *,
    v_logits: torch.Tensor,  # [B, 1 + k_len, V]
    draft_toks: torch.Tensor,  # [B, k_len]
    fired_cpu: list[bool],
    finished: list[bool],
    comp_tokens: list[list[int]],
    comp_logps: list[list[float]],
    history_seqs: list[list[int]],
    history_buf: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_cpu: list[int],
    stop_set: set[int],
    max_new_tokens: int,
    pad_token_id: int,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    repetition_penalty: float,
    rng: torch.Generator,
) -> dict[str, Any]:
    """Independent per-row lossless speculative verification (exact greedy at ``T=0`` and exact Leviathan et al.
    deterministic-draft rejection sampling at ``T>0`` with zero bias on target distribution and logprobs)."""
    bsz = v_logits.shape[0]
    k_len = int(draft_toks.shape[1])
    draft_cpu = draft_toks.tolist()
    device = v_logits.device
    inv_temp = 1.0 if temperature <= 0.0 else (1.0 / max(float(temperature), 1e-6))

    draft_acc: list[int] = [0] * bsz
    kept_kv: list[int] = [0] * bsz
    next_tok: list[int] = [pad_token_id] * bsz
    emitted_per_row: list[list[int]] = [[] for _ in range(bsz)]
    lps_per_row: list[list[float]] = [[] for _ in range(bsz)]
    emitted_total = 0

    for b in range(bsz):
        if finished[b]:
            continue
        row_fired = bool(fired_cpu[b])
        acc_b = 0
        last_tok = pad_token_id
        max_slots = (1 + k_len) if row_fired else 1
        for j in range(max_slots):
            logits_j = v_logits[b, j, :].float()
            policy_logits = logits_j if temperature <= 0.0 else (logits_j * inv_temp)
            policy_lse = torch.logsumexp(policy_logits, dim=-1)

            if temperature <= 0.0:
                target_tok = int(logits_j.argmax(dim=-1).item())
                target_lp = float((policy_logits[target_tok] - policy_lse).item())
                emitted_per_row[b].append(target_tok)
                lps_per_row[b].append(target_lp)
                comp_tokens[b].append(target_tok)
                comp_logps[b].append(target_lp)
                history_seqs[b].append(target_tok)
                last_tok = target_tok
                emitted_total += 1
                hit_stop = (target_tok in stop_set) or (len(comp_tokens[b]) >= max_new_tokens)
                if row_fired and j < k_len and target_tok == int(draft_cpu[b][j]):
                    acc_b += 1
                    if hit_stop:
                        finished[b] = True
                        break
                    continue
                if hit_stop:
                    finished[b] = True
                break

            probs_j = filtered_sampling_probs_1d(
                logits_j,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                min_p=min_p,
                repetition_penalty=repetition_penalty,
                history_seq=history_seqs[b],
            )
            if row_fired and j < k_len:
                d_j = int(draft_cpu[b][j])
                p_draft = float(probs_j[d_j].item())
                u = float(torch.rand((), device=device, generator=rng).item())
                if u < p_draft:
                    target_tok = d_j
                    target_lp = float((policy_logits[target_tok] - policy_lse).item())
                    emitted_per_row[b].append(target_tok)
                    lps_per_row[b].append(target_lp)
                    comp_tokens[b].append(target_tok)
                    comp_logps[b].append(target_lp)
                    history_seqs[b].append(target_tok)
                    last_tok = target_tok
                    emitted_total += 1
                    acc_b += 1
                    if (target_tok in stop_set) or (len(comp_tokens[b]) >= max_new_tokens):
                        finished[b] = True
                        break
                    continue
                # Exact Leviathan residual for deterministic q(d)=1: zero d_j and renormalize p_j over v != d_j.
                residual = probs_j.clone()
                residual[d_j] = 0.0
                res_sum = residual.sum()
                if float(res_sum.item()) > 0.0:
                    residual.div_(res_sum)
                    target_tok = int(torch.multinomial(residual, num_samples=1, generator=rng).item())
                else:
                    target_tok = d_j
                target_lp = float((policy_logits[target_tok] - policy_lse).item())
                emitted_per_row[b].append(target_tok)
                lps_per_row[b].append(target_lp)
                comp_tokens[b].append(target_tok)
                comp_logps[b].append(target_lp)
                history_seqs[b].append(target_tok)
                last_tok = target_tok
                emitted_total += 1
                if (target_tok in stop_set) or (len(comp_tokens[b]) >= max_new_tokens):
                    finished[b] = True
                break

            # Non-firing row (j == 0) or bonus slot (j == k_len after all k_len drafts accepted).
            target_tok = int(torch.multinomial(probs_j, num_samples=1, generator=rng).item())
            target_lp = float((policy_logits[target_tok] - policy_lse).item())
            emitted_per_row[b].append(target_tok)
            lps_per_row[b].append(target_lp)
            comp_tokens[b].append(target_tok)
            comp_logps[b].append(target_lp)
            history_seqs[b].append(target_tok)
            last_tok = target_tok
            emitted_total += 1
            if (target_tok in stop_set) or (len(comp_tokens[b]) >= max_new_tokens):
                finished[b] = True
            break

        draft_acc[b] = acc_b
        kept_kv[b] = min(1 + acc_b, 1 + k_len)
        next_tok[b] = last_tok

    append_emitted_to_history(history_buf, seq_lens, seq_lens_cpu, emitted_per_row)
    return {
        "emitted_per_row": emitted_per_row,
        "lps_per_row": lps_per_row,
        "draft_acc": draft_acc,
        "kept_kv": kept_kv,
        "next_tok": next_tok,
        "emitted_total": emitted_total,
    }


def append_emitted_to_history(
    history_buf: torch.Tensor,
    seq_lens: torch.Tensor,
    seq_lens_cpu: list[int],
    emitted_per_row: list[list[int]],
) -> None:
    """Write newly emitted tokens per row into ``history_buf`` and advance ``seq_lens``."""
    max_cap = int(history_buf.shape[1])
    write_rows: list[int] = []
    write_cols: list[int] = []
    write_vals: list[int] = []
    inc_rows: list[int] = []
    inc_vals: list[int] = []
    for b, toks_b in enumerate(emitted_per_row):
        if not toks_b:
            continue
        pos = seq_lens_cpu[b]
        added = 0
        for tok in toks_b:
            if pos < max_cap:
                write_rows.append(b)
                write_cols.append(pos)
                write_vals.append(int(tok))
                pos += 1
                added += 1
        if added > 0:
            seq_lens_cpu[b] = pos
            inc_rows.append(b)
            inc_vals.append(added)
    if write_rows:
        dev = history_buf.device
        r_t = torch.tensor(write_rows, device=dev, dtype=torch.long)
        c_t = torch.tensor(write_cols, device=dev, dtype=torch.long)
        v_t = torch.tensor(write_vals, device=dev, dtype=history_buf.dtype)
        history_buf[r_t, c_t] = v_t
        ir_t = torch.tensor(inc_rows, device=dev, dtype=torch.long)
        iv_t = torch.tensor(inc_vals, device=dev, dtype=seq_lens.dtype)
        seq_lens[ir_t] += iv_t


def compact_dynamic_cache_per_row(
    cache: Any,
    *,
    prev_valid: list[int],
    kept_kv: list[int],
    q_len: int,
    old_cache_len: int,
    full_attn_mask: torch.Tensor,
) -> tuple[list[int], int]:
    """Right-align (left-pad) every row's ``new_valid[b] = prev_valid[b] + kept_kv[b]`` KV entries inside
    ``[0 : new_max_valid]`` across both full-attention and sliding-window ``DynamicCache`` layers."""
    bsz = len(prev_valid)
    new_valid = [prev_valid[b] + kept_kv[b] for b in range(bsz)]
    new_max_valid = max(max(new_valid), old_cache_len)
    delta_max = new_max_valid - old_cache_len

    # Fast path: every row accepted the exact same number of tokens (zero KV copy).
    if all(kept_kv[b] == delta_max for b in range(bsz)):
        cache.crop(-(q_len - delta_max))
        full_attn_mask[:, old_cache_len:new_max_valid] = 1
        return new_valid, new_max_valid

    dev = full_attn_mask.device
    kept_t = torch.tensor(kept_kv, device=dev, dtype=torch.long).unsqueeze(1)  # [B, 1]
    gather_cache: dict[tuple[int, int, torch.device], torch.Tensor] = {}

    for layer in getattr(cache, "layers", ()):
        if not getattr(layer, "is_initialized", False):
            continue
        keys = getattr(layer, "keys", None)
        values = getattr(layer, "values", None)
        if keys is None or values is None or keys.numel() == 0:
            continue
        t_stored = int(keys.shape[-2])
        t_old = t_stored - q_len
        if getattr(layer, "is_sliding", False):
            sw = int(layer.sliding_window)
            new_keep = (sw - 1) if new_max_valid >= sw else new_max_valid
        else:
            new_keep = new_max_valid

        g_key = (t_old, new_keep, keys.device)
        idx = gather_cache.get(g_key)
        if idx is None:
            pos = torch.arange(new_keep, device=keys.device, dtype=torch.long).unsqueeze(0)  # [1, new_keep]
            src = (pos - new_keep + t_old + kept_t.to(keys.device)).clamp(0, t_stored - 1)
            idx = src[:, None, :, None]
            gather_cache[g_key] = idx
        idx_exp = idx.expand(bsz, keys.shape[1], new_keep, keys.shape[3])
        layer.keys = keys.gather(2, idx_exp)
        layer.values = values.gather(2, idx_exp)
        if hasattr(layer, "cumulative_length"):
            layer.cumulative_length = new_max_valid

    col_range = torch.arange(new_max_valid, device=dev, dtype=torch.long).unsqueeze(0)
    # Keep at least 1 unmasked key on finished rows so softmax attention never sees an all-zero mask row.
    pad_lens = torch.tensor(
        [max(0, new_max_valid - max(nv, 1)) for nv in new_valid], device=dev, dtype=torch.long
    ).unsqueeze(1)
    full_attn_mask[:, :new_max_valid] = (col_range >= pad_lens).to(full_attn_mask.dtype)
    full_attn_mask[:, new_max_valid:] = 1
    return new_valid, new_max_valid
