"""Single-copy zero-state in-engine GRPO and Floodgates speculative rollout engine for Inkling 2."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function
from transformers import AutoConfig, AutoTokenizer
from transformers.models.inkling2.modeling_inkling2 import Inkling2ForConditionalGeneration
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

import halo.model_loading.parallel.ep as ep_lazy_loader
from halo.distributed.expert_parallel.config import EPConfig
from halo.env import fused_lowp_grouped_mm, fused_lowp_max_routed_tokens, sm120_triton_grouped_mm
from halo.kernels.grouped_mm import fast_grouped_mm, warm_grouped_mm_kernels
from halo.kernels.inkling2_flash_attention import (
    compute_compact_rel_logits,
    inkling2_flash_attn,
    inkling2_kv_decode_attn,
    warm_inkling2_flash_attn_kernels,
)
from halo.kernels.inkling2_glu import warm_inkling2_glu_kernels
from halo.kernels.inkling2_ops import warm_inkling2_ops_kernels
from halo.kernels.lowp.dequant_triton import (
    fused_lowp_grouped_mm_bwd_dx,
    fused_lowp_grouped_mm_fwd,
    supports_fused_lowp_grouped_mm,
)
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, build_frozen_banks, warm_fused_dequant_kernels
from halo.kernels.lowp.stochastic_rounding import (
    batched_sr_mxfp8_rms_step_,
    batched_sr_nvfp4_rms_step_,
    stochastic_rms_step_bf16_,
    tiled_lm_head_global_rms_step_bf16_,
    warm_stochastic_rounding_kernels,
)
from halo.model_loading.parallel.ep import load_ep_model_lazy
from halo.model_loading.parallel.model_source import resolve_model_source
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.moe.family_specs import INKLING2

logger = logging.getLogger(__name__)


@dataclass
class Inkling2InEngineConfig:
    """Runtime and algorithmic settings for ``Inkling2InEngineTrainer``."""

    learning_rate: float = 1.5e-5
    step_scale: float = 0.12
    expert_lr_mult: float = 0.25
    mxfp8_lr_mult: float = 0.25
    nvfp4_lr_mult: float = 0.05
    lm_head_lr_mult: float = 0.25
    top_k_qk: int = -1  # -1 = all-visit exact QKVO, 0 = OV-only, >0 = last K visits QK
    update_quantized_experts: bool = True
    update_router: bool = True
    accumulate_loop_expert_grads: bool = True
    spec_method: str = "floodgates"  # "floodgates" | "none"
    spec_k: int = 6
    floodgates_lora_rank: int = 0
    kv_cache_dtype: str = "bfloat16"  # "bfloat16" (0.0 ULP SWA ring) | "fp8_e4m3" (7.4x total KV compression)
    clip_eps: float = 0.2
    vocab_tile: int = 16384
    seed: int = 42


class TrainableQuantizedExperts(nn.Module):
    """Grouped-GEMM softcapped-SwiGLU MoE experts over packed ``NVFP4``/``MXFP8`` banks or dense parameters."""

    def __init__(
        self,
        act_fn: nn.Module,
        num_experts: int,
        hidden_dim: int,
        intermediate_dim: int,
        gate_up_bank: FrozenExpertBank | None = None,
        down_bank: FrozenExpertBank | None = None,
        dense_gate_up: nn.Parameter | None = None,
        dense_down: nn.Parameter | None = None,
    ) -> None:
        super().__init__()
        self.act_fn = act_fn
        self.num_experts = num_experts
        self.hidden_dim = hidden_dim
        self.intermediate_dim = intermediate_dim
        self.quant_format: str = gate_up_bank.quant_format if gate_up_bank is not None else "dense"

        if gate_up_bank is not None and down_bank is not None:
            self.register_buffer("gu_data", gate_up_bank.data.contiguous(), persistent=False)
            self.register_buffer("gu_scales", gate_up_bank.scales.contiguous(), persistent=False)
            if gate_up_bank.global_scale is not None:
                self.register_buffer("gu_global", gate_up_bank.global_scale.contiguous(), persistent=False)
            else:
                self.gu_global = None

            self.register_buffer("dn_data", down_bank.data.contiguous(), persistent=False)
            self.register_buffer("dn_scales", down_bank.scales.contiguous(), persistent=False)
            if down_bank.global_scale is not None:
                self.register_buffer("dn_global", down_bank.global_scale.contiguous(), persistent=False)
            else:
                self.dn_global = None
            self.gate_up_proj = None
            self.down_proj = None
        else:
            assert dense_gate_up is not None and dense_down is not None
            self.gate_up_proj = dense_gate_up
            self.down_proj = dense_down

        self.capture_expert_grads: bool = False
        self.captured_grads: dict[str, torch.Tensor] = {}

    def get_banks(self) -> tuple[FrozenExpertBank, FrozenExpertBank]:
        assert self.quant_format != "dense"
        gu_bank = FrozenExpertBank(self.quant_format, self.gu_data, self.gu_scales, self.gu_global)
        dn_bank = FrozenExpertBank(self.quant_format, self.dn_data, self.dn_scales, self.dn_global)
        return gu_bank, dn_bank

    def clear_captured_grads(self) -> None:
        self.captured_grads.clear()

    def forward(
        self,
        hidden_states: torch.Tensor,  # [N, D]
        top_k_index: torch.Tensor,  # [N, K_top]
        top_k_weights: torch.Tensor,  # [N, K_top] fp32
    ) -> torch.Tensor:
        num_tokens, k_top = top_k_index.shape
        if num_tokens == 0:
            return torch.zeros_like(hidden_states)

        flat_e = top_k_index.reshape(-1)
        order = torch.argsort(flat_e, stable=True)
        tok_idx = order // k_top
        slot_idx = order % k_top
        counts = torch.bincount(flat_e, minlength=self.num_experts)
        offs = counts.cumsum(dim=0).to(torch.int32)

        x_perm = hidden_states.index_select(0, tok_idx)
        wts_perm = top_k_weights[tok_idx, slot_idx].unsqueeze(-1)

        if self.quant_format == "dense":
            assert self.gate_up_proj is not None and self.down_proj is not None
            gu = _grouped_linear(x_perm, self.gate_up_proj, offs)
            gate, up = gu.chunk(2, dim=-1)
            act = self.act_fn(gate, up)
            down_out = _grouped_linear(act, self.down_proj, offs)
        else:
            gu_bank, dn_bank = self.get_banks()
            sink_gu = self.captured_grads if (self.capture_expert_grads and torch.is_grad_enabled()) else None
            gu = _QuantizedBankGroupedLinearFn.apply(x_perm, offs, gu_bank, sink_gu, "gate_up")
            gate, up = gu.chunk(2, dim=-1)
            act = self.act_fn(gate, up)
            down_out = _QuantizedBankGroupedLinearFn.apply(act, offs, dn_bank, sink_gu, "down")

        weighted = down_out.float() * wts_perm
        out_f32 = torch.zeros((num_tokens, self.hidden_dim), device=hidden_states.device, dtype=torch.float32)
        out_f32.index_add_(0, tok_idx, weighted)
        return out_f32.to(hidden_states.dtype)


class StaticInkling2Cache:
    """Zero-allocation rollbackable KV and causal-convolution cache across all 48 logical Inkling2Loop visits.

    Sliding-window visits (40 of 48 in Inkling-2-Mini) allocate compact ring buffers of length
    ``sliding_window + max_draft_q`` instead of ``max_seq_len`` (4.57x lossless KV compaction with 0.0 ULP drift),
    while the 8 full-attention visits optionally store per-token-scaled ``fp8_e4m3`` KV with fused decode dequant
    (7.4x total KV compression).
    """

    def __init__(
        self,
        text_config: Any,
        max_batch_size: int,
        max_seq_len: int,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        conv_ring_size: int = 32,
        max_draft_q: int = 16,
        kv_cache_dtype: str = "bfloat16",
        compact_swa_ring: bool = True,
    ) -> None:
        self.cfg = text_config
        self.max_batch_size = max_batch_size
        self.max_seq_len = max_seq_len
        self.device = device
        self.dtype = dtype
        self.max_draft_q = max(int(max_draft_q), 1)
        self.kv_cache_dtype = kv_cache_dtype
        self.conv_ring_size = max(conv_ring_size, int(text_config.sconv_kernel_size) + self.max_draft_q + 4)

        num_layers = int(text_config.num_hidden_layers)
        loop_start = int(getattr(text_config, "loop_layer_index_start", 0))
        loop_end = int(getattr(text_config, "loop_layer_index_end", 0))
        num_passes = int(getattr(text_config, "loop_num_passes", 1))
        num_loop = max(0, loop_end - loop_start)
        self.total_slots = num_layers + max(0, num_passes - 1) * num_loop

        h_kv = int(text_config.num_key_value_heads)
        dh = int(text_config.head_dim)
        d_model = int(text_config.hidden_size)
        kv_dim = h_kv * dh

        swa_win = getattr(text_config, "sliding_window_size", None)
        if swa_win is None:
            swa_win = getattr(text_config, "sliding_window", None)
        layer_types = getattr(text_config, "layer_types", None)
        self.swa_ring_cap = (
            min(max_seq_len, int(swa_win) + self.max_draft_q)
            if (compact_swa_ring and swa_win is not None and int(swa_win) > 0)
            else max_seq_len
        )

        self.slot_is_sliding: list[bool] = []
        self.slot_capacities: list[int] = []
        for slot_i in range(self.total_slots):
            base_l = slot_i if slot_i < num_layers else (loop_start + (slot_i - num_layers) % max(num_loop, 1))
            is_swa = (
                compact_swa_ring
                and swa_win is not None
                and int(swa_win) > 0
                and layer_types is not None
                and base_l < len(layer_types)
                and ("sliding" in str(layer_types[base_l]).lower())
                and self.swa_ring_cap < max_seq_len
            )
            self.slot_is_sliding.append(is_swa)
            self.slot_capacities.append(self.swa_ring_cap if is_swa else max_seq_len)

        self.use_fp8_full_kv = kv_cache_dtype.lower() in ("fp8", "fp8_e4m3", "float8_e4m3fn") and hasattr(
            torch, "float8_e4m3fn"
        )
        full_kv_dtype = torch.float8_e4m3fn if self.use_fp8_full_kv else dtype

        num_swa = sum(self.slot_is_sliding)
        num_full = self.total_slots - num_swa
        self._swa_k_storage = (
            torch.zeros((num_swa, max_batch_size, h_kv, self.swa_ring_cap, dh), device=device, dtype=dtype)
            if num_swa > 0
            else None
        )
        self._swa_v_storage = (
            torch.zeros((num_swa, max_batch_size, h_kv, self.swa_ring_cap, dh), device=device, dtype=dtype)
            if num_swa > 0
            else None
        )
        self._full_k_storage = (
            torch.zeros((num_full, max_batch_size, h_kv, max_seq_len, dh), device=device, dtype=full_kv_dtype)
            if num_full > 0
            else None
        )
        self._full_v_storage = (
            torch.zeros((num_full, max_batch_size, h_kv, max_seq_len, dh), device=device, dtype=full_kv_dtype)
            if num_full > 0
            else None
        )
        self._full_k_scales = (
            torch.ones((num_full, max_batch_size, h_kv, max_seq_len), device=device, dtype=torch.float16)
            if (num_full > 0 and self.use_fp8_full_kv)
            else None
        )
        self._full_v_scales = (
            torch.ones((num_full, max_batch_size, h_kv, max_seq_len), device=device, dtype=torch.float16)
            if (num_full > 0 and self.use_fp8_full_kv)
            else None
        )

        self.k_cache: list[torch.Tensor] = []
        self.v_cache: list[torch.Tensor] = []
        self.k_scales: list[torch.Tensor | None] = []
        self.v_scales: list[torch.Tensor | None] = []
        swa_c = 0
        full_c = 0
        for is_swa in self.slot_is_sliding:
            if is_swa:
                assert self._swa_k_storage is not None and self._swa_v_storage is not None
                self.k_cache.append(self._swa_k_storage[swa_c])
                self.v_cache.append(self._swa_v_storage[swa_c])
                self.k_scales.append(None)
                self.v_scales.append(None)
                swa_c += 1
            else:
                assert self._full_k_storage is not None and self._full_v_storage is not None
                self.k_cache.append(self._full_k_storage[full_c])
                self.v_cache.append(self._full_v_storage[full_c])
                self.k_scales.append(None if self._full_k_scales is None else self._full_k_scales[full_c])
                self.v_scales.append(None if self._full_v_scales is None else self._full_v_scales[full_c])
                full_c += 1

        self.kv_conv_ring = torch.zeros(
            (self.total_slots, 2, max_batch_size, kv_dim, self.conv_ring_size),
            device=device,
            dtype=torch.float32,
        )
        self.res_conv_ring = torch.zeros(
            (self.total_slots, 2, max_batch_size, d_model, self.conv_ring_size),
            device=device,
            dtype=torch.float32,
        )
        self.seqlens = torch.zeros((max_batch_size,), device=device, dtype=torch.int32)
        self.read_only_draft: bool = False
        self.bidirectional_tail: bool = False

    def allocated_kv_bytes(self) -> int:
        """Total bytes allocated across all K/V buffers (and optional FP8 scale buffers)."""
        total = 0
        for t in (
            self._swa_k_storage,
            self._swa_v_storage,
            self._full_k_storage,
            self._full_v_storage,
            self._full_k_scales,
            self._full_v_scales,
        ):
            if t is not None:
                total += t.numel() * t.element_size()
        return total

    def reset(self, batch_size: int | None = None) -> None:
        if batch_size is None:
            self.seqlens.zero_()
        else:
            self.seqlens[:batch_size].zero_()

    def final_loop_cache_offset(self) -> int:
        """Cache offset mapping core layer ``l in [loop_start, loop_end)`` to its final-pass (``R-1``) cache slot."""
        num_layers = int(self.cfg.num_hidden_layers)
        loop_start = int(getattr(self.cfg, "loop_layer_index_start", 0))
        loop_end = int(getattr(self.cfg, "loop_layer_index_end", 0))
        num_passes = int(getattr(self.cfg, "loop_num_passes", 1))
        if num_passes <= 1 or loop_end <= loop_start:
            return 0
        return num_layers + (num_passes - 2) * (loop_end - loop_start) - loop_start

    def write_and_gather_conv_window(
        self,
        slot_idx: int,
        conv_idx: int,
        x_bct: torch.Tensor,  # [B, C, Q] float32
        kernel_size: int,
    ) -> torch.Tensor:
        """Write ``Q`` new conv inputs starting at ``self.seqlens`` and return ``[B, C, K - 1 + Q]`` without host sync."""
        bsz, channels, q_len = x_bct.shape
        ring = (
            self.kv_conv_ring[slot_idx, conv_idx, :bsz]
            if conv_idx < 2
            else self.res_conv_ring[slot_idx, conv_idx - 2, :bsz]
        )
        ring_sz = self.conv_ring_size
        pad_len = kernel_size - 1
        starts = self.seqlens[:bsz].to(torch.long)

        if pad_len > 0:
            lags = torch.arange(-pad_len, 0, device=x_bct.device, dtype=torch.long).unsqueeze(0)
            src_pos = starts.unsqueeze(1) + lags
            valid = (src_pos >= 0).unsqueeze(1).to(x_bct.dtype)
            ring_idx = (src_pos.clamp_min(0) % ring_sz).unsqueeze(1).expand(bsz, channels, pad_len)
            hist = ring.gather(2, ring_idx) * valid
            ctx = torch.cat([hist, x_bct], dim=2)
        else:
            ctx = x_bct

        if not self.read_only_draft and q_len > 0:
            tail_q = min(q_len, ring_sz)
            w_offs = (
                starts.unsqueeze(1)
                + torch.arange(q_len - tail_q, q_len, device=x_bct.device, dtype=torch.long).unsqueeze(0)
            ) % ring_sz
            ring.scatter_(2, w_offs.unsqueeze(1).expand(bsz, channels, tail_q), x_bct[:, :, -tail_q:])
        return ctx

    def write_kv(
        self,
        slot_idx: int,
        k_new: torch.Tensor,  # [B, Hkv, Q, Dh]
        v_new: torch.Tensor,  # [B, Hkv, Q, Dh]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor | None, torch.Tensor | None]:
        """Write ``Q`` new K/V vectors at ``self.seqlens`` with zero host syncs."""
        bsz, h_kv, q_len, dh = k_new.shape
        starts = self.seqlens[:bsz].to(torch.long)
        total_lens = self.seqlens[:bsz] + q_len
        cap = self.slot_capacities[slot_idx]
        is_swa = self.slot_is_sliding[slot_idx]
        k_buf = self.k_cache[slot_idx][:bsz]
        v_buf = self.v_cache[slot_idx][:bsz]

        if is_swa:
            if q_len > cap:
                pos = (
                    starts.unsqueeze(1)
                    + torch.arange(q_len - cap, q_len, device=k_new.device, dtype=torch.long).unsqueeze(0)
                ) % cap
                idx_4d = pos.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, cap, dh)
                if not self.read_only_draft:
                    k_buf.scatter_(2, idx_4d, k_new[:, :, -cap:, :].to(self.dtype))
                    v_buf.scatter_(2, idx_4d, v_new[:, :, -cap:, :].to(self.dtype))
                return k_new.to(self.dtype), v_new.to(self.dtype), total_lens, 0, None, None

            pos = (starts.unsqueeze(1) + torch.arange(q_len, device=k_new.device, dtype=torch.long).unsqueeze(0)) % cap
            idx_4d = pos.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, q_len, dh)
            k_buf.scatter_(2, idx_4d, k_new.to(self.dtype))
            v_buf.scatter_(2, idx_4d, v_new.to(self.dtype))
            return k_buf, v_buf, total_lens, cap, None, None

        pos = (starts.unsqueeze(1) + torch.arange(q_len, device=k_new.device, dtype=torch.long).unsqueeze(0)).clamp(
            0, cap - 1
        )
        idx_4d = pos.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, q_len, dh)
        if self.use_fp8_full_kv:
            ks_slot = self.k_scales[slot_idx]
            vs_slot = self.v_scales[slot_idx]
            assert ks_slot is not None and vs_slot is not None
            ks_buf = ks_slot[:bsz]
            vs_buf = vs_slot[:bsz]
            k_fp8, k_sc = _quantize_kv_fp8_per_token(k_new)
            v_fp8, v_sc = _quantize_kv_fp8_per_token(v_new)
            k_buf.view(torch.uint8).scatter_(2, idx_4d, k_fp8.view(torch.uint8))
            v_buf.view(torch.uint8).scatter_(2, idx_4d, v_fp8.view(torch.uint8))
            idx_3d = pos.unsqueeze(1).expand(bsz, h_kv, q_len)
            ks_buf.scatter_(2, idx_3d, k_sc)
            vs_buf.scatter_(2, idx_3d, v_sc)
            return k_buf, v_buf, total_lens, 0, ks_buf, vs_buf

        k_buf.scatter_(2, idx_4d, k_new.to(self.dtype))
        v_buf.scatter_(2, idx_4d, v_new.to(self.dtype))
        return k_buf, v_buf, total_lens, 0, None, None


class FloodgatesSelfDrafter(nn.Module):
    """Floodgates shallow-loop multi-token predictor reading verified final-pass KV and conv prefix caches."""

    def __init__(self, hidden_size: int, num_core_layers: int, lora_rank: int = 0, device: torch.device | None = None):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_core_layers = num_core_layers
        self.lora_rank = lora_rank
        self.mask_embed = nn.Parameter(torch.zeros((hidden_size,), device=device, dtype=torch.bfloat16))
        if lora_rank > 0:
            self.slot_lora_a = nn.ParameterList(
                [
                    nn.Parameter(
                        torch.randn((lora_rank, hidden_size), device=device, dtype=torch.bfloat16)
                        * (hidden_size**-0.5)
                    )
                    for _ in range(num_core_layers)
                ]
            )
            self.slot_lora_b = nn.ParameterList(
                [
                    nn.Parameter(torch.zeros((hidden_size, lora_rank), device=device, dtype=torch.bfloat16))
                    for _ in range(num_core_layers)
                ]
            )
        else:
            self.slot_lora_a = None
            self.slot_lora_b = None

    @torch.no_grad()
    def draft_block(
        self,
        engine: Inkling2InEngineTrainer,
        lead_tokens: torch.Tensor,  # [B, 1] int64 clean last emitted tokens (not yet in cache)
        cache: StaticInkling2Cache,
        k_draft: int,
        temperature: float,
        rng: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Draft ``k_draft`` future tokens via Floodgates 1-pass Loop Skipping (or parallel canvas when ``lora_rank > 0``)."""
        bsz = lead_tokens.shape[0]
        text_model = engine.text_model

        if self.lora_rank == 0 and k_draft > 1:
            saved_seqlens = cache.seqlens[:bsz].clone()
            prev_ro = cache.read_only_draft
            cache.read_only_draft = False
            draft_tok_list: list[torch.Tensor] = []
            draft_prob_list: list[torch.Tensor] = []
            try:
                cur_tok = lead_tokens
                for _ in range(k_draft):
                    cur_emb = text_model.embed_tokens(cur_tok)
                    h_step = engine.forward_cached_shallow_draft(cur_emb, cache, drafter=None)
                    cache.seqlens[:bsz] += 1
                    step_logits = engine.compute_logits(h_step[:, 0, :])
                    if temperature <= 1e-6:
                        nxt = step_logits.argmax(dim=-1, keepdim=True)
                    else:
                        p_step = F.softmax(step_logits / float(temperature), dim=-1)
                        nxt = torch.multinomial(p_step, num_samples=1, generator=rng)
                        draft_prob_list.append(p_step.unsqueeze(1))
                    draft_tok_list.append(nxt)
                    cur_tok = nxt
            finally:
                cache.seqlens[:bsz].copy_(saved_seqlens)
                cache.read_only_draft = prev_ro

            draft_ids = torch.cat(draft_tok_list, dim=1)
            draft_probs = None if temperature <= 1e-6 else torch.cat(draft_prob_list, dim=1)
            return draft_ids, draft_probs

        lead_emb = text_model.embed_tokens(lead_tokens)  # [B, 1, D]
        if k_draft > 1:
            mask_base = lead_emb + self.mask_embed.to(lead_emb.dtype).view(1, 1, -1)
            mask_slots = mask_base.expand(bsz, k_draft - 1, -1).contiguous()
            canvas = torch.cat([lead_emb, mask_slots], dim=1)  # [B, k_draft, D]
        else:
            canvas = lead_emb

        prev_ro = cache.read_only_draft
        cache.read_only_draft = True
        try:
            hidden = engine.forward_cached_shallow_draft(canvas, cache, drafter=self)  # [B, k_draft, D]
        finally:
            cache.read_only_draft = prev_ro

        logits = engine.compute_logits(hidden)  # [B, k_draft, V] fp32
        if temperature <= 1e-6:
            draft_ids = logits.argmax(dim=-1)  # [B, k_draft]
            return draft_ids, None

        probs = F.softmax(logits / float(temperature), dim=-1)
        flat_probs = probs.view(-1, probs.shape[-1])
        draft_ids = torch.multinomial(flat_probs, num_samples=1, generator=rng).view(bsz, k_draft)
        return draft_ids, probs


class Inkling2InEngineTrainer:
    """Unified zero-copy rollout and visit-segmented ``--top-k-qk -1`` GRPO trainer on Halo's Inkling 2 models."""

    def __init__(
        self,
        causal_lm: nn.Module,
        tokenizer: Any,
        cfg: Inkling2InEngineConfig | None = None,
    ) -> None:
        self.causal_lm = causal_lm
        self.tokenizer = tokenizer
        self.cfg = cfg or Inkling2InEngineConfig()
        self.text_model = _unwrap_text_model(causal_lm)
        self.lm_head = _unwrap_lm_head(causal_lm)
        self.logit_softcap_val = float(getattr(self.text_model.config, "final_logit_softcapping", 30.0))
        self.device = next(self.text_model.parameters()).device
        self.dtype = self.lm_head.weight.dtype
        self.is_loop = hasattr(self.text_model.config, "loop_layer_index_start")

        loop_start = int(getattr(self.text_model.config, "loop_layer_index_start", 0))
        loop_end = int(getattr(self.text_model.config, "loop_layer_index_end", 0))
        self.drafter = FloodgatesSelfDrafter(
            hidden_size=int(self.text_model.config.hidden_size),
            num_core_layers=max(0, loop_end - loop_start),
            lora_rank=self.cfg.floodgates_lora_rank,
            device=self.device,
        )
        self._step_counter: int = 0
        install_fast_inkling2_attention(self.text_model)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Apply ``lm_head`` and ``final_logit_softcapping`` in FP32 matching ``Inkling2*ForCausalLM``."""
        raw = F.linear(hidden_states.to(self.lm_head.weight.dtype), self.lm_head.weight).float()
        if self.logit_softcap_val > 0.0:
            return torch.tanh(raw / self.logit_softcap_val) * self.logit_softcap_val
        return raw

    @torch.no_grad()
    def generate_rollouts(
        self,
        prompt_ids_list: list[list[int]],
        max_new_tokens: int,
        temperature: float = 1.0,
        eos_token_id: int | None = None,
        pad_token_id: int = 0,
        use_speculative: bool | None = None,
    ) -> dict[str, Any]:
        """Batched in-engine generation with static KV/conv cache and lossless Floodgates multi-token drafting."""
        bsz = len(prompt_ids_list)
        if bsz == 0:
            return {"sequences": [], "prompt_lens": [], "completion_ids": [], "logprobs": [], "draft_accept_rate": 0.0}

        if eos_token_id is None:
            eos_token_id = getattr(self.text_model.config, "eos_token_id", None)

        spec_on = (
            (self.cfg.spec_method != "none" and self.cfg.spec_k > 1 and self.is_loop)
            if use_speculative is None
            else (bool(use_speculative) and self.cfg.spec_k > 1 and self.is_loop)
        )
        k_spec = self.cfg.spec_k if spec_on else 0

        prompt_lens = [len(p) for p in prompt_ids_list]
        max_prompt = max(prompt_lens)
        max_total = max_prompt + max_new_tokens + k_spec + 8
        cache = StaticInkling2Cache(
            self.text_model.config,
            max_batch_size=bsz,
            max_seq_len=max_total,
            device=self.device,
            dtype=self.dtype if self.dtype in (torch.bfloat16, torch.float16, torch.float32) else torch.bfloat16,
            max_draft_q=max(16, k_spec + 4),
            kv_cache_dtype=self.cfg.kv_cache_dtype,
        )

        lead_tokens = torch.empty((bsz, 1), device=self.device, dtype=torch.long)
        for b, p_ids in enumerate(prompt_ids_list):
            if len(p_ids) > 1:
                pref_t = torch.tensor([p_ids[:-1]], device=self.device, dtype=torch.long)
                sub_cache = _SingleRowCacheView(cache, b)
                _ = self._forward_cached_full_target(pref_t, sub_cache)
                cache.seqlens[b] = len(p_ids) - 1
            else:
                cache.seqlens[b] = 0
            lead_tokens[b, 0] = p_ids[-1]

        comp_tokens: list[list[int]] = [[] for _ in range(bsz)]
        comp_logps: list[list[float]] = [[] for _ in range(bsz)]
        finished = [False] * bsz
        total_drafted = 0
        total_accepted = 0

        gen_rng = torch.Generator(device=self.device).manual_seed(self.cfg.seed + self._step_counter * 9973)

        while not all(finished):
            if not spec_on:
                hidden = self._forward_cached_full_target(lead_tokens, cache)
                cache.seqlens[:bsz] += 1
                logits = self.compute_logits(hidden[:, 0, :])
                next_ids, picked_lps = _sample_from_logits(logits, temperature, gen_rng)
                for b in range(bsz):
                    if finished[b]:
                        continue
                    tok = int(next_ids[b].item())
                    comp_tokens[b].append(tok)
                    comp_logps[b].append(float(picked_lps[b].item()))
                    lead_tokens[b, 0] = tok
                    if (eos_token_id is not None and tok == eos_token_id) or len(comp_tokens[b]) >= max_new_tokens:
                        finished[b] = True
                continue

            draft_ids, draft_probs = self.drafter.draft_block(
                self, lead_tokens, cache, k_draft=k_spec, temperature=temperature, rng=gen_rng
            )
            verify_in = torch.cat([lead_tokens, draft_ids], dim=1)
            hidden_v = self._forward_cached_full_target(verify_in, cache)
            logits_v = self.compute_logits(hidden_v)
            log_probs_v = F.log_softmax(logits_v / max(temperature, 1e-6) if temperature > 1e-6 else logits_v, dim=-1)

            for b in range(bsz):
                if finished[b]:
                    continue
                rem = max_new_tokens - len(comp_tokens[b])
                eff_k = min(k_spec, max(0, rem - 1))
                base_len = int(cache.seqlens[b].item())

                if temperature <= 1e-6:
                    n_acc = 0
                    emitted_after = None
                    emitted_lp = 0.0
                    for j in range(eff_k):
                        t_star = int(logits_v[b, j].argmax(dim=-1).item())
                        d_tok = int(draft_ids[b, j].item())
                        lp_star = float(log_probs_v[b, j, t_star].item())
                        if d_tok == t_star:
                            comp_tokens[b].append(d_tok)
                            comp_logps[b].append(lp_star)
                            n_acc += 1
                            if eos_token_id is not None and d_tok == eos_token_id:
                                finished[b] = True
                                break
                        else:
                            emitted_after = t_star
                            emitted_lp = lp_star
                            break
                    total_drafted += eff_k
                    total_accepted += n_acc
                    if not finished[b]:
                        if emitted_after is None:
                            emitted_after = int(logits_v[b, eff_k].argmax(dim=-1).item())
                            emitted_lp = float(log_probs_v[b, eff_k, emitted_after].item())
                        comp_tokens[b].append(emitted_after)
                        comp_logps[b].append(emitted_lp)
                        lead_tokens[b, 0] = emitted_after
                        if (eos_token_id is not None and emitted_after == eos_token_id) or len(
                            comp_tokens[b]
                        ) >= max_new_tokens:
                            finished[b] = True
                    cache.seqlens[b] = base_len + 1 + n_acc
                else:
                    assert draft_probs is not None
                    target_probs = F.softmax(logits_v[b] / float(temperature), dim=-1)
                    n_acc = 0
                    emitted_after = None
                    emitted_lp = 0.0
                    for j in range(eff_k):
                        d_tok = int(draft_ids[b, j].item())
                        p_d = float(target_probs[j, d_tok].item())
                        q_d = max(float(draft_probs[b, j, d_tok].item()), 1e-12)
                        u = float(torch.rand((), device=self.device, generator=gen_rng).item())
                        if u <= min(1.0, p_d / q_d):
                            comp_tokens[b].append(d_tok)
                            comp_logps[b].append(float(log_probs_v[b, j, d_tok].item()))
                            n_acc += 1
                            if eos_token_id is not None and d_tok == eos_token_id:
                                finished[b] = True
                                break
                        else:
                            diff = (target_probs[j] - draft_probs[b, j]).clamp_min(0.0)
                            diff_sum = float(diff.sum().item())
                            res_dist = diff / diff_sum if diff_sum > 1e-12 else target_probs[j]
                            corr_tok = int(torch.multinomial(res_dist, num_samples=1, generator=gen_rng).item())
                            emitted_after = corr_tok
                            emitted_lp = float(log_probs_v[b, j, corr_tok].item())
                            break
                    total_drafted += eff_k
                    total_accepted += n_acc
                    if not finished[b]:
                        if emitted_after is None:
                            bonus_tok = int(
                                torch.multinomial(target_probs[eff_k], num_samples=1, generator=gen_rng).item()
                            )
                            emitted_after = bonus_tok
                            emitted_lp = float(log_probs_v[b, eff_k, bonus_tok].item())
                        comp_tokens[b].append(emitted_after)
                        comp_logps[b].append(emitted_lp)
                        lead_tokens[b, 0] = emitted_after
                        if (eos_token_id is not None and emitted_after == eos_token_id) or len(
                            comp_tokens[b]
                        ) >= max_new_tokens:
                            finished[b] = True
                    cache.seqlens[b] = base_len + 1 + n_acc

        sequences = [p + c for p, c in zip(prompt_ids_list, comp_tokens, strict=True)]
        accept_rate = float(total_accepted) / float(max(total_drafted, 1))
        return {
            "sequences": sequences,
            "prompt_lens": prompt_lens,
            "completion_ids": comp_tokens,
            "logprobs": comp_logps,
            "draft_accept_rate": accept_rate,
        }

    def grpo_step(
        self,
        sequences: list[list[int]],
        prompt_lens: list[int],
        advantages: list[float],
        old_logprobs: list[list[float]] | None = None,
        pad_token_id: int = 0,
        lr_override: float | None = None,
        dry_run_return_grads: bool = False,
    ) -> dict[str, Any]:
        """Execute one visit-segmented ``--top-k-qk`` GRPO step with zero persistent ``.grad`` or optimizer state."""
        self._step_counter += 1
        step_seed = self.cfg.seed + self._step_counter * 104729
        base_lr = float(self.cfg.learning_rate if lr_override is None else lr_override) * self.cfg.step_scale
        if dry_run_return_grads:
            base_lr = 0.0

        valid_rows = [
            (seq, p_len, adv, None if old_logprobs is None else old_logprobs[idx])
            for idx, (seq, p_len, adv) in enumerate(zip(sequences, prompt_lens, advantages, strict=True))
            if len(seq) > p_len
        ]
        if not valid_rows:
            return {"loss": 0.0, "grad_norm": 0.0, "logprob_gap": 0.0, "trained_tokens": 0}

        bsz = len(valid_rows)
        max_len = max(len(r[0]) for r in valid_rows)
        input_ids = torch.full((bsz, max_len), pad_token_id, device=self.device, dtype=torch.long)
        attn_mask = torch.zeros((bsz, max_len), device=self.device, dtype=torch.long)
        pred_b_idx: list[int] = []
        pred_t_idx: list[int] = []
        tgt_tokens: list[int] = []
        tok_advs: list[float] = []
        tok_old_lps: list[float] = []

        for b, (seq, p_len, adv, old_lp) in enumerate(valid_rows):
            s_len = len(seq)
            input_ids[b, :s_len] = torch.tensor(seq, device=self.device, dtype=torch.long)
            attn_mask[b, :s_len] = 1
            for c_i, tok_pos in enumerate(range(p_len, s_len)):
                pred_b_idx.append(b)
                pred_t_idx.append(tok_pos - 1)
                tgt_tokens.append(seq[tok_pos])
                tok_advs.append(float(adv))
                if old_lp is not None and c_i < len(old_lp):
                    tok_old_lps.append(float(old_lp[c_i]))

        total_comp_tokens = len(tgt_tokens)
        if total_comp_tokens == 0:
            return {"loss": 0.0, "grad_norm": 0.0, "logprob_gap": 0.0, "trained_tokens": 0}

        b_idx_t = torch.tensor(pred_b_idx, device=self.device, dtype=torch.long)
        t_idx_t = torch.tensor(pred_t_idx, device=self.device, dtype=torch.long)
        tgt_t = torch.tensor(tgt_tokens, device=self.device, dtype=torch.long)
        adv_t = torch.tensor(tok_advs, device=self.device, dtype=torch.float32)
        old_lp_t = (
            torch.tensor(tok_old_lps, device=self.device, dtype=torch.float32)
            if len(tok_old_lps) == total_comp_tokens
            else None
        )

        return self._run_segmented_forward_backward(
            input_ids=input_ids,
            attention_mask=attn_mask,
            b_idx_t=b_idx_t,
            t_idx_t=t_idx_t,
            tgt_t=tgt_t,
            adv_t=adv_t,
            old_lp_t=old_lp_t,
            lr_step=base_lr,
            seed=step_seed,
            dry_run_return_grads=dry_run_return_grads,
        )

    def forward_cached_shallow_draft(
        self,
        canvas_embeds: torch.Tensor,  # [B, Q, D]
        cache: StaticInkling2Cache,
        drafter: FloodgatesSelfDrafter | None = None,
    ) -> torch.Tensor:
        """Execute ONE shallow Floodgates loop (``prelude -> 1x core reading final-pass cache -> coda``)."""
        tm = self.text_model
        bsz, q_len, d_model = canvas_embeds.shape
        pos_ids = cache.seqlens[:bsz].unsqueeze(1) + torch.arange(
            q_len, device=self.device, dtype=torch.int32
        ).unsqueeze(0)
        hidden = canvas_embeds
        block_states = hidden.new_zeros((bsz, q_len, 0, d_model))

        loop_start = int(getattr(tm.config, "loop_layer_index_start", 0))
        loop_end = int(getattr(tm.config, "loop_layer_index_end", len(tm.layers)))

        for l_idx in range(0, loop_start):
            layer = tm.layers[l_idx]
            new_h = _forward_layer_cached(layer, hidden, block_states, cache, pos_ids, cache_offset=0)
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
            hidden = new_h

        final_offset = cache.final_loop_cache_offset()
        for c_i, l_idx in enumerate(range(loop_start, loop_end)):
            layer = tm.layers[l_idx]
            new_h = _forward_layer_cached(layer, hidden, block_states, cache, pos_ids, cache_offset=final_offset)
            if drafter is not None and drafter.lora_rank > 0 and drafter.slot_lora_a is not None and q_len > 1:
                slot_h = hidden[:, 1:, :].to(torch.bfloat16)
                delta = (slot_h @ drafter.slot_lora_a[c_i].T) @ drafter.slot_lora_b[c_i].T
                new_h = torch.cat([new_h[:, :1, :], new_h[:, 1:, :] + delta.to(new_h.dtype)], dim=1)
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
            hidden = new_h

        for l_idx in range(loop_end, len(tm.layers)):
            layer = tm.layers[l_idx]
            new_h = _forward_layer_cached(layer, hidden, block_states, cache, pos_ids, cache_offset=0)
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
            hidden = new_h

        hidden = tm.final_input(block_states, hidden)[0]
        return tm.norm(hidden).to(canvas_embeds.dtype)

    # --- internal ---

    def _forward_cached_full_target(
        self,
        input_ids: torch.Tensor,
        cache: StaticInkling2Cache | _SingleRowCacheView,
    ) -> torch.Tensor:
        tm = self.text_model
        bsz, q_len = input_ids.shape
        embeds = tm.embed_tokens(input_ids)
        d_model = embeds.shape[-1]
        pos_ids = cache.seqlens[:bsz].unsqueeze(1) + torch.arange(
            q_len, device=self.device, dtype=torch.int32
        ).unsqueeze(0)

        hidden = embeds
        block_states = embeds.new_zeros((bsz, q_len, 0, d_model))

        if not self.is_loop:
            for layer in tm.layers:
                new_h = _forward_layer_cached(layer, hidden, block_states, cache, pos_ids, cache_offset=0)
                if layer.is_block_boundary:
                    block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
                hidden = new_h
            hidden = tm.final_input(block_states, hidden)[0]
            return tm.norm(hidden).to(embeds.dtype)

        loop_start = int(tm.config.loop_layer_index_start)
        loop_end = int(tm.config.loop_layer_index_end)
        num_passes = int(tm.config.loop_num_passes)
        num_loop = loop_end - loop_start
        num_layers = int(tm.config.num_hidden_layers)

        for layer in tm.layers[:loop_start]:
            new_h = _forward_layer_cached(layer, hidden, block_states, cache, pos_ids, cache_offset=0)
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
            hidden = new_h

        pre_h, pre_blocks = hidden, block_states
        num_pre_blocks = pre_blocks.shape[-2]

        for layer in tm.layers[loop_start:loop_end]:
            new_h = _forward_layer_cached(layer, hidden, block_states, cache, pos_ids, cache_offset=0)
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
            hidden = new_h

        for p_idx in range(1, num_passes):
            prev_blocks = block_states[..., num_pre_blocks + 1 :, :]
            prev_h = hidden
            hidden, block_states = pre_h, pre_blocks
            c_offset = num_layers + (p_idx - 1) * num_loop - loop_start
            for loop_i, layer in enumerate(tm.layers[loop_start:loop_end]):
                msgs = tm.message_input(prev_blocks, prev_h, loop_i)
                new_h = _forward_layer_cached(
                    layer, hidden, block_states, cache, pos_ids, cache_offset=c_offset, messages=msgs
                )
                if layer.is_block_boundary:
                    block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
                hidden = new_h

        for layer in tm.layers[loop_end:]:
            new_h = _forward_layer_cached(layer, hidden, block_states, cache, pos_ids, cache_offset=0)
            if layer.is_block_boundary:
                block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
            hidden = new_h

        hidden = tm.final_input(block_states, hidden)[0]
        return tm.norm(hidden).to(embeds.dtype)

    def _run_segmented_forward_backward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        b_idx_t: torch.Tensor,
        t_idx_t: torch.Tensor,
        tgt_t: torch.Tensor,
        adv_t: torch.Tensor,
        old_lp_t: torch.Tensor | None,
        lr_step: float,
        seed: int,
        dry_run_return_grads: bool,
    ) -> dict[str, Any]:
        tm = self.text_model
        bsz, seq_len = input_ids.shape
        pos_ids = torch.arange(seq_len, device=self.device, dtype=torch.long).unsqueeze(0)
        conv_mask = attention_mask.bool() if attention_mask is not None else None
        rel_dist_2d = (pos_ids[:, :, None] - pos_ids[:, None, :]).squeeze(0)

        num_layers = len(tm.layers)
        loop_start = int(getattr(tm.config, "loop_layer_index_start", num_layers)) if self.is_loop else num_layers
        loop_end = int(getattr(tm.config, "loop_layer_index_end", num_layers)) if self.is_loop else num_layers
        num_passes = int(getattr(tm.config, "loop_num_passes", 1)) if self.is_loop else 1
        total_visits = num_layers + max(0, num_passes - 1) * (loop_end - loop_start)
        qk_k = self.cfg.top_k_qk
        qk_first_visit = 0 if (qk_k < 0 or qk_k >= total_visits) else (total_visits - qk_k)

        pre_inputs: list[tuple[torch.Tensor, torch.Tensor]] = []
        loop_inputs: list[list[tuple[torch.Tensor, torch.Tensor]]] = [[] for _ in range(num_passes)]
        loop_prev_states: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * num_passes
        post_inputs: list[tuple[torch.Tensor, torch.Tensor]] = []

        with torch.no_grad():
            embeds = tm.embed_tokens(input_ids)
            hidden = embeds
            block_states = embeds.new_zeros((bsz, seq_len, 0, embeds.shape[-1]))

            for l_idx in range(0, loop_start):
                pre_inputs.append((hidden.detach(), block_states.detach()))
                layer = tm.layers[l_idx]
                new_h = _call_decoder_layer_train(layer, hidden, block_states, rel_dist_2d, conv_mask, pos_ids)
                if layer.is_block_boundary:
                    block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
                hidden = new_h

            if self.is_loop and loop_end > loop_start:
                pre_h, pre_blocks = hidden.detach(), block_states.detach()
                num_pre_blocks = pre_blocks.shape[-2]

                for l_idx in range(loop_start, loop_end):
                    loop_inputs[0].append((hidden.detach(), block_states.detach()))
                    layer = tm.layers[l_idx]
                    new_h = _call_decoder_layer_train(layer, hidden, block_states, rel_dist_2d, conv_mask, pos_ids)
                    if layer.is_block_boundary:
                        block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
                    hidden = new_h

                for p_idx in range(1, num_passes):
                    prev_blocks = block_states[..., num_pre_blocks + 1 :, :].detach()
                    prev_h = hidden.detach()
                    loop_prev_states[p_idx] = (prev_blocks, prev_h)
                    hidden, block_states = pre_h, pre_blocks
                    for loop_i, l_idx in enumerate(range(loop_start, loop_end)):
                        loop_inputs[p_idx].append((hidden.detach(), block_states.detach()))
                        layer = tm.layers[l_idx]
                        msgs = tm.message_input(prev_blocks, prev_h, loop_i)
                        new_h = _call_decoder_layer_train(
                            layer, hidden, block_states, rel_dist_2d, conv_mask, pos_ids, messages=msgs
                        )
                        if layer.is_block_boundary:
                            block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
                        hidden = new_h

            for l_idx in range(loop_end, num_layers):
                post_inputs.append((hidden.detach(), block_states.detach()))
                layer = tm.layers[l_idx]
                new_h = _call_decoder_layer_train(layer, hidden, block_states, rel_dist_2d, conv_mask, pos_ids)
                if layer.is_block_boundary:
                    block_states = torch.cat([block_states, hidden.unsqueeze(-2)], dim=-2)
                hidden = new_h

            coda_end_h, coda_end_blocks = hidden.detach(), block_states.detach()

        captured_debug_grads: dict[str, torch.Tensor] = {}
        tm.zero_grad(set_to_none=True)
        self.lm_head.zero_grad(set_to_none=True)

        h_leaf = coda_end_h.detach().requires_grad_(True)
        b_leaf = coda_end_blocks.detach().requires_grad_(True)
        with torch.enable_grad():
            h_fin_in = tm.final_input(b_leaf, h_leaf)[0]
            h_normed_all = tm.norm(h_fin_in).to(self.lm_head.weight.dtype)
            h_valid = h_normed_all[b_idx_t, t_idx_t]

        d_h_valid, loss_val, logprob_gap_val, lm_grad_debug = self._chunked_softcapped_grpo_head_step(
            h_valid=h_valid.detach(),
            tgt_t=tgt_t,
            adv_t=adv_t,
            old_lp_t=old_lp_t,
            lr_head=lr_step * self.cfg.lm_head_lr_mult,
            seed=seed + 1,
            capture_grad=dry_run_return_grads,
        )
        if dry_run_return_grads and lm_grad_debug is not None:
            captured_debug_grads["lm_head.weight"] = lm_grad_debug

        torch.autograd.backward(h_valid, d_h_valid)
        d_h = h_leaf.grad.detach()
        d_blocks = b_leaf.grad.detach() if b_leaf.grad is not None else torch.zeros_like(coda_end_blocks)

        grad_sq_accum = 0.0
        grad_sq_accum += self._commit_or_stash_module(
            tm.final_input, "model.final_input", lr_step, seed + 11, captured_debug_grads, dry_run_return_grads
        )
        grad_sq_accum += self._commit_or_stash_module(
            tm.norm, "model.norm", lr_step, seed + 13, captured_debug_grads, dry_run_return_grads
        )

        visit_cursor = total_visits - 1
        for rev_i, l_idx in enumerate(range(num_layers - 1, loop_end - 1, -1)):
            h_in_s, b_in_s = post_inputs[len(post_inputs) - 1 - rev_i]
            layer = tm.layers[l_idx]
            d_h, d_blocks = self._backward_single_visit(
                layer=layer,
                h_in=h_in_s,
                b_in=b_in_s,
                d_h_out=d_h,
                d_b_out=d_blocks,
                rel_dist_2d=rel_dist_2d,
                conv_mask=conv_mask,
                pos_ids=pos_ids,
                enable_qk=(visit_cursor >= qk_first_visit),
                capture_experts=(self.cfg.update_quantized_experts or dry_run_return_grads),
            )
            visit_cursor -= 1
            grad_sq_accum += self._commit_layer_and_free(
                layer, l_idx, lr_step, seed + 1000 + l_idx * 37, captured_debug_grads, dry_run_return_grads
            )

        if self.is_loop and loop_end > loop_start:
            d_h_pre_total = torch.zeros_like(d_h)
            num_pre_blocks = pre_inputs[-1][1].shape[-2] + (
                1 if (loop_start > 0 and tm.layers[loop_start - 1].is_block_boundary) else 0
            )
            d_b_pre_total = d_blocks.new_zeros((bsz, seq_len, num_pre_blocks, d_h.shape[-1]))

            core_expert_accum: dict[int, dict[str, torch.Tensor]] = {l_i: {} for l_i in range(loop_start, loop_end)}

            for p_idx in range(num_passes - 1, -1, -1):
                if p_idx > 0:
                    prev_b_s, prev_h_s = loop_prev_states[p_idx]  # type: ignore[misc]
                    prev_b_leaf = prev_b_s.detach().requires_grad_(True)
                    prev_h_leaf = prev_h_s.detach().requires_grad_(True)
                else:
                    prev_b_leaf = prev_h_leaf = None

                for loop_i in range(loop_end - loop_start - 1, -1, -1):
                    l_idx = loop_start + loop_i
                    h_in_s, b_in_s = loop_inputs[p_idx][loop_i]
                    layer = tm.layers[l_idx]

                    d_h, d_blocks, _, _ = self._backward_loop_visit(
                        tm=tm,
                        layer=layer,
                        loop_i=loop_i,
                        h_in=h_in_s,
                        b_in=b_in_s,
                        prev_b=prev_b_leaf,
                        prev_h=prev_h_leaf,
                        d_h_out=d_h,
                        d_b_out=d_blocks,
                        rel_dist_2d=rel_dist_2d,
                        conv_mask=conv_mask,
                        pos_ids=pos_ids,
                        enable_qk=(visit_cursor >= qk_first_visit),
                        capture_experts=(self.cfg.update_quantized_experts or dry_run_return_grads),
                    )
                    visit_cursor -= 1

                    experts_mod = getattr(layer.mlp, "experts", None)
                    if isinstance(experts_mod, TrainableQuantizedExperts) and experts_mod.captured_grads:
                        if self.cfg.accumulate_loop_expert_grads or dry_run_return_grads:
                            acc_d = core_expert_accum[l_idx]
                            for k_name, g_t in experts_mod.captured_grads.items():
                                if k_name in acc_d:
                                    acc_d[k_name].add_(g_t)
                                else:
                                    acc_d[k_name] = g_t.clone()
                            experts_mod.clear_captured_grads()
                        else:
                            self._commit_quantized_experts_only(
                                experts_mod,
                                lr_step / math.sqrt(float(num_passes)),
                                seed + 5000 + p_idx * 97 + l_idx,
                            )

                d_h_pre_total.add_(d_h)
                d_b_pre_total.add_(d_blocks)

                if p_idx > 0:
                    assert prev_b_leaf is not None and prev_h_leaf is not None
                    d_h = prev_h_leaf.grad.detach() if prev_h_leaf.grad is not None else torch.zeros_like(prev_h_leaf)
                    d_pb_val = (
                        prev_b_leaf.grad.detach() if prev_b_leaf.grad is not None else torch.zeros_like(prev_b_leaf)
                    )
                    pad_zeros = d_pb_val.new_zeros((bsz, seq_len, num_pre_blocks + 1, d_h.shape[-1]))
                    d_blocks = torch.cat([pad_zeros, d_pb_val], dim=-2)

            grad_sq_accum += self._commit_or_stash_module(
                tm.message_input, "model.message_input", lr_step, seed + 29, captured_debug_grads, dry_run_return_grads
            )
            for l_idx in range(loop_end - 1, loop_start - 1, -1):
                layer = tm.layers[l_idx]
                experts_mod = getattr(layer.mlp, "experts", None)
                if isinstance(experts_mod, TrainableQuantizedExperts) and core_expert_accum[l_idx]:
                    experts_mod.captured_grads.update(core_expert_accum[l_idx])
                grad_sq_accum += self._commit_layer_and_free(
                    layer, l_idx, lr_step, seed + 2000 + l_idx * 41, captured_debug_grads, dry_run_return_grads
                )
            core_expert_accum.clear()
            d_h, d_blocks = d_h_pre_total, d_b_pre_total

        for l_idx in range(loop_start - 1, -1, -1):
            h_in_s, b_in_s = pre_inputs[l_idx]
            layer = tm.layers[l_idx]
            d_h, d_blocks = self._backward_single_visit(
                layer=layer,
                h_in=h_in_s,
                b_in=b_in_s,
                d_h_out=d_h,
                d_b_out=d_blocks,
                rel_dist_2d=rel_dist_2d,
                conv_mask=conv_mask,
                pos_ids=pos_ids,
                enable_qk=(visit_cursor >= qk_first_visit),
                capture_experts=(self.cfg.update_quantized_experts or dry_run_return_grads),
            )
            visit_cursor -= 1
            grad_sq_accum += self._commit_layer_and_free(
                layer, l_idx, lr_step, seed + 3000 + l_idx * 43, captured_debug_grads, dry_run_return_grads
            )

        with torch.enable_grad():
            emb_out = tm.embed_tokens(input_ids)
        torch.autograd.backward(emb_out, d_h)
        grad_sq_accum += self._commit_or_stash_module(
            tm.embed_tokens,
            "model.embed_tokens",
            lr_step * self.cfg.lm_head_lr_mult,
            seed + 97,
            captured_debug_grads,
            dry_run_return_grads,
        )

        out_info: dict[str, Any] = {
            "loss": loss_val,
            "grad_norm": math.sqrt(max(grad_sq_accum, 0.0)),
            "logprob_gap": logprob_gap_val,
            "trained_tokens": int(tgt_t.numel()),
        }
        if dry_run_return_grads:
            out_info["captured_grads"] = captured_debug_grads
        return out_info

    def _chunked_softcapped_grpo_head_step(
        self,
        h_valid: torch.Tensor,
        tgt_t: torch.Tensor,
        adv_t: torch.Tensor,
        old_lp_t: torch.Tensor | None,
        lr_head: float,
        seed: int,
        capture_grad: bool,
    ) -> tuple[torch.Tensor, float, float, torch.Tensor | None]:
        m_tok = h_valid.shape[0]
        vocab_size = self.lm_head.weight.shape[0]
        tile = self.cfg.vocab_tile
        c_cap = self.logit_softcap_val
        h_f32 = h_valid.float()

        run_max = torch.full((m_tok,), float("-inf"), device=self.device, dtype=torch.float32)
        run_sum = torch.zeros((m_tok,), device=self.device, dtype=torch.float32)
        tgt_logit = torch.zeros((m_tok,), device=self.device, dtype=torch.float32)

        for rs in range(0, vocab_size, tile):
            re = min(vocab_size, rs + tile)
            raw = h_f32 @ self.lm_head.weight[rs:re].float().T
            capped = torch.tanh(raw / c_cap) * c_cap if c_cap > 0.0 else raw

            in_tile = (tgt_t >= rs) & (tgt_t < re)
            if bool(in_tile.any()):
                rows = torch.nonzero(in_tile, as_tuple=False).squeeze(-1)
                cols = tgt_t[rows] - rs
                tgt_logit[rows] = capped[rows, cols]

            tile_max = capped.amax(dim=-1)
            new_max = torch.maximum(run_max, tile_max)
            run_sum = run_sum * torch.exp(run_max - new_max) + torch.exp(capped - new_max.unsqueeze(-1)).sum(dim=-1)
            run_max = new_max

        lse = run_max + torch.log(run_sum)
        cur_lp = tgt_logit - lse

        if old_lp_t is not None:
            log_ratio = (cur_lp - old_lp_t).clamp(-10.0, 10.0)
            ratio = torch.exp(log_ratio)
            gap_val = float((cur_lp - old_lp_t).abs().mean().item())
            eps_c = self.cfg.clip_eps
            unclipped = ratio * adv_t
            clipped = ratio.clamp(1.0 - eps_c, 1.0 + eps_c) * adv_t
            active_grad = (unclipped <= clipped).float()
            eff_weight = -(ratio * adv_t * active_grad) / float(m_tok)
            loss_val = float((-torch.minimum(unclipped, clipped).mean()).item())
        else:
            gap_val = 0.0
            eff_weight = -adv_t / float(m_tok)
            loss_val = float((-cur_lp * adv_t).mean().item())

        captured_lm_g = torch.zeros_like(self.lm_head.weight, dtype=torch.float32) if capture_grad else None

        def _d_raw_logits_tile(rs: int, re: int, raw_tile: torch.Tensor) -> torch.Tensor:
            if c_cap > 0.0:
                th = torch.tanh(raw_tile / c_cap)
                capped_tile = th * c_cap
                d_cap = 1.0 - th * th
            else:
                capped_tile = raw_tile
                d_cap = torch.ones_like(raw_tile)

            probs_tile = torch.exp(capped_tile - lse.unsqueeze(-1))
            d_capped = -eff_weight.unsqueeze(-1) * probs_tile
            in_tile = (tgt_t >= rs) & (tgt_t < re)
            if bool(in_tile.any()):
                rows = torch.nonzero(in_tile, as_tuple=False).squeeze(-1)
                cols = tgt_t[rows] - rs
                d_capped[rows, cols] += eff_weight[rows]

            d_raw = d_capped * d_cap
            if captured_lm_g is not None and lr_head == 0.0:
                captured_lm_g[rs:re] = d_raw.T @ h_f32
            return d_raw

        d_h_valid = tiled_lm_head_global_rms_step_bf16_(
            lm_head_weight=self.lm_head.weight,
            h_valid=h_valid,
            d_logits_fn=_d_raw_logits_tile,
            lr_step=lr_head,
            seed=seed,
            vocab_tile=tile,
        )
        return d_h_valid, loss_val, gap_val, captured_lm_g

    def _backward_single_visit(
        self,
        layer: nn.Module,
        h_in: torch.Tensor,
        b_in: torch.Tensor,
        d_h_out: torch.Tensor,
        d_b_out: torch.Tensor,
        rel_dist_2d: torch.Tensor,
        conv_mask: torch.Tensor | None,
        pos_ids: torch.Tensor,
        enable_qk: bool,
        capture_experts: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        h_leaf = h_in.detach().requires_grad_(True)
        has_blocks = b_in.shape[-2] > 0
        b_leaf = b_in.detach().requires_grad_(True) if has_blocks else b_in.detach()

        experts_mod = getattr(layer.mlp, "experts", None)
        if isinstance(experts_mod, TrainableQuantizedExperts):
            experts_mod.capture_expert_grads = capture_experts
        _set_layer_qk_bwd(layer, enable_qk)

        try:
            with torch.enable_grad():
                new_h = _call_decoder_layer_train(layer, h_leaf, b_leaf, rel_dist_2d, conv_mask, pos_ids)
                b_after = torch.cat([b_leaf, h_leaf.unsqueeze(-2)], dim=-2) if layer.is_block_boundary else b_leaf
                if b_after.shape[-2] > 0 and b_after.requires_grad:
                    torch.autograd.backward((new_h, b_after), (d_h_out, d_b_out))
                else:
                    torch.autograd.backward(new_h, d_h_out)
        finally:
            if isinstance(experts_mod, TrainableQuantizedExperts):
                experts_mod.capture_expert_grads = False
            _set_layer_qk_bwd(layer, True)

        d_h_prev = h_leaf.grad.detach()
        if has_blocks:
            d_b_prev = b_leaf.grad.detach() if b_leaf.grad is not None else torch.zeros_like(b_in)
        else:
            d_b_prev = b_in.new_zeros((b_in.shape[0], b_in.shape[1], 0, b_in.shape[3]))
        return d_h_prev, d_b_prev

    def _backward_loop_visit(
        self,
        tm: nn.Module,
        layer: nn.Module,
        loop_i: int,
        h_in: torch.Tensor,
        b_in: torch.Tensor,
        prev_b: torch.Tensor | None,
        prev_h: torch.Tensor | None,
        d_h_out: torch.Tensor,
        d_b_out: torch.Tensor,
        rel_dist_2d: torch.Tensor,
        conv_mask: torch.Tensor | None,
        pos_ids: torch.Tensor,
        enable_qk: bool,
        capture_experts: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        h_leaf = h_in.detach().requires_grad_(True)
        has_blocks = b_in.shape[-2] > 0
        b_leaf = b_in.detach().requires_grad_(True) if has_blocks else b_in.detach()

        experts_mod = getattr(layer.mlp, "experts", None)
        if isinstance(experts_mod, TrainableQuantizedExperts):
            experts_mod.capture_expert_grads = capture_experts
        _set_layer_qk_bwd(layer, enable_qk)

        try:
            with torch.enable_grad():
                msgs = (
                    tm.message_input(prev_b, prev_h, loop_i) if (prev_b is not None and prev_h is not None) else None
                )
                new_h = _call_decoder_layer_train(
                    layer, h_leaf, b_leaf, rel_dist_2d, conv_mask, pos_ids, messages=msgs
                )
                b_after = torch.cat([b_leaf, h_leaf.unsqueeze(-2)], dim=-2) if layer.is_block_boundary else b_leaf
                if b_after.shape[-2] > 0 and b_after.requires_grad:
                    torch.autograd.backward((new_h, b_after), (d_h_out, d_b_out))
                else:
                    torch.autograd.backward(new_h, d_h_out)
        finally:
            if isinstance(experts_mod, TrainableQuantizedExperts):
                experts_mod.capture_expert_grads = False
            _set_layer_qk_bwd(layer, True)

        d_h_prev = h_leaf.grad.detach()
        if has_blocks:
            d_b_prev = b_leaf.grad.detach() if b_leaf.grad is not None else torch.zeros_like(b_in)
        else:
            d_b_prev = b_in.new_zeros((b_in.shape[0], b_in.shape[1], 0, b_in.shape[3]))
        return d_h_prev, d_b_prev, None, None

    def _commit_or_stash_module(
        self,
        module: nn.Module,
        prefix: str,
        lr_step: float,
        seed: int,
        stash: dict[str, torch.Tensor],
        dry_run: bool,
    ) -> float:
        sq = 0.0
        for idx, (name, p) in enumerate(module.named_parameters()):
            if p.grad is None:
                continue
            g = p.grad.detach()
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                dist.all_reduce(g, op=dist.ReduceOp.AVG)
            sq += float(g.float().square().sum().item())
            if dry_run:
                stash[f"{prefix}.{name}"] = g.float().clone()
            elif lr_step != 0.0:
                stochastic_rms_step_bf16_(p.data, g, lr_step, seed + idx * 17)
            p.grad = None
        return sq

    def _commit_quantized_experts_only(
        self,
        experts_mod: TrainableQuantizedExperts,
        lr_base: float,
        seed: int,
    ) -> None:
        if not self.cfg.update_quantized_experts or lr_base == 0.0 or experts_mod.quant_format == "dense":
            experts_mod.clear_captured_grads()
            return
        mult = self.cfg.mxfp8_lr_mult if experts_mod.quant_format == "mxfp8" else self.cfg.nvfp4_lr_mult
        lr_exp = lr_base * self.cfg.expert_lr_mult * mult
        for idx, (which, data_attr, scale_attr, glob_attr) in enumerate(
            (("gate_up", "gu_data", "gu_scales", "gu_global"), ("down", "dn_data", "dn_scales", "dn_global"))
        ):
            if which not in experts_mod.captured_grads:
                continue
            g_exp = experts_mod.captured_grads[which]
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                dist.all_reduce(g_exp, op=dist.ReduceOp.AVG)
            if experts_mod.quant_format == "nvfp4":
                batched_sr_nvfp4_rms_step_(
                    getattr(experts_mod, data_attr),
                    getattr(experts_mod, scale_attr),
                    getattr(experts_mod, glob_attr),
                    g_exp,
                    lr_exp,
                    seed + idx * 31,
                )
            else:
                batched_sr_mxfp8_rms_step_(
                    getattr(experts_mod, data_attr),
                    getattr(experts_mod, scale_attr),
                    g_exp,
                    lr_exp,
                    seed + idx * 31,
                )
        experts_mod.clear_captured_grads()

    def _commit_layer_and_free(
        self,
        layer: nn.Module,
        layer_idx: int,
        lr_step: float,
        seed: int,
        stash: dict[str, torch.Tensor],
        dry_run: bool,
    ) -> float:
        sq = 0.0
        for idx, (name, p) in enumerate(layer.named_parameters()):
            if p.grad is None:
                continue
            if not self.cfg.update_router and "mlp.gate." in name and not dry_run:
                p.grad = None
                continue
            g = p.grad.detach()
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                dist.all_reduce(g, op=dist.ReduceOp.AVG)
            sq += float(g.float().square().sum().item())
            if dry_run:
                stash[f"model.layers.{layer_idx}.{name}"] = g.float().clone()
            elif lr_step != 0.0:
                lr_p = (
                    lr_step * self.cfg.expert_lr_mult if ("gate_up_proj" in name or "down_proj" in name) else lr_step
                )
                stochastic_rms_step_bf16_(p.data, g, lr_p, seed + idx * 19)
            p.grad = None

        experts_mod = getattr(layer.mlp, "experts", None)
        if isinstance(experts_mod, TrainableQuantizedExperts) and experts_mod.captured_grads:
            if dry_run:
                for which, g_exp in experts_mod.captured_grads.items():
                    proj_name = "gate_up_proj" if which == "gate_up" else "down_proj"
                    stash[f"model.layers.{layer_idx}.mlp.experts.{proj_name}"] = g_exp.float().clone()
                experts_mod.clear_captured_grads()
            else:
                self._commit_quantized_experts_only(experts_mod, lr_step, seed + 701)
        return sq


def load_inkling2_in_engine(
    model_path: str,
    device: torch.device | str = "cuda",
    dtype: torch.dtype = torch.bfloat16,
    cfg: Inkling2InEngineConfig | None = None,
    revision: str | None = None,
) -> Inkling2InEngineTrainer:
    """Load an Inkling 2 / Inkling-2-Mini checkpoint in its native ``NVFP4/MXFP8`` 17.64 GiB layout at ``EP=1``."""
    apply_inkling2_patches()
    source = resolve_model_source(model_path, revision, tag="in_engine")
    local_dir = source.local_dir
    hf_cfg = AutoConfig.from_pretrained(local_dir)
    model_type = getattr(hf_cfg, "model_type", "")
    model_cls = Inkling2LoopForConditionalGeneration if "loop" in model_type else Inkling2ForConditionalGeneration

    orig_apply_ep = ep_lazy_loader.apply_ep_layers
    ep_lazy_loader.apply_ep_layers = lambda m, *a, **k: m
    try:
        model = load_ep_model_lazy(
            local_dir,
            EPConfig(ep_size=1, stage_world_size=1, nvlink_domain_size=1, experts_fsdp_managed=False),
            hf_cfg,
            dtype=dtype,
            trust_remote_code=False,
            model_class=model_cls,
            frozen_quantized_experts=True,
        )
    finally:
        ep_lazy_loader.apply_ep_layers = orig_apply_ep

    target_dev = torch.device(device)
    model.to(target_dev)
    install_trainable_quantized_experts(model)
    model.eval()

    if target_dev.type == "cuda":
        text_m = _unwrap_text_model(model)
        banks = []
        for layer in text_m.layers:
            exp_m = layer.mlp.experts
            if isinstance(exp_m, TrainableQuantizedExperts) and exp_m.quant_format != "dense":
                banks.extend(exp_m.get_banks())
        if banks:
            warm_fused_dequant_kernels(banks)
        warm_grouped_mm_kernels(target_dev, dtype=dtype)
        warm_inkling2_glu_kernels(model, dtype=dtype)
        warm_inkling2_ops_kernels(model, dtype=dtype)
        warm_inkling2_flash_attn_kernels(
            head_dim=int(text_m.config.head_dim),
            n_rep=int(text_m.config.num_attention_heads) // int(text_m.config.num_key_value_heads),
            rel_ext=int(text_m.config.rel_extent),
        )
        warm_stochastic_rounding_kernels()

    try:
        tokenizer = AutoTokenizer.from_pretrained(local_dir)
    except Exception:
        tokenizer = None

    return Inkling2InEngineTrainer(model, tokenizer, cfg=cfg)


def install_trainable_quantized_experts(model: nn.Module) -> int:
    """Replace every ``Inkling2*Experts`` module on ``model`` with ``TrainableQuantizedExperts``."""
    slots = INKLING2.frozen_expert_slots
    replaced = 0
    text_model = _unwrap_text_model(model)
    for layer in text_model.layers:
        old_exp = layer.mlp.experts
        if isinstance(old_exp, TrainableQuantizedExperts):
            continue
        n_exp = int(old_exp.num_experts)
        h_dim = int(old_exp.hidden_dim)
        i_dim = int(old_exp.intermediate_dim)
        if slots[0].scale in old_exp._buffers:
            banks = build_frozen_banks(old_exp, slots, 0, n_exp, already_sharded=True)
            new_exp = TrainableQuantizedExperts(
                act_fn=old_exp.act_fn,
                num_experts=n_exp,
                hidden_dim=h_dim,
                intermediate_dim=i_dim,
                gate_up_bank=banks["gate_up_proj"],
                down_bank=banks["down_proj"],
            )
        else:
            new_exp = TrainableQuantizedExperts(
                act_fn=old_exp.act_fn,
                num_experts=n_exp,
                hidden_dim=h_dim,
                intermediate_dim=i_dim,
                dense_gate_up=old_exp.gate_up_proj,
                dense_down=old_exp.down_proj,
            )
        layer.mlp.experts = new_exp
        replaced += 1
    return replaced


def install_fast_inkling2_attention(text_model: nn.Module) -> None:
    """Bind batched 3D ``inkling2_flash_attn`` onto each layer's ``self_attn`` module instance."""
    for layer in text_model.layers:
        module = layer.self_attn
        if getattr(module, "_in_engine_fast_patched", False):
            continue

        def _build_patched_forward(attn_mod: nn.Module):
            def _fast_attn_forward(
                hidden_states: torch.Tensor,
                *args: Any,
                **kwargs: Any,
            ) -> tuple[torch.Tensor, None]:
                if attn_mod.__class__.__name__.endswith("FullAttention"):
                    key_h = args[0] if len(args) > 0 else kwargs["key_hidden_states"]
                    val_h = args[1] if len(args) > 1 else kwargs["value_hidden_states"]
                    conv_mask = kwargs.get("conv_mask")
                else:
                    key_h = kwargs.get("key_hidden_states")
                    val_h = kwargs.get("value_hidden_states")
                    key_h = hidden_states if key_h is None else key_h
                    val_h = hidden_states if val_h is None else val_h
                    conv_mask = args[2] if len(args) > 2 else kwargs.get("conv_mask")

                pos_ids = kwargs["position_ids"]
                input_shape = hidden_states.shape[:-1]
                q = attn_mod.q_proj(hidden_states, pos_ids).to(hidden_states.dtype)
                k = attn_mod.k_proj(key_h, cache=None, conv_mask=conv_mask, position_ids=pos_ids).to(
                    hidden_states.dtype
                )
                v = attn_mod.v_proj(val_h, cache=None, conv_mask=conv_mask, position_ids=pos_ids).to(
                    hidden_states.dtype
                )
                rel_logits = compute_compact_rel_logits(attn_mod.relative_position_bias, hidden_states, pos_ids)
                sinks = attn_mod.sink_proj(hidden_states).transpose(1, 2)
                enable_qk = getattr(attn_mod, "_enable_qk_bwd", True)

                attn_out = inkling2_flash_attn(
                    q,
                    k,
                    v,
                    rel_logits,
                    sinks,
                    scaling=attn_mod.scaling,
                    sliding_window=attn_mod.sliding_window,
                    enable_qk_bwd=enable_qk,
                )
                attn_out = attn_out.transpose(1, 2).reshape(*input_shape, -1).contiguous()
                return attn_mod.o_proj(attn_out, hidden_states), None

            return _fast_attn_forward

        module.forward = _build_patched_forward(module)
        module._enable_qk_bwd = True
        module._in_engine_fast_patched = True


# --- internal ---


def _quantize_kv_fp8_per_token(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-(batch, head, token) E4M3 quantization returning ``(x_fp8 [B, H, Q, D], scale_fp16 [B, H, Q])``."""
    amax = x.float().abs().amax(dim=-1)
    scale_f32 = (amax / 448.0).clamp(min=1e-6, max=65504.0)
    scale_fp16 = scale_f32.to(torch.float16)
    inv_scale = (1.0 / scale_fp16.float()).unsqueeze(-1)
    q = (x.float() * inv_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q, scale_fp16


class _SingleRowCacheView:
    def __init__(self, parent: StaticInkling2Cache, row_idx: int) -> None:
        self._p = parent
        self._b = row_idx
        self.read_only_draft = parent.read_only_draft
        self.bidirectional_tail = parent.bidirectional_tail

    @property
    def seqlens(self) -> torch.Tensor:
        return self._p.seqlens[self._b : self._b + 1]

    def write_and_gather_conv_window(
        self, slot_idx: int, conv_idx: int, x_bct: torch.Tensor, kernel_size: int
    ) -> torch.Tensor:
        b = self._b
        ring = (
            self._p.kv_conv_ring[slot_idx, conv_idx, b : b + 1]
            if conv_idx < 2
            else self._p.res_conv_ring[slot_idx, conv_idx - 2, b : b + 1]
        )
        ring_sz = self._p.conv_ring_size
        channels = x_bct.shape[1]
        q_len = x_bct.shape[2]
        pad_len = kernel_size - 1
        starts = self._p.seqlens[b : b + 1].to(torch.long)

        if pad_len > 0:
            lags = torch.arange(-pad_len, 0, device=x_bct.device, dtype=torch.long).unsqueeze(0)
            src_pos = starts.unsqueeze(1) + lags
            valid = (src_pos >= 0).unsqueeze(1).to(x_bct.dtype)
            ring_idx = (src_pos.clamp_min(0) % ring_sz).unsqueeze(1).expand(1, channels, pad_len)
            hist = ring.gather(2, ring_idx) * valid
            ctx = torch.cat([hist, x_bct], dim=2)
        else:
            ctx = x_bct

        if not self.read_only_draft and q_len > 0:
            tail_q = min(q_len, ring_sz)
            w_offs = (
                starts.unsqueeze(1)
                + torch.arange(q_len - tail_q, q_len, device=x_bct.device, dtype=torch.long).unsqueeze(0)
            ) % ring_sz
            ring.scatter_(2, w_offs.unsqueeze(1).expand(1, channels, tail_q), x_bct[:, :, -tail_q:])
        return ctx

    def write_kv(
        self, slot_idx: int, k_new: torch.Tensor, v_new: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, torch.Tensor | None, torch.Tensor | None]:
        b = self._b
        _, h_kv, q_len, dh = k_new.shape
        starts = self._p.seqlens[b : b + 1].to(torch.long)
        total_lens = self._p.seqlens[b : b + 1] + q_len
        cap = self._p.slot_capacities[slot_idx]
        is_swa = self._p.slot_is_sliding[slot_idx]
        k_buf = self._p.k_cache[slot_idx][b : b + 1]
        v_buf = self._p.v_cache[slot_idx][b : b + 1]

        if is_swa:
            if q_len > cap:
                pos = (
                    starts.unsqueeze(1)
                    + torch.arange(q_len - cap, q_len, device=k_new.device, dtype=torch.long).unsqueeze(0)
                ) % cap
                idx_4d = pos.unsqueeze(1).unsqueeze(-1).expand(1, h_kv, cap, dh)
                if not self.read_only_draft:
                    k_buf.scatter_(2, idx_4d, k_new[:, :, -cap:, :].to(self._p.dtype))
                    v_buf.scatter_(2, idx_4d, v_new[:, :, -cap:, :].to(self._p.dtype))
                return k_new.to(self._p.dtype), v_new.to(self._p.dtype), total_lens, 0, None, None

            pos = (starts.unsqueeze(1) + torch.arange(q_len, device=k_new.device, dtype=torch.long).unsqueeze(0)) % cap
            idx_4d = pos.unsqueeze(1).unsqueeze(-1).expand(1, h_kv, q_len, dh)
            k_buf.scatter_(2, idx_4d, k_new.to(self._p.dtype))
            v_buf.scatter_(2, idx_4d, v_new.to(self._p.dtype))
            return k_buf, v_buf, total_lens, cap, None, None

        pos = (starts.unsqueeze(1) + torch.arange(q_len, device=k_new.device, dtype=torch.long).unsqueeze(0)).clamp(
            0, cap - 1
        )
        idx_4d = pos.unsqueeze(1).unsqueeze(-1).expand(1, h_kv, q_len, dh)
        if self._p.use_fp8_full_kv:
            ks_slot = self._p.k_scales[slot_idx]
            vs_slot = self._p.v_scales[slot_idx]
            assert ks_slot is not None and vs_slot is not None
            ks_buf = ks_slot[b : b + 1]
            vs_buf = vs_slot[b : b + 1]
            k_fp8, k_sc = _quantize_kv_fp8_per_token(k_new)
            v_fp8, v_sc = _quantize_kv_fp8_per_token(v_new)
            k_buf.view(torch.uint8).scatter_(2, idx_4d, k_fp8.view(torch.uint8))
            v_buf.view(torch.uint8).scatter_(2, idx_4d, v_fp8.view(torch.uint8))
            idx_3d = pos.unsqueeze(1).expand(1, h_kv, q_len)
            ks_buf.scatter_(2, idx_3d, k_sc)
            vs_buf.scatter_(2, idx_3d, v_sc)
            return k_buf, v_buf, total_lens, 0, ks_buf, vs_buf

        k_buf.scatter_(2, idx_4d, k_new.to(self._p.dtype))
        v_buf.scatter_(2, idx_4d, v_new.to(self._p.dtype))
        return k_buf, v_buf, total_lens, 0, None, None


def _unwrap_text_model(model: nn.Module) -> nn.Module:
    if hasattr(model, "model") and hasattr(model.model, "language_model"):
        return model.model.language_model
    if hasattr(model, "language_model"):
        return model.language_model
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model
    if hasattr(model, "layers"):
        return model
    raise ValueError(f"Cannot locate Inkling2 text model inside {type(model).__name__}")


def _unwrap_lm_head(model: nn.Module) -> nn.Linear:
    if hasattr(model, "lm_head"):
        return model.lm_head
    raise ValueError(f"Cannot locate lm_head on {type(model).__name__}")


def _set_layer_qk_bwd(layer: nn.Module, enabled: bool) -> None:
    layer.self_attn._enable_qk_bwd = enabled


def _call_decoder_layer_train(
    layer: nn.Module,
    hidden: torch.Tensor,
    block_states: torch.Tensor,
    rel_dist_2d: torch.Tensor,
    conv_mask: torch.Tensor | None,
    pos_ids: torch.Tensor,
    messages: torch.Tensor | None = None,
) -> torch.Tensor:
    if messages is not None:
        return layer(
            hidden,
            block_states,
            messages,
            attention_mask=None,
            relative_distance=rel_dist_2d,
            conv_mask=conv_mask,
            cache=None,
            position_ids=pos_ids,
        )
    return layer(
        hidden,
        block_states,
        attention_mask=None,
        relative_distance=rel_dist_2d,
        conv_mask=conv_mask,
        cache=None,
        position_ids=pos_ids,
    )


def _forward_short_conv_cached(
    conv_mod: nn.Module,
    hidden_states: torch.Tensor,
    dynamic_input: torch.Tensor | None,
    cache: StaticInkling2Cache | _SingleRowCacheView,
    slot_idx: int,
) -> torch.Tensor:
    in_dtype = hidden_states.dtype
    k_sz = int(conv_mod.conv_kernel_size)
    c_idx = int(conv_mod.conv_idx)
    h_f32 = hidden_states.float()
    residual = h_f32

    if hasattr(conv_mod, "weight_proj"):
        assert dynamic_input is not None
        bsz, q_len, c_dim = h_f32.shape
        dyn_w = conv_mod.weight_proj(dynamic_input).float().view(bsz, q_len, conv_mod.num_heads, 1, k_sz)
        weights = conv_mod.static_weight.float().T.view(conv_mod.num_heads, -1, k_sz) + dyn_w
        ctx = cache.write_and_gather_conv_window(slot_idx, c_idx, h_f32.transpose(1, 2), k_sz)
        windows = ctx.unfold(-1, k_sz, 1).flip(-1).transpose(1, 2).reshape(bsz, q_len, conv_mod.num_heads, -1, k_sz)
        out = (windows * weights).sum(-1).reshape(bsz, q_len, c_dim)
        return ((out + residual) / math.sqrt(2 * k_sz + 1)).to(in_dtype)

    ctx = cache.write_and_gather_conv_window(slot_idx, c_idx, h_f32.transpose(1, 2), k_sz)
    w_conv = conv_mod.conv1d.weight.float()
    out = F.conv1d(ctx, w_conv, bias=None, padding=0, groups=h_f32.shape[-1]).transpose(1, 2)
    return ((out + residual) / math.sqrt(k_sz + 1)).to(in_dtype)


def _forward_layer_cached(
    layer: nn.Module,
    hidden_states: torch.Tensor,
    block_states: torch.Tensor,
    cache: StaticInkling2Cache | _SingleRowCacheView,
    pos_ids: torch.Tensor,
    cache_offset: int = 0,
    messages: torch.Tensor | None = None,
) -> torch.Tensor:
    dtype = hidden_states.dtype
    block_res = hidden_states
    attn = layer.self_attn
    slot_idx = int(attn.layer_idx) + int(cache_offset)
    is_full = layer.attention_type == "full_attention"

    if is_full:
        if layer.attention_input is None:
            q_h = k_h = v_h = hidden_states
        else:
            q_h, k_h, v_h = layer.attention_input(block_states, hidden_states)
        if messages is not None:
            qm, km, vm, mm = messages.unbind(-2)
            q_h = layer.q_message_gate(q_h, qm)
            k_h = layer.k_message_gate(k_h, km)
            v_h = layer.v_message_gate(v_h, vm)
        else:
            mm = None
        q_in = layer.q_input_layernorm(q_h).to(dtype)
        k_in = layer.k_input_layernorm(k_h).to(dtype)
        v_in = layer.v_input_layernorm(v_h).to(dtype)
    else:
        h_a = (
            layer.attention_input(block_states, hidden_states)[0]
            if layer.attention_input is not None
            else hidden_states
        )
        if messages is not None:
            qm, km, vm, mm = messages.unbind(-2)
            q_in = layer.input_layernorm(layer.q_message_gate(h_a, qm)).to(dtype)
            k_in = layer.input_layernorm(layer.k_message_gate(h_a, km)).to(dtype)
            v_in = layer.input_layernorm(layer.v_message_gate(h_a, vm)).to(dtype)
        else:
            mm = None
            q_in = k_in = v_in = layer.input_layernorm(h_a).to(dtype)

    q_states = attn.q_proj(q_in, pos_ids).to(dtype)
    k_lin = attn.k_proj.linear(k_in)
    k_conv = _forward_short_conv_cached(attn.k_proj.sconv, k_lin, k_in, cache, slot_idx)
    k_new = attn.k_proj.norm(k_conv.view(*k_conv.shape[:-1], -1, attn.head_dim)).transpose(1, 2).to(dtype)

    v_lin = attn.v_proj.linear(v_in)
    v_conv = _forward_short_conv_cached(attn.v_proj.sconv, v_lin, v_in, cache, slot_idx)
    v_new = attn.v_proj.norm(v_conv.view(*v_conv.shape[:-1], -1, attn.head_dim)).transpose(1, 2).to(dtype)

    k_buf, v_buf, total_lens, ring_cap_used, k_scale_buf, v_scale_buf = cache.write_kv(slot_idx, k_new, v_new)
    rel_logits = compute_compact_rel_logits(attn.relative_position_bias, q_in, pos_ids)
    sinks = attn.sink_proj(q_in).transpose(1, 2)

    attn_out = inkling2_kv_decode_attn(
        q_states,
        k_buf,
        v_buf,
        rel_logits,
        sinks,
        cache_seqlens=total_lens,
        scaling=attn.scaling,
        sliding_window=attn.sliding_window,
        bidirectional_tail=cache.bidirectional_tail,
        ring_cap=ring_cap_used,
        k_scale=k_scale_buf,
        v_scale=v_scale_buf,
    )
    attn_flat = attn_out.transpose(1, 2).reshape(*q_in.shape[:-1], -1).contiguous()
    attn_proj = attn.o_proj(attn_flat, q_in)
    post_attn = _forward_short_conv_cached(layer.post_attention_convolution, attn_proj, None, cache, slot_idx)

    res = h_mid = post_attn.float()
    if layer.is_block_boundary:
        block_states = torch.cat([block_states, block_res.unsqueeze(-2)], dim=-2)
    else:
        res = h_mid = block_res.float() + h_mid

    mlp_h = layer.mlp_input(block_states, h_mid)[0]
    if mm is not None:
        mlp_h = layer.mlp_message_gate(mlp_h, mm)
    mlp_out = layer.mlp(layer.post_attention_layernorm(mlp_h).to(dtype))
    post_mlp = _forward_short_conv_cached(layer.post_mlp_convolution, mlp_out, None, cache, slot_idx)
    return (res + post_mlp.float()).to(dtype)


def _sample_from_logits(
    logits_2d: torch.Tensor,
    temperature: float,
    rng: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    if temperature <= 1e-6:
        lps = F.log_softmax(logits_2d, dim=-1)
        ids = logits_2d.argmax(dim=-1)
        picked = lps.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
        return ids, picked
    scaled = logits_2d / float(temperature)
    lps = F.log_softmax(scaled, dim=-1)
    probs = torch.exp(lps)
    ids = torch.multinomial(probs, num_samples=1, generator=rng).squeeze(-1)
    picked = lps.gather(-1, ids.unsqueeze(-1)).squeeze(-1)
    return ids, picked


def _can_use_cuda_grouped_mm(a: torch.Tensor, b_col: torch.Tensor) -> bool:
    return (
        hasattr(F, "grouped_mm")
        and a.is_cuda
        and a.dtype == torch.bfloat16
        and b_col.dtype == torch.bfloat16
        and (a.shape[-1] * a.element_size()) % 16 == 0
        and (b_col.shape[-1] * b_col.element_size()) % 16 == 0
    )


def _active_offs_for_bank(mat_a: torch.Tensor, offs: torch.Tensor) -> torch.Tensor | None:
    if mat_a.is_cuda and sm120_triton_grouped_mm() and torch.cuda.get_device_capability(mat_a.device)[0] >= 12:
        return offs
    return None


def _grouped_mm_dispatch(
    mat_a: torch.Tensor,
    mat_b_col: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    if mat_a.shape[0] == 0:
        return mat_a.new_zeros((0, mat_b_col.shape[2]))
    if _can_use_cuda_grouped_mm(mat_a, mat_b_col):
        try:
            return fast_grouped_mm(mat_a.contiguous(), mat_b_col, offs=offs)
        except RuntimeError as exc:
            logger.debug("Grouped MM fast path unavailable (%s); falling back to per-expert matmul.", exc)
    out = mat_a.new_empty((mat_a.shape[0], mat_b_col.shape[2]))
    offs_cpu = offs.tolist()
    start = 0
    for e_idx, end in enumerate(offs_cpu):
        if end > start:
            out[start:end] = mat_a[start:end].float() @ mat_b_col[e_idx].float()
        start = end
    return out


def _grouped_mm_bwd_dispatch(
    mat_a: torch.Tensor,
    mat_b_col: torch.Tensor,
    grad_out: torch.Tensor,
    offs: torch.Tensor,
    needs_a: bool,
    needs_b: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    grad_c = grad_out.contiguous()
    if _can_use_cuda_grouped_mm(grad_c, mat_b_col.transpose(-2, -1)):
        try:
            ga = fast_grouped_mm(grad_c, mat_b_col.transpose(-2, -1), offs=offs) if needs_a else None
            gb = fast_grouped_mm(mat_a.contiguous().transpose(-2, -1), grad_c, offs=offs) if needs_b else None
            return ga, gb
        except RuntimeError as exc:
            logger.debug("Grouped MM fast path unavailable (%s); falling back to per-expert matmul.", exc)
    ga = grad_c.new_empty((grad_c.shape[0], mat_b_col.shape[1]), dtype=mat_a.dtype) if needs_a else None
    gb = (
        torch.zeros(
            (mat_b_col.shape[0], mat_b_col.shape[1], mat_b_col.shape[2]), device=mat_a.device, dtype=torch.float32
        )
        if needs_b
        else None
    )
    offs_cpu = offs.tolist()
    start = 0
    for e_idx, end in enumerate(offs_cpu):
        if end > start:
            go_e = grad_c[start:end].float()
            if ga is not None:
                ga[start:end] = (go_e @ mat_b_col[e_idx].float().T).to(mat_a.dtype)
            if gb is not None:
                gb[e_idx] = mat_a[start:end].float().T @ go_e
        start = end
    return ga, (None if gb is None else gb.to(mat_b_col.dtype))


class _DenseGroupedLinearFn(Function):
    @staticmethod
    def forward(ctx: Any, x_perm: torch.Tensor, weight_enk: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
        w_ekn = weight_enk.transpose(1, 2)
        ctx.save_for_backward(x_perm, w_ekn, offs)
        return _grouped_mm_dispatch(x_perm, w_ekn, offs)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        x_perm, w_ekn, offs = ctx.saved_tensors
        ga, gb_ekn = _grouped_mm_bwd_dispatch(
            x_perm, w_ekn, grad_out, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        gb_enk = None if gb_ekn is None else gb_ekn.transpose(1, 2).contiguous()
        return ga, gb_enk, None


def _grouped_linear(x_perm: torch.Tensor, weight_enk: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    return _DenseGroupedLinearFn.apply(x_perm, weight_enk, offs)


class _QuantizedBankGroupedLinearFn(Function):
    @staticmethod
    def forward(
        ctx: Any,
        x_perm: torch.Tensor,
        offs: torch.Tensor,
        bank: FrozenExpertBank,
        grad_sink: dict[str, torch.Tensor] | None,
        sink_key: str,
    ) -> torch.Tensor:
        ctx.bank = bank
        ctx.grad_sink = grad_sink
        ctx.sink_key = sink_key
        if grad_sink is not None:
            ctx.save_for_backward(x_perm, offs)
        else:
            ctx.save_for_backward(offs)
        if (
            fused_lowp_grouped_mm()
            and x_perm.is_cuda
            and x_perm.dtype == torch.bfloat16
            and x_perm.shape[0] <= fused_lowp_max_routed_tokens()
            and supports_fused_lowp_grouped_mm(bank.data, bank.in_features, bank.out_features)
        ):
            return fused_lowp_grouped_mm_fwd(
                x_perm, bank.data, bank.scales, bank.global_scale, bank.quant_format, offs.to(torch.int32)
            )
        active_offs = _active_offs_for_bank(x_perm, offs)
        w_ekn = bank.dequantize_linear(active_offs=active_offs).to(x_perm.dtype).transpose(1, 2)
        return _grouped_mm_dispatch(x_perm, w_ekn, offs)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        if ctx.grad_sink is not None:
            x_perm, offs = ctx.saved_tensors
            active_offs = _active_offs_for_bank(grad_out, offs)
            w_ekn = ctx.bank.dequantize_linear(active_offs=active_offs).to(grad_out.dtype).transpose(1, 2)
            ga, gb_ekn = _grouped_mm_bwd_dispatch(
                x_perm, w_ekn, grad_out.to(w_ekn.dtype), offs, ctx.needs_input_grad[0], True
            )
            if gb_ekn is not None:
                gb_enk = gb_ekn.transpose(1, 2).contiguous()
                if ctx.sink_key in ctx.grad_sink:
                    ctx.grad_sink[ctx.sink_key].add_(gb_enk)
                else:
                    ctx.grad_sink[ctx.sink_key] = gb_enk
            return ga, None, None, None, None

        (offs,) = ctx.saved_tensors
        if (
            ctx.needs_input_grad[0]
            and fused_lowp_grouped_mm()
            and grad_out.is_cuda
            and grad_out.dtype == torch.bfloat16
            and grad_out.shape[0] <= fused_lowp_max_routed_tokens()
            and supports_fused_lowp_grouped_mm(ctx.bank.data, ctx.bank.in_features, ctx.bank.out_features)
        ):
            ga = fused_lowp_grouped_mm_bwd_dx(
                grad_out,
                ctx.bank.data,
                ctx.bank.scales,
                ctx.bank.global_scale,
                ctx.bank.quant_format,
                offs.to(torch.int32),
            )
            return ga, None, None, None, None
        active_offs = _active_offs_for_bank(grad_out, offs)
        w_ekn = ctx.bank.dequantize_linear(active_offs=active_offs).to(grad_out.dtype).transpose(1, 2)
        ga, _ = _grouped_mm_bwd_dispatch(
            grad_out, w_ekn, grad_out.to(w_ekn.dtype), offs, ctx.needs_input_grad[0], False
        )
        return ga, None, None, None, None
