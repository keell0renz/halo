"""VRAM-adaptive zero-recompute 48-visit exact LoRA spine for Inkling-2-Mini (``Inkling2LoopTextModel``).
Caches sufficient MoE + FlashAttention statistics under a live free-HBM budget and switches to compact visit
checkpointing once token volume exceeds the activation headroom threshold, preserving exact attention-LoRA gradients."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import fused_lowp_max_routed_tokens, inkling2_exact_loop_spine, inkling2_fused_glu
from halo.kernels.fused_glu import GluCombine, glu_backward
from halo.kernels.grouped_mm import fast_grouped_mm, grouped_mm_grads
from halo.kernels.histogram import sync_free_bincount
from halo.kernels.inkling2_flash_attention import (
    inkling2_flash_attn,
    inkling2_flash_attn_cached_fwd,
    inkling2_flash_attn_fwd_with_lse,
)
from halo.kernels.inkling2_ops import (
    inkling2_attn_residual,
    inkling2_short_conv_k4,
    inkling2_short_conv_k4_bwd_dx,
)
from halo.kernels.lowp.frozen_bank import (
    evict_frozen_bank_caches,
    frozen_bank_mm_bwd_dx,
    frozen_bank_mm_fwd,
    is_loop_bank_cached,
)
from halo.kernels.moe_permute import build_inv_map, gather_reduce_rows, weighted_unpermute_bwd
from halo.kernels.moe_route_sort import sort_routing_by_expert
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, doc_window_bounds
from halo.models.moe.family_specs import INKLING2, INKLING2_LOOP

# High-token-count batches switch to Regime B (evict BF16 bank cache + compact visit checkpointing) for bounded HBM.
_REGIME_B_MIN_TOKENS = 16384
# Visit-47 MoE backward prunes zero-cotangent tokens when at least 15% of rows are exact zero.
_PRUNE_MAX_ACTIVE_FRACTION = 0.85


def _is_ep_inkling2_moe(mlp: nn.Module) -> bool:
    return getattr(mlp, "FAMILY", None) in (INKLING2, INKLING2_LOOP) and hasattr(mlp, "ep_size")


def can_use_exact_lora_spine(
    text_model: nn.Module,
    cache: Any,
    use_cache: bool | None,
    kwargs: dict[str, Any],
) -> bool:
    """Return True when ``text_model`` is an Inkling2LoopTextModel running attention-only LoRA under gradient
    checkpointing with no hooks that require per-layer standard forward replay."""
    if (
        not inkling2_exact_loop_spine()
        or not inkling2_fused_glu()
        or cache is not None
        or use_cache
        or not text_model.training
        or not torch.is_grad_enabled()
        or kwargs.get("output_hidden_states")
        or kwargs.get("output_attentions")
        or kwargs.get("output_router_logits")
    ):
        return False

    cfg = getattr(text_model, "config", None)
    if cfg is None or getattr(cfg, "_attn_implementation", None) != INKLING2_RELATIVE_FLEX:
        return False
    if not any(getattr(layer, "gradient_checkpointing", False) for layer in text_model.layers):
        return False
    if (
        text_model.final_input._forward_hooks
        or text_model.final_input._forward_pre_hooks
        or text_model.message_input._forward_hooks
        or text_model.message_input._forward_pre_hooks
    ):
        return False

    # Verify all trainable parameters inside text_model belong strictly to layer.self_attn.{q,k,v,rpb,o}_proj
    # and no module carries FSDP2 DTensor shards or forward hooks that would be skipped.
    attn_param_ids: set[int] = set()
    for layer in text_model.layers:
        if (
            layer._forward_hooks
            or layer._forward_pre_hooks
            or layer.self_attn._forward_hooks
            or layer.self_attn._forward_pre_hooks
            or layer.mlp._forward_hooks
            or layer.mlp._forward_pre_hooks
            or layer.mlp.gate._forward_hooks
            or layer.mlp.gate._forward_pre_hooks
        ):
            return False
        if hasattr(layer.mlp.gate.weight, "_local_tensor"):
            return False
        if _is_ep_inkling2_moe(layer.mlp) and (
            layer.mlp.ep_size != 1
            or (
                getattr(layer.mlp, "_expert_adapters_enabled", False)
                and bool(getattr(layer.mlp, "_expert_lora_attrs", ()))
            )
        ):
            return False
        if layer.post_attention_convolution.conv_kernel_size != 4 or layer.post_mlp_convolution.conv_kernel_size != 4:
            return False
        for proj_name in ("q_proj", "k_proj", "v_proj", "relative_position_bias", "o_proj"):
            proj_mod = getattr(layer.self_attn, proj_name, None)
            if proj_mod is not None:
                for p in proj_mod.parameters():
                    if p.requires_grad:
                        attn_param_ids.add(id(p))

    if not attn_param_ids:
        return False

    return all(not (p.requires_grad and id(p) not in attn_param_ids) for p in text_model.parameters())


def run_exact_lora_spine(
    text_model: nn.Module,
    inputs_embeds: torch.Tensor,  # [B, L, D]
    attention_mask: torch.Tensor | dict[str, torch.Tensor | None] | None,
    position_ids: torch.Tensor,  # [1, L] or [B, L]
    conv_mask: torch.Tensor | None,  # [B, L] or None
    doc_positions: torch.Tensor | None,  # [L] when B == 1 packed row with restarts, else None
) -> torch.Tensor:
    """Execute Inkling-2-Mini's 48-visit forward + custom exact zero-recompute LoRA backward."""
    trainable_params: list[torch.Tensor] = []
    param_to_idx: dict[int, int] = {}
    layer_param_indices: list[tuple[int, ...]] = []

    for layer in text_model.layers:
        idxs: list[int] = []
        for p in layer.self_attn.parameters():
            if p.requires_grad:
                pid = id(p)
                idx = param_to_idx.get(pid)
                if idx is None:
                    idx = len(trainable_params)
                    param_to_idx[pid] = idx
                    trainable_params.append(p)
                idxs.append(idx)
        layer_param_indices.append(tuple(idxs))

    attn_pad_mask = attention_mask["full_attention"] if isinstance(attention_mask, dict) else attention_mask
    if attn_pad_mask is not None and attn_pad_mask.dim() != 2:
        attn_pad_mask = None

    return _Inkling2ExactLoRASpineFn.apply(
        inputs_embeds,
        text_model,
        attn_pad_mask,
        position_ids,
        conv_mask,
        doc_positions,
        tuple(layer_param_indices),
        *trainable_params,
    )


# --- internal ---


@dataclass
class _MoECache:
    gate_up: torch.Tensor  # [N*top_k, 2I]
    expert_out: torch.Tensor | None  # [N*top_k, D] (None in Tier 1)
    sorted_tok_idx: torch.Tensor  # [N*top_k] int64
    sorted_wts: torch.Tensor  # [N*top_k] float32
    sorted_eids: torch.Tensor  # [N*top_k] int64
    offs: torch.Tensor  # [E] int32
    inv_map: torch.Tensor  # [N, top_k] int64
    topk_indices: torch.Tensor  # [N, top_k] int64


@dataclass
class _VisitRecord:
    layer_idx: int
    pass_idx: int  # -1 for pre/post loop, 0..num_passes-1 for loop passes
    loop_i: int  # -1 for pre/post loop, 0..num_loop_layers-1 for loop passes
    h_in: torch.Tensor  # [B, L, D]
    b_in: torch.Tensor  # zero-copy view [B, L, K_in, D] of pass boundary buffer
    b_mlp: torch.Tensor  # zero-copy view [B, L, K_mlp, D] of pass boundary buffer
    h_post_attn: torch.Tensor | None  # [B, L, D] (saved for Tier >= 0.5)
    attn_out: torch.Tensor | None  # [B, L, Hq, Dh] (saved for Tier >= 0.5)
    lse: torch.Tensor | None  # [B, Hq, L] float32 (saved for Tier >= 0.5)
    moe: _MoECache | None  # saved for Tier 2 (full) or Tier 1 (gate_up only)


def _available_vram_bytes(device: torch.device) -> int:
    if device.type != "cuda":
        return 1 << 60
    free_driver, _ = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    allocated = torch.cuda.memory_allocated(device)
    return int(free_driver + max(0, reserved - allocated))


def _pending_loop_bank_bytes(text_model: nn.Module, n_tok: int, dtype: torch.dtype) -> int:
    """Estimate BF16 loop-bank cache bytes that will still be allocated during step 1's loop pass 1."""
    if n_tok >= _REGIME_B_MIN_TOKENS:
        return 0
    cfg = text_model.config
    top_k = int(getattr(cfg, "num_experts_per_tok", 8))
    if n_tok * top_k <= fused_lowp_max_routed_tokens():
        return 0
    loop_start = int(cfg.loop_layer_index_start)
    loop_end = int(cfg.loop_layer_index_end)
    pending = 0
    elem_bytes = torch.empty((), dtype=dtype).element_size()
    for l_idx in range(loop_start, loop_end):
        mlp = text_model.layers[l_idx].mlp
        if _is_ep_inkling2_moe(mlp) and mlp.has_frozen_banks:
            for bank in mlp.frozen_expert_banks():
                if not is_loop_bank_cached(bank, dtype):
                    pending += bank.num_experts * bank.out_features * bank.in_features * elem_bytes
    return pending


def _vram_reserves(device: torch.device) -> tuple[int, int, int]:
    """(tier2_reserve, tier1_reserve, attn_reserve) in bytes, scaled for GPU VRAM capacity."""
    if device.type != "cuda":
        return 0, 0, 0
    total = int(torch.cuda.get_device_properties(device).total_memory)
    tier2 = min(13 * (1024**3), int(0.15 * total))
    tier1 = min(9 * (1024**3), int(0.10 * total))
    attn = min(6 * (1024**3), int(0.07 * total))
    return tier2, tier1, attn


def _is_full_layer(layer: nn.Module) -> bool:
    return getattr(layer, "attention_type", "") == "full_attention"


def _can_use_fast_moe_cache(mlp: nn.Module) -> bool:
    return (
        _is_ep_inkling2_moe(mlp)
        and mlp._use_grouped_mm
        and mlp.ep_size == 1
        and mlp._stores_fused_glu
        and not (getattr(mlp, "_expert_adapters_enabled", False) and bool(getattr(mlp, "_expert_lora_attrs", ())))
    )


def _moe_proj_fwd(
    mlp: Any,
    x: torch.Tensor,
    weight_attr: str,
    offs: torch.Tensor,
    out_dtype: torch.dtype,
    *,
    allow_cache: bool,
    record_recompute: bool = False,
) -> torch.Tensor:
    x_d = x.to(out_dtype)
    if mlp.has_frozen_banks:
        return frozen_bank_mm_fwd(
            x_d, mlp.build_frozen_bank(weight_attr), offs, allow_cache=allow_cache, record_recompute=record_recompute
        )
    w = getattr(mlp, weight_attr).to(out_dtype)
    return fast_grouped_mm(x_d, w, offs=offs)


def _moe_proj_bwd_dx(
    mlp: Any,
    grad_out: torch.Tensor,
    weight_attr: str,
    offs: torch.Tensor,
) -> torch.Tensor:
    if mlp.has_frozen_banks:
        return frozen_bank_mm_bwd_dx(grad_out, mlp.build_frozen_bank(weight_attr), offs)
    w = getattr(mlp, weight_attr).to(grad_out.dtype)
    grad_a, _ = grouped_mm_grads(None, w, grad_out, offs, needs_a=True, needs_b=False)
    assert grad_a is not None
    return grad_a


def _swiglu_bwd_packed(mlp: Any, gate_up: torch.Tensor, d_act: torch.Tensor) -> torch.Tensor:
    combine = mlp._fused_glu_mul
    if gate_up.is_cuda and isinstance(combine, GluCombine) and combine._is_enabled():
        width = gate_up.shape[-1] // 2
        d_gu = torch.empty_like(gate_up)
        glu_backward(
            gate_up[:, :width],
            gate_up[:, width:],
            d_act,
            d_gu[:, :width],
            d_gu[:, width:],
            combine,
        )
        return d_gu
    with torch.enable_grad():
        gu_leaf = gate_up.detach().requires_grad_(True)
        out = mlp._glu_combine_packed(gu_leaf)
        (d_gu,) = torch.autograd.grad(out, (gu_leaf,), d_act)
    return d_gu


def _router_bwd_dx(
    mlp: Any,
    mlp_in_flat: torch.Tensor,  # [N, D]
    sorted_wts: torch.Tensor,  # [N_sorted] float32
    sorted_eids: torch.Tensor,  # [N_sorted] int64
    d_sorted_wts: torch.Tensor,  # [N_sorted] float32
    inv_map: torch.Tensor,  # [N, top_k] int64
) -> torch.Tensor:
    """Exact FP32 router backward wrt ``mlp_in_flat`` from expert-sorted weight gradients ``d_sorted_wts``."""
    with torch.no_grad():
        logits = mlp._router_logits(mlp_in_flat)  # [N, E] fp32
        scores = mlp._routing_scores(logits)  # [N, E] fp32 (sigmoid)
        e_rj = sorted_eids[inv_map]  # [N, top_k]
        w_rj = sorted_wts[inv_map].float()  # [N, top_k]
        dw_rj = d_sorted_wts[inv_map].float()  # [N, top_k]
        s_rj = scores.gather(1, e_rj)  # [N, top_k]
        scale = float(mlp.routed_scaling_factor)
        if mlp.norm_topk_prob:
            s_sum = s_rj.sum(dim=-1, keepdim=True) + 1e-20
            dot = (dw_rj * w_rj).sum(dim=-1, keepdim=True)
            d_s_rj = (scale * dw_rj - dot) / s_sum
        else:
            d_s_rj = scale * dw_rj
        d_logit_rj = d_s_rj * s_rj * (1.0 - s_rj)
        d_logits = torch.zeros_like(logits)
        d_logits.scatter_(1, e_rj, d_logit_rj)
        d_x = F.linear(d_logits, mlp.gate.weight.float().T)
        return d_x.to(mlp_in_flat.dtype)


def _compute_attn_prologue(
    text_model: nn.Module,
    layer: nn.Module,
    h_in: torch.Tensor,  # [B, L, D]
    b_in: torch.Tensor,  # [B, L, K, D]
    prev_b: torch.Tensor | None,
    prev_h: torch.Tensor | None,
    loop_i: int,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute ``(q_in, k_in, v_in)`` matching ``Inkling2Loop*DecoderLayer.forward``."""
    if _is_full_layer(layer):
        if layer.attention_input is None:
            qh = kh = vh = h_in
        else:
            qh, kh, vh = layer.attention_input(b_in, h_in)
        if prev_b is not None and prev_h is not None:
            msg_qkv = inkling2_attn_residual(
                prev_b, prev_h, text_model.message_input.query[loop_i, :3], text_model.message_input.norm.eps
            )
            qm, km, vm = msg_qkv.unbind(-2)
            qh = layer.q_message_gate(qh, qm)
            kh = layer.k_message_gate(kh, km)
            vh = layer.v_message_gate(vh, vm)
        q_in = layer.q_input_layernorm(qh).to(dtype)
        k_in = layer.k_input_layernorm(kh).to(dtype)
        v_in = layer.v_input_layernorm(vh).to(dtype)
        return q_in, k_in, v_in

    h_attn = layer.attention_input(b_in, h_in)[0] if layer.attention_input is not None else h_in
    if prev_b is None or prev_h is None:
        normed = layer.input_layernorm(h_attn).to(dtype)
        return normed, normed, normed
    msg_qkv = inkling2_attn_residual(
        prev_b, prev_h, text_model.message_input.query[loop_i, :3], text_model.message_input.norm.eps
    )
    qm, km, vm = msg_qkv.unbind(-2)
    q_in = layer.input_layernorm(layer.q_message_gate(h_attn, qm)).to(dtype)
    k_in = layer.input_layernorm(layer.k_message_gate(h_attn, km)).to(dtype)
    v_in = layer.input_layernorm(layer.v_message_gate(h_attn, vm)).to(dtype)
    return q_in, k_in, v_in


def _compute_mlp_prologue(
    text_model: nn.Module,
    layer: nn.Module,
    residual: torch.Tensor,  # [B, L, D] fp32
    b_mlp: torch.Tensor,  # [B, L, K', D]
    prev_b: torch.Tensor | None,
    prev_h: torch.Tensor | None,
    loop_i: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    h_mlp = layer.mlp_input(b_mlp, residual)[0]
    if prev_b is not None and prev_h is not None:
        mm = inkling2_attn_residual(
            prev_b, prev_h, text_model.message_input.query[loop_i, 3:4], text_model.message_input.norm.eps
        ).squeeze(-2)
        h_mlp = layer.mlp_message_gate(h_mlp, mm)
    return layer.post_attention_layernorm(h_mlp).to(dtype)


def _compute_rel_logits(self_attn: nn.Module, q_in: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
    rpb = self_attn.relative_position_bias
    rel_states = rpb.linear(q_in).view(*q_in.shape[:-1], rpb.num_heads, -1)
    rel_states = rpb.norm(rel_states, position_ids)
    return (rel_states @ rpb.proj).transpose(1, 2)


def _forward_visit(
    text_model: nn.Module,
    layer: nn.Module,
    layer_idx: int,
    pass_idx: int,
    loop_i: int,
    h_in: torch.Tensor,  # [B, L, D]
    b_in: torch.Tensor,  # [B, L, K_in, D] zero-copy view
    b_mlp: torch.Tensor,  # [B, L, K_mlp, D] zero-copy view
    prev_b: torch.Tensor | None,
    prev_h: torch.Tensor | None,
    position_ids: torch.Tensor,
    conv_mask: torch.Tensor | None,
    doc_positions: torch.Tensor | None,
    bounds_map: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
    *,
    regime_b: bool,
    pending_bank_bytes: int,
    tier2_reserve: int,
    tier1_reserve: int,
    attn_reserve: int,
) -> tuple[torch.Tensor, _VisitRecord]:
    dtype = h_in.dtype
    bsz, seq_len, hidden = h_in.shape

    q_in, k_in, v_in = _compute_attn_prologue(text_model, layer, h_in, b_in, prev_b, prev_h, loop_i, dtype)

    self_attn = layer.self_attn
    self_attn.k_proj.sconv.document_positions = position_ids
    self_attn.v_proj.sconv.document_positions = position_ids
    try:
        q = self_attn.q_proj(q_in, position_ids)
        k = self_attn.k_proj(k_in, cache=None, conv_mask=conv_mask)
        v = self_attn.v_proj(v_in, cache=None, conv_mask=conv_mask)
    finally:
        self_attn.k_proj.sconv.document_positions = None
        self_attn.v_proj.sconv.document_positions = None

    rel_logits = _compute_rel_logits(self_attn, q_in, position_ids)
    sinks = self_attn.sink_proj(q_in).transpose(1, 2).unsqueeze(-1)
    fk, _lq, vk = bounds_map[layer.attention_type]
    attn_out, lse = inkling2_flash_attn_fwd_with_lse(
        q,
        k,
        v,
        rel_logits,
        sinks,
        self_attn.scaling,
        sliding_window=self_attn.sliding_window,
        first_key_idx=fk,
        valid_kv_mask=vk,
        return_bhld=False,
    )
    del q, k, v, rel_logits, sinks

    o_out = self_attn.o_proj(attn_out.reshape(bsz, seq_len, -1), q_in)
    h_post_attn = inkling2_short_conv_k4(
        o_out,
        layer.post_attention_convolution.conv1d.weight,
        layer.post_attention_convolution.conv1d.bias,
        conv_mask,
        doc_positions,
        scale_output=True,
    )
    del o_out, q_in, k_in, v_in

    residual = h_post_attn.float() if layer.is_block_boundary else (h_in.float() + h_post_attn.float())

    mlp_in = _compute_mlp_prologue(text_model, layer, residual, b_mlp, prev_b, prev_h, loop_i, dtype)

    mlp = layer.mlp
    save_attn = False
    save_moe_tier = 0  # 0=none, 1=gate_up only, 2=gate_up + expert_out
    if not regime_b:
        avail = _available_vram_bytes(h_in.device) - pending_bank_bytes
        if _can_use_fast_moe_cache(mlp):
            top_k = int(mlp.top_k)
            inter = int(mlp._expert_intermediate_width())
            elem_b = h_in.element_size()
            gu_bytes = bsz * seq_len * top_k * (2 * inter) * elem_b
            eo_bytes = bsz * seq_len * top_k * hidden * elem_b
            if avail - (gu_bytes + eo_bytes) >= tier2_reserve:
                save_moe_tier = 2
                save_attn = True
            elif avail - gu_bytes >= tier1_reserve:
                save_moe_tier = 1
                save_attn = True
            elif avail >= attn_reserve:
                save_attn = True
        elif avail >= attn_reserve:
            save_attn = True

    moe_cache: _MoECache | None = None
    if _can_use_fast_moe_cache(mlp):
        flat = mlp_in.reshape(-1, hidden)
        router_logits = mlp._router_logits(flat)
        topk_indices, topk_weights = mlp.route_tokens_to_experts(router_logits)
        sorted_tok_idx, sorted_wts, sorted_eids, offs, inv_map = sort_routing_by_expert(
            topk_indices, topk_weights, mlp.experts_per_rank, None
        )
        x_perm = flat.index_select(0, sorted_tok_idx)
        is_last_layer = layer_idx == len(text_model.layers) - 1
        gate_up = _moe_proj_fwd(
            mlp, x_perm, "gate_up_proj", offs, dtype, allow_cache=not regime_b, record_recompute=is_last_layer
        )
        del x_perm
        act = mlp._glu_combine_packed(gate_up)
        expert_out = _moe_proj_fwd(
            mlp, act, "down_proj", offs, dtype, allow_cache=not regime_b, record_recompute=is_last_layer
        )
        del act
        moe_out = gather_reduce_rows(expert_out, inv_map, sorted_wts.to(dtype)).view(bsz, seq_len, hidden)
        if save_moe_tier >= 1:
            moe_cache = _MoECache(
                gate_up=gate_up,
                expert_out=expert_out if save_moe_tier >= 2 else None,
                sorted_tok_idx=sorted_tok_idx,
                sorted_wts=sorted_wts.float(),
                sorted_eids=sorted_eids,
                offs=offs,
                inv_map=inv_map,
                topk_indices=topk_indices,
            )
        else:
            del gate_up, expert_out, sorted_tok_idx, sorted_wts, sorted_eids, offs, inv_map, topk_indices
    else:
        moe_out = mlp(mlp_in)
    del mlp_in

    h_post_mlp = inkling2_short_conv_k4(
        moe_out,
        layer.post_mlp_convolution.conv1d.weight,
        layer.post_mlp_convolution.conv1d.bias,
        conv_mask,
        doc_positions,
        scale_output=True,
    )
    del moe_out
    h_out = (residual + h_post_mlp).to(dtype)
    del residual, h_post_mlp

    rec = _VisitRecord(
        layer_idx=layer_idx,
        pass_idx=pass_idx,
        loop_i=loop_i,
        h_in=h_in,
        b_in=b_in,
        b_mlp=b_mlp,
        h_post_attn=h_post_attn if save_attn else None,
        attn_out=attn_out if save_attn else None,
        lse=lse if save_attn else None,
        moe=moe_cache,
    )
    if not save_attn:
        del h_post_attn, attn_out, lse
    return h_out, rec


def _moe_bwd_from_cache(
    mlp: Any,
    mlp_in: torch.Tensor,  # [B, L, D]
    d_moe_out: torch.Tensor,  # [B, L, D]
    cache: _MoECache,
    *,
    prune_zeros: bool,
) -> torch.Tensor:
    bsz, seq_len, hidden = mlp_in.shape
    dtype = mlp_in.dtype
    n_tok = bsz * seq_len
    d_moe_flat = d_moe_out.reshape(n_tok, hidden).contiguous()
    mlp_in_flat = mlp_in.reshape(n_tok, hidden)

    if prune_zeros:
        active_mask = (d_moe_flat != 0).any(dim=-1)
        n_active = int(active_mask.sum().item())
        if n_active == 0:
            return torch.zeros_like(mlp_in)
        if n_active < int(_PRUNE_MAX_ACTIVE_FRACTION * n_tok):
            active_idx = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)  # [N_act]
            keep_slots = torch.nonzero(active_mask.index_select(0, cache.sorted_tok_idx), as_tuple=False).squeeze(-1)
            topk_ids_act = cache.topk_indices.index_select(0, active_idx)
            act_offs = (
                sync_free_bincount(topk_ids_act.reshape(-1), mlp.experts_per_rank, dtype=torch.long)
                .cumsum(0)
                .to(torch.int32)
            )
            gu_kept = cache.gate_up.index_select(0, keep_slots)
            wts_kept = cache.sorted_wts.index_select(0, keep_slots)
            eids_kept = cache.sorted_eids.index_select(0, keep_slots)
            tok_kept_orig = cache.sorted_tok_idx.index_select(0, keep_slots)
            if cache.expert_out is not None:
                eo_kept = cache.expert_out.index_select(0, keep_slots)
            else:
                act_kept = mlp._glu_combine_packed(gu_kept)
                eo_kept = _moe_proj_fwd(mlp, act_kept, "down_proj", act_offs, dtype, allow_cache=True)
                del act_kept

            d_eo_kept, d_wts_kept = weighted_unpermute_bwd(d_moe_flat, eo_kept, wts_kept.to(dtype), tok_kept_orig)
            del eo_kept
            d_act_kept = _moe_proj_bwd_dx(mlp, d_eo_kept, "down_proj", act_offs)
            del d_eo_kept
            d_gu_kept = _swiglu_bwd_packed(mlp, gu_kept, d_act_kept)
            del gu_kept, d_act_kept
            d_x_kept = _moe_proj_bwd_dx(mlp, d_gu_kept, "gate_up_proj", act_offs)
            del d_gu_kept

            # Remap original token ids -> compact [0..n_active-1] for atomic-free gather-reduce & router backward.
            orig_to_compact = torch.full((n_tok,), -1, device=active_idx.device, dtype=torch.long)
            orig_to_compact[active_idx] = torch.arange(n_active, device=active_idx.device, dtype=torch.long)
            tok_kept_compact = orig_to_compact.index_select(0, tok_kept_orig)
            act_inv_map = build_inv_map(tok_kept_compact, n_active, int(mlp.top_k))
            d_act_experts = gather_reduce_rows(d_x_kept, act_inv_map)
            del d_x_kept
            d_act_router = _router_bwd_dx(
                mlp,
                mlp_in_flat.index_select(0, active_idx),
                wts_kept,
                eids_kept,
                d_wts_kept,
                act_inv_map,
            )
            d_mlp_flat = torch.zeros((n_tok, hidden), device=mlp_in.device, dtype=dtype)
            d_mlp_flat.index_copy_(0, active_idx, (d_act_experts + d_act_router).to(dtype))
            return d_mlp_flat.view(bsz, seq_len, hidden)

    expert_out = cache.expert_out
    if expert_out is None:
        act = mlp._glu_combine_packed(cache.gate_up)
        expert_out = _moe_proj_fwd(mlp, act, "down_proj", cache.offs, dtype, allow_cache=True)
        del act

    d_expert_out, d_sorted_wts = weighted_unpermute_bwd(
        d_moe_flat, expert_out, cache.sorted_wts.to(dtype), cache.sorted_tok_idx
    )
    del expert_out
    d_act = _moe_proj_bwd_dx(mlp, d_expert_out, "down_proj", cache.offs)
    del d_expert_out
    d_gu = _swiglu_bwd_packed(mlp, cache.gate_up, d_act)
    del d_act
    d_x_perm = _moe_proj_bwd_dx(mlp, d_gu, "gate_up_proj", cache.offs)
    del d_gu

    d_mlp_experts = gather_reduce_rows(d_x_perm, cache.inv_map)
    del d_x_perm
    d_mlp_router = _router_bwd_dx(mlp, mlp_in_flat, cache.sorted_wts, cache.sorted_eids, d_sorted_wts, cache.inv_map)
    return (d_mlp_experts + d_mlp_router).view(bsz, seq_len, hidden)


def _backward_visit(
    text_model: nn.Module,
    rec: _VisitRecord,
    d_h_out: torch.Tensor,  # [B, L, D]
    d_b_out: torch.Tensor,  # [B, L, K_out, D]
    prev_b: torch.Tensor | None,
    prev_h: torch.Tensor | None,
    d_prev_b: torch.Tensor | None,
    d_prev_h: torch.Tensor | None,
    position_ids: torch.Tensor,
    conv_mask: torch.Tensor | None,
    doc_positions: torch.Tensor | None,
    bounds_map: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
    layer_param_indices: tuple[int, ...],
    trainable_params: tuple[torch.Tensor, ...],
    param_grads_f32: list[torch.Tensor | None],
    *,
    is_last_visit: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    layer = text_model.layers[rec.layer_idx]
    dtype = d_h_out.dtype
    bsz, seq_len, _ = d_h_out.shape
    b_in = rec.b_in

    # Tier 0 (Regime B): neither h_post_attn nor MoE was cached — recompute the full visit cleanly via autograd.
    if rec.h_post_attn is None:
        return _backward_visit_tier0(
            text_model=text_model,
            layer=layer,
            rec=rec,
            b_in=b_in,
            d_h_out=d_h_out,
            d_b_out=d_b_out,
            prev_b=prev_b,
            prev_h=prev_h,
            d_prev_b=d_prev_b,
            d_prev_h=d_prev_h,
            position_ids=position_ids,
            conv_mask=conv_mask,
            doc_positions=doc_positions,
            bounds_map=bounds_map,
            layer_param_indices=layer_param_indices,
            trainable_params=trainable_params,
            param_grads_f32=param_grads_f32,
        )

    # 1. Output residual add + post-MLP frozen short conv backward (needs no forward moe_out).
    d_res_f32 = d_h_out.float()
    d_h_post_mlp = d_res_f32.to(dtype)
    d_moe_out = inkling2_short_conv_k4_bwd_dx(
        d_h_post_mlp,
        layer.post_mlp_convolution.conv1d.weight,
        conv_mask,
        doc_positions,
        scale_output=True,
    )

    # 2. Reconstruct residual + zero-copy b_mlp and run MLP prologue under enable_grad for exact (d_res, d_b_mlp, d_prev).
    residual = rec.h_post_attn.float() if layer.is_block_boundary else (rec.h_in.float() + rec.h_post_attn.float())
    b_mlp = rec.b_mlp

    with torch.enable_grad():
        res_leaf = residual.detach().requires_grad_(True)
        b_mlp_leaf = b_mlp.detach().requires_grad_(True)
        pb_leaf = prev_b.detach().requires_grad_(True) if prev_b is not None else None
        ph_leaf = prev_h.detach().requires_grad_(True) if prev_h is not None else None
        mlp_in = _compute_mlp_prologue(text_model, layer, res_leaf, b_mlp_leaf, pb_leaf, ph_leaf, rec.loop_i, dtype)

        if rec.moe is not None and _can_use_fast_moe_cache(layer.mlp):
            d_mlp_in = _moe_bwd_from_cache(layer.mlp, mlp_in.detach(), d_moe_out, rec.moe, prune_zeros=is_last_visit)
        else:
            mlp_in_leaf = mlp_in.detach().requires_grad_(True)
            moe_re = layer.mlp(mlp_in_leaf)
            (d_mlp_in,) = torch.autograd.grad(moe_re, (mlp_in_leaf,), d_moe_out)
            del moe_re

        mlp_inputs: list[torch.Tensor] = [res_leaf, b_mlp_leaf]
        if pb_leaf is not None and ph_leaf is not None:
            mlp_inputs.extend((pb_leaf, ph_leaf))
        mlp_grads = torch.autograd.grad(mlp_in, tuple(mlp_inputs), d_mlp_in, allow_unused=True)

    d_res_total = d_res_f32 + (mlp_grads[0].float() if mlp_grads[0] is not None else 0.0)
    d_b_mlp_total = d_b_out + (mlp_grads[1] if mlp_grads[1] is not None else 0.0)
    if pb_leaf is not None and ph_leaf is not None:
        assert d_prev_b is not None and d_prev_h is not None
        if mlp_grads[2] is not None:
            d_prev_b.add_(mlp_grads[2])
        if mlp_grads[3] is not None:
            d_prev_h.add_(mlp_grads[3])

    # 3. Split block boundary & post-attention residual, then frozen post-attn short conv backward.
    if layer.is_block_boundary:
        d_h_from_boundary = d_b_mlp_total[..., -1, :].to(dtype)
        d_b_carry = d_b_mlp_total[..., :-1, :]
        d_h_from_res = None
    else:
        d_h_from_boundary = None
        d_b_carry = d_b_mlp_total
        d_h_from_res = d_res_total.to(dtype)

    d_h_post_attn = d_res_total.to(dtype)
    d_o_out = inkling2_short_conv_k4_bwd_dx(
        d_h_post_attn,
        layer.post_attention_convolution.conv1d.weight,
        conv_mask,
        doc_positions,
        scale_output=True,
    )

    # 4. Attention + LoRA backward using cached (attn_out, lse) — ZERO FlashAttention forward recompute!
    self_attn = layer.self_attn
    fk, lq, vk = bounds_map[layer.attention_type]
    lora_params = tuple(trainable_params[idx] for idx in layer_param_indices)

    with torch.enable_grad():
        h_leaf = rec.h_in.detach().requires_grad_(True)
        b_leaf = b_in.detach().requires_grad_(True)
        pb_leaf2 = prev_b.detach().requires_grad_(True) if prev_b is not None else None
        ph_leaf2 = prev_h.detach().requires_grad_(True) if prev_h is not None else None

        q_in, k_in, v_in = _compute_attn_prologue(
            text_model, layer, h_leaf, b_leaf, pb_leaf2, ph_leaf2, rec.loop_i, dtype
        )
        self_attn.k_proj.sconv.document_positions = position_ids
        self_attn.v_proj.sconv.document_positions = position_ids
        try:
            q = self_attn.q_proj(q_in, position_ids)
            k = self_attn.k_proj(k_in, cache=None, conv_mask=conv_mask)
            v = self_attn.v_proj(v_in, cache=None, conv_mask=conv_mask)
        finally:
            self_attn.k_proj.sconv.document_positions = None
            self_attn.v_proj.sconv.document_positions = None

        rel_logits = _compute_rel_logits(self_attn, q_in, position_ids)
        sinks = self_attn.sink_proj(q_in).transpose(1, 2).unsqueeze(-1)
        assert rec.attn_out is not None and rec.lse is not None
        attn_out = inkling2_flash_attn_cached_fwd(
            q,
            k,
            v,
            rel_logits,
            sinks,
            rec.attn_out,
            rec.lse,
            self_attn.scaling,
            sliding_window=self_attn.sliding_window,
            first_key_idx=fk,
            last_query_idx=lq,
            valid_kv_mask=vk,
            return_bhld=False,
        )
        o_out = self_attn.o_proj(attn_out.reshape(bsz, seq_len, -1), q_in)

        attn_inputs: list[torch.Tensor] = [h_leaf, b_leaf]
        if pb_leaf2 is not None and ph_leaf2 is not None:
            attn_inputs.extend((pb_leaf2, ph_leaf2))
        n_state_in = len(attn_inputs)
        attn_inputs.extend(lora_params)
        attn_grads = torch.autograd.grad(o_out, tuple(attn_inputs), d_o_out, allow_unused=True)

    d_h_in = attn_grads[0] if attn_grads[0] is not None else torch.zeros_like(rec.h_in)
    if d_h_from_res is not None:
        d_h_in = d_h_in + d_h_from_res
    if d_h_from_boundary is not None:
        d_h_in = d_h_in + d_h_from_boundary
    d_b_in = d_b_carry + (attn_grads[1] if attn_grads[1] is not None else 0.0)

    if pb_leaf2 is not None and ph_leaf2 is not None:
        assert d_prev_b is not None and d_prev_h is not None
        if attn_grads[2] is not None:
            d_prev_b.add_(attn_grads[2])
        if attn_grads[3] is not None:
            d_prev_h.add_(attn_grads[3])

    for p_offset, param_idx in enumerate(layer_param_indices):
        g = attn_grads[n_state_in + p_offset]
        if g is not None:
            if param_grads_f32[param_idx] is None:
                param_grads_f32[param_idx] = g.float()
            else:
                param_grads_f32[param_idx].add_(g.float())

    return d_h_in, d_b_in


def _backward_visit_tier0(
    *,
    text_model: nn.Module,
    layer: nn.Module,
    rec: _VisitRecord,
    b_in: torch.Tensor,
    d_h_out: torch.Tensor,
    d_b_out: torch.Tensor,
    prev_b: torch.Tensor | None,
    prev_h: torch.Tensor | None,
    d_prev_b: torch.Tensor | None,
    d_prev_h: torch.Tensor | None,
    position_ids: torch.Tensor,
    conv_mask: torch.Tensor | None,
    doc_positions: torch.Tensor | None,
    bounds_map: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]],
    layer_param_indices: tuple[int, ...],
    trainable_params: tuple[torch.Tensor, ...],
    param_grads_f32: list[torch.Tensor | None],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Regime B full-visit recompute backward for bounded peak HBM on high-token-count batches."""
    dtype = d_h_out.dtype
    bsz, seq_len, _ = d_h_out.shape
    self_attn = layer.self_attn
    fk, lq, vk = bounds_map[layer.attention_type]
    lora_params = tuple(trainable_params[idx] for idx in layer_param_indices)

    with torch.enable_grad():
        h_leaf = rec.h_in.detach().requires_grad_(True)
        b_leaf = b_in.detach().requires_grad_(True)
        pb_leaf = prev_b.detach().requires_grad_(True) if prev_b is not None else None
        ph_leaf = prev_h.detach().requires_grad_(True) if prev_h is not None else None

        q_in, k_in, v_in = _compute_attn_prologue(
            text_model, layer, h_leaf, b_leaf, pb_leaf, ph_leaf, rec.loop_i, dtype
        )
        self_attn.k_proj.sconv.document_positions = position_ids
        self_attn.v_proj.sconv.document_positions = position_ids
        try:
            q = self_attn.q_proj(q_in, position_ids)
            k = self_attn.k_proj(k_in, cache=None, conv_mask=conv_mask)
            v = self_attn.v_proj(v_in, cache=None, conv_mask=conv_mask)
        finally:
            self_attn.k_proj.sconv.document_positions = None
            self_attn.v_proj.sconv.document_positions = None

        rel_logits = _compute_rel_logits(self_attn, q_in, position_ids)
        sinks = self_attn.sink_proj(q_in).transpose(1, 2).unsqueeze(-1)
        attn_out = inkling2_flash_attn(
            q,
            k,
            v,
            rel_logits,
            sinks,
            self_attn.scaling,
            sliding_window=self_attn.sliding_window,
            first_key_idx=fk,
            last_query_idx=lq,
            valid_kv_mask=vk,
            return_bhld=False,
        )
        o_out = self_attn.o_proj(attn_out.reshape(bsz, seq_len, -1), q_in)
        h_post_attn = inkling2_short_conv_k4(
            o_out,
            layer.post_attention_convolution.conv1d.weight,
            layer.post_attention_convolution.conv1d.bias,
            conv_mask,
            doc_positions,
            scale_output=True,
        )
        residual = h_post_attn.float()
        if layer.is_block_boundary:
            b_mlp = torch.cat([b_leaf, h_leaf.unsqueeze(-2)], dim=-2)
        else:
            b_mlp = b_leaf
            residual = h_leaf.float() + residual

        mlp_in = _compute_mlp_prologue(text_model, layer, residual, b_mlp, pb_leaf, ph_leaf, rec.loop_i, dtype)
        moe_out = layer.mlp(mlp_in)
        h_post_mlp = inkling2_short_conv_k4(
            moe_out,
            layer.post_mlp_convolution.conv1d.weight,
            layer.post_mlp_convolution.conv1d.bias,
            conv_mask,
            doc_positions,
            scale_output=True,
        )
        h_out = (residual + h_post_mlp).to(dtype)

        inputs: list[torch.Tensor] = [h_leaf, b_leaf]
        if pb_leaf is not None and ph_leaf is not None:
            inputs.extend((pb_leaf, ph_leaf))
        n_state_in = len(inputs)
        inputs.extend(lora_params)

        outputs = (h_out, b_mlp) if b_mlp.shape[-2] > 0 else (h_out,)
        grad_outs = (d_h_out, d_b_out) if b_mlp.shape[-2] > 0 else (d_h_out,)
        grads = torch.autograd.grad(outputs, tuple(inputs), grad_outs, allow_unused=True)

    d_h_in = grads[0] if grads[0] is not None else torch.zeros_like(rec.h_in)
    d_b_in = grads[1] if grads[1] is not None else torch.zeros_like(b_in)
    if pb_leaf is not None and ph_leaf is not None:
        assert d_prev_b is not None and d_prev_h is not None
        if grads[2] is not None:
            d_prev_b.add_(grads[2])
        if grads[3] is not None:
            d_prev_h.add_(grads[3])
    for p_offset, param_idx in enumerate(layer_param_indices):
        g = grads[n_state_in + p_offset]
        if g is not None:
            if param_grads_f32[param_idx] is None:
                param_grads_f32[param_idx] = g.float()
            else:
                param_grads_f32[param_idx].add_(g.float())
    return d_h_in, d_b_in


class _Inkling2ExactLoRASpineFn(Function):
    @staticmethod
    def forward(
        ctx: Any,
        inputs_embeds: torch.Tensor,  # [B, L, D]
        text_model: nn.Module,
        attn_pad_mask: torch.Tensor | None,
        position_ids: torch.Tensor,
        conv_mask: torch.Tensor | None,
        doc_positions: torch.Tensor | None,
        layer_param_indices: tuple[tuple[int, ...], ...],
        *trainable_params: torch.Tensor,
    ) -> torch.Tensor:
        bsz, seq_len, _ = inputs_embeds.shape
        n_tok = bsz * seq_len
        cfg = text_model.config
        loop_start = int(cfg.loop_layer_index_start)
        loop_end = int(cfg.loop_layer_index_end)
        num_passes = int(cfg.loop_num_passes)
        num_layers = len(text_model.layers)

        regime_b = n_tok >= _REGIME_B_MIN_TOKENS
        if regime_b:
            evict_frozen_bank_caches()

        tier2_res, tier1_res, attn_res = _vram_reserves(inputs_embeds.device)
        bounds_map = {
            "full_attention": doc_window_bounds(position_ids, attn_pad_mask, None, bsz, seq_len),
            "sliding_attention": doc_window_bounds(
                position_ids, attn_pad_mask, int(cfg.sliding_window_size), bsz, seq_len
            ),
        }

        pre_records: list[_VisitRecord] = []
        loop_records: list[list[_VisitRecord]] = [[] for _ in range(num_passes)]
        loop_prev_states: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        post_records: list[_VisitRecord] = []

        with torch.no_grad():
            hidden = inputs_embeds.detach()
            d_dim = hidden.shape[-1]
            n_pre_b = sum(1 for l_idx in range(0, loop_start) if text_model.layers[l_idx].is_block_boundary)
            n_loop_b = sum(1 for l_idx in range(loop_start, loop_end) if text_model.layers[l_idx].is_block_boundary)
            n_post_b = sum(1 for l_idx in range(loop_end, num_layers) if text_model.layers[l_idx].is_block_boundary)

            pending = _pending_loop_bank_bytes(text_model, n_tok, hidden.dtype)
            pre_buf = hidden.new_empty((bsz, seq_len, n_pre_b, d_dim))
            cur_k = 0

            for l_idx in range(0, loop_start):
                layer = text_model.layers[l_idx]
                b_in = pre_buf[:, :, :cur_k, :]
                if layer.is_block_boundary:
                    pre_buf[:, :, cur_k, :] = hidden
                    cur_k += 1
                    b_mlp = pre_buf[:, :, :cur_k, :]
                else:
                    b_mlp = b_in
                h_new, rec = _forward_visit(
                    text_model,
                    layer,
                    l_idx,
                    -1,
                    -1,
                    hidden,
                    b_in,
                    b_mlp,
                    None,
                    None,
                    position_ids,
                    conv_mask,
                    doc_positions,
                    bounds_map,
                    regime_b=regime_b,
                    pending_bank_bytes=pending,
                    tier2_reserve=tier2_res,
                    tier1_reserve=tier1_res,
                    attn_reserve=attn_res,
                )
                pre_records.append(rec)
                hidden = h_new

            pre_loop_h = hidden
            num_pre_loop_blocks = n_pre_b

            if loop_end > loop_start and num_passes > 0:
                prev_pass_buf: torch.Tensor | None = None
                active_buf = pre_buf
                for p_idx in range(num_passes):
                    is_last_pass = p_idx == num_passes - 1
                    pass_cap = n_pre_b + n_loop_b + (n_post_b if is_last_pass else 0)
                    pass_buf = hidden.new_empty((bsz, seq_len, pass_cap, d_dim))
                    if n_pre_b > 0:
                        pass_buf[:, :, :n_pre_b, :].copy_(pre_buf)
                    cur_k = n_pre_b

                    if p_idx > 0:
                        assert prev_pass_buf is not None
                        prev_b = prev_pass_buf[:, :, n_pre_b + 1 : n_pre_b + n_loop_b, :]
                        prev_h = hidden
                        loop_prev_states[p_idx] = (prev_b, prev_h)
                        hidden = pre_loop_h
                    else:
                        prev_b = prev_h = None

                    for loop_i, l_idx in enumerate(range(loop_start, loop_end)):
                        if pending > 0:
                            pending = _pending_loop_bank_bytes(text_model, n_tok, hidden.dtype)
                        layer = text_model.layers[l_idx]
                        b_in = pass_buf[:, :, :cur_k, :]
                        if layer.is_block_boundary:
                            pass_buf[:, :, cur_k, :] = hidden
                            cur_k += 1
                            b_mlp = pass_buf[:, :, :cur_k, :]
                        else:
                            b_mlp = b_in
                        h_new, rec = _forward_visit(
                            text_model,
                            layer,
                            l_idx,
                            p_idx,
                            loop_i,
                            hidden,
                            b_in,
                            b_mlp,
                            prev_b,
                            prev_h,
                            position_ids,
                            conv_mask,
                            doc_positions,
                            bounds_map,
                            regime_b=regime_b,
                            pending_bank_bytes=pending,
                            tier2_reserve=tier2_res,
                            tier1_reserve=tier1_res,
                            attn_reserve=attn_res,
                        )
                        loop_records[p_idx].append(rec)
                        hidden = h_new

                    prev_pass_buf = pass_buf
                    active_buf = pass_buf
            else:
                active_buf = hidden.new_empty((bsz, seq_len, n_pre_b + n_post_b, d_dim))
                if n_pre_b > 0:
                    active_buf[:, :, :n_pre_b, :].copy_(pre_buf)
                cur_k = n_pre_b

            # Post-loop layers
            for l_idx in range(loop_end, num_layers):
                layer = text_model.layers[l_idx]
                b_in = active_buf[:, :, :cur_k, :]
                if layer.is_block_boundary:
                    active_buf[:, :, cur_k, :] = hidden
                    cur_k += 1
                    b_mlp = active_buf[:, :, :cur_k, :]
                else:
                    b_mlp = b_in
                h_new, rec = _forward_visit(
                    text_model,
                    layer,
                    l_idx,
                    -1,
                    -1,
                    hidden,
                    b_in,
                    b_mlp,
                    None,
                    None,
                    position_ids,
                    conv_mask,
                    doc_positions,
                    bounds_map,
                    regime_b=regime_b,
                    pending_bank_bytes=pending,
                    tier2_reserve=tier2_res,
                    tier1_reserve=tier1_res,
                    attn_reserve=attn_res,
                )
                post_records.append(rec)
                hidden = h_new

            coda_h = hidden
            coda_blocks = active_buf[:, :, :cur_k, :]
            h_fin = text_model.final_input(coda_blocks, coda_h)[0]
            last_hidden = text_model.norm(h_fin).to(inputs_embeds.dtype)

        ctx.text_model = text_model
        ctx.position_ids = position_ids
        ctx.conv_mask = conv_mask
        ctx.doc_positions = doc_positions
        ctx.bounds_map = bounds_map
        ctx.layer_param_indices = layer_param_indices
        ctx.trainable_params = trainable_params
        ctx.pre_records = pre_records
        ctx.loop_records = loop_records
        ctx.loop_prev_states = loop_prev_states
        ctx.post_records = post_records
        ctx.coda_h = coda_h
        ctx.coda_blocks = coda_blocks
        ctx.pre_loop_h = pre_loop_h
        ctx.num_pre_loop_blocks = num_pre_loop_blocks
        ctx.loop_bounds = (loop_start, loop_end, num_passes)
        ctx.in_dtype = inputs_embeds.dtype
        return last_hidden

    @staticmethod
    def backward(ctx: Any, grad_last_hidden: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        text_model = ctx.text_model
        position_ids = ctx.position_ids
        conv_mask = ctx.conv_mask
        doc_positions = ctx.doc_positions
        bounds_map = ctx.bounds_map
        layer_param_indices = ctx.layer_param_indices
        trainable_params = ctx.trainable_params
        pre_records: list[_VisitRecord | None] = ctx.pre_records
        loop_records: list[list[_VisitRecord | None]] = ctx.loop_records
        loop_prev_states: dict[int, tuple[torch.Tensor, torch.Tensor]] = ctx.loop_prev_states
        post_records: list[_VisitRecord | None] = ctx.post_records
        loop_start, loop_end, num_passes = ctx.loop_bounds
        num_pre_loop_blocks: int = ctx.num_pre_loop_blocks
        in_dtype: torch.dtype = ctx.in_dtype

        param_grads_f32: list[torch.Tensor | None] = [None] * len(trainable_params)

        # 1. Final norm + final_input backward
        coda_blocks = ctx.coda_blocks
        with torch.enable_grad():
            h_leaf = ctx.coda_h.detach().requires_grad_(True)
            b_leaf = coda_blocks.detach().requires_grad_(True)
            h_fin = text_model.final_input(b_leaf, h_leaf)[0]
            out_tmp = text_model.norm(h_fin).to(in_dtype)
            g_h, g_b = torch.autograd.grad(out_tmp, (h_leaf, b_leaf), grad_last_hidden, allow_unused=True)
        d_h = g_h if g_h is not None else torch.zeros_like(ctx.coda_h)
        d_blocks = g_b if g_b is not None else torch.zeros_like(coda_blocks)
        del coda_blocks

        # 2. Post-loop layers (reverse; last post-loop visit gets visit-47 exact zero-cotangent pruning)
        for idx in range(len(post_records) - 1, -1, -1):
            rec = post_records[idx]
            assert rec is not None
            post_records[idx] = None
            d_h, d_blocks = _backward_visit(
                text_model=text_model,
                rec=rec,
                d_h_out=d_h,
                d_b_out=d_blocks,
                prev_b=None,
                prev_h=None,
                d_prev_b=None,
                d_prev_h=None,
                position_ids=position_ids,
                conv_mask=conv_mask,
                doc_positions=doc_positions,
                bounds_map=bounds_map,
                layer_param_indices=layer_param_indices[rec.layer_idx],
                trainable_params=trainable_params,
                param_grads_f32=param_grads_f32,
                is_last_visit=(idx == len(post_records) - 1),
            )
            del rec

        # 3. Looped layers across passes (reverse)
        if loop_end > loop_start:
            d_h_pre_total = torch.zeros_like(d_h)
            bsz, seq_len, hidden = d_h.shape
            d_b_pre_total = d_blocks.new_zeros((bsz, seq_len, num_pre_loop_blocks, hidden))

            for p_idx in range(num_passes - 1, -1, -1):
                if p_idx > 0:
                    prev_b, prev_h = loop_prev_states.pop(p_idx)
                    d_prev_b = torch.zeros_like(prev_b)
                    d_prev_h = torch.zeros_like(prev_h)
                else:
                    prev_b = prev_h = d_prev_b = d_prev_h = None

                pass_recs = loop_records[p_idx]
                for idx in range(len(pass_recs) - 1, -1, -1):
                    rec = pass_recs[idx]
                    assert rec is not None
                    pass_recs[idx] = None
                    d_h, d_blocks = _backward_visit(
                        text_model=text_model,
                        rec=rec,
                        d_h_out=d_h,
                        d_b_out=d_blocks,
                        prev_b=prev_b,
                        prev_h=prev_h,
                        d_prev_b=d_prev_b,
                        d_prev_h=d_prev_h,
                        position_ids=position_ids,
                        conv_mask=conv_mask,
                        doc_positions=doc_positions,
                        bounds_map=bounds_map,
                        layer_param_indices=layer_param_indices[rec.layer_idx],
                        trainable_params=trainable_params,
                        param_grads_f32=param_grads_f32,
                        is_last_visit=False,
                    )
                    del rec

                d_h_pre_total.add_(d_h)
                d_b_pre_total.add_(d_blocks)

                if p_idx > 0:
                    assert d_prev_h is not None and d_prev_b is not None
                    d_h = d_prev_h
                    pad_zeros = d_prev_b.new_zeros((bsz, seq_len, num_pre_loop_blocks + 1, hidden))
                    d_blocks = torch.cat([pad_zeros, d_prev_b], dim=-2)
                    del prev_b, prev_h, d_prev_b, d_prev_h

            d_h, d_blocks = d_h_pre_total, d_b_pre_total

        # 4. Pre-loop layers (reverse)
        for idx in range(len(pre_records) - 1, -1, -1):
            rec = pre_records[idx]
            assert rec is not None
            pre_records[idx] = None
            d_h, d_blocks = _backward_visit(
                text_model=text_model,
                rec=rec,
                d_h_out=d_h,
                d_b_out=d_blocks,
                prev_b=None,
                prev_h=None,
                d_prev_b=None,
                d_prev_h=None,
                position_ids=position_ids,
                conv_mask=conv_mask,
                doc_positions=doc_positions,
                bounds_map=bounds_map,
                layer_param_indices=layer_param_indices[rec.layer_idx],
                trainable_params=trainable_params,
                param_grads_f32=param_grads_f32,
                is_last_visit=False,
            )
            del rec

        d_inputs_embeds = d_h if ctx.needs_input_grad[0] else None
        out_param_grads = tuple(
            (g.to(p.dtype) if g is not None else torch.zeros_like(p)) if need else None
            for g, p, need in zip(param_grads_f32, trainable_params, ctx.needs_input_grad[7:], strict=True)
        )
        return (d_inputs_embeds, None, None, None, None, None, None, *out_param_grads)
