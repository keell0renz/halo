"""Fused Triton kernels for death-optimized GptOss inference and OV-GRPO:

1. ``fused_rmsnorm`` / ``fused_add_rmsnorm``: single-pass SRAM residual add + RMSNorm.
2. ``fused_moe_combine_add_rmsnorm``: fuses K-expert weighted sum + residual add + next-layer RMSNorm in SRAM.
3. ``gptoss_indirect_moe_forward``: static-grid indirect active-K-expert Gather-GEMM + fused GptOss clamped-GLU
   (``alpha=1.702, limit=7.0``) directly over live ``EPGptOssMoELayer`` weights with zero sorting, zero host syncs,
   zero atomics, and 100% static shapes for ``torch.cuda.CUDAGraph``.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton: Any = None
    tl: Any = None
    HAS_TRITON = False


def fused_rmsnorm(
    x: torch.Tensor,  # [..., D] bf16/fp16/fp32
    weight: torch.Tensor,  # [D]
    eps: float = 1e-5,
) -> torch.Tensor:
    """Single-launch SRAM RMSNorm matching ``GptOssRMSNorm``."""
    orig_shape = x.shape
    d_dim = orig_shape[-1]
    x_2d = x.reshape(-1, d_dim)
    n_rows = x_2d.shape[0]
    if not (HAS_TRITON and x.is_cuda and x_2d.is_contiguous() and d_dim <= 8192):
        xf = x.float()
        out = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
        return (weight.float() * out).to(x.dtype)

    out = torch.empty_like(x_2d)
    block_d = triton.next_power_of_2(d_dim)
    _rmsnorm_kernel[(n_rows,)](
        x_2d,
        weight,
        out,
        x_2d.stride(0),
        out.stride(0),
        d_dim,
        float(eps),
        BLOCK_D=block_d,
        num_warps=4 if block_d <= 2048 else 8,
    )
    return out.view(orig_shape)


def fused_add_rmsnorm(
    residual: torch.Tensor,  # [..., D] (updated in-place if inplace_residual=True)
    delta: torch.Tensor,  # [..., D]
    weight: torch.Tensor,  # [D]
    eps: float = 1e-5,
    *,
    inplace_residual: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``h = residual + delta; normed = rmsnorm(h, weight)`` in one SRAM pass."""
    orig_shape = residual.shape
    d_dim = orig_shape[-1]
    r_2d = residual.reshape(-1, d_dim)
    d_2d = delta.reshape(-1, d_dim)
    n_rows = r_2d.shape[0]
    if not (HAS_TRITON and residual.is_cuda and r_2d.is_contiguous() and d_2d.is_contiguous() and d_dim <= 8192):
        h = (r_2d.float() + d_2d.float()).to(residual.dtype)
        if inplace_residual:
            r_2d.copy_(h)
            h_out = r_2d
        else:
            h_out = h
        hf = h_out.float()
        normed = (weight.float() * hf * torch.rsqrt(hf.pow(2).mean(dim=-1, keepdim=True) + eps)).to(residual.dtype)
        return normed.view(orig_shape), h_out.view(orig_shape)

    h_out = r_2d if inplace_residual else torch.empty_like(r_2d)
    normed = torch.empty_like(r_2d)
    block_d = triton.next_power_of_2(d_dim)
    _add_rmsnorm_kernel[(n_rows,)](
        r_2d,
        d_2d,
        weight,
        h_out,
        normed,
        r_2d.stride(0),
        d_2d.stride(0),
        h_out.stride(0),
        normed.stride(0),
        d_dim,
        float(eps),
        BLOCK_D=block_d,
        num_warps=4 if block_d <= 2048 else 8,
    )
    return normed.view(orig_shape), h_out.view(orig_shape)


def fused_moe_combine_add_rmsnorm(
    residual: torch.Tensor,  # [M, D]
    expert_outs: torch.Tensor,  # [M, K, D]
    topk_weights: torch.Tensor,  # [M, K] fp32
    weight: torch.Tensor,  # [D] next-layer RMSNorm weight
    eps: float = 1e-5,
    *,
    inplace_residual: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused ``h = residual + sum_k w_k * expert_outs[:, k, :]; normed = rmsnorm(h, weight)`` in one SRAM pass."""
    m_rows, k_top, d_dim = expert_outs.shape
    if not (
        HAS_TRITON
        and residual.is_cuda
        and residual.is_contiguous()
        and expert_outs.is_contiguous()
        and topk_weights.is_contiguous()
        and d_dim <= 8192
        and k_top <= 8
    ):
        combined = (expert_outs.float() * topk_weights.float().unsqueeze(-1)).sum(dim=1).to(residual.dtype)
        return fused_add_rmsnorm(residual, combined, weight, eps, inplace_residual=inplace_residual)

    h_out = residual if inplace_residual else torch.empty_like(residual)
    normed = torch.empty_like(residual)
    block_d = triton.next_power_of_2(d_dim)
    _moe_combine_add_rmsnorm_kernel[(m_rows,)](
        residual,
        expert_outs,
        topk_weights,
        weight,
        h_out,
        normed,
        residual.stride(0),
        expert_outs.stride(0),
        expert_outs.stride(1),
        topk_weights.stride(0),
        h_out.stride(0),
        normed.stride(0),
        d_dim,
        float(eps),
        K_TOP=k_top,
        BLOCK_D=block_d,
        num_warps=4 if block_d <= 2048 else 8,
    )
    return normed, h_out


def fused_rope_and_write_kv(
    q: torch.Tensor,  # [B, Q, H_q, Dh] bf16
    k: torch.Tensor,  # [B, Q, H_kv, Dh] bf16
    v: torch.Tensor,  # [B, Q, H_kv, Dh] bf16
    cos_table: torch.Tensor,  # [MaxSeq, Dh/2 or Dh] fp32
    sin_table: torch.Tensor,  # [MaxSeq, Dh/2 or Dh] fp32
    seqlens_in: torch.Tensor,  # [B] int32
    k_cache: torch.Tensor,  # [B_max, H_kv, Cap, Dh] bf16 (mutated in-place)
    v_cache: torch.Tensor,  # [B_max, H_kv, Cap, Dh] bf16 (mutated in-place)
    *,
    ring_cap: int = 0,
    q_out_buf: torch.Tensor | None = None,  # optional [B, H_q, Q, Dh] scratch
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused FP32 split-halves RoPE on Q/K + in-place ring/linear KV cache scatter (replaces 14 ops/layer)."""
    bsz, q_len, h_q, head_dim = q.shape
    h_kv = k.shape[2]
    half_d = head_dim // 2
    cap = k_cache.shape[2]
    max_seq = cos_table.shape[0]
    total_lens = seqlens_in[:bsz] + q_len

    q_out = (
        q_out_buf
        if (q_out_buf is not None and q_out_buf.shape == (bsz, h_q, q_len, head_dim))
        else torch.empty((bsz, h_q, q_len, head_dim), device=q.device, dtype=q.dtype)
    )

    if HAS_TRITON and q.is_cuda and head_dim == 64 and half_d == 32:
        _fused_rope_write_kv_kernel[(bsz * q_len, h_q + h_kv)](
            q,
            k,
            v,
            cos_table,
            sin_table,
            seqlens_in,
            q_out,
            k_cache,
            v_cache,
            q.stride(0),
            q.stride(1),
            q.stride(2),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            cos_table.stride(0),
            sin_table.stride(0),
            q_out.stride(0),
            q_out.stride(1),
            q_out.stride(2),
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            q_len,
            h_q,
            cap,
            max_seq,
            int(ring_cap),
            HALF_D=32,
            num_warps=2,
        )
        return q_out, k_cache[:bsz], v_cache[:bsz], total_lens

    # Eager fallback
    q_offs = torch.arange(q_len, device=q.device, dtype=torch.long)
    pos = (seqlens_in[:bsz].to(torch.long).unsqueeze(1) + q_offs.unsqueeze(0)).clamp(0, max_seq - 1)
    cos = cos_table[pos].unsqueeze(1)[..., :half_d]
    sin = sin_table[pos].unsqueeze(1)[..., :half_d]
    qt = q.transpose(1, 2).float()
    kt = k.transpose(1, 2).float()
    q_rot = torch.cat((qt[..., :half_d] * cos - qt[..., half_d:] * sin, qt[..., half_d:] * cos + qt[..., :half_d] * sin), dim=-1).to(q.dtype)
    k_rot = torch.cat((kt[..., :half_d] * cos - kt[..., half_d:] * sin, kt[..., half_d:] * cos + kt[..., :half_d] * sin), dim=-1).to(k.dtype)
    q_out.copy_(q_rot)
    cache_pos = (pos % ring_cap) if ring_cap > 0 else pos.clamp(0, cap - 1)
    idx = cache_pos.unsqueeze(1).unsqueeze(-1).expand(bsz, h_kv, q_len, head_dim)
    k_cache[:bsz].scatter_(2, idx, k_rot.to(k_cache.dtype))
    v_cache[:bsz].scatter_(2, idx, v.transpose(1, 2).to(v_cache.dtype))
    return q_out, k_cache[:bsz], v_cache[:bsz], total_lens


def gptoss_indirect_moe_slots(
    x: torch.Tensor,  # [M, D] bf16
    topk_ids: torch.Tensor,  # [M, K] int64/int32
    w_gate: torch.Tensor,  # [E, D, I] bf16 (stride(-1) == 1 or stride 2 for interleaved)
    w_up: torch.Tensor,  # [E, D, I] bf16
    w_down: torch.Tensor,  # [E, I, D] bf16
    b_gate: torch.Tensor | None,  # [E, I] or None
    b_up: torch.Tensor | None,  # [E, I] or None
    b_down: torch.Tensor | None,  # [E, D] or None
    alpha: float = 1.702,
    limit: float = 7.0,
    act_buf: torch.Tensor | None = None,  # optional [M*K, I] scratch for CUDA graphs
    out_slots_buf: torch.Tensor | None = None,  # optional [M, K, D] scratch for CUDA graphs
) -> torch.Tensor:
    """Expert-deduplicated Tensor-Core Triton MoE returning per-slot outputs ``[M, K, D]`` with zero atomics."""
    m_tok, d_dim = x.shape
    k_top = topk_ids.shape[1]
    n_slots = m_tok * k_top
    num_experts = w_gate.shape[0]
    inter_dim = w_gate.shape[2]

    if not (HAS_TRITON and x.is_cuda and x.dtype in (torch.bfloat16, torch.float16)):
        return _eager_indirect_moe_slots(x, topk_ids, w_gate, w_up, w_down, b_gate, b_up, b_down, alpha, limit)

    x_c = x if x.is_contiguous() else x.contiguous()
    ids_flat = topk_ids.reshape(-1)
    if not ids_flat.is_contiguous():
        ids_flat = ids_flat.contiguous()

    act = act_buf if (act_buf is not None and act_buf.shape == (n_slots, inter_dim)) else torch.empty(
        (n_slots, inter_dim), device=x.device, dtype=x.dtype
    )
    out_slots = (
        out_slots_buf
        if (out_slots_buf is not None and out_slots_buf.shape == (m_tok, k_top, d_dim))
        else torch.empty((m_tok, k_top, d_dim), device=x.device, dtype=x.dtype)
    )

    has_bg = b_gate is not None
    has_bu = b_up is not None
    has_bd = b_down is not None
    bg_t = b_gate if b_gate is not None else x_c
    bu_t = b_up if b_up is not None else x_c
    bd_t = b_down if b_down is not None else x_c

    out_2d = out_slots.view(n_slots, d_dim)

    # Fast Blackwell Tensor-Core expert-deduplicated path (optimal at 9..16 slots = B=3..4 decode)
    if d_dim >= 64 and inter_dim >= 64 and 9 <= n_slots <= 16:
        block_s = 16
        block_n = 64
        block_k = 64
        num_sb = triton.cdiv(n_slots, block_s)
        _tc_dedup_gu_clamped_glu_kernel[(num_experts, triton.cdiv(inter_dim, block_n), num_sb)](
            x_c,
            ids_flat,
            w_gate,
            w_up,
            bg_t,
            bu_t,
            act,
            x_c.stride(0),
            w_gate.stride(0),
            w_gate.stride(1),
            w_gate.stride(2),
            w_up.stride(0),
            w_up.stride(1),
            w_up.stride(2),
            bg_t.stride(0) if has_bg else 0,
            bg_t.stride(1) if has_bg else 0,
            bu_t.stride(0) if has_bu else 0,
            bu_t.stride(1) if has_bu else 0,
            act.stride(0),
            n_slots,
            d_dim,
            inter_dim,
            float(alpha),
            float(limit),
            K_TOP=k_top,
            HAS_BG=has_bg,
            HAS_BU=has_bu,
            BLOCK_S=block_s,
            BLOCK_K=block_k,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=3,
        )
        _tc_dedup_down_proj_kernel[(num_experts, triton.cdiv(d_dim, block_n), num_sb)](
            act,
            ids_flat,
            w_down,
            bd_t,
            out_2d,
            act.stride(0),
            w_down.stride(0),
            w_down.stride(1),
            w_down.stride(2),
            bd_t.stride(0) if has_bd else 0,
            bd_t.stride(1) if has_bd else 0,
            out_2d.stride(0),
            n_slots,
            inter_dim,
            d_dim,
            HAS_BD=has_bd,
            BLOCK_S=block_s,
            BLOCK_K=block_k,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=3,
        )
        return out_slots

    block_n = 64 if n_slots >= 8 else 32
    block_k = 64
    _indirect_gu_clamped_glu_kernel[(n_slots, triton.cdiv(inter_dim, block_n))](
        x_c,
        ids_flat,
        w_gate,
        w_up,
        bg_t,
        bu_t,
        act,
        x_c.stride(0),
        w_gate.stride(0),
        w_gate.stride(1),
        w_gate.stride(2),
        w_up.stride(0),
        w_up.stride(1),
        w_up.stride(2),
        bg_t.stride(0) if has_bg else 0,
        bg_t.stride(1) if has_bg else 0,
        bu_t.stride(0) if has_bu else 0,
        bu_t.stride(1) if has_bu else 0,
        act.stride(0),
        d_dim,
        inter_dim,
        float(alpha),
        float(limit),
        K_TOP=k_top,
        HAS_BG=has_bg,
        HAS_BU=has_bu,
        BLOCK_K=block_k,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=2,
    )

    _indirect_down_proj_kernel[(n_slots, triton.cdiv(d_dim, block_n))](
        act,
        ids_flat,
        w_down,
        bd_t,
        out_2d,
        act.stride(0),
        w_down.stride(0),
        w_down.stride(1),
        w_down.stride(2),
        bd_t.stride(0) if has_bd else 0,
        bd_t.stride(1) if has_bd else 0,
        out_2d.stride(0),
        inter_dim,
        d_dim,
        HAS_BD=has_bd,
        BLOCK_K=block_k,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=2,
    )
    return out_slots


def gptoss_indirect_moe_forward(
    x: torch.Tensor,  # [M, D]
    topk_ids: torch.Tensor,  # [M, K]
    topk_weights: torch.Tensor,  # [M, K] fp32
    w_gate: torch.Tensor,  # [E, D, I]
    w_up: torch.Tensor,  # [E, D, I]
    w_down: torch.Tensor,  # [E, I, D]
    b_gate: torch.Tensor | None = None,
    b_up: torch.Tensor | None = None,
    b_down: torch.Tensor | None = None,
    alpha: float = 1.702,
    limit: float = 7.0,
) -> torch.Tensor:
    """Standalone indirect active-K-expert MoE forward returning ``[M, D]``."""
    slots = gptoss_indirect_moe_slots(
        x, topk_ids, w_gate, w_up, w_down, b_gate, b_up, b_down, alpha=alpha, limit=limit
    )
    return (slots.float() * topk_weights.float().unsqueeze(-1)).sum(dim=1).to(x.dtype)


def extract_gptoss_moe_weights(
    mlp: torch.nn.Module,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    float,
    float,
]:
    """Extract live ``(w_gate, w_up, w_down, b_gate, b_up, b_down, alpha, limit)`` views from EP or stock GptOssMLP."""
    # EPGptOssMoELayer (grouped_mm layout)
    if hasattr(mlp, "gate_proj_gmm") and hasattr(mlp, "up_proj_gmm"):
        w_gate = mlp.gate_proj_gmm
        w_up = mlp.up_proj_gmm
        w_down = mlp.down_proj
        b_gate = getattr(mlp, "gate_proj_gmm_bias", None)
        b_up = getattr(mlp, "up_proj_gmm_bias", None)
        b_down = getattr(mlp, "down_proj_bias", None)
        glu = getattr(mlp, "_gptoss_glu", None)
        alpha = float(getattr(glu, "alpha", 1.702))
        limit = float(getattr(glu, "limit", 7.0))
        return w_gate, w_up, w_down, b_gate, b_up, b_down, alpha, limit

    # EPGptOssMoELayer (interleaved layout) or stock HF GptOssMLP (.experts)
    container = getattr(mlp, "experts", mlp)
    gu = container.gate_up_proj  # [E, D, 2*I]
    w_gate = gu[..., ::2]
    w_up = gu[..., 1::2]
    w_down = container.down_proj
    gu_b = getattr(container, "gate_up_proj_bias", None)
    b_gate = gu_b[..., ::2] if gu_b is not None else None
    b_up = gu_b[..., 1::2] if gu_b is not None else None
    b_down = getattr(container, "down_proj_bias", None)
    glu = getattr(mlp, "_gptoss_glu", None)
    alpha = float(getattr(container, "alpha", getattr(glu, "alpha", 1.702)))
    limit = float(getattr(container, "limit", getattr(glu, "limit", 7.0)))
    return w_gate, w_up, w_down, b_gate, b_up, b_down, alpha, limit


# --- internal ---


def _eager_indirect_moe_slots(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    w_gate: torch.Tensor,
    w_up: torch.Tensor,
    w_down: torch.Tensor,
    b_gate: torch.Tensor | None,
    b_up: torch.Tensor | None,
    b_down: torch.Tensor | None,
    alpha: float,
    limit: float,
) -> torch.Tensor:
    m_tok, d_dim = x.shape
    k_top = topk_ids.shape[1]
    out = torch.empty((m_tok, k_top, d_dim), device=x.device, dtype=x.dtype)
    for t in range(m_tok):
        xt = x[t].float()
        for k in range(k_top):
            eid = int(topk_ids[t, k].item())
            g = xt @ w_gate[eid].float()
            u = xt @ w_up[eid].float()
            if b_gate is not None:
                g = g + b_gate[eid].float()
            if b_up is not None:
                u = u + b_up[eid].float()
            g = g.clamp(max=limit)
            u = u.clamp(min=-limit, max=limit)
            act = ((u + 1.0) * (g * torch.sigmoid(g * alpha))).to(x.dtype).float()
            dn = act @ w_down[eid].float()
            if b_down is not None:
                dn = dn + b_down[eid].float()
            out[t, k] = dn.to(x.dtype)
    return out


if HAS_TRITON:

    @triton.jit
    def _rmsnorm_kernel(
        X_ptr,
        W_ptr,
        Out_ptr,
        stride_x,
        stride_o,
        D,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        x = tl.load(X_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x * x, axis=0) / D
        rstd = tl.math.rsqrt(mean_sq + eps)
        out = x * rstd * w
        tl.store(Out_ptr + row * stride_o + offs, out.to(Out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _add_rmsnorm_kernel(
        R_ptr,
        Delta_ptr,
        W_ptr,
        HOut_ptr,
        Norm_ptr,
        stride_r,
        stride_d,
        stride_h,
        stride_n,
        D,
        eps,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        r = tl.load(R_ptr + row * stride_r + offs, mask=mask, other=0.0).to(tl.float32)
        d = tl.load(Delta_ptr + row * stride_d + offs, mask=mask, other=0.0).to(tl.float32)
        h = r + d
        tl.store(HOut_ptr + row * stride_h + offs, h.to(HOut_ptr.dtype.element_ty), mask=mask)
        h_q = h.to(HOut_ptr.dtype.element_ty).to(tl.float32)
        w = tl.load(W_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(h_q * h_q, axis=0) / D
        rstd = tl.math.rsqrt(mean_sq + eps)
        tl.store(Norm_ptr + row * stride_n + offs, (h_q * rstd * w).to(Norm_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _moe_combine_add_rmsnorm_kernel(
        R_ptr,
        Slots_ptr,
        Wts_ptr,
        NormW_ptr,
        HOut_ptr,
        Norm_ptr,
        stride_r,
        stride_sm,
        stride_sk,
        stride_wm,
        stride_h,
        stride_n,
        D,
        eps,
        K_TOP: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D
        acc = tl.load(R_ptr + row * stride_r + offs, mask=mask, other=0.0).to(tl.float32)
        for k in tl.static_range(K_TOP):
            wk = tl.load(Wts_ptr + row * stride_wm + k).to(tl.float32)
            sk = tl.load(Slots_ptr + row * stride_sm + k * stride_sk + offs, mask=mask, other=0.0).to(tl.float32)
            acc += wk * sk
        h_bf16 = acc.to(HOut_ptr.dtype.element_ty)
        tl.store(HOut_ptr + row * stride_h + offs, h_bf16, mask=mask)
        hf = h_bf16.to(tl.float32)
        nw = tl.load(NormW_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(hf * hf, axis=0) / D
        rstd = tl.math.rsqrt(mean_sq + eps)
        tl.store(Norm_ptr + row * stride_n + offs, (hf * rstd * nw).to(Norm_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _indirect_gu_clamped_glu_kernel(
        X_ptr,
        TopKIds_ptr,
        WGate_ptr,
        WUp_ptr,
        BGate_ptr,
        BUp_ptr,
        Act_ptr,
        stride_xm,
        stride_ge,
        stride_gk,
        stride_gn,
        stride_ue,
        stride_uk,
        stride_un,
        stride_bge,
        stride_bgn,
        stride_bue,
        stride_bun,
        stride_am,
        D,
        I_DIM,
        alpha,
        limit,
        K_TOP: tl.constexpr,
        HAS_BG: tl.constexpr,
        HAS_BU: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        slot = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        tok = slot // K_TOP
        eid = tl.load(TopKIds_ptr + slot).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < I_DIM

        if HAS_BG:
            acc_g = tl.load(BGate_ptr + eid * stride_bge + offs_n * stride_bgn, mask=n_mask, other=0.0).to(tl.float32)
        else:
            acc_g = tl.zeros([BLOCK_N], dtype=tl.float32)

        if HAS_BU:
            acc_u = tl.load(BUp_ptr + eid * stride_bue + offs_n * stride_bun, mask=n_mask, other=0.0).to(tl.float32)
        else:
            acc_u = tl.zeros([BLOCK_N], dtype=tl.float32)

        x_base = X_ptr + tok * stride_xm
        wg_base = WGate_ptr + eid * stride_ge + offs_n[None, :] * stride_gn
        wu_base = WUp_ptr + eid * stride_ue + offs_n[None, :] * stride_un

        for start_k in range(0, D, BLOCK_K):
            offs_k = start_k + tl.arange(0, BLOCK_K)
            k_mask = offs_k < D
            x_vec = tl.load(x_base + offs_k, mask=k_mask, other=0.0).to(tl.float32)
            kn_mask = k_mask[:, None] & n_mask[None, :]
            wg = tl.load(wg_base + offs_k[:, None] * stride_gk, mask=kn_mask, other=0.0).to(tl.float32)
            wu = tl.load(wu_base + offs_k[:, None] * stride_uk, mask=kn_mask, other=0.0).to(tl.float32)
            acc_g += tl.sum(x_vec[:, None] * wg, axis=0)
            acc_u += tl.sum(x_vec[:, None] * wu, axis=0)

        g_c = tl.minimum(acc_g, limit)
        u_c = tl.minimum(tl.maximum(acc_u, -limit), limit)
        act = (u_c + 1.0) * (g_c * tl.sigmoid(g_c * alpha))
        tl.store(Act_ptr + slot * stride_am + offs_n, act.to(Act_ptr.dtype.element_ty), mask=n_mask)

    @triton.jit
    def _indirect_down_proj_kernel(
        Act_ptr,
        TopKIds_ptr,
        WDown_ptr,
        BDown_ptr,
        Out_ptr,
        stride_am,
        stride_de,
        stride_dk,
        stride_dn,
        stride_bde,
        stride_bdn,
        stride_om,
        I_DIM,
        D,
        HAS_BD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        slot = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        eid = tl.load(TopKIds_ptr + slot).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < D

        if HAS_BD:
            acc = tl.load(BDown_ptr + eid * stride_bde + offs_n * stride_bdn, mask=n_mask, other=0.0).to(tl.float32)
        else:
            acc = tl.zeros([BLOCK_N], dtype=tl.float32)

        a_base = Act_ptr + slot * stride_am
        wd_base = WDown_ptr + eid * stride_de + offs_n[None, :] * stride_dn

        for start_k in range(0, I_DIM, BLOCK_K):
            offs_k = start_k + tl.arange(0, BLOCK_K)
            k_mask = offs_k < I_DIM
            a_vec = tl.load(a_base + offs_k, mask=k_mask, other=0.0).to(tl.float32)
            kn_mask = k_mask[:, None] & n_mask[None, :]
            wd = tl.load(wd_base + offs_k[:, None] * stride_dk, mask=kn_mask, other=0.0).to(tl.float32)
            acc += tl.sum(a_vec[:, None] * wd, axis=0)

        tl.store(Out_ptr + slot * stride_om + offs_n, acc.to(Out_ptr.dtype.element_ty), mask=n_mask)

    @triton.jit
    def _fused_rope_write_kv_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Cos_ptr,
        Sin_ptr,
        Seqlens_ptr,
        QOut_ptr,
        KCache_ptr,
        VCache_ptr,
        sq_b,
        sq_q,
        sq_h,
        sk_b,
        sk_q,
        sk_h,
        sv_b,
        sv_q,
        sv_h,
        sc_0,
        ss_0,
        sqo_b,
        sqo_h,
        sqo_q,
        skc_b,
        skc_h,
        skc_t,
        svc_b,
        svc_h,
        svc_t,
        Q_LEN,
        H_Q,
        CAP,
        MAX_SEQ,
        RING_CAP,
        HALF_D: tl.constexpr,
    ):
        bq = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1).to(tl.int64)
        b = bq // Q_LEN
        qi = bq % Q_LEN

        seq_before = tl.load(Seqlens_ptr + b).to(tl.int64)
        pos = tl.minimum(seq_before + qi, MAX_SEQ - 1)
        offs = tl.arange(0, HALF_D)
        c = tl.load(Cos_ptr + pos * sc_0 + offs).to(tl.float32)
        s = tl.load(Sin_ptr + pos * ss_0 + offs).to(tl.float32)

        if h < H_Q:
            q_base = Q_ptr + b * sq_b + qi * sq_q + h * sq_h
            x1 = tl.load(q_base + offs).to(tl.float32)
            x2 = tl.load(q_base + HALF_D + offs).to(tl.float32)
            o1 = x1 * c - x2 * s
            o2 = x2 * c + x1 * s
            qo_base = QOut_ptr + b * sqo_b + h * sqo_h + qi * sqo_q
            tl.store(qo_base + offs, o1.to(QOut_ptr.dtype.element_ty))
            tl.store(qo_base + HALF_D + offs, o2.to(QOut_ptr.dtype.element_ty))
        else:
            kh = h - H_Q
            k_base = K_ptr + b * sk_b + qi * sk_q + kh * sk_h
            v_base = V_ptr + b * sv_b + qi * sv_q + kh * sv_h
            k1 = tl.load(k_base + offs).to(tl.float32)
            k2 = tl.load(k_base + HALF_D + offs).to(tl.float32)
            ok1 = k1 * c - k2 * s
            ok2 = k2 * c + k1 * s
            v1 = tl.load(v_base + offs)
            v2 = tl.load(v_base + HALF_D + offs)
            cache_pos = (pos % RING_CAP) if RING_CAP > 0 else tl.minimum(pos, CAP - 1)
            kc_base = KCache_ptr + b * skc_b + kh * skc_h + cache_pos * skc_t
            vc_base = VCache_ptr + b * svc_b + kh * svc_h + cache_pos * svc_t
            tl.store(kc_base + offs, ok1.to(KCache_ptr.dtype.element_ty))
            tl.store(kc_base + HALF_D + offs, ok2.to(KCache_ptr.dtype.element_ty))
            tl.store(vc_base + offs, v1.to(VCache_ptr.dtype.element_ty))
            tl.store(vc_base + HALF_D + offs, v2.to(VCache_ptr.dtype.element_ty))

    @triton.jit
    def _tc_dedup_gu_clamped_glu_kernel(
        X_ptr,
        TopKIds_ptr,
        WGate_ptr,
        WUp_ptr,
        BGate_ptr,
        BUp_ptr,
        Act_ptr,
        stride_xm,
        stride_ge,
        stride_gk,
        stride_gn,
        stride_ue,
        stride_uk,
        stride_un,
        stride_bge,
        stride_bgn,
        stride_bue,
        stride_bun,
        stride_am,
        N_SLOTS,
        D,
        I_DIM,
        alpha,
        limit,
        K_TOP: tl.constexpr,
        HAS_BG: tl.constexpr,
        HAS_BU: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        eid = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        pid_sb = tl.program_id(2).to(tl.int64)

        offs_s = pid_sb * BLOCK_S + tl.arange(0, BLOCK_S)
        s_in = offs_s < N_SLOTS
        slot_eids = tl.load(TopKIds_ptr + offs_s, mask=s_in, other=-1).to(tl.int64)
        match = s_in & (slot_eids == eid)
        if tl.sum(match.to(tl.int32), axis=0) == 0:
            return

        tok_ids = (offs_s // K_TOP).to(tl.int64)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < I_DIM

        acc_g = tl.zeros([BLOCK_S, BLOCK_N], dtype=tl.float32)
        acc_u = tl.zeros([BLOCK_S, BLOCK_N], dtype=tl.float32)
        wg_base = WGate_ptr + eid * stride_ge + offs_n[None, :] * stride_gn
        wu_base = WUp_ptr + eid * stride_ue + offs_n[None, :] * stride_un

        for start_k in range(0, D, BLOCK_K):
            offs_k = start_k + tl.arange(0, BLOCK_K)
            k_mask = offs_k < D
            x_tile = tl.load(
                X_ptr + tok_ids[:, None] * stride_xm + offs_k[None, :],
                mask=match[:, None] & k_mask[None, :],
                other=0.0,
            )
            kn_mask = k_mask[:, None] & n_mask[None, :]
            wg = tl.load(wg_base + offs_k[:, None] * stride_gk, mask=kn_mask, other=0.0)
            wu = tl.load(wu_base + offs_k[:, None] * stride_uk, mask=kn_mask, other=0.0)
            acc_g = tl.dot(x_tile, wg, acc_g)
            acc_u = tl.dot(x_tile, wu, acc_u)

        if HAS_BG:
            bg = tl.load(BGate_ptr + eid * stride_bge + offs_n * stride_bgn, mask=n_mask, other=0.0).to(tl.float32)
            acc_g = acc_g + bg[None, :]
        if HAS_BU:
            bu = tl.load(BUp_ptr + eid * stride_bue + offs_n * stride_bun, mask=n_mask, other=0.0).to(tl.float32)
            acc_u = acc_u + bu[None, :]

        g_c = tl.minimum(acc_g, limit)
        u_c = tl.minimum(tl.maximum(acc_u, -limit), limit)
        act = (u_c + 1.0) * (g_c * tl.sigmoid(g_c * alpha))
        tl.store(
            Act_ptr + offs_s[:, None] * stride_am + offs_n[None, :],
            act.to(Act_ptr.dtype.element_ty),
            mask=match[:, None] & n_mask[None, :],
        )

    @triton.jit
    def _tc_dedup_down_proj_kernel(
        Act_ptr,
        TopKIds_ptr,
        WDown_ptr,
        BDown_ptr,
        Out_ptr,
        stride_am,
        stride_de,
        stride_dk,
        stride_dn,
        stride_bde,
        stride_bdn,
        stride_om,
        N_SLOTS,
        I_DIM,
        D,
        HAS_BD: tl.constexpr,
        BLOCK_S: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        eid = tl.program_id(0).to(tl.int64)
        pid_n = tl.program_id(1).to(tl.int64)
        pid_sb = tl.program_id(2).to(tl.int64)

        offs_s = pid_sb * BLOCK_S + tl.arange(0, BLOCK_S)
        s_in = offs_s < N_SLOTS
        slot_eids = tl.load(TopKIds_ptr + offs_s, mask=s_in, other=-1).to(tl.int64)
        match = s_in & (slot_eids == eid)
        if tl.sum(match.to(tl.int32), axis=0) == 0:
            return

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        n_mask = offs_n < D
        acc = tl.zeros([BLOCK_S, BLOCK_N], dtype=tl.float32)
        wd_base = WDown_ptr + eid * stride_de + offs_n[None, :] * stride_dn

        for start_k in range(0, I_DIM, BLOCK_K):
            offs_k = start_k + tl.arange(0, BLOCK_K)
            k_mask = offs_k < I_DIM
            a_tile = tl.load(
                Act_ptr + offs_s[:, None] * stride_am + offs_k[None, :],
                mask=match[:, None] & k_mask[None, :],
                other=0.0,
            )
            kn_mask = k_mask[:, None] & n_mask[None, :]
            wd = tl.load(wd_base + offs_k[:, None] * stride_dk, mask=kn_mask, other=0.0)
            acc = tl.dot(a_tile, wd, acc)

        if HAS_BD:
            bd = tl.load(BDown_ptr + eid * stride_bde + offs_n * stride_bdn, mask=n_mask, other=0.0).to(tl.float32)
            acc = acc + bd[None, :]

        tl.store(
            Out_ptr + offs_s[:, None] * stride_om + offs_n[None, :],
            acc.to(Out_ptr.dtype.element_ty),
            mask=match[:, None] & n_mask[None, :],
        )
