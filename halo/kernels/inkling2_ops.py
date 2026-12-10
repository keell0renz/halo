"""Fused Triton forward and backward kernels for Inkling 2's short convolutions, RMSNorm, and gated output projection."""

from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import inkling2_fused_glu
from halo.kernels.grouped_mm import warm_grouped_mm_kernels

try:
    import triton
    import triton.language as tl
    from triton.language.extra.libdevice import tanh as tl_tanh

    HAS_TRITON = True
except ImportError:
    triton: Any = None
    tl: Any = None
    tl_tanh: Any = None
    HAS_TRITON = False

_warmed_ops_keys: set[tuple[int, torch.dtype]] = set()


def inkling2_gated_mul(attn_output: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
    """Compute ``(attn_output.float() * sigmoid(gate_logits.float())).to(attn_output.dtype)`` without FP32 intermediates."""
    if not inkling2_fused_glu():
        return (attn_output.float() * torch.sigmoid(gate_logits.float())).to(attn_output.dtype)
    return _Inkling2GatedMulFn.apply(attn_output, gate_logits)


def inkling2_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor | None,
    eps: float,
) -> torch.Tensor:
    """Fused FP32-accumulated weighted or unweighted RMSNorm preserving ``hidden_states.dtype``."""
    if not inkling2_fused_glu() or hidden_states.shape[-1] > 8192:
        return _eager_rms_norm(hidden_states, weight, eps)
    return _Inkling2RMSNormFn.apply(hidden_states, weight, float(eps))


def inkling2_l2_clip(
    hidden_states: torch.Tensor,
    scale: torch.Tensor | None,
    threshold: float,
) -> torch.Tensor:
    """Fused FP32 L2-norm clip ``(u * clamp(threshold / (||u||_2 + 1e-6), max=1.0)).to(dtype)`` where ``u = x * scale``."""
    if not inkling2_fused_glu() or hidden_states.shape[-1] > 8192:
        return _eager_l2_clip(hidden_states, scale, float(threshold))
    return _Inkling2L2ClipFn.apply(hidden_states, scale, float(threshold))


def inkling2_sink_scale_transpose(
    out_packed: torch.Tensor,  # [1, H, B * L, D]
    lse_packed: torch.Tensor,  # [1, H, B * L] float32
    sinks: torch.Tensor,  # [B, H, L, 1]
    batch: int,
    length: int,
) -> torch.Tensor:
    """Fuse ``(out * sigmoid(lse - sink)).to(out.dtype)`` and reshape/transpose to contiguous ``[B, L, H, D]``."""
    if not inkling2_fused_glu() or out_packed.dtype == torch.float32:
        _, h_cnt, _, d_dim = out_packed.shape
        out_bhld = out_packed.view(h_cnt, batch, length, d_dim).permute(1, 0, 2, 3)
        lse_bhl = lse_packed.view(h_cnt, batch, length).permute(1, 0, 2)
        sink_share = torch.sigmoid(lse_bhl - sinks.squeeze(-1).float())
        return (out_bhld.float() * sink_share.unsqueeze(-1)).to(out_packed.dtype).transpose(1, 2).contiguous()
    return _Inkling2SinkScaleTransposeFn.apply(out_packed, lse_packed, sinks, int(batch), int(length))


def inkling2_short_conv_k4(
    hidden_states: torch.Tensor,  # [B, L, D]
    weight_3d: torch.Tensor,  # [D, 1, 4]
    bias: torch.Tensor | None,  # [D] or None
    conv_mask: torch.Tensor | None,  # [B, L] or None
    doc_positions: torch.Tensor | None,  # [L] when B == 1 packed row, else None
    scale_output: bool = True,
) -> torch.Tensor:
    """Fused ``K=4`` causal depthwise short convolution directly on ``[B, L, D]`` without 3D FP32 transposes."""
    inv_scale = (1.0 / math.sqrt(5.0)) if scale_output else 1.0
    if not inkling2_fused_glu():
        return _eager_short_conv_k4(hidden_states, weight_3d, bias, conv_mask, doc_positions, inv_scale)
    return _Inkling2ShortConvK4Fn.apply(hidden_states, weight_3d, bias, conv_mask, doc_positions, inv_scale)


@torch.no_grad()
def inkling2_short_conv_k4_bwd_dx(
    grad_out: torch.Tensor,  # [B, L, D]
    weight_3d: torch.Tensor,  # [D, 1, 4]
    conv_mask: torch.Tensor | None,  # [B, L] or None
    doc_positions: torch.Tensor | None,  # [L] when B == 1 packed row, else None
    scale_output: bool = True,
) -> torch.Tensor:
    """Exact ``dX`` for a frozen ``K=4`` depthwise short convolution without needing forward input ``X``."""
    inv_scale = (1.0 / math.sqrt(5.0)) if scale_output else 1.0
    dyc = grad_out.contiguous()
    wc = weight_3d.contiguous()
    mc = None if conv_mask is None else conv_mask.contiguous()
    pc = None if doc_positions is None else doc_positions.contiguous()
    return _short_conv_k4_bwd_dx_impl(dyc, wc, mc, pc, inv_scale)


def inkling2_dynamic_short_conv_k4(
    hidden_states: torch.Tensor,  # [B, L, H * Dh]
    dyn_weights: torch.Tensor,  # [B, L, H * 4]
    static_weight: torch.Tensor,  # [4, H * Dh]
    num_heads: int,
    conv_mask: torch.Tensor | None,  # [B, L] or None
    doc_positions: torch.Tensor | None,  # [L] when B == 1 packed row, else None
) -> torch.Tensor:
    """Fused ``K=4`` dynamic per-head short convolution eliminating 5D ``[B, L, H, Dh, 4]`` FP32 materialization."""
    if not inkling2_fused_glu():
        return _eager_dynamic_short_conv_k4(
            hidden_states, dyn_weights, static_weight, num_heads, conv_mask, doc_positions
        )
    return _Inkling2DynamicShortConvK4Fn.apply(
        hidden_states, dyn_weights, static_weight, int(num_heads), conv_mask, doc_positions
    )


def inkling2_attn_residual(
    block_states: torch.Tensor,  # [..., K_prev, D]
    partial_block_states: torch.Tensor,  # [..., D]
    queries: torch.Tensor,  # [Q, D]
    eps: float,
) -> torch.Tensor:
    """Fused unweighted-RMSNorm + online-softmax block/message attention residual returning ``[..., Q, D]`` float32."""
    d_dim = partial_block_states.shape[-1]
    k_prev = block_states.shape[-2]
    q_cnt = queries.shape[0]
    if (
        not inkling2_fused_glu()
        or not partial_block_states.is_cuda
        or d_dim > 8192
        or k_prev > 15
        or q_cnt < 1
        or q_cnt > 8
    ):
        return _eager_attn_residual(block_states, partial_block_states, queries, float(eps))
    return _Inkling2AttnResidualFn.apply(block_states, partial_block_states, queries, float(eps))


def inkling2_dual_rms_norm_cat(
    hidden_states: torch.Tensor,  # [..., D]
    message: torch.Tensor,  # [..., D]
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Fuse ``torch.cat([norm(h.float()), norm(m.float())], dim=-1).to(out_dtype)`` into one ``[..., 2 * D]`` pass."""
    if not inkling2_fused_glu() or not hidden_states.is_cuda or hidden_states.shape[-1] > 8192:
        return _eager_dual_rms_norm_cat(hidden_states, message, float(eps), out_dtype)
    return _Inkling2DualRMSNormCatFn.apply(hidden_states, message, float(eps), out_dtype)


def inkling2_message_gate_blend(
    hidden_states: torch.Tensor,  # [..., D]
    message: torch.Tensor,  # [..., D]
    forget_logits: torch.Tensor,  # [..., D]
    msg_logits: torch.Tensor,  # [..., D]
) -> torch.Tensor:
    """Fuse ``(1 - tanh(forget_logits)) * hidden_states.float() + tanh(msg_logits) * message.float()`` in float32."""
    if not inkling2_fused_glu() or not hidden_states.is_cuda:
        return _eager_message_gate_blend(hidden_states, message, forget_logits, msg_logits)
    return _Inkling2MessageGateBlendFn.apply(hidden_states, message, forget_logits, msg_logits)


def warm_inkling2_ops_kernels(model: nn.Module, *, dtype: torch.dtype) -> None:
    """Pre-compile Triton gated-mul, RMSNorm, residual-attention, message-gate, and K=4 short-convolution kernels."""
    if not (HAS_TRITON and torch.cuda.is_available() and inkling2_fused_glu()):
        return
    model_type = getattr(getattr(model, "config", None), "model_type", "") or ""
    if "inkling2" not in model_type:
        return
    dev_idx = torch.cuda.current_device()
    key = (dev_idx, dtype)
    if key in _warmed_ops_keys:
        return
    _warmed_ops_keys.add(key)
    dev = torch.device("cuda", dev_idx)
    x = torch.zeros((1, 16, 2304), device=dev, dtype=dtype, requires_grad=True)
    g = torch.zeros((1, 16, 2304), device=dev, dtype=dtype, requires_grad=True)
    w_norm = torch.ones((2304,), device=dev, dtype=dtype, requires_grad=True)
    w_conv = torch.zeros((2304, 1, 4), device=dev, dtype=dtype, requires_grad=True)
    x_kv = torch.zeros((1, 16, 1024), device=dev, dtype=dtype, requires_grad=True)
    dw = torch.zeros((1, 16, 32), device=dev, dtype=dtype, requires_grad=True)
    sw = torch.zeros((4, 1024), device=dev, dtype=dtype, requires_grad=False)
    y1 = inkling2_gated_mul(x, g)
    y2 = inkling2_rms_norm(y1, w_norm, 1e-6)
    y3 = inkling2_short_conv_k4(y2, w_conv, None, None, None, scale_output=True)
    y4 = inkling2_dynamic_short_conv_k4(x_kv, dw, sw, 8, None, None)
    x_qh = torch.zeros((1, 16, 24, 128), device=dev, dtype=dtype, requires_grad=True)
    s_qh = torch.ones((24, 128), device=dev, dtype=dtype, requires_grad=True)
    y5 = inkling2_l2_clip(x_qh, s_qh, 10.0)
    o_pk = torch.zeros((1, 24, 16, 128), device=dev, dtype=dtype, requires_grad=True)
    lse_pk = torch.zeros((1, 24, 16), device=dev, dtype=torch.float32, requires_grad=True)
    snk = torch.zeros((1, 24, 16, 1), device=dev, dtype=dtype, requires_grad=True)
    y6 = inkling2_sink_scale_transpose(o_pk, lse_pk, snk, 1, 16)
    blk = torch.zeros((1, 16, 2, 2304), device=dev, dtype=dtype, requires_grad=True)
    part_f32 = torch.zeros((1, 16, 2304), device=dev, dtype=torch.float32, requires_grad=True)
    q1 = torch.zeros((1, 2304), device=dev, dtype=torch.float32, requires_grad=True)
    q3 = torch.zeros((3, 2304), device=dev, dtype=torch.float32, requires_grad=True)
    q4 = torch.zeros((4, 2304), device=dev, dtype=torch.float32, requires_grad=True)
    yr1 = inkling2_attn_residual(blk, x, q1, 1e-6)
    yr1_f = inkling2_attn_residual(blk, part_f32, q1, 1e-6)
    yr3 = inkling2_attn_residual(blk, x, q3, 1e-6)
    yr4 = inkling2_attn_residual(blk, x, q4, 1e-6)
    ycat = inkling2_dual_rms_norm_cat(part_f32, yr1_f.squeeze(-2), 1e-6, dtype)
    fg_l = torch.zeros((1, 16, 2304), device=dev, dtype=torch.float32, requires_grad=True)
    mg_l = torch.zeros((1, 16, 2304), device=dev, dtype=torch.float32, requires_grad=True)
    yblend = inkling2_message_gate_blend(part_f32, yr1_f.squeeze(-2), fg_l, mg_l)
    (
        y3.sum()
        + y4.sum()
        + y5.sum()
        + y6.sum()
        + yr1.sum()
        + yr3.sum()
        + yr4.sum()
        + ycat.float().sum()
        + yblend.sum()
    ).backward()
    warm_grouped_mm_kernels(dev, dtype=dtype)


# --- internal ---


def _eager_rms_norm(hidden_states: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
    in_dtype = hidden_states.dtype
    xf = hidden_states.float()
    normed = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    if weight is not None:
        normed = weight.float() * normed
    return normed.to(in_dtype)


def _eager_attn_residual(
    block_states: torch.Tensor,
    partial_block_states: torch.Tensor,
    queries: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    stacked = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked = stacked * torch.rsqrt(stacked.square().mean(-1, keepdim=True) + eps)
    d_dim = stacked.shape[-1]
    q_f = queries.float().view(-1, d_dim)
    weights = (stacked @ q_f.T * (d_dim**-0.5)).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked


def _eager_dual_rms_norm_cat(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    eps: float,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    hf, mf = hidden_states.float(), message.float()
    hn = hf * torch.rsqrt(hf.square().mean(-1, keepdim=True) + eps)
    mn = mf * torch.rsqrt(mf.square().mean(-1, keepdim=True) + eps)
    return torch.cat([hn, mn], dim=-1).to(out_dtype)


def _eager_message_gate_blend(
    hidden_states: torch.Tensor,
    message: torch.Tensor,
    forget_logits: torch.Tensor,
    msg_logits: torch.Tensor,
) -> torch.Tensor:
    hf, mf = hidden_states.float(), message.float()
    fg = torch.tanh(forget_logits.float())
    mg = torch.tanh(msg_logits.float())
    return (1.0 - fg) * hf + mg * mf


def _as_3d_blocks(t: torch.Tensor, n_tokens: int, k_prev: int, d_dim: int) -> torch.Tensor:
    if k_prev == 0:
        return t
    if t.stride(-1) != 1:
        return t.contiguous().view(n_tokens, k_prev, d_dim)
    # Zero-copy view for prefix slices ``buf[:, :, :k_prev, :]`` of a contiguous ``[B, L, K_cap, D]`` buffer.
    if t.ndim == 4 and t.stride(0) == t.shape[1] * t.stride(1):
        return t.as_strided((n_tokens, k_prev, d_dim), (t.stride(1), t.stride(2), 1))
    try:
        return t.view(n_tokens, k_prev, d_dim)
    except RuntimeError:
        return t.contiguous().view(n_tokens, k_prev, d_dim)


def _as_2d_rows(t: torch.Tensor, n_tokens: int, d_dim: int) -> torch.Tensor:
    if t.stride(-1) != 1:
        return t.contiguous().view(n_tokens, d_dim)
    try:
        return t.view(n_tokens, d_dim)
    except RuntimeError:
        return t.contiguous().view(n_tokens, d_dim)


def _eager_l2_clip(hidden_states: torch.Tensor, scale: torch.Tensor | None, threshold: float) -> torch.Tensor:
    in_dtype = hidden_states.dtype
    uf = hidden_states.float() * scale.float() if scale is not None else hidden_states.float()
    norm = torch.linalg.vector_norm(uf, dim=-1, keepdim=True)
    return (uf * (threshold / (norm + 1e-6)).clamp(max=1.0)).to(in_dtype)


def _resolve_l2_scale_layout(x_shape: tuple[int, ...], scale: torch.Tensor) -> tuple[int, int] | None:
    n_cols = x_shape[-1]
    if scale.numel() == 1:
        return (1, 1)
    if scale.numel() == n_cols and scale.shape[-1] == n_cols:
        return (1, n_cols)
    if len(x_shape) >= 2:
        h = x_shape[-2]
        if scale.numel() == h and scale.shape[-1] == 1:
            return (h, 1)
        if scale.numel() == h * n_cols and scale.shape[-1] == n_cols:
            return (h, n_cols)
    return None


def _eager_short_conv_k4(
    hidden_states: torch.Tensor,
    weight_3d: torch.Tensor,
    bias: torch.Tensor | None,
    conv_mask: torch.Tensor | None,
    doc_positions: torch.Tensor | None,
    inv_scale: float,
) -> torch.Tensor:
    in_dtype = hidden_states.dtype
    bsz, seq_len, dim = hidden_states.shape
    xf = hidden_states.float()
    masked = xf * conv_mask.to(xf.dtype).unsqueeze(-1) if conv_mask is not None else xf
    w = weight_3d.squeeze(1).float()  # [D, 4], index 3-lag -> lag
    acc = bias.float().view(1, 1, dim).expand(bsz, seq_len, dim).clone() if bias is not None else torch.zeros_like(xf)
    for lag in range(4):
        if lag == 0:
            shifted = masked
        elif seq_len > lag:
            shifted = F.pad(masked[:, :-lag, :], (0, 0, lag, 0))
        else:
            continue
        if doc_positions is not None and lag > 0:
            reach = (doc_positions >= lag).to(xf.dtype).view(1, seq_len, 1)
            shifted = shifted * reach
        acc = acc + shifted * w[:, 3 - lag].view(1, 1, dim)
    return ((acc + xf) * inv_scale).to(in_dtype)


def _eager_dynamic_short_conv_k4(
    hidden_states: torch.Tensor,
    dyn_weights: torch.Tensor,
    static_weight: torch.Tensor,
    num_heads: int,
    conv_mask: torch.Tensor | None,
    doc_positions: torch.Tensor | None,
) -> torch.Tensor:
    in_dtype = hidden_states.dtype
    bsz, seq_len, c_dim = hidden_states.shape
    head_dim = c_dim // num_heads
    xf = hidden_states.float()
    masked = (xf * conv_mask.to(xf.dtype).unsqueeze(-1) if conv_mask is not None else xf).view(
        bsz, seq_len, num_heads, head_dim
    )
    sw = static_weight.float().view(4, num_heads, head_dim)  # [4, H, Dh]
    dw = dyn_weights.float().view(bsz, seq_len, num_heads, 4)  # [B, L, H, 4]
    acc = torch.zeros_like(masked)
    for lag in range(4):
        if lag == 0:
            shifted = masked
        elif seq_len > lag:
            shifted = F.pad(masked[:, :-lag, :, :], (0, 0, 0, 0, lag, 0))
        else:
            continue
        w_lag = sw[lag].view(1, 1, num_heads, head_dim) + dw[:, :, :, lag].unsqueeze(-1)
        if doc_positions is not None and lag > 0:
            w_lag = w_lag * (doc_positions >= lag).to(xf.dtype).view(1, seq_len, 1, 1)
        acc = acc + shifted * w_lag
    out = (acc.reshape(bsz, seq_len, c_dim) + xf) * (1.0 / 3.0)
    return out.to(in_dtype)


if HAS_TRITON:

    @triton.jit
    def _gated_mul_fwd_kernel(X_ptr, G_ptr, Y_ptr, n_el, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_el
        x = tl.load(X_ptr + offs, mask=m, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + offs, mask=m, other=0.0).to(tl.float32)
        y = x * tl.sigmoid(g)
        tl.store(Y_ptr + offs, y.to(Y_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _gated_mul_bwd_kernel(X_ptr, G_ptr, DY_ptr, DX_ptr, DG_ptr, n_el, BLOCK: tl.constexpr):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        m = offs < n_el
        x = tl.load(X_ptr + offs, mask=m, other=0.0).to(tl.float32)
        g = tl.load(G_ptr + offs, mask=m, other=0.0).to(tl.float32)
        dy = tl.load(DY_ptr + offs, mask=m, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        dx = dy * sig
        dg = dy * x * sig * (1.0 - sig)
        tl.store(DX_ptr + offs, dx.to(DX_ptr.dtype.element_ty), mask=m)
        tl.store(DG_ptr + offs, dg.to(DG_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _rms_norm_fwd_kernel(
        X_ptr,
        W_ptr,
        Y_ptr,
        Rstd_ptr,
        stride_row,
        n_cols,
        eps,
        HAS_WEIGHT: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N)
        m = cols < n_cols
        x = tl.load(X_ptr + row * stride_row + cols, mask=m, other=0.0).to(tl.float32)
        var = tl.sum(x * x, axis=0) / n_cols
        rstd = tl.rsqrt(var + eps)
        tl.store(Rstd_ptr + row, rstd)
        y = x * rstd
        if HAS_WEIGHT:
            w = tl.load(W_ptr + cols, mask=m, other=0.0).to(tl.float32)
            y = y * w
        tl.store(Y_ptr + row * stride_row + cols, y.to(Y_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _rms_norm_bwd_dx_kernel(
        X_ptr,
        W_ptr,
        DY_ptr,
        Rstd_ptr,
        DX_ptr,
        DW_part_ptr,
        stride_row,
        n_rows,
        n_cols,
        HAS_WEIGHT: tl.constexpr,
        COMPUTE_DW: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_N)
        m = cols < n_cols
        if HAS_WEIGHT:
            w = tl.load(W_ptr + cols, mask=m, other=0.0).to(tl.float32)
        else:
            w = tl.zeros([BLOCK_N], dtype=tl.float32) + 1.0
        dw_acc = tl.zeros([BLOCK_N], dtype=tl.float32)

        for row in range(pid, n_rows, num_progs):
            row_i64 = row.to(tl.int64)
            x = tl.load(X_ptr + row_i64 * stride_row + cols, mask=m, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row_i64 * stride_row + cols, mask=m, other=0.0).to(tl.float32)
            rstd = tl.load(Rstd_ptr + row_i64)
            x_hat = x * rstd
            wdy = dy * w
            c1 = tl.sum(x_hat * wdy, axis=0) / n_cols
            dx = (wdy - x_hat * c1) * rstd
            tl.store(DX_ptr + row_i64 * stride_row + cols, dx.to(DX_ptr.dtype.element_ty), mask=m)
            if COMPUTE_DW:
                dw_acc += dy * x_hat

        if COMPUTE_DW:
            tl.store(DW_part_ptr + pid.to(tl.int64) * n_cols + cols, dw_acc, mask=m)

    @triton.jit
    def _l2_clip_fwd_kernel(
        X_ptr,
        S_ptr,
        Y_ptr,
        Norm_ptr,
        n_cols,
        group_rows,
        threshold,
        HAS_SCALE: tl.constexpr,
        SCALE_COLS_ONE: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK_N)
        m = cols < n_cols
        x = tl.load(X_ptr + row * n_cols + cols, mask=m, other=0.0).to(tl.float32)
        if HAS_SCALE:
            g = row % group_rows
            if SCALE_COLS_ONE:
                s = tl.load(S_ptr + g).to(tl.float32)
            else:
                s = tl.load(S_ptr + g * n_cols + cols, mask=m, other=1.0).to(tl.float32)
            u = x * s
        else:
            u = x
        norm = tl.sqrt(tl.sum(u * u, axis=0))
        tl.store(Norm_ptr + row, norm)
        clip_c = tl.minimum(threshold / (norm + 1e-6), 1.0)
        y = u * clip_c
        tl.store(Y_ptr + row * n_cols + cols, y.to(Y_ptr.dtype.element_ty), mask=m)

    @triton.jit
    def _l2_clip_bwd_kernel(
        X_ptr,
        S_ptr,
        DY_ptr,
        Norm_ptr,
        DX_ptr,
        DS_f32_ptr,
        n_rows,
        n_cols,
        group_rows,
        threshold,
        HAS_SCALE: tl.constexpr,
        SCALE_COLS_ONE: tl.constexpr,
        COMPUTE_DS: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        cols = tl.arange(0, BLOCK_N)
        m = cols < n_cols

        for row in range(pid, n_rows, num_progs):
            row_i64 = row.to(tl.int64)
            x = tl.load(X_ptr + row_i64 * n_cols + cols, mask=m, other=0.0).to(tl.float32)
            dy = tl.load(DY_ptr + row_i64 * n_cols + cols, mask=m, other=0.0).to(tl.float32)
            if HAS_SCALE:
                g = row_i64 % group_rows
                if SCALE_COLS_ONE:
                    s = tl.load(S_ptr + g).to(tl.float32)
                else:
                    s = tl.load(S_ptr + g * n_cols + cols, mask=m, other=1.0).to(tl.float32)
                u = x * s
            else:
                g = tl.zeros([], dtype=tl.int64)
                s = 1.0
                u = x

            norm = tl.load(Norm_ptr + row_i64)
            denom = norm + 1e-6
            ratio = threshold / denom
            if ratio < 1.0:
                dot_dy_u = tl.sum(dy * u, axis=0)
                inv_n_d = 1.0 / tl.maximum(norm * denom, 1e-30)
                du = ratio * (dy - (dot_dy_u * inv_n_d) * u)
            else:
                du = dy

            dx = du * s if HAS_SCALE else du
            tl.store(DX_ptr + row_i64 * n_cols + cols, dx.to(DX_ptr.dtype.element_ty), mask=m)
            if COMPUTE_DS:
                if SCALE_COLS_ONE:
                    tl.atomic_add(DS_f32_ptr + g, tl.sum(du * x, axis=0))
                else:
                    tl.atomic_add(DS_f32_ptr + g * n_cols + cols, du * x, mask=m)

    @triton.jit
    def _sink_scale_transpose_fwd_kernel(
        Out_ptr,
        Lse_ptr,
        Sink_ptr,
        Y_ptr,
        stride_oh,
        stride_om,
        stride_lh,
        stride_sb,
        stride_sh,
        stride_sl,
        length,
        num_heads,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bth = tl.program_id(0).to(tl.int64)
        h = bth % num_heads
        bt = bth // num_heads
        b = bt // length
        t = bt % length

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < HEAD_DIM
        lse_val = tl.load(Lse_ptr + h * stride_lh + bt).to(tl.float32)
        sink_val = tl.load(Sink_ptr + b * stride_sb + h * stride_sh + t * stride_sl).to(tl.float32)
        sig = tl.sigmoid(lse_val - sink_val)

        out_val = tl.load(Out_ptr + h * stride_oh + bt * stride_om + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        y_val = out_val * sig
        tl.store(Y_ptr + (bt * num_heads + h) * HEAD_DIM + d_offs, y_val.to(Y_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _sink_scale_transpose_bwd_kernel(
        Out_ptr,
        Lse_ptr,
        Sink_ptr,
        DY_ptr,
        DOut_ptr,
        DLse_ptr,
        DSink_ptr,
        stride_oh,
        stride_om,
        stride_lh,
        stride_sb,
        stride_sh,
        stride_sl,
        length,
        num_heads,
        HEAD_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bth = tl.program_id(0).to(tl.int64)
        h = bth % num_heads
        bt = bth // num_heads
        b = bt // length
        t = bt % length

        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < HEAD_DIM
        lse_val = tl.load(Lse_ptr + h * stride_lh + bt).to(tl.float32)
        sink_val = tl.load(Sink_ptr + b * stride_sb + h * stride_sh + t * stride_sl).to(tl.float32)
        # Note: when lse_val is -inf (query with no reachable key), sig == 0.0 and lse_val - sink_val == -inf.
        sig = tl.sigmoid(lse_val - sink_val)

        out_val = tl.load(Out_ptr + h * stride_oh + bt * stride_om + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        dy_val = tl.load(DY_ptr + (bt * num_heads + h) * HEAD_DIM + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        dout_val = dy_val * sig
        tl.store(
            DOut_ptr + bt * stride_om + h * stride_oh + d_offs, dout_val.to(DOut_ptr.dtype.element_ty), mask=d_mask
        )

        dot_dy_out = tl.sum(dy_val * out_val, axis=0)
        du = dot_dy_out * sig * (1.0 - sig)
        tl.store(DLse_ptr + h * stride_lh + bt, du)
        tl.store(DSink_ptr + (b * num_heads + h) * length + t, (-du).to(DSink_ptr.dtype.element_ty))

    @triton.jit
    def _short_conv_k4_fwd_kernel(
        X_ptr,
        W_ptr,
        B_ptr,
        Mask_ptr,
        Pos_ptr,
        Y_ptr,
        seq_len,
        dim,
        inv_scale,
        HAS_BIAS: tl.constexpr,
        HAS_MASK: tl.constexpr,
        HAS_POS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        b = bt // seq_len
        t = bt % seq_len
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < dim

        x0 = tl.load(X_ptr + (b * seq_len + t) * dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)
        w0 = tl.load(W_ptr + d_offs * 4 + 3, mask=d_mask, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + d_offs * 4 + 2, mask=d_mask, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + d_offs * 4 + 1, mask=d_mask, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + d_offs * 4 + 0, mask=d_mask, other=0.0).to(tl.float32)

        pos_t = tl.load(Pos_ptr + t).to(tl.int64) if HAS_POS else t
        m0 = (tl.load(Mask_ptr + b * seq_len + t) != 0) if HAS_MASK else True
        acc = tl.where(m0, x0 * w0, 0.0)
        if HAS_BIAS:
            acc += tl.load(B_ptr + d_offs, mask=d_mask, other=0.0).to(tl.float32)

        if t >= 1 and pos_t >= 1:
            m1 = (tl.load(Mask_ptr + b * seq_len + (t - 1)) != 0) if HAS_MASK else True
            if m1:
                x1 = tl.load(X_ptr + (b * seq_len + (t - 1)) * dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                acc += x1 * w1
        if t >= 2 and pos_t >= 2:
            m2 = (tl.load(Mask_ptr + b * seq_len + (t - 2)) != 0) if HAS_MASK else True
            if m2:
                x2 = tl.load(X_ptr + (b * seq_len + (t - 2)) * dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                acc += x2 * w2
        if t >= 3 and pos_t >= 3:
            m3 = (tl.load(Mask_ptr + b * seq_len + (t - 3)) != 0) if HAS_MASK else True
            if m3:
                x3 = tl.load(X_ptr + (b * seq_len + (t - 3)) * dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                acc += x3 * w3

        out = (acc + x0) * inv_scale
        tl.store(Y_ptr + (b * seq_len + t) * dim + d_offs, out.to(Y_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _short_conv_k4_bwd_dx_kernel(
        DY_ptr,
        W_ptr,
        Mask_ptr,
        Pos_ptr,
        DX_ptr,
        seq_len,
        dim,
        inv_scale,
        HAS_MASK: tl.constexpr,
        HAS_POS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        b = bt // seq_len
        s = bt % seq_len
        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < dim

        g0 = tl.load(DY_ptr + (b * seq_len + s) * dim + d_offs, mask=d_mask, other=0.0).to(tl.float32) * inv_scale
        valid_s = (tl.load(Mask_ptr + b * seq_len + s) != 0) if HAS_MASK else True
        if not valid_s:
            tl.store(DX_ptr + (b * seq_len + s) * dim + d_offs, g0.to(DX_ptr.dtype.element_ty), mask=d_mask)
            return

        w0 = tl.load(W_ptr + d_offs * 4 + 3, mask=d_mask, other=0.0).to(tl.float32)
        w1 = tl.load(W_ptr + d_offs * 4 + 2, mask=d_mask, other=0.0).to(tl.float32)
        w2 = tl.load(W_ptr + d_offs * 4 + 1, mask=d_mask, other=0.0).to(tl.float32)
        w3 = tl.load(W_ptr + d_offs * 4 + 0, mask=d_mask, other=0.0).to(tl.float32)

        dx = g0 + g0 * w0
        if s + 1 < seq_len:
            p1 = tl.load(Pos_ptr + (s + 1)).to(tl.int64) if HAS_POS else (s + 1)
            if p1 >= 1:
                g1 = tl.load(DY_ptr + (b * seq_len + (s + 1)) * dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                dx += (g1 * inv_scale) * w1
        if s + 2 < seq_len:
            p2 = tl.load(Pos_ptr + (s + 2)).to(tl.int64) if HAS_POS else (s + 2)
            if p2 >= 2:
                g2 = tl.load(DY_ptr + (b * seq_len + (s + 2)) * dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                dx += (g2 * inv_scale) * w2
        if s + 3 < seq_len:
            p3 = tl.load(Pos_ptr + (s + 3)).to(tl.int64) if HAS_POS else (s + 3)
            if p3 >= 3:
                g3 = tl.load(DY_ptr + (b * seq_len + (s + 3)) * dim + d_offs, mask=d_mask, other=0.0).to(tl.float32)
                dx += (g3 * inv_scale) * w3

        tl.store(DX_ptr + (b * seq_len + s) * dim + d_offs, dx.to(DX_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _dyn_short_conv_k4_fwd_kernel(
        X_ptr,
        DW_ptr,
        SW_ptr,
        Mask_ptr,
        Pos_ptr,
        Y_ptr,
        seq_len,
        num_heads,
        head_dim: tl.constexpr,
        HAS_MASK: tl.constexpr,
        HAS_POS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bth = tl.program_id(0).to(tl.int64)
        pid_d = tl.program_id(1)
        h = bth % num_heads
        bt = bth // num_heads
        b = bt // seq_len
        t = bt % seq_len
        c_dim = num_heads * head_dim

        d_offs = pid_d * BLOCK_D + tl.arange(0, BLOCK_D)
        d_mask = d_offs < head_dim
        ch_offs = h * head_dim + d_offs

        dw_base = (bt * num_heads + h) * 4
        w0 = tl.load(SW_ptr + 0 * c_dim + ch_offs, mask=d_mask, other=0.0).to(tl.float32) + tl.load(
            DW_ptr + dw_base + 0
        ).to(tl.float32)
        w1 = tl.load(SW_ptr + 1 * c_dim + ch_offs, mask=d_mask, other=0.0).to(tl.float32) + tl.load(
            DW_ptr + dw_base + 1
        ).to(tl.float32)
        w2 = tl.load(SW_ptr + 2 * c_dim + ch_offs, mask=d_mask, other=0.0).to(tl.float32) + tl.load(
            DW_ptr + dw_base + 2
        ).to(tl.float32)
        w3 = tl.load(SW_ptr + 3 * c_dim + ch_offs, mask=d_mask, other=0.0).to(tl.float32) + tl.load(
            DW_ptr + dw_base + 3
        ).to(tl.float32)

        x0 = tl.load(X_ptr + (b * seq_len + t) * c_dim + ch_offs, mask=d_mask, other=0.0).to(tl.float32)
        pos_t = tl.load(Pos_ptr + t).to(tl.int64) if HAS_POS else t
        m0 = (tl.load(Mask_ptr + b * seq_len + t) != 0) if HAS_MASK else True
        acc = tl.where(m0, x0 * w0, 0.0)

        if t >= 1 and pos_t >= 1:
            m1 = (tl.load(Mask_ptr + b * seq_len + (t - 1)) != 0) if HAS_MASK else True
            if m1:
                x1 = tl.load(X_ptr + (b * seq_len + (t - 1)) * c_dim + ch_offs, mask=d_mask, other=0.0).to(tl.float32)
                acc += x1 * w1
        if t >= 2 and pos_t >= 2:
            m2 = (tl.load(Mask_ptr + b * seq_len + (t - 2)) != 0) if HAS_MASK else True
            if m2:
                x2 = tl.load(X_ptr + (b * seq_len + (t - 2)) * c_dim + ch_offs, mask=d_mask, other=0.0).to(tl.float32)
                acc += x2 * w2
        if t >= 3 and pos_t >= 3:
            m3 = (tl.load(Mask_ptr + b * seq_len + (t - 3)) != 0) if HAS_MASK else True
            if m3:
                x3 = tl.load(X_ptr + (b * seq_len + (t - 3)) * c_dim + ch_offs, mask=d_mask, other=0.0).to(tl.float32)
                acc += x3 * w3

        out = (acc + x0) * (1.0 / 3.0)
        tl.store(Y_ptr + (b * seq_len + t) * c_dim + ch_offs, out.to(Y_ptr.dtype.element_ty), mask=d_mask)

    @triton.jit
    def _dyn_short_conv_k4_bwd_kernel(
        X_ptr,
        DW_ptr,
        SW_ptr,
        DY_ptr,
        Mask_ptr,
        Pos_ptr,
        DX_ptr,
        DDW_f32_ptr,
        seq_len,
        num_heads,
        head_dim: tl.constexpr,
        HAS_MASK: tl.constexpr,
        HAS_POS: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bth = tl.program_id(0).to(tl.int64)
        h = bth % num_heads
        bt = bth // num_heads
        b = bt // seq_len
        t = bt % seq_len
        c_dim = num_heads * head_dim
        inv_s = 1.0 / 3.0

        dw_t_base = (bt * num_heads + h) * 4
        dw0_t = tl.load(DW_ptr + dw_t_base + 0).to(tl.float32)

        pos_t = tl.load(Pos_ptr + t).to(tl.int64) if HAS_POS else t
        valid_t = (tl.load(Mask_ptr + b * seq_len + t) != 0) if HAS_MASK else True

        ddw0 = 0.0
        ddw1 = 0.0
        ddw2 = 0.0
        ddw3 = 0.0

        for d0 in range(0, head_dim, BLOCK_D):
            d_offs = d0 + tl.arange(0, BLOCK_D)
            d_mask = d_offs < head_dim
            ch_offs = h * head_dim + d_offs

            sw0 = tl.load(SW_ptr + 0 * c_dim + ch_offs, mask=d_mask, other=0.0).to(tl.float32)
            sw1 = tl.load(SW_ptr + 1 * c_dim + ch_offs, mask=d_mask, other=0.0).to(tl.float32)
            sw2 = tl.load(SW_ptr + 2 * c_dim + ch_offs, mask=d_mask, other=0.0).to(tl.float32)
            sw3 = tl.load(SW_ptr + 3 * c_dim + ch_offs, mask=d_mask, other=0.0).to(tl.float32)

            g0 = tl.load(DY_ptr + (b * seq_len + t) * c_dim + ch_offs, mask=d_mask, other=0.0).to(tl.float32) * inv_s
            x0 = tl.load(X_ptr + (b * seq_len + t) * c_dim + ch_offs, mask=d_mask, other=0.0).to(tl.float32)

            if valid_t:
                ddw0 += tl.sum(g0 * x0, axis=0)
                dx = g0 + g0 * (sw0 + dw0_t)
                if t + 1 < seq_len:
                    p1 = tl.load(Pos_ptr + (t + 1)).to(tl.int64) if HAS_POS else (t + 1)
                    if p1 >= 1:
                        g1 = (
                            tl.load(DY_ptr + (b * seq_len + (t + 1)) * c_dim + ch_offs, mask=d_mask, other=0.0).to(
                                tl.float32
                            )
                            * inv_s
                        )
                        dw1_n = tl.load(DW_ptr + (((b * seq_len + (t + 1)) * num_heads + h) * 4) + 1).to(tl.float32)
                        dx += g1 * (sw1 + dw1_n)
                if t + 2 < seq_len:
                    p2 = tl.load(Pos_ptr + (t + 2)).to(tl.int64) if HAS_POS else (t + 2)
                    if p2 >= 2:
                        g2 = (
                            tl.load(DY_ptr + (b * seq_len + (t + 2)) * c_dim + ch_offs, mask=d_mask, other=0.0).to(
                                tl.float32
                            )
                            * inv_s
                        )
                        dw2_n = tl.load(DW_ptr + (((b * seq_len + (t + 2)) * num_heads + h) * 4) + 2).to(tl.float32)
                        dx += g2 * (sw2 + dw2_n)
                if t + 3 < seq_len:
                    p3 = tl.load(Pos_ptr + (t + 3)).to(tl.int64) if HAS_POS else (t + 3)
                    if p3 >= 3:
                        g3 = (
                            tl.load(DY_ptr + (b * seq_len + (t + 3)) * c_dim + ch_offs, mask=d_mask, other=0.0).to(
                                tl.float32
                            )
                            * inv_s
                        )
                        dw3_n = tl.load(DW_ptr + (((b * seq_len + (t + 3)) * num_heads + h) * 4) + 3).to(tl.float32)
                        dx += g3 * (sw3 + dw3_n)
            else:
                dx = g0

            tl.store(DX_ptr + (b * seq_len + t) * c_dim + ch_offs, dx.to(DX_ptr.dtype.element_ty), mask=d_mask)

            if t >= 1 and pos_t >= 1:
                m1 = (tl.load(Mask_ptr + b * seq_len + (t - 1)) != 0) if HAS_MASK else True
                if m1:
                    x1 = tl.load(X_ptr + (b * seq_len + (t - 1)) * c_dim + ch_offs, mask=d_mask, other=0.0).to(
                        tl.float32
                    )
                    ddw1 += tl.sum(g0 * x1, axis=0)
            if t >= 2 and pos_t >= 2:
                m2 = (tl.load(Mask_ptr + b * seq_len + (t - 2)) != 0) if HAS_MASK else True
                if m2:
                    x2 = tl.load(X_ptr + (b * seq_len + (t - 2)) * c_dim + ch_offs, mask=d_mask, other=0.0).to(
                        tl.float32
                    )
                    ddw2 += tl.sum(g0 * x2, axis=0)
            if t >= 3 and pos_t >= 3:
                m3 = (tl.load(Mask_ptr + b * seq_len + (t - 3)) != 0) if HAS_MASK else True
                if m3:
                    x3 = tl.load(X_ptr + (b * seq_len + (t - 3)) * c_dim + ch_offs, mask=d_mask, other=0.0).to(
                        tl.float32
                    )
                    ddw3 += tl.sum(g0 * x3, axis=0)

        tl.store(DDW_f32_ptr + dw_t_base + 0, ddw0)
        tl.store(DDW_f32_ptr + dw_t_base + 1, ddw1)
        tl.store(DDW_f32_ptr + dw_t_base + 2, ddw2)
        tl.store(DDW_f32_ptr + dw_t_base + 3, ddw3)

    @triton.jit(do_not_specialize=["n_tokens", "k_prev", "k_total", "stride_b_bt", "stride_b_k", "stride_p_bt"])
    def _attn_residual_fwd_kernel(
        Block_ptr,
        Partial_ptr,
        Q_ptr,
        Out_ptr,
        Lse_ptr,
        Rrms_ptr,
        n_tokens,
        k_prev,
        k_total,
        stride_b_bt,
        stride_b_k,
        stride_p_bt,
        eps,
        inv_d,
        inv_sqrt_d,
        Q_COUNT: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        D_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        bt = tl.program_id(0).to(tl.int64)
        if bt >= n_tokens:
            return
        q_offs = tl.arange(0, BLOCK_Q)
        q_mask = q_offs < Q_COUNT
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D_DIM

        q_mat = (
            tl.load(
                Q_ptr + q_offs[:, None] * D_DIM + d_offs[None, :],
                mask=q_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            * inv_sqrt_d
        )

        m_i = tl.zeros([BLOCK_Q], dtype=tl.float32)
        l_i = tl.zeros([BLOCK_Q], dtype=tl.float32)
        acc = tl.zeros([BLOCK_Q, BLOCK_D], dtype=tl.float32)

        for k in range(k_total):
            if k < k_prev:
                x = tl.load(
                    Block_ptr + bt * stride_b_bt + k * stride_b_k + d_offs,
                    mask=d_mask,
                    other=0.0,
                ).to(tl.float32)
            else:
                x = tl.load(
                    Partial_ptr + bt * stride_p_bt + d_offs,
                    mask=d_mask,
                    other=0.0,
                ).to(tl.float32)
            rrms = tl.rsqrt(tl.sum(x * x, axis=0) * inv_d + eps)
            tl.store(Rrms_ptr + bt * k_total + k, rrms)
            xn = x * rrms
            logits = tl.sum(q_mat * xn[None, :], axis=1)
            if k == 0:
                m_i = logits
                l_i = tl.full([BLOCK_Q], 1.0, dtype=tl.float32)
                acc = xn[None, :] + tl.zeros([BLOCK_Q, BLOCK_D], dtype=tl.float32)
            else:
                m_new = tl.maximum(m_i, logits)
                alpha = tl.exp(m_i - m_new)
                p = tl.exp(logits - m_new)
                l_i = l_i * alpha + p
                acc = acc * alpha[:, None] + p[:, None] * xn[None, :]
                m_i = m_new

        out = acc / l_i[:, None]
        lse = m_i + tl.log(l_i)
        tl.store(Lse_ptr + bt * Q_COUNT + q_offs, lse, mask=q_mask)
        tl.store(
            Out_ptr + bt * (Q_COUNT * D_DIM) + q_offs[:, None] * D_DIM + d_offs[None, :],
            out,
            mask=q_mask[:, None] & d_mask[None, :],
        )

    @triton.jit(
        do_not_specialize=[
            "n_tokens",
            "k_prev",
            "k_total",
            "stride_b_bt",
            "stride_b_k",
            "stride_p_bt",
        ]
    )
    def _attn_residual_bwd_kernel(
        Block_ptr,
        Partial_ptr,
        Q_ptr,
        DOut_ptr,
        Lse_ptr,
        Rrms_ptr,
        DBlock_ptr,
        DPartial_ptr,
        DQPart_ptr,
        n_tokens,
        k_prev,
        k_total,
        stride_b_bt,
        stride_b_k,
        stride_p_bt,
        inv_d,
        inv_sqrt_d,
        COMPUTE_DQ: tl.constexpr,
        Q_COUNT: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        D_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        q_offs = tl.arange(0, BLOCK_Q)
        q_mask = q_offs < Q_COUNT
        d_offs = tl.arange(0, BLOCK_D)
        d_mask = d_offs < D_DIM

        q_scaled = (
            tl.load(
                Q_ptr + q_offs[:, None] * D_DIM + d_offs[None, :],
                mask=q_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            * inv_sqrt_d
        )
        dq_acc = tl.zeros([BLOCK_Q, BLOCK_D], dtype=tl.float32)
        stride_db_bt = k_prev * D_DIM

        for bt_i in range(pid, n_tokens, num_progs):
            bt = bt_i.to(tl.int64)
            dy = tl.load(
                DOut_ptr + bt * (Q_COUNT * D_DIM) + q_offs[:, None] * D_DIM + d_offs[None, :],
                mask=q_mask[:, None] & d_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            lse = tl.load(Lse_ptr + bt * Q_COUNT + q_offs, mask=q_mask, other=0.0)

            delta = tl.zeros([BLOCK_Q], dtype=tl.float32)
            for k in range(k_total):
                if k < k_prev:
                    x = tl.load(
                        Block_ptr + bt * stride_b_bt + k * stride_b_k + d_offs,
                        mask=d_mask,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    x = tl.load(
                        Partial_ptr + bt * stride_p_bt + d_offs,
                        mask=d_mask,
                        other=0.0,
                    ).to(tl.float32)
                rrms = tl.load(Rrms_ptr + bt * k_total + k)
                xn = x * rrms
                logits = tl.sum(q_scaled * xn[None, :], axis=1)
                w = tl.where(q_mask, tl.exp(logits - lse), 0.0)
                dp = tl.sum(dy * xn[None, :], axis=1)
                delta += w * dp

            for k in range(k_total):
                if k < k_prev:
                    x = tl.load(
                        Block_ptr + bt * stride_b_bt + k * stride_b_k + d_offs,
                        mask=d_mask,
                        other=0.0,
                    ).to(tl.float32)
                else:
                    x = tl.load(
                        Partial_ptr + bt * stride_p_bt + d_offs,
                        mask=d_mask,
                        other=0.0,
                    ).to(tl.float32)
                rrms = tl.load(Rrms_ptr + bt * k_total + k)
                xn = x * rrms
                logits = tl.sum(q_scaled * xn[None, :], axis=1)
                w = tl.where(q_mask, tl.exp(logits - lse), 0.0)
                dp = tl.sum(dy * xn[None, :], axis=1)
                ds = w * (dp - delta)
                if COMPUTE_DQ:
                    dq_acc += ds[:, None] * (xn * inv_sqrt_d)[None, :]
                dxn = tl.sum(w[:, None] * dy + ds[:, None] * q_scaled, axis=0)
                dot_dxn_xn = tl.sum(dxn * xn, axis=0) * inv_d
                dx = rrms * (dxn - xn * dot_dxn_xn)
                if k < k_prev:
                    tl.store(
                        DBlock_ptr + bt * stride_db_bt + k * D_DIM + d_offs,
                        dx.to(DBlock_ptr.dtype.element_ty),
                        mask=d_mask,
                    )
                else:
                    tl.store(
                        DPartial_ptr + bt * D_DIM + d_offs,
                        dx.to(DPartial_ptr.dtype.element_ty),
                        mask=d_mask,
                    )

        if COMPUTE_DQ:
            tl.store(
                DQPart_ptr + pid * (Q_COUNT * D_DIM) + q_offs[:, None] * D_DIM + d_offs[None, :],
                dq_acc,
                mask=q_mask[:, None] & d_mask[None, :],
            )

    @triton.jit(do_not_specialize=["n_rows", "stride_h", "stride_m"])
    def _dual_rms_norm_cat_fwd_kernel(
        H_ptr,
        M_ptr,
        Out_ptr,
        Rstd_ptr,
        n_rows,
        stride_h,
        stride_m,
        eps,
        inv_d,
        D_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D_DIM
        h = tl.load(H_ptr + row * stride_h + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(M_ptr + row * stride_m + offs, mask=mask, other=0.0).to(tl.float32)
        rh = tl.rsqrt(tl.sum(h * h, axis=0) * inv_d + eps)
        rm = tl.rsqrt(tl.sum(m * m, axis=0) * inv_d + eps)
        tl.store(Rstd_ptr + row * 2 + 0, rh)
        tl.store(Rstd_ptr + row * 2 + 1, rm)
        out_base = Out_ptr + row * (2 * D_DIM)
        tl.store(out_base + offs, (h * rh).to(Out_ptr.dtype.element_ty), mask=mask)
        tl.store(out_base + D_DIM + offs, (m * rm).to(Out_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "stride_h", "stride_m"])
    def _dual_rms_norm_cat_bwd_kernel(
        H_ptr,
        M_ptr,
        DOut_ptr,
        Rstd_ptr,
        DH_ptr,
        DM_ptr,
        n_rows,
        stride_h,
        stride_m,
        inv_d,
        D_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D_DIM
        h = tl.load(H_ptr + row * stride_h + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(M_ptr + row * stride_m + offs, mask=mask, other=0.0).to(tl.float32)
        rh = tl.load(Rstd_ptr + row * 2 + 0)
        rm = tl.load(Rstd_ptr + row * 2 + 1)
        dout_base = DOut_ptr + row * (2 * D_DIM)
        dyh = tl.load(dout_base + offs, mask=mask, other=0.0).to(tl.float32)
        dym = tl.load(dout_base + D_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        hn = h * rh
        mn = m * rm
        dh = rh * (dyh - hn * (tl.sum(dyh * hn, axis=0) * inv_d))
        dm = rm * (dym - mn * (tl.sum(dym * mn, axis=0) * inv_d))
        tl.store(DH_ptr + row * D_DIM + offs, dh.to(DH_ptr.dtype.element_ty), mask=mask)
        tl.store(DM_ptr + row * D_DIM + offs, dm.to(DM_ptr.dtype.element_ty), mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "stride_h", "stride_m"])
    def _message_gate_blend_fwd_kernel(
        H_ptr,
        M_ptr,
        F_ptr,
        G_ptr,
        Out_ptr,
        n_rows,
        stride_h,
        stride_m,
        D_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D_DIM
        h = tl.load(H_ptr + row * stride_h + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(M_ptr + row * stride_m + offs, mask=mask, other=0.0).to(tl.float32)
        fl = tl.load(F_ptr + row * D_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        gl = tl.load(G_ptr + row * D_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        fg = tl_tanh(fl)
        mg = tl_tanh(gl)
        out = (1.0 - fg) * h + mg * m
        tl.store(Out_ptr + row * D_DIM + offs, out, mask=mask)

    @triton.jit(do_not_specialize=["n_rows", "stride_h", "stride_m"])
    def _message_gate_blend_bwd_kernel(
        H_ptr,
        M_ptr,
        F_ptr,
        G_ptr,
        DOut_ptr,
        DH_ptr,
        DM_ptr,
        DF_ptr,
        DG_ptr,
        n_rows,
        stride_h,
        stride_m,
        D_DIM: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        if row >= n_rows:
            return
        offs = tl.arange(0, BLOCK_D)
        mask = offs < D_DIM
        h = tl.load(H_ptr + row * stride_h + offs, mask=mask, other=0.0).to(tl.float32)
        m = tl.load(M_ptr + row * stride_m + offs, mask=mask, other=0.0).to(tl.float32)
        fl = tl.load(F_ptr + row * D_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        gl = tl.load(G_ptr + row * D_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        dy = tl.load(DOut_ptr + row * D_DIM + offs, mask=mask, other=0.0).to(tl.float32)
        fg = tl_tanh(fl)
        mg = tl_tanh(gl)
        dh = dy * (1.0 - fg)
        dm = dy * mg
        df = dy * (-h) * (1.0 - fg * fg)
        dg = dy * m * (1.0 - mg * mg)
        tl.store(DH_ptr + row * D_DIM + offs, dh.to(DH_ptr.dtype.element_ty), mask=mask)
        tl.store(DM_ptr + row * D_DIM + offs, dm.to(DM_ptr.dtype.element_ty), mask=mask)
        tl.store(DF_ptr + row * D_DIM + offs, df.to(DF_ptr.dtype.element_ty), mask=mask)
        tl.store(DG_ptr + row * D_DIM + offs, dg.to(DG_ptr.dtype.element_ty), mask=mask)


class _Inkling2GatedMulFn(Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
        xc = x.contiguous()
        gc = g.contiguous()
        ctx.save_for_backward(xc, gc)
        if HAS_TRITON and xc.is_cuda:
            y = torch.empty_like(xc)
            n = xc.numel()
            _gated_mul_fwd_kernel[(triton.cdiv(n, 1024),)](xc, gc, y, n, BLOCK=1024)
            return y
        return (xc.float() * torch.sigmoid(gc.float())).to(xc.dtype)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        xc, gc = ctx.saved_tensors
        dyc = dy.contiguous()
        if HAS_TRITON and xc.is_cuda:
            dx = torch.empty_like(xc)
            dg = torch.empty_like(gc)
            n = xc.numel()
            _gated_mul_bwd_kernel[(triton.cdiv(n, 1024),)](xc, gc, dyc, dx, dg, n, BLOCK=1024)
            return dx, dg
        xf = xc.float()
        sig = torch.sigmoid(gc.float())
        dyf = dyc.float()
        return (dyf * sig).to(xc.dtype), (dyf * xf * sig * (1.0 - sig)).to(gc.dtype)


class _Inkling2RMSNormFn(Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, weight: torch.Tensor | None, eps: float) -> torch.Tensor:
        xc = x.contiguous()
        n_cols = xc.shape[-1]
        n_rows = xc.numel() // n_cols
        wc = None if weight is None else weight.contiguous()
        ctx.eps = eps
        if HAS_TRITON and xc.is_cuda and n_cols <= 8192:
            y = torch.empty_like(xc)
            rstd = torch.empty((n_rows,), device=xc.device, dtype=torch.float32)
            block_n = triton.next_power_of_2(n_cols)
            _rms_norm_fwd_kernel[(n_rows,)](
                xc,
                wc if wc is not None else xc,
                y,
                rstd,
                n_cols,
                n_cols,
                eps,
                HAS_WEIGHT=wc is not None,
                BLOCK_N=block_n,
            )
            ctx.save_for_backward(xc, wc, rstd)
            ctx.used_triton = True
            return y
        ctx.save_for_backward(xc, wc)
        ctx.used_triton = False
        return _eager_rms_norm(xc, wc, eps)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        dyc = dy.contiguous()
        needs_w = bool(ctx.needs_input_grad[1])
        if ctx.used_triton:
            xc, wc, rstd = ctx.saved_tensors
            n_cols = xc.shape[-1]
            n_rows = xc.numel() // n_cols
            dx = torch.empty_like(xc)
            compute_dw = needs_w and wc is not None
            num_progs = min(n_rows, 256) if compute_dw else n_rows
            dw_part = torch.empty((num_progs, n_cols), device=xc.device, dtype=torch.float32) if compute_dw else xc
            block_n = triton.next_power_of_2(n_cols)
            _rms_norm_bwd_dx_kernel[(num_progs,)](
                xc,
                wc if wc is not None else xc,
                dyc,
                rstd,
                dx,
                dw_part,
                n_cols,
                n_rows,
                n_cols,
                HAS_WEIGHT=wc is not None,
                COMPUTE_DW=compute_dw,
                BLOCK_N=block_n,
            )
            dw = dw_part.sum(dim=0).to(wc.dtype) if compute_dw else None
            return dx, dw, None

        xc, wc = ctx.saved_tensors
        xf = xc.float()
        dyf = dyc.float()
        rstd = torch.rsqrt(xf.square().mean(-1, keepdim=True) + ctx.eps)
        x_hat = xf * rstd
        wdy = dyf * wc.float() if wc is not None else dyf
        dx = ((wdy - x_hat * (x_hat * wdy).mean(-1, keepdim=True)) * rstd).to(xc.dtype)
        dw = None
        if needs_w and wc is not None:
            dw = (dyf * x_hat).reshape(-1, xc.shape[-1]).sum(dim=0).to(wc.dtype)
        return dx, dw, None


def _short_conv_k4_bwd_dx_impl(
    dyc: torch.Tensor,
    wc: torch.Tensor,
    mc: torch.Tensor | None,
    pc: torch.Tensor | None,
    inv_scale: float,
) -> torch.Tensor:
    bsz, seq_len, dim = dyc.shape
    if HAS_TRITON and dyc.is_cuda:
        dx = torch.empty_like(dyc)
        block_d = 512 if dim >= 512 else 128
        _short_conv_k4_bwd_dx_kernel[(bsz * seq_len, triton.cdiv(dim, block_d))](
            dyc,
            wc,
            mc if mc is not None else dyc,
            pc if pc is not None else dyc,
            dx,
            seq_len,
            dim,
            inv_scale,
            HAS_MASK=mc is not None,
            HAS_POS=pc is not None,
            BLOCK_D=block_d,
        )
        return dx
    g = dyc.float() * inv_scale
    wf = wc.squeeze(1).float()
    conv_dx = torch.zeros_like(g)
    for lag in range(4):
        if lag == 0:
            g_shift = g
        elif seq_len > lag:
            g_shift = F.pad(g[:, lag:, :], (0, 0, 0, lag))
        else:
            continue
        if pc is not None and lag > 0:
            reach_next = F.pad((pc[lag:] >= lag).to(g.dtype), (0, lag)).view(1, seq_len, 1)
            g_shift = g_shift * reach_next
        conv_dx = conv_dx + g_shift * wf[:, 3 - lag].view(1, 1, dim)
    if mc is not None:
        conv_dx = conv_dx * mc.to(g.dtype).unsqueeze(-1)
    return (g + conv_dx).to(dyc.dtype)


class _Inkling2ShortConvK4Fn(Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight_3d: torch.Tensor,
        bias: torch.Tensor | None,
        conv_mask: torch.Tensor | None,
        doc_positions: torch.Tensor | None,
        inv_scale: float,
    ) -> torch.Tensor:
        xc = x.contiguous()
        wc = weight_3d.contiguous()
        bc = None if bias is None else bias.contiguous()
        mc = None if conv_mask is None else conv_mask.contiguous()
        pc = None if doc_positions is None else doc_positions.contiguous()
        save_x = bool(ctx.needs_input_grad[1])
        ctx.save_for_backward(xc if save_x else None, wc, bc, mc, pc)
        ctx.inv_scale = inv_scale

        if HAS_TRITON and xc.is_cuda:
            bsz, seq_len, dim = xc.shape
            y = torch.empty_like(xc)
            block_d = 512 if dim >= 512 else 128
            _short_conv_k4_fwd_kernel[(bsz * seq_len, triton.cdiv(dim, block_d))](
                xc,
                wc,
                bc if bc is not None else xc,
                mc if mc is not None else xc,
                pc if pc is not None else xc,
                y,
                seq_len,
                dim,
                inv_scale,
                HAS_BIAS=bc is not None,
                HAS_MASK=mc is not None,
                HAS_POS=pc is not None,
                BLOCK_D=block_d,
            )
            return y
        return _eager_short_conv_k4(xc, wc, bc, mc, pc, inv_scale)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        xc, wc, bc, mc, pc = ctx.saved_tensors
        inv_scale: float = ctx.inv_scale
        dyc = dy.contiguous()
        needs_x, needs_w, needs_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]

        dx = _short_conv_k4_bwd_dx_impl(dyc, wc, mc, pc, inv_scale) if needs_x else None

        dw = None
        if needs_w:
            bsz, seq_len, dim = xc.shape
            g = dyc.float() * inv_scale
            xf = xc.float()
            masked = xf * mc.to(xf.dtype).unsqueeze(-1) if mc is not None else xf
            dw_2d = torch.zeros((dim, 4), device=xc.device, dtype=torch.float32)
            for lag in range(4):
                if lag == 0:
                    shifted = masked
                elif seq_len > lag:
                    shifted = F.pad(masked[:, :-lag, :], (0, 0, lag, 0))
                else:
                    continue
                if pc is not None and lag > 0:
                    shifted = shifted * (pc >= lag).to(xf.dtype).view(1, seq_len, 1)
                dw_2d[:, 3 - lag] = (g * shifted).sum(dim=(0, 1))
            dw = dw_2d.unsqueeze(1).to(wc.dtype)

        db = None
        if needs_b and bc is not None:
            db = (dyc.float() * inv_scale).sum(dim=(0, 1)).to(bc.dtype)

        return dx, dw, db, None, None, None


class _Inkling2DynamicShortConvK4Fn(Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        dyn_w: torch.Tensor,
        static_w: torch.Tensor,
        num_heads: int,
        conv_mask: torch.Tensor | None,
        doc_positions: torch.Tensor | None,
    ) -> torch.Tensor:
        xc = x.contiguous()
        dwc = dyn_w.contiguous()
        swc = static_w.contiguous()
        mc = None if conv_mask is None else conv_mask.contiguous()
        pc = None if doc_positions is None else doc_positions.contiguous()
        ctx.save_for_backward(xc, dwc, swc, mc, pc)
        ctx.num_heads = num_heads

        head_dim = xc.shape[-1] // num_heads
        if HAS_TRITON and xc.is_cuda and head_dim % 32 == 0:
            bsz, seq_len, _ = xc.shape
            y = torch.empty_like(xc)
            block_d = min(128, triton.next_power_of_2(head_dim))
            _dyn_short_conv_k4_fwd_kernel[(bsz * seq_len * num_heads, triton.cdiv(head_dim, block_d))](
                xc,
                dwc,
                swc,
                mc if mc is not None else xc,
                pc if pc is not None else xc,
                y,
                seq_len,
                num_heads,
                head_dim=head_dim,
                HAS_MASK=mc is not None,
                HAS_POS=pc is not None,
                BLOCK_D=block_d,
            )
            return y
        return _eager_dynamic_short_conv_k4(xc, dwc, swc, num_heads, mc, pc)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        xc, dwc, swc, mc, pc = ctx.saved_tensors
        num_heads: int = ctx.num_heads
        dyc = dy.contiguous()
        head_dim = xc.shape[-1] // num_heads
        needs_sw = bool(ctx.needs_input_grad[2])

        if HAS_TRITON and xc.is_cuda and head_dim % 32 == 0 and not needs_sw:
            bsz, seq_len, _ = xc.shape
            dx = torch.empty_like(xc)
            ddw_f32 = torch.empty((bsz, seq_len, num_heads, 4), device=xc.device, dtype=torch.float32)
            block_d = min(128, triton.next_power_of_2(head_dim))
            _dyn_short_conv_k4_bwd_kernel[(bsz * seq_len * num_heads,)](
                xc,
                dwc,
                swc,
                dyc,
                mc if mc is not None else xc,
                pc if pc is not None else xc,
                dx,
                ddw_f32,
                seq_len,
                num_heads,
                head_dim=head_dim,
                HAS_MASK=mc is not None,
                HAS_POS=pc is not None,
                BLOCK_D=block_d,
            )
            d_dyn_w = ddw_f32.reshape_as(dwc).to(dwc.dtype)
            return dx, d_dyn_w, None, None, None, None

        if HAS_TRITON and xc.is_cuda and head_dim % 32 == 0 and needs_sw:
            bsz, seq_len, c_dim = xc.shape
            dx = torch.empty_like(xc)
            ddw_f32 = torch.empty((bsz, seq_len, num_heads, 4), device=xc.device, dtype=torch.float32)
            block_d = min(128, triton.next_power_of_2(head_dim))
            _dyn_short_conv_k4_bwd_kernel[(bsz * seq_len * num_heads,)](
                xc,
                dwc,
                swc,
                dyc,
                mc if mc is not None else xc,
                pc if pc is not None else xc,
                dx,
                ddw_f32,
                seq_len,
                num_heads,
                head_dim=head_dim,
                HAS_MASK=mc is not None,
                HAS_POS=pc is not None,
                BLOCK_D=block_d,
            )
            d_dyn_w = ddw_f32.reshape_as(dwc).to(dwc.dtype)
            g = dyc.float() * (1.0 / 3.0)
            xf = xc.float()
            masked = xf * mc.to(xf.dtype).unsqueeze(-1) if mc is not None else xf
            d_sw_f32 = torch.zeros((4, c_dim), device=xc.device, dtype=torch.float32)
            for lag in range(4):
                if lag == 0:
                    shifted = masked
                elif seq_len > lag:
                    shifted = F.pad(masked[:, :-lag, :], (0, 0, lag, 0))
                else:
                    continue
                if pc is not None and lag > 0:
                    shifted = shifted * (pc >= lag).to(xf.dtype).view(1, seq_len, 1)
                d_sw_f32[lag] = (g * shifted).sum(dim=(0, 1))
            return dx, d_dyn_w, d_sw_f32.to(swc.dtype), None, None, None

        with torch.enable_grad():
            x_leaf = xc.detach().requires_grad_(True)
            dw_leaf = dwc.detach().requires_grad_(True)
            sw_leaf = swc.detach().requires_grad_(needs_sw)
            y_tmp = _eager_dynamic_short_conv_k4(x_leaf, dw_leaf, sw_leaf, num_heads, mc, pc)
            grads = torch.autograd.grad(
                y_tmp,
                (x_leaf, dw_leaf, sw_leaf) if needs_sw else (x_leaf, dw_leaf),
                dyc,
            )
        return grads[0], grads[1], (grads[2] if needs_sw else None), None, None, None


class _Inkling2L2ClipFn(Function):
    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, scale: torch.Tensor | None, threshold: float) -> torch.Tensor:
        xc = x.contiguous()
        sc = None if scale is None else scale.contiguous()
        n_cols = xc.shape[-1]
        n_rows = xc.numel() // n_cols
        layout = (1, 1) if sc is None else _resolve_l2_scale_layout(tuple(xc.shape), sc)
        ctx.threshold = threshold
        ctx.layout = layout
        if HAS_TRITON and xc.is_cuda and n_cols <= 8192 and layout is not None:
            group_rows, scale_cols = layout
            y = torch.empty_like(xc)
            norm = torch.empty((n_rows,), device=xc.device, dtype=torch.float32)
            block_n = triton.next_power_of_2(n_cols)
            _l2_clip_fwd_kernel[(n_rows,)](
                xc,
                sc if sc is not None else xc,
                y,
                norm,
                n_cols,
                group_rows,
                threshold,
                HAS_SCALE=sc is not None,
                SCALE_COLS_ONE=(scale_cols == 1),
                BLOCK_N=block_n,
            )
            ctx.save_for_backward(xc, sc, norm)
            ctx.used_triton = True
            return y
        ctx.save_for_backward(xc, sc)
        ctx.used_triton = False
        return _eager_l2_clip(xc, sc, threshold)

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        dyc = dy.contiguous()
        needs_s = bool(ctx.needs_input_grad[1])
        threshold: float = ctx.threshold
        if ctx.used_triton:
            xc, sc, norm = ctx.saved_tensors
            group_rows, scale_cols = ctx.layout
            n_cols = xc.shape[-1]
            n_rows = xc.numel() // n_cols
            dx = torch.empty_like(xc)
            comp_ds = needs_s and sc is not None
            ds_f32 = torch.zeros((group_rows * scale_cols,), device=xc.device, dtype=torch.float32) if comp_ds else xc
            num_progs = min(n_rows, 256) if comp_ds else n_rows
            block_n = triton.next_power_of_2(n_cols)
            _l2_clip_bwd_kernel[(num_progs,)](
                xc,
                sc if sc is not None else xc,
                dyc,
                norm,
                dx,
                ds_f32,
                n_rows,
                n_cols,
                group_rows,
                threshold,
                HAS_SCALE=sc is not None,
                SCALE_COLS_ONE=(scale_cols == 1),
                COMPUTE_DS=comp_ds,
                BLOCK_N=block_n,
            )
            ds = ds_f32.reshape(sc.shape).to(sc.dtype) if comp_ds else None
            return dx, ds, None

        xc, sc = ctx.saved_tensors
        with torch.enable_grad():
            x_leaf = xc.detach().requires_grad_(True)
            s_leaf = None if sc is None else sc.detach().requires_grad_(needs_s)
            y_tmp = _eager_l2_clip(x_leaf, s_leaf, threshold)
            inputs = (x_leaf, s_leaf) if (needs_s and s_leaf is not None) else (x_leaf,)
            grads = torch.autograd.grad(y_tmp, inputs, dyc)
        return grads[0], (grads[1] if len(grads) > 1 else None), None


class _Inkling2SinkScaleTransposeFn(Function):
    @staticmethod
    def forward(
        ctx: Any,
        out_packed: torch.Tensor,
        lse_packed: torch.Tensor,
        sinks: torch.Tensor,
        batch: int,
        length: int,
    ) -> torch.Tensor:
        oc = out_packed.contiguous()
        lc = lse_packed.contiguous()
        _, h_cnt, total_len, d_dim = oc.shape
        ctx.batch = batch
        ctx.length = length
        if HAS_TRITON and oc.is_cuda and d_dim <= 256:
            sc = sinks
            y = torch.empty((batch, length, h_cnt, d_dim), device=oc.device, dtype=oc.dtype)
            block_d = triton.next_power_of_2(d_dim)
            _sink_scale_transpose_fwd_kernel[(total_len * h_cnt,)](
                oc,
                lc,
                sc,
                y,
                oc.stride(1),
                oc.stride(2),
                lc.stride(1),
                sc.stride(0),
                sc.stride(1),
                sc.stride(2),
                length,
                h_cnt,
                HEAD_DIM=d_dim,
                BLOCK_D=block_d,
            )
            ctx.save_for_backward(oc, lc, sc)
            ctx.used_triton = True
            return y

        sc = sinks.contiguous()
        ctx.save_for_backward(oc, lc, sc)
        ctx.used_triton = False
        out_bhld = oc.view(h_cnt, batch, length, d_dim).permute(1, 0, 2, 3)
        lse_bhl = lc.view(h_cnt, batch, length).permute(1, 0, 2)
        sink_share = torch.sigmoid(lse_bhl - sc.squeeze(-1).float())
        return (out_bhld.float() * sink_share.unsqueeze(-1)).to(oc.dtype).transpose(1, 2).contiguous()

    @staticmethod
    def backward(ctx: Any, dy: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        oc, lc, sc = ctx.saved_tensors
        batch: int = ctx.batch
        length: int = ctx.length
        dyc = dy.contiguous()
        _, h_cnt, total_len, d_dim = oc.shape
        if ctx.used_triton:
            dout = torch.empty_like(oc)
            dlse = torch.empty_like(lc)
            dsink = torch.empty((batch, h_cnt, length, 1), device=oc.device, dtype=sc.dtype)
            block_d = triton.next_power_of_2(d_dim)
            _sink_scale_transpose_bwd_kernel[(total_len * h_cnt,)](
                oc,
                lc,
                sc,
                dyc,
                dout,
                dlse,
                dsink,
                oc.stride(1),
                oc.stride(2),
                lc.stride(1),
                sc.stride(0),
                sc.stride(1),
                sc.stride(2),
                length,
                h_cnt,
                HEAD_DIM=d_dim,
                BLOCK_D=block_d,
            )
            return dout, dlse, dsink, None, None

        with torch.enable_grad():
            o_leaf = oc.detach().requires_grad_(True)
            l_leaf = lc.detach().requires_grad_(True)
            s_leaf = sc.detach().requires_grad_(True)
            out_bhld = o_leaf.view(h_cnt, batch, length, d_dim).permute(1, 0, 2, 3)
            lse_bhl = l_leaf.view(h_cnt, batch, length).permute(1, 0, 2)
            sink_share = torch.sigmoid(lse_bhl - s_leaf.squeeze(-1).float())
            y_tmp = (out_bhld.float() * sink_share.unsqueeze(-1)).to(oc.dtype).transpose(1, 2)
            go, gl, gs = torch.autograd.grad(y_tmp, (o_leaf, l_leaf, s_leaf), dyc)
        return go, gl, gs, None, None


class _Inkling2AttnResidualFn(Function):
    @staticmethod
    def forward(
        ctx: Any,
        block_states: torch.Tensor,
        partial_block_states: torch.Tensor,
        queries: torch.Tensor,
        eps: float,
    ) -> torch.Tensor:
        prefix = partial_block_states.shape[:-1]
        d_dim = partial_block_states.shape[-1]
        k_prev = block_states.shape[-2]
        n_tokens = partial_block_states.numel() // d_dim
        qc = queries.contiguous().view(-1, d_dim)
        q_cnt = qc.shape[0]

        if HAS_TRITON and partial_block_states.is_cuda and n_tokens > 0 and d_dim <= 8192 and k_prev <= 15:
            b3d = _as_3d_blocks(block_states, n_tokens, k_prev, d_dim)
            p2d = _as_2d_rows(partial_block_states, n_tokens, d_dim)
            k_total = k_prev + 1
            out = torch.empty((n_tokens, q_cnt, d_dim), device=p2d.device, dtype=torch.float32)
            lse = torch.empty((n_tokens, q_cnt), device=p2d.device, dtype=torch.float32)
            rrms = torch.empty((n_tokens, k_total), device=p2d.device, dtype=torch.float32)
            block_q = triton.next_power_of_2(q_cnt)
            block_d = triton.next_power_of_2(d_dim)
            num_warps = 16 if block_d > 4096 else 8
            stride_b_bt = b3d.stride(0) if k_prev > 0 else 0
            stride_b_k = b3d.stride(1) if k_prev > 0 else 0
            _attn_residual_fwd_kernel[(n_tokens,)](
                b3d if k_prev > 0 else p2d,
                p2d,
                qc,
                out,
                lse,
                rrms,
                n_tokens,
                k_prev,
                k_total,
                stride_b_bt,
                stride_b_k,
                p2d.stride(0),
                eps,
                1.0 / float(d_dim),
                d_dim**-0.5,
                Q_COUNT=q_cnt,
                BLOCK_Q=block_q,
                D_DIM=d_dim,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            ctx.save_for_backward(b3d, p2d, qc, lse, rrms)
            ctx.shapes = (block_states.shape, partial_block_states.shape, queries.shape)
            ctx.meta = (n_tokens, k_prev, k_total, q_cnt, d_dim, stride_b_bt, stride_b_k, p2d.stride(0))
            ctx.used_triton = True
            return out.view(*prefix, q_cnt, d_dim)

        ctx.save_for_backward(block_states, partial_block_states, queries)
        ctx.eps = eps
        ctx.used_triton = False
        return _eager_attn_residual(block_states, partial_block_states, queries, eps)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        if ctx.used_triton:
            b3d, p2d, qc, lse, rrms = ctx.saved_tensors
            b_shape, p_shape, q_shape = ctx.shapes
            n_tokens, k_prev, k_total, q_cnt, d_dim, stride_b_bt, stride_b_k, stride_p_bt = ctx.meta
            dy = dout.contiguous().view(n_tokens, q_cnt, d_dim)
            dblock = torch.empty((n_tokens, k_prev, d_dim), device=p2d.device, dtype=b3d.dtype)
            dpartial = torch.empty((n_tokens, d_dim), device=p2d.device, dtype=p2d.dtype)
            needs_q = bool(ctx.needs_input_grad[2])
            num_progs = min(n_tokens, 256) if needs_q else n_tokens
            dq_part = (
                torch.empty((num_progs, q_cnt, d_dim), device=p2d.device, dtype=torch.float32) if needs_q else p2d
            )
            block_q = triton.next_power_of_2(q_cnt)
            block_d = triton.next_power_of_2(d_dim)
            num_warps = 16 if block_d > 4096 else 8
            _attn_residual_bwd_kernel[(num_progs,)](
                b3d if k_prev > 0 else p2d,
                p2d,
                qc,
                dy,
                lse,
                rrms,
                dblock if k_prev > 0 else dpartial,
                dpartial,
                dq_part,
                n_tokens,
                k_prev,
                k_total,
                stride_b_bt,
                stride_b_k,
                stride_p_bt,
                1.0 / float(d_dim),
                d_dim**-0.5,
                COMPUTE_DQ=needs_q,
                Q_COUNT=q_cnt,
                BLOCK_Q=block_q,
                D_DIM=d_dim,
                BLOCK_D=block_d,
                num_warps=num_warps,
            )
            dq = dq_part.sum(dim=0).view(q_shape).to(qc.dtype) if needs_q else None
            return dblock.view(b_shape), dpartial.view(p_shape), dq, None

        b_s, p_s, q_s = ctx.saved_tensors
        with torch.enable_grad():
            b_leaf = b_s.detach().requires_grad_(True)
            p_leaf = p_s.detach().requires_grad_(True)
            q_leaf = q_s.detach().requires_grad_(True)
            y_tmp = _eager_attn_residual(b_leaf, p_leaf, q_leaf, ctx.eps)
            gb, gp, gq = torch.autograd.grad(y_tmp, (b_leaf, p_leaf, q_leaf), dout)
        return gb, gp, gq, None


class _Inkling2DualRMSNormCatFn(Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        eps: float,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        shape = hidden_states.shape
        d_dim = shape[-1]
        n_rows = hidden_states.numel() // d_dim
        if HAS_TRITON and hidden_states.is_cuda and n_rows > 0 and d_dim <= 8192:
            h2d = _as_2d_rows(hidden_states, n_rows, d_dim)
            m2d = _as_2d_rows(message, n_rows, d_dim)
            out = torch.empty((n_rows, 2 * d_dim), device=h2d.device, dtype=out_dtype)
            rstd = torch.empty((n_rows, 2), device=h2d.device, dtype=torch.float32)
            block_d = triton.next_power_of_2(d_dim)
            _dual_rms_norm_cat_fwd_kernel[(n_rows,)](
                h2d,
                m2d,
                out,
                rstd,
                n_rows,
                h2d.stride(0),
                m2d.stride(0),
                eps,
                1.0 / float(d_dim),
                D_DIM=d_dim,
                BLOCK_D=block_d,
                num_warps=8,
            )
            ctx.save_for_backward(h2d, m2d, rstd)
            ctx.shape = shape
            ctx.used_triton = True
            return out.view(*shape[:-1], 2 * d_dim)

        ctx.save_for_backward(hidden_states, message)
        ctx.eps = eps
        ctx.out_dtype = out_dtype
        ctx.used_triton = False
        return _eager_dual_rms_norm_cat(hidden_states, message, eps, out_dtype)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        if ctx.used_triton:
            h2d, m2d, rstd = ctx.saved_tensors
            shape = ctx.shape
            d_dim = shape[-1]
            n_rows = h2d.shape[0]
            dy = dout.contiguous().view(n_rows, 2 * d_dim)
            dh = torch.empty((n_rows, d_dim), device=h2d.device, dtype=h2d.dtype)
            dm = torch.empty((n_rows, d_dim), device=m2d.device, dtype=m2d.dtype)
            block_d = triton.next_power_of_2(d_dim)
            _dual_rms_norm_cat_bwd_kernel[(n_rows,)](
                h2d,
                m2d,
                dy,
                rstd,
                dh,
                dm,
                n_rows,
                h2d.stride(0),
                m2d.stride(0),
                1.0 / float(d_dim),
                D_DIM=d_dim,
                BLOCK_D=block_d,
                num_warps=8,
            )
            return dh.view(shape), dm.view(shape), None, None

        h_s, m_s = ctx.saved_tensors
        with torch.enable_grad():
            h_leaf = h_s.detach().requires_grad_(True)
            m_leaf = m_s.detach().requires_grad_(True)
            y_tmp = _eager_dual_rms_norm_cat(h_leaf, m_leaf, ctx.eps, ctx.out_dtype)
            gh, gm = torch.autograd.grad(y_tmp, (h_leaf, m_leaf), dout)
        return gh, gm, None, None


class _Inkling2MessageGateBlendFn(Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        message: torch.Tensor,
        forget_logits: torch.Tensor,
        msg_logits: torch.Tensor,
    ) -> torch.Tensor:
        shape = hidden_states.shape
        d_dim = shape[-1]
        n_rows = hidden_states.numel() // d_dim
        if HAS_TRITON and hidden_states.is_cuda and n_rows > 0 and d_dim <= 8192:
            h2d = _as_2d_rows(hidden_states, n_rows, d_dim)
            m2d = _as_2d_rows(message, n_rows, d_dim)
            fc = forget_logits.contiguous().view(n_rows, d_dim)
            gc = msg_logits.contiguous().view(n_rows, d_dim)
            out = torch.empty((n_rows, d_dim), device=h2d.device, dtype=torch.float32)
            block_d = triton.next_power_of_2(d_dim)
            _message_gate_blend_fwd_kernel[(n_rows,)](
                h2d,
                m2d,
                fc,
                gc,
                out,
                n_rows,
                h2d.stride(0),
                m2d.stride(0),
                D_DIM=d_dim,
                BLOCK_D=block_d,
                num_warps=8,
            )
            ctx.save_for_backward(h2d, m2d, fc, gc)
            ctx.shape = shape
            ctx.used_triton = True
            return out.view(shape)

        ctx.save_for_backward(hidden_states, message, forget_logits, msg_logits)
        ctx.used_triton = False
        return _eager_message_gate_blend(hidden_states, message, forget_logits, msg_logits)

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        if ctx.used_triton:
            h2d, m2d, fc, gc = ctx.saved_tensors
            shape = ctx.shape
            d_dim = shape[-1]
            n_rows = h2d.shape[0]
            dy = dout.contiguous().view(n_rows, d_dim)
            dh = torch.empty((n_rows, d_dim), device=h2d.device, dtype=h2d.dtype)
            dm = torch.empty((n_rows, d_dim), device=m2d.device, dtype=m2d.dtype)
            df = torch.empty((n_rows, d_dim), device=fc.device, dtype=fc.dtype)
            dg = torch.empty((n_rows, d_dim), device=gc.device, dtype=gc.dtype)
            block_d = triton.next_power_of_2(d_dim)
            _message_gate_blend_bwd_kernel[(n_rows,)](
                h2d,
                m2d,
                fc,
                gc,
                dy,
                dh,
                dm,
                df,
                dg,
                n_rows,
                h2d.stride(0),
                m2d.stride(0),
                D_DIM=d_dim,
                BLOCK_D=block_d,
                num_warps=8,
            )
            return dh.view(shape), dm.view(shape), df.view(shape), dg.view(shape)

        h_s, m_s, f_s, g_s = ctx.saved_tensors
        with torch.enable_grad():
            h_l = h_s.detach().requires_grad_(True)
            m_l = m_s.detach().requires_grad_(True)
            f_l = f_s.detach().requires_grad_(True)
            g_l = g_s.detach().requires_grad_(True)
            y_tmp = _eager_message_gate_blend(h_l, m_l, f_l, g_l)
            gh, gm, gf, gg = torch.autograd.grad(y_tmp, (h_l, m_l, f_l, g_l), dout)
        return gh, gm, gf, gg
