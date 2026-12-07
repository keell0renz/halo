"""Fused Muse Spark operators: FP32 residual gate + RMSNorm, ``(1+w)`` post-expert norm, and QK-norm + RoPE.

Portions adapted from paradigmxyz/muse-spark-open-kernel-challenge PR #1 (@pjmullin3, Apache-2.0) and
keell0renz OKC muse_decode_layer (Apache-2.0).
"""

from __future__ import annotations

from typing import Any

import torch
from torch.autograd import Function

from halo.env import muse_spark_fused_ops_enabled

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton: Any = None
    tl: Any = None
    HAS_TRITON = False


if HAS_TRITON:

    @triton.jit
    def _residual_gate_rmsnorm_fwd_kernel(
        res_ptr,
        branch_ptr,
        gate_ptr,
        norm_w_ptr,
        stream_out_ptr,
        norm_out_ptr,
        rstd_out_ptr,
        n_cols,
        temperature,
        gate_eps,
        norm_eps,
        HAS_NORM: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        off = row * n_cols + cols

        res = tl.load(res_ptr + off, mask=mask, other=0.0).to(tl.float32)
        br = tl.load(branch_ptr + off, mask=mask, other=0.0).to(tl.float32)
        g = tl.load(gate_ptr + cols, mask=mask, other=0.0).to(tl.float32)

        w = g / temperature
        beta = tl.sigmoid(w)
        alpha = tl.sqrt(tl.maximum(tl.sigmoid(-w) * (1.0 + beta), gate_eps))
        mixed_bf16 = (alpha * res + beta * br).to(tl.bfloat16)
        tl.store(stream_out_ptr + off, mixed_bf16, mask=mask)

        if HAS_NORM:
            m_f32 = mixed_bf16.to(tl.float32)
            mean_sq = tl.sum(m_f32 * m_f32, axis=0) / n_cols
            rstd = tl.math.rsqrt(mean_sq + norm_eps)
            tl.store(rstd_out_ptr + row, rstd)
            nw = tl.load(norm_w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
            tl.store(norm_out_ptr + off, (m_f32 * rstd * (1.0 + nw)).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _centered_rmsnorm_fwd_kernel(x_ptr, w_ptr, out_ptr, n_cols, eps, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        off = row * n_cols + cols
        x_val = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        w_val = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        mean_sq = tl.sum(x_val * x_val, axis=0) / n_cols
        rstd = tl.math.rsqrt(mean_sq + eps)
        tl.store(out_ptr + off, (x_val * rstd * (1.0 + w_val)).to(tl.bfloat16), mask=mask)

    @triton.jit
    def _post_expert_norm_fwd_kernel(
        x_ptr,
        w_ptr,
        rw_ptr,
        out_ptr,
        n_cols,
        eps,
        HAS_ROUTING_W: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.arange(0, BLOCK)
        mask = cols < n_cols
        off = row * n_cols + cols

        x_val = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        w_val = tl.load(w_ptr + cols, mask=mask, other=0.0).to(tl.float32)
        # Match HF MuseSparkPostExpertRMSNorm: scale by (1 + w), round to bf16, then RMS-normalize.
        scaled = (x_val * (1.0 + w_val)).to(tl.bfloat16).to(tl.float32)
        mean_sq = tl.sum(scaled * scaled, axis=0) / n_cols
        rstd = tl.math.rsqrt(mean_sq + eps)
        normed = scaled * rstd
        if HAS_ROUTING_W:
            rw = tl.load(rw_ptr + row).to(tl.float32)
            normed = normed * rw
        tl.store(out_ptr + off, normed.to(tl.bfloat16), mask=mask)


class _MuseSparkResidualGateFn(Function):
    @staticmethod
    def forward(
        ctx,
        residual: torch.Tensor,
        branch: torch.Tensor,
        gate: torch.Tensor,
        temperature: float,
        gate_eps: float,
    ) -> torch.Tensor:
        ctx.save_for_backward(residual, branch, gate)
        ctx.temperature = float(temperature)
        ctx.gate_eps = float(gate_eps)
        if (
            HAS_TRITON
            and muse_spark_fused_ops_enabled()
            and residual.is_cuda
            and residual.dtype == torch.bfloat16
            and branch.dtype == torch.bfloat16
            and residual.shape[-1] <= 16384
        ):
            orig_shape = residual.shape
            n_cols = orig_shape[-1]
            n_rows = residual.numel() // n_cols
            out = torch.empty_like(residual)
            block = triton.next_power_of_2(n_cols)
            _residual_gate_rmsnorm_fwd_kernel[(n_rows,)](
                residual.contiguous(),
                branch.contiguous(),
                gate.contiguous(),
                gate,
                out,
                out,
                gate,
                n_cols,
                float(temperature),
                float(gate_eps),
                1e-5,
                HAS_NORM=False,
                BLOCK=block,
            )
            return out
        w = gate.float() / temperature
        beta = torch.sigmoid(w)
        alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=gate_eps))
        return (alpha * residual.float() + beta * branch.float()).to(residual.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        residual, branch, gate = ctx.saved_tensors
        temperature = ctx.temperature
        gate_eps = ctx.gate_eps
        go = grad_out.float()
        w = gate.float() / temperature
        beta = torch.sigmoid(w)
        sig_neg = torch.sigmoid(-w)
        rad = sig_neg * (1.0 + beta)
        clamped = torch.clamp(rad, min=gate_eps)
        alpha = torch.sqrt(clamped)

        grad_res = (go * alpha).to(residual.dtype) if ctx.needs_input_grad[0] else None
        grad_branch = (go * beta).to(branch.dtype) if ctx.needs_input_grad[1] else None
        grad_gate = None
        if ctx.needs_input_grad[2]:
            dbeta_dw = beta * (1.0 - beta)
            drad_dw = -sig_neg * (1.0 - sig_neg) * (1.0 + beta) + sig_neg * dbeta_dw
            dalpha_dw = torch.where(rad > gate_eps, 0.5 * drad_dw / alpha, torch.zeros_like(alpha))
            d_w = (go * (residual.float() * dalpha_dw + branch.float() * dbeta_dw)).sum(dim=tuple(range(go.ndim - 1)))
            grad_gate = (d_w / temperature).to(gate.dtype)
        return grad_res, grad_branch, grad_gate, None, None


def muse_spark_residual_gate(
    residual: torch.Tensor,
    branch: torch.Tensor,
    gate: torch.Tensor,
    *,
    temperature: float = 4.0,
    eps: float = 1e-12,
) -> torch.Tensor:
    """Bitwise-exact FP32 ``MuseSparkResidualGate`` (``alpha^2 + beta^2 = 1``) with fused Triton forward."""
    return _MuseSparkResidualGateFn.apply(residual, branch, gate, temperature, eps)


def muse_spark_residual_gate_rmsnorm(
    residual: torch.Tensor,
    branch: torch.Tensor,
    gate: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    temperature: float = 4.0,
    gate_eps: float = 1e-12,
    norm_eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused FP32 ``MuseSparkResidualGate`` + ``RMSNorm`` returning ``(new_stream, normed_stream)`` in one launch."""
    if (
        not torch.is_grad_enabled()
        and HAS_TRITON
        and muse_spark_fused_ops_enabled()
        and residual.is_cuda
        and residual.dtype == torch.bfloat16
        and branch.dtype == torch.bfloat16
        and residual.shape[-1] <= 16384
    ):
        orig_shape = residual.shape
        n_cols = orig_shape[-1]
        n_rows = residual.numel() // n_cols
        stream_out = torch.empty_like(residual)
        norm_out = torch.empty_like(residual)
        rstd_out = torch.empty((n_rows,), device=residual.device, dtype=torch.float32)
        block = triton.next_power_of_2(n_cols)
        _residual_gate_rmsnorm_fwd_kernel[(n_rows,)](
            residual.contiguous(),
            branch.contiguous(),
            gate.contiguous(),
            norm_weight.contiguous(),
            stream_out,
            norm_out,
            rstd_out,
            n_cols,
            float(temperature),
            float(gate_eps),
            float(norm_eps),
            HAS_NORM=True,
            BLOCK=block,
        )
        return stream_out, norm_out
    stream = muse_spark_residual_gate(residual, branch, gate, temperature=temperature, eps=gate_eps)
    s_f32 = stream.float()
    rstd = torch.rsqrt(s_f32.square().mean(dim=-1, keepdim=True) + norm_eps)
    normed = (s_f32 * rstd * (1.0 + norm_weight.float())).to(stream.dtype)
    return stream, normed


def muse_spark_centered_rmsnorm(x: torch.Tensor, weight: torch.Tensor, *, eps: float = 1e-6) -> torch.Tensor:
    """Fused single-pass ``MuseSparkTextCenteredRMSNorm`` (``norm(x) * (1 + weight)``) for CUDA inference."""
    if (
        not torch.is_grad_enabled()
        and HAS_TRITON
        and muse_spark_fused_ops_enabled()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.shape[-1] <= 16384
    ):
        n_cols = x.shape[-1]
        n_rows = x.numel() // n_cols
        out = torch.empty_like(x)
        block = triton.next_power_of_2(n_cols)
        _centered_rmsnorm_fwd_kernel[(n_rows,)](
            x.contiguous(),
            weight.contiguous(),
            out,
            n_cols,
            float(eps),
            BLOCK=block,
        )
        return out
    x_f32 = x.float()
    rstd = torch.rsqrt(x_f32.square().mean(dim=-1, keepdim=True) + eps)
    return (x_f32 * rstd * (1.0 + weight.float())).to(x.dtype)


def muse_spark_post_expert_norm_scale(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    routing_weight: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Fused ``MuseSpark`` ``(1 + w)`` post-expert RMSNorm with optional per-token routing scale."""
    if (
        not torch.is_grad_enabled()
        and HAS_TRITON
        and muse_spark_fused_ops_enabled()
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and x.shape[-1] <= 8192
    ):
        orig_shape = x.shape
        n_cols = orig_shape[-1]
        n_rows = x.numel() // n_cols
        out = torch.empty_like(x)
        has_rw = routing_weight is not None
        rw_flat = routing_weight.reshape(n_rows).contiguous() if has_rw else weight
        block = triton.next_power_of_2(n_cols)
        _post_expert_norm_fwd_kernel[(n_rows,)](
            x.contiguous(),
            weight.contiguous(),
            rw_flat,
            out,
            n_cols,
            float(eps),
            HAS_ROUTING_W=has_rw,
            BLOCK=block,
        )
        return out
    scaled = (x.float() * (1.0 + weight.float())).to(x.dtype)
    s_f32 = scaled.float()
    rstd = torch.rsqrt(s_f32.square().mean(dim=-1, keepdim=True) + eps)
    out = (s_f32 * rstd).to(x.dtype)
    if routing_weight is not None:
        out = (out.float() * routing_weight.float().unsqueeze(-1)).to(x.dtype)
    return out


def muse_spark_qk_norm_rope(
    q: torch.Tensor,  # [B, Hq, T, D]
    k: torch.Tensor,  # [B, Hkv, T, D]
    *,
    cos: torch.Tensor | None = None,  # [B, 1, T, D] or [1, 1, T, D]
    sin: torch.Tensor | None = None,  # [B, 1, T, D] or [1, 1, T, D]
    qk_scale_factor: float = 1.0,
    apply_rope: bool = True,
    eps: float = 1e-5,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Weightless per-head RMSNorm on ``Q`` and ``K``, optional ``qk_scale_factor``, and conditional RoPE."""
    q_f32 = q.float()
    k_f32 = k.float()
    q_norm = (q_f32 * torch.rsqrt(q_f32.square().mean(dim=-1, keepdim=True) + eps)).to(q.dtype)
    k_norm = (k_f32 * torch.rsqrt(k_f32.square().mean(dim=-1, keepdim=True) + eps)).to(k.dtype)
    if qk_scale_factor != 1.0:
        q_norm = (q_norm.float() * qk_scale_factor).to(q.dtype)
    if apply_rope and cos is not None and sin is not None:
        q_norm = _apply_rotary_half(q_norm, cos, sin)
        k_norm = _apply_rotary_half(k_norm, cos, sin)
    return q_norm, k_norm


def warm_muse_spark_fused_ops(device: torch.device, hidden_size: int = 8192, moe_hidden_size: int = 4096) -> None:
    """Pre-compile Triton Muse Spark kernels during model initialization before any DeepEP step."""
    if not (HAS_TRITON and muse_spark_fused_ops_enabled() and device.type == "cuda"):
        return
    with torch.no_grad():
        x = torch.zeros((2, hidden_size), device=device, dtype=torch.bfloat16)
        g = torch.zeros((hidden_size,), device=device, dtype=torch.bfloat16)
        nw = torch.ones((hidden_size,), device=device, dtype=torch.bfloat16)
        muse_spark_residual_gate(x, x, g)
        muse_spark_residual_gate_rmsnorm(x, x, g, nw)
        muse_spark_centered_rmsnorm(x, nw)
        xm = torch.zeros((2, moe_hidden_size), device=device, dtype=torch.bfloat16)
        wm = torch.zeros((moe_hidden_size,), device=device, dtype=torch.bfloat16)
        rw = torch.ones((2,), device=device, dtype=torch.float32)
        muse_spark_centered_rmsnorm(xm, wm)
        muse_spark_post_expert_norm_scale(xm, wm, routing_weight=None)
        muse_spark_post_expert_norm_scale(xm, wm, routing_weight=rw)


# --- internal ---


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary_half(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    return (x * cos + _rotate_half(x) * sin).to(x.dtype)
