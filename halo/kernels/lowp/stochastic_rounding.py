"""Batched 3D Triton Philox stochastic rounding for BF16, MXFP8, NVFP4, and native MXFP4 (E2M1 + UE8M0) banks.

Builds on public MIT-licensed ``keell0renz/ov-grpo`` (https://github.com/keell0renz/ov-grpo) sub-ULP
stochastic rounding formulations.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton: Any = None
    tl: Any = None
    HAS_TRITON = False

_FP4_GRID_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_FP8_E4M3_MAX: float = 448.0
_FP8_E4M3_MIN_NORMAL: float = 2.0**-6
_FP8_E4M3_SUBNORM_STEP: float = 2.0**-9


@torch.no_grad()
def stochastic_rms_step_bf16_(
    param: torch.Tensor,  # [...] bf16 or fp32 (modified in-place)
    grad: torch.Tensor,  # [...] bf16 or fp32
    lr_step: float,
    seed: int,
    eps: float = 1e-20,
    *,
    changed_flag_out: torch.Tensor | None = None,  # [1] int32 on param.device
    per_expert_changed_out: torch.Tensor | None = None,  # [E] int32 on param.device
) -> None:
    """In-place unit-RMS step ``param <- SR(param - lr_step * grad / rms(grad))`` with zero host syncs.

    When ``changed_flag_out`` is provided, only elements whose rounded value differs from ``param`` are written,
    ``changed_flag_out[0]`` is set to ``1`` iff at least one element flipped, ``per_expert_changed_out[e]`` is set
    to ``1`` for each expert ``e`` with a bit flip, and ``param._version`` is left for the caller to batch-bump.
    """
    if lr_step == 0.0 or param.numel() == 0:
        return
    if param.dtype == torch.float32:
        g_f32 = grad.float()
        rms = g_f32.square().mean().sqrt().clamp_min(eps)
        delta = (g_f32 / rms).clamp(-2.0, 2.0) * (-lr_step)
        if changed_flag_out is not None:
            new_val = param + delta
            changed = new_val != param
            if bool(changed.any()):
                param.copy_(new_val)
                changed_flag_out.fill_(1)
                if per_expert_changed_out is not None and param.ndim >= 2:
                    num_e = int(per_expert_changed_out.numel())
                    if num_e > 0 and param.numel() % num_e == 0:
                        e_any = changed.reshape(num_e, -1).any(dim=1).to(torch.int32)
                        per_expert_changed_out.bitwise_or_(e_any)
        else:
            param.add_(delta)
        return

    if (
        HAS_TRITON
        and param.is_cuda
        and param.is_contiguous()
        and grad.is_contiguous()
        and param.dtype == torch.bfloat16
    ):
        rms_t = grad.float().square().mean().sqrt()  # [1] on GPU, no .item() sync
        n_el = param.numel()
        block = 1024
        track_changed = changed_flag_out is not None
        track_experts = (
            track_changed
            and per_expert_changed_out is not None
            and per_expert_changed_out.numel() > 0
            and n_el % int(per_expert_changed_out.numel()) == 0
        )
        elems_per_expert = n_el // int(per_expert_changed_out.numel()) if track_experts else n_el
        expert_aligned = bool(track_experts and (elems_per_expert % block == 0))
        _bf16_rms_sr_kernel[(triton.cdiv(n_el, block),)](
            param,
            grad,
            rms_t,
            changed_flag_out if track_changed else rms_t,
            per_expert_changed_out if track_experts else rms_t,
            float(lr_step),
            float(eps),
            int(seed) & 0x7FFFFFFF,
            n_el,
            elems_per_expert,
            TRACK_CHANGED=track_changed,
            TRACK_EXPERTS=track_experts,
            EXPERT_ALIGNED=expert_aligned,
            BLOCK=block,
        )
        if not track_changed:
            torch.autograd.graph.increment_version(param)
        return

    _bf16_rms_sr_fallback_(
        param,
        grad,
        lr_step,
        seed,
        eps,
        changed_flag_out=changed_flag_out,
        per_expert_changed_out=per_expert_changed_out,
    )


@torch.no_grad()
def tiled_lm_head_global_rms_step_bf16_(
    lm_head_weight: torch.Tensor,  # [V, D] bf16/fp32 (modified in-place)
    h_valid: torch.Tensor,  # [M, D] bf16/fp32
    d_logits_fn: Any,  # callable(rs: int, re: int, logits_tile: Tensor [M, tile]) -> d_logits_tile [M, tile] fp32
    lr_step: float,
    seed: int,
    vocab_tile: int = 16384,
    eps: float = 1e-20,
) -> torch.Tensor:
    """Two-pass full-vocabulary ``global_rms`` ``lm_head`` update and ``d_hidden`` pullback without ``[M, V]`` logits."""
    vocab_size, hidden_dim = lm_head_weight.shape
    h_f32 = h_valid.float()  # [M, D]
    d_hidden = torch.zeros_like(h_f32)  # [M, D]

    if h_valid.shape[0] == 0:
        return d_hidden.to(h_valid.dtype)

    sq_sum = torch.zeros((), device=lm_head_weight.device, dtype=torch.float32)
    for rs in range(0, vocab_size, vocab_tile):
        re = min(vocab_size, rs + vocab_tile)
        w_tile = lm_head_weight[rs:re].float()  # [tile, D]
        logits_tile = h_f32 @ w_tile.T  # [M, tile]
        dl_tile = d_logits_fn(rs, re, logits_tile)  # [M, tile] fp32
        d_hidden.add_(dl_tile @ w_tile)
        if lr_step != 0.0:
            g_tile = dl_tile.T @ h_f32  # [tile, D]
            sq_sum.add_(g_tile.square().sum())

    if lr_step == 0.0:
        return d_hidden.to(h_valid.dtype)

    global_rms = (sq_sum / float(vocab_size * hidden_dim)).sqrt()
    used_triton = False

    for rs in range(0, vocab_size, vocab_tile):
        re = min(vocab_size, rs + vocab_tile)
        w_slice = lm_head_weight[rs:re]
        logits_tile = h_f32 @ w_slice.float().T
        dl_tile = d_logits_fn(rs, re, logits_tile)
        g_tile = dl_tile.T @ h_f32  # [tile, D] fp32
        if w_slice.dtype == torch.float32:
            w_slice.addcdiv_(g_tile, global_rms.clamp_min(eps), value=-lr_step)
        elif HAS_TRITON and w_slice.is_cuda and w_slice.is_contiguous() and w_slice.dtype == torch.bfloat16:
            n_el = w_slice.numel()
            block = 1024
            _bf16_rms_sr_kernel[(triton.cdiv(n_el, block),)](
                w_slice,
                g_tile.contiguous(),
                global_rms,
                global_rms,
                global_rms,
                float(lr_step),
                float(eps),
                (int(seed) + rs) & 0x7FFFFFFF,
                n_el,
                n_el,
                TRACK_CHANGED=False,
                TRACK_EXPERTS=False,
                EXPERT_ALIGNED=False,
                BLOCK=block,
            )
            used_triton = True
        else:
            _bf16_apply_precomputed_rms_fallback_(w_slice, g_tile, global_rms, lr_step, seed + rs, eps)

    if used_triton:
        torch.autograd.graph.increment_version(lm_head_weight)
    return d_hidden.to(h_valid.dtype)


@torch.no_grad()
def quantize_mxfp4(
    weight: torch.Tensor,  # [..., N, K] fp32/bf16 (K divisible by 32)
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize a tensor to packed ``MXFP4`` (``E2M1`` ``[..., N, K//2]`` uint8 + ``UE8M0`` ``[..., N, K//32]`` uint8)."""
    if weight.shape[-1] % 32 != 0:
        raise ValueError(f"MXFP4 requires K divisible by 32, got shape {tuple(weight.shape)}")
    orig_shape = weight.shape
    w_f32 = weight.float().reshape(*orig_shape[:-1], orig_shape[-1] // 32, 32)  # [..., N, K//32, 32]
    amax = w_f32.abs().amax(dim=-1)  # [..., N, K//32]
    # UE8M0 power-of-two scale s = 2^(e - 127) such that amax / s <= 6.0
    needed = (amax / 6.0).clamp_min(2.0**-126)
    exp_u8 = (torch.ceil(torch.log2(needed)) + 127.0).clamp(1.0, 254.0).to(torch.uint8)
    exp_u8 = torch.where(amax == 0.0, torch.full_like(exp_u8, 127), exp_u8)
    scale = torch.ldexp(torch.ones_like(amax, dtype=torch.float32), exp_u8.to(torch.int32) - 127)
    normed = (w_f32 / scale.unsqueeze(-1)).clamp(-6.0, 6.0)

    grid = torch.tensor(_FP4_GRID_VALUES, device=weight.device, dtype=torch.float32)
    sgn_bit = torch.where(normed < 0.0, 8, 0)
    ax = normed.abs()
    diffs = (ax.unsqueeze(-1) - grid).abs()  # [..., N, K//32, 32, 8]
    mag_code = diffs.argmin(dim=-1)
    sgn_bit = torch.where(mag_code == 0, torch.zeros_like(sgn_bit), sgn_bit)
    nibbles = (sgn_bit | mag_code).to(torch.uint8).reshape(*orig_shape[:-1], orig_shape[-1] // 2, 2)
    packed = nibbles[..., 0] | (nibbles[..., 1] << 4)
    return packed.contiguous(), exp_u8.contiguous()


@torch.no_grad()
def dequant_mxfp4(
    packed_u8: torch.Tensor,  # [..., N, K // 2] uint8 (lo=even, hi=odd)
    scales_ue8m0: torch.Tensor,  # [..., N, K // 32] uint8 (E8M0, bias 127)
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Dequantize a packed ``MXFP4`` (``E2M1`` + ``UE8M0``) tensor into ``dtype``."""
    grid = torch.tensor(_FP4_GRID_VALUES, device=packed_u8.device, dtype=torch.float32)
    lo = (packed_u8 & 0x0F).to(torch.long)
    hi = ((packed_u8 >> 4) & 0x0F).to(torch.long)
    lo_val = torch.where((lo & 8) != 0, -grid[lo & 7], grid[lo & 7])
    hi_val = torch.where((hi & 8) != 0, -grid[hi & 7], grid[hi & 7])
    unpacked = torch.stack((lo_val, hi_val), dim=-1).reshape(*packed_u8.shape[:-1], -1)  # [..., N, K]
    u8_scales = scales_ue8m0.view(torch.uint8)
    s_f32 = torch.ldexp(torch.ones_like(u8_scales, dtype=torch.float32), u8_scales.to(torch.int32) - 127)
    return (unpacked * s_f32.repeat_interleave(32, dim=-1)).to(dtype)


@torch.no_grad()
def batched_sr_mxfp4_rms_step_(
    packed_u8: torch.Tensor,  # [E, N, K // 2] uint8 packed E2M1 nibbles (modified in-place)
    scales_ue8m0: torch.Tensor,  # [E, N, K // 32] uint8 UE8M0 block scales (modified in-place on overflow)
    grad: torch.Tensor,  # [E, N, K] bf16 or fp32
    lr_step: float,
    seed: int,
    eps: float = 1e-20,
    rms_normalize: bool = True,
) -> None:
    """Zero-sync batched 3D Philox stochastic rounding over all ``E`` native ``MXFP4`` (``E2M1`` + ``UE8M0``) experts.

    Each 32-element microblock (16 packed bytes + 1 ``UE8M0`` power-of-two scale byte) is decoded, updated by
    ``-lr_step * grad / rms(grad)`` (or raw ``-lr_step * grad`` when ``rms_normalize=False``), scale-bumped on rare
    block overflow (``max|w'| > 6 * 2^(e - 127)``), and stochastically rounded onto the 8-point ``E2M1`` magnitude grid
    ``[0, 0.5, 1, 1.5, 2, 3, 4, 6]`` using ``tl.randint`` Philox entropy with ``0.0 MB`` optimizer state.
    """
    if lr_step == 0.0 or packed_u8.numel() == 0:
        return
    num_e, n_rows, half_k = packed_u8.shape
    k_cols = half_k * 2
    if k_cols % 32 != 0:
        raise ValueError(f"MXFP4 requires K divisible by 32, got K={k_cols}")
    k_blocks = k_cols // 32

    if rms_normalize:
        rms_per_e = grad.float().reshape(num_e, -1).square().mean(dim=1).sqrt()  # [E] on GPU
    else:
        rms_per_e = torch.ones((num_e,), device=packed_u8.device, dtype=torch.float32)

    u8_scales = scales_ue8m0.view(torch.uint8)
    if (
        HAS_TRITON
        and packed_u8.is_cuda
        and packed_u8.is_contiguous()
        and u8_scales.is_contiguous()
        and grad.is_contiguous()
    ):
        total_blocks = num_e * n_rows * k_blocks
        _batched_mxfp4_sr_kernel[(total_blocks,)](
            packed_u8,
            u8_scales,
            grad,
            rms_per_e,
            float(lr_step),
            float(eps),
            int(seed) & 0x7FFFFFFF,
            n_rows * k_blocks,
        )
        torch.autograd.graph.increment_version(packed_u8)
        return

    _batched_mxfp4_sr_fallback_(packed_u8, u8_scales, grad.float(), rms_per_e, lr_step, seed, eps)


@torch.no_grad()
def batched_sr_mxfp8_rms_step_(
    data_f8: torch.Tensor,  # [E, N, K] float8_e4m3fn (modified in-place)
    scales_u8: torch.Tensor,  # [E, N, K // 32] uint8 or float8_e8m0fnu (read-only)
    grad: torch.Tensor,  # [E, N, K] bf16 or fp32
    lr_step: float,
    seed: int,
    eps: float = 1e-20,
) -> None:
    """Zero-sync batched 3D sub-ULP Philox stochastic rounding over all ``E`` MXFP8 experts in one launch."""
    if lr_step == 0.0 or data_f8.numel() == 0:
        return
    num_e, n_rows, k_cols = data_f8.shape
    g_f32 = grad.float()
    rms_per_e = g_f32.reshape(num_e, -1).square().mean(dim=1).sqrt()  # [E] on GPU

    u8_data = data_f8.view(torch.uint8)
    u8_scales = scales_u8.view(torch.uint8)

    if (
        HAS_TRITON
        and data_f8.is_cuda
        and u8_data.is_contiguous()
        and u8_scales.is_contiguous()
        and grad.is_contiguous()
    ):
        k_blocks = k_cols // 32
        total_blocks = num_e * n_rows * k_blocks
        _batched_mxfp8_sr_kernel[(total_blocks,)](
            u8_data,
            u8_scales,
            grad,
            rms_per_e,
            float(lr_step),
            float(eps),
            int(seed) & 0x7FFFFFFF,
            n_rows * k_blocks,
        )
        torch.autograd.graph.increment_version(data_f8)
        return

    _batched_mxfp8_sr_fallback_(u8_data, u8_scales, g_f32, rms_per_e, lr_step, seed, eps)


@dataclass
class FactoredRMSState:
    """Adafactor-style row/col FP32 second-moment EMA (``r_ema [E, N]`` + ``c_ema [E, K]`` = 0.15 GiB/GPU on 822B EP8)."""

    r_ema: torch.Tensor
    c_ema: torch.Tensor
    step: int = 0
    beta2: float = 0.99

    @classmethod
    def zeros(
        cls, num_experts: int, n_rows: int, k_cols: int, *, device: torch.device, beta2: float = 0.99
    ) -> FactoredRMSState:
        return cls(
            r_ema=torch.zeros((num_experts, n_rows), device=device, dtype=torch.float32),
            c_ema=torch.zeros((num_experts, k_cols), device=device, dtype=torch.float32),
            step=0,
            beta2=beta2,
        )

    @torch.no_grad()
    def update_and_inv_sqrt(self, grad: torch.Tensor, eps: float = 1e-12) -> tuple[torch.Tensor, torch.Tensor]:
        """Update row/col EMAs from ``grad [E, N, K]`` in 4-expert L2-friendly slices (0.5 GiB vs 8.0 GiB transient)."""
        num_e, n_rows, k_cols = grad.shape
        row_ms = torch.empty((num_e, n_rows), device=grad.device, dtype=torch.float32)
        col_ms = torch.zeros((num_e, k_cols), device=grad.device, dtype=torch.float32)
        chunk = 4
        for e0 in range(0, num_e, chunk):
            e1 = min(num_e, e0 + chunk)
            g_sq = grad[e0:e1].float().square()
            row_ms[e0:e1] = g_sq.mean(dim=-1)
            col_ms[e0:e1] = g_sq.mean(dim=-2)
        self.step += 1
        if self.step == 1:
            self.r_ema.copy_(row_ms)
            self.c_ema.copy_(col_ms)
        else:
            alpha = 1.0 - self.beta2
            self.r_ema.lerp_(row_ms, alpha)
            self.c_ema.lerp_(col_ms, alpha)
        r_mean = self.r_ema.mean(dim=-1, keepdim=True).clamp_min(eps)
        r_norm = self.r_ema / r_mean
        inv_r_sqrt = torch.rsqrt(r_norm.clamp_min(eps))
        inv_c_sqrt = torch.rsqrt(self.c_ema.clamp_min(eps))
        return inv_r_sqrt.contiguous(), inv_c_sqrt.contiguous()


@torch.no_grad()
def batched_sr_nvfp4_rms_step_(
    packed_u8: torch.Tensor,  # [E, N, K // 2] uint8 packed E2M1 nibbles (modified in-place)
    scales_f8: torch.Tensor,  # [E, N, K // 16] float8_e4m3fn or uint8 (modified in-place on overflow)
    global_scale: torch.Tensor,  # [E] or [E, G] float32 per-expert/group outer scale (read-only)
    grad: torch.Tensor,  # [E, N, K] bf16 or fp32
    lr_step: float,
    seed: int,
    eps: float = 1e-20,
    *,
    factored_state: FactoredRMSState | None = None,
) -> None:
    """Zero-sync batched 3D sub-ULP Philox stochastic rounding over all ``E`` NVFP4 experts (``[E]`` or ``[E, G]``
    global scales) with optional Factored row/col RMS preconditioning and dynamic E4M3 block-scale overflow bumps."""
    if lr_step == 0.0 or packed_u8.numel() == 0:
        return
    num_e, n_rows, half_k = packed_u8.shape
    k_cols = half_k * 2

    scales_e4m3 = scales_f8.view(torch.float8_e4m3fn)
    gscale_f32 = global_scale.float().contiguous()
    scale_groups = gscale_f32.shape[1] if gscale_f32.dim() == 2 else 1
    rows_per_scale = n_rows // scale_groups

    if factored_state is not None:
        inv_r_sqrt, inv_c_sqrt = factored_state.update_and_inv_sqrt(grad, eps=max(eps, 1e-12))
        rms_per_e = torch.ones((num_e,), device=packed_u8.device, dtype=torch.float32)
        use_factored = True
    else:
        rms_chunks = [
            grad[e0 : min(num_e, e0 + 4)].float().reshape(min(num_e, e0 + 4) - e0, -1).square().mean(dim=1).sqrt()
            for e0 in range(0, num_e, 4)
        ]
        rms_per_e = torch.cat(rms_chunks, dim=0)
        inv_r_sqrt = rms_per_e
        inv_c_sqrt = rms_per_e
        use_factored = False

    if (
        HAS_TRITON
        and packed_u8.is_cuda
        and packed_u8.is_contiguous()
        and scales_e4m3.is_contiguous()
        and grad.is_contiguous()
    ):
        k_blocks = k_cols // 16
        blks_per_prog = 16 if k_blocks >= 16 else max(1, triton.next_power_of_2(k_blocks))
        grid = (num_e * n_rows, triton.cdiv(k_blocks, blks_per_prog))
        _batched_nvfp4_sr_kernel[grid](
            packed_u8,
            scales_e4m3.view(torch.uint8),
            gscale_f32,
            grad,
            rms_per_e,
            inv_r_sqrt,
            inv_c_sqrt,
            float(lr_step),
            float(eps),
            int(seed) & 0x7FFFFFFF,
            n_rows,
            k_blocks,
            rows_per_scale,
            USE_FACTORED=use_factored,
            BLOCKS_PER_PROG=blks_per_prog,
        )
        torch.autograd.graph.increment_version(packed_u8)
        return

    _batched_nvfp4_sr_fallback_(
        packed_u8,
        scales_e4m3,
        gscale_f32,
        grad.float(),
        rms_per_e,
        lr_step,
        seed,
        eps,
        inv_r_sqrt=inv_r_sqrt if use_factored else None,
        inv_c_sqrt=inv_c_sqrt if use_factored else None,
    )


def warm_stochastic_rounding_kernels() -> None:
    """Pre-compile the BF16, MXFP4, MXFP8, and NVFP4 Triton stochastic rounding kernels on the active CUDA device."""
    if not (HAS_TRITON and torch.cuda.is_available()):
        return
    dev = torch.device("cuda", torch.cuda.current_device())
    p_bf16 = torch.zeros((64,), device=dev, dtype=torch.bfloat16)
    g_bf16 = torch.ones((64,), device=dev, dtype=torch.bfloat16)
    stochastic_rms_step_bf16_(p_bf16, g_bf16, 1e-4, 1)
    f_changed = torch.zeros((1,), device=dev, dtype=torch.int32)
    e_changed = torch.zeros((2,), device=dev, dtype=torch.int32)
    p_e_bf16 = torch.zeros((2, 1024), device=dev, dtype=torch.bfloat16)
    g_e_bf16 = torch.ones((2, 1024), device=dev, dtype=torch.bfloat16)
    stochastic_rms_step_bf16_(p_bf16, g_bf16, 1e-4, 1, changed_flag_out=f_changed)
    stochastic_rms_step_bf16_(
        p_e_bf16, g_e_bf16, 1e-4, 1, changed_flag_out=f_changed, per_expert_changed_out=e_changed
    )

    d_mx4 = torch.zeros((2, 4, 16), device=dev, dtype=torch.uint8)
    s_mx4 = torch.full((2, 4, 1), 127, device=dev, dtype=torch.uint8)
    g_mx = torch.ones((2, 4, 32), device=dev, dtype=torch.bfloat16)
    batched_sr_mxfp4_rms_step_(d_mx4, s_mx4, g_mx, 1e-4, 1)

    d_mx = torch.zeros((2, 4, 32), device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)
    s_mx = torch.full((2, 4, 1), 127, device=dev, dtype=torch.uint8)
    batched_sr_mxfp8_rms_step_(d_mx, s_mx, g_mx, 1e-4, 1)

    d_nv = torch.zeros((2, 4, 16), device=dev, dtype=torch.uint8)
    s_nv = torch.zeros((2, 4, 2), device=dev, dtype=torch.uint8).view(torch.float8_e4m3fn)
    gs_nv = torch.ones((2,), device=dev, dtype=torch.float32)
    batched_sr_nvfp4_rms_step_(d_nv, s_nv, gs_nv, g_mx, 1e-4, 1)
    gs_nv2 = torch.ones((2, 2), device=dev, dtype=torch.float32)
    f_state = FactoredRMSState.zeros(2, 4, 32, device=dev)
    batched_sr_nvfp4_rms_step_(d_nv, s_nv, gs_nv2, g_mx, 1e-4, 2, factored_state=f_state)


# --- internal ---


if HAS_TRITON:

    @triton.jit
    def _bf16_rms_sr_kernel(
        Param_ptr,
        Grad_ptr,
        RMS_ptr,
        ChangedFlag_ptr,
        ExpertChanged_ptr,
        lr_step,
        eps,
        seed,
        n_elements,
        elems_per_expert,
        TRACK_CHANGED: tl.constexpr,
        TRACK_EXPERTS: tl.constexpr,
        EXPERT_ALIGNED: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        rms = tl.load(RMS_ptr).to(tl.float32)
        if rms <= eps:
            return
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements

        w_bf16 = tl.load(Param_ptr + offs, mask=mask, other=0.0).to(tl.bfloat16)
        w = w_bf16.to(tl.float32)
        g = tl.load(Grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        norm_g = tl.minimum(tl.maximum(g / rms, -2.0), 2.0)
        updated = w - lr_step * norm_g

        bits = updated.to(tl.uint32, bitcast=True)
        raw_i32 = tl.randint(seed, offs)
        noise = raw_i32.to(tl.uint32, bitcast=True) & 0xFFFF
        rounded_bits = (bits + noise) & 0xFFFF0000
        out = rounded_bits.to(tl.float32, bitcast=True).to(tl.bfloat16)

        if TRACK_CHANGED:
            changed = mask & (out.to(tl.float32) != w)
            tl.store(Param_ptr + offs, out, mask=changed)
            any_changed = tl.max(changed.to(tl.int32), axis=0)
            if any_changed != 0:
                tl.store(ChangedFlag_ptr, 1)
                if TRACK_EXPERTS:
                    if EXPERT_ALIGNED:
                        e_idx = (pid * BLOCK) // elems_per_expert
                        tl.store(ExpertChanged_ptr + e_idx, 1)
                    else:
                        e_offs = offs // elems_per_expert
                        tl.store(ExpertChanged_ptr + e_offs, 1, mask=changed)
        else:
            tl.store(Param_ptr + offs, out, mask=mask)

    @triton.jit
    def _decode_e4m3_byte(u8_val):
        sign = ((u8_val >> 7) & 1).to(tl.float32)
        exp = ((u8_val >> 3) & 0xF).to(tl.int32)
        mant = (u8_val & 0x7).to(tl.float32)
        sub_val = mant * (2.0**-9)
        norm_val = (1.0 + mant * 0.125) * tl.exp2((exp - 7).to(tl.float32))
        mag = tl.where(exp == 0, sub_val, norm_val)
        mag = tl.where((exp == 15) & (u8_val & 0x7 == 7), 0.0, mag)
        return tl.where(sign > 0.0, -mag, mag)

    @triton.jit
    def _encode_e4m3_sr(val, u_rand):
        sign_bit = tl.where(val < 0.0, 0x80, 0).to(tl.uint32)
        ax = tl.minimum(tl.abs(val), 448.0)

        sub_scaled = ax * 512.0
        sub_lo = tl.floor(sub_scaled)
        sub_frac = sub_scaled - sub_lo
        sub_q = tl.minimum(sub_lo + tl.where(u_rand < sub_frac, 1.0, 0.0), 8.0).to(tl.uint32)
        sub_code = tl.where(sub_q == 8, 0x08, sub_q)

        safe_ax = tl.maximum(ax, 2.0**-6)
        exp_unbiased = tl.floor(tl.log2(safe_ax)).to(tl.int32)
        exp_unbiased = tl.minimum(tl.maximum(exp_unbiased, -6), 8)
        eb = (exp_unbiased + 7).to(tl.uint32)
        base = tl.exp2(exp_unbiased.to(tl.float32))
        step = base * 0.125
        m_real = (safe_ax - base) / step
        m_lo = tl.floor(m_real)
        m_frac = m_real - m_lo
        m_inc = tl.where(u_rand < m_frac, 1.0, 0.0)
        m_q = (m_lo + m_inc).to(tl.uint32)

        carry = m_q >= 8
        eb_out = tl.where(carry, eb + 1, eb)
        mq_out = tl.where(carry, 0, m_q)
        at_max = (eb_out == 15) & (mq_out >= 6)
        mq_out = tl.where(at_max, 6, mq_out)
        norm_code = (eb_out << 3) | (mq_out & 0x7)

        code = tl.where(ax < (2.0**-6), sub_code, norm_code)
        code = tl.where(ax == 0.0, 0, code)
        return (sign_bit | code).to(tl.uint8)

    @triton.jit
    def _batched_mxfp8_sr_kernel(
        DataU8_ptr,
        ScalesU8_ptr,
        Grad_ptr,
        RMS_ptr,
        lr_step,
        eps,
        seed,
        blocks_per_expert,
    ):
        pid = tl.program_id(0)
        e_idx = pid // blocks_per_expert
        rms = tl.load(RMS_ptr + e_idx).to(tl.float32)
        if rms <= eps:
            return

        scale_u8 = tl.load(ScalesU8_ptr + pid).to(tl.int32)
        block_scale = tl.exp2((scale_u8 - 127).to(tl.float32))
        if block_scale <= 0.0:
            return

        lanes = tl.arange(0, 32)
        offs = pid * 32 + lanes
        raw_u8 = tl.load(DataU8_ptr + offs).to(tl.uint32)
        w_norm = _decode_e4m3_byte(raw_u8)
        g_val = tl.load(Grad_ptr + offs).to(tl.float32)

        w_new_norm = w_norm - (lr_step * g_val) / (rms * block_scale)
        u_rand = tl.rand(seed, offs)
        new_u8 = _encode_e4m3_sr(w_new_norm, u_rand)
        tl.store(DataU8_ptr + offs, new_u8)

    @triton.jit
    def _decode_e2m1_nibble(nib):
        sign = ((nib >> 3) & 1).to(tl.float32)
        code = nib & 0x7
        mag = tl.where(
            code < 4,
            code.to(tl.float32) * 0.5,
            tl.where(code == 4, 2.0, tl.where(code == 5, 3.0, tl.where(code == 6, 4.0, 6.0))),
        )
        return tl.where(sign > 0.0, -mag, mag)

    @triton.jit
    def _encode_e2m1_sr(val, u_rand):
        """Branchless unbiased SR onto 8-point E2M1 magnitude grid ``[0, 0.5, 1, 1.5, 2, 3, 4, 6]``."""
        sign_bit = tl.where(val < 0.0, 8, 0).to(tl.uint32)
        ax = tl.minimum(tl.abs(val), 6.0)

        lo_code = tl.where(
            ax < 0.5,
            0,
            tl.where(
                ax < 1.0,
                1,
                tl.where(
                    ax < 1.5,
                    2,
                    tl.where(ax < 2.0, 3, tl.where(ax < 3.0, 4, tl.where(ax < 4.0, 5, 6))),
                ),
            ),
        ).to(tl.uint32)
        lo_val = tl.where(
            ax < 0.5,
            0.0,
            tl.where(
                ax < 1.0,
                0.5,
                tl.where(
                    ax < 1.5,
                    1.0,
                    tl.where(ax < 2.0, 1.5, tl.where(ax < 3.0, 2.0, tl.where(ax < 4.0, 3.0, 4.0))),
                ),
            ),
        )
        width = tl.where(ax < 2.0, 0.5, tl.where(ax < 4.0, 1.0, 2.0))
        prob_up = (ax - lo_val) / width
        inc = tl.where((ax < 6.0) & (u_rand < prob_up), 1, 0).to(tl.uint32)
        mag_code = tl.where(ax >= 6.0, 7, lo_code + inc)
        mag_code = tl.where(ax == 0.0, 0, mag_code)
        sign_bit = tl.where(mag_code == 0, 0, sign_bit)
        return (sign_bit | mag_code).to(tl.uint8)

    @triton.jit
    def _batched_mxfp4_sr_kernel(
        PackedU8_ptr,  # [total_blocks, 16] uint8
        ScalesUE8M0_ptr,  # [total_blocks] uint8
        Grad_ptr,  # [total_blocks, 32] bf16/fp32
        RMS_ptr,  # [E] fp32
        lr_step,
        eps,
        seed,
        blocks_per_expert,
    ):
        """Native MXFP4 (32-element E2M1 + UE8M0) sub-ULP Philox stochastic rounding kernel."""
        pid = tl.program_id(0)
        e_idx = pid // blocks_per_expert
        rms = tl.load(RMS_ptr + e_idx).to(tl.float32)
        if rms <= eps:
            return

        scale_u8 = tl.load(ScalesUE8M0_ptr + pid).to(tl.int32)
        block_scale = tl.exp2((scale_u8 - 127).to(tl.float32))
        if block_scale <= 0.0:
            return

        byte_lanes = tl.arange(0, 16)
        byte_offs = pid * 16 + byte_lanes
        packed = tl.load(PackedU8_ptr + byte_offs).to(tl.uint32)

        w_even = _decode_e2m1_nibble(packed & 0xF) * block_scale
        w_odd = _decode_e2m1_nibble((packed >> 4) & 0xF) * block_scale

        grad_even_offs = pid * 32 + byte_lanes * 2
        grad_odd_offs = grad_even_offs + 1
        g_even = tl.load(Grad_ptr + grad_even_offs).to(tl.float32)
        g_odd = tl.load(Grad_ptr + grad_odd_offs).to(tl.float32)

        step_mult = lr_step / rms
        t_even = w_even - step_mult * g_even
        t_odd = w_odd - step_mult * g_odd

        # Rare block overflow check: bump UE8M0 exponent if max|w'| > 6.0 * block_scale
        b_max = tl.maximum(tl.max(tl.abs(t_even), axis=0), tl.max(tl.abs(t_odd), axis=0))
        need_bump = b_max > (6.0 * block_scale)
        needed_exp = tl.ceil(tl.log2(tl.maximum(b_max / 6.0, 2.0**-126))).to(tl.int32) + 127
        eff_u8 = tl.minimum(tl.maximum(tl.where(need_bump, needed_exp, scale_u8), 1), 254)
        if need_bump:
            tl.store(ScalesUE8M0_ptr + pid, eff_u8.to(tl.uint8))
        eff_scale = tl.exp2((eff_u8 - 127).to(tl.float32))

        norm_even = t_even / eff_scale
        norm_odd = t_odd / eff_scale

        # Convert 32-bit Philox integer output of tl.randint into uniform [0, 1) with 24-bit mantissa precision
        r_even = (tl.randint(seed, grad_even_offs).to(tl.uint32, bitcast=True) >> 8).to(tl.float32) * (2.0**-24)
        r_odd = (tl.randint(seed ^ 0x5A5A5A5A, grad_odd_offs).to(tl.uint32, bitcast=True) >> 8).to(tl.float32) * (
            2.0**-24
        )

        q_lo = _encode_e2m1_sr(norm_even, r_even)
        q_hi = _encode_e2m1_sr(norm_odd, r_odd)
        out_byte = (q_lo | (q_hi << 4)).to(tl.uint8)
        tl.store(PackedU8_ptr + byte_offs, out_byte)

    @triton.jit(do_not_specialize=["n_rows", "k_blocks", "rows_per_scale"])
    def _batched_nvfp4_sr_kernel(
        PackedU8_ptr,
        ScalesU8_ptr,
        GlobalScale_ptr,
        Grad_ptr,
        RMS_ptr,
        InvR_ptr,
        InvC_ptr,
        lr_step,
        eps,
        seed,
        n_rows,
        k_blocks,
        rows_per_scale,
        USE_FACTORED: tl.constexpr,
        BLOCKS_PER_PROG: tl.constexpr,
    ):
        # 2D-vectorized [BLOCKS_PER_PROG, 8] bytes/program with int64 indexing (safe above 2B elements on EP=4 B300).
        row_global = tl.program_id(0).to(tl.int64)
        blk_base = tl.program_id(1).to(tl.int64) * BLOCKS_PER_PROG
        e_idx = row_global // n_rows
        if not USE_FACTORED:
            rms = tl.load(RMS_ptr + e_idx).to(tl.float32)
            if rms <= eps:
                return
        else:
            rms = 1.0

        g_idx = row_global // rows_per_scale
        g_scale = tl.load(GlobalScale_ptr + g_idx).to(tl.float32)
        if g_scale <= 1e-30:
            return

        blk_offs = blk_base + tl.arange(0, BLOCKS_PER_PROG).to(tl.int64)  # [BPP]
        blk_mask = blk_offs < k_blocks
        scale_pids = row_global * k_blocks + blk_offs  # [BPP]
        scale_u8 = tl.load(ScalesU8_ptr + scale_pids, mask=blk_mask, other=0).to(tl.uint32)
        local_scale = _decode_e4m3_byte(scale_u8)  # [BPP]
        eff_scale = local_scale * g_scale  # [BPP]

        byte_lanes = tl.arange(0, 8).to(tl.int64)  # [8]
        byte_offs = scale_pids[:, None] * 8 + byte_lanes[None, :]  # [BPP, 8]
        mask_2d = blk_mask[:, None]
        packed = tl.load(PackedU8_ptr + byte_offs, mask=mask_2d, other=0).to(tl.uint32)

        w_even = _decode_e2m1_nibble(packed & 0xF) * eff_scale[:, None]
        w_odd = _decode_e2m1_nibble((packed >> 4) & 0xF) * eff_scale[:, None]

        grad_even_offs = scale_pids[:, None] * 16 + byte_lanes[None, :] * 2
        grad_odd_offs = grad_even_offs + 1
        g_even = tl.load(Grad_ptr + grad_even_offs, mask=mask_2d, other=0.0).to(tl.float32)
        g_odd = tl.load(Grad_ptr + grad_odd_offs, mask=mask_2d, other=0.0).to(tl.float32)

        if USE_FACTORED:
            inv_r = tl.load(InvR_ptr + row_global).to(tl.float32)
            col_even = blk_offs[:, None] * 16 + byte_lanes[None, :] * 2
            col_odd = col_even + 1
            k_cols = k_blocks.to(tl.int64) * 16
            inv_c_even = tl.load(InvC_ptr + e_idx * k_cols + col_even, mask=mask_2d, other=1.0).to(tl.float32)
            inv_c_odd = tl.load(InvC_ptr + e_idx * k_cols + col_odd, mask=mask_2d, other=1.0).to(tl.float32)
            d_even = tl.minimum(tl.maximum(g_even * inv_r * inv_c_even, -2.0), 2.0) * lr_step
            d_odd = tl.minimum(tl.maximum(g_odd * inv_r * inv_c_odd, -2.0), 2.0) * lr_step
        else:
            d_even = tl.minimum(tl.maximum(g_even / rms, -2.0), 2.0) * lr_step
            d_odd = tl.minimum(tl.maximum(g_odd / rms, -2.0), 2.0) * lr_step

        t_even = w_even - d_even
        t_odd = w_odd - d_odd

        b_max = tl.maximum(tl.max(tl.abs(t_even), axis=1), tl.max(tl.abs(t_odd), axis=1))  # [BPP]
        need_bump = blk_mask & ((b_max > (6.0 * eff_scale)) | ((eff_scale <= 1e-30) & (b_max > 0.0)))
        target_local = tl.minimum(tl.maximum(b_max / (6.0 * g_scale), 2.0**-9), 448.0)
        new_s_f8 = target_local.to(tl.float8e4nv)
        tl.store(ScalesU8_ptr + scale_pids, new_s_f8.to(tl.uint8, bitcast=True), mask=need_bump)
        eff_scale = tl.where(need_bump, new_s_f8.to(tl.float32) * g_scale, eff_scale)

        safe_scale = tl.where(eff_scale > 1e-30, eff_scale, 1.0)
        valid_2d = mask_2d & (eff_scale[:, None] > 1e-30)
        new_even = t_even / safe_scale[:, None]
        new_odd = t_odd / safe_scale[:, None]

        # Mix int32 Philox counters cleanly without int32 overflow.
        rng_key_e = (grad_even_offs & 0x7FFFFFFF).to(tl.int32) ^ ((grad_even_offs >> 31).to(tl.int32) * 0x45D9F3B)
        rng_key_o = (grad_odd_offs & 0x7FFFFFFF).to(tl.int32) ^ ((grad_odd_offs >> 31).to(tl.int32) * 0x45D9F3B)
        u_even = tl.rand(seed, rng_key_e)
        u_odd = tl.rand(seed ^ 0x5A5A5A5A, rng_key_o)

        q_lo = _encode_e2m1_sr(new_even, u_even)
        q_hi = _encode_e2m1_sr(new_odd, u_odd)
        out_byte = (q_lo | (q_hi << 4)).to(tl.uint8)
        tl.store(PackedU8_ptr + byte_offs, out_byte, mask=valid_2d)


def _bf16_apply_precomputed_rms_fallback_(
    param: torch.Tensor,
    grad_f32: torch.Tensor,
    rms_t: torch.Tensor,
    lr_step: float,
    seed: int,
    eps: float,
    *,
    changed_flag_out: torch.Tensor | None = None,
    per_expert_changed_out: torch.Tensor | None = None,
) -> None:
    rms_val = float(rms_t.item())
    if rms_val <= eps:
        return
    updated = param.float() - lr_step * (grad_f32 / rms_val).clamp(-2.0, 2.0)
    gen = torch.Generator(device=param.device).manual_seed(int(seed) & 0x7FFFFFFF)
    noise = torch.randint(0, 65536, param.shape, device=param.device, generator=gen, dtype=torch.int32)
    bits = updated.view(torch.int32)
    rounded = ((bits.to(torch.int64) + noise.to(torch.int64)) & ~0xFFFF).to(torch.int32)
    out_bf16 = rounded.view(torch.float32).to(torch.bfloat16)
    if changed_flag_out is not None:
        changed = out_bf16 != param
        if bool(changed.any()):
            param.copy_(out_bf16)
            changed_flag_out.fill_(1)
            if per_expert_changed_out is not None and per_expert_changed_out.numel() > 0:
                num_e = int(per_expert_changed_out.numel())
                if param.numel() % num_e == 0:
                    e_any = changed.reshape(num_e, -1).any(dim=1).to(torch.int32)
                    per_expert_changed_out.bitwise_or_(e_any)
        return
    param.copy_(out_bf16)


def _bf16_rms_sr_fallback_(
    param: torch.Tensor,
    grad: torch.Tensor,
    lr_step: float,
    seed: int,
    eps: float,
    *,
    changed_flag_out: torch.Tensor | None = None,
    per_expert_changed_out: torch.Tensor | None = None,
) -> None:
    g_f32 = grad.float()
    rms_t = g_f32.square().mean().sqrt()
    _bf16_apply_precomputed_rms_fallback_(
        param,
        g_f32,
        rms_t,
        lr_step,
        seed,
        eps,
        changed_flag_out=changed_flag_out,
        per_expert_changed_out=per_expert_changed_out,
    )


def _batched_mxfp4_sr_fallback_(
    packed_u8: torch.Tensor,
    scales_ue8m0: torch.Tensor,
    grad_f32: torch.Tensor,
    rms_per_e: torch.Tensor,
    lr_step: float,
    seed: int,
    eps: float,
) -> None:
    num_e, n_rows, half_k = packed_u8.shape
    k_cols = half_k * 2
    k_blocks = k_cols // 32
    grid = torch.tensor(_FP4_GRID_VALUES, device=packed_u8.device, dtype=torch.float32)
    gen = torch.Generator(device=packed_u8.device).manual_seed(int(seed) & 0x7FFFFFFF)

    for e_idx in range(num_e):
        rms_v = float(rms_per_e[e_idx].item())
        if rms_v <= eps:
            continue
        exp_s = scales_ue8m0[e_idx].to(torch.int32) - 127
        b_scale = torch.ldexp(torch.ones_like(exp_s, dtype=torch.float32), exp_s)  # [N, K//32]
        raw = packed_u8[e_idx]
        nib_lo = (raw & 0xF).to(torch.long)
        nib_hi = ((raw >> 4) & 0xF).to(torch.long)

        def _dec(nib: torch.Tensor) -> torch.Tensor:
            sgn = torch.where((nib & 8) != 0, -1.0, 1.0)
            return sgn * grid[nib & 7]

        w_full = torch.stack([_dec(nib_lo), _dec(nib_hi)], dim=-1).view(n_rows, k_blocks, 32)
        t_cur = w_full * b_scale.unsqueeze(-1) - (lr_step / rms_v) * grad_f32[e_idx].view(n_rows, k_blocks, 32)

        b_max = t_cur.abs().amax(dim=-1)
        overflow = b_max > (6.0 * b_scale)
        if bool(overflow.any().item()):
            needed_exp = (
                (torch.ceil(torch.log2((b_max / 6.0).clamp_min(2.0**-126))) + 127.0).clamp(1.0, 254.0).to(torch.uint8)
            )
            scales_ue8m0[e_idx].copy_(torch.where(overflow, needed_exp, scales_ue8m0[e_idx]))
            exp_s = scales_ue8m0[e_idx].to(torch.int32) - 127
            b_scale = torch.ldexp(torch.ones_like(exp_s, dtype=torch.float32), exp_s)

        w_upd = (t_cur / b_scale.unsqueeze(-1)).view(n_rows, k_cols)
        sgn_bit = torch.where(w_upd < 0.0, 8, 0)
        ax = w_upd.abs().clamp(max=6.0)
        idx_hi = torch.searchsorted(grid, ax).clamp(1, 7)
        idx_lo = idx_hi - 1
        v_lo = grid[idx_lo]
        v_hi = grid[idx_hi]
        prob = (ax - v_lo) / (v_hi - v_lo).clamp_min(1e-12)
        u_r = torch.rand(ax.shape, device=ax.device, generator=gen, dtype=torch.float32)
        mag_c = torch.where(ax >= 6.0, torch.full_like(idx_lo, 7), idx_lo + (u_r < prob).to(torch.long))
        mag_c = torch.where(ax == 0.0, torch.zeros_like(mag_c), mag_c)
        sgn_bit = torch.where(mag_c == 0, torch.zeros_like(sgn_bit), sgn_bit)
        codes = (sgn_bit | mag_c).to(torch.uint8).view(n_rows, half_k, 2)
        packed_u8[e_idx].copy_(codes[..., 0] | (codes[..., 1] << 4))


def _batched_mxfp8_sr_fallback_(
    u8_data: torch.Tensor,
    u8_scales: torch.Tensor,
    grad_f32: torch.Tensor,
    rms_per_e: torch.Tensor,
    lr_step: float,
    seed: int,
    eps: float,
) -> None:
    num_e, n_rows, k_cols = u8_data.shape
    k_blocks = k_cols // 32
    gen = torch.Generator(device=u8_data.device).manual_seed(int(seed) & 0x7FFFFFFF)

    for e_idx in range(num_e):
        rms_v = float(rms_per_e[e_idx].item())
        if rms_v <= eps:
            continue
        exp_s = u8_scales[e_idx].to(torch.int32) - 127
        b_scale = torch.ldexp(torch.ones_like(exp_s, dtype=torch.float32), exp_s)  # [N, K//32]
        w_cur = u8_data[e_idx].view(torch.float8_e4m3fn).float().view(n_rows, k_blocks, 32)
        g_cur = grad_f32[e_idx].view(n_rows, k_blocks, 32)
        safe_scale = b_scale.unsqueeze(-1).clamp_min(1e-38)
        w_upd = w_cur - (lr_step / rms_v) * (g_cur / safe_scale)
        w_upd = torch.where(b_scale.unsqueeze(-1) > 0.0, w_upd, w_cur)

        signs = torch.where(w_upd < 0.0, -1.0, 1.0)
        ax = w_upd.abs().clamp(max=_FP8_E4M3_MAX)
        u_rand = torch.rand(ax.shape, device=ax.device, generator=gen, dtype=torch.float32)

        sub_scaled = ax / _FP8_E4M3_SUBNORM_STEP
        sub_lo = sub_scaled.floor()
        sub_q = (sub_lo + (u_rand < (sub_scaled - sub_lo)).float()).clamp(max=8.0) * _FP8_E4M3_SUBNORM_STEP

        safe_ax = ax.clamp(min=_FP8_E4M3_MIN_NORMAL)
        exp_u = torch.floor(torch.log2(safe_ax)).clamp(-6.0, 8.0)
        step = torch.exp2(exp_u) * 0.125
        m_real = (safe_ax - torch.exp2(exp_u)) / step
        m_lo = m_real.floor()
        norm_q = (torch.exp2(exp_u) + (m_lo + (u_rand < (m_real - m_lo)).float()) * step).clamp(max=_FP8_E4M3_MAX)

        q_mag = torch.where(ax < _FP8_E4M3_MIN_NORMAL, sub_q, norm_q)
        q_mag = torch.where(ax == 0.0, torch.zeros_like(q_mag), q_mag)
        q_signed = (signs * q_mag).to(torch.float8_e4m3fn)
        u8_data[e_idx].copy_(q_signed.view(torch.uint8).view(n_rows, k_cols))


def _batched_nvfp4_sr_fallback_(
    packed_u8: torch.Tensor,
    scales_e4m3: torch.Tensor,
    gscale_f32: torch.Tensor,
    grad_f32: torch.Tensor,
    rms_per_e: torch.Tensor,
    lr_step: float,
    seed: int,
    eps: float,
    *,
    inv_r_sqrt: torch.Tensor | None = None,
    inv_c_sqrt: torch.Tensor | None = None,
) -> None:
    num_e, n_rows, half_k = packed_u8.shape
    k_cols = half_k * 2
    k_blocks = k_cols // 16
    scale_groups = gscale_f32.shape[1] if gscale_f32.dim() == 2 else 1
    rows_per_scale = n_rows // scale_groups
    grid = torch.tensor(_FP4_GRID_VALUES, device=packed_u8.device, dtype=torch.float32)
    gen = torch.Generator(device=packed_u8.device).manual_seed(int(seed) & 0x7FFFFFFF)

    for e_idx in range(num_e):
        if inv_r_sqrt is None:
            rms_v = float(rms_per_e[e_idx].item())
            if rms_v <= eps:
                continue
        else:
            rms_v = 1.0
        g_row = (
            gscale_f32[e_idx].reshape(-1, 1).repeat_interleave(rows_per_scale, dim=0)
            if gscale_f32.dim() == 2
            else torch.full((n_rows, 1), float(gscale_f32[e_idx].item()), device=packed_u8.device, dtype=torch.float32)
        )  # [N, 1]
        eff_scale = scales_e4m3[e_idx].float() * g_row  # [N, K//16]
        raw = packed_u8[e_idx]
        nib_lo = (raw & 0xF).to(torch.long)
        nib_hi = ((raw >> 4) & 0xF).to(torch.long)

        def _dec(nib: torch.Tensor) -> torch.Tensor:
            sgn = torch.where((nib & 8) != 0, -1.0, 1.0)
            return sgn * grid[nib & 7]

        w_full = torch.stack([_dec(nib_lo), _dec(nib_hi)], dim=-1).view(n_rows, k_blocks, 16)
        w_real = w_full * eff_scale.unsqueeze(-1)
        g_cur = grad_f32[e_idx]  # [N, K]
        if inv_r_sqrt is not None and inv_c_sqrt is not None:
            delta = (g_cur * inv_r_sqrt[e_idx].unsqueeze(-1) * inv_c_sqrt[e_idx].unsqueeze(0)).clamp(
                -2.0, 2.0
            ) * lr_step
        else:
            delta = (g_cur / rms_v).clamp(-2.0, 2.0) * lr_step
        t_cur = w_real - delta.view(n_rows, k_blocks, 16)

        b_max = t_cur.abs().amax(dim=-1)  # [N, K//16]
        valid_g = g_row > 1e-30
        need_bump = valid_g & ((b_max > (6.0 * eff_scale)) | ((eff_scale <= 1e-30) & (b_max > 0.0)))
        if bool(need_bump.any().item()):
            safe_g = g_row.clamp_min(1e-30)
            target_local = (b_max / (6.0 * safe_g)).clamp(min=2.0**-9, max=_FP8_E4M3_MAX).to(torch.float8_e4m3fn)
            scales_e4m3[e_idx].copy_(torch.where(need_bump, target_local, scales_e4m3[e_idx]))
            eff_scale = scales_e4m3[e_idx].float() * g_row

        valid_s = eff_scale.unsqueeze(-1) > 1e-30
        safe_s = eff_scale.unsqueeze(-1).clamp_min(1e-30)
        w_upd = torch.where(valid_s, t_cur / safe_s, w_full).view(n_rows, k_cols)

        sgn_bit = torch.where(w_upd < 0.0, 8, 0)
        ax = w_upd.abs().clamp(max=6.0)
        idx_hi = torch.searchsorted(grid, ax).clamp(1, 7)
        idx_lo = idx_hi - 1
        v_lo = grid[idx_lo]
        v_hi = grid[idx_hi]
        prob = (ax - v_lo) / (v_hi - v_lo).clamp_min(1e-12)
        u_r = torch.rand(ax.shape, device=ax.device, generator=gen, dtype=torch.float32)
        mag_c = torch.where(ax >= 6.0, torch.full_like(idx_lo, 7), idx_lo + (u_r < prob).to(torch.long))
        mag_c = torch.where(ax == 0.0, torch.zeros_like(mag_c), mag_c)
        sgn_bit = torch.where(mag_c == 0, torch.zeros_like(sgn_bit), sgn_bit)
        codes = (sgn_bit | mag_c).to(torch.uint8).view(n_rows, half_k, 2)
        packed_u8[e_idx].copy_(codes[..., 0] | (codes[..., 1] << 4))
