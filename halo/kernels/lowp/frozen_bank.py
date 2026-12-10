"""Frozen expert weights kept in a release's block-scaled format (NVFP4 or MXFP8) and dequantized to bf16 per GEMM.

A bank holds one projection for this rank's experts in ``F.linear`` convention (``[E, N, K]``, blocks along ``K``).
The grouped GEMM dequantizes it for the call and again in backward instead of saving the bf16 weight, and gives the
weight no gradient: a bank is the frozen base under LoRA."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import fused_lowp_grouped_mm
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.lowp.dequant_triton import (
    FUSED_DEQUANT_BLOCK,
    dequantize_bank_triton,
    fused_lowp_grouped_mm_bwd_dx,
    fused_lowp_grouped_mm_fwd,
    supports_fused_dequant,
    supports_fused_lowp_grouped_mm,
)
from halo.kernels.lowp.quantization import FORMAT_BLOCK_SIZE, BlockScaledTensor, dequantize
from halo.kernels.lowp.spec import QuantFormat
from halo.log import warn_once

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from halo.models.moe.family_specs import FrozenExpertSlot

# ``dequantize`` holds int64 nibble indices and fp32 elements, ~15x its bf16 output, so it runs a few experts at a time.
_DEQUANT_EXPERT_CHUNK = 4

# (format, K) of the CUDA banks already reported on the eager path.
_eager_cuda_banks_warned: set[tuple[QuantFormat, int]] = set()


@dataclass(frozen=True)
class FrozenExpertBank:
    """``data``: ``[E, N, K/2]`` uint8 nibbles (NVFP4) or ``[E, N, K]`` e4m3 (MXFP8); ``scales``: one per block along
    ``K``; ``global_scale``: NVFP4's fp32 scale per expert ``[E]`` or per expert and row group ``[E, G]``."""

    quant_format: QuantFormat
    data: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.quant_format not in ("nvfp4", "mxfp8"):
            raise ValueError(f"frozen expert banks hold nvfp4 or mxfp8, got {self.quant_format!r}")
        expected_scales = (*self.data.shape[:-1], self.in_features // FORMAT_BLOCK_SIZE[self.quant_format])
        actual_global = None if self.global_scale is None else tuple(self.global_scale.shape)
        if self.quant_format == "mxfp8":
            global_ok, expected_global = actual_global is None, "none"
        else:
            global_ok = (
                actual_global is not None
                and actual_global[:1] == (self.num_experts,)
                and (
                    len(actual_global) == 1
                    or (len(actual_global) == 2 and actual_global[1] > 0 and self.out_features % actual_global[1] == 0)
                )
            )
            expected_global = f"[{self.num_experts}] or [{self.num_experts}, G] with G dividing {self.out_features}"
        if tuple(self.scales.shape) != expected_scales or not global_ok:
            raise ValueError(
                f"{self.quant_format} bank of data {list(self.data.shape)} needs scales {list(expected_scales)} and "
                f"global scale {expected_global}, got {list(self.scales.shape)} and {actual_global}"
            )

    @property
    def num_experts(self) -> int:
        return self.data.shape[0]

    @property
    def out_features(self) -> int:
        return self.data.shape[1]

    @property
    def in_features(self) -> int:
        return self.data.shape[2] * (2 if self.quant_format == "nvfp4" else 1)

    def dequantize_linear(self, start: int = 0, end: int | None = None) -> torch.Tensor:
        """Experts ``[start, end)`` as bf16 ``[E, N, K]``."""
        end = self.num_experts if end is None else end
        # One fused kernel on CUDA, bit-identical to the eager path below.
        if supports_fused_dequant(self.data, self.in_features):
            with torch.profiler.record_function(f"frozen_bank.dequantize_fused[{self.quant_format}]"):
                global_scale = None if self.global_scale is None else self.global_scale[start:end]
                return dequantize_bank_triton(
                    self.data[start:end], self.scales[start:end], global_scale, self.quant_format
                )
        if self.data.is_cuda:
            warn_once(
                logger,
                _eager_cuda_banks_warned,
                (self.quant_format, self.in_features),
                "A CUDA %s frozen expert bank of K=%d dequantizes on the eager path: the fused kernel takes K a "
                "multiple of %d.",
                self.quant_format,
                self.in_features,
                FUSED_DEQUANT_BLOCK,
            )
        packed = self.quant_format == "nvfp4"
        out = torch.empty(
            (end - start, self.out_features, self.in_features), dtype=torch.bfloat16, device=self.data.device
        )
        with torch.profiler.record_function(f"frozen_bank.dequantize[{self.quant_format}]"):
            for lo in range(start, end, _DEQUANT_EXPERT_CHUNK):
                hi = min(lo + _DEQUANT_EXPERT_CHUNK, end)
                chunk = BlockScaledTensor(
                    data=self.data[lo:hi],
                    scales=self.scales[lo:hi],
                    block_size=FORMAT_BLOCK_SIZE[self.quant_format],
                    axis=-1,
                    packed=packed,
                    pow2_scale=not packed,
                    global_scale=None if self.global_scale is None else self._row_global_scale(lo, hi),
                )
                out[lo - start : hi - start] = dequantize(chunk)
        return out

    def _row_global_scale(self, start: int, end: int) -> torch.Tensor:
        """Experts ``[start, end)``'s global scale per output row, ``[E, N, 1]``."""
        scale = self.global_scale[start:end].reshape(end - start, -1, 1)
        return scale.repeat_interleave(self.out_features // scale.shape[1], dim=1)


def warm_fused_lowp_grouped_mm_kernels(banks: Iterable[FrozenExpertBank]) -> None:
    """Pre-compile SM90+ persistent Tensor-Core lowp ``grouped_mm`` fwd + bwd_dx kernels for all ``BLOCK_M`` buckets
    at load time so no rank ever Triton-JITs mid-step under DeepEP."""
    if not fused_lowp_grouped_mm():
        return
    warmed: set[tuple[QuantFormat, int, bool]] = set()
    for bank in banks:
        if not supports_fused_lowp_grouped_mm(bank.data, bank.in_features, bank.out_features):
            continue
        even_n = bank.out_features % 64 == 0
        variant = (bank.quant_format, bank.in_features, even_n)
        if variant in warmed:
            continue
        warmed.add(variant)
        dev = bank.data.device
        d1 = bank.data[:1]
        s1 = bank.scales[:1]
        g1 = None if bank.global_scale is None else bank.global_scale[:1]
        with torch.no_grad():
            for rows in (16, 64, 160):
                offs = torch.tensor([rows], device=dev, dtype=torch.int32)
                a = torch.zeros((rows, bank.in_features), device=dev, dtype=torch.bfloat16)
                dy = torch.zeros((rows, bank.out_features), device=dev, dtype=torch.bfloat16)
                _ = fused_lowp_grouped_mm_fwd(a, d1, s1, g1, bank.quant_format, offs)
                _ = fused_lowp_grouped_mm_bwd_dx(dy, d1, s1, g1, bank.quant_format, offs)


def warm_fused_dequant_kernels(banks: Iterable[FrozenExpertBank]) -> None:
    """Launch the fused dequant (and SM90+ persistent Tensor-Core lowp grouped_mm) on one expert of each format and
    ``K`` among ``banks``, as a kernel's first launch compiles it. A bank on the eager path launches nothing."""
    bank_list = list(banks)
    warmed = set()
    for bank in bank_list:
        variant = (bank.quant_format, bank.in_features)
        if variant not in warmed and supports_fused_dequant(bank.data, bank.in_features):
            warmed.add(variant)
            bank.dequantize_linear(0, 1)
    warm_fused_lowp_grouped_mm_kernels(bank_list)


def build_frozen_banks(
    experts: nn.Module, slots: Sequence[FrozenExpertSlot], start: int, end: int, *, already_sharded: bool
) -> dict[str, FrozenExpertBank]:
    """Experts ``[start, end)`` of the container the load filled per ``slots``, one bank per projection keyed by its
    weight name; ``already_sharded`` when the container holds only this rank's experts."""
    rows = slice(None) if already_sharded else slice(start, end)
    banks = {}
    for slot in slots:
        data, scales = experts._buffers[slot.weight], experts._buffers[slot.scale]
        global_scale = None
        if data.dtype == torch.uint8:
            global_scale = experts._buffers[slot.global_scale][rows].float()
            if slot.global_denominator is not None:
                global_scale = global_scale / experts._buffers[slot.global_denominator].float()
            global_scale = global_scale.contiguous()
        quant_format = "nvfp4" if data.dtype == torch.uint8 else "mxfp8"
        banks[slot.weight] = FrozenExpertBank(
            quant_format, data[rows].contiguous(), scales[rows].contiguous(), global_scale
        )
    return banks


class _FrozenBankGroupedMM(Function):
    @staticmethod
    def forward(
        ctx,
        mat_a: torch.Tensor,
        offs: torch.Tensor | None,
        bank: FrozenExpertBank,
        grad_weight_callback: Callable[[torch.Tensor], None] | None,
        w4a16_forward: Callable[[torch.Tensor, FrozenExpertBank, torch.Tensor | None], torch.Tensor | None] | None,
    ) -> torch.Tensor:
        offs = None if offs is None else offs.to(torch.int32)
        ctx.bank = bank
        ctx.grad_weight_callback = grad_weight_callback
        if grad_weight_callback is not None:
            ctx.save_for_backward(mat_a, offs)
        else:
            ctx.save_for_backward(offs)
        if w4a16_forward is not None:
            fused_out = w4a16_forward(mat_a, bank, offs)
            if fused_out is not None:
                return fused_out
        if (
            fused_lowp_grouped_mm()
            and offs is not None
            and mat_a.dtype == torch.bfloat16
            and supports_fused_lowp_grouped_mm(bank.data, bank.in_features, bank.out_features)
        ):
            return fused_lowp_grouped_mm_fwd(mat_a, bank.data, bank.scales, bank.global_scale, bank.quant_format, offs)
        return F.grouped_mm(mat_a, bank.dequantize_linear().to(mat_a.dtype).transpose(1, 2), offs=offs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if ctx.grad_weight_callback is not None:
            mat_a, offs = ctx.saved_tensors
        else:
            (offs,) = ctx.saved_tensors
            mat_a = None
        needs_a = bool(ctx.needs_input_grad[0])
        needs_b = ctx.grad_weight_callback is not None
        grad_a = None
        if needs_a:
            if (
                fused_lowp_grouped_mm()
                and offs is not None
                and grad_output.dtype == torch.bfloat16
                and supports_fused_lowp_grouped_mm(ctx.bank.data, ctx.bank.in_features, ctx.bank.out_features)
            ):
                dy = grad_output
                if any(s == 0 for s in dy.stride()):
                    dy = (
                        torch.empty(dy.shape, dtype=dy.dtype, device=dy.device) if dy.numel() == 0 else dy.contiguous()
                    )
                grad_a = fused_lowp_grouped_mm_bwd_dx(
                    dy, ctx.bank.data, ctx.bank.scales, ctx.bank.global_scale, ctx.bank.quant_format, offs
                )
            else:
                weight = ctx.bank.dequantize_linear().to(grad_output.dtype).transpose(1, 2)
                grad_a, _ = grouped_mm_grads(mat_a, weight, grad_output, offs, needs_a=True, needs_b=False)
                del weight
        if needs_b:
            _, grad_b = grouped_mm_grads(mat_a, None, grad_output, offs, needs_a=False, needs_b=True)
            del mat_a
            if grad_b is not None:
                # grouped_mm_grads returns [E, K, N]; bank layout is F.linear [E, N, K].
                grad_b_enk = grad_b.transpose(1, 2).contiguous()
                del grad_b
                ctx.grad_weight_callback(grad_b_enk)
                del grad_b_enk
        return grad_a, None, None, None, None


class _FrozenBankSingleLinear(Function):
    @staticmethod
    def forward(
        ctx,
        mat_a: torch.Tensor,
        bank: FrozenExpertBank,
        expert_idx: int,
        grad_weight_callback: Callable[[torch.Tensor], None] | None,
    ) -> torch.Tensor:
        with torch.no_grad():
            weight = bank.dequantize_linear(expert_idx, expert_idx + 1)[0].to(mat_a.dtype)
        ctx.bank = bank
        ctx.expert_idx = expert_idx
        ctx.grad_weight_callback = grad_weight_callback
        if grad_weight_callback is not None:
            ctx.save_for_backward(mat_a)
        return mat_a @ weight.t()

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        with torch.no_grad():
            weight = ctx.bank.dequantize_linear(ctx.expert_idx, ctx.expert_idx + 1)[0].to(grad_output.dtype)
        grad_a = grad_output @ weight if ctx.needs_input_grad[0] else None
        if ctx.grad_weight_callback is not None:
            (mat_a,) = ctx.saved_tensors
            grad_w = grad_output.float().t() @ mat_a.float()  # [N, K]
            ctx.grad_weight_callback((ctx.expert_idx, grad_w))
        return grad_a, None, None, None


_w4a16_forward_hook: Callable[[torch.Tensor, FrozenExpertBank, torch.Tensor | None], torch.Tensor | None] | None = None


def register_w4a16_forward_hook(
    hook: Callable[[torch.Tensor, FrozenExpertBank, torch.Tensor | None], torch.Tensor | None] | None,
) -> None:
    """Register an optional fused W4A16 grouped-GEMM forward dispatcher for :func:`frozen_bank_grouped_mm`."""
    global _w4a16_forward_hook
    _w4a16_forward_hook = hook


def frozen_bank_grouped_mm(
    mat_a: torch.Tensor,
    bank: FrozenExpertBank,
    *,
    offs: torch.Tensor | None,
    grad_weight_callback: Callable[[torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """``[total_tokens, K]`` activations stacked by expert times the bank's ``[E, K, N]`` weights."""
    return _FrozenBankGroupedMM.apply(mat_a, offs, bank, grad_weight_callback, _w4a16_forward_hook)


def frozen_bank_linear_single(
    mat_a: torch.Tensor,
    bank: FrozenExpertBank,
    expert_idx: int,
    *,
    grad_weight_callback: Callable[[torch.Tensor], None] | None = None,
) -> torch.Tensor:
    """Single-expert ``[T_e, K] @ W[expert_idx].T`` over a frozen bank, with optional ``(idx, grad_w)`` callback."""
    return _FrozenBankSingleLinear.apply(mat_a, bank, expert_idx, grad_weight_callback)
