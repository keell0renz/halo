"""Frozen expert weights kept in a release's block-scaled format (NVFP4 or MXFP8) and dequantized to bf16 per GEMM.

A bank holds one projection for this rank's experts in ``F.linear`` convention (``[E, N, K]``, blocks along ``K``).
The grouped GEMM dequantizes it for the call and again in backward instead of saving the bf16 weight, and gives the
weight no gradient: a bank is the frozen base under LoRA."""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
from torch.autograd import Function

from halo.env import sm120_triton_grouped_mm
from halo.kernels.grouped_mm import fast_grouped_mm, grouped_mm_grads
from halo.kernels.lowp.dequant_triton import FUSED_DEQUANT_BLOCK, dequantize_bank_triton, supports_fused_dequant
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

# Two-slot pop-on-use cache so a checkpointed layer's recompute forward hands its transposed bf16 expert banks
# (gate_up_proj and down_proj) straight to the immediate backward without re-dequantizing them, then frees them.
_recompute_dequant_cache: list[tuple[tuple[int, int, int, tuple[int, ...], torch.dtype], torch.Tensor]] = []
# Looped-layer cache: banks visited multiple times within one forward pass (Inkling-2-Mini's 12 core layers x 3 passes
# = 75% of all MoE compute) stay cached in bf16 (+22.8 GiB) while routed tokens < 12k * 8 and free VRAM > 28 GiB, and
# evict to 0 GiB automatically on large-batch / >=16k-context steps.
_loop_bank_cache: dict[tuple[int, int, int, tuple[int, ...], torch.dtype], torch.Tensor] = {}
_seen_in_current_fwd: set[tuple[int, int, int, tuple[int, ...], torch.dtype]] = set()
_LOOP_CACHE_MAX_ROUTED_TOKENS = 12288 * 8
_LOOP_CACHE_MIN_FREE_BYTES = 28 * (1024**3)


@dataclass(frozen=True)
class FrozenExpertBank:
    """``data``: ``[E, N, K/2]`` uint8 nibbles (NVFP4) or ``[E, N, K]`` e4m3 (MXFP8); ``scales``: one per block along
    ``K``; ``global_scale``: NVFP4's fp32 per-expert scale ``[E]``."""

    quant_format: QuantFormat
    data: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.quant_format not in ("nvfp4", "mxfp8"):
            raise ValueError(f"frozen expert banks hold nvfp4 or mxfp8, got {self.quant_format!r}")
        expected_scales = (*self.data.shape[:-1], self.in_features // FORMAT_BLOCK_SIZE[self.quant_format])
        expected_global = (self.num_experts,) if self.quant_format == "nvfp4" else None
        actual_global = None if self.global_scale is None else tuple(self.global_scale.shape)
        if tuple(self.scales.shape) != expected_scales or actual_global != expected_global:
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

    def dequantize_linear(
        self,
        start: int = 0,
        end: int | None = None,
        *,
        active_offs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Experts ``[start, end)`` as bf16 ``[E, N, K]``."""
        end = self.num_experts if end is None else end
        # One fused kernel on CUDA, bit-identical to the eager path below.
        if supports_fused_dequant(self.data, self.in_features):
            with torch.profiler.record_function(f"frozen_bank.dequantize_fused[{self.quant_format}]"):
                global_scale = None if self.global_scale is None else self.global_scale[start:end]
                offs_for_kernel = active_offs if (start == 0 and end == self.num_experts) else None
                if offs_for_kernel is None:
                    return dequantize_bank_triton(
                        self.data[start:end],
                        self.scales[start:end],
                        global_scale,
                        self.quant_format,
                    )
                return dequantize_bank_triton(
                    self.data[start:end],
                    self.scales[start:end],
                    global_scale,
                    self.quant_format,
                    offs=offs_for_kernel,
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
                    global_scale=None if self.global_scale is None else self.global_scale[lo:hi].view(-1, 1, 1),
                )
                out[lo - start : hi - start] = dequantize(chunk)
        return out


def warm_fused_dequant_kernels(banks: Iterable[FrozenExpertBank]) -> None:
    """Launch the fused dequant on one expert of each format and ``K`` among ``banks``, as a kernel's first launch
    compiles it. A bank on the eager path launches nothing."""
    warmed = set()
    for bank in banks:
        variant = (bank.quant_format, bank.in_features)
        if variant not in warmed and supports_fused_dequant(bank.data, bank.in_features):
            warmed.add(variant)
            bank.dequantize_linear(0, 1)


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
            amax = experts._buffers[slot.amax][rows]
            global_scale = (amax.float() / experts._buffers[slot.denominator].float()).contiguous()
        quant_format = "nvfp4" if data.dtype == torch.uint8 else "mxfp8"
        banks[slot.weight] = FrozenExpertBank(
            quant_format, data[rows].contiguous(), scales[rows].contiguous(), global_scale
        )
    return banks


def _bank_cache_key(bank: FrozenExpertBank, dtype: torch.dtype) -> tuple[int, int, int, tuple[int, ...], torch.dtype]:
    return (bank.data.data_ptr(), bank.data._version, bank.scales._version, tuple(bank.data.shape), dtype)


# Skip holding 1.89 GiB of cached dequantized banks across recompute->backward once total routed pairs reach 24k * 8.
_RECOMPUTE_CACHE_MAX_ROUTED_TOKENS = 24576 * 8


def _active_offs_if_safe(mat_a: torch.Tensor, offs: torch.Tensor | None) -> torch.Tensor | None:
    if (
        offs is not None
        and mat_a.is_cuda
        and sm120_triton_grouped_mm()
        and torch.cuda.get_device_capability(mat_a.device)[0] >= 12
    ):
        return offs
    return None


class _FrozenBankGroupedMM(Function):
    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, offs: torch.Tensor | None, bank: FrozenExpertBank) -> torch.Tensor:
        offs = None if offs is None else offs.to(torch.int32)
        ctx.bank = bank
        ctx.save_for_backward(offs)
        grad_on = torch.is_grad_enabled() and mat_a.requires_grad
        m_rows = mat_a.shape[0]
        key = _bank_cache_key(bank, mat_a.dtype)

        if m_rows >= _LOOP_CACHE_MAX_ROUTED_TOKENS and _loop_bank_cache:
            _loop_bank_cache.clear()
            _seen_in_current_fwd.clear()

        in_seq_band = 512 <= m_rows < _LOOP_CACHE_MAX_ROUTED_TOKENS
        weight_ekn = _loop_bank_cache.get(key) if in_seq_band else None
        if weight_ekn is None:
            is_loop_repeat = (
                in_seq_band
                and mat_a.is_cuda
                and mat_a.device.type == "cuda"
                and key in _seen_in_current_fwd
            )
            if is_loop_repeat and torch.cuda.mem_get_info(mat_a.device)[0] > _LOOP_CACHE_MIN_FREE_BYTES:
                weight_ekn = bank.dequantize_linear().to(mat_a.dtype).transpose(1, 2)
                _loop_bank_cache[key] = weight_ekn
            else:
                if in_seq_band and mat_a.is_cuda and mat_a.device.type == "cuda":
                    _seen_in_current_fwd.add(key)
                active_offs = _active_offs_if_safe(mat_a, offs)
                weight_ekn = bank.dequantize_linear(active_offs=active_offs).to(mat_a.dtype).transpose(1, 2)
                if grad_on:
                    if m_rows < _RECOMPUTE_CACHE_MAX_ROUTED_TOKENS:
                        _recompute_dequant_cache.append((key, weight_ekn))
                        if len(_recompute_dequant_cache) > 2:
                            _recompute_dequant_cache.pop(0)
                    elif _recompute_dequant_cache:
                        _recompute_dequant_cache.clear()
        return fast_grouped_mm(mat_a, weight_ekn, offs=offs)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if _seen_in_current_fwd:
            _seen_in_current_fwd.clear()
        (offs,) = ctx.saved_tensors
        key = _bank_cache_key(ctx.bank, grad_output.dtype)
        weight = _loop_bank_cache.get(key)
        if weight is None:
            for idx in range(len(_recompute_dequant_cache) - 1, -1, -1):
                if _recompute_dequant_cache[idx][0] == key:
                    weight = _recompute_dequant_cache.pop(idx)[1]
                    break
        if weight is None:
            active_offs = _active_offs_if_safe(grad_output, offs)
            weight = ctx.bank.dequantize_linear(active_offs=active_offs).to(grad_output.dtype).transpose(1, 2)
        grad_a, _ = grouped_mm_grads(None, weight, grad_output, offs, needs_a=ctx.needs_input_grad[0], needs_b=False)
        return grad_a, None, None


def frozen_bank_grouped_mm(mat_a: torch.Tensor, bank: FrozenExpertBank, *, offs: torch.Tensor | None) -> torch.Tensor:
    """``[total_tokens, K]`` activations stacked by expert times the bank's ``[E, K, N]`` weights."""
    return _FrozenBankGroupedMM.apply(mat_a, offs, bank)
