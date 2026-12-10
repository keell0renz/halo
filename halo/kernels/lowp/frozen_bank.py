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

from halo.env import fused_lowp_grouped_mm, fused_lowp_max_routed_tokens, sm120_triton_grouped_mm
from halo.kernels.grouped_mm import fast_grouped_mm, grouped_mm_grads, warm_grouped_mm_kernels
from halo.kernels.lowp.dequant_triton import (
    FUSED_DEQUANT_BLOCK,
    dequantize_bank_triton,
    fused_lowp_grouped_mm_bwd_dx,
    fused_lowp_grouped_mm_fwd,
    supports_fused_dequant,
    supports_fused_lowp_grouped_mm,
)
from halo.kernels.lowp.nvfp4_tc_gemm import warm_nvfp4_tc_gemm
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
# Repeated-visit bank cache: banks visited multiple times per forward stay cached in bf16 while routed token-expert
# pairs stay below the arithmetic-intensity ceiling and free HBM covers safety headroom; evicted automatically when
# headroom tightens or routed token volume exceeds the cache ceiling.
_loop_bank_cache: dict[tuple[int, int, int, tuple[int, ...], torch.dtype], torch.Tensor] = {}
_seen_in_current_fwd: set[tuple[int, int, int, tuple[int, ...], torch.dtype]] = set()
_LOOP_CACHE_MAX_ROUTED_TOKENS = 128 * 768
_LOOP_CACHE_MIN_FREE_BYTES = 28 * (1024**3)


@dataclass(frozen=True)
class FrozenExpertBank:
    """``data``: ``[E, N, K/2]`` uint8 nibbles (NVFP4) or ``[E, N, K]`` e4m3 (MXFP8); ``scales``: one per block along
    ``K``; ``global_scale``: NVFP4's fp32 per-expert ``[E]`` or per-expert-group ``[E, G]`` scale."""

    quant_format: QuantFormat
    data: torch.Tensor
    scales: torch.Tensor
    global_scale: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if self.quant_format not in ("nvfp4", "mxfp8"):
            raise ValueError(f"frozen expert banks hold nvfp4 or mxfp8, got {self.quant_format!r}")
        expected_scales = (*self.data.shape[:-1], self.in_features // FORMAT_BLOCK_SIZE[self.quant_format])
        actual_global = None if self.global_scale is None else tuple(self.global_scale.shape)
        if self.quant_format == "nvfp4":
            global_ok = actual_global is not None and (
                actual_global == (self.num_experts,)
                or (
                    len(actual_global) == 2
                    and actual_global[0] == self.num_experts
                    and actual_global[1] >= 1
                    and self.out_features % actual_global[1] == 0
                )
            )
            expected_global_desc = f"({self.num_experts},) or ({self.num_experts}, G)"
        else:
            global_ok = actual_global is None
            expected_global_desc = "None"
        if tuple(self.scales.shape) != expected_scales or not global_ok:
            raise ValueError(
                f"{self.quant_format} bank of data {list(self.data.shape)} needs scales {list(expected_scales)} and "
                f"global scale {expected_global_desc}, got {list(self.scales.shape)} and {actual_global}"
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
                g_chunk = None
                if self.global_scale is not None:
                    gs = self.global_scale[lo:hi]
                    if gs.ndim == 2:
                        rows_per_scale = self.out_features // gs.shape[1]
                        g_chunk = gs.repeat_interleave(rows_per_scale, dim=1).unsqueeze(-1)
                    else:
                        g_chunk = gs.view(-1, 1, 1)
                chunk = BlockScaledTensor(
                    data=self.data[lo:hi],
                    scales=self.scales[lo:hi],
                    block_size=FORMAT_BLOCK_SIZE[self.quant_format],
                    axis=-1,
                    packed=packed,
                    pow2_scale=not packed,
                    global_scale=g_chunk,
                )
                out[lo - start : hi - start] = dequantize(chunk)
        return out


def warm_fused_dequant_kernels(banks: Iterable[FrozenExpertBank]) -> None:
    """Launch the fused dequant (and SM90+ on-chip lowp grouped_mm + CUDA NVFP4 helper) on one expert of each format
    and ``K`` among ``banks``, so first use never JITs mid-step."""
    warmed = set()
    warmed_lowp = set()
    warmed_cuda_nvfp4 = False
    for bank in banks:
        variant = (bank.quant_format, bank.in_features)
        if variant not in warmed and supports_fused_dequant(bank.data, bank.in_features):
            warmed.add(variant)
            bank.dequantize_linear(0, 1)
        num_g = 1 if (bank.global_scale is None or bank.global_scale.ndim == 1) else int(bank.global_scale.shape[1])
        lowp_var = (bank.quant_format, bank.in_features, bank.out_features, num_g)
        if (
            fused_lowp_grouped_mm()
            and lowp_var not in warmed_lowp
            and supports_fused_lowp_grouped_mm(bank.data, bank.in_features, bank.out_features)
        ):
            warmed_lowp.add(lowp_var)
            dev = bank.data.device
            if bank.quant_format == "nvfp4" and not warmed_cuda_nvfp4:
                warmed_cuda_nvfp4 = True
                warm_nvfp4_tc_gemm(dev)
            d1 = bank.data[:1]
            s1 = bank.scales[:1]
            g1 = None if bank.global_scale is None else bank.global_scale[:1]
            warm_grouped_mm_kernels(dev)
            for rows in (8, 16, 32, 64, 160, 256):
                offs = torch.tensor([rows], device=dev, dtype=torch.int32)
                a = torch.zeros((rows, bank.in_features), device=dev, dtype=torch.bfloat16)
                dy = torch.zeros((rows, bank.out_features), device=dev, dtype=torch.bfloat16)
                _ = fused_lowp_grouped_mm_fwd(a, d1, s1, g1, bank.quant_format, offs)
                _ = fused_lowp_grouped_mm_bwd_dx(dy, d1, s1, g1, bank.quant_format, offs)


def is_loop_bank_cached(bank: FrozenExpertBank, dtype: torch.dtype) -> bool:
    """Whether ``bank`` already holds a dequantized ``dtype`` copy in the looped-layer cache."""
    key = (bank.data.data_ptr(), bank.data._version, bank.scales._version, tuple(bank.data.shape), dtype)
    return key in _loop_bank_cache


def evict_frozen_bank_caches() -> None:
    """Release all cached BF16 dequantized expert banks to reclaim VRAM on long-context steps."""
    _loop_bank_cache.clear()
    _recompute_dequant_cache.clear()
    _seen_in_current_fwd.clear()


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


# Skip retaining dequantized banks across recompute->backward once routed token-expert volume reaches the HBM ceiling.
_RECOMPUTE_CACHE_MAX_ROUTED_TOKENS = 128 * 1536


def _active_offs_if_safe(mat_a: torch.Tensor, offs: torch.Tensor | None) -> torch.Tensor | None:
    if (
        offs is not None
        and mat_a.is_cuda
        and sm120_triton_grouped_mm()
        and torch.cuda.get_device_capability(mat_a.device)[0] >= 12
    ):
        return offs
    return None


# Arithmetic-intensity ridge (routed token-expert pairs) where on-chip fused dequant+GEMM beats uncached BF16 dequant.
_UNCACHED_FUSED_MAX_ROUTED = {"nvfp4": 128 * 160, "mxfp8": 128 * 320}


def _can_use_fused_lowp_mm(mat_a: torch.Tensor, bank: FrozenExpertBank, offs: torch.Tensor | None) -> bool:
    return (
        fused_lowp_grouped_mm()
        and offs is not None
        and mat_a.is_cuda
        and mat_a.dtype == torch.bfloat16
        and supports_fused_lowp_grouped_mm(bank.data, bank.in_features, bank.out_features)
    )


def _prefer_fused_uncached(m_rows: int, bank: FrozenExpertBank) -> bool:
    return m_rows <= _UNCACHED_FUSED_MAX_ROUTED.get(bank.quant_format, 2048 * 8)


def _available_vram(device: torch.device) -> int:
    free_driver, _ = torch.cuda.mem_get_info(device)
    reserved = torch.cuda.memory_reserved(device)
    allocated = torch.cuda.memory_allocated(device)
    return int(free_driver + max(0, reserved - allocated))


@torch.no_grad()
def frozen_bank_mm_fwd(
    mat_a: torch.Tensor,
    bank: FrozenExpertBank,
    offs: torch.Tensor | None,
    *,
    allow_cache: bool = True,
    record_recompute: bool = False,
) -> torch.Tensor:
    """Arithmetic-intensity dispatched forward ``mat_a @ W^T`` over a frozen NVFP4/MXFP8 bank."""
    offs_i32 = None if offs is None else offs.to(torch.int32)
    m_rows = mat_a.shape[0]
    key = _bank_cache_key(bank, mat_a.dtype)

    if (not allow_cache or m_rows >= _LOOP_CACHE_MAX_ROUTED_TOKENS) and _loop_bank_cache:
        _loop_bank_cache.clear()
        _seen_in_current_fwd.clear()

    can_fused = _can_use_fused_lowp_mm(mat_a, bank, offs_i32)
    lowp_cutoff = fused_lowp_max_routed_tokens()
    if can_fused and m_rows <= lowp_cutoff:
        assert offs_i32 is not None
        return fused_lowp_grouped_mm_fwd(mat_a, bank.data, bank.scales, bank.global_scale, bank.quant_format, offs_i32)

    in_seq_band = allow_cache and 512 <= m_rows < _LOOP_CACHE_MAX_ROUTED_TOKENS
    weight_ekn = _loop_bank_cache.get(key) if in_seq_band else None
    if weight_ekn is not None:
        return fast_grouped_mm(mat_a, weight_ekn, offs=offs_i32)

    is_cuda = in_seq_band and mat_a.is_cuda and mat_a.device.type == "cuda"
    is_loop_repeat = is_cuda and key in _seen_in_current_fwd
    if is_cuda:
        avail = _available_vram(mat_a.device)
        bank_bf16_bytes = bank.num_experts * bank.out_features * bank.in_features * 2
        loop_headroom_bytes = 20 * (1024**3)
        full_headroom_bytes = 28 * (1024**3)
        # Cache repeated-visit banks when free VRAM covers safety headroom plus the BF16 bank; also cache
        # single-visit banks below the compute-intensity ridge when ample headroom remains.
        ridge_rows = bank.num_experts * 256
        should_cache = (is_loop_repeat and avail > loop_headroom_bytes + bank_bf16_bytes) or (
            m_rows <= ridge_rows and avail > full_headroom_bytes + bank_bf16_bytes
        )
        if should_cache:
            weight_ekn = bank.dequantize_linear().to(mat_a.dtype).transpose(1, 2)
            _loop_bank_cache[key] = weight_ekn
            return fast_grouped_mm(mat_a, weight_ekn, offs=offs_i32)
        _seen_in_current_fwd.add(key)

    if can_fused and _prefer_fused_uncached(m_rows, bank):
        assert offs_i32 is not None
        return fused_lowp_grouped_mm_fwd(mat_a, bank.data, bank.scales, bank.global_scale, bank.quant_format, offs_i32)

    active_offs = _active_offs_if_safe(mat_a, offs_i32)
    weight_ekn = bank.dequantize_linear(active_offs=active_offs).to(mat_a.dtype).transpose(1, 2)
    if record_recompute:
        if m_rows < _RECOMPUTE_CACHE_MAX_ROUTED_TOKENS:
            _recompute_dequant_cache.append((key, weight_ekn))
            if len(_recompute_dequant_cache) > 2:
                _recompute_dequant_cache.pop(0)
        elif _recompute_dequant_cache:
            _recompute_dequant_cache.clear()
    return fast_grouped_mm(mat_a, weight_ekn, offs=offs_i32)


@torch.no_grad()
def frozen_bank_mm_bwd_dx(
    grad_output: torch.Tensor,
    bank: FrozenExpertBank,
    offs: torch.Tensor | None,
) -> torch.Tensor:
    """Arithmetic-intensity dispatched backward ``grad_output @ W`` over a frozen NVFP4/MXFP8 bank."""
    if _seen_in_current_fwd:
        _seen_in_current_fwd.clear()
    offs_i32 = None if offs is None else offs.to(torch.int32)
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()

    can_fused = _can_use_fused_lowp_mm(grad_output, bank, offs_i32)
    lowp_cutoff = fused_lowp_max_routed_tokens()
    if can_fused and grad_output.shape[0] <= lowp_cutoff:
        assert offs_i32 is not None
        return fused_lowp_grouped_mm_bwd_dx(
            grad_output, bank.data, bank.scales, bank.global_scale, bank.quant_format, offs_i32
        )

    key = _bank_cache_key(bank, grad_output.dtype)
    weight = _loop_bank_cache.get(key)
    if weight is None:
        for idx in range(len(_recompute_dequant_cache) - 1, -1, -1):
            if _recompute_dequant_cache[idx][0] == key:
                weight = _recompute_dequant_cache.pop(idx)[1]
                break
    if weight is not None:
        grad_a, _ = grouped_mm_grads(None, weight, grad_output, offs_i32, needs_a=True, needs_b=False)
        assert grad_a is not None
        return grad_a

    if can_fused and _prefer_fused_uncached(grad_output.shape[0], bank):
        assert offs_i32 is not None
        return fused_lowp_grouped_mm_bwd_dx(
            grad_output, bank.data, bank.scales, bank.global_scale, bank.quant_format, offs_i32
        )

    active_offs = _active_offs_if_safe(grad_output, offs_i32)
    weight = bank.dequantize_linear(active_offs=active_offs).to(grad_output.dtype).transpose(1, 2)
    grad_a, _ = grouped_mm_grads(None, weight, grad_output, offs_i32, needs_a=True, needs_b=False)
    assert grad_a is not None
    return grad_a


class _FrozenBankGroupedMM(Function):
    @staticmethod
    def forward(ctx, mat_a: torch.Tensor, offs: torch.Tensor | None, bank: FrozenExpertBank) -> torch.Tensor:
        offs_i32 = None if offs is None else offs.to(torch.int32)
        ctx.bank = bank
        ctx.save_for_backward(offs_i32)
        grad_on = torch.is_grad_enabled() and mat_a.requires_grad
        return frozen_bank_mm_fwd(mat_a, bank, offs_i32, allow_cache=True, record_recompute=grad_on)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        (offs,) = ctx.saved_tensors
        if not ctx.needs_input_grad[0]:
            return None, None, None
        grad_a = frozen_bank_mm_bwd_dx(grad_output, ctx.bank, offs)
        return grad_a, None, None


def frozen_bank_grouped_mm(mat_a: torch.Tensor, bank: FrozenExpertBank, *, offs: torch.Tensor | None) -> torch.Tensor:
    """``[total_tokens, K]`` activations stacked by expert times the bank's ``[E, K, N]`` weights."""
    return _FrozenBankGroupedMM.apply(mat_a, offs, bank)
