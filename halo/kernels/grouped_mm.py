"""``torch.nn.functional.grouped_mm`` with a 1-launch persistent Triton kernel on SM120+ (eliminating PyTorch's
blocking ``offs.cpu()`` host sync + per-expert ``aten::mm`` loop), a backward that materializes broadcast grads, and
offsets normalized to ``int32``."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import sm120_triton_grouped_mm

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton: Any = None
    tl: Any = None
    HAS_TRITON = False

# torch's grouped GEMM reads every operand's trailing stride as a multiple of this; a rank or width below it is refused
# with a stride error at the first matmul, not at construction.
GROUPED_MM_STRIDE_ALIGNMENT_BYTES = 16
# torch's bf16 grouped GEMM (GroupMM.cu, SM 9.x and 10.x) takes a small CUTLASS tile where the rows per group (for the
# weight gradient, the weight's input width) or the output width is at most this, else a large one: two per layout.
GROUPED_MM_SMALL_TILE_DIM = 128

_sm_count_cache: dict[int, int] = {}
_warmed_grouped_mm_devices: set[tuple[int, torch.dtype]] = set()


def fast_grouped_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    *,
    offs: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run grouped GEMM via 1-launch persistent Triton on SM120+ and native CUTLASS ``F.grouped_mm`` on SM90/SM100."""
    if offs is not None and offs.dtype != torch.int32:
        offs = offs.to(torch.int32)
    if _should_use_triton_grouped_mm(mat_a, mat_b, offs):
        assert offs is not None
        if mat_b.dim() == 3:
            return _triton_grouped_mm_2d_3d(mat_a, mat_b, offs)
        return _triton_grouped_mm_2d_2d(mat_a, mat_b, offs)
    return F.grouped_mm(mat_a, mat_b, offs=offs)


def grouped_mm_grads(mat_a, mat_b, grad_output, offs, needs_a: bool, needs_b: bool):
    """``grad_output`` and the operands must already share a dtype, as mixed-dtype ``grouped_mm`` raises."""
    if any(s == 0 for s in grad_output.stride()):
        if grad_output.numel() == 0:
            # ``contiguous()`` keeps a 0-element broadcast grad's [0, 0] strides, and the kernel validates strides even
            # at M == 0, which an EP rank routed zero tokens reaches.
            grad_output = torch.empty(grad_output.shape, dtype=grad_output.dtype, device=grad_output.device)
        else:
            grad_output = grad_output.contiguous()
    grad_a = fast_grouped_mm(grad_output, mat_b.transpose(-2, -1), offs=offs) if needs_a else None
    grad_b = fast_grouped_mm(mat_a.transpose(-2, -1), grad_output, offs=offs) if needs_b else None
    return grad_a, grad_b


class _GroupedMMFunction(Function):
    """``aten::_grouped_mm`` registers no autocast kernel, so the output carries ``mat_a``'s dtype even
    inside the expert compute's ``autocast`` scope, and ``backward`` hands ``grad_output`` on uncast."""

    @staticmethod
    def forward(ctx, mat_a, mat_b, offs):
        if offs is not None:
            offs = offs.to(torch.int32)
        ctx.save_for_backward(mat_a, mat_b, offs)
        return fast_grouped_mm(mat_a, mat_b, offs=offs)

    @staticmethod
    def backward(ctx, grad_output):
        mat_a, mat_b, offs = ctx.saved_tensors
        grad_mat_a, grad_mat_b = grouped_mm_grads(
            mat_a, mat_b, grad_output, offs, ctx.needs_input_grad[0], ctx.needs_input_grad[1]
        )
        return grad_mat_a, grad_mat_b, None


def grouped_mm(mat_a, mat_b, *, offs=None):
    return _GroupedMMFunction.apply(mat_a, mat_b, offs)


def warm_grouped_mm_kernels(device: torch.device | None = None, *, dtype: torch.dtype = torch.bfloat16) -> None:
    """Pre-compile the SM120+ persistent Triton ``grouped_mm`` kernels across small/medium/large tile shapes."""
    if not (HAS_TRITON and torch.cuda.is_available() and sm120_triton_grouped_mm()):
        return
    dev = torch.device(f"cuda:{torch.cuda.current_device()}") if device is None else device
    if dev.type != "cuda" or torch.cuda.get_device_capability(dev)[0] < 12:
        return
    key = (dev.index or 0, dtype)
    if key in _warmed_grouped_mm_devices:
        return
    _warmed_grouped_mm_devices.add(key)

    e_cnt = 4
    w_enk = torch.zeros((e_cnt, 256, 256), device=dev, dtype=dtype)
    w_ekn = w_enk.transpose(1, 2)
    for m_total in (16, 64, 256, 512):
        a = torch.zeros((m_total, 256), device=dev, dtype=dtype)
        offs = torch.arange(1, e_cnt + 1, device=dev, dtype=torch.int32) * (m_total // e_cnt)
        _ = fast_grouped_mm(a, w_ekn, offs=offs)
        _ = fast_grouped_mm(a, w_enk, offs=offs)
    a_t = torch.zeros((256, 64), device=dev, dtype=dtype).transpose(0, 1).transpose(0, 1)
    dy = torch.zeros((64, 256), device=dev, dtype=dtype)
    offs_small = torch.tensor([16, 32, 48, 64], device=dev, dtype=torch.int32)
    _ = fast_grouped_mm(dy.transpose(0, 1), a_t.transpose(0, 1), offs=offs_small)


# --- internal ---


def _device_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm = _sm_count_cache.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _sm_count_cache[idx] = sm
    return sm


def _should_use_triton_grouped_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor | None,
) -> bool:
    return (
        HAS_TRITON
        and offs is not None
        and mat_a.is_cuda
        and mat_b.is_cuda
        and mat_a.dtype == mat_b.dtype
        and mat_a.dtype in (torch.bfloat16, torch.float16)
        and mat_a.dim() == 2
        and mat_b.dim() in (2, 3)
        and sm120_triton_grouped_mm()
        and torch.cuda.get_device_capability(mat_a.device)[0] >= 12
    )


if HAS_TRITON:

    @triton.jit(do_not_specialize=["M", "num_experts"])
    def _grouped_mm_2d_3d_persistent_kernel(
        A_ptr,
        B_ptr,
        Offs_ptr,
        Out_ptr,
        M,
        N,
        K,
        num_experts,
        stride_am,
        stride_ak,
        stride_be,
        stride_bk,
        stride_bn,
        stride_om,
        stride_on,
        B_COL_MAJOR: tl.constexpr,
        EVEN_K: tl.constexpr,
        EVEN_N: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
        GROUP_M: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_progs = tl.num_programs(0)
        num_n_tiles = tl.cdiv(N, BLOCK_N)
        stride_am_i64 = tl.zeros([], dtype=tl.int64) + stride_am
        stride_ak_i64 = tl.zeros([], dtype=tl.int64) + stride_ak
        stride_be_i64 = tl.zeros([], dtype=tl.int64) + stride_be
        stride_bk_i64 = tl.zeros([], dtype=tl.int64) + stride_bk
        stride_bn_i64 = tl.zeros([], dtype=tl.int64) + stride_bn
        stride_om_i64 = tl.zeros([], dtype=tl.int64) + stride_om
        stride_on_i64 = tl.zeros([], dtype=tl.int64) + stride_on

        tile_offset = 0
        for e in range(num_experts):
            start_m = 0 if e == 0 else tl.load(Offs_ptr + e - 1)
            end_m = tl.load(Offs_ptr + e)
            m_count = end_m - start_m
            if m_count > 0:
                m_tiles = tl.cdiv(m_count, BLOCK_M)
                e_tiles = m_tiles * num_n_tiles
                if pid >= tile_offset:
                    t_global = pid
                else:
                    rem = (tile_offset - pid + num_progs - 1) // num_progs
                    t_global = pid + rem * num_progs
                e_i64 = tl.zeros([], dtype=tl.int64) + e
                while t_global < tile_offset + e_tiles:
                    local_t = t_global - tile_offset
                    num_pid_in_group = GROUP_M * num_n_tiles
                    group_id = local_t // num_pid_in_group
                    first_pid_m = group_id * GROUP_M
                    group_size_m = tl.minimum(m_tiles - first_pid_m, GROUP_M)
                    in_group = local_t % num_pid_in_group
                    pid_m = first_pid_m + (in_group % group_size_m)
                    pid_n = in_group // group_size_m

                    offs_m = start_m + pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
                    m_mask = offs_m < end_m
                    n_mask = offs_n < N

                    a_base = A_ptr + offs_m[:, None].to(tl.int64) * stride_am_i64
                    b_base_col = B_ptr + e_i64 * stride_be_i64 + offs_n[:, None].to(tl.int64) * stride_bn_i64
                    b_base_row = B_ptr + e_i64 * stride_be_i64 + offs_n[None, :].to(tl.int64) * stride_bn_i64
                    acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

                    for k0 in range(0, K, BLOCK_K):
                        offs_k = k0 + tl.arange(0, BLOCK_K)
                        a_ptrs = a_base + offs_k[None, :].to(tl.int64) * stride_ak_i64
                        if B_COL_MAJOR:
                            b_ptrs_nk = b_base_col + offs_k[None, :].to(tl.int64)
                            if EVEN_K:
                                a_tile = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
                                if EVEN_N:  # noqa: SIM108
                                    b_nk = tl.load(b_ptrs_nk)
                                else:
                                    b_nk = tl.load(b_ptrs_nk, mask=n_mask[:, None], other=0.0)
                            else:
                                k_mask = offs_k < K
                                a_tile = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                                b_nk = tl.load(b_ptrs_nk, mask=n_mask[:, None] & k_mask[None, :], other=0.0)
                            b_tile = tl.trans(b_nk)
                        else:
                            b_ptrs = b_base_row + offs_k[:, None].to(tl.int64) * stride_bk_i64
                            if EVEN_K:
                                a_tile = tl.load(a_ptrs, mask=m_mask[:, None], other=0.0)
                                if EVEN_N:  # noqa: SIM108
                                    b_tile = tl.load(b_ptrs)
                                else:
                                    b_tile = tl.load(b_ptrs, mask=n_mask[None, :], other=0.0)
                            else:
                                k_mask = offs_k < K
                                a_tile = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                                b_tile = tl.load(b_ptrs, mask=k_mask[:, None] & n_mask[None, :], other=0.0)
                        acc = tl.dot(a_tile, b_tile, acc)

                    out_ptrs = (
                        Out_ptr
                        + offs_m[:, None].to(tl.int64) * stride_om_i64
                        + offs_n[None, :].to(tl.int64) * stride_on_i64
                    )
                    if EVEN_N:
                        tl.store(out_ptrs, acc.to(Out_ptr.dtype.element_ty), mask=m_mask[:, None])
                    else:
                        tl.store(out_ptrs, acc.to(Out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])
                    t_global += num_progs
                tile_offset += e_tiles

    @triton.jit(do_not_specialize=["M"])
    def _grouped_mm_2d_2d_wgrad_kernel(
        A_ptr,
        B_ptr,
        Offs_ptr,
        Out_ptr,
        K_out,
        N_out,
        M,
        stride_ak,
        stride_am,
        stride_bm,
        stride_bn,
        stride_oe,
        stride_ok,
        stride_on,
        A_COL_MAJOR: tl.constexpr,
        EVEN_K_OUT: tl.constexpr,
        EVEN_N_OUT: tl.constexpr,
        BLOCK_K_OUT: tl.constexpr,
        BLOCK_N_OUT: tl.constexpr,
        BLOCK_M: tl.constexpr,
        GROUP_K: tl.constexpr,
    ):
        pid_kn = tl.program_id(0)
        e = tl.program_id(1)
        num_k_tiles = tl.cdiv(K_out, BLOCK_K_OUT)
        num_n_tiles = tl.cdiv(N_out, BLOCK_N_OUT)

        num_pid_in_group = GROUP_K * num_n_tiles
        group_id = pid_kn // num_pid_in_group
        first_pid_k = group_id * GROUP_K
        group_size_k = tl.minimum(num_k_tiles - first_pid_k, GROUP_K)
        in_group = pid_kn % num_pid_in_group
        pid_k = first_pid_k + (in_group % group_size_k)
        pid_n = in_group // group_size_k

        offs_k = pid_k * BLOCK_K_OUT + tl.arange(0, BLOCK_K_OUT)
        offs_n = pid_n * BLOCK_N_OUT + tl.arange(0, BLOCK_N_OUT)
        k_mask = offs_k < K_out
        n_mask = offs_n < N_out

        start_m = 0 if e == 0 else tl.load(Offs_ptr + e - 1)
        end_m = tl.load(Offs_ptr + e)

        stride_ak_i64 = tl.zeros([], dtype=tl.int64) + stride_ak
        stride_am_i64 = tl.zeros([], dtype=tl.int64) + stride_am
        stride_bm_i64 = tl.zeros([], dtype=tl.int64) + stride_bm
        stride_bn_i64 = tl.zeros([], dtype=tl.int64) + stride_bn
        stride_oe_i64 = tl.zeros([], dtype=tl.int64) + stride_oe
        stride_ok_i64 = tl.zeros([], dtype=tl.int64) + stride_ok
        stride_on_i64 = tl.zeros([], dtype=tl.int64) + stride_on

        acc = tl.zeros([BLOCK_K_OUT, BLOCK_N_OUT], dtype=tl.float32)
        a_base_row = A_ptr + offs_k[:, None].to(tl.int64) * stride_ak_i64
        a_base_col = A_ptr + offs_k[None, :].to(tl.int64)
        b_base = B_ptr + offs_n[None, :].to(tl.int64) * stride_bn_i64

        for m0 in range(start_m, end_m, BLOCK_M):
            offs_m = m0 + tl.arange(0, BLOCK_M)
            m_mask = offs_m < end_m
            if A_COL_MAJOR:
                a_ptrs_mk = a_base_col + offs_m[:, None].to(tl.int64) * stride_am_i64
                if EVEN_K_OUT:
                    a_mk = tl.load(a_ptrs_mk, mask=m_mask[:, None], other=0.0)
                else:
                    a_mk = tl.load(a_ptrs_mk, mask=m_mask[:, None] & k_mask[None, :], other=0.0)
                a_tile = tl.trans(a_mk)
            else:
                a_ptrs = a_base_row + offs_m[None, :].to(tl.int64) * stride_am_i64
                if EVEN_K_OUT:
                    a_tile = tl.load(a_ptrs, mask=m_mask[None, :], other=0.0)
                else:
                    a_tile = tl.load(a_ptrs, mask=k_mask[:, None] & m_mask[None, :], other=0.0)
            b_ptrs = b_base + offs_m[:, None].to(tl.int64) * stride_bm_i64
            if EVEN_N_OUT:
                b_tile = tl.load(b_ptrs, mask=m_mask[:, None], other=0.0)
            else:
                b_tile = tl.load(b_ptrs, mask=m_mask[:, None] & n_mask[None, :], other=0.0)
            acc = tl.dot(a_tile, b_tile, acc)

        e_i64 = tl.zeros([], dtype=tl.int64) + e
        out_ptrs = (
            Out_ptr
            + e_i64 * stride_oe_i64
            + offs_k[:, None].to(tl.int64) * stride_ok_i64
            + offs_n[None, :].to(tl.int64) * stride_on_i64
        )
        if EVEN_K_OUT and EVEN_N_OUT:
            tl.store(out_ptrs, acc.to(Out_ptr.dtype.element_ty))
        else:
            tl.store(out_ptrs, acc.to(Out_ptr.dtype.element_ty), mask=k_mask[:, None] & n_mask[None, :])


def _triton_grouped_mm_2d_3d(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    m_rows, k_dim = mat_a.shape
    num_experts, b_k, n_cols = mat_b.shape
    if b_k != k_dim:
        raise RuntimeError(f"grouped_mm shape mismatch: {tuple(mat_a.shape)} vs {tuple(mat_b.shape)}")
    if m_rows == 0 or n_cols == 0:
        return torch.empty((m_rows, n_cols), dtype=mat_a.dtype, device=mat_a.device)
    if k_dim == 0:
        return torch.zeros((m_rows, n_cols), dtype=mat_a.dtype, device=mat_a.device)

    out = torch.empty((m_rows, n_cols), dtype=mat_a.dtype, device=mat_a.device)
    offs_c = offs if offs.is_contiguous() else offs.contiguous()
    # On SM120 (99 KiB SRAM/SM), num_stages=2 keeps (16/32/64, 128, 64) BF16 tiles <= 48 KiB/CTA so 2 CTAs/SM
    # run concurrently without 2-wave persistent tail serialization.
    if m_rows <= num_experts * 16:
        block_m, block_n, block_k, num_warps, num_stages = 16, 128, 64, 4, 2
    elif m_rows <= num_experts * 32:
        block_m, block_n, block_k, num_warps, num_stages = 32, 128, 64, 4, 2
    elif m_rows <= num_experts * 96:
        block_m, block_n, block_k, num_warps, num_stages = 64, 128, 64, 4, 2
    else:
        block_m, block_n, block_k, num_warps, num_stages = 128, 128, 64, 8, 2

    sm_count = _device_sm_count(mat_a.device)
    num_progs = sm_count * 2 if block_m <= 64 else sm_count
    _grouped_mm_2d_3d_persistent_kernel[(num_progs,)](
        mat_a,
        mat_b,
        offs_c,
        out,
        m_rows,
        n_cols,
        k_dim,
        num_experts,
        mat_a.stride(0),
        mat_a.stride(1),
        mat_b.stride(0),
        mat_b.stride(1),
        mat_b.stride(2),
        out.stride(0),
        out.stride(1),
        B_COL_MAJOR=(mat_b.stride(1) == 1),
        EVEN_K=(k_dim % block_k == 0),
        EVEN_N=(n_cols % block_n == 0),
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=block_k,
        GROUP_M=8,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out


def _triton_grouped_mm_2d_2d(mat_a: torch.Tensor, mat_b: torch.Tensor, offs: torch.Tensor) -> torch.Tensor:
    k_out, m_a = mat_a.shape
    m_b, n_out = mat_b.shape
    if m_a != m_b:
        raise RuntimeError(f"grouped_mm 2D contraction mismatch: {tuple(mat_a.shape)} vs {tuple(mat_b.shape)}")
    num_experts = offs.numel()
    if m_a == 0 or k_out == 0 or n_out == 0:
        return torch.zeros((num_experts, k_out, n_out), dtype=mat_a.dtype, device=mat_a.device)

    out = torch.empty((num_experts, k_out, n_out), dtype=mat_a.dtype, device=mat_a.device)
    offs_c = offs.contiguous()
    block_k_out, block_n_out, block_m = 64, 128, 64
    grid = (triton.cdiv(k_out, block_k_out) * triton.cdiv(n_out, block_n_out), num_experts)
    _grouped_mm_2d_2d_wgrad_kernel[grid](
        mat_a,
        mat_b,
        offs_c,
        out,
        k_out,
        n_out,
        m_a,
        mat_a.stride(0),
        mat_a.stride(1),
        mat_b.stride(0),
        mat_b.stride(1),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        A_COL_MAJOR=(mat_a.stride(0) == 1),
        EVEN_K_OUT=(k_out % block_k_out == 0),
        EVEN_N_OUT=(n_out % block_n_out == 0),
        BLOCK_K_OUT=block_k_out,
        BLOCK_N_OUT=block_n_out,
        BLOCK_M=block_m,
        GROUP_K=8,
        num_warps=4,
        num_stages=3,
    )
    return out
