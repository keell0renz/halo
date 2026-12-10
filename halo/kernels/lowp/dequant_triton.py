"""Fused Triton dequantization of a block-scaled expert bank (NVFP4 or MXFP8) to bf16: one kernel reads the packed
weights and their block scales once and writes the bf16 weights, bit-identical to the eager
:func:`~halo.kernels.lowp.quantization.dequantize`."""

import torch
import triton
import triton.language as tl

from halo.kernels.lowp.fake_quant_triton import mul_rn, pow2
from halo.kernels.lowp.nvfp4_tc_gemm import nvfp4_tc_gemm_bwd_dx, nvfp4_tc_gemm_fwd
from halo.kernels.lowp.quantization import E8M0_BIAS, E8M0_NAN

# Output elements per program: a multiple of both formats' block sizes (16, 32) that divides 1152, 2304 and 4608.
FUSED_DEQUANT_BLOCK = 128
# Block granularity for fused on-chip NVFP4/MXFP8 persistent grouped_mm (divides 64, 128, 1152, 2304, 4608).
FUSED_LOWP_MM_BLOCK_K = 64
# A kernel reads a module-level value only as a constexpr.
_E8M0_BIAS = tl.constexpr(E8M0_BIAS)
_E8M0_NAN = tl.constexpr(E8M0_NAN)
_sm_count_cache: dict[int, int] = {}


@triton.jit
def _e2m1(code):
    """fp32 value of each e2m1 code (bit 3 the sign): 0, 0.5, 1, 1.5, 2, 3, 4, 6; code 8 is -0.0."""
    c = code.to(tl.int32)
    mag = c & 7
    # Branchless IEEE-754 bit build: 0 -> 0x0, 1 -> 0x3F000000 (0.5), 2..7 -> (mag + 252) << 22 (1.0..6.0).
    mag_bits = tl.where(mag <= 1, tl.where(mag == 0, 0, 0x3F000000), (mag + 252) << 22).to(tl.int32)
    return (((c & 8) << 28) | mag_bits).to(tl.int32).to(tl.float32, bitcast=True)


# One binary per ``K``: a one-expert slice hands in a 1-row count or a global scale off 16-byte alignment, and
# neither compiles another.
@triton.jit(do_not_specialize=["rows_per_expert"], do_not_specialize_on_alignment=["global_ptr", "offs_ptr"])
def _nvfp4_bank_kernel(
    data_ptr,
    scales_ptr,
    global_ptr,
    offs_ptr,
    out_ptr,
    rows_per_expert,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_OFFS: tl.constexpr,
    NUM_G: tl.constexpr = 1,
):
    """Row ``row`` of ``[E * N, K]``, columns ``[col0, col0 + BLOCK_K)``: low nibble first, a fp8 scale per 16
    elements times the expert's (or expert-group's) fp32 global scale, as eager multiplies them."""
    row = tl.program_id(0).to(tl.int64)
    e = row // rows_per_expert
    if HAS_OFFS:
        start_m = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        end_m = tl.load(offs_ptr + e)
        if end_m <= start_m:
            return
    col0 = tl.program_id(1) * BLOCK_K
    packed = tl.load(data_ptr + row * (K // 2) + col0 // 2 + tl.arange(0, BLOCK_K // 2)).to(tl.int32)
    elements = tl.reshape(tl.join(_e2m1(packed & 0x0F), _e2m1(packed >> 4)), [BLOCK_K // 16, 16])
    scales = tl.load(scales_ptr + row * (K // 16) + col0 // 16 + tl.arange(0, BLOCK_K // 16)).to(tl.float32)
    if NUM_G == 1:
        g_val = tl.load(global_ptr + e)
    else:
        rows_per_scale = rows_per_expert // NUM_G
        row_in_e = row % rows_per_expert
        g_val = tl.load(global_ptr + e * NUM_G + row_in_e // rows_per_scale)
    scales = mul_rn(scales, g_val)
    out = tl.reshape(mul_rn(elements, scales[:, None]), [BLOCK_K])
    tl.store(out_ptr + row * K + col0 + tl.arange(0, BLOCK_K), out.to(tl.bfloat16))


# A one-expert slice's scales start at a multiple of 8 bytes, off 16-byte alignment at an odd row count.
@triton.jit(do_not_specialize=["rows_per_expert"], do_not_specialize_on_alignment=["scales_ptr", "offs_ptr"])
def _mxfp8_bank_kernel(
    data_ptr,
    scales_ptr,
    offs_ptr,
    out_ptr,
    rows_per_expert,
    K: tl.constexpr,
    BLOCK_K: tl.constexpr,
    HAS_OFFS: tl.constexpr,
):
    """Row ``row`` of ``[E * N, K]``: e4m3 elements times an e8m0 power-of-two scale per 32, NaN for code 255."""
    row = tl.program_id(0).to(tl.int64)
    if HAS_OFFS:
        e = row // rows_per_expert
        start_m = 0 if e == 0 else tl.load(offs_ptr + e - 1)
        end_m = tl.load(offs_ptr + e)
        if end_m <= start_m:
            return
    col0 = tl.program_id(1) * BLOCK_K
    elements = tl.load(data_ptr + row * K + col0 + tl.arange(0, BLOCK_K)).to(tl.float32)
    codes = tl.load(scales_ptr + row * (K // 32) + col0 // 32 + tl.arange(0, BLOCK_K // 32)).to(tl.int32)
    scales = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
    out = tl.reshape(mul_rn(tl.reshape(elements, [BLOCK_K // 32, 32]), scales[:, None]), [BLOCK_K])
    tl.store(out_ptr + row * K + col0 + tl.arange(0, BLOCK_K), out.to(tl.bfloat16))


def supports_fused_dequant(data: torch.Tensor, in_features: int) -> bool:
    """Whether :func:`dequantize_bank_triton` takes a bank of packed ``data`` and ``in_features`` (``K``) columns:
    on CUDA, at ``K`` a multiple of :data:`FUSED_DEQUANT_BLOCK`."""
    return data.is_cuda and in_features % FUSED_DEQUANT_BLOCK == 0


def dequantize_bank_triton(
    data: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    quant_format: str,
    *,
    offs: torch.Tensor | None = None,
) -> torch.Tensor:
    """bf16 ``[E, N, K]`` of a bank's contiguous CUDA ``data`` (``[E, N, K/2]`` nibbles or ``[E, N, K]`` e4m3) and
    ``scales`` (one per block along ``K``); NVFP4 takes its per-expert ``global_scale`` ``[E]``. When ``offs``
    (``int32[E]`` cumulative token counts) is provided, experts routed zero tokens skip HBM loads/stores."""
    num_experts, rows_per_expert = data.shape[:2]
    in_features = data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    if not supports_fused_dequant(data, in_features):
        raise ValueError(
            f"the fused dequant takes a CUDA bank at K a multiple of {FUSED_DEQUANT_BLOCK}, got K={in_features} on "
            f"{data.device}"
        )
    out = torch.empty((num_experts, rows_per_expert, in_features), dtype=torch.bfloat16, device=data.device)
    block_k = 256 if in_features % 256 == 0 else FUSED_DEQUANT_BLOCK
    grid = (num_experts * rows_per_expert, in_features // block_k)
    has_offs = offs is not None and offs.numel() == num_experts
    offs_arg = offs.contiguous() if has_offs else data
    if quant_format == "nvfp4":
        assert global_scale is not None
        num_g, _ = _resolve_global_scale_groups(global_scale, num_experts, rows_per_expert)
        _nvfp4_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            global_scale.float().contiguous().view(-1),
            offs_arg,
            out,
            rows_per_expert,
            K=in_features,
            BLOCK_K=block_k,
            HAS_OFFS=has_offs,
            NUM_G=num_g,
        )
    else:
        _mxfp8_bank_kernel[grid](
            data.contiguous(),
            scales.contiguous(),
            offs_arg,
            out,
            rows_per_expert,
            K=in_features,
            BLOCK_K=block_k,
            HAS_OFFS=has_offs,
        )
    return out


def _device_sm_count(device: torch.device) -> int:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    sm = _sm_count_cache.get(idx)
    if sm is None:
        sm = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _sm_count_cache[idx] = sm
    return sm


def _resolve_global_scale_groups(global_scale: torch.Tensor, num_experts: int, out_features: int) -> tuple[int, int]:
    """Validate ``global_scale`` of shape ``[E]`` or ``[E, G]`` and return ``(G, rows_per_scale)``."""
    if global_scale.ndim == 1 and global_scale.shape[0] == num_experts:
        return 1, out_features
    if (
        global_scale.ndim == 2
        and global_scale.shape[0] == num_experts
        and global_scale.shape[1] >= 1
        and out_features % global_scale.shape[1] == 0
    ):
        num_g = int(global_scale.shape[1])
        return num_g, out_features // num_g
    raise ValueError(
        f"nvfp4 global_scale must have shape ({num_experts},) or ({num_experts}, G) with G | {out_features}, "
        f"got {tuple(global_scale.shape)}"
    )


def _fused_lowp_tile_config(device: torch.device, m_rows: int, num_experts: int) -> tuple[int, int, int, int, int]:
    """Architecture-aware ``(BLOCK_M, BLOCK_N, BLOCK_K, num_warps, num_stages)`` for SM90/SM100/SM120."""
    major = torch.cuda.get_device_capability(device)[0]
    # SM90 (H100/H200) and SM100 (B200/B300) carry 228 KiB SRAM/SM vs SM120 (RTX 6000 PRO)'s 99 KiB SRAM/SM.
    num_stages = 3 if major in (9, 10) else 2
    avg_m = m_rows / max(num_experts, 1)
    if avg_m <= 16.0:
        return 16, 64, 64, 4, num_stages
    if avg_m <= 40.0:
        return 32, 64, 64, 4, num_stages
    if avg_m <= 80.0:
        return 64, 64, 64, 4, num_stages
    return 128, 64, 64, 8, num_stages


def supports_fused_lowp_grouped_mm(data: torch.Tensor, in_features: int, out_features: int) -> bool:
    """Whether a packed NVFP4/MXFP8 bank can run the fused on-chip persistent ``grouped_mm`` kernel (SM90+)."""
    return (
        data.is_cuda
        and data.device.type == "cuda"
        and torch.cuda.is_available()
        and in_features % FUSED_LOWP_MM_BLOCK_K == 0
        and out_features > 0
        and torch.cuda.get_device_capability(data.device)[0] >= 9
    )


@triton.jit(do_not_specialize=["M", "num_experts", "rows_per_scale"])
def _nvfp4_grouped_mm_fwd_kernel(
    A_ptr,
    Data_ptr,
    Scales_ptr,
    Global_ptr,
    Offs_ptr,
    Out_ptr,
    M,
    N,
    K: tl.constexpr,
    num_experts,
    rows_per_scale,
    stride_am,
    stride_ak,
    stride_om,
    stride_on,
    NUM_G: tl.constexpr,
    EVEN_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Persistent ``Y = X @ W^T`` fusing on-chip NVFP4 nibble + scale dequant directly before ``tl.dot``."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    stride_am_i64 = tl.zeros([], dtype=tl.int64) + stride_am
    stride_ak_i64 = tl.zeros([], dtype=tl.int64) + stride_ak
    stride_om_i64 = tl.zeros([], dtype=tl.int64) + stride_om
    stride_on_i64 = tl.zeros([], dtype=tl.int64) + stride_on
    n_i64 = tl.zeros([], dtype=tl.int64) + N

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
            g_scale_scalar = tl.load(Global_ptr + e).to(tl.float32) if NUM_G == 1 else 1.0
            data_e_base = Data_ptr + e_i64 * n_i64 * (K // 2)
            scales_e_base = Scales_ptr + e_i64 * n_i64 * (K // 16)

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

                if NUM_G > 1:
                    g_idx = e_i64 * NUM_G + (offs_n // rows_per_scale).to(tl.int64)
                    if EVEN_N:
                        g_scale_row = tl.load(Global_ptr + g_idx).to(tl.float32)[:, None]
                    else:
                        g_scale_row = tl.load(Global_ptr + g_idx, mask=n_mask, other=0.0).to(tl.float32)[:, None]

                a_base = A_ptr + offs_m[:, None].to(tl.int64) * stride_am_i64
                d_row_base = data_e_base + offs_n[:, None].to(tl.int64) * (K // 2)
                s_row_base = scales_e_base + offs_n[:, None].to(tl.int64) * (K // 16)
                acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

                for k0 in range(0, K, BLOCK_K):
                    offs_k = k0 + tl.arange(0, BLOCK_K)
                    a_tile = tl.load(
                        a_base + offs_k[None, :].to(tl.int64) * stride_ak_i64,
                        mask=m_mask[:, None],
                        other=0.0,
                    )
                    col_half = (k0 // 2) + tl.arange(0, BLOCK_K // 2)
                    sc_col = (k0 // 16) + tl.arange(0, BLOCK_K // 16)
                    if EVEN_N:
                        packed = tl.load(d_row_base + col_half[None, :]).to(tl.int32)
                        sc = tl.load(s_row_base + sc_col[None, :]).to(tl.float32)
                    else:
                        packed = tl.load(d_row_base + col_half[None, :], mask=n_mask[:, None], other=0).to(tl.int32)
                        sc = tl.load(s_row_base + sc_col[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
                    elems = tl.reshape(
                        tl.join(_e2m1(packed & 0x0F), _e2m1(packed >> 4)),
                        [BLOCK_N, BLOCK_K // 16, 16],
                    )
                    if NUM_G == 1:  # noqa: SIM108
                        sc = mul_rn(sc, g_scale_scalar)
                    else:
                        sc = mul_rn(sc, g_scale_row)
                    b_nk = tl.reshape(mul_rn(elems, sc[:, :, None]), [BLOCK_N, BLOCK_K]).to(tl.bfloat16)
                    acc = tl.dot(a_tile, tl.trans(b_nk), acc)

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


@triton.jit(do_not_specialize=["M", "num_experts", "rows_per_scale"])
def _nvfp4_grouped_mm_bwd_dx_kernel(
    DY_ptr,
    Data_ptr,
    Scales_ptr,
    Global_ptr,
    Offs_ptr,
    DX_ptr,
    M,
    N,
    K: tl.constexpr,
    num_experts,
    rows_per_scale,
    stride_dym,
    stride_dyn,
    stride_dxm,
    stride_dxk,
    NUM_G: tl.constexpr,
    EVEN_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K_OUT: tl.constexpr,
    BLOCK_N_RED: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Persistent ``dX = dY @ W`` fusing on-chip NVFP4 dequant with coalesced loads along ``K`` and no transpose."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_k_tiles = K // BLOCK_K_OUT
    stride_dym_i64 = tl.zeros([], dtype=tl.int64) + stride_dym
    stride_dyn_i64 = tl.zeros([], dtype=tl.int64) + stride_dyn
    stride_dxm_i64 = tl.zeros([], dtype=tl.int64) + stride_dxm
    stride_dxk_i64 = tl.zeros([], dtype=tl.int64) + stride_dxk
    n_i64 = tl.zeros([], dtype=tl.int64) + N

    tile_offset = 0
    for e in range(num_experts):
        start_m = 0 if e == 0 else tl.load(Offs_ptr + e - 1)
        end_m = tl.load(Offs_ptr + e)
        m_count = end_m - start_m
        if m_count > 0:
            m_tiles = tl.cdiv(m_count, BLOCK_M)
            e_tiles = m_tiles * num_k_tiles
            if pid >= tile_offset:
                t_global = pid
            else:
                rem = (tile_offset - pid + num_progs - 1) // num_progs
                t_global = pid + rem * num_progs
            e_i64 = tl.zeros([], dtype=tl.int64) + e
            g_scale_scalar = tl.load(Global_ptr + e).to(tl.float32) if NUM_G == 1 else 1.0
            data_e_base = Data_ptr + e_i64 * n_i64 * (K // 2)
            scales_e_base = Scales_ptr + e_i64 * n_i64 * (K // 16)

            while t_global < tile_offset + e_tiles:
                local_t = t_global - tile_offset
                num_pid_in_group = GROUP_M * num_k_tiles
                group_id = local_t // num_pid_in_group
                first_pid_m = group_id * GROUP_M
                group_size_m = tl.minimum(m_tiles - first_pid_m, GROUP_M)
                in_group = local_t % num_pid_in_group
                pid_m = first_pid_m + (in_group % group_size_m)
                pid_k = in_group // group_size_m

                offs_m = start_m + pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                k_out0 = pid_k * BLOCK_K_OUT
                offs_k_out = k_out0 + tl.arange(0, BLOCK_K_OUT)
                m_mask = offs_m < end_m

                dy_base = DY_ptr + offs_m[:, None].to(tl.int64) * stride_dym_i64
                col_half = (k_out0 // 2) + tl.arange(0, BLOCK_K_OUT // 2)
                sc_col = (k_out0 // 16) + tl.arange(0, BLOCK_K_OUT // 16)
                acc = tl.zeros([BLOCK_M, BLOCK_K_OUT], dtype=tl.float32)

                for n0 in range(0, N, BLOCK_N_RED):
                    offs_n = n0 + tl.arange(0, BLOCK_N_RED)
                    if EVEN_N:
                        dy_tile = tl.load(
                            dy_base + offs_n[None, :].to(tl.int64) * stride_dyn_i64,
                            mask=m_mask[:, None],
                            other=0.0,
                        )
                        packed = tl.load(data_e_base + offs_n[:, None].to(tl.int64) * (K // 2) + col_half[None, :]).to(
                            tl.int32
                        )
                        sc = tl.load(scales_e_base + offs_n[:, None].to(tl.int64) * (K // 16) + sc_col[None, :]).to(
                            tl.float32
                        )
                        if NUM_G > 1:
                            g_idx = e_i64 * NUM_G + (offs_n // rows_per_scale).to(tl.int64)
                            g_scale_row = tl.load(Global_ptr + g_idx).to(tl.float32)[:, None]
                    else:
                        n_mask = offs_n < N
                        dy_tile = tl.load(
                            dy_base + offs_n[None, :].to(tl.int64) * stride_dyn_i64,
                            mask=m_mask[:, None] & n_mask[None, :],
                            other=0.0,
                        )
                        packed = tl.load(
                            data_e_base + offs_n[:, None].to(tl.int64) * (K // 2) + col_half[None, :],
                            mask=n_mask[:, None],
                            other=0,
                        ).to(tl.int32)
                        sc = tl.load(
                            scales_e_base + offs_n[:, None].to(tl.int64) * (K // 16) + sc_col[None, :],
                            mask=n_mask[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        if NUM_G > 1:
                            g_idx = e_i64 * NUM_G + (offs_n // rows_per_scale).to(tl.int64)
                            g_scale_row = tl.load(Global_ptr + g_idx, mask=n_mask, other=0.0).to(tl.float32)[:, None]
                    elems = tl.reshape(
                        tl.join(_e2m1(packed & 0x0F), _e2m1(packed >> 4)),
                        [BLOCK_N_RED, BLOCK_K_OUT // 16, 16],
                    )
                    if NUM_G == 1:  # noqa: SIM108
                        sc = mul_rn(sc, g_scale_scalar)
                    else:
                        sc = mul_rn(sc, g_scale_row)
                    b_nk = tl.reshape(mul_rn(elems, sc[:, :, None]), [BLOCK_N_RED, BLOCK_K_OUT]).to(tl.bfloat16)
                    acc = tl.dot(dy_tile, b_nk, acc)

                dx_ptrs = (
                    DX_ptr
                    + offs_m[:, None].to(tl.int64) * stride_dxm_i64
                    + offs_k_out[None, :].to(tl.int64) * stride_dxk_i64
                )
                tl.store(dx_ptrs, acc.to(DX_ptr.dtype.element_ty), mask=m_mask[:, None])
                t_global += num_progs
            tile_offset += e_tiles


@triton.jit(do_not_specialize=["M", "num_experts"])
def _mxfp8_grouped_mm_fwd_kernel(
    A_ptr,
    Data_ptr,
    Scales_ptr,
    Offs_ptr,
    Out_ptr,
    M,
    N,
    K: tl.constexpr,
    num_experts,
    stride_am,
    stride_ak,
    stride_om,
    stride_on,
    EVEN_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Persistent ``Y = X @ W^T`` fusing on-chip MXFP8 e4m3 + e8m0 dequant directly before ``tl.dot``."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_n_tiles = tl.cdiv(N, BLOCK_N)
    stride_am_i64 = tl.zeros([], dtype=tl.int64) + stride_am
    stride_ak_i64 = tl.zeros([], dtype=tl.int64) + stride_ak
    stride_om_i64 = tl.zeros([], dtype=tl.int64) + stride_om
    stride_on_i64 = tl.zeros([], dtype=tl.int64) + stride_on
    n_i64 = tl.zeros([], dtype=tl.int64) + N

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
            data_e_base = Data_ptr + e_i64 * n_i64 * K
            scales_e_base = Scales_ptr + e_i64 * n_i64 * (K // 32)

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
                d_row_base = data_e_base + offs_n[:, None].to(tl.int64) * K
                s_row_base = scales_e_base + offs_n[:, None].to(tl.int64) * (K // 32)
                acc = tl.zeros([BLOCK_M, BLOCK_N], dtype=tl.float32)

                for k0 in range(0, K, BLOCK_K):
                    offs_k = k0 + tl.arange(0, BLOCK_K)
                    a_tile = tl.load(
                        a_base + offs_k[None, :].to(tl.int64) * stride_ak_i64,
                        mask=m_mask[:, None],
                        other=0.0,
                    )
                    sc_col = (k0 // 32) + tl.arange(0, BLOCK_K // 32)
                    if EVEN_N:
                        elems = tl.load(d_row_base + offs_k[None, :]).to(tl.float32)
                        codes = tl.load(s_row_base + sc_col[None, :]).to(tl.int32)
                    else:
                        elems = tl.load(d_row_base + offs_k[None, :], mask=n_mask[:, None], other=0.0).to(tl.float32)
                        codes = tl.load(s_row_base + sc_col[None, :], mask=n_mask[:, None], other=0).to(tl.int32)
                    sc = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
                    b_nk = tl.reshape(
                        mul_rn(tl.reshape(elems, [BLOCK_N, BLOCK_K // 32, 32]), sc[:, :, None]),
                        [BLOCK_N, BLOCK_K],
                    ).to(tl.bfloat16)
                    acc = tl.dot(a_tile, tl.trans(b_nk), acc)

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


@triton.jit(do_not_specialize=["M", "num_experts"])
def _mxfp8_grouped_mm_bwd_dx_kernel(
    DY_ptr,
    Data_ptr,
    Scales_ptr,
    Offs_ptr,
    DX_ptr,
    M,
    N,
    K: tl.constexpr,
    num_experts,
    stride_dym,
    stride_dyn,
    stride_dxm,
    stride_dxk,
    EVEN_N: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K_OUT: tl.constexpr,
    BLOCK_N_RED: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    """Persistent ``dX = dY @ W`` fusing on-chip MXFP8 dequant with coalesced loads along ``K``."""
    pid = tl.program_id(0)
    num_progs = tl.num_programs(0)
    num_k_tiles = K // BLOCK_K_OUT
    stride_dym_i64 = tl.zeros([], dtype=tl.int64) + stride_dym
    stride_dyn_i64 = tl.zeros([], dtype=tl.int64) + stride_dyn
    stride_dxm_i64 = tl.zeros([], dtype=tl.int64) + stride_dxm
    stride_dxk_i64 = tl.zeros([], dtype=tl.int64) + stride_dxk
    n_i64 = tl.zeros([], dtype=tl.int64) + N

    tile_offset = 0
    for e in range(num_experts):
        start_m = 0 if e == 0 else tl.load(Offs_ptr + e - 1)
        end_m = tl.load(Offs_ptr + e)
        m_count = end_m - start_m
        if m_count > 0:
            m_tiles = tl.cdiv(m_count, BLOCK_M)
            e_tiles = m_tiles * num_k_tiles
            if pid >= tile_offset:
                t_global = pid
            else:
                rem = (tile_offset - pid + num_progs - 1) // num_progs
                t_global = pid + rem * num_progs
            e_i64 = tl.zeros([], dtype=tl.int64) + e
            data_e_base = Data_ptr + e_i64 * n_i64 * K
            scales_e_base = Scales_ptr + e_i64 * n_i64 * (K // 32)

            while t_global < tile_offset + e_tiles:
                local_t = t_global - tile_offset
                num_pid_in_group = GROUP_M * num_k_tiles
                group_id = local_t // num_pid_in_group
                first_pid_m = group_id * GROUP_M
                group_size_m = tl.minimum(m_tiles - first_pid_m, GROUP_M)
                in_group = local_t % num_pid_in_group
                pid_m = first_pid_m + (in_group % group_size_m)
                pid_k = in_group // group_size_m

                offs_m = start_m + pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
                k_out0 = pid_k * BLOCK_K_OUT
                offs_k_out = k_out0 + tl.arange(0, BLOCK_K_OUT)
                m_mask = offs_m < end_m

                dy_base = DY_ptr + offs_m[:, None].to(tl.int64) * stride_dym_i64
                sc_col = (k_out0 // 32) + tl.arange(0, BLOCK_K_OUT // 32)
                acc = tl.zeros([BLOCK_M, BLOCK_K_OUT], dtype=tl.float32)

                for n0 in range(0, N, BLOCK_N_RED):
                    offs_n = n0 + tl.arange(0, BLOCK_N_RED)
                    if EVEN_N:
                        dy_tile = tl.load(
                            dy_base + offs_n[None, :].to(tl.int64) * stride_dyn_i64,
                            mask=m_mask[:, None],
                            other=0.0,
                        )
                        elems = tl.load(data_e_base + offs_n[:, None].to(tl.int64) * K + offs_k_out[None, :]).to(
                            tl.float32
                        )
                        codes = tl.load(scales_e_base + offs_n[:, None].to(tl.int64) * (K // 32) + sc_col[None, :]).to(
                            tl.int32
                        )
                    else:
                        n_mask = offs_n < N
                        dy_tile = tl.load(
                            dy_base + offs_n[None, :].to(tl.int64) * stride_dyn_i64,
                            mask=m_mask[:, None] & n_mask[None, :],
                            other=0.0,
                        )
                        elems = tl.load(
                            data_e_base + offs_n[:, None].to(tl.int64) * K + offs_k_out[None, :],
                            mask=n_mask[:, None],
                            other=0.0,
                        ).to(tl.float32)
                        codes = tl.load(
                            scales_e_base + offs_n[:, None].to(tl.int64) * (K // 32) + sc_col[None, :],
                            mask=n_mask[:, None],
                            other=0,
                        ).to(tl.int32)
                    sc = tl.where(codes == _E8M0_NAN, float("nan"), pow2(codes - _E8M0_BIAS))
                    b_nk = tl.reshape(
                        mul_rn(tl.reshape(elems, [BLOCK_N_RED, BLOCK_K_OUT // 32, 32]), sc[:, :, None]),
                        [BLOCK_N_RED, BLOCK_K_OUT],
                    ).to(tl.bfloat16)
                    acc = tl.dot(dy_tile, b_nk, acc)

                dx_ptrs = (
                    DX_ptr
                    + offs_m[:, None].to(tl.int64) * stride_dxm_i64
                    + offs_k_out[None, :].to(tl.int64) * stride_dxk_i64
                )
                tl.store(dx_ptrs, acc.to(DX_ptr.dtype.element_ty), mask=m_mask[:, None])
                t_global += num_progs
            tile_offset += e_tiles


def fused_lowp_grouped_mm_fwd(
    mat_a: torch.Tensor,  # [M, K] bf16
    data: torch.Tensor,  # [E, N, K/2] uint8 or [E, N, K] e4m3
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    quant_format: str,
    offs: torch.Tensor,  # [E] int32
) -> torch.Tensor:
    """Fused on-chip NVFP4/MXFP8 persistent ``Y = X @ W^T`` without materializing BF16 weights to HBM."""
    num_experts, n_cols = data.shape[0], data.shape[1]
    k_dim = data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    m_rows = mat_a.shape[0]
    if m_rows == 0 or n_cols == 0:
        return torch.empty((m_rows, n_cols), dtype=mat_a.dtype, device=mat_a.device)

    offs_c = offs if (offs.dtype == torch.int32 and offs.is_contiguous()) else offs.to(torch.int32).contiguous()
    if quant_format == "nvfp4" and global_scale is not None:
        cuda_out = nvfp4_tc_gemm_fwd(mat_a, data, scales, global_scale, offs_c)
        if cuda_out is not None:
            return cuda_out

    out = torch.empty((m_rows, n_cols), dtype=mat_a.dtype, device=mat_a.device)
    block_m, block_n, block_k, num_warps, num_stages = _fused_lowp_tile_config(mat_a.device, m_rows, num_experts)

    sm_count = _device_sm_count(mat_a.device)
    num_progs = sm_count * 2 if num_warps <= 4 else sm_count
    if quant_format == "nvfp4":
        assert global_scale is not None
        num_g, rows_per_scale = _resolve_global_scale_groups(global_scale, num_experts, n_cols)
        _nvfp4_grouped_mm_fwd_kernel[(num_progs,)](
            mat_a,
            data.contiguous(),
            scales.contiguous(),
            global_scale.float().contiguous().view(-1),
            offs_c,
            out,
            m_rows,
            n_cols,
            k_dim,
            num_experts,
            rows_per_scale,
            mat_a.stride(0),
            mat_a.stride(1),
            out.stride(0),
            out.stride(1),
            NUM_G=num_g,
            EVEN_N=(n_cols % block_n == 0),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=8,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        _mxfp8_grouped_mm_fwd_kernel[(num_progs,)](
            mat_a,
            data.contiguous(),
            scales.contiguous(),
            offs_c,
            out,
            m_rows,
            n_cols,
            k_dim,
            num_experts,
            mat_a.stride(0),
            mat_a.stride(1),
            out.stride(0),
            out.stride(1),
            EVEN_N=(n_cols % block_n == 0),
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            BLOCK_K=block_k,
            GROUP_M=8,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return out


def fused_lowp_grouped_mm_bwd_dx(
    grad_out: torch.Tensor,  # [M, N] bf16
    data: torch.Tensor,  # [E, N, K/2] uint8 or [E, N, K] e4m3
    scales: torch.Tensor,
    global_scale: torch.Tensor | None,
    quant_format: str,
    offs: torch.Tensor,  # [E] int32
) -> torch.Tensor:
    """Fused on-chip NVFP4/MXFP8 persistent ``dX = dY @ W`` without materializing BF16 weights to HBM."""
    num_experts, n_cols = data.shape[0], data.shape[1]
    k_dim = data.shape[2] * (2 if quant_format == "nvfp4" else 1)
    m_rows = grad_out.shape[0]
    if m_rows == 0 or k_dim == 0:
        return torch.empty((m_rows, k_dim), dtype=grad_out.dtype, device=grad_out.device)

    offs_c = offs if (offs.dtype == torch.int32 and offs.is_contiguous()) else offs.to(torch.int32).contiguous()
    if quant_format == "nvfp4" and global_scale is not None:
        cuda_dx = nvfp4_tc_gemm_bwd_dx(grad_out, data, scales, global_scale, offs_c)
        if cuda_dx is not None:
            return cuda_dx

    dx = torch.empty((m_rows, k_dim), dtype=grad_out.dtype, device=grad_out.device)
    block_m, block_k_out, block_n_red, num_warps, num_stages = _fused_lowp_tile_config(
        grad_out.device, m_rows, num_experts
    )

    sm_count = _device_sm_count(grad_out.device)
    num_progs = sm_count * 2 if num_warps <= 4 else sm_count
    if quant_format == "nvfp4":
        assert global_scale is not None
        num_g, rows_per_scale = _resolve_global_scale_groups(global_scale, num_experts, n_cols)
        _nvfp4_grouped_mm_bwd_dx_kernel[(num_progs,)](
            grad_out,
            data.contiguous(),
            scales.contiguous(),
            global_scale.float().contiguous().view(-1),
            offs_c,
            dx,
            m_rows,
            n_cols,
            k_dim,
            num_experts,
            rows_per_scale,
            grad_out.stride(0),
            grad_out.stride(1),
            dx.stride(0),
            dx.stride(1),
            NUM_G=num_g,
            EVEN_N=(n_cols % block_n_red == 0),
            BLOCK_M=block_m,
            BLOCK_K_OUT=block_k_out,
            BLOCK_N_RED=block_n_red,
            GROUP_M=8,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    else:
        _mxfp8_grouped_mm_bwd_dx_kernel[(num_progs,)](
            grad_out,
            data.contiguous(),
            scales.contiguous(),
            offs_c,
            dx,
            m_rows,
            n_cols,
            k_dim,
            num_experts,
            grad_out.stride(0),
            grad_out.stride(1),
            dx.stride(0),
            dx.stride(1),
            EVEN_N=(n_cols % block_n_red == 0),
            BLOCK_M=block_m,
            BLOCK_K_OUT=block_k_out,
            BLOCK_N_RED=block_n_red,
            GROUP_M=8,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    return dx
