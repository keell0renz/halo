#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <torch/extension.h>

#include <cstdint>

namespace {

__device__ __forceinline__ float decode_e4m3_byte(uint8_t raw) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(raw), __NV_E4M3);
    return __half2float(__half(hr));
}

// Attribution: Blackwell SM100+/SM120a single-instruction `cvt.rn.f16x2.e2m1x2` PTX unpack
// adapted from CG/lab warpgrid (https://github.com/cglab-public/warpgrid, Apache-2.0).
__device__ __forceinline__ __half2 decode_2_e2m1_to_half2(uint32_t packed_byte) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    uint32_t out_h2;
    asm("{\n\t"
        ".reg .b8 b;\n\t"
        "cvt.u8.u32 b, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b;\n\t"
        "}"
        : "=r"(out_h2)
        : "r"(packed_byte));
    return *reinterpret_cast<const __half2*>(&out_h2);
#else
    // Hopper SM90 fallback: 1-cycle PRMT.B32 LUT -> FP8 E4M3FN -> half2.
    uint32_t sel = packed_byte & 0x77u;
    uint32_t mag_fp8x2 = __byte_perm(0x3C383000u, 0x4C484440u, sel);
    uint32_t sign_mask = ((packed_byte & 0x08u) << 4) | ((packed_byte & 0x80u) << 8);
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>((mag_fp8x2 | sign_mask) & 0xFFFFu), __NV_E4M3);
    return __half2(hr);
#endif
}

__device__ __forceinline__ void decode_4_e2m1_to_f32_unscaled(uint32_t nibbles4, float out[4]) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1000)
    __half2 h01 = decode_2_e2m1_to_half2(nibbles4 & 0xFFu);
    __half2 h23 = decode_2_e2m1_to_half2((nibbles4 >> 8) & 0xFFu);
    float2 f01 = __half22float2(h01);
    float2 f23 = __half22float2(h23);
#else
    // 1-cycle PRMT.B32 LUT: E2M1 magnitudes 0..7 -> FP8 E4M3FN bytes
    // {0.0, 0.5, 1.0, 1.5} = 0x3C383000u, {2.0, 3.0, 4.0, 6.0} = 0x4C484440u.
    uint32_t sel = nibbles4 & 0x7777u;
    uint32_t mag_fp8x4 = __byte_perm(0x3C383000u, 0x4C484440u, sel);
    uint32_t sign_mask = ((nibbles4 & 0x0008u) << 4) | ((nibbles4 & 0x0080u) << 8) |
                         ((nibbles4 & 0x0800u) << 12) | ((nibbles4 & 0x8000u) << 16);
    uint32_t fp8x4 = mag_fp8x4 | sign_mask;

    __half2_raw h01_raw = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(fp8x4 & 0xFFFFu), __NV_E4M3);
    __half2_raw h23_raw = __nv_cvt_fp8x2_to_halfraw2(
        static_cast<__nv_fp8x2_storage_t>(fp8x4 >> 16), __NV_E4M3);
    float2 f01 = __half22float2(__half2(h01_raw));
    float2 f23 = __half22float2(__half2(h23_raw));
#endif
    out[0] = f01.x;
    out[1] = f01.y;
    out[2] = f23.x;
    out[3] = f23.y;
}

__device__ __forceinline__ void decode_16_e2m1_block_unscaled(uint2 packed2, float w[16]) {
    decode_4_e2m1_to_f32_unscaled(packed2.x & 0xFFFFu, &w[0]);
    decode_4_e2m1_to_f32_unscaled(packed2.x >> 16, &w[4]);
    decode_4_e2m1_to_f32_unscaled(packed2.y & 0xFFFFu, &w[8]);
    decode_4_e2m1_to_f32_unscaled(packed2.y >> 16, &w[12]);
}

__device__ __forceinline__ float warp_reduce_sum(float val) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        val += __shfl_down_sync(0xFFFFFFFFu, val, offset);
    }
    return val;
}

// Warp-cooperative zero-spill forward Y = X @ W^T for small-M NVFP4 grouped GEMM.
// Each block has 4 warps (128 threads), each warp computing 1 output column n for expert e.
__global__ void nvfp4_grouped_mm_fwd_kernel(
    const __nv_bfloat16* __restrict__ A,
    const uint8_t* __restrict__ data,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ offs,
    __nv_bfloat16* __restrict__ out,
    int64_t N,
    int64_t K,
    int64_t scale_groups,
    int64_t rows_per_scale
) {
    const int64_t e = static_cast<int64_t>(blockIdx.y);
    const int32_t start_m = (e == 0) ? 0 : offs[e - 1];
    const int32_t end_m = offs[e];
    if (start_m >= end_m) {
        return;
    }

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t n = static_cast<int64_t>(blockIdx.x) * 4 + warp_id;
    if (n >= N) {
        return;
    }

    const int64_t num_k_blocks = K >> 4;  // K / 16
    const int64_t row_idx = e * N + n;
    const uint2* __restrict__ data_row = reinterpret_cast<const uint2*>(data + row_idx * (K >> 1));
    const uint8_t* __restrict__ scales_row = scales + row_idx * num_k_blocks;
    const float g_scale = global_scale[e * scale_groups + (n / rows_per_scale)];

    constexpr int TILE_M = 8;
    for (int32_t m_base = start_m; m_base < end_m; m_base += TILE_M) {
        const int m_cnt = ((end_m - m_base) < TILE_M) ? (end_m - m_base) : TILE_M;
        float acc[TILE_M];
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            acc[t] = 0.0f;
        }

        for (int64_t blk = lane; blk < num_k_blocks; blk += 32) {
            const uint2 packed2 = data_row[blk];
            const float blk_scale = __fmul_rn(decode_e4m3_byte(scales_row[blk]), g_scale);
            float w[16];
            decode_16_e2m1_block_unscaled(packed2, w);

            const int64_t k_col = blk << 4;
            for (int t = 0; t < m_cnt; ++t) {
                const uint4* __restrict__ a_ptr =
                    reinterpret_cast<const uint4*>(A + static_cast<int64_t>(m_base + t) * K + k_col);
                const uint4 a0 = a_ptr[0];
                const uint4 a1 = a_ptr[1];
                const __nv_bfloat162* bf0 = reinterpret_cast<const __nv_bfloat162*>(&a0);
                const __nv_bfloat162* bf1 = reinterpret_cast<const __nv_bfloat162*>(&a1);

                float sum = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(bf0[i]);
                    sum = fmaf(f.x, w[2 * i], sum);
                    sum = fmaf(f.y, w[2 * i + 1], sum);
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    float2 f = __bfloat1622float2(bf1[i]);
                    sum = fmaf(f.x, w[8 + 2 * i], sum);
                    sum = fmaf(f.y, w[8 + 2 * i + 1], sum);
                }
                acc[t] = fmaf(blk_scale, sum, acc[t]);
            }
        }

        for (int t = 0; t < m_cnt; ++t) {
            float total = warp_reduce_sum(acc[t]);
            if (lane == 0) {
                out[static_cast<int64_t>(m_base + t) * N + n] = __float2bfloat16(total);
            }
        }
    }
}

// Warp-cooperative zero-spill backward dX = dY @ W for small-M NVFP4 grouped GEMM.
// Each block has 4 warps (128 threads), each warp computing 16 output K-columns (1 NVFP4 block) for expert e.
__global__ void nvfp4_grouped_mm_bwd_dx_kernel(
    const __nv_bfloat16* __restrict__ dY,
    const uint8_t* __restrict__ data,
    const uint8_t* __restrict__ scales,
    const float* __restrict__ global_scale,
    const int32_t* __restrict__ offs,
    __nv_bfloat16* __restrict__ dX,
    int64_t N,
    int64_t K,
    int64_t scale_groups,
    int64_t rows_per_scale
) {
    const int64_t e = static_cast<int64_t>(blockIdx.y);
    const int32_t start_m = (e == 0) ? 0 : offs[e - 1];
    const int32_t end_m = offs[e];
    if (start_m >= end_m) {
        return;
    }

    const int warp_id = static_cast<int>(threadIdx.x >> 5);
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t num_k_blocks = K >> 4;
    const int64_t k_blk = static_cast<int64_t>(blockIdx.x) * 4 + warp_id;
    if (k_blk >= num_k_blocks) {
        return;
    }

    const uint2* __restrict__ data_e = reinterpret_cast<const uint2*>(data + e * N * (K >> 1));
    const uint8_t* __restrict__ scales_e = scales + e * N * num_k_blocks;
    const float* __restrict__ g_e = global_scale + e * scale_groups;

    constexpr int TILE_M = 2;
    for (int32_t m_base = start_m; m_base < end_m; m_base += TILE_M) {
        const int m_cnt = ((end_m - m_base) < TILE_M) ? (end_m - m_base) : TILE_M;
        float acc[TILE_M][16];
        #pragma unroll
        for (int t = 0; t < TILE_M; ++t) {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc[t][i] = 0.0f;
            }
        }

        for (int64_t n = lane; n < N; n += 32) {
            const uint2 packed2 = data_e[n * num_k_blocks + k_blk];
            const float g_scale = g_e[n / rows_per_scale];
            const float blk_scale = __fmul_rn(decode_e4m3_byte(scales_e[n * num_k_blocks + k_blk]), g_scale);
            float w[16];
            decode_16_e2m1_block_unscaled(packed2, w);

            for (int t = 0; t < m_cnt; ++t) {
                const float dy_scaled =
                    __fmul_rn(__bfloat162float(dY[static_cast<int64_t>(m_base + t) * N + n]), blk_scale);
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    acc[t][i] = fmaf(dy_scaled, w[i], acc[t][i]);
                }
            }
        }

        const int64_t k_col = k_blk << 4;
        for (int t = 0; t < m_cnt; ++t) {
            __nv_bfloat16* __restrict__ dx_row = dX + static_cast<int64_t>(m_base + t) * K + k_col;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float total = warp_reduce_sum(acc[t][i]);
                if (lane == 0) {
                    dx_row[i] = __float2bfloat16(total);
                }
            }
        }
    }
}

}  // namespace

torch::Tensor nvfp4_tc_gemm_fwd(
    torch::Tensor mat_a,
    torch::Tensor data,
    torch::Tensor scales,
    torch::Tensor global_scale,
    torch::Tensor offs,
    int64_t scale_groups,
    int64_t rows_per_scale
) {
    TORCH_CHECK(mat_a.is_cuda() && mat_a.dtype() == torch::kBFloat16, "mat_a must be CUDA bfloat16");
    TORCH_CHECK(data.is_cuda() && data.dtype() == torch::kUInt8, "data must be CUDA uint8");
    TORCH_CHECK(scales.is_cuda(), "scales must be CUDA");
    TORCH_CHECK(global_scale.is_cuda() && global_scale.dtype() == torch::kFloat32, "global_scale must be CUDA fp32");
    TORCH_CHECK(offs.is_cuda() && offs.dtype() == torch::kInt32, "offs must be CUDA int32");

    auto a_c = mat_a.contiguous();
    auto d_c = data.contiguous();
    auto s_c = scales.contiguous();
    auto g_c = global_scale.contiguous();
    auto o_c = offs.contiguous();

    const int64_t M = a_c.size(0);
    const int64_t E = d_c.size(0);
    const int64_t N = d_c.size(1);
    const int64_t K = d_c.size(2) * 2;
    TORCH_CHECK(K % 64 == 0 && a_c.size(1) == K, "K must be a multiple of 64 and match mat_a");

    auto out = torch::empty({M, N}, a_c.options());
    if (M == 0 || N == 0 || E == 0) {
        return out;
    }

    dim3 block(128);
    dim3 grid(static_cast<unsigned int>((N + 3) / 4), static_cast<unsigned int>(E));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(a_c.get_device());
    nvfp4_grouped_mm_fwd_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(a_c.data_ptr()),
        d_c.data_ptr<uint8_t>(),
        reinterpret_cast<const uint8_t*>(s_c.data_ptr()),
        g_c.data_ptr<float>(),
        o_c.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr()),
        N,
        K,
        scale_groups,
        rows_per_scale
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

torch::Tensor nvfp4_tc_gemm_bwd_dx(
    torch::Tensor grad_out,
    torch::Tensor data,
    torch::Tensor scales,
    torch::Tensor global_scale,
    torch::Tensor offs,
    int64_t scale_groups,
    int64_t rows_per_scale
) {
    TORCH_CHECK(grad_out.is_cuda() && grad_out.dtype() == torch::kBFloat16, "grad_out must be CUDA bfloat16");
    TORCH_CHECK(data.is_cuda() && data.dtype() == torch::kUInt8, "data must be CUDA uint8");
    TORCH_CHECK(scales.is_cuda(), "scales must be CUDA");
    TORCH_CHECK(global_scale.is_cuda() && global_scale.dtype() == torch::kFloat32, "global_scale must be CUDA fp32");
    TORCH_CHECK(offs.is_cuda() && offs.dtype() == torch::kInt32, "offs must be CUDA int32");

    auto dy_c = grad_out.contiguous();
    auto d_c = data.contiguous();
    auto s_c = scales.contiguous();
    auto g_c = global_scale.contiguous();
    auto o_c = offs.contiguous();

    const int64_t M = dy_c.size(0);
    const int64_t E = d_c.size(0);
    const int64_t N = d_c.size(1);
    const int64_t K = d_c.size(2) * 2;
    TORCH_CHECK(K % 64 == 0 && dy_c.size(1) == N, "K must be a multiple of 64 and match grad_out");

    auto dx = torch::empty({M, K}, dy_c.options());
    if (M == 0 || K == 0 || E == 0) {
        return dx;
    }

    dim3 block(128);
    dim3 grid(static_cast<unsigned int>((K / 16 + 3) / 4), static_cast<unsigned int>(E));
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(dy_c.get_device());
    nvfp4_grouped_mm_bwd_dx_kernel<<<grid, block, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(dy_c.data_ptr()),
        d_c.data_ptr<uint8_t>(),
        reinterpret_cast<const uint8_t*>(s_c.data_ptr()),
        g_c.data_ptr<float>(),
        o_c.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(dx.data_ptr()),
        N,
        K,
        scale_groups,
        rows_per_scale
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return dx;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &nvfp4_tc_gemm_fwd, "Small-M NVFP4 grouped GEMM forward (PRMT.B32 E2M1 decode)");
    m.def("bwd_dx", &nvfp4_tc_gemm_bwd_dx, "Small-M NVFP4 grouped GEMM backward dX (PRMT.B32 E2M1 decode)");
}
