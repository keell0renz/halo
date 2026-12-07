// Turbo v6 3D-grid Zipfian-balanced W4A16 NVFP4 grouped MoE GEMM for Muse Spark (ModelOpt NVFP4, [E, G] scales).
// Disjoint token-slice parallelism across grid.z=4 (zero atomics, <=8 register accumulators/thread, 100% occupancy):
// skinny experts exit z>0 in 1 cycle while hot Zipfian experts parallelize across 4 concurrent CTA waves.
// Portions adapted from paradigmxyz/muse-spark-open-kernel-challenge PR #1 (@pjmullin3, Apache-2.0)
// and keell0renz OKC muse_moe_w4a16 (Apache-2.0), using standalone PyTorch C++/CUDA bindings.

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>

namespace halo_muse_w4a16 {

__device__ __forceinline__ float decode_e4m3_exact(uint8_t code) {
    uint32_t sign = (static_cast<uint32_t>(code) >> 7) << 31;
    uint32_t exp = (code >> 3) & 0xFu;
    uint32_t mant = code & 0x7u;
    if (exp == 0u) {
        float sub = __int2float_rn(static_cast<int>(mant)) * (1.0f / 512.0f);
        return __uint_as_float(__float_as_uint(sub) | sign);
    }
    uint32_t f32_bits = sign | ((exp + 120u) << 23) | (mant << 20);
    return __uint_as_float(f32_bits);
}

__device__ __forceinline__ float decode_e2m1_fast(uint32_t nib) {
    uint32_t m = nib & 7u;
    uint32_t s = (nib & 8u) << 28;
    uint32_t mag_bits = (m >= 2u) ? (0x3F000000u + (m << 22)) : (m ? 0x3F000000u : 0u);
    return __uint_as_float(s | mag_bits);
}

__device__ __forceinline__ float dot8_e2m1_bf16x8(uint32_t w4, uint4 x_vec) {
    float sum = 0.0f;
    {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_vec.x));
        sum = fmaf(f.x, decode_e2m1_fast(w4 & 0xFu), sum);
        sum = fmaf(f.y, decode_e2m1_fast((w4 >> 4) & 0xFu), sum);
    }
    {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_vec.y));
        sum = fmaf(f.x, decode_e2m1_fast((w4 >> 8) & 0xFu), sum);
        sum = fmaf(f.y, decode_e2m1_fast((w4 >> 12) & 0xFu), sum);
    }
    {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_vec.z));
        sum = fmaf(f.x, decode_e2m1_fast((w4 >> 16) & 0xFu), sum);
        sum = fmaf(f.y, decode_e2m1_fast((w4 >> 20) & 0xFu), sum);
    }
    {
        float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_vec.w));
        sum = fmaf(f.x, decode_e2m1_fast((w4 >> 24) & 0xFu), sum);
        sum = fmaf(f.y, decode_e2m1_fast((w4 >> 28) & 0xFu), sum);
    }
    return sum;
}

__device__ __forceinline__ float dot8_decoded_bf16x8(
    float w0, float w1, float w2, float w3, float w4, float w5, float w6, float w7, uint4 x_vec) {
    float sum = 0.0f;
    float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_vec.x));
    sum = fmaf(f0.x, w0, sum);
    sum = fmaf(f0.y, w1, sum);
    float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_vec.y));
    sum = fmaf(f1.x, w2, sum);
    sum = fmaf(f1.y, w3, sum);
    float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_vec.z));
    sum = fmaf(f2.x, w4, sum);
    sum = fmaf(f2.y, w5, sum);
    float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&x_vec.w));
    sum = fmaf(f3.x, w6, sum);
    sum = fmaf(f3.y, w7, sum);
    return sum;
}

template <int SLICE_TOK>
__global__ void __launch_bounds__(256) w4a16_grouped_gemm_3d_kernel(
    const __nv_bfloat16* __restrict__ x,          // [total_tokens, K]
    const uint8_t* __restrict__ w_packed,         // [E, N, K/2]
    const uint8_t* __restrict__ scales_e4m3,      // [E, N, K/16]
    const float* __restrict__ global_scale,       // [E * G]
    const int32_t* __restrict__ offs,             // [E]
    __nv_bfloat16* __restrict__ out,              // [total_tokens, N]
    int num_experts,
    int N,
    int K,
    int rows_per_scale) {
    constexpr int WARPS_PER_CTA = 8;
    int expert = blockIdx.y;
    if (expert >= num_experts) {
        return;
    }

    int tok_start = (expert == 0) ? 0 : __ldg(offs + expert - 1);
    int tok_end = __ldg(offs + expert);
    int m_count = tok_end - tok_start;
    int z_base = static_cast<int>(blockIdx.z) * SLICE_TOK;
    if (z_base >= m_count) {
        return;  // Instant exit on empty/skinny experts for z > 0!
    }

    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row = blockIdx.x * WARPS_PER_CTA + warp_id;
    if (row >= N) {
        return;
    }

    int half_k = K >> 1;
    int k_blocks = K >> 4;
    int64_t row_global = static_cast<int64_t>(expert) * N + row;
    float g_scale = __ldg(global_scale + (row_global / rows_per_scale));

    // Ultra-fast single-token slice path (128-bit uint4 weight loads = 32 NVFP4 weights/load).
    if (m_count - z_base == 1) {
        float acc = 0.0f;
        int64_t tok_idx = static_cast<int64_t>(tok_start + z_base);
        int k_pairs = k_blocks >> 1;
        if ((k_blocks & 1) == 0) {
            const uint4* __restrict__ w_row_u4 = reinterpret_cast<const uint4*>(w_packed + row_global * half_k);
            const ushort* __restrict__ s_row_u16 = reinterpret_cast<const ushort*>(scales_e4m3 + row_global * k_blocks);
            const uint4* __restrict__ x_row_u4 = reinterpret_cast<const uint4*>(x + tok_idx * K);
            #pragma unroll 4
            for (int pair = lane; pair < k_pairs; pair += 32) {
                uint4 w16 = __ldg(w_row_u4 + pair);
                ushort s2 = __ldg(s_row_u16 + pair);
                float bs0 = decode_e4m3_exact(static_cast<uint8_t>(s2 & 0xFFu));
                float bs1 = decode_e4m3_exact(static_cast<uint8_t>(s2 >> 8));
                int x_off = pair << 2;
                uint4 xv0 = __ldg(x_row_u4 + x_off);
                uint4 xv1 = __ldg(x_row_u4 + x_off + 1);
                uint4 xv2 = __ldg(x_row_u4 + x_off + 2);
                uint4 xv3 = __ldg(x_row_u4 + x_off + 3);
                acc = fmaf(dot8_e2m1_bf16x8(w16.x, xv0) + dot8_e2m1_bf16x8(w16.y, xv1), bs0, acc);
                acc = fmaf(dot8_e2m1_bf16x8(w16.z, xv2) + dot8_e2m1_bf16x8(w16.w, xv3), bs1, acc);
            }
        } else {
            const uint2* __restrict__ w_row_u2 = reinterpret_cast<const uint2*>(w_packed + row_global * half_k);
            const uint8_t* __restrict__ s_row = scales_e4m3 + row_global * k_blocks;
            const uint4* __restrict__ x_row_u4 = reinterpret_cast<const uint4*>(x + tok_idx * K);
            for (int blk = lane; blk < k_blocks; blk += 32) {
                uint2 w8 = __ldg(w_row_u2 + blk);
                float bs = decode_e4m3_exact(__ldg(s_row + blk));
                uint4 xv0 = __ldg(x_row_u4 + (blk << 1));
                uint4 xv1 = __ldg(x_row_u4 + (blk << 1) + 1);
                acc = fmaf(dot8_e2m1_bf16x8(w8.x, xv0) + dot8_e2m1_bf16x8(w8.y, xv1), bs, acc);
            }
        }
        acc *= g_scale;
        #pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
        }
        if (lane == 0) {
            out[tok_idx * N + row] = __float2bfloat16(acc);
        }
        return;
    }

    const uint2* __restrict__ w_row_u2 = reinterpret_cast<const uint2*>(w_packed + row_global * half_k);
    const uint8_t* __restrict__ s_row = scales_e4m3 + row_global * k_blocks;
    const uint4* __restrict__ x_base_u4 = reinterpret_cast<const uint4*>(x);
    int k_u4_stride = K >> 3;
    int z_stride = static_cast<int>(gridDim.z) * SLICE_TOK;

    for (int t0 = z_base; t0 < m_count; t0 += z_stride) {
        int active_t = min(SLICE_TOK, m_count - t0);
        float acc[SLICE_TOK];
        #pragma unroll
        for (int ti = 0; ti < SLICE_TOK; ++ti) {
            acc[ti] = 0.0f;
        }

        for (int blk = lane; blk < k_blocks; blk += 32) {
            uint2 w8 = __ldg(w_row_u2 + blk);
            float b_scale = decode_e4m3_exact(__ldg(s_row + blk));
            float w0 = decode_e2m1_fast(w8.x & 0xFu);
            float w1 = decode_e2m1_fast((w8.x >> 4) & 0xFu);
            float w2 = decode_e2m1_fast((w8.x >> 8) & 0xFu);
            float w3 = decode_e2m1_fast((w8.x >> 12) & 0xFu);
            float w4 = decode_e2m1_fast((w8.x >> 16) & 0xFu);
            float w5 = decode_e2m1_fast((w8.x >> 20) & 0xFu);
            float w6 = decode_e2m1_fast((w8.x >> 24) & 0xFu);
            float w7 = decode_e2m1_fast((w8.x >> 28) & 0xFu);
            float w8f = decode_e2m1_fast(w8.y & 0xFu);
            float w9 = decode_e2m1_fast((w8.y >> 4) & 0xFu);
            float w10 = decode_e2m1_fast((w8.y >> 8) & 0xFu);
            float w11 = decode_e2m1_fast((w8.y >> 12) & 0xFu);
            float w12 = decode_e2m1_fast((w8.y >> 16) & 0xFu);
            float w13 = decode_e2m1_fast((w8.y >> 20) & 0xFu);
            float w14 = decode_e2m1_fast((w8.y >> 24) & 0xFu);
            float w15 = decode_e2m1_fast((w8.y >> 28) & 0xFu);

            int x_blk_off = blk << 1;
            const uint4* x_tok = x_base_u4 + static_cast<int64_t>(tok_start + t0) * k_u4_stride + x_blk_off;
            #pragma unroll
            for (int ti = 0; ti < SLICE_TOK; ++ti) {
                if (ti < active_t) {
                    uint4 xv0 = __ldg(x_tok);
                    uint4 xv1 = __ldg(x_tok + 1);
                    float d0 = dot8_decoded_bf16x8(w0, w1, w2, w3, w4, w5, w6, w7, xv0);
                    float d1 = dot8_decoded_bf16x8(w8f, w9, w10, w11, w12, w13, w14, w15, xv1);
                    acc[ti] = fmaf(d0 + d1, b_scale, acc[ti]);
                    x_tok += k_u4_stride;
                }
            }
        }

        #pragma unroll
        for (int ti = 0; ti < SLICE_TOK; ++ti) {
            if (ti < active_t) {
                float v = acc[ti] * g_scale;
                #pragma unroll
                for (int offset = 16; offset > 0; offset >>= 1) {
                    v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
                }
                if (lane == 0) {
                    out[static_cast<int64_t>(tok_start + t0 + ti) * N + row] = __float2bfloat16(v);
                }
            }
        }
    }
}

torch::Tensor muse_spark_w4a16_grouped_gemm(
    torch::Tensor x,
    torch::Tensor w_packed,
    torch::Tensor scales_e4m3,
    torch::Tensor global_scale,
    torch::Tensor offs,
    int64_t rows_per_scale) {
    TORCH_CHECK(x.is_cuda() && w_packed.is_cuda() && scales_e4m3.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(x.dtype() == torch::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(w_packed.dtype() == torch::kUInt8, "w_packed must be uint8");
    TORCH_CHECK(x.is_contiguous() && w_packed.is_contiguous(), "x and w_packed must be contiguous");

    int64_t total_tokens = x.size(0);
    int64_t K = x.size(1);
    int64_t num_experts = w_packed.size(0);
    int64_t N = w_packed.size(1);
    TORCH_CHECK(w_packed.size(2) * 2 == K, "K mismatch between x and w_packed");
    TORCH_CHECK(K % 16 == 0, "K must be a multiple of 16");

    auto out = torch::empty({total_tokens, N}, x.options());
    if (total_tokens == 0 || num_experts == 0 || N == 0) {
        return out;
    }
    if ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 0xFu) != 0u) {
        x = x.clone();
    }

    auto scales_u8 = scales_e4m3.contiguous().view(torch::kUInt8);
    auto gscale_f32 = global_scale.to(torch::kFloat32).contiguous();
    auto offs_i32 = offs.to(torch::kInt32).contiguous();

    constexpr int WARPS_PER_CTA = 8;
    dim3 block(WARPS_PER_CTA * 32);
    unsigned int grid_x = static_cast<unsigned int>((N + WARPS_PER_CTA - 1) / WARPS_PER_CTA);
    unsigned int grid_y = static_cast<unsigned int>(num_experts);
    // Split hot Zipfian experts across up to 4 disjoint token slices (zero atomics!).
    unsigned int grid_z = (total_tokens <= num_experts * 2) ? 2u : 4u;
    dim3 grid(grid_x, grid_y, grid_z);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();

    if (total_tokens <= num_experts * 2) {
        w4a16_grouped_gemm_3d_kernel<4><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            w_packed.data_ptr<uint8_t>(),
            scales_u8.data_ptr<uint8_t>(),
            gscale_f32.data_ptr<float>(),
            offs_i32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            static_cast<int>(num_experts),
            static_cast<int>(N),
            static_cast<int>(K),
            static_cast<int>(rows_per_scale));
    } else {
        w4a16_grouped_gemm_3d_kernel<8><<<grid, block, 0, stream>>>(
            reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
            w_packed.data_ptr<uint8_t>(),
            scales_u8.data_ptr<uint8_t>(),
            gscale_f32.data_ptr<float>(),
            offs_i32.data_ptr<int32_t>(),
            reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
            static_cast<int>(num_experts),
            static_cast<int>(N),
            static_cast<int>(K),
            static_cast<int>(rows_per_scale));
    }
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace halo_muse_w4a16

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("grouped_gemm", &halo_muse_w4a16::muse_spark_w4a16_grouped_gemm, "Turbo v6 3D W4A16 NVFP4 grouped MoE GEMM");
}
