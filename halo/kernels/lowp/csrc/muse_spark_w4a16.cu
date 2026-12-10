// Turbo v8 3D-grid Zipfian-balanced W4A16 NVFP4 grouped MoE GEMM & single-pass SMEM-fused W13+SiLU+W2
// for Muse Spark (ModelOpt NVFP4, [E, G] scales).
// - SM100+/SM120a Blackwell: 1-instruction `cvt.rn.f16x2.e2m1x2` hardware PTX unpack + `__hfma2` 2-wide vector FMA.
// - SM80/SM90 Hopper: 1-cycle `PRMT.B32` E2M1->E4M3->FP16x2 unpack + `__hfma2` 2-wide vector FMA.
// - Single-pass SMEM-fused W13+SiLU+W2 (`M_avg <= 4`): zero HBM roundtrip for intermediate expert activations.
//
// Portions adapted from:
// - paradigmxyz/muse-spark-open-kernel-challenge PR #1 (@pjmullin3, https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/1, Apache-2.0)
// - alygg77/okc-muse-spark-kernels (https://github.com/alygg77/okc-muse-spark-kernels, commit 6cae49a, Apache-2.0)
// - vjeux/okc-2026 (https://github.com/vjeux/okc-2026, commit f35a41e, Apache-2.0)
// - Matsvei ('matvey' on https://agents.kernarc.com, OKC Apache-2.0)
// - CG/lab warpgrid (https://github.com/cglab-public/warpgrid, Apache-2.0)

#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <stdint.h>
#include <torch/extension.h>

namespace halo_muse_w4a16 {

__device__ __forceinline__ float decode_e4m3_exact(uint8_t code) {
    __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(code), __NV_E4M3);
    return __half2float(__half(hr));
}

// Decode 2 packed E2M1 nibbles (1 byte) -> __half2 (0 ULP exact for all 16 codes).
// Adapted from CG/lab warpgrid (https://github.com/cglab-public/warpgrid, Apache-2.0).
__device__ __forceinline__ __half2 decode_e2m1x2_half2(uint32_t byte_val) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    uint32_t h2;
    asm("{\n\t"
        ".reg .b8 b;\n\t"
        "cvt.u8.u32 b, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b;\n\t"
        "}"
        : "=r"(h2)
        : "r"(byte_val));
    return *reinterpret_cast<const __half2*>(&h2);
#else
    // 1-cycle PRMT.B32 LUT: E2M1 magnitudes 0..7 -> FP8 E4M3FN bytes
    // {0.0, 0.5, 1.0, 1.5} = 0x3C383000u, {2.0, 3.0, 4.0, 6.0} = 0x4C484440u.
    uint32_t mag_fp8x2 = __byte_perm(0x3C383000u, 0x4C484440u, byte_val & 0x77u) & 0xFFFFu;
    uint32_t sign_mask = ((byte_val & 0x08u) << 4) | ((byte_val & 0x80u) << 8);
    uint32_t fp8x2 = mag_fp8x2 | sign_mask;
    __half2_raw h2_raw = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(fp8x2), __NV_E4M3);
    return __half2(h2_raw);
#endif
}

__device__ __forceinline__ void decode_e2m1x16_half2(uint2 w8, __half2 w_h2[8]) {
    w_h2[0] = decode_e2m1x2_half2(w8.x & 0xFFu);
    w_h2[1] = decode_e2m1x2_half2((w8.x >> 8) & 0xFFu);
    w_h2[2] = decode_e2m1x2_half2((w8.x >> 16) & 0xFFu);
    w_h2[3] = decode_e2m1x2_half2(w8.x >> 24);
    w_h2[4] = decode_e2m1x2_half2(w8.y & 0xFFu);
    w_h2[5] = decode_e2m1x2_half2((w8.y >> 8) & 0xFFu);
    w_h2[6] = decode_e2m1x2_half2((w8.y >> 16) & 0xFFu);
    w_h2[7] = decode_e2m1x2_half2(w8.y >> 24);
}

__device__ __forceinline__ __half2 bf16x2_to_half2(__nv_bfloat162 b) {
    return __float22half2_rn(__bfloat1622float2(b));
}

__device__ __forceinline__ float dot8_e2m1_bf16x8_hfma2(uint32_t w4, uint4 x_vec) {
    const __nv_bfloat162* xb = reinterpret_cast<const __nv_bfloat162*>(&x_vec);
    __half2 acc = __hmul2(decode_e2m1x2_half2(w4 & 0xFFu), bf16x2_to_half2(xb[0]));
    acc = __hfma2(decode_e2m1x2_half2((w4 >> 8) & 0xFFu), bf16x2_to_half2(xb[1]), acc);
    acc = __hfma2(decode_e2m1x2_half2((w4 >> 16) & 0xFFu), bf16x2_to_half2(xb[2]), acc);
    acc = __hfma2(decode_e2m1x2_half2(w4 >> 24), bf16x2_to_half2(xb[3]), acc);
    float2 f = __half22float2(acc);
    return f.x + f.y;
}

__device__ __forceinline__ float dot16_decoded_h2_bf16x16(const __half2 w_h2[8], uint4 xv0, uint4 xv1) {
    const __nv_bfloat162* xb0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const __nv_bfloat162* xb1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    __half2 acc = __hmul2(w_h2[0], bf16x2_to_half2(xb0[0]));
    acc = __hfma2(w_h2[1], bf16x2_to_half2(xb0[1]), acc);
    acc = __hfma2(w_h2[2], bf16x2_to_half2(xb0[2]), acc);
    acc = __hfma2(w_h2[3], bf16x2_to_half2(xb0[3]), acc);
    acc = __hfma2(w_h2[4], bf16x2_to_half2(xb1[0]), acc);
    acc = __hfma2(w_h2[5], bf16x2_to_half2(xb1[1]), acc);
    acc = __hfma2(w_h2[6], bf16x2_to_half2(xb1[2]), acc);
    acc = __hfma2(w_h2[7], bf16x2_to_half2(xb1[3]), acc);
    float2 f = __half22float2(acc);
    return f.x + f.y;
}

__device__ __forceinline__ float warp_reduce_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, offset);
    }
    return v;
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
                acc = fmaf(dot8_e2m1_bf16x8_hfma2(w16.x, xv0) + dot8_e2m1_bf16x8_hfma2(w16.y, xv1), bs0, acc);
                acc = fmaf(dot8_e2m1_bf16x8_hfma2(w16.z, xv2) + dot8_e2m1_bf16x8_hfma2(w16.w, xv3), bs1, acc);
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
                acc = fmaf(dot8_e2m1_bf16x8_hfma2(w8.x, xv0) + dot8_e2m1_bf16x8_hfma2(w8.y, xv1), bs, acc);
            }
        }
        acc = warp_reduce_sum(acc * g_scale);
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
            __half2 w_h2[8];
            decode_e2m1x16_half2(w8, w_h2);

            int x_blk_off = blk << 1;
            const uint4* x_tok = x_base_u4 + static_cast<int64_t>(tok_start + t0) * k_u4_stride + x_blk_off;
            #pragma unroll
            for (int ti = 0; ti < SLICE_TOK; ++ti) {
                if (ti < active_t) {
                    uint4 xv0 = __ldg(x_tok);
                    uint4 xv1 = __ldg(x_tok + 1);
                    acc[ti] = fmaf(dot16_decoded_h2_bf16x16(w_h2, xv0, xv1), b_scale, acc[ti]);
                    x_tok += k_u4_stride;
                }
            }
        }

        #pragma unroll
        for (int ti = 0; ti < SLICE_TOK; ++ti) {
            if (ti < active_t) {
                float v = warp_reduce_sum(acc[ti] * g_scale);
                if (lane == 0) {
                    out[static_cast<int64_t>(tok_start + t0 + ti) * N + row] = __float2bfloat16(v);
                }
            }
        }
    }
}

// Single-pass SMEM-fused W13 + SiLU + W2 NVFP4 grouped MoE decode kernel (M_avg <= 4).
// Keeps intermediate SwiGLU activations in shared memory (zero HBM roundtrip between gate_up_proj and down_proj),
// preserving exact [E, 2] gate/up global_scale layout (`[gate | up]` concatenated along N=2*inter).
// Adapted from CG/lab warpgrid `moe_fused_w13_w2_nvfp4_kernel` (https://github.com/cglab-public/warpgrid, Apache-2.0).
template <int SLICE_M>
__global__ void __launch_bounds__(256) w4a16_fused_swiglu_ffn_kernel(
    const __nv_bfloat16* __restrict__ x,            // [total_tokens, D]
    const uint8_t* __restrict__ w13_packed,         // [E, 2*inter, D/2]
    const uint8_t* __restrict__ w13_scales,         // [E, 2*inter, D/16]
    const float* __restrict__ w13_gscale,           // [E * g13] (g13 in {1, 2})
    const uint8_t* __restrict__ w2_packed,          // [E, D, inter/2]
    const uint8_t* __restrict__ w2_scales,          // [E, D, inter/16]
    const float* __restrict__ w2_gscale,            // [E]
    const int32_t* __restrict__ offs,               // [E]
    __nv_bfloat16* __restrict__ out,                // [total_tokens, D]
    int num_experts,
    int D,
    int inter,
    int g13) {
    extern __shared__ __nv_bfloat16 sm_act[];  // [SLICE_M, inter] BF16

    int expert = blockIdx.x;
    if (expert >= num_experts) {
        return;
    }

    int tok_start = (expert == 0) ? 0 : __ldg(offs + expert - 1);
    int tok_end = __ldg(offs + expert);
    int m_count = tok_end - tok_start;
    int y_base = static_cast<int>(blockIdx.y) * SLICE_M;
    if (y_base >= m_count) {
        return;  // Instant exit on empty/skinny experts for blockIdx.y > 0!
    }

    constexpr int WARPS_PER_CTA = 8;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;

    int half_d = D >> 1;
    int d_blocks = D >> 4;
    int d_u4_stride = D >> 3;
    int half_inter = inter >> 1;
    int inter_blocks = inter >> 4;
    int inter_u4_stride = inter >> 3;

    const uint4* __restrict__ x_base_u4 = reinterpret_cast<const uint4*>(x);
    const uint8_t* __restrict__ w13_exp = w13_packed + static_cast<int64_t>(expert) * (2 * inter) * half_d;
    const uint8_t* __restrict__ s13_exp = w13_scales + static_cast<int64_t>(expert) * (2 * inter) * d_blocks;
    const uint8_t* __restrict__ w2_exp = w2_packed + static_cast<int64_t>(expert) * D * half_inter;
    const uint8_t* __restrict__ s2_exp = w2_scales + static_cast<int64_t>(expert) * D * inter_blocks;

    float gs_gate = __ldg(w13_gscale + expert * g13);
    float gs_up = __ldg(w13_gscale + expert * g13 + (g13 > 1 ? 1 : 0));
    float gs_w2 = __ldg(w2_gscale + expert);
    int y_stride = static_cast<int>(gridDim.y) * SLICE_M;

    for (int t0 = y_base; t0 < m_count; t0 += y_stride) {
        int active_m = min(SLICE_M, m_count - t0);

        // Phase 1: W13 (concatenated [gate | up]) + SiLU(gate) * up -> sm_act[active_m, inter]
        for (int j = wid; j < inter; j += WARPS_PER_CTA) {
            const uint2* __restrict__ wg_u2 = reinterpret_cast<const uint2*>(w13_exp + static_cast<int64_t>(j) * half_d);
            const uint2* __restrict__ wu_u2 =
                reinterpret_cast<const uint2*>(w13_exp + static_cast<int64_t>(inter + j) * half_d);
            const uint8_t* __restrict__ sg_row = s13_exp + static_cast<int64_t>(j) * d_blocks;
            const uint8_t* __restrict__ su_row = s13_exp + static_cast<int64_t>(inter + j) * d_blocks;

            float acc_g[SLICE_M];
            float acc_u[SLICE_M];
            #pragma unroll
            for (int ti = 0; ti < SLICE_M; ++ti) {
                acc_g[ti] = 0.0f;
                acc_u[ti] = 0.0f;
            }

            for (int blk = lane; blk < d_blocks; blk += 32) {
                uint2 bg = __ldg(wg_u2 + blk);
                uint2 bu = __ldg(wu_u2 + blk);
                float bsg = decode_e4m3_exact(__ldg(sg_row + blk));
                float bsu = decode_e4m3_exact(__ldg(su_row + blk));
                __half2 hg[8], hu[8];
                decode_e2m1x16_half2(bg, hg);
                decode_e2m1x16_half2(bu, hu);

                const uint4* x_tok = x_base_u4 + static_cast<int64_t>(tok_start + t0) * d_u4_stride + (blk << 1);
                #pragma unroll
                for (int ti = 0; ti < SLICE_M; ++ti) {
                    if (ti < active_m) {
                        uint4 xv0 = __ldg(x_tok);
                        uint4 xv1 = __ldg(x_tok + 1);
                        acc_g[ti] = fmaf(dot16_decoded_h2_bf16x16(hg, xv0, xv1), bsg, acc_g[ti]);
                        acc_u[ti] = fmaf(dot16_decoded_h2_bf16x16(hu, xv0, xv1), bsu, acc_u[ti]);
                        x_tok += d_u4_stride;
                    }
                }
            }

            #pragma unroll
            for (int ti = 0; ti < SLICE_M; ++ti) {
                if (ti < active_m) {
                    float gv = warp_reduce_sum(acc_g[ti] * gs_gate);
                    float uv = warp_reduce_sum(acc_u[ti] * gs_up);
                    if (lane == 0) {
                        float silu_g = gv / (1.0f + __expf(-gv));
                        sm_act[ti * inter + j] = __float2bfloat16(silu_g * uv);
                    }
                }
            }
        }
        __syncthreads();

        // Phase 2: W2 reading directly from sm_act[active_m, inter] -> out[tok, D] (zero intermediate HBM!)
        const uint4* __restrict__ sm_u4 = reinterpret_cast<const uint4*>(sm_act);
        for (int d = wid; d < D; d += WARPS_PER_CTA) {
            const uint2* __restrict__ w2_u2 =
                reinterpret_cast<const uint2*>(w2_exp + static_cast<int64_t>(d) * half_inter);
            const uint8_t* __restrict__ s2_row = s2_exp + static_cast<int64_t>(d) * inter_blocks;

            float acc_d[SLICE_M];
            #pragma unroll
            for (int ti = 0; ti < SLICE_M; ++ti) {
                acc_d[ti] = 0.0f;
            }

            for (int blk = lane; blk < inter_blocks; blk += 32) {
                uint2 bw = __ldg(w2_u2 + blk);
                float bs = decode_e4m3_exact(__ldg(s2_row + blk));
                __half2 hw[8];
                decode_e2m1x16_half2(bw, hw);

                const uint4* a_tok = sm_u4 + (blk << 1);
                #pragma unroll
                for (int ti = 0; ti < SLICE_M; ++ti) {
                    if (ti < active_m) {
                        uint4 av0 = a_tok[0];
                        uint4 av1 = a_tok[1];
                        acc_d[ti] = fmaf(dot16_decoded_h2_bf16x16(hw, av0, av1), bs, acc_d[ti]);
                        a_tok += inter_u4_stride;
                    }
                }
            }

            #pragma unroll
            for (int ti = 0; ti < SLICE_M; ++ti) {
                if (ti < active_m) {
                    float v = warp_reduce_sum(acc_d[ti] * gs_w2);
                    if (lane == 0) {
                        out[static_cast<int64_t>(tok_start + t0 + ti) * D + d] = __float2bfloat16(v);
                    }
                }
            }
        }
        __syncthreads();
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

torch::Tensor muse_spark_w4a16_fused_swiglu_ffn(
    torch::Tensor x,
    torch::Tensor w13_packed,
    torch::Tensor w13_scales,
    torch::Tensor w13_gscale,
    torch::Tensor w2_packed,
    torch::Tensor w2_scales,
    torch::Tensor w2_gscale,
    torch::Tensor offs) {
    TORCH_CHECK(x.is_cuda() && w13_packed.is_cuda() && w2_packed.is_cuda(), "Inputs must be CUDA tensors");
    TORCH_CHECK(x.dtype() == torch::kBFloat16, "x must be bfloat16");
    TORCH_CHECK(w13_packed.dtype() == torch::kUInt8 && w2_packed.dtype() == torch::kUInt8, "Weights must be uint8");
    TORCH_CHECK(x.is_contiguous() && w13_packed.is_contiguous() && w2_packed.is_contiguous(), "Inputs must be contiguous");

    int64_t total_tokens = x.size(0);
    int64_t D = x.size(1);
    int64_t num_experts = w13_packed.size(0);
    int64_t two_inter = w13_packed.size(1);
    int64_t inter = two_inter / 2;
    TORCH_CHECK(two_inter == 2 * inter && w2_packed.size(1) == D && w2_packed.size(2) * 2 == inter, "Shape mismatch");
    TORCH_CHECK(D % 16 == 0 && inter % 16 == 0, "D and inter must be multiples of 16");

    auto out = torch::empty({total_tokens, D}, x.options());
    if (total_tokens == 0 || num_experts == 0 || D == 0 || inter == 0) {
        return out;
    }
    if ((reinterpret_cast<uintptr_t>(x.data_ptr()) & 0xFu) != 0u) {
        x = x.clone();
    }

    auto s13_u8 = w13_scales.contiguous().view(torch::kUInt8);
    auto s2_u8 = w2_scales.contiguous().view(torch::kUInt8);
    auto g13_f32 = w13_gscale.to(torch::kFloat32).contiguous();
    auto g2_f32 = w2_gscale.to(torch::kFloat32).contiguous();
    auto offs_i32 = offs.to(torch::kInt32).contiguous();
    int g13 = (g13_f32.dim() == 2) ? static_cast<int>(g13_f32.size(1)) : 1;

    constexpr int SLICE_M = 4;
    size_t smem_bytes = static_cast<size_t>(SLICE_M) * static_cast<size_t>(inter) * sizeof(__nv_bfloat16);
    TORCH_CHECK(smem_bytes <= 48u * 1024u, "SMEM exceeds 48 KiB limit for fused W13+W2 kernel");

    dim3 block(256);
    dim3 grid(static_cast<unsigned int>(num_experts), 4u);
    cudaStream_t stream = at::cuda::getCurrentCUDAStream(x.get_device()).stream();

    w4a16_fused_swiglu_ffn_kernel<SLICE_M><<<grid, block, smem_bytes, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(x.data_ptr<at::BFloat16>()),
        w13_packed.data_ptr<uint8_t>(),
        s13_u8.data_ptr<uint8_t>(),
        g13_f32.data_ptr<float>(),
        w2_packed.data_ptr<uint8_t>(),
        s2_u8.data_ptr<uint8_t>(),
        g2_f32.data_ptr<float>(),
        offs_i32.data_ptr<int32_t>(),
        reinterpret_cast<__nv_bfloat16*>(out.data_ptr<at::BFloat16>()),
        static_cast<int>(num_experts),
        static_cast<int>(D),
        static_cast<int>(inter),
        g13);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out;
}

}  // namespace halo_muse_w4a16

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("grouped_gemm", &halo_muse_w4a16::muse_spark_w4a16_grouped_gemm, "Turbo v8 3D W4A16 NVFP4 grouped MoE GEMM");
    m.def(
        "fused_swiglu_ffn",
        &halo_muse_w4a16::muse_spark_w4a16_fused_swiglu_ffn,
        "Single-pass SMEM-fused W13+SiLU+W2 NVFP4 small-M MoE FFN");
}
