# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category: sft-step-time
- Reference row: inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

1. **VRAM-Adaptive Zero-Recompute 48-Visit Exact LoRA Spine** in `halo/models/families/inkling2_lora_spine.py` and `halo/models/families/inkling2.py`: Removes PyTorch `use_reentrant` 48-visit checkpoint recomputation across `1k` to `8k` by caching compact per-visit boundaries, switches to compact visit caching at `16k` at `30.8 GiB` and `32k` at `42.3 GiB`, and prunes zero-cotangent tokens on visit 47's frozen MoE backward.
2. **Unified O(L) Triton RPB FlashAttention** in `halo/kernels/inkling2_flash_attention.py` and `halo/models/attention/inkling2_relative_flex.py`: Routes all 48 visits across `40` sliding and `8` full layers through one direct `[B, L, H, D]` Triton path with document-boundary bounds, sliding-window masks, and zero-atomic backward.
3. **Multi-Arch SM90/SM100/SM120a NVFP4/MXFP8 `grouped_mm` and Persistent SM120 Triton `grouped_mm`** in `halo/kernels/lowp/dequant_triton.py`, `halo/kernels/lowp/nvfp4_tc_gemm.py`, `halo/kernels/lowp/csrc/nvfp4_tc_gemm.cu`, `halo/kernels/lowp/frozen_bank.py`, and `halo/kernels/grouped_mm.py`: Combines on-chip Triton NVFP4/MXFP8 `grouped_mm`, a file-locked CUDA extension using Blackwell `cvt.rn.f16x2.e2m1x2` PTX on `SM100`/`SM120a` and Hopper `PRMT.B32` LUT on `SM90` with hoisted block scaling, VRAM-aware BF16 frozen-bank caching across the 4-pass loop, and single-launch persistent SM120 Triton `grouped_mm`.
4. **Co-Activation Expert Permutation, Auto-Liger Backbone, and Fused Loop Kernels** in `halo/models/moe/expert_order.py`, `halo/model_loading/parallel/loader.py`, `halo/kernels/fused_glu.py`, `halo/kernels/inkling2_ops.py`, and `halo/kernels/inkling2_glu.py`: Permutes within-rank frozen experts and router rows by greedy cosine similarity on load with `0.0` bit difference via `HALO_MOE_LOCAL_PERMUTE=1`, applies CUDA backbone-only Liger ops via `HALO_AUTO_LIGER_BACKBONE=1`, fuses softcapped SwiGLU, `BlockAttentionResidual`, `MessageAttentionResidual`, `MessageGate`, and `short_conv_k4` backward, and scores masked 256k-vocab cross-entropy in chunks.
5. **Single-GPU 26.4B Full-FT In-Engine Online GRPO** in `halo/trainers/grpo/in_engine/inkling2_trainer.py` and `halo/trainers/grpo/in_engine/rl_runner.py`: Runs `100%` Full-FT RLVR on one `96 GiB` GPU using packed KV cache, Floodgates loop-skipping speculative decode, and in-place stochastic rounding, dormant during SFT.

## Result

### Official compare.py sft-step-time

Base commit `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`, all 7 checks pass on every repeat (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`):

| Measurement | Hardware | Base | Head | Gain | Peak VRAM (Base -> Head) |
|---|---|---:|---:|---:|---:|
| **Official 12-pt geomean (`result.json`, 7 shared pts)** | `1x RTX 6000 PRO` | `1485.5 tok/s` | **`3523.5 tok/s`** | **`2.3719x` (`+137.19%`)** | `26.3` to `88.7 GiB` |
| Official `1024x1` / `1024x8` (`result.json`) | `1x RTX 6000 PRO` | `904.7` / `1589.8` | `2138.5` / `4163.5` | `2.364x` / `2.619x` | `53.6->26.3` / `84.2->81.2 GiB` |
| Official `2048x1` / `2048x5` (`result.json`) | `1x RTX 6000 PRO` | `1494.2` / `1602.9` | `3510.8` / `3967.4` | `2.350x` / `2.475x` | `58.0->72.7` / `92.9->88.7 GiB` |
| Official `4096x1` / `4096x2` (`result.json`) | `1x RTX 6000 PRO` | `1671.8` / `1672.1` | `3760.5` / `3869.8` | `2.249x` / `2.314x` | `66.7->74.2` / `84.2->81.2 GiB` |
| Official `8192x1` (`result.json`) | `1x RTX 6000 PRO` | `1657.9 tok/s` | `3736.3 tok/s` | `2.254x` | `84.2 -> 81.2 GiB` |
| Wave-B `_v2` 3-pt spot (`4096x1` / `1024x8`, `2.533x` gm) | `1x RTX 6000 PRO` | `1665.4` / `1588.3` | **`3905.5` / `4344.0`** | **`2.345x` / `2.735x`** | `66.7->74.4` / `84.2->81.5 GiB` |
| Cross-SKU SM90 proof (`4096x1`, `0` fallback warnings) | `1x H200` | — | **`5614.5 tok/s`** | `0.73 s/step` | `85.82 GiB` |

### Single-GPU unlocks

Workloads on `thinkingmachines/Inkling-2-Mini` (`26.4B`) where stock Halo runs out of memory on `1x RTX 6000 PRO`:

| Workload | Hardware | Stock Base | Head | Peak VRAM |
|---|---|---:|---:|---:|
| SFT LoRA `seq 16k, batch 1` (`result.json` / Wave-B `_v2`) | `1x RTX 6000 PRO` | OOM | `2801.7` / **`2885.9 tok/s`** | `30.8 GiB` |
| SFT LoRA `seq 32k, batch 1` (`result.json`) | `1x RTX 6000 PRO` | OOM | **`2671.7 tok/s`** | `42.3 GiB` |
| `100%` Full-FT Online GRPO (`rl_runner.py`, `0.9792` / `97.9%` GSM8K) | `1x RTX 6000 PRO` | OOM | **`0.3688 samples/s/GPU`** | fits `96 GiB` |

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs `1` `RTX 6000 PRO` GPU and takes `3` minutes from a cold cache using `scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml`.

## What it builds on

- `keell0renz/ov-grpo`: https://github.com/keell0renz/ov-grpo, MIT
- *Floodgates: Speculative Decoding via Loop Skipping for Recurrent Language Models*: https://arxiv.org/abs/2611.33896, https://github.com/MisakiTaro0414/floodgates, Apache-2.0
- `CG/lab warpgrid`: https://github.com/cglab-public/warpgrid, Apache-2.0

## Limits

The on-chip NVFP4/MXFP8 Triton and CUDA `grouped_mm` paths require compute capability >= 9.0 and were verified on `SM120a` `RTX 6000 PRO` and `SM90` `H200`; older GPUs fall back to BF16 dequantization. The persistent SM120 Triton `grouped_mm` targets compute capability >= 12.0 while SM90 and SM100 use native cuBLAS/CUTLASS `grouped_mm`. The VRAM-adaptive LoRA spine and frozen-bank cache use HBM headroom on `1k` to `8k` at `26.3` to `88.7 GiB` peak and switch to compact visit caching plus bank eviction at `16k` at `30.8 GiB` and `32k` at `42.3 GiB`. Each path can be toggled off via `HALO_INKLING2_EXACT_LOOP_SPINE=0`, `HALO_INKLING2_FLASH_ATTN=0`, `HALO_FUSED_LOWP_GROUPED_MM=0`, `HALO_MOE_LOCAL_PERMUTE=0`, and `HALO_AUTO_LIGER_BACKBONE=0`. Multi-node EP>=2 was not tested on PCIe RTX 6000 PRO.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-02
