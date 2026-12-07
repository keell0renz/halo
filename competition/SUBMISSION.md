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

1. **VRAM-Adaptive Zero-Recompute 48-Visit Exact LoRA Spine** in `halo/models/families/inkling2_lora_spine.py` and `halo/models/families/inkling2.py`: Eliminates PyTorch `use_reentrant` full 48-visit activation checkpoint recomputation across `1k` to `8k` by retaining compact per-visit boundary activations while auto-switching to compact visit caching at `16k` and `32k` so peak VRAM stays at or below `42.3 GiB`, plus exact zero-cotangent token pruning on visit 47's frozen MoE backward.
2. **Unified O(L) Triton RPB FlashAttention for All 48 Visits** in `halo/kernels/inkling2_flash_attention.py` and `halo/models/attention/inkling2_relative_flex.py`: Adds document-boundary and sliding-window `first_key_idx`, `last_query_idx`, and `valid_kv_mask` support, direct `[B, L, H, D]` layout, and zero-atomic Triton backward, routing all 48 visits across `40` sliding and `8` full layers through one Triton path without `_compiled_flex`, `4x` `.transpose().contiguous()` copies, or separate sink scaling.
3. **Arithmetic-Intensity Low-Precision + SM120 Persistent `grouped_mm`** in `halo/kernels/lowp/dequant_triton.py`, `halo/kernels/lowp/frozen_bank.py`, and `halo/kernels/grouped_mm.py`: Dispatches between persistent on-chip `NVFP4`/`MXFP8` `grouped_mm` for small-token points, VRAM-aware cached BF16 frozen banks across Inkling-2-Mini's 4-pass recurrent loop, and single-launch persistent SM120 Triton `grouped_mm` (`2Dx3D` and `2Dx2D` wgrad) eliminating PyTorch's SM120 `offs.cpu()` host sync and 128-expert serial `aten::mm` loop.
4. **Zero-Copy Packed Softcapped SwiGLU, Fused Loop Residuals & Chunked 256k CE** in `halo/kernels/fused_glu.py`, `halo/kernels/inkling2_ops.py`, and `halo/kernels/inkling2_glu.py`: Eliminates `.chunk(2).contiguous()` copies on expert activations, fuses `BlockAttentionResidual`, `MessageAttentionResidual`, `MessageGate`, and `short_conv_k4` backward into Triton kernels, and computes masked 256k-vocab cross-entropy without materializing `[B, L, 262144]` FP32 logits.
5. **Single-GPU 26.4B In-Engine RLVR Rollout Support** in `halo/trainers/grpo/in_engine/inkling2_trainer.py` and `halo/trainers/grpo/in_engine/rl_runner.py`: Adds zero-copy weight sharing, packed KV cache, and Floodgates loop-skipping speculative decode for single-GPU 26.4B RLVR rollouts, kept dormant during the SFT benchmark.

## Result

- **Headline `tokens/s/GPU` geometric mean over shared points:** `1485.5` baseline -> **`3523.5`** (`2.3719x`, `+137.19%`) on `1x RTX 6000 PRO` with `thinkingmachines/Inkling-2-Mini` and `HuggingFaceH4/ultrachat_200k` `train_sft`, 25 steps, 1 discarded warm-up + 3 interleaved repeats per side, seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`. All 7 checks passed on every repeat: `finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, and `loss_mean`.
- `seq 1k, batch 1`: `904.7` -> `2138.5` at `2.364x`, `53.6` -> `26.3 GiB`
- `seq 1k, largest batch that fits 8`: `1589.8` -> `4163.5` at `2.619x`, `84.2` -> `81.2 GiB`
- `seq 2k, batch 1`: `1494.2` -> `3510.8` at `2.350x`, `58.0` -> `72.7 GiB`
- `seq 2k, largest batch that fits 5`: `1602.9` -> `3967.4` at `2.475x`, `92.9` -> `88.7 GiB`
- `seq 4k, batch 1`: `1671.8` -> `3760.5` at `2.249x`, `66.7` -> `74.2 GiB`
- `seq 4k, largest batch that fits 2`: `1672.1` -> `3869.8` at `2.314x`, `84.2` -> `81.2 GiB`
- `seq 8k, batch 1`: `1657.9` -> `3736.3` at `2.254x`, `84.2` -> `81.2 GiB`
- `seq 8k, largest batch that fits 1`: `1657.9` -> `3736.3` at `2.254x`, `84.2` -> `81.2 GiB`
- Unlocked on head where base runs out of memory: `seq 16k, batch 1` -> `2801.7` at `30.8 GiB`; `seq 32k, batch 1` -> `2671.7` at `42.3 GiB`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs `1` `RTX 6000 PRO` GPU and takes `3` minutes from a cold cache using `scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml`.

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)
- *Floodgates: Speculative Decoding via Loop Skipping for Recurrent Language Models* (https://arxiv.org/abs/2611.33896, https://github.com/MisakiTaro0414/floodgates, Apache-2.0)

## Limits

The persistent SM120 Triton `grouped_mm` and on-chip `NVFP4`/`MXFP8` `grouped_mm` paths target compute capability >= 12.0 while SM90 and SM100 retain native cuBLAS and CUTLASS `grouped_mm`. The VRAM-adaptive zero-recompute LoRA spine and frozen-bank cache use available HBM headroom from `1k` to `8k` at `26.3` to `88.7 GiB` peak and switch to compact visit caching plus bank eviction at `16k` and `32k` at `30.8` and `42.3 GiB` peak. Multi-node EP>=2 was not tested on PCIe RTX 6000 PRO.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-02
