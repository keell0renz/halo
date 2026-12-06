# Submission

## Track

- Track: opt-inkling
- Model: thinkingmachines/Inkling-2-Mini
- Category (optimization tracks): sft-step-time
- Reference row (optimization tracks): inkling2-mini-sft-lora-1gpu
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-inkling

## What changed and why

1. **VRAM-Adaptive Zero-Recompute 48-Visit Exact LoRA Spine (`halo/models/families/inkling2_lora_spine.py`, `halo/models/families/inkling2.py`):** Eliminates PyTorch `use_reentrant` full 48-visit activation checkpoint recomputation across `1k–8k` by retaining compact per-visit boundary activations (Tier 2/1) while auto-switching to compact visit caching (Tier 0) at `16k` and `32k` so peak VRAM stays `<= 42.3 GiB`, plus exact zero-cotangent token pruning on visit 47's frozen MoE backward.
2. **Unified O(L) Triton RPB FlashAttention for All 48 Visits (`halo/kernels/inkling2_flash_attention.py`, `halo/models/attention/inkling2_relative_flex.py`):** Adds document-boundary + sliding-window `first_key_idx`/`last_query_idx`/`valid_kv_mask` support, direct `[B, L, H, D]` layout, and zero-atomic Triton backward, routing all 48 visits (`40` sliding + `8` full, `B >= 1`) through one Triton path and eliminating `_compiled_flex`, `4x` `.transpose().contiguous()` copies, and separate sink scaling.
3. **Arithmetic-Intensity Low-Precision + SM120 Persistent `grouped_mm` (`halo/kernels/lowp/dequant_triton.py`, `halo/kernels/lowp/frozen_bank.py`, `halo/kernels/grouped_mm.py`):** Dispatches between persistent on-chip `NVFP4`/`MXFP8` `grouped_mm` for small-token points (`1k×1`, uncached `2k`), VRAM-aware cached BF16 frozen banks across Inkling-2-Mini's 4-pass recurrent loop, and 1-launch persistent SM120 Triton `grouped_mm` (`2Dx3D` + `2Dx2D` wgrad) eliminating PyTorch's SM120 `offs.cpu()` host sync and 128-expert serial `aten::mm` loop.
4. **Zero-Copy Packed Softcapped SwiGLU, Fused Loop Residuals & Chunked 256k CE (`halo/kernels/fused_glu.py`, `halo/kernels/inkling2_ops.py`, `halo/kernels/inkling2_glu.py`):** Eliminates `.chunk(2).contiguous()` copies on expert activations, fuses `BlockAttentionResidual`, `MessageAttentionResidual`, `MessageGate`, and `short_conv_k4` backward into Triton kernels, and computes masked 256k-vocab cross-entropy without materializing `[B, L, 262144]` FP32 logits.
5. **Bonus Single-GPU 26.4B In-Engine RLVR Rollout Support (`halo/trainers/grpo/in_engine/inkling2_trainer.py`, `halo/trainers/grpo/in_engine/rl_runner.py`):** Adds zero-copy weight sharing, packed KV cache, and Floodgates loop-skipping speculative decode for single-GPU 26.4B RLVR rollouts (bonus module; not used in the SFT benchmark).

## Result

- **Headline (`tokens/s/GPU`, geometric mean over shared points):** `1485.5` (baseline) -> **`3523.5`** (`2.3719x`, `+137.19%`), `1x RTX 6000 PRO`, `thinkingmachines/Inkling-2-Mini`, `HuggingFaceH4/ultrachat_200k` (`train_sft`), 25 steps, 1 discarded warm-up + 3 interleaved repeats per side, seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`. All 7 checks passed on every repeat (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`).
- `seq 1k, batch 1`: `904.7` -> `2138.5` (`2.364x`, `53.6` -> `26.3` GiB)
- `seq 1k, largest batch that fits (8)`: `1589.8` -> `4163.5` (`2.619x`, `84.2` -> `81.2` GiB)
- `seq 2k, batch 1`: `1494.2` -> `3510.8` (`2.350x`, `58.0` -> `72.7` GiB)
- `seq 2k, largest batch that fits (5)`: `1602.9` -> `3967.4` (`2.475x`, `92.9` -> `88.7` GiB)
- `seq 4k, batch 1`: `1671.8` -> `3760.5` (`2.249x`, `66.7` -> `74.2` GiB)
- `seq 4k, largest batch that fits (2)`: `1672.1` -> `3869.8` (`2.314x`, `84.2` -> `81.2` GiB)
- `seq 8k, batch 1`: `1657.9` -> `3736.3` (`2.254x`, `84.2` -> `81.2` GiB)
- `seq 8k, largest batch that fits (1)`: `1657.9` -> `3736.3` (`2.254x`, `84.2` -> `81.2` GiB)
- Unlocked on head (`does not fit on base`): `seq 16k, batch 1` -> `2801.7` (`30.8` GiB); `seq 32k, batch 1` -> `2671.7` (`42.3` GiB).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs `1` `RTX 6000 PRO` GPU and takes `3` minutes from a cold cache (`scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml`).

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)
- *Floodgates: Speculative Decoding via Loop Skipping for Recurrent Language Models* (https://arxiv.org/abs/2611.33896, https://github.com/MisakiTaro0414/floodgates, Apache-2.0)

## Limits

The persistent SM120 Triton `grouped_mm` and on-chip `NVFP4`/`MXFP8` `grouped_mm` paths target compute capability >= 12.0 while SM90/SM100 retain native cuBLAS/CUTLASS `grouped_mm`. The VRAM-adaptive zero-recompute LoRA spine and frozen-bank cache use available HBM headroom on `1k–8k` (`26.3–88.7` GiB peak) and automatically switch to compact visit caching + bank eviction at `16k` and `32k` (`30.8` and `42.3` GiB peak). Multi-node EP>=2 was not tested on PCIe RTX 6000 PRO.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-02
