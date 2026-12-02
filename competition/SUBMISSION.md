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

1. **SM120 Persistent `grouped_mm` (`halo/kernels/grouped_mm.py`):** Replaces PyTorch's `SM120` `F.grouped_mm` fallback (`offs.cpu()` host synchronization plus 128 serial `aten::mm` and `splitKreduce` launches per call) with persistent 1-launch Triton `2Dx3D` and `2Dx2D` wgrad kernels on `RTX 6000 PRO`.
2. **VRAM-Aware Frozen-Bank Cache (`halo/kernels/lowp/frozen_bank.py`):** Caches dequantized BF16 expert banks across Inkling-2-Mini's 4-pass recurrent loop and across steps while free VRAM headroom permits, automatically evicting at 16k and 32k context lengths.
3. **O(L) Triton RPB FlashAttention & Batched FlexAttention (`halo/kernels/inkling2_flash_attention.py`, `halo/models/attention/inkling2_relative_flex.py`):** Replaces quadratic `[B, H, L, L]` full-causal matmul attention with a streaming Triton FlashAttention kernel computing compact relative-position bias on the fly, and batches `B > 1` sliding-window `BlockMask` calls into one launch.
4. **Zero-Copy Packed Softcapped SwiGLU, Fused Loop Residuals & Chunked 256k CE (`halo/kernels/fused_glu.py`, `halo/kernels/inkling2_ops.py`, `halo/kernels/inkling2_glu.py`, `halo/models/families/inkling2.py`):** Eliminates `.chunk(2).contiguous()` copies on expert activations, fuses `BlockAttentionResidual`, `MessageAttentionResidual`, and `MessageGate` into online-softmax Triton kernels, and computes masked 256k-vocab cross-entropy without materializing `[B, L, 262144]` FP32 logits.
5. **Single-GPU 26.4B In-Engine RLVR & Speculative Loop-Skipping (`halo/inference/inkling2_engine.py`, `halo/trainers/grpo/inkling2_in_engine.py`):** Adds zero-copy weight sharing, packed KV cache, and Floodgates loop-skipping speculative decode for single-GPU 26.4B RLVR.

## Result

- **Headline (`tokens/s/GPU`, geometric mean over shared points):** `1453.6` (baseline) -> **`2743.8`** (`1.8875x`, `+88.75%`), `1x RTX 6000 PRO`, `thinkingmachines/Inkling-2-Mini`, `HuggingFaceH4/ultrachat_200k` (`train_sft`), 25 steps, 1 discarded warm-up + 3 interleaved repeats per side, seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`. All 7 checks passed on every repeat (`finite_loss`, `batch_digests`, `order`, `data`, `step1_loss`, `loss_band`, `loss_mean`).
- `seq 1k, batch 1`: `816.5` -> `1591.0` (`1.949x`, `53.6` -> `47.1` GiB)
- `seq 1k, largest batch that fits (8)`: `1587.6` -> `3384.1` (`2.132x`, `84.2` -> `50.8` GiB)
- `seq 2k, batch 1`: `1446.8` -> `2488.0` (`1.720x`, `58.0` -> `48.6` GiB)
- `seq 2k, largest batch that fits (5)`: `1602.6` -> `3256.7` (`2.032x`, `92.9` -> `51.5` GiB)
- `seq 4k, batch 1`: `1650.2` -> `2887.5` (`1.750x`, `66.7` -> `49.5` GiB)
- `seq 4k, largest batch that fits (2)`: `1669.7` -> `3125.9` (`1.872x`, `84.2` -> `50.8` GiB)
- `seq 8k, batch 1`: `1655.9` -> `2973.1` (`1.795x`, `84.2` -> `50.8` GiB)
- `seq 8k, largest batch that fits (1)`: `1655.9` -> `2973.1` (`1.795x`, `84.2` -> `50.8` GiB)
- Unlocked on head (`does not fit on base`): `seq 16k, batch 1` -> `2608.2` (`30.3` GiB); `seq 32k, batch 1` -> `2353.1` (`41.6` GiB).

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs `1` `RTX 6000 PRO` GPU and takes `3` minutes from a cold cache (`scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml`).

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)
- *Floodgates: Speculative Decoding via Loop Skipping for Recurrent Language Models* (https://arxiv.org/abs/2611.33896, https://github.com/MisakiTaro0414/floodgates, Apache-2.0)

## Limits

The persistent SM120 Triton `grouped_mm` path targets compute capability >= 12.0 while SM90/SM100 retain native cuBLAS/CUTLASS `grouped_mm`. The VRAM-aware frozen-bank cache reserves free HBM headroom and auto-evicts at 16k and 32k sequence lengths (`30.3` and `41.6` GiB peak vs `47.1-51.5` GiB at 1k-8k). Multi-node EP>=2 was not tested on PCIe RTX 6000 PRO.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-02
