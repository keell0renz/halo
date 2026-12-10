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

We replace Inkling-2-Mini's per-visit reentrant checkpointing with a VRAM-adaptive 48-visit attention-LoRA spine in `halo/models/families/inkling2_lora_spine.py`. The spine skips recomputation on 1k to 8k lengths and switches to compact visit caching at 16k and 32k. All 48 sliding and full attention visits route through one Triton RPB FlashAttention kernel with document boundaries and zero-atomic backward in `halo/kernels/inkling2_flash_attention.py`. Frozen NVFP4 and MXFP8 expert banks run through fused Triton and CUDA grouped GEMM kernels in `halo/kernels/lowp/dequant_triton.py` and `halo/kernels/lowp/nvfp4_tc_gemm.py`, backed by a VRAM-budgeted BF16 bank cache and persistent SM120 Triton `grouped_mm`. Frozen-router expert permutation in `halo/models/moe/expert_order.py` improves cache locality while unpermuting router weights on `state_dict()` export. All runs use stock Halo `AdamW`.

## Result

Headline: 1471.2 to 3622.8 tokens/s/GPU, 2.4625x geomean, +146.25%, on 1x RTX 6000 PRO for `thinkingmachines/Inkling-2-Mini`, `inkling2-mini-sft-lora-1gpu`, 25 steps, seed 42, 3 interleaved repeats per side. Every repeat passes all 7 checks in `competition/result.json`. Lengths 16k and 32k fit at 30.8 GiB and 42.4 GiB where `base_commit` OOMs.

- length 1k, batch 1: 874.5 -> 2078.4 tokens/s/GPU, 53.6 -> 26.3 GiB
- length 1k, batch 8: 1586.5 -> 4340.2 tokens/s/GPU, 84.2 -> 81.5 GiB
- length 2k, batch 1: 1466.8 -> 3611.1 tokens/s/GPU, 58.0 -> 71.5 GiB
- length 2k, batch 5: 1601.2 -> 4129.1 tokens/s/GPU, 92.9 -> 89.1 GiB
- length 4k, batch 1: 1655.6 -> 3901.9 tokens/s/GPU, 66.7 -> 74.4 GiB
- length 4k, batch 2: 1669.8 -> 4023.6 tokens/s/GPU, 84.2 -> 81.5 GiB
- length 8k, batch 1: 1656.0 -> 3878.7 tokens/s/GPU, 84.2 -> 81.5 GiB
- length 16k, batch 1: OOM -> 2883.9 tokens/s/GPU, 30.8 GiB
- length 32k, batch 1: OOM -> 2746.7 tokens/s/GPU, 42.4 GiB

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure inkling2-mini-sft-lora-1gpu --point 4096x1
```

Needs 1 RTX 6000 PRO GPU and takes 3 minutes.

## What it builds on

- CG/lab warpgrid, https://github.com/cglab-public/warpgrid, Apache-2.0

## Limits

Caching dequantized BF16 frozen expert banks raises peak allocated memory on length 2k batch 1 from 58.0 to 71.5 GiB and on length 4k batch 1 from 66.7 to 74.4 GiB. Peak memory stays within 96 GiB HBM and evicts automatically at 16k and 32k. Fused NVFP4 and MXFP8 kernels require compute capability >= 9.0, verified on SM120a RTX 6000 PRO and SM90 H200; older GPUs fall back to BF16 dequantization. Multi-node EP>=2 was not tested on PCIe RTX 6000 PRO.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-10
