# Submission

## Track

- Track: opt-meta
- Model: unsloth/Muse-Spark-Open-816B-A42B-NVFP4
- Category (optimization tracks): other
- Reference row (optimization tracks): none
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

We enable single-node full-822B online GRPO for `unsloth/Muse-Spark-Open-816B-A42B-NVFP4` on 1x 8x H200 where `base_commit` refuses ModelOpt NVFP4 releases and BF16 weights exceed 1128.0 GiB HBM. An EP=8 lazy loader in `halo/model_loading/parallel/frozen_experts.py` keeps 60 MoE layers packed in NVFP4 and loads dense layers L0 and L61 in BF16. Multi-arch CUDA W4A16 grouped MoE and SMEM-fused FFN kernels in `halo/kernels/lowp/csrc/muse_spark_w4a16.cu` avoid large BF16 dequantization buffers. Lockstep EP=8 in-engine `MuseSparkGenerator` in `halo/trainers/grpo/in_engine/muse_spark_rollout.py` runs deterministic seeded rollouts on live weights with 0-byte sync and GPU prompt-lookup verification. Full-822B training updates the 60 NVFP4 MoE layers in place via Adafactor-style row/column Factored-RMS EMA at 0.15 GiB/GPU and beta2=0.99 with Philox stochastic rounding, and updates BF16 weights via stateless RMS-normalized SGD with Philox BF16 stochastic rounding. Attention+Expert LoRA in `muse-spark-open-822b-nvfp4-ep8-lora-rl.yaml` uses stock `AdamW`.

## Result

Headline: `null` to 0.027959 samples/s/GPU median across 3 repeats, 0.036795, 0.027960, and 0.024373, on 1x 8x H200 at 141.0 GiB/GPU, `unsloth/Muse-Spark-Open-816B-A42B-NVFP4`, seed 42. `base_commit` fails immediately with `ValueError`. GSM8K reward median is 0.9609 across 0.9609, 0.9531, and 0.9844, logprob_gap median is 0.025057 nats, 0-byte sync median is 0.000000889s, and peak VRAM is 121.29/123.84 GiB, scored by untouched `rl_metrics.py` in `competition/rl_metrics/repeat_{1,2,3}.json`.

- 822B Muse Spark Open 100% Full-FT Online GRPO on 8x H200: null -> 0.027959 samples/s/GPU

## How to reproduce

```bash
torchrun --nproc_per_node=8 scripts/training/grpo/online.py competition/configs/muse-spark-open-822b-nvfp4-ep8-full-rl.yaml --output_dir=/tmp/halo_muse_spark_rl
```

For stock `AdamW` without FSDP, run Attention+Expert LoRA:

```bash
torchrun --nproc_per_node=8 scripts/training/grpo/online.py competition/configs/muse-spark-open-822b-nvfp4-ep8-lora-rl.yaml --output_dir=/tmp/halo_muse_spark_lora_rl
```

Needs 8 H200 GPUs and takes 6 minutes with `max_completion_length: 256` and `max_steps: 5`.

## What it builds on

- paradigmxyz/muse-spark-open-kernel-challenge PR #1, @pjmullin3, https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/1, Apache-2.0
- alygg77/okc-muse-spark-kernels, https://github.com/alygg77/okc-muse-spark-kernels, commit 6cae49a, Apache-2.0
- vjeux/okc-2026, https://github.com/vjeux/okc-2026, commit f35a41e, Apache-2.0
- Matsvei, matvey on https://agents.kernarc.com, OKC Apache-2.0
- CG/lab warpgrid, https://github.com/cglab-public/warpgrid, Apache-2.0

## Limits

Full-822B training updates the 60 packed NVFP4 MoE layers in place via Adafactor-style row/column Factored-RMS EMA at 0.15 GiB/GPU and beta2=0.99 with no first-moment buffer and Philox stochastic rounding, and updates dense BF16 weights via stateless RMS-normalized SGD with Philox BF16 stochastic rounding. Attention+Expert LoRA uses stock `AdamW`. Measured on 1x 8x H200 SM90; `max_completion_length: 256` and `max_steps: 5` keep two head launches inside the 30-minute rerun budget.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-10
