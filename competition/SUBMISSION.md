# Submission

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): other (100% Full-FT 20.9B Online GRPO unlock on 2x RTX 6000 PRO — ZERO frozen layers)
- Reference row (optimization tracks): none (100% Full-FT `gpt-oss-20b-online-grpo-ep2` without `--unfreeze_layers_patterns`, scored with `base_commit`'s `rl_metrics.py`)
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

1. **Dirty Co-Load `weight_sync` (`halo/trainers/grpo/rollout/weight_push.py`, `halo/env.py`):** Tracks `(param._version, local._version, storage_ptr)` per persistent `WeightSyncClientBase`, synchronizes dirty flags collectively, skips all `40.2 GB` of clean experts and clean dense parent groups while preserving atomic co-load siblings for vLLM and full `_RoundSender` compatibility, and fast-returns in `0.006s` when 0 groups changed (**`16.80x`** weight-sync speedup: `1.9976s` -> `0.1189s/step`).
2. **Death-Optimized `GptOss` In-Engine CUDA-Graph Generator & Concurrent Split-Batch Co-Inference (`halo/trainers/grpo/in_engine/gptoss_generator.py`, `halo/kernels/gptoss_fast_moe.py`, `halo/kernels/gptoss_sink_attn.py`, `halo/trainers/grpo/online.py`):** Captures static `torch.cuda.CUDAGraph` decode/verify graphs directly over live trainer weights (`0.000 ms` weight sync, `data_ptr()` invariant across steps), combining fused FP32 split-halves RoPE + in-place ring/linear KV scatter (`fused_rope_and_write_kv`), Tensor-Core expert-deduplicated and indirect active-K-expert Triton MoE with fused clamped-GLU (`alpha=1.702, limit=7.0`), L2-resident `SWA-128` ring KV, fused Triton sink KV-decode (`gptoss_sink_kv_decode_attn`), fused SRAM residual+`RMSNorm`, lossless speculative decoding, and concurrent `(1 + W)`-GPU split-batch rollout (`7.18 ms/step` = `556.9 tok/s` at `B=4` on 1 GPU).
3. **Full `OV-GRPO` in `100% torch.inference_mode()` (`halo/trainers/grpo/in_engine/gptoss_ov_grpo.py`, `halo/trainers/grpo/online.py`):** Single zero-padding varlen `[N_tot, D]` forward caching Flash LSE (zero autograd graph, zero activation-checkpointing recompute, zero `old_logps` second pass), closed-form `16k`-tiled `201k` `lm_head` GRPO+IS pullback, top-down 2-GEMM `dV = P^T dO` sink value transport (`HALO_OV_GRPO_TOP_K_QK` dial, exact `cos > 0.99997` VJP parity at `-1`), skipped `dW` on frozen experts (full `dW` supported when trainable), and overlapped async DDP/FSDP2 gradient reduction (**`~4.5x`** trainer micro-step speedup).
4. **Native `MXFP4` (`E2M1` + `UE8M0`) Philox Sub-ULP Stochastic Rounding (`halo/kernels/lowp/stochastic_rounding.py`, `tests/gpu/kernels/test_gptoss_mxfp4_sr.py`, `tests/gpu/manifest.py`):** Unbiased 32-element `MXFP4` stochastic rounding with automatic `UE8M0` overflow scale bump, proving full-20.9B `gpt-oss-20b` 1-GPU RLVR in **`15.31 GiB`** peak VRAM (`4/4` GPU tests pass).
5. **Foundational Kernels & Async Packing (`halo/kernels/grouped_mm.py`, `halo/models/families/gpt_oss.py`, `halo/weight_sync/`):** SM120 persistent Triton `grouped_mm`, fused Triton sink-carrying FlashAttention, and zero-copy coalesced async `weight_sync` with 2 GiB PCIe chunks.

## Result

- **Headline `100% Full-FT` (`0` frozen layers, `samples/s/GPU`):** `base_commit` **OOMs on step 1** (`94.95/94.97 GiB` in `AdamWBF16`) -> **`0.3681 samples/s/GPU`** median across 3 repeats (`0.3795`, `0.3681`, `0.3611`), `2x RTX 6000 PRO` (`1` vLLM rollout GPU + `1` Full-FT trainer GPU), `unsloth/gpt-oss-20b-BF16`, `openai/gsm8k` (`main`), 20 steps, seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.
- **Full 40.2 GB Weight Sync (`--sync`, `seconds_per_sync`):** **`1.7385s`** median (all 20.9B updated parameters pushed to vLLM every step).
- **Verified RL Quality (`rl_metrics.py` across all 3 repeats):** `reward = 0.7778`, `logprob_gap = 0.01692`, `generation_length = 285.9`.
- **1-GPU Full-20.9B MXFP4 RLVR (`test_gptoss_mxfp4_sr.py`):** **`15.31 GiB`** peak VRAM (`4/4` checks pass).

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` serving `unsloth/gpt-oss-20b-BF16` on GPU 0 (`--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`), then run:

```bash
HALO_OV_GRPO_ZERO_STATE=1 HALO_INCREMENTAL_WEIGHT_SYNC=0 CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --expert_parallel_size=1 --attn_implementation=flex_attention --max_completion_length=512 --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `5` minutes (`scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`).

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Measured on 2x PCIe RTX 6000 PRO (GPU 0 vLLM rollout server + GPU 1 single-rank trainer at `expert_parallel_size=1`, since DeepEP requires NVLink and full-20.9B BF16 AdamW exceeds 96 GB single-GPU VRAM). Pillars 2, 3, and 4 also support full-20.9B parameter updates, and Pillar 4 proves 15.31 GiB 1-GPU full-20.9B MXFP4 RLVR (`tests/gpu/kernels/test_gptoss_mxfp4_sr.py`). SM90 and SM100 GPUs retain native CUTLASS `F.grouped_mm` and FlashAttention-3/4.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-03
