# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): none (custom PCIe `RTX 6000 PRO` online GRPO benchmark scored with `base_commit`'s `rl_metrics.py`)
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

1. **SM120 Persistent Triton `grouped_mm` (`halo/kernels/grouped_mm.py`):** Replaces PyTorch's SM120 `F.grouped_mm` fallback (`offs.cpu()` host sync plus 128 serial `aten::mm` / `splitKreduce` launches per MoE call across 30 MoE layers) with 1-launch persistent Triton `2Dx3D` and `2Dx2D` wgrad kernels on RTX 6000 PRO.
2. **SM120 Shared-Memory Safe Sliding FlexAttention (`halo/models/attention/sdpa_flex_sliding.py`):** Guards SM100 192 KiB tile options on compute capability >= 12.0 (`SM120` 99 KiB SMEM limit) so Gemma 4's `head_dim=256` sliding-window FlexAttention compiles cleanly on RTX 6000 PRO without falling back to dense-mask SDPA.
3. **Zero-Copy Coalesced Async `weight_sync` (`halo/weight_sync/transport/packed_broadcast.py`, `halo/weight_sync/clients/vllm.py`, `halo/weight_sync/chunking.py`):** Eliminates redundant staging clones, overlaps HTTP `/update_weights` requests with async GPU packing and NCCL broadcast, and uses 2 GiB chunks on SM120 PCIe.
4. **Single-Forward Online GRPO & Auto-Chunked 262k Softcapped Logprobs (`halo/trainers/grpo/online.py`):** Eliminates the redundant `old_per_token_logps` forward pass when `num_iterations == 1` (`beta == 0`) and auto-enables chunked log-probs for Gemma 4's 262,144-token softcapped vocabulary.

## Result

- **Headline (`syncs/s`):** `0.422` (baseline) -> **`0.512`** (`1.2145x`, `+21.45%`), `weight pushes per second, 1 / the median seconds per push, over steps 3 to 20, by each run's event file`, `2x RTX 6000 PRO` (`1` vLLM rollout GPU + `1` grouped-GEMM trainer GPU(s)), `google/gemma-4-26B-A4B-it`, `openai/gsm8k` (`main`), `3` interleaved 20-step repeats per side, seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.
- `steps 3 to 20`: `0.422` -> `0.512` `syncs/s`
- Conditions: online GRPO benchmark gemma4-26b-a4b-weight-sync-2gpu (google/gemma-4-26B-A4B-it@4d7ae4984b7d, HALO_FLEX_SLIDING=0 CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --model_name_or_path=google/gemma-4-26B-A4B-it --model_revision=4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --attn_implementation=sdpa --moe_balancing=none --expert_parallel_size=1 --unfreeze_layers_patterns=*layers.2[6-9]* --max_completion_length=256 --use_chunked_grpo_logprobs=true --output_dir=/tmp/halo_rl_out), 20 steps on 2 GPUs, each launch scored by rl_metrics.py, 3 interleaved repeats per side, base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2, gain 1.2145 (+21.45%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every repeat: workload, reward, logprob_gap, generation_length.

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` serving `google/gemma-4-26B-A4B-it` on GPU 0 (`--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`), then run:

```bash
HALO_FLEX_SLIDING=0 CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --model_name_or_path=google/gemma-4-26B-A4B-it --model_revision=4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --attn_implementation=sdpa --moe_balancing=none --expert_parallel_size=1 '--unfreeze_layers_patterns=*layers.2[6-9]*' --max_completion_length=256 --use_chunked_grpo_logprobs=true --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `6` minutes (`scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`).

## What it builds on

- nothing

## Limits

Measured on 2x PCIe RTX 6000 PRO (GPU 0 vLLM rollout server + GPU 1 single-rank grouped-GEMM trainer at `expert_parallel_size=1`, since DeepEP requires NVLink). SM90 and SM100 GPUs retain native CUTLASS `F.grouped_mm` and SM100 FlexAttention tile options.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-02
