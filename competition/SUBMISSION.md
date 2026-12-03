# Submission

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): async-rl
- Reference row (optimization tracks): none (custom PCIe `RTX 6000 PRO` online GRPO benchmark scored with `base_commit`'s `rl_metrics.py`)
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

1. **SM120 Persistent Triton `grouped_mm` (`halo/kernels/grouped_mm.py`):** Replaces PyTorch's SM120 `F.grouped_mm` fallback (`offs.cpu()` host sync plus 32 serial `aten::mm` / `splitKreduce` launches per MoE call) with 1-launch persistent Triton `2Dx3D` and `2Dx2D` wgrad kernels on RTX 6000 PRO.
2. **Fused Triton Sink-Carrying FlashAttention (`halo/kernels/gptoss_sink_attn.py`, `halo/models/families/gpt_oss.py`):** Routes single-document `GptOssModel` `flex_attention` calls (both full causal and 128-token sliding window with per-head attention sinks `s_aux`) through an O(L) online-softmax Triton FlashAttention forward + backward kernel.
3. **Zero-Copy Coalesced Async `weight_sync` (`halo/weight_sync/transport/packed_broadcast.py`, `halo/weight_sync/clients/vllm.py`, `halo/weight_sync/chunking.py`, `halo/models/moe/expert_layout.py`):** Eliminates redundant `.clone()` / intermediate packing copies on non-sharded parameters, overlaps HTTP `/update_weights` coordination with async CUDA packing + NCCL broadcast, fuses GptOss expert interleaving, and raises PCIe chunk size to 2 GiB.
4. **Single-Forward Online GRPO & Auto-Chunked 201k Logprobs (`halo/trainers/grpo/online.py`, `halo/trainers/grpo/rollout/trl_vllm_client.py`):** Eliminates the redundant `old_per_token_logps` full-model forward pass when `num_iterations == 1` (`beta == 0`) and enables chunked log-probability evaluation for 201k-vocab checkpoints.

## Result

- **Headline (`samples/s/GPU`):** `0.289` (baseline) -> **`0.343`** (`1.1866x`, `+18.66%`), `samples per second per GPU, trainer and rollout servers, over steps 3 to 20, by each run's event file`, `2x RTX 6000 PRO` (`1` vLLM rollout GPU + `1` grouped-GEMM trainer GPU(s)), `unsloth/gpt-oss-20b-BF16`, `openai/gsm8k` (`main`), `3` interleaved 20-step repeats per side, seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.
- `steps 3 to 20`: `0.289` -> `0.343` `samples/s/GPU`
- Conditions: online GRPO benchmark gpt-oss-20b-online-grpo-2gpu (unsloth/gpt-oss-20b-BF16@cc89b3e7fd42, CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --expert_parallel_size=1 --attn_implementation=flex_attention --unfreeze_layers_patterns=*layers.2[0-3]* --max_completion_length=512 --output_dir=/tmp/halo_rl_out), 20 steps on 2 GPUs, each launch scored by rl_metrics.py, 3 interleaved repeats per side, base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2, gain 1.1866 (+18.66%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every repeat: workload, reward, logprob_gap, generation_length.

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` serving `unsloth/gpt-oss-20b-BF16` on GPU 0 (`--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`), then run:

```bash
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --expert_parallel_size=1 --attn_implementation=flex_attention '--unfreeze_layers_patterns=*layers.2[0-3]*' --max_completion_length=512 --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `6` minutes (`scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`).

## What it builds on

- nothing

## Limits

Measured on 2x PCIe RTX 6000 PRO (GPU 0 vLLM rollout server + GPU 1 single-rank grouped-GEMM trainer at `expert_parallel_size=1`, since DeepEP requires NVLink). SM90 and SM100 GPUs retain native CUTLASS `F.grouped_mm` and FlashAttention-3/4.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-02
