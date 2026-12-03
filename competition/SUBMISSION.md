# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-30B-A3B
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): none (custom PCIe `RTX 6000 PRO` online GRPO benchmark scored with `base_commit`'s `rl_metrics.py`)
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

1. **SM120 Persistent Triton `grouped_mm` for 128-Expert Qwen3 MoE (`halo/kernels/grouped_mm.py`):** Replaces PyTorch's SM120 `F.grouped_mm` fallback (`offs.cpu()` host sync plus 128 serial `aten::mm` / `splitKreduce` launches per MoE call across 48 layers) with 1-launch persistent Triton `2Dx3D` and `2Dx2D` wgrad kernels on RTX 6000 PRO.
2. **Zero-Copy Coalesced Async `weight_sync` (`halo/weight_sync/transport/packed_broadcast.py`, `halo/weight_sync/clients/vllm.py`, `halo/weight_sync/chunking.py`):** Eliminates redundant `.clone()` staging copies, overlaps HTTP `/update_weights` coordination with async GPU packing + NCCL broadcast, and raises SM120 PCIe chunk size to 2 GiB for fast 61 GB full-model pushes.
3. **Single-Forward Online GRPO & Auto-Chunked 152k Logprobs (`halo/trainers/grpo/online.py`, `halo/trainers/grpo/rollout/trl_vllm_client.py`):** Skips the redundant `old_per_token_logps` full-model forward pass when `num_iterations == 1` (`beta == 0`) and auto-enables chunked log-probability scoring on wide-vocabulary Qwen checkpoints.

## Result

- **Headline (`syncs/s`):** `0.324` (baseline) -> **`0.42`** (`1.2954x`, `+29.54%`), `weight pushes per second, 1 / the median seconds per push, over steps 3 to 20, by each run's event file`, `2x RTX 6000 PRO` (`1` vLLM rollout GPU + `1` grouped-GEMM trainer GPU(s)), `Qwen/Qwen3-30B-A3B`, `openai/gsm8k` (`main`), `3` interleaved 20-step repeats per side, seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.
- `steps 3 to 20`: `0.324` -> `0.42` `syncs/s`
- Conditions: online GRPO benchmark qwen-moe-weight-sync-2gpu (Qwen/Qwen3-30B-A3B@ad44e777bcd1, CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --model_name_or_path=Qwen/Qwen3-30B-A3B --model_revision=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 --attn_implementation=flash_attention_2 --moe_balancing=none --expert_parallel_size=1 --unfreeze_layers_patterns=*layers.4[4-7]* --max_completion_length=256 --use_chunked_grpo_logprobs=true --output_dir=/tmp/halo_rl_out), 20 steps on 2 GPUs, each launch scored by rl_metrics.py, 3 interleaved repeats per side, base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2, gain 1.2954 (+29.54%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every repeat: workload, reward, logprob_gap, generation_length.

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` serving `Qwen/Qwen3-30B-A3B` on GPU 0 (`--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`), then run:

```bash
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --model_name_or_path=Qwen/Qwen3-30B-A3B --model_revision=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 --attn_implementation=flash_attention_2 --moe_balancing=none --expert_parallel_size=1 '--unfreeze_layers_patterns=*layers.4[4-7]*' --max_completion_length=256 --use_chunked_grpo_logprobs=true --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `6` minutes (`scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`).

## What it builds on

- nothing

## Limits

Measured on 2x PCIe RTX 6000 PRO (GPU 0 vLLM rollout server + GPU 1 single-rank grouped-GEMM trainer at `expert_parallel_size=1`, since DeepEP requires NVLink). SM90 and SM100 GPUs retain native CUTLASS `F.grouped_mm`.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-02
