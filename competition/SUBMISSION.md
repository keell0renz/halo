# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-30B-A3B` (`ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`)
- Category: `other` (100% Full-FT & PEFT/LoRA Inference-Only Online & Offline GRPO Unlock on RTX 6000 PRO)
- Team lead: `@keell0renz`
- Branch of the public fork that holds the final code: `opt-hf`

## What changed and why

1. **Universal Inference-Only OV-GRPO Engine (`halo/trainers/grpo/in_engine/universal_ov_grpo.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`, `halo/trainers/grpo/offline/trainer.py`):**
   - Runs the 48-layer backbone forward and `16k`-vocab-tiled `152k` `lm_head` GRPO+IS pullback `100%` inside `torch.inference_mode()` (`0` global autograd graph, `0` `[B, T, V]` logits peak).
   - Performs top-down single-layer isolated reverse pullback (`layer[47] .. layer[first_trainable_layer]`), engaging unbiased in-place BF16 Philox sub-ULP stochastic rounding (`stochastic_rms_step_bf16_`) automatically on 100% Full-FT (`0 MB` AdamW state, `O(1 param)` grad peak, `69.0 GiB` peak VRAM — no `--gradient_checkpointing=true` or env vars required) and computing exact LoRA `dA`/`dB` gradients on PEFT/LoRA (arbitrary target modules, `0.417s` full forward+backward on GPU).
2. **Adaptive Co-Inference Rollout Engine (`halo/trainers/grpo/in_engine/universal_generator.py`):**
   - Live-weight `torch.inference_mode()` generator + closed-loop `CoInferenceLoadBalancer` for both Full-FT and LoRA (plus standalone `use_vllm=false` 100% in-engine RL with `0 ms` weight sync).
3. **SM120 Persistent Triton `grouped_mm` (`halo/kernels/grouped_mm.py`):**
   - Replaces 128 serial `aten::mm` launches per MoE layer across all 48 layers on SM120.
4. **Zero-Copy Coalesced Async `weight_sync` (`halo/weight_sync/`) + 16-CPU Rust Batch Tokenization (`halo/data/`):**
   - Full `61 GB` weight sync in `2.4119s/step` (`0.001 nats` parity), dirty-only LoRA sync in `0.2496s/step`, and zero-IPC multithreaded Rust tokenization.

## Result (`base_commit` untouched `rl_metrics.py`)

| Mode / Repeat | `samples/s/GPU` | `seconds_per_sync` | `logprob_gap` | `gen_len` | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| Base `6fe2d75d` (100% Full-FT) | **OOM** (`94.87/94.97 GiB`) | — | — | — | OOM |
| Head Full-FT Rep 1 | `0.317192` | `2.4231s` | `0.01920` | `256.0` | `69.0 GiB` |
| Head Full-FT Rep 2 | `0.318935` | `2.4119s` | `0.01923` | `256.0` | `69.0 GiB` |
| Head Full-FT Rep 3 | `0.318133` | `2.4071s` | `0.01916` | `256.0` | `69.0 GiB` |
| **Head Full-FT Median** | **`0.318133`** (CV `0.27%`) | **`2.4119s`** (`61 GB`) | `0.01920` | `256.0` | **`69.0 GiB`** |
| Head PEFT/LoRA (`q/k/v/o`, 5-step GPU check) | `loss_fwd=0.417s` | `0.2496s` (dirty) | `0.0178` (`IS=0.6994`) | `256.0` | — |

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` serving `Qwen/Qwen3-30B-A3B` (`--revision ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`) on GPU 0 (`--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`), then run (ZERO custom env vars):

```bash
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --model_name_or_path=Qwen/Qwen3-30B-A3B --model_revision=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 --attn_implementation=flash_attention_2 --moe_balancing=none --expert_parallel_size=1 --max_completion_length=256 --use_chunked_grpo_logprobs=true --max_steps=20 --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `5` minutes (`scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`).

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Measured on 2x PCIe RTX 6000 PRO (GPU 0 vLLM rollout server + GPU 1 single-rank grouped-GEMM trainer at `expert_parallel_size=1`, since DeepEP requires NVLink). SM90 and SM100 GPUs retain native CUTLASS `F.grouped_mm`. All fast paths are toggleable via `HALO_OV_GRPO=0`, `HALO_OV_GRPO_ZERO_STATE=0`, `HALO_IN_ENGINE_ROLLOUT=0`, `HALO_SM120_TRITON_GROUPED_MM=0`, `HALO_FAST_WEIGHT_SYNC=0`, and `HALO_FAST_TEXT_PREPARATION=0`.

## Acknowledgment

- Rules read and accepted by: `@keell0renz`, 2026-12-06
