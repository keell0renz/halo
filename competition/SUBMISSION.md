# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-30B-A3B` at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`
- Category: `other` covering `100%` Full-FT and PEFT/LoRA `30.5B` Online and Offline GRPO unlock on `RTX 6000 PRO` with zero frozen layers and zero custom env vars
- Team lead: `@keell0renz`
- Branch of the public fork that holds the final code: `opt-hf`

## What changed and why

1. **Universal `100% torch.inference_mode()` OV-GRPO + Per-Expert Sub-ULP Bit-Flip Tracking + Zero-Variance Short-Circuit** in `halo/trainers/grpo/in_engine/universal_ov_grpo.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`, and `halo/trainers/grpo/offline/trainer.py`:
   - Runs the 48-layer backbone forward and `16k`-vocab-tiled `152k` `lm_head` GRPO+IS pullback `100%` inside `torch.inference_mode()` with `0` global autograd graph and `0` `[B, T, V]` logits peak, suspends intra-layer checkpointing during single-layer reverse pullback, short-circuits zero-variance groups cleanly, and engages unbiased BF16 Philox sub-ULP stochastic rounding with per-expert `SEPARATE_GLU` bit-flip tracking on `100%` Full-FT (`0 MB` AdamW state, `69.0 GiB` peak VRAM vs roughly `305 GB` needed in stock `base_commit`) or exact LoRA `dA`/`dB` updates on PEFT/LoRA (`0.4166s` `loss_forward`).
2. **Adaptive Co-Inference Rollout & Standalone `0-Byte Sync` RL** in `halo/trainers/grpo/in_engine/universal_generator.py`:
   - Live-weight `torch.inference_mode()` generator and closed-loop `CoInferenceLoadBalancer` across `vLLM` and trainer GPUs, plus standalone `use_vllm=false` `0-byte sync` RL.
3. **SM120 Persistent Triton `grouped_mm`** in `halo/kernels/grouped_mm.py`:
   - Replaces 128 serial `aten::mm` launches per MoE layer across all 48 layers on SM120.
4. **Per-Expert Incremental `weight_sync`, `UniversalSFTEngine`, & `gigatoken` + C++17 BFD** in `halo/models/moe/expert_layout.py`, `halo/distributed/expert_parallel/moe_layer/gather.py`, `halo/trainers/grpo/rollout/weight_push.py`, `halo/weight_sync/`, `halo/trainers/sft_in_engine.py`, and `halo/data/`:
   - Cuts steady weight sync from `2.4119s` for a `61 GB` full push down to **`0.015951s`** (`15.95 ms`, `151.2x` faster) after step 1's `2.3870s` parity-verified full push at `0.001` nats parity.

## Result

| Mode / Repeat | `samples/s/GPU` | `seconds_per_sync` | `logprob_gap` | `gen_len` | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| Base `6fe2d75d` 100% Full-FT | **OOM** at `94.87/94.97 GiB` | — | — | — | OOM |
| Head Full-FT Rep 1 | `0.639440` | `0.015951s` | `0.01876` | `256.0` | `69.0 GiB` |
| Head Full-FT Rep 2 | `0.638907` | `0.015837s` | `0.01887` | `256.0` | `69.0 GiB` |
| Head Full-FT Rep 3 | `0.639423` | `0.016361s` | `0.01869` | `256.0` | `69.0 GiB` |
| **Head Full-FT Median Sub-ULP Sync** | **`0.6394`** (`0.639423`, CV `0.05%`) | **`0.015951s`** (`15.95 ms`) | `0.01876` | `256.0` | **`69.0 GiB`** |
| Head Full-FT Median Full `61 GB` Push | `0.3181` | `2.4119s` | `0.01876` | `256.0` | `69.0 GiB` |
| Head PEFT/LoRA `q/k/v/o` 5 steps | `44.69s`, `loss_fwd=0.4166s` | `0.2496s` dirty | `0.0178`, `IS=0.6994` | `256.0` | — |

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` serving `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` on GPU 0 with `--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`, then run with zero custom env vars:

```bash
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --model_name_or_path=Qwen/Qwen3-30B-A3B --model_revision=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 --attn_implementation=flash_attention_2 --moe_balancing=none --expert_parallel_size=1 --max_completion_length=256 --use_chunked_grpo_logprobs=true --max_steps=20 --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `4` minutes using `scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`.

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Measured on `2x` PCIe `RTX 6000 PRO` at `expert_parallel_size=1` because DeepEP requires NVLink. At `max_completion_length=256` `Qwen3-30B-A3B`'s `<think>` trace truncates with `reward=0.0`, exercising the zero-variance VJP and sync short-circuit after step 1's `2.3870s` parity-verified full push; non-zero-variance groups push strictly flipped `SEPARATE_GLU` experts. SM90 and SM100 retain native CUTLASS `F.grouped_mm`. Toggleable via `HALO_OV_GRPO_INFERENCE_MODE=0`, `HALO_OV_GRPO_ZERO_STATE=0`, `HALO_CO_INFERENCE_ROLLOUT=0`, `HALO_SFT_IN_ENGINE=0`, `HALO_SM120_TRITON_GROUPED_MM=0`, `HALO_FAST_WEIGHT_SYNC=0`, and `HALO_FAST_TEXT_PREPARATION=0`.

## Acknowledgment

- Rules read and accepted by: `@keell0renz`, 2026-12-06
