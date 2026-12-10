# Submission

## Track

- Track: `opt-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16` at `cc89b3e7fd423253264883a80a4fa5abc619649f`
- Category: `other` covering `100%` Full-FT and PEFT/LoRA `20.9B` Online GRPO unlock on `RTX 6000 PRO` (`0.5999` 2-GPU `11.33 ms` sync; `0.9586` Wave-A and `0.9296` Wave-1 1-GPU `0-byte` sync) plus `4.2792x` official `gpt-oss-20b-data-processing-cpu16`
- Team lead: `@keell0renz`
- Branch of the public fork that holds the final code: `opt-gpt-oss`

## What changed and why

1. **`100% torch.inference_mode()` OV-GRPO + Sub-ULP Bit-Flip Tracking + Zero-Variance Short-Circuit** in `halo/trainers/grpo/in_engine/gptoss_ov_grpo.py`, `halo/trainers/grpo/in_engine/universal_ov_grpo.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`, and `halo/trainers/grpo/offline/trainer.py`:
   - Runs a single zero-padding `torch.inference_mode()` forward, `16k`-vocab-tiled `201k` `lm_head` GRPO+IS pullback, and top-down single-layer reverse pullback (`0` global autograd graph, `0` recompute). Under `100%` Full-FT with `0` frozen layers, trust-region clamped BF16 Philox sub-ULP stochastic rounding holds `0 MB` AdamW state (saving roughly `209 GB`), tracks GPU bit flips (`changed_flag_out`, `per_expert_changed_out`), and short-circuits zero-variance groups cleanly. Regime A adds varlen `build_packed_rows` and `sdpa` dense-trimmed per-row forward with real-token fractional GC suspension.
2. **50/50 CUDA-Graphed Co-Inference & Standalone `use_vllm=false` `0-Byte Sync` RL** in `halo/trainers/grpo/in_engine/gptoss_generator.py`, `halo/trainers/grpo/in_engine/universal_generator.py`, `halo/kernels/gptoss_fast_moe.py`, `halo/kernels/gptoss_sink_attn.py`, `halo/kernels/prompt_span_draft.py`, and `halo/kernels/head_sniper.py`:
   - Captures static `CUDAGraph` decode and verify steps over live trainer weights for 50/50 split rollouts with GPU 0 `vLLM` or standalone `1-GPU` RL via `--use_vllm=false`, adds adaptive `K=4..16` prompt-span drafting and certified `HeadSniper` greedy decode, and gates co-inference cleanly under `use_vllm=true` + FSDP2/`EP >= 2`.
3. **Symmetric `EP >= 2` Sub-ULP Incremental Weight Sync & `4.2792x` Data-Processing** in `halo/trainers/grpo/rollout/weight_push.py`, `halo/weight_sync/`, `halo/kernels/grouped_mm.py`, `halo/trainers/sft_in_engine.py`, `halo/model_loading/parallel/loader.py`, and `halo/data/`:
   - Cuts `100%` Full-FT `vLLM` weight sync from `1.7577s` for a `40.2 GB` full push down to **`0.011329s`** (`11.33 ms`, `155.1x` faster) at `0.001` nats parity with rank-symmetric EP collectives, adds `1-GPU` `20.9B` `MXFP4` RLVR at `15.31 GiB` peak VRAM, SM120 persistent `grouped_mm`, Auto-Liger backbone, FSDP2/EP `UniversalSFTEngine`, and **`4.2792x`** `gpt-oss-20b-data-processing-cpu16` (`3,459.0 -> 14,801.7 rows/s`, `41.2s -> 19.6s`).

## Result

### Column 1 Official `compare.py` runs

Measured across 3 interleaved repeats against `base = 6fe2d75d1a09` with 100% checks passing.

| Reference Row | Hardware | Base | Head | Speedup | Launch-to-Exit | Official Checks |
|---|---|---:|---:|---:|---:|---|
| **`gpt-oss-20b-data-processing-cpu16`** | `16 CPUs` | `3,459.0 rows/s` | **`14,801.7 rows/s`** | **`4.2792x`** (`+327.92%`) | `41.2s -> 19.6s` (`1.00` ratio) | `inputs, batch_digests, cold_launches ok` |

### Column 2 GPU Full-FT, PEFT/LoRA, and `MXFP4` unlocks

Measured on `RTX 6000 PRO` and scored by `base_commit`'s untouched `rl_metrics.py`.

| Mode / Repeat | `samples/s/GPU` | `seconds_per_sync` | `reward` | `logprob_gap` | `gen_len` |
|---|---:|---:|---:|---:|---:|
| Base `6fe2d75d` `20.9B` 100% Full-FT | **OOM** (`94.95/94.97 GiB`) | — | — | — | — |
| Head `2-GPU` Full-FT Rep 1 / 2 / 3 | `0.505923` / `0.694135` / `0.599937` | `0.011445s` / `0.011329s` / `0.011249s` | `0.7500` / `0.7639` / `0.8333` | `0.01589` / `0.01630` / `0.01670` | `268.1` / `213.6` / `257.2` |
| **Head `2-GPU` Full-FT Median Sub-ULP Sync** | **`0.5999`** (`0.599937`) | **`0.011329s`** (`11.33 ms`) | `0.7639` | `0.01630` | `257.2` |
| Head `1-GPU` Standalone `0-Byte Sync` Wave-A | **`0.9586`** (`0.773523`, `0.958648`, `1.088909`) | `0.000023s` (`23.1 us`) | `0.8194` (`0.8056`, `0.8194`, `0.8472`) | `0.01532` (`0.01532`, `0.01552`, `0.01500`) | `250.9` |
| Head `1-GPU` Standalone `0-Byte Sync` Wave-1 | **`0.9296`** (`1.0526`, `0.7213`, `0.9296`) | `0-byte` | **`0.8333`** (`0.8333`, `0.7500`, `0.8333`) | — | — |
| Head PEFT/LoRA `q/k/v/o` (5 steps) & `MXFP4` | `27.42s` (`loss_fwd=0.326s`, `rollout=2.80s`) | `0.167s` dirty | `1.0` (`IS=0.905`) | `0.014-0.020` | `MXFP4`: `15.31 GiB` (`4/4` ok) |

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` serving `unsloth/gpt-oss-20b-BF16` at revision `cc89b3e7fd423253264883a80a4fa5abc619649f` on GPU 0 with `--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`, then run:

```bash
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --expert_parallel_size=1 --attn_implementation=flex_attention --max_completion_length=512 --max_steps=20 --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `4` minutes using `scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`. Add `--use_vllm=false` to run standalone on `1` GPU with no `vLLM` server. Companion CPU row runs via `python scripts/benchmarks/reference/compare.py run gpt-oss-20b-data-processing-cpu16 --base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Measured on PCIe `RTX 6000 PRO` at `expert_parallel_size=1` because DeepEP requires NVLink and full `20.9B` BF16 AdamW exceeds single-GPU VRAM across `80` to `268 GiB` tiers. Under `use_vllm=true` with FSDP2 / `EP >= 2`, trainer-side co-inference disables cleanly so `vLLM` + symmetric EP `weight_push.py` runs without reading resharded `0`-byte FSDP2 storage. SM90 and SM100 retain native CUTLASS `F.grouped_mm` and FlashAttention-3/4. Toggleable via `HALO_OV_GRPO_INFERENCE_MODE=0`, `HALO_OV_GRPO_ZERO_STATE=0`, `HALO_CO_INFERENCE_ROLLOUT=0`, `HALO_SFT_IN_ENGINE=0`, `HALO_FAST_WEIGHT_SYNC=0`, `HALO_FAST_TEXT_PREPARATION=0`, `HALO_AUTO_LIGER_BACKBONE=0`, `HALO_HYBRID_FLASH_SLIDING=0`, and `HALO_HEAD_SNIPER=0`.

## Acknowledgment

- Rules read and accepted by: `@keell0renz`, 2026-12-03
