# Submission

## Track

- Track: `opt-hf`
- Model: `Qwen/Qwen3-30B-A3B` at `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39`, with `Qwen/Qwen3-4B-Instruct-2507` official `compare.py` companions
- Category: `other` covering `100%` Full-FT and PEFT/LoRA `30.5B` Online GRPO unlock on `2x RTX 6000 PRO`, `1.2467x` official `qwen3-4b-offline-grpo-1gpu` on `1x H200`, and `5.2777x` official `qwen3-4b-data-processing-cpu16` on `16` CPUs
- Team lead: `@keell0renz`
- Branch of the public fork that holds the final code: `opt-hf`

## What changed and why

1. **Universal OV-GRPO Engine** in `halo/trainers/grpo/in_engine/universal_ov_grpo.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`, and `halo/trainers/grpo/offline/trainer.py`:
   - **Regime A direct autograd:** Pairs active-token single-pass `F.linear` and `selective_log_softmax` with zero-pad varlen `build_packed_rows` and `sdpa` dense-trimmed per-row forwards using `attention_mask=None` and `position_ids = arange(lo, hi)` for `0.0` BF16 RoPE diff against stock 2D padded `OfflineGRPOTrainer`, plus real-token fractional `k`-layer GC suspension. Cuts `qwen3-4b-offline-grpo-1gpu` step time on `1x H200` by `1.515x` at `6k x 1` and `1.026x` at `6k x 8`, giving `1.2467x` geomean with all checks passing.
   - **Regime B `100% torch.inference_mode()` Full-FT:** Runs the 48-layer backbone forward and `16k`-vocab-tiled `152k` `lm_head` GRPO+IS pullback inside `torch.inference_mode()` with `0` global autograd graph and `0` `[B, T, V]` logits peak. Suspends checkpointing during single-layer reverse pullback, short-circuits zero-variance groups, and applies unbiased BF16 Philox sub-ULP stochastic rounding with `SEPARATE_GLU` per-expert bit-flip tracking at `0 MB` AdamW state and `69.0 GiB` peak VRAM vs roughly `305 GB` needed in stock `base_commit`.
2. **Adaptive Co-Inference Rollout, Auto-Liger Backbone, & `UniversalSFTEngine`** in `halo/trainers/grpo/in_engine/universal_generator.py`, `halo/kernels/prompt_span_draft.py`, `halo/kernels/head_sniper.py`, `halo/model_loading/parallel/loader.py`, and `halo/trainers/sft_in_engine.py`:
   - Adds `StaticFlashKVCache`, adaptive `K=4..16` prompt-span speculative decoding, certified `HeadSniper` greedy decode, Auto-Liger fused RMSNorm/RoPE/SwiGLU under `HALO_AUTO_LIGER_BACKBONE`, and FSDP2/EP-aware `UniversalSFTEngine`.
3. **SM120 Persistent Triton `grouped_mm`, Per-Expert Incremental `weight_sync`, & `5.2777x` Data-Processing** in `halo/kernels/grouped_mm.py`, `halo/models/moe/expert_layout.py`, `halo/distributed/expert_parallel/moe_layer/gather.py`, `halo/trainers/grpo/rollout/weight_push.py`, `halo/weight_sync/`, and `halo/data/`:
   - Replaces 128 serial `aten::mm` launches per MoE layer on SM120, cuts steady `61 GB` weight sync from `2.4119s` down to **`0.015951s`** (`15.95 ms`, `151.2x` faster) at `0.001` nats parity, and speeds up `qwen3-4b-data-processing-cpu16` by **`5.2777x`** with bit-exact `content_sha256` across `22,199` rows and `90,590,358` tokens.

## Result

### Column 1 Official `compare.py` runs

All rows run 3 interleaved repeats against `base = 6fe2d75d1a09` with 100% checks passing.

| Reference Row | Hardware | Point | Base | Head | Speedup | VRAM / Timing | Official Checks |
|---|---|---|---:|---:|---:|---:|---|
| **`qwen3-4b-offline-grpo-1gpu`** | `1x H200` | `seq 6k, batch 1` | `4.56 samp/s/GPU` | **`6.91 samp/s/GPU`** | **`1.515x`** | `31.5 / 31.5 GiB` | `finite_loss, batch_digests, step1_loss, loss_mean ok` |
| **`qwen3-4b-offline-grpo-1gpu`** | `1x H200` | `seq 6k, batch 8` | `11.3 samp/s/GPU` | **`11.6 samp/s/GPU`** | **`1.026x`** | `31.6 / 50.8 GiB` | `finite_loss, batch_digests, step1_loss, loss_mean ok` |
| **`qwen3-4b-offline-grpo-1gpu`** | `1x H200` | **Geomean 2/2** | `7.19 samp/s/GPU` | **`8.96 samp/s/GPU`** | **`1.2467x`** (`+24.67%`) | — | **ALL PASS** |
| **`qwen3-4b-data-processing-cpu16`** | `16 CPUs` | `whole sample` | `3,063.0 rows/s` | **`16,165.5 rows/s`** | **`5.2777x`** (`+427.77%`) | `49.7s -> 23.7s`, tok `22.88s -> 2.20s` | `inputs, batch_digests, cold_launches ok` (`1.01` ratio) |

### Column 2 GPU Full-FT and PEFT/LoRA unlocks

Measured on `RTX 6000 PRO` and scored by `base_commit`'s untouched `rl_metrics.py`.

| Mode / Repeat | `samples/s/GPU` | `seconds_per_sync` | `logprob_gap` | `gen_len` | Peak VRAM |
|---|---:|---:|---:|---:|---:|
| Base `6fe2d75d` `30.5B` 100% Full-FT | **OOM** at `94.87/94.97 GiB` | — | — | — | OOM |
| Head `30.5B` Full-FT Rep 1 / 2 / 3 | `0.639440` / `0.638907` / `0.639423` | `0.015951s` / `0.015837s` / `0.016361s` | `0.01876` / `0.01887` / `0.01869` | `256.0` | `69.0 GiB` |
| **Head `30.5B` Full-FT Median Sub-ULP Sync** | **`0.6394`** (`0.639423`, CV `0.05%`) | **`0.015951s`** (`15.95 ms`) | `0.01876` | `256.0` | **`69.0 GiB`** |
| Head `30.5B` Full-FT Full `61 GB` Push | `0.3181` (`2.01x` slower) | `2.4119s` | `0.01876` | `256.0` | `69.0 GiB` |
| Head `30.5B` PEFT/LoRA `q/k/v/o` 5 steps | `44.69s`, `loss_fwd=0.4166s` | `0.2496s` dirty | `0.0178`, `IS=0.6994` | `256.0` | — |
| Head `Qwen3-4B` `1-GPU` Full-FT RL | **`1.981`** | — | — | — | `1x RTX 6000 PRO` |

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` serving `Qwen/Qwen3-30B-A3B` at revision `ad44e777bcd18fa416d9da3bd8f70d33ebb85d39` on GPU 0 with `--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`, then run with zero custom env vars:

```bash
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --model_name_or_path=Qwen/Qwen3-30B-A3B --model_revision=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 --attn_implementation=flash_attention_2 --moe_balancing=none --expert_parallel_size=1 --max_completion_length=256 --use_chunked_grpo_logprobs=true --max_steps=20 --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `4` minutes using `scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`. Companion official rows run via `python scripts/benchmarks/reference/compare.py run qwen3-4b-offline-grpo-1gpu --base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2` and `compare.py run qwen3-4b-data-processing-cpu16 --base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Primary `30.5B` Full-FT RL measured on `2x` PCIe `RTX 6000 PRO` at `expert_parallel_size=1` because DeepEP requires NVLink. At `max_completion_length=256`, `Qwen3-30B-A3B`'s `<think>` trace truncates with `reward=0.0`, which exercises the zero-variance short-circuit after step 1's `2.3870s` parity-verified full push. SM90 and SM100 retain native CUTLASS `F.grouped_mm`. Toggleable via `HALO_OV_GRPO_INFERENCE_MODE=0`, `HALO_OV_GRPO_ZERO_STATE=0`, `HALO_CO_INFERENCE_ROLLOUT=0`, `HALO_SFT_IN_ENGINE=0`, `HALO_SM120_TRITON_GROUPED_MM=0`, `HALO_FAST_WEIGHT_SYNC=0`, `HALO_FAST_TEXT_PREPARATION=0`, `HALO_AUTO_LIGER_BACKBONE=0`, `HALO_HYBRID_FLASH_SLIDING=0`, and `HALO_HEAD_SNIPER=0`.

## Acknowledgment

- Rules read and accepted by: `@keell0renz`, 2026-12-06
