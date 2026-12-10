# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it` at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
- Category: `other` covering `100%` Full-FT and PEFT/LoRA `25.8B` Gemma 4 Online GRPO unlock on `RTX 6000 PRO` (`0.5882 samples/s/GPU` on 2 GPUs, `0.2557` on 1 GPU at `89.6%` GSM8K) plus `4.4167x` official `gemma4-26b-a4b-data-processing-cpu16`
- Team lead: `@keell0renz`
- Branch of the public fork that holds the final code: `opt-gemma`

## What changed and why

1. **Universal `100% torch.inference_mode()` OV-GRPO + Stage-3 Checkpointing Elimination + Sub-ULP Dirty Tracking** in `halo/trainers/grpo/in_engine/universal_ov_grpo.py`, `halo/trainers/grpo/in_engine/universal_generator.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`, and `halo/trainers/grpo/offline/trainer.py`:
   - Runs Stage 1 backbone inside `torch.inference_mode()` caching only layer boundaries and Gemma-4 cross-layer `shared_kv_states`, Stage 2 `16k`-vocab-tiled `262k` softcapped (`softcap=30.0`) `lm_head` GRPO+IS pullback, and Stage 3 top-down single-layer reverse pullback with checkpointing suspended and exact `shared_kv_states` and `per_layer_input` gradients.
   - Under `100%` Full-FT with `0` frozen layers, trust-region clamped BF16 Philox sub-ULP stochastic rounding holds `0 MB` AdamW state vs roughly `260 GB` needed in stock `base_commit`, tracks GPU bit flips (`out != w`), and short-circuits zero-variance groups cleanly.
   - Under PEFT/LoRA (`use_peft=true`), runs on the same `UniversalOVGRPOEngine` at `zero_state=False` with exact `AdamW` updates, `StaticFlashKVCache`, adaptive `K=4..16` prompt-span drafting, certified `HeadSniper` greedy decode, and standalone `use_vllm=false` `0-byte sync` RL.
2. **SM120 Persistent Triton `grouped_mm`, Hybrid Sliding Flash & Global Block-Diagonal Attention, & Auto-Liger** in `halo/kernels/grouped_mm.py`, `halo/models/attention/sdpa_flex_sliding.py`, and `halo/model_loading/parallel/loader.py`:
   - Replaces 128 serial `aten::mm` launches per MoE call across 30 layers on SM120, guards SM100 FlexAttention tile options on `99 KiB` SM120 cards, routes `head_dim <= 256` sliding layers through SKU-matched varlen FlashAttention with exact `(W - 1, 0)` causal windows, isolates packed documents on global `sliding_window=None` layers via cached `cu_seq_lens_q` block-diagonal masks, and applies Auto-Liger fused RMSNorm/RoPE/SwiGLU.
3. **Sub-ULP Incremental Async `weight_sync`, FSDP2/EP `UniversalSFTEngine`, & `4.4167x` Data-Processing** in `halo/trainers/grpo/rollout/weight_push.py`, `halo/weight_sync/`, `halo/trainers/sft_in_engine.py`, and `halo/data/`:
   - Cuts `52 GB` Full-FT weight sync from `1.9659s` full push down to **`0.026641s`** (`26.64 ms`, `73.8x` faster) at `0.002` nats parity, and speeds up `gemma4-26b-a4b-data-processing-cpu16` by **`4.4167x`** (`3,023.2 -> 13,352.9 rows/s`, `46.4s -> 21.2s`, `warm-up/median = 1.00`, all checks ok).

## Result

### Column 1 Official `compare.py` runs

Measured across 3 interleaved repeats against `base = 6fe2d75d1a09` with 100% checks passing.

| Reference Row | Hardware | Base | Head | Speedup | Launch-to-Exit | Official Checks |
|---|---|---:|---:|---:|---:|---|
| **`gemma4-26b-a4b-data-processing-cpu16`** | `16 CPUs` | `3,023.2 rows/s` | **`13,352.9 rows/s`** | **`4.4167x`** (`+341.67%`) | `46.4s -> 21.2s` (`1.00` ratio) | `inputs, batch_digests, cold_launches ok` |

### Column 2 GPU Full-FT and PEFT/LoRA unlocks

Measured on `RTX 6000 PRO` and scored by `base_commit`'s untouched `rl_metrics.py`.

| Mode / Repeat | `samples/s/GPU` | `seconds_per_sync` | `reward` | `logprob_gap` | `gen_len` |
|---|---:|---:|---:|---:|---:|
| Base `6fe2d75d` `25.8B` 100% Full-FT | **OOM** (`94.78/94.97 GiB`) | — | — | — | — |
| Head `2-GPU` Full-FT Rep 1 / 2 / 3 | `0.582821` / `0.588228` / `0.593186` | `0.026417s` / `0.026641s` / `0.026914s` | `0.1806` / `0.1806` / `0.1806` | `0.00752` / `0.00743` / `0.00762` | `245.9` / `246.0` / `245.2` |
| **Head `2-GPU` Full-FT Median Sub-ULP Sync** | **`0.5882`** (`0.588228`, CV `0.88%`) | **`0.026641s`** (`26.64 ms`) | `0.1806` | `0.00752` | `245.9` |
| Head `1-GPU` Standalone `0-Byte Sync` Full-FT | **`0.2557`** | `0-byte` | **`0.8958`** (`89.6%`) | — | — |
| Head `2-GPU` PEFT/LoRA `q/k/v/o` (5 steps) | `49.45s` (`softcap=30.0`) | `0.002` nats parity | — | — | — |

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` serving `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` on GPU 0 with `--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`, then run:

```bash
HALO_FLEX_SLIDING=0 CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --model_name_or_path=google/gemma-4-26B-A4B-it --model_revision=4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --attn_implementation=sdpa --moe_balancing=none --expert_parallel_size=1 --max_completion_length=256 --use_chunked_grpo_logprobs=true --max_steps=20 --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `4` minutes using `scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`. Companion CPU row runs via `python scripts/benchmarks/reference/compare.py run gemma4-26b-a4b-data-processing-cpu16 --base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Measured on `2x` PCIe `RTX 6000 PRO` at `expert_parallel_size=1` because DeepEP requires NVLink and `16` pinned CPUs for data processing. SM90 and SM100 retain native CUTLASS `F.grouped_mm` and SM100 FlexAttention tile options while auto-engaging zero-state Philox SR whenever unsharded AdamW exceeds device VRAM. Toggleable via `HALO_OV_GRPO_INFERENCE_MODE=0`, `HALO_OV_GRPO_ZERO_STATE=0`, `HALO_CO_INFERENCE_ROLLOUT=0`, `HALO_SFT_IN_ENGINE=0`, `HALO_SM120_TRITON_GROUPED_MM=0`, `HALO_FAST_WEIGHT_SYNC=0`, `HALO_FAST_TEXT_PREPARATION=0`, `HALO_AUTO_LIGER_BACKBONE=0`, `HALO_HYBRID_FLASH_SLIDING=0`, and `HALO_HEAD_SNIPER=0`.

## Acknowledgment

- Rules read and accepted by: `@keell0renz`, 2026-12-02
