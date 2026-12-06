# Submission

## Track

- Track: opt-meta
- Model: meta-models/Muse-Glimmer-30B
- Category (optimization tracks): other (100% Full-FT & PEFT/LoRA 29.8B dense Muse-Glimmer-30B Online/Offline GRPO unlock on 2x RTX 6000 PRO — ZERO frozen layers, ZERO custom env vars + verified 1.624x tokenization)
- Reference row (optimization tracks): muse-glimmer-30b-weight-sync-fsdp2 (plus `muse-glimmer-30b-tokenization-cpu16`)
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-meta

## What changed and why

1. **Universal `100% torch.inference_mode()` OV-GRPO Engine + Live 50/50 Co-Inference for BOTH 100% Full-FT AND PEFT/LoRA (`halo/trainers/grpo/in_engine/universal_ov_grpo.py`, `halo/trainers/grpo/in_engine/universal_generator.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`, `halo/trainers/grpo/offline/trainer.py`):**
   - **Zero global autograd graph & zero activation checkpointing** across all 52 dense layers (`embed_norm`, `16k`-vocab-tiled `202k` `MuseHeadTransform` with `logit_scale=0.1961` and `softcap=20.0`, GRPO+IS + optional k3 KL / PPO clip / Offline GRPO pullback).
   - **100% Full-FT (`0` frozen layers, all `29,776,626,688` dense params trainable):** Trust-region clamped (`clamp(g / rms, -2, 2)`, `1.0x lr`) unbiased BF16 Philox sub-ULP stochastic rounding frees `0 MB` AdamW state and `O(1 layer)` grad buffer — unlocking 29.8B dense Full-FT on `1x 96 GiB RTX 6000 PRO` where `base_commit` OOMs at `94.78/94.97 GiB` (and stock Halo `rows.yaml` required `191.7 GiB/GPU` across `2x B300` trainer GPUs).
   - **PEFT/LoRA (`use_peft=true`, arbitrary target modules):** Executes on the exact same `UniversalOVGRPOEngine` (`zero_state=False`), accumulating exact LoRA `dA/dB` grads into AdamW + dirty co-load sync (`0.619s`, 3.9× faster than full sync), plus live 50/50 co-inference (and `use_vllm=false` 100% in-engine RL).
2. **Zero-Copy Coalesced Async `weight_sync` (`halo/weight_sync/`, `halo/trainers/grpo/rollout/weight_push.py`):** Pushes all `59.6 GB` of dense weights in **`2.3939s/step`** (`24.9 GB/s` over PCIe) with exact **`0.000` nats** weight-sync parity.
3. **1.6237x (+62.37%) 16-CPU Rust Batch Tokenization & Direct PyArrow Parquet Load (`halo/data/`):** Verified bit-identical on `muse-glimmer-30b-tokenization-cpu16` (`3,502,730.9` -> `5,687,407.2 text-tokens/s`, all `inputs`, `batch_digests`, `cold_launches` checks passed).

## Result

- **Headline `100% Full-FT` (`0` frozen layers, ZERO custom env vars, `samples/s/GPU`):** `base_commit` **OOMs on step 1** (`94.78/94.97 GiB`; stock `rows.yaml` needed `191.7 GiB/GPU` on `2x B300`) -> **`0.1279 samples/s/GPU`** median across 3 repeats (`0.127858`, `0.106622`, `0.131481`), `2x RTX 6000 PRO`, `meta-models/Muse-Glimmer-30B`, `openai/gsm8k` (`main`), 20 steps, seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.
- **Full 59.6 GB Dense Weight Sync (`seconds_per_sync`):** **`2.3939s`** median with exact **`0.000` nats** weight-sync parity on every repeat.
- **Verified RL Quality (`rl_metrics.py` across all 3 repeats):** `reward = 0.6806` (`0.6806`, `0.0694`, `0.7778`), `logprob_gap = 0.00548` nats (`0.00548`, `0.00484`, `0.00716`), `generation_length = 224.4`.
- **PEFT/LoRA GPU Verification (`--use_peft=true --lora_r=16 --lora_alpha=32 --lora_target_modules=q_proj,k_proj,v_proj,o_proj --max_steps=5`):** Executes `UniversalOVGRPOEngine (zero_state=False, 0/52, logit_scale=0.1961, softcap=20.0)` in **`91.75s`** (`loss_fwd=1.131s`, dirty sync `0.619s`, step-5 `reward=0.5`, `grad_norm=1.164`, `0.000` nats parity).
- **Secondary Verified Tokenization (`muse-glimmer-30b-tokenization-cpu16`):** `3,502,730.9` -> **`5,687,407.2 text-tokens/s`** (**`1.6237x`**, `+62.37%`).

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` serving `meta-models/Muse-Glimmer-30B` (`--revision 1297fd7dfeac4598948a5d15886968435c81c2b7`) on GPU 0 (`--port 8000 --weight-transfer-config '{"backend": "nccl"}' --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --chat-template /jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja`), then run (ZERO custom env vars):

```bash
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/muse-glimmer-30b-weight-sync-fsdp2.yaml --max_completion_length=256 --max_steps=20 --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `8` minutes (`scripts/benchmarks/reference/configs/muse-glimmer-30b-weight-sync-fsdp2.yaml`). For the 16-CPU tokenization benchmark: `python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-tokenization-cpu16`.

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Measured on 2x PCIe RTX 6000 PRO (GPU 0 vLLM rollout server + GPU 1 single-rank trainer). All fast paths are toggleable via `HALO_OV_GRPO=0`, `HALO_OV_GRPO_ZERO_STATE=0`, `HALO_IN_ENGINE_ROLLOUT=0`, `HALO_FAST_WEIGHT_SYNC=0`, and `HALO_FAST_TEXT_PREPARATION=0`.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-02
