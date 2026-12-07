# Submission

## Track

- Track: `opt-meta`
- Model: `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`)
- Category (optimization tracks): `other` (100% Full-FT & PEFT/LoRA `29.8B` dense Muse-Glimmer-30B Online/Offline GRPO unlock on `2x RTX 6000 PRO` + `3.2943x` data-processing & `3.1002x` tokenization)
- Reference row (optimization tracks): `muse-glimmer-30b-weight-sync-fsdp2` (plus `muse-glimmer-30b-data-processing-cpu16` and `muse-glimmer-30b-tokenization-cpu16`)
- Best-use tracks: none
- Team lead: `@keell0renz`
- Branch of the public fork that holds the final code: `opt-meta`

## What changed and why

1. **Universal `100% torch.inference_mode()` OV-GRPO + Sub-ULP Bit-Flip Tracking + Live 50/50 Co-Inference (`halo/trainers/grpo/in_engine/universal_ov_grpo.py`, `halo/trainers/grpo/in_engine/universal_generator.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`, `halo/trainers/grpo/offline/trainer.py`):**
   - **Zero global autograd graph** across all 52 dense layers (`embed_norm`, `16k`-vocab-tiled `202k` `MuseHeadTransform` with `logit_scale=0.1961` and `softcap=20.0`, intra-layer checkpointing suspended during single-layer reverse pullback).
   - **100% Full-FT (`0` frozen layers, all `29,776,626,688` dense params trainable):** Trust-region clamped unbiased BF16 Philox sub-ULP stochastic rounding frees `0 MB` AdamW state and tracks GPU BF16 bit flips (`out != w`), unlocking `29.8B` dense Full-FT on `1x 96 GiB RTX 6000 PRO` where `base_commit` OOMs at `94.78/94.97 GiB` (and stock `rows.yaml` required `191.7 GiB/GPU` across `2x B300`).
   - **PEFT/LoRA (`use_peft=true`, arbitrary target modules):** Executes on the same `UniversalOVGRPOEngine` (`zero_state=False`) with exact `AdamW` updates, dirty co-load sync (`0.619s`), and live 50/50 co-inference (including standalone `use_vllm=false` `0-byte sync` RL).
2. **Sub-ULP Incremental Async `weight_sync` & `UniversalSFTEngine` (`halo/trainers/grpo/rollout/weight_push.py`, `halo/weight_sync/`, `halo/trainers/sft_in_engine.py`):** Slashes median dense weight sync from `2.3939s` (`59.6 GB` full push) to **`0.024460s` (`24.46 ms`, `97.9x` faster)** with exact **`0.000` nats** weight-sync parity.
3. **`3.2943x` C++17 OpenMP Segment-Tree BFD Data-Processing & `3.1002x` Zero-`PyLong` `gigatoken` Tokenization (`halo/data/`):** Verified bit-identical across all official `compare.py run` checks (`inputs`, `batch_digests`, `cold_launches`).

## Result

- **Headline `100% Full-FT` (`0` frozen layers, zero custom env vars, `samples/s/GPU`):** `base_commit` **OOMs on step 1** (`94.78/94.97 GiB`; stock `rows.yaml` needed `191.7 GiB/GPU` on `2x B300`) -> **`0.1591 samples/s/GPU`** median across 3 fresh-`vLLM` repeats (`0.178439`, `0.151504`, `0.159197`; `+24.5%` over full-push `0.1279`), `2x RTX 6000 PRO`, `meta-models/Muse-Glimmer-30B`, `openai/gsm8k` (`main`), 20 steps, seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.
- **Sub-ULP Dense Weight Sync (`seconds_per_sync`):** **`0.024460s` (`24.46 ms`)** median (`0.024460s`, `0.024879s`, `0.024359s` vs `2.3939s` full `59.6 GB` push — `97.9x` faster, `0.000` nats parity).
- **Verified RL Quality (`rl_metrics.py` across all 3 repeats):** `reward` median `0.4028` (`0.7361`, `0.4028`, `0.2500`), `logprob_gap` median `0.00686` (`0.00864`, `0.00686`, `0.00439`), `generation_length` median `252.60` (`197.79`, `253.81`, `252.60`).
- **PEFT/LoRA GPU Verification (`--use_peft=true --lora_r=16 --lora_alpha=32 --lora_target_modules=q_proj,k_proj,v_proj,o_proj --max_steps=5`):** Executes in `91.75s` (`loss_fwd` `1.131s`, dirty sync `0.619s`, step-5 `reward` `0.5`, `grad_norm` `1.164`, `0.000` nats parity).
- **Companion Official `compare.py run` CPU Benchmarks:** **`3.2943x`** (`+229.43%`, `4,567.5` -> `15,046.6 rows/s`, `35.2s` -> `19.9s`) on `muse-glimmer-30b-data-processing-cpu16`; **`3.1002x`** (`+210.02%`, `4,789,205.8` -> `14,847,320.1 text-tokens/s`, `35.0s` -> `20.3s`) on `muse-glimmer-30b-tokenization-cpu16`.

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` serving `meta-models/Muse-Glimmer-30B` (`--revision 1297fd7dfeac4598948a5d15886968435c81c2b7`) on GPU 0 (`--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser muse_glimmer --reasoning-parser muse_glimmer --chat-template /jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja`), then run (zero custom env vars):

```bash
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/muse-glimmer-30b-weight-sync-fsdp2.yaml --max_completion_length=256 --max_steps=20 --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `8` minutes (`scripts/benchmarks/reference/configs/muse-glimmer-30b-weight-sync-fsdp2.yaml`). Companion CPU rows: `python scripts/benchmarks/reference/compare.py measure muse-glimmer-30b-data-processing-cpu16` and `muse-glimmer-30b-tokenization-cpu16`.

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Measured on 2x PCIe `RTX 6000 PRO` (GPU 0 `vLLM` rollout server + GPU 1 single-rank trainer). Toggleable via `HALO_OV_GRPO_INFERENCE_MODE=0`, `HALO_OV_GRPO_ZERO_STATE=0`, `HALO_CO_INFERENCE_ROLLOUT=0`, `HALO_SFT_IN_ENGINE=0`, `HALO_FAST_WEIGHT_SYNC=0`, and `HALO_FAST_TEXT_PREPARATION=0`.

## Acknowledgment

- Rules read and accepted by: `@keell0renz`, 2026-12-02
