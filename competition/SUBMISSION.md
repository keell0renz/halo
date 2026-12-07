# Submission

## Track

- Track: `opt-gpt-oss`
- Model: `unsloth/gpt-oss-20b-BF16` at `cc89b3e7fd423253264883a80a4fa5abc619649f`
- Category: `other` covering `100%` Full-FT and PEFT/LoRA `20.9B` Online and Offline GRPO unlock on `RTX 6000 PRO` with zero frozen layers and zero custom env vars
- Reference row: none; uses `gpt-oss-20b-online-grpo-ep2` config without `--unfreeze_layers_patterns`, scored with `base_commit`'s untouched `rl_metrics.py`
- Best-use tracks: none
- Team lead: `@keell0renz`
- Branch of the public fork that holds the final code: `opt-gpt-oss`

## What changed and why

1. **`100% torch.inference_mode()` OV-GRPO + Sub-ULP Bit-Flip Tracking + Zero-Variance Short-Circuit** in `halo/trainers/grpo/in_engine/gptoss_ov_grpo.py`, `halo/trainers/grpo/in_engine/universal_ov_grpo.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`, and `halo/trainers/grpo/offline/trainer.py`:
   - Runs a single zero-padding `100% torch.inference_mode()` forward, `16k`-vocab-tiled `201k` `lm_head` GRPO+IS pullback supporting k3 KL, PPO clip, and Offline GRPO, and top-down single-layer reverse pullback with `0` global autograd graph and `0` activation-checkpointing recomputation.
   - Under `100%` Full-FT with `0` frozen layers, trust-region clamped BF16 Philox sub-ULP stochastic rounding holds `0 MB` AdamW state, saving roughly `209 GB`, and tracks exact BF16 bit flips (`out != w`) on GPU via `changed_flag_out` and `per_expert_changed_out`, writing only flipped elements to DRAM and bumping `_version` strictly on changed parameters. Zero-variance groups short-circuit all 24 layer VJPs cleanly.
   - Under PEFT/LoRA with `use_peft=true`, runs on the same `inference_mode` OV-GRPO engine at `zero_state=False` with exact `AdamW` updates and dirty co-load sync.
2. **50/50 CUDA-Graphed Co-Inference & Standalone `use_vllm=false` `0-Byte Sync` RL** in `halo/trainers/grpo/in_engine/gptoss_generator.py`, `halo/trainers/grpo/in_engine/universal_generator.py`, `halo/kernels/gptoss_fast_moe.py`, and `halo/kernels/gptoss_sink_attn.py`:
   - Captures static `CUDAGraph` decode and verify steps over live trainer weights whose `data_ptr()` stays invariant across steps to split rollouts 50/50 with GPU 0 `vLLM`, or run standalone `1-GPU` RL via `--use_vllm=false` with `0` bytes synced over PCIe.
3. **Sub-ULP Incremental Weight Sync & Foundational Kernels** in `halo/trainers/grpo/rollout/weight_push.py`, `halo/weight_sync/`, `halo/kernels/grouped_mm.py`, `halo/trainers/sft_in_engine.py`, and `halo/data/`:
   - Cuts `100%` Full-FT `vLLM` weight sync from `1.7577s` for a `40.2 GB` full push down to **`0.011329s`** (`11.33 ms`, `155.1x` faster) with `0.001` nats parity, alongside `1-GPU` `20.9B` `MXFP4` RLVR at `15.31 GiB` peak VRAM, SM120 persistent `grouped_mm`, `UniversalSFTEngine`, and `gigatoken` + C++17 OpenMP BFD preparation.

## Result

- **Primary `2-GPU` `100% Full-FT` with `use_vllm=true`, `gpus=2`, and zero custom env vars:** `base_commit` OOMs on step 1 at `94.95/94.97 GiB` in `AdamWBF16` -> **`0.5999 samples/s/GPU`** median across `0.505923`, `0.694135`, `0.599937`; **`0.011329s`** (`11.33 ms`) median weight sync across `0.011445s`, `0.011329s`, `0.011249s` vs `1.7577s` full `40.2 GB` push (`155.1x` faster, `0.001` nats parity); `reward` median `0.7639` across `0.7500`, `0.7639`, `0.8333`; `logprob_gap` median `0.01630` across `0.01589`, `0.01630`, `0.01670`; `generation_length` median `257.2` across `268.1`, `213.6`, `257.2`, 20 steps, seed `42`.
- **Companion `1-GPU` Standalone `0-Byte Sync` `100% Full-FT` with `--use_vllm=false` and `gpus=1`:** **`0.9586 samples/s/GPU`** median across `0.773523`, `0.958648`, `1.088909`, sync `0.000023s` (`23.1 us`), `reward` median `0.8194` across `0.8056`, `0.8194`, `0.8472`, `logprob_gap` median `0.01532` across `0.01532`, `0.01552`, `0.01500`, `generation_length` median `250.9`.
- **PEFT/LoRA & `MXFP4` Verification:** PEFT/LoRA on `q/k/v/o` over 5 steps completes in `27.42s` with `loss_fwd` `0.326s`, rollout `2.80s`, dirty sync `0.167s`, `reward` `1.0`, IS ratio `0.905`, and `logprob_gap` `0.014-0.020`; `1-GPU` `20.9B` `MXFP4` RLVR completes in `15.31 GiB` peak VRAM across all 4 checks.

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` serving `unsloth/gpt-oss-20b-BF16` at revision `cc89b3e7fd423253264883a80a4fa5abc619649f` on GPU 0 with `--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`, then run:

```bash
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --expert_parallel_size=1 --attn_implementation=flex_attention --max_completion_length=512 --max_steps=20 --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `4` minutes using `scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`. Add `--use_vllm=false` to run standalone on `1` GPU with no `vLLM` server.

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Measured on PCIe `RTX 6000 PRO` at `expert_parallel_size=1` because DeepEP requires NVLink and full `20.9B` BF16 AdamW exceeds single-GPU VRAM across `80` to `268 GiB` tiers. SM90 and SM100 retain native CUTLASS `F.grouped_mm` and FlashAttention-3/4 while auto-engaging zero-state Philox SR whenever unsharded AdamW exceeds VRAM. Toggleable via `HALO_OV_GRPO_INFERENCE_MODE=0`, `HALO_OV_GRPO_ZERO_STATE=0`, `HALO_CO_INFERENCE_ROLLOUT=0`, `HALO_SFT_IN_ENGINE=0`, `HALO_FAST_WEIGHT_SYNC=0`, and `HALO_FAST_TEXT_PREPARATION=0`.

## Acknowledgment

- Rules read and accepted by: `@keell0renz`, 2026-12-03
