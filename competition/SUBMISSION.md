# Submission

## Track

- Track: opt-gpt-oss
- Model: unsloth/gpt-oss-20b-BF16
- Category (optimization tracks): other (100% Full-FT & PEFT/LoRA 20.9B Online/Offline GRPO unlock on 2x RTX 6000 PRO — ZERO frozen layers, ZERO custom env vars)
- Reference row (optimization tracks): none (100% Full-FT `gpt-oss-20b-online-grpo-ep2` without `--unfreeze_layers_patterns`, scored with `base_commit`'s untouched `rl_metrics.py`)
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-gpt-oss

## What changed and why

1. **`100% torch.inference_mode()` OV-GRPO for BOTH 100% Full-FT AND PEFT/LoRA (`halo/trainers/grpo/in_engine/gptoss_ov_grpo.py`, `halo/trainers/grpo/in_engine/universal_ov_grpo.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`, `halo/trainers/grpo/offline/trainer.py`):**
   - **Zero global autograd graph & zero activation-checkpointing recompute:** Single zero-padding `100% torch.inference_mode()` forward + `16k`-vocab-tiled `201k` `lm_head` GRPO+IS (+ optional k3 KL / PPO clip / Offline GRPO) pullback + top-down single-layer reverse pullback.
   - **100% Full-FT (`0` frozen layers, automatic zero-state Philox SR):** Unbiased BF16 Philox sub-ULP stochastic rounding with elementwise trust-region clamping (`clamp(g / rms, -2, 2)`) at `1.0x lr` frees `0 MB` AdamW state (vs `~167 GiB`) and `O(1 layer)` grad buffer (vs `40 GiB`), fitting all `20.9B` trainable parameters on 1x `96 GiB` RTX 6000 PRO with zero custom env vars.
   - **PEFT/LoRA (`use_peft=true`, arbitrary target modules):** Executes on the exact same `100% torch.inference_mode()` OV-GRPO engine (`zero_state=False`), accumulating exact LoRA `dA/dB` grads into AdamW (with `UniversalOVGRPOEngine` fallback for arbitrary target modules / `beta > 0` / Offline GRPO).
2. **50/50 CUDA-Graphed In-Engine Co-Inference (`halo/trainers/grpo/in_engine/gptoss_generator.py`, `halo/trainers/grpo/in_engine/universal_generator.py`, `halo/kernels/gptoss_fast_moe.py`, `halo/kernels/gptoss_sink_attn.py`):**
   - Captures static `torch.cuda.CUDAGraph` decode/verify graphs directly over live trainer weights (`0.000 ms` weight sync on GPU 1, `data_ptr()` invariant across steps) and splits rollouts 50/50 concurrently with GPU 0 vLLM for both Full-FT and LoRA (and supports `use_vllm=false` 100% in-engine RL).
3. **Dirty Co-Load & Zero-Copy Coalesced Async `weight_sync` (`halo/trainers/grpo/rollout/weight_push.py`, `halo/weight_sync/`):**
   - Full `40.2 GB` BF16 push in **`1.7577s/step`** (`0.001` nats parity) for 100% Full-FT and **`0.167s/step`** dirty co-load push for PEFT/LoRA.
4. **Native `MXFP4` (`E2M1` + `UE8M0`) Philox SR & Foundational Kernels (`halo/kernels/lowp/stochastic_rounding.py`, `halo/kernels/grouped_mm.py`, `halo/data/`):**
   - `tests/gpu/kernels/test_gptoss_mxfp4_sr.py` proves 1-GPU full-20.9B `MXFP4` RLVR in **`15.31 GiB`** peak VRAM (`4/4` checks pass).
   - SM120 persistent Triton `grouped_mm` + 16-CPU Rust batch tokenization & direct PyArrow Parquet loading (`halo/data/`).

## Result

- **Headline `100% Full-FT` (`0` frozen layers, ZERO custom env vars, `samples/s/GPU`):** `base_commit` **OOMs on step 1** (`94.95/94.97 GiB` in `AdamWBF16`) -> **`0.3749 samples/s/GPU`** median across 3 repeats (`0.374909`, `0.467968`, `0.305080`), `2x RTX 6000 PRO` (`1` vLLM rollout GPU + `1` Full-FT trainer GPU), `unsloth/gpt-oss-20b-BF16`, `openai/gsm8k` (`main`), 20 steps, seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.
- **Full 40.2 GB Weight Sync (`seconds_per_sync`):** **`1.7577s`** median (`0.001` nats weight-sync parity on every repeat).
- **Verified RL Quality (`rl_metrics.py` across all 3 repeats):** `reward = 0.7778` (`0.7778`, `0.8333`, `0.7222`), `logprob_gap = 0.01606` nats (`0.01552`, `0.01606`, `0.01658`), `generation_length = 236.3`.
- **PEFT/LoRA GPU Verification (`--use_peft=true --lora_r=16 --lora_alpha=32 --lora_target_modules=q_proj,k_proj,v_proj,o_proj --max_steps=5`):** Executes `GptOssOVGRPOEngine (zero_state=False, 0/24)` + 50/50 CUDA-Graph co-inference in **`27.42s`** (`loss_fwd=0.326s`, rollout `2.80s` at 512 tokens, dirty sync `0.167s`, `reward=1.0`, `logprob_gap=0.014-0.020`, `IS_ratio=0.905`).
- **1-GPU Full-20.9B MXFP4 RLVR (`test_gptoss_mxfp4_sr.py`):** **`15.31 GiB`** peak VRAM (`4/4` checks pass).

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` serving `unsloth/gpt-oss-20b-BF16` (`--revision cc89b3e7fd423253264883a80a4fa5abc619649f`) on GPU 0 (`--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching --enable-auto-tool-choice --tool-call-parser hermes`), then run (ZERO custom env vars):

```bash
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --expert_parallel_size=1 --attn_implementation=flex_attention --max_completion_length=512 --max_steps=20 --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `5` minutes (`scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`).

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Measured on 2x PCIe RTX 6000 PRO (GPU 0 vLLM rollout server + GPU 1 single-rank trainer at `expert_parallel_size=1`, since DeepEP requires NVLink and full-20.9B BF16 AdamW exceeds 96 GB single-GPU VRAM). SM90 and SM100 GPUs retain native CUTLASS `F.grouped_mm` and FlashAttention-3/4. All fast paths are toggleable via `HALO_OV_GRPO=0`, `HALO_OV_GRPO_ZERO_STATE=0`, `HALO_IN_ENGINE_ROLLOUT=0`, `HALO_FAST_WEIGHT_SYNC=0`, and `HALO_FAST_TEXT_PREPARATION=0`.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-03
