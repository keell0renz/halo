# Submission

## Track

- Track: `opt-gemma`
- Model: `google/gemma-4-26B-A4B-it` at `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`
- Category: `other` covering `100%` Full-FT and PEFT/LoRA `25.8B` Gemma 4 Online and Offline GRPO unlock on `2x RTX 6000 PRO` with zero frozen layers and zero custom env vars
- Reference row: none; runs `100%` Full-FT without `--unfreeze_layers_patterns`, scored with `base_commit`'s untouched `rl_metrics.py`
- Best-use tracks: none
- Team lead: `@keell0renz`
- Branch of the public fork that holds the final code: `opt-gemma`

## What changed and why

1. **Universal `100% torch.inference_mode()` OV-GRPO + Stage-3 Checkpointing Elimination + Sub-ULP Dirty Tracking** in `halo/trainers/grpo/in_engine/universal_ov_grpo.py`, `halo/trainers/grpo/in_engine/universal_generator.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`, and `halo/trainers/grpo/offline/trainer.py`:
   - Runs Stage 1 backbone in `100% torch.inference_mode()` caching only layer boundary hidden states and Gemma-4 cross-layer `shared_kv_states`, Stage 2 `16k`-vocab-tiled `262k` softcapped (`softcap=30.0`) `lm_head` GRPO+IS pullback supporting k3 KL, PPO clip, and Offline GRPO, and Stage 3 top-down single-layer reverse pullback with intra-layer checkpointing suspended and exact `shared_kv_states` and `per_layer_input` gradients.
   - Under `100%` Full-FT with `0` frozen layers, trust-region clamped BF16 Philox sub-ULP stochastic rounding holds `0 MB` AdamW state vs roughly `260 GB` needed in stock `base_commit` and tracks GPU bit flips (`out != w`) per parameter, short-circuiting zero-variance groups cleanly.
   - Under PEFT/LoRA with `use_peft=true`, executes on the same `UniversalOVGRPOEngine` at `zero_state=False` with exact `AdamW` updates, dirty co-load sync, and adaptive co-inference including standalone `use_vllm=false` `0-byte sync` RL.
2. **SM120 Persistent Triton `grouped_mm` & Safe Sliding FlexAttention** in `halo/kernels/grouped_mm.py` and `halo/models/attention/sdpa_flex_sliding.py`:
   - Replaces PyTorch's SM120 `offs.cpu()` host sync and 128 serial `aten::mm` launches per MoE call across 30 MoE layers with single-launch persistent Triton kernels, and guards SM100 tile options on `99 KiB` SM120 cards.
3. **Sub-ULP Incremental Async `weight_sync`, `UniversalSFTEngine`, & `gigatoken` + C++17 BFD** in `halo/trainers/grpo/rollout/weight_push.py`, `halo/weight_sync/`, `halo/trainers/sft_in_engine.py`, and `halo/data/`:
   - Cuts `52 GB` Full-FT weight sync from `1.9659s` full push down to **`0.026641s`** (`26.64 ms`, `73.8x` faster) with `0.002` nats parity.

## Result

- **Headline `100% Full-FT` with `0` frozen layers and built-in `HALO_FLEX_SLIDING=0` in `samples/s/GPU`:** `base_commit` OOMs on step 1 at `94.78/94.97 GiB` -> **`0.5882 samples/s/GPU`** median across 3 fresh-`vLLM` repeats (`0.582821`, `0.588228`, `0.593186`, CV `0.88%`) on `2x RTX 6000 PRO` with `google/gemma-4-26B-A4B-it` and `openai/gsm8k` `main`, 20 steps, seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.
- **Sub-ULP Bit-Flip Weight Sync in `seconds_per_sync`:** **`0.026641s`** (`26.64 ms`) median across `0.026417s`, `0.026641s`, `0.026914s` vs `1.9659s` full `52 GB` push (`73.8x` faster, `0.002` nats parity).
- **Verified RL Quality via `rl_metrics.py` across all 3 repeats:** `reward` median `0.1806` across `0.1806`, `0.1806`, `0.1806`; `logprob_gap` median `0.00752` across `0.00752`, `0.00743`, `0.00762`; `generation_length` median `245.9` across `245.9`, `246.0`, `245.2`.
- **PEFT/LoRA GPU Verification** with `--use_peft=true --lora_r=16 --lora_alpha=32 --lora_target_modules=q_proj,k_proj,v_proj,o_proj --max_steps=5`: Executes `UniversalOVGRPOEngine` at `zero_state=False` and `softcap=30.0` in `49.45s` with `0.002` nats parity.

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` serving `google/gemma-4-26B-A4B-it` at revision `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` on GPU 0 with `--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`, then run:

```bash
HALO_FLEX_SLIDING=0 CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --model_name_or_path=google/gemma-4-26B-A4B-it --model_revision=4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --attn_implementation=sdpa --moe_balancing=none --expert_parallel_size=1 --max_completion_length=256 --use_chunked_grpo_logprobs=true --max_steps=20 --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `4` minutes using `scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`.

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Measured on `2x` PCIe `RTX 6000 PRO` at `expert_parallel_size=1` because DeepEP requires NVLink. SM90 and SM100 retain native CUTLASS `F.grouped_mm` and SM100 FlexAttention tile options while auto-engaging zero-state Philox SR whenever unsharded AdamW exceeds device VRAM. Toggleable via `HALO_OV_GRPO_INFERENCE_MODE=0`, `HALO_OV_GRPO_ZERO_STATE=0`, `HALO_CO_INFERENCE_ROLLOUT=0`, `HALO_SFT_IN_ENGINE=0`, `HALO_SM120_TRITON_GROUPED_MM=0`, `HALO_FAST_WEIGHT_SYNC=0`, and `HALO_FAST_TEXT_PREPARATION=0`.

## Acknowledgment

- Rules read and accepted by: `@keell0renz`, 2026-12-02
