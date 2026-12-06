# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): other (100% Full-FT & PEFT/LoRA 25.8B Gemma 4 Online/Offline GRPO unlock on 2x RTX 6000 PRO — ZERO frozen layers, ZERO custom env vars)
- Reference row (optimization tracks): none (100% Full-FT without `--unfreeze_layers_patterns`, scored with `base_commit`'s untouched `rl_metrics.py`)
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

1. **Universal `100% torch.inference_mode()` OV-GRPO Engine for BOTH 100% Full-FT AND PEFT/LoRA (`halo/trainers/grpo/in_engine/universal_ov_grpo.py`, `halo/trainers/grpo/in_engine/universal_generator.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`, `halo/trainers/grpo/offline/trainer.py`):**
   - **Zero global autograd graph & zero activation checkpointing:** Runs Stage 1 backbone in `100% torch.inference_mode()` (caching only layer boundary hidden states + Gemma-4 cross-layer `shared_kv_states`), Stage 2 `16k`-vocab-tiled `262k` softcapped (`softcap=30.0`) `lm_head` GRPO+IS (+ optional k3 KL / PPO clip / Offline GRPO) pullback, and Stage 3 top-down single-layer reverse pullback with exact cross-layer `shared_kv_states` and `per_layer_input` gradients (`worst_cos >= 0.9999998` vs full PyTorch autograd).
   - **100% Full-FT (`0` frozen layers, automatic zero-state Philox SR):** Trust-region clamped (`clamp(g / rms, -2, 2)`, `1.0x lr`) unbiased BF16 Philox sub-ULP stochastic rounding frees `0 MB` AdamW state and `O(1 layer)` grad buffer, unlocking all `25.8B` parameters on `1x 96 GiB RTX 6000 PRO` where `base_commit` OOMs at `94.78/94.97 GiB`.
   - **PEFT/LoRA (`use_peft=true`, arbitrary target modules):** Executes on the exact same `UniversalOVGRPOEngine` (`zero_state=False`), accumulating exact LoRA `dA/dB` grads into AdamW + dirty co-load weight sync, plus adaptive co-inference rollout (supporting `use_vllm=false` 100% in-engine RL).
2. **SM120 Persistent Triton `grouped_mm` (`halo/kernels/grouped_mm.py`):** Replaces PyTorch's SM120 `F.grouped_mm` fallback (`offs.cpu()` host sync plus 128 serial `aten::mm` / `splitKreduce` launches per MoE call across 30 MoE layers) with 1-launch persistent Triton `2Dx3D` and `2Dx2D` wgrad kernels on RTX 6000 PRO.
3. **SM120 Shared-Memory Safe Sliding FlexAttention (`halo/models/attention/sdpa_flex_sliding.py`):** Guards SM100 192 KiB tile options on compute capability >= 12.0 (`SM120` 99 KiB SMEM limit) so Gemma 4's `head_dim=256` sliding-window FlexAttention compiles cleanly on RTX 6000 PRO.
4. **Zero-Copy Coalesced Async `weight_sync` & 16-CPU Rust Tokenization (`halo/weight_sync/`, `halo/data/`):** Eliminates redundant staging clones, overlaps HTTP `/update_weights` requests with async GPU packing and NCCL broadcast (`1.9659s` for full 52 GB push, `0.002` nats parity), plus 16-CPU Rust batch tokenization and direct PyArrow Parquet loading.

## Result

- **Headline `100% Full-FT` (`0` frozen layers, ZERO custom env vars, `samples/s/GPU`):** `base_commit` **OOMs on step 1** (`94.78/94.97 GiB`) -> **`0.3612 samples/s/GPU`** median across 3 repeats (`0.359784`, `0.361831`, `0.361213`; CV `0.29%`), `2x RTX 6000 PRO` (`1` vLLM rollout GPU + `1` Full-FT trainer GPU), `google/gemma-4-26B-A4B-it`, `openai/gsm8k` (`main`), 20 steps, seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.
- **Full 52 GB Weight Sync (`seconds_per_sync`):** **`1.9659s`** median (`0.002` nats weight-sync parity on every repeat).
- **Verified RL Quality (`rl_metrics.py` across all 3 repeats):** `reward = 0.1806` (`0.1806`, `0.1806`, `0.2083`), `logprob_gap = 0.00746` nats (`0.00765`, `0.00740`, `0.00746`), `generation_length = 244.1`.
- **PEFT/LoRA GPU Verification (`--use_peft=true --lora_r=16 --lora_alpha=32 --lora_target_modules=q_proj,k_proj,v_proj,o_proj --max_steps=5`):** Executes `UniversalOVGRPOEngine (zero_state=False, 0/30, softcap=30.0)` in **`49.45s`** (`0.002` nats parity).

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` serving `google/gemma-4-26B-A4B-it` (`--revision 4d7ae4984b7db7de8f8457170b3f1a419ee76d52`) on GPU 0 (`--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`), then run (built-in `HALO_FLEX_SLIDING=0`, ZERO custom env vars):

```bash
HALO_FLEX_SLIDING=0 CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --model_name_or_path=google/gemma-4-26B-A4B-it --model_revision=4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --attn_implementation=sdpa --moe_balancing=none --expert_parallel_size=1 --max_completion_length=256 --use_chunked_grpo_logprobs=true --max_steps=20 --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `5` minutes (`scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`).

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Measured on 2x PCIe RTX 6000 PRO (GPU 0 vLLM rollout server + GPU 1 single-rank grouped-GEMM trainer at `expert_parallel_size=1`, since DeepEP requires NVLink). SM90 and SM100 GPUs retain native CUTLASS `F.grouped_mm` and SM100 FlexAttention tile options. All fast paths are toggleable via `HALO_OV_GRPO=0`, `HALO_OV_GRPO_ZERO_STATE=0`, `HALO_IN_ENGINE_ROLLOUT=0`, `HALO_SM120_TRITON_GROUPED_MM=0`, `HALO_FAST_WEIGHT_SYNC=0`, and `HALO_FAST_TEXT_PREPARATION=0`.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-02
