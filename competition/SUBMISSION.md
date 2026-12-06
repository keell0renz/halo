# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16
- Category (optimization tracks): other (First 100% Full-FT & PEFT/LoRA Online/Offline GRPO unlock for 31.6B Mamba-2+MoE Nemotron-3.5-Lightning on 2x RTX 6000 PRO — ZERO frozen layers, ZERO custom env vars + verified 1.525x tokenization)
- Reference row (optimization tracks): nemotron-3.5-lightning-online-grpo-unlock (plus `nemotron-3.5-lightning-tokenization-cpu16`)
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-nemotron

## What changed and why

1. **Nemotron-H Online Weight-Sync Unlock (`halo/models/moe/family_specs.py`, `halo/trainers/grpo/rollout/weight_push.py`):** Declares `EngineLoadedBuffers(("gate.e_score_correction_bias",))` on `NEMOTRON_H` and lifts stock Halo's `weight_sync_refusal` for text-only `nemotron_h` into vLLM 0.32.0 (`--moe-backend triton --mamba-ssm-cache-dtype float32`) with exact **`0.000` nats** weight-sync parity, while keeping composite `nemotron_h_omni` refusal intact.
2. **Universal `100% torch.inference_mode()` OV-GRPO Engine for BOTH 100% Full-FT AND PEFT/LoRA (`halo/trainers/grpo/in_engine/universal_ov_grpo.py`, `halo/trainers/grpo/in_engine/universal_generator.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`, `halo/trainers/grpo/offline/trainer.py`):**
   - **Zero global autograd graph & zero activation checkpointing** across all 52 hybrid Mamba-2 + 128-expert MoE + Attention layers (`embeddings`, `norm_f`, `16k`-vocab-tiled `131k` `lm_head` GRPO+IS + optional k3 KL / PPO clip / Offline GRPO pullback).
   - **100% Full-FT (`0` frozen layers, all `31,577,937,344` params trainable):** Trust-region clamped (`clamp(g / rms, -2, 2)`, `1.0x lr`) unbiased BF16 Philox sub-ULP stochastic rounding frees `0 MB` AdamW state and `O(1 layer)` grad buffer with zero custom env vars.
   - **PEFT/LoRA (`use_peft=true`, Attention + Mamba-2 projections):** Executes on the exact same `UniversalOVGRPOEngine` (`zero_state=False`), accumulating exact LoRA `dA/dB` grads into AdamW + dirty co-load sync, plus adaptive co-inference rollout (supporting `use_vllm=false` 100% in-engine RL).
3. **SM120 Persistent Triton `grouped_mm` & Zero-Copy Coalesced Async `weight_sync` (`halo/kernels/grouped_mm.py`, `halo/weight_sync/`):** Replaces 128 serial `aten::mm` launches per MoE layer with 1-launch persistent Triton kernels and pushes all `63 GB` of Mamba-2 + MoE + router-bias weights in **`2.4113s/step`** (`26.1 GB/s` over PCIe).
4. **1.5251x (+52.51%) 16-CPU Rust Batch Tokenization & Direct PyArrow Parquet Load (`halo/data/`):** Verified bit-identical on `nemotron-3.5-lightning-tokenization-cpu16` (`3,702,990.1` -> `5,647,511.2 text-tokens/s`, all `inputs`, `batch_digests`, `cold_launches` checks passed).

## Result

- **Headline `100% Full-FT` (`0` frozen layers, ZERO custom env vars, `samples/s/GPU`):** `base_commit` **refuses Online GRPO with `ValueError`** (`EPNemotronHMoELayer weight_sync_refusal`) and OOMs 100% Full-FT -> **`0.3350 samples/s/GPU`** median across 3 repeats (`0.313043`, `0.334972`, `0.336061`), `2x RTX 6000 PRO`, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, `openai/gsm8k` (`main`), 20 steps, seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.
- **Full 63 GB Weight Sync (`seconds_per_sync`):** **`2.4113s`** median with exact **`0.000` nats** weight-sync parity on every repeat.
- **Verified RL Quality (`rl_metrics.py` across all 3 repeats):** `reward = 0.2917` (`0.3333`, `0.2917`, `0.2500`), `logprob_gap = 0.01019` nats (`0.00992`, `0.01019`, `0.01057`), `generation_length = 249.3`.
- **PEFT/LoRA GPU Verification (`--use_peft=true --lora_r=16 --lora_alpha=32 --lora_target_modules=q_proj,k_proj,v_proj,o_proj,in_proj,out_proj --max_steps=5`):** Executes `UniversalOVGRPOEngine (zero_state=False, 0/52)` across both Attention and Mamba-2 adapters in **`48.96s`** (`0.000` nats parity).
- **Secondary Verified Tokenization (`nemotron-3.5-lightning-tokenization-cpu16`):** `3,702,990.1` -> **`5,647,511.2 text-tokens/s`** (**`1.5251x`**, `+52.51%`).

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` serving `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`--revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) on GPU 0 (`--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --mamba-ssm-cache-dtype float32 --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`), then run (ZERO custom env vars):

```bash
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --model_name_or_path=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --model_revision=a9904d24bcc1d289a1950fa9d2b978c47cf903b9 --moe_balancing=none --expert_parallel_size=1 --use_grouped_gemm=true --max_completion_length=256 --use_chunked_grpo_logprobs=true --max_steps=20 --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `6` minutes (`scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`). For the 16-CPU tokenization benchmark: `python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16`.

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Measured on 2x PCIe RTX 6000 PRO (GPU 0 vLLM rollout server + GPU 1 single-rank grouped-GEMM trainer at `expert_parallel_size=1`, since DeepEP requires NVLink). Composite `nemotron_h_omni` (Super VL) retains its stock `weight_sync_refusal` until `language_model.` prefix mapping is validated. All fast paths are toggleable via `HALO_OV_GRPO=0`, `HALO_OV_GRPO_ZERO_STATE=0`, `HALO_IN_ENGINE_ROLLOUT=0`, `HALO_SM120_TRITON_GROUPED_MM=0`, `HALO_FAST_WEIGHT_SYNC=0`, and `HALO_FAST_TEXT_PREPARATION=0`.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-02
