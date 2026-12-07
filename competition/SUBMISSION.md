# Submission

## Track

- Track: `opt-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`a9904d24bcc1d289a1950fa9d2b978c47cf903b9`)
- Category (optimization tracks): `other` (First 100% Full-FT & PEFT/LoRA Online/Offline GRPO unlock for `31.6B` Mamba-2+MoE Nemotron-3.5-Lightning on `2x RTX 6000 PRO` + `3.1847x` data-processing & `3.1883x` tokenization)
- Reference row (optimization tracks): `nemotron-3.5-lightning-online-grpo-unlock` (plus `nemotron-3.5-lightning-data-processing-cpu16` and `nemotron-3.5-lightning-tokenization-cpu16`)
- Best-use tracks: none
- Team lead: `@keell0renz`
- Branch of the public fork that holds the final code: `opt-nemotron`

## What changed and why

1. **Nemotron-H Online Weight-Sync Unlock (`halo/models/moe/family_specs.py`, `halo/trainers/grpo/rollout/weight_push.py`):** Declares `EngineLoadedBuffers(("gate.e_score_correction_bias",))` on `NEMOTRON_H` and lifts stock Halo's `weight_sync_refusal` for text-only `nemotron_h` into `vLLM` `0.32.0` (`--moe-backend triton --mamba-ssm-cache-dtype float32`) with exact **`0.000` nats** weight-sync parity, while keeping composite `nemotron_h_omni` refusal intact.
2. **Universal `100% torch.inference_mode()` OV-GRPO + Per-Expert Sub-ULP Bit-Flip Tracking + Zero-Variance Short-Circuit (`halo/trainers/grpo/in_engine/universal_ov_grpo.py`, `halo/trainers/grpo/in_engine/universal_generator.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`, `halo/trainers/grpo/offline/trainer.py`):**
   - **Zero global autograd graph** across all 52 hybrid Mamba-2 + 128-expert MoE + Attention layers (`embeddings`, `norm_f`, `16k`-vocab-tiled `131k` `lm_head` GRPO+IS pullback, intra-layer checkpointing suspended during single-layer reverse pullback).
   - **100% Full-FT (`0` frozen layers, all `31,577,937,344` params trainable):** Trust-region clamped unbiased BF16 Philox sub-ULP stochastic rounding frees `0 MB` AdamW state, tracks per-expert `SEPARATE_MLP` BF16 bit flips, and short-circuits zero-variance groups cleanly.
   - **PEFT/LoRA (`use_peft=true`, Attention + Mamba-2 projections):** Executes on the same `UniversalOVGRPOEngine` (`zero_state=False`) with exact `AdamW` updates, dirty co-load sync, and adaptive co-inference (including standalone `use_vllm=false` `0-byte sync` RL).
3. **SM120 Persistent Triton `grouped_mm` & Per-Expert Incremental `weight_sync` (`halo/kernels/grouped_mm.py`, `halo/models/moe/expert_layout.py`, `halo/distributed/expert_parallel/moe_layer/gather.py`, `halo/weight_sync/`):** Slashes median weight sync from `2.4113s` (`63 GB` full push) to **`0.012189s` (`12.19 ms`, `197.8x` faster)**.
4. **`3.1847x` C++17 OpenMP Segment-Tree BFD Data-Processing & `3.1883x` Zero-`PyLong` `gigatoken` Tokenization (`halo/data/`):** Verified bit-identical across all official `compare.py run` checks (`inputs`, `batch_digests`, `cold_launches`).

## Result

- **Headline `100% Full-FT` (`0` frozen layers, zero custom env vars, `samples/s/GPU`):** `base_commit` **refuses Online GRPO with `ValueError`** (`EPNemotronHMoELayer weight_sync_refusal`) and OOMs 100% Full-FT -> **`0.5282 samples/s/GPU`** median across 3 fresh-`vLLM` repeats (`0.447496`, `0.528231`, `0.587161`; `+57.7%` over full-push `0.3350`), `2x RTX 6000 PRO`, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, `openai/gsm8k` (`main`), 20 steps, seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.
- **Per-Expert Sub-ULP Weight Sync (`seconds_per_sync`):** **`0.012189s` (`12.19 ms`)** median (`0.012579s`, `0.012189s`, `0.012169s` vs `2.4113s` full `63 GB` push — `197.8x` faster, `0.000` nats parity).
- **Verified RL Quality (`rl_metrics.py` across all 3 repeats):** `reward` median `0.2917` (`0.2917`, `0.2361`, `0.2917`), `logprob_gap` median `0.01043` (`0.01043`, `0.01094`, `0.00990`), `generation_length` median `249.38` (`244.14`, `252.42`, `249.38`).
- **PEFT/LoRA GPU Verification (`--use_peft=true --lora_r=16 --lora_alpha=32 --lora_target_modules=q_proj,k_proj,v_proj,o_proj,in_proj,out_proj --max_steps=5`):** Executes in `48.96s` (`0.000` nats parity).
- **Companion Official `compare.py run` CPU Benchmarks:** **`3.1847x`** (`+218.47%`, `5,048.2` -> `16,077.2 rows/s`, `32.6s` -> `18.9s`) on `nemotron-3.5-lightning-data-processing-cpu16`; **`3.1883x`** (`+218.83%`, `5,510,714.6` -> `17,569,695.1 text-tokens/s`, `32.3s` -> `18.8s`) on `nemotron-3.5-lightning-tokenization-cpu16`.

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` serving `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`--revision a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) on GPU 0 (`--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --mamba-ssm-cache-dtype float32 --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`), then run (zero custom env vars):

```bash
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --model_name_or_path=nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --model_revision=a9904d24bcc1d289a1950fa9d2b978c47cf903b9 --moe_balancing=none --expert_parallel_size=1 --use_grouped_gemm=true --max_completion_length=256 --use_chunked_grpo_logprobs=true --max_steps=20 --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `4` minutes (`scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`). Companion CPU rows: `python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-data-processing-cpu16` and `nemotron-3.5-lightning-tokenization-cpu16`.

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Measured on 2x PCIe `RTX 6000 PRO` at `expert_parallel_size=1` (DeepEP requires NVLink). Composite `nemotron_h_omni` (Super VL) retains its stock `weight_sync_refusal` until `language_model.` prefix mapping is validated. Toggleable via `HALO_OV_GRPO_INFERENCE_MODE=0`, `HALO_OV_GRPO_ZERO_STATE=0`, `HALO_CO_INFERENCE_ROLLOUT=0`, `HALO_SFT_IN_ENGINE=0`, `HALO_SM120_TRITON_GROUPED_MM=0`, `HALO_FAST_WEIGHT_SYNC=0`, and `HALO_FAST_TEXT_PREPARATION=0`.

## Acknowledgment

- Rules read and accepted by: `@keell0renz`, 2026-12-02
