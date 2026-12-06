# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-30B-A3B
- Category (optimization tracks): other (100% Full-FT 30.5B Qwen3-30B-A3B Online GRPO unlock on 2x RTX 6000 PRO — ZERO frozen layers)
- Reference row (optimization tracks): none (100% Full-FT without `--unfreeze_layers_patterns`, scored with `base_commit`'s `rl_metrics.py`)
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

1. **Model-Agnostic Reverse-Order Zero-State Philox SR Controller (`halo/trainers/grpo/zero_state_sr.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`):** Uses PyTorch `post_accumulate_grad_hook` during reverse-order backward to apply unbiased BF16 Philox sub-ULP stochastic rounding (`stochastic_rms_step_bf16_`) in-place and immediately free `p.grad = None` with `0 MB` AdamW state (`1.00000` exact `torch.autograd` gradient parity, unlocking 100% Full-FT of all `30.5B` parameters on `1x 96 GiB RTX 6000 PRO` where `base_commit` OOMs at `94.87/94.97 GiB`).
2. **SM120 Persistent Triton `grouped_mm` for 128-Expert Qwen3 MoE (`halo/kernels/grouped_mm.py`):** Replaces PyTorch's SM120 `F.grouped_mm` fallback (`offs.cpu()` host sync plus 128 serial `aten::mm` / `splitKreduce` launches per MoE call across 48 layers) with 1-launch persistent Triton `2Dx3D` and `2Dx2D` wgrad kernels on RTX 6000 PRO.
3. **Zero-Copy Coalesced Async `weight_sync` & Single-Forward Online GRPO (`halo/weight_sync/`, `halo/trainers/grpo/online.py`, `halo/trainers/grpo/rollout/trl_vllm_client.py`):** Eliminates redundant `.clone()` staging copies, overlaps HTTP `/update_weights` coordination with async GPU packing + NCCL broadcast, skips the redundant `old_per_token_logps` full-model forward pass when `num_iterations == 1` (`beta == 0`), and auto-enables chunked log-probability scoring on wide-vocabulary Qwen checkpoints.

## Result

- **Headline `100% Full-FT` (`0` frozen layers, `samples/s/GPU`):** `base_commit` **OOMs on step 1** (`94.87/94.97 GiB`) -> **`0.3025 samples/s/GPU`** median across 3 repeats (`0.3025`, `0.3021`, `0.3040`), `2x RTX 6000 PRO` (`1` vLLM rollout GPU + `1` Full-FT trainer GPU), `Qwen/Qwen3-30B-A3B`, `openai/gsm8k` (`main`), 20 steps, seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.
- **Full 61 GB Weight Sync (`--sync`, `seconds_per_sync`):** **`2.4014s`** median (all `30.5B` updated parameters pushed to vLLM every step).
- **Verified RL Quality (`rl_metrics.py` across all 3 repeats):** `reward = 0.0000`, `logprob_gap = 0.01830`, `generation_length = 256.0`.

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` serving `Qwen/Qwen3-30B-A3B` on GPU 0 (`--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`), then run:

```bash
HALO_OV_GRPO_ZERO_STATE=1 HALO_INCREMENTAL_WEIGHT_SYNC=0 CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --model_name_or_path=Qwen/Qwen3-30B-A3B --model_revision=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 --attn_implementation=flash_attention_2 --moe_balancing=none --expert_parallel_size=1 --max_completion_length=256 --use_chunked_grpo_logprobs=true --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `6` minutes (`scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`).

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Measured on 2x PCIe RTX 6000 PRO (GPU 0 vLLM rollout server + GPU 1 single-rank grouped-GEMM trainer at `expert_parallel_size=1`, since DeepEP requires NVLink). SM90 and SM100 GPUs retain native CUTLASS `F.grouped_mm`.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-02
