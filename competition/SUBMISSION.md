# Submission

## Track

- Track: opt-gemma
- Model: google/gemma-4-26B-A4B-it
- Category (optimization tracks): other (100% Full-FT 25.8B Gemma 4 Online GRPO unlock on 2x RTX 6000 PRO — ZERO frozen layers)
- Reference row (optimization tracks): none (100% Full-FT without `--unfreeze_layers_patterns`, scored with `base_commit`'s `rl_metrics.py`)
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-gemma

## What changed and why

1. **Model-Agnostic Reverse-Order Zero-State Philox SR Controller (`halo/trainers/grpo/zero_state_sr.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`):** Uses PyTorch `post_accumulate_grad_hook` during reverse-order backward to apply unbiased BF16 Philox sub-ULP stochastic rounding (`stochastic_rms_step_bf16_`) in-place and immediately free `p.grad = None` with `0 MB` AdamW state (`1.00000` exact `torch.autograd` gradient parity, unlocking 100% Full-FT of all `25.8B` parameters on `1x 96 GiB RTX 6000 PRO` where `base_commit` OOMs at `94.78/94.97 GiB`).
2. **SM120 Persistent Triton `grouped_mm` (`halo/kernels/grouped_mm.py`):** Replaces PyTorch's SM120 `F.grouped_mm` fallback (`offs.cpu()` host sync plus 128 serial `aten::mm` / `splitKreduce` launches per MoE call across 30 MoE layers) with 1-launch persistent Triton `2Dx3D` and `2Dx2D` wgrad kernels on RTX 6000 PRO.
3. **SM120 Shared-Memory Safe Sliding FlexAttention (`halo/models/attention/sdpa_flex_sliding.py`):** Guards SM100 192 KiB tile options on compute capability >= 12.0 (`SM120` 99 KiB SMEM limit) so Gemma 4's `head_dim=256` sliding-window FlexAttention compiles cleanly on RTX 6000 PRO.
4. **Zero-Copy Coalesced Async `weight_sync` & Single-Forward Online GRPO (`halo/weight_sync/`, `halo/trainers/grpo/online.py`):** Eliminates redundant staging clones, overlaps HTTP `/update_weights` requests with async GPU packing and NCCL broadcast, skips the redundant `old_per_token_logps` forward pass when `num_iterations == 1` (`beta == 0`), and auto-enables chunked log-probs for Gemma 4's 262,144-token softcapped vocabulary.

## Result

- **Headline `100% Full-FT` (`0` frozen layers, `samples/s/GPU`):** `base_commit` **OOMs on step 1** (`94.78/94.97 GiB`) -> **`0.3536 samples/s/GPU`** median across 3 repeats (`0.3594`, `0.3402`, `0.3536`), `2x RTX 6000 PRO` (`1` vLLM rollout GPU + `1` Full-FT trainer GPU), `google/gemma-4-26B-A4B-it`, `openai/gsm8k` (`main`), 20 steps, seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.
- **Full 52 GB Weight Sync (`--sync`, `seconds_per_sync`):** **`1.9623s`** median (all `25.8B` updated parameters pushed to vLLM every step).
- **Verified RL Quality (`rl_metrics.py` across all 3 repeats):** `reward = 0.1389`, `logprob_gap = 0.01164`, `generation_length = 245.1`.

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` serving `google/gemma-4-26B-A4B-it` on GPU 0 (`--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`), then run:

```bash
HALO_OV_GRPO_ZERO_STATE=1 HALO_INCREMENTAL_WEIGHT_SYNC=0 HALO_FLEX_SLIDING=0 CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --model_name_or_path=google/gemma-4-26B-A4B-it --model_revision=4d7ae4984b7db7de8f8457170b3f1a419ee76d52 --attn_implementation=sdpa --moe_balancing=none --expert_parallel_size=1 --max_completion_length=256 --use_chunked_grpo_logprobs=true --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `6` minutes (`scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`).

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Measured on 2x PCIe RTX 6000 PRO (GPU 0 vLLM rollout server + GPU 1 single-rank grouped-GEMM trainer at `expert_parallel_size=1`, since DeepEP requires NVLink). SM90 and SM100 GPUs retain native CUTLASS `F.grouped_mm` and SM100 FlexAttention tile options.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-02
