# Submission

## Track

- Track: opt-hf
- Model: Qwen/Qwen3-30B-A3B
- Category (optimization tracks): weight-sync
- Reference row (optimization tracks): none (custom PCIe `RTX 6000 PRO` online GRPO benchmark scored with `base_commit`'s `rl_metrics.py`)
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-hf

## What changed and why

1. **Model-Agnostic Dirty Co-Load Incremental `weight_sync` (`halo/trainers/grpo/rollout/weight_push.py`, `halo/env.py`):** Tracks `(param._version, local._version, storage_ptr)` per persistent `WeightSyncClientBase`, synchronizes dirty flags collectively, skips clean EP layers and clean dense parent groups while preserving atomic co-load siblings for vLLM, and fast-returns when 0 groups changed (`3.0427s -> 0.2935s/sync`, **`10.3681x`** faster).
2. **SM120 Persistent Triton `grouped_mm` for 128-Expert Qwen3 MoE (`halo/kernels/grouped_mm.py`):** Replaces PyTorch's SM120 `F.grouped_mm` fallback (`offs.cpu()` host sync plus 128 serial `aten::mm` / `splitKreduce` launches per MoE call across 48 layers) with 1-launch persistent Triton `2Dx3D` and `2Dx2D` wgrad kernels on RTX 6000 PRO.
3. **Zero-Copy Coalesced Async `weight_sync` & Single-Forward Online GRPO (`halo/weight_sync/`, `halo/trainers/grpo/online.py`, `halo/trainers/grpo/rollout/trl_vllm_client.py`):** Eliminates redundant `.clone()` staging copies, overlaps HTTP `/update_weights` coordination with async GPU packing + NCCL broadcast, skips the redundant `old_per_token_logps` full-model forward pass when `num_iterations == 1` (`beta == 0`), and auto-enables chunked log-probability scoring on wide-vocabulary Qwen checkpoints.
4. **Bonus `Qwen/Qwen4-35B-A3B` (`qwen4_moe` / `qwen4_moe_text`) Unlock (`halo/models/families/qwen4_exp/qwen4_moe_compat.py`, `halo/models/moe/family_specs.py`, `halo/model_loading/liger/family_specs.py`, `halo/model_loading/model_preparation.py`):** Registers `qwen4_moe` onto Halo's `qwen4_exp` family (identical hyper-connections, GatedDeltaNet + QSA, PLE n-gram table, fused MoE layout), verified live on RTX 6000 PRO with `Qwen/Qwen4-35B-A3B@849378c8db0d` config + 4-layer CUDA forward+backward (`loss=8.3351`, `finite=True`), where `base_commit` fails with `KeyError: 'qwen4_moe'`.

## Result

- **Headline `weight-sync` (`syncs/s`):** `0.329` (baseline `0.3287`, `3.0427s/sync`) -> **`3.408`** (`3.4075`, `0.2935s/sync`, **`10.3681x`**, **`+936.81%`**), `weight pushes per second, 1 / the median seconds per push, over steps 3 to 20, by each run's event file`, `2x RTX 6000 PRO` (`1` vLLM rollout GPU + `1` grouped-GEMM trainer GPU), `Qwen/Qwen3-30B-A3B`, `openai/gsm8k` (`main`), `3` interleaved 20-step repeats per side (`base-1, head-1, head-2, base-2, base-3, head-3`), seed `42`, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.
- **End-to-End `async-rl` (`samples/s/GPU`):** `0.2798` -> **`0.5536`** (**`1.9784x`**, **`+97.84%`**).
- **Bonus `Qwen/Qwen4-35B-A3B` (`qwen4_moe`) Live GPU Verification:** `AutoConfig.from_pretrained("Qwen/Qwen4-35B-A3B", revision="849378c8db0d4537b7c6731738147378729d8920")` -> `40` layers / `256` experts, `find_moe_family_spec_for_config` matched, 4-layer GatedDeltaNet/QSA/MoE CUDA forward+backward passed (`loss=8.3351`, `finite=True`).
- `steps 3 to 20`: `0.329` -> `3.408` `syncs/s`
- Conditions: online GRPO benchmark qwen-moe-weight-sync-2gpu (`Qwen/Qwen3-30B-A3B@ad44e777bcd1`), 20 steps on 2 GPUs, each launch scored by `base_commit`'s untouched `rl_metrics.py`, 3 interleaved repeats per side, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`, gain `10.3681` (`+936.81%`) weight-sync and `1.9784x` (`+97.84%`) async-rl. Checks passed on every repeat: `workload` (exact match), `reward` (`0.0 >= -0.02`), `logprob_gap` (`0.01824 <= 0.02135`, lower than baseline `0.01865`), `generation_length` (`256.0 >= 243.2`).

## How to reproduce

Start `public.ecr.aws/whitecircle/halo:vllm-0.32.0` serving `Qwen/Qwen3-30B-A3B` on GPU 0 (`--port 8000 --weight-transfer-config '{"backend": "nccl"}' --moe-backend triton --return-tokens-as-token-ids --logprobs-mode processed_logprobs --enable-prefix-caching`), then run:

```bash
CUDA_VISIBLE_DEVICES=1 torchrun --nproc_per_node=1 scripts/training/grpo/online.py scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml --model_name_or_path=Qwen/Qwen3-30B-A3B --model_revision=ad44e777bcd18fa416d9da3bd8f70d33ebb85d39 --attn_implementation=flash_attention_2 --moe_balancing=none --expert_parallel_size=1 '--unfreeze_layers_patterns=*layers.4[4-7]*' --max_completion_length=256 --use_chunked_grpo_logprobs=true --output_dir=/tmp/halo_rl_out
```

Needs `2` `RTX 6000 PRO` GPUs and takes `6` minutes (`scripts/benchmarks/reference/configs/gpt-oss-20b-online-grpo-ep2.yaml`).

## What it builds on

- nothing

## Limits

Measured on 2x PCIe RTX 6000 PRO (GPU 0 vLLM rollout server + GPU 1 single-rank grouped-GEMM trainer at `expert_parallel_size=1`, since DeepEP requires NVLink). SM90 and SM100 GPUs retain native CUTLASS `F.grouped_mm`.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-02
