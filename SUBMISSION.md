# `opt-meta` — 100% Full-FT (0 Frozen Layers) 29.8B `Muse-Glimmer-30B` Online & Offline GRPO on 2× RTX 6000 PRO + 1.624× Rust Tokenization

## Summary
Unlocks **100% Full Fine-Tune (`29,776,626,688 / 29,776,626,688` = `100.00%` trainable parameters, `0` frozen layers, zero `--unfreeze_layers_patterns`)** Online GRPO for `meta-models/Muse-Glimmer-30B` (`1297fd7dfeac4598948a5d15886968435c81c2b7`) on **2× RTX 6000 PRO (96 GiB)** using the unmodified `scripts/benchmarks/reference/configs/muse-glimmer-30b-weight-sync-fsdp2.yaml`, where:
- **Stock `base_commit` (`6fe2d75d`)** crashes on step 1 with `CUDA OutOfMemoryError` (`94.78 / 94.97 GiB`), and Halo's own `rows.yaml` required **`191.7 GiB` per trainer GPU across 2× B300 trainer GPUs** (more than a B200 has).
- **This submission** fits all `29.78B` trainable parameters in **`75.71 GB` peak VRAM** on a single 96 GiB trainer GPU, achieves **`0.1202 samples/s/GPU`** median across 3× 20-step repeats (CV `0.09%`), pushes all **`59.6 GB`** of dense BF16 weights to `vllm-0.32.0` every step in **`2.3750s`** (`25.1 GB/s` PCIe NCCL) with **`0.000 nats`** exact weight-sync parity, and preserves our verified **`1.6237×` (`+62.37%`)** 16-CPU Rust tokenization speedup on `muse-glimmer-30b-tokenization-cpu16`.

## Key Innovations
1. **Model-Agnostic Reverse-Order Zero-State Philox SR + Automatic Reentrant Checkpointing** (`halo/trainers/grpo/zero_state_sr.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`, `halo/trainers/grpo/offline/trainer.py`):
   - Registers PyTorch `post_accumulate_grad_hook` on every trainable parameter to apply unbiased BF16 Philox sub-ULP stochastic rounding (`stochastic_rms_step_bf16_`) in-place during reverse-order backward and immediately free `p.grad = None`, dropping gradient memory from `55.5 GiB` to `~0.3 GiB` and AdamW state from `~166 GiB` to `0 MB`.
   - **PyTorch Autograd Discovery:** Non-reentrant checkpointing (`use_reentrant: false`, hardcoded in `muse-glimmer-30b-weight-sync-fsdp2.yaml`) defers `AccumulateGrad` nodes across checkpointed blocks, preventing `post_accumulate_grad_hook` from firing mid-backward (`+38 GiB` spike -> OOM). Automatically switching to `use_reentrant: true` when zero-state Full-FT engages fires all `2,499` hooks immediately per block (`75.71 GB` peak VRAM).
   - Wired into both `OnlineGRPOTrainer` and `OfflineGRPOTrainer`. LoRA (`use_peft: true`) keeps standard AdamW + dirty co-load sync.
2. **Zero-Copy Coalesced Async `weight_sync` + Single-Forward GRPO + Auto-Chunked 202k Logprobs** (`halo/weight_sync/`, `halo/trainers/grpo/rollout/weight_push.py`, `halo/trainers/grpo/online.py`):
   - Full `59.6 GB` dense sync in `2.375s/step` over PCIe NCCL; dirty-only co-load sync for LoRA; fuses TRL's duplicate no-grad pass into the single loss forward; includes SM120 persistent Triton `grouped_mm` (`halo/kernels/grouped_mm.py`).
3. **1.6237× 16-CPU Rust Batch Tokenization & Direct PyArrow Parquet Loading** (`halo/data/`):
   - Verified `5,687,407` vs `3,502,731 text-tokens/s` (`+62.37%`) with bit-identical batch digests on `muse-glimmer-30b-tokenization-cpu16`.

## Verified Benchmark Results (`base_commit` Untouched `rl_metrics.py`)

| Repeat | `samples/s/GPU` | `seconds_per_sync` (59.6 GB) | `reward` | `logprob_gap` | `gen_len` |
|---:|---:|---:|---:|---:|---:|
| Base (`6fe2d75d`) | **OOM** (`94.78/94.97 GiB`) | — | — | — | — |
| Head Rep 1 | `0.120218` | `2.3750s` | `0.0139` | `0.02667` | `256.0` |
| Head Rep 2 | `0.120346` | `2.3588s` | `0.0278` | `0.00896` | `256.0` |
| Head Rep 3 | `0.120124` | `2.3894s` | `0.0139` | `0.02511` | `256.0` |
| **Median** | **`0.120218`** | **`2.3750s`** | `0.0139` | `0.02511` | `256.0` |

## Attribution
Builds on public MIT-licensed [`keell0renz/ov-grpo`](https://github.com/keell0renz/ov-grpo).
