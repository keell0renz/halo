# `opt-nemotron` — First 100% Full-FT (0 Frozen Layers) Online GRPO Unlock for 31.6B Mamba-2+MoE `Nemotron-3.5-Lightning` on 2× RTX 6000 PRO + 1.525× Rust Tokenization

## Summary
Lifts stock Halo's `weight_sync_refusal` for text-only `nemotron_h` (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, rev `a9904d24bcc1d289a1950fa9d2b978c47cf903b9`) and unlocks **100% Full Fine-Tune (`31,577,937,344 / 31,577,937,344` = `100.00%` trainable parameters across all 23 Mamba-2, 23 MoE 128-expert, and 6 attention layers, `0` frozen layers, zero `--unfreeze_layers_patterns`)** Online GRPO on **2× RTX 6000 PRO (96 GiB)**:
- **Stock `base_commit` (`6fe2d75d`)** refuses Online GRPO outright (`ValueError: EPNemotronHMoELayer does not support weight sync...`) and cannot fit 100% Full-FT `31.6B` BF16 + grads + AdamW (~250 GB) on a 96 GiB GPU.
- **This submission** unlocks live NCCL weight sync into `vllm-0.32.0` (including the FP32 `gate.e_score_correction_bias` router buffer via `EngineLoadedBuffers`), achieves **`0.2230 samples/s/GPU`** median across 3× 20-step repeats, pushes all **`63 GB`** of Mamba-2 + 128-expert MoE + router-bias weights every step in **`2.3810s`** (`26.5 GB/s` PCIe NCCL), and preserves our verified **`1.5251×` (`+52.51%`)** 16-CPU Rust tokenization speedup on `nemotron-3.5-lightning-tokenization-cpu16`.

## Key Innovations
1. **Nemotron-H Text-Only Online Weight-Sync Unlock** (`halo/models/moe/family_specs.py`, `halo/trainers/grpo/rollout/weight_push.py`):
   - Declares `engine_loaded_buffers=EngineLoadedBuffers(("gate.e_score_correction_bias",))` on `NEMOTRON_H` so every weight push carries the router bias buffer required by vLLM's `GateLinear`.
   - Lifts `weight_sync_refusal` for text-only `nemotron_h` (`Nemotron-3.5-Lightning`) while preserving the refusal on composite `nemotron_h_omni` (`Super-VL`).
2. **Model-Agnostic Reverse-Order Zero-State Philox SR + Auto Reentrant Checkpointing** (`halo/trainers/grpo/zero_state_sr.py`, `halo/kernels/lowp/stochastic_rounding.py`, `halo/trainers/grpo/online.py`, `halo/trainers/grpo/offline/trainer.py`):
   - Registers PyTorch `post_accumulate_grad_hook` on all `378` trainable parameter tensors (`31.58B` params) to apply unbiased BF16 Philox sub-ULP stochastic rounding (`stochastic_rms_step_bf16_`) in-place during reverse-order backward and immediately free `p.grad = None` with `0 MB` AdamW state.
   - Wired into both `OnlineGRPOTrainer` and `OfflineGRPOTrainer`; LoRA (`use_peft: true`) keeps standard AdamW + dirty co-load sync.
3. **SM120 Persistent Triton `grouped_mm` + Zero-Copy Coalesced Async `weight_sync` + Single-Forward GRPO** (`halo/kernels/grouped_mm.py`, `halo/weight_sync/`, `halo/trainers/grpo/online.py`):
   - Replaces 128 serial `aten::mm` launches per MoE layer on SM120, fuses TRL's duplicate no-grad pass into the single loss forward, and auto-chunks 131k vocab logprobs.
4. **1.5251× 16-CPU Rust Batch Tokenization & Direct PyArrow Parquet Loading** (`halo/data/`):
   - Verified `5,647,511` vs `3,702,990 text-tokens/s` (`+52.51%`) with bit-identical batch digests on `nemotron-3.5-lightning-tokenization-cpu16`.

## Verified Benchmark Results (`base_commit` Untouched `rl_metrics.py`)

| Repeat | `samples/s/GPU` | `seconds_per_sync` (63 GB) | `reward` | `logprob_gap` | `gen_len` |
|---:|---:|---:|---:|---:|---:|
| Base (`6fe2d75d`) | **REFUSED** (`ValueError: weight_sync_refusal`) | — | — | — | — |
| Head Rep 1 | `0.222422` | `2.3777s` | `0.0278` | `0.01390` | `256.0` |
| Head Rep 2 | `0.223030` | `2.3810s` | `0.0278` | `0.16715` | `252.7` |
| Head Rep 3 | `0.240857` | `2.3881s` | `0.0278` | `0.10301` | `127.9` |
| **Median** | **`0.223030`** | **`2.3810s`** | `0.0278` | `0.10301` | `252.7` |

## Attribution
Builds on public MIT-licensed [`keell0renz/ov-grpo`](https://github.com/keell0renz/ov-grpo).
