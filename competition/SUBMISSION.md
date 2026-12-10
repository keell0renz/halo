# Submission

## Track

- Track: `opt-meta`
- Model: `unsloth/Muse-Spark-Open-816B-A42B-NVFP4` at `fc6908f53c6882d4ec48fca5ba144e41d21e1f92` and companion `meta-models/Muse-Glimmer-30B` at `1297fd7dfeac4598948a5d15886968435c81c2b7`
- Category: `other` covering single-node `822B` `100%` Full-FT and Attention+Expert LoRA Online/Offline GRPO + `1k..32k` SFT on `8x H200`, `30B` Glimmer `100%` Full-FT Online GRPO on `2x RTX 6000 PRO`, and official `compare.py` `3.2943x` data-processing + `3.1002x` tokenization
- Reference row: custom `822B` Online GRPO scored by `rl_metrics.py`, plus `muse-glimmer-30b-weight-sync-fsdp2`, `muse-glimmer-30b-data-processing-cpu16`, and `muse-glimmer-30b-tokenization-cpu16`
- Best-use tracks: none
- Team lead: `@keell0renz`
- Branch of the public fork that holds the final code: `opt-meta`

## What changed and why

1. **Direct `EP=8` ModelOpt `NVFP4` + Mixed `BF16` Loader, Local Co-Activation Permute & Factored-RMS Philox `NVFP4` Stochastic Rounding** in `halo/model_loading/parallel/frozen_experts.py`, `halo/models/moe/family_specs.py`, `halo/models/moe/expert_order.py`, `halo/kernels/lowp/frozen_bank.py`, `halo/kernels/lowp/stochastic_rounding.py`, and `halo/trainers/grpo/in_engine/nvfp4_sr_hooks.py`:
   - Loads mixed `[E, 2]` and `[E]` `global_scale` `NVFP4` banks in `31.48s` (`31.482s`) on `8x H200` with `141.0 GiB/GPU` and `1128.0 GiB` cluster HBM, where `base_commit` rejects `modelopt` `NVFP4` and `BF16` weights require `1531.09 GiB`.
   - Updates all `822B` weights directly inside packed `E2M1` + `E4M3` banks with `0.15 GiB/GPU` factored row/col RMS state at `17.659 ms` to `18.720 ms` per bank vs `157.08 ms` 1D, `8.90x` faster, and adds native routed expert LoRA over `NVFP4` banks.
2. **Multi-Arch `v8` 3D-Grid `W4A16` CUDA Grouped MoE, SMEM-Fused `W13+SiLU+W2`, Persistent Tensor-Core Triton `NVFP4` Grouped GEMM & Fused Norms** in `halo/kernels/lowp/csrc/muse_spark_w4a16.cu`, `halo/kernels/lowp/muse_spark_w4a16.py`, `halo/kernels/lowp/dequant_triton.py`, `halo/kernels/fused/muse_spark_ops.py`, and `halo/models/families/muse_spark.py`:
   - Compiles across `SM80`/`SM90a`/`SM100`/`SM120` using Blackwell `cvt.rn.f16x2.e2m1x2` and Hopper `PRMT.B32` + `__hfma2` unpack. On H200 SM90, `halo_muse_spark_w4a16_sm90a_v8.so` passes parity with `grouped_gemm` rel L2 `0.00258`, SMEM-fused `fused_swiglu_ffn` rel L2 `0.00484`, persistent Triton `NVFP4` `fwd` rel L2 `0.000015`, and `bwd_dx` rel L2 `0.000011`.
   - Replaces the `2048.57 MiB` BF16 dequant buffer with `0.5 MiB` transient memory: `0.6476 ms` vs `3.3511 ms`, `5.175x`, at `M=32`; `1.8517 ms` to `1.8943 ms` vs `3.2041 ms`, `1.73x`, under Zipfian skew; plus `6.327x` fused FP32 `MuseSparkResidualGate` at `0.1697 ms` vs `1.0737 ms`, `4.11x` `F.rms_norm`, and `3.28x` centered RMSNorm.
3. **Distributed `EP=8` In-Engine `MuseSparkGenerator` + Per-Row Ragged Leviathan `T>0` Speculative Lookup + Zero-Global-Graph `OV-GRPO` / `SFT` & C++17 Data Prep** in `halo/trainers/grpo/in_engine/`, `halo/kernels/head_sniper.py`, `halo/trainers/sft_in_engine.py`, `halo/weight_sync/`, and `halo/data/`:
   - Runs `use_vllm=false` `EP=8` rollouts with `0.889 us` `0`-byte sync, `0.0891 ms` GPU prompt-lookup with adaptive `K=4..16` per-row KV left-compaction, `16k`-tiled `202k` softcap head pullback, async PCIe boundary/weight parking for `32k` context, `24.46 ms` sub-ULP dense sync on `30B` Glimmer (`97.9x` faster than `2.3939s`), and `3.2943x` / `3.1002x` CPU data preparation.

## Result

| Column | Workload & Hardware | Base | Head | Gain / Verification |
| --- | --- | --- | --- | --- |
| **Column 1 (`base > 0`)** | `muse-glimmer-30b-data-processing-cpu16` (`compare.py`) | `4567.5 rows/s` | `15046.6 rows/s` | **`3.2943x`** (`35.2s` -> `19.9s`, all checks pass) |
| **Column 1 (`base > 0`)** | `muse-glimmer-30b-tokenization-cpu16` (`compare.py`) | `4789205.8 text-tokens/s` | `14847320.1 text-tokens/s` | **`3.1002x`** (`35.0s` -> `20.3s`, all checks pass) |
| **Column 2 (`0 -> 1`)** | `822B` `100%` Full-FT Online GRPO (`8x H200`, `rl_metrics.py`, `3` repeats) | `0.0` (fails load) | **`0.027959` med** / `0.02971` mean / **`0.03680` peak** `samples/s/GPU` | `0.9609` med (`0.9844` / `98.44%` peak) GSM8K, `0.000000889s` sync, `31.48s` load |
| **Column 2 (`0 -> 1`)** | `822B` Attention+Expert LoRA Online GRPO (`8x H200`, `rl_metrics.py`) | `0.0` (fails load) | **`0.024897 samples/s/GPU`** | `0.8672` GSM8K, `3.893s` `loss_forward`, `114.63/117.04 GiB` |
| **Column 2 (`0 -> 1`)** | `822B` `EP=8` Offline GRPO LoRA / `100%` Full-FT (`8x H200`) | `0.0` (`8x B300` `249.0 GiB`) | **`0.2661`** / **`0.1994 samples/s/GPU`** | `107.95/108.29 GiB` (LoRA) / `119.25/120.99 GiB` (Full) |
| **Column 2 (`0 -> 1`)** | `822B` `EP=8` SFT LoRA `8k`/`16k`/`32k` & Full `16k`/`32k` (`8x H200`) | `0.0` (`8x B300` OOM `8k+`) | **`817.87`** / **`644.46`** / **`251.25`** & **`556.23`** / **`242.05 tok/s/GPU`** | Fits `<= 134.45 GiB` reserved (`1k` `360.99`, `2k` `566.35`, `4k` `731.97` / `459.50`) |
| **Column 2 (`0 -> 1`)** | `30B` Muse-Glimmer `100%` Full-FT Online GRPO (`2x RTX 6000 PRO`) | `0.0` (OOM `94.78 GiB`) | **`0.1591 samples/s/GPU`** | `0.024460s` (`24.46 ms`) sync (`97.9x` vs `2.3939s`), `0.000` nats parity |

- **Wave-2 `v8` `822B` Full-FT Online GRPO `3`-repeat breakdown, seed `42`, `rl_metrics.py --gpus 8 --from-step 3 --sync`:** rates `0.036795`, `0.027960`, `0.024373`; `steady_wall_s` `434.84s`, `572.25s`, `656.46s`; GSM8K `reward_window_mean` `0.9609`, `0.9531`, `0.9844`; `logprob_gap` `0.023975`, `0.025057`, `0.025670` with median `0.025057`; `0`-byte sync `0.9065 us`, `0.8890 us`, `0.8610 us`; warm load `31.482s`, `32.697s`, `31.153s`; `r1` peak VRAM `121.29/123.84 GiB`.

## How to reproduce

Inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on `1x 8x H200`, run with zero CLI env overrides:

```bash
torchrun --nproc_per_node=8 scripts/training/grpo/online.py competition/configs/muse-spark-open-822b-nvfp4-ep8-full-rl.yaml --output_dir=/tmp/halo_muse_spark_rl
```

Score with `python scripts/benchmarks/reference/rl_metrics.py grpo-online /tmp/halo_muse_spark_rl --config competition/configs/muse-spark-open-822b-nvfp4-ep8-full-rl.yaml --gpus 8 --from-step 3 --sync`. Needs `8` `H200` GPUs and takes `16` minutes. Companion configs sit in `competition/configs/muse-spark-open-822b-nvfp4-ep8-{lora-rl,sft,offline-rl}.yaml` and `scripts/benchmarks/reference/configs/muse-glimmer-30b-weight-sync-fsdp2.yaml`.

## What it builds on

- `keell0renz/ov-grpo`, https://github.com/keell0renz/ov-grpo, MIT
- `paradigmxyz/muse-spark-open-kernel-challenge` PR #1 by `@pjmullin3`, https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/1, Apache-2.0
- `CG/lab warpgrid`, https://github.com/cglab-public/warpgrid, Apache-2.0

## Limits

Measured on `1x 8x H200` for `822B` Muse Spark Open and `2x RTX 6000 PRO` for `30B` Muse-Glimmer-30B. Toggleable via `HALO_MUSE_SPARK_W4A16=0`, `HALO_MUSE_SPARK_FUSED_OPS=0`, `HALO_MUSE_SPEC_LOOKUP=0`, `HALO_MUSE_FULL_NVFP4_SR=0`, `HALO_FUSED_LOWP_GROUPED_MM=0`, `HALO_SPEC_LOOKUP_MAX_K=0`, `HALO_MOE_LOCAL_PERMUTE=0`, `HALO_HEAD_SNIPER=0`, `HALO_AUTO_LIGER_BACKBONE=0`, `HALO_OV_GRPO_INFERENCE_MODE=0`, `HALO_OV_GRPO_ZERO_STATE=0`, `HALO_CO_INFERENCE_ROLLOUT=0`, `HALO_SFT_IN_ENGINE=0`, `HALO_FAST_WEIGHT_SYNC=0`, and `HALO_FAST_TEXT_PREPARATION=0`.

## Acknowledgment

- Rules read and accepted by: `@keell0renz`, 2026-12-02
