# Submission

## Track

- Track: `opt-meta`
- Model: `unsloth/Muse-Spark-Open-816B-A42B-NVFP4` at `fc6908f53c6882d4ec48fca5ba144e41d21e1f92` and companion `meta-models/Muse-Glimmer-30B` at `1297fd7dfeac4598948a5d15886968435c81c2b7`
- Category: `other` covering single-node `822B` `100%` Full-FT and Attention+Expert LoRA Online/Offline GRPO + `1k..32k` SFT on `8x H200`, plus `30B` Glimmer `100%` Full-FT Online GRPO on `2x RTX 6000 PRO` + `3.2943x` data-processing & `3.1002x` tokenization
- Reference row: custom `822B` Online GRPO scored by `rl_metrics.py`, plus `muse-glimmer-30b-weight-sync-fsdp2`, `muse-glimmer-30b-data-processing-cpu16`, and `muse-glimmer-30b-tokenization-cpu16`
- Best-use tracks: none
- Team lead: `@keell0renz`
- Branch of the public fork that holds the final code: `opt-meta`

## What changed and why

1. **Direct `EP=8` ModelOpt `NVFP4` + Mixed `BF16` Loader & Factored-RMS Philox `NVFP4` Stochastic Rounding** in `halo/model_loading/parallel/frozen_experts.py`, `halo/models/moe/family_specs.py`, `halo/kernels/lowp/frozen_bank.py`, `halo/kernels/lowp/stochastic_rounding.py`, and `halo/trainers/grpo/in_engine/nvfp4_sr_hooks.py`:
   - Loads mixed `[E, 2]` and `[E]` `global_scale` `NVFP4` banks in `30.162s` on `8x H200` with `141.0 GiB/GPU` and `1128.0 GiB` total HBM, where `base_commit` rejects `modelopt` `NVFP4` and `BF16` weights take `1531.09 GiB`.
   - Updates all `822B` weights directly inside packed `E2M1` + `E4M3` banks with `0.15 GiB/GPU` factored row/col RMS state at `17.659 ms` to `18.720 ms` per bank vs `157.08 ms` 1D (`8.90x` faster), and adds native routed expert LoRA over `NVFP4` banks.
2. **Multi-Arch 3D-Grid `W4A16` CUDA Grouped MoE & Fused Norms** in `halo/kernels/lowp/csrc/muse_spark_w4a16.cu`, `halo/kernels/lowp/muse_spark_w4a16.py`, `halo/kernels/fused/muse_spark_ops.py`, and `halo/models/families/muse_spark.py`:
   - Compiles across `SM80`/`SM90a`/`SM100`/`SM120` with PTX/Triton fallbacks using `0` atomics and `0.5 MiB` vs `2048.57 MiB` transient buffer: `0.6476 ms` vs `3.3511 ms` (`5.175x`) at `M=32`, and `1.8517 ms` to `1.8943 ms` vs `3.2041 ms` (`1.73x`) under Zipfian skew, plus `6.327x` fused FP32 `MuseSparkResidualGate` at `0.1697 ms` vs `1.0737 ms`, `4.11x` `F.rms_norm`, and `3.28x` centered RMSNorm.
3. **Distributed `EP=8` In-Engine `MuseSparkGenerator` + Zero-Global-Graph `OV-GRPO` / `SFT` + Sub-ULP Sync & C++17 Data Prep** in `halo/trainers/grpo/in_engine/`, `halo/trainers/sft_in_engine.py`, `halo/weight_sync/`, and `halo/data/`:
   - Runs `use_vllm=false` `EP=8` rollouts with `0.872 us` `0`-byte sync and `0.0891 ms` lossless GPU prompt-lookup, `16k`-tiled `202k` softcap head pullback, async PCIe boundary/weight parking for `32k` context, `24.46 ms` sub-ULP dense sync on `30B` Glimmer (`97.9x` faster than `2.3939s`), and `3.2943x` / `3.1002x` CPU data prep.

## Result

- **Headline `822B` `100% Full-FT` Online GRPO on `8x H200` via `rl_metrics.py`, `3` repeats, seed `42`:** `base_commit` fails at `0.0` -> **`0.028073 samples/s/GPU`** median across `0.028073`, `0.028054`, `0.028641`; `steady_wall_s` `569.94s`, `570.32s`, `558.64s`; `20k`-token Full-`822B` update `9.414s`; GSM8K `reward_window_mean` median **`0.9375`** across `0.9141`, `0.9375`, `0.9688`; `logprob_gap` median `0.024047` across `0.023115`, `0.024423`, `0.024047`; sync median `0.000000872s`; load median `30.162s`; peak VRAM `121.29/122.47`, `121.39/122.45`, `121.29/121.71 GiB`.
- **`822B` Attention+Expert LoRA Online GRPO on `8x H200` via `rl_metrics.py`:** **`0.024897 samples/s/GPU`**, GSM8K reward `0.8672`, `loss_forward` `3.893s`, `logprob_gap` `0.026543`, load `32.214s`, peak VRAM `114.63/117.04 GiB`.
- **`822B` `EP=8` Offline GRPO on `8x H200`:** Attention+Expert LoRA **`0.2661 samples/s/GPU`** in `45.09s` at `107.95/108.29 GiB` vs stock `8x B300` `249.0 GiB`; `100%` Full-`822B` **`0.1994 samples/s/GPU`** in `60.19s` at `119.25/120.99 GiB`.
- **`822B` `EP=8` Long-Context SFT Sweep on `8x H200` in steady-state `tok/s/GPU` vs stock `8x B300` `268.6 GiB` peaking at `260.9/264.8 GiB` at `4k` and OOMing at `8k+`:** LoRA `1k` `360.99` at `113.41 GiB`, `2k` `566.35` at `114.77 GiB`, `4k` `731.97` at `120.01 GiB`, `8k` **`817.87`** at `127.04 GiB`, `16k` **`644.46`** at `130.39 GiB`, `32k` **`251.25`** at `123.98 GiB`; `100%` Full-`822B` `4k` `459.50` at `123.42 GiB`, `16k` **`556.23`** at `123.30 GiB`, `32k` **`242.05`** at `126.67 GiB`.
- **Companion `meta-models/Muse-Glimmer-30B` on `2x RTX 6000 PRO` + `compare.py` CPU:** `100%` Full-FT Online GRPO **`0.1591 samples/s/GPU`** median across `0.178439`, `0.151504`, `0.159197` with `0.024460s` (`24.46 ms`) sync vs `2.3939s` (`97.9x` faster) and `0.000` nats parity where base OOMs at `94.78/94.97 GiB`; **`3.2943x`** (`4567.5` -> `15046.6 rows/s`) data-processing and **`3.1002x`** (`4789205.8` -> `14847320.1 text-tokens/s`) tokenization.

## How to reproduce

Inside `public.ecr.aws/whitecircle/halo:hopper-1.3.0` on `1x 8x H200`, run with zero CLI env overrides:

```bash
torchrun --nproc_per_node=8 scripts/training/grpo/online.py competition/configs/muse-spark-open-822b-nvfp4-ep8-full-rl.yaml --output_dir=/tmp/halo_muse_spark_rl
```

Score with `python scripts/benchmarks/reference/rl_metrics.py grpo-online /tmp/halo_muse_spark_rl --config competition/configs/muse-spark-open-822b-nvfp4-ep8-full-rl.yaml --gpus 8 --from-step 3 --sync`. Needs `8` `H200` GPUs and takes `16` minutes. Companion configs sit in `competition/configs/muse-spark-open-822b-nvfp4-ep8-{lora-rl,sft,offline-rl}.yaml` and `scripts/benchmarks/reference/configs/muse-glimmer-30b-weight-sync-fsdp2.yaml`.

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)
- `paradigmxyz/muse-spark-open-kernel-challenge` PR #1 (`@pjmullin3`, https://github.com/paradigmxyz/muse-spark-open-kernel-challenge/pull/1, Apache-2.0)

## Limits

Measured on `1x 8x H200` for `822B` Muse Spark Open and `2x RTX 6000 PRO` for `30B` Muse-Glimmer-30B. Toggleable via `HALO_MUSE_SPARK_W4A16=0`, `HALO_MUSE_SPARK_FUSED_OPS=0`, `HALO_MUSE_SPEC_LOOKUP=0`, `HALO_MUSE_FULL_NVFP4_SR=0`, `HALO_OV_GRPO_INFERENCE_MODE=0`, `HALO_OV_GRPO_ZERO_STATE=0`, `HALO_CO_INFERENCE_ROLLOUT=0`, `HALO_SFT_IN_ENGINE=0`, `HALO_FAST_WEIGHT_SYNC=0`, and `HALO_FAST_TEXT_PREPARATION=0`.

## Acknowledgment

- Rules read and accepted by: `@keell0renz`, 2026-12-02
