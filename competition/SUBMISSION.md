# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category: `data-processing`
- Reference row: `mistral-small-4-data-processing-cpu16`, plus companion `mistral-small-4-tokenization-cpu16`
- Best-use tracks: none
- Team lead: `@keell0renz`
- Branch of the public fork that holds the final code: `opt-mistral`

## What changed and why

1. **Zero-`PyLong` Arrow-to-Awkward-to-`gigatoken` + C++17 Buffer Finalizer** in `halo/data/preprocessed/fast_text_pack.py` and `halo/data/preprocessed/tokenization.py`:
   - Stock Halo's raw-text tokenization via `datasets.map` and `GigatokenTokenizerProxy` materializes over `104,000,000` boxed Python `int` `PyLong` objects and `[[1] * len(row)]` Python lists across 16 `multiprocess.Pool` IPC workers.
   - Our fast path filters non-empty PyArrow `StringArray` slices zero-copy via `ak.drop_none(ak.from_arrow(sub_col))`, verifies exact token-ID equivalence via `resolve_tokenizer_backend` plus dataset probe rows, encodes via `gigatoken.Tokenizer.encode_batch` across 16 threads, and runs `halo_finalize_tokens_fill` in C++17 (`memcpy`, truncation, EOS append, and empty-row compaction) directly into flat Arrow `int32` and `int8` buffers with zero Python `str`s and zero `PyLong`s.
2. **Parallel C++17 OpenMP Segment-Tree Best-Fit-Decreasing `bfd` and `bfd_split` Packer** in `halo/data/preprocessed/fast_text_pack.py` and `halo/data/pipeline/coordinated_map.py`:
   - Exact bit-for-bit C++17/OpenMP implementation of `trl.data_utils._pack_bfd` (`SegmentTree`, stable descending sort, and FIFO `space_to_bin` deques) operating directly on flat Arrow `offsets` and `values` across `1,000`-document batches with `0` Python object allocations and `100%` identical `content_sha256` and `batch_digests`.
   - Cold-compiled per process into a `tempfile.TemporaryDirectory()` cleaned via `atexit` so zero cross-launch cache ever persists (`warm-up / median = 1.01`) and overlapped with multithreaded PyArrow Parquet and tokenizer loading in `halo/data/sources/loading.py` and `halo/data/preprocessed/prepare_dataset_tool.py`.
   - Gated on `launcher_global_world_size() <= 1` rather than `get_local_world_size()` so single-process `prepare_dataset.py` and `preparation.py` runs keep full speed on 1-GPU, 2-GPU, and 8-GPU hosts alike while respecting `apply_cpu_pin(16)`.
3. **Universal `100% torch.inference_mode()` OV-GRPO, `UniversalSFTEngine`, & `0-Byte Sync` Standalone Online RL** in `halo/trainers/grpo/in_engine/`, `halo/trainers/sft_in_engine.py`, and `halo/kernels/`:
   - Enables `use_vllm=false` standalone single-engine Online GRPO with `0` bytes weight sync and `0.000` nats logprob gap so `Mistral-Small-4` (`mistral4`, whose weight sync stock vLLM and SGLang do not support) can run online RLVR directly inside Halo, alongside `UniversalSFTEngine` active-target `16k`-vocab-tiled cross-entropy and SM120 persistent `grouped_mm`.

## Result

| Official `compare.py run` Row | Base `6fe2d75d1a09` | Head `opt-mistral` | Gain | Warm-up / Median | Official Checks |
|---|---:|---:|---:|---:|---|
| **`mistral-small-4-data-processing-cpu16`** primary | `4,996.5 rows/s` in `32.9s` | **`16,035.9 rows/s`** in `19.1s` | **`3.2094x`** (`+220.94%`) | `1.01` (`19.3s / 19.1s`) | `inputs ok`, `batch_digests ok`, `cold_launches ok` |
| **`mistral-small-4-tokenization-cpu16`** companion | `5,425,214.0 text-tokens/s` in `32.9s` | **`16,940,877.2 text-tokens/s`** in `19.3s` | **`3.1226x`** (`+212.26%`) | `0.98` (`19.2s / 19.3s`) | `inputs ok`, `batch_digests ok`, `cold_launches ok` |

- **Verbatim Primary Conditions from `compare.py report`:** reference row `mistral-small-4-data-processing-cpu16` in `scripts/benchmarks/reference/rows.yaml`, CPU only, 16 map workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved repeats per side, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`, gain `3.2094` (`+220.94%`), geometric mean of the speedups of the 1 point both sides fit, a point within noise counted as `1.0`: none. Not measured: none. Checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches`. Seconds from launch to exit, the median base/head and the head's warm-up launch: whole sample `32.9/19.1`, `19.3`. The head's warm-up launch in the clock over its measured median: whole sample `1.01`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Full base-vs-head interleaved verification runs via `python scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 --base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`, and companion tokenization via `python scripts/benchmarks/reference/compare.py run mistral-small-4-tokenization-cpu16 --base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.

Needs `1` `RTX 6000 PRO` or any >=16-vCPU `x86_64` host inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` and takes `< 2` minutes using `scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`.

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Fast raw-text preparation applies to single-process scratch builds where `in_scratch_maps()` and `launcher_global_world_size() <= 1` hold with probe-verified Rust `gigatoken` tokenizers; multi-rank shared-cache builds, chat-templated datasets, and Python-only slow tokenizers retain the stock `coordinated_map` and `coordinated_pack` paths. Toggleable via `HALO_FAST_TEXT_PREPARATION=0`, `HALO_OV_GRPO_INFERENCE_MODE=0`, `HALO_SFT_IN_ENGINE=0`, `HALO_CO_INFERENCE_ROLLOUT=0`, `HALO_AUTO_LIGER_BACKBONE=0`, `HALO_HYBRID_FLASH_SLIDING=0`, and `HALO_HEAD_SNIPER=0`.

## Acknowledgment

- Rules read and accepted by: `@keell0renz`, 2026-12-06
