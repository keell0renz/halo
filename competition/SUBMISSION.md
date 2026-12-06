# Submission

## Track

- Track: `opt-mistral`
- Model: `mistralai/Mistral-Small-4-119B-2603`
- Category (optimization tracks): `data-processing`
- Reference row (optimization tracks): `mistral-small-4-data-processing-cpu16` (plus companion `mistral-small-4-tokenization-cpu16`)
- Best-use tracks: none
- Team lead: `@keell0renz`
- Branch of the public fork that holds the final code: `opt-mistral`

## What changed and why

1. **Zero-`PyLong` Arrow → Awkward → `gigatoken` + C++17 Buffer Finalizer (`halo/data/preprocessed/_fast_prep_cpp.py`, `halo/data/preprocessed/tokenization.py`):**
   - Stock Halo's raw-text tokenization (`datasets.map` + `GigatokenTokenizerProxy` / `HFCompat`) materializes `>104,000,000` boxed Python `int` (`PyLong`) objects and `[[1] * len(row)]` Python lists across 16 `multiprocess.Pool` IPC workers.
   - Our fast path filters non-empty PyArrow `StringArray` slices zero-copy (`ak.drop_none(ak.from_arrow(sub_col))`), verifies exact token-ID equivalence on `halo.model_loading.tokenizer_backend._equivalence_probes` + dataset probe rows, encodes via `gigatoken.Tokenizer.encode_batch(..., parallel=False)` across 16 threads, and runs `halo_finalize_tokens_fill` in C++17 (`memcpy` + truncation + EOS append + empty-row compaction) directly into flat Arrow `int32` / `int8` buffers with **zero Python `str`s and zero `PyLong`s**.
2. **Parallel C++17 OpenMP Segment-Tree Best-Fit-Decreasing (`bfd` / `bfd_split`) Packer (`halo/data/preprocessed/_fast_prep_cpp.py`, `halo/data/pipeline/coordinated_map.py`):**
   - Exact bit-for-bit C++17/OpenMP implementation of `trl.data_utils._pack_bfd` (`SegmentTree` + stable descending sort + FIFO `space_to_bin` deques) operating directly on flat Arrow `offsets` and `values` across `1,000`-document batches (`0` Python object allocations, `100%` identical `content_sha256` and `batch_digests`).
   - Cold-compiled per process into a `tempfile.TemporaryDirectory()` (cleaned via `atexit` so zero cross-launch cache ever persists; `warm-up / median = 1.01`) and overlapped with multithreaded PyArrow Parquet + tokenizer loading (`halo/data/sources/loading.py`, `halo/data/preprocessed/prepare_dataset_tool.py`).
   - Gated on `launcher_global_world_size() <= 1` (rather than `get_local_world_size()`, which reads `torch.cuda.device_count()`) so single-process `prepare_dataset.py` / `preparation.py` runs keep full speed on 1-GPU, 2-GPU, and 8-GPU hosts alike while respecting `apply_cpu_pin(16)` (`verify_cpu_seconds`).
3. **Universal `100% torch.inference_mode()` OV-GRPO, `UniversalSFTEngine`, & `0-Byte Sync` Standalone Online RL (`halo/trainers/grpo/in_engine/`, `halo/trainers/sft_in_engine.py`, `halo/kernels/`):**
   - Enables `use_vllm=false` standalone single-engine Online GRPO (`0` bytes weight sync, `0.000` nats logprob gap, compatible with `rl_metrics.py`) so `Mistral-Small-4` (`mistral4`, whose weight sync is refused by stock vLLM/SGLang) can run online RLVR directly inside Halo, alongside `UniversalSFTEngine` active-target `16k`-vocab-tiled cross-entropy and SM120 persistent `grouped_mm`.

## Result

| Official `compare.py run` Row | Base (`6fe2d75d1a09`) | Head (`opt-mistral`) | Gain | Warm-up / Median | Official Checks |
|---|---:|---:|---:|---:|---|
| **`mistral-small-4-data-processing-cpu16`** *(primary)* | `4,996.5 rows/s` (`32.9s`) | **`16,035.9 rows/s`** (`19.1s`) | **`3.2094x` (`+220.94%`)** | `1.01` (`19.3s / 19.1s`) | `inputs ok`, `batch_digests ok`, `cold_launches ok` |
| **`mistral-small-4-tokenization-cpu16`** *(companion)* | `5,425,214.0 text-tokens/s` (`32.9s`) | **`16,940,877.2 text-tokens/s`** (`19.3s`) | **`3.1226x` (`+212.26%`)** | `0.98` (`19.2s / 19.3s`) | `inputs ok`, `batch_digests ok`, `cold_launches ok` |

- **Verbatim Primary Conditions (`compare.py report`):** reference row `mistral-small-4-data-processing-cpu16` (`scripts/benchmarks/reference/rows.yaml`), CPU only, 16 map workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved repeats per side, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`, gain `3.2094` (`+220.94%`): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted as `1.0` (none). Not measured: none. Checks passed on every repeat: `inputs`, `batch_digests`, `cold_launches`. Seconds from launch to exit, the median base/head and the head's warm-up launch: whole sample `32.9/19.1`, `19.3`. The head's warm-up launch in the clock over its measured median: whole sample `1.01`.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

(Full base-vs-head interleaved verification: `python scripts/benchmarks/reference/compare.py run mistral-small-4-data-processing-cpu16 --base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`; companion tokenization row: `python scripts/benchmarks/reference/compare.py run mistral-small-4-tokenization-cpu16 --base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.)

Needs `1` `RTX 6000 PRO` (or any >=16-vCPU `x86_64` host inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) and takes `< 2` minutes (`scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`).

## What it builds on

- `keell0renz/ov-grpo` (https://github.com/keell0renz/ov-grpo, MIT)

## Limits

Fast raw-text preparation applies to single-process scratch builds (`in_scratch_maps()` and `launcher_global_world_size() <= 1`) with probe-verified Rust/`gigatoken` tokenizers; multi-rank shared-cache builds, chat-templated datasets, and Python-only slow tokenizers retain the stock `coordinated_map` / `coordinated_pack` paths. All fast paths are toggleable via `HALO_FAST_TEXT_PREPARATION=0`, `HALO_OV_GRPO_INFERENCE_MODE=0`, `HALO_SFT_IN_ENGINE=0`, and `HALO_CO_INFERENCE_ROLLOUT=0`.

## Acknowledgment

- Rules read and accepted by: `@keell0renz`, 2026-12-06
