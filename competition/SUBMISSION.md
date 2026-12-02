# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): mistral-small-4-tokenization-cpu16
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

1. **Direct Local Parquet Table Load (`halo/data/sources/loading.py`):** Loads local `.parquet` shards directly via `pyarrow.parquet.read_table` into an in-memory `DatasetDict`, avoiding `datasets.load_dataset("parquet")`'s download manager and intermediate Arrow cache write.
2. **Multi-Threaded Rust Batch Tokenization + Inline Empty-Row Filtering (`halo/data/preprocessed/tokenization.py`):** Tokenizes raw text in single-process scratch mode via `ThreadPoolExecutor` over `backend.encode_batch_fast(..., add_special_tokens=False)`, applying truncation, EOS append, and empty-row filtering in one pass so the second 16-worker `coordinated_filter` pass and temporary Arrow serialization are eliminated.
3. **In-Memory Zero-Copy Arrow Slice Packing (`halo/data/pipeline/coordinated_map.py`, `halo/env.py`):** Packs `pyarrow.Table.slice` shards across threads in memory during single-process scratch builds (`in_scratch_maps()`), avoiding `multiprocess.Pool` fork/IPC overhead while keeping multi-rank cache semantics unchanged.

## Result

- **Headline (`text-tokens/s`):** `3657374.6` (baseline) -> **`5722936.2`** (`1.5648x`, `+56.48%`), `text-tokens per second over the whole pinned text sample, on 16 pinned CPUs`, `RTX 6000 PRO` host (`run.gpus: 1`, CPU-only 16 pinned CPUs), `mistralai/Mistral-Small-4-119B-2603`, `HuggingFaceFW/fineweb-edu` (`sample-10BT`), `3` interleaved repeats per side + 1 discarded warm-up launch per side, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.
- `whole sample`: `3657374.6` -> `5722936.2` `text-tokens/s`
- Conditions: reference row mistral-small-4-tokenization-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16 map workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved repeats per side, base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2, gain 1.5648 (+56.48%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every repeat: inputs, batch_digests, cold_launches. Seconds from launch to exit, the median base/head and the head's warm-up launch: whole sample 41.7/31.3, 31.9. The head's warm-up launch in the clock over its measured median: whole sample 1.03.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-tokenization-cpu16
```

Needs `1` `RTX 6000 PRO` host (`CPU only`, 16 pinned CPUs) and takes `2` minute(s) from a cold cache (`scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`).

## What it builds on

- nothing

## Limits

Applies to single-process scratch raw-text preparation and tokenization (`in_scratch_maps()`) with Rust-backed fast tokenizers; multi-rank shared-cache builds, chat-templated datasets, and slow Python tokenizers keep the stock `coordinated_map` / `coordinated_pack` paths.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-02
