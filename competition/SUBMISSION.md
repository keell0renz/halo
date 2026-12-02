# Submission

## Track

- Track: opt-nemotron
- Model: nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16
- Category (optimization tracks): tokenization
- Reference row (optimization tracks): nemotron-3.5-lightning-tokenization-cpu16
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-nemotron

## What changed and why

1. **Direct Local Parquet Table Load (`halo/data/sources/loading.py`):** Loads local `.parquet` shards directly via `pyarrow.parquet.read_table` into an in-memory `DatasetDict`, avoiding `datasets.load_dataset("parquet")`'s download manager and intermediate Arrow cache write.
2. **Multi-Threaded Rust Batch Tokenization + Inline Empty-Row Filtering (`halo/data/preprocessed/tokenization.py`):** Tokenizes raw text in single-process scratch mode via `ThreadPoolExecutor` over `backend.encode_batch_fast(..., add_special_tokens=False)`, applying truncation, EOS append, and empty-row filtering in one pass so the second 16-worker `coordinated_filter` pass and temporary Arrow serialization are eliminated.
3. **In-Memory Zero-Copy Arrow Slice Packing (`halo/data/pipeline/coordinated_map.py`, `halo/env.py`):** Packs `pyarrow.Table.slice` shards across threads in memory during single-process scratch builds (`in_scratch_maps()`), avoiding `multiprocess.Pool` fork/IPC overhead while keeping multi-rank cache semantics unchanged.

## Result

- **Headline (`text-tokens/s`):** `3702990.1` (baseline) -> **`5647511.2`** (`1.5251x`, `+52.51%`), `text-tokens per second over the whole pinned text sample, on 16 pinned CPUs`, `RTX 6000 PRO` host (`run.gpus: 1`, CPU-only 16 pinned CPUs), `nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-BF16`, `HuggingFaceFW/fineweb-edu` (`sample-10BT`), `3` interleaved repeats per side + 1 discarded warm-up launch per side, base `6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2`.
- `whole sample`: `3702990.1` -> `5647511.2` `text-tokens/s`
- Conditions: reference row nemotron-3.5-lightning-tokenization-cpu16 (scripts/benchmarks/reference/rows.yaml), CPU only, 16 map workers on CPUs 0-15, a cold run of the whole sample per launch, one discarded warm-up launch per side, 3 interleaved repeats per side, base 6fe2d75d1a099a2a4648d18ea526f0fc8f463ff2, gain 1.5251 (+52.51%): the geometric mean of the speedups of the 1 points both sides fit, a point within noise counted as 1.0 (none). Not measured: none. Checks passed on every repeat: inputs, batch_digests, cold_launches. Seconds from launch to exit, the median base/head and the head's warm-up launch: whole sample 41.3/30.9, 29.2. The head's warm-up launch in the clock over its measured median: whole sample 0.93.

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure nemotron-3.5-lightning-tokenization-cpu16
```

Needs `1` `RTX 6000 PRO` host (`CPU only`, 16 pinned CPUs) and takes `2` minute(s) from a cold cache (`scripts/benchmarks/reference/configs/preparation-fineweb-edu.yaml`).

## What it builds on

- nothing

## Limits

Applies to single-process scratch raw-text preparation and tokenization (`in_scratch_maps()`) with Rust-backed fast tokenizers; multi-rank shared-cache builds, chat-templated datasets, and slow Python tokenizers keep the stock `coordinated_map` / `coordinated_pack` paths.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-02
