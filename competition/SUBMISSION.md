# Submission

## Track

- Track: opt-mistral
- Model: mistralai/Mistral-Small-4-119B-2603
- Category (optimization tracks): data-processing
- Reference row (optimization tracks): mistral-small-4-data-processing-cpu16
- Best-use tracks: none
- Team lead: @keell0renz
- Branch of the public fork that holds the final code: opt-mistral

## What changed and why

We accelerate single-process raw-text dataset preparation in `halo/data/preprocessed/` without changing packed bin outputs. PyArrow `StringArray` chunks feed directly into probe-verified `gigatoken` across 16 threads (`halo/data/preprocessed/tokenization.py`) and finalize truncation, EOS append, and empty-row compaction on flat `uint32`/`int32` buffers in C++17 without boxing Python integers (`halo/data/preprocessed/fast_text_pack.py`). A parallel C++17 OpenMP Segment-Tree Best-Fit-Decreasing packer replicates `trl.data_utils._pack_bfd` bit-for-bit and overlaps compilation with Parquet and tokenizer loading (`halo/data/sources/loading.py`, `halo/data/preprocessed/prepare_dataset_tool.py`). The shared library compiles cold per process into a non-`noexec` process-private temporary directory resolved via `halo/hardware.py` (`resolve_exec_cache_dir`), so it runs cleanly under `docker --read-only --tmpfs /tmp`.

## Result

Headline: 4868.3 to 15076.1 rows/s (3.0968x, +209.68%) on 16 pinned CPUs (CPUs 0-15) for `mistralai/Mistral-Small-4-119B-2603`, `mistral-small-4-data-processing-cpu16`, 3 interleaved cold repeats per side, launch-to-exit 34.0s to 20.6s (warm-up 19.2s, warm-up/median 0.95), passing `inputs`, `batch_digests`, and `cold_launches` on every repeat (`competition/result.json`).

- whole sample: 4868.3 -> 15076.1 rows/s

## How to reproduce

```bash
python scripts/benchmarks/reference/compare.py measure mistral-small-4-data-processing-cpu16
```

Needs 16 pinned CPUs (RTX 6000 PRO host) and takes 2 minutes.

## What it builds on

nothing

## Limits

Applies to single-process raw-text scratch builds with probe-verified Rust/`gigatoken` tokenizers; multi-rank shared-cache builds, chat-templated datasets, and Python-only slow tokenizers retain the stock `coordinated_map` and `coordinated_pack` paths. If no C++17 compiler is available or loading fails, `fast_text_pack` logs a warning and falls back to Python packing. Toggleable via `HALO_FAST_TEXT_PREPARATION=0`.

## Acknowledgment

- Rules read and accepted by: @keell0renz, 2026-12-10
