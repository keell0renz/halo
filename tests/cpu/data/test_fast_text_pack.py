#!/usr/bin/env python
"""Bit-exact equivalence and boundary-rejection tests for C++17 raw-text finalization and Segment-Tree BFD packing."""

from __future__ import annotations

import importlib
import sys
import types
from collections import deque
from types import SimpleNamespace
from typing import Any

import pyarrow as pa
import pytest
from datasets import Dataset

import halo.data.preprocessed.fast_text_pack as fast_text_pack_mod
from halo.data.pipeline.text_rows import build_text_row_processor
from halo.data.preprocessed.fast_text_pack import (
    finalize_arrow_token_chunk,
    find_verified_gigatoken,
    get_fast_prep_lib,
    pack_bfd_table_fast,
)


def _reference_finalize(
    rows: list[list[int]],
    *,
    cap: int,
    eos_id: int | None,
    truncate: bool,
    add_eos: bool,
) -> tuple[list[list[int]], list[list[int]]]:
    out_ids: list[list[int]] = []
    out_mask: list[list[int]] = []
    eff_cap = max(0, cap)
    for row in rows:
        sliced = row[:eff_cap] if truncate else list(row)
        if add_eos and eos_id is not None:
            sliced = [*sliced, eos_id]
        if sliced:
            out_ids.append(sliced)
            out_mask.append([1] * len(sliced))
    return out_ids, out_mask


def _reference_pack_bfd(
    docs: list[list[int]],
    labels: list[list[int]] | None,
    *,
    seq_length: int,
    batch_rows: int,
    strategy: str,
) -> tuple[list[list[int]], list[list[int]] | None, list[list[int]]]:
    packed_ids: list[list[int]] = []
    packed_lbls: list[list[int]] | None = [] if labels is not None else None
    packed_lens: list[list[int]] = []

    for start in range(0, len(docs), batch_rows):
        sub_docs = docs[start : start + batch_rows]
        sub_lbls = labels[start : start + batch_rows] if labels is not None else None
        frags: list[tuple[list[int], list[int] | None]] = []
        for idx, doc in enumerate(sub_docs):
            if not doc:
                continue
            lbl = sub_lbls[idx] if sub_lbls is not None else None
            if strategy == "bfd":
                frags.append((doc[:seq_length], lbl[:seq_length] if lbl is not None else None))
            else:
                for pos in range(0, len(doc), seq_length):
                    frags.append(
                        (
                            doc[pos : pos + seq_length],
                            lbl[pos : pos + seq_length] if lbl is not None else None,
                        )
                    )
        if not frags:
            continue
        # Stable descending sort by fragment length matches trl.data_utils._pack_bfd.
        ordered = sorted(range(len(frags)), key=lambda i: len(frags[i][0]), reverse=True)
        bins_ids: list[list[int]] = []
        bins_lbls: list[list[int]] = []
        bins_seqs: list[list[int]] = []
        space_to_bins: dict[int, deque[int]] = {seq_length: deque()}

        for frag_i in ordered:
            f_ids, f_lbl = frags[frag_i]
            length = len(f_ids)
            eligible = [sp for sp, q in space_to_bins.items() if sp >= length and (sp == seq_length or len(q) > 0)]
            best_space = min(eligible) if eligible else seq_length
            if best_space < seq_length:
                bin_id = space_to_bins[best_space].popleft()
            else:
                bin_id = len(bins_ids)
                bins_ids.append([])
                bins_lbls.append([])
                bins_seqs.append([])
            bins_ids[bin_id].extend(f_ids)
            if f_lbl is not None:
                bins_lbls[bin_id].extend(f_lbl)
            bins_seqs[bin_id].append(length)
            rem = best_space - length
            if rem > 0:
                space_to_bins.setdefault(rem, deque()).append(bin_id)

        packed_ids.extend(bins_ids)
        if packed_lbls is not None:
            packed_lbls.extend(bins_lbls)
        packed_lens.extend(bins_seqs)

    return packed_ids, packed_lbls, packed_lens


def test_finalize_arrow_token_chunk_matches_reference(subtests):
    assert get_fast_prep_lib() is not None, "C++17 fast_text_pack library failed to compile on host"
    sample_rows = [
        [],
        [10, 11, 12],
        [20, 21, 22, 23, 24, 25, 26],
        [],
        [99],
        [1, 2, 3, 4, 5],
    ]
    cases = [
        ("int32_trunc_eos", pa.list_(pa.int32()), 4, 2, True, True),
        ("int32_notrunc_noeos", pa.list_(pa.int32()), 4, None, False, False),
        ("int64_trunc_eos", pa.list_(pa.int64()), 4, 2, True, True),
        ("large_list_trunc_noeos", pa.large_list(pa.int32()), 5, 9, True, False),
        ("large_list_notrunc_eos", pa.large_list(pa.int32()), 3, 77, False, True),
    ]
    assert cases
    for label, arrow_type, cap, eos_id, truncate, add_eos in cases:
        with subtests.test(label):
            arr = pa.array(sample_rows, type=arrow_type)
            got_tbl = finalize_arrow_token_chunk(
                arr,
                cap=cap,
                eos_id=eos_id,
                truncate=truncate,
                add_eos=add_eos,
            )
            exp_ids, exp_mask = _reference_finalize(
                sample_rows,
                cap=cap,
                eos_id=eos_id,
                truncate=truncate,
                add_eos=add_eos,
            )
            assert got_tbl is not None
            assert got_tbl["input_ids"].to_pylist() == exp_ids
            assert got_tbl["attention_mask"].to_pylist() == exp_mask


def test_pack_bfd_table_fast_matches_reference_across_strategies(subtests):
    docs = [[101 + j for j in range((i * 7 + 3) % 19)] for i in range(45)]
    labels = [[-100, *row[1:]] if row else [] for row in docs]
    cases = [
        ("bfd_ids_only", "bfd", False, 12, 11),
        ("bfd_with_labels", "bfd", True, 12, 11),
        ("bfd_split_ids_only", "bfd_split", False, 10, 9),
        ("bfd_split_with_labels", "bfd_split", True, 10, 9),
    ]
    assert cases
    for name, strategy, with_labels, seq_len, batch_rows in cases:
        with subtests.test(name):
            cols = {"input_ids": pa.array(docs, type=pa.list_(pa.int32()))}
            if with_labels:
                cols["labels"] = pa.array(labels, type=pa.list_(pa.int32()))
            tbl = pa.table(cols)
            got = pack_bfd_table_fast(
                tbl,
                seq_length=seq_len,
                batch_rows=batch_rows,
                strategy=strategy,
                num_threads=2,
            )
            exp_ids, exp_lbls, exp_seqs = _reference_pack_bfd(
                docs,
                labels if with_labels else None,
                seq_length=seq_len,
                batch_rows=batch_rows,
                strategy=strategy,
            )
            assert got is not None
            assert got["input_ids"].to_pylist() == exp_ids
            assert got["seq_lengths"].to_pylist() == exp_seqs
            if with_labels:
                assert got["labels"].to_pylist() == exp_lbls


def test_pack_bfd_table_fast_rejects_malformed_inputs():
    valid_ids = pa.array([[1, 2, 3], [4, 5]], type=pa.list_(pa.int32()))
    bad_lbls = pa.array([[1, 2], [3, 4, 5]], type=pa.list_(pa.int32()))
    mismatched_tbl = pa.table({"input_ids": valid_ids, "labels": bad_lbls})
    assert pack_bfd_table_fast(mismatched_tbl, seq_length=8, batch_rows=4, strategy="bfd", num_threads=1) is None
    assert (
        pack_bfd_table_fast(
            pa.table({"input_ids": valid_ids}),
            seq_length=8,
            batch_rows=4,
            strategy="unsupported_strategy",
            num_threads=1,
        )
        is None
    )


class _FakeAkArray:
    def __init__(self, rows: list[Any], *, large: bool = False) -> None:
        self.rows = rows
        self.large = large


class _FakeAwkward:
    @staticmethod
    def from_arrow(arr: pa.Array | pa.ChunkedArray) -> _FakeAkArray:
        large = pa.types.is_large_string(arr.type) or pa.types.is_large_list(arr.type)
        return _FakeAkArray(arr.to_pylist(), large=large)

    @staticmethod
    def drop_none(arr: _FakeAkArray) -> _FakeAkArray:
        return _FakeAkArray([x for x in arr.rows if x is not None], large=arr.large)

    @staticmethod
    def to_arrow(arr: _FakeAkArray, **_kwargs: Any) -> pa.Array:
        list_type = pa.large_list(pa.int32()) if arr.large else pa.list_(pa.int32())
        return pa.array(arr.rows, type=list_type)


class _WordBackend:
    """Deterministic whitespace+byte tokenizer backend matching HF ``tokenizers`` fast backend contract."""

    def __init__(self) -> None:
        self.truncation_max_length: int | None = None
        self.padding_enabled: bool = False

    def enable_truncation(self, max_length: int) -> None:
        self.truncation_max_length = int(max_length)

    def no_truncation(self) -> None:
        self.truncation_max_length = None

    def enable_padding(self, **_kwargs: Any) -> None:
        self.padding_enabled = True

    def no_padding(self) -> None:
        self.padding_enabled = False

    @staticmethod
    def encode(text: str) -> list[int]:
        return [100 + (sum(ord(ch) for ch in tok) % 900) for tok in text.split()]

    def encode_batch_fast(self, texts: list[str], add_special_tokens: bool = False) -> list[Any]:
        del add_special_tokens
        out = []
        for t in texts:
            ids = self.encode(t)
            if self.truncation_max_length is not None:
                ids = ids[: self.truncation_max_length]
            out.append(SimpleNamespace(ids=ids))
        return out


class _WordTokenizer:
    eos_token_id = 2

    def __init__(self) -> None:
        self._backend = _WordBackend()

    def __call__(
        self,
        texts: str | list[str],
        *,
        add_special_tokens: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
    ) -> dict[str, Any]:
        del add_special_tokens
        if isinstance(texts, str):
            ids = self._backend.encode(texts)
            if truncation and max_length is not None:
                ids = ids[:max_length]
            return {"input_ids": ids, "attention_mask": [1] * len(ids)}
        ids_list: list[list[int]] = []
        masks: list[list[int]] = []
        for t in texts:
            ids = self._backend.encode(t)
            if truncation and max_length is not None:
                ids = ids[:max_length]
            ids_list.append(ids)
            masks.append([1] * len(ids))
        return {"input_ids": ids_list, "attention_mask": masks}


def _stub_optional_s3_modules() -> None:
    """Stub optional cloud S3 deps absent from local dev venv so pure-Arrow preprocessing tests run."""
    mods = (
        "s3fs",
        "boto3",
        "boto3.s3",
        "boto3.s3.transfer",
        "botocore",
        "botocore.config",
        "botocore.configprovider",
        "botocore.exceptions",
        "botocore.session",
    )
    for mod_name in mods:
        if mod_name in sys.modules:
            continue
        try:
            importlib.import_module(mod_name)
        except ImportError:
            stub = types.ModuleType(mod_name)
            if mod_name in ("boto3", "boto3.s3", "botocore"):
                stub.__path__ = []  # type: ignore[attr-defined]
            elif mod_name == "boto3.s3.transfer":
                stub.TransferConfig = object  # type: ignore[attr-defined]
            elif mod_name == "botocore.config":
                stub.Config = object  # type: ignore[attr-defined]
            elif mod_name == "botocore.configprovider":
                stub.ConfigChainFactory = object  # type: ignore[attr-defined]
            elif mod_name == "botocore.exceptions":
                stub.ClientError = Exception  # type: ignore[attr-defined]
                stub.NoCredentialsError = Exception  # type: ignore[attr-defined]
            elif mod_name == "botocore.session":
                stub.Session = object  # type: ignore[attr-defined]
            sys.modules[mod_name] = stub
    if hasattr(sys.modules.get("botocore"), "__path__") and not hasattr(sys.modules["botocore"], "session"):
        sys.modules["botocore"].session = sys.modules["botocore.session"]  # type: ignore[attr-defined]


def test_gigatoken_probe_and_raw_text_pack_match_stock_across_arrow_types(monkeypatch, subtests):
    """Verify Qwen3-like broken ak.Array gigatoken is caught and falls back to list[str] or HF backend bit-identically."""
    _stub_optional_s3_modules()
    PreprocessingConfig = importlib.import_module("halo.data.preprocessed.metadata").PreprocessingConfig
    _tokenize_raw_text_fast = importlib.import_module("halo.data.preprocessed.tokenization")._tokenize_raw_text_fast
    tok = _WordTokenizer()
    backend = tok._backend
    sample_docs = [
        "alpha beta gamma delta epsilon",
        "",
        "zeta eta theta",
        "the quick brown fox jumps over the lazy dog",
        None,
        "one two three four five six seven eight nine ten eleven twelve",
        "single",
        "qwen3 arrow large string verification probe with many distinct words",
    ] * 4

    def _make_fake_gigatoken(mode: str) -> Any:
        class _FakeGigaTokenizer:
            def __init__(self, _tokenizer: Any) -> None:
                pass

            def encode_batch(self, batch: Any, parallel: bool = False) -> _FakeAkArray:
                del parallel
                if mode == "ak_broken":
                    if isinstance(batch, _FakeAkArray):
                        # Reproduces Qwen3 gigatoken bug: mangles ak.Array into fixed 4-token container repr.
                        return _FakeAkArray([[10, 11, 12, 13] for _ in batch.rows], large=batch.large)
                    return _FakeAkArray([backend.encode(t) for t in batch], large=False)
                if mode == "ak_large_broken":
                    if isinstance(batch, _FakeAkArray) and batch.large:
                        return _FakeAkArray([[10, 11, 12, 13] for _ in batch.rows], large=True)
                    rows = batch.rows if isinstance(batch, _FakeAkArray) else batch
                    return _FakeAkArray([backend.encode(t) for t in rows], large=False)
                if mode == "ak_ok":
                    rows = batch.rows if isinstance(batch, _FakeAkArray) else batch
                    return _FakeAkArray([backend.encode(t) for t in rows], large=isinstance(batch, _FakeAkArray))
                rows = batch.rows if isinstance(batch, _FakeAkArray) else batch
                return _FakeAkArray([[999, 998] for _ in rows], large=False)

        return SimpleNamespace(Tokenizer=_FakeGigaTokenizer)

    monkeypatch.setattr(fast_text_pack_mod, "ak", _FakeAwkward)

    def _mutating_resolve(_tok: Any, _backend: str) -> str:
        # Reproduce halo/model_loading/tokenizer_backend.py:_TRUNCATION_PROBE_LENGTH = 4 mutation.
        backend.enable_truncation(max_length=4)
        backend.enable_padding()
        return "gigatoken"

    monkeypatch.setattr(fast_text_pack_mod, "resolve_tokenizer_backend", _mutating_resolve)

    # 1. Probe return contract across all 4 modes
    probe_samples = [d for d in sample_docs if isinstance(d, str) and d]
    for mode, expected_mode in (
        ("ak_ok", True),
        ("ak_broken", False),
        ("ak_large_broken", False),
        ("both_broken", None),
    ):
        with subtests.test(f"probe_{mode}"):
            monkeypatch.setattr(fast_text_pack_mod, "gigatoken", _make_fake_gigatoken(mode))
            res = find_verified_gigatoken(tok, backend, probe_samples)
            if expected_mode is None:
                assert res is None
            else:
                assert res is not None
                assert res[2] is expected_mode

    # 2. End-to-end _tokenize_raw_text_fast + pack_bfd_table_fast vs stock build_text_row_processor + _reference_pack_bfd
    cfg = PreprocessingConfig(
        model_name_or_path="dummy/model",
        text_field="text",
        max_length=16,
        append_eos=True,
        pack_sequences=True,
        packing_strategy="bfd_split",
        num_proc=2,
    )
    stock_fn = build_text_row_processor(
        tok,
        max_length=cfg.max_length,
        text_field=cfg.text_field,
        append_eos=cfg.append_eos,
        truncate=not cfg.pack_sequences,
    )
    stock_rows = [stock_fn({"text": d}) for d in sample_docs]
    valid_stock = [r for r in stock_rows if any(r["attention_mask"])]
    exp_ids = [r["input_ids"] for r in valid_stock]
    exp_mask = [r["attention_mask"] for r in valid_stock]
    exp_packed_ids, _, exp_packed_lens = _reference_pack_bfd(
        exp_ids,
        None,
        seq_length=16,
        batch_rows=10,
        strategy="bfd_split",
    )

    for arrow_name, arrow_type in (("string", pa.string()), ("large_string", pa.large_string())):
        # Build multi-chunk Arrow table to exercise ChunkedArray slicing.
        half = len(sample_docs) // 2
        col = pa.chunked_array(
            [
                pa.array(sample_docs[:half], type=arrow_type),
                pa.array(sample_docs[half:], type=arrow_type),
            ]
        )
        ds = Dataset(pa.table({"text": col}))
        for mode in ("ak_broken", "ak_large_broken", "ak_ok", "both_broken"):
            with subtests.test(f"e2e_{arrow_name}_{mode}"):
                monkeypatch.setattr(fast_text_pack_mod, "gigatoken", _make_fake_gigatoken(mode))
                got_ds = _tokenize_raw_text_fast(ds, tok, backend, cfg, "train")
                got_ids = got_ds.data.column("input_ids").to_pylist()
                got_mask = got_ds.data.column("attention_mask").to_pylist()
                assert got_ids == exp_ids
                assert got_mask == exp_mask

                packed = pack_bfd_table_fast(
                    pa.table({"input_ids": got_ds.data.column("input_ids")}),
                    seq_length=16,
                    batch_rows=10,
                    strategy="bfd_split",
                    num_threads=2,
                )
                assert packed is not None
                assert packed["input_ids"].to_pylist() == exp_packed_ids
                assert packed["seq_lengths"].to_pylist() == exp_packed_lens

    # 3. Residual truncation=4 set BEFORE _tokenize_raw_text_fast OR when resolve_tokenizer_backend raises
    def _mutating_raising_resolve(_tok: Any, _backend: str) -> str:
        backend.enable_truncation(max_length=4)
        backend.enable_padding()
        raise ValueError("incompatible tokenizer")

    monkeypatch.setattr(fast_text_pack_mod, "resolve_tokenizer_backend", _mutating_raising_resolve)
    monkeypatch.setattr(fast_text_pack_mod, "gigatoken", _make_fake_gigatoken("ak_ok"))
    backend.enable_truncation(max_length=4)
    backend.enable_padding()
    assert find_verified_gigatoken(tok, backend, probe_samples) is None
    assert backend.truncation_max_length is None
    assert backend.padding_enabled is False

    backend.enable_truncation(max_length=4)
    backend.enable_padding()
    ds_plain = Dataset(pa.table({"text": pa.array(sample_docs, type=pa.string())}))
    got_after_trunc = _tokenize_raw_text_fast(ds_plain, tok, backend, cfg, "train")
    assert got_after_trunc.data.column("input_ids").to_pylist() == exp_ids
    assert got_after_trunc.data.column("attention_mask").to_pylist() == exp_mask
    assert backend.truncation_max_length is None
    assert backend.padding_enabled is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
