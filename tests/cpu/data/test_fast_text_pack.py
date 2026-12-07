#!/usr/bin/env python
"""Bit-exact equivalence and boundary-rejection tests for C++17 raw-text finalization and Segment-Tree BFD packing."""

from __future__ import annotations

from collections import deque

import pyarrow as pa
import pytest

from halo.data.preprocessed.fast_text_pack import (
    finalize_arrow_token_chunk,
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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
