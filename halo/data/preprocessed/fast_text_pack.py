"""Per-process cold-compiled C++17/OpenMP accelerator for raw-text tokenization buffers and BFD packing.

Compiles a lightweight shared library into a process-private ``TemporaryDirectory`` (cleaned on exit) for
zero-``PyLong`` ``gigatoken`` buffer finalization and parallel Segment-Tree ``bfd`` / ``bfd_split`` packing.
"""

from __future__ import annotations

import atexit
import contextlib
import ctypes
import hashlib
import logging
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Any

import numpy as np
import pyarrow as pa

from halo.hardware import resolve_exec_cache_dir
from halo.model_loading.tokenizer_backend import resolve_tokenizer_backend

try:
    import awkward as ak
except ImportError:
    ak = None  # type: ignore[assignment]

try:
    import gigatoken
except ImportError:
    gigatoken = None  # type: ignore[assignment]

logger = logging.getLogger(__name__)

_CPP_SOURCE = r"""
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <deque>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct Fragment {
    int64_t src_offset;
    int32_t len;
};

struct Bin {
    std::vector<Fragment> frags;
    int32_t total_len = 0;
};

class SegmentTree {
public:
    explicit SegmentTree(int32_t maxval) {
        tree_size_ = 1;
        while (tree_size_ < maxval) {
            tree_size_ <<= 1;
        }
        tree_.assign(static_cast<size_t>(2 * tree_size_), 0);
    }

    inline void add(int32_t val) {
        int32_t i = tree_size_ + val - 1;
        tree_[i] = val;
        while (i > 1) {
            i >>= 1;
            int32_t left = tree_[i << 1];
            int32_t right = tree_[(i << 1) + 1];
            tree_[i] = (left >= right) ? left : right;
        }
    }

    inline void remove(int32_t val) {
        int32_t i = tree_size_ + val - 1;
        tree_[i] = 0;
        while (i > 1) {
            i >>= 1;
            int32_t left = tree_[i << 1];
            int32_t right = tree_[(i << 1) + 1];
            tree_[i] = (left >= right) ? left : right;
        }
    }

    inline int32_t search(int32_t val) const {
        int32_t i = 1;
        while (i < tree_size_) {
            if (tree_[i << 1] >= val) {
                i = i << 1;
            } else {
                i = (i << 1) + 1;
            }
        }
        return tree_[i];
    }

private:
    int32_t tree_size_;
    std::vector<int32_t> tree_;
};

struct BatchResult {
    std::vector<Bin> bins;
    int64_t num_frags = 0;
    int64_t num_tokens = 0;
};

struct PackPlan {
    std::vector<BatchResult> batches;
    std::vector<int64_t> bin_prefix;
    std::vector<int64_t> frag_prefix;
    std::vector<int64_t> tok_prefix;
    int64_t total_bins = 0;
    int64_t total_frags = 0;
    int64_t total_tokens = 0;
};

inline int64_t read_offset(const void* offsets, int32_t is_i64, int64_t idx) {
    if (is_i64) {
        return static_cast<const int64_t*>(offsets)[idx];
    }
    return static_cast<int64_t>(static_cast<const int32_t*>(offsets)[idx]);
}

}  // namespace

extern "C" {

void halo_finalize_tokens_count(
    const void* in_offsets,
    int32_t offsets_is_i64,
    int64_t n_rows,
    int64_t cap,
    int32_t truncate,
    int32_t add_eos,
    int64_t* out_rows,
    int64_t* out_tokens
) {
    int64_t rows = 0;
    int64_t toks = 0;
    const int64_t eff_cap = (cap > 0) ? cap : 0;
    for (int64_t r = 0; r < n_rows; ++r) {
        int64_t s = read_offset(in_offsets, offsets_is_i64, r);
        int64_t e = read_offset(in_offsets, offsets_is_i64, r + 1);
        int64_t len = e - s;
        if (truncate && len > eff_cap) {
            len = eff_cap;
        }
        int64_t final_len = len + (add_eos ? 1 : 0);
        if (final_len > 0) {
            ++rows;
            toks += final_len;
        }
    }
    *out_rows = rows;
    *out_tokens = toks;
}

void halo_finalize_tokens_fill(
    const void* in_offsets,
    int32_t offsets_is_i64,
    const uint32_t* in_vals,
    int64_t n_rows,
    int64_t cap,
    int32_t eos_id,
    int32_t truncate,
    int32_t add_eos,
    int32_t* out_offsets,
    int32_t* out_vals
) {
    int64_t row_cursor = 0;
    int64_t tok_cursor = 0;
    const int64_t eff_cap = (cap > 0) ? cap : 0;
    out_offsets[0] = 0;
    for (int64_t r = 0; r < n_rows; ++r) {
        int64_t s = read_offset(in_offsets, offsets_is_i64, r);
        int64_t e = read_offset(in_offsets, offsets_is_i64, r + 1);
        int64_t len = e - s;
        if (truncate && len > eff_cap) {
            len = eff_cap;
        }
        int64_t final_len = len + (add_eos ? 1 : 0);
        if (final_len > 0) {
            if (len > 0) {
                std::memcpy(out_vals + tok_cursor, in_vals + s, static_cast<size_t>(len) * sizeof(int32_t));
                tok_cursor += len;
            }
            if (add_eos) {
                out_vals[tok_cursor++] = eos_id;
            }
            out_offsets[++row_cursor] = static_cast<int32_t>(tok_cursor);
        }
    }
}

void* halo_pack_bfd_plan(
    const void* in_offsets,
    int32_t offsets_is_i64,
    int64_t total_rows,
    int64_t batch_rows,
    int32_t seq_length,
    int32_t overflow_mode,
    int32_t num_threads,
    int64_t* out_total_bins,
    int64_t* out_total_frags,
    int64_t* out_total_tokens
) {
    const int64_t num_batches = (total_rows + batch_rows - 1) / batch_rows;
    auto* plan = new PackPlan();
    plan->batches.resize(static_cast<size_t>(num_batches));

    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads > 0 ? num_threads : 1)
    #else
    (void)num_threads;
    #endif
    for (int64_t b = 0; b < num_batches; ++b) {
        const int64_t r_start = b * batch_rows;
        const int64_t r_end = std::min<int64_t>(total_rows, r_start + batch_rows);

        std::vector<Fragment> frags;
        frags.reserve(static_cast<size_t>(r_end - r_start));
        for (int64_t r = r_start; r < r_end; ++r) {
            int64_t s = read_offset(in_offsets, offsets_is_i64, r);
            int64_t raw_len = read_offset(in_offsets, offsets_is_i64, r + 1) - s;
            if (raw_len <= 0) {
                continue;
            }
            if (overflow_mode == 0) {
                int32_t flen = static_cast<int32_t>(std::min<int64_t>(raw_len, seq_length));
                frags.push_back(Fragment{s, flen});
            } else {
                for (int64_t pos = 0; pos < raw_len; pos += seq_length) {
                    int32_t flen = static_cast<int32_t>(std::min<int64_t>(seq_length, raw_len - pos));
                    frags.push_back(Fragment{s + pos, flen});
                }
            }
        }

        BatchResult& res = plan->batches[static_cast<size_t>(b)];
        if (frags.empty()) {
            continue;
        }

        const int32_t n_frags = static_cast<int32_t>(frags.size());
        std::vector<int32_t> order(static_cast<size_t>(n_frags));
        for (int32_t i = 0; i < n_frags; ++i) {
            order[static_cast<size_t>(i)] = i;
        }
        std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b_idx) {
            return frags[static_cast<size_t>(a)].len > frags[static_cast<size_t>(b_idx)].len;
        });

        SegmentTree seg_tree(seq_length);
        seg_tree.add(seq_length);
        std::vector<std::deque<int32_t>> space_to_bin(static_cast<size_t>(seq_length + 1));
        res.bins.reserve(static_cast<size_t>(n_frags));

        int64_t tok_sum = 0;
        for (int32_t idx : order) {
            const Fragment& fg = frags[static_cast<size_t>(idx)];
            const int32_t length = fg.len;
            const int32_t space = seg_tree.search(length);
            int32_t bin_id;
            if (space < seq_length) {
                auto& q = space_to_bin[static_cast<size_t>(space)];
                bin_id = q.front();
                q.pop_front();
            } else {
                bin_id = static_cast<int32_t>(res.bins.size());
                res.bins.emplace_back();
            }
            Bin& target_bin = res.bins[static_cast<size_t>(bin_id)];
            target_bin.frags.push_back(fg);
            target_bin.total_len += length;
            tok_sum += length;

            if (space < seq_length && space_to_bin[static_cast<size_t>(space)].empty()) {
                seg_tree.remove(space);
            }
            const int32_t rem = space - length;
            space_to_bin[static_cast<size_t>(rem)].push_back(bin_id);
            if (rem > 0) {
                seg_tree.add(rem);
            }
        }
        res.num_frags = n_frags;
        res.num_tokens = tok_sum;
    }

    plan->bin_prefix.resize(static_cast<size_t>(num_batches + 1), 0);
    plan->frag_prefix.resize(static_cast<size_t>(num_batches + 1), 0);
    plan->tok_prefix.resize(static_cast<size_t>(num_batches + 1), 0);
    for (int64_t b = 0; b < num_batches; ++b) {
        const BatchResult& res = plan->batches[static_cast<size_t>(b)];
        plan->bin_prefix[static_cast<size_t>(b + 1)] =
            plan->bin_prefix[static_cast<size_t>(b)] + static_cast<int64_t>(res.bins.size());
        plan->frag_prefix[static_cast<size_t>(b + 1)] =
            plan->frag_prefix[static_cast<size_t>(b)] + res.num_frags;
        plan->tok_prefix[static_cast<size_t>(b + 1)] =
            plan->tok_prefix[static_cast<size_t>(b)] + res.num_tokens;
    }
    plan->total_bins = plan->bin_prefix[static_cast<size_t>(num_batches)];
    plan->total_frags = plan->frag_prefix[static_cast<size_t>(num_batches)];
    plan->total_tokens = plan->tok_prefix[static_cast<size_t>(num_batches)];

    *out_total_bins = plan->total_bins;
    *out_total_frags = plan->total_frags;
    *out_total_tokens = plan->total_tokens;
    return static_cast<void*>(plan);
}

void halo_pack_bfd_materialize_i32(
    void* plan_ptr,
    const int32_t* in_vals,
    const int32_t* in_labels,
    int32_t num_threads,
    void* out_tok_offsets,
    int32_t out_tok_offsets_i64,
    int32_t* out_tok_vals,
    int32_t* out_label_vals,
    int32_t* out_seq_offsets,
    int32_t* out_seq_vals
) {
    auto* plan = static_cast<PackPlan*>(plan_ptr);
    const int64_t num_batches = static_cast<int64_t>(plan->batches.size());

    if (out_tok_offsets_i64) {
        static_cast<int64_t*>(out_tok_offsets)[0] = 0;
    } else {
        static_cast<int32_t*>(out_tok_offsets)[0] = 0;
    }
    out_seq_offsets[0] = 0;

    #ifdef _OPENMP
    #pragma omp parallel for schedule(dynamic, 1) num_threads(num_threads > 0 ? num_threads : 1)
    #else
    (void)num_threads;
    #endif
    for (int64_t b = 0; b < num_batches; ++b) {
        const BatchResult& res = plan->batches[static_cast<size_t>(b)];
        int64_t bin_cur = plan->bin_prefix[static_cast<size_t>(b)];
        int64_t frag_cur = plan->frag_prefix[static_cast<size_t>(b)];
        int64_t tok_cur = plan->tok_prefix[static_cast<size_t>(b)];

        for (const Bin& bin : res.bins) {
            for (const Fragment& fg : bin.frags) {
                std::memcpy(
                    out_tok_vals + tok_cur,
                    in_vals + fg.src_offset,
                    static_cast<size_t>(fg.len) * sizeof(int32_t)
                );
                if (in_labels != nullptr && out_label_vals != nullptr) {
                    std::memcpy(
                        out_label_vals + tok_cur,
                        in_labels + fg.src_offset,
                        static_cast<size_t>(fg.len) * sizeof(int32_t)
                    );
                }
                tok_cur += fg.len;
                out_seq_vals[frag_cur++] = fg.len;
            }
            ++bin_cur;
            if (out_tok_offsets_i64) {
                static_cast<int64_t*>(out_tok_offsets)[bin_cur] = tok_cur;
            } else {
                static_cast<int32_t*>(out_tok_offsets)[bin_cur] = static_cast<int32_t>(tok_cur);
            }
            out_seq_offsets[bin_cur] = static_cast<int32_t>(frag_cur);
        }
    }

    delete plan;
}

void halo_pack_bfd_free(void* plan_ptr) {
    delete static_cast<PackPlan*>(plan_ptr);
}

}  // extern "C"
"""

_lib_lock = threading.Lock()
_lib_handle: ctypes.CDLL | None = None
_lib_failed = False
_temp_dir: tempfile.TemporaryDirectory[str] | None = None


def _cleanup_temp_dir() -> None:
    global _temp_dir
    if _temp_dir is not None:
        with contextlib.suppress(Exception):
            _temp_dir.cleanup()
        _temp_dir = None


def get_fast_prep_lib() -> ctypes.CDLL | None:
    """Compile and load the per-process C++17 helper once per Python process (strictly cold across launches)."""
    global _lib_handle, _lib_failed, _temp_dir
    if _lib_handle is not None:
        return _lib_handle
    if _lib_failed:
        return None
    with _lib_lock:
        if _lib_handle is not None:
            return _lib_handle
        if _lib_failed:
            return None
        compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
        if compiler is None:
            logger.warning(
                "fast_text_pack C++17 helper unavailable (no C++ compiler found); falling back to Python packing."
            )
            _lib_failed = True
            return None
        src_hash = hashlib.sha256(_CPP_SOURCE.encode("utf-8")).hexdigest()[:12]
        exec_root = resolve_exec_cache_dir("fast_prep")
        tmpdir = tempfile.TemporaryDirectory(prefix=f"halo_fast_prep_{src_hash}_", dir=str(exec_root))
        atexit.register(_cleanup_temp_dir)
        _temp_dir = tmpdir
        src_path = os.path.join(tmpdir.name, "fast_prep.cpp")
        so_path = os.path.join(tmpdir.name, "fast_prep.so")
        with open(src_path, "w", encoding="utf-8") as fh:
            fh.write(_CPP_SOURCE)

        flag_trials: tuple[list[str], ...] = ([],) if sys.platform == "darwin" else (["-fopenmp"], [])
        last_reason = "compilation failed"
        for extra_flags in flag_trials:
            cmd = [compiler, "-O2", "-std=c++17", "-shared", "-fPIC", *extra_flags, src_path, "-o", so_path]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            if res.returncode == 0 and os.path.isfile(so_path):
                try:
                    lib = ctypes.CDLL(so_path)
                    _bind_signatures(lib)
                    _lib_handle = lib
                    return lib
                except OSError as exc:
                    last_reason = str(exc)
                    continue
            elif res.stderr.strip():
                last_reason = res.stderr.strip().splitlines()[-1][:200]

        logger.warning("fast_text_pack C++17 helper unavailable (%s); falling back to Python packing.", last_reason)
        _lib_failed = True
        return None


def warm_fast_prep_lib_async() -> None:
    """Kick off cold C++ compilation in a background thread within the active CPU affinity set."""
    if _lib_handle is not None or _lib_failed:
        return
    threading.Thread(target=get_fast_prep_lib, daemon=True).start()


def finalize_arrow_token_chunk(
    raw_list_array: pa.ListArray | pa.LargeListArray,
    *,
    cap: int,
    eos_id: int | None,
    truncate: bool,
    add_eos: bool,
) -> pa.Table | None:
    """Apply optional truncation + EOS append + empty-row drop on a ``ListArray<uint32/int32>`` with zero ``PyLong``s."""
    n_rows = len(raw_list_array)
    if n_rows == 0:
        return None
    lib = get_fast_prep_lib()
    if lib is None:
        return None

    if not (pa.types.is_list(raw_list_array.type) or pa.types.is_large_list(raw_list_array.type)):
        return None
    if raw_list_array.null_count > 0 or raw_list_array.values.null_count > 0:
        return None

    # Slice-safe offset extraction: slice offsets start at raw_list_array.offset into buffers()[1].
    offsets_arr = raw_list_array.offsets
    offsets_np = offsets_arr.to_numpy(zero_copy_only=False)
    is_i64 = int(offsets_np.dtype == np.int64)
    if not is_i64 and offsets_np.dtype != np.int32:
        offsets_np = offsets_np.astype(np.int64)
        is_i64 = 1
    offsets_np = np.ascontiguousarray(offsets_np)

    # raw_list_array.values holds the full child array starting at index 0 (which offsets_np indexes into directly).
    vals_np = raw_list_array.values.to_numpy(zero_copy_only=False)
    if vals_np.dtype not in (np.int32, np.uint32):
        vals_np = vals_np.astype(np.int32)
    vals_np = np.ascontiguousarray(vals_np)

    out_rows = ctypes.c_int64(0)
    out_tokens = ctypes.c_int64(0)
    lib.halo_finalize_tokens_count(
        ctypes.c_void_p(offsets_np.ctypes.data),
        ctypes.c_int32(is_i64),
        ctypes.c_int64(n_rows),
        ctypes.c_int64(cap),
        ctypes.c_int32(1 if truncate else 0),
        ctypes.c_int32(1 if add_eos else 0),
        ctypes.byref(out_rows),
        ctypes.byref(out_tokens),
    )
    if out_rows.value == 0:
        return None
    if out_tokens.value >= 2_147_483_647:
        # Guard >2B tokens in a single chunk: caller falls back or uses smaller chunks.
        return None

    out_off_np = np.empty(out_rows.value + 1, dtype=np.int32)
    out_val_np = np.empty(out_tokens.value, dtype=np.int32)
    lib.halo_finalize_tokens_fill(
        ctypes.c_void_p(offsets_np.ctypes.data),
        ctypes.c_int32(is_i64),
        ctypes.c_void_p(vals_np.ctypes.data),
        ctypes.c_int64(n_rows),
        ctypes.c_int64(cap),
        ctypes.c_int32(int(eos_id) if eos_id is not None else 0),
        ctypes.c_int32(1 if truncate else 0),
        ctypes.c_int32(1 if add_eos else 0),
        ctypes.c_void_p(out_off_np.ctypes.data),
        ctypes.c_void_p(out_val_np.ctypes.data),
    )
    ones_np = np.ones(out_tokens.value, dtype=np.int8)
    pa_off = pa.array(out_off_np, type=pa.int32())
    input_ids_arr = pa.ListArray.from_arrays(pa_off, pa.array(out_val_np, type=pa.int32()))
    mask_arr = pa.ListArray.from_arrays(pa_off, pa.array(ones_np, type=pa.int8()))
    return pa.table({"input_ids": input_ids_arr, "attention_mask": mask_arr})


def pack_bfd_table_fast(
    doc_table: pa.Table,
    *,
    seq_length: int,
    batch_rows: int,
    strategy: str,
    num_threads: int,
) -> pa.Table | None:
    """Pack ``doc_table`` in ``batch_rows`` chunks using parallel C++17 Segment-Tree BFD; ``None`` if unsupported."""
    if strategy not in ("bfd", "bfd_split"):
        return None
    col_names = list(doc_table.column_names)
    if col_names not in (["input_ids"], ["input_ids", "labels"]):
        return None
    lib = get_fast_prep_lib()
    if lib is None:
        return None

    combined = doc_table.combine_chunks()
    ids_col = combined.column("input_ids").chunks[0]
    if not (pa.types.is_list(ids_col.type) or pa.types.is_large_list(ids_col.type)):
        return None
    if ids_col.type.value_type != pa.int32() or ids_col.null_count > 0 or ids_col.values.null_count > 0:
        return None

    has_labels = "labels" in col_names
    labels_vals_np: np.ndarray | None = None
    if has_labels:
        lbl_col = combined.column("labels").chunks[0]
        if lbl_col.type != ids_col.type or lbl_col.null_count > 0 or lbl_col.values.null_count > 0:
            return None
        # Verify identical row offsets between input_ids and labels before sharing fragment slices.
        if not lbl_col.offsets.equals(ids_col.offsets):
            return None
        labels_vals_np = np.ascontiguousarray(lbl_col.values.to_numpy(zero_copy_only=False))

    offsets_np = np.ascontiguousarray(ids_col.offsets.to_numpy(zero_copy_only=False))
    is_i64 = int(offsets_np.dtype == np.int64)
    if not is_i64 and offsets_np.dtype != np.int32:
        offsets_np = np.ascontiguousarray(offsets_np.astype(np.int64))
        is_i64 = 1
    vals_np = np.ascontiguousarray(ids_col.values.to_numpy(zero_copy_only=False))

    total_rows = combined.num_rows
    if total_rows == 0:
        return None

    overflow_mode = 0 if strategy == "bfd" else 1
    total_bins = ctypes.c_int64(0)
    total_frags = ctypes.c_int64(0)
    total_tokens = ctypes.c_int64(0)

    plan_ptr = lib.halo_pack_bfd_plan(
        ctypes.c_void_p(offsets_np.ctypes.data),
        ctypes.c_int32(is_i64),
        ctypes.c_int64(total_rows),
        ctypes.c_int64(batch_rows),
        ctypes.c_int32(seq_length),
        ctypes.c_int32(overflow_mode),
        ctypes.c_int32(max(1, int(num_threads))),
        ctypes.byref(total_bins),
        ctypes.byref(total_frags),
        ctypes.byref(total_tokens),
    )
    if not plan_ptr:
        return None

    try:
        use_large = pa.types.is_large_list(ids_col.type) or total_tokens.value >= 2_147_483_647
        if total_frags.value >= 2_147_483_647:
            lib.halo_pack_bfd_free(ctypes.c_void_p(plan_ptr))
            plan_ptr = None
            return None

        out_tok_off = np.empty(total_bins.value + 1, dtype=np.int64 if use_large else np.int32)
        out_tok_val = np.empty(total_tokens.value, dtype=np.int32)
        out_lbl_val = np.empty(total_tokens.value, dtype=np.int32) if has_labels else None
        out_seq_off = np.empty(total_bins.value + 1, dtype=np.int32)
        out_seq_val = np.empty(total_frags.value, dtype=np.int32)

        lib.halo_pack_bfd_materialize_i32(
            ctypes.c_void_p(plan_ptr),
            ctypes.c_void_p(vals_np.ctypes.data),
            ctypes.c_void_p(labels_vals_np.ctypes.data) if labels_vals_np is not None else ctypes.c_void_p(0),
            ctypes.c_int32(max(1, int(num_threads))),
            ctypes.c_void_p(out_tok_off.ctypes.data),
            ctypes.c_int32(1 if use_large else 0),
            ctypes.c_void_p(out_tok_val.ctypes.data),
            ctypes.c_void_p(out_lbl_val.ctypes.data) if out_lbl_val is not None else ctypes.c_void_p(0),
            ctypes.c_void_p(out_seq_off.ctypes.data),
            ctypes.c_void_p(out_seq_val.ctypes.data),
        )
        plan_ptr = None  # freed inside halo_pack_bfd_materialize_i32
    finally:
        if plan_ptr:
            lib.halo_pack_bfd_free(ctypes.c_void_p(plan_ptr))

    list_cls = pa.LargeListArray if use_large else pa.ListArray
    pa_tok_off = pa.array(out_tok_off, type=pa.int64() if use_large else pa.int32())
    ids_packed = list_cls.from_arrays(pa_tok_off, pa.array(out_tok_val, type=pa.int32()))
    seq_packed = pa.ListArray.from_arrays(
        pa.array(out_seq_off, type=pa.int32()),
        pa.array(out_seq_val, type=pa.int32()),
    )
    arrays: list[pa.Array] = [ids_packed]
    names: list[str] = ["input_ids"]
    if has_labels and out_lbl_val is not None:
        arrays.append(list_cls.from_arrays(pa_tok_off, pa.array(out_lbl_val, type=pa.int32())))
        names.append("labels")
    arrays.append(seq_packed)
    names.append("seq_lengths")
    return pa.Table.from_arrays(arrays, names=names)


def clear_backend_truncation_and_padding(backend: Any) -> None:
    """Reset stale Rust ``tokenizers`` truncation/padding state before direct ``backend.encode_batch_fast`` calls."""
    if hasattr(backend, "no_truncation"):
        backend.no_truncation()
    if hasattr(backend, "no_padding"):
        backend.no_padding()


def find_verified_gigatoken(
    tokenizer: Any,
    backend: Any,
    sample_texts: list[str],
    *,
    cap: int | None = None,
    eos_id: int | None = None,
    truncate: bool = False,
    add_eos: bool = False,
) -> tuple[Any, Any, bool] | None:
    """Return ``(gigatoken.Tokenizer, awkward_module, accepts_ak_array)`` when bit-identical end-to-end on probes."""
    if gigatoken is None or ak is None:
        return None
    probes = [p for p in sample_texts[:32] if isinstance(p, str) and p]
    if not probes:
        return None
    try:
        try:
            resolve_tokenizer_backend(tokenizer, "gigatoken")
        finally:
            # resolve_tokenizer_backend probes truncation at max_length=4, leaving the Rust backend truncated.
            clear_backend_truncation_and_padding(backend)
            tok_backend = getattr(tokenizer, "backend_tokenizer", None)
            if tok_backend is not None and tok_backend is not backend:
                clear_backend_truncation_and_padding(tok_backend)
        gtok = gigatoken.Tokenizer(tokenizer)
        expected = [enc.ids for enc in backend.encode_batch_fast(probes, add_special_tokens=False)]
        probe_cap = (1 << 20) if cap is None else cap
        expected_fin: list[list[int]] = []
        for ids in expected:
            row = ids[:probe_cap] if (truncate and len(ids) > probe_cap) else list(ids)
            if add_eos and eos_id is not None:
                row.append(eos_id)
            if row:
                expected_fin.append(row)
    except Exception:
        return None

    def _verify_ak_output(ak_out: Any) -> bool:
        pa_raw = ak.to_arrow(ak_out, list_to32=False, extensionarray=False)
        if isinstance(pa_raw, pa.ChunkedArray):
            pa_raw = pa_raw.combine_chunks()
        if pa_raw.to_pylist() != expected:
            return False
        if expected_fin and get_fast_prep_lib() is not None:
            tbl = finalize_arrow_token_chunk(
                pa_raw,
                cap=probe_cap,
                eos_id=eos_id if cap is not None else None,
                truncate=truncate if cap is not None else False,
                add_eos=add_eos if cap is not None else False,
            )
            if tbl is None or tbl.column("input_ids").to_pylist() != expected_fin:
                return False
        return True

    ak_ok = True
    for pa_type in (pa.string(), pa.large_string()):
        try:
            ak_probe = ak.drop_none(ak.from_arrow(pa.array(probes, type=pa_type)))
            ak_out = gtok.encode_batch(ak_probe, parallel=False)
            if not _verify_ak_output(ak_out):
                ak_ok = False
                break
        except Exception:
            ak_ok = False
            break
    if ak_ok:
        return gtok, ak, True

    try:
        list_out = gtok.encode_batch(probes, parallel=False)
        if _verify_ak_output(list_out):
            return gtok, ak, False
    except Exception:
        return None
    return None


# --- internal ---


def _bind_signatures(lib: ctypes.CDLL) -> None:
    lib.halo_finalize_tokens_count.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.halo_finalize_tokens_count.restype = None

    lib.halo_finalize_tokens_fill.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.halo_finalize_tokens_fill.restype = None

    lib.halo_pack_bfd_plan.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
        ctypes.POINTER(ctypes.c_int64),
    ]
    lib.halo_pack_bfd_plan.restype = ctypes.c_void_p

    lib.halo_pack_bfd_materialize_i32.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
    ]
    lib.halo_pack_bfd_materialize_i32.restype = None

    lib.halo_pack_bfd_free.argtypes = [ctypes.c_void_p]
    lib.halo_pack_bfd_free.restype = None
