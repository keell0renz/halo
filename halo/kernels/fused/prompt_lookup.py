"""Pure Triton GPU token-history prompt-lookup speculative drafter with exact CPU reference fallback.

Portions adapted from paradigmxyz/muse-spark-open-kernel-challenge PR #1 (@pjmullin3, Apache-2.0,
dflash_prompt_lookup.py). Uses zero extra model weights (0 GiB VRAM).
"""

from __future__ import annotations

from typing import Any

import torch

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton: Any = None
    tl: Any = None
    HAS_TRITON = False

_SCORE_BLOCK = 512
_DEFAULT_MIN_MATCH = 5
_DEFAULT_MAX_MATCH = 64


if HAS_TRITON:

    @triton.jit(do_not_specialize=["hist_stride", "max_len", "n_blocks"])
    def _prompt_lookup_score_kernel(
        hist_ptr,
        seq_lens_ptr,
        part_ptr,
        hist_stride,
        max_len,
        n_blocks,
        MIN_MATCH: tl.constexpr,
        MAX_MATCH: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        """Scan 512-token blocks per sequence to score longest suffix n-gram matches."""
        b = tl.program_id(0)
        blk = tl.program_id(1)
        seq_len = tl.minimum(tl.load(seq_lens_ptr + b).to(tl.int64), max_len)
        if blk * BLOCK >= seq_len or seq_len <= MIN_MATCH:
            tl.store(part_ptr + b * n_blocks + blk, -1)
            return
        hrow = hist_ptr + b * hist_stride
        p = blk * BLOCK + tl.arange(0, BLOCK)
        # Candidate continuation starts at index p (strictly before seq_len - 1 so at least 1 token follows).
        alive = (p >= MIN_MATCH) & (p < seq_len)
        run = tl.zeros([BLOCK], dtype=tl.int32)
        d = 0
        live = tl.max(alive.to(tl.int32), axis=0)
        while (live > 0) & (d < MAX_MATCH):
            for j in tl.static_range(4):
                tpos = seq_len - 1 - (d + j)
                target_tok = tl.load(hrow + tl.maximum(tpos, 0))
                qpos = p - 1 - (d + j)
                hist_tok = tl.load(hrow + qpos, mask=(qpos >= 0) & (p < seq_len), other=-1)
                alive = alive & (qpos >= 0) & (tpos >= 0) & (hist_tok == target_tok)
                run += alive.to(tl.int32)
            d += 4
            live = tl.max(alive.to(tl.int32), axis=0)
        # Prefer longest suffix match; break ties by most recent position p.
        score = tl.where(run >= MIN_MATCH, run.to(tl.int64) * max_len + p.to(tl.int64), -1)
        tl.store(part_ptr + b * n_blocks + blk, tl.max(score, axis=0))

    @triton.jit(do_not_specialize=["hist_stride", "draft_stride", "K", "max_len", "n_blocks"])
    def _prompt_lookup_merge_kernel(
        hist_ptr,
        seq_lens_ptr,
        part_ptr,
        draft_ptr,
        fired_ptr,
        hist_stride,
        draft_stride,
        max_len,
        n_blocks,
        K,
        K_P2: tl.constexpr,
        NB_P2: tl.constexpr,
    ):
        """Reduce block scores per sequence and gather K candidate continuation tokens."""
        b = tl.program_id(0)
        seq_len = tl.minimum(tl.load(seq_lens_ptr + b).to(tl.int64), max_len)
        blks = tl.arange(0, NB_P2)
        part = tl.load(part_ptr + b * n_blocks + blks, mask=blks < n_blocks, other=-1)
        best = tl.max(part, axis=0)
        fire = best >= 0
        tl.store(fired_ptr + b, fire.to(tl.int32))
        pos = tl.maximum(best, 0) % max_len
        period = tl.maximum(seq_len - pos, 1)
        col = tl.arange(0, K_P2)
        use = fire & (col < K)
        tok = tl.load(hist_ptr + b * hist_stride + pos + col % period, mask=use, other=0)
        tl.store(draft_ptr + b * draft_stride + col, tok, mask=use)


@torch.no_grad()
def prompt_lookup_draft_batch(
    history_ids: torch.Tensor,  # [B, max_len] int32/int64
    seq_lens: torch.Tensor,  # [B] int32/int64
    *,
    num_draft: int = 4,
    min_match: int = _DEFAULT_MIN_MATCH,
    max_match: int = _DEFAULT_MAX_MATCH,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return ``(draft_tokens [B, num_draft], fired [B] bool)`` from suffix n-gram recurrence in token history."""
    bsz, max_len = history_ids.shape
    device = history_ids.device
    if bsz == 0 or num_draft <= 0:
        return (
            torch.zeros((bsz, max(num_draft, 0)), device=device, dtype=history_ids.dtype),
            torch.zeros((bsz,), device=device, dtype=torch.bool),
        )

    if HAS_TRITON and history_ids.is_cuda:
        hist_c = history_ids.contiguous()
        lens_c = seq_lens.to(device=device, dtype=torch.int64).contiguous()
        n_blocks = max(1, (max_len + _SCORE_BLOCK - 1) // _SCORE_BLOCK)
        part = torch.full((bsz, n_blocks), -1, device=device, dtype=torch.int64)
        draft = torch.zeros((bsz, num_draft), device=device, dtype=hist_c.dtype)
        fired_i32 = torch.zeros((bsz,), device=device, dtype=torch.int32)
        max_m = max(4, ((max_match + 3) // 4) * 4)
        _prompt_lookup_score_kernel[(bsz, n_blocks)](
            hist_c,
            lens_c,
            part,
            hist_c.stride(0),
            max_len,
            n_blocks,
            MIN_MATCH=min_match,
            MAX_MATCH=max_m,
            BLOCK=_SCORE_BLOCK,
        )
        _prompt_lookup_merge_kernel[(bsz,)](
            hist_c,
            lens_c,
            part,
            draft,
            fired_i32,
            hist_c.stride(0),
            draft.stride(0),
            max_len,
            n_blocks,
            K=num_draft,
            K_P2=triton.next_power_of_2(max(num_draft, 16)),
            NB_P2=triton.next_power_of_2(n_blocks),
        )
        return draft, fired_i32.bool()

    return _prompt_lookup_cpu(history_ids, seq_lens, num_draft=num_draft, min_match=min_match, max_match=max_match)


def warm_prompt_lookup(device: torch.device, num_draft: int = 16) -> None:
    """Pre-compile prompt-lookup Triton kernels at load time across adaptive K (4, 8, 16) and NB_P2 (1, 2, 4, 8)
    block counts so decode never JITs under DeepEP."""
    if not (HAS_TRITON and device.type == "cuda"):
        return
    k_values = tuple(sorted({4, 8, 16, max(4, int(num_draft))}))
    for nb_p2 in (1, 2, 4, 8):
        max_len = nb_p2 * _SCORE_BLOCK
        hist = torch.zeros((2, max_len), device=device, dtype=torch.int64)
        lens = torch.tensor([min(16, max_len), min(16, max_len)], device=device, dtype=torch.int64)
        for k_warm in k_values:
            prompt_lookup_draft_batch(hist, lens, num_draft=k_warm)


# --- internal ---


def _prompt_lookup_cpu(
    history_ids: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    num_draft: int,
    min_match: int,
    max_match: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, max_len = history_ids.shape
    device = history_ids.device
    draft = torch.zeros((bsz, num_draft), device=device, dtype=history_ids.dtype)
    fired = torch.zeros((bsz,), device=device, dtype=torch.bool)
    hist_cpu = history_ids.detach().cpu().tolist()
    lens_cpu = seq_lens.detach().cpu().tolist()

    for b in range(bsz):
        seq_len = min(int(lens_cpu[b]), max_len)
        if seq_len <= min_match:
            continue
        row = hist_cpu[b]
        best_score = -1
        best_pos = -1
        for p in range(min_match, seq_len):
            run = 0
            limit = min(max_match, p, seq_len)
            while run < limit and row[p - 1 - run] == row[seq_len - 1 - run]:
                run += 1
            if run >= min_match:
                score = run * max_len + p
                if score > best_score:
                    best_score = score
                    best_pos = p
        if best_pos >= 0:
            fired[b] = True
            period = max(seq_len - best_pos, 1)
            cands = [row[best_pos + (j % period)] for j in range(num_draft)]
            draft[b] = torch.tensor(cands, device=device, dtype=history_ids.dtype)
    return draft, fired
