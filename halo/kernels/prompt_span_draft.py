"""Independent per-row adaptive prompt-span lookup drafter and lossless verification.

Provides a zero-copy GPU Triton suffix-match kernel (with exact CPU fallback), per-row adaptive lookahead
``K in {4, 8, 16}`` with 4-step miss cooldown, and exact ``T == 0`` greedy / ``T > 0`` deterministic-draft
rejection sampling verification."""

from __future__ import annotations

import torch
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - CPU-only / macOS environments
    triton = None
    tl = None

_K_LEVELS: tuple[int, ...] = (4, 8, 16)
_MISS_COOLDOWN_STEPS = 4
_NGRAM_ORDERS: tuple[int, ...] = (5, 4, 3)

if triton is not None and tl is not None:

    @triton.jit
    def _suffix_span_match_kernel(
        hist_ptr,  # [B, L_cap] int64
        len_ptr,  # [B] int32
        k_req_ptr,  # [B] int32
        out_draft_ptr,  # [B, K_max] int64
        out_hit_ptr,  # [B] int32
        stride_b: tl.constexpr,
        k_max: tl.constexpr,
    ):
        row = tl.program_id(0)
        seq_len = tl.load(len_ptr + row)
        k_req = tl.load(k_req_ptr + row)
        base = row * stride_b
        out_base = row * k_max

        if k_req <= 0 or seq_len < 5:
            tl.store(out_hit_ptr + row, 0)
            fallback = tl.load(hist_ptr + base + seq_len - 1) if seq_len > 0 else 0
            for j in tl.static_range(k_max):
                tl.store(out_draft_ptr + out_base + j, fallback)
            return

        matched_pos = -1
        matched_n = 0

        # Search n = 5, 4, 3 preferring longest suffix then most recent occurrence.
        for n_ord in tl.static_range(3):
            n_val = 5 - n_ord
            if matched_pos < 0 and seq_len >= n_val + 2:
                needle0 = tl.load(hist_ptr + base + seq_len - n_val)
                needle1 = tl.load(hist_ptr + base + seq_len - n_val + 1)
                needle2 = tl.load(hist_ptr + base + seq_len - n_val + 2)
                needle3 = tl.load(hist_ptr + base + seq_len - n_val + 3) if n_val >= 4 else 0
                needle4 = tl.load(hist_ptr + base + seq_len - n_val + 4) if n_val >= 5 else 0

                pos = seq_len - n_val - 2
                while pos >= 0 and matched_pos < 0:
                    ok = tl.load(hist_ptr + base + pos) == needle0
                    ok = ok and (tl.load(hist_ptr + base + pos + 1) == needle1)
                    ok = ok and (tl.load(hist_ptr + base + pos + 2) == needle2)
                    if n_val >= 4:
                        ok = ok and (tl.load(hist_ptr + base + pos + 3) == needle3)
                    if n_val >= 5:
                        ok = ok and (tl.load(hist_ptr + base + pos + 4) == needle4)
                    if ok:
                        matched_pos = pos
                        matched_n = n_val
                    pos -= 1

        if matched_pos >= 0:
            src_start = matched_pos + matched_n
            avail = seq_len - src_start
            last_tok = tl.load(hist_ptr + base + seq_len - 1)
            for j in tl.static_range(k_max):
                idx = src_start + j
                tok = tl.load(hist_ptr + base + idx) if j < avail else last_tok
                tl.store(out_draft_ptr + out_base + j, tok)
            tl.store(out_hit_ptr + row, 1)
        else:
            fallback = tl.load(hist_ptr + base + seq_len - 1)
            for j in tl.static_range(k_max):
                tl.store(out_draft_ptr + out_base + j, fallback)
            tl.store(out_hit_ptr + row, 0)


def propose_prompt_spans_gpu(
    hist_buf: torch.Tensor,  # [B, L_cap] int64 on CUDA
    seq_lens: torch.Tensor,  # [B] int32 on CUDA
    k_per_row: torch.Tensor,  # [B] int32 on CUDA
    k_max: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run the 1-launch Triton suffix-span drafter on CUDA, returning ``(drafts [B, K], hits [B])``."""
    bsz = int(hist_buf.shape[0])
    out_draft = torch.empty((bsz, k_max), device=hist_buf.device, dtype=torch.long)
    out_hit = torch.zeros((bsz,), device=hist_buf.device, dtype=torch.int32)
    if triton is not None and hist_buf.is_cuda:
        _suffix_span_match_kernel[(bsz,)](
            hist_buf,
            seq_lens,
            k_per_row,
            out_draft,
            out_hit,
            stride_b=int(hist_buf.stride(0)),
            k_max=int(k_max),
        )
        return out_draft, out_hit.bool()
    hist_lists = [hist_buf[b, : int(seq_lens[b].item())].tolist() for b in range(bsz)]
    k_list = k_per_row.tolist()
    drafts_py, hits_py = propose_prompt_spans_cpu(hist_lists, k_list, k_max)
    return (
        torch.tensor(drafts_py, device=hist_buf.device, dtype=torch.long),
        torch.tensor(hits_py, device=hist_buf.device, dtype=torch.bool),
    )


def propose_prompt_spans_cpu(
    history_seqs: list[list[int]],
    k_per_row: list[int],
    k_max: int,
) -> tuple[list[list[int]], list[bool]]:
    """Exact CPU suffix-span drafter matching ``propose_prompt_spans_gpu`` row by row."""
    drafts: list[list[int]] = []
    hits: list[bool] = []
    for seq, k_req in zip(history_seqs, k_per_row, strict=True):
        fallback = seq[-1] if seq else 0
        seq_len = len(seq)
        if k_req <= 0 or seq_len < 5:
            drafts.append([fallback] * k_max)
            hits.append(False)
            continue

        found_start = -1
        for n_val in _NGRAM_ORDERS:
            if seq_len < n_val + 2:
                continue
            needle = seq[seq_len - n_val :]
            for pos in range(seq_len - n_val - 2, -1, -1):
                if seq[pos : pos + n_val] == needle:
                    found_start = pos + n_val
                    break
            if found_start >= 0:
                break

        if found_start >= 0:
            cand = seq[found_start : found_start + k_max]
            if len(cand) < k_max:
                cand = cand + [fallback] * (k_max - len(cand))
            drafts.append(cand)
            hits.append(True)
        else:
            drafts.append([fallback] * k_max)
            hits.append(False)
    return drafts, hits


class AdaptivePromptSpanController:
    """Per-row adaptive ``K in {4, 8, 16}`` speculative span state with 4-step miss cooldown."""

    def __init__(
        self,
        batch_size: int,
        *,
        k_min: int = 4,
        k_max: int = 16,
        miss_cooldown: int = _MISS_COOLDOWN_STEPS,
    ) -> None:
        self.batch_size = int(batch_size)
        self.k_levels = tuple(k for k in _K_LEVELS if k_min <= k <= k_max) or (max(1, int(k_min)),)
        self.miss_cooldown = max(1, int(miss_cooldown))
        self._level_idx: list[int] = [0] * self.batch_size
        self._cooldown: list[int] = [0] * self.batch_size

    @property
    def current_k(self) -> list[int]:
        return [self.k_levels[idx] for idx in self._level_idx]

    @property
    def cooldowns(self) -> list[int]:
        return list(self._cooldown)

    def propose(
        self,
        history_seqs: list[list[int]],
        finished: list[bool],
        remaining_tokens: list[int],
        *,
        max_k_cap: int | None = None,
    ) -> tuple[list[list[int]], list[int], int]:
        """Return ``(drafts [B][k_step], row_eff_k [B], k_step)`` with independent per-row eligibility."""
        cap = self.k_levels[-1] if max_k_cap is None else min(self.k_levels[-1], int(max_k_cap))
        k_req: list[int] = []
        for b in range(self.batch_size):
            if finished[b] or remaining_tokens[b] <= 1:
                k_req.append(0)
            elif self._cooldown[b] > 0:
                self._cooldown[b] -= 1
                k_req.append(0)
            else:
                k_req.append(min(self.k_levels[self._level_idx[b]], cap, remaining_tokens[b] - 1))

        k_step = max(k_req, default=0)
        if k_step <= 0:
            return [], [0] * self.batch_size, 0

        drafts, hits = propose_prompt_spans_cpu(history_seqs, k_req, k_step)
        row_eff_k = [k_req[b] if hits[b] else 0 for b in range(self.batch_size)]
        active_k_step = max(row_eff_k, default=0)
        if active_k_step <= 0:
            return [], [0] * self.batch_size, 0
        if active_k_step < k_step:
            drafts = [row[:active_k_step] for row in drafts]
        return drafts, row_eff_k, active_k_step

    def observe(self, row: int, drafted_k: int, accepted_k: int) -> None:
        """Update row ``row`` lookahead level and miss cooldown from its acceptance outcome."""
        if drafted_k <= 0:
            return
        if accepted_k == 0:
            if self._level_idx[row] > 0:
                self._level_idx[row] -= 1
            self._cooldown[row] = self.miss_cooldown
            return
        if accepted_k >= drafted_k - 1 and accepted_k >= 3:
            if self._level_idx[row] + 1 < len(self.k_levels):
                self._level_idx[row] += 1
        elif accepted_k < max(2, drafted_k // 3) and self._level_idx[row] > 0:
            self._level_idx[row] -= 1


def verify_deterministic_draft(
    *,
    logits_row: torch.Tensor,  # [K_step + 1, V] fp32
    draft_row: list[int],  # length >= eff_k
    eff_k: int,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    rng: torch.Generator,
    stop_set: set[int],
    policy_logprobs_row: torch.Tensor | None = None,  # [K_step + 1, V] exact policy log_softmax
) -> tuple[list[int], list[float], int, bool]:
    """Exact lossless verification for one row's deterministic prompt-span draft.

    - ``temperature <= 1e-6``: exact greedy match against ``logits_row.argmax(dim=-1)``.
    - ``temperature > 1e-6``: exact Leviathan deterministic-draft rejection sampling:
      accept ``d`` w.p. ``p(d)``, else sample from renormalized ``p(v != d)``, logging exact ``log p_policy(v)``.

    Returns ``(emitted_tokens, emitted_logprobs, num_draft_accepted, hit_stop)``.
    """
    eff_temp = max(float(temperature), 1e-6)
    policy_lp = (
        policy_logprobs_row
        if policy_logprobs_row is not None
        else F.log_softmax(logits_row.float() / eff_temp, dim=-1)
    )

    emitted_toks: list[int] = []
    emitted_lps: list[float] = []
    n_acc = 0
    hit_stop = False

    if temperature <= 1e-6:
        argmax_v = logits_row.argmax(dim=-1).tolist()
        for j in range(eff_k):
            t_star = int(argmax_v[j])
            d_tok = int(draft_row[j])
            if d_tok == t_star:
                emitted_toks.append(d_tok)
                emitted_lps.append(float(policy_lp[j, d_tok].item()))
                n_acc += 1
                if d_tok in stop_set:
                    hit_stop = True
                    return emitted_toks, emitted_lps, n_acc, hit_stop
            else:
                emitted_toks.append(t_star)
                emitted_lps.append(float(policy_lp[j, t_star].item()))
                hit_stop = t_star in stop_set
                return emitted_toks, emitted_lps, n_acc, hit_stop

        bonus = int(argmax_v[eff_k])
        emitted_toks.append(bonus)
        emitted_lps.append(float(policy_lp[eff_k, bonus].item()))
        hit_stop = bonus in stop_set
        return emitted_toks, emitted_lps, n_acc, hit_stop

    # Filtered sampling distribution p(v) over [K_step + 1, V].
    probs_v = _filtered_sampling_probs(logits_row, temperature=temperature, top_p=top_p, top_k=top_k, min_p=min_p)
    u_draws = torch.rand((eff_k,), device=logits_row.device, generator=rng).tolist() if eff_k > 0 else []

    for j in range(eff_k):
        d_tok = int(draft_row[j])
        p_d = float(probs_v[j, d_tok].item())
        if u_draws[j] < p_d:
            emitted_toks.append(d_tok)
            emitted_lps.append(float(policy_lp[j, d_tok].item()))
            n_acc += 1
            if d_tok in stop_set:
                hit_stop = True
                return emitted_toks, emitted_lps, n_acc, hit_stop
        else:
            res_dist = probs_v[j].clone()
            res_dist[d_tok] = 0.0
            s_res = float(res_dist.sum().item())
            if s_res > 1e-12:
                res_dist.div_(s_res)
                corr_tok = int(torch.multinomial(res_dist, num_samples=1, generator=rng).item())
            else:
                corr_tok = d_tok
            emitted_toks.append(corr_tok)
            emitted_lps.append(float(policy_lp[j, corr_tok].item()))
            hit_stop = corr_tok in stop_set
            return emitted_toks, emitted_lps, n_acc, hit_stop

    bonus_tok = int(torch.multinomial(probs_v[eff_k], num_samples=1, generator=rng).item())
    emitted_toks.append(bonus_tok)
    emitted_lps.append(float(policy_lp[eff_k, bonus_tok].item()))
    hit_stop = bonus_tok in stop_set
    return emitted_toks, emitted_lps, n_acc, hit_stop


def _filtered_sampling_probs(
    logits: torch.Tensor,
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
) -> torch.Tensor:
    scaled = logits.float() / max(float(temperature), 1e-6)
    if top_k is not None and top_k > 0 and top_k < scaled.shape[-1]:
        kth = torch.topk(scaled, top_k, dim=-1).values[..., -1:]
        scaled = scaled.masked_fill(scaled < kth, float("-inf"))
    if min_p is not None and min_p > 0.0:
        probs_raw = F.softmax(scaled, dim=-1)
        max_p = probs_raw.amax(dim=-1, keepdim=True)
        scaled = scaled.masked_fill(probs_raw < (float(min_p) * max_p), float("-inf"))
    if top_p is not None and 0.0 < top_p < 1.0:
        sorted_logits, sorted_idx = torch.sort(scaled, descending=True, dim=-1)
        cum_probs = F.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
        remove = cum_probs > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, float("-inf"))
        scaled = torch.empty_like(scaled).scatter_(-1, sorted_idx, sorted_logits)
    return F.softmax(scaled, dim=-1)
