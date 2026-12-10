"""Batched 4D Triton RPB+Sink FlashAttention (forward + backward) and static KV-decode kernels for Inkling 2."""

from __future__ import annotations

from typing import Any

import torch
from torch.autograd import Function

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton: Any = None
    tl: Any = None
    HAS_TRITON = False


def inkling2_flash_attn(
    query: torch.Tensor,  # [B, Hq, Q, Dh]
    key: torch.Tensor,  # [B, Hkv, K, Dh]
    value: torch.Tensor,  # [B, Hkv, K, Dh]
    rel_logits: torch.Tensor,  # [B, Hq, Q, rel_extent] compact per-distance bias
    sinks: torch.Tensor,  # [B, Hq, Q, 1] or [B, Hq, Q]
    scaling: float,
    sliding_window: int | None = None,
    enable_qk_bwd: bool = True,
    *,
    first_key_idx: torch.Tensor | None = None,  # [B, Q] int32 document+window lower bound
    last_query_idx: torch.Tensor | None = None,  # [B, K] int32 document+window upper bound
    valid_kv_mask: torch.Tensor | None = None,  # [B, K] int32 (1=valid, 0=pad)
    return_bhld: bool = True,
) -> torch.Tensor:
    """Differentiable batched causal/sliding/document-packed GQA with compact relative-logits bias and sinks."""
    sinks_3d = sinks.squeeze(-1) if sinks.ndim == 4 else sinks
    win = int(sliding_window) if sliding_window is not None else 0
    return _Inkling2FlashAttnFn.apply(
        query,
        key,
        value,
        rel_logits,
        sinks_3d,
        first_key_idx,
        last_query_idx,
        valid_kv_mask,
        float(scaling),
        win,
        bool(enable_qk_bwd),
        bool(return_bhld),
    )


@torch.no_grad()
def inkling2_flash_attn_fwd_with_lse(
    query: torch.Tensor,  # [B, Hq, Q, Dh]
    key: torch.Tensor,  # [B, Hkv, K, Dh]
    value: torch.Tensor,  # [B, Hkv, K, Dh]
    rel_logits: torch.Tensor,  # [B, Hq, Q, rel_extent]
    sinks: torch.Tensor,  # [B, Hq, Q, 1] or [B, Hq, Q]
    scaling: float,
    sliding_window: int | None = None,
    *,
    first_key_idx: torch.Tensor | None = None,  # [B, Q] int32
    valid_kv_mask: torch.Tensor | None = None,  # [B, K] int32
    return_bhld: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Forward-only FlashAttention returning ``(out, lse)`` for zero-recompute spine caching."""
    sinks_3d = sinks.squeeze(-1) if sinks.ndim == 4 else sinks
    win = int(sliding_window) if sliding_window is not None else 0
    q, k, v, rel, snk, fk, vk = _prepare_fwd_tensors(
        query, key, value, rel_logits, sinks_3d, first_key_idx, valid_kv_mask
    )
    if _can_use_triton_flash(q, k):
        return _triton_flash_fwd(q, k, v, rel, snk, fk, vk, float(scaling), win, return_bhld=return_bhld)
    return _eager_flash_fwd(q, k, v, rel, snk, fk, vk, float(scaling), win, return_bhld=return_bhld)


def inkling2_flash_attn_cached_fwd(
    query: torch.Tensor,  # [B, Hq, Q, Dh]
    key: torch.Tensor,  # [B, Hkv, K, Dh]
    value: torch.Tensor,  # [B, Hkv, K, Dh]
    rel_logits: torch.Tensor,  # [B, Hq, Q, rel_extent]
    sinks: torch.Tensor,  # [B, Hq, Q, 1] or [B, Hq, Q]
    cached_out: torch.Tensor,  # [B, Hq, Q, Dh] or [B, Q, Hq, Dh]
    cached_lse: torch.Tensor,  # [B, Hq, Q] float32
    scaling: float,
    sliding_window: int | None = None,
    enable_qk_bwd: bool = True,
    *,
    first_key_idx: torch.Tensor | None = None,  # [B, Q] int32
    last_query_idx: torch.Tensor | None = None,  # [B, K] int32
    valid_kv_mask: torch.Tensor | None = None,  # [B, K] int32
    return_bhld: bool = False,
) -> torch.Tensor:
    """Autograd bridge whose forward returns ``cached_out`` at zero cost and whose backward runs fused Flash bwd."""
    sinks_3d = sinks.squeeze(-1) if sinks.ndim == 4 else sinks
    win = int(sliding_window) if sliding_window is not None else 0
    return _Inkling2FlashAttnCachedFwdFn.apply(
        query,
        key,
        value,
        rel_logits,
        sinks_3d,
        cached_out,
        cached_lse,
        first_key_idx,
        last_query_idx,
        valid_kv_mask,
        float(scaling),
        win,
        bool(enable_qk_bwd),
        bool(return_bhld),
    )


@torch.no_grad()
def inkling2_kv_decode_attn(
    query: torch.Tensor,  # [B, Hq, Q, Dh]
    k_cache: torch.Tensor,  # [B, Hkv, BufCap, Dh]
    v_cache: torch.Tensor,  # [B, Hkv, BufCap, Dh]
    rel_logits: torch.Tensor,  # [B, Hq, Q, rel_extent]
    sinks: torch.Tensor,  # [B, Hq, Q, 1] or [B, Hq, Q]
    cache_seqlens: torch.Tensor,  # [B] int32 total valid KV length INCLUDING the Q new tokens
    scaling: float,
    sliding_window: int | None = None,
    bidirectional_tail: bool = False,
    ring_cap: int = 0,
    k_scale: torch.Tensor | None = None,  # [B, Hkv, BufCap] when FP8 KV cache is active
    v_scale: torch.Tensor | None = None,  # [B, Hkv, BufCap] when FP8 KV cache is active
) -> torch.Tensor:
    """Batched KV-cache attention for ``Q = 1..16`` supporting SWA ring buffers and fused FP8 KV dequant."""
    sinks_3d = sinks.squeeze(-1) if sinks.ndim == 4 else sinks
    bsz, h_q, q_len, dh = query.shape
    h_kv = k_cache.shape[1]
    rel_ext = rel_logits.shape[-1]
    win = int(sliding_window) if sliding_window is not None else 0
    rcap = int(ring_cap) if ring_cap and ring_cap > 0 else 0
    has_kv_scale = k_scale is not None and v_scale is not None

    if (
        HAS_TRITON
        and query.is_cuda
        and dh in (32, 64, 128)
        and query.is_contiguous()
        and rel_logits.is_contiguous()
        and sinks_3d.is_contiguous()
    ):
        out = torch.empty_like(query)
        block_n = 64
        grid = (bsz * h_q, q_len)
        ks_t = k_scale if has_kv_scale else sinks_3d
        vs_t = v_scale if has_kv_scale else sinks_3d
        _inkling2_kv_decode_kernel[grid](
            query,
            k_cache,
            v_cache,
            ks_t,
            vs_t,
            rel_logits,
            sinks_3d,
            cache_seqlens,
            out,
            k_cache.stride(0),
            k_cache.stride(1),
            k_cache.stride(2),
            k_cache.stride(3),
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            v_cache.stride(3),
            ks_t.stride(0),
            ks_t.stride(1),
            ks_t.stride(2),
            vs_t.stride(0),
            vs_t.stride(1),
            vs_t.stride(2),
            float(scaling),
            q_len,
            rel_ext,
            win,
            rcap,
            N_REP=h_q // h_kv,
            HEAD_DIM=dh,
            BLOCK_N=block_n,
            BIDIR_TAIL=bool(bidirectional_tail),
            RING_BUFFER=(rcap > 0),
            HAS_KV_SCALE=has_kv_scale,
        )
        return out

    return _kv_decode_eager(
        query,
        k_cache,
        v_cache,
        rel_logits,
        sinks_3d,
        cache_seqlens,
        scaling,
        win,
        bidirectional_tail,
        rcap,
        k_scale,
        v_scale,
    )


def compute_compact_rel_logits(
    rel_module: torch.nn.Module,
    hidden_states: torch.Tensor,  # [B, Q, D]
    position_ids: torch.Tensor,  # [B, Q] or [1, Q]
) -> torch.Tensor:
    """Compute compact ``[B, Hq, Q, rel_extent]`` logits from ``Inkling2*RelativePositionBias`` without ``[Q, K]`` gather."""
    rel_states = rel_module.linear(hidden_states).view(*hidden_states.shape[:-1], rel_module.num_heads, -1)
    rel_states = rel_module.norm(rel_states, position_ids)
    return torch.matmul(rel_states, rel_module.proj).transpose(1, 2).contiguous()


def warm_inkling2_flash_attn_kernels(
    head_dim: int = 128,
    n_rep: int = 6,
    rel_ext: int = 1024,
    *,
    dtype: torch.dtype = torch.bfloat16,
    include_bwd: bool = True,
    include_doc_masks: bool = True,
) -> None:
    """Pre-compile the batched Triton FlashAttention (fwd + bwd) and KV-decode kernels on the active CUDA device."""
    if not (HAS_TRITON and torch.cuda.is_available() and head_dim in (32, 64, 128)):
        return
    dev = torch.device("cuda", torch.cuda.current_device())
    h_kv = 2
    h_q = h_kv * n_rep
    seq = 64
    fk = torch.zeros((1, seq), device=dev, dtype=torch.int32)
    lq = torch.full((1, seq), seq - 1, device=dev, dtype=torch.int32)
    vk = torch.ones((1, seq), device=dev, dtype=torch.int32)

    q_raw = torch.zeros((1, seq, h_q, head_dim), device=dev, dtype=dtype)
    k_raw = torch.zeros((1, seq, h_kv, head_dim), device=dev, dtype=dtype)
    v_raw = torch.zeros((1, seq, h_kv, head_dim), device=dev, dtype=dtype)
    r_raw = torch.zeros((1, seq, h_q, rel_ext), device=dev, dtype=dtype)
    s_raw = torch.zeros((1, seq, h_q), device=dev, dtype=dtype)

    mask_variants = ((fk, lq, None), (fk, lq, vk)) if include_doc_masks else ((None, None, None),)
    for fk_v, lq_v, vk_v in mask_variants:
        for win in (0, 1024):
            q = q_raw.transpose(1, 2).detach().requires_grad_(include_bwd)
            k = k_raw.transpose(1, 2).detach().requires_grad_(include_bwd)
            v = v_raw.transpose(1, 2).detach().requires_grad_(include_bwd)
            rel = r_raw.transpose(1, 2).detach().requires_grad_(include_bwd)
            snk = s_raw.transpose(1, 2).detach().requires_grad_(include_bwd)
            out = inkling2_flash_attn(
                q,
                k,
                v,
                rel,
                snk,
                head_dim**-0.5,
                sliding_window=win or None,
                first_key_idx=fk_v,
                last_query_idx=lq_v,
                valid_kv_mask=vk_v,
                return_bhld=False,
            )
            if include_bwd:
                out.sum().backward()
    seqlens = torch.tensor([16], device=dev, dtype=torch.int32)
    q_c = torch.zeros((1, h_q, seq, head_dim), device=dev, dtype=dtype)
    k_c = torch.zeros((1, h_kv, seq, head_dim), device=dev, dtype=dtype)
    v_c = torch.zeros((1, h_kv, seq, head_dim), device=dev, dtype=dtype)
    r_c = torch.zeros((1, h_q, seq, rel_ext), device=dev, dtype=dtype)
    s_c = torch.zeros((1, h_q, seq), device=dev, dtype=dtype)
    for win in (0, 1024):
        _ = inkling2_kv_decode_attn(
            q_c[:, :, :1, :].contiguous(),
            k_c,
            v_c,
            r_c[:, :, :1, :].contiguous(),
            s_c[:, :, :1].contiguous(),
            seqlens,
            head_dim**-0.5,
            sliding_window=win or None,
            ring_cap=64 if win else 0,
        )


# --- internal ---


def _ensure_unit_last_stride(t: torch.Tensor) -> torch.Tensor:
    return t if t.stride(-1) == 1 else t.contiguous()


def _prepare_fwd_tensors(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks_3d: torch.Tensor,
    first_key_idx: torch.Tensor | None,
    valid_kv_mask: torch.Tensor | None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    q = _ensure_unit_last_stride(query)
    k = _ensure_unit_last_stride(key)
    v = _ensure_unit_last_stride(value)
    rel = _ensure_unit_last_stride(rel_logits)
    fk = None if first_key_idx is None else first_key_idx.to(dtype=torch.int32).contiguous()
    vk = None if valid_kv_mask is None else valid_kv_mask.to(dtype=torch.int32).contiguous()
    return q, k, v, rel, sinks_3d, fk, vk


def _can_use_triton_flash(q: torch.Tensor, k: torch.Tensor) -> bool:
    dh = q.shape[-1]
    return (
        HAS_TRITON
        and q.is_cuda
        and dh in (32, 64, 128)
        and q.shape[2] == k.shape[2]
        and q.dtype in (torch.bfloat16, torch.float16, torch.float32)
    )


def _alloc_like_layout(ref: torch.Tensor, *, zero: bool = False) -> torch.Tensor:
    """Allocate a tensor of ``ref.shape`` preserving transposed ``[B, L, H, D].transpose(1, 2)`` layout when present."""
    fn = torch.zeros if zero else torch.empty
    if ref.ndim == 4 and ref.stride(2) > ref.stride(1) and ref.stride(3) == 1:
        bsz, heads, seq_len, dim = ref.shape
        return fn((bsz, seq_len, heads, dim), device=ref.device, dtype=ref.dtype).transpose(1, 2)
    return fn(ref.shape, device=ref.device, dtype=ref.dtype)


class _Inkling2FlashAttnFn(Function):
    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        rel_logits: torch.Tensor,
        sinks_3d: torch.Tensor,
        first_key_idx: torch.Tensor | None,
        last_query_idx: torch.Tensor | None,
        valid_kv_mask: torch.Tensor | None,
        scaling: float,
        win: int,
        enable_qk_bwd: bool,
        return_bhld: bool,
    ) -> torch.Tensor:
        q, k, v, rel, snk, fk, vk = _prepare_fwd_tensors(
            query, key, value, rel_logits, sinks_3d, first_key_idx, valid_kv_mask
        )
        lq = None if last_query_idx is None else last_query_idx.to(dtype=torch.int32).contiguous()
        use_triton = _can_use_triton_flash(q, k)
        if use_triton:
            out, lse = _triton_flash_fwd(q, k, v, rel, snk, fk, vk, scaling, win, return_bhld=return_bhld)
        else:
            out, lse = _eager_flash_fwd(q, k, v, rel, snk, fk, vk, scaling, win, return_bhld=return_bhld)

        ctx.save_for_backward(q, k, v, rel, snk, out, lse, fk, lq, vk)
        ctx.scaling = scaling
        ctx.win = win
        ctx.enable_qk_bwd = enable_qk_bwd
        ctx.return_bhld = return_bhld
        ctx.use_triton = use_triton
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        q, k, v, rel, snk, out, lse, fk, lq, vk = ctx.saved_tensors
        do = _ensure_unit_last_stride(grad_out)
        if ctx.use_triton:
            dq, dk, dv, drel, dsink = _triton_flash_bwd(
                q,
                k,
                v,
                rel,
                snk,
                out,
                lse,
                do,
                fk,
                lq,
                vk,
                ctx.scaling,
                ctx.win,
                ctx.enable_qk_bwd,
                return_bhld=ctx.return_bhld,
            )
        else:
            dq, dk, dv, drel, dsink = _tiled_flash_bwd(
                q,
                k,
                v,
                rel,
                snk,
                out,
                lse,
                do,
                fk,
                vk,
                ctx.scaling,
                ctx.win,
                ctx.enable_qk_bwd,
                return_bhld=ctx.return_bhld,
            )
        return dq, dk, dv, drel, dsink, None, None, None, None, None, None, None


class _Inkling2FlashAttnCachedFwdFn(Function):
    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        rel_logits: torch.Tensor,
        sinks_3d: torch.Tensor,
        cached_out: torch.Tensor,
        cached_lse: torch.Tensor,
        first_key_idx: torch.Tensor | None,
        last_query_idx: torch.Tensor | None,
        valid_kv_mask: torch.Tensor | None,
        scaling: float,
        win: int,
        enable_qk_bwd: bool,
        return_bhld: bool,
    ) -> torch.Tensor:
        q, k, v, rel, snk, fk, vk = _prepare_fwd_tensors(
            query, key, value, rel_logits, sinks_3d, first_key_idx, valid_kv_mask
        )
        lq = None if last_query_idx is None else last_query_idx.to(dtype=torch.int32).contiguous()
        out = _ensure_unit_last_stride(cached_out)
        ctx.save_for_backward(q, k, v, rel, snk, out, cached_lse, fk, lq, vk)
        ctx.scaling = scaling
        ctx.win = win
        ctx.enable_qk_bwd = enable_qk_bwd
        ctx.return_bhld = return_bhld
        ctx.use_triton = _can_use_triton_flash(q, k)
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        q, k, v, rel, snk, out, lse, fk, lq, vk = ctx.saved_tensors
        do = _ensure_unit_last_stride(grad_out)
        if ctx.use_triton:
            dq, dk, dv, drel, dsink = _triton_flash_bwd(
                q,
                k,
                v,
                rel,
                snk,
                out,
                lse,
                do,
                fk,
                lq,
                vk,
                ctx.scaling,
                ctx.win,
                ctx.enable_qk_bwd,
                return_bhld=ctx.return_bhld,
            )
        else:
            dq, dk, dv, drel, dsink = _tiled_flash_bwd(
                q,
                k,
                v,
                rel,
                snk,
                out,
                lse,
                do,
                fk,
                vk,
                ctx.scaling,
                ctx.win,
                ctx.enable_qk_bwd,
                return_bhld=ctx.return_bhld,
            )
        return dq, dk, dv, drel, dsink, None, None, None, None, None, None, None, None, None


if HAS_TRITON:

    @triton.jit
    def _inkling2_flash_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Rel_ptr,
        Sink_ptr,
        FirstKey_ptr,
        ValidKV_ptr,
        Out_ptr,
        LSE_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_rb,
        stride_rh,
        stride_rm,
        stride_sb,
        stride_sh,
        stride_sm,
        stride_ob,
        stride_oh,
        stride_om,
        stride_lb,
        stride_lh,
        sm_scale,
        num_heads,
        seq_len,
        rel_ext,
        win_size,
        N_REP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_FIRST_K: tl.constexpr,
        HAS_VALID_KV: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = (pid_bh // num_heads).to(tl.int64)
        h_idx = (pid_bh % num_heads).to(tl.int64)
        kv_h_idx = h_idx // N_REP

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_m_i64 = offs_m.to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM)
        m_mask = offs_m < seq_len

        q_ptrs = Q_ptr + b_idx * stride_qb + h_idx * stride_qh + offs_m_i64[:, None] * stride_qm + offs_d[None, :]
        q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

        sink_ptrs = Sink_ptr + b_idx * stride_sb + h_idx * stride_sh + offs_m_i64 * stride_sm
        sink_val = tl.load(sink_ptrs, mask=m_mask, other=0.0).to(tl.float32)

        m_i = sink_val
        l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        n_end = tl.minimum((pid_m + 1) * BLOCK_M, seq_len)
        if HAS_FIRST_K:
            fk = tl.load(FirstKey_ptr + b_idx * seq_len + offs_m_i64, mask=m_mask, other=seq_len).to(tl.int32)
            n_start = tl.maximum(0, tl.min(fk, axis=0))
            n_start = (n_start // BLOCK_N) * BLOCK_N
        else:
            fk = tl.zeros([BLOCK_M], dtype=tl.int32)
            n_start = 0
            if win_size > 0:
                n_start = tl.maximum(0, pid_m * BLOCK_M - win_size + 1)
                n_start = (n_start // BLOCK_N) * BLOCK_N

        k_base = K_ptr + b_idx * stride_kb + kv_h_idx * stride_kh
        v_base = V_ptr + b_idx * stride_vb + kv_h_idx * stride_vh
        r_base = Rel_ptr + b_idx * stride_rb + h_idx * stride_rh
        rel_n_min = pid_m * BLOCK_M - rel_ext + 1

        for start_n in range(n_start, n_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            offs_n_i64 = offs_n.to(tl.int64)
            n_mask = offs_n < seq_len

            k = tl.load(k_base + offs_n_i64[:, None] * stride_kn + offs_d[None, :], mask=n_mask[:, None], other=0.0)
            if IS_FP32:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale
            else:
                qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale

            dist = offs_m[:, None] - offs_n[None, :]
            if start_n + BLOCK_N > rel_n_min:
                in_rel = (dist >= 0) & (dist < rel_ext) & m_mask[:, None] & n_mask[None, :]
                safe_dist = tl.minimum(tl.maximum(dist, 0), rel_ext - 1).to(tl.int64)
                rel_b = tl.load(r_base + offs_m_i64[:, None] * stride_rm + safe_dist, mask=in_rel, other=0.0).to(
                    tl.float32
                )
                qk = qk + rel_b

            if HAS_FIRST_K:
                valid = (dist >= 0) & (offs_n[None, :] >= fk[:, None]) & n_mask[None, :]
            else:
                valid = (dist >= 0) & n_mask[None, :]
                if win_size > 0:
                    valid = valid & (dist < win_size)
            if HAS_VALID_KV:
                vk = tl.load(ValidKV_ptr + b_idx * seq_len + offs_n_i64, mask=n_mask, other=0)
                valid = valid & (vk[None, :] != 0)
            qk = tl.where(valid, qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v = tl.load(v_base + offs_n_i64[:, None] * stride_vn + offs_d[None, :], mask=n_mask[:, None], other=0.0)
            if IS_FP32:
                acc += tl.dot(p, v, input_precision="ieee")
            else:
                acc += tl.dot(p.to(v.dtype), v).to(tl.float32)
            m_i = m_ij

        out = acc / l_i[:, None]
        lse = m_i + tl.log(l_i)

        o_ptrs = Out_ptr + b_idx * stride_ob + h_idx * stride_oh + offs_m_i64[:, None] * stride_om + offs_d[None, :]
        tl.store(o_ptrs, out.to(Out_ptr.dtype.element_ty), mask=m_mask[:, None])
        l_ptrs = LSE_ptr + b_idx * stride_lb + h_idx * stride_lh + offs_m_i64
        tl.store(l_ptrs, lse, mask=m_mask)

    @triton.jit
    def _inkling2_flash_bwd_prep_kernel(
        Out_ptr,
        DO_ptr,
        Sink_ptr,
        LSE_ptr,
        D_ptr,
        DSink_ptr,
        stride_ob,
        stride_oh,
        stride_om,
        stride_dob,
        stride_doh,
        stride_dom,
        stride_sb,
        stride_sh,
        stride_sm,
        stride_lb,
        stride_lh,
        stride_dsb,
        stride_dsh,
        stride_dsm,
        num_heads,
        seq_len,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = (pid_bh // num_heads).to(tl.int64)
        h_idx = (pid_bh % num_heads).to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_m_i64 = offs_m.to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM)
        m_mask = offs_m < seq_len

        o = tl.load(
            Out_ptr + b_idx * stride_ob + h_idx * stride_oh + offs_m_i64[:, None] * stride_om + offs_d[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        do = tl.load(
            DO_ptr + b_idx * stride_dob + h_idx * stride_doh + offs_m_i64[:, None] * stride_dom + offs_d[None, :],
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        d_val = tl.sum(o * do, axis=1)

        tl.store(D_ptr + b_idx * stride_lb + h_idx * stride_lh + offs_m_i64, d_val, mask=m_mask)

        sink = tl.load(
            Sink_ptr + b_idx * stride_sb + h_idx * stride_sh + offs_m_i64 * stride_sm, mask=m_mask, other=0.0
        ).to(tl.float32)
        lse = tl.load(LSE_ptr + b_idx * stride_lb + h_idx * stride_lh + offs_m_i64, mask=m_mask, other=0.0)
        dsink = -tl.exp(sink - lse) * d_val
        tl.store(
            DSink_ptr + b_idx * stride_dsb + h_idx * stride_dsh + offs_m_i64 * stride_dsm,
            dsink.to(DSink_ptr.dtype.element_ty),
            mask=m_mask,
        )

    @triton.jit
    def _inkling2_flash_bwd_dq_drel_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Rel_ptr,
        DO_ptr,
        LSE_ptr,
        D_ptr,
        FirstKey_ptr,
        ValidKV_ptr,
        DQ_ptr,
        DRel_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_rb,
        stride_rh,
        stride_rm,
        stride_dob,
        stride_doh,
        stride_dom,
        stride_lb,
        stride_lh,
        stride_dqb,
        stride_dqh,
        stride_dqm,
        stride_drb,
        stride_drh,
        stride_drm,
        sm_scale,
        num_heads,
        seq_len,
        rel_ext,
        win_size,
        N_REP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_FIRST_K: tl.constexpr,
        HAS_VALID_KV: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b_idx = (pid_bh // num_heads).to(tl.int64)
        h_idx = (pid_bh % num_heads).to(tl.int64)
        kv_h_idx = h_idx // N_REP

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_m_i64 = offs_m.to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM)
        m_mask = offs_m < seq_len

        q = tl.load(
            Q_ptr + b_idx * stride_qb + h_idx * stride_qh + offs_m_i64[:, None] * stride_qm + offs_d[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        do = tl.load(
            DO_ptr + b_idx * stride_dob + h_idx * stride_doh + offs_m_i64[:, None] * stride_dom + offs_d[None, :],
            mask=m_mask[:, None],
            other=0.0,
        )
        lse = tl.load(LSE_ptr + b_idx * stride_lb + h_idx * stride_lh + offs_m_i64, mask=m_mask, other=0.0)
        d_val = tl.load(D_ptr + b_idx * stride_lb + h_idx * stride_lh + offs_m_i64, mask=m_mask, other=0.0)

        n_end = tl.minimum((pid_m + 1) * BLOCK_M, seq_len)
        if HAS_FIRST_K:
            fk = tl.load(FirstKey_ptr + b_idx * seq_len + offs_m_i64, mask=m_mask, other=seq_len).to(tl.int32)
            n_start = tl.maximum(0, tl.min(fk, axis=0))
            n_start = (n_start // BLOCK_N) * BLOCK_N
        else:
            fk = tl.zeros([BLOCK_M], dtype=tl.int32)
            n_start = 0
            if win_size > 0:
                n_start = tl.maximum(0, pid_m * BLOCK_M - win_size + 1)
                n_start = (n_start // BLOCK_N) * BLOCK_N

        k_base = K_ptr + b_idx * stride_kb + kv_h_idx * stride_kh
        v_base = V_ptr + b_idx * stride_vb + kv_h_idx * stride_vh
        r_base = Rel_ptr + b_idx * stride_rb + h_idx * stride_rh
        dr_base = DRel_ptr + b_idx * stride_drb + h_idx * stride_drh
        rel_n_min = pid_m * BLOCK_M - rel_ext + 1

        dq = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        for start_n in range(n_start, n_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            offs_n_i64 = offs_n.to(tl.int64)
            n_mask = offs_n < seq_len

            k = tl.load(k_base + offs_n_i64[:, None] * stride_kn + offs_d[None, :], mask=n_mask[:, None], other=0.0)
            v = tl.load(v_base + offs_n_i64[:, None] * stride_vn + offs_d[None, :], mask=n_mask[:, None], other=0.0)

            if IS_FP32:
                qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale
            else:
                qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale

            dist = offs_m[:, None] - offs_n[None, :]
            in_rel_block = start_n + BLOCK_N > rel_n_min
            if in_rel_block:
                in_rel = (dist >= 0) & (dist < rel_ext) & m_mask[:, None] & n_mask[None, :]
                safe_dist = tl.minimum(tl.maximum(dist, 0), rel_ext - 1).to(tl.int64)
                rel_b = tl.load(r_base + offs_m_i64[:, None] * stride_rm + safe_dist, mask=in_rel, other=0.0).to(
                    tl.float32
                )
                qk = qk + rel_b

            if HAS_FIRST_K:
                valid = (dist >= 0) & (offs_n[None, :] >= fk[:, None]) & m_mask[:, None] & n_mask[None, :]
            else:
                valid = (dist >= 0) & m_mask[:, None] & n_mask[None, :]
                if win_size > 0:
                    valid = valid & (dist < win_size)
            if HAS_VALID_KV:
                vk = tl.load(ValidKV_ptr + b_idx * seq_len + offs_n_i64, mask=n_mask, other=0)
                valid = valid & (vk[None, :] != 0)

            p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
            if IS_FP32:  # noqa: SIM108
                dp = tl.dot(do, tl.trans(v), input_precision="ieee")
            else:
                dp = tl.dot(do, tl.trans(v)).to(tl.float32)
            ds = p * (dp - d_val[:, None])

            if IS_FP32:
                dq += tl.dot(ds, k, input_precision="ieee")
            else:
                dq += tl.dot(ds.to(k.dtype), k).to(tl.float32)

            if in_rel_block:
                in_rel = (dist >= 0) & (dist < rel_ext) & m_mask[:, None] & n_mask[None, :]
                safe_dist = tl.minimum(tl.maximum(dist, 0), rel_ext - 1).to(tl.int64)
                tl.store(
                    dr_base + offs_m_i64[:, None] * stride_drm + safe_dist,
                    ds.to(DRel_ptr.dtype.element_ty),
                    mask=in_rel,
                )

        dq = dq * sm_scale
        dq_ptrs = DQ_ptr + b_idx * stride_dqb + h_idx * stride_dqh + offs_m_i64[:, None] * stride_dqm + offs_d[None, :]
        tl.store(dq_ptrs, dq.to(DQ_ptr.dtype.element_ty), mask=m_mask[:, None])

    @triton.jit
    def _inkling2_flash_bwd_dkdv_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Rel_ptr,
        DO_ptr,
        LSE_ptr,
        D_ptr,
        FirstKey_ptr,
        LastQuery_ptr,
        ValidKV_ptr,
        DK_ptr,
        DV_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_rb,
        stride_rh,
        stride_rm,
        stride_dob,
        stride_doh,
        stride_dom,
        stride_lb,
        stride_lh,
        stride_dkb,
        stride_dkh,
        stride_dkn,
        stride_dvb,
        stride_dvh,
        stride_dvn,
        sm_scale,
        num_kv_heads,
        seq_len,
        rel_ext,
        win_size,
        N_REP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        HAS_FIRST_K: tl.constexpr,
        HAS_LAST_Q: tl.constexpr,
        HAS_VALID_KV: tl.constexpr,
        COMPUTE_DK: tl.constexpr,
        IS_FP32: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bkv = tl.program_id(1)
        b_idx = (pid_bkv // num_kv_heads).to(tl.int64)
        kv_h_idx = (pid_bkv % num_kv_heads).to(tl.int64)

        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        offs_n_i64 = offs_n.to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM)
        n_mask = offs_n < seq_len

        dk = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)
        dv = tl.zeros([BLOCK_N, HEAD_DIM], dtype=tl.float32)

        if HAS_VALID_KV:
            vk = tl.load(ValidKV_ptr + b_idx * seq_len + offs_n_i64, mask=n_mask, other=0)
            if tl.max(vk, axis=0) == 0:
                dv_ptrs = (
                    DV_ptr
                    + b_idx * stride_dvb
                    + kv_h_idx * stride_dvh
                    + offs_n_i64[:, None] * stride_dvn
                    + offs_d[None, :]
                )
                tl.store(dv_ptrs, dv.to(DV_ptr.dtype.element_ty), mask=n_mask[:, None])
                if COMPUTE_DK:
                    dk_ptrs = (
                        DK_ptr
                        + b_idx * stride_dkb
                        + kv_h_idx * stride_dkh
                        + offs_n_i64[:, None] * stride_dkn
                        + offs_d[None, :]
                    )
                    tl.store(dk_ptrs, dk.to(DK_ptr.dtype.element_ty), mask=n_mask[:, None])
                return
        else:
            vk = tl.full([BLOCK_N], 1, dtype=tl.int32)

        k = tl.load(
            K_ptr + b_idx * stride_kb + kv_h_idx * stride_kh + offs_n_i64[:, None] * stride_kn + offs_d[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )
        v = tl.load(
            V_ptr + b_idx * stride_vb + kv_h_idx * stride_vh + offs_n_i64[:, None] * stride_vn + offs_d[None, :],
            mask=n_mask[:, None],
            other=0.0,
        )

        m_start = ((pid_n * BLOCK_N) // BLOCK_M) * BLOCK_M
        if HAS_LAST_Q:
            lq = tl.load(LastQuery_ptr + b_idx * seq_len + offs_n_i64, mask=n_mask, other=-1).to(tl.int32)
            m_end = tl.minimum(seq_len, tl.max(lq, axis=0) + 1)
        elif win_size > 0:
            m_end = tl.minimum(seq_len, (pid_n + 1) * BLOCK_N + win_size - 1)
        else:
            m_end = seq_len

        rel_m_max = (pid_n + 1) * BLOCK_N + rel_ext - 1

        for rep in range(N_REP):
            h_idx = kv_h_idx * N_REP + rep
            q_base = Q_ptr + b_idx * stride_qb + h_idx * stride_qh
            do_base = DO_ptr + b_idx * stride_dob + h_idx * stride_doh
            r_base = Rel_ptr + b_idx * stride_rb + h_idx * stride_rh
            l_base = LSE_ptr + b_idx * stride_lb + h_idx * stride_lh
            d_base = D_ptr + b_idx * stride_lb + h_idx * stride_lh

            for start_m in range(m_start, m_end, BLOCK_M):
                offs_m = start_m + tl.arange(0, BLOCK_M)
                offs_m_i64 = offs_m.to(tl.int64)
                m_mask = offs_m < seq_len

                q = tl.load(
                    q_base + offs_m_i64[:, None] * stride_qm + offs_d[None, :], mask=m_mask[:, None], other=0.0
                )
                do = tl.load(
                    do_base + offs_m_i64[:, None] * stride_dom + offs_d[None, :], mask=m_mask[:, None], other=0.0
                )
                lse = tl.load(l_base + offs_m_i64, mask=m_mask, other=0.0)

                if IS_FP32:
                    qk = tl.dot(q, tl.trans(k), input_precision="ieee") * sm_scale
                else:
                    qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale

                dist = offs_m[:, None] - offs_n[None, :]
                if start_m < rel_m_max:
                    in_rel = (dist >= 0) & (dist < rel_ext) & m_mask[:, None] & n_mask[None, :]
                    safe_dist = tl.minimum(tl.maximum(dist, 0), rel_ext - 1).to(tl.int64)
                    rel_b = tl.load(r_base + offs_m_i64[:, None] * stride_rm + safe_dist, mask=in_rel, other=0.0).to(
                        tl.float32
                    )
                    qk = qk + rel_b

                if HAS_FIRST_K:
                    fk = tl.load(FirstKey_ptr + b_idx * seq_len + offs_m_i64, mask=m_mask, other=seq_len).to(tl.int32)
                    valid = (dist >= 0) & (offs_n[None, :] >= fk[:, None]) & m_mask[:, None] & n_mask[None, :]
                else:
                    valid = (dist >= 0) & m_mask[:, None] & n_mask[None, :]
                    if win_size > 0:
                        valid = valid & (dist < win_size)
                if HAS_VALID_KV:
                    valid = valid & (vk[None, :] != 0)

                p = tl.where(valid, tl.exp(qk - lse[:, None]), 0.0)
                if IS_FP32:
                    dv += tl.dot(tl.trans(p), do, input_precision="ieee")
                else:
                    dv += tl.dot(tl.trans(p.to(do.dtype)), do).to(tl.float32)

                if COMPUTE_DK:
                    d_val = tl.load(d_base + offs_m_i64, mask=m_mask, other=0.0)
                    if IS_FP32:
                        dp = tl.dot(do, tl.trans(v), input_precision="ieee")
                    else:
                        dp = tl.dot(do, tl.trans(v)).to(tl.float32)
                    ds = p * (dp - d_val[:, None])
                    if IS_FP32:
                        dk += tl.dot(tl.trans(ds), q, input_precision="ieee")
                    else:
                        dk += tl.dot(tl.trans(ds.to(q.dtype)), q).to(tl.float32)

        dv_ptrs = (
            DV_ptr + b_idx * stride_dvb + kv_h_idx * stride_dvh + offs_n_i64[:, None] * stride_dvn + offs_d[None, :]
        )
        tl.store(dv_ptrs, dv.to(DV_ptr.dtype.element_ty), mask=n_mask[:, None])
        if COMPUTE_DK:
            dk = dk * sm_scale
            dk_ptrs = (
                DK_ptr
                + b_idx * stride_dkb
                + kv_h_idx * stride_dkh
                + offs_n_i64[:, None] * stride_dkn
                + offs_d[None, :]
            )
            tl.store(dk_ptrs, dk.to(DK_ptr.dtype.element_ty), mask=n_mask[:, None])

    @triton.jit
    def _inkling2_kv_decode_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        KS_ptr,
        VS_ptr,
        Rel_ptr,
        Sink_ptr,
        Seqlen_ptr,
        Out_ptr,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_vd,
        stride_ksb,
        stride_ksh,
        stride_ksn,
        stride_vsb,
        stride_vsh,
        stride_vsn,
        sm_scale,
        q_len,
        rel_ext,
        win_size,
        ring_cap,
        N_REP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BIDIR_TAIL: tl.constexpr,
        RING_BUFFER: tl.constexpr,
        HAS_KV_SCALE: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        q_idx = tl.program_id(1)
        num_kv_heads = stride_kb // stride_kh
        num_heads = num_kv_heads * N_REP
        b_idx = pid_bh // num_heads
        h_idx = pid_bh % num_heads
        kv_h_idx = h_idx // N_REP

        total_len = tl.load(Seqlen_ptr + b_idx).to(tl.int32)
        prefix_len = total_len - q_len
        q_abs_pos = prefix_len + q_idx

        offs_d = tl.arange(0, HEAD_DIM)
        q_offset = ((b_idx * num_heads + h_idx) * q_len + q_idx) * HEAD_DIM
        q = tl.load(Q_ptr + q_offset + offs_d).to(tl.float32)

        sink_offset = (b_idx * num_heads + h_idx) * q_len + q_idx
        m_i = tl.load(Sink_ptr + sink_offset).to(tl.float32)
        l_i = 1.0
        acc = tl.zeros([HEAD_DIM], dtype=tl.float32)

        max_kv = total_len if BIDIR_TAIL else (q_abs_pos + 1)
        min_kv = 0
        if win_size > 0:
            min_kv = tl.maximum(0, q_abs_pos - win_size + 1)

        k_base = K_ptr + b_idx.to(tl.int64) * stride_kb + kv_h_idx.to(tl.int64) * stride_kh
        v_base = V_ptr + b_idx.to(tl.int64) * stride_vb + kv_h_idx.to(tl.int64) * stride_vh
        ks_base = KS_ptr + b_idx.to(tl.int64) * stride_ksb + kv_h_idx.to(tl.int64) * stride_ksh
        vs_base = VS_ptr + b_idx.to(tl.int64) * stride_vsb + kv_h_idx.to(tl.int64) * stride_vsh
        r_base = Rel_ptr + ((b_idx * num_heads + h_idx) * q_len + q_idx) * rel_ext

        for start_n in range(min_kv, max_kv, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < max_kv
            phys_n = (offs_n % ring_cap) if RING_BUFFER else offs_n
            phys_n_i64 = phys_n.to(tl.int64)

            k_tile = tl.load(
                k_base + phys_n_i64[:, None] * stride_kn + offs_d[None, :] * stride_kd,
                mask=n_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            if HAS_KV_SCALE:
                ks = tl.load(ks_base + phys_n_i64 * stride_ksn, mask=n_mask, other=1.0).to(tl.float32)
                k_tile = k_tile * ks[:, None]
            scores = tl.sum(k_tile * q[None, :], axis=1) * sm_scale

            dist = q_abs_pos - offs_n
            in_rel = (dist >= 0) & (dist < rel_ext) & n_mask
            safe_dist = tl.minimum(tl.maximum(dist, 0), rel_ext - 1)
            rel_b = tl.load(r_base + safe_dist, mask=in_rel, other=0.0).to(tl.float32)
            scores = scores + rel_b

            valid = n_mask if BIDIR_TAIL else ((dist >= 0) & n_mask)
            if win_size > 0:
                valid = valid & (tl.abs(dist) < win_size if BIDIR_TAIL else ((dist >= 0) & (dist < win_size)))
            scores = tl.where(valid, scores, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(scores, axis=0))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(scores - m_ij)
            l_i = l_i * alpha + tl.sum(p, axis=0)
            acc = acc * alpha

            v_tile = tl.load(
                v_base + phys_n_i64[:, None] * stride_vn + offs_d[None, :] * stride_vd,
                mask=n_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            if HAS_KV_SCALE:
                vs = tl.load(vs_base + phys_n_i64 * stride_vsn, mask=n_mask, other=1.0).to(tl.float32)
                v_tile = v_tile * vs[:, None]
            acc += tl.sum(v_tile * p[:, None], axis=0)
            m_i = m_ij

        out = (acc / l_i).to(Out_ptr.dtype.element_ty)
        tl.store(Out_ptr + q_offset + offs_d, out)


def _triton_flash_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks_3d: torch.Tensor,
    first_key_idx: torch.Tensor | None,
    valid_kv_mask: torch.Tensor | None,
    scaling: float,
    win: int,
    *,
    return_bhld: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, h_q, seq_len, dh = q.shape
    h_kv = k.shape[1]
    rel_ext = rel_logits.shape[-1]
    is_fp32 = q.dtype == torch.float32

    if return_bhld:
        out = torch.empty((bsz, h_q, seq_len, dh), device=q.device, dtype=q.dtype)
        stride_ob, stride_oh, stride_om = out.stride(0), out.stride(1), out.stride(2)
    else:
        out = torch.empty((bsz, seq_len, h_q, dh), device=q.device, dtype=q.dtype)
        stride_ob, stride_oh, stride_om = out.stride(0), out.stride(2), out.stride(1)
    lse = torch.empty((bsz, h_q, seq_len), device=q.device, dtype=torch.float32)

    if is_fp32 and dh >= 128:
        block_m, block_n, num_warps, num_stages = 32, 32, 4, 1
    else:
        major = torch.cuda.get_device_capability(q.device)[0]
        block_m, block_n, num_warps, num_stages = 64, 64, 4, (3 if major in (9, 10) else 2)

    grid = (triton.cdiv(seq_len, block_m), bsz * h_q)
    fk_arg = first_key_idx if first_key_idx is not None else q
    vk_arg = valid_kv_mask if valid_kv_mask is not None else q
    _inkling2_flash_fwd_kernel[grid](
        q,
        k,
        v,
        rel_logits,
        sinks_3d,
        fk_arg,
        vk_arg,
        out,
        lse,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        rel_logits.stride(0),
        rel_logits.stride(1),
        rel_logits.stride(2),
        sinks_3d.stride(0),
        sinks_3d.stride(1),
        sinks_3d.stride(2),
        stride_ob,
        stride_oh,
        stride_om,
        lse.stride(0),
        lse.stride(1),
        scaling,
        h_q,
        seq_len,
        rel_ext,
        win,
        N_REP=h_q // h_kv,
        HEAD_DIM=dh,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HAS_FIRST_K=(first_key_idx is not None),
        HAS_VALID_KV=(valid_kv_mask is not None),
        IS_FP32=is_fp32,
        num_warps=num_warps,
        num_stages=num_stages,
    )
    return out, lse


def _triton_flash_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks_3d: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    first_key_idx: torch.Tensor | None,
    last_query_idx: torch.Tensor | None,
    valid_kv_mask: torch.Tensor | None,
    scaling: float,
    win: int,
    enable_qk_bwd: bool,
    *,
    return_bhld: bool,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    bsz, h_q, seq_len, dh = q.shape
    h_kv = k.shape[1]
    rel_ext = rel_logits.shape[-1]
    is_fp32 = q.dtype == torch.float32

    if return_bhld:
        stride_ob, stride_oh, stride_om = out.stride(0), out.stride(1), out.stride(2)
        stride_dob, stride_doh, stride_dom = do.stride(0), do.stride(1), do.stride(2)
    else:
        stride_ob, stride_oh, stride_om = out.stride(0), out.stride(2), out.stride(1)
        stride_dob, stride_doh, stride_dom = do.stride(0), do.stride(2), do.stride(1)

    fk_arg = first_key_idx if first_key_idx is not None else q
    lq_arg = last_query_idx if last_query_idx is not None else q
    vk_arg = valid_kv_mask if valid_kv_mask is not None else q

    if enable_qk_bwd:
        d_row = torch.empty((bsz, h_q, seq_len), device=q.device, dtype=torch.float32)
        dsink = torch.empty((bsz, h_q, seq_len), device=q.device, dtype=sinks_3d.dtype)
        prep_bm = 64
        _inkling2_flash_bwd_prep_kernel[(triton.cdiv(seq_len, prep_bm), bsz * h_q)](
            out,
            do,
            sinks_3d,
            lse,
            d_row,
            dsink,
            stride_ob,
            stride_oh,
            stride_om,
            stride_dob,
            stride_doh,
            stride_dom,
            sinks_3d.stride(0),
            sinks_3d.stride(1),
            sinks_3d.stride(2),
            lse.stride(0),
            lse.stride(1),
            dsink.stride(0),
            dsink.stride(1),
            dsink.stride(2),
            h_q,
            seq_len,
            HEAD_DIM=dh,
            BLOCK_M=prep_bm,
            num_warps=4,
        )
    else:
        d_row = lse
        dsink = None

    dv = _alloc_like_layout(v, zero=False)
    dk = _alloc_like_layout(k, zero=False) if enable_qk_bwd else dv

    if is_fp32 and dh >= 128:
        dk_bm, dk_bn, dk_warps, dk_stages = 32, 32, 4, 1
    elif dh >= 128:
        dk_bm, dk_bn, dk_warps, dk_stages = 32, 64, 4, 2
    else:
        dk_bm, dk_bn, dk_warps, dk_stages = 64, 64, 4, 2

    _inkling2_flash_bwd_dkdv_kernel[(triton.cdiv(seq_len, dk_bn), bsz * h_kv)](
        q,
        k,
        v,
        rel_logits,
        do,
        lse,
        d_row,
        fk_arg,
        lq_arg,
        vk_arg,
        dk,
        dv,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        rel_logits.stride(0),
        rel_logits.stride(1),
        rel_logits.stride(2),
        stride_dob,
        stride_doh,
        stride_dom,
        lse.stride(0),
        lse.stride(1),
        dk.stride(0),
        dk.stride(1),
        dk.stride(2),
        dv.stride(0),
        dv.stride(1),
        dv.stride(2),
        scaling,
        h_kv,
        seq_len,
        rel_ext,
        win,
        N_REP=h_q // h_kv,
        HEAD_DIM=dh,
        BLOCK_M=dk_bm,
        BLOCK_N=dk_bn,
        HAS_FIRST_K=(first_key_idx is not None),
        HAS_LAST_Q=(last_query_idx is not None),
        HAS_VALID_KV=(valid_kv_mask is not None),
        COMPUTE_DK=enable_qk_bwd,
        IS_FP32=is_fp32,
        num_warps=dk_warps,
        num_stages=dk_stages,
    )

    if not enable_qk_bwd:
        return None, None, dv, None, None

    dq = _alloc_like_layout(q, zero=False)
    drel = _alloc_like_layout(rel_logits, zero=True)
    if is_fp32 and dh >= 128:
        dq_bm, dq_bn, dq_warps, dq_stages = 32, 32, 4, 1
    else:
        dq_bm, dq_bn, dq_warps, dq_stages = 64, 64, 4, 2

    _inkling2_flash_bwd_dq_drel_kernel[(triton.cdiv(seq_len, dq_bm), bsz * h_q)](
        q,
        k,
        v,
        rel_logits,
        do,
        lse,
        d_row,
        fk_arg,
        vk_arg,
        dq,
        drel,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        rel_logits.stride(0),
        rel_logits.stride(1),
        rel_logits.stride(2),
        stride_dob,
        stride_doh,
        stride_dom,
        lse.stride(0),
        lse.stride(1),
        dq.stride(0),
        dq.stride(1),
        dq.stride(2),
        drel.stride(0),
        drel.stride(1),
        drel.stride(2),
        scaling,
        h_q,
        seq_len,
        rel_ext,
        win,
        N_REP=h_q // h_kv,
        HEAD_DIM=dh,
        BLOCK_M=dq_bm,
        BLOCK_N=dq_bn,
        HAS_FIRST_K=(first_key_idx is not None),
        HAS_VALID_KV=(valid_kv_mask is not None),
        IS_FP32=is_fp32,
        num_warps=dq_warps,
        num_stages=dq_stages,
    )
    return dq, dk, dv, drel, dsink


def _eager_flash_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks_3d: torch.Tensor,
    first_key_idx: torch.Tensor | None,
    valid_kv_mask: torch.Tensor | None,
    scaling: float,
    win: int,
    q_chunk: int = 256,
    *,
    return_bhld: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, h_q, q_len, dh = q.shape
    h_kv, k_len = k.shape[1], k.shape[2]
    n_rep = h_q // h_kv
    rel_ext = rel_logits.shape[-1]
    k_rep = k.repeat_interleave(n_rep, dim=1).float()
    v_rep = v.repeat_interleave(n_rep, dim=1).float()
    out_bhld = torch.empty((bsz, h_q, q_len, dh), device=q.device, dtype=q.dtype)
    lse = torch.empty((bsz, h_q, q_len), device=q.device, dtype=torch.float32)
    q_offset = k_len - q_len

    for qs in range(0, q_len, q_chunk):
        qe = min(q_len, qs + q_chunk)
        ks = max(0, (qs + q_offset) - win + 1) if (win > 0 and first_key_idx is None) else 0
        if first_key_idx is not None:
            ks = max(0, int(first_key_idx[:, qs:qe].min().item()))
        ke = min(k_len, qe + q_offset)
        qc = q[:, :, qs:qe, :].float()
        kc = k_rep[:, :, ks:ke, :]
        vc = v_rep[:, :, ks:ke, :]

        scores = torch.matmul(qc, kc.transpose(-2, -1)) * scaling
        ti = torch.arange(qs + q_offset, qe + q_offset, device=q.device).unsqueeze(1)
        tj = torch.arange(ks, ke, device=q.device).unsqueeze(0)
        dist = ti - tj
        gather_idx = dist.clamp(0, rel_ext - 1).unsqueeze(0).unsqueeze(0).expand(bsz, h_q, qe - qs, ke - ks)
        rb = rel_logits[:, :, qs:qe, :].float().gather(-1, gather_idx)
        rb = rb.masked_fill((dist < 0).unsqueeze(0).unsqueeze(0) | (dist >= rel_ext).unsqueeze(0).unsqueeze(0), 0.0)
        scores = scores + rb

        allowed = (dist >= 0).unsqueeze(0)
        if first_key_idx is not None:
            allowed = allowed & (tj.unsqueeze(0) >= first_key_idx[:, qs:qe].unsqueeze(-1))
        elif win > 0:
            allowed = allowed & (dist < win).unsqueeze(0)
        if valid_kv_mask is not None:
            allowed = allowed & (valid_kv_mask[:, ks:ke].unsqueeze(1) != 0)
        scores = scores.masked_fill(~allowed.unsqueeze(1), float("-inf"))

        comb = torch.cat([scores, sinks_3d[:, :, qs:qe].float().unsqueeze(-1)], dim=-1)
        lse_c = torch.logsumexp(comb, dim=-1)
        probs = torch.exp(scores - lse_c.unsqueeze(-1)).masked_fill(~allowed.unsqueeze(1), 0.0)
        out_bhld[:, :, qs:qe, :] = torch.matmul(probs, vc).to(q.dtype)
        lse[:, :, qs:qe] = lse_c

    out = out_bhld if return_bhld else out_bhld.transpose(1, 2).contiguous()
    return out, lse


def _tiled_flash_bwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks_3d: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    first_key_idx: torch.Tensor | None,
    valid_kv_mask: torch.Tensor | None,
    scaling: float,
    win: int,
    enable_qk_bwd: bool,
    q_chunk: int = 256,
    *,
    return_bhld: bool = True,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    bsz, h_q, q_len, dh = q.shape
    h_kv, k_len = k.shape[1], k.shape[2]
    n_rep = h_q // h_kv
    rel_ext = rel_logits.shape[-1]
    q_offset = k_len - q_len

    out_bhld = out if return_bhld else out.transpose(1, 2)
    do_bhld = do if return_bhld else do.transpose(1, 2)

    k_rep = k.repeat_interleave(n_rep, dim=1).float()
    v_rep = v.repeat_interleave(n_rep, dim=1).float()
    dv_rep = torch.zeros_like(v_rep)

    if enable_qk_bwd:
        dq_f32 = torch.zeros((bsz, h_q, q_len, dh), device=q.device, dtype=torch.float32)
        dk_rep = torch.zeros_like(k_rep)
        drel_f32 = torch.zeros((bsz, h_q, q_len, rel_ext), device=q.device, dtype=torch.float32)
        d_row_all = (do_bhld.float() * out_bhld.float()).sum(dim=-1)
        p_sink = torch.exp(sinks_3d.float() - lse)
        dsink_f32 = -p_sink * d_row_all
    else:
        dq_f32 = dk_rep = drel_f32 = d_row_all = dsink_f32 = None

    for qs in range(0, q_len, q_chunk):
        qe = min(q_len, qs + q_chunk)
        ks = max(0, (qs + q_offset) - win + 1) if (win > 0 and first_key_idx is None) else 0
        if first_key_idx is not None:
            ks = max(0, int(first_key_idx[:, qs:qe].min().item()))
        ke = min(k_len, qe + q_offset)
        qc = q[:, :, qs:qe, :].float()
        doc = do_bhld[:, :, qs:qe, :].float()
        kc = k_rep[:, :, ks:ke, :]
        vc = v_rep[:, :, ks:ke, :]

        scores = torch.matmul(qc, kc.transpose(-2, -1)) * scaling
        ti = torch.arange(qs + q_offset, qe + q_offset, device=q.device).unsqueeze(1)
        tj = torch.arange(ks, ke, device=q.device).unsqueeze(0)
        dist = ti - tj
        in_rel = (dist >= 0) & (dist < rel_ext)
        gather_idx = dist.clamp(0, rel_ext - 1).unsqueeze(0).unsqueeze(0).expand(bsz, h_q, qe - qs, ke - ks)
        rb = rel_logits[:, :, qs:qe, :].float().gather(-1, gather_idx)
        rb = rb.masked_fill(~in_rel.unsqueeze(0).unsqueeze(0), 0.0)
        scores = scores + rb

        allowed = (dist >= 0).unsqueeze(0)
        if first_key_idx is not None:
            allowed = allowed & (tj.unsqueeze(0) >= first_key_idx[:, qs:qe].unsqueeze(-1))
        elif win > 0:
            allowed = allowed & (dist < win).unsqueeze(0)
        if valid_kv_mask is not None:
            allowed = allowed & (valid_kv_mask[:, ks:ke].unsqueeze(1) != 0)
        probs = torch.exp(scores - lse[:, :, qs:qe].unsqueeze(-1)).masked_fill(~allowed.unsqueeze(1), 0.0)

        dv_rep[:, :, ks:ke, :].add_(torch.matmul(probs.transpose(-2, -1), doc))

        if enable_qk_bwd:
            assert dq_f32 is not None and dk_rep is not None and drel_f32 is not None and d_row_all is not None
            dp = torch.matmul(doc, vc.transpose(-2, -1))
            ds = probs * (dp - d_row_all[:, :, qs:qe].unsqueeze(-1))
            dq_f32[:, :, qs:qe, :] = torch.matmul(ds, kc) * scaling
            dk_rep[:, :, ks:ke, :].add_(torch.matmul(ds.transpose(-2, -1), qc) * scaling)
            ds_rel = ds.masked_fill(~in_rel.unsqueeze(0).unsqueeze(0), 0.0)
            drel_f32[:, :, qs:qe, :].scatter_add_(-1, gather_idx, ds_rel)

    dv = dv_rep.view(bsz, h_kv, n_rep, k_len, dh).sum(dim=2).to(v.dtype)
    if not enable_qk_bwd:
        return None, None, dv, None, None

    assert dq_f32 is not None and dk_rep is not None and drel_f32 is not None and dsink_f32 is not None
    dk = dk_rep.view(bsz, h_kv, n_rep, k_len, dh).sum(dim=2).to(k.dtype)
    return dq_f32.to(q.dtype), dk, dv, drel_f32.to(rel_logits.dtype), dsink_f32.to(sinks_3d.dtype)


def _kv_decode_eager(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks_3d: torch.Tensor,
    cache_seqlens: torch.Tensor,
    scaling: float,
    win: int,
    bidirectional_tail: bool,
    ring_cap: int = 0,
    k_scale: torch.Tensor | None = None,
    v_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    bsz, h_q, q_len, dh = query.shape
    h_kv = k_cache.shape[1]
    n_rep = h_q // h_kv
    rel_ext = rel_logits.shape[-1]
    out = torch.empty_like(query)

    for b in range(bsz):
        total_len = int(cache_seqlens[b].item())
        prefix_len = total_len - q_len
        min_kv = max(0, prefix_len - win + 1) if win > 0 else 0
        k_pos_1d = torch.arange(min_kv, total_len, device=query.device)
        phys_1d = (k_pos_1d % ring_cap) if ring_cap > 0 else k_pos_1d

        kb_raw = k_cache[b, :, phys_1d, :].float()
        vb_raw = v_cache[b, :, phys_1d, :].float()
        if k_scale is not None and v_scale is not None:
            kb_raw = kb_raw * k_scale[b, :, phys_1d].float().unsqueeze(-1)
            vb_raw = vb_raw * v_scale[b, :, phys_1d].float().unsqueeze(-1)
        kb = kb_raw.repeat_interleave(n_rep, dim=0)
        vb = vb_raw.repeat_interleave(n_rep, dim=0)
        qb = query[b].float()
        scores = torch.matmul(qb, kb.transpose(-2, -1)) * scaling

        q_pos = torch.arange(prefix_len, total_len, device=query.device).unsqueeze(1)
        k_pos = k_pos_1d.unsqueeze(0)
        dist = q_pos - k_pos
        in_rel = (dist >= 0) & (dist < rel_ext)
        g_idx = dist.clamp(0, rel_ext - 1).unsqueeze(0).expand(h_q, q_len, k_pos_1d.numel())
        rb = rel_logits[b].float().gather(-1, g_idx).masked_fill(~in_rel.unsqueeze(0), 0.0)
        scores = scores + rb

        allowed = torch.ones_like(dist, dtype=torch.bool) if bidirectional_tail else (dist >= 0)
        if win > 0:
            allowed = allowed & (dist.abs() < win if bidirectional_tail else ((dist >= 0) & (dist < win)))
        scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))

        comb = torch.cat([scores, sinks_3d[b].float().unsqueeze(-1)], dim=-1)
        lse_b = torch.logsumexp(comb, dim=-1)
        probs = torch.exp(scores - lse_b.unsqueeze(-1)).masked_fill(~allowed.unsqueeze(0), 0.0)
        out[b] = torch.matmul(probs, vb).to(query.dtype)

    return out
