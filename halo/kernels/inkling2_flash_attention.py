"""Batched 3D Triton FlashAttention and static KV-decode kernels for Inkling 2."""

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
) -> torch.Tensor:
    """Differentiable batched causal/sliding GQA with compact relative-logits bias and attention sinks."""
    sinks_3d = sinks.squeeze(-1) if sinks.ndim == 4 else sinks
    win = int(sliding_window) if sliding_window is not None else 0
    return _Inkling2FlashAttnFn.apply(query, key, value, rel_logits, sinks_3d, float(scaling), win, bool(enable_qk_bwd))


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


def warm_inkling2_flash_attn_kernels(head_dim: int = 128, n_rep: int = 6, rel_ext: int = 1024) -> None:
    """Pre-compile the batched Triton FlashAttention and KV-decode kernels on the active CUDA device."""
    if not (HAS_TRITON and torch.cuda.is_available() and head_dim in (32, 64, 128)):
        return
    dev = torch.device("cuda", torch.cuda.current_device())
    h_kv = 2
    h_q = h_kv * n_rep
    q = torch.zeros((1, h_q, 64, head_dim), device=dev, dtype=torch.bfloat16)
    k = torch.zeros((1, h_kv, 64, head_dim), device=dev, dtype=torch.bfloat16)
    v = torch.zeros((1, h_kv, 64, head_dim), device=dev, dtype=torch.bfloat16)
    rel = torch.zeros((1, h_q, 64, rel_ext), device=dev, dtype=torch.bfloat16)
    snk = torch.zeros((1, h_q, 64), device=dev, dtype=torch.bfloat16)
    for win in (0, 1024):
        _ = inkling2_flash_attn(q, k, v, rel, snk, head_dim**-0.5, sliding_window=win or None)
        seqlens = torch.tensor([16], device=dev, dtype=torch.int32)
        _ = inkling2_kv_decode_attn(
            q[:, :, :1, :].contiguous(),
            k,
            v,
            rel[:, :, :1, :].contiguous(),
            snk[:, :, :1].contiguous(),
            seqlens,
            head_dim**-0.5,
            sliding_window=win or None,
            ring_cap=64 if win else 0,
        )


# --- internal ---


class _Inkling2FlashAttnFn(Function):
    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        rel_logits: torch.Tensor,
        sinks_3d: torch.Tensor,
        scaling: float,
        win: int,
        enable_qk_bwd: bool,
    ) -> torch.Tensor:
        q_c = query.contiguous()
        k_c = key.contiguous()
        v_c = value.contiguous()
        r_c = rel_logits.contiguous()
        s_c = sinks_3d.contiguous()
        dh = q_c.shape[-1]

        if HAS_TRITON and q_c.is_cuda and dh in (32, 64, 128) and q_c.shape[2] == k_c.shape[2] and q_c.dtype in (torch.bfloat16, torch.float16):
            out, lse = _triton_flash_fwd(q_c, k_c, v_c, r_c, s_c, scaling, win)
        else:
            out, lse = _eager_flash_fwd(q_c, k_c, v_c, r_c, s_c, scaling, win)

        ctx.save_for_backward(q_c, k_c, v_c, r_c, s_c, out, lse)
        ctx.scaling = scaling
        ctx.win = win
        ctx.enable_qk_bwd = enable_qk_bwd
        return out

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        q_c, k_c, v_c, r_c, s_c, out, lse = ctx.saved_tensors
        dq, dk, dv, drel, dsink = _tiled_flash_bwd(
            q_c,
            k_c,
            v_c,
            r_c,
            s_c,
            out,
            lse,
            grad_out.contiguous(),
            ctx.scaling,
            ctx.win,
            ctx.enable_qk_bwd,
        )
        return dq, dk, dv, drel, dsink, None, None, None


if HAS_TRITON:

    @triton.jit
    def _inkling2_flash_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Rel_ptr,
        Sink_ptr,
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
        stride_ob,
        stride_oh,
        stride_om,
        stride_lb,
        stride_lh,
        sm_scale,
        seq_len,
        rel_ext,
        win_size,
        N_REP: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        num_heads = stride_qb // stride_qh
        b_idx = pid_bh // num_heads
        h_idx = pid_bh % num_heads
        kv_h_idx = h_idx // N_REP

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, HEAD_DIM)
        m_mask = offs_m < seq_len

        q_ptrs = Q_ptr + b_idx * stride_qb + h_idx * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :]
        q = tl.load(q_ptrs, mask=m_mask[:, None], other=0.0)

        sink_ptrs = Sink_ptr + b_idx * stride_sb + h_idx * stride_sh + offs_m
        sink_val = tl.load(sink_ptrs, mask=m_mask, other=0.0).to(tl.float32)

        m_i = sink_val
        l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, HEAD_DIM], dtype=tl.float32)

        n_end = tl.minimum((pid_m + 1) * BLOCK_M, seq_len)
        n_start = 0
        if win_size > 0:
            n_start = tl.maximum(0, pid_m * BLOCK_M - win_size + 1)
            n_start = (n_start // BLOCK_N) * BLOCK_N

        k_base = K_ptr + b_idx * stride_kb + kv_h_idx * stride_kh
        v_base = V_ptr + b_idx * stride_vb + kv_h_idx * stride_vh
        r_base = Rel_ptr + b_idx * stride_rb + h_idx * stride_rh

        for start_n in range(n_start, n_end, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_mask = offs_n < seq_len

            k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=n_mask[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)).to(tl.float32) * sm_scale

            dist = offs_m[:, None] - offs_n[None, :]
            in_rel = (dist >= 0) & (dist < rel_ext) & m_mask[:, None] & n_mask[None, :]
            safe_dist = tl.minimum(tl.maximum(dist, 0), rel_ext - 1)
            rel_b = tl.load(r_base + offs_m[:, None] * stride_rm + safe_dist, mask=in_rel, other=0.0).to(tl.float32)
            qk = qk + rel_b

            valid = (dist >= 0) & n_mask[None, :]
            if win_size > 0:
                valid = valid & (dist < win_size)
            qk = tl.where(valid, qk, -1.0e38)

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.exp(qk - m_ij[:, None])
            l_i = l_i * alpha + tl.sum(p, axis=1)
            acc = acc * alpha[:, None]

            v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=n_mask[:, None], other=0.0)
            acc += tl.dot(p.to(v.dtype), v).to(tl.float32)
            m_i = m_ij

        out = acc / l_i[:, None]
        lse = m_i + tl.log(l_i)

        o_ptrs = Out_ptr + b_idx * stride_ob + h_idx * stride_oh + offs_m[:, None] * stride_om + offs_d[None, :]
        tl.store(o_ptrs, out.to(Out_ptr.dtype.element_ty), mask=m_mask[:, None])
        l_ptrs = LSE_ptr + b_idx * stride_lb + h_idx * stride_lh + offs_m
        tl.store(l_ptrs, lse, mask=m_mask)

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
            scores = tl.where(valid, scores, -1.0e38)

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
    scaling: float,
    win: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, h_q, seq_len, dh = q.shape
    h_kv = k.shape[1]
    rel_ext = rel_logits.shape[-1]
    out = torch.empty_like(q)
    lse = torch.empty((bsz, h_q, seq_len), device=q.device, dtype=torch.float32)
    block_m = 64
    block_n = 64
    grid = (triton.cdiv(seq_len, block_m), bsz * h_q)
    _inkling2_flash_fwd_kernel[grid](
        q,
        k,
        v,
        rel_logits,
        sinks_3d,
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
        out.stride(0),
        out.stride(1),
        out.stride(2),
        lse.stride(0),
        lse.stride(1),
        scaling,
        seq_len,
        rel_ext,
        win,
        N_REP=h_q // h_kv,
        HEAD_DIM=dh,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=2,
    )
    return out, lse


def _eager_flash_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    rel_logits: torch.Tensor,
    sinks_3d: torch.Tensor,
    scaling: float,
    win: int,
    q_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor]:
    bsz, h_q, q_len, dh = q.shape
    h_kv, k_len = k.shape[1], k.shape[2]
    n_rep = h_q // h_kv
    rel_ext = rel_logits.shape[-1]
    k_rep = k.repeat_interleave(n_rep, dim=1).float()
    v_rep = v.repeat_interleave(n_rep, dim=1).float()
    out = torch.empty_like(q)
    lse = torch.empty((bsz, h_q, q_len), device=q.device, dtype=torch.float32)
    q_offset = k_len - q_len

    for qs in range(0, q_len, q_chunk):
        qe = min(q_len, qs + q_chunk)
        ks = max(0, (qs + q_offset) - win + 1) if win > 0 else 0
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

        allowed = dist >= 0
        if win > 0:
            allowed = allowed & (dist < win)
        scores = scores.masked_fill(~allowed.unsqueeze(0).unsqueeze(0), float("-inf"))

        comb = torch.cat([scores, sinks_3d[:, :, qs:qe].float().unsqueeze(-1)], dim=-1)
        lse_c = torch.logsumexp(comb, dim=-1)
        probs = torch.exp(scores - lse_c.unsqueeze(-1))
        out[:, :, qs:qe, :] = torch.matmul(probs, vc).to(q.dtype)
        lse[:, :, qs:qe] = lse_c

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
    scaling: float,
    win: int,
    enable_qk_bwd: bool,
    q_chunk: int = 256,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    bsz, h_q, q_len, dh = q.shape
    h_kv, k_len = k.shape[1], k.shape[2]
    n_rep = h_q // h_kv
    rel_ext = rel_logits.shape[-1]
    q_offset = k_len - q_len

    k_rep = k.repeat_interleave(n_rep, dim=1).float()
    v_rep = v.repeat_interleave(n_rep, dim=1).float()
    dv_rep = torch.zeros_like(v_rep)

    if enable_qk_bwd:
        dq_f32 = torch.zeros((bsz, h_q, q_len, dh), device=q.device, dtype=torch.float32)
        dk_rep = torch.zeros_like(k_rep)
        drel_f32 = torch.zeros((bsz, h_q, q_len, rel_ext), device=q.device, dtype=torch.float32)
        d_row_all = (do.float() * out.float()).sum(dim=-1)
        p_sink = torch.exp(sinks_3d.float() - lse)
        dsink_f32 = -p_sink * d_row_all
    else:
        dq_f32 = dk_rep = drel_f32 = d_row_all = dsink_f32 = None

    for qs in range(0, q_len, q_chunk):
        qe = min(q_len, qs + q_chunk)
        ks = max(0, (qs + q_offset) - win + 1) if win > 0 else 0
        ke = min(k_len, qe + q_offset)
        qc = q[:, :, qs:qe, :].float()
        doc = do[:, :, qs:qe, :].float()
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

        allowed = dist >= 0
        if win > 0:
            allowed = allowed & (dist < win)
        probs = torch.exp(scores - lse[:, :, qs:qe].unsqueeze(-1)).masked_fill(~allowed.unsqueeze(0).unsqueeze(0), 0.0)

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
