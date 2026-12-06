"""Fused Triton forward and backward FlashAttention kernels with learnable/live per-head sinks and GQA for GptOss."""

from __future__ import annotations

from typing import Any

import torch
from torch.autograd import Function

from halo.env import gptoss_triton_sink_attn

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton: Any = None
    tl: Any = None
    HAS_TRITON = False

_warmed_sink_attn_keys: set[tuple[int, torch.dtype, int, int]] = set()


def gptoss_sink_flash_attention(
    query: torch.Tensor,  # [B, H_q, L, 64]
    key: torch.Tensor,  # [B, H_kv, L, 64]
    value: torch.Tensor,  # [B, H_kv, L, 64]
    sinks: torch.Tensor,  # [H_q]
    valid_mask_2d: torch.Tensor | None,  # [B, L] bool/int or None
    scaling: float,
    sliding_window: int | None,
) -> torch.Tensor:
    """Return ``[B, L, H_q, 64]`` causal (+ optional sliding-window + 2D pad mask) GQA attention with per-head sinks."""
    if not (
        HAS_TRITON
        and gptoss_triton_sink_attn()
        and query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16)
        and query.shape[-1] == 64
        and query.shape[2] == key.shape[2]
        and query.shape[1] >= key.shape[1]
        and query.shape[1] % key.shape[1] == 0
    ):
        return _eager_sink_attention(query, key, value, sinks, valid_mask_2d, scaling, sliding_window)
    window = int(sliding_window) if sliding_window is not None and sliding_window > 0 else 0
    return _GptOssSinkFlashAttnFn.apply(query, key, value, sinks, valid_mask_2d, float(scaling), window)


def warm_gptoss_sink_attn_kernels(
    device: torch.device,
    *,
    dtype: torch.dtype,
    num_heads: int = 64,
    num_kv_heads: int = 8,
    sliding_window: int = 128,
) -> None:
    """Pre-compile both full-causal and sliding-window GptOss Triton sink-attention kernels at model load."""
    if not (HAS_TRITON and torch.cuda.is_available() and gptoss_triton_sink_attn()):
        return
    if dtype not in (torch.bfloat16, torch.float16):
        return
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    key_sig = (dev_idx, dtype, num_heads, num_kv_heads)
    if key_sig in _warmed_sink_attn_keys:
        return
    _warmed_sink_attn_keys.add(key_sig)
    q = torch.zeros((1, num_heads, 192, 64), device=device, dtype=dtype, requires_grad=True)
    k = torch.zeros((1, num_kv_heads, 192, 64), device=device, dtype=dtype, requires_grad=True)
    v = torch.zeros((1, num_kv_heads, 192, 64), device=device, dtype=dtype, requires_grad=True)
    s = torch.zeros((num_heads,), device=device, dtype=torch.float32, requires_grad=False)
    m = torch.ones((1, 192), device=device, dtype=torch.int32)
    for win in (0, sliding_window):
        for mask in (None, m):
            with torch.no_grad():
                gptoss_sink_flash_attention(q, k, v, s, mask, 0.125, win or None)
            out = gptoss_sink_flash_attention(q, k, v, s, mask, 0.125, win or None)
            out.sum().backward()
            q.grad = k.grad = v.grad = None


def gptoss_sink_kv_decode_attn(
    query: torch.Tensor,  # [B, H_q, Q, 64] bf16/fp16
    k_cache: torch.Tensor,  # [B, H_kv, Cap, 64] bf16/fp16
    v_cache: torch.Tensor,  # [B, H_kv, Cap, 64] bf16/fp16
    sinks: torch.Tensor,  # [H_q]
    seqlens: torch.Tensor,  # [B] int32 (total valid length AFTER writing Q new tokens)
    scaling: float,
    sliding_window: int = 0,
    ring_cap: int = 0,
) -> torch.Tensor:
    """Single-launch GQA online-softmax sink KV-decode (``Q=1``) and speculative-verify (``Q=K+1``) kernel.

    Returns ``[B, Q, H_q, 64]``. Zero host syncs, static grid, ``torch.cuda.CUDAGraph`` safe.
    """
    bsz, h_q, q_len, d_dim = query.shape
    h_kv = k_cache.shape[1]
    gqa_group = h_q // h_kv
    win = int(sliding_window) if sliding_window and sliding_window > 0 else 0
    rcap = int(ring_cap) if ring_cap and ring_cap > 0 else 0

    if not (
        HAS_TRITON
        and query.is_cuda
        and query.dtype in (torch.bfloat16, torch.float16)
        and d_dim == 64
        and gqa_group <= 16
    ):
        return _eager_sink_kv_decode_attn(query, k_cache, v_cache, sinks, seqlens, scaling, win, rcap)

    qc = query if query.stride(-1) == 1 else query.contiguous()
    kc = k_cache if k_cache.stride(-1) == 1 else k_cache.contiguous()
    vc = v_cache if v_cache.stride(-1) == 1 else v_cache.contiguous()
    sc = sinks.contiguous()
    sl = seqlens.contiguous()
    out = torch.empty((bsz, q_len, h_q, d_dim), device=qc.device, dtype=qc.dtype)

    _sink_kv_decode_kernel[(bsz, h_kv, q_len)](
        qc,
        kc,
        vc,
        sc,
        sl,
        out,
        qc.stride(0),
        qc.stride(1),
        qc.stride(2),
        kc.stride(0),
        kc.stride(1),
        kc.stride(2),
        vc.stride(0),
        vc.stride(1),
        vc.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        q_len,
        float(scaling),
        GQA_GROUP=gqa_group,
        WINDOW=win,
        RING_CAP=rcap,
        BLOCK_N=64,
        num_warps=4,
        num_stages=1,
    )
    return out


def gptoss_sink_attn_varlen_fwd_lse(
    query: torch.Tensor,  # [N_tot, H_q, 64] bf16/fp16
    key: torch.Tensor,  # [N_tot, H_kv, 64]
    value: torch.Tensor,  # [N_tot, H_kv, 64]
    sinks: torch.Tensor,  # [H_q]
    cu_seqlens: torch.Tensor,  # [B + 1] int32
    max_seqlen: int,
    scaling: float,
    sliding_window: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-padding packed varlen causal/SWA sink FlashAttention forward returning ``(out [N_tot, H_q, 64], lse [H_q, N_tot])``."""
    n_tot, h_q, d_dim = query.shape
    h_kv = key.shape[1]
    gqa_group = h_q // h_kv
    bsz = cu_seqlens.shape[0] - 1
    win = int(sliding_window) if sliding_window and sliding_window > 0 else 0

    if not (HAS_TRITON and query.is_cuda and query.dtype in (torch.bfloat16, torch.float16) and d_dim == 64):
        return _eager_varlen_sink_fwd_lse(query, key, value, sinks, cu_seqlens, scaling, win)

    qc = query if query.stride(-1) == 1 else query.contiguous()
    kc = key if key.stride(-1) == 1 else key.contiguous()
    vc = value if value.stride(-1) == 1 else value.contiguous()
    sc = sinks.contiguous()
    cu = cu_seqlens.to(torch.int32).contiguous()

    out = torch.empty((n_tot, h_q, d_dim), device=qc.device, dtype=qc.dtype)
    lse = torch.empty((h_q, n_tot), device=qc.device, dtype=torch.float32)

    block_m, block_n = 64, 64
    num_m = triton.cdiv(max_seqlen, block_m)
    _varlen_sink_fwd_kernel[(num_m, bsz * h_q)](
        qc,
        kc,
        vc,
        sc,
        cu,
        out,
        lse,
        qc.stride(0),
        qc.stride(1),
        kc.stride(0),
        kc.stride(1),
        vc.stride(0),
        vc.stride(1),
        out.stride(0),
        out.stride(1),
        n_tot,
        float(scaling),
        H_Q=h_q,
        GQA_GROUP=gqa_group,
        WINDOW=win,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=2,
    )
    return out, lse


def gptoss_sink_attn_varlen_dv_bwd(
    query: torch.Tensor,  # [N_tot, H_q, 64]
    key: torch.Tensor,  # [N_tot, H_kv, 64]
    dout: torch.Tensor,  # [N_tot, H_q, 64]
    lse: torch.Tensor,  # [H_q, N_tot] fp32 natural-log LSE (with sink mass absorbed)
    cu_seqlens: torch.Tensor,  # [B + 1] int32
    max_seqlen: int,
    scaling: float,
    sliding_window: int = 0,
) -> torch.Tensor:
    """2-GEMM varlen ``dV = sum_r P_r^T dO_r`` sink value-transport kernel returning ``[N_tot, H_kv, 64]``."""
    n_tot, h_q, d_dim = query.shape
    h_kv = key.shape[1]
    gqa_group = h_q // h_kv
    bsz = cu_seqlens.shape[0] - 1
    win = int(sliding_window) if sliding_window and sliding_window > 0 else 0

    if not (HAS_TRITON and query.is_cuda and query.dtype in (torch.bfloat16, torch.float16) and d_dim == 64):
        return _eager_varlen_sink_dv_bwd(query, key, dout, lse, cu_seqlens, scaling, win)

    qc = query if query.stride(-1) == 1 else query.contiguous()
    kc = key if key.stride(-1) == 1 else key.contiguous()
    doc = dout if dout.stride(-1) == 1 else dout.contiguous()
    cu = cu_seqlens.to(torch.int32).contiguous()
    dv = torch.empty((n_tot, h_kv, d_dim), device=qc.device, dtype=qc.dtype)

    block_m, block_n = 64, 64
    num_n = triton.cdiv(max_seqlen, block_n)
    _varlen_sink_dv_bwd_kernel[(num_n, bsz * h_kv)](
        qc,
        kc,
        doc,
        lse,
        cu,
        dv,
        qc.stride(0),
        qc.stride(1),
        kc.stride(0),
        kc.stride(1),
        doc.stride(0),
        doc.stride(1),
        dv.stride(0),
        dv.stride(1),
        n_tot,
        float(scaling),
        H_KV=h_kv,
        GQA_GROUP=gqa_group,
        WINDOW=win,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=1,
    )
    return dv


def gptoss_sink_attn_varlen_dqdkdv_bwd(
    query: torch.Tensor,  # [N_tot, H_q, 64]
    key: torch.Tensor,  # [N_tot, H_kv, 64]
    value: torch.Tensor,  # [N_tot, H_kv, 64]
    out: torch.Tensor,  # [N_tot, H_q, 64]
    dout: torch.Tensor,  # [N_tot, H_q, 64]
    lse: torch.Tensor,  # [H_q, N_tot] fp32
    cu_seqlens: torch.Tensor,  # [B + 1] int32
    max_seqlen: int,
    scaling: float,
    sliding_window: int = 0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Full exact varlen sink-attention backward returning ``(dQ, dK, dV)`` for ``HALO_OV_GRPO_TOP_K_QK != 0``."""
    n_tot, h_q, d_dim = query.shape
    h_kv = key.shape[1]
    gqa_group = h_q // h_kv
    bsz = cu_seqlens.shape[0] - 1
    win = int(sliding_window) if sliding_window and sliding_window > 0 else 0

    qc = query if query.stride(-1) == 1 else query.contiguous()
    kc = key if key.stride(-1) == 1 else key.contiguous()
    vc = value if value.stride(-1) == 1 else value.contiguous()
    oc = out if out.stride(-1) == 1 else out.contiguous()
    doc = dout if dout.stride(-1) == 1 else dout.contiguous()
    cu = cu_seqlens.to(torch.int32).contiguous()

    # delta[hq, tok] = sum_d out[tok, hq, d] * dout[tok, hq, d]
    delta = (oc.float() * doc.float()).sum(dim=-1).transpose(0, 1).contiguous()  # [H_q, N_tot]

    if not (HAS_TRITON and query.is_cuda and query.dtype in (torch.bfloat16, torch.float16) and d_dim == 64):
        return _eager_varlen_sink_dqdkdv_bwd(qc, kc, vc, doc, lse, delta, cu, scaling, win)

    dq = torch.empty((n_tot, h_q, d_dim), device=qc.device, dtype=qc.dtype)
    dk = torch.empty((n_tot, h_kv, d_dim), device=qc.device, dtype=qc.dtype)
    dv = torch.empty((n_tot, h_kv, d_dim), device=qc.device, dtype=qc.dtype)

    block_m, block_n = 64, 64
    num_m = triton.cdiv(max_seqlen, block_m)
    _varlen_sink_dq_bwd_kernel[(num_m, bsz * h_q)](
        qc,
        kc,
        vc,
        doc,
        lse,
        delta,
        cu,
        dq,
        qc.stride(0),
        qc.stride(1),
        kc.stride(0),
        kc.stride(1),
        vc.stride(0),
        vc.stride(1),
        doc.stride(0),
        doc.stride(1),
        dq.stride(0),
        dq.stride(1),
        n_tot,
        float(scaling),
        H_Q=h_q,
        GQA_GROUP=gqa_group,
        WINDOW=win,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        num_warps=4,
        num_stages=2,
    )

    dkdv_bm, dkdv_bn = 32, 32
    num_n = triton.cdiv(max_seqlen, dkdv_bn)
    _varlen_sink_dkdv_bwd_kernel[(num_n, bsz * h_kv)](
        qc,
        kc,
        vc,
        doc,
        lse,
        delta,
        cu,
        dk,
        dv,
        qc.stride(0),
        qc.stride(1),
        kc.stride(0),
        kc.stride(1),
        vc.stride(0),
        vc.stride(1),
        doc.stride(0),
        doc.stride(1),
        dk.stride(0),
        dk.stride(1),
        dv.stride(0),
        dv.stride(1),
        n_tot,
        float(scaling),
        H_KV=h_kv,
        GQA_GROUP=gqa_group,
        WINDOW=win,
        BLOCK_M=dkdv_bm,
        BLOCK_N=dkdv_bn,
        num_warps=4,
        num_stages=1,
    )
    return dq, dk, dv


# --- internal ---


def _eager_sink_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sinks: torch.Tensor,
    valid_mask_2d: torch.Tensor | None,
    scaling: float,
    sliding_window: int | None,
) -> torch.Tensor:
    bsz, h_q, seq_len, d_dim = query.shape
    h_kv = key.shape[1]
    group = h_q // h_kv
    k_rep = key.repeat_interleave(group, dim=1) if group > 1 else key
    v_rep = value.repeat_interleave(group, dim=1) if group > 1 else value
    scores = torch.matmul(query.float(), k_rep.float().transpose(-2, -1)) * scaling
    idx = torch.arange(seq_len, device=query.device)
    allowed = idx[None, :] <= idx[:, None]
    if sliding_window is not None and sliding_window > 0:
        allowed = allowed & (idx[None, :] >= (idx[:, None] - (sliding_window - 1)))
    allowed_4d = allowed[None, None, :, :]
    if valid_mask_2d is not None:
        allowed_4d = allowed_4d & (valid_mask_2d[:, None, None, :] != 0)
    scores = scores.masked_fill(~allowed_4d, float("-inf"))
    sink_col = sinks.float().view(1, h_q, 1, 1).expand(bsz, h_q, seq_len, 1)
    probs = torch.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)[..., :-1]
    out = torch.matmul(probs, v_rep.float()).to(query.dtype)
    return out.transpose(1, 2).contiguous()


if HAS_TRITON:

    @triton.jit(do_not_specialize=["seq_len"])
    def _sink_attn_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Sink_ptr,
        Mask_ptr,
        Out_ptr,
        Lse_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_ob,
        stride_om,
        stride_oh,
        seq_len,
        scale,
        H_Q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        WINDOW: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H_Q).to(tl.int64)
        hq = (pid_bh % H_Q).to(tl.int64)
        hkv = hq // GQA_GROUP

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, 64)
        m_valid = offs_m < seq_len

        q_ptrs = Q_ptr + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :]
        q = tl.load(q_ptrs, mask=m_valid[:, None], other=0.0)

        sink_val = tl.load(Sink_ptr + hq).to(tl.float32)
        m_i = tl.full([BLOCK_M], sink_val, dtype=tl.float32)
        l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, 64], dtype=tl.float32)

        hi_n = tl.minimum((pid_m + 1) * BLOCK_M, seq_len)
        if WINDOW > 0:
            lo_raw = tl.maximum(0, pid_m * BLOCK_M - (WINDOW - 1))
            lo_block = (lo_raw // BLOCK_N) * BLOCK_N
        else:
            lo_block = 0

        k_base = K_ptr + b * stride_kb + hkv * stride_kh
        v_base = V_ptr + b * stride_vb + hkv * stride_vh

        for start_n in range(lo_block, hi_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_valid = offs_n < seq_len
            if HAS_MASK:
                pad_ok = tl.load(Mask_ptr + b * seq_len + offs_n, mask=n_valid, other=0) != 0
                n_valid = n_valid & pad_ok

            k = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=offs_n[:, None] < seq_len, other=0.0
            )
            qk = tl.dot(q, tl.trans(k)) * scale

            mask = (offs_n[None, :] <= offs_m[:, None]) & n_valid[None, :]
            if WINDOW > 0:
                mask = mask & (offs_n[None, :] >= (offs_m[:, None] - (WINDOW - 1)))
            qk = tl.where(mask, qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.where(mask, tl.exp(qk - m_ij[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            v = tl.load(
                v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=offs_n[:, None] < seq_len, other=0.0
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)
            m_i = m_ij

        out = acc / l_i[:, None]
        lse = m_i + tl.log(l_i)

        tl.store(Lse_ptr + (b * H_Q + hq) * seq_len + offs_m, lse, mask=m_valid)
        o_ptrs = Out_ptr + b * stride_ob + offs_m[:, None] * stride_om + hq * stride_oh + offs_d[None, :]
        tl.store(o_ptrs, out.to(Out_ptr.dtype.element_ty), mask=m_valid[:, None])

    @triton.jit(do_not_specialize=["seq_len"])
    def _sink_attn_bwd_prep_kernel(
        Out_ptr,
        DOut_ptr,
        Lse_ptr,
        Sink_ptr,
        Delta_ptr,
        DSinkPart_ptr,
        stride_ob,
        stride_om,
        stride_oh,
        seq_len,
        num_m_blocks,
        H_Q: tl.constexpr,
        COMPUTE_DSINK: tl.constexpr,
        BLOCK_M: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H_Q).to(tl.int64)
        hq = (pid_bh % H_Q).to(tl.int64)

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, 64)
        m_valid = offs_m < seq_len

        o_ptrs = Out_ptr + b * stride_ob + offs_m[:, None] * stride_om + hq * stride_oh + offs_d[None, :]
        do_ptrs = DOut_ptr + b * stride_ob + offs_m[:, None] * stride_om + hq * stride_oh + offs_d[None, :]
        o = tl.load(o_ptrs, mask=m_valid[:, None], other=0.0).to(tl.float32)
        do = tl.load(do_ptrs, mask=m_valid[:, None], other=0.0).to(tl.float32)

        delta = tl.sum(o * do, axis=1)
        tl.store(Delta_ptr + (b * H_Q + hq) * seq_len + offs_m, delta, mask=m_valid)

        if COMPUTE_DSINK:
            lse = tl.load(Lse_ptr + (b * H_Q + hq) * seq_len + offs_m, mask=m_valid, other=0.0)
            sink_val = tl.load(Sink_ptr + hq).to(tl.float32)
            w_sink = tl.where(m_valid, tl.exp(sink_val - lse), 0.0)
            dsink_tile = -tl.sum(w_sink * delta, axis=0)
            tl.store(DSinkPart_ptr + (b * num_m_blocks + pid_m) * H_Q + hq, dsink_tile)

    @triton.jit(do_not_specialize=["seq_len"])
    def _sink_attn_bwd_dq_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        DOut_ptr,
        Lse_ptr,
        Delta_ptr,
        Mask_ptr,
        DQ_ptr,
        stride_qb,
        stride_qh,
        stride_qm,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_ob,
        stride_om,
        stride_oh,
        seq_len,
        scale,
        H_Q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        WINDOW: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H_Q).to(tl.int64)
        hq = (pid_bh % H_Q).to(tl.int64)
        hkv = hq // GQA_GROUP

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, 64)
        m_valid = offs_m < seq_len

        q = tl.load(
            Q_ptr + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :],
            mask=m_valid[:, None],
            other=0.0,
        )
        do = tl.load(
            DOut_ptr + b * stride_ob + offs_m[:, None] * stride_om + hq * stride_oh + offs_d[None, :],
            mask=m_valid[:, None],
            other=0.0,
        )
        lse = tl.load(Lse_ptr + (b * H_Q + hq) * seq_len + offs_m, mask=m_valid, other=0.0)
        delta = tl.load(Delta_ptr + (b * H_Q + hq) * seq_len + offs_m, mask=m_valid, other=0.0)

        dq_acc = tl.zeros([BLOCK_M, 64], dtype=tl.float32)

        hi_n = tl.minimum((pid_m + 1) * BLOCK_M, seq_len)
        if WINDOW > 0:
            lo_raw = tl.maximum(0, pid_m * BLOCK_M - (WINDOW - 1))
            lo_block = (lo_raw // BLOCK_N) * BLOCK_N
        else:
            lo_block = 0

        k_base = K_ptr + b * stride_kb + hkv * stride_kh
        v_base = V_ptr + b * stride_vb + hkv * stride_vh

        for start_n in range(lo_block, hi_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_valid = offs_n < seq_len
            if HAS_MASK:
                pad_ok = tl.load(Mask_ptr + b * seq_len + offs_n, mask=n_valid, other=0) != 0
                n_valid = n_valid & pad_ok

            k = tl.load(
                k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=offs_n[:, None] < seq_len, other=0.0
            )
            v = tl.load(
                v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=offs_n[:, None] < seq_len, other=0.0
            )

            qk = tl.dot(q, tl.trans(k)) * scale
            mask = (offs_n[None, :] <= offs_m[:, None]) & n_valid[None, :] & m_valid[:, None]
            if WINDOW > 0:
                mask = mask & (offs_n[None, :] >= (offs_m[:, None] - (WINDOW - 1)))

            p = tl.where(mask, tl.exp(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dq_acc += tl.dot(ds.to(q.dtype), k)

        dq_acc = dq_acc * scale
        dq_ptrs = DQ_ptr + b * (H_Q * seq_len * 64) + hq * (seq_len * 64) + offs_m[:, None] * 64 + offs_d[None, :]
        tl.store(dq_ptrs, dq_acc.to(DQ_ptr.dtype.element_ty), mask=m_valid[:, None])

    @triton.jit(do_not_specialize=["seq_len"])
    def _sink_attn_bwd_dkdv_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        DOut_ptr,
        Lse_ptr,
        Delta_ptr,
        Mask_ptr,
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
        stride_ob,
        stride_om,
        stride_oh,
        seq_len,
        scale,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        WINDOW: tl.constexpr,
        HAS_MASK: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bhkv = tl.program_id(1)
        b = (pid_bhkv // H_KV).to(tl.int64)
        hkv = (pid_bhkv % H_KV).to(tl.int64)

        start_n = pid_n * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, 64)
        n_in_bounds = offs_n < seq_len
        n_valid = n_in_bounds
        if HAS_MASK:
            pad_ok = tl.load(Mask_ptr + b * seq_len + offs_n, mask=n_in_bounds, other=0) != 0
            n_valid = n_valid & pad_ok

        k = tl.load(
            K_ptr + b * stride_kb + hkv * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :],
            mask=n_in_bounds[:, None],
            other=0.0,
        )
        v = tl.load(
            V_ptr + b * stride_vb + hkv * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :],
            mask=n_in_bounds[:, None],
            other=0.0,
        )

        dk_acc = tl.zeros([BLOCK_N, 64], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, 64], dtype=tl.float32)

        lo_m = start_n
        if WINDOW > 0:  # noqa: SIM108
            hi_m = tl.minimum(seq_len, start_n + BLOCK_N + WINDOW - 1)
        else:
            hi_m = seq_len

        for start_m in range(lo_m, hi_m, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            m_valid = offs_m < seq_len
            mask = (offs_n[None, :] <= offs_m[:, None]) & n_valid[None, :] & m_valid[:, None]
            if WINDOW > 0:
                mask = mask & (offs_n[None, :] >= (offs_m[:, None] - (WINDOW - 1)))

            for g in tl.static_range(GQA_GROUP):
                hq = hkv * GQA_GROUP + g
                q = tl.load(
                    Q_ptr + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :],
                    mask=m_valid[:, None],
                    other=0.0,
                )
                do = tl.load(
                    DOut_ptr + b * stride_ob + offs_m[:, None] * stride_om + hq * stride_oh + offs_d[None, :],
                    mask=m_valid[:, None],
                    other=0.0,
                )
                lse = tl.load(Lse_ptr + (b * H_Q + hq) * seq_len + offs_m, mask=m_valid, other=0.0)
                delta = tl.load(Delta_ptr + (b * H_Q + hq) * seq_len + offs_m, mask=m_valid, other=0.0)

                qk = tl.dot(q, tl.trans(k)) * scale
                p = tl.where(mask, tl.exp(qk - lse[:, None]), 0.0)
                dv_acc += tl.dot(tl.trans(p.to(do.dtype)), do)

                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dk_acc += tl.dot(tl.trans(ds.to(q.dtype)), q)

        dk_acc = dk_acc * scale
        dk_ptrs = DK_ptr + b * (H_KV * seq_len * 64) + hkv * (seq_len * 64) + offs_n[:, None] * 64 + offs_d[None, :]
        dv_ptrs = DV_ptr + b * (H_KV * seq_len * 64) + hkv * (seq_len * 64) + offs_n[:, None] * 64 + offs_d[None, :]
        tl.store(dk_ptrs, dk_acc.to(DK_ptr.dtype.element_ty), mask=n_in_bounds[:, None])
        tl.store(dv_ptrs, dv_acc.to(DV_ptr.dtype.element_ty), mask=n_in_bounds[:, None])


class _GptOssSinkFlashAttnFn(Function):
    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sinks: torch.Tensor,
        valid_mask_2d: torch.Tensor | None,
        scaling: float,
        window: int,
    ) -> torch.Tensor:
        qc = query if query.stride(-1) == 1 else query.contiguous()
        kc = key if key.stride(-1) == 1 else key.contiguous()
        vc = value if value.stride(-1) == 1 else value.contiguous()
        sc = sinks.contiguous()
        mc = None if valid_mask_2d is None else valid_mask_2d.contiguous()

        bsz, h_q, seq_len, d_dim = qc.shape
        h_kv = kc.shape[1]
        gqa_group = h_q // h_kv

        out = torch.empty((bsz, seq_len, h_q, d_dim), device=qc.device, dtype=qc.dtype)
        lse = torch.empty((bsz, h_q, seq_len), device=qc.device, dtype=torch.float32)

        block_m = 64
        block_n = 64
        num_m_blocks = triton.cdiv(seq_len, block_m)
        _sink_attn_fwd_kernel[(num_m_blocks, bsz * h_q)](
            qc,
            kc,
            vc,
            sc,
            mc if mc is not None else qc,
            out,
            lse,
            qc.stride(0),
            qc.stride(1),
            qc.stride(2),
            kc.stride(0),
            kc.stride(1),
            kc.stride(2),
            vc.stride(0),
            vc.stride(1),
            vc.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            seq_len,
            scaling,
            H_Q=h_q,
            GQA_GROUP=gqa_group,
            WINDOW=window,
            HAS_MASK=mc is not None,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=2,
        )
        ctx.save_for_backward(qc, kc, vc, sc, out, lse, mc)
        ctx.scaling = scaling
        ctx.window = window
        return out

    @staticmethod
    def backward(ctx: Any, dout: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        qc, kc, vc, sc, out, lse, mc = ctx.saved_tensors
        scaling: float = ctx.scaling
        window: int = ctx.window
        doc = dout.contiguous()

        bsz, h_q, seq_len, d_dim = qc.shape
        h_kv = kc.shape[1]
        gqa_group = h_q // h_kv
        block_m = 64
        block_n = 64
        num_m_blocks = triton.cdiv(seq_len, block_m)

        needs_sink = bool(ctx.needs_input_grad[3])
        delta = torch.empty((bsz, h_q, seq_len), device=qc.device, dtype=torch.float32)
        dsink_part = (
            torch.empty((bsz * num_m_blocks, h_q), device=qc.device, dtype=torch.float32) if needs_sink else delta
        )

        _sink_attn_bwd_prep_kernel[(num_m_blocks, bsz * h_q)](
            out,
            doc,
            lse,
            sc,
            delta,
            dsink_part,
            out.stride(0),
            out.stride(1),
            out.stride(2),
            seq_len,
            num_m_blocks,
            H_Q=h_q,
            COMPUTE_DSINK=needs_sink,
            BLOCK_M=block_m,
            num_warps=4,
        )

        dq = torch.empty((bsz, h_q, seq_len, d_dim), device=qc.device, dtype=qc.dtype)
        dk = torch.empty((bsz, h_kv, seq_len, d_dim), device=kc.device, dtype=kc.dtype)
        dv = torch.empty((bsz, h_kv, seq_len, d_dim), device=vc.device, dtype=vc.dtype)

        _sink_attn_bwd_dq_kernel[(num_m_blocks, bsz * h_q)](
            qc,
            kc,
            vc,
            doc,
            lse,
            delta,
            mc if mc is not None else qc,
            dq,
            qc.stride(0),
            qc.stride(1),
            qc.stride(2),
            kc.stride(0),
            kc.stride(1),
            kc.stride(2),
            vc.stride(0),
            vc.stride(1),
            vc.stride(2),
            doc.stride(0),
            doc.stride(1),
            doc.stride(2),
            seq_len,
            scaling,
            H_Q=h_q,
            GQA_GROUP=gqa_group,
            WINDOW=window,
            HAS_MASK=mc is not None,
            BLOCK_M=block_m,
            BLOCK_N=block_n,
            num_warps=4,
            num_stages=2,
        )

        dkdv_block_m = 32
        dkdv_block_n = 32
        dkdv_num_n_blocks = triton.cdiv(seq_len, dkdv_block_n)
        _sink_attn_bwd_dkdv_kernel[(dkdv_num_n_blocks, bsz * h_kv)](
            qc,
            kc,
            vc,
            doc,
            lse,
            delta,
            mc if mc is not None else qc,
            dk,
            dv,
            qc.stride(0),
            qc.stride(1),
            qc.stride(2),
            kc.stride(0),
            kc.stride(1),
            kc.stride(2),
            vc.stride(0),
            vc.stride(1),
            vc.stride(2),
            doc.stride(0),
            doc.stride(1),
            doc.stride(2),
            seq_len,
            scaling,
            H_Q=h_q,
            H_KV=h_kv,
            GQA_GROUP=gqa_group,
            WINDOW=window,
            HAS_MASK=mc is not None,
            BLOCK_M=dkdv_block_m,
            BLOCK_N=dkdv_block_n,
            num_warps=4,
            num_stages=1,
        )

        dsink = dsink_part.sum(dim=0).to(sc.dtype) if needs_sink else None
        return dq, dk, dv, dsink, None, None, None


def _eager_sink_kv_decode_attn(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    sinks: torch.Tensor,
    seqlens: torch.Tensor,
    scaling: float,
    window: int,
    ring_cap: int,
) -> torch.Tensor:
    bsz, h_q, q_len, d_dim = query.shape
    h_kv = k_cache.shape[1]
    group = h_q // h_kv
    out = torch.zeros((bsz, q_len, h_q, d_dim), device=query.device, dtype=query.dtype)
    for b in range(bsz):
        tot = int(seqlens[b].item())
        start = tot - q_len
        for qi in range(q_len):
            cur_pos = start + qi
            lo = max(0, cur_pos - (window - 1)) if window > 0 else 0
            hi = cur_pos + 1
            pos = torch.arange(lo, hi, device=query.device, dtype=torch.long)
            phys = (pos % ring_cap) if ring_cap > 0 else pos
            k_sel = k_cache[b, :, phys, :].float()  # [H_kv, L_eff, 64]
            v_sel = v_cache[b, :, phys, :].float()
            if group > 1:
                k_sel = k_sel.repeat_interleave(group, dim=0)
                v_sel = v_sel.repeat_interleave(group, dim=0)
            q_vec = query[b, :, qi, :].float()  # [H_q, 64]
            scores = torch.einsum("hd,hnd->hn", q_vec, k_sel) * scaling  # [H_q, L_eff]
            sink_col = sinks.float().unsqueeze(-1)
            probs = torch.softmax(torch.cat([scores, sink_col], dim=-1), dim=-1)[..., :-1]
            out[b, qi] = torch.einsum("hn,hnd->hd", probs, v_sel).to(query.dtype)
    return out


def _eager_varlen_sink_fwd_lse(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    sinks: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scaling: float,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    n_tot, h_q, d_dim = query.shape
    h_kv = key.shape[1]
    group = h_q // h_kv
    out = torch.empty((n_tot, h_q, d_dim), device=query.device, dtype=query.dtype)
    lse = torch.empty((h_q, n_tot), device=query.device, dtype=torch.float32)
    bsz = cu_seqlens.shape[0] - 1
    for b in range(bsz):
        s, e = int(cu_seqlens[b].item()), int(cu_seqlens[b + 1].item())
        sl = e - s
        if sl == 0:
            continue
        qb = query[s:e].transpose(0, 1).float()  # [H_q, sl, 64]
        kb = key[s:e].transpose(0, 1).float()
        vb = value[s:e].transpose(0, 1).float()
        if group > 1:
            kb = kb.repeat_interleave(group, dim=0)
            vb = vb.repeat_interleave(group, dim=0)
        scores = torch.matmul(qb, kb.transpose(-2, -1)) * scaling
        idx = torch.arange(sl, device=query.device)
        allowed = idx[None, :] <= idx[:, None]
        if window > 0:
            allowed = allowed & (idx[None, :] >= (idx[:, None] - (window - 1)))
        scores = scores.masked_fill(~allowed.unsqueeze(0), float("-inf"))
        sink_col = sinks.float().view(h_q, 1, 1).expand(h_q, sl, 1)
        cat = torch.cat([scores, sink_col], dim=-1)
        lse_b = torch.logsumexp(cat, dim=-1)  # [H_q, sl]
        probs = torch.exp(scores - lse_b.unsqueeze(-1))
        out[s:e] = torch.matmul(probs, vb).transpose(0, 1).to(query.dtype)
        lse[:, s:e] = lse_b
    return out, lse


def _eager_varlen_sink_dv_bwd(
    query: torch.Tensor,
    key: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scaling: float,
    window: int,
) -> torch.Tensor:
    n_tot, h_q, d_dim = query.shape
    h_kv = key.shape[1]
    group = h_q // h_kv
    dv = torch.zeros((n_tot, h_kv, d_dim), device=query.device, dtype=query.dtype)
    bsz = cu_seqlens.shape[0] - 1
    for b in range(bsz):
        s, e = int(cu_seqlens[b].item()), int(cu_seqlens[b + 1].item())
        sl = e - s
        if sl == 0:
            continue
        qb = query[s:e].transpose(0, 1).float()
        kb = key[s:e].transpose(0, 1).float()
        dob = dout[s:e].transpose(0, 1).float()
        lseb = lse[:, s:e]
        if group > 1:
            kb = kb.repeat_interleave(group, dim=0)
        scores = torch.matmul(qb, kb.transpose(-2, -1)) * scaling
        idx = torch.arange(sl, device=query.device)
        allowed = idx[None, :] <= idx[:, None]
        if window > 0:
            allowed = allowed & (idx[None, :] >= (idx[:, None] - (window - 1)))
        probs = torch.exp(scores - lseb.unsqueeze(-1)).masked_fill(~allowed.unsqueeze(0), 0.0)
        dv_rep = torch.matmul(probs.transpose(-2, -1), dob)  # [H_q, sl, 64]
        dv_b = dv_rep.view(h_kv, group, sl, d_dim).sum(dim=1) if group > 1 else dv_rep
        dv[s:e] = dv_b.transpose(0, 1).to(query.dtype)
    return dv


def _eager_varlen_sink_dqdkdv_bwd(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    dout: torch.Tensor,
    lse: torch.Tensor,
    delta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scaling: float,
    window: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n_tot, h_q, d_dim = query.shape
    h_kv = key.shape[1]
    group = h_q // h_kv
    dq = torch.zeros_like(query)
    dk = torch.zeros_like(key)
    dv = torch.zeros_like(value)
    bsz = cu_seqlens.shape[0] - 1
    for b in range(bsz):
        s, e = int(cu_seqlens[b].item()), int(cu_seqlens[b + 1].item())
        sl = e - s
        if sl == 0:
            continue
        qb = query[s:e].transpose(0, 1).float()
        kb = key[s:e].transpose(0, 1).float()
        vb = value[s:e].transpose(0, 1).float()
        dob = dout[s:e].transpose(0, 1).float()
        lseb = lse[:, s:e]
        deltab = delta[:, s:e]
        k_rep = kb.repeat_interleave(group, dim=0) if group > 1 else kb
        v_rep = vb.repeat_interleave(group, dim=0) if group > 1 else vb
        scores = torch.matmul(qb, k_rep.transpose(-2, -1)) * scaling
        idx = torch.arange(sl, device=query.device)
        allowed = idx[None, :] <= idx[:, None]
        if window > 0:
            allowed = allowed & (idx[None, :] >= (idx[:, None] - (window - 1)))
        probs = torch.exp(scores - lseb.unsqueeze(-1)).masked_fill(~allowed.unsqueeze(0), 0.0)
        dv_rep = torch.matmul(probs.transpose(-2, -1), dob)
        dp = torch.matmul(dob, v_rep.transpose(-2, -1))
        ds = probs * (dp - deltab.unsqueeze(-1))
        dq_b = torch.matmul(ds, k_rep) * scaling
        dk_rep = torch.matmul(ds.transpose(-2, -1), qb) * scaling
        dq[s:e] = dq_b.transpose(0, 1).to(query.dtype)
        dk[s:e] = (
            (dk_rep.view(h_kv, group, sl, d_dim).sum(dim=1) if group > 1 else dk_rep).transpose(0, 1).to(key.dtype)
        )
        dv[s:e] = (
            (dv_rep.view(h_kv, group, sl, d_dim).sum(dim=1) if group > 1 else dv_rep).transpose(0, 1).to(value.dtype)
        )
    return dq, dk, dv


if HAS_TRITON:

    @triton.jit
    def _sink_kv_decode_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Sink_ptr,
        Seqlens_ptr,
        Out_ptr,
        stride_qb,
        stride_qh,
        stride_qq,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_vb,
        stride_vh,
        stride_vn,
        stride_ob,
        stride_oq,
        stride_oh,
        q_len,
        scale,
        GQA_GROUP: tl.constexpr,
        WINDOW: tl.constexpr,
        RING_CAP: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        b = tl.program_id(0).to(tl.int64)
        hkv = tl.program_id(1).to(tl.int64)
        qi = tl.program_id(2).to(tl.int64)

        total_len = tl.load(Seqlens_ptr + b).to(tl.int32)
        cur_pos = total_len - q_len + qi.to(tl.int32)
        hi = cur_pos + 1
        if WINDOW > 0:
            lo = tl.maximum(0, cur_pos - (WINDOW - 1))
            lo_block = (lo // BLOCK_N) * BLOCK_N
        else:
            lo = 0
            lo_block = 0

        # Pad GQA group to 16 so tl.dot runs directly on Tensor Cores while SMEM stays < 16 KiB
        offs_g = tl.arange(0, 16)
        g_mask = offs_g < GQA_GROUP
        offs_d = tl.arange(0, 64)
        hq = hkv * GQA_GROUP + offs_g

        q_ptrs = Q_ptr + b * stride_qb + hq[:, None] * stride_qh + qi * stride_qq + offs_d[None, :]
        q = tl.load(q_ptrs, mask=g_mask[:, None], other=0.0)

        sink_val = tl.load(Sink_ptr + hq, mask=g_mask, other=0.0).to(tl.float32)
        m_i = sink_val
        l_i = tl.full([16], 1.0, dtype=tl.float32)
        acc = tl.zeros([16, 64], dtype=tl.float32)

        k_base = K_ptr + b * stride_kb + hkv * stride_kh
        v_base = V_ptr + b * stride_vb + hkv * stride_vh

        for start_n in range(lo_block, hi, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_valid = (offs_n >= lo) & (offs_n < hi)
            if RING_CAP > 0:
                phys_n = tl.where(n_valid, offs_n % RING_CAP, 0).to(tl.int64)
            else:
                phys_n = tl.where(n_valid, offs_n, 0).to(tl.int64)

            k = tl.load(k_base + phys_n[:, None] * stride_kn + offs_d[None, :], mask=n_valid[:, None], other=0.0)
            qk = tl.dot(q, tl.trans(k)) * scale
            qk = tl.where(n_valid[None, :], qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.where(n_valid[None, :], tl.exp(qk - m_ij[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            v = tl.load(v_base + phys_n[:, None] * stride_vn + offs_d[None, :], mask=n_valid[:, None], other=0.0)
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)
            m_i = m_ij

        out = acc / l_i[:, None]
        o_ptrs = Out_ptr + b * stride_ob + qi * stride_oq + hq[:, None] * stride_oh + offs_d[None, :]
        tl.store(o_ptrs, out.to(Out_ptr.dtype.element_ty), mask=g_mask[:, None])

    @triton.jit(do_not_specialize=["n_tot"])
    def _varlen_sink_fwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        Sink_ptr,
        Cu_ptr,
        Out_ptr,
        Lse_ptr,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        stride_vt,
        stride_vh,
        stride_ot,
        stride_oh,
        n_tot,
        scale,
        H_Q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        WINDOW: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H_Q).to(tl.int64)
        hq = (pid_bh % H_Q).to(tl.int64)
        hkv = hq // GQA_GROUP

        seq_start = tl.load(Cu_ptr + b).to(tl.int64)
        seq_end = tl.load(Cu_ptr + b + 1).to(tl.int64)
        seq_len = (seq_end - seq_start).to(tl.int32)
        if pid_m * BLOCK_M >= seq_len:
            return

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, 64)
        m_valid = offs_m < seq_len
        t_m = seq_start + offs_m.to(tl.int64)

        q = tl.load(
            Q_ptr + t_m[:, None] * stride_qt + hq * stride_qh + offs_d[None, :], mask=m_valid[:, None], other=0.0
        )
        sink_val = tl.load(Sink_ptr + hq).to(tl.float32)
        m_i = tl.full([BLOCK_M], sink_val, dtype=tl.float32)
        l_i = tl.full([BLOCK_M], 1.0, dtype=tl.float32)
        acc = tl.zeros([BLOCK_M, 64], dtype=tl.float32)

        hi_n = tl.minimum((pid_m + 1) * BLOCK_M, seq_len)
        if WINDOW > 0:
            lo_raw = tl.maximum(0, pid_m * BLOCK_M - (WINDOW - 1))
            lo_block = (lo_raw // BLOCK_N) * BLOCK_N
        else:
            lo_block = 0

        for start_n in range(lo_block, hi_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_valid = offs_n < seq_len
            t_n = seq_start + offs_n.to(tl.int64)

            k = tl.load(
                K_ptr + t_n[:, None] * stride_kt + hkv * stride_kh + offs_d[None, :], mask=n_valid[:, None], other=0.0
            )
            qk = tl.dot(q, tl.trans(k)) * scale
            mask = (offs_n[None, :] <= offs_m[:, None]) & n_valid[None, :]
            if WINDOW > 0:
                mask = mask & (offs_n[None, :] >= (offs_m[:, None] - (WINDOW - 1)))
            qk = tl.where(mask, qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.where(mask, tl.exp(qk - m_ij[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            v = tl.load(
                V_ptr + t_n[:, None] * stride_vt + hkv * stride_vh + offs_d[None, :], mask=n_valid[:, None], other=0.0
            )
            acc = acc * alpha[:, None] + tl.dot(p.to(q.dtype), v)
            m_i = m_ij

        out = acc / l_i[:, None]
        lse = m_i + tl.log(l_i)
        tl.store(Lse_ptr + hq * n_tot + t_m, lse, mask=m_valid)
        tl.store(
            Out_ptr + t_m[:, None] * stride_ot + hq * stride_oh + offs_d[None, :],
            out.to(Out_ptr.dtype.element_ty),
            mask=m_valid[:, None],
        )

    @triton.jit(do_not_specialize=["n_tot"])
    def _varlen_sink_dv_bwd_kernel(
        Q_ptr,
        K_ptr,
        DOut_ptr,
        Lse_ptr,
        Cu_ptr,
        DV_ptr,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        stride_dot,
        stride_doh,
        stride_dvt,
        stride_dvh,
        n_tot,
        scale,
        H_KV: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        WINDOW: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        """2-GEMM varlen ``dV = sum_r P_r^T dO_r`` pinning ``K_j`` once across all ``GQA_GROUP`` query heads."""
        pid_n = tl.program_id(0)
        pid_bkv = tl.program_id(1)
        b = (pid_bkv // H_KV).to(tl.int64)
        hkv = (pid_bkv % H_KV).to(tl.int64)

        seq_start = tl.load(Cu_ptr + b).to(tl.int64)
        seq_end = tl.load(Cu_ptr + b + 1).to(tl.int64)
        seq_len = (seq_end - seq_start).to(tl.int32)
        start_n = pid_n * BLOCK_N
        if start_n >= seq_len:
            return

        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, 64)
        n_valid = offs_n < seq_len
        t_n = seq_start + offs_n.to(tl.int64)

        k = tl.load(
            K_ptr + t_n[:, None] * stride_kt + hkv * stride_kh + offs_d[None, :], mask=n_valid[:, None], other=0.0
        )
        dv_acc = tl.zeros([BLOCK_N, 64], dtype=tl.float32)

        hi_m = tl.minimum(seq_len, start_n + BLOCK_N + WINDOW - 1) if WINDOW > 0 else seq_len

        for g in tl.static_range(GQA_GROUP):
            hq = hkv * GQA_GROUP + g
            for start_m in range(start_n, hi_m, BLOCK_M):
                offs_m = start_m + tl.arange(0, BLOCK_M)
                m_valid = offs_m < seq_len
                t_m = seq_start + offs_m.to(tl.int64)

                q = tl.load(
                    Q_ptr + t_m[:, None] * stride_qt + hq * stride_qh + offs_d[None, :],
                    mask=m_valid[:, None],
                    other=0.0,
                )
                lse = tl.load(Lse_ptr + hq * n_tot + t_m, mask=m_valid, other=1.0e20)

                qk_t = tl.dot(k, tl.trans(q)) * scale  # [BLOCK_N, BLOCK_M]
                mask = (offs_m[None, :] >= offs_n[:, None]) & m_valid[None, :] & n_valid[:, None]
                if WINDOW > 0:
                    mask = mask & (offs_n[:, None] >= (offs_m[None, :] - (WINDOW - 1)))
                p_t = tl.where(mask, tl.exp(qk_t - lse[None, :]), 0.0)

                do = tl.load(
                    DOut_ptr + t_m[:, None] * stride_dot + hq * stride_doh + offs_d[None, :],
                    mask=m_valid[:, None],
                    other=0.0,
                )
                dv_acc += tl.dot(p_t.to(do.dtype), do)

        tl.store(
            DV_ptr + t_n[:, None] * stride_dvt + hkv * stride_dvh + offs_d[None, :],
            dv_acc.to(DV_ptr.dtype.element_ty),
            mask=n_valid[:, None],
        )

    @triton.jit(do_not_specialize=["n_tot"])
    def _varlen_sink_dq_bwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        DOut_ptr,
        Lse_ptr,
        Delta_ptr,
        Cu_ptr,
        DQ_ptr,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        stride_vt,
        stride_vh,
        stride_dot,
        stride_doh,
        stride_dqt,
        stride_dqh,
        n_tot,
        scale,
        H_Q: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        WINDOW: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_bh = tl.program_id(1)
        b = (pid_bh // H_Q).to(tl.int64)
        hq = (pid_bh % H_Q).to(tl.int64)
        hkv = hq // GQA_GROUP

        seq_start = tl.load(Cu_ptr + b).to(tl.int64)
        seq_end = tl.load(Cu_ptr + b + 1).to(tl.int64)
        seq_len = (seq_end - seq_start).to(tl.int32)
        if pid_m * BLOCK_M >= seq_len:
            return

        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, 64)
        m_valid = offs_m < seq_len
        t_m = seq_start + offs_m.to(tl.int64)

        q = tl.load(
            Q_ptr + t_m[:, None] * stride_qt + hq * stride_qh + offs_d[None, :], mask=m_valid[:, None], other=0.0
        )
        do = tl.load(
            DOut_ptr + t_m[:, None] * stride_dot + hq * stride_doh + offs_d[None, :], mask=m_valid[:, None], other=0.0
        )
        lse = tl.load(Lse_ptr + hq * n_tot + t_m, mask=m_valid, other=0.0)
        delta = tl.load(Delta_ptr + hq * n_tot + t_m, mask=m_valid, other=0.0)

        dq_acc = tl.zeros([BLOCK_M, 64], dtype=tl.float32)
        hi_n = tl.minimum((pid_m + 1) * BLOCK_M, seq_len)
        if WINDOW > 0:
            lo_raw = tl.maximum(0, pid_m * BLOCK_M - (WINDOW - 1))
            lo_block = (lo_raw // BLOCK_N) * BLOCK_N
        else:
            lo_block = 0

        for start_n in range(lo_block, hi_n, BLOCK_N):
            offs_n = start_n + tl.arange(0, BLOCK_N)
            n_valid = offs_n < seq_len
            t_n = seq_start + offs_n.to(tl.int64)

            k = tl.load(
                K_ptr + t_n[:, None] * stride_kt + hkv * stride_kh + offs_d[None, :], mask=n_valid[:, None], other=0.0
            )
            v = tl.load(
                V_ptr + t_n[:, None] * stride_vt + hkv * stride_vh + offs_d[None, :], mask=n_valid[:, None], other=0.0
            )

            qk = tl.dot(q, tl.trans(k)) * scale
            mask = (offs_n[None, :] <= offs_m[:, None]) & n_valid[None, :] & m_valid[:, None]
            if WINDOW > 0:
                mask = mask & (offs_n[None, :] >= (offs_m[:, None] - (WINDOW - 1)))
            p = tl.where(mask, tl.exp(qk - lse[:, None]), 0.0)
            dp = tl.dot(do, tl.trans(v))
            ds = p * (dp - delta[:, None])
            dq_acc += tl.dot(ds.to(q.dtype), k)

        dq_acc = dq_acc * scale
        tl.store(
            DQ_ptr + t_m[:, None] * stride_dqt + hq * stride_dqh + offs_d[None, :],
            dq_acc.to(DQ_ptr.dtype.element_ty),
            mask=m_valid[:, None],
        )

    @triton.jit(do_not_specialize=["n_tot"])
    def _varlen_sink_dkdv_bwd_kernel(
        Q_ptr,
        K_ptr,
        V_ptr,
        DOut_ptr,
        Lse_ptr,
        Delta_ptr,
        Cu_ptr,
        DK_ptr,
        DV_ptr,
        stride_qt,
        stride_qh,
        stride_kt,
        stride_kh,
        stride_vt,
        stride_vh,
        stride_dot,
        stride_doh,
        stride_dkt,
        stride_dkh,
        stride_dvt,
        stride_dvh,
        n_tot,
        scale,
        H_KV: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        WINDOW: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        pid_n = tl.program_id(0)
        pid_bkv = tl.program_id(1)
        b = (pid_bkv // H_KV).to(tl.int64)
        hkv = (pid_bkv % H_KV).to(tl.int64)

        seq_start = tl.load(Cu_ptr + b).to(tl.int64)
        seq_end = tl.load(Cu_ptr + b + 1).to(tl.int64)
        seq_len = (seq_end - seq_start).to(tl.int32)
        start_n = pid_n * BLOCK_N
        if start_n >= seq_len:
            return

        offs_n = start_n + tl.arange(0, BLOCK_N)
        offs_d = tl.arange(0, 64)
        n_valid = offs_n < seq_len
        t_n = seq_start + offs_n.to(tl.int64)

        k = tl.load(
            K_ptr + t_n[:, None] * stride_kt + hkv * stride_kh + offs_d[None, :], mask=n_valid[:, None], other=0.0
        )
        v = tl.load(
            V_ptr + t_n[:, None] * stride_vt + hkv * stride_vh + offs_d[None, :], mask=n_valid[:, None], other=0.0
        )

        dk_acc = tl.zeros([BLOCK_N, 64], dtype=tl.float32)
        dv_acc = tl.zeros([BLOCK_N, 64], dtype=tl.float32)
        hi_m = tl.minimum(seq_len, start_n + BLOCK_N + WINDOW - 1) if WINDOW > 0 else seq_len

        for start_m in range(start_n, hi_m, BLOCK_M):
            offs_m = start_m + tl.arange(0, BLOCK_M)
            m_valid = offs_m < seq_len
            t_m = seq_start + offs_m.to(tl.int64)
            mask = (offs_n[None, :] <= offs_m[:, None]) & n_valid[None, :] & m_valid[:, None]
            if WINDOW > 0:
                mask = mask & (offs_n[None, :] >= (offs_m[:, None] - (WINDOW - 1)))

            for g in tl.static_range(GQA_GROUP):
                hq = hkv * GQA_GROUP + g
                q = tl.load(
                    Q_ptr + t_m[:, None] * stride_qt + hq * stride_qh + offs_d[None, :],
                    mask=m_valid[:, None],
                    other=0.0,
                )
                do = tl.load(
                    DOut_ptr + t_m[:, None] * stride_dot + hq * stride_doh + offs_d[None, :],
                    mask=m_valid[:, None],
                    other=0.0,
                )
                lse = tl.load(Lse_ptr + hq * n_tot + t_m, mask=m_valid, other=0.0)
                delta = tl.load(Delta_ptr + hq * n_tot + t_m, mask=m_valid, other=0.0)

                qk = tl.dot(q, tl.trans(k)) * scale
                p = tl.where(mask, tl.exp(qk - lse[:, None]), 0.0)
                dv_acc += tl.dot(tl.trans(p.to(do.dtype)), do)
                dp = tl.dot(do, tl.trans(v))
                ds = p * (dp - delta[:, None])
                dk_acc += tl.dot(tl.trans(ds.to(q.dtype)), q)

        dk_acc = dk_acc * scale
        tl.store(
            DK_ptr + t_n[:, None] * stride_dkt + hkv * stride_dkh + offs_d[None, :],
            dk_acc.to(DK_ptr.dtype.element_ty),
            mask=n_valid[:, None],
        )
        tl.store(
            DV_ptr + t_n[:, None] * stride_dvt + hkv * stride_dvh + offs_d[None, :],
            dv_acc.to(DV_ptr.dtype.element_ty),
            mask=n_valid[:, None],
        )
