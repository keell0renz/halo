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

            k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=offs_n[:, None] < seq_len, other=0.0)
            qk = tl.dot(q, tl.trans(k)) * scale

            mask = (offs_n[None, :] <= offs_m[:, None]) & n_valid[None, :]
            if WINDOW > 0:
                mask = mask & (offs_n[None, :] >= (offs_m[:, None] - (WINDOW - 1)))
            qk = tl.where(mask, qk, -float("inf"))

            m_ij = tl.maximum(m_i, tl.max(qk, axis=1))
            alpha = tl.exp(m_i - m_ij)
            p = tl.where(mask, tl.exp(qk - m_ij[:, None]), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=offs_n[:, None] < seq_len, other=0.0)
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

        q = tl.load(Q_ptr + b * stride_qb + hq * stride_qh + offs_m[:, None] * stride_qm + offs_d[None, :], mask=m_valid[:, None], other=0.0)
        do = tl.load(DOut_ptr + b * stride_ob + offs_m[:, None] * stride_om + hq * stride_oh + offs_d[None, :], mask=m_valid[:, None], other=0.0)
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

            k = tl.load(k_base + offs_n[:, None] * stride_kn + offs_d[None, :], mask=offs_n[:, None] < seq_len, other=0.0)
            v = tl.load(v_base + offs_n[:, None] * stride_vn + offs_d[None, :], mask=offs_n[:, None] < seq_len, other=0.0)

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

        k = tl.load(K_ptr + b * stride_kb + hkv * stride_kh + offs_n[:, None] * stride_kn + offs_d[None, :], mask=n_in_bounds[:, None], other=0.0)
        v = tl.load(V_ptr + b * stride_vb + hkv * stride_vh + offs_n[:, None] * stride_vn + offs_d[None, :], mask=n_in_bounds[:, None], other=0.0)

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
