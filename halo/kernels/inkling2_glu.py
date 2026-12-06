"""Fused Triton forward and backward kernels for Inkling 2's softcapped SwiGLU activation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Function

from halo.env import inkling2_fused_glu
from halo.kernels.fused_glu import GluCombine

try:
    import triton
    import triton.language as tl

    HAS_TRITON = True
except ImportError:
    triton: Any = None
    tl: Any = None
    HAS_TRITON = False

_warmed_glu_dtypes: set[tuple[int, torch.dtype]] = set()


def inkling2_softcapped_swiglu(
    gate: torch.Tensor,  # [..., M]
    up: torch.Tensor,  # [..., M]
    gate_softcap: float,
    up_softcap: float,
) -> torch.Tensor:
    """Compute ``softcap(gate, c_g) * sigmoid(gate) * softcap(up, c_u)`` without materializing FP32 intermediates."""
    if not inkling2_fused_glu():
        return _eager_softcapped_swiglu(gate, up, gate_softcap, up_softcap)
    if HAS_TRITON and gate.is_cuda and gate_softcap > 0.0 and up_softcap > 0.0:
        return GluCombine.softcapped_swiglu(gate_softcap, up_softcap)(gate, up)
    return _Inkling2SoftcappedSwiGLUFn.apply(gate, up, float(gate_softcap), float(up_softcap))


def inkling2_softcapped_linear_ce(
    hidden_states: torch.Tensor,  # [B, L, D]
    lm_head: nn.Linear,
    labels: torch.Tensor,  # [B, L]
    softcap: float | None,
    *,
    num_items_in_batch: torch.Tensor | int | None = None,
    ignore_index: int = -100,
    shift_labels: torch.Tensor | None = None,
    chunk_tokens: int = 1024,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Masked, chunked ``ForCausalLMLoss(softcap(lm_head(hidden).float()), labels)`` returning ``(loss, token_accuracy)``."""
    if shift_labels is None:
        padded = F.pad(labels, (0, 1), value=ignore_index)
        shift_labels = padded[..., 1:].contiguous()
    flat_targets = shift_labels.reshape(-1).to(hidden_states.device)
    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    valid_idx = torch.nonzero(flat_targets != ignore_index, as_tuple=False).squeeze(-1)
    if valid_idx.numel() == 0:
        zero = (flat_hidden.sum() * 0.0).float()
        return zero, torch.zeros((), device=hidden_states.device, dtype=torch.float32)

    h_valid = flat_hidden.index_select(0, valid_idx)
    t_valid = flat_targets.index_select(0, valid_idx)
    cap_val = float(softcap) if softcap is not None and softcap > 0.0 else 0.0
    nll_sum, correct_sum = _Inkling2SoftcappedLinearCESumFn.apply(
        h_valid, lm_head.weight, lm_head.bias, t_valid, cap_val, int(chunk_tokens)
    )
    if num_items_in_batch is not None:
        denom = (
            num_items_in_batch.to(nll_sum.device) if torch.is_tensor(num_items_in_batch) else float(num_items_in_batch)
        )
        loss = nll_sum / denom
    else:
        loss = nll_sum / float(valid_idx.numel())
    token_acc = correct_sum.float() / float(valid_idx.numel())
    return loss, token_acc


def warm_inkling2_glu_kernels(model: nn.Module, *, dtype: torch.dtype) -> None:
    """Pre-compile the fused softcapped SwiGLU forward and backward Triton kernels at model load."""
    if not (HAS_TRITON and torch.cuda.is_available() and inkling2_fused_glu()):
        return
    model_type = getattr(getattr(model, "config", None), "model_type", "") or ""
    if "inkling2" not in model_type:
        return
    dev_idx = torch.cuda.current_device()
    key = (dev_idx, dtype)
    if key in _warmed_glu_dtypes:
        return
    _warmed_glu_dtypes.add(key)
    device = torch.device("cuda", dev_idx)
    g = torch.zeros((16, 128), device=device, dtype=dtype, requires_grad=True)
    u = torch.zeros((16, 128), device=device, dtype=dtype, requires_grad=True)
    out = _Inkling2SoftcappedSwiGLUFn.apply(g, u, 4.0, 25.0)
    out.sum().backward()


# --- internal ---


def _eager_softcapped_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    gate_softcap: float,
    up_softcap: float,
) -> torch.Tensor:
    in_dtype = gate.dtype
    gf = gate.float()
    uf = up.float()
    g_cap = torch.tanh(gf / gate_softcap) * gate_softcap if gate_softcap > 0.0 else gf
    u_cap = torch.tanh(uf / up_softcap) * up_softcap if up_softcap > 0.0 else uf
    return (g_cap * torch.sigmoid(gf) * u_cap).to(in_dtype)


if HAS_TRITON:

    @triton.jit
    def _softcapped_swiglu_fwd_kernel(
        Gate_ptr,
        Up_ptr,
        Out_ptr,
        gate_cap,
        inv_gate_cap,
        up_cap,
        inv_up_cap,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements

        g = tl.load(Gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(Up_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        # tanh(x) == 2 * sigmoid(2x) - 1 (overflow-safe across all inputs and architectures)
        th_g = 2.0 * tl.sigmoid(2.0 * g * inv_gate_cap) - 1.0
        g_cap = gate_cap * th_g
        sig_g = tl.sigmoid(g)

        th_u = 2.0 * tl.sigmoid(2.0 * u * inv_up_cap) - 1.0
        u_cap = up_cap * th_u

        out = g_cap * sig_g * u_cap
        tl.store(Out_ptr + offs, out.to(Out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _softcapped_swiglu_bwd_kernel(
        Gate_ptr,
        Up_ptr,
        DOut_ptr,
        DGate_ptr,
        DUp_ptr,
        gate_cap,
        inv_gate_cap,
        up_cap,
        inv_up_cap,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements

        g = tl.load(Gate_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(Up_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        dout = tl.load(DOut_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        th_g = 2.0 * tl.sigmoid(2.0 * g * inv_gate_cap) - 1.0
        g_cap = gate_cap * th_g
        dg_cap = 1.0 - th_g * th_g

        sig_g = tl.sigmoid(g)
        dsig_g = sig_g * (1.0 - sig_g)
        fg = g_cap * sig_g
        dfg = dg_cap * sig_g + g_cap * dsig_g

        th_u = 2.0 * tl.sigmoid(2.0 * u * inv_up_cap) - 1.0
        u_cap = up_cap * th_u
        du_cap = 1.0 - th_u * th_u

        dgate = dout * u_cap * dfg
        dup = dout * fg * du_cap

        tl.store(DGate_ptr + offs, dgate.to(DGate_ptr.dtype.element_ty), mask=mask)
        tl.store(DUp_ptr + offs, dup.to(DUp_ptr.dtype.element_ty), mask=mask)


class _Inkling2SoftcappedSwiGLUFn(Function):
    @staticmethod
    def forward(ctx: Any, gate: torch.Tensor, up: torch.Tensor, gate_cap: float, up_cap: float) -> torch.Tensor:
        g_c = gate.contiguous()
        u_c = up.contiguous()
        ctx.save_for_backward(g_c, u_c)
        ctx.gate_cap = gate_cap
        ctx.up_cap = up_cap

        if HAS_TRITON and g_c.is_cuda and gate_cap > 0.0 and up_cap > 0.0:
            out = torch.empty_like(g_c)
            n_el = g_c.numel()
            block = 1024
            _softcapped_swiglu_fwd_kernel[(triton.cdiv(n_el, block),)](
                g_c,
                u_c,
                out,
                gate_cap,
                1.0 / gate_cap,
                up_cap,
                1.0 / up_cap,
                n_el,
                BLOCK=block,
            )
            return out

        return _eager_softcapped_swiglu(g_c, u_c, gate_cap, up_cap)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor | None, ...]:
        g_c, u_c = ctx.saved_tensors
        gate_cap = ctx.gate_cap
        up_cap = ctx.up_cap
        do_c = grad_out.contiguous()

        if HAS_TRITON and g_c.is_cuda and gate_cap > 0.0 and up_cap > 0.0:
            dgate = torch.empty_like(g_c)
            dup = torch.empty_like(u_c)
            n_el = g_c.numel()
            block = 1024
            _softcapped_swiglu_bwd_kernel[(triton.cdiv(n_el, block),)](
                g_c,
                u_c,
                do_c,
                dgate,
                dup,
                gate_cap,
                1.0 / gate_cap,
                up_cap,
                1.0 / up_cap,
                n_el,
                BLOCK=block,
            )
            return dgate, dup, None, None

        gf = g_c.float()
        uf = u_c.float()
        dof = do_c.float()
        th_g = torch.tanh(gf / gate_cap) if gate_cap > 0.0 else torch.zeros_like(gf)
        g_cap = th_g * gate_cap if gate_cap > 0.0 else gf
        dg_cap = (1.0 - th_g * th_g) if gate_cap > 0.0 else torch.ones_like(gf)
        sig_g = torch.sigmoid(gf)
        fg = g_cap * sig_g
        dfg = dg_cap * sig_g + g_cap * sig_g * (1.0 - sig_g)

        th_u = torch.tanh(uf / up_cap) if up_cap > 0.0 else torch.zeros_like(uf)
        u_cap = th_u * up_cap if up_cap > 0.0 else uf
        du_cap = (1.0 - th_u * th_u) if up_cap > 0.0 else torch.ones_like(uf)

        dgate = (dof * u_cap * dfg).to(g_c.dtype)
        dup = (dof * fg * du_cap).to(u_c.dtype)
        return dgate, dup, None, None


class _Inkling2SoftcappedLinearCESumFn(Function):
    @staticmethod
    def forward(
        ctx: Any,
        h_valid: torch.Tensor,  # [M, D]
        weight: torch.Tensor,  # [V, D]
        bias: torch.Tensor | None,
        t_valid: torch.Tensor,  # [M]
        softcap: float,
        chunk_tokens: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        ctx.save_for_backward(h_valid, weight, bias, t_valid)
        ctx.softcap = softcap
        ctx.chunk_tokens = chunk_tokens
        ctx.mark_non_differentiable(t_valid)

        n_tok = h_valid.shape[0]
        nll_sum = torch.zeros((), device=h_valid.device, dtype=torch.float32)
        correct_sum = torch.zeros((), device=h_valid.device, dtype=torch.int64)
        for start in range(0, n_tok, chunk_tokens):
            end = min(start + chunk_tokens, n_tok)
            h_c = h_valid[start:end].to(weight.dtype)
            t_c = t_valid[start:end]
            raw = F.linear(h_c, weight, bias).float()
            capped = torch.tanh(raw / softcap) * softcap if softcap > 0.0 else raw
            nll_sum = nll_sum + F.cross_entropy(capped, t_c, reduction="sum")
            correct_sum = correct_sum + (capped.argmax(dim=-1) == t_c).sum()
        ctx.mark_non_differentiable(correct_sum)
        return nll_sum, correct_sum

    @staticmethod
    def backward(
        ctx: Any, grad_nll_sum: torch.Tensor, _grad_correct: torch.Tensor | None
    ) -> tuple[torch.Tensor | None, ...]:
        h_valid, weight, bias, t_valid = ctx.saved_tensors
        softcap: float = ctx.softcap
        chunk_tokens: int = ctx.chunk_tokens
        needs_h, needs_w, needs_b = ctx.needs_input_grad[0], ctx.needs_input_grad[1], ctx.needs_input_grad[2]

        d_h = torch.empty_like(h_valid) if needs_h else None
        d_w_f32 = torch.zeros_like(weight, dtype=torch.float32) if needs_w else None
        d_b_f32 = torch.zeros_like(bias, dtype=torch.float32) if (needs_b and bias is not None) else None
        scale = grad_nll_sum.float()

        n_tok = h_valid.shape[0]
        for start in range(0, n_tok, chunk_tokens):
            end = min(start + chunk_tokens, n_tok)
            h_c = h_valid[start:end]
            t_c = t_valid[start:end]
            raw = F.linear(h_c.to(weight.dtype), weight, bias).float()
            if softcap > 0.0:
                th = torch.tanh(raw / softcap)
                capped = th * softcap
                d_cap = 1.0 - th * th
            else:
                capped = raw
                d_cap = None
            probs = F.softmax(capped, dim=-1)
            probs.scatter_add_(
                1,
                t_c.unsqueeze(1),
                torch.full((end - start, 1), -1.0, device=probs.device, dtype=torch.float32),
            )
            probs.mul_(scale)
            if d_cap is not None:
                probs.mul_(d_cap)
            if d_h is not None:
                d_h[start:end] = (probs.to(weight.dtype) @ weight).to(h_valid.dtype)
            if d_w_f32 is not None:
                d_w_f32.add_(probs.T @ h_c.float())
            if d_b_f32 is not None:
                d_b_f32.add_(probs.sum(dim=0))

        d_w = None if d_w_f32 is None else d_w_f32.to(weight.dtype)
        d_b = None if (d_b_f32 is None or bias is None) else d_b_f32.to(bias.dtype)
        return d_h, d_w, d_b, None, None, None
