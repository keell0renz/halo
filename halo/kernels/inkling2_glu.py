"""Fused Triton forward and backward kernels for Inkling 2's softcapped SwiGLU activation."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.autograd import Function

from halo.env import inkling2_fused_glu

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
    return _Inkling2SoftcappedSwiGLUFn.apply(gate, up, float(gate_softcap), float(up_softcap))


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
