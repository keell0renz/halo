"""Deterministic within-rank local expert co-activation permutation (``0.0`` bit diff on forward & gradients).

Reorders each rank's local experts in greedy cosine-similarity order of normalized router rows so co-activated top-k
experts sit on adjacent HBM pages and L2 cache lines without crossing EP rank or routing-group boundaries."""

from __future__ import annotations

import math

import torch
import torch.nn as nn

from halo.kernels.lowp.frozen_bank import FrozenExpertBank


def compute_local_expert_order(router_weight_local: torch.Tensor) -> torch.Tensor:
    """Deterministic greedy nearest-neighbor order from normalized local router rows ``G = W_hat @ W_hat^T``."""
    e_local = int(router_weight_local.shape[0])
    device = router_weight_local.device
    if e_local <= 2:
        return torch.arange(e_local, device=device, dtype=torch.long)

    w = router_weight_local.detach().float()
    norms = w.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    w_hat = w / norms
    gram = (w_hat @ w_hat.t()).cpu()
    gram.fill_diagonal_(float("-inf"))

    visited = torch.zeros(e_local, dtype=torch.bool)
    order: list[int] = [0]
    visited[0] = True
    cur = 0
    for _ in range(e_local - 1):
        scores = gram[cur].masked_fill(visited, float("-inf"))
        nxt = int(torch.argmax(scores).item())
        order.append(nxt)
        visited[nxt] = True
        cur = nxt
    return torch.tensor(order, device=device, dtype=torch.long)


def inverse_expert_order(perm: torch.Tensor) -> torch.Tensor:
    """Inverse permutation ``inv`` such that ``inv[perm[i]] == i``."""
    inv = torch.empty_like(perm)
    inv[perm] = torch.arange(perm.numel(), device=perm.device, dtype=perm.dtype)
    return inv


def permute_frozen_bank(bank: FrozenExpertBank, perm: torch.Tensor) -> FrozenExpertBank:
    """Return a contiguous :class:`FrozenExpertBank` whose expert axis (dim 0) is reordered by ``perm``."""
    p = perm.to(device=bank.data.device, dtype=torch.long)
    data = bank.data.index_select(0, p).contiguous()
    scales = bank.scales.index_select(0, p).contiguous()
    global_scale = None if bank.global_scale is None else bank.global_scale.index_select(0, p).contiguous()
    return FrozenExpertBank(bank.quant_format, data, scales, global_scale)


def _unpermute_router_state_dict(
    module: nn.Module,
    state_dict: dict[str, torch.Tensor],
    prefix: str,
    _local_metadata: dict[str, object],
) -> dict[str, torch.Tensor]:
    """Restore canonical Hub expert row order on ``state_dict()`` export."""
    inv = getattr(module, "_inv_expert_perm", None)
    if not isinstance(inv, torch.Tensor):
        return state_dict
    n_exp = int(inv.numel())
    for attr in ("weight", "bias", "e_score_correction_bias"):
        key = f"{prefix}{attr}"
        tensor = state_dict.get(key)
        if isinstance(tensor, torch.Tensor) and tensor.ndim >= 1 and tensor.shape[0] == n_exp:
            state_dict[key] = tensor.index_select(0, inv.to(device=tensor.device, dtype=torch.long))
    return state_dict


def permute_router_and_banks(
    router: nn.Module,
    banks: dict[str, FrozenExpertBank],
    *,
    expert_start: int,
    expert_end: int,
    experts_per_rank: int,
    n_group: int = 1,
    bias_owner: nn.Module | None = None,
    bias_attr: str = "e_score_correction_bias",
) -> tuple[dict[str, FrozenExpertBank], torch.Tensor]:
    """Permute every rank's local slice of frozen ``router`` (and optional correction bias) deterministically in place
    and reorder this rank's ``banks`` identically. Returns ``(permuted_banks, local_perm)``."""
    weight = getattr(router, "weight", None)
    if weight is None or weight.dim() != 2 or weight.requires_grad:
        local_n = expert_end - expert_start
        return banks, torch.arange(local_n, device="cpu", dtype=torch.long)

    num_experts = int(weight.shape[0])
    group_size = num_experts // max(int(n_group), 1) if (n_group > 1 and num_experts % n_group == 0) else num_experts
    block_size = math.gcd(experts_per_rank, group_size)
    if block_size <= 2 or num_experts % block_size != 0:
        local_n = expert_end - expert_start
        return banks, torch.arange(local_n, device=weight.device, dtype=torch.long)

    global_perm = torch.empty(num_experts, device=weight.device, dtype=torch.long)
    for b0 in range(0, num_experts, block_size):
        b1 = b0 + block_size
        sub_perm = compute_local_expert_order(weight.data[b0:b1])
        global_perm[b0:b1] = sub_perm + b0

    with torch.no_grad():
        weight.data.copy_(weight.data.index_select(0, global_perm))
        r_bias = getattr(router, "bias", None)
        if isinstance(r_bias, torch.Tensor) and r_bias.dim() == 1 and r_bias.shape[0] == num_experts:
            r_bias.data.copy_(r_bias.data.index_select(0, global_perm.to(r_bias.device)))
        owner = bias_owner if bias_owner is not None else router
        c_bias = getattr(owner, bias_attr, None)
        if isinstance(c_bias, torch.Tensor) and c_bias.dim() == 1 and c_bias.shape[0] == num_experts:
            c_bias.data.copy_(c_bias.data.index_select(0, global_perm.to(c_bias.device)))

    inv_global = inverse_expert_order(global_perm)
    router._expert_perm = global_perm
    router._inv_expert_perm = inv_global
    if not getattr(router, "_expert_perm_state_dict_hooked", False):
        router._register_state_dict_hook(_unpermute_router_state_dict)
        router._expert_perm_state_dict_hooked = True

    local_perm = (global_perm[expert_start:expert_end] - expert_start).contiguous()
    permuted = {name: permute_frozen_bank(bank, local_perm) for name, bank in banks.items()}
    return permuted, local_perm
