"""Deterministic within-rank MoE expert co-activation ordering from router row cosine similarity.

Reorders each EP rank's local frozen expert bank rows and matching router rows identically on load so
co-activated experts sit on adjacent HBM pages and L2 cache lines without altering forward or LoRA outputs."""

from __future__ import annotations

import torch
import torch.nn as nn

from halo.env import moe_local_permute
from halo.kernels.lowp.frozen_bank import FrozenExpertBank


def _has_exact_router_tie(
    w_cpu: torch.Tensor,
    gram: torch.Tensor,
    router_bias: torch.Tensor | None,
    score_bias: torch.Tensor | None,
) -> bool:
    """Return True if any two distinct experts carry identical router rows (and matching biases if present)."""
    n_exp = w_cpu.shape[0]
    rb_cpu = None if router_bias is None else router_bias.detach().float().cpu()
    sb_cpu = None if score_bias is None else score_bias.detach().float().cpu()
    # Only inspect candidate pairs whose cosine similarity is ~1.0 to stay O(E^2) with tiny constant factor.
    pairs = torch.nonzero(torch.triu(gram > 0.999999, diagonal=1), as_tuple=False)
    for pair in pairs.tolist():
        i, j = int(pair[0]), int(pair[1])
        if i >= n_exp or j >= n_exp:
            continue
        if torch.equal(w_cpu[i], w_cpu[j]):
            bias_same = rb_cpu is None or bool(torch.equal(rb_cpu[i], rb_cpu[j]))
            score_same = sb_cpu is None or bool(torch.equal(sb_cpu[i], sb_cpu[j]))
            if bias_same and score_same:
                return True
    return False


def compute_local_expert_permutation(
    router_weight: torch.Tensor,
    *,
    router_bias: torch.Tensor | None = None,
    score_bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Deterministic greedy nearest-neighbor permutation on normalized router rows ``G = W_hat @ W_hat^T``."""
    n_exp = int(router_weight.shape[0])
    identity = torch.arange(n_exp, device=router_weight.device, dtype=torch.long)
    if n_exp <= 2:
        return identity

    w = router_weight.detach().float().cpu()
    if not bool(torch.isfinite(w).all()):
        return identity
    norms = w.norm(dim=-1, keepdim=True)
    if bool((norms <= 0.0).any()):
        return identity

    w_hat = w / norms
    gram = w_hat @ w_hat.T
    if _has_exact_router_tie(w, gram, router_bias, score_bias):
        return identity

    gram.fill_diagonal_(-2.0)
    start = int(gram.sum(dim=-1).argmax().item())
    visited = [False] * n_exp
    order = [start]
    visited[start] = True
    cur = start
    gram_rows = gram.tolist()
    for _ in range(n_exp - 1):
        row = gram_rows[cur]
        best_j = -1
        best_sim = -3.0
        for j in range(n_exp):
            if not visited[j] and row[j] > best_sim:
                best_sim = row[j]
                best_j = j
        order.append(best_j)
        visited[best_j] = True
        cur = best_j

    return torch.tensor(order, device=router_weight.device, dtype=torch.long)


def compute_ep_local_expert_permutation(
    router_weight: torch.Tensor,
    ep_size: int = 1,
    *,
    router_bias: torch.Tensor | None = None,
    score_bias: torch.Tensor | None = None,
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    """Compute a block-diagonal EP permutation ``(full_perm, local_perms)`` keeping every expert on its own rank."""
    total = int(router_weight.shape[0])
    if ep_size < 1 or total % ep_size != 0:
        raise ValueError(f"router_weight rows ({total}) must be divisible by ep_size ({ep_size})")
    local = total // ep_size
    local_perms: list[torch.Tensor] = []
    full_chunks: list[torch.Tensor] = []
    for r in range(ep_size):
        lo, hi = r * local, (r + 1) * local
        rb_slice = None if router_bias is None else router_bias[lo:hi]
        sb_slice = None if score_bias is None else score_bias[lo:hi]
        perm_r = compute_local_expert_permutation(
            router_weight[lo:hi],
            router_bias=rb_slice,
            score_bias=sb_slice,
        )
        local_perms.append(perm_r)
        full_chunks.append(perm_r + lo)
    return torch.cat(full_chunks, dim=0), local_perms


def permute_frozen_bank(bank: FrozenExpertBank, perm: torch.Tensor) -> FrozenExpertBank:
    """Return a contiguous :class:`FrozenExpertBank` with expert axis ``0`` reordered by ``perm``."""
    p = perm.to(device=bank.data.device, dtype=torch.long)
    data = bank.data.index_select(0, p).contiguous()
    scales = bank.scales.index_select(0, p.to(bank.scales.device)).contiguous()
    global_scale = (
        None
        if bank.global_scale is None
        else bank.global_scale.index_select(0, p.to(bank.global_scale.device)).contiguous()
    )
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


@torch.no_grad()
def permute_router_inplace(router: nn.Module, perm: torch.Tensor) -> None:
    """Reorder ``router.weight`` (and optional ``bias`` / ``e_score_correction_bias``) in-place by ``perm``,
    recording ``_expert_perm`` / ``_inv_expert_perm`` and registering a state-dict unpermutation hook."""
    weight = getattr(router, "weight", None)
    if weight is None:
        return
    p_w = perm.to(device=weight.device, dtype=torch.long)
    weight.data.copy_(weight.data.index_select(0, p_w))

    bias = getattr(router, "bias", None)
    if bias is not None and bias.ndim >= 1 and bias.shape[0] == p_w.shape[0]:
        bias.data.copy_(bias.data.index_select(0, p_w.to(bias.device)))

    score_bias = getattr(router, "e_score_correction_bias", None)
    if score_bias is not None and score_bias.ndim >= 1 and score_bias.shape[0] == p_w.shape[0]:
        score_bias.data.copy_(score_bias.data.index_select(0, p_w.to(score_bias.device)))

    inv = torch.empty_like(p_w)
    inv[p_w] = torch.arange(p_w.numel(), device=p_w.device, dtype=torch.long)
    router._expert_perm = p_w
    router._inv_expert_perm = inv
    if not getattr(router, "_expert_perm_state_dict_hooked", False):
        router._register_state_dict_hook(_unpermute_router_state_dict)
        router._expert_perm_state_dict_hooked = True


def permute_ep_frozen_banks(
    router: nn.Module,
    banks: dict[str, FrozenExpertBank],
    *,
    ep_size: int,
    ep_rank: int,
) -> tuple[dict[str, FrozenExpertBank], torch.Tensor | None]:
    """Apply deterministic within-rank co-activation permutation to frozen ``router`` and this rank's frozen ``banks``."""
    if not moe_local_permute():
        return banks, None
    weight = getattr(router, "weight", None)
    if weight is None or weight.ndim != 2 or weight.requires_grad or not banks:
        return banks, None

    full_perm, local_perms = compute_ep_local_expert_permutation(
        weight,
        ep_size=ep_size,
        router_bias=getattr(router, "bias", None),
        score_bias=getattr(router, "e_score_correction_bias", None),
    )
    identity = torch.arange(full_perm.shape[0], device=full_perm.device, dtype=torch.long)
    if torch.equal(full_perm, identity):
        return banks, None

    permute_router_inplace(router, full_perm)
    local_perm = local_perms[ep_rank]
    permuted = {name: permute_frozen_bank(bank, local_perm) for name, bank in banks.items()}
    return permuted, full_perm
