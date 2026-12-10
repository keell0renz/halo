"""Certified Cauchy-Schwarz rank-64 SVD ``lm_head`` greedy argmax sniper (100% exact at ``temperature == 0``).

Builds an orthonormal rank-r basis ``B`` and per-row residual norms ``rho_v`` so any vocabulary row satisfying
``s_v + r_h * rho_v <= z_best - 2 * eps_bf16`` is provably pruned before exact candidate GEMM verification."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from halo.env import head_sniper_enabled

_EPS_BF16 = float(2.0**-7)


class CertifiedHeadSniper:
    """Cauchy-Schwarz certified exact argmax accelerator for large-vocabulary ``lm_head`` projections."""

    def __init__(
        self,
        weight: torch.Tensor,
        bias: torch.Tensor | None = None,
        *,
        rank: int = 64,
        seed_topk: int = 32,
        row_chunk: int = 8192,
    ) -> None:
        self._weight = weight
        self._bias = bias
        self._rank = max(1, min(int(rank), int(weight.shape[0]), int(weight.shape[1])))
        self._seed_topk = max(1, min(int(seed_topk), int(weight.shape[0])))
        self._row_chunk = max(256, int(row_chunk))
        self._version_key: tuple[int, int, int, int] = (-1, -1, -1, -1)
        self.basis: torch.Tensor = torch.empty(0)
        self.proj_rows: torch.Tensor = torch.empty(0)
        self.residual_norms: torch.Tensor = torch.empty(0)
        self.rebuild(weight, bias)

    @property
    def rank(self) -> int:
        return self._rank

    def invalidate(self) -> None:
        """Force the SVD basis and residual norms to rebuild on the next :meth:`greedy_argmax` call."""
        self._version_key = (-1, -1, -1, -1)

    @torch.no_grad()
    def rebuild(self, weight: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        """Build orthonormal right-singular basis ``B [D, r]``, projections ``C = W B [V, r]``, and residual norms
        ``rho [V]`` in row chunks without allocating a full ``[V, D]`` fp32 copy."""
        self._weight = weight
        self._bias = bias
        w = weight.detach()
        vocab_n, hidden_d = int(w.shape[0]), int(w.shape[1])
        device = w.device
        r = min(self._rank, vocab_n, hidden_d)

        # Deterministic randomized subspace iteration (2 power steps) over W^T W to find top-r right subspace.
        r_over = min(r + 8, hidden_d, vocab_n)
        gen = torch.Generator(device="cpu").manual_seed(0)
        q = torch.randn((hidden_d, r_over), generator=gen, dtype=torch.float32).to(device)
        q, _ = torch.linalg.qr(q, mode="reduced")
        for _ in range(2):
            acc = torch.zeros((hidden_d, r_over), device=device, dtype=torch.float32)
            for v0 in range(0, vocab_n, self._row_chunk):
                v1 = min(v0 + self._row_chunk, vocab_n)
                wc = w[v0:v1].float()
                acc.add_(wc.t() @ (wc @ q))
            q, _ = torch.linalg.qr(acc, mode="reduced")

        # Exact thin SVD inside the r_over-dimensional subspace to retain the exact top-r directions.
        gram = torch.zeros((r_over, r_over), device=device, dtype=torch.float32)
        for v0 in range(0, vocab_n, self._row_chunk):
            v1 = min(v0 + self._row_chunk, vocab_n)
            proj = w[v0:v1].float() @ q
            gram.add_(proj.t() @ proj)
        _, evecs = torch.linalg.eigh(gram)
        basis = (q @ evecs[:, -r:]).contiguous()  # [D, r], orthonormal columns

        proj_rows = torch.empty((vocab_n, r), device=device, dtype=torch.float32)
        residual_norms = torch.empty((vocab_n,), device=device, dtype=torch.float32)
        basis_t = basis.t()
        for v0 in range(0, vocab_n, self._row_chunk):
            v1 = min(v0 + self._row_chunk, vocab_n)
            wc = w[v0:v1].float()
            c = wc @ basis
            proj_rows[v0:v1] = c
            residual_norms[v0:v1] = (wc - c @ basis_t).norm(dim=-1)

        self.basis = basis
        self.proj_rows = proj_rows
        self.residual_norms = residual_norms
        self._version_key = self._current_key(weight, bias)

    @torch.no_grad()
    def greedy_argmax(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict[str, float]]:
        """Return ``(argmax_ids [*lead], max_logits [*lead], stats)`` provably identical to exact ``lm_head`` argmax."""
        if self._current_key(self._weight, self._bias) != self._version_key:
            self.rebuild(self._weight, self._bias)

        orig_shape = hidden_states.shape[:-1]
        hidden_d = int(hidden_states.shape[-1])
        h_2d = hidden_states.reshape(-1, hidden_d)
        n_rows = int(h_2d.shape[0])
        vocab_n = int(self._weight.shape[0])
        device = h_2d.device

        if n_rows == 0:
            empty_i = torch.empty(orig_shape, device=device, dtype=torch.long)
            empty_f = torch.empty(orig_shape, device=device, dtype=self._weight.dtype)
            return empty_i, empty_f, {"survivor_count": 0.0, "survivor_frac": 0.0}

        h_f = h_2d.float()
        h_par = h_f @ self.basis  # [N, r]
        h_perp = h_f - h_par @ self.basis.t()  # [N, D]
        r_h = h_perp.norm(dim=-1, keepdim=True)  # [N, 1]

        approx = h_par @ self.proj_rows.t()  # [N, V]
        if self._bias is not None:
            approx = approx + self._bias.detach().float().unsqueeze(0)

        # Evaluate exact logits on seed top-K candidates per row to obtain a strong lower bound z_best.
        k_seed = min(self._seed_topk, vocab_n)
        seed_idx = torch.topk(approx, k=k_seed, dim=-1, sorted=False).indices  # [N, k_seed]
        uniq_seeds = torch.unique(seed_idx)
        w_seed = self._weight.detach().index_select(0, uniq_seeds)
        b_seed = None if self._bias is None else self._bias.detach().index_select(0, uniq_seeds)
        z_seed_all = F.linear(h_2d.to(w_seed.dtype), w_seed, b_seed).float()  # [N, U_seed]
        z_best = z_seed_all.max(dim=-1, keepdim=True).values  # [N, 1]

        # Cauchy-Schwarz upper bound with 2 * eps_bf16 safety slack against bf16 GEMM/fp32 rounding.
        upper = approx + (r_h * self.residual_norms.unsqueeze(0)) * (1.0 + 1e-5)
        slack = 2.0 * _EPS_BF16 * z_best.abs().clamp_min(1.0) + 1e-4
        survivor_mask = upper > (z_best - slack)  # [N, V]
        # Ensure seed rows are always included in exact evaluation.
        survivor_mask.scatter_(1, seed_idx, True)

        any_surv = survivor_mask.any(dim=0)  # [V]
        cand_ids = any_surv.nonzero(as_tuple=False).squeeze(1)  # [M_cand]
        m_cand = int(cand_ids.numel())

        if m_cand >= vocab_n:
            exact_full = F.linear(h_2d.to(self._weight.dtype), self._weight.detach(), self._bias)
            best_vals, best_ids = exact_full.max(dim=-1)
        else:
            w_cand = self._weight.detach().index_select(0, cand_ids)
            b_cand = None if self._bias is None else self._bias.detach().index_select(0, cand_ids)
            z_cand = F.linear(h_2d.to(w_cand.dtype), w_cand, b_cand)  # [N, M_cand]
            # Mask out non-surviving rows per sample? Not needed: evaluating extra exact logits only improves accuracy!
            best_vals, rel_idx = z_cand.max(dim=-1)
            best_ids = cand_ids.index_select(0, rel_idx)

        stats = {
            "survivor_count": float(m_cand),
            "survivor_frac": float(m_cand) / float(max(vocab_n, 1)),
            "per_row_survivor_frac": float(survivor_mask.float().mean().item()),
        }
        return best_ids.reshape(orig_shape), best_vals.reshape(orig_shape), stats

    # --- internal ---

    def _current_key(self, weight: torch.Tensor, bias: torch.Tensor | None) -> tuple[int, int, int, int]:
        b_ptr = bias.data_ptr() if bias is not None else 0
        b_ver = bias._version if bias is not None else 0
        return (weight.data_ptr(), weight._version, b_ptr, b_ver)


@torch.no_grad()
def certified_greedy_argmax(
    hidden_states: torch.Tensor,
    lm_head: nn.Linear,
    sniper: CertifiedHeadSniper | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run certified Cauchy-Schwarz greedy argmax when ``HALO_HEAD_SNIPER=1``, else exact ``lm_head`` argmax."""
    if not head_sniper_enabled() or not isinstance(lm_head, nn.Linear):
        logits = lm_head(hidden_states)
        vals, ids = logits.max(dim=-1)
        return ids, vals
    active_sniper = sniper if sniper is not None else CertifiedHeadSniper(lm_head.weight, lm_head.bias)
    ids, vals, _ = active_sniper.greedy_argmax(hidden_states)
    return ids, vals
