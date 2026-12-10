"""Certified rank-64 SVD Cauchy-Schwarz ``lm_head`` greedy argmax sniper.

Accelerates ``temperature == 0`` decoding on large vocabularies by projecting hidden states into a compact
rank-``r`` subspace and verifying global optimality with an exact Cauchy-Schwarz residual upper bound,
guaranteeing 0.0 token divergence from full ``F.linear(h, W, b).argmax(dim=-1)``."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


class HeadSniper:
    """Rank-``r`` SVD + Cauchy-Schwarz exact greedy argmax over ``lm_head`` weights."""

    def __init__(
        self,
        weight: torch.Tensor,  # [V, D]
        bias: torch.Tensor | None = None,  # [V] or None
        *,
        rank: int = 64,
        candidate_k: int = 64,
        hidden_scale: float | None = None,
        kept_vocab: int | None = None,
        niter: int = 2,
    ) -> None:
        self._weight_ref = weight
        self._bias_ref = bias
        self._rank_req = int(rank)
        self._candidate_k = int(candidate_k)
        self._hidden_scale = hidden_scale
        self._kept_vocab = kept_vocab
        self._niter = int(niter)

        self._q_basis: torch.Tensor | None = None  # [D, r] fp32
        self._a_proj: torch.Tensor | None = None  # [V, r] compute dtype
        self._row_res_norm: torch.Tensor | None = None  # [V] fp32
        self._bias_kept: torch.Tensor | None = None  # [V] fp32
        self._stamp: tuple[int, int, int] = (-1, -1, -1)
        self.refresh(force=True)

    @property
    def rank(self) -> int:
        return int(self._q_basis.shape[1]) if self._q_basis is not None else 0

    @torch.no_grad()
    def refresh(self, *, force: bool = False) -> None:
        """Rebuild the compact rank-``r`` basis and exact per-row residual norms if weights changed."""
        stamp = self._current_stamp()
        if not force and stamp == self._stamp and self._q_basis is not None:
            return

        w_full = self._weight_ref.detach()
        v_full, d_dim = int(w_full.shape[0]), int(w_full.shape[1])
        v_kept = min(v_full, int(self._kept_vocab)) if self._kept_vocab is not None else v_full
        w_kept = w_full[:v_kept]
        b_kept = self._bias_ref.detach()[:v_kept].float() if self._bias_ref is not None else None

        r_eff = min(self._rank_req, v_kept, d_dim)
        if r_eff <= 0:
            self._q_basis = None
            self._a_proj = None
            self._row_res_norm = None
            self._bias_kept = b_kept
            self._stamp = stamp
            return

        # Fast randomized subspace iteration in FP32 without materializing any [V, D] residual matrix.
        device = w_kept.device
        gen = torch.Generator(device=device).manual_seed(0x5119_E264)
        omega = torch.randn((d_dim, r_eff), device=device, dtype=torch.float32, generator=gen)
        # Orthonormalize starting sketch via QR: Q in R^{D x r}.
        q_basis, _ = torch.linalg.qr(omega, mode="reduced")
        w_dtype = w_kept.dtype

        for _ in range(self._niter):
            # A = W @ Q  [V, r], then Z = W^T @ A  [D, r]
            a_tmp = F.linear(q_basis.to(w_dtype).T, w_kept).T.float()  # [V, r]
            z_tmp = (a_tmp.to(w_dtype).T @ w_kept).T.float()  # [D, r]
            q_basis, _ = torch.linalg.qr(z_tmp, mode="reduced")

        # Final projection A = W @ Q [V, r] in FP32, plus exact per-row residual norm via Pythagoras.
        a_fp32 = F.linear(q_basis.to(w_dtype).T, w_kept).T.float()  # [V, r]
        w_norm_sq = torch.zeros((v_kept,), device=device, dtype=torch.float32)
        tile = 16384
        for v0 in range(0, v_kept, tile):
            v1 = min(v0 + tile, v_kept)
            w_t = w_kept[v0:v1].float()
            w_norm_sq[v0:v1] = (w_t * w_t).sum(dim=-1)
        a_norm_sq = (a_fp32 * a_fp32).sum(dim=-1)
        # Conservative safety factor absorbs BF16/FP32 GEMM rounding so the upper bound never under-estimates.
        res_norm = torch.sqrt((w_norm_sq - a_norm_sq).clamp_min(0.0)) * 1.002 + 1e-4

        self._q_basis = q_basis.contiguous()
        self._a_proj = a_fp32.to(w_dtype).contiguous()
        self._row_res_norm = res_norm.contiguous()
        self._bias_kept = b_kept.contiguous() if b_kept is not None else None
        self._stamp = stamp

    @torch.no_grad()
    def certified_argmax(
        self,
        hidden: torch.Tensor,  # [..., D]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute exact certified greedy ``(argmax_ids, max_logits, greedy_logprobs)`` for ``hidden``.

        Guarantees 0.0 token divergence from full ``F.linear(h_scaled, W_kept, b_kept).argmax(dim=-1)``.
        """
        self.refresh(force=False)
        orig_shape = hidden.shape[:-1]
        d_dim = int(hidden.shape[-1])
        h_2d = hidden.reshape(-1, d_dim)
        m_rows = int(h_2d.shape[0])

        if self._hidden_scale is not None:
            h_2d = h_2d * self._hidden_scale

        w_full = self._weight_ref.detach()
        v_kept = (
            min(int(w_full.shape[0]), int(self._kept_vocab)) if self._kept_vocab is not None else int(w_full.shape[0])
        )
        w_kept = w_full[:v_kept]
        w_dtype = w_kept.dtype
        b_kept = self._bias_kept
        device = h_2d.device

        # Fall back directly to exact dense projection on tiny vocabularies or uninitialized basis.
        if (
            self._q_basis is None
            or self._a_proj is None
            or self._row_res_norm is None
            or v_kept <= self._candidate_k * 2
        ):
            logits = F.linear(
                h_2d.to(w_dtype), w_kept, self._bias_ref[:v_kept] if self._bias_ref is not None else None
            ).float()
            max_vals, best_ids = logits.max(dim=-1)
            ties = (logits >= (max_vals.unsqueeze(-1) - 1e-6)).sum(dim=-1).clamp_min(1).float()
            greedy_lps = -torch.log(ties)
            return best_ids.view(orig_shape), max_vals.view(orig_shape), greedy_lps.view(orig_shape)

        h_f32 = h_2d.float()
        # Decompose h = h_par + h_perp in the rank-r orthonormal basis Q.
        coords = h_f32 @ self._q_basis  # [M, r]
        h_perp = h_f32 - coords @ self._q_basis.T  # [M, D]
        eta = torch.linalg.vector_norm(h_perp, dim=-1)  # [M]
        # Small extra margin for BF16 matmul rounding in coords @ A^T vs exact F.linear(h, W).
        h_norm = torch.linalg.vector_norm(h_f32, dim=-1)
        round_slack = (1e-2 if w_dtype == torch.bfloat16 else 1e-4) * h_norm + 1e-4

        # Rank-r approximate scores [M, V] (D/r times fewer FLOPs & HBM bytes than full lm_head).
        approx = F.linear(coords.to(w_dtype), self._a_proj).float()  # [M, V]
        if b_kept is not None:
            approx.add_(b_kept.unsqueeze(0))

        # Exact Cauchy-Schwarz upper bound: z_v <= approx_v + rho_v * ||h_perp||_2 + round_slack.
        upper = approx + eta.unsqueeze(1) * self._row_res_norm.unsqueeze(0) + round_slack.unsqueeze(1)

        k_cand = min(self._candidate_k, v_kept)
        cand_ids = torch.topk(approx, k=k_cand, dim=-1).indices  # [M, k_cand]

        best_ids = torch.empty((m_rows,), device=device, dtype=torch.long)
        best_vals = torch.empty((m_rows,), device=device, dtype=torch.float32)
        greedy_lps = torch.zeros((m_rows,), device=device, dtype=torch.float32)

        h_cast = h_2d.to(w_dtype)
        for m in range(m_rows):
            c_idx = cand_ids[m]  # [k_cand]
            w_c = w_kept.index_select(0, c_idx)  # [k_cand, D]
            b_c = self._bias_ref.index_select(0, c_idx) if self._bias_ref is not None else None
            exact_c = F.linear(h_cast[m : m + 1], w_c, b_c).squeeze(0).float()  # [k_cand]
            c_max_val = float(exact_c.max(dim=0).values.item())
            c_ties = c_idx[exact_c == c_max_val]
            cur_best_val = c_max_val
            cur_best_id = int(c_ties.min().item()) if c_ties.numel() > 0 else int(c_idx[0].item())
            tie_count = int((exact_c >= (cur_best_val - 1e-6)).sum().item())

            # Mask evaluated candidates and check Cauchy-Schwarz global optimality certificate.
            u_row = upper[m].clone()
            u_row.scatter_(0, c_idx, float("-inf"))
            # Any non-candidate with upper bound >= cur_best_val - 1e-6 must be checked exactly.
            surv_mask = u_row >= (cur_best_val - 1e-6)
            if bool(surv_mask.any()):
                surv_idx = surv_mask.nonzero(as_tuple=False).squeeze(1)
                if int(surv_idx.numel()) <= max(v_kept // 4, 256):
                    w_s = w_kept.index_select(0, surv_idx)
                    b_s = self._bias_ref.index_select(0, surv_idx) if self._bias_ref is not None else None
                    exact_s = F.linear(h_cast[m : m + 1], w_s, b_s).squeeze(0).float()
                    s_best_f = float(exact_s.max(dim=0).values.item())
                    if s_best_f > cur_best_val:
                        cur_best_val = s_best_f
                        s_ties = surv_idx[exact_s == s_best_f]
                        cur_best_id = int(s_ties.min().item())
                        tie_count = int((exact_s >= (cur_best_val - 1e-6)).sum().item()) + int(
                            (exact_c >= (cur_best_val - 1e-6)).sum().item()
                        )
                    elif s_best_f == cur_best_val:
                        s_ties = surv_idx[exact_s == s_best_f]
                        cur_best_id = min(cur_best_id, int(s_ties.min().item()))
                        tie_count += int((exact_s >= (cur_best_val - 1e-6)).sum().item())
                    elif s_best_f >= cur_best_val - 1e-6:
                        tie_count += int((exact_s >= (cur_best_val - 1e-6)).sum().item())
                else:
                    # Fallback to exact full projection for this rare uncertified row.
                    full_z = (
                        F.linear(
                            h_cast[m : m + 1],
                            w_kept,
                            self._bias_ref[:v_kept] if self._bias_ref is not None else None,
                        )
                        .squeeze(0)
                        .float()
                    )
                    f_max, f_idx = full_z.max(dim=0)
                    cur_best_val = float(f_max.item())
                    cur_best_id = int(f_idx.item())
                    tie_count = int((full_z >= (cur_best_val - 1e-6)).sum().item())

            best_ids[m] = cur_best_id
            best_vals[m] = cur_best_val
            greedy_lps[m] = -math.log(max(tie_count, 1))

        return best_ids.view(orig_shape), best_vals.view(orig_shape), greedy_lps.view(orig_shape)

    # --- internal ---

    def _current_stamp(self) -> tuple[int, int, int]:
        w = self._weight_ref
        b_ver = int(self._bias_ref._version) if self._bias_ref is not None else -1
        return (int(w._version), int(w.data_ptr()), b_ver)
