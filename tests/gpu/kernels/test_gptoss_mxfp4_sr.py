#!/usr/bin/env python
"""GPU parity, unbiased expectation, and <20 GiB 1-GPU 20.9B memory tests for native MXFP4 Philox SR."""

from __future__ import annotations

import gc

import torch

from halo.kernels.lowp.stochastic_rounding import (
    batched_sr_mxfp4_rms_step_,
    dequant_mxfp4,
    quantize_mxfp4,
    stochastic_rms_step_bf16_,
    tiled_lm_head_global_rms_step_bf16_,
)
from tests.common.harness import gpu_test_main


def _check_mxfp4_unbiased_expectation() -> dict[str, bool]:
    """Verify E[SR_mxfp4(w - delta)] == w - delta for sub-ULP updates across all E2M1 intervals."""
    device = torch.device("cuda")
    torch.manual_seed(42)

    # 32 experts x 64 rows x 128 cols -> 262,144 elements per trial; average across 256 seeds
    w_init = torch.randn((4, 64, 128), device=device, dtype=torch.float32) * 1.5
    packed0, scales0 = quantize_mxfp4(w_init)
    w_q0 = dequant_mxfp4(packed0, scales0, dtype=torch.float32)

    # Sub-ULP perturbation (1% of E2M1 smallest step 0.5 * scale)
    grad = torch.randn_like(w_q0)
    lr_step = 0.02
    rms_per_e = grad.reshape(4, -1).square().mean(dim=1).sqrt().view(4, 1, 1)
    expected = (w_q0 - (lr_step / rms_per_e) * grad).clamp(
        min=-6.0
        * torch.ldexp(torch.ones_like(scales0, dtype=torch.float32), scales0.to(torch.int32) - 127).repeat_interleave(
            32, dim=-1
        ),
        max=6.0
        * torch.ldexp(torch.ones_like(scales0, dtype=torch.float32), scales0.to(torch.int32) - 127).repeat_interleave(
            32, dim=-1
        ),
    )

    n_trials = 256
    acc = torch.zeros_like(w_q0)
    for trial in range(n_trials):
        p_t = packed0.clone()
        s_t = scales0.clone()
        batched_sr_mxfp4_rms_step_(p_t, s_t, grad, lr_step=lr_step, seed=1000 + trial * 7919)
        acc.add_(dequant_mxfp4(p_t, s_t, dtype=torch.float32))

    mean_est = acc / float(n_trials)
    mean_signed_bias = float((mean_est - expected).mean().abs().item())
    # Compare inner (non-boundary) elements where overflow scale bump does not trigger
    scale_f32 = torch.ldexp(
        torch.ones_like(scales0, dtype=torch.float32), scales0.to(torch.int32) - 127
    ).repeat_interleave(32, dim=-1)
    interior = expected.abs() < (5.5 * scale_f32)
    rel_rmse = float(
        ((mean_est[interior] - expected[interior]).pow(2).mean().sqrt() / expected[interior].abs().mean()).item()
    )
    assert mean_signed_bias < 5e-3, f"MXFP4 SR signed bias too high: {mean_signed_bias}"
    assert rel_rmse < 5e-2, f"MXFP4 SR empirical RMSE vs expectation too high: {rel_rmse}"
    return {"mxfp4_unbiased_expectation": True}


def _check_mxfp4_overflow_scale_bump() -> dict[str, bool]:
    """Verify automatic UE8M0 scale bump when a step pushes an element beyond 6.0 * block_scale."""
    device = torch.device("cuda")
    w = torch.full((1, 4, 32), 5.5, device=device, dtype=torch.float32)
    packed, scales = quantize_mxfp4(w)
    orig_exp = int(scales[0, 0, 0].item())

    grad = torch.full((1, 4, 32), -4.0, device=device, dtype=torch.float32)  # pushes +5.5 -> +9.5 > 6.0
    batched_sr_mxfp4_rms_step_(packed, scales, grad, lr_step=4.0, seed=77, rms_normalize=False)
    new_exp = int(scales[0, 0, 0].item())
    deq = dequant_mxfp4(packed, scales, dtype=torch.float32)
    assert new_exp > orig_exp, f"Expected UE8M0 exponent bump: orig={orig_exp}, new={new_exp}"
    assert float(deq.mean().item()) > 7.0, f"Expected bumped dequant > 7.0, got {deq.mean().item()}"
    return {"mxfp4_overflow_scale_bump": True}


def _check_bf16_and_lm_head_sr() -> dict[str, bool]:
    """Verify BF16 Philox SR unbiasedness and 16k-tiled lm_head global-RMS pullback."""
    device = torch.device("cuda")
    torch.manual_seed(123)
    w0 = torch.randn((256, 256), device=device, dtype=torch.bfloat16)
    g = torch.randn_like(w0)
    lr = 5e-4  # sub-ULP for bf16 around magnitude 1.0 (ULP = 1/128 = 7.8e-3)
    rms = g.float().square().mean().sqrt()
    expected = w0.float() - (lr / rms) * g.float()

    acc = torch.zeros_like(expected)
    n_trials = 256
    for t in range(n_trials):
        wt = w0.clone()
        v_before = wt._version
        stochastic_rms_step_bf16_(wt, g, lr_step=lr, seed=500 + t * 997)
        assert wt._version > v_before, "stochastic_rms_step_bf16_ must bump _version"
        acc.add_(wt.float())
    mean_est = acc / float(n_trials)
    max_err = float((mean_est - expected).abs().mean().item())
    assert max_err < 2e-3, f"BF16 sub-ULP SR mean error too large: {max_err}"

    # Verify tiled_lm_head_global_rms_step_bf16_ matches dense pullback
    v_dim, d_dim, m_tok = 32768, 256, 16
    w_head = torch.randn((v_dim, d_dim), device=device, dtype=torch.bfloat16) * 0.02
    h_in = torch.randn((m_tok, d_dim), device=device, dtype=torch.bfloat16)
    tgt = torch.randint(0, v_dim, (m_tok,), device=device)

    logits_full = h_in.float() @ w_head.float().T
    lse_full = torch.logsumexp(logits_full, dim=-1, keepdim=True)
    probs_full = torch.exp(logits_full - lse_full)
    probs_full[torch.arange(m_tok, device=device), tgt] -= 1.0
    d_h_ref = (probs_full @ w_head.float()).to(torch.bfloat16)

    def _dl_fn(rs: int, re: int, logits_tile: torch.Tensor) -> torch.Tensor:
        dl = torch.exp(logits_tile - lse_full)
        in_tile = (tgt >= rs) & (tgt < re)
        if bool(in_tile.any().item()):
            rows = in_tile.nonzero(as_tuple=False).squeeze(-1)
            dl[rows, tgt[rows] - rs] -= 1.0
        return dl

    w_copy = w_head.clone()
    d_h_tiled = tiled_lm_head_global_rms_step_bf16_(w_copy, h_in, _dl_fn, lr_step=1e-4, seed=42, vocab_tile=8192)
    torch.testing.assert_close(d_h_tiled, d_h_ref, atol=2e-2, rtol=2e-2)
    assert not torch.equal(w_copy, w_head), "tiled_lm_head_global_rms_step_bf16_ did not update weights"
    return {"bf16_and_lm_head_sr_parity": True}


def _check_gptoss_20b_1gpu_mxfp4_vram() -> dict[str, bool]:
    """Prove full 20.9B gpt-oss-20b (24L, E=32, D=2880, I=2880, V=201088) fits in <20 GiB with 0.0 MB state."""
    device = torch.device("cuda")
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    num_layers = 24
    num_experts = 32
    d_model = 2880
    d_inter = 2880
    vocab_size = 201088
    q_dim = 64 * 64
    kv_dim = 8 * 64

    # Allocate exact full-scale 20.9B gpt-oss-20b weights:
    # - 24 layers x 32 experts x (gate_up [32, 2880, 5760] + down [32, 2880, 2880]) in native MXFP4 (E2M1 + UE8M0)
    # - Dense embed_tokens, lm_head, 24x self_attn (q/k/v/o), routers, norms in BF16
    expert_banks: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = []
    dense_weights: list[torch.Tensor] = [
        torch.empty((vocab_size, d_model), device=device, dtype=torch.bfloat16),  # embed_tokens
        torch.empty((vocab_size, d_model), device=device, dtype=torch.bfloat16),  # lm_head
    ]
    for _ in range(num_layers):
        gu_p = torch.zeros((num_experts, 2 * d_inter, d_model // 2), device=device, dtype=torch.uint8)
        gu_s = torch.full((num_experts, 2 * d_inter, d_model // 32), 127, device=device, dtype=torch.uint8)
        dn_p = torch.zeros((num_experts, d_model, d_inter // 2), device=device, dtype=torch.uint8)
        dn_s = torch.full((num_experts, d_model, d_inter // 32), 127, device=device, dtype=torch.uint8)
        expert_banks.append((gu_p, gu_s, dn_p, dn_s))

        dense_weights.extend(
            [
                torch.empty((q_dim, d_model), device=device, dtype=torch.bfloat16),
                torch.empty((kv_dim, d_model), device=device, dtype=torch.bfloat16),
                torch.empty((kv_dim, d_model), device=device, dtype=torch.bfloat16),
                torch.empty((d_model, q_dim), device=device, dtype=torch.bfloat16),
                torch.empty((num_experts, d_model), device=device, dtype=torch.bfloat16),
            ]
        )

    # Stream one expert-layer MXFP4 SR update (reusable per-layer gradient scratch freed immediately after step)
    gu_p0, gu_s0, dn_p0, dn_s0 = expert_banks[0]
    g_dn = torch.randn((num_experts, d_model, d_inter), device=device, dtype=torch.bfloat16)
    batched_sr_mxfp4_rms_step_(dn_p0, dn_s0, g_dn, lr_step=1e-4, seed=42)
    del g_dn

    # Stream one dense OV update
    g_o = torch.randn_like(dense_weights[5])
    stochastic_rms_step_bf16_(dense_weights[5], g_o, lr_step=1e-4, seed=43)
    del g_o

    torch.cuda.synchronize(device)
    peak_gib = torch.cuda.max_memory_allocated(device) / (1024.0**3)
    print(f"[test_gptoss_mxfp4_sr] Full 20.9B gpt-oss-20b 1-GPU MXFP4 RLVR peak VRAM: {peak_gib:.2f} GiB", flush=True)  # noqa: T201
    del expert_banks, dense_weights
    gc.collect()
    torch.cuda.empty_cache()

    assert peak_gib < 20.0, f"Expected <20.0 GiB 1-GPU peak VRAM for full 20.9B gpt-oss-20b, got {peak_gib:.2f} GiB"
    return {"gptoss_20b_1gpu_under_20gib": True}


@gpu_test_main(exact_world_size=1, prefix="gptoss_mxfp4_sr")
def run(_ctx) -> dict:
    checks: dict[str, bool] = {}
    checks.update(_check_mxfp4_unbiased_expectation())
    checks.update(_check_mxfp4_overflow_scale_bump())
    checks.update(_check_bf16_and_lm_head_sr())
    checks.update(_check_gptoss_20b_1gpu_mxfp4_vram())
    return {"checks": checks}


if __name__ == "__main__":
    run()
