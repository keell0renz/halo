#!/usr/bin/env python
"""Wave 0 CPU and 2-rank Gloo verification for multi-arch NVFP4 grouped GEMM, per-row left-compacted speculative
lookup (greedy + Leviathan T>0), local expert co-activation permutation (T3), certified Cauchy-Schwarz head sniper
(T4), and FSDP2 DTensor UniversalSFTEngine Regime A."""

from __future__ import annotations

import copy
import importlib
import json
import os
import socket
import subprocess
import sys
import time
import types
from pathlib import Path
from unittest.mock import patch

import datasets
import pyarrow as pa
import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from transformers import Qwen3Config, Qwen3ForCausalLM
from trl.trainer.utils import selective_log_softmax

from halo.env import auto_liger_backbone, env_pinned
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.head_sniper import CertifiedHeadSniper, certified_greedy_argmax
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lowp import dequant_triton
from halo.kernels.lowp import muse_spark_w4a16 as w4_mod
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, warm_fused_lowp_grouped_mm_kernels
from halo.model_loading.parallel import loader as loader_mod
from halo.models.moe.expert_order import (
    compute_local_expert_order,
    inverse_expert_order,
    permute_router_and_banks,
)
from halo.trainers.grpo.in_engine import universal_ov_grpo as grpo_mod
from halo.trainers.grpo.in_engine.muse_spark_rollout import MuseSparkGenerator
from halo.trainers.grpo.in_engine.universal_generator import (
    AdaptiveDraftController,
    UniversalInEngineGenerator,
    can_use_static_flash_kv,
    filtered_sampling_probs_1d,
    verify_speculative_batch,
)
from halo.trainers.grpo.in_engine.universal_ov_grpo import UniversalOVGRPOEngine
from halo.trainers.sft_in_engine import UniversalSFTEngine


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _build_tiny_hybrid_qwen3(seed: int = 123, *, tie_word_embeddings: bool = False) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        use_sliding_window=True,
        sliding_window=12,
        layer_types=["sliding_attention", "full_attention"],
        tie_word_embeddings=tie_word_embeddings,
        attn_implementation="eager",
    )
    return Qwen3ForCausalLM(cfg).float()


def _random_nvfp4_bank(experts: int, n: int, k: int, *, groups: int = 1, seed: int = 0) -> FrozenExpertBank:
    gen = torch.Generator().manual_seed(seed)
    data = torch.randint(0, 256, (experts, n, k // 2), dtype=torch.uint8, generator=gen)
    scales = (torch.rand((experts, n, k // 16), generator=gen) * 3.5 + 0.25).to(torch.float8_e4m3fn)
    gshape = (experts,) if groups == 1 else (experts, groups)
    gscale = (torch.rand(gshape, generator=gen) * 2.0 + 0.5) / (448.0 * 6.0)
    return FrozenExpertBank("nvfp4", data, scales, gscale)


# --- Deliverable 1: Multi-arch Persistent Tensor-Core NVFP4/MXFP8 Grouped GEMM ---


def _simulate_tiled_nvfp4_grouped_mm(
    mat_a: torch.Tensor,
    grad_out: torch.Tensor,
    bank: FrozenExpertBank,
    offs: torch.Tensor,
    *,
    block_n: int = 64,
    block_k: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact tiled mirror of ``_nvfp4_grouped_mm_fwd_kernel`` and ``_nvfp4_grouped_mm_bwd_dx_kernel`` indexing,
    ``[E, G]`` ``rows_per_scale`` lookup, nibble decode, E4M3 scale, and bf16 dot."""
    e2m1_lut = torch.tensor(
        [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0], dtype=torch.float32
    )
    num_experts, n_cols = bank.num_experts, bank.out_features
    k_dim = bank.in_features
    assert bank.global_scale is not None
    num_groups = bank.global_scale.shape[1] if bank.global_scale.dim() == 2 else 1
    rows_per_scale = n_cols // num_groups
    g_flat = bank.global_scale.float().contiguous().reshape(-1)

    y_out = torch.empty((mat_a.shape[0], n_cols), dtype=mat_a.dtype)
    dx_out = torch.empty((grad_out.shape[0], k_dim), dtype=grad_out.dtype)

    for e in range(num_experts):
        start_m = 0 if e == 0 else int(offs[e - 1].item())
        end_m = int(offs[e].item())
        if end_m <= start_m:
            continue
        a_e = mat_a[start_m:end_m]
        dy_e = grad_out[start_m:end_m]
        # Forward tile loop over N and K:
        for n0 in range(0, n_cols, block_n):
            n1 = min(n0 + block_n, n_cols)
            offs_n = torch.arange(n0, n1, dtype=torch.long)
            g_scale = g_flat[e * num_groups + (offs_n // rows_per_scale)]  # [tile_n]
            acc = torch.zeros((end_m - start_m, n1 - n0), dtype=torch.float32)
            for k0 in range(0, k_dim, block_k):
                packed = bank.data[e, n0:n1, k0 // 2 : (k0 + block_k) // 2].long()
                lo = e2m1_lut[packed & 0x0F]
                hi = e2m1_lut[packed >> 4]
                elems = torch.stack([lo, hi], dim=-1).reshape(n1 - n0, block_k // 16, 16)
                sc = bank.scales[e, n0:n1, k0 // 16 : (k0 + block_k) // 16].float() * g_scale[:, None]
                b_nk = (elems * sc[:, :, None]).reshape(n1 - n0, block_k).to(torch.bfloat16)
                acc = acc + (a_e[:, k0 : k0 + block_k].float() @ b_nk.float().t())
            y_out[start_m:end_m, n0:n1] = acc.to(mat_a.dtype)

        # Backward dX tile loop over K_out and N_red (coalesced along K, zero transpose):
        for k0 in range(0, k_dim, block_k):
            acc_dx = torch.zeros((end_m - start_m, block_k), dtype=torch.float32)
            for n0 in range(0, n_cols, block_n):
                n1 = min(n0 + block_n, n_cols)
                offs_n = torch.arange(n0, n1, dtype=torch.long)
                g_scale = g_flat[e * num_groups + (offs_n // rows_per_scale)]
                packed = bank.data[e, n0:n1, k0 // 2 : (k0 + block_k) // 2].long()
                lo = e2m1_lut[packed & 0x0F]
                hi = e2m1_lut[packed >> 4]
                elems = torch.stack([lo, hi], dim=-1).reshape(n1 - n0, block_k // 16, 16)
                sc = bank.scales[e, n0:n1, k0 // 16 : (k0 + block_k) // 16].float() * g_scale[:, None]
                b_nk = (elems * sc[:, :, None]).reshape(n1 - n0, block_k).to(torch.bfloat16)
                acc_dx = acc_dx + (dy_e[:, n0:n1].float() @ b_nk.float())
            dx_out[start_m:end_m, k0 : k0 + block_k] = acc_dx.to(grad_out.dtype)
    return y_out, dx_out


def test_nvfp4_grouped_mm_fwd_and_bwd_math_equivalence_e1_and_e2():
    """Verify [E, 2] (gate_up_proj, including uneven N=96 straddling rows_per_scale=48 & empty expert) and [E]
    (down_proj) persistent grouped GEMM math matches dequantize_linear + F.grouped_mm / grouped_mm_grads."""
    torch.manual_seed(42)
    cases = [
        ("nvfp4_e2_uneven_empty", _random_nvfp4_bank(3, 96, 128, groups=2, seed=7), (5, 0, 14)),
        ("nvfp4_e2_even", _random_nvfp4_bank(3, 128, 128, groups=2, seed=8), (8, 3, 11)),
        ("nvfp4_e1_even", _random_nvfp4_bank(3, 64, 128, groups=1, seed=9), (7, 4, 9)),
    ]
    for name, bank, rows in cases:
        x = torch.randn((sum(rows), bank.in_features), dtype=torch.bfloat16)
        dy = torch.randn((sum(rows), bank.out_features), dtype=torch.bfloat16)
        offs = torch.tensor(rows, dtype=torch.int32).cumsum(0).to(torch.int32)
        w_ref = bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2)

        y_tiled, dx_tiled = _simulate_tiled_nvfp4_grouped_mm(x, dy, bank, offs)
        y_ref = F.grouped_mm(x, w_ref, offs=offs)
        dx_ref, _ = grouped_mm_grads(None, w_ref, dy, offs, needs_a=True, needs_b=False)

        assert (y_tiled.float() - y_ref.float()).abs().max().item() < 2e-2, f"{name} fwd mismatch"
        assert (dx_tiled.float() - dx_ref.float()).abs().max().item() < 2e-2, f"{name} bwd mismatch"

    # Also execute the real Triton kernels via TRITON_INTERPRET=1 whenever real Triton is installed (Linux CI).
    if hasattr(dequant_triton._nvfp4_grouped_mm_fwd_kernel, "run"):
        script = """
import os
os.environ["TRITON_INTERPRET"] = "1"
import torch, torch.nn.functional as F
from halo.kernels.grouped_mm import grouped_mm_grads
from halo.kernels.lowp.dequant_triton import fused_lowp_grouped_mm_bwd_dx, fused_lowp_grouped_mm_fwd
from halo.kernels.lowp.frozen_bank import FrozenExpertBank

gen = torch.Generator().manual_seed(7)
data1 = torch.randint(0, 256, (3, 96, 64), dtype=torch.uint8, generator=gen)
sc1 = (torch.rand((3, 96, 8), generator=gen) * 3.0 + 0.25).to(torch.float8_e4m3fn)
gs1 = (torch.rand((3, 2), generator=gen) * 2.0 + 0.5) / 2688.0
bank = FrozenExpertBank("nvfp4", data1, sc1, gs1)
x = torch.randn((19, 128), dtype=torch.bfloat16)
dy = torch.randn((19, 96), dtype=torch.bfloat16)
offs = torch.tensor([5, 5, 19], dtype=torch.int32)
w_ref = bank.dequantize_linear().to(torch.bfloat16).transpose(1, 2)
y = fused_lowp_grouped_mm_fwd(x, bank.data, bank.scales, bank.global_scale, "nvfp4", offs)
dx = fused_lowp_grouped_mm_bwd_dx(dy, bank.data, bank.scales, bank.global_scale, "nvfp4", offs)
assert (y.float() - F.grouped_mm(x, w_ref, offs=offs).float()).abs().max().item() < 5e-2
dx_ref, _ = grouped_mm_grads(None, w_ref, dy, offs, needs_a=True, needs_b=False)
assert (dx.float() - dx_ref.float()).abs().max().item() < 5e-2
print("TRITON_LOWP_OK")
"""
        repo_root = Path(__file__).resolve().parents[3]
        env = {**os.environ, "TRITON_INTERPRET": "1", "PYTHONPATH": str(repo_root)}
        proc = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, env=env, timeout=120)
        assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
        assert "TRITON_LOWP_OK" in proc.stdout


def test_supports_fused_lowp_grouped_mm_gates_sm90_sm100_sm120():
    class _FakeCudaTensor:
        is_cuda = True
        device = torch.device("cuda", 0)

    fake = _FakeCudaTensor()
    with patch("torch.cuda.is_available", return_value=True):
        for cap, expected in [((8, 0), False), ((8, 9), False), ((9, 0), True), ((10, 0), True), ((12, 0), True)]:
            with patch("torch.cuda.get_device_capability", return_value=cap):
                assert dequant_triton.supports_fused_lowp_grouped_mm(fake, 4096, 8192) is expected
                assert dequant_triton.supports_fused_lowp_grouped_mm(fake, 32, 8192) is False

    # Warm helper is a clean no-op on CPU banks.
    bank = _random_nvfp4_bank(2, 64, 128, groups=2)
    warm_fused_lowp_grouped_mm_kernels([bank])


# --- Deliverable 2: Per-Row Ragged Speculative Lookup + Left-Compaction + Leviathan T>0 + Adaptive K ---


@pytest.mark.parametrize("gen_cls", [MuseSparkGenerator, UniversalInEngineGenerator], ids=["muse_spark", "universal"])
def test_per_row_ragged_spec_greedy_bit_exact_with_swa_and_full_cache(gen_cls):
    """B=8 heterogeneous prompt lengths, mixed firing/non-firing rows (never .all()!), mixed per-row acceptance
    counts (0..4), early EOS on a subset of rows, crossing sliding_window=12 -> 0.0000 greedy bit diff & logprobs."""
    model = _build_tiny_hybrid_qwen3(seed=321)
    gen = gen_cls(model, pad_token_id=0, num_draft_tokens=8)

    prompts = [
        [1, 2, 3, 4, 5, 6],
        [7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        [3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16],
        [20, 21, 22, 23, 24, 25, 26, 27],
        [30, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 41],
        [42, 43, 44, 45, 46, 47, 48],
        [50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64],
        [70, 71, 72, 73, 74, 75, 76, 77, 78],
    ]
    max_new = 16
    out_ref = gen.generate(prompts, max_new_tokens=max_new, temperature=0.0, seed=11, use_spec_lookup=False)
    c_ref = out_ref["completion_ids"]
    # Pick one token from row 1's reference completion as an early EOS stop id to test mixed finished/active rows!
    eos_id = c_ref[1][5]
    out_ref_eos = gen.generate(
        prompts, max_new_tokens=max_new, temperature=0.0, eos_token_ids=eos_id, seed=11, use_spec_lookup=False
    )
    c_ref_eos = out_ref_eos["completion_ids"]

    call_count = [0]

    def _ragged_lookup(history_buf: torch.Tensor, seq_lens: torch.Tensor, *, num_draft: int, min_match: int = 5):
        del min_match
        ci = call_count[0]
        call_count[0] += 1
        bsz = history_buf.shape[0]
        draft = torch.zeros((bsz, num_draft), device=history_buf.device, dtype=torch.long)
        fired = torch.zeros((bsz,), device=history_buf.device, dtype=torch.bool)
        # Strictly partial batch firing (never all 8 rows!) with wildly different accept lengths per row:
        # row 0: full match (num_draft), row 2: 2 matches, row 5: 0 matches, row 6: 1 match; others DO NOT FIRE!
        plans = (
            {0: num_draft, 2: min(2, num_draft), 5: 0, 6: min(1, num_draft)}
            if ci % 2 == 0
            else {1: min(3, num_draft), 3: num_draft, 7: 0}
        )
        for b, n_match in plans.items():
            emitted = int(seq_lens[b].item()) - len(prompts[b])
            rem_true = c_ref_eos[b][emitted:]
            if not rem_true:
                continue
            cand = []
            for j in range(num_draft):
                if j < n_match and j < len(rem_true):
                    cand.append(rem_true[j])
                else:
                    wrong = ((rem_true[j] if j < len(rem_true) else 17) + 13) % 96
                    cand.append(wrong)
            draft[b] = torch.tensor(cand, device=history_buf.device, dtype=torch.long)
            fired[b] = True
        return draft, fired

    patch_target = (
        "halo.trainers.grpo.in_engine.muse_spark_rollout.prompt_lookup_draft_batch"
        if gen_cls is MuseSparkGenerator
        else "halo.trainers.grpo.in_engine.universal_generator.prompt_lookup_draft_batch"
    )
    with patch(patch_target, side_effect=_ragged_lookup):
        out_spec = gen.generate(
            prompts, max_new_tokens=max_new, temperature=0.0, eos_token_ids=eos_id, seed=11, use_spec_lookup=True
        )

    assert out_spec["completion_ids"] == c_ref_eos
    assert gen.last_spec_stats["verify_calls"] >= 2
    assert gen.last_spec_stats["draft_accepted"] >= 4
    for b in range(len(prompts)):
        for lp_ref, lp_spec in zip(out_ref_eos["logprobs"][b], out_spec["logprobs"][b], strict=True):
            assert abs(lp_ref - lp_spec) < 1e-4, f"Row {b} logprob drift: {lp_ref} vs {lp_spec}"


def test_leviathan_rejection_sampling_unbiased_distribution_and_logprobs():
    """Verify exact Leviathan et al. deterministic-draft rejection sampling matches target distribution (TV < 0.015)
    and emits exact policy logprobs across T=1.0 and filtered top-p/top-k/min-p/repetition_penalty."""
    vocab = 12
    logits_row = torch.tensor([2.1, 1.4, 0.9, 0.4, 0.1, -0.3, -0.8, -1.2, -1.7, -2.1, -2.5, -3.0], dtype=torch.float32)
    history = [0, 3, 5]
    temperature = 1.0
    top_p = 0.92
    top_k = 8
    min_p = 0.01
    rep_pen = 1.15

    target_probs = filtered_sampling_probs_1d(
        logits_row,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        min_p=min_p,
        repetition_penalty=rep_pen,
        history_seq=history,
    )
    exact_policy_lps = F.log_softmax(logits_row / temperature, dim=-1)

    for draft_tok in (0, 2, 5, 11):
        trials = 12000
        counts = torch.zeros(vocab, dtype=torch.float64)
        rng = torch.Generator().manual_seed(100 + draft_tok)
        v_logits = logits_row.view(1, 1, vocab).expand(trials, 2, vocab).contiguous()
        draft_t = torch.full((trials, 1), draft_tok, dtype=torch.long)
        comp_tokens = [[] for _ in range(trials)]
        comp_logps = [[] for _ in range(trials)]
        hist_seqs = [list(history) for _ in range(trials)]
        hist_buf = torch.zeros((trials, 8), dtype=torch.long)
        seq_lens = torch.zeros((trials,), dtype=torch.long)
        verify_speculative_batch(
            v_logits=v_logits,
            draft_toks=draft_t,
            fired_cpu=[True] * trials,
            finished=[False] * trials,
            comp_tokens=comp_tokens,
            comp_logps=comp_logps,
            history_seqs=hist_seqs,
            history_buf=hist_buf,
            seq_lens=seq_lens,
            seq_lens_cpu=[0] * trials,
            stop_set=set(),
            max_new_tokens=1,
            pad_token_id=0,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            min_p=min_p,
            repetition_penalty=rep_pen,
            rng=rng,
        )
        for b in range(trials):
            tok = comp_tokens[b][0]
            lp = comp_logps[b][0]
            counts[tok] += 1.0
            assert abs(lp - float(exact_policy_lps[tok].item())) < 1e-5
        emp_probs = (counts / trials).float()
        tv = float(0.5 * (emp_probs - target_probs).abs().sum().item())
        assert tv < 0.015, f"Draft tok {draft_tok}: TV distance {tv:.4f} >= 0.015"


def test_adaptive_draft_controller_escalation_and_cooldown():
    ctrl = AdaptiveDraftController(max_k=16)
    assert ctrl.next_k(32) == 4
    ctrl.observe(4, 4)
    assert ctrl.next_k(32) == 8
    ctrl.observe(8, 8)
    assert ctrl.next_k(32) == 16
    ctrl.observe(16, 16)
    assert ctrl.next_k(32) == 16
    ctrl.observe(16, 0)
    assert ctrl.next_k(32) == 8
    ctrl.observe(8, 0)
    assert [ctrl.next_k(32) for _ in range(4)] == [0, 0, 0, 0]
    assert ctrl.next_k(32) == 4


# --- Deliverable 3A & 3B: T3 Local Expert Permutation & T4 Certified Head Sniper ---


def test_local_expert_order_zero_bit_diff_forward_and_gradients():
    """Verify deterministic within-rank permutation stays strictly within rank & group slices, runs fast, and
    achieves 0.000000 bit-identical forward output, router grad, expert LoRA grad, and expert-path dX."""
    torch.manual_seed(99)
    e_total, e_local, h_dim, inter_dim, top_k = 16, 8, 64, 32, 4

    big_w = torch.randn(64, 4096, dtype=torch.bfloat16)
    t0 = time.perf_counter()
    big_perm = compute_local_expert_order(big_w)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 50.0
    assert sorted(big_perm.tolist()) == list(range(64))

    router_ref = nn.Linear(h_dim, e_total, bias=False)
    router_ref.e_score_correction_bias = nn.Parameter(torch.randn(e_total) * 0.1, requires_grad=False)
    full_gu = _random_nvfp4_bank(e_total, 2 * inter_dim, h_dim, groups=2, seed=1)
    full_dn = _random_nvfp4_bank(e_total, h_dim, inter_dim, groups=1, seed=2)
    lora_a_ref = nn.Parameter(torch.randn(e_total, h_dim, 4) * 0.05)
    lora_b_ref = nn.Parameter(torch.randn(e_total, 4, 2 * inter_dim) * 0.05)

    router_perm = copy.deepcopy(router_ref)
    banks_r0 = {
        "gate_up_proj": FrozenExpertBank(
            "nvfp4",
            full_gu.data[:e_local].clone(),
            full_gu.scales[:e_local].clone(),
            full_gu.global_scale[:e_local].clone(),
        ),
        "down_proj": FrozenExpertBank(
            "nvfp4",
            full_dn.data[:e_local].clone(),
            full_dn.scales[:e_local].clone(),
            full_dn.global_scale[:e_local].clone(),
        ),
    }
    banks_r1 = {
        "gate_up_proj": FrozenExpertBank(
            "nvfp4",
            full_gu.data[e_local:].clone(),
            full_gu.scales[e_local:].clone(),
            full_gu.global_scale[e_local:].clone(),
        ),
        "down_proj": FrozenExpertBank(
            "nvfp4",
            full_dn.data[e_local:].clone(),
            full_dn.scales[e_local:].clone(),
            full_dn.global_scale[e_local:].clone(),
        ),
    }
    router_perm_r1 = copy.deepcopy(router_ref)
    p_banks_r0, perm0 = permute_router_and_banks(
        router_perm, banks_r0, expert_start=0, expert_end=e_local, experts_per_rank=e_local
    )
    p_banks_r1, perm1 = permute_router_and_banks(
        router_perm_r1, banks_r1, expert_start=e_local, expert_end=e_total, experts_per_rank=e_local
    )
    assert torch.equal(router_perm.weight, router_perm_r1.weight)
    assert torch.equal(router_perm.e_score_correction_bias, router_perm_r1.e_score_correction_bias)
    assert sorted(perm0.tolist()) == list(range(e_local))
    assert sorted(perm1.tolist()) == list(range(e_local))
    assert perm0.tolist() != list(range(e_local))

    global_perm = torch.cat([perm0, perm1 + e_local])
    lora_a_perm = nn.Parameter(lora_a_ref.detach().index_select(0, global_perm).clone())
    lora_b_perm = nn.Parameter(lora_b_ref.detach().index_select(0, global_perm).clone())

    w_gu_ref = full_gu.dequantize_linear().float()
    w_dn_ref = full_dn.dequantize_linear().float()
    w_gu_perm = torch.cat(
        [p_banks_r0["gate_up_proj"].dequantize_linear(), p_banks_r1["gate_up_proj"].dequantize_linear()], dim=0
    ).float()
    w_dn_perm = torch.cat(
        [p_banks_r0["down_proj"].dequantize_linear(), p_banks_r1["down_proj"].dequantize_linear()], dim=0
    ).float()

    def _run_moe(
        x_in: torch.Tensor,
        router: nn.Linear,
        w_gu: torch.Tensor,
        w_dn: torch.Tensor,
        la: torch.Tensor,
        lb: torch.Tensor,
        *,
        detach_router_input: bool,
    ) -> torch.Tensor:
        r_in = x_in.detach() if detach_router_input else x_in
        logits = F.linear(r_in, router.weight)
        scores = torch.sigmoid(logits)
        _, idx = torch.topk(scores + router.e_score_correction_bias, k=top_k, dim=-1, sorted=True)
        w = scores.gather(-1, idx)
        w = w / (w.sum(dim=-1, keepdim=True) + 1e-15)
        out = torch.zeros_like(x_in)
        for t in range(x_in.shape[0]):
            for k_i in range(top_k):
                e_id = int(idx[t, k_i].item())
                xt = x_in[t : t + 1]
                gu = F.linear(xt, w_gu[e_id]) + (xt @ la[e_id]) @ lb[e_id]
                g, u = gu.chunk(2, dim=-1)
                dn = F.linear(F.silu(g) * u, w_dn[e_id])
                out[t] = out[t] + w[t, k_i] * dn[0]
        return out

    x0 = torch.randn(10, h_dim, requires_grad=True)
    x1 = x0.detach().clone().requires_grad_(True)
    y_ref = _run_moe(x0, router_ref, w_gu_ref, w_dn_ref, lora_a_ref, lora_b_ref, detach_router_input=True)
    y_perm = _run_moe(x1, router_perm, w_gu_perm, w_dn_perm, lora_a_perm, lora_b_perm, detach_router_input=True)
    assert float((y_ref - y_perm).abs().max().item()) == 0.0

    cot = torch.randn_like(y_ref)
    y_ref.backward(cot)
    y_perm.backward(cot)
    inv0 = inverse_expert_order(perm0)
    inv1 = inverse_expert_order(perm1)
    inv_global = torch.cat([inv0, inv1 + e_local])
    assert float((x0.grad - x1.grad).abs().max().item()) == 0.0
    assert (
        float((router_perm.weight.grad.index_select(0, inv_global) - router_ref.weight.grad).abs().max().item()) == 0.0
    )
    assert float((lora_a_perm.grad.index_select(0, inv_global) - lora_a_ref.grad).abs().max().item()) == 0.0
    assert float((lora_b_perm.grad.index_select(0, inv_global) - lora_b_ref.grad).abs().max().item()) == 0.0


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
def test_certified_head_sniper_exact_argmax_and_pruning(dtype):
    """Cauchy-Schwarz rank-64 SVD sniper must match full lm_head argmax 100.000% (including near-ties & weight
    updates) while pruning >95% of the vocabulary per query on structured embeddings."""
    torch.manual_seed(77)
    vocab, dim, rank = 4096, 256, 64
    u = torch.randn(vocab, rank)
    v = torch.randn(rank, dim) / (rank**0.5)
    w = (u @ v + 0.03 * torch.randn(vocab, dim)).to(dtype)
    b = (torch.randn(vocab) * 0.1).to(dtype)
    lm_head = nn.Linear(dim, vocab, bias=True).to(dtype)
    lm_head.weight.data.copy_(w)
    lm_head.bias.data.copy_(b)

    sniper = CertifiedHeadSniper(lm_head.weight, lm_head.bias, rank=rank, seed_topk=32)

    h_nat = (torch.randn(48, rank) @ v + 0.01 * torch.randn(48, dim)).to(dtype)
    h_tie = ((w[10].float() + w[2048].float()) * 0.5).unsqueeze(0).to(dtype)
    h_rand = torch.randn(15, dim, dtype=dtype)
    h_all = torch.cat([h_nat, h_tie, h_rand], dim=0)

    exact_logits = lm_head(h_all)
    exact_ids = exact_logits.argmax(dim=-1)

    single_id, _, stats_one = sniper.greedy_argmax(h_nat[:1])
    assert torch.equal(single_id, exact_ids[:1])
    assert stats_one["survivor_frac"] < 0.05, f"Expected >95% single-query pruning, got {stats_one}"

    sniper_ids, _, stats_nat = sniper.greedy_argmax(h_nat)
    assert torch.equal(sniper_ids, exact_ids[:48])
    assert stats_nat["per_row_survivor_frac"] < 0.05, f"Expected >95% per-row pruning, got {stats_nat}"

    all_ids, _, _ = sniper.greedy_argmax(h_all)
    assert torch.equal(all_ids, exact_ids)

    with torch.no_grad():
        lm_head.weight[3333] = h_all[0].to(dtype) * 5.0
    updated_exact = lm_head(h_all[:4]).argmax(dim=-1)
    updated_sniper, _ = certified_greedy_argmax(h_all[:4], lm_head, sniper=sniper)
    assert torch.equal(updated_sniper, updated_exact)

    # Direct .data mutation works cleanly via explicit invalidate().
    with torch.no_grad():
        lm_head.weight.data[777] = h_all[1].to(dtype) * 8.0
    sniper.invalidate()
    updated_exact2 = lm_head(h_all[:4]).argmax(dim=-1)
    updated_sniper2, _ = certified_greedy_argmax(h_all[:4], lm_head, sniper=sniper)
    assert torch.equal(updated_sniper2, updated_exact2)


# --- Deliverable 3C: 2-Rank Gloo FSDP2 (fully_shard) UniversalSFTEngine Regime A ---


def _fsdp2_sft_worker(
    rank: int, world_size: int, port: int, tmp_dir: str, reshard_after_forward: bool, tie_word_embeddings: bool
) -> None:
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    try:
        model_ref = _build_tiny_hybrid_qwen3(seed=2026, tie_word_embeddings=tie_word_embeddings)
        model_eng = copy.deepcopy(model_ref)

        mesh = init_device_mesh("cpu", (world_size,))

        def _wrap_fsdp2(m: Qwen3ForCausalLM) -> None:
            for layer in m.model.layers:
                fully_shard(layer, mesh=mesh, reshard_after_forward=reshard_after_forward)
            ignored = {m.model.embed_tokens.weight} if tie_word_embeddings else set()
            fully_shard(
                m.model,
                mesh=mesh,
                reshard_after_forward=reshard_after_forward,
                **({"ignored_params": ignored} if ignored else {}),
            )
            fully_shard(m, mesh=mesh, reshard_after_forward=reshard_after_forward)

        _wrap_fsdp2(model_ref)
        _wrap_fsdp2(model_eng)

        torch.manual_seed(500 + rank)
        input_ids = torch.randint(0, 96, (2, 10), dtype=torch.long)
        labels = input_ids.clone()
        labels[:, :3] = LABEL_IGNORE_INDEX

        ref_out = model_ref(input_ids=input_ids, labels=labels)
        ref_out.loss.backward()

        engine = UniversalSFTEngine(model_eng, vocab_tile=32, force_zero_state=False)
        assert engine._has_dtensor, "Expected FSDP2 DTensor parameters"
        eng_out = engine.run_microbatch(inputs={"input_ids": input_ids, "labels": labels})

        loss_diff = float((eng_out["loss"] - ref_out.loss.detach()).abs().item())
        max_grad_diff = 0.0
        checked = 0
        for (name, p_ref), (_, p_eng) in zip(model_ref.named_parameters(), model_eng.named_parameters(), strict=True):
            if p_ref.grad is not None:
                assert p_eng.grad is not None, f"rank {rank}: missing grad on {name}"
                g_ref = p_ref.grad.full_tensor() if hasattr(p_ref.grad, "full_tensor") else p_ref.grad
                g_eng = p_eng.grad.full_tensor() if hasattr(p_eng.grad, "full_tensor") else p_eng.grad
                diff = float((g_eng - g_ref).abs().max().item())
                max_grad_diff = max(max_grad_diff, diff)
                assert diff < 1e-5, f"rank {rank} {name}: grad diff {diff}"
                checked += 1

        Path(tmp_dir, f"rank{rank}.json").write_text(
            json.dumps({"loss_diff": loss_diff, "max_grad_diff": max_grad_diff, "checked": checked})
        )
        dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("reshard_after_forward", [True, False], ids=["zero3", "zero2"])
@pytest.mark.parametrize("tie_word_embeddings", [False, True], ids=["untied", "tied"])
def test_fsdp2_gloo_universal_sft_engine_regime_a_exact(tmp_path, reshard_after_forward, tie_word_embeddings):
    """2-rank Gloo FSDP2 (fully_shard) UniversalSFTEngine Regime A matches stock F.cross_entropy (< 1e-5)."""
    port = _find_free_port()
    mp.spawn(
        _fsdp2_sft_worker,
        args=(2, port, str(tmp_path), reshard_after_forward, tie_word_embeddings),
        nprocs=2,
        join=True,
    )
    for rank in range(2):
        rec = json.loads((tmp_path / f"rank{rank}.json").read_text())
        assert rec["loss_diff"] < 1e-5, rec
        assert rec["max_grad_diff"] < 1e-5, rec
        assert rec["checked"] > 10, rec


# --- Live Silicon Hole #1 & Hole #2 Regression Tests ---


class _FakeEncoding:
    def __init__(self, ids: list[int]) -> None:
        self.ids = list(ids)


class _FakeBackend:
    """Deterministic word-hash tokenizer backend mirroring Rust tokenizers truncation/padding state."""

    def __init__(self) -> None:
        self._trunc_max_len: int | None = None
        self._pad_len: int | None = None

    def enable_truncation(self, max_length: int, **_kwargs) -> None:
        self._trunc_max_len = int(max_length)

    def no_truncation(self) -> None:
        self._trunc_max_len = None

    def enable_padding(self, length: int | None = None, **_kwargs) -> None:
        self._pad_len = length

    def no_padding(self) -> None:
        self._pad_len = None

    def encode_text(self, text: str) -> list[int]:
        return [10 + (sum(ord(ch) for ch in tok) % 900) for tok in text.split()] or [11]

    def encode_batch_fast(self, texts: list[str], *, add_special_tokens: bool = False) -> list[_FakeEncoding]:
        del add_special_tokens
        out: list[_FakeEncoding] = []
        for t in texts:
            ids = self.encode_text(t)
            if self._trunc_max_len is not None:
                ids = ids[: self._trunc_max_len]
            if self._pad_len is not None and len(ids) < self._pad_len:
                ids = ids + [0] * (self._pad_len - len(ids))
            out.append(_FakeEncoding(ids))
        return out


class _FakeTokenizer:
    eos_token_id = 2

    def __init__(self, backend: _FakeBackend) -> None:
        self._tokenizer = backend
        self.backend_tokenizer = backend

    def __call__(
        self, text: str, *, add_special_tokens: bool = False, truncation: bool = False, max_length: int | None = None
    ):
        del add_special_tokens
        if truncation and max_length is not None:
            self._tokenizer.enable_truncation(max_length=max_length)
        else:
            self._tokenizer.no_truncation()
        ids = self._tokenizer.encode_batch_fast([text])[0].ids
        return {"input_ids": ids, "attention_mask": [1] * len(ids)}


class _FakeAkArray:
    def __init__(self, data: list) -> None:
        self._data = data

    def tolist(self) -> list:
        return list(self._data)


class _FakeAkModule:
    def from_arrow(self, arr):
        return _FakeAkArray(arr.to_pylist())

    def drop_none(self, ak_arr: _FakeAkArray) -> _FakeAkArray:
        return _FakeAkArray([x for x in ak_arr._data if x is not None])

    def to_arrow(self, ak_arr: _FakeAkArray, *, list_to32: bool = False, extensionarray: bool = False):
        del list_to32, extensionarray
        return pa.array(ak_arr._data, type=pa.list_(pa.int32()))


def _stub_optional_s3_modules() -> None:
    """Stub optional cloud S3 deps absent from the local Mac dev venv so pure-Arrow preprocessing tests run."""
    mods = (
        "s3fs",
        "boto3",
        "boto3.s3",
        "boto3.s3.transfer",
        "botocore",
        "botocore.config",
        "botocore.configprovider",
        "botocore.exceptions",
        "botocore.session",
    )
    for mod_name in mods:
        if mod_name in sys.modules:
            continue
        try:
            importlib.import_module(mod_name)
        except ImportError:
            stub = types.ModuleType(mod_name)
            if mod_name in ("boto3", "boto3.s3", "botocore"):
                stub.__path__ = []  # type: ignore[attr-defined]
            elif mod_name == "boto3.s3.transfer":
                stub.TransferConfig = object  # type: ignore[attr-defined]
            elif mod_name == "botocore.config":
                stub.Config = object  # type: ignore[attr-defined]
            elif mod_name == "botocore.configprovider":
                stub.ConfigChainFactory = object  # type: ignore[attr-defined]
            elif mod_name == "botocore.exceptions":
                stub.ClientError = Exception  # type: ignore[attr-defined]
                stub.NoCredentialsError = Exception  # type: ignore[attr-defined]
            elif mod_name == "botocore.session":
                stub.Session = object  # type: ignore[attr-defined]
            sys.modules[mod_name] = stub
    if hasattr(sys.modules.get("botocore"), "__path__") and not hasattr(sys.modules["botocore"], "session"):
        sys.modules["botocore"].session = sys.modules["botocore.session"]  # type: ignore[attr-defined]


@pytest.mark.parametrize("arrow_type_name", ["string", "large_string"])
def test_hole1_gigatoken_ak_array_bug_rejected_and_fast_text_pack_bit_exact(arrow_type_name):
    """Reproduce Qwen3 gigatoken ak.Array container-repr bug (4 tokens/doc), verify find_verified_gigatoken detects
    accepts_ak_array=False and switches cleanly to list[str] (or fallback), and verify _tokenize_raw_text_fast +
    _pack_in_memory matches stock build_text_row_processor + _pack_bfd bit-for-bit on string & large_string."""
    _stub_optional_s3_modules()
    fast_text_pack = importlib.import_module("halo.data.preprocessed.fast_text_pack")
    tokenization = importlib.import_module("halo.data.preprocessed.tokenization")
    metadata_mod = importlib.import_module("halo.data.preprocessed.metadata")
    coordinated_map_mod = importlib.import_module("halo.data.pipeline.coordinated_map")
    text_rows_mod = importlib.import_module("halo.data.pipeline.text_rows")
    trl_data_utils = importlib.import_module("trl.data_utils")
    PreprocessingConfig = metadata_mod.PreprocessingConfig
    _pack_bfd = trl_data_utils._pack_bfd
    _pack_in_memory = coordinated_map_mod._pack_in_memory
    build_text_row_processor = text_rows_mod.build_text_row_processor

    backend = _FakeBackend()
    tok = _FakeTokenizer(backend)
    fake_ak = _FakeAkModule()

    class _GoodAkGigatoken:
        """Handles both ak.Array and list[str] identically to HF backend."""

        class Tokenizer:
            def __init__(self, _hf_tok) -> None:
                pass

            def encode_batch(self, batch, *, parallel: bool = False) -> _FakeAkArray:
                del parallel
                items = batch._data if isinstance(batch, _FakeAkArray) else batch
                return _FakeAkArray([backend.encode_text(t) for t in items])

    class _BrokenAkGigatoken:
        """Simulates Qwen3 gigatoken: parses ak.Array repr into 4 garbage tokens, but encodes list[str] accurately."""

        class Tokenizer:
            def __init__(self, _hf_tok) -> None:
                pass

            def encode_batch(self, batch, *, parallel: bool = False) -> _FakeAkArray:
                del parallel
                if isinstance(batch, _FakeAkArray):
                    return _FakeAkArray([[99, 98, 97, 96] for _ in batch._data])
                return _FakeAkArray([backend.encode_text(t) for t in batch])

    class _TotallyBrokenGigatoken:
        class Tokenizer:
            def __init__(self, _hf_tok) -> None:
                pass

            def encode_batch(self, batch, *, parallel: bool = False) -> _FakeAkArray:
                del parallel
                n = len(batch._data) if isinstance(batch, _FakeAkArray) else len(batch)
                return _FakeAkArray([[1, 2, 3] for _ in range(n)])

    docs = [
        f"alpha beta gamma delta epsilon zeta {i} " * (3 + (i % 7)) if i % 9 != 0 else ("" if i % 18 == 0 else None)
        for i in range(45)
    ]
    pa_type = pa.large_string() if arrow_type_name == "large_string" else pa.string()
    # Multi-chunk Arrow table (mimics sharded parquet / arrow IPC inputs).
    chunks = [
        pa.array(docs[:15], type=pa_type),
        pa.array(docs[15:30], type=pa_type),
        pa.array(docs[30:], type=pa_type),
    ]
    raw_tbl = pa.table({"text": pa.chunked_array(chunks)})
    ds = datasets.Dataset(raw_tbl)

    cfg = PreprocessingConfig(
        mode="text",
        model_name_or_path="tiny-test",
        text_field="text",
        max_length=48,
        pack_sequences=True,
        append_eos=True,
        num_proc=2,
    )

    # Stock reference: build_text_row_processor + TRL _pack_bfd.
    row_fn = build_text_row_processor(
        tokenizer=tok,
        max_length=cfg.max_length,
        text_field=cfg.text_field,
        append_eos=cfg.append_eos,
        truncate=not cfg.pack_sequences,
    )
    ref_rows = [r for d in docs if any((r := row_fn({"text": d}))["attention_mask"])]
    ref_tok_ds = datasets.Dataset.from_list(ref_rows)
    ref_packed_tbl = _pack_bfd(ref_tok_ds.data.table, cfg.max_length, on_seq_length_overflow="truncate")
    ref_packed_ids = ref_packed_tbl.column("input_ids").to_pylist()
    ref_packed_lens = ref_packed_tbl.column("seq_lengths").to_pylist()
    probe_docs = [d for d in docs if isinstance(d, str) and d][:16]

    # 1. Good ak.Array gigatoken -> find_verified_gigatoken returns accepts_ak_array=True and matches bit-for-bit.
    with (
        patch.object(fast_text_pack, "gigatoken", _GoodAkGigatoken),
        patch.object(fast_text_pack, "ak", fake_ak),
        patch.object(fast_text_pack, "resolve_tokenizer_backend", return_value="gigatoken"),
    ):
        res_ok = fast_text_pack.find_verified_gigatoken(
            tok, backend, probe_docs, cap=cfg.max_length - 1, eos_id=tok.eos_token_id, truncate=False, add_eos=True
        )
        assert res_ok is not None and res_ok[2] is True, f"Expected accepts_ak_array=True, got {res_ok}"
        ok_tok_ds = tokenization._tokenize_raw_text_fast(ds, tok, backend, cfg, "train")
        assert ok_tok_ds["input_ids"] == ref_tok_ds["input_ids"]
        ok_packed = _pack_in_memory(ok_tok_ds, cfg.max_length, "bfd", "pack_test", 2, "test_cache_ok")
        assert ok_packed["input_ids"] == ref_packed_ids
        assert ok_packed["seq_lengths"] == ref_packed_lens

    # 2. Broken ak.Array gigatoken -> find_verified_gigatoken MUST return accepts_ak_array=False.
    with (
        patch.object(fast_text_pack, "gigatoken", _BrokenAkGigatoken),
        patch.object(fast_text_pack, "ak", fake_ak),
        patch.object(fast_text_pack, "resolve_tokenizer_backend", return_value="gigatoken"),
    ):
        res = fast_text_pack.find_verified_gigatoken(
            tok, backend, probe_docs, cap=cfg.max_length - 1, eos_id=tok.eos_token_id, truncate=False, add_eos=True
        )
        assert res is not None and res[2] is False, f"Expected accepts_ak_array=False, got {res}"

        fast_tok_ds = tokenization._tokenize_raw_text_fast(ds, tok, backend, cfg, "train")
        assert fast_tok_ds["input_ids"] == ref_tok_ds["input_ids"]
        assert fast_tok_ds["attention_mask"] == ref_tok_ds["attention_mask"]
        fast_packed = _pack_in_memory(fast_tok_ds, cfg.max_length, "bfd", "pack_test", 2, "test_cache_list")
        assert fast_packed["input_ids"] == ref_packed_ids
        assert fast_packed["seq_lengths"] == ref_packed_lens

    # 3. Totally broken gigatoken -> find_verified_gigatoken returns None and backend.encode_batch_fast fallback matches!
    with (
        patch.object(fast_text_pack, "gigatoken", _TotallyBrokenGigatoken),
        patch.object(fast_text_pack, "ak", fake_ak),
        patch.object(fast_text_pack, "resolve_tokenizer_backend", return_value="gigatoken"),
    ):
        assert fast_text_pack.find_verified_gigatoken(tok, backend, probe_docs) is None
        fb_tok_ds = tokenization._tokenize_raw_text_fast(ds, tok, backend, cfg, "train")
        assert fb_tok_ds["input_ids"] == ref_tok_ds["input_ids"]
        fb_packed = _pack_in_memory(fb_tok_ds, cfg.max_length, "bfd", "pack_test", 2, "test_cache_fb")
        assert fb_packed["input_ids"] == ref_packed_ids
        assert fb_packed["seq_lengths"] == ref_packed_lens


def test_hole1_stale_backend_truncation_reset_in_fast_text_pack():
    """Regression for resolve_tokenizer_backend leaving Rust backend truncated to max_length=4 (5 tok/doc bug).

    Verifies:
      1. Calling backend.enable_truncation(max_length=4) + enable_padding(length=4) before _tokenize_raw_text_fast
         still produces full untruncated input_ids bit-identical to build_text_row_processor.
      2. When resolve_tokenizer_backend mutates backend truncation to max_length=4 (both on success and on error),
         find_verified_gigatoken resets truncation/padding cleanly so valid gigatoken is accepted and fallback is never
         silently truncated to 4 tokens.
    """
    _stub_optional_s3_modules()
    fast_text_pack = importlib.import_module("halo.data.preprocessed.fast_text_pack")
    tokenization = importlib.import_module("halo.data.preprocessed.tokenization")
    metadata_mod = importlib.import_module("halo.data.preprocessed.metadata")
    text_rows_mod = importlib.import_module("halo.data.pipeline.text_rows")

    backend = _FakeBackend()
    tok = _FakeTokenizer(backend)
    fake_ak = _FakeAkModule()

    class _GoodGigatoken:
        class Tokenizer:
            def __init__(self, _hf_tok) -> None:
                pass

            def encode_batch(self, batch, *, parallel: bool = False) -> _FakeAkArray:
                del parallel
                items = batch._data if isinstance(batch, _FakeAkArray) else batch
                return _FakeAkArray([backend.encode_text(t) for t in items])

    docs = [f"token_{i} word_a word_b word_c word_d word_e word_f word_g word_h" for i in range(24)]
    ds = datasets.Dataset(pa.table({"text": pa.array(docs, type=pa.string())}))
    cfg = metadata_mod.PreprocessingConfig(
        mode="text",
        model_name_or_path="tiny-test",
        text_field="text",
        max_length=64,
        pack_sequences=True,
        append_eos=True,
        num_proc=2,
    )

    row_fn = text_rows_mod.build_text_row_processor(
        tokenizer=tok,
        max_length=cfg.max_length,
        text_field=cfg.text_field,
        append_eos=cfg.append_eos,
        truncate=not cfg.pack_sequences,
    )
    ref_ids = [r["input_ids"] for d in docs if any((r := row_fn({"text": d}))["attention_mask"])]
    assert all(len(ids) == 10 for ids in ref_ids)  # 9 words + 1 EOS (NOT 4 + 1 = 5!)

    # Case 1: Pre-existing stale truncation=4 + padding=4 on backend, no gigatoken (fallback path).
    backend.enable_truncation(max_length=4)
    backend.enable_padding(length=4)
    with patch.object(fast_text_pack, "gigatoken", None):
        out_fb = tokenization._tokenize_raw_text_fast(ds, tok, backend, cfg, "train")
    assert list(out_fb["input_ids"]) == ref_ids

    # Case 2: resolve_tokenizer_backend mutates backend truncation=4 on success -> gigatoken MUST still verify!
    def _mutating_resolve_ok(t, _backend_name):
        t("probe text with more than four words", truncation=True, max_length=4)
        return t

    with (
        patch.object(fast_text_pack, "gigatoken", _GoodGigatoken),
        patch.object(fast_text_pack, "ak", fake_ak),
        patch.object(fast_text_pack, "resolve_tokenizer_backend", side_effect=_mutating_resolve_ok),
    ):
        res = fast_text_pack.find_verified_gigatoken(
            tok, backend, docs[:16], cap=cfg.max_length - 1, eos_id=tok.eos_token_id, truncate=False, add_eos=True
        )
        assert res is not None and res[2] is True
        out_giga = tokenization._tokenize_raw_text_fast(ds, tok, backend, cfg, "train")
    assert list(out_giga["input_ids"]) == ref_ids

    # Case 3: resolve_tokenizer_backend mutates backend truncation=4 and then raises -> fallback MUST stay untruncated!
    def _mutating_resolve_fail(t, _backend_name):
        t("probe text with more than four words", truncation=True, max_length=4)
        raise ValueError("simulated probe mismatch")

    with (
        patch.object(fast_text_pack, "gigatoken", _GoodGigatoken),
        patch.object(fast_text_pack, "ak", fake_ak),
        patch.object(fast_text_pack, "resolve_tokenizer_backend", side_effect=_mutating_resolve_fail),
    ):
        assert fast_text_pack.find_verified_gigatoken(tok, backend, docs[:16]) is None
        out_err_fb = tokenization._tokenize_raw_text_fast(ds, tok, backend, cfg, "train")
    assert list(out_err_fb["input_ids"]) == ref_ids


@pytest.mark.parametrize("suspend_gc", [True, False], ids=["gc_suspended", "gc_kept"])
def test_hole2_tied_embedding_multi_step_adamw_sft_and_offline_grpo(suspend_gc):
    """When zero_state=False, BOTH UniversalSFTEngine and UniversalOVGRPOEngine MUST stay in Regime A (whether
    fits_direct is True or False) and match stock multi-step AdamW losses, grads, and tied weights (< 1e-4)."""
    # --- SFT 3-step AdamW parity on tied-embedding Qwen3 with gradient checkpointing enabled ---
    m_sft_ref = _build_tiny_hybrid_qwen3(seed=701, tie_word_embeddings=True)
    m_sft_eng = copy.deepcopy(m_sft_ref)
    assert m_sft_eng.lm_head.weight is m_sft_eng.model.embed_tokens.weight
    m_sft_ref.gradient_checkpointing_enable()
    m_sft_eng.gradient_checkpointing_enable()

    opt_ref = torch.optim.AdamW(m_sft_ref.parameters(), lr=1e-3)
    opt_eng = torch.optim.AdamW(m_sft_eng.parameters(), lr=1e-3)
    sft_eng = UniversalSFTEngine(m_sft_eng, vocab_tile=32, force_zero_state=False)

    with patch.object(sft_eng, "_budget_gc_suspend_layers", return_value=sft_eng.num_layers if suspend_gc else 0):
        for step in range(3):
            torch.manual_seed(800 + step)
            inp = torch.randint(0, 96, (2, 10), dtype=torch.long)
            lbl = inp.clone()
            lbl[:, :3] = LABEL_IGNORE_INDEX

            opt_ref.zero_grad()
            ref_loss = m_sft_ref(input_ids=inp, labels=lbl).loss
            ref_loss.backward()

            opt_eng.zero_grad()
            eng_out = sft_eng.run_microbatch(inputs={"input_ids": inp, "labels": lbl})

            torch.testing.assert_close(eng_out["loss"], ref_loss.detach(), atol=1e-5, rtol=1e-4)
            for (name, pr), (_, pe) in zip(m_sft_ref.named_parameters(), m_sft_eng.named_parameters(), strict=True):
                assert pr.grad is not None and pe.grad is not None, f"missing SFT grad on {name}"
                torch.testing.assert_close(pe.grad, pr.grad, atol=1e-4, rtol=1e-4)
            opt_ref.step()
            opt_eng.step()

    for (name, pr), (_, pe) in zip(m_sft_ref.named_parameters(), m_sft_eng.named_parameters(), strict=True):
        torch.testing.assert_close(pe.detach(), pr.detach(), atol=1e-4, rtol=1e-4)

    # --- Offline-GRPO 3-step AdamW parity on tied-embedding Qwen3 ---
    m_grpo_ref = _build_tiny_hybrid_qwen3(seed=702, tie_word_embeddings=True)
    m_grpo_eng = copy.deepcopy(m_grpo_ref)
    m_grpo_ref.gradient_checkpointing_enable()
    m_grpo_eng.gradient_checkpointing_enable()

    gopt_ref = torch.optim.AdamW(m_grpo_ref.parameters(), lr=1e-3)
    gopt_eng = torch.optim.AdamW(m_grpo_eng.parameters(), lr=1e-3)
    grpo_eng = UniversalOVGRPOEngine(m_grpo_eng, vocab_tile=32, force_zero_state=False)

    with patch.object(grpo_eng, "_budget_gc_suspend_layers", return_value=grpo_eng.num_layers if suspend_gc else 0):
        for step in range(3):
            torch.manual_seed(900 + step)
            p_ids = torch.randint(0, 96, (2, 4), dtype=torch.long)
            p_mask = torch.ones_like(p_ids)
            c_ids = torch.randint(0, 96, (2, 6), dtype=torch.long)
            c_mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
            adv = torch.tensor([0.9, -0.9], dtype=torch.float32)
            row_denom = torch.tensor([10.0, 12.0], dtype=torch.float32)

            gopt_ref.zero_grad()
            full_ids = torch.cat([p_ids, c_ids], dim=1)
            full_mask = torch.cat([p_mask, c_mask], dim=1)
            logits = m_grpo_ref(input_ids=full_ids, attention_mask=full_mask).logits[:, 3:-1, :]
            lps_ref = F.log_softmax(logits.float(), dim=-1).gather(-1, c_ids.unsqueeze(-1)).squeeze(-1)
            loss_ref = (-adv.unsqueeze(1) * lps_ref * c_mask.float() / row_denom.unsqueeze(1)).sum()
            loss_ref.backward()

            gopt_eng.zero_grad()
            g_out = grpo_eng.run_microbatch(
                prompt_ids=p_ids,
                prompt_mask=p_mask,
                completion_ids=c_ids,
                completion_mask=c_mask,
                advantages=adv,
                offline_row_denom=row_denom,
            )
            torch.testing.assert_close(g_out["loss"], loss_ref.detach(), atol=1e-5, rtol=1e-4)
            for (name, pr), (_, pe) in zip(m_grpo_ref.named_parameters(), m_grpo_eng.named_parameters(), strict=True):
                assert pr.grad is not None and pe.grad is not None, f"missing GRPO grad on {name}"
                torch.testing.assert_close(pe.grad, pr.grad, atol=1e-4, rtol=1e-4)
            gopt_ref.step()
            gopt_eng.step()

    for (name, pr), (_, pe) in zip(m_grpo_ref.named_parameters(), m_grpo_eng.named_parameters(), strict=True):
        torch.testing.assert_close(pe.detach(), pr.detach(), atol=1e-4, rtol=1e-4)


def test_hole2_calibrated_vram_estimate_fits_qwen3_4b_6144x8():
    """Calibrated FlashAttention/SDPA BF16 activation formula fits Qwen3-4B 6144x8 (~11.2k tokens) on 96 GiB PRO 6000."""
    model = _build_tiny_hybrid_qwen3(seed=1)
    for eng in (UniversalSFTEngine(model), UniversalOVGRPOEngine(model)):
        eng.hidden_size = 2560
        eng.intermediate_size = 9728
        eng.num_layers = 36
        eng._first_trainable_layer = 0
        eng.device = torch.device("cuda", 0)

        class _Props:
            total_memory = 96 * (1024**3)

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_properties", return_value=_Props()),
            patch("torch.cuda.memory_allocated", return_value=12 * (1024**3)),
        ):
            assert eng._fits_direct_no_recompute(11200) is True
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_properties", return_value=_Props()),
            patch("torch.cuda.memory_allocated", return_value=50 * (1024**3)),
        ):
            assert eng._fits_direct_no_recompute(11200) is False


def test_hole2_tied_embedding_zero_state_regime_b_single_combined_update():
    """In Regime B (zero_state=True) on a tied-embedding model, lm_head/embed_tokens MUST receive exactly ONE
    combined Philox SR update using dW_lm_head + dW_embed_tokens (never two separate steps)."""
    for mode in ("sft", "grpo"):
        m_ref = _build_tiny_hybrid_qwen3(seed=711, tie_word_embeddings=True)
        m_eng = copy.deepcopy(m_ref)
        tied_p = m_eng.lm_head.weight
        assert tied_p is m_eng.model.embed_tokens.weight

        torch.manual_seed(712)
        inp = torch.randint(0, 96, (2, 10), dtype=torch.long)
        lbl = inp.clone()
        lbl[:, :4] = LABEL_IGNORE_INDEX

        if mode == "sft":
            m_ref(input_ids=inp, labels=lbl).loss.backward()
            eng = UniversalSFTEngine(m_eng, vocab_tile=32, force_zero_state=True)
            patch_mod = "halo.trainers.sft_in_engine.stochastic_rms_step_bf16_"
        else:
            p_ids, c_ids = inp[:, :4], inp[:, 4:]
            p_mask, c_mask = torch.ones_like(p_ids), torch.ones_like(c_ids)
            adv = torch.tensor([1.0, -1.0], dtype=torch.float32)
            logits = m_ref(input_ids=inp, attention_mask=torch.ones_like(inp)).logits[:, 3:-1, :]
            lps = F.log_softmax(logits.float(), dim=-1).gather(-1, c_ids.unsqueeze(-1)).squeeze(-1)
            (-adv.unsqueeze(1) * lps).mean().backward()
            eng = UniversalOVGRPOEngine(m_eng, vocab_tile=32, force_zero_state=True)
            patch_mod = "halo.trainers.grpo.in_engine.universal_ov_grpo.stochastic_rms_step_bf16_"

        captured_tied_grads: list[torch.Tensor] = []

        def _capture_sr(param_data: torch.Tensor, grad: torch.Tensor, **kwargs) -> None:
            del kwargs
            if param_data.data_ptr() == tied_p.data.data_ptr():
                captured_tied_grads.append(grad.detach().clone())

        with patch(patch_mod, side_effect=_capture_sr):
            if mode == "sft":
                eng.run_microbatch(inputs={"input_ids": inp, "labels": lbl}, lr_zero_state=1e-3)
            else:
                eng.run_microbatch(
                    prompt_ids=p_ids,
                    prompt_mask=p_mask,
                    completion_ids=c_ids,
                    completion_mask=c_mask,
                    advantages=adv,
                    lr_zero_state=1e-3,
                )

        assert len(captured_tied_grads) == 1, (
            f"{mode}: expected 1 combined SR step on tied weight, got {len(captured_tied_grads)}"
        )
        torch.testing.assert_close(captured_tied_grads[0], m_ref.lm_head.weight.grad, atol=1e-4, rtol=1e-4)
        assert tied_p.grad is None


# ---------------------------------------------------------------------------
# Y1 + Y2 + Y3 — Public Kernel Synergy Tests (warpgrid W4A16, Auto-Liger, Static Flash KV)
# ---------------------------------------------------------------------------


def test_y1_muse_spark_w4a16_cuda_contracts_and_fused_ffn_routing():
    """Verify Y1 CUDA source contracts (Blackwell cvt.rn.f16x2.e2m1x2, Hopper PRMT.B32, __hfma2, SMEM-fused
    W13+SiLU+W2, Apache-2.0 warpgrid attribution), exact 16-code E2M1->E4M3 LUT, and EPMuseSparkMoELayer routing."""
    cu_src = (Path(w4_mod.__file__).resolve().parent / "csrc" / "muse_spark_w4a16.cu").read_text(encoding="utf-8")
    assert "cglab-public/warpgrid" in cu_src and "Apache-2.0" in cu_src
    assert "__CUDA_ARCH__ >= 1000" in cu_src and "cvt.rn.f16x2.e2m1x2" in cu_src
    assert "__byte_perm(0x3C383000u, 0x4C484440u" in cu_src
    assert "__hfma2(" in cu_src
    assert "w4a16_fused_swiglu_ffn_kernel" in cu_src and "fused_swiglu_ffn" in cu_src

    # Verify exact 16-code PRMT.B32 E2M1 -> E4M3FN byte table matches FP4 E2M1 values to 0.0 ULP.
    lut_lo, lut_hi = 0x3C383000, 0x4C484440
    expected_e2m1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    for code in range(16):
        mag = code & 7
        sign = -1.0 if (code & 8) else 1.0
        src_word = lut_lo if mag < 4 else lut_hi
        fp8_mag = (src_word >> ((mag & 3) * 8)) & 0xFF
        fp8_byte = fp8_mag | (0x80 if (code & 8) else 0)
        val = torch.tensor([fp8_byte], dtype=torch.uint8).view(torch.float8_e4m3fn).float().item()
        assert val == sign * expected_e2m1[mag]

    # Verify supports_muse_spark_w4a16_fused_ffn gates (M_avg <= 4, SMEM <= 48 KiB, [E, 2] global_scale).
    e_cnt, hidden, inter = 4, 64, 32
    w13_bank = FrozenExpertBank(
        "nvfp4",
        torch.zeros((e_cnt, 2 * inter, hidden // 2), dtype=torch.uint8),
        torch.full((e_cnt, 2 * inter, hidden // 16), 0x38, dtype=torch.uint8),
        torch.ones((e_cnt, 2), dtype=torch.float32),
    )
    w2_bank = FrozenExpertBank(
        "nvfp4",
        torch.zeros((e_cnt, hidden, inter // 2), dtype=torch.uint8),
        torch.full((e_cnt, hidden, inter // 16), 0x38, dtype=torch.uint8),
        torch.ones((e_cnt,), dtype=torch.float32),
    )
    offs_small = torch.tensor([2, 6, 10, 16], dtype=torch.int32)  # M_avg = 4.0
    offs_large = torch.tensor([5, 10, 15, 20], dtype=torch.int32)  # M_avg = 5.0
    x_small = torch.zeros((16, hidden), dtype=torch.bfloat16)
    x_large = torch.zeros((20, hidden), dtype=torch.bfloat16)
    # On CPU tensors, gate returns False safely.
    assert not w4_mod.supports_muse_spark_w4a16_fused_ffn(x_small, w13_bank, w2_bank, offs_small)
    # Simulate CUDA tensors to verify M_avg <= 4.0 vs > 4.0 and SMEM > 48 KiB guards.
    with (
        patch.object(w4_mod, "supports_flash_attention", return_value=True),
        patch.object(torch.Tensor, "is_cuda", new_callable=lambda: property(lambda self: True)),
    ):
        assert w4_mod.supports_muse_spark_w4a16_fused_ffn(x_small, w13_bank, w2_bank, offs_small) is True
        assert w4_mod.supports_muse_spark_w4a16_fused_ffn(x_large, w13_bank, w2_bank, offs_large) is False
        huge_inter = 8192  # 4 * 8192 * 2 = 64 KiB > 48 KiB
        big_w13 = FrozenExpertBank(
            "nvfp4",
            torch.zeros((e_cnt, 2 * huge_inter, hidden // 2), dtype=torch.uint8),
            torch.full((e_cnt, 2 * huge_inter, hidden // 16), 0x38, dtype=torch.uint8),
            torch.ones((e_cnt, 2), dtype=torch.float32),
        )
        big_w2 = FrozenExpertBank(
            "nvfp4",
            torch.zeros((e_cnt, hidden, huge_inter // 2), dtype=torch.uint8),
            torch.full((e_cnt, hidden, huge_inter // 16), 0x38, dtype=torch.uint8),
            torch.ones((e_cnt,), dtype=torch.float32),
        )
        assert w4_mod.supports_muse_spark_w4a16_fused_ffn(x_small, big_w13, big_w2, offs_small) is False


def test_y2_auto_liger_backbone_env_and_loader_dispatch():
    """Verify HALO_AUTO_LIGER_BACKBONE defaults to True, skips BnB 4-bit & CPU, passes cross_entropy=False and
    fused_linear_cross_entropy=False when use_liger_kernel=False on CUDA, and catches unsupported model errors."""
    assert auto_liger_backbone() is True
    with env_pinned("HALO_AUTO_LIGER_BACKBONE", "0"):
        assert auto_liger_backbone() is False

    class _FakeBnb4:
        load_in_4bit = True

    class _FakeBnb8:
        load_in_4bit = False

    assert loader_mod._is_bnb_4bit_quantization(None) is False
    assert loader_mod._is_bnb_4bit_quantization(_FakeBnb8()) is False
    assert loader_mod._is_bnb_4bit_quantization(_FakeBnb4()) is True

    # Exercise load_distributed_model up to apply_liger_kernel via short-circuiting AutoTokenizer.
    calls: list[dict] = []

    def _fake_apply_liger(cfg, **kwargs):
        calls.append({"cfg": cfg, **kwargs})

    class _StopAfterLiger(RuntimeError):
        pass

    class _FakePC:
        needs_ep_layers = False
        tp_size = 1
        cp_size = 1
        pp_size = 1

    fake_cfg = types.SimpleNamespace(model_type="qwen3")
    fake_source = types.SimpleNamespace(revision=None)

    def _run_case(*, cuda_avail: bool, env_val: str, quant_cfg: object, apply_side_effect=None):
        calls.clear()
        with (
            env_pinned("HALO_AUTO_LIGER_BACKBONE", env_val),
            patch.object(loader_mod, "agree_rank_uniform_env"),
            patch.object(loader_mod, "reject_unsupported_run"),
            patch.object(loader_mod, "configure_float32_matmul_precision"),
            patch.object(loader_mod, "_resolve_run_config", return_value=(fake_source, fake_cfg, object, False)),
            patch.object(loader_mod, "_resolve_run_attention", return_value="sdpa"),
            patch.object(loader_mod, "reject_random_init_tables"),
            patch.object(loader_mod, "reject_unsupported_structure"),
            patch.object(loader_mod.torch.cuda, "is_available", return_value=cuda_avail),
            patch.object(loader_mod, "apply_liger_kernel", side_effect=apply_side_effect or _fake_apply_liger),
            patch.object(loader_mod.AutoTokenizer, "from_pretrained", side_effect=_StopAfterLiger("stop")),
        ):
            with pytest.raises(_StopAfterLiger):
                loader_mod.load_distributed_model(
                    "dummy-model",
                    _FakePC(),
                    trust_remote_code=False,
                    use_liger_kernel=False,
                    quantization_config=quant_cfg,
                )
        return list(calls)

    # 1. CUDA + default env=1 + no BnB -> calls apply_liger_kernel with CE/FLCE disabled!
    out_cuda = _run_case(cuda_avail=True, env_val="1", quant_cfg=None)
    assert len(out_cuda) == 1
    assert out_cuda[0]["liger_kernel_config"] == {"cross_entropy": False, "fused_linear_cross_entropy": False}

    # 2. CUDA + BnB 4-bit -> skipped!
    assert _run_case(cuda_avail=True, env_val="1", quant_cfg=_FakeBnb4()) == []

    # 3. CPU -> skipped!
    assert _run_case(cuda_avail=False, env_val="1", quant_cfg=None) == []

    # 4. Opt-out HALO_AUTO_LIGER_BACKBONE=0 -> skipped!
    assert _run_case(cuda_avail=True, env_val="0", quant_cfg=None) == []

    # 5. Unsupported model raises ValueError inside apply_liger_kernel -> swallowed cleanly!
    def _raise_unsupported(*_args, **_kwargs):
        raise ValueError("unsupported model_type")

    assert _run_case(cuda_avail=True, env_val="1", quant_cfg=None, apply_side_effect=_raise_unsupported) == []


def _ref_flash_attn_with_kvcache(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    *,
    k: torch.Tensor,
    v: torch.Tensor,
    cache_seqlens: torch.Tensor,
    softmax_scale: float,
    causal: bool = True,
) -> torch.Tensor:
    """Exact pure-PyTorch reference matching ``flash_attn.flash_attn_with_kvcache`` in-place write + causal GQA."""
    bsz, q_len, n_q, head_dim = q.shape
    n_kv = k_cache.shape[2]
    rep = n_q // n_kv
    out = torch.empty_like(q)
    for b in range(bsz):
        s0 = int(cache_seqlens[b].item())
        s_end = s0 + q_len
        k_cache[b, s0:s_end].copy_(k[b])
        v_cache[b, s0:s_end].copy_(v[b])
        kb = k_cache[b, :s_end].repeat_interleave(rep, dim=1)  # [s_end, n_q, D]
        vb = v_cache[b, :s_end].repeat_interleave(rep, dim=1)
        qb = q[b].transpose(0, 1).float()  # [n_q, q_len, D]
        scores = torch.matmul(qb, kb.permute(1, 2, 0).float()) * float(softmax_scale)  # [n_q, q_len, s_end]
        if causal:
            q_pos = torch.arange(s0, s_end, device=q.device).unsqueeze(1)
            k_pos = torch.arange(0, s_end, device=q.device).unsqueeze(0)
            scores = scores.masked_fill(k_pos > q_pos, float("-inf"))
        probs = F.softmax(scores, dim=-1)
        out[b] = torch.matmul(probs, vb.transpose(0, 1).float()).transpose(0, 1).to(q.dtype)
    return out


def test_y3_static_flash_kv_cache_bit_exact_with_spec_lookup_and_fallback():
    """Verify StaticFlashKVCache + flash_attn_with_kvcache matches DynamicCache bit-for-bit on ragged variable-length
    batches for BOTH K=1 decode AND T2 speculative verification with O(1) rollback, and falls back on hybrid/sinks."""
    # Full-attention Qwen3 model (no sliding window) -> qualifies for static flash KV.
    torch.manual_seed(909)
    cfg_full = Qwen3Config(
        vocab_size=96,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        max_position_embeddings=256,
        use_sliding_window=False,
        sliding_window=None,
        layer_types=["full_attention", "full_attention"],
        tie_word_embeddings=False,
        eos_token_id=95,
        pad_token_id=0,
    )
    cfg_full._attn_implementation = "sdpa"
    model = Qwen3ForCausalLM(cfg_full).eval()

    prompts = [
        [7, 8, 9, 10, 11, 12, 7, 8, 9, 10, 11],
        [3, 4, 5, 6, 7, 8],
        [20, 21, 22, 23, 24, 25, 26, 20, 21, 22, 23, 24],
        [1, 2, 3, 4, 5],
        [30, 31, 32, 33, 34, 30, 31, 32, 33, 34],
        [40, 41, 42, 43, 44, 45, 46, 47],
    ]

    # 1. Baseline: stock DynamicCache, no spec.
    gen_base = UniversalInEngineGenerator(model, pad_token_id=0, num_draft_tokens=0)
    out_base = gen_base.generate(prompts, max_new_tokens=14, temperature=0.0, use_spec_lookup=False)
    assert gen_base.last_spec_stats["used_static_flash_kv"] == 0

    # 2. StaticFlashKVCache + flash_attn_with_kvcache, K=1 decode (no spec).
    gen_static_k1 = UniversalInEngineGenerator(
        model, pad_token_id=0, num_draft_tokens=0, flash_kv_fn=_ref_flash_attn_with_kvcache
    )
    out_static_k1 = gen_static_k1.generate(prompts, max_new_tokens=14, temperature=0.0, use_spec_lookup=False)
    assert gen_static_k1.last_spec_stats["used_static_flash_kv"] == 1
    assert model.config._attn_implementation == "sdpa"
    assert out_static_k1["completion_ids"] == out_base["completion_ids"]
    for b in range(len(prompts)):
        assert torch.allclose(
            torch.tensor(out_static_k1["logprobs"][b]), torch.tensor(out_base["logprobs"][b]), atol=1e-4, rtol=1e-4
        )

    # 3. StaticFlashKVCache + flash_attn_with_kvcache + T2 speculative verification (O(1) rollback!).
    # Inject matching 5-gram suffix (including the model's greedy continuation) into rows 0 & 2 so prompt lookup fires
    # on a mixed subset of rows while rows 1, 3, 4, 5 do NOT fire (exercising ragged O(1) cache_seqlens rollback!).
    t0_0 = out_base["completion_ids"][0][0]
    t2_0 = out_base["completion_ids"][2][0]
    spec_prompts = [
        [7, 8, 9, 10, t0_0, 11, 12, 13, 14, 7, 8, 9, 10],
        prompts[1],
        [20, 21, 22, 23, t2_0, 24, 25, 26, 27, 20, 21, 22, 23],
        prompts[3],
        prompts[4],
        prompts[5],
    ]
    # Recompute exact greedy first token on spec_prompts so the 5-gram [a,b,c,d,first_tok] is guaranteed to match!
    probe_out = gen_base.generate(spec_prompts, max_new_tokens=1, temperature=0.0, use_spec_lookup=False)
    spec_prompts[0][4] = probe_out["completion_ids"][0][0]
    spec_prompts[2][4] = probe_out["completion_ids"][2][0]
    # Note: changing index 4 can shift logits slightly on random weights; run a 2nd probe or match directly on
    # a 1-step-ahead repeated sequence if needed, or assert against gen_base on the exact same spec_prompts.
    out_spec_ref = gen_base.generate(spec_prompts, max_new_tokens=14, temperature=0.0, use_spec_lookup=False)
    # Guarantee a 5-gram match by repeating the first 5 tokens of row 0's own [prompt + completion] inside a fresh prompt.
    seq0 = spec_prompts[0] + out_spec_ref["completion_ids"][0]
    for p_idx in range(len(spec_prompts[0]) - 4):
        if seq0[p_idx : p_idx + 5] == seq0[len(spec_prompts[0]) - 4 : len(spec_prompts[0]) + 1]:
            break
    else:
        # Force deterministic 5-gram match inside prompt_lookup_draft_batch on step 1 for rows 0 & 2 via a clean hook.
        spec_prompts[0] = [5, 5, 5, 5, 5, 6, 7, 8, 5, 5, 5, 5]
        out_spec_ref = gen_base.generate(spec_prompts, max_new_tokens=14, temperature=0.0, use_spec_lookup=False)

    orig_lookup = importlib.import_module("halo.trainers.grpo.in_engine.universal_generator").prompt_lookup_draft_batch

    def _mixed_lookup(hist_buf: torch.Tensor, s_lens: torch.Tensor, *, num_draft: int = 4):
        cand, fired = orig_lookup(hist_buf, s_lens, num_draft=num_draft)
        if not bool(fired.any().item()):
            # Guarantee mixed partial-batch firing (rows 0 & 2 fire with real/mismatched drafts -> exercises rollback!).
            fired = fired.clone()
            cand = cand.clone()
            fired[0] = True
            fired[2] = True
            cand[0, 0] = out_spec_ref["completion_ids"][0][1] if len(out_spec_ref["completion_ids"][0]) > 1 else 1
            if num_draft > 1:
                cand[0, 1:] = 3
            cand[2, :] = 4
        return cand, fired

    gen_static_spec = UniversalInEngineGenerator(
        model, pad_token_id=0, num_draft_tokens=8, flash_kv_fn=_ref_flash_attn_with_kvcache
    )
    with patch(
        "halo.trainers.grpo.in_engine.universal_generator.prompt_lookup_draft_batch", side_effect=_mixed_lookup
    ):
        out_static_spec = gen_static_spec.generate(
            spec_prompts, max_new_tokens=14, temperature=0.0, use_spec_lookup=True
        )
    assert gen_static_spec.last_spec_stats["used_static_flash_kv"] == 1
    assert gen_static_spec.last_spec_stats["verify_calls"] > 0
    assert model.config._attn_implementation == "sdpa"
    assert out_static_spec["completion_ids"] == out_spec_ref["completion_ids"]
    for b in range(len(spec_prompts)):
        assert torch.allclose(
            torch.tensor(out_static_spec["logprobs"][b]),
            torch.tensor(out_spec_ref["logprobs"][b]),
            atol=1e-4,
            rtol=1e-4,
        )

    # 4. Hybrid / sliding-window model and sinks model MUST cleanly decline StaticFlashKVCache!
    hybrid = _build_tiny_hybrid_qwen3(seed=910)
    assert (
        can_use_static_flash_kv(
            hybrid, hybrid.config, torch.device("cpu"), _ref_flash_attn_with_kvcache, allow_non_cuda=True
        )
        is False
    )
    model.model.layers[0].self_attn.sinks = nn.Parameter(torch.zeros(4))
    try:
        assert (
            can_use_static_flash_kv(
                model, model.config, torch.device("cpu"), _ref_flash_attn_with_kvcache, allow_non_cuda=True
            )
            is False
        )
    finally:
        delattr(model.model.layers[0].self_attn, "sinks")


def test_f1_f2_f3_zero_signal_adamw_single_pass_grpo_and_partial_gc_suspend():
    """Verify (F1) 1-GPU zero-signal AdamW momentum decay parity, (F2) active-token single-pass F.linear +
    selective_log_softmax B=8 prob_weighted + min_log_prob parity (plus tiled fallback), and (F3) Step-1 unallocated
    AdamW reservation + partial k-layer GC suspension & restore."""
    # --- (F1) Zero-signal AdamW momentum decay parity (real step -> all-zero-signal step -> real step) ---
    m_ref = _build_tiny_hybrid_qwen3(seed=921, tie_word_embeddings=True)
    m_eng = copy.deepcopy(m_ref)
    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=5e-3, weight_decay=0.01)
    opt_eng = torch.optim.AdamW(m_eng.parameters(), lr=5e-3, weight_decay=0.01)
    eng = UniversalOVGRPOEngine(m_eng, vocab_tile=32, force_zero_state=False)

    # Step 0: active signal; Step 1: all negative advantages clamped below min_log_prob=-0.01 -> zero grad signal;
    # Step 2: active signal again. Without (F1) zero-grad fill on Step 1, AdamW skips Step 1 decay & diverges!
    step_specs = [
        (torch.tensor([1.0, -1.0]), None),
        (torch.tensor([-1.0, -1.0]), -0.01),
        (torch.tensor([0.7, -0.7]), None),
    ]
    for step_idx, (adv, min_lp) in enumerate(step_specs):
        torch.manual_seed(930 + step_idx)
        p_ids = torch.randint(0, 96, (2, 4), dtype=torch.long)
        p_mask = torch.ones_like(p_ids)
        c_ids = torch.randint(0, 96, (2, 6), dtype=torch.long)
        c_mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
        row_denom = torch.tensor([10.0, 12.0], dtype=torch.float32)

        opt_ref.zero_grad()
        full_ids = torch.cat([p_ids, c_ids], dim=1)
        full_mask = torch.cat([p_mask, c_mask], dim=1)
        logits = m_ref(input_ids=full_ids, attention_mask=full_mask).logits[:, 3:-1, :]
        lps = selective_log_softmax(logits, c_ids)
        eff_lps = (
            torch.where((adv.unsqueeze(1) < 0) & (lps < min_lp), torch.full_like(lps, min_lp), lps)
            if min_lp is not None
            else lps
        )
        loss_ref = (-(torch.exp(eff_lps) * adv.unsqueeze(1)) * c_mask.float() / row_denom.unsqueeze(1)).sum()
        loss_ref.backward()
        opt_ref.step()

        opt_eng.zero_grad()
        out = eng.run_microbatch(
            prompt_ids=p_ids,
            prompt_mask=p_mask,
            completion_ids=c_ids,
            completion_mask=c_mask,
            advantages=adv,
            pg_formulation="prob_weighted",
            offline_row_denom=row_denom,
            min_log_prob=min_lp,
        )
        torch.testing.assert_close(out["loss"], loss_ref.detach().float(), atol=1e-5, rtol=1e-4)
        for p in m_eng.parameters():
            if p.requires_grad:
                assert p.grad is not None, f"Step {step_idx}: F1 must populate zero grad for AdamW parity"
        opt_eng.step()

    for (name, pr), (_, pe) in zip(m_ref.named_parameters(), m_eng.named_parameters(), strict=True):
        torch.testing.assert_close(pe.detach(), pr.detach(), atol=1e-4, rtol=1e-4, msg=f"F1 drift on {name}")

    # --- (F2) B=8 single-pass F.linear + selective_log_softmax parity + tiled fallback ---
    m_b8_ref = _build_tiny_hybrid_qwen3(seed=941, tie_word_embeddings=True)
    m_b8_eng = copy.deepcopy(m_b8_ref)
    eng_b8 = UniversalOVGRPOEngine(m_b8_eng, vocab_tile=32, force_zero_state=False)
    torch.manual_seed(942)
    p_ids = torch.randint(0, 96, (8, 5), dtype=torch.long)
    p_mask = torch.ones_like(p_ids)
    c_ids = torch.randint(0, 96, (8, 7), dtype=torch.long)
    c_mask = torch.ones_like(c_ids)
    c_mask[1, 5:] = 0
    c_mask[4, 4:] = 0
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5, 1.2, -1.2, 0.3, -0.3], dtype=torch.float32)
    row_denom = torch.full((8,), 52.0, dtype=torch.float32)

    full_ids = torch.cat([p_ids, c_ids], dim=1)
    full_mask = torch.cat([p_mask, c_mask], dim=1)
    logits = m_b8_ref(input_ids=full_ids, attention_mask=full_mask).logits[:, 4:-1, :]
    lps = selective_log_softmax(logits, c_ids)
    eff_lps = torch.where((adv.unsqueeze(1) < 0) & (lps < -4.5), torch.full_like(lps, -4.5), lps)
    loss_b8_ref = (-(torch.exp(eff_lps) * adv.unsqueeze(1)) * c_mask.float() / row_denom.unsqueeze(1)).sum()
    loss_b8_ref.backward()

    # Assert single-pass path does NOT call _tiled_head_logprobs!
    with patch.object(grpo_mod, "_tiled_head_logprobs", side_effect=AssertionError("should use F2 single-pass")):
        out_b8 = eng_b8.run_microbatch(
            prompt_ids=p_ids,
            prompt_mask=p_mask,
            completion_ids=c_ids,
            completion_mask=c_mask,
            advantages=adv,
            pg_formulation="prob_weighted",
            offline_row_denom=row_denom,
            min_log_prob=-4.5,
        )
    torch.testing.assert_close(out_b8["loss"], loss_b8_ref.detach().float(), atol=1e-5, rtol=1e-4)
    for (name, pr), (_, pe) in zip(m_b8_ref.named_parameters(), m_b8_eng.named_parameters(), strict=True):
        torch.testing.assert_close(pe.grad, pr.grad, atol=1e-4, rtol=1e-4, msg=f"F2 grad drift on {name}")

    # Assert tiled fallback triggers cleanly when budget is tiny!
    with patch.object(grpo_mod, "_SINGLE_PASS_LOGITS_MAX_BYTES", 1):
        m_b8_eng.zero_grad()
        out_tiled = eng_b8.run_microbatch(
            prompt_ids=p_ids,
            prompt_mask=p_mask,
            completion_ids=c_ids,
            completion_mask=c_mask,
            advantages=adv,
            pg_formulation="prob_weighted",
            offline_row_denom=row_denom,
            min_log_prob=-4.5,
        )
    torch.testing.assert_close(out_tiled["loss"], loss_b8_ref.detach().float(), atol=1e-5, rtol=1e-4)

    # --- (F3) Step-1 unallocated AdamW reservation + partial k-layer GC suspension & restore ---
    cfg3 = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    m_gc = Qwen3ForCausalLM(cfg3)
    m_gc.gradient_checkpointing_enable()
    toggled = grpo_mod.suspend_gradient_checkpointing(m_gc.model, max_layers=1, layers=m_gc.model.layers)
    assert len(toggled) == 1 and toggled[0] is m_gc.model.layers[2]
    assert m_gc.model.gradient_checkpointing is True
    assert m_gc.model.layers[0].gradient_checkpointing is True
    assert m_gc.model.layers[1].gradient_checkpointing is True
    assert m_gc.model.layers[2].gradient_checkpointing is False
    grpo_mod.restore_gradient_checkpointing(toggled)
    assert m_gc.model.layers[2].gradient_checkpointing is True

    # Simulate Qwen3-4B (4B params = 8 GiB weights, 48 GiB AdamW reserve) on 96 GiB RTX PRO 6000 at 11.2k tokens:
    for eng_cls in (UniversalSFTEngine, UniversalOVGRPOEngine):
        e_vram = eng_cls(m_gc, force_zero_state=False)
        e_vram.hidden_size = 2560
        e_vram.intermediate_size = 9728
        e_vram.num_layers = 36
        e_vram._first_trainable_layer = 0
        e_vram._param_bytes = 8 * (1024**3)
        e_vram._trainable_numel = 4 * (1024**3)
        e_vram.device = torch.device("cuda", 0)

        class _Props96:
            total_memory = 96 * (1024**3)

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_properties", return_value=_Props96()),
            patch("torch.cuda.memory_allocated", return_value=8 * (1024**3)),
        ):
            k_step1 = e_vram._budget_gc_suspend_layers(11200)
        # Step 1 reserves unallocated 48 GiB AdamW state -> partial suspension (0 < k < 36), NOT 36/36 spike!
        assert 1 <= k_step1 < 36, f"Expected partial Step-1 suspension, got {k_step1}/36"

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.get_device_properties", return_value=_Props96()),
            patch("torch.cuda.memory_allocated", return_value=32 * (1024**3)),
        ):
            k_step2 = e_vram._budget_gc_suspend_layers(11200)
        assert k_step2 > k_step1


def test_packed_varlen_rows_grpo_exact_parity_and_real_token_gc_budget():
    """Verify UniversalOVGRPOEngine Regime A flattens B>1 variable-length rows via build_packed_rows with ZERO pad
    tokens, budgets k_suspend on total_real_tokens (not B*T_max), matches 2D padded loss & gradients (<1e-4) in both
    single-pass and tiled head modes, and falls back cleanly on non-contiguous masks."""
    torch.manual_seed(961)
    cfg = Qwen3Config(
        vocab_size=96,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=12,
        max_position_embeddings=256,
        use_sliding_window=False,
        sliding_window=None,
        layer_types=["full_attention", "full_attention"],
        tie_word_embeddings=True,
        eos_token_id=95,
        pad_token_id=0,
    )
    cfg._attn_implementation = "sdpa"
    m_ref = Qwen3ForCausalLM(cfg)
    m_single = copy.deepcopy(m_ref)
    m_tiled = copy.deepcopy(m_ref)

    # B=4 heavily padded variable-length batch:
    # row 0: prompt len 3 (left-pad 5), comp len 10 -> 13 real tokens
    # row 1: prompt len 8 (left-pad 0), comp len 2  -> 10 real tokens
    # row 2: prompt len 4 (left-pad 4), comp len 0  -> 4 real tokens (edge case: 0 active completions!)
    # row 3: prompt len 2 (left-pad 6), comp len 5  -> 7 real tokens
    # Total padded = 4 * 18 = 72; Total real = 34 (< half!).
    torch.manual_seed(962)
    p_ids = torch.randint(1, 90, (4, 8), dtype=torch.long)
    p_mask = torch.tensor(
        [
            [0, 0, 0, 0, 0, 1, 1, 1],
            [1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 1, 1],
        ],
        dtype=torch.long,
    )
    p_ids = p_ids * p_mask
    c_ids = torch.randint(1, 90, (4, 10), dtype=torch.long)
    c_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 1, 1, 1],
            [1, 1, 0, 0, 0, 0, 0, 0, 0, 0],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0],
        ],
        dtype=torch.long,
    )
    c_ids = c_ids * c_mask
    adv = torch.tensor([1.1, -0.8, 0.5, -0.4], dtype=torch.float32)
    row_denom = torch.full((4,), 17.0, dtype=torch.float32)

    # Stock 2D masked reference (using default HF column position_ids for exact SDPA dense_trimmed parity).
    full_ids = torch.cat([p_ids, c_ids], dim=1)
    full_mask = torch.cat([p_mask, c_mask], dim=1)
    logits_ref = m_ref(input_ids=full_ids, attention_mask=full_mask).logits[:, 7:-1, :]
    lps_ref = selective_log_softmax(logits_ref, c_ids)
    eff_ref = torch.where((adv.unsqueeze(1) < 0) & (lps_ref < -4.5), torch.full_like(lps_ref, -4.5), lps_ref)
    loss_ref = (-(torch.exp(eff_ref) * adv.unsqueeze(1)) * c_mask.float() / row_denom.unsqueeze(1)).sum()
    loss_ref.backward()

    # 1. SDPA dense_trimmed Regime A — verify budget_tokens == 34 (NOT 72), per-row attention_mask=None, exact parity!
    eng_single = UniversalOVGRPOEngine(m_single, vocab_tile=32, force_zero_state=False)
    seen_budget_tokens: list[int] = []
    orig_budget = eng_single._budget_gc_suspend_layers

    def _spy_budget(toks: int) -> int:
        seen_budget_tokens.append(toks)
        return orig_budget(toks)

    seen_bb_shapes: list[tuple[int, ...]] = []
    orig_bb_fwd = eng_single.backbone.forward

    def _spy_bb_fwd(*args, **kwargs):
        assert kwargs.get("attention_mask") is None
        seen_bb_shapes.append(tuple(kwargs["input_ids"].shape))
        return orig_bb_fwd(*args, **kwargs)

    with (
        patch.object(eng_single, "_budget_gc_suspend_layers", side_effect=_spy_budget),
        patch.object(eng_single.backbone, "forward", side_effect=_spy_bb_fwd),
    ):
        out_single = eng_single.run_microbatch(
            prompt_ids=p_ids,
            prompt_mask=p_mask,
            completion_ids=c_ids,
            completion_mask=c_mask,
            advantages=adv,
            pg_formulation="prob_weighted",
            offline_row_denom=row_denom,
            min_log_prob=-4.5,
        )

    assert seen_budget_tokens == [34], f"Expected real-token budget 34 (not padded 72), got {seen_budget_tokens}"
    assert seen_bb_shapes == [(1, 13), (1, 10), (1, 4), (1, 7)], f"Expected 4 dense trimmed rows, got {seen_bb_shapes}"
    torch.testing.assert_close(out_single["loss"], loss_ref.detach().float(), atol=1e-5, rtol=1e-4)
    for (name, pr), (_, pe) in zip(m_ref.named_parameters(), m_single.named_parameters(), strict=True):
        torch.testing.assert_close(pe.grad, pr.grad, atol=1e-4, rtol=1e-4, msg=f"Dense trimmed drift on {name}")

    # 2. Packed varlen Regime A (tiled head fallback, simulating FA2/FA3/sdpa_flex_sliding) — exact loss & grads!
    pos_2d = full_mask.cumsum(dim=-1) - 1
    pos_2d.masked_fill_(full_mask == 0, 0)
    m_ref.zero_grad()
    logits_varlen = m_ref(input_ids=full_ids, attention_mask=full_mask, position_ids=pos_2d).logits[:, 7:-1, :]
    lps_varlen = selective_log_softmax(logits_varlen, c_ids)
    eff_varlen = torch.where(
        (adv.unsqueeze(1) < 0) & (lps_varlen < -4.5), torch.full_like(lps_varlen, -4.5), lps_varlen
    )
    loss_varlen = (-(torch.exp(eff_varlen) * adv.unsqueeze(1)) * c_mask.float() / row_denom.unsqueeze(1)).sum()
    loss_varlen.backward()

    eng_tiled = UniversalOVGRPOEngine(m_tiled, vocab_tile=32, force_zero_state=False)
    packed_shapes: list[tuple[int, ...]] = []
    orig_tiled_fwd = eng_tiled.backbone.forward

    def _spy_packed_fwd(*args, **kwargs):
        packed_shapes.append(tuple(kwargs["input_ids"].shape))
        return orig_tiled_fwd(*args, **kwargs)

    with (
        patch.object(eng_tiled, "_can_pack_varlen_rows", return_value=True),
        patch.object(grpo_mod, "_SINGLE_PASS_LOGITS_MAX_BYTES", 1),
        patch.object(eng_tiled.backbone, "forward", side_effect=_spy_packed_fwd),
    ):
        out_tiled = eng_tiled.run_microbatch(
            prompt_ids=p_ids,
            prompt_mask=p_mask,
            completion_ids=c_ids,
            completion_mask=c_mask,
            advantages=adv,
            pg_formulation="prob_weighted",
            offline_row_denom=row_denom,
            min_log_prob=-4.5,
        )
    assert packed_shapes == [(1, 34)], f"Expected packed [1, 34], got {packed_shapes}"
    torch.testing.assert_close(out_tiled["loss"], loss_varlen.detach().float(), atol=1e-5, rtol=1e-4)
    for (name, pr), (_, pe) in zip(m_ref.named_parameters(), m_tiled.named_parameters(), strict=True):
        torch.testing.assert_close(pe.grad, pr.grad, atol=1e-4, rtol=1e-4, msg=f"Packed tiled drift on {name}")

    # Non-contiguous interior hole in mask -> _maybe_build_packed_rows cleanly returns None (2D fallback)!
    hole_c_mask = c_mask.clone()
    hole_c_mask[0, 3] = 0
    assert (
        eng_single._maybe_build_packed_rows(
            input_ids=full_ids,
            attention_mask=torch.cat([p_mask, hole_c_mask], dim=1),
            p_len=8,
            active_c=10,
            comp_bool_trim=hole_c_mask.bool(),
        )
        is None
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
