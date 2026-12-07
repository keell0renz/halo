#!/usr/bin/env python
"""Equivalence and invariant tests for UniversalSFTEngine, UniversalOVGRPOEngine, and BF16 Philox stochastic rounding."""

from __future__ import annotations

import copy

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lowp.stochastic_rounding import stochastic_rms_step_bf16_
from halo.trainers.grpo.in_engine.universal_ov_grpo import UniversalOVGRPOEngine
from halo.trainers.sft_in_engine import UniversalSFTEngine


def _build_tiny_qwen3() -> Qwen3ForCausalLM:
    torch.manual_seed(1234)
    cfg = Qwen3Config(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    return Qwen3ForCausalLM(cfg).float()


def test_universal_sft_engine_matches_autograd_loss_and_gradients():
    model_ref = _build_tiny_qwen3()
    model_eng = copy.deepcopy(model_ref)

    torch.manual_seed(7)
    input_ids = torch.randint(0, 96, (2, 9), dtype=torch.long)
    labels = input_ids.clone()
    labels[:, :3] = LABEL_IGNORE_INDEX

    ref_out = model_ref(input_ids=input_ids, labels=labels)
    ref_out.loss.backward()

    engine = UniversalSFTEngine(model_eng, vocab_tile=32)
    engine.refresh_trainability()
    eng_out = engine.run_microbatch(inputs={"input_ids": input_ids, "labels": labels})

    torch.testing.assert_close(eng_out["loss"], ref_out.loss.detach(), atol=1e-5, rtol=1e-4)
    checked = 0
    for (name, p_ref), (_, p_eng) in zip(model_ref.named_parameters(), model_eng.named_parameters(), strict=True):
        if p_ref.grad is not None:
            assert p_eng.grad is not None, f"missing gradient on {name}"
            torch.testing.assert_close(p_eng.grad, p_ref.grad, atol=1e-4, rtol=1e-4)
            checked += 1
    assert checked > 5


def test_universal_ov_grpo_engine_matches_autograd_and_short_circuits_zero_variance():
    model_ref = _build_tiny_qwen3()
    model_eng = copy.deepcopy(model_ref)

    torch.manual_seed(19)
    prompt_ids = torch.randint(0, 96, (2, 4), dtype=torch.long)
    prompt_mask = torch.ones_like(prompt_ids)
    comp_ids = torch.randint(0, 96, (2, 5), dtype=torch.long)
    comp_mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.long)
    advantages = torch.tensor([1.25, -1.25], dtype=torch.float32)

    # Exact autograd reference for reinforce GRPO loss on detach-ratio=1
    full_ids = torch.cat([prompt_ids, comp_ids], dim=1)
    full_mask = torch.cat([prompt_mask, comp_mask], dim=1)
    logits = model_ref(input_ids=full_ids, attention_mask=full_mask).logits[:, 3:-1, :]
    logps_ref = F.log_softmax(logits, dim=-1).gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)
    per_tok = -advantages.unsqueeze(1) * logps_ref * comp_mask.float()
    denom = comp_mask.float().sum(dim=1).clamp_min(1.0)
    loss_ref = (per_tok.sum(dim=1) / denom).mean()
    loss_ref.backward()

    engine = UniversalOVGRPOEngine(model_eng, vocab_tile=32)
    engine.refresh_trainability()
    out = engine.run_microbatch(
        prompt_ids=prompt_ids,
        prompt_mask=prompt_mask,
        completion_ids=comp_ids,
        completion_mask=comp_mask,
        advantages=advantages,
        loss_type="grpo",
    )

    torch.testing.assert_close(
        out["logps_2d"] * comp_mask.float(), logps_ref.detach() * comp_mask.float(), atol=1e-5, rtol=1e-4
    )
    for (name, p_ref), (_, p_eng) in zip(model_ref.named_parameters(), model_eng.named_parameters(), strict=True):
        if p_ref.grad is not None:
            assert p_eng.grad is not None, f"missing GRPO gradient on {name}"
            torch.testing.assert_close(p_eng.grad, p_ref.grad, atol=1e-4, rtol=1e-4)

    # Zero-variance advantages must short-circuit all layer VJPs and accumulate zero gradient.
    model_eng.zero_grad(set_to_none=True)
    zero_adv = torch.zeros(2, dtype=torch.float32)
    _ = engine.run_microbatch(
        prompt_ids=prompt_ids,
        prompt_mask=prompt_mask,
        completion_ids=comp_ids,
        completion_mask=comp_mask,
        advantages=zero_adv,
        loss_type="grpo",
    )
    assert all(p.grad is None or float(p.grad.abs().max()) == 0.0 for p in model_eng.parameters())


def test_stochastic_rms_step_bf16_unbiased_and_tracks_dirty_experts():
    base = torch.ones((4, 64), dtype=torch.bfloat16)
    grad = torch.zeros((4, 64), dtype=torch.bfloat16)
    grad[1] = 1.0  # only expert 1 carries non-zero gradient; rms(grad) = 0.5 -> delta[1] = -2 * lr_step
    lr_step = 0.001  # sub-ULP step at magnitude 1.0 (BF16 ULP at 1.0 is 1/128 = 0.0078125; 2*lr_step = 0.002)

    # Zero-step leaves tensor and flags untouched
    w_zero = base.clone()
    flag_zero = torch.zeros(1, dtype=torch.int32)
    exp_zero = torch.zeros(4, dtype=torch.int32)
    stochastic_rms_step_bf16_(
        w_zero,
        torch.zeros_like(grad),
        lr_step=0.0,
        seed=42,
        changed_flag_out=flag_zero,
        per_expert_changed_out=exp_zero,
    )
    assert int(flag_zero.item()) == 0
    assert exp_zero.tolist() == [0, 0, 0, 0]
    assert torch.equal(w_zero, base)

    # Monte Carlo expectation over seeds matches exact FP32 update and marks strictly expert 1 dirty
    acc = torch.zeros(64, dtype=torch.float64)
    trials = 512
    saw_flip = False
    for s in range(trials):
        w = base.clone()
        flag = torch.zeros(1, dtype=torch.int32)
        exp_flags = torch.zeros(4, dtype=torch.int32)
        stochastic_rms_step_bf16_(
            w,
            grad,
            lr_step=lr_step,
            seed=1000 + s,
            changed_flag_out=flag,
            per_expert_changed_out=exp_flags,
        )
        assert exp_flags[0].item() == 0 and exp_flags[2].item() == 0 and exp_flags[3].item() == 0
        assert torch.equal(w[0], base[0]) and torch.equal(w[2], base[2]) and torch.equal(w[3], base[3])
        flipped = not torch.equal(w[1], base[1])
        assert int(flag.item()) == int(flipped)
        assert int(exp_flags[1].item()) == int(flipped)
        saw_flip = saw_flip or flipped
        acc += w[1].double()

    assert saw_flip
    empirical_mean = float((acc / trials).mean().item())
    expected_target = 1.0 - 2.0 * lr_step  # grad[1]=1, rms=0.5 => grad/rms=2.0 => -lr_step * 2.0
    assert abs(empirical_mean - expected_target) < 4e-4, f"{empirical_mean} vs {expected_target}"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
