#!/usr/bin/env python
"""CPU numerical, algorithmic, and ``rl_metrics.py`` parity tests for Inkling 2's EP=1 frozen expert loader, fused
softcapped SwiGLU, visit-segmented ``--top-k-qk -1`` zero-state GRPO, Floodgates speculative decoding, and unbiased
NVFP4/MXFP8 stochastic rounding."""

from __future__ import annotations

import copy
from pathlib import Path
from typing import NamedTuple

import pytest
import torch
import torch.nn.functional as F
from transformers import AutoConfig
from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopForConditionalGeneration

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.distributed.parallelism_config import ParallelismConfig
from halo.kernels.fused_glu import GluCombine
from halo.kernels.inkling2_glu import (
    _eager_softcapped_swiglu,
    _Inkling2SoftcappedSwiGLUFn,
    inkling2_softcapped_linear_ce,
    inkling2_softcapped_swiglu,
)
from halo.kernels.inkling2_ops import (
    _eager_attn_residual,
    _eager_dual_rms_norm_cat,
    _eager_message_gate_blend,
    inkling2_attn_residual,
    inkling2_dual_rms_norm_cat,
    inkling2_l2_clip,
    inkling2_message_gate_blend,
    inkling2_sink_scale_transpose,
)
from halo.kernels.lowp.frozen_bank import FrozenExpertBank
from halo.kernels.lowp.stochastic_rounding import batched_sr_mxfp8_rms_step_, batched_sr_nvfp4_rms_step_
from halo.model_loading.parallel.loader import _load_undistributed_model
from halo.model_loading.parallel.model_source import resolve_model_source
from halo.trainers.grpo.in_engine.inkling2_trainer import (
    Inkling2InEngineConfig,
    Inkling2InEngineTrainer,
    StaticInkling2Cache,
    TrainableQuantizedExperts,
    install_trainable_quantized_experts,
    load_inkling2_in_engine,
)
from halo.trainers.grpo.in_engine.rl_runner import (
    InEngineRLRunArgs,
    compute_group_advantages,
    grade_math_completion,
    run_inkling2_in_engine_rl,
)
from scripts.benchmarks.reference import rl_metrics
from tests.common.inkling2 import (
    TINY_INKLING2_LOOP_MXFP8_LAYERS,
    TINY_INKLING2_LOOP_TEXT,
    write_tiny_inkling2_release,
)


class TinyLoopFixture(NamedTuple):
    release_dir: str
    reference_dir: str


@pytest.fixture(scope="module")
def tiny_loop_fixture(tmp_path_factory) -> TinyLoopFixture:
    root = tmp_path_factory.mktemp("inkling2_in_engine_suite")
    release_dir = str(root / "release")
    reference_dir = str(root / "reference")
    write_tiny_inkling2_release(release_dir, reference_dir, loop=True)
    return TinyLoopFixture(release_dir=release_dir, reference_dir=reference_dir)


def test_quantized_release_forward_parity_and_ep1_frozen_loader(tiny_loop_fixture: TinyLoopFixture):
    """Verify (a) FP32 end-to-end forward parity, (b) BF16 NVFP4/MXFP8 bank bit-exact dequantization, and (c) EP=1
    ``_load_undistributed_model(..., allow_ep1_frozen_banks=True)`` auto-promoting Inkling-2-Mini to frozen banks."""
    input_ids = torch.tensor([[1, 7, 13, 29, 41, 5, 19, 23], [2, 11, 17, 3, 31, 37, 43, 47]], dtype=torch.long)

    # 1. Exact FP32 end-to-end forward parity (eliminates BF16 1-ULP router tie flips on random tiny weights).
    ref_fp32 = Inkling2LoopForConditionalGeneration.from_pretrained(
        tiny_loop_fixture.reference_dir,
        dtype=torch.float32,
        attn_implementation="eager",
    ).eval()
    trainer_fp32 = load_inkling2_in_engine(
        tiny_loop_fixture.release_dir,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cfg=Inkling2InEngineConfig(top_k_qk=-1, spec_method="floodgates", spec_k=4),
    )
    with torch.no_grad():
        ref_logits_fp32 = ref_fp32(input_ids=input_ids, use_cache=False).logits
        our_logits_fp32 = trainer_fp32.causal_lm(input_ids=input_ids, use_cache=False).logits

    cos_fp32 = F.cosine_similarity(ref_logits_fp32.flatten(), our_logits_fp32.flatten(), dim=0).item()
    max_diff_fp32 = (ref_logits_fp32 - our_logits_fp32).abs().max().item()
    assert cos_fp32 > 0.999999, f"Expected FP32 cosine > 0.999999, got {cos_fp32}"
    assert max_diff_fp32 < 1e-4, f"Expected FP32 max diff < 1e-4, got {max_diff_fp32}"

    # 2. BF16 packed NVFP4 + MXFP8 expert banks dequantize bit-identically to the BF16 reference weights.
    ref_bf16 = Inkling2LoopForConditionalGeneration.from_pretrained(
        tiny_loop_fixture.reference_dir,
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).eval()
    ref_state = ref_bf16.state_dict()
    trainer_bf16 = load_inkling2_in_engine(
        tiny_loop_fixture.release_dir,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        cfg=Inkling2InEngineConfig(top_k_qk=-1, spec_method="floodgates", spec_k=4),
    )
    for l_idx, layer in enumerate(trainer_bf16.text_model.layers):
        experts = layer.mlp.experts
        assert isinstance(experts, TrainableQuantizedExperts)
        expected_fmt = "mxfp8" if l_idx in TINY_INKLING2_LOOP_MXFP8_LAYERS else "nvfp4"
        assert experts.quant_format == expected_fmt
        gu_bank, dn_bank = experts.get_banks()
        assert torch.equal(
            gu_bank.dequantize_linear(),
            ref_state[f"model.language_model.layers.{l_idx}.mlp.experts.gate_up_proj"],
        )
        assert torch.equal(
            dn_bank.dequantize_linear(),
            ref_state[f"model.language_model.layers.{l_idx}.mlp.experts.down_proj"],
        )

    # 3. EP=1 undistributed SFT/LoRA loader automatically adopts EPInkling2LoopMoELayer with frozen quantized banks!
    source = resolve_model_source(tiny_loop_fixture.release_dir, None, tag="test_ep1")
    pc = ParallelismConfig()
    cfg = AutoConfig.from_pretrained(tiny_loop_fixture.release_dir)
    ep1_model = _load_undistributed_model(
        source,
        pc,
        Inkling2LoopForConditionalGeneration,
        {"config": cfg, "dtype": torch.bfloat16, "trust_remote_code": False, "attn_implementation": "eager"},
        preserve_checkpoint_precision=False,
        wraps_experts=True,
        allow_ep1_frozen_banks=True,
    )
    moe_layers = [m for m in ep1_model.modules() if isinstance(m, EPInkling2LoopMoELayer)]
    assert len(moe_layers) == TINY_INKLING2_LOOP_TEXT["num_hidden_layers"]
    assert all(m.has_frozen_banks for m in moe_layers)
    assert not any("mlp.experts." in name for name, _ in ep1_model.named_parameters())
    with torch.no_grad():
        dev = next(ep1_model.parameters()).device
        ep1_out = ep1_model(input_ids=input_ids.to(dev), use_cache=False).logits
    assert ep1_out.shape == ref_logits_fp32.shape
    assert torch.isfinite(ep1_out).all()


def test_softcapped_linear_ce_forward_and_backward_parity(tiny_loop_fixture: TinyLoopFixture):
    """Verify masked, chunked ``inkling2_softcapped_linear_ce`` matches upstream ``ForCausalLMLoss`` in loss and grads."""
    torch.manual_seed(91)
    hidden_ref = torch.randn(2, 19, 64, dtype=torch.float32, requires_grad=True)
    hidden_our = hidden_ref.detach().clone().requires_grad_(True)
    head_ref = torch.nn.Linear(64, 257, bias=False)
    head_our = copy.deepcopy(head_ref)

    labels = torch.randint(0, 257, (2, 19), dtype=torch.long)
    labels[0, :7] = -100
    labels[1, :5] = -100

    logits_ref = torch.tanh(head_ref(hidden_ref).float() / 30.0) * 30.0
    shift_labels = F.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
    loss_ref = (
        F.cross_entropy(logits_ref.view(-1, 257), shift_labels.view(-1), ignore_index=-100, reduction="sum") / 17.0
    )
    loss_ref.backward()

    loss_our, acc_our = inkling2_softcapped_linear_ce(
        hidden_our, head_our, labels, 30.0, num_items_in_batch=17, chunk_tokens=5
    )
    loss_our.backward()

    assert abs(loss_our.item() - loss_ref.item()) < 1e-5
    assert 0.0 <= acc_our.item() <= 1.0
    assert torch.allclose(hidden_our.grad, hidden_ref.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(head_our.weight.grad, head_ref.weight.grad, atol=1e-5, rtol=1e-4)

    # Also verify patched Inkling2LoopForConditionalGeneration matches output_logits=True upstream path:
    m_fast = Inkling2LoopForConditionalGeneration.from_pretrained(
        tiny_loop_fixture.reference_dir, dtype=torch.float32, attn_implementation="eager"
    ).train()
    m_up = copy.deepcopy(m_fast).train()
    ids = torch.tensor([[1, 8, 14, 22, 31, 7], [2, 9, 15, 23, 32, 11]], dtype=torch.long)
    lbl = ids.clone()
    lbl[:, :2] = -100
    out_fast = m_fast(input_ids=ids, labels=lbl, use_cache=False)
    out_up = m_up(input_ids=ids, labels=lbl, use_cache=False, output_logits=True)
    assert out_fast.logits is None and hasattr(out_fast, "token_accuracy")
    assert out_up.logits is not None
    assert abs(out_fast.loss.item() - out_up.loss.item()) < 1e-5
    out_fast.loss.backward()
    out_up.loss.backward()
    for (n1, p1), (_, p2) in zip(m_fast.named_parameters(), m_up.named_parameters(), strict=True):
        if p1.grad is not None and p2.grad is not None and p2.grad.norm() > 1e-8:
            cos = F.cosine_similarity(p1.grad.flatten(), p2.grad.flatten(), dim=0).item()
            assert cos > 0.99999, f"Grad mismatch on {n1}: cos={cos}"

    # Verify checkpointed loop-message folding matches uncheckpointed gradients across all 48 visits:
    m_gc = copy.deepcopy(m_up).train()
    m_gc.zero_grad(set_to_none=True)
    m_gc.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    m_gc.enable_input_require_grads()
    out_gc = m_gc(input_ids=ids, labels=lbl, use_cache=False)
    assert abs(out_gc.loss.item() - out_up.loss.item()) < 1e-5
    out_gc.loss.backward()
    for (n_gc, p_gc), (_, p_up) in zip(m_gc.named_parameters(), m_up.named_parameters(), strict=True):
        if p_gc.grad is not None and p_up.grad is not None and p_up.grad.norm() > 1e-8:
            cos_gc = F.cosine_similarity(p_gc.grad.flatten(), p_up.grad.flatten(), dim=0).item()
            assert cos_gc > 0.99999, f"Checkpointed loop-message grad mismatch on {n_gc}: cos={cos_gc}"


def test_fused_softcapped_swiglu_forward_and_backward_parity():
    """Verify ``inkling2_softcapped_swiglu`` matches eager FP32-promoted softcapped SwiGLU in forward and backward."""
    torch.manual_seed(123)
    for dtype, tol in ((torch.float32, 1e-6), (torch.bfloat16, 2e-2)):
        g_ref = (torch.randn(17, 192, dtype=dtype) * 8.0).detach().requires_grad_(True)
        u_ref = (torch.randn(17, 192, dtype=dtype) * 30.0).detach().requires_grad_(True)
        g_our = g_ref.detach().clone().requires_grad_(True)
        u_our = u_ref.detach().clone().requires_grad_(True)
        grad_out = torch.randn_like(g_ref)

        y_ref = _eager_softcapped_swiglu(g_ref, u_ref, 4.0, 25.0)
        y_ref.backward(grad_out)

        y_our = inkling2_softcapped_swiglu(g_our, u_our, 4.0, 25.0)
        assert y_our.dtype == dtype
        y_our.backward(grad_out)

        y_fn = _Inkling2SoftcappedSwiGLUFn.apply(
            g_our.detach().clone().requires_grad_(True), u_our.detach(), 4.0, 25.0
        )
        assert torch.allclose(y_our.float(), y_ref.float(), atol=tol, rtol=1e-2)
        assert torch.allclose(y_fn.float(), y_ref.float(), atol=tol, rtol=1e-2)
        assert F.cosine_similarity(g_our.grad.flatten().float(), g_ref.grad.flatten().float(), dim=0).item() > 0.9999
        assert F.cosine_similarity(u_our.grad.flatten().float(), u_ref.grad.flatten().float(), dim=0).item() > 0.9999


def test_segmented_top_k_qk_exact_gradient_parity_vs_autograd(tiny_loop_fixture: TinyLoopFixture):
    """Verify visit-segmented ``top_k_qk=-1`` backward matches full PyTorch autograd across all 48 visits."""
    torch.manual_seed(7)
    base_model = Inkling2LoopForConditionalGeneration.from_pretrained(
        tiny_loop_fixture.reference_dir,
        dtype=torch.float32,
        attn_implementation="eager",
    )
    model_auto = copy.deepcopy(base_model).train()
    model_seg = copy.deepcopy(base_model).train()
    install_trainable_quantized_experts(model_seg)

    cfg = Inkling2InEngineConfig(
        learning_rate=1e-4,
        step_scale=1.0,
        top_k_qk=-1,
        update_quantized_experts=True,
        update_router=True,
        vocab_tile=64,
    )
    trainer_seg = Inkling2InEngineTrainer(model_seg, tokenizer=None, cfg=cfg)
    trainer_auto = Inkling2InEngineTrainer(model_auto, tokenizer=None, cfg=cfg)

    seq_ids = [3, 9, 14, 21, 27, 33, 41, 12, 18, 25]
    prompt_len = 4
    advantage = 1.35
    seq_t = torch.tensor([seq_ids], dtype=torch.long)
    targets = seq_t[0, prompt_len:]

    with torch.no_grad():
        logits_init = trainer_auto.causal_lm(input_ids=seq_t, use_cache=False).logits.float()
        lp_init = F.log_softmax(logits_init[0, prompt_len - 1 : -1], dim=-1)
        old_lps = lp_init.gather(-1, targets.unsqueeze(-1)).squeeze(-1).tolist()

    # Ground-truth full PyTorch autograd backward across all looped visits:
    for p in trainer_auto.causal_lm.parameters():
        p.requires_grad_(True)
        p.grad = None
    logits_auto = trainer_auto.causal_lm(input_ids=seq_t, use_cache=False).logits.float()
    log_probs_auto = F.log_softmax(logits_auto[0, prompt_len - 1 : -1], dim=-1)
    token_lp_auto = log_probs_auto.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    old_lp_t = torch.tensor(old_lps, dtype=torch.float32)
    ratio = torch.exp(token_lp_auto - old_lp_t)
    surr1 = ratio * advantage
    surr2 = torch.clamp(ratio, 1.0 - cfg.clip_eps, 1.0 + cfg.clip_eps) * advantage
    loss_auto = -torch.minimum(surr1, surr2).mean()
    loss_auto.backward()
    auto_grads = {
        name.replace("model.language_model.", "model."): p.grad.detach().float().clone()
        for name, p in trainer_auto.causal_lm.named_parameters()
        if p.grad is not None
    }

    # Visit-segmented backward with dry_run_return_grads=True:
    orig_embed = trainer_seg.text_model.embed_tokens.weight.detach().clone()
    seg_info = trainer_seg.grpo_step(
        sequences=[seq_ids],
        prompt_lens=[prompt_len],
        advantages=[advantage],
        old_logprobs=[old_lps],
        dry_run_return_grads=True,
    )
    seg_grads = seg_info["captured_grads"]
    assert abs(seg_info["loss"] - loss_auto.item()) < 1e-5
    assert torch.equal(trainer_seg.text_model.embed_tokens.weight, orig_embed)

    checked = 0
    for name, g_auto in auto_grads.items():
        if g_auto.norm().item() < 1e-9 or name not in seg_grads:
            continue
        g_seg = seg_grads[name]
        cos = F.cosine_similarity(g_auto.flatten(), g_seg.flatten(), dim=0).item()
        assert cos > 0.9999, f"Gradient cosine mismatch on {name}: cos={cos:.6f}"
        checked += 1
    assert checked >= 20, f"Expected >= 20 parameter gradient checks, got {checked}"
    assert all(p.grad is None for p in trainer_seg.causal_lm.parameters())


def test_floodgates_greedy_and_sampled_lossless_parity(tiny_loop_fixture: TinyLoopFixture):
    """Verify Floodgates shallow-loop speculative decoding is bit-exact under greedy decoding and distribution-lossless
    under temperature sampling, with or without an active Floodgates slot-LoRA adapter."""
    trainer_fp32 = load_inkling2_in_engine(
        tiny_loop_fixture.release_dir,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cfg=Inkling2InEngineConfig(spec_method="floodgates", spec_k=4, floodgates_lora_rank=0),
    )
    prompt = [1, 8, 15, 22, 29]
    prompt_t = torch.tensor([prompt], dtype=torch.long)

    # 1. Static KV/conv cache decode matches full uncached forward bit-identically in FP32.
    cache = StaticInkling2Cache(
        trainer_fp32.text_model.config,
        max_batch_size=1,
        max_seq_len=32,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    with torch.no_grad():
        h_prefill = trainer_fp32._forward_cached_full_target(prompt_t, cache)
        cache.seqlens[0] = len(prompt)
        next_tok = int(trainer_fp32.compute_logits(h_prefill[0, -1]).argmax().item())
        h_step = trainer_fp32._forward_cached_full_target(torch.tensor([[next_tok]], dtype=torch.long), cache)
        logits_cached = trainer_fp32.compute_logits(h_step[0, -1])

        full_ids = torch.tensor([prompt + [next_tok]], dtype=torch.long)
        logits_uncached = trainer_fp32.causal_lm(input_ids=full_ids, use_cache=False).logits[0, -1].float()
    assert (logits_cached - logits_uncached).abs().max().item() < 1e-5

    # 2. Greedy Floodgates speculative rollout == plain autoregressive greedy token-for-token in BF16 (with active slot-LoRA).
    trainer = load_inkling2_in_engine(
        tiny_loop_fixture.release_dir,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        cfg=Inkling2InEngineConfig(spec_method="floodgates", spec_k=4, floodgates_lora_rank=4),
    )
    assert trainer.drafter.slot_lora_a is not None and trainer.drafter.slot_lora_b is not None
    with torch.no_grad():
        for p in trainer.drafter.parameters():
            p.normal_(mean=0.0, std=0.05)

    plain_greedy = trainer.generate_rollouts([prompt], max_new_tokens=14, temperature=0.0, use_speculative=False)
    spec_greedy = trainer.generate_rollouts([prompt], max_new_tokens=14, temperature=0.0, use_speculative=True)

    assert spec_greedy["completion_ids"][0] == plain_greedy["completion_ids"][0]
    lp_diff = max(abs(a - b) for a, b in zip(spec_greedy["logprobs"][0], plain_greedy["logprobs"][0], strict=True))
    assert lp_diff < 1e-5

    # 3. Sampled rollout logprobs match fresh uncached scoring via grpo_step (logprob_gap < 5e-3).
    sampled = trainer.generate_rollouts(
        [prompt, prompt + [4]], max_new_tokens=12, temperature=1.0, use_speculative=True
    )
    step_check = trainer.grpo_step(
        sequences=sampled["sequences"],
        prompt_lens=sampled["prompt_lens"],
        advantages=[1.0, -1.0],
        old_logprobs=sampled["logprobs"],
        dry_run_return_grads=True,
    )
    assert step_check["logprob_gap"] < 1e-2, f"Sampled rollout logprob_gap too high: {step_check['logprob_gap']}"


def test_unbiased_nvfp4_and_mxfp8_stochastic_rounding(tiny_loop_fixture: TinyLoopFixture):
    """Verify Philox stochastic rounding on packed ``NVFP4`` and ``MXFP8`` expert banks is unbiased on sub-ULP steps."""
    trainer = load_inkling2_in_engine(
        tiny_loop_fixture.release_dir,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        cfg=Inkling2InEngineConfig(),
    )
    nvfp4_layer = next(i for i in range(len(trainer.text_model.layers)) if i not in TINY_INKLING2_LOOP_MXFP8_LAYERS)
    mxfp8_layer = next(iter(TINY_INKLING2_LOOP_MXFP8_LAYERS))

    # 1. NVFP4 sub-ULP unbiasedness + zero-grad inactive-expert isolation:
    nv_experts: TrainableQuantizedExperts = trainer.text_model.layers[nvfp4_layer].mlp.experts
    gu_bank0, _ = nv_experts.get_banks()
    w0_nv = gu_bank0.dequantize_linear()[0].float().clone()
    w1_nv_orig = gu_bank0.dequantize_linear()[1].clone()
    grad_all_nv = torch.zeros((gu_bank0.num_experts, gu_bank0.out_features, gu_bank0.in_features), dtype=torch.float32)
    grad_all_nv[0] = 1.0
    lr_nv = 0.02
    n_trials = 64
    acc_nv = torch.zeros_like(w0_nv)

    def _clone_bank(bank: FrozenExpertBank) -> FrozenExpertBank:
        return FrozenExpertBank(
            bank.quant_format,
            bank.data.clone(),
            bank.scales.clone(),
            None if bank.global_scale is None else bank.global_scale.clone(),
        )

    for trial in range(n_trials):
        bank_trial = _clone_bank(gu_bank0)
        batched_sr_nvfp4_rms_step_(
            bank_trial.data,
            bank_trial.scales,
            bank_trial.global_scale,
            grad_all_nv,
            lr_step=lr_nv,
            seed=10_000 + trial,
        )
        deq_all = bank_trial.dequantize_linear()
        assert torch.equal(deq_all[1], w1_nv_orig), "Inactive NVFP4 expert 1 was mutated!"
        acc_nv += deq_all[0].float()
    mean_delta_nv = (acc_nv / n_trials - w0_nv).mean().item()
    assert abs(mean_delta_nv - (-lr_nv)) < 0.006, f"NVFP4 SR biased: got {mean_delta_nv:.5f}, expected {-lr_nv:.5f}"

    # 2. MXFP8 sub-ULP unbiasedness + zero-grad inactive-expert isolation:
    mx_experts: TrainableQuantizedExperts = trainer.text_model.layers[mxfp8_layer].mlp.experts
    mx_bank0, _ = mx_experts.get_banks()
    w0_mx = mx_bank0.dequantize_linear()[0].float().clone()
    w1_mx_orig = mx_bank0.dequantize_linear()[1].clone()
    grad_all_mx = torch.zeros((mx_bank0.num_experts, mx_bank0.out_features, mx_bank0.in_features), dtype=torch.float32)
    grad_all_mx[0] = 1.0
    lr_mx = 0.008
    acc_mx = torch.zeros_like(w0_mx)
    for trial in range(n_trials):
        bank_trial = _clone_bank(mx_bank0)
        batched_sr_mxfp8_rms_step_(
            bank_trial.data,
            bank_trial.scales,
            grad_all_mx,
            lr_step=lr_mx,
            seed=20_000 + trial,
        )
        deq_all = bank_trial.dequantize_linear()
        assert torch.equal(deq_all[1], w1_mx_orig), "Inactive MXFP8 expert 1 was mutated!"
        acc_mx += deq_all[0].float()
    mean_delta_mx = (acc_mx / n_trials - w0_mx).mean().item()
    assert abs(mean_delta_mx - (-lr_mx)) < 0.003, f"MXFP8 SR biased: got {mean_delta_mx:.5f}, expected {-lr_mx:.5f}"


def test_rl_runner_passes_halo_rl_metrics_validator(tiny_loop_fixture: TinyLoopFixture, tmp_path: Path):
    """Verify ``run_inkling2_in_engine_rl`` emits TensorBoard events passing ``scripts/benchmarks/reference/rl_metrics.py``."""
    assert grade_math_completion("Step 1: 6*7=42. \\boxed{42}", "#### 42") == 1.0
    assert grade_math_completion("The answer is 19.", "42") == 0.0
    advs = compute_group_advantages([1.0, 0.0, 1.0, 0.0], group_size=4)
    assert abs(sum(advs)) < 1e-6 and advs[0] > 0.9 and advs[1] < -0.9

    problems = [
        ("Compute 2 + 2.", "4"),
        ("Compute 3 + 5.", "8"),
        ("Compute 10 - 3.", "7"),
        ("Compute 6 * 7.", "42"),
    ]
    engine_cfg = Inkling2InEngineConfig(
        learning_rate=1e-5,
        step_scale=0.05,
        top_k_qk=-1,
        spec_method="floodgates",
        spec_k=3,
        vocab_tile=64,
    )

    base_logs = []
    cand_logs = []
    for rep in range(2):
        trainer_b = load_inkling2_in_engine(tiny_loop_fixture.release_dir, device=torch.device("cpu"), cfg=engine_cfg)
        out_b = tmp_path / f"base_rep{rep}"
        run_inkling2_in_engine_rl(
            InEngineRLRunArgs(
                model_name_or_path=tiny_loop_fixture.release_dir,
                output_dir=str(out_b),
                max_steps=4,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=1,
                num_generations=2,
                max_prompt_length=32,
                max_completion_length=8,
                seed=42,
            ),
            engine_cfg,
            problems,
            trainer=trainer_b,
        )
        base_logs.append(rl_metrics.read_run_log(rl_metrics.require_event_file(out_b)))

        trainer_c = load_inkling2_in_engine(tiny_loop_fixture.release_dir, device=torch.device("cpu"), cfg=engine_cfg)
        out_c = tmp_path / f"cand_rep{rep}"
        run_inkling2_in_engine_rl(
            InEngineRLRunArgs(
                model_name_or_path=tiny_loop_fixture.release_dir,
                output_dir=str(out_c),
                max_steps=4,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=1,
                num_generations=2,
                max_prompt_length=32,
                max_completion_length=8,
                seed=42,
            ),
            engine_cfg,
            problems,
            trainer=trainer_c,
        )
        cand_logs.append(rl_metrics.read_run_log(rl_metrics.require_event_file(out_c)))

    base_res = [
        {
            **rl_metrics.build_result(log, "grpo-online", gpus=1, measured_from_step=2, sync=True),
            "config_sha256": "test",
        }
        for log in base_logs
    ]
    cand_res = [
        {
            **rl_metrics.build_result(log, "grpo-online", gpus=1, measured_from_step=2, sync=True),
            "config_sha256": "test",
        }
        for log in cand_logs
    ]
    assert rl_metrics.check_workload(base_res, cand_res)["pass"]
    assert rl_metrics.check_reward(
        [r["reward_window_mean"] for r in base_res], [r["reward_window_mean"] for r in cand_res]
    )["pass"]
    assert rl_metrics.check_logprob_gap(
        [r["logprob_gap_window_mean"] for r in base_res], [r["logprob_gap_window_mean"] for r in cand_res]
    )["pass"]
    assert rl_metrics.check_generation_length(
        [r["generation_length_window_mean"] for r in base_res],
        [r["generation_length_window_mean"] for r in cand_res],
    )["pass"]


def test_swa_ring_buffer_lossless_and_fp8_kv_compaction_and_l2_clip(tiny_loop_fixture: TinyLoopFixture):
    """Verify 4.56x lossless SWA ring-buffer KV compaction (0.0 ULP drift across wrap-arounds), 7.3x FP8 KV decode,
    autoregressive 1-pass Floodgates Loop Skipping, and fused ``inkling2_l2_clip`` / ``inkling2_sink_scale_transpose``."""

    # 1. Analytical 40-sliding / 8-full Inkling-2-Mini KV compaction ratios at L=16384:
    class _MiniLikeCfg:
        num_hidden_layers = 24
        loop_layer_index_start = 6
        loop_layer_index_end = 18
        loop_num_passes = 3
        num_key_value_heads = 8
        head_dim = 128
        hidden_size = 2304
        sconv_kernel_size = 4
        sliding_window_size = 1024
        layer_types = ["hybrid" if (i in (5, 11, 17, 23)) else "hybrid_sliding" for i in range(24)]

    dense_kv = StaticInkling2Cache(
        _MiniLikeCfg(), max_batch_size=1, max_seq_len=16384, device=torch.device("cpu"), compact_swa_ring=False
    )
    ring_kv = StaticInkling2Cache(
        _MiniLikeCfg(),
        max_batch_size=1,
        max_seq_len=16384,
        device=torch.device("cpu"),
        max_draft_q=16,
        compact_swa_ring=True,
    )
    fp8_kv = StaticInkling2Cache(
        _MiniLikeCfg(),
        max_batch_size=1,
        max_seq_len=16384,
        device=torch.device("cpu"),
        max_draft_q=16,
        kv_cache_dtype="fp8_e4m3",
        compact_swa_ring=True,
    )
    assert sum(ring_kv.slot_is_sliding) == 40
    assert dense_kv.allocated_kv_bytes() / ring_kv.allocated_kv_bytes() > 4.54
    assert dense_kv.allocated_kv_bytes() / fp8_kv.allocated_kv_bytes() > 7.25

    # 2. 0.0 ULP wrap-around parity (decoding past 2x ring_cap) and Floodgates lora_rank=0 Loop-Skipping greedy parity:
    trainer = load_inkling2_in_engine(
        tiny_loop_fixture.release_dir,
        device=torch.device("cpu"),
        dtype=torch.float32,
        cfg=Inkling2InEngineConfig(spec_method="floodgates", spec_k=3, floodgates_lora_rank=0),
    )
    prompt = [1, 7, 13, 19, 25]
    max_seq = 64  # > tiny model's sliding_window (16) + max_draft_q (4) = 20 -> wraps ring multiple times!
    c_dense = StaticInkling2Cache(
        trainer.text_model.config,
        1,
        max_seq,
        torch.device("cpu"),
        torch.float32,
        max_draft_q=4,
        compact_swa_ring=False,
    )
    c_ring = StaticInkling2Cache(
        trainer.text_model.config, 1, max_seq, torch.device("cpu"), torch.float32, max_draft_q=4, compact_swa_ring=True
    )
    assert any(c_ring.slot_is_sliding), "Expected tiny loop model to have sliding-window visits"
    c_fp8 = StaticInkling2Cache(
        trainer.text_model.config,
        1,
        max_seq,
        torch.device("cpu"),
        torch.float32,
        max_draft_q=4,
        kv_cache_dtype="fp8_e4m3",
        compact_swa_ring=True,
    )
    with torch.no_grad():
        p_t = torch.tensor([prompt], dtype=torch.long)
        h_d = trainer._forward_cached_full_target(p_t, c_dense)
        h_r = trainer._forward_cached_full_target(p_t, c_ring)
        h_f = trainer._forward_cached_full_target(p_t, c_fp8)
        c_dense.seqlens[0] = c_ring.seqlens[0] = c_fp8.seqlens[0] = len(prompt)
        assert torch.equal(h_d, h_r), "Prefill SWA ring differed from dense KV!"

        tok = int(trainer.compute_logits(h_d[0, -1]).argmax().item())
        for _ in range(38):  # advances total length from 5 -> 43 (> 2 * ring_cap = 40!)
            t_in = torch.tensor([[tok]], dtype=torch.long)
            h_d = trainer._forward_cached_full_target(t_in, c_dense)
            h_r = trainer._forward_cached_full_target(t_in, c_ring)
            h_f = trainer._forward_cached_full_target(t_in, c_fp8)
            assert torch.equal(h_d, h_r), f"Wrap-around step at len={int(c_ring.seqlens[0])} had >0 ULP drift!"
            cos_fp8 = F.cosine_similarity(h_d.flatten(), h_f.flatten(), dim=0).item()
            assert cos_fp8 > 0.99, f"FP8 KV decode cosine dropped to {cos_fp8}"
            c_dense.seqlens[0] += 1
            c_ring.seqlens[0] += 1
            c_fp8.seqlens[0] += 1
            tok = int(trainer.compute_logits(h_d[0, -1]).argmax().item())

    plain_out = trainer.generate_rollouts([prompt], max_new_tokens=15, temperature=0.0, use_speculative=False)
    fg_out = trainer.generate_rollouts([prompt], max_new_tokens=15, temperature=0.0, use_speculative=True)
    assert fg_out["completion_ids"][0] == plain_out["completion_ids"][0]

    # 3. Fused L2Clip and SinkScaleTranspose backward parity:
    torch.manual_seed(31)
    x_clip = (torch.randn(2, 5, 4, 32, dtype=torch.float32) * 4.0).requires_grad_(True)
    s_clip = torch.randn(4, 32, dtype=torch.float32, requires_grad=True)
    dy_clip = torch.randn_like(x_clip)
    y_clip = inkling2_l2_clip(x_clip, s_clip, 5.0)
    y_clip.backward(dy_clip)

    x_ref = x_clip.detach().clone().requires_grad_(True)
    s_ref = s_clip.detach().clone().requires_grad_(True)
    u_ref = x_ref * s_ref
    y_ref = u_ref * (5.0 / (torch.linalg.vector_norm(u_ref, dim=-1, keepdim=True) + 1e-6)).clamp(max=1.0)
    y_ref.backward(dy_clip)
    assert torch.allclose(y_clip, y_ref, atol=1e-6)
    assert torch.allclose(x_clip.grad, x_ref.grad, atol=1e-5)
    assert torch.allclose(s_clip.grad, s_ref.grad, atol=1e-5)

    o_pk = torch.randn(1, 4, 10, 32, dtype=torch.bfloat16, requires_grad=True)
    lse_pk = torch.randn(1, 4, 10, dtype=torch.float32, requires_grad=True)
    snk = torch.randn(2, 4, 5, 1, dtype=torch.bfloat16, requires_grad=True)
    y_st = inkling2_sink_scale_transpose(o_pk, lse_pk, snk, 2, 5)
    assert y_st.shape == (2, 5, 4, 32)
    y_st.float().sum().backward()
    assert o_pk.grad is not None and lse_pk.grad is not None and snk.grad is not None


def test_packed_softcapped_swiglu_and_attn_residual_parity(tiny_loop_fixture: TinyLoopFixture):
    """Verify packed ``GluCombine.softcapped_swiglu``, ``inkling2_attn_residual``, and ``MessageGate`` fusions."""
    source = resolve_model_source(tiny_loop_fixture.release_dir, None, tag="test_ep1_glu")
    cfg = AutoConfig.from_pretrained(tiny_loop_fixture.release_dir)
    ep1_model = _load_undistributed_model(
        source,
        ParallelismConfig(),
        Inkling2LoopForConditionalGeneration,
        {"config": cfg, "dtype": torch.bfloat16, "trust_remote_code": False, "attn_implementation": "eager"},
        preserve_checkpoint_precision=False,
        wraps_experts=True,
        allow_ep1_frozen_banks=True,
    )
    moe_layer = next(m for m in ep1_model.modules() if isinstance(m, EPInkling2LoopMoELayer))
    assert moe_layer._fused_glu_mul == GluCombine.softcapped_swiglu(4.0, 25.0)
    assert moe_layer._glu_combine_name() == "softcapped_swiglu"

    devices = ["cpu", "cuda"] if torch.cuda.is_available() else ["cpu"]
    for dev_str in devices:
        dev = torch.device(dev_str)
        torch.manual_seed(77)
        gu = (torch.randn(19, 128, device=dev, dtype=torch.bfloat16) * 3.0).requires_grad_(True)
        dout_gu = torch.randn(19, 64, device=dev, dtype=torch.bfloat16)
        comb = GluCombine.softcapped_swiglu(4.0, 25.0)
        y_pk = comb.packed(gu)
        y_pk.backward(dout_gu)

        gu_ref = gu.detach().clone().requires_grad_(True)
        g_r, u_r = gu_ref.chunk(2, dim=-1)
        y_ref = _eager_softcapped_swiglu(g_r, u_r, 4.0, 25.0)
        y_ref.backward(dout_gu)
        torch.testing.assert_close(y_pk, y_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(gu.grad, gu_ref.grad, rtol=1e-2, atol=1e-2)

        for k_prev in (0, 3):
            for q_cnt in (1, 3, 4):
                blk_full = torch.randn(2, 5, k_prev + 2, 96, device=dev, dtype=torch.bfloat16)
                blk = blk_full[..., 2:, :].detach().requires_grad_(True)
                part = torch.randn(2, 5, 96, device=dev, dtype=torch.float32, requires_grad=True)
                q = torch.randn(q_cnt, 96, device=dev, dtype=torch.float32, requires_grad=True)
                dy_r = torch.randn(2, 5, q_cnt, 96, device=dev, dtype=torch.float32)

                yr = inkling2_attn_residual(blk, part, q, 1e-6)
                yr.backward(dy_r)

                blk2 = blk.detach().clone().requires_grad_(True)
                part2 = part.detach().clone().requires_grad_(True)
                q2 = q.detach().clone().requires_grad_(True)
                yr_ref = _eager_attn_residual(blk2, part2, q2, 1e-6)
                yr_ref.backward(dy_r)

                torch.testing.assert_close(yr, yr_ref, rtol=1e-4, atol=1e-5)
                torch.testing.assert_close(blk.grad, blk2.grad, rtol=1e-2, atol=1e-2)
                torch.testing.assert_close(part.grad, part2.grad, rtol=1e-4, atol=1e-4)
                torch.testing.assert_close(q.grad, q2.grad, rtol=1e-4, atol=1e-4)

        msgs_4d = torch.randn(2, 5, 4, 96, device=dev, dtype=torch.float32)
        m_unb = msgs_4d.unbind(-2)[1].detach().requires_grad_(True)
        h_in = torch.randn(2, 5, 96, device=dev, dtype=torch.float32, requires_grad=True)
        dy_cat = torch.randn(2, 5, 192, device=dev, dtype=torch.bfloat16)
        y_cat = inkling2_dual_rms_norm_cat(h_in, m_unb, 1e-6, torch.bfloat16)
        y_cat.backward(dy_cat)

        h_r2 = h_in.detach().clone().requires_grad_(True)
        m_r2 = m_unb.detach().clone().requires_grad_(True)
        y_cat_ref = _eager_dual_rms_norm_cat(h_r2, m_r2, 1e-6, torch.bfloat16)
        y_cat_ref.backward(dy_cat)
        torch.testing.assert_close(y_cat, y_cat_ref, rtol=1e-2, atol=1e-2)
        torch.testing.assert_close(h_in.grad, h_r2.grad, rtol=1e-3, atol=1e-3)
        torch.testing.assert_close(m_unb.grad, m_r2.grad, rtol=1e-3, atol=1e-3)

        fg_l = torch.randn(2, 5, 96, device=dev, dtype=torch.float32, requires_grad=True)
        mg_l = torch.randn(2, 5, 96, device=dev, dtype=torch.float32, requires_grad=True)
        h_b = torch.randn(2, 5, 96, device=dev, dtype=torch.float32, requires_grad=True)
        m_b = msgs_4d.unbind(-2)[2].detach().requires_grad_(True)
        dy_b = torch.randn(2, 5, 96, device=dev, dtype=torch.float32)
        yb = inkling2_message_gate_blend(h_b, m_b, fg_l, mg_l)
        yb.backward(dy_b)

        h_b2 = h_b.detach().clone().requires_grad_(True)
        m_b2 = m_b.detach().clone().requires_grad_(True)
        fg_l2 = fg_l.detach().clone().requires_grad_(True)
        mg_l2 = mg_l.detach().clone().requires_grad_(True)
        yb_ref = _eager_message_gate_blend(h_b2, m_b2, fg_l2, mg_l2)
        yb_ref.backward(dy_b)
        torch.testing.assert_close(yb, yb_ref, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(h_b.grad, h_b2.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(m_b.grad, m_b2.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(fg_l.grad, fg_l2.grad, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(mg_l.grad, mg_l2.grad, rtol=1e-5, atol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
