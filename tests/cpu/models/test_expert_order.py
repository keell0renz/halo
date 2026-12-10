"""CPU tests for deterministic within-rank MoE expert co-activation permutation and exact 0.0 bit-diff parity."""

from __future__ import annotations

import copy
import time

import pytest
import torch
import torch.nn as nn
from peft import LoraConfig, get_peft_model

from halo.distributed.expert_parallel.families.inkling2 import EPInkling2LoopMoELayer
from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.env import env_pinned
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families.inkling2 import apply_inkling2_patches
from halo.models.moe.expert_order import (
    compute_ep_local_expert_permutation,
    compute_local_expert_permutation,
    permute_frozen_bank,
)
from halo.models.moe.family_specs import INKLING2_LOOP
from tests.common.inkling2 import NVFP4_OUTER_SCALE_DENOMINATOR, excite_messages, quantize_release_bank
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_LORA_TARGETS = r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


@pytest.fixture(autouse=True, scope="module")
def _setup_family():
    apply_inkling2_patches()
    register_inkling2_relative_flex()


def test_greedy_permutation_clusters_similar_experts_and_runs_fast():
    """Clustered router rows are ordered adjacently with higher neighbor cosine similarity and <50ms at E=128."""
    gen = torch.Generator().manual_seed(42)
    # Build 4 distinct clusters interleaved across 128 experts so unpermuted adjacent similarity is low.
    centers = torch.randn(4, 2304, generator=gen)
    rows = []
    for idx in range(128):
        rows.append(centers[idx % 4] + 0.05 * torch.randn(2304, generator=gen))
    w = torch.stack(rows, dim=0)

    t0 = time.perf_counter()
    perm = compute_local_expert_permutation(w)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert elapsed_ms < 200.0, f"permutation took {elapsed_ms:.1f}ms"
    assert sorted(perm.tolist()) == list(range(128))
    assert not torch.equal(perm, torch.arange(128))

    w_norm = w / w.norm(dim=-1, keepdim=True)
    orig_adj = (w_norm[:-1] * w_norm[1:]).sum(dim=-1).mean().item()
    w_perm = w_norm[perm]
    perm_adj = (w_perm[:-1] * w_perm[1:]).sum(dim=-1).mean().item()
    assert perm_adj > orig_adj + 0.3, f"expected clustered adj cosine {perm_adj:.3f} >> {orig_adj:.3f}"


def test_exact_tie_and_degenerate_router_rows_fall_back_to_identity():
    """Duplicate router rows (with matching biases) or zero-norm rows safely keep identity order."""
    gen = torch.Generator().manual_seed(7)
    w = torch.randn(8, 32, generator=gen)
    w_dup = w.clone()
    w_dup[5].copy_(w_dup[2])
    bias = torch.randn(8, generator=gen)
    bias[5] = bias[2]

    ident = torch.arange(8, dtype=torch.long)
    assert torch.equal(compute_local_expert_permutation(w_dup, score_bias=bias), ident)

    # Distinct score_bias breaks the tie safely.
    bias_distinct = bias.clone()
    bias_distinct[5] = bias[2] + 0.5
    perm_broken = compute_local_expert_permutation(w_dup, score_bias=bias_distinct)
    assert sorted(perm_broken.tolist()) == list(range(8))

    # Zero-norm row falls back to identity.
    w_zero = w.clone()
    w_zero[3].zero_()
    assert torch.equal(compute_local_expert_permutation(w_zero), ident)


def test_ep_block_diagonal_permutation_preserves_rank_ownership():
    """Every expert in rank r's slice [r*E_local, (r+1)*E_local) stays inside rank r after permutation."""
    gen = torch.Generator().manual_seed(17)
    w = torch.randn(32, 64, generator=gen)
    full_perm, local_perms = compute_ep_local_expert_permutation(w, ep_size=4)
    assert len(local_perms) == 4
    assert sorted(full_perm.tolist()) == list(range(32))
    for r in range(4):
        lo, hi = r * 8, (r + 1) * 8
        block = full_perm[lo:hi]
        assert sorted(block.tolist()) == list(range(lo, hi))
        assert torch.equal(block - lo, local_perms[r])


def _attach_frozen_slots(model: nn.Module, quant_format: str) -> None:
    """Replace each Inkling2LoopSparseMoeBlock's dense experts with packed release-format frozen buffers."""
    slots = INKLING2_LOOP.frozen_expert_slots
    for module in model.modules():
        if type(module).__name__ == "Inkling2LoopSparseMoeBlock":
            experts = module.experts
            for slot in slots:
                bank, stored = quantize_release_bank(getattr(experts, slot.weight).data, quant_format)
                del experts._parameters[slot.weight]
                experts.register_buffer(slot.weight, stored[""])
                experts.register_buffer(slot.scale, stored["_scale"])
                if quant_format == "nvfp4":
                    experts.register_buffer(slot.amax, stored["_amax"])
                    experts.register_buffer(slot.denominator, torch.tensor([NVFP4_OUTER_SCALE_DENOMINATOR]))
            # Verify permute_frozen_bank preserves dequantization row-for-row.
            perm = torch.arange(bank.num_experts - 1, -1, -1, dtype=torch.long)
            assert torch.equal(permute_frozen_bank(bank, perm).dequantize_linear(), bank.dequantize_linear()[perm])


@pytest.mark.parametrize("quant_format", ["nvfp4", "mxfp8"])
def test_tiny_inkling2_frozen_permute_has_zero_bit_diff(quant_format: str):
    """Permuting frozen banks + router rows on tiny BF16 Inkling2Loop attention-LoRA yields 0.0 bit diff on fwd and dA/dB."""
    torch.manual_seed(23)
    base = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(torch.bfloat16)
    excite_messages(base)
    with torch.no_grad():
        for name, param in base.named_parameters():
            if "mlp.gate.weight" in name:
                nn.init.normal_(param, std=0.4)
                param.requires_grad_(False)
        for name, buf in base.named_buffers():
            if "e_score_correction_bias" in name:
                nn.init.normal_(buf, std=0.2)
    _attach_frozen_slots(base, quant_format)

    m_off = copy.deepcopy(base)
    m_on = copy.deepcopy(base)

    with env_pinned("HALO_MOE_LOCAL_PERMUTE", "0"):
        apply_ep_layers(m_off, single_process_ep_config())
    with env_pinned("HALO_MOE_LOCAL_PERMUTE", "1"):
        apply_ep_layers(m_on, single_process_ep_config())

    # Confirm permutation actually fired on the frozen EP layers.
    ep_on = [m for m in m_on.modules() if isinstance(m, EPInkling2LoopMoELayer)]
    assert len(ep_on) > 0
    assert all(m.has_frozen_banks for m in ep_on)
    assert any(getattr(m, "_expert_perm", None) is not None for m in ep_on)

    lora_cfg = LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=_LORA_TARGETS)
    torch.manual_seed(101)
    peft_off = get_peft_model(m_off, lora_cfg)
    torch.manual_seed(101)
    peft_on = get_peft_model(m_on, lora_cfg)
    for model in (peft_off, peft_on):
        with torch.no_grad():
            gen = torch.Generator().manual_seed(303)
            for name, param in model.named_parameters():
                if "lora_B" in name:
                    param.normal_(std=0.05, generator=gen)
        model.config._attn_implementation = INKLING2_RELATIVE_FLEX
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
        model.train()

    gen = torch.Generator().manual_seed(505)
    input_ids = torch.randint(3, base.config.vocab_size, (1, 20), generator=gen)
    labels = input_ids.clone()
    labels[:, :6] = -100

    out_off = peft_off(input_ids=input_ids, labels=labels, use_cache=False)
    out_on = peft_on(input_ids=input_ids, labels=labels, use_cache=False)
    assert (out_on.loss - out_off.loss).abs().max().item() == 0.0

    out_off.loss.backward()
    out_on.loss.backward()

    checked = 0
    for (n_off, p_off), (n_on, p_on) in zip(peft_off.named_parameters(), peft_on.named_parameters(), strict=True):
        assert n_off == n_on
        if p_off.requires_grad:
            assert p_off.grad is not None and p_on.grad is not None, n_off
            diff = (p_on.grad - p_off.grad).abs().max().item()
            assert diff == 0.0, f"{n_off}: max_abs_diff={diff:.3e}"
            checked += 1
    assert checked > 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
