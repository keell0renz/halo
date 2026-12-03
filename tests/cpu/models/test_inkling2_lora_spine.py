"""CPU parity tests for the Inkling-2-Mini VRAM-adaptive zero-recompute LoRA spine and visit-47 zero-cotangent pruning."""

from __future__ import annotations

from unittest import mock

import pytest
import torch
from peft import LoraConfig, get_peft_model

from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.env import env_pinned
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX, register_inkling2_relative_flex
from halo.models.families import inkling2_lora_spine as spine
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.inkling2 import excite_messages
from tests.common.parallelism import single_process_ep_config
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

_LORA_TARGETS = r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


@pytest.fixture(autouse=True, scope="module")
def _setup_family():
    apply_inkling2_patches()
    register_inkling2_relative_flex()


def _build_lora_model(*, use_ep: bool = True):
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"])
    excite_messages(model)
    if use_ep:
        apply_ep_layers(model, single_process_ep_config())
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=_LORA_TARGETS))
    # Initialize lora_B non-zero so LoRA gradients flow into every upstream layer on step 1.
    with torch.no_grad():
        gen = torch.Generator().manual_seed(7)
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.05, generator=gen)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()
    return model


def _loss_and_grads(model, input_ids, labels, *, attn_impl: str, **kwargs):
    model.config._attn_implementation = attn_impl
    model.zero_grad(set_to_none=True)
    out = model(input_ids=input_ids, labels=labels, use_cache=False, **kwargs)
    out.loss.backward()
    grads = {n: p.grad.detach().clone() for n, p in model.named_parameters() if p.requires_grad and p.grad is not None}
    return out.loss.detach().clone(), grads


def _assert_grads_close(got: dict[str, torch.Tensor], ref: dict[str, torch.Tensor], *, tol: float = 1e-4) -> None:
    assert got.keys() == ref.keys(), sorted(got.keys() ^ ref.keys())
    assert len(got) > 0
    for name in sorted(ref):
        denom = ref[name].abs().max().clamp(min=1e-6)
        gap = ((got[name] - ref[name]).abs().max() / denom).item()
        assert gap < tol, f"{name}: rel gap {gap:.3e} >= {tol:.3e}"


@pytest.mark.parametrize("use_ep", [True, False], ids=["ep_grouped", "stock_moe"])
def test_exact_lora_spine_matches_eager_on_packed_row_with_masked_labels(use_ep):
    model = _build_lora_model(use_ep=use_ep)
    gen = torch.Generator().manual_seed(11)
    docs = (12, 17, 7)
    seq_len = sum(docs)
    input_ids = torch.randint(3, model.config.vocab_size, (1, seq_len), generator=gen)
    position_ids = torch.cat([torch.arange(n) for n in docs]).unsqueeze(0)
    labels = input_ids.clone()
    # Mask ~50% of tokens to -100 to exercise visit-47 zero-cotangent pruning.
    labels[:, :10] = -100
    labels[:, 18:27] = -100

    with env_pinned("HALO_INKLING2_EXACT_LOOP_SPINE", "0"):
        ref_loss, ref_grads = _loss_and_grads(
            model, input_ids, labels, attn_impl="eager", position_ids=position_ids
        )

    with env_pinned("HALO_INKLING2_EXACT_LOOP_SPINE", "1"):
        spine_loss, spine_grads = _loss_and_grads(
            model, input_ids, labels, attn_impl=INKLING2_RELATIVE_FLEX, position_ids=position_ids
        )

    torch.testing.assert_close(spine_loss, ref_loss, rtol=1e-4, atol=1e-4)
    _assert_grads_close(spine_grads, ref_grads, tol=2e-4)


def test_exact_lora_spine_matches_eager_on_left_padded_batch():
    model = _build_lora_model(use_ep=True)
    gen = torch.Generator().manual_seed(13)
    input_ids = torch.randint(3, model.config.vocab_size, (2, 24), generator=gen)
    attention_mask = torch.ones_like(input_ids)
    attention_mask[1, :6] = 0
    labels = input_ids.clone()
    labels[attention_mask == 0] = -100
    labels[0, :12] = -100

    with env_pinned("HALO_INKLING2_EXACT_LOOP_SPINE", "0"):
        ref_loss, ref_grads = _loss_and_grads(
            model, input_ids, labels, attn_impl="eager", attention_mask=attention_mask
        )

    with env_pinned("HALO_INKLING2_EXACT_LOOP_SPINE", "1"):
        spine_loss, spine_grads = _loss_and_grads(
            model, input_ids, labels, attn_impl=INKLING2_RELATIVE_FLEX, attention_mask=attention_mask
        )

    torch.testing.assert_close(spine_loss, ref_loss, rtol=1e-4, atol=1e-4)
    _assert_grads_close(spine_grads, ref_grads, tol=2e-4)


def test_exact_lora_spine_regime_b_tier0_matches_eager():
    model = _build_lora_model(use_ep=True)
    gen = torch.Generator().manual_seed(19)
    input_ids = torch.randint(3, model.config.vocab_size, (1, 20), generator=gen)
    labels = input_ids.clone()
    labels[:, :8] = -100

    with env_pinned("HALO_INKLING2_EXACT_LOOP_SPINE", "0"):
        ref_loss, ref_grads = _loss_and_grads(model, input_ids, labels, attn_impl="eager")

    with (
        env_pinned("HALO_INKLING2_EXACT_LOOP_SPINE", "1"),
        mock.patch.object(spine, "_REGIME_B_MIN_TOKENS", 1),
    ):
        tier0_loss, tier0_grads = _loss_and_grads(model, input_ids, labels, attn_impl=INKLING2_RELATIVE_FLEX)

    torch.testing.assert_close(tier0_loss, ref_loss, rtol=1e-4, atol=1e-4)
    _assert_grads_close(tier0_grads, ref_grads, tol=2e-4)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
