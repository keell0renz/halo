#!/usr/bin/env python
"""Forward and backward parity tests for fused Triton GptOss sink-carrying FlashAttention."""

from __future__ import annotations

import torch
from transformers import GptOssConfig, GptOssForCausalLM

from halo.kernels.gptoss_sink_attn import _eager_sink_attention, gptoss_sink_flash_attention
from halo.models.families.gpt_oss import apply_gpt_oss_patches
from tests.common.harness import gpu_test_main


def _check_kernel_cell(
    sliding_window: int | None,
    has_padding: bool,
    train_sinks: bool,
) -> dict[str, bool]:
    torch.manual_seed(42)
    device = torch.device("cuda")
    bsz, h_q, h_kv, seq_len, dim = 2, 16, 2, 197, 64
    scale = dim**-0.5

    q_ref = torch.randn((bsz, h_q, seq_len, dim), device=device, dtype=torch.bfloat16, requires_grad=True)
    k_ref = torch.randn((bsz, h_kv, seq_len, dim), device=device, dtype=torch.bfloat16, requires_grad=True)
    v_ref = torch.randn((bsz, h_kv, seq_len, dim), device=device, dtype=torch.bfloat16, requires_grad=True)
    s_ref = torch.randn((h_q,), device=device, dtype=torch.bfloat16, requires_grad=train_sinks)

    q_tri = q_ref.detach().clone().requires_grad_(True)
    k_tri = k_ref.detach().clone().requires_grad_(True)
    v_tri = v_ref.detach().clone().requires_grad_(True)
    s_tri = s_ref.detach().clone().requires_grad_(train_sinks)

    valid_mask = None
    if has_padding:
        valid_mask = torch.ones((bsz, seq_len), device=device, dtype=torch.int32)
        valid_mask[0, :19] = 0
        valid_mask[1, 155:] = 0

    out_ref = _eager_sink_attention(q_ref, k_ref, v_ref, s_ref, valid_mask, scale, sliding_window)
    out_tri = gptoss_sink_flash_attention(q_tri, k_tri, v_tri, s_tri, valid_mask, scale, sliding_window)
    torch.testing.assert_close(out_tri, out_ref, atol=2e-2, rtol=2e-2)

    grad_out = torch.randn_like(out_ref)
    if has_padding:
        grad_out = grad_out * valid_mask[:, :, None, None].to(grad_out.dtype)
    (out_ref * grad_out).sum().backward()
    (out_tri * grad_out).sum().backward()

    torch.testing.assert_close(q_tri.grad, q_ref.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(k_tri.grad, k_ref.grad, atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(v_tri.grad, v_ref.grad, atol=3e-2, rtol=3e-2)
    if train_sinks:
        torch.testing.assert_close(s_tri.grad, s_ref.grad, atol=3e-2, rtol=3e-2)

    tag = f"sw{sliding_window or 'full'}_pad{int(has_padding)}_sinkgrad{int(train_sinks)}"
    return {f"{tag}_fwd_bwd_parity": True}


def _check_model_patch_under_gc() -> dict[str, bool]:
    import os  # noqa: PLC0415

    torch.manual_seed(7)
    device = torch.device("cuda")
    cfg_kwargs = {
        "hidden_size": 256,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 8,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "num_local_experts": 4,
        "num_experts_per_tok": 4,
        "vocab_size": 256,
        "sliding_window": 64,
        "layer_types": ["sliding_attention", "full_attention"],
    }
    apply_gpt_oss_patches()

    ref_cfg = GptOssConfig(**cfg_kwargs, attn_implementation="flex_attention")
    tri_cfg = GptOssConfig(**cfg_kwargs, attn_implementation="flex_attention")

    model_ref = GptOssForCausalLM(ref_cfg).to(device=device, dtype=torch.bfloat16)
    with torch.no_grad():
        for layer in model_ref.model.layers:
            layer.self_attn.sinks.normal_()
    model_tri = GptOssForCausalLM(tri_cfg).to(device=device, dtype=torch.bfloat16)
    model_tri.load_state_dict(model_ref.state_dict())
    model_ref.gradient_checkpointing_enable()
    model_tri.gradient_checkpointing_enable()

    input_ids = torch.randint(0, 256, (2, 140), device=device)
    attention_mask = torch.ones((2, 140), device=device, dtype=torch.long)
    attention_mask[1, 110:] = 0
    valid = attention_mask.bool()

    prev = os.environ.get("HALO_GPTOSS_TRITON_SINK_ATTN")
    try:
        os.environ["HALO_GPTOSS_TRITON_SINK_ATTN"] = "0"
        logits_ref = model_ref(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        loss_ref = logits_ref[valid].float().pow(2).mean()
        loss_ref.backward()

        os.environ["HALO_GPTOSS_TRITON_SINK_ATTN"] = "1"
        logits_tri = model_tri(input_ids=input_ids, attention_mask=attention_mask, use_cache=False).logits
        loss_tri = logits_tri[valid].float().pow(2).mean()
        loss_tri.backward()
    finally:
        if prev is None:
            os.environ.pop("HALO_GPTOSS_TRITON_SINK_ATTN", None)
        else:
            os.environ["HALO_GPTOSS_TRITON_SINK_ATTN"] = prev

    torch.testing.assert_close(logits_tri[valid], logits_ref[valid], atol=3e-2, rtol=3e-2)
    torch.testing.assert_close(
        model_tri.model.embed_tokens.weight.grad,
        model_ref.model.embed_tokens.weight.grad,
        atol=4e-2,
        rtol=4e-2,
    )
    return {"model_patch_gc_fwd_bwd_parity": True}


@gpu_test_main(exact_world_size=1, prefix="gptoss_sink_attn")
def run(_ctx) -> dict:
    checks: dict[str, bool] = {}
    for sliding_window in (None, 128):
        for has_padding in (False, True):
            for train_sinks in (False, True):
                checks.update(_check_kernel_cell(sliding_window, has_padding, train_sinks))
    checks.update(_check_model_patch_under_gc())
    return {"checks": checks}


if __name__ == "__main__":
    run()
