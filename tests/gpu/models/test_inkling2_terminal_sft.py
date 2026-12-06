#!/usr/bin/env python
"""GPU verification for Inkling-2 Terminal-Max SFT kernels and spine:
1. Document-aware + sliding-window + padded Triton FlashAttention (fwd + bwd) vs eager across B=1 packed & B=3 padded.
2. Fused on-chip NVFP4 and MXFP8 persistent grouped_mm (fwd + bwd_dx) vs dequantize_bank_triton + grouped_mm.
3. End-to-end Inkling2LoopForCausalLM attention-LoRA exact spine (Tier 2, Tier 0, and visit-47 -100 pruning) vs stock."""

from __future__ import annotations

from unittest import mock

import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model

from halo.distributed.expert_parallel.parallelize import apply_ep_layers
from halo.env import env_pinned
from halo.kernels.grouped_mm import fast_grouped_mm
from halo.kernels.inkling2_flash_attention import (
    inkling2_flash_attn,
    inkling2_flash_attn_cached_fwd,
    inkling2_flash_attn_fwd_with_lse,
)
from halo.kernels.lowp.dequant_triton import (
    dequantize_bank_triton,
    fused_lowp_grouped_mm_bwd_dx,
    fused_lowp_grouped_mm_fwd,
    supports_fused_lowp_grouped_mm,
)
from halo.models.attention.inkling2_relative_flex import (
    INKLING2_RELATIVE_FLEX,
    doc_window_bounds,
    register_inkling2_relative_flex,
)
from halo.models.families import inkling2_lora_spine as spine
from halo.models.families.inkling2 import apply_inkling2_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.inkling2 import excite_messages, quantize_release_bank
from tests.common.parallelism import single_process_ep_config
from tests.common.rank_log import log
from tests.common.tiny_models import TINY_MOE_FAMILIES, tiny_family_model

DEV = "cuda"
_LORA_TARGETS = r".*layers\.\d+\.self_attn\.(q_proj|k_proj|v_proj|relative_position_bias|o_proj)\.linear"


def _eager_rpb_sink_attn(q, k, v, rel, sinks, scaling, first_key_idx, valid_kv_mask):
    bsz, h_q, seq_len, _ = q.shape
    n_rep = h_q // k.shape[1]
    kf = k.repeat_interleave(n_rep, dim=1).float()
    vf = v.repeat_interleave(n_rep, dim=1).float()
    qf = q.float()
    scores = torch.matmul(qf, kf.transpose(-2, -1)) * scaling
    idx = torch.arange(seq_len, device=q.device)
    dist = idx[:, None] - idx[None, :]
    rel_ext = rel.shape[-1]
    g_idx = dist.clamp(0, rel_ext - 1)[None, None].expand(bsz, h_q, seq_len, seq_len)
    rb = rel.float().gather(-1, g_idx).masked_fill((dist < 0) | (dist >= rel_ext), 0.0)
    scores = scores + rb
    allowed = (dist >= 0)[None, :, :] & (idx[None, None, :] >= first_key_idx[:, :, None])
    if valid_kv_mask is not None:
        allowed = allowed & (valid_kv_mask[:, None, :] != 0)
    scores = scores.masked_fill(~allowed[:, None, :, :], float("-inf"))
    comb = torch.cat([scores, sinks.float()], dim=-1)
    probs = F.softmax(comb, dim=-1)[..., :-1]
    return torch.matmul(probs, vf).to(q.dtype).transpose(1, 2).contiguous()


def check_triton_flash_doc_window_parity() -> None:
    gen = torch.Generator(device=DEV).manual_seed(101)
    for label, bsz, seq_len, h_q, h_kv, dh, rel_ext, win, packed, padded in (
        ("packed_sliding_hd128", 1, 256, 12, 2, 128, 128, 128, True, False),
        ("packed_full_hd128", 1, 256, 12, 2, 128, 128, None, True, False),
        ("batched_padded_sliding_hd128", 3, 192, 12, 2, 128, 128, 96, False, True),
        ("batched_padded_full_hd64", 2, 160, 8, 2, 64, 64, None, False, True),
    ):
        if packed:
            position_ids = torch.cat(
                [torch.arange(70, device=DEV), torch.arange(110, device=DEV), torch.arange(76, device=DEV)]
            ).unsqueeze(0)
        else:
            position_ids = torch.arange(seq_len, device=DEV).unsqueeze(0)
        pad_mask = None
        if padded:
            pad_mask = torch.ones((bsz, seq_len), device=DEV, dtype=torch.int32)
            pad_mask[1, :19] = 0
            pad_mask[-1, -13:] = 0

        fk, lq, vk = doc_window_bounds(position_ids, pad_mask, win, bsz, seq_len)
        scaling = dh**-0.5

        q0 = torch.randn((bsz, seq_len, h_q, dh), device=DEV, dtype=torch.bfloat16, generator=gen) * 0.5
        k0 = torch.randn((bsz, seq_len, h_kv, dh), device=DEV, dtype=torch.bfloat16, generator=gen) * 0.5
        v0 = torch.randn((bsz, seq_len, h_kv, dh), device=DEV, dtype=torch.bfloat16, generator=gen) * 0.5
        r0 = torch.randn((bsz, seq_len, h_q, rel_ext), device=DEV, dtype=torch.bfloat16, generator=gen) * 0.3
        s0 = torch.randn((bsz, seq_len, h_q), device=DEV, dtype=torch.bfloat16, generator=gen) * 0.3
        do = torch.randn((bsz, seq_len, h_q, dh), device=DEV, dtype=torch.bfloat16, generator=gen) * 0.5

        # Reference eager
        qr, kr, vr, rr, sr = (t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, r0, s0))
        out_ref = _eager_rpb_sink_attn(
            qr.transpose(1, 2),
            kr.transpose(1, 2),
            vr.transpose(1, 2),
            rr.transpose(1, 2),
            sr.transpose(1, 2).unsqueeze(-1),
            scaling,
            fk,
            vk,
        )
        out_ref.backward(do)

        # Triton FlashAttention (direct strided inputs, [B, L, H, D] output)
        qt, kt, vt, rt, st = (t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, r0, s0))
        out_tri = inkling2_flash_attn(
            qt.transpose(1, 2),
            kt.transpose(1, 2),
            vt.transpose(1, 2),
            rt.transpose(1, 2),
            st.transpose(1, 2).unsqueeze(-1),
            scaling,
            sliding_window=win,
            first_key_idx=fk,
            last_query_idx=lq,
            valid_kv_mask=vk,
            return_bhld=False,
        )
        out_tri.backward(do)

        # Cached-forward bridge exactness
        qc, kc, vc, rc, sc = (t.detach().clone().requires_grad_(True) for t in (q0, k0, v0, r0, s0))
        c_out, c_lse = inkling2_flash_attn_fwd_with_lse(
            qc.transpose(1, 2),
            kc.transpose(1, 2),
            vc.transpose(1, 2),
            rc.transpose(1, 2),
            sc.transpose(1, 2).unsqueeze(-1),
            scaling,
            sliding_window=win,
            first_key_idx=fk,
            valid_kv_mask=vk,
            return_bhld=False,
        )
        out_cached = inkling2_flash_attn_cached_fwd(
            qc.transpose(1, 2),
            kc.transpose(1, 2),
            vc.transpose(1, 2),
            rc.transpose(1, 2),
            sc.transpose(1, 2).unsqueeze(-1),
            c_out,
            c_lse,
            scaling,
            sliding_window=win,
            first_key_idx=fk,
            last_query_idx=lq,
            valid_kv_mask=vk,
            return_bhld=False,
        )
        out_cached.backward(do)

        for name, a, b in (
            ("out", out_tri, out_ref),
            ("dq", qt.grad, qr.grad),
            ("dk", kt.grad, kr.grad),
            ("dv", vt.grad, vr.grad),
            ("drel", rt.grad, rr.grad),
            ("dsink", st.grad, sr.grad),
        ):
            cos = F.cosine_similarity(a.float().reshape(-1), b.float().reshape(-1), dim=0).item()
            rel_err = ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-6)).item()
            assert cos > 0.9999 and rel_err < 1.5e-2, f"{label}.{name}: cos={cos:.6f}, rel_err={rel_err:.4e}"
        for a, b in (
            (out_cached, out_tri),
            (qc.grad, qt.grad),
            (kc.grad, kt.grad),
            (vc.grad, vt.grad),
            (rc.grad, rt.grad),
            (sc.grad, st.grad),
        ):
            assert torch.equal(a, b), f"{label}: cached-fwd bridge differed from standard flash_attn"
        log(f"  {label}: flash + cached_fwd parity ok")


def check_fused_lowp_grouped_mm_parity() -> None:
    if torch.cuda.get_device_capability(DEV)[0] < 12:
        log("  Skipping SM120 fused lowp grouped_mm check on pre-SM120 GPU")
        return
    gen = torch.Generator(device=DEV).manual_seed(202)
    e_cnt, n_out, k_in = 16, 256, 256
    for fmt in ("nvfp4", "mxfp8"):
        w_bf16 = torch.randn((e_cnt, n_out, k_in), device=DEV, dtype=torch.bfloat16, generator=gen) * 0.2
        bank, _ = quantize_release_bank(w_bf16.cpu(), fmt)
        data = bank.data.to(DEV)
        scales = bank.scales.to(DEV)
        gscale = None if bank.global_scale is None else bank.global_scale.to(DEV)
        assert supports_fused_lowp_grouped_mm(data, k_in, n_out)

        w_deq = dequantize_bank_triton(data, scales, gscale, fmt)  # [E, N, K]
        for m_avg in (16, 64, 160):
            counts = torch.randint(0, 2 * m_avg, (e_cnt,), device=DEV, dtype=torch.int32, generator=gen)
            counts[0] = 0  # exercise empty expert
            offs = counts.cumsum(0).to(torch.int32)
            m_total = int(offs[-1].item())
            a = torch.randn((m_total, k_in), device=DEV, dtype=torch.bfloat16, generator=gen)
            dy = torch.randn((m_total, n_out), device=DEV, dtype=torch.bfloat16, generator=gen)

            y_ref = fast_grouped_mm(a, w_deq.transpose(1, 2), offs=offs)
            y_fused = fused_lowp_grouped_mm_fwd(a, data, scales, gscale, fmt, offs)
            dx_ref = fast_grouped_mm(dy, w_deq, offs=offs)
            dx_fused = fused_lowp_grouped_mm_bwd_dx(dy, data, scales, gscale, fmt, offs)

            y_err = ((y_fused.float() - y_ref.float()).norm() / y_ref.float().norm().clamp(min=1e-6)).item()
            dx_err = ((dx_fused.float() - dx_ref.float()).norm() / dx_ref.float().norm().clamp(min=1e-6)).item()
            assert y_err < 1e-3 and dx_err < 1e-3, f"{fmt} m_avg={m_avg}: y_err={y_err:.4e}, dx_err={dx_err:.4e}"
        log(f"  {fmt}: fused on-chip fwd + bwd_dx parity ok")


def check_exact_lora_spine_gpu_parity() -> None:
    torch.manual_seed(0)
    model = tiny_family_model(TINY_MOE_FAMILIES["inkling2_loop_text"]).to(device=DEV, dtype=torch.bfloat16)
    excite_messages(model)
    ep_cfg = single_process_ep_config()
    ep_cfg.use_grouped_mm = True
    apply_ep_layers(model, ep_cfg)
    model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, lora_dropout=0.0, target_modules=_LORA_TARGETS))
    with torch.no_grad():
        gen = torch.Generator(device=DEV).manual_seed(303)
        for name, param in model.named_parameters():
            if "lora_B" in name:
                param.normal_(std=0.05, generator=gen)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": True})
    model.train()

    docs = (24, 30, 18)
    seq_len = sum(docs)
    input_ids = torch.randint(3, model.config.vocab_size, (1, seq_len), device=DEV, generator=gen)
    position_ids = torch.cat([torch.arange(n, device=DEV) for n in docs]).unsqueeze(0)
    labels = input_ids.clone()
    labels[:, :20] = -100
    labels[:, 35:50] = -100

    def run_once(use_spine: bool, force_tier0: bool = False):
        model.config._attn_implementation = INKLING2_RELATIVE_FLEX
        model.zero_grad(set_to_none=True)
        with env_pinned("HALO_INKLING2_EXACT_LOOP_SPINE", "1" if use_spine else "0"):
            if force_tier0:
                with mock.patch.object(spine, "_REGIME_B_MIN_TOKENS", 1):
                    loss = model(input_ids=input_ids, labels=labels, position_ids=position_ids, use_cache=False).loss
                    loss.backward()
            else:
                loss = model(input_ids=input_ids, labels=labels, position_ids=position_ids, use_cache=False).loss
                loss.backward()
        grads = {
            n: p.grad.detach().float().clone()
            for n, p in model.named_parameters()
            if p.requires_grad and p.grad is not None
        }
        return loss.detach().float().item(), grads

    ref_loss, ref_grads = run_once(use_spine=False)
    for tag, force_t0 in (("tier2_pruned", False), ("tier0_regime_b", True)):
        got_loss, got_grads = run_once(use_spine=True, force_tier0=force_t0)
        assert abs(got_loss - ref_loss) < 1e-3, f"{tag}: loss {got_loss} vs {ref_loss}"
        assert got_grads.keys() == ref_grads.keys()
        min_cos = 1.0
        for name in ref_grads:
            cos = F.cosine_similarity(got_grads[name].reshape(-1), ref_grads[name].reshape(-1), dim=0).item()
            min_cos = min(min_cos, cos)
        log(f"  {tag}: loss {got_loss:.6f} vs {ref_loss:.6f}, min_grad_cos={min_cos:.6f}")
        assert min_cos > 0.9995, f"{tag}: min_grad_cos={min_cos:.6f}"


@gpu_test_main(exact_world_size=1, prefix="inkling2_terminal_sft", partial_state=False)
def run(ctx) -> dict:
    apply_inkling2_patches()
    register_inkling2_relative_flex()
    checks: dict[str, bool] = {}
    record_check(checks, "triton_flash_doc_window_parity", check_triton_flash_doc_window_parity)
    record_check(checks, "fused_lowp_grouped_mm_parity", check_fused_lowp_grouped_mm_parity)
    record_check(checks, "exact_lora_spine_gpu_parity", check_exact_lora_spine_gpu_parity)
    return {"checks": checks}


if __name__ == "__main__":
    run()
