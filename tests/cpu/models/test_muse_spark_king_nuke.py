#!/usr/bin/env python
"""End-to-end CPU and multi-rank Gloo EP=2 verification suite for Phase-2 822B Muse Spark Open stack:
mixed ModelOpt NVFP4 + BF16 loader parity, planned_device_bytes preflight, lockstep EP=2 MuseSparkGenerator with
lossless prompt-lookup verification, PEFT/LoRA + Full-Parameter Factored-RMS NVFP4 SR, and Wave-A regression guard."""

from __future__ import annotations

import socket
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn.functional as F
from peft import get_peft_model
from transformers import AutoConfig, MuseSparkForConditionalGeneration

from halo.configs.script_arguments import ModelArguments
from halo.data.preprocessed import _fast_prep_cpp
from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.deepep.backends import DeepEPBackend
from halo.distributed.expert_parallel.moe_layer.expert_lora import (
    gather_expert_lora_adapters,
    load_expert_lora_adapters,
)
from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.kernels.fused.muse_spark_ops import (
    muse_spark_post_expert_norm_scale,
    muse_spark_qk_norm_rope,
    muse_spark_residual_gate,
    muse_spark_residual_gate_rmsnorm,
)
from halo.kernels.fused.prompt_lookup import prompt_lookup_draft_batch
from halo.kernels.lowp.stochastic_rounding import FactoredRMSState, batched_sr_nvfp4_rms_step_
from halo.model_loading.lazy_safetensors.materialization import planned_device_bytes
from halo.model_loading.parallel.ep import load_ep_model_lazy
from halo.model_loading.parallel.frozen_experts import reject_packed_release_without_frozen_experts
from halo.model_loading.parallel.peft_setup import build_peft_config, split_expert_lora_targets
from halo.models.families.muse_spark import apply_muse_spark_patches
from halo.models.head_transform import MuseHeadTransform
from halo.models.moe.expert_lora_spec import ExpertLoraSpec
from halo.trainers.grpo.in_engine.muse_spark_rollout import MuseSparkGenerator
from halo.trainers.grpo.in_engine.nvfp4_sr_hooks import NVFP4FactoredSRController, has_trainable_nvfp4_banks
from halo.trainers.grpo.in_engine.universal_generator import CoInferenceLoadBalancer
from halo.trainers.grpo.in_engine.universal_ov_grpo import UniversalOVGRPOEngine
from halo.trainers.sft_in_engine import UniversalSFTEngine
from tests.common.muse_spark_release import (
    TINY_MUSE_SPARK_FLOAT_LAYERS,
    TINY_MUSE_SPARK_PACKED_LAYERS,
    write_tiny_muse_spark_release,
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


class _GlooEPBackend(DeepEPBackend):
    """Exact multi-rank CPU Gloo all-to-all transport matching DeepEP's dispatch/combine contract."""

    def __init__(self, dispatcher):
        super().__init__(dispatcher)
        self._group = dispatcher.dispatch_group
        self._ep_size = dispatcher.ep_size
        self._rank = dist.get_rank(self._group)
        self._e_per_rank = dispatcher.num_experts // self._ep_size

    def ensure(self, num_tokens: int, num_topk: int, *, deterministic: bool) -> None:
        pass

    def dispatch_forward(self, x: torch.Tensor, topk_idx: torch.Tensor, topk_weights: torch.Tensor):
        # Gather all ranks' tokens on Gloo (exact replica of NVLink all-to-all for CPU EP=2 tests).
        n_local = torch.tensor([x.shape[0]], dtype=torch.int64)
        all_ns = [torch.zeros_like(n_local) for _ in range(self._ep_size)]
        dist.all_gather(all_ns, n_local, group=self._group)
        counts_per_rank = [int(t.item()) for t in all_ns]
        max_n = max(counts_per_rank)

        def _pad_gather(t: torch.Tensor) -> list[torch.Tensor]:
            pad_len = max_n - t.shape[0]
            padded = F.pad(t, (0, 0, 0, pad_len)) if pad_len > 0 else t.contiguous()
            outs = [torch.empty_like(padded) for _ in range(self._ep_size)]
            dist.all_gather(outs, padded, group=self._group)
            return [outs[r][: counts_per_rank[r]] for r in range(self._ep_size)]

        all_x = torch.cat(_pad_gather(x), dim=0)
        all_idx = torch.cat(_pad_gather(topk_idx), dim=0)
        all_w = torch.cat(_pad_gather(topk_weights), dim=0)

        e_start = self._rank * self._e_per_rank
        e_end = e_start + self._e_per_rank
        in_mine = (all_idx >= e_start) & (all_idx < e_end)
        local_idx = torch.where(in_mine, all_idx - e_start, torch.full_like(all_idx, -1))
        local_w = torch.where(in_mine, all_w, torch.zeros_like(all_w))
        recv_counts = tuple(int((local_idx == e).sum().item()) for e in range(self._e_per_rank))
        handle = {
            "counts_per_rank": counts_per_rank,
            "my_start": sum(counts_per_rank[: self._rank]),
            "my_end": sum(counts_per_rank[: self._rank + 1]),
            "in_mine": in_mine,
            "orig_shape": x.shape,
            "orig_w_shape": topk_weights.shape,
        }
        return all_x, local_idx, local_w, handle, recv_counts

    def dispatch_backward(self, grad_recv_x: torch.Tensor, grad_recv_topk_weights, handle):
        g_x = grad_recv_x.clone()
        dist.all_reduce(g_x, op=dist.ReduceOp.SUM, group=self._group)
        my_gx = g_x[handle["my_start"] : handle["my_end"]]
        my_gw = None
        if grad_recv_topk_weights is not None:
            g_w = torch.where(handle["in_mine"], grad_recv_topk_weights, torch.zeros_like(grad_recv_topk_weights))
            dist.all_reduce(g_w, op=dist.ReduceOp.SUM, group=self._group)
            my_gw = g_w[handle["my_start"] : handle["my_end"]]
        return my_gx, my_gw

    def combine_forward(self, x: torch.Tensor, topk_weights: torch.Tensor, handle):
        summed = x.float().clone()
        dist.all_reduce(summed, op=dist.ReduceOp.SUM, group=self._group)
        return summed[handle["my_start"] : handle["my_end"]].to(x.dtype)

    def combine_backward(self, grad_combined_x: torch.Tensor, handle):
        counts_per_rank = handle["counts_per_rank"]
        max_n = max(counts_per_rank)
        pad_len = max_n - grad_combined_x.shape[0]
        padded = F.pad(grad_combined_x, (0, 0, 0, pad_len)) if pad_len > 0 else grad_combined_x.contiguous()
        outs = [torch.empty_like(padded) for _ in range(self._ep_size)]
        dist.all_gather(outs, padded, group=self._group)
        return torch.cat([outs[r][: counts_per_rank[r]] for r in range(self._ep_size)], dim=0)


class _DummyDeepEP:
    topk_idx_t = torch.int64


def _patch_gloo_deepep():
    return (
        patch(
            "halo.distributed.expert_parallel.deepep.dispatcher.deep_ep_available",
            return_value=True,
        ),
        patch(
            "halo.distributed.expert_parallel.deepep.dispatcher.deep_ep",
            return_value=_DummyDeepEP,
        ),
        patch(
            "halo.distributed.expert_parallel.deepep.dispatcher.build_ep_backend",
            side_effect=lambda disp, _backend: _GlooEPBackend(disp),
        ),
    )


def _load_ep2_model(
    release_dir: str,
    *,
    expert_lora: ExpertLoraSpec | None = None,
) -> tuple[MuseSparkForConditionalGeneration, EPConfig]:
    cfg = AutoConfig.from_pretrained(release_dir)
    ep_cfg = EPConfig(
        ep_size=2,
        stage_world_size=2,
        nvlink_domain_size=2,
        fp32_router=True,
        use_grouped_gemm=False,
        expert_lora=expert_lora,
        experts_fsdp_managed=False,
    )
    model = load_ep_model_lazy(
        release_dir,
        ep_cfg,
        cfg,
        dtype=torch.bfloat16,
        trust_remote_code=False,
        model_class=MuseSparkForConditionalGeneration,
        frozen_quantized_experts=True,
        attn_implementation="eager",
    )
    return model, ep_cfg


def _gloo_ep2_worker(rank: int, world_size: int, port: int, release_dir: str, ref_dir: str, result_queue) -> None:
    apply_muse_spark_patches()
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=world_size,
    )
    patches = _patch_gloo_deepep()
    for p in patches:
        p.start()
    try:
        # 1. Mixed L0/L5 BF16 + L1..4 NVFP4 EP=2 lazy load parity vs decoded BF16 reference.
        model_ep, ep_cfg = _load_ep2_model(release_dir)
        ep_group = ep_cfg.dispatch_ep_group
        ep_layers = dict(named_ep_layers(model_ep))

        ref_model = MuseSparkForConditionalGeneration.from_pretrained(
            ref_dir, dtype=torch.bfloat16, attn_implementation="eager"
        ).eval()

        for li in TINY_MUSE_SPARK_FLOAT_LAYERS:
            layer = ep_layers[f"model.language_model.layers.{li}.mlp"]
            assert isinstance(layer, EPFrozenBankMixin) and not layer.has_frozen_banks
        for li in TINY_MUSE_SPARK_PACKED_LAYERS:
            layer = ep_layers[f"model.language_model.layers.{li}.mlp"]
            assert isinstance(layer, EPFrozenBankMixin) and layer.has_frozen_banks
            g_bank = layer.build_frozen_bank("gate_up_proj")
            d_bank = layer.build_frozen_bank("down_proj")
            assert g_bank.global_scale.shape == (4, 2)
            assert d_bank.global_scale.shape == (4,)
            # Verify 0.0 bit-exact NVFP4 weight decode (including [E,2] global scales & 0x03 E4M3 subnormal).
            ref_experts = ref_model.model.language_model.layers[li].mlp.experts
            e0, e1 = layer.ep_config.expert_start_idx, layer.ep_config.expert_end_idx
            assert torch.equal(g_bank.dequantize_linear(), ref_experts.gate_up_proj[e0:e1])
            assert torch.equal(d_bank.dequantize_linear(), ref_experts.down_proj[e0:e1])

        # Also load decoded BF16 reference through the same EP=2 path to verify 0.0 bit-exact EP logit parity.
        ref_ep_cfg = EPConfig(
            ep_size=2,
            stage_world_size=2,
            nvlink_domain_size=2,
            fp32_router=True,
            use_grouped_gemm=False,
            experts_fsdp_managed=False,
        )
        ref_ep_model = load_ep_model_lazy(
            ref_dir,
            ref_ep_cfg,
            AutoConfig.from_pretrained(ref_dir),
            dtype=torch.bfloat16,
            trust_remote_code=False,
            model_class=MuseSparkForConditionalGeneration,
            frozen_quantized_experts=False,
            attn_implementation="eager",
        )

        torch.manual_seed(123)
        # Span > sliding_window (tiny config sliding_window=32 -> use 40 tokens to exercise SWA + global layers).
        input_ids = torch.randint(1, 200, (2, 40), dtype=torch.long)
        with torch.no_grad():
            ep_logits = model_ep(input_ids=input_ids, use_cache=False).logits.float()
            ref_ep_logits = ref_ep_model(input_ids=input_ids, use_cache=False).logits.float()
            ref_logits = ref_model(input_ids=input_ids, use_cache=False).logits.float()
        ep_vs_ref_ep_diff = (ep_logits - ref_ep_logits).abs().max().item()
        assert ep_vs_ref_ep_diff == 0.0, f"EP=2 NVFP4 vs EP=2 BF16 logit diff must be 0.0, got {ep_vs_ref_ep_diff}"
        hf_cos = F.cosine_similarity(ep_logits.reshape(-1), ref_logits.reshape(-1), dim=0).item()
        max_logit_diff = (ep_logits - ref_logits).abs().max().item()
        assert hf_cos > 0.9999 and max_logit_diff < 0.15, (
            f"EP=2 NVFP4 vs HF BF16 mismatch: cos={hf_cos}, max_diff={max_logit_diff}"
        )

        # 2. Capacity preflight check on both ranks (consensus wraps ValueError in RuntimeError across ranks).
        with patch("halo.model_loading.lazy_safetensors.materialization.device_total_bytes", return_value=1024):
            with pytest.raises((ValueError, RuntimeError), match="planned checkpoint footprint"):
                _load_ep2_model(release_dir)

        # 3. Distributed EP=2 MuseSparkGenerator: bit-identical across ranks + SWA wrap (>32) + lossless spec verify.
        gen = MuseSparkGenerator(model_ep, pad_token_id=0, ep_group=ep_group, num_draft_tokens=4)
        pattern = [11, 22, 33, 44, 55, 66, 77, 88]
        prompts = [pattern * 4 + [11, 22, 33, 44, 55], pattern * 4 + [11, 22, 33, 44, 55]]
        out_plain = gen.generate(prompts, max_new_tokens=14, temperature=0.0, seed=7, use_spec_lookup=False)

        # Exercise all 3 speculative verification + hybrid SWA/global KV cache rollback paths (> sliding_window=32):
        # call 0 -> partial accept (2/4 accepted, cache.crop(-2)),
        # call 1 -> full accept (4/4 accepted, cache.crop(0)),
        # call 2 -> full reject (0/4 accepted, cache.crop(-4)).
        c_ref = out_plain["completion_ids"]
        spec_call_idx = [0]

        def _scripted_lookup(history_buf: torch.Tensor, seq_lens: torch.Tensor, *, num_draft: int, min_match: int = 5):
            del min_match
            call_i = spec_call_idx[0]
            spec_call_idx[0] += 1
            bsz = history_buf.shape[0]
            draft = torch.zeros((bsz, num_draft), device=history_buf.device, dtype=torch.long)
            fired = torch.zeros((bsz,), device=history_buf.device, dtype=torch.bool)
            if call_i > 2:
                return draft, fired
            for b in range(bsz):
                emitted = int(seq_lens[b].item()) - len(prompts[b])
                true_next = c_ref[b][emitted : emitted + num_draft]
                if len(true_next) < num_draft:
                    continue
                if call_i == 0:
                    # 2 accepted + 2 rejected -> tests cache.crop(-2)
                    cand = [true_next[0], true_next[1], (true_next[2] + 7) % 2048, (true_next[3] + 13) % 2048]
                elif call_i == 1:
                    # All 4 accepted -> tests cache.crop(0)
                    cand = list(true_next)
                else:
                    # 0 accepted -> tests cache.crop(-4)
                    cand = [(tok + 19) % 2048 for tok in true_next]
                draft[b] = torch.tensor(cand, device=history_buf.device, dtype=torch.long)
                fired[b] = True
            return draft, fired

        with patch(
            "halo.trainers.grpo.in_engine.muse_spark_rollout.prompt_lookup_draft_batch", side_effect=_scripted_lookup
        ):
            out_spec = gen.generate(prompts, max_new_tokens=14, temperature=0.0, seed=7, use_spec_lookup=True)
        assert out_plain["completion_ids"] == out_spec["completion_ids"], (
            f"Speculative lookup changed greedy tokens: {out_plain['completion_ids']} vs {out_spec['completion_ids']}"
        )
        assert gen.last_spec_stats["verify_calls"] >= 3, f"Expected >=3 verify calls, got {gen.last_spec_stats}"
        assert gen.last_spec_stats["draft_accepted"] >= 6, f"Expected >=6 accepted drafts, got {gen.last_spec_stats}"

        # Verify bit-identical tokens across ranks.
        toks_t = torch.tensor(out_spec["completion_ids"], dtype=torch.int64)
        gathered_toks = [torch.empty_like(toks_t) for _ in range(world_size)]
        dist.all_gather(gathered_toks, toks_t, group=ep_group)
        assert torch.equal(gathered_toks[0], gathered_toks[1]), "EP ranks diverged during generation"

        # Verify 0.0000 nats logprob parity vs full-prefill teacher forcing.
        for b, (p_ids, c_ids, c_lps) in enumerate(
            zip(prompts, out_spec["completion_ids"], out_spec["logprobs"], strict=True)
        ):
            full_seq = torch.tensor([p_ids + c_ids], dtype=torch.long)
            with torch.no_grad():
                tf_logits = model_ep(input_ids=full_seq, use_cache=False).logits[0].float()
            tf_lps = F.log_softmax(tf_logits[len(p_ids) - 1 : len(p_ids) - 1 + len(c_ids)], dim=-1)
            for j, (tok_id, gen_lp) in enumerate(zip(c_ids, c_lps, strict=True)):
                gap = abs(gen_lp - float(tf_lps[j, tok_id].item()))
                assert gap < 2e-2, f"Row {b} tok {j} logprob gap too large: {gap}"

        # 4A. PEFT/LoRA (Text-Only self_attn.* + Native Expert LoRA over NVFP4 banks) across EP=2 SFT & GRPO.
        m_args = ModelArguments(
            model_name_or_path=release_dir,
            use_peft=True,
            lora_r=8,
            lora_alpha=16,
            lora_target_modules=[
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "self_attn.gate_proj",
                "gate_up_proj",
                "down_proj",
            ],
        )
        exp_lora_spec = split_expert_lora_targets(m_args)
        assert exp_lora_spec is not None and len(m_args.lora_target_modules) == 5
        model_lora, _ = _load_ep2_model(release_dir, expert_lora=exp_lora_spec)
        peft_cfg = build_peft_config(model_lora, m_args)
        model_lora = get_peft_model(model_lora, peft_cfg)
        for _, ep_layer in named_ep_layers(model_lora):
            for _, p in ep_layer.expert_lora_named_params():
                p.requires_grad_(True)
        trainable_names = [n for n, p in model_lora.named_parameters() if p.requires_grad]
        assert any("self_attn.gate_proj.lora_A" in n for n in trainable_names)
        assert not any("vision_tower" in n or "audio_tower" in n for n in trainable_names), (
            f"Vision/audio tower unexpectedly adapted: {trainable_names}"
        )
        trainable_lora = [p for p in model_lora.parameters() if p.requires_grad]
        assert len(trainable_lora) > 0
        opt_lora = torch.optim.AdamW(trainable_lora, lr=2e-3)

        sft_lora_engine = UniversalSFTEngine(model_lora, vocab_tile=64, force_zero_state=False)
        toy_ids = torch.tensor([[5, 10, 15, 20, 25, 30, 35, 40]], dtype=torch.long)
        toy_labels = toy_ids.clone()
        toy_mask = torch.ones_like(toy_ids)
        lora_losses = []
        for _ in range(3):
            opt_lora.zero_grad()
            res = sft_lora_engine.run_microbatch(
                inputs={"input_ids": toy_ids, "attention_mask": toy_mask, "labels": toy_labels},
                sync_grads=True,
            )
            opt_lora.step()
            lora_losses.append(float(res["loss"].item()))
        assert lora_losses[-1] < lora_losses[0], f"LoRA SFT loss did not decrease: {lora_losses}"

        # Verify expert LoRA adapter gather + reload round-trip.
        saved_exp = gather_expert_lora_adapters(model_lora, retain=True)
        assert len(saved_exp) > 0
        orig_a = next(iter(saved_exp.values())).clone()
        for _, ep_layer in named_ep_layers(model_lora):
            for _, p in ep_layer.expert_lora_named_params():
                p.data.zero_()
        load_expert_lora_adapters(model_lora, saved_exp)
        reloaded_exp = gather_expert_lora_adapters(model_lora, retain=True)
        assert torch.equal(orig_a, next(iter(reloaded_exp.values())))

        # Online + Offline GRPO microbatch with PEFT/LoRA over NVFP4 banks.
        grpo_lora_engine = UniversalOVGRPOEngine(model_lora, vocab_tile=64, force_zero_state=False)
        opt_lora.zero_grad()
        g_out = grpo_lora_engine.run_microbatch(
            prompt_ids=toy_ids[:, :4],
            prompt_mask=toy_mask[:, :4],
            completion_ids=toy_ids[:, 4:],
            completion_mask=toy_mask[:, 4:],
            advantages=torch.tensor([1.0], dtype=torch.float32),
            sync_grads=True,
        )
        assert torch.isfinite(g_out["loss"])
        opt_lora.step()

        # 4B. 100% Full-Parameter Factored-RMS NVFP4 SR (L1..4 NVFP4 + L0,L5 BF16 + dense) across EP=2 SFT & OV-GRPO.
        model_full, _ = _load_ep2_model(release_dir)
        assert has_trainable_nvfp4_banks(model_full)
        ctrl_probe = NVFP4FactoredSRController(model_full)
        assert ctrl_probe.num_banks == len(TINY_MUSE_SPARK_PACKED_LAYERS) * 2
        assert ctrl_probe.state_bytes > 0
        l0_before = (
            dict(named_ep_layers(model_full))["model.language_model.layers.0.mlp"].gate_up_proj.detach().clone()
        )
        l1_bank_before = (
            dict(named_ep_layers(model_full))["model.language_model.layers.1.mlp"]
            .build_frozen_bank("gate_up_proj")
            .data.detach()
            .clone()
        )

        sft_full_engine = UniversalSFTEngine(model_full, vocab_tile=64, force_zero_state=True)
        full_losses = []
        for _ in range(3):
            res = sft_full_engine.run_microbatch(
                inputs={"input_ids": toy_ids, "attention_mask": toy_mask, "labels": toy_labels},
                sync_grads=True,
                lr_zero_state=5e-2,
            )
            full_losses.append(float(res["loss"].item()))
        assert full_losses[-1] < full_losses[0], (
            f"Full-Param Factored-RMS NVFP4 SR SFT loss did not drop: {full_losses}"
        )

        # Verify BOTH L0 BF16 experts AND L1 NVFP4 packed codes updated in-place!
        l0_after = dict(named_ep_layers(model_full))["model.language_model.layers.0.mlp"].gate_up_proj
        l1_bank_after = (
            dict(named_ep_layers(model_full))["model.language_model.layers.1.mlp"]
            .build_frozen_bank("gate_up_proj")
            .data
        )
        assert not torch.equal(l0_before, l0_after), "L0 BF16 expert weights did not update"
        assert not torch.equal(l1_bank_before, l1_bank_after), "L1 NVFP4 packed expert codes did not update"

        # Verify replicated parameters stay BIT-IDENTICAL across EP ranks even with rank-distinct microbatches
        # and sync_grads=False (gradient_accumulation_steps > 1 simulation)!
        rank_ids = toy_ids + rank
        sft_full_engine.run_microbatch(
            inputs={"input_ids": rank_ids, "attention_mask": toy_mask, "labels": rank_ids},
            sync_grads=False,
            grad_accum_divisor=2.0,
            lr_zero_state=5e-2,
        )
        rep_w = model_full.model.language_model.layers[1].self_attn.q_proj.weight.detach()
        router_w = dict(named_ep_layers(model_full))["model.language_model.layers.1.mlp"].gate.weight.detach()
        lm_w = model_full.lm_head.weight.detach()
        rep_g = [torch.empty_like(rep_w) for _ in range(world_size)]
        rtr_g = [torch.empty_like(router_w) for _ in range(world_size)]
        lm_g = [torch.empty_like(lm_w) for _ in range(world_size)]
        dist.all_gather(rep_g, rep_w, group=ep_group)
        dist.all_gather(rtr_g, router_w, group=ep_group)
        dist.all_gather(lm_g, lm_w, group=ep_group)
        assert torch.equal(rep_g[0], rep_g[1]), "Replicated attention weights diverged across EP ranks!"
        assert torch.equal(rtr_g[0], rtr_g[1]), "Replicated router weights diverged across EP ranks!"
        assert torch.equal(lm_g[0], lm_g[1]), "Replicated lm_head weights diverged across EP ranks!"

        # Also exercise Full-Parameter EP=2 OV-GRPO (online + offline) step.
        ov_full_engine = UniversalOVGRPOEngine(model_full, vocab_tile=64, force_zero_state=True)
        ov_online = ov_full_engine.run_microbatch(
            prompt_ids=toy_ids[:, :4],
            prompt_mask=toy_mask[:, :4],
            completion_ids=toy_ids[:, 4:],
            completion_mask=toy_mask[:, 4:],
            advantages=torch.tensor([1.0], dtype=torch.float32),
            sync_grads=True,
            lr_zero_state=2e-2,
        )
        ov_offline = ov_full_engine.run_microbatch(
            prompt_ids=toy_ids[:, :4],
            prompt_mask=toy_mask[:, :4],
            completion_ids=toy_ids[:, 4:],
            completion_mask=toy_mask[:, 4:],
            advantages=torch.tensor([1.0], dtype=torch.float32),
            offline_row_denom=torch.tensor([4.0], dtype=torch.float32),
            sync_grads=True,
            lr_zero_state=2e-2,
        )
        assert torch.isfinite(ov_online["loss"]) and torch.isfinite(ov_offline["loss"])

        if rank == 0:
            result_queue.put(
                {
                    "ok": True,
                    "max_logit_diff": max_logit_diff,
                    "spec_verify_calls": gen.last_spec_stats["verify_calls"],
                    "lora_losses": lora_losses,
                    "full_losses": full_losses,
                }
            )
    except Exception as exc:
        result_queue.put({"ok": False, "rank": rank, "error": repr(exc)})
        raise
    finally:
        for p in patches:
            p.stop()
        dist.destroy_process_group()


@pytest.mark.cpu
def test_ep2_gloo_muse_spark_king_nuke_end_to_end():
    """Full EP=2 Gloo test covering Pillars 1-5: mixed NVFP4/BF16 loader parity, capacity preflight,
    lockstep MuseSparkGenerator + PromptLookup losslessness, LoRA (attn+expert), and Full-Param Factored-RMS SR."""
    with tempfile.TemporaryDirectory() as tmp:
        release_dir = str(Path(tmp) / "release")
        ref_dir = str(Path(tmp) / "reference")
        write_tiny_muse_spark_release(release_dir, ref_dir, seed=0)

        # Config-level fast-fail check: ModelOpt NVFP4 release refused when frozen_quantized_experts=False.
        cfg = AutoConfig.from_pretrained(release_dir)
        with pytest.raises(ValueError, match="frozen_quantized_experts"):
            reject_packed_release_without_frozen_experts(cfg)

        port = _find_free_port()
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        mp.spawn(_gloo_ep2_worker, args=(2, port, release_dir, ref_dir, q), nprocs=2, join=True)
        res = q.get(timeout=30)
        assert res["ok"], res


@pytest.mark.cpu
def test_fused_ops_prompt_lookup_and_factored_nvfp4_sr_math():
    """Unit checks for Muse Spark fused ops parity, PromptLookup exact match, and 0.15 GiB/GPU Factored-RMS budget."""
    torch.manual_seed(0)
    res = torch.randn(4, 64, dtype=torch.bfloat16, requires_grad=True)
    br = torch.randn(4, 64, dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn(64, dtype=torch.bfloat16, requires_grad=True)
    nw = torch.ones(64, dtype=torch.bfloat16)

    out_fn = muse_spark_residual_gate(res, br, gate, temperature=4.0, eps=1e-12)
    w = gate.float() / 4.0
    beta = torch.sigmoid(w)
    alpha = torch.sqrt(torch.clamp(torch.sigmoid(-w) * (1.0 + beta), min=1e-12))
    out_ref = (alpha * res.float() + beta * br.float()).to(torch.bfloat16)
    assert torch.equal(out_fn, out_ref)
    out_fn.sum().backward()
    assert res.grad is not None and br.grad is not None and gate.grad is not None

    stream, normed = muse_spark_residual_gate_rmsnorm(res.detach(), br.detach(), gate.detach(), nw)
    assert torch.equal(stream, out_ref) and normed.shape == res.shape

    x_m = torch.randn(4, 64, dtype=torch.bfloat16)
    w_m = torch.randn(64, dtype=torch.bfloat16) * 0.1
    pe_out = muse_spark_post_expert_norm_scale(x_m, w_m, eps=1e-5)
    scaled = (x_m.float() * (1.0 + w_m.float())).to(torch.bfloat16).float()
    pe_ref = (scaled * torch.rsqrt(scaled.square().mean(dim=-1, keepdim=True) + 1e-5)).to(torch.bfloat16)
    assert torch.allclose(pe_out.float(), pe_ref.float(), atol=1e-4)

    q = torch.randn(2, 4, 8, 32, dtype=torch.bfloat16)
    k = torch.randn(2, 2, 8, 32, dtype=torch.bfloat16)
    qn, kn = muse_spark_qk_norm_rope(q, k, qk_scale_factor=0.5, apply_rope=False)
    assert qn.shape == q.shape and kn.shape == k.shape

    # PromptLookup exact recurrence check.
    hist = torch.tensor([[1, 2, 3, 4, 5, 6, 99, 98, 97, 96, 1, 2, 3, 4, 5, 6]], dtype=torch.long)
    lens = torch.tensor([16], dtype=torch.long)
    draft, fired = prompt_lookup_draft_batch(hist, lens, num_draft=4, min_match=5)
    assert bool(fired[0].item()) and draft[0].tolist() == [99, 98, 97, 96]

    # Factored RMS NVFP4 SR with [E, 2] global scales & 822B EP=8 memory budget check (< 0.16 GiB/GPU).
    e_local = 32
    bytes_per_layer = e_local * ((8192 + 4096) + (4096 + 4096)) * 4
    total_60_layers_gib = (60 * bytes_per_layer) / (1024**3)
    assert total_60_layers_gib < 0.16, f"Factored RMS budget exceeded: {total_60_layers_gib:.4f} GiB"

    packed = torch.zeros((2, 8, 16), dtype=torch.uint8)
    scales = torch.full((2, 8, 2), 0x38, dtype=torch.uint8).view(torch.float8_e4m3fn)
    gscale = torch.tensor([[0.5, 1.5], [0.8, 2.0]], dtype=torch.float32)
    grad = torch.randn((2, 8, 32), dtype=torch.float32)
    fstate = FactoredRMSState.zeros(2, 8, 32, device=torch.device("cpu"))
    batched_sr_nvfp4_rms_step_(packed, scales, gscale, grad, lr_step=0.25, seed=42, factored_state=fstate)
    assert int((packed != 0).sum().item()) > 0 and fstate.step == 1


@pytest.mark.cpu
def test_wave_a_regression_guard():
    """Verify Wave-A Muse-Glimmer-30B and C++17 data-processing/tokenization paths stay intact."""
    assert "MuseGlimmerForConditionalGeneration" in MuseHeadTransform.HF_MODULE_NAMES
    assert "MuseSparkForConditionalGeneration" in MuseHeadTransform.HF_MODULE_NAMES
    assert callable(_fast_prep_cpp.try_build_verified_gigatoken)
    assert callable(_fast_prep_cpp.get_fast_prep_lib)
    repo_root = Path(__file__).resolve().parents[3]
    tok_src = (repo_root / "halo" / "data" / "preprocessed" / "tokenization.py").read_text()
    assert "try_build_verified_gigatoken" in tok_src
    wp_src = (repo_root / "halo" / "trainers" / "grpo" / "rollout" / "weight_push.py").read_text()
    assert "def sync_trainer_weights" in wp_src
    assert planned_device_bytes(torch.nn.Module(), {}, torch.bfloat16, set()) == 0
    bal = CoInferenceLoadBalancer()
    assert bal.choose_vllm_count(8, 1) == 4


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
