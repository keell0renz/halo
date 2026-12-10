#!/usr/bin/env python
"""Wave 0 CPU and 2-rank Gloo parity tests for FSDP2/EP SFT, Offline-GRPO, symmetric EP=2 weight push, T2, and T4."""

from __future__ import annotations

import copy
import os
import tempfile
from datetime import timedelta
from typing import Any

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.device_mesh import init_device_mesh
from torch.distributed.fsdp import fully_shard
from transformers import GptOssConfig, GptOssForCausalLM, Qwen3Config, Qwen3ForCausalLM
from trl.trainer.utils import selective_log_softmax

from halo.distributed.expert_parallel.config import EPConfig
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase
from halo.env import auto_liger_backbone, hybrid_flash_sliding
from halo.kernels.head_sniper import HeadSniper
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.prompt_span_draft import AdaptivePromptSpanController, verify_deterministic_draft
from halo.model_loading.parallel.loader import _is_bnb_4bit_quant
from halo.models.attention import sdpa_flex_sliding
from halo.models.moe.expert_layout import ExpertLayout, ExpertLayoutKind
from halo.models.moe.family_specs import MoEFamilySpec
from halo.trainers.grpo.in_engine.gptoss_ov_grpo import _moe_grouped_vjp, moe_grouped_forward
from halo.trainers.grpo.in_engine.universal_generator import UniversalInEngineGenerator
from halo.trainers.grpo.in_engine.universal_ov_grpo import (
    UniversalOVGRPOEngine,
    restore_gradient_checkpointing,
    suspend_gradient_checkpointing_layers,
)
from halo.trainers.grpo.objective.offline_loss import (
    clamp_negative_advantage_logps,
    offline_loss,
    offline_loss_normalizer,
    offline_token_objective,
    resolve_loss_divisor,
)
from halo.trainers.grpo.rollout.weight_push import gather_and_send_weights
from halo.trainers.sft_in_engine import UniversalSFTEngine
from halo.weight_sync.clients.base import WeightSyncClientBase

_GLOO_TIMEOUT = timedelta(seconds=30)


def _gloo_entry(rank: int, world_size: int, init_file: str, fn: Any, fn_args: tuple[Any, ...]) -> None:
    os.environ["GLOO_SOCKET_IFNAME"] = "lo0" if os.uname().sysname == "Darwin" else "lo"
    dist.init_process_group(
        backend="gloo",
        init_method=f"file://{init_file}",
        rank=rank,
        world_size=world_size,
        timeout=_GLOO_TIMEOUT,
    )
    try:
        fn(rank, world_size, *fn_args)
    finally:
        dist.destroy_process_group()


def _run_gloo_2rank(fn: Any, *args: Any) -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        init_file = os.path.join(tmpdir, "gloo_store")
        mp.spawn(_gloo_entry, args=(2, init_file, fn, args), nprocs=2, join=True)


def _tiny_qwen3(*, tie: bool = False, vocab_size: int = 96) -> Qwen3ForCausalLM:
    torch.manual_seed(1234)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=tie,
        attn_implementation="eager",
    )
    return Qwen3ForCausalLM(cfg).float()


def _apply_tiny_fsdp2(model: Qwen3ForCausalLM, mesh: Any, *, tie: bool) -> None:
    for layer in model.model.layers:
        fully_shard(layer, mesh=mesh, reshard_after_forward=False)
    ignored = {model.model.embed_tokens.weight} if tie else None
    fully_shard(model.model, mesh=mesh, reshard_after_forward=False, ignored_params=ignored)
    fully_shard(model, mesh=mesh, reshard_after_forward=False)


def _fsdp2_sft_worker(rank: int, world_size: int, tie: bool) -> None:
    mesh = init_device_mesh("cpu", (world_size,))
    m_ref = _tiny_qwen3(tie=tie)
    m_eng = copy.deepcopy(m_ref)
    _apply_tiny_fsdp2(m_ref, mesh, tie=tie)
    _apply_tiny_fsdp2(m_eng, mesh, tie=tie)

    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-2, weight_decay=0.0)
    opt_eng = torch.optim.AdamW(m_eng.parameters(), lr=1e-2, weight_decay=0.0)
    engine = UniversalSFTEngine(m_eng, vocab_tile=32)
    engine.refresh_trainability()
    assert not engine.zero_state

    ref_losses: list[float] = []
    eng_losses: list[float] = []

    for step in range(3):
        torch.manual_seed(100 * step + rank)
        input_ids = torch.randint(0, 96, (2, 10), dtype=torch.long)
        labels = input_ids.clone()
        labels[:, :3] = LABEL_IGNORE_INDEX

        opt_ref.zero_grad(set_to_none=True)
        out_ref = m_ref(input_ids=input_ids, labels=labels)
        out_ref.loss.backward()

        opt_eng.zero_grad(set_to_none=True)
        out_eng = engine.run_microbatch(inputs={"input_ids": input_ids, "labels": labels}, finish_fsdp2=True)

        ref_losses.append(float(out_ref.loss.detach().item()))
        eng_losses.append(float(out_eng["loss"].detach().item()))
        assert abs(ref_losses[-1] - eng_losses[-1]) < 1e-4, (
            f"step={step} tie={tie}: {ref_losses[-1]} vs {eng_losses[-1]}"
        )

        for (name, p_ref), (_, p_eng) in zip(m_ref.named_parameters(), m_eng.named_parameters(), strict=True):
            assert p_ref.grad is not None and p_eng.grad is not None, f"missing grad on {name}"
            torch.testing.assert_close(p_eng.grad.to_local(), p_ref.grad.to_local(), atol=1e-4, rtol=1e-4)

        opt_ref.step()
        opt_eng.step()

    assert abs(sum(ref_losses) / len(ref_losses) - sum(eng_losses) / len(eng_losses)) < 1e-4
    for (name, p_ref), (_, p_eng) in zip(m_ref.named_parameters(), m_eng.named_parameters(), strict=True):
        torch.testing.assert_close(
            p_eng.to_local(), p_ref.to_local(), atol=1e-4, rtol=1e-4, msg=f"weight drift on {name}"
        )


@pytest.mark.parametrize("tie", [False, True])
def test_fsdp2_dtensor_sft_engine_exact_parity_2rank_gloo(tie: bool) -> None:
    _run_gloo_2rank(_fsdp2_sft_worker, tie)


def test_sft_engine_router_aux_loss_parity() -> None:
    torch.manual_seed(77)
    cfg = GptOssConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_local_experts=4,
        num_experts_per_tok=2,
        output_router_logits=True,
        router_aux_loss_coef=0.05,
        attn_implementation="eager",
    )
    m_ref = GptOssForCausalLM(cfg).float()
    m_eng = copy.deepcopy(m_ref)

    torch.manual_seed(9)
    input_ids = torch.randint(0, 64, (2, 10), dtype=torch.long)
    attention_mask = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[:, :3] = LABEL_IGNORE_INDEX

    ref_out = m_ref(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        output_router_logits=True,
    )
    ref_out.loss.backward()

    engine = UniversalSFTEngine(m_eng, vocab_tile=32)
    engine.refresh_trainability()
    eng_out = engine.run_microbatch(
        inputs={"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels},
        aux_loss_coef=0.05,
        grad_accum_steps=1,
    )

    torch.testing.assert_close(eng_out["loss"], ref_out.loss.detach(), atol=1e-4, rtol=1e-4)
    assert "aux_loss" in eng_out
    torch.testing.assert_close(eng_out["aux_loss"], ref_out.aux_loss.detach(), atol=1e-5, rtol=1e-4)
    checked = 0
    for (name, p_ref), (_, p_eng) in zip(m_ref.named_parameters(), m_eng.named_parameters(), strict=True):
        if p_ref.grad is not None:
            assert p_eng.grad is not None, f"missing grad on {name}"
            torch.testing.assert_close(p_eng.grad, p_ref.grad, atol=1e-4, rtol=1e-4)
            checked += 1
    assert checked > 10


def _fsdp2_offline_grpo_worker(rank: int, world_size: int) -> None:
    mesh = init_device_mesh("cpu", (world_size,))
    m_ref = _tiny_qwen3(tie=True)
    m_eng = copy.deepcopy(m_ref)
    _apply_tiny_fsdp2(m_ref, mesh, tie=True)
    _apply_tiny_fsdp2(m_eng, mesh, tie=True)

    engine = UniversalOVGRPOEngine(m_eng, vocab_tile=32)
    engine.refresh_trainability()

    torch.manual_seed(50 + rank)
    prompt_ids = torch.randint(0, 96, (2, 4), dtype=torch.long)
    prompt_mask = torch.ones_like(prompt_ids)
    comp_ids = torch.randint(0, 96, (2, 5), dtype=torch.long)
    comp_mask = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]], dtype=torch.long)
    advantages = torch.tensor([1.0, -1.0], dtype=torch.float32)
    group_sizes = torch.tensor([2.0, 2.0], dtype=torch.float32)
    min_lp = -0.5

    # Exact stock OfflineGRPOTrainer forward+backward (loss_type="dapo", pg="prob_weighted", min_log_prob=-0.5)
    full_ids = torch.cat([prompt_ids, comp_ids], dim=1)
    full_mask = torch.cat([prompt_mask, comp_mask], dim=1)
    logits = m_ref(input_ids=full_ids, attention_mask=full_mask).logits[:, 3:-1, :]
    logps_ref = F.log_softmax(logits.float(), dim=-1).gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)
    per_tok_ref, _ = offline_token_objective(
        clamp_negative_advantage_logps(logps_ref, advantages, min_lp),
        logps_ref,
        advantages,
        policy_gradient_formulation="prob_weighted",
        beta=0.0,
    )
    norm_val = offline_loss_normalizer(
        comp_mask.sum(dim=1, dtype=torch.float32), group_sizes, loss_type="dapo", max_completion_length=5
    )
    loss_ref = offline_loss(
        per_tok_ref,
        comp_mask,
        group_sizes,
        loss_type="dapo",
        max_completion_length=5,
        normalizer=norm_val,
    )
    loss_ref.backward()

    row_denom = group_sizes * resolve_loss_divisor(norm_val)
    eng_out = engine.run_microbatch(
        prompt_ids=prompt_ids,
        prompt_mask=prompt_mask,
        completion_ids=comp_ids,
        completion_mask=comp_mask,
        advantages=advantages,
        loss_type="dapo",
        pg_formulation="prob_weighted",
        offline_row_denom=row_denom,
        min_log_prob=min_lp,
        grad_accum_steps=1,
        finish_fsdp2=True,
    )

    torch.testing.assert_close(eng_out["loss"], loss_ref.detach(), atol=1e-4, rtol=1e-4)
    for (name, p_ref), (_, p_eng) in zip(m_ref.named_parameters(), m_eng.named_parameters(), strict=True):
        assert p_ref.grad is not None and p_eng.grad is not None, f"missing offline GRPO grad on {name}"
        torch.testing.assert_close(p_eng.grad.to_local(), p_ref.grad.to_local(), atol=1e-4, rtol=1e-4)


def test_offline_grpo_dapo_prob_weighted_fsdp2_2rank_gloo() -> None:
    _run_gloo_2rank(_fsdp2_offline_grpo_worker)


class _DummySender(WeightSyncClientBase):
    """Minimal ``WeightSyncClientBase`` test double recording pushed tensor names & values."""

    BACKEND_KEY = "dummy"
    BACKEND_NAME = "dummy"

    def __init__(self) -> None:
        self.sent: list[tuple[str, torch.Tensor]] = []

    def scope_co_load_groups(self, module_names: Any) -> None:
        del module_names

    def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None:
        del owned
        self.sent.append((name, weights.detach().clone()))

    def finish_weight_update(self) -> None:
        pass

    def abort_weight_update(self) -> None:
        pass


_DummySender.__abstractmethods__ = frozenset()


_TEST_MOE_SPEC = MoEFamilySpec(
    model_types=("dummy_ep_moe",),
    expert_layout=ExpertLayout(
        kind=ExpertLayoutKind.SEPARATE_GLU,
        key_prefix="experts.",
        per_expert_keys=("gate_proj", "up_proj", "down_proj"),
    ),
    expert_weight_roots=("gate_proj", "up_proj", "down_proj"),
)


class _DummyEPMoELayer(EPMoELayerBase):
    FAMILY = _TEST_MOE_SPEC

    def __init__(self, ep_config: EPConfig, local_e: int = 2, dim: int = 4) -> None:
        nn.Module.__init__(self)
        self.ep_config = ep_config
        self.ep_size = ep_config.ep_size
        self.expert_tp_size = 1
        self.expert_tp_group = None
        self.expert_lora_scaling = 1.0
        self._expert_lora_attrs = frozenset()
        self.gate_proj = nn.Parameter(torch.full((local_e, dim, dim), float(ep_config.ep_rank + 1)))
        self.up_proj = nn.Parameter(torch.full((local_e, dim, dim), float(ep_config.ep_rank + 10)))
        self.down_proj = nn.Parameter(torch.full((local_e, dim, dim), float(ep_config.ep_rank + 20)))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return hidden_states

    def _base_expert_named_params(self) -> list[tuple[str, nn.Parameter]]:
        return [("gate_proj", self.gate_proj), ("up_proj", self.up_proj), ("down_proj", self.down_proj)]

    def expert_named_params(self) -> list[tuple[str, nn.Parameter]]:
        return self._base_expert_named_params()


class _DummyEPModel(nn.Module):
    def __init__(self, ep_config: EPConfig) -> None:
        super().__init__()
        self.dense = nn.Linear(4, 4, bias=False)
        self.layer0 = _DummyEPMoELayer(ep_config, local_e=2, dim=4)
        self.layer1 = _DummyEPMoELayer(ep_config, local_e=2, dim=4)


def _ep2_weight_push_worker(rank: int, world_size: int) -> None:
    ep_cfg = EPConfig(
        ep_size=world_size,
        stage_world_size=world_size,
        nvlink_domain_size=world_size,
        experts_fsdp_managed=False,
    )
    model = _DummyEPModel(ep_cfg)
    sender = _DummySender() if rank == 0 else None

    # Push 1: cold push -> 100% full bit-identical push across EP=2
    gather_and_send_weights(model, sender)
    if rank == 0:
        assert sender is not None
        names_p1 = {n for n, _ in sender.sent}
        assert "dense.weight" in names_p1
        # 2 layers * 4 global experts * 3 projections = 24 expert keys + 1 dense = 25
        assert len(names_p1) == 25
        by_name = dict(sender.sent)
        # Expert 0..1 came from rank 0 (val 1.0), expert 2..3 from rank 1 (val 2.0)
        assert torch.all(by_name["layer0.experts.0.gate_proj.weight"] == 1.0)
        assert torch.all(by_name["layer0.experts.2.gate_proj.weight"] == 2.0)
        sender.sent.clear()

    # Push 2: nothing changed -> clean 0-tensor incremental skip on both ranks
    gather_and_send_weights(model, sender)
    if rank == 0:
        assert sender is not None
        assert len(sender.sent) == 0

    # Push 3: asymmetric dirty expert! ONLY rank 0 modifies layer0 expert 1; rank 1 modifies NOTHING.
    model.layer0._halo_local_expert_dirty = torch.tensor([0, 1] if rank == 0 else [0, 0], dtype=torch.int32)
    model.layer1._halo_local_expert_dirty = torch.tensor([0, 0], dtype=torch.int32)
    if rank == 0:
        with torch.no_grad():
            model.layer0.gate_proj[1].fill_(99.0)
    # Must NOT deadlock despite rank 1 having zero local changes!
    gather_and_send_weights(model, sender)
    if rank == 0:
        assert sender is not None
        names_p3 = {n for n, _ in sender.sent}
        # Only layer0 expert 1 (3 projections) sent; layer1 and dense skipped!
        assert names_p3 == {
            "layer0.experts.1.gate_proj.weight",
            "layer0.experts.1.up_proj.weight",
            "layer0.experts.1.down_proj.weight",
        }
        assert torch.all(dict(sender.sent)["layer0.experts.1.gate_proj.weight"] == 99.0)
        sender.sent.clear()

    # Push 4: asymmetric dirty buffer existence (rank 0 has buffer, rank 1 has None) -> must NOT deadlock!
    model.layer1._halo_local_expert_dirty = torch.tensor([1, 0], dtype=torch.int32) if rank == 0 else None
    if rank == 1:
        with torch.no_grad():
            model.layer1.up_proj[0].fill_(77.0)
    gather_and_send_weights(model, sender)
    if rank == 0:
        assert sender is not None
        names_p4 = {n for n, _ in sender.sent}
        # Fell back cleanly to full layer1 (4 experts * 3 = 12 tensors) without deadlock!
        assert len(names_p4) == 12
        assert torch.all(dict(sender.sent)["layer1.experts.2.up_proj.weight"] == 77.0)


def test_ep2_symmetric_incremental_weight_push_2rank_gloo() -> None:
    _run_gloo_2rank(_ep2_weight_push_worker)


def _ep2_moe_all_to_all_worker(rank: int, world_size: int) -> None:
    assert world_size == 2
    torch.manual_seed(999)
    num_e, d_dim, i_dim, k_top = 4, 16, 24, 2
    w_gate = torch.randn((num_e, d_dim, i_dim), dtype=torch.float32) * 0.1
    w_up = torch.randn((num_e, d_dim, i_dim), dtype=torch.float32) * 0.1
    w_down = torch.randn((num_e, i_dim, d_dim), dtype=torch.float32) * 0.1
    b_gate = torch.randn((num_e, i_dim), dtype=torch.float32) * 0.05
    b_up = torch.randn((num_e, i_dim), dtype=torch.float32) * 0.05
    b_down = torch.randn((num_e, d_dim), dtype=torch.float32) * 0.05
    router_w = torch.randn((num_e, d_dim), dtype=torch.float32) * 0.1
    router_b = torch.randn((num_e,), dtype=torch.float32) * 0.05
    alpha, limit = 1.702, 7.0

    # Deliberately asymmetric varlen token counts across EP ranks: N_0 = 7 vs N_1 = 11!
    x_all = [torch.randn((7, d_dim), dtype=torch.float32), torch.randn((11, d_dim), dtype=torch.float32)]
    do_all = [torch.randn((7, d_dim), dtype=torch.float32), torch.randn((11, d_dim), dtype=torch.float32)]
    x_loc = x_all[rank]
    do_loc = do_all[rank]

    logits_loc = F.linear(x_loc, router_w, router_b)
    vals_loc, ids_loc = torch.topk(logits_loc, k=k_top, dim=-1)
    wts_loc = F.softmax(vals_loc.float(), dim=-1)

    local_e = num_e // world_size
    e0, e1 = rank * local_e, (rank + 1) * local_e

    y_ep = moe_grouped_forward(
        x_loc,
        ids_loc,
        wts_loc,
        w_gate[e0:e1],
        w_up[e0:e1],
        w_down[e0:e1],
        b_gate[e0:e1],
        b_up[e0:e1],
        b_down[e0:e1],
        num_e,
        alpha,
        limit,
        ep_group=dist.group.WORLD,
        local_expert_start=e0,
    )
    dx_ep, grads_ep = _moe_grouped_vjp(
        norm_mlp=x_loc,
        d_out=do_loc,
        topk_ids=ids_loc,
        topk_wts=wts_loc,
        w_gate=w_gate[e0:e1],
        w_up=w_up[e0:e1],
        w_down=w_down[e0:e1],
        b_gate=b_gate[e0:e1],
        b_up=b_up[e0:e1],
        b_down=b_down[e0:e1],
        num_experts=num_e,
        alpha=alpha,
        limit=limit,
        compute_expert_dw=True,
        compute_router_dw=True,
        include_router_dx=True,
        router_w=router_w,
        router_b=router_b,
        ep_group=dist.group.WORLD,
        local_expert_start=e0,
    )

    # Exact single-rank reference over the combined tokens of BOTH ranks
    x_cat = torch.cat(x_all, dim=0)
    do_cat = torch.cat(do_all, dim=0)
    logits_cat = F.linear(x_cat, router_w, router_b)
    vals_cat, ids_cat = torch.topk(logits_cat, k=k_top, dim=-1)
    wts_cat = F.softmax(vals_cat.float(), dim=-1)
    y_ref = moe_grouped_forward(
        x_cat, ids_cat, wts_cat, w_gate, w_up, w_down, b_gate, b_up, b_down, num_e, alpha, limit
    )
    dx_ref, grads_ref = _moe_grouped_vjp(
        norm_mlp=x_cat,
        d_out=do_cat,
        topk_ids=ids_cat,
        topk_wts=wts_cat,
        w_gate=w_gate,
        w_up=w_up,
        w_down=w_down,
        b_gate=b_gate,
        b_up=b_up,
        b_down=b_down,
        num_experts=num_e,
        alpha=alpha,
        limit=limit,
        compute_expert_dw=True,
        compute_router_dw=True,
        include_router_dx=True,
        router_w=router_w,
        router_b=router_b,
    )
    sl = slice(0, 7) if rank == 0 else slice(7, 18)
    torch.testing.assert_close(y_ep, y_ref[sl], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(dx_ep, dx_ref[sl], atol=1e-4, rtol=1e-4)
    for key in ("d_w_gate", "d_w_up", "d_w_down", "d_b_gate", "d_b_up", "d_b_down"):
        torch.testing.assert_close(grads_ep[key], grads_ref[key][e0:e1], atol=1e-4, rtol=1e-4)


def test_ep2_varlen_moe_all_to_all_parity_2rank_gloo() -> None:
    _run_gloo_2rank(_ep2_moe_all_to_all_worker)


def test_t2_adaptive_controller_and_rejection_sampling_exact_distribution() -> None:
    # 1. Independent per-row eligibility, K=4->8->16 ramp, and 4-step miss cooldown
    ctrl = AdaptivePromptSpanController(2, k_min=4, k_max=16, miss_cooldown=4)
    assert ctrl.current_k == [4, 4]
    hist = [
        [10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 10, 11, 12, 13],  # matches [10,11,12,13] -> drafts [14,15,16,17]
        [1, 2, 3, 4, 5, 6, 7, 8],  # no repeated suffix -> miss!
    ]
    drafts, row_eff_k, k_step = ctrl.propose(hist, [False, False], [20, 20])
    assert k_step == 4
    assert row_eff_k == [4, 0]
    assert drafts[0][:4] == [14, 15, 16, 17]

    # Row 0 full acceptance -> ramps 4 -> 8 -> 16
    ctrl.observe(0, 4, 4)
    assert ctrl.current_k[0] == 8
    ctrl.observe(0, 8, 8)
    assert ctrl.current_k[0] == 16
    # Row 0 miss -> steps down 16 -> 8 and enters 4-step cooldown
    ctrl.observe(0, 16, 0)
    assert ctrl.current_k[0] == 8
    assert ctrl.cooldowns[0] == 4
    for _ in range(4):
        _, rk, ks = ctrl.propose(hist, [False, False], [20, 20])
        assert rk[0] == 0 and ks == 0
    # After 4 cooldown steps, Row 0 drafts again at K=8
    _, rk_after, ks_after = ctrl.propose(hist, [False, False], [20, 20])
    assert rk_after[0] == 8 and ks_after == 8

    # 2. Exact T > 0 Leviathan deterministic-draft rejection sampling distribution parity
    torch.manual_seed(0)
    vocab = 12
    logits_0 = torch.tensor([2.0, 1.4, 0.8, 0.3, -0.2, -0.5, -1.0, -1.2, -1.5, -2.0, -2.5, -3.0], dtype=torch.float32)
    logits_row = torch.stack([logits_0, logits_0], dim=0)  # [2, V]
    temp = 0.85
    target_probs = F.softmax(logits_0 / temp, dim=-1)
    expected_logp = F.log_softmax(logits_0 / temp, dim=-1)

    counts = torch.zeros(vocab, dtype=torch.long)
    rng = torch.Generator().manual_seed(42)
    draft_tok = 2  # mid-probability token
    n_trials = 24000
    for _ in range(n_trials):
        toks, lps, _n_acc, _stop = verify_deterministic_draft(
            logits_row=logits_row,
            draft_row=[draft_tok],
            eff_k=1,
            temperature=temp,
            top_p=1.0,
            top_k=0,
            min_p=0.0,
            rng=rng,
            stop_set=set(),
        )
        t0 = toks[0]
        counts[t0] += 1
        assert abs(lps[0] - float(expected_logp[t0].item())) < 1e-5

    empirical = counts.float() / float(n_trials)
    max_err = float((empirical - target_probs).abs().max().item())
    assert max_err < 0.015, f"Rejection sampling distribution drift: max_err={max_err}"


def test_t4_head_sniper_zero_greedy_diff_and_generator_parity() -> None:
    # 1. Standalone HeadSniper exact 0.0 greedy diff on FP32 and BF16 with bias + refresh after mutation
    for dtype in (torch.float32, torch.bfloat16):
        torch.manual_seed(314)
        w = torch.randn((2048, 128), dtype=dtype)
        b = torch.randn((2048,), dtype=dtype)
        sniper = HeadSniper(w, b, rank=32, candidate_k=32, hidden_scale=0.5, kept_vocab=1900)
        h = torch.randn((64, 128), dtype=dtype)
        ref_logits = F.linear((h * 0.5).to(dtype), w[:1900], b[:1900]).float()
        ref_ids = ref_logits.argmax(dim=-1)
        got_ids, got_vals, got_lps = sniper.certified_argmax(h)
        assert torch.equal(got_ids, ref_ids), f"HeadSniper mismatch on dtype={dtype}"
        torch.testing.assert_close(got_vals, ref_logits.max(dim=-1).values, atol=1e-4, rtol=1e-4)
        assert torch.all(got_lps <= 0.0)

        # Mutate weight in-place -> lazy refresh must still match 100%
        w.mul_(1.25)
        ref_ids_after = F.linear((h * 0.5).to(dtype), w[:1900], b[:1900]).float().argmax(dim=-1)
        got_ids_after, _, _ = sniper.certified_argmax(h)
        assert torch.equal(got_ids_after, ref_ids_after)

    # 2. End-to-end UniversalInEngineGenerator greedy parity for T2 speculative + T4 HeadSniper (bsz=1 and bsz=2)
    model = _tiny_qwen3(tie=False, vocab_size=256)
    gen = UniversalInEngineGenerator(model, pad_token_id=0)
    prompts_1 = [[5, 6, 7, 8, 9, 10, 5, 6, 7, 8]]
    prompts_2 = [
        [5, 6, 7, 8, 9, 10, 5, 6, 7, 8],
        [1, 2, 3, 4, 11, 12, 13, 14],
    ]
    for prompts in (prompts_1, prompts_2):
        ref = gen.generate(prompts, max_new_tokens=16, temperature=0.0, use_speculative=False, use_head_sniper=False)
        spec_only = gen.generate(
            prompts, max_new_tokens=16, temperature=0.0, use_speculative=True, use_head_sniper=False
        )
        sniper_only = gen.generate(
            prompts, max_new_tokens=16, temperature=0.0, use_speculative=False, use_head_sniper=True
        )
        both = gen.generate(prompts, max_new_tokens=16, temperature=0.0, use_speculative=True, use_head_sniper=True)
        assert spec_only["completion_ids"] == ref["completion_ids"]
        assert sniper_only["completion_ids"] == ref["completion_ids"]
        assert both["completion_ids"] == ref["completion_ids"]


def test_tied_embedding_regime_a_suspend_gc_true_and_false_parity(monkeypatch) -> None:
    """Verify non-zero-state SFT & Offline-GRPO ALWAYS use Regime A and match stock AdamW across k_suspend=0,1,2."""
    for k_suspend_val in (0, 1, 2):
        # 1. Multi-step SFT on tied Qwen3 with gradient checkpointing enabled
        model_ref = _tiny_qwen3(tie=True, vocab_size=96)
        model_ref.gradient_checkpointing_enable()
        model_eng = copy.deepcopy(model_ref)
        opt_ref = torch.optim.AdamW(model_ref.parameters(), lr=1e-2)
        opt_eng = torch.optim.AdamW(model_eng.parameters(), lr=1e-2)

        eng_sft = UniversalSFTEngine(model_eng, vocab_tile=32)
        assert not eng_sft.zero_state
        monkeypatch.setattr(eng_sft, "_direct_suspend_gc_layers", lambda _n, k=k_suspend_val: k)

        def _forbid_regime_b(*_args: Any, **_kwargs: Any) -> Any:
            raise AssertionError("Non-zero-state engine must never fall into Regime B")

        monkeypatch.setattr(eng_sft, "_run_single_layer_pullback", _forbid_regime_b)

        for step in range(3):
            torch.manual_seed(200 + step)
            input_ids = torch.randint(0, 96, (2, 10), dtype=torch.long)
            labels = input_ids.clone()
            labels[:, :3] = LABEL_IGNORE_INDEX

            opt_ref.zero_grad(set_to_none=True)
            ref_loss = model_ref(input_ids=input_ids, labels=labels).loss
            ref_loss.backward()
            opt_ref.step()

            opt_eng.zero_grad(set_to_none=True)
            eng_out = eng_sft.run_microbatch(inputs={"input_ids": input_ids, "labels": labels})
            opt_eng.step()

            torch.testing.assert_close(eng_out["loss"], ref_loss.detach(), atol=1e-4, rtol=1e-4)

        assert all(getattr(layer, "gradient_checkpointing", False) is True for layer in eng_sft.layers)
        for (name, p_ref), (_, p_eng) in zip(model_ref.named_parameters(), model_eng.named_parameters(), strict=True):
            torch.testing.assert_close(p_eng.data, p_ref.data, atol=1e-4, rtol=1e-4, msg=f"SFT mismatch on {name}")

        # 2. Multi-step Offline-GRPO on tied Qwen3 with gradient checkpointing enabled
        g_ref = _tiny_qwen3(tie=True, vocab_size=96)
        g_ref.gradient_checkpointing_enable()
        g_eng = copy.deepcopy(g_ref)
        gopt_ref = torch.optim.AdamW(g_ref.parameters(), lr=1e-2)
        gopt_eng = torch.optim.AdamW(g_eng.parameters(), lr=1e-2)

        eng_grpo = UniversalOVGRPOEngine(g_eng, vocab_tile=32)
        assert not eng_grpo.zero_state
        monkeypatch.setattr(eng_grpo, "_direct_suspend_gc_layers", lambda _n, k=k_suspend_val: k)

        for step in range(3):
            torch.manual_seed(300 + step)
            prompt_ids = torch.randint(0, 96, (2, 5), dtype=torch.long)
            prompt_mask = torch.ones_like(prompt_ids)
            comp_ids = torch.randint(0, 96, (2, 6), dtype=torch.long)
            comp_mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
            advantages = torch.tensor([1.1, -0.9], dtype=torch.float32)

            gopt_ref.zero_grad(set_to_none=True)
            full_ids = torch.cat([prompt_ids, comp_ids], dim=1)
            full_mask = torch.cat([prompt_mask, comp_mask], dim=1)
            logits = g_ref(input_ids=full_ids, attention_mask=full_mask).logits[:, 4:-1, :]
            logps_ref = F.log_softmax(logits, dim=-1).gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)
            ratio_ref = torch.exp(logps_ref - logps_ref.detach())
            per_tok = -advantages.unsqueeze(1) * ratio_ref * comp_mask.float()
            loss_ref = (per_tok.sum(dim=1) / comp_mask.float().sum(dim=1).clamp_min(1.0)).mean()
            loss_ref.backward()
            gopt_ref.step()

            gopt_eng.zero_grad(set_to_none=True)
            eng_out = eng_grpo.run_microbatch(
                prompt_ids=prompt_ids,
                prompt_mask=prompt_mask,
                completion_ids=comp_ids,
                completion_mask=comp_mask,
                advantages=advantages,
                loss_type="grpo",
            )
            gopt_eng.step()

            torch.testing.assert_close(eng_out["loss"], loss_ref.detach(), atol=1e-4, rtol=1e-4)

        for (name, p_ref), (_, p_eng) in zip(g_ref.named_parameters(), g_eng.named_parameters(), strict=True):
            torch.testing.assert_close(p_eng.data, p_ref.data, atol=1e-4, rtol=1e-4, msg=f"GRPO mismatch on {name}")


def test_zero_state_regime_b_tied_embedding_single_combined_update(monkeypatch) -> None:
    """Verify Regime B (zero_state=True) defers tied lm_head/embed update until embed_mod and updates base_w once."""
    # 1. SFT Regime B tied-embedding combined gradient check
    model_ref = _tiny_qwen3(tie=True, vocab_size=96)
    model_eng = copy.deepcopy(model_ref)
    assert model_eng.get_output_embeddings().weight is model_eng.get_input_embeddings().weight
    tied_w = model_eng.get_output_embeddings().weight
    tied_w_orig = tied_w.data.clone()

    torch.manual_seed(404)
    input_ids = torch.randint(0, 96, (2, 10), dtype=torch.long)
    labels = input_ids.clone()
    labels[:, :3] = LABEL_IGNORE_INDEX
    model_ref(input_ids=input_ids, labels=labels).loss.backward()
    expected_tied_grad = model_ref.get_output_embeddings().weight.grad.clone()

    eng_sft = UniversalSFTEngine(model_eng, vocab_tile=32)
    eng_sft._zero_state = True
    sft_applied_grads: list[torch.Tensor] = []
    orig_sft_apply = eng_sft._apply_or_accum_grad

    def _spy_sft_apply(param: nn.Parameter, grad: torch.Tensor, **kwargs: Any) -> None:
        if param is tied_w:
            # Must still hold exact pre-step weights when applying the single combined update.
            assert torch.equal(tied_w.data, tied_w_orig)
            sft_applied_grads.append(grad.clone())
        orig_sft_apply(param, grad, **kwargs)

    monkeypatch.setattr(eng_sft, "_apply_or_accum_grad", _spy_sft_apply)
    eng_sft.run_microbatch(inputs={"input_ids": input_ids, "labels": labels}, lr_zero_state=1e-3)
    assert len(sft_applied_grads) == 1
    torch.testing.assert_close(sft_applied_grads[0], expected_tied_grad, atol=1e-4, rtol=1e-4)
    assert tied_w.grad is None
    assert not torch.equal(tied_w.data, tied_w_orig)

    # 2. OV-GRPO Regime B tied-embedding combined gradient check
    g_ref = _tiny_qwen3(tie=True, vocab_size=96)
    g_eng = copy.deepcopy(g_ref)
    g_tied_w = g_eng.get_output_embeddings().weight
    g_tied_w_orig = g_tied_w.data.clone()

    torch.manual_seed(505)
    prompt_ids = torch.randint(0, 96, (2, 5), dtype=torch.long)
    prompt_mask = torch.ones_like(prompt_ids)
    comp_ids = torch.randint(0, 96, (2, 6), dtype=torch.long)
    comp_mask = torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.long)
    advantages = torch.tensor([1.2, -0.8], dtype=torch.float32)

    full_ids = torch.cat([prompt_ids, comp_ids], dim=1)
    full_mask = torch.cat([prompt_mask, comp_mask], dim=1)
    logits = g_ref(input_ids=full_ids, attention_mask=full_mask).logits[:, 4:-1, :]
    logps_ref = F.log_softmax(logits, dim=-1).gather(-1, comp_ids.unsqueeze(-1)).squeeze(-1)
    per_tok = -advantages.unsqueeze(1) * logps_ref * comp_mask.float()
    loss_ref = (per_tok.sum(dim=1) / comp_mask.float().sum(dim=1).clamp_min(1.0)).mean()
    loss_ref.backward()
    expected_g_tied_grad = g_ref.get_output_embeddings().weight.grad.clone()

    eng_grpo = UniversalOVGRPOEngine(g_eng, vocab_tile=32)
    eng_grpo._zero_state = True
    grpo_applied_grads: list[torch.Tensor] = []
    orig_grpo_apply = eng_grpo._apply_or_accum_grad

    def _spy_grpo_apply(param: nn.Parameter, grad: torch.Tensor, **kwargs: Any) -> None:
        if param is g_tied_w:
            assert torch.equal(g_tied_w.data, g_tied_w_orig)
            grpo_applied_grads.append(grad.clone())
        orig_grpo_apply(param, grad, **kwargs)

    monkeypatch.setattr(eng_grpo, "_apply_or_accum_grad", _spy_grpo_apply)
    eng_grpo.run_microbatch(
        prompt_ids=prompt_ids,
        prompt_mask=prompt_mask,
        completion_ids=comp_ids,
        completion_mask=comp_mask,
        advantages=advantages,
        loss_type="grpo",
        lr_zero_state=1e-3,
    )
    assert len(grpo_applied_grads) == 1
    torch.testing.assert_close(grpo_applied_grads[0], expected_g_tied_grad, atol=1e-4, rtol=1e-4)
    assert g_tied_w.grad is None
    assert not torch.equal(g_tied_w.data, g_tied_w_orig)


def test_calibrated_fits_direct_no_recompute_budget(monkeypatch) -> None:
    """Verify calibrated (6*H + 4*I)*2*1.25 + 8 GiB estimator matches Qwen3-4B 96 GiB budget."""
    model = _tiny_qwen3(tie=True, vocab_size=96)
    sft_eng = UniversalSFTEngine(model, vocab_tile=32)
    grpo_eng = UniversalOVGRPOEngine(model, vocab_tile=32)
    for eng in (sft_eng, grpo_eng):
        eng.hidden_size = 2560
        eng.intermediate_size = 9728
        eng.num_layers = 36
        eng._first_trainable_layer = 0
        eng.device = torch.device("cuda", 0)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: type("Props", (), {"total_memory": 96 * (1024**3)})(),
    )
    # 24 GiB resident (4B weights + AdamWBF16) -> 72 GiB free: 11200 tokens (~50.9 GiB + 8 GiB = 58.9 GiB) fits!
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _idx: 24 * (1024**3))
    assert sft_eng._fits_direct_no_recompute(11200) is True
    assert grpo_eng._fits_direct_no_recompute(11200) is True

    # 44 GiB resident -> 52 GiB free: 11200 tokens does NOT suspend GC, while 1400 tokens (~6.4 GiB) still suspends GC!
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _idx: 44 * (1024**3))
    assert sft_eng._fits_direct_no_recompute(11200) is False
    assert grpo_eng._fits_direct_no_recompute(11200) is False
    assert sft_eng._fits_direct_no_recompute(1400) is True
    assert grpo_eng._fits_direct_no_recompute(1400) is True


def test_y2_auto_liger_backbone_env_and_bnb_guard(monkeypatch) -> None:
    """Verify HALO_AUTO_LIGER_BACKBONE default, toggle, and BnB 4-bit QLoRA skip guard."""
    monkeypatch.delenv("HALO_AUTO_LIGER_BACKBONE", raising=False)
    assert auto_liger_backbone() is True
    monkeypatch.setenv("HALO_AUTO_LIGER_BACKBONE", "0")
    assert auto_liger_backbone() is False

    assert _is_bnb_4bit_quant(None) is False
    assert _is_bnb_4bit_quant(type("Q", (), {"load_in_4bit": True})()) is True
    assert _is_bnb_4bit_quant(type("Q", (), {"quant_method": "bitsandbytes"})()) is True
    assert _is_bnb_4bit_quant(type("Q", (), {"quant_method": "fp8", "load_in_4bit": False})()) is False


def test_y3_static_flash_kv_cache_and_t2_rollback_exact_parity() -> None:
    """Verify StaticFlashKVCache + per-row cache_seqlens rollback matches DynamicCache bit-identically."""
    torch.manual_seed(777)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        tie_word_embeddings=False,
        attn_implementation="eager",
    )
    model = Qwen3ForCausalLM(cfg).float()
    gen = UniversalInEngineGenerator(model, pad_token_id=0)
    assert gen._can_use_static_flash_kv() is True

    # Ragged prompts with repeated 4-grams to trigger T2 speculative drafting + partial rollback
    prompts_1 = [[5, 6, 7, 8, 9, 10, 5, 6, 7, 8]]
    prompts_2 = [
        [5, 6, 7, 8, 9, 10, 5, 6, 7, 8],
        [1, 2, 3, 4, 11, 12],
    ]
    for prompts in (prompts_1, prompts_2):
        ref_k1 = gen.generate(
            prompts,
            max_new_tokens=16,
            temperature=0.0,
            use_speculative=False,
            use_head_sniper=False,
            use_static_kv=False,
        )
        stat_k1 = gen.generate(
            prompts,
            max_new_tokens=16,
            temperature=0.0,
            use_speculative=False,
            use_head_sniper=False,
            use_static_kv=True,
        )
        stat_t2 = gen.generate(
            prompts, max_new_tokens=16, temperature=0.0, use_speculative=True, use_head_sniper=True, use_static_kv=True
        )
        assert stat_k1["completion_ids"] == ref_k1["completion_ids"]
        assert stat_t2["completion_ids"] == ref_k1["completion_ids"]
        for row_ref, row_stat, row_t2 in zip(
            ref_k1["logprobs"], stat_k1["logprobs"], stat_t2["logprobs"], strict=True
        ):
            torch.testing.assert_close(torch.tensor(row_stat), torch.tensor(row_ref), atol=1e-4, rtol=1e-4)
            torch.testing.assert_close(torch.tensor(row_t2), torch.tensor(row_ref), atol=1e-4, rtol=1e-4)
        assert model.config._attn_implementation == "eager"


def test_y4_hybrid_flash_sliding_packed_doc_and_sku_parity(monkeypatch) -> None:
    """Verify packed-doc sliding_causal_documents, varlen forward/backward parity, and SM120 vs SM100 SKU guard."""
    monkeypatch.delenv("HALO_HYBRID_FLASH_SLIDING", raising=False)
    assert hybrid_flash_sliding() is True

    # 1. Packed multi-document sliding causal mask (B=2, S=14, window=4)
    bsz, seq, window = 2, 14, 4
    doc_ids = torch.tensor(
        [
            [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1],
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    pos = torch.arange(seq)
    causal_win = (pos[None, :] <= pos[:, None]) & ((pos[:, None] - pos[None, :]) < window)
    same_doc = doc_ids[:, :, None] == doc_ids[:, None, :]
    mask = (causal_win[None, :, :] & same_doc).unsqueeze(1)  # [B, 1, S, S]

    docs = sdpa_flex_sliding.sliding_causal_documents(mask, window)
    assert docs is not None
    cu_seqlens, max_len = docs
    assert cu_seqlens.tolist() == [0, 6, 14, 23, 28]
    assert max_len == 9
    # Wrong window or non-sliding mask must be rejected cleanly
    assert sdpa_flex_sliding.sliding_causal_documents(mask, window + 2) is None

    # 2. Exact forward + backward parity of _hybrid_flash_sliding_attention vs masked SDPA on packed GQA docs
    def _mock_varlen_fa(
        q_flat: torch.Tensor,
        k_flat: torch.Tensor,
        v_flat: torch.Tensor,
        cu_q: torch.Tensor,
        cu_k: torch.Tensor,
        _max_q: int,
        _max_k: int,
        *,
        softmax_scale: float,
        causal: bool,
        window_size: tuple[int, int],
    ) -> tuple[torch.Tensor, None]:
        del cu_k
        assert causal is True
        w_left, w_right = window_size
        assert w_right == 0
        h_q, h_kv = q_flat.shape[1], k_flat.shape[1]
        group = h_q // h_kv
        out = torch.empty_like(q_flat)
        bounds = cu_q.tolist()
        for s0, s1 in zip(bounds[:-1], bounds[1:], strict=True):
            q_d = q_flat[s0:s1].transpose(0, 1).unsqueeze(0)  # [1, H_q, L, D]
            k_d = k_flat[s0:s1].transpose(0, 1).unsqueeze(0).repeat_interleave(group, dim=1)
            v_d = v_flat[s0:s1].transpose(0, 1).unsqueeze(0).repeat_interleave(group, dim=1)
            p = torch.arange(s1 - s0, device=q_flat.device)
            m = ((p[None, :] <= p[:, None]) & ((p[:, None] - p[None, :]) <= w_left)).unsqueeze(0).unsqueeze(0)
            y_d = F.scaled_dot_product_attention(q_d, k_d, v_d, attn_mask=m, scale=softmax_scale)
            out[s0:s1] = y_d[0].transpose(0, 1)
        return out, None

    torch.manual_seed(808)
    q = torch.randn((bsz, 4, seq, 32), dtype=torch.bfloat16, requires_grad=True)
    k = torch.randn((bsz, 2, seq, 32), dtype=torch.bfloat16, requires_grad=True)
    v = torch.randn((bsz, 2, seq, 32), dtype=torch.bfloat16, requires_grad=True)
    q_ref = q.detach().clone().requires_grad_(True)
    k_ref = k.detach().clone().requires_grad_(True)
    v_ref = v.detach().clone().requires_grad_(True)
    scale = 32**-0.5

    monkeypatch.setattr(
        sdpa_flex_sliding,
        "_resolve_hybrid_flash_varlen_fn",
        lambda _dev: ("flash_attention_2", _mock_varlen_fa, frozenset({"softmax_scale", "causal", "window_size"})),
    )
    out_flash = sdpa_flex_sliding._hybrid_flash_sliding_attention(q, k, v, mask, scale=scale, window=window)
    assert out_flash is not None
    grad_out = torch.randn_like(out_flash)
    out_flash.backward(grad_out)

    k_rep = k_ref.repeat_interleave(2, dim=1)
    v_rep = v_ref.repeat_interleave(2, dim=1)
    out_ref = F.scaled_dot_product_attention(q_ref, k_rep, v_rep, attn_mask=mask, scale=scale).transpose(1, 2)
    out_ref.backward(grad_out)

    torch.testing.assert_close(out_flash, out_ref, atol=1e-2, rtol=1e-2)
    torch.testing.assert_close(q.grad, q_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(k.grad, k_ref.grad, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(v.grad, v_ref.grad, atol=2e-2, rtol=2e-2)

    # 3. SKU guard: SM120 (RTX PRO 6000) MUST NOT import flash_attn.cute (SM100 tcgen05 FA4)!
    monkeypatch.undo()
    attempted_modules: list[str] = []

    def _fake_import(name: str) -> Any:
        attempted_modules.append(name)
        raise ImportError(name)

    monkeypatch.setattr(sdpa_flex_sliding, "_hybrid_flash_varlen_cache", {})
    monkeypatch.setattr(sdpa_flex_sliding.importlib, "import_module", _fake_import)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 0))
    assert sdpa_flex_sliding._resolve_hybrid_flash_varlen_fn(torch.device("cuda", 0)) is None
    assert "flash_attn.cute" not in attempted_modules
    assert attempted_modules == ["flash_attn"]

    attempted_modules.clear()
    monkeypatch.setattr(sdpa_flex_sliding, "_hybrid_flash_varlen_cache", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (10, 0))
    assert sdpa_flex_sliding._resolve_hybrid_flash_varlen_fn(torch.device("cuda", 0)) is None
    assert attempted_modules == ["flash_attn.cute", "flash_attn"]

    attempted_modules.clear()
    monkeypatch.setattr(sdpa_flex_sliding, "_hybrid_flash_varlen_cache", {})
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (9, 0))
    assert sdpa_flex_sliding._resolve_hybrid_flash_varlen_fn(torch.device("cuda", 0)) is None
    assert attempted_modules == ["flash_attn_interface", "flash_attn_3", "flash_attn"]


def test_f1_f2_f3_zero_signal_adamw_single_pass_bf16_and_fractional_gc(monkeypatch) -> None:
    """Verify F1 zero-signal AdamW momentum parity, F2 single-pass selective_log_softmax BF16 parity, and F3 partial GC."""
    # 1. F1 + F2: 5-step BF16 B=8 Offline-GRPO (incl. zero-adv & fully-clamped zero-signal steps) vs stock AdamW
    torch.manual_seed(909)
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=True,
        attn_implementation="eager",
    )
    m_ref = Qwen3ForCausalLM(cfg).bfloat16()
    m_eng = copy.deepcopy(m_ref)
    opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-3, weight_decay=0.0)
    opt_eng = torch.optim.AdamW(m_eng.parameters(), lr=1e-3, weight_decay=0.0)
    eng = UniversalOVGRPOEngine(m_eng, vocab_tile=64)
    assert eng._can_use_single_pass_head(128, m_eng.get_output_embeddings().weight, None) is True

    # Step 0: active signal (builds AdamW momentum); Step 1: all-zero adv; Step 2: fully clamped neg adv; Step 3: active
    step_modes = ("active", "zero_adv", "clamped_neg", "active")
    for step, mode in enumerate(step_modes):
        torch.manual_seed(1100 + step)
        bsz, p_len, c_len = 8, 8, 12
        p_ids = torch.randint(1, 256, (bsz, p_len))
        p_mask = torch.ones((bsz, p_len), dtype=torch.long)
        for b in range(bsz):
            p_mask[b, : (b % 3)] = 0
            p_ids[b, : (b % 3)] = 0
        c_ids = torch.randint(1, 256, (bsz, c_len))
        c_mask = torch.zeros((bsz, c_len), dtype=torch.long)
        for b in range(bsz):
            clen = 4 + (b * 2) % (c_len - 4)
            c_mask[b, :clen] = 1
            c_ids[b, clen:] = 0
        if mode == "zero_adv":
            adv = torch.zeros(bsz, dtype=torch.float32)
            min_lp = -0.5
        elif mode == "clamped_neg":
            adv = torch.full((bsz,), -1.0, dtype=torch.float32)
            min_lp = -1e-4  # forces every token logp < min_lp -> zero gradient everywhere!
        else:
            adv = torch.randn(bsz, dtype=torch.float32)
            min_lp = -0.5
        gsize = torch.full((bsz,), 4, dtype=torch.long)

        opt_ref.zero_grad(set_to_none=True)
        full_ids = torch.cat([p_ids, c_ids], dim=1)
        full_mask = torch.cat([p_mask, c_mask], dim=1)
        logits = m_ref(input_ids=full_ids, attention_mask=full_mask, logits_to_keep=c_len + 1).logits[:, :-1, :][
            :, -c_len:
        ]
        logps_ref = selective_log_softmax(logits, c_ids)
        norm = offline_loss_normalizer(c_mask.sum(dim=1).float(), gsize, loss_type="dapo", max_completion_length=c_len)
        pt_ref, _ = offline_token_objective(
            clamp_negative_advantage_logps(logps_ref, adv, min_lp),
            logps_ref,
            adv,
            policy_gradient_formulation="prob_weighted",
            beta=0.0,
        )
        loss_ref = offline_loss(pt_ref, c_mask, gsize, loss_type="dapo", max_completion_length=c_len, normalizer=norm)
        loss_ref.backward()
        opt_ref.step()

        opt_eng.zero_grad(set_to_none=True)
        row_denom = gsize.float() * resolve_loss_divisor(norm)
        out_eng = eng.run_microbatch(
            prompt_ids=p_ids,
            prompt_mask=p_mask,
            completion_ids=c_ids,
            completion_mask=c_mask,
            advantages=adv,
            loss_type="dapo",
            pg_formulation="prob_weighted",
            offline_row_denom=row_denom,
            min_log_prob=min_lp,
        )
        if mode in ("zero_adv", "clamped_neg"):
            # F1: all trainable params must carry zero grad tensors (not None) so AdamW still decays momentum.
            assert all(p.grad is not None and float(p.grad.abs().max()) == 0.0 for p in m_eng.parameters())
        opt_eng.step()

        torch.testing.assert_close(out_eng["loss"], loss_ref.detach(), atol=1e-4, rtol=1e-4)

    for (name, p_ref), (_, p_eng) in zip(m_ref.named_parameters(), m_eng.named_parameters(), strict=True):
        torch.testing.assert_close(p_eng.data, p_ref.data, atol=2e-3, rtol=2e-3, msg=f"F1/F2 drift on {name}")

    # 2. F3: Step-1 unallocated AdamW state reservation + fractional k-layer GC suspension & clean restore
    m_gc = Qwen3ForCausalLM(cfg).float()
    m_gc.gradient_checkpointing_enable()
    sft_eng = UniversalSFTEngine(m_gc, vocab_tile=64)
    grpo_eng = UniversalOVGRPOEngine(m_gc, vocab_tile=64)
    assert all(getattr(layer, "gradient_checkpointing", False) is True for layer in grpo_eng.layers)

    toggled = suspend_gradient_checkpointing_layers(grpo_eng.layer_backbone, grpo_eng.layers, 2)
    assert [getattr(layer, "gradient_checkpointing", False) for layer in grpo_eng.layers] == [True, True, False, False]
    restore_gradient_checkpointing(toggled)
    assert [getattr(layer, "gradient_checkpointing", False) for layer in grpo_eng.layers] == [True, True, True, True]

    # Simulate Qwen3-4B on 96 GiB GPU at Step 1 (memory_allocated = 8 GiB weights only, before AdamW m/v allocated!)
    for engine in (sft_eng, grpo_eng):
        engine.hidden_size = 2560
        engine.intermediate_size = 9728
        engine.num_layers = 36
        engine._first_trainable_layer = 0
        engine._param_bytes = 8 * (1024**3)
        engine._trainable_local_elems = (
            4_000_000_000  # reserves 32 GiB AdamW+grad -> eff_used = 40 GiB, avail = 48 GiB
        )
        engine.device = torch.device("cuda", 0)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx: type("Props", (), {"total_memory": 96 * (1024**3)})(),
    )
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _idx: 8 * (1024**3))
    for engine in (sft_eng, grpo_eng):
        assert engine._direct_suspend_gc_layers(1400) == 36
        k_12k = engine._direct_suspend_gc_layers(12000)
        k_20k = engine._direct_suspend_gc_layers(20000)
        assert 20 <= k_12k < 36, f"Expected partial GC at 12k tokens on Step 1, got {k_12k}"
        assert 10 <= k_20k < k_12k, f"Expected fractional GC at 20k tokens, got {k_20k}"


def test_universal_ov_grpo_packed_varlen_parity_and_gc_budget(monkeypatch) -> None:
    """Verify zero-pad build_packed_rows varlen packing, exact B>1 Offline-GRPO gradient parity, and real-token GC budget."""
    torch.manual_seed(909)
    cfg = Qwen3Config(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        tie_word_embeddings=True,
        attn_implementation="eager",
    )
    m_ref = Qwen3ForCausalLM(cfg).float()
    m_eng = copy.deepcopy(m_ref)
    eng = UniversalOVGRPOEngine(m_eng, vocab_tile=32)

    # 1. Backend predicate: eager/sdpa refused; flash_attention_2 / flash_attention_3 / sdpa_flex_sliding admitted.
    assert eng._can_pack_varlen_rows() is False
    for impl, expected in (
        ("eager", False),
        ("sdpa", False),
        ("flash_attention_2", True),
        ("flash_attention_3", True),
        ("sdpa_flex_sliding", True),
    ):
        m_eng.config._attn_implementation = impl
        assert eng._can_pack_varlen_rows() is expected, f"Unexpected _can_pack_varlen_rows for {impl}"
    m_eng.config._attn_implementation = "eager"

    # 2. _try_build_packed_batch on B=8 ragged left/right-padded rows (including an empty-completion row!).
    bsz, p_len, c_len = 8, 10, 24
    prompt_lens = [3, 10, 2, 7, 4, 9, 5, 6]
    comp_lens = [5, 22, 0, 8, 3, 12, 1, 6]
    prompt_ids = torch.zeros((bsz, p_len), dtype=torch.long)
    prompt_mask = torch.zeros((bsz, p_len), dtype=torch.long)
    comp_ids = torch.zeros((bsz, c_len), dtype=torch.long)
    comp_mask = torch.zeros((bsz, c_len), dtype=torch.long)
    for i, (pl, cl) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        prompt_ids[i, p_len - pl :] = torch.randint(1, 96, (pl,))
        prompt_mask[i, p_len - pl :] = 1
        if cl > 0:
            comp_ids[i, :cl] = torch.randint(1, 96, (cl,))
            comp_mask[i, :cl] = 1
    active_c = max(comp_lens)
    full_ids = torch.cat([prompt_ids, comp_ids[:, :active_c]], dim=1)
    full_mask = torch.cat([prompt_mask, comp_mask[:, :active_c]], dim=1)

    bundle = eng._try_build_packed_batch(full_ids, full_mask, active_c, p_len)
    assert bundle is not None
    packed, flat_starts, lo_t = bundle
    assert int(packed.input_ids.numel()) == sum(prompt_lens) + sum(comp_lens)
    assert int(packed.input_ids.numel()) < int(full_ids.numel()) // 2

    nz = comp_mask[:, :active_c].bool().nonzero(as_tuple=False)
    row_idx, col_idx = nz[:, 0], nz[:, 1]
    pred_t = (p_len - 1) + col_idx
    flat_pred = flat_starts[row_idx] + (pred_t - lo_t[row_idx])
    assert torch.equal(packed.input_ids[0, flat_pred + 1], comp_ids[row_idx, col_idx])
    expected_pos = (p_len - 1 - lo_t[row_idx]) + col_idx
    assert torch.equal(packed.position_ids[0, flat_pred], expected_pos)

    # 3. End-to-end B=4 Offline-GRPO packed forward+backward parity against stock 2D padded reference.
    p4, pm4 = prompt_ids[:4], prompt_mask[:4]
    c4, cm4 = comp_ids[:4], comp_mask[:4]
    adv4 = torch.tensor([1.0, -0.7, 0.5, -1.2], dtype=torch.float32)
    gsize4 = torch.full((4,), 4, dtype=torch.long)

    # Stock 2D reference (each row scored with its exact left/right attention mask)
    full_ids4 = torch.cat([p4, c4], dim=1)
    full_mask4 = torch.cat([pm4, cm4], dim=1)
    logits_ref = m_ref(input_ids=full_ids4, attention_mask=full_mask4, logits_to_keep=c_len + 1).logits[:, :-1, :]
    logps_ref = selective_log_softmax(logits_ref, c4)
    per_tok_ref, _ = offline_token_objective(
        clamp_negative_advantage_logps(logps_ref, adv4, -0.5),
        logps_ref,
        adv4,
        policy_gradient_formulation="prob_weighted",
        beta=0.0,
    )
    norm4 = offline_loss_normalizer(cm4.sum(dim=1).float(), gsize4, loss_type="dapo", max_completion_length=c_len)
    loss_ref = offline_loss(per_tok_ref, cm4, gsize4, loss_type="dapo", max_completion_length=c_len, normalizer=norm4)
    loss_ref.backward()

    # Emulate FlashAttention varlen document isolation on CPU by splitting packed [1, N] at position_ids == 0.
    real_backbone = eng.backbone
    observed_calls: list[tuple[tuple[int, ...], bool]] = []

    def _varlen_isolating_backbone(
        *, input_ids: torch.Tensor, attention_mask: torch.Tensor | None, position_ids: torch.Tensor | None = None, **kw
    ):
        observed_calls.append((tuple(input_ids.shape), attention_mask is None))
        assert attention_mask is None and position_ids is not None
        starts = (position_ids[0] == 0).nonzero(as_tuple=False).squeeze(1).tolist()
        ends = [*starts[1:], int(input_ids.size(1))]
        chunks = [
            real_backbone(
                input_ids=input_ids[:, s:e],
                attention_mask=None,
                position_ids=position_ids[:, s:e],
                use_cache=False,
            ).last_hidden_state
            for s, e in zip(starts, ends, strict=True)
        ]
        return type("Out", (), {"last_hidden_state": torch.cat(chunks, dim=1)})()

    monkeypatch.setattr(eng, "_can_pack_varlen_rows", lambda: True)
    monkeypatch.setattr(eng, "backbone", _varlen_isolating_backbone)
    budgeted_tokens: list[int] = []
    orig_gc_budget = eng._direct_suspend_gc_layers

    def _spy_gc_budget(total_tokens: int) -> int:
        budgeted_tokens.append(total_tokens)
        return orig_gc_budget(total_tokens)

    monkeypatch.setattr(eng, "_direct_suspend_gc_layers", _spy_gc_budget)

    row_denom4 = gsize4.float() * resolve_loss_divisor(norm4)
    out_eng = eng.run_microbatch(
        prompt_ids=p4,
        prompt_mask=pm4,
        completion_ids=c4,
        completion_mask=cm4,
        advantages=adv4,
        loss_type="dapo",
        pg_formulation="prob_weighted",
        offline_row_denom=row_denom4,
        min_log_prob=-0.5,
    )

    expected_real_4 = sum(prompt_lens[:4]) + sum(comp_lens[:4])
    assert observed_calls == [((1, expected_real_4), True)]
    assert budgeted_tokens == [expected_real_4]
    assert expected_real_4 < 4 * (p_len + max(comp_lens[:4]))
    torch.testing.assert_close(out_eng["loss"], loss_ref.detach(), atol=1e-5, rtol=1e-5)
    active_mask4 = cm4.bool()
    torch.testing.assert_close(
        out_eng["logps_2d"][active_mask4], logps_ref.detach()[active_mask4], atol=1e-5, rtol=1e-5
    )
    for (name, p_r), (_, p_e) in zip(m_ref.named_parameters(), m_eng.named_parameters(), strict=True):
        assert p_e.grad is not None, f"Missing grad on {name}"
        torch.testing.assert_close(p_e.grad, p_r.grad, atol=1e-5, rtol=1e-5, msg=f"Packed grad drift on {name}")

    # 4. Hole in attention_mask safely returns None (clean fallback to 2D padded path).
    bad_mask = full_mask.clone()
    bad_mask[0, p_len - 2] = 0
    assert eng._try_build_packed_batch(full_ids, bad_mask, active_c, p_len) is None
    assert eng._try_build_dense_row_spans(full_ids, bad_mask, active_c, p_len) is None


def test_universal_ov_grpo_sdpa_dense_trimmed_parity(monkeypatch) -> None:
    """Verify sdpa B>1 left+right-padded rows run dense attention_mask=None per-row trimmed forward matching < 1e-6."""
    torch.manual_seed(919)
    cfg = Qwen3Config(
        vocab_size=96,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        tie_word_embeddings=True,
        attn_implementation="sdpa",
    )
    m_ref = Qwen3ForCausalLM(cfg).float()
    m_eng = copy.deepcopy(m_ref)
    eng = UniversalOVGRPOEngine(m_eng, vocab_tile=32)
    assert eng._can_pack_varlen_rows() is False

    bsz, p_len, c_len = 4, 10, 20
    prompt_lens = [3, 10, 2, 7]
    comp_lens = [5, 18, 0, 8]
    p_ids = torch.zeros((bsz, p_len), dtype=torch.long)
    p_mask = torch.zeros((bsz, p_len), dtype=torch.long)
    c_ids = torch.zeros((bsz, c_len), dtype=torch.long)
    c_mask = torch.zeros((bsz, c_len), dtype=torch.long)
    for i, (pl, cl) in enumerate(zip(prompt_lens, comp_lens, strict=True)):
        p_ids[i, p_len - pl :] = torch.randint(1, 96, (pl,))
        p_mask[i, p_len - pl :] = 1
        if cl > 0:
            c_ids[i, :cl] = torch.randint(1, 96, (cl,))
            c_mask[i, :cl] = 1
    adv = torch.tensor([1.0, -0.7, 0.5, -1.2], dtype=torch.float32)
    gsize = torch.full((bsz,), bsz, dtype=torch.long)

    # Stock Halo 2D padded reference (exact match to OfflineGRPOTrainer._scores_full_logits with left+right padding)
    full_ids = torch.cat([p_ids, c_ids], dim=1)
    full_mask = torch.cat([p_mask, c_mask], dim=1)
    logits_ref = m_ref(input_ids=full_ids, attention_mask=full_mask, logits_to_keep=c_len + 1).logits[:, :-1, :]
    logps_ref = selective_log_softmax(logits_ref, c_ids)
    per_tok_ref, _ = offline_token_objective(
        clamp_negative_advantage_logps(logps_ref, adv, -0.5),
        logps_ref,
        adv,
        policy_gradient_formulation="prob_weighted",
        beta=0.0,
    )
    norm = offline_loss_normalizer(c_mask.sum(dim=1).float(), gsize, loss_type="dapo", max_completion_length=c_len)
    loss_ref = offline_loss(per_tok_ref, c_mask, gsize, loss_type="dapo", max_completion_length=c_len, normalizer=norm)
    loss_ref.backward()

    # Spy backbone calls & GC token budget on UniversalOVGRPOEngine
    orig_backbone = eng.backbone
    seen_shapes: list[tuple[tuple[int, ...], bool]] = []

    def _spy_backbone(*, input_ids: torch.Tensor, attention_mask: torch.Tensor | None, **kw):
        seen_shapes.append((tuple(input_ids.shape), attention_mask is None))
        return orig_backbone(input_ids=input_ids, attention_mask=attention_mask, **kw)

    budgeted_tokens: list[int] = []
    orig_gc = eng._direct_suspend_gc_layers

    def _spy_gc(total_tokens: int) -> int:
        budgeted_tokens.append(total_tokens)
        return orig_gc(total_tokens)

    monkeypatch.setattr(eng, "backbone", _spy_backbone)
    monkeypatch.setattr(eng, "_direct_suspend_gc_layers", _spy_gc)

    row_denom = gsize.float() * resolve_loss_divisor(norm)
    out_eng = eng.run_microbatch(
        prompt_ids=p_ids,
        prompt_mask=p_mask,
        completion_ids=c_ids,
        completion_mask=c_mask,
        advantages=adv,
        loss_type="dapo",
        pg_formulation="prob_weighted",
        offline_row_denom=row_denom,
        min_log_prob=-0.5,
    )

    expected_real = sum(prompt_lens) + sum(comp_lens)
    assert seen_shapes == [((1, pl + cl), True) for pl, cl in zip(prompt_lens, comp_lens, strict=True)]
    assert budgeted_tokens == [expected_real]
    torch.testing.assert_close(out_eng["loss"], loss_ref.detach(), atol=1e-6, rtol=1e-6)
    active = c_mask.bool()
    torch.testing.assert_close(out_eng["logps_2d"][active], logps_ref.detach()[active], atol=1e-6, rtol=1e-6)
    for (name, p_r), (_, p_e) in zip(m_ref.named_parameters(), m_eng.named_parameters(), strict=True):
        assert p_e.grad is not None, f"Missing grad on {name}"
        torch.testing.assert_close(p_e.grad, p_r.grad, atol=1e-6, rtol=1e-6, msg=f"SDPA dense-trimmed drift on {name}")


def test_sdpa_flex_sliding_global_cu_seqlens_block_mask_parity() -> None:
    """Verify global (sliding_window=None) SDPA isolates packed docs via cu_seq_lens_q with 0 cross-doc leakage."""
    torch.manual_seed(929)
    cu = torch.tensor([0, 4, 9, 12], dtype=torch.int32)
    mask = sdpa_flex_sliding.block_diagonal_causal_mask_from_cu_seqlens(cu, 12)
    assert mask.shape == (1, 1, 12, 12) and mask.dtype == torch.bool
    # Exact cache hit on repeated call
    assert sdpa_flex_sliding.block_diagonal_causal_mask_from_cu_seqlens(cu, 12) is mask

    # Verify per-doc isolation inside flex_sliding_attention when attention_mask=None and cu_seq_lens_q is supplied.
    q = torch.randn(1, 2, 12, 16)
    k = torch.randn(1, 2, 12, 16)
    v = torch.randn(1, 2, 12, 16)
    mod = type("DummyAttn", (), {"is_causal": True, "scaling": 16**-0.5})()
    out_packed, _ = sdpa_flex_sliding.flex_sliding_attention(
        mod, q, k, v, attention_mask=None, scaling=16**-0.5, sliding_window=None, cu_seq_lens_q=cu
    )
    # Compare against independent per-document causal SDPA
    ref_chunks = []
    for s, e in ((0, 4), (4, 9), (9, 12)):
        ref_i = F.scaled_dot_product_attention(
            q[:, :, s:e], k[:, :, s:e], v[:, :, s:e], is_causal=True, scale=16**-0.5
        )
        ref_chunks.append(ref_i.transpose(1, 2))
    out_ref = torch.cat(ref_chunks, dim=1)
    torch.testing.assert_close(out_packed, out_ref, atol=1e-6, rtol=1e-6)

    # Perturb doc 0 heavily and confirm doc 1 & doc 2 outputs are bit-identical (zero cross-doc leak).
    k2, v2 = k.clone(), v.clone()
    k2[:, :, :4] *= 1e4
    v2[:, :, :4] *= 1e4
    out_pert, _ = sdpa_flex_sliding.flex_sliding_attention(
        mod, q, k2, v2, attention_mask=None, scaling=16**-0.5, sliding_window=None, cu_seq_lens_q=cu
    )
    torch.testing.assert_close(out_pert[:, 4:], out_packed[:, 4:], atol=0.0, rtol=0.0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
