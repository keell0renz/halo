"""Universal zero-logit-plane, VRAM-adaptive SFT engine for Full-FT and PEFT/LoRA.

Computes active-target-only 16k-vocab-tiled ``HeadTransform`` cross-entropy, accuracy, and entropy without
allocating ``[B, S, V]`` FP32 logits, supporting 1-GPU, FSDP2 (``DTensor``), and ``EP >= 2`` topologies.
Builds on ``keell0renz/ov-grpo`` (MIT)."""

from __future__ import annotations

import contextlib
import inspect
import logging
import sys
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.fsdp import FSDPModule

from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.hardware import available_host_ram_bytes
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lowp.stochastic_rounding import stochastic_rms_step_bf16_
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM, HeadTransform, resolve_head_transform
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers, hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.trainers.grpo.in_engine.universal_ov_grpo import (
    agree_int_min_world,
    extract_linear_and_lora,
    find_final_norm,
    get_raw_tensor_data,
    resolve_regular_tensors,
    restore_gradient_checkpointing,
    should_enable_universal_zero_state,
    suspend_gradient_checkpointing,
    suspend_gradient_checkpointing_layers,
)

logger = logging.getLogger(__name__)

_GPU_BOUNDARY_CACHE_BUDGET_BYTES = 10 * (1024**3)  # 10 GiB max GPU boundary cache in Regime B
_DIRECT_HEADROOM_RESERVE_BYTES = 8 * (1024**3)  # 8 GiB safety cushion for Regime A
_EXCLUDED_BACKBONE_KEYS = frozenset({"labels", "return_loss", "_prediction_loss_only", "num_items_in_batch"})


def ep_sharded_param_groups(model: nn.Module) -> dict[int, tuple[Any, int]]:
    """Map ``id(param)`` of EP-sharded expert parameters to ``(dp_group, dp_size)``."""
    sharded: dict[int, tuple[Any, int]] = {}
    for _, ep_layer in named_ep_layers(model):
        if ep_layer.ep_size <= 1:
            continue
        dp_group = getattr(ep_layer.ep_config, "expert_replica_group", None)
        dp_ranks = getattr(ep_layer.ep_config, "expert_replica_ranks", None)
        dp_size = len(dp_ranks) if dp_ranks else 1
        for _, p in ep_layer.expert_named_params():
            sharded[id(p)] = (dp_group, dp_size)
    return sharded


def ep_dp_hooked_param_ids(model: nn.Module) -> set[int]:
    """Return ``id(param)`` of parameters that ``EPGradSyncMixin`` already averages via in-backward hooks."""
    hooked: set[int] = set()
    for _, ep_layer in named_ep_layers(model):
        if ep_layer.ep_config.uses_backward_grad_hooks and ep_layer.ep_config.has_grad_sync_peers:
            for _, p in ep_layer._dp_averaged_named_params():
                hooked.add(id(p))
    return hooked


def ep_sweep_reduces_world(model: nn.Module) -> bool:
    """Return True when ``GradientSyncMixin._run_deferred_grad_sweep`` averages all non-DTensor world params."""
    for _, ep_layer in named_ep_layers(model):
        return bool(ep_layer.ep_config.sweep_reduces_across_replicas)
    return False


def resolve_router_aux_loss_fn(model: nn.Module) -> tuple[Callable[..., torch.Tensor], int, int] | None:
    """Resolve ``(load_balancing_loss_func, num_experts, top_k)`` for a model whose forward adds router aux loss."""
    base_model = base_transformers_model(model)
    mod = sys.modules.get(type(base_model).__module__)
    lb_fn = getattr(mod, "load_balancing_loss_func", None) if mod is not None else None
    if not callable(lb_fn):
        return None
    tcfg = text_config(getattr(base_model, "config", None))
    num_experts = getattr(
        base_model,
        "num_experts",
        getattr(tcfg, "num_local_experts", getattr(tcfg, "num_experts", None)),
    )
    top_k = getattr(
        base_model,
        "num_experts_per_tok",
        getattr(tcfg, "num_experts_per_tok", getattr(tcfg, "top_k", None)),
    )
    if not (isinstance(num_experts, int) and num_experts > 0 and isinstance(top_k, int) and top_k > 0):
        return None
    return lb_fn, num_experts, top_k


class _TiledHeadCEFn(torch.autograd.Function):
    """Differentiable 16k-vocab-tiled active-target ``HeadTransform`` CE without ``[M, V]`` logit allocation."""

    @staticmethod
    def forward(  # type: ignore[override]
        ctx: Any,
        h_active: torch.Tensor,  # [M, D]
        w_base: torch.Tensor,  # [V_full, D]
        b_base: torch.Tensor | None,
        lora_a: torch.Tensor | None,
        lora_b: torch.Tensor | None,
        target_ids: torch.Tensor,  # [M]
        grad_scale: torch.Tensor,  # scalar fp32
        head_transform: HeadTransform,
        vocab_tile: int,
        lora_scale: float,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m_act = int(h_active.shape[0])
        device = h_active.device
        h_scaled = head_transform.scale_hidden(h_active)
        w_kept, b_kept = head_transform.kept_rows(w_base, b_base)
        vocab_n = int(w_kept.shape[0])

        h_lora_a: torch.Tensor | None = None
        lora_b_data: torch.Tensor | None = None
        if lora_a is not None and lora_b is not None:
            la_cast = lora_a.to(w_kept.dtype) if w_kept.dtype == torch.bfloat16 else lora_a
            lb_cast = lora_b[:vocab_n].to(w_kept.dtype) if w_kept.dtype == torch.bfloat16 else lora_b[:vocab_n]
            h_lora_a = F.linear(h_scaled.to(la_cast.dtype), la_cast)
            lora_b_data = lb_cast

        max_val = torch.full((m_act,), float("-inf"), device=device, dtype=torch.float32)
        sum_exp = torch.zeros((m_act,), device=device, dtype=torch.float32)
        sum_s_exp = torch.zeros((m_act,), device=device, dtype=torch.float32)
        best_logit = torch.full((m_act,), float("-inf"), device=device, dtype=torch.float32)
        best_idx = torch.zeros((m_act,), device=device, dtype=torch.long)
        target_s = torch.zeros((m_act,), device=device, dtype=torch.float32)

        for v0 in range(0, vocab_n, vocab_tile):
            v1 = min(v0 + vocab_tile, vocab_n)
            w_t = w_kept[v0:v1]
            b_t = b_kept[v0:v1] if b_kept is not None else None
            z = F.linear(h_scaled.to(w_t.dtype), w_t, b_t).float()
            if h_lora_a is not None and lora_b_data is not None:
                z.add_(F.linear(h_lora_a, lora_b_data[v0:v1]).float(), alpha=lora_scale)

            s = z * head_transform.logit_scale if head_transform.logit_scale is not None else z
            if head_transform.softcap is not None:
                cap = head_transform.softcap
                s = torch.tanh(s / cap) * cap

            tile_best_val, tile_best_rel = s.max(dim=-1)
            better = tile_best_val > best_logit
            best_logit = torch.where(better, tile_best_val, best_logit)
            best_idx = torch.where(better, tile_best_rel + v0, best_idx)

            new_max = torch.maximum(max_val, tile_best_val)
            rescale = torch.exp(max_val - new_max)
            exp_s = torch.exp(s - new_max.unsqueeze(1))
            sum_exp = sum_exp * rescale + exp_s.sum(dim=-1)
            sum_s_exp = sum_s_exp * rescale + (s * exp_s).sum(dim=-1)
            max_val = new_max

            in_tile = (target_ids >= v0) & (target_ids < v1)
            if bool(in_tile.any()):
                idx_m = in_tile.nonzero(as_tuple=False).squeeze(1)
                target_s[idx_m] = s[idx_m, target_ids[idx_m] - v0]

        lse = max_val + torch.log(sum_exp.clamp_min(1e-30))
        nll_sum = (lse - target_s).sum()
        entropy_sum = (lse - (sum_s_exp / sum_exp.clamp_min(1e-30))).sum()
        correct_sum = (best_idx == target_ids).sum()
        ce_loss = nll_sum * grad_scale

        ctx.save_for_backward(h_active, w_base, b_base, lora_a, lora_b, target_ids, lse, grad_scale)
        ctx.head_transform = head_transform
        ctx.vocab_tile = vocab_tile
        ctx.lora_scale = lora_scale
        ctx.mark_non_differentiable(correct_sum, entropy_sum)
        return ce_loss, correct_sum, entropy_sum

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,
        grad_loss: torch.Tensor,
        _grad_correct: torch.Tensor | None,
        _grad_entropy: torch.Tensor | None,
    ) -> tuple[Any, ...]:
        h_active, w_base, b_base, lora_a, lora_b, target_ids, lse, grad_scale = ctx.saved_tensors
        head_transform: HeadTransform = ctx.head_transform
        vocab_tile: int = ctx.vocab_tile
        lora_scale: float = ctx.lora_scale

        m_act, hidden_d = h_active.shape
        device = h_active.device
        eff_scale = grad_scale * grad_loss.float()

        need_h = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        need_b = bool(b_base is not None and ctx.needs_input_grad[2])
        need_la = bool(lora_a is not None and ctx.needs_input_grad[3])
        need_lb = bool(lora_b is not None and ctx.needs_input_grad[4])

        h_scaled = head_transform.scale_hidden(h_active)
        w_kept, b_kept = head_transform.kept_rows(w_base, b_base)
        vocab_n = int(w_kept.shape[0])

        h_lora_a: torch.Tensor | None = None
        lora_b_data: torch.Tensor | None = None
        if lora_a is not None and lora_b is not None:
            la_cast = lora_a.to(w_kept.dtype) if w_kept.dtype == torch.bfloat16 else lora_a
            lb_cast = lora_b[:vocab_n].to(w_kept.dtype) if w_kept.dtype == torch.bfloat16 else lora_b[:vocab_n]
            h_lora_a = F.linear(h_scaled.to(la_cast.dtype), la_cast)
            lora_b_data = lb_cast

        d_h_scaled = torch.zeros((m_act, hidden_d), device=device, dtype=torch.float32) if need_h else None
        d_w_lm = torch.zeros_like(w_base) if need_w else None
        d_b_lm = torch.zeros_like(b_base) if (need_b and b_base is not None) else None
        d_la_lm = torch.zeros_like(lora_a, dtype=torch.float32) if (need_la and lora_a is not None) else None
        d_lb_lm = torch.zeros_like(lora_b, dtype=torch.float32) if (need_lb and lora_b is not None) else None

        for v0 in range(0, vocab_n, vocab_tile):
            v1 = min(v0 + vocab_tile, vocab_n)
            w_t = w_kept[v0:v1]
            b_t = b_kept[v0:v1] if b_kept is not None else None
            z = F.linear(h_scaled.to(w_t.dtype), w_t, b_t).float()
            if h_lora_a is not None and lora_b_data is not None:
                z.add_(F.linear(h_lora_a, lora_b_data[v0:v1]).float(), alpha=lora_scale)

            u = z * head_transform.logit_scale if head_transform.logit_scale is not None else z
            if head_transform.softcap is not None:
                cap = head_transform.softcap
                th = torch.tanh(u / cap)
                s = th * cap
            else:
                th = None
                s = u

            probs = torch.exp(s - lse.unsqueeze(1))
            d_s = probs * eff_scale
            in_tile = (target_ids >= v0) & (target_ids < v1)
            if bool(in_tile.any()):
                idx_m = in_tile.nonzero(as_tuple=False).squeeze(1)
                d_s[idx_m, target_ids[idx_m] - v0] -= eff_scale

            d_z = d_s
            if th is not None:
                d_z = d_z * (1.0 - th * th)
            if head_transform.logit_scale is not None:
                d_z = d_z * head_transform.logit_scale

            d_z_cast = d_z.to(w_t.dtype)
            if d_h_scaled is not None:
                d_h_scaled.add_((d_z_cast @ w_t).float())

            if lora_b_data is not None and lora_a is not None:
                d_ha_tile = (d_z_cast @ lora_b_data[v0:v1].to(d_z_cast.dtype)).float()
                if d_h_scaled is not None:
                    d_h_scaled.add_(d_ha_tile @ lora_a.float(), alpha=lora_scale)
                if d_la_lm is not None:
                    d_la_lm.add_(d_ha_tile.T @ h_scaled.float(), alpha=lora_scale)
                if d_lb_lm is not None and h_lora_a is not None:
                    d_lb_lm[v0:v1].add_(d_z.T @ h_lora_a.float(), alpha=lora_scale)

            if d_w_lm is not None:
                d_w_lm[v0:v1].copy_(d_z_cast.T @ h_scaled.to(d_z_cast.dtype))
            if d_b_lm is not None:
                d_b_lm[v0:v1].copy_(d_z.sum(dim=0).to(d_b_lm.dtype))

        if d_h_scaled is not None and head_transform.hidden_scale is not None:
            d_h_scaled.mul_(head_transform.hidden_scale)

        out_dh = d_h_scaled.to(h_active.dtype) if d_h_scaled is not None else None
        out_dla = d_la_lm.to(lora_a.dtype) if (d_la_lm is not None and lora_a is not None) else None
        out_dlb = d_lb_lm.to(lora_b.dtype) if (d_lb_lm is not None and lora_b is not None) else None
        return out_dh, d_w_lm, d_b_lm, out_dla, out_dlb, None, None, None, None, None


class UniversalSFTEngine:
    """Model-agnostic zero-logit-plane SFT engine with VRAM-adaptive zero-recompute / single-layer pullback."""

    def __init__(
        self,
        model: nn.Module,
        *,
        vocab_tile: int = 16384,
        head_transform: HeadTransform | None = None,
    ) -> None:
        self.model = model
        self.base_model = base_transformers_model(model)
        self.backbone = hidden_state_backbone(model)
        self.layer_backbone = backbone_with_layers(model)
        if self.backbone is None or self.layer_backbone is None:
            raise ValueError(f"{type(self.base_model).__name__} exposes no hidden_state_backbone / decoder layers.")
        layers = decoder_layers(self.layer_backbone)
        if layers is None or len(layers) == 0:
            raise ValueError(f"{type(self.layer_backbone).__name__} exposes no decoder layers.")
        self.layers: nn.ModuleList = layers
        self.num_layers = len(layers)

        self.lm_head = model.get_output_embeddings()
        if self.lm_head is None:
            raise ValueError(f"{type(self.base_model).__name__} exposes no output embedding (lm_head).")
        self.embed_mod = model.get_input_embeddings()
        self.final_norm = find_final_norm(self.layer_backbone)
        self.embed_norm = getattr(self.layer_backbone, "embed_norm", None)

        if head_transform is not None:
            self.head_transform = head_transform
        else:
            try:
                self.head_transform = resolve_head_transform(model)
            except Exception:
                self.head_transform = IDENTITY_HEAD_TRANSFORM

        tcfg = text_config(getattr(self.base_model, "config", None))
        self.hidden_size = int(getattr(tcfg, "hidden_size", 4096) or 4096)
        self.intermediate_size = int(
            getattr(tcfg, "intermediate_size", self.hidden_size * 3) or (self.hidden_size * 3)
        )
        self.device = next(model.parameters()).device
        self.vocab_tile = int(vocab_tile)
        self._accepted_backbone_params = _resolve_accepted_kwargs(self.backbone.forward)
        self._router_aux_spec = resolve_router_aux_loss_fn(model)
        self._step_counter = 0
        self._first_trainable_layer = 0
        self._zero_state = False
        self._has_dtensor = False
        self._param_bytes = 0
        self._trainable_local_elems = 0
        self._param_index_map: dict[int, int] = {id(p): idx for idx, p in enumerate(model.parameters())}
        self._ep_sharded_params: dict[int, tuple[Any, int]] = ep_sharded_param_groups(model)
        self._ep_dp_hooked_params: set[int] = ep_dp_hooked_param_ids(model)
        self._ep_sweep_reduces_world: bool = ep_sweep_reduces_world(model)
        self.refresh_trainability()

    @property
    def first_trainable_layer(self) -> int:
        return self._first_trainable_layer

    @property
    def zero_state(self) -> bool:
        return self._zero_state

    def refresh_trainability(self) -> None:
        """Scan live ``requires_grad`` flags across base weights and PEFT/LoRA adapters."""
        self._has_dtensor = any(hasattr(p, "to_local") for p in self.model.parameters())
        self._zero_state = False if self._has_dtensor else should_enable_universal_zero_state(self.model)
        param_bytes = 0
        trainable_local = 0
        for p in self.model.parameters():
            loc = p.to_local() if hasattr(p, "to_local") else p
            n_el = int(loc.numel())
            param_bytes += n_el * int(loc.element_size())
            if p.requires_grad:
                trainable_local += n_el
        self._param_bytes = param_bytes
        self._trainable_local_elems = trainable_local
        embed_trainable = self.embed_mod is not None and any(p.requires_grad for p in self.embed_mod.parameters())
        if embed_trainable:
            self._first_trainable_layer = 0
            return
        for li in range(self.num_layers):
            if any(p.requires_grad for p in self.layers[li].parameters()):
                self._first_trainable_layer = li
                return
        self._first_trainable_layer = self.num_layers

    def run_microbatch(
        self,
        *,
        inputs: dict[str, Any],
        loss_scale: float = 1.0,
        denom_tokens: torch.Tensor | float | None = None,
        grad_accum_divisor: float = 1.0,
        grad_accum_steps: int = 1,
        aux_loss_coef: float = 0.0,
        sync_grads: bool = True,
        lr_zero_state: float = 1e-5,
        autocast_ctx: Any = None,
        finish_fsdp2: bool = True,
    ) -> dict[str, torch.Tensor]:
        """Execute 1 SFT forward + active-target 16k-tiled head CE + backward, returning loss & metric numerators."""
        self._step_counter += 1
        labels: torch.Tensor = inputs["labels"]  # [B, S]
        input_ids: torch.Tensor = inputs["input_ids"]  # [B, S]
        bsz, seq_len = input_ids.shape
        ctx_fn = autocast_ctx if callable(autocast_ctx) else contextlib.nullcontext
        backbone_kwargs = self._filter_backbone_kwargs(inputs)

        # Prompt-learning prefix safety: align trailing labels.size(1) - 1 positions as in _record_loss_metrics.
        shift_labels = labels[:, 1:]  # [B, S - 1]
        pred_mask = shift_labels != LABEL_IGNORE_INDEX  # [B, S - 1]
        nz = pred_mask.nonzero(as_tuple=False)  # [M_active, 2]
        m_active = int(nz.shape[0])

        world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        wants_aux = float(aux_loss_coef) > 0.0 and self._router_aux_spec is not None
        if wants_aux:
            backbone_kwargs["output_router_logits"] = True

        if not self._zero_state or self._has_dtensor or wants_aux:
            # Regime A: standard autograd backbone + 16k-tiled DTensor-safe head CE (+ optional router aux_loss).
            # Suspend gradient checkpointing on the exact top k layers fitting free VRAM (agreed across ranks).
            use_direct = True
            k_suspend = self._direct_suspend_gc_layers(bsz * seq_len)
            if world_size > 1:
                k_suspend = agree_int_min_world(k_suspend, self.device)
        else:
            use_direct = False
            k_suspend = 0

        if self._step_counter == 1:
            logger.info(
                "UniversalSFTEngine step 1 (regime=%s, suspend_gc_layers=%d/%d, dtensor=%s, zero_state=%s, "
                "first_trainable_layer=%d/%d, active_tokens=%d/%d)",
                "direct_autograd" if use_direct else "single_layer_pullback",
                k_suspend if use_direct else 0,
                self.num_layers,
                self._has_dtensor,
                self._zero_state,
                self._first_trainable_layer,
                self.num_layers,
                m_active,
                bsz * seq_len,
            )

        if use_direct:
            return self._run_direct_autograd(
                backbone_kwargs=backbone_kwargs,
                labels=labels,
                nz=nz,
                shift_labels=shift_labels,
                loss_scale=loss_scale,
                denom_tokens=denom_tokens,
                grad_accum_divisor=grad_accum_divisor,
                grad_accum_steps=grad_accum_steps,
                aux_loss_coef=float(aux_loss_coef) if wants_aux else 0.0,
                sync_grads=sync_grads,
                suspend_gc_layers=k_suspend,
                ctx_fn=ctx_fn,
                finish_fsdp2=finish_fsdp2,
            )

        return self._run_single_layer_pullback(
            backbone_kwargs=backbone_kwargs,
            input_ids=input_ids,
            labels=labels,
            nz=nz,
            shift_labels=shift_labels,
            loss_scale=loss_scale,
            denom_tokens=denom_tokens,
            grad_accum_divisor=grad_accum_divisor,
            sync_grads=sync_grads,
            lr_zero_state=lr_zero_state,
            ctx_fn=ctx_fn,
        )

    # --- internal ---

    def _filter_backbone_kwargs(self, inputs: dict[str, Any]) -> dict[str, Any]:
        kw: dict[str, Any] = {}
        accepts_all = self._accepted_backbone_params is None
        for k, v in inputs.items():
            if k in _EXCLUDED_BACKBONE_KEYS:
                continue
            if accepts_all or k in self._accepted_backbone_params:  # type: ignore[operator]
                kw[k] = v
        kw["use_cache"] = False
        return kw

    def _direct_suspend_gc_layers(self, total_tokens: int) -> int:
        """Return how many decoder layers can run uncheckpointed within free VRAM (reserving Step-1 AdamW state)."""
        if not torch.cuda.is_available() or self.device.type != "cuda":
            return 0
        n_train_layers = max(1, self.num_layers - self._first_trainable_layer)
        bytes_per_tok_layer = (6 * self.hidden_size + 4 * self.intermediate_size) * 2
        bytes_per_layer = max(1, int(total_tokens * bytes_per_tok_layer * 1.25))
        dev_idx = 0 if self.device.index is None else self.device.index
        total_mem = torch.cuda.get_device_properties(dev_idx).total_memory
        used_mem = torch.cuda.memory_allocated(dev_idx)
        opt_grad_bytes = 0 if self._zero_state else (self._trainable_local_elems * 8)
        eff_used = max(used_mem, self._param_bytes + opt_grad_bytes)
        avail_mem = total_mem - eff_used - _DIRECT_HEADROOM_RESERVE_BYTES
        if avail_mem <= 0:
            return 0
        return min(n_train_layers, int(avail_mem // bytes_per_layer))

    def _fits_direct_no_recompute(self, total_tokens: int) -> bool:
        n_train_layers = max(1, self.num_layers - self._first_trainable_layer)
        return self._direct_suspend_gc_layers(total_tokens) >= n_train_layers

    def _run_direct_autograd(
        self,
        *,
        backbone_kwargs: dict[str, Any],
        labels: torch.Tensor,
        nz: torch.Tensor,
        shift_labels: torch.Tensor,
        loss_scale: float,
        denom_tokens: torch.Tensor | float | None,
        grad_accum_divisor: float,
        grad_accum_steps: int,
        aux_loss_coef: float,
        sync_grads: bool,
        suspend_gc_layers: int,
        ctx_fn: Any,
        finish_fsdp2: bool,
    ) -> dict[str, torch.Tensor]:
        """Regime A: autograd backbone + 16k-tiled DTensor-safe head CE (+ optional router aux_loss) + 1 backward."""
        manually_unsharded: list[FSDPModule] = []
        for candidate in (self.model, self.lm_head):
            if isinstance(candidate, FSDPModule) and candidate not in manually_unsharded:
                fsdp_state = candidate._get_fsdp_state()
                if hasattr(fsdp_state, "_lazy_init"):
                    fsdp_state._lazy_init()
                candidate.unshard()
                manually_unsharded.append(candidate)

        saved_gc = suspend_gradient_checkpointing_layers(self.layer_backbone, self.layers, suspend_gc_layers)
        try:
            with torch.enable_grad(), ctx_fn():
                bump_forward_generation()
                backbone_out = self.backbone(**backbone_kwargs)
                last_hidden = (
                    backbone_out.last_hidden_state if hasattr(backbone_out, "last_hidden_state") else backbone_out[0]
                )  # [B, S_full, D]

                m_active = int(nz.shape[0])
                device = last_hidden.device
                base_w, base_b, lm_lora = extract_linear_and_lora(self.lm_head)
                w_use = base_w.full_tensor() if hasattr(base_w, "full_tensor") else base_w
                b_use = base_b.full_tensor() if (base_b is not None and hasattr(base_b, "full_tensor")) else base_b
                if lm_lora is not None:
                    la_raw, lb_raw, lora_scale = lm_lora
                    la_use = la_raw.full_tensor() if hasattr(la_raw, "full_tensor") else la_raw
                    lb_use = lb_raw.full_tensor() if hasattr(lb_raw, "full_tensor") else lb_raw
                else:
                    la_use = lb_use = None
                    lora_scale = 0.0

                if m_active > 0:
                    s_full = int(last_hidden.shape[1])
                    lbl_len = int(labels.shape[1])
                    pred_offset = s_full - lbl_len
                    row_idx = nz[:, 0]
                    col_idx = nz[:, 1]
                    pred_pos = col_idx + pred_offset
                    target_ids = shift_labels[row_idx, col_idx]
                    h_active = last_hidden[row_idx, pred_pos]  # [M_active, D] (graph-attached)

                    if denom_tokens is not None:
                        denom_t = (
                            denom_tokens.to(device=device, dtype=torch.float32)
                            if torch.is_tensor(denom_tokens)
                            else torch.tensor(float(denom_tokens), device=device, dtype=torch.float32)
                        )
                        denom_t = denom_t.clamp_min(1.0)
                        grad_scale = (float(loss_scale) / float(max(grad_accum_divisor, 1.0))) / denom_t
                    else:
                        denom_f = float(max(m_active, 1)) * float(max(grad_accum_divisor, 1.0))
                        grad_scale = torch.tensor(1.0 / denom_f, device=device, dtype=torch.float32)

                    ce_loss, correct_sum, entropy_sum = _TiledHeadCEFn.apply(
                        h_active,
                        w_use,
                        b_use,
                        la_use,
                        lb_use,
                        target_ids,
                        grad_scale,
                        self.head_transform,
                        self.vocab_tile,
                        float(lora_scale),
                    )
                    active_tokens = torch.tensor(m_active, device=device, dtype=torch.long)
                else:
                    ce_loss = (last_hidden.sum().float() * 0.0) + (w_use.sum().float() * 0.0)
                    correct_sum = torch.zeros((), device=device, dtype=torch.long)
                    entropy_sum = torch.zeros((), device=device, dtype=torch.float32)
                    active_tokens = torch.zeros((), device=device, dtype=torch.long)

                total_loss = ce_loss
                aux_loss_tensor: torch.Tensor | None = None
                if aux_loss_coef > 0.0 and self._router_aux_spec is not None:
                    router_logits = getattr(backbone_out, "router_logits", None)
                    if router_logits is not None:
                        lb_fn, num_experts, top_k = self._router_aux_spec
                        aux_loss_tensor = lb_fn(
                            router_logits,
                            num_experts,
                            top_k,
                            backbone_kwargs.get("attention_mask"),
                        )
                        if torch.is_tensor(aux_loss_tensor):
                            aux_term = (
                                aux_loss_coef * aux_loss_tensor.to(device=device, dtype=ce_loss.dtype)
                            ) / float(max(grad_accum_steps, 1))
                            total_loss = total_loss + aux_term

                total_loss.backward()
        finally:
            restore_gradient_checkpointing(saved_gc)
            if finish_fsdp2 and manually_unsharded:
                _complete_unsharded_fsdp2(manually_unsharded)

        world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        if not self._has_dtensor and sync_grads and not self._ep_sweep_reduces_world and world_size > 1:
            ws = float(world_size)
            for p in self.model.parameters():
                if not (p.requires_grad and p.grad is not None and not hasattr(p, "to_local")):
                    continue
                pid = id(p)
                if pid in self._ep_sharded_params or pid in self._ep_dp_hooked_params:
                    continue
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(ws)

        out: dict[str, torch.Tensor] = {
            "loss": total_loss.detach(),
            "correct_sum": correct_sum.detach(),
            "entropy_sum": entropy_sum.detach(),
            "active_tokens": active_tokens.detach(),
        }
        if aux_loss_tensor is not None and torch.is_tensor(aux_loss_tensor):
            out["aux_loss"] = aux_loss_tensor.detach()
        return out

    def _run_single_layer_pullback(
        self,
        *,
        backbone_kwargs: dict[str, Any],
        input_ids: torch.Tensor,
        labels: torch.Tensor,
        nz: torch.Tensor,
        shift_labels: torch.Tensor,
        loss_scale: float,
        denom_tokens: torch.Tensor | float | None,
        grad_accum_divisor: float,
        sync_grads: bool,
        lr_zero_state: float,
        ctx_fn: Any,
    ) -> dict[str, torch.Tensor]:
        """Regime B: 100% inference_mode forward (with pinned-CPU overflow offload) + tiled head + 1-layer pullback."""
        first_li = self._first_trainable_layer
        m_active = int(nz.shape[0])

        # Determine how many boundary layers can stay on GPU vs async-offload to pinned CPU RAM.
        tok_count = int(input_ids.numel())
        per_layer_bytes = tok_count * self.hidden_size * 2
        n_cap = max(0, self.num_layers - first_li)
        gpu_keep_layers = max(2, _GPU_BOUNDARY_CACHE_BUDGET_BYTES // max(per_layer_bytes, 1))
        need_offload = (
            torch.cuda.is_available()
            and self.device.type == "cuda"
            and n_cap > gpu_keep_layers
            and (available_host_ram_bytes() or 0) > (n_cap - gpu_keep_layers) * per_layer_bytes + (8 << 30)
        )
        # Keep the top `gpu_keep_layers` on GPU (consumed first during reverse loop!) and offload lower layers.
        offload_below_li = (self.num_layers - gpu_keep_layers) if need_offload else first_li

        cap_layer_inputs: list[tuple[tuple[Any, ...], dict[str, Any]] | None] = [None] * self.num_layers
        cap_pre_norm: list[torch.Tensor | None] = [None]
        handles: list[Any] = []
        offload_stream = torch.cuda.Stream(device=self.device) if need_offload else None

        if m_active > 0:
            for li in range(first_li, self.num_layers):

                def _build_layer_pre_hook(idx: int):
                    def _pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                        kw_snap = dict(kwargs)
                        if "shared_kv_states" in kw_snap and isinstance(kw_snap["shared_kv_states"], dict):
                            kw_snap["shared_kv_states"] = dict(kw_snap["shared_kv_states"])
                        if (
                            offload_stream is not None
                            and idx < offload_below_li
                            and len(args) > 0
                            and isinstance(args[0], torch.Tensor)
                        ):
                            main_s = torch.cuda.current_stream(self.device)
                            offload_stream.wait_stream(main_s)
                            src_h = args[0]
                            with torch.cuda.stream(offload_stream):
                                cpu_h = torch.empty(src_h.shape, dtype=src_h.dtype, pin_memory=True)
                                cpu_h.copy_(src_h, non_blocking=True)
                            src_h.record_stream(offload_stream)
                            args = (cpu_h, *args[1:])
                        cap_layer_inputs[idx] = (args, kw_snap)

                    return _pre_hook

                handles.append(self.layers[li].register_forward_pre_hook(_build_layer_pre_hook(li), with_kwargs=True))

            if self.final_norm is not None:

                def _norm_pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
                    if args and isinstance(args[0], torch.Tensor):
                        cap_pre_norm[0] = args[0]

                handles.append(self.final_norm.register_forward_pre_hook(_norm_pre_hook))

        was_training = self.model.training
        self.model.eval()
        try:
            with torch.inference_mode(), ctx_fn():
                bump_forward_generation()
                backbone_out = self.backbone(**backbone_kwargs)
                last_hidden = (
                    backbone_out.last_hidden_state if hasattr(backbone_out, "last_hidden_state") else backbone_out[0]
                )  # [B, S_full, D]
        finally:
            for h in handles:
                h.remove()
            if was_training:
                self.model.train()

        if offload_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(offload_stream)

        if m_active == 0:
            zero_f = torch.zeros((), device=self.device, dtype=torch.float32)
            zero_i = torch.zeros((), device=self.device, dtype=torch.long)
            return {"loss": zero_f, "correct_sum": zero_i, "entropy_sum": zero_f, "active_tokens": zero_i}

        s_full = int(last_hidden.shape[1])
        lbl_len = int(labels.shape[1])
        pred_offset = s_full - lbl_len
        row_idx = nz[:, 0]
        col_idx = nz[:, 1]
        pred_pos = col_idx + pred_offset
        target_ids = shift_labels[row_idx, col_idx]

        h_active = last_hidden[row_idx, pred_pos]  # [M_active, D]
        hidden_dtype = last_hidden.dtype
        hidden_shape = last_hidden.shape
        del last_hidden

        base_w, _, _ = extract_linear_and_lora(self.lm_head)
        tied_embed = (
            self._zero_state
            and first_li == 0
            and self.embed_mod is not None
            and any(p is base_w for p in self.embed_mod.parameters())
        )
        lr_eff = float(lr_zero_state) / float(max(grad_accum_divisor, 1.0))
        head_res = self._tiled_head_ce_and_pullback(
            h_active=h_active,
            target_ids=target_ids,
            loss_scale=loss_scale,
            denom_tokens=denom_tokens,
            grad_accum_divisor=grad_accum_divisor,
            sync_grads=sync_grads,
            lr_eff=lr_eff,
            defer_base_w_update=tied_embed,
        )
        deferred_tied_dw = head_res.get("deferred_d_w_lm")

        d_h = torch.zeros(hidden_shape, device=self.device, dtype=hidden_dtype)  # [B, S_full, D]
        d_h[row_idx, pred_pos] = head_res["d_h_active"].clone().to(hidden_dtype)
        del h_active

        # Final norm isolated pullback.
        if self.final_norm is not None and cap_pre_norm[0] is not None:
            pre_norm_reg = cap_pre_norm[0].clone().detach().requires_grad_(True)
            cap_pre_norm[0] = None
            norm_hooks = self._arm_layer_zero_state_hooks(self.final_norm, lr_zero=lr_eff, sync_grads=sync_grads)
            try:
                with torch.enable_grad(), ctx_fn():
                    norm_out = self.final_norm(pre_norm_reg)
                    norm_out.backward(d_h)
                d_h = pre_norm_reg.grad.detach() if pre_norm_reg.grad is not None else d_h
            finally:
                for hh in norm_hooks:
                    hh.remove()
                del pre_norm_reg

        reg_memo: dict[int, torch.Tensor] = {}
        d_shared_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        for li in range(self.num_layers - 1, first_li - 1, -1):
            snap = cap_layer_inputs[li]
            cap_layer_inputs[li] = None
            if snap is None:
                continue
            args_inf, kwargs_inf = snap
            layer_mod = self.layers[li]

            h_in_is_pos = len(args_inf) > 0 and isinstance(args_inf[0], torch.Tensor)
            if h_in_is_pos:
                src_t = args_inf[0]
                h_gpu = (
                    src_t.to(self.device, non_blocking=True)
                    if not src_t.is_cuda and self.device.type == "cuda"
                    else src_t
                )
                h_in_reg = h_gpu.clone().detach().requires_grad_(True)
                rest_args = tuple(resolve_regular_tensors(a, reg_memo) for a in args_inf[1:])
                layer_args: tuple[Any, ...] = (h_in_reg, *rest_args)
                layer_kwargs = resolve_regular_tensors(kwargs_inf, reg_memo)
            else:
                src_t = kwargs_inf["hidden_states"]
                h_gpu = (
                    src_t.to(self.device, non_blocking=True)
                    if not src_t.is_cuda and self.device.type == "cuda"
                    else src_t
                )
                h_in_reg = h_gpu.clone().detach().requires_grad_(True)
                layer_args = tuple(resolve_regular_tensors(a, reg_memo) for a in args_inf)
                layer_kwargs = resolve_regular_tensors(kwargs_inf, reg_memo)
                layer_kwargs["hidden_states"] = h_in_reg

            skv_tracked: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
            local_skv: dict[int, Any] | None = None
            if "shared_kv_states" in layer_kwargs and isinstance(layer_kwargs["shared_kv_states"], dict):
                local_skv = {}
                for sk_idx, sk_val in layer_kwargs["shared_kv_states"].items():
                    if isinstance(sk_val, tuple) and len(sk_val) == 2 and isinstance(sk_val[0], torch.Tensor):
                        k_r = sk_val[0].clone().detach().requires_grad_(True)
                        v_r = sk_val[1].clone().detach().requires_grad_(True)
                        local_skv[sk_idx] = (k_r, v_r)
                        skv_tracked[sk_idx] = (k_r, v_r)
                    else:
                        local_skv[sk_idx] = sk_val
                layer_kwargs["shared_kv_states"] = local_skv

            layer_hooks = self._arm_layer_zero_state_hooks(layer_mod, lr_zero=lr_eff, sync_grads=sync_grads)
            saved_gc = suspend_gradient_checkpointing(layer_mod)
            try:
                with torch.enable_grad(), ctx_fn():
                    bump_forward_generation()
                    layer_out = layer_mod(*layer_args, **layer_kwargs)
                    y_h = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                    bwd_tensors: list[torch.Tensor] = [y_h]
                    bwd_grads: list[torch.Tensor] = [d_h.to(y_h.dtype)]

                    if local_skv is not None and li in d_shared_kv and li in local_skv:
                        kv_out = local_skv[li]
                        if isinstance(kv_out, tuple) and len(kv_out) == 2 and kv_out[0].requires_grad:
                            dk_in, dv_in = d_shared_kv.pop(li)
                            bwd_tensors.extend([kv_out[0], kv_out[1]])
                            bwd_grads.extend([dk_in.to(kv_out[0].dtype), dv_in.to(kv_out[1].dtype)])

                    torch.autograd.backward(bwd_tensors, bwd_grads)

                d_h = h_in_reg.grad.detach() if h_in_reg.grad is not None else d_h
                for sk_idx, (k_r, v_r) in skv_tracked.items():
                    if k_r.grad is not None and v_r.grad is not None:
                        if sk_idx in d_shared_kv:
                            pk, pv = d_shared_kv[sk_idx]
                            d_shared_kv[sk_idx] = (pk + k_r.grad.detach(), pv + v_r.grad.detach())
                        else:
                            d_shared_kv[sk_idx] = (k_r.grad.detach(), v_r.grad.detach())
            finally:
                restore_gradient_checkpointing(saved_gc)
                for hh in layer_hooks:
                    hh.remove()
                del layer_args, layer_kwargs, h_in_reg, skv_tracked, local_skv

        if first_li == 0 and self.embed_mod is not None and any(p.requires_grad for p in self.embed_mod.parameters()):
            skip_ids = {id(base_w)} if deferred_tied_dw is not None else None
            if deferred_tied_dw is not None:
                base_w.grad = None
            emb_hooks = self._arm_layer_zero_state_hooks(
                self.embed_mod,
                lr_zero=lr_eff,
                sync_grads=sync_grads,
                skip_param_ids=skip_ids,
            )
            if self.embed_norm is not None:
                emb_hooks.extend(
                    self._arm_layer_zero_state_hooks(self.embed_norm, lr_zero=lr_eff, sync_grads=sync_grads)
                )
            try:
                with torch.enable_grad(), ctx_fn():
                    emb_out = self.embed_mod(input_ids)
                    if self.embed_norm is not None:
                        emb_out = self.embed_norm(emb_out)
                    emb_out.backward(d_h.to(emb_out.dtype))
            finally:
                for hh in emb_hooks:
                    hh.remove()
            if deferred_tied_dw is not None:
                d_w_total = deferred_tied_dw
                if base_w.grad is not None:
                    d_w_total = d_w_total + base_w.grad.to(d_w_total.dtype)
                base_w.grad = None
                self._apply_or_accum_grad(base_w, d_w_total, sync_grads=sync_grads, lr_zero=lr_eff)
                del d_w_total, deferred_tied_dw
        elif deferred_tied_dw is not None:
            self._apply_or_accum_grad(base_w, deferred_tied_dw, sync_grads=sync_grads, lr_zero=lr_eff)
            del deferred_tied_dw

        world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        if not self._zero_state and sync_grads and not self._ep_sweep_reduces_world and world_size > 1:
            ws = float(world_size)
            for p in self.model.parameters():
                if not (p.requires_grad and p.grad is not None and not hasattr(p, "to_local")):
                    continue
                pid = id(p)
                if pid in self._ep_sharded_params or pid in self._ep_dp_hooked_params:
                    continue
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(ws)

        return {
            "loss": head_res["loss"],
            "correct_sum": head_res["correct_sum"],
            "entropy_sum": head_res["entropy_sum"],
            "active_tokens": head_res["active_tokens"],
        }

    def _tiled_head_ce_and_pullback(
        self,
        *,
        h_active: torch.Tensor,  # [M, D]
        target_ids: torch.Tensor,  # [M]
        loss_scale: float,
        denom_tokens: torch.Tensor | float | None,
        grad_accum_divisor: float,
        sync_grads: bool,
        lr_eff: float,
        defer_base_w_update: bool = False,
    ) -> dict[str, torch.Tensor]:
        """Exact 16k-vocab-tiled ``HeadTransform`` CE, ``argmax`` accuracy, Shannon entropy, and ``lm_head`` VJP."""
        m_act, hidden_d = h_active.shape
        device = h_active.device
        base_w, base_b, lm_lora = extract_linear_and_lora(self.lm_head)
        compute_lm_w = bool(base_w.requires_grad)
        compute_lm_b = bool(base_b is not None and base_b.requires_grad)
        compute_lm_lora = bool(lm_lora is not None and (lm_lora[0].requires_grad or lm_lora[1].requires_grad))

        with torch.inference_mode():
            h_scaled = self.head_transform.scale_hidden(h_active)  # [M, D]
            w_raw = get_raw_tensor_data(base_w)
            b_raw = get_raw_tensor_data(base_b) if base_b is not None else None
            w_kept, b_kept = self.head_transform.kept_rows(w_raw, b_raw)
            vocab_n = int(w_kept.shape[0])

            h_lora_a: torch.Tensor | None = None
            lora_b_data: torch.Tensor | None = None
            lora_scale = 0.0
            if lm_lora is not None:
                la, lb, sc = lm_lora
                lora_scale = float(sc)
                # Match BF16 autocast convention when base_w is BF16 and LoRA weights are FP32.
                la_cast = la.data.to(w_kept.dtype) if w_kept.dtype == torch.bfloat16 else la.data
                lb_cast = lb.data[:vocab_n].to(w_kept.dtype) if w_kept.dtype == torch.bfloat16 else lb.data[:vocab_n]
                h_lora_a = F.linear(h_scaled.to(la_cast.dtype), la_cast)  # [M, R]
                lora_b_data = lb_cast

            max_val = torch.full((m_act,), float("-inf"), device=device, dtype=torch.float32)
            sum_exp = torch.zeros((m_act,), device=device, dtype=torch.float32)
            sum_s_exp = torch.zeros((m_act,), device=device, dtype=torch.float32)
            best_logit = torch.full((m_act,), float("-inf"), device=device, dtype=torch.float32)
            best_idx = torch.zeros((m_act,), device=device, dtype=torch.long)
            target_s = torch.zeros((m_act,), device=device, dtype=torch.float32)

            # Pass 1: online LSE, target logit, global argmax, and Shannon entropy numerator.
            for v0 in range(0, vocab_n, self.vocab_tile):
                v1 = min(v0 + self.vocab_tile, vocab_n)
                w_t = w_kept[v0:v1]
                b_t = b_kept[v0:v1] if b_kept is not None else None
                z = F.linear(h_scaled.to(w_t.dtype), w_t, b_t).float()
                if h_lora_a is not None and lora_b_data is not None:
                    z.add_(F.linear(h_lora_a, lora_b_data[v0:v1]).float(), alpha=lora_scale)

                s = z * self.head_transform.logit_scale if self.head_transform.logit_scale is not None else z
                if self.head_transform.softcap is not None:
                    cap = self.head_transform.softcap
                    s = torch.tanh(s / cap) * cap

                tile_best_val, tile_best_rel = s.max(dim=-1)
                better = tile_best_val > best_logit
                best_logit = torch.where(better, tile_best_val, best_logit)
                best_idx = torch.where(better, tile_best_rel + v0, best_idx)

                new_max = torch.maximum(max_val, tile_best_val)
                rescale = torch.exp(max_val - new_max)
                exp_s = torch.exp(s - new_max.unsqueeze(1))
                sum_exp = sum_exp * rescale + exp_s.sum(dim=-1)
                sum_s_exp = sum_s_exp * rescale + (s * exp_s).sum(dim=-1)
                max_val = new_max

                in_tile = (target_ids >= v0) & (target_ids < v1)
                if bool(in_tile.any()):
                    idx_m = in_tile.nonzero(as_tuple=False).squeeze(1)
                    target_s[idx_m] = s[idx_m, target_ids[idx_m] - v0]

            lse = max_val + torch.log(sum_exp.clamp_min(1e-30))  # [M]
            nll_sum = (lse - target_s).sum()  # exact FP32 sum of CE over active tokens
            entropy_tok = lse - (sum_s_exp / sum_exp.clamp_min(1e-30))  # [M] exact Shannon entropy
            entropy_sum = entropy_tok.sum()
            correct_sum = (best_idx == target_ids).sum()
            active_tokens = torch.tensor(m_act, device=device, dtype=torch.long)

            if denom_tokens is not None:
                denom_t = (
                    denom_tokens.to(device=device, dtype=torch.float32)
                    if torch.is_tensor(denom_tokens)
                    else torch.tensor(float(denom_tokens), device=device, dtype=torch.float32)
                )
                denom_t = denom_t.clamp_min(1.0)
                loss_final = (nll_sum / denom_t) * (float(loss_scale) / float(max(grad_accum_divisor, 1.0)))
                grad_scale = (float(loss_scale) / float(max(grad_accum_divisor, 1.0))) / denom_t
            else:
                denom_f = float(max(m_act, 1)) * float(max(grad_accum_divisor, 1.0))
                loss_final = nll_sum / denom_f
                grad_scale = torch.tensor(1.0 / denom_f, device=device, dtype=torch.float32)

            # Pass 2: exact d_h_active and optional lm_head dW / dB / LoRA dA, dB.
            d_h_scaled = torch.zeros((m_act, hidden_d), device=device, dtype=torch.float32)
            d_w_lm = torch.zeros_like(base_w.data) if compute_lm_w else None
            d_b_lm = torch.zeros_like(base_b.data) if (compute_lm_b and base_b is not None) else None
            d_la_lm = (
                torch.zeros_like(lm_lora[0].data, dtype=torch.float32)
                if (compute_lm_lora and lm_lora is not None)
                else None
            )
            d_lb_lm = (
                torch.zeros_like(lm_lora[1].data, dtype=torch.float32)
                if (compute_lm_lora and lm_lora is not None)
                else None
            )

            for v0 in range(0, vocab_n, self.vocab_tile):
                v1 = min(v0 + self.vocab_tile, vocab_n)
                w_t = w_kept[v0:v1]
                b_t = b_kept[v0:v1] if b_kept is not None else None
                z = F.linear(h_scaled.to(w_t.dtype), w_t, b_t).float()
                if h_lora_a is not None and lora_b_data is not None:
                    z.add_(F.linear(h_lora_a, lora_b_data[v0:v1]).float(), alpha=lora_scale)

                u = z * self.head_transform.logit_scale if self.head_transform.logit_scale is not None else z
                if self.head_transform.softcap is not None:
                    cap = self.head_transform.softcap
                    th = torch.tanh(u / cap)
                    s = th * cap
                else:
                    th = None
                    s = u

                # For CE = lse - s_target: d(CE)/d(s_j) = p_j - delta_{j, target}
                probs = torch.exp(s - lse.unsqueeze(1))  # [M, tile]
                d_s = probs * grad_scale
                in_tile = (target_ids >= v0) & (target_ids < v1)
                if bool(in_tile.any()):
                    idx_m = in_tile.nonzero(as_tuple=False).squeeze(1)
                    d_s[idx_m, target_ids[idx_m] - v0] -= grad_scale

                d_z = d_s
                if th is not None:
                    d_z = d_z * (1.0 - th * th)
                if self.head_transform.logit_scale is not None:
                    d_z = d_z * self.head_transform.logit_scale

                d_z_cast = d_z.to(w_t.dtype)
                d_h_scaled.add_((d_z_cast @ w_t).float())

                if lora_b_data is not None and lm_lora is not None:
                    d_ha_tile = (d_z_cast @ lora_b_data[v0:v1].to(d_z_cast.dtype)).float()
                    d_h_scaled.add_(d_ha_tile @ lm_lora[0].data.float(), alpha=lora_scale)
                    if d_la_lm is not None:
                        d_la_lm.add_(d_ha_tile.T @ h_scaled.float(), alpha=lora_scale)
                    if d_lb_lm is not None and h_lora_a is not None:
                        d_lb_lm[v0:v1].add_(d_z.T @ h_lora_a.float(), alpha=lora_scale)

                if d_w_lm is not None:
                    d_w_lm[v0:v1].copy_(d_z_cast.T @ h_scaled.to(d_z_cast.dtype))
                if d_b_lm is not None:
                    d_b_lm[v0:v1].copy_(d_z.sum(dim=0).to(d_b_lm.dtype))

            if self.head_transform.hidden_scale is not None:
                d_h_scaled.mul_(self.head_transform.hidden_scale)

        deferred_d_w_lm: torch.Tensor | None = None
        if d_w_lm is not None:
            if defer_base_w_update:
                deferred_d_w_lm = d_w_lm.clone()
            else:
                self._apply_or_accum_grad(base_w, d_w_lm, sync_grads=sync_grads, lr_zero=lr_eff)
        if d_b_lm is not None and base_b is not None:
            self._apply_or_accum_grad(base_b, d_b_lm, sync_grads=sync_grads, lr_zero=lr_eff)
        if lm_lora is not None and d_la_lm is not None and d_lb_lm is not None:
            self._apply_or_accum_grad(lm_lora[0], d_la_lm, sync_grads=sync_grads, lr_zero=lr_eff)
            self._apply_or_accum_grad(lm_lora[1], d_lb_lm, sync_grads=sync_grads, lr_zero=lr_eff)

        out: dict[str, torch.Tensor] = {
            "loss": loss_final.clone().detach(),
            "d_h_active": d_h_scaled.clone().detach(),
            "correct_sum": correct_sum.clone().detach(),
            "entropy_sum": entropy_sum.clone().detach(),
            "active_tokens": active_tokens.clone().detach(),
        }
        if deferred_d_w_lm is not None:
            out["deferred_d_w_lm"] = deferred_d_w_lm
        return out

    def _apply_or_accum_grad(
        self,
        param: nn.Parameter,
        grad: torch.Tensor,
        *,
        sync_grads: bool,
        lr_zero: float,
    ) -> None:
        if not param.requires_grad:
            return
        g = grad.clone()
        world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        if self._zero_state:
            if sync_grads and world_size > 1 and not hasattr(param, "to_local"):
                dist.all_reduce(g, op=dist.ReduceOp.SUM)
                g.div_(float(world_size))
            p_idx = self._param_index_map.get(id(param), 0)
            if param.data.dtype in (torch.bfloat16, torch.float32):
                stochastic_rms_step_bf16_(
                    param.data,
                    g,
                    lr_step=lr_zero,
                    seed=0x5A17_0000 ^ (self._step_counter * 1000003) ^ (p_idx * 65537),
                )
            else:
                g_f = g.float()
                rms = g_f.pow(2).mean().sqrt().clamp_min(1e-8)
                param.data.add_((-lr_zero / rms) * g_f.to(param.data.dtype))
            param.grad = None
        else:
            del sync_grads
            g_cast = g.to(dtype=param.dtype)
            if param.grad is None:
                param.grad = g_cast
            else:
                param.grad.add_(g_cast)

    def _arm_layer_zero_state_hooks(
        self,
        module: nn.Module,
        *,
        lr_zero: float,
        sync_grads: bool,
        skip_param_ids: set[int] | None = None,
    ) -> list[Any]:
        if not self._zero_state:
            return []
        hooks: list[Any] = []
        world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        step_id = self._step_counter
        for p_idx, param in enumerate(module.parameters()):
            if not param.requires_grad or hasattr(param, "to_local"):
                continue
            if skip_param_ids is not None and id(param) in skip_param_ids:
                continue
            ep_info = self._ep_sharded_params.get(id(param))
            det_idx = self._param_index_map.get(id(param), p_idx)

            def _build_hook(idx: int, _ep_info: tuple[Any, int] | None = ep_info):
                def _on_grad(p: nn.Parameter) -> None:
                    g = p.grad
                    if g is None:
                        return
                    if sync_grads and world_size > 1:
                        if _ep_info is not None:
                            dp_group, dp_size = _ep_info
                            if dp_size > 1 and dp_group is not None:
                                dist.all_reduce(g, op=dist.ReduceOp.SUM, group=dp_group)
                                g.div_(float(dp_size))
                        else:
                            dist.all_reduce(g, op=dist.ReduceOp.SUM)
                            g.div_(float(world_size))
                    if p.data.dtype in (torch.bfloat16, torch.float32):
                        stochastic_rms_step_bf16_(
                            p.data,
                            g,
                            lr_step=lr_zero,
                            seed=0x9E37_0000 ^ (step_id * 1000003) ^ (idx * 65537),
                        )
                    else:
                        g_f = g.float()
                        rms = g_f.pow(2).mean().sqrt().clamp_min(1e-8)
                        p.data.add_((-lr_zero / rms) * g_f.to(p.data.dtype))
                    p.grad = None

                return _on_grad

            hooks.append(param.register_post_accumulate_grad_hook(_build_hook(det_idx)))
        return hooks


def _complete_unsharded_fsdp2(modules: list[FSDPModule]) -> None:
    """Complete post-backward reduce-scatter/reshard for manually unsharded root ``FSDPModule`` instances."""
    seen: set[int] = set()
    groups: list[Any] = []
    for mod in modules:
        state = mod._get_fsdp_state()
        grp = getattr(state, "_fsdp_param_group", None)
        if grp is None or id(grp) in seen:
            continue
        seen.add(id(grp))
        holds_grad = any(
            hasattr(fp, "_unsharded_param")
            and (fp.unsharded_param.grad is not None or fp.unsharded_accumulated_grad is not None)
            for fp in grp.fsdp_params
        )
        if grp.is_unsharded or holds_grad:
            groups.append(grp)
    for grp in groups:
        grp.post_backward()
    for grp in groups:
        grp.finalize_backward()


def _resolve_accepted_kwargs(fn: Any) -> frozenset[str] | None:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            return None
    return frozenset(sig.parameters.keys())
