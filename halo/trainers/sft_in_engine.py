"""Universal zero-logit-plane, VRAM-adaptive SFT engine for Full-FT and PEFT/LoRA.

Computes active-target-only 16k-vocab-tiled ``HeadTransform`` cross-entropy, accuracy, and entropy without
allocating ``[B, S, V]`` FP32 logits, dispatching between zero-recompute direct autograd and ``inference_mode``
single-layer reverse pullback with pinned-CPU boundary offload. Builds on ``keell0renz/ov-grpo`` (MIT).
"""

from __future__ import annotations

import contextlib
import inspect
import logging
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.hardware import available_host_ram_bytes
from halo.kernels.logprobs import LABEL_IGNORE_INDEX
from halo.kernels.lowp.stochastic_rounding import stochastic_rms_step_bf16_
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM, HeadTransform, resolve_head_transform
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers, hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.trainers.grpo.in_engine.universal_ov_grpo import (
    extract_linear_and_lora,
    find_final_norm,
    get_raw_tensor_data,
    resolve_regular_tensors,
    restore_gradient_checkpointing,
    should_enable_universal_zero_state,
    suspend_gradient_checkpointing,
)

logger = logging.getLogger(__name__)

_GPU_BOUNDARY_CACHE_BUDGET_BYTES = 10 * (1024**3)  # 10 GiB max GPU boundary cache in Regime B
_DIRECT_HEADROOM_RESERVE_BYTES = 10 * (1024**3)  # 10 GiB safety cushion for Regime A
_EXCLUDED_BACKBONE_KEYS = frozenset({"labels", "return_loss", "_prediction_loss_only", "num_items_in_batch"})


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
        self._step_counter = 0
        self._first_trainable_layer = 0
        self._zero_state = False
        self.refresh_trainability()

    @property
    def first_trainable_layer(self) -> int:
        return self._first_trainable_layer

    @property
    def zero_state(self) -> bool:
        return self._zero_state

    def refresh_trainability(self) -> None:
        """Scan live ``requires_grad`` flags across base weights and PEFT/LoRA adapters."""
        self._zero_state = should_enable_universal_zero_state(self.model)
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
        sync_grads: bool = True,
        lr_zero_state: float = 1e-5,
        autocast_ctx: Any = None,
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
        use_direct = (
            not self._zero_state and world_size == 1 and m_active > 0 and self._fits_direct_no_recompute(bsz * seq_len)
        )

        if self._step_counter == 1:
            logger.info(
                "UniversalSFTEngine step 1 (regime=%s, zero_state=%s, first_trainable_layer=%d/%d, active_tokens=%d/%d)",
                "direct_zero_recompute" if use_direct else "single_layer_pullback",
                self._zero_state,
                self._first_trainable_layer,
                self.num_layers,
                m_active,
                bsz * seq_len,
            )

        if use_direct:
            return self._run_direct_no_recompute(
                backbone_kwargs=backbone_kwargs,
                labels=labels,
                nz=nz,
                shift_labels=shift_labels,
                loss_scale=loss_scale,
                denom_tokens=denom_tokens,
                grad_accum_divisor=grad_accum_divisor,
                ctx_fn=ctx_fn,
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

    def _fits_direct_no_recompute(self, total_tokens: int) -> bool:
        if not torch.cuda.is_available() or self.device.type != "cuda":
            return False
        n_train_layers = max(1, self.num_layers - self._first_trainable_layer)
        # Conservative per-token BF16 activation footprint (QKV+O+FA_out+LSE+MLP_gate/up/silu+norms).
        bytes_per_tok_layer = (14 * self.hidden_size + 6 * self.intermediate_size) * 2
        est_bytes = int(total_tokens * n_train_layers * bytes_per_tok_layer * 1.5)
        dev_idx = 0 if self.device.index is None else self.device.index
        total_mem = torch.cuda.get_device_properties(dev_idx).total_memory
        used_mem = torch.cuda.memory_allocated(dev_idx)
        free_mem = total_mem - used_mem
        return (est_bytes + _DIRECT_HEADROOM_RESERVE_BYTES) < free_mem

    def _run_direct_no_recompute(
        self,
        *,
        backbone_kwargs: dict[str, Any],
        labels: torch.Tensor,
        nz: torch.Tensor,
        shift_labels: torch.Tensor,
        loss_scale: float,
        denom_tokens: torch.Tensor | float | None,
        grad_accum_divisor: float,
        ctx_fn: Any,
    ) -> dict[str, torch.Tensor]:
        """Regime A: 1.0x autograd backbone forward (checkpointing suspended) + 16k-tiled head + 1.0x backward."""
        saved_gc = suspend_gradient_checkpointing(self.layer_backbone)
        try:
            with torch.enable_grad(), ctx_fn():
                bump_forward_generation()
                backbone_out = self.backbone(**backbone_kwargs)
                last_hidden = (
                    backbone_out.last_hidden_state if hasattr(backbone_out, "last_hidden_state") else backbone_out[0]
                )  # [B, S_full, D]
        finally:
            restore_gradient_checkpointing(saved_gc)

        s_full = int(last_hidden.shape[1])
        lbl_len = int(labels.shape[1])
        pred_offset = s_full - lbl_len
        row_idx = nz[:, 0]  # [M_active]
        col_idx = nz[:, 1]  # [M_active]
        pred_pos = col_idx + pred_offset  # [M_active]
        target_ids = shift_labels[row_idx, col_idx]  # [M_active]

        h_active = last_hidden.detach()[row_idx, pred_pos]  # [M_active, D]
        head_res = self._tiled_head_ce_and_pullback(
            h_active=h_active,
            target_ids=target_ids,
            loss_scale=loss_scale,
            denom_tokens=denom_tokens,
            grad_accum_divisor=grad_accum_divisor,
            sync_grads=False,
            lr_eff=0.0,
        )

        d_h = torch.zeros_like(last_hidden)  # [B, S_full, D]
        d_h[row_idx, pred_pos] = head_res["d_h_active"].to(last_hidden.dtype)
        del h_active
        last_hidden.backward(d_h)
        del last_hidden, d_h

        return {
            "loss": head_res["loss"],
            "correct_sum": head_res["correct_sum"],
            "entropy_sum": head_res["entropy_sum"],
            "active_tokens": head_res["active_tokens"],
        }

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

        lr_eff = float(lr_zero_state) / float(max(grad_accum_divisor, 1.0))
        head_res = self._tiled_head_ce_and_pullback(
            h_active=h_active,
            target_ids=target_ids,
            loss_scale=loss_scale,
            denom_tokens=denom_tokens,
            grad_accum_divisor=grad_accum_divisor,
            sync_grads=sync_grads,
            lr_eff=lr_eff,
        )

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
            emb_hooks = self._arm_layer_zero_state_hooks(self.embed_mod, lr_zero=lr_eff, sync_grads=sync_grads)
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

        world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        if not self._zero_state and sync_grads and world_size > 1:
            ws = float(world_size)
            for p in self.model.parameters():
                if p.requires_grad and p.grad is not None and not hasattr(p, "to_local"):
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

        if d_w_lm is not None:
            self._apply_or_accum_grad(base_w, d_w_lm, sync_grads=sync_grads, lr_zero=lr_eff)
        if d_b_lm is not None and base_b is not None:
            self._apply_or_accum_grad(base_b, d_b_lm, sync_grads=sync_grads, lr_zero=lr_eff)
        if lm_lora is not None and d_la_lm is not None and d_lb_lm is not None:
            self._apply_or_accum_grad(lm_lora[0], d_la_lm, sync_grads=sync_grads, lr_zero=lr_eff)
            self._apply_or_accum_grad(lm_lora[1], d_lb_lm, sync_grads=sync_grads, lr_zero=lr_eff)

        return {
            "loss": loss_final.clone().detach(),
            "d_h_active": d_h_scaled.clone().detach(),
            "correct_sum": correct_sum.clone().detach(),
            "entropy_sum": entropy_sum.clone().detach(),
            "active_tokens": active_tokens.clone().detach(),
        }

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
        if sync_grads and world_size > 1 and not hasattr(param, "to_local"):
            dist.all_reduce(g, op=dist.ReduceOp.SUM)
            g.div_(float(world_size))
        if self._zero_state:
            if param.data.dtype in (torch.bfloat16, torch.float32):
                stochastic_rms_step_bf16_(
                    param.data,
                    g,
                    lr_step=lr_zero,
                    seed=0x5A17_0000 ^ (self._step_counter * 1000003) ^ (id(param) & 0xFFFF),
                )
            else:
                g_f = g.float()
                rms = g_f.pow(2).mean().sqrt().clamp_min(1e-8)
                param.data.add_((-lr_zero / rms) * g_f.to(param.data.dtype))
            param.grad = None
        else:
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
    ) -> list[Any]:
        if not self._zero_state:
            return []
        hooks: list[Any] = []
        world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        step_id = self._step_counter
        for p_idx, param in enumerate(module.parameters()):
            if not param.requires_grad or hasattr(param, "to_local"):
                continue

            def _build_hook(idx: int):
                def _on_grad(p: nn.Parameter) -> None:
                    g = p.grad
                    if g is None:
                        return
                    if sync_grads and world_size > 1:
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

            hooks.append(param.register_post_accumulate_grad_hook(_build_hook(p_idx)))
        return hooks


def _resolve_accepted_kwargs(fn: Any) -> frozenset[str] | None:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            return None
    return frozenset(sig.parameters.keys())
