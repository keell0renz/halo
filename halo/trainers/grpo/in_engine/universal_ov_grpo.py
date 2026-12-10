"""Universal zero-global-graph ``torch.inference_mode()`` OV-GRPO engine for Full-FT and PEFT/LoRA across dense, MoE,
hybrid Mamba-2+MoE, and composite-VLM families (16k-tiled ``lm_head`` pullback + single-layer reverse pullback)."""

from __future__ import annotations

import contextlib
import inspect
import logging
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor.placement_types import Partial
from trl.trainer.utils import selective_log_softmax

from halo.distributed.expert_parallel.deepep.capacity import bump_forward_generation
from halo.distributed.expert_parallel.moe_layer.layer import EPFrozenBankMixin, named_ep_layers
from halo.env import ov_grpo_zero_state, ov_grpo_zero_state_override
from halo.hardware import available_host_ram_bytes
from halo.kernels.lowp.stochastic_rounding import stochastic_rms_step_bf16_, warm_stochastic_rounding_kernels
from halo.models.attention.gpt_oss_sinks import has_live_attention_sinks
from halo.models.attention.selection import (
    effective_attn_implementation,
    is_document_isolating_attn_implementation,
    is_flash_attn_implementation,
)
from halo.models.head_transform import IDENTITY_HEAD_TRANSFORM, HeadTransform, resolve_head_transform
from halo.models.introspection.config_access import text_config
from halo.models.introspection.module_tree import backbone_with_layers, decoder_layers, hidden_state_backbone
from halo.models.introspection.unwrapping import base_transformers_model
from halo.models.moe.family_specs import attention_reads_row_positions
from halo.models.segment_markers import (
    find_unmarked_sequence_mixer,
    has_dense_packing_leak,
    packing_isolation_is_measured,
    segment_markers_for,
)
from halo.trainers.grpo.in_engine.nvfp4_sr_hooks import (
    NVFP4FactoredSRController,
    ep_dp_hooked_param_ids,
    ep_sharded_param_groups,
    ep_sweep_reduces_world,
    has_trainable_nvfp4_banks,
)
from halo.trainers.grpo.objective.logratio import clamp_ref_logps
from halo.trainers.grpo.packed_forward import PackedRows, build_packed_rows

logger = logging.getLogger(__name__)

_FINAL_NORM_ATTRS: tuple[str, ...] = ("norm", "norm_f", "final_layernorm", "ln_f")
_MIN_GPU_BOUNDARY_CACHE_BYTES = 1 * (1024**3)
_MAX_GPU_BOUNDARY_CACHE_BYTES = 64 * (1024**3)
_BOUNDARY_VRAM_RESERVE_BYTES = 34 * (1024**3)
_DIRECT_HEADROOM_RESERVE_BYTES = 8 * (1024**3)
_SINGLE_PASS_LOGITS_MAX_BYTES = 4 * (1024**3)


def agree_bool_world(flag: bool, device: torch.device) -> bool:
    """COLLECTIVE: return logical AND of ``flag`` across the default process group so all ranks agree on GC policy."""
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1:
        return bool(flag)
    dev = device if dist.get_backend() == "nccl" else torch.device("cpu")
    t = torch.tensor([1 if flag else 0], device=dev, dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return bool(t.item())


def agree_min_int_world(value: int, device: torch.device) -> int:
    """COLLECTIVE: agree on the minimum integer across all ranks (e.g. fractional GC-suspended layer count)."""
    if not (dist.is_available() and dist.is_initialized()) or dist.get_world_size() <= 1:
        return int(value)
    dev = device if dist.get_backend() == "nccl" else torch.device("cpu")
    t = torch.tensor([int(value)], device=dev, dtype=torch.int32)
    dist.all_reduce(t, op=dist.ReduceOp.MIN)
    return int(t.item())


def compute_gpu_boundary_cache_budget(model: nn.Module, device: torch.device) -> int:
    """Deterministic across-rank HBM boundary-cache budget scaling from 80 GiB H100 -> 141 GiB H200 -> 288 GiB B300."""
    if not torch.cuda.is_available() or device.type != "cuda":
        return 10 * (1024**3)
    dev_idx = 0 if device.index is None else device.index
    total_bytes = torch.cuda.get_device_properties(dev_idx).total_memory
    seen: set[int] = set()
    resident_bytes = 0

    def _add_tensor(t: torch.Tensor | None) -> None:
        nonlocal resident_bytes
        if t is None:
            return
        loc = t.to_local() if hasattr(t, "to_local") else t
        if not isinstance(loc, torch.Tensor) or not loc.is_cuda:
            return
        ptr = loc.untyped_storage().data_ptr()
        if ptr not in seen:
            seen.add(ptr)
            resident_bytes += loc.untyped_storage().nbytes()

    for tensor in (*model.parameters(), *model.buffers()):
        _add_tensor(tensor)
    for mod in model.modules():
        banks = getattr(mod, "_frozen_banks", None)
        if isinstance(banks, dict):
            for bank in banks.values():
                _add_tensor(getattr(bank, "data", None))
                _add_tensor(getattr(bank, "scales", None))
                _add_tensor(getattr(bank, "global_scale", None))
    avail = total_bytes - resident_bytes - _BOUNDARY_VRAM_RESERVE_BYTES
    return max(_MIN_GPU_BOUNDARY_CACHE_BYTES, min(_MAX_GPU_BOUNDARY_CACHE_BYTES, avail))


def should_enable_universal_zero_state(model: nn.Module) -> bool:
    """Return True when Philox SR zero-state mode is explicitly requested, training full-parameter NVFP4 banks,
    or required to avoid Full-FT AdamW OOM."""
    if has_trainable_nvfp4_banks(model):
        return True
    override = ov_grpo_zero_state_override()
    if override is not None:
        return override
    if ov_grpo_zero_state():
        return True
    if not torch.cuda.is_available():
        return False
    first_param = next(model.parameters(), None)
    if first_param is None or not first_param.is_cuda:
        return False
    total_bytes = torch.cuda.get_device_properties(first_param.device).total_memory
    resident_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if not hasattr(p, "to_local"))
    trainable_elems = sum(p.numel() for p in model.parameters() if p.requires_grad and not hasattr(p, "to_local"))
    est_adamw_bytes = resident_bytes + trainable_elems * 8 + 24 * (1024**3)
    return trainable_elems >= 8_000_000_000 and est_adamw_bytes > int(total_bytes * 0.85)


class UniversalOVGRPOEngine:
    """Model-agnostic inference-only forward + tiled head + single-layer reverse pullback GRPO engine."""

    def __init__(
        self,
        model: nn.Module,
        *,
        vocab_tile: int = 16384,
        head_transform: HeadTransform | None = None,
        force_zero_state: bool | None = None,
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
        self._force_zero_state = force_zero_state
        self._accepted_backbone_params = _resolve_accepted_kwargs(self.backbone.forward)
        self._step_counter = 0
        if self.device.type == "cuda":
            warm_stochastic_rounding_kernels()
        self._first_trainable_layer = 0
        self._zero_state = False
        self._has_dtensor = False
        self._param_bytes = 0
        self._trainable_numel = 0
        self._param_index_map: dict[int, int] = {id(p): idx for idx, p in enumerate(model.parameters())}
        self._ep_sharded_params: dict[int, tuple[Any, int]] = ep_sharded_param_groups(model)
        self._ep_dp_hooked_params: set[int] = ep_dp_hooked_param_ids(model)
        self._ep_sweep_reduces_world: bool = ep_sweep_reduces_world(model)
        self._nvfp4_sr: NVFP4FactoredSRController | None = (
            NVFP4FactoredSRController(model) if has_trainable_nvfp4_banks(model) else None
        )
        self._dirty_slots: dict[int, tuple[int, nn.Parameter]] | None = None
        self._dirty_flags_gpu: torch.Tensor | None = None
        self._ep_expert_param_bufs: dict[int, torch.Tensor] = {}
        self._ep_layer_bufs: list[tuple[nn.Module, torch.Tensor]] = []
        self._gpu_boundary_budget_bytes = compute_gpu_boundary_cache_budget(model, self.device)
        self.refresh_trainability()

    @property
    def first_trainable_layer(self) -> int:
        return self._first_trainable_layer

    @property
    def zero_state(self) -> bool:
        return self._zero_state

    def refresh_trainability(self) -> None:
        """Scan live ``requires_grad`` flags across base weights, NVFP4 banks, and PEFT/LoRA adapters."""
        self._has_dtensor = any(hasattr(p, "to_local") for p in self.model.parameters())
        seen_ids: set[int] = set()
        p_bytes = 0
        t_numel = 0
        for p in self.model.parameters():
            pid = id(p)
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            p_bytes += int(p.numel() * p.element_size())
            if p.requires_grad:
                t_numel += int(p.numel())
        self._param_bytes = p_bytes
        self._trainable_numel = t_numel
        self._zero_state = (
            bool(self._force_zero_state)
            if self._force_zero_state is not None
            else should_enable_universal_zero_state(self.model)
        )
        if (
            self._zero_state
            and not getattr(self.model, "_halo_zero_state_warned", False)
            and (not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0)
        ):
            self.model._halo_zero_state_warned = True  # type: ignore[attr-defined]
            total_gib = (
                torch.cuda.get_device_properties(self.device).total_memory / (1024**3)
                if self.device.type == "cuda" and torch.cuda.is_available()
                else 0.0
            )
            resident_bytes = sum(
                p.numel() * p.element_size() for p in self.model.parameters() if not hasattr(p, "to_local")
            )
            trainable_elems = sum(
                p.numel() for p in self.model.parameters() if p.requires_grad and not hasattr(p, "to_local")
            )
            est_adamw_gib = (resident_bytes + trainable_elems * 8 + 24 * (1024**3)) / (1024**3)
            logger.warning(
                "When AdamW cannot fit (requires %.1f GiB > %.1f GiB GPU HBM), OV-GRPO updates use stateless "
                "RMS-normalized SGD with Philox BF16 stochastic rounding: param <- SR(param - lr * clamp(g / rms(g), -2, 2)). "
                "Pass --use_peft=true or HALO_OV_GRPO_ZERO_STATE=0 for stock AdamW.",
                est_adamw_gib,
                total_gib,
            )
        embed_trainable = self.embed_mod is not None and any(p.requires_grad for p in self.embed_mod.parameters())
        if embed_trainable:
            self._first_trainable_layer = 0
            return
        for li in range(self.num_layers):
            layer_mod = self.layers[li]
            has_bank = self._nvfp4_sr is not None and any(
                isinstance(m, EPFrozenBankMixin) and m.has_frozen_banks for m in layer_mod.modules()
            )
            if has_bank or any(p.requires_grad for p in layer_mod.parameters()):
                self._first_trainable_layer = li
                return
        # Only final_norm or lm_head is trainable.
        self._first_trainable_layer = self.num_layers

    def run_microbatch(
        self,
        *,
        prompt_ids: torch.Tensor,  # [B, P]
        prompt_mask: torch.Tensor,  # [B, P]
        completion_ids: torch.Tensor,  # [B, C]
        completion_mask: torch.Tensor,  # [B, C]
        advantages: torch.Tensor,  # [B] or [B, C]
        sampling_per_token_logps: torch.Tensor | None = None,  # [B, C]
        old_per_token_logps: torch.Tensor | None = None,  # [B, C]
        ref_per_token_logps: torch.Tensor | None = None,  # [B, C]
        temperature: float = 1.0,
        beta: float = 0.0,
        epsilon: float = 0.2,
        epsilon_high: float | None = None,
        loss_type: str = "grpo",
        pg_formulation: str = "reinforce",
        offline_row_denom: torch.Tensor | None = None,  # [B] fp32
        min_log_prob: float | None = None,
        is_mode: str = "token_truncate",
        is_clip_min: float | None = None,
        is_clip_max: float | None = None,
        num_items_in_batch: torch.Tensor | float | None = None,
        grad_accum_steps: int = 1,
        sync_grads: bool = True,
        lr_zero_state: float = 1e-5,
        autocast_ctx: Any = None,
    ) -> dict[str, Any]:
        """Run 1 inference-only forward + 16k-tiled lm_head pullback + single-layer reverse pullback."""
        self._step_counter += 1
        bsz, p_len = prompt_ids.shape
        comp_width = completion_ids.shape[1]

        comp_bool = completion_mask.bool()  # [B, C]
        if not bool(comp_bool.any()):
            if not self._zero_state and not self._has_dtensor:
                with torch.inference_mode(False):
                    for p in self.model.parameters():
                        if p.requires_grad and p.grad is None:
                            p.grad = torch.zeros_like(p)
            return {
                "loss": torch.zeros((), device=self.device, dtype=torch.float32),
                "logps_2d": torch.zeros((bsz, comp_width), device=self.device, dtype=torch.float32),
                "ratio_2d": torch.ones((bsz, comp_width), device=self.device, dtype=torch.float32),
                "ratio_seq_2d": torch.ones((bsz, 1), device=self.device, dtype=torch.float32),
            }

        # Trim trailing all-pad completion columns to avoid wasted FLOPs when rollouts stop early.
        col_active = comp_bool.any(dim=0)  # [C]
        active_c = int(col_active.nonzero()[-1].item()) + 1
        comp_ids_trim = completion_ids[:, :active_c]  # [B, C_eff]
        comp_mask_trim = completion_mask[:, :active_c]  # [B, C_eff]

        input_ids = torch.cat([prompt_ids, comp_ids_trim], dim=1)  # [B, P + C_eff]
        attention_mask = torch.cat([prompt_mask, comp_mask_trim], dim=1)  # [B, P + C_eff]

        first_li = self._first_trainable_layer
        world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        use_direct = not self._zero_state
        packed_bundle = (
            self._maybe_build_packed_rows(
                input_ids=input_ids,
                attention_mask=attention_mask,
                p_len=p_len,
                active_c=active_c,
                comp_bool_trim=comp_bool[:, :active_c],
            )
            if use_direct
            else None
        )
        dense_bundle = (
            self._try_build_dense_row_spans(
                input_ids=input_ids,
                attention_mask=attention_mask,
                p_len=p_len,
                active_c=active_c,
                comp_bool_trim=comp_bool[:, :active_c],
            )
            if (
                use_direct
                and packed_bundle is None
                and bsz > 1
                and not self._has_dtensor
                and not self._ep_sharded_params
            )
            else None
        )
        if packed_bundle is not None:
            budget_tokens = int(packed_bundle[0].input_ids.numel())
        elif dense_bundle is not None:
            budget_tokens = dense_bundle[2]
        else:
            budget_tokens = int(input_ids.numel())
        local_gc_suspend = self._budget_gc_suspend_layers(budget_tokens) if use_direct else 0
        gc_suspend_layers = (
            (agree_min_int_world(local_gc_suspend, self.device) if world_size > 1 else local_gc_suspend)
            if use_direct
            else 0
        )

        if self._step_counter == 1:
            logger.info(
                "UniversalOVGRPOEngine executing step 1 (regime=%s, mode=%s, tokens=%d/%d, gc_suspend_layers=%d/%d, zero_state=%s, first_trainable_layer=%d/%d, active_c=%d)",
                "direct_autograd" if use_direct else "single_layer_pullback",
                "packed"
                if packed_bundle is not None
                else ("dense_trimmed" if dense_bundle is not None else "2d_masked"),
                budget_tokens,
                int(input_ids.numel()),
                gc_suspend_layers,
                self.num_layers,
                self._zero_state,
                first_li,
                self.num_layers,
                active_c,
            )

        if use_direct:
            return self._run_direct_no_recompute(
                input_ids=input_ids,
                attention_mask=attention_mask,
                packed_bundle=packed_bundle,
                dense_bundle=dense_bundle,
                p_len=p_len,
                comp_width=comp_width,
                active_c=active_c,
                comp_bool=comp_bool,
                comp_ids_trim=comp_ids_trim,
                advantages=advantages,
                sampling_per_token_logps=sampling_per_token_logps,
                old_per_token_logps=old_per_token_logps,
                ref_per_token_logps=ref_per_token_logps,
                temperature=temperature,
                beta=beta,
                epsilon=epsilon,
                epsilon_high=epsilon_high,
                loss_type=loss_type,
                pg_formulation=pg_formulation,
                offline_row_denom=offline_row_denom,
                min_log_prob=min_log_prob,
                is_mode=is_mode,
                is_clip_min=is_clip_min,
                is_clip_max=is_clip_max,
                num_items_in_batch=num_items_in_batch,
                grad_accum_steps=grad_accum_steps,
                sync_grads=sync_grads,
                gc_suspend_layers=gc_suspend_layers,
                autocast_ctx=autocast_ctx,
            )
        cap_layer_inputs: list[tuple[tuple[Any, ...], dict[str, Any]] | None] = [None] * self.num_layers
        cap_pre_norm: list[torch.Tensor | None] = [None]
        cap_shared_kv_ref: list[dict[int, Any] | None] = [None]
        handles: list[Any] = []

        # 1. Single 100% torch.inference_mode() backbone forward (ZERO global autograd graph, ZERO [B, T, V] logits).
        tok_count = int(input_ids.numel())
        per_layer_bytes = tok_count * self.hidden_size * 2
        n_cap = max(0, self.num_layers - first_li)
        gpu_keep_layers = max(2, self._gpu_boundary_budget_bytes // max(per_layer_bytes, 1))
        need_offload = (
            torch.cuda.is_available()
            and self.device.type == "cuda"
            and n_cap > gpu_keep_layers
            and (available_host_ram_bytes() or 0) > (n_cap - gpu_keep_layers) * per_layer_bytes + (8 << 30)
        )
        offload_below_li = (self.num_layers - gpu_keep_layers) if need_offload else first_li
        offload_stream = torch.cuda.Stream(device=self.device) if need_offload else None

        for li in range(first_li, self.num_layers):

            def _build_layer_pre_hook(idx: int):
                def _pre_hook(_mod: nn.Module, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
                    # Snapshot shallow kwargs (clone dict container so later layers mutating shared_kv_states
                    # don't overwrite the snapshot, while keeping the final dict reference for Gemma-4 KV lookup).
                    kw_snap = dict(kwargs)
                    if "shared_kv_states" in kw_snap and isinstance(kw_snap["shared_kv_states"], dict):
                        cap_shared_kv_ref[0] = kw_snap["shared_kv_states"]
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

        ctx_fn = autocast_ctx if callable(autocast_ctx) else contextlib.nullcontext
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.inference_mode(), ctx_fn():
                bump_forward_generation()
                backbone_out = self.backbone(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                last_hidden = (
                    backbone_out.last_hidden_state if hasattr(backbone_out, "last_hidden_state") else backbone_out[0]
                )  # [B, T_eff, D]
        finally:
            for h in handles:
                h.remove()
            if was_training:
                self.model.train()

        if offload_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(offload_stream)

        # 2. 100% torch.inference_mode() 16k-vocab-tiled exact HeadTransform lm_head GRPO + IS (+ KL/PPO) pullback.
        nz = comp_bool[:, :active_c].nonzero(as_tuple=False)  # [M_comp, 2] -> (row, col)
        row_idx = nz[:, 0]  # [M_comp]
        col_idx = nz[:, 1]  # [M_comp]
        pred_t = (p_len - 1) + col_idx  # [M_comp] causal shift: position P+c-1 predicts completion[:, c]
        target_ids = comp_ids_trim[row_idx, col_idx]  # [M_comp]

        h_pred = last_hidden[row_idx, pred_t]  # [M_comp, D]
        hidden_dtype = last_hidden.dtype
        hidden_shape = last_hidden.shape
        del last_hidden

        adv_tok = advantages.float()[row_idx] if advantages.dim() == 1 else advantages.float()[row_idx, col_idx]  # [M]
        samp_lp_tok = (
            sampling_per_token_logps.float()[row_idx, col_idx] if sampling_per_token_logps is not None else None
        )
        old_lp_tok = old_per_token_logps.float()[row_idx, col_idx] if old_per_token_logps is not None else None
        ref_lp_tok = ref_per_token_logps.float()[row_idx, col_idx] if ref_per_token_logps is not None else None
        seq_comp_lens = comp_bool.float().sum(dim=1)  # [B]

        base_w, base_b, lm_lora = extract_linear_and_lora(self.lm_head)
        inv_temp = 1.0 / max(float(temperature), 1e-6)

        with torch.inference_mode():
            cur_lp_tok, lse_vocab = _tiled_head_logprobs(
                h_pred=h_pred,
                w_base=base_w,
                b_base=base_b,
                lora=lm_lora,
                head_transform=self.head_transform,
                target_ids=target_ids,
                inv_temp=inv_temp,
                vocab_tile=self.vocab_tile,
            )  # [M_comp] fp32, [M_comp] fp32

            loss_scalar, coeff_tok, w_is_tok, w_is_seq = _compute_grpo_loss_and_coeff(
                cur_lp_tok=cur_lp_tok,
                adv_tok=adv_tok,
                row_idx=row_idx,
                seq_comp_lens=seq_comp_lens,
                bsz=bsz,
                samp_lp_tok=samp_lp_tok,
                old_lp_tok=old_lp_tok,
                ref_lp_tok=ref_lp_tok,
                beta=beta,
                epsilon=epsilon,
                epsilon_high=epsilon_high,
                loss_type=loss_type,
                pg_formulation=pg_formulation,
                offline_row_denom=offline_row_denom,
                min_log_prob=min_log_prob,
                is_mode=is_mode,
                is_clip_min=is_clip_min,
                is_clip_max=is_clip_max,
                num_items_in_batch=num_items_in_batch,
            )

            grad_coeff_tok = coeff_tok / float(max(grad_accum_steps, 1))
            local_has_signal = int(bool(grad_coeff_tok.any()))

        world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        if world_size > 1 and sync_grads:
            sig_t = torch.tensor([local_has_signal], device=self.device, dtype=torch.int32)
            dist.all_reduce(sig_t, op=dist.ReduceOp.MAX)
            has_grad_signal = bool(sig_t.item())
        else:
            has_grad_signal = bool(local_has_signal)

        # Zero-variance group short-circuit (e.g. 0/4 or 4/4 binary rewards with beta=0):
        # exact 0 gradient everywhere -> skip Pass 2 head pullback, skip all 30-52 layer VJPs, bump 0 _versions.
        if not has_grad_signal:
            cap_layer_inputs.clear()
            cap_pre_norm[0] = None
            if not self._zero_state:
                with torch.inference_mode(False):
                    for p in self.model.parameters():
                        if p.requires_grad and p.grad is None:
                            p.grad = torch.zeros_like(p)
            logps_2d = torch.zeros((bsz, comp_width), device=self.device, dtype=torch.float32)
            ratio_2d = torch.ones((bsz, comp_width), device=self.device, dtype=torch.float32)
            logps_2d[row_idx, col_idx] = cur_lp_tok.clone()
            ratio_2d[row_idx, col_idx] = w_is_tok.clone()
            ratio_seq_2d = w_is_seq.clone().unsqueeze(1)
            return {
                "loss": loss_scalar.clone().detach(),
                "logps_2d": logps_2d,
                "ratio_2d": ratio_2d,
                "ratio_seq_2d": ratio_seq_2d,
            }

        if self._zero_state:
            self._begin_dirty_tracking_step()

        with torch.inference_mode():
            compute_lm_w = bool(base_w.requires_grad)
            compute_lm_b = bool(base_b is not None and base_b.requires_grad)
            compute_lm_lora = bool(lm_lora is not None and (lm_lora[0].requires_grad or lm_lora[1].requires_grad))

            d_h_pred, d_w_lm, d_b_lm, d_la_lm, d_lb_lm = _tiled_head_pullback(
                h_pred=h_pred,
                w_base=base_w,
                b_base=base_b,
                lora=lm_lora,
                head_transform=self.head_transform,
                target_ids=target_ids,
                lse_vocab=lse_vocab,
                grad_coeff_tok=grad_coeff_tok,
                inv_temp=inv_temp,
                vocab_tile=self.vocab_tile,
                compute_dw=compute_lm_w,
                compute_db=compute_lm_b,
                compute_lora=compute_lm_lora,
            )

        # Apply or accumulate lm_head gradients immediately (deferring tied lm_head/embed_tokens under zero_state
        # so embed_mod reads the unmutated weight and receives one combined Philox SR step).
        lr_eff = float(lr_zero_state) / float(max(grad_accum_steps, 1))
        tied_zero_state_w = (
            self._zero_state
            and self.embed_mod is not None
            and getattr(self.embed_mod, "weight", None) is base_w
            and bool(base_w.requires_grad)
        )
        deferred_tied_dw: torch.Tensor | None = None
        if d_w_lm is not None:
            if tied_zero_state_w:
                deferred_tied_dw = d_w_lm.clone()
            else:
                self._apply_or_accum_grad(base_w, d_w_lm, sync_grads=sync_grads, lr_zero=lr_eff)
            del d_w_lm
        if d_b_lm is not None and base_b is not None:
            self._apply_or_accum_grad(base_b, d_b_lm, sync_grads=sync_grads, lr_zero=lr_eff)
            del d_b_lm
        if lm_lora is not None and d_la_lm is not None and d_lb_lm is not None:
            self._apply_or_accum_grad(lm_lora[0], d_la_lm, sync_grads=sync_grads, lr_zero=lr_eff)
            self._apply_or_accum_grad(lm_lora[1], d_lb_lm, sync_grads=sync_grads, lr_zero=lr_eff)
            del d_la_lm, d_lb_lm

        # Scatter [M_comp, D] pullback into [B, T_eff, D] gradient tensor (regular, non-inference tensor).
        d_h = torch.zeros(hidden_shape, device=self.device, dtype=hidden_dtype)  # [B, T_eff, D]
        d_h[row_idx, pred_t] = d_h_pred.clone().to(hidden_dtype)
        del d_h_pred, h_pred

        # 3. Top-down single-layer isolated reverse pullback (0 global autograd graph, O(1 layer) activation peak).
        # 3a. Final norm isolated pullback.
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

        # Memoize inference->regular tensor conversion for shared inputs (RoPE cos/sin, attention masks).
        reg_memo: dict[int, torch.Tensor] = {}
        d_shared_kv: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

        # 3b. Reverse layer loop: layer[N-1] .. layer[first_trainable_layer].
        for li in range(self.num_layers - 1, first_li - 1, -1):
            snap = cap_layer_inputs[li]
            cap_layer_inputs[li] = None
            if snap is None:
                continue
            args_inf, kwargs_inf = snap
            layer_mod = self.layers[li]

            # Build regular (non-inference) inputs for this single layer only.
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

            # Prepare isolated shared_kv_states dict (Gemma-4 trailing KV-shared layers) with exact cross-layer grads.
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
            nvfp4_cleanup = (
                self._nvfp4_sr.arm_layer(layer_mod, lr_zero=lr_eff, step_id=self._step_counter, sync_grads=sync_grads)
                if (self._zero_state and self._nvfp4_sr is not None)
                else None
            )
            saved_gc = suspend_gradient_checkpointing(layer_mod)
            try:
                with torch.enable_grad(), ctx_fn():
                    bump_forward_generation()
                    layer_out = layer_mod(*layer_args, **layer_kwargs)
                    y_h = layer_out[0] if isinstance(layer_out, tuple) else layer_out
                    bwd_tensors: list[torch.Tensor] = [y_h]
                    bwd_grads: list[torch.Tensor] = [d_h.to(y_h.dtype)]

                    # Inject cross-layer KV gradients if this layer produced shared K/V consumed by trailing layers.
                    if local_skv is not None and li in d_shared_kv and li in local_skv:
                        kv_out = local_skv[li]
                        if isinstance(kv_out, tuple) and len(kv_out) == 2 and kv_out[0].requires_grad:
                            dk_in, dv_in = d_shared_kv.pop(li)
                            bwd_tensors.extend([kv_out[0], kv_out[1]])
                            bwd_grads.extend([dk_in.to(kv_out[0].dtype), dv_in.to(kv_out[1].dtype)])

                    torch.autograd.backward(bwd_tensors, bwd_grads)

                # Extract gradient flowing to layer li - 1 and any cross-layer shared KV gradients.
                d_h = h_in_reg.grad.detach() if h_in_reg.grad is not None else d_h
                for sk_idx, (k_r, v_r) in skv_tracked.items():
                    if k_r.grad is not None and v_r.grad is not None:
                        if sk_idx in d_shared_kv:
                            pk, pv = d_shared_kv[sk_idx]
                            d_shared_kv[sk_idx] = (pk + k_r.grad.detach(), pv + v_r.grad.detach())
                        else:
                            d_shared_kv[sk_idx] = (k_r.grad.detach(), v_r.grad.detach())
            finally:
                if nvfp4_cleanup is not None:
                    nvfp4_cleanup()
                restore_gradient_checkpointing(saved_gc)
                for hh in layer_hooks:
                    hh.remove()
                # Immediately destroy this layer's entire local graph before moving to layer li - 1.
                del layer_args, layer_kwargs, h_in_reg, skv_tracked, local_skv

        # 3c. Optional input embedding pullback (Full-FT when embed_tokens / embeddings is trainable).
        if first_li == 0 and self.embed_mod is not None and any(p.requires_grad for p in self.embed_mod.parameters()):
            skip_ids = {id(base_w)} if deferred_tied_dw is not None else None
            emb_hooks = self._arm_layer_zero_state_hooks(
                self.embed_mod, lr_zero=lr_eff, sync_grads=sync_grads, skip_param_ids=skip_ids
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
                emb_g = base_w.grad
                d_w_total = deferred_tied_dw.to(emb_g.dtype) + emb_g if emb_g is not None else deferred_tied_dw
                base_w.grad = None
                self._apply_or_accum_grad(base_w, d_w_total, sync_grads=sync_grads, lr_zero=lr_eff)
                deferred_tied_dw = None
        if deferred_tied_dw is not None:
            self._apply_or_accum_grad(base_w, deferred_tied_dw, sync_grads=sync_grads, lr_zero=lr_eff)

        if self._zero_state:
            self._commit_dirty_tracking_step()

        # Sync LoRA / non-zero-state parameter gradients across DP ranks (skipping EP-sharded & EP-hooked params).
        if (
            not self._zero_state
            and sync_grads
            and not self._ep_sweep_reduces_world
            and dist.is_available()
            and dist.is_initialized()
            and dist.get_world_size() > 1
        ):
            ws = float(dist.get_world_size())
            for p in self.model.parameters():
                if not (p.requires_grad and p.grad is not None and not hasattr(p, "to_local")):
                    continue
                pid = id(p)
                if pid in self._ep_sharded_params or pid in self._ep_dp_hooked_params:
                    continue
                dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                p.grad.div_(ws)

        # Build 2D logps & IS ratio tensors matching TRL / OnlineLossForwardMixin logging contract.
        logps_2d = torch.zeros((bsz, comp_width), device=self.device, dtype=torch.float32)
        ratio_2d = torch.ones((bsz, comp_width), device=self.device, dtype=torch.float32)
        logps_2d[row_idx, col_idx] = cur_lp_tok.clone()
        ratio_2d[row_idx, col_idx] = w_is_tok.clone()
        ratio_seq_2d = w_is_seq.clone().unsqueeze(1)  # [B, 1]

        return {
            "loss": loss_scalar.clone().detach(),
            "logps_2d": logps_2d,
            "ratio_2d": ratio_2d,
            "ratio_seq_2d": ratio_seq_2d,
        }

    # --- internal ---

    def _can_pack_varlen_rows(self, bsz: int) -> bool:
        """Whether Regime A can flatten ``B > 1`` variable-length rows into 1 pad-free varlen sequence safely."""
        if bsz <= 1:
            return False
        cfg = getattr(self.base_model, "config", None)
        if cfg is None or attention_reads_row_positions(cfg):
            return False
        if self._accepted_backbone_params is not None and "position_ids" not in self._accepted_backbone_params:
            return False
        if find_unmarked_sequence_mixer(cfg) is not None or not packing_isolation_is_measured(cfg):
            return False
        attn_impl = effective_attn_implementation(cfg)
        if has_live_attention_sinks(self.base_model) and attn_impl != "flash_attention_4":
            return False
        if is_document_isolating_attn_implementation(attn_impl):
            return True
        return attn_impl == "sdpa_flex_sliding" and not (
            has_dense_packing_leak(cfg) and not is_flash_attn_implementation(attn_impl)
        )

    def _try_build_dense_row_spans(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        p_len: int,
        active_c: int,
        comp_bool_trim: torch.Tensor,
    ) -> tuple[list[tuple[int, int]], torch.Tensor, int] | None:
        """Trim each row to contiguous real tokens ``[lo, hi)`` for per-row ``attention_mask=None`` SDPA forward."""
        bsz = int(input_ids.shape[0])
        if self._accepted_backbone_params is not None and "position_ids" not in self._accepted_backbone_params:
            return None
        try:
            spans, n_comps = _dense_row_spans(attention_mask, active_c)
        except ValueError:
            return None
        if len(spans) != bsz or any((hi - lo) < 1 for lo, hi in spans):
            return None
        for b, ((lo, hi), n_c) in enumerate(zip(spans, n_comps, strict=True)):
            if n_c > 0 and (hi != p_len + n_c or lo > p_len - 1):
                return None
            if int(comp_bool_trim[b].sum().item()) != n_c:
                return None
            if n_c > 0 and not bool(comp_bool_trim[b, :n_c].all().item()):
                return None
        total_real = sum(hi - lo for lo, hi in spans)
        if total_real >= int(input_ids.numel()):
            return None
        active_indices: list[int] = []
        cursor = 0
        for (lo, hi), n_c in zip(spans, n_comps, strict=True):
            if n_c > 0:
                base_off = cursor + (p_len - 1 - lo)
                active_indices.extend(range(base_off, base_off + n_c))
            cursor += hi - lo
        active_hidden_idx = torch.tensor(active_indices, device=input_ids.device, dtype=torch.long)
        return spans, active_hidden_idx, total_real

    def _maybe_build_packed_rows(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        p_len: int,
        active_c: int,
        comp_bool_trim: torch.Tensor,
    ) -> tuple[PackedRows, torch.Tensor] | None:
        """Flatten ``[B, P + C_eff]`` into pad-free ``(PackedRows, active_hidden_index)`` aligned 1:1 with ``nz``."""
        bsz = int(input_ids.shape[0])
        if not self._can_pack_varlen_rows(bsz):
            return None
        try:
            spans, n_comps = _dense_row_spans(attention_mask, active_c)
        except ValueError:
            return None
        if len(spans) != bsz or any((hi - lo) < 1 for lo, hi in spans):
            return None
        # Verify every active completion token aligns with contiguous [p_len, p_len + n_comp) per row.
        for b, ((lo, hi), n_c) in enumerate(zip(spans, n_comps, strict=True)):
            if n_c > 0 and (hi != p_len + n_c or lo > p_len - 1):
                return None
            if int(comp_bool_trim[b].sum().item()) != n_c:
                return None
            if n_c > 0 and not bool(comp_bool_trim[b, :n_c].all().item()):
                return None
        widths = [max(n_c, 1) for n_c in n_comps]
        cfg = getattr(self.base_model, "config", None)
        packed = build_packed_rows(input_ids, spans, widths, segment_markers_for(cfg))
        if self._accepted_backbone_params is not None and any(
            k not in self._accepted_backbone_params for k in packed.kwargs
        ):
            return None
        keep_pos = [c < n_c for n_c, w in zip(n_comps, widths, strict=True) for c in range(w)]
        keep_mask = torch.tensor(keep_pos, device=packed.hidden_index.device, dtype=torch.bool)
        active_hidden_idx = packed.hidden_index[keep_mask]
        return packed, active_hidden_idx

    def _budget_gc_suspend_layers(self, total_tokens: int) -> int:
        """Layer-budgeted GC suspension count, reserving unallocated Step-1 AdamW optimizer state + 8 GiB headroom."""
        if not torch.cuda.is_available() or self.device.type != "cuda":
            return 0
        n_train_layers = max(1, self.num_layers - self._first_trainable_layer)
        bytes_per_layer = int(total_tokens * (6 * self.hidden_size + 4 * self.intermediate_size) * 2 * 1.25)
        if bytes_per_layer <= 0:
            return n_train_layers
        dev_idx = 0 if self.device.index is None else self.device.index
        total_mem = torch.cuda.get_device_properties(dev_idx).total_memory
        used_mem = torch.cuda.memory_allocated(dev_idx)
        opt_reserve = 0
        if not self._zero_state and self._trainable_numel > 0:
            est_opt_bytes = 12 * self._trainable_numel
            if used_mem < self._param_bytes + (est_opt_bytes // 2):
                opt_reserve = est_opt_bytes
        avail_bytes = total_mem - used_mem - opt_reserve - _DIRECT_HEADROOM_RESERVE_BYTES
        if avail_bytes <= 0:
            return 0
        return min(n_train_layers, int(avail_bytes // bytes_per_layer))

    def _fits_direct_no_recompute(self, total_tokens: int) -> bool:
        n_train_layers = max(1, self.num_layers - self._first_trainable_layer)
        return self._budget_gc_suspend_layers(total_tokens) >= n_train_layers

    def _run_direct_no_recompute(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        packed_bundle: tuple[PackedRows, torch.Tensor] | None,
        dense_bundle: tuple[list[tuple[int, int]], torch.Tensor, int] | None,
        p_len: int,
        comp_width: int,
        active_c: int,
        comp_bool: torch.Tensor,
        comp_ids_trim: torch.Tensor,
        advantages: torch.Tensor,
        sampling_per_token_logps: torch.Tensor | None,
        old_per_token_logps: torch.Tensor | None,
        ref_per_token_logps: torch.Tensor | None,
        temperature: float,
        beta: float,
        epsilon: float,
        epsilon_high: float | None,
        loss_type: str,
        pg_formulation: str,
        offline_row_denom: torch.Tensor | None,
        min_log_prob: float | None,
        is_mode: str,
        is_clip_min: float | None,
        is_clip_max: float | None,
        num_items_in_batch: torch.Tensor | float | None,
        grad_accum_steps: int,
        sync_grads: bool,
        gc_suspend_layers: int,
        autocast_ctx: Any,
    ) -> dict[str, Any]:
        """Regime A: autograd backbone (varlen-packed or dense-trimmed when supported) + single-pass/tiled head."""
        bsz = input_ids.shape[0]
        ctx_fn = autocast_ctx if callable(autocast_ctx) else contextlib.nullcontext
        saved_gc = suspend_gradient_checkpointing(
            self.layer_backbone,
            max_layers=gc_suspend_layers,
            layers=self.layers[self._first_trainable_layer :],
        )
        try:
            with torch.enable_grad(), ctx_fn():
                if dense_bundle is not None:
                    dense_spans, active_hidden_idx, _ = dense_bundle
                    row_hiddens: list[torch.Tensor] = []
                    for b, (lo, hi) in enumerate(dense_spans):
                        bump_forward_generation()
                        row_pos = torch.arange(lo, hi, device=input_ids.device, dtype=torch.long).unsqueeze(0)
                        row_out = self.backbone(
                            input_ids=input_ids[b : b + 1, lo:hi],
                            attention_mask=None,
                            position_ids=row_pos,
                            use_cache=False,
                        )
                        row_hiddens.append(
                            row_out.last_hidden_state if hasattr(row_out, "last_hidden_state") else row_out[0]
                        )
                    last_hidden = torch.cat(row_hiddens, dim=1)
                else:
                    if packed_bundle is not None:
                        packed_rows, active_hidden_idx = packed_bundle
                        bb_ids = packed_rows.input_ids
                        bb_kw: dict[str, Any] = {
                            "input_ids": bb_ids,
                            "attention_mask": None,
                            "position_ids": packed_rows.position_ids,
                            "use_cache": False,
                            **packed_rows.kwargs,
                        }
                    else:
                        active_hidden_idx = None
                        bb_ids = input_ids
                        bb_kw = {"input_ids": bb_ids, "attention_mask": attention_mask, "use_cache": False}
                    if (
                        self.embed_mod is not None
                        and hasattr(self.embed_mod, "weight")
                        and hasattr(self.embed_mod.weight, "full_tensor")
                        and (
                            self._accepted_backbone_params is None or "inputs_embeds" in self._accepted_backbone_params
                        )
                    ):
                        emb_w = self.embed_mod.weight
                        emb_mesh = emb_w.device_mesh
                        emb_full = emb_w.full_tensor(grad_placements=(Partial(),) * emb_mesh.ndim)
                        if emb_mesh.size() > 1:
                            inv_m = 1.0 / float(emb_mesh.size())
                            emb_full.register_hook(lambda g, s=inv_m: g * s)
                        in_embeds = F.embedding(
                            bb_ids, emb_full, padding_idx=getattr(self.embed_mod, "padding_idx", None)
                        )
                        if hasattr(self.embed_mod, "embed_scale"):
                            in_embeds = in_embeds * self.embed_mod.embed_scale
                        bb_kw = {k: v for k, v in bb_kw.items() if k != "input_ids"}
                        bb_kw["inputs_embeds"] = in_embeds
                    bump_forward_generation()
                    backbone_out = self.backbone(**bb_kw)
                    last_hidden = (
                        backbone_out.last_hidden_state
                        if hasattr(backbone_out, "last_hidden_state")
                        else backbone_out[0]
                    )
        finally:
            restore_gradient_checkpointing(saved_gc)

        nz = comp_bool[:, :active_c].nonzero(as_tuple=False)
        row_idx = nz[:, 0]
        col_idx = nz[:, 1]
        pred_t = (p_len - 1) + col_idx
        target_ids = comp_ids_trim[row_idx, col_idx]

        adv_tok = advantages.float()[row_idx] if advantages.dim() == 1 else advantages.float()[row_idx, col_idx]
        samp_lp_tok = (
            sampling_per_token_logps.float()[row_idx, col_idx] if sampling_per_token_logps is not None else None
        )
        old_lp_tok = old_per_token_logps.float()[row_idx, col_idx] if old_per_token_logps is not None else None
        ref_lp_tok = ref_per_token_logps.float()[row_idx, col_idx] if ref_per_token_logps is not None else None
        seq_comp_lens = comp_bool.float().sum(dim=1)

        base_w, base_b, lm_lora = extract_linear_and_lora(self.lm_head)
        inv_temp = 1.0 / max(float(temperature), 1e-6)
        m_comp = int(target_ids.shape[0])
        vocab_size = int(base_w.shape[0])
        use_single_pass_head = (
            (m_comp * vocab_size * 2) <= _SINGLE_PASS_LOGITS_MAX_BYTES
            and self.head_transform == IDENTITY_HEAD_TRANSFORM
            and lm_lora is None
            and not hasattr(base_w, "full_tensor")
        )
        world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1

        if use_single_pass_head:
            with torch.enable_grad(), ctx_fn():
                h_pred_grad = (
                    last_hidden[0, active_hidden_idx]
                    if active_hidden_idx is not None
                    else last_hidden[row_idx, pred_t]
                )
                logits_active = F.linear(h_pred_grad, base_w, base_b)
                if temperature != 1.0:
                    logits_active = logits_active * inv_temp
                cur_lp_grad = selective_log_softmax(logits_active.unsqueeze(0), target_ids.unsqueeze(0)).squeeze(0)
            with torch.no_grad():
                cur_lp_tok = cur_lp_grad.detach().float()
                loss_scalar, coeff_tok, w_is_tok, w_is_seq = _compute_grpo_loss_and_coeff(
                    cur_lp_tok=cur_lp_tok,
                    adv_tok=adv_tok,
                    row_idx=row_idx,
                    seq_comp_lens=seq_comp_lens,
                    bsz=bsz,
                    samp_lp_tok=samp_lp_tok,
                    old_lp_tok=old_lp_tok,
                    ref_lp_tok=ref_lp_tok,
                    beta=beta,
                    epsilon=epsilon,
                    epsilon_high=epsilon_high,
                    loss_type=loss_type,
                    pg_formulation=pg_formulation,
                    offline_row_denom=offline_row_denom,
                    min_log_prob=min_log_prob,
                    is_mode=is_mode,
                    is_clip_min=is_clip_min,
                    is_clip_max=is_clip_max,
                    num_items_in_batch=num_items_in_batch,
                )
                grad_coeff_tok = coeff_tok / float(max(grad_accum_steps, 1))
                local_has_signal = int(bool(grad_coeff_tok.any()))

            if world_size > 1 and sync_grads:
                sig_dev = self.device if dist.get_backend() == "nccl" else torch.device("cpu")
                sig_t = torch.tensor([local_has_signal], device=sig_dev, dtype=torch.int32)
                dist.all_reduce(sig_t, op=dist.ReduceOp.MAX)
                has_grad_signal = bool(sig_t.item())
            else:
                has_grad_signal = bool(local_has_signal)

            if not has_grad_signal:
                if self._has_dtensor:
                    cur_lp_grad.backward(torch.zeros_like(cur_lp_grad))
                else:
                    del logits_active, cur_lp_grad, h_pred_grad, last_hidden
                    with torch.inference_mode(False):
                        for p in self.model.parameters():
                            if p.requires_grad and p.grad is None:
                                p.grad = torch.zeros_like(p)
            else:
                cur_lp_grad.backward(grad_coeff_tok.to(cur_lp_grad.dtype))
                del logits_active, cur_lp_grad, h_pred_grad, last_hidden
                if sync_grads and not self._ep_sweep_reduces_world and world_size > 1:
                    ws = float(world_size)
                    for p in self.model.parameters():
                        if not (p.requires_grad and p.grad is not None and not hasattr(p, "to_local")):
                            continue
                        pid = id(p)
                        if pid in self._ep_sharded_params or pid in self._ep_dp_hooked_params:
                            continue
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                        p.grad.div_(ws)
        else:
            h_pred = (
                last_hidden.detach()[0, active_hidden_idx]
                if active_hidden_idx is not None
                else last_hidden.detach()[row_idx, pred_t]
            )
            with torch.inference_mode():
                cur_lp_tok, lse_vocab = _tiled_head_logprobs(
                    h_pred=h_pred,
                    w_base=base_w,
                    b_base=base_b,
                    lora=lm_lora,
                    head_transform=self.head_transform,
                    target_ids=target_ids,
                    inv_temp=inv_temp,
                    vocab_tile=self.vocab_tile,
                )
                loss_scalar, coeff_tok, w_is_tok, w_is_seq = _compute_grpo_loss_and_coeff(
                    cur_lp_tok=cur_lp_tok,
                    adv_tok=adv_tok,
                    row_idx=row_idx,
                    seq_comp_lens=seq_comp_lens,
                    bsz=bsz,
                    samp_lp_tok=samp_lp_tok,
                    old_lp_tok=old_lp_tok,
                    ref_lp_tok=ref_lp_tok,
                    beta=beta,
                    epsilon=epsilon,
                    epsilon_high=epsilon_high,
                    loss_type=loss_type,
                    pg_formulation=pg_formulation,
                    offline_row_denom=offline_row_denom,
                    min_log_prob=min_log_prob,
                    is_mode=is_mode,
                    is_clip_min=is_clip_min,
                    is_clip_max=is_clip_max,
                    num_items_in_batch=num_items_in_batch,
                )
                grad_coeff_tok = coeff_tok / float(max(grad_accum_steps, 1))
                local_has_signal = int(bool(grad_coeff_tok.any()))

            if world_size > 1 and sync_grads:
                sig_dev = self.device if dist.get_backend() == "nccl" else torch.device("cpu")
                sig_t = torch.tensor([local_has_signal], device=sig_dev, dtype=torch.int32)
                dist.all_reduce(sig_t, op=dist.ReduceOp.MAX)
                has_grad_signal = bool(sig_t.item())
            else:
                has_grad_signal = bool(local_has_signal)

            if not has_grad_signal:
                if self._has_dtensor:
                    last_hidden.backward(torch.zeros_like(last_hidden))
                    for p in (base_w, base_b, *(lm_lora[:2] if lm_lora is not None else ())):
                        if p is not None and p.requires_grad and hasattr(p, "full_tensor"):
                            self._apply_or_accum_grad(
                                p, torch.zeros_like(get_raw_tensor_data(p)), sync_grads=sync_grads, lr_zero=0.0
                            )
                else:
                    del last_hidden
                    with torch.inference_mode(False):
                        for p in self.model.parameters():
                            if p.requires_grad and p.grad is None:
                                p.grad = torch.zeros_like(p)
            else:
                with torch.inference_mode():
                    compute_lm_w = bool(base_w.requires_grad)
                    compute_lm_b = bool(base_b is not None and base_b.requires_grad)
                    compute_lm_lora = bool(
                        lm_lora is not None and (lm_lora[0].requires_grad or lm_lora[1].requires_grad)
                    )
                    d_h_pred, d_w_lm, d_b_lm, d_la_lm, d_lb_lm = _tiled_head_pullback(
                        h_pred=h_pred,
                        w_base=base_w,
                        b_base=base_b,
                        lora=lm_lora,
                        head_transform=self.head_transform,
                        target_ids=target_ids,
                        lse_vocab=lse_vocab,
                        grad_coeff_tok=grad_coeff_tok,
                        inv_temp=inv_temp,
                        vocab_tile=self.vocab_tile,
                        compute_dw=compute_lm_w,
                        compute_db=compute_lm_b,
                        compute_lora=compute_lm_lora,
                    )

                if d_w_lm is not None:
                    self._apply_or_accum_grad(base_w, d_w_lm, sync_grads=sync_grads, lr_zero=0.0)
                    del d_w_lm
                if d_b_lm is not None and base_b is not None:
                    self._apply_or_accum_grad(base_b, d_b_lm, sync_grads=sync_grads, lr_zero=0.0)
                    del d_b_lm
                if lm_lora is not None and d_la_lm is not None and d_lb_lm is not None:
                    self._apply_or_accum_grad(lm_lora[0], d_la_lm, sync_grads=sync_grads, lr_zero=0.0)
                    self._apply_or_accum_grad(lm_lora[1], d_lb_lm, sync_grads=sync_grads, lr_zero=0.0)
                    del d_la_lm, d_lb_lm

                d_h = torch.zeros_like(last_hidden)
                if active_hidden_idx is not None:
                    d_h[0, active_hidden_idx] = d_h_pred.to(last_hidden.dtype)
                else:
                    d_h[row_idx, pred_t] = d_h_pred.to(last_hidden.dtype)
                del d_h_pred, h_pred
                last_hidden.backward(d_h)
                del last_hidden, d_h

                if sync_grads and not self._ep_sweep_reduces_world and world_size > 1:
                    ws = float(world_size)
                    for p in self.model.parameters():
                        if not (p.requires_grad and p.grad is not None and not hasattr(p, "to_local")):
                            continue
                        pid = id(p)
                        if pid in self._ep_sharded_params or pid in self._ep_dp_hooked_params:
                            continue
                        dist.all_reduce(p.grad, op=dist.ReduceOp.SUM)
                        p.grad.div_(ws)

        logps_2d = torch.zeros((bsz, comp_width), device=self.device, dtype=torch.float32)
        ratio_2d = torch.ones((bsz, comp_width), device=self.device, dtype=torch.float32)
        logps_2d[row_idx, col_idx] = cur_lp_tok.clone()
        ratio_2d[row_idx, col_idx] = w_is_tok.clone()
        ratio_seq_2d = w_is_seq.clone().unsqueeze(1)
        return {
            "loss": loss_scalar.clone().detach(),
            "logps_2d": logps_2d,
            "ratio_2d": ratio_2d,
            "ratio_seq_2d": ratio_seq_2d,
        }

    def _begin_dirty_tracking_step(self) -> None:
        if self._dirty_slots is None:
            slots: dict[int, tuple[int, nn.Parameter]] = {}
            for idx, p in enumerate(self.model.parameters()):
                slots[id(p)] = (idx, p)
            self._dirty_slots = slots
            self._dirty_flags_gpu = torch.zeros((max(len(slots), 1),), device=self.device, dtype=torch.int32)
            self._ep_expert_param_bufs = {}
            self._ep_layer_bufs = []
            for _lname, ep_layer in named_ep_layers(self.model):
                base_exp = list(ep_layer._base_expert_named_params())
                if not base_exp:
                    continue
                first_p = base_exp[0][1]
                if first_p.ndim >= 2 and first_p.shape[0] > 0:
                    num_e = int(first_p.shape[0])
                    step_buf = torch.zeros((num_e,), device=self.device, dtype=torch.int32)
                    if getattr(ep_layer, "_halo_local_expert_dirty", None) is None:
                        ep_layer._halo_local_expert_dirty = torch.zeros(  # type: ignore[attr-defined]
                            (num_e,), device=self.device, dtype=torch.int32
                        )
                    self._ep_layer_bufs.append((ep_layer, step_buf))
                    for _attr, ep_p in base_exp:
                        self._ep_expert_param_bufs[id(ep_p)] = step_buf
        if self._dirty_flags_gpu is not None:
            self._dirty_flags_gpu.zero_()
        for _ep_layer, step_buf in self._ep_layer_bufs:
            step_buf.zero_()

    def _dirty_views_for_param(self, param: nn.Parameter) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if self._dirty_slots is None or self._dirty_flags_gpu is None:
            return None, None
        entry = self._dirty_slots.get(id(param))
        if entry is None:
            return None, None
        slot = entry[0]
        return self._dirty_flags_gpu[slot : slot + 1], self._ep_expert_param_bufs.get(id(param))

    def _commit_dirty_tracking_step(self) -> None:
        if self._dirty_slots is None or self._dirty_flags_gpu is None:
            return
        flags_cpu = self._dirty_flags_gpu.tolist()
        for slot, p in self._dirty_slots.values():
            if flags_cpu[slot] != 0:
                torch.autograd.graph.increment_version(p)
        for ep_layer, step_buf in self._ep_layer_bufs:
            accum = getattr(ep_layer, "_halo_local_expert_dirty", None)
            if accum is not None:
                accum.bitwise_or_(step_buf)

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
            if world_size > 1 and not hasattr(param, "to_local"):
                dist.all_reduce(g, op=dist.ReduceOp.SUM)
                g.div_(float(world_size))
            flag_out, exp_out = self._dirty_views_for_param(param)
            p_idx = self._param_index_map.get(id(param), 0)
            if param.data.dtype in (torch.bfloat16, torch.float32):
                stochastic_rms_step_bf16_(
                    param.data,
                    g,
                    lr_step=lr_zero,
                    seed=0x5A17_0000 ^ (self._step_counter * 1000003) ^ (p_idx * 65537),
                    changed_flag_out=flag_out,
                    per_expert_changed_out=exp_out,
                )
            else:
                g_f = g.float()
                rms = g_f.pow(2).mean().sqrt().clamp_min(1e-8)
                param.data.add_((-lr_zero / rms) * g_f.to(param.data.dtype))
            param.grad = None
        else:
            del sync_grads
            g_cast = g.to(dtype=param.dtype)
            if hasattr(param, "full_tensor"):
                mesh = param.device_mesh
                mesh_size = int(mesh.size())
                g_dt = g_cast / float(mesh_size) if mesh_size > 1 else g_cast
                with torch.enable_grad():
                    p_full = param.full_tensor(grad_placements=(Partial(),) * mesh.ndim)
                    p_full.backward(g_dt)
                return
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
        """Attach immediate post-accumulate Philox SR hooks on trainable params of ``module`` when in zero-state mode."""
        if not self._zero_state:
            return []
        del sync_grads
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
            param._halo_zero_state_hooked = True  # type: ignore[attr-defined]

            def _build_hook(idx: int, _ep_info: tuple[Any, int] | None = ep_info):
                def _on_grad(p: nn.Parameter) -> None:
                    g = p.grad
                    if g is None:
                        return
                    if world_size > 1:
                        if _ep_info is not None:
                            dp_group, dp_size = _ep_info
                            if dp_size > 1 and dp_group is not None:
                                dist.all_reduce(g, op=dist.ReduceOp.SUM, group=dp_group)
                                g.div_(float(dp_size))
                        else:
                            dist.all_reduce(g, op=dist.ReduceOp.SUM)
                            g.div_(float(world_size))
                    flag_out, exp_out = self._dirty_views_for_param(p)
                    if p.data.dtype in (torch.bfloat16, torch.float32):
                        stochastic_rms_step_bf16_(
                            p.data,
                            g,
                            lr_step=lr_zero,
                            seed=0x9E37_0000 ^ (step_id * 1000003) ^ (idx * 65537),
                            changed_flag_out=flag_out,
                            per_expert_changed_out=exp_out,
                        )
                    else:
                        g_f = g.float()
                        rms = g_f.pow(2).mean().sqrt().clamp_min(1e-8)
                        p.data.add_((-lr_zero / rms) * g_f.to(p.data.dtype))
                    p.grad = None

                return _on_grad

            raw_handle = param.register_post_accumulate_grad_hook(_build_hook(det_idx))
            hooks.append(ZeroStateHookHandle(param, raw_handle))
        return hooks


# --- internal ---


class ZeroStateHookHandle:
    def __init__(self, param: nn.Parameter, handle: Any) -> None:
        self._param = param
        self._handle = handle

    def remove(self) -> None:
        self._param._halo_zero_state_hooked = False  # type: ignore[attr-defined]
        self._handle.remove()


def suspend_gradient_checkpointing(
    module: nn.Module,
    *,
    max_layers: int | None = None,
    layers: Any = None,
) -> list[nn.Module]:
    """Temporarily disable intra-layer ``gradient_checkpointing`` flags (all layers, or top ``max_layers``)."""
    toggled: list[nn.Module] = []
    if max_layers is not None:
        if max_layers <= 0:
            return toggled
        layer_list = list(layers) if layers is not None else []
        if layer_list and max_layers < len(layer_list):
            for layer_mod in reversed(layer_list):
                if len(toggled) >= max_layers:
                    break
                if getattr(layer_mod, "gradient_checkpointing", False) is True:
                    layer_mod.gradient_checkpointing = False  # type: ignore[assignment]
                    toggled.append(layer_mod)
            return toggled
    for sub in module.modules():
        if getattr(sub, "gradient_checkpointing", False) is True:
            sub.gradient_checkpointing = False  # type: ignore[assignment]
            toggled.append(sub)
    return toggled


def restore_gradient_checkpointing(toggled: list[nn.Module]) -> None:
    for sub in toggled:
        sub.gradient_checkpointing = True  # type: ignore[assignment]


def find_final_norm(layer_backbone: nn.Module) -> nn.Module | None:
    for attr in _FINAL_NORM_ATTRS:
        mod = getattr(layer_backbone, attr, None)
        if isinstance(mod, nn.Module) and not isinstance(mod, nn.Identity):
            return mod
    return None


def extract_linear_and_lora(
    mod: nn.Module,
) -> tuple[nn.Parameter, nn.Parameter | None, tuple[nn.Parameter, nn.Parameter, float] | None]:
    """Return ``(base_w, base_b, (lora_a, lora_b, scaling) | None)`` for plain or PEFT LoRA Linear."""
    if hasattr(mod, "base_layer") and hasattr(mod, "lora_A") and hasattr(mod, "lora_B"):
        base = mod.base_layer
        active = getattr(mod, "active_adapters", None)
        aname = active[0] if isinstance(active, (list, tuple)) and active else "default"
        if aname in mod.lora_A and aname in mod.lora_B:
            la = mod.lora_A[aname].weight
            lb = mod.lora_B[aname].weight
            sc_map = getattr(mod, "scaling", {})
            sc = float(sc_map[aname] if isinstance(sc_map, dict) and aname in sc_map else 1.0)
            return base.weight, getattr(base, "bias", None), (la, lb, sc)
        return base.weight, getattr(base, "bias", None), None
    return mod.weight, getattr(mod, "bias", None), None


def resolve_regular_tensors(obj: Any, memo: dict[int, torch.Tensor]) -> Any:
    """Recursively convert ``torch.inference_mode()`` tensors into regular detached tensors (memoized)."""
    if isinstance(obj, torch.Tensor):
        if not obj.is_inference():
            return obj.detach()
        oid = id(obj)
        if oid not in memo:
            memo[oid] = obj.clone().detach()
        return memo[oid]
    if isinstance(obj, tuple):
        return tuple(resolve_regular_tensors(x, memo) for x in obj)
    if isinstance(obj, list):
        return [resolve_regular_tensors(x, memo) for x in obj]
    if isinstance(obj, dict):
        return {k: resolve_regular_tensors(v, memo) for k, v in obj.items()}
    return obj


def get_raw_tensor_data(t: torch.Tensor) -> torch.Tensor:
    if hasattr(t, "full_tensor"):
        with torch.inference_mode(False), torch.no_grad():
            return t.detach().full_tensor()
    return t.data


def _tiled_head_logprobs(
    *,
    h_pred: torch.Tensor,  # [M, D]
    w_base: torch.Tensor,  # [V_full, D]
    b_base: torch.Tensor | None,  # [V_full] or None
    lora: tuple[nn.Parameter, nn.Parameter, float] | None,
    head_transform: HeadTransform,
    target_ids: torch.Tensor,  # [M]
    inv_temp: float,
    vocab_tile: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass 1 over 16k vocab tiles in ``torch.inference_mode()``: exact log-probs and LSE with ``HeadTransform``."""
    m_comp = h_pred.shape[0]
    device = h_pred.device
    h_scaled = head_transform.scale_hidden(h_pred)  # [M, D]
    w_raw = get_raw_tensor_data(w_base)
    b_raw = get_raw_tensor_data(b_base) if b_base is not None else None
    w_kept, b_kept = head_transform.kept_rows(w_raw, b_raw)
    vocab_n = int(w_kept.shape[0])

    # Precompute LoRA low-rank projection h_a = (h_scaled @ lora_a.T) once [M, R] if lm_head is LoRA-wrapped.
    h_lora_a: torch.Tensor | None = None
    lora_b_data: torch.Tensor | None = None
    lora_scale = 0.0
    if lora is not None:
        la, lb, sc = lora
        lora_scale = float(sc)
        la_raw = get_raw_tensor_data(la)
        lb_raw = get_raw_tensor_data(lb)
        h_lora_a = F.linear(h_scaled.to(la_raw.dtype), la_raw)  # [M, R]
        lora_b_data = lb_raw[:vocab_n]

    max_val = torch.full((m_comp,), float("-inf"), device=device, dtype=torch.float32)
    sum_exp = torch.zeros((m_comp,), device=device, dtype=torch.float32)
    target_scaled = torch.zeros((m_comp,), device=device, dtype=torch.float32)

    for v0 in range(0, vocab_n, vocab_tile):
        v1 = min(v0 + vocab_tile, vocab_n)
        w_t = w_kept[v0:v1]  # [tile, D]
        b_t = b_kept[v0:v1] if b_kept is not None else None
        z = F.linear(h_scaled.to(w_t.dtype), w_t, b_t).float()  # [M, tile]
        if h_lora_a is not None and lora_b_data is not None:
            z.add_(F.linear(h_lora_a, lora_b_data[v0:v1]).float(), alpha=lora_scale)

        if head_transform.logit_scale is not None:
            z.mul_(head_transform.logit_scale)
        if head_transform.softcap is not None:
            cap = head_transform.softcap
            z = torch.tanh(z / cap) * cap
        s = z * inv_temp  # [M, tile]

        tile_max = s.max(dim=-1).values
        new_max = torch.maximum(max_val, tile_max)
        sum_exp = sum_exp * torch.exp(max_val - new_max) + torch.exp(s - new_max.unsqueeze(1)).sum(dim=-1)
        max_val = new_max

        in_tile = (target_ids >= v0) & (target_ids < v1)
        if bool(in_tile.any()):
            idx_m = in_tile.nonzero(as_tuple=False).squeeze(1)
            local_t = target_ids[idx_m] - v0
            target_scaled[idx_m] = s[idx_m, local_t]

    lse_vocab = max_val + torch.log(sum_exp.clamp_min(1e-30))
    cur_lp_tok = target_scaled - lse_vocab
    return cur_lp_tok, lse_vocab


def _tiled_head_pullback(
    *,
    h_pred: torch.Tensor,  # [M, D]
    w_base: torch.Tensor,  # [V_full, D]
    b_base: torch.Tensor | None,
    lora: tuple[nn.Parameter, nn.Parameter, float] | None,
    head_transform: HeadTransform,
    target_ids: torch.Tensor,  # [M]
    lse_vocab: torch.Tensor,  # [M] fp32
    grad_coeff_tok: torch.Tensor,  # [M] fp32
    inv_temp: float,
    vocab_tile: int,
    compute_dw: bool,
    compute_db: bool,
    compute_lora: bool,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Pass 2 over 16k vocab tiles in ``torch.inference_mode()``: exact ``d_h_pred`` + optional ``dW`` / LoRA ``dA,dB``."""
    m_comp, hidden_d = h_pred.shape
    device = h_pred.device
    h_scaled = head_transform.scale_hidden(h_pred)  # [M, D]
    w_raw = get_raw_tensor_data(w_base)
    b_raw = get_raw_tensor_data(b_base) if b_base is not None else None
    w_kept, b_kept = head_transform.kept_rows(w_raw, b_raw)
    vocab_n = int(w_kept.shape[0])

    h_lora_a: torch.Tensor | None = None
    lora_a_raw: torch.Tensor | None = None
    lora_b_raw: torch.Tensor | None = None
    lora_b_data: torch.Tensor | None = None
    lora_scale = 0.0
    if lora is not None:
        la, lb, sc = lora
        lora_scale = float(sc)
        lora_a_raw = get_raw_tensor_data(la)
        lora_b_raw = get_raw_tensor_data(lb)
        h_lora_a = F.linear(h_scaled.to(lora_a_raw.dtype), lora_a_raw)  # [M, R]
        lora_b_data = lora_b_raw[:vocab_n]

    d_h_scaled = torch.zeros((m_comp, hidden_d), device=device, dtype=torch.float32)
    d_w_lm = torch.zeros_like(w_raw) if compute_dw else None
    d_b_lm = torch.zeros_like(b_raw) if (compute_db and b_raw is not None) else None
    d_la_lm = torch.zeros_like(lora_a_raw, dtype=torch.float32) if (compute_lora and lora_a_raw is not None) else None
    d_lb_lm = torch.zeros_like(lora_b_raw, dtype=torch.float32) if (compute_lora and lora_b_raw is not None) else None

    for v0 in range(0, vocab_n, vocab_tile):
        v1 = min(v0 + vocab_tile, vocab_n)
        w_t = w_kept[v0:v1]  # [tile, D]
        b_t = b_kept[v0:v1] if b_kept is not None else None
        z = F.linear(h_scaled.to(w_t.dtype), w_t, b_t).float()  # [M, tile]
        if h_lora_a is not None and lora_b_data is not None:
            z.add_(F.linear(h_lora_a, lora_b_data[v0:v1]).float(), alpha=lora_scale)

        u = z * head_transform.logit_scale if head_transform.logit_scale is not None else z
        if head_transform.softcap is not None:
            cap = head_transform.softcap
            th = torch.tanh(u / cap)
            l_val = th * cap
        else:
            th = None
            l_val = u
        s = l_val * inv_temp

        # dL / d(s_j) = grad_coeff_tok * (delta_{j, target} - p_j)
        probs = torch.exp(s - lse_vocab.unsqueeze(1))  # [M, tile] fp32
        d_s = -probs * grad_coeff_tok.unsqueeze(1)
        in_tile = (target_ids >= v0) & (target_ids < v1)
        if bool(in_tile.any()):
            idx_m = in_tile.nonzero(as_tuple=False).squeeze(1)
            local_t = target_ids[idx_m] - v0
            d_s[idx_m, local_t] += grad_coeff_tok[idx_m]

        d_z = d_s * inv_temp
        if th is not None:
            d_z.mul_(1.0 - th * th)
        if head_transform.logit_scale is not None:
            d_z.mul_(head_transform.logit_scale)

        d_z_cast = d_z.to(w_t.dtype)  # [M, tile]
        d_h_scaled.add_((d_z_cast @ w_t).float())

        if lora_b_data is not None and lora_a_raw is not None:
            d_ha_tile = (d_z_cast @ lora_b_data[v0:v1].to(d_z_cast.dtype)).float()  # [M, R]
            d_h_scaled.add_((d_ha_tile @ lora_a_raw.float()), alpha=lora_scale)
            if d_la_lm is not None:
                d_la_lm.add_(d_ha_tile.T @ h_scaled.float(), alpha=lora_scale)
            if d_lb_lm is not None and h_lora_a is not None:
                d_lb_lm[v0:v1].add_(d_z.T @ h_lora_a.float(), alpha=lora_scale)

        if d_w_lm is not None:
            d_w_lm[v0:v1].copy_(d_z_cast.T @ h_scaled.to(d_z_cast.dtype))
        if d_b_lm is not None:
            d_b_lm[v0:v1].copy_(d_z.sum(dim=0).to(d_b_lm.dtype))

    if head_transform.hidden_scale is not None:
        d_h_scaled.mul_(head_transform.hidden_scale)
    return d_h_scaled, d_w_lm, d_b_lm, d_la_lm, d_lb_lm


def _clip_is_ratio(
    raw_ratio: torch.Tensor,
    is_mode: str,
    is_clip_min: float | None,
    is_clip_max: float | None,
) -> torch.Tensor:
    mode = str(is_mode).lower()
    if mode.endswith("mask"):
        keep = torch.ones_like(raw_ratio, dtype=torch.bool)
        if is_clip_min is not None:
            keep &= raw_ratio >= float(is_clip_min)
        if is_clip_max is not None:
            keep &= raw_ratio <= float(is_clip_max)
        return torch.where(keep, raw_ratio, torch.zeros_like(raw_ratio))
    # Truncation mode (matches OnlineLossForwardMixin._clip_ratio; defaults to upper cap 2.0 when both bounds are None).
    lo = float(is_clip_min) if is_clip_min is not None else None
    hi = float(is_clip_max) if is_clip_max is not None else (2.0 if lo is None else None)
    return torch.clamp(raw_ratio, min=lo, max=hi)


def _compute_grpo_loss_and_coeff(
    *,
    cur_lp_tok: torch.Tensor,  # [M] fp32
    adv_tok: torch.Tensor,  # [M] fp32
    row_idx: torch.Tensor,  # [M] int64
    seq_comp_lens: torch.Tensor,  # [B] fp32
    bsz: int,
    samp_lp_tok: torch.Tensor | None,
    old_lp_tok: torch.Tensor | None,
    ref_lp_tok: torch.Tensor | None,
    beta: float,
    epsilon: float,
    epsilon_high: float | None,
    loss_type: str,
    pg_formulation: str = "reinforce",
    offline_row_denom: torch.Tensor | None = None,
    min_log_prob: float | None = None,
    is_mode: str,
    is_clip_min: float | None,
    is_clip_max: float | None,
    num_items_in_batch: torch.Tensor | float | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute exact GRPO scalar loss, per-token derivative ``dL / d(cur_lp_tok)``, token IS, and seq IS."""
    m_comp = cur_lp_tok.shape[0]
    device = cur_lp_tok.device

    # 1. Detached vLLM importance-sampling weight.
    if samp_lp_tok is not None:
        delta_lp = torch.nan_to_num(cur_lp_tok - samp_lp_tok, nan=0.0)
        if is_mode.startswith("sequence"):
            seq_delta = torch.zeros((bsz,), device=device, dtype=torch.float32)
            seq_delta.index_add_(0, row_idx, delta_lp)
            w_is_seq = _clip_is_ratio(torch.exp(seq_delta.clamp(-20.0, 20.0)), is_mode, is_clip_min, is_clip_max)
            w_is_tok = w_is_seq[row_idx]
        else:
            w_is_tok = _clip_is_ratio(torch.exp(delta_lp.clamp(-20.0, 20.0)), is_mode, is_clip_min, is_clip_max)
            w_is_seq = torch.ones((bsz,), device=device, dtype=torch.float32)
    else:
        w_is_tok = torch.ones((m_comp,), device=device, dtype=torch.float32)
        w_is_seq = torch.ones((bsz,), device=device, dtype=torch.float32)

    # 2. Policy objective value and exact d(obj) / d(cur_lp_tok).
    if offline_row_denom is not None:
        if min_log_prob is not None:
            neg_clamped = (adv_tok < 0.0) & (cur_lp_tok < float(min_log_prob))
            eff_lp_tok = torch.where(neg_clamped, torch.full_like(cur_lp_tok, float(min_log_prob)), cur_lp_tok)
            dlp_dcur = torch.where(neg_clamped, torch.zeros_like(cur_lp_tok), torch.ones_like(cur_lp_tok))
        else:
            eff_lp_tok = cur_lp_tok
            dlp_dcur = torch.ones_like(cur_lp_tok)
        if pg_formulation == "prob_weighted":
            pi_tok = torch.exp(eff_lp_tok)
            per_tok_obj = -(pi_tok * adv_tok)
            d_obj_dlp = -(pi_tok * adv_tok) * dlp_dcur
        else:
            per_tok_obj = -(eff_lp_tok * adv_tok)
            d_obj_dlp = -adv_tok * dlp_dcur
        if beta != 0.0 and ref_lp_tok is not None:
            eff_ref = (
                torch.where(adv_tok < 0.0, ref_lp_tok.clamp(min=float(min_log_prob)), ref_lp_tok)
                if min_log_prob is not None
                else ref_lp_tok
            )
            eff_ref_clamped, _ = clamp_ref_logps(eff_ref, eff_lp_tok.detach())
            kl_diff = eff_ref_clamped - eff_lp_tok
            exp_diff = torch.exp(kl_diff)
            per_tok_obj = per_tok_obj + float(beta) * (exp_diff - kl_diff - 1.0)
            d_obj_dlp = d_obj_dlp + float(beta) * (1.0 - exp_diff) * dlp_dcur
        denom_tok = offline_row_denom.float()[row_idx].clamp_min(1e-8)
        coeff_tok = d_obj_dlp / denom_tok
        loss_scalar = (per_tok_obj / denom_tok).sum()
        return loss_scalar, coeff_tok, w_is_tok, w_is_seq
    elif old_lp_tok is None:
        # Online num_iterations == 1: ratio = exp(lp - lp.detach()) == 1.0, d(ratio)/d(lp) = 1.0.
        per_tok_obj = -(w_is_tok * adv_tok)
        d_obj_dlp = -(w_is_tok * adv_tok)
    else:
        eps_hi = float(epsilon if epsilon_high is None else epsilon_high)
        ratio = torch.exp((cur_lp_tok - old_lp_tok).clamp(-20.0, 20.0))
        clipped = ratio.clamp(1.0 - float(epsilon), 1.0 + eps_hi)
        surr1 = ratio * adv_tok
        surr2 = clipped * adv_tok
        use_unclipped = surr1 <= surr2
        per_tok_obj = -w_is_tok * torch.minimum(surr1, surr2)
        d_obj_dlp = torch.where(use_unclipped, -(w_is_tok * ratio * adv_tok), torch.zeros_like(adv_tok))

    # 3. Optional k3 KL penalty: beta * (exp(ref - lp) - (ref - lp) - 1), d/dlp = beta * (1 - exp(ref - lp)).
    if beta != 0.0 and ref_lp_tok is not None:
        kl_diff = (ref_lp_tok - cur_lp_tok).clamp(-20.0, 20.0)
        exp_diff = torch.exp(kl_diff)
        per_tok_obj = per_tok_obj + float(beta) * (exp_diff - kl_diff - 1.0)
        d_obj_dlp = d_obj_dlp + float(beta) * (1.0 - exp_diff)

    # 4. Reduction normalizer matching TRL / Halo loss_type.
    if offline_row_denom is not None:
        denom_tok = offline_row_denom.float()[row_idx].clamp_min(1e-8)
        coeff_tok = d_obj_dlp / denom_tok
        loss_scalar = (per_tok_obj / denom_tok).sum()
        return loss_scalar, coeff_tok, w_is_tok, w_is_seq

    world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
    if loss_type == "grpo":
        denom_tok = (float(bsz) * seq_comp_lens.clamp_min(1.0))[row_idx]
        coeff_tok = d_obj_dlp / denom_tok
        loss_scalar = (per_tok_obj / denom_tok).sum()
    else:
        if num_items_in_batch is not None:
            n_items = float(
                num_items_in_batch.item() if isinstance(num_items_in_batch, torch.Tensor) else num_items_in_batch
            )
            denom = max(n_items / float(max(world_size, 1)), 1.0)
        else:
            denom = float(max(m_comp, 1))
        coeff_tok = d_obj_dlp / denom
        loss_scalar = per_tok_obj.sum() / denom

    return loss_scalar, coeff_tok, w_is_tok, w_is_seq


def _dense_row_spans(
    attention_mask: torch.Tensor, completion_width: int = 0
) -> tuple[list[tuple[int, int]], list[int]]:
    """Real-token span ``[lo, hi)`` per row and count in the last ``completion_width`` cols (1 D2H sync)."""
    real = attention_mask.detach().bool()
    width = real.size(1)
    columns = torch.arange(width, device=real.device)
    lo = torch.where(real, columns, width).amin(dim=1)
    hi = torch.where(real, columns + 1, 0).amax(dim=1)
    malformed = real.sum(dim=1) != (hi - lo)
    completion = real[:, -completion_width:].sum(dim=1) if completion_width > 0 else torch.zeros_like(lo)
    thin = (hi - lo) < 2
    widen_left = thin & (lo > 0)
    table = torch.stack(
        [
            torch.where(widen_left, lo - 1, lo),
            torch.where(thin & ~widen_left, hi + 1, hi),
            completion,
            malformed.long(),
        ],
        dim=1,
    ).cpu()
    if bool(table[:, 3].any()):
        raise ValueError("Non-contiguous or empty attention_mask row cannot be varlen-packed.")
    spans = [(int(r[0]), int(r[1])) for r in table[:, :2].tolist()]
    n_comps = [int(c) for c in table[:, 2].tolist()]
    return spans, n_comps


def _resolve_accepted_kwargs(fn: Any) -> frozenset[str] | None:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return None
    for p in sig.parameters.values():
        if p.kind == inspect.Parameter.VAR_KEYWORD:
            return None
    return frozenset(sig.parameters.keys())
