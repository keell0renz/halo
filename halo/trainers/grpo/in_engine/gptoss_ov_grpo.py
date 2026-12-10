"""Inference-mode OV-GRPO engine for ``GptOssForCausalLM`` (varlen forward, 16k-tiled 201k ``lm_head`` GRPO+IS
pullback, top-down layerwise pullback with Philox sub-ULP stochastic rounding and overlapped FSDP2/DDP reductions)."""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.distributed.tensor import DTensor

from halo.distributed.expert_parallel.moe_layer.layer import named_ep_layers
from halo.env import ov_grpo_top_k_qk, ov_grpo_zero_state
from halo.kernels.gptoss_fast_moe import extract_gptoss_moe_weights, fused_add_rmsnorm, fused_rmsnorm
from halo.kernels.gptoss_sink_attn import (
    gptoss_sink_attn_varlen_dqdkdv_bwd,
    gptoss_sink_attn_varlen_dv_bwd,
    gptoss_sink_attn_varlen_fwd_lse,
)
from halo.kernels.grouped_mm import fast_grouped_mm
from halo.kernels.lowp.stochastic_rounding import stochastic_rms_step_bf16_, warm_stochastic_rounding_kernels
from halo.trainers.grpo.in_engine.universal_ov_grpo import should_enable_universal_zero_state

logger = logging.getLogger(__name__)


@dataclass
class _MirrorEntry:
    param: nn.Parameter
    buf: torch.Tensor
    is_dtensor: bool
    last_version: tuple[int, int]


@dataclass
class _LoraMirrorEntry:
    base_param: nn.Parameter
    lora_a: nn.Parameter
    lora_b: nn.Parameter
    scaling: float
    buf: torch.Tensor
    last_versions: tuple[tuple[int, int], tuple[int, int], tuple[int, int]]


def _unwrap_peft_base(model: nn.Module) -> nn.Module:
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _extract_linear_and_lora(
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


@dataclass
class _OVLayerBundle:
    layer_idx: int
    layer: nn.Module
    in_norm_w: torch.Tensor
    in_norm_eps: float
    post_norm_w: torch.Tensor
    post_norm_eps: float
    q_w: torch.Tensor
    q_b: torch.Tensor | None
    k_w: torch.Tensor
    k_b: torch.Tensor | None
    v_w: torch.Tensor
    v_b: torch.Tensor | None
    o_w: torch.Tensor
    o_b: torch.Tensor | None
    sinks: torch.Tensor
    scaling: float
    window: int
    router_w: torch.Tensor
    router_b: torch.Tensor | None
    w_gate: torch.Tensor
    w_up: torch.Tensor
    w_down: torch.Tensor
    b_gate: torch.Tensor | None
    b_up: torch.Tensor | None
    b_down: torch.Tensor | None
    alpha: float
    limit: float
    # Live parameter references for gradient assignment / trainability checks
    q_w_param: nn.Parameter
    q_b_param: nn.Parameter | None
    k_w_param: nn.Parameter
    k_b_param: nn.Parameter | None
    v_w_param: nn.Parameter
    v_b_param: nn.Parameter | None
    o_w_param: nn.Parameter
    o_b_param: nn.Parameter | None
    in_norm_param: nn.Parameter
    post_norm_param: nn.Parameter
    router_w_param: nn.Parameter
    router_b_param: nn.Parameter | None
    w_gate_param: nn.Parameter | None
    w_up_param: nn.Parameter | None
    w_down_param: nn.Parameter | None
    b_gate_param: nn.Parameter | None
    b_up_param: nn.Parameter | None
    b_down_param: nn.Parameter | None
    q_lora: tuple[nn.Parameter, nn.Parameter, float] | None = None
    k_lora: tuple[nn.Parameter, nn.Parameter, float] | None = None
    v_lora: tuple[nn.Parameter, nn.Parameter, float] | None = None
    o_lora: tuple[nn.Parameter, nn.Parameter, float] | None = None


class GptOssLiveWeightView:
    """Shared live weight view for ``GptOssForCausalLM`` (Full-FT, FSDP2 DTensor, EP>=2, and PEFT LoRA)."""

    def __init__(self, model: nn.Module, *, ep_group: Any = None) -> None:
        base_model = _unwrap_peft_base(model)
        self.model = model
        self.backbone = base_model.model
        self.lm_head = base_model.lm_head
        self.config = base_model.config
        self.device = next(base_model.parameters()).device
        self._mirrors: dict[int, _MirrorEntry] = {}
        self._lora_mirrors: list[_LoraMirrorEntry] = []
        self.ep_group = ep_group
        self.ep_size = (
            dist.get_world_size(ep_group)
            if (ep_group is not None and dist.is_available() and dist.is_initialized())
            else 1
        )
        self.ep_rank = dist.get_rank(ep_group) if self.ep_size > 1 else 0

        self.embed_w = self._register(self.backbone.embed_tokens.weight)
        self.final_norm_w = self._register(self.backbone.norm.weight)
        self.lm_head_w = self._register(self.lm_head.weight)
        self.lm_head_b = self._register(self.lm_head.bias) if getattr(self.lm_head, "bias", None) is not None else None
        self.dtype = self.lm_head_w.dtype

        swa_win = getattr(self.config, "sliding_window", 128)
        swa_win = int(swa_win) if swa_win is not None and int(swa_win) > 0 else 0
        layer_types = getattr(self.config, "layer_types", None)
        head_dim = int(
            getattr(self.config, "head_dim", int(self.config.hidden_size) // int(self.config.num_attention_heads))
        )

        self.layers: list[_OVLayerBundle] = []
        for li, layer in enumerate(self.backbone.layers):
            attn = layer.self_attn
            mlp = layer.mlp
            router = mlp.router
            wg_raw, wu_raw, wd_raw, bg_raw, bu_raw, bd_raw, alpha, limit = extract_gptoss_moe_weights(mlp)

            is_swa = (
                swa_win > 0
                and layer_types is not None
                and li < len(layer_types)
                and "sliding" in str(layer_types[li]).lower()
            )
            win = swa_win if is_swa else 0

            # Note: if wg_raw is a strided slice of interleaved gate_up_proj, mirror the parent parameter when DTensor
            w_gate_p = getattr(mlp, "gate_proj_gmm", None)
            w_up_p = getattr(mlp, "up_proj_gmm", None)
            w_down_p = getattr(mlp, "down_proj", getattr(getattr(mlp, "experts", None), "down_proj", None))
            b_gate_p = getattr(mlp, "gate_proj_gmm_bias", None)
            b_up_p = getattr(mlp, "up_proj_gmm_bias", None)
            b_down_p = getattr(mlp, "down_proj_bias", getattr(getattr(mlp, "experts", None), "down_proj_bias", None))

            if w_gate_p is not None and w_up_p is not None:
                wg = self._register(w_gate_p)
                wu = self._register(w_up_p)
                bg = self._register(b_gate_p) if b_gate_p is not None else None
                bu = self._register(b_up_p) if b_up_p is not None else None
            else:
                container = getattr(mlp, "experts", mlp)
                gu_full = self._register(container.gate_up_proj)
                wg = gu_full[..., ::2]
                wu = gu_full[..., 1::2]
                gu_b = getattr(container, "gate_up_proj_bias", None)
                if gu_b is not None:
                    gu_b_full = self._register(gu_b)
                    bg = gu_b_full[..., ::2]
                    bu = gu_b_full[..., 1::2]
                else:
                    bg = bu = None

            wd = self._register(w_down_p) if w_down_p is not None else wd_raw
            bd = self._register(b_down_p) if b_down_p is not None else bd_raw

            q_wp, q_bp, q_lora = _extract_linear_and_lora(attn.q_proj)
            k_wp, k_bp, k_lora = _extract_linear_and_lora(attn.k_proj)
            v_wp, v_bp, v_lora = _extract_linear_and_lora(attn.v_proj)
            o_wp, o_bp, o_lora = _extract_linear_and_lora(attn.o_proj)

            self.layers.append(
                _OVLayerBundle(
                    layer_idx=li,
                    layer=layer,
                    in_norm_w=self._register(layer.input_layernorm.weight),
                    in_norm_eps=float(getattr(layer.input_layernorm, "variance_epsilon", 1e-5)),
                    post_norm_w=self._register(layer.post_attention_layernorm.weight),
                    post_norm_eps=float(getattr(layer.post_attention_layernorm, "variance_epsilon", 1e-5)),
                    q_w=self._register_linear_weight(q_wp, q_lora),
                    q_b=self._register(q_bp) if q_bp is not None else None,
                    k_w=self._register_linear_weight(k_wp, k_lora),
                    k_b=self._register(k_bp) if k_bp is not None else None,
                    v_w=self._register_linear_weight(v_wp, v_lora),
                    v_b=self._register(v_bp) if v_bp is not None else None,
                    o_w=self._register_linear_weight(o_wp, o_lora),
                    o_b=self._register(o_bp) if o_bp is not None else None,
                    sinks=self._register(attn.sinks),
                    scaling=float(getattr(attn, "scaling", head_dim**-0.5)),
                    window=win,
                    router_w=self._register(router.weight),
                    router_b=self._register(router.bias) if getattr(router, "bias", None) is not None else None,
                    w_gate=wg,
                    w_up=wu,
                    w_down=wd,
                    b_gate=bg,
                    b_up=bu,
                    b_down=bd,
                    alpha=alpha,
                    limit=limit,
                    q_w_param=q_wp,
                    q_b_param=q_bp,
                    k_w_param=k_wp,
                    k_b_param=k_bp,
                    v_w_param=v_wp,
                    v_b_param=v_bp,
                    o_w_param=o_wp,
                    o_b_param=o_bp,
                    in_norm_param=layer.input_layernorm.weight,
                    post_norm_param=layer.post_attention_layernorm.weight,
                    router_w_param=router.weight,
                    router_b_param=getattr(router, "bias", None),
                    w_gate_param=w_gate_p,
                    w_up_param=w_up_p,
                    w_down_param=w_down_p,
                    b_gate_param=b_gate_p,
                    b_up_param=b_up_p,
                    b_down_param=b_down_p,
                    q_lora=q_lora,
                    k_lora=k_lora,
                    v_lora=v_lora,
                    o_lora=o_lora,
                )
            )
        self.local_num_experts = (
            int(self.layers[0].w_gate.shape[0]) if self.layers else int(self.config.num_local_experts)
        )
        self.local_expert_start = self.ep_rank * self.local_num_experts
        self.local_expert_end = self.local_expert_start + self.local_num_experts

    @torch.inference_mode()
    def sync_dirty_dtensors(self) -> int:
        """COLLECTIVE. Refresh dirty FSDP2 ``DTensor`` mirrors and folded LoRA mirrors, preserving ``data_ptr()``."""
        updated = 0
        dt_entries = [e for e in self._mirrors.values() if e.is_dtensor]
        if dt_entries:
            cur_versions = [_param_version_pair(e.param) for e in dt_entries]
            dirty = [1 if cv != e.last_version else 0 for e, cv in zip(dt_entries, cur_versions, strict=True)]
            if dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1:
                t_dirty = torch.tensor(dirty, device=self.device, dtype=torch.int32)
                dist.all_reduce(t_dirty, op=dist.ReduceOp.MAX)
                dirty = t_dirty.tolist()
            for entry, cv, is_dirty in zip(dt_entries, cur_versions, dirty, strict=True):
                if is_dirty:
                    full = entry.param.detach().full_tensor()
                    entry.buf.copy_(full)
                    del full
                    entry.last_version = cv
                    updated += 1
        for lm in self._lora_mirrors:
            cur_v = (
                _param_version_pair(lm.base_param),
                _param_version_pair(lm.lora_a),
                _param_version_pair(lm.lora_b),
            )
            if cur_v != lm.last_versions:
                base_t = self._mirrors[id(lm.base_param)].buf
                a_t = lm.lora_a.detach().full_tensor() if isinstance(lm.lora_a, DTensor) else lm.lora_a.data
                b_t = lm.lora_b.detach().full_tensor() if isinstance(lm.lora_b, DTensor) else lm.lora_b.data
                delta = (b_t.float() @ a_t.float()) * lm.scaling
                lm.buf.copy_((base_t.float() + delta).to(lm.buf.dtype))
                lm.last_versions = cur_v
                updated += 1
        return updated

    # --- internal ---

    def _register_linear_weight(
        self,
        base_param: nn.Parameter,
        lora: tuple[nn.Parameter, nn.Parameter, float] | None,
    ) -> torch.Tensor:
        base_buf = self._register(base_param)
        if lora is None:
            return base_buf
        la, lb, sc = lora
        with torch.inference_mode():
            a_t = la.detach().full_tensor() if isinstance(la, DTensor) else la.data
            b_t = lb.detach().full_tensor() if isinstance(lb, DTensor) else lb.data
            folded = (base_buf.float() + (b_t.float() @ a_t.float()) * sc).to(base_buf.dtype).contiguous()
        self._lora_mirrors.append(
            _LoraMirrorEntry(
                base_param=base_param,
                lora_a=la,
                lora_b=lb,
                scaling=sc,
                buf=folded,
                last_versions=(_param_version_pair(base_param), _param_version_pair(la), _param_version_pair(lb)),
            )
        )
        return folded

    def _register(self, param: nn.Parameter) -> torch.Tensor:
        pid = id(param)
        if pid in self._mirrors:
            return self._mirrors[pid].buf
        is_dt = isinstance(param.data, DTensor) or isinstance(param, DTensor)
        if is_dt:
            with torch.inference_mode():
                buf = param.detach().full_tensor().contiguous().clone()
            self._mirrors[pid] = _MirrorEntry(
                param=param,
                buf=buf,
                is_dtensor=True,
                last_version=_param_version_pair(param),
            )
            return buf
        self._mirrors[pid] = _MirrorEntry(
            param=param,
            buf=param.data,
            is_dtensor=False,
            last_version=_param_version_pair(param),
        )
        return param.data


class GptOssOVGRPOEngine:
    """Zero-padding, zero-autograd ``OV-GRPO`` forward/pullback engine for ``GptOssForCausalLM``."""

    def __init__(
        self,
        model: nn.Module,
        weight_view: GptOssLiveWeightView | None = None,
        *,
        vocab_tile: int = 16384,
        top_k_qk: int | None = None,
    ) -> None:
        self.model = model
        self.weights = weight_view if weight_view is not None else GptOssLiveWeightView(model)
        self.config = model.config
        self.device = self.weights.device
        self.dtype = self.weights.dtype
        self.vocab_tile = int(vocab_tile)

        self.num_layers = int(self.config.num_hidden_layers)
        self.hidden_size = int(self.config.hidden_size)
        self.h_q = int(self.config.num_attention_heads)
        self.h_kv = int(self.config.num_key_value_heads)
        self.head_dim = int(getattr(self.config, "head_dim", self.hidden_size // self.h_q))
        self.top_k = int(getattr(self.config, "num_experts_per_tok", 4))
        self.num_experts = int(getattr(self.config, "num_local_experts", 32))
        self.final_norm_eps = float(getattr(self.weights.backbone.norm, "variance_epsilon", 1e-5))

        env_qk = ov_grpo_top_k_qk()
        self.top_k_qk_override = top_k_qk if top_k_qk is not None else env_qk
        self._first_trainable_layer = self._find_first_trainable_layer()
        self._zero_state = self._resolve_zero_state()
        if torch.cuda.is_available():
            warm_stochastic_rounding_kernels()
        if (
            self._zero_state
            and not getattr(self.model, "_halo_zero_state_warned", False)
            and (not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0)
        ):
            self.model._halo_zero_state_warned = True  # type: ignore[attr-defined]
            first_param = next(self.model.parameters(), None)
            total_gib = (
                torch.cuda.get_device_properties(first_param.device).total_memory / (1024**3)
                if first_param is not None and first_param.is_cuda and torch.cuda.is_available()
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
        self._step_counter = 0
        self._dirty_slots: dict[int, tuple[int, nn.Parameter]] | None = None
        self._dirty_flags_gpu: torch.Tensor | None = None
        self._ep_expert_param_bufs: dict[int, torch.Tensor] = {}
        self._ep_layer_bufs: list[tuple[nn.Module, torch.Tensor]] = []

        # Precompute YaRN RoPE table up to 4096 (grows dynamically if longer)
        self._rope_cap = 2048
        self._cos_table, self._sin_table = self._build_rope_table(self._rope_cap)

    @property
    def first_trainable_layer(self) -> int:
        return self._first_trainable_layer

    def refresh_trainability(self) -> None:
        self._first_trainable_layer = self._find_first_trainable_layer()
        self._zero_state = self._resolve_zero_state()
        if torch.cuda.is_available():
            warm_stochastic_rounding_kernels()
        if (
            self._zero_state
            and not getattr(self.model, "_halo_zero_state_warned", False)
            and (not (dist.is_available() and dist.is_initialized()) or dist.get_rank() == 0)
        ):
            self.model._halo_zero_state_warned = True  # type: ignore[attr-defined]
            first_param = next(self.model.parameters(), None)
            total_gib = (
                torch.cuda.get_device_properties(first_param.device).total_memory / (1024**3)
                if first_param is not None and first_param.is_cuda and torch.cuda.is_available()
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

    @torch.inference_mode()
    def run_microbatch(
        self,
        *,
        prompt_ids: torch.Tensor,  # [B, P]
        prompt_mask: torch.Tensor,  # [B, P]
        completion_ids: torch.Tensor,  # [B, C]
        completion_mask: torch.Tensor,  # [B, C]
        advantages: torch.Tensor,  # [B] or [B, C]
        sampling_per_token_logps: torch.Tensor | None,  # [B, C] or None
        temperature: float = 1.0,
        loss_type: str = "grpo",
        is_mode: str = "token_truncate",
        is_clip_min: float | None = None,
        is_clip_max: float | None = None,
        num_items_in_batch: torch.Tensor | float | None = None,
        grad_accum_steps: int = 1,
        sync_grads: bool = True,
        lr_zero_state: float = 1e-5,
    ) -> dict[str, Any]:
        """Run 1 zero-pad varlen forward + 16k-tiled lm_head pullback + top-down OV-GRPO backward + async DDP reduce."""
        self.weights.sync_dirty_dtensors()
        self._step_counter += 1
        if self._step_counter == 1:
            logger.info(
                "GptOssOVGRPOEngine executing step 1 in 100%% torch.inference_mode() "
                "(zero_state=%s, first_trainable_layer=%d/%d)",
                self._zero_state,
                self._first_trainable_layer,
                self.num_layers,
            )

        # 1. Pack active prompt+completion tokens into zero-padding flat varlen [N_tot]
        packed = _pack_varlen_batch(
            prompt_ids=prompt_ids,
            prompt_mask=prompt_mask,
            completion_ids=completion_ids,
            completion_mask=completion_mask,
            advantages=advantages,
            sampling_logps=sampling_per_token_logps,
        )
        if packed is None:
            bsz_empty = int(completion_ids.shape[0])
            return {
                "loss": torch.zeros((), device=self.device, dtype=torch.float32),
                "logps_2d": torch.zeros_like(completion_mask, dtype=torch.float32),
                "ratio_2d": torch.ones_like(completion_mask, dtype=torch.float32),
                "ratio_seq_2d": torch.ones((bsz_empty, 1), device=self.device, dtype=torch.float32),
            }

        flat_ids = packed["flat_ids"]  # [N_tot]
        flat_pos = packed["flat_pos"]  # [N_tot]
        cu_seqlens = packed["cu_seqlens"]  # [B + 1] int32
        max_seqlen = int(packed["max_seqlen"])
        pred_indices = packed["pred_indices"]  # [M_comp] indices into [0..N_tot)
        target_ids = packed["target_ids"]  # [M_comp]
        adv_tok = packed["adv_tok"]  # [M_comp] fp32
        samp_lp_tok = packed["samp_lp_tok"]  # [M_comp] fp32 or None
        seq_of_tok = packed["seq_of_tok"]  # [M_comp] int64
        seq_comp_lens = packed["seq_comp_lens"]  # [B] fp32
        comp_row_idx = packed["comp_row_idx"]  # [M_comp]
        comp_col_idx = packed["comp_col_idx"]  # [M_comp]
        bsz = int(completion_ids.shape[0])
        comp_width = int(completion_ids.shape[1])
        n_tot = int(flat_ids.shape[0])
        m_comp = int(pred_indices.shape[0])

        if max_seqlen > self._rope_cap:
            self._rope_cap = max(max_seqlen, self._rope_cap * 2)
            self._cos_table, self._sin_table = self._build_rope_table(self._rope_cap)

        cos = self._cos_table[flat_pos].unsqueeze(1)  # [N_tot, 1, Dh/2]
        sin = self._sin_table[flat_pos].unsqueeze(1)

        # 2. Single zero-padding varlen forward pass in torch.inference_mode()
        h = F.embedding(flat_ids, self.weights.embed_w)  # [N_tot, D]
        first_li = self._first_trainable_layer
        cap_h_in: list[torch.Tensor | None] = [None] * self.num_layers
        cap_o_heads: list[torch.Tensor | None] = [None] * self.num_layers
        cap_lse: list[torch.Tensor | None] = [None] * self.num_layers
        cap_x_mid: list[torch.Tensor | None] = [None] * self.num_layers
        cap_topk_ids: list[torch.Tensor | None] = [None] * self.num_layers
        cap_topk_wts: list[torch.Tensor | None] = [None] * self.num_layers

        for li, lb in enumerate(self.weights.layers):
            need_cache = li >= first_li
            if need_cache:
                cap_h_in[li] = h

            norm_attn = fused_rmsnorm(h, lb.in_norm_w, lb.in_norm_eps)
            q = F.linear(norm_attn, lb.q_w, lb.q_b).view(n_tot, self.h_q, self.head_dim)
            k = F.linear(norm_attn, lb.k_w, lb.k_b).view(n_tot, self.h_kv, self.head_dim)
            v = F.linear(norm_attn, lb.v_w, lb.v_b).view(n_tot, self.h_kv, self.head_dim)
            q = _apply_rope_varlen(q, cos, sin)
            k = _apply_rope_varlen(k, cos, sin)

            o_heads, lse = gptoss_sink_attn_varlen_fwd_lse(
                q, k, v, lb.sinks, cu_seqlens, max_seqlen, lb.scaling, sliding_window=lb.window
            )  # [N_tot, H_q, 64], [H_q, N_tot]
            if need_cache:
                cap_o_heads[li] = o_heads
                cap_lse[li] = lse

            o_proj_out = F.linear(o_heads.reshape(n_tot, self.h_q * self.head_dim), lb.o_w, lb.o_b)
            norm_mlp, x_mid = fused_add_rmsnorm(
                h, o_proj_out, lb.post_norm_w, lb.post_norm_eps, inplace_residual=False
            )
            if need_cache:
                cap_x_mid[li] = x_mid

            # MoE routing + grouped_mm forward
            router_logits = F.linear(
                norm_mlp, lb.router_w, lb.router_b if lb.router_b is None else lb.router_b.to(norm_mlp.dtype)
            )
            topk_vals, topk_ids = torch.topk(router_logits, k=self.top_k, dim=-1)
            topk_wts = F.softmax(topk_vals.float(), dim=-1)  # [N_tot, K] fp32
            if need_cache:
                cap_topk_ids[li] = topk_ids.to(torch.int16)
                cap_topk_wts[li] = topk_wts

            mlp_out = moe_grouped_forward(
                norm_mlp,
                topk_ids,
                topk_wts,
                lb.w_gate,
                lb.w_up,
                lb.w_down,
                lb.b_gate,
                lb.b_up,
                lb.b_down,
                self.num_experts,
                lb.alpha,
                lb.limit,
                ep_group=self.weights.ep_group if self.weights.ep_size > 1 else None,
                local_expert_start=self.weights.local_expert_start,
            )
            h = x_mid + mlp_out

        # 3. Final RMSNorm + Closed-Form 16k-Tiled 201k lm_head GRPO+IS Pullback
        h_pred = h.index_select(0, pred_indices).float()  # [M_comp, D]
        r_final = torch.rsqrt(h_pred.pow(2).mean(dim=-1, keepdim=True) + self.final_norm_eps)
        gamma_f = self.weights.final_norm_w.float()
        h_normed = (h_pred * r_final * gamma_f.unsqueeze(0)).to(self.dtype)  # [M_comp, D]

        inv_temp = 1.0 / max(float(temperature), 1e-6)
        cur_lp_tok, lse_vocab = _tiled_vocab_logprobs(
            h_normed, self.weights.lm_head_w, self.weights.lm_head_b, target_ids, inv_temp, self.vocab_tile
        )  # [M_comp] fp32, [M_comp] fp32

        # Compute exact detached vLLM importance sampling ratio matching OnlineLossForwardMixin
        if samp_lp_tok is not None:
            delta_lp = torch.nan_to_num(cur_lp_tok - samp_lp_tok, nan=0.0)
            if is_mode.startswith("sequence"):
                seq_delta = torch.zeros((bsz,), device=self.device, dtype=torch.float32)
                seq_delta.index_add_(0, seq_of_tok, delta_lp)
                raw_seq_ratio = torch.exp(seq_delta.clamp(-20.0, 20.0))
                w_is_seq = _clip_is_ratio(raw_seq_ratio, is_mode, is_clip_min, is_clip_max)
                w_is_tok = w_is_seq[seq_of_tok]
            else:
                raw_ratio = torch.exp(delta_lp.clamp(-20.0, 20.0))
                w_is_tok = _clip_is_ratio(raw_ratio, is_mode, is_clip_min, is_clip_max)
                w_is_seq = torch.ones((bsz,), device=self.device, dtype=torch.float32)
        else:
            w_is_tok = torch.ones((m_comp,), device=self.device, dtype=torch.float32)
            w_is_seq = torch.ones((bsz,), device=self.device, dtype=torch.float32)

        # Build per-token GRPO loss coefficient c_t so L = sum_t c_t * cur_lp_tok[t]
        world_size = dist.get_world_size() if (dist.is_available() and dist.is_initialized()) else 1
        if loss_type == "grpo":
            denom_tok = (bsz * seq_comp_lens.clamp_min(1.0))[seq_of_tok]
            coeff_tok = -(w_is_tok * adv_tok) / denom_tok
        else:
            if num_items_in_batch is not None:
                n_items = float(
                    num_items_in_batch.item() if isinstance(num_items_in_batch, torch.Tensor) else num_items_in_batch
                )
                denom = max(n_items / float(max(world_size, 1)), 1.0)
            else:
                denom = float(max(m_comp, 1))
            coeff_tok = -(w_is_tok * adv_tok) / denom

        # Scalar loss for logging (matches TRL's -mean(w_is * A) when ratio == 1.0)
        loss_scalar = (coeff_tok * 1.0).sum()  # since exp(lp - lp.detach()) == 1.0 at num_iterations == 1

        # Scale coefficient by 1 / grad_accum_steps for gradient accumulation parity
        grad_coeff_tok = coeff_tok / float(max(grad_accum_steps, 1))
        local_has_signal = int(bool(grad_coeff_tok.any()))
        if world_size > 1 and sync_grads:
            sig_t = torch.tensor([local_has_signal], device=self.device, dtype=torch.int32)
            dist.all_reduce(sig_t, op=dist.ReduceOp.MAX)
            has_grad_signal = bool(sig_t.item())
        else:
            has_grad_signal = bool(local_has_signal)

        if not has_grad_signal:
            cap_h_in.clear()
            cap_o_heads.clear()
            cap_lse.clear()
            cap_x_mid.clear()
            cap_topk_ids.clear()
            cap_topk_wts.clear()
            if not self._zero_state:
                with torch.inference_mode(False):
                    for p in self.model.parameters():
                        if p.requires_grad and p.grad is None:
                            p.grad = torch.zeros_like(p)
            logps_2d = torch.zeros((bsz, comp_width), device=self.device, dtype=torch.float32)
            ratio_2d = torch.ones((bsz, comp_width), device=self.device, dtype=torch.float32)
            logps_2d[comp_row_idx, comp_col_idx] = cur_lp_tok
            ratio_2d[comp_row_idx, comp_col_idx] = w_is_tok
            return {
                "loss": loss_scalar.detach(),
                "logps_2d": logps_2d,
                "ratio_2d": ratio_2d,
                "ratio_seq_2d": w_is_seq.unsqueeze(1),
            }

        if self._zero_state:
            self._begin_dirty_tracking_step()

        # Pass 2 over 16k vocab tiles: exact d_h_normed (+ dW_lm_head if trainable)
        d_h_normed, d_w_lm = _tiled_vocab_pullback(
            h_normed=h_normed,
            w_lm=self.weights.lm_head_w,
            b_lm=self.weights.lm_head_b,
            target_ids=target_ids,
            lse_vocab=lse_vocab,
            grad_coeff_tok=grad_coeff_tok,
            inv_temp=inv_temp,
            vocab_tile=self.vocab_tile,
            compute_dw=bool(self.weights.lm_head.weight.requires_grad),
        )  # [M_comp, D] fp32

        # Final RMSNorm VJP
        u_f = gamma_f.unsqueeze(0) * d_h_normed
        d_pre_final = r_final * (u_f - h_pred * (r_final * r_final) * (u_f * h_pred).mean(dim=-1, keepdim=True))
        d_h = torch.zeros((n_tot, self.hidden_size), device=self.device, dtype=torch.float32)
        d_h.index_copy_(0, pred_indices, d_pre_final)

        pending_comms: list[tuple[nn.Parameter, torch.Tensor, Any, bool, torch.Tensor | None]] = []
        if d_w_lm is not None and self.weights.lm_head.weight.requires_grad:
            self._dispatch_grad_sync(self.weights.lm_head.weight, d_w_lm, pending_comms, sync_grads)
        if self.weights.backbone.norm.weight.requires_grad:
            d_gamma_f = (d_h_normed * (h_pred * r_final)).sum(dim=0)
            self._dispatch_grad_sync(self.weights.backbone.norm.weight, d_gamma_f, pending_comms, sync_grads)

        # 4. Top-Down OV-GRPO Layerwise Pullback (layer 23 -> first_trainable_layer) + Overlapped Async DDP/FSDP2 Reduce
        lr_eff = float(lr_zero_state) / float(max(grad_accum_steps, 1))
        if self._zero_state and pending_comms:
            self._finalize_grad_syncs(pending_comms, lr_zero_state=lr_eff)
            pending_comms.clear()

        for li in range(self.num_layers - 1, first_li - 1, -1):
            lb = self.weights.layers[li]
            x_mid = cap_x_mid[li]
            topk_ids_i16 = cap_topk_ids[li]
            topk_wts = cap_topk_wts[li]
            cap_x_mid[li] = cap_topk_ids[li] = cap_topk_wts[li] = None
            assert x_mid is not None and topk_ids_i16 is not None and topk_wts is not None

            # --- MoE Block VJP (skips all dW on frozen experts!) ---
            experts_trainable = bool(
                (lb.w_gate_param is not None and lb.w_gate_param.requires_grad)
                or (lb.w_up_param is not None and lb.w_up_param.requires_grad)
                or (lb.w_down_param is not None and lb.w_down_param.requires_grad)
            )
            router_trainable = bool(lb.router_w_param.requires_grad)
            post_norm_trainable = bool(lb.post_norm_param.requires_grad)

            x_mid_f = x_mid.float()
            r_mlp = torch.rsqrt(x_mid_f.pow(2).mean(dim=-1, keepdim=True) + lb.post_norm_eps)
            norm_mlp = (x_mid_f * r_mlp * lb.post_norm_w.float().unsqueeze(0)).to(self.dtype)

            include_router_dx = bool(
                router_trainable or (self.top_k_qk_override is not None and self.top_k_qk_override < 0)
            )
            d_norm_mlp, moe_grads = _moe_grouped_vjp(
                norm_mlp=norm_mlp,
                d_out=d_h.to(self.dtype),
                topk_ids=topk_ids_i16.to(torch.long),
                topk_wts=topk_wts,
                w_gate=lb.w_gate,
                w_up=lb.w_up,
                w_down=lb.w_down,
                b_gate=lb.b_gate,
                b_up=lb.b_up,
                b_down=lb.b_down,
                num_experts=self.num_experts,
                alpha=lb.alpha,
                limit=lb.limit,
                compute_expert_dw=experts_trainable,
                compute_router_dw=router_trainable,
                include_router_dx=include_router_dx,
                router_w=lb.router_w if include_router_dx else None,
                router_b=lb.router_b if router_trainable else None,
                ep_group=self.weights.ep_group if self.weights.ep_size > 1 else None,
                local_expert_start=self.weights.local_expert_start,
            )

            if post_norm_trainable:
                d_gn_post = (d_norm_mlp.float() * (x_mid_f * r_mlp)).sum(dim=0)
                self._dispatch_grad_sync(lb.post_norm_param, d_gn_post, pending_comms, sync_grads)

            if experts_trainable:
                for p_ref, g_key in (
                    (lb.w_gate_param, "d_w_gate"),
                    (lb.w_up_param, "d_w_up"),
                    (lb.w_down_param, "d_w_down"),
                    (lb.b_gate_param, "d_b_gate"),
                    (lb.b_up_param, "d_b_up"),
                    (lb.b_down_param, "d_b_down"),
                ):
                    if p_ref is not None and p_ref.requires_grad and g_key in moe_grads:
                        self._dispatch_grad_sync(
                            p_ref, moe_grads[g_key], pending_comms, sync_grads, is_expert_param=True
                        )
            if router_trainable and "d_w_router" in moe_grads:
                self._dispatch_grad_sync(lb.router_w_param, moe_grads["d_w_router"], pending_comms, sync_grads)
                if lb.router_b_param is not None and lb.router_b_param.requires_grad and "d_b_router" in moe_grads:
                    self._dispatch_grad_sync(lb.router_b_param, moe_grads["d_b_router"], pending_comms, sync_grads)

            u_mlp = lb.post_norm_w.float().unsqueeze(0) * d_norm_mlp.float()
            d_x_mlp = r_mlp * (u_mlp - x_mid_f * (r_mlp * r_mlp) * (u_mlp * x_mid_f).mean(dim=-1, keepdim=True))
            d_mid = d_h + d_x_mlp  # [N_tot, D] fp32
            del x_mid, x_mid_f, norm_mlp, d_norm_mlp, d_x_mlp, moe_grads

            # --- Attention Block VJP (2-GEMM dV = P^T dO or exact QK via HALO_OV_GRPO_TOP_K_QK) ---
            h_in = cap_h_in[li]
            o_heads = cap_o_heads[li]
            lse = cap_lse[li]
            cap_h_in[li] = cap_o_heads[li] = cap_lse[li] = None
            assert h_in is not None and o_heads is not None and lse is not None

            h_in_f = h_in.float()
            r_attn = torch.rsqrt(h_in_f.pow(2).mean(dim=-1, keepdim=True) + lb.in_norm_eps)
            norm_attn = (h_in_f * r_attn * lb.in_norm_w.float().unsqueeze(0)).to(self.dtype)

            d_mid_bf16 = d_mid.to(self.dtype)
            o_flat = o_heads.reshape(n_tot, self.h_q * self.head_dim)
            self._dispatch_linear_grad(d_mid_bf16, o_flat, lb.o_w_param, lb.o_lora, pending_comms, sync_grads)
            if lb.o_b_param is not None and lb.o_b_param.requires_grad:
                self._dispatch_grad_sync(lb.o_b_param, d_mid.sum(dim=0), pending_comms, sync_grads)

            d_o_flat = d_mid_bf16 @ lb.o_w  # [N_tot, H_q*Dh]
            d_o_heads = d_o_flat.view(n_tot, self.h_q, self.head_dim)

            q_trainable = bool(
                lb.q_w_param.requires_grad
                or (lb.q_b_param is not None and lb.q_b_param.requires_grad)
                or (lb.q_lora is not None and (lb.q_lora[0].requires_grad or lb.q_lora[1].requires_grad))
            )
            k_trainable = bool(
                lb.k_w_param.requires_grad
                or (lb.k_b_param is not None and lb.k_b_param.requires_grad)
                or (lb.k_lora is not None and (lb.k_lora[0].requires_grad or lb.k_lora[1].requires_grad))
            )
            use_qk = self._should_use_qk_layer(li, q_trainable or k_trainable)

            q = _apply_rope_varlen(F.linear(norm_attn, lb.q_w, lb.q_b).view(n_tot, self.h_q, self.head_dim), cos, sin)
            k = _apply_rope_varlen(F.linear(norm_attn, lb.k_w, lb.k_b).view(n_tot, self.h_kv, self.head_dim), cos, sin)

            if not use_qk:
                # Pure 2-GEMM dV = P^T dO linear OV value transport!
                d_v_heads = gptoss_sink_attn_varlen_dv_bwd(
                    q, k, d_o_heads, lse, cu_seqlens, max_seqlen, lb.scaling, sliding_window=lb.window
                )  # [N_tot, H_kv, 64]
                d_v_flat = d_v_heads.reshape(n_tot, self.h_kv * self.head_dim)

                self._dispatch_linear_grad(d_v_flat, norm_attn, lb.v_w_param, lb.v_lora, pending_comms, sync_grads)
                if lb.v_b_param is not None and lb.v_b_param.requires_grad:
                    self._dispatch_grad_sync(lb.v_b_param, d_v_flat.float().sum(dim=0), pending_comms, sync_grads)

                need_d_prev = (
                    (li > first_li)
                    or lb.in_norm_param.requires_grad
                    or self.weights.backbone.embed_tokens.weight.requires_grad
                )
                if need_d_prev:
                    d_norm_attn = d_v_flat @ lb.v_w  # [N_tot, D]
                    if lb.in_norm_param.requires_grad:
                        d_gn_in = (d_norm_attn.float() * (h_in_f * r_attn)).sum(dim=0)
                        self._dispatch_grad_sync(lb.in_norm_param, d_gn_in, pending_comms, sync_grads)
                    u_a = lb.in_norm_w.float().unsqueeze(0) * d_norm_attn.float()
                    d_x_attn = r_attn * (u_a - h_in_f * (r_attn * r_attn) * (u_a * h_in_f).mean(dim=-1, keepdim=True))
                    d_h = d_mid + d_x_attn
            else:
                v = F.linear(norm_attn, lb.v_w, lb.v_b).view(n_tot, self.h_kv, self.head_dim)
                d_q_rot, d_k_rot, d_v_heads = gptoss_sink_attn_varlen_dqdkdv_bwd(
                    q, k, v, o_heads, d_o_heads, lse, cu_seqlens, max_seqlen, lb.scaling, sliding_window=lb.window
                )
                d_q_flat = _apply_rope_varlen_inv(d_q_rot, cos, sin).reshape(n_tot, self.h_q * self.head_dim)
                d_k_flat = _apply_rope_varlen_inv(d_k_rot, cos, sin).reshape(n_tot, self.h_kv * self.head_dim)
                d_v_flat = d_v_heads.reshape(n_tot, self.h_kv * self.head_dim)

                self._dispatch_linear_grad(d_q_flat, norm_attn, lb.q_w_param, lb.q_lora, pending_comms, sync_grads)
                if lb.q_b_param is not None and lb.q_b_param.requires_grad:
                    self._dispatch_grad_sync(lb.q_b_param, d_q_flat.float().sum(dim=0), pending_comms, sync_grads)
                self._dispatch_linear_grad(d_k_flat, norm_attn, lb.k_w_param, lb.k_lora, pending_comms, sync_grads)
                if lb.k_b_param is not None and lb.k_b_param.requires_grad:
                    self._dispatch_grad_sync(lb.k_b_param, d_k_flat.float().sum(dim=0), pending_comms, sync_grads)
                self._dispatch_linear_grad(d_v_flat, norm_attn, lb.v_w_param, lb.v_lora, pending_comms, sync_grads)
                if lb.v_b_param is not None and lb.v_b_param.requires_grad:
                    self._dispatch_grad_sync(lb.v_b_param, d_v_flat.float().sum(dim=0), pending_comms, sync_grads)

                need_d_prev = (
                    (li > first_li)
                    or lb.in_norm_param.requires_grad
                    or self.weights.backbone.embed_tokens.weight.requires_grad
                )
                if need_d_prev:
                    d_norm_attn = (d_q_flat @ lb.q_w) + (d_k_flat @ lb.k_w) + (d_v_flat @ lb.v_w)
                    if lb.in_norm_param.requires_grad:
                        d_gn_in = (d_norm_attn.float() * (h_in_f * r_attn)).sum(dim=0)
                        self._dispatch_grad_sync(lb.in_norm_param, d_gn_in, pending_comms, sync_grads)
                    u_a = lb.in_norm_w.float().unsqueeze(0) * d_norm_attn.float()
                    d_x_attn = r_attn * (u_a - h_in_f * (r_attn * r_attn) * (u_a * h_in_f).mean(dim=-1, keepdim=True))
                    d_h = d_mid + d_x_attn

            del h_in, h_in_f, o_heads, lse, norm_attn, d_mid
            # Under zero-state Full-FT, flush each layer immediately so peak grad VRAM stays ~1.7 GiB instead of 40 GiB.
            if self._zero_state and pending_comms:
                self._finalize_grad_syncs(pending_comms, lr_zero_state=lr_eff)
                pending_comms.clear()

        # Optional embedding gradient if embed_tokens is trainable
        if first_li == 0 and self.weights.backbone.embed_tokens.weight.requires_grad:
            d_emb = torch.zeros(self.weights.embed_w.shape, device=self.device, dtype=torch.float32)
            d_emb.index_add_(0, flat_ids, d_h)
            self._dispatch_grad_sync(self.weights.backbone.embed_tokens.weight, d_emb, pending_comms, sync_grads)

        # 5. Finalize overlapped async DDP / FSDP2 gradient reductions and commit to param.grad (or stateless SR)
        self._finalize_grad_syncs(pending_comms, lr_zero_state=lr_eff)
        if self._zero_state:
            self._commit_dirty_tracking_step()

        # Build 2D [B, C] logps and IS ratio for TRL metric logging
        logps_2d = torch.zeros((bsz, comp_width), device=self.device, dtype=torch.float32)
        ratio_2d = torch.ones((bsz, comp_width), device=self.device, dtype=torch.float32)
        logps_2d[comp_row_idx, comp_col_idx] = cur_lp_tok
        ratio_2d[comp_row_idx, comp_col_idx] = w_is_tok

        return {
            "loss": loss_scalar.detach(),
            "logps_2d": logps_2d,
            "ratio_2d": ratio_2d,
            "ratio_seq_2d": w_is_seq.unsqueeze(1),
        }

    # --- internal ---

    def _resolve_zero_state(self) -> bool:
        if ov_grpo_zero_state():
            return True
        if not torch.cuda.is_available():
            return False
        has_fullft_experts = any(
            lb.w_gate_param is not None and lb.w_gate_param.requires_grad and not hasattr(lb.w_gate_param, "to_local")
            for lb in self.weights.layers
        )
        if not has_fullft_experts:
            return False
        return should_enable_universal_zero_state(self.model)

    def _find_first_trainable_layer(self) -> int:
        if self.weights.backbone.embed_tokens.weight.requires_grad:
            return 0
        for li, layer in enumerate(self.weights.backbone.layers):
            if any(p.requires_grad for p in layer.parameters()):
                return li
        return self.num_layers

    def _should_use_qk_layer(self, li: int, qk_trainable: bool) -> bool:
        if qk_trainable:
            return True
        dial = self.top_k_qk_override
        if dial is None or dial == 0:
            return False
        if dial < 0:
            return True
        return li >= (self.num_layers - dial)

    def _build_rope_table(self, cap: int) -> tuple[torch.Tensor, torch.Tensor]:
        pos = torch.arange(cap, device=self.device, dtype=torch.long).unsqueeze(0)
        dummy = torch.zeros((1, cap, self.hidden_size), device=self.device, dtype=self.dtype)
        with torch.inference_mode():
            cos, sin = self.weights.backbone.rotary_emb(dummy, pos)
        return cos[0].float().contiguous(), sin[0].float().contiguous()

    def _dispatch_linear_grad(
        self,
        d_out_2d: torch.Tensor,  # [N, out_features] bf16
        x_2d: torch.Tensor,  # [N, in_features] bf16
        w_param: nn.Parameter,
        lora: tuple[nn.Parameter, nn.Parameter, float] | None,
        pending: list[tuple[nn.Parameter, torch.Tensor, Any, bool, torch.Tensor | None]],
        sync_grads: bool,
    ) -> None:
        if w_param.requires_grad:
            self._dispatch_grad_sync(w_param, (d_out_2d.T @ x_2d).float(), pending, sync_grads)
        if lora is not None:
            la, lb, sc = lora
            if lb.requires_grad:
                a_t = la.detach().full_tensor() if isinstance(la, DTensor) else la.data
                x_a = x_2d @ a_t.to(x_2d.dtype).T  # [N, r]
                d_b = (d_out_2d.T @ x_a).float() * sc  # [out, r]
                self._dispatch_grad_sync(lb, d_b, pending, sync_grads)
            if la.requires_grad:
                b_t = lb.detach().full_tensor() if isinstance(lb, DTensor) else lb.data
                d_b_in = d_out_2d @ b_t.to(d_out_2d.dtype)  # [N, r]
                d_a = (d_b_in.T @ x_2d).float() * sc  # [r, in]
                self._dispatch_grad_sync(la, d_a, pending, sync_grads)

    def _dispatch_grad_sync(
        self,
        param: nn.Parameter,
        grad_full: torch.Tensor,
        pending: list[tuple[nn.Parameter, torch.Tensor, Any, bool, torch.Tensor | None]],
        sync_grads: bool,
        *,
        is_expert_param: bool = False,
    ) -> None:
        """Fire async DDP all_reduce or FSDP2 reduce_scatter_tensor immediately so comm overlaps with lower layers."""
        is_dt = isinstance(param.data, DTensor) or isinstance(param, DTensor)
        grad_cast = grad_full.to(param.dtype).contiguous()
        dist_active = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1

        # Under EP>=2, local expert shards belong to distinct experts per EP rank: never all_reduce across EP ranks.
        if is_expert_param and self.weights.ep_size > 1 and not is_dt:
            # In zero-state mode there is no Halo _run_deferred_grad_sweep, so divide by ep_size here;
            # under a real optimizer, Halo's deferred EP grad sweep performs the single 1/ep_size divide.
            if self._zero_state:
                grad_cast.div_(float(self.weights.ep_size))
            pending.append((param, grad_cast, None, False, None))
            return

        if is_dt:
            local_p = param.to_local()
            placements = getattr(param, "placements", ())
            is_shard0 = bool(placements and getattr(placements[0], "is_shard", lambda *_: False)(0))
            if dist_active and sync_grads:
                pg = param.device_mesh.get_group(0)
                if is_shard0 and local_p.shape[0] * dist.get_world_size(pg) == grad_cast.shape[0]:
                    out_local = torch.empty_like(local_p)
                    work = dist.reduce_scatter_tensor(
                        out_local, grad_cast, op=dist.ReduceOp.AVG, group=pg, async_op=True
                    )
                    # Keep grad_cast alive in pending until work.wait() finishes!
                    pending.append((param, out_local, work, True, grad_cast))
                else:
                    work = dist.all_reduce(grad_cast, op=dist.ReduceOp.AVG, group=pg, async_op=True)
                    pending.append((param, grad_cast, work, True, None))
            else:
                if is_shard0:
                    rank = dist.get_rank() if dist_active else 0
                    chunk_size = local_p.shape[0]
                    local_slice = grad_cast[rank * chunk_size : (rank + 1) * chunk_size].contiguous()
                    pending.append((param, local_slice, None, True, None))
                else:
                    pending.append((param, grad_cast, None, True, None))
            return

        if dist_active and sync_grads:
            work = dist.all_reduce(grad_cast, op=dist.ReduceOp.AVG, async_op=True)
            pending.append((param, grad_cast, work, False, None))
        else:
            pending.append((param, grad_cast, None, False, None))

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
        with torch.inference_mode(False):
            for slot, p in self._dirty_slots.values():
                if flags_cpu[slot] != 0:
                    torch.autograd.graph.increment_version(p)
        for ep_layer, step_buf in self._ep_layer_bufs:
            accum = getattr(ep_layer, "_halo_local_expert_dirty", None)
            if accum is not None:
                accum.bitwise_or_(step_buf)

    def _finalize_grad_syncs(
        self,
        pending: list[tuple[nn.Parameter, torch.Tensor, Any, bool, torch.Tensor | None]],
        *,
        lr_zero_state: float,
    ) -> None:
        seed_base = 42 + self._step_counter * 104729
        lr_eff = float(lr_zero_state)
        for idx, (param, local_grad, work, is_dt, _keepalive) in enumerate(pending):
            if work is not None:
                work.wait()
            if self._zero_state:
                flag_out, exp_out = self._dirty_views_for_param(param)
                target_data = param.to_local() if is_dt else param.data
                stochastic_rms_step_bf16_(
                    target_data,
                    local_grad,
                    lr_eff,
                    seed_base + idx * 97 + (id(param) & 0xFFFF),
                    changed_flag_out=flag_out,
                    per_expert_changed_out=exp_out,
                )
                continue
            with torch.inference_mode(False):
                normal_grad = local_grad.clone() if local_grad.is_inference() else local_grad
                if is_dt:
                    dt_grad = DTensor.from_local(normal_grad, param.device_mesh, param.placements, run_check=False)
                    if param.grad is None:
                        param.grad = dt_grad
                    else:
                        param.grad.to_local().add_(normal_grad)
                else:
                    if param.grad is None:
                        param.grad = normal_grad
                    else:
                        param.grad.add_(normal_grad)


# --- internal ---


def _param_version_pair(param: nn.Parameter) -> tuple[int, int]:
    local = param.to_local() if hasattr(param, "to_local") else param
    return (int(param._version), int(local._version))


def _apply_rope_varlen(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Apply GptOss split-halves RoPE on varlen ``[N_tot, H, Dh]`` with ``cos, sin`` ``[N_tot, 1, Dh/2 or Dh]``."""
    half = x.shape[-1] // 2
    xf = x.float()
    if cos.shape[-1] == half:
        x1, x2 = xf[..., :half], xf[..., half:]
        return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), dim=-1).to(x.dtype)
    x1, x2 = xf[..., :half], xf[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return (xf * cos + rot * sin).to(x.dtype)


def _apply_rope_varlen_inv(dx: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """Inverse GptOss split-halves RoPE (transpose of rotation = negate ``sin``)."""
    return _apply_rope_varlen(dx, cos, -sin)


def _pack_varlen_batch(
    *,
    prompt_ids: torch.Tensor,
    prompt_mask: torch.Tensor,
    completion_ids: torch.Tensor,
    completion_mask: torch.Tensor,
    advantages: torch.Tensor,
    sampling_logps: torch.Tensor | None,
) -> dict[str, Any] | None:
    """Strip all left/right padding into contiguous flat varlen sequences ``[N_tot]``."""
    device = prompt_ids.device
    bsz, p_width = prompt_ids.shape
    adv_per_row = advantages.float() if advantages.ndim == 1 else advantages.float()

    flat_ids_list: list[torch.Tensor] = []
    flat_pos_list: list[torch.Tensor] = []
    cu_list: list[int] = [0]
    pred_idx_list: list[torch.Tensor] = []
    tgt_list: list[torch.Tensor] = []
    adv_list: list[torch.Tensor] = []
    samp_list: list[torch.Tensor] = []
    seq_of_tok_list: list[torch.Tensor] = []
    row_idx_list: list[torch.Tensor] = []
    col_idx_list: list[torch.Tensor] = []
    seq_comp_lens = torch.zeros((bsz,), device=device, dtype=torch.float32)

    cursor = 0
    max_seqlen = 0
    for b in range(bsz):
        p_valid = prompt_mask[b].bool()
        c_valid = completion_mask[b].bool()
        p_toks = prompt_ids[b][p_valid]
        c_cols = c_valid.nonzero(as_tuple=False).squeeze(-1)
        c_toks = completion_ids[b][c_cols]
        p_len = int(p_toks.numel())
        c_len = int(c_toks.numel())
        if p_len == 0 or c_len == 0:
            cu_list.append(cursor)
            continue
        seq = torch.cat([p_toks, c_toks], dim=0)
        s_len = p_len + c_len
        flat_ids_list.append(seq)
        flat_pos_list.append(torch.arange(s_len, device=device, dtype=torch.long))

        # Token c_toks[j] (at sequence position p_len + j) is predicted from hidden state at position p_len - 1 + j
        pred_pos = torch.arange(cursor + p_len - 1, cursor + p_len - 1 + c_len, device=device, dtype=torch.long)
        pred_idx_list.append(pred_pos)
        tgt_list.append(c_toks)
        if adv_per_row.ndim == 1:
            adv_list.append(adv_per_row[b].expand(c_len))
        else:
            adv_list.append(adv_per_row[b][c_cols])
        if sampling_logps is not None:
            samp_list.append(sampling_logps[b][c_cols].float())
        seq_of_tok_list.append(torch.full((c_len,), b, device=device, dtype=torch.long))
        row_idx_list.append(torch.full((c_len,), b, device=device, dtype=torch.long))
        col_idx_list.append(c_cols)
        seq_comp_lens[b] = float(c_len)

        cursor += s_len
        cu_list.append(cursor)
        if s_len > max_seqlen:
            max_seqlen = s_len

    if cursor == 0 or not pred_idx_list:
        return None

    return {
        "flat_ids": torch.cat(flat_ids_list, dim=0),
        "flat_pos": torch.cat(flat_pos_list, dim=0),
        "cu_seqlens": torch.tensor(cu_list, device=device, dtype=torch.int32),
        "max_seqlen": max_seqlen,
        "pred_indices": torch.cat(pred_idx_list, dim=0),
        "target_ids": torch.cat(tgt_list, dim=0),
        "adv_tok": torch.cat(adv_list, dim=0),
        "samp_lp_tok": torch.cat(samp_list, dim=0) if sampling_logps is not None else None,
        "seq_of_tok": torch.cat(seq_of_tok_list, dim=0),
        "seq_comp_lens": seq_comp_lens,
        "comp_row_idx": torch.cat(row_idx_list, dim=0),
        "comp_col_idx": torch.cat(col_idx_list, dim=0),
    }


def _tiled_vocab_logprobs(
    h_normed: torch.Tensor,  # [M, D] bf16
    w_lm: torch.Tensor,  # [V, D] bf16
    b_lm: torch.Tensor | None,
    target_ids: torch.Tensor,  # [M] int64
    inv_temp: float,
    vocab_tile: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pass 1 over ``16k`` vocab tiles: exact ``per_token_logps`` + ``lse`` without allocating ``[M, V]``."""
    m_comp = h_normed.shape[0]
    vocab_size = w_lm.shape[0]
    device = h_normed.device

    m_run = torch.full((m_comp,), -float("inf"), device=device, dtype=torch.float32)
    s_run = torch.zeros((m_comp,), device=device, dtype=torch.float32)
    tgt_logit = torch.zeros((m_comp,), device=device, dtype=torch.float32)

    for rs in range(0, vocab_size, vocab_tile):
        re = min(vocab_size, rs + vocab_tile)
        w_t = w_lm[rs:re]
        b_t = b_lm[rs:re] if b_lm is not None else None
        logits_t = F.linear(h_normed, w_t, b_t).float()
        if inv_temp != 1.0:
            logits_t.mul_(inv_temp)

        tile_max = logits_t.amax(dim=-1)
        new_m = torch.maximum(m_run, tile_max)
        s_run = s_run * torch.exp(m_run - new_m) + torch.exp(logits_t - new_m.unsqueeze(-1)).sum(dim=-1)
        m_run = new_m

        in_tile = (target_ids >= rs) & (target_ids < re)
        if bool(in_tile.any().item()):
            rows = in_tile.nonzero(as_tuple=False).squeeze(-1)
            cols = target_ids[rows] - rs
            tgt_logit[rows] = logits_t[rows, cols]

    lse = m_run + torch.log(s_run.clamp_min(1e-30))
    return tgt_logit - lse, lse


def _tiled_vocab_pullback(
    *,
    h_normed: torch.Tensor,  # [M, D] bf16
    w_lm: torch.Tensor,  # [V, D] bf16
    b_lm: torch.Tensor | None,
    target_ids: torch.Tensor,  # [M] int64
    lse_vocab: torch.Tensor,  # [M] fp32
    grad_coeff_tok: torch.Tensor,  # [M] fp32 (dL / d logp)
    inv_temp: float,
    vocab_tile: int,
    compute_dw: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Pass 2 over ``16k`` vocab tiles: exact closed-form ``dL / dh_normed`` (+ optional ``dW_lm``)."""
    m_comp, d_model = h_normed.shape
    vocab_size = w_lm.shape[0]
    device = h_normed.device

    d_h_normed = torch.zeros((m_comp, d_model), device=device, dtype=torch.float32)
    d_w_lm = torch.zeros((vocab_size, d_model), device=device, dtype=torch.float32) if compute_dw else None
    scale_tok = grad_coeff_tok * inv_temp  # [M] fp32

    for rs in range(0, vocab_size, vocab_tile):
        re = min(vocab_size, rs + vocab_tile)
        w_t = w_lm[rs:re]
        b_t = b_lm[rs:re] if b_lm is not None else None
        logits_t = F.linear(h_normed, w_t, b_t).float()
        if inv_temp != 1.0:
            logits_t.mul_(inv_temp)

        p_t = torch.exp(logits_t - lse_vocab.unsqueeze(-1))
        d_z = (-scale_tok).unsqueeze(-1) * p_t  # [M, tile] fp32

        in_tile = (target_ids >= rs) & (target_ids < re)
        if bool(in_tile.any().item()):
            rows = in_tile.nonzero(as_tuple=False).squeeze(-1)
            cols = target_ids[rows] - rs
            d_z[rows, cols] += scale_tok[rows]

        d_h_normed.add_((d_z.to(w_t.dtype) @ w_t).float())
        if d_w_lm is not None:
            d_w_lm[rs:re].copy_((d_z.to(h_normed.dtype).T @ h_normed).float())

    return d_h_normed, d_w_lm


def _clip_is_ratio(
    ratio: torch.Tensor,
    mode: str,
    clip_min: float | None,
    clip_max: float | None,
) -> torch.Tensor:
    if mode.endswith("truncate"):
        return torch.clamp(ratio, min=clip_min, max=clip_max)
    if mode.endswith("mask"):
        lo = -math.inf if clip_min is None else clip_min
        hi = math.inf if clip_max is None else clip_max
        return ratio.masked_fill((ratio < lo) | (ratio > hi), 0.0)
    return torch.clamp(ratio, min=clip_min, max=clip_max)


def moe_grouped_forward(
    x: torch.Tensor,  # [N, D] bf16
    topk_ids: torch.Tensor,  # [N, K]
    topk_wts: torch.Tensor,  # [N, K] fp32
    w_gate: torch.Tensor,  # [E_local, D, I]
    w_up: torch.Tensor,  # [E_local, D, I]
    w_down: torch.Tensor,  # [E_local, I, D]
    b_gate: torch.Tensor | None,
    b_up: torch.Tensor | None,
    b_down: torch.Tensor | None,
    num_experts: int,
    alpha: float,
    limit: float,
    *,
    ep_group: Any = None,
    local_expert_start: int = 0,
    replicated_input: bool = False,
) -> torch.Tensor:
    n_tok, k_top = topk_ids.shape
    d_dim = x.shape[1]
    local_e = int(w_gate.shape[0])
    flat_e = topk_ids.reshape(-1)
    if ep_group is not None and replicated_input:
        local_end = local_expert_start + local_e
        in_local = (flat_e >= local_expert_start) & (flat_e < local_end)
        local_pos = in_local.nonzero(as_tuple=False).squeeze(-1)
        out_f32 = torch.zeros((n_tok, d_dim), device=x.device, dtype=torch.float32)
        if local_pos.numel() > 0:
            loc_e = flat_e.index_select(0, local_pos) - local_expert_start
            order = torch.argsort(loc_e, stable=True)
            pos_ord = local_pos.index_select(0, order)
            tok_idx = pos_ord // k_top
            slot_idx = pos_ord % k_top
            sorted_e = loc_e.index_select(0, order)
            offs = torch.bincount(loc_e, minlength=local_e).cumsum(dim=0).to(torch.int32)
            x_perm = x.index_select(0, tok_idx).contiguous()
            wg_c = w_gate if w_gate.is_contiguous() else w_gate.contiguous()
            wu_c = w_up if w_up.is_contiguous() else w_up.contiguous()
            wd_c = w_down if w_down.is_contiguous() else w_down.contiguous()
            gate = fast_grouped_mm(x_perm, wg_c, offs=offs)
            up = fast_grouped_mm(x_perm, wu_c, offs=offs)
            if b_gate is not None:
                gate = gate + b_gate.index_select(0, sorted_e)
            if b_up is not None:
                up = up + b_up.index_select(0, sorted_e)
            g_f = gate.float().clamp(max=limit)
            u_f = up.float().clamp(min=-limit, max=limit)
            act = ((u_f + 1.0) * (g_f * torch.sigmoid(g_f * alpha))).to(x.dtype)
            down = fast_grouped_mm(act, wd_c, offs=offs)
            if b_down is not None:
                down = down + b_down.index_select(0, sorted_e)
            wts_perm = topk_wts[tok_idx, slot_idx].unsqueeze(-1)
            out_f32.index_add_(0, tok_idx, down.float() * wts_perm)
        dist.all_reduce(out_f32, group=ep_group)
        return out_f32.to(x.dtype)

    if ep_group is not None:
        ep_size = dist.get_world_size(ep_group)
        order = torch.argsort(flat_e, stable=True)
        tok_idx = order // k_top
        slot_idx = order % k_top
        sorted_e = flat_e.index_select(0, order)
        send_splits_t = torch.bincount(sorted_e // local_e, minlength=ep_size).to(torch.int64)
        recv_splits_t = torch.empty_like(send_splits_t)
        dist.all_to_all_single(recv_splits_t, send_splits_t, group=ep_group)
        send_splits = send_splits_t.tolist()
        recv_splits = recv_splits_t.tolist()
        total_recv = int(sum(recv_splits))

        send_x = x.index_select(0, tok_idx).contiguous()
        send_loc_e = (sorted_e % local_e).to(torch.int64).contiguous()
        recv_x = torch.empty((total_recv, d_dim), device=x.device, dtype=x.dtype)
        recv_loc_e = torch.empty((total_recv,), device=x.device, dtype=torch.int64)
        dist.all_to_all_single(
            recv_x, send_x, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group
        )
        dist.all_to_all_single(
            recv_loc_e, send_loc_e, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group
        )

        recv_y = torch.zeros((total_recv, d_dim), device=x.device, dtype=x.dtype)
        if total_recv > 0:
            r_ord = torch.argsort(recv_loc_e, stable=True)
            r_e = recv_loc_e.index_select(0, r_ord)
            r_x = recv_x.index_select(0, r_ord).contiguous()
            offs = torch.bincount(r_e, minlength=local_e).cumsum(dim=0).to(torch.int32)
            wg_c = w_gate if w_gate.is_contiguous() else w_gate.contiguous()
            wu_c = w_up if w_up.is_contiguous() else w_up.contiguous()
            wd_c = w_down if w_down.is_contiguous() else w_down.contiguous()
            gate = fast_grouped_mm(r_x, wg_c, offs=offs)
            up = fast_grouped_mm(r_x, wu_c, offs=offs)
            if b_gate is not None:
                gate = gate + b_gate.index_select(0, r_e)
            if b_up is not None:
                up = up + b_up.index_select(0, r_e)
            g_f = gate.float().clamp(max=limit)
            u_f = up.float().clamp(min=-limit, max=limit)
            act = ((u_f + 1.0) * (g_f * torch.sigmoid(g_f * alpha))).to(x.dtype)
            down = fast_grouped_mm(act, wd_c, offs=offs)
            if b_down is not None:
                down = down + b_down.index_select(0, r_e)
            recv_y[r_ord] = down

        send_y = torch.empty_like(send_x)
        dist.all_to_all_single(
            send_y, recv_y, output_split_sizes=send_splits, input_split_sizes=recv_splits, group=ep_group
        )
        out_f32 = torch.zeros((n_tok, d_dim), device=x.device, dtype=torch.float32)
        wts_perm = topk_wts[tok_idx, slot_idx].unsqueeze(-1)
        out_f32.index_add_(0, tok_idx, send_y.float() * wts_perm)
        return out_f32.to(x.dtype)

    order = torch.argsort(flat_e, stable=True)
    tok_idx = order // k_top
    slot_idx = order % k_top
    sorted_e = flat_e.index_select(0, order)
    offs = torch.bincount(flat_e, minlength=num_experts).cumsum(dim=0).to(torch.int32)

    x_perm = x.index_select(0, tok_idx).contiguous()
    wg_c = w_gate if w_gate.is_contiguous() else w_gate.contiguous()
    wu_c = w_up if w_up.is_contiguous() else w_up.contiguous()
    wd_c = w_down if w_down.is_contiguous() else w_down.contiguous()

    gate = fast_grouped_mm(x_perm, wg_c, offs=offs)
    up = fast_grouped_mm(x_perm, wu_c, offs=offs)
    if b_gate is not None:
        gate = gate + b_gate.index_select(0, sorted_e)
    if b_up is not None:
        up = up + b_up.index_select(0, sorted_e)

    g_f = gate.float().clamp(max=limit)
    u_f = up.float().clamp(min=-limit, max=limit)
    act = ((u_f + 1.0) * (g_f * torch.sigmoid(g_f * alpha))).to(x.dtype)

    down = fast_grouped_mm(act, wd_c, offs=offs)
    if b_down is not None:
        down = down + b_down.index_select(0, sorted_e)

    wts_perm = topk_wts[tok_idx, slot_idx].unsqueeze(-1)
    out_f32 = torch.zeros((n_tok, d_dim), device=x.device, dtype=torch.float32)
    out_f32.index_add_(0, tok_idx, down.float() * wts_perm)
    return out_f32.to(x.dtype)


def _moe_grouped_vjp(
    *,
    norm_mlp: torch.Tensor,  # [N, D] bf16
    d_out: torch.Tensor,  # [N, D] bf16
    topk_ids: torch.Tensor,  # [N, K]
    topk_wts: torch.Tensor,  # [N, K] fp32
    w_gate: torch.Tensor,  # [E, D, I]
    w_up: torch.Tensor,  # [E, D, I]
    w_down: torch.Tensor,  # [E, I, D]
    b_gate: torch.Tensor | None,
    b_up: torch.Tensor | None,
    b_down: torch.Tensor | None,
    num_experts: int,
    alpha: float,
    limit: float,
    compute_expert_dw: bool,
    compute_router_dw: bool,
    include_router_dx: bool,
    router_w: torch.Tensor | None,
    router_b: torch.Tensor | None,
    ep_group: Any = None,
    local_expert_start: int = 0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """MoE VJP in ``torch.inference_mode()``: skips ALL expert ``dW`` GEMMs when experts are frozen."""
    del local_expert_start
    n_tok, k_top = topk_ids.shape
    d_dim = norm_mlp.shape[1]
    local_e = int(w_gate.shape[0])
    inter_dim = int(w_gate.shape[2])
    flat_e = topk_ids.reshape(-1)
    wg_c = w_gate if w_gate.is_contiguous() else w_gate.contiguous()
    wu_c = w_up if w_up.is_contiguous() else w_up.contiguous()
    wd_c = w_down if w_down.is_contiguous() else w_down.contiguous()
    grads: dict[str, torch.Tensor] = {}

    if ep_group is not None:
        ep_size = dist.get_world_size(ep_group)
        order = torch.argsort(flat_e, stable=True)
        tok_idx = order // k_top
        slot_idx = order % k_top
        sorted_e = flat_e.index_select(0, order)
        send_splits_t = torch.bincount(sorted_e // local_e, minlength=ep_size).to(torch.int64)
        recv_splits_t = torch.empty_like(send_splits_t)
        dist.all_to_all_single(recv_splits_t, send_splits_t, group=ep_group)
        send_splits = send_splits_t.tolist()
        recv_splits = recv_splits_t.tolist()
        total_recv = int(sum(recv_splits))

        send_x = norm_mlp.index_select(0, tok_idx).contiguous()
        send_loc_e = (sorted_e % local_e).to(torch.int64).contiguous()
        wts_perm = topk_wts[tok_idx, slot_idx].unsqueeze(-1)
        d_out_perm = d_out.index_select(0, tok_idx)
        send_d_down = (d_out_perm.float() * wts_perm).to(norm_mlp.dtype).contiguous()
        need_router = bool((compute_router_dw or include_router_dx) and router_w is not None)
        send_d_out = d_out_perm.contiguous() if need_router else None

        recv_x = torch.empty((total_recv, d_dim), device=norm_mlp.device, dtype=norm_mlp.dtype)
        recv_loc_e = torch.empty((total_recv,), device=norm_mlp.device, dtype=torch.int64)
        recv_d_down = torch.empty((total_recv, d_dim), device=norm_mlp.device, dtype=norm_mlp.dtype)
        dist.all_to_all_single(
            recv_x, send_x, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group
        )
        dist.all_to_all_single(
            recv_loc_e, send_loc_e, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group
        )
        dist.all_to_all_single(
            recv_d_down, send_d_down, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group
        )
        recv_d_out = (
            torch.empty((total_recv, d_dim), device=norm_mlp.device, dtype=norm_mlp.dtype) if need_router else None
        )
        if need_router and send_d_out is not None and recv_d_out is not None:
            dist.all_to_all_single(
                recv_d_out, send_d_out, output_split_sizes=recv_splits, input_split_sizes=send_splits, group=ep_group
            )

        recv_dx = torch.zeros((total_recv, d_dim), device=norm_mlp.device, dtype=torch.float32)
        recv_dw_slot = torch.zeros((total_recv,), device=norm_mlp.device, dtype=torch.float32) if need_router else None
        if total_recv > 0:
            r_ord = torch.argsort(recv_loc_e, stable=True)
            r_e = recv_loc_e.index_select(0, r_ord)
            r_x = recv_x.index_select(0, r_ord).contiguous()
            r_dd = recv_d_down.index_select(0, r_ord).contiguous()
            offs = torch.bincount(r_e, minlength=local_e).cumsum(dim=0).to(torch.int32)

            gate_raw = fast_grouped_mm(r_x, wg_c, offs=offs)
            up_raw = fast_grouped_mm(r_x, wu_c, offs=offs)
            if b_gate is not None:
                gate_raw = gate_raw + b_gate.index_select(0, r_e)
            if b_up is not None:
                up_raw = up_raw + b_up.index_select(0, r_e)
            gf = gate_raw.float()
            uf = up_raw.float()
            g_c = gf.clamp(max=limit)
            u_c = uf.clamp(min=-limit, max=limit)
            sig = torch.sigmoid(g_c * alpha)
            glu = g_c * sig
            act = ((u_c + 1.0) * glu).to(norm_mlp.dtype)

            if need_router and recv_d_out is not None and recv_dw_slot is not None:
                down_recomp = fast_grouped_mm(act, wd_c, offs=offs)
                if b_down is not None:
                    down_recomp = down_recomp + b_down.index_select(0, r_e)
                r_do = recv_d_out.index_select(0, r_ord)
                recv_dw_slot[r_ord] = (r_do.float() * down_recomp.float()).sum(dim=-1)

            d_act = fast_grouped_mm(r_dd, wd_c.transpose(1, 2), offs=offs).float()
            d_glu_dg = sig * (1.0 + alpha * g_c * (1.0 - sig))
            d_gate = torch.where(gf <= limit, d_act * (u_c + 1.0) * d_glu_dg, torch.zeros_like(gf)).to(norm_mlp.dtype)
            d_up = torch.where((uf >= -limit) & (uf <= limit), d_act * glu, torch.zeros_like(uf)).to(norm_mlp.dtype)

            r_dx = fast_grouped_mm(d_gate, wg_c.transpose(1, 2), offs=offs).float()
            r_dx.add_(fast_grouped_mm(d_up, wu_c.transpose(1, 2), offs=offs).float())
            recv_dx[r_ord] = r_dx

            if compute_expert_dw:
                grads["d_w_down"] = fast_grouped_mm(act.transpose(-2, -1), r_dd, offs=offs).float()
                grads["d_w_gate"] = fast_grouped_mm(r_x.transpose(-2, -1), d_gate, offs=offs).float()
                grads["d_w_up"] = fast_grouped_mm(r_x.transpose(-2, -1), d_up, offs=offs).float()
                if b_down is not None:
                    d_bd = torch.zeros((local_e, d_dim), device=norm_mlp.device, dtype=torch.float32)
                    d_bd.index_add_(0, r_e, r_dd.float())
                    grads["d_b_down"] = d_bd
                if b_gate is not None:
                    d_bg = torch.zeros((local_e, inter_dim), device=norm_mlp.device, dtype=torch.float32)
                    d_bg.index_add_(0, r_e, d_gate.float())
                    grads["d_b_gate"] = d_bg
                if b_up is not None:
                    d_bu = torch.zeros((local_e, inter_dim), device=norm_mlp.device, dtype=torch.float32)
                    d_bu.index_add_(0, r_e, d_up.float())
                    grads["d_b_up"] = d_bu
        elif compute_expert_dw:
            grads["d_w_down"] = torch.zeros((local_e, inter_dim, d_dim), device=norm_mlp.device, dtype=torch.float32)
            grads["d_w_gate"] = torch.zeros((local_e, d_dim, inter_dim), device=norm_mlp.device, dtype=torch.float32)
            grads["d_w_up"] = torch.zeros((local_e, d_dim, inter_dim), device=norm_mlp.device, dtype=torch.float32)
            if b_down is not None:
                grads["d_b_down"] = torch.zeros((local_e, d_dim), device=norm_mlp.device, dtype=torch.float32)
            if b_gate is not None:
                grads["d_b_gate"] = torch.zeros((local_e, inter_dim), device=norm_mlp.device, dtype=torch.float32)
            if b_up is not None:
                grads["d_b_up"] = torch.zeros((local_e, inter_dim), device=norm_mlp.device, dtype=torch.float32)

        send_dx = torch.empty((send_x.shape[0], d_dim), device=norm_mlp.device, dtype=torch.float32)
        dist.all_to_all_single(
            send_dx, recv_dx, output_split_sizes=send_splits, input_split_sizes=recv_splits, group=ep_group
        )
        d_norm_mlp = torch.zeros((n_tok, d_dim), device=norm_mlp.device, dtype=torch.float32)
        d_norm_mlp.index_add_(0, tok_idx, send_dx)

        if need_router and router_w is not None and recv_dw_slot is not None:
            send_dw_slot = torch.empty((send_x.shape[0],), device=norm_mlp.device, dtype=torch.float32)
            dist.all_to_all_single(
                send_dw_slot,
                recv_dw_slot,
                output_split_sizes=send_splits,
                input_split_sizes=recv_splits,
                group=ep_group,
            )
            d_wts = torch.zeros((n_tok, k_top), device=norm_mlp.device, dtype=torch.float32)
            d_wts[tok_idx, slot_idx] = send_dw_slot
            dot_w = (d_wts * topk_wts).sum(dim=-1, keepdim=True)
            d_topk_logits = topk_wts * (d_wts - dot_w)
            d_router_logits = torch.zeros((n_tok, num_experts), device=norm_mlp.device, dtype=torch.float32)
            d_router_logits.scatter_add_(1, topk_ids, d_topk_logits)
            d_norm_mlp.add_(d_router_logits @ router_w.float())
            if compute_router_dw:
                grads["d_w_router"] = d_router_logits.T @ norm_mlp.float()
                if router_b is not None:
                    grads["d_b_router"] = d_router_logits.sum(dim=0)

        return d_norm_mlp.to(norm_mlp.dtype), grads

    order = torch.argsort(flat_e, stable=True)
    tok_idx = order // k_top
    slot_idx = order % k_top
    sorted_e = flat_e.index_select(0, order)
    offs = torch.bincount(flat_e, minlength=num_experts).cumsum(dim=0).to(torch.int32)

    x_perm = norm_mlp.index_select(0, tok_idx).contiguous()

    # Recompute active-4 gate & up (no stored intermediates across layers!)
    gate_raw = fast_grouped_mm(x_perm, wg_c, offs=offs)
    up_raw = fast_grouped_mm(x_perm, wu_c, offs=offs)
    if b_gate is not None:
        gate_raw = gate_raw + b_gate.index_select(0, sorted_e)
    if b_up is not None:
        up_raw = up_raw + b_up.index_select(0, sorted_e)

    gf = gate_raw.float()
    uf = up_raw.float()
    g_c = gf.clamp(max=limit)
    u_c = uf.clamp(min=-limit, max=limit)
    sig = torch.sigmoid(g_c * alpha)
    glu = g_c * sig
    act_f = (u_c + 1.0) * glu
    act = act_f.to(norm_mlp.dtype)

    wts_perm = topk_wts[tok_idx, slot_idx].unsqueeze(-1)  # [N*K, 1] fp32
    d_out_perm = d_out.index_select(0, tok_idx)  # [N*K, D] bf16
    d_down_perm = (d_out_perm.float() * wts_perm).to(norm_mlp.dtype)  # [N*K, D] bf16

    # Optional router VJP (exact d_x when requested, plus dW if router is trainable)
    d_router_x: torch.Tensor | None = None
    if (compute_router_dw or include_router_dx) and router_w is not None:
        down_recomp = fast_grouped_mm(act, wd_c, offs=offs)
        if b_down is not None:
            down_recomp = down_recomp + b_down.index_select(0, sorted_e)
        d_w_slot = (d_out_perm.float() * down_recomp.float()).sum(dim=-1)  # [N*K]
        d_wts = torch.zeros((n_tok, k_top), device=norm_mlp.device, dtype=torch.float32)
        if tok_idx.numel() > 0:
            d_wts[tok_idx, slot_idx] = d_w_slot
        if ep_group is not None:
            dist.all_reduce(d_wts, group=ep_group)
        # Softmax VJP over top-k logits
        dot_w = (d_wts * topk_wts).sum(dim=-1, keepdim=True)
        d_topk_logits = topk_wts * (d_wts - dot_w)
        d_router_logits = torch.zeros((n_tok, num_experts), device=norm_mlp.device, dtype=torch.float32)
        d_router_logits.scatter_add_(1, topk_ids, d_topk_logits)
        d_router_x = d_router_logits @ router_w.float()
        if compute_router_dw:
            grads["d_w_router"] = d_router_logits.T @ norm_mlp.float()
            if router_b is not None:
                grads["d_b_router"] = d_router_logits.sum(dim=0)

    # Pull back through down projection: d_down_perm @ W_down^T
    d_act = fast_grouped_mm(d_down_perm, wd_c.transpose(1, 2), offs=offs).float()

    # Exact GptOss clamped-GLU backward (u clamped to [-L, L], g clamped to <= L)
    d_glu_dg = sig * (1.0 + alpha * g_c * (1.0 - sig))
    d_gate = torch.where(gf <= limit, d_act * (u_c + 1.0) * d_glu_dg, torch.zeros_like(gf)).to(norm_mlp.dtype)
    d_up = torch.where((uf >= -limit) & (uf <= limit), d_act * glu, torch.zeros_like(uf)).to(norm_mlp.dtype)

    # dX = d_gate @ W_gate^T + d_up @ W_up^T (+ router dX when exact)
    d_x_perm = fast_grouped_mm(d_gate, wg_c.transpose(1, 2), offs=offs).float()
    d_x_perm.add_(fast_grouped_mm(d_up, wu_c.transpose(1, 2), offs=offs).float())

    d_norm_mlp = torch.zeros((n_tok, d_dim), device=norm_mlp.device, dtype=torch.float32)
    if tok_idx.numel() > 0:
        d_norm_mlp.index_add_(0, tok_idx, d_x_perm)
    if ep_group is not None:
        dist.all_reduce(d_norm_mlp, group=ep_group)
    if d_router_x is not None:
        d_norm_mlp.add_(d_router_x)

    # Skip ALL expert dW GEMMs when experts are frozen (OV-GRPO)!
    if compute_expert_dw:
        grads["d_w_down"] = fast_grouped_mm(act.transpose(-2, -1), d_down_perm, offs=offs).float()
        grads["d_w_gate"] = fast_grouped_mm(x_perm.transpose(-2, -1), d_gate, offs=offs).float()
        grads["d_w_up"] = fast_grouped_mm(x_perm.transpose(-2, -1), d_up, offs=offs).float()
        if b_down is not None:
            d_bd = torch.zeros((local_e, d_dim), device=norm_mlp.device, dtype=torch.float32)
            d_bd.index_add_(0, sorted_e, d_down_perm.float())
            grads["d_b_down"] = d_bd
        if b_gate is not None:
            d_bg = torch.zeros((local_e, gate_raw.shape[1]), device=norm_mlp.device, dtype=torch.float32)
            d_bg.index_add_(0, sorted_e, d_gate.float())
            grads["d_b_gate"] = d_bg
        if b_up is not None:
            d_bu = torch.zeros((local_e, up_raw.shape[1]), device=norm_mlp.device, dtype=torch.float32)
            d_bu.index_add_(0, sorted_e, d_up.float())
            grads["d_b_up"] = d_bu

    return d_norm_mlp.to(norm_mlp.dtype), grads
