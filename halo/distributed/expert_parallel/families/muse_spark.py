"""EP layer for Muse Spark: sigmoid-routed experts on a latent, each expert's output normalized before its routing
weight."""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from halo.distributed.expert_parallel.moe_layer.frozen_banks import EPFrozenBankMixin
from halo.distributed.expert_parallel.moe_layer.shared_experts_layer import EPGroupLimitedMoELayerBase
from halo.env import muse_spark_fused_ops_enabled
from halo.kernels.fused.muse_spark_ops import muse_spark_post_expert_norm_scale
from halo.kernels.lowp.frozen_bank import warm_fused_lowp_grouped_mm_kernels
from halo.kernels.lowp.muse_spark_w4a16 import muse_spark_w4a16_fused_ffn, warm_muse_spark_w4a16
from halo.models.moe.family_specs import MUSE_SPARK
from halo.runtime.collectives import barrier
from halo.runtime.ranks import get_local_rank


class EPMuseSparkMoELayer(EPFrozenBankMixin, EPGroupLimitedMoELayerBase):
    """EP layer for ``MuseSparkMoE``. ``MuseSparkTopkRouter`` scales its fp32 logits by ``output_multiplier``, selects
    top-k on ``sigmoid`` plus ``e_score_correction_bias`` and renormalizes the unbiased scores: the group-limited template
    at one group. Routing reads the hidden state; ``pre_expert_proj`` and ``pre_expert_norm`` take it to the latent the
    wire and the experts run at, and ``post_expert_proj`` takes the combine back. ``experts.post_expert_norm``, one weight
    shared by every expert, normalizes each (token, expert) output before its routing weight. It keeps its hub path under
    an ``experts`` container of its own, which holds nothing else. Experts are bf16 parameters, or, under
    ``frozen_quantized_experts``, frozen banks in the NVFP4 release's layout."""

    HF_MODULE_NAMES = ("MuseSparkMoE",)
    FAMILY = MUSE_SPARK

    # The router module never runs here, and the modeling has no aux loss to lose: the bias is the one balancing.
    SEVERS_AUX_LOSS = True
    # The router has no group limiting and always renormalizes; ``routed_scaling_factor`` stays required.
    _OPTIONAL_ROUTING_KNOBS = ("n_group", "num_group", "topk_group", "norm_topk_prob")
    # ``MuseSparkTopkRouter.norm_topk_prob_eps``.
    _TOPK_WEIGHT_NORM_EPS = 1e-15

    @classmethod
    def _detect_hidden_dim(cls, router: nn.Module | None, experts: nn.Module) -> int:
        """The latent ``down_proj [E, H_moe, M]`` writes, whose width a packed bank (``[E, H_moe, M/2]``) keeps; the
        router's input width is the hidden state's, which never reaches the wire."""
        return cls._require_fused_experts(experts).down_proj.shape[1]

    def _adopt_expert_compute(self, original_layer: nn.Module, experts: nn.Module) -> None:
        super()._adopt_expert_compute(original_layer, experts)
        self.pre_expert_proj = original_layer.pre_expert_proj
        self.pre_expert_norm = original_layer.pre_expert_norm
        self.post_expert_proj = original_layer.post_expert_proj
        self.experts = nn.ModuleDict({"post_expert_norm": experts.post_expert_norm})

    def _router_logits(self, flat: torch.Tensor) -> torch.Tensor:
        """In fp32 and scaled, as the upstream router; the weight is upcast too, since a loader may have cast it to the
        run dtype."""
        with torch.amp.autocast("cuda", enabled=False):
            logits = F.linear(flat.float(), self.gate.weight.float())
        return logits * self.gate.output_multiplier

    def _grouped_expert_ffn(
        self,
        sorted_tokens: torch.Tensor,
        offs: torch.Tensor,
        sorted_expert_ids: torch.Tensor,
        output_dtype: torch.dtype,
    ) -> torch.Tensor:
        """Small-M inference fast-path: single-pass SMEM-fused W13+SiLU+W2 NVFP4 (zero intermediate HBM roundtrip)
        followed by exact ``(1+w)`` ``post_expert_norm``; skips cleanly when grad or expert LoRA is active."""
        act = getattr(self, "act_fn", None)
        if (
            not torch.is_grad_enabled()
            and self.has_frozen_banks
            and self._stores_fused_glu
            and not (self._expert_adapters_enabled and self._expert_lora_attrs)
            and (act is F.silu or isinstance(act, nn.SiLU))
        ):
            fused = muse_spark_w4a16_fused_ffn(
                sorted_tokens.to(output_dtype),
                self.build_frozen_bank("gate_up_proj"),
                self.build_frozen_bank("down_proj"),
                offs,
            )
            if fused is not None:
                norm = self.experts.post_expert_norm
                if muse_spark_fused_ops_enabled() and fused.is_cuda and fused.dtype == torch.bfloat16:
                    eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-5)))
                    return muse_spark_post_expert_norm_scale(fused, norm.weight, eps=eps)
                return norm(fused)
        return super()._grouped_expert_ffn(sorted_tokens, offs, sorted_expert_ids, output_dtype)

    def _glu_ffn(self, x: torch.Tensor, proj: Callable[[torch.Tensor, str], torch.Tensor]) -> torch.Tensor:
        norm = self.experts.post_expert_norm
        if not torch.is_grad_enabled():
            out = super()._glu_ffn(x, proj)
            if muse_spark_fused_ops_enabled() and out.is_cuda and out.dtype == torch.bfloat16:
                eps = float(getattr(norm, "variance_epsilon", getattr(norm, "eps", 1e-5)))
                return muse_spark_post_expert_norm_scale(out, norm.weight, eps=eps)
            return norm(out)
        if x.shape[0] <= 16384:
            return norm(super()._glu_ffn(x, proj))
        # Long-context (>=8k..32k, M=65k..350k expanded tokens): chunk SwiGLU and FP32 post_expert_norm in 16k-row
        # L2-friendly slices so 5x FP32 [M, 4096] norm intermediates take 0.6 GiB transient instead of 15..31 GiB.
        chunk = 16384
        if self._stores_fused_glu:
            gate_up = proj(x, "gate_up_proj")
            act = torch.cat(
                [
                    checkpoint(self._glu_combine_packed, gate_up[i : i + chunk], use_reentrant=False)
                    for i in range(0, gate_up.shape[0], chunk)
                ],
                dim=0,
            )
            del gate_up
            out = proj(act, "down_proj")
            del act
        else:
            out = super()._glu_ffn(x, proj)
        return torch.cat(
            [checkpoint(norm, out[i : i + chunk], use_reentrant=False) for i in range(0, out.shape[0], chunk)],
            dim=0,
        )

    def _warm_expert_kernels(self, device: torch.device, dtype: torch.dtype, hidden: int, top_k: int) -> None:
        if not self._expert_kernels_warmed and self.has_frozen_banks and device.type == "cuda":
            banks = self.frozen_expert_banks()
            if get_local_rank() == 0:
                warm_muse_spark_w4a16(device)
                warm_fused_lowp_grouped_mm_kernels(banks)
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                barrier()
            if get_local_rank() != 0:
                warm_muse_spark_w4a16(device)
                warm_fused_lowp_grouped_mm_kernels(banks)
        super()._warm_expert_kernels(device, dtype, hidden, top_k)

    def _dispatch_compute_combine(
        self, flat: torch.Tensor, experts: torch.Tensor, weights: torch.Tensor, input_dtype: torch.dtype
    ) -> torch.Tensor:
        latent = self.pre_expert_norm(self.pre_expert_proj(flat))
        return self.post_expert_proj(super()._dispatch_compute_combine(latent, experts, weights, input_dtype))

    def _compute_experts(
        self,
        tokens: torch.Tensor,
        experts: torch.Tensor,
        weights: torch.Tensor,
        output_dtype: torch.dtype,
        *,
        recv_counts: tuple[int, ...] | None,
    ) -> torch.Tensor:
        """The expert outputs plus a zero reading a trainable ``post_expert_norm``: a rank whose experts received no
        token still takes its gradient, and fires its DP-average hook between the combine's backward and the
        dispatch's, as a rank that received tokens does. A term past the combine would run first in that rank's
        backward, so its all-reduce would wait on peers still inside DeepEP's combine."""
        output = super()._compute_experts(tokens, experts, weights, output_dtype, recv_counts=recv_counts)
        weight = self.experts.post_expert_norm.weight
        if not (weight.requires_grad and torch.is_grad_enabled()):
            return output
        return output + (weight.sum() * 0).to(output.dtype)

    def replicated_named_params(self) -> list:
        return super().replicated_named_params() + self._submodule_named_params(
            [
                ("pre_expert_proj", self.pre_expert_proj),
                ("pre_expert_norm", self.pre_expert_norm),
                ("post_expert_proj", self.post_expert_proj),
                ("experts", self.experts),
            ]
        )
