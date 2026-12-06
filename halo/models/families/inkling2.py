"""Inkling 2's patched forwards, on its classes and on Inkling-2-Mini's copies of them: the router and Mini's message
gates at the run dtype, the compact relative logits ``inkling2_relative_flex`` reads, short convolutions whose taps
stop at the start of each packed document, and the block and message attention residuals as plain matmuls."""

from __future__ import annotations

import functools
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import transformers.models.inkling2.modeling_inkling2 as inkling2_modeling
import transformers.models.inkling2_loop.modeling_inkling2_loop as inkling2_loop_modeling

from halo.env import inkling2_fused_glu
from halo.kernels.inkling2_glu import inkling2_softcapped_linear_ce, inkling2_softcapped_swiglu
from halo.kernels.inkling2_ops import (
    inkling2_attn_residual,
    inkling2_dual_rms_norm_cat,
    inkling2_dynamic_short_conv_k4,
    inkling2_gated_mul,
    inkling2_l2_clip,
    inkling2_message_gate_blend,
    inkling2_rms_norm,
    inkling2_short_conv_k4,
)
from halo.models.attention.inkling2_relative_flex import INKLING2_RELATIVE_FLEX
from halo.models.families.inkling2_lora_spine import can_use_exact_lora_spine, run_exact_lora_spine
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.param_roles import FP32_INTERLAYER_RESIDUAL_ATTR
from halo.models.segment_markers import positions_restart
from halo.models.upstream.upstream_guard import takes_legacy_cache_names, verify_upstream_parameters

# ``Inkling2TopKRouter``'s renormalization floor.
_TOPK_WEIGHT_NORM_EPS = 1e-20
# Kept for the parity tests: this module is the only one that replaces them.
UPSTREAM_GET_RELATIVE_DISTANCE = inkling2_modeling.get_relative_distance
UPSTREAM_BLOCK_ATTENTION_RESIDUAL_FORWARD = inkling2_modeling.Inkling2BlockAttentionResidual.forward
UPSTREAM_LOOP_GET_RELATIVE_DISTANCE = inkling2_loop_modeling.get_relative_distance
UPSTREAM_MESSAGE_ATTENTION_RESIDUAL_FORWARD = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual.forward

# Set on the forward's ``position_ids``: per kernel size, the convolution taps that cross a document start, and
# whether a row restarts.
_CROSSING_TAPS_ATTR = "_inkling2_crossing_taps"
_RESTARTS_ATTR = "_inkling2_restarts"


def _router_forward(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The upstream router matmuls fp32 hidden states against a weight transformers pins to fp32; the toolkit trains
    that weight at the run dtype (FSDP2 takes one dtype per shard group), so it is upcast at use."""
    flat = hidden_states.float().reshape(-1, self.hidden_dim)
    logits = F.linear(flat, self.weight.float())
    scores = self.score_fn(logits)
    indices = torch.topk(scores + self.e_score_correction_bias, self.top_k, dim=-1, sorted=False).indices
    weights = scores.gather(1, indices)
    weights = weights / (weights.sum(dim=-1, keepdim=True) + _TOPK_WEIGHT_NORM_EPS)
    return logits, weights * self.routed_scaling_factor, indices


def _softcapped_swiglu_forward(self, gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Fused softcapped SwiGLU activation eliminating intermediate FP32 ``[N_routed, M]`` tensors."""
    return inkling2_softcapped_swiglu(gate, up, self.gate_softcap.softcap, self.up_softcap.softcap)


def _gated_output_proj_forward(self, attn_output: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    gate_logits = self.gate_proj(hidden_states)
    return self.linear(inkling2_gated_mul(attn_output, gate_logits))


def _rms_norm_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if (
            not inkling2_fused_glu()
            or self._forward_pre_hooks
            or self._forward_hooks
            or hasattr(self.weight, "_local_tensor")
        ):
            return upstream(self, hidden_states)
        return inkling2_rms_norm(hidden_states, self.weight, self.variance_epsilon)

    return forward


def _unweighted_rms_norm_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not inkling2_fused_glu() or self._forward_pre_hooks or self._forward_hooks:
            return upstream(self, hidden_states)
        return inkling2_rms_norm(hidden_states, None, self.eps)

    return forward


def _l2_clip_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not inkling2_fused_glu() or self._forward_pre_hooks or self._forward_hooks:
            return upstream(self, hidden_states)
        return inkling2_l2_clip(hidden_states, None, self.threshold)

    return forward


def _scaled_l2_clip_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor | None = None) -> torch.Tensor:
        if (
            not inkling2_fused_glu()
            or self._forward_pre_hooks
            or self._forward_hooks
            or hasattr(self.scale, "_local_tensor")
        ):
            return upstream(self, hidden_states, position_ids)
        return inkling2_l2_clip(hidden_states, self.scale, self.threshold)

    return forward


def _log_scaled_l2_clip_forward(upstream):
    @functools.wraps(upstream)
    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        if (
            not inkling2_fused_glu()
            or self._forward_pre_hooks
            or self._forward_hooks
            or self.l2_clip._forward_pre_hooks
            or self.l2_clip._forward_hooks
            or hasattr(self.scale, "_local_tensor")
        ):
            return upstream(self, hidden_states, position_ids)
        clipped = inkling2_l2_clip(hidden_states, self.scale, self.l2_clip.threshold)
        return self.log_scale(clipped, position_ids)

    return forward


def _can_use_chunked_softcapped_ce(self, labels, logits_to_keep, kwargs: dict) -> bool:
    return (
        labels is not None
        and inkling2_fused_glu()
        and isinstance(logits_to_keep, int)
        and logits_to_keep == 0
        and kwargs.get("return_dict", True) is not False
        and not kwargs.get("output_logits", False)
        and type(self.lm_head) is nn.Linear
        and not self.lm_head._forward_pre_hooks
        and not self.lm_head._forward_hooks
        and not hasattr(self.lm_head.weight, "_local_tensor")
    )


def _causal_lm_forward(upstream, output_cls):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        **kwargs,
    ):
        if not _can_use_chunked_softcapped_ce(self, labels, logits_to_keep, kwargs):
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                **kwargs,
            )
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        loss, token_acc = inkling2_softcapped_linear_ce(
            outputs.last_hidden_state,
            self.lm_head,
            labels,
            self.logit_softcap.softcap,
            num_items_in_batch=kwargs.get("num_items_in_batch"),
            ignore_index=kwargs.get("ignore_index", -100),
            shift_labels=kwargs.get("shift_labels"),
        )
        res = output_cls(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            router_logits=outputs.router_logits,
        )
        res.token_accuracy = token_acc
        return res

    return forward


def _conditional_generation_forward(upstream, output_cls):
    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids=None,
        pixel_values=None,
        image_grid_thw=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        logits_to_keep=0,
        mm_encoder_outputs=None,
        **kwargs,
    ):
        if not _can_use_chunked_softcapped_ce(self, labels, logits_to_keep, kwargs):
            return upstream(
                self,
                input_ids=input_ids,
                pixel_values=pixel_values,
                image_grid_thw=image_grid_thw,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                labels=labels,
                use_cache=use_cache,
                logits_to_keep=logits_to_keep,
                mm_encoder_outputs=mm_encoder_outputs,
                **kwargs,
            )
        outputs = self.model(
            input_ids=input_ids,
            pixel_values=pixel_values,
            image_grid_thw=image_grid_thw,
            attention_mask=attention_mask,
            position_ids=position_ids,
            cache=cache,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            mm_encoder_outputs=mm_encoder_outputs,
            **kwargs,
        )
        loss, token_acc = inkling2_softcapped_linear_ce(
            outputs.last_hidden_state,
            self.lm_head,
            labels,
            self.logit_softcap.softcap,
            num_items_in_batch=kwargs.get("num_items_in_batch"),
            ignore_index=kwargs.get("ignore_index", -100),
            shift_labels=kwargs.get("shift_labels"),
        )
        res = output_cls(
            loss=loss,
            logits=None,
            cache=outputs.cache,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
            image_outputs=outputs.image_outputs,
            video_outputs=outputs.video_outputs,
            router_logits=outputs.router_logits,
        )
        res.token_accuracy = token_acc
        return res

    return forward


def _can_use_fused_attn_residual(self, block_states: torch.Tensor, partial_block_states: torch.Tensor) -> bool:
    norm = self.norm
    return (
        inkling2_fused_glu()
        and partial_block_states.is_cuda
        and partial_block_states.shape[-1] <= 8192
        and block_states.shape[-2] <= 15
        and not self._forward_pre_hooks
        and not self._forward_hooks
        and not norm._forward_pre_hooks
        and not norm._forward_hooks
        and not norm._parameters
        and hasattr(norm, "eps")
        and not hasattr(self.query, "_local_tensor")
    )


def _block_attention_residual_forward(self, block_states, partial_block_states):
    """Each position's queries attend over its block states, as two matmuls and a softmax over the blocks. Under SDPA the
    memory-efficient kernel's backward holds a gradient tile of a whole query block per position, three times this peak
    at Inkling-2-Small's width; upstream's attention interface runs the eager attention for this family, the same two
    matmuls."""
    if _can_use_fused_attn_residual(self, block_states, partial_block_states):
        queries = self.query.view(-1, partial_block_states.shape[-1])
        return inkling2_attn_residual(block_states, partial_block_states, queries, self.norm.eps).unbind(-2)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query.float().view(-1, hidden_size)
    # [..., blocks, queries], normalized over the blocks
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return (weights.transpose(-1, -2) @ stacked_states).unbind(-2)


def _gate_projection(linear: nn.Module, inputs: torch.Tensor) -> torch.Tensor:
    """``linear`` through its own call, which FSDP2's unshard hooks and a PEFT adapter wrap, on input at its weight's
    dtype: fp32 where the run keeps the pin (fp32 masters), the run dtype where it casts it, which upstream's fp32
    input would not meet."""
    return linear(inputs.to(linear.weight.dtype)).float()


def _message_gate_forward(self, hidden_states: torch.Tensor, message: torch.Tensor) -> torch.Tensor:
    """Inkling-2-Mini's ``(1 - forget) * hidden + gain * message``. Upstream runs the two gate projections on fp32
    inputs against the weights it pins to fp32, which the run dtype casts."""
    if (
        inkling2_fused_glu()
        and hidden_states.is_cuda
        and hidden_states.shape[-1] <= 8192
        and not self.norm._forward_pre_hooks
        and not self.norm._forward_hooks
        and not self.norm._parameters
        and hasattr(self.norm, "eps")
    ):
        cat_normed = inkling2_dual_rms_norm_cat(hidden_states, message, self.norm.eps, self.down_proj.weight.dtype)
        gate_hidden_states = self.down_proj(cat_normed).float()
        forget_logits = _gate_projection(self.forget_gate_proj, gate_hidden_states)
        msg_logits = _gate_projection(self.message_gate_proj, gate_hidden_states)
        return inkling2_message_gate_blend(hidden_states, message, forget_logits, msg_logits)
    hidden_states, message = hidden_states.float(), message.float()
    gate_hidden_states = torch.cat([self.norm(hidden_states), self.norm(message)], dim=-1)
    gate_hidden_states = self.down_proj(gate_hidden_states.to(self.down_proj.weight.dtype)).float()
    forget_gate = torch.tanh(_gate_projection(self.forget_gate_proj, gate_hidden_states))
    message_gate = torch.tanh(_gate_projection(self.message_gate_proj, gate_hidden_states))
    return (1 - forget_gate) * hidden_states + message_gate * message


def _message_attention_residual_forward(self, block_states, partial_block_states, loop_layer_idx):
    """Inkling-2-Mini's messages: a looped layer's four queries (query, key, value, MLP) attend over the previous
    pass's block states, as :func:`_block_attention_residual_forward`. Upstream hands them to the attention interface,
    which under ``inkling2_relative_flex`` would run the toolkit kernel on a call that has no heads."""
    if _can_use_fused_attn_residual(self, block_states, partial_block_states):
        return inkling2_attn_residual(block_states, partial_block_states, self.query[loop_layer_idx], self.norm.eps)
    stacked_states = torch.cat([block_states, partial_block_states.unsqueeze(-2)], dim=-2).float()
    stacked_states = self.norm(stacked_states)
    hidden_size = stacked_states.shape[-1]
    queries = self.query[loop_layer_idx].float()
    # [..., blocks, 4], normalized over the blocks -> [..., 4, hidden]
    weights = (stacked_states @ queries.T * hidden_size**-0.5).softmax(dim=-2)
    return weights.transpose(-1, -2) @ stacked_states


def _relative_distance_forward(upstream):
    """Without a cache, every layer's distance is ``arange(q)[:, None] - arange(q)[None, :]``, which the model builds
    as two dense int64 ``[q_len, q_len]`` matrices held through the decoder loop (16 GiB at 32,768 tokens) while
    ``inkling2_relative_flex`` reads only their shape. Here it is a zero-stride view of that shape, and the eager bias
    rebuilds the values for its own layer."""

    @functools.wraps(upstream)
    def get_relative_distance(inputs_embeds, cache, is_sliding):
        if cache is not None:
            return upstream(inputs_embeds, cache, is_sliding)
        q_len = inputs_embeds.shape[1]
        return torch.zeros((), dtype=torch.long, device=inputs_embeds.device).expand(q_len, q_len)

    return get_relative_distance


def _relative_position_bias_forward(upstream):
    """Under ``inkling2_relative_flex``, the ``[batch, heads, q_len, rel_extent]`` logits in place of the dense
    ``[batch, heads, q_len, kv_len]`` bias the eager path adds."""

    def forward(self, hidden_states, relative_distance, position_ids):
        # A KV-cache decode step has fewer queries than keys and runs the eager attention.
        q_len, kv_len = relative_distance.shape[-2:]
        if not getattr(self, "emits_compact_logits", False) or q_len != kv_len:
            if relative_distance.stride() == (0, 0):  # get_relative_distance's stand-in for an uncached forward
                positions = torch.arange(q_len, device=relative_distance.device)
                relative_distance = positions[:, None] - positions[None, :]
            return upstream(self, hidden_states, relative_distance, position_ids)
        relative_states = self.linear(hidden_states).view(*hidden_states.shape[:-1], self.num_heads, -1)
        relative_states = self.norm(relative_states, position_ids)
        # relative_states: [batch, q_len, num_heads, d_rel] -> [batch, num_heads, q_len, rel_extent]
        return (relative_states @ self.proj).transpose(1, 2)

    return forward


def _decoder_layer_forward(upstream):
    """Sets what the layer's patched modules read for this call: whether the relative logits stay compact, and on each
    short convolution the ``position_ids`` of a full-sequence forward (None under a KV cache). Set per layer call, so
    a gradient-checkpoint recompute, which calls the layer again, sets it too, as does each pass of a looped layer."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(self, *args, **kwargs):
        attention = self.self_attn
        attention.relative_position_bias.emits_compact_logits = (
            attention.config._attn_implementation == INKLING2_RELATIVE_FLEX
        )
        positions = kwargs.get("position_ids") if kwargs.get("cache") is None else None
        convolutions = (
            attention.k_proj.sconv,
            attention.v_proj.sconv,
            self.post_attention_convolution,
            self.post_mlp_convolution,
        )
        for convolution in convolutions:
            convolution.document_positions = positions
        try:
            return upstream(self, *args, **kwargs)
        finally:
            for convolution in convolutions:
                convolution.document_positions = None

    return forward


def crossing_taps(position_ids: torch.Tensor, kernel_size: int) -> tuple[tuple[int, torch.Tensor], ...]:
    """Per lag, the tokens of a one-row ``position_ids`` whose tap at that lag reaches into the previous document:
    ``position < lag <= token index``. Empty on a row holding one document."""
    cache = getattr(position_ids, _CROSSING_TAPS_ATTR, None)
    if cache is None:
        cache = {}
        setattr(position_ids, _CROSSING_TAPS_ATTR, cache)
    if kernel_size not in cache:
        positions = position_ids[0]
        index = torch.arange(positions.shape[0], device=positions.device)
        taps = []
        for lag in range(1, kernel_size):
            tokens = torch.nonzero((positions < lag) & (index >= lag)).squeeze(-1)
            if tokens.numel():
                taps.append((lag, tokens))
        cache[kernel_size] = tuple(taps)
    return cache[kernel_size]


def _has_restart(position_ids: torch.Tensor) -> bool:
    restarts = getattr(position_ids, _RESTARTS_ATTR, None)
    if restarts is None:
        restarts = positions_restart(position_ids)
        setattr(position_ids, _RESTARTS_ATTR, restarts)
    return restarts


def _layer_crossing_taps(convolution, hidden_states: torch.Tensor) -> tuple[tuple[int, torch.Tensor], ...]:
    positions = getattr(convolution, "document_positions", None)
    if positions is None or positions.dim() != 2:
        return ()
    if positions.shape[0] != 1:
        if _has_restart(positions):
            raise ValueError(
                f"position_ids of shape {tuple(positions.shape)} restart inside a row: the short convolutions stop "
                "their taps at document starts on one [1, N] row only; packed documents run as one [1, N] row."
            )
        return ()
    taps = crossing_taps(positions, convolution.conv_kernel_size)
    if taps and hidden_states.shape[0] != 1:
        raise ValueError(
            f"A batch of {hidden_states.shape[0]} rows shares one position_ids row that restarts; packed documents "
            "run as one [1, N] row."
        )
    return taps


def _short_convolution_forward(upstream):
    """On a packed row, the upstream convolution less the taps that reach into the previous document; a row holding
    one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input=None, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if (
            cache is None
            and kwargs.get("seq_idx") is None
            and self.conv_kernel_size == 4
            and inkling2_fused_glu()
            and not self.conv1d._forward_pre_hooks
            and not self.conv1d._forward_hooks
            and not hasattr(self.conv1d.weight, "_local_tensor")
        ):
            doc_pos = self.document_positions[0] if taps else None
            return inkling2_short_conv_k4(
                hidden_states,
                self.conv1d.weight,
                self.conv1d.bias,
                conv_mask,
                doc_pos,
                scale_output=True,
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        input_dtype = hidden_states.dtype
        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        weight = self.conv1d.weight.squeeze(1)
        out = inkling2_modeling.causal_conv1d_fn(context, weight, self.conv1d.bias)
        # Output t sums weight[:, K - 1 - lag] * x[t - lag]; remove the terms whose source token is another document's.
        for lag, tokens in taps:
            leaked = weight[:, self.conv_kernel_size - 1 - lag, None] * context[0][:, tokens - lag]
            out = out.index_add(-1, tokens, -leaked.to(out.dtype).unsqueeze(0))
        out = (out.transpose(1, 2) + residual) / math.sqrt(self.conv_kernel_size + 1)
        return out.to(input_dtype)

    return forward


def _dynamic_short_convolution_forward(upstream):
    """On a packed row, the upstream convolution with each tap's weight zeroed where it reaches into the previous
    document; a row holding one document runs the upstream forward."""

    @takes_legacy_cache_names
    def forward(self, hidden_states, dynamic_input, cache=None, conv_mask=None, cache_offset=0, **kwargs):
        taps = () if cache is not None else _layer_crossing_taps(self, hidden_states)
        if (
            cache is None
            and kwargs.get("seq_idx") is None
            and self.conv_kernel_size == 4
            and inkling2_fused_glu()
            and not self._forward_pre_hooks
            and not self._forward_hooks
            and not hasattr(self.static_weight, "_local_tensor")
        ):
            dyn_weights = self.weight_proj(dynamic_input)
            doc_pos = self.document_positions[0] if taps else None
            return inkling2_dynamic_short_conv_k4(
                hidden_states,
                dyn_weights,
                self.static_weight,
                self.num_heads,
                conv_mask,
                doc_pos,
            )
        if not taps:
            return upstream(
                self,
                hidden_states,
                dynamic_input,
                cache=cache,
                conv_mask=conv_mask,
                cache_offset=cache_offset,
                **kwargs,
            )
        kernel_size = self.conv_kernel_size
        input_dtype = hidden_states.dtype
        batch_size, seq_len, hidden_size = hidden_states.shape
        dynamic_weights = self.weight_proj(dynamic_input).float()
        dynamic_weights = dynamic_weights.view(batch_size, seq_len, self.num_heads, 1, kernel_size)
        weights = self.static_weight.float().T.view(self.num_heads, -1, kernel_size) + dynamic_weights
        # The tap at lag l reads the token l back, which is in this token's document only while l <= its position.
        positions = self.document_positions[0]
        reach = positions[:, None] >= torch.arange(kernel_size, device=positions.device)
        weights = weights * reach[None, :, None, None, :]

        residual = hidden_states.float()
        context = inkling2_modeling.apply_mask_to_padding_states(residual, conv_mask).transpose(1, 2)
        context = F.pad(context, (kernel_size - 1, 0))
        windows = context.unfold(-1, kernel_size, 1).flip(-1).transpose(1, 2)
        windows = windows.reshape(batch_size, seq_len, self.num_heads, -1, kernel_size)
        out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
        return ((out + residual) / math.sqrt(2 * kernel_size + 1)).to(input_dtype)

    return forward


_CONVOLUTION_PARAMETERS = ("self", "hidden_states", "dynamic_input", "cache", "conv_mask", "cache_offset", "kwargs")


def _patch_module(modeling, prefix: str, decoder_layers: tuple[str, ...]) -> None:
    """One modeling module's copies of the Inkling 2 classes, ``prefix`` naming them (``Inkling2``, ``Inkling2Loop``)."""

    def cls(name: str):
        return getattr(modeling, f"{prefix}{name}")

    router = cls("TopKRouter")
    if router.forward is _router_forward:
        return
    upstream = {
        "relative_distance": modeling.get_relative_distance,
        "relative_position_bias": cls("RelativePositionBias").forward,
        "short_convolution": cls("ShortConvolution").forward,
        "dynamic_short_convolution": cls("DynamicShortConvolution").forward,
    }
    verify_upstream_parameters(router.forward, ("self", "hidden_states"), "_router_forward")
    verify_upstream_parameters(
        upstream["relative_distance"], ("inputs_embeds", "cache", "is_sliding"), "_relative_distance_forward"
    )
    verify_upstream_parameters(
        upstream["relative_position_bias"],
        ("self", "hidden_states", "relative_distance", "position_ids"),
        "_relative_position_bias_forward",
    )
    verify_upstream_parameters(upstream["short_convolution"], _CONVOLUTION_PARAMETERS, "_short_convolution_forward")
    verify_upstream_parameters(
        upstream["dynamic_short_convolution"], _CONVOLUTION_PARAMETERS, "_dynamic_short_convolution_forward"
    )
    verify_upstream_parameters(
        cls("BlockAttentionResidual").forward,
        ("self", "block_states", "partial_block_states"),
        "_block_attention_residual_forward",
    )
    verify_upstream_parameters(
        cls("SoftcappedSwiGLU").forward,
        ("self", "gate", "up"),
        "_softcapped_swiglu_forward",
    )
    patch_layer_forward(router, _router_forward)
    patch_layer_forward(cls("SoftcappedSwiGLU"), _softcapped_swiglu_forward)
    patch_layer_forward(cls("GatedOutputProjection"), _gated_output_proj_forward)
    rms_cls = cls("RMSNorm")
    unweighted_rms_cls = cls("UnweightedRMSNorm")
    l2_clip_cls = cls("L2Clip")
    scaled_l2_clip_cls = cls("ScaledL2Clip")
    log_scaled_l2_clip_cls = cls("LogScaledL2Clip")
    patch_layer_forward(rms_cls, _rms_norm_forward(rms_cls.forward))
    patch_layer_forward(unweighted_rms_cls, _unweighted_rms_norm_forward(unweighted_rms_cls.forward))
    patch_layer_forward(l2_clip_cls, _l2_clip_forward(l2_clip_cls.forward))
    patch_layer_forward(scaled_l2_clip_cls, _scaled_l2_clip_forward(scaled_l2_clip_cls.forward))
    patch_layer_forward(log_scaled_l2_clip_cls, _log_scaled_l2_clip_forward(log_scaled_l2_clip_cls.forward))
    modeling.get_relative_distance = _relative_distance_forward(upstream["relative_distance"])
    patch_layer_forward(cls("BlockAttentionResidual"), _block_attention_residual_forward)
    patch_layer_forward(
        cls("RelativePositionBias"), _relative_position_bias_forward(upstream["relative_position_bias"])
    )
    patch_layer_forward(cls("ShortConvolution"), _short_convolution_forward(upstream["short_convolution"]))
    patch_layer_forward(
        cls("DynamicShortConvolution"), _dynamic_short_convolution_forward(upstream["dynamic_short_convolution"])
    )
    for name in decoder_layers:
        layer = cls(name)
        patch_layer_forward(layer, _decoder_layer_forward(layer.forward))
    output_cls = cls("CausalLMOutputWithPast")
    causal_lm = cls("ForCausalLM")
    cond_gen = cls("ForConditionalGeneration")
    patch_layer_forward(causal_lm, _causal_lm_forward(causal_lm.forward, output_cls))
    patch_layer_forward(cond_gen, _conditional_generation_forward(cond_gen.forward, output_cls))


def _loop_text_model_forward(upstream):
    """Under gradient checkpointing, fold ``self.message_input`` inside each looped decoder layer's checkpoint frame so
    24 uncheckpointed ``[B, L, 4, D]`` FP32 message tensors (~50 GiB at 32k) are recomputed per visit instead of held."""

    @takes_legacy_cache_names
    @functools.wraps(upstream)
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        cache=None,
        inputs_embeds=None,
        use_cache=None,
        **kwargs,
    ):
        loop_start = self.config.loop_layer_index_start
        loop_end = self.config.loop_layer_index_end
        gc_active = (
            inkling2_fused_glu()
            and cache is None
            and not use_cache
            and self.training
            and torch.is_grad_enabled()
            and not kwargs.get("output_hidden_states")
            and not kwargs.get("output_attentions")
            and any(getattr(layer, "gradient_checkpointing", False) for layer in self.layers[loop_start:loop_end])
        )
        if not gc_active:
            return upstream(
                self,
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache=cache,
                inputs_embeds=inputs_embeds,
                use_cache=use_cache,
                **kwargs,
            )

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if position_ids is None:
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device).unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "cache": None,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {
                "full_attention": inkling2_loop_modeling.create_causal_mask(**mask_kwargs),
                "sliding_attention": inkling2_loop_modeling.create_sliding_window_causal_mask(**mask_kwargs),
                "linear_attention": inkling2_loop_modeling.create_recurrent_attention_mask(**mask_kwargs),
            }
        if can_use_exact_lora_spine(self, cache, use_cache, kwargs):
            doc_pos = None
            if position_ids is not None and position_ids.dim() == 2:
                if position_ids.shape[0] != 1:
                    if _has_restart(position_ids):
                        raise ValueError(
                            f"position_ids of shape {tuple(position_ids.shape)} restart inside a row: the short "
                            "convolutions stop their taps at document starts on one [1, N] row only; packed documents "
                            "run as one [1, N] row."
                        )
                else:
                    taps = crossing_taps(position_ids, 4)
                    if taps and inputs_embeds.shape[0] != 1:
                        raise ValueError(
                            f"A batch of {inputs_embeds.shape[0]} rows shares one position_ids row that restarts; "
                            "packed documents run as one [1, N] row."
                        )
                    if taps:
                        doc_pos = position_ids[0]
            last_hidden = run_exact_lora_spine(
                self,
                inputs_embeds,
                causal_mask_mapping,
                position_ids,
                causal_mask_mapping["linear_attention"],
                doc_pos,
            )
            return inkling2_loop_modeling.MoeModelOutputWithPast(
                last_hidden_state=last_hidden,
                cache=None,
            )

        relative_distance_mapping = {
            "full_attention": inkling2_loop_modeling.get_relative_distance(inputs_embeds, None, is_sliding=False),
            "sliding_attention": inkling2_loop_modeling.get_relative_distance(inputs_embeds, None, is_sliding=True),
        }

        num_loop_layers = loop_end - loop_start
        hidden_states = inputs_embeds
        block_states = inputs_embeds.new_zeros(*inputs_embeds.shape[:-1], 0, inputs_embeds.shape[-1])

        for decoder_layer in self.layers[:loop_start]:
            new_hidden_states = decoder_layer(
                hidden_states,
                block_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=None,
                position_ids=position_ids,
                **kwargs,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states

        pre_loop_hidden_states, pre_loop_block_states = hidden_states, block_states
        num_pre_loop_blocks = pre_loop_block_states.shape[-2]

        for decoder_layer in self.layers[loop_start:loop_end]:
            new_hidden_states = decoder_layer(
                hidden_states,
                block_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=None,
                position_ids=position_ids,
                **kwargs,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states

        for loop_idx in range(1, self.config.loop_num_passes):
            previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
            previous_hidden_states = hidden_states
            hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states
            cache_offset = self.config.num_hidden_layers + (loop_idx - 1) * num_loop_layers - loop_start

            for loop_layer_idx, decoder_layer in enumerate(self.layers[loop_start:loop_end]):
                if getattr(decoder_layer, "gradient_checkpointing", False):
                    attn_m = causal_mask_mapping[decoder_layer.attention_type]
                    rel_d = relative_distance_mapping[decoder_layer.attention_type]
                    conv_m = causal_mask_mapping["linear_attention"]

                    def _checkpointed_loop_visit(
                        h_in,
                        b_in,
                        prev_b_in,
                        prev_h_in,
                        _mi=self.message_input,
                        _layer=decoder_layer,
                        _l_idx=loop_layer_idx,
                        _attn_m=attn_m,
                        _rel_d=rel_d,
                        _conv_m=conv_m,
                        _c_off=cache_offset,
                    ):
                        msgs = _mi(prev_b_in, prev_h_in, _l_idx)
                        prev_gc = _layer.gradient_checkpointing
                        _layer.gradient_checkpointing = False
                        try:
                            return _layer(
                                h_in,
                                b_in,
                                msgs,
                                attention_mask=_attn_m,
                                relative_distance=_rel_d,
                                conv_mask=_conv_m,
                                cache=None,
                                cache_offset=_c_off,
                                position_ids=position_ids,
                                **kwargs,
                            )
                        finally:
                            _layer.gradient_checkpointing = prev_gc

                    h_arg = (
                        hidden_states if hidden_states.requires_grad else hidden_states.detach().requires_grad_(True)
                    )
                    new_hidden_states = decoder_layer._gradient_checkpointing_func(
                        _checkpointed_loop_visit,
                        h_arg,
                        block_states,
                        previous_block_states,
                        previous_hidden_states,
                    )
                else:
                    messages = self.message_input(previous_block_states, previous_hidden_states, loop_layer_idx)
                    new_hidden_states = decoder_layer(
                        hidden_states,
                        block_states,
                        messages,
                        attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                        relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                        conv_mask=causal_mask_mapping["linear_attention"],
                        cache=None,
                        cache_offset=cache_offset,
                        position_ids=position_ids,
                        **kwargs,
                    )
                if decoder_layer.is_block_boundary:
                    block_states = torch.cat(
                        [block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2
                    )
                hidden_states = new_hidden_states

        for decoder_layer in self.layers[loop_end:]:
            new_hidden_states = decoder_layer(
                hidden_states,
                block_states,
                attention_mask=causal_mask_mapping[decoder_layer.attention_type],
                relative_distance=relative_distance_mapping[decoder_layer.attention_type],
                conv_mask=causal_mask_mapping["linear_attention"],
                cache=None,
                position_ids=position_ids,
                **kwargs,
            )
            if decoder_layer.is_block_boundary:
                block_states = torch.cat([block_states.to(hidden_states.device), hidden_states.unsqueeze(-2)], dim=-2)
            hidden_states = new_hidden_states

        hidden_states = self.final_input(block_states, hidden_states)[0]
        hidden_states = self.norm(hidden_states).to(inputs_embeds.dtype)
        return inkling2_loop_modeling.MoeModelOutputWithPast(
            last_hidden_state=hidden_states,
            cache=None,
        )

    return forward


def apply_inkling2_patches() -> None:
    """Inkling 2's and Inkling-2-Mini's modules, each patched once."""
    _patch_module(inkling2_modeling, "Inkling2", ("SlidingDecoderLayer", "FullDecoderLayer"))
    message_residual = inkling2_loop_modeling.Inkling2LoopMessageAttentionResidual
    message_gate = inkling2_loop_modeling.Inkling2LoopMessageGate
    loop_text_model = inkling2_loop_modeling.Inkling2LoopTextModel
    already_patched = message_residual.forward is _message_attention_residual_forward
    if not already_patched:
        verify_upstream_parameters(
            message_residual.forward,
            ("self", "block_states", "partial_block_states", "loop_layer_idx"),
            "_message_attention_residual_forward",
        )
        verify_upstream_parameters(message_gate.forward, ("self", "hidden_states", "message"), "_message_gate_forward")
    _patch_module(
        inkling2_loop_modeling,
        "Inkling2Loop",
        ("SlidingDecoderLayer", "FullDecoderLayer", "SlidingLoopDecoderLayer", "FullLoopDecoderLayer"),
    )
    if not already_patched:
        patch_layer_forward(message_residual, _message_attention_residual_forward)
        patch_layer_forward(message_gate, _message_gate_forward)
        patch_layer_forward(loop_text_model, _loop_text_model_forward(loop_text_model.forward))
    # A later pass hands each looped layer its messages as an fp32 positional input, which one process keeps fp32. The
    # FSDP2 wrap's forward-input cast would round them to the run dtype at every looped layer, so it is left off.
    for name in ("SlidingLoopDecoderLayer", "FullLoopDecoderLayer"):
        setattr(getattr(inkling2_loop_modeling, f"Inkling2Loop{name}"), FP32_INTERLAYER_RESIDUAL_ATTR, True)
