"""Fused Triton sink-carrying FlashAttention wiring for GptOss under ``flex_attention``."""

from __future__ import annotations

import functools
import inspect
import logging
from dataclasses import dataclass

import torch
import transformers.models.gpt_oss.modeling_gpt_oss as gpt_oss_modeling
from torch import nn

from halo.env import gptoss_triton_sink_attn
from halo.kernels.gptoss_sink_attn import gptoss_sink_flash_attention, warm_gptoss_sink_attn_kernels
from halo.models.attention.layout import attention_calls
from halo.models.attention.selection import effective_attn_implementation
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.segment_markers import positions_restart
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)

_GPTOSS_SINK_PATCH_ATTR = "_halo_gptoss_sink_attn_patched"


def apply_gpt_oss_patches() -> None:
    """Route uncached single-document GptOss ``flex_attention`` calls through fused Triton sink FlashAttention."""
    model_cls = gpt_oss_modeling.GptOssModel
    if getattr(model_cls.forward, _GPTOSS_SINK_PATCH_ATTR, False):
        return

    registry = gpt_oss_modeling.ALL_ATTENTION_FUNCTIONS
    if not isinstance(registry, _GptOssAttentionRegistry):
        gpt_oss_modeling.ALL_ATTENTION_FUNCTIONS = _GptOssAttentionRegistry(registry)

    original_forward = model_cls.forward
    signature = inspect.signature(original_forward)
    params = list(signature.parameters)
    if "attention_mask" not in params:
        raise RuntimeError(
            f"{model_cls.__qualname__}.forward takes {tuple(params)}, missing 'attention_mask'."
        )
    attn_mask_pos = params.index("attention_mask") - 1

    @functools.wraps(original_forward)
    def forward(self, *args, **kwargs):
        if gptoss_triton_sink_attn() and getattr(self.config, "_attn_implementation", None) == "flex_attention":
            bound = signature.bind_partial(self, *args, **kwargs)
            if _can_use_triton_sink_mask(self, bound.arguments):
                sink_mask = _Sink2DMask(bound.arguments.get("attention_mask"))
                new_mask = {
                    "full_attention": sink_mask,
                    "sliding_attention": sink_mask,
                }
                if 0 <= attn_mask_pos < len(args):
                    args = (*args[:attn_mask_pos], new_mask, *args[attn_mask_pos + 1 :])
                else:
                    kwargs = {**kwargs, "attention_mask": new_mask}
        return original_forward(self, *args, **kwargs)

    setattr(forward, _GPTOSS_SINK_PATCH_ATTR, True)
    patch_layer_forward(model_cls, forward)
    register_kernel_warmup(_warm_registered_gptoss_kernels)
    if is_global_main_process():
        logger.info("Patched GptOssModel with fused Triton sink-carrying FlashAttention for flex_attention")


def warm_gptoss_attention_kernels(
    model: nn.Module, *, dtype: torch.dtype, device: torch.device | None = None
) -> None:
    """Pre-compile GptOss Triton sink-attention kernels for ``model``'s local head geometry."""
    config = getattr(model, "config", None)
    if config is None or not torch.cuda.is_available() or not gptoss_triton_sink_attn():
        return
    if effective_attn_implementation(config) != "flex_attention":
        return
    if not any(isinstance(m, gpt_oss_modeling.GptOssAttention) for m in model.modules()):
        return
    if device is None:
        device = torch.device(f"cuda:{torch.cuda.current_device()}")
    for call in attention_calls(model):
        if call.head_dim == 64 and call.heads >= call.kv_heads and call.heads % call.kv_heads == 0:
            warm_gptoss_sink_attn_kernels(
                device,
                dtype=dtype,
                num_heads=call.heads,
                num_kv_heads=call.kv_heads,
                sliding_window=call.window or 128,
            )


# --- internal ---


@dataclass(frozen=True)
class _Sink2DMask:
    valid_mask: torch.Tensor | None


def _warm_registered_gptoss_kernels(model: nn.Module) -> None:
    param = next(model.parameters(), None)
    if param is None or not param.is_cuda:
        return
    dtype = param.dtype if param.dtype in (torch.bfloat16, torch.float16) else torch.bfloat16
    warm_gptoss_attention_kernels(model, dtype=dtype, device=param.device)


def _can_use_triton_sink_mask(model: nn.Module, arguments: dict) -> bool:
    if getattr(model.config, "head_dim", 64) != 64:
        return False
    if getattr(model.config, "output_attentions", False):
        return False
    extra_kwargs = arguments.get("kwargs") or {}
    if extra_kwargs.get("output_attentions", False):
        return False
    if float(getattr(model.config, "attention_dropout", 0.0) or 0.0) != 0.0:
        return False
    cache_val = arguments.get("cache", arguments.get("past_key_values"))
    if cache_val is not None or bool(arguments.get("use_cache")):
        return False
    sample = arguments.get("input_ids")
    if sample is None:
        sample = arguments.get("inputs_embeds")
    if sample is None or not sample.is_cuda:
        return False
    attn_mask = arguments.get("attention_mask")
    if attn_mask is not None and not (isinstance(attn_mask, torch.Tensor) and attn_mask.ndim == 2):
        return False
    pos_ids = arguments.get("position_ids")
    if pos_ids is not None and (pos_ids.ndim != 2 or positions_restart(pos_ids)):
        return False
    return all(
        type(layer.self_attn) is gpt_oss_modeling.GptOssAttention
        and getattr(layer.self_attn, "sinks", None) is not None
        for layer in model.layers
    )


class _GptOssAttentionRegistry:
    """Module-local view over ``ALL_ATTENTION_FUNCTIONS`` intercepting ``_Sink2DMask`` calls."""

    def __init__(self, inner):
        self._inner = inner

    def get_interface(self, impl, *args, **kwargs):
        fn = self._inner.get_interface(impl, *args, **kwargs)
        if impl != "flex_attention":
            return fn
        return _wrap_flex_interface(fn)

    def __getattr__(self, name):
        return getattr(self._inner, name)

    def __contains__(self, key):
        return key in self._inner

    def __getitem__(self, key):
        return self._inner[key]

    def __iter__(self):
        return iter(self._inner)

    def __len__(self):
        return len(self._inner)


def _wrap_flex_interface(fn):
    @functools.wraps(fn)
    def with_triton_sink_attn(
        module: nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attention_mask,
        *args,
        scaling: float | None = None,
        sliding_window: int | None = None,
        s_aux: torch.Tensor | None = None,
        **kwargs,
    ):
        if isinstance(attention_mask, _Sink2DMask) and s_aux is not None:
            scale = query.shape[-1] ** -0.5 if scaling is None else float(scaling)
            out = gptoss_sink_flash_attention(
                query,
                key,
                value,
                s_aux,
                attention_mask.valid_mask,
                scale,
                sliding_window,
            )
            return out, None
        return fn(
            module,
            query,
            key,
            value,
            attention_mask,
            *args,
            scaling=scaling,
            sliding_window=sliding_window,
            s_aux=s_aux,
            **kwargs,
        )

    return with_triton_sink_attn
