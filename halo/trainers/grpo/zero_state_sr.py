"""Model-agnostic 100% Full-FT zero-state Philox stochastic-rounding trainer hook.

Registers PyTorch ``post_accumulate_grad_hook`` on every trainable parameter so each parameter's gradient is
reduced (if DDP), applied in-place via unbiased BF16 Philox sub-ULP stochastic rounding
(``stochastic_rms_step_bf16_``), and immediately freed (``p.grad = None``) during reverse-order backward.

Peak gradient memory drops from ``O(num_params)`` (40–61 GiB) to ``O(single_param)`` (~0.3 GiB) and AdamW
optimizer state drops from ``120–183 GiB`` to ``0.0 GiB``, unlocking 100% Full-FT (zero frozen layers) online
GRPO for 20B–30B+ MoE models on a single 96 GiB RTX 6000 PRO GPU while preserving exact ``torch.autograd``
gradients across any Halo model family (Gemma 4, Qwen3-MoE, gpt-oss, etc.).

Builds on public MIT-licensed ``keell0renz/ov-grpo`` (https://github.com/keell0renz/ov-grpo).
"""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.env import env_flag
from halo.kernels.lowp.stochastic_rounding import stochastic_rms_step_bf16_

logger = logging.getLogger(__name__)


def ov_grpo_zero_state() -> bool:
    """Whether stateless BF16 Philox stochastic-rounding Full-FT updates are explicitly enabled."""
    return env_flag("HALO_OV_GRPO_ZERO_STATE", False)


def should_enable_zero_state_sr(model: nn.Module) -> bool:
    """Return True when explicitly requested or when Full-FT (>=10B trainable BF16 params) would OOM AdamW on <=120 GiB GPU."""
    if ov_grpo_zero_state():
        return True
    if not torch.cuda.is_available():
        return False
    first_param = next(model.parameters(), None)
    if first_param is None or not first_param.is_cuda:
        return False
    total_gib = torch.cuda.get_device_properties(first_param.device).total_memory / (1024**3)
    if total_gib > 120.0:
        return False
    trainable_elems = 0
    for p in model.parameters():
        if p.requires_grad and not hasattr(p, "to_local"):
            trainable_elems += p.numel()
    # >= 10B trainable params => AdamW FP32 states alone need >= 120 GiB (+ 40 GiB grads + 20 GiB weights).
    return trainable_elems >= 10_000_000_000


class ZeroStatePhiloxSRController:
    """In-place layerwise reverse-order Philox SR updater via ``register_post_accumulate_grad_hook``."""

    def __init__(self, model: nn.Module) -> None:
        self._model = model
        self._handles: list[Any] = []
        self._active = False
        self._sync_grads = False
        self._lr = 1e-5
        self._step_counter = 0
        self._grad_norm_sq: torch.Tensor | None = None
        self._num_params = 0
        self._install_hooks()

    def begin_step(self, *, lr: float, sync_grads: bool) -> None:
        """Arm reverse-order in-place Philox SR updates for the upcoming backward pass."""
        self._step_counter += 1
        self._lr = float(lr)
        self._sync_grads = bool(sync_grads)
        first_p = next(self._model.parameters(), None)
        dev = first_p.device if first_p is not None else torch.device("cuda")
        self._grad_norm_sq = torch.zeros((), device=dev, dtype=torch.float32)
        self._active = True

    def end_step(self) -> float:
        """Disarm hooks and return the exact L2 gradient norm accumulated across all updated parameters."""
        self._active = False
        if self._grad_norm_sq is None:
            return 0.0
        norm = float(self._grad_norm_sq.sqrt().item())
        self._grad_norm_sq = None
        return norm

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    # --- internal ---

    def _install_hooks(self) -> None:
        dist_active = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        idx = 0
        for p in self._model.parameters():
            if not p.requires_grad or hasattr(p, "to_local"):
                continue
            param_idx = idx
            idx += 1

            def _hook(param: torch.Tensor, _pidx: int = param_idx) -> None:
                if not self._active or param.grad is None:
                    return
                grad = param.grad
                if dist_active and self._sync_grads:
                    dist.all_reduce(grad, op=dist.ReduceOp.AVG)
                if self._grad_norm_sq is not None:
                    self._grad_norm_sq.add_(grad.float().square().sum())
                seed = 42 + self._step_counter * 104729 + _pidx * 97
                stochastic_rms_step_bf16_(param.data, grad.contiguous(), self._lr, seed)
                torch.autograd.graph.increment_version(param)
                param.grad = None

            self._handles.append(p.register_post_accumulate_grad_hook(_hook))
        self._num_params = idx
        logger.info("Installed ZeroStatePhiloxSRController on %d trainable parameters (0 MB AdamW state).", idx)
