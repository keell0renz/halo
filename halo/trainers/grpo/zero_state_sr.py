"""Model-agnostic zero-state Philox sub-ULP stochastic-rounding ``post_accumulate_grad_hook`` for Full-FT GRPO,
applying in-place BF16 RMS updates and freeing ``p.grad`` per parameter during reverse backward."""

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.env import ov_grpo_zero_state, ov_grpo_zero_state_override
from halo.kernels.lowp.stochastic_rounding import stochastic_rms_step_bf16_
from halo.runtime.ranks import is_global_main_process
from halo.trainers.grpo.in_engine.nvfp4_sr_hooks import has_trainable_nvfp4_banks

logger = logging.getLogger(__name__)


def log_bf16_zero_state_warning(model: nn.Module) -> None:
    """Log once on the main process when BF16 zero-state RMS-SR replaces AdamW."""
    if getattr(model, "_halo_zero_state_warned", False) or not is_global_main_process():
        return
    model._halo_zero_state_warned = True  # type: ignore[attr-defined]
    first_param = next(model.parameters(), None)
    total_gib = 0.0
    if first_param is not None and first_param.is_cuda and torch.cuda.is_available():
        total_gib = torch.cuda.get_device_properties(first_param.device).total_memory / (1024**3)
    resident_bytes = sum(p.numel() * p.element_size() for p in model.parameters() if not hasattr(p, "to_local"))
    trainable_elems = sum(p.numel() for p in model.parameters() if p.requires_grad and not hasattr(p, "to_local"))
    est_adamw_gib = (resident_bytes + trainable_elems * 8 + 24 * (1024**3)) / (1024**3)
    logger.warning(
        "When AdamW cannot fit (requires %.1f GiB > %.1f GiB GPU HBM), OV-GRPO updates use stateless "
        "RMS-normalized SGD with Philox BF16 stochastic rounding: param <- SR(param - lr * clamp(g / rms(g), -2, 2)). "
        "Pass --use_peft=true or HALO_OV_GRPO_ZERO_STATE=0 for stock AdamW.",
        est_adamw_gib,
        total_gib,
    )


def should_enable_zero_state_sr(model: nn.Module) -> bool:
    """Return True when explicitly requested, training full-parameter NVFP4 banks, or when Full-FT AdamW exceeds HBM."""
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
    resident_bytes = 0
    trainable_elems = 0
    for p in model.parameters():
        if not hasattr(p, "to_local"):
            resident_bytes += p.numel() * p.element_size()
            if p.requires_grad:
                trainable_elems += p.numel()
    est_adamw_bytes = resident_bytes + trainable_elems * 8 + 24 * (1024**3)
    return trainable_elems >= 8_000_000_000 and est_adamw_bytes > int(total_bytes * 0.85)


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
        logger.info(
            "Installed ZeroStatePhiloxSRController on %d trainable parameters using stateless RMS-normalized Philox SR updates (no AdamW moment buffers).",
            idx,
        )
