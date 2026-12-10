"""Single-layer Factored-RMS NVFP4 Philox stochastic-rounding controller for 100% full-parameter updates over
packed ModelOpt NVFP4 expert banks (0.15 GiB/GPU state at 822B EP=8)."""

from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn

from halo.distributed.expert_parallel.moe_layer.expert_lora import model_has_expert_lora
from halo.distributed.expert_parallel.moe_layer.layer import EPFrozenBankMixin, EPMoELayerBase, named_ep_layers
from halo.env import muse_full_nvfp4_sr_enabled
from halo.kernels.lowp.stochastic_rounding import (
    FactoredRMSState,
    batched_sr_nvfp4_rms_step_,
    warm_stochastic_rounding_kernels,
)
from halo.runtime.ranks import is_global_main_process

logger = logging.getLogger(__name__)


def model_has_frozen_banks(model: nn.Module) -> bool:
    """Return True when ``model`` carries at least one EP layer holding packed NVFP4/MXFP8 expert banks."""
    return any(isinstance(layer, EPFrozenBankMixin) and layer.has_frozen_banks for _, layer in named_ep_layers(model))


def has_trainable_nvfp4_banks(model: nn.Module) -> bool:
    """Return True when ``model`` carries packed NVFP4 banks and full-parameter NVFP4 SR training is active."""
    if not muse_full_nvfp4_sr_enabled():
        return False
    if model_has_expert_lora(model):
        return False
    if hasattr(model, "peft_config"):
        return False
    return model_has_frozen_banks(model)


def ep_sharded_param_groups(model: nn.Module) -> dict[int, tuple[Any, int]]:
    """Map ``id(param)`` of EP-sharded expert parameters to ``(dp_group, dp_size)`` so EP-sharded params never
    all-reduce across distinct experts on sibling EP ranks."""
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


class NVFP4FactoredSRController:
    """Manages per-bank Factored row/col FP32 RMS state and per-layer in-place NVFP4 Philox SR updates."""

    def __init__(self, model: nn.Module, *, beta2: float = 0.99) -> None:
        self._beta2 = float(beta2)
        self._states: dict[tuple[int, str], FactoredRMSState] = {}
        self._bank_order: dict[tuple[int, str], int] = {}
        order = 0
        for _, ep_layer in named_ep_layers(model):
            if not isinstance(ep_layer, EPFrozenBankMixin) or not ep_layer.has_frozen_banks:
                continue
            for name in ep_layer.frozen_bank_names():
                bank = ep_layer.build_frozen_bank(name)
                if bank.quant_format != "nvfp4":
                    continue
                key = (id(ep_layer), name)
                self._states[key] = FactoredRMSState.zeros(
                    bank.num_experts,
                    bank.out_features,
                    bank.in_features,
                    device=bank.data.device,
                    beta2=self._beta2,
                )
                self._bank_order[key] = order
                order += 1
        if self._states:
            if torch.cuda.is_available():
                warm_stochastic_rounding_kernels()
            if is_global_main_process():
                logger.warning(
                    "NVFP4 Factored-RMS Philox SR engaged across %d packed expert banks (%.2f GiB/GPU row/col EMA "
                    "state, beta2=%.2f): updating packed E2M1+E4M3 weights directly in place without BF16 master "
                    "weights or AdamW first moments. Use muse-spark-open-822b-nvfp4-ep8-lora-rl.yaml for stock AdamW LoRA.",
                    len(self._states),
                    self.state_bytes / (1024**3),
                    self._beta2,
                )

    @property
    def num_banks(self) -> int:
        return len(self._states)

    @property
    def state_bytes(self) -> int:
        return sum(
            s.r_ema.numel() * s.r_ema.element_size() + s.c_ema.numel() * s.c_ema.element_size()
            for s in self._states.values()
        )

    def arm_layer(
        self,
        layer_mod: nn.Module,
        *,
        lr_zero: float,
        step_id: int,
        sync_grads: bool,
    ) -> Callable[[], None]:
        """Attach in-place NVFP4 SR gradient callbacks on any frozen-bank EP layer inside ``layer_mod``.

        Returns a cleanup callable that finalizes loop-path accumulated gradients and clears all callbacks.
        """
        if not self._states or lr_zero == 0.0:
            return _noop

        armed_layers: list[EPFrozenBankMixin] = []
        pending_loop_grads: list[tuple[EPMoELayerBase, str, torch.Tensor]] = []

        for mod in layer_mod.modules():
            if not isinstance(mod, EPFrozenBankMixin) or not mod.has_frozen_banks:
                continue
            armed_layers.append(mod)
            dp_group = getattr(mod.ep_config, "expert_replica_group", None)
            dp_ranks = getattr(mod.ep_config, "expert_replica_ranks", None)
            dp_size = len(dp_ranks) if dp_ranks else 1
            for name in mod.frozen_bank_names():
                key = (id(mod), name)
                state = self._states.get(key)
                if state is None:
                    continue
                order = self._bank_order[key]
                loop_buf: list[torch.Tensor | None] = [None]

                def _build_grad_callback(
                    _mod: EPMoELayerBase = mod,
                    _name: str = name,
                    _state: FactoredRMSState = state,
                    _order: int = order,
                    _dp_group: Any = dp_group,
                    _dp_size: int = dp_size,
                    _loop_buf: list[torch.Tensor | None] = loop_buf,
                ):
                    def _on_grad(payload: Any) -> None:
                        cur_bank = _mod.build_frozen_bank(_name)
                        if isinstance(payload, tuple):
                            # Per-expert loop path (CPU / ungrouped): accumulate into transient [E, N, K] buffer.
                            e_idx, grad_nk = payload
                            if _loop_buf[0] is None:
                                _loop_buf[0] = torch.zeros(
                                    (cur_bank.num_experts, cur_bank.out_features, cur_bank.in_features),
                                    device=cur_bank.data.device,
                                    dtype=torch.float32,
                                )
                                pending_loop_grads.append((_mod, _name, _loop_buf[0]))
                            _loop_buf[0][e_idx].add_(grad_nk.to(_loop_buf[0].dtype))
                            return
                        grad_enk: torch.Tensor = payload
                        _apply_nvfp4_sr_step(
                            cur_bank,
                            grad_enk,
                            _state,
                            lr_zero=lr_zero,
                            seed=0x7F4A_0000 ^ (step_id * 1000003) ^ (_order * 65537),
                            sync_grads=sync_grads,
                            dp_group=_dp_group,
                            dp_size=_dp_size,
                        )

                    return _on_grad

                mod.set_frozen_bank_grad_callback(name, _build_grad_callback())

        def _finalize_and_clear() -> None:
            for mod, name, grad_enk in pending_loop_grads:
                key = (id(mod), name)
                state = self._states[key]
                order = self._bank_order[key]
                dp_group = getattr(mod.ep_config, "expert_replica_group", None)
                dp_ranks = getattr(mod.ep_config, "expert_replica_ranks", None)
                dp_size = len(dp_ranks) if dp_ranks else 1
                _apply_nvfp4_sr_step(
                    mod.build_frozen_bank(name),
                    grad_enk,
                    state,
                    lr_zero=lr_zero,
                    seed=0x7F4A_0000 ^ (step_id * 1000003) ^ (order * 65537),
                    sync_grads=sync_grads,
                    dp_group=dp_group,
                    dp_size=dp_size,
                )
            pending_loop_grads.clear()
            for mod in armed_layers:
                mod.clear_frozen_bank_grad_callbacks()

        return _finalize_and_clear


# --- internal ---


def _noop() -> None:
    return None


@torch.no_grad()
def _apply_nvfp4_sr_step(
    bank: Any,
    grad_enk: torch.Tensor,
    state: FactoredRMSState,
    *,
    lr_zero: float,
    seed: int,
    sync_grads: bool,
    dp_group: Any,
    dp_size: int,
) -> None:
    if dp_size > 1 and dp_group is not None and dist.is_available() and dist.is_initialized():
        dist.all_reduce(grad_enk, op=dist.ReduceOp.SUM, group=dp_group)
        grad_enk.div_(float(dp_size))
    if state.r_ema.device != bank.data.device:
        state.r_ema = state.r_ema.to(bank.data.device)
        state.c_ema = state.c_ema.to(bank.data.device)
    batched_sr_nvfp4_rms_step_(
        bank.data,
        bank.scales,
        bank.global_scale,
        grad_enk.contiguous(),
        lr_step=lr_zero,
        seed=seed,
        factored_state=state,
    )
