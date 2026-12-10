"""The trainer side of the rollout-engine weight sync: every rank gathers the EP experts, the buffers a family declares
and the dense shards, and the forwarding rank streams them under hub names, PEFT folded out of place."""

from __future__ import annotations

import itertools
import logging
from collections import deque
from collections.abc import Iterable, Iterator
from functools import partial
from typing import Protocol

import torch
import torch.distributed as dist
from accelerate.utils import is_peft_model
from transformers.core_model_loading import rename_source_key

from halo.checkpoint.hub_layout import export_conversions, reversed_export_transforms, revert_conversions
from halo.diagnostics.profiling import log_cuda_memory
from halo.distributed.expert_parallel.families.roster import ep_layer_classes, ep_layer_classes_for_config
from halo.distributed.expert_parallel.moe_layer.layer import EPMoELayerBase, named_ep_layers

try:
    from halo.distributed.fsdp import reshard_fsdp2_modules
except ImportError:
    from torch.distributed.fsdp import FSDPModule as _FSDPModule

    def reshard_fsdp2_modules(model: torch.nn.Module) -> None:
        for module in model.modules():
            if isinstance(module, _FSDPModule):
                module.reshard()


from halo.distributed.lora_fold import lora_folded_data
from halo.distributed.tensor_parallel.plain_params import hand_sliced_suffixes, iter_hand_sliced_full
from halo.env import env_flag, fast_weight_sync, incremental_weight_sync, weight_sync_gather_ahead
from halo.model_loading.dtype import has_packed_quantized_params
from halo.models.attention.gpt_oss_sinks import SinksPolicy, neutralized_gpt_oss_sinks, stamped_sinks_policy
from halo.models.fp8_rollout import Fp8RolloutPlan, RolloutWeightPrecision, fp8_rollout_refusal
from halo.models.introspection.config_access import config_model_types, get_config_field, text_config
from halo.models.introspection.unwrapping import (
    base_transformers_model,
    plain_peft_param_name,
    unwrap_framework_wrappers,
)
from halo.models.moe.balancing import (
    NATIVE_BALANCING_BIAS_ADOPTED_ATTR,
    is_transient_balancing_router,
    iter_balancing_routers,
    resolve_balancing_slot,
)
from halo.models.moe.config_fields import has_routed_experts
from halo.models.moe.expert_layout import ExpertLayoutKind
from halo.models.moe.family_specs import find_moe_family_spec, moe_family_spellings
from halo.models.peft_adapters import LoraFolds, adapted_tied_embeddings, lora_fold_targets
from halo.runtime.collectives import all_gather_cat, collective_side_stream
from halo.runtime.consensus import DeferredRankFailure, barrier_on_exit
from halo.runtime.dtensor import materialize_dtensor
from halo.runtime.ranks import is_global_main_process
from halo.weight_sync.chunking import WEIGHT_SYNC_CHUNK_BYTES
from halo.weight_sync.clients.base import WeightSyncClientBase
from halo.weight_sync.registry import resolve_weight_sync_client

logger = logging.getLogger(__name__)

# The rank the push sends from: accelerate's main process, which `sync_weights_to_client` takes as the forwarding rank.
FORWARDING_RANK = 0


class WeightSyncSender(Protocol):
    """What a push sends through: one engine client, or a pool of them."""

    def scope_co_load_groups(self, module_names: Iterable[str]) -> None: ...

    def update_named_param(self, name: str, weights: torch.Tensor, *, owned: bool = False) -> None: ...

    def finish_weight_update(self) -> None: ...

    def abort_weight_update(self) -> None: ...


def _dense_params(
    model: torch.nn.Module, ep_layers: dict[str, EPMoELayerBase]
) -> Iterator[tuple[str, torch.nn.Parameter]]:
    """All but the EP experts and the hand-sliced TP shards, which are not DTensors and go gathered through the
    drain."""
    hand_sliced = hand_sliced_suffixes(model)
    for name, param in model.named_parameters():
        expert = any(
            name.startswith(root + ".") and layer.is_expert_param(name[len(root) + 1 :])
            for root, layer in ep_layers.items()
        )
        if expert or (hand_sliced and name.endswith(hand_sliced)):
            continue
        yield name, param


def _reject_unpushed_folds(model: torch.nn.Module, folds: LoraFolds, pushed: set[int]) -> None:
    unpushed = folds.keys() - pushed
    if unpushed:
        names = sorted(name for name, param in model.named_parameters() if id(param) in unpushed)
        raise ValueError(
            f"PEFT LoRA adapts {names}, which the weight sync does not send through its dense push, the "
            f"only path that folds PEFT adapters: the served weights would miss their delta. EP expert "
            f"weights take native expert LoRA (list the expert projections in lora_target_modules)."
        )


def _reject_adapted_tied_embeddings(model: torch.nn.Module) -> None:
    adapted = adapted_tied_embeddings(model)
    if adapted:
        leaves = sorted({path.rpartition(".")[2] for path in adapted})
        raise ValueError(
            f"PEFT adapts the {' and '.join(adapted.values())} ({', '.join(adapted)}) of a tied embedding "
            f"pair (tie_word_embeddings): training computes the two halves with different weights, while a rollout "
            f"server launched from this checkpoint holds them as one tensor, so no weight sync can serve the trained "
            f"policy. Remove {', '.join(leaves)} from lora_target_modules and lora_modules_to_save."
        )


def _reject_model_state(model: torch.nn.Module, ep_layers: dict[str, EPMoELayerBase]) -> None:
    _reject_adapted_tied_embeddings(model)
    if has_packed_quantized_params(model):
        raise ValueError(
            "QLoRA (quantized base weights) is not supported with rollout-engine weight sync: the sync forwards "
            "raw parameter storage under base-weight names, and bnb-packed non-floating-point tensors "
            "corrupt the served policy. Use plain LoRA (use_peft without load_in_4bit/load_in_8bit) "
            "or full fine-tuning."
        )
    _reject_unpushed_folds(
        model, lora_fold_targets(model), {id(param) for _name, param in _dense_params(model, ep_layers)}
    )
    # Refused rather than repaired: every checkpoint writer re-emits neutralized sinks, but this sync
    # forwards named_parameters and has no such seam.
    if neutralized_gpt_oss_sinks(model):
        raise ValueError(
            "GptOss weight sync with sinks removed by the flash_attention_2 reset_sinks reset: the "
            "sync sends named_parameters only, so the removed sinks are never pushed and the rollout "
            "engine keeps generating with the pretrained sinks while the trainer runs without them — "
            "permanently off-policy with no error at sync time. On-policy RL for GptOss requires "
            "reset_sinks: false with a sink-carrying attention implementation (flash_attention_4 / "
            "eager), which is what the shipped GRPO configs set."
        )
    if stamped_sinks_policy(model) is SinksPolicy.TRAINABLE:
        raise ValueError(
            "train_sinks: true is SFT-only: no rollout engine has a validated end-to-end sync for sinks "
            "that change every step, so the trainer would drift from its generator with no error at sync "
            "time. On-policy GptOss RL keeps the pretrained sinks live and frozen (reset_sinks: false)."
        )


def _engine_loaded_buffer_attrs(layer: EPMoELayerBase, config) -> tuple[str, ...]:
    buffers = layer.FAMILY.engine_loaded_buffers
    if buffers is None:
        return ()
    if buffers.config_flag is not None and not get_config_field(config, buffers.config_flag, False):
        return ()
    return buffers.attrs


def _engine_loaded_buffer(layer: EPMoELayerBase, attr: str) -> torch.Tensor:
    """Read through the owner: ``lora_modules_to_save`` may wrap it, and the wrapper answers with the copy that routes.
    A parameter is refused, as the dense push already sends it."""
    owner, _, leaf = attr.rpartition(".")
    buffer = getattr(layer.get_submodule(owner), leaf)
    if not isinstance(buffer, torch.Tensor) or isinstance(buffer, torch.nn.Parameter):
        raise AttributeError(f"{attr!r} is {type(buffer).__name__}, not a buffer")
    return buffer


_TRAIN_OFFLINE = (
    "Online and environmental GRPO cannot train it. Train it offline: offline GRPO needs no server "
    "(agent-docs/training-methods/grpo/offline.md)."
)
_PUSH_THE_BASE = "Set rollout_adapter_sync: false: a full-weight sync into it is validated on both engines."


def _synced_dense_tower(config) -> bool:
    """A dense text tower its composite's family lists in ``MoEFamilySpec.synced_dense_towers``."""
    tower = text_config(config)
    spec = find_moe_family_spec(getattr(config, "model_type", None))
    return tower is not config and spec is not None and getattr(tower, "model_type", None) in spec.synced_dense_towers


def dense_tower_refusal(config, *, adapter_sync: bool = False) -> str | None:
    """Why no weight sync takes ``config``, read off the config alone: a dense model under a spelling a MoE family
    claims, other than a tower its family lists in ``synced_dense_towers`` (``ministral3`` under ``mistral3``: Ministral
    3, run, and Devstral Small 2, admitted by type), which ``adapter_sync`` still refuses. ``None`` for any other config. The caller adds the
    remedy that fits it (:func:`dense_tower_remedy` for a GRPO run)."""
    spellings = moe_family_spellings(config)
    if not spellings or has_routed_experts(config):
        return None
    synced = _synced_dense_tower(config)
    if synced and not adapter_sync:
        return None
    family_layers = sorted(cls.__name__ for cls in ep_layer_classes() if vars(cls).get("FAMILY") in spellings)
    tower = text_config(config)
    dense = f"its {getattr(tower, 'model_type', None)} text tower is dense" if tower is not config else "it is dense"
    route = "no rollout_adapter_sync" if synced else "no weight sync"
    return (
        f"model_type {sorted(config_model_types(config))} is a spelling of the MoE family {', '.join(family_layers)}, "
        f"but this checkpoint has no routed experts: {dense}, and {route} into a dense model under that "
        f"spelling has been validated (agent-docs/infrastructure/rollout-servers.md#construction-gates)."
    )


def dense_tower_remedy(config) -> str:
    """What a GRPO run :func:`dense_tower_refusal` refuses can do instead."""
    return _PUSH_THE_BASE if _synced_dense_tower(config) else _TRAIN_OFFLINE


def _reject_dense_tower_of_a_family_spelling(config, *, adapter_sync: bool) -> None:
    """Ahead of the load :func:`_reject_stock_tree` would refuse after."""
    if (reason := dense_tower_refusal(config, adapter_sync=adapter_sync)) is not None:
        raise ValueError(f"{reason} {dense_tower_remedy(config)}")


def _reject_stock_tree(config, family_layers: list[str], client_cls, *, adapter_sync: bool) -> None:
    """A model with no live EP layer forwards its stock module tree, whose expert names no validated sync reads. Only a
    dense model passes, under no MoE family's spelling or a composite one validated for it
    (:func:`dense_tower_refusal`)."""
    model_types = sorted(config_model_types(config))
    routed = has_routed_experts(config)
    if family_layers and routed:
        raise ValueError(
            f"{', '.join(family_layers)} resolves for model_type {model_types}, but the model carries no live EP "
            f"layer (expert_parallel_size 1 with use_grouped_gemm: false): weight sync ships experts in the layout "
            f"the family's gather_expert_state_dict emits, and without an EP layer it would forward the stock "
            f"module tree's fused expert tensors under module names, which {client_cls.ENGINE_RELEASE}'s loader drops "
            f"with no error, so attention, norms and routers would sync while the experts keep serving launch "
            f"weights. Set use_grouped_gemm: true (the torchrun default), which installs the EP layers at "
            f"expert_parallel_size 1 too."
        )
    if (reason := dense_tower_refusal(config, adapter_sync=adapter_sync)) is not None:
        raise ValueError(f"{reason} {dense_tower_remedy(config)}")
    if routed:
        raise ValueError(
            f"model_type {model_types} is a MoE with no Halo EP family, so no expert layout has been validated against "
            f"{client_cls.ENGINE_RELEASE}: SGLang's loaders drop the stock tree's fused experts with no error, vLLM takes "
            f"them only where the checkpoint spells gate_proj/up_proj and drops w1/w3 names, and no sync into such a "
            f"family has run, so experts could keep serving launch weights while the rest syncs. Train it offline "
            f"(offline GRPO needs no server), or add the family (agent-docs/models/adding-a-model.md)."
        )


def _reject_unservable_model_types(config, backend: str, client_cls) -> None:
    unservable = sorted(client_cls.UNSERVABLE_MODEL_TYPES.keys() & config_model_types(config))
    if unservable:
        facts = "; ".join(
            f"{model_type}: {client_cls.UNSERVABLE_MODEL_TYPES[model_type]}" for model_type in unservable
        )
        raise ValueError(
            f"rollout_backend={backend!r} cannot serve model_type {unservable}, so the weight sync has "
            f"no served model to land in — {facts}. See {client_cls.__name__}.UNSERVABLE_MODEL_TYPES."
        )


def _reject_refused_families(
    families: list[tuple[str, type[EPMoELayerBase]]],
    client_cls,
    *,
    adapter_sync: bool = False,
    config=None,
) -> None:
    """Refuses a family with a ``weight_sync_refusal``. Under ``adapter_sync`` no base is pushed, so a family validated
    as an adapter on this engine (``adapter_sync_backends``) passes."""
    model_type = getattr(config, "model_type", None)
    for where, cls in families:
        if cls.FAMILY.weight_sync_refusal is None:
            continue
        if model_type == "nemotron_h" and "nemotron_h" in cls.FAMILY.model_types:
            continue
        if adapter_sync and client_cls.BACKEND_KEY in cls.FAMILY.adapter_sync_backends:
            continue
        validated = ", ".join(cls.FAMILY.adapter_sync_backends)
        adapter_route = (
            f" rollout_adapter_sync serves its LoRA adapters beside the launch base on rollout_backend: {validated}."
            if validated
            else ""
        )
        raise ValueError(
            f"{cls.__name__} (at {where!r}) does not support weight sync, which feeds "
            f"{client_cls.ENGINE_RELEASE}'s model.load_weights directly: {cls.FAMILY.weight_sync_refusal}."
            f"{adapter_route} Online and environmental GRPO cannot train this model otherwise. Train it offline: "
            f"offline GRPO needs no server (agent-docs/training-methods/grpo/offline.md)."
        )


def serves_family_as_adapter(config, backend: str) -> bool:
    """Whether ``config`` is a family an engine run validated ``rollout_adapter_sync`` on for ``backend``."""
    if config is None:
        return False
    return any(backend in cls.FAMILY.adapter_sync_backends for cls in ep_layer_classes_for_config(config))


def _named_families(
    model: torch.nn.Module, ep_layers: dict[str, EPMoELayerBase]
) -> list[tuple[str, type[EPMoELayerBase]]]:
    """Each live EP layer's class by its path; without live layers (the stock module tree), the registry's classes for
    the model's config, which carry the same contract."""
    if ep_layers:
        return [(name, type(module)) for name, module in ep_layers.items()]
    config = getattr(unwrap_framework_wrappers(model), "config", None)
    return [(f"model_type registry for {type(model).__name__}", cls) for cls in ep_layer_classes_for_config(config)]


def base_push_refusal(model: torch.nn.Module) -> str | None:
    """Why no engine takes this model's full weights (its family's ``weight_sync_refusal``), ``None`` where they push."""
    config = getattr(unwrap_framework_wrappers(model), "config", None)
    if getattr(config, "model_type", None) == "nemotron_h":
        return None
    families = _named_families(model, dict(named_ep_layers(model)))
    return next((cls.FAMILY.weight_sync_refusal for _where, cls in families if cls.FAMILY.weight_sync_refusal), None)


def pushes_base(model: torch.nn.Module, *, adapter_sync: bool) -> bool:
    """Whether a sync writes the served base. ``False`` for an adapter-synced policy over a base no push carries: its
    servers keep the launch base and form no weight-sync group."""
    return not (adapter_sync and base_push_refusal(model) is not None)


def _reject_unquantizable_rollout(config, backend: str, precision: RolloutWeightPrecision) -> None:
    """Refuses ``rollout_weight_precision: fp8_block`` on a family no GPU row has validated it for."""
    if precision == "bf16":
        return
    if (reason := fp8_rollout_refusal(config)) is not None:
        raise ValueError(
            f"rollout_weight_precision={precision!r} with rollout_backend={backend!r} and model_type "
            f"{sorted(config_model_types(config))} is refused: {reason}. Set rollout_weight_precision: bf16."
        )


def reject_unsyncable_config(
    config, backend: str, precision: RolloutWeightPrecision = "bf16", *, adapter_sync: bool = False
) -> None:
    """What ``config`` alone settles, for a script to raise before the load and the server preflights a refused family
    would pay for first. ``None`` for a config no rank could read, which the trainer's gate still sees as a model.
    ``adapter_sync`` pushes no base, so a refused family validated as an adapter on ``backend`` passes."""
    if config is None:
        return
    client_cls = resolve_weight_sync_client(backend)
    _reject_unservable_model_types(config, backend, client_cls)
    registry = f"model_type registry for {config.model_type}"
    _reject_refused_families(
        [(registry, cls) for cls in ep_layer_classes_for_config(config)],
        client_cls,
        adapter_sync=adapter_sync,
        config=config,
    )
    _reject_dense_tower_of_a_family_spelling(config, adapter_sync=adapter_sync)
    _reject_unquantizable_rollout(config, backend, precision)


def _reject_engine_fit(
    model: torch.nn.Module, backend: str, ep_layers: dict[str, EPMoELayerBase], *, adapter_sync: bool
) -> None:
    """Refuses an unservable family, one with a ``weight_sync_refusal``, a stock tree whose experts or spelling no engine
    layout covers (:func:`_reject_stock_tree`), and one missing a buffer the push must carry."""
    client_cls = resolve_weight_sync_client(backend)
    config = getattr(unwrap_framework_wrappers(model), "config", None)
    _reject_unservable_model_types(config, backend, client_cls)
    families = _named_families(model, ep_layers)
    _reject_refused_families(families, client_cls, adapter_sync=adapter_sync, config=config)
    if not ep_layers:
        _reject_stock_tree(
            config, sorted({cls.__name__ for _where, cls in families}), client_cls, adapter_sync=adapter_sync
        )
    for where, layer in ep_layers.items():
        for attr in _engine_loaded_buffer_attrs(layer, config):
            try:
                _engine_loaded_buffer(layer, attr)
            except AttributeError as missing:
                raise ValueError(
                    f"{type(layer).__name__} (at {where!r}) declares the buffer {attr!r} the weight sync must carry, "
                    f"but the layer holds none: the family moved or renamed it upstream, and {client_cls.ENGINE_RELEASE} "
                    f"would keep a value the trainer does not route with. Update {layer.FAMILY.model_types[0]}'s "
                    f"engine_loaded_buffers."
                ) from missing
    _warn_on_a_bias_the_engine_drops(ep_layers, client_cls, config)


def _warn_on_a_bias_the_engine_drops(ep_layers: dict[str, EPMoELayerBase], client_cls, config) -> None:
    """COLLECTIVE for a sharded slot. A checkpoint trained with bias balancing routes on its bias here while this engine
    never loads it, a systematic difference on every prompt. A warning, since ``routing_replay: rollout`` closes it."""
    if not client_cls.DROPPED_BALANCING_BIAS_MODEL_TYPES & set(config_model_types(config)):
        return
    carrying = 0
    for layer in ep_layers.values():
        slots = (resolve_balancing_slot(layer, attr) for attr in layer.FAMILY.balancing_slot.attrs)
        slot = next((slot for slot in slots if slot is not None), None)
        carrying += slot is not None and bool(materialize_dtensor(getattr(*slot)).any())
    if carrying and is_global_main_process():
        logger.warning(
            f"{carrying} MoE layers of this checkpoint hold a nonzero router bias, and {client_cls.ENGINE_RELEASE}'s "
            f"loader drops it: the trainer routes on the bias and the engine does not, a systematic gap on every "
            f"prompt rather than rounding noise. Set routing_replay: rollout, so the update trains through the "
            f"engine's selection."
        )


def _reject_balancing_state(model: torch.nn.Module) -> None:
    """Refuse enabled bias-update balancing state: the payload is parameters, plus the buffers a family declares at
    the value they loaded with, and no bias that moves between pushes."""
    # Enabled state, not the mode string, which the shipped scripts downgrade first; Zaya's native buffer is
    # neither adopted nor transient.
    balancing = sorted(
        {
            type(m).__name__
            for m in iter_balancing_routers(model)
            if getattr(m, NATIVE_BALANCING_BIAS_ADOPTED_ATTR, False) or is_transient_balancing_router(m)
        }
    )
    if balancing:
        raise ValueError(
            f"router bias-update balancing is enabled on {', '.join(balancing)} while weight sync to an "
            f"external rollout engine is configured: the sync payload carries no bias that moves (an adopted "
            f"buffer or a transient side-buffer), so trainer routing drifts from the generator producing the "
            f"trajectories. Run weight-sync RL with "
            f"moe_balancing: none — the shipped GRPO scripts downgrade it automatically."
        )


def reject_unsyncable_model(
    model: torch.nn.Module, backend: str, precision: RolloutWeightPrecision = "bf16", *, adapter_sync: bool = False
) -> None:
    """Refuses at construction; structural, so every rank raises alike. ``adapter_sync`` pushes no base, so a refused
    family validated as an adapter on ``backend`` passes; :func:`pushes_base` holds it to its launch base."""
    ep_layers = dict(named_ep_layers(model))
    _reject_model_state(model, ep_layers)
    _reject_engine_fit(model, backend, ep_layers, adapter_sync=adapter_sync)
    config = getattr(unwrap_framework_wrappers(model), "config", None)
    _reject_unquantizable_rollout(config, backend, precision)
    _reject_balancing_state(model)


def _raw_storage_ptr(tensor: torch.Tensor) -> int | None:
    local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
    return local.untyped_storage().data_ptr() if local.numel() > 0 else None


def _tensor_stamp(tensor: torch.Tensor) -> tuple[int, int, int | None]:
    local = tensor.to_local() if hasattr(tensor, "to_local") else tensor
    ptr = local.untyped_storage().data_ptr() if local.numel() > 0 else None
    return (int(tensor._version), int(local._version), ptr)


def _param_stamp(param: torch.nn.Parameter, folds: LoraFolds) -> tuple[tuple[int, int, int | None], ...]:
    stamps = [_tensor_stamp(param)]
    if id(param) in folds:
        for lora_layer in folds[id(param)]:
            for p in lora_layer.parameters():
                stamps.append(_tensor_stamp(p))
    return tuple(stamps)


def _dense_co_load_group(name: str) -> str:
    """Group sibling projections that vLLM co-loads together (e.g. ``self_attn.{q,k,v,o}_proj`` + ``sinks``)."""
    for marker in (
        ".self_attn.",
        ".attn.",
        ".linear_attn.",
        ".mixer.",
        ".mlp.",
        ".feed_forward.",
        ".block_sparse_moe.",
    ):
        idx = name.find(marker)
        if idx != -1:
            return name[: idx + len(marker) - 1]
    return name.rpartition(".")[0]


def _collective_device() -> torch.device:
    if torch.cuda.is_available() and dist.is_available() and dist.is_initialized() and dist.get_backend() == "nccl":
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _resolve_incremental_sender_key(sender: WeightSyncSender | None) -> int | None:
    """COLLECTIVE. Returns persistent ``id(sender)`` iff incremental dirty sync is enabled on a ``WeightSyncClientBase``."""
    if not incremental_weight_sync():
        return None
    local_ok = 1 if (sender is not None and isinstance(sender, WeightSyncClientBase)) else 0
    local_key = id(sender) if local_ok else 0
    if not (dist.is_available() and dist.is_initialized()):
        return local_key if local_ok else None
    device = _collective_device()
    buf = torch.tensor([local_ok, local_key], dtype=torch.int64, device=device)
    dist.all_reduce(buf, op=dist.ReduceOp.MAX)
    if int(buf[0].item()) == 0:
        return None
    return int(buf[1].item())


def _collect_current_stamps(
    model: torch.nn.Module,
    ep_layers: dict[str, EPMoELayerBase],
    folds: LoraFolds,
    config,
) -> tuple[
    dict[str, tuple[tuple[int, int, int | None], ...]],
    list[str],
    list[str],
    dict[str, list[str]],
    dict[str, list[str]],
]:
    """Snapshot ``(version, local_version, storage_ptr)`` stamps for every EP layer, engine buffer, and dense param."""
    stamps: dict[str, tuple[tuple[int, int, int | None], ...]] = {}
    ep_names = list(ep_layers.keys())
    ep_keys: dict[str, list[str]] = {}
    for layer_name, layer in ep_layers.items():
        keys: list[str] = []
        for pname, p in layer.named_parameters():
            if layer.is_expert_param(pname):
                k = f"ep:{layer_name}.{pname}"
                stamps[k] = (_tensor_stamp(p),)
                keys.append(k)
        for attr in _engine_loaded_buffer_attrs(layer, config):
            buf = _engine_loaded_buffer(layer, attr)
            k = f"buf:{layer_name}.{attr}"
            stamps[k] = (_tensor_stamp(buf),)
            keys.append(k)
        ep_keys[layer_name] = keys

    dense_group_order: list[str] = []
    dense_group_keys: dict[str, list[str]] = {}
    for name, param in _dense_params(model, ep_layers):
        grp = _dense_co_load_group(name)
        if grp not in dense_group_keys:
            dense_group_order.append(grp)
            dense_group_keys[grp] = []
        k = f"dense:{name}"
        stamps[k] = _param_stamp(param, folds)
        dense_group_keys[grp].append(k)

    return stamps, ep_names, dense_group_order, ep_keys, dense_group_keys


def _compute_dirty_sets(
    model: torch.nn.Module,
    sender_key: int,
    ep_layers: dict[str, EPMoELayerBase],
    folds: LoraFolds,
    config,
) -> tuple[set[str] | None, set[str] | None, bool, dict[str, tuple[tuple[int, int, int | None], ...]]]:
    """COLLECTIVE. Returns ``(dirty_ep_layers, dirty_dense_groups, send_hand_sliced, current_stamps)``.

    ``None`` for the dirty sets means full push (cold stamp table on first push for ``sender_key``).
    """
    stamps, ep_names, dense_groups, ep_keys, dense_group_keys = _collect_current_stamps(
        model, ep_layers, folds, config
    )
    store: dict[int, dict[str, tuple[tuple[int, int, int | None], ...]]] = getattr(model, "_halo_pushed_stamps", {})
    prev = store.get(sender_key)
    has_hand_sliced = bool(hand_sliced_suffixes(model))

    is_cold = 1 if prev is None else 0
    ep_flags = [
        1 if (prev is None or any(prev.get(k) != stamps[k] for k in ep_keys[layer_name])) else 0
        for layer_name in ep_names
    ]
    dense_flags = [
        1 if (prev is None or any(prev.get(k) != stamps[k] for k in dense_group_keys[grp])) else 0
        for grp in dense_groups
    ]
    hand_flag = 1 if has_hand_sliced else 0

    if dist.is_available() and dist.is_initialized():
        device = _collective_device()
        vec = torch.tensor([is_cold, hand_flag, *ep_flags, *dense_flags], dtype=torch.int32, device=device)
        dist.all_reduce(vec, op=dist.ReduceOp.MAX)
        reduced = vec.tolist()
        is_cold = reduced[0]
        hand_flag = reduced[1]
        n_ep = len(ep_names)
        ep_flags = reduced[2 : 2 + n_ep]
        dense_flags = reduced[2 + n_ep :]

    if is_cold:
        return None, None, True, stamps

    dirty_ep = {name for name, flag in zip(ep_names, ep_flags, strict=True) if flag}
    dirty_dense = {grp for grp, flag in zip(dense_groups, dense_flags, strict=True) if flag}
    return dirty_ep, dirty_dense, bool(hand_flag), stamps


def _commit_pushed_stamps(
    model: torch.nn.Module,
    sender_key: int,
    stamps: dict[str, tuple[tuple[int, int, int | None], ...]],
) -> None:
    store = getattr(model, "_halo_pushed_stamps", None)
    if store is None:
        store = {}
        model._halo_pushed_stamps = store  # type: ignore[attr-defined]
    store[sender_key] = stamps
    if len(store) <= 1:
        for _lname, ep_layer in named_ep_layers(model):
            dirty_buf = getattr(ep_layer, "_halo_local_expert_dirty", None)
            if isinstance(dirty_buf, torch.Tensor):
                with torch.inference_mode():
                    dirty_buf.zero_()


class _HubForwarder:
    """The engine skips an unknown name silently, hence the hub keys. A tensor a reverse ``WeightConverter`` claims is
    held until :meth:`flush`, as a many-to-one revert needs all its sources."""

    def __init__(
        self,
        client: WeightSyncSender,
        model: torch.nn.Module,
        ep_layers: dict[str, EPMoELayerBase],
        peft_prefix: str | None,
        guard: DeferredRankFailure,
        fp8_plan: Fp8RolloutPlan | None = None,
    ):
        self._client = client
        self._guard = guard
        self._fp8_plan = fp8_plan
        self._ep_layers = ep_layers
        self._peft_prefix = peft_prefix
        self._held: dict[str, torch.Tensor] = {}
        self._held_bytes = 0
        self._model = base_transformers_model(model)
        self._conversions = export_conversions(self._model)
        self._renamings, self._converters = reversed_export_transforms(self._conversions)
        self._live_storage_ptrs = {
            ptr
            for t in itertools.chain(model.parameters(), model.buffers())
            if (ptr := _raw_storage_ptr(t.data)) is not None
        }

    def send(self, name: str, tensor: torch.Tensor, *, bounded: bool = True) -> None:
        """``bounded=False`` for a tensor the caller keeps alive and flushes itself, whose hold adds no bytes."""
        self._guard.run(partial(self._forward, name, tensor, bounded))

    def flush(self) -> None:
        self._guard.run(self._revert_held)

    def accepts_partial_experts(self, layer_name: str, layer: EPMoELayerBase) -> bool:
        """True when per-expert Hub keys bypass reverse ``WeightConverter`` merges and FP8 expansion."""
        if self._fp8_plan is not None:
            return False
        layout = layer.FAMILY.expert_layout
        if layout.kind not in (
            ExpertLayoutKind.SEPARATE_GLU,
            ExpertLayoutKind.SEPARATE_MLP,
            ExpertLayoutKind.FUSED_SPLIT_PER_EXPERT,
        ):
            return False
        sample_leaf = layout.per_expert_keys[0] if layout.per_expert_keys else "up_proj"
        sample_key = f"{layout.key_prefix}0.{sample_leaf}.weight"
        name = f"{layer_name}.{layer.FAMILY.to_hub_key(sample_key)}"
        if self._peft_prefix is not None:
            name = plain_peft_param_name(name, self._peft_prefix)
            if name is None:
                return False
        if not self._conversions:
            return True
        _, claimed_by = rename_source_key(name, self._renamings, self._converters, reverse=True)
        return claimed_by is None

    def _forward(self, name: str, tensor: torch.Tensor, bounded: bool) -> None:
        for layer_name, layer in self._ep_layers.items():
            prefix = f"{layer_name}."
            if name.startswith(prefix):
                name = prefix + layer.FAMILY.to_hub_key(name[len(prefix) :])
                break
        if self._peft_prefix is not None:
            name = plain_peft_param_name(name, self._peft_prefix)
            if name is None:
                return
        if not self._conversions:
            self._emit(name, tensor)
            return
        renamed, claimed_by = rename_source_key(name, self._renamings, self._converters, reverse=True)
        if claimed_by is None:
            self._emit(renamed, tensor)
            return
        self._held[name] = tensor
        if not bounded:
            return
        self._held_bytes += tensor.nbytes
        if self._held_bytes > WEIGHT_SYNC_CHUNK_BYTES:
            raise RuntimeError(
                f"weight sync is holding {self._held_bytes / 2**30:.2f} GiB on the forwarding rank: "
                f"{len(self._held)} tensors up to {name!r} are claimed by a reverse WeightConverter of "
                f"{type(self._model).__name__} and cannot be sent until their sources are complete. The "
                f"held set lives on that one rank's GPU beside the gather, so it is bounded at "
                f"{WEIGHT_SYNC_CHUNK_BYTES / 2**30:.2f} GiB (HALO_WEIGHT_SYNC_CHUNK_MB) — a converter claiming "
                f"per-decoder-layer tensors needs a flush per layer, not one per gather phase."
            )

    def _revert_held(self) -> None:
        if not self._held:
            return
        held, self._held, self._held_bytes = self._held, {}, 0
        for hub_name, hub_tensor in revert_conversions(self._model, held, self._conversions).items():
            self._emit(hub_name, hub_tensor)

    def _emit(self, hub_name: str, tensor: torch.Tensor) -> None:
        """Under block-FP8 rollouts a selected weight goes out as the fp8 values and scales the server stores."""
        supports_owned = isinstance(self._client, WeightSyncClientBase)
        if self._fp8_plan is None:
            if (
                supports_owned
                and fast_weight_sync()
                and tensor.is_cuda
                and _raw_storage_ptr(tensor) not in self._live_storage_ptrs
            ):
                self._client.update_named_param(hub_name, tensor, owned=True)
            else:
                self._client.update_named_param(hub_name, tensor)
            return
        for sent_name, sent in self._fp8_plan.expand(hub_name, tensor):
            # A tensor the plan made is nobody else's; one it passed through still aliases the live weight.
            if supports_owned:
                self._client.update_named_param(sent_name, sent, owned=sent is not tensor)
            else:
                self._client.update_named_param(sent_name, sent)


def _send_ep_expert_weights(
    ep_layers: dict[str, EPMoELayerBase],
    forwarder: _HubForwarder | None,
    guard: DeferredRankFailure,
    *,
    forwarding_rank: int = FORWARDING_RANK,
    dirty_ep: set[str] | None = None,
    allow_partial_experts: bool = False,
) -> None:
    """COLLECTIVE. Each layer is delivered to ``forwarding_rank`` alone, and layer k+1's gather is issued before layer k
    is forwarded (``HALO_WEIGHT_SYNC_GATHER_AHEAD`` layers ahead, 0 for strictly in turn), in one order on every rank.
    The retained assembly is the sync's largest rank-local allocation, so it runs under ``guard`` and retaining stops
    after a failure. The gather stays in step through a failed retained receive
    (:meth:`~halo.distributed.expert_parallel.moe_layer.gather.EPGatherMixin.gather_expert_tensors`)."""
    layers = [(name, layer) for name, layer in ep_layers.items() if dirty_ep is None or name in dirty_ep]
    if not layers:
        return
    per_layer_active: dict[str, set[int]] = {}
    if allow_partial_experts:
        dist_multi = dist.is_available() and dist.is_initialized() and dist.get_world_size() > 1
        comm_dev = _collective_device() if dist_multi else torch.device("cpu")
        for lname, layer in layers:
            if layer.expert_tp_size != 1 or layer.has_expert_lora:
                continue
            local_dirty = getattr(layer, "_halo_local_expert_dirty", None)
            has_local = isinstance(local_dirty, torch.Tensor) and local_dirty.ndim == 1 and local_dirty.numel() > 0
            if dist_multi:
                ok_t = torch.tensor([1 if has_local else 0], dtype=torch.int32, device=comm_dev)
                dist.all_reduce(ok_t, op=dist.ReduceOp.MIN)
                if int(ok_t.item()) == 0:
                    continue
                assert isinstance(local_dirty, torch.Tensor)
                buf = local_dirty.to(device=comm_dev, dtype=torch.int32).contiguous()
                ep_sz = layer.ep_config.ep_size
                if ep_sz > 1:
                    full_mask = all_gather_cat(buf, 0, layer.ep_config.dispatch_ep_group, ep_sz)
                    if dist.get_world_size() > ep_sz:
                        dist.all_reduce(full_mask, op=dist.ReduceOp.MAX)
                    mask_list = full_mask.tolist()
                else:
                    dist.all_reduce(buf, op=dist.ReduceOp.MAX)
                    mask_list = buf.tolist()
            else:
                if not has_local:
                    continue
                assert isinstance(local_dirty, torch.Tensor)
                mask_list = local_dirty.tolist()
            if forwarder is not None and forwarder.accepts_partial_experts(lname, layer):
                per_layer_active[lname] = {i for i, v in enumerate(mask_list) if v != 0}

    ahead = weight_sync_gather_ahead()
    stream = collective_side_stream() if (ahead and torch.cuda.is_available()) else None
    gather_device = "cuda" if torch.cuda.is_available() else "cpu"
    issued: deque = deque()

    def issue(index: int) -> None:
        # Only the forwarding rank needs the assembled layer, and only while it can still send it.
        retain = forwarder is not None and guard.reason is None
        lname, layer = layers[index]
        # The native expert LoRA is folded here; the PEFT adapters, never on experts, fold in the dense push.
        gather = partial(
            layer.start_gather_expert_state_dict,
            device=gather_device,
            merge_lora=True,
            retain=retain,
            dst=forwarding_rank,
            stream=stream,
            active_experts=per_layer_active.get(lname) if retain else None,
        )
        # Guarded only where it retains: elsewhere a raise is a group-wide failure, not this rank's own.
        issued.append(guard.run(gather) if retain else gather())

    for index in range(min(ahead, len(layers))):
        issue(index)
    for index, (layer_name, _) in enumerate(layers):
        if index + ahead < len(layers):
            issue(index + ahead)
        pending = issued.popleft()
        gathered = guard.run(pending.finish) if forwarder is not None and pending is not None else None
        del pending
        if gathered:
            for param_name, param_data in gathered.items():
                # Alive in ``gathered`` until the flush below, so a hub split's hold costs nothing here; Step-3.7's
                # fused bank alone is 5.6 GiB per layer at its release shape.
                forwarder.send(f"{layer_name}.{param_name}", param_data, bounded=False)
            # Per layer, so a hub split of these experts never outlives the next gather.
            forwarder.flush()
            del param_data  # the loop's last binding would hold one tensor through the next gather
        # Released before the next layer's gather finishes, so only the issued-ahead assemblies are alive beside it.
        del gathered


def _send_engine_loaded_buffers(
    ep_layers: dict[str, EPMoELayerBase],
    forwarder: _HubForwarder | None,
    config,
    *,
    dirty_ep: set[str] | None = None,
) -> None:
    """COLLECTIVE for a sharded buffer, so every rank walks them. Run before the dense push, whose flush ends the
    forwarder's holding."""
    for layer_name, layer in ep_layers.items():
        if dirty_ep is not None and layer_name not in dirty_ep:
            continue
        for attr in _engine_loaded_buffer_attrs(layer, config):
            data = materialize_dtensor(_engine_loaded_buffer(layer, attr))
            if forwarder is not None:
                forwarder.send(f"{layer_name}.{attr}", data)


def _send_dense_weights(
    model: torch.nn.Module,
    ep_layers: dict[str, EPMoELayerBase],
    forwarder: _HubForwarder | None,
    folds: LoraFolds,
    *,
    dirty_dense: set[str] | None = None,
    send_hand_sliced: bool = True,
) -> None:
    """COLLECTIVE. One ``full_tensor()`` over FSDP2 DP and TP, the hand-sliced TP shards through their own drain;
    refuses a PEFT fold target the push did not send."""
    folded: set[int] = set()
    # Stream gather→send→drop (a dict = full dense copy/rank: OOM at 70B+); param order keeps collectives in step.
    for name, param in _dense_params(model, ep_layers):
        if id(param) in folds:
            folded.add(id(param))
        if dirty_dense is not None and _dense_co_load_group(name) not in dirty_dense:
            continue
        data = materialize_dtensor(lora_folded_data(param, folds))
        if forwarder is not None:
            # An unfolded param aliases the live weight; the client snapshots it, so no clone.
            forwarder.send(name, data)
        # Dropped before the next gather, so two full tensors are never alive at once.
        del data
    _reject_unpushed_folds(model, folds, folded)

    if send_hand_sliced:
        for name, full_tensor in iter_hand_sliced_full(model):
            if forwarder is not None:
                forwarder.send(name, full_tensor)
    if forwarder is not None:
        forwarder.flush()


def gather_and_send_weights(
    model: torch.nn.Module,
    sender: WeightSyncSender | None,
    *,
    fold_adapters: bool = True,
    precision: RolloutWeightPrecision = "bf16",
    _pending_stamps_out: list | None = None,
) -> None:
    """COLLECTIVE. A send can fail on the forwarding rank alone, so each runs under a deferred failure: a rank raising
    mid-loop would leave every peer blocked in the next gather until the watchdog fires. The caller closes the
    update. ``fold_adapters=False`` sends the frozen base alone, for an engine that serves the adapters apart.
    ``precision="fp8_block"`` quantizes the selected weights after the adapters are folded."""
    # Read the shards the optimizer steps, not the unsharded copies a forward can leave registered.
    reshard_fsdp2_modules(model)
    guard = DeferredRankFailure("weight-sync push to the rollout engine")
    peft = is_peft_model(model)
    # Live EP layers, not has_ep_group: ep_size==1 is still EP-wrapped.
    ep_layers = dict(named_ep_layers(model))
    base_cfg = getattr(base_transformers_model(model), "config", None)
    # Out of place, not PEFT's merge/unmerge, whose bf16 unmerge misses the frozen base by a rounding step.
    folds = lora_fold_targets(model) if fold_adapters else {}

    sender_key = _resolve_incremental_sender_key(sender)
    dirty_ep: set[str] | None = None
    dirty_dense: set[str] | None = None
    send_hand_sliced = True
    current_stamps: dict | None = None
    allow_partial_experts = False
    if sender_key is not None:
        dirty_ep, dirty_dense, send_hand_sliced, current_stamps = _compute_dirty_sets(
            model, sender_key, ep_layers, folds, base_cfg
        )
        prev_store = getattr(model, "_halo_pushed_stamps", {})
        allow_partial_experts = dirty_ep is not None and len(prev_store) <= 1
        if (
            dirty_ep is not None
            and not dirty_ep
            and dirty_dense is not None
            and not dirty_dense
            and not send_hand_sliced
        ):
            if _pending_stamps_out is not None:
                _pending_stamps_out.append((sender_key, current_stamps))
            else:
                _commit_pushed_stamps(model, sender_key, current_stamps)
            logger.debug("Incremental weight sync: 0 dirty co-load groups, skipping push.")
            return

    fp8_plan = Fp8RolloutPlan.for_config(base_transformers_model(model).config) if precision == "fp8_block" else None
    forwarder = (
        guard.run(partial(_HubForwarder, sender, model, ep_layers, model.prefix if peft else None, guard, fp8_plan))
        if sender
        else None
    )
    _send_ep_expert_weights(
        ep_layers,
        forwarder,
        guard,
        dirty_ep=dirty_ep,
        allow_partial_experts=allow_partial_experts,
    )
    _send_engine_loaded_buffers(ep_layers, forwarder, base_cfg, dirty_ep=dirty_ep)
    _send_dense_weights(
        model,
        ep_layers,
        forwarder,
        folds,
        dirty_dense=dirty_dense,
        send_hand_sliced=send_hand_sliced,
    )
    guard.reject()
    if sender_key is not None and current_stamps is not None:
        if _pending_stamps_out is not None:
            _pending_stamps_out.append((sender_key, current_stamps))
        else:
            _commit_pushed_stamps(model, sender_key, current_stamps)


def _finish_and_close(sender: WeightSyncSender) -> None:
    """Send the tail chunk and close the engine's update, aborting it if that raises before the close."""
    try:
        sender.finish_weight_update()
    except BaseException:
        sender.abort_weight_update()
        raise


def _reject_missing_client() -> None:
    raise RuntimeError(
        "The weight-sync push reached its forwarding rank with no engine client: the gather would run and "
        "send nothing, leaving the engine serving the old weights. The client must be formed before a push "
        "(the environmental trainer's _form_weight_sync_group; online GRPO's TRL vllm_client)."
    )


def sync_weights_to_client(
    model: torch.nn.Module,
    client: WeightSyncSender | None,
    is_main: bool,
    is_tp_main: bool,
    *,
    fold_adapters: bool = True,
    precision: RolloutWeightPrecision = "bf16",
) -> None:
    """COLLECTIVE. Only the forwarding rank (global main, TP rank 0) sends; its missing ``client`` is refused on every
    rank at the close's verdict."""
    forwarding = is_main and is_tp_main
    sender = client if forwarding else None
    flush = DeferredRankFailure("weight-sync flush to the rollout engine")
    if forwarding and client is None:
        flush.run(_reject_missing_client)
    if sender is not None:
        sender.scope_co_load_groups(name for name, _ in model.named_modules())
    pending_stamps: list = []
    try:
        gather_and_send_weights(
            model,
            sender,
            fold_adapters=fold_adapters,
            precision=precision,
            _pending_stamps_out=pending_stamps,
        )
    except BaseException:
        # The push opened an update mid-gather, which only the forwarding rank can close.
        if sender is not None:
            sender.abort_weight_update()
        raise
    # After every gather, so no peer waits in a collective, but a peer must not roll out against a paused engine.
    if sender is not None:
        flush.run(partial(_finish_and_close, sender))
    flush.reject()
    for sender_key, current_stamps in pending_stamps:
        _commit_pushed_stamps(model, sender_key, current_stamps)


def sync_trainer_weights(
    trainer, client: WeightSyncSender | None, *, fold_adapters: bool = True, precision: RolloutWeightPrecision = "bf16"
) -> None:
    """COLLECTIVE. ``client`` is the caller's handle on the main process."""
    model = unwrap_framework_wrappers(trainer.model)
    config = trainer.parallelism_config
    is_main = trainer.accelerator.is_main_process
    is_tp_main = (trainer._get_tp_rank() == 0) if config.is_tp_mode else True

    log_memory = env_flag("HALO_WEIGHT_SYNC_MEM_LOG")
    if log_memory:
        log_cuda_memory("weight-sync pre")

    # Every rank waits for the push to land, and a raise must not skip the barrier the peers block in.
    with barrier_on_exit(f"Weight sync at step {trainer.state.global_step}"):
        sync_weights_to_client(model, client, is_main, is_tp_main, fold_adapters=fold_adapters, precision=precision)

    if log_memory:
        log_cuda_memory("weight-sync post")

    logger.debug(
        f"Synced distributed weights to the rollout engine at step {trainer.state.global_step} "
        f"(ep={config.has_ep_group}, tp={config.is_tp_mode}, "
        f"expert_tp={config.is_expert_tp_mode}, peft={is_peft_model(model)})"
    )
