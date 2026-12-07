"""Muse Spark's residual gates at the precision the release computes them: transformers keeps each gate in fp32 and mixes
the residual stream in fp32, while the toolkit stores the gate at the run dtype (FSDP2 takes one dtype per shard group),
which holds the release's bf16-stored values exactly."""

import os

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers.models.muse_spark import modeling_muse_spark

from halo.env import muse_spark_fused_ops_enabled
from halo.kernels.fused.muse_spark_ops import (
    muse_spark_centered_rmsnorm,
    muse_spark_residual_gate,
    warm_muse_spark_fused_ops,
)
from halo.kernels.fused.prompt_lookup import warm_prompt_lookup
from halo.kernels.lowp.muse_spark_w4a16 import warm_muse_spark_w4a16
from halo.models.gradient_checkpointing import patch_layer_forward
from halo.models.introspection.config_access import text_config
from halo.models.kernel_warmups import register_kernel_warmup
from halo.models.moe.family_specs import MUSE_SPARK, find_moe_family_spec_for_config
from halo.models.upstream.upstream_guard import verify_upstream_parameters

# The forwards transformers ships, before apply_muse_spark_patches replaces them.
UPSTREAM_RESIDUAL_GATE_FORWARD = modeling_muse_spark.MuseSparkResidualGate.forward
UPSTREAM_RMSNORM_FORWARD = modeling_muse_spark.MuseSparkRMSNorm.forward
UPSTREAM_CENTERED_RMSNORM_FORWARD = modeling_muse_spark.MuseSparkTextCenteredRMSNorm.forward


def _residual_gate_forward(self, residual: torch.Tensor, hidden_states: torch.Tensor) -> torch.Tensor:
    """The upstream forward with the gate upcast at use, so alpha, beta and the mix run in fp32 as on its fp32 gate."""
    return muse_spark_residual_gate(residual, hidden_states, self.gate, temperature=self.temperature, eps=self.eps)


def _rmsnorm_forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
    """Fused C++ ATen/cuDNN ``F.rms_norm`` on CUDA (eliminating ``torch.pow(-0.5)`` across Q/K/O norms)."""
    if hidden_states.is_cuda and muse_spark_fused_ops_enabled():
        weight = self.weight if self.with_scale else None
        return F.rms_norm(hidden_states, (hidden_states.shape[-1],), weight, self.eps)
    return UPSTREAM_RMSNORM_FORWARD(self, hidden_states)


def _centered_rmsnorm_forward(self, x: torch.Tensor) -> torch.Tensor:
    """Single-pass Triton ``norm(x) * (1 + weight)`` on CUDA inference; chunked FP32 memory bound under long-seq grad."""
    if not torch.is_grad_enabled() and x.is_cuda and x.dtype == torch.bfloat16 and muse_spark_fused_ops_enabled():
        return muse_spark_centered_rmsnorm(x, self.weight, eps=self.eps)
    n_rows = x.numel() // max(x.shape[-1], 1)
    if torch.is_grad_enabled() and x.is_cuda and n_rows > 8192:
        flat = x.reshape(n_rows, x.shape[-1])
        chunk = 8192
        out = torch.cat(
            [
                checkpoint(UPSTREAM_CENTERED_RMSNORM_FORWARD, self, flat[i : i + chunk], use_reentrant=False)
                for i in range(0, n_rows, chunk)
            ],
            dim=0,
        )
        return out.reshape(x.shape)
    return UPSTREAM_CENTERED_RMSNORM_FORWARD(self, x)


def _warm_muse_spark_kernels(model: torch.nn.Module) -> None:
    """Pre-compile Muse Spark W4A16, fused Triton ops, and prompt lookup at load time before any DeepEP step."""
    config = getattr(model, "config", None)
    if find_moe_family_spec_for_config(config) is not MUSE_SPARK:
        return
    first_param = next(model.parameters(), None)
    if first_param is None or first_param.device.type != "cuda":
        return
    tcfg = text_config(config)
    hidden = int(getattr(tcfg, "hidden_size", 8192) or 8192)
    moe_hidden = int(getattr(tcfg, "moe_hidden_size", 4096) or 4096)
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank == 0:
        warm_muse_spark_fused_ops(first_param.device, hidden_size=hidden, moe_hidden_size=moe_hidden)
        warm_prompt_lookup(first_param.device)
        warm_muse_spark_w4a16(first_param.device)
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        torch.distributed.barrier()
    if local_rank != 0:
        warm_muse_spark_fused_ops(first_param.device, hidden_size=hidden, moe_hidden_size=moe_hidden)
        warm_prompt_lookup(first_param.device)
        warm_muse_spark_w4a16(first_param.device)


def apply_muse_spark_patches() -> None:
    """Idempotent."""
    register_kernel_warmup(_warm_muse_spark_kernels)
    gate = modeling_muse_spark.MuseSparkResidualGate
    if gate.forward is not _residual_gate_forward:
        verify_upstream_parameters(gate.forward, ("self", "residual", "hidden_states"), "_residual_gate_forward")
        patch_layer_forward(gate, _residual_gate_forward)
    rmsnorm = modeling_muse_spark.MuseSparkRMSNorm
    if rmsnorm.forward is not _rmsnorm_forward:
        verify_upstream_parameters(rmsnorm.forward, ("self", "hidden_states"), "_rmsnorm_forward")
        patch_layer_forward(rmsnorm, _rmsnorm_forward)
    centered = modeling_muse_spark.MuseSparkTextCenteredRMSNorm
    if centered.forward is not _centered_rmsnorm_forward:
        verify_upstream_parameters(centered.forward, ("self", "x"), "_centered_rmsnorm_forward")
        patch_layer_forward(centered, _centered_rmsnorm_forward)
