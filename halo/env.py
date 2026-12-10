"""Readers for the toolkit's env knobs (``HALO_``/``DIST_``/``VLLM_``/``SGLANG_``/``NVLINK_``); launcher, HF and OS
variables are read raw at their owner. Also the scoped pin of a variable a library reads at each call. The body is
stdlib-only, but importing it runs ``halo/__init__.py``."""

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import timedelta
from typing import TypeGuard, overload

logger = logging.getLogger(__name__)

_TRUE_VALUES = {"1", "true", "yes", "on"}
_FALSE_VALUES = {"0", "false", "no", "off"}

DEFAULT_NCCL_TIMEOUT_MINUTES = 30
# Past this fraction of the NCCL watchdog, a rollout straggler leaves the cancelled rank too little margin to unwind.
WATCHDOG_WARN_FRACTION = 0.8
# Hours, not minutes: store waits outlast one rank's download or packing, not a collective.
DEFAULT_STORE_TIMEOUT_HOURS = 4
# NFS's default ``acdirmax``: a cached negative lookup can hide a peer's new file this long.
DEFAULT_FS_PROBE_TIMEOUT_SECONDS = 60

# Per name, as some flags are read on every call.
_warned_flags: set[str] = set()


def _is_set(raw: str | None) -> TypeGuard[str]:
    """Absent and blank both read as unset: compose's ``${HALO_FOO:-}`` and a blank ``--env-file`` line export the name
    empty."""
    return raw is not None and bool(raw.strip())


def parse_flag(raw: str) -> bool | None:
    """Boolean spelling, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, any other value → None."""
    value = raw.strip().lower()
    if value in _TRUE_VALUES:
        return True
    if value in _FALSE_VALUES:
        return False
    return None


def env_flag(name: str, default: bool = False) -> bool:
    """Boolean env var, any case: ``1/true/yes/on`` → True, ``0/false/no/off`` → False, unset → ``default``. Any other
    value warns once per name and falls back to ``default``, so a typo cannot flip a default-on knob off."""
    raw = os.environ.get(name)
    if not _is_set(raw):
        return default
    value = parse_flag(raw)
    if value is not None:
        return value
    if name not in _warned_flags:
        _warned_flags.add(name)
        logger.warning(f"Ignoring invalid {name}={raw!r} (expected 1/true/yes/on or 0/false/no/off); using {default}.")
    return default


@overload
def env_int(name: str, default: int) -> int: ...
@overload
def env_int(name: str, default: None) -> int | None: ...
def env_int(name: str, default: int | None) -> int | None:
    """Integer env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return int(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected an integer); using {default}.")
    return default


@overload
def env_float(name: str, default: float) -> float: ...
@overload
def env_float(name: str, default: None) -> float | None: ...
def env_float(name: str, default: float | None) -> float | None:
    """Float env var; unset → ``default``, and a malformed value warns and falls back to it."""
    raw = os.environ.get(name)
    if _is_set(raw):
        try:
            return float(raw)
        except ValueError:
            logger.warning(f"Ignoring invalid {name}={raw!r} (expected a number); using {default}.")
    return default


def env_positive_int(name: str, default: int) -> int:
    """Integer env var that must be >= 1 (a ``0`` timeout would expire at once); else warns and falls back."""
    value = env_int(name, default)
    if value < 1:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive integer); using {default}.")
        return default
    return value


def env_non_negative_int(name: str, default: int) -> int:
    """Integer env var whose ``0`` means auto or off; a negative warns and falls back, as it would read as truthy."""
    value = env_int(name, default)
    if value < 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a non-negative integer); using {default}.")
        return default
    return value


def env_positive_float(name: str, default: float) -> float:
    """Float env var that must be positive; else warns and falls back."""
    value = env_float(name, default)
    if value <= 0:
        logger.warning(f"Ignoring {name}={value!r} (expected a positive number); using {default}.")
        return default
    return value


def nccl_timeout() -> timedelta:
    return timedelta(minutes=env_positive_int("DIST_NCCL_TIMEOUT_MINUTES", DEFAULT_NCCL_TIMEOUT_MINUTES))


def weight_sync_gather_ahead() -> int:
    """EP layers whose expert gather the RL weight sync issues ahead of the one being forwarded; ``0`` is in turn."""
    return env_non_negative_int("HALO_WEIGHT_SYNC_GATHER_AHEAD", 1)


def watchdog_bounded_seconds() -> float:
    """Longest a rank may block in one rollout call, since every peer waits at the next collective."""
    return nccl_timeout().total_seconds() * WATCHDOG_WARN_FRACTION


def store_timeout() -> timedelta:
    return timedelta(hours=env_positive_int("DIST_STORE_TIMEOUT_HOURS", DEFAULT_STORE_TIMEOUT_HOURS))


def fs_probe_timeout() -> timedelta:
    """How long a shared-storage rank polls for the filesystem probe's sentinel: at least the attribute-cache bound."""
    return timedelta(seconds=env_positive_int("DIST_FS_PROBE_TIMEOUT_SECONDS", DEFAULT_FS_PROBE_TIMEOUT_SECONDS))


@overload
def env_str(name: str, default: str) -> str: ...
@overload
def env_str(name: str, default: None = None) -> str | None: ...
def env_str(name: str, default: str | None = None) -> str | None:
    """As ``os.environ.get``: an empty value is returned; write ``env_str(name) or default`` to treat it as unset."""
    raw = os.environ.get(name)
    return default if raw is None else raw


@contextmanager
def env_pinned(name: str, value: str) -> Iterator[None]:
    """``name`` set to ``value`` for the scope, then restored, or removed if it was unset."""
    previous = os.environ.get(name)
    os.environ[name] = value
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = previous


# Toolkit scratch only (HF caches follow HF_HOME); ``or`` stops an exported-empty value resolving against the cwd.
HALO_DATA_ROOT = env_str("HALO_DATA_ROOT") or os.path.join(os.path.expanduser("~"), ".cache", "halo")


def data_path(*parts: str) -> str:
    return os.path.join(HALO_DATA_ROOT, *parts)


def torch_trace_dir() -> str:
    """Read at call time so a patched ``HALO_DATA_ROOT`` applies."""
    return data_path("profiling", "torch")


def is_accelerate_fsdp_launch() -> bool:
    return env_flag("ACCELERATE_USE_FSDP")


def is_accelerate_launch() -> bool:
    """``accelerate launch`` sets ``ACCELERATE_MIXED_PRECISION`` for every config; torchrun never does."""
    return env_str("ACCELERATE_MIXED_PRECISION") is not None or is_accelerate_fsdp_launch()


def sm120_triton_grouped_mm() -> bool:
    """Whether SM120+ GPUs dispatch ragged ``grouped_mm`` through the 1-launch persistent Triton kernel."""
    return env_flag("HALO_SM120_TRITON_GROUPED_MM", True)


def fast_weight_sync() -> bool:
    """Whether weight sync coalesces multi-buffer chunks on >=70 GiB GPUs, skips owned copies, and overlaps declare."""
    return env_flag("HALO_FAST_WEIGHT_SYNC", True)


def online_grpo_auto_fuse_pass() -> bool:
    """Whether online GRPO automatically fuses TRL's duplicate no-grad old-policy pass into the single loss forward."""
    return env_flag("HALO_ONLINE_GRPO_AUTO_FUSE_PASS", True)


def online_grpo_auto_chunked_logprobs() -> bool:
    """Whether online GRPO automatically enables chunked vocab log-probs on large-vocab models (>=65536)."""
    return env_flag("HALO_ONLINE_GRPO_AUTO_CHUNKED_LOGPROBS", True)


def gptoss_triton_sink_attn() -> bool:
    """Whether GptOss attention under ``flex_attention`` dispatches to the fused Triton sink-FlashAttention kernel."""
    return env_flag("HALO_GPTOSS_TRITON_SINK_ATTN", True)


def incremental_weight_sync() -> bool:
    """Whether persistent ``WeightSyncClientBase`` pushes skip clean EP layers and clean dense co-load groups."""
    return env_flag("HALO_INCREMENTAL_WEIGHT_SYNC", True)


def co_inference_rollout() -> bool:
    """Whether online GRPO splits rollout batches concurrently across vLLM and live trainer GPUs."""
    return env_flag("HALO_CO_INFERENCE_ROLLOUT", True)


def ov_grpo_inference_mode() -> bool:
    """Whether GptOss online GRPO runs its policy forward/backward in ``torch.inference_mode()`` via OV-GRPO."""
    return env_flag("HALO_OV_GRPO_INFERENCE_MODE", True)


def speculative_decode() -> bool:
    """Whether the in-engine GptOss generator uses 2-tier lossless speculative decoding (suffix + top-1 expert)."""
    return env_flag("HALO_SPECULATIVE_DECODE", False)


def ov_grpo_top_k_qk() -> int | None:
    """Optional QK backward depth dial for OV-GRPO (``0`` = OV-only, ``>0`` = top-K layers, ``-1`` = all layers)."""
    return env_int("HALO_OV_GRPO_TOP_K_QK", None)


def ov_grpo_zero_state() -> bool:
    """Whether OV-GRPO applies stateless BF16 Philox stochastic-rounding RMS updates instead of the trainer optimizer."""
    return env_flag("HALO_OV_GRPO_ZERO_STATE", False)


def fast_text_preparation() -> bool:
    """Whether raw-text preparation uses zero-IPC multithreaded Rust batch tokenization and in-memory Arrow packing."""
    return env_flag("HALO_FAST_TEXT_PREPARATION", True)


def sft_in_engine_enabled() -> bool:
    """Whether SFT runs 100% inference_mode forward + active-target 16k-tiled head CE + single-layer reverse pullback."""
    return env_flag("HALO_SFT_IN_ENGINE", True)


def muse_spark_w4a16_enabled() -> bool:
    """Whether Muse Spark NVFP4 expert banks dispatch through the fused SM90 W4A16 grouped MoE kernel."""
    return env_flag("HALO_MUSE_SPARK_W4A16", True)


def muse_spark_fused_ops_enabled() -> bool:
    """Whether Muse Spark uses fused FP32 residual-gate, post-expert norm, and QK-norm/RoPE kernels."""
    return env_flag("HALO_MUSE_SPARK_FUSED_OPS", True)


def muse_spec_lookup_enabled() -> bool:
    """Whether distributed EP in-engine Muse Spark rollouts use lossless prompt-lookup speculative verification."""
    return env_flag("HALO_MUSE_SPEC_LOOKUP", True)


def muse_full_nvfp4_sr_enabled() -> bool:
    """Whether full-parameter training over NVFP4 expert banks uses Factored-RMS Philox stochastic rounding."""
    return env_flag("HALO_MUSE_FULL_NVFP4_SR", True)


def fused_lowp_grouped_mm() -> bool:
    """Whether SM90+ GPUs dispatch NVFP4/MXFP8 frozen expert banks through the persistent Tensor-Core Triton GEMM."""
    return env_flag("HALO_FUSED_LOWP_GROUPED_MM", True)


def spec_lookup_max_k() -> int:
    """Upper bound on adaptive prompt-lookup speculative draft length K (4 -> 8 -> 16); ``0`` disables lookup."""
    return env_non_negative_int("HALO_SPEC_LOOKUP_MAX_K", 16)


def moe_local_permute_enabled() -> bool:
    """Whether frozen MoE expert banks reorder locally within each EP rank by router cosine co-activation."""
    return env_flag("HALO_MOE_LOCAL_PERMUTE", False)


def head_sniper_enabled() -> bool:
    """Whether greedy ``temperature == 0`` decode uses the certified Cauchy-Schwarz rank-64 ``lm_head`` sniper."""
    return env_flag("HALO_HEAD_SNIPER", True)


def auto_liger_backbone() -> bool:
    """Whether CUDA runs automatically apply backbone-only Liger kernels when ``use_liger_kernel`` is False."""
    return env_flag("HALO_AUTO_LIGER_BACKBONE", True)
