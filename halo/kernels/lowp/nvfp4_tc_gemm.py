"""File-locked multi-arch CUDA NVFP4 grouped GEMM launcher (SM90a/SM100a/SM120a) using 1-cycle ``PRMT.B32`` E2M1
decode for small-M register-streaming forward/backward with automatic fallback to Triton."""

from __future__ import annotations

import fcntl
import hashlib
import logging
from importlib import util as _import_util
from pathlib import Path
from typing import Any

import torch

from halo.hardware import resolve_exec_cache_dir

logger = logging.getLogger(__name__)

_CSRC_PATH = Path(__file__).resolve().parent / "csrc" / "nvfp4_tc_gemm.cu"
_MAX_AVG_TOKENS_PER_EXPERT = 12.0
_compiled_ext: Any = None
_compile_attempted = False


def warm_nvfp4_tc_gemm(device: torch.device | None = None) -> Any:
    """File-locked build/load of ``nvfp4_tc_gemm.cu`` at model load so no mid-step JIT occurs under DeepEP."""
    global _compiled_ext, _compile_attempted
    if _compiled_ext is not None:
        return _compiled_ext
    if _compile_attempted or not torch.cuda.is_available():
        return None
    dev = torch.device("cuda", torch.cuda.current_device()) if device is None else device
    if dev.type != "cuda":
        return None
    major, minor = torch.cuda.get_device_capability(dev)
    if major < 9:
        return None
    _compile_attempted = True
    if not _CSRC_PATH.is_file():
        return None

    from torch.utils.cpp_extension import load  # noqa: PLC0415

    arch_suffix = "a" if (major, minor) in ((9, 0), (10, 0), (10, 3), (12, 0)) else ""
    src_hash = hashlib.sha256(_CSRC_PATH.read_bytes()).hexdigest()[:10]
    ext_name = f"halo_nvfp4_tc_gemm_sm{major}{minor}{arch_suffix}_{src_hash}"
    native_gencode = f"-gencode=arch=compute_{major}{minor}{arch_suffix},code=sm_{major}{minor}{arch_suffix}"
    ptx_fallback_gencode = "-gencode=arch=compute_90,code=compute_90"

    base_cache = resolve_exec_cache_dir("torch_extensions")
    build_dir = base_cache / ext_name
    build_dir.mkdir(parents=True, exist_ok=True)
    lock_path = build_dir / ".compile.lock"
    try:
        with open(lock_path, "w", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                for idx, gencode_flag in enumerate((native_gencode, ptx_fallback_gencode)):
                    mod_name = ext_name if idx == 0 else f"{ext_name}_ptx"
                    sub_dir = build_dir if idx == 0 else (base_cache / mod_name)
                    sub_dir.mkdir(parents=True, exist_ok=True)
                    so_path = sub_dir / f"{mod_name}.so"
                    if so_path.is_file():
                        spec = _import_util.spec_from_file_location(mod_name, str(so_path))
                        if spec is not None and spec.loader is not None:
                            mod = _import_util.module_from_spec(spec)
                            spec.loader.exec_module(mod)
                            _compiled_ext = mod
                            break
                    baton_lock = sub_dir / "lock"
                    if baton_lock.exists():
                        baton_lock.unlink(missing_ok=True)
                    try:
                        _compiled_ext = load(
                            name=mod_name,
                            sources=[str(_CSRC_PATH)],
                            build_directory=str(sub_dir),
                            extra_cuda_cflags=["-O3", "-std=c++17", gencode_flag],
                            verbose=False,
                        )
                        break
                    except Exception as inner_exc:
                        if idx == 1:
                            raise inner_exc
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    except Exception as exc:
        logger.warning("CUDA nvfp4_tc_gemm build unavailable (%s); falling back to Triton.", exc)
        _compiled_ext = None
    return _compiled_ext


def can_use_nvfp4_tc_gemm(
    mat_a: torch.Tensor,
    data: torch.Tensor,
    global_scale: torch.Tensor | None,
    k_dim: int,
    out_features: int,
) -> bool:
    """Whether the pre-warmed small-M CUDA NVFP4 kernel is ready and preferred for this shape."""
    if _compiled_ext is None or global_scale is None:
        return False
    if not (mat_a.is_cuda and data.is_cuda and mat_a.dtype == torch.bfloat16):
        return False
    if k_dim % 64 != 0 or out_features <= 0 or data.shape[0] <= 0:
        return False
    return (mat_a.shape[0] / float(data.shape[0])) <= _MAX_AVG_TOKENS_PER_EXPERT


def nvfp4_tc_gemm_fwd(
    mat_a: torch.Tensor,
    data: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor | None:
    """Run pre-warmed small-M NVFP4 forward ``X @ W^T`` or return ``None`` to fall back to Triton."""
    k_dim = data.shape[2] * 2
    n_cols = data.shape[1]
    if not can_use_nvfp4_tc_gemm(mat_a, data, global_scale, k_dim, n_cols):
        return None
    scale_groups = global_scale.shape[1] if global_scale.ndim == 2 else 1
    rows_per_scale = n_cols // scale_groups
    return _compiled_ext.fwd(
        mat_a,
        data,
        scales,
        global_scale.float().contiguous().view(-1),
        offs.to(torch.int32).contiguous(),
        scale_groups,
        rows_per_scale,
    )


def nvfp4_tc_gemm_bwd_dx(
    grad_out: torch.Tensor,
    data: torch.Tensor,
    scales: torch.Tensor,
    global_scale: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor | None:
    """Run pre-warmed small-M NVFP4 backward ``dY @ W`` or return ``None`` to fall back to Triton."""
    k_dim = data.shape[2] * 2
    n_cols = data.shape[1]
    if not can_use_nvfp4_tc_gemm(grad_out, data, global_scale, k_dim, n_cols):
        return None
    scale_groups = global_scale.shape[1] if global_scale.ndim == 2 else 1
    rows_per_scale = n_cols // scale_groups
    return _compiled_ext.bwd_dx(
        grad_out,
        data,
        scales,
        global_scale.float().contiguous().view(-1),
        offs.to(torch.int32).contiguous(),
        scale_groups,
        rows_per_scale,
    )
