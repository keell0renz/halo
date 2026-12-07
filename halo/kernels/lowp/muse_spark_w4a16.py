"""Fused CUDA W4A16 NVFP4 grouped MoE GEMM launcher with file-locked multi-arch compilation (SM80/SM90/SM100/SM120)
and automatic Triton fallback.

Portions adapted from paradigmxyz/muse-spark-open-kernel-challenge PR #1 (@pjmullin3, Apache-2.0) and
keell0renz OKC muse_moe_w4a16 (Apache-2.0).
"""

from __future__ import annotations

import fcntl
import logging
import os
from pathlib import Path
from typing import Any

import torch

from halo.env import muse_spark_w4a16_enabled
from halo.hardware import supports_flash_attention
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, register_w4a16_forward_hook

logger = logging.getLogger(__name__)

_CSRC_PATH = Path(__file__).resolve().parent / "csrc" / "muse_spark_w4a16.cu"
_compiled_ext: Any = None
_compile_attempted = False


def supports_muse_spark_w4a16(mat_a: torch.Tensor, bank: FrozenExpertBank, offs: torch.Tensor | None) -> bool:
    """Whether ``(mat_a, bank, offs)`` qualifies for the direct W4A16 CUDA grouped MoE GEMM."""
    if not muse_spark_w4a16_enabled():
        return False
    if not (mat_a.is_cuda and bank.data.is_cuda and supports_flash_attention()):
        return False
    if bank.quant_format != "nvfp4" or mat_a.dtype != torch.bfloat16 or offs is None:
        return False
    if bank.in_features % 16 != 0 or bank.global_scale is None:
        return False
    # Turbo zero-spill W4A16 streams packed NVFP4 directly into registers (0.5 MiB vs 2048 MiB dequant buffer,
    # 5.4x faster at 1 tok/expert and 1.48x faster at 8 tok/expert on H200). Above 10 tok/expert, Tensor-Core wins.
    avg_tokens_per_expert = mat_a.shape[0] / max(bank.num_experts, 1)
    return avg_tokens_per_expert <= 10.0


def compile_muse_spark_w4a16() -> Any:
    """File-locked compilation/loading of the CUDA W4A16 extension across SM80/SM90/SM100/SM120; safe under EP."""
    global _compiled_ext, _compile_attempted
    if _compiled_ext is not None:
        return _compiled_ext
    if _compile_attempted or not torch.cuda.is_available() or not supports_flash_attention():
        return None
    _compile_attempted = True
    if not _CSRC_PATH.is_file():
        return None
    from importlib import util as _import_util  # noqa: PLC0415

    from torch.utils.cpp_extension import load  # noqa: PLC0415

    major, minor = torch.cuda.get_device_capability()
    ext_name = f"halo_muse_spark_w4a16_sm{major}{minor}_v6"
    arch_suffix = "a" if (major, minor) == (9, 0) else ""
    native_gencode = f"-gencode=arch=compute_{major}{minor}{arch_suffix},code=sm_{major}{minor}{arch_suffix}"
    ptx_fallback_gencode = "-gencode=arch=compute_90,code=compute_90"

    base_cache = Path(os.environ.get("TORCH_EXTENSIONS_DIR", os.path.expanduser("~/.cache/torch_extensions")))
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
                    # Remove any stale PyTorch FileBaton lock inside our exclusive flock.
                    baton_lock = sub_dir / "lock"
                    if baton_lock.exists():
                        baton_lock.unlink(missing_ok=True)
                    try:
                        _compiled_ext = load(
                            name=mod_name,
                            sources=[str(_CSRC_PATH)],
                            build_directory=str(sub_dir),
                            extra_cuda_cflags=["-O3", "--use_fast_math", "-std=c++17", gencode_flag],
                            verbose=False,
                        )
                        break
                    except Exception as inner_exc:
                        if idx == 1:
                            raise inner_exc
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)
    except Exception as exc:
        logger.warning("CUDA W4A16 extension build unavailable (%s); falling back to Triton dequant.", exc)
        _compiled_ext = None
    return _compiled_ext


def muse_spark_w4a16_forward(
    mat_a: torch.Tensor, bank: FrozenExpertBank, offs: torch.Tensor | None
) -> torch.Tensor | None:
    """Direct W4A16 forward hook for :func:`~halo.kernels.lowp.frozen_bank.frozen_bank_grouped_mm`."""
    if not supports_muse_spark_w4a16(mat_a, bank, offs):
        return None
    ext = _compiled_ext
    if ext is None:
        # Never JIT-compile mid-step under DeepEP; only run if warmed at load time.
        return None
    g_scale = bank.global_scale
    scale_groups = g_scale.shape[1] if g_scale.dim() == 2 else 1
    rows_per_scale = bank.out_features // scale_groups
    return ext.grouped_gemm(
        mat_a.contiguous(),
        bank.data.contiguous(),
        bank.scales.contiguous(),
        g_scale.float().contiguous(),
        offs.to(torch.int32).contiguous(),
        rows_per_scale,
    )


def warm_muse_spark_w4a16(device: torch.device) -> bool:
    """Compile and run a tiny dummy launch at model load so no rank ever JIT-compiles mid-step under DeepEP."""
    if not (muse_spark_w4a16_enabled() and device.type == "cuda" and supports_flash_attention()):
        return False
    ext = compile_muse_spark_w4a16()
    if ext is None:
        return False
    register_w4a16_forward_hook(muse_spark_w4a16_forward)
    with torch.no_grad():
        x = torch.zeros((4, 64), device=device, dtype=torch.bfloat16)
        w = torch.zeros((2, 32, 32), device=device, dtype=torch.uint8)
        s = torch.full((2, 32, 4), 0x38, device=device, dtype=torch.uint8)
        g = torch.ones((2, 2), device=device, dtype=torch.float32)
        offs = torch.tensor([2, 4], device=device, dtype=torch.int32)
        ext.grouped_gemm(x, w, s, g, offs, 16)
    return True
