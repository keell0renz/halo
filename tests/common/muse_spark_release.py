"""Synthetic tiny Muse Spark checkpoint in ModelOpt NVFP4 release layout: middle layers packed NVFP4 with ``[E, 2]``
``gate_up_proj_weight_scale_2``, ``[E]`` ``down_proj_weight_scale_2``, and ``_input_scale`` sidecars, while first and
last layers stay bf16. Writes a decoded bf16 reference checkpoint beside it."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from typing import NamedTuple

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from tests.common.models import TINY_MUSE_SPARK_TEXT_CONFIG
from tests.common.tiny_models import TINY_MOE_FAMILIES, build_tiny_family_checkpoint

E4M3_MAX = 448.0
E2M1_MAX = 6.0
E2M1_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
NVFP4_GROUP = 16
TINY_MUSE_SPARK_LAYERS = TINY_MUSE_SPARK_TEXT_CONFIG["num_hidden_layers"]
TINY_MUSE_SPARK_FLOAT_LAYERS = frozenset({0, TINY_MUSE_SPARK_LAYERS - 1})
TINY_MUSE_SPARK_PACKED_LAYERS = frozenset(range(TINY_MUSE_SPARK_LAYERS)) - TINY_MUSE_SPARK_FLOAT_LAYERS
EXPERTS_KEY = "model.language_model.layers.{layer}.mlp.experts.{proj}"
PROJECTION_GROUPS = {"gate_up_proj": 2, "down_proj": 1}
UP_HALF_GAIN = 2.5
_RESIDUAL_GATE = "residual_gate.gate"


class QuantizedModelOptBank(NamedTuple):
    codes: torch.Tensor
    block_scales: torch.Tensor
    global_scale: torch.Tensor
    input_scale: torch.Tensor


def quantize_modelopt_nvfp4(weight: torch.Tensor, groups: int, generator: torch.Generator) -> QuantizedModelOptBank:
    """Quantize ``weight [E, N, K]`` into ModelOpt NVFP4 nibbles, E4M3 block scales, and ``[E, G]``/``[E]`` global
    scales, injecting at least one E4M3 subnormal block scale to test exact subnormal decoding."""
    num_e, n_rows, k_cols = weight.shape
    rows_per_group = n_rows // groups
    w_f32 = weight.float().reshape(num_e, groups, rows_per_group, k_cols // NVFP4_GROUP, NVFP4_GROUP)
    group_amax = w_f32.abs().amax(dim=(2, 3, 4)).clamp_min(1e-6)  # [E, G]
    global_scale_2d = (group_amax / (E4M3_MAX * E2M1_MAX)).to(torch.float32)  # [E, G]

    block_amax = w_f32.abs().amax(dim=-1)  # [E, G, R, K//16]
    raw_block_scale = block_amax / (E2M1_MAX * global_scale_2d[:, :, None, None])
    block_scales = raw_block_scale.clamp(max=E4M3_MAX).to(torch.float8_e4m3fn)
    # Force an explicit E4M3 subnormal scale (code 0x03 = 3 * 2^-9) on expert 0, block 0 to exercise subnormal paths.
    if block_scales.numel() > 0:
        b_u8 = block_scales.view(torch.uint8)
        b_u8[0, 0, 0, 0] = 0x03

    eff_scale = (block_scales.float() * global_scale_2d[:, :, None, None]).clamp_min(1e-30)
    normed = (w_f32 / eff_scale.unsqueeze(-1)).clamp(-E2M1_MAX, E2M1_MAX)

    grid = torch.tensor(E2M1_LEVELS, dtype=torch.float32)
    sgn = torch.where(normed < 0.0, 8, 0)
    mag = (normed.abs().unsqueeze(-1) - grid).abs().argmin(dim=-1)
    sgn = torch.where(mag == 0, torch.zeros_like(sgn), sgn)
    nibbles = (sgn | mag).to(torch.uint8).reshape(num_e, n_rows, k_cols // 2, 2)
    codes = (nibbles[..., 0] | (nibbles[..., 1] << 4)).contiguous()
    flat_scales = block_scales.reshape(num_e, n_rows, k_cols // NVFP4_GROUP).contiguous()
    global_scale = global_scale_2d if groups > 1 else global_scale_2d.squeeze(1)
    input_scale = torch.rand((num_e,), generator=generator, dtype=torch.float32) + 0.1
    return QuantizedModelOptBank(codes, flat_scales, global_scale.contiguous(), input_scale.contiguous())


def decode_modelopt_nvfp4(bank: QuantizedModelOptBank) -> torch.Tensor:
    """Exact table-lookup decode of ``bank`` to bf16 ``[E, N, K]``."""
    num_e, n_rows, half_k = bank.codes.shape
    grid = torch.tensor(E2M1_LEVELS, dtype=torch.float32)
    lo = (bank.codes & 0x0F).to(torch.long)
    hi = ((bank.codes >> 4) & 0x0F).to(torch.long)
    lo_val = torch.where((lo & 8) != 0, -grid[lo & 7], grid[lo & 7])
    hi_val = torch.where((hi & 8) != 0, -grid[hi & 7], grid[hi & 7])
    values = torch.stack((lo_val, hi_val), dim=-1).reshape(num_e, n_rows, half_k * 2)
    groups = bank.global_scale.shape[1] if bank.global_scale.dim() == 2 else 1
    per_row = bank.global_scale.reshape(num_e, groups).repeat_interleave(n_rows // groups, dim=1)
    scale = (bank.block_scales.float() * per_row[..., None]).repeat_interleave(NVFP4_GROUP, dim=-1)
    return (values * scale).to(torch.bfloat16)


def _widen_up_halves(model) -> None:
    with torch.no_grad():
        for layer in TINY_MUSE_SPARK_PACKED_LAYERS:
            gate_up = model.model.language_model.layers[layer].mlp.experts.gate_up_proj
            gate_up[:, gate_up.shape[1] // 2 :] *= UP_HALF_GAIN


def _read_shards(directory: str) -> tuple[dict[str, dict[str, torch.Tensor]], dict]:
    shards: dict[str, dict[str, torch.Tensor]] = {}
    for path in sorted(Path(directory).glob("*.safetensors")):
        with safe_open(path, framework="pt") as handle:
            shards[path.name] = {key: handle.get_tensor(key) for key in handle.keys()}  # noqa: SIM118
    index_path = Path(directory) / "model.safetensors.index.json"
    metadata = json.loads(index_path.read_text()).get("metadata", {}) if index_path.exists() else {}
    return shards, metadata


def _write_shards(directory: str, shards: dict[str, dict[str, torch.Tensor]], metadata: dict) -> None:
    os.makedirs(directory, exist_ok=True)
    for shard, tensors in shards.items():
        save_file(tensors, os.path.join(directory, shard), metadata={"format": "pt"})
    total_size = sum(
        tensor.numel() * tensor.element_size() for tensors in shards.values() for tensor in tensors.values()
    )
    index = {
        "metadata": {**metadata, "total_size": total_size},
        "weight_map": {key: shard for shard, tensors in shards.items() for key in sorted(tensors)},
    }
    with open(os.path.join(directory, "model.safetensors.index.json"), "w") as handle:
        json.dump(index, handle, indent=2)


def _quantization_config() -> dict:
    excluded = [f"layers.{layer}." for layer in sorted(TINY_MUSE_SPARK_FLOAT_LAYERS)] + ["self_attn", "lm_head"]
    return {"quant_method": "modelopt", "quant_algo": "NVFP4", "group_size": NVFP4_GROUP, "exclude_modules": excluded}


def write_tiny_muse_spark_release(release_dir: str, reference_dir: str, seed: int = 0, *, tokenizer=None) -> None:
    """Write both ``release_dir`` (ModelOpt NVFP4 mixed checkpoint) and ``reference_dir`` (decoded bf16 checkpoint)."""
    build_tiny_family_checkpoint(
        TINY_MOE_FAMILIES["muse_spark"], reference_dir, tokenizer, seed, fp32_pins=True, edit=_widen_up_halves
    )
    generator = torch.Generator().manual_seed(seed)
    release, metadata = _read_shards(reference_dir)
    for tensors in release.values():
        for key in [key for key in tensors if key.endswith(_RESIDUAL_GATE)]:
            tensors[key] = tensors[key].to(torch.bfloat16)
    reference = {shard: dict(tensors) for shard, tensors in release.items()}
    for shard, tensors in release.items():
        for layer in sorted(TINY_MUSE_SPARK_PACKED_LAYERS):
            for proj, groups in PROJECTION_GROUPS.items():
                key = EXPERTS_KEY.format(layer=layer, proj=proj)
                if key not in tensors:
                    continue
                bank = quantize_modelopt_nvfp4(tensors.pop(key), groups, generator)
                tensors[key] = bank.codes.contiguous()
                tensors[f"{key}_weight_scale"] = bank.block_scales.contiguous()
                tensors[f"{key}_weight_scale_2"] = bank.global_scale
                tensors[f"{key}_input_scale"] = bank.input_scale
                reference[shard][key] = decode_modelopt_nvfp4(bank)
    _write_shards(reference_dir, reference, metadata)
    _write_shards(release_dir, release, metadata)
    for name in os.listdir(reference_dir):
        if not name.endswith(".safetensors") and name not in ("model.safetensors.index.json", "config.json"):
            shutil.copy(os.path.join(reference_dir, name), os.path.join(release_dir, name))
    config = json.loads((Path(reference_dir) / "config.json").read_text())
    config["quantization_config"] = _quantization_config()
    (Path(release_dir) / "config.json").write_text(json.dumps(config, indent=2))
    quantization = {key: value for key, value in _quantization_config().items() if key != "quant_method"}
    hf_quant = {"quant_method": "modelopt", "quantization": quantization}
    (Path(release_dir) / "hf_quant_config.json").write_text(json.dumps(hf_quant, indent=2))
