"""CPU tests for multi-arch (SM90/SM100/SM120) fused lowp dispatch, [E, G] global scales, branchless E2M1 bits,
and zero-copy 3D block views."""

from __future__ import annotations

import struct

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.inkling2_ops import _as_3d_blocks
from halo.kernels.lowp import dequant_triton
from halo.kernels.lowp.dequant_triton import (
    _fused_lowp_tile_config,
    _resolve_global_scale_groups,
    supports_fused_lowp_grouped_mm,
)
from halo.kernels.lowp.frozen_bank import FrozenExpertBank, frozen_bank_grouped_mm
from halo.kernels.lowp.nvfp4_tc_gemm import can_use_nvfp4_tc_gemm, nvfp4_tc_gemm_bwd_dx, nvfp4_tc_gemm_fwd

_E2M1_TABLE = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)


def test_branchless_e2m1_bit_formula_is_bit_exact_including_negative_zero():
    """Verify the branchless bit-construction used in ``_e2m1`` matches every E2M1 code 0..15 bit-for-bit."""
    codes = torch.arange(16, dtype=torch.int32)
    mag = codes & 7
    zero_i32 = torch.zeros((), dtype=torch.int32)
    half_i32 = torch.tensor(0x3F000000, dtype=torch.int32)
    mag_bits = torch.where(mag <= 1, torch.where(mag == 0, zero_i32, half_i32), (mag + 252) << 22).to(torch.int32)
    bits = (((codes & 8) << 28) | mag_bits).to(torch.int32)
    vals = bits.view(torch.float32)

    for code, expected in enumerate(_E2M1_TABLE):
        got_u32 = struct.unpack("<I", struct.pack("<f", float(vals[code].item())))[0]
        exp_u32 = struct.unpack("<I", struct.pack("<f", expected))[0]
        assert got_u32 == exp_u32, f"code {code}: got 0x{got_u32:08X} != expected 0x{exp_u32:08X}"


class _FakeCudaTensor(torch.Tensor):
    is_cuda = property(lambda self: True)

    @property
    def device(self):
        return torch.device("cuda", 0)


@pytest.mark.parametrize(
    ("capability", "expected_supported", "expected_stages"),
    [
        ((8, 0), False, None),
        ((8, 9), False, None),
        ((9, 0), True, 3),
        ((10, 0), True, 3),
        ((10, 3), True, 3),
        ((12, 0), True, 2),
    ],
)
def test_supports_fused_lowp_and_tile_stages_across_architectures(
    monkeypatch, capability, expected_supported, expected_stages
):
    """Fused lowp grouped_mm engages on SM90/SM100/SM120 with architecture-matched SRAM stages."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev=None: capability)

    data = torch.zeros((4, 64, 64), dtype=torch.uint8).as_subclass(_FakeCudaTensor)
    assert supports_fused_lowp_grouped_mm(data, in_features=128, out_features=64) is expected_supported
    if expected_supported:
        cfg_tiny = _fused_lowp_tile_config(torch.device("cuda", 0), m_rows=4 * 12, num_experts=4)
        cfg_small = _fused_lowp_tile_config(torch.device("cuda", 0), m_rows=4 * 32, num_experts=4)
        cfg_med = _fused_lowp_tile_config(torch.device("cuda", 0), m_rows=4 * 64, num_experts=4)
        cfg_large = _fused_lowp_tile_config(torch.device("cuda", 0), m_rows=4 * 128, num_experts=4)
        assert [c[0] for c in (cfg_tiny, cfg_small, cfg_med, cfg_large)] == [16, 32, 64, 128]
        assert all(c[4] == expected_stages for c in (cfg_tiny, cfg_small, cfg_med, cfg_large))


def test_nvfp4_grouped_global_scale_dequant_and_grouped_mm_parity():
    """NVFP4 bank with [E, 2] global_scale matches per-group reference bit-identically in fwd and bwd dX."""
    gen = torch.Generator().manual_seed(19)
    experts, n_rows, k_cols = 4, 16, 64
    data = torch.randint(0, 256, (experts, n_rows, k_cols // 2), dtype=torch.uint8, generator=gen)
    scales = (torch.rand((experts, n_rows, k_cols // 16), generator=gen) * 3.0 + 0.25).to(torch.float8_e4m3fn)
    g2 = (torch.rand((experts, 2), generator=gen) * 2.0 + 0.5).float()

    bank = FrozenExpertBank("nvfp4", data, scales, g2)
    assert _resolve_global_scale_groups(g2, experts, n_rows) == (2, n_rows // 2)

    # Compare against splitting [E, 2] into two independent [E] banks for top/bottom halves.
    top_bank = FrozenExpertBank("nvfp4", data[:, : n_rows // 2], scales[:, : n_rows // 2], g2[:, 0])
    bot_bank = FrozenExpertBank("nvfp4", data[:, n_rows // 2 :], scales[:, n_rows // 2 :], g2[:, 1])
    expected_w = torch.cat([top_bank.dequantize_linear(), bot_bank.dequantize_linear()], dim=1)
    actual_w = bank.dequantize_linear()
    torch.testing.assert_close(actual_w, expected_w, rtol=0, atol=0)

    # Verify grouped_mm forward & backward dX bit parity against F.grouped_mm on the dequantized weight.
    counts = (3, 0, 5, 2)
    offs = torch.tensor(counts, dtype=torch.int32).cumsum(0).to(torch.int32)
    x = torch.randn((sum(counts), k_cols), generator=gen).to(torch.bfloat16)
    x_bank = x.clone().requires_grad_(True)
    x_ref = x.clone().requires_grad_(True)

    y_bank = frozen_bank_grouped_mm(x_bank, bank, offs=offs)
    y_ref = F.grouped_mm(x_ref, expected_w.transpose(1, 2), offs=offs)
    torch.testing.assert_close(y_bank, y_ref, rtol=0, atol=0)

    cot = torch.randn(y_ref.shape, generator=gen).to(torch.bfloat16)
    y_bank.backward(cot)
    y_ref.backward(cot)
    torch.testing.assert_close(x_bank.grad, x_ref.grad, rtol=0, atol=0)

    # Non-divisible G is rejected cleanly.
    with pytest.raises(ValueError, match="global scale"):
        FrozenExpertBank("nvfp4", data, scales, torch.ones(experts, 3))
    with pytest.raises(ValueError, match="global_scale"):
        _resolve_global_scale_groups(torch.ones(experts, 3), experts, n_rows)


def test_as_3d_blocks_zero_copy_on_prefix_slice():
    """Prefix slice ``buf[:, :, :k_prev, :]`` reshapes to 3D without allocating or copying memory."""
    for bsz in (1, 3):
        buf = torch.randn(bsz, 7, 5, 16)
        prefix = buf[:, :, :3, :]
        view_3d = _as_3d_blocks(prefix, bsz * 7, 3, 16)
        assert view_3d.shape == (bsz * 7, 3, 16)
        assert view_3d.data_ptr() == prefix.data_ptr()
        torch.testing.assert_close(view_3d, prefix.contiguous().view(bsz * 7, 3, 16), rtol=0, atol=0)


def test_nvfp4_tc_gemm_graceful_fallback_when_unwarmed():
    """On CPU or before CUDA warm-up, ``nvfp4_tc_gemm`` cleanly returns None for Triton fallback."""
    a = torch.zeros((4, 64), dtype=torch.bfloat16)
    d = torch.zeros((2, 16, 32), dtype=torch.uint8)
    s = torch.ones((2, 16, 4), dtype=torch.float8_e4m3fn)
    g = torch.ones((2,), dtype=torch.float32)
    offs = torch.tensor([2, 4], dtype=torch.int32)
    assert not can_use_nvfp4_tc_gemm(a, d, g, 64, 16)
    assert nvfp4_tc_gemm_fwd(a, d, s, g, offs) is None
    assert nvfp4_tc_gemm_bwd_dx(torch.zeros((4, 16), dtype=torch.bfloat16), d, s, g, offs) is None
    assert dequant_triton.FUSED_LOWP_MM_BLOCK_K == 64


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
