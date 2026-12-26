"""CONTINUUM NVFP4 wire primitives and Triton IEEE-default matrix multiplication.

NOTE: _nvfp4_matmul_kernel unpacks NVFP4 nibbles and FP8 E4M3FN scales to FP32 and executes
tl.dot(a, tl.trans(b_nk), input_precision=INPUT_PRECISION). The correctness default is
input_precision="ieee" (FP32); TF32 is ONLY used when explicitly opted in via
input_precision="tf32" (NOT a native hardware FP4 MMA kernel).
"""

from __future__ import annotations

import math
import torch

try:
    import triton
    import triton.language as tl

    TRITON_AVAILABLE = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    TRITON_AVAILABLE = False

NVFP4_BLOCK_SIZE = 16
E2M1_MAX = 6.0
E4M3_MAX = 448.0

_E2M1_LUT = (
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
)


def _e2m1_lut(device: torch.device) -> torch.Tensor:
    return torch.tensor(_E2M1_LUT, dtype=torch.float32, device=device)


def _compute_global_scale_f32(global_amax: torch.Tensor) -> torch.Tensor:
    """Compute NVFP4 global scale using an explicit device-local float32 divisor (E4M3_MAX * E2M1_MAX = 2688.0)."""
    amax_f32 = global_amax.to(torch.float32)
    denom = torch.tensor(float(E4M3_MAX * E2M1_MAX), dtype=torch.float32, device=amax_f32.device)
    one = torch.ones((), dtype=torch.float32, device=amax_f32.device)
    return torch.where(amax_f32 > 0.0, torch.div(amax_f32, denom), one)


def _f32_to_e2m1(x: torch.Tensor) -> torch.Tensor:
    """Exact RNE float32 -> E2M1 4-bit code (matches csrc/nvfp4_ref.hpp)."""
    xf = x.to(torch.float32)
    sign = torch.signbit(xf).to(torch.uint8) << 3
    ax = xf.abs()
    mag = torch.full(xf.shape, 7, dtype=torch.uint8, device=xf.device)
    mag = torch.where(ax <= 5.0, torch.full_like(mag, 6), mag)
    mag = torch.where(ax < 3.5, torch.full_like(mag, 5), mag)
    mag = torch.where(ax <= 2.5, torch.full_like(mag, 4), mag)
    mag = torch.where(ax < 1.75, torch.full_like(mag, 3), mag)
    mag = torch.where(ax <= 1.25, torch.full_like(mag, 2), mag)
    mag = torch.where(ax < 0.75, torch.full_like(mag, 1), mag)
    mag = torch.where(~(ax > 0.25), torch.zeros_like(mag), mag)
    return sign | mag


def _f32_to_e4m3fn_u8(x: torch.Tensor) -> torch.Tensor:
    """Exact float32 -> FP8 E4M3FN byte representation (saturated to +/-448.0)."""
    xf = x.to(torch.float32)
    clamped = xf.clamp(-E4M3_MAX, E4M3_MAX)
    if hasattr(torch, "float8_e4m3fn"):
        return clamped.to(torch.float8_e4m3fn).view(torch.uint8)
    bits = clamped.view(torch.int32)
    sign = ((bits >> 24) & 0x80).to(torch.uint8)
    abs_bits = bits & 0x7FFFFFFF
    exp32 = (abs_bits >> 23) & 0xFF
    mant32 = abs_bits & 0x007FFFFF
    e = exp32 - 127 + 7
    out = sign.clone()
    is_norm = (exp32 > 0) & (e > 0) & (e <= 15)
    mant8 = mant32 >> 20
    rem = mant32 & 0x000FFFFF
    inc = ((rem > 0x00080000) | ((rem == 0x00080000) & ((mant8 & 1) != 0))).to(torch.int32)
    out_mant = mant8 + inc
    carry = (out_mant == 8).to(torch.int32)
    out_mant = out_mant & 0x7
    out_exp = e + carry
    sat = (out_exp > 15) | ((out_exp == 15) & (out_mant == 7))
    norm_u8 = torch.where(sat, torch.full_like(out_exp, 0x7E), (out_exp << 3) | out_mant).to(torch.uint8)
    out = torch.where(is_norm, sign | norm_u8, out)
    # Subnormal E4M3: 1..7 * 2^-9
    is_sub = (exp32 > 0) & (e <= 0) & (e >= -3)
    if is_sub.any():
        shift = (20 + (1 - e.clamp(-4, 0))).to(torch.int32)
        sig = (1 << 23) | mant32
        quot = sig >> shift
        rem_s = sig & ((1 << shift) - 1)
        half_s = 1 << (shift - 1)
        rnd = quot + ((rem_s > half_s) | ((rem_s == half_s) & ((quot & 1) != 0))).to(torch.int32)
        sub_u8 = torch.where(rnd >= 8, torch.full_like(rnd, 0x08), rnd).to(torch.uint8)
        out = torch.where(is_sub, sign | sub_u8, out)
    is_ovf = (exp32 > 0) & (e >= 16)
    return torch.where(is_ovf, sign | torch.full_like(out, 0x7E), out)


def _e4m3fn_u8_to_f32(u8: torch.Tensor) -> torch.Tensor:
    """Exact FP8 E4M3FN byte -> float32."""
    if hasattr(torch, "float8_e4m3fn"):
        return u8.view(torch.float8_e4m3fn).to(torch.float32)
    ui = u8.to(torch.int32)
    sign = torch.where((ui & 0x80) != 0, -1.0, 1.0)
    exp = (ui >> 3) & 0x0F
    mant = ui & 0x07
    sub = mant.to(torch.float32) * (2.0**-9)
    norm = (1.0 + mant.to(torch.float32) * 0.125) * torch.pow(2.0, (exp - 7).to(torch.float32))
    val = torch.where(exp == 0, sub, norm) * sign
    return torch.where((exp == 15) & (mant == 7), torch.full_like(val, float("nan")), val)


def unpack_nvfp4(
    packed: torch.Tensor,
    block_scales: torch.Tensor,
    global_scale: torch.Tensor,
    orig_shape: tuple[int, ...],
) -> torch.Tensor:
    """Unpack NVFP4 tensors back to float32 of shape `orig_shape`."""
    numel = math.prod(orig_shape)
    if numel == 0:
        return torch.empty(orig_shape, dtype=torch.float32, device=packed.device)
    p_c = packed.contiguous()
    s_c = block_scales.contiguous()
    lo = p_c & 0x0F
    hi = (p_c >> 4) & 0x0F
    nibbles = torch.stack((lo, hi), dim=1).reshape(-1)[:numel].to(torch.long)
    vals = _e2m1_lut(p_c.device)[nibbles]
    blk_idx = torch.arange(numel, device=p_c.device) // NVFP4_BLOCK_SIZE
    eff_s = _e4m3fn_u8_to_f32(s_c)[blk_idx] * global_scale.to(torch.float32)
    return (vals * eff_s).reshape(orig_shape)


if TRITON_AVAILABLE:

    @triton.jit
    def _nvfp4_matmul_kernel(
        a_ptr, b_packed_ptr, b_scales_ptr, out_ptr,
        global_scale, M, N, K,
        stride_am, stride_ak, stride_om, stride_on,
        BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
        INPUT_PRECISION: tl.constexpr = "ieee",
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
            a = tl.load(a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak, mask=a_mask, other=0.0).to(tl.float32)
            # Row-major B[N, K] packed along K into uint8 nibbles.
            lin = offs_n[:, None] * K + offs_k[None, :]
            b_mask = (offs_n[:, None] < N) & (offs_k[None, :] < K)
            byte_val = tl.load(b_packed_ptr + (lin >> 1), mask=b_mask, other=0).to(tl.uint8)
            nib = tl.where((lin & 1) == 0, byte_val & 0x0F, (byte_val >> 4) & 0x0F)
            sign = tl.where((nib & 8) != 0, -1.0, 1.0)
            mcode = nib & 7
            mag = tl.where(mcode == 0, 0.0,
                  tl.where(mcode == 1, 0.5,
                  tl.where(mcode == 2, 1.0,
                  tl.where(mcode == 3, 1.5,
                  tl.where(mcode == 4, 2.0,
                  tl.where(mcode == 5, 3.0,
                  tl.where(mcode == 6, 4.0, 6.0)))))))
            s_u8 = tl.load(b_scales_ptr + (lin // 16), mask=b_mask, other=0).to(tl.uint8)
            s_f32 = s_u8.to(tl.float8e4nv, bitcast=True).to(tl.float32) * global_scale
            b_nk = mag * sign * s_f32
            acc += tl.dot(a, tl.trans(b_nk), input_precision=INPUT_PRECISION)
        o_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
        tl.store(out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on, acc, mask=o_mask)
