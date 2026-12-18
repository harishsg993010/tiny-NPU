"""Reference fixed-point RMSNorm matching RTL rmsnorm_engine.sv."""
import numpy as np
from .quant import clamp_i8
from .layernorm_ref import RSQRT_LUT


def rmsnorm_fixed(x, gamma=None, rsqrt_lut=RSQRT_LUT):
    """
    Fixed-point RMSNorm matching RTL.

    x: int8 array [hidden_dim]
    gamma: int8 array [hidden_dim] (scale, Q1.7 format, optional)
    Returns: int8 array [hidden_dim]

    Formula: y[i] = x[i] * rsqrt(mean(x^2)) * gamma[i]
    """
    x = x.astype(np.int32)
    N = len(x)

    # Compute sum of squares (unsigned: x*x is always non-negative for signed)
    sum_sq = np.int64(0)
    for i in range(N):
        sum_sq += np.int64(x[i]) * np.int64(x[i])

    # Q16.16 mean square, normalized by powers of four to use the high-
    # precision part of the ROM (entry i represents mean square i * 256).
    # Compensate inverse RMS by powers of two, with no eight-bit wraparound.
    mean_q16 = int((sum_sq << 16) // N)
    normalized_mean = mean_q16
    inv_shift = 0
    while 0 < normalized_mean < (1 << 30):
        normalized_mean <<= 2
        inv_shift += 1
    index = normalized_mean >> 24
    inv_rms = (int(rsqrt_lut[index]) << inv_shift) if mean_q16 else 0

    # Apply: out[i] = (x[i] * gamma[i]) * inv_rms >> 16   (fused: multiply gamma first)
    result = np.zeros(N, dtype=np.int8)
    for i in range(N):
        if gamma is not None:
            xg = np.int64(x[i]) * np.int64(gamma[i])       # int8 * int8 = int16, no shift
            scaled = (xg * np.int64(inv_rms)) >> 16         # single >>16
        else:
            scaled = (np.int64(x[i]) * np.int64(inv_rms)) >> 16

        result[i] = np.clip(scaled, -128, 127).astype(np.int8)

    return result
