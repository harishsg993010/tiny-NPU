#!/usr/bin/env python3
"""Analyze RMSNorm precision: current two-stage vs fused approach."""
import numpy as np, sys, os
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from golden.layernorm_ref import RSQRT_LUT
from golden.rmsnorm_ref import rmsnorm_fixed
from golden.gemm_ref import gemm_int8

def rmsnorm_inv_rms(x):
    """Return the Q16.16 inverse RMS using the legacy RTL ROM normalization."""
    x = x.astype(np.int32)
    N = len(x)
    sum_sq = np.int64(0)
    for i in range(N):
        sum_sq += np.int64(x[i]) * np.int64(x[i])
    mean_q16 = int((sum_sq << 16) // N)
    normalized_mean = mean_q16
    inv_shift = 0
    while 0 < normalized_mean < (1 << 30):
        normalized_mean <<= 2
        inv_shift += 1
    if mean_q16 == 0:
        return 0
    return int(RSQRT_LUT[normalized_mean >> 24]) << inv_shift


def two_stage_rmsnorm(x, gamma):
    """Non-fused approximation: normalize, requantize to int8, then apply gamma."""
    x = x.astype(np.int32)
    inv_rms = rmsnorm_inv_rms(x)
    result = np.zeros(len(x), dtype=np.int8)
    for i in range(len(x)):
        normalized = int((np.int64(x[i]) * np.int64(inv_rms)) >> 16)
        normalized = int(np.clip(normalized, -128, 127))
        scaled = int((np.int64(normalized) * np.int64(gamma[i])) >> 7) if gamma is not None else normalized
        result[i] = np.clip(scaled, -128, 127).astype(np.int8)
    return result


def fused_rmsnorm(x, gamma):
    """Fused RTL-compatible RMSNorm: multiply x*gamma first, then normalize."""
    x = x.astype(np.int32)
    inv_rms = rmsnorm_inv_rms(x)
    result = np.zeros(len(x), dtype=np.int8)
    for i in range(len(x)):
        if gamma is not None:
            xg = np.int64(x[i]) * np.int64(gamma[i])
            scaled = (xg * np.int64(inv_rms)) >> 16
        else:
            scaled = (np.int64(x[i]) * np.int64(inv_rms)) >> 16
        result[i] = np.clip(scaled, -128, 127).astype(np.int8)
    return result


# Generate test data matching random weight generator (seed=42)
rng = np.random.RandomState(42)
wte = rng.randint(-32, 33, (256, 64)).astype(np.int8)

# First block weights (consumed in same order as llama_gen_weights.py)
gamma1 = rng.randint(-64, 64, 64).astype(np.int8)
Wq_heads = [rng.randint(-4, 5, (64, 16)).astype(np.int8) for _ in range(4)]

x = wte[1]  # embedding for token 1

print("=== Element-level comparison (token 1 embedding) ===")
print("inv_rms/LUT computation:")
x32 = x.astype(np.int32)
sum_sq = sum(np.int64(x32[i])**2 for i in range(64))
mean_q16 = int((sum_sq << 16) // 64)
normalized_mean = mean_q16
inv_shift = 0
while 0 < normalized_mean < (1 << 30):
    normalized_mean <<= 2
    inv_shift += 1
inv = rmsnorm_inv_rms(x32)
print("  sum_sq=%d  mean_q16=%d  normalized_index=%d  inv_shift=%d  inv_rms=%d" % (
    sum_sq, mean_q16, normalized_mean >> 24, inv_shift, inv))
print()

# Per-element comparison (first 16 elements)
print("%3s %4s %4s | %7s %7s | %7s" % ("i", "x", "g", "old_s1", "old_out", "fused"))
print("-" * 50)
for i in range(16):
    xi, gi = int(x32[i]), int(gamma1[i])
    old_s1 = int((np.int64(xi) * np.int64(inv)) >> 16)
    old_out = int((old_s1 * np.int64(gi)) >> 7)
    fused_out = int((np.int64(xi) * np.int64(gi) * np.int64(inv)) >> 16)
    old_out = np.clip(old_out, -128, 127)
    fused_out = np.clip(fused_out, -128, 127)
    print("%3d %4d %4d | %7d %7d | %7d" % (i, xi, gi, old_s1, old_out, fused_out))

# Full vectors
old_out = two_stage_rmsnorm(x, gamma1)
new_out = rmsnorm_fixed(x, gamma1)
print()
print("OLD RMSNorm: nonzero=%d/64  absmax=%d  vals[:16]=%s" % (
    np.count_nonzero(old_out), np.abs(old_out).max(), old_out[:16].tolist()))
print("NEW RMSNorm: nonzero=%d/64  absmax=%d  vals[:16]=%s" % (
    np.count_nonzero(new_out), np.abs(new_out).max(), new_out[:16].tolist()))

# Downstream GEMM comparison (Q head 0, shift=9)
print()
print("=== Downstream Q-projection GEMM (head 0, K=64, shift=9) ===")
# Full sequence (4 tokens)
x_seq = wte[[1,2,3,4]]  # [4, 64]
old_rms = np.zeros_like(x_seq)
new_rms = np.zeros_like(x_seq)
for s in range(4):
    old_rms[s] = two_stage_rmsnorm(x_seq[s], gamma1)
    new_rms[s] = rmsnorm_fixed(x_seq[s], gamma1)

Wq0 = Wq_heads[0]
old_q = gemm_int8(old_rms, Wq0, scale=1, shift=9)
new_q = gemm_int8(new_rms, Wq0, scale=1, shift=9)
print("OLD Q[0]: nonzero=%d/%d  absmax=%d  row0=%s" % (
    np.count_nonzero(old_q), old_q.size, np.abs(old_q).max(), old_q[0].tolist()))
print("NEW Q[0]: nonzero=%d/%d  absmax=%d  row0=%s" % (
    np.count_nonzero(new_q), new_q.size, np.abs(new_q).max(), new_q[0].tolist()))

# Check if the fused approach would cause GEMM overflow
print()
print("=== Overflow check ===")
# Worst case: max RMSNorm output * max weight * K
max_rms = np.abs(new_rms).max()
max_dot = int(max_rms) * 4 * 64
print("Max fused RMSNorm output: %d" % max_rms)
print("Worst-case GEMM accumulator: %d * 4 * 64 = %d (int16 max=32767)" % (max_rms, max_dot))
print("After >>9: %d (fits int8: %s)" % (max_dot >> 9, "YES" if (max_dot >> 9) <= 127 else "NO"))
