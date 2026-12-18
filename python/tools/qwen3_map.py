"""Shared constants for tiny Qwen3 slice inference demo.

Qwen3 keeps the LLaMA/Qwen2 architecture (RMSNorm, RoPE, GQA, SwiGLU) but:
  - removes QKV bias (unlike Qwen2)
  - adds QK-Norm: a per-head RMSNorm on Q and K applied before RoPE
  - uses tied embeddings on small checkpoints
  - uses a large RoPE base (theta = 1,000,000)

To let the LLaMA/Qwen2 and Qwen3 demos share one C++ testbench, the Qwen3
block keeps the llama_map.py layout unchanged and appends q_norm/k_norm
gamma vectors (each [HEAD_DIM] bytes) after the QKV bias region.
"""
import os

from llama_map import (
    HIDDEN, N_Q_HEADS, N_KV_HEADS, HEAD_DIM, FFN_DIM, N_LAYERS,
    VOCAB_SIZE, MAX_SEQ,
    WTE_OFFSET, WTE_SIZE, BLOCKS_OFFSET, LLAMA_BLOCK_SIZE,
    BLK_RMS1_GAMMA, BLK_WQ, BLK_WK, BLK_WV, BLK_WO,
    BLK_RMS2_GAMMA, BLK_W_GATE, BLK_W_UP, BLK_W_DOWN,
    BLK_BQ, BLK_BK, BLK_BV, LN_F_SIZE, LM_HEAD_SIZE,
    GEMM_SCALE, GEMM_SHIFT, GEMM_SHIFT_K16, GEMM_SHIFT_K128,
    quantize_tensor, quantize_gamma,
)

# ── Qwen3-specific configuration ───────────────────────────────────────
ARCH              = "qwen3"
ROPE_BASE         = 1000000.0

# QK-Norm gamma vectors appended after the QKV bias region
BLK_Q_NORM        = LLAMA_BLOCK_SIZE               # 37120, [HEAD_DIM] = 16B
BLK_K_NORM        = LLAMA_BLOCK_SIZE + HEAD_DIM    # 37136, [HEAD_DIM] = 16B
QWEN3_BLOCK_SIZE  = LLAMA_BLOCK_SIZE + 2 * HEAD_DIM  # 37152

QWEN3_LN_F_OFFSET    = BLOCKS_OFFSET + N_LAYERS * QWEN3_BLOCK_SIZE
QWEN3_LM_HEAD_OFFSET = QWEN3_LN_F_OFFSET + LN_F_SIZE
QWEN3_WEIGHTS_TOTAL  = QWEN3_LM_HEAD_OFFSET + LM_HEAD_SIZE

# ── HuggingFace Qwen3-0.6B source dimensions ───────────────────────────
HF_REPO       = "Qwen/Qwen3-0.6B"
HF_HIDDEN     = 1024
HF_N_HEADS    = 16
HF_N_KV_HEADS = 8
HF_HEAD_DIM   = 128
HF_FFN_DIM    = 3072


def write_model_meta(outdir, arch=ARCH, rope_base=ROPE_BASE,
                     block_size=QWEN3_BLOCK_SIZE,
                     weights_total=QWEN3_WEIGHTS_TOTAL,
                     has_qkv_bias=0, has_qk_norm=1, rope_source_head_dim=HEAD_DIM):
    """Write model_meta.txt consumed by the C++ demo testbench.

    Simple key=value lines keep the testbench dependency-free (no JSON parser).
    """
    path = os.path.join(outdir, "model_meta.txt")
    lines = [
        f"arch={arch}",
        f"rope_base={rope_base}",
        f"rope_source_head_dim={rope_source_head_dim}",
        f"block_size={block_size}",
        f"weights_total={weights_total}",
        f"has_qkv_bias={has_qkv_bias}",
        f"has_qk_norm={has_qk_norm}",
        f"n_layers={N_LAYERS}",
        f"hidden={HIDDEN}",
        f"n_q_heads={N_Q_HEADS}",
        f"n_kv_heads={N_KV_HEADS}",
        f"head_dim={HEAD_DIM}",
        f"ffn_dim={FFN_DIM}",
        f"vocab_size={VOCAB_SIZE}",
        f"max_seq={MAX_SEQ}",
        f"gemm_scale={GEMM_SCALE}",
        f"gemm_shift={GEMM_SHIFT}",
        f"gemm_shift_k16={GEMM_SHIFT_K16}",
        f"gemm_shift_k128={GEMM_SHIFT_K128}",
    ]
    with open(path, "w") as f:
        for line in lines:
            f.write(line + "\n")
    print(f"Model metadata -> {path}")
    return path
