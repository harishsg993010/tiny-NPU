#!/usr/bin/env python3
"""Generate Qwen3 demo weights.bin + golden tokens from HuggingFace Qwen3-0.6B.

Downloads Qwen/Qwen3-0.6B, slices each weight tensor to our tiny NPU
dimensions (hidden=64, 4 layers, vocab=256), quantizes to int8, runs the
fixed-point golden model, and writes the same artifact set as
qwen_gen_weights_hf.py plus model_meta.txt.

Qwen3 differences from Qwen2:
  - QK-Norm: per-head RMSNorm (q_norm, k_norm) on Q/K before RoPE
  - No QKV bias
  - Tied embeddings on small checkpoints (no lm_head.weight)
  - RoPE theta = 1,000,000 instead of 10,000

Use --random to generate a synthetic Qwen3-structured model without network
access (useful for tests and for exploring the dataflow offline).

Outputs:
  weights.bin        - packed int8 weights (181440 bytes)
  model_meta.txt     - model metadata for the C++ demo testbench
  prompt_tokens.txt  - initial prompt token IDs
  golden_tokens.txt  - greedy-generated token IDs
  golden_logits.bin  - int8 logits at each step [N_GEN, VOCAB_SIZE]

Dependencies: huggingface_hub, safetensors, numpy (and torch for bfloat16)
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from qwen3_map import (
    HIDDEN, N_Q_HEADS, N_KV_HEADS, HEAD_DIM, FFN_DIM, N_LAYERS,
    VOCAB_SIZE, MAX_SEQ, ROPE_BASE, ARCH,
    WTE_OFFSET, WTE_SIZE, BLOCKS_OFFSET,
    BLK_RMS1_GAMMA, BLK_WQ, BLK_WK, BLK_WV, BLK_WO,
    BLK_RMS2_GAMMA, BLK_W_GATE, BLK_W_UP, BLK_W_DOWN,
    BLK_BQ, BLK_BK, BLK_BV, BLK_Q_NORM, BLK_K_NORM,
    QWEN3_BLOCK_SIZE, QWEN3_LN_F_OFFSET, QWEN3_LM_HEAD_OFFSET,
    QWEN3_WEIGHTS_TOTAL, HF_REPO, HF_HIDDEN, HF_N_HEADS,
    HF_N_KV_HEADS, HF_HEAD_DIM, HF_FFN_DIM,
    GEMM_SCALE, GEMM_SHIFT, GEMM_SHIFT_K16, GEMM_SHIFT_K128,
    quantize_tensor, quantize_gamma, write_model_meta,
)

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from golden.llama_infer_golden import TinyLLaMAGolden
from golden.layernorm_ref import RSQRT_LUT
from golden.softmax_ref import EXP_LUT, RECIP_LUT
from golden.silu_ref import make_silu_lut


def load_model_file(repo, filename):
    """Resolve either a local checkpoint directory or a Hugging Face repo."""
    if os.path.isdir(repo):
        path = os.path.join(repo, filename)
        if not os.path.isfile(path):
            raise FileNotFoundError(path)
        return path
    from huggingface_hub import hf_hub_download
    return hf_hub_download(repo_id=repo, filename=filename)


def load_hf_tensors(repo_id):
    """Load a safetensors checkpoint as numpy arrays."""
    from safetensors.torch import load_file

    try:
        path = load_model_file(repo_id, "model.safetensors")
        files = [path]
    except Exception:
        index_path = load_model_file(repo_id, "model.safetensors.index.json")
        with open(index_path) as f:
            index = json.load(f)
        shards = sorted(set(index["weight_map"].values()))
        files = [load_model_file(repo_id, s) for s in shards]

    tensors = {}
    for path in files:
        print(f"Loaded shard: {path}")
        loaded = load_file(path)
        for k, v in loaded.items():
            tensors[k] = v.float().numpy()
    return tensors


def load_hf_config(repo_id):
    """Load Qwen3 config.json (returns dims + rope theta)."""
    path = load_model_file(repo_id, "config.json")
    with open(path) as f:
        cfg = json.load(f)
    return cfg


def rope_channels(src_head_dim, tgt_head_dim):
    """Gather complete HF rotate_half pairs in adjacent-pair RTL order."""
    if tgt_head_dim <= 0 or tgt_head_dim % 2 or src_head_dim % 2 or tgt_head_dim > src_head_dim:
        raise ValueError('Invalid source or target RoPE dimension')
    half = np.arange(tgt_head_dim // 2)
    return np.stack((half, half + src_head_dim // 2), axis=1).ravel()


def slice_qkv(weight, src_n_heads, src_head_dim, src_hidden,
              tgt_n_heads, tgt_head_dim, tgt_hidden, rotary=False):
    """Slice Q/K/V projection weights to tiny per-head format.

    HF weight: [src_n_heads * src_head_dim, src_hidden]  (PyTorch row = output)
    Returns:   [tgt_n_heads, tgt_hidden, tgt_head_dim]
    """
    w = weight.reshape(src_n_heads, src_head_dim, src_hidden)
    channels = rope_channels(src_head_dim, tgt_head_dim) if rotary else slice(tgt_head_dim)
    w = w[:tgt_n_heads, channels, :tgt_hidden]
    return np.transpose(w, (0, 2, 1))


def slice_o_proj(weight, src_head_dim, tgt_n_heads, tgt_head_dim, tgt_hidden):
    """Slice O-projection to [tgt_hidden, tgt_hidden] gathering head indices."""
    wt = weight.T  # [src_n_heads * src_head_dim, src_hidden]
    input_indices = []
    for h in range(tgt_n_heads):
        start = h * src_head_dim
        input_indices.extend(range(start, start + tgt_head_dim))
    # The NPU multiplies attention @ Wo without a transpose flag.
    return wt[input_indices, :tgt_hidden]


def slice_qk_norm(gamma, src_head_dim, tgt_head_dim):
    """Slice per-head QK-Norm gamma [src_head_dim] -> [tgt_head_dim]."""
    return quantize_gamma(gamma[rope_channels(src_head_dim, tgt_head_dim)])


def extract_weights(tensors, cfg_dims):
    """Extract and quantize all Qwen3 weights to our NPU format."""
    hf_hidden = cfg_dims["hidden"]
    hf_n_heads = cfg_dims["n_heads"]
    hf_n_kv_heads = cfg_dims["n_kv_heads"]
    hf_head_dim = cfg_dims["head_dim"]

    # ── Embedding ────────────────────────────────────────────────────
    wte_fp = tensors["model.embed_tokens.weight"][:VOCAB_SIZE, :HIDDEN]
    wte = quantize_tensor(wte_fp)

    blocks_weights = []
    for i in range(N_LAYERS):
        prefix = f"model.layers.{i}"
        bw = {}

        bw['rms1_gamma'] = quantize_gamma(
            tensors[f"{prefix}.input_layernorm.weight"][:HIDDEN])

        q_weight = tensors[f"{prefix}.self_attn.q_proj.weight"]
        q_sliced = slice_qkv(q_weight, hf_n_heads, hf_head_dim, hf_hidden,
                             N_Q_HEADS, HEAD_DIM, HIDDEN, rotary=True)
        bw['Wq'] = np.zeros((N_Q_HEADS, HIDDEN, HEAD_DIM), dtype=np.int8)
        for h in range(N_Q_HEADS):
            bw['Wq'][h] = quantize_tensor(q_sliced[h])

        k_weight = tensors[f"{prefix}.self_attn.k_proj.weight"]
        k_sliced = slice_qkv(k_weight, hf_n_kv_heads, hf_head_dim, hf_hidden,
                             N_KV_HEADS, HEAD_DIM, HIDDEN, rotary=True)
        bw['Wk'] = np.zeros((N_KV_HEADS, HIDDEN, HEAD_DIM), dtype=np.int8)
        for h in range(N_KV_HEADS):
            bw['Wk'][h] = quantize_tensor(k_sliced[h])

        v_weight = tensors[f"{prefix}.self_attn.v_proj.weight"]
        v_sliced = slice_qkv(v_weight, hf_n_kv_heads, hf_head_dim, hf_hidden,
                             N_KV_HEADS, HEAD_DIM, HIDDEN)
        bw['Wv'] = np.zeros((N_KV_HEADS, HIDDEN, HEAD_DIM), dtype=np.int8)
        for h in range(N_KV_HEADS):
            bw['Wv'][h] = quantize_tensor(v_sliced[h])

        # QK-Norm gamma vectors (shared across heads, [head_dim])
        bw['q_norm'] = slice_qk_norm(
            tensors[f"{prefix}.self_attn.q_norm.weight"], hf_head_dim, HEAD_DIM)
        bw['k_norm'] = slice_qk_norm(
            tensors[f"{prefix}.self_attn.k_norm.weight"], hf_head_dim, HEAD_DIM)

        # Qwen3 has no QKV bias (keep zeroed bytes for layout compatibility)
        bw['bq'] = np.zeros(N_Q_HEADS * HEAD_DIM, dtype=np.int8)
        bw['bk'] = np.zeros(N_KV_HEADS * HEAD_DIM, dtype=np.int8)
        bw['bv'] = np.zeros(N_KV_HEADS * HEAD_DIM, dtype=np.int8)

        o_weight = tensors[f"{prefix}.self_attn.o_proj.weight"]
        bw['Wo'] = quantize_tensor(
            slice_o_proj(o_weight, hf_head_dim, N_Q_HEADS, HEAD_DIM, HIDDEN))

        bw['rms2_gamma'] = quantize_gamma(
            tensors[f"{prefix}.post_attention_layernorm.weight"][:HIDDEN])

        gate_w = tensors[f"{prefix}.mlp.gate_proj.weight"]
        bw['W_gate'] = quantize_tensor(gate_w.T[:HIDDEN, :FFN_DIM])
        up_w = tensors[f"{prefix}.mlp.up_proj.weight"]
        bw['W_up'] = quantize_tensor(up_w.T[:HIDDEN, :FFN_DIM])
        down_w = tensors[f"{prefix}.mlp.down_proj.weight"]
        bw['W_down'] = quantize_tensor(down_w.T[:FFN_DIM, :HIDDEN])

        blocks_weights.append(bw)

    ln_f_gamma = quantize_gamma(tensors["model.norm.weight"][:HIDDEN])

    # Tied embeddings on small Qwen3 checkpoints: reuse wte if no lm_head
    if "lm_head.weight" in tensors:
        lm_head_w = quantize_tensor(
            tensors["lm_head.weight"][:VOCAB_SIZE, :HIDDEN])
    else:
        print("  lm_head.weight not found -> using tied embed_tokens.weight")
        lm_head_w = wte

    return wte, blocks_weights, ln_f_gamma, lm_head_w


def make_random_weights(rng):
    """Generate synthetic Qwen3-structured weights with identical layout."""
    wte = rng.randint(-32, 33, (VOCAB_SIZE, HIDDEN)).astype(np.int8)
    blocks_weights = []
    for _ in range(N_LAYERS):
        bw = {}
        bw['rms1_gamma'] = rng.randint(-64, 64, HIDDEN).astype(np.int8)
        bw['Wq'] = np.zeros((N_Q_HEADS, HIDDEN, HEAD_DIM), dtype=np.int8)
        for h in range(N_Q_HEADS):
            bw['Wq'][h] = rng.randint(-4, 5, (HIDDEN, HEAD_DIM)).astype(np.int8)
        bw['Wk'] = np.zeros((N_KV_HEADS, HIDDEN, HEAD_DIM), dtype=np.int8)
        for h in range(N_KV_HEADS):
            bw['Wk'][h] = rng.randint(-4, 5, (HIDDEN, HEAD_DIM)).astype(np.int8)
        bw['Wv'] = np.zeros((N_KV_HEADS, HIDDEN, HEAD_DIM), dtype=np.int8)
        for h in range(N_KV_HEADS):
            bw['Wv'][h] = rng.randint(-4, 5, (HIDDEN, HEAD_DIM)).astype(np.int8)
        bw['Wo'] = rng.randint(-4, 5, (HIDDEN, HIDDEN)).astype(np.int8)
        bw['rms2_gamma'] = rng.randint(-64, 64, HIDDEN).astype(np.int8)
        bw['W_gate'] = rng.randint(-4, 5, (HIDDEN, FFN_DIM)).astype(np.int8)
        bw['W_up'] = rng.randint(-4, 5, (HIDDEN, FFN_DIM)).astype(np.int8)
        bw['W_down'] = rng.randint(-4, 5, (FFN_DIM, HIDDEN)).astype(np.int8)
        # QK-Norm gamma near 1.0 in Q1.7 (positive, around +127)
        bw['q_norm'] = rng.randint(64, 128, HEAD_DIM).astype(np.int8)
        bw['k_norm'] = rng.randint(64, 128, HEAD_DIM).astype(np.int8)
        bw['bq'] = np.zeros(N_Q_HEADS * HEAD_DIM, dtype=np.int8)
        bw['bk'] = np.zeros(N_KV_HEADS * HEAD_DIM, dtype=np.int8)
        bw['bv'] = np.zeros(N_KV_HEADS * HEAD_DIM, dtype=np.int8)
        blocks_weights.append(bw)
    ln_f_gamma = rng.randint(-64, 64, HIDDEN).astype(np.int8)
    lm_head_w = rng.randint(-4, 5, (VOCAB_SIZE, HIDDEN)).astype(np.int8)
    return wte, blocks_weights, ln_f_gamma, lm_head_w


def pack_weights(outdir, wte, blocks_weights, ln_f_gamma, lm_head_w):
    """Pack weights into the Qwen3 weights.bin layout."""
    buf = bytearray(QWEN3_WEIGHTS_TOTAL)

    def put(offset, arr):
        flat = arr.flatten().astype(np.int8)
        buf[offset:offset + len(flat)] = flat.tobytes()

    put(WTE_OFFSET, wte)
    for i in range(N_LAYERS):
        base = BLOCKS_OFFSET + i * QWEN3_BLOCK_SIZE
        bw = blocks_weights[i]
        put(base + BLK_RMS1_GAMMA, bw['rms1_gamma'])
        put(base + BLK_WQ, np.concatenate(
            [bw['Wq'][h] for h in range(N_Q_HEADS)], axis=0))
        put(base + BLK_WK, np.concatenate(
            [bw['Wk'][h] for h in range(N_KV_HEADS)], axis=0))
        put(base + BLK_WV, np.concatenate(
            [bw['Wv'][h] for h in range(N_KV_HEADS)], axis=0))
        put(base + BLK_WO, bw['Wo'])
        put(base + BLK_RMS2_GAMMA, bw['rms2_gamma'])
        put(base + BLK_W_GATE, bw['W_gate'])
        put(base + BLK_W_UP, bw['W_up'])
        put(base + BLK_W_DOWN, bw['W_down'])
        put(base + BLK_BQ, bw['bq'])
        put(base + BLK_BK, bw['bk'])
        put(base + BLK_BV, bw['bv'])
        put(base + BLK_Q_NORM, bw['q_norm'])
        put(base + BLK_K_NORM, bw['k_norm'])

    put(QWEN3_LN_F_OFFSET, ln_f_gamma)
    put(QWEN3_LM_HEAD_OFFSET, lm_head_w)

    weights_path = os.path.join(outdir, "weights.bin")
    with open(weights_path, "wb") as f:
        f.write(buf)
    print(f"Wrote {len(buf)} bytes -> {weights_path}")
    return weights_path


def run_golden(outdir, wte, blocks_weights, ln_f_gamma, lm_head_w,
               prompt, n_gen, rope_base, rope_source_head_dim=HEAD_DIM):
    """Run multi-step greedy decode and write golden artifacts."""
    model = TinyLLaMAGolden(
        hidden=HIDDEN, n_q_heads=N_Q_HEADS, n_kv_heads=N_KV_HEADS,
        head_dim=HEAD_DIM, ffn_dim=FFN_DIM, max_seq=MAX_SEQ,
        scale=GEMM_SCALE, shift_k64=GEMM_SHIFT, shift_k16=GEMM_SHIFT_K16,
        shift_k128=GEMM_SHIFT_K128, rope_base=rope_base, rope_source_head_dim=rope_source_head_dim,
    )
    # Keep the reference independent of RTL files by using the frozen legacy
    # ROM tables and the formula-derived SiLU table.
    model.use_rtl_tables(RSQRT_LUT, EXP_LUT, RECIP_LUT, make_silu_lut())

    tokens = list(prompt)
    generated = []
    all_logits = []
    for step in range(n_gen):
        logits = model.forward(
            np.array(tokens, dtype=np.int32),
            wte, blocks_weights, ln_f_gamma, lm_head_w,
        )
        logits_flat = logits[0]
        all_logits.append(logits_flat.copy())
        next_tok = int(np.argmax(logits_flat))
        generated.append(next_tok)
        tokens.append(next_tok)
        print(f"  Step {step}: token={next_tok}  logits[0:8]={logits_flat[:8].tolist()}")

    prompt_path = os.path.join(outdir, "prompt_tokens.txt")
    with open(prompt_path, "w") as f:
        for t in prompt:
            f.write(f"{t}\n")
    print(f"Prompt tokens -> {prompt_path}")

    golden_path = os.path.join(outdir, "golden_tokens.txt")
    with open(golden_path, "w") as f:
        for t in generated:
            f.write(f"{t}\n")
    print(f"Golden tokens ({len(generated)}): {generated} -> {golden_path}")

    logits_path = os.path.join(outdir, "golden_logits.bin")
    logits_arr = np.array(all_logits, dtype=np.int8)
    with open(logits_path, "wb") as f:
        f.write(logits_arr.tobytes())
    print(f"Golden logits [{logits_arr.shape}] -> {logits_path}")


def main():
    ap = argparse.ArgumentParser(
        description="Generate Qwen3 demo weights + golden for the NPU")
    ap.add_argument("--outdir", default=".", help="Output directory")
    ap.add_argument("--prompt", default="1,2,3,4",
                    help="Comma-separated prompt tokens")
    ap.add_argument("--gen-tokens", type=int, default=4,
                    help="Number of tokens to generate")
    ap.add_argument("--model-id", default=HF_REPO,
                    help="Hugging Face model ID or local checkpoint directory")
    ap.add_argument("--random", action="store_true",
                    help="Use synthetic random Qwen3-structured weights")
    ap.add_argument("--seed", type=int, default=42,
                    help="Seed for --random mode")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    prompt = [int(t) for t in args.prompt.split(",")]
    n_gen = args.gen_tokens
    if not all(0 <= token < VOCAB_SIZE for token in prompt):
        ap.error(f'prompt tokens must be in [0, {VOCAB_SIZE})')
    if n_gen < 1 or len(prompt) + n_gen - 1 > MAX_SEQ:
        ap.error(f'generation requires at least one step and at most {MAX_SEQ} input tokens per step')

    print(f"Config: HIDDEN={HIDDEN} N_Q_HEADS={N_Q_HEADS} N_KV_HEADS={N_KV_HEADS}")
    print(f"        FFN_DIM={FFN_DIM} N_LAYERS={N_LAYERS} VOCAB={VOCAB_SIZE}")
    rope_base = float(ROPE_BASE)
    rope_source_head_dim = HEAD_DIM
    print(f"        prompt={prompt} gen_tokens={n_gen} rope_base={rope_base}")

    if args.random:
        print(f"\nGenerating random Qwen3 weights (seed={args.seed})...")
        rng = np.random.RandomState(args.seed)
        wte, blocks_weights, ln_f_gamma, lm_head_w = make_random_weights(rng)
    else:
        print(f"\nLoading {args.model_id} config + weights...")
        cfg = load_hf_config(args.model_id)
        if cfg.get('model_type') != 'qwen3' or cfg.get('rope_scaling'):
            ap.error('This exporter requires a Qwen3 text checkpoint with standard RoPE')
        hf_dims = {
            "hidden": cfg["hidden_size"],
            "n_heads": cfg["num_attention_heads"],
            "n_kv_heads": cfg["num_key_value_heads"],
            "head_dim": cfg.get("head_dim", cfg["hidden_size"] // cfg["num_attention_heads"]),
        }
        rope_base = float(cfg.get("rope_theta", rope_base))
        rope_source_head_dim = hf_dims['head_dim']

        tensors = load_hf_tensors(args.model_id)
        print(f"Loaded {len(tensors)} tensors")
        print(f"Source: hidden={hf_dims['hidden']}, heads={hf_dims['n_heads']}, "
              f"kv_heads={hf_dims['n_kv_heads']}, head_dim={hf_dims['head_dim']}, "
              f"rope_theta={rope_base}")

        wte, blocks_weights, ln_f_gamma, lm_head_w = extract_weights(tensors, hf_dims)

    print("Packing weights...")
    pack_weights(args.outdir, wte, blocks_weights, ln_f_gamma, lm_head_w)
    write_model_meta(args.outdir, arch=ARCH, rope_base=rope_base,
                     block_size=QWEN3_BLOCK_SIZE,
                     weights_total=QWEN3_WEIGHTS_TOTAL,
                     has_qkv_bias=0, has_qk_norm=1,
                     rope_source_head_dim=rope_source_head_dim)

    print("\nRunning golden inference...")
    run_golden(args.outdir, wte, blocks_weights, ln_f_gamma, lm_head_w,
               prompt, n_gen, rope_base, rope_source_head_dim)

    print("\nDone. Run: ./llama_demo_infer --datadir", args.outdir)


if __name__ == "__main__":
    main()
