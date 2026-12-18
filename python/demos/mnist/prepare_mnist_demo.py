#!/usr/bin/env python3
"""Prepare the real-task MNIST demo for tiny-npu Graph Mode.

Pipeline:
  1. Download MNIST (8x8 downsampled) and train a tiny MLP
       [1,64] -> Gemm -> ReLU -> Gemm -> [1,10]
     with quantization-aware training (QAT) that exactly mirrors the
     compiler's INT8 arithmetic:
       - weights/biases: per-tensor symmetric INT8
       - GEMM: INT32 accumulate, requant (acc + 2^(shift-1)) >> shift
       - bias: saturating INT8 EW_ADD
       - ReLU: INT8 clamp
  2. Export ONNX + calibration input (.npy) + evaluation samples
  3. Compute exact INT8 reference logits (matches compile.py/RTL) and an
     ideal real-valued reference (same quantized weights, no rounding/clipping)
  4. Optionally invoke the ONNX compiler to produce Graph Mode artifacts

Outputs (in --datadir):
  mnist_mlp.onnx, calib_input.npy, model_params.npz
  eval_samples.bin (int8 [N,64]), eval_labels.bin (uint8 [N])
  int8_ref_logits.bin (int8 [N,10]), float_pred.bin (uint8 [N])
  graph artifacts: program.bin, tdesc.bin, ddr_image.bin, io_meta.txt, ...
"""
import argparse
import math
import os
import subprocess
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
PY_DIR = os.path.join(REPO_ROOT, "python")
sys.path.insert(0, PY_DIR)
from onnx_compiler.compile import quantize_int8  # noqa: E402

try:
    import onnx
    from onnx import helper, TensorProto, numpy_helper
except ImportError:
    print("ERROR: onnx package required. Run: pip install onnx")
    sys.exit(1)


# =========================================================================
# Compiler-faithful INT8 arithmetic (numpy, for reference / QAT checks)
# =========================================================================
def quantize_weight_np(w):
    """Per-tensor symmetric INT8 quantization matching compile.quantize_int8."""
    q, _ = quantize_int8(np.asarray(w, dtype=np.float32).flatten())
    return q.reshape(w.shape)


def int8_gemm_bias_np(A, W, b, transpose_b=True):
    """INT8 GEMM + requant + optional saturating bias add.

    A: int8 [M,K]; W: int8 [N,K] if transpose_b else [K,N]; b: int8 [N] or None
    """
    A = np.asarray(A, dtype=np.int8)
    W = np.asarray(W, dtype=np.int8)
    if transpose_b:
        K = A.shape[1]
        acc = A.astype(np.int32) @ W.T.astype(np.int32)
    else:
        K = A.shape[1]
        acc = A.astype(np.int32) @ W.astype(np.int32)
    shift = max(0, int(math.ceil(math.log2(max(K, 1)))))
    prod = acc.astype(np.int64)
    if shift > 0:
        prod += (1 << (shift - 1))
    res = np.clip(prod >> shift, -128, 127).astype(np.int8)
    if b is not None:
        res = np.clip(res.astype(np.int16) + np.asarray(b, dtype=np.int8).astype(np.int16),
                      -128, 127).astype(np.int8)
    return res


def mlp_int8_ref(x_q, W1q, b1q, W2q, b2q):
    """Exact fixed-point forward matching compile.py golden + RTL."""
    h = int8_gemm_bias_np(x_q, W1q, b1q, transpose_b=True)
    h = np.maximum(h, 0).astype(np.int8)
    return int8_gemm_bias_np(h, W2q, b2q, transpose_b=True)


def train_float_baseline(x_train, y_train, x_test, y_test, hidden, epochs, seed=42):
    """Train an ordinary FP32 MLP of the same width as a reference baseline."""
    torch.manual_seed(seed)

    class FloatMLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.fc1 = nn.Linear(64, hidden)
            self.fc2 = nn.Linear(hidden, 10)

        def forward(self, x):
            return self.fc2(F.relu(self.fc1(x)))

    # Normalize int8 features back to ~[0,1] for standard FP32 training
    x_tr_f = x_train.float() / 126.0 + 0.5
    x_te_f = x_test.float() / 126.0 + 0.5
    model = FloatMLP()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        perm = torch.randperm(x_tr_f.size(0))
        for st in range(0, x_tr_f.size(0), 256):
            idx = perm[st:st + 256]
            logits = model(x_tr_f[idx])
            loss = F.cross_entropy(logits, y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    with torch.no_grad():
        pred_tr = model(x_tr_f).argmax(dim=1)
        pred_te = model(x_te_f).argmax(dim=1)
    acc_tr = float((pred_tr == y_train).float().mean() * 100.0)
    acc_te = float((pred_te == y_test).float().mean() * 100.0)
    print(f"  FP32 baseline: train_acc={acc_tr:.2f}% test_acc={acc_te:.2f}%")
    return pred_te.numpy().astype(np.uint8)


# =========================================================================
# QAT layers (exact integer forward, straight-through gradients)
# =========================================================================
def ste_round(x):
    # Match the RTL's add-half then arithmetic shift, including negative ties.
    return x + (torch.floor(x + 0.5) - x).detach()


def ste_clamp(x, lo, hi):
    return x + (torch.clamp(x, lo, hi) - x).detach()


def q_weight(w):
    """Per-tensor symmetric INT8 weight quantizer with STE.

    Forward returns exact INT8 integers; backward passes gradients straight to
    the latent float parameter (identity STE). This avoids the 1/scale gradient
    blow-up of naive `round(w / scale)`.
    """
    with torch.no_grad():
        amax = w.abs().max().clamp(min=1e-8)
        scale = amax / 127.0
        wq_val = torch.clamp(torch.round(w / scale), -127.0, 127.0)
    return w + (wq_val - w).detach()


def q_linear(x, w, b, in_dim):
    """Compile-faithful INT8 linear: (x @ wq.T) requant + bq."""
    shift = int(math.ceil(math.log2(max(in_dim, 1))))
    wq = q_weight(w)
    bq = q_weight(b)
    acc = x @ wq.t()
    y = acc / float(2 ** shift)
    yq = ste_clamp(ste_round(y), -128.0, 127.0)
    out = ste_clamp(yq + bq, -128.0, 127.0)
    return out


class QATMLP(nn.Module):
    def __init__(self, in_dim=64, hidden=64, out_dim=10):
        super().__init__()
        self.in_dim = in_dim
        self.hidden = hidden
        self.W1 = nn.Parameter(torch.randn(hidden, in_dim) * 0.08)
        self.b1 = nn.Parameter(torch.zeros(hidden))
        self.W2 = nn.Parameter(torch.randn(out_dim, hidden) * 0.08)
        self.b2 = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x):
        h = q_linear(x, self.W1, self.b1, self.in_dim)
        h = ste_clamp(h, 0.0, 127.0)          # INT8 ReLU
        y = q_linear(h, self.W2, self.b2, self.hidden)
        return y


# =========================================================================
# Data preparation
# =========================================================================
def load_mnist_8x8(data_dir, train, transform):
    from torchvision import datasets
    ds = datasets.MNIST(data_dir, train=train, download=True, transform=transform)
    loader = torch.utils.data.DataLoader(ds, batch_size=1024, shuffle=False, num_workers=0)
    xs, ys = [], []
    for images, labels in loader:
        small = F.adaptive_avg_pool2d(images, (8, 8)).reshape(images.size(0), -1)
        # Map [0,1] -> INT8 range [-63,63]. Using half of the INT8 range keeps
        # intermediate dot products in the sweet spot of the compiler's fixed
        # requant shift (shift = ceil(log2 K)).
        xq = torch.round(small * 126.0) - 63.0
        xs.append(xq)
        ys.append(labels)
    return torch.cat(xs, 0), torch.cat(ys, 0)


# =========================================================================
# ONNX export
# =========================================================================
def export_onnx(model, path, in_dim=64, out_dim=10):
    """Export ONNX with integer-valued INT8 weights.

    Because each tensor's max |value| is 127, the compiler's per-tensor
    symmetric quantizer sees scale = 1.0 and reproduces the trained INT8
    values exactly (no additional export rounding).
    """
    W1 = quantize_weight_np(model.W1.detach().cpu().numpy()).astype(np.float32)
    b1 = quantize_weight_np(model.b1.detach().cpu().numpy()).astype(np.float32)
    W2 = quantize_weight_np(model.W2.detach().cpu().numpy()).astype(np.float32)
    b2 = quantize_weight_np(model.b2.detach().cpu().numpy()).astype(np.float32)

    X = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, in_dim])
    Y = helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, out_dim])
    inits = [
        numpy_helper.from_array(W1, 'W1'),
        numpy_helper.from_array(b1, 'b1'),
        numpy_helper.from_array(W2, 'W2'),
        numpy_helper.from_array(b2, 'b2'),
    ]
    nodes = [
        helper.make_node('Gemm', ['input', 'W1', 'b1'], ['g1'],
                         alpha=1.0, beta=1.0, transB=1),
        helper.make_node('Relu', ['g1'], ['r1']),
        helper.make_node('Gemm', ['r1', 'W2', 'b2'], ['output'],
                         alpha=1.0, beta=1.0, transB=1),
    ]
    graph = helper.make_graph(nodes, 'mnist_mlp_8x8', [X], [Y], initializer=inits)
    m = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    m.ir_version = 7
    onnx.checker.check_model(m)
    onnx.save(m, path)
    print(f"Exported ONNX model -> {path}")
    return W1, b1, W2, b2


def main():
    ap = argparse.ArgumentParser(description="Prepare tiny-npu MNIST Graph Mode demo")
    ap.add_argument("--datadir", default=os.path.join(REPO_ROOT, "sim/verilator/build/graph_mnist"),
                    help="Output directory for demo artifacts")
    ap.add_argument("--data-dir", default=os.path.join(REPO_ROOT, "build/mnist_data"),
                    help="Directory containing torchvision MNIST cache")
    ap.add_argument("--hidden", type=int, default=160, help="Hidden layer width")
    ap.add_argument("--epochs", type=int, default=40, help="QAT epochs")
    ap.add_argument("--lr", type=float, default=5e-3, help="Learning rate")
    ap.add_argument("--num-eval", type=int, default=200, help="Test samples to package")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--reuse-model", action="store_true",
                    help="Reuse existing model_params.npz if present")
    ap.add_argument("--skip-compile", action="store_true",
                    help="Do not run compile.py after preparing artifacts")
    args = ap.parse_args()
    if args.num_eval <= 0:
        ap.error('--num-eval must be positive')

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    os.makedirs(args.datadir, exist_ok=True)

    from torchvision import transforms
    print("Loading MNIST (8x8 downsampled)...")
    tf = transforms.ToTensor()
    x_train, y_train = load_mnist_8x8(args.data_dir, train=True, transform=tf)
    x_test, y_test = load_mnist_8x8(args.data_dir, train=False, transform=tf)
    print(f"  train={tuple(x_train.shape)} test={tuple(x_test.shape)}")
    print(f"  input value range [{int(x_train.min())}, {int(x_train.max())}]")

    model = QATMLP(in_dim=64, hidden=args.hidden, out_dim=10)
    params_path = os.path.join(args.datadir, "model_params.npz")

    if args.reuse_model and os.path.exists(params_path):
        d = np.load(params_path)
        with torch.no_grad():
            model.W1.copy_(torch.from_numpy(d["W1"]))
            model.b1.copy_(torch.from_numpy(d["b1"]))
            model.W2.copy_(torch.from_numpy(d["W2"]))
            model.b2.copy_(torch.from_numpy(d["b2"]))
        print(f"Reused trained model from {params_path}")
    else:
        print(f"\nTraining QAT MLP (hidden={args.hidden}, epochs={args.epochs})...")
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
        batch_size = 256
        n_train = x_train.size(0)
        for epoch in range(args.epochs):
            model.train()
            perm = torch.randperm(n_train)
            total_loss = 0.0
            correct = 0
            seen = 0
            for start in range(0, n_train, batch_size):
                idx = perm[start:start + batch_size]
                xb = x_train[idx]
                yb = y_train[idx]
                logits = model(xb)
                # Cross-entropy on exact integer logits
                loss = F.cross_entropy(logits, yb)
                opt.zero_grad()
                loss.backward()
                opt.step()
                total_loss += float(loss.detach()) * xb.size(0)
                correct += int((logits.argmax(dim=1) == yb).sum())
                seen += xb.size(0)
            sched.step()
            print(f"  epoch {epoch + 1:2d}/{args.epochs}: "
                  f"loss={total_loss / seen:.4f} train_acc={correct / seen * 100:.2f}%")
        np.savez(params_path,
                 W1=model.W1.detach().numpy(), b1=model.b1.detach().numpy(),
                 W2=model.W2.detach().numpy(), b2=model.b2.detach().numpy())
        print(f"Saved model parameters -> {params_path}")

    # Export ONNX from pre-quantization float weights; compiler will quantize
    onnx_path = os.path.join(args.datadir, "mnist_mlp.onnx")
    W1, b1, W2, b2 = export_onnx(model, onnx_path, in_dim=64, out_dim=10)

    # Quantized weights that the compiler will produce
    W1q = quantize_weight_np(W1)
    b1q = quantize_weight_np(b1)
    W2q = quantize_weight_np(W2)
    b2q = quantize_weight_np(b2)

    # Sanity: QAT model integer forward should equal numpy INT8 reference
    with torch.no_grad():
        torch_out = model(x_train[:256]).numpy()
    np_out = mlp_int8_ref(x_train[:256].numpy().round().astype(np.int8),
                          W1q, b1q, W2q, b2q)
    np.testing.assert_array_equal(torch_out, np_out,
                                  err_msg='QAT forward differs from the INT8 reference')

    # Full test-set accuracy (INT8 exact arithmetic)
    x_test_np = x_test.numpy().round().astype(np.int8)
    y_test_np = y_test.numpy().astype(np.uint8)
    ref_logits_all = mlp_int8_ref(x_test_np, W1q, b1q, W2q, b2q)
    int8_acc = float((ref_logits_all.argmax(axis=1) == y_test_np).mean() * 100.0)
    print(f"Test accuracy (exact INT8 arithmetic): {int8_acc:.2f}%")

    # FP32 baseline MLP with the same architecture
    print("Training FP32 baseline MLP...")
    float_pred_all = train_float_baseline(
        x_train, y_train, x_test, y_test, args.hidden,
        epochs=max(12, args.epochs // 2), seed=args.seed)

    # Select evaluation subset deterministically
    rng = np.random.RandomState(args.seed)
    n_eval = min(args.num_eval, x_test_np.shape[0])
    sel = rng.permutation(x_test_np.shape[0])[:n_eval]
    eval_x = x_test_np[sel]
    eval_y = y_test_np[sel]
    eval_ref_logits = ref_logits_all[sel]
    eval_float_pred = float_pred_all[sel]

    with open(os.path.join(args.datadir, "eval_samples.bin"), "wb") as f:
        f.write(eval_x.tobytes())
    with open(os.path.join(args.datadir, "eval_labels.bin"), "wb") as f:
        f.write(eval_y.tobytes())
    with open(os.path.join(args.datadir, "int8_ref_logits.bin"), "wb") as f:
        f.write(eval_ref_logits.astype(np.int8).tobytes())
    with open(os.path.join(args.datadir, "float_pred.bin"), "wb") as f:
        f.write(eval_float_pred.tobytes())
    print(f"Packaged {n_eval} eval samples -> {args.datadir}")
    print(f"  INT8 accuracy on eval subset: "
          f"{(eval_ref_logits.argmax(axis=1) == eval_y).mean() * 100:.2f}%")

    # Calibration input: real sample scaled so max|x| = 127 => input scale = 1.0
    sample = eval_x[0].astype(np.int32)
    ma = int(np.max(np.abs(sample)))
    if ma == 0:
        calib = sample.astype(np.float32)
        calib[0] = 127.0
    else:
        calib = np.round(sample.astype(np.float32) * (127.0 / ma)).astype(np.float32)
    calib = np.clip(calib, -127, 127).reshape(1, 64)
    if float(np.max(np.abs(calib))) < 127.0:
        calib[0, 0] = 127.0
    np.save(os.path.join(args.datadir, "calib_input.npy"), calib)
    print(f"Calibration input saved (max|x|={float(np.max(np.abs(calib)))})")

    # Compile to Graph Mode artifacts
    if not args.skip_compile:
        compile_py = os.path.join(PY_DIR, "onnx_compiler", "compile.py")
        cmd = [
            sys.executable, compile_py,
            "--model", onnx_path,
            "--input-npy", os.path.join(args.datadir, "calib_input.npy"),
            "--outdir", args.datadir,
        ]
        print("\nRunning ONNX compiler:")
        print("  " + " ".join(cmd))
        subprocess.check_call(cmd)
    else:
        print("\nSkipped compile.py (--skip-compile)")

    print("\nNext steps:")
    print("  cd sim/verilator/build && cmake --build . --target mnist_infer -j$(nproc)")
    print(f"  ./mnist_infer --datadir {os.path.relpath(args.datadir, os.path.join(REPO_ROOT, 'sim/verilator/build'))}")
    print("  python python/tools/trace_report.py --datadir <graph_mnist> --out report.html")


if __name__ == "__main__":
    main()
