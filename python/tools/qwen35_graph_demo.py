#!/usr/bin/env python3
"""Run Qwen3.5-0.8B first-four-layer slices on the original Graph RTL core."""

import argparse
from dataclasses import dataclass
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from onnx_compiler.compile import (
    DDR_GRAPH_IO_BASE, DTYPE_FP16, GFLAG_TRANSPOSE_B, OP_G_DMA_LOAD, OP_G_DMA_STORE,
    OP_G_END, OP_G_EW_ADD, OP_G_EW_MUL, OP_G_EW_SUB, OP_G_FP16_LUT, OP_G_GEMM,
    OP_G_SLICE, OP_G_SOFTMAX, encode_instr, encode_tdesc,
)
from tools.qwen35_slice_demo import (
    FFN, HEAD_DIM, HEADS, HIDDEN, LAYER_TYPES, VOCAB, load_slice,
)

QKV = 3 * HEADS * HEAD_DIM
HISTORY = 3
MAX_POSITIONS = 32
SRAM_BYTES = 64 * 1024
PROGRAM_WORDS = 1024
MAX_WEIGHT_ELEMENTS = max(QKV * HIDDEN, FFN * HIDDEN, HIDDEN * FFN)


@dataclass(frozen=True)
class Tensor:
    address: int
    rows: int
    cols: int
    ddr: int = 0

    @property
    def elements(self):
        return self.rows * self.cols

    def view(self, offset, cols, rows=1):
        if not 0 <= offset <= self.elements - rows * cols:
            raise ValueError('Tensor view is out of bounds')
        return Tensor(self.address + 2 * offset, rows, cols)


class Program:
    def __init__(self):
        self.instructions = []
        self.ddr = bytearray()
        self.cursor = self.peak = 0
        self.constants = {}
        self.temp_pool = {}

    def emit(self, op, dst=None, a=None, b=None, **fields):
        self.instructions.append((op, dst, a, b, fields))

    def reserve(self, cols, rows=1):
        t = Tensor(self.cursor, rows, cols)
        self.cursor += 2 * t.elements
        self.peak = max(self.peak, self.cursor)
        if self.peak > SRAM_BYTES:
            raise ValueError(f'Graph program needs {self.peak} bytes of SRAM0, limit {SRAM_BYTES}')
        return t

    def tmp(self, cols, rows=1):
        pool = self.temp_pool.setdefault((rows, cols), [])
        return pool.pop() if pool else self.reserve(cols, rows)

    def free(self, t):
        if t is not None and t.ddr == 0:
            self.temp_pool.setdefault((t.rows, t.cols), []).append(t)

    def set_cursor(self, cursor):
        self.cursor = cursor
        self.temp_pool.clear()

    def source(self, dest, data):
        data = np.asarray(data, dtype='<f2').reshape(-1)
        if data.size != dest.elements or not np.isfinite(data).all():
            raise ValueError('Invalid FP16 input to Graph program')
        source = Tensor(dest.address, dest.rows, dest.cols, len(self.ddr))
        self.ddr += data.tobytes()
        return source

    def load(self, dest, data):
        self.emit(OP_G_DMA_LOAD, a=self.source(dest, data))

    def constant(self, data):
        data = np.atleast_2d(np.asarray(data, dtype='<f2'))
        key = data.shape, data.tobytes()
        if key not in self.constants:
            t = self.reserve(data.shape[1], data.shape[0])
            self.load(t, data)
            self.constants[key] = t
        return self.constants[key]

    def ew(self, op, a, b, dst=None):
        dst = dst if dst is not None else self.reserve(a.cols, a.rows)
        self.emit(op, dst, a, b)
        return dst

    def gemm(self, a, b, transpose=False):
        if a.cols != (b.cols if transpose else b.rows):
            raise ValueError('GEMM input shapes do not match')
        dst = self.reserve(b.rows if transpose else b.cols, a.rows)
        self.emit(OP_G_GEMM, dst, a, b, flags=GFLAG_TRANSPOSE_B if transpose else 0)
        return dst

    def gemm_into(self, a, b, dst, transpose=False):
        if a.cols != (b.cols if transpose else b.rows):
            raise ValueError('GEMM input shapes do not match')
        expected = (b.rows if transpose else b.cols, a.rows)
        if (dst.cols, dst.rows) != expected:
            raise ValueError('GEMM destination shape does not match')
        self.emit(OP_G_GEMM, dst, a, b, flags=GFLAG_TRANSPOSE_B if transpose else 0)
        return dst

    def copy(self, a, dst):
        if a.elements != dst.elements:
            raise ValueError('Graph copy size mismatch')
        n = 2 * a.elements
        self.emit(OP_G_SLICE, dst, a, imm1=(1 << 16) | n, imm2=n)

    def save(self, path):
        if not self.instructions or self.instructions[-1][0] != OP_G_END:
            raise ValueError('Graph program must end explicitly')

        def operands(instr):
            return [tensor for tensor in instr[1:4] if tensor is not None]

        body = self.instructions[:-1]
        groups = []
        start = 0
        while start < len(body):
            used = set()
            end_index = start
            while end_index < len(body) and end_index - start < PROGRAM_WORDS - 1:
                new = set(operands(body[end_index]))
                if end_index > start and len(used | new) > 256:
                    break
                used.update(new)
                end_index += 1
            groups.append(body[start:end_index])
            start = end_index
        if not groups:
            groups = [[]]

        end = encode_instr(OP_G_END)
        for page_index, group in enumerate(groups):
            order = []
            seen = set()
            for instr in group:
                for tensor in operands(instr):
                    if tensor not in seen:
                        seen.add(tensor)
                        order.append(tensor)
            local = {tensor: index for index, tensor in enumerate(order)}
            encoded = []
            for op, dst, a, b, fields in group:
                encoded.append(encode_instr(
                    op, dst=local.get(dst, 0), src0=local.get(a, 0),
                    src1=local.get(b, 0), **fields,
                ))
            filename = 'program.bin' if page_index == 0 else f'program.{page_index}.bin'
            path.joinpath(filename).write_bytes(b''.join(encoded) + end)
            tdesc_name = 'tdesc.bin' if len(groups) == 1 else f'tdesc.{page_index}.bin'
            path.joinpath(tdesc_name).write_bytes(b''.join(
                encode_tdesc(tensor.ddr, tensor.address, 2 * tensor.elements,
                             (tensor.rows, tensor.cols), dtype=DTYPE_FP16)
                for tensor in order
            ))
        path.joinpath('ddr_image.bin').write_bytes(self.ddr)
        return len(groups)


def activation_tables():
    bits = np.arange(256, dtype='<u2') << 8
    x = bits.view('<f2').astype(np.float64)
    x = np.nan_to_num(x, nan=0.0, posinf=65504, neginf=-65504)
    return (
        np.exp(-np.logaddexp(0.0, -x)),
        np.logaddexp(0.0, x),
        np.exp(np.minimum(x, 0.0)),
        1.0 / np.sqrt(np.maximum(x, 2 ** -24)),
    )


def rope_table(model):
    theta = model.config.rope_parameters['rope_theta']
    angle = np.arange(MAX_POSITIONS)[:, None] * theta ** (-np.arange(2) / 2)
    return np.c_[np.cos(angle), np.sin(angle)]


def mask_table():
    positions = np.arange(MAX_POSITIONS)
    return np.where(positions[None, :] <= positions[:, None], 0.0, -1000.0)


def add_constants(p, model, layers):
    weight = lambda t: t.detach().float().numpy()
    sigmoid, softplus, exp_neg, rsqrt = activation_tables()
    named = dict(
        sigmoid=sigmoid, softplus=softplus, exp_neg=exp_neg, rsqrt=rsqrt,
        rope=rope_table(model), mask=mask_table(),
        final_gamma=1.0 + weight(model.model.norm.weight),
        enlarge=16, half=0.5, three_halves=1.5,
        qscale=HEAD_DIM ** -0.5, inv_hidden=1.0 / HIDDEN,
        inv_head=1.0 / HEAD_DIM, eps=model.config.rms_norm_eps * 256,
        l2_eps=1e-6 * 256,
    )
    for li, layer in enumerate(layers):
        w = {name: weight(value) for name, value in layer.state_dict().items()}
        named[f'{li}:in_gamma'] = 1.0 + w['input_layernorm.weight']
        named[f'{li}:post_gamma'] = 1.0 + w['post_attention_layernorm.weight']
        if hasattr(layer, 'linear_attn'):
            named[f'{li}:gate_gamma'] = w['linear_attn.norm.weight']
            named[f'{li}:dt_bias'] = w['linear_attn.dt_bias']
            named[f'{li}:neg_exp_a'] = -np.exp(w['linear_attn.A_log'])
        else:
            named[f'{li}:q_gamma'] = 1.0 + w['self_attn.q_norm.weight']
            named[f'{li}:k_gamma'] = 1.0 + w['self_attn.k_norm.weight']

    cache = {}
    chunks = []
    total = 0
    for value in named.values():
        array = np.atleast_2d(np.asarray(value, dtype='<f2'))
        key = array.shape, array.tobytes()
        if key not in cache:
            cache[key] = total
            chunks.append(array.reshape(-1))
            total += array.size
    blob = p.reserve(total)
    p.load(blob, np.concatenate(chunks))
    views = {}
    for name, value in named.items():
        array = np.atleast_2d(np.asarray(value, dtype='<f2'))
        key = array.shape, array.tobytes()
        views[name] = blob.view(cache[key], array.shape[1], array.shape[0])
    constants = {name: views[name] for name in (
        'sigmoid', 'softplus', 'exp_neg', 'rsqrt', 'rope', 'mask',
        'final_gamma', 'enlarge', 'half', 'three_halves', 'qscale',
        'inv_hidden', 'inv_head', 'eps', 'l2_eps',
    )}
    per_layer = []
    for li, layer in enumerate(layers):
        names = ['in_gamma', 'post_gamma']
        names += ['gate_gamma', 'dt_bias', 'neg_exp_a'] if hasattr(layer, 'linear_attn') else ['q_gamma', 'k_gamma']
        per_layer.append({name: views[f'{li}:{name}'] for name in names})
    return constants, per_layer


def lower_slice(model, embeddings=None, host_step=False, position=0):
    if host_step and embeddings is not None:
        raise ValueError('Host-step programs read embeddings from SRAM')
    p = Program()
    layers = model.model.layers
    constants, layer_constants = add_constants(p, model, layers)
    sigmoid = constants['sigmoid']
    softplus = constants['softplus']
    exp_neg = constants['exp_neg']
    rsqrt = constants['rsqrt']
    rope = constants['rope']
    mask_table_t = constants['mask']
    enlarge, half, three_halves = constants['enlarge'], constants['half'], constants['three_halves']
    qscale, inv_hidden, inv_head = constants['qscale'], constants['inv_hidden'], constants['inv_head']
    eps, l2_eps = constants['eps'], constants['l2_eps']

    def add(a, b, dst=None):
        return p.ew(OP_G_EW_ADD, a, b, dst)

    def sub(a, b, dst=None):
        return p.ew(OP_G_EW_SUB, a, b, dst)

    def mul(a, b, dst=None):
        return p.ew(OP_G_EW_MUL, a, b, dst)

    def lookup(x, table):
        return p.ew(OP_G_FP16_LUT, x, table)

    def silu(x):
        return mul(x, lookup(x, sigmoid))

    def norm(x, mean, gamma=None):
        out = p.tmp(x.cols, x.rows)
        xs = p.tmp(x.cols, x.rows)
        p.ew(OP_G_EW_MUL, x, enlarge, xs)
        square_sum = p.tmp(1, 1)
        p.gemm_into(xs, xs, square_sum, transpose=True)
        v = p.tmp(1, 1)
        if mean is not None:
            p.ew(OP_G_EW_MUL, square_sum, mean, v)
            p.ew(OP_G_EW_ADD, v, eps, v)
        else:
            p.ew(OP_G_EW_ADD, square_sum, l2_eps, v)
        seed = p.tmp(1, 1)
        p.ew(OP_G_FP16_LUT, v, rsqrt, seed)
        tmp = p.tmp(1, 1)
        p.ew(OP_G_EW_MUL, v, seed, tmp)
        p.ew(OP_G_EW_MUL, tmp, seed, tmp)
        p.ew(OP_G_EW_MUL, tmp, half, tmp)
        p.ew(OP_G_EW_SUB, three_halves, tmp, tmp)
        p.ew(OP_G_EW_MUL, seed, tmp, tmp)
        p.ew(OP_G_EW_MUL, xs, tmp, out)
        if gamma is not None:
            p.ew(OP_G_EW_MUL, out, gamma, out)
        for tensor in (xs, square_sum, v, seed, tmp):
            p.free(tensor)
        return out

    if host_step:
        tokens = 1
        input_x = p.reserve(HIDDEN)
        logits = p.reserve(VOCAB)
        state_start = p.cursor
    else:
        tokens = len(embeddings)
        final_hidden = p.reserve(HIDDEN, tokens)
        state_start = p.cursor
    histories = [p.reserve(QKV, HISTORY) for _ in range(3)]
    states = [p.reserve(HEAD_DIM, HEADS * HEAD_DIM) for _ in range(3)]
    key_cache = p.reserve(HEAD_DIM, MAX_POSITIONS)
    value_cache = p.reserve(HEAD_DIM, MAX_POSITIONS)
    if not host_step:
        for tensor in histories + states + [key_cache, value_cache]:
            p.load(tensor, np.zeros(tensor.elements))

    weight_area = p.reserve(MAX_WEIGHT_ELEMENTS)
    if host_step:
        x = input_x
        p.input_x = x
        p.logits = logits
        p.state_tensors = histories + states + [key_cache, value_cache]
    else:
        x = p.reserve(HIDDEN)
    scratch_base = p.cursor

    def stage(li, name, tensor, rows, cols):
        data = tensor.detach().float().numpy()
        if data.shape != (rows, cols):
            raise ValueError(f'Unexpected weight shape for {name}: {data.shape}')
        dest = weight_area.view(0, cols, rows)
        return dest, p.source(dest, data)

    weights = {}
    for li, layer in enumerate(layers):
        if hasattr(layer, 'linear_attn'):
            attention = layer.linear_attn
            specs = {
                'qkv': (attention.in_proj_qkv.weight, QKV, HIDDEN),
                'z': (attention.in_proj_z.weight, HIDDEN, HIDDEN),
                'a': (attention.in_proj_a.weight, HEADS, HIDDEN),
                'b': (attention.in_proj_b.weight, HEADS, HIDDEN),
                'out': (attention.out_proj.weight, HIDDEN, HIDDEN),
                'conv': (attention.conv1d.weight[:, 0, :].T, HISTORY + 1, QKV),
            }
        else:
            attention = layer.self_attn
            specs = {
                'q': (attention.q_proj.weight, 2 * HEADS * HEAD_DIM, HIDDEN),
                'k': (attention.k_proj.weight, HEAD_DIM, HIDDEN),
                'v': (attention.v_proj.weight, HEAD_DIM, HIDDEN),
                'o': (attention.o_proj.weight, HIDDEN, HIDDEN),
            }
        specs.update({
            'gate': (layer.mlp.gate_proj.weight, FFN, HIDDEN),
            'up': (layer.mlp.up_proj.weight, FFN, HIDDEN),
            'down': (layer.mlp.down_proj.weight, HIDDEN, FFN),
        })
        for name, (tensor, rows, cols) in specs.items():
            weights[(li, name)] = stage(li, name, tensor, rows, cols)

    lm_halves = []
    if host_step:
        embed = model.model.embed_tokens.weight.detach().float().numpy()
        for half_index in range(2):
            dest = weight_area.view(0, HIDDEN, VOCAB // 2)
            source = p.source(dest, embed[half_index * (VOCAB // 2):(half_index + 1) * (VOCAB // 2)])
            lm_halves.append((dest, source))

    def load_weight(li, name):
        dest, source = weights[(li, name)]
        p.emit(OP_G_DMA_LOAD, a=source)
        return dest

    def rotate(x0, cs):
        out = p.tmp(HEAD_DIM)
        p.copy(x0, out)
        left = p.tmp(1, 1)
        right = p.tmp(1, 1)
        for i in range(2):
            p.ew(OP_G_EW_MUL, x0.view(i, 1), cs.view(i, 1), left)
            p.ew(OP_G_EW_MUL, x0.view(2 + i, 1), cs.view(2 + i, 1), right)
            p.ew(OP_G_EW_SUB, left, right, out.view(i, 1))
            p.ew(OP_G_EW_MUL, x0.view(i, 1), cs.view(2 + i, 1), left)
            p.ew(OP_G_EW_MUL, x0.view(2 + i, 1), cs.view(i, 1), right)
            p.ew(OP_G_EW_ADD, left, right, out.view(2 + i, 1))
        p.free(left)
        p.free(right)
        return out

    def linear_attention(x, li, pos):
        lc = layer_constants[li]
        h = norm(x, inv_hidden, lc['in_gamma'])
        qkv = p.tmp(QKV)
        p.gemm_into(h, load_weight(li, 'qkv'), qkv, transpose=True)
        conv_w = load_weight(li, 'conv')
        history = histories[li]
        rows = [history.view(i * QKV, QKV) for i in range(HISTORY)]
        taps = [conv_w.view(i * QKV, QKV) for i in range(HISTORY + 1)]
        conv = p.tmp(QKV)
        p.ew(OP_G_EW_MUL, rows[0], taps[0], conv)
        term = p.tmp(QKV)
        for src, tap in zip(rows[1:] + [qkv], taps[1:]):
            p.ew(OP_G_EW_MUL, src, tap, term)
            p.ew(OP_G_EW_ADD, conv, term, conv)
        p.free(term)
        for old, new in zip(rows, rows[1:] + [qkv]):
            p.copy(new, old)
        p.free(qkv)
        gate_tmp = p.tmp(QKV)
        p.ew(OP_G_FP16_LUT, conv, sigmoid, gate_tmp)
        p.ew(OP_G_EW_MUL, conv, gate_tmp, conv)
        p.free(gate_tmp)
        z = p.tmp(HIDDEN)
        p.gemm_into(h, load_weight(li, 'z'), z, transpose=True)
        a = p.tmp(HEADS)
        p.gemm_into(h, load_weight(li, 'a'), a, transpose=True)
        p.ew(OP_G_EW_ADD, a, lc['dt_bias'], a)
        b = p.tmp(HEADS)
        p.gemm_into(h, load_weight(li, 'b'), b, transpose=True)
        p.free(h)
        beta = p.tmp(HEADS)
        p.ew(OP_G_FP16_LUT, b, sigmoid, beta)
        p.free(b)
        sp = p.tmp(HEADS)
        p.ew(OP_G_FP16_LUT, a, softplus, sp)
        p.ew(OP_G_EW_MUL, sp, lc['neg_exp_a'], sp)
        p.free(a)
        decay = p.tmp(HEADS)
        p.ew(OP_G_FP16_LUT, sp, exp_neg, decay)
        p.free(sp)
        heads = p.tmp(HIDDEN)
        state_layer = states[li]
        for head in range(HEADS):
            off = head * HEAD_DIM
            q, k, v = (conv.view(off + i * HIDDEN, HEAD_DIM) for i in range(3))
            q = norm(q, None)
            p.ew(OP_G_EW_MUL, q, qscale, q)
            k = norm(k, None)
            state = state_layer.view(head * HEAD_DIM ** 2, HEAD_DIM, HEAD_DIM)
            p.ew(OP_G_EW_MUL, state, decay.view(head, 1), state)
            pred = p.tmp(HEAD_DIM)
            p.gemm_into(k, state, pred)
            delta = p.tmp(HEAD_DIM)
            p.ew(OP_G_EW_SUB, v, pred, delta)
            p.free(pred)
            p.ew(OP_G_EW_MUL, delta, beta.view(head, 1), delta)
            correction = p.tmp(HEAD_DIM, HEAD_DIM)
            p.gemm_into(k.view(0, 1, HEAD_DIM), delta, correction)
            p.ew(OP_G_EW_ADD, state, correction, state)
            p.free(correction)
            p.free(delta)
            context = p.tmp(HEAD_DIM)
            p.gemm_into(q, state, context)
            y = norm(context, inv_head, lc['gate_gamma'])
            p.free(context)
            p.free(q)
            gate_tmp = p.tmp(HEAD_DIM)
            p.ew(OP_G_FP16_LUT, z.view(off, HEAD_DIM), sigmoid, gate_tmp)
            p.ew(OP_G_EW_MUL, z.view(off, HEAD_DIM), gate_tmp, gate_tmp)
            p.ew(OP_G_EW_MUL, y, gate_tmp, heads.view(off, HEAD_DIM))
            p.free(gate_tmp)
            p.free(y)
            p.free(k)
        for tensor in (conv, z, beta, decay):
            p.free(tensor)
        attention = p.tmp(HIDDEN)
        p.gemm_into(heads, load_weight(li, 'out'), attention, transpose=True)
        p.free(heads)
        p.ew(OP_G_EW_ADD, x, attention, x)
        p.free(attention)
        return x

    def full_attention(x, li, pos):
        lc = layer_constants[li]
        h = norm(x, inv_hidden, lc['in_gamma'])
        qg = p.tmp(2 * HEADS * HEAD_DIM)
        p.gemm_into(h, load_weight(li, 'q'), qg, transpose=True)
        kraw = p.tmp(HEAD_DIM)
        p.gemm_into(h, load_weight(li, 'k'), kraw, transpose=True)
        v = p.tmp(HEAD_DIM)
        p.gemm_into(h, load_weight(li, 'v'), v, transpose=True)
        p.free(h)
        k = norm(kraw, inv_head, lc['k_gamma'])
        p.free(kraw)
        cs = rope.view(pos * 4, 4)
        mask = mask_table_t.view(pos * MAX_POSITIONS, MAX_POSITIONS)
        krot = rotate(k, cs)
        p.free(k)
        p.copy(krot, key_cache.view(pos * HEAD_DIM, HEAD_DIM))
        p.copy(v, value_cache.view(pos * HEAD_DIM, HEAD_DIM))
        p.free(krot)
        p.free(v)
        heads = p.tmp(HIDDEN)
        for head in range(HEADS):
            q = norm(qg.view(head * 2 * HEAD_DIM, HEAD_DIM), inv_head, lc['q_gamma'])
            qrot = rotate(q, cs)
            p.free(q)
            scores = p.tmp(MAX_POSITIONS)
            p.gemm_into(qrot, key_cache, scores, transpose=True)
            p.free(qrot)
            p.ew(OP_G_EW_MUL, scores, qscale, scores)
            p.ew(OP_G_EW_ADD, scores, mask, scores)
            probs = p.tmp(MAX_POSITIONS)
            p.emit(OP_G_SOFTMAX, dst=probs, a=scores)
            p.free(scores)
            context = p.tmp(HEAD_DIM)
            p.gemm_into(probs, value_cache, context)
            p.free(probs)
            gate_tmp = p.tmp(HEAD_DIM)
            p.ew(OP_G_FP16_LUT, qg.view(head * 2 * HEAD_DIM + HEAD_DIM, HEAD_DIM), sigmoid, gate_tmp)
            p.ew(OP_G_EW_MUL, context, gate_tmp, heads.view(head * HEAD_DIM, HEAD_DIM))
            p.free(gate_tmp)
            p.free(context)
        p.free(qg)
        attention = p.tmp(HIDDEN)
        p.gemm_into(heads, load_weight(li, 'o'), attention, transpose=True)
        p.free(heads)
        p.ew(OP_G_EW_ADD, x, attention, x)
        p.free(attention)
        return x

    def mlp(x, li):
        lc = layer_constants[li]
        h = norm(x, inv_hidden, lc['post_gamma'])
        gate_pre = p.tmp(FFN)
        p.gemm_into(h, load_weight(li, 'gate'), gate_pre, transpose=True)
        up = p.tmp(FFN)
        p.gemm_into(h, load_weight(li, 'up'), up, transpose=True)
        p.free(h)
        gate_tmp = p.tmp(FFN)
        p.ew(OP_G_FP16_LUT, gate_pre, sigmoid, gate_tmp)
        p.ew(OP_G_EW_MUL, gate_pre, gate_tmp, gate_pre)
        p.free(gate_tmp)
        p.ew(OP_G_EW_MUL, gate_pre, up, gate_pre)
        p.free(up)
        down = p.tmp(HIDDEN)
        p.gemm_into(gate_pre, load_weight(li, 'down'), down, transpose=True)
        p.free(gate_pre)
        p.ew(OP_G_EW_ADD, x, down, x)
        p.free(down)
        return x

    if host_step:
        for li, layer in enumerate(layers):
            if hasattr(layer, 'linear_attn'):
                x = linear_attention(x, li, position)
            else:
                x = full_attention(x, li, position)
            x = mlp(x, li)
        h = norm(x, inv_hidden, constants['final_gamma'])
        for half_index, (dest, source) in enumerate(lm_halves):
            p.emit(OP_G_DMA_LOAD, a=source)
            p.gemm_into(h, dest, logits.view(half_index * (VOCAB // 2), VOCAB // 2), transpose=True)
        p.free(h)
        p.emit(OP_G_END)
        return p

    for pos in range(tokens):
        p.load(x, embeddings[pos])
        for li, layer in enumerate(layers):
            if hasattr(layer, 'linear_attn'):
                x = linear_attention(x, li, pos)
            else:
                x = full_attention(x, li, pos)
            x = mlp(x, li)
        p.copy(x, final_hidden.view(pos * HIDDEN, HIDDEN))

    # Reuse the state/weight scratch region after the four-layer scan for the
    # final normalization and tied LM head.  Only constants and final_hidden
    # must survive into this phase.
    for pos in range(tokens):
        h = norm(final_hidden.view(pos * HIDDEN, HIDDEN), inv_hidden, constants['final_gamma'])
        p.copy(h, final_hidden.view(pos * HIDDEN, HIDDEN))
        p.free(h)
    p.set_cursor(state_start)
    lm_weight = p.reserve(HIDDEN, VOCAB)
    p.load(lm_weight, model.model.embed_tokens.weight.detach().float().numpy())
    logits = p.gemm(final_hidden, lm_weight, transpose=True)
    output = Tensor(logits.address, logits.rows, logits.cols, DDR_GRAPH_IO_BASE)
    p.emit(OP_G_DMA_STORE, a=output)
    p.emit(OP_G_END)
    return p


def lower_layer_zero(layer, embeddings, epsilon):
    p = Program()
    attention = layer.linear_attn
    weight = lambda t: t.detach().float().numpy()
    qkv_w, z_w, a_w, b_w, out_w = [p.constant(weight(op.weight)) for op in (
        attention.in_proj_qkv, attention.in_proj_z, attention.in_proj_a,
        attention.in_proj_b, attention.out_proj)]
    taps = [p.constant(t) for t in weight(attention.conv1d.weight)[:, 0, :].T]
    if len(taps) != HISTORY + 1:
        raise ValueError('Expected four-tap Qwen3.5 causal convolution')
    bias = p.constant(weight(attention.dt_bias))
    neg_exp_a = p.constant(-np.exp(weight(attention.A_log)))
    in_gamma = p.constant(1.0 + weight(layer.input_layernorm.weight))
    gate_gamma = p.constant(weight(attention.norm.weight))
    sigmoid, softplus, exp_neg, rsqrt = map(p.constant, activation_tables())
    enlarge, half, three_halves, qscale = map(p.constant, (16, 0.5, 1.5, HEAD_DIM ** -0.5))
    inv_hidden, inv_head = map(p.constant, (1 / HIDDEN, 1 / HEAD_DIM))
    eps = p.constant(epsilon * 256)
    l2_eps = p.constant(1e-6 * 256)
    activation = p.reserve(HIDDEN)
    histories = p.reserve(QKV, HISTORY)
    states = p.reserve(HEAD_DIM, HEADS * HEAD_DIM)
    p.load(histories, np.zeros(histories.elements))
    p.load(states, np.zeros(states.elements))
    output_size = len(embeddings) * HIDDEN
    result = p.reserve(output_size + histories.elements + states.elements)
    per_token = p.cursor

    def add(a, b, dst=None):
        return p.ew(OP_G_EW_ADD, a, b, dst)

    def sub(a, b):
        return p.ew(OP_G_EW_SUB, a, b)

    def mul(a, b, dst=None):
        return p.ew(OP_G_EW_MUL, a, b, dst)

    def lookup(x, table):
        return p.ew(OP_G_FP16_LUT, x, table)

    def silu(x):
        return mul(x, lookup(x, sigmoid))

    def norm(x, mean, gamma=None):
        xs = mul(x, enlarge)
        square_sum = p.gemm(xs, xs, transpose=True)
        v = add(mul(square_sum, mean), eps) if mean is not None else add(square_sum, l2_eps)
        seed = lookup(v, rsqrt)
        factor = mul(seed, sub(three_halves, mul(mul(mul(v, seed), seed), half)))
        y = mul(xs, factor)
        return mul(y, gamma) if gamma is not None else y

    for pos, embedding in enumerate(embeddings):
        p.cursor = per_token
        p.load(activation, embedding)
        h = norm(activation, inv_hidden, in_gamma)
        qkv = p.gemm(h, qkv_w, transpose=True)
        history = [histories.view(i * QKV, QKV) for i in range(HISTORY)]
        conv = mul(history[0], taps[0])
        for x, tap in zip(history[1:] + [qkv], taps[1:]):
            add(conv, mul(x, tap), conv)
        for old, new in zip(history, history[1:] + [qkv]):
            p.copy(new, old)
        conv = silu(conv)
        z = p.gemm(h, z_w, transpose=True)
        beta = lookup(p.gemm(h, b_w, transpose=True), sigmoid)
        a = add(p.gemm(h, a_w, transpose=True), bias)
        decay = lookup(mul(lookup(a, softplus), neg_exp_a), exp_neg)
        heads = p.reserve(HIDDEN)
        per_head = p.cursor
        for head in range(HEADS):
            p.cursor = per_head
            off = head * HEAD_DIM
            q, k, v = (conv.view(off + i * HIDDEN, HEAD_DIM) for i in range(3))
            q = mul(norm(q, None), qscale)
            k = norm(k, None)
            state = states.view(head * HEAD_DIM ** 2, HEAD_DIM, HEAD_DIM)
            mul(state, decay.view(head, 1), state)
            pred = p.gemm(k, state)
            delta = mul(sub(v, pred), beta.view(head, 1))
            correction = p.gemm(k.view(0, 1, HEAD_DIM), delta)
            add(state, correction, state)
            y = norm(p.gemm(q, state), inv_head, gate_gamma)
            mul(y, silu(z.view(off, HEAD_DIM)), heads.view(off, HEAD_DIM))
        p.cursor = per_head
        p.copy(p.gemm(heads, out_w, transpose=True), result.view(pos * HIDDEN, HIDDEN))

    p.copy(histories, result.view(output_size, histories.elements))
    p.copy(states, result.view(output_size + histories.elements, states.elements))
    p.emit(OP_G_DMA_STORE, a=Tensor(result.address, result.rows, result.cols, DDR_GRAPH_IO_BASE))
    p.emit(OP_G_END)
    return p


@torch.inference_mode()
def fp32_layer_zero(model, tokens):
    outputs = []
    layer = model.model.layers[0].linear_attn
    handle = layer.register_forward_hook(lambda _layer, _args, output: outputs.append(output.numpy().copy()))
    try:
        cache = None
        for token in tokens:
            result = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
            cache = result.past_key_values
    finally:
        handle.remove()
    history = cache.conv_states[0][0, :, -HISTORY:].T.numpy()
    state = cache.recurrent_states[0][0].numpy()
    return [(name, arr.reshape(-1)) for name, arr in (
        ('attention output', np.stack(outputs)), ('convolution history', history), ('recurrent state', state))]


@torch.inference_mode()
def fp32_full_slice(model, tokens):
    result = model(input_ids=torch.tensor([tokens]), use_cache=False)
    logits = result.logits[0].detach().numpy()
    state = None
    cache = model(input_ids=torch.tensor([tokens]), use_cache=True).past_key_values
    if getattr(cache, 'recurrent_states', None):
        state = np.concatenate([x.reshape(-1) for x in cache.recurrent_states if x is not None])
    return logits, state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--simulator', type=Path, required=True)
    parser.add_argument('--tokens', default='1,2,3,4', help='comma-separated token IDs')
    parser.add_argument('--layer0', action='store_true', help='Only run the layer 0 attention block')
    args = parser.parse_args()
    try:
        tokens = [int(token) for token in args.tokens.split(',')]
    except ValueError:
        parser.error('--tokens must be comma-separated integers')
    if not 2 <= len(tokens) <= MAX_POSITIONS or not all(0 <= t < VOCAB for t in tokens):
        parser.error(f'use 2–{MAX_POSITIONS} token positions with IDs in [0, {VOCAB - 1}]')
    torch.set_num_threads(4)
    model = load_slice(args.checkpoint)
    embeddings = model.model.embed_tokens.weight.detach()[tokens].numpy()

    if args.layer0:
        p = lower_layer_zero(model.model.layers[0], embeddings, model.config.rms_norm_eps)
    else:
        p = lower_slice(model, embeddings)
    with TemporaryDirectory(prefix='qwen35-graph-') as temp:
        path = Path(temp)
        pages = p.save(path)
        run = subprocess.run([str(args.simulator.resolve()), '--datadir', temp, '--structural-only',
                              '--no-vcd', '--output-bin', 'actual.bin', '--program-pages', str(pages)],
                             cwd=path, capture_output=True, text=True, timeout=300)
        if run.returncode:
            raise RuntimeError(f'Graph RTL failed ({run.returncode})\n{run.stdout}{run.stderr}')
        actual = np.fromfile(path / 'actual.bin', dtype='<f2').astype(np.float32)

    if args.layer0:
        cursor = 0
        for (name, expected), (atol, rtol) in zip(fp32_layer_zero(model, tokens),
                                                [(0.012, 0.08), (0.004, 0.02), (0.003, 0.08)]):
            value = actual[cursor:cursor + expected.size]
            cursor += expected.size
            np.testing.assert_allclose(value, expected, rtol=rtol, atol=atol, err_msg=name)
            rmse = np.linalg.norm(value - expected) / max(np.linalg.norm(expected), 1e-8)
            if rmse > 0.12:
                raise ValueError(f'{name} normalized error is too large: {rmse:.4f}')
            print(f'{name}: max absolute error {np.max(np.abs(value - expected)):.6f}, relative L2 {rmse:.4f}')
        if cursor != actual.size:
            raise ValueError('Unexpected Graph output length')
    else:
        reference, _ = fp32_full_slice(model, tokens)
        actual = actual.reshape(len(tokens), VOCAB)
        if actual.shape != reference.shape:
            raise ValueError(f'Expected logits shape {reference.shape}, got {actual.shape}')
        np.testing.assert_allclose(actual, reference, rtol=0.08, atol=0.04)
        rmse = np.linalg.norm(actual - reference) / max(np.linalg.norm(reference), 1e-8)
        print(f'logits: max absolute error {np.max(np.abs(actual - reference)):.6f}, relative L2 {rmse:.4f}')
        print('recurrent state: checked through four-layer logits')
    print(f'{len(tokens)} token positions verified on original Graph RTL; '
          f'SRAM0 peak {p.peak}/{SRAM_BYTES} bytes, {len(p.instructions)} instructions in {pages} page(s)')


if __name__ == '__main__':
    main()
