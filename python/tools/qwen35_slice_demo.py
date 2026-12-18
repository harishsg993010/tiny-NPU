#!/usr/bin/env python3
"""Qwen3.5-0.8B first-four-layer slice, with optional in-loop NPU projections."""
import argparse
from contextlib import ExitStack, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import torch
from torch import nn


MODEL_ID = 'Qwen/Qwen3.5-0.8B'
LAYER_TYPES = ('linear_attention',) * 3 + ('full_attention',)
HIDDEN, FFN, VOCAB = 64, 128, 256
HEADS, HEAD_DIM = 4, 16


def linear_channel_map(key_heads, value_heads, key_dim, value_dim):
    if min(key_heads, value_heads) < HEADS or min(key_dim, value_dim) < HEAD_DIM:
        raise ValueError('Source linear attention is smaller than the slice')
    qk = [h * key_dim + i for h in range(HEADS) for i in range(HEAD_DIM)]
    v = [h * value_dim + i for h in range(HEADS) for i in range(HEAD_DIM)]
    width = key_heads * key_dim
    return qk, v, qk + [width + i for i in qk] + [2 * width + i for i in v]


def full_channel_map(head_dim, partial_rotary_factor):
    src_rot = int(head_dim * partial_rotary_factor)
    dst_rot = int(HEAD_DIM * partial_rotary_factor)
    if (not 0 < dst_rot <= src_rot or dst_rot % 2 or src_rot % 2 or
            head_dim - src_rot < HEAD_DIM - dst_rot):
        raise ValueError('Incompatible partial RoPE dimensions')
    half = dst_rot // 2
    qk = (list(range(half)) + list(range(src_rot // 2, src_rot // 2 + half)) +
          list(range(src_rot, src_rot + HEAD_DIM - dst_rot)))
    value = list(range(HEAD_DIM))
    # Each source Q head stores [query, gate]. Gates and output projection
    # refer to value channels, which have no rotary permutation.
    q = [2 * h * head_dim + i for h in range(HEADS)
         for i in qk + [head_dim + i for i in value]]
    output = [h * head_dim + i for h in range(HEADS) for i in value]
    return q, qk, value, output, qk


def tiny_config(source):
    if (tuple(source.layer_types[:4]) != LAYER_TYPES or
            source.num_attention_heads // source.num_key_value_heads != HEADS or
            source.num_attention_heads % source.num_key_value_heads or
            source.linear_num_value_heads != source.linear_num_key_heads or
            not source.attn_output_gate or not source.tie_word_embeddings or
            source.attention_bias or source.rope_parameters['rope_type'] != 'default'):
        raise ValueError('Expected a tied, gated Qwen3.5 checkpoint with the first-four-layer 3:1 pattern')
    config = deepcopy(source)
    config.num_hidden_layers = len(LAYER_TYPES)
    config.layer_types = list(LAYER_TYPES)
    config.hidden_size, config.intermediate_size, config.vocab_size = HIDDEN, FFN, VOCAB
    config.num_attention_heads, config.num_key_value_heads, config.head_dim = HEADS, 1, HEAD_DIM
    config.linear_num_key_heads = config.linear_num_value_heads = HEADS
    config.linear_key_head_dim = config.linear_value_head_dim = HEAD_DIM
    rope = config.rope_parameters
    # Preserve the source frequencies of retained pairs. In text-only usage
    # the three position coordinates are identical, so interleaving is unchanged.
    factor = rope['partial_rotary_factor']
    full_channel_map(source.head_dim, factor)
    rope['rope_theta'] **= int(HEAD_DIM * factor) / int(source.head_dim * factor)
    config.bos_token_id = config.eos_token_id = config.pad_token_id = None
    return config


def tensor_slices(name, source):
    """Return source-axis selectors; use original grouping for attention tensors."""
    if name == 'model.embed_tokens.weight':
        return slice(VOCAB), slice(HIDDEN)
    if name == 'model.norm.weight' or name.endswith(('input_layernorm.weight', 'post_attention_layernorm.weight')):
        return (slice(HIDDEN),)
    if name.endswith(('mlp.gate_proj.weight', 'mlp.up_proj.weight')):
        return slice(FFN), slice(HIDDEN)
    if name.endswith('mlp.down_proj.weight'):
        return slice(HIDDEN), slice(FFN)
    if '.linear_attn.' in name:
        _, v, qkv = linear_channel_map(source.linear_num_key_heads, source.linear_num_value_heads,
                                       source.linear_key_head_dim, source.linear_value_head_dim)
        suffix = name.split('.linear_attn.', 1)[1]
        return {
            'in_proj_qkv.weight': (qkv, slice(HIDDEN)), 'conv1d.weight': (qkv, slice(None), slice(None)),
            'in_proj_z.weight': (v, slice(HIDDEN)), 'out_proj.weight': (slice(HIDDEN), v),
            'in_proj_a.weight': (slice(HEADS), slice(HIDDEN)),
            'in_proj_b.weight': (slice(HEADS), slice(HIDDEN)), 'A_log': (slice(HEADS),),
            'dt_bias': (slice(HEADS),), 'norm.weight': (slice(HEAD_DIM),),
        }[suffix]
    q, k, v, out, rotary = full_channel_map(source.head_dim, source.rope_parameters['partial_rotary_factor'])
    suffix = name.split('.self_attn.', 1)[1]
    return {
        'q_proj.weight': (q, slice(HIDDEN)), 'k_proj.weight': (k, slice(HIDDEN)),
        'v_proj.weight': (v, slice(HIDDEN)), 'o_proj.weight': (slice(HIDDEN), out),
        'q_norm.weight': (rotary,), 'k_norm.weight': (rotary,),
    }[suffix]


def load_slice(checkpoint):
    from safetensors import safe_open
    from transformers import AutoConfig, Qwen3_5ForCausalLM

    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True)
    if config.model_type != 'qwen3_5':
        raise ValueError('Expected a Qwen3.5 checkpoint')
    source = config.text_config
    model = Qwen3_5ForCausalLM(tiny_config(source)).eval()
    index = checkpoint / 'model.safetensors.index.json'
    with ExitStack() as stack:
        if index.exists():
            mapping = json.loads(index.read_text())['weight_map']
        else:
            single = stack.enter_context(safe_open(checkpoint / 'model.safetensors', framework='pt'))
            mapping = dict.fromkeys(single.keys(), 'model.safetensors')
        opened = {} if index.exists() else {'model.safetensors': single}
        weights = {}
        for name, target in model.state_dict().items():
            if name == 'lm_head.weight':
                continue  # tied to the selected embedding rows below
            source_name = name.replace('model.', 'model.language_model.', 1)
            shard = mapping[source_name]
            if shard not in opened:
                opened[shard] = stack.enter_context(safe_open(checkpoint / shard, framework='pt'))
            spec = tensor_slices(name, source)
            # Apply basic slices in the mmap first, then gather noncontiguous channels.
            value = opened[shard].get_slice(source_name)[tuple(
                part if isinstance(part, slice) else slice(None) for part in spec)].float()
            for axis, part in enumerate(spec):
                if isinstance(part, list):
                    value = value.index_select(axis, torch.tensor(part))
            if value.shape != target.shape or not torch.isfinite(value).all():
                raise ValueError(f'Invalid weights for {source_name}: {tuple(value.shape)} vs {tuple(target.shape)}')
            weights[name] = value
        weights['lm_head.weight'] = weights['model.embed_tokens.weight']
        model.load_state_dict(weights, strict=True)
    model.tie_weights()
    return model


class NpuLinear(nn.Module):
    """Replace a real projection with the actual simulator output, not its golden."""

    def __init__(self, linear, simulator):
        super().__init__()
        import numpy as np
        if linear.bias is not None or linear.in_features <= 0:
            raise ValueError('NPU projection requires a bias-free linear layer')
        self.simulator = simulator
        self.in_features = linear.in_features
        self.shift = max(0, int(math.ceil(math.log2(self.in_features))))
        self.weight = linear.weight.detach().numpy().copy()
        bound = float(np.max(np.abs(self.weight)))
        self.weight_scale = bound / 127 if bound >= 1e-10 else 1.0
        self.calls = 0
        self.max_error = 0.0

    def forward(self, x):
        import numpy as np
        import onnx
        from onnx import TensorProto, helper, numpy_helper
        from onnx_compiler.compile import GraphCompiler

        outputs = []
        for row in x.reshape(-1, self.in_features).detach().numpy():
            with TemporaryDirectory(prefix='qwen35-projection-') as temp:
                path = Path(temp)
                out_dim = self.weight.shape[0]
                graph = helper.make_graph([helper.make_node('Gemm', ['x', 'w'], ['y'], transB=1)],
                    'qwen35_linear_projection',
                    [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, self.in_features])],
                    [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, out_dim])],
                    [numpy_helper.from_array(self.weight, 'w')])
                onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)]), path / 'graph.onnx')
                np.save(path / 'x.npy', row.reshape(1, self.in_features))
                with redirect_stdout(StringIO()):
                    compiler = GraphCompiler(path / 'graph.onnx', input_npy=path / 'x.npy')
                    compiler.write_outputs(path, compiler.compile())
                proc = subprocess.run([self.simulator, '--datadir', path, '--output-bin', 'actual.bin',
                                       '--no-vcd'], cwd=path, capture_output=True, text=True, timeout=30)
                if proc.returncode:
                    raise RuntimeError(f'NPU projection failed: {proc.stdout}\n{proc.stderr}')
                actual = np.fromfile(path / 'actual.bin', dtype=np.int8)
                if actual.size != out_dim:
                    raise ValueError(f'Expected {out_dim} NPU outputs; got {actual.size}')
                # The graph GEMM requantizes by an arithmetic shift of ceil(log2(K)).
                y = actual.astype(np.float32) * ((1 << self.shift) * compiler.input_info['scale'] * self.weight_scale)
                self.max_error = max(self.max_error, float(np.max(np.abs(y - self.weight @ row))))
                self.calls += 1
                outputs.append(y)
        return torch.from_numpy(np.stack(outputs)).reshape(*x.shape[:-1], -1).to(dtype=x.dtype)


@torch.inference_mode()
def decode(model, prompt, steps, check_cache=False):
    tokens = torch.tensor([prompt])
    history = tokens
    cache = None
    generated = []
    for _ in range(steps):
        result = model(input_ids=tokens, past_key_values=cache, use_cache=True)
        cache = result.past_key_values
        if not torch.isfinite(result.logits).all():
            raise RuntimeError('Nonfinite slice outputs')
        if check_cache:
            reference = model(input_ids=history, use_cache=False).logits[:, -1]
            torch.testing.assert_close(result.logits[:, -1], reference, atol=3e-4, rtol=3e-4)
            if ([i for i, state in enumerate(cache.recurrent_states) if state is not None] != [0, 1, 2]
                    or cache.key_cache[3].shape[-2] != history.shape[-1]):
                raise RuntimeError('Unexpected linear/full attention cache layout')
        tokens = result.logits[:, -1].argmax(dim=-1, keepdim=True)
        history = torch.cat((history, tokens), dim=-1)
        generated.append(tokens.item())
    return generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=MODEL_ID, help='HF repo or local safetensors checkpoint directory')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--prompt-tokens', default='1,2,3,4', help='Comma-separated IDs in [0,255]')
    parser.add_argument('--max-new-tokens', type=int, default=4)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--check-cache', action='store_true', help='Compare cached CPU decode to full recomputation')
    parser.add_argument('--npu-smoke', type=Path, help='Use rebuilt onnx_smoke_sim for all three linear QKV projections')
    args = parser.parse_args()
    try:
        prompt = [int(token) for token in args.prompt_tokens.split(',')]
    except ValueError:
        parser.error('--prompt-tokens requires comma-separated integers')
    if not all(0 <= token < VOCAB for token in prompt) or args.max_new_tokens < 1 or args.threads < 1:
        parser.error('token IDs must be in [0,255]; token count and threads must be positive')
    if args.npu_smoke is not None and (not args.npu_smoke.is_file() or args.check_cache):
        parser.error('--npu-smoke needs an executable and cannot be combined with --check-cache')

    torch.set_num_threads(args.threads)
    checkpoint = Path(args.model)
    if not checkpoint.is_dir():
        from huggingface_hub import snapshot_download
        checkpoint = Path(snapshot_download(args.model, local_files_only=args.local_files_only,
                                            allow_patterns=['config.json', '*.safetensors', '*.safetensors.index.json']))
    model = load_slice(checkpoint)
    npu = []
    if args.npu_smoke is not None:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        for layer in model.model.layers[:3]:
            for attr in ('in_proj_qkv', 'in_proj_z', 'in_proj_a', 'in_proj_b', 'out_proj'):
                linear = getattr(layer.linear_attn, attr)
                wrapped = NpuLinear(linear, args.npu_smoke.resolve())
                setattr(layer.linear_attn, attr, wrapped)
                npu.append((attr, wrapped))
    print('Qwen3.5 real-weight slice: linear / linear / linear / full; hidden=64, vocab=256', flush=True)
    print('Generated token IDs:', decode(model, prompt, args.max_new_tokens, args.check_cache), flush=True)
    if args.check_cache:
        print('CPU cached decode matches full recomputation')
    if npu:
        print('NPU projection rows:', sum(p.calls for _, p in npu))
        print('Max local projection deviation from FP32:',
              round(max(p.max_error for _, p in npu), 6))
        print('NPU wrappers:', sorted({name for name, _ in npu}))


if __name__ == '__main__':
    main()
