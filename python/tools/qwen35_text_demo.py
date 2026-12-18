#!/usr/bin/env python3
"""Run real Qwen3.5-0.8B text inference on CPU; optionally check an INT8 tile on NPU."""
import argparse
from pathlib import Path
import subprocess
import sys


MODEL_ID = 'Qwen/Qwen3.5-0.8B'


def check_npu_tile(weights, activation, executable, outdir):
    """Check a 64-input, 16-output tile from layer 0's real MLP gate projection."""
    import numpy as np
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from onnx_compiler.compile import GraphCompiler, quantize_int8

    x = activation.reshape(1, 64)
    w = weights.reshape(16, 64)
    if not np.isfinite(x).all() or not np.isfinite(w).all():
        raise ValueError('NPU tile contains nonfinite values')
    graph = helper.make_graph([
        helper.make_node('Gemm', ['x', 'w'], ['y'], transB=1),
    ], 'qwen35_layer0_gate_tile',
        [helper.make_tensor_value_info('x', TensorProto.FLOAT, [1, 64])],
        [helper.make_tensor_value_info('y', TensorProto.FLOAT, [1, 16])],
        [numpy_helper.from_array(w, 'w')])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
    onnx.checker.check_model(model)

    outdir.mkdir(parents=True, exist_ok=True)
    model_path = outdir / 'gate_tile.onnx'
    input_path = outdir / 'input.npy'
    onnx.save(model, model_path)
    np.save(input_path, x)

    compiler = GraphCompiler(model_path, input_npy=input_path)
    compiled = compiler.compile()
    xq, _ = quantize_int8(x)
    wq, _ = quantize_int8(w)
    acc = xq.astype(np.int32) @ wq.astype(np.int32).T
    expected = np.clip((acc + 32) >> 6, -128, 127).astype(np.int8)
    np.testing.assert_array_equal(compiled.ravel(), expected.ravel())
    compiler.write_outputs(outdir, expected)
    subprocess.run([executable, '--datadir', outdir], cwd=outdir, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', default=MODEL_ID, help='Hugging Face model ID or local checkpoint')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--prompt', required=True)
    parser.add_argument('--max-new-tokens', type=int, default=16)
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--npu-smoke', type=Path, help='Path to built onnx_smoke_sim')
    parser.add_argument('--npu-outdir', type=Path, help='New or existing directory for NPU tile artifacts')
    args = parser.parse_args()
    if not args.prompt.strip() or args.max_new_tokens < 1 or args.threads < 1:
        parser.error('a nonempty prompt, positive token count, and positive thread count are required')
    if (args.npu_smoke is None) != (args.npu_outdir is None):
        parser.error('--npu-smoke and --npu-outdir must be supplied together')
    if args.npu_smoke is not None and not args.npu_smoke.is_file():
        parser.error('--npu-smoke must be a built onnx_smoke_sim executable')

    import torch
    from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForConditionalGeneration

    torch.set_num_threads(args.threads)
    options = {'local_files_only': args.local_files_only}
    config = AutoConfig.from_pretrained(args.model, **options)
    text = getattr(config, 'text_config', None)
    if (config.model_type != 'qwen3_5' or text is None or
            (text.hidden_size, text.num_hidden_layers, text.intermediate_size,
             text.vocab_size, text.num_attention_heads, text.num_key_value_heads) !=
            (1024, 24, 3584, 248320, 8, 2) or
            list(text.layer_types) != (['linear_attention'] * 3 + ['full_attention']) * 6):
        parser.error('--model must be a Qwen3.5-0.8B checkpoint with the original architecture')
    tokenizer = AutoTokenizer.from_pretrained(args.model, **options)
    model, info = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.model, config=config, dtype=torch.float32, output_loading_info=True, **options)
    if info.get('missing_keys') or info.get('mismatched_keys') or info.get('error_msgs'):
        parser.error(f'incomplete or incompatible checkpoint: {info}')
    model.eval()
    inputs = tokenizer.apply_chat_template(
        [{'role': 'user', 'content': args.prompt}], tokenize=True,
        add_generation_prompt=True, enable_thinking=False, return_dict=True, return_tensors='pt')

    sampled = []
    if args.npu_smoke is not None:
        gate = model.model.language_model.layers[0].mlp.gate_proj

        def capture_tile(_module, inputs):
            if not sampled:
                sampled.append(inputs[0][0, -1, :64].detach().float().clone().numpy())

        handle = gate.register_forward_pre_hook(capture_tile)
    else:
        handle = None
    try:
        with torch.inference_mode():
            tokens = model.generate(**inputs, max_new_tokens=args.max_new_tokens,
                                    do_sample=False, pad_token_id=tokenizer.eos_token_id)
    finally:
        if handle is not None:
            handle.remove()
    generated = tokens[0, inputs['input_ids'].shape[1]:]
    print('CPU text:', tokenizer.decode(generated, skip_special_tokens=True), flush=True)

    if handle is not None:
        print('NPU check: INT8 tile of layer 0 MLP gate (64 inputs, 16 outputs)', flush=True)
        if not sampled:
            raise RuntimeError('Layer 0 activation was not captured')
        weights = gate.weight[:16, :64].detach().float().numpy()
        check_npu_tile(weights, sampled[0], args.npu_smoke.resolve(), args.npu_outdir.resolve())


if __name__ == '__main__':
    main()
