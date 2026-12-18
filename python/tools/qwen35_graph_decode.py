#!/usr/bin/env python3
"""Host-driven greedy decoding of the Qwen3.5 four-layer slice on Graph RTL."""

import argparse
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
import torch

if __package__ in (None, ''):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tools.qwen35_graph_demo import MAX_POSITIONS, VOCAB, lower_slice
from tools.qwen35_slice_demo import load_slice


@torch.inference_mode()
def fp32_decode(model, prompt, max_new_tokens):
    generated = []
    logits = []
    cache = None
    steps = len(prompt) + max_new_tokens - 1
    for step in range(steps):
        token = prompt[step] if step < len(prompt) else generated[-1]
        result = model(input_ids=torch.tensor([[token]]), past_key_values=cache, use_cache=True)
        cache = result.past_key_values
        row = result.logits[0, -1].detach().numpy()
        logits.append(row)
        if step >= len(prompt) - 1:
            generated.append(int(np.argmax(row)))
    return np.stack(logits), generated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--simulator', type=Path, required=True)
    parser.add_argument('--prompt-tokens', default='1,2,3,4')
    parser.add_argument('--max-new-tokens', type=int, default=4)
    args = parser.parse_args()
    try:
        prompt = [int(token) for token in args.prompt_tokens.split(',')]
    except ValueError:
        parser.error('--prompt-tokens must be comma-separated integers')
    steps = len(prompt) + args.max_new_tokens - 1
    if (not prompt or args.max_new_tokens < 1 or not all(0 <= t < VOCAB for t in prompt)
            or steps > MAX_POSITIONS):
        parser.error(f'use token IDs in [0, {VOCAB - 1}] with at most {MAX_POSITIONS} total steps')
    torch.set_num_threads(4)
    model = load_slice(args.checkpoint)
    with TemporaryDirectory(prefix='qwen35-decode-') as temp:
        root = Path(temp)
        state_layout = None
        input_layout = None
        logits_layout = None
        for pos in range(steps):
            program = lower_slice(model, host_step=True, position=pos)
            step_dir = root / f'step_{pos}'
            step_dir.mkdir()
            pages = program.save(step_dir)
            step_dir.joinpath('pages.txt').write_text(f'{pages}\n')
            layout = [(t.address, t.elements) for t in program.state_tensors]
            if state_layout is None:
                state_layout = layout
                input_layout = (program.input_x.address, program.input_x.elements)
                logits_layout = (program.logits.address, program.logits.elements)
            elif layout != state_layout or (program.input_x.address, program.input_x.elements) != input_layout \
                    or (program.logits.address, program.logits.elements) != logits_layout:
                raise ValueError('Step programs changed persistent SRAM layout')
        if input_layout[1] != 64 or logits_layout[1] != VOCAB:
            raise ValueError('Unexpected host interface layout')
        meta = [f'x_addr={input_layout[0]}', f'logits_addr={logits_layout[0]}']
        meta += [f'state={address}:{2 * elements}' for address, elements in state_layout]
        root.joinpath('meta.txt').write_text('\n'.join(meta) + '\n')
        root.joinpath('prompt.txt').write_text(' '.join(map(str, prompt)) + '\n')
        embeddings = model.model.embed_tokens.weight.detach().float().numpy().astype('<f2')
        embeddings.tofile(root / 'embed.bin')
        run = subprocess.run([str(args.simulator.resolve()), '--datadir', temp,
                              '--max-new-tokens', str(args.max_new_tokens)],
                             capture_output=True, text=True, timeout=300)
        if run.returncode:
            raise RuntimeError(f'Host-driven Graph RTL failed ({run.returncode})\n{run.stdout}{run.stderr}')
        tokens = [int(token) for token in root.joinpath('tokens.txt').read_text().split()]
        fed = [int(token) for token in root.joinpath('input_tokens.txt').read_text().split()]
        if len(tokens) != args.max_new_tokens or fed != prompt + tokens[:-1]:
            raise ValueError(f'Unexpected token feedback: device fed {fed}, generated {tokens}')
        actual = np.fromfile(root / 'logits.bin', dtype='<f2').astype(np.float32).reshape(steps, VOCAB)

    reference, expected_tokens = fp32_decode(model, prompt, args.max_new_tokens)
    if tokens != expected_tokens:
        raise ValueError(f'Greedy tokens differ: device {tokens}, reference {expected_tokens}')
    np.testing.assert_allclose(actual, reference, rtol=0.08, atol=0.04)
    rmse = np.linalg.norm(actual - reference) / max(np.linalg.norm(reference), 1e-8)
    print(f'Generated tokens: {tokens}')
    print(f'logits: max absolute error {np.max(np.abs(actual - reference)):.6f}, relative L2 {rmse:.4f}')
    print(f'{steps} host-driven token steps verified on original Graph RTL; '
          f'{len(prompt)} prompt tokens, {args.max_new_tokens} generated tokens')


if __name__ == '__main__':
    main()
