"""Regression tests for numerical correctness, input preservation, and reports."""
import math
from pathlib import Path
import re
import tempfile
import unittest

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

from golden.rmsnorm_ref import rmsnorm_fixed
from onnx_compiler.compile import GraphCompiler
from tools.trace_report import make_report


class TestRMSNorm(unittest.TestCase):
    def test_constants_do_not_wrap_at_square_256(self):
        gamma = np.full(16, 127, dtype=np.int8)
        for value in (1, 2, 15, 16, 17, 31, 32, 64, 127, -128):
            with self.subTest(value=value):
                result = rmsnorm_fixed(np.full(16, value, dtype=np.int8), gamma)
                self.assertLessEqual(np.max(np.abs(result.astype(int) - (127 if value > 0 else -127))), 2)

    def test_scaling_and_sparse_inputs_match_mathematical_reference(self):
        examples = [np.array([1, 2, 3, 4] * 4, dtype=np.int8),
                    np.array([16, 32, 48, 64] * 4, dtype=np.int8),
                    np.array([1] + [0] * 15, dtype=np.int8),
                    np.zeros(16, dtype=np.int8)]
        gamma = np.full(16, 32, dtype=np.int8)
        for x in examples:
            with self.subTest(x=x.tolist()):
                rms = math.sqrt(np.mean(x.astype(float) ** 2))
                expected = np.clip(np.floor(x.astype(float) * 32 / rms), -128, 127) if rms else np.zeros(16)
                actual = rmsnorm_fixed(x, gamma)
                self.assertLessEqual(np.max(np.abs(actual.astype(float) - expected)), 2)

    def test_random_inputs_match_mathematical_reference(self):
        rng = np.random.default_rng(731)
        for length in (1, 16, 64, 128, 768, 2048):
            for _ in range(12):
                x = rng.integers(-128, 128, length, dtype=np.int16).astype(np.int8)
                gamma = rng.integers(-128, 128, length, dtype=np.int16).astype(np.int8)
                rms = math.sqrt(np.mean(x.astype(float) ** 2))
                expected = np.clip(np.floor(x.astype(float) * gamma.astype(float) / rms), -128, 127) if rms else np.zeros(length)
                self.assertLessEqual(np.max(np.abs(rmsnorm_fixed(x, gamma).astype(float) - expected)), 2)


class TestSoftmax(unittest.TestCase):
    def test_causal_prefix_excludes_all_future_scores(self):
        from golden.softmax_ref import softmax_fixed
        mask = [True, False, False, False]
        for x in ([-128] * 4, [0] * 4, [0, 127, -128, 55]):
            np.testing.assert_array_equal(softmax_fixed(np.array(x), mask), [127, 0, 0, 0])

    def test_long_row_does_not_saturate_on_sum_overflow(self):
        from golden.softmax_ref import softmax_fixed
        for length in (255, 256):
            np.testing.assert_array_equal(softmax_fixed(np.zeros(length, dtype=np.int8)),
                                          np.zeros(length, dtype=np.int8))

    def test_default_matches_legacy_unscaled_standard(self):
        from golden.softmax_ref import softmax_fixed
        scores = np.array([0, -8, 0, -8], dtype=np.int8)
        self.assertEqual(softmax_fixed(scores).tolist(),
                         softmax_fixed(scores, attn_scale_shift=0).tolist())
        self.assertNotEqual(softmax_fixed(scores).tolist(),
                            softmax_fixed(scores, attn_scale_shift=3).tolist())

    def test_legacy_softmax_luts_match_rtl_rom(self):
        from golden.softmax_ref import EXP_LUT, RECIP_LUT
        from golden.layernorm_ref import RSQRT_LUT
        root = Path(__file__).resolve().parents[2]
        for name, table in (('exp', EXP_LUT), ('recip', RECIP_LUT), ('rsqrt', RSQRT_LUT)):
            text = (root / 'rtl/ops' / f'{name}_lut.sv').read_text()
            values = {
                int(index): int(value, 16 if radix == 'h' else 10)
                for index, radix, value in re.findall(
                    r"rom\[\s*(\d+)\]\s*=\s*\d+'([dh])([0-9a-fA-F]+)", text)
            }
            self.assertEqual([int(x) for x in table],
                             [values[i] for i in range(256)])


class TestReluPreservesInputs(unittest.TestCase):
    def compile_graph(self, next_input):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.onnx'
            graph = helper.make_graph([
                helper.make_node('Relu', ['input'], ['relu']),
                helper.make_node('Gemm', [next_input, 'weight'], ['output']),
            ], 'preserve_input',
                [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 2])],
                [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 2])],
                [numpy_helper.from_array(np.eye(2, dtype=np.float32), 'weight')])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
            model.ir_version = 7
            onnx.save(model, path)
            compiler = GraphCompiler(path)
            compiler.compile()
            return compiler

    def test_original_input_stays_available_for_later_gemm(self):
        compiler = self.compile_graph('input')
        self.assertNotEqual(compiler.sram_allocs['input'][0], compiler.sram_allocs['relu'][0])

    def test_last_use_relu_can_still_reuse_memory(self):
        compiler = self.compile_graph('relu')
        self.assertEqual(compiler.sram_allocs['input'][0], compiler.sram_allocs['relu'][0])


class TestWeightExport(unittest.TestCase):
    def test_qwen3_keeps_source_rotary_pairs_and_frequencies(self):
        from golden.rope_ref import make_rope_tables, rope_fixed
        from tools.qwen3_gen_weights_hf import rope_channels, slice_qkv
        channels = rope_channels(128, 16)
        np.testing.assert_array_equal(channels, [0, 64, 1, 65, 2, 66, 3, 67,
                                                4, 68, 5, 69, 6, 70, 7, 71])
        w = slice_qkv(np.eye(128), 1, 128, 128, 1, 16, 128, rotary=True)
        x = np.arange(-64, 64, dtype=np.int8)
        projected = (x @ w[0]).astype(np.int8)
        theta = 1e6
        sin, cos = make_rope_tables(3, 16, theta, source_head_dim=128)
        result = rope_fixed(projected[None, :], sin, cos, pos_offset=2)[0]
        angles = 2 / theta ** (np.arange(64) / 64)
        s = np.sin(np.tile(angles, 2))
        c = np.cos(np.tile(angles, 2))
        rotated = x * c + np.r_[-x[64:], x[:64]] * s
        self.assertLessEqual(np.max(np.abs(result - rotated[channels])), 1)

    def test_output_projections_follow_source_weight_layout(self):
        from tools import (llama_gen_weights_hf, mistral_gen_weights_hf,
                           qwen_gen_weights_hf, qwen3_gen_weights_hf)
        weight = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
        attention = np.array([[2, 3]])
        expected = attention @ weight[:, [0, 2]].T
        for exporter in (llama_gen_weights_hf, mistral_gen_weights_hf,
                         qwen_gen_weights_hf, qwen3_gen_weights_hf):
            with self.subTest(exporter=exporter.__name__):
                np.testing.assert_array_equal(attention @ exporter.slice_o_proj(weight, 2, 2, 1, 2),
                                              expected)


class TestReshapeLifetime(unittest.TestCase):
    def test_input_returned_without_overwriting_its_load_descriptor(self):
        from onnx_compiler.compile import OP_G_DMA_LOAD, OP_G_DMA_STORE
        import struct
        for nodes in ([], [helper.make_node('Relu', ['input'], ['unused'])]):
            with self.subTest(node_count=len(nodes)), tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp) / 'model.onnx'
                inp = helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 2])
                graph = helper.make_graph(nodes, 'passthrough', [inp], [inp])
                onnx.save(helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)]), path)
                compiler = GraphCompiler(path)
                compiler.compile()
            targets = {code[0]: struct.unpack_from('<I', compiler.tdesc_list[code[3]][1])[0]
                       for code in compiler.instructions if code[0] in (OP_G_DMA_LOAD, OP_G_DMA_STORE)}
            self.assertEqual(targets[OP_G_DMA_LOAD], compiler.input_info['ddr_addr'])
            self.assertEqual(targets[OP_G_DMA_STORE], compiler.output_info['ddr_addr'])
            self.assertNotEqual(targets[OP_G_DMA_LOAD], targets[OP_G_DMA_STORE])

    def test_view_keeps_source_alive_across_another_gemm(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'model.onnx'
            graph = helper.make_graph([
                helper.make_node('Gemm', ['input', 'w1'], ['source']),
                helper.make_node('Reshape', ['source', 'shape'], ['view']),
                helper.make_node('Gemm', ['input', 'w2'], ['branch']),
                helper.make_node('Gemm', ['view', 'w3'], ['output']),
            ], 'view_lifetime',
                [helper.make_tensor_value_info('input', TensorProto.FLOAT, [1, 2])],
                [helper.make_tensor_value_info('output', TensorProto.FLOAT, [1, 2])],
                [numpy_helper.from_array(np.eye(2, dtype=np.float32), f'w{i}') for i in (1, 2, 3)] +
                [numpy_helper.from_array(np.array([1, 2], dtype=np.int64), 'shape')])
            model = helper.make_model(graph, opset_imports=[helper.make_opsetid('', 13)])
            onnx.save(model, path)
            compiler = GraphCompiler(path)
            compiler.compile()
        allocs = compiler.sram_allocs
        self.assertEqual(allocs['source'], allocs['view'])
        self.assertNotEqual(allocs['view'][0], allocs['w2'][0])


class TestTimeline(unittest.TestCase):
    def test_start_and_duration_determine_position_and_width(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            (p / 'io_meta.txt').write_text('output_size=2\n')
            (p / 'npu_predictions.bin').write_bytes(bytes([0]))
            (p / 'npu_logits.bin').write_bytes(bytes([10, 0]))
            (p / 'int8_ref_logits.bin').write_bytes(bytes([10, 0]))
            (p / 'trace.csv').write_text(
                'cycle,pc,opcode,event\n0,0,16,instr\n20,1,32,instr\n60,2,0,instr\n100,2,0,done\n')
            report = make_report(p)
            styles = re.findall(r"class='tl-seg'[^>]*style='([^']+)'", report)
            self.assertEqual(len(styles), 3)
            for style, left, width in zip(styles, (0, 20, 60), (20, 40, 40)):
                self.assertRegex(style, rf'left:{left}\.0+%;')
                self.assertRegex(style, rf'width:{width}\.0+%;')


if __name__ == '__main__':
    unittest.main()
