import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from onnx_compiler.compile import (
    DDR_GRAPH_IO_BASE, DTYPE_FP16, GFLAG_TRANSPOSE_B, OP_G_DMA_LOAD, OP_G_DMA_STORE, OP_G_END,
    OP_G_EW_ADD, OP_G_EW_MUL, OP_G_EW_SUB, OP_G_FP16_LUT, OP_G_GEMM, OP_G_SOFTMAX,
    encode_instr, encode_tdesc,
)


@unittest.skipUnless(os.environ.get('ONNX_SMOKE_SIM'), 'set ONNX_SMOKE_SIM to run Graph RTL')
class TestGraphFP16Vector(unittest.TestCase):
    def test_fp16_vector_arithmetic_scalar_broadcast_and_lookup(self):
        values = np.array([-1.75, 0.5, 2.5, -2 ** -18], dtype='<f2')
        scale = np.array([0.5], dtype='<f2')
        table = np.arange(256, dtype='<f2') * np.float16(0.25)
        v, s, t, x, y, z, out = range(7)
        descs = [(0, 0, 8), (8, 8, 2), (16, 16, 512), (0, 1024, 8),
                 (0, 1032, 8), (0, 1040, 8), (DDR_GRAPH_IO_BASE, 1024, 24)]
        instrs = [encode_instr(OP_G_DMA_LOAD, src0=i) for i in (v, s, t)]
        instrs += [encode_instr(OP_G_EW_MUL, dst=x, src0=v, src1=s),
                   encode_instr(OP_G_EW_SUB, dst=y, src0=x, src1=v),
                   encode_instr(OP_G_EW_ADD, dst=y, src0=x, src1=y),
                   encode_instr(OP_G_FP16_LUT, dst=z, src0=v, src1=t),
                   encode_instr(OP_G_DMA_STORE, src0=out), encode_instr(OP_G_END)]
        expected = np.r_[values * scale, np.zeros(4, dtype='<f2'), table[[0xbf, 0x38, 0x41, 0x80]]]
        self.check_graph(instrs, [(*desc, (1, desc[2] // 2)) for desc in descs],
                         values.tobytes() + scale.tobytes() + b'\0' * 6 + table.tobytes(), expected)

    def test_fp16_gemm_accumulates_three_k_tiles_as_floats(self):
        a = np.ones(48, dtype='<f2')
        b = np.repeat(np.array([[1, -0.5, 0.25], [-2, 0.5, 1]], dtype='<f2'), 16, axis=1)
        descs = [(0, 0, 96, (1, 48)), (96, 96, 192, (2, 48)), (DDR_GRAPH_IO_BASE, 288, 4, (1, 2))]
        instrs = [encode_instr(OP_G_DMA_LOAD, src0=i) for i in (0, 1)]
        instrs += [encode_instr(OP_G_GEMM, flags=GFLAG_TRANSPOSE_B, dst=2, src0=0, src1=1),
                   encode_instr(OP_G_DMA_STORE, src0=2), encode_instr(OP_G_END)]
        self.check_graph(instrs, descs, a.tobytes() + b.tobytes(), a @ b.T)

    def test_fp16_gemm_multiplies_normals_and_subnormals(self):
        a = np.array([1.5, 2 ** -20], dtype='<f2')
        b = np.array([[2, 0], [0, 1024], [0, 0.5]], dtype='<f2')
        descs = [(0, 0, 4, (1, 2)), (4, 4, 12, (3, 2)), (DDR_GRAPH_IO_BASE, 16, 6, (1, 3))]
        instrs = [encode_instr(OP_G_DMA_LOAD, src0=i) for i in (0, 1)]
        instrs += [encode_instr(OP_G_GEMM, flags=GFLAG_TRANSPOSE_B, dst=2, src0=0, src1=1),
                   encode_instr(OP_G_DMA_STORE, src0=2), encode_instr(OP_G_END)]
        self.check_graph(instrs, descs, a.tobytes() + b.tobytes(), a @ b.T)

    def test_fp16_softmax_uses_element_count_not_byte_count(self):
        values = np.array([-2., -1., 0., 1., 2., -1000., 3., 0.5], dtype='<f2')
        actual = self.run_softmax(values)
        x = values.astype(np.float64)
        expected = np.exp(x - x.max())
        expected = (expected / expected.sum()).astype(np.float32)
        np.testing.assert_allclose(actual, expected, atol=1e-3, rtol=1e-2)

    def test_fp16_softmax_normalizes_a_full_scratch_row(self):
        values = np.zeros(4096, dtype='<f2')
        actual = self.run_softmax(values)
        np.testing.assert_array_equal(actual, np.full(4096, 1 / 4096, dtype=np.float32))

    def run_softmax(self, values):
        n = len(values)
        descs = [(0, 0, 2 * n, (1, n)), (DDR_GRAPH_IO_BASE, 2 * n, 2 * n, (1, n))]
        instrs = [encode_instr(OP_G_DMA_LOAD, src0=0),
                  encode_instr(OP_G_SOFTMAX, dst=1, src0=0),
                  encode_instr(OP_G_DMA_STORE, src0=1), encode_instr(OP_G_END)]
        with TemporaryDirectory() as temp:
            path = Path(temp)
            path.joinpath('program.bin').write_bytes(b''.join(instrs))
            path.joinpath('tdesc.bin').write_bytes(b''.join(
                encode_tdesc(off, addr, size, shape, dtype=DTYPE_FP16) for off, addr, size, shape in descs))
            path.joinpath('ddr_image.bin').write_bytes(values.tobytes())
            proc = subprocess.run([str(Path(os.environ['ONNX_SMOKE_SIM']).resolve()), '--datadir', temp,
                                   '--no-vcd', '--structural-only', '--output-bin', 'actual.bin'],
                                  cwd=temp, capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
            return np.fromfile(path / 'actual.bin', dtype='<f2').astype(np.float32)

    def test_rejects_a_missing_page_local_tensor_table(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            load, end = encode_instr(OP_G_DMA_LOAD), encode_instr(OP_G_END)
            path.joinpath('program.bin').write_bytes(load + end)
            path.joinpath('program.1.bin').write_bytes(load + end)
            path.joinpath('tdesc.0.bin').write_bytes(encode_tdesc(0, 0, 1, (1, 1)))
            path.joinpath('ddr_image.bin').write_bytes(b'\x11')
            proc = self.run_structural(path, '--program-pages', '2')
            self.assertNotEqual(proc.returncode, 0, proc.stdout)
            self.assertIn('tdesc.1.bin', proc.stdout + proc.stderr)

    def test_rejects_program_without_terminal_end(self):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            path.joinpath('program.bin').write_bytes(encode_instr(OP_G_DMA_LOAD))
            path.joinpath('tdesc.bin').write_bytes(encode_tdesc(0, 0, 1, (1, 1)))
            path.joinpath('ddr_image.bin').write_bytes(b'\x11')
            proc = self.run_structural(path)
            self.assertNotEqual(proc.returncode, 0, proc.stdout)
            self.assertIn('END', proc.stdout + proc.stderr)

    def run_structural(self, path, *flags):
        return subprocess.run([str(Path(os.environ['ONNX_SMOKE_SIM']).resolve()), '--datadir', str(path),
                               '--no-vcd', '--structural-only', *flags],
                              cwd=path, capture_output=True, text=True, timeout=30)

    def test_sram_survives_reloading_the_graph_program(self):
        data = np.array([1, 2], dtype='<f2')
        descs = [(0, 0, 4, (1, 2)), (DDR_GRAPH_IO_BASE, 0, 4, (1, 2))]
        end = encode_instr(OP_G_END)
        pages = [[encode_instr(OP_G_DMA_LOAD), end],
                 [encode_instr(OP_G_EW_ADD), encode_instr(OP_G_DMA_STORE, src0=1), end]]
        self.check_graph(pages[0], descs, data.tobytes(), data * 2, extra_pages=pages[1:])

    def check_graph(self, instrs, descs, ddr, expected, extra_pages=()):
        with TemporaryDirectory() as temp:
            path = Path(temp)
            path.joinpath('program.bin').write_bytes(b''.join(instrs))
            path.joinpath('tdesc.bin').write_bytes(b''.join(
                encode_tdesc(off, addr, n, shape, dtype=DTYPE_FP16) for off, addr, n, shape in descs))
            path.joinpath('ddr_image.bin').write_bytes(ddr)
            path.joinpath('golden.bin').write_bytes(expected.astype('<f2').tobytes())
            flags = []
            if extra_pages:
                flags += ['--program-pages', str(1 + len(extra_pages))]
                for i, page in enumerate(extra_pages, start=1):
                    path.joinpath(f'program.{i}.bin').write_bytes(b''.join(page))
            proc = subprocess.run([str(Path(os.environ['ONNX_SMOKE_SIM']).resolve()), '--datadir', temp, '--no-vcd', *flags],
                                  capture_output=True, text=True, timeout=30)
            self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
