import os
from pathlib import Path
import subprocess
import sys
import unittest


class TestQwen35Graph(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('ONNX_SMOKE_SIM') and os.environ.get('QWEN35_CHECKPOINT'),
                         'set ONNX_SMOKE_SIM and QWEN35_CHECKPOINT for the real-weight RTL test')
    def test_original_core_runs_all_four_layers(self):
        tool = Path(__file__).resolve().parents[1] / 'tools' / 'qwen35_graph_demo.py'
        result = subprocess.run([sys.executable, str(tool), '--checkpoint', os.environ['QWEN35_CHECKPOINT'],
                                 '--simulator', os.environ['ONNX_SMOKE_SIM'], '--tokens', '255,0,63,2'],
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('logits: max absolute error', result.stdout)
        self.assertIn('4 token positions verified', result.stdout)
