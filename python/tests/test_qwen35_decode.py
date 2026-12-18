import os
from pathlib import Path
import subprocess
import sys
import unittest


class TestQwen35Decode(unittest.TestCase):
    @unittest.skipUnless(os.environ.get('QWEN35_CORE_SIM') and os.environ.get('QWEN35_CHECKPOINT'),
                         'set QWEN35_CORE_SIM and QWEN35_CHECKPOINT for host-driven RTL decoding')
    def test_host_selects_tokens_and_keeps_state_on_device(self):
        tool = Path(__file__).resolve().parents[1] / 'tools' / 'qwen35_graph_decode.py'
        result = subprocess.run([sys.executable, str(tool), '--checkpoint', os.environ['QWEN35_CHECKPOINT'],
                                 '--simulator', os.environ['QWEN35_CORE_SIM'],
                                 '--prompt-tokens', '1,2', '--max-new-tokens', '2'],
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('host-driven token steps verified', result.stdout)
        self.assertIn('Generated tokens: [2, 2]', result.stdout)
