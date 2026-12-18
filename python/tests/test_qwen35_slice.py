import unittest

import torch

from tools.qwen35_slice_demo import full_channel_map, linear_channel_map


class TestSliceLayout(unittest.TestCase):
    def test_linear_projection_and_convolution_share_qkv_layout(self):
        qk, value, qkv = linear_channel_map(16, 16, 128, 128)
        self.assertEqual(len(qk), 64)
        self.assertEqual(len(value), 64)
        self.assertEqual(qk[16:18], [128, 129])
        self.assertEqual(qkv[64:66], [2048, 2049])
        self.assertEqual(qkv[128:130], [4096, 4097])
        self.assertEqual(qkv[-1], 4495)

    def test_full_attention_keeps_rotary_pairs_and_gate_order(self):
        query, key, value, output, rotary = full_channel_map(256, 0.25)
        self.assertEqual(rotary[:5], [0, 1, 32, 33, 64])
        self.assertEqual(query[16:32], list(range(256, 272)))
        self.assertEqual(query[32:36], [512, 513, 544, 545])
        self.assertEqual(key, rotary)
        self.assertEqual(value, list(range(16)))
        self.assertEqual(output[16:32], list(range(256, 272)))
        # The official split-half RoPE applied to a selected pair commutes with slicing.
        x = torch.arange(256, dtype=torch.float64)
        theta = 10_000_000
        freqs = theta ** (-torch.arange(32, dtype=torch.float64) / 32)
        angles = freqs * 3
        left, right = x[:32], x[32:64]
        reference = torch.cat((left * angles.cos() - right * angles.sin(),
                               right * angles.cos() + left * angles.sin(), x[64:]))
        selected = x[rotary].clone()
        freq_small = (theta ** (4 / 64)) ** (-torch.arange(2, dtype=torch.float64) / 2)
        a = freq_small * 3
        left, right = selected[:2].clone(), selected[2:4].clone()
        selected[:2] = left * a.cos() - right * a.sin()
        selected[2:4] = right * a.cos() + left * a.sin()
        torch.testing.assert_close(selected, reference[rotary])
