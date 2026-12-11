#!/usr/bin/env python3
"""CPU golden tests for inline PEFT merge in rwkv_quantize (requires torch).

Usage:
  python3 test/training/quantize_peft_merge_test.py \
      --quantizer build/rwkv_quantize \
      --merger build/rwkv_peft_weight_merge -v
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
import zipfile

import torch

parser = argparse.ArgumentParser()
parser.add_argument('--quantizer', required=True)
parser.add_argument('--merger', required=True)
parser.add_argument('--threads', type=int, default=2,
                    help='Thread count; use 1 for builds without OpenMP')
args, rest = parser.parse_known_args()
QUANTIZER = str(Path(args.quantizer).resolve())
MERGER = str(Path(args.merger).resolve())
NAMES = ['att.receptance.weight', 'att.key.weight', 'att.value.weight',
         'att.output.weight', 'ffn.key.weight', 'ffn.value.weight']


class QuantizePeftMergeTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        torch.manual_seed(42)

    def fixture(self, method='nora', dtype=torch.bfloat16, factor_dtype=torch.bfloat16,
                master=False, packed=False, alias=False, rank=3, scale=1.0):
        weights = {
            'emb.weight': (torch.randn(8, 7) * 0.2).to(dtype),
            'ln_out.weight': torch.ones(7, dtype=torch.float32),
            'head.weight': (torch.randn(8, 7) * 0.2).to(dtype),
        }
        factors, targets, raw = {}, [], bytearray()
        for i, suffix in enumerate(NAMES):
            name = 'blocks.0.' + suffix
            rows, cols = 4 + i, 7 + i
            weights[name] = (torch.randn(rows + 1, cols) * 0.2).to(dtype)[1:]
            bname = name + ('.B' if method == 'nora' else '.D')
            target = dict(name=bname, layer=0, target=suffix, in_features=cols, shape=[rows, rank])
            pairs = [(bname, (rows, rank))]
            if method == 'nora':
                target.update(a_name=name + '.A', a_shape=[rank, cols])
                pairs.append((name + '.A', (rank, cols)))
            for key, shape in pairs:
                value = torch.randn(shape) * 0.1
                forward = value.to(factor_dtype)
                raw += forward.contiguous().view(torch.uint8).numpy().tobytes()
                if master:
                    for kind in ['master', 'gradient', 'adam_m', 'adam_v']:
                        factors[key + '.' + kind] = value if kind == 'master' else torch.zeros_like(value)
                else:
                    factors[key] = forward
            targets.append(target)
        if packed:
            names = [name for name in weights if name.startswith('blocks.')]
            weights['packed_untouched'] = torch.randn(17).to(dtype)
            names.append('packed_untouched')
            storage = torch.cat([torch.zeros(5, dtype=dtype)] + [weights[name].flatten() for name in names])
            offset = 5
            for name in names:
                old = weights[name]
                weights[name] = storage[offset:offset + old.numel()].reshape(old.shape)
                offset += old.numel()
        if alias:
            weights['overlapping_alias'] = weights['blocks.0.' + NAMES[0]]
        base, adapter = self.root / 'base.pth', self.root / 'adapter.pth'
        torch.save(weights, base)
        meta = dict(format_version=1, method=method, dtype=str(factor_dtype).split('.')[-1],
                    layout='low_rank_ba' if method == 'nora' else 'modulo_rank_zero_pad',
                    kind='inference_adapter', rank=rank, alpha=rank * scale, scale=scale,
                    base_fingerprint=hashlib.sha256(base.read_bytes()).hexdigest(), targets=targets)
        if method == 'nora':
            meta['initialization'] = 'nora_init'
        canonical = json.dumps(meta, sort_keys=True, separators=(',', ':')).encode()
        meta['content_version'] = hashlib.sha256(canonical + raw).hexdigest()
        if master:
            meta['tensor_source'] = 'master'
            factors['initial_state'] = torch.zeros(10)
        torch.save(factors, adapter)
        with zipfile.ZipFile(adapter, 'a') as z:
            z.writestr('adapter/' + method + '.json', json.dumps(meta))
        return weights, base, adapter

    def run_two_step(self, base, adapter, method, scale=None, policy=None):
        merged = self.root / 'merged.pth'
        out = self.root / 'two_step.rwkvq'
        if merged.exists():
            merged.unlink()
        m_cmd = [MERGER, '--method', method, '--model', str(base),
                 '--adapter', str(adapter), '--output', str(merged),
                 '--threads', str(args.threads)]
        if scale is not None:
            m_cmd += ['--scale', str(scale)]
        res = subprocess.run(m_cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        q_cmd = [QUANTIZER, '--threads', str(args.threads)]
        if policy is not None:
            q_cmd += ['--policy', str(policy)]
        q_cmd += [str(merged), str(out)]
        res = subprocess.run(q_cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stdout + res.stderr)
        return out

    def run_one_step(self, base, adapter, method='auto', scale=None, policy=None, ok=True):
        out = self.root / 'one_step.rwkvq'
        cmd = [QUANTIZER, '--adapter', str(adapter), '--threads', str(args.threads)]
        if method is not None:
            cmd += ['--method', method]
        if scale is not None:
            cmd += ['--scale', str(scale)]
        if policy is not None:
            cmd += ['--policy', str(policy)]
        cmd += [str(base), str(out)]
        res = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(res.returncode == 0, ok, res.stdout + res.stderr)
        return out

    def test_byte_identical_matrix(self):
        for method in ['miss', 'nora']:
            for dtype in [torch.float32, torch.float16, torch.bfloat16]:
                for factor_dtype in [torch.float16, torch.bfloat16]:
                    for master in [False, True]:
                        with self.subTest(method=method, dtype=dtype, factor_dtype=factor_dtype, master=master):
                            _, base, adapter = self.fixture(method, dtype, factor_dtype, master)
                            two = self.run_two_step(base, adapter, method, scale='-0.5')
                            one = self.run_one_step(base, adapter, method='auto', scale='-0.5')
                            self.assertEqual(one.read_bytes(), two.read_bytes())
                            self.assertFalse(Path(str(one) + '.source.json').exists())

    def test_packed_policy_and_zero_scale(self):
        policy = self.root / 'policy.json'
        policy.write_text(json.dumps({
            'blocks.0.att.output.weight': 'bf16',
            'blocks.0.att.key.weight': 'fp16',
        }))
        for method in ['miss', 'nora']:
            _, base, adapter = self.fixture(method, packed=True, rank=16)
            two = self.run_two_step(base, adapter, method, policy=policy)
            one = self.run_one_step(base, adapter, method=method.upper(), policy=policy)
            self.assertEqual(one.read_bytes(), two.read_bytes())
            plain = self.root / 'plain.rwkvq'
            res = subprocess.run([QUANTIZER, str(base), str(plain)], capture_output=True, text=True)
            self.assertEqual(res.returncode, 0, res.stderr)
            zero = self.run_one_step(base, adapter, scale='0')
            self.assertEqual(zero.read_bytes(), plain.read_bytes())

    def test_error_cases(self):
        _, base, adapter = self.fixture('miss', dtype=torch.float16)
        self.run_one_step(base, adapter, method='nora', ok=False)
        self.run_one_step(base, adapter, scale='1e30', ok=False)
        other = self.root / 'other.pth'
        torch.save({'unrelated': torch.ones(2)}, other)
        self.run_one_step(other, adapter, ok=False)


if __name__ == '__main__':
    unittest.main(argv=[__file__] + rest)
