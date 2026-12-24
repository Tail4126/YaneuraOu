"""Compare the SSE sparse-input kernels (layers/sparse_input_sse.h) with a plain dot product."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]


@unittest.skipUnless(platform.machine().lower() in ('x86_64', 'amd64'), 'requires x86-64')
class SparseInputSseTest(unittest.TestCase):
    def test_exact(self):
        compiler = shutil.which('clang++') or shutil.which('g++')
        if not compiler:
            self.skipTest('C++ compiler not found')
        for flags in (['-DUSE_SSSE3', '-mssse3'], ['-DUSE_SSE42', '-msse4.2'],
                      ['-DUSE_SSE42', '-msse4.2', '-DNNUE_SPARSE_INPUT_GROUP_SIZE=8']):
            with self.subTest(flags=flags), tempfile.TemporaryDirectory(prefix='sparse-input-') as tmp:
                binary = Path(tmp) / ('test.exe' if os.name == 'nt' else 'test')
                subprocess.run([compiler, '-std=c++17', '-O2', '-DYANEURAOU_ENGINE_SFNN', *flags, '-I', str(ROOT / 'source'),
                                str(Path(__file__).with_name('sparse_input_sse_test.cpp')), '-o', str(binary)],
                               check=True, timeout=180)
                result = subprocess.run([str(binary)], stderr=subprocess.PIPE, text=True, timeout=120)
                allowed = (0, 2) if 'NNUE_SPARSE_INPUT_GROUP_SIZE' in flags[-1] else (0,)
                self.assertIn(result.returncode, allowed, result.stderr)


if __name__ == '__main__':
    unittest.main()
