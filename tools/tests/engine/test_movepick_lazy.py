"""Check that the lazy quiet sorter returns moves in the upstream partial-sort order."""
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import unittest


class LazyQuietsTest(unittest.TestCase):
    def test_order(self):
        # test_movepick_sort.py と同じビルドの方法
        root = Path(__file__).resolve().parents[3]
        compiler = os.environ.get('CXX', 'c++')
        if not shutil.which(compiler):
            self.skipTest(f'C++ compiler not found: {compiler}')
        if platform.system() != 'Linux' or platform.machine() not in ('x86_64', 'amd64'):
            self.skipTest('requires x86-64 Linux and linker section garbage collection')
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / 'movepick_lazy_test'
            subprocess.run([compiler, '-std=c++17', '-O2', '-ffunction-sections', '-fdata-sections', '-Wl,--gc-sections',
                            '-DYANEURAOU_ENGINE_MATERIAL', '-DUSE_SSE2', '-msse2',
                            str(root / 'tools/tests/engine/movepick_lazy_test.cpp'), '-o', str(binary)],
                           check=True, timeout=90)
            subprocess.run([str(binary)], check=True, timeout=60)


if __name__ == '__main__':
    unittest.main()
