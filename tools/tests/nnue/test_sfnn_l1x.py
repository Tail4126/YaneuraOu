"""SFNN の l1x (_l1decl など) と _l1neg の、アーキテクチャ名の解析と定数を確認する。(エンジンは不要)

python3 -m unittest tools.tests.nnue.test_sfnn_l1x
"""
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
BUILD = ROOT / 'tools/build'
sys.path.insert(0, str(BUILD))

import nnue_arch_common as common  # noqa: E402
from nnue_dummy_gen import parse_arch  # noqa: E402

BASE = 'SFNN_halfka2_1024_7_64'
ALL = ['l1decl', 'l1kingpos', 'l1hand', 'l1progress8', 'l1pawnrank']
BAD = [
    'l1neg_l1neg', 'l1hand_l1hand', 'l1progress2_l1progress3', 'l1progress8_l1progress8',
    'l1progress', 'l1progress1', 'l1progress5', 'l1progress08', 'l1progressx',
    'l1pawnfile_l1pawnrank', 'ek', 'l1foo',
]


def generate(arch, out):
    return subprocess.run([sys.executable, str(BUILD / 'nnue_arch_gen.py'), arch, str(out)],
                          capture_output=True, text=True, encoding='utf-8', errors='replace')


def header_of(arch):
    with tempfile.TemporaryDirectory(prefix='yane-l1x-') as directory:
        result = generate(arch, directory)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)
        files = [p for p in Path(directory).rglob('*') if p.is_file()]
        assert len(files) == 1, files
        return files[0].read_text(encoding='utf-8')


class SfnnL1xTest(unittest.TestCase):
    def test_order_does_not_matter(self):
        a = parse_arch('_'.join([BASE, 'k3k3', *ALL, 'l1neg']))
        b = parse_arch('_'.join([BASE, 'l1neg', *reversed(ALL), 'k3k3']))
        self.assertEqual(a['l1x'].blocks(), b['l1x'].blocks())
        self.assertEqual(a['l1x'].hash_xor(), b['l1x'].hash_xor())
        self.assertTrue(a['l1x'].l1neg and b['l1x'].l1neg)
        self.assertEqual((a['layer_stacks'], b['layer_stacks']), (9, 9))
        self.assertEqual([x.dims for x in a['l1x'].blocks()], [32, 24, 76, 7, 144])

    def test_plain_arch_has_no_l1x(self):
        l1x = parse_arch(BASE)['l1x']
        self.assertEqual((l1x.blocks(), l1x.hash_xor(), l1x.cpp_spec()), ([], 0, 0))

    def test_generator_defines(self):
        text = header_of('_'.join([BASE, 'l1hand', 'l1progress16', 'l1neg']))
        self.assertIn(f'kL1xSpec = {1 << 2 | 1 << 3 | 16 << 8 | 1 << 16}u;', text)
        defines = set(re.findall(r'#define (NNUE_SFNN_(?:L1|USES)\w*)', text))
        self.assertEqual(defines, {'NNUE_SFNN_L1X', 'NNUE_SFNN_L1HAND', 'NNUE_SFNN_L1PROGRESS_BUCKETS',
                                   'NNUE_SFNN_USES_PROGRESS'})

    def test_l1neg_alone_is_not_an_input(self):
        text = header_of(f'{BASE}_l1neg')
        self.assertIn(f'kL1xSpec = {1 << 16}u;', text)
        self.assertNotIn('#define NNUE_SFNN_L1X', text)

    def test_bad_names_are_rejected_by_both_generators(self):
        names = [f'{BASE}_{x}' for x in BAD]
        names += ['SFNNv20_halfkahm2_1024_16_32_k5k5_l1neg', 'SFNNv20_halfkahm2_1024_16_32_k5k5_l1hand',
                  'SFNN_ka2_3072_7_64_c1024_s256x8_k3k3_l1decl']
        with tempfile.TemporaryDirectory(prefix='yane-l1x-') as directory:
            for name in names:
                with self.subTest(name=name):
                    with self.assertRaises(ValueError):
                        parse_arch(name)
                    result = generate(name, directory)
                    self.assertNotEqual(result.returncode, 0)
                    self.assertIn('Error!', result.stdout)

    def test_constants_match_cpp(self):
        """nnue_arch_common.py の値が sfnn_l1x.h と同じか。"""
        text = (ROOT / 'source/nnue/architectures/sfnn_l1x.h').read_text(encoding='utf-8')
        cpp = {}
        for name, value in re.findall(r'constexpr (?:u32|IndexType)\s+(kSfnnL1\w+)\s*=\s*([^;]+);', text):
            shift = re.fullmatch(r'1u << (\d+)', value.strip())
            cpp[name] = 1 << int(shift[1]) if shift else value.strip()
        number = lambda name: cpp[name] if isinstance(cpp[name], int) else int(cpp[name].rstrip('u'), 0)
        for group in common.SFNN_L1X_GROUPS:
            with self.subTest(group=group.token):
                self.assertEqual(number(f'kSfnn{group.key.replace("L1", "L1x", 1)}'), 1 << group.spec_bit)
                name = f'kSfnn{group.key.replace("L1", "L1x", 1)}'
                self.assertEqual(number(name + 'Magic'), group.magic)
                self.assertEqual(number(name + 'HashXor'), group.hash_xor)
                if group.token != 'L1PROGRESS':
                    self.assertEqual(number(name + 'Dims'), group.dims)
        self.assertEqual(number('kSfnnL1Neg'), 1 << common.SFNN_L1NEG_SPEC_BIT)
        self.assertEqual(number('kSfnnL1NegHashXor'), common.SFNN_L1NEG_HASH_XOR)


if __name__ == '__main__':
    unittest.main()
