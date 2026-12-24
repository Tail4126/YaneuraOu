"""SFNN の l1x (_l1decl など) と _l1neg の評価値を、定義から計算し直した値と比べる。

使い方: python3 tools/tests/nnue/sfnn_l1x_smoke.py エンジン アーキテクチャ名 [--nets 3] [--positions 200] [--seed 1]
  例:   python3 tools/tests/nnue/sfnn_l1x_smoke.py source/YaneuraOu-by-gcc \\
            SFNN_halfka2_1024_7_64_l1neg_l1decl_l1kingpos_l1hand_l1progress8
  アーキテクチャ名は、エンジンをビルドしたときの YANEURAOU_EDITION から YANEURAOU_ENGINE_ を除いたもの。

FT の重みを 0 にした nn.bin を作ると、fc_0 の出力は bias と l1x の入力だけで決まる。残りの重みを乱数にして、
期待される評価値を L1X_README.md の定義だけから計算し、`eval` の値と比べる。(C++ のコードは参照しない)
最後に、_l1neg の有無だけが違う nn.bin を、エンジンがエラーにすることを確かめる。
Python の標準ライブラリだけで動く。
"""
import argparse
import math
from pathlib import Path
import random
import re
import struct
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'tools/build'))

import nnue_dummy_gen as gen  # noqa: E402
from nnue_arch_common import SFNN_L1NEG_HASH_XOR  # noqa: E402

BLACK, WHITE = 0, 1
MAX_HAND = (('P', 18), ('L', 4), ('N', 4), ('S', 4), ('G', 4), ('B', 2), ('R', 2))
FIXED = [
    'lnsgkgsnl/1r5b1/ppppppppp/9/9/9/PPPPPPPPP/1B5R1/LNSGKGSNL b - 1',
    'lnsgkgsnl/1r5b1/ppppppppp/9/9/2P6/PP1PPPPPP/1B5R1/LNSGKGSNL w - 2',
    # 持ち駒の上限
    '4k4/9/9/9/9/9/9/9/4K4 b 2R2B4G4S4N4L18P 1',
    '4k4/9/9/9/9/9/9/9/4K4 w 2r2b4g4s4n4l18p 1',
    # 二歩
    '4k4/P1P6/P1P6/9/9/p1p6/p8/9/4K4 b - 1',
    '4k4/P1P6/P1P6/9/9/p1p6/p8/9/4K4 w - 1',
    # 行き所のない歩 (ルール上はない局面。範囲外を読まないこと)
    'P3k3P/9/9/9/9/9/9/9/p3K3p b - 1',
    'P3k3P/9/9/9/9/9/9/9/p3K3p w - 1',
    # 入玉
    'K8/PPPPPPPPP/+B+B+R+RGGGG1/9/9/9/9/9/8k b 4S4N4L9P 1',
    'k8/9/9/9/9/9/+b+b+r+rgggg1/ppppppppp/8K w 4s4n4l9p 1',
]


def random_sfen(rng):
    """玉 2 枚と、盤上と持ち駒に散らした残りの 38 枚。二歩や行き所のない駒も混ざる。"""
    grid = [[''] * 9 for _ in range(9)]
    cells = [(r, f) for r in range(9) for f in range(9)]
    rng.shuffle(cells)
    kr, kf = cells.pop()
    grid[kr][kf] = 'K'
    enemy = next(c for c in cells if max(abs(c[0] - kr), abs(c[1] - kf)) > 1)
    cells.remove(enemy)
    grid[enemy[0]][enemy[1]] = 'k'
    on_board, to_black = rng.random(), rng.choice((0, 0.1, 0.5, 0.9, 1))
    hands = {BLACK: '', WHITE: ''}
    for piece, count in MAX_HAND:
        hand = [0, 0]
        for _ in range(count):
            if rng.random() < on_board and cells:
                r, f = cells.pop()
                promote = '+' if piece != 'G' and rng.random() < 0.3 else ''
                grid[r][f] = promote + (piece if rng.random() < 0.5 else piece.lower())
            else:
                hand[rng.random() >= to_black] += 1
        for color, name in ((BLACK, piece), (WHITE, piece.lower())):
            if hand[color]:
                hands[color] += (str(hand[color]) if hand[color] > 1 else '') + name
    rows = []
    for row in grid:
        text, empty = '', 0
        for piece in row + [None]:
            if piece == '':
                empty += 1
                continue
            text += (str(empty) if empty else '') + (piece or '')
            empty = 0
        rows.append(text)
    return f"{'/'.join(rows)} {rng.choice('bw')} {hands[BLACK] + hands[WHITE] or '-'} 1"


def parse_sfen(sfen):
    board, turn, hand, _ = sfen.split()
    pieces = []  # (色, 駒 (大文字。成りは '+'), 筋 0..8 (0 = 1筋), 段 0..8)
    for rank, row in enumerate(board.split('/')):
        file = 8
        for promote, name in re.findall(r'(\+?)([A-Za-z]|\d)', row):
            if name.isdigit():
                file -= int(name)
                continue
            pieces.append((BLACK if name.isupper() else WHITE, promote + name.upper(), file, rank))
            file -= 1
    hands = ({}, {})
    if hand != '-':
        for count, name in re.findall(r'(\d*)([A-Za-z])', hand):
            hands[BLACK if name.isupper() else WHITE][name.upper()] = int(count or 1)
    return pieces, hands, BLACK if turn == 'b' else WHITE


def input_bits(sfen, groups, progress):
    """L1X_README.md の「入力の定義」のとおりに、0/1 の入力を並べる。"""
    pieces, hands, stm = parse_sfen(sfen)
    sides = (stm, 1 - stm)
    advance = lambda color, rank: 8 - rank if color == BLACK else rank  # 自陣の一番奥の段から何段前か
    bits = []
    if 'L1DECL' in groups:
        for c in sides:
            camp = [p for color, p, _, rank in pieces if color == c and p != 'K' and advance(c, rank) >= 6]
            points = sum(5 if p[-1] in 'BR' else 1 for p in camp)
            points += sum(n * (5 if p in 'BR' else 1) for p, n in hands[c].items())
            d = (28 if c == BLACK else 27) - points
            e = 10 - len(camp)
            bits += [d <= t for t in (20, 15, 12, 10, 8, 6, 4, 3, 2, 1, 0, -2)]
            bits += [e <= t for t in (6, 3, 1, 0)]
    if 'L1KINGPOS' in groups:
        for c in sides:
            king = [(file, rank) for color, p, file, rank in pieces if color == c and p == 'K']
            if king:
                file, rank = king[0]
                bits += [advance(c, rank) >= t for t in range(1, 9)] + [abs(file - 4) >= t for t in range(1, 5)]
            else:
                bits += [False] * 12
    if 'L1HAND' in groups:
        for c in sides:
            for piece, limit in MAX_HAND:
                bits += [hands[c].get(piece, 0) >= t for t in range(1, limit + 1)]
    if 'L1PROGRESS' in groups:
        n = groups['L1PROGRESS']
        section = min(progress * n // 256, n - 1)
        bits += [section >= k + 1 for k in range(n - 1)]
    for group in ('L1PAWNFILE', 'L1PAWNRANK'):
        if group not in groups:
            continue
        for c in sides:
            for f in range(9):
                file = f if stm == BLACK else 8 - f
                a = max((advance(c, rank) for color, p, pf, rank in pieces
                         if color == c and p == 'P' and pf == file), default=-1)
                bits += [a >= 0] if group == 'L1PAWNFILE' else [a >= k for k in range(8)]
    return bits


class Net:
    """FT の重みが 0 の nn.bin (と progress.bin)。"""

    def __init__(self, spec, rng):
        self.spec, self.l1x = spec, spec['l1x']
        self.h1, self.h2 = spec['hidden1'], spec['hidden2']
        self.fc0_out = gen.sfnn_hidden1_output_dims(self.h1)
        self.l2_in = self.h1 * (3 if self.l1x.l1neg else 2)
        self.l1x_dims = sum(block.dims for block in self.l1x.blocks())
        values = lambda n, limit: [rng.randint(-limit, limit) for _ in range(n)]
        self.b1 = values(self.fc0_out, 6000)
        self.w1x = [values(self.fc0_out, 14) for _ in range(self.l1x_dims)]
        self.b2 = values(self.h2, 6000)
        self.w2 = [values(self.l2_in, 12) for _ in range(self.h2)]
        self.b3 = rng.randint(-9000, 9000)
        self.w3 = values(self.h2, 15)
        # progress.bin の重みをすべて同じ値にすると、和は局面によらず 38 枚 × 双方の玉 = 76 倍になる。
        self.progress_weight = rng.uniform(-4.5, 4.5) / 76
        total = 76 * round(self.progress_weight * 65536)
        logit = lambda p: math.log(p) - math.log(1 - p)
        self.progress = sum(total >= round(logit((i + 1) / 256) * 65536) for i in range(255))

    def write(self, directory, hash_xor=0):
        spec, l1x = self.spec, self.l1x
        feature = gen.NNUE_FEATURES[spec['feature']]
        int8 = lambda row, n: struct.pack(f'<{len(row)}b', *row) + bytes(n - len(row))
        layer = struct.pack('<I', gen.SFNN_NETWORK_HASH ^ l1x.hash_xor() ^ hash_xor)
        layer += struct.pack(f'<{self.fc0_out}i', *self.b1)
        layer += bytes(self.fc0_out * gen.ceil_to_multiple(spec['transformed_dims'], 32))
        rows = iter(self.w1x)
        for block in l1x.blocks():
            layer += struct.pack('<II', block.magic, block.dims)
            layer += b''.join(int8(next(rows), self.fc0_out) for _ in range(block.dims))
        layer += struct.pack(f'<{self.h2}i', *self.b2)
        layer += b''.join(int8(row, gen.ceil_to_multiple(self.l2_in, 32)) for row in self.w2)
        layer += struct.pack('<i', self.b3) + int8(self.w3, gen.ceil_to_multiple(self.h2, 32))
        with open(directory / 'nn.bin', 'wb') as stream:
            gen.write_header(stream, gen.SFNN_HASH_VALUE, 'sfnn_l1x_smoke')
            gen.write_feature_transformer(stream, feature.dimensions, spec['transformed_dims'], feature.hash_value,
                                          random.Random(0), 'zero', sfnn=True)
            for _ in range(spec['layer_stacks']):  # LayerStack はどれも同じ重みにする
                stream.write(layer)
        (directory / 'progress.bin').write_bytes(struct.pack('<d', self.progress_weight) * (gen.SQ_NB * gen.FE_END))

    def evaluate(self, sfen, fv_scale):
        bits = input_bits(sfen, self.l1x.groups, self.progress)
        assert len(bits) == self.l1x_dims
        x = list(self.b1)
        for bit, row in zip(bits, self.w1x):
            if bit:
                x = [a + 127 * w for a, w in zip(x, row)]
        clip = lambda v: max(0, min(127, v))
        hidden = x[:self.h1]
        inputs = [min(127, v * v >> 19) for v in hidden] + [clip(v >> 6) for v in hidden]
        if self.l1x.l1neg:
            inputs += [clip(-v >> 6) for v in hidden]
        out = self.b3
        for bias, row, w3 in zip(self.b2, self.w2, self.w3):
            out += w3 * clip(bias + sum(w * v for w, v in zip(row, inputs)) >> 6)
        if self.fc0_out > self.h1:
            out += x[self.h1]
        return bits, int(out / fv_scale)  # C++ の整数除算と同じく 0 の方向に丸める


def run_engine(engine, directory, positions, fv_scale=16):
    commands = ['setoption name USI_Hash value 16', 'setoption name BookFile value no_book',
                f'setoption name EvalDir value {directory}', f'setoption name FV_SCALE value {fv_scale}', 'isready']
    for sfen in positions:
        commands += [f'position sfen {sfen}', 'eval']
    result = subprocess.run([str(engine)], input='\n'.join(commands + ['quit', '']), capture_output=True, text=True,
                            encoding='utf-8', errors='replace', cwd=engine.parent, timeout=1800)
    return result.stdout + result.stderr


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('engine')
    parser.add_argument('arch')
    parser.add_argument('--nets', type=int, default=3)
    parser.add_argument('--positions', type=int, default=200)
    parser.add_argument('--seed', type=int, default=1)
    args = parser.parse_args()
    engine = Path(args.engine).resolve()
    spec = gen.parse_arch(args.arch)
    if not spec['sfnn'] or spec['sfnn2'] or spec['cyf'] is not None:
        parser.error('SFNN のアーキテクチャ名を指定してください (SFNNv20 と CYF は対象外)')

    rng = random.Random(args.seed)
    positions = FIXED + [random_sfen(rng) for _ in range(args.positions)]
    checked = failed = 0
    seen = [set() for _ in range(sum(block.dims for block in spec['l1x'].blocks()))]
    with tempfile.TemporaryDirectory(prefix='yane-l1x-') as name:
        directory = Path(name).resolve()
        for index in range(args.nets):
            net = Net(spec, rng)
            net.write(directory)
            output = run_engine(engine, directory, positions)
            lines = [line for line in output.splitlines() if line.startswith('Final evaluation')]
            if len(lines) != len(positions) or 'hash mismatch' in output:
                print(output[-2000:])
                raise SystemExit('エンジンが nn.bin を読めないか、評価値を出しませんでした。アーキテクチャ名は合っていますか?')
            for sfen, line in zip(positions, lines):
                if 'evaluation: none' in line:  # 王手の局面では eval が値を出さない
                    continue
                bits, want = net.evaluate(sfen, 16)
                for values, bit in zip(seen, bits):
                    values.add(bool(bit))
                got = int(re.search(r'(-?\d+) \(internal units\)', line)[1])
                checked += 1
                if got != want:
                    failed += 1
                    if failed <= 5:
                        print(f'NG net {index}: {sfen}  期待 {want}  エンジン {got}')
        print(f'評価値: {checked - failed} / {checked} 一致')
        if seen:
            print(f'入力: {sum(len(values) == 2 for values in seen)} / {len(seen)} 個で 0 と 1 の両方を確認')

        net.write(directory, SFNN_L1NEG_HASH_XOR)
        rejected = 'differ in _l1neg' in run_engine(engine, directory, FIXED[:1])
        print(f"_l1neg の有無が違う nn.bin: {'エラーになった (正しい)' if rejected else '読めてしまった (誤り)'}")
    if failed or not checked or not rejected:
        raise SystemExit(1)
    print('OK')


if __name__ == '__main__':
    main()
