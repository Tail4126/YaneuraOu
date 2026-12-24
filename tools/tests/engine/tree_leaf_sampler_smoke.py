"""探索木の局面の収集 (SearchTreeSampleMode=DepthLeaf) を、ビルドしたエンジンで確かめる。

使い方: python3 tools/tests/engine/tree_leaf_sampler_smoke.py エンジン 評価関数のフォルダ [--depth 6] [--trials 400]
  例:   python3 tools/tests/engine/tree_leaf_sampler_smoke.py source/YaneuraOu-by-gcc /path/to/eval

エンジンは EXTRA_CPPFLAGS=-DENABLE_SEARCH_TREE_SAMPLING 付きでビルドしたもの。
Python の標準ライブラリだけで動く。cshogi があれば、書き出した評価値が eval コマンドの値と同じかも調べる。
"""
import argparse
from collections import Counter
import math
from pathlib import Path
import re
import struct
import subprocess
import tempfile

RECORD = struct.Struct('<32shHHbB')  # PackedSfen, 評価値, 指し手, 手数, 勝敗, 空き
POSITIONS = [
    'startpos',
    'startpos moves 7g7f 3c3d 2g2f 8c8d',
    'startpos moves 2g2f 8c8d 2f2e 8d8e 6i7h 4a3b 2e2d 2c2d 2h2d',
    'startpos moves 7g7f 8c8d 7i6h 3c3d 6h7g 7a6b 2g2f 3a4b 2f2e 4b3c',
    'sfen l6nl/5+P1gk/2np1S3/p1p4Pp/3P2Sp1/1PPb2P1P/P5GS1/R8/LN4bKL w RGgsn5p 1',
]
NO_SEARCH = [  # 探索しないで bestmove を決める局面
    'sfen 4k4/4G4/4G4/9/9/9/9/9/4K4 w - 1',  # 詰まされている
    'sfen 2K6/PPPPPGGGG/+B+B+R+RSSSS1/9/9/9/9/9/8k b 4N4L13P 1',  # 宣言勝ち
]
CHI2_LIMIT_SIGMA = 4  # カイ二乗値の許容範囲 (正規近似で 4σ)


class Engine:
    def __init__(self, path, eval_dir, out, **options):
        self.out, self.log = out, []
        out.unlink(missing_ok=True)
        self.proc = subprocess.Popen([str(path)], cwd=path.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1)
        self.send('usi')
        self.wait('usiok')
        if not any('option name SearchTreeSampleSeed ' in line for line in self.log):
            raise SystemExit('USI オプション SearchTreeSampleSeed がありません。このパッチを当てて '
                             'EXTRA_CPPFLAGS=-DENABLE_SEARCH_TREE_SAMPLING 付きでビルドしたエンジンを指定してください')
        settings = dict(EvalDir=eval_dir, BookFile='no_book', USI_OwnBook='false', Threads=1, USI_Hash=16,
                        SearchTreeSampleFile=out, SearchTreeSampleMode='DepthLeaf', SearchTreeSampleRate=1,
                        SearchTreeSamplePerSearch=0)
        settings.update(options)
        for name, value in settings.items():
            self.option(name, value)
        self.ready()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        try:
            self.send('quit')
            self.proc.wait(timeout=30)
        finally:
            self.proc.kill()
            self.proc.stdin.close()
            self.proc.stdout.close()

    def send(self, line):
        self.proc.stdin.write(line + '\n')
        self.proc.stdin.flush()

    def wait(self, prefix):
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise SystemExit('エンジンが終了しました:\n' + '\n'.join(self.log[-10:]))
            self.log.append(line.rstrip())
            if line.startswith(prefix):
                return line.strip()

    def option(self, name, value):
        self.send(f'setoption name {name} value {value}')

    def ready(self):
        self.send('isready')
        self.wait('readyok')

    def search(self, position, go):
        """置換表を空にして探索し、(bestmove, ノード数, 書き出したレコード) を返す。
        レコードは bestmove を受け取ったらすぐに読む (それまでに書き終わっているはず)。"""
        self.send('usinewgame')
        self.ready()
        before = self.out.stat().st_size if self.out.exists() else 0
        first = len(self.log)
        self.send(f'position {position}')
        self.send(f'go {go}')
        best = self.wait('bestmove')
        data = self.out.read_bytes()[before:] if self.out.exists() else b''
        assert len(data) % RECORD.size == 0, len(data)
        nodes = [m[1] for line in self.log[first:] if (m := re.search(r' nodes (\d+)', line))]
        return best.split()[1], nodes[-1] if nodes else None, list(RECORD.iter_unpack(data))


def root_ply(position):
    if position.startswith('sfen'):
        return int(position.split()[4])
    return 1 + len(position.split()[2:])


def root_turn(position):
    """root の手番 (0 = 先手)"""
    if position.startswith('sfen'):
        return int(position.split()[2] == 'w')
    return len(position.split()[2:]) % 2


def chi2_ok(counts, weights):
    total, scale = sum(counts), sum(weights)
    chi2 = sum((c - total * w / scale) ** 2 / (total * w / scale) for c, w in zip(counts, weights))
    dof = len(weights) - 1
    return chi2, dof, abs(chi2 - dof) <= CHI2_LIMIT_SIGMA * math.sqrt(2 * dof)


class Checker:
    failed = 0

    def __call__(self, name, ok, detail=''):
        self.failed += not ok
        print(f"{'OK' if ok else 'NG'}  {name}{'  (' + detail + ')' if detail else ''}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('engine')
    parser.add_argument('eval_dir')
    parser.add_argument('--depth', type=int, default=6)
    parser.add_argument('--trials', type=int, default=400, help='選ばれ方の偏りを調べる探索の回数')
    args = parser.parse_args()
    path, eval_dir = Path(args.engine).resolve(), Path(args.eval_dir).resolve()
    go, check = f'depth {args.depth}', Checker()

    with tempfile.TemporaryDirectory(prefix='yane-leaf-') as directory:
        out = Path(directory).resolve() / 'tree.psv'
        engine = lambda **options: Engine(path, eval_dir, out, **options)
        with engine(SearchTreeSampleRate=0) as e:
            plain = [e.search(p, go) for p in POSITIONS]
            check('Rate 0 では書き出さない', not any(r for _, _, r in plain))
        with engine() as e:
            full = [e.search(p, go) for p in POSITIONS]
            check('探索しない局面では書き出さない', not any(e.search(p, go)[2] for p in NO_SEARCH))
            check('depth の指定がなければ書き出さない', not e.search(POSITIONS[0], 'nodes 2000')[2]
                  and any('needs go depth' in line for line in e.log))
        total = sum(len(r) for _, _, r in full)
        check('探索の結果が変わらない', [x[:2] for x in full] == [x[:2] for x in plain], f'候補 {total} 局面')
        # パス (null move) は手番だけを替えて手数を増やさないので、パスを通った局面の手数は root + N より小さい
        check('手番が root から N 手分', total and all(x[0][0] & 1 == (root_turn(p) + args.depth) % 2
                                                       for p, (_, _, r) in zip(POSITIONS, full) for x in r))
        passes = Counter(root_ply(p) + args.depth - x[3] for p, (_, _, r) in zip(POSITIONS, full) for x in r)
        check('手数が root + N (パスの分だけ少ない)', min(passes) == 0 and max(passes) <= args.depth // 2
              and passes[0] >= 0.9 * total, f'パスを通った局面 {total - passes[0]} / {total}')
        check('重複がない', all(len({x[0] for x in r}) == len(r) for _, _, r in full))
        check('指し手と勝敗は 0', all(x[2] == 0 and x[4] == 0 for _, _, r in full for x in r))
        sets = [set(r) for _, _, r in full]

        with engine(SearchTreeSampleRoot='BestMove') as e:
            best = [e.search(p, go) for p in POSITIONS]
        check('BestMove は All の一部', any(r for _, _, r in best) and all(set(r) <= s for (_, _, r), s in zip(best, sets))
              and [x[:2] for x in best] == [x[:2] for x in plain], f'{sum(len(r) for _, _, r in best)} / {total} 局面')

        limit = sorted(abs(x[1]) for s in sets for x in s)[total // 2]
        with engine(SearchTreeSampleMaxStatic=max(limit, 1)) as e:
            same = all(set(e.search(p, go)[2]) == {x for x in s if abs(x[1]) <= max(limit, 1)} for p, s in zip(POSITIONS, sets))
        check('MaxStatic', same, f'|静的評価値| <= {max(limit, 1)}')
        with engine(SearchTreeSampleQuiet='true') as e:
            quiet = [set(e.search(p, go)[2]) for p in POSITIONS]
        check('Quiet は全候補の一部', all(q <= s for q, s in zip(quiet, sets)), f'{sum(map(len, quiet))} / {total} 局面')

        with engine(SearchTreeSamplePerSearch=3) as e:
            picked = [e.search(p, go)[2] for p in POSITIONS]
        check('PerSearch の上限', all(len(r) == min(3, len(s)) and set(r) <= s for r, s in zip(picked, sets)))

        def seeded(seed, positions):
            with engine(SearchTreeSamplePerSearch=2, SearchTreeSampleSeed=seed) as e:
                return {p: sorted(e.search(p, go)[2]) for p in positions}
        a, b = seeded(1, POSITIONS), seeded(1, POSITIONS[::-1])
        check('Seed が同じなら同じ局面 (探索する順番によらない)', a == b)
        check('Seed を変えると変わる', any(seeded(s, POSITIONS) != a for s in (2, 3)))

        # 選ばれ方の偏り。種を 1, 2, 3, ... と変えて 1 局面ずつ選ぶ (種が決まっているので、結果は毎回同じ)
        index, records = min(((i, r) for i, (_, _, r) in enumerate(full) if len(r) >= 8), key=lambda x: len(x[1]))
        order = {x[0]: i for i, x in enumerate(records)}
        scale = max(sorted(abs(x[1]) for x in records)[len(records) // 2], 1)
        sigmoid = lambda v: 1 / (1 + math.exp(-max(-50, min(50, v / scale))))
        for name, weights in (('Uniform', [1.0] * len(records)),
                              ('Balanced', [sigmoid(x[1]) * (1 - sigmoid(x[1])) for x in records])):
            counts = Counter()
            with engine(SearchTreeSamplePerSearch=1, SearchTreeSampleWeight=name, SearchTreeSampleBalanceScale=scale) as e:
                for seed in range(1, args.trials + 1):
                    e.option('SearchTreeSampleSeed', seed)
                    counts.update(order[x[0]] for x in e.search(POSITIONS[index], go)[2])
            chi2, dof, ok = chi2_ok([counts[i] for i in range(len(records))], weights)
            check(f'選ばれ方 {name}', ok and sum(counts.values()) == args.trials, f'カイ二乗値 {chi2:.1f}、自由度 {dof}')
        with engine(SearchTreeSamplePerSearch=1, SearchTreeSampleRate=0.3) as e:
            wrote = 0
            for seed in range(1, args.trials + 1):
                e.option('SearchTreeSampleSeed', seed)
                wrote += len(e.search(POSITIONS[index], go)[2])
        check('Rate 0.3', abs(wrote - 0.3 * args.trials) <= 4 * math.sqrt(0.21 * args.trials), f'{wrote} / {args.trials} 回')

        try:
            import cshogi
        except ImportError:
            print('--  評価値 (cshogi がないので調べません)')
        else:
            import numpy
            board, wrong, n = cshogi.Board(), 0, 0
            with engine(SearchTreeSampleRate=0) as e:
                for x in sorted(set().union(*sets))[:300]:
                    board.set_psfen(numpy.frombuffer(x[0], dtype=numpy.uint8))
                    e.send(f'position sfen {board.sfen()}')
                    e.send('eval')
                    value = re.search(r'(-?\d+) \(internal units\)', e.wait('Final evaluation'))
                    wrong, n = wrong + (value is None or int(value[1]) != x[1]), n + 1
            check('評価値が eval コマンドと同じ', not wrong, f'{n - wrong} / {n} 局面')
    if check.failed:
        raise SystemExit(f'{check.failed} 件失敗')
    print('すべて合格')


if __name__ == '__main__':
    main()
