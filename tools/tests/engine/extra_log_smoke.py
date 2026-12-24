"""学習用ログ (MOVE_ORDER_LOG と LMR_LOG) を、ビルドしたエンジンで確かめる。

使い方: python3 tools/tests/engine/extra_log_smoke.py エンジン 評価関数のフォルダ [--depth 9]

エンジンは EXTRA_CPPFLAGS="-DMOVE_ORDER_LOG -DLMR_LOG" 付きでビルドしたもの。Python の標準ライブラリだけで動く。
"""
import argparse
import bisect
import os
from pathlib import Path
import re
import struct
import subprocess
import tempfile

POSITION = ('startpos moves 7g7f 3c3d 2g2f 8c8d 2f2e 8d8e 6i7h 4a3b 2e2d 2c2d 2h2d 8e8f 8g8f 8b8f 2d3d 2b3c '
            '7f7e 8f8b 8h3c+ 2a3c')
NODE = struct.Struct('<IHhhhHH')           # movepick_log.h の NodeHeader
MOVE = struct.Struct('<Ii18h')             # movepick_log.h の MoveRec
FILE = struct.Struct('<4I')                # lmr_log.h の FileHeader
LMR_FIELDS = ('move flags depth newDepth extension d ply rootDepth moveCount movedPt capturedPt rReduction rStart rFinal '
              'statScore mainHist contHist0 contHist1 captHist correction eval alpha beta childCutoff valueReduced '
              'valueResearch valueOracle valueFinal researchDepth result nodesReduced nodesOracle nodeStart oracleStart').split()
LMR = struct.Struct('<II7hBB9i9hH4I')     # lmr_log.h の Rec
FEATURES = 'main pawn ch0 ch1 ch2 ch3 ch4 ch5 lowply check drop promote pt torank kthem kus tfrom tto'.split()


def run(engine, eval_dir, depth, log_dir, limit=None, **env):
    """1 回だけ探索して、(最後の info のノード数, 出力) を返す"""
    settings = {'MOVE_ORDER_LOG_DIR': log_dir, 'LMR_LOG_DIR': log_dir, **env}
    before = None
    if limit is not None:
        import resource
        import signal

        def before():
            signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            resource.setrlimit(resource.RLIMIT_FSIZE, (limit, limit))
    process = subprocess.Popen([str(engine)], cwd=engine.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace',
                               env={**os.environ, **{k: str(v) for k, v in settings.items()}}, preexec_fn=before)
    lines = []

    def send(line):
        process.stdin.write(line + '\n')
        process.stdin.flush()

    def wait(prefix):
        while True:
            line = process.stdout.readline()
            if not line:
                raise SystemExit('エンジンが終了しました:\n' + '\n'.join(lines[-10:]))
            lines.append(line.rstrip())
            if line.startswith(prefix):
                return
    try:
        for name, value in (('EvalDir', eval_dir), ('BookFile', 'no_book'), ('USI_OwnBook', 'false'), ('Threads', 1), ('USI_Hash', 64)):
            send(f'setoption name {name} value {value}')
        send('isready')
        wait('readyok')
        send(f'position {POSITION}')
        send(f'go depth {depth}')
        wait('bestmove')
        send('quit')
        lines += process.stdout.read().splitlines()
        process.wait(timeout=60)
    finally:
        process.kill()
        process.stdin.close()
        process.stdout.close()
    nodes = [int(m[1]) for x in lines if (m := re.search(r' nodes (\d+)', x))]
    return (nodes[-1], next(x for x in lines if x.startswith('bestmove'))), '\n'.join(lines)


class MoveLog:
    """moveorder_*.bin のノード (ヘッダ, 手の一覧) を順に返す。読み終えると、nodes に数、rest に末尾の欠けたバイト数が入る
    (全部を一度に持つとメモリを使いすぎるので、1 ノードずつ読む)"""

    def __init__(self, log_dir):
        self.paths, self.nodes, self.rest = sorted(Path(log_dir).glob('moveorder_*.bin')), 0, 0

    def __iter__(self):
        for path in self.paths:
            left = path.stat().st_size
            with path.open('rb') as fp:
                while left >= NODE.size:
                    head = NODE.unpack(fp.read(NODE.size))
                    assert head[0] == 0x334C4F4D, f'{path}: 残り {left} バイトのところで形式が違います'
                    if left < NODE.size + head[1] * MOVE.size:
                        break
                    left -= NODE.size + head[1] * MOVE.size
                    self.nodes += 1
                    yield head, MOVE.iter_unpack(fp.read(head[1] * MOVE.size))
            self.rest += left


def read_lmr(log_dir):
    records, rest = [], 0
    for path in sorted(Path(log_dir).glob('lmr_*.bin')):
        data = path.read_bytes()
        assert FILE.unpack_from(data) == (0x31524D4C, 1, LMR.size, 0), f'{path}: ヘッダが違います'
        body = data[FILE.size:]
        rest += len(body) % LMR.size
        records += [dict(zip(LMR_FIELDS, x)) for x in LMR.iter_unpack(body[:len(body) - len(body) % LMR.size])]
    return records, rest


def quiet_score(values, ply):
    """記録した特徴量から計算した、いまの採点の式の値"""
    f = dict(zip(FEATURES, values))
    low = 8 * f['lowply']
    low = abs(low) // (1 + ply) * (1 if low >= 0 else -1)
    return (2 * f['main'] + 2 * f['pawn'] + f['ch0'] + f['ch1'] + f['ch2'] + f['ch3'] + f['ch5'] + low
            + 16384 * f['check'] + 20 * (f['tfrom'] - f['tto']))


def lmr_depth(r):
    """記録した r から計算した、削った深さ d"""
    cut = -(abs(r['rFinal']) // 1024) * (1 if r['rFinal'] >= 0 else -1)
    return max(1, r['newDepth'] + min(cut, 2 if r['ply'] < 2 * r['rootDepth'] else 0)) + (r['flags'] & 1)


def inside_oracle(records):
    """ORACLE の追加の探索の中で始まった記録の数"""
    spans = [(r['oracleStart'], r['oracleStart'] + r['nodesOracle']) for r in records if r['nodesOracle']]
    starts = sorted(r['nodeStart'] for r in records)
    return len(spans), sum(bisect.bisect_left(starts, end) - bisect.bisect_right(starts, begin) for begin, end in spans)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('engine')
    parser.add_argument('eval_dir')
    parser.add_argument('--depth', type=int, default=9)
    args = parser.parse_args()
    engine, eval_dir, failed = Path(args.engine).resolve(), Path(args.eval_dir).resolve(), 0

    def check(name, ok, detail=''):
        nonlocal failed
        failed += not ok
        print(f"{'OK' if ok else 'NG'}  {name}{'  (' + detail + ')' if detail else ''}", flush=True)

    with tempfile.TemporaryDirectory(prefix='yane-log-') as directory:
        def go(name, limit=None, **env):
            log_dir = Path(directory) / name
            log_dir.mkdir(exist_ok=True)
            return (log_dir, *run(engine, eval_dir, args.depth, log_dir, limit,
                                  **{'MOVE_ORDER_LOG_MIN_DEPTH': 1, 'MOVE_ORDER_LOG_EXPLORE': 0, 'LMR_LOG_ORACLE': 0, **env}))

        _, plain, _ = go('off', MOVE_ORDER_LOG_RATE=0, LMR_LOG_RATE=0)
        log_dir, same, _ = go('all', MOVE_ORDER_LOG_RATE=1, LMR_LOG_RATE=1)
        log, moves, wrong, bad_label = MoveLog(log_dir), 0, 0, 0
        for head, node in log:
            bad_label += not 0 <= head[2] < head[1]
            for m in node:
                moves += 1
                wrong += quiet_score(m[2:], head[4]) != m[1]
        records, rest = read_lmr(log_dir)
        if not log.nodes or not records:
            raise SystemExit('ログが書き出されていません。EXTRA_CPPFLAGS="-DMOVE_ORDER_LOG -DLMR_LOG" 付きでビルドしたエンジンを指定してください')
        check('EXPLORE=0・ORACLE=0 なら探索は変わらない', same == plain, f'{plain[0]:,} ノード')
        check('ファイルに余りがない', log.rest == rest == 0, f'並べ替え {log.nodes:,} ノード、LMR {len(records):,} 件')
        check('記録した特徴量から計算した値が、採点の値と同じ', not wrong, f'{moves:,} 手')
        check('並べ替えのログの bestMove の番号', not bad_label)
        check('LMR の深さ d が、記録した r からの計算と同じ', all(lmr_depth(r) == r['d'] for r in records))
        check('LMR の fail high の印', all((r['valueReduced'] > r['alpha']) == bool(r['result'] & 1) for r in records))

        records, _ = read_lmr(go('oracle', MOVE_ORDER_LOG_RATE=0, LMR_LOG_RATE=0.2, LMR_LOG_ORACLE=1)[0])
        count, inside = inside_oracle(records)
        check('追加の探索 (ORACLE) の中の判断は記録しない',
              count > 0 and any(r['nodeStart'] for r in records) and not inside, f'追加の探索 {count} 回、中の記録 {inside} 件')

        _, result, text = go('none', MOVE_ORDER_LOG_DIR=Path(directory) / 'no-such', LMR_LOG_DIR=Path(directory) / 'no-such',
                             MOVE_ORDER_LOG_RATE=1, LMR_LOG_RATE=1)
        check('ファイルを開けなければ、1 回ずつ知らせて探索を続ける', result == plain and text.count('cannot open the log file') == 2)
        if os.name == 'posix':
            log_dir, result, text = go('full', 100000, MOVE_ORDER_LOG_RATE=1, LMR_LOG_RATE=1)
            sum(1 for _ in MoveLog(log_dir)), read_lmr(log_dir)  # 途中のレコードがずれていれば、ここで落ちる
            check('書けなくなったら、1 回ずつ知らせて探索を続ける', result == plain and text.count('cannot write to the log file') == 2)
    if failed:
        raise SystemExit(f'{failed} 件失敗')
    print('すべて合格')


if __name__ == '__main__':
    main()
