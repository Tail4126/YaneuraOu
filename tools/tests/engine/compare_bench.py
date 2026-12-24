"""いくつかのエンジンが、同じ評価関数・同じ深さで、同じ探索をするかを確かめる。

使い方: python3 tools/tests/engine/compare_bench.py 基準のエンジン 比べるエンジン [エンジン ...] --eval-dir 評価関数のフォルダ [--depth 10]
  例 (Windows): python tools\\tests\\engine\\compare_bench.py 本家.exe パッチ.exe 採点の確認.exe --eval-dir D:\\eval

このパッチの高速化は、探索の結果を変えない。そのため、本家をビルドしたものと、どの局面でもノード数・評価値・最善手が
すべて同じになる。1 つでも違えば「違う」と表示して、終了コード 1 で終わる。

比べるエンジンに、EXTRA_CPPFLAGS=-DQUIET_SCORE_CHECK でビルドしたものも渡すと、静かな手の採点が本家の式と同じかも調べる
(違えば、そのエンジンが局面と手を表示して終了する)。本家が movepick.cpp の式や係数を変えたときに気づくためのもの。

速さ (NPS) は目安。揺れが大きいので、比べるときは --repeat を増やして、最大値を見る。
"""
import argparse
from pathlib import Path
import re
import subprocess

POSITIONS = [  # 序盤から終盤まで (王手のかかっていない局面)
    'startpos',
    'sfen lnsgkg1nl/1r3s1b1/ppppp2pp/5pp2/9/7P1/PPPPPPP1P/1B1G3RL/LNS1KGSN1 b - 7',
    'sfen 1nsgk1snl/l3r1gb1/1ppp1p1pp/p3p1p2/7P1/2P6/PP1PPPP1P/1BG4R1/LNSK1GSNL b - 13',
    'sfen lns1k1snl/1r2g1gb1/p1pp3p1/1p2ppp1p/9/P1P3P2/1P1PPPSPP/1BSG4R/LN2KG1NL w - 16',
    'sfen lns4nl/1r1g1gks1/1pppppbpp/P5p2/7P1/2P5P/1P1PPPP2/1BG2KSRL/LNS2G1N1 w P 22',
    'sfen lns2k1nl/2rg2gs1/pp1pp3p/2p3pR1/3P1p3/2P5P/PPN1PPP2/2GS2S2/L2K1G1NL b BPbp 29',
    'sfen ln1gk1snl/1r1s3b1/p3pp1g1/3p2ppp/2R4P1/P3PPP2/1PPP1SN1P/1BG1KG3/LNS5L b Pp 37',
    'sfen 1n1g2k1l/l4gs2/p1p1ppnpp/6p2/3s5/1rP1P1P1P/PP3PS2/2GS2KR1/LN3G1NL w B2Pb2p 42',
    'sfen ln3ks1l/2sg2g2/pp2pbnPp/5bp2/2G2p3/4R3P/PPN1PPP2/3S2S2/L2K1G1NL w R3P2p 52',
    'sfen 3g2k1l/l4gs2/p3ppnpp/2P3p2/1r1n1b3/1P2P+BP1P/P4PS2/1+s1S2KR1/LNG2G1NL w 5p 58',
    'sfen l4ksnl/4gg3/p1n2p1p1/2ppp3p/6bN1/P1PPS1pPP/NP2PS3/1BGKG4/L7+s b R2Prlp 69',
    'sfen l1S1sk2l/1R5p1/n1p1pg2p/3p5/Pp1P1n3/2b5P/2KsPPP2/L5S1L/1N3G1N1 b B5Pr2gp 77',
    'sfen l1kg3+P1/2s6/p1s1pK2p/2Np5/1P1n2Pp1/4P1+r2/P1+pP1P2P/4G4/L1SG3NL b RBGS4Pbnl 81',
    'sfen ln6l/1r2g1ks1/2p1ppn1p/p4g3/9/3s1S1RP/PPP1PP3/2K3G2/LN5NL b 2BS6Pgp 87',
    'sfen ln1g2snl/2s1k1gb1/3pppppp/prp6/1p4P2/2PB5/PP1PPP1PP/2GS2S1R/LN2KG1NL w - 94',
    'sfen 5nB1l/l2k2sS1/p3gpsp1/2R5N/9/2b1P1P1p/P3pP3/5SK2/L4G1NL w 2GPrn8p 110',
    'sfen ln1k1+P2l/3g5/pps1p3p/6p1n/7n1/2b1SPPPP/PP2g1S2/6GK1/L1+r+r2SNL b BGP5p 117',
]


def run(path, options, depth):
    """各局面の (ノード数, 評価値, 最善手) と、合計の NPS を返す。途中で終わったら SystemExit"""
    engine = subprocess.Popen([str(path)], cwd=path.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace', bufsize=1)
    log = []

    def send(line):
        engine.stdin.write(line + '\n')
        engine.stdin.flush()

    def wait(prefix):
        first = len(log)
        while True:
            line = engine.stdout.readline()
            if not line:
                raise SystemExit(f'{path}: エンジンが途中で終了しました\n' + '\n'.join(log[-6:]))
            log.append(line.rstrip())
            if line.startswith(prefix):
                return log[first:]

    try:
        for name, value in options:
            send(f'setoption name {name} value {value}')
        send('isready')
        wait('readyok')
        results, nodes, msec = [], 0, 0
        for position in POSITIONS:
            send('usinewgame')  # 置換表などを空にして、局面ごとに独立にする
            send('isready')
            wait('readyok')
            send(f'position {position}')
            send(f'go depth {depth}')
            lines = wait('bestmove')
            last = next((x for x in reversed(lines) if x.startswith('info depth') and ' nodes ' in x), '')
            value = {k: m[1] if (m := re.search(rf' {k} (\S+(?: -?\d+)?)', last)) else None for k in ('nodes', 'score', 'time')}
            count = int(value['nodes'].split()[0]) if value['nodes'] else 0
            results.append((count, value['score'], lines[-1].split()[1]))
            nodes += count
            msec += int(value['time'].split()[0]) if value['time'] else 0
        send('quit')
        engine.wait(timeout=30)
        return results, nodes * 1000 // max(msec, 1)
    finally:
        engine.kill()
        engine.stdin.close()
        engine.stdout.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('engines', nargs='+', help='1 つ目が基準')
    parser.add_argument('--eval-dir', required=True)
    parser.add_argument('--depth', type=int, default=10)
    parser.add_argument('--repeat', type=int, default=1, help='速さを測る回数')
    parser.add_argument('--option', action='append', default=[], metavar='NAME=VALUE', help='全エンジンに送る setoption (FV_SCALE=24 など)')
    args = parser.parse_args()
    if len(args.engines) < 2:
        parser.error('エンジンを 2 つ以上指定してください')
    options = [('EvalDir', Path(args.eval_dir).resolve()), ('BookFile', 'no_book'), ('USI_OwnBook', 'false'),
               ('Threads', 1), ('USI_Hash', 64)] + [tuple(x.split('=', 1)) for x in args.option]
    paths = [Path(x).resolve() for x in args.engines]
    for path in paths:
        if not path.is_file():
            parser.error(f'{path} がありません')
    base, speeds, different = None, {path: [] for path in paths}, 0
    for _ in range(args.repeat):
        for path in paths:
            results, nps = run(path, options, args.depth)
            speeds[path].append(nps)
            if base is None:
                base = results
            wrong = [i for i, (a, b) in enumerate(zip(base, results)) if a != b]
            different += bool(wrong)
            print(f"{'違う' if wrong else '同じ'}  {sum(x[0] for x in results):>12,} ノード  {nps:>10,} NPS  {path}", flush=True)
            for i in wrong[:5]:
                print(f'      {POSITIONS[i]}\n        基準 {base[i]}\n        これ {results[i]}')
    if args.repeat > 1:
        for path in paths:
            print(f'NPS の最大 {max(speeds[path]):>10,}  基準との比 {max(speeds[path]) / max(speeds[paths[0]]):.3f}  {path}')
    if different:
        raise SystemExit(1)
    print(f'{len(POSITIONS)} 局面とも、ノード数・評価値・最善手がすべて同じ')


if __name__ == '__main__':
    main()
