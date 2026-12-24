"""1 手詰め判定の高速化 (mate1ply_king_zone.h) が、本家と同じ手を返すかを確かめる。

使い方: python3 tools/tests/mate/mate1ply_compare.py 本家のYaneuraOuのフォルダ [--positions 1000000] [--seed 1] [--cpu SSE42]

本家のフォルダは、パッチを当てる前のもの (パッチの土台にした版)。make と C++ コンパイラが必要 (Windows では msys2 のシェルで実行する)。
ソースを一時フォルダに写し、両方の関数を入れた試験用のプログラムをビルドして、ランダムな局面で比べる。
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[3]
NAME = 'mate/mate1ply_without_effect.cpp'


def upstream_source(folder):
    """本家の実装を、別の namespace に移したもの"""
    path = folder / 'source' / NAME
    if not path.is_file():
        raise SystemExit(f'{path} がありません')
    text = path.read_text(encoding='utf-8-sig')
    if 'king_zone' in text:
        raise SystemExit(f'{path} はパッチを当てた版です。本家のフォルダを指定してください')
    for old, new in (('#include "mate.h"', '#include "mate/mate.h"'), ('#include "../position.h"', '#include "position.h"'),
                     ('namespace Mate {', 'namespace MateUpstream {'), ('Mate::mate_1ply_imp', 'MateUpstream::mate_1ply_imp')):
        if old not in text:
            raise SystemExit(f'{path} に {old!r} がありません。このスクリプトを本家に合わせて直してください')
        text = text.replace(old, new)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('upstream', type=Path, help='パッチを当てる前の YaneuraOu のフォルダ')
    parser.add_argument('--positions', type=int, default=1000000)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--cpu', default='SSE42', help='TARGET_CPU')
    parser.add_argument('--compiler', default=shutil.which('clang++') and 'clang++' or 'g++')
    args = parser.parse_args()
    upstream = upstream_source(args.upstream)
    with tempfile.TemporaryDirectory(prefix='yane-mate1-') as directory:
        source = Path(directory) / 'source'
        shutil.copytree(ROOT / 'source', source, ignore=shutil.ignore_patterns('*.o', '*.exe', 'YaneuraOu-by-*'))
        (source / 'mate1ply_upstream.inc').write_text(upstream, encoding='utf-8')
        shutil.copy(Path(__file__).with_suffix('.cpp'), source / 'main.cpp')
        binary = Path(directory) / 'mate1ply_compare.exe'
        make = subprocess.run(['make', f'-j{os.cpu_count() or 1}', 'normal', 'YANEURAOU_EDITION=YANEURAOU_ENGINE_MATERIAL',
                               f'TARGET_CPU={args.cpu}', f'COMPILER={args.compiler}', 'LTOFLAGS=', 'OBJDIR=../obj',
                               'TARGET=../mate1ply_compare.exe'], cwd=source,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding='utf-8', errors='replace')
        if make.returncode:
            raise SystemExit(make.stdout[-4000:] + '\nビルドできませんでした')
        raise SystemExit(subprocess.run([str(binary), str(args.positions), str(args.seed)]).returncode)


if __name__ == '__main__':
    main()
