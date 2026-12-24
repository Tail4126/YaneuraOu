# やねうら王 追加パッチ (l1x 以外)

やねうら王パッチのうち、l1x (`_l1decl` などの fc_0 に足す入力) 以外の部分です。
本家のやねうら王 master (2026-12-25 時点、10.00beta、78a977e) に `YaneuraOu-masterX-l1x` と `YaneuraOu-masterX-SearchTreeSample` を当てたものの上に、
追加で上書きして使います。
変更の履歴、本家の新しい版への移植の記録、計測の記録は `EXTRA_CHANGELOG.md` にあります。

## 当て方

次の順に、本家の YaneuraOu-master に中身を上書きします (順番が大事です)。

1. `YaneuraOu-masterX-l1x`
2. `YaneuraOu-masterX-SearchTreeSample`
3. `YaneuraOu-masterX-extra` (この zip)

- `-SearchTreeSample` は、`source/engine/yaneuraou-engine/tree_leaf_sampler.h` がある版 (2026-12-24 に整理したもの) と組み合わせます。
  それより前の版とはビルドできません (このファイルがないというコンパイルエラーになります)。
- `-l1x` は、`source/nnue/nnue_l1x.h` がある版 (2026-12-24 に整理したもの) と組み合わせます。
- `source/nnue/architectures/sfnn_network.h` と `source/nnue/network.cpp` は、l1x とこの追加パッチの両方の変更が入った版です。
  `source/engine/yaneuraou-engine/yaneuraou-search.cpp` は、`-SearchTreeSample` とこの追加パッチの両方の変更が入った版です。
  そのため、`-l1x` と `-SearchTreeSample` を当てずにこの zip だけを当てることはできません。
- l1x の説明は `YaneuraOu-masterX-l1x` の `L1X_README.md` に、探索木の局面の収集の説明は
  `YaneuraOu-masterX-SearchTreeSample` の `SEARCH_TREE_SAMPLE_README.md` にあります。

## 中身

探索結果 (評価値と指し手) は、どれも本家と同じです。速くするか、ログを取るためのものです。
高速化の本体は新しいファイルに置き、本家のファイルに足すのは呼び出しだけにしています。

新しいファイル:

| ファイル | 内容 |
|---|---|
| `source/nnue/layers/sparse_input_sse.h` | AVX2 のない x86 で、NNUE の第 1 層 (SFNN の fc_0) を速くします。2 バイト / 4 バイトの chunk 方式。従来 NNUE と SFNN で共通です。 |
| `source/nnue/sfnn_sse.h` | AVX2 のない x86 で、SFNN の FT の出力 (EWM) と fc_0 の非ゼロの列挙を 1 つのループにまとめます。 |
| `source/nnue/cyf_sse.h` | `NNUE_CYF` (Sirius 由来の評価関数) の高速化。AVX2 のない x86 の、FT の出力と玉のキャッシュの比較 (本家は scalar)。<br>何手か前から差分計算するとき、打ち消し合う駒の行を読む前に取り除きます (どの CPU でも)。 |
| `source/movepick_lazy.h` | Lazy quiet sort。静かな手 (駒を取らない手) を、必要になった分だけ並べ替えます。 |
| `source/movepick_quiets.h` | 静かな手の点数の計算を 2 つのループに分けて速くします。`MOVE_ORDER_LOG` の記録もここです。 |
| `source/mate/mate1ply_king_zone.h` | 1 手詰めの判定で、敵玉の周りの利きを最初にまとめて調べます。 |
| `source/movepick_log.h` | `MOVE_ORDER_LOG` (指し手の順の学習用ログ) の形式と設定。 |
| `source/lmr_log.h` | `LMR_LOG` (LMR の判断のログ) の形式と設定、記録。 |
| `source/log_writer.h` | 上の 2 つのログで共通の、抽選とファイルへの書き出し。 |
| `tools/tests/` の下の 8 ファイル | 試験 (下の節)。 |

本家のファイルへの変更:

| ファイル | 内容 |
|---|---|
| `source/Makefile` | `TARGET_CPU=SANDYBRIDGE` (Sandy Bridge / Ivy Bridge 向け。AVX2・BMI2 なし) を追加し、既定にしました。<br>従来 NNUE の Finny Tables (`NNUE_FINNY=ON`) と、SFNN の差分計算の高速化 (`SFNN_FAST_UPDATE=ON`)。<br>clang++ では Full LTO (`LTOFLAGS=` で無効にできます)。`STRIP=OFF` (シンボルを残す)、`make objclean`。 |
| `source/attacks.h` | AVX2 のない CPU で、角の利きを 128bit × 2 の XMM レジスタだけで計算します。 |
| `source/eval/material/evaluate_material.cpp` | 駒得 Lv9 の `compute_eval()` を、添字の計算と表引きの 2 段に分けて速くしました。 |
| `source/engine/yaneuraou-engine/yaneuraou-search.cpp` | 従来 NNUE で、子局面に進む前に、この局面の accumulator を差分計算で確定させます (子局面の全計算を減らします)。<br>`MOVE_ORDER_LOG` と `LMR_LOG` の呼び出し。<br>(`-SearchTreeSample` の変更も入った版です) |
| `source/movepick.cpp`、`source/movepick.h`<br>`source/mate/mate1ply_without_effect.cpp`<br>`source/nnue/layers/affine_transform_sparse_input.h`<br>`source/nnue/nnue_feature_transformer.h`<br>`source/nnue/cyf_feature_transformer.h`<br>`source/nnue/architectures/sfnn_network.h`<br>`source/nnue/network.cpp` | 上の新しいファイルの呼び出し。<br>(`sfnn_network.h` と `network.cpp` は、`-l1x` の変更も入った版です) |

### 比べるためのビルドの指定

`EXTRA_CPPFLAGS` に付けると、高速化の一部を使わない版などを作れます。どれも探索の結果は変わりません。

| 指定 | 内容 |
|---|---|
| `-DNNUE_NO_FC0_TWO_BYTE` | `sparse_input_sse.h` と `sfnn_sse.h` を使わない (従来 NNUE も。2026-12-24 より前は SFNN だけでした) |
| `-DNNUE_SPARSE_INPUT_GROUP_SIZE=G` | 第 1 層でまとめる chunk の数 G (1〜8) を固定する (SFNN も。2026-12-24 より前は従来 NNUE だけでした) |
| `-DNNUE_CYF_NO_SSE` | CYF の FT の出力と玉のキャッシュの比較を、本家と同じ scalar にする |
| `-DQUIET_SCORE_CHECK` | 静かな手の点数を、本家の式と `movepick_quiets.h` の両方で計算して、違えばその局面と手を表示して終了する (対局には使いません) |

### 指し手の順のログ: `MOVE_ORDER_LOG`

- `EXTRA_CPPFLAGS=-DMOVE_ORDER_LOG` でビルドしたときだけ有効です。スクリプト集 (`ShogiScripts` の `OrderTools`) の `gen_logs.py`・`fit_move_order.py` などで使います。設定は `movepick_log.h` の先頭にあります。
- `MOVE_ORDER_LOG_EXPLORE=0` のときは、探索結果が通常のビルドと同じになります (既定は `1` で、記録するノードの手の順をランダムにします)。
- ログの形式は v3 ("MOL3"、1 手 44 バイト) です。本家 10.00beta (79fe676) で静かな手の点数に入った「価値の低い敵駒の利き」の項に合わせて、
  `threat_from` / `threat_to` を記録します。スクリプト集の `fit_move_order.py`・`analyze_lgbm.py`・`train_move_mlp.py` は v3 に合わせてあります。
- 学習した係数を使うときは、`movepick_quiets.h` の `score_quiets()` の pass 1 / pass 2 を置き換えます (2026-12-24 より前は `movepick.cpp` でした)。
- 本家の `ENABLE_SEARCH_TREE_SAMPLING` や `LMR_LOG` と一緒に付けることもできます
  (`EXTRA_CPPFLAGS="-DENABLE_SEARCH_TREE_SAMPLING -DMOVE_ORDER_LOG"`)。

どちらのログも、ファイルを開けないときや、ディスクが一杯などで書けなくなったときは、`info string Error! : cannot write to the log file ...` のように
スレッドごとに 1 回だけ表示して、そのスレッドの記録をやめます (探索は続けます)。

## LMR の判断のログ: `LMR_LOG` (2026-12-13)

`EXTRA_CPPFLAGS=-DLMR_LOG` でビルドしたときだけ有効です。通常探索の Step 18 で深さを削って探索する指し手
(`depth >= 2 && moveCount > 1`) のうち、抽選で選ばれた判断について、削減量を決める特徴量と結果を
スレッドごとのファイル `lmr_<時刻>_<pid>_<番号>.bin` に書き出します。解析はスクリプト集の `analyze_lmr.py` (LightGBM) です。

| 環境変数 | 既定 | 内容 |
|---|---|---|
| `LMR_LOG_DIR` | `.` | 出力先 |
| `LMR_LOG_RATE` | `0.01` | 判断を記録する確率 |
| `LMR_LOG_MIN_DEPTH` | `2` | これ未満の depth のノードの判断は記録しない |
| `LMR_LOG_ORACLE` | `0` | `1` なら、記録する判断で「削らずに (`newDepth` で) 探索したら fail high したか」も調べる |

- 記録するもの: 指し手、ノードの種類 (PV / cut / all、ttPv)、improving、置換表 (手があるか、この手か、駒取りか、値 > alpha、深さ >= depth)、
  駒取り・王手・駒打ち・成り、depth・newDepth・延長・ply・rootDepth・moveCount、動かす駒と取る駒、
  `reduction()` の値、Step 18 の前と後の r、削った深さ d、statScore とその材料 (mainHistory・continuationHistory 2 つ、または captureHistory)、
  correctionValue、eval・alpha・beta、子の cutoffCnt。
  結果: 削った探索の値と fail high、深さを戻した探索の深さと値、ORACLE の値、この手の最終的な値、探索が止められたか、ノード数。
- 削った探索が fail low した手は、ふつうは深さを戻して探索しないので、「削ったせいで良い手を見逃したか」は `ORACLE=1` でないとわかりません。
  `ORACLE=1` は、記録する判断で削らない探索を追加で行います (探索には使わず、値を記録するだけ)。
  深さを戻して `newDepth` 以上で探索し直したときや、延長して削らなかったときは、その結果を使うので追加の探索はしません。
- `ORACLE=0` なら、探索の結果は通常のビルドと同じです (抽選と書き出しをするだけ)。`ORACLE=1` は追加の探索で置換表や history が変わるので、
  探索の結果 (指し手・ノード数) が変わります。ノード数の増え方は局面で大きく違います (100 局面・深さ 10 の合計では、記録する確率 2% でほぼ同じ、5% で 1.06 倍、
  10% で 1.36 倍。局面によっては数倍になります)。
- `ORACLE=1` の追加の探索の中で起きた判断は記録しません (`MOVE_ORDER_LOG` を一緒に付けたときの、指し手の並べ替えの記録も同じ)。
  **2026-12-24 に整理する前の版では、それも記録していました** (記録する確率 2% で全体の約 4%、10% で約 21%。cut ノードに偏っていました)。
  印がなく、あとから取り除けないので、前の版の `ORACLE=1` で取ったログは取り直してください。`ORACLE=0` のログはそのまま使えます。
- ファイルの形式: 先頭 16 bytes (magic "LMR1"、版 1、レコードの大きさ 96) のあと、96 bytes のレコードが並びます (`lmr_log.h` の `Rec`)。
  2026-12-24 から、予約欄だったところに、判断の時点と ORACLE の探索を始めた時点のノード数を入れています (版は 1 のまま。`analyze_lmr.py` はそのまま使えます)。

ログの取り方 (スクリプト集の `gen_logs.py`。`--positions` に `yo_selfplay_psv.py` の棋譜 `.jsonl` をそのまま渡せます):

```bat
gen_logs --engine YaneuraOu_lmr.exe --positions teacher.jsonl --max-lines 200 --mode replay --start-ply 16 --step 2 ^
  --go "depth 12" --option EvalDir=eval --option FV_SCALE=24 --option Threads=1 --option BookFile=no_book ^
  --log-dir lmr_logs --lmr-rate 0.02 --lmr-oracle 1
analyze_lmr lmr_logs --out-dir lmr_result
```

## 試験

| 試験 | 内容 |
|---|---|
| `tools/tests/engine/compare_bench.py` | 本家をビルドしたものとノード数・評価値・最善手が同じかを、17 局面で比べます。NPS も表示します。 |
| `tools/tests/mate/mate1ply_compare.py` | 1 手詰めの判定が本家と同じ手を返すかを、ランダムな局面 (既定 100 万) で比べます。 |
| `tools/tests/engine/extra_log_smoke.py` | 2 つのログの中身と、書き込めないときの動作を調べます。 |
| `tools/tests/engine/test_movepick_lazy.py`<br>`tools/tests/nnue/test_sparse_input_sse.py` | 並べ替えと、第 1 層の計算。本家の単体試験と一緒に動きます。 |

```
python3 tools/tests/engine/compare_bench.py 本家のエンジン このパッチのエンジン 採点の確認のエンジン --eval-dir 評価関数のフォルダ
python3 tools/tests/mate/mate1ply_compare.py パッチを当てる前のYaneuraOuのフォルダ
python3 tools/tests/engine/extra_log_smoke.py ログ付きのエンジン 評価関数のフォルダ
python3 -m unittest discover -s tools/tests -p 'test_*.py'
```

- 「採点の確認のエンジン」は `EXTRA_CPPFLAGS=-DQUIET_SCORE_CHECK`、「ログ付きのエンジン」は `EXTRA_CPPFLAGS="-DMOVE_ORDER_LOG -DLMR_LOG"` でビルドしたものです。
- **本家の新しい版に移植したら、`compare_bench.py` に採点の確認のエンジンも渡してください。** 本家が `movepick.cpp` の静かな手の式や係数だけを変えると、
  衝突なしでマージできて、`movepick_quiets.h` が古いままになります。このエンジンなら、違いが 1 手でもあれば止まります。
- `mate1ply_compare.py` は `make` と C++ コンパイラを使うので、Windows では msys2 のシェルで実行します。

## 探索木の局面の収集: `SearchTreeSampleMode` (2026-12-14 に別のパッチに分けました)

`SearchTreeSampleMode=DepthLeaf` などの説明は、`YaneuraOu-masterX-SearchTreeSample` の `SEARCH_TREE_SAMPLE_README.md` にあります。
この追加パッチの `yaneuraou-search.cpp` は、`-SearchTreeSample` の変更も入った版です (ファイルを丸ごと上書きするパッチのため)。
