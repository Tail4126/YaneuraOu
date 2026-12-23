# やねうら王 探索木の局面の収集のパッチ (`SearchTreeSampleMode`)

本家 10.00beta の `ENABLE_SEARCH_TREE_SAMPLING` (探索中に評価した局面を PSV に書き出す) に、書き出す局面の選び方を加えるパッチです。
本家のやねうら王 master (2026-12-23 時点、10.00beta、6a8dc2b) 用です。
(6a8dc2b への移植の記録は、`YaneuraOu-masterX-l1x` の `L1X_README.md` の「最新版への移植 (2026-12-23、6a8dc2b)」の節にあります)

## 当て方

次の順に、本家の YaneuraOu-master に中身を上書きします (順番が大事です)。

1. `YaneuraOu-masterX-l1x`
2. `YaneuraOu-masterX-SearchTreeSample` (この zip)
3. `YaneuraOu-masterX-extra` (追加パッチも使うとき)

- このパッチのファイルは本家のファイルにこのパッチの変更だけを入れたものなので、`-l1x` なしで本家に直接当てることもできます。
- `-extra` の `yaneuraou-search.cpp` は、このパッチの変更も入った版です。`-extra` を当てるときは、必ずこのパッチのあとに当ててください。
- ビルドは `EXTRA_CPPFLAGS=-DENABLE_SEARCH_TREE_SAMPLING` を付けたときだけ、このパッチの部分が有効になります
  (付けないビルドは、本家と同じものになります)。

## 中身

| ファイル | 内容 |
|---|---|
| `source/engine/yaneuraou-engine/yaneuraou-search.cpp` | 書き出す局面の選び方 `SearchTreeSampleMode=DepthLeaf` と、候補の絞り込みと選び方 (下の節)。 |
| `source/engine/yaneuraou-engine/yaneuraou-engine.cpp` | USI オプション `SearchTreeSampleMode`、`SearchTreeSamplePerSearch`、`SearchTreeSampleMaxStatic`、`SearchTreeSampleQuiet`、`SearchTreeSampleWeight`、`SearchTreeSampleBalanceScale`、`SearchTreeSampleRoot` (`ENABLE_SEARCH_TREE_SAMPLING` 付きのビルドだけ)。 |

## 説明

本家の `ENABLE_SEARCH_TREE_SAMPLING` は、評価関数を呼んだ局面 (静止探索を含む) を、それぞれ確率 `SearchTreeSampleRate` で PSV に書き出します。
これに、書き出す局面の選び方を加えました (`EXTRA_CPPFLAGS=-DENABLE_SEARCH_TREE_SAMPLING` でビルドしたときだけ)。

| USI オプション | 既定 | 内容 |
|---|---|---|
| `SearchTreeSampleMode` | `Random` | `Random`: 本家と同じ。<br>`DepthLeaf`: `go depth N` の探索の最後の反復 (rootDepth = N) で、root から N 手目 (`ss->ply == N`) に来た局面を候補にし、1 回の探索につき `SearchTreeSamplePerSearch` 局面まで無作為に選んで書き出します。 |
| `SearchTreeSamplePerSearch` | `1` | `DepthLeaf` で 1 回の探索から書き出す局面の数の上限。`0` なら候補をすべて書き出します。 |
| `SearchTreeSampleMaxStatic` | `0` | `DepthLeaf` で、静的評価値の絶対値がこの値を超える局面を候補にしません (`0` なら制限なし)。`psv_rescore.py --max-static` と同じ値にすると、あとで捨てられる局面を選ばずに済みます。 |
| `SearchTreeSampleQuiet` | `false` | `DepthLeaf` で、手番側に得をする駒取り (SEE が 0 より大きい、合法な駒を取る手) がある局面を候補にしません。駒の取り合いの途中の局面が減ります。 |
| `SearchTreeSampleWeight` | `Uniform` | `DepthLeaf` で候補から選ぶときの重み。`Uniform`: 一様。`Balanced`: 勝率 p = sigmoid(静的評価値 / `SearchTreeSampleBalanceScale`) として p(1 − p) に比例 (互角に近い局面ほど選ばれやすい)。 |
| `SearchTreeSampleBalanceScale` | `600` | `Balanced` の勝率の換算の S (静的評価値と同じ内部単位)。評価関数の実際の S (psv_fit_scale で測った値) にします。 |
| `SearchTreeSampleRoot` | `All` | `DepthLeaf` で、どの root の手の先の局面を候補にするか。`All`: すべて。`BestMove`: その探索で bestmove にした手の先の局面だけ (2026-12-23 に追加。下の節)。 |

- `DepthLeaf` では、`SearchTreeSampleRate` は「その探索で書き出すかどうか」の確率です (`1` なら毎回)。
- 候補は、探索がその局面の静的評価値を求めたところで見ます (通常探索の Step 5 と、残り深さが尽きて `qsearch()` に入った局面の `qsearch()` の Step 4)。
  評価値は探索が求めた値 (補正前の静的評価値) をそのまま使うので、評価関数を余分に呼びません。探索の結果もノード数も変わりません。
- 候補にしないもの: 王手の局面 (`Random` も評価関数を呼ばないので書き出しません)、singular extension の検証探索、
  置換表で打ち切った局面と、静止探索で 1 手詰めを見つけた局面 (静的評価値を求めないため)、
  `qsearch()` の中の駒の取り合いで N 手目に来た局面 (静止探索の木の局面)。
- 同じ探索の中で同じ局面 (aspiration window の再探索などで何度も来る) は、初めの 1 回だけを候補にします。
  12-12 の版は「選んだ局面との重複」しか見ていなかったので、何度も来た局面がわずかに選ばれやすくなっていました (直しました)。
- 選び方は、重み付きの reservoir sampling (Efraimidis-Spirakis の A-Res) です。候補ごとに一様乱数 u (0 < u ≤ 1) から key = log(u) / w を作り、
  key の大きい上限個を残します (key の小さいものが先頭の heap で持つので、上限が大きくても 1 候補あたり O(log 上限))。重みがどれも同じなら一様な選び方と同じです。`Balanced` の重みの指数は ±50 に収め、重みの下限は 1e-30 です (`-ffast-math` でも無限大を作らないため)。
- 候補の絞り込みの順は、重複 → `SearchTreeSampleMaxStatic` → `SearchTreeSampleQuiet` (駒を取る手の生成と SEE) です。軽い判定から行います。
- LMR などで深さを削られた枝は N 手目より前に静止探索に入るので、候補はおもに削られなかった手順 (並べ替えの上位の手や PV の近く) の局面になります。
- メインスレッドの探索だけが対象です (`Threads` が 2 以上でも、1 回の探索から書き出すのは上限まで)。
- `depth` を指定しない `go` (`nodes`、時間) では何も書き出しません (初めの 1 回だけ `info string SearchTreeSampleMode DepthLeaf needs go depth` を出します)。
- 書き出しは探索の終わり (bestmove の後) にまとめて行います。

確かめたこと (CYF の Sirius 版と、普段使う l1x 版、SANDYBRIDGE と AVX2):

- `go depth 8` で、収集なしと `DepthLeaf` (絞り込み・選び方のどの組み合わせでも) の bestmove とノード数がすべて同じでした。
  l1x 版は SANDYBRIDGE と AVX2 で、書き出した局面も 1 バイトも違いませんでした。
- 書き出した局面: gamePly が root の手数 + N、王手の局面なし、同じ探索の中での重複なし。評価値はやねうら王の `eval` コマンドの値 (内部単位) と一致しました。
- 候補 (上限 0 で全部書き出したもの) は、12-12 の版の候補の 92% で、すべて 12-12 の版の候補に含まれていました (減ったのは置換表で打ち切った局面)。
- `SearchTreeSampleMaxStatic=3000` の候補は、全部の候補から |静的評価値| > 3000 を除いたものと一致しました。
  `SearchTreeSampleQuiet` で除いた局面には、すべて駒を取る手がありました。
- 選ばれる確率: 候補 26 個の局面を 1,500 回探索し、上限 1 で選んだ回数が、`Uniform` では一様、`Balanced` (S = 300) では p(1 − p) に比例した確率と合いました
  (カイ二乗値 33.7 と 34.0、自由度 25)。
- `SearchTreeSampleRate=0.5` では約半分の探索だけが書き出し、`Threads 2` でも上限を超えず、`go nodes` では何も書き出しませんでした。

Sirius 版で自己対局 40 局 (対局 depth 5、解析 depth 8、別解あり。解析の探索 6,589 回)、上限 1 で比べた結果です。

| 設定 | 解析の探索 1 回あたり | \|静的評価値\| の中央値 | ≤ 500 | > 2000 | > 3000 (あとで捨てる) |
|---|---:|---:|---:|---:|---:|
| 一様・絞り込みなし | 0.94 | 1,195 | 30% | 36.9% | 24.7% |
| MaxStatic 3000 | 0.80 | 877 | 35% | 22.8% | 0% |
| MaxStatic 3000 + Quiet | 0.51 | 567 | 46% | 14.7% | 0% |
| MaxStatic 3000 + Quiet + Balanced (S = 499) | 0.51 | 431 | 55% | 8.7% | 0% |
| Balanced (S = 499) だけ | 0.94 | 780 | 39% | 26.6% | 16.8% |

- 捨てずに使える局面は、一様のとき 0.71 局面 (0.94 × 75%) / 探索、MaxStatic 3000 のとき 0.80 局面 / 探索です。
- Quiet を付けると、8 手先に落ち着いた局面が 1 つもない探索が多く、局面の数は 3 分の 2 ほどになります。
- 解析にかかった時間は、どの設定でもほぼ同じでした (20.1〜20.9 秒)。

## `SearchTreeSampleRoot BestMove` (2026-12-23)

`DepthLeaf` で、**その探索で bestmove にした root の手の先**にある N 手目の局面だけから選びます
(悪い手を指したあとの局面を減らし、最善の読み筋のまわりの局面を集めるため)。

- 最後の反復の途中で最善手が変わることもあるので、候補は **root の手ごとに別々に**選んでおき
  (`SearchTreeSamplePerSearch`・絞り込み・重みは手ごとに同じように効きます)、bestmove を出す直前に決まった手のものだけを書き出します。
  候補を 1 つにまとめて選んでから bestmove の手のものだけ残す方法だと、選んだ局面が別の手の先にあって 1 つも書き出せないことが多いためです。
- 同じ局面は、同じ root の手の先では初めの 1 回だけを候補にします。別の root の手からも来る局面 (手順前後) は、それぞれの手の候補になります
  (`All` では、初めに来た手の候補としてだけ数えます)。
- root の手は、探索のスタックの root の段の `currentMove` (その局面に来る途中で root で指した手) です。
  `Threads` が 2 以上で bestmove を別のスレッドの結果から決めたときも、その手を使います (候補はメインスレッドの探索のもの)。
- 宣言勝ち・root で詰みを見つけたなど、探索をしないで bestmove を決めたときは何も書き出しません。
- 書き出す局面が減るのは、bestmove の手の先の候補が少ない探索です (下の例では 1 回あたり 0〜400 局面ほど)。
  `SearchTreeSamplePerSearch 1` なら、ほとんどの探索で 1 局面を書き出せます (下の試験では 18 回すべて)。

確かめたこと (l1x 版、SANDYBRIDGE、`Threads 1`):

- `All` と `BestMove` で、bestmove とノード数が同じでした (探索は変わりません)。
- 試験用に書き出すレコードの move に root の手を入れたビルドで、6 局面 × depth 3 / 6、上限 0 (候補を全部) で比べました。
  - `All` の候補はすべて、入れた root の手から残り N − 1 手 (null move を含む) で届く局面でした (depth 3 で全部を確かめました)。
  - `BestMove` で書き出した局面はすべて bestmove の手の先のもので (成る手の bestmove も含む)、`All` の候補のうち bestmove の手の先のものをすべて含み、
    それより多い分 (例: 438 と 433、54 と 40) は、`All` では別の root の手の候補として数えられていた手順前後の局面でした。
- 上限 1・`SearchTreeSampleMaxStatic 3000`・`Quiet`・`Balanced` の組み合わせで depth 8 の探索 18 回: すべて 1 局面ずつ、bestmove の手の先の局面を書き出しました。
- bench のノード数 (l1x 版、`ENABLE_SEARCH_TREE_SAMPLING` 付き) は 697,303 で前回と同じです。

## パッチを分けたこと (2026-12-14)

`YaneuraOu-masterX-extra` から、探索木の局面の収集の部分を分けました。分けるときに、コードの見直しで次の 3 点を直しました (探索の結果と、書き出す局面の集合は変わりません)。

- `qsearch()` の候補の判定に使う局面の key (search() から qsearch() に入った局面の key) を、探索を始めるときに消すようにしました。
  前の探索の key が残っていると、同じ局面が qsearch() の中の駒の取り合いで来たときに候補にしてしまうことがありました
  (同じ局面なので実害はほとんどありません)。
- 上限個を残す処理を heap にしました (前は毎回、残している候補を全部見ていました)。上限を大きくしたときに遅くならないようにするためです。
  書き出す局面の集合は同じで、ファイルの中の順番だけが変わることがあります。
- 使っていない関数 (`leaf_ply()`) と変数を消しました。

確かめたこと (本家 a76b9f2、CYF の Sirius 版・普段使う l1x 版・`_k3k3` 版、SANDYBRIDGE と AVX2):

- `-l1x` → `-SearchTreeSample` → `-extra` の順に当てたものが、分ける前のパッチと 1 バイトも違いませんでした (README を除く)。
- `-l1x` → `-SearchTreeSample` だけでもビルドでき (警告なし)、bench のノード数は本家と同じでした (l1x 版 523,226、Sirius 286,704)。
  本家にこのパッチだけを当てた `_k3k3` 版も、本家と同じ 3,262,869 でした。
- `-l1x` → `-SearchTreeSample` だけのビルドと、3 つを当てたビルドで、`DepthLeaf` の全候補 (上限 0) と絞り込み (MaxStatic 3000 + Quiet) で書き出したファイルが
  1 バイトも違いませんでした。
- 選ばれる確率: 候補 26 個の局面を探索し、上限 1 では `Uniform` (1,500 回、カイ二乗値 21.6、自由度 25) と
  `Balanced` (1,500 回、カイ二乗値 17.8) が理論どおりでした。上限 3 の `Balanced` (1,200 回) でも、各局面が選ばれる割合が
  A-Res の理論値 (20 万回の数値実験) と合いました (カイ二乗値 28.0、26 区分)。
- SANDYBRIDGE のビルドに AVX2 などの命令はなく、SANDYBRIDGE と AVX2 で bench のノード数が同じでした。
