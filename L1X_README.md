# fc_0 に足す入力 `_l1decl` / `_l1kingpos` / `_l1hand` / `_l1progressN` / `_l1pawnfile` / `_l1pawnrank` と、`_l1neg`

SFNN の fc_0 (L1) に、FT の出力とは別に 0/1 の入力を足します。

あわせて、fc_0 の出力の活性化に負の側を足す `_l1neg` も使えます ([下の節](#l1-の出力の活性化-_l1neg))。

- 当てる順番: 本家の最新版に `-l1x` → `-SearchTreeSample` → `-extra` の順に上書きします (後ろの 2 つは、使うときだけ)。
  `-extra` の説明は `PATCH_README.md`、`-SearchTreeSample` の説明は `SEARCH_TREE_SAMPLE_README.md` にあります。
- 変更の履歴、本家の新しい版への移植の記録、確かめたことの記録は `L1X_CHANGELOG.md` にあります。

アーキテクチャ名の最後に付けると有効になります。いくつでも組み合わせられます (`_l1pawnfile` と `_l1pawnrank` は一緒には使えません)。

| 接尾辞 | 内容 | 入力の数 |
|---|---|---|
| `_l1decl` | 入玉宣言 (27 点法) の点数と枚数 | 32 (手番側 16 + 相手側 16) |
| `_l1kingpos` | 双方の玉の段と筋 | 24 (手番側 12 + 相手側 12) |
| `_l1hand` | 双方の持ち駒の枚数 | 76 (手番側 38 + 相手側 38) |
| `_l1progressN` | 進行度 (N = 2, 3, 4, 8, 16, 32) | N − 1 |
| `_l1pawnfile` | 筋ごとの双方の歩の有無 | 18 (手番側 9 + 相手側 9) |
| `_l1pawnrank` | 筋ごとの双方の歩の有無と段 | 144 (手番側 72 + 相手側 72) |

    SFNN_halfka2_1024_7_64_progress8_l1decl_l1kingpos
    SFNN_halfka2_1024_7_64_k3k3_l1hand
    SFNN_halfka2_1024_7_64_k3k3_l1progress8
    SFNN_halfka2_1024_7_64_k3k3_l1decl_l1kingpos_l1hand_l1progress8
    SFNN_halfka2_1024_7_64_k3k3_l1decl_l1kingpos_l1hand_l1progress8_l1pawnfile
    SFNN_halfka2_1024_7_64_k3k3_l1decl_l1kingpos_l1hand_l1progress8_l1pawnrank

- どの順で書いてもかまいません。
  - 入力の並びと nn.bin のブロックの順は、常に `_l1decl` → `_l1kingpos` → `_l1hand` → `_l1progressN` → `_l1pawnfile` → `_l1pawnrank` です。
  - BulletOu が出力する名前もこの順になります。
- 全部付けると最大 32 + 24 + 76 + 31 + 144 = 307 個です (上限は 512 個)。
- `_l1pawnfile` と `_l1pawnrank` は一緒には使えません。`_l1pawnrank` の各筋の一番下の bit が `_l1pawnfile` と同じ内容だからです。
  - 一緒に指定すると、やねうら王の生成スクリプトでも BulletOu でもエラーになります。
- `_l1progressN` は、LayerStack の `_progressN` と一緒に使っても、代わりに使ってもかまいません。
  - 例: `_progress8_l1progress16`、`_k3k3_l1progress8`
  - どちらも同じ progress.bin を使います。
- 前の版の `_ek` は削除しました。
  - `_ek` を指定すると、やねうら王の生成スクリプトでも BulletOu でもエラーになります。
  - `_ek` の内容は `_l1decl_l1kingpos` と同じ入力の組です。ただし bit の並びが違うので、`_ek` の nn.bin や checkpoint はそのままでは使えません。

## 入力の定義 (やねうら王と BulletOu で同じ)

どれも温度計の形です。点が足りるほど、玉が前に出るほど、端に寄るほど、低い bit から順に 1 になります。

### `_l1decl` (32 bit)

手番側を bit 0..15、相手側を bit 16..31 とし、それぞれ次の 16 bit です。

| bit | 意味 |
|---|---|
| 0..11 | `d <= {20,15,12,10,8,6,4,3,2,1,0,-2}` |
| 12..15 | `e <= {6,3,1,0}` |

- `d = 必要点 (先手 28 / 後手 27) − 持ち点`
  - 持ち点 = 敵陣三段目以内の自駒 (玉を除く。大駒 5 点・小駒 1 点) + 持ち駒 (大駒 5 点・小駒 1 点)
- `e = 10 − 敵陣三段目以内の自駒 (玉を除く) の数`

### `_l1kingpos` (24 bit)

手番側を bit 0..11、相手側を bit 12..23 とし、それぞれ次の 12 bit です。

| bit | 意味 |
|---|---|
| 0..7 | `r >= {1,2,3,4,5,6,7,8}` |
| 8..11 | `f >= {1,2,3,4}` |

- `r` = その側の玉が、自陣の一番奥の段から何段前に出ているか
  - 0..8。先手なら九段目が 0、一段目が 8
- `f` = その側の玉の 5 筋からの距離
  - 0..4。1 筋と 9 筋が 4
- 玉がいない側 (詰将棋の片玉など) は、12 bit すべて 0 です。

### `_l1hand` (76 bit)

手番側を bit 0..37、相手側を bit 38..75 とし、それぞれ持ち駒の枚数 n について次の 38 bit です。
どの駒も、すべての枚数に bit を置いた温度計です。

| bit | 意味 |
|---|---|
| 0..17 | 歩 `n >= {1..18}` |
| 18..21 | 香 `n >= {1..4}` |
| 22..25 | 桂 `n >= {1..4}` |
| 26..29 | 銀 `n >= {1..4}` |
| 30..33 | 金 `n >= {1..4}` |
| 34..35 | 角 `n >= {1,2}` |
| 36..37 | 飛 `n >= {1,2}` |

- L1 は線形なので、全段階の温度計は one-hot (n 枚のとき 1 bit) と表現力が同じです。
- 違いは学習のしやすさです。珍しい枚数 (金 4 枚など) も、少ない枚数の bit の和になるので学習されやすくなります。

### `_l1progressN` (N − 1 bit)

進行度 v (0..255) を N 区間に分けた `b = min(v × N / 256, N − 1)` について、bit k (0..N−2) が `b >= k + 1` です。

- 進行度 v は、LayerStack の progressN と同じ progress.bin から求めた値です。BulletOu の `shogi_sfnn_progress_0_to_255` と同じです。
- N = 2, 4, 8, 16, 32 の区間は、LayerStack の progressN の区間と同じです。
- N = 3 だけは、`v × 3 / 256` の区間なので、やねうら王の LayerStack の progress3 の区間 (`logit(1/3)`, `logit(2/3)` が境目) とはわずかに違います。
  - `_l1progress3` は、やねうら王と BulletOu で同じ値になります。

### `_l1pawnfile` (18 bit)

手番側を bit 0..8、相手側を bit 9..17 とし、それぞれ次の 9 bit です。

| bit | 意味 |
|---|---|
| f (0..8) | 筋 f に、その側の歩 (成っていない歩) がある |

### `_l1pawnrank` (144 bit)

手番側を bit 0..71、相手側を bit 72..143 とし、それぞれ筋 f (0..8) ごとに次の 8 bit (筋 f の分は bit `f × 8` から) です。

| bit | 意味 |
|---|---|
| f × 8 + k (k = 0..7) | 筋 f にその側の歩があり、`a >= k` |

- `a` = その歩が、その側の自陣の一番奥の段から何段前に出ているか
  - 0..7。先手なら九段目が 0、七段目 (初期配置) が 2、二段目が 7
- k = 0 の bit は「歩がある」なので、`_l1pawnfile` と同じ内容を含みます。
- 例: 初期配置なら、双方とも 9 筋すべて `0b00000111`

### 歩の筋の向き (`_l1pawnfile` と `_l1pawnrank`)

- 筋 f は、手番側から見た筋です。手番側の歩も相手側の歩も、同じ向きで数えます。
  - 手番が先手なら `f = 筋 − 1` (1 筋が 0、9 筋が 8)
  - 手番が後手なら `f = 9 − 筋` (9 筋が 0、1 筋が 8。盤を 180 度回した向き)
  - 同じ f の手番側と相手側の bit は、盤の同じ筋の歩を表します。
- と金は数えません。
- 同じ筋にその側の歩が 2 枚ある (二歩の) 局面では、進んでいるほうの歩を使います (ふつうは起きません)。
- 行き所のない歩 (先手なら一段目) がある局面では、a = 8 ですが、`_l1pawnrank` の bit は k = 7 までなので 8 個すべて 1 になります (ルール上は起きません)。

### 組み合わせたとき

有効なものを `_l1decl` (32) → `_l1kingpos` (24) → `_l1hand` (76) → `_l1progressN` (N−1) → `_l1pawnfile` (18) → `_l1pawnrank` (144) の順に詰めて並べます。

- 例: `_l1decl_l1kingpos` なら bit 0..31 が `_l1decl`、bit 32..55 が `_l1kingpos`
- 例: `_l1hand_l1progress8` なら bit 0..75 が `_l1hand`、bit 76..82 が `_l1progress8`
- 例: `_l1decl_l1kingpos_l1hand_l1progress8_l1pawnrank` なら bit 139..282 が `_l1pawnrank`

## nn.bin の形式

各 LayerStack で、fc_0 (l1b, l1w) のすぐ後ろに、有効なものごとに次のブロックを置きます (上の並びの順)。

    u32 magic
    u32 入力数
    int8 w[入力数][fc_0 の出力数]   (重み × 64。fc_0 の出力に 127 × w を足す)

| | magic | 入力数 | network hash の xor |
|---|---|---|---|
| `_l1decl` | `0x4344314C` ("L1DC") | 32 | `0x1DEC1A12` |
| `_l1kingpos` | `0x504B314C` ("L1KP") | 24 | `0x2B9F0C47` |
| `_l1hand` | `0x4448314C` ("L1HD") | 76 | `0x4A3D5E61` |
| `_l1progressN` | `0x4750314C` ("L1PG") | N − 1 | `0x6B1F2C00 ^ N` |
| `_l1pawnfile` | `0x4650314C` ("L1PF") | 18 | `0x3C5A7E19` |
| `_l1pawnrank` | `0x5250314C` ("L1PR") | 144 | `0x5D2B91E3` |

- 各 LayerStack の network hash は、`0x6333718A` に、有効なものの値をすべて xor したものです。
- 組み合わせの違う nn.bin を取り違えて読ませると、読み込みエラーになります。`_l1neg` の有無だけが違うときも同じです。
  - 2026-12-24 より前の版では、`_l1neg` の有無だけが違うときは `nn.bin hash mismatch` の警告だけで読めてしまい、評価値が狂いました
    (H1 = 7 や 8 では、ファイルの大きさまで同じになるため)。
- アーキテクチャ文字列の最後には、`;L1Decl=32`、`;L1KingPos=24`、`;L1Hand=76`、`;L1Progress=N`、`;L1PawnFile=18`、`;L1PawnRank=144` が付きます (読み込み時には見ていません)。

## L1 の出力の活性化 `_l1neg`

アーキテクチャ名に `_l1neg` を付けると、fc_0 (L1) の出力 x の活性化に、負の側の ClippedReLU `clamp(-x, 0, 1)` を足します。

| | fc_1 (L2) の入力 | 個数 (H1 = 7) |
|---|---|---|
| これまで | `[SqrClippedReLU(x) , ClippedReLU(x)]` | 14 |
| `_l1neg` | `[SqrClippedReLU(x) , ClippedReLU(x) , ClippedReLU(-x)]` | 21 |

    SFNN_halfka2_1024_7_64_l1neg
    SFNN_halfka2_1024_7_64_l1neg_l1decl_l1kingpos_l1hand_l1progress8
    SFNN_halfka2_1024_15_64_k3k3_progress8_l1neg

- SqrClippedReLU は `min(x², 1)` なので負の x も通しますが、符号は分かりません。`_l1neg` で負の側にも一次の項 (符号つきの値) が入ります。
  (ショートカット (H1 = 8n−1 の最後の出力) はこれまでどおり活性化なしで出力に足します)
- l1x (`_l1decl` など) と一緒に使えます。どの順で書いてもかまいません。BulletOu が出力する名前は `_l1neg` を l1x の前に置きます。
  SFNN だけです (SFNNv20 と NNUE ではエラー)。CYF / FT8 の名前にも付けられます。
- 計算量: fc_1 は入力を 32 個単位で計算するので、H1 = 7 (21 個) と H1 = 8 (24 個) では変わりません。
  H1 = 15 (45 個) では fc_1 の入力が 32 → 64 になります (1 局面の評価全体から見ればごくわずかです)。
- 前の nn.bin・checkpoint とは形が違うので、`_l1neg` は最初から学習してください。

### `_l1neg` の nn.bin の形式

- 各 LayerStack の network hash を `0x7E6A1D35` で xor します (l1x の xor と重ねます)。有無が合わない nn.bin は、
  やねうら王が `nn.bin and this engine differ in _l1neg` と表示して、読み込みエラーにします。
- fc_1 の重みは 1 行が `3 × H1` 個 (32 の倍数に 0 で埋める) で、列の順は `[square , linear , negative]` です。
- 負の側の整数の計算は `clamp((-x) >> 6, 0, 127)` です (x は fc_0 の出力。正の側の `clamp(x >> 6, 0, 127)` を x → −x にしたもの)。
- 説明の文字列の最後に `;L1Neg=1` を付けます (やねうら王は見ません。CYF はアーキテクチャ名に `_L1NEG` が入ります)。

## やねうら王

    make -j normal TARGET_CPU=SANDYBRIDGE YANEURAOU_EDITION=YANEURAOU_ENGINE_SFNN_halfka2_1024_7_64_k3k3_l1decl_l1kingpos_l1hand_l1progress8 COMPILER=clang++

- `TARGET_CPU=SANDYBRIDGE` は追加パッチ (`-extra`) の `Makefile` で増えるものです。`-l1x` だけのときは、本家にある `SSE42` や `AVX2` などを使ってください。

- progressN か `_l1progressN` のときは、`EvalDir` に `nn.bin` と `progress.bin` を置きます。
- ファイル (★ はこのパッチで追加したもの):

  | ファイル | 内容 |
  |---|---|
  | ★ `source/nnue/nnue_l1x.h` | 局面から入力を求める計算 |
  | ★ `source/nnue/architectures/sfnn_l1x.h` | 入力の並び、magic などの定数 |
  | `source/nnue/architectures/sfnn_network.h` | 重みの読み込みと、fc_0 の出力への加算、`_l1neg` の活性化 |
  | `source/nnue/network.cpp` | `nnue_l1x.h` の呼び出しと、`_l1neg` の有無が違う nn.bin の検査 |
  | `source/nnue/network.h`、`nnue_accumulator.h`、`nnue_test_command.cpp` | 進行度を使う条件を `NNUE_SFNN_USES_PROGRESS` (LayerStack の progressN か `_l1progressN`) に変更 |
  | `tools/build/nnue_arch_common.py` | アーキテクチャ名の解析と定数 (下の 2 つが使う) |
  | `tools/build/nnue_arch_gen.py`、`nnue_dummy_gen.py` | ヘッダーとダミーの nn.bin の生成 |
  | ★ `tools/tests/nnue/test_sfnn_l1x.py`、`sfnn_l1x_smoke.py` | 試験 (下の節) |

  - `sfnn_l1x.h` と `nnue_arch_common.py` には同じ定数があります。片方だけ変えると `test_sfnn_l1x.py` が失敗します。
- fc_0 の SIMD 経路には手を入れていません。fc_0 の出力に後から足しています。
  - 整数の結果は、fc_0 の入力を増やしたのと同じです。
- 評価時には bit を作りません。どの入力も温度計の区間を並べたもの (立っている bit は区間ごとに下から n 個) なので、
  区間ごとの n だけを求め、読み込み時に作っておいた「その区間の下から n 個の重みの和 (127 倍)」を区間ごとに 1 回足します。
  整数の結果は bit ごとに足すのと同じです (`L1X_CHANGELOG.md` の「l1x の高速化」を参照)。
- nn16 (`ENABLE_SFNN_16BIT_WEIGHT`) は、本家のやねうら王から削除されました。
  - そのため、BulletOu の `export-nn16` で書き出した nn16.bin は、今のやねうら王では読めません。

### 試験

本家の YaneuraOu のフォルダで実行します。Python の標準ライブラリだけで動きます。

    python3 -m unittest tools.tests.nnue.test_sfnn_l1x
    python3 tools/tests/nnue/sfnn_l1x_smoke.py source/YaneuraOu-by-gcc SFNN_halfka2_1024_7_64_l1neg_l1decl_l1kingpos_l1hand_l1progress8

- `test_sfnn_l1x.py`: 名前の解析と、C++ と Python の定数が同じか。エンジンは要りません (1 秒ほど)。
- `sfnn_l1x_smoke.py`: ビルドしたエンジンの評価値を、上の「入力の定義」から計算し直した値と比べます。
  - 重みが乱数の nn.bin を一時フォルダに作ります (130 MB ほど。終わると消えます)。学習した nn.bin は使いません。
  - 2 つ目の引数は、ビルドしたときの `YANEURAOU_EDITION` から `YANEURAOU_ENGINE_` を除いたものです。
  - `_l1neg` の有無が違う nn.bin がエラーになることも確かめます。
  - 「0 と 1 の両方を確認」の数が入力の数に届かないことがありますが、失敗ではありません (`_l1progressN` は nn.bin ごとに 1 つの値しか試さないため)。
    `--nets 20` のように増やすと、ほぼ全部を試せます。

## BulletOu

学習には、BulletOu にも `BulletOu-shogi-supportX` のパッチが必要です。`--arch` には、やねうら王のエディションから `YANEURAOU_ENGINE_` を除いた名前を指定します。
学習の設定、`l1x.bin` の扱い、組み合わせられない設定は、そのパッチの `L1X_README.md` を見てください。
