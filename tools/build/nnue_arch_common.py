# Shared architecture rules for NNUE/SFNN build generators.
# NNUE/SFNNのヘッダー生成とダミー評価関数生成で共用する構成規則。

from typing import NamedTuple

# Board and BonaPiece constants for the default shogi feature encoding.
# 標準の将棋用特徴量で使う盤面とBonaPieceの定数。
U32_MASK = 0xFFFFFFFF
SQ_NB = 81
FILE_NB = 9
FE_END = 1548
F_KING = FE_END
E_KING = F_KING + SQ_NB
FE_END2 = E_KING + SQ_NB


class NnueFeatureSpec(NamedTuple):
    headers: tuple
    cpp_types: str
    name: str
    hash_value: int
    dimensions: int


# Keep C++ feature selection and dummy-file metadata in the same entry.
# C++の特徴量選択とダミー評価関数のメタデータを、同じ項目で管理する。
NNUE_FEATURES = {
    "halfkp": NnueFeatureSpec(
        ("half_kp.h",), "Features::HalfKP<Features::Side::kFriend>",
        "HalfKP(Friend)", 0x5D69D5B8, SQ_NB * FE_END),
    "kp": NnueFeatureSpec(
        ("k.h", "p.h"), "Features::K, Features::P",
        "K+P", 0xD3CEE169 ^ ((0x764CFB4B << 1) & U32_MASK) ^ (0x764CFB4B >> 31), SQ_NB * 2 + FE_END),
    "ka2": NnueFeatureSpec(
        ("k.h", "a2.h"), "Features::K, Features::A2",
        "K+A2", 0xD3CEE169 ^ ((0xA20DCB9B << 1) & U32_MASK) ^ (0xA20DCB9B >> 31), SQ_NB * 2 + E_KING),
    "halfkpe9": NnueFeatureSpec(
        ("half_kpe9.h",), "Features::HalfKPE9<Features::Side::kFriend>",
        "HalfKPE9(Friend)", 0x5D69D5B8, SQ_NB * FE_END * 3 * 3),
    "halfkpvm": NnueFeatureSpec(
        ("half_kp_vm.h",), "Features::HalfKP_vm<Features::Side::kFriend>",
        "HalfKP_vm(Friend)", 0x0B6B1D9A, 5 * FILE_NB * FE_END),
    "halfka1": NnueFeatureSpec(
        ("half_ka1.h",), "Features::HalfKA1<Features::Side::kFriend>",
        "HalfKA1(Friend)", 0x5F134CB8, SQ_NB * FE_END2),
    "halfkahm1": NnueFeatureSpec(
        ("half_ka_hm1.h",), "Features::HalfKA_hm1<Features::Side::kFriend>",
        "HalfKA_hm1(Friend)", 0x7F134CB8, 5 * FILE_NB * FE_END2),
    "halfka2": NnueFeatureSpec(
        ("half_ka2.h",), "Features::HalfKA2<Features::Side::kFriend>",
        "HalfKA2(Friend)", 0x5F234CB8, SQ_NB * E_KING),
    "halfkahm2": NnueFeatureSpec(
        ("half_ka_hm2.h",), "Features::HalfKA_hm2<Features::Side::kFriend>",
        "HalfKA_hm2(Friend)", 0x7F234CB8, 5 * FILE_NB * E_KING),
}

# Bucket tables contain (number of buckets, C++ bucket type ID).
# バケット表は（バケット数、既存アーキテクチャの型ID）の組。型IDは互換性維持のため変更しない。

SFNN_BUCKET_ALIASES = {
    "KING3_BY_KING3": "K3K3",
    "KING4_BY_KING4": "K4K4",
    "KING5_BY_KING5": "K5K5",
    "KING8_BY_KING8": "K8K8",
    "KING3Z_BY_KING3Z": "K3K3Z",
    "KING3ZONE_BY_KING3ZONE": "K3K3Z",
    "KING9_BY_KING9": "K9K9",
    "KING9Z_BY_KING9Z": "K9K9Z",
    "KING9ZONE_BY_KING9ZONE": "K9K9Z",
    "KING13Z_BY_KING13Z": "K13K13Z",
    "KING13ZONE_BY_KING13ZONE": "K13K13Z",
    "KING21_BY_KING21": "K21K21",
    "KING29_BY_KING29": "K29K29",
}

SFNN_HAND_BUCKETS = {
    "HAND4": (4, 1),
    "HAND16": (16, 2),
    "HAND64": (64, 3),
    "HAND64Z": (64, 4),
    "HAND256": (256, 5),
    "HAND1024": (1024, 6),
}

SFNN_KING_BUCKETS = {
    "K3K3": (9, 1),
    "K4K4": (16, 10),
    "K5K5": (25, 8),
    "K8K8": (64, 9),
    "K3K3Z": (9, 7),
    "K9K9": (81, 2),
    "K21K21": (441, 3),
    "K29K29": (841, 4),
    "K9K9Z": (81, 5),
    "K13K13Z": (169, 6),
}

SFNN_PROGRESS_BUCKETS = frozenset({2, 3, 4, 8, 16, 32})


def normalize_sfnn_bucket_spec(spec: str) -> str:
    for long_name, short_name in SFNN_BUCKET_ALIASES.items():
        spec = spec.replace(long_name, short_name)
    return spec


def strip_nnue_arch_prefixes(arch: str) -> str:
    # Keep spelling and separators intact: the header filename uses them.
    # ヘッダーのファイル名に使うので、大文字小文字や区切り文字はそのまま残す。
    for prefix in ("YANEURAOU_ENGINE_", "NNUE_"):
        if arch.upper().startswith(prefix):
            arch = arch[len(prefix):]
    return arch


def sfnn_hidden1_output_dims(hidden1_dims: int) -> int:
    # The shortcut occupies one extra fc_0 output, including H1=7 and H1=15.
    # H1=7・15などのショートカットは、fc_0の追加出力を1つ使う。
    if hidden1_dims % 8 == 7:
        return hidden1_dims + 1
    if hidden1_dims % 8 == 0:
        return hidden1_dims
    raise ValueError(f"SFNN H1 must be 8n with no shortcut, or 8n-1 with shortcut: {hidden1_dims}")


class SfnnBucketSpec(NamedTuple):
    canonical: str
    layer_stacks: int
    hand_buckets: int
    hand_type: int
    king_buckets: int
    king_type: int
    progress_buckets: int


class SfnnBucketError(ValueError):
    # Callers keep their own CLI diagnostics and exception formats.
    # 診断メッセージや例外の形式は各ツール側で従来どおりに整える。
    def __init__(self, kind: str, token: str):
        super().__init__(kind, token)
        self.kind = kind
        self.token = token


def parse_sfnn_buckets(spec: str) -> SfnnBucketSpec:
    # Parse and validate once for both generators; keep the trainer's bucket order.
    # 両生成器で同じ解析・検証を使い、学習器と共有するバケットの並びを維持する。
    hand_buckets = king_buckets = progress_buckets = 1
    hand_type = king_type = 0
    hand_name = king_name = progress_name = ""
    for token in filter(None, normalize_sfnn_bucket_spec(spec).split("_")):
        if token in SFNN_HAND_BUCKETS:
            if hand_buckets != 1:
                raise SfnnBucketError("hand", token)
            hand_name = token
            hand_buckets, hand_type = SFNN_HAND_BUCKETS[token]
        elif token in SFNN_KING_BUCKETS:
            if king_buckets != 1:
                raise SfnnBucketError("king", token)
            king_name = token
            king_buckets, king_type = SFNN_KING_BUCKETS[token]
        elif token.startswith("PROGRESS"):
            raw = token[len("PROGRESS"):]
            if not raw.isdigit() or int(raw) not in SFNN_PROGRESS_BUCKETS:
                raise SfnnBucketError("progress_value", token)
            if progress_buckets != 1:
                raise SfnnBucketError("progress", token)
            progress_name = token
            progress_buckets = int(raw)
        else:
            raise SfnnBucketError("unknown", token)

    canonical = "_".join(filter(None, (hand_name, king_name, progress_name))) or "NONE"
    return SfnnBucketSpec(
        canonical, hand_buckets * king_buckets * progress_buckets,
        hand_buckets, hand_type, king_buckets, king_type, progress_buckets,
    )


def cyf_arch_parts(parts, *, allow_any_width=False):
    """Decode the independent CYF feature switches before the SFNN dimensions."""
    if parts[:2] == ["SFNN", "FT8"]:
        raise ValueError("SFNN_FT8 has been removed; use SFNNv20")
    if parts[:1] != ["SFNN"] or "CYF" not in parts:
        return None
    feature_index = 1
    if parts[feature_index:feature_index + 1] != ["HALFKAHM2"]:
        raise ValueError("CYF architectures require halfkahm2")
    i = feature_index + 1
    if parts[i:i + 1] == ["CYF"]:
        i += 1
    else:
        return None
    options = []
    if parts[i:i + 1] == ["THREATFULL"]:
        options.append("THREATFULL")
        i += 1
        if parts[i:i + 1] == ["NEE"]:
            options.append("NEE")
            i += 1
        if parts[i:i + 2] == ["CYF", "EK"]:
            options.append("EK")
            i += 2
    elif parts[i:i + 1] == ["EK"]:
        options.append("EK")
        i += 1
    if "NEE" in options and "THREATFULL" not in options:
        raise ValueError("NEE requires ThreatFull")
    if len(parts[i:]) < 3 or not all(value.isdigit() and int(value) > 0 for value in parts[i:i + 3]):
        raise ValueError("expected CYF dimensions FT_H1_H2")
    if not allow_any_width and int(parts[i]) % 64:
        raise ValueError("CYF FT width must be a multiple of 64")
    return options, ["SFNN", parts[feature_index], *parts[i:]]


# ----------------------------------------------------------------------------
# SFNN の _l1decl などの fc_0 に足す入力 (l1x) と、_l1neg。(パッチ YaneuraOu-masterX-l1x で追加)
# 値は source/nnue/architectures/sfnn_l1x.h と同じにすること。
# ----------------------------------------------------------------------------

class SfnnL1xGroup(NamedTuple):
    token: str       # アーキテクチャ名 (大文字)。L1PROGRESS は後ろに N が付く
    spec_bit: int    # kL1xSpec の bit
    magic: int
    dims: int        # 入力数。L1PROGRESS は N - 1 個なので 0 としておく
    hash_xor: int    # network hash に xor する値。L1PROGRESS はさらに N を xor する
    key: str         # nn.bin のアーキテクチャ文字列での名前


# fc_0 の入力と nn.bin のブロックは、この順に並べる。
SFNN_L1X_GROUPS = (
    SfnnL1xGroup("L1DECL", 0, 0x4344314C, 32, 0x1DEC1A12, "L1Decl"),          # "L1DC"
    SfnnL1xGroup("L1KINGPOS", 1, 0x504B314C, 24, 0x2B9F0C47, "L1KingPos"),    # "L1KP"
    SfnnL1xGroup("L1HAND", 2, 0x4448314C, 76, 0x4A3D5E61, "L1Hand"),          # "L1HD"
    SfnnL1xGroup("L1PROGRESS", 3, 0x4750314C, 0, 0x6B1F2C00, "L1Progress"),   # "L1PG"
    SfnnL1xGroup("L1PAWNFILE", 4, 0x4650314C, 18, 0x3C5A7E19, "L1PawnFile"),  # "L1PF"
    SfnnL1xGroup("L1PAWNRANK", 5, 0x5250314C, 144, 0x5D2B91E3, "L1PawnRank"), # "L1PR"
)
SFNN_L1NEG_SPEC_BIT = 16
SFNN_L1NEG_HASH_XOR = 0x7E6A1D35


class SfnnL1xBlock(NamedTuple):
    magic: int
    dims: int
    hash_xor: int
    key: str
    value: int       # アーキテクチャ文字列に書く値 (入力数。L1PROGRESS は N)


class SfnnL1xSpec(NamedTuple):
    groups: dict     # {"L1DECL": 1, "L1PROGRESS": N, ...} (付いているものだけ)
    l1neg: bool

    def blocks(self):
        """付いているものを、並びの順に SfnnL1xBlock で返す。"""
        out = []
        for g in SFNN_L1X_GROUPS:
            if g.token == "L1PROGRESS" and g.token in self.groups:
                n = self.groups[g.token]
                out.append(SfnnL1xBlock(g.magic, n - 1, g.hash_xor ^ n, g.key, n))
            elif g.token in self.groups:
                out.append(SfnnL1xBlock(g.magic, g.dims, g.hash_xor, g.key, g.dims))
        return out

    def hash_xor(self) -> int:
        value = SFNN_L1NEG_HASH_XOR if self.l1neg else 0
        for block in self.blocks():
            value ^= block.hash_xor
        return value

    def cpp_spec(self) -> int:
        """sfnn_l1x.h の L1xSpec。"""
        value = (1 << SFNN_L1NEG_SPEC_BIT) if self.l1neg else 0
        for g in SFNN_L1X_GROUPS:
            if g.token in self.groups:
                value |= 1 << g.spec_bit
        return value | self.groups.get("L1PROGRESS", 0) << 8


def parse_sfnn_l1x(tokens, *, sfnn2: bool, common_shard: bool):
    """SFNN の次元の後ろの token の列から l1x と l1neg を抜き出し、(残りの token, SfnnL1xSpec) を返す。

    どの位置に、どの順で書いてもよい。誤りは ValueError。"""
    if "EK" in tokens:
        raise ValueError("SFNN ek token was removed. Use l1decl and/or l1kingpos (e.g. ..._l1decl_l1kingpos)")
    names = {g.token for g in SFNN_L1X_GROUPS} - {"L1PROGRESS"}
    rest, groups, l1neg = [], {}, False
    for token in tokens:
        if token == "L1NEG":
            name, value = token, 1
        elif token in names:
            name, value = token, 1
        elif token.startswith("L1PROGRESS"):
            raw = token[len("L1PROGRESS"):]
            if not raw.isdigit() or str(int(raw)) != raw or int(raw) not in SFNN_PROGRESS_BUCKETS:
                raise ValueError(f"SFNN l1progressN must be l1progress2/3/4/8/16/32 , got {token.lower()}")
            name, value = "L1PROGRESS", int(raw)
        else:
            rest.append(token)
            continue
        if name in groups or (name == "L1NEG" and l1neg):
            raise ValueError(f"duplicate SFNN {'l1progressN' if name == 'L1PROGRESS' else name.lower()} token")
        if sfnn2:
            raise ValueError(f"SFNNv20 does not support {token.lower()} (l1x and l1neg are for SFNN only)")
        if name == "L1NEG":
            l1neg = True
            continue
        if common_shard:
            raise ValueError(f"SFNN {token.lower()} does not support common+shard fc_0")
        groups[name] = value
    if "L1PAWNFILE" in groups and "L1PAWNRANK" in groups:
        raise ValueError("SFNN l1pawnfile and l1pawnrank cannot be used together (l1pawnrank includes l1pawnfile)")
    return rest, SfnnL1xSpec(groups, l1neg)
