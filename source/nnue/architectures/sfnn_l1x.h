// SFNN のアーキテクチャ名の _l1decl , _l1kingpos , _l1hand , _l1progressN , _l1pawnfile , _l1pawnrank , _l1neg の
// 定数と、入力の並び。(パッチ YaneuraOu-masterX-l1x で追加したファイル)
//   sfnn_network.h : これを使った順伝播と nn.bin の読み込み
//   nnue_l1x.h     : 局面から入力を求める計算
//   tools/build/nnue_arch_common.py の SFNN_L1X_GROUPS にも同じ値がある。変えるときは両方を直すこと。

#ifndef NNUE_SFNN_L1X_H_INCLUDED
#define NNUE_SFNN_L1X_H_INCLUDED

#include "../../config.h"

#if defined(EVAL_NNUE) || defined(EVAL_SFNN)

#include "../nnue_common.h"

namespace YaneuraOu::Eval::NNUE {

// 📝 fc_0(L1)に足す、FTの出力とは別の 0/1 の入力 (L1 extra inputs。以下 l1x)。
//     アーキテクチャ名の最後に付ける次の6つがあり、いくつでも組み合わせられる。
//     (ただし _l1pawnfile と _l1pawnrank は一緒に使えない。_l1pawnrank が _l1pawnfile の内容を含むため)
//       _l1decl      : 入玉宣言(27点法)の点数と枚数。手番側16 + 相手側16 = 32個
//       _l1kingpos   : 玉の段と筋。手番側12 + 相手側12 = 24個
//       _l1hand      : 持ち駒の枚数。手番側38 + 相手側38 = 76個
//       _l1progressN : 進行度。N-1個 (Nは2,3,4,8,16,32)
//       _l1pawnfile  : 筋ごとの歩の有無。手番側9 + 相手側9 = 18個
//       _l1pawnrank  : 筋ごとの歩の有無と段。手番側72 + 相手側72 = 144個
//     入力はこの順 (decl , kingpos , hand , progress , pawnfile , pawnrank) に並べる。
//     (最大 32+24+76+31+144 = 307個)
//     fc_0の入力に、これらを 0/127 の入力として足したのと同じ計算をする。
//     fc_0そのものは変えずに、立っているbitの重み(127倍)をfc_0の出力に足すので、
//     fc_0の高速経路(TwoByte/FourByte/AVX-512)はそのまま使える。
//     bitの定義は nnue_l1x.h の L1x::write_counts() と BulletOu の sfnn_l1x_bits() で同じにすること。
//
//     L1xSpec (u32) : bit0 = _l1decl , bit1 = _l1kingpos , bit2 = _l1hand , bit3 = _l1progressN ,
//                     bit4 = _l1pawnfile , bit5 = _l1pawnrank , bit8..15 = _l1progressN の N ,
//                     bit16 = _l1neg (これだけは入力ではない。下の kSfnnL1Neg を参照)
constexpr u32       kSfnnL1xDecl           = 1u << 0;  // _l1decl
constexpr u32       kSfnnL1xKingPos        = 1u << 1;  // _l1kingpos
constexpr u32       kSfnnL1xHand           = 1u << 2;  // _l1hand
constexpr u32       kSfnnL1xProgress       = 1u << 3;  // _l1progressN
constexpr u32       kSfnnL1xPawnFile       = 1u << 4;  // _l1pawnfile
constexpr u32       kSfnnL1xPawnRank       = 1u << 5;  // _l1pawnrank
// _l1neg : fc_0の出力 x の活性化に、負の側のClippedReLU clamp(-x, 0, 1) を足す。
//     fc_1の入力は [SqrClippedReLU(x) , ClippedReLU(x) , ClippedReLU(-x)] の 3 × kHidden1Dims 個になる。
//     (SqrClippedReLU は x² なので負の x も通すが、符号は分からない。ClippedReLU(-x) で負の側の一次の項も使える)
constexpr u32       kSfnnL1Neg             = 1u << 16;
constexpr u32       kSfnnL1NegHashXor      = 0x7E6A1D35u;
constexpr IndexType kSfnnL1xDeclDims       = 32;
constexpr IndexType kSfnnL1xKingPosDims    = 24;
constexpr IndexType kSfnnL1xHandDims       = 76;
constexpr IndexType kSfnnL1xPawnFileDims   = 18;
constexpr IndexType kSfnnL1xPawnRankDims   = 144;
constexpr u32       kSfnnL1xDeclMagic      = 0x4344314Cu;  // "L1DC"
constexpr u32       kSfnnL1xKingPosMagic   = 0x504B314Cu;  // "L1KP"
constexpr u32       kSfnnL1xHandMagic      = 0x4448314Cu;  // "L1HD"
constexpr u32       kSfnnL1xProgressMagic  = 0x4750314Cu;  // "L1PG"
constexpr u32       kSfnnL1xPawnFileMagic  = 0x4650314Cu;  // "L1PF"
constexpr u32       kSfnnL1xPawnRankMagic  = 0x5250314Cu;  // "L1PR"
constexpr u32       kSfnnL1xDeclHashXor    = 0x1DEC1A12u;
constexpr u32       kSfnnL1xKingPosHashXor = 0x2B9F0C47u;
constexpr u32       kSfnnL1xHandHashXor    = 0x4A3D5E61u;
constexpr u32       kSfnnL1xProgressHashXor = 0x6B1F2C00u;  // これに N を xor する
constexpr u32       kSfnnL1xPawnFileHashXor = 0x3C5A7E19u;
constexpr u32       kSfnnL1xPawnRankHashXor = 0x5D2B91E3u;
// 入力の数の上限 (BulletOu の SFNN_L1X_MAX_DIMS と同じ)
constexpr IndexType kSfnnL1xMaxDims        = 512;

constexpr IndexType sfnn_l1x_progress_buckets(u32 spec) {
	return (spec & kSfnnL1xProgress) ? IndexType((spec >> 8) & 0xFF) : 0;
}
constexpr IndexType sfnn_l1x_progress_dims(u32 spec) {
	return (spec & kSfnnL1xProgress) ? sfnn_l1x_progress_buckets(spec) - 1 : 0;
}
constexpr IndexType sfnn_l1x_dims(u32 spec) {
	return ((spec & kSfnnL1xDecl) ? kSfnnL1xDeclDims : 0) + ((spec & kSfnnL1xKingPos) ? kSfnnL1xKingPosDims : 0)
	     + ((spec & kSfnnL1xHand) ? kSfnnL1xHandDims : 0) + sfnn_l1x_progress_dims(spec)
	     + ((spec & kSfnnL1xPawnFile) ? kSfnnL1xPawnFileDims : 0) + ((spec & kSfnnL1xPawnRank) ? kSfnnL1xPawnRankDims : 0);
}
constexpr u32 sfnn_l1x_hash_xor(u32 spec) {
	return ((spec & kSfnnL1xDecl) ? kSfnnL1xDeclHashXor : 0u) ^ ((spec & kSfnnL1xKingPos) ? kSfnnL1xKingPosHashXor : 0u)
	     ^ ((spec & kSfnnL1xHand) ? kSfnnL1xHandHashXor : 0u)
	     ^ ((spec & kSfnnL1xProgress) ? (kSfnnL1xProgressHashXor ^ u32(sfnn_l1x_progress_buckets(spec))) : 0u)
	     ^ ((spec & kSfnnL1xPawnFile) ? kSfnnL1xPawnFileHashXor : 0u) ^ ((spec & kSfnnL1xPawnRank) ? kSfnnL1xPawnRankHashXor : 0u)
	     ^ ((spec & kSfnnL1Neg) ? kSfnnL1NegHashXor : 0u);
}

// 🚀 l1xの入力は、どれも「温度計」の区間 (segment) を並べたものになっている。
//     (_l1pawnfile は長さ1の区間を18個並べたもの)
//     区間のなかで立っている bit は、いつも「下から n 個」なので、局面の入力は区間ごとの n で表せる。
//     そこで、評価時には bit を作らずに区間ごとの n だけを求め、
//     読み込み時に作っておいた「その区間の下から n 個の重みの和 (127倍)」を区間ごとに1回足す。
//     (整数の結果は、bit ごとに 127 × 重み を足すのと同じ)
//
//     区間の並び (どれも手番側が先、相手側が後。bit の並びと同じ順):
//       _l1decl      : d (12) , e (4)                                 × 2
//       _l1kingpos   : r (8) , f (4)                                  × 2
//       _l1hand      : 歩 (18) , 香 (4) , 桂 (4) , 銀 (4) , 金 (4) , 角 (2) , 飛 (2)  × 2
//       _l1progressN : b (N-1)
//       _l1pawnfile  : 筋 f = 0..8 に歩があるか (1)                     × 2
//       _l1pawnrank  : 筋 f = 0..8 の歩の a + 1 (8)                     × 2
constexpr IndexType kSfnnL1xMaxSegments = 4 + 4 + 14 + 1 + 18 + 18;

struct SfnnL1xSegments {
	IndexType count = 0;
	IndexType rows  = 0;                     // 表の行数 (区間ごとに 長さ + 1 行。n = 0 の行は 0)
	u16       len[kSfnnL1xMaxSegments] = {};  // 区間の長さ (bit の数)
	u16       bit[kSfnnL1xMaxSegments] = {};  // 区間の最初の bit
	u16       row[kSfnnL1xMaxSegments] = {};  // 表のなかで、その区間の n = 0 の行

	constexpr void add(IndexType l) {
		len[count] = u16(l);
		bit[count] = u16(count == 0 ? 0 : bit[count - 1] + len[count - 1]);
		row[count] = u16(rows);
		rows += l + 1;
		++count;
	}
};

constexpr SfnnL1xSegments sfnn_l1x_segments(u32 spec) {
	SfnnL1xSegments s;
	for (int side = 0; side < 2; ++side)
		if (spec & kSfnnL1xDecl) { s.add(12); s.add(4); }
	for (int side = 0; side < 2; ++side)
		if (spec & kSfnnL1xKingPos) { s.add(8); s.add(4); }
	for (int side = 0; side < 2; ++side)
		if (spec & kSfnnL1xHand) { s.add(18); s.add(4); s.add(4); s.add(4); s.add(4); s.add(2); s.add(2); }
	if (spec & kSfnnL1xProgress) s.add(sfnn_l1x_progress_dims(spec));
	for (int i = 0; i < 18; ++i)
		if (spec & kSfnnL1xPawnFile) s.add(1);
	for (int i = 0; i < 18; ++i)
		if (spec & kSfnnL1xPawnRank) s.add(8);
	return s;
}

// propagate*()に渡すbufferの後ろに、区間ごとの n を置く。
template <typename BaseBuffer, IndexType Segments>
struct SfnnL1xBuffer : BaseBuffer {
	u8 l1x_counts[Segments];
};
template <typename BaseBuffer>
struct SfnnL1xBuffer<BaseBuffer, 0> : BaseBuffer {};

} // namespace YaneuraOu::Eval::NNUE

#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

#endif // NNUE_SFNN_L1X_H_INCLUDED
