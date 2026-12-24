// fc_0 に足す l1x の入力 (_l1decl など) を局面から求める。(パッチ YaneuraOu-masterX-l1x で追加したファイル)
// network.cpp の compute_score() だけが使う。入力の並びと定数は architectures/sfnn_l1x.h にある。

#ifndef NNUE_L1X_H_INCLUDED
#define NNUE_L1X_H_INCLUDED

#include "../config.h"

#if defined(EVAL_SFNN)

#include "network.h"

#if defined(NNUE_SFNN_L1X)

#include <algorithm>
#include <array>
#include <cmath>

#include "../bitboard.h"
#include "../position.h"
#include "../types.h"

namespace YaneuraOu::Eval::NNUE::L1x {

// fc_0に足すl1xの入力 (アーキテクチャ名の _l1decl , _l1kingpos , _l1hand , _l1progressN , _l1pawnfile , _l1pawnrank)。
// BulletOu の sfnn_l1x_bits() と同じ定義にすること。(sfnn_l1x.h の説明も参照)
// どれも温度計の形で、各グループは手番側を下位に置く。
//
//   _l1decl (32bit) : 手番側を bit 0..15、相手側を bit 16..31 とし、それぞれ (c = その側の色)
//     bit  0..11 : d <= {20,15,12,10,8,6,4,3,2,1,0,-2}
//     bit 12..15 : e <= {6,3,1,0}
//     d = 必要点(先手28/後手27) - 持ち点 (持ち駒と、敵陣三段目以内の玉を除く自駒。大駒5点・小駒1点)
//     e = 10 - 敵陣三段目以内の玉を除く自駒の数
//
//   _l1kingpos (24bit) : 手番側を bit 0..11、相手側を bit 12..23 とし、それぞれ
//     bit  0.. 7 : r >= {1,2,3,4,5,6,7,8}
//     bit  8..11 : f >= {1,2,3,4}
//     r = c の玉が自陣の一番奥の段から何段前に出ているか (0..8。8なら敵陣の一番奥)
//     f = c の玉の、5筋からの距離 (0..4。4なら1筋か9筋)
//     玉がいないときは、その側の bit はすべて 0。
//
//   _l1hand (76bit) : 手番側を bit 0..37、相手側を bit 38..75 とし、それぞれ c の持ち駒の枚数 n について
//     bit  0..17 : 歩 n >= {1..18}
//     bit 18..21 : 香 n >= {1..4}
//     bit 22..25 : 桂 n >= {1..4}
//     bit 26..29 : 銀 n >= {1..4}
//     bit 30..33 : 金 n >= {1..4}
//     bit 34..35 : 角 n >= {1,2}
//     bit 36..37 : 飛 n >= {1,2}
//
//   _l1progressN (N-1 bit) : 進行度 v (0..255) の区間 b = min(v * N / 256, N - 1) について
//     bit k (0..N-2) : b >= k + 1
//
//   _l1pawnfile (18bit) : 手番側を bit 0..8、相手側を bit 9..17 とし、それぞれ
//     bit f (0..8) : 筋 f に c の歩 (成っていない歩) がある
//
//   _l1pawnrank (144bit) : 手番側を bit 0..71、相手側を bit 72..143 とし、それぞれ筋 f (0..8) について
//     bit f * 8 + k (k = 0..7) : 筋 f に c の歩があり、a >= k
//     a = その歩が c の自陣の一番奥の段から何段前に出ているか (0..7。先手なら九段目が 0、二段目が 7)
//     (k = 0 の bit は「歩がある」なので、_l1pawnfile と同じ内容を含む)
//
//   筋 f は、手番側から見た筋。(手番側も相手側の歩も、同じ向きで数える)
//     手番が先手なら f = 筋 - 1 (1筋が 0)、手番が後手なら f = 9 - 筋 (9筋が 0。盤を180度回した向き)
//   同じ筋に c の歩が2枚ある (二歩の) 局面では、進んでいるほうの歩を使う。
//
//   有効なグループを decl , kingpos , hand , progress , pawnfile , pawnrank の順に詰めて並べる。
//   🚀 評価時には bit を作らず、温度計の区間ごとの n (下から何個の bit が立っているか) だけを求める。
//      (区間の並びは sfnn_l1x.h の sfnn_l1x_segments() を参照。上の bit の定義と同じ順)
//      _l1decl の d , e は表引き、_l1pawnrank は筋ごとに 9 bit の列を取り出して求める。

// _l1decl の d から、d <= {20,15,12,10,8,6,4,3,2,1,0,-2} を満たす個数。(添字は clamp(d, -2, 21) + 2)
constexpr std::array<u8, 24> kDeclDCount = [] {
    constexpr int kD[12] = {20, 15, 12, 10, 8, 6, 4, 3, 2, 1, 0, -2};
    std::array<u8, 24> t{};
    for (int i = 0; i < 24; ++i)
    {
        int n = 0;
        for (int k = 0; k < 12; ++k)
            n += (i - 2 <= kD[k]);
        t[i] = u8(n);
    }
    return t;
}();
// _l1decl の e から、e <= {6,3,1,0} を満たす個数。(添字は clamp(e, 0, 7))
constexpr std::array<u8, 8> kDeclECount = {4, 3, 2, 2, 1, 1, 1, 0};

// _l1decl の片方の側の区間 (d , e) の n を書く。
inline u8* put_decl_side(u8* out, const Position& pos, Color c) {
    const Bitboard ef     = enemy_field(c);
    const int      camp   = (pos.pieces(c) & ef).popcount() - (pos.pieces(c, KING) & ef).popcount();
    const int      big    = (pos.pieces(c, BISHOP_HORSE, ROOK_DRAGON) & ef).popcount();
    const Hand     h      = pos.hand_of(c);
    const int      hand   = hand_count(h, PAWN) + hand_count(h, LANCE) + hand_count(h, KNIGHT)
                          + hand_count(h, SILVER) + hand_count(h, GOLD)
                          + (hand_count(h, BISHOP) + hand_count(h, ROOK)) * 5;
    const int      points = camp + big * 4 + hand;
    const int      d      = (c == BLACK ? 28 : 27) - points;
    const int      e      = 10 - camp;
    *out++ = kDeclDCount[std::clamp(d, -2, 21) + 2];
    *out++ = kDeclECount[std::clamp(e, 0, 7)];
    return out;
}

// _l1kingpos の片方の側の区間 (r , f) の n を書く。玉がいないときは 0 , 0。
inline u8* put_kingpos_side(u8* out, const Position& pos, Color c) {
    const Square ksq = pos.square<KING>(c);
    // 玉がいないときは SQ_NB。(is_ok(SQ_NB) は true なので、ここでは使わない)
    if (ksq >= SQ_NB)
    {
        *out++ = 0;
        *out++ = 0;
        return out;
    }
    const int rank = int(rank_of(ksq));  // 0 = 一段目
    const int file = int(file_of(ksq));  // 0 = 1筋
    *out++ = u8((c == BLACK) ? 8 - rank : rank);
    *out++ = u8(file >= 4 ? file - 4 : 4 - file);
    return out;
}

// _l1hand の片方の側の区間 (歩 , 香 , 桂 , 銀 , 金 , 角 , 飛) の n を書く。
inline u8* put_hand_side(u8* out, const Position& pos, Color c) {
    const Hand h = pos.hand_of(c);
    *out++ = u8(std::min(hand_count(h, PAWN), 18));
    *out++ = u8(std::min(hand_count(h, LANCE), 4));
    *out++ = u8(std::min(hand_count(h, KNIGHT), 4));
    *out++ = u8(std::min(hand_count(h, SILVER), 4));
    *out++ = u8(std::min(hand_count(h, GOLD), 4));
    *out++ = u8(std::min(hand_count(h, BISHOP), 2));
    *out++ = u8(std::min(hand_count(h, ROOK), 2));
    return out;
}

// c の歩 (成っていない歩) の、筋 file (0 = 1筋) ごとの a + 1 (歩がなければ 0)。
//   a = 自陣の一番奥の段から何段前に出ているか。(二歩なら進んでいるほう。行き所のない歩は 8)
//   Bitboard は 升 = 筋 × 9 + 段 で、1〜7筋が下位の u64 (升 0..62)、8〜9筋が上位の u64 (升 63..80)。
//   筋ごとに 9 bit の列 (bit r = r段目。0 = 一段目) を取り出して、
//   先手なら一番上 (段の小さいほう)、後手なら一番下 (段の大きいほう) の歩を見る。
inline void pawn_advance(const Position& pos, Color c, u8 adv1[9]) {
    const Bitboard b  = pos.pieces(c, PAWN);
    const u64      lo = b.extract64<0>();
    const u64      hi = b.extract64<1>();
    for (int file = 0; file < 9; ++file)
    {
        const u32 col = u32((file < 7 ? lo >> (9 * file) : hi >> (9 * (file - 7))) & 0x1FF);
        if (c == BLACK)
            adv1[file] = u8(col ? 9 - LSB32(col) : 0);  // a = 8 - 段
        else
            adv1[file] = u8(col ? MSB32(col) + 1 : 0);  // a = 段
    }
}

#if defined(NNUE_SFNN_L1PROGRESS_BUCKETS)
// 進行度の和 (Q16) を 0..255 にする。(BulletOu の shogi_sfnn_progress_0_to_255 と同じ)
// 境目は logit((i + 1) / 256) の Q16 。BulletOu の shogi_sfnn_progress_q16_thresholds() と同じ式で計算する。
inline int progress_0_to_255(i64 sum_q16) {
    static const auto thresholds = [] {
        std::array<i64, 255> t{};
        for (int i = 0; i < 255; ++i)
        {
            const double p = double(i + 1) / 256.0;
            t[i] = i64(std::round((std::log(p) - std::log(1.0 - p)) * 65536.0));
        }
        return t;
    }();
    return int(std::upper_bound(thresholds.begin(), thresholds.end(), sum_q16) - thresholds.begin());
}
#endif

// l1xの入力 (区間ごとの n) を、区間の並びの順に out に書く。
inline void write_counts(const Position& pos, [[maybe_unused]] const Network& network,
                         [[maybe_unused]] AccumulatorState* state, u8* out) {
    [[maybe_unused]] const Color stm = pos.side_to_move();
    [[maybe_unused]] u8* const   begin = out;
#if defined(NNUE_SFNN_L1DECL)
    out = put_decl_side(out, pos, stm);
    out = put_decl_side(out, pos, ~stm);
#endif
#if defined(NNUE_SFNN_L1KINGPOS)
    out = put_kingpos_side(out, pos, stm);
    out = put_kingpos_side(out, pos, ~stm);
#endif
#if defined(NNUE_SFNN_L1HAND)
    out = put_hand_side(out, pos, stm);
    out = put_hand_side(out, pos, ~stm);
#endif
#if defined(NNUE_SFNN_L1PROGRESS_BUCKETS)
    {
        constexpr int n = NNUE_SFNN_L1PROGRESS_BUCKETS;
        const int     v = progress_0_to_255(network.progress.sum_q16(pos, state));
        *out++          = u8(std::min(v * n / 256, n - 1));
    }
#endif
#if defined(NNUE_SFNN_L1PAWNFILE) || defined(NNUE_SFNN_L1PAWNRANK)
    // 筋は手番側から見た向き (手番が後手なら f = 8 - file)。手番側 , 相手側の順。
    for (const Color c : {stm, ~stm})
    {
        u8 adv1[9];
        pawn_advance(pos, c, adv1);
        for (int f = 0; f < 9; ++f)
        {
            const u8 a1 = adv1[stm == BLACK ? f : 8 - f];
#if defined(NNUE_SFNN_L1PAWNFILE)
            *out++ = u8(a1 != 0);
#else
            // 行き所のない歩 (a = 8) は、BulletOu と同じく 8 で頭打ちにする。(表の外を読まないように)
            *out++ = std::min(a1, u8(8));
#endif
        }
    }
#endif
    ASSERT_LV3(IndexType(out - begin) == NetworkArchitecture::kL1xSegments);
}

// 局面の l1x の入力を、NetworkArchitecture::propagate*() に渡す buffer に書いておく。
inline void set_inputs(const Position& pos, const Network& network, AccumulatorState* state, char* buffer) {
    u8 counts[NetworkArchitecture::kL1xSegments];
    write_counts(pos, network, state, counts);
    NetworkArchitecture::set_l1x_counts(buffer, counts);
}

} // namespace YaneuraOu::Eval::NNUE::L1x

#endif // defined(NNUE_SFNN_L1X)

#endif // defined(EVAL_SFNN)

#endif // NNUE_L1X_H_INCLUDED
