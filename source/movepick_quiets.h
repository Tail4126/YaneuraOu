#ifndef MOVEPICK_QUIETS_H_INCLUDED
#define MOVEPICK_QUIETS_H_INCLUDED

// ----------------------------------------------------------------------------
// 🚀 [高速化] quietな指し手の採点 (と、その学習用ログ)
//     (パッチ YaneuraOu-masterX-extra で追加したファイル。movepick.cpp だけがincludeする。
//      MovePickerのメンバー関数の実装で、宣言はmovepick.hにある)
//
// quietの採点は、(将棋では指し手の数が多いので)探索全体のなかでも重い処理である。
// 本家は1つのloopのなかでsee_ge()を呼び出すので、関数呼び出しをまたいで保持すべき値が多く、
// history tableのポインターなどが毎回stackに退避される。ここでは、
//   pass 1 : historyだけから決まるスコアを計算する。(関数呼び出しのない小さなloop)
//            王手になる升への移動(頻度は低い)は、候補として控えておく。
//   pass 2 : 控えておいた候補についてのみsee_ge()を呼び出して王手ボーナスを加算する。
// に分ける。スコアは本家と完全に同じ。
//
// ⚠ 本家がquietの採点の式や係数を変えたら、ここも合わせること。
//    (movepick.cppの本家の式は残してあるが、通常のビルドでは実行されないので、変わってもビルドは通ってしまう)
//    合っているかは、EXTRA_CPPFLAGS=-DQUIET_SCORE_CHECK でビルドしてbenchを実行すれば確かめられる。
//    本家の式とここの式の両方で採点して、1手でも違えばその局面と手を表示して終了する。
//    (tools/tests/engine/compare_bench.py に、このビルドのエンジンも渡せばよい)
// ⚠ 式を変えたら、スクリプト集の fit_move_order.py の CURRENT なども合わせること。
// ----------------------------------------------------------------------------

#include <cstdlib>
#include <vector>

#include "evaluate.h"
#include "misc.h"
#include "movepick.h"
#include "position.h"

namespace YaneuraOu {

// quietな指し手mlを採点して、curから順に書き込む。戻り値は、書き込んだ指し手の終端。
// threatByLesser[pt] : ptより価値の低い敵駒の利き (generate_and_score()で計算したもの)
template <typename Moves>
ExtMove* MovePicker::score_quiets(const Moves& ml, const Bitboard* threatByLesser) {
    using Eval::PieceValue;

    // 📝 本家のQ8の式は、各項が256の倍数なので / 256 で丸めが起きず、lowPlyHistoryの項も
    //     2048 * x / (256 * (1 + ply)) == 8 * x / (1 + ply) (0方向への切り捨て)なので、整数の形で書いても値は同じになる。
    //     学習した係数を使うときは、fit_move_order.py の出力で pass 1 / pass 2 を置き換える。

    // loop内で不変なものを先に取り出しておく。
    const Color us         = pos.side_to_move();
    const auto& mainHist   = (*mainHistory)[us];
    const auto& pawnHist   = sharedHistory->pawn_entry(pos);
    const auto& contHist0  = *continuationHistory[0];
    const auto& contHist1  = *continuationHistory[1];
    const auto& contHist2  = *continuationHistory[2];
    const auto& contHist3  = *continuationHistory[3];
    const auto& contHist5  = *continuationHistory[5];
    const bool  useLowPly  = ply < LOW_PLY_HISTORY_SIZE;
    const auto& lowPlyHist = (*lowPlyHistory)[useLowPly ? ply : 0];
    const int   lowPlyDiv  = 1 + ply;

    // 王手になる升への移動。(see_ge()の判定待ち)
    // 💡 rawは、王手ボーナスとlowPlyHistoryの項を加算する前のスコア。
    u16 checkIndex[MAX_MOVES];
    int checkRaw[MAX_MOVES];
    int checkCount = 0;

    ExtMove* const first = cur;
    ExtMove*       it    = first;

    // pass 1
    for (const Move move : ml)
    {
        ExtMove& m = *it++;
        m          = move;

        const Square    to = m.to_sq();
        const Piece     pc = pos.moved_piece(m);
        const PieceType pt = type_of(pc);

        // 各種の履歴テーブル。
        int v =  2 * int(mainHist[m.raw()])
              +  2 * int(pawnHist[pc][to])
              +      int(contHist0[pc][to])
              +      int(contHist1[pc][to])
              +      int(contHist2[pc][to])
              +      int(contHist3[pc][to])
              +      int(contHist5[pc][to]);

        // より価値の低い敵駒の利きから逃げる手にボーナス、その利きへ移動する手にペナルティ。
        // 打ち手には移動元がない。成りは移動元の元の駒と移動先の成駒を別々に扱う。
        const bool fromThreatened =
          !m.is_drop() && bool(threatByLesser[type_of(pos.piece_on(m.from_sq()))] & m.from_sq());
        const bool toThreatened = bool(threatByLesser[pt] & to);
        v += PieceValue[pt] * 20 * (int(fromThreatened) - int(toThreatened));

        // 王手になる升への移動なら、あとでsee_ge()を調べる。
        // 💡 lowPlyHistoryの項はintの加算なので、加算順が変わっても結果は同じ。
        if (pos.check_squares(pt) & to)
        {
            checkIndex[checkCount] = u16(&m - first);
            checkRaw[checkCount]   = v;
            ++checkCount;
        }

        if (useLowPly)
            v += 8 * lowPlyHist[m.raw()] / lowPlyDiv;

        m.value = v;
    }

    // pass 2 : SEEの条件を満たす王手にボーナスを加える。
    for (int i = 0; i < checkCount; ++i)
    {
        ExtMove& m = first[checkIndex[i]];
        if (pos.see_ge(m, -75))
        {
            int v = checkRaw[i] + 16384;
            if (useLowPly)
                v += 8 * lowPlyHist[m.raw()] / lowPlyDiv;
            m.value = v;
        }
    }

    return it;
}

// QUIET_SCORE_CHECK用 : 本家の式で採点した [cur, end) を score_quiets() で採点し直して、同じになるか確かめる。
template <typename Moves>
void MovePicker::check_quiet_scores(const Moves& ml, const Bitboard* threatByLesser, const ExtMove* end) {
    const std::vector<ExtMove> expected(static_cast<const ExtMove*>(cur), end);
    const ExtMove* const       last = score_quiets(ml, threatByLesser);
    bool                       ok   = last == end;
    for (size_t i = 0; ok && i < expected.size(); ++i)
        if (cur[i].to_u32() != expected[i].to_u32() || cur[i].value != expected[i].value)
        {
            sync_cout << "info string Error! : QUIET_SCORE_CHECK : move " << Move(expected[i]) << " upstream "
                      << expected[i].value << " fast " << cur[i].value << " ply " << ply << " sfen " << pos.sfen()
                      << sync_endl;
            ok = false;
        }
    if (!ok)
    {
        sync_cout << "info string Error! : QUIET_SCORE_CHECK failed. update movepick_quiets.h" << sync_endl;
        std::_Exit(EXIT_FAILURE);
    }
}

#if defined(MOVE_ORDER_LOG)

// このノードを記録するかを抽選し、記録するならバッファを確保する。quietを採点する前に呼び出す。
// (log_quiets()がこのバッファにquiet手の特徴量を書き込み、search()の末尾でlog_result()が1ノード分をファイルに書き出す)
inline void MovePicker::start_quiet_log() {
    bool deep;
    if (MoveOrderLog::sample(depth, deep))
    {
        logBuf          = std::make_unique<MoveOrderLog::NodeBuf>();
        logBuf->explore = MoveOrderLog::config().explore;
        logBuf->deep    = deep;
    }
}

// 採点の済んだquiet [first, last) について、採点時点の各項を記録する。
inline void MovePicker::log_quiets(ExtMove* first, ExtMove* last, const Bitboard* threatByLesser) {
    using Eval::PieceValue;
    if (!logBuf)
        return;

    const Color us = pos.side_to_move();
    for (ExtMove* p = first; p != last; ++p)
    {
        ExtMove&        m  = *p;
        const Square    to = m.to_sq();
        const Piece     pc = pos.moved_piece(m);
        const PieceType pt = type_of(pc);

        // ttMoveは必ず最初に返されるので、オーダリングの対象外として除外。
        if (m != ttMove)
        {
            using namespace MoveOrderLog;
            MoveRec r;
            r.move      = m.to_u32();
            r.value     = m.value;
            r.f[F_MAIN] = int16_t(int((*mainHistory)[us][m.raw()]));
            r.f[F_PAWN] = int16_t(int(sharedHistory->pawn_entry(pos)[pc][to]));
            for (int i = 0; i < 6; ++i)
                r.f[F_CH0 + i] = int16_t(int((*continuationHistory[i])[pc][to]));
            r.f[F_LOWPLY]  = ply < LOW_PLY_HISTORY_SIZE ? int16_t(int((*lowPlyHistory)[ply][m.raw()])) : 0;
            r.f[F_CHECK]   = int16_t((pos.check_squares(pt) & to) && pos.see_ge(m, -75));
            r.f[F_DROP]    = int16_t(m.is_drop());
            r.f[F_PROMOTE] = int16_t(m.is_promote());
            r.f[F_PT]      = int16_t(pt);
            r.f[F_TORANK]  = int16_t(relative_rank(us, rank_of(to)));
            r.f[F_KDIST_THEM] = int16_t(dist(to, pos.square<KING>(~us)));
            r.f[F_KDIST_US]   = int16_t(dist(to, pos.square<KING>(us)));
            // より価値の低い敵駒の利き (pass 1 と同じ判定)。PieceValue[pt] を掛けた値で記録する。
            const bool fromThreatened =
              !m.is_drop() && bool(threatByLesser[type_of(pos.piece_on(m.from_sq()))] & m.from_sq());
            const bool toThreatened = bool(threatByLesser[pt] & to);
            r.f[F_THREAT_FROM] = int16_t(fromThreatened ? PieceValue[pt] : 0);
            r.f[F_THREAT_TO]   = int16_t(toThreatened ? PieceValue[pt] : 0);
            logBuf->moves.push_back(r);
        }

        // 探索順をランダムにする。(記録するノードのみ)
        // 正の値にしておけば、全quiet手がGOOD_QUIETとしてソート対象になる。
        if (logBuf->explore)
            m.value = int(BinLog::rand64() & 0xFFFFF);
    }
}

// bestMoveが、採点したquiet手の中にあれば1ノード分を書き出す。
// (bestMoveがttMoveやcaptureだった場合は記録しない)
//   best     : このノードのbestMove
//   cutoff   : bestValue >= beta か
//   pv       : PvNodeか
//   moveCount: このノードのmove loopで数えた合法手の数 (βカットならbestMoveまで)
void MovePicker::log_result(Move best, bool cutoff, bool pv, int moveCount) {
    if (!logBuf)
        return;

    auto& mv    = logBuf->moves;
    int   label = -1;
    for (size_t i = 0; i < mv.size(); ++i)
        if (mv[i].move == best.to_u32())
        {
            label = int(i);
            break;
        }

    if (label >= 0)
    {
        using namespace MoveOrderLog;
        NodeHeader h;
        h.magic     = MAGIC;
        h.n         = uint16_t(mv.size());
        h.label     = int16_t(label);
        h.depth     = int16_t(depth);
        h.ply       = int16_t(ply);
        h.moveCount = uint16_t(moveCount);
        h.flags     = uint16_t((cutoff ? FL_CUTOFF : 0) | (pv ? FL_PV : 0)
                               | (logBuf->explore ? FL_EXPLORE : 0) | (logBuf->deep ? FL_DEEP : 0));
        write(h, mv.data());
    }
    logBuf.reset();
}
#endif // defined(MOVE_ORDER_LOG)

} // namespace YaneuraOu

#endif // MOVEPICK_QUIETS_H_INCLUDED
