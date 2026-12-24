#ifndef MOVEPICK_LOG_H_INCLUDED
#define MOVEPICK_LOG_H_INCLUDED

// ---------------------------------------------------------------------------
//  指し手オーダリング学習用のログ出力 (MOVE_ORDER_LOG を define したときだけ有効)
//
//  quietな指し手をスコアリングしたノードのうち、サンプリングされたものについて
//    - スコアリング時点での各history値など(特徴量)を全quiet手ぶん
//    - そのノードの bestMove (= βカットを起こした手) が何番目だったか
//  をスレッドごとのバイナリファイルに書き出す。
//
//  実行時の設定は環境変数で行う。
//    MOVE_ORDER_LOG_DIR        出力先ディレクトリ (default ".")
//    MOVE_ORDER_LOG_RATE       対象ノードをログに残す確率 (default 0.02)
//    MOVE_ORDER_LOG_MIN_DEPTH  これ未満のdepthのノードは RATE の抽選をしない (default 3)
//    MOVE_ORDER_LOG_EXPLORE    1なら記録するノードではquiet手をランダムな順で探索する (default 1)
//    MOVE_ORDER_LOG_DEEP_DEPTH この depth 以上のノードは、追加でもう1回抽選する (default 0 = しない)
//    MOVE_ORDER_LOG_DEEP_RATE  その追加の抽選で記録する確率 (default 0)
//
//  深いノード用の追加の抽選 (DEEP_DEPTH / DEEP_RATE) :
//    1回のログ取りで、線形の係数用 (全 depth を一様に) と小型 MLP 用 (深いノードを多めに) の
//    両方のデータを集めるための仕組み。
//    まず全ノードを RATE で抽選し (ここで選ばれたノードは depth によらず一様)、
//    外れた深いノードだけをもう1回 DEEP_RATE で抽選する。2回目で選ばれたノードには FL_DEEP を付ける。
//      - fit_move_order.py / analyze_lgbm.py は FL_DEEP のノードを除くので、一様に取ったログと同じになる
//      - train_move_mlp.py は --min-depth >= DEEP_DEPTH なら FL_DEEP のノードも使う
//        (DEEP_DEPTH 以上のノードはどれも同じ確率 RATE + (1 - RATE) * DEEP_RATE で選ばれているので偏らない)
//
//  ⚠ EXPLORE=0 だと「現行のオーダリングで先に試された手」ほどβカットの手として
//     記録されやすくなり、学習結果が現行の並びの模倣に偏る。
//     ランダム順で探索すれば、カットできる手の中から偏りなく1つが選ばれる。
//     (記録ノードは全体の数%なので、ログ取り用ビルドの探索効率が少し落ちるだけ)
//
//  ファイル形式 (little endian, 1ノード = NodeHeader + MoveRec * n)
//    NodeHeader 16 bytes / MoveRec 44 bytes。fit_move_order.py がこの形式を読む。
//    (形式 v3 "MOL3"。v2 "MOL2" は MoveRec 40 bytes で価値の低い敵駒の利き (threat_from / threat_to) がない。
//     v1 "MOL1" は MoveRec 36 bytes で、さらに玉との距離もない)
//    v3 は、本家 10.00beta (79fe676) で quiet のスコアに入った「価値の低い敵駒の利き」の項に合わせたもの。
// ---------------------------------------------------------------------------

#if defined(MOVE_ORDER_LOG)

#include <cstdint>
#include <string>
#include <vector>

#include "log_writer.h"

namespace YaneuraOu {
namespace MoveOrderLog {

// 特徴量のインデックス。fit_move_order.py の FEAT_NAMES と順番を合わせること。
enum Feature : int {
    F_MAIN,     // mainHistory[us][move]
    F_PAWN,     // sharedHistory->pawn_entry(pos)[pc][to]
    F_CH0,      // continuationHistory[0][pc][to]
    F_CH1,
    F_CH2,
    F_CH3,
    F_CH4,      // 現行のスコアでは未使用。効くかどうかを見るために記録する。
    F_CH5,
    F_LOWPLY,   // lowPlyHistory[ply][move] (ply >= LOW_PLY_HISTORY_SIZE なら 0)
    F_CHECK,    // 王手になる && see_ge(-75)  (現行の王手ボーナスの条件。movepick.cpp の pass 2 と同じ)
    F_DROP,     // 駒打ちか
    F_PROMOTE,  // 成りか
    F_PT,       // 動かす駒の PieceType (成りなら成った後の駒)
    F_TORANK,   // 移動先の段 (手番側から見た relative_rank, 0..8)
    F_KDIST_THEM, // 移動先と敵玉の距離 (dist(), 0..8)
    F_KDIST_US,   // 移動先と自玉の距離 (dist(), 0..8)
    F_THREAT_FROM, // 移動元がより価値の低い敵駒の利きにあれば PieceValue[pt]、なければ 0 (駒打ちは 0)
                   //   (成りなら、利きは成る前の駒で調べ、値は成った後の駒の価値。movepick.cpp の pass 1 と同じ)
    F_THREAT_TO,   // 移動先がより価値の低い敵駒の利きにあれば PieceValue[pt]、なければ 0
                   //   現行のスコアには 20 * (F_THREAT_FROM - F_THREAT_TO) が入っている
    NF
};

constexpr uint32_t MAGIC = 0x334C4F4D;  // "MOL3"

enum Flags : uint16_t {
    FL_CUTOFF = 1,  // bestValue >= beta (βカット)
    FL_PV      = 2,  // PV node
    FL_EXPLORE = 4,  // このノードではquiet手をランダムな順で探索した
    FL_DEEP    = 8,  // RATE の抽選では外れ、深いノード用の追加の抽選 (DEEP_RATE) で選ばれた
};

#pragma pack(push, 1)
struct NodeHeader {
    uint32_t magic;
    uint16_t n;          // 記録したquiet手の数 (ttMoveは除外済み)
    int16_t  label;      // bestMove が moves[] の何番目か
    int16_t  depth;
    int16_t  ply;
    uint16_t moveCount;  // このノードのmove loopで数えた合法手の数 (ttMove・capture・枝刈りした手を含む。
                         // βカットならbestMoveまで、そうでなければ最後まで)
    uint16_t flags;
};
struct MoveRec {
    uint32_t move;       // Move::to_u32()
    int32_t  value;      // 現行の式で計算された m.value (検算用)
    int16_t  f[NF];
};
#pragma pack(pop)
static_assert(sizeof(NodeHeader) == 16, "NodeHeader size");
static_assert(sizeof(MoveRec) == 44, "MoveRec size");

struct Config {
    std::string dir;
    double      rate;
    int         minDepth;
    bool        explore;
    int         deepDepth;  // 0 なら追加の抽選をしない
    double      deepRate;
};

// 設定はプログラムの起動時に1回だけ読む。(理由は log_writer.h を参照)
inline const Config g_config = {BinLog::env_string("MOVE_ORDER_LOG_DIR", "."),
                                BinLog::env_double("MOVE_ORDER_LOG_RATE", 0.02),
                                BinLog::env_int("MOVE_ORDER_LOG_MIN_DEPTH", 3),
                                BinLog::env_int("MOVE_ORDER_LOG_EXPLORE", 1) != 0,
                                BinLog::env_int("MOVE_ORDER_LOG_DEEP_DEPTH", 0),
                                BinLog::env_double("MOVE_ORDER_LOG_DEEP_RATE", 0.0)};

inline const Config& config() { return g_config; }

// このノードを記録するか。deep には「深いノード用の追加の抽選で選ばれた」かを返す。
inline bool sample(int depth, bool& deep) {
    const Config& c = config();
    deep            = false;
    if (BinLog::paused())
        return false;
    if (depth >= c.minDepth && BinLog::uniform01() < c.rate)
        return true;
    if (c.deepDepth > 0 && depth >= c.deepDepth && BinLog::uniform01() < c.deepRate)
    {
        deep = true;
        return true;
    }
    return false;
}

// 1ノード分を書き出す。(スレッドごとに1ファイル moveorder_*.bin)
inline void write(const NodeHeader& h, const MoveRec* recs) {
    thread_local BinLog::Writer w("moveorder", config().dir);
    w.write(&h, sizeof(h));
    w.write(recs, sizeof(MoveRec) * h.n);
    w.end_record();
}

// サンプリングされたノードでだけ確保されるバッファ
struct NodeBuf {
    std::vector<MoveRec> moves;
    bool                 explore = false;
    bool                 deep    = false;  // FL_DEEP を付ける
};

}  // namespace MoveOrderLog
}  // namespace YaneuraOu

#endif  // defined(MOVE_ORDER_LOG)
#endif  // MOVEPICK_LOG_H_INCLUDED
