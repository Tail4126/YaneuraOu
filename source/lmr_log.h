#ifndef LMR_LOG_H_INCLUDED
#define LMR_LOG_H_INCLUDED

// ---------------------------------------------------------------------------
//  LMR (Late Move Reductions) の判断のログ出力 (LMR_LOG を define したときだけ有効)
//
//  search() の Step 18 で、深さを削って探索する (depth >= 2 && moveCount > 1) 指し手のうち、
//  抽選で選ばれたものについて
//    - 削減量を決めるのに使われる特徴量 (depth、moveCount、ノードの種類、置換表、history など)
//    - 計算された削減量 r (1024 倍) と、削った深さ d
//    - 結果: 削った探索が fail high したか、深さを戻した探索 (re-search) の結果、
//            (ORACLE のとき) 削らずに探索したらどうだったか
//  をスレッドごとのバイナリファイルに書き出す。解析は analyze_lmr.py。
//
//  実行時の設定は環境変数で行う (gen_logs.py の --lmr-* で指定できる)。
//    LMR_LOG_DIR        出力先ディレクトリ (default ".")
//    LMR_LOG_RATE       LMR の判断を記録する確率 (default 0.01)
//    LMR_LOG_MIN_DEPTH  これ未満の depth のノードの判断は記録しない (default 2)
//    LMR_LOG_ORACLE     1 なら、記録する判断で「削らずに (newDepth で) 探索したら fail high したか」も調べる
//                       (default 0)。削った探索が fail low した手は普通は深さを戻して探索しないので、
//                       「削ったせいで良い手を見逃したか」はこれがないとわからない。
//                       ⚠ 調べるための探索を追加で行うので、探索の結果 (指し手・ノード数) が変わる。
//                          (置換表や history が変わるため)
//                       追加の探索の中では、LMR の判断も指し手の並べ替え (MOVE_ORDER_LOG) も記録しない。
//                       通常の探索には無い局面なので、混ざると記録が偏るため (2026-12-24 より前の版は混ざっていた)。
//
//  ORACLE=0 なら探索の結果は通常のビルドと同じ (抽選と書き出しをするだけ)。
//
//  ファイル形式 (little endian)
//    先頭に FileHeader 16 bytes、そのあと Rec (96 bytes) が並ぶ。
// ---------------------------------------------------------------------------

#if defined(LMR_LOG)

#include <algorithm>
#include <cstdint>
#include <string>

#include "log_writer.h"

namespace YaneuraOu {
namespace LmrLog {

constexpr uint32_t MAGIC   = 0x31524D4C;  // "LMR1"
constexpr uint32_t VERSION = 1;

// ノードと指し手の性質 (Rec::flags)。analyze_lmr.py の FLAG_NAMES と順番を合わせること。
enum Flags : uint32_t {
    F_PV         = 1u << 0,   // PvNode
    F_CUT        = 1u << 1,   // cutNode
    F_ALL        = 1u << 2,   // allNode (!PvNode && !cutNode)
    F_TTPV       = 1u << 3,   // ss->ttPv
    F_IMPROVING  = 1u << 4,   // improving
    F_TTMOVE     = 1u << 5,   // 置換表の指し手がある (ttData.move)
    F_IS_TTMOVE  = 1u << 6,   // この手が置換表の指し手
    F_TTCAPTURE  = 1u << 7,   // 置換表の指し手が駒を取る手
    F_TTV_GT_A   = 1u << 8,   // 置換表の値が有効で alpha より大きい
    F_TTD_GE_D   = 1u << 9,   // 置換表の深さ >= depth
    F_CAPTURE    = 1u << 10,  // この手が駒を取る手
    F_CHECK      = 1u << 11,  // この手が王手
    F_SEEKMATE   = 1u << 12,  // 詰み探索モード (seekMate)
    F_EXCLUDED   = 1u << 13,  // singular extension の検証探索の中 (excludedMove がある)
    F_DROP       = 1u << 14,  // 駒打ち
    F_PROMOTE    = 1u << 15,  // 成り
    F_CHILD_CUT1 = 1u << 16,  // (ss + 1)->cutoffCnt > 1
    F_CHILD_CUT2 = 1u << 17,  // (ss + 1)->cutoffCnt > 2
};

// 結果 (Rec::result)
enum Result : uint16_t {
    R_REDUCED_FH  = 1u << 0,  // 削った探索が fail high (value > alpha) した → 深さを戻す判断へ
    R_RESEARCHED  = 1u << 1,  // 深さを戻して探索し直した (newDepth > d)
    R_RESEARCH_FH = 1u << 2,  // 探索し直した結果も fail high
    R_ORACLE      = 1u << 3,  // 「削らずに探索した結果」がわかっている (ORACLE か、newDepth 以上で探索し直した)
    R_ORACLE_FH   = 1u << 4,  // 削らずに探索したら fail high
    R_FINAL_GT_A  = 1u << 5,  // この手の最終的な値が alpha より大きい (PV ノードの探索し直しも含む)
    R_STOPPED     = 1u << 6,  // 途中で探索が止められた (値は信用できない)
};

#pragma pack(push, 1)
struct FileHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t recSize;
    uint32_t reserved;
};
struct Rec {
    uint32_t move;          // Move::to_u32()
    uint32_t flags;         // Flags
    int16_t  depth;         // このノードの depth
    int16_t  newDepth;      // 延長を足した、削る前の子の深さ
    int16_t  extension;     // 延長 (singular extension など)
    int16_t  d;             // 削った探索の深さ
    int16_t  ply;           // ss->ply
    int16_t  rootDepth;
    int16_t  moveCount;
    uint8_t  movedPt;       // 動かす駒の PieceType (成りなら成る前)
    uint8_t  capturedPt;    // 取る駒の PieceType (取らないなら 0)
    int32_t  rReduction;    // reduction(improving, depth, moveCount) の値 (1024 倍)
    int32_t  rStart;        // Step 18 に入る前の r (PvNode / ttPv の補正のあと)
    int32_t  rFinal;        // Step 18 で計算し終えた r (これで d を決める)
    int32_t  statScore;     // ss->statScore
    int32_t  mainHist;      // quiet: mainHistory[us][move]           capture: 0
    int32_t  contHist0;     // quiet: (*contHist[0])[pc][to]          capture: 0
    int32_t  contHist1;     // quiet: (*contHist[1])[pc][to]          capture: 0
    int32_t  captHist;      // capture: captureHistory[...]            quiet: 0
    int32_t  correction;    // correctionValue
    int16_t  eval;          // ss->staticEval を補正した eval (このノードの eval 変数)
    int16_t  alpha;
    int16_t  beta;
    int16_t  childCutoff;   // (ss + 1)->cutoffCnt (Step 18 の時点)
    int16_t  valueReduced;  // 削った探索の値 (このノードの手番から見た値)
    int16_t  valueResearch; // 探索し直した値 (しなかったら valueReduced)
    int16_t  valueOracle;   // 削らずに探索した値 (R_ORACLE がなければ 0)
    int16_t  valueFinal;    // この手の最終的な値
    int16_t  researchDepth; // 探索し直した深さ (しなかったら 0)
    uint16_t result;        // Result
    uint32_t nodesReduced;  // 削った探索のノード数
    uint32_t nodesOracle;   // ORACLE の探索のノード数 (しなかったら 0)
    uint32_t nodeStart;     // この判断の時点での、このスレッドのノード数 (下位 32 bit)
    uint32_t oracleStart;   // ORACLE の探索を始めた時点での、このスレッドのノード数 (しなかったら 0)
                            // (この 2 つは 2026-12-24 から。前は予約欄で 0。形式の版は 1 のまま)
};
#pragma pack(pop)
static_assert(sizeof(FileHeader) == 16, "FileHeader size");
static_assert(sizeof(Rec) == 96, "Rec size");

struct Config {
    std::string dir;
    double      rate;
    int         minDepth;
    bool        oracle;
};

// 設定はプログラムの起動時に 1 回だけ読む (理由は log_writer.h を参照)。
inline const Config g_config = {BinLog::env_string("LMR_LOG_DIR", "."), BinLog::env_double("LMR_LOG_RATE", 0.01),
                                BinLog::env_int("LMR_LOG_MIN_DEPTH", 2), BinLog::env_int("LMR_LOG_ORACLE", 0) != 0};

inline const Config& config() { return g_config; }

inline int16_t clamp16(int v) { return int16_t(v < -32768 ? -32768 : v > 32767 ? 32767 : v); }

// 1 つの判断の記録。search() の Step 18 で start() し、特徴量を rec に入れ、そのあとの結果を順に渡す。
class Recorder {
   public:
    Rec rec;

    // この判断を記録するかを抽選する。newDepth : 削る前の深さ
    bool start(int depth, int newDepth_, uint64_t nodes) {
        const Config& c = config();
        on = depth >= c.minDepth && !BinLog::paused() && BinLog::uniform01() < c.rate;
        if (on)
        {
            rec           = Rec{};
            newDepth      = newDepth_;
            nodes0        = nodes;
            rec.nodeStart = uint32_t(nodes);
        }
        return on;
    }

    // 削った探索 (深さ d) の結果
    void reduced(int value, int alpha, int d, uint64_t nodes) {
        if (!on)
            return;
        rec.valueReduced  = clamp16(value);
        rec.valueResearch = clamp16(value);
        rec.nodesReduced  = nodes_since(nodes0, nodes);
        if (value > alpha)
            rec.result |= R_REDUCED_FH;
        // 削らなかった (延長した) なら、この探索の結果が「削らずに探索した結果」
        if (d >= newDepth)
            set_oracle(value, alpha);
    }

    // 深さを戻した (researchDepth にした) 探索の結果
    void researched(int value, int alpha, int researchDepth) {
        if (!on)
            return;
        rec.result |= R_RESEARCHED | (value > alpha ? R_RESEARCH_FH : 0);
        rec.valueResearch = clamp16(value);
        rec.researchDepth = clamp16(researchDepth);
        if (researchDepth >= newDepth && !(rec.result & R_ORACLE))
            set_oracle(value, alpha);
    }

    // 「削らずに探索した結果」がまだわかっていなければ、search(newDepth) で調べる。(LMR_LOG_ORACLE = 1 のとき)
    // search : 深さを受け取って探索し、その値を返す関数。count : このスレッドのノード数を返す関数
    template <typename Search, typename Count>
    void oracle(int alpha, bool stopped, Search search, Count nodeCount) {
        if (!on || !config().oracle || (rec.result & R_ORACLE) || stopped)
            return;
        const uint64_t n0 = nodeCount();
        rec.oracleStart   = uint32_t(n0);
        int value;
        {
            BinLog::Pause pause;
            value = search(newDepth);
        }
        set_oracle(value, alpha);
        rec.nodesOracle = nodes_since(n0, nodeCount());
    }

    // この手の最終的な値を入れて、書き出す。
    void finish(int value, int alpha, bool stopped) {
        if (!on)
            return;
        rec.valueFinal = clamp16(value);
        if (value > alpha)
            rec.result |= R_FINAL_GT_A;
        if (stopped)
            rec.result |= R_STOPPED;
        write(rec);
    }

   private:
    static uint32_t nodes_since(uint64_t from, uint64_t to) {
        return uint32_t(std::min<uint64_t>(to - from, 0xFFFFFFFFu));
    }
    void set_oracle(int value, int alpha) {
        rec.result |= R_ORACLE | (value > alpha ? R_ORACLE_FH : 0);
        rec.valueOracle = clamp16(value);
    }
    // スレッドごとに 1 ファイル (lmr_*.bin)
    static void write(const Rec& r) {
        static constexpr FileHeader h{MAGIC, VERSION, uint32_t(sizeof(Rec)), 0};
        thread_local BinLog::Writer w("lmr", config().dir,
                                      std::string(reinterpret_cast<const char*>(&h), sizeof(h)));
        w.write(&r, sizeof(r));
        w.end_record();
    }

    bool     on       = false;
    int      newDepth = 0;
    uint64_t nodes0   = 0;
};

}  // namespace LmrLog
}  // namespace YaneuraOu

#endif  // defined(LMR_LOG)

#endif  // LMR_LOG_H_INCLUDED
