// 探索木の局面の収集 SearchTreeSampleMode=DepthLeaf。(パッチ YaneuraOu-masterX-SearchTreeSample で追加したファイル)
// yaneuraou-search.cpp だけが使う。Random (本家の収集) は yaneuraou-search.cpp の SearchTreeSampler のまま。
//
//   "go depth N" の探索の最後の反復で、root から N 手目 (ss->ply == N) に来て、探索が静的評価値を求めた局面
//   (王手の局面、singular extension の検証探索、置換表で打ち切った局面、1 手詰めを見つけた局面は除く) から、
//   1 回の探索につき最大 SearchTreeSamplePerSearch 局面を無作為に選んで書き出す (0 なら全部)。
//   その探索で書き出すかどうかを確率 SearchTreeSampleRate で決める。
//   メインスレッドの探索だけが対象。評価値はその局面の静的評価値 (探索が求めた値をそのまま使う)。
//   depth を指定しない go (nodes / 時間) では何も書き出さない。
//
//   候補の絞り込みと選び方:
//     SearchTreeSampleMaxStatic : 静的評価値の絶対値がこれを超える局面は候補にしない (0 なら制限なし)
//     SearchTreeSampleQuiet     : 手番側に得をする駒取り (SEE > 0 の駒を取る手) がある局面は候補にしない
//     SearchTreeSampleWeight    : Uniform = 候補から一様に選ぶ。
//                                 Balanced = 勝率 p = sigmoid(静的評価値 / SearchTreeSampleBalanceScale) として、
//                                 p(1 - p) に比例する重みで選ぶ (形勢が互角に近い局面ほど選ばれやすい)
//     SearchTreeSampleRoot      : All = root のどの手の先の局面も候補にする。
//                                 BestMove = 最後に bestmove にした root の手の先の局面だけから選ぶ
//                                 (root の手ごとに別々に選んでおき、bestmove の手のものだけを書き出す)
//     SearchTreeSampleSeed      : 選ぶときの乱数の種。0 = 探索ごとに時刻から作る。
//                                 1 以上 = 種・root の局面・手数・深さから作る (同じ探索なら同じ局面を選ぶ)

#ifndef TREE_LEAF_SAMPLER_H_INCLUDED
#define TREE_LEAF_SAMPLER_H_INCLUDED

#include "../../config.h"

#if defined(ENABLE_SEARCH_TREE_SAMPLING) && !STOCKFISH && (defined(EVAL_NNUE) || defined(EVAL_SFNN))

// yaneuraou-search.cpp の探索に、このファイルの呼び出しを入れるかどうか。
#define USE_TREE_LEAF_SAMPLER

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "../../extra/sfen_packer.h"
#include "../../misc.h"
#include "../../movegen.h"
#include "../../position.h"
#include "../../types.h"
#include "../../usioption.h"

namespace YaneuraOu::TreeLeaf {

class Sampler;

// 探索の各ノードで見るので、ポインタをたどらずに済むよう別に持つ。
// 候補にする ply (使わないときは -1)。
static thread_local int leafPly = -1;
// search() が残り深さが尽きて qsearch() を呼んだ N 手目の局面の key。qsearch() の中で駒を取り合って
// N 手目に来た局面 (静止探索の木の局面) と区別するのに使う。
static thread_local Key qsearchKey{};
// 収集中の Sampler (leafPly が -1 でないときだけ使う)。
static thread_local Sampler* active = nullptr;

inline bool enabled(const OptionsMap& options) { return options["SearchTreeSampleMode"] == "DepthLeaf"; }

// この ply の局面が、最後の反復の N 手目の局面か。
inline bool is_leaf(int ply, int rootDepth) { return ply == leafPly && rootDepth == leafPly; }

// 1 回の探索で、書き出す局面を選ぶ。メインスレッドだけが作る。
class Sampler {
   public:
    Sampler(const OptionsMap& options, const Position& rootPos, int depth) :
        path(std::string(options["SearchTreeSampleFile"])),
        perSearch(int(options["SearchTreeSamplePerSearch"])),
        maxStatic(int(options["SearchTreeSampleMaxStatic"])),
        quietOnly(bool(options["SearchTreeSampleQuiet"])),
        balanced(options["SearchTreeSampleWeight"] == "Balanced"),
        balanceScale(int(options["SearchTreeSampleBalanceScale"])),
        bestRootOnly(options["SearchTreeSampleRoot"] == "BestMove"),
        rng(initial_rng(u64(int(options["SearchTreeSampleSeed"])), rootPos, depth)) {

        const double rate = parse_rate(options["SearchTreeSampleRate"]);
        if (rate <= 0 || path.empty())
            return;
        if (depth <= 0)
        {
            static bool reported = false;  // メインスレッドだけが来る
            if (!reported)
                sync_cout << "info string SearchTreeSampleMode DepthLeaf needs go depth (nothing is written)" << sync_endl;
            reported = true;
            return;
        }
        // この探索で書き出すかどうかを確率 rate で決める (rate == 1 なら必ず)。
        if (rate < 1.0 && next_double() >= rate)
            return;
        if (!std::ofstream(path, std::ios::binary | std::ios::app))
        {
            sync_cout << "info string cannot open SearchTreeSampleFile: " << path << sync_endl;
            return;
        }
        leafPly    = depth;
        qsearchKey = Key{};  // 前の探索の key を残さない
        active     = this;
    }
    ~Sampler() { stop(); }
    Sampler(const Sampler&)            = delete;
    Sampler& operator=(const Sampler&) = delete;

    // 選んだ局面を書き出して、収集を終える。bestmove を出す直前に呼ぶ
    // (bestmove を受け取った側が、すぐにファイルを読んだりエンジンを止めたりしてもよいように)。
    //   bestMove : bestmove にする root の手。探索しなかった (宣言勝ち・定跡など) ときは Move::none()。
    void finish(Move bestMove) {
        if (active != this)
            return;
        stop();
        const auto it = reservoirs.find(bestRootOnly ? bestMove.to_u16() : u16(0));
        if ((bestRootOnly && !bestMove) || it == reservoirs.end() || it->second.empty())
            return;
        std::vector<PsvRecord> records;
        records.reserve(it->second.size());
        for (const auto& c : it->second)
            records.push_back(c.record);
        std::ofstream out(path, std::ios::binary | std::ios::app);
        if (out)
        {
            out.write(reinterpret_cast<const char*>(records.data()), std::streamsize(records.size() * sizeof(PsvRecord)));
            out.close();
        }
        if (!out)
            sync_cout << "info string failed to write SearchTreeSampleFile: " << path << sync_endl;
    }

    // N 手目の局面を候補にする。value はその局面の静的評価値 (補正前)。rootMove は、この局面に来た root の手。
    //   重み w の候補から K 個を選ぶのに、重み付きの reservoir sampling (Efraimidis-Spirakis の A-Res) を使う。
    //   候補ごとに u (0 < u <= 1 の一様乱数) から key = log(u) / w を作り、key の大きい K 個を残す。
    //   (w がどれも同じなら、一様に K 個を選ぶのと同じ)
    void add(const Position& pos, Value value, Move rootMove) {
        // BestMove では root の手ごとに候補を分ける (別の root の手から同じ局面に来たときは、それぞれの候補にする)。
        const u16 root = bestRootOnly ? rootMove.to_u16() : u16(0);
        // 同じ局面 (aspiration の再探索などで何度も来る) は、初めの 1 回だけを候補にする。
        // (何度も来た局面ほど選ばれやすくならないように、選ばなかった局面も覚えておく)
        if (!seenKeys.insert(pos.key() ^ (u64(root) * GOLDEN)).second)
            return;
        // 静的評価値が大きすぎる局面 (あとで psv_rescore --max-static で捨てる局面)
        if (maxStatic > 0 && std::abs(int(value)) > maxStatic)
            return;
        // 手番側に得をする駒取りがある (駒の取り合いの途中の) 局面
        if (quietOnly && has_winning_capture(pos))
            return;

        std::vector<Candidate>& reservoir = reservoirs[root];
        if (perSearch == 0)
        {
            reservoir.push_back({0.0, make_record(pos, value)});
            return;
        }
        const double u = 1.0 - next_double();            // (0, 1]
        const double k = std::log(u) / weight(value);  // (-inf, 0]
        // reservoir は key の小さいものが先頭の heap (上限が大きくても 1 候補あたり O(log K))。
        const auto greaterKey = [](const Candidate& a, const Candidate& b) { return a.k > b.k; };
        if (reservoir.size() < usize(perSearch))
        {
            reservoir.push_back({k, make_record(pos, value)});
            std::push_heap(reservoir.begin(), reservoir.end(), greaterKey);
        }
        else if (k > reservoir.front().k)
        {
            std::pop_heap(reservoir.begin(), reservoir.end(), greaterKey);
            reservoir.back() = {k, make_record(pos, value)};
            std::push_heap(reservoir.begin(), reservoir.end(), greaterKey);
        }
    }

   private:
    static constexpr u64 GOLDEN = 0x9e3779b97f4a7c15ULL;

    struct Candidate {
        double    k = 0;  // 重み付きの reservoir sampling の key (大きいものを残す)
        PsvRecord record{};
    };

    void stop() {
        if (active == this)
        {
            leafPly = -1;
            active  = nullptr;
        }
    }

    // splitmix64
    static u64 mix(u64 z) {
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }
    double next_double() {
        rng += GOLDEN;
        return double(mix(rng) >> 11) * (1.0 / 9007199254740992.0);
    }
    static u64 initial_rng(u64 seed, const Position& rootPos, int depth) {
        if (seed == 0)
            return u64(std::chrono::steady_clock::now().time_since_epoch().count()) ^ GOLDEN;
        return mix(mix(mix(seed * GOLDEN) ^ rootPos.key()) ^ (u64(rootPos.game_ply()) << 32 | u64(depth)));
    }

    // SearchTreeSampleRate。0.0 〜 1.0 の数でなければ、知らせて 0 を返す。
    static double parse_rate(const std::string& text) {
        char* end = nullptr;
        errno     = 0;
        const double rate = std::strtod(text.c_str(), &end);
        // -ffast-math でも NaN / Inf を確実に拒否する。
        u64 bits;
        static_assert(sizeof(bits) == sizeof(rate));
        std::memcpy(&bits, &rate, sizeof(rate));
        const bool nonFinite = (bits & 0x7ff0000000000000ULL) == 0x7ff0000000000000ULL;
        if (!text.empty() && end != text.c_str() && !*end && errno != ERANGE && !nonFinite && rate >= 0.0 && rate <= 1.0)
            return rate;
        sync_cout << "info string invalid SearchTreeSampleRate (expected 0.0 to 1.0)" << sync_endl;
        return 0;
    }

    double weight(Value value) const {
        if (!balanced)
            return 1.0;
        // p(1 - p)。最大は p = 0.5 の 0.25。
        // (-ffast-math でも inf を作らないよう、指数を ±50 に収める。|x| = 50 で約 2e-22)
        const double x = std::clamp(double(value) / double(balanceScale), -50.0, 50.0);
        const double p = 1.0 / (1.0 + std::exp(-x));
        return std::max(p * (1.0 - p), 1e-30);
    }

    // 手番側に、SEE が 0 より大きい (駒の交換で得をする) 合法な駒を取る手があるか。
    static bool has_winning_capture(const Position& pos) {
        for (const auto& m : MoveList<CAPTURES>(pos))
            if (pos.see_ge(m, 1) && pos.legal(m))
                return true;
        return false;
    }

    static PsvRecord make_record(const Position& pos, Value value) {
        PsvRecord record{};
        pos.sfen_pack(record.sfen);
        record.score       = s16(std::clamp(int(value), int((std::numeric_limits<s16>::min)()),
                                            int((std::numeric_limits<s16>::max)())));
        record.move        = 0;  // MOVE_NONE: この局面の探索結果ではない。
        record.gamePly     = u16(std::clamp(pos.game_ply(), 0, int((std::numeric_limits<u16>::max)())));
        record.game_result = 0;  // 対局結果は不明。PSV互換のため引き分け値を用いる。
        return record;
    }

    const std::string path;
    const int         perSearch;     // SearchTreeSamplePerSearch (0 なら全部)
    const int         maxStatic;     // SearchTreeSampleMaxStatic (0 なら制限なし)
    const bool        quietOnly;     // SearchTreeSampleQuiet
    const bool        balanced;      // SearchTreeSampleWeight=Balanced
    const int         balanceScale;  // SearchTreeSampleBalanceScale
    const bool        bestRootOnly;  // SearchTreeSampleRoot=BestMove
    u64               rng;

    // 残している候補。BestMove では root の手ごと、All では 0 にまとめる。
    std::unordered_map<u16, std::vector<Candidate>> reservoirs;
    // この探索で候補として見た局面 (BestMove では root の手と組にした key)
    std::unordered_set<Key> seenKeys;
};

}  // namespace YaneuraOu::TreeLeaf

#endif // defined(ENABLE_SEARCH_TREE_SAMPLING) && !STOCKFISH && (defined(EVAL_NNUE) || defined(EVAL_SFNN))

#endif // TREE_LEAF_SAMPLER_H_INCLUDED
