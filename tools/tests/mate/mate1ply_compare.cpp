// Mate::mate_1ply() (パッチ適用後) と本家の mate_1ply() が、同じ手を返すかを比べる。
// mate1ply_compare.py が、このファイルを main.cpp の代わりにしてビルドする。
// mate1ply_upstream.inc は、本家の mate1ply_without_effect.cpp の namespace を MateUpstream に変えたもの。
#include "attacks.h"
#include "bitboard.h"
#include "mate/mate.h"
#include "movegen.h"
#include "position.h"

namespace YaneuraOu::MateUpstream {
void init_mate_1ply();
template<Color Us> SYSV_ABI Move mate_1ply_imp(const Position& pos);
Move mate_1ply(const Position& pos);
}
#include "mate1ply_upstream.inc"

#include <cstdlib>
#include <iostream>
#include <memory>
#include <random>
#include <string>

using namespace YaneuraOu;

namespace {

using Random = std::mt19937_64;

// 駒をでたらめに置いた局面。(二歩や、玉が取れる局面も含む。玉が取れるかは呼び出し元で調べる)
std::string random_sfen(Random& random) {
    struct Kind { char name; int count, dead_ranks; bool promotable; };
    const Kind kinds[] = {{'P', 18, 1, true}, {'L', 4, 1, true}, {'N', 4, 2, true}, {'S', 4, 0, true},
                          {'G', 4, 0, false}, {'B', 2, 0, true}, {'R', 2, 0, true}};
    std::string board[81], hand;
    const auto empty_square = [&] {
        for (;;) if (const int s = int(random() % 81); board[s].empty()) return s;
    };
    const auto side = [](char name, int color) { return color ? char(name - 'A' + 'a') : name; };
    const int king = empty_square();
    board[king] = "K";
    for (;;) {
        const int s = empty_square();
        if (std::abs(s / 9 - king / 9) > 1 || std::abs(s % 9 - king % 9) > 1) { board[s] = "k"; break; }
    }
    const int on_board = int(random() % 5) + 1;  // 6枚に何枚を盤に置くか
    int in_hand[2][7] = {};
    for (int k = 0; k < 7; ++k)
        for (int i = 0; i < kinds[k].count; ++i) {
            const int color = int(random() & 1);
            if (int(random() % 6) >= on_board) { ++in_hand[color][k]; continue; }
            const int s = empty_square();
            const int rank = color ? 8 - s / 9 : s / 9;
            const bool promoted = kinds[k].promotable && (rank < kinds[k].dead_ranks || random() % 3 == 0);
            board[s] = std::string(promoted ? "+" : "") + side(kinds[k].name, color);
        }
    std::string sfen;
    for (int rank = 0; rank < 9; ++rank) {
        if (rank) sfen += '/';
        for (int file = 0, blank = 0; file < 9; ++file) {
            const auto& piece = board[rank * 9 + file];
            if (piece.empty()) ++blank;
            if (blank && (!piece.empty() || file == 8)) { sfen += std::to_string(blank); blank = 0; }
            sfen += piece;
        }
    }
    for (int color = 0; color < 2; ++color)
        for (int k = 6; k >= 0; --k)
            if (const int n = in_hand[color][k])
                hand += (n > 1 ? std::to_string(n) : "") + side(kinds[k].name, color);
    return sfen + (random() & 1 ? " b " : " w ") + (hand.empty() ? "-" : hand) + " 1";
}

struct Result {
    long tested = 0, mates = 0, different = 0, wrong = 0;

    void test(Position& pos) {
        if (pos.checkers()) return;  // mate_1ply()は、手番側に王手がかかっていないときだけ呼べる
        ++tested;
        const Move move = Mate::mate_1ply(pos), upstream = MateUpstream::mate_1ply(pos);
        if (move != upstream && ++different <= 10)
            std::cout << "different: " << pos.sfen() << " patched " << move << " upstream " << upstream << '\n';
        if (!move) return;
        ++mates;
        bool ok = pos.pseudo_legal(move, true) && pos.legal(move) && pos.gives_check(move);
        if (ok) {
            pos.do_move(move, true);
            ok = MoveList<LEGAL_ALL>(pos).size() == 0;
            pos.undo_move(move);
        }
        if (!ok && ++wrong <= 10)
            std::cout << "not a mate: " << pos.sfen() << " " << move << '\n';
    }
};

} // namespace

int main(int argc, char** argv) {
    const long positions = argc > 1 ? std::atol(argv[1]) : 1000000;
    Random random(argc > 2 ? std::strtoull(argv[2], nullptr, 10) : 1);
    Bitboards::init();
    Attacks::init();
    Position::init();
    Mate::init();
    MateUpstream::init_mate_1ply();

    auto pos = std::make_unique<Position>();
    Result result;
    while (result.tested < positions) {
        // ランダムに指した対局の局面
        pos->set(StartSFEN);
        for (int ply = 0; ply < 300; ++ply) {
            result.test(*pos);
            const MoveList<LEGAL_ALL> moves(*pos);
            if (!moves.size()) break;
            pos->do_move(*(moves.begin() + random() % moves.size()));
        }
        // 駒をでたらめに置いた局面
        for (int i = 0; i < 300; ++i) {
            pos->set(random_sfen(random));
            if (!pos->attackers_to(pos->side_to_move(), pos->square<KING>(~pos->side_to_move())))
                result.test(*pos);
        }
    }
    std::cout << "positions " << result.tested << " mates " << result.mates << " different " << result.different
              << " wrong " << result.wrong << '\n';
    return result.different || result.wrong || !result.mates;
}
