// LazyQuiets (movepick_lazy.h) が、本家の partial_insertion_sort() と同じ順に指し手を返すかを確かめる。
#include "../../../source/movepick.cpp"

#include <iostream>
#include <random>
#include <vector>

using namespace YaneuraOu;

int main() {
    std::mt19937 random(40903);
    LazyQuiets   lazy;
    long         heaps = 0;
    for (int trial = 0; trial < 200000; ++trial)
    {
        const int count = trial % 200;
        const int range = trial % 3 == 0 ? 4 : trial % 3 == 1 ? 60 : 60000;  // 同じ値が多いもの、少ないもの
        const int limit = int(random() % (range * 2 + 1)) - range;
        const int good  = int(random() % (range * 2 + 1)) - range;  // これ以下は bad quiet
        std::vector<ExtMove> upstream(count);
        for (int i = 0; i < count; ++i)
        {
            upstream[i]       = Move((u32(i + 1) << 16) | u32(random() & 0xffff));
            upstream[i].value = int(random() % (range * 2 + 1)) - range;
        }
        std::vector<ExtMove> moves   = upstream;
        const Move           tt      = count && random() % 2 ? Move(moves[random() % count]) : Move::none();
        const u32            illegal = random() % 8;
        const auto           legal   = [&](Move m) { return (m.to_u32() >> 16) % 8 != illegal; };

        // 本家と同じ手順 : 部分ソートして、good quietを返し、bad quietを先頭に詰める。残りの(limit未満の)手も続けて見る。
        const auto walk = [&](std::vector<ExtMove>& v, ExtMove* cur, ExtMove* bad, std::vector<u32>& out) {
            for (ExtMove* const end = v.data() + v.size(); cur < end; ++cur)
                if (*cur != tt)
                {
                    if (cur->value <= good) *bad++ = *cur;
                    else if (legal(*cur)) out.push_back(cur->to_u32());
                }
            for (const ExtMove* p = v.data(); p < bad; ++p)
                out.push_back(p->to_u32() ^ 0x80000000u);
        };
        std::vector<u32> expected, actual;
        partial_insertion_sort(upstream.data(), upstream.data() + count, limit);
        walk(upstream, upstream.data(), upstream.data(), expected);

        ExtMove *cur = moves.data(), *bad = moves.data();
        lazy.sort(cur, cur + count, limit);
        heaps += lazy.active();
        while (lazy.active())
            if (const Move m = lazy.next(cur, bad, tt, good, legal))
                actual.push_back(m.to_u32());
        walk(moves, cur, bad, actual);
        if (actual != expected)
        {
            std::cerr << "order mismatch at trial " << trial << '\n';
            return 1;
        }
    }
    return heaps > 100000 ? 0 : 2;
}
