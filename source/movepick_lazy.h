#ifndef MOVEPICK_LAZY_H_INCLUDED
#define MOVEPICK_LAZY_H_INCLUDED

// ----------------------------------------------------------------------------
// 🚀 [高速化] Lazy quiet sort : quietな指し手を、必要になった分だけ並べ替えて取り出す。
//     (パッチ YaneuraOu-masterX-extra で追加したファイル。MovePicker (movepick.h) だけが使う)
//
// 将棋はquietな指し手が非常に多い(駒打ちがあるので100手を超えることも珍しくない)が、
// 実際にnext_move()で取り出されるのは、そのうちの一部であることが多い。
// (beta cutや、探索側のskip_quiet_moves()で打ち切られるため)
//
// そこで、quietのソート対象区間を事前に全部ソートするのをやめて、max-heapを作っておき、
// next_move()で必要になった分だけ取り出す。
//   全数ソート : O(n^2)の挿入ソート → heap構築 O(n) + 取り出し1手ごとに O(log n)
//
// heapのkeyは (value , 元の並び順) を64bitに詰めたもので、
//   「valueの降順、同じvalueなら元の並び順」
// という、本家のpartial_insertion_sort()と完全に同じ順序で取り出される。
// (partial_insertion_sort()の挿入ソートは、同じvalueの手の順序を保つ)
// また、limit未満の手(ソート対象外)の並びもpartial_insertion_sort()と同じになる。
// したがって、next_move()が返す指し手の列は本家と1手も変わらない。
// ----------------------------------------------------------------------------

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <functional>

#include "movegen.h"
#include "types.h"

namespace YaneuraOu {

class LazyQuiets {
   public:
    // まだ取り出していない指し手があるか。
    bool active() const { return count != 0; }

    // 残っている指し手を捨てる。
    void clear() { count = 0; }

    // [begin, end) の指し手を、partial_insertion_sort(begin, end, limit) と同じ順に取り出せるようにする。
    // ソート対象区間が短ければ、その場でソートして終わる。(active() == false。heapを作るより速い)
    // 長ければheapを作る。active()の間は、next()で取り出すこと。
    void sort(ExtMove* begin, ExtMove* end, int limit) {
        base      = begin;
        sortedEnd = partition_by_limit(begin, end, limit);
        const size_t n = size_t(sortedEnd - begin);
        if (n <= SortThreshold)
        {
            insertion_sort(begin, sortedEnd);
            count = 0;
            return;
        }
        for (size_t i = 0; i < n; ++i)
            heap[i] = make_key(begin[i].value, std::uint32_t(i));
        build_heap(heap, n);
        count = int(n);
    }

    // 次に返すべき指し手を取り出す。無くなればMove::none()を返す。active()のときに呼び出すこと。
    //
    //  heapを使っている間、ソート対象区間[base, sortedEnd)は元の並びのまま書き換えない。
    //  (この間、呼び出し元のcurはbaseを指したまま進めない)
    //
    //  取り出した指し手が
    //    ・TT手なら、読み飛ばす。
    //    ・good quiet(value > goodThreshold)なら、(合法手であれば)それを返す。
    //    ・そうでなければ、降順に取り出しているのでheapの残りもすべてbad quietである。
    //      残りを本家と同じ順(valueの降順・安定)で[base, ...)に詰めて、endBadを進める。
    //  heapが空になったら、curをソート対象区間の終端に進める。
    //  (呼び出し元は、続けて通常のselect()で残りの区間を処理する)
    template <typename IsLegal>
    Move next(ExtMove*& cur, ExtMove*& endBad, Move ttMove, int goodThreshold, IsLegal isLegal) {
        while (count)
        {
            const ExtMove m = base[key_index(pop_heap(heap, count))];

            if (!count)
                cur = sortedEnd;

            if (m == ttMove)
                continue;

            if (m.value > goodThreshold)
            {
                // select()と同じく、返す直前に合法性を確認する。
                if (isLegal(m))
                    return m;
                continue;
            }

            // 📝 ここに来るまでbad quietは1つも書き出していないので、endBad == baseである。
            //     書き出し先はソート対象区間そのものと重なるので、いったん別の場所に集めてから書き戻す。
            //     集める場所には、もう使わないheap[]を使う。(ExtMoveもkeyも8バイト)
            //     ここでExtMove buffer[MAX_MOVES](4.8KB)をstackに確保すると、この関数がsearch()に
            //     inline展開されたときに、再帰1段ごとのstack使用量がさらに増えるので、こうする。
            ASSERT_LV3(endBad == base);
            static_assert(sizeof(ExtMove) == sizeof(std::uint64_t), "ExtMove must be 8 bytes");

            // keyはすべて異なるので、(安定でない)std::sortで降順に並べれば取り出し順と一致する。
            std::sort(heap, heap + count, std::greater<std::uint64_t>());
            int n = 0;
            for (int i = 0; i < count; ++i)
            {
                // heap[i]のkeyを読んでから、heap[n] (n <= i)に指し手を書くので、未読のkeyは壊さない。
                const ExtMove e = base[key_index(heap[i])];
                if (e != ttMove)
                    std::memcpy(&heap[n++], &e, sizeof(ExtMove));
            }
            base[0] = m;
            std::memcpy(base + 1, heap, sizeof(ExtMove) * size_t(n));
            endBad = base + 1 + n;
            count  = 0;
        }
        cur = sortedEnd;
        return Move::none();
    }

   private:
    // この数以下なら、heapを作るより挿入ソートのほうが速い。
    static constexpr size_t SortThreshold = 16;

    // partial_insertion_sort()の「limit以上の指し手を先頭側へ集める」処理だけを行い、集めた区間の終端を返す。
    // (limit未満の指し手の並びも、partial_insertion_sort()と同じになる)
    static ExtMove* partition_by_limit(ExtMove* begin, ExtMove* end, int limit) {
        ExtMove* last = begin;
        for (ExtMove* p = begin; p < end; ++p)
            if (p->value >= limit)
            {
                if (p != last)
                    std::swap(*p, *last);
                ++last;
            }
        return last;
    }

    // valueの降順の安定ソート
    static void insertion_sort(ExtMove* first, ExtMove* last) {
        for (ExtMove* p = first + 1; p < last; ++p)
        {
            const int value = p->value;
            // 既に降順の位置にあるなら何もしない。(等値もここで弾くので安定)
            if (value <= (p - 1)->value)
                continue;
            const ExtMove tmp = *p;
            ExtMove*      q   = p;
            do
            {
                *q = *(q - 1);
                --q;
            } while (q != first && (q - 1)->value < value);
            *q = tmp;
        }
    }

    // 上位32bit : valueを符号なしの大小関係に変換したもの
    // 下位32bit : 元の並び順(index)をbit反転したもの(indexが小さいほどkeyが大きい)
    static std::uint64_t make_key(int value, std::uint32_t index) {
        return (std::uint64_t(std::uint32_t(value) ^ 0x80000000u) << 32) | std::uint32_t(~index);
    }
    static std::uint32_t key_index(std::uint64_t key) { return ~std::uint32_t(key); }

    // h[0..n)をmax-heapにする。(Floydの方法 , O(n))
    static void build_heap(std::uint64_t* h, size_t n) {
        for (size_t start = n / 2; start-- > 0;)
        {
            const std::uint64_t v = h[start];
            size_t              i = start;
            for (;;)
            {
                size_t c = 2 * i + 1;
                if (c >= n)
                    break;
                if (c + 1 < n)
                    c += size_t(h[c + 1] > h[c]);
                if (h[c] <= v)
                    break;
                h[i] = h[c];
                i    = c;
            }
            h[i] = v;
        }
    }

    // max-heap h[0..n)から最大のkeyを取り出す。nは1減る。(n >= 1であること)
    // 💡 根の穴を葉まで降ろしてから末尾要素を持ち上げるbottom-up方式。
    //     降ろす過程の分岐が「大きいほうの子を選ぶ」だけになり、比較回数が少ない。
    static std::uint64_t pop_heap(std::uint64_t* h, int& n) {
        const std::uint64_t top = h[0];
        const size_t        m   = size_t(--n);
        if (m)
        {
            const std::uint64_t v = h[m];
            size_t              i = 0;
            for (;;)
            {
                size_t c = 2 * i + 1;
                if (c >= m)
                    break;
                if (c + 1 < m)
                    c += size_t(h[c + 1] > h[c]);
                h[i] = h[c];
                i    = c;
            }
            while (i > 0)
            {
                const size_t parent = (i - 1) / 2;
                if (h[parent] >= v)
                    break;
                h[i] = h[parent];
                i    = parent;
            }
            h[i] = v;
        }
        return top;
    }

    int      count = 0;  // heapに残っている指し手の数。0ならheapは使っていない。
    ExtMove* base;       // ソート対象区間の先頭
    ExtMove* sortedEnd;  // ソート対象区間の終端
    // (value , 元の並び順)を詰めたkeyのmax-heap
    // 📝 MovePickerはsearch() , qsearch()のstackに置かれるので、このぶん(MAX_MOVES * 8バイト = 4.8KB)だけ
    //    探索の再帰1段あたりのstack使用量が増える。(clang-18 , LTO : search()の1段が約6KB → 約11KB)
    //    MAX_PLY(246)段まで再帰しても3MB弱で、探索スレッドのstack(8MB。MSVCでは100MB)に収まる。
    std::uint64_t heap[MAX_MOVES];
};

} // namespace YaneuraOu

#endif // MOVEPICK_LAZY_H_INCLUDED
