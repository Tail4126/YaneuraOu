// 🚀 CYF (Sirius由来の評価関数) のFT (cyf_feature_transformer.h) の高速化の部品。
//     (パッチ YaneuraOu-masterX-extra で追加したファイル)
//
//   CyfSse::product()         : FTの出力16個。AVX2が無いx86用。(本家はscalar)
//   CyfSse::changed_squares() : 玉のキャッシュの盤面との比較。AVX2が無いx86用。(本家はscalar)
//   CyfRowDelta               : 何手か前から差分計算するとき、打ち消し合う駒の行を取り除く。(どのCPUでも使う)
//   どれも、結果は本家と同じ。-DNNUE_CYF_NO_SSE を指定すると、上の2つを使わない。(比較用)

#ifndef NNUE_CYF_SSE_H_INCLUDED
#define NNUE_CYF_SSE_H_INCLUDED

#include "../bitboard.h"
#include "../types.h"
#include "simd.h"

#include <cassert>

#if !defined(USE_AVX2) && !defined(USE_AVX512) && defined(USE_SSE2) && !defined(__wasm__) && !defined(NNUE_CYF_NO_SSE)
#define CYF_SSE_TILE
#endif

namespace YaneuraOu::Eval::NNUE {

#if defined(CYF_SSE_TILE)
namespace CyfSse {

// min(max(x,0),Cap) * min(max(y,0),Cap) >> Shift を16個。x = a[0..15] , y = a[Half/2 .. Half/2 + 15]
// (積は16bitに収まる (127*127、SFNN2は255*255) ので、mulloの下位16bitを論理シフトすればscalar版と同じ)
template <int Half, int Shift, int Cap>
FORCE_INLINE __m128i product(const i16* a) {
    const __m128i zero = _mm_setzero_si128(), cap = _mm_set1_epi16(Cap);
    const auto    half = [&](const i16* p) {
        const __m128i x = _mm_min_epi16(cap, _mm_max_epi16(zero, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
        const __m128i y = _mm_min_epi16(
          cap, _mm_max_epi16(zero, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + Half / 2))));
        return _mm_srli_epi16(_mm_mullo_epi16(x, y), Shift);
    };
    return _mm_packus_epi16(half(a), half(a + 8));
}

// 2つの盤面で駒が違う升。16バイトずつ比べる。(81マス = 0,16,32,48,64 と、最後の1マス用に65から)
inline Bitboard changed_squares(const Piece* now, const Piece* old) {
    static_assert(sizeof(Piece) == 1 && SQ_NB == 81);
    const auto different = [&](int offset) -> u64 {
        const auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(now + offset));
        const auto b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(old + offset));
        return ~u32(_mm_movemask_epi8(_mm_cmpeq_epi8(a, b))) & 0xFFFF;
    };
    const u64 low = different(0) | (different(16) << 16) | (different(32) << 32) | (different(48) << 48);
    // 下位のwordは0～62マス、上位のwordは63～80マス。
    const u64 high = (low >> 63) | (different(64) << 1) | ((different(65) >> 15) << 17);
    return Bitboard(low & 0x7FFFFFFFFFFFFFFFULL, high);
}

} // namespace CyfSse
#endif // defined(CYF_SSE_TILE)

// 何手か前の局面からの、駒の行の差分。
//  途中で足して後で引く行 (同じ駒が2回動いた、取った駒を打った、直前に動いた駒を取り返したなど) は打ち消し合うので、
//  重みを読む前に取り除く。
//  MaxFrames : さかのぼる局面数の上限。1手で増える行・減る行は、それぞれ2つまで。
template <int MaxFrames>
class CyfRowDelta {
   public:
    void add(unsigned row) {
        assert(na < Capacity);
        addRows[na++] = row;
    }
    void remove(unsigned row) {
        assert(nr < Capacity);
        removeRows[nr++] = row;
    }

    // 残った行を onRemove(row) , onAdd(row) に渡す。
    template <typename OnRemove, typename OnAdd>
    void flush(OnRemove onRemove, OnAdd onAdd) {
        for (int i = 0; i < na; ++i)
            for (int k = 0; k < nr; ++k)
                if (addRows[i] == removeRows[k])
                {
                    addRows[i] = removeRows[k] = Cancelled;
                    break;
                }
        for (int k = 0; k < nr; ++k)
            if (removeRows[k] != Cancelled)
                onRemove(removeRows[k]);
        for (int i = 0; i < na; ++i)
            if (addRows[i] != Cancelled)
                onAdd(addRows[i]);
    }

   private:
    static constexpr int      Capacity  = MaxFrames * 2;
    static constexpr unsigned Cancelled = ~0u;
    unsigned addRows[Capacity], removeRows[Capacity];
    int      na = 0, nr = 0;
};

} // namespace YaneuraOu::Eval::NNUE

#endif // NNUE_CYF_SSE_H_INCLUDED
