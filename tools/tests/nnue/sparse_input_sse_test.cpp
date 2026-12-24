// layers/sparse_input_sse.h の計算が、素直な積和と一致するかを確かめる。
#include "nnue/layers/sparse_input_sse.h"

#include <cstring>
#include <iostream>
#include <memory>
#include <random>

using namespace YaneuraOu;
using namespace YaneuraOu::Eval::NNUE;
using namespace YaneuraOu::Eval::NNUE::Layers;

#if !defined(NNUE_FC0_TWO_BYTE)
#error sparse_input_sse.h is not enabled
#endif

namespace {
std::mt19937 rng(20261224);
int groups_seen = 0;  // 使われた G の集合
bool failed = false;

// 重みの大きさ。小さい重みの中に大きい重みを混ぜて、i16 で足せる場合と足せない場合の両方を通す。
enum Style { Small, Mixed, Extreme, Zero };

template <IndexType In, IndexType Out>
struct Weights {
    alignas(64) i8 at[Out][In];
    alignas(64) i8 four_byte[Out * In];  // 本家の並び (4 バイトの chunk ごと)
    void fill(Style style) {
        for (IndexType o = 0; o < Out; ++o)
            for (IndexType i = 0; i < In; ++i) {
                int w = 0;
                if (style == Small) w = int(rng() % 21) - 10;
                if (style == Mixed) w = rng() % 40 ? int(rng() % 41) - 20 : int(rng() % 256) - 128;
                if (style == Extreme) w = rng() % 2 ? 127 : -128;
                at[o][i] = i8(w);
                four_byte[i / 4 * 4 * Out + o * 4 + i % 4] = i8(w);
            }
    }
};

template <IndexType In, IndexType Out>
void check(const char* name, const i32* actual, const Weights<In, Out>& w, const u8* input, const i32* biases) {
    for (IndexType o = 0; o < Out; ++o) {
        i32 expected = biases[o];
        for (IndexType i = 0; i < In; ++i) expected += i32(w.at[o][i]) * input[i];
        if (actual[o] != expected && !failed) {
            failed = true;
            std::cerr << name << ' ' << In << 'x' << Out << " output " << o << ": " << actual[o] << " != " << expected << '\n';
        }
    }
}

// FT の出力の計算の代わり : 16 個をそのまま u8 にする
__m128i product(const i16* p) {
    return _mm_packus_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p)),
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(p + 8)));
}

template <IndexType In, IndexType Out, bool FourByte>
void run() {
    auto w      = std::make_unique<Weights<In, Out>>();
    using Layer = std::conditional_t<FourByte, FourByteSparse<In, Out>, TwoByteSparse<In, Out>>;
    auto layer  = std::make_unique<Layer>();
    alignas(64) u8  input[In];
    alignas(64) u8  copied[In];
    alignas(64) u32 expanded[In / 2];
    alignas(64) i32 biases[Out], output[Out];
    u16 nnz[In / 2];
    i16 black[In], white[In];
    for (Style style : {Small, Mixed, Extreme, Zero}) {
        w->fill(style);
        layer->init([&](IndexType o, IndexType i) { return w->at[o][i]; });
        groups_seen |= 1 << layer->group_size();
        for (int trial = 0; trial < 300; ++trial) {
            const unsigned density = trial % 11;  // 0 : 全部 0 , 10 : 全部が非ゼロ
            for (auto& x : input) x = rng() % 10 < density ? u8(trial % 3 ? rng() % 127 + 1 : 127) : 0;
            for (auto& b : biases) b = int(rng() % 20001) - 10000;
            // 入力の配列から
            if constexpr (FourByte) layer->propagate(input, w->four_byte, biases, output);
            else layer->propagate(input, biases, output);
            check("propagate", output, *w, input, biases);
            // FT の出力から (手番の側が前半)
            const Color stm = Color(trial % 2);
            for (IndexType i = 0; i < In / 2; ++i) (stm == BLACK ? black : white)[i] = input[i], (stm == BLACK ? white : black)[i] = input[In / 2 + i];
            const i16* const views[2] = {black, white};
            if constexpr (FourByte) {
                const auto n = ft_four_byte<int(In)>(views, stm, copied, nnz, product);
                if (std::memcmp(copied, input, In)) failed = true, std::cerr << "ft_four_byte output\n";
                layer->accumulate(copied, nnz, n, w->four_byte, biases, output);
            } else {
                const auto n = ft_two_byte<int(In)>(views, stm, expanded, nnz, product);
                layer->accumulate(expanded, nnz, n, biases, output);
            }
            check("from FT", output, *w, input, biases);
        }
    }
}
} // namespace

int main() {
    run<512, 32, false>();   // 従来 NNUE
    run<512, 8, false>();
    run<1024, 16, false>();  // SFNN
    run<1536, 32, false>();
    run<1024, 8, true>();
    run<4096, 8, true>();
    run<256, 4, true>();
    // 厳密な方式 (G = 1) と、まとめる方式の両方を試したか
    if (!(groups_seen & 2) || !(groups_seen & ~3)) return std::cerr << "group sizes " << groups_seen << '\n', 2;
    return failed;
}
