// 🚀 AVX2が使えないx86 (SSSE3～AVX。Sandy Bridge , Ivy Bridgeなど) で、SFNNのFTの出力とfc_0をつなぐ。
//     (パッチ YaneuraOu-masterX-extra で追加したファイル。network.cpp の compute_score() だけが使う)
//
//   本家は、FTのtransform()で出力(u8)を書き出したあと、fc_0がそれを読み直して非ゼロのchunkを探す。
//   ここでは、その2つを1つのloopにまとめる。(layers/sparse_input_sse.h の ft_two_byte() , ft_four_byte())
//   評価値は本家と1bitも変わらない。
//
//   FTは、transform()の出力16バイトぶんを計算する
//       static __m128i sse_product(const i16* p)   // p[0..15] と p[幅/2 .. 幅/2 + 15] から
//   を用意する。(nnue_feature_transformer.h , cyf_feature_transformer.h)
//   FTにそれが無いとき、fc_0がこの方式に対応しない次元のときや、SFNN2のときは、本家と同じ順に計算する。

#ifndef NNUE_SFNN_SSE_H_INCLUDED
#define NNUE_SFNN_SSE_H_INCLUDED

#include "layers/sparse_input_sse.h"

#if defined(EVAL_SFNN) && defined(NNUE_FC0_TWO_BYTE)

#include <utility>

namespace YaneuraOu::Eval::NNUE {

template <typename FT, typename = void>
struct HasSseProduct : std::false_type {};
template <typename FT>
struct HasSseProduct<FT, std::void_t<decltype(FT::sse_product(std::declval<const i16*>()))>> : std::true_type {};

// FT::sse_product()を呼び出すだけの関数オブジェクト。(sse_product()が無いFTでは、呼び出さなければよい)
template <typename FT>
struct FtProduct {
    FORCE_INLINE __m128i operator()(const i16* p) const { return FT::sse_product(p); }
};

template <typename FT, typename Net, typename State, typename Caches>
FORCE_INLINE const typename Net::OutputType* propagate_sfnn_sse(const FT& ft, const Net& net, const Position& pos,
                                                                bool refresh, State* state, Caches& caches,
                                                                char* buffer) {
    constexpr int  Half    = kTransformedFeatureDimensions;
    constexpr bool Fused   = HasSseProduct<FT>::value && Layers::kFtChunksOk<Half>;
    const FtProduct<FT> product{};
    const auto     views   = [&] {
        ft.ensure_accumulator(pos, refresh, state, caches);
        const auto& a = accumulator_of(state).accumulation;
        return std::array<const i16*, COLOR_NB>{a[BLACK][0], a[WHITE][0]};
    };

    if constexpr (Fused && Layers::AcceptsTwoByte<Net>::value)
    {
        const auto acc = views();
        alignas(CacheLineSize) u32 expanded[Half / 2];
        alignas(CacheLineSize) u16 nnz[Half / 2];
        const auto count = Layers::ft_two_byte<Half>(acc.data(), pos.side_to_move(), expanded, nnz, product);
        return net.propagate_two_byte(expanded, nnz, count, buffer);
    }
    else if constexpr (Fused && Layers::AcceptsFourByte<Net>::value)
    {
        const auto acc = views();
        alignas(CacheLineSize) TransformedFeatureType features[FT::BufferSize];
        alignas(CacheLineSize) u16                    nnz[Half / 4];
        const auto count = Layers::ft_four_byte<Half>(acc.data(), pos.side_to_move(), features, nnz, product);
        return net.propagate_four_byte(features, nnz, count, buffer);
    }
    else
    {
        alignas(CacheLineSize) TransformedFeatureType features[FT::BufferSize];
        ft.transform(pos, features, refresh, state, caches);
        return net.propagate(features, buffer);
    }
}

} // namespace YaneuraOu::Eval::NNUE

#endif // defined(EVAL_SFNN) && defined(NNUE_FC0_TWO_BYTE)
#endif // NNUE_SFNN_SSE_H_INCLUDED
