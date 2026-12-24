// 🚀 AVX2が使えないx86 (SSSE3～AVX。Sandy Bridge , Ivy Bridgeなど) 向けの、疎な入力の全結合層 (NNUEの第1層 , SFNNのfc_0)。
//     (パッチ YaneuraOu-masterX-extra で追加したファイル)
//
//   使う側:
//     layers/affine_transform_sparse_input.h  : 層の重みの読み込みと順伝播 (従来NNUE用とSFNN用の2つ)
//     nnue_feature_transformer.h , cyf_feature_transformer.h : FTの出力と非ゼロの列挙をまとめる (ft_two_byte() , ft_four_byte())
//     network.cpp , architectures/sfnn_network.h             : 上の2つをつなぐ
//   どの経路でも、出力は本家と1bitも変わらない。
//   -DNNUE_NO_FC0_TWO_BYTE を指定すると、このファイルの方式を使わない。(比較用)
//   -DNNUE_SPARSE_INPUT_GROUP_SIZE=G とすると、まとめるchunkの数Gを固定する。(速度を比べるとき用)
//
// ------------------------------------------------------------------------------------
// 【A】2バイトchunk方式 (TwoByteSparse) : 出力が8の倍数のとき。SFNNでは出力が16個以上のとき
//
//  本家は入力を4バイトずつのchunkに区切り、非ゼロのchunkごとに
//      pmaddubsw (u8×i8 → 隣り合う2つの和をi16に)
//      pmaddwd   (i16 → 隣り合う2つの和をi32に)
//      paddd
//  を(出力4個ごとに)行う。乗算命令(pmaddubsw , pmaddwd)は、Sandy Bridgeでは port 0でしか実行できないので、
//  ここが律速になっていた。(出力16個なら非ゼロchunkあたり8命令)
//
//  そこで、次のように変更する。
//
//  (1) 入力を2バイトずつのchunkに区切り、非ゼロのchunkだけを処理する。
//      入力には0が多いので、4バイト単位で見るより処理しなくて済む部分が多い。
//      (水匠5で実測 : 非ゼロのchunkは4バイト単位だと約75% , 2バイト単位だと約50%)
//
//  (2) 重みを「2バイトchunk × 出力8個」が1つのXMMに収まるように並べ直しておく。(weights_)
//      pmaddubswの結果のi16が、そのまま出力1個ぶんの積和になる。(1命令で出力8個ぶん)
//
//  (3) pmaddubswの結果をi16のまま複数chunkぶん(G個)足し合わせてから、まとめてi32に拡張する。
//      i32への拡張は符号拡張(pmovsxwd)で行うので、乗算命令はpmaddubswだけになる。
//
//  i16のまま足すので、桁あふれしないことを保証しなければならない。
//  入力は0～127であるから、chunk cについて
//      bound_[c] = max_{出力o} 127 * max(重み2つのうち正のものの和 , 負のものの絶対値の和)
//  とすれば、pmaddubswの各laneの絶対値はbound_[c]以下である。
//  そこで、まとめるG個のchunkについて bound_ の和が32767以下であることを実行時に確認し、
//  確認できたときだけi16のまま足す。(確認できなければ、chunk 2つずつpmaddwdでi32にする。)
//  ただし、boundが最大のchunkをG個選んでも32767以下なら、確認を省く。(check_bound_ == false)
//  したがって、どんな重みに対しても厳密な積和と一致する。
//
// 【B】4バイトchunkのままi16で足す方式 (FourByteSparse) : SFNNで出力が8個以下のとき (SFNN_halfka2_1024_7_64など)
//
//  出力が少ないと、非ゼロchunkごとの命令(添字の読み込み、アドレス計算、boundなど)の割合が大きいので、
//  2バイトchunk方式よりも、4バイトchunkのまま次のようにするほうが速い。(重みの並びは本家のまま)
//
//    本家 : chunkごとに  pmaddubsw → pmaddwd(×1) → paddd          (乗算 2命令 / 出力4個)
//    変更 : chunkごとに  pmaddubsw → paddw (i16のまま足す)         (乗算 1命令 / 出力4個)
//           G個ごとに    pmaddwd(×1) → paddd
//
//  pmaddubswの結果の各i16 laneは「出力1個 × 入力2個」の積和なので、桁あふれしない条件は【A】と同じ考え方で、chunk iについて
//      bound_[i] = max_{出力o , 前半/後半の2バイト} 127 * max(正の重みの和 , 負の重みの絶対値の和)
//  として、まとめるG個のboundの和が32767以下であることを実行時に確認する。
//  (確認できなければ、本家と同じくchunkごとにpmaddwdでi32にする。)
// ------------------------------------------------------------------------------------

#ifndef NNUE_LAYERS_SPARSE_INPUT_SSE_H_INCLUDED
#define NNUE_LAYERS_SPARSE_INPUT_SSE_H_INCLUDED

#include "../../config.h"

#if defined(EVAL_NNUE) || defined(EVAL_SFNN)

#include <type_traits>

#include "../nnue_common.h"

#if defined(USE_SSSE3) && !defined(USE_AVX2) && !defined(NNUE_NO_FC0_TWO_BYTE)
// このファイルの方式を使うか。
#define NNUE_FC0_TWO_BYTE
#endif

namespace YaneuraOu::Eval::NNUE::Layers {

// 層が、FTのft_two_byte() / ft_four_byte()の出力から順伝播できるか。
// (層にkTwoByteInput / kFourByteInputが無ければfalse)
template <typename Layer, typename = void>
struct AcceptsTwoByte : std::false_type {};
template <typename Layer>
struct AcceptsTwoByte<Layer, std::void_t<decltype(Layer::kTwoByteInput)>>
    : std::bool_constant<Layer::kTwoByteInput> {};

template <typename Layer, typename = void>
struct AcceptsFourByte : std::false_type {};
template <typename Layer>
struct AcceptsFourByte<Layer, std::void_t<decltype(Layer::kFourByteInput)>>
    : std::bool_constant<Layer::kFourByteInput> {};

} // namespace YaneuraOu::Eval::NNUE::Layers

#if defined(NNUE_FC0_TWO_BYTE)

#include <algorithm>
#include <array>
#include <cstdint>

#include "../../bitboard.h"
#include "../simd.h"

namespace YaneuraOu::Eval::NNUE::Layers {

// ------------------------------------------------------------------------------------
//  非ゼロのchunkの列挙
// ------------------------------------------------------------------------------------

// 8bitのmaskで1になっているbitの番号の4倍を、昇順に並べたもの。
// 💡 chunkの番号cの代わりに4cを列挙しておくと、bound・入力のアドレスと
//     (出力が16個以下なら)重みのアドレスが、x86のscaled index addressingで計算できる。(シフト命令が要らない)
alignas(CacheLineSize) static inline const
  std::array<std::array<u16, 8>, 256> lookup_indices_x4 = []() {
      std::array<std::array<u16, 8>, 256> v{};
      for (unsigned i = 0; i < 256; ++i)
      {
          std::uint64_t j = i, k = 0;
          while (j)
              v[i][k++] = u16(pop_lsb(j) * 4);
      }
      return v;
  }();

// 4cはu16に入れるので、chunkの数には上限がある。
template <IndexType NumChunks>
constexpr bool kIndexFitsU16 = usize(NumChunks) * 4 <= 65536;

// 非ゼロのchunkの番号の4倍を、8 chunkずつ書き足していく。
// 💡 Sandy Bridgeでは、index registerを使うアドレス(base + index)のstoreなどは、
//     デコード後に2 uopに分解される(un-lamination)ので、書き込み先はpointerを進めて表す。
struct NnzWriter {
    explicit NnzWriter(u16* out) : outp(out) {}

    // mask : 次の8 chunkのうち、非ゼロであるもの
    FORCE_INLINE void put(unsigned mask) {
        const __m128i offsets = _mm_load_si128(reinterpret_cast<const __m128i*>(&lookup_indices_x4[mask]));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(outp), _mm_add_epi16(base, offsets));
        outp += POPCNT32(mask);
        base = _mm_add_epi16(base, _mm_set1_epi16(8 * 4));
    }

    u16*    outp;
    __m128i base = _mm_setzero_si128();
};

// 入力32バイト(v0 , v1)を2バイトずつ16個のchunkとみて、非ゼロのchunkを列挙する。
// 同時に、各chunkの2バイトを2回繰り返した4バイトをexに書き出す。(64バイト)
// 💡 AVX2が無いと「2バイトをXMM全体に繰り返す」命令(vpbroadcastw)が無いが、
//     4バイトの繰り返しなら(AVXでは)メモリからのload 1つ(vbroadcastss)で済む。
FORCE_INLINE void put_two_byte_chunks(__m128i v0, __m128i v1, __m128i* ex, NnzWriter& w) {
    _mm_store_si128(ex + 0, _mm_unpacklo_epi16(v0, v0));
    _mm_store_si128(ex + 1, _mm_unpackhi_epi16(v0, v0));
    _mm_store_si128(ex + 2, _mm_unpacklo_epi16(v1, v1));
    _mm_store_si128(ex + 3, _mm_unpackhi_epi16(v1, v1));

    const __m128i  zero = _mm_setzero_si128();
    const unsigned nz   = ~unsigned(_mm_movemask_epi8(
                          _mm_packs_epi16(_mm_cmpeq_epi16(v0, zero), _mm_cmpeq_epi16(v1, zero)))) & 0xFFFF;
    w.put(nz & 0xFF);
    w.put(nz >> 8);
}

// 入力32バイトを4バイトずつ8個のchunkとみて、非ゼロのchunkを列挙する。
// (本家のfind_nnz()と同じく、i32として正であるものを非ゼロとする。各バイトは0～127)
FORCE_INLINE void put_four_byte_chunks(__m128i v0, __m128i v1, NnzWriter& w) {
    const __m128i zero = _mm_setzero_si128();
    w.put(unsigned(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(v0, zero))))
          | (unsigned(_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpgt_epi32(v1, zero)))) << 4));
}

// 🚀 FTの出力(EWM : 要素ごとの積)と、第1層の入力の非ゼロchunkの列挙を、1つのloopで行う。
//     EWMは乗算命令(port 0)が律速、非ゼロの列挙はそれ以外の命令数が律速なので、重ねて実行できる。(読み直しも不要になる)
//
//   Half        : FTの幅 (= 出力の数)。Half / 2 は32の倍数であること
//   accumulator : accumulator[手番] が、その視点のi16の配列 (Half個) の先頭
//   product(p)  : p[0..15] と p[Half/2 .. Half/2 + 15] から、出力16バイトを計算する関数 (transform()と同じ計算)
//
//  ft_two_byte  : expanded = 各chunkの2バイトを2回繰り返した4バイト , nnz = 非ゼロのchunkの番号の4倍 , 戻り値 = nnzの個数
//                 (EWMの結果そのものは書き出さない)
//  ft_four_byte : output = transform()と全く同じ , nnz = 非ゼロの4バイトchunkの番号の4倍 , 戻り値 = nnzの個数
template <int Half>
constexpr bool kFtChunksOk = (Half / 2) % 32 == 0;

template <int Half, typename Product>
FORCE_INLINE IndexType ft_two_byte(const i16* const accumulator[COLOR_NB], Color stm, u32* expanded, u16* nnz,
                                   Product product) {
    static_assert(kFtChunksOk<Half> && kIndexFitsU16<Half / 2>);
    NnzWriter w(nnz);
    auto*     ex = reinterpret_cast<__m128i*>(expanded);
    for (Color view : {stm, ~stm})
    {
        const i16* p = accumulator[view];
        for (int j = 0; j < Half / 2; j += 32, p += 32, ex += 4)
            put_two_byte_chunks(product(p), product(p + 16), ex, w);
    }
    return IndexType(w.outp - nnz);
}

template <int Half, typename Product>
FORCE_INLINE IndexType ft_four_byte(const i16* const accumulator[COLOR_NB], Color stm, u8* output, u16* nnz,
                                    Product product) {
    static_assert(kFtChunksOk<Half> && kIndexFitsU16<Half / 4>);
    NnzWriter w(nnz);
    auto*     out = reinterpret_cast<__m128i*>(output);
    for (Color view : {stm, ~stm})
    {
        const i16* p = accumulator[view];
        for (int j = 0; j < Half / 2; j += 32, p += 32, out += 2)
        {
            const __m128i v0 = product(p), v1 = product(p + 16);
            _mm_store_si128(out + 0, v0);
            _mm_store_si128(out + 1, v1);
            put_four_byte_chunks(v0, v1, w);
        }
    }
    return IndexType(w.outp - nnz);
}

// ------------------------------------------------------------------------------------
//  まとめるchunkの数Gの決め方 (【A】【B】で共通)
//
//  Sandy Bridgeでの1 chunkあたりの概算サイクル数が最小になるGを選ぶ。
//  Sandy Bridgeは 1 cycleに4 uopまでしか発行できず、乗算はport 0だけ、ALUは3つのportで実行する。
//  bound(各chunkのi16の上限)の和が32767を超える割合は、ランダムに選んだG個のchunkで見積もる。
//  超えたときは厳密な方法で計算し直し、分岐予測ミス(15 cycle程度)も加わる。
//  (Gは速度だけに関係し、計算結果はどのGでも厳密に同じ)
//
//  📝 参考 : clang-18 , halfkp_256x2-32-32 の実際のloopをllvm-mca(Sandy Bridge)で見積もると、
//       本家の処理 : 4バイトchunk 1個あたり約16 cycle
//       【A】      : 2バイトchunk 1個あたり G=2で約9.5 , G=3で約7.5 , G=4で約7.2 cycle (厳密な方式は約9.3)
//     乗算を2つのportで実行できるCPU(Skylake以降など)でAVX2を使わないbuildを動かすと、
//     入力が密な評価関数では本家の処理より遅くなることがある。
// ------------------------------------------------------------------------------------
constexpr int kMaxGroupSize = 8;

constexpr double snb_cycles(double uops, double p0, double alu) {
    return std::max({uops / 4.0, p0, alu / 3.0});
}

// fast(G) : i16で足す方式でG個のchunkにかかるサイクル数 , exact_per_chunk : 厳密な方式で1個にかかるサイクル数
template <typename FastCost>
int choose_group_size(const u32* bound, IndexType n, FastCost fast, double exact_per_chunk) {
#if defined(NNUE_SPARSE_INPUT_GROUP_SIZE)
    return std::clamp(int(NNUE_SPARSE_INPUT_GROUP_SIZE), 1, kMaxGroupSize);
#endif
    double        best  = exact_per_chunk;
    int           bestG = 1;
    std::uint64_t seed  = 0x9E3779B97F4A7C15ull;
    auto          next  = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        return unsigned(seed >> 32) % unsigned(n);
    };
    for (int g = 2; g <= kMaxGroupSize; ++g)
    {
        constexpr int kSamples = 4096;
        int           ok       = 0;
        for (int t = 0; t < kSamples; ++t)
        {
            unsigned sum = 0;
            for (int k = 0; k < g; ++k)
                sum += bound[next()];
            ok += sum <= 32767;
        }
        const double p    = double(ok) / kSamples;
        const double cost = (p * fast(double(g)) + (1.0 - p) * (exact_per_chunk * g + 15.0)) / g;
        if (cost < best)
        {
            best  = cost;
            bestG = g;
        }
    }
    return bestG;
}

// 重み2つ(w0 , w1)と入力2つ(0～127)の積和の、絶対値の上限
// 💡 1つのchunkなら、どんな重みでも 127*128*2 = 32512 <= 32767 。
constexpr int pair_bound(int w0, int w1) {
    return 127 * std::max(std::max(w0, 0) + std::max(w1, 0), std::max(-w0, 0) + std::max(-w1, 0));
}

// ------------------------------------------------------------------------------------
//  【A】【B】で共通の部分
//
//  G個ずつ足すloop。Derivedは次のものを用意する。
//    kRegs                       : i16の和を持つレジスタの数
//    broadcast(input , e)        : chunkの入力を、XMMの全体に繰り返したもの
//    weights_of(weights , e)     : chunkの重み (kRegs * 16バイト) の先頭
//    widen_add(acc , sum)        : i16の和をi32の和に足し込む
//    add_exact(acc , input , weights , idx , n) : n個のchunkを、重みの大きさによらず厳密に足し込む
//  eは、どれもchunkの番号の4倍。
// ------------------------------------------------------------------------------------
template <typename Derived, IndexType NumChunks>
class GroupedSparse {
   public:
    int group_size() const { return group_size_; }

   protected:
    // chunkのbound
    FORCE_INLINE unsigned bound_of(IndexType e) const {
        return *reinterpret_cast<const u32*>(reinterpret_cast<const u8*>(bound_) + e);
    }

    // 💡 pointerを1つ計算しておき、出力8個(4個)ごとの16バイトは定数offsetで読む。
    //     Sandy Bridgeでは、index registerを使うアドレスのload+演算命令はデコード後に
    //     2 uopに分解される(un-lamination)ので、それを避けるため。
    static FORCE_INLINE const u8* keep_pointer(const u8* p) {
#if defined(__GNUC__)
        // compilerが base + index のアドレスに畳み込まないようにする。
        asm("" : "+r"(p));
#endif
        return p;
    }

    static FORCE_INLINE __m128i weight16(const u8* p, IndexType k) {
        return _mm_load_si128(reinterpret_cast<const __m128i*>(p + usize(k) * 16));
    }

    // 非ゼロchunkをG個ずつ処理する。処理したchunkの数を返す。(端数は処理しない)
    //  💡 boundの和を求めながら、i16の和も(桁あふれするかもしれないが)計算してしまい、
    //      最後にboundを確認する。確認できなかったときだけ、そのG個を厳密な方法で計算し直す。
    //      (先にboundを確認する方法だと、G個ぶんの添字とアドレスをレジスタに置いておく必要があり、
    //       レジスタが足りずにspillが起きる)
    //  Check == false なら確認しない。(どのG個を選んでもboundの和が32767以下のとき)
    template <IndexType G, bool Check, typename Input>
    FORCE_INLINE IndexType add_groups(__m128i* acc, const Input* input, const i8* weights, const u16* nnz,
                                      IndexType count) const {
        constexpr IndexType R = Derived::kRegs;
        // 💡 添字ではなくpointerで回す。(添字の加算・ゼロ拡張の命令が要らなくなる)
        const u16*       q    = nnz;
        const u16* const stop = nnz + (count / G) * G;
        for (; q != stop; q += G)
        {
            unsigned bound = Check ? bound_of(q[0]) : 0;
            __m128i  sum[R];
            {
                const __m128i in = Derived::broadcast(input, q[0]);
                const u8*     p  = Derived::weights_of(weights, q[0]);
                for (IndexType k = 0; k < R; ++k)
                    sum[k] = _mm_maddubs_epi16(in, weight16(p, k));
            }
            for (IndexType g = 1; g < G; ++g)
            {
                if constexpr (Check)
                    bound += bound_of(q[g]);
                const __m128i in = Derived::broadcast(input, q[g]);
                const u8*     p  = Derived::weights_of(weights, q[g]);
                for (IndexType k = 0; k < R; ++k)
                    sum[k] = _mm_add_epi16(sum[k], _mm_maddubs_epi16(in, weight16(p, k)));
            }
            if (!Check || bound <= 32767)
                Derived::widen_add(acc, sum);
            else
                Derived::add_exact(acc, input, weights, q, G);
        }
        return IndexType(stop - nnz);
    }

    template <bool Check, typename Input>
    FORCE_INLINE IndexType add_all_groups(__m128i* acc, const Input* input, const i8* weights, const u16* nnz,
                                          IndexType count) const {
        switch (group_size_)
        {
        case 2 : return add_groups<2, Check>(acc, input, weights, nnz, count);
        case 3 : return add_groups<3, Check>(acc, input, weights, nnz, count);
        case 4 : return add_groups<4, Check>(acc, input, weights, nnz, count);
        case 5 : return add_groups<5, Check>(acc, input, weights, nnz, count);
        case 6 : return add_groups<6, Check>(acc, input, weights, nnz, count);
        case 7 : return add_groups<7, Check>(acc, input, weights, nnz, count);
        case 8 : return add_groups<8, Check>(acc, input, weights, nnz, count);
        default: return 0;
        }
    }

    // 非ゼロchunkを全部足し込む。
    template <typename Input>
    FORCE_INLINE void add_all(__m128i* acc, const Input* input, const i8* weights, const u16* nnz,
                              IndexType count) const {
        constexpr IndexType R = Derived::kRegs;
        IndexType           j = check_bound_ ? add_all_groups<true>(acc, input, weights, nnz, count)
                                             : add_all_groups<false>(acc, input, weights, nnz, count);
        if (j == count)
            return;

        // 端数(またはG==1のときの全部)。boundを確認して、i16のまま足せるならそうする。
        unsigned bound = 0;
        for (IndexType g = j; g < count; ++g)
            bound += bound_of(nnz[g]);
        if (group_size_ >= 2 && bound <= 32767)
        {
            __m128i sum[R];
            for (IndexType k = 0; k < R; ++k)
                sum[k] = _mm_setzero_si128();
            for (; j < count; ++j)
            {
                const __m128i in = Derived::broadcast(input, nnz[j]);
                const u8*     p  = Derived::weights_of(weights, nnz[j]);
                for (IndexType k = 0; k < R; ++k)
                    sum[k] = _mm_add_epi16(sum[k], _mm_maddubs_epi16(in, weight16(p, k)));
            }
            Derived::widen_add(acc, sum);
        }
        else
            Derived::add_exact(acc, input, weights, nnz + j, count - j);
    }

    // bound_ を設定したあとに呼び出す。Gと、実行時の確認が要るかを決める。
    template <typename FastCost>
    void set_group_size(FastCost fast, double exact_per_chunk) {
        group_size_        = choose_group_size(bound_, NumChunks, fast, exact_per_chunk);
        const u32 maxBound = *std::max_element(bound_, bound_ + NumChunks);
        check_bound_       = u64(group_size_) * maxBound > 32767;
    }

    // chunkごとの、pmaddubswの結果(i16)の絶対値の上限 (u32にしているのは、番号の4倍でアドレスを計算するため)
    u32 bound_[NumChunks];

    // i16のまま足し合わせるchunkの数。(1なら常に厳密な方式)
    int group_size_ = 1;

    // G個ずつ足すときに、実行時にboundの和を確認する必要があるか。
    bool check_bound_ = true;
};

// ------------------------------------------------------------------------------------
//  【A】2バイトchunk方式
// ------------------------------------------------------------------------------------
template <IndexType InDims, IndexType OutDims>
class TwoByteSparse : public GroupedSparse<TwoByteSparse<InDims, OutDims>, InDims / 2> {
    using Base = GroupedSparse<TwoByteSparse, InDims / 2>;
    friend Base;

   public:
    static constexpr IndexType kNumChunks = InDims / 2;
    static_assert(InDims % 32 == 0 && OutDims % 8 == 0 && kIndexFitsU16<kNumChunks>);

    // 評価関数の読み込み時に、重みを並べ直して、boundとGを決める。weight(o , i) : 出力o , 入力iの重み
    template <typename WeightAt>
    void init(WeightAt weight) {
        for (IndexType c = 0; c < kNumChunks; ++c)
        {
            int maxLane = 0;
            for (IndexType o = 0; o < OutDims; ++o)
            {
                const int w0 = weight(o, c * 2 + 0);
                const int w1 = weight(o, c * 2 + 1);
                maxLane      = std::max(maxLane, pair_bound(w0, w1));

                i8* p = &weights_[usize(c) * OutDims * 2 + o * 2];
                p[0]  = i8(w0);
                p[1]  = i8(w1);
            }
            this->bound_[c] = u32(maxLane);
        }

        //  i16で足す方式(G個) : chunkごとに 添字・アドレス・bound・broadcastで約5 uop + 乗算R , 加算R
        //                       G個ごとに i32への拡張 5R uop(うちshuffle 3R) + 比較・loopで3 uop
        //  厳密な2つ組み方式   : 2 chunkごとに 約6 uop + 8R uop(うち乗算4R)
        constexpr double R = double(kRegs);
        this->set_group_size(
          [](double G) { return snb_cycles(G * (5 + 2 * R) - R + 5 * R + 3, G * R,
                                           G * R + (G - 1) * R + 5 * R + G + (G - 1) + 3); },
          snb_cycles(3 + 4 * R, 2 * R, 1 + 4 * R));
    }

    // input(u8 , InDims個)から順伝播する。
    void propagate(const u8* input, const i32* biases, i32* output) const {
        u16             nnz[kNumChunks];
        alignas(16) u32 expanded[kNumChunks];
        NnzWriter       w(nnz);
        auto*           in = reinterpret_cast<const __m128i*>(input);
        auto*           ex = reinterpret_cast<__m128i*>(expanded);
        for (IndexType i = 0; i < InDims / 32; ++i, in += 2, ex += 4)
            put_two_byte_chunks(_mm_load_si128(in), _mm_load_si128(in + 1), ex, w);
        accumulate(expanded, nnz, IndexType(w.outp - nnz), biases, output);
    }

    // put_two_byte_chunks()で作ったexpanded , nnz から順伝播する。
    void accumulate(const u32* expanded, const u16* nnz, IndexType count, const i32* biases, i32* output) const {
        const auto* biasvec = reinterpret_cast<const __m128i*>(biases);
        __m128i     acc[kRegs * 2];
        for (IndexType k = 0; k < kRegs * 2; ++k)
            acc[k] = biasvec[k];
        this->add_all(acc, expanded, weights_, nnz, count);
        auto* outptr = reinterpret_cast<__m128i*>(output);
        for (IndexType k = 0; k < kRegs * 2; ++k)
            outptr[k] = acc[k];
    }

   private:
    static constexpr IndexType kRegs = OutDims / 8;

    static FORCE_INLINE __m128i broadcast(const u32* expanded, IndexType e) {
        return _mm_set1_epi32(*reinterpret_cast<const int*>(reinterpret_cast<const u8*>(expanded) + e));
    }
    static FORCE_INLINE const u8* weights_of(const i8* weights, IndexType e) {
        return Base::keep_pointer(reinterpret_cast<const u8*>(weights) + usize(e) * (kRegs * 4));
    }

    // i16の和(sum)を符号拡張して、i32の和(acc)に足し込む。
    static FORCE_INLINE void widen_add(__m128i* acc, const __m128i* sum) {
        for (IndexType k = 0; k < kRegs; ++k)
        {
#if defined(USE_SSE41)
            const __m128i lo = _mm_cvtepi16_epi32(sum[k]);
            const __m128i hi = _mm_cvtepi16_epi32(_mm_unpackhi_epi64(sum[k], sum[k]));
#else
            const __m128i lo = _mm_srai_epi32(_mm_unpacklo_epi16(sum[k], sum[k]), 16);
            const __m128i hi = _mm_srai_epi32(_mm_unpackhi_epi16(sum[k], sum[k]), 16);
#endif
            acc[k * 2 + 0] = _mm_add_epi32(acc[k * 2 + 0], lo);
            acc[k * 2 + 1] = _mm_add_epi32(acc[k * 2 + 1], hi);
        }
    }

    // 2つのchunk(A,B)のpmaddubswの結果を、i16のlaneごとに交互に並べてpmaddwd(×1)で足す。
    static FORCE_INLINE void add_exact(__m128i* acc, const u32* expanded, const i8* weights, const u16* idx,
                                       IndexType n) {
        const __m128i ones = _mm_set1_epi16(1);
        IndexType     j    = 0;
        for (; j + 2 <= n; j += 2)
        {
            const __m128i inA = broadcast(expanded, idx[j + 0]);
            const __m128i inB = broadcast(expanded, idx[j + 1]);
            const u8*     pA  = weights_of(weights, idx[j + 0]);
            const u8*     pB  = weights_of(weights, idx[j + 1]);
            for (IndexType k = 0; k < kRegs; ++k)
            {
                const __m128i sA = _mm_maddubs_epi16(inA, Base::weight16(pA, k));
                const __m128i sB = _mm_maddubs_epi16(inB, Base::weight16(pB, k));
                acc[k * 2 + 0] = _mm_add_epi32(acc[k * 2 + 0], _mm_madd_epi16(_mm_unpacklo_epi16(sA, sB), ones));
                acc[k * 2 + 1] = _mm_add_epi32(acc[k * 2 + 1], _mm_madd_epi16(_mm_unpackhi_epi16(sA, sB), ones));
            }
        }
        if (j < n)
        {
            const __m128i in = broadcast(expanded, idx[j]);
            const u8*     p  = weights_of(weights, idx[j]);
            __m128i       sum[kRegs];
            for (IndexType k = 0; k < kRegs; ++k)
                sum[k] = _mm_maddubs_epi16(in, Base::weight16(p, k));
            widen_add(acc, sum);
        }
    }

    // 並べ直した重み。weights_[chunk * OutDims * 2 + 出力 * 2 + (0 or 1)]
    // 💡 出力16個なら隣り合う2つのchunkが、出力32個なら1つのchunkが、ちょうど1 cache line(64バイト)に入る。
    alignas(CacheLineSize) i8 weights_[OutDims * InDims];
};

// ------------------------------------------------------------------------------------
//  【B】4バイトchunkのままi16で足す方式
//   重みは層が持っているもの(本家の並び。chunk iごとに、出力の数 × 4バイト)を使うので、呼び出すたびに渡す。
// ------------------------------------------------------------------------------------
template <IndexType InDims, IndexType OutDims>
class FourByteSparse : public GroupedSparse<FourByteSparse<InDims, OutDims>, InDims / 4> {
    using Base = GroupedSparse<FourByteSparse, InDims / 4>;
    friend Base;

   public:
    static constexpr IndexType kNumChunks = InDims / 4;
    static_assert(InDims % 32 == 0 && OutDims % 4 == 0 && kIndexFitsU16<kNumChunks>);

    // 評価関数の読み込み時に、boundとGを決める。weight(o , i) : 出力o , 入力iの重み
    template <typename WeightAt>
    void init(WeightAt weight) {
        for (IndexType c = 0; c < kNumChunks; ++c)
        {
            int maxLane = 0;
            for (IndexType o = 0; o < OutDims; ++o)
                for (IndexType h = 0; h < 4; h += 2)
                    maxLane = std::max(maxLane, pair_bound(weight(o, c * 4 + h), weight(o, c * 4 + h + 1)));
            this->bound_[c] = u32(maxLane);
        }

        //  i16で足す方式(G個) : chunkごとに 添字・アドレス・bound・broadcastで約5 uop + 乗算R , 加算R
        //                       G個ごとに pmaddwd R , paddd R + 比較・loopで3 uop
        //  本家の方式          : chunkごとに 約3 uop + 3R uop(うち乗算2R)
        constexpr double R = double(kRegs);
        this->set_group_size(
          [](double G) { return snb_cycles(G * (5 + 2 * R) - R + 2 * R + 3, G * R + R,
                                           G * R + (G - 1) * R + 2 * R + G + (G - 1) + 3); },
          snb_cycles(3 + 3 * R, 2 * R, 1 + 3 * R));
    }

    // input(u8 , InDims個)から順伝播する。
    void propagate(const u8* input, const i8* weights, const i32* biases, i32* output) const {
        u16       nnz[kNumChunks];
        NnzWriter w(nnz);
        auto*     in = reinterpret_cast<const __m128i*>(input);
        for (IndexType i = 0; i < InDims / 32; ++i, in += 2)
            put_four_byte_chunks(_mm_load_si128(in), _mm_load_si128(in + 1), w);
        accumulate(input, nnz, IndexType(w.outp - nnz), weights, biases, output);
    }

    // put_four_byte_chunks()で作ったnnzから順伝播する。
    // 💡 inline展開しない。(呼び出し元の大きな関数に展開されると、レジスタが足りずにspillが増える)
#if defined(__GNUC__)
    __attribute__((noinline))
#elif defined(_MSC_VER)
    __declspec(noinline)
#endif
    void accumulate(const u8* input, const u16* nnz, IndexType count, const i8* weights, const i32* biases,
                    i32* output) const {
        const auto* biasvec = reinterpret_cast<const __m128i*>(biases);
        __m128i     acc[kRegs];
        for (IndexType k = 0; k < kRegs; ++k)
            acc[k] = biasvec[k];
        this->add_all(acc, input, weights, nnz, count);
        auto* outptr = reinterpret_cast<__m128i*>(output);
        for (IndexType k = 0; k < kRegs; ++k)
            outptr[k] = acc[k];
    }

   private:
    static constexpr IndexType kRegs = OutDims / 4;

    static FORCE_INLINE __m128i broadcast(const u8* input, IndexType e) {
        return _mm_set1_epi32(*reinterpret_cast<const i32*>(input + e));
    }
    static FORCE_INLINE const u8* weights_of(const i8* weights, IndexType e) {
        return Base::keep_pointer(reinterpret_cast<const u8*>(weights) + usize(e) * OutDims);
    }
    static FORCE_INLINE void widen_add(__m128i* acc, const __m128i* sum) {
        const __m128i ones = _mm_set1_epi16(1);
        for (IndexType k = 0; k < kRegs; ++k)
            acc[k] = _mm_add_epi32(acc[k], _mm_madd_epi16(sum[k], ones));
    }
    // chunkを1つずつ、本家と同じく(pmaddubsw → pmaddwd → paddd)足し込む。
    static FORCE_INLINE void add_exact(__m128i* acc, const u8* input, const i8* weights, const u16* idx,
                                       IndexType n) {
        for (IndexType j = 0; j < n; ++j)
        {
            const __m128i in = broadcast(input, idx[j]);
            const u8*     p  = weights_of(weights, idx[j]);
            for (IndexType k = 0; k < kRegs; ++k)
                SIMD::m128_add_dpbusd_epi32(acc[k], in, Base::weight16(p, k));
        }
    }
};

// この方式を使わない次元のときに、層のメンバーとして代わりに置くもの。
struct NoSparse {};

} // namespace YaneuraOu::Eval::NNUE::Layers

#endif // defined(NNUE_FC0_TWO_BYTE)
#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)
#endif // NNUE_LAYERS_SPARSE_INPUT_SSE_H_INCLUDED
