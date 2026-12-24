// Common SFNN without PSQT network implementation.
// Architecture headers should only select types and constants.
// PSQTを持たないSFNNネットワークの共通実装。
// 各architectureヘッダーでは型と定数の選択を行う。

#ifndef NNUE_SFNN_NETWORK_H_INCLUDED
#define NNUE_SFNN_NETWORK_H_INCLUDED

#include "../../config.h"

#if defined(EVAL_NNUE) || defined(EVAL_SFNN)

#include "../nnue_common.h"
#include "../layers/affine_transform.h"
#include "../layers/affine_transform_sparse_input.h"
#include "../layers/clipped_relu.h"
#include "../layers/sqr_clipped_relu.h"
#include "sfnn_l1x.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <type_traits>

namespace YaneuraOu::Eval::NNUE {

// L2InDims : fc_1の入力数 (kHidden1Dims × 2 。_l1neg なら × 3)
template <typename Fc0Layer, IndexType L2InDims, IndexType Hidden2Dims, bool PackedTail>
struct SfnnNetworkBuffer;

template <typename Fc0Layer, IndexType L2InDims, IndexType Hidden2Dims>
struct alignas(CacheLineSize) SfnnNetworkBuffer<Fc0Layer, L2InDims, Hidden2Dims, false> {
	alignas(CacheLineSize) typename Fc0Layer::OutputBuffer fc_0_out;
	alignas(CacheLineSize) typename Layers::SqrClippedReLU<L2InDims>::OutputType
	    ac_sqr_0_out[ceil_to_multiple<IndexType>(L2InDims, 32)];
	alignas(CacheLineSize) typename Layers::AffineTransform<L2InDims, Hidden2Dims>::OutputBuffer fc_1_out;
	alignas(CacheLineSize) typename Layers::ClippedReLU<Hidden2Dims>::OutputBuffer ac_1_out;
	alignas(CacheLineSize) typename Layers::AffineTransform<Hidden2Dims, 1>::OutputBuffer fc_2_out;
};

template <typename Fc0Layer, IndexType L2InDims, IndexType Hidden2Dims>
struct alignas(CacheLineSize) SfnnNetworkBuffer<Fc0Layer, L2InDims, Hidden2Dims, true> {
	alignas(CacheLineSize) typename Fc0Layer::OutputBuffer fc_0_out;
	alignas(CacheLineSize) typename Layers::AffineTransform<Hidden2Dims, 1>::OutputBuffer fc_2_out;
};

template <typename Fc0Layer, IndexType InputDims, IndexType Hidden1Dims, IndexType Hidden2Dims,
          bool UseShortcut = (Hidden1Dims % 8 == 7), u32 L1xSpec = 0>
struct SfnnNetwork {
	Fc0Layer fc_0;
	Layers::ClippedReLU<Hidden1Dims> ac_0;
	Layers::SqrClippedReLU<Hidden1Dims> ac_sqr_0;
	// fc_1の入力 : [SqrClippedReLU , ClippedReLU] (_l1neg なら後ろに 負の側のClippedReLU も)
	static constexpr bool      kL1Neg   = (L1xSpec & kSfnnL1Neg) != 0;
	static constexpr IndexType kL2InDims = Hidden1Dims * (kL1Neg ? 3 : 2);
	Layers::AffineTransform<kL2InDims, Hidden2Dims> fc_1;
	Layers::ClippedReLU<Hidden2Dims> ac_1;
	Layers::AffineTransform<Hidden2Dims, 1> fc_2;

	using OutputType = i32;
	static constexpr IndexType OutputDimensions = 1;
	static constexpr IndexType TransformedFeatureDimensions = InputDims;
	static constexpr IndexType kHidden1Dims = Hidden1Dims;
	static constexpr IndexType FC_1_OUTPUTS = Hidden2Dims;
	static constexpr bool kUseShortcut = UseShortcut;
	// Stockfishと同じくfc_0の物理的な出力数。ショートカットがある場合はその1出力も含む。
	static constexpr IndexType FC_0_OUTPUTS = kHidden1Dims + (kUseShortcut ? 1 : 0);
	static constexpr u32       kL1xSpec   = L1xSpec;
	static constexpr IndexType kL1xInputs = sfnn_l1x_dims(L1xSpec);
	// 温度計の区間 (sfnn_l1x.h の sfnn_l1x_segments() を参照)
	static constexpr SfnnL1xSegments kL1xSeg      = sfnn_l1x_segments(L1xSpec);
	static constexpr IndexType       kL1xSegments = kL1xSeg.count;
	static_assert(kL1xSegments == 0 || kL1xSeg.bit[kL1xSegments - 1] + kL1xSeg.len[kL1xSegments - 1] == kL1xInputs,
	              "SFNN l1x segments must cover all inputs");
	static_assert((kL1xSpec & ~(kSfnnL1xDecl | kSfnnL1xKingPos | kSfnnL1xHand | kSfnnL1xProgress
	                            | kSfnnL1xPawnFile | kSfnnL1xPawnRank | 0xFF00u | kSfnnL1Neg)) == 0,
	              "unknown SFNN l1x input group");
	static_assert(!((kL1xSpec & kSfnnL1xPawnFile) && (kL1xSpec & kSfnnL1xPawnRank)),
	              "SFNN l1pawnfile and l1pawnrank cannot be used together (l1pawnrank includes l1pawnfile)");
	static_assert(!(kL1xSpec & kSfnnL1xProgress)
	              || sfnn_l1x_progress_buckets(kL1xSpec) == 2 || sfnn_l1x_progress_buckets(kL1xSpec) == 3
	              || sfnn_l1x_progress_buckets(kL1xSpec) == 4 || sfnn_l1x_progress_buckets(kL1xSpec) == 8
	              || sfnn_l1x_progress_buckets(kL1xSpec) == 16 || sfnn_l1x_progress_buckets(kL1xSpec) == 32,
	              "SFNN l1progressN must be N = 2, 3, 4, 8, 16 or 32");
	static_assert(kL1xInputs <= kSfnnL1xMaxDims, "SFNN l1x inputs must be at most 512");

	// l1xの入力の重み。[bit][fc_0の出力] の順。nn.binと同じ形。(kL1xInputs == 0 のときは使わない)
	std::int8_t l1x_w[kL1xInputs > 0 ? kL1xInputs * FC_0_OUTPUTS : 1];

	// 評価時に足す表。[区間の row + n][fc_0の出力] = 127 × (その区間の下から n 個の bit の重みの和)
	// (n = 0 の行は 0。読み込み時に l1x_w から作る)
	alignas(CacheLineSize) i32 l1x_table[kL1xInputs > 0 ? kL1xSeg.rows : 1][FC_0_OUTPUTS];

	void build_l1x_table() {
		if constexpr (kL1xInputs > 0) {
			for (IndexType s = 0; s < kL1xSegments; ++s)
				for (IndexType o = 0; o < FC_0_OUTPUTS; ++o) {
					i32 sum = 0;
					l1x_table[kL1xSeg.row[s]][o] = 0;
					for (IndexType k = 0; k < kL1xSeg.len[s]; ++k) {
						sum += 127 * static_cast<i32>(l1x_w[(kL1xSeg.bit[s] + k) * FC_0_OUTPUTS + o]);
						l1x_table[kL1xSeg.row[s] + k + 1][o] = sum;
					}
				}
		}
	}

	static_assert(kHidden1Dims % 8 == 0 || kHidden1Dims % 8 == 7,
	              "SFNN H1 must be 8n without shortcut, or 8n-1 with shortcut.");
	static_assert(kUseShortcut == (kHidden1Dims % 8 == 7),
	              "SFNN shortcut is enabled only when H1 is 8n-1.");

#if defined(USE_AVX512)
	static constexpr bool kUsePackedTail = FC_1_OUTPUTS == 64;
#else
	static constexpr bool kUsePackedTail = false;
#endif

	using Buffer = SfnnL1xBuffer<SfnnNetworkBuffer<Fc0Layer, kL2InDims, FC_1_OUTPUTS, kUsePackedTail>,
	                               kL1xSegments>;
	static constexpr usize BufferSize = sizeof(Buffer);

	static constexpr u32 get_hash_value() {
		return 0x6333718Au ^ sfnn_l1x_hash_xor(kL1xSpec);
	}

	// l1xの入力 (区間ごとの n) を、propagate*()に渡すbufferに書いておく。(kL1xInputs > 0 のときだけ使う)
	// counts : kL1xSegments 個。counts[s] は 0..区間 s の長さ。
	static void set_l1x_counts([[maybe_unused]] char* buffer, [[maybe_unused]] const u8* counts) {
		if constexpr (kL1xSegments > 0) {
			auto& buf = *reinterpret_cast<Buffer*>(buffer);
			std::memcpy(buf.l1x_counts, counts, kL1xSegments);
		}
	}

	// nn.binでは、fc_0の後ろに、有効なグループごとに
	// (_l1decl , _l1kingpos , _l1hand , _l1progressN , _l1pawnfile , _l1pawnrank の順)
	//   u32 magic , u32 入力数 , int8 w[入力数][fc_0の出力数]
	// を置く。
	static bool read_l1x_block(std::istream& stream, u32 magic, IndexType dims, std::int8_t* w) {
		const u32 m = read_little_endian<u32>(stream);
		const u32 d = read_little_endian<u32>(stream);
		if (!stream || m != magic || d != dims)
			return false;
		stream.read(reinterpret_cast<char*>(w), std::streamsize(dims) * FC_0_OUTPUTS);
		return !stream.fail();
	}

	// 有効なグループを、並びの順に f(magic, 入力数) で呼び出す。f が false を返したらそこでやめる。
	template <typename F>
	static bool for_each_l1x_group(F&& f) {
		if constexpr (kL1xSpec & kSfnnL1xDecl)
			if (!f(kSfnnL1xDeclMagic, kSfnnL1xDeclDims)) return false;
		if constexpr (kL1xSpec & kSfnnL1xKingPos)
			if (!f(kSfnnL1xKingPosMagic, kSfnnL1xKingPosDims)) return false;
		if constexpr (kL1xSpec & kSfnnL1xHand)
			if (!f(kSfnnL1xHandMagic, kSfnnL1xHandDims)) return false;
		if constexpr (kL1xSpec & kSfnnL1xProgress)
			if (!f(kSfnnL1xProgressMagic, sfnn_l1x_progress_dims(kL1xSpec))) return false;
		if constexpr (kL1xSpec & kSfnnL1xPawnFile)
			if (!f(kSfnnL1xPawnFileMagic, kSfnnL1xPawnFileDims)) return false;
		if constexpr (kL1xSpec & kSfnnL1xPawnRank)
			if (!f(kSfnnL1xPawnRankMagic, kSfnnL1xPawnRankDims)) return false;
		return true;
	}

	bool read_l1x_parameters([[maybe_unused]] std::istream& stream) {
		if constexpr (kL1xInputs > 0) {
			std::int8_t* w = l1x_w;
			const bool ok = for_each_l1x_group([&](u32 magic, IndexType dims) {
				if (!read_l1x_block(stream, magic, dims, w))
					return false;
				w += dims * FC_0_OUTPUTS;
				return true;
			});
			if (ok)
				build_l1x_table();
			return ok;
		}
		return true;
	}

	bool read_parameters(std::istream& stream) {
		return fc_0.read_parameters(stream) && read_l1x_parameters(stream)
            && ac_0.read_parameters(stream)
            && fc_1.read_parameters(stream) && ac_1.read_parameters(stream)
            && fc_2.read_parameters(stream);
	}


	static typename decltype(ac_0)::OutputType clipped_relu_value(i32 value) {
		const auto shifted = value >> WeightScaleBits;
		if (shifted <= 0)
			return 0;
		if (shifted >= 127)
			return 127;
		return static_cast<typename decltype(ac_0)::OutputType>(shifted);
	}

	static typename decltype(ac_sqr_0)::OutputType sqr_clipped_relu_value(i32 value) {
		const auto sqr = (static_cast<long long>(value) * value) >> (2 * WeightScaleBits + 7);
		return static_cast<typename decltype(ac_sqr_0)::OutputType>(sqr >= 127 ? 127 : sqr);
	}

	// _l1neg : 負の側のClippedReLU。clipped_relu_value(-value) と同じ (value = INT_MIN でもあふれないように 64 bit で)。
	static typename decltype(ac_0)::OutputType neg_clipped_relu_value(i32 value) {
		const long long shifted = (-static_cast<long long>(value)) >> WeightScaleBits;
		return static_cast<typename decltype(ac_0)::OutputType>(shifted <= 0 ? 0 : shifted >= 127 ? 127 : shifted);
	}

	// fc_1の入力を作る。[SqrClippedReLU , ClippedReLU (, 負の側のClippedReLU)] の順。
	void make_hidden1_input(const typename decltype(fc_0)::OutputType* input,
	                      typename decltype(ac_sqr_0)::OutputType* output) const {
		ac_sqr_0.propagate_pair(input, output, output + kHidden1Dims);
		if constexpr (kL1Neg)
			for (IndexType i = 0; i < kHidden1Dims; ++i)
				output[kHidden1Dims * 2 + i] = neg_clipped_relu_value(input[i]);
		std::fill(output + kL2InDims,
		          output + ceil_to_multiple<IndexType>(kL2InDims, 32),
		          typename decltype(ac_sqr_0)::OutputType{0});
	}

	static void make_hidden1_input_packed(const typename decltype(fc_0)::OutputType* input,
	                                   u32* output) {
		constexpr IndexType kPackedWords = ceil_to_multiple<IndexType>(kL2InDims, 8) / 4;
		if constexpr (kHidden1Dims == 7 && !kL1Neg) {
			const auto s0 = static_cast<u32>(sqr_clipped_relu_value(input[0]));
			const auto s1 = static_cast<u32>(sqr_clipped_relu_value(input[1]));
			const auto s2 = static_cast<u32>(sqr_clipped_relu_value(input[2]));
			const auto s3 = static_cast<u32>(sqr_clipped_relu_value(input[3]));
			const auto s4 = static_cast<u32>(sqr_clipped_relu_value(input[4]));
			const auto s5 = static_cast<u32>(sqr_clipped_relu_value(input[5]));
			const auto s6 = static_cast<u32>(sqr_clipped_relu_value(input[6]));
			const auto c0 = static_cast<u32>(clipped_relu_value(input[0]));
			const auto c1 = static_cast<u32>(clipped_relu_value(input[1]));
			const auto c2 = static_cast<u32>(clipped_relu_value(input[2]));
			const auto c3 = static_cast<u32>(clipped_relu_value(input[3]));
			const auto c4 = static_cast<u32>(clipped_relu_value(input[4]));
			const auto c5 = static_cast<u32>(clipped_relu_value(input[5]));
			const auto c6 = static_cast<u32>(clipped_relu_value(input[6]));
			output[0] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
			output[1] = s4 | (s5 << 8) | (s6 << 16) | (c0 << 24);
			output[2] = c1 | (c2 << 8) | (c3 << 16) | (c4 << 24);
			output[3] = c5 | (c6 << 8);
		} else {
			std::memset(output, 0, kPackedWords * sizeof(u32));
			auto bytes = reinterpret_cast<typename decltype(ac_sqr_0)::OutputType*>(output);
			for (IndexType i = 0; i < kHidden1Dims; ++i)
				bytes[i] = sqr_clipped_relu_value(input[i]);
			for (IndexType i = 0; i < kHidden1Dims; ++i)
				bytes[kHidden1Dims + i] = clipped_relu_value(input[i]);
			if constexpr (kL1Neg)
				for (IndexType i = 0; i < kHidden1Dims; ++i)
					bytes[kHidden1Dims * 2 + i] = neg_clipped_relu_value(input[i]);
		}
	}

	// 立っているl1xのbitの重みを、fc_0の出力に足す。
	// (fc_0の入力に0/127の入力を足して計算するのと同じ整数の結果になる)
	template <typename BufferType>
	void add_l1x([[maybe_unused]] BufferType& buf) const {
		if constexpr (kL1xInputs > 0) {
			// 区間ごとに、表の1行 (下から n 個の重みの和) を足す。n = 0 の行は 0 なので、分岐しないで足す。
			i32 acc[FC_0_OUTPUTS] = {};
			for (IndexType s = 0; s < kL1xSegments; ++s) {
				ASSERT_LV3(buf.l1x_counts[s] <= kL1xSeg.len[s]);
				const i32* row = l1x_table[kL1xSeg.row[s] + buf.l1x_counts[s]];
				for (IndexType o = 0; o < FC_0_OUTPUTS; ++o)
					acc[o] += row[o];
			}
			for (IndexType o = 0; o < FC_0_OUTPUTS; ++o)
				buf.fc_0_out[o] += acc[o];
		}
	}

	template <typename BufferType>
	const OutputType* propagate_tail(BufferType& buf) const {
		add_l1x(buf);
		if constexpr (kUsePackedTail) {
			u32 ac_sqr_0_packed[ceil_to_multiple<IndexType>(kL2InDims, 8) / 4];
			make_hidden1_input_packed(buf.fc_0_out, ac_sqr_0_packed);
			fc_1.propagate_clipped_relu_packed_to_output(ac_sqr_0_packed, fc_2, buf.fc_2_out);
		} else {
			make_hidden1_input(buf.fc_0_out, buf.ac_sqr_0_out);
			fc_1.propagate(buf.ac_sqr_0_out, buf.fc_1_out);
			ac_1.propagate(buf.fc_1_out, buf.ac_1_out);
			fc_2.propagate(buf.ac_1_out, buf.fc_2_out);
		}

		if constexpr (kUseShortcut)
			buf.fc_2_out[0] += buf.fc_0_out[kHidden1Dims];
		return buf.fc_2_out;
	}

	const OutputType* propagate(const TransformedFeatureType* transformedFeatures, char* buffer) const {
		auto& buf = *reinterpret_cast<Buffer*>(buffer);
		fc_0.propagate(transformedFeatures, buf.fc_0_out);
		return propagate_tail(buf);
	}

#if defined(NNUE_FC0_TWO_BYTE)
	// 🚀 (パッチ) FTの出力と一緒に列挙した非ゼロのchunkから順伝播する。(../sfnn_sse.h , ../layers/sparse_input_sse.h)
	static constexpr bool kTwoByteInput  = Layers::AcceptsTwoByte<Fc0Layer>::value;
	static constexpr bool kFourByteInput = Layers::AcceptsFourByte<Fc0Layer>::value;

	const OutputType* propagate_two_byte(const u32* expanded, const u16* nnz, IndexType count, char* buffer) const {
		auto& buf = *reinterpret_cast<Buffer*>(buffer);
		fc_0.propagate_two_byte(expanded, nnz, count, buf.fc_0_out);
		return propagate_tail(buf);
	}
	const OutputType* propagate_four_byte(const TransformedFeatureType* transformedFeatures, const u16* nnz,
	                                      IndexType count, char* buffer) const {
		auto& buf = *reinterpret_cast<Buffer*>(buffer);
		fc_0.propagate_four_byte(transformedFeatures, nnz, count, buf.fc_0_out);
		return propagate_tail(buf);
	}
#endif

#if defined(USE_AVX512)
	template <typename AccumulationType>
	const OutputType* propagate_from_accumulator(const AccumulationType& accumulation,
	                                           Color sideToMove,
	                                           char* buffer) const {
		auto& buf = *reinterpret_cast<Buffer*>(buffer);
#if defined(NNUE_SFNN_FUSED_FT)
		if constexpr (FC_0_OUTPUTS == 16
		              && std::is_same_v<Fc0Layer, Layers::AffineTransformSparseInput<TransformedFeatureDimensions, 16>>)
			fc_0.template propagate_sfnn16_from_accumulator<TransformedFeatureDimensions>(accumulation, sideToMove, buf.fc_0_out);
		else
			fc_0.template propagate_sfnn_from_accumulator<TransformedFeatureDimensions>(accumulation, sideToMove, buf.fc_0_out);
#else
		fc_0.template propagate_sfnn_from_accumulator<TransformedFeatureDimensions>(accumulation, sideToMove, buf.fc_0_out);
#endif
		return propagate_tail(buf);
	}
#endif
};

} // namespace YaneuraOu::Eval::NNUE

#endif // defined(EVAL_NNUE) || defined(EVAL_SFNN)

#endif // NNUE_SFNN_NETWORK_H_INCLUDED
