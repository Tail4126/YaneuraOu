// 🚀 [高速化] 1手詰め判定 (mate1ply_without_effect.cpp) で使う、敵玉の周りの利き。
//     (パッチ YaneuraOu-masterX-extra で追加したファイル。mate1ply_without_effect.cpp の途中で1回だけincludeする。
//      そのファイルの check_around_bb() , can_king_escape() を使うので、単独ではincludeできない)
//
//  mate_1ply_imp()が見つける詰みは、(桂による王手を除いて)すべて「敵玉の8近傍の升toへの駒打ち、
//  もしくはtoへの移動」であり、toには(打った駒・移動させた駒以外の)自駒の利きが必要である。
//  本家は、駒打ちの候補の升ごとにpos.attackers_to<Us>(to)を呼び出して利きの有無を調べる。
//  (飛車・角・金・銀と持っていれば、同じ升を何度も調べることになる)
//
//  そこで、8近傍に利きをつけうる自駒の利きを最初に1回だけまとめて求めておく。(king_zone())
//    ・駒打ち   : attackers_to<Us>(to) の代わりに zone.attacked & to を見るだけでよい。
//    ・attackedが空 : 移動させる駒はtoに利いていなければならないので、移動による詰みも無い。
//                     桂による詰みの可能性も無ければ、ここで即座にreturnできる。
//    ・玉の逃げ道 : 現局面で利きがない升が1つでもあれば、そこに逃げられる。(下のcan_king_escape())
//  判定結果(返す指し手)は本家と完全に同じ。(tools/tests/mate/mate1ply_compare.py で比べられる)

namespace {

	struct KingZone
	{
		// 敵玉の8近傍の升のうち、Us側の駒の利きがある升 (現在の盤面のoccupied bitboardにおける利き)
		Bitboard attacked;

		// 8近傍に利きを通しうる、Us側の遠方駒(香・角・馬・飛・龍)の、遠方駒としての利き
		// 💡 ある升fromにいる駒を取り除いたときに、その背後にいる遠方駒の利きが玉の8近傍まで
		//     新たに通ることがあるかは、(sliders & from) で判定できる。
		Bitboard sliders;
	};

	// Us側の駒のうち、敵玉(sq_king)の8近傍に利きをつけうる位置にいるものの利きを求める。
	//  CHECK_AROUND_BBは、駒が何もない盤面で8近傍に利きをつけうる升の集合なので、
	//  そこにいない駒は、他の駒の配置によらず8近傍に利きをつけられない。
	template <Color Us>
	KingZone king_zone(const Position& pos, Square sq_king)
	{
		// 歩は全部まとめてシフトするだけ。
		Bitboard sum = pawn_attacks_bb<Us>(pos.pieces(Us, PAWN));
		Bitboard slide_sum(ZERO);
		Bitboard bb;

		// ほとんどのケースにおいて候補になる駒は少ない。
		bb = pos.pieces(Us, KNIGHT) & check_around_bb<Us>(KNIGHT, sq_king);
		while (bb)
			sum |= knightEffect<Us>(bb.pop_lsb());

		bb = pos.pieces(Us, SILVER) & check_around_bb<Us>(SILVER, sq_king);
		while (bb)
			sum |= silverEffect<Us>(bb.pop_lsb());

		bb = pos.pieces(Us, GOLDS) & check_around_bb<Us>(GOLD, sq_king);
		while (bb)
			sum |= goldEffect<Us>(bb.pop_lsb());

		// 馬・龍・玉の、玉としての利き
		bb = pos.pieces(Us, HDK) & check_around_bb<Us>(KING, sq_king);
		while (bb)
			sum |= kingEffect(bb.pop_lsb());

		bb = pos.pieces(Us, LANCE) & check_around_bb<Us>(LANCE, sq_king);
		while (bb)
			slide_sum |= lanceEffect<Us>(bb.pop_lsb(), pos.pieces());

		bb = pos.pieces(Us, BISHOP_HORSE) & check_around_bb<Us>(BISHOP, sq_king);
		while (bb)
			slide_sum |= bishopEffect(bb.pop_lsb(), pos.pieces());

		bb = pos.pieces(Us, ROOK_DRAGON) & check_around_bb<Us>(ROOK, sq_king);
		while (bb)
			slide_sum |= rookEffect(bb.pop_lsb(), pos.pieces());

		return { (sum | slide_sum) & kingEffect(sq_king), slide_sum };
	}

	// 玉の逃げ道の判定 (駒打ち用)。Us : 玉の側。引数は、zoneのほかは本家の同名の関数と同じ。
	//  駒を打つと利きは遮断されることはあっても増えることはない(打った駒自身の利きはbb_avoidで
	//  別途扱っている)ので、現局面で相手の利きがない升には、駒を打たれたあとも逃げられる。
	//  これを最初にまとめて調べることで、升ごとのattackers_to()の呼び出しを省略する。
	template <Color Us>
	bool can_king_escape(const Position& pos, Square to, const Bitboard& bb_avoid, const Bitboard& slide, const KingZone& zone)
	{
		if (zone.attacked.andnot((bb_avoid | to | pos.pieces(Us)).andnot(kingEffect(pos.square<KING>(Us)))))
			return true;
		return can_king_escape<Us>(pos, to, bb_avoid, slide);
	}

	// 玉の逃げ道の判定 (移動用)
	//  fromの駒が動いても、fromに相手の遠方駒の利きが無いなら、新たに通る利きは無い。
	//  (玉を取り除いて考える件も同じ。いま王手はかかっていないので、玉の升を通り抜ける利きが生じるのは
	//   toに移動した駒(その利きはbb_avoidで扱う)か、fromが動いて開いた遠方駒だけである。)
	//  toに駒が来ることでは、利きは遮断されることはあっても増えない。
	//  よってその場合、現局面で相手の利きがない升には、この移動のあとも逃げられる。
	template <Color Us>
	bool can_king_escape(const Position& pos, Square from, Square to, const Bitboard& bb_avoid, const Bitboard& slide, const KingZone& zone)
	{
		if (!(zone.sliders & from)
			&& zone.attacked.andnot((bb_avoid | to | pos.pieces(Us)).andnot(kingEffect(pos.square<KING>(Us)))))
			return true;
		return can_king_escape<Us>(pos, from, to, bb_avoid, slide);
	}

} // namespace
