// metal/src/engine/window_chain.inc (included by window.cpp, inside namespace strata::metal_engine) - the GPU-driven decode rounds
// (STRATA_METAL_CHAIN=1, off by default): Window::gr_* (members in window_chain_members.inc), the round's head and the NaN test
// hook's host side (window.cpp's hooks), and the chain_* functions of strata/program/metal_chain.hpp that generate.cpp's decode loops
// call.  The kernels are msl/chain.metal's; the ring words' tags chain_ring.h's; the position slots pos_slots.h's.

namespace {
constexpr size_t NF_PARTS = 128, NF_OUT = 4 * MAXT * NF_PARTS;   // gnf_: argmax_part#nf's flags, then argmax_final#nf's per row
}  // namespace

// A GPU-driven round's head (encode_window with EncMode::chain_head), after the window's logits: STRATA_METAL_NAN_AT's row (the
// round's GrLim slot names it), then the round's argmax with the #879 row flags or (P2) its sampler; STRATA_METAL_LOGPOS copies
// row 0 to the round's host slot
void Window::gr_head(std::vector<mtl::Dispatch>& ds, int Tn, const EncMode& m) {
    if (nan_env_) {   // STRATA_METAL_NAN_AT (test hook): the row the round's GrLim slot names
        mtl::Dispatch d;
        d.p = P(lgr_, "chain_nan", {}, "chain_nan");
        d.args = {mtl::Arg::B(gctl_), mtl::Arg::B(glim_), mtl::Arg::B(lm_), mtl::Arg::V((uint32_t) n_vocab_)};
        d.grid[0] = (uint32_t) ((n_vocab_ + 255) / 256);
        d.tg[0] = 256;
        push(ds, d);
    }
    if (m.samp > 0) {
        // a sampled round (P2): the host path's sample_run after its window's argmax, here in place of it - the same two dispatches
        // (encode_sampler), the request's SampArgs / bias / penalty rows from the chain's buffers (the counter and the rows written by
        // this round's pen_rows), and each row's #879 fact on the raw logits (SAMP_NF) in gnf_ for chain_accept
        if (gr_logpos_ && Tn == 1) {   // STRATA_METAL_LOGPOS: row 0 to the round's host slot (beside the sampler)
            mtl::Dispatch d;
            d.p = P(lgr_, "chain_lpcopy", {}, "chain_lpcopy");
            d.args = {mtl::Arg::B(gctl_), mtl::Arg::B(lm_), mtl::Arg::B(glp_), mtl::Arg::V((uint32_t) n_vocab_)};
            d.grid[0] = (uint32_t) ((n_vocab_ + 255) / 256);
            d.tg[0] = 256;
            push(ds, d);
            nb_ = true;
        }
        SampEnc se;
        se.args = mtl::Arg::B(gsa_);
        se.bias = &gsb_;
        se.hist = &ghs_;
        se.nfp = &gnf_;
        se.nf_out = NF_OUT;
        if (m.samp == 3) { se.cntt = &gcnt_; se.delta = &ghs_; }
        encode_sampler(ds, 0, Tn, se);
    } else {
        // a round's argmax also leaves each row's #879 fact (sample.metal ARG_NF: the host's bit test) in gnf_ for chain_accept
        ArgArgs a{(uint32_t) n_vocab_, 120};
        mtl::Dispatch d1, d2;
        d1.p = P(lsmp_, "argmax_part", mtl::Constants().b(40, true), "argmax_part#nf");
        d1.args = {mtl::Arg::B(lm_), mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::V(a)};
        d1.args.push_back(mtl::Arg::B(gnf_));
        d1.grid[0] = 120;
        d1.grid[1] = Tn;
        d1.tg[0] = 256;
        push(ds, d1);
        if (gr_logpos_ && Tn == 1) {   // STRATA_METAL_LOGPOS: row 0 to the round's host slot (beside the argmax)
            mtl::Dispatch d;
            d.p = P(lgr_, "chain_lpcopy", {}, "chain_lpcopy");
            d.args = {mtl::Arg::B(gctl_), mtl::Arg::B(lm_), mtl::Arg::B(glp_), mtl::Arg::V((uint32_t) n_vocab_)};
            d.grid[0] = (uint32_t) ((n_vocab_ + 255) / 256);
            d.tg[0] = 256;
            nb_ = true;
            push(ds, d);
        }
        d2.p = P(lsmp_, "argmax_final", mtl::Constants().b(40, true), "argmax_final#nf");
        d2.args = {mtl::Arg::B(apv_), mtl::Arg::B(api_), mtl::Arg::B(tokout_), mtl::Arg::V(a)};
        d2.args.push_back(mtl::Arg::B(gnf_));
        d2.args.push_back(mtl::Arg::B(gnf_, NF_OUT));
        d2.grid[0] = Tn;
        d2.tg[0] = 256;
        push(ds, d2);
    }
}

// STRATA_METAL_NAN_AT (test hook) on the host path: Window::run arms the row of a head window (ninj_), encode_window's nan_rows writes
// the NaN there
void Window::nan_arm(int64_t pos0, int Tn) {
    nan_env();
    if (nan_env_) {
        ninj_.as<int32_t>()[0] = nan_row_for(pos0, Tn);
        ninj_.as<int32_t>()[1] = nan_all_ ? 1 : 0;
    }
}
void Window::nan_rows_push(std::vector<mtl::Dispatch>& ds) {
    mtl::Dispatch d;
    d.p = P(lnan_, "nan_rows", {}, "nan_rows");
    d.args = {mtl::Arg::B(ninj_), mtl::Arg::B(lm_), mtl::Arg::V((uint32_t) n_vocab_)};
    d.grid[0] = (uint32_t) ((n_vocab_ + 255) / 256);
    d.tg[0] = 256;
    push(ds, d);
}

// ================================================================================================ GPU-driven rounds
// (STRATA_METAL_CHAIN=1 in generate.cpp's decode loops, off by default.)  See the class's comment and msl/chain.metal.  The host's
// part of a round r, in the order it happens:
//   gr_accept   waits for round r's first publish event (chain_accept is complete: Metal's synchronization point for what it
//               wrote), reads the accepted count, the outputs and the non-finite row mask from the ring
//   gr_go       the round's go (or its drop: a STOP the host saw before it took the outputs): the GPU waits for it before the round's
//               commit (the tail undo, the PLE history, a penalised head's tail ring, the GDN fold).  On a go the session's token pair advances (Window::commit) and
//               the PLE table rows of the next window's first token start reading
//   gr_draft    waits for draft j's publish event (the window rule asks for them one by one); reads ahead its PLE rows
//   gr_submit   writes round r + 1's GrLim slot (its window rows: the host's by mask, else the GPU's), commits its buffer (encoded
//               during round r), puts the PLE rows in emb_, signals the event that round r + 1 waits for after its layer 0, and
//               encodes round r + 2's candidates
//   gr_end      signals every event value a committed buffer waits for, waits for the buffers in flight and hands the state back to
//               the host path (pend_fold_ 0, hp_, last_*); a buffer that failed fails the chain (the caller ends)
// The chain event's values: round r waits for 2r + 1 after its layer 0 (the PLE rows) and for 2r + 2 before its commit (the go).
namespace {
constexpr size_t CS_QA = 0, CS_QM = 2048, CS_GRID = 2304, CS_GRID1 = 2432, CS_MC = 2560, CS_MD = 4352, CS_GDN = 7936, CS_ST = 8192, CS_BYTES = 16384;
enum : int { ST_P = 0, ST_ROUND = 1, ST_W = 2, ST_A = 10, ST_OUT = 11, ST_TOKA = 19, ST_D = 20, ST_NS = 27, ST_DRUN = 28, ST_KEEP = 29,
             ST_MAXC = 32, ST_EPS = 33, ST_HK = 34, ST_HV = 35, ST_CH = 36, ST_MAXT = 37, ST_NEXTP = 38, ST_NV = 39, ST_GEN = 40 };
constexpr int RING_WORDS = 32, RW_A = 0, RW_OUT = 1, RW_NF = 9, RW_D = 11;
constexpr size_t LIM_SLOT = 256;                       // glim_: one GrLimDev a round, slot round & 3
// the sampled head's block gsa_ (msl/chain.metal SA_*): SampArgs at 0 (its counter at SA_CTR), the penalty tail's length at SA_NT,
// PenArgs at SA_PEN; the tail ring's size (> 4096 + MAXT, a power of two) and the longest penalty row
constexpr size_t SA_CTR = 60, SA_NT = 128, SA_PEN = 144, SA_BYTES = 256;
constexpr int PEN_RING = 8192, PEN_H = 4096, PEN_DL = 8;
struct PenArgsDev { uint32_t T, h, mask, cnt; };
static_assert(PEN_DL == MAXT && PEN_RING >= PEN_H + MAXT, "pen_rows#cnt: a row's additions / removals are at most MAXT (sample.metal SAMP_DL); the ring outlasts h + a round");
// msl/chain.metal GrLim
struct GrLimDev {
    uint32_t bound, hold; int32_t rem_free, rem_hold; uint32_t hold_id, n_eos; int32_t nan_row; uint32_t nan_all; uint32_t gen;
    uint32_t mask, k4; float k4_minp; uint32_t drop, r13, r14, r15;
    uint32_t hw[8];
};
static_assert(sizeof(GrLimDev) == 96 && sizeof(GrLimDev) <= LIM_SLOT, "GrLim = msl/chain.metal's");
struct GrEmbArgs { uint32_t n, row_bytes, j; };
// a ring word, read after the round's publish event (the acquire fence orders the loads after the event's observation)
inline uint64_t ring_word(const mtl::Buffer& ring, int64_t round, int k) {
    const volatile uint64_t* w = (const volatile uint64_t*) ring.ptr + (size_t) (round & 3) * RING_WORDS + (size_t) k;
    return *w;
}
// a ring word's tag (chain_ring.h).  A word of the right round but another generation is a stale chain's (a request or a slot before
// this one): said on stderr, then the caller's error ends the chain
inline bool ring_has(uint64_t v, int64_t round, uint32_t gen) {
    const int c = strata_metal::ring_check(v, round, gen);
    if (c == 2)
        std::fprintf(stderr, "strata metal: chain ring word of round %lld carries generation %u, the chain is at %u (a stale chain's)\n",
                     (long long) round, (uint32_t) (v >> 32) & 0xFFu, gen & 0xFFu);
    return c == 0;
}
// the publish event's values: round r signals 16r + 1 (chain_accept), 16r + 2 + j (draft j)
inline uint64_t pub_v(int64_t round, int k) { return 16 * (uint64_t) round + (uint64_t) k; }
// the chain event's values round r waits for: its PLE rows (after layer 0) and its go (before its commit)
inline uint64_t ev_ple(int64_t round) { return 2 * (uint64_t) round + 1; }
inline uint64_t ev_go(int64_t round) { return 2 * (uint64_t) round + 2; }
inline int32_t clamp30(int64_t v) { return (int32_t) std::clamp<int64_t>(v, -(int64_t(1) << 30), int64_t(1) << 30); }
}  // namespace

uint32_t* Window::gr_st() const { return (uint32_t*) (gctl_.as<uint8_t>() + CS_ST); }

bool Window::gr_able(std::string& why) {
    if (cx_ == nullptr) why = "the decode window is not up";
    else if (!mtp_on_ || !chain_) why = "no MTP draft round in one command buffer (STRATA_METAL_MTP_CHAIN, the embedding type)";
    else if (stream_) why = "SSD streaming of the experts";
    else if (lp_ != nullptr) why = "the looped core (--loop-adapter)";
    else if (taps_on_) why = "DFlash2 taps";
    else if (rows_) why = "batch rows in the window";
    else return true;
    return false;
}

// the PLE table rows of the next window's tokens tok[0..n): each row's n-gram from the session's token pair as it stands after
// the current round's commit, advanced through the tokens before it (Window::run's rule)
void Window::gr_ple_rows(const int32_t* tok, int n, uint32_t* rows) const {
    int32_t prev[2] = {ss_->ple_prev[0], ss_->ple_prev[1]};
    for (int t = 0; t < n; ++t) {
        strata::kernels::ngram_rows(&tok[t], prev, 1, main_ss_->ple.consts, rows + (size_t) t * strata::kernels::PLE_N_HEADS);
        prev[0] = prev[1];
        prev[1] = tok[t];
    }
}

bool Window::gr_gather(int Tn, std::string& err) {
    if (!ple_on_) return true;
    if (++n_gather_ == fault_gather_) { err = "metal chain: STRATA_METAL_CHAIN_FAULT: an injected PLE read failure"; return false; }
    uint32_t rows[MAXT * strata::kernels::PLE_N_HEADS];
    gr_ple_rows(gr_W_, Tn, rows);
    return main_ss_->ple.table->gather_batch(rows, (size_t) Tn, emb_.as<float>(), err);
}

// --vision: the M-RoPE cells the rounds read, copied into mrope_ ahead of them.  gr_begin copies [p, p + 512) with nothing in
// flight; later copies start at gr_mrope_hi_, which stays >= p + 250 for every committed round's first cell p (a round
// advances p by at most MAXT and a copy happens once p + 256 passes the end), while a round reads cells below p + 2 MAXT: the host
// never writes a cell a buffer in flight reads.  mrope_sync stops at the host table's end (g_mrope_cells).
void Window::gr_mrope_ahead(int64_t p) {
    if (!mrope_on()) return;
    if (p + 256 <= gr_mrope_hi_) return;
    const int64_t from = std::max<int64_t>(gr_mrope_hi_, p);
    mrope_sync(from, 512);
    gr_mrope_hi_ = from + 512;
}

// the fold of the round's kept rows at its end: Window::fold with the window's own size and commit = 0x100 | (a + 1) from gctl_
// (gdn.metal: bitwise the commit of an (a + 1)-token step), reading the history parity hp and writing the other.  Its grid is gdg_
// slot 0 (chain_gate: G_HV, or zero for a dropped round)
void Window::gr_fold(std::vector<mtl::Dispatch>& ds, int Tn, int hp) {
    nb_ = false;
    for (const auto& [gi, l] : gdn_slots()) {
        const std::string b = "blk." + std::to_string(l) + ".";
        const size_t o_qkv = (size_t) gi * MAXT * G_CONV * 4, o_ab = (size_t) gi * MAXT * G_HV * 4, o_z = (size_t) gi * MAXT * G_ZV * 4;
        mtl::Dispatch d;
        d.p = P(lgdn_, "gdn_step", mtl::Constants().i(2, Tn), "gdn_step#" + std::to_string(Tn));
        d.args = {mtl::Arg::B(gst_[(size_t) gi]), mtl::Arg::B(ghist_[hp][(size_t) gi]), mtl::Arg::B(qkvL_, o_qkv),
                  mtl::Arg::B(alL_, o_ab), mtl::Arg::B(beL_, o_ab), mtl::Arg::B(zL_, o_z),
                  mtl::Arg::B(W_, T(b + "ssm_conv1d.weight").offset), mtl::Arg::B(W_, T(b + "ssm_dt.bias").offset),
                  mtl::Arg::B(W_, T(b + "ssm_a").offset), mtl::Arg::B(W_, T(b + "ssm_norm.weight").offset),
                  mtl::Arg::B(ydump_), mtl::Arg::B(gctl_, CS_GDN), mtl::Arg::B(ghist_[1 - hp][(size_t) gi])};
        d.grid[0] = G_HV;
        d.tg[0] = 512;
        d.indirect = &gdg_;
        d.ind_off = 0;
        push(ds, d);
        nb_ = true;   // the folds of the layers are independent
    }
    nb_ = false;
}

// one round's dispatch list for window size Tn, history parity hp and the QSA selection on/off (cached: only buffers and gctl_ /
// glim_ / gdg_ offsets in it, no position; the publish signals, the PLE wait and the go wait are marks at fixed indices).  Keyed also
// by the physical set the main state is in (compact batch slots: every state buffer is that set's), the draft steps and K4.
Window::GrVar& Window::gr_var(int Tn, int hp, bool sel, bool split) {
    const int phys = compact_slots() ? compact_state_ : 0;
    const uint64_t key = ((((((((uint64_t) Tn * 2 + (uint64_t) hp) * 2 + (sel ? 1 : 0)) * 2 + (mrope_on() ? 1 : 0)) * 2 + (split && sel ? 1 : 0)) * 64 +
                          (uint64_t) phys) * 8 + (uint64_t) gr_ns_) * 2 + (gr_k4_ ? 1 : 0)) * 4 + (uint64_t) gr_hm_;
    auto it = gvar_.find(key);
    if (it != gvar_.end()) return it->second;
    GrVar& v = gvar_[key];
    std::vector<mtl::Dispatch>& ds = v.ds;
    const int hp_save = hp_;
    const bool split_save = tk_split_now_;
    hp_ = hp;
    tk_split_now_ = split && sel;   // (the selection's form is the list's, not the last Window::run's)
    // layer() decides the selection from the position (pos0 + T > the budget); the real positions come from gctl_
    const int64_t pos0 = sel ? (int64_t) G_BUD : 0;
    std::vector<std::pair<int, int>> rec;
    rec_ = &rec;
    f16_enc_ = metal_f16() && !stream_ && !rows_;
    win_head_ = true;
    gr_nocommit_ = gr_t1fold_;
    nb_ = false;
    auto one = [&](const char* fn, std::vector<mtl::Arg> args, uint32_t gx, uint32_t gy, uint32_t tg) {
        mtl::Dispatch d;
        d.p = P(lgr_, fn, {}, fn);
        d.args = std::move(args);
        d.grid[0] = gx;
        d.grid[1] = gy;
        d.tg[0] = tg;
        push(ds, d);
    };
    struct U1 { uint32_t v; };
    struct U2 { uint32_t a, b; };
    struct U3 { uint32_t a, b, c; };
    const gguf::Tensor& te = T("token_embd.weight");
    const uint32_t rb = (uint32_t) ref::row_bytes(te.type, N);
    const std::string efn = "mtp_embed_" + std::to_string(te.type);
    auto embed = [&](const mtl::Buffer& tok, size_t tok_off, uint32_t j, const mtl::Buffer& y, size_t y_off) {
        mtl::Dispatch d;
        d.p = P(lchain_, efn, {}, efn);
        GrEmbArgs ea{(uint32_t) N, rb, j};
        d.args = {mtl::Arg::B(W_, te.offset), mtl::Arg::B(tok, tok_off), mtl::Arg::B(posv_), mtl::Arg::B(y, y_off), mtl::Arg::V(ea)};
        d.tg[0] = 256;
        push(ds, d);
    };
    // ---- the window's rows (the host's by the round's mask, else the GPU's), then their token rows, broadcast to the streams
    // (Window::run's host dequant; mtp_embed is that bit for bit, checked at load)
    one("chain_win", {mtl::Arg::B(gctl_), mtl::Arg::B(glim_)}, 1, 1, 32);
    // ---- a sampled head (P2): the round's Philox counter (its first cell) and its rows' penalty histories (penalty_rows) or their
    // count-table differences, from the tail ring and the window's rows (chain_win's ST_W); beside the embeddings
    if (gr_hm_ > 0) {
        mtl::Dispatch d;
        d.p = P(lgr_, "pen_rows", {}, "pen_rows");
        d.args = {mtl::Arg::B(gctl_), mtl::Arg::B(gsa_), mtl::Arg::B(gpr_), mtl::Arg::B(ghs_), mtl::Arg::B(gsa_, SA_PEN)};
        d.grid[0] = gr_hm_ == 2 ? (uint32_t) ((PEN_H + 255) / 256) : 1u;   // (the rows' length h is the request's: threads past it return)
        d.grid[1] = gr_hm_ == 1 ? 1u : (uint32_t) Tn;
        d.tg[0] = 256;
        push(ds, d);
        nb_ = true;   // (the embeddings beside it: both only read ST_W)
    }
    for (int t = 0; t < Tn; ++t)
        for (int c = 0; c < HC; ++c) {
            embed(gctl_, CS_ST + 4 * ST_W, (uint32_t) t, R_, ((size_t) t * HC + c) * N * 4);
            nb_ = true;
        }
    nb_ = false;
    // ---- the window: Window::run's encoding (encode_window), the PLE projections after layer 0 behind the host's event, the
    // argmax with the #879 row flags (and the LOGPOS row copy)
    EncMode em;
    em.ple_late = true;
    em.waits = &v.waits;
    em.chain_head = true;
    em.samp = gr_hm_;
    encode_window(ds, Tn, pos0, true, em);
    rec_ = nullptr;
    f16_enc_ = false;
    gr_nocommit_ = false;
    hp_ = hp_save;
    tk_split_now_ = split_save;
    // the window's position slots (pos_slots.h) bound to gctl_, where chain_next writes pos_slot_value for the next round (Window::run
    // patches them inline instead): POS_QSA / POS_SCORE at CS_QA + 256 (T - 1), POS_MERGE at CS_QM, POS_SCORE's grid at CS_GRID + 16 (T - 1)
    // when it was encoded with T rows (qsa_score), at CS_GRID1 + 16 (T - 1) with one row (qsa_score_t: one threadgroup row scores the
    // window's T rows; on the T-row grid each of T rows did all of it again)
    for (const auto& [i, slot] : rec) {
        mtl::Dispatch& d = ds[(size_t) i];
        mtl::Arg* qa = nullptr;
        for (auto& g : d.args)
            if (!g.bytes.empty()) qa = &g;
        *qa = mtl::Arg::B(gctl_, slot == strata_metal::POS_MERGE ? CS_QM : CS_QA + 256 * (size_t) (Tn - 1));
        if (slot == strata_metal::POS_SCORE) {
            const int tb = strata_metal::score_grid_table(d.grid[1], Tn);
            if (tb < 0 || d.grid[2] != 1)
                throw std::runtime_error("metal chain: a qsa_score dispatch's grid is neither {x, T, 1} nor {x, 1, 1}");
            d.indirect = &gctl_;
            d.ind_off = (tb == 1 ? CS_GRID1 : CS_GRID) + 16 * (size_t) (Tn - 1);
        }
    }
    // ---- the host's turn, on the GPU (msl/chain.metal)
    const uint32_t ns = (uint32_t) gr_ns_;
    one("chain_accept", {mtl::Arg::B(gctl_), mtl::Arg::B(tokout_), mtl::Arg::B(gring_), mtl::Arg::V(U2{(uint32_t) Tn, gr_k4_ ? 1u : ns}),
                         mtl::Arg::B(glim_), mtl::Arg::B(geos_), mtl::Arg::B(gnf_, NF_OUT)}, 1, 1, 32);
    v.sigs.push_back({ds.size(), 1});   // publish 1: the accepted count, the outputs, the mask
    one("chain_ids", {mtl::Arg::B(gctl_), mtl::Arg::B(mqids_), mtl::Arg::V(U2{(uint32_t) G_BUD, (uint32_t) (G_BUD - 1)})}, (G_BUD + 255) / 256, ns, 256);   // (mtp_encode's span)
    nb_ = true;
    one("chain_rowcopy", {mtl::Arg::B(gctl_), mtl::Arg::B(R_), mtl::Arg::B(gchR_), mtl::Arg::V(U1{(uint32_t) (HC * N)})}, (HC * N + 255) / 256, 1, 256);
    // the draft round's embedding rows (Window::mtp_draft: the catch-up's at memb_ rows 0..T-2, draft 0's input here at row MAXT-1)
    for (int i = 0; i + 1 < Tn; ++i) {
        nb_ = true;
        embed(gctl_, CS_ST + 4 * ST_OUT, (uint32_t) i, memb_, (size_t) i * N * 4);
    }
    nb_ = true;
    embed(gctl_, CS_ST + 4 * ST_TOKA, 0, memb_, (size_t) (MAXT - 1) * N * 4);
    // ---- the MTP draft round (Window::mtp_draft's chained round): the catch-up covers rows 0..T-2 whatever a is - a row past a
    // writes a draft-layer cell that a draft writes again before anything reads it; draft 0 from row a (chain_rowcopy), draft j from
    // draft j - 1's own output
    nb_ = false;
    if (Tn > 1) {
        gr_mq_qa_ = (int) (CS_MC + 256 * (size_t) (Tn - 2));
        gr_mq_am_ = -1;
        mtp_encode(ds, R_, 0, Tn - 1, nullptr, 0, false, 0, 0);
    }
    gr_mq_qa_ = (int) CS_MD;
    gr_mq_am_ = (int) (CS_MD + 256);
    mtp_encode(ds, gchR_, 0, 1, nullptr, 0, true, MAXT - 1, 0);
    mtp_pick(ds, 0, ns > 1);
    one("chain_mark", {mtl::Arg::B(gctl_), mtl::Arg::B(dout_), mtl::Arg::B(dprob_), mtl::Arg::B(gring_), mtl::Arg::V(U1{0})}, 1, 1, 32);
    v.sigs.push_back({ds.size(), 2});   // publish 2: draft 0
    for (uint32_t j = 1; j < ns; ++j) {
        const size_t i0 = ds.size();
        gr_mq_qa_ = (int) (CS_MD + 512 * (size_t) j);
        gr_mq_am_ = (int) (CS_MD + 512 * (size_t) j + 256);
        nb_ = false;
        mtp_encode(ds, mR_, 0, 1, nullptr, 0, true, 0, (int) j);
        mtp_pick(ds, (int) j, j + 1 < ns);
        if (gr_k4_) {
            // K4 (KERNEL-FINDINGS): the step's dispatches take their grids from gdg_ (chain_dgate: the encoded ones, or zero).  Their
            // templates go to gdgt_ once (chain_dg.h: rounds in flight read it while a new variant's list is encoded; every round list
            // encodes the same steps, so they share one range)
            // (the draft layer's MoE gate-up / down take their grids from the routing plan that the step's own moe_route writes:
            // those stay indirect on plan_, and chain_dgate zeroes the plan's grids when it stops the step - the moe_route with them)
            const int n = (int) (ds.size() - i0);
            std::vector<uint32_t> vals(4 * (size_t) n, 0u);
            uint32_t ind[2] = {0, 0}, nind = 0;
            for (int k = 0; k < n; ++k) {
                const mtl::Dispatch& d = ds[i0 + (size_t) k];
                uint32_t* g = vals.data() + 4 * (size_t) k;
                if (d.indirect != nullptr) {
                    if (d.indirect != &plan_) throw std::runtime_error("metal chain: K4: a draft step's indirect dispatch off the routing plan");
                    const uint32_t w = (uint32_t) (d.ind_off / 4);
                    if (nind == 0 || (ind[0] != w && (nind < 2 || ind[1] != w))) {
                        if (nind == 2) throw std::runtime_error("metal chain: K4: more than two routing-plan grids in a draft step");
                        ind[nind++] = w;
                    }
                    continue;   // (an unused slot: zero)
                }
                g[0] = d.grid[0]; g[1] = d.grid[1]; g[2] = d.grid[2];
            }
            const size_t had = gr_dg_[j].size();
            const strata_metal::DgRange r = strata_metal::dg_range(gdgt_.as<uint32_t>(), GR_DG_SLOTS, &gr_dg_n_, gr_dg_[j], vals.data(), n);
            if (r.first < 0) throw std::runtime_error("metal chain: K4: too many draft dispatches for the grid slots");
            if (had > 0 && gr_dg_[j].size() > had)
                std::fprintf(stderr, "strata metal chain: K4: draft step %u's grids differ between round lists (%zu ranges)\n", j, gr_dg_[j].size());
            for (int k = 0; k < n; ++k) {
                mtl::Dispatch& d = ds[i0 + (size_t) k];
                if (d.indirect != nullptr) continue;
                d.indirect = &gdg_;
                d.ind_off = 16 * (size_t) (r.first + k);
            }
            struct DgArgsH { uint32_t j, first, count, nind, ind0, ind1; };
            mtl::Dispatch dg;
            dg.p = P(lgr_, "chain_dgate", {}, "chain_dgate");
            dg.args = {mtl::Arg::B(gctl_), mtl::Arg::B(glim_), mtl::Arg::B(dprob_), mtl::Arg::B(gdg_), mtl::Arg::B(gdgt_), mtl::Arg::B(gring_),
                       mtl::Arg::V(DgArgsH{j, (uint32_t) r.first, (uint32_t) r.count, nind, ind[0], ind[1]}), mtl::Arg::B(plan_)};
            dg.tg[0] = 32;
            ds.insert(ds.begin() + (std::ptrdiff_t) i0, dg);   // (with a barrier: the step's first dispatch keeps its own flag)
            ds[i0 + 1].barrier = true;
        }
        nb_ = false;
        one("chain_mark", {mtl::Arg::B(gctl_), mtl::Arg::B(dout_), mtl::Arg::B(dprob_), mtl::Arg::B(gring_), mtl::Arg::V(U1{j})}, 1, 1, 32);
        v.sigs.push_back({ds.size(), 2 + (int) j});   // publish 2 + j: draft j
    }
    gr_mq_qa_ = gr_mq_am_ = -1;
    nb_ = false;
    one("chain_next", {mtl::Arg::B(gctl_), mtl::Arg::B(dout_), mtl::Arg::B(gring_)}, 1, 1, 32);
    // ---- the round's commit, behind the host's go (a STOP before the host took the outputs drops the round: nothing below keeps a row)
    v.gate = ds.size();
    nb_ = false;
    one("chain_gate", {mtl::Arg::B(gctl_), mtl::Arg::B(glim_), mtl::Arg::B(gdg_), mtl::Arg::B(gdgt_), mtl::Arg::V(U2{0, 1})}, 1, 1, 32);
    nb_ = false;
    if (gr_hm_ >= 2) {
        // P2: the kept rows' tokens (W[0..keep), none when the round is dropped) join the penalty tail and the count table, as
        // consumed.push_back does on the host; the next round's pen_rows reads them.  Beside the undo / PLE history / fold (other buffers)
        one("pen_ring_update", {mtl::Arg::B(gctl_), mtl::Arg::B(gsa_), mtl::Arg::B(gpr_), mtl::Arg::B(gcnt_), mtl::Arg::B(gsa_, SA_PEN)}, 1, 1, 32);
        nb_ = true;
    }
    if (qsa_undo_)
        for (int qi = 0; qi < (int) tail_.size(); ++qi) {
            one("chain_undo", {mtl::Arg::B(gctl_), mtl::Arg::B(tail_[(size_t) qi]), mtl::Arg::B(undo_, (size_t) qi * MAXT * G_ID * 4),
                               mtl::Arg::V(U2{(uint32_t) Tn, (uint32_t) G_ID})}, (G_ID + 255) / 256, 1, 256);
            nb_ = true;
        }
    if (ple_on_) {
        one("chain_ple_hist", {mtl::Arg::B(gctl_), mtl::Arg::B(pleHist_), mtl::Arg::B(normW_),
                               mtl::Arg::V(U2{(uint32_t) strata::kernels::NG_HIST, (uint32_t) strata::kernels::NG_HC_DIM})},
            (strata::kernels::NG_HC_DIM + 255) / 256, 1, 256);
    }
    // ---- the GDN fold of the kept rows: the tail the next round's buffer is committed behind (a one-row window without
    // STRATA_METAL_CHAIN_T1FOLD folded in its step: such a round cannot be dropped, gr_go says so)
    if (Tn > 1 || gr_t1fold_) gr_fold(ds, Tn, hp);
    if (split && sel) std::fprintf(stderr, "strata metal: GPU-driven rounds: a split-selection round list (T %d, history %d)\n", Tn, hp);
    return v;
}

// round `round`'s buffer: the host path's pending fold first (Window::run does it at a window's start) and / or the identity cell
// lists (iota: the round before selected and this one does not), then the cached list; the PLE wait (ev_ple), the go wait (ev_go)
// and the publish signals (pub_v(round, 1..)) at the list's marks
void* Window::gr_encode(int Tn, int hp, bool sel, bool split, int64_t round, int pre_fold, int pre_fold_hp, bool iota) {
    GrVar& v = gr_var(Tn, hp, sel, split);
    std::vector<mtl::Dispatch> pre;
    if (pre_fold > 0) {
        nb_ = false;
        fold(pre, pre_fold, pre_fold_hp);
    }
    if (iota) {
        struct IotaArgs { uint32_t bud, rows; } ia{(uint32_t) G_BUD, (uint32_t) MAXT};
        mtl::Dispatch d;
        d.p = P(lgr_, "chain_iota", {}, "chain_iota");
        d.args = {mtl::Arg::B(qids_), mtl::Arg::V(ia)};
        d.grid[0] = (G_BUD + 255) / 256;
        d.grid[1] = MAXT;
        d.tg[0] = 256;
        nb_ = !pre.empty();   // (beside the fold: they touch different buffers)
        push(pre, d);
    }
    const size_t k = pre.size();
    std::vector<mtl::Context::CbMark> m;
    for (size_t i : v.waits) m.push_back({i + k, mtl::Context::CB_WAIT, ev_ple(round)});
    if (!gr_nogate_) m.push_back({v.gate + k, mtl::Context::CB_WAIT, ev_go(round)});
    if (fault_hang_ > 0 && round == gr_first_round_ + fault_hang_ - 1)   // (STRATA_METAL_CHAIN_FAULT=hang:<n>: a value nobody signals)
        m.push_back({0, mtl::Context::CB_WAIT, uint64_t(1) << 62});
    for (const auto& [i, j] : v.sigs) m.push_back({i + k, mtl::Context::CB_SIGNAL, pub_v(round, j)});
    std::stable_sort(m.begin(), m.end(), [](const auto& x, const auto& y) { return x.at < y.at; });
    if (k == 0) return cx_->encode_cb(v.ds, m);
    pre.insert(pre.end(), v.ds.begin(), v.ds.end());
    pre[k].barrier = true;
    return cx_->encode_cb(pre, m);
}

void Window::gr_drop_pre() {
    for (auto& r : gr_pre_)
        for (void*& cb : r) {
            if (cb) cx_->drop_cb(cb);
            cb = nullptr;
        }
    gr_pre_round_ = -1;
}

// round gr_round_ + 1's candidates: the MTP window sizes (1 .. draft steps + 1), and both QSA selections when the size's window may
// start on either side of the budget; the ones within the budget restore the identity cell lists first when the round in flight
// selected (qdirty_).  Wider sizes (lookup windows) are encoded ahead by gr_precode_t when the host expects one, else when they are asked for.
void Window::gr_precode() {
    gr_drop_pre();
    const double t0 = now_ms();
    gr_pre_iota_ = qdirty_;
    const int top = std::min(gr_ns_ + 1, std::min(max_t_, MAXT));
    for (int Tn = 1; Tn <= top; ++Tn) {
        const bool s_lo = gr_sel(gr_p_ + 1, Tn), s_hi = gr_sel(gr_p_ + gr_T_, Tn);
        for (int s = 0; s < 2; ++s)
            if ((s == 1) == s_lo || (s == 1) == s_hi) {
                gr_pre_split_[Tn][s] = tk_split_at(gr_p_ + 1, Tn, s == 1);
                gr_pre_[Tn][s] = gr_encode(Tn, gr_hp_ ^ 1, s == 1, gr_pre_split_[Tn][s], gr_round_ + 1, 0, 0, s == 0 && gr_pre_iota_);
            }
    }
    gr_pre_round_ = gr_round_ + 1;
    gstat_.enc_ms += now_ms() - t0;
}

// round gr_round_ + 1's candidate of a lookup window wider than the MTP's (draft steps + 1 < Tn <= the window's rows), encoded after the
// round's outputs are read (gr_accept: the next round's first cell p + a + 1 is known, so one selection and one split) and before its
// drafts come: the host's guess of the next window (a suffix proposal the draft policy would take; whether it is taken depends on the
// drafts).  The same buffer gr_submit would encode late (gr_encode with the next round's history parity and the candidates' identity-list
// restore), kept with the other candidates and dropped with them at the next gr_precode, so a wrong guess costs the host one encode and
// nothing else.  false: nothing encoded (no round read, a size gr_precode covers, past the window's rows or the cells)
bool Window::gr_precode_t(int Tn) {
    if (!gr_ahead_ || !gr_live_ || gr_failed_ || gr_dropped_ || gr_acc_round_ != gr_round_ || gr_pre_round_ != gr_round_ + 1) return false;
    const int wide = std::min(max_t_, MAXT);
    if (Tn <= std::min(gr_ns_ + 1, wide) || Tn > wide) return false;
    const int64_t pn = gr_p_ + gr_a_ + 1;
    if (pn + Tn + gr_ns_ + 1 >= max_cells_) return false;
    const bool sel = gr_sel(pn, Tn);
    const bool split = tk_split_at(pn, Tn, sel);
    void*& cb = gr_pre_[Tn][sel ? 1 : 0];
    if (cb != nullptr && gr_pre_split_[Tn][sel ? 1 : 0] == split) return true;
    const double t0 = now_ms();
    if (cb != nullptr) cx_->drop_cb(cb);
    gr_pre_split_[Tn][sel ? 1 : 0] = split;
    cb = gr_encode(Tn, gr_hp_ ^ 1, sel, split, gr_round_ + 1, 0, 0, !sel && gr_pre_iota_);
    ++gstat_.ahead;
    gstat_.enc_ms += now_ms() - t0;
    return true;
}

// the buffers in flight up to round `upto`, oldest first: blocking, or only those already complete.  A failed one (or the
// STRATA_METAL_CHAIN_FAULT=fold:<n> hook) fails the chain: gr_submit and gr_end report it, and the caller ends the request
// with an error (the session's state is not that of its tokens any more)
void Window::gr_reap(bool block, int64_t upto) {
    while (!gr_fly_.empty() && gr_fly_.front().round <= upto && (block || cx_->cb_done(gr_fly_.front().cb))) {
        GrCb c = gr_fly_.front();
        gr_fly_.pop_front();
        double s = 0, e = 0;
        std::string msg;
        bool timed_out = false;
        bool ok = cx_->cb_wait(c.cb, &s, &e, &msg, gr_drain_s_, &timed_out);
        if (timed_out) {   // the drain deadline: the buffer may still read what it was encoded with, so nothing may be freed or reused
            const std::string m = "metal chain: round " + std::to_string(c.round) + "'s command buffer did not finish within the drain deadline (" +
                                  std::to_string(gr_drain_s_) + " s, STRATA_METAL_CHAIN_DRAIN_S): the engine ends so that the server can start it again";
            std::fprintf(stderr, "strata metal: %s\n", m.c_str());
            std::fflush(stderr);
            std::printf("ERR %s\n", m.c_str());
            std::fflush(stdout);
            std::_Exit(3);
        }
        if (ok && ++n_reaped_ == fault_fold_) { ok = false; msg = "STRATA_METAL_CHAIN_FAULT: an injected failure of a round's buffer"; }
        if (!ok) {
            if (!gr_failed_) gr_err_ = "metal chain: a round's command buffer failed (" + msg + ")";
            gr_failed_ = true;
            continue;
        }
        if (gr_logpos_) logpos_row(c.T, c.W, c.p, glp_.as<float>() + (size_t) (c.round & 3) * (size_t) n_vocab_);
        if (c.T >= 1 && c.T <= MAXT) { ++gstat_.nT[c.T]; gstat_.gpuT[c.T] += 1000.0 * (e - s); }
        gr_done_.push_back({c.round, 1000.0 * (e - s)});
        if (gstat_.last_end > 0) {
            const double g = 1000.0 * (s - gstat_.last_end);
            gstat_.gap_ms += g;
            ++gstat_.gaps_n;
            if (g > 0.05) ++gstat_.gap_big;
        }
        gstat_.last_end = e;
    }
}

int Window::gr_times(std::vector<std::pair<int64_t, double>>& out) {
    if (gr_live_ && cx_ != nullptr) gr_reap(false);
    out.insert(out.end(), gr_done_.begin(), gr_done_.end());
    const int n = (int) gr_done_.size();
    gr_done_.clear();
    return n;
}

// every buffer in flight to its end, none left encoded: the waits they may still have get their values first (a buffer whose
// PLE rows or go never came, an error path, would otherwise wait forever; a round whose go never came keeps its rows then)
void Window::gr_shutdown() {
    if (!gr_ready_ || cx_ == nullptr) return;
    if (cx_->chain_value() < gr_ev_hi_) cx_->chain_signal(gr_ev_hi_);
    gr_drop_pre();
    gr_reap(true);
}

// wait for round's publish k (1 its outputs, 2 + j draft j)
bool Window::gr_publish(int64_t round, int k, std::string& err) {
    void* newest = gr_fly_.empty() ? nullptr : gr_fly_.back().cb;
    if (!cx_->pub_wait(pub_v(round, k), newest, gr_pub_s_)) {
        err = gr_failed_ ? gr_err_ : "metal chain: a round's publish event never came (its command buffer failed or hangs)";
        return false;
    }
    std::atomic_thread_fence(std::memory_order_acquire);
    return true;
}

// round `round`'s GrLim slot (read only by that round's kernels; written before its buffer is committed, when no buffer in flight
// reads the slot: rounds round - 1 and older use the other three; its drop word is written later, before the round's go)
void Window::gr_set_lim(int64_t round, const GrWin& w, int64_t p, const GrLimits& lim) {
    GrLimDev& L = *(GrLimDev*) (glim_.as<uint8_t>() + (size_t) (round & 3) * LIM_SLOT);
    L.bound = lim.bound ? 1u : 0u;
    L.hold = lim.hold_n > 0 && lim.hold_id >= 0 ? 1u : 0u;
    L.rem_free = clamp30(lim.max_new - lim.produced);
    L.rem_hold = clamp30(std::min(lim.max_new, lim.hold_n) - lim.produced);
    L.hold_id = lim.hold_id >= 0 && lim.hold_id <= (int64_t) INT32_MAX ? (uint32_t) lim.hold_id : 0xFFFFFFFFu;
    L.n_eos = (uint32_t) gr_neos_;
    L.nan_row = nan_row_for(p, w.T);
    L.nan_all = nan_all_ ? 1u : 0u;
    L.gen = gr_gen_;
    L.mask = w.mask & ((1u << MAXT) - 1u);
    L.k4 = w.k4 ? 1u : 0u;
    L.k4_minp = w.k4_min_p;
    L.drop = 0u;
    for (int t = 0; t < MAXT; ++t) L.hw[t] = (uint32_t) w.W[t];
}

void Window::nan_env() {
    if (nan_env_ || nan_at_ == -2) return;
    const char* e = std::getenv("STRATA_METAL_NAN_AT");
    if (e == nullptr || *e == '\0') { nan_at_ = -2; return; }
    nan_at_ = std::strtoll(e, nullptr, 10);
    nan_all_ = std::strstr(e, ":all") != nullptr;
    lnan_ = cx_->compile({engine_msl_dir() + "/chain.metal"}, "#define NO_GGML_COMMON 1\n");
    ninj_ = cx_->alloc(64);
    ninj_.as<int32_t>()[0] = -1;
    nan_env_ = true;
    std::fprintf(stderr, "strata metal: STRATA_METAL_NAN_AT: a NaN in %s of the logits row of position %lld, once\n",
                 nan_all_ ? "every value" : "the first value", (long long) nan_at_);
}

int Window::nan_row_for(int64_t pos0, int Tn) {
    if (!nan_env_ || nan_fired_ || nan_at_ < pos0 || nan_at_ >= pos0 + Tn) return -1;
    nan_fired_ = true;
    std::fprintf(stderr, "strata metal: STRATA_METAL_NAN_AT: the window at %lld (%d rows) gets the NaN in row %d\n", (long long) pos0, Tn,
                 (int) (nan_at_ - pos0));
    return (int) (nan_at_ - pos0);
}

void Window::gr_init() {
    if (gr_ready_) return;
    nan_env();
    lgr_ = cx_->compile({engine_msl_dir() + "/chain.metal"}, "#define NO_GGML_COMMON 1\n");
    gctl_ = cx_->alloc(CS_BYTES);
    gring_ = cx_->alloc(8 * 4 * RING_WORDS);
    gchR_ = cx_->alloc(4 * (size_t) HC * N);
    glim_ = cx_->alloc(4 * LIM_SLOT);
    geos_ = cx_->alloc(4 * 16);
    gnf_ = cx_->alloc(NF_OUT + 4 * MAXT);
    gdg_ = cx_->alloc(16 * GR_DG_SLOTS);
    gdgt_ = cx_->alloc(16 * GR_DG_SLOTS);
    {   // slot 0: the fold's grid (every gdn_step of the fold has it)
        uint32_t* t = gdgt_.as<uint32_t>();
        t[0] = G_HV; t[1] = 1; t[2] = 1; t[3] = 0;
        std::memcpy(gdg_.ptr, gdgt_.ptr, 16);
    }
    gr_logpos_ = std::getenv("STRATA_METAL_LOGPOS") != nullptr;
    if (gr_logpos_) glp_ = cx_->alloc(4 * 4 * (size_t) n_vocab_);
    // the sampled head (P2): ~2.5 MB, allocated with the rest (the round lists bind them)
    samp_scratch();
    gsa_ = cx_->alloc(SA_BYTES);
    gsb_ = cx_->alloc(4 * (size_t) n_vocab_);
    gpr_ = cx_->alloc(4 * (size_t) PEN_RING);
    ghs_ = cx_->alloc(4 * (size_t) MAXT * PEN_H);
    gcnt_ = cx_->alloc(2 * (size_t) n_vocab_);
    if (const char* v = std::getenv("STRATA_METAL_CHAIN_PENCNT"))   // the count table from this many penalty rows (0 = never, 1 = always)
        gr_pencnt_min_ = std::atoi(v) <= 0 ? INT_MAX : std::atoi(v);
    const char* e = std::getenv("STRATA_METAL_CHAIN_T1FOLD");
    gr_t1fold_ = !(e && std::string(e) == "0");
    const char* k4 = std::getenv("STRATA_METAL_CHAIN_K4");   // (on by default since P1's measurement: every prompt +0.1..1.0 %)
    gr_k4_ = !(k4 != nullptr && std::string(k4) == "0");
    const char* ah = std::getenv("STRATA_METAL_CHAIN_AHEAD");
    gr_ahead_ = !(ah != nullptr && std::string(ah) == "0");
    if (const char* g = std::getenv("STRATA_METAL_CHAIN_NOGATE"); g && std::string(g) == "1") {
        gr_nogate_ = true;
        std::fprintf(stderr, "strata metal: STRATA_METAL_CHAIN_NOGATE=1 (measurement only): rounds commit without their go wait, a STOP cannot drop one\n");
    }
    if (const char* v = std::getenv("STRATA_METAL_CHAIN_PUB_S"); v && std::atof(v) > 0) gr_pub_s_ = std::atof(v);
    if (const char* v = std::getenv("STRATA_METAL_CHAIN_DRAIN_S"); v && std::atof(v) > 0) gr_drain_s_ = std::atof(v);
    if (const char* f = std::getenv("STRATA_METAL_CHAIN_FAULT")) {   // <gather|fold|hang>:<n>[:<marker file>|:<ms>] (with a marker: once, while it is absent)
        const std::string s = f;
        const size_t c1 = s.find(':'), c2 = c1 == std::string::npos ? c1 : s.find(':', c1 + 1);
        const std::string kind = s.substr(0, c1), rest = c2 == std::string::npos ? "" : s.substr(c2 + 1);
        const long long n = c1 == std::string::npos ? -1 : std::atoll(s.c_str() + c1 + 1);
        const bool num = !rest.empty() && rest.find_first_not_of("0123456789") == std::string::npos;
        const std::string marker = num ? "" : rest;
        const bool armed = marker.empty() || access(marker.c_str(), F_OK) != 0;
        if (armed && !marker.empty())
            if (std::FILE* m = std::fopen(marker.c_str(), "w")) std::fclose(m);
        if (armed && kind == "gather") fault_gather_ = n;
        else if (armed && kind == "fold") fault_fold_ = n;
        else if (armed && kind == "hang") { fault_hang_ = n; if (num) fault_hang_ms_ = std::atoll(rest.c_str()); }
        std::fprintf(stderr, "strata metal: STRATA_METAL_CHAIN_FAULT=%s (test hook)%s\n", f, armed ? "" : ": the marker exists, not armed");
    }
    uint32_t* st = gr_st();
    st[ST_MAXC] = (uint32_t) max_cells_;
    std::memcpy(&st[ST_EPS], &eps_, 4);
    st[ST_HK] = G_HK;
    st[ST_HV] = G_HV;
    st[ST_CH] = G_CONV;
    st[ST_MAXT] = MAXT;
    st[ST_NV] = (uint32_t) n_vocab_;
    gr_ready_ = true;
    std::fprintf(stderr, "strata metal: GPU-driven decode rounds on (STRATA_METAL_CHAIN; one-row windows fold %s; K4 draft gates %s; "
                         "lookup windows encoded %s)\n",
                 gr_t1fold_ ? "at the round's end" : "in the step", gr_k4_ ? "on" : "off", gr_ahead_ ? "ahead" : "at the submit");
}

// STRATA_METAL_CHAIN=1: the rounds' dispatch lists for every window size (and the pipelines they compile) built at load, not in a
// request (a first T8 window compiled its pipelines for ~100 ms); ns = the draft steps a round runs (the request loop's S_mtp - 1)
void Window::gr_prewarm(int ns) {
    std::string why;
    if (!gr_able(why)) return;
    const double t0 = now_ms();
    gr_init();
    gr_ns_ = std::clamp(ns, 1, MAXT - 1);
    const int top = std::min(max_t_, MAXT);
    // the heads the live requests take: the argmax (greedy), the sampler (the thinking card), the sampler with penalties (the
    // instruct card's presence penalty); the other penalised head's lists are built at its first round
    int n = 0;
    for (const int hm : {0, 1, gr_pencnt_min_ <= 64 ? 3 : 2}) {   // (the instruct card's penalty rows: 64)
        gr_hm_ = hm;
        for (int Tn = 1; Tn <= top; ++Tn)
            for (int hp = 0; hp < 2; ++hp)
                for (int sel = 0; sel < 2; ++sel, ++n) gr_var(Tn, hp, sel == 1, false);   // (split lists: built at the first round past the threshold)
    }
    gr_hm_ = 0;
    std::fprintf(stderr, "strata metal: GPU-driven rounds: %d round lists (T 1..%d, %d draft steps, 3 heads) built in %.0f ms\n", n, top, gr_ns_,
                 now_ms() - t0);
}

// a sampled head's request constants into the chain's buffers (nothing of the chain is in flight): SampArgs as sample_run builds
// them (its counter: pen_rows, a round), the logit bias, and the penalty tail - its last PEN_RING tokens into the ring, its length,
// the count table of its last h tokens (when the head takes it) - and PenArgs.  gr_hm_ = the head mode of the chain's rounds.
bool Window::gr_samp_begin(const GrSamp& gs, std::string& err) {
    gr_hm_ = 0;
    if (gs.sp == nullptr) return true;
    const strata::kernels::SamplerParams& sp = *gs.sp;
    const int64_t V = n_vocab_;
    if (V > (int64_t) SAMP_PARTS * 4096) { err = "metal chain: the vocabulary is wider than 64 parts of 4096"; return false; }
    if (gs.h < 0 || gs.h > PEN_H || gs.n_tail < 0 || (gs.n_tail > 0 && gs.tail == nullptr) || gs.n_tail + 4096 > (int64_t) UINT32_MAX) {
        err = "metal chain: the penalty history is out of range"; return false;
    }
    const int h = sp.penalty_last_n > 0 ? gs.h : 0;   // (the host's flag: a history and penalty_last_n > 0)
    gr_hm_ = h == 0 ? 1 : h >= gr_pencnt_min_ ? 3 : 2;
    const SampArgsDev a = samp_args_of(sp, V, sp.logit_bias != nullptr, h);
    std::memcpy(gsa_.ptr, &a, sizeof a);
    if (sp.logit_bias != nullptr) std::memcpy(gsb_.ptr, strata::gpu::host_view(sp.logit_bias), 4 * (size_t) V);
    const uint32_t n = (uint32_t) gs.n_tail;
    std::memcpy(gsa_.as<uint8_t>() + SA_NT, &n, 4);
    const PenArgsDev pa{0u, (uint32_t) h, (uint32_t) PEN_RING - 1u, gr_hm_ == 3 ? 1u : 0u};
    std::memcpy(gsa_.as<uint8_t>() + SA_PEN, &pa, sizeof pa);
    if (h > 0) {
        int32_t* ring = gpr_.as<int32_t>();
        for (int64_t q = std::max<int64_t>(0, gs.n_tail - PEN_RING); q < gs.n_tail; ++q) ring[q & (PEN_RING - 1)] = gs.tail[q];
        if (gr_hm_ == 3) {
            uint16_t* c = gcnt_.as<uint16_t>();
            std::memset(c, 0, 2 * (size_t) V);
            for (int64_t q = std::max<int64_t>(0, gs.n_tail - h); q < gs.n_tail; ++q)
                if (gs.tail[q] >= 0 && gs.tail[q] < V) ++c[gs.tail[q]];
        }
    }
    return true;
}

bool Window::gr_begin(const GrWin& w, int64_t p, int ns, const GrLimits& lim, const int64_t* eos, int n_eos, const GrSamp& gs, std::string& err) {
    if (gr_live_) { err = "metal chain: a chain is already running"; return false; }
    if (!gr_able(err)) return false;
    const int Tn = w.T;
    if (ns < 1 || ns >= MAXT) { err = "metal chain: draft steps out of range"; return false; }
    if (Tn < 1 || Tn > std::min(max_t_, MAXT) || p + Tn + ns + 1 >= max_cells_) { err = "metal chain: window out of range"; return false; }
    gr_init();
    if (!gr_samp_begin(gs, err)) return false;
    gr_failed_ = false;
    gr_err_.clear();
    if (active_ != 0) activate(0);
    flush_post();   // (a batch round's queued post-steps belong before the chain; the pending fold is the first buffer's prefix)
    gr_ns_ = ns;
    // (nothing of the chain is in flight here: the last chain's gr_end waited for all of it, and the host path waits for its own)
    const bool sel = gr_sel(p, Tn);
    if (!sel && qdirty_) {   // (Window::run: the identity cell list after a window that selected)
        for (int t = 0; t < MAXT; ++t)
            for (int c = 0; c < G_BUD; ++c) qids_.as<int>()[t * G_BUD + c] = c;
        qdirty_ = false;
    }
    uint32_t* st = gr_st();
    st[ST_P] = (uint32_t) p;
    st[ST_ROUND] = (uint32_t) gr_round_;
    st[ST_NS] = (uint32_t) ns;
    // the end tokens the GPU compares an output with: those an int32 output can equal (the host compares as int64)
    std::vector<uint32_t> ev;
    for (int k = 0; k < n_eos; ++k)
        if (eos[k] >= 0 && eos[k] <= (int64_t) INT32_MAX) ev.push_back((uint32_t) eos[k]);
    if (geos_.bytes < 4 * ev.size()) geos_ = cx_->alloc(4 * ev.size());
    if (!ev.empty()) std::memcpy(geos_.ptr, ev.data(), 4 * ev.size());
    gr_neos_ = (int) ev.size();
    ++gr_gen_;   // (a ring word of an earlier chain, if one were read, fails its generation check)
    if (gr_first_round_ < 0) gr_first_round_ = gr_round_;
    // the first round's rows are all the host's
    GrWin w0 = w;
    w0.mask = (1u << Tn) - 1u;
    gr_set_lim(gr_round_, w0, p, lim);
    // the first round's positions (chain_next writes the later ones; pos_slots.h: the same values)
    auto qa = [&](size_t off, int slot, int n) {
        const PosVal v = pos_patch(slot, p, n);
        std::memcpy(gctl_.as<uint8_t>() + off, &v.a, sizeof v.a);
        return v;
    };
    for (int t = 1; t <= MAXT; ++t) {
        const PosVal v = qa(CS_QA + 256 * (size_t) (t - 1), strata_metal::POS_SCORE, t);
        for (int tb = 0; tb < 2; ++tb) {   // (pos_slots.h score_grid_table: rows T, rows 1)
            uint32_t* g = (uint32_t*) (gctl_.as<uint8_t>() + (tb == 1 ? CS_GRID1 : CS_GRID) + 16 * (size_t) (t - 1));
            g[0] = v.grid0;
            g[1] = strata_metal::score_grid_rows(tb, t);
            g[2] = 1;
        }
    }
    qa(CS_QM, strata_metal::POS_MERGE, 1);
    for (int n = 1; n < MAXT; ++n) qa(CS_MC + 256 * (size_t) (n - 1), strata_metal::POS_QSA, n);
    gr_p_ = p;
    gr_T_ = Tn;
    for (int t = 0; t < MAXT; ++t) gr_W_[t] = t < Tn ? w.W[t] : 0;
    gr_dread_ = 0;
    gr_went_ = gr_dropped_ = false;
    gr_hp_ = hp_;
    gr_mrope_hi_ = 0;
    gr_mrope_ahead(p);
    if (!gr_gather(Tn, err)) return false;   // (nothing committed yet)
    void* cb = gr_encode(Tn, gr_hp_, sel, tk_split_at(p, Tn, sel), gr_round_, pend_fold_, 1 - hp_, false);
    pend_fold_ = 0;
    cx_->commit_cb(cb);
    if (cx_->chain_value() < ev_ple(gr_round_)) cx_->chain_signal(ev_ple(gr_round_));
    gr_ev_hi_ = std::max(gr_ev_hi_, ev_go(gr_round_));
    GrCb c{cb, Tn, gr_round_, p, {}, now_ms()};
    std::memcpy(c.W, gr_W_, sizeof c.W);
    gr_fly_.push_back(c);
    gr_live_ = true;
    if (sel) qdirty_ = true;
    gstat_.last_end = 0;
    ++gstat_.chains;
    gstat_.wall_ms -= now_ms();
    gr_precode();
    return true;
}

bool Window::gr_accept(GrAcc& acc, std::string& err) {
    const double t0 = now_ms();
    if (!gr_live_) { err = "metal chain: no chain"; return false; }
    if (!gr_publish(gr_round_, 1, err)) return false;
    uint64_t w[RW_NF + 1];
    for (int k = 0; k <= RW_NF; ++k) {
        w[k] = ring_word(gring_, gr_round_, k);
        if (!ring_has(w[k], gr_round_, gr_gen_)) { err = "metal chain: a round's ring words are not its own after its publish event"; return false; }
    }
    const int a = (int) (uint32_t) w[RW_A];
    for (int t = 0; t < MAXT; ++t) gr_out_[t] = (int32_t) (uint32_t) w[RW_OUT + t];
    const uint32_t nf = (uint32_t) w[RW_NF];
    gstat_.wait_acc_ms += now_ms() - t0;
    int a0 = 0;   // the host's own prefix (the GPU's count is it, or less under the stop bound)
    while (a0 + 1 < gr_T_ && gr_W_[a0 + 1] == gr_out_[a0]) ++a0;
    if (a < 0 || a > a0) { err = "metal chain: the GPU's accepted count disagrees with its outputs"; return false; }
    gr_a_ = a;
    gr_acc_round_ = gr_round_;
    gr_went_ = gr_dropped_ = false;
    gr_dread_ = 0;
    acc.round = gr_round_;
    acc.a = a;
    acc.T = gr_T_;
    acc.p = gr_p_;
    acc.nf = nf;
    for (int t = 0; t < MAXT; ++t) { acc.W[t] = gr_W_[t]; acc.out[t] = gr_out_[t]; }
    ++gstat_.rounds;
    return true;
}

// the round's go, or its drop: written into the round's GrLim slot, then the event value the round waits for before its commit.  A
// one-row round that folded in its step (STRATA_METAL_CHAIN_T1FOLD=0) has nothing left to drop: it goes (*dropped false)
bool Window::gr_go(bool drop, bool* dropped, std::string& err) {
    if (!gr_live_ || gr_went_) { err = "metal chain: no round waits for its go"; return false; }
    if (drop && gr_T_ == 1 && !gr_t1fold_) drop = false;
    if (gr_nogate_) drop = false;   // (STRATA_METAL_CHAIN_NOGATE: the round commits without waiting for its go)
    GrLimDev& L = *(GrLimDev*) (glim_.as<uint8_t>() + (size_t) (gr_round_ & 3) * LIM_SLOT);
    ((volatile uint32_t&) L.drop) = drop ? 1u : 0u;
    std::atomic_thread_fence(std::memory_order_release);
    if (cx_->chain_value() < ev_go(gr_round_)) cx_->chain_signal(ev_go(gr_round_));
    gr_went_ = true;
    gr_dropped_ = drop;
    if (dropped) *dropped = drop;
    if (drop) { ++gstat_.drops; return true; }
    // the session's token pair (Window::commit)
    for (int t = 0; t <= gr_a_; ++t) {
        ss_->ple_prev[0] = ss_->ple_prev[1];
        ss_->ple_prev[1] = gr_W_[t];
    }
    if (ple_on_) {   // the next window's first token is out[a] (clamped, as chain_win takes it): its table rows are read from now on
        const int32_t x0 = gr_out_[gr_a_] >= 0 && gr_out_[gr_a_] < n_vocab_ ? gr_out_[gr_a_] : 0;
        uint32_t rows[strata::kernels::PLE_N_HEADS];
        gr_ple_rows(&x0, 1, rows);
        main_ss_->ple.table->prefetch_rows(rows);
    }
    return true;
}

bool Window::gr_draft(int j, int32_t* tok, float* prob, std::string& err) {
    if (!gr_live_ || !gr_went_ || gr_dropped_) { err = "metal chain: no round's drafts to read"; return false; }
    if (j < 0 || j >= gr_ns_) { err = "metal chain: no such draft step"; return false; }
    if (((gr_dread_ >> j) & 1u) == 0u) {
        const double t0 = now_ms();
        if (!gr_publish(gr_round_, 2 + j, err)) return false;
        const uint64_t v0 = ring_word(gring_, gr_round_, RW_D + 2 * j), v1 = ring_word(gring_, gr_round_, RW_D + 1 + 2 * j);
        if (!ring_has(v0, gr_round_, gr_gen_) || !ring_has(v1, gr_round_, gr_gen_)) {
            err = "metal chain: draft " + std::to_string(j) + "'s ring words are not its round's (a draft step K4 skipped?)";
            return false;
        }
        gr_dt_[j] = (int32_t) (uint32_t) v0;
        const uint32_t b = (uint32_t) v1;
        float pr;
        std::memcpy(&pr, &b, 4);
        gr_dp_[j] = pr;
        gr_dread_ |= 1u << j;
        if (ple_on_ && j + 2 <= MAXT) {   // the next window's row j + 1 if the drafts up to j make it: its table rows read ahead
            int32_t nt[MAXT];
            nt[0] = gr_out_[gr_a_] >= 0 && gr_out_[gr_a_] < n_vocab_ ? gr_out_[gr_a_] : 0;
            bool all = true;
            for (int i = 0; i <= j; ++i) {
                all = all && ((gr_dread_ >> i) & 1u);
                nt[i + 1] = gr_dt_[i];
            }
            if (all) {
                uint32_t rows[MAXT * strata::kernels::PLE_N_HEADS];
                gr_ple_rows(nt, j + 2, rows);
                main_ss_->ple.table->prefetch_rows(rows + (size_t) (j + 1) * strata::kernels::PLE_N_HEADS);
            }
        }
        gstat_.wait_next_ms += now_ms() - t0;
    }
    if (tok) *tok = gr_dt_[j];
    if (prob) *prob = gr_dp_[j];
    return true;
}

bool Window::gr_submit(const GrWin& w, const GrLimits& lim, std::string& err) {
    if (!gr_live_) { err = "metal chain: no chain"; return false; }
    if (gr_failed_) { err = gr_err_; return false; }
    if (!gr_went_ || gr_dropped_) { err = "metal chain: the round before has no go"; return false; }
    const int Tn = w.T;
    const int64_t pn = gr_p_ + gr_a_ + 1;
    if (Tn < 1 || Tn > std::min(max_t_, MAXT) || pn + Tn + gr_ns_ + 1 >= max_cells_) { err = "metal chain: window out of range"; return false; }
    // the window's tokens as the GPU takes them (chain_win): the host's rows by the mask, else out[a] (clamped) and the drafts
    int32_t W[MAXT] = {};
    for (int t = 0; t < Tn; ++t) {
        if ((w.mask >> t) & 1u) { W[t] = w.W[t]; continue; }
        if (t == 0) { W[0] = gr_out_[gr_a_] >= 0 && gr_out_[gr_a_] < n_vocab_ ? gr_out_[gr_a_] : 0; continue; }
        if (t - 1 >= gr_ns_) { err = "metal chain: a window row past the drafts is not the host's"; return false; }
        if (!gr_draft(t - 1, &W[t], nullptr, err)) return false;
    }
    const bool sel = gr_sel(pn, Tn);
    // Window::run's rule: a window within the budget reads qids_ as the identity, and a window that selected left it dirty.
    // The restore runs on the GPU at the start of round r + 1 (chain_iota, in the candidates gr_precode encoded with qdirty_):
    // round r may still be running, and the host does not write a buffer a round in flight writes.
    bool iota = false;
    if (sel) qdirty_ = true;
    else if (qdirty_) { iota = true; qdirty_ = false; }
    void* cb = nullptr;
    const bool split = tk_split_at(pn, Tn, sel);
    if (gr_pre_round_ == gr_round_ + 1 && Tn <= MAXT && (sel || gr_pre_iota_ == iota) && gr_pre_split_[Tn][sel ? 1 : 0] == split)
        std::swap(cb, gr_pre_[Tn][sel ? 1 : 0]);
    if (cb != nullptr && Tn > std::min(gr_ns_ + 1, std::min(max_t_, MAXT))) ++gstat_.ahead_used;
    if (cb == nullptr) {
        ++gstat_.slow_enc;
        cb = gr_encode(Tn, gr_hp_ ^ 1, sel, split, gr_round_ + 1, 0, 0, iota);
    }
    gr_set_lim(gr_round_ + 1, w, pn, lim);
    gr_mrope_ahead(pn);
    // STRATA_METAL_LOGPOS: the rounds before the running one are complete (it reads their GDN state): reap them, so their row slots
    // are read before round r + 4 can write them again
    if (gr_logpos_) gr_reap(true, gr_round_ - 1);
    const double tc = now_ms();
    cx_->commit_cb(cb);
    ++gr_round_;
    gr_ev_hi_ = std::max(gr_ev_hi_, ev_go(gr_round_));
    gr_p_ = pn;
    gr_T_ = Tn;
    std::memcpy(gr_W_, W, sizeof gr_W_);
    gr_went_ = gr_dropped_ = false;
    gr_dread_ = 0;
    GrCb c{cb, Tn, gr_round_, pn, {}, tc};
    std::memcpy(c.W, W, sizeof c.W);
    gr_fly_.push_back(c);
    gr_hp_ ^= 1;
    if (fault_hang_ms_ >= 0 && fault_hang_ > 0 && gr_round_ == gr_first_round_ + fault_hang_ - 1) {
        // (STRATA_METAL_CHAIN_FAULT=hang:<n>:<ms>: the stuck round's wait is given its value <ms> later, from another thread)
        mtl::Context* cx = cx_.get();
        const int64_t ms = fault_hang_ms_;
        std::thread([cx, ms] { std::this_thread::sleep_for(std::chrono::milliseconds(ms)); cx->chain_signal(uint64_t(1) << 62); }).detach();
        std::fprintf(stderr, "strata metal: STRATA_METAL_CHAIN_FAULT: round %lld is held for %lld ms\n", (long long) gr_round_, (long long) ms);
    }
    const double tg = now_ms();
    if (!gr_gather(Tn, err)) {
        // the committed round waits for this value: give it (it computes from stale table rows and its outputs are never read),
        // so the buffers end and the caller's gr_end returns; the chain has failed
        if (cx_->chain_value() < ev_ple(gr_round_)) cx_->chain_signal(ev_ple(gr_round_));
        gr_failed_ = true;
        gr_err_ = err;
        return false;
    }
    gstat_.gather_ms += now_ms() - tg;
    if (cx_->chain_value() < ev_ple(gr_round_)) cx_->chain_signal(ev_ple(gr_round_));
    gstat_.sig_after_commit_ms += now_ms() - tc;
    gr_precode();
    gr_reap(false);
    if (gr_failed_) { err = gr_err_; return false; }
    return true;
}

bool Window::gr_end(std::string& err) {
    gr_shutdown();
    if (!gr_live_) return true;
    gstat_.wall_ms += now_ms();
    gr_live_ = false;
    ++gr_round_;   // (the ring's tags, publish and event values of the next chain start past this one's)
    if (gr_failed_) { err = gr_err_; return false; }
    pend_fold_ = 0;
    if (gr_went_ && gr_dropped_) {
        // the last round kept nothing: the state is the round before's (its fold done, the history parity the last round read)
        hp_ = gr_hp_;
        last_T_ = 0;
        last_head_ = false;
        head_rows_ = 0;
    } else {
        // the host path goes on from the last round's end: its fold is done, its history parity committed, its rows the last window
        hp_ = gr_hp_ ^ 1;
        last_T_ = gr_T_;
        last_pos0_ = gr_p_;
        for (int t = 0; t < MAXT; ++t) last_tokens_[t] = gr_W_[t];
        last_head_ = true;
        head_rows_ = gr_T_;
    }
    static const bool prof = std::getenv("STRATA_METAL_CHAIN_PROF") != nullptr;
    if (prof) gr_report(stderr);
    return true;
}

void Window::gr_report(FILE* f) {
    const GrStat& s = gstat_;
    const double r = s.rounds > 0 ? (double) s.rounds : 1.0;
    std::string nt, gt;
    for (int t = 1; t <= MAXT; ++t)
        if (s.nT[t] > 0) {
            nt += " T" + std::to_string(t) + " " + std::to_string(s.nT[t]);
            char b[48];
            std::snprintf(b, sizeof b, "  T%d %.3f", t, s.gpuT[t] / (double) s.nT[t]);
            gt += b;
        }
    std::fprintf(f, "strata metal chain: %lld chains, %lld rounds (%s), %lld dropped, %.3f ms a round of wall time\n",
                 (long long) s.chains, (long long) s.rounds, nt.c_str(), (long long) s.drops, s.wall_ms / r);
    std::fprintf(f, "strata metal chain: GPU per buffer%s ms; gap between buffers %.4f ms (%lld of %lld over 0.05 ms)\n", gt.c_str(),
                 s.gaps_n ? s.gap_ms / s.gaps_n : 0.0, (long long) s.gap_big, (long long) s.gaps_n);
    std::fprintf(f, "strata metal chain: host per round: encode %.3f, wait for the outputs %.3f, for the drafts %.3f, PLE gather %.3f, "
                    "commit -> signal %.3f ms; %lld buffers encoded late; %lld lookup windows encoded ahead, %lld of them run\n",
                 s.enc_ms / r, s.wait_acc_ms / r, s.wait_next_ms / r, s.gather_ms / r, s.sig_after_commit_ms / r, (long long) s.slow_enc,
                 (long long) s.ahead, (long long) s.ahead_used);
}


// GPU-driven decode rounds (STRATA_METAL_CHAIN=1, generate.cpp's decode loops): Window::gr_*, strata/program/metal_chain.hpp
bool chain_able(std::string& why) {
    if (g_window == nullptr) { why = "no decode window"; return false; }
    return g_window->gr_able(why);
}
static Window::GrLimits chain_lim(const ChainLim& c) {
    Window::GrLimits l;
    l.bound = c.bound; l.produced = c.produced; l.max_new = c.max_new; l.hold_n = c.hold_n; l.hold_id = c.hold_id;
    return l;
}
static Window::GrWin chain_win(const ChainWin& c) {
    Window::GrWin w;
    w.T = c.T; w.mask = c.mask; w.k4 = c.k4; w.k4_min_p = c.k4_min_p;
    for (int t = 0; t < kChainMaxT; ++t) w.W[t] = c.W[t];
    return w;
}
void chain_prewarm(int draft_steps) {
    if (g_window != nullptr) g_window->gr_prewarm(draft_steps);
}
bool chain_begin(const ChainWin& w, int64_t p, int draft_steps, const ChainLim& lim, const int64_t* eos, int n_eos, const ChainSamp& sp,
                 std::string& err) {
    if (g_window == nullptr) { err = "metal chain: no decode window"; return false; }
    Window::GrSamp gs;
    gs.sp = sp.sp;
    gs.tail = sp.pen_tail;
    gs.n_tail = sp.n_tail;
    gs.h = sp.pen_h;
    return g_window->gr_begin(chain_win(w), p, draft_steps, chain_lim(lim), eos, n_eos, gs, err);
}
bool chain_accept(ChainAcc& acc, std::string& err) {
    Window::GrAcc a;
    if (!g_window->gr_accept(a, err)) return false;
    acc.round = a.round; acc.p = a.p; acc.T = a.T; acc.a = a.a; acc.nf = a.nf;
    for (int t = 0; t < kChainMaxT; ++t) { acc.W[t] = a.W[t]; acc.out[t] = a.out[t]; }
    return true;
}
bool chain_go(bool drop, bool* dropped, std::string& err) { return g_window->gr_go(drop, dropped, err); }
bool chain_draft(int j, int32_t* tok, float* prob, std::string& err) { return g_window->gr_draft(j, tok, prob, err); }
bool chain_submit(const ChainWin& w, const ChainLim& lim, std::string& err) { return g_window->gr_submit(chain_win(w), chain_lim(lim), err); }
bool chain_precode(int T) { return g_window != nullptr && g_window->gr_precode_t(T); }
bool chain_end(std::string& err) { return g_window == nullptr || g_window->gr_end(err); }
int chain_times(std::vector<std::pair<int64_t, double>>& out) { return g_window == nullptr ? 0 : g_window->gr_times(out); }
void chain_report() { if (g_window != nullptr) g_window->gr_report(stderr); }
void mrope_cells_set(int64_t cells) { g_mrope_cells = cells; }
