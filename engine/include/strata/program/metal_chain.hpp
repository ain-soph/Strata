// strata/program/metal_chain.hpp - the GPU-driven decode rounds' interface between the decode loops (program/generate.cpp,
// program/metal_chain/*.inc) and the Metal window (metal/src/engine/window_chain.inc Window::gr_*).  STRATA_METAL_CHAIN=1, off by default.  Layouts behind it:
// metal/src/engine/msl/chain.metal and runs/chain-ext-20261205/p1/INTERFACES.md.
#pragma once
#include "strata/core/serve_stop_bound.hpp"

#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace strata::kernels { struct SamplerParams; }

namespace strata::metal_engine {
constexpr int kChainMaxT = 8;   // window rows (the window's MAXT); draft steps up to kChainMaxT - 1
// the request's bound (serve_stop_bound / serve_hold_remaining) in the host's 64-bit terms
struct ChainLim { bool bound = false; int64_t produced = 0, max_new = 0, hold_n = -1, hold_id = -1; };
// a round's window: T rows.  Bit t of mask: row t is W[t] (the host's: a lookup window, a lookup chain's tail, a learning stretch's
// forced rows); else row 0 is the round before's output out[a] and row t its draft t - 1 (the GPU's).  k4: the round's draft steps
// stop at the first draft below k4_min_p (set only when the next window's rule is min-p alone; the round lists hold the gates unless
// STRATA_METAL_CHAIN_K4=0)
struct ChainWin { int T = 1; int32_t W[kChainMaxT] = {}; uint32_t mask = 0; bool k4 = false; float k4_min_p = 0.0f; };
struct ChainAcc { int64_t round = 0, p = 0; int T = 0, a = 0; int32_t W[kChainMaxT] = {}, out[kChainMaxT] = {}; uint32_t nf = 0; };
// a sampled, penalised or biased head (P2): sp = Verifier::chain_sampling() (null = the argmax; its counter is not used: a round's is
// its first position, written on the GPU); pen_tail[0..n_tail) the penalty window's tokens before the first round's W[0]
// (generate.cpp consumed[pen_gen0 ..]), pen_h its rows' length (min(penalty_last_n, 4096); 0 = none).  Read at chain_begin only.
struct ChainSamp { const strata::kernels::SamplerParams* sp = nullptr; const int32_t* pen_tail = nullptr; int64_t n_tail = 0; int pen_h = 0; };
bool chain_able(std::string& why);
// the round lists of every window size built now (at load); draft_steps = the request loop's S_mtp - 1
void chain_prewarm(int draft_steps);
// the first round: every row the host's
bool chain_begin(const ChainWin& w, int64_t p, int draft_steps, const ChainLim& lim, const int64_t* eos, int n_eos, const ChainSamp& sp,
                 std::string& err);
bool chain_accept(ChainAcc& acc, std::string& err);   // the round's outputs (its first publish)
// the round's go or drop (once a round, after chain_accept; *dropped: what happened - a one-row round without the end-of-round fold
// cannot be dropped).  Dropped: nothing of the round is kept, and the chain ends next (chain_end).
bool chain_go(bool drop, bool* dropped, std::string& err);
bool chain_draft(int j, int32_t* tok, float* prob, std::string& err);   // the round's draft j (its publish)
bool chain_submit(const ChainWin& w, const ChainLim& lim, std::string& err);
// after chain_accept: the next round's buffer for a window of T rows encoded now, ahead of the drafts (a lookup window wider than the MTP's
// that the host expects: the drafts decide whether it is taken).  A hint: chain_submit runs whatever window it is given; false = not encoded
bool chain_precode(int T);
bool chain_end(std::string& err);   // every buffer in flight ended, the state handed back to the host path
int chain_times(std::vector<std::pair<int64_t, double>>& out);   // reaped rounds' GPU time: (round, ms), appended
void chain_report();
void mrope_cells_set(int64_t cells);   // --vision: the host M-RoPE table's cells (mrope_sync stops there; the host path too)

// ---- the host loops' rules for the rounds (plain functions: metal/tests/chain_host_test.cpp)
// A STOP seen before the host took a round's outputs drops the round whole exactly when the host path drops its window
// (serve_skip_stopped_window: STRATA_SERVE_STOP_SKIP=0 keeps it; a round is never a merged window or a request's first window, and its
// commit waits for the go, so it can always be left undone)
inline bool chain_drop_on_stop(bool stop_skip, bool stop_seen) {
    return strata::core::serve_skip_stopped_window(stop_skip, stop_seen, false, false, true);
}
// The request's next decode window: a round on the GPU (nullptr) or the host path's window, and why.  why_off: the request does not take
// the chain (chain_able, the request's switches).  nf_off: one of its rounds had non-finite logits with STRATA_NAN_GUARD=0 (its tokens
// went out): the rest of the request decodes on the host path, whose guard-off windows go on as before the chain.
inline const char* chain_host_why(bool req_chain, bool nf_off, bool first_window, const char* why_off) {
    if (!req_chain) return why_off;
    if (nf_off) return "after a guard-off non-finite round";
    if (first_window) return "the first window";
    return nullptr;
}
// The switches whose values the rounds' draft-costs key digests (generate.cpp metal_chain/host.inc chain_costs_key_part): every one
// that changes what a round encodes or how long it runs.  A switch the rounds gain goes on the list (the key then changes once).
inline constexpr const char* kChainCostSwitches[] = {
    "STRATA_METAL_COMPACT_BATCH", "STRATA_METAL_BATCH_MTP", "STRATA_METAL_BATCH_MTP_DRAFTS", "STRATA_METAL_CHAIN_T1FOLD",
    "STRATA_METAL_CHAIN_K4", "STRATA_METAL_CHAIN_AHEAD", "STRATA_METAL_CHAIN_PENCNT", "STRATA_METAL_CHAIN_NOGATE",
    "STRATA_METAL_QSA_SCORE_T", "STRATA_METAL_QSA_UNDO", "STRATA_METAL_LAZY_FOLD", "STRATA_METAL_MTP_CHAIN", "STRATA_METAL_GEMV_NR",
    "STRATA_METAL_MOE_GU", "STRATA_METAL_MOE_DN", "STRATA_METAL_F16", "STRATA_METAL_TOPK_SPLIT", "STRATA_METAL_TOPK_SPLIT_MIN"};
}  // namespace strata::metal_engine
