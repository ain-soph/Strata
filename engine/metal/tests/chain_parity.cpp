// metal/tests/chain_parity.cpp - the GPU-driven decode rounds' small kernels (src/engine/msl/chain.metal, qwen4-fused step 1)
// against the host rules they replace, and the runtime's round plumbing:
//
//   chain_accept     the accepted count with serve_hold_remaining + serve_stop_bound (core/serve_stop_bound.hpp, the 64-bit
//                    host functions themselves) over random windows: T 1..8, every reject position, the bound on / off, holds
//                    whose ID is in the window, a 64-bit ID, end-token lists of 0..40 ids (some past 31 bits), non-finite rows,
//                    all-NaN outputs (0x7fffffff); the clamped ids, the draft's / fold's arguments, the ring words and tags
//   chain_win        the window rows by the host's mask
//   chain_gate       the kept rows (a + 1, or 0 for a dropped round) and the fold's grids (zero when dropped)
//   chain_undo       Window::commit's undo_tail order (last row first) for T 1..8 (two rows on one ring row past 4), every a, the
//                    four tail offsets p & 3, kept and dropped
//   chain_dgate      K4: the draft steps run up to the first draft below min-p (the host's MtpDrafter rule), their grids zero past it
//   chain_ple_hist   Window::commit's PLE history shift for every a
//   chain_ids        mtp_encode's dense-attention lists of the draft steps' cells
//   chain_mark / chain_next / chain_rowcopy / chain_iota / chain_nan / chain_lpcopy
//   argmax#nf        sample.metal ARG_NF: the argmax bitwise that of the plain pipeline, the row flags the host bit test's
//   encode_cb marks  a CB_SIGNAL mark: pub_wait sees the value and the writes before it; a CB_WAIT mark holds the buffer until
//                    the host signals
// Exit status 0 when everything matches.
#include "mtl_rt.h"
#include "engine/pos_slots.h"
#include "engine/chain_ring.h"
#include "strata/core/serve_stop_bound.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
// chain.metal / window.cpp layout (runs/chain-ext-20261205/p1/INTERFACES.md)
constexpr size_t CS_QA = 0, CS_QM = 2048, CS_GRID = 2304, CS_GRID1 = 2432, CS_MC = 2560, CS_MD = 4352, CS_GDN = 7936, CS_ST = 8192, CS_BYTES = 16384;
enum : int { ST_P = 0, ST_ROUND = 1, ST_W = 2, ST_A = 10, ST_OUT = 11, ST_TOKA = 19, ST_D = 20, ST_NS = 27, ST_DRUN = 28, ST_KEEP = 29,
             ST_MAXC = 32, ST_EPS = 33, ST_HK = 34, ST_HV = 35, ST_CH = 36, ST_MAXT = 37, ST_NEXTP = 38, ST_NV = 39, ST_GEN = 40 };
constexpr int RING_WORDS = 32, MAXT = 8, RW_A = 0, RW_OUT = 1, RW_NF = 9, RW_NEXTP = 10, RW_D = 11, RW_DRUN = 25;
struct GrLimDev {
    uint32_t bound, hold; int32_t rem_free, rem_hold; uint32_t hold_id, n_eos; int32_t nan_row; uint32_t nan_all; uint32_t gen;
    uint32_t mask, k4; float k4_minp; uint32_t drop, r13, r14, r15;
    uint32_t hw[8];
};

struct QsaArgs { uint32_t pos0, pos_base, max_cells, n_tok; float eps; };
struct GdnArgs { uint32_t h_k, h_v, channels, commit; float eps; uint32_t plane; };
int32_t clamp30(int64_t v) { return (int32_t) std::clamp<int64_t>(v, -(int64_t(1) << 30), int64_t(1) << 30); }
// window.cpp gr_set_lim
GrLimDev lim_of(bool bound, int64_t produced, int64_t max_new, int64_t hold_n, int64_t hold_id, uint32_t n_eos) {
    GrLimDev L{};
    L.bound = bound ? 1u : 0u;
    L.hold = hold_n > 0 && hold_id >= 0 ? 1u : 0u;
    L.rem_free = clamp30(max_new - produced);
    L.rem_hold = clamp30(std::min(max_new, hold_n) - produced);
    L.hold_id = hold_id >= 0 && hold_id <= (int64_t) INT32_MAX ? (uint32_t) hold_id : 0xFFFFFFFFu;
    L.n_eos = n_eos;
    L.nan_row = -1;
    return L;
}
int fails = 0;
void check(bool ok, const char* what, int k) {
    if (!ok && ++fails <= 30) std::printf("  FAIL %s (case %d)\n", what, k);
}
std::string msl(const char* name) {
    std::string f = __FILE__;
    return f.substr(0, f.rfind('/')) + "/../src/engine/msl/" + name;
}
}  // namespace

int main() {
    mtl::Context cx;
    std::printf("device %s\n", cx.device_name().c_str());
    const int lib = cx.compile({msl("chain.metal")}, "#define NO_GGML_COMMON 1\n");
    const int lsm = cx.compile({"sample.metal"}, "#define NO_GGML_COMMON 1\n");
    std::mt19937_64 rng(879);
    auto U = [&](int64_t lo, int64_t hi) { return std::uniform_int_distribution<int64_t>(lo, hi)(rng); };
    const uint32_t NV = 248320;
    mtl::Buffer ctl = cx.alloc(CS_BYTES), ring = cx.alloc(8 * 4 * RING_WORDS), lims = cx.alloc(4 * 256), eos = cx.alloc(4 * 64),
                nf = cx.alloc(4 * MAXT), tokout = cx.alloc(4 * MAXT);
    uint32_t* st = (uint32_t*) (ctl.as<uint8_t>() + CS_ST);
    mtl::Pipeline p_acc = cx.pipeline(lib, "chain_accept", {});

    // ---------------------------------------------------------------------------------------------- chain_accept
    int n_acc = 0;
    for (int k = 0; k < 40000; ++k) {
        const int T = (int) U(1, MAXT);
        const int ns = (int) U(1, MAXT - 1);
        const int64_t p = U(0, 1 << 20), round = U(0, 1 << 30);
        std::memset(ctl.ptr, 0, CS_BYTES);
        st[ST_MAXC] = 1 << 21;
        const float eps = 1e-6f;
        std::memcpy(&st[ST_EPS], &eps, 4);
        st[ST_HK] = 16; st[ST_HV] = 32; st[ST_CH] = 8192; st[ST_MAXT] = MAXT; st[ST_NV] = NV; st[ST_NS] = (uint32_t) ns;
        st[ST_P] = (uint32_t) p;
        st[ST_ROUND] = (uint32_t) round;
        // the window W and the outputs: a prefix of matches of random length, then (maybe) a mismatch
        int32_t W[MAXT], out[MAXT];
        for (int t = 0; t < MAXT; ++t) { W[t] = (int32_t) U(0, NV - 1); out[t] = (int32_t) U(0, NV - 1); }
        const int want_a = (int) U(0, T - 1);
        for (int t = 0; t < want_a; ++t) out[t] = W[t + 1];
        if (want_a + 1 < T && out[want_a] == W[want_a + 1]) out[want_a] = (W[want_a + 1] + 1) % (int32_t) NV;
        // all-NaN rows (argmax's 0x7fffffff) and the small ids the end tokens / the hold may name
        for (int t = 0; t < T; ++t) {
            const int64_t r = U(0, 19);
            if (r == 0) out[t] = INT32_MAX;
            else if (r <= 3) out[t] = (int32_t) U(0, 7);
        }
        for (int t = 0; t < MAXT; ++t) st[ST_W + t] = (uint32_t) W[t];
        for (int t = 0; t < MAXT; ++t) tokout.as<int32_t>()[t] = t < T ? out[t] : -5;
        uint32_t nfm = 0;
        for (int t = 0; t < MAXT; ++t) {
            const uint32_t f = t < T && U(0, 9) == 0 ? 1u : 0u;
            nf.as<uint32_t>()[t] = f;
            if (t < T && f) nfm |= 1u << t;
        }
        // the request's bound in the host's 64-bit terms
        const bool bound = U(0, 4) != 0;
        const int64_t max_new = U(1, 3) == 1 ? U(1, 10) : U(1, int64_t(1) << 40);
        int64_t produced = 0, hold_n = -1, hold_id = -1;
        switch (U(0, 4)) {
            case 0: break;
            case 1: hold_n = U(1, 12); hold_id = U(0, 7); break;
            case 2: hold_n = U(1, int64_t(1) << 40); hold_id = out[U(0, T - 1)]; break;
            case 3: hold_n = U(1, 12); hold_id = (int64_t(1) << 32) + out[U(0, T - 1)]; break;   // (truncated to 32 bits it would match)
            default: hold_n = U(1, 12); hold_id = INT32_MAX; break;                            // (equals an all-NaN row's output)
        }
        // a round runs only while the request may still emit (serve: produced_n < cap_now())
        const int64_t cap = hold_n > 0 && hold_id >= 0 ? std::min(max_new, hold_n) : max_new;
        produced = U(0, std::min<int64_t>(cap - 1, 1 << 20));
        std::vector<int64_t> E;
        const int ne = (int) U(0, 40);
        for (int i = 0; i < ne; ++i) {
            const int64_t r = U(0, 9);
            E.push_back(r < 4 ? U(0, 7) : r < 6 ? (int64_t(1) << 32) + U(0, 7) : r < 7 ? -U(1, 5) : U(0, NV - 1));
        }
        std::vector<uint32_t> Ed;
        for (int64_t e : E)
            if (e >= 0 && e <= (int64_t) INT32_MAX) Ed.push_back((uint32_t) e);
        if (!Ed.empty()) std::memcpy(eos.ptr, Ed.data(), 4 * Ed.size());
        std::memset(lims.ptr, 0xAB, 4 * 256);
        const uint32_t gen = (uint32_t) U(0, 1000);
        {
            GrLimDev L = lim_of(bound, produced, max_new, hold_n, hold_id, (uint32_t) Ed.size());
            L.gen = gen;
            *(GrLimDev*) (lims.as<uint8_t>() + (size_t) (round & 3) * 256) = L;
        }
        std::memset(ring.ptr, 0, 8 * 4 * RING_WORDS);
        mtl::Dispatch d;
        d.p = &p_acc;
        const uint32_t drun0 = U(0, 1) ? 1u : (uint32_t) ns;
        struct { uint32_t T, drun0; } aa{(uint32_t) T, drun0};
        d.args = {mtl::Arg::B(ctl), mtl::Arg::B(tokout), mtl::Arg::B(ring), mtl::Arg::V(aa), mtl::Arg::B(lims), mtl::Arg::B(eos), mtl::Arg::B(nf)};
        d.tg[0] = 32;
        cx.run({d});
        // the host path: the prefix, then (under the bound) serve_stop_bound(serve_hold_remaining(...))
        int a = 0;
        while (a + 1 < T && W[a + 1] == out[a]) ++a;
        if (bound)
            a = strata::core::serve_stop_bound(a + 1, strata::core::serve_hold_remaining(a + 1, produced, max_new, hold_n, hold_id, out), out,
                                               [&](int32_t y) { return std::find(E.begin(), E.end(), (int64_t) y) != E.end(); }) - 1;
        auto ok_id = [&](int32_t y) { return y >= 0 && (uint32_t) y < NV ? (uint32_t) y : 0u; };
        if ((int) st[ST_A] != a && fails < 3)
            std::printf("  case %d: T %d gpu a %u host a %d; bound %d rem %lld hold %lld:%lld\n", k, T, st[ST_A], a, (int) bound,
                        (long long) (max_new - produced), (long long) hold_n, (long long) hold_id);
        check((int) st[ST_A] == a, "chain_accept: the accepted count", k);
        int32_t og[MAXT];   // (the kernel reads the window's T outputs; the words past them are 0)
        for (int t = 0; t < MAXT; ++t) og[t] = t < T ? out[t] : 0;
        for (int t = 0; t < MAXT; ++t) check(st[ST_OUT + t] == ok_id(og[t]), "chain_accept: the clamped outputs", k);
        check(st[ST_TOKA] == ok_id(out[a]), "chain_accept: out[a] clamped", k);
        check(st[ST_KEEP] == (uint32_t) (a + 1) && st[ST_DRUN] == drun0, "chain_accept: kept rows, draft steps to run", k);
        for (int j = 0; j < MAXT - 1; ++j) {
            const QsaArgs* q = (const QsaArgs*) (ctl.as<uint8_t>() + CS_MD + 512 * j);
            const QsaArgs* qm = (const QsaArgs*) (ctl.as<uint8_t>() + CS_MD + 512 * j + 256);
            if (j < ns)
                check(q->pos0 == (uint32_t) (p + a + j) && q->n_tok == 1 && q->max_cells == (1u << 21) && q->eps == eps && qm->pos0 == (uint32_t) (p + a + j) &&
                          qm->n_tok == MAXT, "chain_accept: draft step j's QsaArgs and merge", k * 10 + j);
            else
                check(q->pos0 == 0 && q->n_tok == 0, "chain_accept: no QsaArgs past the draft steps", k * 10 + j);
        }
        const GdnArgs* g = (const GdnArgs*) (ctl.as<uint8_t>() + CS_GDN);
        check(g->commit == (0x100u | (uint32_t) (a + 1)) && g->h_k == 16 && g->h_v == 32 && g->channels == 8192 && g->plane == 0, "chain_accept: the fold's GdnArgs", k);
        const uint64_t* rw = (const uint64_t*) ring.ptr + (size_t) (round & 3) * RING_WORDS;
        const uint64_t tag = strata_metal::ring_tag(round, gen);
        check(rw[RW_A] == (tag | (uint32_t) a), "chain_accept: ring a", k);
        for (int t = 0; t < MAXT; ++t) check(rw[RW_OUT + t] == (tag | (uint32_t) og[t]), "chain_accept: ring outputs (raw)", k);
        check(rw[RW_NF] == (tag | nfm), "chain_accept: ring non-finite mask", k);
        check(st[ST_GEN] == gen, "chain_accept: the round's generation", k);
        // the host's check (window.cpp ring_has): this round and generation pass; the generation before, or the round 4 back, do not
        check(strata_metal::ring_check(rw[0], round, gen) == 0 && strata_metal::ring_check(rw[0], round, gen - 1) == 2 &&
                  strata_metal::ring_check(rw[0], round + 4, gen) == 1, "ring_check: round / generation", k);
        ++n_acc;
    }
    std::printf("chain_accept: %d random windows (T 1..8, 1..7 draft steps)\n", n_acc);

    // ---------------------------------------------------------------------------------------------- chain_win
    {
        mtl::Pipeline pw = cx.pipeline(lib, "chain_win", {});
        int n = 0;
        for (int k = 0; k < 2000; ++k) {
            const uint32_t round = (uint32_t) U(0, 1 << 30);
            std::memset(ctl.ptr, 0, CS_BYTES);
            st[ST_ROUND] = round;
            st[ST_TOKA] = (uint32_t) U(0, NV - 1);
            for (int j = 0; j < MAXT - 1; ++j) st[ST_D + j] = (uint32_t) U(0, NV - 1);
            std::memset(lims.ptr, 0xCD, 4 * 256);
            GrLimDev* L = (GrLimDev*) (lims.as<uint8_t>() + (round & 3) * 256);
            L->mask = (uint32_t) U(0, 255);
            for (int t = 0; t < MAXT; ++t) L->hw[t] = (uint32_t) U(0, NV - 1);
            mtl::Dispatch d;
            d.p = &pw; d.args = {mtl::Arg::B(ctl), mtl::Arg::B(lims)}; d.tg[0] = 32;
            cx.run({d});
            bool ok = st[ST_W] == ((L->mask & 1u) ? L->hw[0] : st[ST_TOKA]);
            for (int t = 1; t < MAXT; ++t) ok = ok && st[ST_W + t] == (((L->mask >> t) & 1u) ? L->hw[t] : st[ST_D + t - 1]);
            check(ok, "chain_win: the window rows by the mask", k);
            ++n;
        }
        std::printf("chain_win: %d cases\n", n);
    }

    // ---------------------------------------------------------------------------------------------- chain_gate / chain_undo / chain_ple_hist
    {
        const uint32_t ID = 128, HIST = 4, WIDTH = 1000;
        mtl::Buffer tail = cx.alloc(4 * 4 * ID), undo = cx.alloc(4 * MAXT * ID), hist = cx.alloc(4 * HIST * WIDTH), normw = cx.alloc(4 * MAXT * WIDTH),
                    grids = cx.alloc(16 * 8), tmpl = cx.alloc(16 * 8);
        mtl::Pipeline pu = cx.pipeline(lib, "chain_undo", {}), ph = cx.pipeline(lib, "chain_ple_hist", {}), pg = cx.pipeline(lib, "chain_gate", {});
        int n = 0;
        for (int T = 1; T <= MAXT; ++T)
            for (int a = 0; a < T; ++a)
                for (int off = 0; off < 4; ++off)
                    for (int drop = 0; drop < 2; ++drop) {
                        const int64_t p = 4 * U(0, 1000) + off;
                        const uint32_t round = (uint32_t) U(1, 1 << 30);
                        std::memset(ctl.ptr, 0, CS_BYTES);
                        // after chain_next: ST_P is the next round's, ST_ROUND the next one (the gate reads the round before's GrLim)
                        st[ST_P] = (uint32_t) (p + a + 1);
                        st[ST_A] = (uint32_t) a;
                        st[ST_ROUND] = round;
                        std::memset(lims.ptr, 0, 4 * 256);
                        ((GrLimDev*) (lims.as<uint8_t>() + ((round - 1) & 3) * 256))->drop = (uint32_t) drop;
                        ((GrLimDev*) (lims.as<uint8_t>() + (round & 3) * 256))->drop = (uint32_t) (1 - drop);   // (the other round's: not read)
                        for (int i = 0; i < 8; ++i)
                            for (int c = 0; c < 4; ++c) { tmpl.as<uint32_t>()[4 * i + c] = (uint32_t) (100 * i + c + 1); grids.as<uint32_t>()[4 * i + c] = 7; }
                        std::vector<float> t0(4 * ID), h0(HIST * WIDTH);
                        for (auto& v : t0) v = (float) U(-1000, 1000);
                        for (auto& v : h0) v = (float) U(-1000, 1000);
                        std::memcpy(tail.ptr, t0.data(), 4 * t0.size());
                        std::memcpy(hist.ptr, h0.data(), 4 * h0.size());
                        for (uint32_t i = 0; i < MAXT * ID; ++i) undo.as<float>()[i] = (float) U(-1000, 1000);
                        for (uint32_t i = 0; i < MAXT * WIDTH; ++i) normw.as<float>()[i] = (float) U(-1000, 1000);
                        mtl::Dispatch dg, du, dh;
                        struct { uint32_t first, count; } ga{2, 3};
                        dg.p = &pg; dg.args = {mtl::Arg::B(ctl), mtl::Arg::B(lims), mtl::Arg::B(grids), mtl::Arg::B(tmpl), mtl::Arg::V(ga)}; dg.tg[0] = 32;
                        struct { uint32_t T, id; } ua{(uint32_t) T, ID};
                        du.p = &pu; du.args = {mtl::Arg::B(ctl), mtl::Arg::B(tail), mtl::Arg::B(undo), mtl::Arg::V(ua)};
                        du.grid[0] = (ID + 255) / 256; du.tg[0] = 256;
                        struct { uint32_t hist, width; } ha{HIST, WIDTH};
                        dh.p = &ph; dh.args = {mtl::Arg::B(ctl), mtl::Arg::B(hist), mtl::Arg::B(normw), mtl::Arg::V(ha)};
                        dh.grid[0] = (WIDTH + 255) / 256; dh.tg[0] = 256;
                        cx.run({dg, du, dh});
                        // Window::commit with n_keep = a + 1 (or 0: a dropped round keeps nothing): for t = T-1 down to n_keep undo_tail(row t ->
                        // tail[(p + t) & 3]) - with T > 4 two rows share a ring row, and the last write is the older value; then the PLE shift
                        const int keep = drop ? 0 : a + 1;
                        for (int t = T - 1; t >= keep; --t)
                            std::memcpy(&t0[(size_t) ((p + t) & 3) * ID], undo.as<float>() + (size_t) t * ID, 4 * ID);
                        for (int t = 0; t < keep; ++t)
                            for (uint32_t c = 0; c < WIDTH; ++c) {
                                float* col = &h0[(size_t) c * HIST];
                                for (uint32_t r = 0; r + 1 < HIST; ++r) col[r] = col[r + 1];
                                col[HIST - 1] = normw.as<float>()[(size_t) t * WIDTH + c];
                            }
                        const int cs = ((T * 10 + a) * 4 + off) * 2 + drop;
                        check(st[ST_KEEP] == (uint32_t) keep, "chain_gate: the kept rows", cs);
                        bool gok = true;
                        for (int i = 0; i < 8; ++i)
                            for (int c = 0; c < 4; ++c) {
                                const uint32_t want = i >= 2 && i < 5 ? (drop ? 0u : (uint32_t) (100 * i + c + 1)) : 7u;
                                gok = gok && grids.as<uint32_t>()[4 * i + c] == want;
                            }
                        check(gok, "chain_gate: the fold's grids (zero when dropped)", cs);
                        check(std::memcmp(tail.ptr, t0.data(), 4 * t0.size()) == 0, "chain_undo", cs);
                        check(std::memcmp(hist.ptr, h0.data(), 4 * h0.size()) == 0, "chain_ple_hist", cs);
                        ++n;
                    }
        std::printf("chain_gate / chain_undo / chain_ple_hist: %d cases (T 1..8, every a, the four offsets p & 3, kept / dropped)\n", n);
    }

    // ---------------------------------------------------------------------------------------------- chain_dgate (K4) + chain_mark
    {
        mtl::Buffer grids = cx.alloc(16 * 64), tmpl = cx.alloc(16 * 64), dprob = cx.alloc(4 * MAXT), dout = cx.alloc(4 * MAXT),
                    plan = cx.alloc(4 * 16 * MAXT);
        mtl::Pipeline pd = cx.pipeline(lib, "chain_dgate", {}), pm = cx.pipeline(lib, "chain_mark", {});
        int n = 0;
        for (int k = 0; k < 3000; ++k) {
            const int ns = (int) U(1, MAXT - 1);
            const uint32_t round = (uint32_t) U(0, 1 << 30), gen = (uint32_t) U(0, 255);
            const bool k4 = U(0, 3) != 0;
            const float minp = (float) U(1, 9) / 10.0f;
            std::memset(ctl.ptr, 0, CS_BYTES);
            st[ST_ROUND] = round; st[ST_GEN] = gen; st[ST_NV] = NV;
            st[ST_DRUN] = k4 ? 1u : (uint32_t) ns;   // (chain_accept's drun0: 1 in a K4 list, else every step)
            std::memset(lims.ptr, 0, 4 * 256);
            GrLimDev* L = (GrLimDev*) (lims.as<uint8_t>() + (round & 3) * 256);
            L->k4 = k4 ? 1u : 0u;
            L->k4_minp = minp;
            float pr[MAXT];
            for (int j = 0; j < MAXT; ++j) { pr[j] = (float) U(0, 10) / 10.0f; dprob.as<float>()[j] = pr[j]; dout.as<int32_t>()[j] = (int32_t) U(0, NV - 1); }
            // step j's slots: [8 j, 8 j + 3)
            for (int i = 0; i < 64; ++i)
                for (int c = 0; c < 4; ++c) { tmpl.as<uint32_t>()[4 * i + c] = (uint32_t) (1000 + 10 * i + c); grids.as<uint32_t>()[4 * i + c] = 5; }
            std::memset(ring.ptr, 0, 8 * 4 * RING_WORDS);
            // step j's routing-plan grids (the draft MoE's indirect gate-up / down): words 16 j + 4 .. + 3 and 16 j + 8 .. + 3 (0, 1 or 2 of
            // them); 7 everywhere else - kept unless the step is stopped
            for (int i = 0; i < 16 * MAXT; ++i) plan.as<uint32_t>()[i] = 7;
            int nind[MAXT] = {};
            for (int j = 0; j < MAXT; ++j) nind[j] = (int) U(0, 2);
            std::vector<mtl::Dispatch> ds;
            auto mark = [&](uint32_t j) {
                mtl::Dispatch m;
                struct { uint32_t j; } ma{j};
                m.p = &pm; m.args = {mtl::Arg::B(ctl), mtl::Arg::B(dout), mtl::Arg::B(dprob), mtl::Arg::B(ring), mtl::Arg::V(ma)}; m.tg[0] = 32;
                ds.push_back(m);
            };
            mark(0);
            for (int j = 1; j < ns; ++j) {
                if (k4) {
                    mtl::Dispatch d;
                    struct { uint32_t j, first, count, nind, ind0, ind1; } da{(uint32_t) j, (uint32_t) (8 * j), 3, (uint32_t) nind[j],
                                                                              (uint32_t) (16 * j + 4), (uint32_t) (16 * j + 8)};
                    d.p = &pd; d.args = {mtl::Arg::B(ctl), mtl::Arg::B(lims), mtl::Arg::B(dprob), mtl::Arg::B(grids), mtl::Arg::B(tmpl), mtl::Arg::B(ring),
                                         mtl::Arg::V(da), mtl::Arg::B(plan)};
                    d.tg[0] = 32;
                    ds.push_back(d);
                }
                mark((uint32_t) j);
            }
            cx.run(ds);
            // the host's rule (MtpDrafter::draft / Window::mtp_draft): the steps run up to the first draft below min-p
            int run = 1;
            if (k4) { while (run < ns && pr[run - 1] >= minp) ++run; }
            else run = ns;
            check(st[ST_DRUN] == (uint32_t) run, "chain_dgate: the steps run", k);
            const uint64_t* rw = (const uint64_t*) ring.ptr + (size_t) (round & 3) * RING_WORDS;
            const uint64_t tag = strata_metal::ring_tag(round, gen);
            bool ok = true;
            for (int j = 1; j < ns && k4; ++j)
                for (int c = 0; c < 3; ++c)
                    for (int w = 0; w < 4; ++w) {
                        const int i = 8 * j + c;
                        ok = ok && grids.as<uint32_t>()[4 * i + w] == (j < run ? (uint32_t) (1000 + 10 * i + w) : 0u);
                    }
            check(ok, "chain_dgate: a step's grids (zero once a draft is below min-p)", k);
            bool pok = true;
            for (int j = 0; j < MAXT; ++j)
                for (int w = 0; w < 16; ++w) {
                    const int slot = w < 4 ? -1 : w < 7 ? 0 : w >= 8 && w < 11 ? 1 : -1;
                    const bool zero = k4 && j >= 1 && j < ns && j >= run && slot >= 0 && slot < nind[j];
                    pok = pok && plan.as<uint32_t>()[16 * j + w] == (zero ? 0u : 7u);
                }
            check(pok, "chain_dgate: a stopped step's routing-plan grids zero, the others kept", k);
            if (k4 && ns > 1) check(rw[RW_DRUN] == (tag | (uint32_t) run), "chain_dgate: the ring's steps-run word", k);
            bool mok = true;
            for (int j = 0; j < MAXT - 1; ++j) {
                uint32_t pb;
                std::memcpy(&pb, &pr[j], 4);
                const bool want = j < run;
                mok = mok && (want ? rw[RW_D + 2 * j] == (tag | (uint32_t) dout.as<int32_t>()[j]) && rw[RW_D + 1 + 2 * j] == (tag | pb)
                                   : rw[RW_D + 2 * j] == 0 && rw[RW_D + 1 + 2 * j] == 0);
            }
            check(mok, "chain_mark: the drafts that ran, nothing for the others", k);
            ++n;
        }
        std::printf("chain_dgate / chain_mark: %d cases (1..7 steps, K4 on / off)\n", n);
    }

    // ---------------------------------------------------------------------------------------------- chain_ids / rowcopy / next / iota
    {
        const uint32_t BUD = 2051, SPAN = 2050, RN = 1000;
        mtl::Buffer ids = cx.alloc(4 * MAXT * BUD), src = cx.alloc(4 * MAXT * RN), dst = cx.alloc(4 * RN), dout = cx.alloc(4 * MAXT),
                    qids = cx.alloc(4 * MAXT * BUD);
        mtl::Pipeline pi = cx.pipeline(lib, "chain_ids", {}), pr = cx.pipeline(lib, "chain_rowcopy", {}), pn = cx.pipeline(lib, "chain_next", {}),
                      pio = cx.pipeline(lib, "chain_iota", {});
        int n = 0;
        for (int k = 0; k < 300; ++k) {
            const int64_t p = k < 20 ? k : U(0, 1 << 20);
            const int a = (int) U(0, MAXT - 1), ns = (int) U(1, MAXT - 1), drun = (int) U(1, ns);
            const int64_t round = U(0, 1 << 30);
            std::memset(ctl.ptr, 0, CS_BYTES);
            st[ST_MAXC] = 1 << 21; st[ST_MAXT] = MAXT; st[ST_NV] = NV; st[ST_NS] = (uint32_t) ns; st[ST_DRUN] = (uint32_t) drun;
            const float eps = 1e-6f;
            std::memcpy(&st[ST_EPS], &eps, 4);
            const uint32_t gen = (uint32_t) U(0, 1000);   // (chain_accept wrote the round's generation)
            st[ST_P] = (uint32_t) p; st[ST_A] = (uint32_t) a; st[ST_ROUND] = (uint32_t) round; st[ST_GEN] = gen;
            std::fill(ids.as<int32_t>(), ids.as<int32_t>() + MAXT * BUD, -7);
            for (uint32_t i = 0; i < MAXT * RN; ++i) src.as<float>()[i] = (float) U(-1000, 1000);
            int32_t dv[MAXT];
            for (int j = 0; j < MAXT; ++j) { dv[j] = U(0, 5) == 0 ? INT32_MAX : U(0, 5) == 0 ? -3 : (int32_t) U(0, NV - 1); dout.as<int32_t>()[j] = dv[j]; }
            std::memset(ring.ptr, 0, 8 * 4 * RING_WORDS);
            std::vector<mtl::Dispatch> ds(4);
            struct { uint32_t bud, span; } ia{BUD, SPAN};
            ds[0].p = &pi; ds[0].args = {mtl::Arg::B(ctl), mtl::Arg::B(ids), mtl::Arg::V(ia)}; ds[0].grid[0] = (BUD + 255) / 256; ds[0].grid[1] = (uint32_t) ns; ds[0].tg[0] = 256;
            struct { uint32_t n; } ra{RN};
            ds[1].p = &pr; ds[1].args = {mtl::Arg::B(ctl), mtl::Arg::B(src), mtl::Arg::B(dst), mtl::Arg::V(ra)}; ds[1].grid[0] = (RN + 255) / 256; ds[1].tg[0] = 256;
            ds[2].p = &pn; ds[2].args = {mtl::Arg::B(ctl), mtl::Arg::B(dout), mtl::Arg::B(ring)}; ds[2].tg[0] = 32;
            struct { uint32_t bud, rows; } io{BUD, MAXT};
            ds[3].p = &pio; ds[3].args = {mtl::Arg::B(qids), mtl::Arg::V(io)}; ds[3].grid[0] = (BUD + 255) / 256; ds[3].grid[1] = MAXT; ds[3].tg[0] = 256;
            cx.run(ds);
            // mtp_encode: slot s (draft step s) lists the cells first .. c, c = p + a + s, first = max(0, c - 2050)
            bool ids_ok = true;
            for (int s = 0; s < MAXT; ++s) {
                const int64_t c = p + a + s, first = std::max<int64_t>(0, c - SPAN);
                for (uint32_t i = 0; i < BUD; ++i) {
                    const int32_t want = s < ns && first + i <= c ? (int32_t) (first + i) : -7;
                    if (ids.as<int32_t>()[s * BUD + i] != want) ids_ok = false;
                }
            }
            check(ids_ok, "chain_ids", k);
            check(std::memcmp(dst.ptr, src.as<float>() + (size_t) a * RN, 4 * RN) == 0, "chain_rowcopy", k);
            auto ok_id = [&](int32_t y) { return y >= 0 && (uint32_t) y < NV ? (uint32_t) y : 0u; };
            const uint64_t* rw = (const uint64_t*) ring.ptr + (size_t) (round & 3) * RING_WORDS;
            const uint64_t tag = strata_metal::ring_tag(round, gen);
            const int64_t pn_ = p + a + 1;
            bool dok = true;
            for (int j = 0; j < MAXT - 1; ++j) dok = dok && st[ST_D + j] == (j < drun ? ok_id(dv[j]) : 0u);
            check(dok, "chain_next: the drafts the next window's rows may take", k);
            check(st[ST_P] == (uint32_t) pn_ && st[ST_NEXTP] == (uint32_t) pn_ && st[ST_ROUND] == (uint32_t) (round + 1) && rw[RW_NEXTP] == (tag | (uint32_t) pn_),
                  "chain_next: position, round, ring", k);
            for (int T = 1; T <= MAXT; ++T) {
                const QsaArgs* q = (const QsaArgs*) (ctl.as<uint8_t>() + CS_QA + 256 * (T - 1));
                // the host's one formula (pos_slots.h, Window::pos_patch): POS_QSA / POS_SCORE's QsaArgs and POS_SCORE's grid, both
                // tables: rows T (qsa_score) and rows 1 (qsa_score_t; the T-row grid ran its one-row scoring T times over)
                const strata_metal::PosVal w = strata_metal::pos_slot_value(strata_metal::POS_SCORE, pn_, T, 1 << 21, eps, MAXT);
                check(std::memcmp(q, &w.a, sizeof w.a) == 0, "chain_next: QsaArgs = pos_slot_value(POS_QSA / POS_SCORE)", k * 10 + T);
                for (int tb = 0; tb < 2; ++tb) {
                    const uint32_t* gr = (const uint32_t*) (ctl.as<uint8_t>() + (tb == 1 ? CS_GRID1 : CS_GRID) + 16 * (T - 1));
                    check(gr[0] == w.grid0 && gr[1] == strata_metal::score_grid_rows(tb, T) && gr[2] == 1,
                          tb == 1 ? "chain_next: qsa_score_t's grid (one row)" : "chain_next: qsa_score's grid (T rows)", k * 10 + T);
                }
            }
            const QsaArgs* qm = (const QsaArgs*) (ctl.as<uint8_t>() + CS_QM);
            const strata_metal::PosVal wm = strata_metal::pos_slot_value(strata_metal::POS_MERGE, pn_, 1, 1 << 21, eps, MAXT);
            check(std::memcmp(qm, &wm.a, sizeof wm.a) == 0, "chain_next: merge QsaArgs = pos_slot_value", k);
            for (int r = 1; r < MAXT; ++r) {
                const QsaArgs* mc = (const QsaArgs*) (ctl.as<uint8_t>() + CS_MC + 256 * (r - 1));
                const strata_metal::PosVal w = strata_metal::pos_slot_value(strata_metal::POS_QSA, pn_, r, 1 << 21, eps, MAXT);
                check(std::memcmp(mc, &w.a, sizeof w.a) == 0, "chain_next: catch-up QsaArgs = pos_slot_value", k * 10 + r);
            }
            bool iota_ok = true;
            for (uint32_t t = 0; t < MAXT; ++t)
                for (uint32_t c = 0; c < BUD; ++c) iota_ok = iota_ok && qids.as<int32_t>()[t * BUD + c] == (int32_t) c;
            check(iota_ok, "chain_iota", k);
            std::fill(qids.as<int32_t>(), qids.as<int32_t>() + MAXT * BUD, 99);
            ++n;
        }
        std::printf("chain_ids / chain_rowcopy / chain_next / chain_iota: %d cases\n", n);
    }

    // ---------------------------------------------------------------------------------------------- chain_nan / nan_rows / chain_lpcopy
    {
        const uint32_t n = 5000;
        mtl::Buffer lm = cx.alloc(4 * 3 * n), cfg = cx.alloc(64), lp = cx.alloc(4 * 4 * n);
        mtl::Pipeline pn = cx.pipeline(lib, "chain_nan", {}), pr = cx.pipeline(lib, "nan_rows", {}), pl = cx.pipeline(lib, "chain_lpcopy", {});
        int nn = 0;
        for (int which = 0; which < 3; ++which)
            for (int row = -1; row < 3; ++row)
                for (int all = 0; all < 2; ++all) {
                    for (uint32_t i = 0; i < 3 * n; ++i) lm.as<float>()[i] = (float) i;
                    std::memset(ctl.ptr, 0, CS_BYTES);
                    const uint32_t round = (uint32_t) U(0, 100);
                    st[ST_ROUND] = round;
                    std::memset(lims.ptr, 0, 4 * 256);
                    GrLimDev* L = (GrLimDev*) (lims.as<uint8_t>() + (round & 3) * 256);
                    L->nan_row = row;
                    L->nan_all = (uint32_t) all;
                    cfg.as<int32_t>()[0] = row;
                    cfg.as<int32_t>()[1] = all;
                    mtl::Dispatch d;
                    struct { uint32_t n; } na{n};
                    if (which == 0) { d.p = &pn; d.args = {mtl::Arg::B(ctl), mtl::Arg::B(lims), mtl::Arg::B(lm), mtl::Arg::V(na)}; }
                    else if (which == 1) { d.p = &pr; d.args = {mtl::Arg::B(cfg), mtl::Arg::B(lm), mtl::Arg::V(na)}; }
                    else { d.p = &pl; d.args = {mtl::Arg::B(ctl), mtl::Arg::B(lm), mtl::Arg::B(lp), mtl::Arg::V(na)}; }
                    d.grid[0] = (n + 255) / 256;
                    d.tg[0] = 256;
                    cx.run({d});
                    bool ok = true;
                    if (which < 2) {
                        for (uint32_t i = 0; i < 3 * n; ++i) {
                            const bool want_nan = row >= 0 && i / n == (uint32_t) row && (all || i % n == 0);
                            ok = ok && (want_nan ? std::isnan(lm.as<float>()[i]) : lm.as<float>()[i] == (float) i);
                        }
                    } else {
                        ok = std::memcmp(lp.as<float>() + (size_t) (round & 3) * n, lm.ptr, 4 * n) == 0;
                    }
                    check(ok, which == 0 ? "chain_nan" : which == 1 ? "nan_rows" : "chain_lpcopy", row * 2 + all);
                    ++nn;
                }
        std::printf("chain_nan / nan_rows / chain_lpcopy: %d cases\n", nn);
    }

    // ---------------------------------------------------------------------------------------------- argmax#nf
    {
        const uint32_t V = NV, P = 120;
        mtl::Buffer lg = cx.alloc(4 * 3 * (size_t) V), pv = cx.alloc(4 * 3 * P), pi = cx.alloc(4 * 3 * P), o1 = cx.alloc(16), o2 = cx.alloc(16),
                    nfb = cx.alloc(4 * MAXT * 128 + 4 * MAXT);
        mtl::Constants c40;
        c40.b(40, true);
        mtl::Pipeline ap = cx.pipeline(lsm, "argmax_part", {}), af = cx.pipeline(lsm, "argmax_final", {}),
                      apn = cx.pipeline(lsm, "argmax_part", c40), afn = cx.pipeline(lsm, "argmax_final", c40);
        int n = 0;
        for (int k = 0; k < 60; ++k) {
            std::normal_distribution<float> nd(0.0f, 3.0f);
            for (size_t i = 0; i < 3 * (size_t) V; ++i) lg.as<float>()[i] = nd(rng);
            uint32_t want = 0;
            for (int t = 0; t < 3; ++t) {
                float* r = lg.as<float>() + (size_t) t * V;
                switch ((k + t) % 6) {
                    case 0: break;
                    case 1: r[U(0, V - 1)] = NAN; break;
                    case 2: r[U(0, V - 1)] = INFINITY; break;
                    case 3: r[U(0, V - 1)] = -INFINITY; break;
                    case 4: for (uint32_t i = 0; i < V; ++i) r[i] = NAN; break;
                    default: for (int j = 0; j < 7; ++j) r[U(0, V - 1)] = NAN; break;
                }
                for (uint32_t i = 0; i < V; ++i) {
                    uint32_t u;
                    std::memcpy(&u, &r[i], 4);
                    if ((u & 0x7f800000u) == 0x7f800000u) { want |= 1u << t; break; }
                }
            }
            struct { uint32_t n_vocab, parts; } a{V, P};
            mtl::Dispatch d1, d2, d3, d4;
            d1.p = &ap; d1.args = {mtl::Arg::B(lg), mtl::Arg::B(pv), mtl::Arg::B(pi), mtl::Arg::V(a)}; d1.grid[0] = P; d1.grid[1] = 3; d1.tg[0] = 256;
            d2.p = &af; d2.args = {mtl::Arg::B(pv), mtl::Arg::B(pi), mtl::Arg::B(o1), mtl::Arg::V(a)}; d2.grid[0] = 3; d2.tg[0] = 256;
            cx.run({d1, d2});
            d3.p = &apn; d3.args = {mtl::Arg::B(lg), mtl::Arg::B(pv), mtl::Arg::B(pi), mtl::Arg::V(a), mtl::Arg::B(nfb)}; d3.grid[0] = P; d3.grid[1] = 3; d3.tg[0] = 256;
            d4.p = &afn; d4.args = {mtl::Arg::B(pv), mtl::Arg::B(pi), mtl::Arg::B(o2), mtl::Arg::V(a), mtl::Arg::B(nfb), mtl::Arg::B(nfb, 4 * MAXT * 128)};
            d4.grid[0] = 3; d4.tg[0] = 256;
            cx.run({d3, d4});
            check(std::memcmp(o1.ptr, o2.ptr, 12) == 0, "argmax#nf: the argmax is the plain pipeline's", k);
            uint32_t got = 0;
            for (int t = 0; t < 3; ++t) got |= (nfb.as<uint32_t>()[MAXT * 128 + t] != 0 ? 1u : 0u) << t;
            check(got == want, "argmax#nf: the row flags are the host bit test's", k);
            for (int t = 0; t < 3; ++t)
                if ((k + t) % 6 == 4) check(o2.as<int32_t>()[t] == INT32_MAX, "argmax: an all-NaN row gives 0x7fffffff", k);
            ++n;
        }
        std::printf("argmax#nf: %d windows of 3 rows (one NaN, +-inf, all NaN, seven NaN)\n", n);
    }

    // ---------------------------------------------------------------------------------------------- encode_cb marks, pub_wait
    {
        mtl::Pipeline pio = cx.pipeline(lib, "chain_iota", {});
        mtl::Buffer a1 = cx.alloc(4 * 4096), a2 = cx.alloc(4 * 4096);
        int n = 0;
        for (int k = 0; k < 20; ++k) {
            std::fill(a1.as<int32_t>(), a1.as<int32_t>() + 4096, -1);
            std::fill(a2.as<int32_t>(), a2.as<int32_t>() + 4096, -1);
            struct { uint32_t bud, rows; } io{4096, 1};
            mtl::Dispatch d1, d2;
            d1.p = &pio; d1.args = {mtl::Arg::B(a1), mtl::Arg::V(io)}; d1.grid[0] = 16; d1.tg[0] = 256;
            d2 = d1; d2.args = {mtl::Arg::B(a2), mtl::Arg::V(io)};
            const uint64_t base = cx.pub_value(), ev = cx.chain_value() + 1;
            // d1, signal base + 1, wait for the host's ev, d2, signal base + 2
            void* cb = cx.encode_cb({d1, d2}, {{1, mtl::Context::CB_SIGNAL, base + 1}, {1, mtl::Context::CB_WAIT, ev}, {2, mtl::Context::CB_SIGNAL, base + 2}});
            cx.commit_cb(cb);
            const bool s1 = cx.pub_wait(base + 1, cb, 5.0);
            bool w1 = true;
            for (int i = 0; i < 4096; ++i) w1 = w1 && a1.as<int32_t>()[i] == i;
            // the buffer must still be held at the wait: d2 not run, base + 2 not signalled
            const auto t0 = std::chrono::steady_clock::now();
            while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < 2e-3) {}
            const bool held = cx.pub_value() == base + 1 && a2.as<int32_t>()[0] == -1;
            cx.chain_signal(ev);
            const bool s2 = cx.pub_wait(base + 2, cb, 5.0);
            bool w2 = true;
            for (int i = 0; i < 4096; ++i) w2 = w2 && a2.as<int32_t>()[i] == i;
            double gs = 0, ge = 0;
            const bool done = cx.cb_wait(cb, &gs, &ge);
            check(s1 && w1, "encode_cb: signal mark seen with its writes", k);
            check(held, "encode_cb: wait mark holds the buffer", k);
            check(s2 && w2 && done, "encode_cb: the rest after the host's signal", k);
            ++n;
        }
        // a buffer that never signals the value: pub_wait gives up once it has completed
        void* cb = cx.encode_cb({}, {});
        cx.commit_cb(cb);
        const bool never = cx.pub_wait(cx.pub_value() + 100, cb, 5.0);
        cx.cb_wait(cb, nullptr, nullptr);
        check(!never, "pub_wait: false for a completed buffer that did not signal", 0);
        std::printf("encode_cb marks / pub_wait: %d buffers\n", n + 1);
    }

    std::printf("chain parity: %s (%d failures)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}
