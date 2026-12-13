// metal/tests/pen_cnt_parity.cpp - the penalty count table of the sampled GPU-driven rounds (P2, D3; sample.metal SAMP_CNT,
// src/engine/msl/chain.metal pen_rows#cnt / pen_ring_update#cnt) against the history scan (the host path's samp_part):
//   sequences of rounds over a small vocabulary (2,048 ids: k = 32 = a part's width, so samp_part's candidate lists hold EVERY
//   penalised logit of the row) with many repeated tokens, h = 1, 2, 3, 5, 64, 256, 4096 and random, tails from empty / shorter than
//   h / long, windows T = 1..8: each round
//     * samp_part with the scanned rows (pen_rows) and samp_part#cnt with the table and the rows' differences (pen_rows#cnt): the
//       candidate values and ids bitwise equal (the count c is the same integer, so every float after it is the same)
//     * samp_pick over both: the same tokens
//     * after pen_ring_update#cnt: the table equals the host's count of the tail's last h tokens
//   about 10^5 rows in all.  Exit status 0 when everything matches.
#include "mtl_rt.h"
#include "strata/kernels/sampler.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
constexpr size_t CS_ST = 8192, CS_BYTES = 16384;   // (P1's gctl_: chain.metal CS_ST / CS_BYTES)
enum : int { ST_P = 0, ST_W = 2, ST_A = 10, ST_KEEP = 29, ST_NV = 39 };
constexpr size_t SA_NT = 128, SA_BYTES = 256;
constexpr int PEN_RING = 8192, PEN_H = 4096, MAXT = 8, PEN_DL = 8;
constexpr uint32_t V = 2048, PARTS = 64, K = 32;
struct PenArgs { uint32_t T, h, mask, cnt; };
struct SampArgs {
    uint32_t n_vocab, parts, k, hist_len, pen_n, min_keep, flags;
    float top_p, min_p, inv_t, rep, freq, pres;
    uint32_t seed_lo, seed_hi, ctr_lo, ctr_hi;
};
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
    mtl::Constants c42;
    c42.b(42, true);
    mtl::Pipeline prow = cx.pipeline(lib, "pen_rows", {}), pupd = cx.pipeline(lib, "pen_ring_update", {}),
                  pp = cx.pipeline(lsm, "samp_part", {}), ppc = cx.pipeline(lsm, "samp_part", c42), pk = cx.pipeline(lsm, "samp_pick", {});
    std::mt19937_64 rng(1729);
    auto U = [&](int64_t lo, int64_t hi) { return std::uniform_int_distribution<int64_t>(lo, hi)(rng); };
    mtl::Buffer ctl = cx.alloc(CS_BYTES), sa = cx.alloc(SA_BYTES), ring = cx.alloc(4 * PEN_RING), rows = cx.alloc(4 * (size_t) MAXT * PEN_H),
                dl = cx.alloc(4 * (size_t) MAXT * 2 * PEN_DL), cnt = cx.alloc(2 * (size_t) V), lg = cx.alloc(4 * (size_t) MAXT * V),
                bias = cx.alloc(4 * (size_t) V), cv1 = cx.alloc(4 * (size_t) MAXT * PARTS * K), ci1 = cx.alloc(4 * (size_t) MAXT * PARTS * K),
                cv2 = cx.alloc(4 * (size_t) MAXT * PARTS * K), ci2 = cx.alloc(4 * (size_t) MAXT * PARTS * K), o1 = cx.alloc(4 * MAXT),
                o2 = cx.alloc(4 * MAXT), nfp = cx.alloc(4 * MAXT * PARTS);
    uint32_t* st = (uint32_t*) (ctl.as<uint8_t>() + CS_ST);
    std::memset(ctl.ptr, 0, CS_BYTES);
    st[ST_NV] = V;
    std::fill(bias.as<float>(), bias.as<float>() + V, 0.0f);
    int64_t n_rows = 0, n_hit = 0;
    int n_seq = 0;
    const std::vector<int> hs = {1, 2, 3, 5, 64, 256, 4096, 64, 64, 256};
    for (int s = 0; s < 40; ++s) {
        const int h = s < (int) hs.size() ? hs[(size_t) s] : (int) U(1, PEN_H);
        // a small alphabet makes repeats (counts > 1) common
        const int64_t alpha = U(0, 1) ? 40 : V;
        auto tok = [&] { return (int32_t) U(0, alpha - 1); };
        std::vector<int32_t> tail((size_t) (s % 4 == 0 ? 0 : s % 4 == 1 ? U(0, h) : U(0, 9000)));
        for (auto& v : tail) v = tok();
        // gr_samp_begin: the ring, the length, the table of the last h tokens
        for (int64_t q = std::max<int64_t>(0, (int64_t) tail.size() - PEN_RING); q < (int64_t) tail.size(); ++q)
            ring.as<int32_t>()[q & (PEN_RING - 1)] = tail[(size_t) q];
        uint32_t n32 = (uint32_t) tail.size();
        std::memcpy(sa.as<uint8_t>() + SA_NT, &n32, 4);
        std::memset(cnt.ptr, 0, 2 * (size_t) V);
        for (int64_t q = std::max<int64_t>(0, (int64_t) tail.size() - h); q < (int64_t) tail.size(); ++q) ++cnt.as<uint16_t>()[tail[(size_t) q]];
        uint32_t p = 1000;
        const int rounds = 1000 + (int) U(0, 1000);
        for (int r = 0; r < rounds; ++r) {
            const int T = (int) U(1, MAXT), k = s * 10000 + r;
            st[ST_P] = p;
            for (int t = 0; t < MAXT; ++t) st[ST_W + t] = (uint32_t) tok();
            std::normal_distribution<float> nd(0.0f, 2.0f);
            for (size_t i = 0; i < (size_t) T * V; ++i) lg.as<float>()[i] = nd(rng);
            for (int t = 0; t < T; ++t)   // (a zero and some negative logits: repetition's two branches)
                for (int j = 0; j < 8; ++j) lg.as<float>()[(size_t) t * V + (size_t) U(0, alpha - 1)] = j == 0 ? 0.0f : -std::fabs(nd(rng));
            SampArgs a{};
            a.n_vocab = V; a.parts = PARTS; a.k = K; a.hist_len = (uint32_t) h; a.pen_n = (uint32_t) h; a.min_keep = 1; a.flags = 4u;
            a.top_p = 0.9f; a.min_p = 0.0f; a.inv_t = 1.0f / 0.8f;
            a.rep = (float) U(0, 1) ? 1.1f : 1.0f; a.freq = U(0, 1) ? 0.5f : 0.0f; a.pres = U(0, 1) ? 1.5f : 0.0f;
            a.seed_lo = (uint32_t) U(1, 1 << 30); a.ctr_lo = p;
            const PenArgs ps{0u, (uint32_t) h, (uint32_t) PEN_RING - 1u, 0u}, pc{0u, (uint32_t) h, (uint32_t) PEN_RING - 1u, 1u};
            mtl::Dispatch r1, r2, d1, d2, d3, d4;
            r1.p = &prow; r1.args = {mtl::Arg::B(ctl), mtl::Arg::B(sa), mtl::Arg::B(ring), mtl::Arg::B(rows), mtl::Arg::V(ps)};
            r1.grid[0] = (PEN_H + 255) / 256; r1.grid[1] = (uint32_t) T; r1.tg[0] = 256;
            r2.p = &prow; r2.args = {mtl::Arg::B(ctl), mtl::Arg::B(sa), mtl::Arg::B(ring), mtl::Arg::B(dl), mtl::Arg::V(pc)};
            r2.grid[0] = 1; r2.grid[1] = (uint32_t) T; r2.tg[0] = 256;
            d1.p = &pp; d1.args = {mtl::Arg::B(lg), mtl::Arg::B(bias), mtl::Arg::B(rows), mtl::Arg::B(cv1), mtl::Arg::B(ci1), mtl::Arg::V(a)};
            d1.grid[0] = PARTS; d1.grid[1] = (uint32_t) T; d1.tg[0] = 256;
            d2.p = &ppc; d2.args = {mtl::Arg::B(lg), mtl::Arg::B(bias), mtl::Arg::B(rows), mtl::Arg::B(cv2), mtl::Arg::B(ci2), mtl::Arg::V(a),
                                    mtl::Arg::B(nfp), mtl::Arg::B(cnt), mtl::Arg::B(dl)};
            d2.grid[0] = PARTS; d2.grid[1] = (uint32_t) T; d2.tg[0] = 256;
            d3.p = &pk; d3.args = {mtl::Arg::B(cv1), mtl::Arg::B(ci1), mtl::Arg::B(o1), mtl::Arg::V(a)}; d3.grid[0] = (uint32_t) T; d3.tg[0] = 256;
            d4.p = &pk; d4.args = {mtl::Arg::B(cv2), mtl::Arg::B(ci2), mtl::Arg::B(o2), mtl::Arg::V(a)}; d4.grid[0] = (uint32_t) T; d4.tg[0] = 256;
            cx.run({r1, r2, d1, d2, d3, d4});
            const size_t nc = (size_t) T * PARTS * K;
            check(std::memcmp(cv1.ptr, cv2.ptr, 4 * nc) == 0, "samp_part#cnt: the penalised values are the scan's", k);
            check(std::memcmp(ci1.ptr, ci2.ptr, 4 * nc) == 0, "samp_part#cnt: the candidates are the scan's", k);
            check(std::memcmp(o1.ptr, o2.ptr, 4 * (size_t) T) == 0, "samp_part#cnt: the tokens are the scan's", k);
            // how many rows had a penalised token at all (the test's reach)
            for (int t = 0; t < T; ++t)
                for (int j = 0; j < h; ++j)
                    if (rows.as<int32_t>()[(size_t) t * h + j] >= 0) { ++n_hit; break; }
            n_rows += T;
            // the commit (behind the go): W[0..keep) into the tail, the table; keep = a + 1, or 0 for a dropped round
            const int aa = (int) U(0, T - 1), keep = U(0, 15) == 0 ? 0 : aa + 1;
            st[ST_A] = (uint32_t) aa;
            st[ST_KEEP] = (uint32_t) keep;
            mtl::Dispatch u;
            u.p = &pupd; u.args = {mtl::Arg::B(ctl), mtl::Arg::B(sa), mtl::Arg::B(ring), mtl::Arg::B(cnt), mtl::Arg::V(pc)}; u.tg[0] = 32;
            cx.run({u});
            for (int i = 0; i < keep; ++i) tail.push_back((int32_t) st[ST_W + i]);
            p += (uint32_t) keep;
            if (r % 50 == 0 || r + 1 == rounds) {
                std::vector<uint16_t> w(V, 0);
                for (int64_t q = std::max<int64_t>(0, (int64_t) tail.size() - h); q < (int64_t) tail.size(); ++q) ++w[(size_t) tail[(size_t) q]];
                check(std::memcmp(w.data(), cnt.ptr, 2 * (size_t) V) == 0, "pen_ring_update#cnt: the table counts the tail's last h tokens", k);
            }
        }
        ++n_seq;
    }
    std::printf("pen_cnt: %d sequences, %lld rows (%lld with a penalty history), table vs scan\n", n_seq, (long long) n_rows, (long long) n_hit);
    if (fails) { std::printf("pen_cnt_parity: %d FAILED\n", fails); return 1; }
    std::printf("pen_cnt_parity: PASS\n");
    return 0;
}
