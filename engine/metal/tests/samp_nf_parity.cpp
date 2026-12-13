// metal/tests/samp_nf_parity.cpp - the sampler's #879 row flags for the GPU-driven decode rounds (P2; sample.metal SAMP_NF):
//   samp_part#nf + samp_pick#nf against the plain samp_part + samp_pick (what sample_run dispatches) and the host's bit test
//   (Verifier's metal_scan_rows: a RAW logit whose exponent is all ones - NaN, +inf, -inf - marks its row):
//   * the picked tokens are the plain pipeline's, bit for bit (greedy and sampled, with and without bias and penalties)
//   * the row flags are the host bit test's over the raw logits: one NaN / +inf / -inf anywhere (part boundaries included), a whole
//     row of NaN, seven NaN; a finite logit that the bias pushes to -inf (a ban) is NOT a non-finite row, nor is a -inf bias alone
// 248,320 logits a row (the live vocabulary), windows of 1..8 rows.  Exit status 0 when everything matches.
#include "mtl_rt.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {
constexpr uint32_t V = 248320, PARTS = 64, MAXT = 8;
struct SampArgs {
    uint32_t n_vocab, parts, k, hist_len, pen_n, min_keep, flags;
    float top_p, min_p, inv_t, rep, freq, pres;
    uint32_t seed_lo, seed_hi, ctr_lo, ctr_hi;
};
int fails = 0;
void check(bool ok, const char* what, int k) {
    if (!ok && ++fails <= 30) std::printf("  FAIL %s (case %d)\n", what, k);
}
}  // namespace

int main() {
    mtl::Context cx;
    std::printf("device %s\n", cx.device_name().c_str());
    const int lsm = cx.compile({"sample.metal"}, "#define NO_GGML_COMMON 1\n");
    mtl::Constants c41;
    c41.b(41, true);
    mtl::Pipeline pp = cx.pipeline(lsm, "samp_part", {}), pk = cx.pipeline(lsm, "samp_pick", {}),
                  ppn = cx.pipeline(lsm, "samp_part", c41), pkn = cx.pipeline(lsm, "samp_pick", c41);
    std::mt19937_64 rng(4129);
    auto U = [&](int64_t lo, int64_t hi) { return std::uniform_int_distribution<int64_t>(lo, hi)(rng); };
    const uint32_t HL = 64;
    mtl::Buffer lg = cx.alloc(4 * (size_t) MAXT * V), bias = cx.alloc(4 * (size_t) V), hist = cx.alloc(4 * MAXT * HL),
                cv = cx.alloc(4 * (size_t) MAXT * PARTS * 64), ci = cx.alloc(4 * (size_t) MAXT * PARTS * 64),
                o1 = cx.alloc(4 * MAXT), o2 = cx.alloc(4 * MAXT), nfb = cx.alloc(4 * MAXT * PARTS + 4 * MAXT);
    const uint32_t per = (V + PARTS - 1) / PARTS;
    int n_rows = 0, n_flag = 0, n_ban = 0;
    for (int k = 0; k < 240; ++k) {
        const int T = (int) U(1, MAXT);
        std::normal_distribution<float> nd(0.0f, 3.0f);
        for (size_t i = 0; i < (size_t) T * V; ++i) lg.as<float>()[i] = nd(rng);
        const bool use_bias = k % 3 != 0, pen = k % 4 == 1;
        std::fill(bias.as<float>(), bias.as<float>() + V, 0.0f);
        if (use_bias)
            for (int j = 0; j < 200; ++j) bias.as<float>()[U(0, V - 1)] = (float) U(-5, 5);
        for (uint32_t i = 0; i < (uint32_t) T * HL; ++i) hist.as<int32_t>()[i] = U(0, 3) == 0 ? -1 : (int32_t) U(0, V - 1);
        uint32_t want = 0;
        for (int t = 0; t < T; ++t) {
            float* r = lg.as<float>() + (size_t) t * V;
            // a part's first / last value, or anywhere
            auto pos = [&] { const int64_t c = U(0, 3); const uint32_t part = (uint32_t) U(0, PARTS - 1);
                             return c == 0 ? std::min(V - 1, part * per) : c == 1 ? std::min(V - 1, part * per + per - 1) : (uint32_t) U(0, V - 1); };
            switch ((k + t) % 9) {
                case 0: case 1: break;
                case 2: r[pos()] = NAN; break;
                case 3: r[pos()] = INFINITY; break;
                case 4: r[pos()] = -INFINITY; break;
                case 5: for (uint32_t i = 0; i < V; ++i) r[i] = NAN; break;
                case 6: for (int j = 0; j < 7; ++j) r[pos()] = NAN; break;
                case 7: {   // a ban: a finite logit biased to -inf (the row stays finite)
                    if (use_bias) {
                        const uint32_t v = pos();
                        bias.as<float>()[v] = -INFINITY;
                        ++n_ban;
                    }
                    break;
                }
                default: r[pos()] = -INFINITY; r[pos()] = INFINITY; break;
            }
            for (uint32_t i = 0; i < V; ++i) {
                uint32_t u;
                std::memcpy(&u, &r[i], 4);
                if ((u & 0x7f800000u) == 0x7f800000u) { want |= 1u << t; break; }
            }
        }
        SampArgs a{};
        a.n_vocab = V; a.parts = PARTS;
        const bool greedy = k % 5 == 0;
        a.k = greedy ? 1u : (uint32_t) (k % 7 == 0 ? 64 : 20);
        a.hist_len = pen ? HL : 0u; a.pen_n = pen ? HL : 0u; a.min_keep = 1;
        a.flags = (greedy ? 2u : 0u) | (use_bias ? 1u : 0u) | (pen ? 4u : 0u);
        a.top_p = k % 2 ? 0.95f : 0.8f; a.min_p = k % 6 == 0 ? 0.1f : 0.0f; a.inv_t = greedy ? 1.0f : 1.0f / (k % 2 ? 1.0f : 0.7f);
        a.rep = 1.1f; a.freq = 0.5f; a.pres = 1.5f;
        a.seed_lo = (uint32_t) U(0, UINT32_MAX); a.seed_hi = 0; a.ctr_lo = (uint32_t) U(0, 1 << 20); a.ctr_hi = 0;
        mtl::Dispatch d1, d2, d3, d4;
        d1.p = &pp; d1.args = {mtl::Arg::B(lg), mtl::Arg::B(bias), mtl::Arg::B(hist), mtl::Arg::B(cv), mtl::Arg::B(ci), mtl::Arg::V(a)};
        d1.grid[0] = PARTS; d1.grid[1] = (uint32_t) T; d1.tg[0] = 256;
        d2.p = &pk; d2.args = {mtl::Arg::B(cv), mtl::Arg::B(ci), mtl::Arg::B(o1), mtl::Arg::V(a)}; d2.grid[0] = (uint32_t) T; d2.tg[0] = 256;
        cx.run({d1, d2});
        std::fill(nfb.as<uint32_t>(), nfb.as<uint32_t>() + MAXT * PARTS + MAXT, 0xDEADu);
        d3 = d1; d3.p = &ppn; d3.args.push_back(mtl::Arg::B(nfb));
        d4.p = &pkn; d4.args = {mtl::Arg::B(cv), mtl::Arg::B(ci), mtl::Arg::B(o2), mtl::Arg::V(a), mtl::Arg::B(nfb), mtl::Arg::B(nfb, 4 * MAXT * PARTS)};
        d4.grid[0] = (uint32_t) T; d4.tg[0] = 256;
        cx.run({d3, d4});
        check(std::memcmp(o1.ptr, o2.ptr, 4 * (size_t) T) == 0, "samp#nf: the tokens are the plain sampler's", k);
        uint32_t got = 0;
        for (int t = 0; t < T; ++t) {
            const uint32_t f = nfb.as<uint32_t>()[MAXT * PARTS + t];
            check(f == 0u || f == 1u, "samp#nf: a row flag is 0 or 1", k);
            got |= (f != 0 ? 1u : 0u) << t;
        }
        check(got == want, "samp#nf: the row flags are the host bit test's on the raw logits", k);
        n_rows += T;
        n_flag += __builtin_popcount(want);
    }
    std::printf("samp_part#nf / samp_pick#nf: %d rows (%d non-finite, %d bans to -inf by the bias)\n", n_rows, n_flag, n_ban);
    if (fails) { std::printf("samp_nf_parity: %d FAILED\n", fails); return 1; }
    std::printf("samp_nf_parity: PASS\n");
    return 0;
}
