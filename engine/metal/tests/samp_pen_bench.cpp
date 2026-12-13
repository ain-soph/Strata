// metal/tests/samp_pen_bench.cpp - D3 (chain-ext PLAN §4): the GPU time of a sampled round's head with the penalty history scanned
// (samp_part, the host path's) against the count table (pen_rows#cnt + samp_part#cnt), on the live vocabulary (248,320), T = 1..3
// rows, h = 0 (no penalties), 64 (the instruct card's presence penalty), 256, 1024, 4096; plus pen_rows (the scan's rows) alone.
// Median of 60 runs after 20 warm-up runs, each run one command buffer (Context::run_graph's GPU time).  Speed numbers: run it
// with an exclusive gpu-lock share.  Prints one line per (T, h).
#include "mtl_rt.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
constexpr size_t CS_ST = 8192, CS_BYTES = 16384;   // (P1's gctl_: chain.metal CS_ST / CS_BYTES)
enum : int { ST_P = 0, ST_W = 2, ST_NV = 39 };
constexpr size_t SA_NT = 128, SA_BYTES = 256;
constexpr int PEN_RING = 8192, PEN_H = 4096, MAXT = 8, PEN_DL = 8;
constexpr uint32_t V = 248320, PARTS = 64;
struct PenArgs { uint32_t T, h, mask, cnt; };
struct SampArgs {
    uint32_t n_vocab, parts, k, hist_len, pen_n, min_keep, flags;
    float top_p, min_p, inv_t, rep, freq, pres;
    uint32_t seed_lo, seed_hi, ctr_lo, ctr_hi;
};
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
    mtl::Constants c41, c4142;
    c41.b(41, true);
    c4142.b(41, true).b(42, true);
    mtl::Pipeline prow = cx.pipeline(lib, "pen_rows", {}), pp = cx.pipeline(lsm, "samp_part", c41), ppc = cx.pipeline(lsm, "samp_part", c4142),
                  pk = cx.pipeline(lsm, "samp_pick", c41);
    std::mt19937_64 rng(7);
    mtl::Buffer ctl = cx.alloc(CS_BYTES), sa = cx.alloc(SA_BYTES), ring = cx.alloc(4 * PEN_RING), rows = cx.alloc(4 * (size_t) MAXT * PEN_H),
                dl = cx.alloc(4 * (size_t) MAXT * 2 * PEN_DL), cnt = cx.alloc(2 * (size_t) V), lg = cx.alloc(4 * (size_t) MAXT * V),
                bias = cx.alloc(4 * (size_t) V), cv = cx.alloc(4 * (size_t) MAXT * PARTS * 64), ci = cx.alloc(4 * (size_t) MAXT * PARTS * 64),
                o = cx.alloc(4 * MAXT), nfp = cx.alloc(4 * MAXT * PARTS + 4 * MAXT);
    uint32_t* st = (uint32_t*) (ctl.as<uint8_t>() + CS_ST);
    std::memset(ctl.ptr, 0, CS_BYTES);
    st[ST_NV] = V;
    std::normal_distribution<float> nd(0.0f, 3.0f);
    for (size_t i = 0; i < (size_t) MAXT * V; ++i) lg.as<float>()[i] = nd(rng);
    std::fill(bias.as<float>(), bias.as<float>() + V, 0.0f);
    for (int i = 0; i < PEN_RING; ++i) ring.as<int32_t>()[i] = (int32_t) (rng() % V);
    const uint32_t n_tail = 20000;
    std::memcpy(sa.as<uint8_t>() + SA_NT, &n_tail, 4);
    std::memset(cnt.ptr, 0, 2 * (size_t) V);
    for (int t = 0; t < 3; ++t) st[ST_W + t] = (uint32_t) (rng() % V);
    auto med = [&](const std::vector<mtl::Dispatch>& ds) {
        for (int i = 0; i < 20; ++i) cx.run_graph(ds);
        std::vector<double> v;
        for (int i = 0; i < 60; ++i) v.push_back(1000.0 * cx.run_graph(ds));
        std::sort(v.begin(), v.end());
        return v[v.size() / 2];
    };
    std::printf("T     h  scan: pen_rows + samp_part + samp_pick (ms)   table: pen_rows#cnt + samp_part#cnt + samp_pick (ms)   pen_rows alone\n");
    for (int T = 1; T <= 3; ++T)
        for (int h : {0, 64, 256, 1024, 4096}) {
            SampArgs a{};
            a.n_vocab = V; a.parts = PARTS; a.k = 20; a.hist_len = (uint32_t) h; a.pen_n = (uint32_t) h; a.min_keep = 1;
            a.flags = h > 0 ? 4u : 0u;
            a.top_p = 0.8f; a.min_p = 0.0f; a.inv_t = 1.0f / 0.7f; a.rep = 1.0f; a.freq = 0.0f; a.pres = 1.5f; a.seed_lo = 9;
            const PenArgs ps{0u, (uint32_t) h, (uint32_t) PEN_RING - 1u, 0u}, pc{0u, (uint32_t) h, (uint32_t) PEN_RING - 1u, 1u};
            mtl::Dispatch r1, r2, d1, d2, d3;
            r1.p = &prow; r1.args = {mtl::Arg::B(ctl), mtl::Arg::B(sa), mtl::Arg::B(ring), mtl::Arg::B(rows), mtl::Arg::V(ps)};
            r1.grid[0] = h > 0 ? (PEN_H + 255) / 256 : 1; r1.grid[1] = h > 0 ? (uint32_t) T : 1u; r1.tg[0] = 256;
            r2 = r1; r2.args = {mtl::Arg::B(ctl), mtl::Arg::B(sa), mtl::Arg::B(ring), mtl::Arg::B(dl), mtl::Arg::V(pc)}; r2.grid[0] = 1;
            d1.p = &pp; d1.args = {mtl::Arg::B(lg), mtl::Arg::B(bias), mtl::Arg::B(rows), mtl::Arg::B(cv), mtl::Arg::B(ci), mtl::Arg::V(a), mtl::Arg::B(nfp)};
            d1.grid[0] = PARTS; d1.grid[1] = (uint32_t) T; d1.tg[0] = 256;
            d2 = d1; d2.p = &ppc; d2.args.push_back(mtl::Arg::B(cnt)); d2.args.push_back(mtl::Arg::B(dl));
            d3.p = &pk; d3.args = {mtl::Arg::B(cv), mtl::Arg::B(ci), mtl::Arg::B(o), mtl::Arg::V(a), mtl::Arg::B(nfp), mtl::Arg::B(nfp, 4 * MAXT * PARTS)};
            d3.grid[0] = (uint32_t) T; d3.tg[0] = 256;
            const double ts = med({r1, d1, d3}), tc = h > 0 ? med({r2, d2, d3}) : ts, tr = med({r1});
            std::printf("%d %5d  %8.4f   %8.4f   %8.4f\n", T, h, ts, tc, tr);
        }
    return 0;
}
