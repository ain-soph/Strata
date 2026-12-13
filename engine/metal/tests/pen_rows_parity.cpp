// metal/tests/pen_rows_parity.cpp - a sampled GPU-driven round's penalty rows (P2; src/engine/msl/chain.metal pen_rows /
// pen_ring_update) against the host's rule, strata::kernels::penalty_rows (include/strata/kernels/sampler.hpp, the function itself):
//   1. single rounds: the tail ring set up as window.cpp gr_samp_begin does (the tail's last PEN_RING tokens), random tails of 0 ..
//      300,000 tokens (avail < h included), h = 1, 2, 64, 256, 4096 and random, windows T = 1..8; every row bitwise penalty_rows', and
//      the round's Philox counter (SampArgs ctr) = its first cell
//   2. sequences: a request's rounds one after another - pen_rows, a random accepted count a, pen_ring_update appending the kept rows
//      W[0..keep) (keep = a + 1, or 0 for a round the host dropped) as generate.cpp's consumed.push_back does - past the ring's wrap (8,192 slots), from tails that start mid-session (pen_from /
//      the reply-only window: the tail is consumed[pen_gen0 ..]); every round's rows against penalty_rows over the host's consumed
// Exit status 0 when everything matches.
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
// chain.metal / window.cpp layout
constexpr size_t CS_ST = 8192, CS_BYTES = 16384;   // (P1's gctl_: chain.metal CS_ST / CS_BYTES)
enum : int { ST_P = 0, ST_W = 2, ST_A = 10, ST_KEEP = 29, ST_NV = 39 };
constexpr size_t SA_CTR = 60, SA_NT = 128, SA_BYTES = 256;
constexpr int PEN_RING = 8192, PEN_H = 4096, MAXT = 8;
struct PenArgs { uint32_t T, h, mask, cnt; };
constexpr uint32_t NV = 248320;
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
    mtl::Pipeline prow = cx.pipeline(lib, "pen_rows", {}), pupd = cx.pipeline(lib, "pen_ring_update", {});
    std::mt19937_64 rng(4590);
    auto U = [&](int64_t lo, int64_t hi) { return std::uniform_int_distribution<int64_t>(lo, hi)(rng); };
    mtl::Buffer ctl = cx.alloc(CS_BYTES), sa = cx.alloc(SA_BYTES), ring = cx.alloc(4 * PEN_RING), rows = cx.alloc(4 * (size_t) MAXT * PEN_H),
                cnt = cx.alloc(2 * (size_t) NV);
    uint32_t* st = (uint32_t*) (ctl.as<uint8_t>() + CS_ST);
    std::vector<int32_t> want((size_t) MAXT * PEN_H);
    auto pick_h = [&]() -> int {
        switch (U(0, 5)) {
            case 0: return 1;
            case 1: return 2;
            case 2: return 64;
            case 3: return 256;
            case 4: return PEN_H;
            default: return (int) U(1, PEN_H);
        }
    };
    auto set_ring = [&](const std::vector<int32_t>& tail) {
        const int64_t n = (int64_t) tail.size();
        for (int64_t q = std::max<int64_t>(0, n - PEN_RING); q < n; ++q) ring.as<int32_t>()[q & (PEN_RING - 1)] = tail[(size_t) q];
        const uint32_t n32 = (uint32_t) n;
        std::memcpy(sa.as<uint8_t>() + SA_NT, &n32, 4);
    };
    // one round's rows on the GPU against penalty_rows(tail, W, T, h)
    auto round_rows = [&](const std::vector<int32_t>& tail, const int32_t* W, int T, int h, uint32_t p, int k) {
        st[ST_P] = p;
        for (int t = 0; t < MAXT; ++t) st[ST_W + t] = (uint32_t) W[t];
        std::fill(rows.as<int32_t>(), rows.as<int32_t>() + (size_t) MAXT * PEN_H, 0x5A5A5A5A);
        std::memset(sa.ptr, 0xEE, SA_CTR + 8);   // (the counter: pen_rows writes it)
        const PenArgs pa{0u, (uint32_t) h, (uint32_t) PEN_RING - 1u, 0u};
        mtl::Dispatch d;
        d.p = &prow;
        d.args = {mtl::Arg::B(ctl), mtl::Arg::B(sa), mtl::Arg::B(ring), mtl::Arg::B(rows), mtl::Arg::V(pa)};
        d.grid[0] = (PEN_H + 255) / 256; d.grid[1] = (uint32_t) T; d.tg[0] = 256;
        cx.run({d});
        strata::kernels::penalty_rows(tail.data(), (int64_t) tail.size(), W, T, h, want.data());
        check(std::memcmp(rows.ptr, want.data(), 4 * (size_t) T * (size_t) h) == 0, "pen_rows: the rows are penalty_rows'", k);
        uint32_t c[2];
        std::memcpy(c, sa.as<uint8_t>() + SA_CTR, 8);
        check(c[0] == p && c[1] == 0u, "pen_rows: the counter is the round's first cell", k);
    };

    // ---------------------------------------------------------------------------------------------- 1. single rounds
    int n1 = 0, n_short = 0;
    std::memset(ctl.ptr, 0, CS_BYTES);
    st[ST_NV] = NV;
    for (int k = 0; k < 4000; ++k) {
        const int h = pick_h(), T = (int) U(1, MAXT);
        int64_t n;
        switch (U(0, 4)) {
            case 0: n = 0; break;
            case 1: n = U(0, h); break;
            case 2: n = U(h, 3 * (int64_t) h); break;
            case 3: n = U(PEN_RING - 8, PEN_RING + 8); break;
            default: n = U(0, 300000); break;
        }
        if ((int64_t) h > n + T) ++n_short;
        std::vector<int32_t> tail((size_t) n);
        for (auto& v : tail) v = (int32_t) U(0, NV - 1);
        set_ring(tail);
        int32_t W[MAXT];
        for (auto& w : W) w = (int32_t) U(0, NV - 1);
        round_rows(tail, W, T, h, (uint32_t) U(0, 1 << 22), k);
        ++n1;
    }
    std::printf("pen_rows, single rounds: %d (%d with fewer tokens than h)\n", n1, n_short);

    // ---------------------------------------------------------------------------------------------- 2. sequences
    int n2 = 0, n_seq = 0;
    for (int s = 0; s < 24; ++s) {
        const int h = s < 6 ? std::vector<int>{1, 2, 64, 256, 4096, 3}[(size_t) s] : pick_h();
        // the session: a prompt, then the reply; the tail starts at pen_gen0 (the reply, or an earlier reply: pen_from)
        std::vector<int32_t> consumed((size_t) U(1, 20000));
        for (auto& v : consumed) v = (int32_t) U(0, NV - 1);
        const size_t pen_gen0 = (size_t) U(0, (int64_t) consumed.size());
        std::vector<int32_t> tail(consumed.begin() + (std::ptrdiff_t) pen_gen0, consumed.end());
        set_ring(tail);
        uint32_t p = (uint32_t) consumed.size();
        const int rounds = s < 6 ? 5000 : 1500;
        for (int r = 0; r < rounds; ++r) {
            const int T = (int) U(1, MAXT);
            // repeated ids now and then (the penalties' point), else any
            int32_t W[MAXT];
            for (int t = 0; t < MAXT; ++t) W[t] = U(0, 3) == 0 && !tail.empty() ? tail[(size_t) U(0, (int64_t) tail.size() - 1)] : (int32_t) U(0, NV - 1);
            round_rows(tail, W, T, h, p, s * 10000 + r);
            const int a = (int) U(0, T - 1);
            const int keep = U(0, 15) == 0 ? 0 : a + 1;   // (now and then a dropped round: nothing joins the tail)
            st[ST_A] = (uint32_t) a;
            st[ST_KEEP] = (uint32_t) keep;
            const PenArgs pa{0u, (uint32_t) h, (uint32_t) PEN_RING - 1u, 0u};
            mtl::Dispatch d;
            d.p = &pupd;
            d.args = {mtl::Arg::B(ctl), mtl::Arg::B(sa), mtl::Arg::B(ring), mtl::Arg::B(cnt), mtl::Arg::V(pa)};
            d.tg[0] = 32;
            cx.run({d});
            for (int i = 0; i < keep; ++i) tail.push_back(W[i]);   // (generate.cpp: consumed.push_back(W[i]))
            p += (uint32_t) keep;
            uint32_t n_gpu;
            std::memcpy(&n_gpu, sa.as<uint8_t>() + SA_NT, 4);
            check(n_gpu == (uint32_t) tail.size(), "pen_ring_update: the tail's length", s * 10000 + r);
            ++n2;
        }
        ++n_seq;
    }
    std::printf("pen_rows + pen_ring_update, sequences: %d of %d rounds\n", n_seq, n2);
    if (fails) { std::printf("pen_rows_parity: %d FAILED\n", fails); return 1; }
    std::printf("pen_rows_parity: PASS\n");
    return 0;
}
