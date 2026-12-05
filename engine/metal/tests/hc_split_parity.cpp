// metal/tests/hc_split_parity.cpp - K11: the prompt chain's HC down GEMM (M rows x (hc_lr + hc) columns, K = hc * n_embd) as
// one tile row (gemm_f16 TMxTN, the last tile 94% padding) against the split form (the hc_lr columns in full tiles + the hc inject
// columns in a narrow gemm_f16_n0 tile): every output bitwise, and the GPU time of both (the build's geometry, engine/geo.h).
//
//   hc_split_parity [--M rows] [--tile TM_TN_SG] [--inj TM_TN_SG] [--bench]
#include "mtl_rt.h"
#include "engine/geo.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {
struct GemmArgs { int M, N, K, pad; };
constexpr int N = strata_metal::geo::N, HC = strata_metal::geo::HC, LR = strata_metal::geo::LR;
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
uint16_t to_half(float f) { _Float16 h = (_Float16) f; uint16_t u; std::memcpy(&u, &h, 2); return u; }
}  // namespace

int main(int argc, char** argv) {
    int M = 2048;
    bool bench = false;
    std::string tile = "16_64_2", inj = "16_16_1";
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--M" && i + 1 < argc) M = std::atoi(argv[++i]);
        else if (a == "--tile" && i + 1 < argc) tile = argv[++i];
        else if (a == "--inj" && i + 1 < argc) inj = argv[++i];
        else if (a == "--bench") bench = true;
    }
    const int Nn = LR + HC, K = HC * N;
    int tm, tn, sg, rm, rn, rs;
    std::sscanf(tile.c_str(), "%d_%d_%d", &tm, &tn, &sg);
    std::sscanf(inj.c_str(), "%d_%d_%d", &rm, &rn, &rs);
    if (LR % tn) { std::printf("hc_lr %d is not a multiple of the tile width %d\n", LR, tn); return 2; }
    mtl::Context cx;
    const int lib = cx.compile({"quant.metal", "units.metal", "mma.metal", "dense_mm.metal"});
    std::printf("device %s, M %d, N %d (hc_lr %d + hc %d), K %d, tile %s, inject tile %s\n", cx.device_name().c_str(), M, Nn, LR, HC,
                K, tile.c_str(), inj.c_str());
    mtl::Buffer A = cx.alloc(2 * (size_t) M * K), B = cx.alloc(2 * (size_t) Nn * K), Y0 = cx.alloc(4 * (size_t) M * Nn),
                Y1 = cx.alloc(4 * (size_t) M * Nn);
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < (size_t) M * K; ++i) A.as<uint16_t>()[i] = to_half(nd(rng));
    for (size_t i = 0; i < (size_t) Nn * K; ++i) B.as<uint16_t>()[i] = to_half(0.02f * nd(rng));
    std::memset(Y0.ptr, 0xFF, Y0.bytes);
    std::memset(Y1.ptr, 0x7F, Y1.bytes);
    mtl::Pipeline pg = cx.pipeline(lib, "gemm_f16_" + tile), pi = cx.pipeline(lib, "gemm_f16_n0_" + inj);
    auto one = [&](const mtl::Buffer& Y) {
        GemmArgs g{M, Nn, K, 0};
        mtl::Dispatch d; d.p = &pg; d.args = {mtl::Arg::B(A), mtl::Arg::B(B), mtl::Arg::B(Y), mtl::Arg::V(g)};
        d.grid[0] = (Nn + tn - 1) / tn; d.grid[1] = (M + tm - 1) / tm; d.tg[0] = 32 * sg;
        return std::vector<mtl::Dispatch>{d};
    };
    auto split = [&](const mtl::Buffer& Y) {
        GemmArgs g{M, Nn, K, 0}, gi{M, Nn, K, LR};
        mtl::Dispatch d; d.p = &pg; d.args = {mtl::Arg::B(A), mtl::Arg::B(B), mtl::Arg::B(Y), mtl::Arg::V(g)};
        d.grid[0] = LR / tn; d.grid[1] = (M + tm - 1) / tm; d.tg[0] = 32 * sg;
        mtl::Dispatch e; e.p = &pi; e.args = {mtl::Arg::B(A), mtl::Arg::B(B), mtl::Arg::B(Y), mtl::Arg::V(gi)};
        e.grid[0] = (HC + rn - 1) / rn; e.grid[1] = (M + rm - 1) / rm; e.tg[0] = 32 * rs; e.barrier = false;
        return std::vector<mtl::Dispatch>{d, e};
    };
    cx.run_graph(one(Y0));
    cx.run_graph(split(Y1));
    size_t diff = 0, nan = 0;
    for (size_t i = 0; i < (size_t) M * Nn; ++i) {
        const float a = Y0.as<float>()[i], b = Y1.as<float>()[i];
        if (std::memcmp(&a, &b, 4) != 0) ++diff;
        if (!std::isfinite(a)) ++nan;
    }
    const bool ok = diff == 0 && nan == 0;
    std::printf("parity: %zu of %zu outputs differ, %zu non-finite  %s\n", diff, (size_t) M * Nn, nan, ok ? "PASS (bitwise)" : "FAIL");
    if (bench) {
        for (int pass = 0; pass < 2; ++pass)
            for (int which = 0; which < 2; ++which) {
                std::vector<mtl::Dispatch> ds;
                for (int r = 0; r < 20; ++r) for (auto& d : (which ? split(Y1) : one(Y0))) ds.push_back(d);
                std::vector<double> t;
                for (int i = 0; i < 9; ++i) t.push_back(cx.run_graph(ds) / 20);
                if (pass == 1)
                    std::printf("bench %-6s %8.1f us\n", which ? "split" : "one", median(t) * 1e6);
            }
    }
    return ok ? 0 : 1;
}
