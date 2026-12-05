// metal/tests/hc_fold_parity.cpp - K5: the hyper-connection read without its norm dispatch, against the engine's read
// (producer, gr_norm2, gr_down, gr_up), bit for bit on everything the window reads afterwards: bo, R, lo, the new inject and the
// prepared activation (all four planes and the per-16 sums), for 1..8 tokens, many random draws (the last-arrival paths).
//   a  the producer applies bo to R and its last threadgroup forms xn (hcf.metal): gemvh_* (the mixer's output GEMV) and
//      moe_combine_hcf (the MoE combine, against moe_combine_sh2)
//   b  gr_downn (the RMS recomputed in every threadgroup, xn in registers) + gr_upn (xn again, R' written)
// The build's geometry (engine/geo.h); Q8_0 down / up and F32 inject rows (Unsloth's files) or Q8_0 inject (--inj q8).
//
//   hc_fold_parity [--ntok N] [--iters I] [--tile L,R,S,K] [--inj q8|f32] [--bench]
#include "mtl_rt.h"
#include "ref_quant.h"
#include "engine/geo.h"
#include "engine/msl_libs.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int N = strata_metal::geo::N, HC = strata_metal::geo::HC, LR = strata_metal::geo::LR, TOPK = strata_metal::geo::TOPK, MAXT = 8;
constexpr int NIN = HC * N, KOUT = 2 * N;   // the mixer output GEMV: K = 2 hidden (Qwen4 4096; Flash-Next's is 6144, the shape is not what is tested)
constexpr int P_MAXE = 128, P_GEXP = 16, P_GSTART = P_GEXP + P_MAXE, P_ETOK = P_GSTART + P_MAXE + 4, P_EW = P_ETOK + P_MAXE,
              P_TOKENT = P_EW + P_MAXE, P_INTS = P_TOKENT + P_MAXE;
struct GrArgs { uint32_t n_embd, hc, hc_lr, n_tok, apply; float eps; };
struct GemvArgs { uint32_t n_in, n_out, n_tok, row_bytes, x_stride, y_stride; };
struct GlueArgs { uint32_t n, n_tok, n_embd, topk; };
struct HcfArgs { uint32_t n_embd, hc; float eps; uint32_t pad; };
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
}  // namespace

int main(int argc, char** argv) {
    std::vector<int> ntoks = {1, 2, 3, 4, 8};
    int iters = 50;
    bool bench = false, injq8 = false;
    int tL = 16, tR = 1, tS = 4, tK = 1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--ntok" && i + 1 < argc) ntoks = {std::atoi(argv[++i])};
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--tile" && i + 1 < argc) std::sscanf(argv[++i], "%d,%d,%d,%d", &tL, &tR, &tS, &tK);
        else if (a == "--inj" && i + 1 < argc) injq8 = std::string(argv[++i]) == "q8";
        else if (a == "--bench") bench = true;
    }
    mtl::Context cx;
    auto L = strata_metal::lib_core(false, "");
    L.files.push_back("hcf.metal");
    const int lib = cx.compile(L.files, L.prelude);
    std::printf("device %s: n_embd %d, hc %d, hc_lr %d, producer GEMV %d -> %d Q8_0 tile %d,%d,%d,%d, inject %s\n", cx.device_name().c_str(), N, HC,
                LR, KOUT, N, tL, tR, tS, tK, injq8 ? "Q8_0" : "F32");
    const int SETS = bench ? 16 : 1;
    // weights: per set [down LR rows Q8_0 | inject HC rows (F32 or Q8_0) | up NIN rows of LR Q8_0 | w_norm NIN f32 | W_out N rows of KOUT Q8_0]
    const size_t rbd = ref::row_bytes(ref::Q8_0, NIN), rbi = injq8 ? rbd : (size_t) NIN * 4, rbu = ref::row_bytes(ref::Q8_0, LR),
                 rbo = ref::row_bytes(ref::Q8_0, KOUT);
    const size_t o_inj = LR * rbd, o_up = o_inj + HC * rbi, o_wn = o_up + (size_t) NIN * rbu, o_out = o_wn + (size_t) NIN * 4,
                 set_bytes = (o_out + (size_t) N * rbo + 255) / 256 * 256;
    mtl::Buffer W = cx.alloc(set_bytes * SETS);
    ref::Rng rng(5);
    for (int s = 0; s < SETS; ++s) {
        uint8_t* b = W.as<uint8_t>() + s * set_bytes;
        auto q8 = [&](uint8_t* dst, size_t rows, size_t cols, float sc) {
            std::vector<float> f(rows * cols);
            for (auto& v : f) v = rng.sym() * sc;
            ref::quantize_q8_0(f.data(), f.size(), dst);
        };
        q8(b, LR, NIN, 0.02f);
        if (injq8) q8(b + o_inj, HC, NIN, 0.02f);
        else for (size_t i = 0; i < (size_t) HC * NIN; ++i) ((float*) (b + o_inj))[i] = rng.sym() * 0.02f;
        q8(b + o_up, NIN, LR, 0.1f);
        for (int i = 0; i < NIN; ++i) ((float*) (b + o_wn))[i] = 1.0f + 0.1f * rng.sym();
        q8(b + o_out, N, KOUT, 0.03f);
    }
    const size_t xp_floats = 4 * (size_t) MAXT * N + (size_t) MAXT * N / 16;
    mtl::Buffer R0 = cx.alloc(4 * MAXT * NIN), xin = cx.alloc(4 * MAXT * KOUT), XPin = cx.alloc(4 * (4 * (size_t) MAXT * KOUT + MAXT * KOUT / 16)),
                inj = cx.alloc(4 * MAXT * HC), cnt = cx.alloc(256), rsb = cx.alloc(4 * MAXT * HC),
                ye = cx.alloc(4 * (size_t) MAXT * TOPK * N), plan = cx.alloc(4 * P_INTS), ysh = cx.alloc(4 * MAXT * N), sgl = cx.alloc(4 * MAXT);
    struct Out { mtl::Buffer R, bo, xn, lo, io, xp; };
    auto mk = [&]() { return Out{cx.alloc(4 * MAXT * NIN), cx.alloc(4 * MAXT * N), cx.alloc(4 * MAXT * NIN), cx.alloc(4 * MAXT * LR),
                                 cx.alloc(4 * MAXT * HC), cx.alloc(4 * xp_floats)}; };
    Out o[3] = {mk(), mk(), mk()};
    const std::string inj_t = injq8 ? "q8" : "q8f";
    mtl::Pipeline pprep = cx.pipeline(lib, "xprep"), pnorm = cx.pipeline(lib, "gr_norm2"), pcomb = cx.pipeline(lib, "moe_combine_sh2"),
                  pcombh = cx.pipeline(lib, "moe_combine_hcf");
    const std::string tile = std::to_string(tL) + "_" + std::to_string(tR) + "_" + std::to_string(tS) + "_" + std::to_string(tK);
    int fails = 0;
    for (int nt : ntoks) {
        mtl::Pipeline pg = cx.pipeline(lib, "gemv_8_" + tile, mtl::Constants().i(0, nt)), pgh = cx.pipeline(lib, tile == "32_1_8_2" ? std::string("gemvh_8") : "gemvh_8_" + tile, mtl::Constants().i(0, nt)),
                      pd = cx.pipeline(lib, "gr_down_" + inj_t + "_8_8", mtl::Constants().i(1, nt)),
                      pdn = cx.pipeline(lib, "gr_downn_" + inj_t, mtl::Constants().i(1, nt)),
                      pu = cx.pipeline(lib, "gr_up_q8", mtl::Constants().i(1, nt)), pun = cx.pipeline(lib, "gr_upn_q8", mtl::Constants().i(1, nt));
        GrArgs ga{N, HC, LR, (uint32_t) nt, 1u, 1e-6f}, gu = ga;
        gu.n_tok = MAXT;
        HcfArgs ha{N, HC, 1e-6f, 0};
        const int rpt = (tS / tK) * (32 / tL) * tR;
        // form: 0 engine (producer, gr_norm2, gr_down, gr_up), 1 fold a, 2 fold b.  prod: 0 the output GEMV, 1 the MoE combine
        auto enc = [&](int set, int form, int prod, Out& q, std::vector<mtl::Dispatch>& ds) {
            const size_t so = (size_t) set * set_bytes;
            mtl::Dispatch p;
            if (prod == 0) {
                GemvArgs a{KOUT, N, (uint32_t) nt, (uint32_t) rbo, KOUT, N};
                p.p = form == 1 ? &pgh : &pg;
                p.args = {mtl::Arg::B(W, so + o_out), mtl::Arg::B(XPin, 0), mtl::Arg::B(XPin, 4 * 4 * (size_t) MAXT * KOUT), mtl::Arg::B(q.bo), mtl::Arg::V(a)};
                p.grid[0] = (N + rpt - 1) / rpt; p.tg[0] = 32 * tS;
            } else {
                GlueArgs a{N, (uint32_t) nt, N, TOPK};
                p.p = form == 1 ? &pcombh : &pcomb;
                p.args = {mtl::Arg::B(ye), mtl::Arg::B(plan), mtl::Arg::B(ysh), mtl::Arg::B(sgl), mtl::Arg::B(q.bo), mtl::Arg::V(a)};
                p.grid[0] = (nt * N + 255) / 256; p.tg[0] = 256;
            }
            if (form == 1)
                for (auto& g : {mtl::Arg::B(q.R), mtl::Arg::B(inj), mtl::Arg::B(W, so + o_wn), mtl::Arg::B(q.xn), mtl::Arg::B(cnt), mtl::Arg::V(ha)})
                    p.args.push_back(g);
            ds.push_back(p);
            if (form == 0) {
                mtl::Dispatch d; d.p = &pnorm;
                d.args = {mtl::Arg::B(q.R), mtl::Arg::B(q.bo), mtl::Arg::B(inj), mtl::Arg::B(W, so + o_wn), mtl::Arg::B(q.xn), mtl::Arg::V(ga)};
                d.grid[0] = HC; d.grid[1] = nt; d.tg[0] = 256; ds.push_back(d);
            }
            mtl::Dispatch d2;
            if (form == 2) {
                d2.p = &pdn;
                d2.args = {mtl::Arg::B(W, so), mtl::Arg::B(W, so + o_inj), mtl::Arg::B(q.R), mtl::Arg::B(q.lo), mtl::Arg::B(q.io), mtl::Arg::V(ga),
                           mtl::Arg::B(q.bo), mtl::Arg::B(inj), mtl::Arg::B(W, so + o_wn), mtl::Arg::B(rsb)};
            } else {
                d2.p = &pd;
                d2.args = {mtl::Arg::B(W, so), mtl::Arg::B(W, so + o_inj), mtl::Arg::B(q.xn), mtl::Arg::B(q.lo), mtl::Arg::B(q.io), mtl::Arg::V(ga)};
            }
            d2.grid[0] = LR + HC; d2.tg[0] = 256; ds.push_back(d2);
            mtl::Dispatch d3;
            if (form == 2) {
                d3.p = &pun;
                d3.args = {mtl::Arg::B(W, so + o_up), mtl::Arg::B(q.lo), mtl::Arg::B(q.R), mtl::Arg::B(q.xp), mtl::Arg::V(gu),
                           mtl::Arg::B(q.bo), mtl::Arg::B(inj), mtl::Arg::B(W, so + o_wn), mtl::Arg::B(rsb)};
            } else {
                d3.p = &pu;
                d3.args = {mtl::Arg::B(W, so + o_up), mtl::Arg::B(q.lo), mtl::Arg::B(q.xn), mtl::Arg::B(q.xp), mtl::Arg::V(gu)};
            }
            d3.grid[0] = N / 16; d3.tg[0] = 256; ds.push_back(d3);
        };
        auto draw = [&]() {
            for (int i = 0; i < MAXT * NIN; ++i) R0.as<float>()[i] = rng.sym() * 2.0f;
            for (int i = 0; i < MAXT * KOUT; ++i) xin.as<float>()[i] = rng.sym();
            for (int i = 0; i < MAXT * HC; ++i) inj.as<float>()[i] = rng.sym() * 3.0f;
            for (size_t i = 0; i < (size_t) MAXT * TOPK * N; ++i) ye.as<float>()[i] = rng.sym() * 0.3f;
            for (int i = 0; i < MAXT * N; ++i) ysh.as<float>()[i] = rng.sym();
            for (int i = 0; i < MAXT; ++i) sgl.as<float>()[i] = rng.sym() * 2.0f;
            for (int t = 0; t < MAXT; ++t)
                for (int j = 0; j < TOPK; ++j) plan.as<int32_t>()[P_TOKENT + t * TOPK + j] = (int) (rng.next() % (uint64_t) (MAXT * TOPK));
            mtl::Dispatch d; d.p = &pprep;
            const uint32_t nn = KOUT, ntt = MAXT;
            d.args = {mtl::Arg::B(xin), mtl::Arg::B(XPin), mtl::Arg::V(nn), mtl::Arg::V(ntt)};
            d.tg[0] = 256; d.grid[0] = (KOUT / 16 * MAXT + 255) / 256;
            cx.run_graph({d});
        };
        for (int prod = 0; prod < 2; ++prod) {
            if (!bench) {
                int bad[3] = {0, 0, 0};
                for (int it = 0; it < iters; ++it) {
                    draw();
                    for (int f = 0; f < 3; ++f) {
                        std::memcpy(o[f].R.ptr, R0.ptr, R0.bytes);
                        std::memset(o[f].xp.ptr, 0, o[f].xp.bytes);
                        std::vector<mtl::Dispatch> ds;
                        enc(0, f, prod, o[f], ds);
                        cx.run_graph(ds);
                    }
                    auto same = [&](const mtl::Buffer& a, const mtl::Buffer& b, size_t n) { return std::memcmp(a.ptr, b.ptr, 4 * n) == 0; };
                    const size_t nxp = 4 * (size_t) MAXT * N;
                    for (int f = 1; f < 3; ++f) {
                        bool ok = same(o[0].bo, o[f].bo, (size_t) nt * N) && same(o[0].R, o[f].R, (size_t) nt * NIN) &&
                                  same(o[0].lo, o[f].lo, (size_t) nt * LR) && same(o[0].io, o[f].io, (size_t) nt * HC);
                        for (int k = 0; k < 4; ++k)   // the planes of the nt rows, and the sums
                            ok = ok && std::memcmp(o[0].xp.as<float>() + k * MAXT * N, o[f].xp.as<float>() + k * MAXT * N, 4 * (size_t) nt * N) == 0;
                        ok = ok && std::memcmp(o[0].xp.as<float>() + nxp, o[f].xp.as<float>() + nxp, 4 * (size_t) nt * N / 16) == 0;
                        if (f == 1) ok = ok && same(o[0].xn, o[f].xn, (size_t) nt * NIN);
                        bad[f] += !ok;
                    }
                    if (cnt.as<uint32_t>()[0] != 0) { bad[1]++; cnt.as<uint32_t>()[0] = 0; }
                }
                const bool ok = bad[1] == 0 && bad[2] == 0;
                fails += !ok;
                std::printf("parity ntok %d producer %-12s %d draws: fold a %s, fold b %s  %s\n", nt, prod ? "moe_combine" : "gemv",
                            iters, bad[1] ? "DIFFERS" : "bitwise", bad[2] ? "DIFFERS" : "bitwise", ok ? "PASS" : "FAIL");
            } else {
                draw();
                for (int pass = 0; pass < 2; ++pass)
                    for (int f = 0; f < 3; ++f) {
                        std::vector<mtl::Dispatch> ds;
                        for (int r = 0; r < 48; ++r) enc(r % SETS, f, prod, o[f], ds);
                        std::vector<double> t;
                        for (int i = 0; i < 9; ++i) t.push_back(cx.run_graph(ds) / 48);
                        if (pass) std::printf("bench ntok %d producer %-11s %-6s %7.2f us (producer + read)\n", nt, prod ? "moe_combine" : "gemv",
                                              f == 0 ? "engine" : f == 1 ? "fold a" : "fold b", median(t) * 1e6);
                    }
            }
        }
    }
    if (!bench) std::printf("%s\n", fails ? "SOME FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
