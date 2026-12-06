// metal/tests/kq_dprep_parity.cpp - K6: a K-quant routed down (Q6_K, ...) reading h's prepared slices instead of forming them per
// thread and row (moe_down_k's XD).  Two forms against the reference moe_gu + moe_down_k, bit for bit on h's consumer (ye):
//   gu  moe_gu with MOE_HPREP (function constant 40) writes the prepared plane + per-16 sums, the down is moe_downp_ (X<F>)
//   tg  moe_downs_: the raw h staged into threadgroup memory once per threadgroup (dynamic, 4 * (n_ff + n_ff / 16) floats)
// Random valid blocks for E experts, random activations, random distinct top-k per token (moe_plan builds the groups), the build's
// geometry (engine/geo.h).  --bench: GPU time of gate/up + down of each form (L layers of experts rotated, R reps).
//
//   kq_dprep_parity [--type Q6_K] [--ntok 1..8 | all] [--gu L,R,S] [--dn L,R,S] [--hgu L,R,S] [--iters N] [--bench]
#include "mtl_rt.h"
#include "ref_quant.h"
#include "engine/geo.h"
#include "engine/msl_libs.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {
constexpr int N = strata_metal::geo::N, NFF = strata_metal::geo::NFF, TOPK = strata_metal::geo::TOPK, MAXT = 8;
constexpr int P_MAXE = 128, P_GEXP = 16, P_GSTART = P_GEXP + P_MAXE, P_ETOK = P_GSTART + P_MAXE + 4, P_EW = P_ETOK + P_MAXE,
              P_TOKENT = P_EW + P_MAXE, P_INTS = P_TOKENT + P_MAXE, P_IGU = 4, P_IDN = 8;
struct MoeArgs {
    uint64_t gate_off, up_off, down_off, gu_stride, d_stride;
    uint32_t gu_row, d_row, n_embd, n_ff, n_tok, topk, n_expert, gx_gu, gx_dn, pad;
};
struct Cfg { int L, R, S; };
Cfg parse(const char* s) { Cfg c{}; std::sscanf(s, "%d,%d,%d", &c.L, &c.R, &c.S); return c; }
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
int type_of(const std::string& s) {
    if (s == "Q6_K") return ref::Q6_K;
    if (s == "Q5_K") return ref::Q5_K;
    if (s == "Q4_K") return ref::Q4_K;
    if (s == "Q3_K") return ref::Q3_K;
    if (s == "Q2_K") return ref::Q2_K;
    return -1;
}
int xkind(int t) { return (t == ref::Q4_K || t == ref::Q5_K) ? 2 : 3; }
}  // namespace

int main(int argc, char** argv) {
    std::string tname = "Q6_K";
    std::vector<int> ntoks = {1, 2, 3, 4, 5, 8};
    Cfg gu{32, 1, 4}, dn{4, 2, 4}, hgu{32, 4, 4};
    int iters = 20;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--type" && i + 1 < argc) tname = argv[++i];
        else if (a == "--ntok" && i + 1 < argc) { const std::string v = argv[++i]; if (v != "all") ntoks = {std::atoi(v.c_str())}; }
        else if (a == "--gu" && i + 1 < argc) gu = parse(argv[++i]);
        else if (a == "--dn" && i + 1 < argc) dn = parse(argv[++i]);
        else if (a == "--hgu" && i + 1 < argc) hgu = parse(argv[++i]);
        else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        else if (a == "--bench") bench = true;
    }
    const int ty = type_of(tname);
    if (ty < 0) { std::printf("unknown --type %s\n", tname.c_str()); return 2; }
    mtl::Context cx;
    const auto L = strata_metal::lib_core(false, "#define STRATA_KQ_DOWN 1\n");
    const int lib = cx.compile(L.files, L.prelude);
    const int E = bench ? 256 : 64, LAY = bench ? 4 : 1;
    std::printf("device %s, %s experts: n_embd %d, n_ff %d, top-%d of %d, gate/up %d,%d,%d down %d,%d,%d, prepared gate/up %d,%d,%d\n",
                cx.device_name().c_str(), tname.c_str(), N, NFF, TOPK, E, gu.L, gu.R, gu.S, dn.L, dn.R, dn.S, hgu.L, hgu.R, hgu.S);
    const size_t gu_row = ref::row_bytes(ty, N), d_row = ref::row_bytes(ty, NFF);
    const size_t gu_stride = gu_row * NFF, d_stride = d_row * N;
    const size_t lay_bytes = (size_t) E * (2 * gu_stride + d_stride);
    mtl::Buffer W = cx.alloc(lay_bytes * LAY);
    for (int l = 0; l < LAY; ++l) {
        uint8_t* b = W.as<uint8_t>() + l * lay_bytes;
        ref::random_blocks(ty, b, E * NFF, N, 101 + l, 0.02f);                              // gate rows
        ref::random_blocks(ty, b + E * gu_stride, E * NFF, N, 202 + l, 0.02f);              // up rows
        ref::random_blocks(ty, b + 2 * E * gu_stride, E * N, NFF, 303 + l, 0.02f);          // down rows
    }
    const size_t plane = (size_t) MAXT * N;
    mtl::Buffer x = cx.alloc(4 * MAXT * N), XP = cx.alloc(4 * (4 * plane + plane / 16)), ids = cx.alloc(4 * MAXT * TOPK),
                wts = cx.alloc(4 * MAXT * TOPK), plan = cx.alloc(4 * P_INTS), h = cx.alloc(4 * MAXT * TOPK * NFF),
                hp = cx.alloc(4 * MAXT * TOPK * NFF), hs = cx.alloc(4 * MAXT * TOPK * NFF / 16), y0 = cx.alloc(4 * MAXT * TOPK * N),
                y1 = cx.alloc(4 * MAXT * TOPK * N), y2 = cx.alloc(4 * MAXT * TOPK * N);
    auto kn = [&](const char* k, Cfg c) { return std::string(k) + "_" + std::to_string(ty) + "_" + std::to_string(c.L) + "_" + std::to_string(c.R) + "_" + std::to_string(c.S); };
    mtl::Pipeline pprep = cx.pipeline(lib, "xprep"), pplan = cx.pipeline(lib, "moe_plan");
    mtl::Pipeline pgu = cx.pipeline(lib, kn("moe_gu", gu)), pdn = cx.pipeline(lib, kn("moe_down", dn));
    const int hkind = (ty == ref::Q4_K || ty == ref::Q5_K) ? 4 : 2;
    mtl::Pipeline phgu = cx.pipeline(lib, kn("moe_gu", hgu), mtl::Constants().i(40, hkind));
    mtl::Pipeline pdnp = cx.pipeline(lib, kn("moe_downp", dn)), pdns = cx.pipeline(lib, kn("moe_downs", dn));
    ref::Rng rng(9);
    int fails = 0;
    for (int nt : ntoks) {
        MoeArgs a{};
        a.gate_off = 0; a.up_off = E * gu_stride; a.down_off = 2 * E * gu_stride;
        a.gu_stride = gu_stride; a.d_stride = d_stride; a.gu_row = (uint32_t) gu_row; a.d_row = (uint32_t) d_row;
        a.n_embd = N; a.n_ff = NFF; a.n_tok = nt; a.topk = TOPK; a.n_expert = E;
        auto enc = [&](int lay, int form, std::vector<mtl::Dispatch>& ds) {   // form 0 reference, 1 gu-prepared, 2 staged
            MoeArgs b = a;
            const Cfg g = form == 1 ? hgu : gu;
            b.gx_gu = NFF / (g.S * (32 / g.L) * g.R);
            b.gx_dn = N / (dn.S * (32 / dn.L) * dn.R);
            const size_t wo = (size_t) lay * lay_bytes;
            mtl::Dispatch dp; dp.p = &pplan; dp.args = {mtl::Arg::B(ids), mtl::Arg::B(wts), mtl::Arg::B(plan), mtl::Arg::V(b)};
            dp.tg[0] = E; ds.push_back(dp);
            mtl::Dispatch dg; dg.p = form == 1 ? &phgu : &pgu;
            dg.args = {mtl::Arg::B(W, wo), mtl::Arg::B(XP, 4 * plane * xkind(ty)), mtl::Arg::B(form == 1 ? hp : h), mtl::Arg::B(plan),
                       mtl::Arg::V(b), mtl::Arg::B(XP, 4 * 4 * plane)};
            if (form == 1) { for (int k = 0; k < 4; ++k) dg.args.push_back(mtl::Arg::B(hp)); dg.args.push_back(mtl::Arg::B(hs)); }
            dg.tg[0] = 32 * g.S; dg.indirect = &plan; dg.ind_off = P_IGU * 4; ds.push_back(dg);
            mtl::Dispatch dd; dd.p = form == 0 ? &pdn : form == 1 ? &pdnp : &pdns;
            const mtl::Buffer& yo = form == 0 ? y0 : form == 1 ? y1 : y2;
            if (form == 1) dd.args = {mtl::Arg::B(W, wo), mtl::Arg::B(hp), mtl::Arg::B(yo), mtl::Arg::B(plan), mtl::Arg::V(b), mtl::Arg::B(hs)};
            else dd.args = {mtl::Arg::B(W, wo), mtl::Arg::B(h), mtl::Arg::B(yo), mtl::Arg::B(plan), mtl::Arg::V(b), mtl::Arg::B(h)};
            if (form == 2) { dd.args.resize(5); dd.tg_mem = (uint32_t) (4 * 4 * (NFF + NFF / 16)); }
            dd.tg[0] = 32 * dn.S; dd.indirect = &plan; dd.ind_off = P_IDN * 4; ds.push_back(dd);
        };
        auto routing = [&]() {
            for (int i = 0; i < nt * N; ++i) x.as<float>()[i] = rng.sym() * (1.0f + 3.0f * (rng.uni() < 0.01f));
            for (int t = 0; t < nt; ++t) {
                std::set<int> used;
                float s = 0;
                for (int k = 0; k < TOPK; ++k) {
                    int e; do e = (int) (rng.next() % (uint64_t) E); while (used.count(e)); used.insert(e);
                    ids.as<int32_t>()[t * TOPK + k] = e;
                    wts.as<float>()[t * TOPK + k] = 0.1f + rng.uni();
                    s += wts.as<float>()[t * TOPK + k];
                }
                for (int k = 0; k < TOPK; ++k) wts.as<float>()[t * TOPK + k] /= s;
            }
            mtl::Dispatch d; d.p = &pprep;
            const uint32_t nn = N, ntt = MAXT;
            d.args = {mtl::Arg::B(x), mtl::Arg::B(XP), mtl::Arg::V(nn), mtl::Arg::V(ntt)};
            d.tg[0] = 256; d.grid[0] = (N / 16 * MAXT + 255) / 256;
            cx.run_graph({d});
        };
        if (!bench) {
            int bad = 0;
            for (int it = 0; it < iters; ++it) {
                routing();
                for (int form = 0; form < 3; ++form) {
                    std::vector<mtl::Dispatch> ds;
                    enc(0, form, ds);
                    cx.run_graph(ds);
                }
                const size_t ne = (size_t) nt * TOPK * N;
                for (size_t i = 0; i < ne; ++i) {
                    const uint32_t r = y0.as<uint32_t>()[i];
                    if (r != y1.as<uint32_t>()[i] || r != y2.as<uint32_t>()[i]) { ++bad; break; }
                }
            }
            fails += bad != 0;
            std::printf("parity ntok %d: %d iterations, ye of gu-prepared and staged == moe_down_k: %s\n", nt, iters,
                        bad ? "NO" : "bitwise  PASS");
        } else {
            routing();
            for (int pass = 0; pass < 2; ++pass)
                for (int form = 0; form < 3; ++form) {
                    std::vector<mtl::Dispatch> ds;
                    for (int r = 0; r < 64; ++r) enc(r % LAY, form, ds);
                    std::vector<double> t;
                    for (int i = 0; i < 9; ++i) t.push_back(cx.run_graph(ds) / 64);
                    if (pass) std::printf("bench ntok %d %-12s plan+gu+down %7.2f us\n", nt,
                                          form == 0 ? "reference" : form == 1 ? "gu-prepared" : "staged", median(t) * 1e6);
                }
        }
    }
    if (!bench) std::printf("%s\n", fails ? "SOME FAILED" : "ALL PASS");
    return fails ? 1 : 0;
}
