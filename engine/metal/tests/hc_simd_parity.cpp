// metal/tests/hc_simd_parity.cpp - Parity (including XH16) and --bench for the T>=3 pure-SIMD HC kernels.
#include "mtl_rt.h"
#include "ref_quant.h"
#include "engine/geo.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace {
constexpr int N = strata_metal::geo::N, HC = strata_metal::geo::HC, LR = strata_metal::geo::LR, NIN = HC * N, MAXT = 8;
static_assert(N == 2048 && HC == 4 && LR == 256, "hc_simd_parity targets q4_lite shape (N=2048, HC=4, LR=256)");

struct GrArgs { uint32_t n_embd, hc, hc_lr, n_tok, apply; float eps; };
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

struct Err {
    double se = 0, sr = 0, mx = 0;
    void add(double g, double r) { se += (g - r) * (g - r); sr += r * r; mx = std::max(mx, std::fabs(g - r)); }
    double l2() const { return sr > 0 ? std::sqrt(se / sr) : std::sqrt(se); }
};
}  // namespace

int main(int argc, char** argv) {
    bool bench = false;
    for (int i = 1; i < argc; ++i)
        if (std::string(argv[i]) == "--bench") bench = true;

    mtl::Context cx;
    const std::string pre = strata_metal::geo::prelude();
    const int lref = cx.compile({"quant.metal", "units.metal", "gr.metal"}, pre);
    const int lsimd = cx.compile({"gr_simd.metal"}, pre + "\n#define NO_GGML_COMMON 1\n");
    std::printf("device %s\n", cx.device_name().c_str());

    const int SETS = bench ? 48 : 1;
    const size_t qd_bytes = (size_t)LR * (NIN / 32) * 34;
    const size_t qi_bytes = (size_t)HC * (NIN / 32) * 34;
    const size_t qu_bytes = (size_t)NIN * (LR / 32) * 34;
    const size_t wn_bytes = (size_t)NIN * 4;
    const size_t fi_bytes = (size_t)HC * NIN * 4;
    const size_t set_bytes = qd_bytes + qi_bytes + qu_bytes + wn_bytes + fi_bytes;

    mtl::Buffer W = cx.alloc(set_bytes * SETS);
    ref::Rng rng(13);
    std::vector<float> ftmp;
    for (int s = 0; s < SETS; ++s) {
        uint8_t* b = W.as<uint8_t>() + (size_t)s * set_bytes;
        uint8_t* wd_q = b;
        uint8_t* wi_q = wd_q + qd_bytes;
        uint8_t* wu_q = wi_q + qi_bytes;
        float* wn = (float*)(wu_q + qu_bytes);
        float* wi_f = (float*)((uint8_t*)wn + wn_bytes);

        auto gen_q8 = [&](int rows, int cols, uint8_t* dst, float scale) {
            std::vector<uint8_t> bf((size_t)rows * cols * 2);
            ref::random_blocks(ref::BF16, bf.data(), rows, cols, 17 + s * 7 + rows, scale);
            ftmp.resize((size_t)rows * cols);
            ref::dequant(ref::BF16, bf.data(), ftmp.data(), ftmp.size());
            ref::quantize_q8_0(ftmp.data(), ftmp.size(), dst);
        };
        gen_q8(LR, NIN, wd_q, 0.02f);
        gen_q8(HC, NIN, wi_q, 0.02f);
        gen_q8(NIN, LR, wu_q, 0.1f);
        ref::dequant(ref::Q8_0, wi_q, wi_f, (size_t)HC * NIN);
        for (int i = 0; i < NIN; ++i) wn[i] = 1.0f + 0.1f * rng.sym();
    }

    const size_t xp_elems = (size_t)4 * MAXT * N + (size_t)MAXT * N / 16;
    const size_t xh16_bytes = (size_t)3 * 2 * MAXT * N;
    mtl::Buffer R0 = cx.alloc(4 * MAXT * NIN), R = cx.alloc(4 * MAXT * NIN), bo = cx.alloc(4 * MAXT * N),
                inj_in = cx.alloc(4 * MAXT * HC), xn = cx.alloc(4 * MAXT * NIN), lo = cx.alloc(4 * MAXT * LR),
                injo = cx.alloc(4 * MAXT * HC), xp = cx.alloc(4 * xp_elems + xh16_bytes),
                xr = cx.alloc(4 * xp_elems + xh16_bytes), Rref = cx.alloc(4 * MAXT * NIN),
                lo_ref = cx.alloc(4 * MAXT * LR), injo_ref = cx.alloc(4 * MAXT * HC);
    for (size_t i = 0; i < R0.bytes / 4; ++i) R0.as<float>()[i] = rng.sym() * 2.0f;
    for (size_t i = 0; i < bo.bytes / 4; ++i) bo.as<float>()[i] = rng.sym();
    for (size_t i = 0; i < inj_in.bytes / 4; ++i) inj_in.as<float>()[i] = rng.sym() * 3.0f;

    const size_t wn_off = qd_bytes + qi_bytes + qu_bytes;
    const size_t fi_off = wn_off + wn_bytes;

    if (!bench) {
        int fails = 0;
        for (int nt : {1, 2, 3, 4, 6, 8}) {
            for (int apply : {0, 1}) {
                for (int fin : {0, 1}) {
                    for (int inf32 : {0, 1}) {
                        if (inf32 && fin) continue;
                        for (int x16 : {0, 1}) {
                            if (x16 && (fin || inf32 || !apply)) continue;
                            std::memcpy(Rref.ptr, R0.ptr, R0.bytes);
                            mtl::Pipeline prn = cx.pipeline(lref, "gr_norm2"),
                                          prd = cx.pipeline(lref, inf32 ? "gr_down_q8f_8_8" : "gr_down_q8_8_8", mtl::Constants().i(1, nt)),
                                          pru = cx.pipeline(lref, "gr_up_q8", mtl::Constants().i(1, nt).b(25, x16 != 0)),
                                          pprep = cx.pipeline(lref, "xprep", mtl::Constants().b(25, x16 != 0));
                            GrArgs ra{N, HC, LR, (uint32_t)nt, (uint32_t)apply, 1e-6f};
                            GrArgs rau{N, HC, LR, MAXT, (uint32_t)apply, 1e-6f};
                            const size_t wi_off = inf32 ? fi_off : qd_bytes;
                            cx.run({
                                {&prn, {mtl::Arg::B(Rref), mtl::Arg::B(bo), mtl::Arg::B(inj_in), mtl::Arg::B(W, wn_off), mtl::Arg::B(xn), mtl::Arg::V(ra)}, {HC, (uint32_t)nt, 1}, {256, 1, 1}},
                                {&prd, {mtl::Arg::B(W, 0), mtl::Arg::B(W, wi_off), mtl::Arg::B(xn), mtl::Arg::B(lo_ref), mtl::Arg::B(injo_ref), mtl::Arg::V(ra)}, {(uint32_t)(LR + HC), 1, 1}, {256, 1, 1}},
                                {&pru, {mtl::Arg::B(W, qd_bytes + qi_bytes), mtl::Arg::B(lo_ref), mtl::Arg::B(xn), mtl::Arg::B(xr), mtl::Arg::V(rau)}, {N / 16, 1, 1}, {256, 1, 1}},
                            });

                            std::memcpy(R.ptr, R0.ptr, R0.bytes);
                            std::memset(xp.ptr, 0, xp.bytes);
                            std::memset(injo.ptr, 0, injo.bytes);
                            mtl::Pipeline pd = cx.pipeline(lsimd, "gr_down_q8_nr_8_8_2", mtl::Constants().i(1, nt).b(38, inf32 != 0).b(39, fin != 0)),
                                          pu = cx.pipeline(lsimd, "gr_up_q8_fast_1", mtl::Constants().i(1, nt).b(25, x16 != 0));
                            cx.run({
                                {&prn, {mtl::Arg::B(R), mtl::Arg::B(bo), mtl::Arg::B(inj_in), mtl::Arg::B(W, wn_off), mtl::Arg::B(xn), mtl::Arg::V(ra)}, {HC, (uint32_t)nt, 1}, {256, 1, 1}},
                                {&pd, {mtl::Arg::B(W, 0), mtl::Arg::B(W, wi_off), mtl::Arg::B(xn), mtl::Arg::B(lo), mtl::Arg::B(injo), mtl::Arg::V(ra)}, {uint32_t(fin ? (LR / 2) : ((LR + HC) / 2)), 1, 1}, {256, 1, 1}},
                                {&pu, {mtl::Arg::B(W, qd_bytes + qi_bytes), mtl::Arg::B(lo), mtl::Arg::B(xn), mtl::Arg::B(xp), mtl::Arg::V(rau)}, {N / 16, 1, 1}, {256, 1, 1}},
                            });

                            Err eR, einj, emix;
                            for (int t = 0; t < nt; ++t) {
                                for (int i = 0; i < NIN; ++i) eR.add(R.as<float>()[t * NIN + i], Rref.as<float>()[t * NIN + i]);
                                if (!fin)
                                    for (int c = 0; c < HC; ++c) einj.add(injo.as<float>()[t * HC + c], injo_ref.as<float>()[t * HC + c]);
                                for (int d = 0; d < N; ++d) emix.add(xp.as<float>()[t * N + d], xr.as<float>()[t * N + d]);
                            }
                            {
                                mtl::Dispatch dp;
                                dp.p = &pprep;
                                const uint32_t nn = N, ntt = MAXT;
                                dp.args = {mtl::Arg::B(xp), mtl::Arg::B(xr), mtl::Arg::V(nn), mtl::Arg::V(ntt)};
                                dp.tg[0] = 256;
                                dp.grid[0] = (N / 16 * MAXT + 255) / 256;
                                cx.run({dp});
                            }
                            bool planes = true;
                            for (int k = 0; k < 4; ++k)
                                planes = planes && std::memcmp(xp.as<float>() + (size_t)k * MAXT * N, xr.as<float>() + (size_t)k * MAXT * N, 4 * (size_t)nt * N) == 0;
                            planes = planes && std::memcmp(xp.as<float>() + 4 * MAXT * N, xr.as<float>() + 4 * MAXT * N, 4 * nt * N / 16) == 0;
                            if (x16) {
                                const uint8_t* gx = (const uint8_t*)(xp.as<float>() + 4 * MAXT * N + MAXT * N / 16);
                                const uint8_t* rx = (const uint8_t*)(xr.as<float>() + 4 * MAXT * N + MAXT * N / 16);
                                for (int k = 0; k < 3; ++k)
                                    planes = planes && std::memcmp(gx + (size_t)k * 2 * MAXT * N, rx + (size_t)k * 2 * MAXT * N, 2 * (size_t)nt * N) == 0;
                            }
                            const bool ok = eR.l2() < 1e-6 && (!fin ? einj.l2() < 1e-5 : true) && emix.l2() < 1e-5 && planes;
                            fails += !ok;
                            if (!ok || (apply == 1 && fin == 0 && inf32 == 0))
                                std::printf("T=%d x16=%d: R' %.2e, inj %.2e, mix %.2e (max %.2e), planes=%s %s\n",
                                            nt, x16, eR.l2(), einj.l2(), emix.l2(), emix.mx, planes ? "bitwise" : "FAIL", ok ? "PASS" : "FAIL");
                        }
                    }
                }
            }
        }
        std::printf("%s\n", fails ? "SOME FAILED" : "ALL PASS");
        return fails ? 1 : 0;
    }

    const double bytes_base = (double)(qd_bytes + qi_bytes + qu_bytes);
    for (int nt : {1, 2, 3, 4, 6, 8}) {
        mtl::Pipeline prn = cx.pipeline(lref, "gr_norm2"),
                      prd = cx.pipeline(lref, "gr_down_q8_8_8", mtl::Constants().i(1, nt)),
                      pru = cx.pipeline(lref, "gr_up_q8", mtl::Constants().i(1, nt)),
                      pfd = cx.pipeline(lsimd, "gr_down_q8_nr_8_8_2", mtl::Constants().i(1, nt)),
                      pfu = cx.pipeline(lsimd, "gr_up_q8_fast_1", mtl::Constants().i(1, nt));
        GrArgs ra{N, HC, LR, (uint32_t)nt, 1u, 1e-6f};
        GrArgs rau{N, HC, LR, MAXT, 1u, 1e-6f};
        auto run_var = [&](bool fast) {
            std::vector<mtl::Dispatch> ds;
            for (int r = 0; r < 96; ++r) {
                const size_t o = (size_t)(r % SETS) * set_bytes;
                ds.push_back({&prn, {mtl::Arg::B(Rref), mtl::Arg::B(bo), mtl::Arg::B(inj_in), mtl::Arg::B(W, o + wn_off), mtl::Arg::B(xn), mtl::Arg::V(ra)}, {HC, (uint32_t)nt, 1}, {256, 1, 1}});
                ds.push_back({fast ? &pfd : &prd, {mtl::Arg::B(W, o), mtl::Arg::B(W, o + qd_bytes), mtl::Arg::B(xn), mtl::Arg::B(lo_ref), mtl::Arg::B(injo_ref), mtl::Arg::V(ra)}, {(uint32_t)(fast ? ((LR + HC) / 2) : (LR + HC)), 1, 1}, {256, 1, 1}});
                ds.push_back({fast ? &pfu : &pru, {mtl::Arg::B(W, o + qd_bytes + qi_bytes), mtl::Arg::B(lo_ref), mtl::Arg::B(xn), mtl::Arg::B(xr), mtl::Arg::V(rau)}, {N / 16, 1, 1}, {256, 1, 1}});
            }
            cx.warm(ds, 0.1);
            std::vector<double> ts;
            for (int i = 0; i < 7; ++i) ts.push_back(cx.run(ds) / 96.0);
            return median(ts);
        };
        const double b = run_var(false), f = run_var(true);
        std::printf("bench T=%d  base_q8 %6.2f us (%5.1f GB/s)  |  hc_fast %6.2f us (%5.1f GB/s, %+.1f%%)\n",
                    nt, b * 1e6, bytes_base / b / 1e9, f * 1e6, bytes_base / f / 1e9, (f / b - 1.0) * 100.0);
    }
    return 0;
}
