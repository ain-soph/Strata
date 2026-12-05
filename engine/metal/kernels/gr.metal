// metal/kernels/gr.metal - the hyper-connection (gated residual) read for a window of tokens, with the previous
// sublayer's write folded in.  The math is fused_gr.hpp's (native contract: FP32 activations, BF16 weights):
//
//   gr_norm  R'[c] = R[c] + bo * 2 sigmoid(inj_prev[c] / hc)       (when apply; written back in place)
//            xn[c] = R'[c] * w_norm[c] * rsqrt(mean(R'[c]^2) + eps)
//   gr_down  lo[k] = silu((w_down[k] . xn) / hc)   k < hc_lr;   inject[c] = w_inject[c] . xn
//   gr_up    mixed[d] = mean_c xn[c][d] * sigmoid(w_up[c n + d] . lo), written as prepared activations (xprep's
//            planes and per-16 sums) for the GEMVs that read it
//
// Shapes: n_embd 2560, hc 4, hc_lr 320.  Per token t: R[t] (hc * n), bo[t] (n), inj_prev[t] (hc), xn[t] (hc * n),
// lo[t] (hc_lr), inject[t] (hc), XP planes of n_tok rows.

constant int GR_NTOK [[function_constant(1)]];
// The prompt library also includes moe_mm.metal, which uses slot 24.
constant bool GR_RAW_ONLY [[function_constant(27)]];
constant bool gr_raw_only = is_function_constant_defined(GR_RAW_ONLY) ? GR_RAW_ONLY : false;
// GEO_NJ: n_embd / 256, the elements per thread of one stream's row in gr_norm2 (Flash-Next 10); GEO_GRU_NU: the units of one up row a lane of
// the prefetching gr_up holds, ceil(hc_lr / 32 / 4) (Flash-Next 3).  The host prelude (engine/geo.h) defines them for another shape.
#ifdef GEO_NJ
#define GR_NJ GEO_NJ
#else
#define GR_NJ 10
#endif
#ifdef GEO_GRU_NU
#define GR_NU GEO_GRU_NU
#else
#define GR_NU 3
#endif

struct GrArgs {
    uint n_embd;
    uint hc;
    uint hc_lr;
    uint n_tok;
    uint apply;
    float eps;
};

// one threadgroup per (stream c, token t), 256 threads
kernel void gr_norm(device float* R [[buffer(0)]], device const float* bo [[buffer(1)]],
                    device const float* inj [[buffer(2)]], device const float* w_norm [[buffer(3)]],
                    device float* xn [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    const uint c = tg.x, t = tg.y, n = a.n_embd;
    device float* r = R + (t * a.hc + c) * n;
    const float g = a.apply ? 2.0f / (1.0f + exp(-inj[t * a.hc + c] / float(a.hc))) : 0.0f;
    float ss = 0.0f;
    for (uint d = tid; d < n; d += 256) {
        float v = r[d];
        if (a.apply) {
            v = fma(bo[t * n + d], g, v);
            r[d] = v;
        }
        ss = fma(v, v, ss);
    }
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rs = rsqrt(tot / float(n) + a.eps);
    device float* o = xn + (t * a.hc + c) * n;
    device const float* w = w_norm + c * n;
    for (uint d = tid; d < n; d += 256) o[d] = r[d] * w[d] * rs;
}

// gr_norm with its loads batched: the same arithmetic, in the same order, as gr_norm (n_embd 2560: ten elements a thread).  gr_norm's
// loop stores R in place between the loads of the next elements, which the compiler cannot move past each other, so its ten
// iterations were ten dependent memory latencies (plus ten more in the second loop); here R, bo and w_norm are all loaded
// first, then summed, reduced and stored.
kernel void gr_norm2(device float* R [[buffer(0)]], device const float* bo [[buffer(1)]],
                     device const float* inj [[buffer(2)]], device const float* w_norm [[buffer(3)]],
                     device float* xn [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int NJ = GR_NJ;
    threadgroup float part[8];
    const uint c = tg.x, t = tg.y, n = a.n_embd;
    device float* r = R + (t * a.hc + c) * n;
    device const float* b = bo + t * n;
    device const float* w = w_norm + c * n;
    float rv[NJ], wv[NJ], bv[NJ];
    for (int j = 0; j < NJ; ++j) rv[j] = r[tid + 256 * j];
    if (a.apply)
        for (int j = 0; j < NJ; ++j) bv[j] = b[tid + 256 * j];
    for (int j = 0; j < NJ; ++j) wv[j] = w[tid + 256 * j];
    const float g = a.apply ? 2.0f / (1.0f + exp(-inj[t * a.hc + c] / float(a.hc))) : 0.0f;
    float ss = 0.0f;
    for (int j = 0; j < NJ; ++j) {
        float v = rv[j];
        if (a.apply) {
            v = fma(bv[j], g, v);
            rv[j] = v;
        }
        ss = fma(v, v, ss);
    }
    if (a.apply)
        for (int j = 0; j < NJ; ++j) r[tid + 256 * j] = rv[j];
    ss = simd_sum(ss);
    if (lane == 0) part[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.0f;
    for (int i = 0; i < 8; ++i) tot += part[i];
    const float rs = rsqrt(tot / float(n) + a.eps);
    device float* o = xn + (t * a.hc + c) * n;
    for (int j = 0; j < NJ; ++j) o[tid + 256 * j] = rv[j] * wv[j] * rs;
}

// rows: 0 .. hc_lr - 1 = w_down, hc_lr .. hc_lr + hc - 1 = w_inject (both bf16 rows of hc * n_embd).
// SG simdgroups split the row's units KS ways; LPR = 32 (a simdgroup per row); RS = SG / KS rows per threadgroup.
// one row's K-split partial over xn (units of format F)
template <int F>
static inline void grd_acc(device const uchar* w, int nin, int ks, int KS, ushort lane, device const float* xn,
                           thread float* acc, threadgroup const uint* notab) {
    constexpr int UNIT = fmt<F>::UNIT;
    const int U = nin / UNIT, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    for (int u = u0 + lane; u < u1; u += 32) {
        float q[UNIT];
        float4 sc;
        Dec<F>::run(w, u, q, sc, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * u + k, xs + k);
            acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
        }
    }
}

// the same sums with the loads of two units in flight (units u and u + 32 decoded before either is combined): the lane order and the
// per-token addition order are grd_acc's (A then B), so every bit is the same; only the memory latencies overlap.  A lane has 1-2 units here.
template <int F>
static inline void grd_acc_p(device const uchar* w, int nin, int ks, int KS, ushort lane, device const float* xn,
                             thread float* acc, threadgroup const uint* notab) {
    constexpr int UNIT = fmt<F>::UNIT;
    const int U = nin / UNIT, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    int u = u0 + lane;
    for (; u + 32 < u1; u += 64) {
        float qa[UNIT], qb[UNIT];
        float4 sa, sb;
        Dec<F>::run(w, u, qa, sa, notab);
        Dec<F>::run(w, u + 32, qb, sb, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xa[UNIT], xb[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * u + k, xa + k);
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * (u + 32) + k, xb + k);
            acc[t] += unit_combine<UNIT>(qa, sa, xa, xsum);
            acc[t] += unit_combine<UNIT>(qb, sb, xb, xsum);
        }
    }
    for (; u < u1; u += 32) {
        float q[UNIT];
        float4 sc;
        Dec<F>::run(w, u, q, sc, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(xn + t * nin + UNIT * u + k, xs + k);
            acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
        }
    }
}

// FI: the inject rows' format (the Unsloth files: Q8_0 down, F32 inject); FI = F is the original kernel
template <int SG, int KS, int F, int FI, int PF = 0>
kernel void gr_down_f(device const uchar* w_down [[buffer(0)]], device const uchar* w_inject [[buffer(1)]],
                    device const float* xn [[buffer(2)]], device float* lo [[buffer(3)]],
                    device float* inject [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                    uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                    ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int RS = SG / KS;
    threadgroup float red[KS * RS * 8];
    threadgroup uint notab[1];
    const int ks = sg / RS, rs = sg % RS;
    const int row = int(tg.x) * RS + rs;
    const int nrows = int(a.hc_lr + a.hc);
    const int rr = min(row, nrows - 1);
    const int nin = int(a.hc * a.n_embd);
    const uint rb = uint(nin / fmt<F>::QK * fmt<F>::BB), rbi = uint(nin / fmt<FI>::QK * fmt<FI>::BB);
    float acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (PF) {
        if (rr < int(a.hc_lr)) grd_acc_p<F>(w_down + ulong(rr) * rb, nin, ks, KS, lane, xn, acc, notab);
        else grd_acc_p<FI>(w_inject + ulong(rr - int(a.hc_lr)) * rbi, nin, ks, KS, lane, xn, acc, notab);
    } else {
        if (rr < int(a.hc_lr)) grd_acc<F>(w_down + ulong(rr) * rb, nin, ks, KS, lane, xn, acc, notab);
        else grd_acc<FI>(w_inject + ulong(rr - int(a.hc_lr)) * rbi, nin, ks, KS, lane, xn, acc, notab);
    }
    for (int t = 0; t < GR_NTOK; ++t) {
        const float v = simd_sum(acc[t]);
        if (lane == 0) red[(ks * RS + rs) * 8 + t] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0 && lane < GR_NTOK && row < nrows) {
        const int t = lane;
        float v = 0.0f;
        for (int k = 0; k < KS; ++k) v += red[(k * RS + rs) * 8 + t];
        if (row < int(a.hc_lr)) {
            const float z = v / float(a.hc);
            lo[t * int(a.hc_lr) + row] = z / (1.0f + exp(-z));
        } else {
            inject[t * int(a.hc) + row - int(a.hc_lr)] = v;
        }
    }
}

// A threadgroup owns 16 consecutive d for all hc = 4 streams: 8 simdgroups, simdgroup s -> stream s / 2 and
// d0 + 8 (s % 2) .. + 8; LPR = 4 lanes per row (320 = 20 units of 16, 5 per lane).
// XP: [4 kinds][n_tok][n] then S16 [n_tok][n / 16] (units.metal's xprep layout).
template <int F, int PF = 0>
kernel void gr_up_f(device const uchar* w_up [[buffer(0)]], device const float* lo [[buffer(1)]],
                  device const float* xn [[buffer(2)]], device float* xp [[buffer(3)]],
                  constant GrArgs& a [[buffer(4)]],
                  uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                  ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float gate[8][4][16];
    threadgroup float msum[8][16];
    threadgroup uint notab[1];
    const int n = int(a.n_embd), c = sg >> 1, dl = 8 * (sg & 1) + lane / 4, li = lane & 3;
    const int d = int(tg.x) * 16 + dl;
    constexpr int UNIT = fmt<F>::UNIT;
    device const uchar* w = w_up + ulong(c * n + d) * (a.hc_lr / fmt<F>::QK * fmt<F>::BB);
    const int U = int(a.hc_lr) / UNIT;
    float acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (PF) {
        // up to three units (U = 10 over 4 lanes) decoded before the first is combined; the per-token order is u = li, li + 4, li + 8
        constexpr int NU = GR_NU;
        float q[NU][UNIT];
        float4 sc[NU];
        for (int j = 0; j < NU; ++j)
            if (li + 4 * j < U) Dec<F>::run(w, li + 4 * j, q[j], sc[j], notab);
        for (int t = 0; t < GR_NTOK; ++t)
            for (int j = 0; j < NU; ++j)
                if (li + 4 * j < U) {
                    float xs[UNIT], xsum[2] = {0.0f, 0.0f};
                    for (int k = 0; k < UNIT; k += 16) load16(lo + t * int(a.hc_lr) + UNIT * (li + 4 * j) + k, xs + k);
                    acc[t] += unit_combine<UNIT>(q[j], sc[j], xs, xsum);
                }
    } else
    for (int u = li; u < U; u += 4) {
        float q[UNIT];
        float4 sc;
        Dec<F>::run(w, u, q, sc, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(lo + t * int(a.hc_lr) + UNIT * u + k, xs + k);
            acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
        }
    }
    for (int t = 0; t < GR_NTOK; ++t) {
        const float v = lane_sum<4>(acc[t]);
        if (li == 0) gate[t][c][dl] = 1.0f / (1.0f + exp(-v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 16 threads per token: thread j -> d0 + j
    const int t = tid / 16, j = tid & 15;
    if (t < GR_NTOK) {
        const int dd = int(tg.x) * 16 + j;
        const int hc = int(a.hc);
        float m = 0.0f;
        for (int cc = 0; cc < hc; ++cc) m = fma(xn[(t * hc + cc) * n + dd], gate[t][cc][j], m);
        m = m / float(hc);
        const uint plane = a.n_tok * uint(n);
        device float* raw = xp + t * n + dd;
        const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f,
                              0.00006103515625f};
        const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
        raw[0] = m;
        if (xh16) put_x16(xp, plane, t * n + dd, j, m);
        if (!gr_raw_only) {
            raw[plane] = m * q2s[j & 7];
            raw[2 * plane] = m * p4s[j & 3];
            raw[3 * plane] = (j & 1) ? m * 0.00390625f : m;
            msum[t][j] = m;
        }
    }
    if (!gr_raw_only) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < GR_NTOK && j == 0) {
            // the per-16 sum in xprep's order (even and odd partial sums, then added)
            float s0 = 0.0f, s1 = 0.0f;
            for (int k = 0; k < 16; k += 2) { s0 += msum[t][k]; s1 += msum[t][k + 1]; }
            xp[4 * a.n_tok * uint(n) + t * (n / 16) + tg.x] = s0 + s1;
        }
    }
}

// ---- K5 (b): the read without its norm dispatch (upstream CUDA's q4_hc k_hc_nd: every down threadgroup recomputes the RMS) ------
// gr_downn: gr_down with xn formed on the fly from R, bo, the previous inject and w_norm.  Phase 1 is gr_norm2's reduction, thread
// for thread (256 threads: thread tid sums its NJ elements d = tid + 256 j with fma in j order after the apply fma, simd_sum, the
// 8 simdgroup partials added in order), for every (token, stream); phase 2 is grd_acc with xn[i] = (R'[i] * w[i]) * rs formed in
// registers, R' = fma(bo, g, R) as gr_norm2 (apply) - the values gr_norm2 would have written, so lo / inject are bitwise.  R is
// NOT written here (other threadgroups still read it): gr_upn writes R'.  Threadgroup 0 writes rs (rsb[t * hc + c]) for gr_upn.
// Buffers 0..5 as gr_down (2 = R instead of xn), 6 bo, 7 inj (the previous write's inject, gr_norm's buffer 2), 8 w_norm, 9 rsb.
struct GrnTG { float g[8][4], rs[8][4], part[8][4][8]; };

template <int F>
static inline void grd_acc_n(device const uchar* w, int nin, int n, int ks, int KS, ushort lane, device const float* R,
                             device const float* bo, device const float* wn, bool apply, threadgroup const GrnTG& sh,
                             thread float* acc, threadgroup const uint* notab) {
    constexpr int UNIT = fmt<F>::UNIT;
    const int U = nin / UNIT, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    for (int u = u0 + lane; u < u1; u += 32) {
        float q[UNIT];
        float4 sc;
        Dec<F>::run(w, u, q, sc, notab);
        const int i0 = UNIT * u, c = i0 / n, d0 = i0 - c * n;
        float wv[UNIT];
        for (int k = 0; k < UNIT; k += 16) load16(wn + i0 + k, wv + k);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(R + t * nin + i0 + k, xs + k);
            const float g = sh.g[t][c], rs = sh.rs[t][c];
            if (apply) {
                float bv[UNIT];
                for (int k = 0; k < UNIT; k += 16) load16(bo + t * n + d0 + k, bv + k);
                for (int k = 0; k < UNIT; ++k) xs[k] = fma(bv[k], g, xs[k]);
            }
            for (int k = 0; k < UNIT; ++k) xs[k] = xs[k] * wv[k] * rs;
            acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
        }
    }
}

template <int F, int FI>
kernel void gr_downn_f(device const uchar* w_down [[buffer(0)]], device const uchar* w_inject [[buffer(1)]],
                       device const float* R [[buffer(2)]], device float* lo [[buffer(3)]],
                       device float* inject [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                       device const float* bo [[buffer(6)]], device const float* inj [[buffer(7)]],
                       device const float* w_norm [[buffer(8)]], device float* rsb [[buffer(9)]],
                       uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    constexpr int SG = 8, KS = 8, RS = SG / KS, NJ = GR_NJ;
    threadgroup float red[KS * RS * 8];
    threadgroup uint notab[1];
    threadgroup GrnTG sh;
    const int n = int(a.n_embd), hc = int(a.hc), nin = hc * n;
    const bool apply = a.apply != 0;
    // phase 1: gr_norm2's sums of every (token, stream)
    for (int t = 0; t < GR_NTOK; ++t) {
        float bv[NJ];
        if (apply)
            for (int j = 0; j < NJ; ++j) bv[j] = bo[t * n + tid + 256 * j];
        for (int c = 0; c < hc; ++c) {
            device const float* r = R + (t * hc + c) * n;
            const float g = apply ? 2.0f / (1.0f + exp(-inj[t * hc + c] / float(a.hc))) : 0.0f;
            float ss = 0.0f;
            for (int j = 0; j < NJ; ++j) {
                float v = r[tid + 256 * j];
                if (apply) v = fma(bv[j], g, v);
                ss = fma(v, v, ss);
            }
            ss = simd_sum(ss);
            if (lane == 0) sh.part[t][c][sg] = ss;
            if (tid == 0) sh.g[t][c] = g;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < uint(GR_NTOK * hc)) {
        const int t = tid / hc, c = tid % hc;
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sh.part[t][c][i];
        const float rs = rsqrt(tot / float(n) + a.eps);
        sh.rs[t][c] = rs;
        if (tg.x == 0) rsb[t * hc + c] = rs;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // phase 2: gr_down_f's sums over xn formed in registers
    const int ks = sg / RS, rs_ = sg % RS;
    const int row = int(tg.x) * RS + rs_;
    const int nrows = int(a.hc_lr + a.hc);
    const int rr = min(row, nrows - 1);
    const uint rb = uint(nin / fmt<F>::QK * fmt<F>::BB), rbi = uint(nin / fmt<FI>::QK * fmt<FI>::BB);
    float acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (rr < int(a.hc_lr)) grd_acc_n<F>(w_down + ulong(rr) * rb, nin, n, ks, KS, lane, R, bo, w_norm, apply, sh, acc, notab);
    else grd_acc_n<FI>(w_inject + ulong(rr - int(a.hc_lr)) * rbi, nin, n, ks, KS, lane, R, bo, w_norm, apply, sh, acc, notab);
    for (int t = 0; t < GR_NTOK; ++t) {
        const float v = simd_sum(acc[t]);
        if (lane == 0) red[(ks * RS + rs_) * 8 + t] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (ks == 0 && lane < GR_NTOK && row < nrows) {
        const int t = lane;
        float v = 0.0f;
        for (int k = 0; k < KS; ++k) v += red[(k * RS + rs_) * 8 + t];
        if (row < int(a.hc_lr)) {
            const float z = v / float(a.hc);
            lo[t * int(a.hc_lr) + row] = z / (1.0f + exp(-z));
        } else {
            inject[t * int(a.hc) + row - int(a.hc_lr)] = v;
        }
    }
}

// gr_upn: gr_up_f (PF 0) with xn formed from R, bo, inj, w_norm and gr_downn's rs, and R' written back (apply): each
// (token, stream, d) by the one thread that forms it.  Buffers 0..4 as gr_up (2 = R instead of xn), 5 bo, 6 inj, 7 w_norm, 8 rsb.
template <int F>
kernel void gr_upn_f(device const uchar* w_up [[buffer(0)]], device const float* lo [[buffer(1)]],
                     device float* R [[buffer(2)]], device float* xp [[buffer(3)]],
                     constant GrArgs& a [[buffer(4)]], device const float* bo [[buffer(5)]], device const float* inj [[buffer(6)]],
                     device const float* w_norm [[buffer(7)]], device const float* rsb [[buffer(8)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort sg [[simdgroup_index_in_threadgroup]],
                     ushort lane [[thread_index_in_simdgroup]], ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float gate[8][4][16];
    threadgroup float msum[8][16];
    threadgroup uint notab[1];
    const int n = int(a.n_embd), c = sg >> 1, dl = 8 * (sg & 1) + lane / 4, li = lane & 3;
    const int d = int(tg.x) * 16 + dl;
    constexpr int UNIT = fmt<F>::UNIT;
    device const uchar* w = w_up + ulong(c * n + d) * (a.hc_lr / fmt<F>::QK * fmt<F>::BB);
    const int U = int(a.hc_lr) / UNIT;
    float acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int u = li; u < U; u += 4) {
        float q[UNIT];
        float4 sc;
        Dec<F>::run(w, u, q, sc, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) load16(lo + t * int(a.hc_lr) + UNIT * u + k, xs + k);
            acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
        }
    }
    for (int t = 0; t < GR_NTOK; ++t) {
        const float v = lane_sum<4>(acc[t]);
        if (li == 0) gate[t][c][dl] = 1.0f / (1.0f + exp(-v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int t = tid / 16, j = tid & 15;
    if (t < GR_NTOK) {
        const int dd = int(tg.x) * 16 + j;
        const int hc = int(a.hc);
        float m = 0.0f;
        for (int cc = 0; cc < hc; ++cc) {
            device float* r = R + (t * hc + cc) * n + dd;
            float v = *r;
            if (a.apply) {
                const float g = 2.0f / (1.0f + exp(-inj[t * hc + cc] / float(a.hc)));
                v = fma(bo[t * n + dd], g, v);
                *r = v;
            }
            const float x = v * w_norm[cc * n + dd] * rsb[t * hc + cc];
            m = fma(x, gate[t][cc][j], m);
        }
        m = m / float(hc);
        const uint plane = a.n_tok * uint(n);
        device float* raw = xp + t * n + dd;
        const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f,
                              0.00006103515625f};
        const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
        raw[0] = m;
        if (xh16) put_x16(xp, plane, t * n + dd, j, m);
        if (!gr_raw_only) {
            raw[plane] = m * q2s[j & 7];
            raw[2 * plane] = m * p4s[j & 3];
            raw[3 * plane] = (j & 1) ? m * 0.00390625f : m;
            msum[t][j] = m;
        }
    }
    if (!gr_raw_only) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (t < GR_NTOK && j == 0) {
            float s0 = 0.0f, s1 = 0.0f;
            for (int k = 0; k < 16; k += 2) { s0 += msum[t][k]; s1 += msum[t][k + 1]; }
            xp[4 * a.n_tok * uint(n) + t * (n / 16) + tg.x] = s0 + s1;
        }
    }
}
template [[host_name("gr_downn_q8")]] kernel decltype(gr_downn_f<T_Q8_0, T_Q8_0>) gr_downn_f<T_Q8_0, T_Q8_0>;
template [[host_name("gr_downn_q8f")]] kernel decltype(gr_downn_f<T_Q8_0, T_F32>) gr_downn_f<T_Q8_0, T_F32>;
template [[host_name("gr_downn_bf16")]] kernel decltype(gr_downn_f<T_BF16, T_BF16>) gr_downn_f<T_BF16, T_BF16>;
template [[host_name("gr_downn_bf16f")]] kernel decltype(gr_downn_f<T_BF16, T_F32>) gr_downn_f<T_BF16, T_F32>;
template [[host_name("gr_upn_q8")]] kernel decltype(gr_upn_f<T_Q8_0>) gr_upn_f<T_Q8_0>;
template [[host_name("gr_upn")]] kernel decltype(gr_upn_f<T_BF16>) gr_upn_f<T_BF16>;

#define GRD(S, K) template [[host_name("gr_down_" #S "_" #K)]] kernel decltype(gr_down_f<S, K, T_BF16, T_BF16>) gr_down_f<S, K, T_BF16, T_BF16>; \
    template [[host_name("gr_down_bf16f_" #S "_" #K)]] kernel decltype(gr_down_f<S, K, T_BF16, T_F32>) gr_down_f<S, K, T_BF16, T_F32>; \
    template [[host_name("gr_down_q8_" #S "_" #K)]] kernel decltype(gr_down_f<S, K, T_Q8_0, T_Q8_0>) gr_down_f<S, K, T_Q8_0, T_Q8_0>; \
    template [[host_name("gr_down_q8f_" #S "_" #K)]] kernel decltype(gr_down_f<S, K, T_Q8_0, T_F32>) gr_down_f<S, K, T_Q8_0, T_F32>;
GRD(8, 8) GRD(8, 4) GRD(4, 4) GRD(4, 2) GRD(16, 16) GRD(16, 8)
template [[host_name("gr_up")]] kernel decltype(gr_up_f<T_BF16>) gr_up_f<T_BF16>;
template [[host_name("gr_up_q8")]] kernel decltype(gr_up_f<T_Q8_0>) gr_up_f<T_Q8_0>;
// the prefetching variants (the engine's default; STRATA_METAL_HCLD=0 keeps the originals above)
template [[host_name("gr_downp_q8_8_8")]] kernel decltype(gr_down_f<8, 8, T_Q8_0, T_Q8_0, 1>) gr_down_f<8, 8, T_Q8_0, T_Q8_0, 1>;
template [[host_name("gr_downp_q8f_8_8")]] kernel decltype(gr_down_f<8, 8, T_Q8_0, T_F32, 1>) gr_down_f<8, 8, T_Q8_0, T_F32, 1>;
template [[host_name("gr_downp_bf16f_8_8")]] kernel decltype(gr_down_f<8, 8, T_BF16, T_F32, 1>) gr_down_f<8, 8, T_BF16, T_F32, 1>;
template [[host_name("gr_upp_q8")]] kernel decltype(gr_up_f<T_Q8_0, 1>) gr_up_f<T_Q8_0, 1>;
