// metal/kernels/hc_persist.metal - phase A prototype: the hyper-connection read (gr.metal: gr_norm2 -> gr_down_f<8,8,F,FI> ->
// gr_up_f<F>) as ONE persistent dispatch.  P resident threadgroups of 256 threads loop over the three kernels' own
// threadgroup grids ("virtual threadgroups") and meet at an in-kernel grid barrier between the phases instead of at a
// dispatch boundary.  Every virtual threadgroup runs exactly the source kernel's arithmetic in the same order, so the
// outputs are bitwise the source kernels' (tests/fused_probe.cpp hc checks it).
//
// The buffers one phase writes and a later phase reads on another core (R, xn, lo) are coherent(device): the GPU's
// per-core caches are not coherent with each other inside one dispatch (upstream gridbar_bench saw stale data without it).
//
// Compiled after quant.metal, units.metal and gr.metal (their Dec / fmt / unit_combine / lane_sum / GrArgs / GR_NTOK / GR_NJ).

#define HCP_LIMIT 2000000u

typedef device coherent(device) float* cfp;

static inline void ld16c(cfp p, thread float* xs) {
    device coherent(device) float4* v = (device coherent(device) float4*) p;
    for (int j = 0; j < 4; ++j) {
        const float4 a = v[j];
        xs[4 * j] = a.x;
        xs[4 * j + 1] = a.y;
        xs[4 * j + 2] = a.z;
        xs[4 * j + 3] = a.w;
    }
}

static inline bool hcp_sync(device atomic_uint* bar, uint target, ushort tid, threadgroup uint* ok) {
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_fetch_add_explicit(bar, 1u, memory_order_relaxed);
        uint it = 0;
        while (atomic_load_explicit(bar, memory_order_relaxed) < target && ++it < HCP_LIMIT) {}
        *ok = it < HCP_LIMIT ? 1u : 0u;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device);
    return *ok != 0;
}

// ---- gr_norm2's body for virtual threadgroup (c, t)
static inline void hcp_norm2(cfp R, device const float* bo, device const float* inj, device const float* w_norm, cfp xn,
                             constant GrArgs& a, uint c, uint t, ushort tid, ushort sg, ushort lane, threadgroup float* part) {
    constexpr int NJ = GR_NJ;
    const uint n = a.n_embd;
    cfp r = R + (t * a.hc + c) * n;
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
    cfp o = xn + (t * a.hc + c) * n;
    for (int j = 0; j < NJ; ++j) o[tid + 256 * j] = rv[j] * wv[j] * rs;
    threadgroup_barrier(mem_flags::mem_threadgroup);   // (part[] is reused by the next virtual threadgroup)
}

// grd_acc with coherent xn (same lane order, same per-token addition order)
template <int F>
static inline void hcp_grd_acc(device const uchar* w, int nin, int ks, int KS, ushort lane, cfp xn, thread float* acc,
                               threadgroup const uint* notab) {
    constexpr int UNIT = fmt<F>::UNIT;
    const int U = nin / UNIT, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    for (int u = u0 + lane; u < u1; u += 32) {
        float q[UNIT];
        float4 sc;
        Dec<F>::run(w, u, q, sc, notab);
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int k = 0; k < UNIT; k += 16) ld16c(xn + t * nin + UNIT * u + k, xs + k);
            acc[t] += unit_combine<UNIT>(q, sc, xs, xsum);
        }
    }
}

// ---- gr_down_f<SG = 8, KS = 8, F, FI>'s body for virtual threadgroup vx (one row a threadgroup)
template <int F, int FI>
static inline void hcp_down(device const uchar* w_down, device const uchar* w_inject, cfp xn, cfp lo, device float* inject,
                            constant GrArgs& a, uint vx, ushort sg, ushort lane, threadgroup float* red, threadgroup uint* notab) {
    constexpr int KS = 8, RS = 1;
    const int ks = sg / RS, rs = sg % RS;
    const int row = int(vx) * RS + rs;
    const int nrows = int(a.hc_lr + a.hc);
    const int rr = min(row, nrows - 1);
    const int nin = int(a.hc * a.n_embd);
    const uint rb = uint(nin / fmt<F>::QK * fmt<F>::BB), rbi = uint(nin / fmt<FI>::QK * fmt<FI>::BB);
    float acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (rr < int(a.hc_lr)) hcp_grd_acc<F>(w_down + ulong(rr) * rb, nin, ks, KS, lane, xn, acc, notab);
    else hcp_grd_acc<FI>(w_inject + ulong(rr - int(a.hc_lr)) * rbi, nin, ks, KS, lane, xn, acc, notab);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---- gr_up_f<F>'s body (no prefetch, no half planes) for virtual threadgroup vx
template <int F>
static inline void hcp_up(device const uchar* w_up, cfp lo, cfp xn, device float* xp, constant GrArgs& a, uint vx,
                          ushort sg, ushort lane, ushort tid, threadgroup float (*gate)[4][16], threadgroup float (*msum)[16],
                          threadgroup uint* notab) {
    const int n = int(a.n_embd), c = sg >> 1, dl = 8 * (sg & 1) + lane / 4, li = lane & 3;
    const int d = int(vx) * 16 + dl;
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
            for (int k = 0; k < UNIT; k += 16) ld16c(lo + t * int(a.hc_lr) + UNIT * u + k, xs + k);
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
        const int dd = int(vx) * 16 + j;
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
        raw[plane] = m * q2s[j & 7];
        raw[2 * plane] = m * p4s[j & 3];
        raw[3 * plane] = (j & 1) ? m * 0.00390625f : m;
        msum[t][j] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < GR_NTOK && j == 0) {
        float s0 = 0.0f, s1 = 0.0f;
        for (int k = 0; k < 16; k += 2) { s0 += msum[t][k]; s1 += msum[t][k + 1]; }
        xp[4 * a.n_tok * uint(n) + t * (n / 16) + vx] = s0 + s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// One or more HC reads in one dispatch.  Read r uses weight set (set0 + r) % nsets: w_down at set * stride, then the
// inject rows, w_up and w_norm at the given offsets inside the set.  The up phase's plane stride is a.n_tok (as the
// engine's d3, MAXT); the norm / down phases use GR_NTOK tokens.  bar[0] must be 0 at the start.
struct HcpArgs {
    uint nreads, set0, nsets, stride;   // stride in bytes
    uint o_inj, o_up, o_norm, pad;
};
template <int F, int FI>
kernel void hc_persist(device const uchar* W [[buffer(0)]], device float* Rp [[buffer(1)]], device const float* bo [[buffer(2)]],
                       device const float* inj [[buffer(3)]], device float* xnp [[buffer(4)]], device float* lop [[buffer(5)]],
                       device float* injo [[buffer(6)]], device float* xp [[buffer(7)]], device atomic_uint* bar [[buffer(8)]],
                       constant GrArgs& a [[buffer(9)]], constant GrArgs& au [[buffer(10)]], constant HcpArgs& h [[buffer(11)]],
                       uint tgx [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]],
                       ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                       ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    threadgroup float red[64];
    threadgroup float gate[8][4][16];
    threadgroup float msum[8][16];
    threadgroup uint notab[1];
    threadgroup uint ok;
    cfp R = (cfp) Rp, xn = (cfp) xnp, lo = (cfp) lop;
    uint k = 0;   // grid barriers passed
    const uint n_norm = a.hc * uint(GR_NTOK), n_down = a.hc_lr + a.hc, n_up = a.n_embd / 16;
    for (uint r = 0; r < h.nreads; ++r) {
        device const uchar* ws = W + ulong((h.set0 + r) % h.nsets) * h.stride;
        if (r > 0 && !hcp_sync(bar, (++k) * ntg, tid, &ok)) return;   // the previous read's up phase still reads xn
        for (uint v = tgx; v < n_norm; v += ntg)
            hcp_norm2(R, bo, inj, (device const float*) (ws + h.o_norm), xn, a, v % a.hc, v / a.hc, tid, sg, lane, part);
        if (!hcp_sync(bar, (++k) * ntg, tid, &ok)) return;
        for (uint v = tgx; v < n_down; v += ntg)
            hcp_down<F, FI>(ws, ws + h.o_inj, xn, lo, injo, a, v, sg, lane, red, notab);
        if (!hcp_sync(bar, (++k) * ntg, tid, &ok)) return;
        for (uint v = tgx; v < n_up; v += ntg)
            hcp_up<F>(ws + h.o_up, lo, xn, xp, au, v, sg, lane, tid, gate, msum, notab);
    }
}
template [[host_name("hc_persist_q8")]] kernel decltype(hc_persist<T_Q8_0, T_Q8_0>) hc_persist<T_Q8_0, T_Q8_0>;
template [[host_name("hc_persist_q8f")]] kernel decltype(hc_persist<T_Q8_0, T_F32>) hc_persist<T_Q8_0, T_F32>;

// ================================================================================================================
// Weight prefetch across the dependency.  A decode GEMV's weights do not depend on the phase before it, only its x
// does: decode the weight units a lane will use BEFORE waiting for the previous phase, combine them with x after.
// The decode and the per-token combine order are the source kernels' (bitwise the same results).
struct Pre { float q[2][32]; float4 sc[2]; };

template <int F>
static inline void pre_rows(device const uchar* w, int nin, int ks, int KS, ushort lane, thread Pre& p, threadgroup const uint* notab) {
    constexpr int UNIT = fmt<F>::UNIT;
    const int U = nin / UNIT, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    // two fixed slots (no dynamic index into p: it must stay in registers)
    if (u0 + lane < u1) Dec<F>::run(w, u0 + lane, p.q[0], p.sc[0], notab);
    if (u0 + lane + 32 < u1) Dec<F>::run(w, u0 + lane + 32, p.q[1], p.sc[1], notab);
}
template <int F>
static inline void pre_combine(int nin, int ks, int KS, ushort lane, cfp xn, thread float* acc, thread const Pre& p) {
    constexpr int UNIT = fmt<F>::UNIT;
    const int U = nin / UNIT, u0 = ks * U / KS, u1 = (ks + 1) * U / KS;
    if (u0 + lane < u1) {
        const int u = u0 + lane;
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int kk = 0; kk < UNIT; kk += 16) ld16c(xn + t * nin + UNIT * u + kk, xs + kk);
            acc[t] += unit_combine<UNIT>(p.q[0], p.sc[0], xs, xsum);
        }
    }
    if (u0 + lane + 32 < u1) {
        const int u = u0 + lane + 32;
        for (int t = 0; t < GR_NTOK; ++t) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int kk = 0; kk < UNIT; kk += 16) ld16c(xn + t * nin + UNIT * u + kk, xs + kk);
            acc[t] += unit_combine<UNIT>(p.q[1], p.sc[1], xs, xsum);
        }
    }
}
// gr_down's row for virtual threadgroup vx: its units (at most 2 a lane at this shape: 1 for Q8_0, 2 for F32 inject rows)
template <int F, int FI>
static inline void hcp_down_pre(device const uchar* w_down, device const uchar* w_inject, constant GrArgs& a, uint vx, ushort sg,
                                ushort lane, thread Pre& p, threadgroup uint* notab) {
    const int nrows = int(a.hc_lr + a.hc), rr = min(int(vx), nrows - 1), nin = int(a.hc * a.n_embd);
    const uint rb = uint(nin / fmt<F>::QK * fmt<F>::BB), rbi = uint(nin / fmt<FI>::QK * fmt<FI>::BB);
    if (rr < int(a.hc_lr)) pre_rows<F>(w_down + ulong(rr) * rb, nin, sg, 8, lane, p, notab);
    else pre_rows<FI>(w_inject + ulong(rr - int(a.hc_lr)) * rbi, nin, sg, 8, lane, p, notab);
}
template <int F, int FI>
static inline void hcp_down_post(cfp xn, cfp lo, device float* inject, constant GrArgs& a, uint vx, ushort sg, ushort lane,
                                 thread const Pre& p, threadgroup float* red) {
    constexpr int KS = 8, RS = 1;
    const int ks = sg, rs = 0, row = int(vx), nrows = int(a.hc_lr + a.hc), rr = min(row, nrows - 1), nin = int(a.hc * a.n_embd);
    float acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    if (rr < int(a.hc_lr)) pre_combine<F>(nin, ks, KS, lane, xn, acc, p);
    else pre_combine<FI>(nin, ks, KS, lane, xn, acc, p);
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
    threadgroup_barrier(mem_flags::mem_threadgroup);
}
// gr_up's units for virtual threadgroup vx (2 a lane at this shape: U = 8 units of 32, 4 lanes a row)
template <int F>
static inline void hcp_up_pre(device const uchar* w_up, constant GrArgs& a, uint vx, ushort sg, ushort lane, thread Pre& p,
                              threadgroup uint* notab) {
    const int n = int(a.n_embd), c = sg >> 1, dl = 8 * (sg & 1) + lane / 4, li = lane & 3, d = int(vx) * 16 + dl;
    device const uchar* w = w_up + ulong(c * n + d) * (a.hc_lr / fmt<F>::QK * fmt<F>::BB);
    const int U = int(a.hc_lr) / fmt<F>::UNIT;
    if (li < U) Dec<F>::run(w, li, p.q[0], p.sc[0], notab);
    if (li + 4 < U) Dec<F>::run(w, li + 4, p.q[1], p.sc[1], notab);
}
template <int F>
static inline void hcp_up_post(cfp lo, cfp xn, device float* xp, constant GrArgs& a, uint vx, ushort sg, ushort lane, ushort tid,
                               thread const Pre& p, threadgroup float (*gate)[4][16], threadgroup float (*msum)[16]) {
    const int n = int(a.n_embd), c = sg >> 1, dl = 8 * (sg & 1) + lane / 4, li = lane & 3;
    constexpr int UNIT = fmt<F>::UNIT;
    const int U = int(a.hc_lr) / UNIT;
    float acc[8];
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int t = 0; t < GR_NTOK; ++t) {   // (u = li, then li + 4: the source kernel's unit order within each token)
        if (li < U) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int kk = 0; kk < UNIT; kk += 16) ld16c(lo + t * int(a.hc_lr) + UNIT * li + kk, xs + kk);
            acc[t] += unit_combine<UNIT>(p.q[0], p.sc[0], xs, xsum);
        }
        if (li + 4 < U) {
            float xs[UNIT], xsum[2] = {0.0f, 0.0f};
            for (int kk = 0; kk < UNIT; kk += 16) ld16c(lo + t * int(a.hc_lr) + UNIT * (li + 4) + kk, xs + kk);
            acc[t] += unit_combine<UNIT>(p.q[1], p.sc[1], xs, xsum);
        }
    }
    for (int t = 0; t < GR_NTOK; ++t) {
        const float v = lane_sum<4>(acc[t]);
        if (li == 0) gate[t][c][dl] = 1.0f / (1.0f + exp(-v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const int t = tid / 16, j = tid & 15;
    if (t < GR_NTOK) {
        const int dd = int(vx) * 16 + j;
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
        raw[plane] = m * q2s[j & 7];
        raw[2 * plane] = m * p4s[j & 3];
        raw[3 * plane] = (j & 1) ? m * 0.00390625f : m;
        msum[t][j] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < GR_NTOK && j == 0) {
        float s0 = 0.0f, s1 = 0.0f;
        for (int k2 = 0; k2 < 16; k2 += 2) { s0 += msum[t][k2]; s1 += msum[t][k2 + 1]; }
        xp[4 * a.n_tok * uint(n) + t * (n / 16) + vx] = s0 + s1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// (a) the persistent read with the weights of each phase decoded before its grid barrier (P >= 260: one virtual threadgroup
// a physical one per phase; a threadgroup with no virtual threadgroup in a phase only takes part in the barriers)
template <int F, int FI>
kernel void hc_persist_pre(device const uchar* W [[buffer(0)]], device float* Rp [[buffer(1)]], device const float* bo [[buffer(2)]],
                           device const float* inj [[buffer(3)]], device float* xnp [[buffer(4)]], device float* lop [[buffer(5)]],
                           device float* injo [[buffer(6)]], device float* xp [[buffer(7)]], device atomic_uint* bar [[buffer(8)]],
                           constant GrArgs& a [[buffer(9)]], constant GrArgs& au [[buffer(10)]], constant HcpArgs& h [[buffer(11)]],
                           uint tgx [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]],
                           ushort tid [[thread_index_in_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    threadgroup float red[64];
    threadgroup float gate[8][4][16];
    threadgroup float msum[8][16];
    threadgroup uint notab[1];
    threadgroup uint ok;
    cfp R = (cfp) Rp, xn = (cfp) xnp, lo = (cfp) lop;
    uint k = 0;
    const uint n_norm = a.hc * uint(GR_NTOK), n_down = a.hc_lr + a.hc, n_up = a.n_embd / 16;
    for (uint r = 0; r < h.nreads; ++r) {
        device const uchar* ws = W + ulong((h.set0 + r) % h.nsets) * h.stride;
        Pre pd, pu;
        if (tgx < n_down) hcp_down_pre<F, FI>(ws, ws + h.o_inj, a, tgx, sg, lane, pd, notab);
        if (r > 0 && !hcp_sync(bar, (++k) * ntg, tid, &ok)) return;
        for (uint v = tgx; v < n_norm; v += ntg)
            hcp_norm2(R, bo, inj, (device const float*) (ws + h.o_norm), xn, a, v % a.hc, v / a.hc, tid, sg, lane, part);
        if (tgx < n_up) hcp_up_pre<F>(ws + h.o_up, au, tgx, sg, lane, pu, notab);
        if (!hcp_sync(bar, (++k) * ntg, tid, &ok)) return;
        if (tgx < n_down) hcp_down_post<F, FI>(xn, lo, injo, a, tgx, sg, lane, pd, red);
        if (!hcp_sync(bar, (++k) * ntg, tid, &ok)) return;
        if (tgx < n_up) hcp_up_post<F>(lo, xn, xp, au, tgx, sg, lane, tid, pu, gate, msum);
    }
}
template [[host_name("hc_persist_pre_q8")]] kernel decltype(hc_persist_pre<T_Q8_0, T_Q8_0>) hc_persist_pre<T_Q8_0, T_Q8_0>;
template [[host_name("hc_persist_pre_q8f")]] kernel decltype(hc_persist_pre<T_Q8_0, T_F32>) hc_persist_pre<T_Q8_0, T_F32>;

// (b) three dispatches with no barrier between them: each decodes its weights first, then waits (bounded spin) for the
// previous kernel's completion counter (device atomic, coherent data); the next read is behind an ordinary barrier.
// cnt[0]: norm threadgroups done, cnt[1]: down threadgroups done
static inline bool wait_count(device atomic_uint* c, uint want, ushort tid, threadgroup uint* ok) {
    if (tid == 0) {
        uint it = 0;
        // back off between polls (a few hundred cycles of ALU): hundreds of waiting threadgroups polling one atomic slow the producers
        uint x = it;
        while (atomic_load_explicit(c, memory_order_relaxed) < want && ++it < HCP_LIMIT)
            for (int i = 0; i < 64; ++i) x = x * 1664525u + 1013904223u;
        *ok = (it < HCP_LIMIT || x == 7u) ? 1u : 0u;
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device);
    return *ok != 0;
}
static inline void signal_count(device atomic_uint* c, ushort tid) {
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_fetch_add_explicit(c, 1u, memory_order_relaxed);
    }
}
kernel void hcf_norm(device float* Rp [[buffer(0)]], device const float* bo [[buffer(1)]], device const float* inj [[buffer(2)]],
                     device const float* w_norm [[buffer(3)]], device float* xnp [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                     device atomic_uint* cnt [[buffer(6)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float part[8];
    hcp_norm2((cfp) Rp, bo, inj, w_norm, (cfp) xnp, a, tg.x, tg.y, tid, sg, lane, part);
    signal_count(cnt, tid);
}
template <int F, int FI>
kernel void hcf_down(device const uchar* w_down [[buffer(0)]], device const uchar* w_inject [[buffer(1)]], device float* xnp [[buffer(2)]],
                     device float* lop [[buffer(3)]], device float* inject [[buffer(4)]], constant GrArgs& a [[buffer(5)]],
                     device atomic_uint* cnt [[buffer(6)]],
                     uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                     ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[64];
    threadgroup uint notab[1];
    threadgroup uint ok;
    Pre p;
    hcp_down_pre<F, FI>(w_down, w_inject, a, tg.x, sg, lane, p, notab);
    if (!wait_count(cnt, a.hc * uint(GR_NTOK), tid, &ok)) return;
    hcp_down_post<F, FI>((cfp) xnp, (cfp) lop, inject, a, tg.x, sg, lane, p, red);
    signal_count(cnt + 1, tid);
}
template [[host_name("hcf_down_q8")]] kernel decltype(hcf_down<T_Q8_0, T_Q8_0>) hcf_down<T_Q8_0, T_Q8_0>;
template [[host_name("hcf_down_q8f")]] kernel decltype(hcf_down<T_Q8_0, T_F32>) hcf_down<T_Q8_0, T_F32>;
template <int F>
kernel void hcf_up(device const uchar* w_up [[buffer(0)]], device float* lop [[buffer(1)]], device float* xnp [[buffer(2)]],
                   device float* xp [[buffer(3)]], constant GrArgs& au [[buffer(4)]], device atomic_uint* cnt [[buffer(5)]],
                   uint3 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                   ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float gate[8][4][16];
    threadgroup float msum[8][16];
    threadgroup uint notab[1];
    threadgroup uint ok;
    Pre p;
    hcp_up_pre<F>(w_up, au, tg.x, sg, lane, p, notab);
    if (!wait_count(cnt + 1, au.hc_lr + au.hc, tid, &ok)) return;
    hcp_up_post<F>((cfp) lop, (cfp) xnp, xp, au, tg.x, sg, lane, tid, p, gate, msum);
}
template [[host_name("hcf_up_q8")]] kernel decltype(hcf_up<T_Q8_0>) hcf_up<T_Q8_0>;
