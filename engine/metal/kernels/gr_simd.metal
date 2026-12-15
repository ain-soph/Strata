// metal/kernels/gr_simd.metal - Pure-SIMD hyper-connection Q8_0 kernels for decode windows (Apple Silicon M1-M5).
//
// Exploits Q8_0 4-way packed int8 loads (`packed_ushort4` -> `as_type<char4>`) without `float q[32]` register
// expansion, `NR = 2` input reuse in `gr_down_q8_nr_8_8_2`, and `threadgroup` `lo` staging in `gr_up_q8_fast_1`.

#ifndef STRATA_XH16_DECL
#define STRATA_XH16_DECL
constant bool XH16 [[function_constant(25)]];
constant bool xh16 = is_function_constant_defined(XH16) && XH16;
static inline void put_x16(device float* xp, uint plane, uint idx, uint jj, float v) {
    device half* xh = (device half*)(xp + 4 * plane + plane / 16);
    const float q2b[4] = {1.0f, 0.25f, 0.0625f, 0.015625f};
    xh[idx] = half(v);
    xh[plane + idx] = half(v * q2b[jj & 3]);
    xh[2 * plane + idx] = half((jj & 1) ? v * 0.00390625f : v);
}
#endif

constant int GR_NTOK [[function_constant(1)]];
constant bool HC_INJ_F32_C [[function_constant(38)]];
constant bool hc_inj_f32 = is_function_constant_defined(HC_INJ_F32_C) && HC_INJ_F32_C;
constant bool HC_FINAL_C [[function_constant(39)]];
constant bool hc_final = is_function_constant_defined(HC_FINAL_C) && HC_FINAL_C;

struct GrSimdArgs {
    uint n_embd;
    uint hc;
    uint hc_lr;
    uint n_tok_stride;
    uint apply;
    float eps;
};

struct Q8Blk {
    float d;
    ushort4 w[4];
};

static inline Q8Blk q8_load(device const uchar* bp) {
    Q8Blk b;
    b.d = float(*(device const half*)bp);
    device const packed_ushort4* p = (device const packed_ushort4*)(bp + 2);
    b.w[0] = p[0]; b.w[1] = p[1]; b.w[2] = p[2]; b.w[3] = p[3];
    return b;
}

static inline float4 ld4(device const float* p, uint off) { return *(device const float4*)(p + off); }
static inline float4 ld4(threadgroup const float* p, uint off) { return *(threadgroup const float4*)(p + off); }

static inline float lane_sum4(float v) {
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    return v;
}

static inline void emit_xp(device float* xp, uint n_tok_stride, uint n, uint t, uint dd, uint jj, float m) {
    const uint plane = n_tok_stride * n;
    device float* raw = xp + t * n + dd;
    const float q2s[8] = {1.0f, 0.25f, 0.0625f, 0.015625f, 0.00390625f, 0.0009765625f, 0.000244140625f, 0.00006103515625f};
    const float p4s[4] = {1.0f, 0.00390625f, 1.52587890625e-05f, 5.9604644775390625e-08f};
    raw[0] = m;
    raw[plane] = m * q2s[jj & 7u];
    raw[2u * plane] = m * p4s[jj & 3u];
    raw[3u * plane] = (jj & 1u) ? m * 0.00390625f : m;
    if (xh16) put_x16(xp, plane, t * n + dd, jj, m);
}

template <int SG, int KS, int NR>
kernel void gr_down_q8_nr(device const uchar* w_down [[buffer(0)]],
                          device const uchar* w_inject [[buffer(1)]],
                          device const float* xn [[buffer(2)]],
                          device float* lo [[buffer(3)]],
                          device float* inject [[buffer(4)]],
                          constant GrSimdArgs& a [[buffer(5)]],
                          uint3 tg [[threadgroup_position_in_grid]],
                          ushort sg [[simdgroup_index_in_threadgroup]],
                          ushort lane [[thread_index_in_simdgroup]]) {
    threadgroup float red[KS * NR * 8];
    const uint nin = a.hc * a.n_embd;
    const uint lr = a.hc_lr, hc = a.hc;
    const uint row0 = tg.x * uint(NR);
    const uint U = nin / 32u;
    const uint u0 = (uint(sg) * U) / uint(KS);
    const uint u1 = (uint(sg + 1) * U) / uint(KS);
    const uint rb_q8 = U * 34u;
    const uint rb_f32 = nin * 4u;

    float acc[NR][8];
    for (int r = 0; r < NR; ++r)
        for (int t = 0; t < GR_NTOK; ++t) acc[r][t] = 0.0f;

    const bool is_inj = (row0 >= lr);
    if (is_inj && hc_final) return;

    if (is_inj && hc_inj_f32) {
        device const float* wr[NR];
        for (int r = 0; r < NR; ++r) {
            const uint ir = min(row0 + uint(r) - lr, hc - 1u);
            wr[r] = (device const float*)(w_inject + ulong(ir) * rb_f32);
        }
        for (uint u = u0 + lane; u < u1; u += 32u) {
            float4 w0[NR][4], w1[NR][4];
            for (int r = 0; r < NR; ++r) {
                for (uint k = 0; k < 4u; ++k) {
                    w0[r][k] = *(device const float4*)(wr[r] + u * 32u + 8u * k);
                    w1[r][k] = *(device const float4*)(wr[r] + u * 32u + 8u * k + 4u);
                }
            }
            for (int t = 0; t < GR_NTOK; ++t) {
                device const float* xp = xn + uint(t) * nin + u * 32u;
                float4 row_s[NR];
                for (int r = 0; r < NR; ++r) row_s[r] = float4(0.0f);
                for (uint k = 0; k < 4u; ++k) {
                    const float4 x0 = ld4(xp, 8u * k);
                    const float4 x1 = ld4(xp, 8u * k + 4u);
                    for (int r = 0; r < NR; ++r) {
                        row_s[r] = fma(w0[r][k], x0, row_s[r]);
                        row_s[r] = fma(w1[r][k], x1, row_s[r]);
                    }
                }
                for (int r = 0; r < NR; ++r) acc[r][t] += (row_s[r].x + row_s[r].y) + (row_s[r].z + row_s[r].w);
            }
        }
    } else {
        device const uchar* wr[NR];
        for (int r = 0; r < NR; ++r) {
            if (!is_inj) {
                const uint rr = min(row0 + uint(r), lr - 1u);
                wr[r] = w_down + ulong(rr) * rb_q8;
            } else {
                const uint ir = min(row0 + uint(r) - lr, hc - 1u);
                wr[r] = w_inject + ulong(ir) * rb_q8;
            }
        }
        for (uint u = u0 + lane; u < u1; u += 32u) {
            Q8Blk blk[NR];
            #pragma unroll
            for (int r = 0; r < NR; ++r) blk[r] = q8_load(wr[r] + ulong(u) * 34u);
            for (int t = 0; t < GR_NTOK; ++t) {
                device const float* xp = xn + uint(t) * nin + u * 32u;
                float4 row_s[NR];
                #pragma unroll
                for (int r = 0; r < NR; ++r) row_s[r] = float4(0.0f);
                #pragma unroll
                for (uint k = 0; k < 4u; ++k) {
                    const float4 x0 = ld4(xp, 8u * k);
                    const float4 x1 = ld4(xp, 8u * k + 4u);
                    #pragma unroll
                    for (int r = 0; r < NR; ++r) {
                        const ushort4 w = blk[r].w[k];
                        row_s[r] = fma(float4(as_type<char4>(w.xy)), x0, row_s[r]);
                        row_s[r] = fma(float4(as_type<char4>(w.zw)), x1, row_s[r]);
                    }
                }
                #pragma unroll
                for (int r = 0; r < NR; ++r)
                    acc[r][t] = fma(blk[r].d, (row_s[r].x + row_s[r].y) + (row_s[r].z + row_s[r].w), acc[r][t]);
            }
        }
    }

    for (int t = 0; t < GR_NTOK; ++t) {
        for (int r = 0; r < NR; ++r) {
            const float v = simd_sum(acc[r][t]);
            if (lane == 0u) red[(uint(sg) * uint(NR) + uint(r)) * 8u + uint(t)] = v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < uint(GR_NTOK)) {
        const uint t = lane;
        for (int r = 0; r < NR; ++r) {
            const uint row = row0 + uint(r);
            float v = 0.0f;
            for (int k = 0; k < KS; ++k) v += red[(uint(k) * uint(NR) + uint(r)) * 8u + t];
            if (row < lr) {
                const float z = v / float(hc);
                lo[t * lr + row] = z / (1.0f + exp(-z));
            } else if (!hc_final && row < lr + hc) {
                inject[t * hc + (row - lr)] = v;
            }
        }
    }
}

kernel void gr_up_q8_fast_1(device const uchar* w_up [[buffer(0)]],
                            device const float* lo [[buffer(1)]],
                            device const float* xn [[buffer(2)]],
                            device float* xp [[buffer(3)]],
                            constant GrSimdArgs& a [[buffer(4)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            ushort sg [[simdgroup_index_in_threadgroup]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort tid [[thread_index_in_threadgroup]]) {
    threadgroup float lo_tg[8][256];
    threadgroup float gate[8][4][16];
    threadgroup float msum[8][16];
    const uint n = a.n_embd, hc = a.hc, lr = a.hc_lr;
    const uint n4 = (uint(GR_NTOK) * lr) >> 2;
    for (uint i = tid; i < n4; i += 256u) {
        const uint idx = i << 2;
        const uint t = idx / lr, k = idx - t * lr;
        *(threadgroup float4*)(lo_tg[t] + k) = *(device const float4*)(lo + idx);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = sg >> 1;
    const uint li = lane & 3u;
    const uint dl = 8u * (sg & 1u) + (lane >> 2);
    const uint u_row_bytes = (lr / 32u) * 34u;
    const uint U = lr / 32u;
    device const uchar* rw = w_up + ulong(c * n + tg.x * 16u + dl) * u_row_bytes;

    float acc[8];
    for (int t = 0; t < GR_NTOK; ++t) acc[t] = 0.0f;

    for (uint u = li; u < U; u += 4u) {
        const Q8Blk blk = q8_load(rw + ulong(u) * 34u);
        for (int t = 0; t < GR_NTOK; ++t) {
            threadgroup const float* lp = lo_tg[t] + u * 32u;
            float4 s = float4(0.0f);
            #pragma unroll
            for (uint k = 0; k < 4u; ++k) {
                const float4 x0 = ld4(lp, 8u * k);
                const float4 x1 = ld4(lp, 8u * k + 4u);
                const ushort4 w = blk.w[k];
                s = fma(float4(as_type<char4>(w.xy)), x0, s);
                s = fma(float4(as_type<char4>(w.zw)), x1, s);
            }
            acc[t] = fma(blk.d, (s.x + s.y) + (s.z + s.w), acc[t]);
        }
    }

    for (int t = 0; t < GR_NTOK; ++t) {
        const float v = lane_sum4(acc[t]);
        if (li == 0u) gate[t][c][dl] = 1.0f / (1.0f + exp(-v));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint t = tid >> 4, j = tid & 15u;
    if (t < uint(GR_NTOK)) {
        const uint dd = tg.x * 16u + j;
        float m = 0.0f;
        for (uint cc = 0; cc < hc; ++cc) m = fma(xn[(t * hc + cc) * n + dd], gate[t][cc][j], m);
        m /= float(hc);
        emit_xp(xp, a.n_tok_stride, n, t, dd, j, m);
        msum[t][j] = m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (t < uint(GR_NTOK) && j == 0u) {
        float s0 = 0.0f, s1 = 0.0f;
        for (int k = 0; k < 16; k += 2) { s0 += msum[t][k]; s1 += msum[t][k + 1]; }
        xp[4u * a.n_tok_stride * n + t * (n / 16u) + tg.x] = s0 + s1;
    }
}

template [[host_name("gr_down_q8_nr_8_8_2")]] kernel decltype(gr_down_q8_nr<8, 8, 2>) gr_down_q8_nr<8, 8, 2>;
