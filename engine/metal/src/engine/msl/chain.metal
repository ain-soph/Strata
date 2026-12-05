// metal/src/engine/msl/chain.metal - the GPU-driven decode round (qwen4-fused step 1, STRATA_METAL_CHAIN=1; window.cpp
// "GPU-driven rounds").  One command buffer runs a whole round: the verify window, then these small steps that the host did
// between command buffers before, then the MTP draft and the GDN fold of the kept rows.  Each step is the host's integer
// rule or a copy, so every value is the host path's bit for bit:
//
//   chain_accept     the accepted count a (window[a + 1] == out[a], first mismatch stops) bounded as serve_stop_bound /
//                    serve_hold_remaining do; the outputs copied out of tokout (the draft's head overwrites it); the
//                    draft's and the fold's position arguments; the host ring (a, outputs)
//   chain_ids        the draft's dense-attention cell lists (Window::mtp_encode wrote them on the host)
//   chain_undo       one QSA layer's indexer tail: the rejected rows' replaced keys put back, last row first (Window::commit)
//   chain_ple_hist   the PLE history: the kept rows' normalized values shifted in (Window::commit)
//   chain_rowcopy    the residual row a (draft 0's input) to a fixed place
//   chain_mark       draft j's token and probability to the host ring
//   chain_next       the next round's window tokens (out[a], draft 0, draft 1), its first cell and every per-size argument
//
// ctl layout (bytes; the constant-bound argument structs on 256-byte slots, window.cpp CS_*): see the CS_ / ST_ values.
#include <metal_stdlib>
using namespace metal;

struct QsaArgs { uint pos0, pos_base, max_cells, n_tok; float eps; };
struct GdnArgs { uint h_k, h_v, channels, commit; float eps; uint plane; };

constant uint CS_QA = 0;       // + 256 (T - 1): the window's QsaArgs, T = 1..3
constant uint CS_QM = 768;     // the window's merge QsaArgs (n_tok = MAXT, the plane stride)
constant uint CS_GRID = 1024;  // + 16 (T - 1): qsa_score's indirect grid
constant uint CS_MC = 1280;    // + 256 (n - 1): the draft's catch-up QsaArgs, n = 1, 2
constant uint CS_MA = 1792;    // draft 0 (cell p + a), CS_MA + 256: its merge
constant uint CS_MS = 2304;    // draft 1 (cell p + a + 1), CS_MS + 256: its merge
constant uint CS_GDN = 2816;   // the fold's GdnArgs
constant uint CS_ST = 3072;    // the state words below (uint index from CS_ST)
constant uint ST_P = 0, ST_ROUND = 1, ST_W = 2, ST_A = 5, ST_OUT = 6, ST_TOKA = 9, ST_BOUND = 10, ST_PRODUCED = 11,
              ST_MAXNEW = 12, ST_HOLDN = 13, ST_HOLDID = 14, ST_NEOS = 15, ST_EOS = 16, ST_MAXC = 32, ST_EPS = 33,
              ST_HK = 34, ST_HV = 35, ST_CH = 36, ST_MAXT = 37, ST_NEXTP = 38;
constant uint RING_WORDS = 16;   // per round slot (round & 3): 0 a, 1..3 outputs, 4/5 draft 0 token/prob, 6/7 draft 1, 8 next p

static inline device uint* stw(device uchar* ctl) { return (device uint*) (ctl + CS_ST); }
static inline void put_qa(device uchar* ctl, uint off, uint pos, uint n) {
    device uint* st = stw(ctl);
    device QsaArgs* q = (device QsaArgs*) (ctl + off);
    q->pos0 = pos;
    q->pos_base = 0u;
    q->max_cells = st[ST_MAXC];
    q->n_tok = n;
    q->eps = as_type<float>(st[ST_EPS]);
}
static inline void ring_put(device ulong* ring, uint round, uint k, uint v) {
    ring[(round & 3u) * RING_WORDS + k] = (ulong(round + 1u) << 32) | ulong(v);
}
static inline bool is_eos(device const uint* st, int y) {
    const uint n = min(st[ST_NEOS], 16u);
    for (uint k = 0; k < n; ++k)
        if (int(st[ST_EOS + k]) == y) return true;
    return false;
}

struct AccArgs { uint T; };

// one threadgroup of 32; thread 0
kernel void chain_accept(device uchar* ctl [[buffer(0)]], device const int* tokout [[buffer(1)]], device ulong* ring [[buffer(2)]],
                         constant AccArgs& aa [[buffer(3)]], ushort tid [[thread_index_in_threadgroup]]) {
    if (tid != 0) return;
    device uint* st = stw(ctl);
    const uint T = aa.T;
    int out[3] = {0, 0, 0};
    for (uint t = 0; t < T && t < 3u; ++t) out[t] = tokout[t];
    uint a = 0;
    while (a + 1 < T && int(st[ST_W + a + 1]) == out[a]) ++a;
    if (st[ST_BOUND] != 0u) {
        // serve_hold_remaining(a + 1, produced, max_new, hold_n, hold_id, out), then serve_stop_bound
        const int produced = int(st[ST_PRODUCED]), max_new = int(st[ST_MAXNEW]), hold_n = int(st[ST_HOLDN]),
                  hold_id = int(st[ST_HOLDID]), acc = int(a) + 1;
        int remaining = max_new - produced;
        if (hold_n > 0 && hold_id >= 0) {
            const int cap = min(max_new, hold_n) - produced;
            remaining = cap;
            for (int i = 0; i < acc && i < cap; ++i)
                if (out[i] == hold_id) { remaining = max_new - produced; break; }
        }
        const int count = min(acc, max(0, remaining));
        int n = count;
        for (int i = 0; i < count; ++i)
            if (is_eos(st, out[i])) { n = i + 1; break; }
        a = uint(max(n, 1) - 1);
    }
    const uint p = st[ST_P], round = st[ST_ROUND];
    st[ST_A] = a;
    for (uint t = 0; t < 3u; ++t) st[ST_OUT + t] = uint(out[t]);
    st[ST_TOKA] = uint(out[a]);
    const uint maxt = st[ST_MAXT];
    put_qa(ctl, CS_MA, p + a, 1u);
    put_qa(ctl, CS_MA + 256u, p + a, maxt);
    put_qa(ctl, CS_MS, p + a + 1u, 1u);
    put_qa(ctl, CS_MS + 256u, p + a + 1u, maxt);
    device GdnArgs* g = (device GdnArgs*) (ctl + CS_GDN);
    g->h_k = st[ST_HK];
    g->h_v = st[ST_HV];
    g->channels = st[ST_CH];
    g->commit = 0x100u | (a + 1u);
    g->eps = as_type<float>(st[ST_EPS]);
    g->plane = 0u;
    for (uint t = 0; t < 3u; ++t) ring_put(ring, round, 1u + t, uint(out[t]));
    ring_put(ring, round, 0u, a);
}

struct IdsArgs { uint bud, span; };
// grid (ceil(bud / 256), 2) x 256: slot s (stride bud) lists the cells first .. c, c = p + a + s, first = max(0, c - span)
kernel void chain_ids(device uchar* ctl [[buffer(0)]], device int* ids [[buffer(1)]], constant IdsArgs& ia [[buffer(2)]],
                      uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    device const uint* st = stw(ctl);
    const uint s = tg.y, c = st[ST_P] + st[ST_A] + s;
    const uint first = c > ia.span ? c - ia.span : 0u;
    const uint i = tg.x * 256u + uint(tid);
    if (first + i <= c && i < ia.bud) ids[s * ia.bud + i] = int(first + i);
}

struct UndoArgs { uint T, id; };
// grid ceil(id / 256) x 256: one QSA layer's tail ring (4 rows of `id` floats, row = cell % 4); undo = that layer's MAXT rows
kernel void chain_undo(device uchar* ctl [[buffer(0)]], device float* tail [[buffer(1)]], device const float* undo [[buffer(2)]],
                       constant UndoArgs& ua [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= ua.id) return;
    device const uint* st = stw(ctl);
    const uint p = st[ST_P], a = st[ST_A];
    for (int t = int(ua.T) - 1; t > int(a); --t) tail[((p + uint(t)) & 3u) * ua.id + gid] = undo[uint(t) * ua.id + gid];
}

struct HistArgs { uint hist, width; };
// grid ceil(width / 256) x 256: column c of the PLE history ([width][hist], row-fastest) takes rows 0..a of normW
kernel void chain_ple_hist(device uchar* ctl [[buffer(0)]], device float* hist [[buffer(1)]], device const float* normw [[buffer(2)]],
                           constant HistArgs& ha [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= ha.width) return;
    device const uint* st = stw(ctl);
    const uint a = st[ST_A];
    device float* col = hist + (ulong) gid * ha.hist;
    for (uint t = 0; t <= a; ++t) {
        for (uint r = 0; r + 1 < ha.hist; ++r) col[r] = col[r + 1];
        col[ha.hist - 1] = normw[(ulong) t * ha.width + gid];
    }
}

struct RowArgs { uint n; };
// grid ceil(n / 256) x 256: dst = src row a (n floats a row)
kernel void chain_rowcopy(device uchar* ctl [[buffer(0)]], device const float* src [[buffer(1)]], device float* dst [[buffer(2)]],
                          constant RowArgs& ra [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= ra.n) return;
    device const uint* st = stw(ctl);
    dst[gid] = src[(ulong) st[ST_A] * ra.n + gid];
}

struct MarkArgs { uint j; };
// one thread: draft j's token and probability to the host ring
kernel void chain_mark(device uchar* ctl [[buffer(0)]], device const int* dout [[buffer(1)]], device const float* dprob [[buffer(2)]],
                       device ulong* ring [[buffer(3)]], constant MarkArgs& ma [[buffer(4)]], ushort tid [[thread_index_in_threadgroup]]) {
    if (tid != 0) return;
    device const uint* st = stw(ctl);
    const uint round = st[ST_ROUND];
    ring_put(ring, round, 4u + 2u * ma.j, uint(dout[ma.j]));
    ring_put(ring, round, 5u + 2u * ma.j, as_type<uint>(dprob[ma.j]));
}

// one thread: the next round's inputs - every window size's, the host picks the size
kernel void chain_next(device uchar* ctl [[buffer(0)]], device const int* dout [[buffer(1)]], device ulong* ring [[buffer(2)]],
                       ushort tid [[thread_index_in_threadgroup]]) {
    if (tid != 0) return;
    device uint* st = stw(ctl);
    const uint p = st[ST_P] + st[ST_A] + 1u, round = st[ST_ROUND];
    st[ST_W + 0] = st[ST_TOKA];
    st[ST_W + 1] = uint(dout[0]);
    st[ST_W + 2] = uint(dout[1]);
    for (uint T = 1; T <= 3u; ++T) {
        put_qa(ctl, CS_QA + 256u * (T - 1u), p, T);
        device uint* g = (device uint*) (ctl + CS_GRID + 16u * (T - 1u));
        g[0] = ((p + T) / 4u + 1u + 7u) / 8u;
        g[1] = T;
        g[2] = 1u;
    }
    put_qa(ctl, CS_QM, p, st[ST_MAXT]);
    put_qa(ctl, CS_MC, p, 1u);
    put_qa(ctl, CS_MC + 256u, p, 2u);
    st[ST_P] = p;
    st[ST_NEXTP] = p;
    st[ST_ROUND] = round + 1u;
    ring_put(ring, round, 8u, p);
}
