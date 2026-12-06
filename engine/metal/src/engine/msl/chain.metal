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
// The host never writes ctl while a round is in flight (gr_begin writes it with nothing in flight); its per-round inputs
// go to `lim` (GrLim, one 256-byte slot per round & 3, written before that round's buffer is committed and only read
// here) and the request's end tokens to `eos` (written at the chain's start).  The host reads the ring only after the
// round's publish event (encodeSignalEvent after chain_accept and after each chain_mark), the Metal synchronization point
// for shared memory written by commands before it; the tags stay as a check.
//
// Token ids that index a table (the embedding rows the next steps read) are clamped to [0, n_vocab): an all-NaN logits
// row leaves argmax at 0x7fffffff (sample.metal), and a draft from such a row is the same.  A clamped draft is only a
// draft (the verify window judges it); the clamped output of a non-finite window is never emitted (#879: the host ends the
// request on the published mask, as the host path does).  The ring carries the raw outputs, as the host path sees them.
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
constant uint ST_P = 0, ST_ROUND = 1, ST_W = 2, ST_A = 5, ST_OUT = 6, ST_TOKA = 9, ST_MAXC = 32, ST_EPS = 33,
              ST_HK = 34, ST_HV = 35, ST_CH = 36, ST_MAXT = 37, ST_NEXTP = 38, ST_NV = 39, ST_GEN = 40;
constant uint RING_WORDS = 16;   // per round slot (round & 3): 0 a, 1..3 outputs, 4/5 draft 0 token/prob, 6/7 draft 1, 8 next p,
                                 // 9 the non-finite row mask of the verify window's logits
// the host's per-round inputs (window.cpp GrLim; 256 bytes a slot, slot = round & 3).  rem_free / rem_hold: the host's
// max_new - produced and min(max_new, hold_n) - produced, clamped to +-2^30 (only compared with counts <= 3);
// hold_id: the hold token when it fits 31 bits, else 0xffffffff (no output can equal it, as no int64 compare would)
// gen: the host's generation of the chain (a new request or a slot change adds one); every ring word carries it with the round
struct GrLim { uint bound, hold; int rem_free, rem_hold; uint hold_id, n_eos; int nan_row; uint nan_all; uint gen; };

static inline device uint* stw(device uchar* ctl) { return (device uint*) (ctl + CS_ST); }
constant uint LIM_SLOT = 256;    // glim_'s slot stride (bytes): a slot per round & 3
static inline device const GrLim& lim_of(device const GrLim* lims, uint round) {
    return *(device const GrLim*) ((device const uchar*) lims + (round & 3u) * LIM_SLOT);
}
static inline void put_qa(device uchar* ctl, uint off, uint pos, uint n) {
    device uint* st = stw(ctl);
    device QsaArgs* q = (device QsaArgs*) (ctl + off);
    q->pos0 = pos;
    q->pos_base = 0u;
    q->max_cells = st[ST_MAXC];
    q->n_tok = n;
    q->eps = as_type<float>(st[ST_EPS]);
}
// a ring word: the round's tag (round + 1, low 24 bits) and the chain's generation (low 8 bits) above the value (window.cpp ring_check)
static inline void ring_put(device ulong* ring, device const uint* st, uint round, uint k, uint v) {
    const uint tag = (((round + 1u) & 0xFFFFFFu) << 8) | (st[ST_GEN] & 0xFFu);
    ring[(round & 3u) * RING_WORDS + k] = (ulong(tag) << 32) | ulong(v);
}
// a token id that indexes a table: [0, n_vocab) or 0
static inline uint tok_ok(device const uint* st, int y) { return (y >= 0 && uint(y) < st[ST_NV]) ? uint(y) : 0u; }

struct AccArgs { uint T; };

// one threadgroup of 32; thread 0.  nf: the window's rows' non-finite flags (argmax_final#nf)
kernel void chain_accept(device uchar* ctl [[buffer(0)]], device const int* tokout [[buffer(1)]], device ulong* ring [[buffer(2)]],
                         constant AccArgs& aa [[buffer(3)]], device const GrLim* lims [[buffer(4)]], device const uint* eos [[buffer(5)]],
                         device const uint* nf [[buffer(6)]], ushort tid [[thread_index_in_threadgroup]]) {
    if (tid != 0) return;
    device uint* st = stw(ctl);
    const uint T = aa.T;
    const uint p = st[ST_P], round = st[ST_ROUND];
    device const GrLim& L = lim_of(lims, round);
    st[ST_GEN] = L.gen;   // (the round's ring words carry it: chain_accept runs first in a round)
    int out[3] = {0, 0, 0};
    uint mask = 0;
    for (uint t = 0; t < T && t < 3u; ++t) {
        out[t] = tokout[t];
        if (nf[t] != 0u) mask |= 1u << t;
    }
    uint a = 0;
    while (a + 1 < T && st[ST_W + a + 1] == uint(out[a])) ++a;
    if (L.bound != 0u) {
        // serve_hold_remaining(a + 1, produced, max_new, hold_n, hold_id, out), then serve_stop_bound
        const int acc = int(a) + 1;
        int remaining = L.rem_free;
        if (L.hold != 0u) {
            remaining = L.rem_hold;
            for (int i = 0; i < acc && i < L.rem_hold; ++i)
                if (uint(out[i]) == L.hold_id) { remaining = L.rem_free; break; }
        }
        const int count = min(acc, max(0, remaining));
        int n = count;
        for (int i = 0; i < count && n == count; ++i)
            for (uint k = 0; k < L.n_eos; ++k)
                if (uint(out[i]) == eos[k]) { n = i + 1; break; }
        a = uint(max(n, 1) - 1);
    }
    st[ST_A] = a;
    for (uint t = 0; t < 3u; ++t) st[ST_OUT + t] = tok_ok(st, out[t]);
    st[ST_TOKA] = tok_ok(st, out[a]);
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
    for (uint t = 0; t < 3u; ++t) ring_put(ring, st, round, 1u + t, uint(out[t]));
    ring_put(ring, st, round, 9u, mask);
    ring_put(ring, st, round, 0u, a);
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
    ring_put(ring, st, round, 4u + 2u * ma.j, tok_ok(st, dout[ma.j]));
    ring_put(ring, st, round, 5u + 2u * ma.j, as_type<uint>(dprob[ma.j]));
}

// one thread: the next round's inputs - every window size's, the host picks the size
kernel void chain_next(device uchar* ctl [[buffer(0)]], device const int* dout [[buffer(1)]], device ulong* ring [[buffer(2)]],
                       ushort tid [[thread_index_in_threadgroup]]) {
    if (tid != 0) return;
    device uint* st = stw(ctl);
    const uint p = st[ST_P] + st[ST_A] + 1u, round = st[ST_ROUND];
    st[ST_W + 0] = st[ST_TOKA];
    st[ST_W + 1] = tok_ok(st, dout[0]);
    st[ST_W + 2] = tok_ok(st, dout[1]);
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
    ring_put(ring, st, round, 8u, p);
}

struct IotaArgs { uint bud, rows; };
// grid (ceil(bud / 256), rows) x 256: the identity cell lists (Window::run's host loop after a window that selected), written
// on the GPU at the start of the first round within the budget after one that selected: the host never writes qids_ while a
// round is in flight
kernel void chain_iota(device int* ids [[buffer(0)]], constant IotaArgs& ia [[buffer(1)]], uint2 tg [[threadgroup_position_in_grid]],
                       ushort tid [[thread_index_in_threadgroup]]) {
    const uint i = tg.x * 256u + uint(tid);
    if (i < ia.bud) ids[tg.y * ia.bud + i] = int(i);
}

struct NvArgs { uint n; };
// STRATA_METAL_NAN_AT (test hook, window.cpp): a NaN into one logits row before the argmax - the first value of the row, or the
// whole row (an all-NaN row: argmax 0x7fffffff).  chain_nan: the row from the round's GrLim slot; nan_rows: from cfg (the host path)
kernel void chain_nan(device uchar* ctl [[buffer(0)]], device const GrLim* lims [[buffer(1)]], device float* lm [[buffer(2)]],
                      constant NvArgs& na [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    device const uint* st = stw(ctl);
    device const GrLim& L = lim_of(lims, st[ST_ROUND]);
    if (L.nan_row < 0 || gid >= na.n || (L.nan_all == 0u && gid != 0u)) return;
    lm[(ulong) L.nan_row * na.n + gid] = as_type<float>(0x7fc00000u);
}
kernel void nan_rows(device const int* cfg [[buffer(0)]], device float* lm [[buffer(1)]], constant NvArgs& na [[buffer(2)]],
                     uint gid [[thread_position_in_grid]]) {
    if (cfg[0] < 0 || gid >= na.n || (cfg[1] == 0 && gid != 0u)) return;
    lm[(ulong) cfg[0] * na.n + gid] = as_type<float>(0x7fc00000u);
}

// STRATA_METAL_LOGPOS: a one-row round's logits row to the host's slot (round & 3), read after the round's buffer completed
kernel void chain_lpcopy(device uchar* ctl [[buffer(0)]], device const float* lm [[buffer(1)]], device float* dst [[buffer(2)]],
                         constant NvArgs& na [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid >= na.n) return;
    device const uint* st = stw(ctl);
    dst[(ulong) (st[ST_ROUND] & 3u) * na.n + gid] = lm[gid];
}

// ---- a sampled head's per-round inputs (P2; window.cpp encode_sampler / gr "penalties").  `sa` is the chain's sampler block (gsa_):
// sample.metal's SampArgs at byte 0 (the request's constants, written by gr_begin), its Philox counter written here a round, and at
// SA_NT the penalty tail's length n: how many tokens the session has consumed since the request's penalty window began (generate.cpp
// consumed[pen_gen0 ..]).  The tail's last tokens are in `ring` (pen_ring, a power-of-two ring of > 4096 + MAXT ids, slot = index &
// mask), written by gr_begin from the host's tail and by pen_ring_update after every round, in the host's consumed.push_back order.
constant uint SA_CTR = 60;     // SampArgs ctr_lo / ctr_hi (sample.metal: 7 uints, 6 floats, seed_lo, seed_hi, ctr_lo, ctr_hi)
constant uint SA_NT = 128;     // the tail's length
constant uint PEN_DL = 8;      // pen_rows#cnt: a row's additions / removals (sample.metal SAMP_DL)
struct PenArgs { uint T, h, mask, cnt; };

// grid (ceil(h / 256), T) x 256 (h = 0: (1, 1), the counter alone; cnt: (1, T)).  The round's counter: row t of a window at p
// draws Philox(seed, p + t) (Verifier::run's sp.counter = pos0).  Then row t's penalty history - sampler.hpp penalty_rows: the last
// h tokens of tail ++ W[0..t], most recent last, -1 in the unused front slots - into rows[t * h ..]; or, with the count table
// (pa.cnt), row t's difference from the round's base window (the tail's last h tokens, which the table counts): the tokens W[k]
// that enter it (k in [max(0, t + 1 - h), t]) and the tail tokens that leave it (indices [max(0, n - h), min(n, n + t + 1 - h))),
// -1 padded, at rows[t * 2 PEN_DL ..] (adds) and + PEN_DL (removals)
kernel void pen_rows(device uchar* ctl [[buffer(0)]], device uchar* sa [[buffer(1)]], device const int* ring [[buffer(2)]],
                     device int* rows [[buffer(3)]], constant PenArgs& pa [[buffer(4)]],
                     uint2 tg [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]]) {
    device const uint* st = stw(ctl);
    if (tg.x == 0 && tg.y == 0 && tid == 0) {
        *(device uint*) (sa + SA_CTR) = st[ST_P];
        *(device uint*) (sa + SA_CTR + 4) = 0u;
    }
    if (pa.h == 0u) return;
    const uint t = tg.y;
    const long n = long(*(device const uint*) (sa + SA_NT)), h = long(pa.h);
    if (pa.cnt != 0u) {
        if (tg.x != 0 || tid != 0) return;
        device int* d = rows + t * 2u * PEN_DL;
        uint na = 0, nr = 0;
        for (long k = max(0L, long(t) + 1 - h); k <= long(t); ++k) d[na++] = int(st[ST_W + uint(k)]);
        for (; na < PEN_DL; ++na) d[na] = -1;
        for (long q = max(0L, n - h); q < min(n, n + long(t) + 1 - h); ++q) d[PEN_DL + nr++] = ring[uint(q) & pa.mask];
        for (; nr < PEN_DL; ++nr) d[PEN_DL + nr] = -1;
        return;
    }
    const uint j = tg.x * 256u + uint(tid);
    if (j >= pa.h) return;
    const long i = n + long(t) + 1 - h + long(j);   // the index into tail ++ W of row t's slot j
    int v = -1;
    if (i >= 0) v = i < n ? ring[uint(i) & pa.mask] : int(st[ST_W + uint(i - n)]);
    rows[t * pa.h + j] = v;
}

// one thread, after chain_accept: the accepted rows' tokens W[0..a] join the tail (generate.cpp: consumed.push_back(W[i]), i = 0..a);
// with the count table, each one entering the base window and the one leaving it (index n - h, read before its slot can be reused:
// h < the ring's size) counted
kernel void pen_ring_update(device uchar* ctl [[buffer(0)]], device uchar* sa [[buffer(1)]], device int* ring [[buffer(2)]],
                            device ushort* cntt [[buffer(3)]], constant PenArgs& pa [[buffer(4)]], ushort tid [[thread_index_in_threadgroup]]) {
    if (tid != 0) return;
    device const uint* st = stw(ctl);
    device uint* np = (device uint*) (sa + SA_NT);
    const uint a = st[ST_A], nv = st[ST_NV];
    uint n = *np;
    for (uint i = 0; i <= a; ++i) {
        const uint tok = st[ST_W + i];
        if (pa.cnt != 0u) {
            if (n >= pa.h) {
                const int old = ring[(n - pa.h) & pa.mask];
                if (old >= 0 && uint(old) < nv) cntt[old] -= ushort(1);
            }
            if (tok < nv) cntt[tok] += ushort(1);
        }
        ring[n & pa.mask] = int(tok);
        ++n;
    }
    *np = n;
}
