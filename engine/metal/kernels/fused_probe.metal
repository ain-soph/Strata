// metal/kernels/fused_probe.metal - phase A probes for fused / persistent decode (tests/fused_probe.cpp).
//
//   k_empty / k_chunk          one dispatch = one phase (the dispatch-chain reference)
//   k_phases<V>                one dispatch, phases separated by an in-kernel grid barrier on a device atomic
//                              counter; every phase streams `n` uint4 and writes a flag + a data block, the next phase
//                              checks every other threadgroup's flag and block (stale reads counted).  V picks the
//                              memory discipline: 0 plain + no fence (upstream gridbar), 1 plain + device fences,
//                              2 coherent(device) + device fences, 3 coherent(device) without fences
//   k_resident<R>              how many threadgroups are resident at once: each one arrives at a counter and spins
//                              (bounded) until all have arrived; R = register ballast
//   k_signal_*                 GPU -> CPU visibility of a store while the command buffer is still running
//
// Every spin is bounded (`limit` iterations): a configuration that is not co-resident ends with a count, never hangs.

#define GB_LIMIT 4000000u

template <int V> struct Mem;
template <> struct Mem<0> { typedef device uint* U; typedef device float4* F; };
template <> struct Mem<1> { typedef device uint* U; typedef device float4* F; };
template <> struct Mem<2> { typedef device coherent(device) uint* U; typedef device coherent(device) float4* F; };
template <> struct Mem<3> { typedef device coherent(device) uint* U; typedef device coherent(device) float4* F; };

// grid barrier: every threadgroup adds 1 when it arrives, phase k waits for (k + 1) * ntg.  Returns false on a timeout.
template <bool FENCE>
static inline bool grid_sync(device atomic_uint* bar, uint target, ushort tid, threadgroup uint* ok) {
    threadgroup_barrier(mem_flags::mem_device);
    if (tid == 0) {
        if (FENCE) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        atomic_fetch_add_explicit(bar, 1u, memory_order_relaxed);
        uint it = 0;
        while (atomic_load_explicit(bar, memory_order_relaxed) < target && ++it < GB_LIMIT) {}
        *ok = it < GB_LIMIT ? 1u : 0u;
        if (FENCE) atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    threadgroup_barrier(mem_flags::mem_device);
    return *ok != 0;
}

struct PhArgs {
    uint n;        // uint4 streamed per phase (whole grid)
    uint phases;
    uint blk;      // float4 per threadgroup data block (written each phase, all read by every threadgroup next phase)
    uint check;    // 1: check the previous phase's flags and blocks
};

// flag[p % 2][g], data[p % 2][g][blk]: ping-pong, so a line a core read two phases ago is rewritten before it reads it again
template <int V>
kernel void k_phases(device const uint4* src [[buffer(0)]], device uint* out [[buffer(1)]],
                     device atomic_uint* bar [[buffer(2)]], typename Mem<V>::U flag [[buffer(3)]],
                     typename Mem<V>::F data [[buffer(4)]], device atomic_uint* bad [[buffer(5)]],
                     constant PhArgs& a [[buffer(6)]],
                     uint g [[threadgroup_position_in_grid]], uint ntg [[threadgroups_per_grid]],
                     ushort tid [[thread_index_in_threadgroup]], ushort tgs [[threads_per_threadgroup]],
                     uint gid [[thread_position_in_grid]], uint nt [[threads_per_grid]]) {
    threadgroup uint ok;
    threadgroup atomic_uint nbad;
    if (tid == 0) atomic_store_explicit(&nbad, 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint4 acc = 0;
    for (uint p = 0; p < a.phases; ++p) {
        if (a.check && p > 0) {
            const uint q = (p - 1) & 1;
            uint my = 0;
            // every flag of the previous phase
            for (uint h = tid; h < ntg; h += tgs)
                if (flag[q * ntg + h] != (p - 1) * 4096u + h) ++my;
            // every data block of the previous phase (one float4 per thread per block row)
            for (uint i = tid; i < ntg * a.blk; i += tgs) {
                const uint h = i / a.blk, k = i % a.blk;
                const float4 v = data[(q * ntg + h) * a.blk + k];
                if (v.x != float((p - 1) * 7u + h) || v.y != float(k)) ++my;
            }
            if (my) atomic_fetch_add_explicit(&nbad, my, memory_order_relaxed);
        }
        device const uint4* s = src + ulong(p) * a.n;
        for (uint i = gid; i < a.n; i += nt) acc += s[i];
        const uint w = p & 1;
        for (uint k = tid; k < a.blk; k += tgs) data[(w * ntg + g) * a.blk + k] = float4(float(p * 7u + g), float(k), 0.0f, 0.0f);
        if (tid == 0) flag[w * ntg + g] = p * 4096u + g;
        if (!grid_sync<(V == 1 || V == 2)>(bar, (p + 1) * ntg, tid, &ok)) {
            if (tid == 0) atomic_fetch_add_explicit(bad + 1, 1u, memory_order_relaxed);   // timeouts
            break;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nb = atomic_load_explicit(&nbad, memory_order_relaxed);
    if (tid == 0 && nb) atomic_fetch_add_explicit(bad, nb, memory_order_relaxed);
    out[gid] = acc.x ^ acc.y ^ acc.z ^ acc.w;
}
template [[host_name("k_phases_0")]] kernel decltype(k_phases<0>) k_phases<0>;
template [[host_name("k_phases_1")]] kernel decltype(k_phases<1>) k_phases<1>;
template [[host_name("k_phases_2")]] kernel decltype(k_phases<2>) k_phases<2>;
template [[host_name("k_phases_3")]] kernel decltype(k_phases<3>) k_phases<3>;

// one phase per dispatch: threadgroup g streams its share of chunk p
kernel void k_chunk(device const uint4* src [[buffer(0)]], device uint* out [[buffer(1)]], constant uint& n [[buffer(2)]],
                    constant uint& p [[buffer(3)]],
                    uint gid [[thread_position_in_grid]], uint nt [[threads_per_grid]]) {
    uint4 acc = 0;
    device const uint4* s = src + ulong(p) * n;
    for (uint i = gid; i < n; i += nt) acc += s[i];
    out[gid] = acc.x ^ acc.y ^ acc.z ^ acc.w;
}

kernel void k_empty(device uint* out [[buffer(0)]], uint gid [[thread_position_in_grid]]) {
    if (gid == 0xFFFFFFFFu) out[0] = 1;
}

// ---- residency: R floats of register ballast per thread (kept live across the spin), optional threadgroup memory
struct ResArgs { uint want; uint limit; };
template <int R>
kernel void k_resident(device atomic_uint* cnt [[buffer(0)]], device uint* seen [[buffer(1)]],
                       constant ResArgs& a [[buffer(2)]], device const float* src [[buffer(3)]],
                       threadgroup float* tgm [[threadgroup(0)]],
                       uint g [[threadgroup_position_in_grid]], ushort tid [[thread_index_in_threadgroup]],
                       uint gid [[thread_position_in_grid]]) {
    threadgroup uint got;
    float ball[R > 0 ? R : 1];
    for (int i = 0; i < R; ++i) ball[i] = src[(gid * 7 + i * 131) & 4095];
    if (tid == 0) {
        tgm[0] = 1.0f;
        const uint first = atomic_fetch_add_explicit(cnt, 1u, memory_order_relaxed) + 1;
        uint it = 0, c = first;
        while (c < a.want && ++it < a.limit) c = atomic_load_explicit(cnt, memory_order_relaxed);
        got = c;
        seen[2 * g] = first;     // arrival order
        seen[2 * g + 1] = c;     // what it saw when it left (want = all arrived)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = tgm[0] + float(got);
    for (int i = 0; i < R; ++i) s = fma(ball[i], ball[(i * 5 + 3) % (R > 0 ? R : 1)], s);
    if (s == -1.2345f) seen[0] = 0xdeadbeef;   // keeps the ballast live
}
template [[host_name("k_resident_0")]] kernel decltype(k_resident<0>) k_resident<0>;
template [[host_name("k_resident_64")]] kernel decltype(k_resident<64>) k_resident<64>;
template [[host_name("k_resident_128")]] kernel decltype(k_resident<128>) k_resident<128>;

// ---- GPU -> CPU: a store made mid-buffer, seen by a host thread polling the shared page
// k_signal: thread 0 stores `val` to box[0] (atomic, device scope, with a fence), then the kernel spins `spin` iterations
kernel void k_signal(device atomic_uint* box [[buffer(0)]], constant uint& val [[buffer(1)]], constant uint& spin [[buffer(2)]],
                     device uint* sink [[buffer(3)]], uint gid [[thread_position_in_grid]]) {
    if (gid == 0) {
        atomic_store_explicit(box, val, memory_order_relaxed);
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    }
    uint x = gid;
    for (uint i = 0; i < spin; ++i) x = x * 1664525u + 1013904223u;
    if (x == 0x12345678u) sink[0] = x;
}
// k_wait_host: thread 0 spins (bounded) until the host has written `want` to box[1]; reports the iterations
kernel void k_wait_host(device atomic_uint* box [[buffer(0)]], constant uint& want [[buffer(1)]], device uint* res [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid != 0) return;
    uint it = 0;
    while (atomic_load_explicit(box + 1, memory_order_relaxed) != want && ++it < 20000000u) {}
    res[0] = it;
}
