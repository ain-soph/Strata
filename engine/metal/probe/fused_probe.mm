// probe/fused_probe.mm - phase A measurements for fused / persistent decode on Apple GPUs (qwen4-fused branch).
//
//   fused_probe disp       the cost of a dependent dispatch: N dispatches in one command buffer, encoded the way the engine's
//                          run_graph does (one concurrent encoder, memoryBarrierWithScope:Buffers before each), against no
//                          barrier, a serial encoder and an indirect command buffer (with / without setBarrier); empty
//                          kernels and streaming phases of 0.25-8 MiB over G threadgroups
//   fused_probe sync       in-kernel grid barrier (device atomic counter): us per barrier, stale reads per memory discipline
//                          (plain / fences / coherent(device)), and the same streaming phases as `disp` inside one dispatch
//   fused_probe resident   how many threadgroups are resident at once (threads x threadgroup memory x register ballast)
//   fused_probe cb         command buffer round trip (commit -> completion seen), host encode cost of a 954-dispatch window,
//                          the same window replayed from an ICB, MTLSharedEvent GPU<->host hops, in-kernel polling of a
//                          host-written word and mid-buffer visibility of a GPU store to the host
//   fused_probe hc         the HC read (gr_norm2 -> gr_down_q8[f]_8_8 -> gr_up_q8, the engine's kernels) against the same read
//                          as one persistent dispatch (kernels/hc_persist.metal): time, GB/s and bitwise equality, T = 1, 2, 3
//   fused_probe all        everything above
// Results go to stdout (one table per section).  Every in-kernel spin is bounded: nothing here can hang the GPU.
#import <Metal/Metal.h>
#include <mach/mach_time.h>

#include "mtl_rt.h"
#include "ref_quant.h"
#include "engine/geo.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace {

double host_s() {   // the timebase of MTLCommandBuffer GPUStartTime / GPUEndTime (mach absolute time, seconds)
    static mach_timebase_info_data_t tb = [] { mach_timebase_info_data_t t; mach_timebase_info(&t); return t; }();
    return (double) mach_absolute_time() * tb.numer / tb.denom * 1e-9;
}
double med(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size() / 2]; }
double pct(std::vector<double> v, double p) {
    std::sort(v.begin(), v.end());
    return v.empty() ? 0 : v[std::min(v.size() - 1, (size_t) (p * (v.size() - 1) + 0.5))];
}
id<MTLComputePipelineState> PS(const mtl::Pipeline& p) { return (__bridge id<MTLComputePipelineState>) p.handle; }
id<MTLBuffer> MB(const mtl::Buffer& b) { return (__bridge id<MTLBuffer>) b.handle; }

struct Res { double gpu = 0, wall = 0; };
// one command buffer: encode with f, commit, spin on its status (as run_graph), GPU and wall time
template <class F> Res run_cb(id<MTLCommandQueue> q, MTLDispatchType type, F f) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [q commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:type];
        f(e);
        [e endEncoding];
        const double t0 = host_s();
        [cb commit];
        while (cb.status < MTLCommandBufferStatusCompleted) {}
        const double t1 = host_s();
        if (cb.status != MTLCommandBufferStatusCompleted) {
            std::fprintf(stderr, "command buffer failed: %s\n", [[cb.error localizedDescription] UTF8String]);
            std::exit(5);
        }
        return {cb.GPUEndTime - cb.GPUStartTime, t1 - t0};
    }
}
template <class F> double gpu_med(id<MTLCommandQueue> q, MTLDispatchType type, int reps, F f) {
    run_cb(q, type, f);
    std::vector<double> t;
    for (int i = 0; i < reps; ++i) t.push_back(run_cb(q, type, f).gpu);
    return med(t);
}
void warm(id<MTLCommandQueue> q, const mtl::Pipeline& p, const mtl::Buffer& src, const mtl::Buffer& out, double secs = 0.3) {
    const double t0 = host_s();
    const uint32_t n = 1u << 20;
    while (host_s() - t0 < secs)
        run_cb(q, MTLDispatchTypeConcurrent, [&](id<MTLComputeCommandEncoder> e) {
            for (int i = 0; i < 64; ++i) {
                [e setComputePipelineState:PS(p)];
                [e setBuffer:MB(src) offset:0 atIndex:0];
                [e setBuffer:MB(out) offset:0 atIndex:1];
                [e setBytes:&n length:4 atIndex:2];
                const uint32_t ph = (uint32_t) i;
                [e setBytes:&ph length:4 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(256, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        });
}

struct Ctx {
    mtl::Context cx;
    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> q = nil;
    int lib = -1;
    mtl::Pipeline p_empty, p_chunk, p_ph[4], p_res[3], p_sig, p_wait;
    mtl::Buffer src, out;   // 2 GiB streaming source, a scratch output
    size_t src_bytes = 0;
    void init(bool big = true) {
        lib = cx.compile({"fused_probe.metal"}, "#define NO_GGML_COMMON 1\n");
        p_empty = cx.pipeline(lib, "k_empty");
        p_chunk = cx.pipeline(lib, "k_chunk");
        for (int v = 0; v < 4; ++v) p_ph[v] = cx.pipeline(lib, "k_phases_" + std::to_string(v));
        p_res[0] = cx.pipeline(lib, "k_resident_0");
        p_res[1] = cx.pipeline(lib, "k_resident_64");
        p_res[2] = cx.pipeline(lib, "k_resident_128");
        p_sig = cx.pipeline(lib, "k_signal");
        p_wait = cx.pipeline(lib, "k_wait_host");
        src_bytes = big ? 2048ull << 20 : 1ull << 20;
        src = cx.alloc(src_bytes);
        for (size_t i = 0; i < src_bytes / 4; i += 1024) src.as<uint32_t>()[i] = (uint32_t) (i * 2654435761u);
        out = cx.alloc(64u << 20);
        dev = MB(out).device;
        q = [dev newCommandQueue];
        std::printf("device %s, %d GPU cores, Metal 4 %d\n", cx.device_name().c_str(), cx.gpu_core_count(), cx.supports_metal4());
    }
};

// ---------------------------------------------------------------------------------------------------------------- disp
void enc_chunk(id<MTLComputeCommandEncoder> e, Ctx& C, uint32_t n, uint32_t phase, size_t off, uint32_t groups) {
    [e setComputePipelineState:PS(C.p_chunk)];
    [e setBuffer:MB(C.src) offset:off atIndex:0];
    [e setBuffer:MB(C.out) offset:0 atIndex:1];
    [e setBytes:&n length:4 atIndex:2];
    [e setBytes:&phase length:4 atIndex:3];
    [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}

void disp(Ctx& C) {
    std::printf("\n== disp: dependent dispatches, us per dispatch (GPU time / N), median of 9 command buffers\n");
    warm(C.q, C.p_chunk, C.src, C.out);
    // empty kernels: 1 x 32 threads and G x 256
    const int N = 1000;
    std::printf("%-28s %10s %10s %10s %10s %10s %10s\n", "kernel", "conc", "conc+bar", "serial", "icb", "icb+bar", "ser+bar");
    for (uint32_t G : {1u, 64u, 256u, 1024u}) {
        const uint32_t tgs = G == 1 ? 32 : 256;
        auto plain = [&](bool conc, bool bar) {
            return gpu_med(C.q, conc ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial, 9, [&](id<MTLComputeCommandEncoder> e) {
                for (int i = 0; i < N; ++i) {
                    if (bar && i) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [e setComputePipelineState:PS(C.p_empty)];
                    [e setBuffer:MB(C.out) offset:0 atIndex:0];
                    [e dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
                }
            }) / N * 1e6;
        };
        // the same N dispatches from an indirect command buffer
        auto icb = [&](bool bar) {
            MTLIndirectCommandBufferDescriptor* d = [MTLIndirectCommandBufferDescriptor new];
            d.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
            d.inheritBuffers = NO;
            d.inheritPipelineState = NO;
            d.maxKernelBufferBindCount = 1;
            id<MTLIndirectCommandBuffer> ib = [C.dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:N options:0];
            for (int i = 0; i < N; ++i) {
                id<MTLIndirectComputeCommand> c = [ib indirectComputeCommandAtIndex:i];
                [c setComputePipelineState:PS(C.p_empty)];
                [c setKernelBuffer:MB(C.out) offset:0 atIndex:0];
                [c concurrentDispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(tgs, 1, 1)];
                if (bar) [c setBarrier];
            }
            return gpu_med(C.q, MTLDispatchTypeConcurrent, 9, [&](id<MTLComputeCommandEncoder> e) {
                [e useResource:MB(C.out) usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [e executeCommandsInBuffer:ib withRange:NSMakeRange(0, N)];
            }) / N * 1e6;
        };
        char name[64];
        std::snprintf(name, sizeof name, "empty %u x %u", G, tgs);
        std::printf("%-28s %10.2f %10.2f %10.2f %10.2f %10.2f %10.2f\n", name, plain(true, false), plain(true, true),
                    plain(false, false), icb(false), icb(true), plain(false, true));
    }
    // streaming phases: phase k reads n bytes at a different place of the 2 GiB source (no cache reuse between phases)
    std::printf("\n%-28s %9s %9s %9s %9s | %8s %8s\n", "phase (MiB x groups)", "conc", "conc+bar", "serial", "icb+bar",
                "GB/s bar", "GB/s no");
    for (double mib : {0.25, 1.0, 2.25, 8.0}) {
        for (uint32_t G : {64u, 128u, 256u, 640u}) {
            const uint32_t n = (uint32_t) (mib * 1048576 / 16);
            const int P = (int) std::min<size_t>(400, C.src_bytes / (size_t) (mib * 1048576));
            const size_t stride = (C.src_bytes / P) & ~(size_t) 4095;
            auto plain = [&](MTLDispatchType ty, bool bar) {
                return gpu_med(C.q, ty, 7, [&](id<MTLComputeCommandEncoder> e) {
                    for (int p = 0; p < P; ++p) {
                        if (bar && p) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        enc_chunk(e, C, n, 0, (size_t) p * stride, G);
                    }
                }) / P;
            };
            const double c0 = plain(MTLDispatchTypeConcurrent, false), c1 = plain(MTLDispatchTypeConcurrent, true),
                         s0 = plain(MTLDispatchTypeSerial, false);
            // ICB: the phase is a buffer argument (no inline bytes in an ICB): n and phase 0 from a small buffer
            mtl::Buffer arg = C.cx.alloc(16);
            arg.as<uint32_t>()[0] = n;
            arg.as<uint32_t>()[1] = 0;
            MTLIndirectCommandBufferDescriptor* d = [MTLIndirectCommandBufferDescriptor new];
            d.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
            d.inheritBuffers = NO;
            d.inheritPipelineState = NO;
            d.maxKernelBufferBindCount = 4;
            id<MTLIndirectCommandBuffer> ib = [C.dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:P options:0];
            for (int p = 0; p < P; ++p) {
                id<MTLIndirectComputeCommand> c = [ib indirectComputeCommandAtIndex:p];
                [c setComputePipelineState:PS(C.p_chunk)];
                [c setKernelBuffer:MB(C.src) offset:(size_t) p * stride atIndex:0];
                [c setKernelBuffer:MB(C.out) offset:0 atIndex:1];
                [c setKernelBuffer:MB(arg) offset:0 atIndex:2];
                [c setKernelBuffer:MB(arg) offset:4 atIndex:3];
                [c concurrentDispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [c setBarrier];
            }
            const double ib1 = gpu_med(C.q, MTLDispatchTypeConcurrent, 7, [&](id<MTLComputeCommandEncoder> e) {
                [e useResource:MB(C.src) usage:MTLResourceUsageRead];
                [e useResource:MB(C.out) usage:MTLResourceUsageWrite];
                [e useResource:MB(arg) usage:MTLResourceUsageRead];
                [e executeCommandsInBuffer:ib withRange:NSMakeRange(0, P)];
            }) / P;
            C.cx.free(arg);
            const double bytes = (double) n * 16;
            std::printf("%6.2f MiB x %4u %13s %9.2f %9.2f %9.2f %9.2f | %8.1f %8.1f\n", mib, G, "", c0 * 1e6, c1 * 1e6,
                        s0 * 1e6, ib1 * 1e6, bytes / c1 / 1e9, bytes / c0 / 1e9);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------- sync
struct PhArgs { uint32_t n, phases, blk, check; };

void sync_probe(Ctx& C) {
    std::printf("\n== sync: in-kernel grid barrier (one dispatch, P threadgroups x 256 threads)\n");
    warm(C.q, C.p_chunk, C.src, C.out);
    mtl::Buffer bar = C.cx.alloc(64), bad = C.cx.alloc(64), flag = C.cx.alloc(4 * 2 * 4096), data = C.cx.alloc(16 * 2 * 4096 * 64);
    auto run = [&](int V, uint32_t P, uint32_t tg, PhArgs a, uint32_t* stale, uint32_t* tmo) {
        bar.as<uint32_t>()[0] = 0;
        bad.as<uint32_t>()[0] = bad.as<uint32_t>()[1] = 0;
        std::memset(flag.ptr, 0xFF, flag.bytes);
        const Res r = run_cb(C.q, MTLDispatchTypeConcurrent, [&](id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:PS(C.p_ph[V])];
            [e setBuffer:MB(C.src) offset:0 atIndex:0];
            [e setBuffer:MB(C.out) offset:0 atIndex:1];
            [e setBuffer:MB(bar) offset:0 atIndex:2];
            [e setBuffer:MB(flag) offset:0 atIndex:3];
            [e setBuffer:MB(data) offset:0 atIndex:4];
            [e setBuffer:MB(bad) offset:0 atIndex:5];
            [e setBytes:&a length:sizeof a atIndex:6];
            [e dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        });
        *stale += bad.as<uint32_t>()[0];
        *tmo += bad.as<uint32_t>()[1];
        return r.gpu;
    };
    // 1. correctness: flags + 16 float4 per threadgroup, ping-pong, 300 phases, 10 runs
    std::printf("stale reads after the barrier (10 runs x 300 phases; each phase checks every flag + 16 float4 per threadgroup)\n");
    std::printf("%-6s %-5s %14s %14s %14s %14s\n", "P", "tg", "plain", "plain+fence", "coh+fence", "coh,no fence");
    for (uint32_t P : {64u, 128u, 256u}) {
        uint32_t st[4] = {}, to[4] = {};
        for (int V = 0; V < 4; ++V)
            for (int r = 0; r < 10; ++r) run(V, P, 256, PhArgs{0, 300, 16, 1}, &st[V], &to[V]);
        char b[4][40];
        for (int V = 0; V < 4; ++V) std::snprintf(b[V], sizeof b[V], "%u%s", st[V], to[V] ? " (TIMEOUT)" : "");
        std::printf("%-6u %-5u %14s %14s %14s %14s\n", P, 256u, b[0], b[1], b[2], b[3]);
    }
    // 2. the barrier's own cost: no work, 2000 phases
    std::printf("\nus per grid barrier (no work, 2000 phases, median of 7)\n%-6s %10s %10s %10s %10s\n", "P", "plain", "plain+f",
                "coh+f", "coh");
    for (uint32_t P : {16u, 32u, 64u, 128u, 192u, 256u, 384u, 512u}) {
        double t[4];
        uint32_t s = 0, to = 0;
        for (int V = 0; V < 4; ++V) {
            std::vector<double> v;
            for (int r = 0; r < 7; ++r) v.push_back(run(V, P, 256, PhArgs{0, 2000, 0, 0}, &s, &to));
            t[V] = med(v) / 2000 * 1e6;
        }
        std::printf("%-6u %10.2f %10.2f %10.2f %10.2f%s\n", P, t[0], t[1], t[2], t[3], to ? "  TIMEOUTS" : "");
    }
    // 3. streaming phases inside one dispatch (coherent + fences), against the dispatch chain with barriers
    std::printf("\nstreaming phases: us per phase; persistent (coh+fence) vs one dispatch per phase (concurrent encoder + barrier)\n");
    std::printf("%-14s %6s %12s %12s %10s %10s\n", "MiB/phase", "P", "persistent", "dispatch", "GB/s pers", "GB/s disp");
    for (double mib : {0.0, 0.25, 1.0, 2.25, 8.0}) {
        for (uint32_t P : {64u, 128u, 256u}) {
            const uint32_t n = (uint32_t) (mib * 1048576 / 16);
            const uint32_t phases = mib > 0 ? (uint32_t) std::min<size_t>(400, C.src_bytes / (size_t) (mib * 1048576)) : 1000;
            uint32_t s = 0, to = 0;
            std::vector<double> v;
            for (int r = 0; r < 7; ++r) v.push_back(run(2, P, 256, PhArgs{n, phases, 0, 0}, &s, &to));
            const double tp = med(v) / phases;
            const double td = gpu_med(C.q, MTLDispatchTypeConcurrent, 7, [&](id<MTLComputeCommandEncoder> e) {
                for (uint32_t p = 0; p < phases; ++p) {
                    if (p) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    if (n) enc_chunk(e, C, n, p, 0, P);
                    else {
                        [e setComputePipelineState:PS(C.p_empty)];
                        [e setBuffer:MB(C.out) offset:0 atIndex:0];
                        [e dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
            }) / phases;
            std::printf("%-14.2f %6u %12.2f %12.2f %10.1f %10.1f%s\n", mib, P, tp * 1e6, td * 1e6, n * 16.0 / tp / 1e9,
                        n * 16.0 / td / 1e9, to ? "  TIMEOUTS" : "");
        }
    }
    C.cx.free(bar); C.cx.free(bad); C.cx.free(flag); C.cx.free(data);
}

// ---------------------------------------------------------------------------------------------------------------- resident
void resident(Ctx& C) {
    std::printf("\n== resident: largest G whose threadgroups were all resident at once (all saw G arrivals)\n");
    mtl::Buffer cnt = C.cx.alloc(64), seen = C.cx.alloc(8 * 16384), fs = C.cx.alloc(4 * 4096);
    for (int i = 0; i < 4096; ++i) fs.as<float>()[i] = 0.001f * (float) (i % 97);
    struct RA { uint32_t want, limit; };
    auto all_in = [&](const mtl::Pipeline& p, uint32_t G, uint32_t tg, uint32_t tgmem) {
        cnt.as<uint32_t>()[0] = 0;
        RA a{G, 300000};
        run_cb(C.q, MTLDispatchTypeConcurrent, [&](id<MTLComputeCommandEncoder> e) {
            [e setComputePipelineState:PS(p)];
            [e setBuffer:MB(cnt) offset:0 atIndex:0];
            [e setBuffer:MB(seen) offset:0 atIndex:1];
            [e setBytes:&a length:sizeof a atIndex:2];
            [e setBuffer:MB(fs) offset:0 atIndex:3];
            [e setThreadgroupMemoryLength:std::max<uint32_t>(16, tgmem) atIndex:0];
            [e dispatchThreadgroups:MTLSizeMake(G, 1, 1) threadsPerThreadgroup:MTLSizeMake(tg, 1, 1)];
        });
        for (uint32_t g = 0; g < G; ++g)
            if (seen.as<uint32_t>()[2 * g + 1] < G) return false;
        return true;
    };
    std::printf("%-10s %6s %8s %10s %8s %10s\n", "ballast", "tg", "tgmem", "max G", "per core", "threads/core");
    const int cores = std::max(1, C.cx.gpu_core_count());
    const char* rn[3] = {"0", "64 f32", "128 f32"};
    for (int ri = 0; ri < 3; ++ri)
        for (uint32_t tg : {256u, 1024u})
            for (uint32_t mem : {0u, 8192u, 16384u, 32768u}) {
                if ((int) tg > C.p_res[ri].max_threads) continue;
                uint32_t lo = 0, hi = 0;
                for (uint32_t G = 32; G <= 8192; G *= 2) {
                    if (all_in(C.p_res[ri], G, tg, mem)) lo = G;
                    else { hi = G; break; }
                }
                if (hi) {   // binary search in (lo, hi)
                    while (hi - lo > 1) {
                        const uint32_t m = (lo + hi) / 2;
                        if (all_in(C.p_res[ri], m, tg, mem)) lo = m; else hi = m;
                    }
                }
                // repeat the answer 5 times: stable?
                int okn = 0;
                for (int r = 0; r < 5; ++r) okn += all_in(C.p_res[ri], lo, tg, mem);
                std::printf("%-10s %6u %8u %10u %8.2f %10.0f  (max threads/tg %d, repeat %d/5)\n", rn[ri], tg, mem, lo,
                            (double) lo / cores, (double) lo * tg / cores, C.p_res[ri].max_threads, okn);
            }
    C.cx.free(cnt); C.cx.free(seen); C.cx.free(fs);
}

// ---------------------------------------------------------------------------------------------------------------- cb
void cb_probe(Ctx& C) {
    std::printf("\n== cb: command buffers, encoding, events, polling\n");
    // 1. empty command buffer: commit -> GPU start, GPU end -> host sees completion (spin), and the blocking wait
    {
        std::vector<double> rt_spin, rt_block, c2s, e2h;
        for (int i = 0; i < 400; ++i) {
            @autoreleasepool {
                id<MTLCommandBuffer> cb = [C.q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:PS(C.p_empty)];
                [e setBuffer:MB(C.out) offset:0 atIndex:0];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e endEncoding];
                const double t0 = host_s();
                [cb commit];
                if (i % 2 == 0) {
                    while (cb.status < MTLCommandBufferStatusCompleted) {}
                    const double t1 = host_s();
                    if (i >= 20) { rt_spin.push_back(t1 - t0); c2s.push_back(cb.GPUStartTime - t0); e2h.push_back(t1 - cb.GPUEndTime); }
                } else {
                    [cb waitUntilCompleted];
                    if (i >= 20) rt_block.push_back(host_s() - t0);
                }
            }
        }
        std::printf("empty cmdbuf round trip (commit -> completion seen): spin median %.1f us (p90 %.1f), blocking wait %.1f us (p90 %.1f)\n",
                    med(rt_spin) * 1e6, pct(rt_spin, 0.9) * 1e6, med(rt_block) * 1e6, pct(rt_block, 0.9) * 1e6);
        std::printf("  of which commit -> GPUStartTime %.1f us, GPUEndTime -> host sees it %.1f us (spin)\n", med(c2s) * 1e6,
                    med(e2h) * 1e6);
    }
    // 2. a window-sized encode: 954 dispatches, 593 barriers, 6 arguments each (5 buffers + 24 inline bytes), 24 pipelines
    {
        const int ND = 954, NB = 593;
        std::vector<mtl::Pipeline> ps;
        for (int i = 0; i < 24; ++i) ps.push_back(C.cx.pipeline(C.lib, "k_empty", mtl::Constants().i(100 + i, i)));
        std::vector<mtl::Buffer> bs;
        for (int i = 0; i < 8; ++i) bs.push_back(C.cx.alloc(1 << 16));
        std::vector<double> enc, commit, gpu, wall, ib_enc, ib_gpu, ib_wall;
        uint8_t inl[24] = {};
        for (int r = 0; r < 60; ++r) {
            @autoreleasepool {
                const double t0 = host_s();
                id<MTLCommandBuffer> cb = [C.q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                for (int i = 0; i < ND; ++i) {
                    if (i && (i * NB) / ND != ((i - 1) * NB) / ND) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [e setComputePipelineState:PS(ps[(size_t) (i % 24)])];
                    for (int a = 0; a < 5; ++a) [e setBuffer:MB(bs[(size_t) ((i + a) % 8)]) offset:(size_t) (a * 256) atIndex:(NSUInteger) a];
                    inl[0] = (uint8_t) i;
                    [e setBytes:inl length:24 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(1 + (i % 7), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                }
                [e endEncoding];
                const double t1 = host_s();
                [cb commit];
                const double t2 = host_s();
                while (cb.status < MTLCommandBufferStatusCompleted) {}
                const double t3 = host_s();
                if (r >= 10) { enc.push_back(t1 - t0); commit.push_back(t2 - t1); gpu.push_back(cb.GPUEndTime - cb.GPUStartTime); wall.push_back(t3 - t0); }
            }
        }
        std::printf("window encode (954 dispatches, 593 barriers, 6 args): encode %.1f us, commit %.1f us, GPU %.1f us, wall %.1f us "
                    "(wall - GPU = %.1f us)\n", med(enc) * 1e6, med(commit) * 1e6, med(gpu) * 1e6, med(wall) * 1e6,
                    (med(wall) - med(gpu)) * 1e6);
        // the same window from an indirect command buffer recorded once (arguments as buffers)
        MTLIndirectCommandBufferDescriptor* d = [MTLIndirectCommandBufferDescriptor new];
        d.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        d.inheritBuffers = NO;
        d.inheritPipelineState = NO;
        d.maxKernelBufferBindCount = 6;
        id<MTLIndirectCommandBuffer> ib = [C.dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:ND options:0];
        // (mtl_rt makes every pipeline with supportIndirectCommandBuffers)
        std::vector<id<MTLComputePipelineState>> ips;
        for (auto& p : ps) ips.push_back(PS(p));
        for (int i = 0; i < ND; ++i) {
            id<MTLIndirectComputeCommand> c = [ib indirectComputeCommandAtIndex:(NSUInteger) i];
            [c setComputePipelineState:ips[(size_t) (i % 24)]];
            for (int a = 0; a < 6; ++a) [c setKernelBuffer:MB(bs[(size_t) ((i + a) % 8)]) offset:(size_t) (a * 256) atIndex:(NSUInteger) a];
            [c concurrentDispatchThreadgroups:MTLSizeMake(1 + (i % 7), 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            if (i + 1 < ND && ((i + 1) * NB) / ND != (i * NB) / ND) [c setBarrier];
        }
        for (int r = 0; r < 60; ++r) {
            @autoreleasepool {
                const double t0 = host_s();
                id<MTLCommandBuffer> cb = [C.q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                for (auto& b : bs) [e useResource:MB(b) usage:MTLResourceUsageRead | MTLResourceUsageWrite];
                [e executeCommandsInBuffer:ib withRange:NSMakeRange(0, ND)];
                [e endEncoding];
                const double t1 = host_s();
                [cb commit];
                while (cb.status < MTLCommandBufferStatusCompleted) {}
                const double t3 = host_s();
                if (r >= 10) { ib_enc.push_back(t1 - t0); ib_gpu.push_back(cb.GPUEndTime - cb.GPUStartTime); ib_wall.push_back(t3 - t0); }
            }
        }
        std::printf("same window from an ICB (barrier via setBarrier): encode %.1f us, GPU %.1f us, wall %.1f us\n", med(ib_enc) * 1e6,
                    med(ib_gpu) * 1e6, med(ib_wall) * 1e6);
        for (auto& b : bs) C.cx.free(b);
    }
    // 3. MTLSharedEvent hops inside one committed command buffer: GPU signals 2k+1, host spins and answers 2k+2
    {
        id<MTLSharedEvent> ev = [C.dev newSharedEvent];
        const int K = 40;
        std::vector<double> per;
        for (int r = 0; r < 12; ++r) {
            @autoreleasepool {
                const uint64_t base = (uint64_t) r * 1000;
                ev.signaledValue = base;
                id<MTLCommandBuffer> cb = [C.q commandBufferWithUnretainedReferences];
                for (int k = 0; k < K; ++k) {
                    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                    [e setComputePipelineState:PS(C.p_empty)];
                    [e setBuffer:MB(C.out) offset:0 atIndex:0];
                    [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [e endEncoding];
                    [cb encodeSignalEvent:ev value:base + 2 * k + 1];
                    [cb encodeWaitForEvent:ev value:base + 2 * k + 2];
                }
                const double t0 = host_s();
                [cb commit];
                for (int k = 0; k < K; ++k) {
                    const double tw = host_s();
                    while (ev.signaledValue < base + 2 * k + 1 && host_s() - tw < 2.0) {}
                    ev.signaledValue = base + 2 * k + 2;
                }
                while (cb.status < MTLCommandBufferStatusCompleted) {}
                const double t1 = host_s();
                if (r >= 2) per.push_back((t1 - t0) / K);
            }
        }
        std::printf("shared-event hop (GPU signal -> host spin sees it -> host signals -> GPU resumes, + an empty dispatch): %.1f us a hop\n",
                    med(per) * 1e6);
    }
    // 4. in-kernel polling: GPU store seen by the host mid-buffer, host store seen by a spinning kernel
    {
        mtl::Buffer box = C.cx.alloc(64), res = C.cx.alloc(64), sink = C.cx.alloc(64);
        std::vector<double> g2h, rtt;
        int fails = 0;
        for (int r = 0; r < 30; ++r) {
            @autoreleasepool {
                volatile uint32_t* bx = box.as<uint32_t>();
                bx[0] = 0; bx[1] = 0;
                id<MTLCommandBuffer> cb = [C.q commandBufferWithUnretainedReferences];
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeSerial];
                const uint32_t v1 = 1, v2 = 2, want = 7, spin0 = 0, spin = 200000;
                [e setComputePipelineState:PS(C.p_sig)];
                [e setBuffer:MB(box) offset:0 atIndex:0];
                [e setBytes:&v1 length:4 atIndex:1];
                [e setBytes:&spin length:4 atIndex:2];
                [e setBuffer:MB(sink) offset:0 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e setComputePipelineState:PS(C.p_wait)];
                [e setBuffer:MB(box) offset:0 atIndex:0];
                [e setBytes:&want length:4 atIndex:1];
                [e setBuffer:MB(res) offset:0 atIndex:2];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e setComputePipelineState:PS(C.p_sig)];
                [e setBuffer:MB(box) offset:0 atIndex:0];
                [e setBytes:&v2 length:4 atIndex:1];
                [e setBytes:&spin0 length:4 atIndex:2];
                [e setBuffer:MB(sink) offset:0 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e endEncoding];
                const double t0 = host_s();
                [cb commit];
                double ta = 0, tb = 0;
                while (bx[0] != 1 && host_s() - t0 < 2.0) {}
                ta = host_s();
                const bool saw1 = bx[0] == 1;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                bx[1] = want;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                while (bx[0] != 2 && host_s() - ta < 2.0) {}
                tb = host_s();
                while (cb.status < MTLCommandBufferStatusCompleted) {}
                const bool ok = saw1 && bx[0] == 2 && res.as<uint32_t>()[0] < 20000000u;
                if (!ok) ++fails;
                // ta is seen while k_signal #1 still spins (it runs ~spin iterations after the store) if the store is visible mid-kernel
                if (ok && r >= 3) { g2h.push_back(ta - cb.GPUStartTime); rtt.push_back(tb - ta); }
            }
        }
        std::printf("polling: GPU store seen by the host %.1f us after GPU start (the storing kernel keeps running ~spin); host store -> "
                    "spinning kernel -> next kernel's store seen by host: %.1f us; failures %d/30\n",
                    med(g2h) * 1e6, med(rtt) * 1e6, fails);
        C.cx.free(box); C.cx.free(res); C.cx.free(sink);
    }
}

// ---------------------------------------------------------------------------------------------------------------- cb2
// what a GPU-driven decode loop would pay at its seams: back-to-back command buffers, event waits, ICB variant selection
void cb2_probe(Ctx& C) {
    std::printf("\n== cb2: seams of a GPU-driven loop\n");
    warm(C.q, C.p_chunk, C.src, C.out);
    auto chunk_cb = [&](uint32_t mib) {   // a command buffer of ~mib MiB of streaming read (one dispatch)
        id<MTLCommandBuffer> cb = [C.q commandBufferWithUnretainedReferences];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        enc_chunk(e, C, mib * 65536u, 0, 0, 256);
        [e endEncoding];
        return cb;
    };
    // 1. B committed while A still runs (queued) vs after A completed (idle queue): B.GPUStartTime - A.GPUEndTime
    {
        std::vector<double> queued, idle, idle_wall;
        for (int r = 0; r < 60; ++r) {
            @autoreleasepool {
                id<MTLCommandBuffer> a = chunk_cb(256), b = chunk_cb(1);
                [a commit];
                [b commit];
                while (b.status < MTLCommandBufferStatusCompleted) {}
                if (r >= 10) queued.push_back(b.GPUStartTime - a.GPUEndTime);
                id<MTLCommandBuffer> c = chunk_cb(256), d = chunk_cb(1);
                [c commit];
                while (c.status < MTLCommandBufferStatusCompleted) {}
                const double t0 = host_s();
                [d commit];
                while (d.status < MTLCommandBufferStatusCompleted) {}
                if (r >= 10) { idle.push_back(d.GPUStartTime - c.GPUEndTime); idle_wall.push_back(d.GPUStartTime - t0); }
            }
        }
        std::printf("command buffer seam: queued behind a running one %.1f us (p90 %.1f); committed after the previous completed %.1f us "
                    "end-to-start (commit -> start %.1f us)\n", med(queued) * 1e6, pct(queued, 0.9) * 1e6, med(idle) * 1e6, med(idle_wall) * 1e6);
        // N back-to-back buffers of one 1 MiB dispatch: wall per buffer vs GPU per buffer
        std::vector<double> per;
        for (int r = 0; r < 8; ++r) {
            @autoreleasepool {
                std::vector<id<MTLCommandBuffer>> v;
                for (int k = 0; k < 64; ++k) v.push_back(chunk_cb(1));
                for (auto& cb : v) [cb commit];
                while (v.back().status < MTLCommandBufferStatusCompleted) {}
                if (r) per.push_back((v.back().GPUEndTime - v.front().GPUStartTime) / 64);
            }
        }
        std::printf("64 queued buffers of a 1 MiB read: %.1f us per buffer start-to-start (one dispatch alone ~1.3-2 us)\n", med(per) * 1e6);
    }
    // 2. an encoder boundary and an event wait on an already-signaled event, inside one buffer
    {
        id<MTLSharedEvent> ev = [C.dev newSharedEvent];
        ev.signaledValue = 1;
        auto run = [&](int mode) {   // 0: one encoder, 2 dispatches; 1: two encoders; 2: two encoders + wait(ev, 1) between
            std::vector<double> t;
            for (int r = 0; r < 40; ++r) {
                @autoreleasepool {
                    id<MTLCommandBuffer> cb = [C.q commandBufferWithUnretainedReferences];
                    for (int k = 0; k < 50; ++k) {
                        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                        enc_chunk(e, C, 65536, 0, (size_t) k << 20, 256);
                        if (mode == 0) { [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; enc_chunk(e, C, 65536, 0, ((size_t) k << 20) + (64u << 20), 256); }
                        [e endEncoding];
                        if (mode == 2) [cb encodeWaitForEvent:ev value:1];
                        if (mode >= 1) {
                            id<MTLComputeCommandEncoder> f = [cb computeCommandEncoder];
                            enc_chunk(f, C, 65536, 0, ((size_t) k << 20) + (64u << 20), 256);
                            [f endEncoding];
                        }
                    }
                    [cb commit];
                    while (cb.status < MTLCommandBufferStatusCompleted) {}
                    if (r >= 5) t.push_back((cb.GPUEndTime - cb.GPUStartTime) / 50);
                }
            }
            return med(t);
        };
        const double a = run(0), b = run(1), c = run(2);
        std::printf("pair of 1 MiB reads: same encoder + barrier %.2f us; two encoders %.2f us (+%.2f); + wait on a signaled event %.2f us (+%.2f)\n",
                    a * 1e6, b * 1e6, (b - a) * 1e6, c * 1e6, (c - b) * 1e6);
    }
    // 3. the GPU waits on an event, the host signals it: host signal -> the next kernel's store seen by the host
    //    and GPU signal -> the host sees signaledValue vs sees a store the same kernel made
    {
        id<MTLSharedEvent> ev = [C.dev newSharedEvent];
        mtl::Buffer box = C.cx.alloc(64), sink = C.cx.alloc(64);
        std::vector<double> resume, sig_seen, store_seen;
        for (int r = 0; r < 40; ++r) {
            @autoreleasepool {
                const uint64_t v0 = (uint64_t) r * 10;
                ev.signaledValue = v0;
                volatile uint32_t* bx = box.as<uint32_t>();
                bx[0] = 0;
                id<MTLCommandBuffer> cb = [C.q commandBufferWithUnretainedReferences];
                const uint32_t one = 1, two = 2, sp = 0;
                id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
                [e setComputePipelineState:PS(C.p_sig)];
                [e setBuffer:MB(box) offset:0 atIndex:0];
                [e setBytes:&one length:4 atIndex:1];
                [e setBytes:&sp length:4 atIndex:2];
                [e setBuffer:MB(sink) offset:0 atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e endEncoding];
                [cb encodeSignalEvent:ev value:v0 + 1];
                [cb encodeWaitForEvent:ev value:v0 + 2];
                id<MTLComputeCommandEncoder> f = [cb computeCommandEncoder];
                [f setComputePipelineState:PS(C.p_sig)];
                [f setBuffer:MB(box) offset:0 atIndex:0];
                [f setBytes:&two length:4 atIndex:1];
                [f setBytes:&sp length:4 atIndex:2];
                [f setBuffer:MB(sink) offset:0 atIndex:3];
                [f dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [f endEncoding];
                [cb commit];
                double tb = 0, te = 0;
                const double t0 = host_s();
                while (bx[0] != 1 && host_s() - t0 < 1.0) {}
                tb = host_s();
                while (ev.signaledValue < v0 + 1 && host_s() - t0 < 1.0) {}
                te = host_s();
                // let the GPU settle into its wait, then signal
                const double tw = host_s();
                while (host_s() - tw < 300e-6) {}
                const double ts = host_s();
                ev.signaledValue = v0 + 2;
                while (bx[0] != 2 && host_s() - ts < 1.0) {}
                const double tr = host_s();
                while (cb.status < MTLCommandBufferStatusCompleted) {}
                if (r >= 5) { resume.push_back(tr - ts); sig_seen.push_back(te - tb); store_seen.push_back(tb - cb.GPUStartTime); }
            }
        }
        std::printf("events: a kernel's store seen by the host %.1f us after GPU start; its encodeSignalEvent seen (signaledValue) %.1f us "
                    "after that store; host signal -> waiting GPU resumes -> next kernel's store seen: %.1f us (p90 %.1f)\n",
                    med(store_seen) * 1e6, med(sig_seen) * 1e6, med(resume) * 1e6, pct(resume, 0.9) * 1e6);
        C.cx.free(box); C.cx.free(sink);
    }
    // 4. ICB variant selection on the GPU: 3 ranges of 318 empty dispatches each (barrier every other), the GPU-visible range
    //    buffer picks one (the others length 0); against executing the chosen range directly
    {
        const int NV = 3, ND = 318;
        MTLIndirectCommandBufferDescriptor* d = [MTLIndirectCommandBufferDescriptor new];
        d.commandTypes = MTLIndirectCommandTypeConcurrentDispatch;
        d.inheritBuffers = NO;
        d.inheritPipelineState = NO;
        d.maxKernelBufferBindCount = 1;
        id<MTLIndirectCommandBuffer> ib = [C.dev newIndirectCommandBufferWithDescriptor:d maxCommandCount:NV * ND options:0];
        for (int i = 0; i < NV * ND; ++i) {
            id<MTLIndirectComputeCommand> c = [ib indirectComputeCommandAtIndex:(NSUInteger) i];
            [c setComputePipelineState:PS(C.p_empty)];
            [c setKernelBuffer:MB(C.out) offset:0 atIndex:0];
            [c concurrentDispatchThreadgroups:MTLSizeMake(64, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            if (i % 2) [c setBarrier];
        }
        mtl::Buffer rng = C.cx.alloc(64);
        uint32_t* rr = rng.as<uint32_t>();
        rr[0] = 0; rr[1] = 0; rr[2] = ND; rr[3] = ND; rr[4] = 2 * ND; rr[5] = 0;   // variant 1 chosen
        const double sel = gpu_med(C.q, MTLDispatchTypeConcurrent, 15, [&](id<MTLComputeCommandEncoder> e) {
            [e useResource:MB(C.out) usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            for (int v = 0; v < NV; ++v) [e executeCommandsInBuffer:ib indirectBuffer:MB(rng) indirectBufferOffset:(NSUInteger) (8 * v)];
        });
        const double dir = gpu_med(C.q, MTLDispatchTypeConcurrent, 15, [&](id<MTLComputeCommandEncoder> e) {
            [e useResource:MB(C.out) usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            [e executeCommandsInBuffer:ib withRange:NSMakeRange(ND, ND)];
        });
        std::printf("ICB variant pick: 3 executes with GPU-read ranges (2 empty) %.1f us vs the chosen 318 commands directly %.1f us\n",
                    sel * 1e6, dir * 1e6);
        C.cx.free(rng);
    }
}

// ---------------------------------------------------------------------------------------------------------------- slc
// Can idle DRAM bandwidth during latency-bound dependent phases be spent pulling the NEXT bandwidth-bound phase's weights
// into the system level cache?  A "layer" = 3 dependent 2.25 MiB phases (HC-like, barrier between) then one S MiB phase
// (GDN-projection-like).  Prefetch variant: a streaming read of the S MiB the big phase will read, spread over the three
// small phases' barrier groups (no barrier of its own, G threadgroups), output discarded.  40 layers, distinct addresses.
void slc_probe(Ctx& C) {
    std::printf("\n== slc: prefetch the next big phase into the SLC during latency-bound phases (40 layers per command buffer)\n");
    warm(C.q, C.p_chunk, C.src, C.out);
    std::printf("%-8s %-6s %12s %12s %12s %10s\n", "big MiB", "pf G", "base us/lay", "pref us/lay", "saved us", "big alone");
    for (double big : {8.0, 16.0, 24.0, 32.0}) {
        const uint32_t ns = (uint32_t) (2.25 * 1048576 / 16), nb = (uint32_t) (big * 1048576 / 16);
        const size_t lay = (((size_t) (3 * 2.25 * 1048576) + (size_t) (big * 1048576)) + 4095) & ~(size_t) 4095;
        const int L = (int) std::min<size_t>(40, C.src_bytes / lay);
        auto layer_off = [&](int l) { return (size_t) l * lay; };
        // the big phase alone (for reference): one dispatch per layer, barrier between
        const double alone = gpu_med(C.q, MTLDispatchTypeConcurrent, 7, [&](id<MTLComputeCommandEncoder> e) {
            for (int l = 0; l < L; ++l) { if (l) [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; enc_chunk(e, C, nb, 0, layer_off(l) + (size_t) (3 * 2.25 * 1048576), 256); }
        }) / L;
        for (uint32_t pg : {0u, 128u, 256u, 512u, 1024u}) {
            auto run = [&](bool pf) {
                return gpu_med(C.q, MTLDispatchTypeConcurrent, 9, [&](id<MTLComputeCommandEncoder> e) {
                    for (int l = 0; l < L; ++l) {
                        const size_t o = layer_off(l), ob = o + (size_t) (3 * 2.25 * 1048576);
                        for (int k = 0; k < 3; ++k) {
                            if (l || k) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                            enc_chunk(e, C, ns, 0, o + (size_t) (k * 2.25 * 1048576), 128);
                            if (pf) enc_chunk(e, C, nb / 3, 0, ob + (size_t) k * (nb / 3) * 16, pg);   // a third of the big phase's bytes
                        }
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        enc_chunk(e, C, nb, 0, ob, 256);
                    }
                }) / L;
            };
            if (pg == 0) {
                const double b = run(false);
                std::printf("%-8.0f %-6s %12.2f %12s %12s %10.2f\n", big, "-", b * 1e6, "-", "-", alone * 1e6);
                continue;
            }
            const double b = run(false), p = run(true);
            std::printf("%-8.0f %-6u %12.2f %12.2f %12.2f %10.2f\n", big, pg, b * 1e6, p * 1e6, (b - p) * 1e6, alone * 1e6);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------- hc
struct GrArgs { uint32_t n_embd, hc, hc_lr, n_tok, apply; float eps; };
struct HcpArgs { uint32_t nreads, set0, nsets, stride, o_inj, o_up, o_norm, pad; };

void hc_probe(Ctx& C, const std::vector<int>& Ts, const std::vector<uint32_t>& Ps) {
    using namespace strata_metal::geo;
    const int NIN = HC * N, MAXT = 8;
    std::printf("\n== hc: the HC read (norm2 -> down -> up), %d-wide residual, rank %d; engine kernels vs one persistent dispatch\n", NIN, LR);
    const int lib = C.cx.compile({"quant.metal", "units.metal", "gr.metal", "hc_persist.metal"}, prelude());
    // one weight set: w_down Q8_0 (LR x NIN), inject rows (HC x NIN: Q8_0 or F32), w_up Q8_0 (NIN x LR), w_norm F32 (NIN)
    for (int injf = 1; injf >= 0; --injf) {
        const size_t wd = (size_t) LR * NIN / 32 * 34, wi = injf ? (size_t) HC * NIN * 4 : (size_t) HC * NIN / 32 * 34,
                     wu = (size_t) NIN * LR / 32 * 34, wn = (size_t) NIN * 4;
        const size_t set = (wd + wi + wu + wn + 4095) & ~(size_t) 4095;
        const int NSETS = 80;   // a window's 80 HC reads (+ the final one): distinct weights, so DRAM-bound as in decode
        mtl::Buffer W = C.cx.alloc(set * NSETS);
        ref::Rng rng(5);
        {
            std::vector<float> f;
            for (int s = 0; s < NSETS; ++s) {
                uint8_t* b = W.as<uint8_t>() + (size_t) s * set;
                auto q8 = [&](uint8_t* dst, int rows, int cols, uint64_t seed, float sc) {
                    std::vector<uint8_t> tmp((size_t) rows * cols * 2);
                    ref::random_blocks(ref::BF16, tmp.data(), rows, cols, seed, sc);
                    f.resize((size_t) rows * cols);
                    ref::dequant(ref::BF16, tmp.data(), f.data(), f.size());
                    ref::quantize_q8_0(f.data(), f.size(), dst);
                };
                q8(b, LR, NIN, 11 + s, 0.02f);
                if (injf) {
                    std::vector<uint8_t> tmp((size_t) HC * NIN * 2);
                    ref::random_blocks(ref::BF16, tmp.data(), HC, NIN, 22 + s, 0.02f);
                    ref::dequant(ref::BF16, tmp.data(), (float*) (b + wd), (size_t) HC * NIN);
                } else {
                    q8(b + wd, HC, NIN, 22 + s, 0.02f);
                }
                q8(b + wd + wi, NIN, LR, 33 + s, 0.1f);
                float* w = (float*) (b + wd + wi + wu);
                for (int i = 0; i < NIN; ++i) w[i] = 1.0f + 0.1f * rng.sym();
            }
        }
        const size_t xp_n = (size_t) 4 * MAXT * N + (size_t) MAXT * N / 16;
        mtl::Buffer R = C.cx.alloc(4 * MAXT * NIN), R0 = C.cx.alloc(4 * MAXT * NIN), bo = C.cx.alloc(4 * MAXT * N),
                    inj = C.cx.alloc(4 * MAXT * HC), bar = C.cx.alloc(4 * 4096);
        // outputs of the two paths
        mtl::Buffer xn[2] = {C.cx.alloc(4 * MAXT * NIN), C.cx.alloc(4 * MAXT * NIN)}, lo[2] = {C.cx.alloc(4 * MAXT * LR), C.cx.alloc(4 * MAXT * LR)},
                    io[2] = {C.cx.alloc(4 * MAXT * HC), C.cx.alloc(4 * MAXT * HC)}, xp[2] = {C.cx.alloc(4 * xp_n), C.cx.alloc(4 * xp_n)},
                    Rr[2] = {C.cx.alloc(4 * MAXT * NIN), C.cx.alloc(4 * MAXT * NIN)};
        for (int i = 0; i < MAXT * NIN; ++i) R0.as<float>()[i] = rng.sym() * 2.0f;
        for (int i = 0; i < MAXT * N; ++i) bo.as<float>()[i] = rng.sym();
        for (int i = 0; i < MAXT * HC; ++i) inj.as<float>()[i] = rng.sym() * 3.0f;
        std::printf("\ninject rows %s; %.2f MiB of weights per read (down %.2f, inject %.2f, up %.2f, norm %.2f)\n", injf ? "F32" : "Q8_0",
                    (wd + wi + wu + wn) / 1048576.0, wd / 1048576.0, wi / 1048576.0, wu / 1048576.0, wn / 1048576.0);
        std::printf("%-4s %-22s %6s %10s %10s %9s  %s\n", "T", "path", "P", "us/read", "GB/s", "vs chain", "bitwise (R xn lo inj xp) vs chain");
        for (int T : Ts) {
            mtl::Pipeline pn = C.cx.pipeline(lib, "gr_norm2"),
                          pd = C.cx.pipeline(lib, injf ? "gr_down_q8f_8_8" : "gr_down_q8_8_8", mtl::Constants().i(1, T)),
                          pu = C.cx.pipeline(lib, "gr_up_q8", mtl::Constants().i(1, T)),
                          pp = C.cx.pipeline(lib, injf ? "hc_persist_q8f" : "hc_persist_q8", mtl::Constants().i(1, T)),
                          ppre = C.cx.pipeline(lib, injf ? "hc_persist_pre_q8f" : "hc_persist_pre_q8", mtl::Constants().i(1, T)),
                          pfn = C.cx.pipeline(lib, "hcf_norm", mtl::Constants().i(1, T)),
                          pfd = C.cx.pipeline(lib, injf ? "hcf_down_q8f" : "hcf_down_q8", mtl::Constants().i(1, T)),
                          pfu = C.cx.pipeline(lib, "hcf_up_q8", mtl::Constants().i(1, T));
            if (T == Ts.front())
                std::printf("max threads per threadgroup: persist %d, persist_pre %d, hcf_norm %d, hcf_down %d, hcf_up %d (all must be >= 256)\n",
                            pp.max_threads, ppre.max_threads, pfn.max_threads, pfd.max_threads, pfu.max_threads);
            const GrArgs a{(uint32_t) N, (uint32_t) HC, (uint32_t) LR, (uint32_t) T, 1u, 1e-6f};
            GrArgs au = a;
            au.n_tok = MAXT;
            auto reset = [&](int k) {
                std::memcpy(R.ptr, R0.ptr, R.bytes);
                std::memset(xn[k].ptr, 0, xn[k].bytes); std::memset(lo[k].ptr, 0, lo[k].bytes);
                std::memset(io[k].ptr, 0, io[k].bytes); std::memset(xp[k].ptr, 0, xp[k].bytes);
                std::memset(bar.ptr, 0, bar.bytes);
            };
            auto save = [&](int k) { std::memcpy(Rr[k].ptr, R.ptr, R.bytes); };
            const int reads = NSETS;
            // the engine's chain: 3 dispatches a read, a barrier before each (run_graph)
            auto chain = [&](int nr) {
                return run_cb(C.q, MTLDispatchTypeConcurrent, [&](id<MTLComputeCommandEncoder> e) {
                    for (int r = 0; r < nr; ++r) {
                        const size_t o = (size_t) (r % NSETS) * set;
                        if (r) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [e setComputePipelineState:PS(pn)];
                        [e setBuffer:MB(R) offset:0 atIndex:0];
                        [e setBuffer:MB(bo) offset:0 atIndex:1];
                        [e setBuffer:MB(inj) offset:0 atIndex:2];
                        [e setBuffer:MB(W) offset:o + wd + wi + wu atIndex:3];
                        [e setBuffer:MB(xn[0]) offset:0 atIndex:4];
                        [e setBytes:&a length:sizeof a atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(HC, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [e setComputePipelineState:PS(pd)];
                        [e setBuffer:MB(W) offset:o atIndex:0];
                        [e setBuffer:MB(W) offset:o + wd atIndex:1];
                        [e setBuffer:MB(xn[0]) offset:0 atIndex:2];
                        [e setBuffer:MB(lo[0]) offset:0 atIndex:3];
                        [e setBuffer:MB(io[0]) offset:0 atIndex:4];
                        [e setBytes:&a length:sizeof a atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(LR + HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [e setComputePipelineState:PS(pu)];
                        [e setBuffer:MB(W) offset:o + wd + wi atIndex:0];
                        [e setBuffer:MB(lo[0]) offset:0 atIndex:1];
                        [e setBuffer:MB(xn[0]) offset:0 atIndex:2];
                        [e setBuffer:MB(xp[0]) offset:0 atIndex:3];
                        [e setBytes:&au length:sizeof au atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(N / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                });
            };
            // persistent: `per` reads per dispatch (1 = one dispatch a read, barrier between; reads = all in one dispatch)
            auto pers = [&](int nr, int per, uint32_t P, const mtl::Pipeline* pipe = nullptr) {
                return run_cb(C.q, MTLDispatchTypeConcurrent, [&](id<MTLComputeCommandEncoder> e) {
                    for (int r0 = 0, k = 0; r0 < nr; r0 += per, ++k) {
                        if (r0) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        const HcpArgs h{(uint32_t) std::min(per, nr - r0), (uint32_t) r0, (uint32_t) NSETS, (uint32_t) set,
                                        (uint32_t) wd, (uint32_t) (wd + wi), (uint32_t) (wd + wi + wu), 0};
                        [e setComputePipelineState:PS(pipe ? *pipe : pp)];
                        [e setBuffer:MB(W) offset:0 atIndex:0];
                        [e setBuffer:MB(R) offset:0 atIndex:1];
                        [e setBuffer:MB(bo) offset:0 atIndex:2];
                        [e setBuffer:MB(inj) offset:0 atIndex:3];
                        [e setBuffer:MB(xn[1]) offset:0 atIndex:4];
                        [e setBuffer:MB(lo[1]) offset:0 atIndex:5];
                        [e setBuffer:MB(io[1]) offset:0 atIndex:6];
                        [e setBuffer:MB(xp[1]) offset:0 atIndex:7];
                        [e setBuffer:MB(bar) offset:(size_t) (4 * (k % 1024)) atIndex:8];
                        [e setBytes:&a length:sizeof a atIndex:9];
                        [e setBytes:&au length:sizeof au atIndex:10];
                        [e setBytes:&h length:sizeof h atIndex:11];
                        [e dispatchThreadgroups:MTLSizeMake(P, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                });
            };
            // three dispatches a read with no barrier between them (counters + weight prefetch), a barrier before the next read
            auto flagc = [&](int nr) {
                return run_cb(C.q, MTLDispatchTypeConcurrent, [&](id<MTLComputeCommandEncoder> e) {
                    for (int r = 0; r < nr; ++r) {
                        const size_t o = (size_t) (r % NSETS) * set, co = (size_t) (8 * r);
                        if (r) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                        [e setComputePipelineState:PS(pfn)];
                        [e setBuffer:MB(R) offset:0 atIndex:0];
                        [e setBuffer:MB(bo) offset:0 atIndex:1];
                        [e setBuffer:MB(inj) offset:0 atIndex:2];
                        [e setBuffer:MB(W) offset:o + wd + wi + wu atIndex:3];
                        [e setBuffer:MB(xn[1]) offset:0 atIndex:4];
                        [e setBytes:&a length:sizeof a atIndex:5];
                        [e setBuffer:MB(bar) offset:co atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake(HC, T, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e setComputePipelineState:PS(pfd)];
                        [e setBuffer:MB(W) offset:o atIndex:0];
                        [e setBuffer:MB(W) offset:o + wd atIndex:1];
                        [e setBuffer:MB(xn[1]) offset:0 atIndex:2];
                        [e setBuffer:MB(lo[1]) offset:0 atIndex:3];
                        [e setBuffer:MB(io[1]) offset:0 atIndex:4];
                        [e setBytes:&a length:sizeof a atIndex:5];
                        [e setBuffer:MB(bar) offset:co atIndex:6];
                        [e dispatchThreadgroups:MTLSizeMake(LR + HC, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e setComputePipelineState:PS(pfu)];
                        [e setBuffer:MB(W) offset:o + wd + wi atIndex:0];
                        [e setBuffer:MB(lo[1]) offset:0 atIndex:1];
                        [e setBuffer:MB(xn[1]) offset:0 atIndex:2];
                        [e setBuffer:MB(xp[1]) offset:0 atIndex:3];
                        [e setBytes:&au length:sizeof au atIndex:4];
                        [e setBuffer:MB(bar) offset:co atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(N / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                });
            };
            auto same = [&]() {
                std::string s;
                const bool r = std::memcmp(Rr[0].ptr, Rr[1].ptr, 4 * (size_t) T * NIN) == 0;
                const bool x = std::memcmp(xn[0].ptr, xn[1].ptr, 4 * (size_t) T * NIN) == 0;
                const bool l = std::memcmp(lo[0].ptr, lo[1].ptr, 4 * (size_t) T * LR) == 0;
                const bool i = std::memcmp(io[0].ptr, io[1].ptr, 4 * (size_t) T * HC) == 0;
                bool p = true;
                for (int k = 0; k < 4; ++k)
                    p = p && std::memcmp(xp[0].as<float>() + (size_t) k * MAXT * N, xp[1].as<float>() + (size_t) k * MAXT * N, 4 * (size_t) T * N) == 0;
                p = p && std::memcmp(xp[0].as<float>() + (size_t) 4 * MAXT * N, xp[1].as<float>() + (size_t) 4 * MAXT * N, 4 * (size_t) T * N / 16) == 0;
                char b[64];
                std::snprintf(b, sizeof b, "%s %s %s %s %s", r ? "=" : "X", x ? "=" : "X", l ? "=" : "X", i ? "=" : "X", p ? "=" : "X");
                return std::make_pair(r && x && l && i && p, std::string(b));
            };
            const double bytes = (double) (wd + wi + wu + wn);
            // configurations: 0 = the chain; then (P, reads per dispatch).  Warm the GPU clocks first (0.4 s of the chain), then time
            // every configuration interleaved, 11 rounds (a cold start after the host-side weight generation biased the first run)
            struct Cfg { uint32_t P; int per; int kind; };   // kind 0 chain, 1 persist, 2 persist + prefetch, 3 flag chain
            std::vector<Cfg> cfgs = {{0, 0, 0}, {0, 0, 3}};
            for (uint32_t P : Ps) for (int per : {1, reads}) cfgs.push_back({P, per, 1});
            for (uint32_t P : {260u, 320u}) for (int per : {1, reads}) cfgs.push_back({P, per, 2});
            { const double t0 = host_s(); while (host_s() - t0 < 0.4) { reset(0); chain(reads); } }
            std::vector<std::vector<double>> tm(cfgs.size());
            std::vector<bool> tmo(cfgs.size(), false);
            for (int k = 0; k < 11; ++k)
                for (size_t c = 0; c < cfgs.size(); ++c) {
                    if (cfgs[c].kind == 0) { reset(0); tm[c].push_back(chain(reads).gpu); continue; }
                    reset(1);
                    if (cfgs[c].kind == 3) {
                        tm[c].push_back(flagc(reads).gpu);
                        if (bar.as<uint32_t>()[2 * (reads - 1) + 1] != (uint32_t) (LR + HC)) tmo[c] = true;
                        continue;
                    }
                    tm[c].push_back(pers(reads, cfgs[c].per, cfgs[c].P, cfgs[c].kind == 2 ? &ppre : nullptr).gpu);
                    const uint32_t want = (3 * (uint32_t) (cfgs[c].per == 1 ? 1 : reads) - 1) * cfgs[c].P;
                    if (bar.as<uint32_t>()[0] != want) tmo[c] = true;   // a timed-out grid barrier leaves the counter short
                }
            reset(0);
            chain(reads);
            save(0);
            const double ch = med(tm[0]) / reads;
            std::printf("%-4d %-22s %6s %10.2f %10.1f %9s\n", T, "chain (3 disp, 3 bar)", "-", ch * 1e6, bytes / ch / 1e9, "1.00x");
            for (size_t c = 1; c < cfgs.size(); ++c) {
                reset(1);
                if (cfgs[c].kind == 3) flagc(reads);
                else pers(reads, cfgs[c].per, cfgs[c].P, cfgs[c].kind == 2 ? &ppre : nullptr);
                save(1);
                const auto [ok, st] = same();
                const double t = med(tm[c]) / reads;
                const char* nm = cfgs[c].kind == 3 ? "flag chain (3 disp,1 bar)"
                               : cfgs[c].kind == 2 ? (cfgs[c].per == 1 ? "persist+pre (1/read)" : "persist+pre (1/80)")
                               : (cfgs[c].per == 1 ? "persist (1 disp/read)" : "persist (1 disp/80)");
                std::printf("%-4d %-22s %6u %10.2f %10.1f %8.2fx  %s%s%s\n", T, nm, cfgs[c].P, t * 1e6, bytes / t / 1e9, ch / t, st.c_str(),
                            ok ? "  BITWISE" : "  DIFFERENT", tmo[c] ? "  TIMEOUT" : "");
            }
        }
        for (int k = 0; k < 2; ++k) { C.cx.free(xn[k]); C.cx.free(lo[k]); C.cx.free(io[k]); C.cx.free(xp[k]); C.cx.free(Rr[k]); }
        C.cx.free(W); C.cx.free(R); C.cx.free(R0); C.cx.free(bo); C.cx.free(inj); C.cx.free(bar);
    }
}

}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "all";
    Ctx C;
    C.init(mode != "compile");
    if (mode == "compile") {
        const int lib = C.cx.compile({"quant.metal", "units.metal", "gr.metal", "hc_persist.metal"}, strata_metal::geo::prelude());
        mtl::Pipeline p = C.cx.pipeline(lib, "hc_persist_q8f", mtl::Constants().i(1, 3));
        mtl::Pipeline q = C.cx.pipeline(lib, "gr_down_q8f_8_8", mtl::Constants().i(1, 3));
        std::printf("compiled: hc_persist_q8f max threads %d, static tg mem %d; gr_down_q8f_8_8 max threads %d; k_phases_2 max %d\n",
                    p.max_threads, p.static_tg_mem, q.max_threads, C.p_ph[2].max_threads);
        return 0;
    }
    if (mode == "disp" || mode == "all") disp(C);
    if (mode == "sync" || mode == "all") sync_probe(C);
    if (mode == "resident" || mode == "all") resident(C);
    if (mode == "cb" || mode == "all") cb_probe(C);
    if (mode == "cb2" || mode == "all") cb2_probe(C);
    if (mode == "slc" || mode == "all") slc_probe(C);
    if (mode == "hc" || mode == "all") {
        std::vector<uint32_t> Ps = {64, 128, 192, 260};
        if (const char* e = std::getenv("HC_P")) {
            Ps.clear();
            for (const char* s = e; *s;) { Ps.push_back((uint32_t) std::strtoul(s, (char**) &s, 10)); if (*s == ',') ++s; }
        }
        hc_probe(C, {1, 2, 3}, Ps);
    }
    return 0;
}
