// engine/src/program/metal_chain/host.inc (included by generate.cpp) - the file-scope part of the GPU-driven decode rounds: the round counts.
// STRATA_METAL_CHAIN=1, off by default; the Metal side is metal/src/engine/window_chain.inc.  A fragment of generate.cpp's text: it
// is compiled where the include line stands, with the names in scope there (file scope, after the anonymous namespace).
#if defined(STRATA_GPU_METAL)
#include "strata/program/metal_chain.hpp"
// STRATA_METAL_CHAIN: how many decode rounds ran GPU-driven and how many on the host path, by reason (the chain-ext gates check that the
// requests meant for the chain do take it).  Cumulative over the process; one stderr line at the end of each request when the switch is on.
struct ChainCount { long long chain = 0; std::map<std::string, long long> host; };
static ChainCount& chain_count() { static ChainCount c; return c; }
static void chain_count_round(bool chain, const char* why) {
    if (chain) ++chain_count().chain;
    else ++chain_count().host[why];
}
static void chain_count_report(const char* who) {
    static const bool on = [] { const char* e = std::getenv("STRATA_METAL_CHAIN"); return e != nullptr && std::string(e) == "1"; }();
    if (!on) return;
    const ChainCount& c = chain_count();
    long long h = 0;
    std::string by;
    for (const auto& [k, v] : c.host) { h += v; by += (by.empty() ? "" : "; ") + k + ": " + std::to_string(v); }
    std::fprintf(stderr, "strata %s: chain rounds %lld, host rounds %lld (%s)\n", who, c.chain, h, by.c_str());
}
// STRATA_NAN_INJECT (a test hook of Verifier::note_nonfinite, counting the host path's windows): set, a request decodes on the host path
static bool chain_nan_inject_set() {
    const char* e = std::getenv("STRATA_NAN_INJECT");
    return e != nullptr && *e != 0;
}
#endif
