// metal/tests/chain_host_test.cpp - the GPU-driven rounds' host-side rules (STRATA_METAL_CHAIN=1), the parts that need no device:
// the score dispatches' grid tables (engine/pos_slots.h), K4's write-once grid templates (engine/chain_dg.h), the host loops' rules
// (strata/program/metal_chain.hpp: STOP, the host path's windows, the draft-costs key's switches).  Host test (ctest chain_host); the
// kernels' side is chain_parity's.
#undef NDEBUG
#include "engine/pos_slots.h"
#include "engine/chain_dg.h"
#include "strata/program/metal_chain.hpp"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

namespace {
int g_fail = 0, g_cases = 0;
void check(bool ok, const char* what, int k) {
    ++g_cases;
    if (!ok && ++g_fail <= 20) std::printf("FAIL %s (case %d)\n", what, k);
}
}  // namespace

int main() {
    // 1. qsa_score's grid in a round: the rows window.cpp layer() encodes (qsa_score_t, one row, from two rows on unless
    //    STRATA_METAL_QSA_SCORE_T=0; qsa_score#rows and one-row windows: T rows) are the rows of the table the round binds.  A
    //    round that bound every score dispatch to the T-row grid ran qsa_score_t's whole scoring T times over (same values).
    for (int T = 1; T <= 8; ++T)
        for (int score_t = 0; score_t < 2; ++score_t)
            for (int rw = 0; rw < 2; ++rw) {
                const uint32_t rows = (score_t && !rw && T >= 2) ? 1u : (uint32_t) T;   // = layer()'s s.grid[1]
                const int tb = strata_metal::score_grid_table(rows, T);
                check(tb >= 0 && strata_metal::score_grid_rows(tb, T) == rows, "a score dispatch's table has its encoded rows", T * 10 + score_t * 2 + rw);
            }
    for (int T = 2; T <= 8; ++T) {
        check(strata_metal::score_grid_table(1u, T) == 1 && strata_metal::score_grid_rows(1, T) == 1u, "qsa_score_t: the one-row table", T);
        check(strata_metal::score_grid_table((uint32_t) T + 1, T) < 0 && strata_metal::score_grid_table(0u, T) < 0, "other rows: no table", T);
    }

    // 2. K4 templates: the rounds in flight read gdgt_ while the host encodes a round list for a new variant (a split threshold crossed,
    //    a new T).  Its draft steps' grids land in a range of their own when they differ and never over a range already handed out.
    {
        constexpr int SLOTS = 64;
        std::vector<uint32_t> tmpl(4 * SLOTS, 0xdeadbeefu);
        int used = 1;   // (slot 0: the fold's)
        std::vector<strata_metal::DgRange> ranges;
        auto grids = [](uint32_t base, int n) {
            std::vector<uint32_t> v(4 * (size_t) n);
            for (int i = 0; i < n; ++i) { v[4 * i] = base + (uint32_t) i; v[4 * i + 1] = 1; v[4 * i + 2] = 1; v[4 * i + 3] = 0; }
            return v;
        };
        const std::vector<uint32_t> a = grids(100, 5), b = grids(200, 5), c = grids(300, 7);
        const strata_metal::DgRange ra = strata_metal::dg_range(tmpl.data(), SLOTS, &used, ranges, a.data(), 5);
        check(ra.first == 1 && ra.count == 5 && used == 6, "the first round list: a new range after slot 0", 1);
        const std::vector<uint32_t> in_flight(tmpl.begin() + 4 * ra.first, tmpl.begin() + 4 * (ra.first + 5));   // a round reads these
        const strata_metal::DgRange ra2 = strata_metal::dg_range(tmpl.data(), SLOTS, &used, ranges, a.data(), 5);
        check(ra2.first == ra.first && used == 6 && ranges.size() == 1, "another round list with the same grids shares the range", 2);
        const strata_metal::DgRange rb = strata_metal::dg_range(tmpl.data(), SLOTS, &used, ranges, b.data(), 5);
        check(rb.first == 6 && used == 11, "a variant with other grids (same count): a range of its own", 3);
        check(std::memcmp(tmpl.data() + 4 * ra.first, in_flight.data(), 4 * 4 * 5) == 0, "a range a round may read is never rewritten", 4);
        check(std::memcmp(tmpl.data() + 4 * rb.first, b.data(), 4 * 4 * 5) == 0, "the new range holds the variant's grids", 5);
        const strata_metal::DgRange rc = strata_metal::dg_range(tmpl.data(), SLOTS, &used, ranges, c.data(), 7);
        check(rc.first == 11 && rc.count == 7 && used == 18, "another dispatch count: a range of its own", 6);
        check(strata_metal::dg_range(tmpl.data(), SLOTS, &used, ranges, b.data(), 5).first == rb.first, "the variant's list again: its range", 7);
        const std::vector<uint32_t> big = grids(400, SLOTS);
        check(strata_metal::dg_range(tmpl.data(), SLOTS, &used, ranges, big.data(), SLOTS).first < 0 && used == 18, "no room: -1, nothing written", 8);
        check(tmpl[0] == 0xdeadbeefu, "slot 0 untouched", 9);
    }

    // 3. STOP while a round runs: dropped exactly when the host path drops its window (STRATA_SERVE_STOP_SKIP=0 keeps it)
    for (int skip = 0; skip < 2; ++skip)
        for (int stop = 0; stop < 2; ++stop)
            check(strata::metal_engine::chain_drop_on_stop(skip, stop) == (skip && stop), "chain_drop_on_stop", skip * 2 + stop);

    // 4. the request's next window: after a guard-off non-finite round the host path takes the rest of the request
    {
        using strata::metal_engine::chain_host_why;
        check(chain_host_why(false, false, false, "off") != nullptr && std::string(chain_host_why(false, false, false, "off")) == "off", "no chain: its reason", 1);
        check(chain_host_why(true, false, true, "off") != nullptr, "the first window: the host's", 2);
        check(chain_host_why(true, false, false, "off") == nullptr, "after it: the chain", 3);
        check(chain_host_why(true, true, false, "off") != nullptr, "after a guard-off non-finite round: the host's, for good", 4);
    }

    // 5. the draft-costs key digests every switch that changes a round's work or time (review 12-13: the chain's own AHEAD / PENCNT /
    //    NOGATE, QSA_UNDO's per-layer undo, LAZY_FOLD, MTP_CHAIN were missing), each once
    {
        std::set<std::string> on;
        int n = 0;
        for (const char* s : strata::metal_engine::kChainCostSwitches) { on.insert(s); ++n; }
        check((int) on.size() == n, "no switch twice", 1);
        int k = 2;
        for (const char* need : {"STRATA_METAL_CHAIN_T1FOLD", "STRATA_METAL_CHAIN_K4", "STRATA_METAL_CHAIN_AHEAD", "STRATA_METAL_CHAIN_PENCNT",
                                 "STRATA_METAL_CHAIN_NOGATE", "STRATA_METAL_QSA_UNDO", "STRATA_METAL_QSA_SCORE_T", "STRATA_METAL_LAZY_FOLD",
                                 "STRATA_METAL_MTP_CHAIN", "STRATA_METAL_TOPK_SPLIT", "STRATA_METAL_TOPK_SPLIT_MIN", "STRATA_METAL_COMPACT_BATCH"})
            check(on.count(need) == 1, need, k++);
    }
    std::printf("chain_host: %d cases, %d failed\n", g_cases, g_fail);
    return g_fail == 0 ? 0 : 1;
}
