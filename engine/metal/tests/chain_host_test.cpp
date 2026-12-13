// metal/tests/chain_host_test.cpp - the GPU-driven rounds' host-side rules (STRATA_METAL_CHAIN=1), the parts that need no device:
// the score dispatches' grid tables (engine/pos_slots.h).  Host test (ctest chain_host); the kernels' side is chain_parity's.
#undef NDEBUG
#include "engine/pos_slots.h"

#include <cstdint>
#include <cstdio>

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
    std::printf("chain_host: %d cases, %d failed\n", g_cases, g_fail);
    return g_fail == 0 ? 0 : 1;
}
