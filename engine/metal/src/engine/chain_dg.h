// metal/src/engine/chain_dg.h - K4's grid templates (window_chain.inc gr_var, STRATA_METAL_CHAIN_K4): a GPU-driven round's draft step j
// takes its dispatches' grids from gdg_, which the round's chain_dgate fills from the templates in gdgt_ (the grids as encoded, or zero
// past the first draft below min-p).  gdgt_ is shared memory that the rounds in flight read, and the host encodes a round list for a
// new window variant (a new split, a new T) while earlier rounds run: so a template, once written, is never written again.  A round
// list whose step encodes the grids an existing range holds takes that range; one whose grids differ (none should: every round list
// encodes the same draft steps) gets a range of its own.  Plain memory, no device: tests/chain_host_test.cpp.
#pragma once
#include <cstdint>
#include <cstring>
#include <vector>

namespace strata_metal {

struct DgRange { int first = -1, count = 0; };

// The range of template slots (4 words a slot; n_slots in all, *used handed out) that holds vals (n slots): one of `ranges` with the
// same words, else a new one written now and added to `ranges`.  first = -1: no room.
inline DgRange dg_range(uint32_t* tmpl, int n_slots, int* used, std::vector<DgRange>& ranges, const uint32_t* vals, int n) {
    for (const DgRange& r : ranges)
        if (r.count == n && std::memcmp(tmpl + 4 * (size_t) r.first, vals, 16 * (size_t) n) == 0) return r;
    if (*used + n > n_slots) return DgRange{-1, n};
    const DgRange r{*used, n};
    std::memcpy(tmpl + 4 * (size_t) r.first, vals, 16 * (size_t) n);
    *used += n;
    ranges.push_back(r);
    return r;
}

}  // namespace strata_metal
