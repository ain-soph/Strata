// strata/program/metal_chain.hpp - the GPU-driven decode rounds' interface between the decode loops (program/generate.cpp,
// program/metal_chain/*.inc) and the Metal window (metal/src/engine/window_chain.inc Window::gr_*).  STRATA_METAL_CHAIN=1, off by
// default.  The layouts behind it: metal/src/engine/msl/chain.metal.
#pragma once
#include <cstdint>
#include <string>

namespace strata::metal_engine {
bool chain_able(std::string& why);
bool chain_begin(const int32_t* W, int T, int64_t p, bool bound, int64_t produced, int64_t max_new, int64_t hold_n, int64_t hold_id,
                 const int64_t* eos, int n_eos, std::string& err);
bool chain_accept(int* a, int32_t* out3, uint32_t* nf, std::string& err);
bool chain_next(float min_p, int cap, int* T_next, int32_t* d2, float* p2, std::string& err);
bool chain_submit(int T, bool bound, int64_t produced, int64_t max_new, int64_t hold_n, int64_t hold_id, std::string& err);
bool chain_end(int32_t* drafts2, float* probs2, float min_p, std::string& err);
void chain_report();
void mrope_cells_set(int64_t cells);   // --vision: the host M-RoPE table's cells (mrope_sync stops there; the host path too)
}  // namespace strata::metal_engine
