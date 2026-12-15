// metal/src/engine/pos_slots.h - the decode window's position-dependent arguments, one formula.
//
// An encoded window variant (Window::run's cache, a GPU-driven round's cached list) is the same at every position except the
// arguments layer() registers here.  Window::pos_patch writes these values into a cached list on the host; chain_next
// (msl/chain.metal) writes the same values into gctl_ on the GPU for the next round; tests/chain_parity.cpp checks chain_next
// against pos_slot_value, and STRATA_METAL_ENC_CHECK=1 checks pos_patch against a fresh encoding at every cached window.  A new
// position-dependent argument is registered by adding a slot here (with its formula), in layer(), and in chain_next.
#pragma once
#include <cstdint>

namespace strata_metal {
enum PosSlot : int {
    POS_QSA = 0,     // QsaArgs {pos0 = p, 0, max_cells, n_tok = T, eps}: qsa_prep, qsa_topk, qsa_attn
    POS_MERGE = 1,   // QsaArgs with n_tok = MAXT (the merge's plane stride): qsa_merge
    POS_SCORE = 2,   // QsaArgs as POS_QSA, and the threadgroups grid[0] = ((p + T) / 4 + 1 + 7) / 8: qsa_score
};
struct PosQsa { uint32_t pos0, pos_base, max_cells, n_tok; float eps; };   // = window.cpp QsaArgs, msl QsaArgs
struct PosVal { PosQsa a; uint32_t grid0; bool grid; };
// POS_SCORE's threadgroup grid is {grid0, rows, 1}: rows = T for qsa_score (a threadgroup row per window row), 1 for qsa_score_t
// (one row scores every row of the window: window.cpp layer() takes it from two rows on, unless STRATA_METAL_QSA_SCORE_T=0).  A
// GPU-driven round's score dispatches take the grid from gctl_, where gr_begin and chain_next write two tables for every T: table 0
// with rows = T, table 1 with rows = 1.  score_grid_table: the table of the rows a dispatch was encoded with (-1: neither).
inline int score_grid_table(uint32_t rows, int T) { return rows == (uint32_t) T ? 0 : rows == 1u ? 1 : -1; }
inline uint32_t score_grid_rows(int table, int T) { return table == 1 ? 1u : (uint32_t) T; }
inline PosVal pos_slot_value(int slot, int64_t p, int T, int64_t max_cells, float eps, int maxt) {
    PosVal v{{(uint32_t) p, 0u, (uint32_t) max_cells, (uint32_t) (slot == POS_MERGE ? maxt : T), eps}, 0u, slot == POS_SCORE};
    if (v.grid) v.grid0 = (uint32_t) (((p + T) / 4 + 1 + 7) / 8);
    return v;
}
}  // namespace strata_metal
