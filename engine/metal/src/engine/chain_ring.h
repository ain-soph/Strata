// metal/src/engine/chain_ring.h - the GPU-driven rounds' ring words (msl/chain.metal ring_put): the value in the low 32 bits, above it
// the round's tag (round + 1, low 24 bits) and the chain's generation (low 8 bits).  The host reads a word only after the round's
// publish event; the tag and the generation are checks (a word of an older round, or of an older chain - a request or a slot
// before this one - is never taken for this one's).  window.cpp and tests/chain_parity.cpp use these.
#pragma once
#include <cstdint>

namespace strata_metal {
inline uint64_t ring_tag(int64_t round, uint32_t gen) {
    return (uint64_t) ((((uint32_t) (round + 1) & 0xFFFFFFu) << 8) | (gen & 0xFFu)) << 32;
}
// 0: the word is round `round`'s of generation `gen`; 1: another round's; 2: this round's tag but another generation's
inline int ring_check(uint64_t v, int64_t round, uint32_t gen) {
    const uint64_t want = ring_tag(round, gen);
    if ((v >> 40) != (want >> 40)) return 1;
    return (v >> 32) == (want >> 32) ? 0 : 2;
}
}  // namespace strata_metal
