# MTP draft head: expert formats and draft vocabulary (Metal, M5 Ultra, 2026-12-05)

> **What changed.** The Metal draft layer runs its routed experts in every format a head can carry: `moe_mtp.metal`
> instantiates moe.metal's templates for Q4_0, IQ4_NL, Q5_0, Q5_1 and BF16 gate/up and Q4_0, BF16, K-quant and IQ4_XS
> downs, in a small library that `Window::mtp_load` compiles (about 100 ms) only for a head whose experts the window's own
> library cannot run. Before, a Q4_0 head stopped the engine (`mtl: no function moe_gu_2_32_1_4`). BF16 experts are no
> longer turned into Q8_0 at load. `tools/mtp_pack.py` makes heads in llama.cpp's formats (through libggml) and from
> another head's experts (`--experts-from`, e.g. unsloth's). Two draft head subsets (opt in with `STRATA_METAL_DRAFT_VOCAB`):
> `terminal/data/draft_vocab_u115k.bin` (115,124 tokens: the shipped 106K subset `draft_vocab.bin` together with the 40K
> corpus subset below; Flash-Next's choice, as it keeps the shipped subset's 99.2% coverage of general Chinese text) and
> `terminal/data/draft_vocab_v68k.bin` (67,710 tokens; fastest in the sweep, but 94.5% on that text; kept as an alternative).

## Parity of the new kernels

`tests/mtp_moe_parity.sh BUILD` (ctest `mtp_moe_parity` with `-DSTRATA_METAL_DEVICE_TESTS=ON`): `expert_parity` against a
double-precision CPU reference, random blocks, 64 experts, 1 / 3 / 8 tokens, the engine's tiles. Flash-Next shape
(2560 / 640: Q4_0, IQ4_NL, BF16, Q5_0, Q5_1, Q4_K+Q5_0, Q5_K+Q5_1, Q6_K+Q8_0, IQ4_XS+IQ4_NL) and Qwen4 shape (2048 / 512:
Q4_0, IQ4_NL, BF16, Q4_K, Q5_K, Q6_K, IQ4_XS; the K / IQ4_XS downs both from moe_mtp.metal and from STRATA_KQ_DOWN):
120 / 120 PASS on both geometries' builds, relative L2 of h and y at most 3.2e-7.

## Kernel speed (one draft token, 512-expert arenas, random routing; `expert_parity --bench`)

Routed experts of one draft step (gate/up + down, 10 experts Flash-Next / 8 Qwen4), µs, and GB/s of distinct expert bytes:

| format (gate/up + down) | Flash-Next µs | GB/s | Qwen4 µs | GB/s |
|---|---:|---:|---:|---:|
| Q2_0 | 30.9 | 447 | 21.3 | 332 |
| Q4_0 (new) | 42.0 | 659 | 28.0 | 506 |
| IQ4_NL (new gate/up) | 44.3 | 624 | 28.3 | 500 |
| IQ4_XS (+IQ4_NL / IQ4_XS down) | 44.7 | 596 | 28.6 | 467 |
| Q4_K (+Q5_0 / Q4_K down) | 49.6 | 598 | 30.9 | 459 |
| Q5_K (+Q5_1 / Q5_K down) | 59.3 | 587 | 33.3 | 520 |
| Q6_K (+Q8_0 / Q6_K down) | 57.5 | 771 | 34.5 | 598 |
| Q8_0 | 62.5 | 836 | 36.9 | 725 |
| BF16 (new) | 124.2 | 792 | 68.0 | 740 |

A draft round (3 steps) differs by at most ~0.3 ms between Q2_0 and BF16, against 7-11 ms for the verify window: the
expert format is not where the draft time goes. The draft head (output rows of the subset) is.

## End to end

Acceptance with `--spec 3`, temperature 0, no thinking, essay / code / zh (400 tokens) + 5 short prompts (256 tokens):
the expert format changes it by at most 0.02 (min-p 0.5: Flash-Next 0.708-0.725, Qwen4 0.741-0.755; Q2_0's 0.42 relative
RMS error is as good as BF16 here). Greedy output equals the no-draft (T1) output token for token in every arm (server
8/8 x 3 min-p, CLI ids 12/12, production-config server 16-24/24). min-p 0.5 beats 0.3 and 0.7 on both models.

Decode tok/s, CLI, best of 3-4 interleaved runs (the machine carried CPU jobs of other users, load average 30-110,
which only ever slows a run down), mean of essay / code / zh:

| | Flash-Next AD-4.27 | Qwen4-35B-A3B UD-Q6_K_XL |
|---|---:|---:|
| no MTP | 75.8 | 102.2 |
| Q2_0 / Q4_0 / Q8_0 / BF16 experts (shipped vocab) | 133.2 / 132.4 / 134.4 / 133.2 | 158.1 / 162.1 / 158.5 / 151.5 |
| all ten formats | 132.4-135.1 | 151.5-166.0 |
| Q2_0 (Qwen4: Q4_0) x vocab 40K / 68K / 115K / full | 131.9 / **137.5** / 136.3 / 133.3 | 164.0 / 161.2 / 162.0 / 157.3 |

Server (production config, c = 1, median of 3 reps x 8 prompts): Flash-Next Q2_0 136.8 -> Q2_0 + v68k 141.8 (c = 2
aggregate 173.1 -> 176.1); Qwen4 Q8_0 177.0, Q4_0 177.4, Q4_0 + u115k 178.2.

The 40K subset (built for 99.5% coverage of a zh / en / code corpus) covers only ~60% of the tokens of a general Chinese
essay and loses there (zh acceptance 0.64 -> 0.47); v68k = that subset + the 20,000 most frequent tokens of jieba's word
list + ASCII tokens with id < 30000.
