# ain-soph/Strata `serving-unify`: what this branch changes from upstream

One branch for both models served on an Apple M5 Ultra (96 GB): **Qwen3.8-Flash-Next** (AtomicChat AD-4.27, 48 layers,
`STRATA_GEOMETRY=flash_next`, `build-metal-serving`) and **Qwen4-35B-A3B** (unsloth UD-Q6_K_XL, `STRATA_GEOMETRY=q4_lite`,
`build-metal-q4lite`). It is upstream `main` plus the commits below, kept as a short stack so it can be rebased onto new
upstream commits. Base: upstream `main` @ `f60fcb314` (v0.2.28+18, 2026-12-05).

Replaces the per-model branches `serving` (Flash-Next, v0.2.23 + 19 commits) and `qwen4` (Qwen4, v0.2.27 + 3 commits).
Dropped when the stack was rebuilt: the Inkling 2 M5 Ultra whitelist (`827a60320`) and its README commit (the Inkling model
was retired), every README-only commit (this file replaces them), and `a0014a35b` (the Qwen4 copy of the QSA tail undo: the
Flash-Next commit applies to both geometries).

## Builds

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
M=<path to metal-cpp>
# Flash-Next
cmake -S engine/metal -B build-metal-serving -G Ninja -DCMAKE_BUILD_TYPE=Release -DMETAL_CPP_DIR=$M -DSTRATA_OWN_CPU_QUANT=ON
# Qwen4-35B-A3B
cmake -S engine/metal -B build-metal-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release -DMETAL_CPP_DIR=$M -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_GEOMETRY=q4_lite
cmake --build build-metal-serving --target strata; cmake --build build-metal-q4lite --target strata
# picture reader (either model)
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_CUDA=OFF -DSTRATA_VISION_METAL=ON -DSTRATA_PORTABLE=OFF
```

The Metal engine is still compiled for one geometry (`STRATA_GEOMETRY`: the window's layer count, widths and expert counts are
compile-time constants, `engine/metal/src/engine/geo.h`), so one binary does not serve both models; the two builds come from
the same tree.

## The stack

| # | Commit | What | Switch / default | Applies to | Verified |
|---|---|---|---|---|---|
| 1 | Metal: `--prefill auto` makes hostpipe-sized prompt calls | On Metal, auto took the CUDA fallback "nothing lendable" (1024-token calls), so the next chunk's host rows (embeddings + PLE) never overlapped the GPU. Auto now hands each call 4 prompt chunks. | always with `--prefill auto`: 4 chunks of 2048 rows a call (`STRATA_METAL_PROMPT_CHUNK` sets the rows) | both | Flash-Next prefill +8% (1024-row calls → hostpipe) and +13% more at 2048 rows; Qwen4 26K / 116K +12% / +11% against upstream; outputs bit-identical |
| 2 | Metal: M5 Ultra prefill, decode and load work | MoE prompt GEMM tiles for IQ2_S/IQ3_S/IQ4_NL on M5 (`STRATA_METAL_MOE_M5U`), superblock-header hoist (`STRATA_METAL_MOE_HOIST`), constant-memory i-quant tables, dense GEMM tiles on M5 (`STRATA_METAL_GEMM_TILES`), cross-call host-row prefetch (`STRATA_METAL_HOSTPIPE_XCALL`), MTP prompt rows only near checkpoints (`STRATA_METAL_MTP_SKIP`), fast load (`STRATA_METAL_FAST_LOAD`), parallel picture-reader start, decode: router GEMV + top-k in one dispatch (`STRATA_METAL_ROUTER_FUSE`), raw-only HC reads (`STRATA_METAL_GR_OPT`), combine folded into the next read (`STRATA_METAL_COMBINE_FUSE=1`, off). The decode rewrites run only on the plain GGUF window (not the `.strata` experts, the rotated dense domain or the Loop adapter). | each on by default except `COMBINE_FUSE`; `=0` turns one off | MoE tiles / hoist: Flash-Next types only; the rest both | Flash-Next 26K prefill +20%, ready 8.1 → 4.3 s; outputs bit-identical with the two precision options off (#3) |
| 3 | Metal: precision-changing kernels opt-in | The IQ3_S half-decoded gate/up (`STRATA_METAL_IQ_DEC_OPT`) and the `Wsg` dot kernel (`STRATA_METAL_W_DOT`) change rounding: off by default. | `=3` / `=1` opts in | both | default outputs = upstream kernels' |
| 4 | Reuse one of two Metal batch states for prompt reads | Compact batching: `--batch 2` keeps two sequence states instead of three. | `STRATA_METAL_COMPACT_BATCH=1` | both (`--batch 2`) | Flash-Next 262K × 2: peak wired 70.9 → 67.1 GB |
| 5 | Preserve both cached contexts on compact batch admission | | with #4 | both | |
| 6 | Compact batch rows read the M-RoPE table of their physical set | with `--vision`, a row in logical slot 2 read a zeroed M-RoPE table | with #4 | both | picture + text c=2: batched = solo 18/18 |
| 7–8 | Fold a pending window commit before the main state changes buffers / before per-slot batch windows | a deferred GDN fold was lost or landed in the other slot | always | both | follow-up reuse after a long request 2/2 |
| 9 | Metal decode: routed down + shared-expert combine in one dispatch; `--dump-routing` on Metal | one barrier group a layer fewer (IQ4_NL downs); routing trace from the window's routers | `STRATA_METAL_DOWN_COMB=0` off; `--dump-routing PATH` | down+combine: IQ4_NL downs (Flash-Next); trace: GGUF experts | Flash-Next c=1 +1.2%, bit-identical |
| 10–11 | Metal concurrent MTP | each batch slot drafts, its rows verified in the shared batch window | `STRATA_METAL_BATCH_MTP=1` with #4 and `--batch 2` | both (`--batch 2`) | Flash-Next c=2 +17%; batched = solo |
| 12–13 | Metal QSA indexer tail undo | a rejected draft row left its indexer key in `tail[cell % 4]` over a kept cell's: long-context (> 2051 cells) decode depended on the window sizes | on (`STRATA_METAL_QSA_UNDO=0` old) | both | spec 3 = spec 2 = rerun with identical logprobs (Flash-Next); Qwen4 MTP = T1 at 32K |
| 16 | Metal decode: `moe_down_comb` for the K-quant / IQ4_XS / IQ3_S downs | the routed down + combine of #9 for the downs `moe_down_k` / `moe_down` read under `STRATA_KQ_DOWN` | opt-in `STRATA_METAL_DOWN_COMB=2` | K-quant downs (Qwen4 Q6_K) | bitwise (expert_parity); Qwen4 c=1 −0.4% / −1.6%, hence off |
| 14–15 | Metal prompt experts (Q6_K): v7 row-split tiles `mm_gu7` / `mm_down7` | the group's simdgroups split its 16-row subtiles and share one threadgroup decode a k step | all-Q6_K experts: MS 8, TN 32/64 (`STRATA_PROMPT_V7=0` back to v6) | Q6_K experts (Qwen4 UD-Q6_K_XL) | Qwen4 prefill +4.8% / +5.1% (32K / 131K), bit-identical |

Serving settings of the deployed Flash-Next entry: `STRATA_METAL_STREAM=0 STRATA_METAL_IQ_DEC_OPT=0 STRATA_METAL_W_DOT=0
STRATA_METAL_COMPACT_BATCH=1 STRATA_METAL_BATCH_MTP=1 STRATA_METAL_PROMPT_CHUNK=2048`, `--batch 2` (`parallel: 2`). Qwen4:
`STRATA_METAL_STREAM=0 STRATA_HC_Q8=0 STRATA_PREFILL_CPU_SHARE=0 STRATA_METAL_MTP_GGUF=<mtp-q8_0.gguf>`, one slot.

## Acceptance of this branch (U1, 2026-12-05, M5 Ultra, exclusive GPU, direct server A/B against the deployed releases)

| | Flash-Next AD-4.27 (vs `serving` d0e0f3115) | Qwen4-35B-A3B UD-Q6_K_XL (vs `qwen4` 8ccf9f88e) |
|---|---|---|
| greedy outputs (fixed prompts, thinking low/high, tools, JSON, multi-turn, stop, 2 pictures, 26K / 116K + follow-ups, streaming, after cancel) | 35/35 + 43/43 byte-identical; c=2 answers = solo | 35/35 + 41/41 byte-identical |
| c=1 decode, short prompts (median of 3) | 153.1 → 152.9 tok/s; 153.4 → 153.3 | 196.5 → 200.2; 198.3 → 200.2 |
| c=2 aggregate | 179.8 → 179.2; 165.2 → 167.9 (second session) | (one slot deployed) two slots, compact + concurrent MTP: 244 tok/s, batched = solo |
| prefill 26K / 116K (server tok/s, median of 3) | 3,070 → 3,078 / 3,012 → 3,027 | 4,937 → 5,530 / 4,870 → 5,426 |
| peak wired | 68,478 → 68,470 MiB | 49,017 → 48,820 MiB |
