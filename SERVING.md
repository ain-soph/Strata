# ain-soph/Strata `serving-slim` + chain (`chain-slim`): what this branch changes from upstream

One branch for both models served on an Apple M5 Ultra (96 GB): **Qwen4-35B-A3B** (unsloth UD-Q6_K_XL,
`STRATA_GEOMETRY=q4_lite`, `build-metal-q4lite`; also the AtomicChat Qwen4 entry) and **Qwen3.8-Flash-Next** (AtomicChat
AD-4.27, `STRATA_GEOMETRY=flash_next`, `build-metal-serving`, on demand). It is upstream `main` plus the short stack below.
Base: upstream `main` @ `a88dd1868`, rebased on 2026-12-14.

Rule for this stack: every patch is either the content of an upstream PR branch (`upr/*`, one commit on `main`) or a patch
with an upstream issue / PR plan. A patch is deleted from this stack as soon as upstream has it; the `upr/*` patches are
kept text-identical to their PR branches so a rebase onto a `main` that merged them drops them without a conflict.
It replaces the 45-commit `serving-unify` stack (2026-12-06 / 12-13) and the 8-patch `upstream-7db50583-compact` release
(2026-12-10). Left out on purpose (see `runs/unify-20261213/SLIM-PLAN.md` in the serving repo): the M5 Ultra MoE tiles,
cross-call host prefetch, fast load and the decode rewrites, the K6 / K2 decode tiles, routed down + combine and Metal
`--dump-routing`, the ttft-opt warm-up / short-read / SSD-direct park / histogram aggregation, `--prefill auto` 2048-row
calls (the R1 Flash-Next A/B decides between `--prefill 8192` and `upr/prefill-auto-2048`), the MTP head kernels
(upstream only: `upr/mtp-head-kernels`). The GPU-driven rounds (the chain) are #12-#16, on top of the slim stack (branch
`chain-slim-20261213`; `serving-slim-20261213` is the stack without them).

## Builds

```sh
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
M=<path to metal-cpp>
# Qwen4-35B-A3B
cmake -S engine/metal -B build-metal-q4lite -G Ninja -DCMAKE_BUILD_TYPE=Release -DMETAL_CPP_DIR=$M -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_GEOMETRY=q4_lite
# Flash-Next
cmake -S engine/metal -B build-metal-serving -G Ninja -DCMAKE_BUILD_TYPE=Release -DMETAL_CPP_DIR=$M -DSTRATA_OWN_CPU_QUANT=ON -DSTRATA_GEOMETRY=flash_next
cmake --build build-metal-q4lite --target strata; cmake --build build-metal-serving --target strata
# picture reader (either model)
cmake -S terminal/tools/vision -B build-vision -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_VISION_CUDA=OFF -DSTRATA_VISION_METAL=ON -DSTRATA_PORTABLE=OFF
```

The Metal engine is compiled for one geometry (`STRATA_GEOMETRY`), so the two models need two builds from the same tree.

## The stack (bottom first)

| # | Patch | What | Switch / default | Upstream: plan, then drop |
|---|---|---|---|---|
| 1 | Metal `--batch`: fold a pending window commit before slot copies and batch windows | `flush_fold()`: a multi-token window's lazy GDN fold is run before `slot_copy` (which refused, so the follow-up re-read its whole prompt), `run_rows` (the batch graph's key lacks `hp_`) and `run_slots`' per-slot fallback (folded a slot's projection into the main state) | always | = `upr/batch-fold`. Reproduce on `main` first (the 12-06 G5 run did not finish), then PR. Drop when merged |
| 2 | Metal compact batch (`STRATA_METAL_COMPACT_BATCH=1`) | `--batch 2` keeps two sequence states instead of three: the main request uses an idle slot's state until admission; admission keeps both cached contexts; batch rows read the M-RoPE table of their physical set; `select_main_slot` folds before it rebinds. Flash-Next 262K x 2 peak wired 70.9 → 67.1 GB (without it the two-slot test trips memguard) | opt-in, set by the Flash-Next entry | Issue first (with #3, referencing #5674), then PR. Drop when merged |
| 3 | Metal concurrent MTP (`STRATA_METAL_BATCH_MTP=1`) | each batch slot drafts with MTP; its rows verify in the shared batch window (GDN_SEGS / PLE_SEGS segments, `commit_rows`); `metal/tests/gdn_segs_parity.cpp`. Flash-Next c=2 +9-17% | opt-in (needs #2 and `--batch 2`), set by the Flash-Next entry; `STRATA_METAL_BATCH_MTP_DRAFTS` (1) | Issue with #2 first, then PR. Drop when merged |
| 4 | Metal QSA indexer tail undo (`STRATA_METAL_QSA_UNDO`) | a rejected draft row's raw indexer key is put back out of `tail[cell % 4]`; long-context (> 2051 cells) decode with MTP no longer depends on the window sizes (spec 3 = spec 2 = rerun) | on; `=0` old behaviour | No PR: upstream #8190 (open) grows the ring to 16 rows instead. When #8190 is merged, compare token for token on the same long-context spec test, then drop |
| 5 | Metal prompt experts (Q6_K): v7 row-split tiles | `mm_gu7` / `mm_down7`: a group's simdgroups split its 16-row subtiles and share one threadgroup decode a k step. Qwen4 prefill +4.5-4.8% | on for all-Q6_K experts; `STRATA_PROMPT_V7=0` back to v6 | = `upr/q6k-v7`: new PR. Drop when merged |
| 6 | Metal: the draft layer's prompt pass skips the cells its attention never reads | MTP prompt rows only where the draft layer reads them (near the end and the checkpoints). Qwen4 prefill +4-10% (R1 decides), Flash-Next single slot about +6% | on; `STRATA_METAL_MTP_SKIP=0` off | = `upr/mtp-prompt-skip` (default-on variant). Upstream gets the opt-in variant: #6415 updated from `upr/metal-mtp-prefill-rows`. When #6415 is merged, drop this patch and set `STRATA_METAL_MTP_SKIP=1` in the entries |
| 7 | Metal QSA: split the top-k selection over long contexts; score a window's rows with one key read | decode `qsa_topk_part` + `qsa_topk_merge` past 256K cells, prompt `qsa_topk_part_p` + `qsa_topk_merge_p`, `qsa_score_t` from two rows on; all bitwise the old selection (`qsa_select_bench`). Qwen4 512K decode +7-11%, 979K +21%, long prefill +2-5% | on; `STRATA_METAL_TOPK_SPLIT=0`, `STRATA_PROMPT_TOPK_SPLIT=0`, `STRATA_METAL_QSA_SCORE_T=0` off | = `upr/qsa-split`: new PR. Here the window-key line is merged by hand with #1 and #3 (`state_key` / `segs_` beside `tk_split_now_`). Drop when merged |
| 8 | Metal: keep compiled shader libraries in an own cache when macOS's cache loses them | first request after a lost shader cache 12-15 s → 0.9-1.4 s | on (needs Xcode's metal compiler); `STRATA_METAL_LIBCACHE=0` off | = `upr/libcache`: Draft PR, complements #8193. Drop when merged |
| 9 | mtl_rt library cache: sweep ended fills' temporaries | the first open of the cache folder removes `<key>.metallib.<pid>.*` of ended processes (or a day old); the fill checks its source write; ctest `libcache_sweep` (host) | always with #8 | Add to the #8 PR as a second commit. Drop when merged |
| 10 | settings register: this stack's own `STRATA_*` names | `COMPACT_BATCH`, `BATCH_MTP`, `BATCH_MTP_DRAFTS`, `QSA_UNDO` (#5-#8 register theirs); `tools/settings_register.py --check` passes | - | Goes with #2-#4. Drop with them |
| 11 | SERVING.md (this file) | - | - | Never upstream; rewritten at every rebase (the chain rows: a commit on top) |
| 12 | Metal window: `encode_window`, its `EncMode`, the position slots by name (`pos_slots.h`), `STRATA_METAL_ENC_CHECK` | one function encodes a window (Window::run's and a GPU-driven round's); every position-dependent argument is a named slot with one formula; `ENC_CHECK=1` re-encodes every cached window and compares it with the patched one | always; `ENC_CHECK` check only | Chain PR 1 (prerequisite refactor, no behaviour change). Drop when merged |
| 13 | Metal GPU-driven decode rounds P0 (`STRATA_METAL_CHAIN=1`) | a greedy MTP request decodes in rounds the GPU drives (one command buffer a round: verify window, accept / stop / QSA undo / PLE history, the MTP draft round, the GDN fold); `msl/chain.metal`, `chain_ring.h`, `tests/chain_parity`. Code in `window_chain.inc` / `window_chain_members.inc` and `program/metal_chain/*.inc` (generate.cpp: one include line per hook) | opt-in; `CHAIN_PUB_S` / `CHAIN_DRAIN_S` deadlines, `CHAIN_T1FOLD` (on), test hooks `CHAIN_FAULT`, `NAN_AT`, `CHAIN_PROF` | Chain PR 2. Drop when merged |
| 14 | ... P1: windows of 1..8 rows from the host's rule, the STOP gate, K4 draft gates, lookup windows encoded ahead, the rounds' own draft-costs table | Qwen4 release bar about +10%, Flash-Next about +8% (R1) | with #13; `CHAIN_K4`, `CHAIN_AHEAD` on (`=0` off); bench hooks `CHAIN_NOGATE`, `CHAIN_ALT` | Chain PR 3. Drop when merged |
| 15 | ... P2: sampled, penalised and biased heads in the chain | the rounds sample as `Verifier::run` (shared `encode_sampler`, Philox per position, penalty rows / count table) | with #13; `CHAIN_PENCNT` (64) | Chain PR 4. Drop when merged |
| 16 | settings register: the chain's `STRATA_*` names | 14 names; `--check` passes | - | Goes with #12-#15 |
| 17 | Metal dense QSA indexer-Q skip (`QSA_NO_IQ`), coherent `router_route`, and MoE shared/routed concurrency overlap | skips dead `indexer.q_proj` GEMV + `qsa_prep` branch when `pos <= G_BUD`, fixes `router.metal` M5 Ultra cross-TG atomic coherence (`device atomic_uint*`), overlaps `swiglu_prep`↔`moe_gu` and `ffn_down_shexp`↔`moe_down` (all bitwise identical) | on; `STRATA_METAL_QSA_IQ_SKIP=0`, `STRATA_METAL_ROUTER_FUSE=0` off | Unsloth-inspired (`#3505`) + local Metal kernel PRs |
| 18 | Metal pure-SIMD Q8_0 HC kernels for decode windows (`T >= 3`) | `gr_simd.metal` (`gr_down_q8_nr_8_8_2` with `NR=2` + `packed_ushort4` `char4` dot, `gr_up_q8_fast_1` with `lo_tg` staging), `tests/hc_simd_parity.cpp`; `T3` HC `-8.3%`, KL unchanged (`0.04596`, top-1 `93.49%`), `+0 MiB` VRAM | on (`ntok >= 3`); `STRATA_METAL_HC_FAST=0` off, `STRATA_METAL_HC_FAST_MIN_T` (3) | New PR |
| 19 | Metal `Dflash2Drafter::load` DF2P metadata propagation | populates `N_`, `L_`, `NH_`, `NKV_`, `HD_`, `I_`, `window_`, `group_`, `rank_`, `theta_`, `eps_`, `vocab_` from pack `cfg` (unblocks Qwen4 `n_embd=2048` DFlash2) | always | Bugfix on #58e819823, PR |
| 20 | settings register: `hc-opt` `STRATA_METAL_*` names | 4 names (`QSA_IQ_SKIP`, `ROUTER_FUSE`, `HC_FAST`, `HC_FAST_MIN_T`); `--check` passes | - | Goes with #17-#18 |

Size without the chain: 11 commits (the chain: 5 more, +4132 / -179 lines in `engine`, of them generate.cpp +23 / -1,
window.cpp +328 / -154, verify.cpp 0; see `runs/chain-ext-20261205/SLIM-CHAIN-20261213.md`); see `runs/slim-20261213/CHECKPOINT.md` in the serving repo for lines per file and the range-diff
against the full stack and the `upr/*` branches.

## Serving settings

- Qwen4 (both entries, one slot): `STRATA_METAL_STREAM=0 STRATA_HC_Q8=0 STRATA_PREFILL_CPU_SHARE=0
  STRATA_METAL_MOE_DN=4,1,4 STRATA_METAL_MTP_GGUF=<mtp-q8_0.gguf>`, `--spec 3 --spec-min-p 0.5 --lookup-max-t 8`.
- Flash-Next (`--batch 2`, `parallel: 2`, entry off by default): `STRATA_METAL_STREAM=0 STRATA_METAL_COMPACT_BATCH=1
  STRATA_METAL_BATCH_MTP=1 STRATA_METAL_PROMPT_CHUNK=2048`. Prompt reading: the Flash-Next serve templates pass
  `--prefill auto`, which upstream makes 1024-token calls on Metal (slower than the live release's 2048-row calls). Not
  decided yet: the R1 A/B picks either `--prefill 8192` (a change in the templates) or `upr/prefill-auto-2048` (the
  `serving-slim-pa2048` arm, a patch on this stack); until then this stack reads Flash-Next prompts with `auto`.
  `STRATA_METAL_IQ_DEC_OPT` / `STRATA_METAL_W_DOT` are not read by this stack (the kernels they switched off are not in it).
- The chain (both models once R1 passes): `STRATA_METAL_CHAIN=1`; its other switches stay at their defaults.

## Acceptance

Not yet measured as a stack: the R1 session (one exclusive GPU session) compares the live release, this stack, the full
stack and this stack plus the chain, with the Flash-Next `--prefill` A/B (`main` auto / `--prefill 8192` /
`upr/prefill-auto-2048`). Host-side: both geometries and both picture-reader builds compile; ctest `moe_tile_grid`,
`arena_budget`, `libcache_sweep`, `mtp_rows`; `settings_register.py --check`; `tools.test_settings_register`.

## Optional Metal MTP paths

* `STRATA_METAL_MTP_COMPACT=1` uses consecutive attention IDs as before, omits the draft indexer and its pooled-key storage, and dispatches just K/V for catch-up. Full draft steps also prepare query heads. Main-model sparse attention is unchanged.
* `STRATA_METAL_MTP_PARALLEL=1` uses a separate activation buffer for each HC stream. Each group of independent prep or projection dispatches shares a barrier. The output slices are disjoint and the combine step still waits for every stream.

Both switches default to off. Remove either setting to revert that path at the next launch. Test with `qsa_parity` and `QSA_MROPE=1 qsa_parity` for the two reduced grids, then run `chain_parity` and compare emitted tokens and draft counts for fixed inputs with the switches off and on. Include a cached continuation and seeded sampling.
