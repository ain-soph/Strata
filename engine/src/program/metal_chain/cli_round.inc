// engine/src/program/metal_chain/cli_round.inc (included by generate.cpp) - the CLI's decode rounds on the GPU, until max_new, an end token or the context's end.
// STRATA_METAL_CHAIN=1, off by default; the Metal side is metal/src/engine/window_chain.inc.  A fragment of generate.cpp's text: it
// is compiled where the include line stands, with the names in scope there (strata generate's decode loop, before its host window).
#if defined(STRATA_GPU_METAL)
            if (cli_chain && !first_window && p + 16 < o.max_context) {
                int T = 1;   // the first round's window: spec/window_rule.hpp's min-p rule over the last draft
                if (o.spec_min_p > 0.0) { while (T < S_mtp && dprob[(size_t) T - 1] >= (float) o.spec_min_p) ++T; }
                else T = S_mtp;
                int32_t W[3] = {x, drafts[0], drafts[1]};
                float dw[2] = {dprob[0], dprob[1]};   // the probabilities this round's window was chosen from (STRATA_SPEC_TRACE)
                auto chain_err = [&](const std::string& e) {   // every buffer in flight ends first
                    std::string e2;
                    strata::metal_engine::chain_end(drafts.data(), dprob.data(), (float) o.spec_min_p, e2);
                    std::fprintf(stderr, "strata generate: %s\n", e.c_str());
                };
                if (!strata::metal_engine::chain_begin(W, T, p, false, 0, 0, -1, -1, o.eos_ids.data(), (int) o.eos_ids.size(), err)) {
                    chain_err(err);
                    return 1;
                }
                bool eos = false;
                Clock::time_point tr = t0;
                for (;;) {
                    int a = 0, Tn = 1;
                    int32_t ov[3], d2[2];
                    float p2[2];
                    uint32_t nfm = 0;   // (the CLI loop has no #879 check; the GPU clamps an all-NaN row's ids)
                    if (!strata::metal_engine::chain_accept(&a, ov, &nfm, err)) {
                        chain_err(err);
                        return 1;
                    }
                    ++window_hist[(size_t) T];
                    ++rounds;
                    chain_count_round(true, "");
                    drafts_total += T - 1;
                    drafts_ok += a;
                    ++accepted_hist[(size_t) a];
                    for (int i = 0; i <= a && (int64_t) produced.size() < max_new && !eos; ++i) {
                        produced.push_back(ov[i]);
                        if (sfx_on) sfx.append(ov[i]);
                        eos = o.stop_eos && std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) ov[i]) != o.eos_ids.end();
                    }
                    strata::core::progress_beat();
                    if (!strata::metal_engine::chain_next((float) o.spec_min_p, S_mtp, &Tn, d2, p2, err)) {
                        chain_err(err);
                        return 1;
                    }
                    x = ov[a];
                    p += a + 1;
                    const Clock::time_point tn = Clock::now();
                    if (spec_trace != nullptr) {
                        std::fprintf(spec_trace, "%d %d %d %.3f", T, a, 0, std::chrono::duration<double, std::milli>(tn - tr).count());
                        for (int i = 0; i < o.spec - 1; ++i) std::fprintf(spec_trace, " %.4f", (double) dw[i]);
                        std::fprintf(spec_trace, "\n");
                    }
                    tr = tn;
                    if (!eos && (int64_t) produced.size() < max_new && p + 16 < o.max_context) {
                        if (!strata::metal_engine::chain_submit(Tn, false, 0, 0, -1, -1, err)) {
                            chain_err(err);
                            return 1;
                        }
                        T = Tn;
                        dw[0] = p2[0];
                        dw[1] = p2[1];
                        if (rounds % 64 == 0)
                            std::fprintf(stderr, "strata generate: position %lld, %lld tokens, %lld rounds\n", (long long) p,
                                         (long long) produced.size(), (long long) rounds);
                        continue;
                    }
                    if (!strata::metal_engine::chain_end(drafts.data(), dprob.data(), (float) o.spec_min_p, err)) {
                        std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                        return 1;
                    }
                    break;
                }
                total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                if (eos) break;
                continue;   // max_new ends the loop; near the context's end the rounds below go on
            }
            chain_count_round(false, !cli_chain ? chain_why.c_str() : first_window ? "the first window" : "the context's end");
#endif
