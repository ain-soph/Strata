// engine/src/program/metal_chain/serve_round.inc (included by generate.cpp) - a serve request's decode rounds on the GPU (the chain), until the request ends or hands back to the host path's windows.
// STRATA_METAL_CHAIN=1, off by default; the Metal side is metal/src/engine/window_chain.inc.  A fragment of generate.cpp's text: it
// is compiled where the include line stands, with the names in scope there (the serve request's decode loop, before its host window).
#if defined(STRATA_GPU_METAL)
                if (req_chain && !first_window && p + 16 < o.max_context) {
                    int T = 1;   // the first round's window: spec/window_rule.hpp's min-p rule over the last draft
                    if (req_spec_min_p > 0.0) { while (T < S_mtp && dprob[(size_t) T - 1] >= (float) req_spec_min_p) ++T; }
                    else T = S_mtp;
                    int32_t W[3] = {x, drafts[0], drafts[1]};
                    const Clock::time_point c0 = Clock::now();
                    // an error: every buffer in flight ends first (chain_end signals what they wait for), then ERR as a failed window
                    auto chain_err = [&](const std::string& e) {
                        std::string e2;
                        strata::metal_engine::chain_end(drafts.data(), dprob.data(), (float) req_spec_min_p, e2);
                        std::printf("ERR %s\n", e.c_str());
                    };
                    if (!strata::metal_engine::chain_begin(W, T, p, stop_bound || hold_on, (int64_t) produced_n, (int64_t) max_new,
                                                           hold_on ? (int64_t) req_hold_n : -1, (int64_t) req_hold_id, o.eos_ids.data(),
                                                           (int) o.eos_ids.size(), err)) {
                        chain_err(err);
                        return 1;
                    }
                    bool ended = false, eos = false, nf = false, nf_off = false;
                    for (;;) {
                        int a = 0, Tn = 1;
                        int32_t ov[3], d2[2];
                        float p2[2];
                        uint32_t nfm = 0;
                        if (!strata::metal_engine::chain_accept(&a, ov, &nfm, err)) {
                            chain_err(err);
                            return 1;
                        }
                        // #879 (Verifier::run's row check and note_nonfinite): a round whose logits are not all finite emits nothing
                        if (strata::core::Verifier::nan_guard_on()) {
                            if (nfm != 0u) {
                                int row = 0;
                                while (((nfm >> row) & 1u) == 0u) ++row;
                                std::fprintf(stderr, "strata serve: non-finite logits (#879) in a decode window at position %lld (row %d): its "
                                                     "tokens are not emitted, the request ends (DONE nonfinite) and the next request reads "
                                                     "its prompt from token 0\n", (long long) (p + row), row);
                                std::fflush(stderr);
                                nf_hit = true;
                                nan_flush = true;
                                nf = true;
                            }
                        } else if (nfm != 0u) {
                            nf_off = true;   // (the guard is off: the tokens go out as here, and the host path takes the next window)
                        }
                        if (!nf) {
                            for (int i = 0; i <= a; ++i) consumed.push_back(W[i]);
                            draft_offered += T - 1;
                            draft_accepted += a;
                            for (int d = 0; d < T - 1 && d < 8 && d <= a; ++d) { ++dp_tested[d]; dp_ok[d] += d < a; }
                            first_window = false;
                            for (int i = 0; i <= a && produced_n < cap_now() && !eos; ++i) {
                                std::printf("T %d\n", (int) ov[i]);
                                if (hold_on && (int64_t) ov[i] == req_hold_id) hold_on = false;
                                if (dump_on) dump_ids.push_back(ov[i]);
                                strata::core::progress_beat();
                                ++produced_n;
                                if (sfx_on) sfx.append(ov[i]);
                                eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) ov[i]) != o.eos_ids.end();
                            }
                            std::fflush(stdout);
                            ++rounds;
                            ++dec_windows;
                            dec_T += T;
                            chain_count_round(true, "");
                        }
                        if (!strata::metal_engine::chain_next((float) req_spec_min_p, S_mtp, &Tn, d2, p2, err)) {
                            chain_err(err);
                            return 1;
                        }
                        const bool more = !nf && !nf_off && !eos && produced_n < cap_now() && !stop_req.load() && p + a + 1 + 16 < o.max_context;
                        if (more) {
                            if (!strata::metal_engine::chain_submit(Tn, stop_bound || hold_on, (int64_t) produced_n, (int64_t) max_new,
                                                                    hold_on ? (int64_t) req_hold_n : -1, (int64_t) req_hold_id, err)) {
                                chain_err(err);
                                return 1;
                            }
                            x = ov[a];
                            p += a + 1;
                            W[0] = x;
                            W[1] = d2[0];
                            W[2] = d2[1];
                            T = Tn;
                            continue;
                        }
                        if (!strata::metal_engine::chain_end(drafts.data(), dprob.data(), (float) req_spec_min_p, err)) {
                            std::printf("ERR %s\n", err.c_str());
                            return 1;
                        }
                        if (nf) { finish = "nonfinite"; ended = true; }
                        else if (eos) { finish = "stop"; ended = true; }
                        else if (stop_req.load()) { finish = "cancel"; ended = true; }
                        else {   // the cap (the loop's condition ends it, as below), or near the context's end: the rounds below go on
                            ended = produced_n >= cap_now();
                            x = ov[a];
                            p += a + 1;
                        }
                        break;
                    }
                    dt_run += std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
                    if (ended) break;
                    continue;
                }
                chain_count_round(false, !req_chain ? chain_why.c_str() : first_window ? "the first window" : p + 16 >= o.max_context ? "the context's end"
                                                                                      : "after a chain (a guard-off non-finite round)");
#endif
