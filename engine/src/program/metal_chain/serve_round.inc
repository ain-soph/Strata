// engine/src/program/metal_chain/serve_round.inc (included by generate.cpp) - a serve request's decode rounds on the GPU (the chain), until the request ends or hands back to the host path's windows.
// STRATA_METAL_CHAIN=1, off by default; the Metal side is metal/src/engine/window_chain.inc.  A fragment of generate.cpp's text: it
// is compiled where the include line stands, with the names in scope there (the serve request's decode loop, before its host window).
#if defined(STRATA_GPU_METAL)
                const char* const chain_host = strata::metal_engine::chain_host_why(req_chain, chain_nf_off, first_window, chain_why.c_str());
                if (chain_host == nullptr) {
                    ChainPick pk;
                    {
                        const int r = chain_pick(p, S_mtp - 1, pk);   // (the first round: every row is the host's anyway)
                        if (r == 2) { std::printf("ERR %s\n", err.c_str()); return 1; }
                        if (r == 1) break;   // past the context: the request ends (the host path's rule below)
                    }
                    const Clock::time_point c0 = Clock::now();
                    auto lim = [&] {
                        strata::metal_engine::ChainLim l;
                        l.bound = stop_bound || hold_on; l.produced = (int64_t) produced_n; l.max_new = (int64_t) max_new;
                        l.hold_n = hold_on ? (int64_t) req_hold_n : -1; l.hold_id = (int64_t) req_hold_id;
                        return l;
                    };
                    // an error: every buffer in flight ends first (chain_end signals what they wait for), then ERR as a failed window
                    auto chain_err = [&](const std::string& e) {
                        std::string e2;
                        strata::metal_engine::chain_end(e2);
                        std::printf("ERR %s\n", e.c_str());
                    };
                    pk.w.mask = (1u << pk.T) - 1u;
                    strata::metal_engine::ChainSamp csp;
                    csp.sp = ver.chain_sampling();
                    csp.pen_tail = consumed.data() + pen_gen0;
                    csp.n_tail = (int64_t) (consumed.size() - pen_gen0);
                    csp.pen_h = hist_n;
                    if (!strata::metal_engine::chain_begin(pk.w, p, S_mtp - 1, lim(), o.eos_ids.data(), (int) o.eos_ids.size(), csp, err)) {
                        chain_err(err);
                        return 1;
                    }
                    // the policy's observations of the rounds, each fed when the round's GPU time is known (a round or two late)
                    struct ChainObs { int64_t round; int kind, T, T_mtp, a, match, chain_n, cm; bool from_sfx; };
                    std::deque<ChainObs> obs_q;
                    std::vector<std::pair<int64_t, double>> times;
                    auto obs_feed = [&](bool all) {
                        if (all || !obs_q.empty()) strata::metal_engine::chain_times(times);
                        while (!obs_q.empty()) {
                            const ChainObs& ob = obs_q.front();
                            auto it = std::find_if(times.begin(), times.end(), [&](const auto& t) { return t.first == ob.round; });
                            if (it == times.end()) {
                                if (!all) break;
                                obs_q.pop_front();   // (a round without its time: a failed chain's)
                                continue;
                            }
                            if (ob.kind == 2) policy.observe_forced(ob.T, it->second);
                            else if (ob.kind == 1) policy.observe(ob.from_sfx, ob.T, ob.a, ob.match, it->second);
                            else if (ob.kind == 3) policy.observe_chain(ob.T_mtp, ob.chain_n, ob.a, ob.cm, it->second);
                            obs_q.pop_front();
                        }
                        times.erase(std::remove_if(times.begin(), times.end(), [&](const auto& t) {
                                        return obs_q.empty() || t.first < obs_q.front().round; }), times.end());
                    };
                    bool ended = false, eos = false, nf = false, nf_off = false, dropped = false, ctx_end = false;
                    for (;;) {
                        strata::metal_engine::ChainAcc acc;
                        if (!strata::metal_engine::chain_accept(acc, err)) {
                            chain_err(err);
                            return 1;
                        }
                        const int a = acc.a;
                        const int T = acc.T;
                        // STOP before this round's outputs are taken: the round is dropped whole (serve_skip_stopped_window; STRATA_SERVE_STOP_SKIP=0
                        // keeps it, as the host path keeps its window)
                        if (!strata::metal_engine::chain_go(strata::metal_engine::chain_drop_on_stop(stop_skip, stop_req.load()), &dropped, err)) {
                            chain_err(err);
                            return 1;
                        }
                        if (dropped) {
                            if (!strata::metal_engine::chain_end(err)) { std::printf("ERR %s\n", err.c_str()); return 1; }
                            finish = "cancel";
                            ended = true;
                            break;
                        }
                        // #879 (Verifier::run's row check and note_nonfinite): a round whose logits are not all finite emits nothing
                        uint32_t nfm = acc.nf;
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
                            nf_off = true;   // (the guard is off: the tokens go out as here, and the host path takes the request's next windows)
                        }
                        if (!nf) {
                            if (pk.from_sfx) { ++sfx_windows; sfx_drafts += T - 1; sfx_ok += a; }
                            if (pk.chain_n > 0) { ++chain_windows; chain_drafts += pk.chain_n; chain_ok += std::max(0, a - (pk.T_mtp - 1)); }
                            if (!pk.from_sfx)
                                for (int d = 0; d < pk.T_mtp - 1 && d < 8 && d <= a; ++d) { ++dp_tested[d]; dp_ok[d] += d < a; }
                            for (int i = 0; i <= a; ++i) consumed.push_back(acc.W[i]);
                            draft_offered += T - 1;
                            draft_accepted += a;
                            first_window = false;
                            for (int i = 0; i <= a && produced_n < cap_now() && !eos; ++i) {
                                std::printf("T %d\n", (int) acc.out[i]);
                                if (hold_on && (int64_t) acc.out[i] == req_hold_id) hold_on = false;
                                if (dump_on) dump_ids.push_back(acc.out[i]);
                                strata::core::progress_beat();
                                ++produced_n;
                                if (sfx_on) sfx.append(acc.out[i]);
                                if (o.lookup_chain > 0) extra_sources_append(&acc.out[i], 1);
                                eos = std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) acc.out[i]) != o.eos_ids.end();
                            }
                            std::fflush(stdout);
                            ++rounds;
                            ++dec_windows;
                            dec_T += T;
                            chain_count_round(true, "");
                        }
                        // a lookup window wider than the MTP's that the next round may take (chain_pick's suffix proposal and the policy's size
                        // for it; the drafts, still to come, decide): its buffer encoded now, while the GPU drafts, instead of late at the submit
                        if (!nf && !eos && produced_n < cap_now() && !stop_req.load() && o.suffix_draft > 0 && !trace_nopick) {
                            const int kk = sfx.propose(S_look - 1, sbuf.data());
                            const unsigned ts = policy.lookup_sizes(kk, sfx.last_match(), dc_learning ? S_look - 1 : 0);
                            for (int t = S_mtp + 1; t <= strata::metal_engine::kChainMaxT; ++t)
                                if ((ts >> t) & 1u) strata::metal_engine::chain_precode(t);
                        }
                        // the round's drafts as MtpDrafter::draft hands them over: up to the first below min-p, zero past it
                        int nd = 0;
                        const bool want_drafts = !nf && !eos && produced_n < cap_now();
                        if (want_drafts || nf_off) {
                            for (int j = 0; j < S_mtp - 1; ++j) {
                                if (!strata::metal_engine::chain_draft(j, &drafts[(size_t) j], &dprob[(size_t) j], err)) {
                                    chain_err(err);
                                    return 1;
                                }
                                ++nd;
                                if (req_spec_min_p > 0.0 && dprob[(size_t) j] < (float) req_spec_min_p) break;
                            }
                            for (int j = nd; j < mtp.max_t() - 1 && j < (int) drafts.size(); ++j) { drafts[(size_t) j] = 0; dprob[(size_t) j] = 0.0f; }
                        }
                        // the draft policy's observation of the round (as below; the round's time comes later, its GPU time)
                        if (!nf) {
                            if (spec_cost && !pk.from_sfx && !pk.win_forced) policy.observe_probs(dwin_s.data(), pk.T_mtp - 1, a);
                            const double busy_age = std::chrono::duration<double>(Clock::now() - dc_busy_since).count();
                            int kind = 0;
                            if (!eos && pk.chain_n == 0 && ((pk.sfx_pad > 0 && pk.from_sfx) || pk.win_forced)) kind = 2;
                            else if (!eos && pk.chain_n == 0) kind = 1;
                            else if (!eos) kind = 3;
                            if (dc_learning || dc_calib) policy.set_busy_age(busy_age);
                            if (kind != 0) obs_q.push_back({acc.round, kind, T, pk.T_mtp, a, pk.sfx_match, pk.chain_n, pk.cm, pk.from_sfx});
                            obs_feed(false);
                        }
                        const bool more = !nf && !nf_off && !eos && produced_n < cap_now() && !stop_req.load();
                        if (more) {
                            x = acc.out[a];
                            p += a + 1;
                            const int r = chain_pick(p, nd, pk);
                            if (r == 2) { chain_err(err); return 1; }
                            if (r == 0) {
                                if (!strata::metal_engine::chain_submit(pk.w, lim(), err)) {
                                    chain_err(err);
                                    return 1;
                                }
                                continue;
                            }
                            ctx_end = true;   // past the context: the request ends, as the host path's `p + T > max_context` does
                        }
                        if (!strata::metal_engine::chain_end(err)) {
                            std::printf("ERR %s\n", err.c_str());
                            return 1;
                        }
                        obs_feed(true);
                        if (nf) { finish = "nonfinite"; ended = true; }
                        else if (eos) { finish = "stop"; ended = true; }
                        else if (ctx_end) ended = true;
                        else if (stop_req.load()) { finish = "cancel"; ended = true; }
                        else {   // the cap (the loop's condition ends it, as below), or a guard-off non-finite round: the host path goes on
                            ended = produced_n >= cap_now();
                            x = acc.out[a];
                            p += a + 1;
                            if (nf_off) {   // (for the rest of the request, with the host path's table)
                                chain_nf_off = true;
                                chain_tables_use(false);
                            }
                        }
                        break;
                    }
                    dt_run += std::chrono::duration<double, std::milli>(Clock::now() - c0).count();
                    if (ended) break;
                    continue;
                }
                chain_count_round(false, chain_host);
#endif
