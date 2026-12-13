// engine/src/program/metal_chain/cli_round.inc (included by generate.cpp) - the CLI's decode rounds on the GPU, until max_new, an end token or the context's end.
// STRATA_METAL_CHAIN=1, off by default; the Metal side is metal/src/engine/window_chain.inc.  A fragment of generate.cpp's text: it
// is compiled where the include line stands, with the names in scope there (strata generate's decode loop, before its host window).
#if defined(STRATA_GPU_METAL)
            if (cli_chain && !first_window) {
                CliPick pk;
                if (!cli_pick(S_mtp - 1, pk)) goto chain_host_round;
                {
                    pk.w.mask = (1u << pk.T) - 1u;
                    auto chain_err = [&](const std::string& e) {   // every buffer in flight ends first
                        std::string e2;
                        strata::metal_engine::chain_end(e2);
                        std::fprintf(stderr, "strata generate: %s\n", e.c_str());
                    };
                    strata::metal_engine::ChainSamp csp;
                    csp.sp = ver.chain_sampling();   // (the CLI's sampling has no penalties)
                    if (!strata::metal_engine::chain_begin(pk.w, p, S_mtp - 1, strata::metal_engine::ChainLim{}, o.eos_ids.data(),
                                                           (int) o.eos_ids.size(), csp, err)) {
                        chain_err(err);
                        return 1;
                    }
                    struct CliObs { int64_t round; int T, T_mtp, a, match, chain_n, cm; bool from_sfx; };
                    std::deque<CliObs> obs_q;
                    std::vector<std::pair<int64_t, double>> times;
                    auto obs_feed = [&](bool all) {
                        if (all || !obs_q.empty()) strata::metal_engine::chain_times(times);
                        while (!obs_q.empty()) {
                            const CliObs& ob = obs_q.front();
                            auto it = std::find_if(times.begin(), times.end(), [&](const auto& t) { return t.first == ob.round; });
                            if (it == times.end()) {
                                if (!all) break;
                                obs_q.pop_front();
                                continue;
                            }
                            if (ob.chain_n == 0) policy.observe(ob.from_sfx, ob.T, ob.a, ob.match, it->second);
                            else policy.observe_chain(ob.T_mtp, ob.chain_n, ob.a, ob.cm, it->second);
                            obs_q.pop_front();
                        }
                        times.erase(std::remove_if(times.begin(), times.end(), [&](const auto& t) {
                                        return obs_q.empty() || t.first < obs_q.front().round; }), times.end());
                    };
                    bool eos = false, more = false;
                    Clock::time_point tr = t0;
                    for (;;) {
                        strata::metal_engine::ChainAcc acc;
                        bool dropped = false;
                        if (!strata::metal_engine::chain_accept(acc, err) || !strata::metal_engine::chain_go(false, &dropped, err)) {
                            chain_err(err);
                            return 1;
                        }
                        const int a = acc.a, T = acc.T;   // (the CLI loop has no #879 check; the GPU clamps an all-NaN row's ids)
                        ++window_hist[(size_t) T];
                        ++rounds;
                        chain_count_round(true, "");
                        drafts_total += T - 1;
                        drafts_ok += a;
                        ++accepted_hist[(size_t) a];
                        for (int i = 0; i <= a && (int64_t) produced.size() < max_new && !eos; ++i) {
                            produced.push_back(acc.out[i]);
                            if (sfx_on) sfx.append(acc.out[i]);
                            if (o.lookup_chain > 0) extra_sources_append(&acc.out[i], 1);
                            eos = o.stop_eos && std::find(o.eos_ids.begin(), o.eos_ids.end(), (int64_t) acc.out[i]) != o.eos_ids.end();
                        }
                        strata::core::progress_beat();
                        more = !eos && (int64_t) produced.size() < max_new;
                        if (more && o.suffix_draft > 0) {   // a lookup window the next round may take: encoded now, ahead of the drafts (as serve's)
                            const int kk = sfx.propose(o.spec - 1, sbuf.data());
                            const unsigned ts = policy.lookup_sizes(kk, sfx.last_match());
                            for (int t = S_mtp + 1; t <= strata::metal_engine::kChainMaxT; ++t)
                                if ((ts >> t) & 1u) strata::metal_engine::chain_precode(t);
                        }
                        int nd = 0;
                        if (more) {   // the round's drafts as MtpDrafter::draft hands them over: up to the first below min-p, zero past it
                            for (int j = 0; j < S_mtp - 1; ++j) {
                                if (!strata::metal_engine::chain_draft(j, &drafts[(size_t) j], &dprob[(size_t) j], err)) {
                                    chain_err(err);
                                    return 1;
                                }
                                ++nd;
                                if (o.spec_min_p > 0.0 && dprob[(size_t) j] < (float) o.spec_min_p) break;
                            }
                            for (int j = nd; j < mtp.max_t() - 1 && j < (int) drafts.size(); ++j) { drafts[(size_t) j] = 0; dprob[(size_t) j] = 0.0f; }
                        }
                        x = acc.out[a];
                        p += a + 1;
                        const Clock::time_point tn = Clock::now();
                        if (spec_trace != nullptr) {
                            std::fprintf(spec_trace, "%d %d %d %.3f", T, a, pk.from_sfx ? 1 : 0, std::chrono::duration<double, std::milli>(tn - tr).count());
                            for (int i = 0; i < o.spec - 1; ++i) std::fprintf(spec_trace, " %.4f", (double) dwin[(size_t) i]);
                            std::fprintf(spec_trace, "\n");
                        }
                        tr = tn;
                        if (spec_cost && !pk.from_sfx) policy.observe_probs(dwin.data(), pk.T_mtp - 1, a);
                        obs_q.push_back({acc.round, T, pk.T_mtp, a, pk.sfx_match, pk.chain_n, pk.cm, pk.from_sfx});
                        obs_feed(false);
                        if (more && cli_pick(nd, pk)) {
                            if (!strata::metal_engine::chain_submit(pk.w, strata::metal_engine::ChainLim{}, err)) {
                                chain_err(err);
                                return 1;
                            }
                            if (rounds % 64 == 0)
                                std::fprintf(stderr, "strata generate: position %lld, %lld tokens, %lld rounds\n", (long long) p,
                                             (long long) produced.size(), (long long) rounds);
                            continue;
                        }
                        if (!strata::metal_engine::chain_end(err)) {
                            std::fprintf(stderr, "strata generate: %s\n", err.c_str());
                            return 1;
                        }
                        obs_feed(true);
                        break;
                    }
                    total_ms += std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                    if (eos) break;
                    continue;   // max_new ends the loop; no room for a window at the context's end: the rounds below go on
                }
            }
        chain_host_round:
            chain_count_round(false, !cli_chain ? chain_why.c_str() : first_window ? "the first window" : "the context's end");
#endif
