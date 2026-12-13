// engine/src/program/metal_chain/cli_begin.inc (included by generate.cpp) - the CLI's choice of the GPU-driven rounds and their window rule (cli_pick).
// STRATA_METAL_CHAIN=1, off by default; the Metal side is metal/src/engine/window_chain.inc.  A fragment of generate.cpp's text: it
// is compiled where the include line stands, with the names in scope there (strata generate, before its decode loop).
#if defined(STRATA_GPU_METAL)
        // STRATA_METAL_CHAIN=1 (off by default): GPU-driven decode rounds (window.cpp Window::gr_*, strata/program/metal_chain.hpp).
        // One command buffer a round - verify window, the accepted count and the commit on the GPU, the MTP draft round, the GDN fold -
        // committed by this thread before the one in flight ends.  Every round's window is this loop's rule (cli_pick below: the
        // min-p rule over the drafts, a suffix lookup by the draft policy, the lookup chain, the window's room at the context's end);
        // the host's rows go to the GPU by a mask, the MTP's stay there.  The policy learns from the rounds' GPU times (a round or two
        // late).  It starts after the first window.  STRATA_SPEC_TRACE gets a line a round (T, a, lookup, the round's wall time, the
        // draft probabilities its T came from), as below.
        std::string chain_why = "STRATA_METAL_CHAIN off";   // (the host rounds' reason, chain_count)
        const bool cli_chain = [&] {
            const char* e = std::getenv("STRATA_METAL_CHAIN");
            if (e == nullptr || std::string(e) != "1") return false;
            std::string& why = chain_why;
            if (!use_mtp || spec_uses_df2) why = "no MTP drafter";
            else if (gated_proposal || mtp.prob()) why = "probabilistic drafts";
            else if (!(sp.greedy || sp.temperature <= 0.0f)) why = "a sampled head";
            else if (!follow.empty() || hashes != nullptr || !t_cycle.empty() || o.spec_corrupt > 0) why = "a diagnostic switch";
            else if (S_mtp < 2 || S_mtp > strata::metal_engine::kChainMaxT) why = "MTP windows of 2..8 only";
            else if (chain_nan_inject_set()) why = "STRATA_NAN_INJECT (a test hook counting the host path's windows)";
            else if (!strata::metal_engine::chain_able(why)) {}
            else return true;
            std::fprintf(stderr, "strata generate: STRATA_METAL_CHAIN: off (%s)\n", why.c_str());
            return false;
        }();
        if (cli_chain) strata::metal_engine::chain_prewarm(S_mtp - 1);
        struct CliPick { int T = 1, T_mtp = 1, sfx_match = 0, chain_n = 0, cm = 0; bool from_sfx = false; strata::metal_engine::ChainWin w; };
        // the window of a chain round at p (the rule below, for MTP drafts alone; drafts / dprob hold the round before's drafts as
        // MtpDrafter::draft leaves them).  false: no room (the context's end)
        auto cli_pick = [&](int nd, CliPick& k) -> bool {
            k = CliPick{};
            int T = S_mtp;
            policy.set_context(p);
            {
                strata::spec::WindowRuleIn wr;
                wr.use_mtp = use_mtp; wr.draft_on = draft_on; wr.df2_active = false; wr.spec_cost = spec_cost; wr.first_window = false;
                wr.chain_rows = chain_rows; wr.cap = S_mtp; wr.start = T; wr.spec_min_p = o.spec_min_p;
                wr.draft_conf = o.draft_conf; wr.dprob = dprob.data();
                T = strata::spec::choose_window(wr);
            }
            std::copy(dprob.begin(), dprob.begin() + (std::ptrdiff_t) o.spec, dwin.begin());
            if (o.suffix_draft > 0) {
                const int kk = sfx.propose(o.spec - 1, sbuf.data());
                k.sfx_match = sfx.last_match();
                if (kk > 0 && sbuf[0] == drafts[0]) {
                    const strata::spec::DraftPolicy::Pick pk = policy.choose(T, kk, k.sfx_match);
                    if (pk.lookup) { T = pk.t; k.from_sfx = true; }
                }
            }
            const int room = (int) std::min<int64_t>(win_cap, o.max_context - p);
            T = std::min(T, room);
            if (T < 1) return false;
            if (o.lookup_chain > 0 && !k.from_sfx && T < room) {
                int csrc = -1;
                const int nt = chain_tail(sfx, drafts.data(), T - 1, ctail);
                k.chain_n = strata::spec::propose_from_sources(lookup_src, ctail.data(), nt, T - 1, std::min(o.lookup_chain, room - T),
                                                               o.lookup_chain_min, cbuf.data(), &k.cm, &csrc);
                if (k.chain_n > 0 && std::getenv("STRATA_LOOKUP_CHAIN_FIXED") == nullptr) {
                    double p_mtp = 1.0;
                    for (int i = 0; i < T - 1; ++i) p_mtp *= dprob[(size_t) i];
                    k.chain_n = policy.chain(T, p_mtp, k.chain_n, k.cm);
                }
            }
            k.T_mtp = T;
            T += k.chain_n;
            if (p + T > o.max_context || T > strata::metal_engine::kChainMaxT) return false;
            k.T = T;
            k.w.T = T;
            k.w.W[0] = x;
            for (int i = 1; i < k.T_mtp; ++i) {
                k.w.W[i] = k.from_sfx ? sbuf[(size_t) i - 1] : drafts[(size_t) i - 1];
                if (k.from_sfx || i > nd) k.w.mask |= 1u << i;
            }
            for (int i = 0; i < k.chain_n; ++i) {
                k.w.W[k.T_mtp + i] = cbuf[(size_t) i];
                k.w.mask |= 1u << (k.T_mtp + i);
            }
            k.w.k4 = o.spec_min_p > 0.0 && !spec_cost && o.draft_conf <= 0.0 && o.lookup_chain == 0;
            k.w.k4_min_p = (float) o.spec_min_p;
            return true;
        };
#endif
