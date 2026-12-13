// engine/src/program/metal_chain/serve_begin.inc (included by generate.cpp) - a serve request's choice of the GPU-driven rounds (with their draft-costs table and window rule, chain_pick).
// STRATA_METAL_CHAIN=1, off by default; the Metal side is metal/src/engine/window_chain.inc.  A fragment of generate.cpp's text: it
// is compiled where the include line stands, with the names in scope there (the serve loop, before the request's decode loop).
#if defined(STRATA_GPU_METAL)
            // STRATA_METAL_CHAIN=1 (off by default): this request's decode rounds GPU-driven (window.cpp Window::gr_*,
            // strata/program/metal_chain.hpp).  An MTP request, greedy or (P2) sampled, penalised or biased: the rounds sample as
            // Verifier::run does (its SampArgs, Philox(seed, the row's position), the penalty rows of consumed[pen_gen0 ..] and the
            // window, which the GPU keeps as the rounds commit).  It starts after the first window.  Every round's window is this
            // loop's (chain_pick below = the window rule here: the min-p rule over the drafts, suffix lookups by the draft policy, the
            // lookup chain, a learning stretch's forced sizes; the host's rows go to the GPU by a mask, the MTP's stay there), and the
            // rows each round commits, prints and bounds (serve_stop_bound / the hold, with the request's 64-bit ids and counts) are
            // this loop's.  #879: the GPU marks a round whose logits are not all finite: none of its tokens is emitted and the request ends nonfinite, as below.  STOP: the host takes each round's
            // outputs before the GPU commits the round; a STOP seen by then drops the round whole (serve_skip_stopped_window's rule:
            // not committed, not printed - the session ends at the rows the client was sent).  The draft policy learns from the rounds'
            // GPU times (a round or two late).  A failed round (its command buffer, a PLE read) ends the request with ERR, like a
            // failed window here, after every buffer in flight has ended.
            static const bool chain_env = [] { const char* e = std::getenv("STRATA_METAL_CHAIN"); return e != nullptr && std::string(e) == "1"; }();
            // STRATA_METAL_CHAIN_ALT=1 (bench only): a request with an odd max_new decodes on the host path (with the host rounds' table), so a
            // client interleaves the two arms request by request in one server
            static const bool chain_alt = [] { const char* e = std::getenv("STRATA_METAL_CHAIN_ALT"); return e != nullptr && std::string(e) == "1"; }();
            std::string chain_why = "STRATA_METAL_CHAIN off";   // (the host rounds' reason, chain_count)
            const bool req_chain = [&] {
                if (!chain_env) return false;
                std::string& why = chain_why;
                if (!use_mtp || req_df2 || use_df2) why = "no MTP drafter alone";
                else if (gated_proposal || mtp.prob()) why = "probabilistic drafts";
                else if (mtp.coupled()) why = "coupled sampled drafts";
                else if (req_logprobs >= 0) why = "logprobs";
                else if (fol != nullptr || df2_trace != nullptr) why = "a diagnostic switch";
                else if (S_mtp < 2 || S_mtp > strata::metal_engine::kChainMaxT || pipe || kvg.on) why = "not one plain sequence with MTP windows of 2..8";
                else if (o.batch != 0 && (admit_slot >= 0 || std::any_of(bs.begin(), bs.end(), [](const BSlot& b) { return b.active; })))
                    why = "batch slots are active";
                else if (chain_alt && (max_new & 1)) why = "STRATA_METAL_CHAIN_ALT=1 and an odd max_tokens (bench: the arms interleaved request by request)";
                else if (chain_nan_inject_set()) why = "STRATA_NAN_INJECT (a test hook counting the host path's windows)";
                else if (!strata::metal_engine::chain_able(why)) {}
                else return true;
                static std::set<std::string> said;
                if (said.insert(why).second) std::fprintf(stderr, "strata serve: STRATA_METAL_CHAIN: a request decodes as before (%s)\n", why.c_str());
                return false;
            }();
            // the rounds' own draft policy and table (see chain_tables), or the host path's
            auto chain_tables_use = [&](bool chain) {
                if (!chain_tables || chain == policy_is_chain) return;
                std::swap(policy, policy_chain);
                std::swap(dc_key, dc_other.key); std::swap(o.draft_costs, dc_other.path); std::swap(dc_key_extra, dc_other.extra);
                std::swap(dc_learning, dc_other.learning); std::swap(dc_calib, dc_other.calib); std::swap(dc_file, dc_other.file);
                std::swap(dc_shares_due, dc_other.shares_due); std::swap(dc_pcie_pending, dc_other.pcie_pending);
                policy_is_chain = chain;
                if (chain && !chain_dc_ready) {
                    chain_dc_ready = true;
                    dc_init();
                }
            };
            chain_tables_use(req_chain);
            // a round with non-finite logits under STRATA_NAN_GUARD=0: its tokens went out, and the rest of the request decodes on the host
            // path (with the host path's table) - metal_chain.hpp chain_host_why
            bool chain_nf_off = false;
            // a chain round's window (the window rule below, for MTP drafts alone; drafts / dprob hold the round before's drafts as
            // MtpDrafter::draft leaves them: zero past the first below min-p)
            struct ChainPick {
                int T = 1, T_mtp = 1, sfx_match = 0, sfx_pad = 0, chain_n = 0, cm = 0;
                bool from_sfx = false, win_forced = false;
                strata::metal_engine::ChainWin w;
            };
            auto chain_pick = [&](int64_t pos, int n_drafts, ChainPick& k) -> int {   // 0 ok, 1 past the context (the request ends), 2 ERR
                k = ChainPick{};
                policy.set_context(pos);
                int T = S_mtp;
                {
                    strata::spec::WindowRuleIn wr;
                    wr.use_mtp = use_mtp; wr.draft_on = draft_on; wr.df2_active = false; wr.spec_cost = spec_cost; wr.first_window = false;
                    wr.chain_rows = chain_rows; wr.cap = S_mtp; wr.start = T; wr.spec_min_p = req_spec_min_p;
                    wr.draft_conf = o.draft_conf; wr.dprob = dprob.data();
                    T = strata::spec::choose_window(wr);
                }
                if (o.suffix_draft > 0) {
                    const int kk = sfx.propose(S_look - 1, sbuf.data());
                    k.sfx_match = sfx.last_match();
                    if (kk > 0 && sbuf[0] == drafts[0]) {
                        const strata::spec::DraftPolicy::Pick pk = policy.choose(T, kk, k.sfx_match, dc_learning ? S_look - 1 : 0);
                        if (pk.lookup && !trace_nopick && pk.t - 1 <= (int) sbuf.size()) {
                            T = pk.t; k.from_sfx = true;
                            if (pk.pad > 0) {
                                k.sfx_pad = pk.pad;
                                for (int i = kk; i < kk + pk.pad; ++i) sbuf[(size_t) i] = sbuf[(size_t) kk - 1];
                            }
                        }
                        if (pk.lookup && !trace_nopick && o.lookup_max_t > 0) {
                            const int t = graph_fits(T);
                            if (t < 0) return 2;
                            T = t;
                        }
                    } else if (kk == 0 && dc_learning && !trace_nopick) {
                        const int s = policy.explore_lookup(std::min<int>(S_look, (int) sbuf.size() + 1));
                        if (s > 0) {
                            T = s; k.from_sfx = true; k.sfx_pad = s - 1; k.sfx_match = 0;
                            for (int i = 0; i < s - 1; ++i) sbuf[(size_t) i] = drafts[0];
                            if (o.lookup_max_t > 0) {
                                const int t = graph_fits(T);
                                if (t < 0) return 2;
                                T = t;
                            }
                        }
                    }
                }
                std::copy(dprob.begin(), dprob.begin() + (std::ptrdiff_t) std::min<size_t>(dprob.size(), 8), dwin_s.begin());
                if (o.lookup_chain > 0 && !k.from_sfx && T < S) {
                    int csrc = -1;
                    const int nt = chain_tail(sfx, drafts.data(), T - 1, ctail);
                    k.chain_n = strata::spec::propose_from_sources(lookup_src, ctail.data(), nt, T - 1,
                                                                   std::min(o.lookup_chain, S_look - T), o.lookup_chain_min,
                                                                   cbuf.data(), &k.cm, &csrc);
                    if (k.chain_n > 0 && !chain_fixed) {
                        double p_mtp = 1.0;
                        for (int i = 0; i < T - 1; ++i) p_mtp *= dprob[(size_t) i];
                        k.chain_n = policy.chain(T, p_mtp, k.chain_n, k.cm);
                    }
                    if (k.chain_n > 0 && o.lookup_max_t > 0) {
                        const int t = graph_fits(T + k.chain_n);
                        if (t < 0) return 2;
                        k.chain_n = std::max(0, t - T);
                    }
                }
                if (dc_learning && !k.from_sfx && k.chain_n == 0) {
                    const int sx = policy.explore_window(T, std::min<int>(S_mtp, (int) drafts.size() + 1));
                    if (sx > 0 && pos + sx <= o.max_context) { T = sx; k.win_forced = true; }
                }
                k.T_mtp = T;
                T += k.chain_n;
                if (pos + T > o.max_context) return 1;
                if (T > strata::metal_engine::kChainMaxT) { err = "metal chain: a window of " + std::to_string(T) + " rows"; return 2; }
                k.T = T;
                k.w.T = T;
                k.w.W[0] = x;
                for (int i = 1; i < k.T_mtp; ++i) {
                    k.w.W[i] = k.from_sfx ? sbuf[(size_t) i - 1] : drafts[(size_t) i - 1];
                    // a row the MTP drafted this round is the GPU's; a lookup row or a forced row past the drafts is the host's
                    if (k.from_sfx || i > n_drafts) k.w.mask |= 1u << i;
                }
                for (int i = 0; i < k.chain_n; ++i) {
                    k.w.W[k.T_mtp + i] = cbuf[(size_t) i];
                    k.w.mask |= 1u << (k.T_mtp + i);
                }
                // K4: the round's drafts stop at the first below min-p when the next window's rule is min-p alone
                k.w.k4 = req_spec_min_p > 0.0 && !spec_cost && o.draft_conf <= 0.0 && o.lookup_chain == 0;
                k.w.k4_min_p = (float) req_spec_min_p;
                return 0;
            };
#endif
