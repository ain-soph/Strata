// engine/src/program/metal_chain/serve_begin.inc (included by generate.cpp) - a serve request's choice of the GPU-driven rounds.
// STRATA_METAL_CHAIN=1, off by default; the Metal side is metal/src/engine/window_chain.inc.  A fragment of generate.cpp's text: it
// is compiled where the include line stands, with the names in scope there (the serve loop, before the request's decode loop).
#if defined(STRATA_GPU_METAL)
            // STRATA_METAL_CHAIN=1 (qwen4-fused step 1, off by default): this request's decode rounds GPU-driven (window.cpp
            // Window::gr_*; the CLI loop's comment).  A greedy MTP request with none of the per-round host features below; it starts
            // after the first window, and the rows each round commits, prints and bounds (serve_stop_bound / the hold, with the
            // request's 64-bit ids and counts) are this loop's.  #879: the GPU marks a round whose logits are not all finite (and
            // STRATA_NAN_INJECT counts its rounds as windows): none of its tokens is emitted and the request ends nonfinite, as below.
            // STOP is seen before the next round is committed: the round in flight completes, as here (Metal commits every window);
            // nothing past it is queued.  A failed round (its command buffer, a PLE read) ends the request with ERR, like a failed
            // window here, after every buffer in flight has ended.  Inside a chain the window sizes follow the min-p rule alone (no
            // suffix lookups, no cost-table exploration).
            static const bool chain_env = [] { const char* e = std::getenv("STRATA_METAL_CHAIN"); return e != nullptr && std::string(e) == "1"; }();
            std::string chain_why = "STRATA_METAL_CHAIN off";   // (the host rounds' reason, chain_count)
            const bool req_chain = [&] {
                if (!chain_env) return false;
                std::string& why = chain_why;
                if (!use_mtp || req_df2) why = "no MTP drafter";
                else if (gated_proposal) why = "probabilistic drafts";
                else if (!req_sp.greedy || hist_n > 0 || !req_bias.empty()) why = "a sampled or penalised head";
                else if (req_logprobs >= 0) why = "logprobs";
                else if (fol != nullptr || df2_trace != nullptr || o.lookup_chain > 0 || spec_cost) why = "a diagnostic switch";
                else if (S_mtp != 3 || o.batch != 0 || pipe || kvg.on) why = "not one plain sequence with --spec 3";
                else if (chain_nan_inject_set()) why = "STRATA_NAN_INJECT (a test hook counting the host path's windows)";
                else if (!strata::metal_engine::chain_able(why)) {}
                else return true;
                static std::set<std::string> said;
                if (said.insert(why).second) std::fprintf(stderr, "strata serve: STRATA_METAL_CHAIN: a request decodes as before (%s)\n", why.c_str());
                return false;
            }();
#endif
