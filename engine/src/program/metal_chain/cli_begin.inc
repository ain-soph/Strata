// engine/src/program/metal_chain/cli_begin.inc (included by generate.cpp) - the CLI's choice of the GPU-driven rounds.
// STRATA_METAL_CHAIN=1, off by default; the Metal side is metal/src/engine/window_chain.inc.  A fragment of generate.cpp's text: it
// is compiled where the include line stands, with the names in scope there (strata generate, before its decode loop).
#if defined(STRATA_GPU_METAL)
        // STRATA_METAL_CHAIN=1 (qwen4-fused step 1, off by default): GPU-driven decode rounds (window.cpp Window::gr_*).  One
        // command buffer a round - verify window, the accepted count and the commit on the GPU, the MTP draft round, the GDN fold -
        // committed by this thread before the one in flight ends, from the drafts' probabilities the GPU leaves in a ring.  The
        // emitted tokens are this loop's: the rounds compute the same rows; only the window sizes follow the min-p rule alone
        // (no suffix lookups inside a chain).  It starts after the first window and hands back to this loop near the context's end.
        // STRATA_SPEC_TRACE gets a line a round (T, a, 0, the round's wall time, the draft probabilities its T came from), as below.
        std::string chain_why = "STRATA_METAL_CHAIN off";   // (the host rounds' reason, chain_count)
        const bool cli_chain = [&] {
            const char* e = std::getenv("STRATA_METAL_CHAIN");
            if (e == nullptr || std::string(e) != "1") return false;
            std::string& why = chain_why;
            if (!use_mtp || spec_uses_df2) why = "no MTP drafter";
            else if (gated_proposal) why = "probabilistic drafts";
            else if (!(sp.greedy || sp.temperature <= 0.0f)) why = "a sampled head";
            else if (!follow.empty() || hashes != nullptr || !t_cycle.empty() || o.spec_corrupt > 0 || o.lookup_chain > 0 || spec_cost)
                why = "a diagnostic switch";
            else if (S_mtp != 3 || o.spec != 3) why = "--spec 3 only";
            else if (!strata::metal_engine::chain_able(why)) {}
            else return true;
            std::fprintf(stderr, "strata generate: STRATA_METAL_CHAIN: off (%s)\n", why.c_str());
            return false;
        }();
#endif
