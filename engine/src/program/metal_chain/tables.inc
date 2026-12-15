// engine/src/program/metal_chain/tables.inc (included by generate.cpp) - the GPU-driven rounds' own draft policy and table (--draft-costs <file>.chain).
// STRATA_METAL_CHAIN=1, off by default; the Metal side is metal/src/engine/window_chain.inc.  A fragment of generate.cpp's text: it
// is compiled where the include line stands, with the names in scope there (the serve branch's load, after dc_init()).
#if defined(STRATA_GPU_METAL)
        // STRATA_METAL_CHAIN=1 with --draft-costs: the GPU-driven rounds' own policy and table (<file>.chain, key + chain_costs_key_part()):
        // swapped in (o.draft_costs with the rest) for the requests that run as a chain, out for those on the host path (a chain request's host rounds are its first
        // window, which no policy observes).  Chain off: nothing here, the key and the file are today's.
        const bool chain_tables = [] { const char* e = std::getenv("STRATA_METAL_CHAIN"); return e != nullptr && std::string(e) == "1"; }() &&
                                  !o.draft_costs.empty();
        strata::spec::DraftPolicy policy_chain(S);
        policy_chain.set_robust(spec_cost);
        policy_chain.set_sizes(policy.sizes());
        struct DcOther { std::string key, path, extra; bool learning = false, calib = false, shares_due = false, pcie_pending = false; strata::spec::CostFile file; };
        DcOther dc_other;
        dc_other.path = o.draft_costs + ".chain";
        dc_other.extra = chain_costs_key_part();
        bool policy_is_chain = false, chain_dc_ready = false;
#endif
