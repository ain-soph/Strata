// metal/src/engine/window_chain_members.inc (included by window.cpp inside class Window) - the GPU-driven decode rounds' members:
// their interface (gr_*, public) and state (private).  STRATA_METAL_CHAIN=1, off by default; the code is window_chain.inc.  Kept
// out of window.cpp so that the class there carries one include line for the rounds.
    // ---- GPU-driven rounds (qwen4-fused step 1, STRATA_METAL_CHAIN=1; off by default: nothing below runs otherwise).
    // One command buffer a round: the verify window (its tokens embedded on the GPU, the PLE projections after layer 0
    // behind an event the host signals once the PLE table rows are in emb_), then on the GPU what the host did between
    // command buffers (msl/chain.metal: the accepted count with the stop bound, the QSA tail undo, the PLE history, the
    // draft round's inputs), the MTP draft round, the next round's inputs, and the GDN fold of the kept rows.  The host
    // encodes the next round's three window sizes while the GPU runs, reads each round's outputs and drafts from a ring
    // the GPU writes once the round's publish event says they are written, and commits the size the drafts' probabilities
    // pick before the running buffer ends.  While a round is in flight the host writes only: the next round's GrLim slot
    // (before committing it), emb_ (after the running round's drafts are published: its PLE projections are done), and
    // M-RoPE cells far ahead of every round in flight.
public:
    // the request's bound (serve_stop_bound / serve_hold_remaining) in the host's 64-bit terms
    struct GrLimits { bool bound = false; int64_t produced = 0, max_new = 0, hold_n = -1, hold_id = -1; };
    struct GrAcc { int a = 0, T = 0; int64_t p = 0; int32_t W[3] = {}, out[3] = {}; uint32_t nf = 0; };
    struct GrNext { int T = 1; int32_t d[2] = {}; float pr[2] = {}; bool have1 = false; };
    bool gr_able(std::string& why);
    bool gr_begin(const int32_t* W, int Tn, int64_t p, const GrLimits& lim, const int64_t* eos, int n_eos, std::string& err);
    bool gr_accept(GrAcc& acc, std::string& err);
    bool gr_next(float min_p, int cap, GrNext& nx, std::string& err);
    bool gr_submit(int Tn, const GrLimits& lim, std::string& err);
    bool gr_end(int32_t* drafts, float* probs, float min_p, std::string& err);
    bool gr_active() const { return gr_live_; }
    void gr_report(FILE* f);
    void gr_prewarm();
private:
    void gr_init();
    int lgr_ = -1;
    bool gr_ready_ = false, gr_live_ = false, gr_t1fold_ = true, gr_nocommit_ = false, gr_failed_ = false;
    std::string gr_err_;
    int gr_neos_ = 0;               // the end tokens in geos_
    mtl::Buffer gctl_, gring_, gchR_, glim_, geos_, gnf_, glp_;
    struct GrVar { std::vector<mtl::Dispatch> ds; std::vector<size_t> waits; std::vector<std::pair<size_t, int>> sigs; };
    // three publish events a round (after chain_accept, draft 0, draft 1): the outputs come ~1 ms before the drafts, so the next
    // window's first PLE rows are read meanwhile, and a STOP that answers the round's tokens still lands before the next round is
    // committed (the host path's reaction time between windows).  (One event a round, after draft 1, was measured 2-4% slower on
    // qwen4-fused and is not kept.)
    std::map<int, GrVar> gvar_;
    int gr_mq_qa_ = -1, gr_mq_am_ = -1;   // mtp_encode inside a round: its QsaArgs from gctl_ at these offsets
    GrVar& gr_var(int Tn, int hp, bool sel, bool split);
    void gr_fold(std::vector<mtl::Dispatch>& ds, int Tn, int hp);
    void* gr_encode(int Tn, int hp, bool sel, bool split, int64_t round, uint64_t ev, int pre_fold, int pre_fold_hp, bool iota);
    bool gr_sel(int64_t p, int Tn) const { return !(fuse_ && p + Tn <= G_BUD); }
    void gr_precode();
    void gr_ple_rows(const int32_t* tok, int n, uint32_t* rows) const;
    bool gr_gather(int Tn, std::string& err);
    void gr_mrope_ahead(int64_t p);
    void gr_reap(bool block, int64_t upto = INT64_MAX);
    void gr_drop_pre();
    void gr_shutdown();
    bool gr_publish(int64_t round, int k, std::string& err);
    void gr_set_lim(int64_t round, int Tn, int64_t p, const GrLimits& lim);
    uint32_t* gr_st() const;
    // the host's view of the chain
    int64_t gr_round_ = 0;          // rounds ever run (the ring's tags and the publish values; never reset)
    uint32_t gr_gen_ = 0;           // the chain's generation (ring tags, GrLim): +1 at every chain start and every slot change
    uint64_t gr_ev_ = 0;            // the chain event's last value the host signalled
    uint64_t gr_ev_hi_ = 0;         // the highest value a committed buffer waits for (signalled before any blocking wait)
    int64_t gr_p_ = 0;              // the current round's first cell
    int gr_T_ = 0, gr_a_ = 0, gr_hp_ = 0;
    int32_t gr_W_[3] = {}, gr_out_[3] = {}, gr_nd_[2] = {};
    int64_t gr_mrope_hi_ = 0;
    void* gr_pre_[4][2] = {};       // the next round's encoded buffers by (T, sel)
    bool gr_pre_split_[4][2] = {};  // ... and whether each takes the split selection (tk_split_at at the round's lowest start)
    int64_t gr_pre_round_ = -1;
    bool gr_pre_iota_ = false;      // they restore the identity cell lists first (the round before them selected)
    struct GrCb { void* cb; int T; int64_t round, p; int32_t W[3]; double t_commit; };
    std::deque<GrCb> gr_fly_;
    // test hooks: STRATA_METAL_NAN_AT=<pos>[:all] (a NaN in the logits row of that position, once a process, host path and
    // rounds alike); STRATA_METAL_CHAIN_FAULT=gather:<n>|fold:<n> (the n-th PLE read of a round fails / the n-th round's buffer
    // reports a failure)
    int64_t nan_at_ = -1;
    bool nan_all_ = false, nan_fired_ = false, nan_env_ = false;
    int lnan_ = -1;
    mtl::Buffer ninj_;
    void nan_env();
    int nan_row_for(int64_t pos0, int Tn);
    // window.cpp's hooks into the rounds (window_chain.inc): a round's head after its logits (encode_window with EncMode::chain_head),
    // the host path's STRATA_METAL_NAN_AT arming (run) and its nan_rows dispatch (encode_window)
    void gr_head(std::vector<mtl::Dispatch>& ds, int Tn, const EncMode& m);
    void nan_arm(int64_t pos0, int Tn);
    void nan_rows_push(std::vector<mtl::Dispatch>& ds);
    int64_t fault_gather_ = -1, fault_fold_ = -1, n_gather_ = 0, n_reaped_ = 0;
    // STRATA_METAL_CHAIN_FAULT=hang:<n>: the n-th round of the process waits for an event value nobody signals (a stuck buffer)
    int64_t fault_hang_ = -1, gr_first_round_ = -1;
    // the two deadlines (separate): a publish event (a round's results) and the drain (a buffer in flight completing, when the chain
    // ends or fails).  Past the publish deadline the chain fails (ERR, the request ends); past the drain deadline the engine ends
    // (ERR, exit: an unfinished buffer may still read the buffers it was encoded with), and the server starts it again.
    // STRATA_METAL_CHAIN_PUB_S / STRATA_METAL_CHAIN_DRAIN_S (seconds; defaults 60 / 30)
    double gr_pub_s_ = 60.0, gr_drain_s_ = 30.0;
    // STRATA_METAL_LOGPOS inside a chain: a one-row round's logits row (chain_lpcopy) logged when its buffer is reaped
    bool gr_logpos_ = false;
    void logpos_row(int Tn, const int32_t* tokens, int64_t pos0, const float* row);
    // statistics (STRATA_METAL_CHAIN_PROF=1 prints them at every chain's end; always kept)
    struct GrStat {
        int64_t rounds = 0, chains = 0, slow_enc = 0, gaps_n = 0, gap_big = 0;
        int64_t nT[4] = {};
        double gpuT[4] = {}, gap_ms = 0, enc_ms = 0, wait_acc_ms = 0, wait_next_ms = 0, gather_ms = 0, sig_after_commit_ms = 0;
        double last_end = 0, wall_ms = 0;
    } gstat_;
