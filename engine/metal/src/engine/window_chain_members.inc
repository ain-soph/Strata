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
    // a round's window: T rows; bit t of mask = row t is W[t] (the host's), else row 0 is the round before's out[a] and row t its draft
    // t - 1 (the GPU's).  k4: the round's draft steps stop at the first draft below k4_min_p (the next window's rule is min-p alone)
    struct GrWin { int T = 1; int32_t W[MAXT] = {}; uint32_t mask = 0; bool k4 = false; float k4_min_p = 0.0f; };
    struct GrAcc { int64_t round = 0, p = 0; int a = 0, T = 0; int32_t W[MAXT] = {}, out[MAXT] = {}; uint32_t nf = 0; };
    // a sampled, penalised or biased head (P2): the request's sampling as Verifier::run hands it to the host windows (sp.logit_bias:
    // the verifier's device array; sp.counter is the round's position, written on the GPU), and the penalty tail - what the session
    // consumed since the request's penalty window began (generate.cpp consumed[pen_gen0 ..], before W[0]) - with h its rows' length
    // (min(penalty_last_n, 4096); 0 = no penalties)
    struct GrSamp { const strata::kernels::SamplerParams* sp = nullptr; const int32_t* tail = nullptr; int64_t n_tail = 0; int h = 0; };
    bool gr_able(std::string& why);
    bool gr_begin(const GrWin& w, int64_t p, int ns, const GrLimits& lim, const int64_t* eos, int n_eos, const GrSamp& gs, std::string& err);
    bool gr_accept(GrAcc& acc, std::string& err);
    bool gr_go(bool drop, bool* dropped, std::string& err);
    bool gr_draft(int j, int32_t* tok, float* prob, std::string& err);
    bool gr_submit(const GrWin& w, const GrLimits& lim, std::string& err);
    bool gr_precode_t(int Tn);
    bool gr_end(std::string& err);
    int gr_times(std::vector<std::pair<int64_t, double>>& out);
    bool gr_active() const { return gr_live_; }
    void gr_report(FILE* f);
    void gr_prewarm(int ns);
private:
    void gr_init();
    int lgr_ = -1;
    bool gr_ready_ = false, gr_live_ = false, gr_t1fold_ = true, gr_nocommit_ = false, gr_failed_ = false;
    std::string gr_err_;
    int gr_neos_ = 0;               // the end tokens in geos_
    mtl::Buffer gctl_, gring_, gchR_, glim_, geos_, gnf_, glp_;
    // the sampled head (P2): gsa_ the sampler block (SampArgs, the penalty tail's length and PenArgs; msl/chain.metal SA_*), gsb_ the
    // request's logit bias, gpr_ the penalty tail's ring, ghs_ the rows' penalty histories (or their count-table differences), gcnt_
    // the count table (u16 a token); gr_hm_ the head mode of the chain's rounds (EncMode::samp)
    mtl::Buffer gsa_, gsb_, gpr_, ghs_, gcnt_;
    int gr_hm_ = 0;
    int gr_pencnt_min_ = 64;   // a penalised head takes the count table when its rows are at least this long (D3: at h = 64 the scan costs 0.34-0.64 % of a round's GPU time more; samp_pen_bench 12-06)
    bool gr_samp_begin(const GrSamp& gs, std::string& err);
    // gdg_: indirect grids the round's own kernels set (chain_gate: the fold's, zero when the host drops the round; chain_dgate, K4: each
    // later draft step's dispatches', zero when an earlier draft is below the round's min-p); gdgt_: the grids as encoded (templates).
    // Slot 0 is the fold's (every gdn_step of the fold has the same grid); draft step j's dispatches have a range of gr_dg_[j] (chain_dg.h:
    // written once, shared by every round list that encodes the same grids - all of them: the draft steps do not depend on the window)
    mtl::Buffer gdg_, gdgt_;
    static constexpr int GR_DG_SLOTS = 512;
    int gr_dg_n_ = 1;               // slots handed out
    std::vector<strata_metal::DgRange> gr_dg_[MAXT];
    struct GrVar { std::vector<mtl::Dispatch> ds; std::vector<size_t> waits; std::vector<std::pair<size_t, int>> sigs; size_t gate = 0; };
    // a publish event after chain_accept and after each draft step: the outputs come ~1 ms before the drafts, so the next window's first
    // PLE rows are read meanwhile, the host takes its go / drop decision before the GPU reaches the round's commit, and the window rule
    // asks for the drafts one by one
    std::map<uint64_t, GrVar> gvar_;
    int gr_mq_qa_ = -1, gr_mq_am_ = -1;   // mtp_encode inside a round: its QsaArgs from gctl_ at these offsets
    int gr_ns_ = 2;                 // the draft steps a round runs (S_mtp - 1)
    bool gr_k4_ = true;             // the round lists hold the K4 draft gates (STRATA_METAL_CHAIN_K4=0: not)
    bool gr_ahead_ = true;          // gr_precode_t encodes the lookup windows the host expects (STRATA_METAL_CHAIN_AHEAD=0: not; bench / rollback)
    bool gr_nogate_ = false;        // STRATA_METAL_CHAIN_NOGATE=1 (measurement only): no go wait before the commit, no round can be dropped
    GrVar& gr_var(int Tn, int hp, bool sel, bool split);
    void gr_fold(std::vector<mtl::Dispatch>& ds, int Tn, int hp);
    void* gr_encode(int Tn, int hp, bool sel, bool split, int64_t round, int pre_fold, int pre_fold_hp, bool iota);
    bool gr_sel(int64_t p, int Tn) const { return !(fuse_ && p + Tn <= G_BUD); }
    void gr_precode();
    void gr_ple_rows(const int32_t* tok, int n, uint32_t* rows) const;
    bool gr_gather(int Tn, std::string& err);
    void gr_mrope_ahead(int64_t p);
    void gr_reap(bool block, int64_t upto = INT64_MAX);
    void gr_drop_pre();
    void gr_shutdown();
    bool gr_publish(int64_t round, int k, std::string& err);
    void gr_set_lim(int64_t round, const GrWin& w, int64_t p, const GrLimits& lim);
    uint32_t* gr_st() const;
    // the host's view of the chain
    int64_t gr_round_ = 0;          // rounds ever run (the ring's tags, the publish and chain event values; never reset)
    uint32_t gr_gen_ = 0;           // the chain's generation (ring tags, GrLim): +1 at every chain start and every slot change
    uint64_t gr_ev_hi_ = 0;         // the highest chain event value a committed buffer waits for (signalled before any blocking wait)
    int64_t gr_p_ = 0;              // the current round's first cell
    int gr_T_ = 0, gr_a_ = 0, gr_hp_ = 0;
    int32_t gr_W_[MAXT] = {}, gr_out_[MAXT] = {};
    int32_t gr_dt_[MAXT] = {};      // the current round's drafts as the host read them (clamped, as chain_next leaves them)
    float gr_dp_[MAXT] = {};        // ... their probabilities
    uint32_t gr_dread_ = 0;         // ... which of them (bit j)
    bool gr_went_ = false, gr_dropped_ = false;   // the current round's go / drop is given; it was a drop
    int64_t gr_acc_round_ = -1;     // the round whose outputs the host has read (gr_accept)
    int64_t gr_mrope_hi_ = 0;
    void* gr_pre_[MAXT + 1][2] = {};       // the next round's encoded buffers by (T, sel)
    bool gr_pre_split_[MAXT + 1][2] = {};  // ... and whether each takes the split selection (tk_split_at at the round's lowest start)
    int64_t gr_pre_round_ = -1;
    bool gr_pre_iota_ = false;      // they restore the identity cell lists first (the round before them selected)
    struct GrCb { void* cb; int T; int64_t round, p; int32_t W[MAXT]; double t_commit; };
    std::deque<GrCb> gr_fly_;
    std::vector<std::pair<int64_t, double>> gr_done_;   // reaped rounds' GPU time (ms), for the cost table (gr_times)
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
    // STRATA_METAL_CHAIN_FAULT=hang:<n>[:<ms>]: the n-th round of the process waits for an event value nobody signals (a stuck
    // buffer), or that a thread signals <ms> after the round's commit (the drain deadline's test: a buffer that is still running, not
    // hung, so Metal's own GPU timeout does not end it first)
    int64_t fault_hang_ = -1, gr_first_round_ = -1, fault_hang_ms_ = -1;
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
        int64_t ahead = 0, ahead_used = 0;   // lookup windows encoded ahead (gr_precode_t), and of them the ones a round ran
        int64_t nT[MAXT + 1] = {}, drops = 0;
        double gpuT[MAXT + 1] = {}, gap_ms = 0, enc_ms = 0, wait_acc_ms = 0, wait_next_ms = 0, gather_ms = 0, sig_after_commit_ms = 0;
        double last_end = 0, wall_ms = 0;
    } gstat_;
