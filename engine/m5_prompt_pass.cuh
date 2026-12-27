// A LONG READ: up to 16,384 positions of a prompt through every block at once, with the kernels of the m5_prompt files. The
// formulas are the token path's; sums are added in another order, the GDP matrices' input is rounded to 16 bits, and a few
// functions are float32's where the token path has the double's. What a later token needs (the GDP states, the convolutions'
// histories, the keys, values and indexer keys) is left in the engine's own arrays, so tokens can follow.
// A piece may end anywhere, but only pieces that end at multiples of pG (8) give the same bits however the text is cut.
// So the rule for who calls it: whole groups of pG here (whole()), the last 1 to 7 positions by the token path after close().
// Needs the engine and the other m5_prompt files. Nothing in m5.cu changes.
__global__ void k_embedw(const uint16_t *e, uint16_t *st, int P) {   // a row of the embedding into each of a position's streams
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i >= (size_t)P * nD / 8) return; const size_t p = i / (nD / 8), d = i % (nD / 8); const uint4 v = ((const uint4 *)e)[i];
    #pragma unroll
    for (int s = 0; s < nS; ++s) ((uint4 *)st)[(p * nS + s) * (nD / 8) + d] = v;
}
__global__ void k_halves(const float *x, uint16_t *y, size_t n) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n) y[i] = fbits(x[i]) >> 16; }   // values that are BF16 already
__global__ void k_floats(const uint16_t *x, float *y, size_t n) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n) y[i] = bitsf((uint32_t)x[i] << 16); }
template<int Group> __global__ void k_packed_halves(KVFP8View<Group> x, uint16_t *y, size_t n) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] = (uint16_t)(fbits(x[i]) >> 16);
}
__global__ void k_columns(const float *x, int xs, int from, int cols, float f, float *y, int P) {   // some columns of rows that were padded to a whole tile
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < (size_t)P * cols) y[i] = x[i / cols * xs + from + i % cols] * f;
}
__global__ void k_wide_position(int *pos, int p) { *pos = p; }
// The drafter's input for a piece: [norm_e(embedding) | norm_h(state)] as k_quant8 codes them, a row of 2 nD a position;
// the halves come from two arrays of nD a row. The same codes and scales as k_quant8 over the joined row.
__global__ void k_quant8cat(const float *a, const float *b, uint8_t *code, uint32_t *scale, int P) {
    const size_t wx = (size_t)blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); const int lane = threadIdx.x & 31; if (wx >= (size_t)P * (2 * nD / 128)) return;
    const size_t r = wx / (2 * nD / 128); const int k = (int)(wx % (2 * nD / 128));
    const float *src = k < nD / 128 ? a + r * nD + (size_t)k * 128 : b + r * nD + (size_t)(k - nD / 128) * 128;
    const float4 v = ((const float4 *)src)[lane];
    float m = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int o = 4; o; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    const uint32_t e = mx_scale(m); const float inv = mx_inverse(e);
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3), hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
    ((uint32_t *)code)[wx * 32 + lane] = lo | hi << 16;
    const uint32_t s = e | __shfl_down_sync(0xffffffffu, e, 8) << 8 | __shfl_down_sync(0xffffffffu, e, 16) << 16 | __shfl_down_sync(0xffffffffu, e, 24) << 24;
    if (lane == 0) scale[wx] = s;
}
struct LongRead {
    // With I16 register tuning, 1 selects Q/K/V and 2 also covers the other GDP products.
    const int fixed_tile = getenv("M5_I16_FIXED") ? atoi(getenv("M5_I16_FIXED")) : 0;
    const bool i16_reg = getenv("M5_I16_REG") && atoi(getenv("M5_I16_REG")) == 1;
    const bool shared_reduce = getenv("M5_SHARED_REDUCE") && atoi(getenv("M5_SHARED_REDUCE")) == 1;
    const bool static_walk = getenv("M5_STATIC_WALK") && atoi(getenv("M5_STATIC_WALK")) == 1;
    int gdpvb = getenv("M5_GDPVB") ? atoi(getenv("M5_GDPVB")) : 16;   // rows of V a block in the GDP walk (a probe may change it between reads)
    static int whole(int n) { return n / pG * pG; }
    Engine &e; const cudaStream_t sm; int cap = 0, reach = 0, most = 0; Loan loan; Feeder feed; std::vector<uint8_t *> joined;   // joined: a GDP block's decay and beta matrices as one of bR rows (the rest zero), an indexer's head weights likewise
    uint16_t *hemb = nullptr; PTask *lots = nullptr; size_t nlots = 0; std::vector<PTask> hlots; int lotsP = 0; float *hfinal = nullptr;
    // Positions of a GDP block's products at a time (M5_GQ, a multiple of bR; the state's own stretches stay PW). Wider leaves
    // less of a launch's last wave empty: at 4,096 a 3,072-row product is 768 blocks, 2.3 waves of the card's 340.
    const int requested_q = getenv("M5_GQ") ? std::max(bR, atoi(getenv("M5_GQ")) / bR * bR) : PW;
    const bool fit_q = !getenv("M5_GQ") && getenv("M5_GQ_FIT") && atoi(getenv("M5_GQ_FIT")) == 1;
    const bool cap_q = !getenv("M5_GQ") && getenv("M5_GQ_CAP") && !strcmp(getenv("M5_GQ_CAP"), "1");
    const bool half_q = !getenv("M5_GQ") && getenv("M5_GQ_HALF") && !strcmp(getenv("M5_GQ_HALF"), "1");
    const bool shrink_q = !getenv("M5_GQ") && getenv("M5_GQ_SHRINK") && !strcmp(getenv("M5_GQ_SHRINK"), "1");
    int Q = requested_q;
    // the read's own memory, in the lent places
    uint16_t *st, *xh, *sh, *rnh; float *u, *u2; uint8_t *x, *y; float *xs; uint32_t *ys; float *lg, *wt, *z; int *ix, *count, *tot, *start, *pos, *seat; PTask *tin, *tout; uint8_t *lat; uint32_t *lats;
    float *qkv, *cv, *gate, *two, *dec, *bet, *go; GdCo *co; uint8_t *gy; float *gys;
    float *af, *xf, *wi, *sc; uint16_t *qh, *Kh, *Vh, *Ih, *iqh, *oh; uint8_t *I8; float *S8; int *ids; uint8_t *o8; uint32_t *o8s;
    uint8_t *hid; uint32_t *hids; float *yx;
    // Where a piece's time goes (stamps): the card's clock at the end of every part, with nothing waited for.
    enum { S_EMBED, S_STREAM, S_GIN, S_CONV, S_STATE, S_GATE, S_GOUT, S_AIN, S_ISCORE, S_SCORE, S_ATTN, S_AOUT, S_SHARED, S_ROUTE, S_WAIT, S_EXPERT1, S_EXPERT, S_GATHER, S_N };
    static const char *part_name(int k) { static const char *const n[S_N] = {"embedding to the card", "streams and norms", "GDP products in", "convolution", "GDP state", "gate", "GDP product out", "attention products in", "scores", "choice", "attention", "attention product out", "shared and dense", "router, latent, order", "waiting for experts", "experts, first product", "experts, second product", "sum and up"}; return n[k]; }
    bool profile_route = false;
    int expert_page_tasks = 0, dense_tile_rows = 0, expert_pages = 0;
    int attention_tile_rows = 0, attention_cap = 0, mtp_tile_rows = 0;
    float *mtp_af = nullptr, *mtp_xf = nullptr;
    double route_sync_ms = 0, route_submit_ms = 0;
    bool stamps = false; std::vector<cudaEvent_t> marks; std::vector<int> kinds; size_t nmarks = 0; double host_ms = 0;   // host_ms: the rows of the embedding gathered, before anything is launched
    void at(int kind) { if (!stamps) return; if (nmarks == marks.size()) { cudaEvent_t v; CK(cudaEventCreate(&v)); marks.push_back(v); kinds.push_back(0); } kinds[nmarks] = kind; CK(cudaEventRecord(marks[nmarks++], sm)); }
    std::vector<double> parts() const { std::vector<double> t(S_N, 0); for (size_t i = 1; i < nmarks; ++i) { float f; CK(cudaEventElapsedTime(&f, marks[i - 1], marks[i])); t[kinds[i]] += f; } return t; }
    // Who wants the trunk's last rows after the output norm (a drafter): P rows of nD BF16 codes on the card, from position p0,
    // good until the next piece; called before the last logits are asked for. Unset it costs nothing.
    std::function<void(const uint16_t *rows, int p0, int P)> last_rows;
    explicit LongRead(Engine &en) : e(en), sm(en.sm) {}
    // the room for a step's scores, 1,024 x 16,384 floats (64 MB: a step of 256 positions at 64K, inside L2); M5_SCB=2 doubles it
    static size_t scb() { const int m = getenv("M5_SCB") ? std::max(1, atoi(getenv("M5_SCB"))) : 1; return (size_t)1024 * 16384 * m; }
    static unsigned g256(size_t n) { return (unsigned)((n + 255) / 256); }
    const bool compact = getenv("M5_COMPACT_SCRATCH") && atoi(getenv("M5_COMPACT_SCRATCH")) == 1;
    const bool compact_index_scratch = getenv("M5_COMPACT_INDEX_SCRATCH") && atoi(getenv("M5_COMPACT_INDEX_SCRATCH")) == 1;
    const bool direct_ik = getenv("M5_PACKED_WIDE_DIRECT_IK") && atoi(getenv("M5_PACKED_WIDE_DIRECT_IK")) == 1;
    const bool direct_kv = getenv("M5_PACKED_WIDE_DIRECT_KV") && atoi(getenv("M5_PACKED_WIDE_DIRECT_KV")) == 1;
    bool compact_attention_scratch() const { return compact_index_scratch || direct_ik || direct_kv; }
    size_t layout(uint8_t *base, bool keep_duplicates = false) {
        size_t at = 0, top = 0; const size_t R = cap, N = reach, X = R * mEK;
        const size_t A = attention_tile_rows ? attention_cap : R;
        const auto a = [&](auto *&p, size_t n) { p = (std::remove_reference_t<decltype(p)>)(base + at); at += (n * sizeof *p + 4095) / 4096 * 4096; top = std::max(top, at); };
        const bool omit_index = compact_index_scratch && !keep_duplicates;
        const auto key_buffers = [&] {
            if (direct_kv && !keep_duplicates) { Kh = nullptr; Vh = nullptr; }
            else { a(Kh, N * aHD); a(Vh, N * aHD); }
        };
        const auto index_buffers = [&] {
            if (direct_ik && !keep_duplicates) { Ih = nullptr; I8 = nullptr; S8 = nullptr; return; }
            // The F8 specialization never reads Ih; the BF16 specialization
            // never reads I8 or S8. Keep the existing alignment for live buffers.
            if (!omit_index || !ik8) a(Ih, N * iD); else Ih = nullptr;
            if (!omit_index || ik8) { a(I8, N * iD); a(S8, N); } else { I8 = nullptr; S8 = nullptr; }
        };
        if (compact) {
            // After W1, x, xh, sh and the mixer output u are dead. W2 writes
            // yx here. Gather consumes yx before B.up overwrites u on sm.
            const size_t start_yx = at;
            a(yx, X * mEL); const size_t end_yx = at;
            at = start_yx;
            a(u, R * nD); a(x, R * nD * 2); a(xh, R * nD); a(sh, R * nD);
            at = std::max(at, end_yx);
            a(st, R * nS * nD); a(u2, R * nD); a(xs, R * nD / 32);
            a(y, R * nD); a(ys, R * nD / 128); a(rnh, R * mEL);
        } else {
            a(st, R * nS * nD); a(u, R * nD); a(u2, R * nD); a(x, R * nD * 2); a(xs, R * nD / 32); a(xh, R * nD); a(sh, R * nD); a(y, R * nD); a(ys, R * nD / 128); a(rnh, R * mEL);
        }
        a(lg, R * mE); a(wt, X); a(ix, X); a(count, (size_t)mE * groups_of(cap)); a(tot, mE); a(start, mE); a(pos, X); a(seat, X); a(tin, most); a(tout, most);
        const size_t from = at;                              // from here a mixer and the experts after it take turns
        a(qkv, (size_t)Q * gC); a(cv, (size_t)Q * gC); a(gate, (size_t)Q * gOUT); a(two, (size_t)Q * bR); a(dec, (size_t)Q * gH); a(bet, (size_t)Q * gH * gHH); a(go, (size_t)Q * gOUT); a(co, gdp_coefs(Q)); a(gy, (size_t)Q * gOUT * 2); a(gys, (size_t)Q * gOUT / 32);
        if (compact) {
            at = from; a(af, A * aOUT); a(wi, A * iH); a(qh, A * aOUT); key_buffers();
            index_buffers(); a(iqh, A * iH * iD);
            // sparse() uses xf, then ids, then o8/o8s. Scores end before
            // attention writes oh. af stays separate for the final conversion.
            const size_t tmp = at;
            a(xf, A * nD); const size_t end_xf = at;
            at = tmp; a(o8, A * aOUT); a(o8s, A * aOUT / 128); const size_t end_o8 = at;
            at = tmp; a(ids, A * aTOPK);
            const size_t score = std::max(at, std::max(end_xf, end_o8));
            at = score; a(sc, scb());
            at = score; a(oh, A * aOUT);
        } else {
            at = from; a(af, A * aOUT); a(xf, A * nD); a(wi, A * iH); a(sc, scb()); a(qh, A * aOUT); key_buffers(); index_buffers(); a(iqh, A * iH * iD); a(oh, A * aOUT); a(ids, A * aTOPK); a(o8, A * aOUT); a(o8s, A * aOUT / 128);
        }
        // The drafter used the whole attention scratch before tiling. Give
        // its projections their own (possibly narrower) view of the same
        // overlay; their lifetime starts after the last trunk block.
        if (mtp && (attention_tile_rows || mtp_tile_rows)) {
            const size_t M = mtp_tile_rows ? std::min(R, (size_t)mtp_tile_rows) : R;
            at = from; a(mtp_af, M * nD); a(mtp_xf, M * nD);
        } else { mtp_af = af; mtp_xf = xf; }
        const size_t routed_rows = expert_page_tasks ? std::min(X, (size_t)expert_page_tasks * bR) : X;
        const size_t dense_rows = dense_tile_rows ? std::min(R, (size_t)dense_tile_rows) : R;
        const size_t hidden = std::max(routed_rows * mEH, dense_rows * fFF);
        at = from; a(hid, hidden); a(hids, hidden / 128); if (!compact) a(yx, X * mEL); a(z, R * mEL); a(lat, R * mEL); a(lats, R * mEL / 128);
        return top;
    }
    Lin joint(const Lin &a, const Lin *b) {                  // whole tiles of rows for k_prod
        const size_t item = a.kind == W_BF16 ? 2 : 1, row = a.cols * item, sr = a.kind == W_I8 ? a.cols / 32 * 4 : 0; uint8_t *p = e.card<uint8_t>(bR * (row + sr), true); joined.push_back(p); int r = 0;
        for (const Lin *l : {&a, b}) if (l) { if (l->kind != a.kind || l->cols != a.cols) die("two matrices that do not go together"); CK(cudaMemcpy(p + r * row, l->w, l->rows * row, cudaMemcpyDeviceToDevice)); if (sr) CK(cudaMemcpy(p + bR * row + r * sr, l->sc, l->rows * sr, cudaMemcpyDeviceToDevice)); r += l->rows; }
        Lin o; o.kind = a.kind; o.rows = bR; o.cols = a.cols; o.w = p; o.sc = sr ? p + bR * row : nullptr; return o;
    }
    std::vector<Lin> extra;                                  // a block's joined matrix, where it has one
    // Once, at the start: what every read uses and no place pays for (it comes out of the memory the places leave free).
    // R: the most positions a piece. false: this engine's formats or memory are not the long read's.
    int widest = 0; size_t fixed = 0; Refill refill; enum { ALL_FIRST, BEHIND, AS_NEEDED };
    const bool extra_loan = getenv("M5_EXTRA_LOAN") && !strcmp(getenv("M5_EXTRA_LOAN"), "1");
    int restore_slots = 0;
    const bool trace_loans = getenv("M5_TRACE_LOANS") && !strcmp(getenv("M5_TRACE_LOANS"), "1");
    bool select_fetch_all = false, route_early = false, single_buffer_requested = false, auto_expert_batch = false; long select_fetch_max = 0;
    const bool fit_auto = getenv("M5_PREFILL_FIT_AUTO") && !strcmp(getenv("M5_PREFILL_FIT_AUTO"), "1");
    const bool fit_rescue = getenv("M5_PREFILL_FIT_RESCUE") && !strcmp(getenv("M5_PREFILL_FIT_RESCUE"), "1");
    const bool fit_qwide = getenv("M5_PREFILL_FIT_QWIDE") && !strcmp(getenv("M5_PREFILL_FIT_QWIDE"), "1");
    bool prepare(int R) {
        if (fit_qwide) {
            if (!fit_auto) die("M5_PREFILL_FIT_QWIDE requires M5_PREFILL_FIT_AUTO=1");
            fprintf(stderr, "m5: M5_PREFILL_FIT_QWIDE=1: unchanged-work full-budget GDP width\n");
        }
        if (fit_rescue) {
#ifdef M5_ROW2_RESIDENT
            if (!fit_auto) die("M5_PREFILL_FIT_RESCUE requires M5_PREFILL_FIT_AUTO=1");
            fprintf(stderr, "m5: M5_PREFILL_FIT_RESCUE=1: row2 page384 with five spare slots\n");
#else
            die("M5_PREFILL_FIT_RESCUE requires a row2 resident build");
#endif
        }
        if ((direct_ik || direct_kv) && !e.packed_trunk_kv) die("packed wide direct readers require M5_PACKED_KV=1");
        select_fetch_all = getenv("M5_SELECT_FETCH") && atoi(getenv("M5_SELECT_FETCH")) == 1;
        route_early = getenv("M5_ROUTE_EARLY") && atoi(getenv("M5_ROUTE_EARLY")) == 1;
        single_buffer_requested = getenv("M5_SINGLE_BUFFER") && atoi(getenv("M5_SINGLE_BUFFER")) == 1;
        if (const char *v = getenv("M5_PREFETCH_EXPERTS")) {
            char *end = nullptr;
            const long n = strtol(v, &end, 10);
            if (v == end || *end || n < 0 || n > 64) die("M5_PREFETCH_EXPERTS: expected 0..64");
            feed.prefetch_limit = (int)n;
        }
        select_fetch_max = 0;
        if (const char *limit = getenv("M5_SELECT_MAX")) {
            char *end = nullptr; select_fetch_max = strtol(limit, &end, 10);
            if (end == limit || *end || select_fetch_max <= 0) die("M5_SELECT_MAX: expected a positive integer");
        }
        auto_expert_batch = getenv("M5_PREFILL_EXPERT_BATCH_AUTO") && atoi(getenv("M5_PREFILL_EXPERT_BATCH_AUTO")) == 1;
        if (const char *limit = getenv("M5_PREFILL_EXPERT_BATCH")) {
            char *end = nullptr; const long n = strtol(limit, &end, 10);
            if (end == limit || *end || n < 1 || n > mE) die("M5_PREFILL_EXPERT_BATCH: expected 1..512 experts");
            if (!single_buffer_requested || !(select_fetch_all || select_fetch_max > 0) || feed.prefetch_limit)
                die("M5_PREFILL_EXPERT_BATCH requires selective single-buffer prefill without predicted copies");
            if (auto_expert_batch) die("choose M5_PREFILL_EXPERT_BATCH or M5_PREFILL_EXPERT_BATCH_AUTO");
            feed.batch_limit = (int)n;
        }
        if (auto_expert_batch && (!single_buffer_requested || !(select_fetch_all || select_fetch_max > 0) || feed.prefetch_limit))
            die("M5_PREFILL_EXPERT_BATCH_AUTO requires selective single-buffer prefill without predicted copies");
        feed.batch_early = getenv("M5_PREFILL_EXPERT_BATCH_EARLY") && atoi(getenv("M5_PREFILL_EXPERT_BATCH_EARLY")) == 1;
        feed.batch_pinned = getenv("M5_PREFILL_EXPERT_BATCH_PINNED") && atoi(getenv("M5_PREFILL_EXPERT_BATCH_PINNED")) == 1;
        feed.batch_pingpong = getenv("M5_PREFILL_EXPERT_BATCH_PINGPONG") && atoi(getenv("M5_PREFILL_EXPERT_BATCH_PINGPONG")) == 1;
        feed.split_plane = getenv("M5_PREFILL_EXPERT_SPLIT") && atoi(getenv("M5_PREFILL_EXPERT_SPLIT")) == 1;
        if (feed.split_plane && (!single_buffer_requested || !(select_fetch_all || select_fetch_max > 0) || feed.prefetch_limit))
            die("M5_PREFILL_EXPERT_SPLIT requires selective single-buffer prefill without predicted copies");
        if ((feed.batch_early || feed.batch_pinned || feed.batch_pingpong) && !feed.batch_limit && !auto_expert_batch && !fit_auto) die("expert subpass variants require M5_PREFILL_EXPERT_BATCH");
        if (feed.batch_early && !route_early) die("M5_PREFILL_EXPERT_BATCH_EARLY requires M5_ROUTE_EARLY=1");
        if (feed.batch_pingpong && feed.split_plane) die("expert ping-pong requires both expert planes per bank");
        if (const char *v = getenv("M5_WIDE_EXPERT_PAGE_TASKS")) {
            char *end = nullptr; const long n = strtol(v, &end, 10);
            if (v == end || *end || n <= 0 || n > 8192) die("M5_WIDE_EXPERT_PAGE_TASKS: expected 1..8192 tasks");
            if (!single_buffer_requested || !(select_fetch_all || select_fetch_max > 0) || feed.prefetch_limit || feed.split_plane)
                die("expert paging requires selective single-buffer prefill with both expert planes staged");
            expert_page_tasks = (int)n;
        }
        if (const char *v = getenv("M5_WIDE_DENSE_TILE_ROWS")) {
            char *end = nullptr; const long n = strtol(v, &end, 10);
            if (v == end || *end || n < bR || n % bR || n > 32768) die("M5_WIDE_DENSE_TILE_ROWS: expected whole product tiles, 128..32768");
            dense_tile_rows = (int)n;
        }
        const auto tile_option = [&](const char *name) {
            if (const char *v = getenv(name)) {
                char *end = nullptr; const long n = strtol(v, &end, 10);
                if (v == end || *end || n < bR || n % bR || n > 32768) die("%s: expected whole product tiles, 128..32768", name);
                return (int)n;
            }
            return 0;
        };
        attention_tile_rows = tile_option("M5_WIDE_ATTN_TILE_ROWS");
        mtp_tile_rows = tile_option("M5_WIDE_MTP_TILE_ROWS");
        if (fit_auto && (!compact || !single_buffer_requested || !(select_fetch_all || select_fetch_max > 0) ||
                         feed.prefetch_limit || feed.split_plane || feed.batch_limit || auto_expert_batch || feed.batch_pingpong ||
                         expert_page_tasks || dense_tile_rows || attention_tile_rows || mtp_tile_rows || fit_q || cap_q || half_q))
            die("M5_PREFILL_FIT_AUTO requires compact selective single-buffer prefill without manual batch/tile/width-fitting options");
        feed.wait_each = getenv("M5_SERIAL") && atoi(getenv("M5_SERIAL")) != 0;   // a probe: every copy of experts alone, the card doing nothing else
        if (!(e.bf && e.act_quant && e.kv_quant && e.fp8_kv && e.fp8_idx && e.gdp_i8) || !e.ebase || !e.lock_experts) return false;
        size_t f0, f1, all; CK(cudaMemGetInfo(&f0, &all)); widest = (R + bR - 1) / bR * bR; int nx = 0, mats = 0;
        for (const Block &B : e.blocks) { extra.push_back(B.gdp ? joint(B.wdecay, &B.wbeta) : B.index == 1 ? joint(B.iw, nullptr) : Lin()); nx += B.ffn == 2; }
        for (const Block &B : e.blocks) for (const Lin *l : {&B.wq, &B.wk, &B.wv, &B.wgate, &B.wo, &B.iq, &B.ik, &B.f1, &B.f2, &B.gate, &B.down, &B.up}) mats += l->w != nullptr;
        also.clear(); if (mtp && e.mtp_loaded) for (const Lin *l : {&e.mlin, &e.mb.wk, &e.mb.wv, &e.mb.ik}) if (l->w) { if (l->kind != W_E4M3 && l->kind != W_BF16) { also.clear(); break; } also.push_back(l); }
        mats += (int)also.size();
        nlots = (size_t)(mats + (int)extra.size()) * (widest / bR);
        e.expert_budget_check_allocation(nlots * sizeof(PTask) + (size_t)nx * mE * sizeof(ExpertAt));
        CK(cudaMalloc((void **)&lots, nlots * sizeof(PTask))); feed.make(nx);
        void *h; CK(cudaHostAlloc(&h, (size_t)widest * nD * 2, cudaHostAllocDefault)); hemb = (uint16_t *)h; CK(cudaMemGetInfo(&f1, &all)); fixed = f0 - f1; return true;
    }
    // A small expert cache may not be able to lend scratch space for a whole
    // prompt. Keep the full context and try smaller pieces before token fallback.
    int open_prompt(int n, int start = 0, int way = ALL_FIRST) {
        // Scratch for attention spans all n positions. Only new rows need tiles.
        const int count = n - start;
        if (count < 8 || !widest || n > e.ctx) return 0;
        const int initial = std::min(count, widest);
        if (open(initial, n, way)) return initial;
        const char *fit = getenv("M5_FIT_PIECES");
        const int mode = fit ? atoi(fit) : (auto_expert_batch || fit_auto) ? 2 : 0;
        if (mode != 1 && mode != 2) return 0;
        // A power-of-two fallback can skip a viable three-piece read. Size
        // balanced pieces in whole pG groups before trying the old ladder.
        if (mode == 2) {
            for (int parts : {2, 3}) {
                const int width = ((count / pG + parts - 1) / parts) * pG;
                if (width >= initial || width < 1024) continue;
                if (open(width, n, way)) {
                    fprintf(stderr, "m5: fit-pieces: %d positions, limit %d per piece\n", n, width);
                    return width;
                }
            }
        }
        for (int width = 16384; width >= 1024; width /= 2) {
            if (width >= initial) continue;
            if (open(width, n, way)) {
                fprintf(stderr, "m5: fit-pieces: %d positions, limit %d per piece\n", n, width);
                return width;
            }
        }
        return 0;
    }
    // Before a read: P the most positions a piece, N the most there will be. false: the card has no places to lend.
    bool open(int P, int N, int way = ALL_FIRST) {
        if (!widest || P > widest || N > e.ctx) return false;
        // P is the maximum piece size of this read; do not shrink a loan that might contain an eager piece.
        const bool single = single_buffer_requested && (select_fetch_all || (select_fetch_max > 0 && P <= select_fetch_max));
        if (auto_expert_batch) feed.batch_limit = 0;
        if (fit_auto) {
            // Every open starts untiled; retries and later short prompts may
            // have different capacities from this read's previous attempt.
            expert_page_tasks = dense_tile_rows = attention_tile_rows = mtp_tile_rows = 0;
            feed.batch_limit = 0; feed.batch_pingpong = false;
        }
        if ((feed.batch_limit || feed.split_plane || expert_page_tasks) && !single) return false;
        refill.stop(e); cap = (P + bR - 1) / bR * bR; reach = (N + 31) / 32 * 32; most = tasks_most(cap);
        attention_cap = attention_tile_rows ? m5_wide_query_capacity(attention_tile_rows, cap, P, e.n_seen, N, scb(), bR) : cap;
        Q = requested_q;
        if (auto_expert_batch && !getenv("M5_GQ")) Q = std::min(Q, cap);
        size_t work = layout(nullptr);
        LoanTrace trace;
        int n = 0;
        bool extended = false;
        if (fit_auto && single) {
            e.places_side(false);
            const bool fixed_width = getenv("M5_GQ") != nullptr;
            const int qmax = fixed_width ? requested_q : std::min(requested_q, cap);
            const auto select = [&](const M5PrefillConfig &config, int q) {
                expert_page_tasks = config.page_tasks; dense_tile_rows = config.dense_rows;
                attention_tile_rows = config.attention_rows; mtp_tile_rows = config.mtp_rows;
                feed.batch_limit = config.bank; feed.batch_pingpong = config.bank != 0;
                attention_cap = attention_tile_rows ? m5_wide_query_capacity(attention_tile_rows, cap, P, e.n_seen, N, scb(), bR) : cap;
                Q = q;
            };
            const auto probe = [&](const M5PrefillConfig &config, int q, bool borrow_more) {
                select(config, q);
                return loan_for(e, layout(nullptr), true, nullptr, borrow_more, feed.batch_limit, false, feed.batch_pingpong);
            };
            M5PrefillPlan plan = m5_prefill_fit(P, qmax, bR, !fixed_width, way == AS_NEEDED, probe);
            if (!plan.loan && fit_rescue)
                plan = m5_prefill_rescue(P, qmax, bR, !fixed_width, e.etot - loan_floor(false),
                                         way == AS_NEEDED ? e.etot - loan_floor(true) : 0, probe);
            if (!plan.loan) return false;
            select(plan.config, plan.q); extended = plan.extended; work = layout(nullptr);
            const int base_q = plan.q;
            if (fit_qwide) {
                plan.q = m5_prefill_qwide(P, N, e.etot, fixed_width, plan, work, [&](int q) {
                    select(plan.config, q);
                    return layout(nullptr);
                });
                if (Q != plan.q) {
                    select(plan.config, plan.q);
                    if (layout(nullptr) != work) die("prefill qwide restore changed scratch size");
                }
            }
            n = loan_for(e, work, true, &trace, extended, feed.batch_limit, false, feed.batch_pingpong);
            if (n != plan.loan) die("prefill fit changed after selection");
            fprintf(stderr, "m5: prefill-fit rows=%d context=%d slots=%d q=%d loan=%d floor=%d bank=%d banks=%d page=%d dense=%d attention=%d mtp=%d\n",
                    P, N, e.etot, Q, n, loan_floor(extended), feed.batch_limit, m5_expert_buffer_banks(single, feed.batch_limit, feed.batch_pingpong),
                    expert_page_tasks, dense_tile_rows, attention_tile_rows, mtp_tile_rows);
            if (fit_rescue && expert_page_tasks == 384)
                fprintf(stderr, "m5: prefill-fit-rescue rows=%d q=%d margin=%d\n", P, Q, e.etot - loan_floor(extended) - n);
            if (Q != base_q)
                fprintf(stderr, "m5: prefill-fit-qwide rows=%d q=%d base_q=%d work=%zu loan=%d\n", P, Q, base_q, work, n);
        } else {
            // Try 56 tiles only when the existing scratch overlay can hold them.
            // Preserve the explicit width and the baseline expert loan.
            if (fit_q && P >= 56 * bR) {
                // The unused-index experiment should not select a different GDP
                // width when the reference overlay would reject it.
                const size_t reference_work = compact_attention_scratch() ? layout(nullptr, true) : work;
                Q = 56 * bR;
                if (layout(nullptr, true) > reference_work) Q = requested_q;
                if (compact_attention_scratch()) work = std::max(work, layout(nullptr));
            }
            e.places_side(false);
            // Fit a full buffer if possible. Otherwise use the actual top of
            // the cache's missing layers at the maximum available buffer, and
            // choose the smallest cap giving that same worst-layer subpass
            // count. A pathological tiny buffer must not prevent better pieces.
            const auto find_loan = [&](size_t bytes, bool extended, LoanTrace *report) {
                if (!auto_expert_batch || !single)
                    return loan_for(e, bytes, single, report, extended, feed.batch_limit, feed.split_plane, feed.batch_pingpong);
                feed.batch_limit = 0;
                const int full = loan_for(e, bytes, single, report, extended, 0, feed.split_plane);
                if (full) return full;
                const int available = e.etot - loan_floor(extended);
                if (available <= 0 || (size_t)available * eBYTES <= bytes) return 0;
                const size_t spare = (size_t)available * eBYTES - bytes;
                const size_t per = feed.staged_bytes() * m5_expert_buffer_banks(single, 1, feed.batch_pingpong);
                const int max_buffer = (int)std::min((size_t)mE, spare / per);
                if (!max_buffer) return 0;
                LoanTrace bound;
                if (!loan_for(e, bytes, single, &bound, extended, max_buffer, feed.split_plane, feed.batch_pingpong)) return 0;
                const int selected = m5_auto_expert_buffer(bound.top, max_buffer, feed.batch_pingpong ? 8 : 4);
                if (!selected) return 0;
                const int fitted = loan_for(e, bytes, single, report, extended, selected, feed.split_plane, feed.batch_pingpong);
                if (fitted) feed.batch_limit = selected;
                return fitted;
            };
            n = find_loan(work, false, trace_loans ? &trace : nullptr);
            // A piece cannot produce more than cap rows. Drop only unused GDP
            // scratch, preserving every stretch and the explicit M5_GQ override.
            if (!n && cap_q && cap < requested_q) {
                Q = cap;
                work = layout(nullptr);
                n = find_loan(work, false, trace_loans ? &trace : nullptr);
            }
            // Prefer another GDP stretch to another complete pass over the experts.
            if (!n && half_q && Q > 2048) {
                static_assert(2048 % bR == 0, "GDP stretch must contain whole tiles");
                Q = 2048;
                work = layout(nullptr);
                n = find_loan(work, false, trace_loans ? &trace : nullptr);
            }
            // The layout is monotone in Q: only the GDP area grows with it.
            // Find the widest whole product tile that fits before paying for
            // another pass over all expert layers. Probe the actual cache table.
            const auto fit_smaller_q = [&](bool extended) {
                const int original = Q;
                const size_t original_work = work;
                int low = 1, high = std::min(Q, cap) / bR, best = 0;
                while (low <= high) {
                    const int mid = low + (high - low) / 2;
                    Q = mid * bR;
                    if (find_loan(layout(nullptr), extended, nullptr)) { best = Q; low = mid + 1; }
                    else high = mid - 1;
                }
                if (!best) { Q = original; work = original_work; return 0; }
                Q = best; work = layout(nullptr);
                return find_loan(work, extended, trace_loans ? &trace : nullptr);
            };
            const bool allow_shrink = shrink_q || (auto_expert_batch && !getenv("M5_GQ"));
            if (!n && allow_shrink) n = fit_smaller_q(false);
            extended = !n && (extra_loan || auto_expert_batch) && single && way == AS_NEEDED;
            if (extended) {
                n = find_loan(work, true, trace_loans ? &trace : nullptr);
                if (!n && allow_shrink) n = fit_smaller_q(true);
            }
        }
        if (trace_loans) {
            fprintf(stderr, "m5: loan-plan context=%d rows=%d work=%zu slot=%zu buffers=%d missing=%d layer=%d available=%d loan=%d q=%d\n",
                    N, P, work, (size_t)eBYTES, m5_expert_buffer_banks(single, feed.batch_limit, feed.batch_pingpong), trace.top, trace.layer, e.etot - loan_floor(extended), n, Q);
            if (feed.batch_limit || auto_expert_batch) fprintf(stderr, "m5: expert-batch-plan limit=%d reserved=%d auto=%d\n", feed.batch_limit, trace.buffer, auto_expert_batch);
            if (feed.batch_pingpong && feed.batch_limit) fprintf(stderr, "m5: expert-bank-plan banks=2 capacity=%d bytes=%zu\n", trace.buffer, (size_t)2 * trace.buffer * feed.staged_bytes());
            if (feed.split_plane) fprintf(stderr, "m5: expert-plane-plan reserved=%d bytes=%zu\n", trace.buffer, (size_t)trace.buffer * feed.staged_bytes());
        }
        if (compact_attention_scratch()) {
            const size_t reference_work = layout(nullptr, true);
            const size_t compact_work = layout(nullptr);
            fprintf(stderr, "m5: index-scratch context=%d rows=%d fp8=%d direct_ik=%d direct_kv=%d reference=%zu compact=%zu reserved=%zu\n",
                    N, P, ik8 ? 1 : 0, direct_ik, direct_kv, reference_work, compact_work, work);
        }
        if (!n || !lend(e, n, loan, extended)) return false;
        restore_slots = extended ? e.etot + n : 0;
        layout(loan.base); feed.plan(e, loan.base + work, loan.bytes - work, single); return true;
    }
    // After a read. The lent memory is somebody else's from here on.
    void close(int way = ALL_FIRST) {
        CK(cudaStreamSynchronize(sm)); CK(cudaStreamSynchronize(feed.cp)); if (way == ALL_FIRST) give_back(e, loan); else if (way == AS_NEEDED) give_empty(e, loan); else refill.begin(e, loan);
        if (restore_slots && (way != AS_NEEDED || e.etot != restore_slots || e.pt.etot != restore_slots || loan.n))
            die("extended prefill loan was not returned before decode");
        restore_slots = 0;
    }
    // Once at the start, after prepare(): a short read of nothing, so that no request pays for what the first launch of every
    // kernel sets up. The experts come back to their places and the state is reset.
    bool warm(int rows = 1024) {                              // the clock and the uses of the places are not touched by a read; the lent ones get theirs back
        e.reset();
        if (rows < pG || rows % pG || rows > e.ctx) return false;
        const std::vector<int> t(rows, 1);
        if (!open(rows, rows)) return false;
        piece(t.data(), rows, false, nullptr); close(ALL_FIRST); e.reset(); CK(cudaDeviceSynchronize());
        return true;
    }
    void destroy() {
        for (cudaEvent_t v : marks) CK(cudaEventDestroy(v)); marks.clear(); kinds.clear(); feed.close(); refill.destroy(); for (uint8_t *p : joined) CK(cudaFree(p)); joined.clear(); extra.clear(); if (hemb) CK(cudaFreeHost(hemb)); hemb = nullptr; if (lots) CK(cudaFree(lots)); lots = nullptr; lotsP = 0; widest = 0; hlots.clear(); where.clear();
    }
    // A prompt from nothing: opened, read in whole groups, closed, its last 1 to 7 tokens by the token path, so that the
    // numbers do not depend on how a text is cut. The last logits are the engine's as after forward(). false: nothing was read.
    bool prompt(const std::vector<int> &ids, int way) {
        const int n = whole((int)ids.size()); const int width = open_prompt(n, 0, way); if (!width) return false;
        const int np = (n + width - 1) / width, even = std::min(width, (n / np + 7) / 8 * 8);   // every piece brings the experts again: as few as can be, and of one size
        for (int a = 0; a < n;) { const int k = std::min(even, n - a); piece(ids.data() + a, k, false, nullptr, a + k == n); a += k; }
        close(way); if ((int)ids.size() > n) e.forward(std::vector<int>(ids.begin() + n, ids.end()), "", false); return true;
    }
    // The drafter's prompt with --spec (mtp, set before prepare): its key, value and indexer-key rows of every position but
    // the last, as Engine::spec_read leaves them a position at a time (mtp_step with experts off: the attention's output is
    // never read, only the rows it writes). A piece's rows: the final rows (rows), the embeddings of the tokens one on (the
    // piece's own rows 1 .. P - 1, still in hemb, then the next piece's first token, or nothing at the prompt's end).
    // The mixers' and experts' rooms are free here: u, u2 the floats, x and xs the joined codes, af, xf, y, ys, sh.
    bool mtp = false; std::vector<const Lin *> also;
    void mtp_keys(const uint16_t *rows, int p0, int P, int next, bool append = false) {
        Block &B = e.mb; const int tile = mtp_tile_rows ? mtp_tile_rows : P;
        for (int a = 0; a < P; a += tile) {
            const M5MtpTile part = m5_wide_mtp_tile(p0, P, a, tile, append, next >= 0);
            const int n = part.rows, pos = part.pos, nk = part.keys;
            const size_t D = (size_t)n * nD;
            if (append) {
                // Position p0 is the prefix's deferred last row. Pair it
                // with the first new embedding; later tiles continue the
                // same one-row shift of the trunk states.
                CK(cudaMemcpyAsync(sh, hemb + (size_t)part.embedding * nD, D * sizeof(uint16_t), cudaMemcpyHostToDevice, sm));
                k_floats<<<g256(D), 256, 0, sm>>>(sh, u, D);
                if (part.prefix) {
                    CK(cudaMemcpyAsync(u2, e.mstate, nD * sizeof(float), cudaMemcpyDeviceToDevice, sm));
                    k_floats<<<g256(D - nD), 256, 0, sm>>>(rows, u2 + nD, D - nD);
                } else k_floats<<<g256(D), 256, 0, sm>>>(rows + (size_t)part.state * nD, u2, D);
            } else {
                CK(cudaMemcpyAsync(sh, hemb + (size_t)part.embedding * nD, (size_t)part.embeddings * nD * 2, cudaMemcpyHostToDevice, sm));
                if (part.embeddings < n) {
                    uint16_t *tail = sh + (size_t)(n - 1) * nD;
                    if (next >= 0) CK(cudaMemcpyAsync(tail, e.emb + (size_t)next * nD, nD * 2, cudaMemcpyHostToDevice, sm)); else CK(cudaMemsetAsync(tail, 0, nD * 2, sm));
                }
                k_floats<<<g256(D), 256, 0, sm>>>(sh, u, D); k_floats<<<g256(D), 256, 0, sm>>>(rows + (size_t)part.state * nD, u2, D);
            }
            if (mtp_tile_rows) k_wide_position<<<1, 1, 0, sm>>>(e.dpos, pos);
            else if (append) CK(cudaMemcpyAsync(e.dpos, &p0, sizeof p0, cudaMemcpyHostToDevice, sm));
            k_rms<<<n, BT, 0, sm>>>(u, e.mn_e, u, nD, eps, e.bf); k_rms<<<n, BT, 0, sm>>>(u2, e.mn_h, u2, nD, eps, e.bf);
            k_quant8cat<<<(unsigned)(((size_t)n * (2 * nD / 128) + 7) / 8), 256, 0, sm>>>(u, u2, x, (uint32_t *)xs, n);
            times(e.mlin, x, xs, mtp_af, nD, a, n, true, a != 0); k_rms<<<n, BT, 0, sm>>>(mtp_af, B.norm_a, mtp_xf, nD, eps, e.bf);
            k_quant8<<<g256(D / 4), 256, 0, sm>>>(mtp_xf, y, ys, D);
            const auto put_rows = [&](float *to, const KVStorage &packed, int cols, int group, bool f8) {
                if (f8) keep(mtp_af, to, packed, cols, group, nk);
                else if (packed.words) e.store_kv_bf16(packed, mtp_af, (size_t)nk * cols, cols);
                else CK(cudaMemcpyAsync(to + (size_t)pos * cols, mtp_af, (size_t)nk * cols * sizeof(float), cudaMemcpyDeviceToDevice, sm));
            };
            const auto put = [&](const Lin &l, const void *in, const void *s, float *to, const KVStorage &packed, int cols, int group, bool f8) {
                times(l, in, s, mtp_af, cols, a, n, true, a != 0); put_rows(to, packed, cols, group, f8);
            };
            put(B.wk, y, ys, B.K, B.Kpack, aHD, aKVG, e.mtp_fp8_kv); put(B.wv, y, ys, B.V, B.Vpack, aHD, aKVG, e.mtp_fp8_kv);
            if (B.index == 1) {
                k_halves<<<g256(D), 256, 0, sm>>>(mtp_xf, sh, D); times(B.ik, sh, nullptr, mtp_af, iD, a, n, true, a != 0); k_lnorm<<<n, 256, 0, sm>>>(mtp_af, B.ikn_w, B.ikn_b, mtp_af, iD, ieps, 1);
                put_rows(B.IK, B.IKpack, iD, iD, e.mtp_fp8_idx);
            }
        }
        if (mtp_tile_rows) k_wide_position<<<1, 1, 0, sm>>>(e.dpos, p0);
    }
    using Checkpoint = std::function<void()>;
    // Finish the same token schedule on a cache hit as on a fresh long read.
    bool finish_spec(const std::vector<int> &ids, int n, const Checkpoint &save) {
        const int T = (int)ids.size();
        if (n < T && save) save();
        for (int j = n; j < T;) {                            // as Engine::forward reads them (prompt() leaves them to it), then the drafter a row at a time
            int P = e.batch_width(T - j); const bool last = j + std::max(P, 1) == T;
            if (P) e.step_batch(ids.data() + j, P, false, last); else { e.step(ids[j], last); P = 1; }
            for (int r = 0; r < P; ++r) if (j + r + 1 < T) e.mtp_step(e.hf + (size_t)r * nD, ids[j + r + 1], j + r, false, e.mout);
            j += P;
        }
        // the places back on the card before the drafter places its experts there: close() leaves the host's tables the newer
        // (places_side(false)), a step or a batch of the trunk puts them back first, but spec_write may begin with mtp_step,
        // which places on the card's old tables; the next batch then writes the host's over them, and an expert the drafter
        // brought into a place the host thinks another's is read for it. M5_NOSYNC=1 leaves it out (the fault, for the probe).
        if (e.card_on && !getenv("M5_NOSYNC")) e.places_side(true);
        CK(cudaMemcpyAsync(e.mstate, e.hf, nD * sizeof(float), cudaMemcpyDeviceToDevice, e.sm)); return true;
    }
    bool append_spec(const std::vector<int> &ids, int way, const Checkpoint &save) {
        const int start = e.n_seen, T = (int)ids.size(), n = whole(T), added = n - start;
        if (start <= 0 || whole(start) != start || added < 8 || added > 8192 || also.empty()) return false;
        const int width = open_prompt(n, start, way);
        if (!width) return false;
        last_rows = [&](const uint16_t *rows, int p0, int P) {
            if (p0 == start) {
                if (p0 + P == T) { mtp_keys(rows, p0-1, P, -1, true); return; }
                // Join the deferred prefix row once. Later pieces have a key
                // for their predecessor, just as on a fresh long read.
                mtp_keys(rows, p0-1, 8, -1, true);
                CK(cudaMemcpyAsync(e.dpos, &p0, sizeof p0, cudaMemcpyHostToDevice, sm));
            }
            mtp_keys(rows, p0, P, p0 + P < T ? ids[p0 + P] : -1);
        };
        const int np = (added + width - 1) / width;
        const int even = std::min(width, ((added / pG + np - 1) / np) * pG);
        if (added > 1024 && getenv("M5_PROFILE"))
            fprintf(stderr, "m5: append-pieces start=%d added=%d width=%d pieces=%d\n", start, added, even, np);
        for (int a = start; a < n;) {
            const int k = std::min(even, n - a);
            piece(ids.data()+a, k, false, nullptr, a+k == n);
            a += k;
        }
        close(way); last_rows = nullptr;
        return finish_spec(ids, n, save);
    }
    // prompt() with the drafter's rows; the positions past the last whole group as spec_read reads them. false: not read.
    int branch_pos = 0;
    bool prompt_spec(const std::vector<int> &ids, int way, const Checkpoint &save = {}, float *branch = nullptr) {
        branch_pos = 0;
        const char *profile = getenv("M5_PROFILE");
        const bool measure = profile && !strcmp(profile, "1");
        profile_route = measure || (profile && !strcmp(profile, "host"));
        route_sync_ms = route_submit_ms = 0;
        const double t0 = measure ? e.sp_clock() : 0;
        const int T = (int)ids.size(), n = whole(T);
        const int width = also.empty() ? 0 : open_prompt(n, 0, way);
        if (!width) { profile_route = false; return false; }
        const double t1 = measure ? e.sp_clock() : 0;
        const bool previous = stamps;
        if (measure) stamps = true;
        last_rows = [&](const uint16_t *rows, int p0, int P) { mtp_keys(rows, p0, P, p0 + P < T ? ids[p0 + P] : -1); };
        const int np = (n + width - 1) / width, even = std::min(width, (n / np + 7) / 8 * 8);
        for (int a = 0; a < n;) { const int k = std::min(even, n - a);
            // Split only the last GDP walk, never attention or expert routing.
            // Keep at least one full group before the saved boundary in this tile.
            const bool snapshot = branch && a + k == n && (k - 1) % Q + 1 >= 40;
            piece(ids.data() + a, k, false, nullptr, a + k == n, snapshot ? branch : nullptr);
            if (snapshot) branch_pos = n - 32;
            if (measure) {
                if (a + k != n) CK(cudaStreamSynchronize(sm));
                auto times = parts();
                fprintf(stderr, "m5: profile-piece pos=%d tokens=%d host_ms=%.4f", a, k, host_ms);
                for (double v : times) fprintf(stderr, " %.4f", v);
                fprintf(stderr, "\n");
            }
            a += k;
        }
        stamps = previous;
        const double t2 = measure ? e.sp_clock() : 0;
        close(way); last_rows = nullptr;
        if (profile_route) fprintf(stderr, "m5: profile-route tokens=%d host_sync_ms=%.4f host_submit_ms=%.4f\n", T, route_sync_ms, route_submit_ms);
        profile_route = false;
        if (measure) fprintf(stderr, "m5: profile-read tokens=%d wide=%d open_ms=%.4f pieces_ms=%.4f close_ms=%.4f\n", T, n, t1-t0, t2-t1, e.sp_clock()-t2);
        return finish_spec(ids, n, save);
    }
    // every matrix's rows in lots of bR, uploaded once a width of piece
    std::map<const uint8_t *, size_t> where;
    void lots_for(int P) {
        if (lotsP == P) return; CK(cudaStreamSynchronize(sm)); hlots.clear(); where.clear(); lotsP = P;
        const auto add = [&](const Lin &l) { if (!l.w || where.count(l.w)) return; where[l.w] = hlots.size(); for (int a = 0; a < P; a += bR) hlots.push_back({l.w, l.sc, a, std::min(bR, P - a)}); };
        for (size_t b = 0; b < e.blocks.size(); ++b) { const Block &B = e.blocks[b]; for (const Lin *l : {&B.wq, &B.wk, &B.wv, &B.wgate, &B.wo, &B.iq, &B.ik, &B.f1, &B.f2, &B.gate, &B.down, &B.up, (const Lin *)&extra[b]}) add(*l); }
        for (const Lin *l : also) add(*l); if (hlots.size() > nlots) die("more lots of rows than were made room for"); CK(cudaMemcpy(lots, hlots.data(), hlots.size() * sizeof(PTask), cudaMemcpyHostToDevice));
    }
    // out [n][stride] = in [n][cols] by the matrix, for the piece's positions a .. a + n; in holds the whole piece unless local.
    void times(const Lin &l, const void *in, const void *scale, float *out, int stride, int a, int n, bool round, bool local = false) {
        const PTask *t = lots + where.at(l.w) + a / bR; const dim3 grid(l.rows / bR, (n + bR - 1) / bR); const int cb = l.kind == W_E4M3 ? l.cols : l.cols * 2; float *o = out - (size_t)a * stride; const uint32_t *s = (const uint32_t *)scale; const uint8_t *i = (const uint8_t *)in;
        if (l.rows % bR || a % bR) die("a product that is not whole tiles");
        if (local) { i -= (size_t)a * cb; if (s) s -= l.kind == W_E4M3 ? (size_t)a * (l.cols / 128) : (size_t)a * (l.cols / 32); }
        if (l.kind == W_E4M3) k_prod<P_FP8, false><<<grid, 256, 0, sm>>>(t, i, s, nullptr, cb, o, stride, round);
        else if (l.kind == W_I8) {
            const bool qkv = l.cols == nD && l.rows >= nD;
            const bool extra = (l.cols == nD && (l.rows == gOUT || l.rows == bR)) || (l.cols == gOUT && l.rows == nD);
            if (i16_reg && ((fixed_tile == 1 && qkv) || (fixed_tile == 2 && (qkv || extra))))
                k_prod<P_I16, false, false, false, 0, 1, true><<<grid, 256, 0, sm>>>(t, i, s, nullptr, cb, o, stride, round);
            else if (i16_reg && qkv) k_prod<P_I16, false, false, false, 0, 1><<<grid, 256, 0, sm>>>(t, i, s, nullptr, cb, o, stride, round);
            else k_prod<P_I16, false><<<grid, 256, 0, sm>>>(t, i, s, nullptr, cb, o, stride, round);
        }
        else if (l.kind == W_BF16) k_prod<P_BF16, false><<<grid, 256, 0, sm>>>(t, i, nullptr, nullptr, cb, o, stride, round);
        else die("a matrix stored in a form the long read does not have");
    }
    // The same as times() for each of up to six matrices of one form and width over one input, in one launch.
    struct One { const Lin *l; float *out; int stride; };
    void times_many(std::initializer_list<One> ms, const void *in, const void *scale, int a, int n, bool round) {
        const Lin &l0 = *ms.begin()->l; Parts pp; int tiles = 0;
        for (const One &m : ms) {
            if (m.l->kind != l0.kind || m.l->cols != l0.cols || m.l->rows % bR || a % bR || pp.n == 6) die("matrices that cannot share a launch");
            pp.from[pp.n] = tiles; pp.lot[pp.n] = (int)(where.at(m.l->w) + a / bR); pp.y[pp.n] = m.out - (size_t)a * m.stride; pp.ys[pp.n] = m.stride; ++pp.n; tiles += m.l->rows / bR;
        }
        const dim3 grid(tiles, (n + bR - 1) / bR); const int cb = l0.kind == W_E4M3 ? l0.cols : l0.cols * 2; const uint32_t *s = (const uint32_t *)scale; const uint8_t *i = (const uint8_t *)in;
        if (l0.kind == W_E4M3) k_prod<P_FP8, false, false, true><<<grid, 256, 0, sm>>>(lots, i, s, nullptr, cb, nullptr, 0, round, nullptr, nullptr, pp);
        else if (l0.kind == W_I8) k_prod<P_I16, false, false, true><<<grid, 256, 0, sm>>>(lots, i, s, nullptr, cb, nullptr, 0, round, nullptr, nullptr, pp);
        else if (l0.kind == W_BF16) k_prod<P_BF16, false, false, true><<<grid, 256, 0, sm>>>(lots, i, nullptr, nullptr, cb, nullptr, 0, round, nullptr, nullptr, pp);
        else die("a matrix stored in a form the long read does not have");
    }
    const bool prod4 = getenv("M5_PROD4") && atoi(getenv("M5_PROD4")) != 0;   // M5_PROD4=1: the routed experts by k_prod4 (stages of 64, the same bits)
    const int isc = getenv("M5_ISC") && atoi(getenv("M5_ISC")) == 32 ? 32 : 16;   // M5_ISC=32: the indexer's scores with 32 positions a block (the same bits)
    const bool ik8 = direct_ik || (getenv("M5_IK8") && atoi(getenv("M5_IK8")) != 0);   // M5_IK8=1: the scores read the indexer's keys as E4M3 codes and a scale (the same values)
    const bool sel512 = !getenv("M5_SEL512") || atoi(getenv("M5_SEL512")) != 0;   // from 32,768 keys the choice takes 512 threads a block (the same ids; 1.33 times at 64K); M5_SEL512=0 keeps 256
    const bool sel3 = getenv("M5_SEL3") && atoi(getenv("M5_SEL3")) != 0;   // M5_SEL3=1: the indexer's choice by k_iselect3 (the same ids)
    const bool sel2 = getenv("M5_SEL2") && atoi(getenv("M5_SEL2")) != 0;   // M5_SEL2=1: the indexer's choice by k_iselect2 (the same ids)
    const bool one_launch = getenv("M5_GONE") && atoi(getenv("M5_GONE")) != 0;   // M5_GONE=1: the GDP block's five products in one launch: the same bits, measured 1.6 % slower (307.8 against 303.0 ms at 16,384)
    void ffn(const Lin &f1, const Lin &f2, float *out, int P) {
        if (dense_tile_rows && P > dense_tile_rows) {
            for (int a = 0; a < P; a += dense_tile_rows) {
                const int n = std::min(dense_tile_rows, P - a), tasks = (n + bR - 1) / bR;
                const PTask *source = lots + where.at(f1.w) + a / bR;
                CK(cudaMemcpyAsync(tin, source, (size_t)tasks * sizeof(PTask), cudaMemcpyDeviceToDevice, sm));
                k_rebase_tasks<<<g256(tasks), 256, 0, sm>>>(tin, nullptr, tasks, a);
                k_prod<P_FP8, false, true><<<dim3(f1.rows / bR, tasks), 256, 0, sm>>>(tin, y + (size_t)a * f1.cols,
                        ys + (size_t)a * (f1.cols / 128), nullptr, f1.cols, nullptr, f1.rows, 1, hid, (uint8_t *)hids);
                times(f2, hid, hids, out + (size_t)a * nD, nD, a, n, true, true);
            }
            return;
        }
        k_prod<P_FP8, false, true><<<dim3(f1.rows / bR, (P + bR - 1) / bR), 256, 0, sm>>>(lots + where.at(f1.w), y, ys, nullptr, f1.cols, nullptr, f1.rows, 1, hid, (uint8_t *)hids); times(f2, hid, hids, out, nD, 0, P, true);
    }
    void gdp(Block &B, const Lin &db, int P, float *snapshot = nullptr) {
        for (int a = 0, next; a < P; a = next) {
            int n = std::min(Q, P - a); if (P - a > n && P - a - n < 8) n -= bR;   // no stretch shorter than the convolution's window
            next = a + n;
            if (one_launch) times_many({{&B.wq, qkv, gC}, {&B.wk, qkv + gQ, gC}, {&B.wv, qkv + gQ + gKK, gC}, {&B.wgate, gate, gOUT}, {&db, two, bR}}, x, xs, a, n, true);
            else { times(B.wq, x, xs, qkv, gC, a, n, true); times(B.wk, x, xs, qkv + gQ, gC, a, n, true); times(B.wv, x, xs, qkv + gQ + gKK, gC, a, n, true); times(B.wgate, x, xs, gate, gOUT, a, n, true); times(db, x, xs, two, bR, a, n, true); }
            k_columns<<<g256((size_t)n * gH), 256, 0, sm>>>(two, bR, 0, gH, 1.0f, dec, n); k_columns<<<g256((size_t)n * gH * gHH), 256, 0, sm>>>(two, bR, gH, gH * gHH, 1.0f, bet, n); at(S_GIN);
            k_convw<<<dim3((gC / 4 + 255) / 256, (n + CP - 1) / CP), 256, 0, sm>>>(B.hist, qkv, B.cw, cv, n); conv_kept(B.hist, qkv, n, sm); at(S_CONV);
            {
                auto walk = gdpvb == 8 ? gdp_prompt<8> : gdpvb == 4 ? gdp_prompt<4> : gdpvb == 32 ? gdp_prompt<32>
                          : static_walk && shared_reduce ? gdp_prompt<16,0,true,true>
                          : static_walk ? gdp_prompt<16,0,true> : gdp_prompt<16>;
                if (snapshot && next == P) {
                    const int cut = n - 32;
                    const size_t state = (size_t)gH * gV * gK;
                    walk(B.S, cv, dec, bet, B.alog, B.dtb, co, go, e.oscale, 1, cut, sm);
                    CK(cudaMemcpyAsync(snapshot, B.S, state * sizeof(float), cudaMemcpyDeviceToDevice, sm));
                    conv_kept(snapshot + state, qkv, cut, sm);
                    walk(B.S, cv + (size_t)cut * gC, dec + (size_t)cut * gH, bet + (size_t)cut * gH * gHH,
                         B.alog, B.dtb, co, go + (size_t)cut * gOUT, e.oscale, 1, 32, sm);
                } else walk(B.S, cv, dec, bet, B.alog, B.dtb, co, go, e.oscale, 1, n, sm);
            } at(S_STATE);
            RowOut o; o.code = gy; o.scale = gys; k_gatew<<<(unsigned)(((size_t)n * gH + 7) / 8), 256, 0, sm>>>(go, gate, B.onorm, o, n); at(S_GATE); times(B.wo, gy, gys, u + (size_t)a * nD, nD, a, n, true, true); at(S_GOUT);
        }
    }
    // The only two places where the long read touches the engine's keys, values and indexer keys (B.K, B.V, B.IK), and the form
    // they lie in: keep() rounds a piece's rows into them behind the ones read, from_kept() gives rows 0 .. N - 1 as BF16.
    void keep(const float *rows, float *all, const KVStorage &packed, int cols, int group, int P) {
        e.store_kv_fp8(all, packed, rows, P * cols, group, cols);
    }
    template<int Group> void from_kept(const float *all, const KVStorage &packed, uint16_t *half, int cols, int N) {
        const size_t values = (size_t)N * cols;
        if (packed.codes) k_packed_halves<<<g256(values), 256, 0, sm>>>(packed.fp8<Group>(), half, values);
        else k_halves<<<g256(values), 256, 0, sm>>>(all, half, values);
    }
    void sparse_select(int N, int p0, int P, const uint8_t *keys8, const float *scales8) {
        const int stride = (N + 31) / 32 * 32, step = m5_wide_score_step(N, scb());
        for (int a = 0; a < P; a += step) {
            const int n = std::min(step, P - a); if (p0 + a + n <= aTOPK) continue;
            { const dim3 gr((p0 + a + n + AKEYS - 1) / AKEYS, (n + isc - 1) / isc); const uint16_t *qa = iqh + (size_t)a * iH * iD; const float *wa = wi + (size_t)a * iH;
              if (isc == 32) { if (ik8) k_iscore<32, true><<<gr, 256, 0, sm>>>(qa, wa, Ih, p0 + a, n, sc, stride, keys8, scales8); else k_iscore<32, false><<<gr, 256, 0, sm>>>(qa, wa, Ih, p0 + a, n, sc, stride); }
              else { if (ik8) k_iscore<16, true><<<gr, 256, 0, sm>>>(qa, wa, Ih, p0 + a, n, sc, stride, keys8, scales8); else k_iscore<16, false><<<gr, 256, 0, sm>>>(qa, wa, Ih, p0 + a, n, sc, stride); } } at(S_ISCORE); if (sel512 && p0 + a >= 32768) k_iselectT<512><<<n, 512, 0, sm>>>(sc, p0 + a, stride, ids + (size_t)a * aTOPK); else if (sel3) k_iselect3<<<n, 256, 0, sm>>>(sc, p0 + a, stride, ids + (size_t)a * aTOPK); else if (sel2) k_iselect2<<<n, 256, 0, sm>>>(sc, p0 + a, stride, ids + (size_t)a * aTOPK); else k_iselect<<<n, 256, 0, sm>>>(sc, p0 + a, stride, ids + (size_t)a * aTOPK); at(S_SCORE);
        }
    }
    void sparse_tiled(Block &B, const Lin &iw, int p0, int P, int tile) {
        const int N = p0 + P;
        if (B.index != 1 || tile > attention_cap || tile % bR || tile % m5_wide_score_step(N, scb()))
            die("wide attention tile does not match the product and score cuts");
        // All K/V/IK projections finish before any query tile uses them.
        // Keep the original MXFP8 input in y/ys for the later Q products.
        for (int a = 0; a < P; a += tile) {
            const int n = std::min(tile, P - a); const size_t D = (size_t)n * nD;
            uint8_t *code = y + (size_t)a * nD; uint32_t *scale = ys + (size_t)a * (nD / 128);
            k_floats<<<g256(D), 256, 0, sm>>>(xh + (size_t)a * nD, xf, D);
            k_quant8<<<g256(D / 4), 256, 0, sm>>>(xf, code, scale, D);
            k_wide_position<<<1, 1, 0, sm>>>(e.dpos, p0 + a);
            times(B.wk, y, ys, af, aHD, a, n, true); keep(af, B.K, B.Kpack, aHD, aKVG, n);
            times(B.wv, y, ys, af, aHD, a, n, true); keep(af, B.V, B.Vpack, aHD, aKVG, n);
            times(B.ik, xh, nullptr, af, iD, a, n, true); k_lnorm<<<n, 256, 0, sm>>>(af, B.ikn_w, B.ikn_b, af, iD, ieps, 1); keep(af, B.IK, B.IKpack, iD, iD, n);
        }
        k_wide_position<<<1, 1, 0, sm>>>(e.dpos, p0);
        if (!direct_kv) { from_kept<aKVG>(B.K, B.Kpack, Kh, aHD, N); from_kept<aKVG>(B.V, B.Vpack, Vh, aHD, N); }
        const uint8_t *keys8 = direct_ik ? B.IKpack.codes : I8;
        const float *scales8 = direct_ik ? B.IKpack.scales : S8;
        if (N > aTOPK && !direct_ik) {
            if (ik8) e.read_kv<iD>(B.IK, B.IKpack, [&](auto keys) { k_ik8<<<(N + 7) / 8, 256, 0, sm>>>(keys, I8, S8, N); });
            else from_kept<iD>(B.IK, B.IKpack, Ih, iD, N);
        }
        for (int a = 0; a < P; a += tile) {
            const int n = std::min(tile, P - a); const size_t D = (size_t)n * nD, O = (size_t)n * aOUT;
            times(B.wq, y, ys, af, aOUT, a, n, true); k_halves<<<g256(O), 256, 0, sm>>>(af, qh, O);
            if (N > aTOPK) {
                times(iw, xh, nullptr, af, bR, a, n, true); k_columns<<<g256((size_t)n * iH), 256, 0, sm>>>(af, bR, 0, iH, e.iscale, wi, n);
                k_floats<<<g256(D), 256, 0, sm>>>(xh + (size_t)a * nD, xf, D);
                k_lnorm<<<n, 256, 0, sm>>>(xf, B.iqn_w, B.iqn_b, xf, nD, ieps, 1);
                k_quant8<<<g256(D / 4), 256, 0, sm>>>(xf, y + (size_t)a * nD, ys + (size_t)a * (nD / 128), D);
                times(B.iq, y, ys, af, iH * iD, a, n, true); k_kvw<<<(unsigned)(((size_t)n * iH + 7) / 8), 256, 0, sm>>>(af, iqh, (size_t)n * iH);
                at(S_AIN); sparse_select(N, p0 + a, n, keys8, scales8);
            }
            at(S_SCORE);
            if (direct_kv) k_attn<<<n, 256, 0, sm>>>(qh, B.Kpack.fp8<aKVG>(), B.Vpack.fp8<aKVG>(), ids, p0 + a, e.ascale, oh);
            else k_attn<<<n, 256, 0, sm>>>(qh, Kh, Vh, ids, p0 + a, e.ascale, oh);
            at(S_ATTN); k_floats<<<g256(O), 256, 0, sm>>>(oh, af, O); k_quant8<<<g256(O / 4), 256, 0, sm>>>(af, o8, o8s, O);
            times(B.wo, o8, o8s, u + (size_t)a * nD, nD, a, n, true, true); at(S_AOUT);
        }
    }
    void sparse(Block &B, const Lin &iw, int p0, int P) {
        const int N = p0 + P; const size_t D = (size_t)P * nD;
        if (attention_tile_rows) {
            const int tile = m5_wide_query_tile(attention_tile_rows, N, scb(), bR);
            if (P > tile) { sparse_tiled(B, iw, p0, P, tile); return; }
            if (P > attention_cap) die("wide attention rows exceed the reserved tile");
        }
        k_floats<<<g256(D), 256, 0, sm>>>(xh, xf, D); k_quant8<<<g256(D / 4), 256, 0, sm>>>(xf, y, ys, D);   // the ffn's input is read after the mixer: its room is free
        times(B.wq, y, ys, af, aOUT, 0, P, true); k_halves<<<g256((size_t)P * aOUT), 256, 0, sm>>>(af, qh, (size_t)P * aOUT);
        const auto store = [&](const Lin &l, const void *in, const void *s, float *to, const KVStorage &packed, uint16_t *half, int cols) {   // rounded into the engine's own array, then all of it as BF16
            times(l, in, s, af, cols, 0, P, true); keep(af, to, packed, cols, aKVG, P);
            if (!direct_kv) from_kept<aKVG>(to, packed, half, cols, N); };
        store(B.wk, y, ys, B.K, B.Kpack, Kh, aHD); store(B.wv, y, ys, B.V, B.Vpack, Vh, aHD);
        if (B.index != 1) die("the long read knows sparse blocks with an indexer of their own");
        times(B.ik, xh, nullptr, af, iD, 0, P, true); k_lnorm<<<P, 256, 0, sm>>>(af, B.ikn_w, B.ikn_b, af, iD, ieps, 1); keep(af, B.IK, B.IKpack, iD, iD, P); at(S_AIN);
        if (N > aTOPK) {
            const uint8_t *keys8 = direct_ik ? B.IKpack.codes : I8;
            const float *scales8 = direct_ik ? B.IKpack.scales : S8;
            if (!direct_ik) {
                if (ik8) e.read_kv<iD>(B.IK, B.IKpack, [&](auto keys) { k_ik8<<<(N + 7) / 8, 256, 0, sm>>>(keys, I8, S8, N); });
                else from_kept<iD>(B.IK, B.IKpack, Ih, iD, N);
            }
            times(iw, xh, nullptr, af, bR, 0, P, true); k_columns<<<g256((size_t)P * iH), 256, 0, sm>>>(af, bR, 0, iH, e.iscale, wi, P);
            k_lnorm<<<P, 256, 0, sm>>>(xf, B.iqn_w, B.iqn_b, xf, nD, ieps, 1); k_quant8<<<g256(D / 4), 256, 0, sm>>>(xf, y, ys, D); times(B.iq, y, ys, af, iH * iD, 0, P, true); k_kvw<<<(unsigned)(((size_t)P * iH + 7) / 8), 256, 0, sm>>>(af, iqh, (size_t)P * iH);
            at(S_AIN); sparse_select(N, p0, P, keys8, scales8);
        }
        at(S_SCORE);
        if (direct_kv) k_attn<<<P, 256, 0, sm>>>(qh, B.Kpack.fp8<aKVG>(), B.Vpack.fp8<aKVG>(), ids, p0, e.ascale, oh);
        else k_attn<<<P, 256, 0, sm>>>(qh, Kh, Vh, ids, p0, e.ascale, oh);
        at(S_ATTN); k_floats<<<g256((size_t)P * aOUT), 256, 0, sm>>>(oh, af, (size_t)P * aOUT); k_quant8<<<g256((size_t)P * aOUT / 4), 256, 0, sm>>>(af, o8, o8s, (size_t)P * aOUT); times(B.wo, o8, o8s, u, nD, 0, P, true); at(S_AOUT);
    }
    void route_choose(Block &B, int P) {
        const int G = groups_of(P);
        k_pickw<<<(P + 7) / 8, 256, 0, sm>>>(lg, B.dbias, ix, wt, P); k_mark<<<(G + 3) / 4, 128, 0, sm>>>(ix, count, G, P); k_spread<<<mE / 8, 256, 0, sm>>>(count, tot, G);
    }
    void route_fetch(int i, int P, bool early = false) {
        const bool counts = getenv("M5_COUNTS") != nullptr;
        if (counts || feed.select_fetch) {
            const double start_read = profile_route ? e.sp_clock() : 0;
            std::vector<int> c(mE); CK(cudaMemcpyAsync(c.data(), tot, mE * sizeof(int), cudaMemcpyDeviceToHost, sm)); CK(cudaStreamSynchronize(sm));
            if (profile_route) route_sync_ms += e.sp_clock() - start_read;
            if (counts) {                                  // what tasks of 128, 96 and 64 rows leave empty, summed over experts
                long long n = 0, t[3] = {0, 0, 0}; int used = 0, top = 0; const int R[3] = {128, 96, 64};
                for (int v : c) { n += v; used += v > 0; top = std::max(top, v); for (int k = 0; k < 3; ++k) t[k] += (long long)(v + R[k] - 1) / R[k] * R[k]; }
                // The feeder plans all nonresident experts after lending; count those selected by the actual router.
                int selected_nonresident = 0;
                for (int x : feed.out[i]) selected_nonresident += c[x] > 0;
                fprintf(stderr, "counts: layer %d, %d positions, %lld rows over %d experts (most %d), filled rows of 128 %lld, of 96 %lld, of 64 %lld, nonresident %zu, selected nonresident %d\n", i, P, n, used, top, t[0], t[1], t[2], feed.out[i].size(), selected_nonresident);
            }
            if (feed.select_fetch) {
                const double start_submit = profile_route ? e.sp_clock() : 0;
                if (feed.batch_limit) {
                    feed.batch_counts = std::move(c); feed.batch_layer = i; feed.first_queued = false;
                    feed.bank_queue.reset();
                    feed.batch_ranges = m5_expert_ranges(feed.batch_counts.data(), mE, bR, std::max(1, feed.room),
                                                        [&](int x) { return e.eplace[feed.layer[i]][x] >= 0; });
                    if (feed.batch_ranges.empty()) die("expert subpass has no tasks");
                    if (feed.batch_early && early) {
                        if (feed.banked) feed.queue_ranges(i, sm);
                        else feed.copy_range(i, feed.batch_ranges.front(), sm, 0);
                        feed.first_queued = true;
                    }
                } else {
                    feed.copy(i, c.data());
                    if (expert_page_tasks) feed.batch_counts = std::move(c);
                }
                if (profile_route) route_submit_ms += e.sp_clock() - start_submit;
            }
        }
    }
    void expert_product_rows(int layer, int tasks, int task_start = 0, int row_start = 0) {
#ifdef M5_ROW2_RESIDENT
        if (prod4 || !e.row2_ready) die("row2 requires ready default wide expert products");
#endif
        if (prod4) k_prod4<true><<<dim3(mEH / bR, tasks), 256, 0, sm>>>(tin + task_start, lat, lats, pos + row_start, mEL, nullptr, mEH, 1, hid, (uint8_t *)hids);
        else k_prod<P_FP4, false, true><<<dim3(mEH / bR, tasks), 256, 0, sm>>>(tin + task_start, lat, lats, pos + row_start, mEL, nullptr, mEH, 1, hid, (uint8_t *)hids);
        at(S_EXPERT1);
        if (feed.split_plane) {
            const double submit = profile_route ? e.sp_clock() : 0;
            feed.copy_second_plane(layer, sm);
            if (profile_route) route_submit_ms += e.sp_clock() - submit;
            feed.ready(layer, sm); at(S_WAIT);
        }
        float *result = yx + (size_t)row_start * mEL;
        if (prod4) k_prod4<false><<<dim3(mEL / bR, tasks), 256, 0, sm>>>(tout + task_start, hid, hids, nullptr, mEH, result, mEL, 0);
        else k_prod<P_FP4, false><<<dim3(mEL / bR, tasks), 256, 0, sm>>>(tout + task_start, hid, hids, nullptr, mEH, result, mEL, 0);
    }
    void expert_products(int layer, int tasks, int first, int end) {
        if (!expert_page_tasks) { expert_product_rows(layer, tasks); return; }
        if (feed.batch_counts.size() != mE) die("expert paging has no router counts");
        const auto pages = m5_expert_pages(feed.batch_counts.data(), mE, bR, expert_page_tasks, first, end);
        if (pages.empty() || pages.back().task + pages.back().tasks > tasks ||
            (feed.batch_limit && pages.back().task + pages.back().tasks != tasks)) die("expert page tasks exceed the planned interval");
        for (const M5ExpertPage &page : pages) {
            k_rebase_tasks<<<g256(page.tasks), 256, 0, sm>>>(tin + page.task, tout + page.task, page.tasks, page.row);
            expert_product_rows(layer, page.tasks, page.task, page.row);
            ++expert_pages;
        }
    }
    void expert_subpasses(Block &B, int i, int P, int G, int T) {
        if (feed.batch_layer != i || feed.layer[i] != B.layer || feed.batch_counts.size() != mE) die("expert subpass has no router counts");
        const auto &ranges = feed.batch_ranges;
        if (ranges.empty()) die("expert subpass has no tasks");
        int tasks = 0, rows = 0;
        for (const M5ExpertRange &range : ranges) tasks += range.tasks;
        for (int count : feed.batch_counts) rows += count;
        if (tasks > T || rows != P * mEK) die("expert subpasses exceeded planned task storage or missed routed rows");
        if (feed.banked && !feed.first_queued) {
            const double submit = profile_route ? e.sp_clock() : 0;
            feed.queue_ranges(i, sm);
            if (profile_route) route_submit_ms += e.sp_clock() - submit;
        }
        for (size_t k = 0; k < ranges.size(); ++k) {
            const M5ExpertRange &range = ranges[k];
            if (!feed.banked && (k || !feed.first_queued)) {
                const double submit = profile_route ? e.sp_clock() : 0;
                feed.copy_range(i, range, sm, (int)k);
                if (profile_route) route_submit_ms += e.sp_clock() - submit;
            }
            k_tasks_range<<<1, mE, 0, sm>>>(tot, start, feed.tab + (size_t)i * mE, tin, tout, range.tasks, range.first, range.end);
            if (!k) k_seat<<<(G + 3) / 4, 128, 0, sm>>>(ix, count, start, pos, seat, G, P);
            at(S_ROUTE); feed.ready_range(i, sm, (int)k); at(S_WAIT);
            expert_products(i, range.tasks, range.first, range.end);
            feed.done_range(i, sm, k + 1 == ranges.size(), (int)k); at(S_EXPERT);
            if (feed.banked && k + 1 < ranges.size()) {
                const double submit = profile_route ? e.sp_clock() : 0;
                feed.queue_ranges(i, sm);
                if (profile_route) route_submit_ms += e.sp_clock() - submit;
            }
        }
    }
    void experts(Block &B, int i, int P, bool early) {        // the shared expert into u2, the routed ones into u
        const int G = groups_of(P), T = tasks_most(P); const size_t L = (size_t)P * mEL; ffn(B.f1, B.f2, u2, P); at(S_SHARED);
        if (!early) times(B.gate, sh, nullptr, lg, mE, 0, P, false);
        times(B.down, sh, nullptr, z, mEL, 0, P, true); k_quant8<<<g256(L / 4), 256, 0, sm>>>(z, lat, lats, L);
        if (!early) route_choose(B, P);
        if (feed.batch_limit) {
            if (!early) route_fetch(i, P);
            expert_subpasses(B, i, P, G, T);
        } else {
            k_tasks<<<1, mE, 0, sm>>>(tot, start, feed.tab + (size_t)i * mE, tin, tout, T); k_seat<<<(G + 3) / 4, 128, 0, sm>>>(ix, count, start, pos, seat, G, P);
            if (!early) route_fetch(i, P);
            at(S_ROUTE); feed.ready(i, sm); at(S_WAIT);
            expert_products(i, T, 0, mE);
            feed.done(i, sm); at(S_EXPERT);
        }
        k_gather<<<(P + 7) / 8, 256, 0, sm>>>(yx, seat, wt, B.rnorm, rnh, P); times(B.up, rnh, nullptr, u, nD, 0, P, true); at(S_GATHER);
    }
    // the streams' step before a block (null: before the last norm): W results written with wr and ret, the block's reads made
    void streams(int W, FS wr, FS ret, const Block *B, int P) {
        StreamStep S; S.wr = wr; S.ret = ret; S.rd[0] = B ? B->rd_a : e.rd_out; S.norm[0] = B ? B->norm_a : e.norm_out; const bool two = B && B->ffn == 2, whole = B && B->gdp; S.rd[1] = two ? B->rd_s : S.rd[0]; S.norm[1] = two ? B->norm_s : S.norm[0];
        S.out[0].code = whole ? x : (uint8_t *)xh; S.out[0].scale = xs; S.out[1].code = (uint8_t *)sh; const unsigned g = (P + 3) / 4;
        const auto go = [&](auto w) { constexpr int K = decltype(w)::value;
            if (whole && two) k_stream<K, R_I16, R_BF16><<<g, 256, 0, sm>>>(st, u, u2, S, P); else if (whole) k_stream<K, R_I16, R_NONE><<<g, 256, 0, sm>>>(st, u, u2, S, P);
            else if (two) k_stream<K, R_BF16, R_BF16><<<g, 256, 0, sm>>>(st, u, u2, S, P); else k_stream<K, R_BF16, R_NONE><<<g, 256, 0, sm>>>(st, u, u2, S, P); };
        if (W == 0) go(std::integral_constant<int, 0>()); else if (W == 1) go(std::integral_constant<int, 1>()); else go(std::integral_constant<int, 2>());
    }
    // P positions after the ones read. each: called with a position's logits (on the host) for every position, or only the last.
    void piece(const int *tok, int P, bool all, const std::function<void(int, const float *)> &each, bool logits = true, float *snapshot = nullptr) {
        const int p0 = e.n_seen; if (P < 8 || P > cap || p0 + P > reach) die("a piece of %d positions does not fit the long read", P);
        CK(cudaStreamSynchronize(sm)); lots_for(P);
        // Choose before begin(): both feeder modes keep used[] and ran valid across complete pieces.
        feed.select_fetch = select_fetch_all || (select_fetch_max > 0 && P <= select_fetch_max);
        if (feed.single_buffer && !feed.select_fetch) die("single-buffer: an eager piece cannot use this loan");
        const bool early = route_early && feed.select_fetch;
        nmarks = 0; expert_pages = 0; const auto h0 = std::chrono::steady_clock::now();
        { const int nt = 8; std::vector<std::thread> th; for (int t = 0; t < nt; ++t) th.emplace_back([&, t] { for (int p = (int)((long long)P * t / nt); p < (int)((long long)P * (t + 1) / nt); ++p) { if (tok[p] < 0 || tok[p] >= nV) die("token id %d is outside the vocabulary of %d", tok[p], nV); memcpy(hemb + (size_t)p * nD, e.emb + (size_t)tok[p] * nD, (size_t)nD * 2); } }); for (auto &t : th) t.join(); }
        host_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - h0).count(); at(S_EMBED); CK(cudaMemcpyAsync(xh, hemb, (size_t)P * nD * 2, cudaMemcpyHostToDevice, sm)); CK(cudaStreamSynchronize(sm)); feed.begin();   // before the experts: behind two layers of them it waited 20 ms
        k_embedw<<<g256((size_t)P * nD / 8), 256, 0, sm>>>(xh, st, P); CK(cudaMemcpy(e.dpos, &p0, 4, cudaMemcpyHostToDevice)); at(S_EMBED);
        FS wr = {}, ret = {}; int W = 0, i = 0;
        for (size_t b = 0; b < e.blocks.size(); ++b) {
            Block &B = e.blocks[b]; streams(W, wr, ret, &B, P); at(S_STREAM);
            if (early && B.ffn == 2) {
                // The router reads the pre-mixer shortcut sh. Its input, logits, choices and row counts live
                // before the scratch overlay in layout(), so the mixer may run while the exact DMA completes.
                times(B.gate, sh, nullptr, lg, mE, 0, P, false); route_choose(B, P); route_fetch(i, P, true); at(S_ROUTE);
            }
            if (B.gdp) {
                gdp(B, extra[b], P, snapshot);
                if (snapshot) snapshot += (size_t)gH * gV * gK + (size_t)(gCONV - 1) * gC;
            } else sparse(B, extra[b], p0, P);
            wr = B.wr_a; ret = B.ret_a; W = 1; if (!B.ffn) continue;
            StreamStep S; S.wr = wr; S.ret = ret; S.rd[0] = S.rd[1] = B.rd_f; S.norm[0] = S.norm[1] = B.norm_f; S.out[0].code = y; S.out[0].scale = ys; k_stream<1, R_FP8, R_NONE><<<(P + 3) / 4, 256, 0, sm>>>(st, u, u2, S, P);
            at(S_STREAM); if (B.ffn == 2) experts(B, i++, P, early); else { ffn(B.f1, B.f2, u, P); at(S_SHARED); } wr = B.wr_f; ret = B.ret_f; W = B.ffn == 2 ? 2 : 1;
        }
        if (getenv("M5_TRACE_TRANSFERS") && !strcmp(getenv("M5_TRACE_TRANSFERS"), "1"))
            fprintf(stderr, "m5: wide-transfer rows=%d selective=%d early=%d bytes=%zu\n",
                    P, int(feed.select_fetch), int(early), feed.moved);
        if (feed.select_fetch) fprintf(stderr, "m5: selective-fetch: %d positions, %zu experts, %zu bytes\n", P, feed.moved / eBYTES, feed.moved);
        if (feed.predicted) fprintf(stderr, "m5: prefetch: %d of %d useful\n", feed.useful, feed.predicted);
        if (feed.single_buffer) fprintf(stderr, "m5: single-buffer: %d positions, %d slots lent\n", P, loan.n);
        if (feed.batch_limit) fprintf(stderr, "m5: expert-batches: %d positions, %d layer subpasses, buffer %d experts\n", P, feed.batch_passes, feed.room);
        if (feed.banked) fprintf(stderr, "m5: expert-pingpong: %d positions, %d experts per bank, %zu bytes reserved\n", P, feed.room, (size_t)2 * feed.room * feed.staged_bytes());
        if (expert_page_tasks) fprintf(stderr, "m5: expert-pages: %d positions, %d pages, limit %d tasks\n", P, expert_pages, expert_page_tasks);
        if (attention_tile_rows || mtp_tile_rows || dense_tile_rows)
            fprintf(stderr, "m5: wide-tiles: %d positions, attention %d/%d, mtp %d, dense %d\n", P,
                    attention_tile_rows ? std::min(P, m5_wide_query_tile(attention_tile_rows, p0 + P, scb(), bR)) : P,
                    attention_cap, mtp_tile_rows ? std::min(P, mtp_tile_rows) : P, dense_tile_rows ? std::min(P, dense_tile_rows) : P);
        if (feed.split_plane) fprintf(stderr, "m5: split-plane: %d positions, buffer %d experts at %zu bytes per expert\n", P, feed.room, feed.staged_bytes());
        if (early && (!feed.batch_limit || feed.batch_early)) fprintf(stderr, "m5: route-early: %d positions\n", P);
        if (early && feed.batch_limit && !feed.batch_early) fprintf(stderr, "m5: route-choice-early: %d positions\n", P);
        streams(W, wr, ret, nullptr, P); at(S_STREAM);
        if (snapshot) k_floats<<<g256(nD), 256, 0, sm>>>(xh + (size_t)(P - 33) * nD, snapshot, nD);
        if (last_rows) last_rows(xh, p0, P); e.n_seen += P; if (!logits) return;                  // the streams' norm is made all the same: a later piece does not need it
        for (int p = all ? 0 : P - 1; p < P; ++p) { k_floats<<<g256(nD), 256, 0, sm>>>(xh + (size_t)p * nD, e.hf, nD); e.headmul(e.hf); CK(cudaStreamSynchronize(sm)); if (each) each(p0 + p, e.hlogits); }
    }
};
