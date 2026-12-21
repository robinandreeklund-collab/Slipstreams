// A long read's memory and its experts. The read borrows the last expert places for its work; the experts that then have no
// place on the card come layer by layer into two buffers, one being filled while the other is in use. Needs the engine (m5.cu)
// and m5_prompt_route.cuh. Nothing in m5.cu changes: the places are one block (Engine::ebase) and their tables are its own.
struct Loan { uint8_t *base = nullptr; size_t bytes = 0; int n = 0; struct Was { int place, layer, expert; long long used; }; std::vector<Was> was; };
// The last n places, emptied; no token may be computed until they are given back. false: they cannot be lent.
inline bool lend(Engine &e, int n, Loan &l) {
    if (!e.ebase || n <= 0 || e.etot - n < 2 * mE) return false;
    e.places_side(false); CK(cudaStreamSynchronize(e.sm)); l = Loan(); l.n = n;
    for (int i = e.etot - n; i < e.etot; ++i) if (e.eowner_l[i] >= 0) { l.was.push_back({i, e.eowner_l[i], e.eowner_e[i], e.eused[i]}); e.eplace[e.eowner_l[i]][e.eowner_e[i]] = -1; e.eowner_l[i] = e.eowner_e[i] = -1; }
    e.etot -= n; e.pt.etot = e.etot; l.base = e.ebase + (size_t)e.etot * eBYTES; l.bytes = (size_t)n * eBYTES;
    // the clock's hand (--place-clock) walks places 0 .. etot - 1: kept inside, and the lent places' reference bits cleared,
    // so that no place the read writes is taken and none comes back marked
    if (e.pt.hand) { uint32_t h; CK(cudaMemcpy(&h, e.pt.hand, 4, cudaMemcpyDeviceToHost)); if (h >= (uint32_t)e.etot) { h = 0; CK(cudaMemcpy(e.pt.hand, &h, 4, cudaMemcpyHostToDevice)); } }
    if (e.pt.ref) CK(cudaMemset(e.pt.ref + e.etot, 0, (size_t)n));
    return true;
}
inline void fetch_all(std::vector<void *> &to, std::vector<const void *> &from, cudaStream_t s) {
    if (to.empty()) return; std::vector<size_t> size(to.size(), eBYTES); cudaMemcpyAttributes a = {}; a.srcAccessOrder = cudaMemcpySrcAccessOrderStream; a.flags = cudaMemcpyFlagPreferOverlapWithCompute; size_t first = 0;
    CK(cudaMemcpyBatchAsync(to.data(), from.data(), size.data(), to.size(), &a, &first, 1, s));
}
// The places again with the experts they had, from the host's memory.
inline void give_back(Engine &e, Loan &l) {
    if (!l.n) return; e.places_side(false); CK(cudaStreamSynchronize(e.sm)); e.etot += l.n; e.pt.etot = e.etot; std::vector<void *> to; std::vector<const void *> from;
    for (const auto &w : l.was) if (e.eplace[w.layer][w.expert] < 0) {
        e.eplace[w.layer][w.expert] = w.place; e.eowner_l[w.place] = w.layer; e.eowner_e[w.place] = w.expert; e.eused[w.place] = w.used;
        to.push_back(e.eslot(w.place)); from.push_back(e.elock[w.layer] + (size_t)w.expert * eBYTES);
    }
    fetch_all(to, from, e.sm); CK(cudaStreamSynchronize(e.sm)); l = Loan();
}
// Two ways that let the first token go first; the numbers are the same in all three, for where an expert lies changes none.
// Nothing fetched: the places are empty, the oldest of all, and a token that misses an expert fetches it into one.
inline void give_empty(Engine &e, Loan &l) {
    if (!l.n) return; e.places_side(false); CK(cudaStreamSynchronize(e.sm)); e.etot += l.n; e.pt.etot = e.etot; for (int i = e.etot - l.n; i < e.etot; ++i) { e.eowner_l[i] = e.eowner_e[i] = -1; e.eused[i] = -1; } l = Loan();
}
// Fetched behind the tokens: the places are held back as the newest of all (no token takes them) and filled `lot` at a time on
// a stream of its own; step(), between two tokens, sends the next lot when one has landed, and touches no table: they are the
// card's while tokens are written. When the last has landed all are entered at once, the tables' one trip to the host and back.
struct Refill {
    static constexpr long long HELD = 0xfffffff0ll; std::vector<Loan::Was> todo; size_t at = 0, sent = 0; int lot = 128; cudaEvent_t landed = nullptr; cudaStream_t cp = nullptr; long long nlots = 0;
    bool busy() const { return at < todo.size(); }
    void begin(Engine &e, Loan &l) {
        give_empty_held(e, l); at = sent = 0; if (!cp) { CK(cudaStreamCreate(&cp)); CK(cudaEventCreateWithFlags(&landed, cudaEventDisableTiming)); } if (busy()) send(e);
    }
    void give_empty_held(Engine &e, Loan &l) { todo = l.was; give_empty(e, l); for (const auto &w : todo) e.eused[w.place] = HELD; }
    void send(Engine &e) {
        std::vector<void *> to; std::vector<const void *> from; for (const size_t to_ = std::min(todo.size(), sent + lot); sent < to_; ++sent) { to.push_back(e.eslot(todo[sent].place)); from.push_back(e.elock[todo[sent].layer] + (size_t)todo[sent].expert * eBYTES); }
        fetch_all(to, from, cp); CK(cudaEventRecord(landed, cp)); ++nlots;
    }
    void enter(Engine &e) {                                  // an expert a token fetched meanwhile has a place already: this one is left empty
        e.places_side(false); for (; at < sent; ++at) { const auto &w = todo[at]; if (e.eplace[w.layer][w.expert] >= 0) { e.eused[w.place] = -1; continue; } e.eplace[w.layer][w.expert] = w.place; e.eowner_l[w.place] = w.layer; e.eowner_e[w.place] = w.expert; e.eused[w.place] = w.used; }
    }
    void step(Engine &e) { if (!busy()) return; const cudaError_t s = cudaEventQuery(landed); if (s == cudaErrorNotReady) return; CK(s); if (sent < todo.size()) send(e); else enter(e); }
    void stop(Engine &e) {                                   // before the places are lent again: what has been sent is entered, the rest stays empty
        if (!busy()) return; CK(cudaStreamSynchronize(cp)); enter(e); for (; at < todo.size(); ++at) e.eused[todo[at].place] = -1;
    }
    void destroy() { if (cp) { CK(cudaStreamDestroy(cp)); CK(cudaEventDestroy(landed)); } cp = nullptr; todo.clear(); at = 0; }
};
// How many places a read that needs `work` bytes has to borrow: the buffers hold the experts of the layer that misses most.
inline int loan_for(const Engine &e, size_t work) {
    std::vector<int> miss(e.layers.size(), 0); std::vector<char> has(e.layers.size(), 0);
    for (const Block &B : e.blocks) if (B.ffn == 2) { has[B.layer] = 1; for (int x = 0; x < mE; ++x) miss[B.layer] += e.eplace[B.layer][x] < 0; }
    for (int n = 1; n <= e.etot - 2 * mE; ++n) {
        const int i = e.etot - n; if (e.eowner_l[i] >= 0) ++miss[e.eowner_l[i]]; int top = 0; for (size_t k = 0; k < miss.size(); ++k) if (has[k]) top = std::max(top, miss[k]);
        if ((size_t)n * eBYTES >= work + (size_t)2 * top * eBYTES) return n;
    }
    return 0;
}
// The order of things on the two streams. Expert layer i of the read uses buffer i & 1: it is filled once layer i - 2 has been
// computed, and computed once it is filled. An event must have been recorded before it is waited for, so begin() issues the
// first two copies, and done(i), called right after layer i's products are issued, issues the copy for layer i + 2.
struct Feeder {
    cudaStream_t cp = nullptr; uint8_t *buf[2] = {nullptr, nullptr}; int room = 0; std::vector<int> layer; std::vector<std::vector<int>> out; std::vector<cudaEvent_t> full, used; ExpertAt *tab = nullptr; const Engine *e = nullptr; bool wait_each = false, ran = false, clock = false; std::vector<cudaEvent_t> asked, got;   // clock: when the card came to a layer's experts, and when it had them
    size_t moved = 0;
    void make(int n) {                                       // what stays from one read to the next
        if (!tab) CK(cudaMalloc((void **)&tab, (size_t)n * mE * sizeof(ExpertAt))); if (!cp) CK(cudaStreamCreate(&cp));
        while ((int)full.size() < n) { cudaEvent_t a, b; CK(cudaEventCreateWithFlags(&a, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&b, cudaEventDisableTiming)); full.push_back(a); used.push_back(b); CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); asked.push_back(a); got.push_back(b); }
    }
    static ExpertAt parts(const uint8_t *p) { return {p, p + e1c, p + e1c + e1s, p + e1c + e1s + e2c}; }
    void plan(Engine &en, uint8_t *buffers, size_t bytes) {  // after lend(): the tables say where each expert will be
        e = &en; layer.clear(); out.clear(); room = 0; for (const Block &B : en.blocks) if (B.ffn == 2) { layer.push_back(B.layer); out.emplace_back(); for (int x = 0; x < mE; ++x) if (en.eplace[B.layer][x] < 0) out.back().push_back(x); room = std::max(room, (int)out.back().size()); }
        if ((size_t)2 * room * eBYTES > bytes) die("the long read's buffers do not hold a layer's experts");
        buf[0] = buffers; buf[1] = buffers + (size_t)room * eBYTES; const int n = (int)layer.size(); std::vector<ExpertAt> t((size_t)n * mE);
        for (int i = 0; i < n; ++i) { for (int x = 0; x < mE; ++x) if (en.eplace[layer[i]][x] >= 0) t[(size_t)i * mE + x] = parts(en.eslot(en.eplace[layer[i]][x])); for (size_t k = 0; k < out[i].size(); ++k) t[(size_t)i * mE + out[i][k]] = parts(buf[i & 1] + k * eBYTES); }
        make(n); CK(cudaMemcpy(tab, t.data(), t.size() * sizeof(ExpertAt), cudaMemcpyHostToDevice));
    }
    void copy(int i) {
        if (i >= (int)layer.size()) return; std::vector<void *> to; std::vector<const void *> from; const int n = (int)layer.size();
        if (i >= 2) CK(cudaStreamWaitEvent(cp, used[i - 2], 0)); else if (ran && n >= 2) CK(cudaStreamWaitEvent(cp, used[(n - 1 - i) % 2 ? n - 2 : n - 1], 0));   // the pass before this one had the buffer last
        for (size_t k = 0; k < out[i].size(); ++k) { to.push_back(buf[i & 1] + k * eBYTES); from.push_back(e->elock[layer[i]] + (size_t)out[i][k] * eBYTES); }
        fetch_all(to, from, cp); moved += to.size() * eBYTES; CK(cudaEventRecord(full[i], cp)); if (wait_each) CK(cudaStreamSynchronize(cp));
    }
    void begin() { moved = 0; copy(0); copy(1); ran = true; }
    void ready(int i, cudaStream_t sm) { if (clock) CK(cudaEventRecord(asked[i], sm)); CK(cudaStreamWaitEvent(sm, full[i], 0)); if (clock) CK(cudaEventRecord(got[i], sm)); }   // before layer i's first expert product
    void done(int i, cudaStream_t sm) { CK(cudaEventRecord(used[i], sm)); if (wait_each) CK(cudaStreamSynchronize(sm)); copy(i + 2); }
    // ms the card stood at each layer's experts in the last pass with clock on, which must be over. Two events with nothing between them count too: a microsecond or so.
    std::vector<double> waits() const { std::vector<double> w; for (size_t i = 0; i < layer.size(); ++i) { float ms; CK(cudaEventElapsedTime(&ms, asked[i], got[i])); w.push_back(ms); } return w; }
    void close() { for (cudaEvent_t v : full) CK(cudaEventDestroy(v)); for (cudaEvent_t v : used) CK(cudaEventDestroy(v)); for (cudaEvent_t v : asked) CK(cudaEventDestroy(v)); for (cudaEvent_t v : got) CK(cudaEventDestroy(v)); asked.clear(); got.clear(); full.clear(); used.clear(); if (cp) CK(cudaStreamDestroy(cp)); cp = nullptr; if (tab) CK(cudaFree(tab)); tab = nullptr; ran = false; }
};
