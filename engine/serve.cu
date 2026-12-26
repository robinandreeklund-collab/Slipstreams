// Slipstream server: engine v2 behind an OpenAI-compatible HTTP interface, with requests that come and go.
//
//   serve.exe <weights dir> <slots> [port]              POST /v1/completions, /v1/chat/completions; GET /health, /v1/models
//   serve.exe <weights dir> <slots> --script <file>     scheduler check without a network (engine/compare_serve.py)
//
// Scheduler. The engine has <slots> stream slots; a request takes the lowest free one. Every step runs the first
// B slots, B being the smallest stream count that covers the occupied ones, as one captured graph per B. A small
// control array goes up before each step: per slot a forced token (the prompt, one token per step) or -1 (the slot
// feeds itself its own pick on the device), a new-sequence flag and a hold flag for empty slots. The picks come back
// as B ints. Two steps are kept in flight: step k + 1 is launched before the picks of step k are read, so the GPU
// never waits for the host; what the host needs for the next launch (prompt tokens, token budgets) it knows ahead,
// and only an end-of-sequence token is seen one step late (that slot runs one unused step).
// Control and picks live in two pinned mailboxes that the device addresses directly (steps alternate, so the two
// steps in flight never share one): the step's graph reads the control array and writes the picks and a step number
// with its own kernels, and the host sees the number change. A step is therefore one graph of kernels and no other
// call; in steady state it costs what the engine alone costs (8 streams 1,385 against 1,379 us, 64 streams 2,697
// against 2,678, same session). With copy nodes instead (SERVE_MAPPED=0) a step is about 60 us longer. A step in
// which no slot needs a forced token or a flag change takes a graph without the control part.
//
// Threads. The main thread owns the GPU and the slots. One network thread owns all sockets: it accepts, reads and
// tokenizes requests, and writes what the main thread posts (already framed as HTTP chunks).
// Decoding: greedy (temperature 0) or sampling with temperature, top_p, top_k and seed (the k_samp_* kernels in v2.cu).
#define V2_NO_MAIN
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#include "v2.cu"
#include "tok.h"
#include "json.h"
#include "net.h"
#include <atomic>
#include <condition_variable>
#include <ctime>
#include <immintrin.h>
#include <deque>
#include <memory>
#include <mutex>
#include <random>
#include <thread>

// ---------------------------------------------------------------- slot control on the device
struct Ctl { int force, flags; Samp sp; };                   // flags: 1 = new sequence, 2 = held (empty, or its prompt is being ingested in chunks), 4 = take sp; 1 takes it too
__global__ void k_slot_ctl(const Ctl *ctl, int *tok, int *st, Samp *samp) { PDL_WAIT();
    const int b = threadIdx.x; const Ctl c = ctl[b]; int *sb = st + b * 256;
    if (c.force >= 0) tok[b] = c.force;
    if (c.flags & 1) { sb[0] = 0; sb[1] = 0; }
    if (c.flags & 5) samp[b] = c.sp;
    sb[3] = c.flags >> 1 & 1;
}
// Clears the per-slot DeltaNet state of the slots that start a new sequence: conv history, state rows, pending terms.
// The attention cache needs nothing: it is read only below the slot's position.
struct ResetTab { uint32_t *p[5]; uint32_t words[5]; };
__global__ void k_slot_reset(const ResetTab *tab, const Ctl *ctl, int B, int parts) { PDL_WAIT();
    const ResetTab t = tab[blockIdx.x / parts]; const int part = blockIdx.x % parts;
    for (int b = 0; b < B; ++b) {
        if (!(ctl[b].flags & 1)) continue;
        for (int k = 0; k < 5; ++k) {
            const uint32_t w = t.words[k], lo = (uint32_t)((uint64_t)w * part / parts), hi = (uint32_t)((uint64_t)w * (part + 1) / parts);
            uint32_t *p = t.p[k] + (size_t)b * w;
            for (uint32_t i = lo + threadIdx.x; i < hi; i += blockDim.x) p[i] = 0;
        }
    }
}

// The same for the slots whose first chunk this is (the segments marked first), in the chunk graph.
__global__ void k_pf_reset(const ResetTab *tab, const PfTab *pf, int *st, int parts) { PDL_WAIT();
    const ResetTab t = tab[blockIdx.x / parts]; const int part = blockIdx.x % parts, ns = pf->nseg;
    for (int sg = 0; sg < ns; ++sg) {
        const Pf p = pf->seg[sg]; if (!p.first) continue;
        for (int k = 0; k < 5; ++k) {
            const uint32_t w = t.words[k], lo = (uint32_t)((uint64_t)w * part / parts), hi = (uint32_t)((uint64_t)w * (part + 1) / parts);
            uint32_t *q = t.p[k] + (size_t)p.slot * w;
            for (uint32_t i = lo + threadIdx.x; i < hi; i += blockDim.x) q[i] = 0;
        }
        if (blockIdx.x == 0 && threadIdx.x == 0) st[p.slot * 256 + 1] = 0;
    }
}

// Mailboxes in pinned host memory that the device addresses directly: the control array is read and
// the picks are written by these two kernels, and the host sees a step finish as a new number in the mailbox, so a
// step is nothing but kernels and the host makes no call to learn that it is done.
__global__ void k_mail_in(const Ctl *mail, Ctl *ctl) { PDL_WAIT(); ctl[threadIdx.x] = mail[threadIdx.x]; }
// The pass of a lone request: in and out through one mapped mailbox, so the host spins instead of waiting on the
// stream (the same trick the step graphs use; a blocking wait costs more than the pass's own slack).
struct PairBox { int tok[2], pos[2], force[2], pick[2], draft[2], seq, pad[3]; };
__global__ void k_pair_in(const PairBox *m, int *tok, int *st, int *mst, int *force) { PDL_WAIT();
    const int c = threadIdx.x;
    tok[c] = m->tok[c]; st[c * 256] = m->pos[c]; mst[c * 256] = m->pos[c]; force[c] = m->force[c];
}
__global__ void k_pair_out(const int *pick, const int *draft, PairBox *m, int want) { PDL_WAIT();
    const int c = threadIdx.x;
    m->pick[c] = pick[c]; m->draft[c] = draft[c];
    __threadfence_system();
    if (c == 0) m->seq = want;
}
__global__ void k_mail_out(const int *tok, int *mail, int n, int *counter) { PDL_WAIT();
    if ((int)threadIdx.x < n) mail[16 + threadIdx.x] = tok[threadIdx.x];
    __syncthreads();
    if (threadIdx.x == 0) { const int c = *counter + 1; *counter = c; mail[0] = c; }
}

// ---------------------------------------------------------------- engine thread
struct Run {                                                 // a request in a slot
    std::shared_ptr<Job> job; int slot = 0, produced = 0, scheduled = 0; bool closing = false, finished = false;
    Utf8Stream u8; std::string text, said; std::vector<int> ids; clk::time_point t0, t1;   // t1: when the first token left; said: a chat reply's whole text
    int reused = 0, end = 0; bool quiet = false;             // reused: prompt tokens taken from a kept state; quiet: no request, a reply read ahead up to position end
};
// A CONVERSATION IS READ ONCE, as in serve_q4.cu. What a slot knows after n tokens is its DeltaNet state and the first n
// rows of its attention caches (the draft head's too); both are copied aside whole, so a conversation goes on in any
// slot - a lone one in slot 0, where the passes are. n is a multiple of PFB: there the engine rounds the state, so what
// follows is computed as if the prompt had been read in one go. Copies are made where the last message of a long prompt
// begins, and after a chat reply: when nothing has come for ENGINE_AHEAD_MS (10) the reply is read as the next turn's
// history will hold it. ENGINE_KEEP: how many copies (8, as many as fit 2 GB of the card, but two; 0: off).
struct Kept { std::vector<int> ids; char *buf = nullptr; long long used = 0; };
struct Slot { std::shared_ptr<Run> run; int fed = 0, pos = 0; bool chunked = false; int mark = 0; };   // mark: where its state is copied aside   // chunked: the prompt went in by chunks, so the first step still has to deliver the sampling parameters
struct StepRec { int n = 0; bool head = false; const int *tok = nullptr; volatile int *seq = nullptr; int want = 0; cudaEvent_t ev = nullptr; std::vector<std::shared_ptr<Run>> emit; };
struct Scripted { int step; std::shared_ptr<Job> job; };

struct Server {
    static constexpr int MAXD = 8; int DEPTH = 2;            // steps in flight (SERVE_DEPTH)
    Batch bt; Tok tok; Shared sh; int Bmax = 0, ctx = 0;
    std::vector<int> sizes;                                  // active stream counts a step can have
    std::map<int, cudaGraphExec_t> graphs;                   // by key(); captured at start for the common cases, else on first use
    cudaStream_t cap = nullptr;                              // capture happens on its own stream, steps may be in flight
    Ctl *ctl_dev = nullptr; ResetTab *tab_dev = nullptr; int n_delta = 0;
    Ctl *mail_ctl[MAXD] = {}; int *mail_tok[MAXD] = {};      // pinned mailboxes, one per step in flight (step number modulo DEPTH)
    std::vector<Ctl> last_ctl;                               // what the device has: flags per slot
    bool mapped = true; int *counter_dev = nullptr;          // the device reads and writes the mailboxes itself (SERVE_MAPPED=0: copy nodes)
    std::vector<Slot> slots; std::deque<std::shared_ptr<Job>> waiting;
    StepRec ring[MAXD + 2]; std::deque<StepRec *> inflight; long long nsteps = 0, ntok = 0;
    // Prompt ingestion in chunks (SERVE_PREFILL=<fewest tokens worth a chunk>, 0 = off): one chunk per launch(), in
    // front of the step. A chunk has up to pf_cols columns (SERVE_PREFILL_COLS: 64 to 1024, default 1024; PF_BUSY while others write) and carries
    // prompt tokens of the slots that have waited longest: per slot whole blocks of PFB tokens, as many as fit, or the
    // rest of its prompt if that is at least pf_min. The engine rounds the state at every PFB-th position, so a
    // slot's arithmetic depends on its prompt only, never on how its tokens were packed or on what else is waiting.
    // Every chunk in flight has its own pinned staging entry.
    static constexpr int PFR = 8, PF_COLS = 1024, PF_BUSY = 256;   // PF_BUSY: the widest chunk while other streams are writing
    struct PfMail { PfTab tab; int tok[PF_COLS], mtok[PF_COLS]; };   // mtok: the token after each column's, for the draft head
    int pf_min = 4, pf_cols = PF_COLS; std::map<int, cudaGraphExec_t> pf_graphs; PfMail *pf_mail[PFR] = {}; cudaEvent_t pf_ev[PFR] = {}; long long nchunks = 0, chunk_tokens = 0;
    std::deque<Scripted> script; bool scripted = false;
    volatile int *lost = nullptr;                            // v1's lost_word
    std::vector<Kept> pool; std::vector<ResetTab> rtab; std::vector<uint16_t *> caches; long long nused = 0, nresumed = 0, nspared = 0, nread = 0; int IMS = -1;
    std::shared_ptr<Run> last_reply; double ahead_ms = getenv("ENGINE_AHEAD_MS") ? atof(getenv("ENGINE_AHEAD_MS")) : 10.0; bool ahead = envi("ENGINE_AHEAD", 1) != 0;
    static constexpr int MARK_LEAST = 512, AHEAD_COLS = 256;   // MARK_LEAST: fewer new tokens than this are not worth a chunk that ends at the mark
    void keep_init() {
        for (int i = 0; i < LAYERS; ++i) if (!bt.base.L[i].delta) { caches.push_back(bt.base.L[i].K16); caches.push_back(bt.base.L[i].V16); }
        if (pair_on) { caches.push_back(bt.M.K16); caches.push_back(bt.M.V16); }
        size_t kb = caches.size() * KVH * ctx * HD * 2; for (const ResetTab &t : rtab) for (uint32_t w : t.words) kb += (size_t)w * 4;
        IMS = tok.encode("<|im_start|>")[0];
        // Only for the own format. Its sums are integers, so a state is the same bits however the prompt was cut into chunks. With the MLX
        // file as it is, the sums are floats and follow the cut: a reply on a kept state could differ from the one on a cold read.
        const int want = pf_min > 0 && !scripted && bt.qmode ? envi("ENGINE_KEEP", 8) : 0;
        for (int i = 0; i < want; ++i) {                     // never the card's last gigabyte: it would spill to the host
            size_t fr = 0, all = 0; CK(cudaMemGetInfo(&fr, &all)); if (fr < kb + (1ull << 30) || (i >= 2 && (i + 1) * kb > (2ull << 30))) break;
            pool.emplace_back(); CK(cudaMalloc(&pool.back().buf, kb));
        }
        if (want) fprintf(stderr, "[serve] room for %zu kept conversations, %.0f MB each\n", pool.size(), kb / 1e6);
    }
    // The first n positions of slot b into a copy, or back. In stream order with the launches around it.
    void keep_move(Kept &k, int b, int n, bool save) {
        char *p = k.buf; const cudaStream_t s = bt.base.s;
        for (const ResetTab &t : rtab) for (int i = 0; i < 5; ++i) {
            const size_t w = (size_t)t.words[i] * 4; char *live = (char *)t.p[i] + b * w;
            CK(cudaMemcpyAsync(save ? p : live, save ? live : p, w, cudaMemcpyDeviceToDevice, s)); p += w;
        }
        const size_t row = (size_t)ctx * HD * 2;
        for (uint16_t *c : caches) {
            char *live = (char *)c + (size_t)b * KVH * row;
            CK(cudaMemcpy2DAsync(save ? p : live, row, save ? live : p, row, (size_t)n * HD * 2, KVH, cudaMemcpyDeviceToDevice, s)); p += KVH * row;
        }
    }
    // A slot that waits for its next chunk still goes through every step of the others, held, and writes at the position the card has for it.
    // That has to be n from the moment the copy is back: at the position of the slot's last request it would write into what was just restored.
    void place(int b, int n) { const int at[2] = {n, 0}; CK(cudaMemcpyAsync(bt.st + b * 256, at, sizeof at, cudaMemcpyHostToDevice, bt.base.s)); }
    void keep_here(int b) {
        Slot &s = slots[b]; if (!s.mark || s.fed != s.mark) return;
        const std::vector<int> &p = s.run->job->prompt; const int n = s.mark; s.mark = 0; Kept *k = nullptr;
        for (Kept &o : pool) { if ((int)o.ids.size() == n && std::equal(o.ids.begin(), o.ids.end(), p.begin())) { o.used = ++nused; return; } if (!k || o.used < k->used) k = &o; }
        keep_move(*k, b, n, true); k->ids.assign(p.begin(), p.begin() + n); k->used = ++nused;
    }
    Kept *kept_for(const std::vector<int> &p) {              // the longest copy that prompt p goes on from, with a chunk's worth left to read
        Kept *k = nullptr;
        for (Kept &o : pool) if (!o.ids.empty() && (int)o.ids.size() + pf_min < (int)p.size() && (!k || o.ids.size() > k->ids.size()) && std::equal(o.ids.begin(), o.ids.end(), p.begin())) k = &o;
        return k;
    }
    void seat(int b, const std::shared_ptr<Run> &r) {        // a request, or a reply to read ahead, into slot b
        Slot &s = slots[b]; s = Slot(); s.run = r; const std::vector<int> &p = r->job->prompt;
        if (pool.empty() || scripted) return;
        if (Kept *k = kept_for(p)) { const int n = (int)k->ids.size(); keep_move(*k, b, n, false); place(b, n); k->used = ++nused; s.fed = s.pos = r->reused = n; s.chunked = true; }
        if (r->quiet) { s.mark = r->end; return; }
        if (r->reused) { ++nresumed; nspared += r->reused; }
        int m = (int)p.size() - 1 - pf_min; if (r->job->chat) for (int i = m; i > 0; --i) if (p[i] == IMS) { m = i; break; }
        m = m / PFB * PFB; if (m - s.fed >= MARK_LEAST) s.mark = m;
    }
    // Whether the one request that waits is the turn after the reply being read ahead: it has to read the rest anyway.
    bool awaited(const Run &r) const {
        if (waiting.size() != 1 || waiting.front()->cancelled) return false; const std::vector<int> &p = waiting.front()->prompt, &q = r.job->prompt;
        return (int)p.size() > r.end + pf_min && std::equal(q.begin(), q.begin() + r.end, p.begin());
    }
    void read_ahead() {
        std::shared_ptr<Run> o; o.swap(last_reply); const std::vector<int> &p = o->job->prompt; int at = (int)p.size() - 1; while (at > 0 && p[at] != IMS) --at;
        if (at <= 0) return;
        std::string t = o->said;
        if (!o->job->echo) {                                 // the client leaves the reasoning out
            const size_t e = t.find("</think>"); if (e != std::string::npos) { t.erase(0, e + 8); t.erase(0, t.find_first_not_of(" \n\r\t")); }
        }
        auto j = std::make_shared<Job>(); const std::vector<int> h = tok.encode("<|im_start|>assistant\n" + t + "<|im_end|>\n<|im_start|>");
        j->prompt.assign(p.begin(), p.begin() + at); j->prompt.insert(j->prompt.end(), h.begin(), h.end());
        const int end = (int)j->prompt.size() / PFB * PFB; j->prompt.insert(j->prompt.end(), 2 * pf_min, IMS);   // the last block is a chunk of its own only if something follows it
        const Kept *k = kept_for(j->prompt); if (end - (k ? (int)k->ids.size() : 0) < PFB || (int)j->prompt.size() >= ctx) return;
        auto r = std::make_shared<Run>(); r->job = j; r->quiet = true; r->end = end; r->t0 = clk::now(); seat(0, r);
    }
    clk::time_point t_warm; long long done = 0;              // script mode: the time after the first 32 finished steps
    std::vector<Outgoing> pend;
    // A lone greedy request (SERVE_PAIR=0: off; needs <dir>/mtp.bin from tools/pack_mtp.py): once its prompt is in, the
    // engine thread decodes it by passes over [the known token, the draft head's guess of the next], one or two
    // tokens per pass, with the host in the loop (Batch::pair, Batch::mtp_step). The arithmetic per position is that
    // of the step graphs, so the tokens do not depend on whether or when this mode is used.
    bool pair_on = false; PairBox *pmail = nullptr, *pmail_dev = nullptr; cudaGraphExec_t pgraph[2][2] = {}; StepRec prec;
    long long npass = 0, npair = 0, nheld = 0, pass_steps = 0;
    int pair_seq = 0;                                    // the graphs are captured with 1..4 as their sequence number; a pass then waits for its own
    cudaGraphExec_t pair_graph(int two, int hpb) {
        cudaGraphExec_t &ge = pgraph[two][hpb - 1]; if (ge) return ge;
        bt.configure(8); bt.Ba = two + 1; bt.pair = two + 1; bt.attn_hpb = hpb;
        const cudaStream_t keep = bt.base.s; bt.base.s = cap;
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(cap, cudaStreamCaptureModeGlobal));
        k_pair_in<<<1, 2, 0, cap>>>(pmail_dev, bt.tok, bt.st, bt.mst, bt.mforce);
        bt.step(true);
        k_mtp_tok<<<1, 2, 0, cap>>>(bt.ppick, bt.mforce, bt.mtok); bt.mtp_step();
        k_pair_out<<<1, 2, 0, cap>>>(bt.ppick, bt.mpick, pmail_dev, ++pair_seq);
        CK(cudaStreamEndCapture(cap, &g)); pdl_graph(g, bt.B); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
        bt.base.s = keep; bt.pair = 0;
        return ge;
    }
    // The one running request, if passes are the way to decode it from here.
    bool pair_want() const {
        if (!pair_on || !waiting.empty()) return false;
        for (int b = 1; b < Bmax; ++b) if (slots[b].run) return false;
        const Slot &s = slots[0];
        if (!s.run) return false;
        const Run &r = *s.run;
        return !r.finished && !r.closing && !r.job->cancelled && s.fed == (int)r.job->prompt.size() && r.job->sp.temp <= 0.0f && s.pos + 4 < ctx && r.scheduled + 1 < r.job->max_tokens;
    }
    // Passes until the request ends or another one arrives. Nothing is in flight. False: no pass was made.
    bool pair_run() {
        Slot &s = slots[0]; const std::shared_ptr<Run> rp = s.run; Run &r = *rp;
        if (r.ids.empty()) return false;
        int li = 0; while (!bt.base.L[li].delta) ++li;
        float meta[2];                                       // pending terms of the DeltaNet state at this position (all layers and heads alike)
        CK(cudaStreamSynchronize(bt.base.s));
        CK(cudaMemcpy(meta, bt.gMeta[li] + (size_t)(s.pos % MP) * LH * (GR + 2), sizeof meta, cudaMemcpyDeviceToHost));
        int x = r.ids.back(), p = s.pos, nd = -1, n = (int)meta[1], made = 0;
        pmail->force[0] = pmail->force[1] = -1; prec.n = 1;
        for (;;) {
            { std::lock_guard<std::mutex> g(sh.mx); if (!sh.jobs.empty()) break; }
            if (!script.empty() && script.front().step <= nsteps + pass_steps) break;
            if (r.job->cancelled || r.finished || r.closing || p + 4 >= ctx) break;
            const int n0 = n + 1 >= GR ? 0 : n + 1;         // pending terms after column 0's step; column 1 may not fold
            const bool two = nd >= 0 && n0 + 1 < GR && r.scheduled + 2 <= r.job->max_tokens;
            pmail->tok[0] = x; pmail->tok[1] = two ? nd : 0; pmail->pos[0] = p; pmail->pos[1] = p + 1;
            const int two_i = two ? 1 : 0, hpb = p + 1 >= bt.base.attn_switch ? 2 : 1;
            const int want = 1 + two_i * 2 + (hpb - 1);       // the sequence number baked into that graph
            volatile int *seq = &pmail->seq; *seq = 0;
            CK(cudaGraphLaunch(pair_graph(two_i, hpb), bt.base.s));
            for (long long spins = 0; *seq != want; ++spins) {
                _mm_pause();
                if ((spins & 0xfffff) == 0xfffff) CK(cudaStreamQuery(bt.base.s) == cudaErrorNotReady ? cudaSuccess : cudaGetLastError());
            }
            ++npass; ++pass_steps; ++made; npair += two;
            const bool acc = two && pmail->pick[0] == nd; nheld += acc;
            const int got = acc ? 2 : 1;
            for (int i = 0; i < got && !r.finished; ++i) {
                ++r.scheduled; ++s.pos;
                if (r.scheduled == r.job->max_tokens || s.pos == ctx) r.closing = true;
                prec.emit[0] = rp; prec.tok = &pmail->pick[i]; process(prec);
            }
            p += got; n = acc ? n0 + 1 : n0; x = pmail->pick[got - 1]; nd = pmail->draft[got - 1];
        }
        if (!r.finished) {                                   // back to the step graphs: the device's token and position
            pmail->tok[0] = x; pmail->pos[0] = p;
            CK(cudaMemcpyAsync(bt.tok, pmail->tok, sizeof(int), cudaMemcpyHostToDevice, bt.base.s)); CK(cudaMemcpyAsync(bt.st, &pmail->pos[0], sizeof(int), cudaMemcpyHostToDevice, bt.base.s));
            CK(cudaStreamSynchronize(bt.base.s));
        }
        return made > 0;
    }

    void init(const char *dir, int slots_, int ctx_) {
        Bmax = slots_; ctx = ctx_;
        pf_min = envi("SERVE_PREFILL", pf_min);
        if (pf_min > 0) { pf_min = std::max(pf_min, 4); pf_cols = std::max(64, std::min((int)PF_COLS, envi("SERVE_PREFILL_COLS", PF_COLS) / 64 * 64)); }
        bt.init(dir, ctx, Bmax, pf_min > 0 ? pf_cols : 0);
        bt.setup_q(dir); if (!bt.qmode) bt.make_all_tiles();
        for (int b : {1, 2, 4, 8, 16, 24, 32, 40, 48, 56, 64, 96, 128, 160, 192, 224, 256}) if (b <= Bmax) sizes.push_back(b);
        if (Bmax < 8 || sizes.back() != Bmax) { fprintf(stderr, "slots must be one of 8..64 in steps of 8, or 96..256 in steps of 32\n"); exit(2); }
        slots.resize(Bmax);
        CK(cudaMalloc(&ctl_dev, Bmax * sizeof(Ctl)));
        std::vector<ResetTab> tab;
        for (int i = 0; i < LAYERS; ++i) {
            const Layer &l = bt.base.L[i]; if (!l.delta) continue;
            ResetTab t;
            t.p[0] = (uint32_t *)l.saved; t.words[0] = 4 * CONV;
            t.p[1] = (uint32_t *)l.S; t.words[1] = bt.gdn_half ? LH * LD * LD / 2 : LH * LD * LD;
            t.p[2] = (uint32_t *)bt.gKh[i]; t.words[2] = LH * GR * LD;
            t.p[3] = (uint32_t *)bt.gDh[i]; t.words[3] = LH * LD * GR;
            t.p[4] = (uint32_t *)bt.gMeta[i]; t.words[4] = MP * LH * (GR + 2);   // MP slots since the third column (bbcf3fe)
            tab.push_back(t);
        }
        n_delta = (int)tab.size(); rtab = tab;
        CK(cudaMalloc(&tab_dev, tab.size() * sizeof(ResetTab))); CK(cudaMemcpy(tab_dev, tab.data(), tab.size() * sizeof(ResetTab), cudaMemcpyHostToDevice));
        for (StepRec &r : ring) { CK(cudaEventCreateWithFlags(&r.ev, cudaEventDisableTiming)); r.emit.resize(Bmax); }
        prec.emit.resize(Bmax);
        if (bt.qmode && bt.qfuse && bt.gdn_half && bt.gdn_defer && bt.gdn_rows == 4 && envi("SERVE_PAIR", 1) != 0 && bt.load_mtp(dir)) {
            pair_on = true; CK(cudaHostAlloc(&pmail, sizeof(PairBox), cudaHostAllocMapped)); memset(pmail, 0, sizeof(PairBox));
            CK(cudaHostGetDevicePointer(&pmail_dev, pmail, 0));
        }
        DEPTH = std::max(1, std::min((int)MAXD, envi("SERVE_DEPTH", DEPTH)));
        mapped = envi("SERVE_MAPPED", mapped) != 0;
        lost = ::lost_word();
        const unsigned hf = mapped ? cudaHostAllocMapped : cudaHostAllocDefault;
        for (int k = 0; k < DEPTH; ++k) {                    // picks: [0] the step counter (mapped mode), [16..] one int per slot
            CK(cudaHostAlloc(&mail_ctl[k], Bmax * sizeof(Ctl), hf)); CK(cudaHostAlloc(&mail_tok[k], (16 + Bmax) * sizeof(int), hf));
            memset(mail_tok[k], 0, (16 + Bmax) * sizeof(int));
        }
        CK(cudaMalloc(&counter_dev, sizeof(int))); CK(cudaMemset(counter_dev, 0, sizeof(int)));
        CK(cudaStreamCreate(&cap));
        // Every slot starts held, so the first graphs leave the unused ones alone.
        last_ctl.assign(Bmax, Ctl{0, 2, {}});
        CK(cudaMemcpy(ctl_dev, last_ctl.data(), Bmax * sizeof(Ctl), cudaMemcpyHostToDevice));
        k_slot_ctl<<<1, Bmax, 0, bt.base.s>>>(ctl_dev, bt.tok, bt.st, bt.samp);
        CK(cudaDeviceSynchronize());
        if (!bt.gdn_half || !bt.gdn_defer) pf_min = 0;
        if (pf_min > 0) {
            for (int k = 0; k < PFR; ++k) { CK(cudaHostAlloc(&pf_mail[k], sizeof(PfMail), cudaHostAllocDefault)); CK(cudaEventCreateWithFlags(&pf_ev[k], cudaEventDisableTiming)); CK(cudaEventRecord(pf_ev[k], bt.base.s)); }
            for (int n : {16, 32, 64, 128, 256, 512, 1024}) if (n <= pf_cols) pf_graph(n);
        }
        for (int n : sizes) for (int head = 0; head < 2; ++head) for (int ctl = 0; ctl < 2; ++ctl) for (int par = 0; par < DEPTH; ++par) graph(n, 1, head != 0, ctl != 0, par);
        for (int n : sizes) for (int ctl = 0; ctl < 2; ++ctl) for (int par = 0; par < DEPTH; ++par) graph(n, 1, true, ctl != 0, par, true);
        for (int n : sizes) if (n <= 8 && ctx > bt.base.attn_switch) for (int ctl = 0; ctl < 2; ++ctl) for (int par = 0; par < DEPTH; ++par) graph(n, 2, true, ctl != 0, par);   // a long conversation's first step need not wait for its graph
        if (pair_on) for (int two = 0; two < 2; ++two) for (int hpb = 1; hpb <= 2; ++hpb) pair_graph(two, hpb);
        keep_init();
    }
    static int pf_segcap(int cols, int pf_min) { return std::max(1, std::min((int)PFS, cols / pf_min)); }
    // The graph of one chunk of n columns: clear the slots whose first chunk this is, then the chunk (bt.pf, bt.ptok).
    cudaGraphExec_t pf_graph(int n) {
        const auto it = pf_graphs.find(n); if (it != pf_graphs.end()) return it->second;
        bt.configure(n); bt.pf_segs = pf_segcap(n, pf_min);
        const cudaStream_t keep = bt.base.s; bt.base.s = cap;
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(cap, cudaStreamCaptureModeGlobal));
        k_pf_reset<<<n_delta * 32, 256, 0, cap>>>(tab_dev, bt.pf, bt.st, 32);
        bt.prefill_chunk();
        if (pair_on) bt.mtp_prefill();
        CK(cudaStreamEndCapture(cap, &g)); pdl_graph(g, bt.B); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
        bt.base.s = keep;
        return pf_graphs[n] = ge;
    }
    // One chunk with the next segment of the slots that have at least pf_min prompt tokens left before their last, the
    // longest-waiting first, as many as fit in the columns.
    bool launch_chunk() {
        if (pf_min <= 0) return false;
        int cand[256], nc = 0; bool busy = false;            // busy: another stream is past its prompt and waits for its next token
        for (int b = 0; b < Bmax; ++b) {
            const Slot &s = slots[b];
            if (!s.run || s.run->finished || s.run->job->cancelled) continue;
            if ((int)s.run->job->prompt.size() - 1 - s.fed < pf_min) { busy = true; continue; }
            cand[nc++] = b;
        }
        if (!nc) return false;
        std::sort(cand, cand + nc, [&](int x, int y) { return slots[x].run->t0 != slots[y].run->t0 ? slots[x].run->t0 < slots[y].run->t0 : x < y; });
        const int e = (int)(nchunks % PFR);
        CK(cudaEventSynchronize(pf_ev[e]));                  // the chunk that used this entry PFR chunks ago is done
        PfMail &m = *pf_mail[e];
        const bool quiet = slots[cand[0]].run->quiet;        // a reply read ahead is alone, and the next to come waits for one chunk of it at most
        const int widest = quiet ? std::min((int)AHEAD_COLS, pf_cols) : busy ? std::min((int)PF_BUSY, pf_cols) : pf_cols, cap = pf_segcap(widest, pf_min);
        int used = 0; m.tab.nseg = 0;
        for (int i = 0; i < nc && m.tab.nseg < cap; ++i) {
            Slot &s = slots[cand[i]]; const std::vector<int> &pr = s.run->job->prompt;
            const int left = (s.mark > s.fed ? s.mark : (int)pr.size() - 1) - s.fed, room = widest - used;
            // Whole blocks of PFB, and the rest after them if it is worth a chunk of its own (else it goes by steps):
            // exactly the positions that chunks of PFB columns would take. s.fed is a multiple of PFB here.
            const int tail = left % PFB, all = left - tail + (tail >= pf_min ? tail : 0);
            const int n = all <= room ? all : room / PFB * PFB;
            if (n <= 0) continue;
            m.tab.seg[m.tab.nseg++] = Pf{cand[i], s.pos, n, used, s.fed == 0, 0, 0, 0};
            for (int k = 0; k < n; ++k) { m.tok[used + k] = pr[s.fed + k]; m.mtok[used + k] = pr[s.fed + k + 1]; }   // + 1 is inside the prompt: a chunk never carries its last token
            used += n; s.fed += n; s.pos += n; s.chunked = true; chunk_tokens += n;
        }
        int cols = 16; while (cols < used) cols *= 2;
        for (int k = used; k < cols; ++k) m.tok[k] = m.mtok[k] = 0;
        // The segment count of the graph is its column count's cap; a wider graph than needed takes more segments.
        while (pf_segcap(cols, pf_min) < m.tab.nseg) cols *= 2;
        CK(cudaMemcpyAsync(bt.pf, &m.tab, sizeof(PfTab), cudaMemcpyHostToDevice, bt.base.s));
        CK(cudaMemcpyAsync(bt.ptok, m.tok, cols * sizeof(int), cudaMemcpyHostToDevice, bt.base.s));
        if (pair_on) CK(cudaMemcpyAsync(bt.mptok, m.mtok, cols * sizeof(int), cudaMemcpyHostToDevice, bt.base.s));
        CK(cudaGraphLaunch(pf_graph(cols), bt.base.s));
        CK(cudaEventRecord(pf_ev[e], bt.base.s));
        ++nchunks;
        for (int i = 0; i < m.tab.nseg; ++i) keep_here(m.tab.seg[i].slot);
        if (quiet) { CK(cudaStreamSynchronize(bt.base.s)); Slot &s = slots[cand[0]]; if (s.fed >= s.run->end) { ++nread; s.run.reset(); } }
        return true;
    }
    static int key(int n, int hpb, bool head, bool ctl, int par, bool samp) { return ((((n * 2 + hpb - 1) * 2 + head) * 2 + ctl) * 2 + samp) * MAXD + par; }
    // The graph of one step for the first n slots: [control up, clear new slots, apply control,] the step, [picks down].
    // samp: a slot of this step samples, so the head writes logits and the k_samp_* kernels pick (greedy slots: the same token as the fused pick).
    cudaGraphExec_t graph(int n, int hpb, bool head, bool ctl, int par, bool samp = false) {
        const int k = key(n, hpb, head, ctl, par, samp);
        const auto it = graphs.find(k); if (it != graphs.end()) return it->second;
        bt.configure(n < 8 ? 8 : n); bt.Ba = n; bt.attn_hpb = hpb;
        const cudaStream_t keep = bt.base.s; bt.base.s = cap;
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(cap, cudaStreamCaptureModeGlobal));
        if (ctl) {
            if (mapped) { Ctl *d; CK(cudaHostGetDevicePointer(&d, mail_ctl[par], 0)); k_mail_in<<<1, n, 0, cap>>>(d, ctl_dev); }
            else CK(cudaMemcpyAsync(ctl_dev, mail_ctl[par], n * sizeof(Ctl), cudaMemcpyHostToDevice, cap));
            k_slot_reset<<<n_delta * 32, 256, 0, cap>>>(tab_dev, ctl_dev, n, 32);
            k_slot_ctl<<<1, n, 0, cap>>>(ctl_dev, bt.tok, bt.st, bt.samp);
        }
        bt.sample = samp; bt.step(head); bt.sample = false;
        if (mapped) { int *d; CK(cudaHostGetDevicePointer(&d, mail_tok[par], 0)); k_mail_out<<<1, std::max(n, 32), 0, cap>>>(bt.tok, d, head ? n : 0, counter_dev); }
        else if (head) CK(cudaMemcpyAsync(mail_tok[par] + 16, bt.tok, n * sizeof(int), cudaMemcpyDeviceToHost, cap));
        CK(cudaStreamEndCapture(cap, &g)); pdl_graph(g, bt.B); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
        bt.base.s = keep;
        return graphs[k] = ge;
    }

    void post(const Run &r, std::string bytes, bool end) { pend.push_back(Outgoing{r.job->conn, r.job->gen, std::move(bytes), end}); }
    static void frame(std::string &o, const std::string &json) {                     // one server-sent event as an HTTP chunk
        char h[16]; snprintf(h, sizeof h, "%zx\r\n", json.size() + 8); o += h; o += "data: "; o += json; o += "\n\n\r\n";
    }
    std::string head_json(const Run &r) const {
        return "{\"id\":\"" + r.job->id + "\",\"object\":\"" + (r.job->chat ? (r.job->stream ? "chat.completion.chunk" : "chat.completion") : "text_completion")
               + "\",\"created\":" + std::to_string(r.job->created) + ",\"model\":\"" + MODEL + "\"";
    }
    std::string choice(const Run &r, const std::string &text, const char *finish, bool first) const {
        std::string o = ",\"choices\":[{\"index\":0,";
        if (!r.job->chat) { o += "\"text\":\""; jesc(text, o); o += "\""; }
        else if (r.job->stream) { o += first ? "\"delta\":{\"role\":\"assistant\",\"content\":\"" : "\"delta\":{\"content\":\""; jesc(text, o); o += "\"}"; }
        else { o += "\"message\":{\"role\":\"assistant\",\"content\":\""; jesc(text, o); o += "\"}"; }
        o += ",\"finish_reason\":"; if (finish) { o += "\""; o += finish; o += "\""; } else o += "null";
        return o + "}]";
    }
    std::string usage(const Run &r) const {
        const int p = (int)r.job->prompt.size();
        // The engine's own clock, so a page does not have to quote its own: time to the first token, the time the
        // rest took, and the rate over that stretch. Two clock reads a request, none a token, and the timing a
        // caller sees is then the engine's rather than the transport's.
        char t[160] = "";
        if (r.produced) {
            const double ttft = ms(r.t0, r.t1), rest = ms(r.t1, clk::now());
            snprintf(t, sizeof t, ",\"ttft_ms\":%.2f,\"decode_ms\":%.2f,\"tokens_per_second\":%.1f",
                     ttft, rest, r.produced > 1 && rest > 0 ? (r.produced - 1) * 1e3 / rest : 0.0);
        }
        return ",\"usage\":{\"prompt_tokens\":" + std::to_string(p) + ",\"completion_tokens\":" + std::to_string(r.produced) + ",\"total_tokens\":" + std::to_string(p + r.produced) +
            ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(r.reused) + "}" + t + "}";      // the prompt tokens not read again (Kept)
    }
    // The model's numbers are gone (lost_word): the client is told, and nothing that slot has kept is used again.
    void fail(Run &r) {
        r.finished = true; fprintf(stderr, "[serve] %s: no logit was a number after %d tokens\n", r.job->id.c_str(), r.produced);
        if (r.job->conn < 0) { printf("REQ %s: lost\n", r.job->id.c_str()); return; }
        const std::string body = "{\"error\":{\"message\":\"the model's output was not a number; the reply ends here\",\"type\":\"server_error\"}}";
        std::string o;
        if (r.job->stream) { frame(o, body); o += "0\r\n\r\n"; }
        else { char h[160]; snprintf(h, sizeof h, "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: keep-alive\r\n\r\n", body.size()); o = h; o += body; }
        post(r, std::move(o), true);
    }
    void finish(Run &r, std::string piece, const char *why) {
        r.finished = true;
        r.u8.push("", piece, true);
        if (r.job->conn < 0) {                               // scripted request: print the ids
            printf("REQ %s:", r.job->id.c_str()); for (int v : r.ids) printf(" %d", v); printf("\n");
            return;
        }
        if (r.job->chat && ahead && !pool.empty()) { r.said += piece; last_reply = ended; }
        std::string o;
        if (r.job->stream) {
            frame(o, head_json(r) + choice(r, piece, why, r.text.empty()) + "}");
            if (r.job->usage) frame(o, head_json(r) + ",\"choices\":[]" + usage(r) + "}");
            o += "e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n";
        } else {
            r.text += piece;
            const std::string body = head_json(r) + choice(r, r.text, why, true) + usage(r) + "}";
            char h[160]; snprintf(h, sizeof h, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: keep-alive\r\n\r\n", body.size());
            o = h; o += body;
        }
        post(r, std::move(o), true);
    }

    std::shared_ptr<Run> ended;                              // the request finish() is called for
    // The picks of one finished step.
    void process(StepRec &rec) {
        std::string tb, piece;
        for (int b = 0; b < rec.n; ++b) {
            std::shared_ptr<Run> rp; rp.swap(rec.emit[b]);
            if (!rp) continue;
            Run &r = *rp;
            if (r.finished) continue;
            if (r.job->cancelled) { r.finished = true; if (slots[r.slot].run == rp) slots[r.slot].run.reset(); continue; }
            const int t = rec.tok[b];
            if (!t && *lost) {
                *lost = 0; const std::vector<int> &p = r.job->prompt;
                for (Kept &o : pool) if (o.ids.size() <= p.size() && std::equal(o.ids.begin(), o.ids.end(), p.begin())) o.ids.clear();
                fail(r); if (slots[r.slot].run == rp) slots[r.slot].run.reset(); continue;
            }
            if (!r.produced) r.t1 = clk::now();                  // once a request, not once a token
            ++r.produced; ++ntok; r.ids.push_back(t);
            const bool eos = !r.job->ignore_eos && tok.is_eos(t);
            tb.clear(); piece.clear();
            if (!eos && !tok.is_special(t)) tok.bytes(t, tb);
            r.u8.push(tb, piece);
            const char *why = eos ? "stop" : r.closing && r.produced == r.scheduled ? "length" : nullptr;
            if (r.job->chat && !why) r.said += piece;
            if (why) { ended = rp; finish(r, piece, why); ended.reset(); if (slots[r.slot].run == rp) slots[r.slot].run.reset(); continue; }
            if (piece.empty() || r.job->conn < 0) continue;
            if (r.job->stream) { std::string o; frame(o, head_json(r) + choice(r, piece, nullptr, r.text.empty()) + "}"); post(r, std::move(o), false); r.text = "x"; }
            else r.text += piece;
        }
        if (!pend.empty()) {
            { std::lock_guard<std::mutex> g(sh.mx); for (Outgoing &o : pend) sh.out.push_back(std::move(o)); }
            pend.clear(); sh.wake();
        }
    }

    // Launches one step for the occupied slots. Returns false if there is nothing to run.
    bool launch() {
        const bool quiet = slots[0].run && slots[0].run->quiet; bool hold = quiet && !waiting.empty() && awaited(*slots[0].run);
        if (quiet && !waiting.empty() && !hold) slots[0].run.reset();
        for (int b = 0; b < Bmax && !waiting.empty() && !hold; ++b) {
            if (slots[b].run) continue;
            std::shared_ptr<Job> j = waiting.front(); waiting.pop_front();
            if (j->cancelled) { --b; continue; }
            auto r = std::make_shared<Run>(); r->job = j; r->slot = b; r->t0 = clk::now();
            seat(b, r);
        }
        int hi = -1; bool work = false;
        for (int b = 0; b < Bmax; ++b) {
            Slot &s = slots[b];
            if (s.run && (s.run->finished || s.run->job->cancelled)) s.run.reset();
        }
        const bool chunk = launch_chunk();
        auto ingesting = [&](const Slot &s) { return pf_min > 0 && (int)s.run->job->prompt.size() - 1 - s.fed >= pf_min; };
        for (int b = 0; b < Bmax; ++b) {
            const Slot &s = slots[b];
            if (s.run) { hi = b; if (!ingesting(s)) work = true; }
        }
        if (!work) return chunk;                             // nothing for a step: only chunks (or nothing at all)
        int n = Bmax; for (int v : sizes) if (v > hi) { n = v; break; }
        const int par = (int)(nsteps % DEPTH);
        StepRec &rec = ring[nsteps % (MAXD + 2)];
        rec.n = n; rec.head = false; rec.tok = mail_tok[par] + 16; rec.seq = mail_tok[par]; rec.want = (int)nsteps + 1;
        Ctl *ctl = mail_ctl[par];
        bool need = false, samp = false; int maxpos = 0;
        for (int b = 0; b < n; ++b) {
            Slot &s = slots[b]; rec.emit[b].reset();
            Ctl c{-1, 0, {}};
            if (!s.run || ingesting(s)) c = Ctl{0, 2, {}};
            else {
                Run &r = *s.run; const int np = (int)r.job->prompt.size();
                bool emit = true;
                if (s.fed < np) {
                    c.force = r.job->prompt[s.fed];
                    if (s.fed == 0) { c.flags = 1; c.sp = r.job->sp; } else if (s.chunked) { c.flags = 4; c.sp = r.job->sp; s.chunked = false; }
                    emit = ++s.fed == np;
                }
                maxpos = std::max(maxpos, s.pos); ++s.pos;
                if (emit) { ++r.scheduled; rec.emit[b] = s.run; rec.head = true; if (r.job->sp.temp > 0.0f) samp = true; }
                if (r.scheduled == r.job->max_tokens || s.pos == ctx) { r.closing = true; s.run.reset(); }   // free from the next step
            }
            // The control part is needed for a forced token, a new sequence, or a hold flag that changes.
            if (c.force >= 0 ? !(c.flags == 2 && last_ctl[b].flags == 2) : c.flags != (last_ctl[b].flags & 2)) need = true;
            ctl[b] = c; last_ctl[b].flags = c.flags & 2;
        }
        const int hpb = maxpos >= bt.base.attn_switch ? 2 : 1;
        CK(cudaGraphLaunch(graph(n, hpb, rec.head, need, par, samp), bt.base.s));
        if (!mapped) CK(cudaEventRecord(rec.ev, bt.base.s));
        inflight.push_back(&rec); ++nsteps;
        return true;
    }

    void run() {
        auto last = clk::now(), busy0 = last; long long tok0 = 0, steps0 = 0, btok0 = 0, bsteps0 = 0;
        for (;;) {
            {   std::lock_guard<std::mutex> g(sh.mx);
                while (!sh.jobs.empty()) { waiting.push_back(std::move(sh.jobs.front())); sh.jobs.pop_front(); } }
            while (!script.empty() && script.front().step <= nsteps + pass_steps) { waiting.push_back(script.front().job); script.pop_front(); }
            bool hold = false;                               // a lone greedy request past its prompt: no more steps, passes once the last step is in
            if (pair_want()) { if (!inflight.empty()) hold = true; else if (pair_run()) continue; }
            if (!hold && (int)inflight.size() < DEPTH && launch()) continue;
            if (!inflight.empty()) {
                StepRec *r = inflight.front(); inflight.pop_front();
                if (mapped) {                                // the step is done when its number is in the mailbox
                    for (long long spins = 0; *r->seq != r->want; ++spins) {
                        _mm_pause();
                        if ((spins & 0xfffff) == 0xfffff) CK(cudaStreamQuery(bt.base.s) == cudaErrorNotReady ? cudaSuccess : cudaGetLastError());
                    }
                } else CK(cudaEventSynchronize(r->ev));
                process(*r);
                if (++done == 32) t_warm = clk::now();
                if (!scripted && ms(last, clk::now()) > 5000) {
                    const double dt = ms(last, clk::now()) / 1e3;
                    fprintf(stderr, "[serve] %.0f tok/s, %.0f steps/s, %d streams in the last step\n", (ntok - tok0) / dt, (nsteps - steps0) / dt, r->n);
                    last = clk::now(); tok0 = ntok; steps0 = nsteps;
                }
                continue;
            }
            if (scripted) {
                if (script.empty()) return;
                waiting.push_back(script.front().job); script.pop_front();        // nothing running: the next one starts now
                continue;
            }
            if (!scripted && nchunks && ntok > btok0) { fprintf(stderr, "[serve] %lld prompt tokens went in as %lld chunks so far\n", chunk_tokens, nchunks); }
            if (ntok > btok0) {                              // going idle: what the busy period did, as the engine saw it
                const double dt = ms(busy0, clk::now()) / 1e3;
                fprintf(stderr, "[serve] busy %.3f s: %lld steps, %lld tokens, %.0f tok/s, %.0f us/step\n", dt, nsteps + pass_steps - bsteps0, ntok - btok0, (ntok - btok0) / dt, dt * 1e6 / (nsteps + pass_steps - bsteps0));
                if (npass) fprintf(stderr, "[serve] passes so far: %lld, %lld with a draft, %lld drafts held\n", npass, npair, nheld);
                if (nresumed) fprintf(stderr, "[serve] %lld requests went on from a kept conversation, %lld prompt tokens not read again, %lld replies read ahead\n", nresumed, nspared, nread);
                btok0 = ntok;
            }
            std::unique_lock<std::mutex> g(sh.mx);
            if (last_reply && sh.jobs.empty() && !sh.cv.wait_for(g, std::chrono::duration<double, std::milli>(ahead_ms), [&] { return !sh.jobs.empty(); })) { g.unlock(); last = busy0 = clk::now(); tok0 = btok0 = ntok; steps0 = nsteps; bsteps0 = nsteps + pass_steps; read_ahead(); continue; }
            sh.cv.wait(g, [&] { return !sh.jobs.empty(); });
            last = busy0 = clk::now(); tok0 = btok0 = ntok; steps0 = nsteps; bsteps0 = nsteps + pass_steps;
        }
    }
};

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: serve <weights dir> <slots> [port | --script <file>]\n"); return 2; }
    // The server's context is 4,096 and the plain engine's is 1,024, and the difference is deliberate. A reasoning
    // model spends most of an answer inside its thinking block: asked "In one sentence, what is a CUDA graph?" this
    // 2B spent all 1,005 tokens a 1,024-token context leaves and produced no answer at all - finish_reason length,
    // nothing after the block, which never closed. So a chat server on 1,024 cannot answer a one-sentence question,
    // and the person running it has no way to see why. 4,096 costs 0.33 GB more at eight slots, measured by the
    // engine against its own free-memory reading: 1.53 GB against 1.86 (2B). A benchmark should pin ENGINE_CTX
    // itself rather than inherit either default,
    // which bench/serve-bench.ps1 does; the README's figures are at 1,024.
    // 4,096 makes an answer possible, not certain, and the difference is measured rather than assumed: the
    // interface session saw that question answered in 1,699 tokens, 1,521 of them thinking, while two runs here
    // spent 2,400 and 3,800 tokens at 4,096 and still closed nothing - 35 lines of reasoning, 34 of them distinct,
    // so not a repetition either. enable_thinking:false answers the same question in 31 tokens, finish_reason stop.
    // So the larger context removes a hard floor and leaves a model property behind it, and a larger context makes
    // that property dearer rather than rarer. ui/ENGINE-REQUESTS.md carries the case for a repetition penalty, which
    // is a hot-path cost to measure rather than a feature to assume.
    const int slots = atoi(argv[2]), ctx = envi("ENGINE_CTX", 4096);
    static Server sv;
    if (!sv.tok.load((std::string(argv[1]) + "/tok.bin").c_str())) { fprintf(stderr, "cannot load %s/tok.bin (run tools/make_tok.py)\n", argv[1]); return 1; }
    const auto t0 = clk::now();
    sv.init(argv[1], slots, ctx);
    fprintf(stderr, "[serve] ready in %.1f s: %d slots, context %d, %zu graphs%s\n", ms(t0, clk::now()) / 1e3, slots, ctx, sv.graphs.size(), sv.bt.qmode ? ", own weight format" : "");
    if (argc > 4 && !strcmp(argv[3], "--script")) {
        // Lines: <first step at which the request may start> <max tokens> [t=.. p=.. k=.. s=..] <prompt id> ...   (greedy without t=)
        FILE *f = fopen(argv[4], "r"); if (!f) { fprintf(stderr, "cannot open %s\n", argv[4]); return 1; }
        char line[65536]; int n = 0;
        while (fgets(line, sizeof line, f)) {
            char *p = line; const int step = (int)strtol(p, &p, 10), mt = (int)strtol(p, &p, 10);
            auto j = std::make_shared<Job>(); j->max_tokens = mt; j->ignore_eos = true; j->id = std::to_string(n++); j->sp = Samp{0.0f, 1.0f, 0, (unsigned)n};
            for (;;) {                                       // optional t=<temperature> p=<top_p> k=<top_k> s=<seed>
                while (*p == ' ') ++p;
                if (!*p || p[1] != '=') break;
                const char w = *p; const double v = strtod(p + 2, &p);
                if (w == 't') j->sp.temp = (float)v; else if (w == 'p') j->sp.top_p = (float)v; else if (w == 'k') j->sp.top_k = (int)v; else if (w == 's') j->sp.seed = (unsigned)v;
            }
            for (;;) { char *q; const long v = strtol(p, &q, 10); if (q == p) break; j->prompt.push_back((int)v); p = q; }
            if (!j->prompt.empty()) sv.script.push_back(Scripted{step, j});
        }
        fclose(f);
        sv.scripted = true; const auto a = clk::now(); sv.run();
        fprintf(stderr, "[serve] script done: %lld steps, %lld tokens, %.1f us/step", sv.nsteps, sv.ntok, ms(a, clk::now()) * 1e3 / sv.nsteps);
        if (sv.npass) fprintf(stderr, ", and %lld passes (%lld with a draft, %lld drafts held), %.1f ms in all", sv.npass, sv.npair, sv.nheld, ms(a, clk::now()));
        if (sv.done > 64) fprintf(stderr, ", %.1f us/step after the first 32", ms(sv.t_warm, clk::now()) * 1e3 / (sv.done - 32));
        fprintf(stderr, "\n");
        return 0;
    }
    const int port = argc > 3 ? atoi(argv[3]) : 8212;
    if (port == 1234 || port < 1 || port > 65535) { fprintf(stderr, "refusing port %d\n", port); return 2; }
    static Net net(sv.sh, sv.tok, ctx); net.vocab = V;
    {   // The interface that ships with the engine, if it is beside the executable or one directory up (the build
        // puts serve.exe in engine/, so ../ui is the usual one). Read once, held as strings, answered by the network
        // thread: the engine thread does no work for it, and no request ever names a file.
        auto slurp = [](const std::string &f) { std::string o; if (FILE *h = fopen(f.c_str(), "rb")) {
            char b[65536]; size_t n; while ((n = fread(b, 1, sizeof b, h))) o.append(b, n); fclose(h); } return o; };
        for (const char *d : {"ui/", "../ui/", "engine/../ui/"}) {
            const std::string p = d;
            std::string h = slurp(p + "index.html");
            if (h.empty()) continue;
            net.ui_html = h; net.ui_css = slurp(p + "app.css"); net.ui_js = slurp(p + "app.js");
            fprintf(stderr, "[serve] interface from %s (%.0f kB)\n", d, (net.ui_html.size() + net.ui_css.size() + net.ui_js.size()) / 1e3);
            break;
        }
        cudaDeviceProp pr; int dev = 0; CK(cudaGetDevice(&dev)); CK(cudaGetDeviceProperties(&pr, dev));
        char b[640];
        snprintf(b, sizeof b, "{\"model\":\"%s\",\"format\":\"%s\",\"hidden\":%d,\"layers\":%d,\"vocab\":%d,\"context\":%d,"
                 "\"slots\":%d,\"device\":\"%s\",\"multiprocessors\":%d,\"memory_gb\":%.1f}",
                 MODEL, sv.bt.qmode ? (getenv("V2_Q") ? getenv("V2_Q") : "own format") : "4-bit", H, LAYERS, V, ctx,
                 slots, pr.name, pr.multiProcessorCount, pr.totalGlobalMem / 1073741824.0);
        net.info = b;
    }
    if (!net.open(port)) { fprintf(stderr, "cannot listen on 127.0.0.1:%d (error %d)\n", port, WSAGetLastError()); return 1; }
    fprintf(stderr, "[serve] listening on http://127.0.0.1:%d/ (the interface) and /v1 (the API)\n", port);
    std::thread([] { net.run(); }).detach();
    sv.run();
    return 0;
}
