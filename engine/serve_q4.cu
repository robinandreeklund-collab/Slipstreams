// Slipstream server for Qwen4: engine q4 behind an OpenAI-compatible HTTP interface, with requests that come and go.
//
//   serve-q4.exe <packed dir> <tag> <slots> [port]              POST /v1/completions, /v1/chat/completions; GET /health, /v1/models
//   serve-q4.exe <packed dir> <tag> <slots> --script <file>     scheduler check without a network
//
// Scheduler. The engine is loaded with <slots> streams; a request takes the lowest free slot. Every step runs the first
// n slots, n being the smallest prepared stream count that covers the occupied ones, as one captured graph per n.
// Control goes up in a pinned mailbox that the device addresses directly: per slot a forced token (the prompt, one
// token per step) or -1 (the slot feeds itself its own pick on the device), a new-sequence flag and a hold flag for
// empty slots. The picks come back in a second mailbox with a step number, and the host sees the number change, so a
// step is one graph of kernels and no other call. A step in which no slot's control differs from what the device
// already has takes a graph without the control part. One step is in flight at a time: an end-of-sequence token is
// seen before the next step is launched.
//
// Prompts go in beside the decoding (q4.cu, chunks): while a request has prompt tokens left, a launch carries one column
// per decoding slot and, next to them, up to ENGINE_CHUNK consecutive prompt positions (default 128; 0 = one prompt
// token per step, as before) of the requests that are starting. The head runs on the decoding columns only. Such a
// launch gets its tokens and positions from the host; when no prompt is left the plain step graphs take over.
//
// ENGINE_CTX is the room of a slot in tokens. ENGINE_LONG=<tokens> gives slot 0 that much instead, for one long conversation
// beside the short ones; a request that does not fit in the others waits for it.
//
// Chat requests are encoded by the model's own protocol (chat_q4.h); the reply is split into reasoning_content,
// content and tool_calls. Decoding is greedy unless the request has a
// temperature above 0; then it is drawn with temperature, top_p, top_k and seed, with the drafter as without it.
// Threads: the main thread owns the GPU and the slots, one network thread owns all sockets (net.h). ENGINE_TOKTHREADS of them
// (half the processors, at most 8; 1: the network thread alone) turn a long text into ids; they sleep between texts (tok.h).
#define Q4_NO_MAIN
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
#include "q4.cu"
#include "tok.h"
#include "json.h"
#include "chat_q4.h"
#include "net.h"
#include "copy_draft.cuh"
#include <immintrin.h>
#include <thread>
#include <array>

// ---------------------------------------------------------------- slot control on the device
struct C4 { int force, flags; };                             // flags: 1 = new sequence, 2 = held (empty slot)
__global__ void k4s_mail_in(const C4 *mail, C4 *c) { PDL_WAIT(); c[threadIdx.x] = mail[threadIdx.x]; }
// A new or a held slot starts at position 0 (a held one keeps running there, so it never leaves its buffers).
__global__ void k4s_apply(const C4 *c, int *ctl, int *hold, int *posd, int *hist) { PDL_WAIT();
    const int b = threadIdx.x; const C4 x = c[b];
    ctl[b] = x.force; hold[b] = x.flags >> 1 & 1;
    if (x.flags & 3) { posd[b] = 0; hist[2 * b] = q4::tEOS; hist[2 * b + 1] = q4::tEOS; }
}
// Clears the state a new sequence must not inherit: per DeltaNet layer the conv history and the state, and the conv
// history of the n-gram gate. The attention caches need nothing: they are read only below the slot's position.
struct Reset4 { float *p[2]; uint32_t words[2]; };
__global__ void k4s_reset(const Reset4 *tab, const C4 *c, int B, int parts) { PDL_WAIT();
    const Reset4 t = tab[blockIdx.x / parts]; const int part = blockIdx.x % parts;
    for (int b = 0; b < B; ++b) {
        if (!(c[b].flags & 1)) continue;
        for (int k = 0; k < 2; ++k) {
            const uint32_t w = t.words[k], lo = (uint32_t)((uint64_t)w * part / parts), hi = (uint32_t)((uint64_t)w * (part + 1) / parts);
            float *p = t.p[k] + (size_t)b * w;
            for (uint32_t i = lo + threadIdx.x; i < hi; i += blockDim.x) p[i] = 0.0f;
        }
    }
}
__global__ void k4s_mail_out(const int *pick, int *mail, int n, int *counter) { PDL_WAIT();
    if ((int)threadIdx.x < n) mail[16 + threadIdx.x] = pick[threadIdx.x];
    __syncthreads();
    if (threadIdx.x == 0) { const int c = *counter + 1; *counter = c; mail[0] = c; }
}

// ---------------------------------------------------------------- engine thread
// THE COPY BESIDE THE DRAFTER. Where the last MIN or more tokens stood earlier in the conversation, what followed them there
// is a second block of guesses: a tool's name and arguments, a quotation, code that repeats itself. It is taken in place
// of the drafter's block once it has shown its worth in this very reply: after each round both blocks are judged on the
// tokens that came, and score is what the copy would have saved over the drafter in ms, halved about every three rounds.
// Never wider than a block, so the rest of the round is queued behind the launch as ever; the text is the same either
// way. ENGINE_COPY: the shortest match (8, the least; 0: off).
static int copy_wide() { const char *v = getenv("ENGINE_COPYWIDE"); return v ? std::min(atoi(v), 16) : 16; }   // Server4::copywide
struct Run4 {                                                // a request in a slot
    std::shared_ptr<Job> job; int slot = 0, produced = 0, scheduled = 0, reused = 0; bool closing = false, finished = false, first = true;
    ChatQ4::CallStream call; bool in_call = false, thought = false; std::string times; int ncall = 0, nwhole = 0;   // times: ENGINE_STAMPS; streamed calls: the one being written, how many began and how many were whole
    int cut = -1;                                            // the token at which its reasoning is closed if it still goes on (Server4::answer_at)
    int phase = 1; bool started[2] = {false, false};         // phase: 0 reasoning, 1 content, 2 inside tool calls (held back until the end)
    bool quiet = false; int end = 0; std::vector<ChatQ4::Call> called;   // quiet: no request, a reply read ahead up to position end (Server4::read_ahead)
    Utf8Stream u8; std::string acc[2]; std::vector<int> ids; clk::time_point t0, t1; CopyDraft copy; float copy_score = 0;   // t1: the first token
    long long seq = 0;                                       // ENGINE_DRAFTLOG: the request's number in the log
};
struct Keep4;
struct Slot4 { std::shared_ptr<Run4> run; const Keep4 *from = nullptr; int fed = 0, pos = 0, p1 = 0, p2 = 0; bool stepwise = false, resumed = false; int mark = 0; int lane = -1, held = 0, prop = -1, force = -1; };   // p1, p2: the last two tokens fed; mark: where its state is kept
// from: the kept state it was resumed from.
// lane: its place in the drafter and the log of guesses (-1: it does not draft); held: how many columns of its last
// launch held and wait in that log; prop: where the next block proposed for it stands in the drafter's last batch; force: the device's pick
// was set aside for this token, which the next launch has to be given.
// A CONVERSATION IS READ ONCE. The next turn's prompt is this one's, up to where the reply began, and then new text.
// The attention's keys and values are kept per slot and position and are still there when a reply has ended; only the
// recurrent state has moved on. So the state is copied aside where the prompt's last message begins its reply (ids: the
// tokens it has read), and a request that starts with those tokens gets the slot, the state, and reads on from there.
// A held slot runs at position 0 and writes its keys there, so that row is kept too. The position is a multiple of the
// attention's group of keys, which keeps the groups whole. ENGINE_KEEP: how many slots keep one (8; 0: off).
struct Keep4 { std::vector<int> ids; bool ok = false, draft = false; char *state = nullptr, *dr = nullptr; long long used = 0; };
// THE REPLY IS READ AHEAD. The next turn's prompt is this one's, the reply as the history writes it (its reasoning left
// out or sent back, the text encoded afresh: not the tokens that were generated), and the user's new message. Once the
// engine has had nothing to do for ENGINE_AHEAD_MS (10) after a chat reply of ENGINE_AHEADMIN (400) tokens or more, it reads that reply in the slot it was
// written in, in launches of at most AHEADW columns, and keeps the state after it in a copy of its own (ax, of slot
// axb). A request that begins with those tokens goes on from there; one that does not (the answer is asked for again,
// an earlier message was edited) finds the slot's own copy as before. A request that comes meanwhile waits for one
// launch at most, and the rest is dropped - unless it is that next turn, which has to read the rest anyway. ENGINE_AHEAD=0: off.
struct Scripted4 { int step; std::shared_ptr<Job> job; };

struct Server4 {
    q4::Engine4 e; Tok tok; Shared sh; int Bmax = 0, ctx = 0;
    std::vector<int> sizes; std::map<int, cudaGraphExec_t> graphs;
    C4 *ctl_dev = nullptr, *mail_ctl = nullptr; int *mail_tok = nullptr, *counter_dev = nullptr; Reset4 *tab_dev = nullptr; int n_reset = 0;
    // ONE STEP AHEAD. While every slot decodes from its own pick, the graph of the next step is queued behind the step
    // in flight, and its n-gram stage (layer 1) waits for the host to write that step's rows and then the step's number
    // at *gate_host. The host's turn between steps - seeing the picks, the text, the rows, a launch of a graph of a
    // thousand kernels - ran while the card waited; now it runs under the next step's first layer. A queued step is
    // always released, with rows (a slot that ended meanwhile computes one step nobody reads, and is held or reset by
    // the next launch with control, as any slot that ends). ENGINE_PIPE=0: off.
    int *gate_host = nullptr, *gate_dev = nullptr; bool ahead = false; int ahead_n = 0; long long nahead = 0;
    bool pipe = !getenv("ENGINE_PIPE") || atoi(getenv("ENGINE_PIPE"));
    // A drafted launch is queued before its n-gram rows are written (11 us of the host's turn between rounds, the card
    // idle): its rows stage (layer 1) waits for *cgate_host to pass the count of drafted launches. ENGINE_CGATE=0: off.
    int *cgate_host = nullptr, *cgate_dev = nullptr, *cctr_dev = nullptr; long long nchunk = 0;
    bool cgate_on = !getenv("ENGINE_CGATE") || atoi(getenv("ENGINE_CGATE"));
    // ENGINE_PREFILL2 (on; =0 turns it off): a prompt's next launch is written while the one before it runs. Each launch of 4,096 columns
    // waited 3.6 ms for the host to write its columns and fetch its rows behind the synchronization (solo_round), the card
    // idle. The engine has two sets of those lists (chunk_second); a launch reads one while the next is written into the
    // other. The graphs of prompt launches keep their graph, so that the nodes that read the lists (k4_cin, k4_ple_mail)
    // can be pointed at the set a launch is to read (bind) - the same kernels on the same bits, from another address.
    bool pre2 = !getenv("ENGINE_PREFILL2") || atoi(getenv("ENGINE_PREFILL2"));
    struct Bound { cudaGraph_t g = nullptr; std::vector<cudaGraphNode_t> nodes; std::vector<cudaKernelNodeParams> p; std::vector<std::array<uint64_t, 8>> a; int set = 0; };
    std::map<cudaGraphExec_t, Bound> bound;
    struct Pre { int b = -1, fed = 0, pos = 0, n = 0, T = 0, set = 0, lane = -1, h1 = 0, h2 = 0; bool ab = false, last = false; const Run4 *run = nullptr; } pre;   // the next launch, written already
    long long npre = 0, nprew = 0, npredrop = 0;   // launches that read a set written ahead; sets written ahead; and dropped
    void pre_drop(const char *why) { ++npredrop; if (stamps) fprintf(stderr, "[serve] ENGINE_PREFILL2: a set written ahead is not used (%s); %lld written, %lld used, %lld not\n", why, nprew, npre, npredrop); }
    // The nodes of a prompt launch's graph that read the host's lists, with their arguments as captured (set 0).
    void bind_find(cudaGraph_t g, cudaGraphExec_t ge) {
        size_t n = 0; CK(cudaGraphGetNodes(g, nullptr, &n)); std::vector<cudaGraphNode_t> v(n); CK(cudaGraphGetNodes(g, v.data(), &n));
        static const int cin_b[8] = {8, 8, 8, 8, 8, 8, 4, 4}, mail_b[8] = {8, 4, 8, 8, 8, 8, 8, 0};   // the bytes of each argument
        Bound b; b.g = g; int ncin = 0;
        for (cudaGraphNode_t x : v) {
            cudaGraphNodeType t; CK(cudaGraphNodeGetType(x, &t)); if (t != cudaGraphNodeTypeKernel) continue;
            cudaKernelNodeParams p; CK(cudaGraphKernelNodeGetParams(x, &p));
            const bool cin = p.func == (void *)q4::k4_cin, ml = p.func == (void *)q4::k4_ple_mail; if (!cin && !ml) continue;
            std::array<uint64_t, 8> a{}; for (int j = 0; j < 8; ++j) if (const int z = (cin ? cin_b : mail_b)[j]) memcpy(&a[j], p.kernelParams[j], z);
            ncin += cin; b.nodes.push_back(x); b.p.push_back(p); b.a.push_back(a);
        }
        if (ncin != 1) { fprintf(stderr, "[serve] ENGINE_PREFILL2: a prompt launch's graph has %d k4_cin nodes, not 1\n", ncin); exit(1); }
        bound[ge] = std::move(b);
    }
    // Graph ge reads set k of the host's lists from its next launch on (one already queued reads what it read).
    void bind(cudaGraphExec_t ge, int k) {
        Bound &b = bound.at(ge); if (b.set == k) return;
        const q4::Engine4::HostSet &h0 = e.hset[0], &h = e.hset[k];
        for (size_t i = 0; i < b.nodes.size(); ++i) {
            cudaKernelNodeParams p = b.p[i]; std::array<uint64_t, 8> a = b.a[i]; void *args[8];
            const auto move = [&](int j, const void *from, const void *to) {   // a pointer into set 0's list to the same place in set k's
                const char *v; memcpy(&v, &a[j], 8); if (v) v = (const char *)to + (v - (const char *)from); memcpy(&a[j], &v, 8); };
            if (p.func == (void *)q4::k4_cin) { move(0, h0.col_d, h.col_d); move(1, h0.seg_d, h.seg_d); move(2, h0.pend_d, h.pend_d); }
            else move(0, h0.mail_d, h.mail_d);
            for (int j = 0; j < 8; ++j) args[j] = &a[j];
            p.kernelParams = args; p.extra = nullptr; CK(cudaGraphExecKernelNodeSetParams(ge, b.nodes[i], &p));
        }
        b.set = k;
    }
    std::vector<C4> dev;                                     // what the device has per slot: the forced token and the hold flag
    std::vector<Slot4> slots; std::deque<std::shared_ptr<Job>> waiting; std::vector<std::shared_ptr<Run4>> emit;
    int TC = -1, CO = -1, CC = -1, END = -1;
    long long nsteps = 0, ntok = 0, ncalls = 0; int cur_n = 0;
    std::deque<Scripted4> script; bool scripted = false;
    std::vector<Outgoing> pend;
    int CH = 0, WIDE = 0; std::vector<int> hsizes, isizes; std::map<int, cudaGraphExec_t> mgraphs; C4 *rst_dev = nullptr; long long nmixed = 0, nprompt = 0;
    // One stream with the drafter (ENGINE_DRAFTER=<packed drafter>): while a single request has the engine to itself
    // its launches are blocks the drafter proposed, verified exactly; see solo_round.
    q4::Drafter dr; bool drafting = false; int DW = 8, solo = -1; std::vector<int> swid; std::map<int, cudaGraphExec_t> sgraphs;
    // Or the model's own MTP head (ENGINE_MTP=K, q4_mtp.cuh; the side file q-<ENGINE_MTP_TAG or "mtp">.bin of the packed folder):
    // one request alone drafts K chained guesses a round, launches of up to K + 1 columns; see mtp_round.
    q4::Mtp mt; bool mtping = false, mt_have = false; int MK = 0, MW = 0;   // MW: the widest MTP launch, K + 1 columns
    // BOTH AT ONCE. With the drafter, the head is loaded beside it (K = 4 unless ENGINE_MTP says otherwise) when its side
    // files are in the packed folder, and a request with a non-empty "tools" array that has the engine to itself drafts
    // with the head; every other request, and that one once a second stream comes, goes as without it. ENGINE_TOOLMTP=0:
    // the head is not loaded beside the drafter, which is the server without it. Without the drafter ENGINE_MTP=K drafts
    // every request alone with the head, as before. smtp: the request that runs alone drafts with the head.
    // ENGINE_TOOLDRAFT=<packed drafter dir>: a second set of the drafter's weights, trained on tool calls (Drafter::wear), drafts for
    // requests with tools in place of the head, which is then not loaded; several together get the set that most of them want.
    // Not given: <the drafter's folder>-tools when it is there. Empty: none, and the head as before.
    std::string tooldir;
    void find_tooldir() {
        const char *v = getenv("ENGINE_TOOLDRAFT"), *d = getenv("ENGINE_DRAFTER"); if (!d || !*d || (v && !*v)) return;
        const std::string t = v ? std::string(v) : std::string(d) + "-tools"; bool all = true;
        for (const char *f : {"/q-t4.bin", "/q-t4.txt", "/d-dense.bin", "/d-dense.txt"}) if (FILE *h = fopen((t + f).c_str(), "rb")) fclose(h); else all = false;
        if (all) tooldir = t; else if (v) fprintf(stderr, "[serve] ENGINE_TOOLDRAFT: no packed drafter in %s\n", v);
    }
    bool toolmtp = !getenv("ENGINE_TOOLMTP") || atoi(getenv("ENGINE_TOOLMTP")), mtp_all = false, smtp = false;
    static bool has_tools(const Job &j) { return j.tools.t == JVal::Arr && !j.tools.a.empty(); }
#ifdef SLIPSTREAM_VISION
    bool visual_active[q4::visual_slots] = {};
    bool vision_slots() const { return Bmax <= q4::visual_slots; }
#else
    bool vision_slots() const { return false; }
#endif
    bool wants_mtp(const Job &j) const { return j.images.empty() && mtping && (mtp_all || has_tools(j)); }
    // Several requests that draft together (ENGINE_LANES of them, 0: only one alone does); see lane_round.
    int NLANE = getenv("ENGINE_LANES") ? std::min(std::max(atoi(getenv("ENGINE_LANES")), 0), (int)q4::dNL) : q4::dNL, LC = 0; std::vector<int> lcols[3], lheads[3], lwide, lfew; std::map<int, cudaGraphExec_t> lgraphs;
    float lthr = getenv("ENGINE_LTHR") ? (float)atof(getenv("ENGINE_LTHR")) : 0.5f, lthrw = getenv("ENGINE_LTHR") ? lthr : 0.4f; const bool lwideon = !getenv("ENGINE_LWIDE") || atoi(getenv("ENGINE_LWIDE")); long long nlane = 0;
    long long nsolo = 0, sguess = 0, sconf = 0, sblocks = 0;
    bool firstq = !getenv("ENGINE_FIRST") || atoi(getenv("ENGINE_FIRST")); cudaEvent_t fdone = nullptr; bool loose = false;   // loose: the drafter's work behind a first token has not been waited for
    bool giveup = false, tailed = false; int wfail = 0, wrounds = 0; double wtok = 0, wms = 0, stepms = getenv("ENGINE_STEPMS") ? atof(getenv("ENGINE_STEPMS")) : 4.3; long long ngiveup = 0;
    float dthr = getenv("ENGINE_DTHR") ? (float)atof(getenv("ENGINE_DTHR")) : 0.3f;   // 0.3 against 0.2, four runs of five texts each: story 516 -> 527, explain 691 -> 701, table 647 -> 661, code 974 -> 980, quicksort 1,131 -> 1,125 tok/s
    int copymin = getenv("ENGINE_COPY") ? atoi(getenv("ENGINE_COPY")) : CopyDraft::DEFAULT_MIN; float copyneed = getenv("ENGINE_COPYNEED") ? (float)atof(getenv("ENGINE_COPYNEED")) : 0.25f; int copysure = getenv("ENGINE_COPYSURE") ? atoi(getenv("ENGINE_COPYSURE")) : 16;   // CopyDraft
    // ENGINE_COPYWIDE: a copy whose match is ENGINE_COPYWLEN tokens or longer may be that many columns wide (16, and at most that), wider than
    // the drafter's block; 0: never wider than the block. Past eight columns a launch takes the wide kernels: 1.2 ms more at nine.
    int copywide = copy_wide(), copywlen = getenv("ENGINE_COPYWLEN") ? atoi(getenv("ENGINE_COPYWLEN")) : 16;
    long long nwide = 0, wideg = 0, widec = 0, nlogcap = 0;
    // DeltaNet's log holds GLOG = 32 positions from where its state stands (gdn_base_after). After a drafted launch that can be 15 and
    // the whole width behind the next one's first column: at 8 columns that ends at 30, at 16 it would run over entries the same launch
    // reads. So a wide copy ends where the log does, and where a block of the usual width behind it still fits (its kernels take two groups). gbase: where the state stands after this slot's last drafted round, gnext: the position that followed it.
    int gslot = -1, gbase = 0, gnext = -1;
    long long ncopy = 0, copyg = 0, copyc = 0, copyless = 0;   // rounds that took the copy, its guesses, those that held, rounds where the drafter's block was seen to hold further
    FILE *idlog = getenv("ENGINE_IDLOG") ? fopen(getenv("ENGINE_IDLOG"), "a") : nullptr;
    // ENGINE_DRAFTLOG: what the drafter guessed and what came of it, a line a round of the request that runs alone
    // (solo_round), space-separated. Nothing of it is reckoned unless the variable is set.
    //   R <seq> <id> <prompt tokens> <reused>    a request begins (reused: prompt tokens whose state was kept)
    //   F <seq> <pos> <token>                    the reply's first token, the pick of the prompt's last launch; it sits at pos
    //   D <seq> <pos> <src> <ng> <k> <e> <miss> <rank> <hot> <ng guesses> <nd> <nd drafter guesses> <nd shares>
    //       a launch: pos is where its first column (the settled token) sits, the tokens it gives sit at pos+1..pos+e.
    //       src: c the copy's block, d the drafter's, p none proposed (giving up, no room, the quick first round).
    //       ng: guesses in the launch (the block that was used), k: how many held, e: tokens it gave (k + 1, fewer
    //       when the reply ended or a sampled token was not the pick). miss, rank, hot: when k < ng, the target's
    //       pick where the guess failed (e.hpick[k]), its rank among the drafter's dTOPK candidates at that place of
    //       its block (-1: not among them) and 1 if its set of sixteen rows was in the drafter's head (D_HOT and the
    //       context's sets) when the block was proposed, else 0; -1 -1 -1 when nothing failed. Then the drafter's own
    //       block whether it was used or not: nd guesses that passed dthr and their shares (hconf, of this block).
    FILE *dlog = getenv("ENGINE_DRAFTLOG") ? fopen(getenv("ENGINE_DRAFTLOG"), "w") : nullptr;
    long long dlog_seq = 0; std::vector<int> dlog_mark;
    std::vector<Keep4> keeps; std::vector<Reset4> rtab; long long nkeep = 0, nresumed = 0, nspared = 0; int IMS = -1;
    volatile int *lost = nullptr;                            // q4's lost_word
    Keep4 ax; int axb = -1; std::shared_ptr<Run4> said; long long nahead_read = 0; static constexpr int AHEADW = 512;   // said: the last chat reply, not read ahead yet
    int aheadmin = getenv("ENGINE_AHEADMIN") ? std::max(16, atoi(getenv("ENGINE_AHEADMIN"))) : 400;   // what a launch reads beside the next turn's own text in about the same time (one of up to 512 columns) is not worth keeping that turn waiting
    double ahead_ms = getenv("ENGINE_AHEAD_MS") ? atof(getenv("ENGINE_AHEAD_MS")) : 10.0;
    std::vector<int> lastpick, cur;                          // per slot its last pick; the slots of the launch in flight, in column order

    // ENGINE_MEM=1: what each part of the start takes of the card.
    void mem(const char *what) { if (!getenv("ENGINE_MEM")) return; size_t fr = 0, all = 0; CK(cudaDeviceSynchronize()); CK(cudaMemGetInfo(&fr, &all)); fprintf(stderr, "[serve] %6.0f MB free after %s\n", fr / 1e6, what); }
    void init(const char *dir, const char *tag, int slots_, int ctx_) {
        using namespace q4;
        Bmax = slots_; ctx = ctx_; if (const char *v = getenv("ENGINE_LONG")) e.lng = atoi(v);
        CH = getenv("ENGINE_CHUNK") ? std::max(0, atoi(getenv("ENGINE_CHUNK"))) / 8 * 8 : 128;
        // A prompt alone goes in launches of up to ENGINE_WIDE columns: every weight of the experts is read once a launch,
        // so wide ones are cheaper a token. Beside others' decoding CH is the limit: they wait for the launch.
        const bool withdr = getenv("ENGINE_DRAFTER") && *getenv("ENGINE_DRAFTER");
        find_tooldir();
        const char *mtag = getenv("ENGINE_MTP_TAG") ? getenv("ENGINE_MTP_TAG") : "mtp";
        MK = getenv("ENGINE_MTP") ? std::max(0, atoi(getenv("ENGINE_MTP"))) : withdr ? 4 : 0;
        if (withdr && MK) {                                  // beside the drafter: never an error, the server then goes without the head
            const std::string t = mtag; bool files = true;
            for (const std::string &f : {"q-" + t + ".bin", "q-" + t + ".txt", t + "-dense.bin", t + "-dense.txt"}) if (FILE *h = fopen((std::string(dir) + "/" + f).c_str(), "rb")) fclose(h); else files = false;
            const char *why = !toolmtp ? nullptr : !files ? "its side files are not in the packed folder" : !CH || !e.lazy ? "it needs prompt launches and the lazy DeltaNet state"
                            : !e.wrot() ? "it needs the rotated rounding (Q4_WROT)" : e.rs <= MK + 1 ? "Q4_RSLOTS is too small for it" : nullptr;
            if (!toolmtp || !tooldir.empty()) MK = 0;
            else if (why) { fprintf(stderr, "[serve] the MTP head is not loaded beside the drafter (%s): every request drafts with the drafter\n", why); MK = 0; }
        }
        if (MK && !withdr && (!CH || !e.lazy)) { fprintf(stderr, "[serve] ENGINE_MTP needs prompt launches (ENGINE_CHUNK) and the lazy DeltaNet state\n"); exit(2); }
        if (MK) { MW = MK + 1; if (e.rs <= MW) { fprintf(stderr, "[serve] ENGINE_MTP=%d needs Q4_RSLOTS=%d or more\n", MK, MW + 1); exit(2); } mtp_all = !withdr; }
        WIDE = CH && (getenv("ENGINE_DRAFTER") || MK) ? std::max(CH, (getenv("ENGINE_WIDE") ? atoi(getenv("ENGINE_WIDE")) : 4096) / 8 * 8) : CH;
        if (e.slice > 0 && WIDE > e.slice) WIDE = WIDE / e.slice * e.slice;   // whole slices (q4_slice.cuh)
        if (!getenv("ENGINE_LANES") && Bmax > NLANE) NLANE = 8;   // not a lane for each: more than eight together go in steps, which cost less than a launch without guesses
        NLANE = std::min(NLANE, Bmax); if (Bmax < 2 || !CH || !getenv("ENGINE_DRAFTER") || !*getenv("ENGINE_DRAFTER")) NLANE = 0;
        LC = NLANE * 8; e.lanes = std::max(NLANE, 1); e.hnlean = true; e.segcap = std::max((Bmax + 7) / 8 * 8, LC) + CH;   // a mixed launch has a segment a column (mgraph)
        size_t fr_start = 0, all_start = 0; CK(cudaMemGetInfo(&fr_start, &all_start));   // what others hold is not the engine's
        static int oom_b, oom_ctx; static size_t oom_free; oom_b = Bmax; oom_ctx = ctx; oom_free = fr_start;
        q4::oom_hint = [](size_t n) {                        // out of the card's memory while loading: say what to change, not only the CUDA error
            fprintf(stderr, "[serve] %d slots of %d tokens do not fit this card (%.0f MB was free before loading; an allocation of %.0f MB found no room). "
                            "Use fewer slots, a smaller ENGINE_CTX or ENGINE_LANES=8\n", oom_b, oom_ctx, oom_free / 1e6, n / 1e6); };
        e.load(dir, tag, Bmax, ctx, CH ? std::max(std::max((Bmax + 7) / 8 * 8, LC) + CH, WIDE) : 0); ctx = e.ctx; e.samp_init(Bmax, std::max({(Bmax + 7) / 8 * 8, LC, 16})); lastpick.assign(Bmax, tEOS);
        mem("the model");
        for (int b : {1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128}) if (b < Bmax) sizes.push_back(b);
        sizes.push_back(Bmax);
        slots.resize(Bmax); emit.resize(Bmax);
        CK(cudaEventCreateWithFlags(&fdone, cudaEventDisableTiming)); TC = tok.encode("</think>")[0]; CO = tok.encode("<tool_call>")[0]; CC = tok.encode("</tool_call>")[0]; END = tok.encode("<|im_end|>")[0];
        if (const char *say = getenv("ENGINE_RESERVE_SAY")) closing = tok.encode(say, false); closing.push_back(TC);
        std::vector<Reset4> tab;
        for (int i = 0; i < nL; ++i) { const Lay &l = e.L[i]; if (l.delta) tab.push_back(Reset4{{l.ring, l.S}, {(uint32_t)(gCONV * e.rslot), (uint32_t)e.gdn_words()}}); }
        tab.push_back(Reset4{{e.pring, e.pring}, {(uint32_t)(K4 * e.pslot), 0}});
        n_reset = (int)tab.size(); rtab = tab; IMS = tok.encode("<|im_start|>")[0];
        CK(cudaMalloc(&tab_dev, tab.size() * sizeof(Reset4))); CK(cudaMemcpy(tab_dev, tab.data(), tab.size() * sizeof(Reset4), cudaMemcpyHostToDevice));
        CK(cudaMalloc(&ctl_dev, Bmax * sizeof(C4)));
        CK(cudaHostAlloc(&mail_ctl, Bmax * sizeof(C4), cudaHostAllocMapped)); CK(cudaHostAlloc(&mail_tok, (32 + Bmax) * sizeof(int), cudaHostAllocMapped));   // picks from [16]; a launch's head covers up to 7 columns more than there are slots
        memset(mail_tok, 0, (32 + Bmax) * sizeof(int));
        CK(cudaMalloc(&counter_dev, sizeof(int))); CK(cudaMemset(counter_dev, 0, sizeof(int)));
        dev.assign(Bmax, C4{tEOS, 2});                       // every slot starts held
        CK(cudaMemcpy(ctl_dev, dev.data(), Bmax * sizeof(C4), cudaMemcpyHostToDevice));
        k4s_apply<<<1, Bmax, 0, e.s>>>(ctl_dev, e.ctl, e.hold, e.posd, e.hist);
        CK(cudaDeviceSynchronize());
        lost = ::lost_word();
        CK(cudaHostAlloc(&gate_host, 64, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&gate_dev, gate_host, 0)); *gate_host = 0;
        CK(cudaHostAlloc(&cgate_host, 64, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&cgate_dev, cgate_host, 0)); *cgate_host = 0;
        CK(cudaMalloc(&cctr_dev, sizeof(int))); CK(cudaMemset(cctr_dev, 0, sizeof(int))); cgate_on = cgate_on && e.hostrows;
        pipe = pipe && e.hostrows;
        pre2 = pre2 && CH && e.cin_k; if (pre2) e.chunk_second();
        for (int f = 0; f < (e.ctx > q4::aBUDGET ? 2 : 1); ++f) { e.beyond = f != 0;
            for (int n : sizes) for (int c = 0; c < 2; ++c) graph(n, c != 0);
            if (pipe) for (int n : sizes) graph(n, false, true); }
        mem("the steps");
        if (const char *dd = getenv("ENGINE_DRAFTER")) if (*dd && CH && e.lazy) {
            DW = getenv("ENGINE_DRAFT") ? std::min(std::max(atoi(getenv("ENGINE_DRAFT")), 2), dBLOCK) : dBLOCK;
            if (!getenv("ENGINE_COPYWIDE") && e.rs > DW) copywide = std::min(copywide, e.rs - 1);   // a Q4_RSLOTS given by hand
            if (e.rs <= std::max(DW, copywide)) { fprintf(stderr, "[serve] the drafter needs Q4_RSLOTS=%d or more\n", std::max(DW, copywide) + 1); exit(2); }
            prompt_widths();
            const int taps[5] = {19, 23, 27, 31, 35}; for (int t = 0; t < 5; ++t) e.taps[t] = taps[t];
            dr.e = &e; dr.lanes = std::max(NLANE, 1); dr.wcols = std::max(CH + LC, WIDE); dr.load(dd, "t4"); drafting = true;
            if (!tooldir.empty()) dr.load_second(tooldir, "t4");
            if (dr.many()) { e.tlive = dr.hlane_d; e.twin = dr.wrows; }
            e.dtap = e.z<float>((size_t)5 * (std::max(CH + std::max(LC, 8), dr.many() ? std::min(WIDE, dr.wrows) : WIDE) + 8) * nH);
            mem("the drafter");
            if (NLANE && (!dr.many() || !dr.nhot)) { fprintf(stderr, "[serve] these drafter settings are for one request at a time\n"); NLANE = 0; }
            for (int w = 1; w <= std::max(DW, copywide); ++w) for (int f = 0; f < (e.ctx > q4::aBUDGET ? 2 : 1); ++f) { e.beyond = f != 0; sgraph(w, true); }
            for (int v : swid) for (int f = 0; f < (e.ctx > q4::aBUDGET ? 2 : 1); ++f) { e.beyond = f != 0; sgraph(v, false); if (dr.many()) { sgraph(v, false, true); if (v <= LASTW) sgraph(v, false, true, true); } }
            // The same for one alone that has a temperature; a graph takes a tenth of a second to build, which its first reply would wait
            // for. What several need together is built when it is first asked for.
            e.sampled = true;
            for (int f = 0; f < (e.ctx > q4::aBUDGET ? 2 : 1); ++f) { e.beyond = f != 0; for (int w = 1; w <= std::max(DW, copywide); ++w) sgraph(w, true); if (dr.many()) for (int v : swid) if (v <= LASTW) sgraph(v, false, true, true); }
            e.sampled = false;
            mem("the graphs of one alone");
            if (NLANE) {
                // [1]: up to four segments, [0]: more. A graph takes 5 MB of the card, so not every width is there.
                for (int w : {2, 3, 4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 24, 32}) if (w <= LC) lcols[1].push_back(w);
                lheads[1] = {0, 8}; if (LC >= 16) lheads[1].push_back(16); if (LC >= 32) lheads[1].push_back(32);
                // Widths close together: 8 empty columns cost half a millisecond of a round of ten to twenty. A round that draws has its graphs made
                // when they are first asked for, a tenth of a second each, so it keeps to few of them (lfew).
                if (NLANE > 4) { for (int w : {8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 44, 48, 52, 56, 60, 64, 68, 72, 76, 80, 84, 88, 92, 96, 104, 112, 128}) if (w < LC) lcols[0].push_back(w); lcols[0].push_back(LC); lheads[0] = {0, 16, 32, LC}; }
                if (NLANE > 8) { lcols[2] = {8, 10, 12, 14, 16, 18, 20, 22, 24, 28, 32, 36, 40, 48, 64}; lheads[2] = {0, 16, 32, 64}; }   // [2]: five to eight beside room for more
                lfew = {8, 12, 16, 20, 24, 32, 40, 48, 64, 80, 96, 128};
                if (lwideon) for (int v : {256, 512, 1024}) if (v > CH + 32 && v <= std::min(WIDE, dr.wrows)) lwide.push_back(v);
                for (int f = 0; f < (e.ctx > q4::aBUDGET ? 2 : 1); ++f) { e.beyond = f != 0;
                    for (int few = 0; few < 3; ++few) { for (int w : lcols[few]) lgraph(w, 0, few); for (int h : lheads[few]) for (int v : {std::min(32, CH), CH}) lgraph(h, v, few); }
                    for (int v : lwide) for (int h : {0, 32}) lgraph(h, v - h, 0); }
                for (int q = 1; q <= NLANE; ++q) dr.tail_many(q);
                mem("the graphs of several");
            }
        }
        if (MK) {
            if (swid.empty()) { prompt_widths(); }
            mt.e = &e; mt.load(dir, mtag, MK, e.cap); mtping = true;
            mem("the MTP head");
            // The head's own graphs (sgraph's m): no drafter's taps or absorb in them, and a prompt launch keeps every column's streams.
            for (int f = 0; f < (e.ctx > q4::aBUDGET ? 2 : 1); ++f) { e.beyond = f != 0; for (int w = 1; w <= MW; ++w) sgraph(w, true, false, false, true); for (int v : swid) sgraph(v, false, false, false, true); }
            e.sampled = true;
            for (int f = 0; f < (e.ctx > q4::aBUDGET ? 2 : 1); ++f) { e.beyond = f != 0; for (int w = 1; w <= MW; ++w) sgraph(w, true, false, false, true); }
            e.sampled = false;
            mem("the graphs of the MTP head");
            if (!mtp_all) fprintf(stderr, "[serve] the MTP head (K = %d) beside the drafter: a request with tools alone drafts with the head (ENGINE_TOOLMTP=0: off)\n", MK);
        }
        CK(cudaMalloc(&rst_dev, Bmax * sizeof(C4)));
        keeps.resize(Bmax); size_t kb = 0; for (const Reset4 &t : rtab) kb += ((size_t)t.words[0] + t.words[1]) * 4;
        kb += (size_t)(nL / 4) * aKVH * ((1 + aRATIO) * aHD * sizeof(Kty) + 2 * 4 * aQN);   // keep_move: the values of positions 0..3 lie together
        int want = getenv("ENGINE_KEEP") ? atoi(getenv("ENGINE_KEEP")) : 8, have = 0; if (!CH || scripted || sizeof(Sty) != 4) want = 0;
        for (int b = 0; b < std::min(want, Bmax); ++b, ++have) {  // never the card's last gigabyte: it would spill to the host
            const size_t db = drafting ? dr.keep_bytes() : 0; size_t fr = 0, all = 0; CK(cudaMemGetInfo(&fr, &all)); if (fr < kb + db + (1ull << 30)) break;
            CK(cudaMalloc(&keeps[b].state, kb)); if (db) CK(cudaMalloc(&keeps[b].dr, db));
        }
        if (have && drafting && (!getenv("ENGINE_AHEAD") || atoi(getenv("ENGINE_AHEAD")))) {
            const size_t db = dr.keep_bytes(); size_t fr = 0, all = 0; CK(cudaMemGetInfo(&fr, &all));
            if (db && fr >= kb + db + (1ull << 30)) { CK(cudaMalloc(&ax.state, kb)); CK(cudaMalloc(&ax.dr, db)); }
        }
        mem("the kept conversations");
        if (want) fprintf(stderr, "[serve] %d slots keep their conversation, %.0f MB each\n", have, (kb + (drafting ? dr.keep_bytes() : 0)) / 1e6);
        if (CH) {
            const int top = (Bmax + 7) / 8 * 8;
            hsizes.push_back(0); for (int v : {8, 16, 24, 32, 48, 64, 96, 128, 192}) if (v < top) hsizes.push_back(v); hsizes.push_back(top);
            for (int v : {8, 16, 32, 64, 128, 256}) if (v < CH) isizes.push_back(v); isizes.push_back(CH);
            for (int f = 0; f < (e.ctx > q4::aBUDGET ? 2 : 1); ++f) { e.beyond = f != 0; for (int h : hsizes) for (int i : isizes) mgraph(h, h + i); }
        }
        mem("the graphs of prompts beside steps");
        {   // The card's own memory must hold all of it: past it Windows moves pages to the host and a round takes seconds
            // instead of milliseconds. Graphs made on demand later take about 5 MB each, so a gigabyte must be left.
            size_t fr = 0, all = 0; CK(cudaMemGetInfo(&fr, &all));
            const size_t floor_b = getenv("ENGINE_MEMFLOOR") ? (size_t)(atof(getenv("ENGINE_MEMFLOOR")) * 1e6) : (size_t)2500e6;   // below about 2 GB free the driver began to move memory out and rounds slowed (2026-12-20)
            fprintf(stderr, "[serve] %.0f MB of the card is the engine's after start-up, %.0f of %.0f MB in use in all, %.0f MB free\n", (fr_start - fr) / 1e6, (all - fr) / 1e6, all / 1e6, fr / 1e6);
            if (fr < floor_b) {
                // a slot's own memory: the DeltaNet state and ring, and the attention layers' cache for ENGINE_CTX positions
                size_t per = 0; for (const Reset4 &r : rtab) per += ((size_t)r.words[0] + r.words[1]) * 4;
                per += (size_t)(nL / 4) * e.each * (2 * aKVH * (aHD * sizeof(Kty) + 4 * aQN) + q4::aID * 4 / q4::aRATIO);
                const long long fit = std::max(0LL, (long long)Bmax - (long long)((floor_b - fr + per - 1) / per));
                char longone[80] = ""; if (ctx != e.each) snprintf(longone, sizeof longone, " (slot 0 of %d with ENGINE_LONG)", ctx);
                fprintf(stderr, "[serve] %d slots of %d tokens%s do not fit this card: %.0f MB free after start-up, under the floor of %.0f MB kept for the graphs made later. "
                                "About %lld slots of %d tokens would (a slot is %.0f MB); or a smaller ENGINE_CTX (ENGINE_MEMFLOOR=<MB> sets the margin; 0 turns "
                                "this off)\n", Bmax, e.each, longone, fr / 1e6, floor_b / 1e6, fit, e.each, per / 1e6);
                if (NLANE > 8) fprintf(stderr, "[serve] Or ENGINE_LANES=8: the same slots with %d requests that draft together at most, not %d, take about %d MB less\n", 8, NLANE, (NLANE - 8) * 44);
                exit(3);
            }
        }
        if (getenv("ENGINE_MEM")) for (auto &x : e.room) if (x.second >= 1 << 20) fprintf(stderr, "[serve] work space asked for at line %d: %.1f MB\n", x.first, x.second / 1e6);
    }
    // ENGINE_LONG: slot 0 has room for that many tokens and the others for ENGINE_CTX. ctx is the longest, room(b) a slot's own.
    int room(int b) const { return b ? e.each : ctx; }
    void keep_move(int b, char *k, bool save) {
        using namespace q4;
        auto mv = [&](float *live, size_t words) { if (words) CK(cudaMemcpyAsync(save ? (void *)k : live, save ? (void *)live : k, words * 4, cudaMemcpyDeviceToDevice, e.s)); k += words * 4; };
        for (const Reset4 &t : rtab) for (int i = 0; i < 2; ++i) mv(t.p[i] + (size_t)b * t.words[i], t.words[i]);
        const size_t at = ((size_t)b * e.each + (b ? ctx - e.each : 0)) * aKVH * aHD;
        // Position 0 of the attention layers: a held slot is stepped there (k4s_apply), over what its kept conversation has.
        // The values of four positions lie interleaved in one block (v_at), so position 0's are spread over all of it:
        // the whole block is kept. (Its first quarter only, as before, left position 0's values of the second head and of the
        // upper half of the first one to the held steps, and a conversation resumed after such steps read other values there.)
        for (int i = 3; i < nL; i += 4) { mv((float *)(e.L[i].Kc + at), (size_t)aKVH * aHD * sizeof(Kty) / 4); mv((float *)(e.L[i].Vc + at), (size_t)aKVH * aHD * aRATIO * sizeof(Kty) / 4); mv(e.L[i].Ks + at / aHD * aQN, aKVH * aQN); mv(e.L[i].Vs + at / aHD * aQN, aKVH * aQN); }
    }
    // A round of guesses by its columns and how many are at work, ms (RTX 5090, 2026-12-20), and how often a guess the drafter gives such a share is right.
    static float line(const float (*p)[2], int n, float x) { if (x <= p[0][0]) return p[0][1]; for (int i = 1; i < n; ++i) if (x <= p[i][0]) return p[i - 1][1] + (p[i][1] - p[i - 1][1]) * (x - p[i - 1][0]) / (p[i][0] - p[i - 1][0]); return p[n - 1][1]; }
    static float lcost(int w, int n) {
        static const float two[][2] = {{2, 3.05f}, {3, 3.28f}, {4, 3.51f}, {5, 3.79f}, {6, 4.05f}, {7, 4.29f}, {8, 4.42f}, {10, 5.35f}, {12, 5.82f}, {16, 6.32f}},
                           four[][2] = {{2, 2.91f}, {3, 3.20f}, {4, 3.58f}, {5, 4.0f}, {6, 4.60f}, {7, 5.03f}, {8, 5.08f}, {10, 5.90f}, {12, 6.15f}, {14, 6.56f}, {16, 6.78f}, {20, 7.7f}, {24, 8.1f}, {32, 9.0f}},
                           eight[][2] = {{5, 4.1f}, {6, 4.33f}, {8, 5.13f}, {10, 5.98f}, {12, 6.37f}, {14, 6.62f}, {16, 7.07f}, {18, 7.87f}, {20, 8.18f}, {24, 8.58f}, {28, 9.07f}, {32, 9.52f}, {36, 10.15f}, {40, 10.35f}, {48, 11.4f}, {64, 13.4f}};
        return n <= 2 ? line(two, sizeof two / sizeof *two, (float)w) : n <= 4 ? line(four, sizeof four / sizeof *four, (float)w) : line(eight, sizeof eight / sizeof *eight, (float)w);
    }
    static float held(float share) { static const float p[][2] = {{0.3f, 0.22f}, {0.45f, 0.33f}, {0.55f, 0.43f}, {0.7f, 0.6f}, {0.9f, 0.85f}, {1.0f, 0.97f}}; return line(p, 6, share); }
    bool stairs = !getenv("ENGINE_STAIRS") || atoi(getenv("ENGINE_STAIRS"));   // ENGINE_STAIRS=0: every guess over the threshold
    // The width of the launch that reads the next of `left` prompt columns. A launch costs its whole width, so a prompt just
    // over a width can be cheaper as that width and a narrow launch for the rest (split), and 384 columns take less than
    // 256 do. The costs are measured ones written down, not timed at start: which columns are read together
    // must not change from run to run. They are an RTX 5090's (2026-12-19, d9dc73f, first byte of lone prompts); on another card
    // compare with ENGINE_SPLIT=0, the rule before: no 384, 640 or 768, and the narrowest width that takes all the columns.
    const bool splitw = !getenv("ENGINE_SPLIT") || atoi(getenv("ENGINE_SPLIT"));
    static float wcost(int w) {                              // ms of a lone launch, straight lines between the points
        static const float c[][2] = {{8, 6.5f}, {16, 7.5f}, {32, 8.6f}, {48, 9.5f}, {80, 11.5f}, {128, 13.2f}, {192, 17.4f}, {256, 19.1f}, {384, 17.2f}, {512, 19.6f}, {640, 22.4f}, {768, 26.1f}, {1024, 31.2f}, {2048, 57.5f}, {4096, 104.f}};
        constexpr int N = sizeof(c) / sizeof(c[0]);
        for (int i = 1; i < N; ++i) if (w <= c[i][0] || i == N - 1) return c[i - 1][1] + (w - c[i - 1][0]) * (c[i][1] - c[i - 1][1]) / (c[i][0] - c[i - 1][0]);
        return 0;
    }
    int pwidth(int left, bool split) const {
        const auto one = [&](int n) { int T = swid.back(); bool got = false; for (int v : swid) if (v >= n && (!got || (splitw && wcost(v) < wcost(T)))) { T = v; got = true; } return T; };
        const int T = one(left); int lo = 0; for (int v : swid) if (v < left) lo = v;
        return splitw && split && T >= left && lo && wcost(lo) + wcost(one(left - lo)) < wcost(T) ? lo : T;
    }
    void prompt_widths() {
        for (int v : {8, 16, 32, 48, 64, 80, 96, 128, 192, 256, 384, 512, 640, 768, 1024, 2048, 4096}) if (v < WIDE && (splitw || (v != 384 && v != 640 && v != 768))) swid.push_back(v);
        swid.push_back(WIDE);
    }
    // What slot b's next prompt launch may read: up to its mark, or all but the last token.
    static constexpr int LASTW = 1024;                       // the widest launch of a prompt that also picks
    // THE END OF A PROMPT IN ONE LAUNCH, PAST ITS MARK. The mark stands a few tokens before the end (the next turn reads those anew, as another
    // text), and stopping there cost a launch of its own for them. DeltaNet's log has the positions behind the state instead, as after guesses
    // that did not hold: the launch leaves the state at the group the mark is in, and what is kept is gone on from at the mark.
    // How many tokens the mark stands before the end, or 0 if the launch has to stop there. ENGINE_ONELAUNCH=0: it always does.
    bool sjf = !getenv("ENGINE_SJF") || atoi(getenv("ENGINE_SJF"));
    size_t lwk = getenv("ENGINE_LWK") ? atoi(getenv("ENGINE_LWK")) : 8;   // ENGINE_LWK: a wide launch reads the prompts unless more than so many answer for each that waits
    bool lpick = !getenv("ENGINE_LPICK") || atoi(getenv("ENGINE_LPICK"));
    bool onel = !getenv("ENGINE_ONELAUNCH") || atoi(getenv("ENGINE_ONELAUNCH"));
    int past_mark(const Slot4 &s) const {
        const int np = (int)s.run->job->prompt.size();
        return onel && firstq && dr.many() && e.g16 && !s.run->quiet && s.mark > s.fed && np - s.fed <= LASTW && np - s.mark / q4::GG * q4::GG <= q4::GLOG - 8 && np - s.mark + 3 <= e.rs && np - s.mark + q4::pRING <= e.pslot ? np - s.mark : 0;
    }
    int propat = -1;                                         // the position the drafter has proposed from already, behind a first token
    int remark = getenv("ENGINE_REMARK") ? atoi(getenv("ENGINE_REMARK")) : 256;
    int left_of(const Slot4 &s) const { return (s.mark > s.fed ? s.mark : (int)s.run->job->prompt.size() - 1) - s.fed; }
    // ENGINE_STAMPS=1: where the wait for a lone request's first token goes, a line a request, in ms since it was whole.
    bool stamps = getenv("ENGINE_STAMPS") && atoi(getenv("ENGINE_STAMPS")); std::shared_ptr<Job> stjob;   // stjob: its first token is not handed to the network yet
    void stamp(Run4 &r, const char *what) { if (!stamps || r.produced > 1) return; char t[64]; snprintf(t, sizeof t, "  %s %.2f", what, ms(r.job->at[0], clk::now())); r.times += t; }
    void first_out(Run4 &r) {
        if (!stamps) return;
        stamp(r, "sent"); fprintf(stderr, "[serve] first token, %d prompt tokens, %d kept, json %.2f  ids %.2f  taken %.2f%s\n", (int)r.job->prompt.size(), r.reused, ms(r.job->at[0], r.job->at[1]), ms(r.job->at[0], r.job->at[2]), ms(r.job->at[0], r.t0), r.times.c_str());
        if (pre2) fprintf(stderr, "[serve] ENGINE_PREFILL2: %lld sets written ahead, %lld used, %lld not\n", nprew, npre, npredrop);
    }
    void keep_here(int b, bool draft) {                        // after a launch of prompt columns: is this the mark?
        Slot4 &s = slots[b]; if (!s.mark || s.fed != s.mark) return;
        keep_at(b, s.run, s.lane, draft);
    }
    void keep_at(int b, const std::shared_ptr<Run4> &run, int lane, bool draft) {   // the state at the mark, from what the slot holds now
        Slot4 &s = slots[b];
        const bool end = run->quiet && s.mark == run->end; if (end) axb = b;
        Keep4 &k = end ? ax : keeps[b]; const std::vector<int> &p = run->job->prompt;
        keep_move(b, k.state, true); if (draft && k.dr) dr.keep(k.dr, true, lane, s.mark);
        k.ids.assign(p.begin(), p.begin() + s.mark); k.ok = true; k.draft = draft && k.dr; k.used = ++nkeep; s.mark = run->quiet && !end ? run->end : 0;
    }
    // The longest kept state of slot i that prompt p goes on from.
    const Keep4 *kept_for(int i, const std::vector<int> &p) const {
        const auto fits = [&](const Keep4 &k) { return k.ok && k.ids.size() + 1 < p.size() && std::equal(k.ids.begin(), k.ids.end(), p.begin()); };
        if (axb == i && fits(ax)) return &ax;                  // never shorter than the slot's own: that one is of an earlier turn
        return fits(keeps[i]) ? &keeps[i] : nullptr;
    }
    // The one request that waits is the turn after the reply being read ahead: what is left of it is to be read either way.
    bool awaited(const Run4 &r) const {
        if (waiting.size() != 1) return false; const std::vector<int> &p = waiting.front()->prompt, &q = r.job->prompt;
        return !waiting.front()->cancelled && (int)p.size() > r.end + 1 && std::equal(q.begin(), q.begin() + r.end, p.begin());
    }
    // Starts reading the last reply ahead; false if there is nothing to gain.
    bool read_ahead() {
        std::shared_ptr<Run4> o; o.swap(said); const int b = o->slot; Slot4 &s = slots[b];
        if (s.run || !keeps[b].state) return false;
        const std::vector<int> &p = o->job->prompt; int at = (int)p.size() - 1; while (at > 0 && p[at] != IMS) --at;
        if (at <= 0) return false;
        ChatQ4 cq(tok); std::vector<ChatQ4::Seg> c; if (!o->acc[1].empty()) c.push_back({o->acc[1], false});
        JVal calls; calls.t = JVal::Arr;
        for (const ChatQ4::Call &x : o->called) {
            JVal n, a, m; n.t = a.t = JVal::Str; n.s = x.name; a.s = x.arguments; m.t = JVal::Obj; m.o.emplace_back("name", n); m.o.emplace_back("arguments", a); calls.a.push_back(m);
        }
        if (!cq.turn(c, o->job->echo ? o->acc[0] : std::string(), &calls)) return false;
        auto j = std::make_shared<Job>(); j->prompt.assign(p.begin(), p.begin() + at); j->prompt.insert(j->prompt.end(), cq.ids.begin(), cq.ids.end()); j->prompt.push_back(IMS);
        const std::vector<int> &q = j->prompt; const int end = ((int)q.size() - 2) & ~(q4::aRATIO - 1), first = at & ~(q4::aRATIO - 1);
        const Keep4 *k = kept_for(b, q); const int n = k ? (int)k->ids.size() : 0;
        if (stamps) fprintf(stderr, "[serve] reply ahead: slot %d, from %d (%s), turn at %d, end %d, %zu characters\n", b, n, k == &ax ? "ahead" : "own", at, end, o->acc[1].size());
        if ((k && !k->draft) || end - n < aheadmin || (int)q.size() + 64 > room(b)) return false;
        auto r = std::make_shared<Run4>(); r->job = j; r->slot = b; r->quiet = true; r->job->sp.temp = 0.0f; r->end = end;
        s = Slot4(); s.run = r; s.lane = 0; s.p1 = s.p2 = q4::tEOS;   // a first question too short to be kept (launch) is read again with its reply
        if (k) { s.fed = s.pos = n; s.p1 = q[n - 1]; s.p2 = q[n - 2]; s.resumed = true; s.from = k; keep_move(b, k->state, false); }
        s.mark = n < first && first >= 64 ? first : end;       // the slot's own copy is brought up to this turn on the way
        if (k != &ax && axb == b) ax.ok = false;
        return true;
    }
    // Every launch has two graphs: one without the attention's selection, for launches whose positions all stay within
    // the budget, and one with it (Engine4::beyond). top: the furthest position among the slots the launch computes, as
    // it starts - every slot the DEVICE steps, also one whose request has ended; cols: the most positions it can gain.
    bool reach(int top, int cols) const { return e.ctx > q4::aBUDGET && top + cols > q4::aBUDGET; }
    // Whether a slot that runs asked for a temperature: the launch then draws its picks (q4.cu, k4_samp_at).
    bool drawing() const { for (const Slot4 &s : slots) if (s.run && s.run->job->sp.temp > 0.0f) return true; return false; }
    int top() const { int t = 0; for (const Slot4 &s : slots) if (s.run) t = std::max(t, s.pos); return t; }
    // A launch of columns moves its slots' positions on the device without the step's control: what the device has for
    // them is unknown after it, and the next step sets it. (A slot that only ever ran in such launches still counted as
    // held when its request ended, so it was stepped on at its old position.)
    void moved(int b) { dev[b] = C4{-99, -1}; }
    // The graph of one step for the first n slots: [control up, clear new slots, apply control,] the step, picks down.
    cudaGraphExec_t graph(int n, bool ctl, bool gated = false) {
        const int k = (((n * 2 + ctl) * 2 + gated) * 2 + e.beyond) * 2 + e.sampled;
        const auto it = graphs.find(k); if (it != graphs.end()) return it->second;
        const auto gt0 = clk::now();   // ENGINE_ROUNDLOG: how long a graph made on demand takes
        e.configure(n);
        if (gated) { e.rgate = gate_dev; e.rctr = counter_dev; }
        C4 *mc; int *mt; CK(cudaHostGetDevicePointer(&mc, mail_ctl, 0)); CK(cudaHostGetDevicePointer(&mt, mail_tok, 0));
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(e.s, cudaStreamCaptureModeGlobal));
        if (ctl) {
            k4s_mail_in<<<1, n, 0, e.s>>>(mc, ctl_dev);
            k4s_reset<<<n_reset * 32, 256, 0, e.s>>>(tab_dev, ctl_dev, n, 32);
            k4s_apply<<<1, n, 0, e.s>>>(ctl_dev, e.ctl, e.hold, e.posd, e.hist);
        }
        e.step([](int) {});
        k4s_mail_out<<<1, std::max(n, 32), 0, e.s>>>(e.pick, mt, n, counter_dev);
        CK(cudaStreamEndCapture(e.s, &g)); pdl_edges(g); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
        e.rgate = e.rctr = nullptr;
        { const double gm = ms(gt0, clk::now()); graph_ms += gm; if (getenv("ENGINE_ROUNDLOG")) fprintf(stderr, "[graph] graphs %d made in %.0f ms (%zu of them)\n", k, gm, graphs.size() + 1); }
        return graphs[k] = ge;
    }

    // The graph of a launch with T columns, the head on the first H: [tables up,] the chunk, picks down.
    cudaGraphExec_t mgraph(int H, int T) {
        const int k = ((H * 4096 + T) * 2 + e.beyond) * 2 + e.sampled;
        const auto it = mgraphs.find(k); if (it != mgraphs.end()) return it->second;
        const auto gt0 = clk::now();   // ENGINE_ROUNDLOG: how long a graph made on demand takes
        e.configure(T); e.csegs = T;
        int *mt; CK(cudaHostGetDevicePointer(&mt, mail_tok, 0));
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(e.s, cudaStreamCaptureModeGlobal));
        e.chunk(H);
        k4s_mail_out<<<1, std::max(H, 32), 0, e.s>>>(e.cpick, mt, H, counter_dev);
        CK(cudaStreamEndCapture(e.s, &g)); pdl_edges(g, 1, e.B); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
        { const double gm = ms(gt0, clk::now()); graph_ms += gm; if (getenv("ENGINE_ROUNDLOG")) fprintf(stderr, "[graph] mgraphs %d made in %.0f ms (%zu of them)\n", k, gm, mgraphs.size() + 1); }
        return mgraphs[k] = ge;
    }

    // The graph of a launch for the one request that drafts: T columns in one segment, the drafter's taps taken, and
    // the head on every column or on none (a prompt).
    // ab: a prompt's launch with its columns absorbed (dr.hlane). last: and with the pick after its last column.
    // m: the MTP head's (mtp_round): no taps, no absorb, and a prompt launch keeps every column's last streams (keep_hs).
    cudaGraphExec_t sgraph(int T, bool head, bool ab = false, bool last = false, bool m = false) {
        if (m) ab = last = false;
        const int k = (((((T * 2 + head) * 2 + e.beyond) * 2 + ab) * 2 + last) * 2 + (e.sampled && (head || last))) * 2 + m;
        const auto it = sgraphs.find(k); if (it != sgraphs.end()) return it->second;
        const auto gt0 = clk::now();   // ENGINE_ROUNDLOG: how long a graph made on demand takes
        e.configure(T); e.csegs = 1; e.ntap = !m && drafting && (head || ab || !dr.many()) ? 5 : 0;   // the others' columns are nobody's
        cudaGraph_t g; cudaGraphExec_t ge;
        const bool hook = !m && head && drafting && dr.br() && T <= DW;   // the drafter's absorb as a branch of the launch
        if (hook) { e.tap_hook = [](void *p) { Server4 *m = (Server4 *)p; m->dr.absorb_branch(m->e.B); }; e.tap_arg = this; }
        if (ab) { e.tap_hook = [](void *p) { Server4 *m = (Server4 *)p; m->dr.absorb_cols(m->e.B); }; e.tap_arg = this; }
        const bool gated = head && (drafting || mtping) && cgate_on;
        if (gated) { e.cgate = cgate_dev; e.cctr = cctr_dev; }
        e.keep_hs = m;
        CK(cudaStreamBeginCapture(e.s, cudaStreamCaptureModeGlobal));
        e.chunk(last ? q4::Engine4::LAST : head ? T : 0);
        e.keep_hs = false;
        if (gated) { q4::k4_bump<<<1, 32, 0, e.s>>>(cctr_dev); e.cgate = e.cctr = nullptr; }
        if (hook || ab) { CK(cudaStreamWaitEvent(e.s, dr.jev, 0)); e.tap_hook = nullptr; }
        CK(cudaStreamEndCapture(e.s, &g)); pdl_edges(g, 1, e.B); CK(cudaGraphInstantiate(&ge, g, 0));
        if (pre2 && !head) bind_find(g, ge); else CK(cudaGraphDestroy(g));
        e.ntap = 0;
        { const double gm = ms(gt0, clk::now()); graph_ms += gm; if (getenv("ENGINE_ROUNDLOG")) fprintf(stderr, "[graph] sgraphs %d made in %.0f ms (%zu of them)\n", k, gm, sgraphs.size() + 1); }
        return sgraphs[k] = ge;
    }

    // A launch of several requests that draft: H columns with the head, then I of prompts; a segment a slot at most.
    // few: 1: room for four segments only, 2: for eight (an empty one costs its blocks), 0: for every lane.
    cudaGraphExec_t lgraph(int H, int I, int few) {
        const int k = (((H * 2048 + I) * 3 + few) * 2 + e.beyond) * 2 + e.sampled;
        const auto it = lgraphs.find(k); if (it != lgraphs.end()) return it->second;
        const auto gt0 = clk::now();   // ENGINE_ROUNDLOG: how long a graph made on demand takes
        e.configure(H + I); e.csegs = few ? std::min(few == 1 ? 4 : 8, NLANE) : NLANE; e.ntap = 5;
        cudaGraph_t g; cudaGraphExec_t ge;
        e.tap_hook = [](void *p) { Server4 *m = (Server4 *)p; m->dr.absorb_cols(m->e.B); }; e.tap_arg = this;
        if (cgate_on) { e.cgate = cgate_dev; e.cctr = cctr_dev; }
        CK(cudaStreamBeginCapture(e.s, cudaStreamCaptureModeGlobal));
        e.picks = H > 0 && I > 0; e.chunk(H); e.picks = false;
        if (cgate_on) { q4::k4_bump<<<1, 32, 0, e.s>>>(cctr_dev); e.cgate = e.cctr = nullptr; }
        CK(cudaStreamWaitEvent(e.s, dr.jev, 0)); e.tap_hook = nullptr;
        CK(cudaStreamEndCapture(e.s, &g)); pdl_edges(g, 1, e.B, I == 0); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
        e.ntap = 0;
        { const double gm = ms(gt0, clk::now()); graph_ms += gm; if (getenv("ENGINE_ROUNDLOG")) fprintf(stderr, "[graph] lgraphs %d made in %.0f ms (%zu of them)\n", k, gm, lgraphs.size() + 1); }
        return lgraphs[k] = ge;
    }

    // ---- replies
    void post(const Run4 &r, std::string bytes, bool end) { pend.push_back(Outgoing{r.job->conn, r.job->gen, std::move(bytes), end}); }
    static void frame(std::string &o, const std::string &json) {                     // one server-sent event as an HTTP chunk
        char h[16]; snprintf(h, sizeof h, "%zx\r\n", json.size() + 8); o += h; o += "data: "; o += json; o += "\n\n\r\n";
    }
    std::string head_json(const Run4 &r) const {
        return "{\"id\":\"" + r.job->id + "\",\"object\":\"" + (r.job->chat ? (r.job->stream ? "chat.completion.chunk" : "chat.completion") : "text_completion")
               + "\",\"created\":" + std::to_string(r.job->created) + ",\"model\":\"" + MODEL + "\"";
    }
    static std::string finish_json(const char *why) { std::string o = ",\"finish_reason\":"; if (why) { o += "\""; o += why; o += "\""; } else o += "null"; return o; }
    std::string calls_json(const std::vector<ChatQ4::Call> &calls, bool stream) {
        std::string o = "\"tool_calls\":[";
        for (size_t i = 0; i < calls.size(); ++i) {
            if (i) o += ",";
            o += "{"; if (stream) o += "\"index\":" + std::to_string(i) + ",";
            o += "\"id\":\"call_" + std::to_string(++ncalls) + "\",\"type\":\"function\",\"function\":{\"name\":\""; jesc(calls[i].name, o);
            o += "\",\"arguments\":\""; jesc(calls[i].arguments, o); o += "\"}}";
        }
        return o + "]";
    }
    // One streamed piece of text on a channel (0 reasoning, 1 content).
    std::string delta_json(Run4 &r, int ch, const std::string &piece) {
        std::string o = ",\"choices\":[{\"index\":0,";
        if (!r.job->chat) { o += "\"text\":\""; jesc(piece, o); o += "\""; }
        else {
            o += "\"delta\":{"; if (r.first) o += "\"role\":\"assistant\",";
            o += ch == 0 ? "\"reasoning_content\":\"" : "\"content\":\""; jesc(piece, o); o += "\"}";
        }
        r.first = false;
        return o + finish_json(nullptr) + "}]";
    }
    std::string usage(const Run4 &r) const {
        const int p = (int)r.job->prompt.size();
        // The engine's own clock, as serve.cu gives it: time to the first token, the time the rest took, and the
        // rate over that stretch - with the drafter, the rate a socket cannot see.
        char t[160] = "";
        if (r.produced) {
            const double ttft = ms(r.t0, r.t1), rest = ms(r.t1, clk::now());
            snprintf(t, sizeof t, ",\"ttft_ms\":%.2f,\"decode_ms\":%.2f,\"tokens_per_second\":%.1f",
                     ttft, rest, r.produced > 1 && rest > 0 ? (r.produced - 1) * 1e3 / rest : 0.0);
        }
        return ",\"usage\":{\"prompt_tokens\":" + std::to_string(p) + ",\"completion_tokens\":" + std::to_string(r.produced) + ",\"total_tokens\":" + std::to_string(p + r.produced) +
            ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(r.reused) + "}" + t + "}";      // the prompt tokens not read again (Keep4)
    }
    // The leading white space of a channel is dropped (the model opens its reasoning and its answer with line ends).
    void text(Run4 &r, int ch, std::string piece) {
        if (!r.started[ch]) { size_t a = 0; while (a < piece.size() && strchr(" \n\r\t", piece[a])) ++a; piece.erase(0, a); if (piece.empty()) return; r.started[ch] = true; }
        if (piece.empty()) return;
        if (r.job->conn < 0) return;
        if (r.job->stream) { std::string o; frame(o, head_json(r) + delta_json(r, ch, piece) + "}"); post(r, std::move(o), false); }
        if (r.job->chat || !r.job->stream) r.acc[ch] += piece;
    }
    // A piece of a tool call for a streaming client (ChatQ4::CallStream): the name once, then the arguments' text.
    void call_delta(Run4 &r, bool named, const std::string &args) {
        if (!named && args.empty()) return;
        std::string o, d = ",\"choices\":[{\"index\":0,\"delta\":{"; if (r.first) d += "\"role\":\"assistant\","; r.first = false;
        d += "\"tool_calls\":[{\"index\":" + std::to_string(r.ncall - 1);
        if (named) d += ",\"id\":\"call_" + std::to_string(++ncalls) + "\",\"type\":\"function\"";
        d += ",\"function\":{"; if (named) { d += "\"name\":\""; jesc(r.call.name, d); d += "\","; } d += "\"arguments\":\""; jesc(args, d); d += "\"}}]}";
        frame(o, head_json(r) + d + finish_json(nullptr) + "}]}"); post(r, std::move(o), false);
    }
    void call_token(Run4 &r, int t) {                          // a token after the first <tool_call>
        if (!r.job->stream || !r.thought || r.job->conn < 0) return;
        std::string b, args;
        if (!r.in_call) { if (t == CO) { r.in_call = true; r.call = ChatQ4::CallStream(); r.call.tools = &r.job->tools; } return; }
        if (t == CC) { r.in_call = false; if (r.call.end(args)) ++r.nwhole; call_delta(r, false, args); return; }
        if (t == CO && r.call.state == 0) { r.call.buf.clear(); return; }   // written twice: the call begins at the last one
        tok.bytes(t, b); const bool named = r.call.push(b, args); if (named) ++r.ncall;
        call_delta(r, named, args);
    }
    void flush(Run4 &r) { std::string piece; r.u8.push("", piece, true); if (r.phase < 2) text(r, r.phase, piece); r.u8 = Utf8Stream(); }
    // The model's numbers are gone (lost_word): the client is told, and nothing that slot has kept is used again.
    void fail(Run4 &r) {
        r.finished = true; fprintf(stderr, "[serve] %s: no logit was a number after %d tokens\n", r.job->id.c_str(), r.produced);
        if (r.job->conn < 0) { printf("REQ %s: lost\n", r.job->id.c_str()); return; }
        const std::string body = "{\"error\":{\"message\":\"the model's output was not a number; the reply ends here\",\"type\":\"server_error\"}}";
        std::string o;
        if (r.job->stream) { frame(o, body); o += "0\r\n\r\n"; }
        else { char h[160]; snprintf(h, sizeof h, "HTTP/1.1 500 Internal Server Error\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: keep-alive\r\n\r\n", body.size()); o = h; o += body; }
        post(r, std::move(o), true);
    }
    void finish(Run4 &r, const char *why) {
        flush(r); r.finished = true;
        if (idlog) {                                         // ENGINE_IDLOG: a request a line, prompt and reply ids, for training the drafter
            for (int v : r.job->prompt) fprintf(idlog, "%d ", v);
            fprintf(idlog, "|"); for (int v : r.ids) fprintf(idlog, " %d", v); fprintf(idlog, "\n"); fflush(idlog);
        }
        if (r.job->conn < 0) {                               // scripted request: print the ids
            printf("REQ %s:", r.job->id.c_str()); for (int v : r.ids) printf(" %d", v); printf("\n");
            return;
        }
        // It ended while it still reasoned: what it had to say stands in its reasoning (the model now and then writes its whole
        // answer there), and the client gets that as the answer, not silence.
        if (r.job->chat && r.phase == 0 && !strcmp(why, "stop")) { std::string raw; for (int v : r.ids) if (!tok.is_special(v)) tok.bytes(v, raw); text(r, 1, raw); }
        std::vector<ChatQ4::Call> calls;
        if (r.job->chat && std::find(r.ids.begin(), r.ids.end(), CO) != r.ids.end()) {
            ChatQ4 cq(tok); ChatQ4::Reply rep;
            cq.tools = &r.job->tools; cq.parse(r.job->prefix, r.ids, rep); calls = r.called = rep.calls;   // one that is broken or cut off does not take those before it along
            if (r.ncall) { calls.clear(); if (r.nwhole && !strcmp(why, "stop")) why = "tool_calls"; }   // the client has them already
            else if (calls.empty() && r.phase == 2) {                // nothing in it is a call: the client gets the text, not silence
                std::string raw; for (size_t i = std::find(r.ids.begin(), r.ids.end(), CO) - r.ids.begin(); i < r.ids.size(); ++i) if (r.ids[i] != END) tok.bytes(r.ids[i], raw);
                text(r, 1, raw);
            }
            if (!calls.empty() && !strcmp(why, "stop")) why = "tool_calls";
        }
        std::string o;
        if (r.job->stream) {
            std::string c = ",\"choices\":[{\"index\":0,";
            if (!r.job->chat) c += "\"text\":\"\"";
            else { c += "\"delta\":{"; if (r.first) c += "\"role\":\"assistant\""; if (!calls.empty()) { if (r.first) c += ","; c += calls_json(calls, true); } c += "}"; }
            frame(o, head_json(r) + c + finish_json(why) + "}]}");
            if (r.job->usage) frame(o, head_json(r) + ",\"choices\":[]" + usage(r) + "}");
            o += "e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n";
        } else {
            if (r.job->chat) for (std::string &s : r.acc) while (!s.empty() && strchr(" \n\r\t", s.back())) s.pop_back();   // a chat reply ends without white space; a text completion is returned as it is
            std::string c = ",\"choices\":[{\"index\":0,";
            if (!r.job->chat) { c += "\"text\":\""; jesc(r.acc[1], c); c += "\""; }
            else {
                c += "\"message\":{\"role\":\"assistant\",\"content\":\""; jesc(r.acc[1], c); c += "\"";
                if (!r.acc[0].empty()) { c += ",\"reasoning_content\":\""; jesc(r.acc[0], c); c += "\""; }
                if (!calls.empty()) c += "," + calls_json(calls, false);
                c += "}";
            }
            const std::string body = head_json(r) + c + finish_json(why) + "}]" + usage(r) + "}";
            char h[160]; snprintf(h, sizeof h, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: keep-alive\r\n\r\n", body.size());
            o = h; o += body;
        }
        post(r, std::move(o), true);
    }

    // One generated token of a request. limit: it is the last one the request may have. True if the request ended.
    // ROOM FOR THE ANSWER. A model that reasons until its tokens are gone has answered nothing. While a chat reply still
    // reasons when ENGINE_RESERVE tokens are left (default 1,024, never more than ENGINE_RESERVE_SHARE per cent, 50, of what it may
    // write; 0: off), its reasoning is closed there: ENGINE_RESERVE_SAY, if set, and </think> in place of the model's
    // picks. It is the token's number that decides, so the reply is the same drafted, stepped or beside others.
    int reserve = getenv("ENGINE_RESERVE") ? std::max(0, atoi(getenv("ENGINE_RESERVE"))) : 1024, rshare = getenv("ENGINE_RESERVE_SHARE") ? std::min(std::max(atoi(getenv("ENGINE_RESERVE_SHARE")), 0), 90) : 50;
    std::vector<int> closing; long long nclosed = 0;
    void answer_at(Run4 &r) const {
        const int most = std::min(r.job->max_tokens, room(r.slot) - (int)r.job->prompt.size() + 1), keep = (int)std::min<long long>(reserve, (long long)most * rshare / 100);
        const int at = most - keep - (int)closing.size();
        if (r.phase == 0 && !r.job->ignore_eos && keep > 0 && at > 0) r.cut = at;
    }
    int settle(Run4 &r, int t) {                               // the token that follows, given the device's pick
        if (r.cut < 0 || r.phase != 0 || r.produced < r.cut) return t;
        if (r.produced == r.cut) ++nclosed;
        return closing[r.produced - r.cut];
    }
    bool token(const std::shared_ptr<Run4> &rp, int t, bool limit) {
        Run4 &r = *rp; std::string tb, piece;
        if (!t && *lost) {
            *lost = 0; keeps[r.slot].ok = false; if (axb == r.slot) ax.ok = false;
            fail(r); if (slots[r.slot].run == rp) slots[r.slot].run.reset(); return true;
        }
        if (!r.produced) { r.t1 = clk::now(); r.job->token = r.t1; if (stamps) stjob = r.job; }
        ++r.produced; ++ntok; r.ids.push_back(t);
        const bool eos = !r.job->ignore_eos && (tok.is_eos(t) || t == END);
        if (!eos) {
            if (r.job->chat && r.phase == 2) call_token(r, t);
            else if (r.job->chat && (t == TC || t == CO)) { flush(r); if (t == TC) r.thought = true; r.phase = t == TC ? 1 : 2; if (t == CO) call_token(r, t); }
            else if (r.phase < 2) {
                if (!tok.is_special(t)) tok.bytes(t, tb);
                r.u8.push(tb, piece);
                text(r, r.phase, piece);
            }
        }
        const char *why = eos ? "stop" : limit ? "length" : nullptr;
        if (why) { finish(r, why); if (ax.state && r.job->chat && r.job->images.empty() && r.job->conn >= 0) said = rp; if (slots[r.slot].run == rp) slots[r.slot].run.reset(); }
        return why != nullptr;
    }
    void send() {
        if (pend.empty()) return;
        if (stjob) { stjob->sent = clk::now(); stjob.reset(); }
        { std::lock_guard<std::mutex> g(sh.mx); for (Outgoing &o : pend) sh.out.push_back(std::move(o)); }
        pend.clear(); sh.wake();
    }
    // The picks of the finished step.
    void process() {
        for (int j = 0; j < (int)cur.size(); ++j) {
            const int b = cur[j]; int t = mail_tok[16 + j]; lastpick[b] = t;
            std::shared_ptr<Run4> rp; rp.swap(emit[b]);
            if (!rp) continue;
            Run4 &r = *rp;
            if (r.finished) continue;
            if (r.job->cancelled) { r.finished = true; if (slots[r.slot].run == rp) slots[r.slot].run.reset(); continue; }
            if (const int u = settle(r, t); u != t) { t = lastpick[b] = u; if (slots[b].run == rp) slots[b].force = u; }
            token(rp, t, r.closing && r.produced + 1 == r.scheduled);
        }
    }

    // One launch for the only request there is. While its prompt lasts: prompt columns, as wide as the prepared
    // widths take, each position's taps absorbed into the drafter's context. Then blocks: the settled token and up
    // to DW - 1 guesses behind it in one launch with the head on every column; a guess holds while the target picks
    // it, and the pick after the last one that held is the target's own, so the reply is what the steps would have
    // given. leave: another request is waiting - one certain column, committed, and the scheduler has the slot
    // back with the device state where a step expects it.
    void solo_round(bool leave) {
        using namespace q4;
        const int b = solo; Slot4 &s = slots[b]; const std::shared_ptr<Run4> rp = s.run; Run4 &r = *rp;
        // A text the drafter cannot call costs more drafted than plain: a round is a proposal and a launch, about one and
        // a half steps, for one token and a guess that fails. Every 32 rounds the tokens they gave are held against
        // what steps would have given in the same time (ENGINE_STEPMS a token); behind that twice in a row, the request leaves the
        // drafter for the rest of its reply. It never comes back: the steps do not feed the drafter's context.
        if (wrounds >= 32) { wfail = wtok * stepms < wms ? wfail + 1 : 0; if (wfail >= 2) giveup = true; wrounds = 0; wtok = 0; wms = 0; }
        if (giveup && s.fed >= (int)r.job->prompt.size() - 1) { leave = true; ++ngiveup; }
        const auto w0 = clk::now(); const long long tok0 = ntok;
        struct Tally { Server4 *sv; clk::time_point a; long long t0; bool on; ~Tally() { if (!on) return; sv->wms += ms(a, clk::now()); sv->wtok += (double)(sv->ntok - t0); ++sv->wrounds; } } tally{this, w0, tok0, s.fed >= (int)r.job->prompt.size() - 1};
        const std::vector<int> &p = r.job->prompt; const int np = (int)p.size();
        if (s.pos == 0) {                                    // the state a new sequence must not inherit
            std::vector<C4> rc(Bmax, C4{0, 0}); rc[b].flags = 1;
            CK(cudaMemcpy(rst_dev, rc.data(), Bmax * sizeof(C4), cudaMemcpyHostToDevice));
            k4s_reset<<<n_reset * 32, 256, 0, e.s>>>(tab_dev, rst_dev, Bmax, 32);
            s.held = 0; dr.nctx = 0; dr.hot_reset(); tailed = false; giveup = false; wfail = 0; wrounds = 0; wtok = 0; wms = 0;
        } else if (s.resumed) {                              // its state is back already (launch); the drafter's here
            dr.keep(s.from->dr, false, s.lane, s.pos); dr.nctx = s.pos;
            s.held = 0; tailed = false; giveup = false; wfail = 0; wrounds = 0; wtok = 0; wms = 0;
        }
        if (s.fed < np - 1) propat = -1;
        s.resumed = false;
        // A launch reads its columns, segments and rows from host memory WHEN IT RUNS, not when it is queued, and a
        // prompt launch is queued without being waited for - the first one behind the reset above, which takes a
        // while. Rewriting those lists for the next launch before it had run gave it cleared columns: the prompt's
        // first launch did nothing and the reply was the model's without its prompt. It showed only on a prompt seen
        // before - the first time, fetching its rows from the mapped table is slow enough to hide it.
        CK(cudaStreamSynchronize(e.s)); if (!r.produced) stamp(r, "round");
        const Pre had = pre; pre.b = -1; ++nsolo; bool used = false;
        if (s.fed < np - 1) {
            const int hold = leave ? 0 : past_mark(s); int left = hold ? np - 1 - s.fed : left_of(s); if (r.quiet) left = std::min(left, AHEADW);
            // The end of a prompt, read in one launch, is read with its last token, and the first token of the reply is that launch's
            // pick: it does not wait for a launch of its own, nor for the drafter. ENGINE_FIRST=0: off.
            bool last = firstq && dr.many() && s.fed + left == np - 1 && left + 1 <= LASTW && !leave; if (last) ++left;
            const int T = pwidth(left, !hold), n = std::min(left, T); last = last && n == left;
            const bool see = np - 1 - (s.pos + n) < D_WINDOW, ab = see && dr.many();
            int set = 0;                                     // the host's lists this launch reads (ENGINE_PREFILL2)
            if (had.b == b && had.run == &r && had.fed == s.fed && had.pos == s.pos && had.n == n && had.T == T && had.ab == ab && had.last == last && had.lane == s.lane) {
                set = had.set; e.hh[2 * b] = had.h1; e.hh[2 * b + 1] = had.h2; ++npre; used = true;   // written while the launch before ran
            } else {
                e.chunk_clear(); e.chunk_seg(0, b, s.pos, p.data() + s.fed, n, 0, s.p1, s.p2, 0); if (hold) e.chunk_hold(0, hold);
                if (ab) for (int i = 0; i < T; ++i) dr.hlane[i] = i >= n ? -1 : i < n - dWIN ? -2 : s.lane;
            }
            if (had.b >= 0 && !used) pre_drop("the round is not the one it was written for");
            if (!r.produced) stamp(r, "seg");
            e.beyond = reach(s.pos, T); e.sampled = r.job->sp.temp > 0.0f; moved(b);
            const cudaGraphExec_t ge = sgraph(T, false, ab, last); if (pre2) bind(ge, set); CK(cudaGraphLaunch(ge, e.s));
            send();                                          // what an earlier request left, if anything
            if (copymin > 0) r.copy.index([&](int i) { return p[i]; }, s.fed + n);
            // The drafter sees the last D_WINDOW positions: those of a long prompt that will have left its window when it
            // first proposes are not given to it.
            if (see && !ab) dr.absorb(n, T, s.pos); else dr.nctx = s.pos + n;
            tailed = false;
            for (int i = 0; i < n; ++i) { s.p2 = s.p1; s.p1 = p[s.fed + i]; }
            s.fed += n; s.pos += n; nprompt += n; if (!hold) keep_here(b, true);
            // ENGINE_PREFILL2: the next launch's columns and rows, into the other set while this one runs, reckoned as the next round
            // will (it checks; another request coming may change them). Not behind a launch that reads dr.hlane or is
            // followed by the drafter's absorb: only the lists of the next launch are written here.
            if (pre2 && !last && !leave && !see && s.fed < np - 1) {
                // WDDM keeps what was launched in a batch until something hands it over: the launch above would wait for this.
                if (const cudaError_t q = cudaStreamQuery(e.s); q != cudaErrorNotReady) CK(q);
                const int hold2 = past_mark(s); int left2 = hold2 ? np - 1 - s.fed : left_of(s); if (r.quiet) left2 = std::min(left2, AHEADW);
                bool last2 = firstq && dr.many() && s.fed + left2 == np - 1 && left2 + 1 <= LASTW; if (last2) ++left2;
                const int T2 = pwidth(left2, !hold2), n2 = std::min(left2, T2), o = 1 - set; last2 = last2 && n2 == left2;
                const bool ab2 = np - 1 - (s.pos + n2) < D_WINDOW && dr.many();
                const int h1 = e.hh[2 * b], h2 = e.hh[2 * b + 1];
                e.chunk_use(o); e.chunk_clear(); e.chunk_seg(0, b, s.pos, p.data() + s.fed, n2, 0, s.p1, s.p2, 0); if (hold2) e.chunk_hold(0, hold2); e.chunk_use(0);
                if (ab2) for (int i = 0; i < T2; ++i) dr.hlane[i] = i >= n2 ? -1 : i < n2 - dWIN ? -2 : s.lane;
                pre = Pre{b, s.fed, s.pos, n2, T2, o, s.lane, e.hh[2 * b], e.hh[2 * b + 1], ab2, last2, &r}; ++nprew;
                e.hh[2 * b] = h1; e.hh[2 * b + 1] = h2;
                if (!r.produced) stamp(r, "ahead");
            }
            if (last) {
                --nprompt; CK(cudaStreamSynchronize(e.s)); s.held = 0; s.prop = -1; ++sblocks;
                const int pk = e.hpick[0], t = settle(r, pk); lastpick[b] = t; r.scheduled = 1;
                if (dlog) { fprintf(dlog, "F %lld %d %d\n", r.seq, s.pos, t); fflush(dlog); }
                gslot = b; gbase = (s.pos - hold) / GG * GG; gnext = s.pos; const int lane = s.lane;
                if (token(rp, t, r.job->max_tokens == 1 || s.pos == this->room(r.slot))) { if (hold && t) keep_at(b, rp, lane, true); solo = -1; return; }   // t = 0: no logit was a number
                if (t != pk) s.force = t;
                stamp(r, "token"); send(); first_out(r);
                if (hold) keep_at(b, rp, lane, true);        // behind the token: it does not wait for the copy
                dr.propose(t); propat = s.pos;               // the next round finds its guesses there
                return;
            }
            if (leave) { CK(cudaStreamSynchronize(e.s)); solo = s.lane = -1; }   // a prompt launch commits: nothing to hand over
            return;
        }
        e.chunk_clear();
        int col[16], ng = 0;
        col[0] = s.fed < np ? p[s.fed] : lastpick[b]; s.force = -1;
        const int room = std::min(this->room(r.slot) - s.pos - 1, r.job->max_tokens - r.produced - 1);   // columns after the first that could still count
        // The first token is not kept waiting for the drafter: its launch has one column and nothing guessed, and it is sent as soon
        // as that launch is done, with the drafter's work already queued behind it. ENGINE_FIRST=0: as every other round.
        const bool quick = firstq && !r.produced && !leave && !tailed;
        const auto at = [&](int i) { return i < np ? p[i] : r.ids[i - np]; }; const int L = np + (int)r.ids.size();
        int cp[16], nc = 0, dg[q4::dBLOCK], nd = 0; bool copied = false;   // the copy and the drafter's block (hpick is written anew behind the launch)
        float dcf[q4::dBLOCK] = {};                          // ENGINE_DRAFTLOG: this block's shares, kept before the tail proposes the next one into hconf
        int dcand[q4::dBLOCK * q4::dTOPK]; bool proposed = false;   // and its candidates
        if (!leave && room > 0 && !quick) {
            if (!tailed && propat != s.pos) { dr.propose(col[0]); CK(cudaStreamSynchronize(e.s)); }   // else the last round's tail proposed from this token
            float sure = 1.0f;                               // as wide as the guesses are sure: a column costs, a launch costs more
            for (int i = 1; i < DW && i <= room; ++i) { if ((sure *= dr.hconf[i]) < dthr) break; dg[nd++] = dr.hpick[i]; }
            if (dlog) { for (int i = 1; i < DW; ++i) dcf[i] = dr.hconf[i]; dr.snap(dcand, dlog_mark); proposed = true; }
            if (copymin > 0 && at(L - 1) == col[0]) {
                int len; const int j = r.copy.find(at, L, len);
                int cw = copywide > DW && len >= copywlen ? copywide : DW;   // columns the copy may fill
                if (cw > DW) { const int fit = gslot == b && gnext == s.pos ? std::min(GLOG - (s.pos - gbase), GLOG - DW + (s.pos + 1) / GG * GG - s.pos) : DW; if (fit < cw) { cw = std::max(fit, DW); ++nlogcap; } }
                if (len >= copymin) while (nc < cw - 1 && nc < room && j + 1 + nc < L) { cp[nc] = at(j + 1 + nc); ++nc; }
                copied = nc && r.copy_score >= (len >= copysure ? 0.0f : copyneed);
            }
            ng = copied ? nc : nd; std::copy(copied ? cp : dg, (copied ? cp : dg) + ng, col + 1);
        }
        propat = -1;
        const int T = 1 + ng;
        e.rows_later = cgate_on;
        e.chunk_seg(0, b, s.pos, col, 1 + ng, 0, s.p1, s.p2, 1);
        e.rows_later = false;
        e.chunk_draft(0, s.held, ng == 0, s.lane);                     // nothing guessed: every column is certain, so commit
        dr.tail_ctl(T, s.pos, col, ng, !leave);              // before the launch: its absorb branch reads them
        e.beyond = reach(s.pos, T); e.sampled = r.job->sp.temp > 0.0f; moved(b); CK(cudaGraphLaunch(sgraph(T, true), e.s));
        if (cgate_on) {                                      // the rows behind the launch, then its gate
            e.seg_rows(0, col, 1 + ng, s.p1, s.p2);
            _mm_sfence(); *(volatile int *)cgate_host = (int)++nchunk;
        }
        // The rest of the round behind the launch, one wait for both: every column absorbed, what held counted on
        // the device, the next block proposed from the pick after it (Drafter::tail).
        if (quick) CK(cudaEventRecord(fdone, e.s));
        tailed = !leave && dr.tail(T, T, s.pos, col, ng);
        send();                                              // the last round's text, while this one runs
        if (copymin > 0 && !leave) r.copy.index(at, L - 1);   // a prompt whose beginning was kept is indexed here, behind the first launch
        if (quick && tailed) { while (cudaEventQuery(fdone) == cudaErrorNotReady) _mm_pause(); CK(cudaGetLastError()); loose = true; }   // launch() waits for the rest before anything else is written or read
        else CK(cudaStreamSynchronize(e.s));
        const bool first = !r.produced; int k = 0; while (k < ng && e.hpick[k] == col[1 + k]) ++k;
        if (nc) {                                            // both blocks against what came: the k that held and the pick after them
            const auto held = [&](const int *g, int n) { int i = 0; while (i < n && i <= k && g[i] == e.hpick[i]) ++i; return i; };
            const int nb = std::min(nc, DW - 1), hc = std::min(held(cp, nc), nb + 1), hd = held(dg, nd); r.copy_score = 0.8f * r.copy_score + 1.4f * (hc - hd) - 0.31f * (nb - nd);   // ms: a token of a reply, a column of a launch
            if (copied) { ++ncopy; copyg += ng; copyc += k; copyless += hd > hc; if (ng > DW - 1) { ++nwide; wideg += ng; widec += k; } }
        }
        if (tailed) { dr.nctx = s.pos + k + 1; s.held = ng ? k + 1 : 0; sguess += ng; sconf += k; }
        else if (ng) { dr.absorb(k + 1, T, s.pos); s.held = k + 1; sguess += ng; sconf += k; }
        else { if (!leave) dr.absorb(1, T, s.pos); s.held = 0; }
        if (!leave) ++sblocks;
        const int dpos = s.pos;                              // ENGINE_DRAFTLOG: the line is written once the round's tokens are given (gave)
        const auto gave = [&](int n) {
            if (!dlog) return;
            int miss = -1, rank = -1, hot = -1;
            if (k < ng) {
                miss = e.hpick[k]; hot = dlog_mark.empty() ? 1 : miss >= 0 && miss / 16 < (int)dlog_mark.size() && dlog_mark[miss / 16] ? 1 : 0;
                for (int c = 0; c < q4::dTOPK; ++c) if (dcand[(k + 1) * q4::dTOPK + c] == miss) { rank = c; break; }
            }
            fprintf(dlog, "D %lld %d %c %d %d %d %d %d %d", r.seq, dpos, copied ? 'c' : proposed ? 'd' : 'p', ng, k, n, miss, rank, hot);
            for (int i = 1; i <= ng; ++i) fprintf(dlog, " %d", col[i]);
            fprintf(dlog, " %d", nd); for (int i = 0; i < nd; ++i) fprintf(dlog, " %d", dg[i]); for (int i = 0; i < nd; ++i) fprintf(dlog, " %.4f", dcf[1 + i]);
            fprintf(dlog, "\n"); fflush(dlog);
        };
        s.fed = np;
        gslot = b; gbase = (s.pos + (ng > 0)) / GG * GG; gnext = s.pos + k + 1;
        for (int i = 0; i <= k; ++i) {
            const int pk = i < k ? col[1 + i] : e.hpick[k], t = settle(r, pk);
            s.p2 = s.p1; s.p1 = col[i]; ++s.pos; lastpick[b] = t;
            r.scheduled = r.produced + 1;
            if (token(rp, t, r.produced + 1 == r.job->max_tokens || s.pos == this->room(r.slot))) { gave(i + 1); solo = -1; return; }
            if (t != pk) {                                       // the columns behind it read another token: they do not hold, and the next block was proposed for another
                s.force = t; if (ng) s.held = i + 1; tailed = false; dr.nctx = s.pos; gave(i + 1); break;
            }
            if (i == k) gave(k + 1);
        }
        if (first) { stamp(r, "token"); send(); first_out(r); }
        if (leave) solo = s.lane = -1;
        s.prop = tailed ? 0 : -1;
    }

    // One launch for the only request there is, drafted by the MTP head (ENGINE_MTP). While its prompt lasts: prompt
    // columns, as wide as the prepared widths take, and behind each launch the head's catch-up over them (its keys and
    // values of those positions). Then rounds: the settled token and the head's K guesses in one launch with the head
    // on every column, what held counted as solo_round does, and the head's next K guesses from the columns that held.
    // A request joins only from its start (or a kept state: the head's keys of that slot are then whatever its last
    // conversation left, which costs guesses and never a token). leave: another request is waiting - one certain
    // column, committed, and the slot goes back to the steps for the rest of its reply.
    void mtp_round(bool leave) {
        using namespace q4;
        const int b = solo; Slot4 &s = slots[b]; const std::shared_ptr<Run4> rp = s.run; Run4 &r = *rp;
        const std::vector<int> &p = r.job->prompt; const int np = (int)p.size();
        if (s.pos == 0) {                                    // the state a new sequence must not inherit
            std::vector<C4> rc(Bmax, C4{0, 0}); rc[b].flags = 1;
            CK(cudaMemcpy(rst_dev, rc.data(), Bmax * sizeof(C4), cudaMemcpyHostToDevice));
            k4s_reset<<<n_reset * 32, 256, 0, e.s>>>(tab_dev, rst_dev, Bmax, 32);
            s.held = 0; mt.hot_reset(); mt_have = false;
        } else if (s.resumed) { s.held = 0; mt_have = false; }
        s.resumed = false;
        CK(cudaStreamSynchronize(e.s)); if (!r.produced) stamp(r, "round");   // the lists of the launch before are read when it runs (solo_round)
        e.chunk_clear(); ++nsolo;
        if (s.fed < np - 1) {
            int left = left_of(s); if (r.quiet) left = std::min(left, AHEADW);
            const int T = pwidth(left, true);
            const int n = std::min(left, T);
            e.chunk_seg(0, b, s.pos, p.data() + s.fed, n, 0, s.p1, s.p2, 0);
            e.beyond = reach(s.pos, T); e.sampled = r.job->sp.temp > 0.0f; moved(b); { const cudaGraphExec_t ge = sgraph(T, false, false, false, true); if (pre2) bind(ge, 0); CK(cudaGraphLaunch(ge, e.s)); }   // set 0: a prompt graph may last have read set 1 (ENGINE_PREFILL2)
            send();
            if (copymin > 0) r.copy.index([&](int i) { return p[i]; }, s.fed + n);
            const int B0 = e.B; e.configure(T); const bool h16 = e.hsw(); e.configure(B0);
            CK(cudaStreamSynchronize(e.s)); mt.prompt(b, s.pos, n, p.data() + s.fed + 1, h16);
            for (int i = 0; i < n; ++i) { s.p2 = s.p1; s.p1 = p[s.fed + i]; }
            s.fed += n; s.pos += n; nprompt += n; keep_here(b, false);
            if (leave) solo = s.lane = -1;                   // a prompt launch commits: nothing to hand over
            return;
        }
        int col[16], ng = 0;
        col[0] = s.fed < np ? p[s.fed] : lastpick[b]; s.force = -1;
        const int room = std::min(this->room(r.slot) - s.pos - 1, r.job->max_tokens - r.produced - 1);   // columns after the first that could still count
        if (!leave && room > 0 && mt_have) for (int i = 0; i < MK && i < room; ++i) col[1 + ng++] = mt.hg[i];
        const int T = 1 + ng, pos0 = s.pos;
        e.rows_later = cgate_on;
        e.chunk_seg(0, b, s.pos, col, T, 0, s.p1, s.p2, 1);
        e.rows_later = false;
        e.chunk_draft(0, s.held, ng == 0, 0);                // nothing guessed: every column is certain, so commit
        e.beyond = reach(s.pos, T); e.sampled = r.job->sp.temp > 0.0f; moved(b); CK(cudaGraphLaunch(sgraph(T, true, false, false, true), e.s));
        if (cgate_on) {                                      // the rows behind the launch, then its gate
            e.seg_rows(0, col, T, s.p1, s.p2);
            _mm_sfence(); *(volatile int *)cgate_host = (int)++nchunk;
        }
        send();                                              // the last round's text, while this one runs
        CK(cudaStreamSynchronize(e.s));
        const bool first = !r.produced; int k = 0; while (k < ng && e.hpick[k] == col[1 + k]) ++k;
        s.held = ng ? k + 1 : 0; if (ng) { sguess += ng; sconf += k; }
        if (!leave) ++sblocks;
        if (ng && dlog) { fprintf(dlog, "M %lld %d %d %d\n", r.seq, pos0, ng, k); fflush(dlog); }   // ENGINE_DRAFTLOG: a round of the head
        s.fed = np; const int bonus = e.hpick[k]; bool kept = true;
        for (int i = 0; i <= k; ++i) {
            const int pk = i < k ? col[1 + i] : e.hpick[k], t = settle(r, pk);
            s.p2 = s.p1; s.p1 = col[i]; ++s.pos; lastpick[b] = t;
            r.scheduled = r.produced + 1;
            if (token(rp, t, r.produced + 1 == r.job->max_tokens || s.pos == this->room(r.slot))) { solo = -1; mt_have = false; return; }
            if (t != pk) { s.force = t; if (ng) s.held = i + 1; kept = false; break; }   // the columns behind it read another token: no guesses for it
        }
        if (first) { stamp(r, "token"); send(); first_out(r); }
        // The head's next guesses, from what this launch settled. A token set aside (settle) leaves the head without them.
        mt_have = false;
        if (!leave && kept) { mt.round(b, pos0, col, k, bonus); mt_have = true; }
        if (leave) solo = s.lane = -1;
    }

    // SEVERAL REQUESTS THAT DRAFT. One launch has a segment for each of them: the settled token and the guesses the
    // drafter is sure enough of, or, while its prompt lasts, prompt columns. Behind the launch, unwaited for, the
    // device counts what held of each and the drafter proposes every one's next block in one batch; one wait a round.
    // A request without a lane (it came while there were none, or gave up) goes along with its one certain column.
    // leave: more requests than lanes - those whose guesses wait in a log read one certain column, alone, and after it
    // their states are where steps expect them.
    void lane_round(bool leave) {
        using namespace q4;
        // A column costs less the wider the round is: a guess pays from 0.4 with more than eight at work, from 0.5 with fewer (lthrw; ENGINE_LTHR sets both).
        int work = 0; for (int b = 0; b < Bmax; ++b) work += slots[b].run && !(leave && slots[b].lane < 0); const float thr = work > 8 ? lthrw : lthr;
        struct Dec { int b, col, ng, t[dBLOCK]; bool out; float p[dBLOCK]; }; std::vector<Dec> dec; std::vector<int> pen, rst; int want = 0, H = 0;
        const int far0 = top(); const bool draws = drawing();
        for (int b = 0; b < Bmax; ++b) {
            Slot4 &s = slots[b]; if (!s.run || (leave && s.lane < 0)) continue;
            if (s.resumed && s.lane >= 0) dr.keep(s.from->dr, false, s.lane, s.pos, false);
            s.resumed = false; if (s.pos == 0) rst.push_back(b);
            if (pending(s)) { want += (int)s.run->job->prompt.size() - s.fed; pen.push_back(b); continue; }
            Dec d{b, 0, 0, {}, true, {}}; const std::vector<int> &p = s.run->job->prompt; const int np = (int)p.size();
            d.t[0] = s.fed < np ? p[s.fed] : lastpick[b]; d.out = s.fed + 1 >= np; s.force = -1;
            if (!leave && s.lane >= 0 && s.prop >= 0) {
                const int room = std::min(this->room(b) - s.pos - 1, s.run->job->max_tokens - s.run->produced - 1); float sure = 1.0f;
                for (int i = 1; i < DW && i <= room; ++i) { if ((sure *= dr.hconf[s.prop * dBLOCK + i]) < thr) break; d.t[++d.ng] = dr.hpick[s.prop * dBLOCK + i]; d.p[d.ng] = sure; }
            }
            d.col = H; H += 1 + d.ng; dec.push_back(d);
        }
        CK(cudaStreamSynchronize(e.s)); e.chunk_clear(); ++nlane;
        if (dr.nswaps) { int v = 0; for (const Slot4 &s : slots) if (s.run && s.lane >= 0) v += has_tools(*s.run->job) ? 1 : -1; if (v) dr.wear(v > 0); }
        int HH = 0, I = 0;
        int few = dec.size() + pen.size() <= 4 ? 1 : dec.size() + pen.size() <= 8 && !lcols[2].empty() ? 2 : 0;
        // MANY NEW ONES AT ONCE (one for every ENGINE_LWK that answer, and more prompt than one launch of CH reads): one wide launch reads them, and
        // those that answer send their certain token along without guesses. 32 short prompts took twenty launches.
        int wide = 0;
        if (!lwide.empty() && want > CH && pen.size() * lwk >= dec.size() && dec.size() <= 32) {
            wide = lwide.back(); for (int v : lwide) if (v - 32 >= want) { wide = v; break; }
            H = 0; for (Dec &d : dec) { d.ng = 0; d.col = H++; } few = 0;
        }
        // NOT JUST PAST A STEP. A launch of 10 columns takes a fifth longer than one of 8, and one of 18 a tenth longer than one of 16: the kernels
        // for few columns end there. With up to eight at work the weakest guesses are left out when the round then gives more tokens a millisecond.
        if (stairs && pen.empty() && !leave && !draws && few && H > (int)dec.size()) {
            struct G { float p; int d; }; std::vector<G> gs; for (size_t k = 0; k < dec.size(); ++k) for (int i = 1; i <= dec[k].ng; ++i) gs.push_back({dec[k].p[i], (int)k});
            std::stable_sort(gs.begin(), gs.end(), [](const G &x, const G &y) { return x.p > y.p; });   // a block's shares fall, so what is kept is its beginning
            const auto ms = [&](int c) { for (int v : lcols[few]) if (v >= c) return lcost(v, (int)dec.size()); return lcost(lcols[few].back(), (int)dec.size()); };
            const int n = (int)dec.size(); float e1 = (float)n, best = e1 / ms(n); int keep = 0;
            for (int m = 1; m <= (int)gs.size(); ++m) { e1 += held(gs[m - 1].p); const float v = e1 / ms(n + m); if (v >= best) { best = v; keep = m; } }
            if (keep < (int)gs.size()) { for (Dec &d : dec) d.ng = 0; for (int m = 0; m < keep; ++m) ++dec[gs[m].d].ng; H = 0; for (Dec &d : dec) { d.col = H; H += 1 + d.ng; } }
        }
        // A PROMPT'S LAST TOKEN IS READ WITH THE REST OF IT, and its reply's first token is this launch's pick, not the next one's: the head
        // reads the column in a row of its own behind the writers' (Engine4::chunk_pick). ENGINE_LPICK=0: the next launch settles it.
        // THE SHORTEST FIRST: the launch reads as many prompts to their end as it has room for, where an equal share each had them all done
        // at the same late time. The one that has waited longest gets its equal share whatever the others are (eldest). ENGINE_SJF=0: equal shares.
        const auto rest = [&](int b) { return (int)slots[b].run->job->prompt.size() - slots[b].fed; }; int ask = 0, eldest = -1;
        if (sjf && !leave) {
            std::stable_sort(pen.begin(), pen.end(), [&](int x, int y) { return rest(x) < rest(y); });
            for (size_t k = 0; k < pen.size(); ++k) if (eldest < 0 || slots[pen[k]].run->t0 < slots[pen[eldest]].run->t0) eldest = (int)k;
        }
        if (lpick && !leave && firstq) {                     // how many of them can end in it
            int room = wide ? wide - 32 : CH; if (sjf) { for (int b : pen) { if ((room -= rest(b)) < 0) break; ++ask; } } else ask = (int)pen.size();
        }
        const int widest = pen.empty() ? lcols[few].back() : 0;
        for (int v : pen.empty() ? lcols[few] : lheads[few]) { if (pen.empty() && draws && few != 1 && v < widest && std::find(lfew.begin(), lfew.end(), v) == lfew.end()) continue; if (v >= H) HH = v; if (v >= H + ask) break; }
        if (wide) HH = dec.empty() && !ask ? 0 : 32;
        const int own = std::min(ask, HH - H);               // rows the head has for them
        if (!pen.empty()) I = wide ? wide - HH : HH - H - own + std::min(32, CH) >= want ? std::min(32, CH) : CH;
        const int T = HH + I; for (int i = 0; i < T; ++i) dr.hlane[i] = -1;
        int seg = 0, Q = 0; DRound &R = *dr.hround; e.rows_later = cgate_on;
        for (const Dec &d : dec) {
            Slot4 &s = slots[d.b];
            e.chunk_seg(seg, d.b, s.pos, d.t, 1 + d.ng, d.col, s.p1, s.p2, 1);
            if (s.lane >= 0) e.chunk_draft(seg, s.held, d.ng == 0, s.lane);
            s.prop = -1; ++seg;
            if (s.lane < 0 || leave) continue;
            for (int i = 0; i <= d.ng; ++i) dr.hlane[d.col + i] = s.lane;
            R.lane[Q] = s.lane; R.pos[Q] = s.pos; R.col[Q] = d.col; R.k[Q] = d.ng; for (int i = 0; i <= d.ng; ++i) R.tok[Q][i] = d.t[i];
            s.prop = Q++;
        }
        struct Put { int b, col, n, p1, p2, from, past, row; }; std::vector<Put> put; int col = H + own, spare = T - H - own;
        if (!pen.empty()) {
            const int per = std::max(1, spare / (int)pen.size()); std::vector<int> take(pen.size()), hold(pen.size());
            const auto to_read = [&](size_t k) { const Slot4 &s = slots[pen[k]]; return (hold[k] || s.mark <= s.fed ? (int)s.run->job->prompt.size() - ((int)k >= own) : s.mark) - s.fed; };
            for (size_t k = 0; k < pen.size(); ++k) hold[k] = leave ? 0 : std::max(0, past_mark(slots[pen[k]]) - ((int)k >= own));   // how far the mark is from this launch's end; without a row for it the last token is the next launch's
            if (eldest >= 0) { take[eldest] = std::min({to_read(eldest), per, spare}); spare -= take[eldest]; }
            else for (size_t k = 0; k < pen.size(); ++k) { take[k] = std::min({to_read(k), per, spare}); spare -= take[k]; }
            for (size_t k = 0; k < pen.size() && spare > 0; ++k) { const int more = std::min(to_read(k) - take[k], spare); take[k] += more; spare -= more; }
            for (size_t k = 0; k < pen.size(); ++k) {
                const int b = pen[k]; Slot4 &s = slots[b]; int n = take[k], past = n == to_read(k) ? hold[k] : 0;
                if (hold[k] && !past && s.fed + n > s.mark) n = s.mark - s.fed;   // not to the end: stop at the mark as before
                if (n <= 0) continue;
                const std::vector<int> &p = s.run->job->prompt; const int np = (int)p.size();
                e.chunk_seg(seg++, b, s.pos, p.data() + s.fed, n, col, s.p1, s.p2, 0);
                const int row = s.fed + n == np ? H + (int)k : -1;
                if (past) e.chunk_hold(seg - 1, past); if (row >= 0) e.chunk_pick(seg - 1, row);
                put.push_back(Put{b, col, n, s.p1, s.p2, s.fed, past, row}); s.prop = -1;
                if (s.lane >= 0 && np - 1 - (s.pos + n) < D_WINDOW) for (int i = 0; i < n; ++i) dr.hlane[col + i] = s.lane;
                for (int i = 0; i < n; ++i) { s.p2 = s.p1; s.p1 = p[s.fed + i]; }
                s.fed += n; s.pos += n; col += n; nprompt += n;
                if (s.lane >= 0 && row >= 0) { R.lane[Q] = s.lane; R.pos[Q] = np - 1; R.col[Q] = row; R.k[Q] = 0; R.tok[Q][0] = p[np - 1]; s.prop = Q++; }
                else if (s.lane >= 0 && !leave && s.fed == np - 1) { R.lane[Q] = s.lane; R.pos[Q] = s.pos; R.col[Q] = 0; R.k[Q] = -1; R.tok[Q][0] = p[np - 1]; s.prop = Q++; }
            }
        }
        e.rows_later = false;
        if (!rst.empty()) {                                  // the state a new sequence must not inherit
            std::vector<C4> rc(Bmax, C4{0, 0}); for (int b : rst) rc[b].flags = 1;
            CK(cudaMemcpy(rst_dev, rc.data(), Bmax * sizeof(C4), cudaMemcpyHostToDevice));
            k4s_reset<<<n_reset * 32, 256, 0, e.s>>>(tab_dev, rst_dev, Bmax, 32);
        }
        for (const Dec &d : dec) moved(d.b); for (int b : pen) moved(b);
        e.beyond = reach(far0, T); e.sampled = draws; CK(cudaGraphLaunch(lgraph(HH, I, few), e.s));
        if (cgate_on) {                                      // the rows behind the launch, then its gate
            for (const Dec &d : dec) e.seg_rows(d.col, d.t, 1 + d.ng, slots[d.b].p1, slots[d.b].p2);
            for (const Put &u : put) e.seg_rows(u.col, slots[u.b].run->job->prompt.data() + u.from, u.n, u.p1, u.p2);
            _mm_sfence(); *(volatile int *)cgate_host = (int)++nchunk;
        }
        if (Q) dr.tail_many(Q);
        send();                                              // the last round's text, while this one runs
        for (const Put &u : put) if (u.past) keep_at(u.b, slots[u.b].run, slots[u.b].lane, slots[u.b].lane >= 0); else keep_here(u.b, slots[u.b].lane >= 0);
        CK(cudaStreamSynchronize(e.s));
        for (const Dec &d : dec) {
            Slot4 &s = slots[d.b]; const std::shared_ptr<Run4> rp = s.run; Run4 &r = *rp;
            int k = 0; while (k < d.ng && e.hpick[d.col + k] == d.t[1 + k]) ++k;
            s.held = d.ng ? k + 1 : 0; if (s.lane >= 0 && !leave) { ++sblocks; sguess += d.ng; sconf += k; }
            if (leave) s.lane = -1;
            if (!d.out) { ++s.fed; s.p2 = s.p1; s.p1 = d.t[0]; ++s.pos; continue; }
            s.fed = (int)r.job->prompt.size();
            for (int i = 0; i <= k; ++i) {
                const int pk = i < k ? d.t[1 + i] : e.hpick[d.col + k], t = settle(r, pk);
                s.p2 = s.p1; s.p1 = d.t[i]; ++s.pos; lastpick[d.b] = t;
                r.scheduled = r.produced + 1;
                if (token(rp, t, r.produced + 1 == r.job->max_tokens || s.pos == room(d.b))) break;
                if (t != pk) { s.force = t; if (d.ng) s.held = i + 1; s.prop = -1; break; }   // as in solo_round
            }
        }
        for (const Put &u : put) {                           // the prompts read to their end: the first token of each
            if (u.row < 0) continue;
            Slot4 &s = slots[u.b]; const std::shared_ptr<Run4> rp = s.run; Run4 &r = *rp; const int pk = e.hpick[u.row], t = settle(r, pk);
            s.held = 0; lastpick[u.b] = t; r.scheduled = 1;
            if (token(rp, t, r.job->max_tokens == 1 || s.pos == room(u.b))) continue;
            if (t != pk) { s.force = t; s.prop = -1; }
        }
    }

    bool pending(const Slot4 &s) const { return s.run && !s.stepwise && s.fed < (int)s.run->job->prompt.size() - 1; }
    // What a slot's next column feeds, and the bookkeeping of the pick that comes back.
    int feed(int b) {
        Slot4 &s = slots[b]; Run4 &r = *s.run; const int np = (int)r.job->prompt.size();
        int t = lastpick[b]; bool out = true;
        if (s.fed < np) { t = r.job->prompt[s.fed]; out = ++s.fed == np; }
        ++s.pos;
        if (out) { ++r.scheduled; emit[b] = s.run; }
        if (r.scheduled == r.job->max_tokens || s.pos == room(r.slot)) { r.closing = true; s.run.reset(); }   // free from the next launch
        return t;
    }
    // A launch while prompts are going in: one column per slot that decodes (or is fed one token at a time), then
    // prompt positions of the starting requests, as many as the prepared widths take. The starting requests share
    // those columns evenly, so requests that arrive together also reach their first token together and then decode
    // in step with each other; what one of them does not need goes to the others.
    void launch_mixed() {
        std::vector<int> dec, rst, pen; int want = 0;
        for (int b = 0; b < Bmax; ++b) { const Slot4 &s = slots[b]; if (!s.run) continue; if (pending(s)) { want += (int)s.run->job->prompt.size() - 1 - s.fed; pen.push_back(b); } else dec.push_back(b); }
        const int nd = (int)dec.size(), far0 = top(); const bool draws = drawing();          // before feed() lets go of a request whose last column this is
        for (int b : dec) moved(b); for (int b : pen) moved(b);
        int H = hsizes.back(); for (int v : hsizes) if (v >= nd) { H = v; break; }
        int I = isizes.back(); for (int v : isizes) if (H - nd + v >= want) { I = v; break; }
        const int T = H + I;
        e.chunk_clear(); cur.clear();
        for (int j = 0; j < nd; ++j) {
            const int b = dec[j]; Slot4 &s = slots[b]; emit[b].reset();
            if (s.pos == 0) rst.push_back(b);
            const int pos = s.pos, t = feed(b); s.force = -1;
            e.chunk_seg(j, b, pos, &t, 1, j, s.p1, s.p2, 1);
            s.p2 = s.p1; s.p1 = t; cur.push_back(b);
        }
        int col = nd, seg = nd, spare = T - nd; const int per = std::max(1, (T - nd) / (int)pen.size());
        std::vector<int> take(pen.size());
        for (size_t k = 0; k < pen.size(); ++k) { const Slot4 &s = slots[pen[k]]; take[k] = std::min({left_of(s), per, spare}); spare -= take[k]; }
        for (size_t k = 0; k < pen.size() && spare > 0; ++k) { const Slot4 &s = slots[pen[k]]; const int more = std::min(left_of(s) - take[k], spare); take[k] += more; spare -= more; }
        for (size_t k = 0; k < pen.size(); ++k) {
            const int b = pen[k], n = take[k]; if (n <= 0) continue;
            Slot4 &s = slots[b]; const std::vector<int> &p = s.run->job->prompt; s.resumed = false;
            if (s.pos == 0) rst.push_back(b);
            e.chunk_seg(seg++, b, s.pos, p.data() + s.fed, n, col, s.p1, s.p2, 0);
            for (int i = 0; i < n; ++i) { s.p2 = s.p1; s.p1 = p[s.fed + i]; }
            s.fed += n; s.pos += n; col += n; nprompt += n;
        }
        if (!rst.empty()) {                                  // the state a new sequence must not inherit
            std::vector<C4> rc(Bmax, C4{0, 0}); for (int b : rst) rc[b].flags = 1;
            CK(cudaMemcpy(rst_dev, rc.data(), Bmax * sizeof(C4), cudaMemcpyHostToDevice));
            k4s_reset<<<n_reset * 32, 256, 0, e.s>>>(tab_dev, rst_dev, Bmax, 32);
        }
        cur_n = nd;
        e.beyond = reach(far0, T + 2); e.sampled = draws; CK(cudaGraphLaunch(mgraph(H, T), e.s));
        for (int b : pen) keep_here(b, false);
        ++nsteps; ++nmixed;
    }
    // Launches one step for the occupied slots. Returns false if there is nothing to run.
    // 0: nothing to run. 1: a launch is in flight (wait for the mailbox, then process()). 2: a round with the drafter,
    // already finished.
    int launch() {
        if (loose) { CK(cudaStreamSynchronize(e.s)); loose = false; }
        for (int b = 0; b < Bmax; ++b) {
            Slot4 &s = slots[b]; if (s.run && (s.run->finished || s.run->job->cancelled)) s.run.reset();
            if (s.run && s.run->quiet && (s.fed >= s.run->end || (!waiting.empty() && !awaited(*s.run)))) { nahead_read += s.fed >= s.run->end; s.run.reset(); }   // read ahead, or somebody is waiting
        }
        if (solo >= 0 && !slots[solo].run) solo = -1;
        if (solo >= 0 && slots[solo].run->quiet) { if (smtp) mtp_round(false); else solo_round(false); return 2; }
        if (solo >= 0 && !smtp && NLANE > 1 && !waiting.empty() && !giveup) solo = -1;   // it goes on drafting beside the new one
        if (solo >= 0) { if (smtp) mtp_round(!waiting.empty()); else solo_round(!waiting.empty()); return 2; }   // the head's leaves: steps or lane_round without a lane
        if (pre.b >= 0) pre_drop("another launch comes first");
        pre.b = -1;                                          // ENGINE_PREFILL2: other launches write the lists
        while (!waiting.empty()) {
            int b = -1, run = 0, low = -1, old = -1;         // the slot: the one that has read the most of this prompt, or
            for (int i = 0; i < Bmax; ++i) if (slots[i].run) ++run;
            if (run == Bmax) break;
            // The first that has a slot: one that needs the long slot waits for it, and lets the others by. It needs it when
            // its prompt and its reply, or 2,048 tokens of that, are more than the others have room for.
            const auto big = [&](const Job &q) { return (int)q.prompt.size() + std::min(q.max_tokens, 2048) > e.each; };
            auto it = waiting.begin(); while (it != waiting.end() && !(*it)->cancelled && big(**it) && e.each < ctx && slots[0].run) ++it;
            if (it == waiting.end()) break;
            std::shared_ptr<Job> j = *it; waiting.erase(it);
            if (j->cancelled) continue;
            const bool need = e.each < ctx && big(*j), others = e.each < ctx && !need && run + (slots[0].run ? 0 : 1) < Bmax;   // others: one of them is free, and the long slot is left for who needs it
            const std::vector<int> &p = j->prompt; const bool whole = CH && (int)p.size() < ctx && j->images.empty();
            const Keep4 *from = nullptr;
            for (int i = 0; i < Bmax; ++i) {
                if (slots[i].run || (need && i)) continue;
                const Keep4 &k = keeps[i], *f = whole ? kept_for(i, p) : nullptr; const size_t n = f ? f->ids.size() : 0;
                if (f && (b < 0 || n > from->ids.size())
                    // a request alone drafts; what was read without the drafter is read again when that is the shorter wait
                    && (!drafting || f->draft || run || !waiting.empty() || n > 3000 || wants_mtp(*j))) { b = i; from = f; }
                if (!i && others) continue;
                if (low < 0) low = i;
                // For a new conversation: a slot with room for a copy and none in it, then the copy used longest ago, and last a
                // slot without room (the card did not hold one for each). Such a slot never has a copy, and taken first
                // for that it got every new conversation once the others had theirs: each turn was read from the start.
                const auto rank = [&](int q) { return !keeps[q].state ? 2 : keeps[q].ok ? 1 : 0; };
                if (old < 0 || rank(i) < rank(old) || (rank(i) == 1 && rank(old) == 1 && k.used < keeps[old].used)) old = i;
            }
            const bool again = b >= 0;
            if (b < 0) { b = drafting ? old : low; keeps[b].ok = false; }   // one with nothing kept, or kept the longest ago; without the drafter the lowest, for the narrowest step
#ifdef SLIPSTREAM_VISION
            // Image prompts may use mixed prefill but never text-only drafts or snapshots.
            if (Bmax <= q4::visual_slots && (visual_active[b] || !j->images.empty())) {
                q4::Vision4Layout layout = {};
                for (const auto &g : j->images.grids)
                    layout.grid[layout.count++] = {g.start, g.h, g.w, g.offset};
                if (layout.count) CK(cudaMemcpyToSymbolAsync(q4::visual_rows, j->images.rows.data(),
                    j->images.rows.size()*sizeof(float), size_t(b)*sizeof(q4::visual_rows[0]), cudaMemcpyHostToDevice, e.s));
                CK(cudaMemcpyToSymbolAsync(q4::visual_layouts, &layout, sizeof layout, b*sizeof layout, cudaMemcpyHostToDevice, e.s));
                CK(cudaStreamSynchronize(e.s));
                visual_active[b] = layout.count != 0;
            }
#endif
            auto r = std::make_shared<Run4>(); r->job = j; r->slot = b; r->t0 = clk::now(); j->taken = r->t0;
            // A chat reply starts as reasoning when the prompt ends inside an open think block.
            if (j->chat) { r->phase = !j->prefix.empty() && j->prefix.back() != TC ? 0 : 1; r->thought = r->phase == 1; } else r->started[1] = true;
            answer_at(*r); if (!j->warm) j->sp.temp = 0.0f; e.slot_samp[b] = j->sp;   // no temperature asked for: the best token
            if (axb == b && from != &ax) ax.ok = false; if (said && said->slot == b) said.reset();   // the slot's keys are written over
            Slot4 &s = slots[b]; s.from = from; s.run = r; s.fed = s.pos = 0; s.p1 = s.p2 = q4::tEOS; s.resumed = false; s.mark = 0; s.lane = -1; s.held = 0; s.prop = -1; s.force = -1;
            s.stepwise = !whole;
#ifdef SLIPSTREAM_VISION
            if (!j->images.empty() && CH && (int)p.size() < ctx && !getenv("SLIP_VISION_STEPWISE"))
                s.stepwise = false;
#endif
            if (again) { const int n = (int)from->ids.size(); keep_move(b, from->state, false); s.fed = s.pos = n; s.p1 = p[n - 1]; s.p2 = p[n - 2]; s.resumed = true; keeps[b].used = ++nkeep; ++nresumed; nspared += n; r->reused = n; }
            if (dlog) { r->seq = ++dlog_seq; fprintf(dlog, "R %lld %s %d %d\n", r->seq, j->id.c_str(), (int)p.size(), r->reused); fflush(dlog); }
            // A short turn behind a kept state is read in one launch and the state is left where it was: the next turn reads those tokens
            // again. Once more than `remark` have come since, the launch stops at the mark and the state is kept anew.
            if (whole && keeps[b].state) {
                int m = (int)p.size() - 2; if (j->chat) for (int i = m; i > 0; --i) if (p[i] == IMS) { m = i; break; }
                m &= ~(q4::aRATIO - 1); if (m >= 64 && m > s.fed && !(again && (int)p.size() - s.fed <= remark)) s.mark = m;
            }
            if (drafting && !scripted && whole && (!again || from->draft)) {   // a lane that is free, if there is one
                int n = 0; unsigned used = 0; for (const Slot4 &o : slots) if (o.run) { ++n; if (o.lane >= 0) used |= 1u << o.lane; }
                if (n <= std::max(NLANE, 1)) for (int l = 0; l < std::max(NLANE, 1); ++l) if (!(used >> l & 1)) { s.lane = l; break; }
            }
        }
        if (mtping && !scripted) {                             // one request and nobody waiting, whose prompt is read in launches: the head drafts
            int n = 0, at = -1; for (int b = 0; b < Bmax; ++b) if (slots[b].run) { ++n; at = b; }
            if (n == 1 && waiting.empty() && !slots[at].stepwise && (slots[at].fed == 0 || slots[at].resumed) && wants_mtp(*slots[at].run->job)) {
                Slot4 &s = slots[at]; solo = at; smtp = true; s.lane = 0; s.prop = -1; mt_have = false;
                mtp_round(false); return 2;
            }
        }
        if (drafting && !scripted) {                           // one request and nobody waiting: it drafts
            int n = 0, at = -1; for (int b = 0; b < Bmax; ++b) if (slots[b].run) { ++n; at = b; }
            if (n == 1 && waiting.empty() && slots[at].lane >= 0) {
                Slot4 &s = slots[at]; solo = at; smtp = false; dr.seat(s.lane); dr.wear(has_tools(*s.run->job)); dr.nctx = s.pos; tailed = s.prop == 0; s.prop = -1;
                giveup = false; wfail = 0; wrounds = 0; wtok = 0; wms = 0;
                solo_round(false); return 2;
            }
            // More requests than lanes: they all go on in steps. One whose guesses wait in its log needs a launch to settle them.
            const bool leave = n > NLANE; bool any = false;
            for (Slot4 &s : slots) if (s.run && s.lane >= 0) { if (leave && !s.held) s.lane = s.prop = -1; else any = true; }
            if (any) { lane_round(leave); return 2; }
        }
        int hi = -1; bool mixed = false;
        for (int b = 0; b < Bmax; ++b) if (slots[b].run) { hi = b; mixed = mixed || pending(slots[b]); }
        if (hi < 0) return 0;
        if (mixed) { launch_mixed(); return 1; }
        int n = Bmax; for (int v : sizes) if (v > hi) { n = v; break; }
        bool need = false; cur.clear(); const int far0 = top(); const bool draws = drawing();
        for (int b = 0; b < n; ++b) {
            Slot4 &s = slots[b]; emit[b].reset(); cur.push_back(b);
            C4 c{q4::tEOS, 2};
            if (s.run) {
                const bool forced = s.fed < (int)s.run->job->prompt.size();
                c = C4{-1, s.pos == 0 ? 1 : 0};
                const int t = feed(b);
                if (forced) c.force = t; else if (s.force >= 0) c.force = t;
                s.force = -1;
                s.p2 = s.p1; s.p1 = t;
            }
            if (e.hostrows && !(c.flags & 2 && dev[b].flags == 2)) {                       // the rows of this step's token (a slot that stays held keeps its rows)
                if (c.flags & 3) e.rows_reset(b);
                e.rows(b, c.force >= 0 ? c.force : lastpick[b]);
            }
            if ((c.flags & 1) || c.force != dev[b].force || (c.flags & 2) != dev[b].flags) need = true;
            mail_ctl[b] = c; dev[b] = C4{c.force, c.flags & 2};
        }
        cur_n = n;
        e.beyond = reach(far0, 3); e.sampled = draws; CK(cudaGraphLaunch(graph(n, need), e.s));
        ++nsteps;
        queue_ahead(n);
        return 1;
    }
    // Whether the step after the one just launched may be queued now: nobody waiting to be admitted, and every slot
    // that runs decodes from its own pick (no prompt token to force, no control to change).
    void queue_ahead(int n) {
        if (!pipe || ahead || !waiting.empty() || solo >= 0) return;
        bool any = false;                                    // a slot still running: otherwise the queue would never end
        for (int b = 0; b < n; ++b) {
            const Slot4 &s = slots[b];
            if (!s.run) { if (dev[b].flags == 2) continue; return; }   // ended, and the device steps it still: the next launch holds it
            if (s.run->finished || s.run->job->cancelled) return;
            if (s.run->cut >= 0 && s.run->phase == 0 && s.run->scheduled > s.run->cut) return;   // the pick in flight may be set aside (settle)
            if (s.fed < (int)s.run->job->prompt.size() || dev[b].force != -1 || (dev[b].flags & 2)) return;
            any = true;
        }
        if (!any) return;
        e.beyond = reach(top(), 3); e.sampled = drawing(); CK(cudaGraphLaunch(graph(n, false, true), e.s));
        ahead = true; ahead_n = n;
    }
    // The queued step's bookkeeping, as launch() would have done it for a plain step, then its rows and its number.
    void release_ahead() {
        const int n = ahead_n; cur.clear();
        for (int b = 0; b < n; ++b) {
            Slot4 &s = slots[b]; emit[b].reset(); cur.push_back(b);
            if (s.run) { const int t = feed(b); s.p2 = s.p1; s.p1 = t; }
            if (e.hostrows && !(dev[b].flags & 2)) e.rows(b, lastpick[b]);
        }
        cur_n = n; ahead = false; ++nahead;
        _mm_sfence();
        *(volatile int *)gate_host = (int)(nsteps + 1);
        ++nsteps;
        queue_ahead(n);
    }

    double graph_ms = 0;                                     // the time spent making graphs on demand, so far
    bool resumes(const Job &j) const { for (int i = 0; i < Bmax; ++i) if (kept_for(i, j.prompt)) return true; return false; }
    void run() {
        auto last = clk::now(), busy0 = last; long long tok0 = 0, steps0 = 0, btok0 = 0, bsteps0 = 0;
        // ENGINE_ROUNDLOG=<ms>: a line every that many ms while busy: the slots writing, the slots reading a prompt, the requests
        // waiting for a slot, and the tokens written and steps taken since the line before - who slows whom when there is a queue.
        const double rlog = getenv("ENGINE_ROUNDLOG") ? atof(getenv("ENGINE_ROUNDLOG")) : 0.0; auto rl0 = last; long long rltok = 0, rlsteps = 0;
        auto r0 = last; double rg0 = 0; bool rbusy = false;
        for (;;) {
            if (rlog > 0 && ms(rl0, clk::now()) >= rlog) {
                int wr = 0, rd = 0; for (const Slot4 &s : slots) if (s.run) (pending(s) ? rd : wr)++;
                if (wr || rd || !waiting.empty()) fprintf(stderr, "[round] %.0f ms: %d writing, %d reading, %zu waiting, %lld tokens, %lld steps\n", ms(rl0, clk::now()), wr, rd, waiting.size(), ntok - rltok, nsteps - rlsteps);
                rl0 = clk::now(); rltok = ntok; rlsteps = nsteps;
            }
            {   std::lock_guard<std::mutex> g(sh.mx);
                while (!sh.jobs.empty()) { waiting.push_back(std::move(sh.jobs.front())); sh.jobs.pop_front(); } }
            while (!script.empty() && script.front().step <= nsteps) { waiting.push_back(script.front().job); script.pop_front(); }
            {   // a round that takes over a second says so: who was in it, and how much of it went to making graphs
                const auto now = clk::now(); const double rd_ms = ms(r0, now);
                if (rbusy && rd_ms > 1000.0) {
                    int wr = 0, rd = 0; for (const Slot4 &s : slots) if (s.run) (pending(s) ? rd : wr)++;
                    fprintf(stderr, "[serve] a round took %.0f ms (%.0f of them making graphs): %d writing, %d reading, %zu waiting\n", rd_ms, graph_ms - rg0, wr, rd, waiting.size());
                }
                r0 = now; rg0 = graph_ms; rbusy = false;
            }
            int launched;
            if (ahead) { release_ahead(); launched = 1; }           // a queued step goes first, whatever comes next
            else launched = launch();
            // The last step's text goes to the connections only now, with the next step already running: handing it
            // over (a lock and a wake of the sending thread) was 12 of the 31 us a step the card waited on the host.
            // A drafted round sends the round before it from behind its own launch (solo_round).
            if (launched) rbusy = true;
            if (launched != 2) send();
            if (launched == 2) {
                if (solo >= 0 && slots[solo].run && slots[solo].run->quiet) CK(cudaStreamSynchronize(e.s));   // a reply read ahead: one launch at a time, so that whoever comes waits for one
                continue;
            }
            if (launched) {
                const int want = (int)nsteps;                // the step is done when its number is in the mailbox
                volatile int *seq = mail_tok;
                for (long long spins = 0; *seq != want; ++spins) {
                    _mm_pause();
                    if ((spins & 0xfffff) == 0xfffff) CK(cudaStreamQuery(e.s) == cudaErrorNotReady ? cudaSuccess : cudaGetLastError());
                }
                process();
                if (!scripted && ms(last, clk::now()) > 5000) {
                    const double dt = ms(last, clk::now()) / 1e3;
                    fprintf(stderr, "[serve] %.0f tok/s, %.0f steps/s, %d streams in the last step\n", (ntok - tok0) / dt, (nsteps - steps0) / dt, cur_n);
                    last = clk::now(); tok0 = ntok; steps0 = nsteps;
                }
                continue;
            }
            if (scripted) {
                if (script.empty()) return;
                waiting.push_back(script.front().job); script.pop_front();            // nothing running: the next one starts now
                continue;
            }
            if (ntok > btok0) {                              // going idle: what the busy period did, as the engine saw it
                const double dt = ms(busy0, clk::now()) / 1e3;
                fprintf(stderr, "[serve] busy %.3f s: %lld steps, %lld tokens, %.0f tok/s, %.0f us/step; %lld prompt tokens beside the decoding in %lld launches so far\n", dt, nsteps - bsteps0, ntok - btok0, (ntok - btok0) / dt, dt * 1e6 / (nsteps - bsteps0), nprompt, nmixed);
                if (nresumed) fprintf(stderr, "[serve] %lld requests went on from a kept conversation, %lld prompt tokens not read again, %lld replies read ahead\n", nresumed, nspared, nahead_read);
                if (sblocks) fprintf(stderr, "[serve] drafter: %lld blocks, %lld guessed, %lld confirmed (%.1f %%), %.2f tokens a block; %lld requests left it for plain steps\n", sblocks, sguess, sconf, 100.0 * sconf / std::max(1LL, sguess), (double)(sconf + sblocks) / sblocks, ngiveup); if (ncopy) fprintf(stderr, "[serve] copies: %lld of the blocks, %lld guessed, %lld held (%.1f %%); the drafter's own was seen to hold further in %lld\n", ncopy, copyg, copyc, 100.0 * copyc / std::max(1LL, copyg), copyless);
                if (nwide) fprintf(stderr, "[serve] wide copies: %lld of %lld blocks, %lld guessed, %lld held; %lld cut short by the log\n", nwide, sblocks, wideg, widec, nlogcap);
                btok0 = ntok;
            }
            std::unique_lock<std::mutex> g(sh.mx);
            if (said && sh.jobs.empty() && !sh.cv.wait_for(g, std::chrono::duration<double, std::milli>(ahead_ms), [&] { return !sh.jobs.empty(); })) { g.unlock(); last = busy0 = clk::now(); tok0 = btok0 = ntok; steps0 = bsteps0 = nsteps; read_ahead(); continue; }
            sh.cv.wait(g, [&] { return !sh.jobs.empty(); });
            // Requests sent together arrive a few hundred microseconds apart. From idle, wait until none has come for
            // half a millisecond (at most 4 ms), so that they start together and stay in step with each other.
            // One that goes on from a kept conversation does not wait for others.
            if (sh.jobs.size() != 1 || !resumes(*sh.jobs.front())) for (const auto w0 = clk::now(); ms(w0, clk::now()) < 4.0;) {
                const size_t n0 = sh.jobs.size(); g.unlock();
                for (const auto q0 = clk::now(); ms(q0, clk::now()) < 0.5;) _mm_pause();
                g.lock(); if (sh.jobs.size() == n0) break;
            }
            last = busy0 = clk::now(); tok0 = btok0 = ntok; steps0 = bsteps0 = nsteps;
        }
    }
};

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: serve-q4 <packed dir> <tag> <slots> [port | --script <file>]\n"); return 2; }
    const int slots = atoi(argv[3]), ctx = getenv("ENGINE_CTX") ? atoi(getenv("ENGINE_CTX")) : 2048;
    if (slots < 1 || slots > 256) { fprintf(stderr, "slots must be 1..256\n"); return 2; }
    if (!getenv("Q4_RSLOTS")) {                             // a draft runs ahead of what is settled
        const bool withdr = getenv("ENGINE_DRAFTER") && *getenv("ENGINE_DRAFTER"), tm = !getenv("ENGINE_TOOLMTP") || atoi(getenv("ENGINE_TOOLMTP"));
        const int mk = getenv("ENGINE_MTP") ? std::max(0, atoi(getenv("ENGINE_MTP"))) : withdr ? 4 : 0;   // the head beside the drafter: K = 4 (Server4::init)
        const int cw = withdr ? copy_wide() : 0;   // a copy that wide is as many columns ahead
        const int rs = std::max(withdr ? std::max(9, cw + 1) : 0, mk > 0 && (!withdr || tm) ? std::max(9, mk + 2) : 0);
        if (rs) { static char rsl[32]; snprintf(rsl, sizeof rsl, "Q4_RSLOTS=%d", rs); _putenv(rsl); }
    }
    static Server4 sv;
    if (!sv.tok.load((std::string(argv[1]) + "/tok.bin").c_str())) { fprintf(stderr, "cannot load %s/tok.bin\n", argv[1]); return 1; }
    Crew::all().staff(sv.tok.threads() - 1);                // the threads for long texts: here, not in the first request
    const auto t0 = clk::now();
    sv.init(argv[1], argv[2], slots, ctx);
    fprintf(stderr, "[serve] ready in %.1f s: %d slots, context %d, %zu + %zu graphs, up to %d prompt positions per launch\n", ms(t0, clk::now()) / 1e3, slots, sv.ctx, sv.graphs.size(), sv.mgraphs.size(), std::max(sv.CH, sv.WIDE));
    if (argc > 5 && !strcmp(argv[4], "--script")) {
        // Lines: <first step at which the request may start> <max tokens> <prompt id> ...
        FILE *f = fopen(argv[5], "r"); if (!f) { fprintf(stderr, "cannot open %s\n", argv[5]); return 1; }
        static char line[1 << 20]; int n = 0;
        while (fgets(line, sizeof line, f)) {
            char *p = line; const int step = (int)strtol(p, &p, 10), mt = (int)strtol(p, &p, 10);
            auto j = std::make_shared<Job>(); j->max_tokens = mt; j->ignore_eos = true; j->id = std::to_string(n++);
            for (;;) { char *q; const long v = strtol(p, &q, 10); if (q == p) break; j->prompt.push_back((int)v); p = q; }
            if (!j->prompt.empty()) sv.script.push_back(Scripted4{step, j});
        }
        fclose(f);
        sv.scripted = true; const auto a = clk::now(); sv.run();
        fprintf(stderr, "[serve] script done: %lld steps, %lld tokens, %.1f us/step\n", sv.nsteps, sv.ntok, ms(a, clk::now()) * 1e3 / sv.nsteps);
        return 0;
    }
    const int port = argc > 4 ? atoi(argv[4]) : 8212;
    if (port == 1234 || port < 1 || port > 65535) { fprintf(stderr, "refusing port %d\n", port); return 2; }
    static Net net(sv.sh, sv.tok, sv.ctx); net.vocab = q4::nV;
    // The chat protocol of the model: messages, tools and the thinking controls to ids (chat_q4.h).
    if (sv.reserve && sv.rshare) fprintf(stderr, "[serve] a reply that still reasons with %d tokens left, at most %d %% of what it may write, answers from there (ENGINE_RESERVE)\n", sv.reserve, sv.rshare);
    net.chat_fn = [](const JVal &j, Job &job, std::string &err) {
        const JVal *m = j.get("messages");
        if (!m || m->t != JVal::Arr || m->a.empty()) { err = "messages must be a non-empty array"; return false; }
        const JVal *think = j.get("enable_thinking");
        if (!think) if (const JVal *k = j.get("chat_template_kwargs")) think = k->get("enable_thinking");
        // OpenAI's effort names, mapped onto the model's four: none -> off, minimal -> low, medium -> high.
        JVal effort; const JVal *ef = j.get("reasoning_effort");
        if (ef && ef->t == JVal::Str) { effort = *ef; if (effort.s == "none") effort.s = "off"; else if (effort.s == "minimal") effort.s = "low"; else if (effort.s == "medium") effort.s = "high"; ef = &effort; }
        // A SHORT REPLY REASONS BRIEFLY. A client that allows no more than ENGINE_BRIEF tokens (2,048; 0: off), reasoning included,
        // and says nothing of how much to reason, gets the model's low effort: at its usual one the reasoning often takes the room
        // of the answer, which is then cut off. Any setting of the client's own goes before this one.
        // Not with tools: at low effort a reply that needs several calls now and then leaves one out.
        static const int brief = getenv("ENGINE_BRIEF") ? atoi(getenv("ENGINE_BRIEF")) : 2048;
        const JVal *most = j.get("max_tokens"); if (!most) most = j.get("max_completion_tokens");
        const JVal *tl0 = j.get("tools"); const bool tooled = tl0 && tl0->t == JVal::Arr && !tl0->a.empty();
        if (!tooled && (!ef || ef->t == JVal::Null) && (!think || think->t == JVal::Null) && most && most->t == JVal::Num && most->n <= brief) { effort.t = JVal::Str; effort.s = "low"; ef = &effort; }
        static SegIds kept; static const bool keeping = !getenv("ENGINE_SEGIDS") || atoi(getenv("ENGINE_SEGIDS"));   // the network thread alone comes here
        ChatQ4 cq(sv.tok); if (keeping) cq.kept = &kept; std::string eff;
        if (!cq.encode(*m, j.get("tools"), think, ef, j.get("preserve_thinking"), eff)) { err = cq.err; return false; }
        net.tokms = cq.tokms;
        // Whether the client sends the reasoning back: seen in its history, and in a first turn taken from the last one seen.
        const JVal *pt = j.get("preserve_thinking"); static bool habit = false; bool old = false;
        for (const JVal &x : m->a) if (ChatQ4::role_of(x) == "assistant") { old = true; for (const char *f : {"reasoning_content", "reasoning"}) { const JVal *r = x.get(f); if (r && r->t != JVal::Null && !(r->t == JVal::Str && r->s.empty())) job.echo = true; } }
        if (old) habit = job.echo; else job.echo = habit;
        if (pt && pt->t == JVal::Bool && !pt->b) job.echo = false;
        job.prompt = cq.ids;
        if (!job.images.prepare(*m, job.prompt, true, sv.vision_slots(), err)) return false;
        if (const JVal *tl = j.get("tools")) job.tools = *tl;
        const int TO = sv.tok.encode("<think>")[0];
        job.prefix.push_back(TO); if (eff == "off") job.prefix.push_back(sv.TC);
        return true;
    };
    {   // The interface that ships with the engine, as serve.cu hands it out: read once, held as strings, answered by
        // the network thread. And /v1/info, which is what lets the page name the model it is talking to.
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
        std::string tag; for (const char *c = argv[2]; *c; ++c) if (isalnum((unsigned char)*c) || *c == '-' || *c == '.') tag += *c;
        char b[768];
        snprintf(b, sizeof b, "{\"model\":\"%s\",\"format\":\"own format, %s\",\"hidden\":%d,\"layers\":%d,\"vocab\":%d,\"context\":%d,"
                 "\"slots\":%d,\"drafter\":%s,\"device\":\"%s\",\"multiprocessors\":%d,\"memory_gb\":%.1f}",
                 MODEL, tag.c_str(), q4::nH, q4::nL, q4::nV, sv.ctx, slots, sv.drafting || sv.mtping ? "true" : "false",
                 pr.name, pr.multiProcessorCount, pr.totalGlobalMem / 1073741824.0);
        net.info = b;
        if (sv.vision_slots() && ImageRows::enabled("q4")) net.info.insert(net.info.size()-1, ",\"vision\":true");
    }
    if (!net.open(port)) { fprintf(stderr, "cannot listen on 127.0.0.1:%d (error %d)\n", port, WSAGetLastError()); return 1; }
    fprintf(stderr, "[serve] listening on http://127.0.0.1:%d/ (the interface) and /v1 (the API)\n", port);
    std::thread([] { net.run(); }).detach();
    sv.run();
    return 0;
}
