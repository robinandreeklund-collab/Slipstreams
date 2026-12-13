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
__global__ void k_slot_ctl(const Ctl *ctl, int *tok, int *st, Samp *samp) {
    const int b = threadIdx.x; const Ctl c = ctl[b]; int *sb = st + b * 256;
    if (c.force >= 0) tok[b] = c.force;
    if (c.flags & 1) { sb[0] = 0; sb[1] = 0; }
    if (c.flags & 5) samp[b] = c.sp;
    sb[3] = c.flags >> 1 & 1;
}
// Clears the per-slot DeltaNet state of the slots that start a new sequence: conv history, state rows, pending terms.
// The attention cache needs nothing: it is read only below the slot's position.
struct ResetTab { uint32_t *p[5]; uint32_t words[5]; };
__global__ void k_slot_reset(const ResetTab *tab, const Ctl *ctl, int B, int parts) {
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
__global__ void k_pf_reset(const ResetTab *tab, const PfTab *pf, int *st, int parts) {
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
__global__ void k_mail_in(const Ctl *mail, Ctl *ctl) { ctl[threadIdx.x] = mail[threadIdx.x]; }
__global__ void k_mail_out(const int *tok, int *mail, int n, int *counter) {
    if ((int)threadIdx.x < n) mail[16 + threadIdx.x] = tok[threadIdx.x];
    __syncthreads();
    if (threadIdx.x == 0) { const int c = *counter + 1; *counter = c; mail[0] = c; }
}

// ---------------------------------------------------------------- JSON (requests are small; a plain recursive parser)
struct JVal {
    enum T { Null, Bool, Num, Str, Arr, Obj } t = Null;
    bool b = false; double n = 0; std::string s; std::vector<JVal> a; std::vector<std::pair<std::string, JVal>> o;
    const JVal *get(const char *k) const { const JVal *r = nullptr; for (const auto &kv : o) if (kv.first == k) r = &kv.second; return r; }   // a repeated key: the last one counts
};
struct JParse {
    const char *p, *e; bool ok = true;
    void ws() { while (p < e && (*p == ' ' || *p == '\n' || *p == '\r' || *p == '\t')) ++p; }
    bool lit(const char *w) { const size_t n = strlen(w); if ((size_t)(e - p) >= n && !memcmp(p, w, n)) { p += n; return true; } return false; }
    unsigned hex4() { unsigned v = 0; for (int i = 0; i < 4; ++i) { if (p >= e) { ok = false; return 0; } const char c = *p++; v = v << 4 | (unsigned)(c <= '9' ? c - '0' : (c | 32) - 'a' + 10); } return v; }
    std::string str() {
        std::string o; ++p;
        while (p < e && *p != '"') {
            if (*p != '\\') { o += *p++; continue; }
            if (++p >= e) break;
            const char c = *p++;
            if (c == 'n') o += '\n'; else if (c == 't') o += '\t'; else if (c == 'r') o += '\r'; else if (c == 'b') o += '\b'; else if (c == 'f') o += '\f';
            else if (c == 'u') {
                unsigned cp = hex4();
                if (cp >= 0xD800 && cp < 0xDC00 && e - p >= 6 && p[0] == '\\' && p[1] == 'u') { p += 2; const unsigned lo = hex4(); cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00); }
                Tok::utf8_put(cp, o);
            } else o += c;
        }
        if (p >= e) ok = false; else ++p;
        return o;
    }
    JVal val(int depth = 0) {
        JVal v; ws();
        if (p >= e || depth > 32) { ok = false; return v; }
        if (*p == '"') { v.t = JVal::Str; v.s = str(); }
        else if (*p == '{') {
            v.t = JVal::Obj; ++p; ws();
            if (p < e && *p == '}') { ++p; return v; }
            while (ok) {
                ws(); if (p >= e || *p != '"') { ok = false; break; }
                std::string k = str(); ws(); if (p >= e || *p++ != ':') { ok = false; break; }
                v.o.emplace_back(std::move(k), val(depth + 1)); ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == '}') { ++p; break; }
                ok = false;
            }
        } else if (*p == '[') {
            v.t = JVal::Arr; ++p; ws();
            if (p < e && *p == ']') { ++p; return v; }
            while (ok) {
                v.a.push_back(val(depth + 1)); ws();
                if (p < e && *p == ',') { ++p; continue; }
                if (p < e && *p == ']') { ++p; break; }
                ok = false;
            }
        } else if (lit("true")) { v.t = JVal::Bool; v.b = true; }
        else if (lit("false")) { v.t = JVal::Bool; }
        else if (lit("null")) {}
        else { char *q; v.t = JVal::Num; v.n = strtod(p, &q); if (q == p || q > e) ok = false; else p = q; }
        return v;
    }
};
static void jesc(const std::string &s, std::string &o) {
    static const char *hx = "0123456789abcdef";
    for (const unsigned char c : s) {
        if (c == '"') o += "\\\""; else if (c == '\\') o += "\\\\"; else if (c == '\n') o += "\\n"; else if (c == '\r') o += "\\r"; else if (c == '\t') o += "\\t";
        else if (c < 0x20) { o += "\\u00"; o += hx[c >> 4]; o += hx[c & 15]; } else o += (char)c;
    }
}

// ---------------------------------------------------------------- shared between the two threads
struct Job {
    int conn = -1; uint32_t gen = 0;
    std::vector<int> prompt; int max_tokens = 256;
    Samp sp{1.0f, 1.0f, 0, 0};                               // the API's defaults: temperature 1, no cut; temperature 0 = greedy
    bool stream = false, ignore_eos = false, usage = false, chat = false;
    std::atomic<bool> cancelled{false};
    std::string id; long long created = 0;
};
struct Outgoing { int conn; uint32_t gen; std::string bytes; bool end; };
struct Shared {
    std::mutex mx; std::condition_variable cv;
    std::deque<std::shared_ptr<Job>> jobs;                   // network -> engine
    std::vector<Outgoing> out;                               // engine -> network
    SOCKET wake_tx = INVALID_SOCKET; std::atomic<bool> woken{false};
    void wake() { if (wake_tx != INVALID_SOCKET && !woken.exchange(true)) send(wake_tx, "x", 1, 0); }
};
static const char *MODEL = "slipstream";

// ---------------------------------------------------------------- network thread
struct Net {
    struct Conn { SOCKET s = INVALID_SOCKET; uint32_t gen = 0; std::string in, out; std::shared_ptr<Job> job; bool busy = false, close_after = false; };
    Shared &sh; Tok &tok; int ctx; SOCKET ls = INVALID_SOCKET, wake_rx = INVALID_SOCKET;
    std::vector<Conn> conns; long long seq = 0; std::mt19937 rng{std::random_device{}()};
    Net(Shared &s, Tok &t, int c) : sh(s), tok(t), ctx(c) {}

    bool open(int port) {
        WSADATA w; if (WSAStartup(MAKEWORD(2, 2), &w)) return false;
        sockaddr_in a = {}; a.sin_family = AF_INET; a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        wake_rx = socket(AF_INET, SOCK_DGRAM, 0); a.sin_port = 0;
        if (bind(wake_rx, (sockaddr *)&a, sizeof a)) return false;
        int len = sizeof a; getsockname(wake_rx, (sockaddr *)&a, &len);
        sh.wake_tx = socket(AF_INET, SOCK_DGRAM, 0); if (connect(sh.wake_tx, (sockaddr *)&a, sizeof a)) return false;
        ls = socket(AF_INET, SOCK_STREAM, 0);
        a.sin_port = htons((u_short)port);
        if (bind(ls, (sockaddr *)&a, sizeof a) || listen(ls, 512)) return false;
        u_long nb = 1; ioctlsocket(ls, FIONBIO, &nb); ioctlsocket(wake_rx, FIONBIO, &nb);
        return true;
    }
    void drop(Conn &c) {
        if (c.job) c.job->cancelled = true;
        closesocket(c.s); c = Conn(); c.gen = ++seq > 0 ? (uint32_t)seq : 1;
    }
    void reply(Conn &c, int code, const char *what, const std::string &body, const char *type = "application/json") {
        char h[256]; snprintf(h, sizeof h, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %zu\r\nConnection: keep-alive\r\n\r\n", code, what, type, body.size());
        c.out += h; c.out += body;
    }
    void fail(Conn &c, int code, const char *what, const char *msg) {
        std::string b = "{\"error\":{\"message\":\""; jesc(msg, b); b += "\",\"type\":\"invalid_request_error\"}}"; reply(c, code, what, b);
    }
    static std::string content(const JVal &v) {              // a message's content: a string, or text parts
        if (v.t == JVal::Str) return v.s;
        std::string o;
        if (v.t == JVal::Arr) for (const JVal &p : v.a) { const JVal *t = p.get("text"); if (t && t->t == JVal::Str) o += t->s; }
        return o;
    }
    void post_job(Conn &c, int ci, const std::string &body, bool chat) {
        JParse jp{body.data(), body.data() + body.size()}; const JVal j = jp.val();
        if (!jp.ok || j.t != JVal::Obj) return fail(c, 400, "Bad Request", "the body is not a JSON object");
        auto job = std::make_shared<Job>(); job->chat = chat; job->conn = ci; job->gen = c.gen;
        if (chat) {
            const JVal *m = j.get("messages");
            if (!m || m->t != JVal::Arr || m->a.empty()) return fail(c, 400, "Bad Request", "messages must be a non-empty array");
            std::string text;
            for (const JVal &msg : m->a) {
                const JVal *role = msg.get("role"), *ct = msg.get("content");
                if (!role || role->t != JVal::Str || !ct) return fail(c, 400, "Bad Request", "every message needs a role and content");
                text += "<|im_start|>" + role->s + "\n" + content(*ct) + "<|im_end|>\n";
            }
            bool think = true;
            if (const JVal *k = j.get("chat_template_kwargs")) if (const JVal *t = k->get("enable_thinking")) think = !(t->t == JVal::Bool && !t->b);
            if (const JVal *t = j.get("enable_thinking")) think = !(t->t == JVal::Bool && !t->b);
            text += think ? "<|im_start|>assistant\n<think>\n" : "<|im_start|>assistant\n<think>\n\n</think>\n\n";
            job->prompt = tok.encode(text);
        } else {
            const JVal *p = j.get("prompt");
            if (p && p->t == JVal::Arr && p->a.size() == 1 && p->a[0].t == JVal::Str) p = &p->a[0];
            if (p && p->t == JVal::Str) job->prompt = tok.encode(p->s);
            else if (p && p->t == JVal::Arr && !p->a.empty() && p->a[0].t == JVal::Num) { for (const JVal &v : p->a) job->prompt.push_back((int)v.n); }
            else return fail(c, 400, "Bad Request", "prompt must be a string or an array of token ids");
        }
        for (int id : job->prompt) if (id < 0 || id >= V) return fail(c, 400, "Bad Request", "token id out of range");
        if (job->prompt.empty()) job->prompt.push_back((int)tok.eos[0]);
        if ((int)job->prompt.size() >= ctx) return fail(c, 400, "Bad Request", "the prompt does not fit in the context");
        const JVal *mt = j.get("max_tokens"); if (!mt) mt = j.get("max_completion_tokens");
        job->max_tokens = mt && mt->t == JVal::Num ? (int)mt->n : 256;
        if (job->max_tokens < 1) return fail(c, 400, "Bad Request", "max_tokens must be at least 1");
        job->max_tokens = std::min(job->max_tokens, ctx - (int)job->prompt.size() + 1);
        if (const JVal *v = j.get("temperature")) if (v->t == JVal::Num) job->sp.temp = (float)std::max(0.0, std::min(100.0, v->n));
        if (const JVal *v = j.get("top_p")) if (v->t == JVal::Num) job->sp.top_p = (float)v->n;
        if (const JVal *v = j.get("top_k")) if (v->t == JVal::Num) job->sp.top_k = (int)std::max(0.0, std::min(1e9, v->n));
        if (!(job->sp.top_p > 0.0f)) job->sp.temp = 0.0f;       // nothing but the most probable token
        const JVal *sd = j.get("seed");
        job->sp.seed = sd && sd->t == JVal::Num ? (unsigned)(long long)sd->n : (unsigned)(rng() ^ rng() << 16);
        if (const JVal *v = j.get("stream")) job->stream = v->t == JVal::Bool && v->b;
        if (const JVal *v = j.get("ignore_eos")) job->ignore_eos = v->t == JVal::Bool && v->b;
        if (const JVal *v = j.get("stream_options")) if (const JVal *u = v->get("include_usage")) job->usage = u->t == JVal::Bool && u->b;
        job->id = (chat ? "chatcmpl-" : "cmpl-") + std::to_string(++seq); job->created = (long long)time(nullptr);
        if (job->stream) c.out += "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: keep-alive\r\nTransfer-Encoding: chunked\r\n\r\n";
        c.job = job; c.busy = true;
        { std::lock_guard<std::mutex> g(sh.mx); sh.jobs.push_back(job); }
        sh.cv.notify_one();
    }
    // One complete request at the front of c.in, if there is one.
    void parse(Conn &c, int ci) {
        while (!c.busy && c.s != INVALID_SOCKET) {
            const size_t he = c.in.find("\r\n\r\n");
            if (he == std::string::npos) { if (c.in.size() > 65536) drop(c); return; }
            size_t clen = 0;
            for (size_t p = c.in.find("\r\n"); p < he; p = c.in.find("\r\n", p + 2)) {
                if (he - p >= 17 && !_strnicmp(c.in.data() + p + 2, "content-length:", 15)) clen = (size_t)strtoull(c.in.data() + p + 17, nullptr, 10);
            }
            if (clen > (8u << 20)) { drop(c); return; }
            if (c.in.size() < he + 4 + clen) return;
            const std::string line = c.in.substr(0, c.in.find("\r\n")), body = c.in.substr(he + 4, clen);
            c.in.erase(0, he + 4 + clen);
            const size_t sp1 = line.find(' '), sp2 = line.find(' ', sp1 + 1);
            const std::string method = line.substr(0, sp1), path = sp2 == std::string::npos ? "" : line.substr(sp1 + 1, sp2 - sp1 - 1);
            if (method == "GET" && path == "/health") reply(c, 200, "OK", "ok", "text/plain");
            else if (method == "GET" && path == "/v1/models") reply(c, 200, "OK", std::string("{\"object\":\"list\",\"data\":[{\"id\":\"") + MODEL + "\",\"object\":\"model\",\"owned_by\":\"slipstream\"}]}");
            else if (method == "POST" && path == "/v1/completions") post_job(c, ci, body, false);
            else if (method == "POST" && path == "/v1/chat/completions") post_job(c, ci, body, true);
            else fail(c, 404, "Not Found", "unknown path");
        }
    }
    void flush(Conn &c) {
        while (!c.out.empty()) {
            const int n = send(c.s, c.out.data(), (int)std::min<size_t>(c.out.size(), 1 << 20), 0);
            if (n > 0) c.out.erase(0, n);
            else { if (WSAGetLastError() != WSAEWOULDBLOCK) drop(c); return; }
        }
    }
    void run() {
        std::vector<WSAPOLLFD> fds; std::vector<int> who; char buf[65536];
        for (;;) {
            fds.clear(); who.clear();
            fds.push_back({ls, POLLRDNORM, 0}); who.push_back(-1);
            fds.push_back({wake_rx, POLLRDNORM, 0}); who.push_back(-2);
            for (int i = 0; i < (int)conns.size(); ++i) if (conns[i].s != INVALID_SOCKET) {
                fds.push_back({conns[i].s, (SHORT)(POLLRDNORM | (conns[i].out.empty() ? 0 : POLLWRNORM)), 0}); who.push_back(i);
            }
            if (WSAPoll(fds.data(), (ULONG)fds.size(), -1) < 0) { fprintf(stderr, "poll failed: %d\n", WSAGetLastError()); return; }
            if (fds[1].revents) {
                while (recv(wake_rx, buf, sizeof buf, 0) > 0) {}
                sh.woken = false;
                std::vector<Outgoing> o; { std::lock_guard<std::mutex> g(sh.mx); o.swap(sh.out); }
                for (Outgoing &x : o) {
                    if (x.conn < 0 || x.conn >= (int)conns.size()) continue;
                    Conn &c = conns[x.conn]; if (c.s == INVALID_SOCKET || c.gen != x.gen) continue;
                    c.out += x.bytes;
                    if (x.end) { c.busy = false; c.job.reset(); }
                }
                for (int i = 0; i < (int)conns.size(); ++i) { Conn &c = conns[i]; if (c.s == INVALID_SOCKET) continue; if (!c.out.empty()) flush(c); if (c.s != INVALID_SOCKET && !c.busy && !c.in.empty()) { parse(c, i); if (c.s != INVALID_SOCKET) flush(c); } }
            }
            for (size_t k = 2; k < fds.size(); ++k) {
                Conn &c = conns[who[k]]; if (c.s == INVALID_SOCKET || !fds[k].revents) continue;
                if (fds[k].revents & (POLLERR | POLLHUP | POLLNVAL)) { drop(c); continue; }
                if (fds[k].revents & POLLRDNORM) {
                    const int n = recv(c.s, buf, sizeof buf, 0);
                    if (n > 0) { c.in.append(buf, n); parse(c, who[k]); }
                    else if (n == 0 || WSAGetLastError() != WSAEWOULDBLOCK) { drop(c); continue; }
                }
                if (c.s != INVALID_SOCKET && !c.out.empty()) flush(c);
            }
            if (fds[0].revents & POLLRDNORM) for (;;) {
                const SOCKET s = accept(ls, nullptr, nullptr); if (s == INVALID_SOCKET) break;
                u_long nb = 1; ioctlsocket(s, FIONBIO, &nb); int one = 1; setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof one);
                int slot = -1; for (int i = 0; i < (int)conns.size(); ++i) if (conns[i].s == INVALID_SOCKET) { slot = i; break; }
                if (slot < 0) { slot = (int)conns.size(); conns.emplace_back(); conns[slot].gen = 1; }
                conns[slot].s = s;
            }
        }
    }
};

// ---------------------------------------------------------------- engine thread
struct Run {                                                 // a request in a slot
    std::shared_ptr<Job> job; int slot = 0, produced = 0, scheduled = 0; bool closing = false, finished = false;
    Utf8Stream u8; std::string text; std::vector<int> ids; clk::time_point t0;
};
struct Slot { std::shared_ptr<Run> run; int fed = 0, pos = 0; bool chunked = false; };   // chunked: the prompt went in by chunks, so the first step still has to deliver the sampling parameters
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
    // front of the step. A chunk has up to pf_cols columns (SERVE_PREFILL_COLS: 64, 128 or 256, default 256) and carries
    // prompt tokens of the slots that have waited longest: per slot whole blocks of PFB tokens, as many as fit, or the
    // rest of its prompt if that is at least pf_min. The engine rounds the state at every PFB-th position, so a
    // slot's arithmetic depends on its prompt only, never on how its tokens were packed or on what else is waiting.
    // Every chunk in flight has its own pinned staging entry.
    static constexpr int PFR = 8, PF_COLS = 256;
    struct PfMail { PfTab tab; int tok[PF_COLS]; };
    int pf_min = 16, pf_cols = 256; std::map<int, cudaGraphExec_t> pf_graphs; PfMail *pf_mail[PFR] = {}; cudaEvent_t pf_ev[PFR] = {}; long long nchunks = 0, chunk_tokens = 0;
    std::deque<Scripted> script; bool scripted = false;
    clk::time_point t_warm; long long done = 0;              // script mode: the time after the first 32 finished steps
    std::vector<Outgoing> pend;

    void init(const char *dir, int slots_, int ctx_) {
        Bmax = slots_; ctx = ctx_;
        if (getenv("SERVE_PREFILL")) pf_min = atoi(getenv("SERVE_PREFILL"));
        if (pf_min > 0) { pf_min = std::max(pf_min, 4); pf_cols = getenv("SERVE_PREFILL_COLS") ? std::max(64, std::min((int)PF_COLS, atoi(getenv("SERVE_PREFILL_COLS")) / 64 * 64)) : PF_COLS; }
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
            t.p[4] = (uint32_t *)bt.gMeta[i]; t.words[4] = 2 * LH * (GR + 2);
            tab.push_back(t);
        }
        n_delta = (int)tab.size();
        CK(cudaMalloc(&tab_dev, tab.size() * sizeof(ResetTab))); CK(cudaMemcpy(tab_dev, tab.data(), tab.size() * sizeof(ResetTab), cudaMemcpyHostToDevice));
        for (StepRec &r : ring) { CK(cudaEventCreateWithFlags(&r.ev, cudaEventDisableTiming)); r.emit.resize(Bmax); }
        if (getenv("SERVE_DEPTH")) DEPTH = std::max(1, std::min((int)MAXD, atoi(getenv("SERVE_DEPTH"))));
        if (getenv("SERVE_MAPPED")) mapped = atoi(getenv("SERVE_MAPPED")) != 0;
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
            for (int n : {16, 32, 64, 128, 256}) if (n <= pf_cols) pf_graph(n);
        }
        for (int n : sizes) for (int head = 0; head < 2; ++head) for (int ctl = 0; ctl < 2; ++ctl) for (int par = 0; par < DEPTH; ++par) graph(n, 1, head != 0, ctl != 0, par);
        for (int n : sizes) for (int ctl = 0; ctl < 2; ++ctl) for (int par = 0; par < DEPTH; ++par) graph(n, 1, true, ctl != 0, par, true);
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
        CK(cudaStreamEndCapture(cap, &g)); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
        bt.base.s = keep;
        return pf_graphs[n] = ge;
    }
    // One chunk with the next segment of the slots that have at least pf_min prompt tokens left before their last, the
    // longest-waiting first, as many as fit in the columns.
    bool launch_chunk() {
        if (pf_min <= 0) return false;
        int cand[256], nc = 0;
        for (int b = 0; b < Bmax; ++b) {
            const Slot &s = slots[b];
            if (!s.run || s.run->finished || s.run->job->cancelled) continue;
            if ((int)s.run->job->prompt.size() - 1 - s.fed < pf_min) continue;
            cand[nc++] = b;
        }
        if (!nc) return false;
        std::sort(cand, cand + nc, [&](int x, int y) { return slots[x].run->t0 != slots[y].run->t0 ? slots[x].run->t0 < slots[y].run->t0 : x < y; });
        const int e = (int)(nchunks % PFR);
        CK(cudaEventSynchronize(pf_ev[e]));                  // the chunk that used this entry PFR chunks ago is done
        PfMail &m = *pf_mail[e];
        const int cap = pf_segcap(pf_cols, pf_min);
        int used = 0; m.tab.nseg = 0;
        for (int i = 0; i < nc && m.tab.nseg < cap; ++i) {
            Slot &s = slots[cand[i]]; const std::vector<int> &pr = s.run->job->prompt;
            const int left = (int)pr.size() - 1 - s.fed, room = pf_cols - used;
            // Whole blocks of PFB, and the rest after them if it is worth a chunk of its own (else it goes by steps):
            // exactly the positions that chunks of PFB columns would take. s.fed is a multiple of PFB here.
            const int tail = left % PFB, all = left - tail + (tail >= pf_min ? tail : 0);
            const int n = all <= room ? all : room / PFB * PFB;
            if (n <= 0) continue;
            m.tab.seg[m.tab.nseg++] = Pf{cand[i], s.pos, n, used, s.fed == 0, 0, 0, 0};
            for (int k = 0; k < n; ++k) m.tok[used + k] = pr[s.fed + k];
            used += n; s.fed += n; s.pos += n; s.chunked = true; chunk_tokens += n;
        }
        int cols = 16; while (cols < used) cols *= 2;
        for (int k = used; k < cols; ++k) m.tok[k] = 0;
        // The segment count of the graph is its column count's cap; a wider graph than needed takes more segments.
        while (pf_segcap(cols, pf_min) < m.tab.nseg) cols *= 2;
        CK(cudaMemcpyAsync(bt.pf, &m.tab, sizeof(PfTab), cudaMemcpyHostToDevice, bt.base.s));
        CK(cudaMemcpyAsync(bt.ptok, m.tok, cols * sizeof(int), cudaMemcpyHostToDevice, bt.base.s));
        CK(cudaGraphLaunch(pf_graph(cols), bt.base.s));
        CK(cudaEventRecord(pf_ev[e], bt.base.s));
        ++nchunks;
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
        CK(cudaStreamEndCapture(cap, &g)); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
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
        return ",\"usage\":{\"prompt_tokens\":" + std::to_string(p) + ",\"completion_tokens\":" + std::to_string(r.produced) + ",\"total_tokens\":" + std::to_string(p + r.produced) + "}";
    }
    void finish(Run &r, std::string piece, const char *why) {
        r.finished = true;
        r.u8.push("", piece, true);
        if (r.job->conn < 0) {                               // scripted request: print the ids
            printf("REQ %s:", r.job->id.c_str()); for (int v : r.ids) printf(" %d", v); printf("\n");
            return;
        }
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
            ++r.produced; ++ntok; r.ids.push_back(t);
            const bool eos = !r.job->ignore_eos && tok.is_eos(t);
            tb.clear(); piece.clear();
            if (!eos && !tok.is_special(t)) tok.bytes(t, tb);
            r.u8.push(tb, piece);
            const char *why = eos ? "stop" : r.closing && r.produced == r.scheduled ? "length" : nullptr;
            if (why) { finish(r, piece, why); if (slots[r.slot].run == rp) slots[r.slot].run.reset(); continue; }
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
        for (int b = 0; b < Bmax && !waiting.empty(); ++b) {
            if (slots[b].run) continue;
            std::shared_ptr<Job> j = waiting.front(); waiting.pop_front();
            if (j->cancelled) { --b; continue; }
            auto r = std::make_shared<Run>(); r->job = j; r->slot = b; r->t0 = clk::now();
            slots[b].run = r; slots[b].fed = 0; slots[b].pos = 0; slots[b].chunked = false;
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
            while (!script.empty() && script.front().step <= nsteps) { waiting.push_back(script.front().job); script.pop_front(); }
            if ((int)inflight.size() < DEPTH && launch()) continue;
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
            if (!scripted && nchunks) { fprintf(stderr, "[serve] %lld prompt tokens went in as %lld chunks so far\n", chunk_tokens, nchunks); }
            if (ntok > btok0) {                              // going idle: what the busy period did, as the engine saw it
                const double dt = ms(busy0, clk::now()) / 1e3;
                fprintf(stderr, "[serve] busy %.3f s: %lld steps, %lld tokens, %.0f tok/s, %.0f us/step\n", dt, nsteps - bsteps0, ntok - btok0, (ntok - btok0) / dt, dt * 1e6 / (nsteps - bsteps0));
            }
            std::unique_lock<std::mutex> g(sh.mx);
            sh.cv.wait(g, [&] { return !sh.jobs.empty(); });
            last = busy0 = clk::now(); tok0 = btok0 = ntok; steps0 = bsteps0 = nsteps;
        }
    }
};

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "usage: serve <weights dir> <slots> [port | --script <file>]\n"); return 2; }
    const int slots = atoi(argv[2]), ctx = getenv("ENGINE_CTX") ? atoi(getenv("ENGINE_CTX")) : 1024;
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
        if (sv.done > 64) fprintf(stderr, ", %.1f us/step after the first 32", ms(sv.t_warm, clk::now()) * 1e3 / (sv.done - 32));
        fprintf(stderr, "\n");
        return 0;
    }
    const int port = argc > 3 ? atoi(argv[3]) : 8212;
    if (port == 1234 || port < 1 || port > 65535) { fprintf(stderr, "refusing port %d\n", port); return 2; }
    static Net net(sv.sh, sv.tok, ctx);
    if (!net.open(port)) { fprintf(stderr, "cannot listen on 127.0.0.1:%d (error %d)\n", port, WSAGetLastError()); return 1; }
    fprintf(stderr, "[serve] listening on http://127.0.0.1:%d/v1\n", port);
    std::thread([] { net.run(); }).detach();
    sv.run();
    return 0;
}
