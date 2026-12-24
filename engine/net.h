// The network side of the servers: one thread owns all sockets, accepts, reads and tokenizes requests, and writes
// what the engine thread posts (already framed as HTTP). Included after the engine (Samp), tok.h and json.h.
#pragma once
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <ctime>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <random>
#include "mcp.h"
#include "text_stop.h"
#include "vision.h"

// ---------------------------------------------------------------- shared between the two threads
struct Job {
    ImageRows images;
    int conn = -1; uint32_t gen = 0;
    std::vector<int> prompt; int max_tokens = 256;
    Samp sp{1.0f, 1.0f, 0, 0};                               // the API's defaults: temperature 1, no cut; temperature 0 = greedy
    bool warm = false;                                       // the request names a temperature (serve_q4.cu is greedy where it does not)
    bool stream = false, ignore_eos = false, usage = false, chat = false;
    std::vector<std::string> stop;
    bool managed_mcp = false;                                // set by the network transport, not request JSON
    bool m5_suppress_tools = false;                          // Mistral's explicit tool_choice=none
    std::vector<int> prefix;                                 // chat hook: the ids the prompt ends with that belong to the reply (the think prefix)
    bool echo = false;                                       // chat hook: the client sends the reasoning of earlier replies back
    JVal tools;                                              // chat hook: the request's tools, whose schemas type the arguments of its calls
    std::atomic<bool> cancelled{false};
    std::string id; long long created = 0;
    std::chrono::steady_clock::time_point at[3];             // the request is whole, its JSON is read, its ids are there
    std::chrono::steady_clock::time_point first, hit, taken, token, sent; int parts = 0; double tokms = 0;   // ENGINE_STAMPS: its first bytes are read, (parse found it whole), the engine has it, its first token, its reply handed over
};
struct Outgoing { int conn; uint32_t gen; std::string bytes; bool end; bool mcp_prompt = false; };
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
    const bool stamps = getenv("ENGINE_STAMPS") && atoi(getenv("ENGINE_STAMPS")); double tokms = 0;
    struct Conn { std::chrono::steady_clock::time_point first, hit; int parts = 0; bool line = false; SOCKET s = INVALID_SOCKET; uint32_t gen = 0; std::string in, out; std::shared_ptr<Job> job; std::shared_ptr<slip_mcp::Loop> mcp; bool busy = false, close_after = false; };
    Shared &sh; Tok &tok; int ctx, vocab = 0; SOCKET ls = INVALID_SOCKET, wake_rx = INVALID_SOCKET;
    // A model with its own chat protocol builds the prompt of a chat request itself (false: err goes back as a 400).
    std::function<bool(const JVal &, Job &, std::string &)> chat_fn;
    bool text_stop = false;
    std::vector<Conn> conns; long long seq = 0; std::mt19937 rng{std::random_device{}()};
    // The interface the engine ships with, held in memory. A request never names a file: the three paths below map
    // to three fixed names, read once at start, so there is no path from the network to the file system at all and
    // nothing to traverse. The engine thread never sees any of this - the network thread answers from a string.
    std::string ui_html, ui_css, ui_js, info;
    Net(Shared &s, Tok &t, int c) : sh(s), tok(t), ctx(c) {}

    slip_mcp::Config mcp_config;
    std::atomic<int> mcp_workers{0};
    void start_mcp(Conn &c, int ci, const std::string &headers, const std::string &body) {
        if (mcp_config.servers.empty()) return fail(c,404,"Not Found","MCP disabled");
        if (!mcp_config.authorized(headers)) return fail(c,403,"Forbidden","MCP authorization required");
        if (body.size() > 1048576) return fail(c,400,"Bad Request","MCP input exceeds 1 MiB");
        if (mcp_workers.load()>=16) return fail(c,429,"Too Many Requests","MCP worker limit reached");
        ++mcp_workers;
        c.busy = true;
        try {
            c.mcp = std::make_shared<slip_mcp::Loop>();
            std::thread([this, ci, gen=c.gen, loop=c.mcp, body] {
                auto post = [&](std::string bytes, bool prompt) {
                    { std::lock_guard<std::mutex> g(sh.mx);
                      sh.out.push_back({ci,gen,std::move(bytes),true,prompt}); }
                    sh.wake();
                };
                Conn result;
                try {
                    auto output = loop->run(mcp_config, body, [&](std::string prompt){ post(std::move(prompt),true); });
                    reply(result,200,"OK",output);
                } catch (const slip_mcp::Error &e) {
                    fail(result,e.code,e.code==400 ? "Bad Request" : e.code==429 ? "Too Many Requests" : "Bad Gateway",e.reason);
                } catch (...) { fail(result,502,"Bad Gateway","MCP transport failed"); }
                --mcp_workers;
                post(std::move(result.out),false);
            }).detach();
        } catch (...) {
            c.busy = false; c.mcp.reset(); --mcp_workers;
            fail(c,503,"Service Unavailable","Cannot start MCP worker");
        }
    }

    bool open(int port) {
        if (chat_fn) mcp_config.load(port);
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
        if (c.mcp) c.mcp->stop();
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
        const auto whole = std::chrono::steady_clock::now();
        JParse jp{body.data(), body.data() + body.size()}; jp.strict_stop = text_stop;
        const JVal j = jp.val(); const auto read = std::chrono::steady_clock::now();
        if (!jp.ok || j.t != JVal::Obj) return fail(c, 400, "Bad Request", "the body is not a JSON object");
        auto job = std::make_shared<Job>(); job->chat = chat; job->conn = ci; job->gen = c.gen;
        job->managed_mcp = bool(c.mcp);
        if (text_stop && !TextStop::read(j.get("stop"), job->stop))
            return fail(c, 400, "Bad Request", "stop must contain at most four nonempty UTF-8 strings of at most 1024 bytes each");
        if (chat && chat_fn) { std::string err; if (!chat_fn(j, *job, err)) return fail(c, 400, "Bad Request", err.c_str()); }
        else if (chat) {
            const JVal *m = j.get("messages");
            if (!m || m->t != JVal::Arr || m->a.empty()) return fail(c, 400, "Bad Request", "messages must be a non-empty array");
            std::string text;
            for (const JVal &msg : m->a) {
                const JVal *role = msg.get("role"), *ct = msg.get("content");
                if (!role || role->t != JVal::Str || !ct) return fail(c, 400, "Bad Request", "every message needs a role and content");
                text += "<|im_start|>" + role->s + "\n" + content(*ct) + "<|im_end|>\n";
            }
            // Whether the client sends a reply back whole, its reasoning in it: seen in its history, and in a first turn taken from the last one seen.
            static bool habit = false; bool old = false, sent = false;
            for (const JVal &msg : m->a) if (msg.get("role")->s == "assistant") { old = true; if (content(*msg.get("content")).find("</think>") != std::string::npos) sent = true; }
            if (old) habit = sent; job->echo = habit;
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
        for (int id : job->prompt) if (id < 0 || id >= vocab) return fail(c, 400, "Bad Request", "token id out of range");
        if (job->prompt.empty()) job->prompt.push_back((int)tok.eos[0]);
        if ((int)job->prompt.size() >= ctx) return fail(c, 400, "Bad Request", "the prompt does not fit in the context");
        const JVal *mt = j.get("max_tokens"); if (!mt) mt = j.get("max_completion_tokens");
        job->max_tokens = mt && mt->t == JVal::Num ? (int)mt->n : 256;
        if (job->max_tokens < 1) return fail(c, 400, "Bad Request", "max_tokens must be at least 1");
        job->max_tokens = std::min(job->max_tokens, ctx - (int)job->prompt.size() + 1);
        if (const JVal *v = j.get("temperature")) if (v->t == JVal::Num) { job->sp.temp = (float)std::max(0.0, std::min(100.0, v->n)); job->warm = true; }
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
        job->first = c.first; job->hit = c.hit; job->parts = c.parts; job->tokms = chat ? tokms : 0; c.parts = 0; c.line = stamps;
        job->at[0] = whole; job->at[1] = read; job->at[2] = std::chrono::steady_clock::now();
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
            if (clen > ((ImageRows::enabled("q4") || ImageRows::enabled("m5") ? 18u : 8u) << 20)) { drop(c); return; }
            if (c.in.size() < he + 4 + clen) return;
            c.hit = std::chrono::steady_clock::now();
            const std::string line = c.in.substr(0, c.in.find("\r\n")), body = c.in.substr(he + 4, clen);
            const size_t sp1 = line.find(' '), sp2 = line.find(' ', sp1 + 1);
            const std::string method = line.substr(0, sp1), path = sp2 == std::string::npos ? "" : line.substr(sp1 + 1, sp2 - sp1 - 1);
            const bool managed = method == "POST" && path == "/v1/mcp/chat/completions";
            std::string headers;
            if (managed) headers = c.in.substr(0,he+2);
            c.in.erase(0, he + 4 + clen);
            if (managed) start_mcp(c,ci,headers,body);
            else if (method == "GET" && (path == "/" || path == "/index.html") && !ui_html.empty()) reply(c, 200, "OK", ui_html, "text/html; charset=utf-8");
            else if (method == "GET" && path == "/app.css" && !ui_css.empty()) reply(c, 200, "OK", ui_css, "text/css; charset=utf-8");
            else if (method == "GET" && path == "/app.js" && !ui_js.empty()) reply(c, 200, "OK", ui_js, "text/javascript; charset=utf-8");
            else if (method == "GET" && path == "/v1/info" && !info.empty()) reply(c, 200, "OK", info);
            else if (method == "GET" && path == "/health") reply(c, 200, "OK", "ok", "text/plain");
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
                    if (c.mcp) {
                        if (x.mcp_prompt) {
                            // Keep normal tokenization, scheduling and context checks on their owning thread.
                            c.busy = false;
                            std::string pending; pending.swap(c.out);
                            post_job(c,x.conn,x.bytes,true);
                            if (!c.busy) { c.busy = true; c.mcp->deliver(std::move(c.out)); }
                            c.out.swap(pending);
                            continue;
                        }
                        if (c.job) {
                            // Non-streaming model jobs post one complete HTTP response.
                            if (x.end) { c.job.reset(); c.mcp->deliver(std::move(x.bytes)); }
                            continue;
                        }
                        c.mcp.reset();
                    }
                    c.out += x.bytes;
                    if (c.line && c.job && !x.bytes.empty()) {   // ENGINE_STAMPS: the request's way through the server, each leg in ms; the first number is the clock itself (the performance counter), for a client on this machine
                        const auto got = std::chrono::steady_clock::now(); flush(c); if (c.s == INVALID_SOCKET) continue;
                        const auto out = std::chrono::steady_clock::now(); const Job &j = *c.job; c.line = false;
                        const auto d = [](std::chrono::steady_clock::time_point a, std::chrono::steady_clock::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
                        fprintf(stderr, "[net] first %.3f  prompt %zu  reads %d  body %.3f  copy %.3f  json %.3f  tokenizer %.3f  template %.3f  queue %.3f  engine %.3f  reply %.3f  wake %.3f  write %.3f  out %.3f  id %s\n",
                                std::chrono::duration<double, std::milli>(j.first.time_since_epoch()).count(), j.prompt.size(), j.parts, d(j.first, j.hit), d(j.hit, j.at[0]), d(j.at[0], j.at[1]), j.tokms,
                                d(j.at[1], j.at[2]) - j.tokms, d(j.at[2], j.taken), d(j.taken, j.token), d(j.token, j.sent), d(j.sent, got), d(got, out), std::chrono::duration<double, std::milli>(out.time_since_epoch()).count(), j.id.c_str());
                    }
                    if (x.end) { c.busy = false; c.job.reset(); }
                }
                for (int i = 0; i < (int)conns.size(); ++i) { Conn &c = conns[i]; if (c.s == INVALID_SOCKET) continue; if (!c.out.empty()) flush(c); if (c.s != INVALID_SOCKET && !c.busy && !c.in.empty()) { parse(c, i); if (c.s != INVALID_SOCKET) flush(c); } }
            }
            for (size_t k = 2; k < fds.size(); ++k) {
                Conn &c = conns[who[k]]; if (c.s == INVALID_SOCKET || !fds[k].revents) continue;
                if (fds[k].revents & (POLLERR | POLLHUP | POLLNVAL)) { drop(c); continue; }
                if (fds[k].revents & POLLRDNORM) {
                    const int n = recv(c.s, buf, sizeof buf, 0);
                    if (n > 0) { if (c.in.empty()) { c.first = std::chrono::steady_clock::now(); c.parts = 0; } ++c.parts; c.in.append(buf, n); parse(c, who[k]); }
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
