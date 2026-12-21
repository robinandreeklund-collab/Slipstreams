// Mistral 5 Nano over HTTP: one request at a time, the engine of m5.cu as it is.
//
//   serve-m5.exe <packed dir> [port] [--spec] [--no-long-read] [--expert-use <file>] [--use-fixed] [--no-lock] [--ids <file>]
//       POST /v1/completions, /v1/chat/completions; GET /health, /v1/models, /v1/info
//
// The network thread (net.h) reads a request, turns it into ids by the model's chat protocol (chat_m5.h) and hands it
// over; this thread reads the prompt, writes the reply a token at a time and posts what the client gets, framed.
// A request that arrives while another is written waits its turn. Nothing of an earlier request is kept: every
// prompt is read from its first token.
//
// Greedy unless the request names a temperature above zero; then a draw (temperature, top_k, top_p, seed): the top_k
// largest logits (all where top_k is 0), divided by the temperature, their softmax, the smallest set of them whose
// chances reach top_p, drawn with the draw of the token's own index (a hash of the seed and the index), so that a reply
// written with drafts (--spec) is the reply written a token at a time. Where top_k is 1 to 64 (and greedily) the card
// keeps the logits and gives the host only the best of them (--host-head: all logits to the host, as before).
// The draw by index replaced a generator per request: a drawn reply with a given seed is not the one this server
// wrote before that change (greedy replies are unchanged). This server has had no release and no users.
//
// --expert-use <file>: the record of which experts are chosen, read at the start to fill the card and written after
// every request, so that a start is filled from what the server was asked and not from a text chosen beforehand.
// A prompt of 384 tokens or more is read in wide pieces (m5_prompt.cuh and the rest; --long-read <n>: from n tokens;
// --no-long-read: a token or a batch at a time, whatever its length). The same rounding, another order of addition: the last
// bits of the logits are not the token path's.
// ENGINE_MEMFLOOR: MB of the card the experts' places leave unused, all programs counted (2600).
// ENGINE_CTX: the positions a text may have (8192). --ids <file>: no network; a line of prompt ids a request,
// "<max tokens> <id> <id> ...", the reply's ids to stdout, to set the server's replies beside the command's.
#define M5_NO_MAIN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <cuda_fp8.h>
#include <functional>
#include "m5.cu"
namespace m5 {   // --long-read
#include "m5_prompt.cuh"
#include "m5_prompt_prod.cuh"
#include "m5_prompt_rest.cuh"
#include "m5_prompt_route.cuh"
#include "m5_prompt_attn.cuh"
#include "m5_prompt_lend.cuh"
#include "m5_prompt_pass.cuh"
}
struct Samp { float temp, top_p; int top_k; unsigned seed; };   // net.h: what a request says of how to draw
#include "tok.h"
#include "json.h"
#include "chat_m5.h"
#include "net.h"
#include <thread>

using clk = std::chrono::steady_clock;
static double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

struct Server5 {
    Shared sh; Tok tok; m5::Engine e; int ctx = 0; long long ncalls = 0; bool keep_use = true, spec = false, host_head = false;
    std::vector<Outgoing> pend;
    std::unique_ptr<m5::LongRead> lr; int long_from = 384, long_way = m5::LongRead::AS_NEEDED; bool long_said = false;   // --long-read [n, 384]: a prompt of n tokens or more is read by it (--no-long-read: none is); --long-close 0, 1, 2: the experts back first, behind the reply, as needed (2)
    bool read_long_spec(const std::vector<int> &ids) { if (!lr || (int)ids.size() < long_from || !lr->prompt_spec(ids, long_way)) return false; e.logits_host = true; return true; }   // the drafter's rows too
    bool read_long(const std::vector<int> &ids) { if (!lr || (int)ids.size() < long_from || !lr->prompt(ids, long_way)) return false; e.logits_host = true; return true; }

    struct Run {
        std::shared_ptr<Job> job; std::vector<int> ids; clk::time_point t0, t1; int produced = 0; bool first = true;
        Utf8Stream u8; std::string acc[2]; std::vector<ChatM5::Call> calls; int ncall = 0;   // acc: reasoning, content
    };

    // ---- the next token: from the best C logits of a row (the higher first, equal values by the lower index), or all
    static int draw(const float *v, const int *id, int C, const Samp &sp, bool warm, uint64_t ix) {
        if (!warm || !(sp.temp > 0.0f)) return id[0];
        const int k = sp.top_k > 0 ? std::min(sp.top_k, C) : C; std::vector<double> pr(k); double z = 0;
        for (int i = 0; i < k; ++i) { pr[i] = std::exp(((double)v[i] - v[0]) / sp.temp); z += pr[i]; }
        int m = 0; double acc = 0; while (m < k) { acc += pr[m] / z; ++m; if (acc >= sp.top_p) break; }
        double zm = 0; for (int i = 0; i < m; ++i) zm += pr[i];
        uint64_t x = (uint64_t)sp.seed + 0x9e3779b97f4a7c15ULL * ix;   // splitmix64 of the seed and the token's index
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL; x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; x ^= x >> 31;
        const double u = (double)(x >> 11) * 0x1.0p-53 * zm; double cum = 0;
        for (int i = 0; i < m; ++i) { cum += pr[i]; if (u < cum) return id[i]; }
        return id[m - 1];
    }
    static int drawn_c(const Samp &sp, bool warm) { return !warm || !(sp.temp > 0.0f) ? 1 : sp.top_k >= 1 && sp.top_k <= 64 ? sp.top_k : 0; }
    // from all the logits on the host (h): the same draw, its candidates sorted on the host
    static int draw_all(const float *h, const Samp &sp, bool warm, uint64_t ix) {
        const int n = m5::nV; int best = 0; for (int i = 1; i < n; ++i) if (h[i] > h[best]) best = i;
        if (!warm || !(sp.temp > 0.0f)) return best;
        const int k = sp.top_k > 0 ? std::min(sp.top_k, n) : n; static std::vector<int> c; c.resize(n); for (int i = 0; i < n; ++i) c[i] = i;
        std::partial_sort(c.begin(), c.begin() + k, c.end(), [&](int a, int b) { return h[a] > h[b] || (h[a] == h[b] && a < b); });
        static std::vector<float> v; v.resize(k); for (int i = 0; i < k; ++i) v[i] = h[c[i]];
        return draw(v.data(), c.data(), k, sp, warm, ix);
    }

    // ---- replies (the forms of serve_q4.cu)
    void post(const Run &r, std::string bytes, bool end) { pend.push_back(Outgoing{r.job->conn, r.job->gen, std::move(bytes), end}); }
    void send() { if (pend.empty()) return; { std::lock_guard<std::mutex> g(sh.mx); for (Outgoing &o : pend) sh.out.push_back(std::move(o)); } pend.clear(); sh.wake(); }
    static void frame(std::string &o, const std::string &json) {                     // one server-sent event as an HTTP chunk
        char h[16]; snprintf(h, sizeof h, "%zx\r\n", json.size() + 8); o += h; o += "data: "; o += json; o += "\n\n\r\n";
    }
    static std::string head_json(const Run &r) {
        return "{\"id\":\"" + r.job->id + "\",\"object\":\"" + (r.job->chat ? (r.job->stream ? "chat.completion.chunk" : "chat.completion") : "text_completion")
               + "\",\"created\":" + std::to_string(r.job->created) + ",\"model\":\"" + MODEL + "\"";
    }
    static std::string finish_json(const char *why) { std::string o = ",\"finish_reason\":"; if (why) { o += "\""; o += why; o += "\""; } else o += "null"; return o; }
    // The engine's own clock: the time to the first token, the time the rest took and the rate over that stretch.
    static std::string usage(const Run &r) {
        const int p = (int)r.job->prompt.size(); char t[160] = "";
        if (r.produced) {
            const double ttft = ms(r.t0, r.t1), rest = ms(r.t1, clk::now());
            snprintf(t, sizeof t, ",\"ttft_ms\":%.2f,\"decode_ms\":%.2f,\"tokens_per_second\":%.1f", ttft, rest, r.produced > 1 && rest > 0 ? (r.produced - 1) * 1e3 / rest : 0.0);
        }
        return ",\"usage\":{\"prompt_tokens\":" + std::to_string(p) + ",\"completion_tokens\":" + std::to_string(r.produced) + ",\"total_tokens\":" + std::to_string(p + r.produced) +
            ",\"prompt_tokens_details\":{\"cached_tokens\":0}" + t + "}";
    }
    std::string role(Run &r) { if (!r.first) return ""; r.first = false; return "\"role\":\"assistant\","; }
    // One streamed piece: reasoning (0) or content (1); a text completion has only its text.
    void text(Run &r, int ch, const std::string &piece) {
        if (piece.empty() || r.job->conn < 0) return;
        r.acc[ch] += piece;
        if (!r.job->stream) return;
        std::string d = ",\"choices\":[{\"index\":0,";
        if (!r.job->chat) { d += "\"text\":\""; jesc(piece, d); d += "\""; }
        else { d += "\"delta\":{" + role(r); d += ch == 0 ? "\"reasoning_content\":\"" : "\"content\":\""; jesc(piece, d); d += "\"}"; }
        std::string o; frame(o, head_json(r) + d + finish_json(nullptr) + "}]}"); post(r, std::move(o), false);
    }
    // A piece of a tool call: its name once, when its arguments begin, then the arguments as the model writes them.
    void call_piece(Run &r, const ChatM5::Stream::Piece &p) {
        const bool named = p.kind == ChatM5::Stream::Name;
        if (named) { r.calls.push_back(ChatM5::Call{p.text, ""}); ++r.ncall; } else if (!r.calls.empty()) r.calls.back().arguments += p.text;
        if (!r.job->stream || r.job->conn < 0 || r.calls.empty()) return;
        std::string d = ",\"choices\":[{\"index\":0,\"delta\":{" + role(r) + "\"tool_calls\":[{\"index\":" + std::to_string(r.ncall - 1);
        if (named) d += ",\"id\":\"call_" + std::to_string(++ncalls) + "\",\"type\":\"function\"";
        d += ",\"function\":{"; if (named) { d += "\"name\":\""; jesc(p.text, d); d += "\","; } d += "\"arguments\":\""; if (!named) jesc(p.text, d); d += "\"}}]}";
        std::string o; frame(o, head_json(r) + d + finish_json(nullptr) + "}]}"); post(r, std::move(o), false);
    }
    void pieces(Run &r, const std::vector<ChatM5::Stream::Piece> &ps) {
        for (const ChatM5::Stream::Piece &p : ps) {
            if (p.kind == ChatM5::Stream::Content) text(r, 1, p.text);
            else if (p.kind == ChatM5::Stream::Reasoning) text(r, 0, p.text);
            else call_piece(r, p);
        }
    }
    void finish(Run &r, const char *why) {
        if (r.job->conn < 0) { printf("REQ %s:", r.job->id.c_str()); for (int v : r.ids) printf(" %d", v); printf("\n"); fflush(stdout); return; }
        // What the client gets as calls is what the reply reads as when it is whole (chat_m5.h, parse): a call that is
        // cut off or whose arguments are no JSON object is left out there, and was streamed as the model wrote it.
        std::vector<ChatM5::Call> calls;
        if (r.job->chat) { ChatM5 cq(tok); ChatM5::Reply rep; cq.parse(r.job->prefix, r.ids, rep); calls = rep.calls; }
        if (!calls.empty() && !strcmp(why, "stop")) why = "tool_calls";
        std::string o;
        if (r.job->stream) {
            std::string c = ",\"choices\":[{\"index\":0,";
            if (!r.job->chat) c += "\"text\":\"\""; else { c += "\"delta\":{"; if (r.first) c += "\"role\":\"assistant\""; c += "}"; }
            frame(o, head_json(r) + c + finish_json(why) + "}]}");
            if (r.job->usage) frame(o, head_json(r) + ",\"choices\":[]" + usage(r) + "}");
            o += "e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n";
        } else {
            std::string c = ",\"choices\":[{\"index\":0,";
            if (!r.job->chat) { c += "\"text\":\""; jesc(r.acc[1], c); c += "\""; }
            else {
                c += "\"message\":{\"role\":\"assistant\",\"content\":\""; jesc(r.acc[1], c); c += "\"";
                if (!r.acc[0].empty()) { c += ",\"reasoning_content\":\""; jesc(r.acc[0], c); c += "\""; }
                if (!calls.empty()) {
                    c += ",\"tool_calls\":[";
                    for (size_t i = 0; i < calls.size(); ++i) {
                        if (i) c += ",";
                        c += "{\"id\":\"call_" + std::to_string(++ncalls) + "\",\"type\":\"function\",\"function\":{\"name\":\""; jesc(calls[i].name, c);
                        c += "\",\"arguments\":\""; jesc(calls[i].arguments, c); c += "\"}}";
                    }
                    c += "]";
                }
                c += "}";
            }
            const std::string body = head_json(r) + c + finish_json(why) + "}]" + usage(r) + "}";
            char h[160]; snprintf(h, sizeof h, "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %zu\r\nConnection: keep-alive\r\n\r\n", body.size());
            o = h; o += body;
        }
        post(r, std::move(o), true);
    }

    // ---- one request, from its first prompt token to its last reply token
    void serve(const std::shared_ptr<Job> &job) {
        Run r; r.job = job; r.t0 = clk::now();
        ChatM5 cq(tok); ChatM5::Stream st(cq);
        if (job->chat) { std::vector<ChatM5::Stream::Piece> ps; for (int v : job->prefix) st.push(v, ps); }   // a reply the model goes on writing: where it stands, nothing of it sent again
        const Samp sp = job->sp; const bool warm = job->warm; const int C = host_head ? 0 : drawn_c(sp, warm);
        e.pick_now = false;                                   // the first token after the prompt from the logits on the host
        const char *why = "length"; bool left = false;
        // a token: emitted, streamed; false when the reply ends
        const auto emit = [&](int t) -> bool {
            if (!r.produced) r.t1 = clk::now();
            ++r.produced; r.ids.push_back(t);
            const bool eos = tok.is_eos(t) && !job->ignore_eos;
            if (!eos) {
                if (job->chat) { std::vector<ChatM5::Stream::Piece> ps; st.push(t, ps); pieces(r, ps); }
                else { std::string b, piece; if (!tok.is_special(t)) tok.bytes(t, b); r.u8.push(b, piece); text(r, 1, piece); }
            }
            send();
            if (eos) { why = "stop"; return false; }
            if (r.produced >= job->max_tokens || e.n_seen + 1 >= ctx) return false;
            if (job->cancelled) { fprintf(stderr, "[serve] %s: the client left after %d tokens\n", job->id.c_str(), r.produced); left = true; return false; }
            return true;
        };
        if (lr) lr->refill.stop(e); e.reset();
        if (spec) {
            e.spec_reset(); e.pick_c = C; if (!read_long_spec(job->prompt)) e.spec_read(job->prompt);
            e.spec_write(job->prompt, [&](const float *h, uint64_t ix) { return draw_all(h, sp, warm, ix); },
                         [&](const float *v, const int *id, int c, uint64_t ix) { return draw(v, id, c, sp, warm, ix); }, emit);
            if (left) return;
            fprintf(stderr, "[serve] %s: %lld rounds, %.2f words a round; windows of 1, 2, 4: %lld, %lld, %lld; the copy %lld rounds; paused: the drafter %lld rounds (%lld rows waited), the copy %lld; costs at the start 1 %.2f, 2 %.2f, 4 %.2f, at the end 1 %.2f, 2 %.2f, 4 %.2f, a draft %.2f ms; the rule's recent acceptance (the last 50 or so of its own rounds) %.2f %.2f %.2f\n", job->id.c_str(),
                    e.sp_rounds, (double)e.sp_words / std::max(e.sp_rounds, 1LL), e.sp_win[1], e.sp_win[2], e.sp_win[4], e.sp_copy, e.sp_paused, e.sp_deferred, e.sp_cpaused, e.cw0[1], e.cw0[2], e.cw0[4], e.cw[1], e.cw[2], e.cw[4], e.cdraft, e.cqm[0], e.cqm[1], e.cqm[2]);
            double t[8] = {}; for (const auto &q : e.sp_rec) for (int c = 0; c < 8; ++c) t[c] += q.t[c]; const double R = (double)std::max<size_t>(e.sp_rec.size(), 1);
            fprintf(stderr, "[serve] %s: exploring rounds %lld, %.2f words a round, %.2f ms a round; the copy tried %lld rounds, %.2f words a round; the copy's tables at the end %.2f %.2f %.2f %.2f\n", job->id.c_str(), e.sp_xr, (double)e.sp_xw / std::max(e.sp_xr, 1LL), e.sp_xt / std::max(e.sp_xr, 1LL),
                    e.sp_cxr, (double)e.sp_cxw / std::max(e.sp_cxr, 1LL), e.cpq[0], e.cpq[1], e.cpq[2], e.cpq[3]);
            fprintf(stderr, "[serve] %s: ms a round: drafter steps %.2f, screened head %.2f, window batch %.2f, window head %.2f, host pick %.2f, drafter rows %.2f, rest %.2f, all %.2f\n", job->id.c_str(), t[0] / R, t[1] / R, t[2] / R, t[3] / R, t[4] / R, t[5] / R, t[6] / R, t[7] / R);
        } else {
            if (!read_long(job->prompt)) e.forward(job->prompt, "", false);   // --long-read (only without --spec)
            int t = draw_all(e.hlogits, sp, warm, (uint64_t)(e.n_seen + 1));
            while (emit(t)) {
                if (lr) lr->refill.step(e);
                if (C > 0) { e.step(t, false); e.head_best(1, C); t = draw(e.hcv, e.hci, C, sp, warm, (uint64_t)(e.n_seen + 1)); }
                else { e.forward({t}, "", false); t = draw_all(e.hlogits, sp, warm, (uint64_t)(e.n_seen + 1)); }
            }
            if (left) return;
        }
        if (job->chat) { std::vector<ChatM5::Stream::Piece> ps; st.end(ps); pieces(r, ps); }
        else { std::string piece; r.u8.push("", piece, true); text(r, 1, piece); }
        finish(r, why); send();
        if (keep_use) e.use_write();                         // the record of expert use follows the requests: the next start fills the card from them
        const double rest = ms(r.t1, clk::now());
        fprintf(stderr, "[serve] %s: %d prompt tokens, first token after %.1f ms, %d tokens, %.1f tokens/s\n", job->id.c_str(), (int)job->prompt.size(), ms(r.t0, r.t1), r.produced, r.produced > 1 && rest > 0 ? (r.produced - 1) * 1e3 / rest : 0.0);
    }

    void run() {
        for (;;) {
            std::shared_ptr<Job> job;
            { std::unique_lock<std::mutex> g(sh.mx); sh.cv.wait(g, [&] { return !sh.jobs.empty(); }); job = std::move(sh.jobs.front()); sh.jobs.pop_front(); }
            if (!job->cancelled) serve(job);
        }
    }
};

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: serve-m5 <packed dir> [port] [--expert-use <file>] [--no-lock] [--ids <file>]\n"); return 2; }
    static Server5 sv; int port = 8213; std::string script; sv.e.lock_experts = true; bool row = false, warm_g = true;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--expert-use" && i + 1 < argc) sv.e.use_file = argv[++i];
        else if (a == "--no-lock") sv.e.lock_experts = false;
        else if (a == "--use-fixed") sv.keep_use = false;      // the record is read and never written: for a run whose questions must not shape the next start (a test suite)
        else if (a == "--gdp-i8") sv.e.gdp_i8 = true;          // the default since step 16
        else if (a == "--gdp-bf16") sv.e.gdp_i8 = false;       // the release's own 16 bits
        else if (a == "--head-bf16") sv.e.head_i8 = false;
        else if (a == "--head-i8") sv.e.head_i8 = true;
        else if (a == "--head-mapped") sv.e.head_mapped = true;   // the head writes its logits into the host's memory, as before
        else if (a == "--map-experts") sv.e.map_experts = true;   // the experts' host memory asked for with the mapping to the card
        else if (a == "--card-read") { sv.e.map_experts = sv.e.card_experts = true; sv.e.card_write = false; }   // the card keeps the places while a prompt is read
        else if (a == "--side-pick") { sv.e.map_experts = sv.e.card_experts = sv.e.side_on = sv.e.side_pick = true; }
        else if (a == "--side") { sv.e.map_experts = sv.e.card_experts = sv.e.side_on = true; }   // a token's routed experts on a second stream beside the mixer
        else if (a == "--card-experts") sv.e.map_experts = sv.e.card_experts = true;   // the card chooses, places and fetches the experts
        else if (a == "--row") row = true;                     // the token's kernels in one row, the host's choice of experts: what the default is checked against
        else if (a == "--step") sv.e.rstep = true;             // the default since step 21
        else if (a == "--lin-width") sv.e.lin_width = true;  // batches: the product kernel of fixed width (the default)
        else if (a == "--no-lin-width") sv.e.lin_width = false;
        else if (a == "--no-side-batch") sv.e.side_batch = false;   // a batch's routed experts in line, as before
        else if (a == "--host-pick") sv.e.pick_card = false;  // the default again: the first choice from the logits on the host
        else if (a == "--card-pick") sv.e.pick_card = true;   // the first choice taken on the card, one number to the host
        else if (a == "--host-mask") sv.e.card_mask = false;  // the indexer's choice by the host's sort, as before
        else if (a == "--cold-graphs") warm_g = false;         // the token's graphs captured where they are first needed, as before
        else if (a == "--no-step") sv.e.rstep = false;         // the write, the reads and the norms each a launch
        else if (a == "--merge") sv.e.merge = true;            // the read and the norm as one launch: no quicker
        else if (a == "--gdp-old") sv.e.gdp_rec = false;       // the GDP state kernel with the waits, to set the new one against
        else if (a == "--no-long-read") { sv.long_from = 0; sv.long_said = true; }   // every prompt by the token path
        else if (a == "--long-read") sv.long_said = true, sv.long_from = i + 1 < argc && isdigit((unsigned char)argv[i + 1][0]) ? std::max(8, atoi(argv[++i])) : 384;   // give the port before it, or a number with it
        else if (a == "--long-close" && i + 1 < argc) sv.long_way = std::min(2, std::max(0, atoi(argv[++i])));
        else if (a == "--ids" && i + 1 < argc) script = argv[++i];
        else if (a == "--spec") { sv.spec = true; sv.e.mtp_on = true; }   // write with drafts: the drafter (the release's MTP block) and the copy of earlier text
        else if (a == "--copy-min" && i + 1 < argc) sv.e.copy_min = atoi(argv[++i]);
        else if (a == "--host-head") sv.host_head = true;
        else if (a == "--no-tok-head1") sv.e.tok_head1 = false;
        else if (a == "--head-graph") sv.e.head_graph = true;
        else if (a == "--no-head-graph") sv.e.head_graph = false;   // the window's batched head captured once a width
        else if (a == "--mtp-graph") sv.e.mtp_graph = true;
        else if (a == "--no-mtp-graph") sv.e.mtp_graph = false;   // the drafter's step launched as it is
        else if (a == "--pick-warp") sv.e.pick_warp_on = true;      // the card's choice by one warp
        else if (a == "--pick-two") sv.e.pick_two_on = true;        // the card's choice in two steps, the same choice
        else if (a == "--exp-v2") sv.e.exp_mode = std::max(sv.e.exp_mode, 1);   // the experts' words loaded together
        else if (a == "--exp-group") sv.e.exp_mode = 2;
        else if (a == "--exp-tile") sv.e.exp_mode = 3;              // the experts as the Qwen4 engine's k4_few (tried in s56, slower)
        else if (a == "--draft-skip") sv.e.draft_skip = true;
        else if (a == "--place-clock") sv.e.place_clock = true;
        else if (a == "--lin-pdl") sv.e.lin_pdl = true;      // the batched products launched in the shadow of the kernel before   // a greedy row's first choice from the batched head, as before      // every token's logits to the host, as before
        else if (isdigit((unsigned char)a[0])) port = atoi(a.c_str());
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    // the default: the card chooses, places and fetches the experts; a token's routed experts on a second stream (--side-pick)
    if (row && !sv.long_said) sv.long_from = 0;             // --row is what the defaults are checked against
    if (row) { sv.e.map_experts = sv.e.card_experts = sv.e.side_on = sv.e.side_pick = false; sv.e.card_write = true; }
    else if (sv.e.lock_experts && !sv.e.card_experts) sv.e.map_experts = sv.e.card_experts = sv.e.side_on = sv.e.side_pick = true;
    if (port == 1234 || port < 1 || port > 65535) { fprintf(stderr, "refusing port %d\n", port); return 2; }
    sv.ctx = getenv("ENGINE_CTX") ? std::max(16, atoi(getenv("ENGINE_CTX"))) : 8192;
    if (!sv.tok.load((std::string(argv[1]) + "/tok.bin").c_str())) { fprintf(stderr, "cannot load %s/tok.bin\n", argv[1]); return 1; }
    if (sv.tok.n_ids() != m5::nV) { fprintf(stderr, "%s/tok.bin has %d ids, the model %d\n", argv[1], sv.tok.n_ids(), m5::nV); return 1; }
    { ChatM5 cq(sv.tok); if (!cq.has_tokens()) { fprintf(stderr, "%s/tok.bin lacks a control token of the chat protocol\n", argv[1]); return 1; } }
    const auto t0 = clk::now();
    CK(cudaSetDeviceFlags(cudaDeviceMapHost));
    sv.e.load(argv[1], "", false); sv.e.setup(sv.ctx + (sv.spec ? m5::bVR + 2 : 0)); if (sv.spec) { sv.e.scr_on = true; sv.e.screen_make(); } if (warm_g) sv.e.warm_graphs();
    if (sv.long_from) { sv.lr = std::make_unique<m5::LongRead>(sv.e); sv.lr->mtp = sv.spec; if (!sv.lr->prepare(std::min(sv.ctx, 32768))) { fprintf(stderr, "[serve] reading in wide pieces (--long-read) needs the release's formats, the experts' places in one block and in locked host memory: left off\n"); sv.lr.reset(); } else { sv.lr->warm(); fprintf(stderr, "[serve] prompts of %d tokens or more are read in wide pieces\n", sv.long_from); } }
    { const m5::CardMem c = m5::card_mem(); if (c.total) fprintf(stderr, "[serve] %.0f of the card's %.0f MiB in use after the start, all programs together\n", c.used / 1048576.0, c.total / 1048576.0); }
    fprintf(stderr, "[serve] ready in %.1f s: one request at a time, context %d\n", ms(t0, clk::now()) / 1e3, sv.ctx);
    if (!script.empty()) {
        std::ifstream f(script); std::string line; int n = 0;
        while (std::getline(f, line)) {
            char *p = &line[0]; auto j = std::make_shared<Job>(); j->max_tokens = (int)strtol(p, &p, 10); j->ignore_eos = true; j->id = std::to_string(n++);
            for (;;) { char *q; const long v = strtol(p, &q, 10); if (q == p) break; j->prompt.push_back((int)v); p = q; }
            if (!j->prompt.empty() && j->max_tokens > 0) sv.serve(j);
        }
        sv.e.use_write(); return 0;
    }
    static Net net(sv.sh, sv.tok, sv.ctx); net.vocab = m5::nV;
    net.chat_fn = [](const JVal &j, Job &job, std::string &err) {
        const JVal *m = j.get("messages");
        if (!m || m->t != JVal::Arr || m->a.empty()) { err = "messages must be a non-empty array"; return false; }
        static SegIds kept;                                  // the network thread alone comes here
        ChatM5 cq(sv.tok); cq.kept = &kept; std::string eff;
        if (!cq.encode(*m, j.get("tools"), j.get("reasoning_effort"), j.get("response_format"), j.get("continue_final_message"), eff)) { err = cq.err; return false; }
        net.tokms = cq.tokms;
        job.prompt = cq.ids; job.prefix.assign(cq.ids.begin() + cq.prefix_at, cq.ids.end());
        if (const JVal *tl = j.get("tools")) job.tools = *tl;
        return true;
    };
    {
        cudaDeviceProp pr; int dev = 0; CK(cudaGetDevice(&dev)); CK(cudaGetDeviceProperties(&pr, dev));
        char b[512];
        snprintf(b, sizeof b, "{\"model\":\"%s\",\"format\":\"the release's own\",\"hidden\":%d,\"vocab\":%d,\"context\":%d,\"slots\":1,\"drafter\":%s,"
                 "\"device\":\"%s\",\"multiprocessors\":%d,\"memory_gb\":%.1f}", MODEL, m5::nD, m5::nV, sv.ctx, sv.spec ? "true" : "false", pr.name, pr.multiProcessorCount, pr.totalGlobalMem / 1073741824.0);
        net.info = b;
    }
    if (!net.open(port)) { fprintf(stderr, "cannot listen on 127.0.0.1:%d (error %d)\n", port, WSAGetLastError()); return 1; }
    fprintf(stderr, "[serve] listening on http://127.0.0.1:%d/v1\n", port);
    std::thread([] { net.run(); }).detach();
    sv.run();
    return 0;
}
