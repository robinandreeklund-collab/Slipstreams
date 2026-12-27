// Mistral 5 Nano over HTTP: one request by default. Experimental --slots 2 interleaves plain decode up to aTOPK.
//
//   --mix-group --amix-from 4096 enables grouped speculative attention above 2048 tokens.
//   The default threshold is 8192. Neither switch changes prefill scheduling.
//   serve-m5.exe <packed dir> [port] [--slots 1|2] [--batch-slots] [--spec] [--no-long-read] [--expert-use <file>] [--use-fixed] [--no-lock] [--ids <file>]
//       POST /v1/completions, /v1/chat/completions; GET /health, /v1/models, /v1/info
//
// The network thread (net.h) reads a request, turns it into ids by the model's chat protocol (chat_m5.h) and hands it
// over; this thread reads the prompt, writes the reply a token at a time and posts what the client gets, framed.
// Requests run serially by default. With --slots 2, --batch-slots combines live decode rows. With --spec, M5_REPEAT_CACHE=1 retains
// the last prompt across requests. M5_APPEND_CACHE=1 and M5_PREFIX_ANCHOR=1 extend reuse on compatible short
// prompts. This cache is shared across clients, so enable it only for a trusted single user. See bench/m5_cache.md.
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
#define M5_ROW2_RESIDENT_SERVER
#include <winsock2.h>
#include <ws2tcpip.h>
#include <cuda_fp8.h>
#include <functional>
#include "m5.cu"
#include "m5_visible_gate.h"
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
    std::unique_ptr<PeriodicProposal> periodic;
    Shared sh; Tok tok; m5::Engine e; int ctx = 0; long long ncalls = 0; bool keep_use = true, spec = false, host_head = false, fetch_stats = false, logit_check = false;
    bool short_tail_enabled = false;
    size_t short_tail_min = 65;
    std::vector<Outgoing> pend;
    bool sparse_ids = false;
    std::unique_ptr<m5::LongRead> lr; int long_from = 384, long_way = m5::LongRead::AS_NEEDED; bool long_said = false;   // --long-read [n, 384]: a prompt of n tokens or more is read by it (--no-long-read: none is); --long-close 0, 1, 2: the experts back first, behind the reply, as needed (2)
    bool read_long_spec(const std::vector<int> &ids, const std::function<void()> &save, float *branch) { if (!lr || (int)ids.size() < long_from || !lr->prompt_spec(ids, long_way, save, branch)) return false; e.logits_host = true; return true; }   // the drafter's rows too
    bool read_long(const std::vector<int> &ids) { if (!lr || (int)ids.size() < long_from || !lr->prompt(ids, long_way)) return false; e.logits_host = true; return true; }

    // A single live prompt prefix: decode appends trunk KV rows and starts the drafter at the prompt's last row.
    // These prefixes stay in their engine arrays until any different prompt is read. Only the recurrent state,
    // the last trunk state for the drafter, and the first-token logits need separate storage.
    struct RepeatCache {
        bool wide = false, wide_anchor = false;
        const size_t wide_limit = []() {
            const char *limit = getenv("M5_WIDE_LIMIT");
            if (limit && !strcmp(limit, "8192")) return 8192;
            if (limit && !strcmp(limit, "1024")) return 1024;
            return 256;
        }();
        size_t branch_pos = 0;
        const bool wide_branch = getenv("M5_WIDE_BRANCH") && !strcmp(getenv("M5_WIDE_BRANCH"), "1");
        const bool trace_prefix = getenv("M5_TRACE_PREFIX") && !strcmp(getenv("M5_TRACE_PREFIX"), "1");
        const bool edit_tail = getenv("M5_WIDE_EDIT") && !strcmp(getenv("M5_WIDE_EDIT"), "1");
        const bool append_tail = getenv("M5_WIDE_TAIL") && !strcmp(getenv("M5_WIDE_TAIL"), "1");
        const bool append_groups = getenv("M5_WIDE_APPEND") && !strcmp(getenv("M5_WIDE_APPEND"), "1");
        const bool append16 = getenv("M5_WIDE_APPEND16") && !strcmp(getenv("M5_WIDE_APPEND16"), "1");
        bool enabled = false, append_enabled = false, anchor_enabled = false, branch_enabled = false;
        std::vector<int> ids, widths;
        std::vector<float> logits;
        float *state = nullptr, *anchor_state = nullptr;
        int abucket = 256, anchor_abucket = 256;
        bool short_anchor = false, two_anchors = false, early_valid = false, early_mask = false;
        int early_bucket = 256;
        float *early_state = nullptr;
        size_t early_count = 0, early_pos = 0;
        bool have_mask = false, anchor_have_mask = false;
        size_t anchor_pos = 0, anchor_width_count = 0;
        static constexpr size_t S = (size_t)m5::gH * m5::gV * m5::gK;
        static constexpr size_t H = (size_t)(m5::gCONV - 1) * m5::gC;

        void prepare(m5::Engine &e, int ctx) {
            size_t n = m5::nD;
            for (const m5::Block &B : e.blocks) if (B.gdp) n += S + H;
            state = e.card<float>(n);                        // before setup sizes the expert cache and its memory floor
            logits.resize(m5::nV); ids.reserve(ctx);
            if (append_enabled) widths.reserve(ctx);
            fprintf(stderr, "[serve] repeat-cache: enabled, %zu bytes of GPU state, %zu bytes of host logits\n", n * sizeof(float), logits.size() * sizeof(float));
            if (anchor_enabled) {
                anchor_state = e.card<float>(n);
                if (two_anchors) early_state = e.card<float>(n);
                fprintf(stderr, "[serve] prefix-anchor: enabled, %zu additional bytes of GPU state\n", n * sizeof(float));
            }
        }
        void transfer(m5::Engine &e, float *buffer, bool save, const float *last = nullptr) {
            float *p = buffer;
            const auto part = [&](float *live, size_t n) {
                CK(cudaMemcpyAsync(save ? p : live, save ? live : p, n * sizeof(float), cudaMemcpyDeviceToDevice, e.sm));
                p += n;
            };
            for (m5::Block &B : e.blocks) if (B.gdp) { part(B.S, S); part(B.hist, H); }
            if (last) CK(cudaMemcpyAsync(p, last, (size_t)m5::nD * sizeof(float), cudaMemcpyDeviceToDevice, e.sm));
            else part(e.mstate, m5::nD);
        }
        void capture(m5::Engine &e, const std::vector<int> &prompt) {
            if (prompt.empty() || e.n_seen != (int)prompt.size() || !e.logits_host) { invalidate(); return; }
            transfer(e, state, true);
            CK(cudaStreamSynchronize(e.sm));
            memcpy(logits.data(), e.hlogits, logits.size() * sizeof(float));
            abucket = e.abucket; have_mask = e.have_mask; ids = prompt;
        }
        // Token IDs alone cannot distinguish images. A visual snapshot owns
        // the same buffers as the text cache, with a separate key and lifetime.
        ImageRows visual_key;
        bool same_visual(const ImageRows &v) const {
            if (v.empty() || v.grids.size() != visual_key.grids.size()) return false;
            for (size_t i = 0; i < v.grids.size(); ++i) {
                auto a = v.grids[i], b = visual_key.grids[i];
                if (a.start != b.start || a.h != b.h || a.w != b.w || a.offset != b.offset) return false;
            }
            return v.rows == visual_key.rows;
        }
        int read_image(m5::Engine &e, const std::vector<int> &prompt, const ImageRows &v) {
            const bool same = same_visual(v);
            if (same && matches(prompt)) {
                restore(e);
                return (int)ids.size();
            }
            // Reuse a complete batch only if cold execution would make the
            // same cuts. Nothing in the draft model is queried on this path.
            size_t start = 0;
            if (same && anchor_pos && anchor_pos < prompt.size() && anchor_pos <= ids.size() &&
                std::equal(ids.begin(), ids.begin()+anchor_pos, prompt.begin()) &&
                schedule_matches(e, prompt, anchor_width_count, anchor_pos)) {
                restore_anchor(e);
                start = anchor_pos;
                ids.clear();
            } else {
                invalidate();
                visual_key = v;
            }
            const auto &last = v.grids.back();
            const size_t end = last.start + last.h * (last.w + 1);
            size_t target = 0;
            if (anchor_enabled) {
                for (size_t pos = start; pos < end;) {
                    int width = e.batch_width_at(prompt.size()-pos, (int)pos);
                    if (!width || pos+width > end || pos+width >= prompt.size()) break;
                    pos += width; target = pos;
                }
            }
            for (size_t i = start; i < prompt.size();) {
                int width = e.batch_width(prompt.size()-i);
                if (width) e.step_batch(prompt.data()+i, width, false, i+width == prompt.size());
                else { e.step(prompt[i], i+1 == prompt.size()); width = 1; }
                i += width;
                widths.push_back(width);
                if (i == target) capture_anchor(e, e.mstate);
            }
            capture(e, prompt);
            return (int)start;
        }
        void invalidate() { visual_key = {}; branch_pos = 0; wide = wide_anchor = false; early_valid = false; ids.clear(); widths.clear(); anchor_pos = anchor_width_count = 0; }
        bool matches(const std::vector<int> &prompt) const { return !ids.empty() && ids == prompt; }
        bool prefix_of(const std::vector<int> &prompt) const {
            return !ids.empty() && ids.size() < prompt.size() && std::equal(ids.begin(), ids.end(), prompt.begin());
        }
        bool schedule_matches(const m5::Engine &e, const std::vector<int> &prompt, size_t count, size_t boundary) const {
            if (!count || count > widths.size()) return false;
            size_t pos = 0;
            for (size_t i = 0; i < count; ++i) {
                const int width = widths[i];
                // The saved prefix must end at a boundary of exactly the same cold batch schedule.
                if (pos >= boundary || width != std::max(e.batch_width_at(prompt.size() - pos, (int)pos), 1)) return false;
                pos += width;
            }
            return pos == boundary;
        }
        bool can_append(const m5::Engine &e, const std::vector<int> &prompt) const {
            return append_enabled && prefix_of(prompt) && schedule_matches(e, prompt, widths.size(), ids.size());
        }
        bool can_anchor(const m5::Engine &e, const std::vector<int> &prompt) const {
            // The suffix overwrites every row after this boundary. It must be
            // nonempty: the anchor has no logits and the drafter must rejoin here.
            if (!anchor_enabled || !anchor_pos || anchor_pos > ids.size() || anchor_pos >= prompt.size()) return false;
            if (branch_enabled) {
                if (!std::equal(ids.begin(), ids.begin() + anchor_pos, prompt.begin())) return false;
            } else if (!prefix_of(prompt)) return false;
            return schedule_matches(e, prompt, anchor_width_count, anchor_pos);
        }
        bool can_use_early(const m5::Engine &e, const std::vector<int> &prompt) const {
            return early_valid && early_pos && ids.size() >= early_pos && prompt.size() > early_pos &&
                std::equal(ids.begin(), ids.begin() + early_pos, prompt.begin()) &&
                schedule_matches(e, prompt, early_count, early_pos);
        }
        void restore_early(m5::Engine &e) {
            transfer(e, early_state, false);
            e.n_seen = (int)early_pos; e.abucket = early_bucket; e.have_mask = early_mask;
            e.logits_host = false; widths.resize(early_count);
            anchor_pos = anchor_width_count = 0;  // any later checkpoint belonged to the old suffix
        }
        void restore(m5::Engine &e) {
            transfer(e, state, false);
            CK(cudaStreamSynchronize(e.sm));
            memcpy(e.hlogits, logits.data(), logits.size() * sizeof(float));
            e.n_seen = (int)ids.size(); e.abucket = abucket; e.have_mask = have_mask; e.logits_host = true;
        }
        void capture_anchor(m5::Engine &e, const float *last) {
            transfer(e, anchor_state, true, last);           // ordered before the next batch on the engine's stream
            anchor_pos = e.n_seen; anchor_width_count = widths.size();
            anchor_abucket = e.abucket; anchor_have_mask = e.have_mask;
        }
        void restore_anchor(m5::Engine &e) {
            transfer(e, anchor_state, false);               // the suffix's MTP join follows on the same stream
            e.n_seen = (int)anchor_pos; e.abucket = anchor_abucket; e.have_mask = anchor_have_mask;
            e.logits_host = false;                          // the suffix will generate the new first-token logits
            widths.resize(anchor_width_count);
        }
        void read_short(m5::Engine &e, const std::vector<int> &prompt, size_t start) {
            if (!anchor_enabled) { e.spec_read(prompt, start, &widths); return; }
            size_t target = prompt.size() >= 128 ? prompt.size() / 128 * 128 : (size_t)std::max(e.batch_width_at(prompt.size(), 0), 1);
            // Reuse the existing second checkpoint at a natural batch boundary.
            // Never split a batch, and keep the first boundary for shorter edits.
            size_t first = two_anchors && prompt.size() >= 128 ? 128 : 0;
            if (short_anchor && prompt.size() < 128 && target < prompt.size()) {
                first = target;
                target += std::max(e.batch_width_at(prompt.size() - first, (int)first), 1);
                if (start == first && !early_valid) {
                    transfer(e, early_state, true, e.mstate);
                    early_count = widths.size(); early_bucket = e.abucket;
                    early_mask = e.have_mask; early_pos = first; early_valid = true;
                }
            }
            if (target <= start) {
                // If the whole prefix already includes the desired checkpoint, retain it only at that boundary.
                if (anchor_pos != target) {
                    anchor_pos = anchor_width_count = 0;
                    if (target == start) capture_anchor(e, e.mstate);
                }
                e.spec_read(prompt, start, &widths);
            } else {
                anchor_pos = anchor_width_count = 0;
                e.spec_read(prompt, start, &widths, target, [&](const float *last) {
                    if (first && (size_t)e.n_seen == first) {
                        transfer(e, early_state, true, last);
                        early_count = widths.size(); early_bucket = e.abucket;
                        early_mask = e.have_mask; early_pos = first; early_valid = true;
                    }
                    if ((size_t)e.n_seen == target) capture_anchor(e, last);
                }, first);
            }
        }
    } repeat_cache;

    struct Run {
        bool stamps = false;
        clk::time_point reset_done, read_done, checks_done;
        std::vector<double> emission_ms;
        std::shared_ptr<Job> job; std::vector<int> ids; clk::time_point t0, t1; int produced = 0, cached_tokens = 0; bool first = true;
        std::unique_ptr<TextStop> stop;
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
    void post(const Run &r, std::string bytes, bool end) {
        if (r.stamps && r.job->sent == clk::time_point{} && !bytes.empty()) r.job->sent = clk::now();
        pend.push_back(Outgoing{r.job->conn, r.job->gen, std::move(bytes), end}); }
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
            ",\"prompt_tokens_details\":{\"cached_tokens\":" + std::to_string(r.cached_tokens) + "}" + t + "}";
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
    bool stopped(const Run &r) const { return r.stop && r.stop->matched; }

    void visible(Run &r, const std::string &piece) {
        if (r.stop) text(r, 1, r.stop->push(piece));
        else text(r, 1, piece);
    }

    void stop_boundary(Run &r) {
        if (r.stop) text(r, 1, r.stop->boundary());
    }

    void raw_text(Run &r, const std::string &bytes, bool last = false) {
        std::string piece;
        if (r.stop) {
            r.stop->raw += bytes;
            ChatM5::utf8(r.stop->raw, piece, last);
        } else r.u8.push(bytes, piece, last);
        visible(r, piece);
    }

    // A piece of a tool call: its name once, when its arguments begin, then the arguments as the model writes them.
    void call_piece(Run &r, const ChatM5::Stream::Piece &p) {
        if (r.job->m5_suppress_tools) return;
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
            if (stopped(r)) break;
            if (p.kind == ChatM5::Stream::Content) visible(r, p.text);
            else {
                stop_boundary(r);
                if (p.kind == ChatM5::Stream::Reasoning) text(r, 0, p.text);
                else call_piece(r, p);
            }
        }
    }
    void finish(Run &r, const char *why) {
        if (r.job->conn < 0) { printf("REQ %s:", r.job->id.c_str()); for (int v : r.ids) printf(" %d", v); printf("\n"); fflush(stdout); return; }
        // What the client gets as calls is what the reply reads as when it is whole (chat_m5.h, parse): a call that is
        // cut off or whose arguments are no JSON object is left out there, and was streamed as the model wrote it.
        std::vector<ChatM5::Call> calls;
        if (r.job->chat && !r.job->m5_suppress_tools) { ChatM5 cq(tok); ChatM5::Reply rep; cq.parse(r.job->prefix, r.ids, rep); calls = rep.calls; }
        if (!calls.empty() && !strcmp(why, "stop") && !stopped(r)) why = "tool_calls";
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

#ifdef M5_TRACE_DECODE
    // Benchmark-only. Single active decode, local path supplied by the runner.
    int *trace_buffer = nullptr;
    unsigned trace_sequence = 0;
    void trace_decode(bool start) {
        const char *prefix = getenv("M5_TRACE_DECODE_PATH");
        if (!prefix || !*prefix) return;
        if (!e.card_on) m5::die("trace needs card placement");
        CK(cudaStreamSynchronize(e.sm));
        const unsigned long long cap = 4ull << 20;
        unsigned long long n = 0;
        if (start) {
            ++trace_sequence;
            if (!trace_buffer) trace_buffer = e.card_own<int>((size_t)cap, false);
            CK(cudaMemcpyToSymbol(m5::g_rrec_cap, &cap, sizeof cap));
            CK(cudaMemcpyToSymbol(m5::g_rrec_n, &n, sizeof n));
            CK(cudaMemcpyToSymbol(m5::g_rrec, &trace_buffer, sizeof trace_buffer));
        } else {
            int *off = nullptr;
            CK(cudaMemcpyToSymbol(m5::g_rrec, &off, sizeof off));
            CK(cudaMemcpyFromSymbol(&n, m5::g_rrec_n, sizeof n));
            if (!n || n > cap) m5::die("invalid route trace length");
        }
        const int slots = e.pt.etot;
        std::vector<int> data(2 + 2 * slots + n);
        data[0] = slots;
        CK(cudaMemcpy(data.data()+1, e.pt.clock, 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(data.data()+2, e.pt.owner, slots*4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(data.data()+2+slots, e.pt.used, slots*4, cudaMemcpyDeviceToHost));
        if (n) CK(cudaMemcpy(data.data()+2+2*slots, trace_buffer, n*4, cudaMemcpyDeviceToHost));
        const auto path = std::string(prefix) + "." + std::to_string(trace_sequence) + (start ? ".start" : ".end");
        FILE *f = fopen(path.c_str(), "wb");
        if (!f || fwrite(data.data(), sizeof(int), data.size(), f) != data.size() || fclose(f))
            m5::die("cannot save decode trace");
        fprintf(stderr, "[serve] decode-trace %u %llu entries\n", trace_sequence, n);
    }
#endif
    // Snapshot the totals at decode boundaries, including any card counters already collected by the host.
    struct FetchStats {
        long long card_fetches, card_miss_layers, card_choices, host_fetches;
        std::vector<unsigned long long> layers;
        m5::ForkTimes forks = {};
    };
    FetchStats fetch_snapshot() {
        int st[4] = {};
        if (e.card_on) {
            CK(cudaStreamSynchronize(e.sm));
            CK(cudaMemcpy(st, e.pt.stat, sizeof st, cudaMemcpyDeviceToHost));
        }
        FetchStats result = {e.cstat[1] + st[1], e.cstat[2] + st[2], e.cstat[3] + st[3], e.emiss, {}};
        if (e.fetch_layers) {
            if (!e.pt.layer_stat) m5::die("--fetch-layers: GPU expert layer counters unavailable");
            result.layers.resize(e.layers.size() * 3);
            CK(cudaMemcpy(result.layers.data(), e.pt.layer_stat, result.layers.size() * sizeof(unsigned long long), cudaMemcpyDeviceToHost));
        }
        if (e.time_forks) CK(cudaMemcpyFromSymbol(&result.forks, m5::g_fork_times, sizeof result.forks));
        return result;
    }

    // Diagnostic only. Snapshot boundaries synchronize the engine stream.
    void image_stats(const std::string &id, const char *phase, const FetchStats &before,
                     const FetchStats &after, int tokens, int cached) {
        const auto card = after.card_fetches - before.card_fetches;
        const auto host = after.host_fetches - before.host_fetches;
        const auto &a = after.forks, &b = before.forks;
        fprintf(stderr, "[serve] %s: image-%s tokens=%d cached=%d card_fetches=%lld host_fetches=%lld "
                "card_choices=%lld fetch_bytes=%lld fork_layers=%llu fork_fetch_ns=%llu exposed_ns=%llu serial_layers=%llu serial_fetch_ns=%llu bad=%llu\n",
                id.c_str(), phase, tokens, cached, card, host, after.card_choices - before.card_choices,
                (card + host) * (long long)m5::eBYTES, a.layers-b.layers, a.fetch-b.fetch,
                a.exposed-b.exposed, a.serial_layers-b.serial_layers, a.serial_fetch-b.serial_fetch, a.bad-b.bad);
    }

    void check_logits(const std::string &id) {
        if (!logit_check) return;
        CK(cudaStreamSynchronize(e.sm));
        if (!e.logits_host) m5::die("M5_LOGIT_CHECK: first-token host logits unavailable");
        const uint8_t *raw = (const uint8_t *)e.hlogits;
        uint64_t hash = 14695981039346656037ull;
        for (size_t i = 0; i < (size_t)m5::nV * sizeof(float); ++i) { hash ^= raw[i]; hash *= 1099511628211ull; }
        fprintf(stderr, "[serve] %s: prefill-logits: %016llx\n", id.c_str(), (unsigned long long)hash);
    }

    struct Turn {
        Run r;
        ChatM5 cq;
        ChatM5::Stream st;
        const char *why = "length";
        bool left = false;
        int token = 0;
        Turn(Tok &tok, const std::shared_ptr<Job> &job) : cq(tok), st(cq) {
            static const bool trace = getenv("ENGINE_STAMPS") && atoi(getenv("ENGINE_STAMPS"));
            r.job = job; r.t0 = clk::now(); r.stamps = trace;
            if (!job->stop.empty()) r.stop = std::make_unique<TextStop>(job->stop);
            if (trace) job->taken = r.t0;
            if (job->chat) {
                std::vector<ChatM5::Stream::Piece> ps;
                for (int v : job->prefix) st.push(v, ps);
            }
        }
        Turn(const Turn &) = delete;
        Turn &operator=(const Turn &) = delete;
    };
    bool emit_token(Turn &turn, int t) {
        Run &r = turn.r; auto &job = r.job;
        auto &st = turn.st; auto &why = turn.why; auto &left = turn.left;
        const int limit = m5::context_completion_limit(ctx, job->prompt.size(), job->max_tokens);
        if (r.produced >= limit) return false;
        if (!r.produced) {
            r.t1 = clk::now();
            if (r.stamps) job->token = r.t1;
        }
        if (r.stamps) r.emission_ms.push_back(ms(r.t0, r.produced ? clk::now() : r.t1));
        ++r.produced; r.ids.push_back(t);
        const bool eos = tok.is_eos(t) && !job->ignore_eos;
        const bool forbidden_call = job->m5_suppress_tools && t == turn.cq.CALLS;
        if (!eos && !forbidden_call) {
            if (job->chat) {
                const int channel = st.state;
                std::vector<ChatM5::Stream::Piece> ps;
                st.push(t, ps); pieces(r, ps);
                if (channel == 0 && st.state != 0) stop_boundary(r);
            } else {
                std::string bytes;
                if (!tok.is_special(t)) tok.bytes(t, bytes);
                raw_text(r, bytes);
            }
        }
        send();
        if (eos || forbidden_call || stopped(r)) { why = "stop"; return false; }
        // Count actual generated IDs, including special tokens. The speculative
        // engine may already have kept rows that have not yet been emitted.
        if (r.produced >= limit) return false;
        if (job->cancelled) { fprintf(stderr, "[serve] %s: the client left after %d tokens\n", job->id.c_str(), r.produced); left = true; return false; }
        return true;
    }
    void end_turn(Turn &turn) {
        Run &r = turn.r; auto &job = r.job;
        auto &st = turn.st; auto &why = turn.why;
        if (!stopped(r)) {
            if (job->chat) { std::vector<ChatM5::Stream::Piece> ps; st.end(ps); pieces(r, ps); }
            else raw_text(r, "", true);
            stop_boundary(r);
        }
        if (stopped(r)) why = "stop";
        if (logit_check) {
            uint64_t hash = 14695981039346656037ull;
            const char *check = getenv("M5_PREFIX_CHECK");
            const int boundary = check ? atoi(check) : 0;
            int count = 0;
            for (int id : r.ids) {
                for (int shift = 0; shift < 32; shift += 8)
                    hash = (hash ^ ((uint32_t(id) >> shift) & 255u)) * 1099511628211ull;
                if (++count == boundary)
                    fprintf(stderr, "[serve] %s: prefix-ids: %d %016llx\n", job->id.c_str(), count, (unsigned long long)hash);
            }
            fprintf(stderr, "[serve] %s: output-ids: %016llx\n", job->id.c_str(), (unsigned long long)hash);
        }
        static const bool trace_limit = getenv("M5_CTX_LIMIT_TRACE") && atoi(getenv("M5_CTX_LIMIT_TRACE")) == 1;
        if (trace_limit) {
            if (stopped(r)) fprintf(stderr, "[serve] %s: text-stop produced=%d\n", job->id.c_str(), r.produced);
            const bool round = spec && job->images.empty() && !e.sp_rec.empty();
            fprintf(stderr, "[serve] %s: context-limit ctx=%d engine_ctx=%d prompt=%zu max_tokens=%d limit=%d produced=%d next_pos=%zu seen=%d anchor=%d width=%d kept=%d reason=%s\n",
                job->id.c_str(), ctx, e.ctx, job->prompt.size(), job->max_tokens, m5::context_completion_limit(ctx, job->prompt.size(), job->max_tokens),
                r.produced, job->prompt.size() + (size_t)r.produced, e.n_seen, round ? e.sp_rec.back().L : -1,
                round ? e.sp_rec.back().n + 1 : 0, round ? e.sp_rec.back().k : 0, why);
        }
        finish(r, why); send();
        if (r.stamps && r.produced && job->conn >= 0) {
            const auto sent_end = clk::now();
            const double first = std::chrono::duration<double, std::milli>(job->first.time_since_epoch()).count();
            const bool detailed = r.checks_done != clk::time_point{};
            std::string times;
            for (double t : r.emission_ms) {
                char buf[40]; snprintf(buf, sizeof buf, "%.3f,", t); times += buf;
            }
            fprintf(stderr, "[serve] %s: e2e: first=%.3f reset=%.3f read=%.3f checks=%.3f pick=%.3f engine_end=%.3f cached=%d emitted=%s\n",
                    job->id.c_str(), first, detailed ? ms(r.t0, r.reset_done) : -1.,
                    detailed ? ms(r.reset_done, r.read_done) : -1., detailed ? ms(r.read_done, r.checks_done) : -1.,
                    detailed ? ms(r.checks_done, r.t1) : -1., ms(r.t0, sent_end), r.cached_tokens, times.c_str());
        }
        if (keep_use) e.use_write();                         // the record of expert use follows the requests: the next start fills the card from them
        const double rest = ms(r.t1, clk::now());
        fprintf(stderr, "[serve] %s: %d prompt tokens, first token after %.1f ms, %d tokens, %.1f tokens/s\n", job->id.c_str(), (int)job->prompt.size(), ms(r.t0, r.t1), r.produced, r.produced > 1 && rest > 0 ? (r.produced - 1) * 1e3 / rest : 0.0);
    }

    void serve(const std::shared_ptr<Job> &job) {
        if (!e.expert_budget_room("request", 0, m5::expert_budget_request_margin, false)) {
            if (job->conn < 0) m5::die("automatic expert budget: insufficient GPU memory headroom");
            Run failed; failed.job = job;
            const std::string body = "{\"error\":{\"message\":\"Insufficient GPU memory headroom\",\"type\":\"server_error\"}}";
            std::string out;
            if (job->stream) { frame(out, body); out += "e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n"; }
            else { out = "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nContent-Length: " + std::to_string(body.size()) + "\r\nConnection: keep-alive\r\n\r\n" + body; }
            post(failed, std::move(out), true); send(); return;
        }
        if (!m5::context_completion_limit(ctx, job->prompt.size(), job->max_tokens)) m5::die("request does not fit the context of %d", ctx);
        Turn turn(tok, job); Run &r = turn.r;
        const Samp sp = job->sp; const bool warm = job->warm; const int C = host_head ? 0 : drawn_c(sp, warm);
        e.pick_now = false;
        const auto emit = [&](int t) { return emit_token(turn, t); };
        if (lr) lr->refill.stop(e); e.reset();
        if (r.stamps) r.reset_done = clk::now();
        const bool image = !job->images.empty();
        const bool cache_image = image && repeat_cache.enabled && job->prompt.size() <= m5::aTOPK &&
            !getenv("SLIP_VISION_NO_CACHE") && !getenv("SLIP_VISION_NO_REUSE");
        if (!cache_image && (image || !repeat_cache.visual_key.empty())) repeat_cache.invalidate();
        if (spec && !image) {
            e.spec_reset(); e.pick_c = C;
            const bool short_prompt = !lr || (int)job->prompt.size() < long_from;
            const bool profile_short = short_prompt && fetch_stats && getenv("M5_PROFILE") && !strcmp(getenv("M5_PROFILE"), "short");
            FetchStats input_start = {};
            if (profile_short) input_start = fetch_snapshot();
#ifdef M5_TRACE_REUSE
            if (profile_short) {
                if (!e.card_on) m5::die("reuse trace requires card placement");
                const size_t n = e.layers.size();
                CK(cudaMemset(e.pt.visits, 0, n * sizeof(unsigned)));
                CK(cudaMemset(e.pt.touches, 0, n * m5::mE * sizeof(unsigned)));
                CK(cudaMemset(e.pt.loads, 0, n * m5::mE * sizeof(unsigned)));
            }
#endif
            const bool repeat = repeat_cache.enabled && repeat_cache.matches(job->prompt);
            // Match the ordinary schedule first. Aligned 128-row prefixes
            // always survive tail grouping. Preserve any finer append boundary.
            e.short_tail = false;
            const bool full_append = !repeat && short_prompt && repeat_cache.can_append(e, job->prompt);
            // With append caching, a short first batch can be an anchor.
            // Keep even lengths too: they can prefix a later power-of-two
            // schedule. An odd final row cannot end a non-final batch.
            const size_t length = job->prompt.size();
            e.short_tail = short_tail_enabled && short_prompt && length % 128 >= short_tail_min &&
                (!repeat_cache.append_enabled ||
                 (length > 128 && (length & 1) && (!full_append || repeat_cache.ids.size() % 128 == 0)));
            const bool anchor_append = !repeat && short_prompt && !full_append && repeat_cache.can_anchor(e, job->prompt);
            const bool early = !repeat && short_prompt && !full_append && !anchor_append && repeat_cache.can_use_early(e, job->prompt);
            bool wide_append = false;
            std::function<void()> save;
            if (repeat_cache.append_tail && repeat_cache.anchor_enabled && repeat_cache.append_enabled && !short_prompt)
                save = [&]() { repeat_cache.capture_anchor(e, e.hf); repeat_cache.wide_anchor = true; };
            const size_t boundary = repeat_cache.wide ? repeat_cache.ids.size() : repeat_cache.anchor_pos;
            const bool tail_ok = save && boundary && boundary % 8 == 0 && boundary <= repeat_cache.ids.size() &&
                length >= boundary + 8 && length < boundary + repeat_cache.wide_limit + 8 && (repeat_cache.wide || repeat_cache.wide_anchor);
            if (repeat_cache.trace_prefix) {
                const auto &prior = repeat_cache.ids;
                const auto common = std::mismatch(prior.begin(), prior.end(), job->prompt.begin(), job->prompt.end());
                fprintf(stderr, "[serve] %s: prefix-check previous=%zu common=%zu boundary=%zu eligible=%d\n",
                        job->id.c_str(), prior.size(), (size_t)(common.first - prior.begin()), boundary, (int)tail_ok);
            }
            // The saved state ends before the 1..7 trailing rows. append_spec
            // rejoins the draft at boundary - 1 and overwrites the entire suffix.
            const bool edit_tail = tail_ok && repeat_cache.edit_tail && repeat_cache.branch_enabled &&
                !repeat_cache.wide && repeat_cache.ids.size() - boundary < 8;
            const bool latest = !repeat && !short_prompt && repeat_cache.append_enabled &&
                (tail_ok || (repeat_cache.wide &&
                    ((repeat_cache.append_groups && length % 8 == 0 && length <= repeat_cache.ids.size()+256) ||
                     (repeat_cache.append16 && length == repeat_cache.ids.size()+16)))) &&
                (edit_tail ? std::equal(repeat_cache.ids.begin(), repeat_cache.ids.begin() + boundary, job->prompt.begin())
                           : repeat_cache.prefix_of(job->prompt));
            // The older checkpoint shares storage with the short-prompt path.
            // Appends leave its key intact and rewrite the drafter join on restore.
            const size_t pos = repeat_cache.branch_pos;
            const bool branch = !latest && !repeat && save && pos && pos <= repeat_cache.ids.size() &&
                length >= pos + 8 && length < pos + repeat_cache.wide_limit + 8 &&
                std::equal(repeat_cache.ids.begin(), repeat_cache.ids.begin() + pos, job->prompt.begin());
            if (latest || branch) {
                if (branch) {
                    repeat_cache.transfer(e, repeat_cache.early_state, false);
                    e.n_seen = (int)pos; e.abucket = 256; e.have_mask = false; e.logits_host = false;
                    if (repeat_cache.trace_prefix) fprintf(stderr, "[serve] %s: branch-hit %zu\n", job->id.c_str(), pos);
                } else if (repeat_cache.wide) repeat_cache.restore(e);
                else repeat_cache.restore_anchor(e);
                const int start = e.n_seen;
                repeat_cache.anchor_pos = 0;
                repeat_cache.wide_anchor = false;
                wide_append = lr->append_spec(job->prompt, long_way, save);
                if (wide_append) {
                    repeat_cache.wide = length % 8 == 0;
                    e.logits_host = true;
                    r.cached_tokens = start;
                    if (!job->cancelled) repeat_cache.capture(e, job->prompt);
                } else {
                    e.reset();
                }
            }
            if (repeat) {
                repeat_cache.restore(e);
                r.cached_tokens = (int)job->prompt.size();
            } else if (!wide_append && (full_append || anchor_append || early)) {
                if (early) repeat_cache.restore_early(e);
                else if (anchor_append) repeat_cache.restore_anchor(e); else repeat_cache.restore(e);
                r.cached_tokens = e.n_seen;
                repeat_cache.ids.clear();   // the old key is invalid until the extended prefill is captured
                repeat_cache.read_short(e, job->prompt, (size_t)r.cached_tokens);
                if (!job->cancelled) repeat_cache.capture(e, job->prompt);
            } else if (!wide_append) {
                if (repeat_cache.enabled) repeat_cache.invalidate();
                float *snapshot = save && repeat_cache.wide_branch && repeat_cache.two_anchors ? repeat_cache.early_state : nullptr;
                if (!read_long_spec(job->prompt, save, snapshot)) {
                    if (repeat_cache.append_enabled && short_prompt) repeat_cache.read_short(e, job->prompt, 0);
                    else e.spec_read(job->prompt, 0, nullptr, 0, {}, 0, sparse_ids);
                } else if (repeat_cache.enabled) {
                    repeat_cache.wide = length % 8 == 0;
                    if (snapshot) repeat_cache.branch_pos = lr->branch_pos;
                }
                if (repeat_cache.enabled && !job->cancelled) repeat_cache.capture(e, job->prompt);
            }
            if (repeat_cache.enabled) {
                if (job->cancelled) { repeat_cache.invalidate(); return; }
                const char *how = early ? "early" : anchor_append ? "anchor" : r.cached_tokens ? (r.cached_tokens == (int)job->prompt.size() ? "hit" : "append") : "miss";
                fprintf(stderr, "[serve] %s: repeat-cache %s, cached_tokens=%d\n", job->id.c_str(), how, r.cached_tokens);
            }
            if (r.stamps) r.read_done = clk::now();
            check_logits(job->id);
            FetchStats before = {}; if (fetch_stats) before = fetch_snapshot();
#ifdef M5_TRACE_DECODE
            if (fetch_stats) trace_decode(true);
#endif
            if (r.stamps) r.checks_done = clk::now();
            if (profile_short) {
#ifdef M5_TRACE_REUSE
                const size_t n = e.layers.size();
                std::vector<unsigned> visits(n), touch(n*m5::mE), loads(n*m5::mE);
                CK(cudaMemcpy(visits.data(), e.pt.visits, n*sizeof(unsigned), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(touch.data(), e.pt.touches, touch.size()*sizeof(unsigned), cudaMemcpyDeviceToHost));
                CK(cudaMemcpy(loads.data(), e.pt.loads, loads.size()*sizeof(unsigned), cudaMemcpyDeviceToHost));
                long long checked = 0;
                for (size_t l = 0; l < n; ++l) {
                    if (!visits[l]) continue;
                    if (visits[l] > 32) m5::die("reuse trace exceeds 32 visits");
                    int demand=0, overlap=0, misses=0, reloaded=0, evicted=0, total=0, duplicates=0;
                    for (int k = 0; k < m5::mE; ++k) {
                        const unsigned want=touch[l*m5::mE+k], got=loads[l*m5::mE+k];
                        if (got & ~want) m5::die("unrequested load");
                        if (want & 2) ++demand;
                        if ((want & 3)==3) ++overlap;
                        if (got & 2) ++misses;
                        if ((got & 3)==3) ++reloaded;
                        if ((got & 2) && (want & 1)) ++evicted;
                        for (unsigned v=got; v; v&=v-1) { ++total; if (v!=got) ++duplicates; }
                    }
                    checked+=total;
                    fprintf(stderr, "[serve] %s: reuse layer=%zu visits=%u demand2=%d shared12=%d loads2=%d reload12=%d lost12=%d total=%d duplicates=%d\n",job->id.c_str(),l,visits[l],demand,overlap,misses,reloaded,evicted,total,duplicates);
                }
                if (checked != before.card_fetches-input_start.card_fetches) m5::die("reuse count mismatch");
#endif
                const auto bytes = (before.card_fetches - input_start.card_fetches + before.host_fetches - input_start.host_fetches) * (long long)m5::eBYTES;
                fprintf(stderr, "[serve] %s: short-read limit=%d fetch_bytes=%lld\n", job->id.c_str(), e.bmax, bytes);
            }
            // Snapshot only after the first visible frame has been queued. The
            // verification round can include a few tokens beyond that boundary.
            const bool trace_visible = fetch_stats && job->chat && job->stream && getenv("M5_PROFILE_VISIBLE") &&
                                       !strcmp(getenv("M5_PROFILE_VISIBLE"), "1");
            const char *gate_env = getenv("M5_VISIBLE_GATE");
            const bool gate = gate_env && !strcmp(gate_env, "1") && job->chat && job->stream &&
                              e.exp_mode != 3 && e.spec_fixed < 0;
            m5::VisibleDraftGate policy;
            bool reported = false;
            bool before_visible = job->chat;
            size_t visible_rounds = 0;
#ifdef M5_REUSE_EXPERIMENT
            // 348 gives a single bonus, 116 accumulates up to four hits per resident expert.
            const char *bonus_env = getenv("M5_DECODE_BONUS");
            // 232 selects per-expert history with a 232-step decay and 116-step credit.
            // 512 uses log-frequency with a half-life of 512 placements and eight steps per unit.
            const unsigned bonus = bonus_env && !strcmp(bonus_env, "512") ? 512u :
                                   bonus_env && !strcmp(bonus_env, "232") ? 232u : bonus_env && !strcmp(bonus_env, "348") ? 348u : bonus_env && !strcmp(bonus_env, "116") ? 116u : 0u;
            const auto select_cache = [&](const unsigned &value) {
                if (!e.card_on || e.place_clock) m5::die("reuse bonus needs card LRU");
                CK(cudaMemsetAsync(e.pt.ref, 0, e.pt.etot, e.sm));
                if (value == 232 || value == 512) {
                    m5::k_history_init<<<(int)e.layers.size(), m5::mE, 0, e.sm>>>(e.pt);
                    CK(cudaGetLastError());
                }
                CK(cudaMemcpyToSymbolAsync(m5::g_decode_bonus, &value, sizeof value, 0, cudaMemcpyHostToDevice, e.sm));
            };
            if (bonus) select_cache(bonus);
            const unsigned next_bonus = 512;
            const char *switch_env = getenv("M5_PERIODIC_CACHE");
            const bool may_switch = switch_env && !strcmp(switch_env, "1") &&
                                    bonus == 232 && e.wide_period && C == 1;
            size_t observed = 0, switched = 0;
            unsigned mask = 0;
#endif
            const auto emit_profiled = [&](int t) {
                const bool more = emit(t);
                if (!r.acc[1].empty()) before_visible = false;
#ifdef M5_REUSE_EXPERIMENT
                // A verified round can emit several tokens. Count each round once.
                if (more && may_switch && !switched && observed < e.sp_rec.size()) {
                    observed = e.sp_rec.size();
                    const auto &last = e.sp_rec.back();
                    mask = ((mask << 1) | unsigned(last.copied && last.k >= m5::bWideVR && last.k == last.n + 1)) & 255u;
                    unsigned hits = 0;
                    for (unsigned v = mask; v; v &= v - 1) ++hits;
                    if (observed >= 8 && hits >= 6) {
                        select_cache(next_bonus);
                        switched = observed;
                    }
                }
#endif
                if (gate && !r.acc[1].empty()) {
                    if (e.sp_rec.empty()) policy.observe(e.sp_rounds, 0, 0, false, false);
                    else {
                        const auto &last = e.sp_rec.back();
                        policy.observe(e.sp_rounds, last.n, last.k, last.copied, e.gpause[0] > 0);
                    }
                }
                if (trace_visible && !reported && !r.acc[1].empty()) {
                    reported = true;
                    visible_rounds = e.sp_rec.size();
                    const auto mid = fetch_snapshot();
                    const auto bytes = (mid.card_fetches - before.card_fetches + mid.host_fetches - before.host_fetches)
                                       * (long long)m5::eBYTES;
                    fprintf(stderr, "[serve] %s: visible-boundary token=%d rounds=%lld words=%lld paused=%lld copy=%lld fetch_bytes=%lld card_fetches=%lld card_choices=%lld host_fetches=%lld\n",
                            job->id.c_str(), r.produced, e.sp_rounds, e.sp_words, e.sp_paused, e.sp_copy, bytes,
                            mid.card_fetches - before.card_fetches, mid.card_choices - before.card_choices,
                            mid.host_fetches - before.host_fetches);
                    if (e.time_forks) {
                        const auto &a = mid.forks, &b = before.forks;
                        fprintf(stderr, "[serve] %s: visible-forks layers=%llu fetch_ns=%llu late_ns=%llu exposed_ns=%llu bad=%llu shared_ns=%llu overlap_ns=%llu tail_ns=%llu routed_last=%llu\n",
                                job->id.c_str(), a.layers-b.layers, a.fetch-b.fetch, a.late-b.late, a.exposed-b.exposed, a.bad-b.bad,
                            a.shared_ns-b.shared_ns, a.overlap_ns-b.overlap_ns, a.tail_ns-b.tail_ns, a.routed_last-b.routed_last);
                    }
                }
                return more;
            };
            e.spec_write(job->prompt, [&](const float *h, uint64_t ix) { return draw_all(h, sp, warm, ix); },
                         [&](const float *v, const int *id, int c, uint64_t ix) { return draw(v, id, c, sp, warm, ix); }, emit_profiled, gate ? &policy.use_two : nullptr,
                         C == 1 && e.copy_min > 0 ? periodic.get() : nullptr, &before_visible);
            if (gate) fprintf(stderr, "[serve] %s: gate-depth boundary=%lld width3=%lld observed=%lld\n",
                              job->id.c_str(), policy.boundary, e.sp_win[3], policy.extended);
#ifdef M5_REUSE_EXPERIMENT
            if (bonus) {
                if (may_switch) fprintf(stderr, "[serve] %s: periodic-cache switch=%zu\n", job->id.c_str(), switched);
                const unsigned off = 0;
                CK(cudaStreamSynchronize(e.sm));
                CK(cudaMemcpyToSymbol(m5::g_decode_bonus, &off, sizeof off));
                fprintf(stderr, "[serve] %s: decode-bonus %u\n", job->id.c_str(), bonus);
            }
#endif
            // RepeatCache owns the input-only snapshot, captured before spec_write.
            // Committed decode rows past a text stop never become part of it.
            if (repeat_cache.enabled && job->cancelled) repeat_cache.invalidate();
            if (e.periodic_brake) fprintf(stderr, "[serve] %s: periodic-brake narrow=%lld withheld=%lld recovered=%lld\n",
                job->id.c_str(), e.period_gate.downshifted, e.period_gate.withheld, e.period_gate.recovered);
            if (e.wide_period) {
                for (int width : {m5::bWideVR, m5::bMaxVR}) {
                    if (width > e.round_capacity()) break;
                    long long kept[m5::bMaxVR + 1] = {};
                    for (const auto &q : e.sp_rec)
                        if (q.n == width - 1 && q.k > 0 && q.k <= width) ++kept[q.k];
                    fprintf(stderr, "[serve] %s: %s rounds %lld kept", job->id.c_str(),
                            width == m5::bWideVR ? "wide" : "sixteen", e.sp_win[width]);
                    for (int j = 1; j <= width; ++j) fprintf(stderr, " %lld", kept[j]);
                    fprintf(stderr, "\n");
                }
            }
            if (e.spec_fixed == 2) fprintf(stderr, "[serve] %s: width three rounds %lld of %lld\n", job->id.c_str(), e.sp_win[3], e.sp_rounds);
            if (e.adaptive_cost) fprintf(stderr, "[serve] %s: adaptive cost: rounds 1/2/4 %d/%d/%d, ms per token %.3f/%.3f/%.3f\n",
                job->id.c_str(), e.cost[1].samples, e.cost[2].samples, e.cost[4].samples,
                e.cost[1].per_token(), e.cost[2].per_token(), e.cost[4].per_token());
            if (e.price_first_draft == 2) fprintf(stderr, "[serve] %s: priced rounds %lld of %lld\n", job->id.c_str(), e.priced_rounds, e.sp_rounds);
            if (e.reasoning_prices_enabled || e.reasoning_prices_trace) fprintf(stderr, "[serve] %s: reasoning-prices enabled=%d eligible=%lld samples1=%d samples2=%d width1=%.3f width2=%.3f guard_checks=%lld original_only=%lld recent_only=%lld pause_triggers=%lld\n",
                job->id.c_str(), e.reasoning_prices_enabled, e.reasoning_prices.eligible, e.reasoning_prices.windows[0].count, e.reasoning_prices.windows[1].count,
                e.reasoning_prices.price(1, e.cw[1], e.sp_words), e.reasoning_prices.price(2, e.cw[2], e.sp_words),
                e.reasoning_prices.guard_checks, e.reasoning_prices.original_only, e.reasoning_prices.recent_only, e.reasoning_prices.pause_triggers);
            if (e.draft_check) fprintf(stderr, "[serve] %s: draft-check: %016llx drafts=%lld\n", job->id.c_str(), (unsigned long long)e.draft_check_hash, e.draft_check_count);
            if (fetch_stats) {
                const FetchStats after = fetch_snapshot();
#ifdef M5_TRACE_DECODE
                trace_decode(false);
#endif
                if (e.time_forks) {
                    const auto &a = after.forks, &b = before.forks;
                    for (int i = 0; i <= m5::bMaxVR; ++i) {
                        const auto &x = a.width[i], &y = b.width[i];
                        if (x.layers != y.layers)
                            fprintf(stderr, "[serve] %s: fork-width width=%d layers=%llu misses=%llu fetch_ns=%llu exposed_ns=%llu\n",
                                    job->id.c_str(), i, x.layers-y.layers, x.misses-y.misses, x.fetch-y.fetch, x.exposed-y.exposed);
                    }
                    fprintf(stderr, "[serve] %s: fork-times layers=%llu fetch_ns=%llu late_ns=%llu exposed_ns=%llu bad=%llu shared_ns=%llu overlap_ns=%llu tail_ns=%llu routed_last=%llu\n",
                            job->id.c_str(), a.layers-b.layers, a.fetch-b.fetch, a.late-b.late, a.exposed-b.exposed, a.bad-b.bad,
                            a.shared_ns-b.shared_ns, a.overlap_ns-b.overlap_ns, a.tail_ns-b.tail_ns, a.routed_last-b.routed_last);
                }
                const long long card = after.card_fetches - before.card_fetches, host = after.host_fetches - before.host_fetches;
                const long long miss_layers = after.card_miss_layers - before.card_miss_layers, choices = after.card_choices - before.card_choices;
                const long long bytes = (card + host) * (long long)m5::eBYTES;
                fprintf(stderr, "[serve] %s: fetch-stats card_fetches=%lld card_miss_layers=%lld card_choices=%lld host_fetches=%lld expert_bytes=%lld fetch_bytes=%lld\n",
                        job->id.c_str(), card, miss_layers, choices, host, (long long)m5::eBYTES, bytes);
                if (e.fetch_layers) {
                    unsigned long long total[3] = {};
                    for (size_t li = 0; li < e.layers.size(); ++li) {
                        unsigned long long delta[3];
                        for (int j = 0; j < 3; ++j) {
                            const size_t ix = li * 3 + j;
                            if (after.layers[ix] < before.layers[ix]) m5::die("--fetch-layers: layer counter decreased during decode");
                            delta[j] = after.layers[ix] - before.layers[ix]; total[j] += delta[j];
                        }
                        fprintf(stderr, "[serve] %s: fetch-layer layer=%zu card_fetches=%llu card_miss_layers=%llu card_choices=%llu\n",
                                job->id.c_str(), li, delta[0], delta[1], delta[2]);
                    }
                    if (card < 0 || miss_layers < 0 || choices < 0 || total[0] != (unsigned long long)card || total[1] != (unsigned long long)miss_layers || total[2] != (unsigned long long)choices)
                        m5::die("--fetch-layers: layer totals disagree with fetch-stats for %s", job->id.c_str());
                }
            }
            if (turn.left) return;
            fprintf(stderr, "[serve] %s: %lld rounds, %.2f words a round; windows of 1, 2, 4: %lld, %lld, %lld; the copy %lld rounds; paused: the drafter %lld rounds (%lld rows waited), the copy %lld; costs at the start 1 %.2f, 2 %.2f, 4 %.2f, at the end 1 %.2f, 2 %.2f, 4 %.2f, a draft %.2f ms; the rule's recent acceptance (the last 50 or so of its own rounds) %.2f %.2f %.2f\n", job->id.c_str(),
                    e.sp_rounds, (double)e.sp_words / std::max(e.sp_rounds, 1LL), e.sp_win[1], e.sp_win[2], e.sp_win[4], e.sp_copy, e.sp_paused, e.sp_deferred, e.sp_cpaused, e.cw0[1], e.cw0[2], e.cw0[4], e.cw[1], e.cw[2], e.cw[4], e.cdraft, e.cqm[0], e.cqm[1], e.cqm[2]);
            // Reuse completed round records. No extra device timing or synchronization.
            const char *profile_windows = getenv("M5_PROFILE_WINDOWS");
            if (profile_windows && !strcmp(profile_windows, "1")) {
                struct Totals {
                    long long rounds = 0, words = 0, drafts = 0;
                    double batch = 0, proposal = 0, total = 0;
                    double head = 0, history = 0;
                    void add(const m5::Engine::SpRound &q) {
                        ++rounds;
                        words += q.k;
                        drafts += q.drafts;
                        batch += q.t[2];
                        proposal += q.t[0] + q.t[1];
                        head += q.t[3];
                        history += q.t[5];
                        total += q.t[7];
                    }
                } bins[2][2][m5::bMaxVR] = {}, early[2][2][m5::bMaxVR] = {};
                // The first visible token can fall inside an already verified round.
                for (size_t i = 0; i < e.sp_rec.size(); ++i) {
                    const auto &q = e.sp_rec[i];
                    bins[q.copied][q.probe][q.n].add(q);
                    if (i < visible_rounds) early[q.copied][q.probe][q.n].add(q);
                }
                for (int c = 0; c < 2; ++c) for (int p = 0; p < 2; ++p) for (int n = 0; n < m5::bMaxVR; ++n) {
                    const auto &b = bins[c][p][n];
                    if (b.rounds) fprintf(stderr, "[serve] %s: window-profile copy=%d probe=%d width=%d rounds=%lld words=%lld drafts=%lld batch_ms=%.4f proposal_ms=%.4f total_ms=%.4f\n",
                        job->id.c_str(), c, p, n + 1, b.rounds, b.words, b.drafts, b.batch, b.proposal, b.total);
                    const auto &v = early[c][p][n];
                    if (v.rounds) fprintf(stderr, "[serve] %s: visible-window copy=%d probe=%d width=%d rounds=%lld words=%lld drafts=%lld batch_ms=%.4f proposal_ms=%.4f head_ms=%.4f history_ms=%.4f total_ms=%.4f\n",
                        job->id.c_str(), c, p, n + 1, v.rounds, v.words, v.drafts, v.batch, v.proposal, v.head, v.history, v.total);
                }
            }
            double t[8] = {}; for (const auto &q : e.sp_rec) for (int c = 0; c < 8; ++c) t[c] += q.t[c]; const double R = (double)std::max<size_t>(e.sp_rec.size(), 1);
            fprintf(stderr, "[serve] %s: exploring rounds %lld, %.2f words a round, %.2f ms a round; the copy tried %lld rounds, %.2f words a round; the copy's tables at the end %.2f %.2f %.2f %.2f\n", job->id.c_str(), e.sp_xr, (double)e.sp_xw / std::max(e.sp_xr, 1LL), e.sp_xt / std::max(e.sp_xr, 1LL),
                    e.sp_cxr, (double)e.sp_cxw / std::max(e.sp_cxr, 1LL), e.cpq[0], e.cpq[1], e.cpq[2], e.cpq[3]);
            fprintf(stderr, "[serve] %s: ms a round: drafter steps %.2f, screened head %.2f, window batch %.2f, window head %.2f, host pick %.2f, drafter rows %.2f, rest %.2f, all %.2f\n", job->id.c_str(), t[0] / R, t[1] / R, t[2] / R, t[3] / R, t[4] / R, t[5] / R, t[6] / R, t[7] / R);
        } else {
            FetchStats visual_start = {}, visual_read = {};
            if (image) {
                if (fetch_stats) visual_start = fetch_snapshot();
                // Visual prompts bypass token-only KV reuse and the text-only long reader.
                e.visual = &job->images;
                e.visual_row = [](const void *p, int pos) { return static_cast<const ImageRows *>(p)->m5_row(pos); };
                e.short_tail = false;
                if (cache_image) r.cached_tokens = repeat_cache.read_image(e, job->prompt, job->images);
                else e.forward(job->prompt, "", false);
                e.visual = nullptr;
                check_logits(job->id);
                if (fetch_stats) {
                    visual_read = fetch_snapshot();
                    image_stats(job->id, "prefill", visual_start, visual_read, (int)job->prompt.size(), r.cached_tokens);
                }
                if (r.stamps) r.read_done = r.checks_done = clk::now();
                if (job->cancelled) { repeat_cache.invalidate(); return; }
            } else if (!read_long(job->prompt)) e.forward(job->prompt, "", false);   // --long-read (only without --spec)
            int t = draw_all(e.hlogits, sp, warm, (uint64_t)(e.n_seen + 1));
            while (emit(t)) {
                if (lr) lr->refill.step(e);
                if (C > 0) { e.step(t, false); e.head_best(1, C); t = draw(e.hcv, e.hci, C, sp, warm, (uint64_t)(e.n_seen + 1)); }
                else { e.forward({t}, "", false); t = draw_all(e.hlogits, sp, warm, (uint64_t)(e.n_seen + 1)); }
            }
            if (image && fetch_stats)
                image_stats(job->id, "decode", visual_read, fetch_snapshot(), r.produced, 0);
            if (turn.left) return;
        }
        end_turn(turn);
    }

    // Two live streams, time-sliced on one engine. The expert cache and model
    // are shared. Graphs always see their original addresses. Only recurrent
    // state and the used KV rows are copied, and only when changing jobs.
    int slots = 1;
    bool batch_slots = false;
    long long paired_steps = 0;
    struct Slot {
        std::unique_ptr<Turn> turn;
        float *snapshot = nullptr;
        std::vector<m5::Block> views;
        void bind(m5::Engine &e) {
            views = e.blocks;
            float *p = snapshot;
            for (auto &b : views) {
                if (b.gdp) {
                    b.S = p; p += RepeatCache::S; b.hist = p; p += RepeatCache::H;
                } else {
                    b.K = p; p += (size_t)e.ctx * m5::aHD;
                    b.V = p; p += (size_t)e.ctx * m5::aHD;
                    if (b.index == 1) { b.IK = p; p += (size_t)e.ctx * m5::iD; }
                }
            }
        }
        int seen = 0, bucket = 0;
        void save_or_load(m5::Engine &e, bool save) {
            if (save) { seen = e.n_seen; bucket = e.abucket; }
            else { e.n_seen = seen; e.abucket = bucket; e.have_mask = false; }
            auto move_rows = [&](float *live, float *local, size_t count) {
                CK(cudaMemcpyAsync(save ? local : live, save ? live : local, count * sizeof(float), cudaMemcpyDeviceToDevice, e.sm));
            };
            for (size_t i = 0; i < views.size(); ++i) {
                auto &b = e.blocks[i]; auto &v = views[i];
                if (b.gdp) { move_rows(b.S, v.S, RepeatCache::S); move_rows(b.hist, v.hist, RepeatCache::H); }
                else {
                    move_rows(b.K, v.K, (size_t)seen * m5::aHD);
                    move_rows(b.V, v.V, (size_t)seen * m5::aHD);
                    if (b.index == 1) move_rows(b.IK, v.IK, (size_t)seen * m5::iD);
                }
            }
            CK(cudaStreamSynchronize(e.sm));
        }
    } dual[2];
    void prepare_slots() {
        size_t floats = 0;
        for (auto &block : e.blocks)
            floats += block.gdp ? RepeatCache::S + RepeatCache::H :
                      (size_t)ctx * (2 * m5::aHD + (block.index == 1 ? m5::iD : 0));
        for (auto &slot : dual) slot.snapshot = e.card<float>(floats);
    }
    bool slice(Turn &turn) {
        const auto &job = turn.r.job;
        const int C = host_head ? 0 : drawn_c(job->sp, job->warm);
        e.pick_now = false;
        for (int count = 0; count < 8; ++count) {
            if (job->cancelled) { turn.left = true; return false; }
            int &t = turn.token;
            if (!turn.r.produced) {
                e.reset();
                e.forward(job->prompt, "", false);
                t = draw_all(e.hlogits, job->sp, job->warm, (uint64_t)(e.n_seen + 1));
            } else if (C > 0) {
                e.step(t, false); e.head_best(1, C);
                t = draw(e.hcv, e.hci, C, job->sp, job->warm, (uint64_t)(e.n_seen + 1));
            } else {
                e.forward({t}, "", false);
                t = draw_all(e.hlogits, job->sp, job->warm, (uint64_t)(e.n_seen + 1));
            }
            if (!emit_token(turn, t)) return false;
        }
        return true;
    }
    void paired_decode() {
        int count = 0;
        while (dual[0].turn && dual[1].turn) {
            int tokens[2], candidates[2]; bool cancelled = false;
            for (int i = 0; i < 2; ++i) {
                Turn &turn = *dual[i].turn;
                auto &job = turn.r.job;
                if (job->cancelled) { dual[i].turn.reset(); cancelled = true; continue; }
                tokens[i] = turn.token;
                candidates[i] = host_head ? 0 : drawn_c(job->sp, job->warm);
            }
            if (cancelled) break;
            m5::Engine::PairRows rows = {{dual[0].views.data(), dual[1].views.data()}, {dual[0].seen, dual[1].seen}};
            e.n_seen = 0;
            e.abucket = std::max(dual[0].bucket, dual[1].bucket);
            while (e.abucket <= std::max(rows.pos[0], rows.pos[1])) e.abucket *= 2;
            e.step_batch(tokens, 2, false, false, &rows);
            const int C = candidates[0] && candidates[1] ? std::max(candidates[0], candidates[1]) : 0;
            if (C) e.head_best(2, C);
            for (int i = 0; i < 2; ++i) {
                Slot &slot = dual[i]; Turn &turn = *slot.turn; auto &job = turn.r.job;
                e.n_seen = ++slot.seen; slot.bucket = e.abucket;
                const uint64_t ix = (uint64_t)slot.seen + 1;
                if (C) turn.token = draw(e.hcv + i*C, e.hci + i*C, candidates[i], job->sp, job->warm, ix);
                else {
                    e.headmul(e.hf + (size_t)i * m5::nD); CK(cudaStreamSynchronize(e.sm));
                    turn.token = draw_all(e.hlogits, job->sp, job->warm, ix);
                }
                if (!emit_token(turn, turn.token)) {
                    if (!turn.left) end_turn(turn);
                    slot.turn.reset();
                }
            }
            ++count;
        }
        paired_steps += count;
        fprintf(stderr, "[serve] paired decode: %d steps, %lld total\n", count, paired_steps);
    }
    void run_two() {
        for (auto &slot : dual) slot.bind(e);
        int live = -1;
        for (;;) for (int i = 0; i < 2; ++i) {
            Slot &s = dual[i];
            if (!s.turn) {
                std::unique_lock<std::mutex> g(sh.mx);
                if (!dual[1-i].turn) sh.cv.wait(g, [&] { return !sh.jobs.empty(); });
                while (!sh.jobs.empty() && !s.turn) {
                    auto job = std::move(sh.jobs.front()); sh.jobs.pop_front();
                    if (!job->cancelled) s.turn = std::make_unique<Turn>(tok, job);
                }
            }
            if (!s.turn) continue;
            if (batch_slots && dual[0].turn && dual[1].turn && dual[0].turn->r.produced && dual[1].turn->r.produced) {
                if (live >= 0) dual[live].save_or_load(e, true);
                live = -1;
                paired_decode();
                continue;
            }
            if (live != i) {
                if (live >= 0) dual[live].save_or_load(e, true);
                if (s.turn->r.produced) s.save_or_load(e, false);
                live = i;
            }
            if (!slice(*s.turn)) {
                if (!s.turn->left) end_turn(*s.turn);
                s.turn.reset(); live = -1;
            }
        }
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
    static Server5 sv; int port = 8213; std::string script; sv.e.lock_experts = true; bool row = false, warm_g = true, amix_set = false;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--expert-use" && i + 1 < argc) sv.e.use_file = argv[++i];
        else if (a == "--batch-slots") sv.batch_slots = true;
        else if (a == "--slots") {
            if (++i >= argc || (std::string(argv[i]) != "1" && std::string(argv[i]) != "2")) {
                fprintf(stderr, "--slots: expected 1 or 2\n"); return 2;
            }
            sv.slots = atoi(argv[i]);
        }
        else if (a == "--vision-side") sv.e.visual_side = true;
        else if (a == "--vision-tail") sv.e.visual_tail = true;
        else if (a == "--revisit-experts") sv.e.revisit_enabled = true;
        else if (a == "--short-tail" || a == "--short-tail-75") {
            sv.short_tail_enabled = true;
            sv.short_tail_min = a == "--short-tail-75" ? 75 : 65;
        }
        else if (a == "--batch-max" || a == "--vision-batch-max") {
            if (++i >= argc || (strcmp(argv[i], "128") && strcmp(argv[i], "256"))) {
                fprintf(stderr, "%s: 128 or 256\n", a.c_str()); return 2;
            }
            if (a == "--vision-batch-max") sv.e.visual_bmax = atoi(argv[i]);
            else sv.e.bmax = atoi(argv[i]);
        }
        else if (a == "--split-ids") sv.e.split_refill = true;
        else if (a == "--sparse-ids") sv.sparse_ids = true;
        else if (a == "--fetch-stats") sv.fetch_stats = true;
        else if (a == "--fetch-layers") { sv.fetch_stats = true; sv.e.fetch_layers = true; }
        else if (a == "--mtp-adaptive-cost") sv.e.adaptive_cost = true;
        else if (a == "--mtp-full-cost") sv.e.mtp_full_cost = true;
        else if (a == "--mtp-pause-rounds") {
            if (i + 1 >= argc) { fprintf(stderr, "--mtp-pause-rounds: expected an integer from 1 to 128\n"); return 2; }
            char *end = nullptr; errno = 0; const long rounds = strtol(argv[++i], &end, 10);
            if (errno || end == argv[i] || *end || rounds < 1 || rounds > 128) { fprintf(stderr, "--mtp-pause-rounds: expected an integer from 1 to 128\n"); return 2; }
            sv.e.mtp_pause_rounds = (int)rounds;
        }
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
        else if (a == "--fp8-three") sv.e.fp8_three = true;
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
        else if (a == "--expert-cache-gb" && i + 1 < argc) { sv.e.ecache_gb = atof(argv[++i]); if (!(sv.e.ecache_gb > 0)) { fprintf(stderr, "--expert-cache-gb: positive size required\n"); return 1; } }
        else if (a == "--spec-fixed") {
            if (++i >= argc || std::string(argv[i]).size() != 1 || argv[i][0] < '0' || argv[i][0] > '3') {
                fprintf(stderr, "--spec-fixed: 0, 1, 2 or 3 drafts\n"); return 2;
            }
            sv.e.spec_fixed = argv[i][0] - '0';
        }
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
#if M5_HD == 256 && M5_TOPK == 2048
        else if (a == "--mix-group") sv.e.mix_group = true;
        else if (a == "--amix-from") {
            if (++i >= argc || amix_set || (strcmp(argv[i], "4096") && strcmp(argv[i], "8192"))) {
                fprintf(stderr, "--amix-from: expected one threshold, 4096 or 8192\n"); return 2;
            }
            sv.e.amix_from = atoi(argv[i]);
            amix_set = true;
        }
#endif
        else if (a == "--soft-bits") sv.e.soft_bits = true;
        else if (a == "--lin-pdl") sv.e.lin_pdl = true;      // the batched products launched in the shadow of the kernel before   // a greedy row's first choice from the batched head, as before      // every token's logits to the host, as before
        else if (isdigit((unsigned char)a[0])) port = atoi(a.c_str());
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (amix_set && (!sv.spec || !sv.e.mix_group || row)) {
        fprintf(stderr, "--amix-from requires --spec and --mix-group without --row\n"); return 2;
    }
    // the default: the card chooses, places and fetches the experts; a token's routed experts on a second stream (--side-pick)
    if (row && !sv.long_said) sv.long_from = 0;             // --row is what the defaults are checked against
    if (row) { sv.e.map_experts = sv.e.card_experts = sv.e.side_on = sv.e.side_pick = false; sv.e.card_write = true; }
    else if (sv.e.lock_experts && !sv.e.card_experts) sv.e.map_experts = sv.e.card_experts = sv.e.side_on = sv.e.side_pick = true;
    if (port == 1234 || port < 1 || port > 65535) { fprintf(stderr, "refusing port %d\n", port); return 2; }
    sv.ctx = getenv("ENGINE_CTX") ? std::max(16, atoi(getenv("ENGINE_CTX"))) : (sv.slots == 2 ? m5::aTOPK : 8192);
    // Isolate W1/W2 overlap on two-row verification. Leave wide prefill alone.
    if (sv.e.split_refill) {
#ifdef M5_ROW2_RESIDENT
        fprintf(stderr, "--split-ids requires standard MXFP4\n"); return 2;
#endif
        auto &e = sv.e;
        if (script.empty() || !sv.spec || sv.slots != 1 || sv.sparse_ids || !sv.long_from ||
            e.spec_fixed != 1 || e.copy_min || !e.lock_experts || !e.map_experts || !e.side_pick ||
            !e.card_write || !e.side_batch || e.exp_mode || e.share_exp || !e.batch ||
            e.time_forks || getenv("M5_REPEAT_CACHE")) {
            fprintf(stderr, "--split-ids requires --ids --spec --spec-fixed 1 --copy-min 0 and default wide reader with mapped experts\n");
            return 2;
        }
    }
    if (sv.sparse_ids) {
#ifdef M5_ROW2_RESIDENT
        fprintf(stderr, "--sparse-ids requires standard MXFP4\n"); return 2;
#endif
        auto &e = sv.e;
        if (script.empty() || !sv.spec || sv.slots != 1 || sv.long_from || !warm_g || !e.graphs ||
            e.spec_fixed != 1 || e.copy_min || !e.mix_group || e.amix_from != 4096 ||
            !e.lock_experts || !e.map_experts || !e.side_pick || !e.side_batch || !e.card_write ||
            !e.batch || e.bmax != 256 || e.share_exp || e.exp_mode || e.revisit_enabled ||
            m5::aTOPK != 2048 || getenv("M5_REPEAT_CACHE") || getenv("M5_PACKED_KV")) {
            fprintf(stderr, "--sparse-ids requires fresh --ids, --spec --spec-fixed 1 --copy-min 0 --mix-group --amix-from 4096 --batch-max 256 --no-long-read with default mapped experts\n");
            return 2;
        }
        // --batch-max 256 is the control configuration. This isolated profile
        // replaces it with the validated CLI schedule for fresh text only.
        e.file_read = e.file_order = e.split_refill = e.prefill_side = e.exact_tail = true;
        e.bmax = 512;
        e.prefix_rows = 2048;
    }
    if (sv.short_tail_enabled && (!sv.spec || sv.e.bmax != 128)) {
        fprintf(stderr, "--short-tail or --short-tail-75 requires --spec and --batch-max 128\n"); return 2;
    }
    if (sv.batch_slots && sv.slots != 2) { fprintf(stderr, "--batch-slots requires --slots 2\n"); return 2; }
    if (sv.e.spec_fixed == 2 && (!sv.spec || sv.e.exp_mode == 3)) {
        fprintf(stderr, "width three requires --spec without --exp-tile\n"); return 2;
    }
    if (sv.slots == 2) {
        if (sv.spec || !script.empty() || (sv.long_said && sv.long_from) || sv.ctx > m5::aTOPK) {
            fprintf(stderr, "--slots 2 requires plain HTTP decode, --no-long-read and ENGINE_CTX <= %d\n", m5::aTOPK);
            return 2;
        }
        sv.long_from = 0;
    }
    if (getenv("M5_PACKED_KV") && atoi(getenv("M5_PACKED_KV")) == 1) {
        if (sv.slots != 1) {
            fprintf(stderr, "M5_PACKED_KV=1 currently requires --slots 1\n"); return 2;
        }
        sv.e.packed_trunk_kv = true;
    }
    if (getenv("M5_PACKED_MTP_KV") && atoi(getenv("M5_PACKED_MTP_KV")) == 1) {
        if (!sv.e.packed_trunk_kv || !sv.spec) {
            fprintf(stderr, "M5_PACKED_MTP_KV=1 requires M5_PACKED_KV=1 and --spec\n"); return 2;
        }
        sv.e.packed_mtp_kv = true;
    }
    sv.e.expert_budget_auto = getenv("M5_EXPERT_BUDGET_AUTO") && !strcmp(getenv("M5_EXPERT_BUDGET_AUTO"), "1");
    if (sv.e.expert_budget_auto) {
#ifndef M5_ROW2_RESIDENT
        fprintf(stderr, "M5_EXPERT_BUDGET_AUTO requires a row2 build\n"); return 2;
#else
        const char *fit = getenv("M5_PREFILL_FIT_AUTO");
        if (!m5::parse_expert_budget_floor(getenv("ENGINE_MEMFLOOR"), sv.e.efloor_mb)) {
            fprintf(stderr, "M5_EXPERT_BUDGET_AUTO requires a finite nonnegative ENGINE_MEMFLOOR in decimal MB\n"); return 2;
        }
        if (!warm_g || !sv.e.graphs || !sv.spec || sv.slots != 1 || sv.ctx > 32768 || !sv.e.packed_trunk_kv || !sv.e.packed_mtp_kv ||
            !sv.e.compact_scores || !sv.e.compact_state_snap || !sv.e.compact_history_snap ||
            sv.e.bmax != m5::bDEF || sv.e.visual_bmax != 0 || getenv("M5_POOL") || ImageRows::enabled("m5") ||
            (sv.long_from && (!fit || strcmp(fit, "1")))) {
            fprintf(stderr, "M5_EXPERT_BUDGET_AUTO requires warm graphs, single-slot compact row2 text serving, <=32768 context, batch 128, automated long-reader fit if enabled, and no configured vision or debug pool\n"); return 2;
        }
#endif
    }
    if (!sv.tok.load((std::string(argv[1]) + "/tok.bin").c_str())) { fprintf(stderr, "cannot load %s/tok.bin\n", argv[1]); return 1; }
    if (sv.tok.n_ids() != m5::nV) { fprintf(stderr, "%s/tok.bin has %d ids, the model %d\n", argv[1], sv.tok.n_ids(), m5::nV); return 1; }
    const char *periodic_env = getenv("M5_PERIODIC_DRAFT");
    if (periodic_env && !strcmp(periodic_env, "1")) {
        sv.periodic.reset(new PeriodicProposal(sv.tok));
        const char *eight = getenv("M5_PERIODIC_EIGHT");
        sv.e.wide_period = eight && !strcmp(eight, "1") && sv.spec && sv.e.spec_fixed < 0 &&
                           sv.e.bmax >= m5::bWideVR && !sv.host_head && sv.e.copy_min > 0 && sv.e.exp_mode != 3;
        const char *sixteen = getenv("M5_PERIODIC_SIXTEEN");
        sv.e.long_period = sv.e.wide_period && sixteen && !strcmp(sixteen, "1") && sv.e.bmax >= m5::bMaxVR;
        fprintf(stderr, "[serve] periodic draft enabled for greedy adaptive decode\n");
    }
    { ChatM5 cq(sv.tok); if (!cq.has_tokens()) { fprintf(stderr, "%s/tok.bin lacks a control token of the chat protocol\n", argv[1]); return 1; } }
    const auto t0 = clk::now();
    CK(cudaSetDeviceFlags(cudaDeviceMapHost));
    sv.repeat_cache.enabled = sv.spec && getenv("M5_REPEAT_CACHE") && atoi(getenv("M5_REPEAT_CACHE")) == 1;
    sv.repeat_cache.append_enabled = getenv("M5_APPEND_CACHE") && atoi(getenv("M5_APPEND_CACHE")) == 1;
    if (sv.repeat_cache.append_enabled && !sv.repeat_cache.enabled) { fprintf(stderr, "M5_APPEND_CACHE=1 requires --spec and M5_REPEAT_CACHE=1\n"); return 2; }
    sv.repeat_cache.anchor_enabled = getenv("M5_PREFIX_ANCHOR") && atoi(getenv("M5_PREFIX_ANCHOR")) == 1;
    if (sv.repeat_cache.anchor_enabled && !sv.repeat_cache.append_enabled) { fprintf(stderr, "M5_PREFIX_ANCHOR=1 requires --spec, M5_REPEAT_CACHE=1 and M5_APPEND_CACHE=1\n"); return 2; }
    sv.repeat_cache.branch_enabled = getenv("M5_BRANCH_CACHE") && atoi(getenv("M5_BRANCH_CACHE")) == 1;
    if (sv.repeat_cache.branch_enabled && !sv.repeat_cache.anchor_enabled) { fprintf(stderr, "M5_BRANCH_CACHE=1 requires M5_PREFIX_ANCHOR=1\n"); return 2; }
    sv.repeat_cache.two_anchors = getenv("M5_TWO_ANCHORS") && atoi(getenv("M5_TWO_ANCHORS")) == 1;
    if (sv.repeat_cache.two_anchors && !sv.repeat_cache.branch_enabled) { fprintf(stderr, "M5_TWO_ANCHORS=1 requires M5_BRANCH_CACHE=1\n"); return 2; }
    sv.repeat_cache.short_anchor = sv.repeat_cache.two_anchors && getenv("M5_SHORT_ANCHOR") && !strcmp(getenv("M5_SHORT_ANCHOR"), "1");
    sv.logit_check = sv.spec && getenv("M5_LOGIT_CHECK") && atoi(getenv("M5_LOGIT_CHECK")) == 1;
    sv.e.load(argv[1], "", false);
    if (sv.slots == 2) sv.prepare_slots();
    if (sv.repeat_cache.enabled) sv.repeat_cache.prepare(sv.e, sv.ctx);
    sv.e.setup(sv.ctx + (sv.spec ? m5::bVR + 2 : 0)); if (sv.spec) { sv.e.scr_on = true; sv.e.screen_make(); } if (warm_g) sv.e.warm_graphs(sv.sparse_ids);
    int warm_rows = 1024;
    if (sv.e.expert_budget_auto) {
        if (!sv.e.ncap) m5::die("automatic expert budget: no token graphs captured during warmup");
        fprintf(stderr, "m5: expert-budget-warm graphs=%lld\n", (long long)sv.e.ncap);
        warm_rows = m5::expert_budget_warm_rows(sv.ctx, sv.long_from, sv.e.etot, m5::loan_floor(false), m5::pG);
        if (!warm_rows) {
            const char *reason = !sv.long_from ? "configured-off" : sv.ctx <= sv.long_from ? "short-context" : "loan-floor";
            fprintf(stderr, "m5: expert-budget-long-reader enabled=0 reason=%s slots=%d floor=%d rows=0\n", reason, sv.e.etot, m5::loan_floor(false));
            sv.long_from = 0;
        }
    }
    if (sv.long_from) {
        sv.lr = std::make_unique<m5::LongRead>(sv.e); sv.lr->mtp = sv.spec;
        if (!sv.lr->prepare(std::min(sv.ctx, 32768))) {
            fprintf(stderr, "[serve] reading in wide pieces (--long-read) needs the release's formats, the experts' places in one block and in locked host memory: left off\n");
            sv.lr.reset();
            if (sv.e.expert_budget_auto) {
                fprintf(stderr, "m5: expert-budget-long-reader enabled=0 reason=format slots=%d floor=%d rows=%d\n", sv.e.etot, m5::loan_floor(false), warm_rows);
                sv.long_from = 0;
            }
        } else {
            const int original_slots = sv.e.etot;
            const bool warmed = sv.lr->warm(warm_rows);
            if (sv.e.expert_budget_auto && (sv.e.etot != original_slots || sv.e.pt.etot != original_slots || sv.lr->loan.n || sv.lr->restore_slots))
                m5::die("automatic expert budget: warmup failed to restore resident cache");
            if (sv.e.expert_budget_auto && !warmed) {
                // No live loan is left; release the prepared task table,
                // joined matrices and feeder before taking the token path.
                CK(cudaDeviceSynchronize()); sv.lr->destroy(); sv.lr.reset(); sv.long_from = 0;
                fprintf(stderr, "m5: expert-budget-long-reader enabled=0 reason=no-warm-fit slots=%d floor=%d rows=%d\n", sv.e.etot, m5::loan_floor(false), warm_rows);
            } else {
                if (sv.e.expert_budget_auto) fprintf(stderr, "m5: expert-budget-long-reader enabled=1 reason=warm-fit slots=%d floor=%d rows=%d\n", sv.e.etot, m5::loan_floor(false), warm_rows);
                fprintf(stderr, "[serve] prompts of %d tokens or more are read in wide pieces\n", sv.long_from);
            }
        }
    }
    { const m5::CardMem c = m5::card_mem(); if (c.total) fprintf(stderr, "[serve] %.0f of the card's %.0f MiB in use after the start, all programs together\n", c.used / 1048576.0, c.total / 1048576.0); }
    if (sv.e.expert_budget_auto) {
        CK(cudaDeviceSynchronize());
        if (!sv.e.expert_budget_room("ready", 0, m5::expert_budget_ready_margin, true))
            m5::die("automatic expert budget: insufficient GPU memory headroom after warmup");
    }
    fprintf(stderr, "m5: context emission limit uses logical token counts\n");
    fprintf(stderr, "[serve] ready in %.1f s: %d slot(s), context %d\n", ms(t0, clk::now()) / 1e3, sv.slots, sv.ctx);
    if (!script.empty()) {
        std::ifstream f(script); std::string line; int n = 0;
        while (std::getline(f, line)) {
            char *p = &line[0]; auto j = std::make_shared<Job>(); j->max_tokens = (int)strtol(p, &p, 10); j->ignore_eos = true; j->id = std::to_string(n++);
            for (;;) { char *q; const long v = strtol(p, &q, 10); if (q == p) break; j->prompt.push_back((int)v); p = q; }
            if (sv.sparse_ids && (j->prompt.size() < 2052 || j->prompt.size() > 2560 ||
                                  j->max_tokens <= 0 || j->max_tokens > sv.ctx - (int)j->prompt.size())) {
                fprintf(stderr, "--sparse-ids requires 2052..2560 tokens and room for the reply\n"); return 2;
            }
            if (!j->prompt.empty() && j->max_tokens > 0) sv.serve(j);
        }
        if (sv.e.split_refill) fprintf(stderr, "m5: split refill sites %d\n", sv.e.half_sites);
        sv.e.use_write(); return 0;
    }
    static Net net(sv.sh, sv.tok, sv.ctx); net.vocab = m5::nV;
    net.text_stop = true;
    fprintf(stderr, "m5: HTTP visible-text stop enabled\n");
    fprintf(stderr, "m5: HTTP tool-choice policy enabled\n");
    net.chat_fn = [](const JVal &j, Job &job, std::string &err) {
        const JVal *m = j.get("messages");
        if (!m || m->t != JVal::Arr || m->a.empty()) { err = "messages must be a non-empty array"; return false; }
        const JVal *tools = j.get("tools");
        if (!job.managed_mcp) {
            if (const JVal *choice = j.get("tool_choice"); choice && choice->t != JVal::Null) {
                if (choice->t == JVal::Obj || (choice->t == JVal::Str && choice->s == "required")) {
                    err = "Mistral does not support required or named tool_choice; use auto or none"; return false;
                }
                if (choice->t != JVal::Str || (choice->s != "auto" && choice->s != "none")) {
                    err = "Mistral tool_choice must be auto or none"; return false;
                }
                job.m5_suppress_tools = choice->s == "none";
            }
            if (const JVal *parallel = j.get("parallel_tool_calls"); parallel && parallel->t != JVal::Null) {
                if (parallel->t != JVal::Bool) { err = "parallel_tool_calls must be a boolean"; return false; }
                if (!parallel->b) { err = "Mistral does not support parallel_tool_calls=false"; return false; }
            }
        }
        static SegIds kept;                                  // the network thread alone comes here
        ChatM5 cq(sv.tok); cq.allow_images = true; cq.kept = &kept; std::string eff;
        if (job.m5_suppress_tools) {
            std::string validated;
            if (!cq.tools_text(tools, validated)) { err = cq.err; return false; }
            tools = nullptr;
        }
        if (!cq.encode(*m, tools, j.get("reasoning_effort"), j.get("response_format"), j.get("continue_final_message"), eff)) { err = cq.err; return false; }
        if (job.m5_suppress_tools && std::find(cq.ids.begin() + cq.prefix_at, cq.ids.end(), cq.CALLS) != cq.ids.end()) {
            err = "tool_choice=none cannot continue an assistant tool call"; return false;
        }
        net.tokms = cq.tokms;
        job.prompt = cq.ids; job.prefix.assign(cq.ids.begin() + cq.prefix_at, cq.ids.end());
        if (!job.images.prepare(*m, job.prompt, false, sv.slots == 1, err)) return false;
        if (tools) job.tools = *tools;
        return true;
    };
    {
        cudaDeviceProp pr; int dev = 0; CK(cudaGetDevice(&dev)); CK(cudaGetDeviceProperties(&pr, dev));
        char b[512];
        snprintf(b, sizeof b, "{\"model\":\"%s\",\"family\":\"mistral5\",\"format\":\"the release's own\",\"hidden\":%d,\"vocab\":%d,\"context\":%d,\"slots\":%d,\"drafter\":%s,"
                 "\"device\":\"%s\",\"multiprocessors\":%d,\"memory_gb\":%.1f}", MODEL, m5::nD, m5::nV, sv.ctx, sv.slots, sv.spec ? "true" : "false", pr.name, pr.multiProcessorCount, pr.totalGlobalMem / 1073741824.0);
        net.info = b;
        if (sv.slots == 1 && ImageRows::enabled("m5")) net.info.insert(net.info.size()-1, ",\"vision\":true");
    }
    // Optional bundled chat. Only these three fixed assets are read, once at startup.
    if (const char *dir = getenv("M5_UI_DIR"); dir && *dir) {
        auto load = [dir](const char *name, std::string &out) {
            std::ifstream f(std::string(dir) + "/" + name, std::ios::binary);
            if (!f) return false;
            out.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
            return !f.bad() && !out.empty();
        };
        if (!load("index.html", net.ui_html) || !load("app.css", net.ui_css) || !load("app.js", net.ui_js)) {
            fprintf(stderr, "Cannot load chat assets from M5_UI_DIR=%s\n", dir);
            return 1;
        }
    }
    if (!net.open(port)) { fprintf(stderr, "cannot listen on 127.0.0.1:%d (error %d)\n", port, WSAGetLastError()); return 1; }
    if (getenv("M5_FORK_FETCH_BLOCKS")) fprintf(stderr, "[serve] fork-fetch-blocks=%d time-forks=%d\n", sv.e.fork_fetch_blocks, int(sv.e.time_forks));
    fprintf(stderr, "[serve] listening on http://127.0.0.1:%d/v1\n", port);
    std::thread([] { net.run(); }).detach();
    if (sv.slots == 2) sv.run_two(); else sv.run();
    return 0;
}
