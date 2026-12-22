// Qwen4-35B-A3B on a Radeon, from the command line:
//   q4vk <packed dir> <tag> --tokens 1,2,3 | --file ids.txt  [--new 8] [--ctx 4096] [--device <part of its name>]
//   q4vk <packed dir> <tag> --test [--new 200]     a known question against the reference's answer, then the time of a step
//   q4vk <packed dir> <tag> --read 500,2500,8000   time of reading prompts of these lengths (from --file, or made-up ids)
//   q4vk <packed dir> <tag> --serve    stays loaded and answers lines on stdin:
//        gen <at most so many new tokens> <all ids of the prompt>    gives "start <ids of it already read>", a line an id as it comes, the stop id
//                                    included, and "end stop|length|cancel|full <prompt ids read> <seconds> <new ids> <seconds>", or "error <why>"
//                                    (--turn 248045,248046: the ids that begin and end a turn)
//        see <file>                  the images of the next gen, and of that one only: int32 images, then start, height, width of each (after the spatial
//                                    merge; start: the index of its first <|image_pad|> in the prompt), then all their rows as floats, H a row.
//                                    vk/see.py makes the rows, vk/serve.py does all of it. No answer of its own: gen gives the error
//        cancel                      ends the reply being written;   the end of stdin ends the program
//        A prompt that goes on from the last conversation, or parts from it after its last <|im_start|>, is not read from the beginning. Greedy.
//        [--same 2500]       those up to this long are also read a token at a time: the state and the logits must be the same, bit for bit
//        [--widths 1,8,64,256,1024]   the launches to record: tokens each takes at most       [--at-once 8]   vectors a product takes at once
//        [--hs out.f32]      the residual streams after every layer of every position, for tools/q4_ref.py --q --force
//        [--dump out.json]   the form tools/compare_q4.py reads (the logits only where a launch ends)
//        [--sl-min 160] [--sl-experts 0]   subgroups that share a set of 16 rows: enough for this many in a product; a fixed number for the experts
//        [--merge]           a sublayer's output added to the streams by the next gate, not by a stage of its own
//        [--gate 1,1,256] [--gdn 1]   how a launch of one token does two of its stages: the same bits, only the time differs (qwen4.h, gate1 and gdn1)
//        [--see file]        the images of the tokens given, in the form of the line `see` above
//        [--profile]         time by stage
//        [--kernels dir]     registers and memory of every kernel as the driver compiled it, and its machine code into dir
#include "qwen4.h"
#include <chrono>
#include <condition_variable>
#include <deque>
#include <iostream>
#include <mutex>

static std::vector<int> numbers(const char *v) { std::vector<int> r; for (const char *p = v; *p;) { char *e; r.push_back((int)strtol(p, &e, 10)); if (e == p) die("bad numbers: ", v); p = e + strspn(e, ", \r\n\t"); } return r; }
static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

// Reads what `see` names. Nothing, or why it cannot be used.
static const char *look(const char *path, int H, int most, Images &im) {
    FILE *f = fopen(path, "rb"); if (!f) return "the image rows cannot be opened"; const auto end = [&](const char *w) { fclose(f); return w; };
    int32_t n = 0; if (fread(&n, 4, 1, f) != 1 || n < 1 || n > 64) return end("1 to 64 images");
    size_t all = 0; int free_from = 0;
    for (int i = 0; i < n; ++i) { int32_t v[3]; if (fread(v, 4, 3, f) != 3 || v[0] < free_from || v[1] < 1 || v[2] < 1 || v[1] > most || v[2] > most || all + (size_t)v[1] * v[2] > (size_t)most) return end("an image's place or size is out of range"); im.grids.push_back({v[0], v[1], v[2], (int)all}); all += (size_t)v[1] * v[2]; free_from = v[0] + v[1] * v[2]; }
    im.rows.resize(all * H); if (fread(im.rows.data(), 4, im.rows.size(), f) != im.rows.size() || fgetc(f) != EOF) return end("the image rows are not of the size that was given");
    for (float x : im.rows) if (!std::isfinite(x)) return end("an image row is not a number"); return end(nullptr);
}

static void answer_lines(Qwen4 &m, int START, int STOP) {
    std::mutex mu; std::condition_variable cv; std::deque<std::string> q; bool over = false; std::atomic<long long> asked{0}, gone{0}; long long me = 0;    // replies asked for, and cancelled up to which
    std::thread in([&] { std::string s; while (std::getline(std::cin, s)) { while (!s.empty() && (s.back() == '\r' || s.back() == ' ')) s.pop_back(); if (s == "cancel") { gone = asked.load(); continue; } if (s.empty()) continue; { std::lock_guard<std::mutex> k(mu); q.push_back(s); ++asked; } cv.notify_one(); } { std::lock_guard<std::mutex> k(mu); over = true; gone = 1ll << 60; } cv.notify_one(); });
    printf("ready %d\n", m.ctx); fflush(stdout); Images next_images; const char *blind = nullptr;
    for (;;) {
        std::string s; { std::unique_lock<std::mutex> k(mu); cv.wait(k, [&] { return over || !q.empty(); }); if (over) break; s = q.front(); q.pop_front(); ++me; }
        const auto no = [](const char *w) { printf("error %s\n", w); fflush(stdout); };
        if (!s.compare(0, 4, "see ")) { next_images = Images(); blind = look(s.c_str() + 4, m.H, Qwen4::SEE, next_images); continue; }
        Images im = std::move(next_images); next_images = Images(); const char *bad_images = blind; blind = nullptr; if (bad_images) { no(bad_images); continue; }
        if (s.compare(0, 4, "gen ")) { no("unknown command"); continue; }
        std::vector<int> t; bool ok = true; for (const char *p = s.c_str() + 4; *p;) { char *e; t.push_back((int)strtol(p, &e, 10)); if (e == p) { ok = false; break; } p = e + strspn(e, ", "); }
        if (!ok || t.size() < 2) { no("gen <at most so many new tokens> <ids>"); continue; } const int most = t[0]; t.erase(t.begin());
        for (int x : t) ok = ok && x >= 0 && x < m.V; if (!ok || most < 1) { no("a number out of range"); continue; } if ((int)t.size() > m.ctx) { no("the prompt is longer than the context"); continue; }
        if (!im.grids.empty() && im.grids.back().start + im.grids.back().h * im.grids.back().w >= (int)t.size()) { no("an image past the prompt"); continue; }
        m.see(std::move(im)); const int had = m.resume(t); printf("start %d\n", had); fflush(stdout); double t0 = now(); int next = 0, cut = 0; const char *why = nullptr;
        for (int i = (int)t.size() - 1; i > had; --i) if (t[i] == START) { cut = i; break; }
        while (m.pos < (int)t.size()) { if (gone >= me) { why = "cancel"; break; } const int to = m.pos < cut ? cut : (int)t.size(), n = std::min(m.launches.back().B, to - m.pos); next = m.launch(&t[m.pos], n, m.pos + n == (int)t.size()); if (m.pos == cut) m.set_mark(); }
        const int rd = m.pos - had; const double s1 = now() - t0; t0 = now(); int out = 0;
        while (!why) { printf("%d\n", next); fflush(stdout); ++out; if (next == STOP || next == m.EOS) why = "stop"; else if (out >= most) why = "length"; else if (gone >= me) why = "cancel"; else if (m.pos >= m.ctx) why = "full"; else next = m.step(next); }
        printf("end %s %d %.3f %d %.3f\n", why, rd, s1, out, now() - t0); fflush(stdout);
    }
    in.join();
}

int main(int argc, char **argv) {
    if (argc < 3) die("q4vk <packed dir> <tag> --test | --read lengths | --tokens 1,2,3 | --file ids.txt [--new n] [--ctx n] [--widths 1,8,64] [--device name] [--profile]");
    std::vector<int> toks, lens, widths = {1, 8, 64, 256, 1024}, turn = {248045, 248046}, gate1 = {1, 1, 256}; int gdn1 = 1; int n_new = 8, ctx = 0, slm = 160, sle = 0, at_once = 8, same = 0; const char *dev = nullptr, *hsf = nullptr, *sf = nullptr, *df = nullptr, *kd = nullptr; bool prof = false, test = false, merge = false, serve = false;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i]; const char *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (a == "--profile") { prof = true; continue; }
        if (a == "--merge") { merge = true; continue; }
        if (a == "--serve") { serve = true; continue; }
        if (a == "--test") { test = true; n_new = 200; continue; }
        if (!v) die("a value is missing after ", a);
        if (a == "--tokens") toks = numbers(v); else if (a == "--read") lens = numbers(v); else if (a == "--widths") widths = numbers(v); else if (a == "--turn") { turn = numbers(v); if (turn.size() != 2) die("--turn takes two ids"); }
        else if (a == "--file") { FILE *f = fopen(v, "rb"); if (!f) die("cannot open ", v); std::string s; char b[65536]; for (size_t n; (n = fread(b, 1, sizeof b, f)) > 0;) s.append(b, n); fclose(f); toks = numbers(s.c_str()); }
        else if (a == "--gate") gate1 = numbers(v); else if (a == "--gdn") gdn1 = atoi(v); else if (a == "--new") n_new = atoi(v); else if (a == "--ctx") ctx = atoi(v); else if (a == "--same") same = atoi(v); else if (a == "--at-once") at_once = atoi(v); else if (a == "--sl-min") slm = atoi(v); else if (a == "--sl-experts") sle = atoi(v);
        else if (a == "--device") dev = v; else if (a == "--hs") hsf = v; else if (a == "--see") sf = v; else if (a == "--dump") df = v; else if (a == "--kernels") kd = v; else die("unknown option ", a);
        ++i;
    }
    // "What is the capital of Sweden? Answer in one sentence.", reasoning off, and tools/q4_ref.py's greedy answer to the end of the turn.
    const std::vector<int> ask = {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198, 3710, 369, 279, 6511, 314, 22466, 30, 21134, 303, 799, 11316, 13, 248046, 198, 248045, 74455, 198, 248068, 248069};
    const std::vector<int> answer = {760, 6511, 314, 22466, 369, 50332, 13, 248046};
    if (test) { toks = ask; n_new = std::max(n_new, (int)answer.size()); }
    if (slm < 0 || (sle != 0 && sle != 1 && sle != 2 && sle != 4)) die("--sl-experts takes 0, 1, 2 or 4");
    if (gate1.size() != 3 || (gate1[0] != 1 && gate1[0] != 2 && gate1[0] != 4 && gate1[0] != 8) || gate1[1] < 1 || (gate1[2] != 32 && gate1[2] != 64 && gate1[2] != 128 && gate1[2] != 256)) die("--gate takes 1|2|4|8, times, 32|64|128|256");
    if (at_once != 1 && at_once != 2 && at_once != 4 && at_once != 8) die("--at-once takes 1, 2, 4 or 8");
    for (int x : widths) if (x < 1 || x > 2048) die("a launch takes 1 to 2048 tokens"); if (n_new < 1) die("--new takes 1 or more");
    const int longest = lens.empty() ? 0 : *std::max_element(lens.begin(), lens.end()); for (int x : lens) if (x < 1) die("a prompt has a token or more");
    if (toks.empty() && lens.empty() && !serve) die("no tokens");
    if (!ctx && serve) ctx = 32768;
    if (!ctx) ctx = std::max(4096, ((lens.empty() ? (int)toks.size() : longest) + n_new + 1023) / 1024 * 1024);
    std::vector<std::pair<int, int>> wd; for (int x : widths) { int no = 1; while (no * 2 <= std::min(x, at_once)) no *= 2; wd.push_back({x, no}); }
    bool bad = false; Gpu g; g.ask = kd != nullptr; g.open(dev); printf("%s, %s\n", g.name.c_str(), g.driver.c_str());
    {
        double t0 = now(); Qwen4 m(g); m.sl_min = slm; m.sl_experts = sle; m.merge = merge; std::copy(gate1.begin(), gate1.end(), m.gate1); m.gdn1 = gdn1 != 0; m.open(argv[1], argv[2], ctx, wd, hsf || df, prof); printf("loaded in %.1f s, %zu kernels, router in %s, room for %d tokens, launches of", now() - t0, m.kern.size(), m.rbf ? "bf16" : "f32", ctx);
        for (auto &u : m.launches) printf(" %d", u.B); printf("\n"); fflush(stdout); if (kd) for (auto &k : m.kern) g.describe(k.first, k.second, kd);
        if (!lens.empty() && (int)toks.size() < longest) { if (!toks.empty()) printf("the prompt is repeated: it has %zu tokens\n", toks.size()); uint64_t x = 1; const size_t k = toks.size(); for (size_t i = k; (int)i < longest; ++i) { x = x * 6364136223846793005ull + 1442695040888963407ull; toks.push_back(k ? toks[i % k] : (int)((x >> 33) % (uint64_t)std::min(m.V, 200000))); } }
        for (int t : toks) if (t < 0 || t >= m.V) die("a token past the vocabulary");
        if (sf) { Images im; if (const char *w = look(sf, m.H, Qwen4::SEE, im)) die(w); m.see(std::move(im)); }
        std::map<std::string, double> by; double in_all = 0;
        const auto timed = !prof ? std::function<void(const Qwen4::Launch &, bool)>() : [&](const Qwen4::Launch &u, bool tail) {
            size_t at = 0; for (Rec *r : tail ? u.tail : u.body) { for (uint32_t k = 1; k < r->nq; ++k) { const double v = r->us(k - 1, k); by[(tail ? u.tlab : u.lab)[at + k]] += v; in_all += v; } at += r->nq; } };
        const auto stages = [&](double per, const char *what) { if (!prof) return; printf("by stage, ms %s:\n", what); for (auto &b : by) printf("  %-16s %9.3f  %4.1f %%\n", b.first.c_str(), b.second * 1e-3 / per, 100 * b.second / in_all); printf("  %-16s %9.3f\n", "all", in_all * 1e-3 / per); by.clear(); in_all = 0; };
        const auto read = [&](const std::vector<int> &p, int widest) { int next = 0; for (size_t i = 0; i < p.size();) { const int n = (int)std::min<size_t>(widest, p.size() - i); next = m.launch(&p[i], n, i + n == p.size(), nullptr, timed); i += n; } return next; };
        if (serve) { answer_lines(m, turn[0], turn[1]); } else if (!lens.empty()) {
            read(std::vector<int>(toks.begin(), toks.begin() + std::min<size_t>(toks.size(), 2 * m.launches.back().B)), m.launches.back().B); by.clear(); in_all = 0;    // the first launches touch everything for the first time
            for (int n : lens) {
                const std::vector<int> p(toks.begin(), toks.begin() + n); m.reset(); t0 = now(); const int a = read(p, m.launches.back().B); const double s = now() - t0;
                printf("prompt of %d tokens: %.3f s, %.0f tokens/s; the token after it %d\n", n, s, n / s, a); fflush(stdout); stages(1, "for the prompt");
                if (n > same) continue;
                const auto x = m.copy();
                for (size_t k = 0; k + 1 < m.launches.size(); ++k) {
                    const int wide = m.launches[k].B; m.reset(); t0 = now(); const int b = read(p, wide); const double s1 = now() - t0; by.clear(); in_all = 0;
                    const auto y = m.copy(); size_t off = 0, all = 0, parts = 0; double most = 0;
                    for (size_t i = 0; i < x.size(); ++i) { const float *u = (const float *)x[i].data(), *v = (const float *)y[i].data(); size_t d = 0; for (size_t j = 0; j < x[i].size() / 4; ++j) if (memcmp(u + j, v + j, 4)) { ++d; most = std::max(most, (double)fabsf(u[j] - v[j])); } off += d; all += x[i].size() / 4; parts += d > 0; }
                    printf("  in launches of %d: %.3f s, %.0f tokens/s; %s", wide, s1, n / s1, off || a != b ? "NOT the same" : "the same state and logits, bit for bit"); if (off || a != b) { printf(": %zu of %zu numbers in %zu of %zu parts, by at most %.3g; the token after it %d", off, all, parts, x.size(), most, b); bad = true; } printf("\n"); fflush(stdout);
                }
            }
        } else {
            FILE *hf = hsf ? fopen(hsf, "wb") : nullptr, *jf = df ? fopen(df, "w") : nullptr; if ((hsf && !hf) || (df && !jf)) die("cannot write the dump");
            std::vector<int> out; std::vector<double> ms; const int W = m.HC * m.H; std::vector<float> seen; std::vector<uint32_t> ex; double s_read = 0;
            if (jf) fprintf(jf, "{\"steps\": [");
            while ((int)out.size() < n_new) {
                const bool prompt = m.pos < (int)toks.size(); const int p0 = m.pos, n = prompt ? std::min<int>(m.launches.back().B, (int)toks.size() - p0) : 1, *tok = prompt ? &toks[p0] : &out.back(); const std::vector<int> in(tok, tok + n);
                seen.resize((size_t)n * m.L * W); ex.resize((size_t)n * m.L * m.TOPK); t0 = now();
                const int next = m.launch(in.data(), n, jf || p0 + n >= (int)toks.size(), !hf && !jf ? Qwen4::Seen() : [&](int i, int c) {
                    for (int k = 0; k < c; ++k) { memcpy(&seen[((size_t)k * m.L + i) * W], (const float *)m.hs.p + (size_t)k * W, (size_t)W * 4); memcpy(&ex[((size_t)k * m.L + i) * m.TOPK], m.experts(i, k), (size_t)m.TOPK * 4); }
                }, prompt && n_new > 1 ? nullptr : timed);
                const double s = now() - t0; if (prompt) s_read += s; else ms.push_back(s * 1e3); if (m.pos >= (int)toks.size()) out.push_back(next);
                if (hf) fwrite(seen.data(), 4, seen.size(), hf);
                if (jf) for (int c = 0; c < n; ++c) {
                    fprintf(jf, "%s{\"pos\": %d, \"token\": %d, \"layers\": [", p0 + c ? ",\n" : "", p0 + c, in[c]);
                    for (int i = 0; i < m.L; ++i) {
                        const float *h = &seen[((size_t)c * m.L + i) * W]; double q = 0; for (int k = 0; k < W; ++k) q += (double)h[k] * h[k];
                        fprintf(jf, "%s{\"layer\": %d, \"norm\": %.9g, \"experts\": [", i ? ", " : "", i, sqrt(q)); for (int k = 0; k < m.TOPK; ++k) fprintf(jf, "%s%u", k ? ", " : "", ex[((size_t)c * m.L + i) * m.TOPK + k]); fprintf(jf, "]}");
                    }
                    fprintf(jf, "], \"top\": [");
                    if (c == n - 1) {
                        const float *l = (const float *)m.l.p; std::vector<int> o(m.V); for (int k = 0; k < m.V; ++k) o[k] = k;
                        std::partial_sort(o.begin(), o.begin() + 5, o.end(), [&](int a, int b) { return l[a] > l[b]; }); for (int k = 0; k < 5; ++k) fprintf(jf, "%s[%d, %.9g]", k ? ", " : "", o[k], l[o[k]]);
                    }
                    fprintf(jf, "]}");
                }
            }
            if (jf) { fprintf(jf, "\n], \"generated\": ["); for (size_t i = 0; i < out.size(); ++i) fprintf(jf, "%s%d", i ? ", " : "", out[i]); fprintf(jf, "]}\n"); fclose(jf); } if (hf) fclose(hf);
            printf("generated:"); for (int t : out) printf(" %d", t); printf("\nprompt: %zu tokens in %.1f ms\n", toks.size(), s_read * 1e3);
            if (!ms.empty()) { std::vector<double> s = ms; std::sort(s.begin(), s.end()); double a = 0; for (double x : ms) a += x; printf("step: median %.2f ms, best %.2f (%zu steps)", s[s.size() / 2], s[0], s.size()); if (!prof && !hsf && !df) printf("; %.1f tokens/s", 1e3 * ms.size() / a); printf("\n"); }
            if (test) { const bool ok = std::equal(answer.begin(), answer.end(), out.begin()); printf("the capital of Sweden: %s\n", ok ? "the reference's answer, all 8 tokens" : "NOT the reference's answer"); bad = !ok; }
            stages((double)std::max<size_t>(ms.size(), 1), "a step");
        }
    }
    g.close(); return bad;
}
