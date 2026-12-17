// Qwen4-35B-A3B on a Radeon, from the command line:
//   q4vk <packed dir> <tag> --tokens 1,2,3 [--new 8] [--ctx 4096] [--device <part of its name>]
//   q4vk <packed dir> <tag> --test [--new 200]     a known question against the reference's answer, then the time of a step
//        [--hs out.f32]      the residual streams after every layer of every step, for tools/q4_ref.py --q --force
//        [--dump out.json]   the form tools/compare_q4.py reads
//        [--sl-min 160] [--sl-experts 0]   subgroups that share a set of 16 rows: enough for this many in a product; a fixed number for the experts
//        [--old-wait]        the barriers of version 2, which also waited for indirect arguments
//        [--no-merge]        a sublayer's output added to the streams by a stage of its own, as in version 2
//        [--profile]         time by stage, summed over the steps
#include "qwen4.h"
#include <chrono>

int main(int argc, char **argv) {
    if (argc < 3) die("q4vk <packed dir> <tag> --test | --tokens 1,2,3 [--new n] [--ctx n] [--device name] [--hs file] [--dump file] [--profile]");
    std::vector<int> toks; int n_new = 8, ctx = 4096, slm = 160, sle = 0; const char *dev = nullptr, *hsf = nullptr, *df = nullptr; bool prof = false, test = false, oldw = false, merge = true;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i]; const char *v = i + 1 < argc ? argv[i + 1] : nullptr;
        if (a == "--profile") { prof = true; continue; }
        if (a == "--old-wait") { oldw = true; continue; }
        if (a == "--no-merge") { merge = false; continue; }
        if (a == "--test") { test = true; n_new = 200; continue; }
        if (!v) die("a value is missing after ", a);
        if (a == "--tokens") for (const char *p = v; *p;) { char *e; toks.push_back((int)strtol(p, &e, 10)); if (e == p) die("bad tokens: ", v); p = *e == ',' ? e + 1 : e; }
        else if (a == "--new") n_new = atoi(v); else if (a == "--ctx") ctx = atoi(v); else if (a == "--sl-min") slm = atoi(v); else if (a == "--sl-experts") sle = atoi(v); else if (a == "--device") dev = v; else if (a == "--hs") hsf = v; else if (a == "--dump") df = v; else die("unknown option ", a);
        ++i;
    }
    // "What is the capital of Sweden? Answer in one sentence.", reasoning off, and tools/q4_ref.py's greedy answer to the end of the turn.
    const std::vector<int> ask = {248045, 8678, 198, 24342, 286, 4879, 369, 716, 310, 974, 13, 248046, 198, 248045, 846, 198, 3710, 369, 279, 6511, 314, 22466, 30, 21134, 303, 799, 11316, 13, 248046, 198, 248045, 74455, 198, 248068, 248069};
    const std::vector<int> answer = {760, 6511, 314, 22466, 369, 50332, 13, 248046};
    if (test) { toks = ask; n_new = std::max(n_new, (int)answer.size()); }
    if (slm < 0 || (sle != 0 && sle != 1 && sle != 2 && sle != 4)) die("--sl-experts takes 0, 1, 2 or 4");
    if (toks.empty()) die("no tokens");
    const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    bool bad = false; Gpu g; g.open(dev); printf("%s, %s\n", g.name.c_str(), g.driver.c_str());
    {
        double t0 = now(); Qwen4 m(g); m.sl_min = slm; m.sl_experts = sle; m.old_wait = oldw; m.merge = merge; m.open(argv[1], argv[2], ctx, hsf || df, prof); printf("loaded in %.1f s, %zu kernels, router in %s\n", now() - t0, m.kern.size(), m.rbf ? "bf16" : "f32"); fflush(stdout);
        for (int t : toks) if (t < 0 || t >= m.V) die("a token past the vocabulary");
        FILE *hf = hsf ? fopen(hsf, "wb") : nullptr, *jf = df ? fopen(df, "w") : nullptr; if ((hsf && !hf) || (df && !jf)) die("cannot write the dump");
        std::vector<int> out; std::vector<double> ms; std::map<std::string, double> by; const int W = m.HC * m.H;
        if (jf) fprintf(jf, "{\"steps\": [");
        for (size_t n = 0; n < toks.size() + n_new - 1; ++n) {
            const int tok = n < toks.size() ? toks[n] : out.back(); if (jf) fprintf(jf, "%s{\"pos\": %zu, \"token\": %d, \"layers\": [", n ? ",\n" : "", n, tok);
            t0 = now();
            const int next = m.step(tok, !hf && !jf ? std::function<void(int)>() : [&](int i) {
                const float *h = (const float *)m.hs.p; if (hf) fwrite(h, 4, W, hf);
                if (!jf) return; double s = 0; for (int k = 0; k < W; ++k) s += (double)h[k] * h[k];
                fprintf(jf, "%s{\"layer\": %d, \"norm\": %.9g, \"experts\": [", i ? ", " : "", i, sqrt(s)); for (int k = 0; k < m.TOPK; ++k) fprintf(jf, "%s%u", k ? ", " : "", m.experts(i)[k]); fprintf(jf, "]}");
            });
            ms.push_back((now() - t0) * 1e3); if (n + 1 >= toks.size()) out.push_back(next);
            if (prof) { size_t at = 0; for (Rec *r : m.recs) { for (uint32_t k = 1; k < r->nq; ++k) by[m.lab[at + k]] += r->us(k - 1, k); at += r->nq; } }
            if (jf) {
                const float *l = (const float *)m.l.p; std::vector<int> o(m.V); for (int k = 0; k < m.V; ++k) o[k] = k;
                std::partial_sort(o.begin(), o.begin() + 5, o.end(), [&](int a, int b) { return l[a] > l[b]; }); fprintf(jf, "], \"top\": ["); for (int k = 0; k < 5; ++k) fprintf(jf, "%s[%d, %.9g]", k ? ", " : "", o[k], l[o[k]]); fprintf(jf, "]}");
            }
        }
        if (jf) { fprintf(jf, "\n], \"generated\": ["); for (size_t i = 0; i < out.size(); ++i) fprintf(jf, "%s%d", i ? ", " : "", out[i]); fprintf(jf, "]}\n"); fclose(jf); } if (hf) fclose(hf);
        printf("generated:"); for (int t : out) printf(" %d", t);
        std::vector<double> s(ms.begin() + std::min<size_t>(ms.size() - 1, 2), ms.end()); std::sort(s.begin(), s.end()); printf("\nstep: median %.2f ms, best %.2f (%zu steps)", s[s.size() / 2], s[0], s.size());
        if (!prof && !hsf && !df) { double a = 0; const size_t k = std::min<size_t>(n_new, ms.size()); for (size_t i = ms.size() - k; i < ms.size(); ++i) a += ms[i]; printf("; %.1f tokens/s over the last %zu", 1e3 * k / a, k); }
        printf("\n"); if (test) { const bool ok = std::equal(answer.begin(), answer.end(), out.begin()); printf("the capital of Sweden: %s\n", ok ? "the reference's answer, all 8 tokens" : "NOT the reference's answer"); bad = !ok; }
        if (prof) { double all = 0; for (auto &b : by) all += b.second; printf("by stage, ms a step:\n"); for (auto &b : by) printf("  %-14s %8.3f  %4.1f %%\n", b.first.c_str(), b.second / ms.size() * 1e-3, 100 * b.second / all); printf("  %-14s %8.3f\n", "all", all / ms.size() * 1e-3); }
    }
    g.close(); return bad;
}
