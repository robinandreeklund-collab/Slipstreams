// The long read (m5_prompt_pass.cuh) beside the token path: the first choice and the KL divergence at every position of a
// text, the same bits however the text is cut, the tokens that follow it, the places after it, and its speed.
//   m5_prompt_pass.exe <packed dir> <file of ids> [positions to time, 16384] [release dir]
// Build as m5_prompt_prod.cu.
#define M5_NO_MAIN
#include <cuda_fp8.h>
#include <functional>
#include "m5.cu"
namespace m5 {
#include "m5_prompt.cuh"
#include "m5_prompt_prod.cuh"
#include "m5_prompt_rest.cuh"
#include "m5_prompt_route.cuh"
#include "m5_prompt_attn.cuh"
#include "m5_prompt_lend.cuh"
#include "m5_prompt_pass.cuh"
}
int main(int argc, char **argv) {
    using namespace m5;
    if (argc < 3) { fprintf(stderr, "m5_prompt_pass <packed dir> <file of ids> [positions to time] [release dir]\n"); return 1; }
    std::vector<int> ids; { std::ifstream f(argv[2]); std::string s((std::istreambuf_iterator<char>(f)), {}); for (char *p = strtok(&s[0], ", \r\n\t"); p; p = strtok(nullptr, ", \r\n\t")) ids.push_back(atoi(p)); }
    const int T = (int)ids.size(), R = argc > 3 ? atoi(argv[3]) : 16384; if (T < 64) { fprintf(stderr, "a text of 64 tokens or more\n"); return 1; }
    static Engine e; e.lock_experts = e.map_experts = e.card_experts = e.side_on = e.side_pick = true; CK(cudaSetDeviceFlags(cudaDeviceMapHost)); e.load(argv[1], argc > 4 ? argv[4] : "", false); e.setup(std::max(T, R) + 64);
    const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; bool ok = true;
    const auto top = [](const float *h) { int b = 0; for (int i = 1; i < nV; ++i) if (h[i] > h[b]) b = i; return b; };
    const auto follow = [&](int n) { std::vector<int> t; t.push_back(top(e.hlogits)); while ((int)t.size() < n) { e.step(t.back(), true); CK(cudaStreamSynchronize(e.sm)); t.push_back(top(e.hlogits)); } return t; };
    e.places_side(false); for (int x = 0; x < mE; ++x) for (const Block &B : e.blocks) if (B.ffn == 2 && x < e.ecap) (void)e.expert_place(B.layer, x);
    // the parts the text was made of, each from nothing: the span between the reference's own runs (MISTRAL5.md) is for these
    std::vector<int> cuts = {0, T}; if (T == 2645) cuts = {0, 668, 1335, 1999, 2645};
    const auto tokens = [&](std::vector<float> &w, const std::vector<int> &c) { w.resize((size_t)T * nV); const double a = now(); for (size_t k = 0; k + 1 < c.size(); ++k) { e.reset(); for (int p = c[k]; p < c[k + 1]; ++p) { e.step(ids[p], true); CK(cudaStreamSynchronize(e.sm)); memcpy(&w[(size_t)p * nV], e.hlogits, (size_t)nV * 4); } } printf("token path: %d positions in %zu parts with their logits in %.1f s\n", T, c.size() - 1, now() - a); fflush(stdout); };
    std::vector<float> wparts, want; tokens(wparts, cuts); tokens(want, {0, T}); const std::vector<int> after = follow(32); double t0;
    LongRead r(e); if (!r.prepare(std::max(T, R))) die("the long read cannot be prepared"); t0 = now(); if (!r.open(std::max(T, R), std::max(T, R))) die("the long read cannot be opened"); printf("opened in %.1f ms: %d places lent, %zu bytes of them the read's own\n", 1e3 * (now() - t0), r.loan.n, (size_t)(r.feed.buf[0] - r.loan.base)); fflush(stdout);
    // 1: every position against the token path
    const auto soft = [](const float *h, std::vector<double> &o) { double m = h[0]; for (int i = 1; i < nV; ++i) m = std::max(m, (double)h[i]); double s = 0; for (int i = 0; i < nV; ++i) s += exp(h[i] - m); s = log(s) + m; for (int i = 0; i < nV; ++i) o[i] = h[i] - s; };
    std::vector<float> got((size_t)T * nV), last; const auto compare = [&](const std::vector<float> &want, double least, double most) { std::vector<double> kl(T); std::vector<int> same(T); std::vector<double> gap(T); std::vector<std::thread> th; std::atomic<int> next{0};
      for (int k = 0; k < 12; ++k) th.emplace_back([&] { std::vector<double> a(nV), b(nV); for (int p; (p = next.fetch_add(1)) < T;) { soft(&want[(size_t)p * nV], a); soft(&got[(size_t)p * nV], b); double d = 0; for (int i = 0; i < nV; ++i) d += exp(a[i]) * (a[i] - b[i]); kl[p] = d; const int x = top(&want[(size_t)p * nV]), y = top(&got[(size_t)p * nV]); same[p] = x == y; gap[p] = a[x] - a[y]; } });
      for (auto &t : th) t.join(); double s = 0, m = 0; int n = 0; for (int p = 0; p < T; ++p) { s += kl[p]; m = std::max(m, kl[p]); n += same[p]; } auto o = kl; std::sort(o.begin(), o.end());
      printf("against the token path: the same first choice at %d of %d positions; KL divergence mean %.2e, median %.2e, 99th of a hundred %.2e, largest %.2e\n", n, T, s / T, o[T / 2], o[T * 99 / 100], m);
      for (int p = 0, k = 0; p < T && k < 60; ++p) if (!same[p]) { printf("  position %d: another choice; the token path has them %.3f nats apart, KL %.2e\n", p, gap[p], kl[p]); ++k; }
      for (const int a : {0, 512, 1024, 2048}) if (a < T) { double q = 0; const int b = std::min(T, a == 0 ? 512 : a * 2); for (int p = a; p < b; ++p) q += kl[p]; printf("  positions %d to %d: mean KL %.2e\n", a, b - 1, q / (b - a)); } const bool in = n >= T * least && s / T <= most; printf("  %.2f %% the same, asked for %.2f %% and a mean KL of at most %.1e: %s\n", 100.0 * n / T, 100 * least, most, in ? "held" : "NOT HELD"); ok = ok && in; fflush(stdout); };
    for (size_t k = 0; k + 1 < cuts.size(); ++k) { e.reset(); r.piece(ids.data() + cuts[k], cuts[k + 1] - cuts[k], true, [&](int p, const float *h) { memcpy(&got[(size_t)(cuts[k] + p) * nV], h, (size_t)nV * 4); }); }
    printf("THE PARTS, each from nothing\n"); compare(wparts, 0.98, 0.0085);
    e.reset(); r.piece(ids.data(), T, true, [&](int p, const float *h) { memcpy(&got[(size_t)p * nV], h, (size_t)nV * 4); last.assign(h, h + nV); });
    printf("THE TEXT AS ONE\n"); compare(want, 0.97, 1.0);
    fflush(stdout);
    // 2: the same bits however the text is cut: the last logits, and everything a later token reads
    const auto kept = [&] { uint32_t c = 0; std::vector<uint8_t> h; const auto add = [&](const void *d, size_t n) { h.resize(n); CK(cudaMemcpy(h.data(), d, n, cudaMemcpyDeviceToHost)); c = crc32(h.data(), n, c); };
        for (const Block &B : e.blocks) { if (B.gdp) { add(B.S, (size_t)gH * gV * gK * 4); add(B.hist, (size_t)(gCONV - 1) * gC * 4); } else { add(B.K, (size_t)T * aHD * 4); add(B.V, (size_t)T * aHD * 4); add(B.IK, (size_t)T * iD * 4); } } return c; };
    const uint32_t k0 = kept();
    for (const int cut : {512, 1000, 2048}) { e.reset(); std::vector<float> l; for (int a = 0; a < T;) { int n = std::min(cut, T - a); if (T - a - n < 8) n = T - a; r.piece(ids.data() + a, n, false, [&](int, const float *h) { l.assign(h, h + nV); }); a += n; }
        const bool same = l == last && kept() == k0; printf("in pieces of %d: %s\n", cut, same ? "the same bits" : "OTHER BITS"); ok = ok && same; }
    fflush(stdout);
    // 3: time, the text over and over
    std::vector<int> lng(R); for (int i = 0; i < R; ++i) lng[i] = ids[i % T];
    for (const bool logits : {true, false}) { std::vector<double> t; for (int k = 0; k < 5; ++k) { e.reset(); CK(cudaDeviceSynchronize()); const double a = now(); r.piece(lng.data(), R, false, nullptr, logits); CK(cudaDeviceSynchronize()); if (k) t.push_back(now() - a); } std::sort(t.begin(), t.end()); const double m = (t[1] + t[2]) / 2;
      printf("%d positions %s: %.1f ms (%.1f to %.1f) = %.0f tokens/s; %.2f GB of experts came from the host\n", R, logits ? "and the last one's logits" : "without logits", 1e3 * m, 1e3 * t.front(), 1e3 * t.back(), R / m, r.feed.moved / 1e9); }
    { r.feed.clock = true; e.reset(); r.piece(lng.data(), R, false, nullptr); CK(cudaDeviceSynchronize()); r.feed.clock = false; (void)([](const std::vector<double> &w, double copies) { double s = 0; for (double v : w) s += v; printf("the card waited %.1f ms for experts", s); if (copies > 0) printf(", so %.1f %% of the copying was hidden", 100 * (1 - s / copies)); printf("; layer by layer:"); for (double v : w) printf(" %.1f", v); printf("\n"); return s; })(r.feed.waits(), 0); }
    fflush(stdout);
    // 4: the places again, and the tokens that follow
    e.reset(); r.piece(ids.data(), T, false, nullptr); t0 = now(); const std::vector<float> end(e.hlogits, e.hlogits + nV); r.close(); printf("closed in %.1f ms\n", 1e3 * (now() - t0)); memcpy(e.hlogits, end.data(), (size_t)nV * 4);
    const std::vector<int> then = follow(32); int eq = 0; while (eq < 32 && then[eq] == after[eq]) ++eq; printf("32 tokens after the text: the first %d are the token path's\n", eq);
    e.reset(); for (int p = 0; p < 64; ++p) e.step(ids[p], true); CK(cudaStreamSynchronize(e.sm)); const bool same = !memcmp(e.hlogits, &want[(size_t)63 * nV], (size_t)nV * 4); printf("the token path afterwards: %s\n", same ? "the same bits as before" : "OTHER BITS"); ok = ok && same;
    printf(ok ? "PASSED\n" : "FAILED\n"); return ok ? 0 : 1;
}
