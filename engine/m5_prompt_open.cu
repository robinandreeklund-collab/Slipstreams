// What a whole request costs: the long read with its opening and closing (m5_prompt_pass.cuh), beside the token path, from
// 512 positions up, and the first 64 tokens of the reply after each of the three ways to close. Every run starts with the
// same experts on the card. The replies, 160 tokens, must be the same in all three ways, and the last logits the same bits.
//   m5_prompt_open.exe <packed dir> <file of ids> [longest, 32768]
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
struct Places { std::vector<int> l, x; std::vector<long long> used; long long clock; };
Places places_of(Engine &e) { e.places_side(false); return {e.eowner_l, e.eowner_e, e.eused, e.eclock}; }
void places_as(Engine &e, const Places &p) {                // the same experts in the same places again
    e.places_side(false); CK(cudaDeviceSynchronize()); std::vector<void *> to; std::vector<const void *> from;
    for (int i = 0; i < e.etot; ++i) if (e.eowner_l[i] >= 0) e.eplace[e.eowner_l[i]][e.eowner_e[i]] = -1;
    for (int i = 0; i < e.etot; ++i) { if (p.l[i] >= 0) { e.eplace[p.l[i]][p.x[i]] = i; if (e.eowner_l[i] != p.l[i] || e.eowner_e[i] != p.x[i]) { to.push_back(e.eslot(i)); from.push_back(e.elock[p.l[i]] + (size_t)p.x[i] * eBYTES); } } e.eowner_l[i] = p.l[i]; e.eowner_e[i] = p.x[i]; e.eused[i] = p.used[i]; }
    e.eclock = p.clock; fetch_all(to, from, e.sm); CK(cudaDeviceSynchronize());
}
}
int main(int argc, char **argv) {
    using namespace m5;
    if (argc < 3) { fprintf(stderr, "m5_prompt_open <packed dir> <file of ids> [longest]\n"); return 1; }
    std::vector<int> ids; { std::ifstream f(argv[2]); std::string s((std::istreambuf_iterator<char>(f)), {}); for (char *p = strtok(&s[0], ", \r\n\t"); p; p = strtok(nullptr, ", \r\n\t")) ids.push_back(atoi(p)); }
    const int T = (int)ids.size(), R = argc > 3 ? atoi(argv[3]) : 32768, R0 = std::min(R, 16384), N = 64, M = 160, LONG = getenv("M5_LONG") ? atoi(getenv("M5_LONG")) : 0; const char *just = getenv("M5_JUST"); const auto want = [&](const char *w) { return !just || strstr(just, w); }; // the card's memory before the engine's, for a test: M5_PREFREE=<MB> taken and given back, M5_PREKEEP=<MB> taken and kept
    if (getenv("M5_PREFREE")) { void *p; CK(cudaMalloc(&p, (size_t)atoll(getenv("M5_PREFREE")) << 20)); CK(cudaMemset(p, 1, (size_t)atoll(getenv("M5_PREFREE")) << 20)); CK(cudaDeviceSynchronize()); CK(cudaFree(p)); }
    if (getenv("M5_PREKEEP")) { void *p; CK(cudaMalloc(&p, (size_t)atoll(getenv("M5_PREKEEP")) << 20)); CK(cudaMemset(p, 1, (size_t)atoll(getenv("M5_PREKEEP")) << 20)); CK(cudaDeviceSynchronize()); }
    static Engine e; e.lock_experts = e.map_experts = e.card_experts = e.side_on = e.side_pick = true; CK(cudaSetDeviceFlags(cudaDeviceMapHost)); e.load(argv[1], "", false); e.setup(std::max({T, R, LONG}) + M + 64);
    const auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; const auto mid = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }; bool ok = true;
    const auto top = [&] { int b = 0; for (int i = 1; i < nV; ++i) if (e.hlogits[i] > e.hlogits[b]) b = i; return b; };
    LongRead r(e); const double p0 = now(); if (!r.prepare(R)) die("the long read cannot be prepared"); const double p1 = now(); r.warm(); const double p2 = now(); size_t fr, all; CK(cudaMemGetInfo(&fr, &all));
    printf("prepared once in %.1f ms, warmed in %.1f ms: %.1f MB of the card's memory stay taken, none of them a place's (%.2f GB are still free)\n", p1 - p0, p2 - p1, r.fixed / 1e6, fr / 1e9); fflush(stdout);
    // the experts' use from a short text, then the rest of the places filled: what a server that has answered something has
    { std::vector<int> a(ids.begin(), ids.begin() + std::min(T, 512)); e.forward(a, "", false); e.places_side(false); for (int x = 0; x < mE; ++x) for (const Block &B : e.blocks) if (B.ffn == 2 && e.eplace[B.layer][x] < 0) { int free = 0; for (int i = 0; i < e.etot && !free; ++i) free = e.eowner_l[i] < 0; if (free) (void)e.expert_place(B.layer, x); } CK(cudaDeviceSynchronize()); }
    const Places start = places_of(e); r.warm(); { const Places b = places_of(e); const bool same = b.l == start.l && b.x == start.x && b.used == start.used && b.clock == start.clock; printf("a short read of nothing leaves the places, their use and the clock %s\n", same ? "as they were" : "CHANGED"); ok = ok && same; }
    if (want("lend")) for (const int n : {1024, 8192, 16384, 24576, 32768}) if (n <= R) { if (!r.open(n, n)) die("the long read cannot be opened"); printf("%6d positions a piece: %d of %d places lent, the widest layer brings %d experts\n", n, r.loan.n, e.etot + r.loan.n, r.feed.room); r.close(); }
    const char *const names[3] = {"all fetched first", "fetched behind", "fetched as needed"};
    struct One { double open, read, close, first, tokens; std::vector<int> reply; std::vector<float> end; };
    const auto one = [&](const std::vector<int> &t, int way) { One o; places_as(e, start); e.reset(); CK(cudaDeviceSynchronize()); const double a = now(); double b = a, c = a, d = a;
        if (way < 0) e.forward(t, "", false);
        else { const int n = LongRead::whole((int)t.size()); if (!r.open(n, n)) die("the long read cannot be opened"); b = now(); r.piece(t.data(), n, false, nullptr); c = now(); r.close(way); d = now(); if ((int)t.size() > n) e.forward(std::vector<int>(t.begin() + n, t.end()), "", false); }
        o.reply.push_back(top()); const double f = now(); double g = f; while ((int)o.reply.size() < M) { if ((int)o.reply.size() == N) g = now(); if (way == LongRead::BEHIND) r.refill.step(e); e.forward({o.reply.back()}, "", false); o.reply.push_back(top()); }
        r.refill.stop(e); o.open = b - a; o.read = c - b; o.close = d - c; o.first = f - a; o.tokens = g - f; o.end.assign(e.hlogits, e.hlogits + nV); return o; };
    const auto line = [&](const std::vector<int> &t, int rounds, bool all3) {
        std::vector<One> first; double back = 0; const bool beside = t.size() <= 4096; if (!beside) printf("%6zu positions\n", t.size()); else { std::vector<double> f; for (int k = 0; k < (t.size() > 4096 ? 1 : 3); ++k) { const One o = one(t, -1); f.push_back(o.first); if (!k) first.push_back(o); } back = mid(f);
        printf("%6zu positions: the token path %9.1f ms to the first token, then %6.1f ms for %d\n", t.size(), back, first[0].tokens, N - 1); }
        (void)one(t, 0); std::vector<std::vector<One>> w(3); for (int k = 0; k < rounds; ++k) for (int way = 0; way < 3; ++way) if (all3 || !way) w[way].push_back(one(t, way));   // the ways by turns; one round before is not counted
        for (int way = 0; way < 3; ++way) { if (w[way].empty()) continue; const auto m = [&](double One::*x) { std::vector<double> v; for (const One &o : w[way]) v.push_back(o.*x); return mid(v); };
            bool same = true; for (const One &o : w[way]) same = same && o.reply == w[0][0].reply && o.end == w[0][0].end; ok = ok && same; int eq = 0; while (beside && eq < M && w[way][0].reply[eq] == first[0].reply[eq]) ++eq;
            printf("       %-18s open %5.2f, read %7.1f, close %5.1f: %7.1f ms to the first token = %6.0f tokens/s (%.1f times the token path's); then %6.1f ms for %d = %5.1f tokens/s, token %d after %.1f ms; %s; the first %d are the token path's\n", names[way], m(&One::open), m(&One::read), m(&One::close), m(&One::first), t.size() * 1e3 / m(&One::first), back / m(&One::first), m(&One::tokens), N - 1, (N - 1) * 1e3 / m(&One::tokens), N, m(&One::first) + m(&One::tokens), same ? "the same reply and logits" : "ANOTHER REPLY", eq); }
        fflush(stdout);
    };
    const auto text = [&](int n) { std::vector<int> t(n); for (int i = 0; i < n; ++i) t[i] = ids[i % T]; return t; };   // past the text's end it begins again
    if (want("first")) { const One c = one(text(R0), 0); if (getenv("M5_DUMP")) { FILE *f = fopen(getenv("M5_DUMP"), "wb"); fwrite(c.end.data(), 4, c.end.size(), f); fwrite(c.reply.data(), 4, c.reply.size(), f); fclose(f); } printf("the first long read of this process, %d positions: open %.2f, read %.1f, close %.1f: %.1f ms to the first token = %.0f tokens/s\n", R0, c.open, c.read, c.close, c.first, R0 * 1e3 / c.first); fflush(stdout); }
    if (want("lines")) for (const int n : {256, 320, 384, 512, 2048}) line(text(n), 3, n == 2048);
    if (want("lines")) for (const int n : {8192, 16384, 16472, 24576, 32768}) if (n <= R) line(text(n), 3, n == 16384);
    // one piece, two and three of the same text by prompt(): the same last logits and the same reply, and what a piece costs
    if (want("pieces")) for (const int wide : {R, R / 2, (R + 2) / 3 / bR * bR + bR}) {
        static std::vector<float> end; static std::vector<int> said; const int was = r.widest; r.widest = wide; std::vector<double> t; bool same = true; const std::vector<int> x = text(R);
        for (int k = 0; k < 3; ++k) { places_as(e, start); e.reset(); CK(cudaDeviceSynchronize()); const double a = now(); if (!r.prompt(x, LongRead::ALL_FIRST)) die("the long read cannot be opened"); t.push_back(now() - a); std::vector<float> l(e.hlogits, e.hlogits + nV); std::vector<int> o{top()}; while ((int)o.size() < M) { e.forward({o.back()}, "", false); o.push_back(top()); } if (end.empty()) { end = l; said = o; } same = same && l == end && o == said; }
        r.widest = was; ok = ok && same; printf("%d positions in %d pieces: %.1f ms to the first token = %.0f tokens/s; %s\n", R, (R + wide - 1) / wide, mid(t), R * 1e3 / mid(t), same ? "the same logits and reply" : "ANOTHER REPLY"); fflush(stdout);
    }
    if (want("parts")) {   // where the widest piece's time goes, with the sum the parts had by themselves (ms; 0: not measured by itself)
        const double alone[LongRead::S_N] = {0, 48.7, 8.60 * 32, 49.3, 189, 5.0, 0.75 * 32, 0, 0, 0, 53.4, 0, 0, 7.4, 0, 0, 0, 9.0}; const std::vector<int> t = text(R0); std::vector<std::vector<double>> v; std::vector<double> whole, host;
        for (int k = 0; k < 4; ++k) { places_as(e, start); e.reset(); if (!r.open(LongRead::whole(R0), R0)) die("the long read cannot be opened"); r.stamps = true; const double a = now(); r.piece(t.data(), LongRead::whole(R0), false, nullptr); CK(cudaDeviceSynchronize()); whole.push_back(now() - a); host.push_back(r.host_ms); r.stamps = false; v.push_back(r.parts()); r.close(); }
        double sum = 0; printf("where %d positions' time goes, the median of four, with a mark on the card after every part (%.1f ms in all; %.1f of it the host gathers the embedding and the card has nothing to do):\n", R0, mid(whole), mid(host));
        for (int k = 0; k < LongRead::S_N; ++k) { std::vector<double> x; for (const auto &w : v) x.push_back(w[k]); const double m = mid(x); sum += m; printf("  %-24s %7.1f", LongRead::part_name(k), m); if (alone[k] > 0) printf("   by itself %6.1f, so %+6.1f", alone[k], m - alone[k]); printf("\n"); }
        printf("  %-24s %7.1f\n", "the sum", sum); fflush(stdout);
    }
    if (want("state")) {   // the GDP state's kernel by itself: the last block's last stretch, as often as a piece of R0 runs it
        places_as(e, start); e.reset(); if (!r.open(LongRead::whole(R0), R0)) die("the long read cannot be opened"); const std::vector<int> t = text(R0); r.piece(t.data(), LongRead::whole(R0), false, nullptr); CK(cudaDeviceSynchronize());   // its buffers are lent memory: timed before close()
        Block *last = nullptr; int gd = 0; for (Block &B : e.blocks) if (B.gdp) { last = &B; ++gd; } const int dv = getenv("M5_STATEDIV") ? std::max(1, atoi(getenv("M5_STATEDIV"))) : 1, n = std::min(r.Q, R0) / dv, times = gd * ((R0 + r.Q - 1) / r.Q) * dv; std::vector<double> v;   // M5_STATEDIV: the same work in launches of 1 / dv the length
        for (int k = 0; k < 5; ++k) { cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); CK(cudaEventRecord(a, r.sm)); for (int i = 0; i < times; ++i) (getenv("M5_GDPFEED") ? gdp_prompt<16, 1> : getenv("M5_GDPVB") && atoi(getenv("M5_GDPVB")) == 8 ? gdp_prompt<8, 0> : getenv("M5_GDPVB") && atoi(getenv("M5_GDPVB")) == 4 ? gdp_prompt<4, 0> : gdp_prompt<16, 0>)(last->S, r.cv, r.dec, r.bet, last->alog, last->dtb, r.co, r.go, e.oscale, 1, n, r.sm); CK(cudaEventRecord(b, r.sm)); CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms, a, b)); v.push_back(ms); CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b)); } r.close();
        printf("the GDP state's kernel by itself: %d launches of %d positions, %.1f ms (the median of five; %.1f to %.1f)\n", times, n, mid(v), *std::min_element(v.begin(), v.end()), *std::max_element(v.begin(), v.end())); e.reset(); fflush(stdout);
    }
    if (LONG) {   // M5_LONG positions in pieces of R, everything fetched first: ms a piece and a part, and the same bits as pieces of R / 2
        const int n = LongRead::whole(LONG); std::vector<int> x(LONG); for (int i = 0; i < LONG; ++i) x[i] = ids[i % T];
        const auto run = [&](int wide, std::vector<std::vector<double>> *pp, std::vector<double> *each, std::vector<int> &said, std::vector<float> &end) {
            places_as(e, start); e.reset(); CK(cudaDeviceSynchronize()); const double a = now(); if (!r.open(std::min(wide, n), n)) die("the long read cannot be opened"); const int lent = r.loan.n;
            for (int s = 0; s < n; s += wide) { const int k = std::min(wide, n - s); const double b = now(); r.stamps = pp != nullptr; r.piece(x.data() + s, k, false, nullptr, s + k == n); CK(cudaDeviceSynchronize()); if (each) each->push_back(now() - b); if (pp) { r.stamps = false; pp->push_back(r.parts()); } }
            r.close(LongRead::ALL_FIRST); if (LONG > n) e.forward(std::vector<int>(x.begin() + n, x.end()), "", false); const double t = now() - a;
            end.assign(e.hlogits, e.hlogits + nV); said.assign(1, top()); while ((int)said.size() < M) { e.forward({said.back()}, "", false); said.push_back(top()); } return std::make_pair(t, lent); };
        std::vector<int> s1, s2; std::vector<float> e1, e2; std::vector<double> t; (void)run(R, nullptr, nullptr, s1, e1); int lent = 0; std::vector<double> each;
        for (int k = 0; k < 3; ++k) { each.clear(); const auto o = run(R, nullptr, &each, s1, e1); t.push_back(o.first); lent = o.second; }
        printf("%d positions in pieces of %d, all fetched first: %.1f ms to the first token = %.0f tokens/s (of three; the last pieces %.1f and %.1f ms); %d places lent\n", LONG, R, mid(t), LONG * 1e3 / mid(t), each.front(), each.back(), lent);
        if (getenv("M5_DUMP")) { FILE *f = fopen(getenv("M5_DUMP"), "wb"); fwrite(e1.data(), 4, e1.size(), f); fwrite(s1.data(), 4, s1.size(), f); fclose(f); }
        std::vector<std::vector<double>> pp; (void)run(R, &pp, nullptr, s2, e2); const bool same1 = s2 == s1 && e2 == e1;
        printf("where the time goes, piece by piece (ms; one run with a mark after every part):\n"); for (int k = 0; k < LongRead::S_N; ++k) { printf("  %-24s", LongRead::part_name(k)); for (const auto &w : pp) printf(" %8.1f", w[k]); printf("\n"); }
        std::vector<int> s3; std::vector<float> e3; const auto o = run(R / 2, nullptr, nullptr, s3, e3); const bool same2 = s3 == s1 && e3 == e1; int eq = 0; while (eq < M && s3[eq] == s1[eq]) ++eq;
        printf("in pieces of %d: %.1f ms = %.0f tokens/s; %s, the first %d of %d tokens the same; with marks: %s\n", R / 2, o.first, LONG * 1e3 / o.first, same2 ? "the same logits and reply" : "OTHER LOGITS", eq, M, same1 ? "the same" : "OTHER");
        ok = ok && same1 && same2; fflush(stdout);
    }
    places_as(e, start); r.destroy(); e.reset(); const std::vector<int> a(ids.begin(), ids.begin() + 64); e.forward(a, "", false); const std::vector<float> h(e.hlogits, e.hlogits + nV); e.reset(); e.forward(a, "", false); const bool same = !memcmp(h.data(), e.hlogits, (size_t)nV * 4);
    long long bad = 0, full = 0; std::vector<uint8_t> bk(eBYTES); e.places_side(false); CK(cudaDeviceSynchronize()); for (int i = 0; i < e.etot; ++i) if (e.eowner_l[i] >= 0) { ++full; CK(cudaMemcpy(bk.data(), e.eslot(i), eBYTES, cudaMemcpyDeviceToHost)); bad += e.eplace[e.eowner_l[i]][e.eowner_e[i]] != i || memcmp(bk.data(), e.elock[e.eowner_l[i]] + (size_t)e.eowner_e[i] * eBYTES, eBYTES) != 0; }
    printf("%lld of %lld places with other bytes than the table says; the token path gives %s\n", bad, full, same ? "the same bits twice" : "OTHER BITS"); ok = ok && !bad && same;
    printf(ok ? "PASSED\n" : "FAILED\n"); return ok ? 0 : 1;
}
