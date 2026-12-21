// The long read against the token path, "exact without rounding, measured with": the share of the same first choice at every
// position, and the KL divergence (token path || read) at every EVERY-th position and the last, for a short text whole and a
// long text's first 16K, 32K and 64K; the read three ways: as it is (VB 16, tanhf), another order of addition (VB 32: the
// noise floor), and the token path's tanh in double (M5_TANHSW). The 16K and 32K reads are compared against the long text's
// token path up to there (a position's logits on the token path read nothing after it).
//   m5_prompt_like.exe <packed dir> <short ids> <long ids> [every, 16]
// Build as m5_prompt_pass.cu, with -DM5_TANHSW.
#define M5_NO_MAIN
#include <cuda_fp8.h>
#include <functional>
#include <atomic>
#include <set>
#include <map>
#include <thread>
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
#ifndef M5_TANHSW
#error build with -DM5_TANHSW
#endif
static std::vector<int> read_ids(const char *f) { std::vector<int> v; std::ifstream s(f); std::string t((std::istreambuf_iterator<char>(s)), {}); for (char *p = strtok(&t[0], ", \r\n\t"); p; p = strtok(nullptr, ", \r\n\t")) v.push_back(atoi(p)); return v; }
int main(int argc, char **argv) {
    using namespace m5;
    if (argc < 4) { fprintf(stderr, "m5_prompt_like <packed dir> <short ids> <long ids> [every]\n"); return 1; }
    const std::vector<int> sh = read_ids(argv[2]), lg = read_ids(argv[3]); const int EV = argc > 4 ? atoi(argv[4]) : 16;
    const int N = std::max(sh.size(), lg.size());
    static Engine e; e.lock_experts = e.map_experts = e.card_experts = e.side_on = e.side_pick = true; CK(cudaSetDeviceFlags(cudaDeviceMapHost)); e.load(argv[1], "", false); e.setup(N + 64);
    const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    const auto top = [](const float *h) { int b = 0; for (int i = 1; i < nV; ++i) if (h[i] > h[b]) b = i; return b; };
    e.places_side(false); for (int x = 0; x < mE; ++x) for (const Block &B : e.blocks) if (B.ffn == 2 && x < e.ecap) (void)e.expert_place(B.layer, x);
    // a text's record: the first choice at every position, the logits at the kept ones (every EV-th, counted from EV - 1, and the last)
    struct Rec { std::vector<int> pick; std::vector<int> at; std::vector<float> lo; };
    const auto kept = [&](int T) { std::vector<int> a; for (int p = EV - 1; p < T; p += EV) a.push_back(p); if (a.empty() || a.back() != T - 1) a.push_back(T - 1); return a; };
    const auto tokens = [&](const std::vector<int> &ids, std::vector<int> ends) { std::vector<Rec> out(ends.size()); const int T = (int)ids.size(); const double a = now(); e.reset();
        std::vector<int> pick(T); std::vector<std::vector<float>> keep(T > 0 ? 0 : 0); std::map<int, std::vector<float>> lo;
        std::set<int> want; for (int x : ends) for (int p : kept(x)) want.insert(p);
        for (int p = 0; p < T; ++p) { e.step(ids[p], true); CK(cudaStreamSynchronize(e.sm)); pick[p] = top(e.hlogits); if (want.count(p)) lo[p].assign(e.hlogits, e.hlogits + nV);
            if ((p + 1) % 8192 == 0) { printf("  token path %d of %d, %.0f s\n", p + 1, T, now() - a); fflush(stdout); } }
        for (size_t k = 0; k < ends.size(); ++k) { Rec &r = out[k]; r.pick.assign(pick.begin(), pick.begin() + ends[k]); r.at = kept(ends[k]); r.lo.resize(r.at.size() * (size_t)nV); for (size_t i = 0; i < r.at.size(); ++i) memcpy(&r.lo[i * nV], lo[r.at[i]].data(), (size_t)nV * 4); }
        printf("token path: %d positions in %.1f s = %.1f steps a second\n", T, now() - a, T / (now() - a)); fflush(stdout); return out; };
    const std::vector<int> ends = {16384, 32768, 65536}; std::vector<int> lends; for (int x : ends) if (x <= (int)lg.size()) lends.push_back(x);
    const Rec tshort = tokens(sh, {(int)sh.size()})[0]; const std::vector<Rec> tlong = tokens(lg, lends);
    LongRead r(e); if (!r.prepare(N)) die("the long read cannot be prepared"); if (!r.open(N, N)) die("the long read cannot be opened");
    const auto soft = [](const float *h, std::vector<double> &o) { double m = h[0]; for (int i = 1; i < nV; ++i) m = std::max(m, (double)h[i]); double s = 0; for (int i = 0; i < nV; ++i) s += exp(h[i] - m); s = log(s) + m; for (int i = 0; i < nV; ++i) o[i] = h[i] - s; };
    // KL (a || b) at each kept position, a and b [n][nV]
    const auto kls = [&](const float *A, const float *B, size_t n) { std::vector<double> kl(n); std::atomic<size_t> next{0}; std::vector<std::thread> th;
        for (int k = 0; k < 12; ++k) th.emplace_back([&] { std::vector<double> a(nV), b(nV); for (size_t p; (p = next.fetch_add(1)) < n;) { soft(A + p * nV, a); soft(B + p * nV, b); double d = 0; for (int i = 0; i < nV; ++i) d += exp(a[i]) * (a[i] - b[i]); kl[p] = d; } });
        for (auto &t : th) t.join(); return kl; };
    const auto stats = [](std::vector<double> kl) { double s = 0; for (double v : kl) s += v; std::sort(kl.begin(), kl.end()); const size_t n = kl.size(); char b[200]; snprintf(b, sizeof b, "KL mean %.2e, median %.2e, p99 %.2e, max %.2e (n %zu)", s / n, kl[n / 2], kl[std::min(n - 1, n * 99 / 100)], kl.back(), n); return std::string(b); };
    const auto readit = [&](const std::vector<int> &ids, int T, const Rec &want) { Rec g; g.pick.resize(T); g.at = want.at; g.lo.resize(g.at.size() * (size_t)nV); size_t k = 0; e.reset();
        r.piece(ids.data(), T, true, [&](int p, const float *h) { g.pick[p] = top(h); if (k < g.at.size() && g.at[k] == p) { memcpy(&g.lo[k * nV], h, (size_t)nV * 4); ++k; } }); CK(cudaDeviceSynchronize()); return g; };
    struct Way { const char *name; int vb; int td; };
    const Way ways[3] = {{"as it is (VB 16, tanhf)", 16, 0}, {"VB 32 (another order of addition)", 32, 0}, {"tanh in double", 16, 1}};
    struct Job { const char *name; const std::vector<int> *ids; int T; const Rec *want; };
    std::vector<Job> jobs = {{"short text", &sh, (int)sh.size(), &tshort}}; for (size_t i = 0; i < lends.size(); ++i) jobs.push_back({"long text", &lg, lends[i], &tlong[i]});
    for (const Job &j : jobs) {
        printf("== %s, %d positions\n", j.name, j.T); Rec base;
        for (int w = 0; w < 3; ++w) {
            r.gdpvb = ways[w].vb; { int td = ways[w].td; CK(cudaMemcpyToSymbol(m5_tanhd, &td, sizeof td)); }
            const Rec g = readit(*j.ids, j.T, *j.want); int same = 0; for (int p = 0; p < j.T; ++p) same += g.pick[p] == j.want->pick[p];
            const std::vector<double> kl = kls(j.want->lo.data(), g.lo.data(), g.at.size());
            printf("  %-36s against the token path: the same first choice at %d of %d (%.3f %%); %s\n", ways[w].name, same, j.T, 100.0 * same / j.T, stats(kl).c_str());
            if (j.T == 65536) for (const int a : {0, 16384, 32768}) { const int b = a == 0 ? 16384 : a * 2; std::vector<double> q; int s2 = 0; for (size_t i = 0; i < g.at.size(); ++i) if (g.at[i] >= a && g.at[i] < b) q.push_back(kl[i]); for (int p = a; p < b; ++p) s2 += g.pick[p] == j.want->pick[p];
                printf("      positions %d to %d: the same first choice %.3f %%; %s\n", a, b - 1, 100.0 * s2 / (b - a), stats(q).c_str()); }
            if (w == 0) base = g; else { int s3 = 0; for (int p = 0; p < j.T; ++p) s3 += g.pick[p] == base.pick[p]; printf("  %-36s against the read as it is: the same first choice %.3f %%; %s\n", ways[w].name, 100.0 * s3 / j.T, stats(kls(base.lo.data(), g.lo.data(), g.at.size())).c_str()); }
            fflush(stdout);
        }
    }
    { int td = 0; CK(cudaMemcpyToSymbol(m5_tanhd, &td, sizeof td)); } r.gdpvb = 16; r.close(); printf("done\n"); return 0;
}
