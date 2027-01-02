// The drafter's prompt in wide form (LongRead::prompt_spec) against the token path's (Engine::spec_read): the drafter's key,
// value and indexer-key rows of every position but the last, and the state it starts from; beside them the same rows of the
// trunk's first sparse block, the floor (the long read's sums run in another order than the token path's). Then the time of
// prompt() and prompt_spec() at 16,384 and 65,536 positions.
//   m5_prompt_spec.exe <packed dir> <ids file> [T, 4100]
// Build as m5_prompt_pass.cu.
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
using namespace m5;
static std::vector<float> rows(const float *d, int n, int cols) { std::vector<float> h((size_t)n * cols); CK(cudaMemcpy(h.data(), d, h.size() * 4, cudaMemcpyDeviceToHost)); return h; }
static void against(const char *what, const std::vector<float> &a, const std::vector<float> &b, int cols) {
    size_t same = 0, n = a.size(); double num = 0, den = 0, worst = 0;
    for (size_t r = 0; r < n / cols; ++r) {
        double rn = 0, rd = 0; for (int c = 0; c < cols; ++c) { const size_t i = r * cols + c; same += a[i] == b[i]; const double d = (double)a[i] - b[i]; rn += d * d; rd += (double)b[i] * b[i]; }
        num += rn; den += rd; if (rd > 0) worst = std::max(worst, sqrt(rn / rd));
    }
    printf("  %-34s %.2f %% of values the same bits; relative error %.2e over all, worst row %.2e\n", what, 100.0 * same / n, den > 0 ? sqrt(num / den) : 0.0, worst);
}
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "m5_prompt_spec <packed dir> <ids file> [T]\n"); return 1; }
    std::vector<int> all; { std::ifstream f(argv[2]); std::string s((std::istreambuf_iterator<char>(f)), {}); for (char *p = strtok(&s[0], ", \r\n\t"); p; p = strtok(nullptr, ", \r\n\t")) all.push_back(atoi(p)); }
    const int T = argc > 3 ? atoi(argv[3]) : 4100; if ((int)all.size() < 65536) die("the ids file has %zu, 65,536 wanted", all.size());
    static Engine e; e.lock_experts = e.map_experts = e.card_experts = e.side_on = e.side_pick = true; e.mtp_on = true;
    CK(cudaSetDeviceFlags(cudaDeviceMapHost)); e.load(argv[1], "", false); e.setup(65536 + bVR + 2);
    if (!e.mtp_loaded) die("the drafter is not loaded");
    printf("the drafter: keys %s, indexer keys %s, indexer %s; mlin %s, ik %s\n", e.mtp_fp8_kv ? "FP8" : "floats", e.mtp_fp8_idx ? "FP8" : "floats", e.mb.index == 1 ? "its own" : "none",
           e.mlin.kind == W_E4M3 ? "E4M3" : "other", e.mb.ik.kind == W_BF16 ? "BF16" : "other");
    LongRead lr(e); lr.mtp = true; if (!lr.prepare(32768)) die("the long read cannot be made");
    if (lr.also.size() != 4) die("the drafter's matrices: %zu of 4 in forms the long read has", lr.also.size());
    lr.warm();
    const Block *S = nullptr; for (const Block &B : e.blocks) if (B.index == 1) { S = &B; break; }
    const std::vector<int> ids(all.begin(), all.begin() + T); const int n = T - 1;
    e.reset(); if (!lr.prompt_spec(ids, LongRead::ALL_FIRST)) die("prompt_spec refused"); CK(cudaDeviceSynchronize());
    const auto wK = rows(e.mb.K, n, aHD), wV = rows(e.mb.V, n, aHD), wI = rows(e.mb.IK, n, iD), wS = rows(e.mstate, 1, nD), wT = rows(S->K, T, aHD);
    e.reset(); e.spec_read(ids); CK(cudaDeviceSynchronize());
    const auto tK = rows(e.mb.K, n, aHD), tV = rows(e.mb.V, n, aHD), tI = rows(e.mb.IK, n, iD), tS = rows(e.mstate, 1, nD), tT = rows(S->K, T, aHD);
    printf("%d positions (%d in whole groups, the rest a position at a time), wide against the token path:\n", T, LongRead::whole(T));
    against("the trunk's first sparse keys (floor)", wT, tT, aHD);
    against("the drafter's keys", wK, tK, aHD); against("the drafter's values", wV, tV, aHD); against("the drafter's indexer keys", wI, tI, iD); against("the drafter's starting state", wS, tS, nD);
    { std::vector<float> a(wK.end() - aHD, wK.end()), b(tK.end() - aHD, tK.end()); against("  its last key row (the tail's)", a, b, aHD); }
    const auto now = [] { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    for (const int N : {16384, 65536}) {
        const std::vector<int> v(all.begin(), all.begin() + N); double tp[2] = {1e9, 1e9};
        for (int k = 0; k < 3; ++k) for (int w = 0; w < 2; ++w) {
            e.reset(); CK(cudaDeviceSynchronize()); const double a = now();
            if (w ? !lr.prompt_spec(v, LongRead::ALL_FIRST) : !lr.prompt(v, LongRead::ALL_FIRST)) die("a read refused"); CK(cudaDeviceSynchronize()); tp[w] = std::min(tp[w], now() - a);
        }
        printf("%d positions: the long read %.1f ms, with the drafter's rows %.1f ms (+%.2f %%) (best of 3, places given back inside)\n", N, 1e3 * tp[0], 1e3 * tp[1], 100.0 * (tp[1] / tp[0] - 1));
        fflush(stdout);
    }
    return 0;
}
