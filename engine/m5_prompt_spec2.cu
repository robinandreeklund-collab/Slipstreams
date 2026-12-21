// The drafter's wide rows alone: the token path's own states (Engine::spec_read's loop, its hf rows kept) go into
// LongRead::mtp_keys, so the rows can differ from spec_read's only by the wide products and their FP8 coding, not by the
// trunk's long read. Beside it the trunk's state rounded to BF16 (what mtp_keys is given) against the state itself.
//   m5_prompt_spec2.exe <packed dir> <ids file> [T, 4100]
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
static std::vector<float> rows(const float *d, size_t n) { std::vector<float> h(n); CK(cudaMemcpy(h.data(), d, n * 4, cudaMemcpyDeviceToHost)); return h; }
static void against(const char *what, const std::vector<float> &a, const std::vector<float> &b, int cols) {
    size_t same = 0, n = a.size(); double num = 0, den = 0, worst = 0; size_t wr = 0; std::vector<double> rel;
    for (size_t r = 0; r < n / cols; ++r) {
        double rn = 0, rd = 0; for (int c = 0; c < cols; ++c) { const size_t i = r * cols + c; same += a[i] == b[i]; const double d = (double)a[i] - b[i]; rn += d * d; rd += (double)b[i] * b[i]; }
        num += rn; den += rd; const double q = rd > 0 ? sqrt(rn / rd) : 0; rel.push_back(q); if (q > worst) { worst = q; wr = r; }
    }
    std::vector<size_t> ord(rel.size()); for (size_t i = 0; i < ord.size(); ++i) ord[i] = i; std::sort(ord.begin(), ord.end(), [&](size_t x, size_t y) { return rel[x] > rel[y]; });
    std::string top; for (size_t k = 0; k < std::min<size_t>(12, ord.size()); ++k) { char t[48]; snprintf(t, sizeof t, " %zu:%.2f", ord[k], rel[ord[k]]); top += t; }
    size_t over = 0; for (double q : rel) over += q > 0.3; std::vector<double> srt = rel; std::sort(srt.begin(), srt.end());
    printf("  %-40s %6.2f %% the same bits; relative error %.2e over all, median row %.2e, 99th %.2e, worst %.2e (row %zu); rows over 0.3: %zu\n      the worst rows (position:error):%s\n", what, 100.0 * same / n, den > 0 ? sqrt(num / den) : 0.0, srt[srt.size() / 2], srt[srt.size() * 99 / 100], worst, wr, over, top.c_str());
}
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "m5_prompt_spec2 <packed dir> <ids file> [T]\n"); return 1; }
    std::vector<int> ids; { std::ifstream f(argv[2]); std::string s((std::istreambuf_iterator<char>(f)), {}); for (char *p = strtok(&s[0], ", \r\n\t"); p; p = strtok(nullptr, ", \r\n\t")) ids.push_back(atoi(p)); }
    const int T = argc > 3 ? atoi(argv[3]) : 4100; ids.resize(T); const int n = T - 1;
    static Engine e; e.lock_experts = e.map_experts = e.card_experts = e.side_on = e.side_pick = true; e.mtp_on = true;
    CK(cudaSetDeviceFlags(cudaDeviceMapHost)); e.load(argv[1], "", false); e.setup(8192);
    if (!e.mtp_loaded) die("the drafter is not loaded");
    LongRead lr(e); lr.mtp = true; if (!lr.prepare(2048)) die("the long read cannot be made"); if (lr.also.size() != 4) die("the drafter's matrices");
    // the token path, as spec_read, with every hf row kept
    std::vector<float> hf((size_t)T * nD); e.reset();
    for (size_t i = 0; i < ids.size();) {
        int P = e.batch_width(ids.size() - i); const bool last = i + std::max(P, 1) == ids.size();
        if (P) e.step_batch(ids.data() + i, P, false, last); else { e.step(ids[i], last); P = 1; }
        CK(cudaMemcpy(hf.data() + i * nD, e.hf, (size_t)P * nD * 4, cudaMemcpyDeviceToHost));
        for (int r = 0; r < P; ++r) if (i + r + 1 < ids.size()) e.mtp_step(e.hf + (size_t)r * nD, ids[i + r + 1], (int)(i + r), false, e.mout);
        i += P;
    }
    CK(cudaDeviceSynchronize());
    const auto tK = rows(e.mb.K, (size_t)n * aHD), tV = rows(e.mb.V, (size_t)n * aHD), tI = rows(e.mb.IK, (size_t)n * iD);
    // the same states, as BF16, into the wide drafter, in pieces of 2,048
    std::vector<uint16_t> hb(hf.size()); std::vector<float> hr(hf.size()); for (size_t i = 0; i < hf.size(); ++i) { hb[i] = (uint16_t)(fbits(hf[i]) >> 16); hr[i] = bitsf((uint32_t)hb[i] << 16); }
    uint16_t *drows; CK(cudaMalloc((void **)&drows, (size_t)2048 * nD * 2));
    int m = 0;
    for (int p0 = 0; p0 < T; p0 += 2048) {
        const int P = std::min(2048, T - p0); if (P < 8) { printf("  (the last %d positions are left to the token path's rows)\n", P); break; }
        if (!lr.open(P, T)) die("open refused"); lr.lots_for(P);
        for (int r = 0; r < P; ++r) memcpy(lr.hemb + (size_t)r * nD, e.emb + (size_t)ids[p0 + r] * nD, nD * 2);
        CK(cudaMemcpy(drows, hb.data() + (size_t)p0 * nD, (size_t)P * nD * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(e.dpos, &p0, 4, cudaMemcpyHostToDevice));
        lr.mtp_keys(drows, p0, P, p0 + P < T ? ids[p0 + P] : -1); CK(cudaStreamSynchronize(lr.sm)); lr.close(LongRead::ALL_FIRST);
        m += p0 + P < T ? P : P - 1;
    }
    CK(cudaDeviceSynchronize());
    const size_t mm = (size_t)m;
    const auto wK = rows(e.mb.K, mm * aHD), wV = rows(e.mb.V, mm * aHD), wI = rows(e.mb.IK, mm * iD);
    const auto cut = [](const std::vector<float> &v, size_t k) { return std::vector<float>(v.begin(), v.begin() + k); };
    printf("%d positions; the drafter's rows from the token path's own states, wide against spec_read's (%d rows):\n", T, m);
    against("the trunk's state rounded to BF16 (its input)", hr, hf, nD);
    against("the drafter's keys", wK, cut(tK, mm * aHD), aHD); against("the drafter's values", wV, cut(tV, mm * aHD), aHD); against("the drafter's indexer keys", wI, cut(tI, mm * iD), iD);
    // and the whole of (b), as m5_prompt_spec compared it, with the worst rows' positions: pieces of 2,048 here (m5_prompt_spec: one of 4,096)
    e.reset(); if (!lr.prompt_spec(ids, LongRead::ALL_FIRST)) die("prompt_spec refused"); CK(cudaDeviceSynchronize());
    const auto bK = rows(e.mb.K, (size_t)n * aHD), bI = rows(e.mb.IK, (size_t)n * iD);
    printf("%d positions read by prompt_spec in pieces of 2,048 (the last %d a position at a time), against spec_read's:\n", T, T - LongRead::whole(T));
    against("the drafter's keys", bK, tK, aHD); against("the drafter's indexer keys", bI, tI, iD);
    return 0;
}
