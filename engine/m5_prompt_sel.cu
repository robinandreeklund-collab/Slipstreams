// The indexer's choice of a wide piece, k_iselect2 against k_iselect and against a stable sort on the host: the same ids in
// the same order in nine kinds of rows (ties at the line, -0 and 0, all equal, rows not a multiple of 4, ...), then the time
// of both for a step of 256 positions at 16,384, 32,768 and 65,536 keys.
//   m5_prompt_sel.exe
// Build as m5_prompt_prod.cu.
#define M5_NO_MAIN
#include <cuda_fp8.h>
#include <functional>
#include <algorithm>
#include <random>
#include "m5.cu"
namespace m5 {
#include "m5_prompt_prod.cuh"
#include "m5_prompt_attn.cuh"
}
int main() {
    using namespace m5; bool ok = true; std::mt19937_64 g(20261220);
    const int R = 64; const int lens[] = {2049, 2051, 3000, 4097, 9999, 16384, 32771, 65536};
    for (int kind = 0; kind < 9; ++kind) {
        // one launch of R positions; position j sees n = pos0 + j + 1 keys, pos0 so that the rows span the lengths of this kind
        const int top = lens[kind % 8], pos0 = top - R, stride = (top + 31) / 32 * 32; std::vector<float> s((size_t)R * stride);
        for (int j = 0; j < R; ++j) for (int i = 0; i < stride; ++i) {
            float &v = s[(size_t)j * stride + i]; std::uniform_real_distribution<float> u(-4, 4); v = u(g);
            if (kind == 1) v = std::round(v * 4) / 4;                       // many ties everywhere
            if (kind == 2) v = (i % 7 == 0) ? 1.5f : std::round(v * 64) / 64; // a big tie near the line
            if (kind == 3) v = (i & 1) ? -0.0f : 0.0f;                       // only zeros of both signs
            if (kind == 4) v = 2.0f;                                           // all equal
            if (kind == 5) v = -std::fabs(v);                                   // all negative
            if (kind == 6) v = (i % 3 == 0) ? -0.0f : (i % 3 == 1 ? 0.0f : v); // zeros of both signs among others
            if (kind == 7) v = std::ldexp(1.0f, (int)(u(g) * 2));              // few distinct values, a few bins
            if (kind == 8 && i > pos0 + j) v = 1e30f;                           // past the row's end: large, never chosen
        }
        float *ds; int *a, *b; CK(cudaMalloc(&ds, s.size() * 4)); CK(cudaMalloc(&a, (size_t)R * aTOPK * 4)); CK(cudaMalloc(&b, (size_t)R * aTOPK * 4));
        CK(cudaMemcpy(ds, s.data(), s.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemset(a, 0xFF, (size_t)R * aTOPK * 4)); CK(cudaMemset(b, 0xFF, (size_t)R * aTOPK * 4));
        k_iselect<<<R, 256>>>(ds, pos0, stride, a); k_iselect2<<<R, 256>>>(ds, pos0, stride, b); CK(cudaDeviceSynchronize());
        int *c3; CK(cudaMalloc(&c3, (size_t)R * aTOPK * 4)); CK(cudaMemset(c3, 0xFF, (size_t)R * aTOPK * 4)); k_iselect3<<<R, 256>>>(ds, pos0, stride, c3); CK(cudaDeviceSynchronize()); std::vector<int> h3((size_t)R * aTOPK); CK(cudaMemcpy(h3.data(), c3, h3.size() * 4, cudaMemcpyDeviceToHost));
        std::vector<int> ha((size_t)R * aTOPK), hb(ha.size()); CK(cudaMemcpy(ha.data(), a, ha.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hb.data(), b, hb.size() * 4, cudaMemcpyDeviceToHost));
        bool sameT = true; for (int th : {512, 1024}) { CK(cudaMemset(c3, 0xFF, (size_t)R * aTOPK * 4)); if (th == 512) k_iselectT<512><<<R, 512>>>(ds, pos0, stride, c3); else k_iselectT<1024><<<R, 1024>>>(ds, pos0, stride, c3); CK(cudaDeviceSynchronize()); std::vector<int> hT(h3.size()); CK(cudaMemcpy(hT.data(), c3, hT.size() * 4, cudaMemcpyDeviceToHost)); sameT = sameT && hT == ha; }
        CK(cudaFree(c3));
        int sorted_bad = 0;
        for (int j = 0; j < R; ++j) {
            const int n = pos0 + j + 1; if (n <= aTOPK) continue; std::vector<int> o(n); for (int i = 0; i < n; ++i) o[i] = i;
            const float *r = s.data() + (size_t)j * stride; const auto key = [&](int i) { const float f = r[i] + 0.0f; return f; };
            std::stable_sort(o.begin(), o.end(), [&](int x, int y) { return key(x) > key(y); }); o.resize(aTOPK); std::sort(o.begin(), o.end());
            sorted_bad += memcmp(o.data(), hb.data() + (size_t)j * aTOPK, aTOPK * 4) != 0;
        }
        const bool same = ha == hb, same3 = ha == h3; ok = ok && same && same3 && sameT && !sorted_bad;
        printf("kind %d, rows of %d to %d keys: k_iselect2 %s k_iselect, k_iselect3 %s, with 512 and 1,024 threads %s; %d of %d rows other than the host's stable sort\n", kind, pos0 + 1, top, same ? "the same as" : "OTHER THAN", same3 ? "the same" : "OTHER", sameT ? "the same" : "OTHER", sorted_bad, R);
        CK(cudaFree(ds)); CK(cudaFree(a)); CK(cudaFree(b));
    }
    for (const int N : {16384, 32768, 65536}) {   // a step of 256 positions with N keys each, made-up scores of a text's spread
        const int P = 256, pos0 = N - P, stride = N; std::vector<float> s((size_t)P * stride); std::normal_distribution<float> nd(0, 1); for (float &v : s) v = std::round(nd(g) * 512) / 512;
        float *ds; int *a; CK(cudaMalloc(&ds, s.size() * 4)); CK(cudaMalloc(&a, (size_t)P * aTOPK * 4)); CK(cudaMemcpy(ds, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
        cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1)); float t[6];
        const auto go = [&](int w) { if (w == 4) k_iselectT<512><<<P, 512>>>(ds, pos0, stride, a); else if (w == 5) k_iselectT<1024><<<P, 1024>>>(ds, pos0, stride, a); else if (w == 3) k_iselect3<<<P, 256>>>(ds, pos0, stride, a); else if (w == 2) k_iselect2<false><<<P, 256>>>(ds, pos0, stride, a); else if (w) k_iselect2<<<P, 256>>>(ds, pos0, stride, a); else k_iselect<<<P, 256>>>(ds, pos0, stride, a); };
        for (int w = 0; w < 6; ++w) { for (int k = 0; k < 3; ++k) go(w);
            CK(cudaEventRecord(e0)); for (int k = 0; k < 20; ++k) go(w); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1)); CK(cudaEventElapsedTime(&t[w], e0, e1)); t[w] /= 20; }
        printf("%6d keys, a step of %d positions: k_iselect %.3f ms, k_iselect2 %.3f ms (%.2f times), of which its digits %.3f and the output %.3f; k_iselect3 %.3f ms (%.2f times k_iselect); k_iselect with 512 threads %.3f (%.2f times), 1,024 %.3f (%.2f times)\n", N, P, t[0], t[1], t[0] / t[1], t[2], t[1] - t[2], t[3], t[0] / t[3], t[4], t[0] / t[4], t[5], t[0] / t[5]);
        CK(cudaFree(ds)); CK(cudaFree(a));
    }
    printf(ok ? "PASSED\n" : "FAILED\n"); return ok ? 0 : 1;
}
