// Where a routed expert's products spend their time in a wide piece: the first (latent 768 to hidden 4096, squared ReLU
// and rounding to E4M3) and the second (hidden 4096 to latent 768), at the shape of a piece of 32,768 positions (ten
// experts a position, 5 tasks of 128 rows for each of the 512 experts), each four ways: all of it, the copies alone, the
// products and the writing alone, all but the writing. The weights and the input are made up; none are read.
//   m5_prompt_xpart.exe
// Build as m5_prompt_prod.cu.
#define M5_NO_MAIN
#include <cuda_fp8.h>
#include <functional>
#include "m5.cu"
namespace m5 {
#include "m5_prompt_prod.cuh"
__global__ void k_fill(uint8_t *p, size_t n, uint32_t seed) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n) { uint32_t z = (uint32_t)i * 2654435761u + seed; z ^= z >> 15; p[i] = (uint8_t)(z & 0x77); } }
__global__ void k_diff(const uint8_t *a, const uint8_t *b, size_t n, unsigned long long *bad) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n && a[i] != b[i]) atomicAdd(bad, 1ull); }
__global__ void k_fills(uint8_t *p, size_t n) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n) p[i] = 120 + (i * 7) % 5; }
}
int main() {
    using namespace m5; const int per = 5, T = mE * per, R = T * bR; std::vector<PTask> h1(T), h2(T);
    uint8_t *w1, *s1, *w2, *s2, *lat, *lats, *hid, *hids; float *yx; PTask *t1, *t2;
    const size_t W1 = (size_t)mE * mEH * mEL / 2, W2 = (size_t)mE * mEL * mEH / 2;
    CK(cudaMalloc(&w1, W1)); CK(cudaMalloc(&s1, W1 / 16)); CK(cudaMalloc(&w2, W2)); CK(cudaMalloc(&s2, W2 / 16));
    CK(cudaMalloc(&lat, (size_t)R * mEL)); CK(cudaMalloc(&lats, (size_t)R * mEL / 32)); CK(cudaMalloc(&hid, (size_t)R * mEH)); CK(cudaMalloc(&hids, (size_t)R * mEH / 32)); CK(cudaMalloc(&yx, (size_t)R * mEL * 4));
    const auto fill = [&](uint8_t *p, size_t n, bool sc) { if (sc) k_fills<<<(unsigned)((n + 255) / 256), 256>>>(p, n); else k_fill<<<(unsigned)((n + 255) / 256), 256>>>(p, n, (uint32_t)n); };
    fill(w1, W1, 0); fill(s1, W1 / 16, 1); fill(w2, W2, 0); fill(s2, W2 / 16, 1); fill(lat, (size_t)R * mEL, 0); fill(lats, (size_t)R * mEL / 32, 1); fill(hid, (size_t)R * mEH, 0); fill(hids, (size_t)R * mEH / 32, 1);
    for (int t = 0; t < T; ++t) { const int e = t / per; h1[t] = {w1 + (size_t)e * mEH * mEL / 2, s1 + (size_t)e * mEH * mEL / 32, t * bR, bR}; h2[t] = {w2 + (size_t)e * mEL * mEH / 2, s2 + (size_t)e * mEL * mEH / 32, t * bR, bR}; }
    CK(cudaMalloc(&t1, T * sizeof(PTask))); CK(cudaMalloc(&t2, T * sizeof(PTask))); CK(cudaMemcpy(t1, h1.data(), T * sizeof(PTask), cudaMemcpyHostToDevice)); CK(cudaMemcpy(t2, h2.data(), T * sizeof(PTask), cudaMemcpyHostToDevice));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b)); CK(cudaDeviceSynchronize());
    const auto time = [&](auto go) { for (int i = 0; i < 3; ++i) go(); float best = 1e9f; for (int r = 0; r < 5; ++r) { CK(cudaEventRecord(a)); for (int i = 0; i < 10; ++i) go(); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms, a, b)); best = std::min(best, ms / 10); } return best; };
    const dim3 g1(mEH / bR, T), g2(mEL / bR, T);
    const float f[8] = {
        time([&] { k_prod<P_FP4, false, true, false, 0><<<g1, 256>>>(t1, lat, (const uint32_t *)lats, nullptr, mEL, nullptr, mEH, 1, hid, hids); }),
        time([&] { k_prod<P_FP4, false, true, false, 1><<<g1, 256>>>(t1, lat, (const uint32_t *)lats, nullptr, mEL, nullptr, mEH, 1, hid, hids); }),
        time([&] { k_prod<P_FP4, false, true, false, 2><<<g1, 256>>>(t1, lat, (const uint32_t *)lats, nullptr, mEL, nullptr, mEH, 1, hid, hids); }),
        time([&] { k_prod<P_FP4, false, true, false, 3><<<g1, 256>>>(t1, lat, (const uint32_t *)lats, nullptr, mEL, nullptr, mEH, 1, hid, hids); }),
        time([&] { k_prod<P_FP4, false, true, false, 4><<<g1, 256>>>(t1, lat, (const uint32_t *)lats, nullptr, mEL, nullptr, mEH, 1, hid, hids); }),
        time([&] { k_prod<P_FP4, false, true, false, 5><<<g1, 256>>>(t1, lat, (const uint32_t *)lats, nullptr, mEL, nullptr, mEH, 1, hid, hids); }),
        time([&] { k_prod<P_FP4, false, true, false, 6><<<g1, 256>>>(t1, lat, (const uint32_t *)lats, nullptr, mEL, nullptr, mEH, 1, hid, hids); }),
        time([&] { k_prod<P_FP4, false, true, false, 7><<<g1, 256>>>(t1, lat, (const uint32_t *)lats, nullptr, mEL, nullptr, mEH, 1, hid, hids); }) };
    const float s[8] = {
        time([&] { k_prod<P_FP4, false, false, false, 0><<<g2, 256>>>(t2, hid, (const uint32_t *)hids, nullptr, mEH, yx, mEL, 0); }),
        time([&] { k_prod<P_FP4, false, false, false, 1><<<g2, 256>>>(t2, hid, (const uint32_t *)hids, nullptr, mEH, yx, mEL, 0); }),
        time([&] { k_prod<P_FP4, false, false, false, 2><<<g2, 256>>>(t2, hid, (const uint32_t *)hids, nullptr, mEH, yx, mEL, 0); }),
        time([&] { k_prod<P_FP4, false, false, false, 3><<<g2, 256>>>(t2, hid, (const uint32_t *)hids, nullptr, mEH, yx, mEL, 0); }),
        time([&] { k_prod<P_FP4, false, false, false, 4><<<g2, 256>>>(t2, hid, (const uint32_t *)hids, nullptr, mEH, yx, mEL, 0); }),
        time([&] { k_prod<P_FP4, false, false, false, 5><<<g2, 256>>>(t2, hid, (const uint32_t *)hids, nullptr, mEH, yx, mEL, 0); }),
        time([&] { k_prod<P_FP4, false, false, false, 6><<<g2, 256>>>(t2, hid, (const uint32_t *)hids, nullptr, mEH, yx, mEL, 0); }),
        time([&] { k_prod<P_FP4, false, false, false, 7><<<g2, 256>>>(t2, hid, (const uint32_t *)hids, nullptr, mEH, yx, mEL, 0); }) };
    // the same bytes: each product once as the engine stores it and once through shared memory, compared
    uint8_t *hid0, *hids0, *yx0; unsigned long long *bad, nb[3]; CK(cudaMalloc(&hid0, (size_t)R * mEH)); CK(cudaMalloc(&hids0, (size_t)R * mEH / 32)); CK(cudaMalloc(&yx0, (size_t)R * mEL * 4)); CK(cudaMalloc(&bad, 24)); CK(cudaMemset(bad, 0, 24));
    const auto diff = [&](const uint8_t *p, const uint8_t *q, size_t n, int k) { k_diff<<<(unsigned)((n + 255) / 256), 256>>>(p, q, n, bad + k); };
    k_prod<P_FP4, false, true, false, 0><<<g1, 256>>>(t1, lat, (const uint32_t *)lats, nullptr, mEL, nullptr, mEH, 1, hid0, hids0);
    CK(cudaMemset(hid, 0x55, (size_t)R * mEH)); CK(cudaMemset(hids, 0x55, (size_t)R * mEH / 32)); k_prod<P_FP4, false, true, false, 5><<<g1, 256>>>(t1, lat, (const uint32_t *)lats, nullptr, mEL, nullptr, mEH, 1, hid, hids);
    diff(hid, hid0, (size_t)R * mEH, 0); diff(hids, hids0, (size_t)R * mEH / 32, 1);
    k_prod<P_FP4, false, false, false, 0><<<g2, 256>>>(t2, hid, (const uint32_t *)hids, nullptr, mEH, (float *)yx0, mEL, 0);
    CK(cudaMemset(yx, 0x55, (size_t)R * mEL * 4)); k_prod<P_FP4, false, false, false, 5><<<g2, 256>>>(t2, hid, (const uint32_t *)hids, nullptr, mEH, yx, mEL, 0);
    diff((const uint8_t *)yx, yx0, (size_t)R * mEL * 4, 2); CK(cudaMemcpy(nb, bad, 24, cudaMemcpyDeviceToHost));
    // k_prod4 (stages of 64, two copied ahead): the same bytes as k_prod, and its time
    unsigned long long n4[3]; CK(cudaMemset(bad, 0, 24));
    CK(cudaMemset(hid, 0x55, (size_t)R * mEH)); CK(cudaMemset(hids, 0x55, (size_t)R * mEH / 32)); k_prod4<true><<<g1, 256>>>(t1, lat, (const uint32_t *)lats, nullptr, mEL, nullptr, mEH, 1, hid, hids);
    diff(hid, hid0, (size_t)R * mEH, 0); diff(hids, hids0, (size_t)R * mEH / 32, 1);
    CK(cudaMemset(yx, 0x55, (size_t)R * mEL * 4)); k_prod4<false><<<g2, 256>>>(t2, hid, (const uint32_t *)hids, nullptr, mEH, yx, mEL, 0);
    diff((const uint8_t *)yx, yx0, (size_t)R * mEL * 4, 2); CK(cudaMemcpy(n4, bad, 24, cudaMemcpyDeviceToHost)); CK(cudaGetLastError());
    const float f4 = time([&] { k_prod4<true><<<g1, 256>>>(t1, lat, (const uint32_t *)lats, nullptr, mEL, nullptr, mEH, 1, hid, hids); });
    const float s4 = time([&] { k_prod4<false><<<g2, 256>>>(t2, hid, (const uint32_t *)hids, nullptr, mEH, yx, mEL, 0); });
    printf("k_prod4 against k_prod: %llu, %llu and %llu bytes other%s; first product %.3f ms (k_prod %.3f, %.2f times), second %.3f (k_prod %.3f, %.2f times)\n", n4[0], n4[1], n4[2], n4[0] + n4[1] + n4[2] ? "  DIFFERENT" : "  THE SAME", f4, f[0], f[0] / f4, s4, s[0], s[0] / s4);
    printf("through shared memory against the engine's stores: %llu, %llu and %llu bytes other (codes, scales, second product's floats)%s\n", nb[0], nb[1], nb[2], nb[0] + nb[1] + nb[2] ? "  DIFFERENT" : "  THE SAME");
    const double o1 = 2.0 * R * mEL * mEH, o2 = o1;
    printf("%d tasks of %d rows (a piece of %d positions), one launch, ms (times 28 layers in brackets):\n", T, bR, R / mEK);
    const char *name[8] = {"all of it", "the copies alone (UNSOUND)", "products and writing alone", "all but the writing (UNSOUND)", "all but the storing", "all, stored as whole rows", "all but the input's copies", "all but the weight's loads"};
    for (int i = 0; i < 8; ++i) printf("  first product (768 deep)    %-28s %6.3f (%6.1f)%s\n", name[i], f[i], 28 * f[i], i == 0 ? "" : "");
    printf("  first product: %.0f T/s\n", o1 / f[0] / 1e9);
    for (int i = 0; i < 8; ++i) printf("  second product (4,096 deep) %-28s %6.3f (%6.1f)\n", name[i], s[i], 28 * s[i]);
    printf("  second product: %.0f T/s\n", o2 / s[0] / 1e9);
    // THE COST OF A TILE'S START: the same products and bytes of input in tiles of half, the same and twice the depth (and
    // twice, the same and half as many tiles). If a tile costs a + b * stages, then t(half) - t(same) = tiles * a: the start.
    if (getenv("M5_DEPTH")) {
        uint8_t *hb, *hbs; float *yb; CK(cudaMalloc(&hb, (size_t)2 * R * mEH)); CK(cudaMalloc(&hbs, (size_t)2 * R * mEH / 32)); CK(cudaMalloc(&yb, (size_t)2 * R * mEL * 4));
        PTask *tt; CK(cudaMalloc(&tt, 2 * T * sizeof(PTask))); std::vector<PTask> h(2 * T);
        const auto depth = [&](bool first, int K) {          // K: the bytes of an input row; the tasks share the same input bytes in all
            const int full = first ? mEL : mEH, Tm = (int)((long long)T * full / K), out = first ? mEH : mEL; uint8_t *w = first ? w1 : w2, *sc = first ? s1 : s2;
            for (int t = 0; t < Tm; ++t) { const int e = t / per; h[t] = {w + (size_t)e * out * K / 2, sc + (size_t)e * out * K / 32, t * bR, bR}; }
            CK(cudaMemcpy(tt, h.data(), Tm * sizeof(PTask), cudaMemcpyHostToDevice)); const dim3 g(out / bR, Tm);
            const float ms = first ? time([&] { k_prod<P_FP4, false, true, false, 0><<<g, 256>>>(tt, lat, (const uint32_t *)lats, nullptr, K, nullptr, mEH, 1, hb, hbs); })
                                   : time([&] { k_prod<P_FP4, false, false, false, 0><<<g, 256>>>(tt, hid, (const uint32_t *)hids, nullptr, K, yb, mEL, 0); });
            CK(cudaGetLastError()); printf("  %s product, tiles %d deep (%d stages), %d tasks: %.3f ms\n", first ? "first" : "second", K, K / 128, Tm, ms); return std::make_pair(ms, Tm * (out / bR));
        };
        printf("the cost of a tile's start (the same products in tiles of other depth):\n");
        for (int f2 = 1; f2 >= 0; --f2) {
            const int full = f2 ? mEL : mEH; const auto h1 = depth(f2, full / 2), s1 = depth(f2, full), d1 = depth(f2, full * 2);
            const double a = (h1.first - s1.first) / (h1.second - s1.second) * s1.second;   // the starts' share of the time at the engine's depth
            printf("  %s product: the starts %.3f ms of %.3f (%.1f %%); from twice the depth %.3f ms\n", f2 ? "first" : "second", a, s1.first, 100 * a / s1.first, (s1.first - d1.first) / (s1.second - d1.second) * s1.second);
        }
    }
    return 0;
}
