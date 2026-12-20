// What lies between the products of a wide piece (m5_prompt_rest.cuh) by itself: its time over all layers, and its results
// beside the token path's kernels on the same numbers. Everything is made up; nothing is read.
//   m5_prompt_rest.exe [positions a piece, 16384]
// Build as m5_prompt_prod.cu.
#define M5_NO_MAIN
#include <cuda_fp8.h>
#include <functional>
#include "m5.cu"
namespace m5 {
#include "m5_prompt_prod.cuh"
#include "m5_prompt_rest.cuh"
__device__ uint64_t mix(uint64_t z) { z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
__global__ void k_made(float *y, size_t n, uint64_t seed, int round) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i >= n) return; const uint64_t z = mix(seed + i);
    y[i] = bf16r(sqrtf(-2.0f * logf(((uint32_t)z + 1.0f) / 4294967808.0f)) * cosf(6.2831853f * ((uint32_t)(z >> 32) / 4294967296.0f)), round);
}
__global__ void k_tobf(const float *x, uint16_t *y, size_t n) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n) y[i] = fbits(x[i]) >> 16; }
__global__ void k_differ(const uint8_t *a, const uint8_t *b, size_t n, unsigned long long *bad) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n && a[i] != b[i]) atomicAdd(bad, 1ull); }
template <class T> T *dev(size_t n) { void *p; CK(cudaMalloc(&p, n * sizeof(T))); return (T *)p; }
double ms_of(const std::function<void()> &f, int runs = 9) {
    std::vector<double> t;
    for (int i = 0; i <= runs; ++i) { CK(cudaDeviceSynchronize()); const auto a = std::chrono::steady_clock::now(); f(); CK(cudaDeviceSynchronize()); if (i) t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count()); }
    std::sort(t.begin(), t.end()); return t[t.size() / 2];
}
}
int main(int argc, char **argv) {
    using namespace m5;
    const int P = argc > 1 ? atoi(argv[1]) : 16384, Q = 1024; if (P < Q || P % Q) { fprintf(stderr, "positions: a multiple of %d\n", Q); return 1; }
    const auto grid256 = [](size_t n) { return (unsigned)((n + 255) / 256); }; cudaStream_t sm; CK(cudaStreamCreate(&sm)); const size_t D = (size_t)P * nD; bool ok = true;
    unsigned long long *bad = dev<unsigned long long>(1); uint64_t seed = 0;
    const auto made = [&](size_t n, int round) { float *p = dev<float>(n); k_made<<<grid256(n), 256, 0, sm>>>(p, n, ++seed << 40, round); return p; };
    const auto differ = [&](const void *a, const void *b, size_t n) { CK(cudaMemset(bad, 0, 8)); k_differ<<<grid256(n), 256, 0, sm>>>((const uint8_t *)a, (const uint8_t *)b, n, bad); unsigned long long h; CK(cudaStreamSynchronize(sm)); CK(cudaMemcpy(&h, bad, 8, cudaMemcpyDeviceToHost)); return h; };
    const auto tell = [&](const char *what, unsigned long long d, size_t n, double most) { const bool good = d <= most * n; printf("  %-44s %llu of %zu bytes differ from the token path's (%.4f %%)%s\n", what, d, n, 100.0 * d / n, good ? "" : "  TOO MANY"); ok = ok && good; };
    StreamStep S; S.wr = {{0.31f, 0.52f, 0.11f}}; S.ret = {{0.9f, 0.77f, 0.98f}}; S.rd[0] = {{0.6f, 0.3f, 0.2f}}; S.rd[1] = {{0.1f, 0.7f, 0.4f}}; S.norm[0] = made(nD, 1); S.norm[1] = made(nD, 1);
    double total = 0;
    {
        float *stf = made(D * nS, 1), *u = made(D, 1), *u2 = made(D, 1), *sum = dev<float>(D), *x = dev<float>(D); uint16_t *st = dev<uint16_t>(D * nS), *keep = dev<uint16_t>(D * nS);
        uint8_t *c[2] = {dev<uint8_t>(D * 2), dev<uint8_t>(D * 2)}, *want = dev<uint8_t>(D * 2); uint32_t *s[2] = {dev<uint32_t>(D / 32), dev<uint32_t>(D / 32)}, *ws = dev<uint32_t>(D / 32);
        for (int i = 0; i < 2; ++i) { S.out[i].code = c[i]; S.out[i].scale = s[i]; }
        k_tobf<<<grid256(D * nS), 256, 0, sm>>>(stf, keep, D * nS); CK(cudaStreamSynchronize(sm));
        // once from the same streams as k_write, k_read and k_rms, then in time (the numbers of the repeats mean nothing)
        const auto again = [&] { CK(cudaMemcpyAsync(st, keep, D * nS * 2, cudaMemcpyDeviceToDevice, sm)); };
        again(); k_stream<2, R_I16, R_BF16><<<(P + 3) / 4, 256, 0, sm>>>(st, u, u2, S, P);
        k_add<<<grid256(D), 256, 0, sm>>>(u, u2, sum, (int)D); k_write<<<dim3((nD + BT - 1) / BT, P), BT, 0, sm>>>(stf, sum, S.wr, S.ret, 1);
        uint16_t *after = dev<uint16_t>(D * nS); k_tobf<<<grid256(D * nS), 256, 0, sm>>>(stf, after, D * nS); tell("the streams after a write of two results", differ(st, after, D * nS * 2), D * nS * 2, 0);
        for (int i = 0; i < 2; ++i) {
            k_read<<<dim3((nD + BT - 1) / BT, P), BT, 0, sm>>>(stf, S.rd[i], x); k_rms<<<P, BT, 0, sm>>>(x, S.norm[i], x, nD, eps, 1);
            if (i == 0) { k_quant16<<<grid256(D / 4), 256, 0, sm>>>(x, want, (float *)ws, D); tell("a normed read, 16 bits", differ(c[0], want, D * 2), D * 2, 1e-3); tell("  its scales", differ(s[0], ws, D / 8), D / 8, 1e-3); }
            else { k_tobf<<<grid256(D), 256, 0, sm>>>(x, (uint16_t *)want, D); tell("a normed read, BF16", differ(c[1], want, D * 2), D * 2, 1e-3); }
        }
        k_stream<0, R_FP8, R_NONE><<<(P + 3) / 4, 256, 0, sm>>>(st, u, u2, S, P); k_read<<<dim3((nD + BT - 1) / BT, P), BT, 0, sm>>>(stf, S.rd[0], x); k_rms<<<P, BT, 0, sm>>>(x, S.norm[0], x, nD, eps, 1);
        k_quant8<<<grid256(D / 4), 256, 0, sm>>>(x, want, ws, D); tell("a normed read, E4M3", differ(c[0], want, D), D, 1e-3); tell("  its scales", differ(s[0], ws, D / 32), D / 32, 1e-3);
        const double a = ms_of([&] { k_stream<1, R_FP8, R_NONE><<<(P + 3) / 4, 256, 0, sm>>>(st, u, u2, S, P); }), b = ms_of([&] { k_stream<2, R_I16, R_BF16><<<(P + 3) / 4, 256, 0, sm>>>(st, u, u2, S, P); }), d = ms_of([&] { k_stream<1, R_I16, R_BF16><<<(P + 3) / 4, 256, 0, sm>>>(st, u, u2, S, P); });
        const double all = 32 * a + 28 * b + 12 * d; total += all;   // a mixer's write with an FP8 read; experts' two results, then the next block; a write of one, then the next block
        printf("streams: %.3f ms a mixer's write and one read, %.3f ms two results and two reads, %.3f ms one and two; a pass %.1f ms\n", a, b, d, all);
        for (void *p : {(void *)stf, (void *)u, (void *)u2, (void *)sum, (void *)x, (void *)st, (void *)keep, (void *)c[0], (void *)c[1], (void *)want, (void *)s[0], (void *)s[1], (void *)ws, (void *)after}) CK(cudaFree(p));
    }
    {
        float *hist = made((size_t)3 * gC, 1), *h2 = dev<float>((size_t)3 * gC), *in = made((size_t)P * gC, 1), *cw = made((size_t)gC * gCONV, 0), *y = dev<float>((size_t)P * gC), *z = dev<float>((size_t)Q * gC); CK(cudaMemcpy(h2, hist, (size_t)3 * gC * 4, cudaMemcpyDeviceToDevice));
        const auto conv = [&](int a, int n) { k_convw<<<dim3((gC / 4 + 255) / 256, (n + CP - 1) / CP), 256, 0, sm>>>(a ? in + (size_t)(a - 3) * gC : hist, in + (size_t)a * gC, cw, y + (size_t)a * gC, n); };
        conv(0, Q); conv_kept(h2, in, Q, sm); k_conv_b<<<(gC + BT - 1) / BT, BT, 0, sm>>>(hist, in, cw, z, 1, Q); tell("the convolution", differ(y, z, (size_t)Q * gC * 4), (size_t)Q * gC * 4, 1e-4); tell("  its history", differ(hist, h2, (size_t)3 * gC * 4), (size_t)3 * gC * 4, 0);
        const double one = ms_of([&] { conv(0, P); }), cut = ms_of([&] { for (int r = 0; r < P / Q; ++r) conv(0, Q); });   // the same 1,024 again: what it costs when they are still in the card's cache
        printf("convolution: %.3f ms a layer, %.3f ms if its %d positions at a time are still in the cache; a pass %.1f or %.1f ms\n", one, cut, Q, one * M5_GDP, cut * M5_GDP); total += M5_GDP * one;
        for (void *p : {(void *)hist, (void *)h2, (void *)in, (void *)cw, (void *)y, (void *)z}) CK(cudaFree(p));
    }
    {
        const size_t n = (size_t)P * gOUT; float *o = made(n, 0), *g = made(n, 1), *w = made(gOUT, 1), *y = dev<float>(n); RowOut r; r.code = dev<uint8_t>(n * 2); r.scale = dev<uint8_t>(n / 8); uint8_t *want = dev<uint8_t>(n * 2); float *ws = dev<float>(n / 32);
        const double t = ms_of([&] { k_gatew<<<(unsigned)(((size_t)P * gH + 7) / 8), 256, 0, sm>>>(o, g, w, r, P); });
        k_gdp_gate<<<dim3(gH, P), BT, 0, sm>>>(o, g, w, y, 1); k_quant16<<<grid256(n / 4), 256, 0, sm>>>(y, want, ws, n); tell("the gate and its norm", differ(r.code, want, n * 2), n * 2, 1e-3); tell("  its scales", differ(r.scale, ws, n / 8), n / 8, 1e-3);
        printf("gate: %.3f ms a layer; a pass %.1f ms\n", t, t * M5_GDP); total += M5_GDP * t;
    }
    printf("all of it, %d positions: %.0f ms of the budget's 1,160\n%s\n", P, total, ok ? "PASSED" : "FAILED"); return ok ? 0 : 1;
}
