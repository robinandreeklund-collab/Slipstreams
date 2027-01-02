// Raw arithmetic ceiling of the matvec instruction mix: nibble extract + int->float + fma from registers only
// (no memory), as a function of how many warps an SM holds. Reports weights per second for the whole GPU.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

// MIX 0: extract + convert + fma (8 weights per word, 4 chains).  MIX 1: fma only (weights already float).
// MIX 2: extract + convert only (sum of nibbles).  MIX 3: 16 chains (4 rows x 4), as in the 4-row kernel.
template <int MIX>
__global__ void k_alu(float *out, int words, const float *xin) {
    uint32_t w = 0x9e3779b9u * (threadIdx.x + 1) + blockIdx.x;
    float x0 = xin[0], x1 = xin[1], x2 = xin[2], x3 = xin[3], x4 = xin[4], x5 = xin[5], x6 = xin[6], x7 = xin[7];
    float p0 = 0, p1 = 0, p2 = 0, p3 = 0, q[12] = {};
    for (int i = 0; i < words; ++i) {
        w = w * 1664525u + 1013904223u;
        if (MIX == 0) {
            p0 = fmaf((float)(w & 15u), x0, p0); p1 = fmaf((float)((w >> 4) & 15u), x1, p1);
            p2 = fmaf((float)((w >> 8) & 15u), x2, p2); p3 = fmaf((float)((w >> 12) & 15u), x3, p3);
            p0 = fmaf((float)((w >> 16) & 15u), x4, p0); p1 = fmaf((float)((w >> 20) & 15u), x5, p1);
            p2 = fmaf((float)((w >> 24) & 15u), x6, p2); p3 = fmaf((float)(w >> 28), x7, p3);
        } else if (MIX == 1) {
            const float f = (float)(w >> 28);
            p0 = fmaf(f, x0, p0); p1 = fmaf(f, x1, p1); p2 = fmaf(f, x2, p2); p3 = fmaf(f, x3, p3);
            p0 = fmaf(f, x4, p0); p1 = fmaf(f, x5, p1); p2 = fmaf(f, x6, p2); p3 = fmaf(f, x7, p3);
        } else if (MIX == 2) {
            p0 += (float)(w & 15u); p1 += (float)((w >> 4) & 15u); p2 += (float)((w >> 8) & 15u); p3 += (float)((w >> 12) & 15u);
            p0 += (float)((w >> 16) & 15u); p1 += (float)((w >> 20) & 15u); p2 += (float)((w >> 24) & 15u); p3 += (float)(w >> 28);
        } else if (MIX == 4) {
            // int -> float without the convert instruction: nibble OR-ed into the mantissa of 2^23, minus 2^23 (exact)
            #define NIB(sh) (__uint_as_float(((w >> sh) & 15u) | 0x4b000000u) - 8388608.0f)
            p0 = fmaf(NIB(0), x0, p0); p1 = fmaf(NIB(4), x1, p1); p2 = fmaf(NIB(8), x2, p2); p3 = fmaf(NIB(12), x3, p3);
            p0 = fmaf(NIB(16), x4, p0); p1 = fmaf(NIB(20), x5, p1); p2 = fmaf(NIB(24), x6, p2); p3 = fmaf(NIB(28), x7, p3);
        } else if (MIX == 5) {
            // nibbles used in place: mask + OR + subtract gives 16^k * nibble exactly, the power of two is folded
            // into the (prescaled) input value, so no per-nibble shift is needed
            const uint32_t hi = w >> 16;
            #define NIP(v, m) (__uint_as_float(((v) & (m)) | 0x4b000000u) - 8388608.0f)
            p0 = fmaf(NIP(w, 0xfu), x0, p0); p1 = fmaf(NIP(w, 0xf0u), x1, p1); p2 = fmaf(NIP(w, 0xf00u), x2, p2); p3 = fmaf(NIP(w, 0xf000u), x3, p3);
            p0 = fmaf(NIP(hi, 0xfu), x4, p0); p1 = fmaf(NIP(hi, 0xf0u), x5, p1); p2 = fmaf(NIP(hi, 0xf00u), x6, p2); p3 = fmaf(NIP(hi, 0xf000u), x7, p3);
        } else {
            uint32_t v = w;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float *a = r == 0 ? &p0 : q + (r - 1) * 4;
                float &a0 = r == 0 ? p0 : a[0], &a1 = r == 0 ? p1 : a[1], &a2 = r == 0 ? p2 : a[2], &a3 = r == 0 ? p3 : a[3];
                a0 = fmaf((float)(v & 15u), x0, a0); a1 = fmaf((float)((v >> 4) & 15u), x1, a1);
                a2 = fmaf((float)((v >> 8) & 15u), x2, a2); a3 = fmaf((float)((v >> 12) & 15u), x3, a3);
                a0 = fmaf((float)((v >> 16) & 15u), x4, a0); a1 = fmaf((float)((v >> 20) & 15u), x5, a1);
                a2 = fmaf((float)((v >> 24) & 15u), x6, a2); a3 = fmaf((float)(v >> 28), x7, a3);
                v = v * 22695477u + 1u;
            }
        }
    }
    float t = (p0 + p1) + (p2 + p3);
    for (int i = 0; i < 12; ++i) t += q[i];
    if (threadIdx.x == 0) out[blockIdx.x] = t;
}

int main() {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    float *out, *xin; CK(cudaMalloc(&out, 1 << 20)); CK(cudaMalloc(&xin, 64));
    float hx[8] = {0.5f, -0.25f, 1.5f, 0.75f, -1.25f, 0.125f, 2.0f, -0.5f};
    CK(cudaMemcpy(xin, hx, sizeof hx, cudaMemcpyHostToDevice));
    auto run = [&](int mix, int blocks, int threads, int words) {
        std::vector<double> t;
        for (int k = 0; k < 9; ++k) {
            auto a = std::chrono::steady_clock::now();
            if (mix == 0) k_alu<0><<<blocks, threads, 0, s>>>(out, words, xin);
            else if (mix == 1) k_alu<1><<<blocks, threads, 0, s>>>(out, words, xin);
            else if (mix == 2) k_alu<2><<<blocks, threads, 0, s>>>(out, words, xin);
            else if (mix == 4) k_alu<4><<<blocks, threads, 0, s>>>(out, words, xin);
            else if (mix == 5) k_alu<5><<<blocks, threads, 0, s>>>(out, words, xin);
            else k_alu<3><<<blocks, threads, 0, s>>>(out, words, xin);
            CK(cudaStreamSynchronize(s));
            t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
        }
        std::sort(t.begin(), t.end());
        const double weights = (double)blocks * threads * words * (mix == 3 ? 32 : 8);
        return weights / t[2] / 1e12;
    };
    const char *names[] = {"extract+convert+fma, 4 chains", "fma only", "extract+convert only", "extract+convert+fma, 16 chains", "shift+and+or+sub+fma (no convert)", "mask+or+sub+fma (in place)"};
    printf("weights per second (x 1e12), whole GPU, long kernels (launch cost negligible)\n");
    printf("%-34s %8s %8s %8s %8s %8s %8s\n", "warps per SM (170 blocks)", "1", "2", "4", "8", "16", "32");
    for (int mix = 0; mix < 6; ++mix) {
        printf("%-34s", names[mix]);
        for (int th : {32, 64, 128, 256, 512, 1024}) printf(" %8.2f", run(mix, 170, th, 2000000 / th * 4));
        printf("\n"); fflush(stdout);
    }
    printf("%-34s %8s %8s %8s %8s\n", "340 / 680 blocks x 256, 1360 x 128", "340", "680", "1360", "");
    for (int mix = 0; mix < 6; ++mix) printf("%-34s %8.2f %8.2f %8.2f\n", names[mix], run(mix, 340, 256, 30000), run(mix, 680, 256, 30000), run(mix, 1360, 128, 30000));
    return 0;
}
