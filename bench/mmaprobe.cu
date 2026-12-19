// Integer tensor-core probe: how many m16n8k32 (u8 x s8) operations per second the GPU completes with nothing else
// in the loop, for NO independent accumulators per warp, and with a weight decode of the engine's shape in front
// of every NO operations. The ceiling for k_mmq's products.
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <algorithm>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(e_)); exit(1); } } while (0)
__device__ __forceinline__ void mma_u8s8(int *d, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
template <int NO, int DEC>
__global__ void k_probe(int iters, const uint32_t *seed, int *out) {
    int acc[NO][4] = {};
    uint32_t a[4], b[NO][2], w0 = seed[threadIdx.x & 31], w1 = seed[32 + (threadIdx.x & 31)];
    #pragma unroll
    for (int i = 0; i < 4; ++i) a[i] = w0 * (2 * i + 3);
    #pragma unroll
    for (int o = 0; o < NO; ++o) { b[o][0] = w1 * (o + 5); b[o][1] = w1 + o; }
    for (int it = 0; it < iters; ++it) {
        if (DEC) {                                           // the 3.5-bit decode of k_mmq: funnel shift, multiply, two masks, fine bits
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t x = __funnelshift_r(w0, w1, (it * 6 + i * 6) & 31) & 0x00FFFFFFu;
                const uint32_t A = x * (i == 0 ? 0xA4B0A0D3u : i == 1 ? 0x56A38BFBu : i == 2 ? 0x67BC822Du : 0xED744423u);
                a[i] = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + ((w1 >> (2 * i)) & 0x0C0C0C0Cu);
            }
            w0 += 0x9E3779B9u; w1 ^= w0;
        }
        #pragma unroll
        for (int o = 0; o < NO; ++o) mma_u8s8(acc[o], a, b[o][0], b[o][1]);
    }
    int s = 0;
    #pragma unroll
    for (int o = 0; o < NO; ++o) s += acc[o][0] + acc[o][1] + acc[o][2] + acc[o][3];
    if (threadIdx.x == 0) out[blockIdx.x & 1023] = s;
}
int main() {
    uint32_t hs[64]; for (int i = 0; i < 64; ++i) hs[i] = 0x01020304u * (i + 1);
    uint32_t *seed; int *out; CK(cudaMalloc(&seed, sizeof hs)); CK(cudaMemcpy(seed, hs, sizeof hs, cudaMemcpyHostToDevice)); CK(cudaMalloc(&out, 4096 * 4));
    const int iters = 20000;
    for (int dec = 0; dec < 2; ++dec) for (int no : {1, 4, 8}) for (int warps : {4, 8, 16, 32}) {
        const int blocks = 170 * 48 / warps * 4;             // several blocks per SM whatever fits
        double best = 1e9;
        for (int rep = 0; rep < 3; ++rep) {
            CK(cudaDeviceSynchronize()); const auto t0 = std::chrono::steady_clock::now();
#define GO(N, D) k_probe<N, D><<<blocks, warps * 32>>>(iters, seed, out)
            if (dec) { if (no == 1) GO(1, 1); else if (no == 4) GO(4, 1); else GO(8, 1); } else { if (no == 1) GO(1, 0); else if (no == 4) GO(4, 0); else GO(8, 0); }
            CK(cudaDeviceSynchronize()); best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
        }
        const double mma = (double)blocks * warps * iters * no;
        printf("decode %d, accumulators %d, warps per block %2d: %.2fe10 mma per second = %.2fe14 multiply-adds per second\n", dec, no, warps, mma / best / 1e10, mma * 4096 / best / 1e14);
    }
    return 0;
}
