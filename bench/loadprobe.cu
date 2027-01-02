// Load probe: the product loop of k_mmq (decode, then NO integer tensor-core operations, twice per group of loads)
// with the activations taken from registers (mode 0), from a 16 KB global buffer that stays in the first-level cache
// (mode 1) or from 16 KB of shared memory (mode 2), and with NR row sets sharing every group of loads.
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
template <int NO, int MODE, int NR>
__global__ void k_probe(int iters, const uint32_t *seed, const uint4 *xg, int *out) {
    extern __shared__ uint4 xs[];                            // 16 KB: [8 q][NO][32 lanes]
    const int lane = threadIdx.x & 31;
    if (MODE == 2) { for (int i = threadIdx.x; i < 8 * NO * 32; i += blockDim.x) xs[i] = xg[i]; __syncthreads(); }
    int acc[NR][NO][4] = {};
    uint32_t w0[NR], w1[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) { w0[r] = seed[lane] + r; w1[r] = seed[32 + lane] * (r + 3); }
    for (int it = 0; it < iters; ++it) {
        uint4 xv[NO];
        #pragma unroll
        for (int o = 0; o < NO; ++o)
            xv[o] = MODE == 0 ? make_uint4(w1[0] + o, w0[0] * (o + 3), it + o, w1[0] ^ o) : MODE == 1 ? xg[((it & 7) * NO + o) * 32 + lane] : xs[((it & 7) * NO + o) * 32 + lane];
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                uint32_t a[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t x = __funnelshift_r(w0[r], w1[r], (it * 6 + i * 6 + f * 3) & 31) & 0x00FFFFFFu;
                    const uint32_t A = x * (i == 0 ? 0xA4B0A0D3u : i == 1 ? 0x56A38BFBu : i == 2 ? 0x67BC822Du : 0xED744423u);
                    a[i] = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + ((w1[r] >> (2 * i)) & 0x0C0C0C0Cu);
                }
                w0[r] += 0x9E3779B9u; w1[r] ^= w0[r];
                #pragma unroll
                for (int o = 0; o < NO; ++o) mma_u8s8(acc[r][o], a, f ? xv[o].z : xv[o].x, f ? xv[o].w : xv[o].y);
            }
        }
    }
    int s = 0;
    #pragma unroll
    for (int r = 0; r < NR; ++r)
        #pragma unroll
        for (int o = 0; o < NO; ++o) s += acc[r][o][0] + acc[r][o][1] + acc[r][o][2] + acc[r][o][3];
    if (threadIdx.x == 0) out[blockIdx.x & 1023] = s;
}
template <int NO, int MODE, int NR>
double run(int warps, int per_sm, int iters, const uint32_t *seed, const uint4 *xg, int *out) {
    const int blocks = 170 * per_sm * 4; double best = 1e9;
    CK(cudaFuncSetAttribute((const void *)k_probe<NO, MODE, NR>, cudaFuncAttributeMaxDynamicSharedMemorySize, 64 * 1024));
    for (int rep = 0; rep < 3; ++rep) {
        CK(cudaDeviceSynchronize()); const auto t0 = std::chrono::steady_clock::now();
        k_probe<NO, MODE, NR><<<blocks, warps * 32, MODE == 2 ? 8 * NO * 32 * 16 : 0>>>(iters, seed, xg, out);
        CK(cudaDeviceSynchronize()); best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
    return (double)blocks * warps * iters * 2 * NR * NO * 4096 / best / 1e14;
}
int main() {
    uint32_t hs[64]; for (int i = 0; i < 64; ++i) hs[i] = 0x01020304u * (i + 1);
    uint32_t *seed; int *out; uint4 *xg;
    CK(cudaMalloc(&seed, sizeof hs)); CK(cudaMemcpy(seed, hs, sizeof hs, cudaMemcpyHostToDevice)); CK(cudaMalloc(&out, 4096 * 4));
    CK(cudaMalloc(&xg, 8 * 8 * 32 * 16)); CK(cudaMemset(xg, 3, 8 * 8 * 32 * 16));
    const int iters = 20000;
    printf("multiply-adds per second, 1e14 (NO accumulators per row set, NR row sets per group of loads; 16 warps per block, 1 block per SM)\n");
#define ROW(NO, NR) printf("NO %d, NR %d: registers %.2f   global (L1) %.2f   shared %.2f\n", NO, NR, run<NO, 0, NR>(16, 1, iters / NR, seed, xg, out), run<NO, 1, NR>(16, 1, iters / NR, seed, xg, out), run<NO, 2, NR>(16, 1, iters / NR, seed, xg, out));
    ROW(4, 1) ROW(4, 2) ROW(4, 4) ROW(8, 1) ROW(8, 2) ROW(2, 2) ROW(2, 4)
    printf("NO 4, NR 1, global, warps per SM 8 / 16 / 32 / 48: %.2f %.2f %.2f %.2f\n", run<4, 1, 1>(8, 1, iters, seed, xg, out), run<4, 1, 1>(16, 1, iters, seed, xg, out), run<4, 1, 1>(16, 2, iters, seed, xg, out), run<4, 1, 1>(16, 3, iters, seed, xg, out));
    printf("NO 4, NR 2, global, warps per SM 8 / 16 / 32: %.2f %.2f %.2f\n", run<4, 1, 2>(8, 1, iters / 2, seed, xg, out), run<4, 1, 2>(16, 1, iters / 2, seed, xg, out), run<4, 1, 2>(16, 2, iters / 2, seed, xg, out));
    return 0;
}
