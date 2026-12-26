// Do the tensor cores of this GPU run 4-bit integer matrix products (WMMA m8n8k32, u4 x u4 -> s32)?
// Checks the result against the CPU and measures the rate at full occupancy.
#include <cuda_runtime.h>
#include <mma.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>
using namespace nvcuda;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

// A: 8 rows x 32 u4, row major (16 bytes per row). B: 32 x 8 s4, column major (16 bytes per column). C: 8 x 8 s32.
__global__ void k_check(const uint32_t *A, const uint32_t *B, int *C) {
    wmma::fragment<wmma::matrix_a, 8, 8, 32, wmma::experimental::precision::u4, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 8, 8, 32, wmma::experimental::precision::u4, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 8, 8, 32, int> c;
    wmma::fill_fragment(c, 0);
    wmma::load_matrix_sync(a, A, 32);
    wmma::load_matrix_sync(b, B, 32);
    wmma::mma_sync(c, a, b, c);
    wmma::store_matrix_sync(C, c, 8, wmma::mem_row_major);
}

__global__ void k_rate(const uint32_t *A, const uint32_t *B, int *out, int iters) {
    wmma::fragment<wmma::matrix_a, 8, 8, 32, wmma::experimental::precision::u4, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 8, 8, 32, wmma::experimental::precision::u4, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 8, 8, 32, int> c;
    wmma::fill_fragment(c, 0);
    wmma::load_matrix_sync(a, A, 32);
    wmma::load_matrix_sync(b, B, 32);
    for (int i = 0; i < iters; ++i) wmma::mma_sync(c, a, b, c);
    if (threadIdx.x == 0) out[blockIdx.x] = c.x[0];
}

int main() {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    std::vector<uint32_t> ha(32), hb(32); std::vector<int> hc(64), want(64);
    uint32_t seed = 7;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
    for (auto &v : ha) v = rnd() ^ (rnd() >> 13);
    for (auto &v : hb) v = rnd() ^ (rnd() >> 13);
    uint32_t *A, *B; int *C, *out;
    CK(cudaMalloc(&A, 128)); CK(cudaMalloc(&B, 128)); CK(cudaMalloc(&C, 256)); CK(cudaMalloc(&out, 1 << 16));
    CK(cudaMemcpy(A, ha.data(), 128, cudaMemcpyHostToDevice)); CK(cudaMemcpy(B, hb.data(), 128, cudaMemcpyHostToDevice));
    k_check<<<1, 32, 0, s>>>(A, B, C);
    cudaError_t e = cudaStreamSynchronize(s);
    if (e != cudaSuccess) { printf("u4 mma failed to run: %s\n", cudaGetErrorString(e)); return 1; }
    CK(cudaMemcpy(hc.data(), C, 256, cudaMemcpyDeviceToHost));
    // Element k of row r: nibble k of the 128-bit row, little endian (nibble 0 = low 4 bits of byte 0)? Try both nibble orders.
    for (int order = 0; order < 2; ++order) {
        auto nib = [&](const std::vector<uint32_t> &m, int vec, int k) {
            const uint32_t w = m[vec * 4 + k / 8]; const int j = k % 8;
            return (int)((w >> (order == 0 ? 4 * j : 4 * (j ^ 1))) & 15u);
        };
        int bad = 0;
        for (int r = 0; r < 8; ++r) for (int col = 0; col < 8; ++col) {
            int acc = 0;
            for (int k = 0; k < 32; ++k) { int bv = nib(hb, col, k); acc += nib(ha, r, k) * bv; }
            want[r * 8 + col] = acc; bad += acc != hc[r * 8 + col];
        }
        printf("nibble order %s: %d of 64 results differ (C[0][0] %d, expected %d)\n", order == 0 ? "low nibble first" : "high nibble first", bad, hc[0], want[0]);
    }
    printf("%-22s %10s %10s %10s %10s %10s   (1e12 4-bit products per second)\n", "170 blocks, warps/SM", "1", "4", "8", "16", "32");
    printf("%-22s", "m8n8k32 u4 x u4");
    for (int th : {32, 128, 256, 512, 1024}) {
        const int iters = 4000000;
        std::vector<double> t;
        for (int k = 0; k < 5; ++k) {
            auto a = std::chrono::steady_clock::now();
            k_rate<<<170, th, 0, s>>>(A, B, out, iters);
            CK(cudaStreamSynchronize(s));
            t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
        }
        std::sort(t.begin(), t.end());
        printf(" %10.1f", 170.0 * (th / 32) * iters * 2048.0 / t[1] / 1e12); fflush(stdout);
    }
    printf("\n");
    return 0;
}
