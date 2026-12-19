// How much does the L2 hold? Read a region of X MB twice with 16-byte loads; the second pass runs at L2 speed
// while the region fits, and falls back to DRAM speed once it does not. A 1 GiB scrub pass precedes each pair.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

__global__ void k_read(const uint4 *p, size_t n16, int reps, unsigned *sink) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, total = (size_t)gridDim.x * blockDim.x;
    unsigned acc = 0;
    for (int r = 0; r < reps; ++r) {
        size_t i = tid;
        for (; i + 7 * total < n16; i += 8 * total) {
            uint4 v[8];
            #pragma unroll
            for (int u = 0; u < 8; ++u) v[u] = p[i + u * total];
            #pragma unroll
            for (int u = 0; u < 8; ++u) acc ^= v[u].x;
        }
        for (; i < n16; i += total) acc ^= p[i].x;
    }
    if (acc == 0x9e3779b9u) sink[blockIdx.x & 63] = acc;
}

int main() {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    const size_t bytes = (size_t)1024 << 20;
    uint4 *buf, *scrub; unsigned *sink;
    CK(cudaMalloc(&buf, bytes)); CK(cudaMemset(buf, 1, bytes));
    CK(cudaMalloc(&scrub, bytes)); CK(cudaMemset(scrub, 2, bytes)); CK(cudaMalloc(&sink, 256));
    auto us = [&](size_t mb, int passes) {
        std::vector<double> t;
        for (int k = 0; k < 9; ++k) {
            k_read<<<170, 256, 0, s>>>(scrub, bytes / 16, 1, sink);
            CK(cudaStreamSynchronize(s));
            auto a = std::chrono::steady_clock::now();
            for (int q = 0; q < passes; ++q) k_read<<<170, 256, 0, s>>>(buf, (mb << 20) / 16, 1, sink);
            CK(cudaStreamSynchronize(s));
            t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count());
        }
        std::sort(t.begin(), t.end());
        return t[4];
    };
    printf("%8s %14s %16s %18s\n", "MB", "first pass us", "repeat pass us", "repeat pass GB/s");
    for (size_t mb : {8, 16, 24, 32, 40, 48, 56, 64, 72, 80, 88, 96, 112, 128, 160, 192}) {
        const double one = us(mb, 1), five = us(mb, 5), rep = (five - one) / 4;
        printf("%8zu %14.1f %16.1f %18.0f\n", mb, one, rep, mb / 1024.0 / (rep * 1e-6));
    }
    return 0;
}
