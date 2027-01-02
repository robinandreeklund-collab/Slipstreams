// Is a weight block that already sits in the L2 cache read faster than one that comes from DRAM?
// Reads a buffer of a given size repeatedly (16-byte coalesced loads, whole GPU) and reports GB/s.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

__global__ void k_read(const uint4 *buf, size_t n16, int passes, unsigned *sink) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, total = (size_t)gridDim.x * blockDim.x;
    unsigned acc = 0;
    for (int p = 0; p < passes; ++p)
        for (size_t i = tid; i < n16; i += total) { const uint4 v = buf[i]; acc ^= v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x12345678u) sink[0] = acc;
}

int main() {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    const size_t cap = (size_t)2048 << 20;
    uint4 *buf; unsigned *sink;
    CK(cudaMalloc(&buf, cap)); CK(cudaMemset(buf, 1, cap)); CK(cudaMalloc(&sink, 64));
    for (int threads : {65536, 131072, 261120}) {
        for (double mb : {1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 48.0, 64.0, 96.0, 128.0, 256.0, 1024.0}) {
            const size_t n16 = (size_t)(mb * 1048576) / 16;
            const int passes = std::max(1, (int)(2048.0 / mb));
            std::vector<double> t;
            for (int k = 0; k < 9; ++k) {
                auto a = std::chrono::steady_clock::now();
                k_read<<<threads / 256, 256, 0, s>>>(buf, n16, passes, sink);
                CK(cudaStreamSynchronize(s));
                t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
            }
            std::sort(t.begin(), t.end());
            printf("threads %6d  buffer %7.0f MB  %7.0f GB/s\n", threads, mb, mb * passes / 1024.0 / t[4]);
        }
    }
    return 0;
}
