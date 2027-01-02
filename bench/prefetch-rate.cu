// Raw throughput of the prefetch loop: how many blocks and how many loads in flight per thread are needed to
// pull DRAM at full bandwidth? 1 GiB buffer (far larger than L2), one pass per launch.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

template <int U>
__global__ void k_pf(const uint4 *p, size_t n16, unsigned *sink) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, total = (size_t)gridDim.x * blockDim.x;
    unsigned acc = 0;
    size_t i = tid;
    for (; i + (U - 1) * total < n16; i += U * total) {
        uint4 v[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) v[u] = p[i + u * total];
        #pragma unroll
        for (int u = 0; u < U; ++u) acc ^= v[u].x;
    }
    if (acc == 0x9e3779b9u) sink[blockIdx.x & 63] = acc;
}

int main() {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    const size_t bytes = (size_t)1024 << 20, n16 = bytes / 16;
    uint4 *buf; unsigned *sink;
    CK(cudaMalloc(&buf, bytes)); CK(cudaMemset(buf, 1, bytes)); CK(cudaMalloc(&sink, 256));
    auto run = [&](int blocks, int bd, int U) {
        std::vector<double> t;
        for (int k = 0; k < 7; ++k) {
            auto a = std::chrono::steady_clock::now();
            if (U == 1) k_pf<1><<<blocks, bd, 0, s>>>(buf, n16, sink);
            else if (U == 4) k_pf<4><<<blocks, bd, 0, s>>>(buf, n16, sink);
            else if (U == 8) k_pf<8><<<blocks, bd, 0, s>>>(buf, n16, sink);
            else k_pf<16><<<blocks, bd, 0, s>>>(buf, n16, sink);
            CK(cudaStreamSynchronize(s));
            t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
        }
        std::sort(t.begin(), t.end());
        return 1.0 / t[3];   // GiB/s for 1 GiB
    };
    printf("%-22s %8s %8s %8s %8s   (GB/s)\n", "blocks x threads", "U=1", "U=4", "U=8", "U=16");
    for (int bd : {32, 256})
        for (int blocks : {4, 8, 16, 32, 64, 128, 256})
            printf("%4d x %-15d %8.0f %8.0f %8.0f %8.0f\n", blocks, bd, run(blocks, bd, 1), run(blocks, bd, 4), run(blocks, bd, 8), run(blocks, bd, 16));
    return 0;
}
