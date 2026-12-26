// Does a prefetcher have to read every byte? The conveyor reads the weight stream with 16-byte loads, so every
// byte travels DRAM -> L2 -> SM and the prefetching SMs' links carry the whole stream. If the L2 fetches whole
// sectors or lines, touching one word per sector brings the same bytes into L2 with a fraction of that traffic.
//   1. Rate: bytes brought in per second when one 4-byte word is touched every `stride` bytes (1 GiB, cold).
//   2. Residency: after touching a 16 MB region with that stride, how long does a full read of the region take,
//      compared with a cold full read and a hot one? (64 disjoint regions queued back to back.)
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

// Touch word (i * stride_words) for i = 0 .. n - 1; 8 loads in flight per thread.
__global__ void k_touch(const unsigned *p, size_t n, size_t stride_words, unsigned *sink) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, total = (size_t)gridDim.x * blockDim.x;
    unsigned acc = 0;
    size_t i = tid;
    for (; i + 7 * total < n; i += 8 * total) {
        unsigned v[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = p[(i + u * total) * stride_words];
        #pragma unroll
        for (int u = 0; u < 8; ++u) acc ^= v[u];
    }
    for (; i < n; i += total) acc ^= p[i * stride_words];
    if (acc == 0x9e3779b9u) sink[blockIdx.x & 63] = acc;
}

// Full read with 16-byte loads, 8 in flight per thread (the consumer).
__global__ void k_read(const uint4 *p, size_t n16, unsigned *sink) {
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, total = (size_t)gridDim.x * blockDim.x;
    unsigned acc = 0;
    size_t i = tid;
    for (; i + 7 * total < n16; i += 8 * total) {
        uint4 v[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) v[u] = p[i + u * total];
        #pragma unroll
        for (int u = 0; u < 8; ++u) acc ^= v[u].x;
    }
    for (; i < n16; i += total) acc ^= p[i].x;
    if (acc == 0x9e3779b9u) sink[blockIdx.x & 63] = acc;
}

int main() {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    const size_t bytes = (size_t)1024 << 20;
    unsigned *buf, *scrub, *sink;
    CK(cudaMalloc(&buf, bytes)); CK(cudaMemset(buf, 1, bytes));
    CK(cudaMalloc(&scrub, bytes)); CK(cudaMemset(scrub, 2, bytes)); CK(cudaMalloc(&sink, 256));
    auto secs = [&](auto &&f) {
        std::vector<double> t;
        for (int k = 0; k < 7; ++k) {
            k_read<<<170, 256, 0, s>>>((const uint4 *)scrub, bytes / 16, sink);   // push buf out of L2
            CK(cudaStreamSynchronize(s));
            auto a = std::chrono::steady_clock::now();
            f();
            CK(cudaStreamSynchronize(s));
            t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
        }
        std::sort(t.begin(), t.end());
        return t[3];
    };
    const int strides[] = {16, 32, 64, 128, 256};
    printf("1. bytes brought in per second (GB/s) when one word is touched every `stride` bytes; 1 GiB, cold\n");
    printf("%-18s", "blocks x threads");
    for (int st : strides) printf("  stride %3d", st);
    printf("\n");
    for (int bd : {64, 256})
        for (int blocks : {4, 8, 16, 32, 64}) {
            printf("%4d x %-11d", blocks, bd);
            for (int st : strides) {
                const size_t n = bytes / st;
                printf("  %10.0f", 1.0 / secs([&] { k_touch<<<blocks, bd, 0, s>>>(buf, n, st / 4, sink); }));
            }
            printf("\n");
        }
    printf("\n2. 64 regions of 16 MB: touch (32 x 256) then full read (170 x 256), queued back to back; us per region\n");
    const size_t reg = (size_t)16 << 20;
    const double base = secs([&] { for (int r = 0; r < 64; ++r) k_read<<<170, 256, 0, s>>>((const uint4 *)((const char *)buf + r * reg), reg / 16, sink); }) / 64 * 1e6;
    const double hot = secs([&] { for (int r = 0; r < 64; ++r) for (int k = 0; k < 2; ++k) k_read<<<170, 256, 0, s>>>((const uint4 *)((const char *)buf + r * reg), reg / 16, sink); }) / 64 * 1e6 - base;
    printf("full read, cold: %.1f    full read right after a full read (hot): %.1f\n", base, hot);
    for (int st : strides) {
        const size_t n = reg / st;
        const double touch = secs([&] { for (int r = 0; r < 64; ++r) k_touch<<<32, 256, 0, s>>>((const unsigned *)((const char *)buf + r * reg), n, st / 4, sink); }) / 64 * 1e6;
        const double both = secs([&] { for (int r = 0; r < 64; ++r) {
            k_touch<<<32, 256, 0, s>>>((const unsigned *)((const char *)buf + r * reg), n, st / 4, sink);
            k_read<<<170, 256, 0, s>>>((const uint4 *)((const char *)buf + r * reg), reg / 16, sink); } }) / 64 * 1e6;
        printf("stride %3d: touch %.1f    full read after the touch %.1f\n", st, touch, both - touch);
    }
    return 0;
}
