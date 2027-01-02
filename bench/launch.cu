// Microbenchmark: what do a kernel launch, a sync and a CUDA Graph replay cost on this machine?
// The kernel does almost nothing (one thread, one write), so what is measured is pure overhead.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>

__global__ void tiny(int *p) { if (threadIdx.x == 0 && blockIdx.x == 0) p[0] += 1; }

// Reads a large buffer with one private stream per thread (the slow pattern).
__global__ void sweep(const unsigned long long *src, unsigned long long *out, size_t per_thread) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned long long *p = src + tid * per_thread;
    unsigned long long acc = 0;
    for (size_t i = 0; i < per_thread; ++i) acc += p[i];
    if (acc == 0x123456789ULL) out[0] = acc;
}

// The same read, coalesced within the warp: thread t reads element (iter * threads + t), 16 bytes at a time.
__global__ void sweep_coalesced(const uint4 *src, unsigned long long *out, size_t per_block) {
    const uint4 *p = src + (size_t)blockIdx.x * per_block;
    unsigned int acc = 0;
    for (size_t i = threadIdx.x; i < per_block; i += blockDim.x) { uint4 v = p[i]; acc += v.x ^ v.y ^ v.z ^ v.w; }
    if (acc == 0x12345678u) out[0] = acc;
}

using clk = std::chrono::steady_clock;
static double us(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::micro>(b - a).count(); }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e), __LINE__); return 1; } } while (0)

int main() {
    int *d; CK(cudaMalloc(&d, sizeof(int))); CK(cudaMemset(d, 0, sizeof(int)));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    for (int i = 0; i < 2000; ++i) tiny<<<1, 32, 0, s>>>(d);
    CK(cudaStreamSynchronize(s));
    const int R = 21;
    std::vector<double> t;

    // 1. Launch + sync per kernel (worst case: the host waits after every kernel).
    for (int r = 0; r < R; ++r) {
        auto a = clk::now();
        for (int i = 0; i < 1000; ++i) { tiny<<<1, 32, 0, s>>>(d); cudaStreamSynchronize(s); }
        t.push_back(us(a, clk::now()) / 1000);
    }
    printf("launch + sync per kernel:           %8.2f us\n", median(t)); t.clear();

    // 2. Launch without sync: 300 kernels in a row (roughly one TensorFold decode step), one sync at the end.
    std::vector<double> host;
    for (int r = 0; r < R; ++r) {
        auto a = clk::now();
        for (int i = 0; i < 300; ++i) tiny<<<1, 32, 0, s>>>(d);
        auto b = clk::now();
        cudaStreamSynchronize(s);
        host.push_back(us(a, b) / 300); t.push_back(us(a, clk::now()) / 300);
    }
    printf("300 launches, host cost each:       %8.2f us\n", median(host));
    printf("300 launches + 1 sync, per kernel:  %8.2f us   (step: %.1f us)\n", median(t), median(t) * 300); t.clear();

    // 3. CUDA Graph of N kernels in a straight line, replay + sync.
    for (int n : {1, 24, 300}) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < n; ++i) tiny<<<1, 32, 0, s>>>(d);
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, 0));
        for (int i = 0; i < 50; ++i) cudaGraphLaunch(ge, s);
        cudaStreamSynchronize(s);
        std::vector<double> hostg;
        for (int r = 0; r < R * 5; ++r) {
            auto a = clk::now();
            cudaGraphLaunch(ge, s);
            auto b = clk::now();
            cudaStreamSynchronize(s);
            hostg.push_back(us(a, b)); t.push_back(us(a, clk::now()));
        }
        printf("graph of %3d kernels: replay+sync   %8.2f us   (%.2f us per kernel, host call %.2f us)\n", n, median(t), median(t) / n, median(hostg));
        t.clear();
        cudaGraphExecDestroy(ge); cudaGraphDestroy(g);
    }

    // 4. Enqueue 16 steps (graph of 24 kernels) without waiting in between: a GPU-resident loop in miniature.
    {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < 24; ++i) tiny<<<1, 32, 0, s>>>(d);
        CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
        for (int r = 0; r < R * 3; ++r) {
            auto a = clk::now();
            for (int i = 0; i < 16; ++i) cudaGraphLaunch(ge, s);
            cudaStreamSynchronize(s);
            t.push_back(us(a, clk::now()) / 16);
        }
        printf("16 queued steps (24 kernels), each: %8.2f us\n", median(t)); t.clear();
    }

    // 5. Measured read bandwidth over 8 GiB.
    {
        const size_t bytes = 8ULL << 30, words = bytes / 8;
        unsigned long long *src, *out; CK(cudaMalloc(&src, bytes)); CK(cudaMalloc(&out, 8));
        CK(cudaMemset(src, 1, bytes));
        for (int threads_per_block : {256, 1024}) for (int blocks : {170 * 4, 170 * 16, 170 * 64}) {
            size_t per = words / ((size_t)blocks * threads_per_block);
            sweep<<<blocks, threads_per_block, 0, s>>>(src, out, per); cudaStreamSynchronize(s);
            for (int r = 0; r < 7; ++r) {
                auto a = clk::now();
                sweep<<<blocks, threads_per_block, 0, s>>>(src, out, per);
                cudaStreamSynchronize(s);
                t.push_back(us(a, clk::now()));
            }
            double gb = (double)per * blocks * threads_per_block * 8 / 1e9;
            printf("per-thread %5d blocks x %4d:      %8.1f GB/s\n", blocks, threads_per_block, gb / (median(t) * 1e-6)); t.clear();
        }
        for (int threads_per_block : {128, 256, 512}) for (int blocks : {170, 170 * 2, 170 * 4, 170 * 16}) {
            size_t per_block = (bytes / 16) / blocks;
            sweep_coalesced<<<blocks, threads_per_block, 0, s>>>((const uint4 *)src, out, per_block); cudaStreamSynchronize(s);
            for (int r = 0; r < 7; ++r) {
                auto a = clk::now();
                sweep_coalesced<<<blocks, threads_per_block, 0, s>>>((const uint4 *)src, out, per_block);
                cudaStreamSynchronize(s);
                t.push_back(us(a, clk::now()));
            }
            double gb = (double)per_block * blocks * 16 / 1e9;
            printf("coalesced %6d blocks x %4d:      %8.1f GB/s\n", blocks, threads_per_block, gb / (median(t) * 1e-6)); t.clear();
        }
    }
    return 0;
}
