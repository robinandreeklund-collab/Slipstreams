// Do blocks of two concurrently running kernels (two streams, one context) share an SM?
// Kernel A: nA blocks of tA threads that spin for a long time. Kernel B: a compute-bound grid launched while A
// is running. B's duration as a function of nA shows how many SMs A takes away from B. A is bounded in time,
// so if B cannot start next to A the measurement shows A's remaining run time instead of hanging.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

__global__ void k_spin(volatile int *stop, float *sink) {
    float a = threadIdx.x;
    for (int k = 0; k < 60000 && !*stop; ++k) { for (int i = 0; i < 64; ++i) a = a * 1.0001f + 0.5f; }   // bounded: about 20 ms
    if (a == 12345.f) sink[0] = a;
}
__global__ void k_work(float *out, int iters) {
    float a = threadIdx.x + blockIdx.x;
    for (int i = 0; i < iters; ++i) a = a * 1.0001f + 0.5f;
    if (threadIdx.x == 0) out[blockIdx.x] = a;
}

int main() {
    cudaStream_t sa, sb; CK(cudaStreamCreate(&sa)); CK(cudaStreamCreate(&sb));
    int *stop; float *sink, *out;
    CK(cudaMalloc(&stop, 4)); CK(cudaMalloc(&sink, 4)); CK(cudaMalloc(&out, 4096 * 4));
    auto work = [&](int blocks, int threads) {
        std::vector<double> t;
        for (int k = 0; k < 5; ++k) {
            CK(cudaStreamSynchronize(sb));
            auto a = std::chrono::steady_clock::now();
            k_work<<<blocks, threads, 0, sb>>>(out, 20000);
            CK(cudaStreamSynchronize(sb));
            t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count() * 1e6);
        }
        std::sort(t.begin(), t.end());
        return t[0];   // fastest: A may end during later repeats
    };
    for (int tB : {256, 1024}) {
        for (int nB : {170, 340}) {
            printf("B = %d blocks x %d threads\n", nB, tB);
            for (int tA : {32, 256}) {
                printf("  A threads %4d:", tA);
                for (int nA : {0, 16, 32, 64, 128, 169, 170, 171, 340, 680}) {
                    int zero = 0, one = 1;
                    CK(cudaMemcpy(stop, &zero, 4, cudaMemcpyHostToDevice));
                    if (nA) k_spin<<<nA, tA, 0, sa>>>(stop, sink);
                    const double us = work(nB, tB);
                    CK(cudaMemcpy(stop, &one, 4, cudaMemcpyHostToDevice));
                    CK(cudaStreamSynchronize(sa));
                    printf("  nA%d=%.0f", nA, us); fflush(stdout);
                }
                printf("  (us)\n");
            }
        }
    }
    return 0;
}
