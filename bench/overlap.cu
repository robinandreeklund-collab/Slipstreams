// Do two kernels on two streams of one process really overlap on this GPU/driver?
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
__global__ void k_spin(int iters, float *out) {
    float a = threadIdx.x;
    for (int i = 0; i < iters; ++i) a = a * 1.0000001f + 0.5f;
    if (threadIdx.x == 0) out[blockIdx.x] = a;
}
int main() {
    cudaStream_t s1, s2; cudaStreamCreate(&s1); cudaStreamCreate(&s2);
    float *o; cudaMalloc(&o, 4096 * 4);
    auto t = [&](bool two) {
        auto a = std::chrono::steady_clock::now();
        k_spin<<<128, 256, 0, s1>>>(2000000, o);
        if (two) k_spin<<<128, 256, 0, s2>>>(2000000, o + 2048);
        cudaStreamSynchronize(s1); cudaStreamSynchronize(s2);
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
    };
    t(false);
    printf("one kernel: %.2f ms, two kernels on two streams: %.2f ms (same => they overlap)\n", t(false), t(true));
    return 0;
}
