// Programmatic Dependent Launch (PDL) test: does letting the next kernel start early remove launch latency
// from a serial chain of short kernels? Chain of 96 kernels in a CUDA graph, each reads the previous output.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

// PDL = 0: plain. PDL = 1: allow the dependent kernel to launch as soon as this one has started, and wait for
// the previous kernel's results before reading them.
template <int PDL>
__global__ void k_stage(const float *x, float *y, int N) {
    __shared__ __align__(16) float xs[2048];
    if (PDL) { cudaTriggerProgrammaticLaunchCompletion(); cudaGridDependencySynchronize(); }
    for (int i = threadIdx.x; i < 512; i += blockDim.x) ((float4 *)xs)[i] = ((const float4 *)x)[i];
    __syncthreads();
    const int n = blockIdx.x * 32 + (threadIdx.x & 31);
    if (threadIdx.x < 32 && n < N) y[n] = xs[n & 2047] + 1.0f;
}

int main() {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    float *a, *b;
    for (float **p : {&a, &b}) { CK(cudaMalloc(p, 16384 * 4)); CK(cudaMemset(*p, 0, 16384 * 4)); }
    auto run = [&](const char *name, int pdl) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < 96; ++i) {
            const float *x = (i & 1) ? b : a; float *y = (i & 1) ? a : b;
            if (!pdl) k_stage<0><<<257, 256, 0, s>>>(x, y, 8224);
            else {
                cudaLaunchConfig_t cfg = {};
                cfg.gridDim = dim3(257); cfg.blockDim = dim3(256); cfg.dynamicSmemBytes = 0; cfg.stream = s;
                cudaLaunchAttribute attr[1];
                attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
                attr[0].val.programmaticStreamSerializationAllowed = 1;
                cfg.attrs = attr; cfg.numAttrs = 1;
                CK(cudaLaunchKernelEx(&cfg, k_stage<1>, x, y, 8224));
            }
        }
        CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
        for (int i = 0; i < 20; ++i) cudaGraphLaunch(ge, s);
        CK(cudaStreamSynchronize(s));
        std::vector<double> t;
        for (int k = 0; k < 21; ++k) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 20; ++i) cudaGraphLaunch(ge, s);
            CK(cudaStreamSynchronize(s));
            t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / (20.0 * 96));
        }
        std::sort(t.begin(), t.end());
        std::vector<float> h(8); CK(cudaMemcpy(h.data(), a, 32, cudaMemcpyDeviceToHost));
        printf("%-28s %6.2f us per kernel   (a[0] = %.0f)\n", name, t[10], h[0]);
    };
    run("plain chain", 0);
    run("PDL chain", 1);
    run("plain chain", 0);
    run("PDL chain", 1);
    return 0;
}
