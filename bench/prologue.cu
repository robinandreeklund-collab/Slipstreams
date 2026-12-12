// Prologue breakdown: which part of the per-block input stage costs the time.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

// PARTS bit 0: scalar x load, bit 1: float4 x load, bit 2: group sums, bit 3: slice combine epilogue,
// bit 4: read x straight from global in the "hot loop" position instead of shared memory (no prologue at all).
template <int K, int R, int SL, int PARTS>
__global__ void k_p(const float *x, float *y, int N) {
    __shared__ float xs[K];
    __shared__ float gs[K / 64];
    __shared__ float part[SL * R];
    const int BD = R * SL;
    const int row = threadIdx.x % R, sl = threadIdx.x / R, n = blockIdx.x * R + row;
    float acc = 0;
    if (PARTS & 1) { for (int i = threadIdx.x; i < K; i += BD) xs[i] = x[i]; __syncthreads(); }
    if (PARTS & 2) {
        for (int i = threadIdx.x; i < K / 4; i += BD) ((float4 *)xs)[i] = ((const float4 *)x)[i];
        __syncthreads();
    }
    if (PARTS & 4) {
        for (int g = threadIdx.x; g < K / 64; g += BD) {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int i = 0; i < 64; i += 4) { s0 += xs[g * 64 + i]; s1 += xs[g * 64 + i + 1]; s2 += xs[g * 64 + i + 2]; s3 += xs[g * 64 + i + 3]; }
            gs[g] = (s0 + s1) + (s2 + s3);
        }
        __syncthreads();
        acc = gs[sl % (K / 64)];
    }
    if (PARTS & 16) {
        const float4 *x4 = (const float4 *)x + sl * (K / 4 / SL);
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int i = 0; i < K / 4 / SL; ++i) { const float4 v = x4[i]; s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w; }
        acc = (s0 + s1) + (s2 + s3);
    }
    if (PARTS & 8) {
        part[sl * R + row] = acc;
        __syncthreads();
        if (sl == 0 && n < N) {
            float sum = 0;
            for (int i = 0; i < SL; ++i) sum += part[i * R + row];
            y[n] = sum;
        }
    } else if (sl == 0 && n < N) y[n] = acc + xs[row];
}

int main() {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    float *x, *y;
    for (float **p : {&x, &y}) { CK(cudaMalloc(p, 16384 * 4)); CK(cudaMemset(*p, 0, 16384 * 4)); }
    auto run = [&](const char *name, auto launch) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < 96; ++i) launch();
        CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
        for (int i = 0; i < 20; ++i) cudaGraphLaunch(ge, s);
        CK(cudaStreamSynchronize(s));
        std::vector<double> t;
        for (int k = 0; k < 21; ++k) {
            auto a = std::chrono::steady_clock::now();
            for (int i = 0; i < 20; ++i) cudaGraphLaunch(ge, s);
            CK(cudaStreamSynchronize(s));
            t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / (20.0 * 96));
        }
        std::sort(t.begin(), t.end());
        printf("%-64s %6.2f us per kernel\n", name, t[10]);
    };
#define CASE(K, R, SL, P, NB, N, label) run(label, [&] { k_p<K, R, SL, P><<<NB, R * SL, 0, s>>>(x, y, N); })
    CASE(2048, 32, 8, 0, 257, 8224, "in: nothing (one store per row)");
    CASE(2048, 32, 8, 1, 257, 8224, "in: scalar x load");
    CASE(2048, 32, 8, 2, 257, 8224, "in: float4 x load");
    CASE(2048, 32, 8, 6, 257, 8224, "in: float4 x load + group sums");
    CASE(2048, 32, 8, 10, 257, 8224, "in: float4 x load + combine");
    CASE(2048, 32, 8, 14, 257, 8224, "in: float4 x load + group sums + combine");
    CASE(2048, 32, 8, 24, 257, 8224, "in: x read from global in the loop + combine (no prologue)");
    CASE(2048, 32, 8, 16, 257, 8224, "in: x read from global in the loop, no combine");
    CASE(6144, 32, 32, 2, 64, 2048, "down: float4 x load");
    CASE(6144, 32, 32, 14, 64, 2048, "down: float4 x load + group sums + combine");
    CASE(6144, 32, 32, 24, 64, 2048, "down: x read from global in the loop + combine (no prologue)");
    return 0;
}
