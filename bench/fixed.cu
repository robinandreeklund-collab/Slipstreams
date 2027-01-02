// Fixed-cost microbenchmark: what a matvec kernel costs before it reads a single weight.
// Replays a CUDA graph of 96 kernels (the number of layer matvecs in one decode step) for each case.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

__global__ void k_empty(const float *x, float *y) {}

// Input vector to shared memory + group sums + per-row epilogue (no weight stream).
template <int K, int R, int SL, int NORM>
__global__ void k_prologue(const float *x, const float *r, const float *w, float *h_out, float *y, int N) {
    __shared__ float xs[K];
    __shared__ float gs[K / 64];
    __shared__ float part[SL * R];
    __shared__ float aux[1];
    const int BD = R * SL, lane = threadIdx.x & 31;
    if (!NORM) {
        for (int i = threadIdx.x; i < K; i += BD) xs[i] = x[i];
    } else {
        for (int i = threadIdx.x; i < K; i += BD) xs[i] = x[i] + r[i];
        __syncthreads();
        if (threadIdx.x < 32) {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int i = lane; i < K; i += 128) {
                s0 = fmaf(xs[i], xs[i], s0); s1 = fmaf(xs[i + 32], xs[i + 32], s1);
                s2 = fmaf(xs[i + 64], xs[i + 64], s2); s3 = fmaf(xs[i + 96], xs[i + 96], s3);
            }
            float ss = (s0 + s1) + (s2 + s3);
            for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
            if (lane == 0) aux[0] = 1.0f / sqrtf(ss / K + 1e-6f);
        }
        __syncthreads();
        const float inv = aux[0];
        for (int i = threadIdx.x; i < K; i += BD) {
            const float v = xs[i];
            if (blockIdx.x == 0) h_out[i] = v;
            xs[i] = w[i] * (v * inv);
        }
    }
    __syncthreads();
    for (int g = threadIdx.x; g < K / 64; g += BD) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int i = 0; i < 64; i += 4) { s0 += xs[g * 64 + i]; s1 += xs[g * 64 + i + 1]; s2 += xs[g * 64 + i + 2]; s3 += xs[g * 64 + i + 3]; }
        gs[g] = (s0 + s1) + (s2 + s3);
    }
    __syncthreads();
    const int row = threadIdx.x % R, sl = threadIdx.x / R, n = blockIdx.x * R + row;
    part[sl * R + row] = xs[(sl * 37 + row) % K] + gs[sl % (K / 64)];
    __syncthreads();
    if (sl == 0 && n < N) {
        float sum = 0;
        for (int i = 0; i < SL; ++i) sum += part[i * R + row];
        y[n] = sum;
    }
}

int main() {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    float *x, *r, *w, *h, *y;
    for (float **p : {&x, &r, &w, &h, &y}) { CK(cudaMalloc(p, 16384 * 4)); CK(cudaMemset(*p, 0, 16384 * 4)); }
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
        printf("%-58s %6.2f us per kernel\n", name, t[10]);
    };
    run("empty, 1 block x 32 threads", [&] { k_empty<<<1, 32, 0, s>>>(x, y); });
    run("empty, 257 blocks x 256 threads", [&] { k_empty<<<257, 256, 0, s>>>(x, y); });
    run("empty, 384 blocks x 256 threads", [&] { k_empty<<<384, 256, 0, s>>>(x, y); });
    run("empty, 64 blocks x 1024 threads", [&] { k_empty<<<64, 1024, 0, s>>>(x, y); });
    run("prologue K=2048, 257 x 256 (in)", [&] { k_prologue<2048, 32, 8, 0><<<257, 256, 0, s>>>(x, r, w, h, y, 8224); });
    run("prologue + norm K=2048, 257 x 256 (in, fused norm)", [&] { k_prologue<2048, 32, 8, 1><<<257, 256, 0, s>>>(x, r, w, h, y, 8224); });
    run("prologue + norm K=2048, 384 x 256 (gate+up, fused norm)", [&] { k_prologue<2048, 32, 8, 1><<<384, 256, 0, s>>>(x, r, w, h, y, 12288); });
    run("prologue K=2048, 128 x 512 (out)", [&] { k_prologue<2048, 16, 32, 0><<<128, 512, 0, s>>>(x, r, w, h, y, 2048); });
    run("prologue K=6144, 64 x 1024 (down)", [&] { k_prologue<6144, 32, 32, 0><<<64, 1024, 0, s>>>(x, r, w, h, y, 2048); });
    return 0;
}
