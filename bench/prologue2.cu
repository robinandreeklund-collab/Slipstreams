// Cost of the matvec input stage (prologue) alone, per kernel, for the variants the engine uses.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
__device__ __forceinline__ float bf16r(float x) { unsigned u = __float_as_uint(x); u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u; return __uint_as_float(u); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ void two_sum(float &hi, float &lo, float a, float b) {
    const float t = hi + a, bb = t - hi;
    lo += ((hi - (t - bb)) + (a - bb)) + b;
    hi = t;
}
__device__ __forceinline__ float norm_mul(float w, float v, float ih, float il) {
    const float p = v * ih;
    const float e1 = fmaf(v, ih, -p) + v * il;
    const float q = w * p;
    const float e2 = fmaf(w, p, -q) + w * e1;
    return bf16r(q + e2);
}
// PRO: 0 copy; 1 residual + norm as in the engine; 2 same with the fp64 sqrt/divide replaced by fp32 (wrong
// rounding, timing only); 3 pass 1 only; 4 silu * up; 5 norm, plain fp32 sum and multiply (timing only);
// 6 residual add + copy only (no norm).
template <int K, int BD, int PRO>
__global__ void k_pro(const float *x, const float *r, const float *w, float *h_out, float *y) {
    __shared__ __align__(16) float xs[K];
    __shared__ float part[64], aux[32];
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, NW = BD / 32;
    float4 *xs4 = (float4 *)xs;
    if (PRO == 0) {
        for (int i = threadIdx.x; i < K / 4; i += BD) xs4[i] = ((const float4 *)x)[i];
    } else if (PRO == 4) {
        for (int i = threadIdx.x; i < K / 4; i += BD) {
            const float4 g = ((const float4 *)x)[i], u = ((const float4 *)(x + K))[i];
            xs4[i] = make_float4(bf16r(silu(g.x) * u.x), bf16r(silu(g.y) * u.y), bf16r(silu(g.z) * u.z), bf16r(silu(g.w) * u.w));
        }
    } else if (PRO == 6) {
        for (int i = threadIdx.x; i < K / 4; i += BD) {
            float4 v = ((const float4 *)x)[i]; const float4 q = ((const float4 *)r)[i];
            v.x = bf16r(v.x + q.x); v.y = bf16r(v.y + q.y); v.z = bf16r(v.z + q.z); v.w = bf16r(v.w + q.w);
            xs4[i] = v;
        }
    } else if (PRO == 5) {
        float ss = 0;
        for (int i = threadIdx.x; i < K / 4; i += BD) {
            float4 v = ((const float4 *)x)[i]; const float4 q = ((const float4 *)r)[i];
            v.x = bf16r(v.x + q.x); v.y = bf16r(v.y + q.y); v.z = bf16r(v.z + q.z); v.w = bf16r(v.w + q.w);
            xs4[i] = v;
            ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        if (lane == 0) aux[warp] = ss;
        __syncthreads();
        float tot = 0;
        for (int i = 0; i < NW; ++i) tot += aux[i];
        const float inv = rsqrtf(tot / K + 1e-6f);
        for (int i = threadIdx.x; i < K / 4; i += BD) {
            float4 v = xs4[i]; const float4 ww = ((const float4 *)w)[i];
            xs4[i] = make_float4(bf16r(ww.x * (v.x * inv)), bf16r(ww.y * (v.y * inv)), bf16r(ww.z * (v.z * inv)), bf16r(ww.w * (v.w * inv)));
        }
    } else {
        float hi = 0, lo = 0;
        for (int i = threadIdx.x; i < K / 4; i += BD) {
            float4 v = ((const float4 *)x)[i];
            const float4 q = ((const float4 *)r)[i];
            v.x = bf16r(v.x + q.x); v.y = bf16r(v.y + q.y); v.z = bf16r(v.z + q.z); v.w = bf16r(v.w + q.w);
            xs4[i] = v;
            two_sum(hi, lo, v.x * v.x, 0.0f); two_sum(hi, lo, v.y * v.y, 0.0f);
            two_sum(hi, lo, v.z * v.z, 0.0f); two_sum(hi, lo, v.w * v.w, 0.0f);
        }
        for (int o = 16; o > 0; o >>= 1) two_sum(hi, lo, __shfl_xor_sync(0xffffffffu, hi, o), __shfl_xor_sync(0xffffffffu, lo, o));
        if (lane == 0) { aux[warp] = hi; part[warp] = lo; }
        __syncthreads();
        if (PRO != 3) {
            if (threadIdx.x == 0) {
                if (PRO == 1) {
                    double tot = 0;
                    for (int i = 0; i < NW; ++i) tot += (double)aux[i] + (double)part[i];
                    const double inv = 1.0 / sqrt(tot / K + 1e-6);
                    aux[0] = (float)inv; aux[1] = (float)(inv - (double)(float)inv);
                } else {
                    float tot = 0;
                    for (int i = 0; i < NW; ++i) tot += aux[i] + part[i];
                    aux[0] = rsqrtf(tot / K + 1e-6f); aux[1] = 0;
                }
            }
            __syncthreads();
            const float ih = aux[0], il = aux[1];
            for (int i = threadIdx.x; i < K / 4; i += BD) {
                float4 v = xs4[i];
                if (blockIdx.x == 0) ((float4 *)h_out)[i] = v;
                const float4 ww = ((const float4 *)w)[i];
                v.x = norm_mul(ww.x, v.x, ih, il); v.y = norm_mul(ww.y, v.y, ih, il);
                v.z = norm_mul(ww.z, v.z, ih, il); v.w = norm_mul(ww.w, v.w, ih, il);
                xs4[i] = v;
            }
        }
    }
    __syncthreads();
    if (threadIdx.x < 64) y[blockIdx.x * 64 + threadIdx.x] = xs[threadIdx.x * 7 % K];
}

static cudaStream_t s;
template <class F> static double bench(F launch) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < 64; ++i) launch();
    CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
    for (int i = 0; i < 3; ++i) cudaGraphLaunch(ge, s);
    CK(cudaStreamSynchronize(s));
    std::vector<double> t;
    for (int r = 0; r < 11; ++r) {
        auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < 4; ++i) cudaGraphLaunch(ge, s);
        CK(cudaStreamSynchronize(s));
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / 256.0);
    }
    std::sort(t.begin(), t.end());
    cudaGraphExecDestroy(ge);
    return t[5];
}
int main() {
    CK(cudaStreamCreate(&s));
    float *x, *r, *w, *h, *y;
    CK(cudaMalloc(&x, 16384 * 4)); CK(cudaMalloc(&r, 16384 * 4)); CK(cudaMalloc(&w, 16384 * 4)); CK(cudaMalloc(&h, 16384 * 4)); CK(cudaMalloc(&y, 1 << 20));
    std::vector<float> hx(16384);
    for (int i = 0; i < 16384; ++i) hx[i] = (float)((i * 2654435761u >> 20) % 4096) / 2048.0f - 1.0f;
    CK(cudaMemcpy(x, hx.data(), 65536, cudaMemcpyHostToDevice)); CK(cudaMemcpy(r, hx.data(), 65536, cudaMemcpyHostToDevice)); CK(cudaMemcpy(w, hx.data(), 65536, cudaMemcpyHostToDevice));
    const char *names[] = {"copy", "residual + norm (engine)", "same, fp32 sqrt instead of fp64", "pass 1 only (sum of squares)", "silu * up", "norm, plain fp32", "residual add + copy"};
    printf("%-36s %10s %10s %10s   (us per kernel, 64 kernels in a graph)\n", "K = 2048", "129x256", "192x512", "512x512");
    #define ROW(P) printf("%-36s %10.2f %10.2f %10.2f\n", names[P], \
        bench([&] { k_pro<2048, 256, P><<<129, 256, 0, s>>>(x, r, w, h, y); }), bench([&] { k_pro<2048, 512, P><<<192, 512, 0, s>>>(x, r, w, h, y); }), \
        bench([&] { k_pro<2048, 512, P><<<512, 512, 0, s>>>(x, r, w, h, y); })); fflush(stdout);
    ROW(0) ROW(6) ROW(5) ROW(3) ROW(2) ROW(1)
    printf("%-36s %10s %10s\n", "K = 6144", "128x512", "512x256");
    #define ROW2(P) printf("%-36s %10.2f %10.2f\n", names[P], \
        bench([&] { k_pro<6144, 512, P><<<128, 512, 0, s>>>(x, r, w, h, y); }), bench([&] { k_pro<6144, 256, P><<<512, 256, 0, s>>>(x, r, w, h, y); })); fflush(stdout);
    ROW2(0) ROW2(4)
    return 0;
}
