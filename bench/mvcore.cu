// Matvec core lab: the engine's split-K 4-bit matvec in isolation, with switches for the parts of the kernel, to
// find where the time of one kernel goes. Synthetic weights; "hot" replays one matrix (L2-resident), "cold"
// cycles through enough matrices to exceed L2 (DRAM, as in a real step without the conveyor).
//   mvcore.exe            runs the built-in table
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

__device__ __forceinline__ float bf16v(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }
__device__ __forceinline__ float bf16r(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7fffu + ((u >> 16) & 1u);
    return __uint_as_float(u & 0xffff0000u);
}

// SUMS: 0 group sums in the hot loop, 1 hoisted to a prologue phase, 2 no bias term at all (lower bound).
// XSRC: 0 input copied to shared memory, 1 input read from global memory in the hot loop.
// WORK: 0 prologue and epilogue only, 1 full kernel.
// PIPE: 0 loads inside the group, 1 next group's words requested one group ahead.
template <int K, int R, int SL, int SUMS, int XSRC, int WORK, int PIPE>
__global__ void k_mv(const uint32_t *W, const uint16_t *S, const uint16_t *B, const float *x, float *y, int N) {
    const int BD = R * SL;
    const int row = threadIdx.x % R, sl = threadIdx.x / R;
    const int n = blockIdx.x * R + row;
    const int G = K / 64, g0 = sl * G / SL, g1 = (sl + 1) * G / SL;
    uint32_t cw[8]; uint16_t c_s = 0, c_b = 0;
    if (PIPE && n < N) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) cw[j] = W[(size_t)(g0 * 8 + j) * N + n];
        c_s = S[(size_t)g0 * N + n]; c_b = B[(size_t)g0 * N + n];
    }
    __shared__ __align__(16) float xs_[XSRC ? 4 : K];
    __shared__ float part[SL * R];
    __shared__ float gs4[SUMS == 1 ? K / 16 : 4];
    const float *xs = XSRC ? x : xs_;
    if (!XSRC) {
        for (int i = threadIdx.x; i < K / 4; i += BD) ((float4 *)xs_)[i] = ((const float4 *)x)[i];
        __syncthreads();
    }
    if (SUMS == 1) {
        for (int i = threadIdx.x; i < K / 16; i += BD) {
            const float *xx = xs + (i >> 2) * 64 + (i & 3);
            float a = 0;
            #pragma unroll
            for (int q = 0; q < 16; ++q) a += xx[4 * q];
            gs4[i] = a;
        }
        __syncthreads();
    }
    float acc = 0;
    if (WORK && n < N) {
        for (int g = g0; g < g1; ++g) {
            float p0 = 0, p1 = 0, p2 = 0, p3 = 0, s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            uint32_t nw[8]; uint16_t n_s = 0, n_b = 0;
            if (PIPE) {
                if (g + 1 < g1) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) nw[j] = W[(size_t)((g + 1) * 8 + j) * N + n];
                    n_s = S[(size_t)(g + 1) * N + n]; n_b = B[(size_t)(g + 1) * N + n];
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) cw[j] = W[(size_t)(g * 8 + j) * N + n];
                c_s = S[(size_t)g * N + n]; c_b = B[(size_t)g * N + n];
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t w = cw[j];
                const float *xx = &xs[g * 64 + j * 8];
                if (SUMS == 0) {
                    s0 += xx[0]; s1 += xx[1]; s2 += xx[2]; s3 += xx[3];
                    s0 += xx[4]; s1 += xx[5]; s2 += xx[6]; s3 += xx[7];
                }
                p0 = fmaf((float)(w & 15u), xx[0], p0);
                p1 = fmaf((float)((w >> 4) & 15u), xx[1], p1);
                p2 = fmaf((float)((w >> 8) & 15u), xx[2], p2);
                p3 = fmaf((float)((w >> 12) & 15u), xx[3], p3);
                p0 = fmaf((float)((w >> 16) & 15u), xx[4], p0);
                p1 = fmaf((float)((w >> 20) & 15u), xx[5], p1);
                p2 = fmaf((float)((w >> 24) & 15u), xx[6], p2);
                p3 = fmaf((float)(w >> 28), xx[7], p3);
            }
            if (SUMS == 1) { s0 = gs4[4 * g]; s1 = gs4[4 * g + 1]; s2 = gs4[4 * g + 2]; s3 = gs4[4 * g + 3]; }
            acc = fmaf(bf16v(c_s), (p0 + p1) + (p2 + p3), acc);
            if (SUMS != 2) acc = fmaf(bf16v(c_b), (s0 + s1) + (s2 + s3), acc);
            if (PIPE) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) cw[j] = nw[j];
                c_s = n_s; c_b = n_b;
            }
        }
    }
    part[sl * R + row] = acc;
    __syncthreads();
    if (sl == 0 && n < N) {
        float sum = 0;
        for (int i = 0; i < SL; ++i) sum += part[i * R + row];
        y[n] = bf16r(sum);
    }
}

// Four rows per thread: one 16-byte load brings the words of rows n..n+3 (a warp request carries 512 bytes
// instead of 128), and the input values and group sums are read once for four rows. Per row the arithmetic and
// its order are those of k_mv, so the results are bit-identical.
// X4: 0 scalar shared-memory reads of x, 1 two float4 reads per word.
template <int K, int RQ, int SL, int PIPE, int X4, int ABL = 0>
__global__ void k_mv4(const uint32_t *W, const uint16_t *S, const uint16_t *B, const float *x, float *y, int N) {
    const int BD = RQ * SL;
    const int q = threadIdx.x % RQ, sl = threadIdx.x / RQ;
    const int n = (blockIdx.x * RQ + q) * 4;
    const int G = K / 64, g0 = sl * G / SL, g1 = (sl + 1) * G / SL;
    uint4 cw[8]; uint2 c_s = {0, 0}, c_b = {0, 0};
    if (PIPE && n < N) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) cw[j] = *(const uint4 *)(W + (size_t)(g0 * 8 + j) * N + n);
        c_s = *(const uint2 *)(S + (size_t)g0 * N + n); c_b = *(const uint2 *)(B + (size_t)g0 * N + n);
    }
    __shared__ __align__(16) float xs[K];
    __shared__ float4 part[SL * RQ];
    for (int i = threadIdx.x; i < K / 4; i += BD) ((float4 *)xs)[i] = ((const float4 *)x)[i];
    __syncthreads();
    float4 acc = {0, 0, 0, 0};
    if (n < N) {
        for (int g = g0; g < g1; ++g) {
            float p[4][4] = {}, s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            uint4 nw[8]; uint2 n_s = {0, 0}, n_b = {0, 0};
            if (PIPE) {
                if (g + 1 < g1) {
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) nw[j] = *(const uint4 *)(W + (size_t)((g + 1) * 8 + j) * N + n);
                    n_s = *(const uint2 *)(S + (size_t)(g + 1) * N + n); n_b = *(const uint2 *)(B + (size_t)(g + 1) * N + n);
                }
            } else if (ABL & 1) {
                uint32_t z = 0x9e3779b9u * (threadIdx.x + g + 1);
                #pragma unroll
                for (int j = 0; j < 8; ++j) { z = z * 1664525u + 1013904223u; cw[j] = make_uint4(z, z ^ 0x5bd1e995u, z * 3u, ~z); }
                c_s = make_uint2(0x3c003c00u, 0x3c003c00u); c_b = c_s;
            } else {
                #pragma unroll
                for (int j = 0; j < 8; ++j) cw[j] = *(const uint4 *)(W + (size_t)(g * 8 + j) * N + n);
                c_s = *(const uint2 *)(S + (size_t)g * N + n); c_b = *(const uint2 *)(B + (size_t)g * N + n);
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                float x0, x1, x2, x3, x4, x5, x6, x7;
                if (ABL & 2) {
                    x0 = 0.5f + j; x1 = -0.25f; x2 = 1.5f; x3 = 0.75f; x4 = -1.25f; x5 = 0.125f + g; x6 = 2.0f; x7 = -0.5f;
                } else if (X4) {
                    const float4 a = ((const float4 *)xs)[g * 16 + j * 2], b = ((const float4 *)xs)[g * 16 + j * 2 + 1];
                    x0 = a.x; x1 = a.y; x2 = a.z; x3 = a.w; x4 = b.x; x5 = b.y; x6 = b.z; x7 = b.w;
                } else {
                    const float *xx = &xs[g * 64 + j * 8];
                    x0 = xx[0]; x1 = xx[1]; x2 = xx[2]; x3 = xx[3]; x4 = xx[4]; x5 = xx[5]; x6 = xx[6]; x7 = xx[7];
                }
                s0 += x0; s1 += x1; s2 += x2; s3 += x3;
                s0 += x4; s1 += x5; s2 += x6; s3 += x7;
                const uint32_t wr[4] = {cw[j].x, cw[j].y, cw[j].z, cw[j].w};
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint32_t w = wr[r];
                    p[r][0] = fmaf((float)(w & 15u), x0, p[r][0]);
                    p[r][1] = fmaf((float)((w >> 4) & 15u), x1, p[r][1]);
                    p[r][2] = fmaf((float)((w >> 8) & 15u), x2, p[r][2]);
                    p[r][3] = fmaf((float)((w >> 12) & 15u), x3, p[r][3]);
                    p[r][0] = fmaf((float)((w >> 16) & 15u), x4, p[r][0]);
                    p[r][1] = fmaf((float)((w >> 20) & 15u), x5, p[r][1]);
                    p[r][2] = fmaf((float)((w >> 24) & 15u), x6, p[r][2]);
                    p[r][3] = fmaf((float)(w >> 28), x7, p[r][3]);
                }
            }
            const float gs = (s0 + s1) + (s2 + s3);
            acc.x = fmaf(bf16v((uint16_t)(c_s.x & 0xffffu)), (p[0][0] + p[0][1]) + (p[0][2] + p[0][3]), acc.x);
            acc.x = fmaf(bf16v((uint16_t)(c_b.x & 0xffffu)), gs, acc.x);
            acc.y = fmaf(bf16v((uint16_t)(c_s.x >> 16)), (p[1][0] + p[1][1]) + (p[1][2] + p[1][3]), acc.y);
            acc.y = fmaf(bf16v((uint16_t)(c_b.x >> 16)), gs, acc.y);
            acc.z = fmaf(bf16v((uint16_t)(c_s.y & 0xffffu)), (p[2][0] + p[2][1]) + (p[2][2] + p[2][3]), acc.z);
            acc.z = fmaf(bf16v((uint16_t)(c_b.y & 0xffffu)), gs, acc.z);
            acc.w = fmaf(bf16v((uint16_t)(c_s.y >> 16)), (p[3][0] + p[3][1]) + (p[3][2] + p[3][3]), acc.w);
            acc.w = fmaf(bf16v((uint16_t)(c_b.y >> 16)), gs, acc.w);
            if (PIPE) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) cw[j] = nw[j];
                c_s = n_s; c_b = n_b;
            }
        }
    }
    part[sl * RQ + q] = acc;
    __syncthreads();
    if (sl == 0 && n < N) {
        float4 sum = {0, 0, 0, 0};
        for (int i = 0; i < SL; ++i) { const float4 v = part[i * RQ + q]; sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w; }
        *(float4 *)(y + n) = make_float4(bf16r(sum.x), bf16r(sum.y), bf16r(sum.z), bf16r(sum.w));
    }
}

__global__ void k_empty(float *y) { if (threadIdx.x == 1000) y[0] = 0; }

struct Mat { uint32_t *W; uint16_t *S, *B; };
static cudaStream_t s;
static float *x, *y;
static std::vector<Mat> mats;

template <class F> static double bench(int count, F launch) {
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < count; ++i) launch(i);
    CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
    for (int i = 0; i < 3; ++i) cudaGraphLaunch(ge, s);
    CK(cudaStreamSynchronize(s));
    std::vector<double> t;
    for (int r = 0; r < 11; ++r) {
        auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < 4; ++i) cudaGraphLaunch(ge, s);
        CK(cudaStreamSynchronize(s));
        t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / (4.0 * count));
    }
    std::sort(t.begin(), t.end());
    cudaGraphExecDestroy(ge);
    return t[t.size() / 2];
}

template <int K, int R, int SL, int SUMS, int XSRC, int WORK, int PIPE>
static void run(const char *name, int N, int nm) {
    // hot: the same matrix 64 times; cold: nm different matrices
    const double hot = bench(64, [&](int) { k_mv<K, R, SL, SUMS, XSRC, WORK, PIPE><<<(N + R - 1) / R, R * SL, 0, s>>>(mats[0].W, mats[0].S, mats[0].B, x, y, N); });
    const double cold = bench(nm, [&](int i) { k_mv<K, R, SL, SUMS, XSRC, WORK, PIPE><<<(N + R - 1) / R, R * SL, 0, s>>>(mats[i].W, mats[i].S, mats[i].B, x, y, N); });
    std::vector<float> out(8);
    CK(cudaMemcpy(out.data(), y, 8 * sizeof(float), cudaMemcpyDeviceToHost));
    printf("  %-44s hot %6.2f us   cold %6.2f us   y[0..2] %g %g %g\n", name, hot, cold, out[0], out[1], out[2]);
    fflush(stdout);
}

template <int K, int RQ, int SL, int PIPE, int X4, int ABL = 0>
static void run4(const char *name, int N, int nm) {
    const int grid = (N / 4 + RQ - 1) / RQ;
    const double hot = bench(64, [&](int) { k_mv4<K, RQ, SL, PIPE, X4, ABL><<<grid, RQ * SL, 0, s>>>(mats[0].W, mats[0].S, mats[0].B, x, y, N); });
    const double cold = bench(nm, [&](int i) { k_mv4<K, RQ, SL, PIPE, X4, ABL><<<grid, RQ * SL, 0, s>>>(mats[i].W, mats[i].S, mats[i].B, x, y, N); });
    std::vector<float> out(8);
    CK(cudaMemcpy(out.data(), y, 8 * sizeof(float), cudaMemcpyDeviceToHost));
    printf("  %-44s hot %6.2f us   cold %6.2f us   y[0..2] %g %g %g\n", name, hot, cold, out[0], out[1], out[2]);
    fflush(stdout);
}

template <int K> static void shape(const char *name, int N, int nm) {
    const size_t nw = (size_t)(K / 8) * N, ns = (size_t)(K / 64) * N;
    mats.clear();
    std::vector<uint32_t> hw(nw); std::vector<uint16_t> hs(ns), hb(ns);
    uint32_t seed = 12345;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
    for (int m = 0; m < nm; ++m) {
        Mat a;
        CK(cudaMalloc(&a.W, nw * 4)); CK(cudaMalloc(&a.S, ns * 2)); CK(cudaMalloc(&a.B, ns * 2));
        for (auto &v : hw) v = rnd() ^ (rnd() >> 16);
        for (auto &v : hs) v = (uint16_t)(0x3c00 + (rnd() >> 24));       // small positive bf16
        for (auto &v : hb) v = (uint16_t)(0xbe00 + (rnd() >> 24));       // small negative bf16
        CK(cudaMemcpy(a.W, hw.data(), nw * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(a.S, hs.data(), ns * 2, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(a.B, hb.data(), ns * 2, cudaMemcpyHostToDevice));
        mats.push_back(a);
    }
    std::vector<float> hx(K);
    for (auto &v : hx) v = (float)((int)(rnd() >> 20) - 2048) / 4096.0f;
    CK(cudaMemcpy(x, hx.data(), K * sizeof(float), cudaMemcpyHostToDevice));
    const double mb = (double)N * K * (0.5 + 4.0 / 64) / 1e6;
    printf("%s: %d x %d, %.2f MB, DRAM floor %.2f us, %d matrices for cold\n", name, N, K, mb, mb / 1.6, nm);
    run<K, 64, 4, 0, 0, 1, 1>("64x4 engine (smem x, in-loop sums, pipe)", N, nm);
    run4<K, 16, 32, 0, 0>("4 rows/thread 16x32 (512 thr)", N, nm);
    run4<K, 16, 32, 1, 0>("  16x32, weights requested first", N, nm);
    run4<K, 8, 32, 0, 0>("4 rows/thread 8x32 (256 thr)", N, nm);
    run4<K, 8, 32, 1, 0>("  8x32, weights requested first", N, nm);
    run4<K, 16, 16, 0, 0>("4 rows/thread 16x16 (256 thr)", N, nm);
    run4<K, 16, 16, 1, 0>("  16x16, requested first + pipelined", N, nm);
    for (Mat &a : mats) { cudaFree(a.W); cudaFree(a.S); cudaFree(a.B); }
}

int main() {
    CK(cudaStreamCreate(&s));
    CK(cudaMalloc(&x, 8192 * sizeof(float))); CK(cudaMalloc(&y, 16384 * sizeof(float)));
    printf("empty kernel in a graph: %.2f us\n", bench(64, [&](int) { k_empty<<<1, 32, 0, s>>>(y); }));
    printf("empty kernel, 129 blocks x 256: %.2f us\n", bench(64, [&](int) { k_empty<<<129, 256, 0, s>>>(y); }));
    shape<2048>("in", 8224, 16);
    shape<2048>("gate+up", 12288, 12);
    shape<6144>("down", 2048, 20);
    shape<2048>("out", 2048, 60);
    return 0;
}
