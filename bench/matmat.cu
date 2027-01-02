// Phase 4: the shared-weight matrix product, y[stream] = W x[stream] for many streams with one read of W.
// bf16 tensor cores (mma m16n8k16, fp32 accumulators). The A fragment is built straight from the packed nibbles:
// the bf16 word 0x4180 | n << 3 is exactly 16 + n, so a tile gives 16 * sum(x) + sum(n * x), and the group sum of x
// (needed for the bias anyway) takes the 16 * sum(x) out again. Same weight format as the engine:
// W [K/8][N] (8 nibbles per word, low first), S and B [K/64][N] bf16; row = S * sum(n * x) + B * sum(x) per group.
// x comes straight from global memory (bf16 bits, [stream][K]): the 16 streams of a tile region stay in the SM's L1,
// and no block-wide copy or shared-memory limit is involved.
// Checks against float64 on the CPU, then sweeps warps per block and RS for the engine's five matrix shapes.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

__device__ __forceinline__ void mma_bf16(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    float d0, d1, d2, d3;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
    c[0] = d0; c[1] = d1; c[2] = d2; c[3] = d3;
}
__device__ __forceinline__ uint32_t frag(uint32_t word, int t) {   // one byte = two nibbles -> two bf16 values 16 + n
    const uint32_t b = (word >> (8 * t)) & 0xffu;
    return 0x41804180u | ((b & 15u) << 3) | ((b >> 4) << 19);
}
__device__ __forceinline__ float bf16v(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

// Grid: (row blocks) x (stream groups of 16), the stream groups of one row block adjacent so that they share the
// weights while those are in L2. A block has RW row sets of 16 rows and SL slices of K: warp (row set, slice) runs
// the groups of its slice, the slices are added in order through shared memory. Without slices a warp walks all of
// K in one serial chain (23 us for K = 2048, whatever the matrix size) and the card stays almost empty.
// xb [streams][K] bf16 bits, gs [streams][K/64], y [streams][N].
__global__ void k_mm(const uint32_t *W, const uint16_t *S, const uint16_t *Bq, const uint16_t *xb, const float *gs,
                     float *y, int N, int K, int nsg, int RW, int SL, int xstride, int wmode) {
    extern __shared__ float part[];                          // [RW][SL][32 lanes][8]
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int rw = warp / SL, sl = warp % SL, rb = blockIdx.x / nsg, sg = blockIdx.x % nsg, G = K / 64;
    const int row0 = (rb * RW + rw) * 16;
    const bool live = row0 < N;
    xb += (size_t)sg * 16 * xstride; gs += (size_t)sg * 16 * G; y += (size_t)sg * 16 * N;
    if (wmode & 2) {                                         // x of the block's 16 streams into shared memory
        uint32_t *sx = (uint32_t *)(part + (size_t)RW * SL * 256);
        const uint32_t *gx = (const uint32_t *)xb;
        for (int i = threadIdx.x; i < 8 * K; i += blockDim.x) sx[i] = gx[i];
        __syncthreads();
        xb = (const uint16_t *)sx;
    }
    const int ra = min(row0 + g, N - 1), rc = min(row0 + g + 8, N - 1);   // the lane's two rows, clamped for the loads
    float tot[2][4] = {};
    if (live) for (int grp = sl * G / SL; grp < (sl + 1) * G / SL; ++grp) {
        float c[2][4] = {};
        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const size_t j = (size_t)(grp * 8 + tile * 2) * N;
            const uint16_t *x0 = xb + (size_t)g * xstride + grp * 64 + tile * 16 + 2 * t, *x1 = x0 + (size_t)8 * xstride;
            uint32_t a0, a1, a2, a3;
            if (wmode & 1) { a0 = frag((uint32_t)j + ra, t); a1 = frag((uint32_t)j + rc, t); a2 = a0 ^ 0x80008u; a3 = a1 ^ 0x100010u; }
            else { a0 = frag(W[j + ra], t); a1 = frag(W[j + rc], t); a2 = frag(W[j + N + ra], t); a3 = frag(W[j + N + rc], t); }
            mma_bf16(c[0], a0, a1, a2, a3, *(const uint32_t *)x0, *(const uint32_t *)(x0 + 8));
            mma_bf16(c[1], a0, a1, a2, a3, *(const uint32_t *)x1, *(const uint32_t *)(x1 + 8));
        }
        // c0, c1: row g, streams 2t and 2t + 1; c2, c3: row g + 8.
        const float sa = bf16v(S[(size_t)grp * N + ra]), ba = bf16v(Bq[(size_t)grp * N + ra]);
        const float sc = bf16v(S[(size_t)grp * N + rc]), bc = bf16v(Bq[(size_t)grp * N + rc]);
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            const float g0 = gs[(s * 8 + 2 * t) * G + grp], g1 = gs[(s * 8 + 2 * t + 1) * G + grp];
            tot[s][0] = fmaf(ba, g0, fmaf(sa, c[s][0] - 16.0f * g0, tot[s][0]));
            tot[s][1] = fmaf(ba, g1, fmaf(sa, c[s][1] - 16.0f * g1, tot[s][1]));
            tot[s][2] = fmaf(bc, g0, fmaf(sc, c[s][2] - 16.0f * g0, tot[s][2]));
            tot[s][3] = fmaf(bc, g1, fmaf(sc, c[s][3] - 16.0f * g1, tot[s][3]));
        }
    }
    float *mine = part + ((size_t)(rw * SL + sl) * 32 + lane) * 8;
    #pragma unroll
    for (int i = 0; i < 8; ++i) mine[i] = tot[i >> 2][i & 3];
    __syncthreads();
    if (sl == 0 && live) {
        float sum[8] = {};
        for (int q = 0; q < SL; ++q) {
            const float *o = part + ((size_t)(rw * SL + q) * 32 + lane) * 8;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sum[i] += o[i];
        }
        const int r0 = row0 + g, r1 = r0 + 8;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            float *ys = y + (size_t)(s * 8 + 2 * t) * N;
            if (r0 < N) { ys[r0] = sum[s * 4]; ys[N + r0] = sum[s * 4 + 1]; }
            if (r1 < N) { ys[r1] = sum[s * 4 + 2]; ys[N + r1] = sum[s * 4 + 3]; }
        }
    }
}

// Second form: a warp converts its weight words once and uses them for NO octets of streams (NO mma per tile),
// so the loads and the nibble conversion are shared by all streams instead of repeated per group of 16.
// Grid: (row blocks) x (stream groups of 8 * NO).
template <int NO>
__global__ void k_mm2(const uint32_t *W, const uint16_t *S, const uint16_t *Bq, const uint16_t *xb, const float *gs,
                      float *y, int N, int K, int nsg, int RW, int SL) {
    extern __shared__ float part[];                          // [RW][SL][32 lanes][4 * NO]
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int rw = warp / SL, sl = warp % SL, rb = blockIdx.x / nsg, sg = blockIdx.x % nsg, G = K / 64;
    const int row0 = (rb * RW + rw) * 16;
    const bool live = row0 < N;
    xb += (size_t)sg * 8 * NO * K; gs += (size_t)sg * 8 * NO * G; y += (size_t)sg * 8 * NO * N;
    const int ra = min(row0 + g, N - 1), rc = min(row0 + g + 8, N - 1);
    float tot[NO][4] = {};
    if (live) for (int grp = sl * G / SL; grp < (sl + 1) * G / SL; ++grp) {
        float c[NO][4] = {};
        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const size_t j = (size_t)(grp * 8 + tile * 2) * N;
            const uint32_t a0 = frag(W[j + ra], t), a1 = frag(W[j + rc], t), a2 = frag(W[j + N + ra], t), a3 = frag(W[j + N + rc], t);
            const uint16_t *x0 = xb + (size_t)g * K + grp * 64 + tile * 16 + 2 * t;
            #pragma unroll
            for (int o = 0; o < NO; ++o) {
                const uint16_t *xo = x0 + (size_t)o * 8 * K;
                mma_bf16(c[o], a0, a1, a2, a3, *(const uint32_t *)xo, *(const uint32_t *)(xo + 8));
            }
        }
        const float sa = bf16v(S[(size_t)grp * N + ra]), ba = bf16v(Bq[(size_t)grp * N + ra]);
        const float sc = bf16v(S[(size_t)grp * N + rc]), bc = bf16v(Bq[(size_t)grp * N + rc]);
        #pragma unroll
        for (int o = 0; o < NO; ++o) {
            const float g0 = gs[(o * 8 + 2 * t) * G + grp], g1 = gs[(o * 8 + 2 * t + 1) * G + grp];
            tot[o][0] = fmaf(ba, g0, fmaf(sa, c[o][0] - 16.0f * g0, tot[o][0]));
            tot[o][1] = fmaf(ba, g1, fmaf(sa, c[o][1] - 16.0f * g1, tot[o][1]));
            tot[o][2] = fmaf(bc, g0, fmaf(sc, c[o][2] - 16.0f * g0, tot[o][2]));
            tot[o][3] = fmaf(bc, g1, fmaf(sc, c[o][3] - 16.0f * g1, tot[o][3]));
        }
    }
    float *mine = part + ((size_t)(rw * SL + sl) * 32 + lane) * 4 * NO;
    #pragma unroll
    for (int i = 0; i < 4 * NO; ++i) mine[i] = tot[i >> 2][i & 3];
    __syncthreads();
    if (sl == 0 && live) {
        float sum[4 * NO] = {};
        for (int q = 0; q < SL; ++q) {
            const float *o = part + ((size_t)(rw * SL + q) * 32 + lane) * 4 * NO;
            #pragma unroll
            for (int i = 0; i < 4 * NO; ++i) sum[i] += o[i];
        }
        const int r0 = row0 + g, r1 = r0 + 8;
        #pragma unroll
        for (int o = 0; o < NO; ++o) {
            float *ys = y + (size_t)(o * 8 + 2 * t) * N;
            if (r0 < N) { ys[r0] = sum[o * 4]; ys[N + r0] = sum[o * 4 + 1]; }
            if (r1 < N) { ys[r1] = sum[o * 4 + 2]; ys[N + r1] = sum[o * 4 + 3]; }
        }
    }
}

// Third form: x lives in registers. A warp owns a panel of GP groups of K (64 * GP columns) for 8 * NO streams,
// loads that x once (8 * NO * GP registers per lane) and then walks the block's RW row sets with it, so x is read
// once per block instead of once per row set, and never misses L1. The block has K / (64 * GP) warps; after every
// row set the panels are added through shared memory (two buffers, one barrier per row set).
template <int NO, int GP>
__global__ void k_mm3(const uint32_t *W, const uint16_t *S, const uint16_t *Bq, const uint16_t *xb, const float *gs,
                      float *y, int N, int K, int nsg, int RW) {
    extern __shared__ float part[];                          // [2][warps][32 lanes][4 * NO]
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int rb = blockIdx.x / nsg, sg = blockIdx.x % nsg, G = K / 64, g0 = warp * GP;
    xb += (size_t)sg * 8 * NO * K; gs += (size_t)sg * 8 * NO * G; y += (size_t)sg * 8 * NO * N;
    uint32_t xf[GP * 4][NO][2]; float gv[GP][NO][2];
    #pragma unroll
    for (int q = 0; q < GP * 4; ++q) {
        #pragma unroll
        for (int o = 0; o < NO; ++o) {
            const uint16_t *x0 = xb + (size_t)(o * 8 + g) * K + g0 * 64 + q * 16 + 2 * t;
            xf[q][o][0] = *(const uint32_t *)x0; xf[q][o][1] = *(const uint32_t *)(x0 + 8);
        }
    }
    #pragma unroll
    for (int q = 0; q < GP; ++q) {
        #pragma unroll
        for (int o = 0; o < NO; ++o) { gv[q][o][0] = gs[(o * 8 + 2 * t) * G + g0 + q]; gv[q][o][1] = gs[(o * 8 + 2 * t + 1) * G + g0 + q]; }
    }
    // Totals stay in registers: sending every group's result through shared memory instead (to free registers for
    // 32 streams per warp) made the kernel up to 1.7x slower (bench/results/matmat-form3-lean.txt).
    for (int rw = 0; rw < RW; ++rw) {
        const int row0 = (rb * RW + rw) * 16;
        if (row0 >= N) break;
        const int ra = min(row0 + g, N - 1), rc = min(row0 + g + 8, N - 1);
        float tot[NO][4] = {};
        #pragma unroll
        for (int q = 0; q < GP; ++q) {
            const int grp = g0 + q;
            float c[NO][4] = {};
            #pragma unroll
            for (int tile = 0; tile < 4; ++tile) {
                const size_t j = (size_t)(grp * 8 + tile * 2) * N;
                const uint32_t a0 = frag(W[j + ra], t), a1 = frag(W[j + rc], t), a2 = frag(W[j + N + ra], t), a3 = frag(W[j + N + rc], t);
                #pragma unroll
                for (int o = 0; o < NO; ++o) mma_bf16(c[o], a0, a1, a2, a3, xf[q * 4 + tile][o][0], xf[q * 4 + tile][o][1]);
            }
            const float sa = bf16v(S[(size_t)grp * N + ra]), ba = bf16v(Bq[(size_t)grp * N + ra]);
            const float sc = bf16v(S[(size_t)grp * N + rc]), bc = bf16v(Bq[(size_t)grp * N + rc]);
            #pragma unroll
            for (int o = 0; o < NO; ++o) {
                tot[o][0] = fmaf(ba, gv[q][o][0], fmaf(sa, c[o][0] - 16.0f * gv[q][o][0], tot[o][0]));
                tot[o][1] = fmaf(ba, gv[q][o][1], fmaf(sa, c[o][1] - 16.0f * gv[q][o][1], tot[o][1]));
                tot[o][2] = fmaf(bc, gv[q][o][0], fmaf(sc, c[o][2] - 16.0f * gv[q][o][0], tot[o][2]));
                tot[o][3] = fmaf(bc, gv[q][o][1], fmaf(sc, c[o][3] - 16.0f * gv[q][o][1], tot[o][3]));
            }
        }
        float *buf = part + (size_t)(rw & 1) * nw * 32 * 4 * NO;
        float *mine = buf + ((size_t)warp * 32 + lane) * 4 * NO;
        #pragma unroll
        for (int i = 0; i < 4 * NO; ++i) mine[i] = tot[i >> 2][i & 3];
        __syncthreads();
        if (warp == 0) {
            float sum[4 * NO] = {};
            for (int q = 0; q < nw; ++q) {
                const float *o = buf + ((size_t)q * 32 + lane) * 4 * NO;
                #pragma unroll
                for (int i = 0; i < 4 * NO; ++i) sum[i] += o[i];
            }
            const int r0 = row0 + g, r1 = r0 + 8;
            #pragma unroll
            for (int o = 0; o < NO; ++o) {
                float *ys = y + (size_t)(o * 8 + 2 * t) * N;
                if (r0 < N) { ys[r0] = sum[o * 4]; ys[N + r0] = sum[o * 4 + 1]; }
                if (r1 < N) { ys[r1] = sum[o * 4 + 2]; ys[N + r1] = sum[o * 4 + 3]; }
            }
        }
    }
}

static float bf16(float v) { uint32_t u; memcpy(&u, &v, 4); u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u; memcpy(&v, &u, 4); return v; }
static float hbf(uint16_t b) { uint32_t u = (uint32_t)b << 16; float v; memcpy(&v, &u, 4); return v; }
static uint16_t bits16(float v) { uint32_t u; memcpy(&u, &v, 4); return (uint16_t)(u >> 16); }

int main() {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    const int MAXS = 64, KMAX = 6144;
    struct Shape { const char *name; int N, K, per_step; };
    const Shape shapes[] = {{"in (8224 x 2048)", 8224, 2048, 18}, {"in, attention (5120 x 2048)", 5120, 2048, 6}, {"out (2048 x 2048)", 2048, 2048, 24},
                            {"gate+up (12288 x 2048)", 12288, 2048, 24}, {"down (2048 x 6144)", 2048, 6144, 24}, {"head (248320 x 2048)", 248320, 2048, 1}};
    size_t wmax = 0, smax = 0;
    for (const Shape &sh : shapes) { wmax = std::max(wmax, (size_t)sh.N * (sh.K / 8)); smax = std::max(smax, (size_t)sh.N * (sh.K / 64)); }
    uint32_t seed = 4242;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
    std::vector<uint32_t> hw(wmax); for (auto &v : hw) v = rnd() ^ (rnd() >> 11);
    std::vector<uint16_t> hs(smax), hb(smax);
    for (auto &v : hs) v = bits16(bf16(0.001f + (rnd() >> 8) % 1000 * 1e-5f));
    for (auto &v : hb) v = bits16(bf16(-0.08f + (rnd() >> 8) % 1000 * 1e-5f));
    std::vector<float> hx((size_t)MAXS * KMAX);
    for (auto &v : hx) v = bf16(((int)(rnd() >> 8) % 20001 - 10000) / 4000.0f);
    std::vector<uint16_t> hxb(hx.size()); for (size_t i = 0; i < hx.size(); ++i) hxb[i] = bits16(hx[i]);
    uint32_t *W; uint16_t *S, *Bq, *xb; float *gs, *y;
    CK(cudaMalloc(&W, wmax * 4)); CK(cudaMalloc(&S, smax * 2)); CK(cudaMalloc(&Bq, smax * 2)); CK(cudaMalloc(&xb, hxb.size() * 2));
    CK(cudaMalloc(&gs, (size_t)MAXS * (KMAX / 64) * 4)); CK(cudaMalloc(&y, (size_t)MAXS * 248320 * 4));
    CK(cudaMemcpy(W, hw.data(), wmax * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(S, hs.data(), smax * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(Bq, hb.data(), smax * 2, cudaMemcpyHostToDevice));

    int maxsm = 0; CK(cudaDeviceGetAttribute(&maxsm, cudaDevAttrMaxSharedMemoryPerBlockOptin, 0));
    CK(cudaFuncSetAttribute(k_mm, cudaFuncAttributeMaxDynamicSharedMemorySize, maxsm));
    printf("largest shared memory per block: %d bytes\n", maxsm);
    int NOsel = 2, xmode = 1, wmode = 0;                     // experiments: xmode 0 = all streams read the same x, wmode 1 = no weight loads
    //                                           // stream octets per warp; 2 = the first form (k_mm)
    int form3 = 0;                                           // NO * 10 + GP selects the third form; SL is then ignored
    const auto launch3 = [&](int RW, int N, int K, int streams) {
        const int NO = form3 / 10, GP = form3 % 10, nw = K / (64 * GP), nsg = streams / (8 * NO), grid = (N + RW * 16 - 1) / (RW * 16) * nsg;
        const size_t sm = (size_t)2 * nw * 32 * 4 * NO * 4;
        if (streams % (8 * NO) || nw * 32 > 1024) return false;
        if (form3 == 14) k_mm3<1, 4><<<grid, nw * 32, sm, s>>>(W, S, Bq, xb, gs, y, N, K, nsg, RW);
        else if (form3 == 24) k_mm3<2, 4><<<grid, nw * 32, sm, s>>>(W, S, Bq, xb, gs, y, N, K, nsg, RW);
        else if (form3 == 22) k_mm3<2, 2><<<grid, nw * 32, sm, s>>>(W, S, Bq, xb, gs, y, N, K, nsg, RW);
        else if (form3 == 42) k_mm3<4, 2><<<grid, nw * 32, sm, s>>>(W, S, Bq, xb, gs, y, N, K, nsg, RW);
        else if (form3 == 18) k_mm3<1, 8><<<grid, nw * 32, sm, s>>>(W, S, Bq, xb, gs, y, N, K, nsg, RW);
        else return false;
        return cudaGetLastError() == cudaSuccess;
    };
    const auto launch = [&](int RW, int SL, int N, int K, int streams) {
        if (form3) return launch3(RW, N, K, streams);
        const int nsg = streams / (8 * NOsel), grid = (N + RW * 16 - 1) / (RW * 16) * nsg;
        size_t sm = (size_t)RW * SL * 32 * 4 * NOsel * 4;
        if (sm > 48 * 1024) return false;
        if (wmode & 2) { if (NOsel != 2 || K != 2048) return false; sm += 16 * K * 2; if (sm > maxsm) return false; }
        if (NOsel == 2) k_mm<<<grid, RW * SL * 32, sm, s>>>(W, S, Bq, xb, gs, y, N, K, nsg, RW, SL, xmode * K, wmode);
        else if (NOsel == 4) k_mm2<4><<<grid, RW * SL * 32, sm, s>>>(W, S, Bq, xb, gs, y, N, K, nsg, RW, SL);
        else k_mm2<8><<<grid, RW * SL * 32, sm, s>>>(W, S, Bq, xb, gs, y, N, K, nsg, RW, SL);
        return true;
    };
    // x for a shape: [stream][K] packed, with its group sums.
    const auto set_x = [&](int K) {
        std::vector<uint16_t> px((size_t)MAXS * K); std::vector<float> pg((size_t)MAXS * (K / 64));
        for (int st = 0; st < MAXS; ++st) {
            for (int k = 0; k < K; ++k) px[(size_t)st * K + k] = hxb[(size_t)st * KMAX + k];
            for (int g = 0; g < K / 64; ++g) { float a = 0; for (int i = 0; i < 64; ++i) a += hx[(size_t)st * KMAX + g * 64 + i]; pg[(size_t)st * (K / 64) + g] = a; }
        }
        CK(cudaMemcpy(xb, px.data(), px.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(gs, pg.data(), pg.size() * 4, cudaMemcpyHostToDevice));
    };

    // Correctness: N = 8224, 32 streams, several (row sets, slices), against float64.
    {
        const int N = 8224, K = 2048, ST = 64;
        set_x(K);
        const int chk[][3] = {{1, 1, 2}, {3, 4, 2}, {2, 16, 2}, {3, 4, 4}, {2, 4, 8}, {1, 0, 314}, {3, 0, 314}, {5, 0, 324}, {2, 0, 322}, {4, 0, 342}, {3, 0, 318}};
        for (auto &cc : chk) {
            if (cc[2] > 300) form3 = cc[2] - 300; else { form3 = 0; NOsel = cc[2]; }
            CK(cudaMemset(y, 0, (size_t)ST * N * 4));
            launch(cc[0], cc[1], N, K, ST);
            cudaError_t e = cudaStreamSynchronize(s);
            if (e != cudaSuccess) { printf("kernel failed: %s\n", cudaGetErrorString(e)); return 1; }
            std::vector<float> got((size_t)ST * N); CK(cudaMemcpy(got.data(), y, got.size() * 4, cudaMemcpyDeviceToHost));
            double worst = 0, scale = 0, worst32 = 0;
            for (int r : {0, 1, 7, 8, 15, 16, 63, 64, 4111, 8207, 8208, 8223}) for (int st = 0; st < ST; ++st) {
                double exact = 0; float plain = 0;
                for (int g = 0; g < K / 64; ++g) {
                    double d = 0, sx = 0; float fd = 0, fsx = 0;
                    for (int i = 0; i < 64; ++i) {
                        const int k = g * 64 + i, nib = (hw[(size_t)(k / 8) * N + r] >> (4 * (k % 8))) & 15; const float xv = hx[(size_t)st * KMAX + k];
                        d += (double)nib * xv; sx += xv; fd += (float)nib * xv; fsx += xv;
                    }
                    const float sv = hbf(hs[(size_t)g * N + r]), bv = hbf(hb[(size_t)g * N + r]);
                    exact += (double)sv * d + (double)bv * sx; plain += sv * fd + bv * fsx;
                }
                worst = std::max(worst, fabs(got[(size_t)st * N + r] - exact)); worst32 = std::max(worst32, fabs(plain - exact)); scale = std::max(scale, fabs(exact));
            }
            printf("form %3d, %d row sets x %2d slices: max abs error vs float64 %.3g (largest value %.2f; a plain fp32 loop: %.3g)\n", cc[2], cc[0], cc[1], worst, scale, worst32);
        }
    }
    const auto timeit = [&](int RW, int SL, const Shape &sh, int streams) {
        const int reps = sh.N > 100000 ? 6 : 30;
        if (!launch(RW, SL, sh.N, sh.K, streams)) return 1e30;
        CK(cudaStreamSynchronize(s));
        std::vector<double> t;
        for (int k = 0; k < 5; ++k) {
            auto a = std::chrono::steady_clock::now();
            for (int i = 0; i < reps; ++i) launch(RW, SL, sh.N, sh.K, streams);
            CK(cudaStreamSynchronize(s));
            t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / reps);
        }
        std::sort(t.begin(), t.end());
        return t[2];
    };
    form3 = 0;
    if (getenv("MM_F3")) {
        // Third form against the first: us per kernel for RW = 1 .. 16 row sets per block.
        const int forms[] = {0, 14, 18, 24, 22, 42};
        for (int streams : {8, 16, 32, 64}) for (const Shape &sh : shapes) {
            set_x(sh.K);
            for (int f : forms) {
                form3 = f; NOsel = 2;
                if (f == 0 && streams < 16) continue;
                printf("%2d streams %-28s %-8s", streams, sh.name, f == 0 ? "form 1" : f == 14 ? "x8 gp4" : f == 18 ? "x8 gp8" : f == 24 ? "x16 gp4" : f == 22 ? "x16 gp2" : "x32 gp2");
                double best = 1e30;
                if (f == 0) { const int c1[][2] = {{4, 8}, {2, 8}, {4, 4}, {2, 16}, {8, 2}, {16, 1}}; for (auto &c : c1) { const double us = timeit(c[0], c[1], sh, streams); best = std::min(best, us); printf("%8.1f", us); } }
                else for (int rw : {1, 2, 4, 8, 16, 32}) { const double us = timeit(rw, 0, sh, streams); best = std::min(best, us); if (us > 1e29) printf("       -"); else printf("%8.1f", us); }
                printf("   best %7.1f\n", best);
            }
        }
        return 0;
    }
    if (getenv("MM_WHY")) {
        // Where does the time go? The first form with (a) the real thing, (b) every stream reading the same x, so x
        // is always in L1, (c) no weight loads, (d) both, (e) the real thing with x copied to shared memory per block.
        NOsel = 2;
        const int pick[][3] = {{0, 4, 8}, {0, 4, 4}, {0, 8, 4}, {2, 2, 8}, {3, 4, 2}, {3, 4, 4}, {3, 8, 4}, {5, 8, 2}, {5, 16, 1}, {5, 16, 2}};
        for (int streams : {16, 32, 64}) for (auto &pk : pick) {
            const Shape &sh = shapes[pk[0]]; set_x(sh.K);
            printf("%2d streams %-28s %2dx%-2d:", streams, sh.name, pk[1], pk[2]);
            for (int m = 0; m < 5; ++m) { xmode = !(m & 1); wmode = m == 4 ? 2 : m >> 1; printf("  %s %7.1f", m == 0 ? "real" : m == 1 ? "x in L1" : m == 2 ? "no W loads" : m == 3 ? "both" : "x shared", timeit(pk[1], pk[2], sh, streams)); }
            printf("   (128e12/s would be %.1f)\n", (double)sh.N * sh.K * streams / 128e6);
        }
        return 0;
    }
    printf("\nus per kernel, weights hot except the head (median of 5). Columns: row sets per block x slices of K.\n");
    const int cfgs[][2] = {{1, 4}, {1, 8}, {1, 16}, {2, 2}, {2, 4}, {2, 8}, {2, 16}, {4, 2}, {4, 4}, {4, 8}, {8, 1}, {8, 2}, {8, 4}, {16, 1}, {16, 2}};
    for (int streams : {16, 32, 64}) {
        double step = 0; std::vector<double> bestsh(6, 1e30);
        for (int no : {2, 4, 8}) {
            if (8 * no > streams) continue;
            NOsel = no;
            printf("\n%d streams, %d per warp %12s", streams, 8 * no, "");
            for (auto &c : cfgs) printf(" %2dx%-2d ", c[0], c[1]);
            printf("   best   stream-weights/s\n");
            int si = 0;
            for (const Shape &sh : shapes) {
                set_x(sh.K);
                printf("%-34s", sh.name);
                double best = 1e30;
                for (auto &c : cfgs) { const double us = timeit(c[0], c[1], sh, streams); best = std::min(best, us); if (us > 1e29) printf("      -"); else printf("%7.1f", us); }
                printf("  %7.1f   %6.1f e12\n", best, (double)sh.N * sh.K * streams / best / 1e6);
                bestsh[si] = std::min(bestsh[si], best); ++si;
            }
        }
        for (int i = 0; i < 6; ++i) step += bestsh[i] * shapes[i].per_step;
        printf("matrix products of one step at %d streams, best form and layout each: %.0f us -> ceiling %.0f tok/s in total\n", streams, step, streams / step * 1e6);
    }
    return 0;
}
