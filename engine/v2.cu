// Slipstream, engine v2: parallel streams. All streams take their step together and share one read of the weights:
// every matrix product is y[stream] = W x[stream] on the bf16 tensor cores (k_mm). The input stages (residual +
// norm, activation, DeltaNet output norm) are one block per stream and leave x as bf16 bits plus its group sums.
// Embedding, DeltaNet and attention are v1's kernels with a stream dimension in the grid.
// v2.exe <weights dir> <new tokens> <streams, multiple of 16> <prompt id> ...
#define SLIPSTREAM_NO_MAIN
#include <algorithm>
#include "v1.cu"
#include <cuda_fp16.h>
#include "wddm.h"
#include "load.cuh"

__device__ __forceinline__ void mma_bf16(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    float d0, d1, d2, d3;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
    c[0] = d0; c[1] = d1; c[2] = d2; c[3] = d3;
}
// The same product on a tile-contiguous weight format (default; bit-identical, 8-11 % faster steps). In the engine's [K/8][N] layout a
// warp's 16 rows x 64 columns come from 16 places N words apart, four loads of 4 bytes per lane and tile. Here
// the codes a lane needs for one group (4 tiles x 4 fragment bytes) are 16 consecutive bytes, and the block of a
// (row set, group) is 576 consecutive bytes: [32 lanes][16] codes, then [8][S, B of row g, S, B of row g + 8].
// A warp reads a group with one 16-byte load per lane, and its whole slice is one contiguous stream.
// One code byte (two nibbles) -> two bf16 values 16 + n: 0x4180 is 16.0 and the nibble goes to mantissa bits 3..6.
// b * 0x8008 puts the byte at bit 3 and at bit 15; the mask keeps the low nibble of the first copy and the high
// nibble of the second. The kernels are bound by these plain instructions, not by memory or the tensor cores
// (bench/results/v2-product-ablation.txt), so every instruction per tile counts.
__device__ __forceinline__ uint32_t fragb(uint32_t b) { return 0x41804180u | ((b * 0x8008u) & 0x00780078u); }
template <int X>                                            // X: timing experiments, 16 = no weight loads, 32 = no tensor products
__global__ void k_mmt(const unsigned char *T, const uint16_t *xb, const float *gs, float *y, int N, int K, int nsg, int RW, int SL,
                      int ystride, int rnd) { PDL_WAIT();
    extern __shared__ float part[];                          // [RW][SL][32 lanes][8]
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    // rnd: bit 0 = round to bf16; bit 1 = grid ordered by stream group first (an SM then tends to keep the same
    // group's x in L1 from block to block); bit 2 = timing experiment, every group reads group 0's x.
    const int nrb = gridDim.x / nsg, G = K / 64;
    const int rw = warp / SL, sl = warp % SL, rb = (rnd & 2) ? blockIdx.x % nrb : blockIdx.x / nsg, sg = (rnd & 2) ? blockIdx.x / nrb : blockIdx.x % nsg;
    const int rs = rb * RW + rw, row0 = rs * 16;
    const bool live = row0 < N;
    xb += (size_t)((rnd & 4) ? 0 : sg) * 16 * K; gs += (size_t)sg * 16 * G; y += (size_t)sg * 16 * ystride;
    const unsigned char *blk = T + ((size_t)rs * G + sl * G / SL) * 576;
    float tot[2][4] = {};
    if (live) for (int grp = sl * G / SL; grp < (sl + 1) * G / SL; ++grp, blk += 576) {
        const uint4 cw = (X & 16) ? make_uint4(grp * 0x01010101u + lane, 0x12345678u, 0x9abcdef0u, lane * 0x11111111u) : *(const uint4 *)(blk + lane * 16);
        const uint2 sbv = (X & 16) ? make_uint2(0x3c003a00u, 0x3c003a00u) : *(const uint2 *)(blk + 512 + g * 8);
        const uint32_t wd[4] = {cw.x, cw.y, cw.z, cw.w};
        float c[2][4] = {};
        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const uint2 x0 = *(const uint2 *)(xb + (size_t)g * K + grp * 64 + tile * 16 + 4 * t), x1 = *(const uint2 *)(xb + (size_t)(g + 8) * K + grp * 64 + tile * 16 + 4 * t);
            const uint32_t a0 = fragb(wd[tile] & 255u), a1 = fragb((wd[tile] >> 8) & 255u), a2 = fragb((wd[tile] >> 16) & 255u), a3 = fragb(wd[tile] >> 24);
            if (X & 32) { c[0][0] += (float)(a0 ^ a1 ^ x0.x ^ x0.y); c[1][0] += (float)(a2 ^ a3 ^ x1.x ^ x1.y); }
            else {
                mma_bf16(c[0], a0, a1, a2, a3, x0.x, x0.y);
                mma_bf16(c[1], a0, a1, a2, a3, x1.x, x1.y);
            }
        }
        const float sa = bf16v((uint16_t)sbv.x), ba = bf16v((uint16_t)(sbv.x >> 16)), sc = bf16v((uint16_t)sbv.y), bc = bf16v((uint16_t)(sbv.y >> 16));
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
        if (rnd & 1) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) sum[i] = bf16r(sum[i]);
        }
        const int r0 = row0 + g, r1 = r0 + 8;
        #pragma unroll
        for (int s = 0; s < 2; ++s) {
            float *ys = y + (size_t)(s * 8 + 2 * t) * ystride;
            ys[r0] = sum[s * 4]; ys[ystride + r0] = sum[s * 4 + 1];
            ys[r1] = sum[s * 4 + 2]; ys[ystride + r1] = sum[s * 4 + 3];
        }
    }
}

// k_mmt with NO octets of streams per warp: the codes of a group are read and converted once and used for 8 * NO
// streams, so with NO = B / 8 the weights are pulled into an SM once per step instead of once per 16 streams.
// Grid: (row blocks) x (stream groups of 8 * NO). part: [RW][SL][32 lanes][4 * NO].
template <int NO>
__global__ void k_mmtn(const unsigned char *T, const uint16_t *xb, const float *gs, float *y, int N, int K, int nsg, int RW, int SL,
                       int ystride, int rnd) { PDL_WAIT();
    extern __shared__ float part[];
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int rw = warp / SL, sl = warp % SL, rb = blockIdx.x / nsg, sg = blockIdx.x % nsg, G = K / 64;
    const int rs = rb * RW + rw, row0 = rs * 16;
    const bool live = row0 < N;
    xb += (size_t)sg * 8 * NO * K; gs += (size_t)sg * 8 * NO * G; y += (size_t)sg * 8 * NO * ystride;
    const unsigned char *blk = T + ((size_t)rs * G + sl * G / SL) * 576;
    float tot[NO][4] = {};
    if (live) for (int grp = sl * G / SL; grp < (sl + 1) * G / SL; ++grp, blk += 576) {
        const uint4 cw = *(const uint4 *)(blk + lane * 16);
        const uint2 sbv = *(const uint2 *)(blk + 512 + g * 8);
        const uint32_t wd[4] = {cw.x, cw.y, cw.z, cw.w};
        float c[NO][4] = {};
        #pragma unroll
        for (int tile = 0; tile < 4; ++tile) {
            const uint16_t *x0 = xb + (size_t)g * K + grp * 64 + tile * 16 + 4 * t;
            const uint32_t a0 = fragb(wd[tile] & 255u), a1 = fragb((wd[tile] >> 8) & 255u), a2 = fragb((wd[tile] >> 16) & 255u), a3 = fragb(wd[tile] >> 24);
            #pragma unroll
            for (int o = 0; o < NO; ++o) {
                const uint2 xo = *(const uint2 *)(x0 + (size_t)o * 8 * K);
                mma_bf16(c[o], a0, a1, a2, a3, xo.x, xo.y);
            }
        }
        const float sa = bf16v((uint16_t)sbv.x), ba = bf16v((uint16_t)(sbv.x >> 16)), sc = bf16v((uint16_t)sbv.y), bc = bf16v((uint16_t)(sbv.y >> 16));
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
        const int r0 = row0 + g, r1 = r0 + 8;
        #pragma unroll
        for (int o = 0; o < NO; ++o) {
            float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int q = 0; q < SL; ++q) {
                const float *pq = part + ((size_t)(rw * SL + q) * 32 + lane) * 4 * NO + o * 4;
                s0 += pq[0]; s1 += pq[1]; s2 += pq[2]; s3 += pq[3];
            }
            if (rnd) { s0 = bf16r(s0); s1 = bf16r(s1); s2 = bf16r(s2); s3 = bf16r(s3); }
            float *ys = y + (size_t)(o * 8 + 2 * t) * ystride;
            ys[r0] = s0; ys[ystride + r0] = s1; ys[r1] = s2; ys[ystride + r1] = s3;
        }
    }
}

// Tall form of k_mmtn (from bench/fmtdecode.cu, k_tall): a warp owns 128 rows (8 row sets) x a slice of K and loads
// every x fragment and group sum once for all 8 row sets. One block = 128 rows x SL slices (SL warps). The sums per
// (row, stream) are formed in the same order as in k_mmt with the same SL, so the results are bit-identical.
// part: [SL][32 lanes][8 row sets][4 * NO].
template <int NO>
__global__ void k_mmtall(const unsigned char *T, const uint16_t *xb, const float *gs, float *y, int N, int K, int nsg, int SL,
                         int ystride, int rnd) { PDL_WAIT();
    extern __shared__ float part[];
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, sl = threadIdx.x >> 5;
    const int rb = blockIdx.x / nsg, sg = blockIdx.x % nsg, G = K / 64, s0 = sg * 8 * NO, nrs = N / 16;
    float tot[8][NO][4] = {};
    for (int grp = sl * G / SL; grp < (sl + 1) * G / SL; ++grp) {
        uint2 xf[4][NO]; float g0[NO], g1[NO];
        #pragma unroll
        for (int o = 0; o < NO; ++o) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) xf[j][o] = *(const uint2 *)(xb + (size_t)(s0 + o * 8 + g) * K + grp * 64 + j * 16 + 4 * t);
            const size_t i0 = (size_t)(s0 + o * 8 + 2 * t) * G + grp;
            g0[o] = gs[i0]; g1[o] = gs[i0 + G];
        }
        #pragma unroll
        for (int rsj = 0; rsj < 8; ++rsj) {
            const int rs = rb * 8 + rsj;
            if (rs < nrs) {
                const unsigned char *blk = T + ((size_t)rs * G + grp) * 576;
                const uint4 cw = *(const uint4 *)(blk + lane * 16);
                const uint2 sbv = *(const uint2 *)(blk + 512 + g * 8);
                const uint32_t wd[4] = {cw.x, cw.y, cw.z, cw.w};
                float c[NO][4] = {};
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t a0 = fragb(wd[j] & 255u), a1 = fragb((wd[j] >> 8) & 255u), a2 = fragb((wd[j] >> 16) & 255u), a3 = fragb(wd[j] >> 24);
                    #pragma unroll
                    for (int o = 0; o < NO; ++o) mma_bf16(c[o], a0, a1, a2, a3, xf[j][o].x, xf[j][o].y);
                }
                const float sa = bf16v((uint16_t)sbv.x), ba = bf16v((uint16_t)(sbv.x >> 16)), sc = bf16v((uint16_t)sbv.y), bc = bf16v((uint16_t)(sbv.y >> 16));
                #pragma unroll
                for (int o = 0; o < NO; ++o) {
                    tot[rsj][o][0] = fmaf(ba, g0[o], fmaf(sa, c[o][0] - 16.0f * g0[o], tot[rsj][o][0]));
                    tot[rsj][o][1] = fmaf(ba, g1[o], fmaf(sa, c[o][1] - 16.0f * g1[o], tot[rsj][o][1]));
                    tot[rsj][o][2] = fmaf(bc, g0[o], fmaf(sc, c[o][2] - 16.0f * g0[o], tot[rsj][o][2]));
                    tot[rsj][o][3] = fmaf(bc, g1[o], fmaf(sc, c[o][3] - 16.0f * g1[o], tot[rsj][o][3]));
                }
            }
        }
    }
    float *mine = part + ((size_t)sl * 32 + lane) * 32 * NO;
    #pragma unroll
    for (int i = 0; i < 32 * NO; ++i) mine[i] = tot[i / (4 * NO)][(i / 4) % NO][i & 3];
    __syncthreads();
    {   // the 8 row sets are reduced by min(SL, 8) warps in parallel (one warp doing all of them was the bottleneck)
        const int RWN = SL < 8 ? SL : 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int rs = rb * 8 + j;
            if (rs < nrs && j % RWN == sl) {
                #pragma unroll
                for (int o = 0; o < NO; ++o) {
                    float v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                    for (int q = 0; q < SL; ++q) {
                        const float *pq = part + ((size_t)q * 32 + lane) * 32 * NO + (j * NO + o) * 4;
                        v0 += pq[0]; v1 += pq[1]; v2 += pq[2]; v3 += pq[3];
                    }
                    if (rnd & 1) { v0 = bf16r(v0); v1 = bf16r(v1); v2 = bf16r(v2); v3 = bf16r(v3); }
                    const int r0 = rs * 16 + g, r1 = r0 + 8;
                    float *ys = y + (size_t)(s0 + o * 8 + 2 * t) * ystride;
                    ys[r0] = v0; ys[ystride + r0] = v1; ys[r1] = v2; ys[ystride + r1] = v3;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Trellis-coded weights (the "own format", V2_Q): FITQ's t3 / t3p5 / t4 codes (CODE 2 / 3 / 4) read straight into integer
// tensor cores (m16n8k32, u8 x s8). Same frame as k_mmtn: a warp owns 16 rows x a slice of K. A lane's tile is its
// 256 weights of 512 columns (rows g and g + 8, 128 columns each): 64 steps of 4 weights = 16 mma registers x 4.
// Tile data per lane: CW coarse words (64 chunks of KS bits; chunk st at bit (63 - st) * KS, so the L-bit window
// of step st is one funnel shift) and 16 fine words (word m = steps 4m .. 4m + 3; step i holds its 2 fine bits
// of byte v at bit 8v + 2i). T: [N / 16][K / 512][W / 4][32 lanes][16 bytes].
// value = c + 4 f (FORMAT.md 6.3 of the FITQ toolkit); weight = (value - centre) * unit * row scale.
// x8: int8 activations in fragment order [stream][K]; xt: [stream][2] = {sum of x8, scale}. srow: [N] row scale
// with the unit folded in. All sums are integers, so the result does not depend on the slicing.
// TOP = 1 (the output layer with a greedy pick): instead of the values, every set of 16 rows writes its best row,
// that value and the runner-up per stream: y is Top [stream][sets], ystride = sets. k_argmax_t merges them, so the
// logits (1 MB per stream) are never written or read.
__device__ __forceinline__ void mma_u8s8(int *d, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
struct Pre1 { const float *a, *b, *w, *qs; float *hout; int add; };
template <int K, int E> __device__ __forceinline__ void emit_q(float *xs, const float *sg, signed char *x8, float *xt);   // defined below; instantiated with the products
// V2_BAR: one block of the product computes the input stage for every column and the others wait for it, instead of
// the stage being a kernel of its own. The stage is latency - a few dependent round trips through shared memory on a
// single block - and while that block works the others are loading the weights they need anyway, so the stage falls
// under a load that has to happen. The earlier fusion (k_mmq1) had every block redo the stage, which cost as much as
// it saved. A slot holds the step in which its stage was written; g_step is bumped once a step, so a waiting block
// can tell this step's value from the last one, which is what a captured graph cannot carry in an argument.
__device__ unsigned g_step = 0, g_bar[64] = {};
__global__ void k_gen() { PDL_WAIT(); ++g_step; }
// V2_GSELF: with a scale a slice, the warp scales its own integers (see gself below). The same values as the
// loop over the groups, added in the same order, but the compiler may fuse a multiply into an add differently, so
// it is on only where the including file asks: the replies of the engines that do not ask stay bit for bit.
#ifndef V2_PDLW
#define V2_PDLW 0                                            // q4.cu: a product's first weights before the wait
#endif
#ifndef V2_GSELF
#define V2_GSELF 0
#endif
template <int CODE, int NO, int TOP = 0, int NR = 1, int PRE = 0, int GRP = 0>
__global__ void k_mmq(const unsigned char *T, const signed char *x8, const float *xt, const float *srow, float *y, int N, int K, int nsg,
                      int RW, int SL, int ystride, int rnd, Pre1 p = Pre1{}, int slot = 0, int nact = 0, int ng = 1, int xts = 2,
                      const int *glist = nullptr) {
    // GRP: the input carries one scale a rotation group instead of one for the whole vector. A warp's slice of K lies
    // inside one group (ng divides SL), so a group's integer sums are added first and scaled with that group's own
    // scale and sum. With GRP == 0 the arithmetic below is the single-scale one, unchanged down to the rounding.
    // NR: sets of 16 rows per warp. They share every activation fragment, so a fragment is loaded once per NR
    // tensor-core operations instead of once per operation; the sums are the same integers.
    extern __shared__ int ipart[];                           // [RW][SL][32 lanes][NR][4 * NO]
    constexpr int W = CODE == 2 ? 24 : CODE == 3 ? 28 : 32, KS = CODE == 2 ? 12 : CODE == 3 ? 6 : 8, CW = CODE == 2 ? 24 : CODE == 3 ? 12 : 16;
    constexpr float CEN = CODE == 2 ? 32347.0f / 256.0f : CODE == 3 ? 21.0f : 28.5f;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int rw = warp / SL, sl = warp % SL, rb = blockIdx.x / nsg, sg = blockIdx.x % nsg, KT = K / 512;
    const int rs = (rb * RW + rw) * NR;                      // the warp's first set
    // glist: the grid runs over selected sets of 16 rows instead of all of them (the exact rows of the two-stage
    // output layer). The weights and the row ids follow the list; where the result goes does not, so a merge over
    // the grid stays a merge over the list.
    if (glist) PDL_WAIT();                                   // the list is the work of the kernel before
    const int gl = glist ? glist[rs] : rs;
    const bool dead = gl < 0;                                // a slot the list does not use: nothing is written for it
    const int rsg = dead ? 0 : gl;
    uint32_t w0[PRE || V2_PDLW ? CW : 1];
    const int kt00 = sl * (K / 512) / SL;
    // The first tile's coarse words do not depend on any stage: they are asked for before the wait for the kernel
    // before (V2_PDLW, a programmatic launch) or for block 0's activation (PRE), and are in flight meanwhile.
    const bool early = (PRE ? blockIdx.x != 0 : V2_PDLW && !glist) && NR == 1 && rsg * 16 < N;
    if (early) {
        const uint4 *q0 = (const uint4 *)(T + ((size_t)rsg * (K / 512) + kt00) * (W / 4) * 512) + lane;
        #pragma unroll
        for (int c = 0; c < CW / 4; ++c) { const uint4 v = q0[c * 32]; w0[4 * c] = v.x; w0[4 * c + 1] = v.y; w0[4 * c + 2] = v.z; w0[4 * c + 3] = v.w; }
    }
    if (!glist) PDL_WAIT();
    if (PRE == 4 || PRE == 8) {                              // the activation of the gate and up product, for every column
        constexpr int E4 = PRE == 8 ? 8 : 16;                // values a thread: the block has K / E4 threads
        float *xs = (float *)ipart;
        const unsigned gen = *(volatile unsigned *)&g_step;
        // Every block that is going to wait asked for its first tile's coarse words above (early): they are in
        // flight while block 0 computes the stage, which is the whole point of the arrangement.
        if (blockIdx.x == 0) {
            for (int b = 0; b < nact; ++b) {
                for (int i = threadIdx.x; i < K; i += blockDim.x) {
                    const float2 q = ((const float2 *)(p.a + (size_t)b * 2 * K))[i];
                    xs[i] = bf16r(silu(q.x) * q.y);
                }
                __syncthreads();
                emit_q<INTER, E4>(xs, p.qs, (signed char *)x8 + (size_t)b * K, (float *)xt + (size_t)b * 2);
                __syncthreads();
            }
            __threadfence();
            if (threadIdx.x == 0) g_bar[slot] = gen;
        } else {
            if (threadIdx.x == 0) { volatile unsigned *c = &g_bar[slot]; while (*c != gen) __nanosleep(64); }
        }
        __syncthreads();
    }
    Top *top = (Top *)y + (size_t)sg * 8 * NO * ystride;
    x8 += (size_t)sg * 8 * NO * K; xt += (size_t)sg * 8 * NO * xts; y += (size_t)sg * 8 * NO * ystride;   // xts: floats a column in xt, 2 or 2 a rotation group
    int acc[NR][NO][4] = {};
    // GRP with a slice a group (ng == SL): the warp's integers all belong to one group, so the warp scales them
    // itself and what the block adds afterwards are floats. The group's {sum, scale} is asked for here, with the
    // first weights, instead of in a loop over the groups at the end that every lane waited through.
    const bool gself = GRP && V2_GSELF && ng == SL;
    float2 gqa[GRP ? NO : 1], gqb[GRP ? NO : 1];
    if (gself) {
        #pragma unroll
        for (int o = 0; o < NO; ++o) { gqa[o] = *(const float2 *)(xt + (size_t)(o * 8 + 2 * t) * xts + sl * 2); gqb[o] = *(const float2 *)(xt + (size_t)(o * 8 + 2 * t + 1) * xts + sl * 2); }
    }
    if (rsg * 16 < N) for (int kt = sl * KT / SL; kt < (sl + 1) * KT / SL; ++kt) {
        // The coarse words of the tile stay in registers; the fine words are read four steps of 4 weights ahead of
        // their use (one 16-byte load per two q), which keeps 12 registers per set free.
        uint32_t w[NR][CW], fwv[NR][4];
        const uint4 *p[NR];
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const bool lv = (rsg + r) * 16 < N;              // a set past the last row repeats the first one and is never written
            p[r] = (const uint4 *)(T + ((size_t)(lv ? rsg + r : rsg) * KT + kt) * (W / 4) * 512) + lane;
            if ((PRE || V2_PDLW) && NR == 1 && kt == kt00 && early) {
                #pragma unroll
                for (int i = 0; i < CW; ++i) w[0][i] = w0[i];   // asked for before the wait
                continue;
            }
            #pragma unroll
            for (int c = 0; c < CW / 4; ++c) { const uint4 v = p[r][c * 32]; w[r][4 * c] = v.x; w[r][4 * c + 1] = v.y; w[r][4 * c + 2] = v.z; w[r][4 * c + 3] = v.w; }
        }
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            if (CODE != 2 && !(q & 1)) {
                #pragma unroll
                for (int r = 0; r < NR; ++r) { const uint4 v = p[r][(CW / 4 + q / 2) * 32]; fwv[r][0] = v.x; fwv[r][1] = v.y; fwv[r][2] = v.z; fwv[r][3] = v.w; }
            }
            uint4 xv[NO];
            #pragma unroll
            for (int o = 0; o < NO; ++o) xv[o] = *(const uint4 *)(x8 + (size_t)(o * 8 + g) * K + kt * 512 + q * 64 + 16 * t);
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                const int m = q * 2 + f;
                #pragma unroll
                for (int r = 0; r < NR; ++r) {
                    uint32_t a[4];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        const int bit = (63 - (m * 4 + i)) * KS, i0 = bit >> 5, sh = bit & 31;
                        uint32_t x = sh ? __funnelshift_r(w[r][i0], w[r][(i0 + 1) % CW], sh) : w[r][i0];
                        if (CODE == 2) {                     // t3: the whole step is trellis coded
                            const uint32_t r1 = x * (i == 0 ? 0x229C08B7u : i == 1 ? 0x1721C301u : i == 2 ? 0x1CBE79B1u : 0xEF93FDEDu);
                            a[i] = (r1 & 0x87878787u) * 0x11u + r1;
                            continue;
                        }
                        if (CODE == 3) x &= 0x00FFFFFFu;
                        const uint32_t A = x * (i == 0 ? 0xA4B0A0D3u : i == 1 ? 0x56A38BFBu : i == 2 ? 0x67BC822Du : 0xED744423u);
                        uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
                        if (CODE == 4) c += (x * (i == 0 ? 0xCA260199u : i == 1 ? 0xE0A3BAE7u : i == 2 ? 0x30541CA5u : 0x6764AA37u)) & 0x0F0F0F0Fu;
                        const uint32_t fw = fwv[r][m & 3];
                        a[i] = c + ((i == 0 ? fw << 2 : i == 1 ? fw : fw >> (2 * i - 2)) & 0x0C0C0C0Cu);
                    }
                    #pragma unroll
                    for (int o = 0; o < NO; ++o) mma_u8s8(acc[r][o], a, f ? xv[o].z : xv[o].x, f ? xv[o].w : xv[o].y);
                }
            }
        }
    }
    int *mine = ipart + ((size_t)(rw * SL + sl) * 32 + lane) * 4 * NO * NR;
    if (gself) {
        float *minef = (float *)mine;
        #pragma unroll
        for (int r = 0; r < NR; ++r)
            #pragma unroll
            for (int o = 0; o < NO; ++o) {
                const float ca = CEN * (float)__float_as_int(gqa[o].x), cb = CEN * (float)__float_as_int(gqb[o].x);
                float *m4 = minef + (r * NO + o) * 4;
                m4[0] = ((float)acc[r][o][0] - ca) * gqa[o].y; m4[1] = ((float)acc[r][o][1] - cb) * gqb[o].y;
                m4[2] = ((float)acc[r][o][2] - ca) * gqa[o].y; m4[3] = ((float)acc[r][o][3] - cb) * gqb[o].y;
            }
    } else {
    #pragma unroll
    for (int i = 0; i < 4 * NO * NR; ++i) mine[i] = acc[i / (4 * NO)][(i >> 2) % NO][i & 3];
    }
    __syncthreads();
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        const int rsr = rs + r, row0 = (rsg + r) * 16;       // rsr: where the result goes; row0: which rows these are
        const bool live = row0 < N && !dead;
        if (!(sl == 0 && (live || TOP))) continue;
        const int r0 = row0 + g, r1 = r0 + 8;
        const float sr0 = live ? srow[r0] : 0.0f, sr1 = live ? srow[r1] : 0.0f;
        #pragma unroll
        for (int o = 0; o < NO; ++o) {
            float v0, v1, v2, v3;
            if (GRP && gself) {
                float f0 = 0, f1 = 0, f2 = 0, f3 = 0;
                for (int q = 0; q < SL; ++q) {
                    const float *pq = (const float *)ipart + ((size_t)(rw * SL + q) * 32 + lane) * 4 * NO * NR + (r * NO + o) * 4;
                    f0 += pq[0]; f1 += pq[1]; f2 += pq[2]; f3 += pq[3];
                }
                v0 = f0 * sr0; v1 = f1 * sr0; v2 = f2 * sr1; v3 = f3 * sr1;
            } else if (GRP) {
                float f0 = 0, f1 = 0, f2 = 0, f3 = 0;
                const int spg = SL / ng;
                for (int gq = 0; gq < ng; ++gq) {
                    int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                    for (int q = gq * spg; q < (gq + 1) * spg; ++q) {
                        const int *pq = ipart + ((size_t)(rw * SL + q) * 32 + lane) * 4 * NO * NR + (r * NO + o) * 4;
                        s0 += pq[0]; s1 += pq[1]; s2 += pq[2]; s3 += pq[3];
                    }
                    const float2 qa = *(const float2 *)(xt + (size_t)(o * 8 + 2 * t) * xts + gq * 2);
                    const float2 qb = *(const float2 *)(xt + (size_t)(o * 8 + 2 * t + 1) * xts + gq * 2);
                    const float ca = CEN * (float)__float_as_int(qa.x), cb = CEN * (float)__float_as_int(qb.x);
                    f0 += ((float)s0 - ca) * qa.y; f1 += ((float)s1 - cb) * qb.y;
                    f2 += ((float)s2 - ca) * qa.y; f3 += ((float)s3 - cb) * qb.y;
                }
                v0 = f0 * sr0; v1 = f1 * sr0; v2 = f2 * sr1; v3 = f3 * sr1;
            } else {
            int s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            for (int q = 0; q < SL; ++q) {
                const int *pq = ipart + ((size_t)(rw * SL + q) * 32 + lane) * 4 * NO * NR + (r * NO + o) * 4;
                s0 += pq[0]; s1 += pq[1]; s2 += pq[2]; s3 += pq[3];
            }
            const float4 xq = *(const float4 *)(xt + (size_t)(o * 8 + 2 * t) * 2);   // {sum, scale} of streams 2t and 2t + 1
            const float c0 = CEN * (float)__float_as_int(xq.x), c1 = CEN * (float)__float_as_int(xq.z);   // the sums are exact integers; one rounding each from here on
            v0 = ((float)s0 - c0) * (xq.y * sr0); v1 = ((float)s1 - c1) * (xq.w * sr0);
            v2 = ((float)s2 - c0) * (xq.y * sr1); v3 = ((float)s3 - c1) * (xq.w * sr1);
            }
            if (rnd) { v0 = bf16r(v0); v1 = bf16r(v1); v2 = bf16r(v2); v3 = bf16r(v3); }
            if (TOP) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {                // streams 2t and 2t + 1 of this octet
                    Top tp = {live ? (j ? v1 : v0) : -INFINITY, live ? r0 : 0x7fffffff, -INFINITY};
                    const Top lo = {live ? (j ? v3 : v2) : -INFINITY, live ? r1 : 0x7fffffff, -INFINITY};
                    top_merge(tp, lo);
                    #pragma unroll
                    for (int d = 4; d < 32; d <<= 1) {
                        const Top u = {__shfl_xor_sync(0xffffffffu, tp.v, d), __shfl_xor_sync(0xffffffffu, tp.i, d), __shfl_xor_sync(0xffffffffu, tp.s, d)};
                        top_merge(tp, u);
                    }
                    if (g == 0) top[(size_t)(o * 8 + 2 * t + j) * ystride + rsr] = tp;
                }
                continue;
            }
            float *ys = y + (size_t)(o * 8 + 2 * t) * ystride;
            ys[r0] = v0; ys[ystride + r0] = v1; ys[r1] = v2; ys[ystride + r1] = v3;
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------
// Two-stage output layer (V2_CHEAD): a coarse copy of the head over every row, then the exact rows of the best sets.
// The copy (tools/pack_head_coarse.py) holds two bits a weight - four Lloyd-Max levels, as bytes around CEN8 - in the
// fragment order of the same tensor-core operation k_mmq uses, so a lane turns one word into the four A registers of
// an m16n8k32 and the epilogue is the TOP = 1 one, down to the row ids it writes: 127 MB against the exact head's
// 286 MB a step. What a coarse pass cannot do is decide close calls, so the sets it ranks highest are recomputed from
// the exact head (k_mmq with a list), which costs a thousandth of the matrix.
constexpr float CEN8 = 128.0f;
// WR: also write every coarse logit, which the exact pass then overwrites for the sets it recomputes. The fused
// greedy pick needs only the best of a set, so it leaves this off and no logit is ever written.
template <int NO, int WR = 0, int BITS = 2>
__global__ void k_chead(const uint32_t *__restrict__ C, const float *__restrict__ srow, uint32_t lvl,
                        const signed char *__restrict__ x8, const float *__restrict__ xt, Top *top,
                        int N, int K, int nsg, int ystride, float *lg = nullptr, int lgstride = 0,
                        const int *__restrict__ glist = nullptr) { PDL_WAIT();
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int rb = blockIdx.x / nsg, sg = blockIdx.x % nsg, rw = rb * (int)(blockDim.x >> 5) + warp;
    const int gl = glist ? glist[rw] : rw;                   // the set this warp reads; negative is a dead slot
    const int rs = gl < 0 ? 0 : gl;
    const bool live = rs * 16 < N && gl >= 0;
    x8 += (size_t)sg * 8 * NO * K; xt += (size_t)sg * 8 * NO * 2; top += (size_t)sg * 8 * NO * ystride;
    if (WR) lg += (size_t)sg * 8 * NO * lgstride;
    const uint32_t *w = C + (size_t)(live ? rs : 0) * (K / 64) * BITS * 32 + lane;   // one word a half, or one for both
    int acc[NO][4] = {};
    for (int q = 0; q < K / 64; ++q) {
        uint4 xv[NO];
        #pragma unroll
        for (int o = 0; o < NO; ++o) xv[o] = *(const uint4 *)(x8 + (size_t)(o * 8 + g) * K + q * 64 + 16 * t);
        const uint32_t cw1 = BITS == 1 ? w[q * 32] : 0u;
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            const uint32_t cw = BITS == 1 ? (cw1 >> (16 * f)) & 0xFFFFu : w[(q * 2 + f) * 32];
            uint32_t a[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                // Codes -> four level bytes: spread them to nibbles and let the byte permute read the table, which
                // is one instruction for the whole lookup. Two bits a code is four codes a byte of the word; one bit
                // is four codes a nibble, and then a word holds both halves of the column block.
                uint32_t sel;
                if (BITS == 1) { const uint32_t b = (cw >> (4 * i)) & 0xFu, u = (b | (b << 6)) & 0x0303u; sel = (u | (u << 3)) & 0x1111u; }
                else           { const uint32_t b = (cw >> (8 * i)) & 0xFFu, u = (b | (b << 4)) & 0x0F0Fu; sel = (u | (u << 2)) & 0x3333u; }
                a[i] = __byte_perm(lvl, 0, sel);
            }
            #pragma unroll
            for (int o = 0; o < NO; ++o) mma_u8s8(acc[o], a, f ? xv[o].z : xv[o].x, f ? xv[o].w : xv[o].y);
        }
    }
    const int r0 = rs * 16 + g, r1 = r0 + 8;
    const float sr0 = live ? srow[r0] : 0.0f, sr1 = live ? srow[r1] : 0.0f;
    #pragma unroll
    for (int o = 0; o < NO; ++o) {
        const float4 xq = *(const float4 *)(xt + (size_t)(o * 8 + 2 * t) * 2);
        const float c0 = CEN8 * (float)__float_as_int(xq.x), c1 = CEN8 * (float)__float_as_int(xq.z);
        const float v0 = ((float)acc[o][0] - c0) * (xq.y * sr0), v1 = ((float)acc[o][1] - c1) * (xq.w * sr0);
        const float v2 = ((float)acc[o][2] - c0) * (xq.y * sr1), v3 = ((float)acc[o][3] - c1) * (xq.w * sr1);
        if (WR && live) {
            float *ys = lg + (size_t)(o * 8 + 2 * t) * lgstride;
            ys[r0] = v0; ys[lgstride + r0] = v1; ys[r1] = v2; ys[lgstride + r1] = v3;
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            Top tp = {live ? (j ? v1 : v0) : -INFINITY, live ? r0 : 0x7fffffff, -INFINITY};
            const Top lo = {live ? (j ? v3 : v2) : -INFINITY, live ? r1 : 0x7fffffff, -INFINITY};
            top_merge(tp, lo);
            #pragma unroll
            for (int d = 4; d < 32; d <<= 1) {
                const Top u = {__shfl_xor_sync(0xffffffffu, tp.v, d), __shfl_xor_sync(0xffffffffu, tp.i, d), __shfl_xor_sync(0xffffffffu, tp.s, d)};
                top_merge(tp, u);
            }
            // With a list the result goes to the slot, not the set: the next stage then reads a dense array, while
            // the row ids inside it stay the real ones, so a set is still named by its best row divided by sixteen.
            const int ws = glist ? rw : rs;
            if (g == 0 && ws < ystride) top[(size_t)(o * 8 + 2 * t + j) * ystride + ws] = tp;
        }
    }
}
// V2_CHEAD_CHECK=1: the same step decided twice, by the two stages and by the exact head over every row, so the
// disagreements are counted where they happen instead of being guessed from a token sequence that diverges once.
__global__ void k_argmax_only(const Top *top, int nset, int *tok, float *val = nullptr) { PDL_WAIT();   // the pick and its value
    __shared__ Top red[32];
    const Top *tp = top + (size_t)blockIdx.x * nset;
    Top t = {-INFINITY, 0x7fffffff, -INFINITY};
    for (int n = threadIdx.x; n < nset; n += blockDim.x) top_merge(t, tp[n]);
    for (int o = 16; o > 0; o >>= 1) {
        const Top u = {__shfl_xor_sync(0xffffffffu, t.v, o), __shfl_xor_sync(0xffffffffu, t.i, o), __shfl_xor_sync(0xffffffffu, t.s, o)};
        top_merge(t, u);
    }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = t;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int)blockDim.x / 32; ++i) top_merge(t, red[i]);
        tok[blockIdx.x] = picked(t.i);
        if (val) val[blockIdx.x] = t.v;
    }
}
// Both picks carry an exact logit - the two-stage one is recomputed from the exact head - so what a disagreement
// costs is the gap between them, in logits, and that is the number that says whether it matters at all.
__global__ void k_cmp_tok(const int *a, const int *b, int n, unsigned *cnt, const float *va, const float *vb, float *gap) { PDL_WAIT();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        atomicAdd(cnt + 1, 1u);
        if (a[i] != b[i]) {
            atomicAdd(cnt, 1u);
            const float d = vb[i] - va[i];                   // the exact head's best, less what the two stages took
            atomicAdd(gap, d); atomicAdd(gap + 1, d * d);
            atomicMax((int *)(gap + 2), __float_as_int(fmaxf(d, 0.0f)));
        }
    }
}
// Where the set holding the exact best row lies in the coarse order, as a histogram over the steps: this is the one
// number the size of the list has to cover, and it is measured on the states the engine actually visits. One block a
// column; bin b counts a rank below 1 << b.
__global__ void k_chead_rank(const Top *ctop, const Top *xtop, int nset, unsigned *hist) { PDL_WAIT();
    __shared__ int red[32], besti;
    const int tid = threadIdx.x, c = blockIdx.x;
    const Top *cp = ctop + (size_t)c * nset, *xp = xtop + (size_t)c * nset;
    Top b = {-INFINITY, 0x7fffffff, -INFINITY};
    for (int i = tid; i < nset; i += blockDim.x) { const Top one = {xp[i].v, i, -INFINITY}; top_merge(b, one); }
    for (int d = 16; d; d >>= 1) {
        const Top u = {__shfl_xor_sync(0xffffffffu, b.v, d), __shfl_xor_sync(0xffffffffu, b.i, d), -INFINITY};
        top_merge(b, u);
    }
    __shared__ float redv[32];
    if ((tid & 31) == 0) { redv[tid >> 5] = b.v; red[tid >> 5] = b.i; }
    __syncthreads();
    if (tid == 0) {
        Top m = {-INFINITY, 0x7fffffff, -INFINITY};
        for (int i = 0; i < (int)blockDim.x / 32; ++i) { const Top u = {redv[i], red[i], -INFINITY}; top_merge(m, u); }
        besti = m.i;
    }
    __syncthreads();
    const float cv = cp[besti].v;                            // its coarse value, and how many sets beat it
    int n = 0;
    for (int i = tid; i < nset; i += blockDim.x) n += cp[i].v > cv;
    for (int d = 16; d; d >>= 1) n += __shfl_xor_sync(0xffffffffu, n, d);
    if ((tid & 31) == 0) red[tid >> 5] = n;
    __syncthreads();
    if (tid == 0) {
        int r = 0;
        for (int i = 0; i < (int)blockDim.x / 32; ++i) r += red[i];
        int b2 = 0; while ((1 << b2) <= r && b2 < 15) ++b2;  // 0 -> bin 0, 1 -> bin 1, 2..3 -> bin 2, ...
        atomicAdd(hist + b2, 1u);
    }
}
// The sets the exact pass recomputes: the set holding each column's best coarse value, which is reserved outright,
// plus the sets within a cut of that best, the union over the columns. The cut is the last bin of a histogram of
// (best - value) whose count still fits a column's budget, so marking cannot overflow the list; where a column's
// distribution is so flat that even the first bin does not fit, the cut closes and the reservation is all that
// column gets - which is why the reservation exists. The tail of the list is -1: a slot the exact pass skips.
constexpr int CPB = 32;                                      // bins of the cut
constexpr float CPR = 16.0f;                                 // over this many logits below the best
constexpr int CPC = 64;                                      // columns it can reserve a slot for
__global__ void k_cpick(const Top *ctop, int nset, int ns, int ngl, int k, int *glist, int *cnt) { PDL_WAIT();
    extern __shared__ unsigned char mark[];
    __shared__ int hist[CPB], cut, red[32], redi[32], res[CPC];
    __shared__ float bestv[CPC];
    const int tid = threadIdx.x, nt = blockDim.x, nc = min(ns, CPC);
    for (int i = tid; i < nset; i += nt) mark[i] = 0;
    // The best set of every column, and its value: a top merge over the sets, then over the warps.
    for (int c = 0; c < nc; ++c) {
        const Top *tp = ctop + (size_t)c * nset;
        Top b = {-INFINITY, 0x7fffffff, -INFINITY};
        for (int i = tid; i < nset; i += nt) { const Top one = {tp[i].v, i, -INFINITY}; top_merge(b, one); }
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            const Top u = {__shfl_xor_sync(0xffffffffu, b.v, d), __shfl_xor_sync(0xffffffffu, b.i, d), -INFINITY};
            top_merge(b, u);
        }
        if ((tid & 31) == 0) { red[tid >> 5] = __float_as_int(b.v); redi[tid >> 5] = b.i; }
        __syncthreads();
        if (tid == 0) {
            Top m = {-INFINITY, 0x7fffffff, -INFINITY};
            for (int i = 0; i < (nt >> 5); ++i) { const Top u = {__int_as_float(red[i]), redi[i], -INFINITY}; top_merge(m, u); }
            bestv[c] = m.v; res[c] = m.i;
        }
        __syncthreads();
    }
    // The cut of every column: the budget's worth of sets with the highest coarse value, found by a histogram of
    // (best - value) and then a second one inside the bin the cut falls in. One bin alone can hold thousands of sets
    // where the distribution is flat, and a cut that stopped at a bin boundary then kept almost nothing - which is
    // what made a column in that state pick a token the exact head would not have.
    for (int c = 0; c < nc; ++c) {
        const Top *tp = ctop + (size_t)c * nset;
        const int budget = max(4, min(k, (ngl - nc) / nc));   // what a column needs, not what the list holds
        for (int i = tid; i < CPB; i += nt) hist[i] = 0;
        __syncthreads();
        for (int i = tid; i < nset; i += nt) {
            const float d = bestv[c] - tp[i].v;
            if (d < CPR) atomicAdd(&hist[(int)(d * (CPB / CPR))], 1);
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, k = CPB;
            for (int b = 0; b < CPB; ++b) { const int a2 = acc + hist[b]; if (a2 > budget) { k = b; break; } acc = a2; }
            cut = k; hist[CPB - 1] = budget - acc;           // what is left for the bin the cut falls in
        }
        __syncthreads();
        const float w = CPR / CPB, lo = bestv[c] - (float)cut * w;
        int rem = 0;
        if (cut < CPB) {                                     // refine: the same count inside that bin
            rem = hist[CPB - 1];
            __syncthreads();
            for (int i = tid; i < CPB; i += nt) hist[i] = 0;
            __syncthreads();
            for (int i = tid; i < nset; i += nt) {
                const float d = lo - tp[i].v;                // inside the bin, below its upper edge
                if (d >= 0 && d < w) atomicAdd(&hist[(int)(d * (CPB / w))], 1);
            }
            __syncthreads();
            if (tid == 0) {
                int acc = 0, k = CPB;
                for (int b = 0; b < CPB; ++b) { const int a2 = acc + hist[b]; if (a2 > rem) { k = b; break; } acc = a2; }
                cut = k;
            }
            __syncthreads();
        }
        const float lim = cut == CPB && rem == 0 ? bestv[c] - CPR : lo - (float)cut * (w / CPB);
        for (int i = tid; i < nset; i += nt) if (tp[i].v >= lim) mark[i] = 1;
        __syncthreads();
    }
    // The reserved sets take the first slots; the marked ones follow, each once.
    for (int c = tid; c < nc; c += nt) { glist[c] = res[c]; mark[res[c]] = 2; }
    if (tid == 0) *cnt = nc;
    __syncthreads();
    for (int i = tid; i < nset; i += nt) if (mark[i] == 1) { const int p = atomicAdd(cnt, 1); if (p < ngl) glist[p] = i; }
    __syncthreads();
    for (int i = min(*cnt, ngl) + tid; i < ngl; i += nt) glist[i] = -1;
}

// Tail of an input stage for k_mmq: xs (shared, K floats) is rotated, x~ = H diag(sign) x with H the Hadamard
// transform of blocks of QB columns (unnormalized: 1 / sqrt(QB) is folded into the row scales), and rounded to int8
// with one scale per vector (max |x~| -> 127), in the fragment order of the integer product: inside every 64
// columns, column 32 f + 16 h + 4 t + e is byte 16 t + 8 f + 4 h + e.
// A thread owns E consecutive values (blockDim = K / E). The levels inside its E values run in registers, the next
// five by shuffles inside the warp, and only the levels across warps go through shared memory, radix 4, the last
// of them without a write-back. Maximum and sum are reduced with atomics (integers: independent of the order).
// xt: {int sum of x8, float scale} per stream.
__host__ __device__ constexpr int qblock(int k) { int b = 1; while (k % (2 * b) == 0 && 2 * b <= 4096) b *= 2; return b; }
template <int K, int E>
__device__ __forceinline__ void emit_q(float *xs, const float *sg, signed char *x8, float *xt) {
    __shared__ int qmax;
    constexpr int QB = qblock(K), WD = 32 * E;               // WD: values per warp
    const int t = threadIdx.x, lane = t & 31, i0 = t * E;
    if (t == 0) { qmax = 0; *(int *)xt = 0; }
    float v[E];
    #pragma unroll
    for (int e = 0; e < E; e += 4) {
        const float4 a = *(const float4 *)(xs + i0 + e), g = sg ? *(const float4 *)(sg + i0 + e) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);   // sg null: xs carries the signs (x * 1 is x)
        v[e] = a.x * g.x; v[e + 1] = a.y * g.y; v[e + 2] = a.z * g.z; v[e + 3] = a.w * g.w;
    }
    #pragma unroll
    for (int h = 1; h < E; h <<= 1)
        #pragma unroll
        for (int e = 0; e < E; ++e) if (!(e & h)) { const float u = v[e], w = v[e + h]; v[e] = u + w; v[e + h] = u - w; }
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1)
        #pragma unroll
        for (int e = 0; e < E; ++e) { const float o = __shfl_xor_sync(0xffffffffu, v[e], d); v[e] = (lane & d) ? o - v[e] : v[e] + o; }
    #pragma unroll
    for (int D = WD; D < QB; ) {                             // levels across warps
        #pragma unroll
        for (int e = 0; e < E; e += 4) *(float4 *)(xs + i0 + e) = make_float4(v[e], v[e + 1], v[e + 2], v[e + 3]);
        __syncthreads();
        if (D * 4 <= QB) {
            const int j = (i0 / D) & 3; const float *base = xs + i0 - j * D;
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                const float u0 = base[e], u1 = base[e + D], u2 = base[e + 2 * D], u3 = base[e + 3 * D];
                const float p = (j & 1) ? u0 - u1 : u0 + u1, q = (j & 1) ? u2 - u3 : u2 + u3;
                v[e] = (j & 2) ? p - q : p + q;
            }
            D *= 4;
        } else {
            const int j = (i0 / D) & 1; const float *base = xs + i0 - j * D;
            #pragma unroll
            for (int e = 0; e < E; ++e) v[e] = j ? base[e] - base[e + D] : base[e] + base[e + D];
            D *= 2;
        }
        if (D < QB) __syncthreads();                         // everyone has read before the next write-back
    }
    float m = 0;
    #pragma unroll
    for (int e = 0; e < E; ++e) m = fmaxf(m, fabsf(v[e]));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) atomicMax(&qmax, __float_as_int(m));      // non-negative floats order like their bits
    __syncthreads();
    const float mx = __int_as_float(qmax), inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    int sum = 0;
    #pragma unroll
    for (int e = 0; e < E; e += 4) {
        const int c = (i0 + e) & 63;
        const int q0 = (int)rintf(v[e] * inv), q1 = (int)rintf(v[e + 1] * inv), q2 = (int)rintf(v[e + 2] * inv), q3 = (int)rintf(v[e + 3] * inv);
        *(uint32_t *)(x8 + ((i0 + e) & ~63) + ((c >> 2) & 3) * 16 + (c >> 5) * 8 + ((c >> 4) & 1) * 4) =
            (uint32_t)(q0 & 255) | (uint32_t)(q1 & 255) << 8 | (uint32_t)(q2 & 255) << 16 | (uint32_t)(q3 & 255) << 24;
        sum += q0 + q1 + q2 + q3;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) atomicAdd((int *)xt, sum);
    if (t == 0) xt[1] = mx * (1.0f / 127.0f);
}

// Tail of every input stage: xs (shared, K bf16-valued floats) -> bf16 bits and the 64-wide group sums.
template <int K>
__device__ __forceinline__ void emit_x(const float *xs, uint16_t *xb, float *gs) {
    // Fragment order inside every 16 columns: lane t of the product reads columns 2t, 2t+1, 2t+8, 2t+9 as one 8-byte load.
    for (int i = threadIdx.x; i < K; i += blockDim.x) {
        const int j = i & 15, q = ((j & 6) << 1) | ((j & 8) >> 2) | (j & 1);
        xb[(i & ~15) + q] = (uint16_t)(__float_as_uint(xs[i]) >> 16);
    }
    for (int g = threadIdx.x; g < K / 64; g += blockDim.x) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int i = 0; i < 64; i += 4) { s0 += xs[g * 64 + i]; s1 += xs[g * 64 + i + 1]; s2 += xs[g * 64 + i + 2]; s3 += xs[g * 64 + i + 3]; }
        gs[g] = (s0 + s1) + (s2 + s3);
    }
}

// Input stages, one block per stream. All per-stream buffers are [streams][stride].
// Residual + RMS norm, the arithmetic of v1's MODE 1 with H / 4 threads (one float4 each): v = add ? bf16(x + r) : x,
// input = bf16(w * v * rsqrt(mean(v^2) + eps)) with the fp32-pair norm; v goes to h_out when add is set.
// E4: values a thread, four or more. More values a thread means fewer levels of the rotation that have to cross a
// warp, and the rotation is latency - dependent round trips through shared memory - so this is the same lever that
// the activation stage gained from (V2_NORM_TH names the thread count; H / E4 threads).
template <int E4 = 4>
__global__ void k_prep_norm(const float *x, const float *r, const float *w, float *h_out, int add, uint16_t *xb, float *gs, const float *qs) { PDL_WAIT();
    __shared__ __align__(16) float xs[H];
    __shared__ float aux[H / 128], auxl[H / 128];
    constexpr int NV = E4 / 4;                               // float4s a thread
    const int b = blockIdx.x, t = threadIdx.x, lane = t & 31, warp = t >> 5;
    float4 v[NV], ww[NV];
    #pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int j = t * NV + i;
        v[i] = ((const float4 *)(x + (size_t)b * H))[j];
        ww[i] = ((const float4 *)w)[j];
        if (add) {
            const float4 q = ((const float4 *)(r + (size_t)b * H))[j];
            v[i].x = bf16r(v[i].x + q.x); v[i].y = bf16r(v[i].y + q.y); v[i].z = bf16r(v[i].z + q.z); v[i].w = bf16r(v[i].w + q.w);
        }
    }
    float hi = 0, lo = 0;
    #pragma unroll
    for (int i = 0; i < NV; ++i) {
        two_sum(hi, lo, v[i].x * v[i].x, 0.0f); two_sum(hi, lo, v[i].y * v[i].y, 0.0f);
        two_sum(hi, lo, v[i].z * v[i].z, 0.0f); two_sum(hi, lo, v[i].w * v[i].w, 0.0f);
    }
    for (int o = 16; o > 0; o >>= 1) two_sum(hi, lo, __shfl_xor_sync(0xffffffffu, hi, o), __shfl_xor_sync(0xffffffffu, lo, o));
    if (lane == 0) { aux[warp] = hi; auxl[warp] = lo; }
    __syncthreads();
    if (t == 0) {
        float th = 0, tl = 0;
        for (int i = 0; i < H / (32 * E4); ++i) two_sum(th, tl, aux[i], auxl[i]);
        inv_rms(th, tl, 1.0f / H, aux[0], aux[1]);
    }
    __syncthreads();
    const float ih = aux[0], il = aux[1];
    #pragma unroll
    for (int i = 0; i < NV; ++i) {
        const int j = t * NV + i;
        if (add) ((float4 *)(h_out + (size_t)b * H))[j] = v[i];
        ((float4 *)xs)[j] = make_float4(norm_mul(ww[i].x, v[i].x, ih, il), norm_mul(ww[i].y, v[i].y, ih, il),
                                        norm_mul(ww[i].z, v[i].z, ih, il), norm_mul(ww[i].w, v[i].w, ih, il));
    }
    __syncthreads();
    if (qs) emit_q<H, E4>(xs, qs, (signed char *)xb + (size_t)b * H, gs + (size_t)b * 2); else emit_x<H>(xs, xb + (size_t)b * H, gs + (size_t)b * (H / 64));
}
// x as given (attention output).
__global__ void k_prep_copy(const float *x, uint16_t *xb, float *gs, const float *qs) { PDL_WAIT();
    __shared__ float xs[H];
    const int b = blockIdx.x;
    for (int i = threadIdx.x; i < H; i += blockDim.x) xs[i] = x[(size_t)b * H + i];
    __syncthreads();
    if (qs) emit_q<H, H / 512>(xs, qs, (signed char *)xb + (size_t)b * H, gs + (size_t)b * 2); else emit_x<H>(xs, xb + (size_t)b * H, gs + (size_t)b * (H / 64));
}
// Gated DeltaNet output (v1's MODE 3): per-head RMS norm of y, times silu(z) and the norm weight (128 wide).
// LH * 32 threads: warp = value head, a lane holds four values.
__global__ void k_prep_gdn(const float *yv, const float *sz, const float *w, uint16_t *xb, float *gs, const float *qs) { PDL_WAIT();
    __shared__ float xs[H];
    const int b = blockIdx.x, hd = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const float *v = yv + (size_t)b * H + hd * LD + lane * 4, *z = sz + (size_t)b * H + hd * LD + lane * 4, *wq = w + lane * 4;
    float ss = v[0] * v[0];
    ss = fmaf(v[1], v[1], ss); ss = fmaf(v[2], v[2], ss); ss = fmaf(v[3], v[3], ss);
    ss = warp_sum(ss);
    const float a = 1.0f / sqrtf(ss / LD + EPS);
    #pragma unroll
    for (int i = 0; i < 4; ++i) xs[hd * LD + lane * 4 + i] = bf16r(z[i] * (wq[i] * (v[i] * a)));
    __syncthreads();
    if (qs) emit_q<H, 4>(xs, qs, (signed char *)xb + (size_t)b * H, gs + (size_t)b * 2); else emit_x<H>(xs, xb + (size_t)b * H, gs + (size_t)b * (H / 64));
}
// MLP activation: input = bf16(silu(gate) * up); the rows of gate+up come interleaved (gate, up) and bf16-rounded.
constexpr int QE_ACT = INTER / 768;                        // values per thread of k_prep_act with the int8 tail (768 threads)
constexpr int ACT_GR = INTER / qblock(INTER);     // rotation groups of the activation: one block each in k_prep_act_g
constexpr size_t ACT_DYN = INTER * 4 + 256 > 48 * 1024 ? (size_t)INTER * 4 : 0;   // above the static limit: dynamic shared memory
__global__ void k_prep_act(const float *gu, uint16_t *xb, float *gs, const float *qs) { PDL_WAIT();
#if M_INTER * 4 + 256 > 48 * 1024
    extern __shared__ float xs[];
#else
    __shared__ float xs[INTER];
#endif
    const int b = blockIdx.x;
    for (int i = threadIdx.x; i < INTER; i += blockDim.x) {
        const float2 p = ((const float2 *)(gu + (size_t)b * N_GU))[i];
        xs[i] = bf16r(silu(p.x) * p.y);
    }
    __syncthreads();
    if (qs) emit_q<INTER, QE_ACT>(xs, qs, (signed char *)xb + (size_t)b * INTER, gs + (size_t)b * 2); else emit_x<INTER>(xs, xb + (size_t)b * INTER, gs + (size_t)b * (INTER / 64));
}
// The activation stage over one block a rotation group instead of one block for the whole vector. The rotation is
// independent inside a group of QB values; the scale and the integer sum are not, so each group leaves its maximum in
// device memory, counts itself in, and every block takes the maximum over the groups once all have arrived. One block
// then moves 16 KB instead of one block moving the whole 49 KB, and the stage's microseconds are latency.
// A counter is never cleared: a step adds exactly ngr to it, so a block waits for ngr * step.
__device__ unsigned g_actc[4096];                        // one count a (layer, column)
__device__ int g_actv[32768];                            // and eight maxima a count: one a rotation group
template <int TH>
__global__ void k_prep_act_g(const float *gu, const float *sg, signed char *x8, float *xt, int slot, int ngr, int xts = 2) { PDL_WAIT();
    constexpr int QB = qblock(INTER), E = QB / TH, WD = 32 * E;
    __shared__ float xs[QB];
    const int b = blockIdx.x / ACT_GR, gr = blockIdx.x % ACT_GR;   // the launch always covers every group; ngr says how many join their scale
    const int t = threadIdx.x, lane = t & 31, i0 = t * E;
    const int key = slot * 64 + b;
    gu += (size_t)b * 2 * INTER + (size_t)gr * 2 * QB;
    sg += (size_t)gr * QB; x8 += (size_t)b * INTER + (size_t)gr * QB;
    const bool own = xts > 2;                                // a cell of its own a group; ngr > 1 still joins the scale
    xt += (size_t)b * xts + (own ? (size_t)gr * 2 : 0);
    if ((own || gr == 0) && t == 0) *(int *)xt = 0;           // the integer sum this block's warps add to
    if (own) __syncthreads();
    float v[E];
    #pragma unroll
    for (int e = 0; e < E; ++e) { const float2 q = ((const float2 *)gu)[i0 + e]; xs[i0 + e] = bf16r(silu(q.x) * q.y); }
    __syncthreads();
    #pragma unroll
    for (int e = 0; e < E; e += 4) {
        const float4 a = *(const float4 *)(xs + i0 + e), g = sg ? *(const float4 *)(sg + i0 + e) : make_float4(1.0f, 1.0f, 1.0f, 1.0f);   // sg null: xs carries the signs (x * 1 is x)
        v[e] = a.x * g.x; v[e + 1] = a.y * g.y; v[e + 2] = a.z * g.z; v[e + 3] = a.w * g.w;
    }
    #pragma unroll
    for (int h = 1; h < E; h <<= 1)
        #pragma unroll
        for (int e = 0; e < E; ++e) if (!(e & h)) { const float u = v[e], w = v[e + h]; v[e] = u + w; v[e + h] = u - w; }
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1)
        #pragma unroll
        for (int e = 0; e < E; ++e) { const float o = __shfl_xor_sync(0xffffffffu, v[e], d); v[e] = (lane & d) ? o - v[e] : v[e] + o; }
    #pragma unroll
    for (int D = WD; D < QB; ) {
        #pragma unroll
        for (int e = 0; e < E; e += 4) *(float4 *)(xs + i0 + e) = make_float4(v[e], v[e + 1], v[e + 2], v[e + 3]);
        __syncthreads();
        if (D * 4 <= QB) {
            const int j = (i0 / D) & 3; const float *base = xs + i0 - j * D;
            #pragma unroll
            for (int e = 0; e < E; ++e) {
                const float u0 = base[e], u1 = base[e + D], u2 = base[e + 2 * D], u3 = base[e + 3 * D];
                const float p = (j & 1) ? u0 - u1 : u0 + u1, q = (j & 1) ? u2 - u3 : u2 + u3;
                v[e] = (j & 2) ? p - q : p + q;
            }
            D *= 4;
        } else {
            const int j = (i0 / D) & 1; const float *base = xs + i0 - j * D;
            #pragma unroll
            for (int e = 0; e < E; ++e) v[e] = j ? base[e] - base[e + D] : base[e] + base[e + D];
            D *= 2;
        }
        if (D < QB) __syncthreads();
    }
    // the group's own maximum, then the maximum over the groups
    __shared__ int lmax;
    if (t == 0) lmax = 0;
    __syncthreads();
    float m = 0;
    #pragma unroll
    for (int e = 0; e < E; ++e) m = fmaxf(m, fabsf(v[e]));
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) atomicMax(&lmax, __float_as_int(m));       // non-negative floats order like their bits
    __syncthreads();
    if (t == 0 && ngr > 1) {
        // The arrival number says which round this block belongs to, and it waits for that round to fill. Nothing is
        // ever reset and nothing is tied to the step: a column that joins the sequence later than another, which is
        // what a pass does, then has its own count and cannot wait for a round that will never come.
        *(volatile int *)&g_actv[key * 8 + gr] = lmax;
        __threadfence();
        const unsigned old = atomicAdd(&g_actc[key], 1u), target = (old / (unsigned)ngr + 1) * (unsigned)ngr;
        volatile unsigned *c = &g_actc[key];
        while (*c < target) __nanosleep(64);
        int mm = 0;
        for (int i = 0; i < ngr; ++i) mm = max(mm, *(volatile int *)&g_actv[key * 8 + i]);
        lmax = mm;
    }
    __syncthreads();
    const float mx = __int_as_float(lmax), inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    int sum = 0;
    #pragma unroll
    for (int e = 0; e < E; e += 4) {
        const int c = (i0 + e) & 63;
        const int q0 = (int)rintf(v[e] * inv), q1 = (int)rintf(v[e + 1] * inv), q2 = (int)rintf(v[e + 2] * inv), q3 = (int)rintf(v[e + 3] * inv);
        *(uint32_t *)(x8 + ((i0 + e) & ~63) + ((c >> 2) & 3) * 16 + (c >> 5) * 8 + ((c >> 4) & 1) * 4) =
            (uint32_t)(q0 & 255) | (uint32_t)(q1 & 255) << 8 | (uint32_t)(q2 & 255) << 16 | (uint32_t)(q3 & 255) << 24;
        sum += q0 + q1 + q2 + q3;
    }
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) atomicAdd((int *)xt, sum);
    if ((own || gr == 0) && t == 0) xt[1] = mx * (1.0f / 127.0f);
}
// Final norm before the output layer, the arithmetic of v1's k_head (256 threads).
__global__ void k_prep_head(const float *h, const float *r, const float *w, uint16_t *xb, float *gs, const float *qs, float *xn) { PDL_WAIT();   // xn: the normalized vector, for the draft head (or null)
    __shared__ float xs[H];
    __shared__ float red[256];
    const int b = blockIdx.x;
    float ss = 0;
    for (int i = threadIdx.x; i < H; i += 256) { const float v = bf16r(h[(size_t)b * H + i] + r[(size_t)b * H + i]); xs[i] = v; ss = fmaf(v, v, ss); }
    const float inv = 1.0f / sqrtf(block_sum(ss, red) / H + EPS);
    for (int i = threadIdx.x; i < H; i += 256) { xs[i] = bf16r(w[i] * (xs[i] * inv)); if (xn) xn[(size_t)b * H + i] = xs[i]; }
    __syncthreads();
    if (qs) emit_q<H, H / 256>(xs, qs, (signed char *)xb + (size_t)b * H, gs + (size_t)b * 2); else emit_x<H>(xs, xb + (size_t)b * H, gs + (size_t)b * (H / 64));
}
// A knob's value, or the default when it is unset or set to nothing. V2_X= reads as 0 through atoi, which silently
// turns a knob off instead of leaving it alone - found on another card while checking a gate, after it had already
// cost that session a confused measurement.
static int envi(const char *name, int def) {
    const char *v = getenv(name);
    return v && *v ? atoi(v) : def;
}


// One active stream (a lone request) with the own format: the input stage runs inside every block of the product
// that reads it, so it is not a kernel of its own between two products. Each block builds the rotated int8 vector
// of stream 0 in shared memory with the arithmetic of the k_prep_* kernels (the same butterflies in the same order,
// the same reductions), then runs k_mmq's loop for that one stream. Block 0 writes what the stage leaves behind
// (the residual stream). PRE: 1 norm (k_prep_norm), 2 copy, 3 DeltaNet output, 4 MLP activation.
// K / E threads; PRE 1 to 3 need E == 4 (a float4 per thread, a warp per DeltaNet head).
// Weight conveyor for one stream: touch one word per 32-byte sector of a matrix's tiles, so that the product that
// reads them a few kernels later finds them in the L2 cache. Runs beside the input stages, DeltaNet and attention,
// during which the memory would otherwise be idle (v1's k_prefetch, here one launch per matrix, ordered by events).
template <int U>                                            // U loads in flight per thread
__global__ void k_pf1(const unsigned *p, size_t n32, unsigned *sink) { PDL_WAIT();
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, total = (size_t)gridDim.x * blockDim.x;
    unsigned acc = 0;
    for (size_t i = tid; i < n32; i += U * total) {
        unsigned v[U];
        #pragma unroll
        for (int u = 0; u < U; ++u) v[u] = i + u * total < n32 ? p[(i + u * total) * 8] : 0u;
        #pragma unroll
        for (int u = 0; u < U; ++u) acc ^= v[u];
    }
    if (acc == 0x9E3779B9u && threadIdx.x == 0) sink[blockIdx.x & 31] = acc;   // keeps the loads alive
}
// The draft head (mtp.* of the checkpoint, tools/pack_mtp.py): its input is fc([norm_e(embedding of the token just
// picked), norm_h(the model's final-normed hidden state)]). This stage writes that concatenation (2 H wide) as the
// input of the fc product; the head's matrices are 4-bit tiles read with bf16 activations.
__global__ void k_prep_mtp(const float *emb, const float *hf, const float *ne, const float *nh, uint16_t *xb, float *gs) { PDL_WAIT();
    __shared__ float xs[2 * H];
    __shared__ float red[256];
    const int b = blockIdx.x;
    emb += (size_t)b * H; hf += (size_t)b * H;
    float sa = 0, sh = 0;
    for (int i = threadIdx.x; i < H; i += 256) { sa = fmaf(emb[i], emb[i], sa); sh = fmaf(hf[i], hf[i], sh); }
    const float ia = 1.0f / sqrtf(block_sum(sa, red) / H + EPS);
    const float ih = 1.0f / sqrtf(block_sum(sh, red) / H + EPS);
    for (int i = threadIdx.x; i < H; i += 256) { xs[i] = bf16r(ne[i] * (emb[i] * ia)); xs[H + i] = bf16r(nh[i] * (hf[i] * ih)); }
    __syncthreads();
    emit_x<2 * H>(xs, xb + (size_t)b * 2 * H, gs + (size_t)b * (2 * H / 64));
}
// The token a column's draft is conditioned on: the one the caller forces (inside a prompt) or the pick just made.
// One tap of the convolution window, saved and put back. A pass of three columns writes the window of positions
// p, p + 1 and p + 2, and (p + 2) & 3 is the slot of p - 2 - the oldest tap a restart at p + 1 still reads. So
// before such a pass that one slot of every channel is kept, and if the first draft is rejected it goes back.
__global__ void k_tap_save(const float *ring, float *snap, int n, const int *slot) { PDL_WAIT();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) snap[i] = ring[(size_t)i * 4 + *slot];
}
__global__ void k_tap_back(float *ring, const float *snap, int n, const int *slot) { PDL_WAIT();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) ring[(size_t)i * 4 + *slot] = snap[i];
}
__global__ void k_mtp_tok(const int *pick, const int *force, int *mtok) { PDL_WAIT(); const int c = threadIdx.x; mtok[c] = force[c] >= 0 ? force[c] : pick[c]; }
// DP = 1: no tensor core. One stream fills one of the 8 columns of an integer tensor-core product; four byte dot
// products (dp4a) per lane give the same integer sums from the same registers: a lane's four weight words are rows
// g and g + 8 at columns 4t .. 4t + 3 and 16 + 4t .. 16 + 4t + 3 of a slab of 32, and its two activation words are
// those columns. The lanes of a row (t = 0 .. 3) are added up at the end.
__device__ __forceinline__ int dp4a_us(int c, uint32_t a, uint32_t b) {
    asm volatile("dp4a.u32.s32 %0, %1, %2, %0;" : "+r"(c) : "r"(a), "r"(b));
    return c;
}
template <int CODE, int PRE, int E, int DP>
__global__ void k_mmq1(const unsigned char *T, Pre1 p, const float *srow, float *y, int N, int RW, int SL, int rnd) { PDL_WAIT();
    constexpr int K = PRE == 4 ? INTER : H;
    constexpr int W = CODE == 2 ? 24 : CODE == 3 ? 28 : 32, KS = CODE == 2 ? 12 : CODE == 3 ? 6 : 8, CW = CODE == 2 ? 24 : CODE == 3 ? 12 : 16;
    constexpr float CEN = CODE == 2 ? 32347.0f / 256.0f : CODE == 3 ? 21.0f : 28.5f;
    extern __shared__ __align__(16) float sm1[];             // xs [K] | x8 [K bytes] | {sum, scale} | sums [threads][4]
    __shared__ float aux[H / 128], auxl[H / 128];
    float *xs = sm1, *xt = sm1 + K + K / 4;
    signed char *x8 = (signed char *)(sm1 + K);
    int *ipart = (int *)(sm1 + K + K / 4 + 4);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    if (PRE == 1) {
        float4 v = ((const float4 *)p.a)[tid];
        const float4 ww = ((const float4 *)p.w)[tid];
        if (p.add) {
            const float4 q = ((const float4 *)p.b)[tid];
            v.x = bf16r(v.x + q.x); v.y = bf16r(v.y + q.y); v.z = bf16r(v.z + q.z); v.w = bf16r(v.w + q.w);
        }
        float hi = 0, lo = 0;
        two_sum(hi, lo, v.x * v.x, 0.0f); two_sum(hi, lo, v.y * v.y, 0.0f); two_sum(hi, lo, v.z * v.z, 0.0f); two_sum(hi, lo, v.w * v.w, 0.0f);
        for (int o = 16; o > 0; o >>= 1) two_sum(hi, lo, __shfl_xor_sync(0xffffffffu, hi, o), __shfl_xor_sync(0xffffffffu, lo, o));
        if (lane == 0) { aux[warp] = hi; auxl[warp] = lo; }
        __syncthreads();
        if (tid == 0) {
            float th = 0, tl = 0;
            for (int i = 0; i < H / 128; ++i) two_sum(th, tl, aux[i], auxl[i]);
            inv_rms(th, tl, 1.0f / H, aux[0], aux[1]);
        }
        __syncthreads();
        const float ih = aux[0], il = aux[1];
        if (p.add && blockIdx.x == 0) ((float4 *)p.hout)[tid] = v;
        ((float4 *)xs)[tid] = make_float4(norm_mul(ww.x, v.x, ih, il), norm_mul(ww.y, v.y, ih, il), norm_mul(ww.z, v.z, ih, il), norm_mul(ww.w, v.w, ih, il));
    } else if (PRE == 2) {
        ((float4 *)xs)[tid] = ((const float4 *)p.a)[tid];
    } else if (PRE == 3) {
        const float *v = p.a + warp * LD + lane * 4, *z = p.b + warp * LD + lane * 4, *wq = p.w + lane * 4;
        float ss = v[0] * v[0];
        ss = fmaf(v[1], v[1], ss); ss = fmaf(v[2], v[2], ss); ss = fmaf(v[3], v[3], ss);
        ss = warp_sum(ss);
        const float a = 1.0f / sqrtf(ss / LD + EPS);
        #pragma unroll
        for (int i = 0; i < 4; ++i) xs[warp * LD + lane * 4 + i] = bf16r(z[i] * (wq[i] * (v[i] * a)));
    } else {
        #pragma unroll
        for (int e = 0; e < E; ++e) { const float2 q = ((const float2 *)p.a)[tid * E + e]; xs[tid * E + e] = bf16r(silu(q.x) * q.y); }
    }
    __syncthreads();
    emit_q<K, E>(xs, p.qs, x8, xt);
    __syncthreads();
    const int g = lane >> 2, t = lane & 3, rw = warp / SL, sl = warp % SL, KT = K / 512, rs = blockIdx.x * RW + rw;
    int acc[4] = {};
    if (rs * 16 < N) for (int kt = sl * KT / SL; kt < (sl + 1) * KT / SL; ++kt) {
        uint32_t w[CW], fwv[4];
        const uint4 *pt = (const uint4 *)(T + ((size_t)rs * KT + kt) * (W / 4) * 512) + lane;
        #pragma unroll
        for (int c = 0; c < CW / 4; ++c) { const uint4 v = pt[c * 32]; w[4 * c] = v.x; w[4 * c + 1] = v.y; w[4 * c + 2] = v.z; w[4 * c + 3] = v.w; }
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            if (CODE != 2 && !(q & 1)) { const uint4 v = pt[(CW / 4 + q / 2) * 32]; fwv[0] = v.x; fwv[1] = v.y; fwv[2] = v.z; fwv[3] = v.w; }
            // stream 0 is column 0 of the 8: the lanes of the other columns hold zeros
            const uint4 xv = DP || g == 0 ? *(const uint4 *)(x8 + kt * 512 + q * 64 + 16 * t) : make_uint4(0, 0, 0, 0);
            #pragma unroll
            for (int f = 0; f < 2; ++f) {
                const int m = q * 2 + f;
                uint32_t a[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int bit = (63 - (m * 4 + i)) * KS, i0 = bit >> 5, sh = bit & 31;
                    uint32_t x = sh ? __funnelshift_r(w[i0], w[(i0 + 1) % CW], sh) : w[i0];
                    if (CODE == 2) {
                        const uint32_t r1 = x * (i == 0 ? 0x229C08B7u : i == 1 ? 0x1721C301u : i == 2 ? 0x1CBE79B1u : 0xEF93FDEDu);
                        a[i] = (r1 & 0x87878787u) * 0x11u + r1;
                        continue;
                    }
                    if (CODE == 3) x &= 0x00FFFFFFu;
                    const uint32_t A = x * (i == 0 ? 0xA4B0A0D3u : i == 1 ? 0x56A38BFBu : i == 2 ? 0x67BC822Du : 0xED744423u);
                    uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
                    if (CODE == 4) c += (x * (i == 0 ? 0xCA260199u : i == 1 ? 0xE0A3BAE7u : i == 2 ? 0x30541CA5u : 0x6764AA37u)) & 0x0F0F0F0Fu;
                    const uint32_t fw = fwv[m & 3];
                    a[i] = c + ((i == 0 ? fw << 2 : i == 1 ? fw : fw >> (2 * i - 2)) & 0x0C0C0C0Cu);
                }
                const uint32_t b0 = f ? xv.z : xv.x, b1 = f ? xv.w : xv.y;
                if (DP) { acc[0] = dp4a_us(dp4a_us(acc[0], a[0], b0), a[2], b1); acc[2] = dp4a_us(dp4a_us(acc[2], a[1], b0), a[3], b1); }
                else mma_u8s8(acc, a, b0, b1);
            }
        }
    }
    if (DP) {                                                // a row's four lanes hold its sum in four parts
        acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], 1); acc[0] += __shfl_xor_sync(0xffffffffu, acc[0], 2);
        acc[2] += __shfl_xor_sync(0xffffffffu, acc[2], 1); acc[2] += __shfl_xor_sync(0xffffffffu, acc[2], 2);
    }
    if (t == 0) { ipart[(warp * 8 + g) * 2] = acc[0]; ipart[(warp * 8 + g) * 2 + 1] = acc[2]; }   // column 0: rows g and g + 8
    __syncthreads();
    if (sl == 0 && t == 0 && rs * 16 < N) {
        int s0 = 0, s2 = 0;
        for (int q = 0; q < SL; ++q) { const int *pq = ipart + ((rw * SL + q) * 8 + g) * 2; s0 += pq[0]; s2 += pq[1]; }
        const int r0 = rs * 16 + g, r1 = r0 + 8;
        const float c0 = CEN * (float)__float_as_int(xt[0]);
        float v0 = ((float)s0 - c0) * (xt[1] * srow[r0]), v2 = ((float)s2 - c0) * (xt[1] * srow[r1]);
        if (rnd) { v0 = bf16r(v0); v2 = bf16r(v2); }
        y[r0] = v0; y[r1] = v2;
    }
}
// Greedy pick per stream: best logit (lowest index on ties), margin to the second best; advances the stream.
__global__ void k_argmax_b(const float *logits, int *tok, int *out, float *margin, int *st, int ctx) { PDL_WAIT();
    __shared__ Top red[32];
    const int b = blockIdx.x;
    const float *lg = logits + (size_t)b * V;
    Top t = {-INFINITY, 0x7fffffff, -INFINITY};
    for (int n = threadIdx.x; n < V; n += blockDim.x) { const Top one = {lg[n], n, -INFINITY}; top_merge(t, one); }
    for (int o = 16; o > 0; o >>= 1) {
        Top u = {__shfl_xor_sync(0xffffffffu, t.v, o), __shfl_xor_sync(0xffffffffu, t.i, o), __shfl_xor_sync(0xffffffffu, t.s, o)};
        top_merge(t, u);
    }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = t;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int)blockDim.x / 32; ++i) top_merge(t, red[i]);
        int *sb = st + b * 256;
        if (sb[3]) return;                                   // a held slot (engine/serve.cu): nothing is written, the position stays
        const int step = sb[1];
        tok[b] = out[(size_t)b * ctx + step] = picked(t.i); margin[(size_t)b * ctx + step] = t.v - t.s; sb[1] = step + 1; sb[0] += 1;
    }
}
__global__ void k_advance_b(int *st) { PDL_WAIT(); int *sb = st + blockIdx.x * 256; if (!sb[3]) sb[0] += 1; }

// Sampling pick per stream from the logits: temperature, top-p, top-k. temp = 0 is the greedy pick of k_argmax_b,
// value for value. Otherwise token i gets the integer weight w_i = floor(exp((l_i - max) / temp) * 2^40) (tokens more
// than SRANGE below the maximum get none) and the pick is the token where a uniform integer in [0, sum of the kept
// weights) falls. All sums are integers, so the pick is a function of (logits, seed, step) only: the same request
// with the same seed gives the same tokens whatever else is in the batch.
// top-p and top-k cut at a bin of the scaled logit, found with two histograms: SBINS bins over SRANGE, then SBINS
// bins inside the bin where the cumulative mass reaches top_p (or the count reaches top_k). The last fine bin
// (0.0001 wide: tokens whose probabilities differ by less than 0.01 %) is kept whole.
// The random number: splitmix64 of (seed, position in the sequence).
struct Samp { float temp, top_p; int top_k; unsigned seed; };
constexpr int SBINS = 512;
constexpr float SRANGE = 27.0f;
__device__ __forceinline__ unsigned long long mix64(unsigned long long x) {
    x += 0x9E3779B97F4A7C15ull; x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull; x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}
__device__ __forceinline__ bool samp_w(float l, float mx, float inv, unsigned long long &w, int &bin) {
    const float z = (l - mx) * inv;
    if (!(z > -SRANGE)) return false;
    w = (unsigned long long)(expf(z) * 1099511627776.0f);
    bin = min(SBINS * SBINS - 1, (int)(-z * (SBINS * SBINS / SRANGE)));   // fine bin; the coarse one is bin / SBINS
    return true;
}
// The pick runs as five kernels over SNS slices of the vocabulary per stream (grid: streams * SNS blocks of 1024
// threads), so that a stream's 248,320 logits are spread over SNS SMs instead of one: maxima per slice (k_samp_max),
// the histograms (k_samp_h1 for the bins near the maximum, k_samp_h1b for the rest when the cut is not among
// those, k_samp_h2 inside the cut bin; their blocks return at once for a stream without top-p / top-k), the
// kept weight per slice (k_samp_sum), and the pick in the slice where the random number falls (k_samp_pick).
// Between the kernels the stream's values live in: top [SNS], hm / hc [2][SBINS] (both histogram levels),
// tot [SNS] (all weight), sum [SNS] (kept weight), cut [4] = {fine cut bin, position, step}.
constexpr int SNS = 8, SVS = ((V + SNS - 1) / SNS + 1023) / 1024 * 1024, SVK = SVS / 1024;
constexpr int SNEAR = 160;                                   // coarse bins counted by k_samp_h1: within 8.4 of the maximum in scaled logit
static_assert(SVK <= 32 && 2 * SBINS == 1024, "k_samp_pick shares a thread's tokens over one warp; slice 0 clears both histogram levels with 1024 threads");
// The tokens of thread t in its slice (n0, n0 + 1024, ...), eight loads issued together: v8[j] is the logit of token
// i8, ok8 whether it exists (-inf otherwise). One load per iteration would wait a memory round trip each time.
#define SAMP_ROWS(...) \
    for (int k8 = 0; k8 < SVK; k8 += 8) { \
        float v8[8]; \
        for (int j = 0; j < 8; ++j) { const int n = n0 + (k8 + j) * 1024; v8[j] = k8 + j < SVK && n < V ? lg[n] : -INFINITY; } \
        for (int j = 0; j < 8; ++j) { const int i8 = n0 + (k8 + j) * 1024; const bool ok8 = k8 + j < SVK && i8 < V; __VA_ARGS__ } \
    }
__device__ __forceinline__ Top samp_best(const Top *top) { Top t = top[0]; for (int i = 1; i < SNS; ++i) top_merge(t, top[i]); return t; }
// The coarse bin where the cumulative mass reaches top_p or the count reaches top_k, and what that bin still has to
// supply. total: the weight of all tokens. upto: the bins that are filled in; SBINS if the cut is not among them.
__device__ __forceinline__ int samp_cut1(const Samp sp, const unsigned long long *hm, const int *hc, unsigned long long total, int upto,
                                         unsigned long long &want_m, int &want_c) {
    unsigned long long cum = 0; int cnt = 0, c = SBINS;
    const unsigned long long want = sp.top_p < 1.0f ? (unsigned long long)((double)total * (double)sp.top_p) : total;
    for (int i = 0; i < upto; ++i) {
        if (cum + hm[i] >= want || (sp.top_k > 0 && cnt + hc[i] >= sp.top_k)) { c = i; break; }
        cum += hm[i]; cnt += hc[i];
    }
    if (c == SBINS && upto == SBINS) c = SBINS - 1;
    want_m = want - cum; want_c = sp.top_k > 0 ? sp.top_k - cnt : 0x7fffffff;
    return c;
}
__device__ __forceinline__ unsigned long long samp_total(const unsigned long long *tot) { unsigned long long a = 0; for (int i = 0; i < SNS; ++i) a += tot[i]; return a; }
// The coarse cut bin from what k_samp_h1 (and k_samp_h1b, when it ran) left: first among the near bins, else among all.
__device__ __forceinline__ int samp_cut(const Samp sp, const unsigned long long *hm, const int *hc, const unsigned long long *tot, unsigned long long &want_m, int &want_c) {
    const unsigned long long total = samp_total(tot);
    const int c = samp_cut1(sp, hm, hc, total, SNEAR, want_m, want_c);
    return c < SBINS ? c : samp_cut1(sp, hm, hc, total, SBINS, want_m, want_c);
}
__global__ void k_samp_max(const float *logits, Top *top, unsigned long long *hm, int *hc, int *cut, const int *st) { PDL_WAIT();
    __shared__ Top red[32];
    const int b = blockIdx.x / SNS, sl = blockIdx.x % SNS, t = threadIdx.x, n0 = sl * SVS + t;
    const float *lg = logits + (size_t)b * V;
    Top tp = {-INFINITY, 0x7fffffff, -INFINITY};
    SAMP_ROWS({ if (ok8) { const Top one = {v8[j], i8, -INFINITY}; top_merge(tp, one); } })
    for (int o = 16; o > 0; o >>= 1) {
        Top u = {__shfl_xor_sync(0xffffffffu, tp.v, o), __shfl_xor_sync(0xffffffffu, tp.i, o), __shfl_xor_sync(0xffffffffu, tp.s, o)};
        top_merge(tp, u);
    }
    if ((t & 31) == 0) red[t >> 5] = tp;
    if (sl == 0) { hm[(size_t)b * 2 * SBINS + t] = 0; hc[(size_t)b * 2 * SBINS + t] = 0; }
    __syncthreads();
    if (t == 0) {
        for (int i = 1; i < 32; ++i) top_merge(tp, red[i]);
        top[b * SNS + sl] = tp;
        if (sl == 0) { cut[b * 4 + 1] = st[b * 256]; cut[b * 4 + 2] = st[b * 256 + 1]; }   // position and step, read by every block of the pick
    }
}
// The weight of the slice (to tot) and the histogram of its tokens in the first SNEAR coarse bins: an atomic add per
// token near the maximum only (a few hundred of 248,320 for a peaked distribution), not per token.
__global__ void k_samp_h1(const float *logits, const Samp *samp, const Top *top, unsigned long long *hm, int *hc, unsigned long long *tot, const int *st) { PDL_WAIT();
    __shared__ unsigned long long part[32];
    const int b = blockIdx.x / SNS, sl = blockIdx.x % SNS, t = threadIdx.x, n0 = sl * SVS + t;
    const Samp sp = samp[b];
    if (st[b * 256 + 3] || !(sp.temp > 0.0f) || !(sp.top_p < 1.0f || sp.top_k > 0)) return;
    const float *lg = logits + (size_t)b * V;
    const Top best = samp_best(top + b * SNS); const float inv = 1.0f / sp.temp;
    hm += (size_t)b * 2 * SBINS; hc += (size_t)b * 2 * SBINS;
    unsigned long long acc = 0;
    SAMP_ROWS({
        unsigned long long w; int bin;
        if (samp_w(v8[j], best.v, inv, w, bin)) { acc += w; if (bin < SNEAR * SBINS) { atomicAdd(&hm[bin / SBINS], w); atomicAdd(&hc[bin / SBINS], 1); } }
    })
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((t & 31) == 0) part[t >> 5] = acc;
    __syncthreads();
    if (t == 0) { unsigned long long a = 0; for (int i = 0; i < 32; ++i) a += part[i]; tot[b * SNS + sl] = a; }
}
// The remaining coarse bins, only for a stream whose cut is not among the near ones (top_p close to 1, or a flat distribution).
__global__ void k_samp_h1b(const float *logits, const Samp *samp, const Top *top, unsigned long long *hm, int *hc, const unsigned long long *tot, const int *st) { PDL_WAIT();
    __shared__ int need;
    const int b = blockIdx.x / SNS, sl = blockIdx.x % SNS, t = threadIdx.x, n0 = sl * SVS + t;
    const Samp sp = samp[b];
    if (st[b * 256 + 3] || !(sp.temp > 0.0f) || !(sp.top_p < 1.0f || sp.top_k > 0)) return;
    hm += (size_t)b * 2 * SBINS; hc += (size_t)b * 2 * SBINS;
    if (t == 0) { unsigned long long wm; int wc; need = samp_cut1(sp, hm, hc, samp_total(tot + b * SNS), SNEAR, wm, wc) == SBINS; }
    __syncthreads();
    if (!need) return;
    const float *lg = logits + (size_t)b * V;
    const Top best = samp_best(top + b * SNS); const float inv = 1.0f / sp.temp;
    SAMP_ROWS({
        unsigned long long w; int bin;
        if (samp_w(v8[j], best.v, inv, w, bin) && bin >= SNEAR * SBINS) { atomicAdd(&hm[bin / SBINS], w); atomicAdd(&hc[bin / SBINS], 1); }
    })
}
__global__ void k_samp_h2(const float *logits, const Samp *samp, const Top *top, unsigned long long *hm, int *hc, const unsigned long long *tot, const int *st) { PDL_WAIT();
    __shared__ int cutbin;
    const int b = blockIdx.x / SNS, sl = blockIdx.x % SNS, t = threadIdx.x, n0 = sl * SVS + t;
    const Samp sp = samp[b];
    if (st[b * 256 + 3] || !(sp.temp > 0.0f) || !(sp.top_p < 1.0f || sp.top_k > 0)) return;
    const float *lg = logits + (size_t)b * V;
    const Top best = samp_best(top + b * SNS); const float inv = 1.0f / sp.temp;
    hm += (size_t)b * 2 * SBINS; hc += (size_t)b * 2 * SBINS;
    if (t == 0) { unsigned long long wm; int wc; cutbin = samp_cut(sp, hm, hc, tot + b * SNS, wm, wc); }
    __syncthreads();
    const int c = cutbin;
    SAMP_ROWS({
        unsigned long long w; int bin;
        if (samp_w(v8[j], best.v, inv, w, bin) && bin / SBINS == c) { atomicAdd(&hm[SBINS + bin % SBINS], w); atomicAdd(&hc[SBINS + bin % SBINS], 1); }
    })
}
__global__ void k_samp_sum(const float *logits, const Samp *samp, const Top *top, const unsigned long long *hm, const int *hc, const unsigned long long *tot,
                           unsigned long long *sum, int *cut, const int *st) { PDL_WAIT();
    __shared__ unsigned long long part[32];
    __shared__ int cutbin;
    const int b = blockIdx.x / SNS, sl = blockIdx.x % SNS, t = threadIdx.x, n0 = sl * SVS + t;
    const Samp sp = samp[b];
    if (st[b * 256 + 3] || !(sp.temp > 0.0f)) return;
    const float *lg = logits + (size_t)b * V;
    const Top best = samp_best(top + b * SNS); const float inv = 1.0f / sp.temp;
    if (t == 0) {
        int cb = SBINS * SBINS - 1;
        if (sp.top_p < 1.0f || sp.top_k > 0) {               // the same cut inside the coarse cut bin
            hm += (size_t)b * 2 * SBINS; hc += (size_t)b * 2 * SBINS;
            unsigned long long want_m, cum = 0; int want_c, cnt = 0, f = SBINS - 1;
            const int c = samp_cut(sp, hm, hc, tot + b * SNS, want_m, want_c);
            for (int i = 0; i < SBINS; ++i) { cum += hm[SBINS + i]; cnt += hc[SBINS + i]; if (cum >= want_m || cnt >= want_c) { f = i; break; } }
            cb = c * SBINS + f;
        }
        cutbin = cb; if (sl == 0) cut[b * 4] = cb;
    }
    __syncthreads();
    const int cb = cutbin;
    unsigned long long acc = 0;
    SAMP_ROWS({
        unsigned long long w; int bin;
        if (samp_w(v8[j], best.v, inv, w, bin) && bin <= cb) acc += w;
    })
    for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
    if ((t & 31) == 0) part[t >> 5] = acc;
    __syncthreads();
    if (t == 0) { unsigned long long a = 0; for (int i = 0; i < 32; ++i) a += part[i]; sum[b * SNS + sl] = a; }
}
// Where r falls: among the slice sums (every block of the stream finds the same slice; the others return), then in
// that slice among the 32 warp sums, among the lanes of that warp, and among the SVK tokens of that thread, which
// the lanes of the warp take one each. Every level below the slice is a prefix sum by shuffles.
__global__ void k_samp_pick(const float *logits, const Samp *samp, const Top *top, const unsigned long long *sum, const int *cut,
                            int *tok, int *out, float *margin, int *st, int ctx) { PDL_WAIT();
    __shared__ unsigned long long part[32], pick_r;
    __shared__ int pick_t;
    const int b = blockIdx.x / SNS, sl = blockIdx.x % SNS, t = threadIdx.x, n0 = sl * SVS + t, lane = t & 31, wp = t >> 5;
    int *sb = st + b * 256;
    if (sb[3]) return;                                       // a held slot
    const Samp sp = samp[b];
    const Top best = samp_best(top + b * SNS);
    const int cb = cut[b * 4], pos = cut[b * 4 + 1], step = cut[b * 4 + 2];   // pos, not step, numbers the draw: step also counts head steps during the prompt
    if (!(sp.temp > 0.0f)) {                                 // greedy
        if (sl == 0 && t == 0) { tok[b] = out[(size_t)b * ctx + step] = picked(best.i); margin[(size_t)b * ctx + step] = best.v - best.s; sb[1] = step + 1; sb[0] = pos + 1; }
        return;
    }
    unsigned long long kept = 0;
    #pragma unroll
    for (int i = 0; i < SNS; ++i) kept += sum[b * SNS + i];
    unsigned long long r = __umul64hi(mix64((unsigned long long)sp.seed << 32 | (unsigned)pos), kept);
    int psl = 0;
    for (; psl < SNS - 1 && sum[b * SNS + psl] <= r; ++psl) r -= sum[b * SNS + psl];
    if (sl != psl) return;
    const float *lg = logits + (size_t)b * V; const float inv = 1.0f / sp.temp;
    unsigned long long acc = 0;
    SAMP_ROWS({
        unsigned long long w; int bin;
        if (samp_w(v8[j], best.v, inv, w, bin) && bin <= cb) acc += w;
    })
    unsigned long long ws = acc;
    for (int o = 16; o > 0; o >>= 1) ws += __shfl_xor_sync(0xffffffffu, ws, o);
    if (lane == 0) part[wp] = ws;
    __syncthreads();
    if (t == 0) {
        unsigned long long cum = 0; int i = 0;
        for (; i < 31 && cum + part[i] <= r; ++i) cum += part[i];
        pick_t = i; pick_r = r - cum;
    }
    __syncthreads();
    if (wp != pick_t) return;
    unsigned long long inc = acc;                            // inclusive prefix over the lanes
    for (int o = 1; o < 32; o <<= 1) { const unsigned long long u = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += u; }
    const unsigned long long r1 = pick_r;
    const unsigned hit = __ballot_sync(0xffffffffu, inc > r1);
    const int sel = hit ? __ffs(hit) - 1 : 31;               // the first lane whose prefix passes r
    const unsigned long long r2 = r1 - __shfl_sync(0xffffffffu, inc - acc, sel);
    const int nsel = sl * SVS + wp * 32 + sel + 1024 * lane; // the tokens of that thread: lane l takes the l-th
    unsigned long long w1 = 0;
    if (lane < SVK && nsel < V) { unsigned long long w; int bin; if (samp_w(lg[nsel], best.v, inv, w, bin) && bin <= cb) w1 = w; }
    unsigned long long inc2 = w1;
    for (int o = 1; o < 32; o <<= 1) { const unsigned long long u = __shfl_up_sync(0xffffffffu, inc2, o); if (lane >= o) inc2 += u; }
    const unsigned hit2 = __ballot_sync(0xffffffffu, inc2 > r2);
    const int pick = hit2 ? nsel : picked(best.i);                   // no hit cannot happen: the maximum alone weighs 2^40
    if (lane != (hit2 ? __ffs(hit2) - 1 : 0)) return;
    tok[b] = pick; out[(size_t)b * ctx + step] = pick; margin[(size_t)b * ctx + step] = best.v - best.s; sb[1] = step + 1; sb[0] = pos + 1;
}
#undef SAMP_ROWS
// The same pick from the per-set candidates of k_mmq<.., .., 1>.
__global__ void k_argmax_t(const Top *top, int nset, int *tok, int *out, float *margin, int *st, int ctx) { PDL_WAIT();
    __shared__ Top red[32];
    const int b = blockIdx.x;
    const Top *tp = top + (size_t)b * nset;
    Top t = {-INFINITY, 0x7fffffff, -INFINITY};
    for (int n = threadIdx.x; n < nset; n += blockDim.x) top_merge(t, tp[n]);
    for (int o = 16; o > 0; o >>= 1) {
        Top u = {__shfl_xor_sync(0xffffffffu, t.v, o), __shfl_xor_sync(0xffffffffu, t.i, o), __shfl_xor_sync(0xffffffffu, t.s, o)};
        top_merge(t, u);
    }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = t;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < (int)blockDim.x / 32; ++i) top_merge(t, red[i]);
        int *sb = st + b * 256;
        if (sb[3]) return;                                   // a held slot (engine/serve.cu): nothing is written, the position stays
        const int step = sb[1];
        tok[b] = out[(size_t)b * ctx + step] = picked(t.i); margin[(size_t)b * ctx + step] = t.v - t.s; sb[1] = step + 1; sb[0] += 1;
    }
}

// Gated DeltaNet for many streams: k_gdn4 with NR state rows per warp. With 64 streams a 2B layer is 8192 blocks of
// k_gdn4; an SM holds one such block at a time and each waits a memory round trip for its 16 rows, which is what
// the kernel costs (halving its traffic changed nothing, bench/results/gdn-deferred-write.txt). Here a warp
// issues the loads of NR rows together, so a block brings in 16 * NR rows per round trip. Same arithmetic per row.
template <int NR>
__global__ void k_gdn6(const float *proj, const float4 *convw, float4 *ring, const float *a_log, const float *dt_bias,
                       float *S, float *y, float *sz, const int *st) { PDL_WAIT();
    constexpr int NB = LD / (16 * NR);                       // blocks per head
    __shared__ float qk[2][LD], gb[2];
    const int sb = blockIdx.x / (LH * NB), bx = blockIdx.x % (LH * NB);
    proj += (size_t)sb * N_IN; ring += (size_t)sb * CONV; S += (size_t)sb * LH * LD * LD; y += (size_t)sb * H; sz += (size_t)sb * H; st += (size_t)sb * 256;
    const int h = bx / NB, qd = bx % NB, t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int d0 = (qd * 16 + w) * NR;
    float4 *row = (float4 *)(S + ((size_t)h * LD + d0) * LD) + lane;   // rows are LD floats = 32 float4 apart
    float4 rv[NR]; float curv[NR]; float4 rgv[NR], cwv[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) rv[r] = row[r * (LD / 4)];
    const int pos = st[0];
    const float sp = proj[OFF_A + h] + dt_bias[h], al = a_log[h], bp = proj[OFF_B + h];
    const int cv = (2 * KH + h) * LD + d0;
    #pragma unroll
    for (int r = 0; r < NR; ++r) { curv[r] = proj[cv + r]; rgv[r] = ring[cv + r]; cwv[r] = convw[cv + r]; }
    const int cq = ((w & 1) * KH + h / VPK) * LD + lane * 4;   // q and k of the key head that serves value head h
    float4 pq = make_float4(0.f, 0.f, 0.f, 0.f), rg[4], cw[4];
    if (w < 2) {
        pq = *(const float4 *)(proj + cq);
        #pragma unroll
        for (int j = 0; j < 4; ++j) { rg[j] = ring[cq + j]; cw[j] = convw[cq + j]; }
    }
    if (qd == 0 && t >= 3 * LD && t < 4 * LD) sz[h * LD + t - 3 * LD] = silu(proj[CONV + h * LD + t - 3 * LD]);
    float vd[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        vd[r] = bf16r(gdn_conv(rgv[r], cwv[r], curv[r], pos));
        if (lane == 0) ((float *)ring)[(cv + r) * 4 + (pos & 3)] = curv[r];
    }
    if (w < 2) {
        const float cur[4] = {pq.x, pq.y, pq.z, pq.w};
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = gdn_conv(rg[j], cw[j], cur[j], pos);
            if (qd == 0 && h % VPK == 0) ((float *)ring)[(cq + j) * 4 + (pos & 3)] = cur[j];
        }
        float ss = v[0] * v[0];
        ss = fmaf(v[1], v[1], ss); ss = fmaf(v[2], v[2], ss); ss = fmaf(v[3], v[3], ss);
        ss = warp_sum(ss);
        const float inv = 1.0f / sqrtf(ss / LD + 1e-6f / LD);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            qk[w][lane * 4 + j] = w == 0 ? bf16r(v[j] * inv * (1.0f / LD)) : bf16r(v[j] * inv * 0.08838834764831845f);
    }
    if (w == 2) {
        const float gv = expf(-expf(al) * (fmaxf(sp, 0.0f) + log1pf(expf(-fabsf(sp)))));
        const float bv = bf16r(sigm(bp));
        if (lane == 0) { gb[0] = gv; gb[1] = bv; }
    }
    __syncthreads();
    const float g = gb[0], beta = gb[1];
    const float *q4 = qk[0] + lane * 4, *k4 = qk[1] + lane * 4;
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        float4 x = rv[r];
        x.x *= g; x.y *= g; x.z *= g; x.w *= g;
        float kv = x.x * k4[0];
        kv = fmaf(x.y, k4[1], kv); kv = fmaf(x.z, k4[2], kv); kv = fmaf(x.w, k4[3], kv);
        kv = warp_sum(kv);
        const float delta = (vd[r] - kv) * beta;
        x.x = fmaf(k4[0], delta, x.x); x.y = fmaf(k4[1], delta, x.y); x.z = fmaf(k4[2], delta, x.z); x.w = fmaf(k4[3], delta, x.w);
        row[r * (LD / 4)] = x;
        float yv = x.x * q4[0];
        yv = fmaf(x.y, q4[1], yv); yv = fmaf(x.z, q4[2], yv); yv = fmaf(x.w, q4[3], yv);
        yv = warp_sum(yv);
        if (lane == 0) y[h * LD + d0 + r] = bf16r(yv);
    }
}

// k_gdn6 with the state write deferred. Once several rows per warp are in flight the kernel is bound by DRAM
// traffic: 1 MB of state per stream and layer, read and written every step. A step changes the state by rank
// one, S <- g S + delta k^T, so between writes it is kept as
//     S = G * S0 + sum_j c_j * delta_j k_j^T      (S0 in memory, up to GR - 1 pending terms)
// and both products the step needs come from one read of S0 plus the small pending terms:
//     S[d] . k = G * (S0[d] . k) + sum_j c_j delta_j[d] (k_j . k).
// Every GR-th step the rows are written back with all terms folded in. Same arithmetic up to rounding.
// Kh [LH][GR][LD] pending k, Dh [LH][LD][GR] pending delta per row, meta [MP (by position)][LH][GR + 2] = G, n, c[GR]
// (read from this step's parity and written to the next, since the blocks of a head run concurrently).
constexpr int GR = 8;
// Slots of the pending meta. A step at pos reads slot pos % MP and writes pos + 1, so with two slots a pass of
// three columns writes the very slot a rejected second draft would restart from: the state rows then take a fold
// that plain decoding never does, which is measurable (V2_STATE_HASH) and was. Four slots leave room for three
// drafts a pass and keep the index a mask.
constexpr int MP = 4;
// State rows in half precision (HALF = 1): four values of a row as two __half2. The state is 1 MB per stream and
// layer in fp32 and is read in full every step, so this halves the traffic of the kernel. Not bit-identical: a row
// is rounded to 11 bits of mantissa each time it is written back (every GR-th step); the outputs are rounded to
// bf16 (8 bits) every step anyway. Checked against the reference tokens, not assumed.
__device__ __forceinline__ float4 ld_h4(const float *p) {
    const __half2 *hp = (const __half2 *)p;
    const float2 a = __half22float2(hp[0]), b = __half22float2(hp[1]);
    return make_float4(a.x, a.y, b.x, b.y);
}
__device__ __forceinline__ void st_h4(float *p, float4 x) {
    __half2 *hp = (__half2 *)p;
    hp[0] = __floats2half2_rn(x.x, x.y); hp[1] = __floats2half2_rn(x.z, x.w);
}
template <int NR, int HALF>
__global__ void k_gdn7(const float *proj, const float4 *convw, float4 *ring, const float *a_log, const float *dt_bias,
                       float *S, float *Kh, float *Dh, float *meta, float *y, float *sz, const int *st) { PDL_WAIT();
    constexpr int NB = LD / (16 * NR);
    __shared__ float qk[2][LD], gb[2], gram[2][GR], kqs[1];
    __shared__ __align__(16) float kh[GR][LD];
    const int sb = blockIdx.x / (LH * NB), bx = blockIdx.x % (LH * NB);
    proj += (size_t)sb * N_IN; ring += (size_t)sb * CONV; S += (size_t)sb * LH * LD * LD; y += (size_t)sb * H; sz += (size_t)sb * H; st += (size_t)sb * 256;
    Kh += (size_t)sb * LH * GR * LD; Dh += (size_t)sb * LH * LD * GR; meta += (size_t)sb * MP * LH * (GR + 2);
    const int h = bx / NB, qd = bx % NB, t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int d0 = (qd * 16 + w) * NR;
    // fp32: rows are LD floats apart. Half: the same buffer holds [stream][head][row][LD] halves (half the bytes).
    if (HALF) S = (float *)((char *)S - (size_t)sb * LH * LD * LD * 2);
    float *rowp = HALF ? (float *)((char *)S + (((size_t)h * LD + d0) * LD + lane * 4) * 2) : S + ((size_t)h * LD + d0) * LD + lane * 4;
    constexpr int RSTEP = HALF ? LD / 2 : LD;                 // floats between consecutive rows at rowp
    float4 rv[NR]; float curv[NR], cd[NR]; float4 rgv[NR], cwv[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) rv[r] = HALF ? ld_h4(rowp + r * RSTEP) : *(const float4 *)(rowp + r * RSTEP);
    const int pos = st[0];
    const float *mr = meta + ((size_t)(pos % MP) * LH + h) * (GR + 2);
    float *mw = meta + ((size_t)((pos + 1) % MP) * LH + h) * (GR + 2);
    const float Gp = mr[0]; const int n = (int)mr[1];
    float4 khv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (w < GR) khv = *(const float4 *)(Kh + ((size_t)h * GR + w) * LD + lane * 4);
    const float cl = lane < GR ? mr[2 + lane] : 0.0f;       // c_j, zero for the free slots
    #pragma unroll
    for (int r = 0; r < NR; ++r) cd[r] = lane < GR ? cl * Dh[((size_t)h * LD + d0 + r) * GR + lane] : 0.0f;   // c_j * delta_j[d]
    const float sp = proj[OFF_A + h] + dt_bias[h], al = a_log[h], bp = proj[OFF_B + h];
    const int cv = (2 * KH + h) * LD + d0;
    #pragma unroll
    for (int r = 0; r < NR; ++r) { curv[r] = proj[cv + r]; rgv[r] = ring[cv + r]; cwv[r] = convw[cv + r]; }
    const int cq = ((w & 1) * KH + h / VPK) * LD + lane * 4;   // q and k of the key head that serves value head h
    float4 pq = make_float4(0.f, 0.f, 0.f, 0.f), rg[4], cw[4];
    if (w < 2) {
        pq = *(const float4 *)(proj + cq);
        #pragma unroll
        for (int j = 0; j < 4; ++j) { rg[j] = ring[cq + j]; cw[j] = convw[cq + j]; }
    }
    if (qd == 0 && t >= 3 * LD && t < 4 * LD) sz[h * LD + t - 3 * LD] = silu(proj[CONV + h * LD + t - 3 * LD]);
    float vd[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        vd[r] = bf16r(gdn_conv(rgv[r], cwv[r], curv[r], pos));
        if (lane == 0) ((float *)ring)[(cv + r) * 4 + (pos & 3)] = curv[r];
    }
    if (w < 2) {
        const float cur[4] = {pq.x, pq.y, pq.z, pq.w};
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = gdn_conv(rg[j], cw[j], cur[j], pos);
            if (qd == 0 && h % VPK == 0) ((float *)ring)[(cq + j) * 4 + (pos & 3)] = cur[j];
        }
        float ss = v[0] * v[0];
        ss = fmaf(v[1], v[1], ss); ss = fmaf(v[2], v[2], ss); ss = fmaf(v[3], v[3], ss);
        ss = warp_sum(ss);
        const float inv = 1.0f / sqrtf(ss / LD + 1e-6f / LD);
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            qk[w][lane * 4 + j] = w == 0 ? bf16r(v[j] * inv * (1.0f / LD)) : bf16r(v[j] * inv * 0.08838834764831845f);
    }
    if (w == 2) {
        const float gv = expf(-expf(al) * (fmaxf(sp, 0.0f) + log1pf(expf(-fabsf(sp)))));
        const float bv = bf16r(sigm(bp));
        if (lane == 0) { gb[0] = gv; gb[1] = bv; }
    }
    __syncthreads();
    const float g = gb[0], beta = gb[1];
    const float *q4 = qk[0] + lane * 4, *k4 = qk[1] + lane * 4;
    // Pending terms against this step's k and q, and k . q for the output.
    if (w < GR) {
        float kk = khv.x * k4[0], kq = khv.x * q4[0];
        kk = fmaf(khv.y, k4[1], kk); kk = fmaf(khv.z, k4[2], kk); kk = fmaf(khv.w, k4[3], kk);
        kq = fmaf(khv.y, q4[1], kq); kq = fmaf(khv.z, q4[2], kq); kq = fmaf(khv.w, q4[3], kq);
        kk = warp_sum(kk); kq = warp_sum(kq);
        if (lane == 0) { gram[0][w] = kk; gram[1][w] = kq; }
        *(float4 *)(kh[w] + lane * 4) = khv;
    } else if (w == GR) {
        float kq = k4[0] * q4[0];
        kq = fmaf(k4[1], q4[1], kq); kq = fmaf(k4[2], q4[2], kq); kq = fmaf(k4[3], q4[3], kq);
        kq = warp_sum(kq);
        if (lane == 0) kqs[0] = kq;
    }
    __syncthreads();
    const float gk = lane < GR ? gram[0][lane] : 0.0f, gq = lane < GR ? gram[1][lane] : 0.0f, kqt = kqs[0];
    const bool fold = n + 1 >= GR;
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        float4 x = rv[r];
        float a = x.x * k4[0], b = x.x * q4[0];
        a = fmaf(x.y, k4[1], a); a = fmaf(x.z, k4[2], a); a = fmaf(x.w, k4[3], a);
        b = fmaf(x.y, q4[1], b); b = fmaf(x.z, q4[2], b); b = fmaf(x.w, q4[3], b);
        a = warp_sum(a); b = warp_sum(b);
        const float ea = warp_sum(cd[r] * gk), eb = warp_sum(cd[r] * gq);
        const float av = fmaf(Gp, a, ea), bv = fmaf(Gp, b, eb);   // S[d] . k and S[d] . q before this step
        const float delta = (vd[r] - g * av) * beta;
        const float yv = fmaf(delta, kqt, g * bv);
        if (lane == 0) y[h * LD + d0 + r] = bf16r(yv);
        if (!fold) { if (lane == 0) Dh[((size_t)h * LD + d0 + r) * GR + n] = delta; }
        else {                                               // fold everything into the row and write it
            const float gG = g * Gp;
            x.x *= gG; x.y *= gG; x.z *= gG; x.w *= gG;
            #pragma unroll
            for (int j = 0; j < GR - 1; ++j) {
                const float f = g * __shfl_sync(0xffffffffu, cd[r], j);
                const float4 kj = *(const float4 *)(kh[j] + lane * 4);
                x.x = fmaf(f, kj.x, x.x); x.y = fmaf(f, kj.y, x.y); x.z = fmaf(f, kj.z, x.z); x.w = fmaf(f, kj.w, x.w);
            }
            x.x = fmaf(k4[0], delta, x.x); x.y = fmaf(k4[1], delta, x.y); x.z = fmaf(k4[2], delta, x.z); x.w = fmaf(k4[3], delta, x.w);
            if (HALF) st_h4(rowp + r * RSTEP, x); else *(float4 *)(rowp + r * RSTEP) = x;
        }
    }
    if (!fold) {
        if (qd == 0 && w == 1) *(float4 *)(Kh + ((size_t)h * GR + n) * LD + lane * 4) = make_float4(k4[0], k4[1], k4[2], k4[3]);
        if (qd == 0 && w == 0 && lane < GR + 2)
            mw[lane] = lane == 0 ? g * Gp : lane == 1 ? (float)(n + 1) : lane - 2 < n ? g * mr[lane] : lane - 2 == n ? 1.0f : 0.0f;
    } else if (qd == 0 && w == 0 && lane < GR + 2) mw[lane] = lane == 0 ? 1.0f : 0.0f;
}

// The same step in two kernels (V2_GDN_SPLIT=<rows per warp>,<warps per block>). k_gdn7 needs 125 registers per
// thread, so a block of 512 threads fills an SM's register file and the SM has the rows of one block in flight at a
// time. Here everything that is per head (q and k, the gates, the conv of the value channels, the products with
// the pending k) is done once by k_gdn_pre and left in a small record; k_gdn_rows then has no barrier and no shared
// memory, each warp only reads its rows, the record and the pending deltas, so blocks are small and several fit an
// SM. Same arithmetic, expression for expression.
// Record per stream and head: k[LD], q[LD], vd[LD], gram k[GR], gram q[GR], k.q, g, beta.
constexpr int PRE = 3 * LD + 2 * GR + 8;
__global__ void k_gdn_pre(const float *proj, const float4 *convw, float4 *ring, const float *a_log, const float *dt_bias,
                          float *Kh, float *meta, float *pre, float *sz, const int *st) { PDL_WAIT();
    __shared__ float qk[2][LD], gb[2];
    const int sb = blockIdx.x / LH, h = blockIdx.x % LH, t = threadIdx.x, w = t >> 5, lane = t & 31;
    proj += (size_t)sb * N_IN; ring += (size_t)sb * CONV; sz += (size_t)sb * H; st += (size_t)sb * 256;
    Kh += (size_t)sb * LH * GR * LD; meta += (size_t)sb * MP * LH * (GR + 2); pre += ((size_t)sb * LH + h) * PRE;
    const int pos = st[0];
    const float *mr = meta + ((size_t)(pos % MP) * LH + h) * (GR + 2);
    float *mw = meta + ((size_t)((pos + 1) % MP) * LH + h) * (GR + 2);
    const float Gp = mr[0]; const int n = (int)mr[1];
    float4 khv = make_float4(0.f, 0.f, 0.f, 0.f);
    if (w < GR) khv = *(const float4 *)(Kh + ((size_t)h * GR + w) * LD + lane * 4);
    if (w < 2) {                                             // q (warp 0) and k (warp 1) of the key head that serves value head h
        const int cq = (w * KH + h / VPK) * LD + lane * 4;
        const float4 pq = *(const float4 *)(proj + cq);
        const float cur[4] = {pq.x, pq.y, pq.z, pq.w};
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v[j] = gdn_conv(ring[cq + j], convw[cq + j], cur[j], pos);
            if (h % VPK == 0) ((float *)ring)[(cq + j) * 4 + (pos & 3)] = cur[j];
        }
        float ss = v[0] * v[0];
        ss = fmaf(v[1], v[1], ss); ss = fmaf(v[2], v[2], ss); ss = fmaf(v[3], v[3], ss);
        ss = warp_sum(ss);
        const float inv = 1.0f / sqrtf(ss / LD + 1e-6f / LD);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = w == 0 ? bf16r(v[j] * inv * (1.0f / LD)) : bf16r(v[j] * inv * 0.08838834764831845f);
            qk[w][lane * 4 + j] = x; pre[(w == 0 ? LD : 0) + lane * 4 + j] = x;
        }
    } else if (w == 2) {
        const float sp = proj[OFF_A + h] + dt_bias[h], al = a_log[h], bp = proj[OFF_B + h];
        const float gv = expf(-expf(al) * (fmaxf(sp, 0.0f) + log1pf(expf(-fabsf(sp)))));
        const float bv = bf16r(sigm(bp));
        if (lane == 0) { gb[0] = gv; gb[1] = bv; pre[3 * LD + 2 * GR + 1] = gv; pre[3 * LD + 2 * GR + 2] = bv; }
    } else if (w >= 4 && w < 8) {                            // the conv of the value channels, one row each
        const int d = t - 128, cv = (2 * KH + h) * LD + d;
        const float cur = proj[cv];
        pre[2 * LD + d] = bf16r(gdn_conv(ring[cv], convw[cv], cur, pos));
        ((float *)ring)[cv * 4 + (pos & 3)] = cur;
    } else if (w >= 8 && w < 12) sz[h * LD + t - 256] = silu(proj[CONV + h * LD + t - 256]);
    __syncthreads();
    const float g = gb[0];
    const float *q4 = qk[0] + lane * 4, *k4 = qk[1] + lane * 4;
    if (w < GR) {                                            // pending k_j against this step's k and q
        float kk = khv.x * k4[0], kq = khv.x * q4[0];
        kk = fmaf(khv.y, k4[1], kk); kk = fmaf(khv.z, k4[2], kk); kk = fmaf(khv.w, k4[3], kk);
        kq = fmaf(khv.y, q4[1], kq); kq = fmaf(khv.z, q4[2], kq); kq = fmaf(khv.w, q4[3], kq);
        kk = warp_sum(kk); kq = warp_sum(kq);
        if (lane == 0) { pre[3 * LD + w] = kk; pre[3 * LD + GR + w] = kq; }
    } else if (w == GR) {
        float kq = k4[0] * q4[0];
        kq = fmaf(k4[1], q4[1], kq); kq = fmaf(k4[2], q4[2], kq); kq = fmaf(k4[3], q4[3], kq);
        kq = warp_sum(kq);
        if (lane == 0) pre[3 * LD + 2 * GR] = kq;
    }
    const bool fold = n + 1 >= GR;
    if (!fold) {
        if (w == 1) *(float4 *)(Kh + ((size_t)h * GR + n) * LD + lane * 4) = make_float4(k4[0], k4[1], k4[2], k4[3]);
        if (w == 0 && lane < GR + 2)
            mw[lane] = lane == 0 ? g * Gp : lane == 1 ? (float)(n + 1) : lane - 2 < n ? g * mr[lane] : lane - 2 == n ? 1.0f : 0.0f;
    } else if (w == 0 && lane < GR + 2) mw[lane] = lane == 0 ? 1.0f : 0.0f;
}
template <int NR, int WB>
__global__ void k_gdn_rows(const float *pre, float *S, const float *Kh, float *Dh, const float *meta, float *y, const int *st) { PDL_WAIT();
    constexpr int NB = LD / (WB * NR);
    const int sb = blockIdx.x / (LH * NB), bx = blockIdx.x % (LH * NB);
    const int h = bx / NB, t = threadIdx.x, w = t >> 5, lane = t & 31, d0 = (bx % NB * WB + w) * NR;
    pre += ((size_t)sb * LH + h) * PRE; y += (size_t)sb * H; st += (size_t)sb * 256;
    Kh += (size_t)sb * LH * GR * LD; Dh += (size_t)sb * LH * LD * GR; meta += (size_t)sb * MP * LH * (GR + 2);
    float *rowp = (float *)((char *)S + ((((size_t)sb * LH + h) * LD + d0) * LD + lane * 4) * 2);   // [stream][head][row][LD] halves
    float4 rv[NR]; float cd[NR], vd[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) rv[r] = ld_h4(rowp + r * (LD / 2));
    const int pos = st[0];
    const float *mr = meta + ((size_t)(pos % MP) * LH + h) * (GR + 2);
    const float Gp = mr[0]; const int n = (int)mr[1];
    const float cl = lane < GR ? mr[2 + lane] : 0.0f;
    #pragma unroll
    for (int r = 0; r < NR; ++r) { cd[r] = lane < GR ? cl * Dh[((size_t)h * LD + d0 + r) * GR + lane] : 0.0f; vd[r] = pre[2 * LD + d0 + r]; }
    const float4 kv = *(const float4 *)(pre + lane * 4), qv = *(const float4 *)(pre + LD + lane * 4);
    const float k4[4] = {kv.x, kv.y, kv.z, kv.w}, q4[4] = {qv.x, qv.y, qv.z, qv.w};
    const float gk = lane < GR ? pre[3 * LD + lane] : 0.0f, gq = lane < GR ? pre[3 * LD + GR + lane] : 0.0f;
    const float kqt = pre[3 * LD + 2 * GR], g = pre[3 * LD + 2 * GR + 1], beta = pre[3 * LD + 2 * GR + 2];
    const bool fold = n + 1 >= GR;
    #pragma unroll
    for (int r = 0; r < NR; ++r) {
        float4 x = rv[r];
        float a = x.x * k4[0], b = x.x * q4[0];
        a = fmaf(x.y, k4[1], a); a = fmaf(x.z, k4[2], a); a = fmaf(x.w, k4[3], a);
        b = fmaf(x.y, q4[1], b); b = fmaf(x.z, q4[2], b); b = fmaf(x.w, q4[3], b);
        a = warp_sum(a); b = warp_sum(b);
        const float ea = warp_sum(cd[r] * gk), eb = warp_sum(cd[r] * gq);
        const float av = fmaf(Gp, a, ea), bv = fmaf(Gp, b, eb);   // S[d] . k and S[d] . q before this step
        const float delta = (vd[r] - g * av) * beta;
        const float yv = fmaf(delta, kqt, g * bv);
        if (lane == 0) y[h * LD + d0 + r] = bf16r(yv);
        if (!fold) { if (lane == 0) Dh[((size_t)h * LD + d0 + r) * GR + n] = delta; }
        else {                                               // fold everything into the row and write it
            const float gG = g * Gp;
            x.x *= gG; x.y *= gG; x.z *= gG; x.w *= gG;
            #pragma unroll
            for (int j = 0; j < GR - 1; ++j) {
                const float f = g * __shfl_sync(0xffffffffu, cd[r], j);
                const float4 kj = *(const float4 *)(Kh + ((size_t)h * GR + j) * LD + lane * 4);
                x.x = fmaf(f, kj.x, x.x); x.y = fmaf(f, kj.y, x.y); x.z = fmaf(f, kj.z, x.z); x.w = fmaf(f, kj.w, x.w);
            }
            x.x = fmaf(k4[0], delta, x.x); x.y = fmaf(k4[1], delta, x.y); x.z = fmaf(k4[2], delta, x.z); x.w = fmaf(k4[3], delta, x.w);
            st_h4(rowp + r * (LD / 2), x);
        }
    }
}

// ---------------------------------------------------------------- prompt ingestion in chunks
// The greedy pick of every column of a chunk, from the candidates of the fused head (k_argmax_t without a stream's
// bookkeeping), and a table-driven copy: both for chunks that verify guessed tokens.
__global__ void k_pick_cols(const Top *top, int nset, int *pick) { PDL_WAIT();
    __shared__ Top red[32];
    const int b = blockIdx.x;
    const Top *tp = top + (size_t)b * nset;
    Top t = {-INFINITY, 0x7fffffff, -INFINITY};
    for (int n = threadIdx.x; n < nset; n += blockDim.x) top_merge(t, tp[n]);
    for (int o = 16; o > 0; o >>= 1) {
        Top u = {__shfl_xor_sync(0xffffffffu, t.v, o), __shfl_xor_sync(0xffffffffu, t.i, o), __shfl_xor_sync(0xffffffffu, t.s, o)};
        top_merge(t, u);
    }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = t;
    __syncthreads();
    if (threadIdx.x == 0) { for (int i = 1; i < (int)blockDim.x / 32; ++i) top_merge(t, red[i]); pick[b] = picked(t.i); }
}
struct CopyTab { uint32_t *src, *dst; uint32_t words, pad; };
__global__ void k_copy_tab(const CopyTab *tab, int parts) { PDL_WAIT();
    const CopyTab t = tab[blockIdx.x / parts]; const int part = blockIdx.x % parts;
    const uint32_t lo = (uint32_t)((uint64_t)t.words * part / parts), hi = (uint32_t)((uint64_t)t.words * (part + 1) / parts);
    for (uint32_t i = lo + threadIdx.x; i < hi; i += blockDim.x) t.dst[i] = t.src[i];
}
// A chunk is a batch whose columns are consecutive positions of sequences: up to PFS segments, each n consecutive
// positions of one slot (a slot is in at most one segment of a chunk). The matrix products and the input stages run
// once for all columns, as in a step. What is sequential in the position is done here without one launch per
// position, and the segments run side by side:
// - DeltaNet: k_gdn_cpre does everything per (column, head) in parallel (the conv takes its three earlier inputs
//   from the neighbouring columns, or from the slot's history before the chunk); k_gdn_chunk then walks the columns
//   with the state rows in registers: one launch per layer, the state is read once and written once.
// - Attention: k_attn_kv writes the keys and values of all columns to the slot's cache, then every column attends
//   to the positions before its own in parallel (k_attn_x<1, 1>).
// The columns no segment covers are padding and touch no state.
constexpr int PFS = 32, PFB = 64;                            // segments per chunk; the state is rounded to half precision after every PFB-th position
struct Pf { int slot, pos0, n, col0, first, r0, r1, r2; };   // n columns from col0: positions pos0.. of slot; first: the slot's first chunk (the server clears its state then)
struct PfTab { int nseg, r[7]; Pf seg[PFS]; };
// Per column, for the kernels that work by column: [0] position, [4] slot, [5] segment, [6] column within it (-1: padding; it then
// carries the position and slot of segment 0, whose cache it may read but never writes).
__global__ void k_pf_setup(const PfTab *pf, int *st2) { PDL_WAIT();
    const int c = threadIdx.x, ns = pf->nseg; int *sc = st2 + c * 256;
    sc[0] = pf->seg[0].pos0; sc[4] = pf->seg[0].slot; sc[5] = -1;
    for (int i = 0; i < ns; ++i) {
        const Pf p = pf->seg[i];
        if (c >= p.col0 && c < p.col0 + p.n) { sc[0] = p.pos0 + c - p.col0; sc[4] = p.slot; sc[5] = i; sc[6] = c - p.col0; }
    }
}
__global__ void k_pf_done(const PfTab *pf, int *st) { PDL_WAIT(); if ((int)threadIdx.x < pf->nseg) { const Pf p = pf->seg[threadIdx.x]; st[p.slot * 256] = p.pos0 + p.n; } }
// The conv history of channel ch for the column at position pos (column c of the chunk, the cl-th of its segment).
__device__ __forceinline__ float4 pf_hist(const float *proj, const float4 *ring, int ch, int c, int cl, int pos) {
    const float4 r = ring[ch];
    float a[4] = {r.x, r.y, r.z, r.w};
    #pragma unroll
    for (int j = 1; j <= 3; ++j) if (cl - j >= 0) a[(pos - j) & 3] = proj[(size_t)(c - j) * N_IN + ch];
    return make_float4(a[0], a[1], a[2], a[3]);
}
// k_gdn_pre for a column of a chunk: the same record (k, q, value conv, k.q, g, beta), no pending-term products.
__global__ void k_gdn_cpre(const float *proj, const float4 *convw, const float4 *ring, const float *a_log, const float *dt_bias,
                           float *pre, float *sz, const int *st2) { PDL_WAIT();
    __shared__ float qk[2][LD], gb[2];
    const int c = blockIdx.x / LH, h = blockIdx.x % LH, t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int *sc = st2 + c * 256;
    if (sc[5] < 0) return;
    const float *pc = proj + (size_t)c * N_IN;
    ring += (size_t)sc[4] * CONV; sz += (size_t)c * H; pre += ((size_t)c * LH + h) * PRE;
    const int pos = sc[0], cl = sc[6];
    if (w < 2) {
        const int cq = (w * KH + h / VPK) * LD + lane * 4;
        const float4 pq = *(const float4 *)(pc + cq);
        const float cur[4] = {pq.x, pq.y, pq.z, pq.w};
        float v[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j) v[j] = gdn_conv(pf_hist(proj, ring, cq + j, c, cl, pos), convw[cq + j], cur[j], pos);
        float ss = v[0] * v[0];
        ss = fmaf(v[1], v[1], ss); ss = fmaf(v[2], v[2], ss); ss = fmaf(v[3], v[3], ss);
        ss = warp_sum(ss);
        const float inv = 1.0f / sqrtf(ss / LD + 1e-6f / LD);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = w == 0 ? bf16r(v[j] * inv * (1.0f / LD)) : bf16r(v[j] * inv * 0.08838834764831845f);
            qk[w][lane * 4 + j] = x; pre[(w == 0 ? LD : 0) + lane * 4 + j] = x;
        }
    } else if (w == 2) {
        const float sp = pc[OFF_A + h] + dt_bias[h], al = a_log[h], bp = pc[OFF_B + h];
        const float gv = expf(-expf(al) * (fmaxf(sp, 0.0f) + log1pf(expf(-fabsf(sp)))));
        const float bv = bf16r(sigm(bp));
        if (lane == 0) { pre[3 * LD + 2 * GR + 1] = gv; pre[3 * LD + 2 * GR + 2] = bv; }
    } else if (w >= 4 && w < 8) {
        const int d = t - 128, cv = (2 * KH + h) * LD + d;
        pre[2 * LD + d] = bf16r(gdn_conv(pf_hist(proj, ring, cv, c, cl, pos), convw[cv], pc[cv], pos));
    } else if (w >= 8 && w < 12) sz[h * LD + t - 256] = silu(pc[CONV + h * LD + t - 256]);
    __syncthreads();
    if (w == GR) {
        const float *q4 = qk[0] + lane * 4, *k4 = qk[1] + lane * 4;
        float kq = k4[0] * q4[0];
        kq = fmaf(k4[1], q4[1], kq); kq = fmaf(k4[2], q4[2], kq); kq = fmaf(k4[3], q4[3], kq);
        kq = warp_sum(kq);
        if (lane == 0) pre[3 * LD + 2 * GR] = kq;
    }
}
// The recurrence over the columns of a segment for NR state rows per warp (grid: segments * LH * NB blocks). The pending terms of the slot are folded
// into the rows first; the rows then stay in fp32 registers for the whole chunk (a step rounds them to half every
// GR positions) and are written back once. Per position, as in a step: delta = (v - g S.k) beta,
// y = g S.q + delta k.q, S = g S + delta k^T. The record of the next column is loaded while this one is computed.
template <int NR, int WB>
__global__ void k_gdn_chunk(const float *pre, float *S, const float *Kh, const float *Dh, const float *meta, float *y, const PfTab *pf) { PDL_WAIT();
    constexpr int NB = LD / (WB * NR);
    const int sg = blockIdx.x / (LH * NB), bh = blockIdx.x % (LH * NB);
    if (sg >= pf->nseg) return;
    const Pf p = pf->seg[sg];
    const int h = bh / NB, t = threadIdx.x, w = t >> 5, lane = t & 31, d0 = (bh % NB * WB + w) * NR;
    pre += (size_t)p.col0 * LH * PRE; y += (size_t)p.col0 * H;
    Kh += (size_t)p.slot * LH * GR * LD; Dh += (size_t)p.slot * LH * LD * GR; meta += (size_t)p.slot * MP * LH * (GR + 2);
    float *rowp = (float *)((char *)S + ((((size_t)p.slot * LH + h) * LD + d0) * LD + lane * 4) * 2);
    const float *mr = meta + ((size_t)(p.pos0 & 1) * LH + h) * (GR + 2);
    const float Gp = mr[0];
    float4 x[NR];
    #pragma unroll
    for (int r = 0; r < NR; ++r) { x[r] = ld_h4(rowp + r * (LD / 2)); x[r].x *= Gp; x[r].y *= Gp; x[r].z *= Gp; x[r].w *= Gp; }
    #pragma unroll
    for (int j = 0; j < GR - 1; ++j) {
        const float cl = mr[2 + j];
        const float4 kj = *(const float4 *)(Kh + ((size_t)h * GR + j) * LD + lane * 4);
        #pragma unroll
        for (int r = 0; r < NR; ++r) {
            const float f = cl * Dh[((size_t)h * LD + d0 + r) * GR + j];
            x[r].x = fmaf(f, kj.x, x[r].x); x[r].y = fmaf(f, kj.y, x[r].y); x[r].z = fmaf(f, kj.z, x[r].z); x[r].w = fmaf(f, kj.w, x[r].w);
        }
    }
    // The records (k, q, v and three scalars a position) stand sixteen positions at a time in shared memory; the sixteen after them are
    // asked for while these are worked through, so the walk never waits for one.
    constexpr int RB = 16; static_assert(WB * 32 == 128 && NR == 4, "who loads what, and the sums' exchange");
    __shared__ __align__(16) float kq[RB][2 * LD], vs[RB][WB * NR], sc[RB][4];
    const int b0 = bh % NB * WB * NR; float4 nx[9];
    const auto ask = [&](int c0) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) { const int c = c0 + 2 * i + (t >> 6); if (c < p.n) nx[i] = ((const float4 *)(pre + ((size_t)c * LH + h) * PRE))[t & 63]; }
        const int c = c0 + (t < 64 ? t >> 2 : t - 64);
        if (t < 64 + RB && c < p.n) nx[8] = *(const float4 *)(pre + ((size_t)c * LH + h) * PRE + (t < 64 ? 2 * LD + b0 + (t & 3) * 4 : 3 * LD + 2 * GR));
    };
    #pragma unroll
    for (int i = 0; i < 9; ++i) nx[i] = make_float4(0, 0, 0, 0);
    ask(0);
    #pragma unroll 1
    for (int c0 = 0; c0 < p.n; c0 += RB) {
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) ((float4 *)kq[2 * i + (t >> 6)])[t & 63] = nx[i];
        if (t < 64) ((float4 *)vs[t >> 2])[t & 3] = nx[8]; else if (t < 64 + RB) *(float4 *)sc[t - 64] = nx[8];
        __syncthreads();
        ask(c0 + RB);
        #pragma unroll 1
        for (int e = 0; e < min(RB, p.n - c0); ++e) {
            const int c = c0 + e;
            const float4 kv = ((const float4 *)kq[e])[lane], qv = ((const float4 *)(kq[e] + LD))[lane], vd = ((const float4 *)vs[e])[w], k3 = *(const float4 *)sc[e];
            const float kq1 = k3.x, g = k3.y, beta = k3.z;
            float a[NR], b[NR];
            #pragma unroll
            for (int r = 0; r < NR; ++r) {
                float u = x[r].x * kv.x, z = x[r].x * qv.x;
                u = fmaf(x[r].y, kv.y, u); u = fmaf(x[r].z, kv.z, u); u = fmaf(x[r].w, kv.w, u);
                z = fmaf(x[r].y, qv.y, z); z = fmaf(x[r].z, qv.z, z); z = fmaf(x[r].w, qv.w, z);
                a[r] = u; b[r] = z;
            }
            // warp_sum of the eight, its additions in its order (16, 8, 4, 2, 1 apart): a half of the lanes goes on with a half of the rows,
            // then a quarter with one, so it takes 12 exchanges instead of 40. Lanes 8 r .. 8 r + 7 have row r; 3 more give every lane every delta.
            const bool h1 = lane & 16, h0 = lane & 8;
            float a0 = (h1 ? a[2] : a[0]) + __shfl_xor_sync(0xffffffffu, h1 ? a[0] : a[2], 16), a1 = (h1 ? a[3] : a[1]) + __shfl_xor_sync(0xffffffffu, h1 ? a[1] : a[3], 16);
            float z0 = (h1 ? b[2] : b[0]) + __shfl_xor_sync(0xffffffffu, h1 ? b[0] : b[2], 16), z1 = (h1 ? b[3] : b[1]) + __shfl_xor_sync(0xffffffffu, h1 ? b[1] : b[3], 16);
            float u = (h0 ? a1 : a0) + __shfl_xor_sync(0xffffffffu, h0 ? a0 : a1, 8), z = (h0 ? z1 : z0) + __shfl_xor_sync(0xffffffffu, h0 ? z0 : z1, 8);
            #pragma unroll
            for (int o = 4; o > 0; o >>= 1) { u += __shfl_xor_sync(0xffffffffu, u, o); z += __shfl_xor_sync(0xffffffffu, z, o); }
            const int r = lane >> 3; const float vr = r == 0 ? vd.x : r == 1 ? vd.y : r == 2 ? vd.z : vd.w;
            const float dl = (vr - g * u) * beta;
            if ((lane & 7) == 0) y[(size_t)c * H + h * LD + d0 + r] = bf16r(fmaf(dl, kq1, g * z));
            const float p8 = __shfl_xor_sync(0xffffffffu, dl, 8), lo = h0 ? p8 : dl, hi = h0 ? dl : p8, lo2 = __shfl_xor_sync(0xffffffffu, lo, 16), hi2 = __shfl_xor_sync(0xffffffffu, hi, 16);
            const float delta[NR] = {h1 ? lo2 : lo, h1 ? hi2 : hi, h1 ? lo : lo2, h1 ? hi : hi2};
            // A segment may span several blocks of PFB positions; the rows go through half precision where a chunk of
            // PFB positions would have stored them, so the arithmetic does not depend on how the positions are packed.
            const bool half = ((p.pos0 + c + 1) & (PFB - 1)) == 0 && c + 1 < p.n;
            #pragma unroll
            for (int i = 0; i < NR; ++i) {
                x[i].x = fmaf(kv.x, delta[i], g * x[i].x); x[i].y = fmaf(kv.y, delta[i], g * x[i].y);
                x[i].z = fmaf(kv.z, delta[i], g * x[i].z); x[i].w = fmaf(kv.w, delta[i], g * x[i].w);
                if (half) { x[i].x = __half2float(__float2half_rn(x[i].x)); x[i].y = __half2float(__float2half_rn(x[i].y)); x[i].z = __half2float(__float2half_rn(x[i].z)); x[i].w = __half2float(__float2half_rn(x[i].w)); }
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < NR; ++r) st_h4(rowp + r * (LD / 2), x[r]);
}
// After the chunk: the conv history of the slot holds the last inputs, and nothing is pending (G = 1, n = 0).
__global__ void k_gdn_fin(const float *proj, float4 *ring, float *meta, const PfTab *pf) { PDL_WAIT();
    constexpr int NBF = (CONV + 255) / 256;
    const int sg = blockIdx.x / NBF;
    if (sg >= pf->nseg) return;
    const Pf p = pf->seg[sg]; const int ch = blockIdx.x % NBF * 256 + threadIdx.x;
    if (ch < CONV) {
        float *r = (float *)(ring + (size_t)p.slot * CONV + ch);
        for (int c = max(0, p.n - 4); c < p.n; ++c) r[(p.pos0 + c) & 3] = proj[(size_t)(p.col0 + c) * N_IN + ch];
    }
    if (ch < MP * LH * (GR + 2)) meta[(size_t)p.slot * MP * LH * (GR + 2) + ch] = ch % (GR + 2) == 0 ? 1.0f : 0.0f;
}
// Key and value of every column into the slot's cache, with the arithmetic of k_attn_x (norm in its summation
// order, weight, rotation, bf16). Grid: columns * KVH blocks of HD threads.
__global__ void k_attn_kv(const float *proj, const float *knw, const float *cs_all, const float *sn_all, uint16_t *K16, uint16_t *V16,
                          const int *st2, int ctx) { PDL_WAIT();
    __shared__ float red[HD], res;
    const int c = blockIdx.x / KVH, kvh = blockIdx.x % KVH, d = threadIdx.x;
    const int *sc = st2 + c * 256;
    if (sc[5] < 0) return;
    const int pos = sc[0], slot = sc[4];
    const float *pk = proj + (size_t)c * N_IN + QH * 512 + kvh * HD, *pv = pk + KVH * HD;
    const size_t row = ((size_t)(slot * KVH + kvh) * ctx + pos) * HD;
    const int dp = d < ROT / 2 ? d + ROT / 2 : d - ROT / 2;
    const float x = pk[d], xp = d < ROT ? pk[dp] : 0.0f;
    red[d] = x * x;
    V16[row + d] = (uint16_t)(__float_as_uint(pv[d]) >> 16);
    __syncthreads();
    if (d < 32) {
        float a[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) a[k] = red[d + 32 * k];
        for (int sp = 4; sp > 0; sp >>= 1)
            for (int k = 0; k < sp; ++k) a[k] += a[k + sp];
        float cc = a[0];
        for (int o = 16; o > 0; o >>= 1) cc += __shfl_down_sync(0xffffffffu, cc, o);
        if (d == 0) res = cc;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(res / HD + 1e-6f);
    float a = bf16r(knw[d] * (x * inv));
    if (d < ROT) {
        const float bb = bf16r(knw[dp] * (xp * inv)), csd = cs_all[(size_t)pos * 32 + (d & 31)], snd = sn_all[(size_t)pos * 32 + (d & 31)];
        if (d < ROT / 2) a = bf16r(a * csd - bb * snd); else a = bf16r(a * csd + bb * snd);
    }
    K16[row + d] = (uint16_t)(__float_as_uint(a) >> 16);
}

#include "pf_attn.cuh"
#include "pf_dense.cuh"

struct Batch {
    Engine base;                       // weights, tables, the CUDA stream; its state buffers are replaced by [streams][...] ones
    int B = 16;                        // streams of the matrix products (a multiple of 8)
    int Ba = 16;                       // active streams: the per-stream kernels run only for these
    float *h, *h2, *r, *proj, *mix, *gu, *ybuf, *szbuf, *logits, *gs, *margin, *mpart, *lpart, *opart;
    uint16_t *xb; int *tok, *out, *st;
    int mmflags = 0;                   // V2_MMFLAGS: 2 = stream-group-major grid for the layer products, 4 = x experiment
    int no[6] = {2, 2, 2, 2, 2, 2};    // stream octets per warp, per shape (V2_NO); 2 = k_mmt
    int lay[6][2] = {{4, 8}, {4, 8}, {2, 8}, {4, 4}, {2, 16}, {8, 2}};   // (row sets, slices): in, in (attention), out, gate+up, down, head
    int attn_hpb = 1;
    int qthreads = 512;                // V2_QT: threads per block of k_mmq
    int pf1 = 1, pf1_blocks = 48, pf1_threads = 64, pf1_u = 32; int pf1_maxb = envi("V2_PF1_MAXB", 32);   // largest batch the conveyor runs for (64 streams: no gain)   // V2_PF1=lead[,blocks,threads,loads in flight]: weight conveyor for one stream, lead in products; -1 = off
    cudaStream_t s2 = nullptr; std::vector<cudaEvent_t> evs; size_t evn = 0; unsigned *pfsink = nullptr;
    // Tokens the draft head picks its draft among (V2_MTP_ROWS). A draft only has to be right often, and the output
    // layer is the larger half of a draft's cost, so the default reads the first 98,304 rows of it: that is 4 %
    // more tokens per second than the whole vocabulary on 2B, and 3 points fewer drafts held.
    // Rows of the vocabulary the draft head picks among, settled over four texts rather than one. 32,768 was the
    // default for a while on a single text's sweep, where it drafted as well as 98,304 for a third of the bytes; on
    // four it lost 13 to 15 % on two of them and 8.6 % of a request over HTTP. 65,536 is the measured answer: ahead
    // of 98,304 on every one of the four in pass mode (+1.4 to +3.0 %, +2.1 % summed) and 3.5 to 4.0 % faster over
    // HTTP at one stream in three alternating rounds, while reading 59 MB a pass instead of 88.
    int mtp_rows = envi("V2_MTP_ROWS", 65536) / 1024 * 1024;
    // The chained call guesses two positions ahead from a trunk state the big model has not refreshed, so it is
    // right about a third of the time at best. V2_MTP_ROWS2 gives it its own row count: every row it does not read
    // is a byte off the pass, and the question is how few it can take before even that third goes.
    // The chained call's own row count - and the same one-text trap caught me here too. Over 300 tokens of one
    // text the chained draft was right 29.4 % of the time at 4,096 against 29.9 % at 32,768, so 4,096 was the
    // default for a day. Over four texts it loses the chained draft on two of them: 2.18 tokens a pass against 2.42
    // on one, 1.90 against 1.98 on another, with the other two unaffected. 32,768 it is. A row count is a thing to
    // measure on several texts, never one, however clean the single text's curve looks.
    int mtp_rows2 = envi("V2_MTP_ROWS2", 32768) / 1024 * 1024;
    int mtp_chain = 0;                                       // set while the second, chained call runs
    bool mtp_on = false; Layer M; QMat mfc; const float *m_ne = nullptr, *m_nh = nullptr, *m_norm = nullptr;   // the draft head (load_mtp)
    float *mh = nullptr, *mh2 = nullptr, *hfin = nullptr, *memb = nullptr; int *mst = nullptr, *mpick = nullptr, *mtok = nullptr, *mforce = nullptr; char *mtp_base = nullptr;
    int cmax = 0;                                        // the widest launch: buffers per column are allocated for this many
    float *tapsnap = nullptr; int *tapslot = nullptr;     // the kept tap of every delta layer, and which slot it is
    // The head's 95 MB are saved once a step, but the coarse pass runs over every row for every column and each
    // column keeps its own sixty-four best sets, so the cost grows with the batch while the saving does not. It is
    // therefore gated on the batch, and the server, which captures a graph per stream count, gets the right choice
    // for each. Where the gate falls is a card's own answer, and the two cards disagree sharply:
    //   36 multiprocessors   -10.6 % at one stream, -4.7 % at eight, -0.9 % at sixteen, +3.1 % at twenty-four
    //   170 multiprocessors   -4.5 % at one,  -3.3 % at two, -1.3 % at four, +2.6 % at eight, +9.4 % at sixteen
    // So the bigger card carries it less far, not further, which is the opposite of what was guessed here: its exact
    // head is already cheap against its bandwidth, so the coarse pass's arithmetic dominates sooner, and its gain at
    // one stream is less than half the small card's. Both are the minimum of several interleaved rounds.
    // The default below reproduces both measurements and is, honestly, a fit through two points: a boundary of 4 at
    // 170 multiprocessors and 16 at 36. A third card should be measured rather than trusted to it.
    // The comparison is against Ba, the columns actually driven, not B, which is padded up to eight. The coarse
    // pass's cost is per column, so Ba is what it follows - and a boundary below eight means nothing at all against
    // the padded number, which is how the first version of this gate came to do nothing on this card.
    int chead_maxb = envi("V2_CHEAD_MAXB", 0);
    int chead_want = -1;                                  // -1: the default or V2_CHEAD; 0: off, whatever they say
    size_t free_at_start = 0;                             // what the card had free before this process allocated anything
    size_t l2 = 0;                                        // the card's L2, read from the driver: what the conveyor can hold
    int sms = 170;                                        // the card's multiprocessors: 170 was this one's, read at init
    int pair = 0; int *ppick = nullptr;   // pair: 1 = the pick goes to ppick and the host keeps the positions; 2 = also: stream 1 is the next position of stream 0's sequence
    int qdp = 0;                       // V2_DP=1: k_mmq1 with byte dot products instead of the tensor core
    int qfuse1 = 6;                    // V2_FUSE1: one active stream, the input stage inside the product (k_mmq1); bit pre - 1 per stage kind
    int qnr = 2, qnr_min = H > 2048 ? 256 : 128;   // measured: 2B gains from 128 streams, 9B from 256
    // V2_QR=<sets per warp>[,<from this many streams>]: row sets that share the activation loads in k_mmq
    int act_th = 512;                  // V2_ACT_TH: threads a rotation group in k_prep_act_g (measured: 967 us a step against 978 at 256 and 992 at 128)
    int bar_on = 4;                    // V2_BAR: how the activation stage is arranged. 4 (the default): one block a
                                       // rotation group, each with its own scale, which the product applies a group
                                       // at a time - no block waits for another. 2: the same blocks, joining their
                                       // scale through device memory. 1: the stage inside block 0 of the product.
                                       // 0: one block for the whole vector, as it was. 3 and 5 price the join.
    bool lay_env = false;              // V2_LAYOUT given: configure() leaves the layout alone
    int qmode = 0;                     // V2_Q: trellis-coded weights through k_mmq
    // V2_DUMP=<file> (with V2_Q): for calibration. Every step appends, per layer product in the order in, out,
    // gate+up, down: float scale, then K int8 in fragment order (inside every 64 columns, column 32 f + 16 h + 4 t + e
    // is byte 16 t + 8 f + 4 h + e). Stream 0 only; x~ = scale * int8 is the rotated input H diag(sign) x.
    FILE *dump = nullptr; std::vector<char> dump_host;
    int qfuse = 0;                     // the greedy pick inside the head product (V2_NOFUSE=1: logits and k_argmax_b)
    PfGrp *pgrp = nullptr; float *qturn = nullptr; int pa_grp = 1;   // a prompt chunk's attention (pf_attn.cuh); pa_grp: groups of columns a launch
    int wide_min = envi("V2_WIDE", 256);   // columns from which the products run by pf_dense.cuh
    int pf_segs = 1;                   // the segments the chunk kernels are launched for (1..PFS)
    int *cpick = nullptr;              // the pick of every column of a chunk run with the head
    PfTab *pf = nullptr; int *ptok = nullptr, *st2 = nullptr, *mptok = nullptr;   // chunked prompt ingestion: the chunk, its tokens, the token after each (draft head), its per-column positions
    bool sample = false; Samp *samp = nullptr;   // sample: the head writes logits and the k_samp_* kernels pick with samp[stream] (zero = greedy)
    Top *stop = nullptr; unsigned long long *shm = nullptr, *ssum = nullptr, *stot = nullptr; int *shc = nullptr, *scut = nullptr;   // what the k_samp_* kernels pass on
    Top *tops = nullptr;               // [streams][sets of 16 rows] candidates of the fused pick
    // The two-stage output layer (V2_CHEAD=<levels>, 4 = two bits a weight): the coarse copy, its levels as four
    // bytes in one word, and what the coarse pass hands the exact one.
    uint32_t *chw = nullptr, clvl = 0; float *csrow = nullptr;
    Top *ctop = nullptr; int *glist = nullptr, *gcnt = nullptr, chead_ng = 0, chead_bits = 2, chead_k = 64;
    // V2_NORM_TH: the thread count of the norm stage, which sets how many values a thread owns (H / threads).
    int norm_e4 = 4;
    void norm_go(int grid, cudaStream_t st, const float *x, const float *r, const float *w, float *h_out, int add,
                 uint16_t *xp, float *gp, const float *qs) {
        if (norm_e4 == 16) k_prep_norm<16><<<grid, H / 16, 0, st>>>(x, r, w, h_out, add, xp, gp, qs);
        else if (norm_e4 == 8) k_prep_norm<8><<<grid, H / 8, 0, st>>>(x, r, w, h_out, add, xp, gp, qs);
        else k_prep_norm<4><<<grid, H / 4, 0, st>>>(x, r, w, h_out, add, xp, gp, qs);
    }
    int chead_check = 0, *tok2 = nullptr; unsigned *ccnt = nullptr; float *cval = nullptr, *cgap = nullptr;   // V2_CHEAD_CHECK: the exact head decides alongside
    struct QT { unsigned char *T; float *srow, *sign; int code; };   // code: 2 = t3, 3 = t3p5, 4 = t4
    std::map<std::string, QT> qt;                           // trellis tiles, row scales and signs of a matrix, by its name
    const float *qsg(const QMat &m) const { return qmode && qt.count(m.name) ? qt.at(m.name).sign : nullptr; }
    template <class Fn> void each_matrix(Fn fn) {           // (matrix, name in the packed directory, N, K)
        for (int i = 0; i < LAYERS; ++i) {
            Layer &l = base.L[i]; const std::string n = "L" + std::to_string(i) + ".";
            fn(l.in, n + (l.delta ? "in" : "qkv"), l.delta ? N_IN : N_QKV, H); fn(l.out, n + (l.delta ? "out" : "o"), H, H);
            fn(l.gu, n + "gu", N_GU, H); fn(l.down, n + "down", H, INTER);
        }
        fn(base.headm, std::string("head"), V, H);
    }
    // Random tiles: timing only.
    void make_all_qrand() {
        each_matrix([&](const QMat &m, const std::string &, int N, int K) {
            const size_t nb = (size_t)(N / 16) * (K / 512) * (qmode + 4) * 512;
            std::vector<uint64_t> buf(nb / 8);
            uint64_t x = 0x9E3779B97F4A7C15ull ^ (uint64_t)N * 1315423911ull ^ (uint64_t)K;
            for (uint64_t &v : buf) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; v = x; }
            QT q; q.code = qmode; CK(cudaMalloc(&q.T, nb)); CK(cudaMemcpy(q.T, buf.data(), nb, cudaMemcpyHostToDevice));
            std::vector<float> sr(N, 0.1455f / sqrtf((float)K)), sg(K, 1.0f);
            CK(cudaMalloc(&q.srow, (size_t)N * 4)); CK(cudaMemcpy(q.srow, sr.data(), (size_t)N * 4, cudaMemcpyHostToDevice));
            CK(cudaMalloc(&q.sign, (size_t)K * 4)); CK(cudaMemcpy(q.sign, sg.data(), (size_t)K * 4, cudaMemcpyHostToDevice));
            qt[m.name] = q;
        });
    }
    // Tiles encoded by engine/pack_q.py: <dir>/q-<code>.bin and .txt.
    void load_q(const char *dir, const char *code) {
        const std::string mf = std::string(dir) + "/q-" + code + ".txt", bf = std::string(dir) + "/q-" + code + ".bin";
        std::map<std::string, std::pair<unsigned long long, unsigned long long>> t;
        FILE *f = fopen(mf.c_str(), "r"); if (!f) { fprintf(stderr, "cannot open %s (run engine/pack_q.py)\n", mf.c_str()); exit(1); }
        char name[128]; unsigned long long o, sz;
        while (fscanf(f, "%127s %llu %llu", name, &o, &sz) == 3) t[name] = {o, sz};
        fclose(f);
        f = fopen(bf.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", bf.c_str()); exit(1); }
        std::vector<char> host; CardLoad big;
        auto up = [&](const std::string &n, size_t want) {
            const auto it = t.find(n);
            if (it == t.end() || it->second.second != want) { fprintf(stderr, "%s: missing or wrong size in %s\n", n.c_str(), mf.c_str()); exit(1); }
            char *d; CK(cudaMalloc(&d, want)); if (want >= (size_t)1 << 20) { big.add(bf, it->second.first, d, want); return d; }
            host.resize(want);
            _fseeki64(f, (long long)it->second.first, SEEK_SET);
            if (fread(host.data(), 1, want, f) != want) { fprintf(stderr, "cannot read %s\n", bf.c_str()); exit(1); }
            CK(cudaMemcpy(d, host.data(), want, cudaMemcpyHostToDevice));
            return d;
        };
        each_matrix([&](const QMat &m, const std::string &n, int N, int K) {
            QT q;
            const auto it = t.find(n + ".Q");
            if (it == t.end()) { fprintf(stderr, "%s.Q missing in %s\n", n.c_str(), mf.c_str()); exit(1); }
            const size_t per = (size_t)(N / 16) * (K / 512) * 512;        // bytes per four words of every tile
            q.code = (int)(it->second.second / per) - 4;                  // 6, 7, 8 chunks of four words = t3, t3p5, t4
            if (q.code < 2 || q.code > 4 || it->second.second % per) { fprintf(stderr, "%s.Q: unknown code\n", n.c_str()); exit(1); }
            q.T = (unsigned char *)up(n + ".Q", per * (q.code + 4));
            q.srow = (float *)up(n + ".R", (size_t)N * 4); q.sign = (float *)up(n + ".G", (size_t)K * 4);
            qt[m.name] = q;
        });
        big.finish(); fclose(f);
    }
    // The coarse copy of the output layer, <dir>/chead-<n>.bin (tools/pack_head_coarse.py). Without it the head
    // stays exact over every row, as before.
    bool load_chead(const char *dir, int n) {
        char path[512]; snprintf(path, sizeof path, "%s/chead-%d.bin", dir, n);
        FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "no %s: the output layer stays exact\n", path); return false; }
        int hd[5]; unsigned char lv[8] = {};
        const bool ok = fread(hd, 4, 5, f) == 5 && hd[0] == 0x31444843 && hd[1] == V && hd[2] == H && hd[3] == n && fread(lv, 1, n, f) == (size_t)n;
        if (!ok) { fclose(f); fprintf(stderr, "%s: not this model\n", path); return false; }
        clvl = (uint32_t)lv[0] | ((uint32_t)lv[1] << 8) | ((uint32_t)lv[2] << 16) | ((uint32_t)lv[3] << 24);
        chead_bits = n == 2 ? 1 : 2;                         // two levels are one bit a weight, four are two
        const size_t words = (size_t)(V / 16) * (H / 64) * chead_bits * 32;
        std::vector<float> sr(V); std::vector<uint32_t> w(words);
        if (fread(sr.data(), 4, V, f) != (size_t)V || fread(w.data(), 4, words, f) != words) { fprintf(stderr, "%s: short\n", path); exit(1); }
        fclose(f);
        CK(cudaMalloc(&csrow, (size_t)V * 4)); CK(cudaMemcpy(csrow, sr.data(), (size_t)V * 4, cudaMemcpyHostToDevice));
        CK(cudaMalloc(&chw, words * 4)); CK(cudaMemcpy(chw, w.data(), words * 4, cudaMemcpyHostToDevice));
        printf("coarse head: %d levels (%d bit%s a weight), %.1f MB a step against %.1f MB exact\n", n, chead_bits, chead_bits > 1 ? "s" : "", words * 4 / 1e6,
               (double)qt.at(base.headm.name).code * 0 + (size_t)(V / 16) * (H / 512) * 512.0 * (qt.at(base.headm.name).code + 4) / 1e6);
        return true;
    }
    int tall[6] = {};                  // V2_TALL: per shape, 1 = k_mmtall (a warp owns 128 rows); slices from lay[][1]
    std::map<std::string, unsigned char *> tiles;           // tile-format copy of a matrix, by its name (V2_TILE)
    // Host-side repack of one matrix into the tile format read by k_mmt. N must be a multiple of 16.
    void make_tiles(const QMat &m, int N, int K) {
        const int G = K / 64;
        std::vector<uint32_t> w((size_t)(K / 8) * N); std::vector<uint16_t> sv((size_t)G * N), bv((size_t)G * N);
        CK(cudaMemcpy(w.data(), m.W, w.size() * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(sv.data(), m.S, sv.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(bv.data(), m.B, bv.size() * 2, cudaMemcpyDeviceToHost));
        std::vector<unsigned char> out((size_t)(N / 16) * G * 576);
        for (int rs = 0; rs < N / 16; ++rs) for (int grp = 0; grp < G; ++grp) {
            unsigned char *blk = out.data() + ((size_t)rs * G + grp) * 576;
            for (int g = 0; g < 8; ++g) {
                const int ra = rs * 16 + g, rc = ra + 8;
                for (int t = 0; t < 4; ++t) for (int tile = 0; tile < 4; ++tile) {
                    const size_t j = (size_t)(grp * 8 + tile * 2) * N;
                    unsigned char *q = blk + (g * 4 + t) * 16 + tile * 4;
                    q[0] = (unsigned char)(w[j + ra] >> (8 * t)); q[1] = (unsigned char)(w[j + rc] >> (8 * t));
                    q[2] = (unsigned char)(w[j + N + ra] >> (8 * t)); q[3] = (unsigned char)(w[j + N + rc] >> (8 * t));
                }
                uint16_t *q = (uint16_t *)(blk + 512 + g * 8);
                q[0] = sv[(size_t)grp * N + ra]; q[1] = bv[(size_t)grp * N + ra]; q[2] = sv[(size_t)grp * N + rc]; q[3] = bv[(size_t)grp * N + rc];
            }
        }
        unsigned char *d; CK(cudaMalloc(&d, out.size())); CK(cudaMemcpy(d, out.data(), out.size(), cudaMemcpyHostToDevice));
        tiles[m.name] = d;
    }
    void make_all_tiles() {
        for (Layer &l : base.L) { make_tiles(l.in, l.delta ? N_IN : N_QKV, H); make_tiles(l.out, H, H); make_tiles(l.gu, N_GU, H); make_tiles(l.down, H, INTER); }
        make_tiles(base.headm, V, H);
    }
    int gdn_rows = 4;                  // state rows per warp in the DeltaNet kernel (V2_GDN_ROWS; 1 = k_gdn4)
    bool gdn_half = true;              // DeltaNet state stored in half precision (k_gdn7 only); V2_GDN_HALF=0: fp32
    bool gdn_defer = true;             // deferred state write, k_gdn7 (V2_GDN_DEFER=0: k_gdn6)
    float *gKh[LAYERS] = {}, *gDh[LAYERS] = {}, *gMeta[LAYERS] = {};
    // k_gdn_pre + k_gdn_rows<rows per warp, warps per block> from split_min streams (V2_GDN_SPLIT=<rows>,<warps>, 0 = k_gdn7 always).
    // Measured (bench/results/v2-gdn-split.txt): 1 stream +1 %, 8 streams -1..-3 %, 64 streams -5 % (9B) and -8 % (2B).
    int split_nr = 4, split_wb = 4, split_min = 8; float *gpre = nullptr;
    int skip = 0;                      // ablation (timing only): 1 input stages, 2 layer products, 4 DeltaNet, 8 attention, 16 head

    // cols: columns for prompt chunks, if more than the streams (the per-column buffers are sized for the larger).
    void init(const char *dir, int ctx, int streams, int cols = 0) {
        B = streams; Ba = streams;
        { size_t fr = 0, tt = 0; if (cudaMemGetInfo(&fr, &tt) == cudaSuccess) free_at_start = fr; }
        { cudaDeviceProp pr; int dev = 0; CK(cudaGetDevice(&dev)); CK(cudaGetDeviceProperties(&pr, dev));
          sms = pr.multiProcessorCount; l2 = (size_t)pr.l2CacheSize;
          // V2_L2_MB pretends the card has a smaller L2, so the rule below can be tested on a card that does not
          // trip it. It changes nothing else: the conveyor still pulls the same bytes into the real cache.
          if (const int mb = envi("V2_L2_MB", 0)) l2 = (size_t)mb * 1048576; }
        const size_t C = std::max(streams, cols);
        cmax = (int)C;                                   // columns a launch can have: streams, or a prompt chunk's columns
        gdn_half = envi("V2_GDN_HALF", gdn_half) != 0;   // before the state is allocated: half precision takes half the bytes
        plan_drop(dir);                                  // before the weights are read: what the quantized file replaces
        base.load(dir, ctx);
        if (ACT_DYN) CK(cudaFuncSetAttribute((const void *)k_prep_act, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)ACT_DYN));
        CK(cudaFuncSetAttribute((const void *)k_mmtall<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));   // up to 23 slices
        CK(cudaFuncSetAttribute((const void *)k_mmtall<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));   // up to 11 slices
        Engine &e = base;
        h = e.zalloc<float>(C * H); h2 = e.zalloc<float>(C * H); r = e.zalloc<float>(C * H);
        proj = e.zalloc<float>(C * N_IN); mix = e.zalloc<float>(C * H); gu = e.zalloc<float>(C * N_GU);
        ybuf = e.zalloc<float>(C * H); szbuf = e.zalloc<float>(C * H); logits = e.zalloc<float>((size_t)B * V); samp = e.zalloc<Samp>(B);
        stop = e.zalloc<Top>((size_t)B * SNS); shm = e.zalloc<unsigned long long>((size_t)B * 2 * SBINS); shc = e.zalloc<int>((size_t)B * 2 * SBINS);
        ssum = e.zalloc<unsigned long long>((size_t)B * SNS); stot = e.zalloc<unsigned long long>((size_t)B * SNS); scut = e.zalloc<int>((size_t)B * 4);
        pf = e.zalloc<PfTab>(1); ptok = e.zalloc<int>(C); mptok = e.zalloc<int>(C); st2 = e.zalloc<int>(C * 256); cpick = e.zalloc<int>(C);
        gs = e.zalloc<float>(C * (INTER / 64)); xb = e.zalloc<uint16_t>(C * INTER);
        tok = e.zalloc<int>(B); out = e.zalloc<int>((size_t)B * ctx); margin = e.zalloc<float>((size_t)B * ctx); st = e.zalloc<int>((size_t)B * 256);
        gpre = e.zalloc<float>(C * LH * PRE);
        // The attention's partial sums: a row for each stream, and for a prompt chunk's columns a few groups at a time, not all of them (16K tokens of cache: 1 MB a column).
        pa_grp = std::max(1, std::min((int)(C + PAC - 1) / PAC + PFS, (int)(((size_t)envi("V2_PA_MB", 256) << 20) / ((size_t)PAC * QH * (ctx / CH) * HD * 4))));
        const size_t Cp = std::max((size_t)streams, cols ? (size_t)pa_grp * PAC : 0);
        mpart = e.zalloc<float>(Cp * QH * (ctx / CH)); lpart = e.zalloc<float>(Cp * QH * (ctx / CH)); opart = e.zalloc<float>(Cp * QH * (ctx / CH) * HD);
        if (cols) { qturn = e.zalloc<float>(C * QH * HD); pgrp = e.zalloc<PfGrp>(C / PAC + 1 + PFS); CK(cudaFuncSetAttribute((const void *)k_attn_pf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)PA_DYN)); }
        // v1's loader has already allocated one stream's worth of state for every layer, and the buffers below
        // replace all of it. Whatever it allocated is freed first: 56 MB for the 2B and 147 MB at the default 1,024
        // context for the 9B, and eight times the attention part of that at 8,192 - memory that no kernel in this
        // engine ever reads. Same class of waste as the 4-bit copy the loader used to upload (f33baf3), found by
        // reading every allocation after that one turned up by accident.
        for (int i = 0; i < LAYERS; ++i) {
            Layer &l = e.L[i];
            for (void *d : {(void *)l.Kc, (void *)l.Vc, (void *)l.K16, (void *)l.V16, (void *)l.S, (void *)l.saved})
                if (d) CK(cudaFree(d));
            l.Kc = l.Vc = l.S = l.saved = nullptr; l.K16 = l.V16 = nullptr;
        }
        for (int i = 0; i < LAYERS; ++i) {
            Layer &l = e.L[i];
            if (l.delta) { l.saved = e.zalloc<float>((size_t)B * 4 * CONV); l.S = e.zalloc<float>((size_t)B * LH * LD * LD / (gdn_half ? 2 : 1));
                           gKh[i] = e.zalloc<float>((size_t)B * LH * GR * LD); gDh[i] = e.zalloc<float>((size_t)B * LH * LD * GR); gMeta[i] = e.zalloc<float>((size_t)B * MP * LH * (GR + 2)); }
            else { l.K16 = e.zalloc<uint16_t>((size_t)B * KVH * ctx * HD); l.V16 = e.zalloc<uint16_t>((size_t)B * KVH * ctx * HD); }
        }
    }
    // k_mmq for ngq groups of 8 * nq streams; (RW, SL) is the layout of the bf16 kernels, reshaped so that the slices
    // are whole tiles of 512 columns.
    // top: the greedy-pick form; y is then Top [streams][sets] and the number of sets is returned.
    int qgo(const QT &Q, const signed char *x8, const float *xt, float *y, int N, int K, int nq, int ngq, int RW, int SL, int ystride, int rnd, int top = 0, int ng = 1,
            const int *glist = nullptr, int ngl = 0) {
        const int nr = !top && !glist && nq >= 4 && nq * ngq * 8 >= qnr_min ? qnr : 1;
        const int qth = nr > 1 ? std::min(qthreads, 256) : qthreads;   // two sets per warp need more registers: half the warps per block
        const int KT = K / 512, SLq = SL < KT ? SL : KT, RWq = std::max(1, std::min(RW * SL / SLq, qth / 32 / SLq));
        // With a list the grid covers the list instead of the matrix: the sets are the ones it names.
        const int gq = (glist ? ngl / (RWq * nr) : (N + RWq * nr * 16 - 1) / (RWq * nr * 16)) * ngq;
        const size_t smq = (size_t)RWq * SLq * 32 * 4 * nq * nr * 4;
        const int nset = glist ? ngl : gq / ngq * RWq * nr;
        if (top) ystride = nset;
#define QARGS <<<gq, RWq * SLq * 32, smq, base.s>>>(Q.T, x8, xt, Q.srow, y, N, K, ngq, RWq, SLq, ystride, rnd, Pre1{}, 0, 0, 1, 2, glist)
#define QGO(C, O) if (top) k_mmq<C, O, 1> QARGS; else k_mmq<C, O, 0> QARGS
#define QGOR(C, O) if (nr == 2) k_mmq<C, O, 0, 2> QARGS; else if (nr == 4) k_mmq<C, O, 0, 4> QARGS; else QGO(C, O)
#define QGOC(C) if (nq == 1) QGO(C, 1); else if (nq == 2) QGO(C, 2); else if (nq == 4) { QGOR(C, 4); } else { QGOR(C, 8); }
#define GARGS <<<gq, RWq * SLq * 32, smq, base.s>>>(Q.T, x8, xt, Q.srow, y, N, K, ngq, RWq, SLq, ystride, rnd, Pre1{}, 0, 0, ng, 2 * ng)
        if (ng > 1 && nq <= 2 && nr == 1 && !top && SLq % ng == 0) {
#define GGO(C) if (nq == 1) k_mmq<C, 1, 0, 1, 0, 1> GARGS; else k_mmq<C, 2, 0, 1, 0, 1> GARGS
            if (Q.code == 2) { GGO(2); } else if (Q.code == 3) { GGO(3); } else { GGO(4); }
#undef GGO
        }
        else if (Q.code == 2) { QGOC(2) } else if (Q.code == 3) { QGOC(3) } else { QGOC(4) }
#undef GARGS
#undef QGOC
#undef QGOR
#undef QGO
#undef QARGS
        return nset;
    }
    // The product with its input stage inside block 0 (V2_BAR). Returns false where the shape does not fit, and the
    // caller then runs the stage and the product as two kernels, as before.
    bool mm_bar(const QMat &m, int K, int N, float *y, int ystride, int rnd, const int *lo, Pre1 p, int slot) {
        if (bar_on != 1 || !qmode || !qt.count(m.name) || Ba > 8) return false;
        const QT &Q = qt.at(m.name);
        const int NO = no[(int)(lo - lay[0]) / 2], nq = B % (8 * NO) ? 1 : NO, ngq = B / (8 * nq);
        if (nq != 1 || ngq != 1) return false;                           // one octet of streams: the decode step
        const int KT = K / 512, SLq = lo[1] < KT ? lo[1] : KT, RWq = std::max(1, std::min(lo[0] * lo[1] / SLq, qthreads / 32 / SLq));
        const int th = RWq * SLq * 32, gq = (N + RWq * 16 - 1) / (RWq * 16);
        const int E = K / th;
        if ((E != 8 && E != 16) || th * E != K || gq > sms || slot >= 64) return false;   // 8 or 16 values a thread, every block resident
        const size_t smq = std::max((size_t)RWq * SLq * 32 * 4 * nq * 4, (size_t)K * 4 + 256);
        p.qs = Q.sign;
#define BARGS <<<gq, th, smq, base.s>>>(Q.T, (const signed char *)xb, gs, Q.srow, y, N, K, ngq, RWq, SLq, ystride, rnd, p, slot, Ba)
        if (E == 8) { if (Q.code == 2) k_mmq<2, 1, 0, 1, 8> BARGS; else if (Q.code == 3) k_mmq<3, 1, 0, 1, 8> BARGS; else k_mmq<4, 1, 0, 1, 8> BARGS; }
        else { if (Q.code == 2) k_mmq<2, 1, 0, 1, 4> BARGS; else if (Q.code == 3) k_mmq<3, 1, 0, 1, 4> BARGS; else k_mmq<4, 1, 0, 1, 4> BARGS; }
#undef BARGS
        return true;
    }
    // V2_STATE_HASH=1: a hash of column 0's slice of every state buffer, per layer. Column 0 carries the real
    // sequence, and in a pass of several columns every column reads and writes that same slice, so comparing this
    // against plain decoding of the same tokens says whether a rejected column left anything behind - and in which
    // buffer, which is what no amount of reasoning about the kernels settles.
    void state_hash(const char *label) {
        std::vector<float> buf; unsigned long long all = 1469598103934665603ull, per[5];
        for (int b = 0; b < 5; ++b) per[b] = 1469598103934665603ull;
        printf("STATE %s:", label);
        for (int i = 0; i < LAYERS; ++i) {
            const Layer &l = base.L[i]; if (!l.delta) continue;
            unsigned long long h = 1469598103934665603ull;
            const std::pair<const float *, size_t> parts[] = {
                {l.saved, (size_t)4 * CONV}, {l.S, (size_t)LH * LD * LD / (gdn_half ? 2 : 1)},
                {gKh[i], (size_t)LH * GR * LD}, {gDh[i], (size_t)LH * LD * GR}, {gMeta[i], (size_t)MP * LH * (GR + 2)}};
            for (int b = 0; b < 5; ++b) {
                const auto &q = parts[b];
                buf.resize(q.second);
                CK(cudaMemcpy(buf.data(), q.first, q.second * 4, cudaMemcpyDeviceToHost));
                unsigned long long hb = 1469598103934665603ull;
                for (float v : buf) { unsigned u; memcpy(&u, &v, 4); hb = (hb ^ u) * 1099511628211ull; }
                per[b] = (per[b] ^ hb) * 1099511628211ull;
                h = (h ^ hb) * 1099511628211ull;
            }
            all = (all ^ h) * 1099511628211ull;
            if (i < 4 && label[0]) printf(" L%d %08llX", i, h >> 32);
            if (!label[0]) break;                            // the per-pass line: layer 0 alone
        }
        static const char *names[5] = {"window", "rows", "keys", "deltas", "meta"};
        if (!label[0]) {
            for (int b = 0; b < 5; ++b) printf("%s %08llX  ", names[b], per[b] >> 32);
            printf("\n");
            return;
        }
        printf(" ... all %016llX\n", all);
        printf("STATE %s, over every layer:", label);
        for (int b = 0; b < 5; ++b) printf(" the %s %08llX;", names[b], per[b] >> 32);
        printf("\n");
    }
    // The meta a step at pos will read: the decay, the count of pending terms, and their coefficients. Layer 0,
    // head 0. Whether the count tracks the position is the assumption every rule about which positions may carry a
    // draft rests on, and this is how it gets checked rather than assumed.
    void meta_dump(int pos) {
        for (int i = 0; i < LAYERS; ++i) {
            const Layer &l = base.L[i]; if (!l.delta) continue;
            float m[GR + 2];
            CK(cudaMemcpy(m, gMeta[i] + (size_t)(pos % MP) * LH * (GR + 2), (GR + 2) * 4, cudaMemcpyDeviceToHost));
            printf("     META for %d (slot %d): G %.6f n %.0f c", pos, pos % MP, m[0], m[1]);
            for (int j = 0; j < GR; ++j) printf(" %.4f", m[2 + j]);
            // and the pending key of every ring slot, hashed: a slot whose term a rejected column wrote shows up
            // here as the only one that differs between a two-column and a three-column run.
            std::vector<float> k((size_t)GR * LD);
            CK(cudaMemcpy(k.data(), gKh[i], (size_t)GR * LD * 4, cudaMemcpyDeviceToHost));
            printf(" | keys");
            for (int j = 0; j < GR; ++j) {
                unsigned long long h = 1469598103934665603ull;
                for (int d = 0; d < LD; ++d) { unsigned u; memcpy(&u, &k[(size_t)j * LD + d], 4); h = (h ^ u) * 1099511628211ull; }
                printf(" %04llX", h >> 48);
            }
            printf("\n");
            break;
        }
    }
    // Which matrices the quantized file replaces, read from its index before any weight is uploaded. Every kernel in
    // this mode reads the trellis copy, so the 4-bit one is dead weight on the card: 73 % of weights.bin for the 2B
    // and 89 % for the 9B, which is the difference between a 9B that fits an 8 GB card and one that does not. It
    // stays on disk, not merely unfreed - the slab is one allocation and the norms and the embedding live in it.
    // Not when V2_TILE builds the tile copy (that one is made from the 4-bit matrices) or V2_QRAND invents weights.
    void plan_drop(const char *dir) {
        const char *tag = getenv("V2_Q");
        if (!tag || !*tag || getenv("V2_QRAND") || getenv("V2_TILE")) return;
        FILE *f = fopen((std::string(dir) + "/q-" + tag + ".txt").c_str(), "r");
        if (!f) return;                                  // missing: setup_q says so later, with the right message
        char name[128]; unsigned long long o, sz;
        while (fscanf(f, "%127s %llu %llu", name, &o, &sz) == 3) {
            const std::string n(name); const size_t dot = n.rfind('.');
            if (dot != std::string::npos) base.drop.insert(n.substr(0, dot));
        }
        fclose(f);
    }
    void setup_q(const char *dir) {                         // V2_Q: trellis-coded weights, the tag of engine/pack_q.py (q-<tag>.bin)
        const char *tag = getenv("V2_Q");
        if (!tag) return;
        qmode = 1;
        if (getenv("V2_QRAND")) { qmode = !strcmp(tag, "t4") ? 4 : !strcmp(tag, "t3p5") ? 3 : 2; make_all_qrand(); }   // random tiles, timing only
        else load_q(dir, tag);
        qthreads = envi("V2_QT", qthreads);
        if (getenv("V2_QR")) { sscanf(getenv("V2_QR"), "%d,%d", &qnr, &qnr_min); if (qnr != 1 && qnr != 2 && qnr != 4) qnr = 1; }
        qfuse = !getenv("V2_NOFUSE");
        bar_on = envi("V2_BAR", bar_on);
        act_th = envi("V2_ACT_TH", act_th);
        { const int th = envi("V2_NORM_TH", 0); if (th) norm_e4 = th > 0 && H % th == 0 ? H / th : 4; }
        if (bar_on) {
            const size_t need = (size_t)INTER * 4 + 256;
#define BATTR(C) CK(cudaFuncSetAttribute((const void *)k_mmq<C, 1, 0, 1, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)need)); \
                 CK(cudaFuncSetAttribute((const void *)k_mmq<C, 1, 0, 1, 8>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)need))
            BATTR(2); BATTR(3); BATTR(4);
#undef BATTR
        }
        qfuse1 = envi("V2_FUSE1", qfuse1);
        qdp = envi("V2_DP", qdp);
        if (H > 2048) { pf1_blocks = 96; if (!getenv("V2_PF1_MAXB")) pf1_maxb = 16; }   // 9B: larger matrices, and no gain from 32 streams (bench/results/v2-conveyor.txt)
        // The conveyor takes multiprocessors from the stages that run beside it, so its width belongs to the card.
        // A curve on a 36-multiprocessor card: the pull falls as 1/blocks and flattens past 64, the products get
        // faster with it (1,222 us off, 757 at 36, 567 at 170), and the latency-bound stages pay for it - the norm
        // goes 143 us off to 213 at 36 and 437 at 170. The step is least at 36 to 40, about one block a
        // multiprocessor, and -3 % against the 48 that was the default. Past 64 the summed kernel time still falls
        // while the step rises, which is the main stream waiting to be scheduled.
        if (pf1_blocks > sms) pf1_blocks = sms;
        // And so does the batch size it stops at. More streams mean more arithmetic for every byte read, so the
        // multiprocessors the conveyor holds grow dearer than the prefetch it buys - and on a small card that
        // crossing comes sooner. Measured on 36 multiprocessors: at 8 streams the conveyor still wins (2,869 us
        // against 3,085 off), at 16 it loses 3.8 %, at 24 twelve and at 32 nearly fourteen, and no block count
        // between 8 and 64 rescues it. This card's 32 was measured here; the cut-off scales with the card from it.
        if (!getenv("V2_PF1_MAXB")) { const int m = pf1_maxb * sms / 170; pf1_maxb = m < 8 ? 8 : m / 8 * 8; }
        if (!chead_maxb) {                                   // 576 / multiprocessors to the nearest power of two: 4 here, 16 on a 36-multiprocessor card
            const double want = 576.0 / std::max(1, sms);
            int m = 1; while (m * 2 <= 1024 && m * 2 / want < want / m) m *= 2;
            chead_maxb = m;
        }
        // The conveyor pulls the next matrix into L2 while the step computes with this one. That only helps if L2
        // can still hold it when the product arrives. A second card measured the other side of this: 36
        // multiprocessors, 32 MB of L2, and the 9B's gate+up at 42 MB - the pull is evicted before the product reads
        // it, so the two only compete for DRAM, and the conveyor costs the 9B 40 % at one stream there (16,449 us
        // against 9,885, and no block count between 8 and 64 rescues it). On this card, 96 MB of L2 against the same
        // 42 MB, it wins: 6,329 us against 7,853 off, four interleaved rounds each. The 2B's largest is 10.6 MB and
        // fits both, which is why this never showed up on the 2B. So the default follows the arithmetic rather than
        // the model: off when what it pulls cannot be held.
        if (qmode && l2 && !getenv("V2_PF1")) {
            size_t big = 0;
            for (int w = 0; w < 4; ++w) {
                const Layer &l0 = base.L[0];
                const QMat &m = w == 0 ? l0.in : w == 1 ? l0.out : w == 2 ? l0.gu : l0.down;
                if (!m.name || !*m.name || !qt.count(m.name)) continue;
                const size_t N = w == 0 ? (l0.delta ? N_IN : N_QKV) : w == 2 ? N_GU : H, K = w == 3 ? INTER : H;
                const QT &Q = qt.at(m.name);
                const size_t bytes = (N + 15) / 16 * (K / 512) * (Q.code == 2 ? 6 : Q.code == 3 ? 7 : 8) * 512;
                if (bytes > big) big = bytes;
            }
            if (big > l2) {
                pf1 = -1;
                fprintf(stderr, "[pf1] the largest matrix is %.1f MB and L2 is %.0f MB: the conveyor is off "
                                "(V2_PF1=1 forces it on)\n", big / 1048576.0, l2 / 1048576.0);
            }
        }
        if (getenv("V2_PF1")) sscanf(getenv("V2_PF1"), "%d,%d,%d,%d", &pf1, &pf1_blocks, &pf1_threads, &pf1_u);
        // V2_PF1_PRIO=1 puts the conveyor's stream at the lowest priority the card offers, which is the obvious way
        // to make it yield multiprocessors to the latency-bound stages - and it is twice as slow: 1,864 us a step
        // against 929 at one stream. The step joins the conveyor once at its end, so the conveyor is on the critical
        // path, and anything that makes it patient makes the step wait. What the conveyor curve asks for cannot be
        // had by deprioritising it; it would need a conveyor allowed to lag into the next step, which a captured
        // graph has no way to express. Off by default, kept as a knob because it is the first thing anyone will try.
        {
            int lo = 0, hi = 0; CK(cudaDeviceGetStreamPriorityRange(&lo, &hi));   // hi is the greediest, lo the most patient
            if (envi("V2_PF1_PRIO", 0) != 0 && lo != hi) CK(cudaStreamCreateWithPriority(&s2, cudaStreamNonBlocking, lo));
            else CK(cudaStreamCreate(&s2));
        }
        CK(cudaMalloc(&pfsink, 32 * sizeof(unsigned))); CK(cudaMalloc(&ppick, 8 * sizeof(int)));
        lay_env = getenv("V2_LAYOUT") != nullptr;
        if (B >= 64 && B % 32 == 0) {                       // many streams: one decode feeds 32 of them (bench/results/v2-q-layouts-*.txt)
            const int q2[6][2] = {{2, 2}, {4, 4}, {1, 4}, {2, 2}, {2, 6}, {4, 1}}, q9[6][2] = {{2, 2}, {8, 2}, {4, 4}, {4, 1}, {4, 4}, {16, 1}},
                      q9m[6][2] = {{4, 1}, {8, 2}, {4, 2}, {4, 1}, {8, 2}, {16, 1}};
            if (!getenv("V2_NO")) for (int &v : no) v = 4;
            if (!getenv("V2_LAYOUT")) memcpy(lay, H > 2048 ? (B >= 128 ? q9m : q9) : q2, sizeof lay);
        }
        CK(cudaMalloc(&tops, (size_t)B * (V / 16 + 64) * sizeof(Top)));
        // Two bits a weight is the default where the files are packed. On a quiet card, at one stream, it takes
        // 2,179 us a step against the exact head's 2,441 - a tenth off the whole step - and the saving tracks the
        // bytes almost exactly, 2.8 us a megabyte against the 2.4 the card's measured bandwidth gives. It is not an
        // approximation at one column: over 5,000 decisions here and 8,000 tokens from four prompts on the other
        // card, at one stream and at eight, it picked what the exact head picked every time. One bit (V2_CHEAD=2)
        // is faster still, 2,042 us, and differs on 0.05 % of picks at one column, giving up 0.67 logits when it
        // does - a knob, not a default. V2_CHEAD=0 turns it off.
        const int chead_bits_want = chead_want >= 0 ? chead_want : (envi("V2_CHEAD", 4));
        if (chead_bits_want && V % 16 == 0 && H % 64 == 0 && load_chead(dir, chead_bits_want)) {
            // Sets of 16 rows recomputed exactly, per column (V2_CHEAD_K) and in all (V2_CHEAD_NG). The rank of
            // the set holding the exact best row stays under 64 in every decision measured, with one bit a weight or
            // two, so 64 a column covers it; 64 sets are 918 KB against the exact head's 222 MB.
            chead_k = envi("V2_CHEAD_K", chead_k);
            chead_ng = envi("V2_CHEAD_NG", ((chead_k + 1)) * Ba + 7) / 8 * 8;
            CK(cudaMalloc(&ctop, (size_t)B * (V / 16) * sizeof(Top)));
            CK(cudaMalloc(&glist, (size_t)chead_ng * 4)); CK(cudaMalloc(&gcnt, 4));
            if (getenv("V2_CHEAD_CHECK")) {
                chead_check = 1;
                CK(cudaMalloc(&tok2, (size_t)B * 8)); CK(cudaMalloc(&ccnt, 4 * 18)); CK(cudaMemset(ccnt, 0, 4 * 18));
                CK(cudaMalloc(&cval, (size_t)B * 8)); CK(cudaMalloc(&cgap, 12)); CK(cudaMemset(cgap, 0, 12));
            }
        }
#define QATTR(C, O) CK(cudaFuncSetAttribute((const void *)k_mmq<C, O, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024)); CK(cudaFuncSetAttribute((const void *)k_mmq<C, O, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
        QATTR(2, 4) QATTR(2, 8) QATTR(3, 4) QATTR(3, 8) QATTR(4, 4) QATTR(4, 8)
#undef QATTR
#define QATTR(C, O) CK(cudaFuncSetAttribute((const void *)k_mmq<C, O, 0, 2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024)); CK(cudaFuncSetAttribute((const void *)k_mmq<C, O, 0, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
        QATTR(2, 4) QATTR(2, 8) QATTR(3, 4) QATTR(3, 8) QATTR(4, 4) QATTR(4, 8)
#undef QATTR
#define QATTR(C, E) CK(cudaFuncSetAttribute((const void *)k_mmq1<C, 4, E, 0>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024)); CK(cudaFuncSetAttribute((const void *)k_mmq1<C, 4, E, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 96 * 1024));
        QATTR(2, 8) QATTR(2, 16) QATTR(3, 8) QATTR(3, 16) QATTR(4, 8) QATTR(4, 16)
#undef QATTR

        // Everything is allocated by here, so the card can be asked what is left. On Windows this is not a
        // formality: WDDM lets a process allocate past what the card holds and pages the overflow to system memory
        // instead of failing, so a configuration that does not fit does not stop - it runs 4 to 60 times slower with
        // nothing in the output to say why. A second card measured the line (round 11, results/rtx-5060-ti): on an
        // 8,151 MiB card, 1,024 tokens x 32 streams at 6,981 MiB fits and 2,048 x 32 at 7,713 spills, with the last
        // fitting case at 7,293. What tells them apart is how much of this process Windows has put in system memory,
        // which is settled by the time setup ends (round 14) and which engine/wddm.h reads: 74 MiB when everything is
        // on the card, 700 or more in every case that ran 10 times slower.
        // So: when CUDA says less than V2_FREE_MB is free (default 512, 0 = no check), that reading decides, and this
        // warns past V2_SPILL_MB (default 256). CUDA reaches 0 well before anything spills, and the reading costs
        // 0.2 s, so it is not taken otherwise. Without the reading (another system, or V2_SPILL_MB=0) low free memory
        // warns by itself. V2_STRICT_MEM=1 stops instead of warning.
        {
            size_t fr = 0, tot = 0;
            if (cudaMemGetInfo(&fr, &tot) == cudaSuccess) {
                // What this configuration holds, measured as the card's free memory before this process allocated
                // anything minus what is free now. Taken this way rather than from nvidia-smi's total because that
                // number counts every process: measuring against a fixed idle reading gave 2.44 GB and 3.98 GB for
                // the same configuration an hour apart, the difference being a model pack that had the card in
                // between. A difference of two readings of our own taken around our own allocations cannot drift
                // that way. V2_MEM=0 silences the line.
                if (free_at_start > fr && envi("V2_MEM", 1))
                    fprintf(stderr, "[memory] %.2f GB on the card: %d tokens of context x %d streams\n",
                            (free_at_start - fr) / 1073741824.0, base.ctx, B);
                const size_t margin = (size_t)envi("V2_FREE_MB", 512) * 1048576, spill = (size_t)envi("V2_SPILL_MB", 256) * 1048576;
                const bool low = margin && fr < margin, stop = envi("V2_STRICT_MEM", 0) && !envi("V2_ALLOW_PAGING", 0);
                cudaDeviceProp pr; int dev = 0; size_t card = 0, sys = 0;
                const bool known = low && spill && cudaGetDevice(&dev) == cudaSuccess && cudaGetDeviceProperties(&pr, dev) == cudaSuccess &&
                                   gpu_process_memory(pr.luid, &card, &sys);
                if (known && sys > spill) {
                    fprintf(stderr,
                            "[memory] this does not fit on the card: %.2f GB is on it and %.2f GB is in system memory.\n"
                            "         Every step will be many times slower. Reduce the context or the streams (this build: %d "
                            "tokens x %d streams),\n"
                            "         or close other programs that use the card. V2_STRICT_MEM=1 stops here instead.\n",
                            card / 1073741824.0, sys / 1073741824.0, base.ctx, B);
                    if (stop) {
                        fprintf(stderr, "[memory] stopping rather than running slowly.\n");
                        exit(3);
                    }
                }
                if (low && !known) {
                    fprintf(stderr,
                            "[memory] %.2f GB of %.2f GB on the card is in use and %.0f MB is free, under the %.0f MB "
                            "this check wants.\n"
                            "         The driver may page the overflow to system memory instead of failing, which "
                            "costs 4 to 60 times the step time\n"
                            "         with no error. If steps are slow, reduce the context or the streams (this build: "
                            "%d tokens x %d streams).\n"
                            "         V2_STRICT_MEM=1 stops here instead; V2_FREE_MB moves the margin.\n",
                            (tot - fr) / 1073741824.0, tot / 1073741824.0, fr / 1048576.0, margin / 1048576.0,
                            base.ctx, B);
                    // A warning by default: on an 8 GB card the driver reports 0 MB free both for configurations
                    // that spill and for four that run at full speed (8,192 x 8, 4,096 x 16, 2,048 x 24, 1,024 x 32),
                    // so no margin separates them and stopping would refuse working ones.
                    if (stop) {
                        fprintf(stderr, "[memory] stopping rather than running slowly without saying so.\n");
                        exit(3);
                    }
                }
            }
        }
    }
    // Layouts and stream octets per decode for b streams, the defaults main() picks (engine/serve.cu changes the
    // number of streams between steps; the buffers are allocated for the largest count).
    void configure(int b) {
        static const int dflt[6][2] = {{4, 8}, {4, 8}, {2, 8}, {4, 4}, {2, 16}, {8, 2}}, big[6][2] = {{8, 4}, {8, 4}, {4, 4}, {8, 4}, {2, 16}, {16, 2}},
                         few9[6][2] = {{2, 8}, {2, 8}, {2, 8}, {2, 8}, {2, 16}, {8, 2}},
                         q2[6][2] = {{2, 2}, {4, 4}, {1, 4}, {2, 2}, {2, 6}, {4, 1}}, q9[6][2] = {{2, 2}, {8, 2}, {4, 4}, {4, 1}, {4, 4}, {16, 1}},
                         q9m[6][2] = {{4, 1}, {8, 2}, {4, 2}, {4, 1}, {8, 2}, {16, 1}};   // 9B from 128 streams: four or more groups share an SM's cache
        B = Ba = b;
        const bool qmany = qmode && B >= 64 && B % 32 == 0;
        if (!lay_env) memcpy(lay, qmany ? (H > 2048 ? (B >= 128 ? q9m : q9) : q2) : B >= 64 || (H > 2048 && B >= 16) ? big : H > 2048 ? few9 : dflt, sizeof lay);
        for (int &v : no) v = qmany ? 4 : B % 16 ? 1 : 2;
    }
    // One scale a rotation group for the activation (V2_BAR=4): the stage and the product must agree, so qgo's own
    // conditions for the group form are asked here, in one place, by both.
    bool dn_groups(const int *lo) const {
        if (bar_on < 4 || !qmode || ACT_GR < 2) return false;
        const int NO = no[(int)(lo - lay[0]) / 2], nq = B % (8 * NO) ? 1 : NO, KT = INTER / 512;
        const int nr = nq >= 4 && nq * (B / (8 * nq)) * 8 >= qnr_min ? qnr : 1;
        return nq <= 2 && nr == 1 && (lo[1] < KT ? lo[1] : KT) % ACT_GR == 0;
    }
    void mm(const QMat &m, int K, int N, float *y, int ystride, int rnd, const int *lo, int agr = 1) {   // agr: scales in the input, one a rotation group
        if (skip & (N == V ? 16 : 2)) return;
        const int RW = lo[0], SL = lo[1], nsg = B / 16, grid = (N + RW * 16 - 1) / (RW * 16) * nsg;
        {
            const int NO = no[(int)(lo - lay[0]) / 2], ng = B / (8 * NO), gr = (N + RW * 16 - 1) / (RW * 16) * ng;
            const size_t sm = (size_t)RW * SL * 32 * 4 * NO * 4;
            if (qmode && dump) {                             // V2_DUMP: the int8 input of stream 0 as the product reads it
                CK(cudaStreamSynchronize(base.s));
                dump_host.resize(K + 8);
                CK(cudaMemcpy(dump_host.data(), gs, 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(dump_host.data() + 8, xb, K, cudaMemcpyDeviceToHost));
                fwrite(dump_host.data() + 4, 1, 4, dump); fwrite(dump_host.data() + 8, 1, K, dump);
            }
            if (qmode && B >= wide_min && agr == 1 && qt.count(m.name)) {   // a tile of weights unpacked once for 64 columns (pf_dense.cuh)
                const QT &Q = qt.at(m.name); const int g8 = ((N / 16 + 7) / 8) * ((B + 63) / 64);
#define WGO(C) k_mmw<C, 8, 8><<<g8, 256, 8 * 4096, base.s>>>(Q.T, (const signed char *)xb, gs, Q.srow, y, N, K, B, ystride, rnd)
                if (Q.code == 2) WGO(2); else if (Q.code == 3) WGO(3); else WGO(4);
#undef WGO
                return;
            }
            if (qmode && qt.count(m.name)) { const int nq = B % (8 * NO) ? 1 : NO; qgo(qt.at(m.name), (const signed char *)xb, gs, y, N, K, nq, B / (8 * nq), RW, SL, ystride, rnd, 0, agr); return; }
            const unsigned char *T = tiles.at(m.name);
            if (tall[(int)(lo - lay[0]) / 2] && NO <= 2) {
                const int gt = (N + 127) / 128 * ng; const size_t st_ = (size_t)SL * 32 * 32 * NO * 4;
                if (NO == 1) k_mmtall<1><<<gt, SL * 32, st_, base.s>>>(T, xb, gs, y, N, K, ng, SL, ystride, rnd);
                else k_mmtall<2><<<gt, SL * 32, st_, base.s>>>(T, xb, gs, y, N, K, ng, SL, ystride, rnd);
                return;
            }
            if (NO == 1) k_mmtn<1><<<gr, RW * SL * 32, sm, base.s>>>(T, xb, gs, y, N, K, ng, RW, SL, ystride, rnd);
            else if (NO == 2) {
                const int fl = rnd | (N == V ? (mmflags & 8) >> 2 | (mmflags & 4) : mmflags & 6), X = mmflags & 48;
                if (X == 0) k_mmt<0><<<grid, RW * SL * 32, sm, base.s>>>(T, xb, gs, y, N, K, nsg, RW, SL, ystride, fl);
                else if (X == 16) k_mmt<16><<<grid, RW * SL * 32, sm, base.s>>>(T, xb, gs, y, N, K, nsg, RW, SL, ystride, fl);
                else if (X == 32) k_mmt<32><<<grid, RW * SL * 32, sm, base.s>>>(T, xb, gs, y, N, K, nsg, RW, SL, ystride, fl);
                else k_mmt<48><<<grid, RW * SL * 32, sm, base.s>>>(T, xb, gs, y, N, K, nsg, RW, SL, ystride, fl);
            }
            else if (NO == 4) k_mmtn<4><<<gr, RW * SL * 32, sm, base.s>>>(T, xb, gs, y, N, K, ng, RW, SL, ystride, rnd);
            else k_mmtn<8><<<gr, RW * SL * 32, sm, base.s>>>(T, xb, gs, y, N, K, ng, RW, SL, ystride, rnd);
        }
    }
    // One active stream with the own format: product m with its input stage (pre, see k_mmq1) inside every block.
    // Returns false where that form does not apply; the caller then runs the stage and the product as two kernels.
    bool mm1(const QMat &m, int pre, Pre1 p, int N, float *y, const int *lo) {
        if (!qmode || !(qfuse1 >> (pre - 1) & 1) || Ba != 1 || dump || skip) return false;
        const QT &Q = qt.at(m.name);
        const int K = pre == 4 ? INTER : H, KT = K / 512, SL = lo[1] < KT ? lo[1] : KT;
        const int RW = std::max(1, std::min(lo[0] * lo[1] / SL, qthreads / 32 / SL)), th = RW * SL * 32, E = K / th;
        if (th * E != K || (pre == 4 ? E != 8 && E != 16 : E != 4) || (pre == 3 && th != LH * 32)) return false;
        p.qs = Q.sign;
        const int grid = (N + RW * 16 - 1) / (RW * 16); const size_t sm = (size_t)K * 5 + 16 + (size_t)th * 2;
#define Q1(C, P, EE) if (qdp) k_mmq1<C, P, EE, 1><<<grid, th, sm, base.s>>>(Q.T, p, Q.srow, y, N, RW, SL, 1); else k_mmq1<C, P, EE, 0><<<grid, th, sm, base.s>>>(Q.T, p, Q.srow, y, N, RW, SL, 1)
#define Q1C(C) if (pre == 1) { Q1(C, 1, 4); } else if (pre == 2) { Q1(C, 2, 4); } else if (pre == 3) { Q1(C, 3, 4); } else if (E == 8) { Q1(C, 4, 8); } else { Q1(C, 4, 16); }
        if (Q.code == 2) { Q1C(2) } else if (Q.code == 3) { Q1C(3) } else { Q1C(4) }
#undef Q1C
#undef Q1
        return true;
    }
    // The draft head from <dir>/mtp.bin (tools/pack_mtp.py). After the buffers are allocated.
    bool load_mtp(const char *dir) {
        const std::string mn = std::string(dir) + "/mtp.txt", wn = std::string(dir) + "/mtp.bin";
        FILE *f = fopen(mn.c_str(), "r"); if (!f) return false;
        std::map<std::string, size_t> off; char name[128]; unsigned long long o, sz; size_t total = 0;
        while (fscanf(f, "%127s %llu %llu", name, &o, &sz) == 3) { off[name] = o; total = o + sz; }
        fclose(f);
        std::vector<char> host(total);
        f = fopen(wn.c_str(), "rb"); if (!f || fread(host.data(), 1, total, f) != total) { fprintf(stderr, "cannot read %s\n", wn.c_str()); exit(1); }
        fclose(f);
        CK(cudaMalloc(&mtp_base, total)); CK(cudaMemcpy(mtp_base, host.data(), total, cudaMemcpyHostToDevice));
        auto q = [&](const char *n) { const std::string a = n; return QMat{(const uint32_t *)(mtp_base + off.at(a + ".W")), (const uint16_t *)(mtp_base + off.at(a + ".S")), (const uint16_t *)(mtp_base + off.at(a + ".B")), n}; };
        auto p = [&](const char *n) { return (const float *)(mtp_base + off.at(n)); };
        Engine &e = base;
        M = Layer{}; M.delta = false;
        mfc = q("M.fc"); M.in = q("M.qkv"); M.out = q("M.o"); M.gu = q("M.gu"); M.down = q("M.down");
        M.in_norm = p("M.in_norm"); M.post_norm = p("M.post_norm"); M.q_norm = p("M.q_norm"); M.k_norm = p("M.k_norm");
        m_ne = p("M.ne"); m_nh = p("M.nh"); m_norm = p("M.norm");
        make_tiles(mfc, H, 2 * H); make_tiles(M.in, N_QKV, H); make_tiles(M.out, H, H); make_tiles(M.gu, N_GU, H); make_tiles(M.down, H, INTER);
        const size_t C = B, W = std::max(cmax, B);        // the cache is per slot; the rest is per column of the widest launch
        M.K16 = e.zalloc<uint16_t>(C * KVH * e.ctx * HD); M.V16 = e.zalloc<uint16_t>(C * KVH * e.ctx * HD);
        mh = e.zalloc<float>(W * H); mh2 = e.zalloc<float>(W * H); hfin = e.zalloc<float>(W * H); memb = e.zalloc<float>(W * H);
        mst = e.zalloc<int>(C * 256); mpick = e.zalloc<int>(C); mtok = e.zalloc<int>(C); mforce = e.zalloc<int>(32);
        return mtp_on = true;
    }
    // The draft head for the Ba columns of the step just made: column c is conditioned on mtok[c] and the hidden state
    // of column c, at position mst[c * 256]; its pick (the draft of the token after mtok[c]) goes to mpick[c]. With
    // pair == 2 column 1 is the next position of column 0's sequence and attends through column 0's cache.
    void mtp_step() {
        cudaStream_t s = base.s; Engine &e = base; const int ctx = base.ctx;
        e.go(k_embed, Ba, 256, e.embed.W, e.embed.S, e.embed.B, mtok, memb);
        k_prep_mtp<<<Ba, 256, 0, s>>>(memb, hfin, m_ne, m_nh, xb, gs);
        mm(mfc, 2 * H, H, mh, H, 1, lay[4]);
        norm_go(Ba, s, mh, r, M.in_norm, mh2, 0, xb, gs, nullptr);
        mm(M.in, H, N_QKV, proj, N_IN, 1, lay[1]);
        const size_t np = (size_t)QH * (ctx / CH);
        for (int c = 0; c < (pair >= 2 ? pair : 1); ++c) {
            const int nb = pair >= 2 ? 1 : Ba;
            e.go(k_attn_x<1>, nb * QH * (ctx / CH), 512, proj + (size_t)c * N_IN, M.q_norm, M.k_norm, e.cs, e.sn, M.K16, M.V16, mpart + c * np, lpart + c * np, opart + c * np * HD, mix + (size_t)c * H, mst + c * 256, ctx);
            e.go(k_attn_c, nb * QH * CDP, 512, proj + (size_t)c * N_IN, mpart + c * np, lpart + c * np, opart + c * np * HD, mix + (size_t)c * H, mst + c * 256, ctx);
        }
        k_prep_copy<<<Ba, 512, 0, s>>>(mix, xb, gs, nullptr);
        mm(M.out, H, H, r, H, 1, lay[2]);
        norm_go(Ba, s, mh, r, M.post_norm, mh2, 1, xb, gs, nullptr);
        mm(M.gu, H, N_GU, gu, N_GU, 1, lay[3]);
        k_prep_act<<<Ba, 512, ACT_DYN, s>>>(gu, xb, gs, nullptr);
        mm(M.down, INTER, H, r, H, 1, lay[4]);
        k_prep_head<<<Ba, 256, 0, s>>>(mh2, r, m_norm, xb, gs, qsg(base.headm), nullptr);
        const int nq = B % (8 * no[5]) ? 1 : no[5];
        // A draft only has to be right often: the head's pick is taken among the first mtp_rows tokens of the vocabulary
        // (the output layer is 222 MB on 2B, most of a draft's cost; frequent tokens have low ids).
        const int rows = mtp_chain && mtp_rows2 ? mtp_rows2 : mtp_rows;
        const int nset = qgo(qt.at(base.headm.name), (const signed char *)xb, gs, (float *)tops, std::min(V, rows), H, nq, B / (8 * nq), lay[5][0], lay[5][1], 0, 0, 1);
        k_pick_cols<<<Ba, 1024, 0, s>>>(tops, nset, mpick);
    }
    // The conveyor's launch for product j of the step (4 per layer: in, out, gate+up, down): it may start when
    // everything launched on the main stream so far has finished.
    void pf_go(int j) {
        if (j >= 4 * LAYERS) return;
        const Layer &l = base.L[j / 4]; const int w = j % 4;
        const QMat &m = w == 0 ? l.in : w == 1 ? l.out : w == 2 ? l.gu : l.down;
        const size_t N = w == 0 ? (l.delta ? N_IN : N_QKV) : w == 2 ? N_GU : H, K = w == 3 ? INTER : H;
        const QT &Q = qt.at(m.name);
        const size_t bytes = (N + 15) / 16 * (K / 512) * (Q.code == 2 ? 6 : Q.code == 3 ? 7 : 8) * 512;
        if (evn == evs.size()) { cudaEvent_t ev; CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); evs.push_back(ev); }
        CK(cudaEventRecord(evs[evn], base.s)); CK(cudaStreamWaitEvent(s2, evs[evn], 0)); ++evn;
        if (pf1_u >= 32) k_pf1<32><<<pf1_blocks, pf1_threads, 0, s2>>>((const unsigned *)Q.T, bytes / 32, pfsink);
        else if (pf1_u >= 16) k_pf1<16><<<pf1_blocks, pf1_threads, 0, s2>>>((const unsigned *)Q.T, bytes / 32, pfsink);
        else k_pf1<8><<<pf1_blocks, pf1_threads, 0, s2>>>((const unsigned *)Q.T, bytes / 32, pfsink);
    }
    // The coarse pass, the sets it keeps, and the exact head over those sets: the candidates of the fused pick, in
    // the same form as the one-pass head writes them, so everything downstream is unchanged.
    int chead_pass(int nq, int ngq, float *lg = nullptr) {
        const int nsetc = V / 16, wpb = 8;
        const int gc = (nsetc + wpb - 1) / wpb * ngq;
#define CARGS <<<gc, wpb * 32, 0, base.s>>>(chw, csrow, clvl, (const signed char *)xb, gs, ctop, V, H, ngq, nsetc, lg, V)
#define CGO(W, B) if (nq == 1) k_chead<1, W, B> CARGS; else if (nq == 2) k_chead<2, W, B> CARGS; else if (nq == 4) k_chead<4, W, B> CARGS; else k_chead<8, W, B> CARGS
        if (chead_bits == 1) { if (lg) { CGO(1, 1); } else { CGO(0, 1); } }
        else                 { if (lg) { CGO(1, 2); } else { CGO(0, 2); } }
#undef CGO
#undef CARGS
        k_cpick<<<1, 1024, (size_t)nsetc, base.s>>>(ctop, nsetc, Ba, chead_ng, chead_k, glist, gcnt);   // Ba: the columns this run drives
        // The exact rows go where the one-pass head would have put them: over the coarse logits, or as candidates.
        return qgo(qt.at(base.headm.name), (const signed char *)xb, gs, lg ? lg : (float *)tops, V, H, nq, ngq,
                   lay[5][0], lay[5][1], lg ? V : 0, 0, lg ? 0 : 1, 1, glist, chead_ng);
    }
    void step(bool head) {
        cudaStream_t s = base.s;
        const int ctx = base.ctx;
        float *hc = h, *hn = h2;
        Engine &e = base;
        const bool pf = qmode && pf1 >= 0 && B <= pf1_maxb && !dump;
        evn = 0;
        if (pf) for (int j = 0; j < pf1; ++j) pf_go(j);
        if (bar_on) k_gen<<<1, 1, 0, s>>>();                 // the step number a barrier slot is compared against
        e.go(k_embed, Ba, 256, e.embed.W, e.embed.S, e.embed.B, tok, h); e.tick(0);
        for (int i = 0; i < LAYERS; ++i) {
            const Layer &l = base.L[i];
            const int add = i != 0;
            if (pf) pf_go(4 * i + pf1);
            const bool f_in = mm1(l.in, 1, Pre1{hc, r, l.in_norm, nullptr, hn, add}, l.delta ? N_IN : N_QKV, proj, lay[l.delta ? 0 : 1]);
            if (!f_in && !(skip & 1)) norm_go(Ba, s, hc, r, l.in_norm, hn, add, xb, gs, qsg(l.in)); e.tick(1);
            if (add) std::swap(hc, hn);
            if (!f_in) mm(l.in, H, l.delta ? N_IN : N_QKV, proj, N_IN, 1, lay[l.delta ? 0 : 1]); e.tick(2);
            if (pf) pf_go(4 * i + 1 + pf1);
            if (pair >= 2) {
                // Consecutive positions of one sequence: the kernels of a step for column 0, then the same kernels for
                // each following column with its own inputs, outputs and position (st + c * 256) and the state the
                // column before it leaves. A step never reads what the step after it writes outside the state rows
                // (the ring slot, the pending slot and the meta parity it writes are the ones the next step
                // overwrites), and every position writes its own slots, so a rejected column needs no undo unless it
                // folds the pending terms into the rows; the caller sends no draft to such a position.
                for (int c = 0; c < pair; ++c) {
                    if (l.delta) e.go(k_gdn7<4, 1>, LH * 2, 512, proj + (size_t)c * N_IN, (const float4 *)l.convw, (float4 *)l.saved, l.a_log, l.dt_bias, l.S, gKh[i], gDh[i], gMeta[i],
                                      ybuf + (size_t)c * H, szbuf + (size_t)c * H, st + c * 256);
                    else {
                        const size_t np = (size_t)QH * (ctx / CH);
                        if (attn_hpb == 1) e.go(k_attn_x<1>, QH * (ctx / CH), 512, proj + (size_t)c * N_IN, l.q_norm, l.k_norm, e.cs, e.sn, l.K16, l.V16, mpart + c * np, lpart + c * np, opart + c * np * HD, mix + (size_t)c * H, st + c * 256, ctx);
                        else e.go(k_attn_x<2>, (QH / 2) * (ctx / CH), 512, proj + (size_t)c * N_IN, l.q_norm, l.k_norm, e.cs, e.sn, l.K16, l.V16, mpart + c * np, lpart + c * np, opart + c * np * HD, mix + (size_t)c * H, st + c * 256, ctx);
                        e.go(k_attn_c, QH * CDP, 512, proj + (size_t)c * N_IN, mpart + c * np, lpart + c * np, opart + c * np * HD, mix + (size_t)c * H, st + c * 256, ctx);
                    }
                }
                e.tick(3);
            } else
            if (l.delta && split_nr && Ba >= split_min && gdn_half && gdn_defer && gdn_rows == 4 && !(skip & 4)) {
                e.go(k_gdn_pre, Ba * LH, 384, proj, (const float4 *)l.convw, (float4 *)l.saved, l.a_log, l.dt_bias, gKh[i], gMeta[i], gpre, szbuf, st);
#define ROWS(N, W) if (split_nr == N && split_wb == W) e.go(k_gdn_rows<N, W>, Ba * LH * (LD / (N * W)), W * 32, gpre, l.S, gKh[i], gDh[i], gMeta[i], ybuf, st);
                ROWS(2, 16) ROWS(4, 16) ROWS(4, 8) ROWS(4, 4) ROWS(8, 16) ROWS(8, 8) ROWS(8, 4) ROWS(8, 2) ROWS(16, 8) ROWS(16, 4) ROWS(16, 2)
#undef ROWS
                e.tick(3);
            } else
            if (l.delta) { if (skip & 4) {} else if (gdn_rows == 1) e.go(k_gdn4, Ba * LH * GDB, 32 * LD / GDB, proj, (const float4 *)l.convw, (float4 *)l.saved, l.a_log, l.dt_bias, l.S, ybuf, szbuf, st);
                           else if (gdn_defer && gdn_rows == 2) e.go(gdn_half ? k_gdn7<2, 1> : k_gdn7<2, 0>, Ba * LH * 4, 512, proj, (const float4 *)l.convw, (float4 *)l.saved, l.a_log, l.dt_bias, l.S, gKh[i], gDh[i], gMeta[i], ybuf, szbuf, st);
                           else if (gdn_defer) e.go(gdn_half ? k_gdn7<4, 1> : k_gdn7<4, 0>, Ba * LH * 2, 512, proj, (const float4 *)l.convw, (float4 *)l.saved, l.a_log, l.dt_bias, l.S, gKh[i], gDh[i], gMeta[i], ybuf, szbuf, st);
                           else if (gdn_rows == 2) e.go(k_gdn6<2>, Ba * LH * 4, 512, proj, (const float4 *)l.convw, (float4 *)l.saved, l.a_log, l.dt_bias, l.S, ybuf, szbuf, st);
                           else e.go(k_gdn6<4>, Ba * LH * 2, 512, proj, (const float4 *)l.convw, (float4 *)l.saved, l.a_log, l.dt_bias, l.S, ybuf, szbuf, st); e.tick(3); }
            else if (!(skip & 8)) {
                if (attn_hpb == 1) e.go(k_attn_x<1>, Ba * QH * (ctx / CH), 512, proj, l.q_norm, l.k_norm, e.cs, e.sn, l.K16, l.V16, mpart, lpart, opart, mix, st, ctx);
                else e.go(k_attn_x<2>, Ba * (QH / 2) * (ctx / CH), 512, proj, l.q_norm, l.k_norm, e.cs, e.sn, l.K16, l.V16, mpart, lpart, opart, mix, st, ctx);
                e.go(k_attn_c, Ba * QH * CDP, 512, proj, mpart, lpart, opart, mix, st, ctx); e.tick(4);
            }
            const bool f_out = l.delta ? mm1(l.out, 3, Pre1{ybuf, szbuf, l.gnorm, nullptr, nullptr, 0}, H, r, lay[2])
                                       : mm1(l.out, 2, Pre1{mix, nullptr, nullptr, nullptr, nullptr, 0}, H, r, lay[2]);
            if (f_out || (skip & 1)) {} else if (l.delta) k_prep_gdn<<<Ba, LH * 32, 0, s>>>(ybuf, szbuf, l.gnorm, xb, gs, qsg(l.out));
            else k_prep_copy<<<Ba, 512, 0, s>>>(mix, xb, gs, qsg(l.out));
            e.tick(1);
            if (!f_out) mm(l.out, H, H, r, H, 1, lay[2]); e.tick(5);
            if (pf) pf_go(4 * i + 2 + pf1);
            const bool f_gu = mm1(l.gu, 1, Pre1{hc, r, l.post_norm, nullptr, hn, 1}, N_GU, gu, lay[3]);
            if (!f_gu && !(skip & 1)) norm_go(Ba, s, hc, r, l.post_norm, hn, 1, xb, gs, qsg(l.gu)); e.tick(1);
            std::swap(hc, hn);
            if (!f_gu) mm(l.gu, H, N_GU, gu, N_GU, 1, lay[3]); e.tick(6);
            if (pf) pf_go(4 * i + 3 + pf1);
            const bool f_dn = mm1(l.down, 4, Pre1{gu, nullptr, nullptr, nullptr, nullptr, 0}, H, r, lay[4])
                              || (!(skip & 1) && mm_bar(l.down, INTER, H, r, H, 1, lay[4], Pre1{gu, nullptr, nullptr, nullptr, nullptr, 0}, i));
            const bool act_g = !f_dn && !(skip & 1) && bar_on >= 2 && qmode && qsg(l.down) && Ba <= 64 && i < 64;
            const bool dng = act_g && dn_groups(lay[4]);
            if (act_g) {
                const int gr_arg = bar_on == 3 || dng ? 1 : ACT_GR, xts = dng ? 2 * ACT_GR : 2;   // 1: no group waits for the others
                if (act_th == 128) k_prep_act_g<128><<<Ba * ACT_GR, 128, 0, s>>>(gu, qsg(l.down), (signed char *)xb, gs, i, gr_arg, xts);
                else if (act_th == 512) k_prep_act_g<512><<<Ba * ACT_GR, 512, 0, s>>>(gu, qsg(l.down), (signed char *)xb, gs, i, gr_arg, xts);
                else k_prep_act_g<256><<<Ba * ACT_GR, 256, 0, s>>>(gu, qsg(l.down), (signed char *)xb, gs, i, gr_arg, xts);
            }
            else if (!f_dn && !(skip & 1)) k_prep_act<<<Ba, qmode ? 768 : 512, ACT_DYN, s>>>(gu, xb, gs, qsg(l.down)); e.tick(1);
            if (!f_dn) mm(l.down, INTER, H, r, H, 1, lay[4], dng ? ACT_GR : 1); e.tick(7);
        }
        if (pf && evn) {                                    // the conveyor joins the main stream again
            if (evn == evs.size()) { cudaEvent_t ev; CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming)); evs.push_back(ev); }
            CK(cudaEventRecord(evs[evn], s2)); CK(cudaStreamWaitEvent(s, evs[evn], 0)); ++evn;
        }
        if (!head) { k_advance_b<<<Ba, 1, 0, s>>>(st); return; }
        k_prep_head<<<Ba, 256, 0, s>>>(hc, r, base.norm, xb, gs, qsg(base.headm), mtp_on ? hfin : nullptr); e.tick(1);
        if (qmode && qfuse && !sample) {
            const int nq = B % (8 * no[5]) ? 1 : no[5], ngq = B / (8 * nq);
            // Two stages: the coarse copy over every row, the sets it ranks highest from the exact head.
            const int nset = chead_ng && Ba <= chead_maxb ? chead_pass(nq, ngq) :
                qgo(qt.at(base.headm.name), (const signed char *)xb, gs, (float *)tops, V, H, nq, ngq, lay[5][0], lay[5][1], 0, 0, 1); e.tick(8);
            if (pair) k_pick_cols<<<Ba, 1024, 0, s>>>(tops, nset, ppick);
            else k_argmax_t<<<Ba, 1024, 0, s>>>(tops, nset, tok, out, margin, st, ctx);
            if (chead_check && !pair) {                      // the exact head over every row, deciding alongside
                k_argmax_only<<<Ba, 1024, 0, s>>>(tops, chead_ng, tok2, cval);          // what the two stages took
                const int ns2 = qgo(qt.at(base.headm.name), (const signed char *)xb, gs, (float *)tops, V, H, nq, ngq, lay[5][0], lay[5][1], 0, 0, 1);
                k_argmax_only<<<Ba, 1024, 0, s>>>(tops, ns2, tok2 + B, cval + B);        // what the exact head takes
                k_cmp_tok<<<1, 256, 0, s>>>(tok2, tok2 + B, Ba, ccnt, cval, cval + B, cgap);
                k_chead_rank<<<Ba, 1024, 0, s>>>(ctop, tops, V / 16, ccnt + 2);
            }
            e.tick(9);
            return;
        }
        if (chead_ng) chead_pass(B % (8 * no[5]) ? 1 : no[5], B / (8 * (B % (8 * no[5]) ? 1 : no[5])), logits);
        else mm(base.headm, H, V, logits, V, 0, lay[5]); e.tick(8);
        if (sample) sample_pick(Ba, st);
        else k_argmax_b<<<Ba, 1024, 0, s>>>(logits, tok, out, margin, st, ctx);
        e.tick(9);
    }
    // Prompt ingestion (prototype, V2_PREFILL=1): the columns are n consecutive positions of ONE sequence. All matrix
    // products of a layer run once for the whole chunk; only the sequential parts (DeltaNet state, attention with its
    // growing cache) run per position, as v1's single-stream kernels on that column, against the state of stream 0.
    // st[b * 256] holds the position of column b. With head, the last column's logits give the first new token.
    void prefill(int n, bool head) {
        cudaStream_t s = base.s;
        const int ctx = base.ctx;
        Engine &e = base;
        float *hc = h, *hn = h2;
        e.go(k_embed, B, 256, e.embed.W, e.embed.S, e.embed.B, tok, h);
        for (int i = 0; i < LAYERS; ++i) {
            const Layer &l = base.L[i];
            const int add = i != 0;
            norm_go(B, s, hc, r, l.in_norm, hn, add, xb, gs, qsg(l.in));
            if (add) std::swap(hc, hn);
            mm(l.in, H, l.delta ? N_IN : N_QKV, proj, N_IN, 1, lay[l.delta ? 0 : 1]);
            for (int b = 0; b < n; ++b) {
                if (l.delta) e.go(k_gdn4, LH * GDB, 32 * LD / GDB, proj + (size_t)b * N_IN, (const float4 *)l.convw, (float4 *)l.saved, l.a_log, l.dt_bias, l.S, ybuf + (size_t)b * H, szbuf + (size_t)b * H, st + b * 256);
                else {
                    e.go(k_attn_x<1>, QH * (ctx / CH), 512, proj + (size_t)b * N_IN, l.q_norm, l.k_norm, e.cs, e.sn, l.K16, l.V16, mpart, lpart, opart, mix + (size_t)b * H, st + b * 256, ctx);
                    e.go(k_attn_c, QH * CDP, 512, proj + (size_t)b * N_IN, mpart, lpart, opart, mix + (size_t)b * H, st + b * 256, ctx);
                }
            }
            if (l.delta) k_prep_gdn<<<B, LH * 32, 0, s>>>(ybuf, szbuf, l.gnorm, xb, gs, qsg(l.out));
            else k_prep_copy<<<B, 512, 0, s>>>(mix, xb, gs, qsg(l.out));
            mm(l.out, H, H, r, H, 1, lay[2]);
            norm_go(B, s, hc, r, l.post_norm, hn, 1, xb, gs, qsg(l.gu));
            std::swap(hc, hn);
            mm(l.gu, H, N_GU, gu, N_GU, 1, lay[3]);
            k_prep_act<<<B, qmode ? 768 : 512, ACT_DYN, s>>>(gu, xb, gs, qsg(l.down));
            mm(l.down, INTER, H, r, H, 1, lay[4]);
        }
        if (!head) return;
        k_prep_head<<<B, 256, 0, s>>>(hc, r, base.norm, xb, gs, qsg(base.headm), nullptr);
        const int c = n - 1, gq = c / 16, RW = lay[5][0], SL = lay[5][1], grid = (V + RW * 16 - 1) / (RW * 16);
        const uint16_t *xq = xb + (size_t)gq * 16 * H; const float *gq_s = gs + (size_t)gq * 16 * (H / 64); float *lq = logits + (size_t)gq * 16 * V;
        if (qmode) { const int o8 = c / 8; qgo(qt.at(base.headm.name), (const signed char *)xb + (size_t)o8 * 8 * H, gs + (size_t)o8 * 16, logits + (size_t)o8 * 8 * V, V, H, 1, 1, RW, SL, V, 0); }
        else k_mmt<0><<<grid, RW * SL * 32, (size_t)RW * SL * 256 * 4, s>>>(tiles.at(base.headm.name), xq, gq_s, lq, V, H, 1, RW, SL, V, 0);
        k_argmax_b<<<1, 1024, 0, s>>>(logits + (size_t)c * V, tok + c, out, margin, st + c * 256, ctx);
    }
    // One chunk of prompts for the segments in pf (see the kernels above; at most pf_segs of them): B columns, tokens
    // in ptok. Needs the half-precision state with deferred terms (the default). Advances the slots' positions.
    // head: the greedy pick after every column goes to cpick (own format with the fused head only).
    void prefill_chunk(bool head = false) {
        cudaStream_t s = base.s;
        const int ctx = base.ctx;
        Engine &e = base;
        float *hc = h, *hn = h2;
        const int ng = B / PAC + pf_segs;                    // runs of PAC columns, at most
        k_pf_setup<<<1, B, 0, s>>>(pf, st2); k_pf_groups<<<1, 1, 0, s>>>(pf, pgrp, ng);
        e.go(k_embed, B, 256, e.embed.W, e.embed.S, e.embed.B, ptok, h); e.tick(0);
        for (int i = 0; i < LAYERS; ++i) {
            const Layer &l = base.L[i];
            const int add = i != 0;
            norm_go(B, s, hc, r, l.in_norm, hn, add, xb, gs, qsg(l.in)); e.tick(1);
            if (add) std::swap(hc, hn);
            mm(l.in, H, l.delta ? N_IN : N_QKV, proj, N_IN, 1, lay[l.delta ? 0 : 1]); e.tick(2);
            if (l.delta) {
                k_gdn_cpre<<<B * LH, 384, 0, s>>>(proj, (const float4 *)l.convw, (const float4 *)l.saved, l.a_log, l.dt_bias, gpre, szbuf, st2);
                k_gdn_chunk<4, 4><<<pf_segs * LH * (LD / 16), 128, 0, s>>>(gpre, l.S, gKh[i], gDh[i], gMeta[i], ybuf, pf);
                k_gdn_fin<<<pf_segs * ((CONV + 255) / 256), 256, 0, s>>>(proj, (float4 *)l.saved, gMeta[i], pf);
                e.tick(3);
                k_prep_gdn<<<B, LH * 32, 0, s>>>(ybuf, szbuf, l.gnorm, xb, gs, qsg(l.out)); e.tick(1);
            } else {
                k_attn_kv<<<B * KVH, HD, 0, s>>>(proj, l.k_norm, e.cs, e.sn, l.K16, l.V16, st2, ctx);
                k_attn_q<<<B * QH, HD, 0, s>>>(proj, l.q_norm, e.cs, e.sn, qturn, st2);
                for (int g = 0; g < ng; g += pa_grp) {
                    const int n = std::min(pa_grp, ng - g);
                    k_attn_pf<<<n * KVH * (ctx / CH), 512, PA_DYN, s>>>(qturn, l.K16, l.V16, mpart, lpart, opart, pgrp + g, ctx);
                    k_attn_pfc<<<n * PAC * QH * CDP, 512, 0, s>>>(proj, mpart, lpart, opart, mix, pgrp + g, ctx);
                }
                e.tick(4);
                k_prep_copy<<<B, 512, 0, s>>>(mix, xb, gs, qsg(l.out)); e.tick(1);
            }
            mm(l.out, H, H, r, H, 1, lay[2]); e.tick(5);
            norm_go(B, s, hc, r, l.post_norm, hn, 1, xb, gs, qsg(l.gu)); e.tick(1);
            std::swap(hc, hn);
            mm(l.gu, H, N_GU, gu, N_GU, 1, lay[3]); e.tick(6);
            k_prep_act<<<B, qmode ? 768 : 512, ACT_DYN, s>>>(gu, xb, gs, qsg(l.down)); e.tick(1);
            mm(l.down, INTER, H, r, H, 1, lay[4]); e.tick(7);
        }
        if (head || mtp_on) {
            k_prep_head<<<B, 256, 0, s>>>(hc, r, base.norm, xb, gs, qsg(base.headm), mtp_on ? hfin : nullptr);
        }
        if (head) {
            const int nq = B % (8 * no[5]) ? 1 : no[5];
            const int nset = qgo(qt.at(base.headm.name), (const signed char *)xb, gs, (float *)tops, V, H, nq, B / (8 * nq), lay[5][0], lay[5][1], 0, 0, 1);
            k_pick_cols<<<B, 1024, 0, s>>>(tops, nset, cpick);
        }
        k_pf_done<<<1, PFS, 0, s>>>(pf, st);
    }
    // The draft head over a chunk's columns: only its key and value cache is wanted here, so the chain stops at
    // k_attn_kv - the head's MLP and its own output feed nothing across positions. Column c holds position p of a
    // slot; the head's entry for p is conditioned on the token at p + 1 (mptok, from the prompt) and on the
    // final-normed hidden state of p (hfin, written by prefill_chunk). The last prompt position has no token after
    // it yet; the first pass writes that entry.
    void mtp_prefill() {
        cudaStream_t s = base.s; Engine &e = base;
        e.go(k_embed, B, 256, e.embed.W, e.embed.S, e.embed.B, mptok, memb);
        k_prep_mtp<<<B, 256, 0, s>>>(memb, hfin, m_ne, m_nh, xb, gs);
        mm(mfc, 2 * H, H, mh, H, 1, lay[4]);
        norm_go(B, s, mh, r, M.in_norm, mh2, 0, xb, gs, nullptr);
        mm(M.in, H, N_QKV, proj, N_IN, 1, lay[1]);
        k_attn_kv<<<B * KVH, HD, 0, s>>>(proj, M.k_norm, e.cs, e.sn, M.K16, M.V16, st2, base.ctx);
    }
    // The sampling pick for the first n streams from logits (see k_samp_max).
    void sample_pick(int n, int *stp) {
        cudaStream_t s = base.s;
        k_samp_max<<<n * SNS, 1024, 0, s>>>(logits, stop, shm, shc, scut, stp);
        k_samp_h1<<<n * SNS, 1024, 0, s>>>(logits, samp, stop, shm, shc, stot, stp);
        k_samp_h1b<<<n * SNS, 1024, 0, s>>>(logits, samp, stop, shm, shc, stot, stp);
        k_samp_h2<<<n * SNS, 1024, 0, s>>>(logits, samp, stop, shm, shc, stot, stp);
        k_samp_sum<<<n * SNS, 1024, 0, s>>>(logits, samp, stop, shm, shc, stot, ssum, scut, stp);
        k_samp_pick<<<n * SNS, 1024, 0, s>>>(logits, samp, stop, ssum, scut, tok, out, margin, stp, base.ctx);
    }
    cudaGraphExec_t capture(bool head) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(base.s, cudaStreamCaptureModeGlobal));
        step(head);
        CK(cudaStreamEndCapture(base.s, &g));
        if (getenv("ENGINE_PROFILE")) {                       // a step's launches, which is part of what fixed time is
            size_t n = 0; CK(cudaGraphGetNodes(g, nullptr, &n));
            std::vector<cudaGraphNode_t> nd(n); CK(cudaGraphGetNodes(g, nd.data(), &n));
            int kern = 0, cpy = 0, other = 0;
            for (size_t i = 0; i < n; ++i) { cudaGraphNodeType t; CK(cudaGraphNodeGetType(nd[i], &t));
                if (t == cudaGraphNodeTypeKernel) ++kern; else if (t == cudaGraphNodeTypeMemcpy || t == cudaGraphNodeTypeMemset) ++cpy; else ++other; }
            printf("GRAPH: a step is %zu nodes - %d kernels, %d copies, %d other; %.1f a layer\n", n, kern, cpy, other, (double)kern / LAYERS);
        }
        pdl_graph(g, B);
        CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
        return ge;
    }
};

#ifndef V2_NO_MAIN                    // engine/serve.cu includes this file for the batch engine
int main(int argc, char **argv) {
    if (argc < 5) { fprintf(stderr, "usage: v2 <weights dir> <new tokens> <streams> <id> [id ...] [--docs <file> --logits <file>]\n"); return 2; }
    const int n_new = atoi(argv[2]), Ba = atoi(argv[3]), B = (Ba + 7) / 8 * 8;     // the products run in octets; the rest per active stream
    if (Ba < 1) { fprintf(stderr, "streams must be at least 1\n"); return 2; }
    std::vector<int> prompt;
    const char *docsf = nullptr, *logitsf = nullptr;
    for (int i = 4; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--docs" && i + 1 < argc) docsf = argv[++i];
        else if (a == "--logits" && i + 1 < argc) logitsf = argv[++i];
        else prompt.push_back(atoi(argv[i]));
    }
    if (getenv("V2_PREFILL")) {
        // v2 <dir> <new tokens> <ignored> <prompt ...>: ingest the prompt in chunks of up to 64 columns, report the
        // time to the first token, then continue with v1's single-stream step (eager, for the token check only).
        const int T = (int)prompt.size(), Bp = std::min(64, (T + 15) / 16 * 16), ctx = envi("ENGINE_CTX", 1024);
        Batch bt;
        bt.init(argv[1], ctx, Bp);
        if (getenv("V2_LAYOUT")) sscanf(getenv("V2_LAYOUT"), "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d", &bt.lay[0][0], &bt.lay[0][1], &bt.lay[1][0], &bt.lay[1][1],
                                        &bt.lay[2][0], &bt.lay[2][1], &bt.lay[3][0], &bt.lay[3][1], &bt.lay[4][0], &bt.lay[4][1], &bt.lay[5][0], &bt.lay[5][1]);
        bt.setup_q(argv[1]); if (!bt.qmode) bt.make_all_tiles();   // V2_Q never reads the tile copy of the 4-bit matrices
        struct Ch { int p0, n; bool head; cudaGraphExec_t g; };
        std::vector<Ch> chunks;
        for (int p0 = 0; p0 < T; p0 += Bp) chunks.push_back({p0, std::min(Bp, T - p0), p0 + Bp >= T, nullptr});
        CK(cudaDeviceSynchronize());
        for (Ch &c : chunks) {
            for (const Ch &d : chunks) if (d.g && d.n == c.n && d.head == c.head) c.g = d.g;
            if (c.g) continue;
            cudaGraph_t g;
            CK(cudaStreamBeginCapture(bt.base.s, cudaStreamCaptureModeGlobal));
            bt.prefill(c.n, c.head);
            CK(cudaStreamEndCapture(bt.base.s, &g)); pdl_graph(g, bt.B); CK(cudaGraphInstantiate(&c.g, g, 0)); CK(cudaGraphDestroy(g));
        }
        std::vector<int> stH((size_t)Bp * 256), tokH(Bp);
        int first = -1; std::vector<double> times;
        for (int rep = 0; rep < 6; ++rep) {                  // the first run warms up; state is cleared before every run
            bt.base.reset(); CK(cudaStreamSynchronize(bt.base.s));
            const auto a = clk::now();
            for (const Ch &c : chunks) {
                std::fill(stH.begin(), stH.end(), 0); std::fill(tokH.begin(), tokH.end(), 0);
                for (int b = 0; b < Bp; ++b) { stH[(size_t)b * 256] = c.p0 + std::min(b, c.n - 1); if (b < c.n) tokH[b] = prompt[c.p0 + b]; }
                CK(cudaMemcpyAsync(bt.st, stH.data(), stH.size() * sizeof(int), cudaMemcpyHostToDevice, bt.base.s));
                CK(cudaMemcpyAsync(bt.tok, tokH.data(), Bp * sizeof(int), cudaMemcpyHostToDevice, bt.base.s));
                CK(cudaGraphLaunch(c.g, bt.base.s));
            }
            CK(cudaMemcpyAsync(&first, bt.tok + (chunks.back().n - 1), sizeof(int), cudaMemcpyDeviceToHost, bt.base.s));
            CK(cudaStreamSynchronize(bt.base.s));
            if (rep) times.push_back(ms(a, clk::now()));
        }
        std::sort(times.begin(), times.end());
        // Continue from the ingested state with v1's step.
        Engine &e = bt.base;
        const int stv[2] = {T, 1};
        CK(cudaMemcpy(e.st, stv, sizeof stv, cudaMemcpyHostToDevice)); CK(cudaMemcpy(e.tok, &first, sizeof(int), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(e.out, &first, sizeof(int), cudaMemcpyHostToDevice));
        e.lead = 0;
        for (int k = 1; k < n_new; ++k) e.step(true);
        CK(cudaStreamSynchronize(e.s));
        std::vector<int> o(n_new); CK(cudaMemcpy(o.data(), e.out, n_new * sizeof(int), cudaMemcpyDeviceToHost));
        printf("TOKENS:"); for (int v : o) printf(" %d", v); printf("\n");
        printf("TTFT: prompt %d tokens in %zu chunk(s) of up to %d columns: %.2f ms (median of 5; min %.2f)\n", T, chunks.size(), Bp, times[2], times[0]);
        return 0;
    }
    const bool vary = getenv("V2_VARY") != nullptr;          // stream b gets the prompt with its first token + b
    Batch bt;
    // The logits of a document are what the packs are judged by, and what the portable check compares across cards
    // and versions. The coarse head would change them - it is exact in the token it picks, not in the logits of the
    // rows it never reads - so the exact head is used here whatever the default says, unless V2_CHEAD asks for it.
    if (logitsf && !getenv("V2_CHEAD")) bt.chead_want = 0;
    auto t0 = clk::now();
    bt.init(argv[1], envi("ENGINE_CTX", 1024), B, getenv("V2_CHUNK") ? std::max(B, envi("V2_CHUNK", 0)) : getenv("V2_DRAFT") ? B : 0);   // a chunk may be wider than the streams
    bt.Ba = Ba;
    {   // Layout defaults by measurement in the engine (bench/results/v2-octets-sweep.txt, v2-9b-octets-layouts.txt).
        const int big[6][2] = {{8, 4}, {8, 4}, {4, 4}, {8, 4}, {2, 16}, {16, 2}}, few9[6][2] = {{2, 8}, {2, 8}, {2, 8}, {2, 8}, {2, 16}, {8, 2}};
        if (B >= 64 || (H > 2048 && B >= 16)) memcpy(bt.lay, big, sizeof big);
        else if (H > 2048) memcpy(bt.lay, few9, sizeof few9);
    }
    if (getenv("V2_LAYOUT")) sscanf(getenv("V2_LAYOUT"), "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d", &bt.lay[0][0], &bt.lay[0][1], &bt.lay[1][0], &bt.lay[1][1],
                                    &bt.lay[2][0], &bt.lay[2][1], &bt.lay[3][0], &bt.lay[3][1], &bt.lay[4][0], &bt.lay[4][1], &bt.lay[5][0], &bt.lay[5][1]);
    bt.skip = envi("V2_SKIP", bt.skip);
    bt.mmflags = envi("V2_MMFLAGS", bt.mmflags);
    if (getenv("V2_TALL")) sscanf(getenv("V2_TALL"), "%d,%d,%d,%d,%d,%d", &bt.tall[0], &bt.tall[1], &bt.tall[2], &bt.tall[3], &bt.tall[4], &bt.tall[5]);
    if (B % 16) for (int &v : bt.no) v = 1;
    if (getenv("V2_NO")) sscanf(getenv("V2_NO"), "%d,%d,%d,%d,%d,%d", &bt.no[0], &bt.no[1], &bt.no[2], &bt.no[3], &bt.no[4], &bt.no[5]);
    for (int v : bt.no) if (B % (8 * v)) { fprintf(stderr, "streams must be a multiple of 8 x octets per warp\n"); return 2; }
    bt.setup_q(argv[1]);
    if (!bt.qmode) bt.make_all_tiles();   // V2_Q never reads the tile copy of the 4-bit matrices
    bt.gdn_rows = envi("V2_GDN_ROWS", bt.gdn_rows);
    if (getenv("V2_GDN_SPLIT")) {
        bt.split_nr = bt.split_wb = 0; bt.split_min = 1;
        sscanf(getenv("V2_GDN_SPLIT"), "%d,%d", &bt.split_nr, &bt.split_wb);
        const int ok[12][2] = {{0, 0}, {2, 16}, {4, 16}, {4, 8}, {4, 4}, {8, 16}, {8, 8}, {8, 4}, {8, 2}, {16, 8}, {16, 4}, {16, 2}};
        bool found = false; for (const int *c : ok) found = found || (c[0] == bt.split_nr && c[1] == bt.split_wb);
        if (!found || !bt.gdn_half) { fprintf(stderr, "V2_GDN_SPLIT: unknown combination\n"); return 2; }
    }
    bt.gdn_defer = envi("V2_GDN_DEFER", bt.gdn_defer) != 0;
    if (getenv("V2_TEMP")) {                                 // sampling for every stream: V2_TEMP, V2_TOP_P, V2_TOP_K, V2_SEED (stream b gets seed + b)
        std::vector<Samp> sp(B);
        for (int b = 0; b < B; ++b) sp[b] = Samp{(float)atof(getenv("V2_TEMP")), getenv("V2_TOP_P") ? (float)atof(getenv("V2_TOP_P")) : 1.0f,
                                                 envi("V2_TOP_K", 0), (unsigned)(envi("V2_SEED", 1)) + b};
        CK(cudaMemcpy(bt.samp, sp.data(), B * sizeof(Samp), cudaMemcpyHostToDevice));
        bt.sample = true;
    }
    if (getenv("V2_SAMPLE_TEST")) {
        // The sampler against the exact distribution, on synthetic logits (the same in every stream): V2_SAMPLE_TEST=<draws>.
        const long long draws = atoll(getenv("V2_SAMPLE_TEST")); const Samp cfg = [&] { Samp v; CK(cudaMemcpy(&v, bt.samp, sizeof v, cudaMemcpyDeviceToHost)); return v; }();
        std::vector<float> lg(V); unsigned long long x = 12345;
        for (int i = 0; i < V; ++i) {                        // sum of 12 uniforms: roughly normal, standard deviation 3, plus a few high tokens
            double a = 0; for (int k = 0; k < 12; ++k) { x = x * 6364136223846793005ull + 1442695040888963407ull; a += (double)(x >> 11) / 9007199254740992.0; }
            lg[i] = (float)((a - 6.0) * 3.0);
        }
        for (int i = 0; i < 40; ++i) lg[(i * 6151 + 17) % V] = 14.0f - 0.35f * i;
        for (int b = 0; b < B; ++b) CK(cudaMemcpy(bt.logits + (size_t)b * V, lg.data(), V * sizeof(float), cudaMemcpyHostToDevice));
        // Exact reference: softmax(l / temp), top-k, then top-p (smallest set of the most probable tokens reaching top_p).
        std::vector<double> pr(V); double mx = -1e30, z = 0; for (float v : lg) mx = std::max(mx, (double)v);
        for (int i = 0; i < V; ++i) { pr[i] = exp((lg[i] - mx) / cfg.temp); z += pr[i]; }
        std::vector<int> ord(V); for (int i = 0; i < V; ++i) ord[i] = i;
        std::sort(ord.begin(), ord.end(), [&](int a, int c) { return pr[a] > pr[c]; });
        double cum = 0, kept = 0; int nk = 0;
        for (int i = 0; i < V; ++i) { ++nk; cum += pr[ord[i]] / z; if ((cfg.top_k > 0 && nk >= cfg.top_k) || (cfg.top_p < 1.0f && cum >= cfg.top_p)) break; }
        for (int i = 0; i < nk; ++i) kept += pr[ord[i]];
        std::vector<long long> hits(V, 0); std::vector<int> picks(B); std::vector<Samp> sp(B);
        int *st2; CK(cudaMalloc(&st2, (size_t)B * 256 * sizeof(int)));
        long long done = 0; unsigned seed = 1;
        while (done < draws) {
            for (int b = 0; b < B; ++b) { sp[b] = cfg; sp[b].seed = cfg.seed * 7919u + seed++; }
            CK(cudaMemcpy(bt.samp, sp.data(), B * sizeof(Samp), cudaMemcpyHostToDevice)); CK(cudaMemset(st2, 0, (size_t)B * 256 * sizeof(int)));
            bt.sample_pick(B, st2);
            CK(cudaMemcpy(picks.data(), bt.tok, B * sizeof(int), cudaMemcpyDeviceToHost));
            for (int v : picks) ++hits[v];
            done += B;
        }
        double tv = 0, outside = 0, worst = 0; int nseen = 0;
        std::vector<char> in(V, 0); for (int i = 0; i < nk; ++i) in[ord[i]] = 1;
        for (int i = 0; i < V; ++i) {
            const double e = in[i] ? pr[i] / kept : 0.0, f = (double)hits[i] / done;
            tv += fabs(e - f) / 2; if (!in[i]) outside += f; if (hits[i]) ++nseen;
        }
        for (int i = 0; i < std::min(nk, 20); ++i) worst = std::max(worst, fabs(pr[ord[i]] / kept - (double)hits[ord[i]] / done) / sqrt(pr[ord[i]] / kept / done));
        if (getenv("V2_SAMPLE_SHOW")) for (int i = 0; i < std::min(nk, 24); ++i) printf("  token %6d logit %8.4f expected %.6f observed %.6f (%+.2f se)\n", ord[i], lg[ord[i]], pr[ord[i]] / kept, (double)hits[ord[i]] / done, ((double)hits[ord[i]] / done - pr[ord[i]] / kept) / sqrt(pr[ord[i]] / kept / done));
        printf("SAMPLE TEST temp %.2f top_p %.2f top_k %d: %lld draws, reference keeps %d tokens, sampler hit %d; total variation %.5f, mass outside the reference set %.5f, worst of the top 20 in standard errors %.2f\n",
               cfg.temp, cfg.top_p, cfg.top_k, done, nk, nseen, tv, outside, worst);
        return 0;
    }
    if (logitsf) {
        // --logits <file> [--docs <file>]: float32 logits after every position of every document, as
        // [document][position][vocabulary]. The documents run side by side, one stream each, by steps, so a document
        // is as cheap as a decoded token; a finished document idles on token 0 and its rows are not written. One
        // document is the ids on the command line, or each line of --docs (ids separated by commas or spaces). This
        // is what the pack's quality checks read: the same figures used to come from a reference model on the
        // processor, two hours a variant. Streams must be at least the number of documents.
        std::vector<std::vector<int>> docs;
        if (docsf) {
            FILE *f = fopen(docsf, "r"); if (!f) { fprintf(stderr, "cannot open %s\n", docsf); return 2; }
            char line[1 << 16];
            while (fgets(line, sizeof line, f)) {
                std::vector<int> d; for (char *t = strtok(line, " ,\t\r\n"); t; t = strtok(nullptr, " ,\t\r\n")) d.push_back(atoi(t));
                if (!d.empty()) docs.push_back(d);
            }
            fclose(f);
        } else if (!prompt.empty()) docs.push_back(prompt);
        size_t T = 0; std::vector<long long> first(docs.size() + 1, 0);
        for (size_t d = 0; d < docs.size(); ++d) { T = std::max(T, docs[d].size()); first[d + 1] = first[d] + (long long)docs[d].size(); }
        const int D = (int)docs.size();
        if (!D || D > Ba || (int)T > bt.base.ctx) {
            fprintf(stderr, "--logits: need --tokens or --docs, documents at most the stream count (%d), every document within the context (%d)\n", Ba, bt.base.ctx);
            return 2;
        }
        bt.qfuse = false;                                   // the fast path writes only the top of the vocabulary; here the whole vector is wanted
        FILE *lf = fopen(logitsf, "wb"); if (!lf) { fprintf(stderr, "cannot write %s\n", logitsf); return 2; }
        std::vector<int> tk(B, 0), pk(B); std::vector<float> lg((size_t)B * V);
        long long rows = 0, off = 0; const auto a0 = clk::now();
        for (size_t n = 0; n < T; ++n) {
            for (int b = 0; b < D; ++b) tk[b] = n < docs[b].size() ? docs[b][n] : 0;
            CK(cudaMemcpy(bt.tok, tk.data(), B * sizeof(int), cudaMemcpyHostToDevice));
            bt.attn_hpb = (int)n >= bt.base.attn_switch ? 2 : 1;
            bt.step(true);
            CK(cudaStreamSynchronize(bt.base.s));
            CK(cudaMemcpy(lg.data(), bt.logits, (size_t)B * V * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(pk.data(), bt.tok, B * sizeof(int), cudaMemcpyDeviceToHost));
            for (int b = 0; b < D; ++b) {
                if (n >= docs[b].size()) continue;
                const float *r = lg.data() + (size_t)b * V; int top = 0;
                for (int v = 1; v < V; ++v) if (r[v] > r[top]) top = v;
                off += top != pk[b];
                _fseeki64(lf, (first[b] + (long long)n) * (long long)V * 4, SEEK_SET);
                if (fwrite(r, 4, V, lf) != (size_t)V) { fprintf(stderr, "write failed\n"); return 2; }
                ++rows;
            }
        }
        fclose(lf);
        printf("logits: %d documents, %lld rows of %d float32 to %s in %.2f s; rows whose largest logit is not the engine's pick: %lld\n",
               D, rows, V, logitsf, ms(a0, clk::now()) / 1e3, off);
        return 0;
    }
    if (getenv("ENGINE_ALIAS")) bt.base.alias_layers();     // experiment: every layer reads the same weights, so they stay in L2
    if (getenv("V2_DUMP") && bt.qmode) { bt.dump = fopen(getenv("V2_DUMP"), "wb"); if (!bt.dump) { fprintf(stderr, "cannot write V2_DUMP\n"); return 2; } }
    const bool eager = (getenv("ENGINE_EAGER") != nullptr) || bt.dump;
    cudaGraphExec_t g_head[2] = {}, g_nohead[2] = {};
    CK(cudaDeviceSynchronize());
    if (!eager) for (int v = 0; v < 2; ++v) { bt.attn_hpb = v + 1; g_nohead[v] = bt.capture(false); g_head[v] = bt.capture(true); }
    int at = 0;
    auto launch = [&](bool head) {
        const int v = at++ >= bt.base.attn_switch;
        if (eager) { bt.attn_hpb = v + 1; bt.step(head); }
        else CK(cudaGraphLaunch(head ? g_head[v] : g_nohead[v], bt.base.s));
    };
    auto t1 = clk::now();
    std::vector<std::vector<int>> feed(prompt.size(), std::vector<int>(B));
    size_t fed = 0;
    if (getenv("V2_CHUNK") && prompt.size() > 1) {
        // All but the last prompt token in chunks of V2_CHUNK columns (a multiple of 16), eagerly; the
        // last token and the generation go through the steps as usual. For the token check and a first timing.
        // V2_CHUNK_SKIP=<k>: the first k tokens go through steps, so the first chunk starts with terms pending.
        // V2_CHUNK_MIN=<m>: a chunk only while at least m tokens are left before the last (the server's rule); the rest by steps.
        const int chunk = envi("V2_CHUNK", 0), T1 = (int)prompt.size() - 1, k0 = std::min(T1, envi("V2_CHUNK_SKIP", 0));
        for (int i = 0; i < k0; ++i) {
            for (int b = 0; b < B; ++b) feed[i][b] = prompt[i] + (vary && i == 0 ? b : 0);
            CK(cudaMemcpyAsync(bt.tok, feed[i].data(), B * sizeof(int), cudaMemcpyHostToDevice, bt.base.s));
            launch(false);
        }
        CK(cudaStreamSynchronize(bt.base.s));
        if (chunk < 16 || chunk % 16 || chunk > 1024) { fprintf(stderr, "V2_CHUNK: a multiple of 16, at most 1024\n"); return 2; }
        int lay0[6][2], no0[6]; memcpy(lay0, bt.lay, sizeof lay0); memcpy(no0, bt.no, sizeof no0); const int B0 = bt.B, Ba0 = bt.Ba;
        bt.configure(chunk);
        // V2_CHUNK_NO=<streams of 8 per decode>, V2_CHUNK_LAYOUT=<as V2_LAYOUT>: the products of the chunk only.
        if (envi("V2_CHUNK_NO", 0)) for (int &v : bt.no) v = envi("V2_CHUNK_NO", 0);
        if (getenv("V2_CHUNK_LAYOUT")) sscanf(getenv("V2_CHUNK_LAYOUT"), "%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d", &bt.lay[0][0], &bt.lay[0][1], &bt.lay[1][0], &bt.lay[1][1],
                                              &bt.lay[2][0], &bt.lay[2][1], &bt.lay[3][0], &bt.lay[3][1], &bt.lay[4][0], &bt.lay[4][1], &bt.lay[5][0], &bt.lay[5][1]);
        const int cmin = std::max(1, envi("V2_CHUNK_MIN", 1));
        // V2_CHUNK_SEG=<s>: segments of s positions, so that a chunk carries chunk / s slots (default: one slot per chunk).
        const int seg = envi("V2_CHUNK_SEG", chunk);
        if (seg < 1 || seg > chunk || chunk / seg > PFS) { fprintf(stderr, "V2_CHUNK_SEG: 1..V2_CHUNK, at most %d segments per chunk\n", PFS); return 2; }
        const int per = chunk / seg; bt.pf_segs = per;
        std::vector<int> pt(chunk); double slot0 = 0; int upto = k0;
        CK(cudaStreamSynchronize(bt.base.s)); const auto a = clk::now(); int launches = 0;
        for (int b0 = 0; b0 < Ba0; b0 += per) {              // the slots b0 .. b0 + per - 1 share the chunks
            for (int p0 = k0; T1 - p0 >= cmin; p0 += seg) {
                PfTab tb{}; const int n = std::min(seg, T1 - p0); upto = p0 + n;
                std::fill(pt.begin(), pt.end(), 0);
                for (int b = b0; b < std::min(Ba0, b0 + per); ++b) {
                    const int col0 = (b - b0) * seg;
                    tb.seg[tb.nseg++] = Pf{b, p0, n, col0, 0, 0, 0, 0};
                    for (int i = 0; i < n; ++i) pt[col0 + i] = prompt[p0 + i] + (vary && p0 + i == 0 ? b : 0);
                }
                CK(cudaMemcpy(bt.pf, &tb, sizeof tb, cudaMemcpyHostToDevice)); CK(cudaMemcpy(bt.ptok, pt.data(), chunk * sizeof(int), cudaMemcpyHostToDevice));
                bt.prefill_chunk(); ++launches;
            }
        }
        CK(cudaStreamSynchronize(bt.base.s)); slot0 = ms(a, clk::now());
        if (getenv("V2_CHUNK_PROFILE")) {                    // the last chunk again (its tables are still on the device), then stop: the state is no longer a sequence
            const int reps = 8; bt.base.profile = true; bt.base.last = clk::now();
            for (int k = 0; k < reps; ++k) bt.prefill_chunk();
            const char *names[8] = {"embed", "input stages", "mm in", "gdn", "attention", "mm out", "mm gate+up", "mm down"};
            double total = 0; for (int i = 0; i < 8; ++i) total += bt.base.prof[i];
            for (int i = 0; i < 8; ++i) printf("CHUNK PROFILE: %-14s %9.1f us/chunk  %5.1f %%\n", names[i], bt.base.prof[i] / reps, 100 * bt.base.prof[i] / total);
            printf("CHUNK PROFILE: %-14s %9.1f us/chunk of %d columns, %d slot(s)\n", "total", total / reps, chunk, per);
            return 0;
        }
        bt.B = B0; bt.Ba = Ba0; memcpy(bt.lay, lay0, sizeof lay0); memcpy(bt.no, no0, sizeof no0);
        printf("CHUNK: %d prompt tokens per slot, %d slots, chunks of %d columns with %d slot(s) each: %d launches, %.2f ms in all, %.3f ms per launch (eager)\n", upto - k0, Ba0, chunk, per, launches, slot0, slot0 / std::max(1, launches));
        fed = upto; at = upto;
    }
    for (size_t i = fed; i < prompt.size(); ++i) {
        for (int b = 0; b < B; ++b) feed[i][b] = prompt[i] + (vary && i == 0 ? b : 0);
        CK(cudaMemcpyAsync(bt.tok, feed[i].data(), B * sizeof(int), cudaMemcpyHostToDevice, bt.base.s));
        launch(i + 1 == prompt.size());
    }
    CK(cudaStreamSynchronize(bt.base.s));
    if (bt.dump) { fclose(bt.dump); bt.dump = nullptr; printf("DUMP: %zu prompt positions written\n", prompt.size()); }
    auto t2 = clk::now();
    for (int k = 1; k < n_new; ++k) launch(true);
    CK(cudaStreamSynchronize(bt.base.s));
    auto t3 = clk::now();
    if (getenv("ENGINE_PROFILE")) {
        // Profile pass: decode steps with a sync after every kernel class. Timings include the sync cost.
        const int steps = 16; bt.base.profile = true; bt.base.last = clk::now();
        for (int k = 0; k < steps; ++k) bt.step(true);
        const char *names[10] = {"embed", "input stages", "mm in", "gdn", "attention", "mm out", "mm gate+up", "mm down", "mm head", "argmax"};
        double total = 0; for (double v : bt.base.prof) total += v;
        for (int i = 0; i < 10; ++i) printf("PROFILE: %-14s %9.1f us/step  %5.1f %%\n", names[i], bt.base.prof[i] / steps, 100 * bt.base.prof[i] / total);
        printf("PROFILE: %-14s %9.1f us/step\n", "total", total / steps);
        bt.base.profile = false;
    }
    const int ctx = bt.base.ctx;
    std::vector<int> out((size_t)B * ctx); std::vector<float> mg((size_t)B * ctx);
    CK(cudaMemcpy(out.data(), bt.out, out.size() * sizeof(int), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(mg.data(), bt.margin, mg.size() * sizeof(float), cudaMemcpyDeviceToHost));
    int same = 0;
    for (int b = 0; b < Ba; ++b) same += std::equal(out.begin(), out.begin() + n_new, out.begin() + (size_t)b * ctx);
    const int show = envi("V2_SHOW", 1);
    for (int b = 0; b < std::min(show, Ba); ++b) {
        printf("MARGINS %d:", b); for (int k = 0; k < n_new; ++k) printf(" %.4f", mg[(size_t)b * ctx + k]); printf("\n");
        printf("TOKENS %d:", b); for (int k = 0; k < n_new; ++k) printf(" %d", out[(size_t)b * ctx + k]); printf("\n");
    }
    printf("STREAMS: %d, identical to stream 0: %d\n", Ba, same);
    const double step_us = ms(t2, t3) / (n_new - 1) * 1e3;
    if (bt.chead_check) {                                    // what the two stages decided differently from the exact head
        unsigned cc[18] = {};
        CK(cudaMemcpy(cc, bt.ccnt, 4 * 18, cudaMemcpyDeviceToHost));
        float gp[3] = {};
        CK(cudaMemcpy(gp, bt.cgap, 12, cudaMemcpyDeviceToHost));
        printf("CHEAD: %u of %u picks differ from the exact head (%.3f %%); the exact logit they give up: mean %.4f, largest %.4f\n",
               cc[0], cc[1], cc[1] ? 100.0 * cc[0] / cc[1] : 0.0, cc[0] ? gp[0] / cc[0] : 0.0, gp[2]);
        double tot = 0; for (int i = 2; i < 18; ++i) tot += cc[i];
        printf("CHEAD: rank of the set holding the exact best row, in the coarse order (share of %.0f decisions):\n      ", tot);
        double run = 0;
        for (int i = 2; i < 18; ++i) {
            if (!cc[i] && i > 10) continue;
            run += cc[i];
            printf(" <%d: %.2f %%", 1 << (i - 2), tot ? 100.0 * run / tot : 0.0);
        }
        printf("\n");
    }
    printf("TIME: load %.0f ms, prompt %zu tokens %.2f ms (TTFT), decode %d steps %.2f ms = %.1f us/step, %.1f tok/s per stream, %.0f tok/s in total\n",
           ms(t0, t1), prompt.size(), ms(t1, t2), n_new - 1, ms(t2, t3), step_us, 1e6 / step_us, Ba * 1e6 / step_us);
    if (getenv("V2_PAIR")) {
        // Experiment: one sequence decoded by passes over [the known token, one draft of the next]. Column 1 runs the
        // kernels of a step on the state column 0 leaves, so the arithmetic is that of two steps and the tokens must
        // equal plain decoding whatever the drafts are. V2_PAIR=<q>: the draft is the reference token with
        // probability q, else another token. A draft is not sent to a position where the DeltaNet kernel folds its
        // pending terms into the state rows (every GR-th); that pass has one column.
        if (!bt.qmode || !bt.qfuse || !bt.gdn_half || !bt.gdn_defer || bt.gdn_rows != 4 || B != 8) { fprintf(stderr, "V2_PAIR needs the own format, the default state layout and 1 to 8 streams\n"); return 2; }
        const double q = atof(getenv("V2_PAIR"));
        const std::vector<int> R(out.begin(), out.begin() + n_new);
        if (getenv("V2_STATE_HASH")) bt.state_hash("after plain decoding");   // the same tokens, the same process
        for (int i = 0; i < LAYERS; ++i) {
            const Layer &l = bt.base.L[i]; if (!l.delta) continue;
            CK(cudaMemset(l.saved, 0, (size_t)B * 4 * CONV * 4)); CK(cudaMemset(l.S, 0, (size_t)B * LH * LD * LD * 2));
            CK(cudaMemset(bt.gKh[i], 0, (size_t)B * LH * GR * LD * 4)); CK(cudaMemset(bt.gDh[i], 0, (size_t)B * LH * LD * GR * 4)); CK(cudaMemset(bt.gMeta[i], 0, (size_t)B * MP * LH * (GR + 2) * 4));
        }
        CK(cudaMemset(bt.st, 0, (size_t)B * 256 * sizeof(int)));
        const bool mtp = getenv("V2_MTP") && bt.load_mtp(argv[1]);   // V2_MTP=1: the drafts come from the model's draft head
        // V2_MTP2=1: after its draft, the head runs once more on its own pick, one position on, with the trunk's
        // hidden state unchanged - there is no newer one, since the big model has not seen the drafted token yet.
        // That staleness is the whole question, and what this counts is how often the second draft is right anyway.
        const bool mtp2 = mtp && getenv("V2_MTP2");
        const int W = getenv("V2_PAIR3") ? 3 : 2;        // columns a pass at most: the known token and one or two drafts
        int ndl = 0; for (int i = 0; i < LAYERS; ++i) if (bt.base.L[i].delta) ++ndl;
        if (W > 2) { CK(cudaMalloc(&bt.tapsnap, (size_t)ndl * CONV * 4)); CK(cudaMalloc(&bt.tapslot, 4)); }
        struct Mail { int tok[3], pos[3], pos2[3], pick[3], force[3], draft[3], draft2[3], tap; };
        Mail *mail; CK(cudaHostAlloc(&mail, sizeof(Mail), cudaHostAllocDefault));
        const cudaStream_t s = bt.base.s;
        cudaGraphExec_t pass[3];
        for (int c = 0; c < W; ++c) {
            cudaGraph_t g;
            const int nc = c + 1;
            bt.configure(8); bt.Ba = nc; bt.pair = nc;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
            CK(cudaMemcpyAsync(bt.tok, mail->tok, nc * sizeof(int), cudaMemcpyHostToDevice, s));
            if (nc > 2) {                                    // keep the tap this pass is about to overwrite
                CK(cudaMemcpyAsync(bt.tapslot, &mail->tap, sizeof(int), cudaMemcpyHostToDevice, s));
                for (int i = 0, j = 0; i < LAYERS; ++i) if (bt.base.L[i].delta)
                    k_tap_save<<<(CONV + 255) / 256, 256, 0, s>>>(bt.base.L[i].saved, bt.tapsnap + (size_t)j++ * CONV, CONV, bt.tapslot);
            }
            for (int j = 0; j < nc; ++j) CK(cudaMemcpyAsync(bt.st + j * 256, &mail->pos[j], sizeof(int), cudaMemcpyHostToDevice, s));
            if (mtp) { for (int j = 0; j < nc; ++j) CK(cudaMemcpyAsync(bt.mst + j * 256, &mail->pos[j], sizeof(int), cudaMemcpyHostToDevice, s));
                       CK(cudaMemcpyAsync(bt.mforce, mail->force, nc * sizeof(int), cudaMemcpyHostToDevice, s)); }
            bt.step(true);
            if (mtp) {
                k_mtp_tok<<<1, nc, 0, s>>>(bt.ppick, bt.mforce, bt.mtok); bt.mtp_step();
                CK(cudaMemcpyAsync(mail->draft, bt.mpick, nc * sizeof(int), cudaMemcpyDeviceToHost, s));
                if (mtp2) {                                  // the head again, on its own pick
                    for (int j = 0; j < nc; ++j) CK(cudaMemcpyAsync(bt.mst + j * 256, &mail->pos2[j], sizeof(int), cudaMemcpyHostToDevice, s));
                    k_mtp_tok<<<1, nc, 0, s>>>(bt.mpick, bt.mforce, bt.mtok);
                    bt.mtp_chain = 1; bt.mtp_step(); bt.mtp_chain = 0;
                    CK(cudaMemcpyAsync(mail->draft2, bt.mpick, nc * sizeof(int), cudaMemcpyDeviceToHost, s));
                }
            }
            CK(cudaMemcpyAsync(mail->pick, bt.ppick, nc * sizeof(int), cudaMemcpyDeviceToHost, s));
            CK(cudaStreamEndCapture(s, &g)); pdl_graph(g, B); CK(cudaGraphInstantiate(&pass[c], g, 0)); CK(cudaGraphDestroy(g));
        }
        std::vector<int> G;
        int p = 0, x = prompt[0], passes = 0, pairs = 0, held = 0; unsigned long long rng = 88172645463325252ull;
        for (; p + 1 < (int)prompt.size(); ++p) {                // the prompt, a position per pass
            mail->tok[0] = prompt[p]; mail->tok[1] = 0; mail->pos[0] = p; mail->pos[1] = p + 1; mail->force[0] = prompt[p + 1]; mail->force[1] = -1;
            mail->pos2[0] = p + 1; mail->pos2[1] = p + 2;
            CK(cudaGraphLaunch(pass[0], s)); CK(cudaStreamSynchronize(s));
        }
        x = prompt.back(); for (int j = 0; j < 3; ++j) mail->force[j] = -1;
        int nd = -1, nd2 = -1, drafted = 0;                      // the head's drafts of the tokens after x (none yet)
        int tried2 = 0, hit1 = 0, hit2 = 0, both2 = 0, wide = 0;
        const int hashpass = envi("V2_STATE_HASH", 1) - 1;
        const auto ta = clk::now();
        while ((int)G.size() < n_new && p + W < ctx) {
            const size_t at = G.size();
            const int dr[2] = {nd, nd2};
            int nc = 1;                                          // columns this pass: the known token, then the drafts
            const int guard = envi("V2_GUARD", 1);   // positions a draft keeps from a fold
            while (nc < W && (p + nc) % GR < GR - guard && at + nc - 1 < R.size() && (!mtp || dr[nc - 1] >= 0)) ++nc;
            for (int j = 1; j < nc; ++j) {
                if (mtp) { mail->tok[j] = dr[j - 1]; ++drafted; }
                else { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                       mail->tok[j] = (double)(rng >> 11) / 9007199254740992.0 < q ? R[at + j - 1] : (R[at + j - 1] + 1) % V; }
            }
            mail->tok[0] = x;
            for (int j = 0; j < nc; ++j) { mail->pos[j] = p + j; mail->pos2[j] = p + j + 1; }
            mail->tap = (p + 2) & 3;                             // the slot a third column overwrites: that of p - 2
            CK(cudaGraphLaunch(pass[nc - 1], s)); CK(cudaStreamSynchronize(s)); ++passes; pairs += nc > 1; wide += nc > 2;
            int acc = 0;                                         // drafts the pass confirms, in order
            while (acc < nc - 1 && mail->pick[acc] == mail->tok[acc + 1]) ++acc;
            if (nc > 2 && acc == 0) {                            // the first draft fell: the tap of p - 2 goes back
                for (int i = 0, j = 0; i < LAYERS; ++i) if (bt.base.L[i].delta)
                    k_tap_back<<<(CONV + 255) / 256, 256, 0, s>>>(bt.base.L[i].saved, bt.tapsnap + (size_t)j++ * CONV, CONV, bt.tapslot);
                CK(cudaStreamSynchronize(s));
            }
            // The second draft of this pass guesses the token after the one the first draft guesses, so it pays only
            // if both are right: that pair is what the next pass would carry, and this counts it.
            if (mtp2 && nc > 1) {
                const size_t nx = at + acc + 1;
                const int d1 = mail->draft[acc], d2 = mail->draft2[acc];
                if (nx + 1 < R.size()) { ++tried2; hit1 += d1 == R[nx]; hit2 += d2 == R[nx + 1]; both2 += d1 == R[nx] && d2 == R[nx + 1]; }
            }
            // V2_STATE_HASH=2: one line a pass. With every draft wrong the passes of a two-column and a
            // three-column run cover the same positions in the same order, so the first line that differs between
            // the two says which pass the third column spoils, and in which buffer.
            if (hashpass) { printf("PASS %3d at %4d, %d columns: ", passes, mail->pos[0], nc); bt.state_hash(""); }
            if (hashpass > 1) bt.meta_dump(mail->pos[0] + 1);   // what the next step will read: G, the count, the c_j
            for (int j = 0; j <= acc; ++j) { G.push_back(mail->pick[j]); x = mail->pick[j]; ++p; }
            held += acc;
            nd = mtp ? mail->draft[acc] : -1;
            nd2 = mtp && mtp2 ? mail->draft2[acc] : -1;
        }
        const double tms = ms(ta, clk::now());
        int differ = -1; for (int i = 0; i < std::min((int)G.size(), n_new); ++i) if (G[i] != R[i]) { differ = i; break; }
        if (mtp) printf("PAIR: drafts from the draft head: %d sent, %d held (%.1f %%)%s\n", drafted, held,
                        drafted ? 100.0 * held / drafted : 0.0,
                        W > 2 ? (" ; " + std::to_string(wide) + " passes of three columns").c_str() : "");
        if (mtp2 && tried2)
            printf("PAIR: chained drafts over %d passes: the first right %.1f %%, the second %.1f %%, both %.1f %% "
                   "-> %.2f tokens a pass against %.2f with one draft\n", tried2, 100.0 * hit1 / tried2, 100.0 * hit2 / tried2,
                   100.0 * both2 / tried2, 1.0 + (double)hit1 / tried2 + (double)both2 / tried2, 1.0 + (double)hit1 / tried2);
        printf("PAIR: drafts right with probability %.2f: %d tokens in %d passes (%d with a draft, %d held), %.2f ms = %.1f tok/s, %.1f us/pass, %.2f tokens per pass; %s\n",
               q, (int)G.size(), passes, pairs, held, tms, G.size() / tms * 1e3, tms * 1e3 / std::max(1, passes), (double)G.size() / std::max(1, passes),
               differ < 0 ? "tokens equal to plain decoding" : "tokens DIFFER from plain decoding");
        if (differ >= 0) printf("PAIR: first difference at generated token %d (%d against %d)\n", differ, G[differ], R[differ]);
        if (getenv("V2_STATE_HASH")) bt.state_hash("after the pair path");
        return 0;
    }
    if (getenv("V2_DRAFT")) {
        // Experiment: one sequence decoded by passes that verify guessed tokens. A pass is a chunk over [the tokens known
        // to be right but not yet in the state, k guesses] with the head on every column; the picks say how many guesses
        // hold and what the next token is. All hold: the state stands. Else the state of before the pass is restored and
        // the next pass starts with everything now known. V2_DRAFT=<most guesses per pass>, V2_DRAFT_COLS=<columns, 16>.
        // Guesses: V2_DRAFT_ACC=<q> takes the reference continuation and spoils each token with probability 1 - q;
        // V2_DRAFT_COPY=<n> looks for the last n tokens earlier in the text and proposes what followed them.
        if (!bt.qmode || !bt.qfuse || !bt.gdn_half || !bt.gdn_defer) { fprintf(stderr, "V2_DRAFT needs the own format with the default state layout\n"); return 2; }
        const int C = envi("V2_DRAFT_COLS", 16), kmax = std::min(envi("V2_DRAFT", 0), C - 1);
        if (C < 16 || C % 16 || C > B) { fprintf(stderr, "V2_DRAFT_COLS: a multiple of 16, at most the stream count\n"); return 2; }
        const double q = getenv("V2_DRAFT_ACC") ? atof(getenv("V2_DRAFT_ACC")) : 1.0; const int copy_n = envi("V2_DRAFT_COPY", 0);
        const std::vector<int> R(out.begin(), out.begin() + n_new);
        std::vector<CopyTab> save, back;
        for (int i = 0; i < LAYERS; ++i) {
            const Layer &l = bt.base.L[i]; if (!l.delta) continue;
            uint32_t *ptr[5] = {(uint32_t *)l.saved, (uint32_t *)l.S, (uint32_t *)bt.gKh[i], (uint32_t *)bt.gDh[i], (uint32_t *)bt.gMeta[i]};
            const uint32_t words[5] = {4 * CONV, LH * LD * LD / 2, LH * GR * LD, LH * LD * GR, MP * LH * (GR + 2)};
            for (int k = 0; k < 5; ++k) {
                CK(cudaMemset(ptr[k], 0, (size_t)B * words[k] * 4));          // a new sequence in every slot
                uint32_t *keep; CK(cudaMalloc(&keep, (size_t)words[k] * 4));
                save.push_back(CopyTab{ptr[k], keep, words[k], 0}); back.push_back(CopyTab{keep, ptr[k], words[k], 0});
            }
        }
        CK(cudaMemset(bt.st, 0, (size_t)B * 256 * sizeof(int)));
        CopyTab *save_dev, *back_dev; const int nt = (int)save.size();
        CK(cudaMalloc(&save_dev, nt * sizeof(CopyTab))); CK(cudaMalloc(&back_dev, nt * sizeof(CopyTab)));
        CK(cudaMemcpy(save_dev, save.data(), nt * sizeof(CopyTab), cudaMemcpyHostToDevice)); CK(cudaMemcpy(back_dev, back.data(), nt * sizeof(CopyTab), cudaMemcpyHostToDevice));
        bt.configure(C); bt.pf_segs = 1;
        struct Mail { PfTab tab; int tok[256]; int pick[256]; }; Mail *mail; CK(cudaHostAlloc(&mail, sizeof(Mail), cudaHostAllocDefault));
        const cudaStream_t s = bt.base.s;
        cudaGraph_t g; cudaGraphExec_t pass;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        CK(cudaMemcpyAsync(bt.pf, &mail->tab, sizeof(PfTab), cudaMemcpyHostToDevice, s)); CK(cudaMemcpyAsync(bt.ptok, mail->tok, C * sizeof(int), cudaMemcpyHostToDevice, s));
        k_copy_tab<<<nt * 8, 256, 0, s>>>(save_dev, 8);
        bt.prefill_chunk(true);
        CK(cudaMemcpyAsync(mail->pick, bt.cpick, C * sizeof(int), cudaMemcpyDeviceToHost, s));
        CK(cudaStreamEndCapture(s, &g)); pdl_graph(g, B); CK(cudaGraphInstantiate(&pass, g, 0)); CK(cudaGraphDestroy(g));
        std::vector<int> known(prompt), G, all(prompt);       // G: the tokens found; all: prompt + G, what a copy guess searches
        int p = 0, passes = 0, restores = 0, guessed = 0, held = 0, passes0 = 0; size_t g0 = 0; unsigned long long rng = 88172645463325252ull;
        auto ta = clk::now();
        while ((int)G.size() < n_new && p + C < ctx) {
            const int j = std::min((int)known.size(), C), k = (int)known.size() > C ? 0 : std::min(kmax, C - j);
            std::vector<int> d;
            for (int i = 0; i < k; ++i) {
                const size_t at = G.size() + i; int t = -1;
                if (copy_n > 0) {
                    // the text so far followed by the guesses already made: find its last copy_n tokens earlier on
                    std::vector<int> txt(all); txt.insert(txt.end(), d.begin(), d.end());
                    const int n = (int)txt.size();
                    for (int e = n - 2; e >= copy_n - 1 && t < 0; --e) if (std::equal(txt.end() - copy_n, txt.end(), txt.begin() + e - copy_n + 1)) t = txt[e + 1];
                    if (t < 0) break;
                } else {
                    if (at >= R.size()) break;
                    rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17;
                    t = (double)(rng >> 11) / 9007199254740992.0 < q ? R[at] : (R[at] + 1) % V;
                }
                d.push_back(t);
            }
            const int kd = (int)d.size(), n = j + kd;
            mail->tab = PfTab{}; mail->tab.nseg = 1; mail->tab.seg[0] = Pf{0, p, n, 0, 0, 0, 0, 0};
            for (int i = 0; i < C; ++i) mail->tok[i] = i < j ? known[i] : i < n ? d[i - j] : 0;
            CK(cudaGraphLaunch(pass, s)); CK(cudaStreamSynchronize(s)); ++passes;
            if ((int)known.size() > C) { known.erase(known.begin(), known.begin() + C); p += C; continue; }   // only part of what is known went in
            int m = 0; while (m < kd && d[m] == mail->pick[j - 1 + m]) ++m;
            guessed += kd; held += m;
            for (int i = 0; i <= m; ++i) { G.push_back(mail->pick[j - 1 + i]); all.push_back(mail->pick[j - 1 + i]); }
            if (m == kd) { p += n; known.assign(1, mail->pick[j - 1 + m]); }
            else { k_copy_tab<<<nt * 8, 256, 0, s>>>(back_dev, 8); ++restores; for (int i = 0; i <= m; ++i) known.push_back(mail->pick[j - 1 + i]); }
            if (g0 == 0) { g0 = G.size(); passes0 = passes; CK(cudaStreamSynchronize(s)); ta = clk::now(); }   // the clock starts after the pass that took the prompt in
        }
        CK(cudaStreamSynchronize(s));
        const double tms = ms(ta, clk::now()); const int made = (int)G.size() - (int)g0;
        int differ = -1; for (int i = 0; i < std::min((int)G.size(), n_new); ++i) if (G[i] != R[i]) { differ = i; break; }
        printf("DRAFT: up to %d guesses per pass of %d columns (%s): %d tokens in %d passes, %.2f ms = %.1f tok/s, %.1f us/pass, %.2f tokens per pass; guesses %d, held %d (%.1f %%), restores %d; %s\n",
               kmax, C, copy_n > 0 ? "copies from the text" : "spoiled reference", made, passes - passes0, tms, made / tms * 1e3, tms * 1e3 / std::max(1, passes - passes0),
               (double)made / std::max(1, passes - passes0), guessed, held, guessed ? 100.0 * held / guessed : 0.0, restores,
               differ < 0 ? "tokens equal to plain decoding" : "tokens DIFFER from plain decoding");
        if (differ >= 0) printf("DRAFT: first difference at generated token %d (%d against %d)\n", differ, G[differ], R[differ]);
    }
    return 0;
}
#endif
