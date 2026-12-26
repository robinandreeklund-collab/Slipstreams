// Weight-format study: what does decode + tensor-core product cost per weight for candidate formats?
// Same frame as the engine's k_mmt (engine/v2.cu): a warp owns 16 rows x a slice of K, 8 * NO streams, RW row sets x
// SL slices per block, partial sums through shared memory. Only the weight format and the tensor-core type differ:
//   nib      today's tile format: 4-bit codes -> bf16 (16 + n), bf16 mma, scale and bias per group of 64   (4.5 b/w)
//   r4       4-bit codes, row scale only (rotated basis): same decode, no per-group epilogue                (4.0)
//   r3       3-bit codes -> bf16 (8 + n), row scale only                                                    (3.0)
//   r2       2-bit codes -> bf16 (4 + n), row scale only                                                    (2.0)
//   nib-i4   today's codes as they are into the 4-bit integer tensor cores (m16n8k64 u4 x s4/u4), activations as
//            8-bit integers in two nibble planes with a scale per group of 64; scale and bias per group    (4.5)
//   r4-i4    4-bit codes, row scale only, integer tensor cores, activations 8-bit with one scale per vector (4.0)
//   r3-i4    3-bit codes spread to nibbles, as r4-i4                                                        (3.0)
//   r2-i4    2-bit codes spread to nibbles, as r4-i4                                                        (2.0)
// Shape /16 = the engine's frame (a warp owns 16 rows, k_grp); /128 = a warp owns 128 rows and loads x once for them (k_tall).
//   t2, t3   FITQ trellis streams (FORMAT.md 6.2: window, multiply, mask -> 4 x u8), 8-bit integer tensor cores
//            (m16n8k32 u8 x s8), a lane decodes a 16 x 16 file tile, warp tile 128 rows x 64 columns        (2.0, 3.0)
// Every variant is checked against a float64 / integer CPU computation of the same logical weights first.
// fmtdecode.exe [RW SL]
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
#define DEV __device__ __forceinline__

DEV void mma_bf16(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    float d0, d1, d2, d3;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
    c[0] = d0; c[1] = d1; c[2] = d2; c[3] = d3;
}
DEV void mma_u4s4(int *d, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void mma_u4u4(int *d, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.u4.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV void mma_u8s8(int *d, const uint32_t *a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV float bf16v(uint16_t b) { return __uint_as_float((uint32_t)b << 16); }

enum { NIB, R4, R3, R2, NIB_I4, R4_I4, R3_I4, R2_I4, NFMT };
// bytes of one (16 rows x 64 columns) group; level centre; offset of the bf16 code word (16 + n, 8 + n, 4 + n)
__host__ __device__ constexpr int blk_bytes(int f) { return (f == 0 || f == 4) ? 576 : (f == 1 || f == 5) ? 512 : (f == 2 || f == 6) ? 384 : 256; }
__host__ __device__ constexpr float centre_of(int f) { return (f == 0 || f == 4) ? 0.0f : (f == 1 || f == 5) ? 7.5f : (f == 2 || f == 6) ? 3.5f : 1.5f; }
__host__ __device__ constexpr float bf_off(int f) { return f == 0 || f == 1 ? 16.0f : f == 2 ? 8.0f : f == 3 ? 4.0f : 0.0f; }
#define BLK(f) blk_bytes(f)
#define CENTRE(f) centre_of(f)
#define BF_OFF(f) bf_off(f)

// The group's codes of one lane -> bf16 A registers of its 4 tiles.
template <int F> DEV void frag_bf16(const unsigned char *blk, int lane, uint32_t (&a)[4][4]) {
    if (F == NIB || F == R4) {
        const uint4 cw = *(const uint4 *)(blk + lane * 16);
        const uint32_t wd[4] = {cw.x, cw.y, cw.z, cw.w};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            a[j][0] = 0x41804180u | (((wd[j] & 255u) * 0x8008u) & 0x00780078u);
            a[j][1] = 0x41804180u | ((((wd[j] >> 8) & 255u) * 0x8008u) & 0x00780078u);
            a[j][2] = 0x41804180u | ((((wd[j] >> 16) & 255u) * 0x8008u) & 0x00780078u);
            a[j][3] = 0x41804180u | (((wd[j] >> 24) * 0x8008u) & 0x00780078u);
        }
    } else if (F == R3) {
        const uint32_t *p = (const uint32_t *)blk;
        const uint32_t w0 = p[lane], w1 = p[32 + lane], w2 = p[64 + lane];
        const uint32_t tj[4] = {w0, (w0 >> 24) | (w1 << 8), (w1 >> 16) | (w2 << 16), w2 >> 8};
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[j][i] = 0x41004100u | ((((tj[j] >> (6 * i)) & 63u) * 0x20010u) & 0x00700070u);
    } else {
        const uint2 cw = *(const uint2 *)(blk + lane * 8);
        const uint32_t tj[4] = {cw.x, cw.x >> 16, cw.y, cw.y >> 16};
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[j][i] = 0x40804080u | ((((tj[j] >> (4 * i)) & 15u) * 0x80020u) & 0x00600060u);
    }
}
// The group's codes of one lane -> the 4 nibble registers of one m16n8k64 A fragment.
template <int F> DEV void frag_u4(const unsigned char *blk, int lane, uint32_t (&a)[4]) {
    if (F == NIB_I4 || F == R4_I4) {
        const uint4 cw = *(const uint4 *)(blk + lane * 16);
        a[0] = cw.x; a[1] = cw.y; a[2] = cw.z; a[3] = cw.w;
    } else if (F == R3_I4) {
        const uint32_t *p = (const uint32_t *)blk;
        const uint32_t w0 = p[lane], w1 = p[32 + lane], w2 = p[64 + lane];
        const uint32_t tj[4] = {w0, (w0 >> 24) | (w1 << 8), (w1 >> 16) | (w2 << 16), w2 >> 8};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t x = (tj[i] & 0xFFFu) | ((tj[i] << 4) & 0x0FFF0000u);
            x = (x & 0x003F003Fu) | ((x << 2) & 0x3F003F00u);
            a[i] = (x & 0x07070707u) | ((x << 1) & 0x70707070u);
        }
    } else {
        const uint2 cw = *(const uint2 *)(blk + lane * 8);
        const uint32_t tj[4] = {cw.x & 0xFFFFu, cw.x >> 16, cw.y & 0xFFFFu, cw.y >> 16};
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            uint32_t x = (tj[i] | (tj[i] << 8)) & 0x00FF00FFu;
            x = (x | (x << 4)) & 0x0F0F0F0Fu;
            a[i] = (x | (x << 2)) & 0x33333333u;
        }
    }
}

// X: 1 = no weight loads (constants), 2 = no tensor products.
// xb: bf16 x in fragment order [stream][K]; xn: nibble planes [stream][G][4][hi b0, hi b1, lo b0, lo b1];
// gs: group sums of x [stream][G] (bf16 formats) or group scales (nib-i4); xt: per stream {sum of x or of xq, scale}.
template <int F, int NO, int X>
__global__ void k_grp(const unsigned char *T, const uint16_t *xb, const uint32_t *xn, const float *gs, const float *gb, const float *xt,
                      const float *srow, float *y, int N, int K, int nsg, int RW, int SL) {
    extern __shared__ float part[];                          // [RW][SL][32 lanes][4 * NO]
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int rw = warp / SL, sl = warp % SL, rb = blockIdx.x / nsg, sg = blockIdx.x % nsg, G = K / 64;
    const int rs = rb * RW + rw, row0 = rs * 16;
    const bool live = row0 < N, integer = F >= NIB_I4, grouped = F == NIB || F == NIB_I4;
    const int s0 = sg * 8 * NO;
    const unsigned char *blk = T + ((size_t)rs * G + sl * G / SL) * BLK(F);
    float tot[NO][4] = {};
    int itot[NO][4] = {}, ilo[NO][4] = {};
    if (live) for (int grp = sl * G / SL; grp < (sl + 1) * G / SL; ++grp, blk += BLK(F)) {
        float sa = 0, ba = 0, sc = 0, bc = 0;
        if (grouped) {
            const uint2 sbv = (X & 1) ? make_uint2(0x3c003a00u, 0x3c003a00u) : *(const uint2 *)(blk + 512 + g * 8);
            sa = bf16v((uint16_t)sbv.x); ba = bf16v((uint16_t)(sbv.x >> 16)); sc = bf16v((uint16_t)sbv.y); bc = bf16v((uint16_t)(sbv.y >> 16));
        }
        if (!integer) {
            uint32_t a[4][4];
            if (X & 1) {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) a[j][i] = 0x41804180u + ((grp * 7 + lane + j * 4 + i) & 7) * 0x00080008u;
            } else frag_bf16<F>(blk, lane, a);
            float c[NO][4] = {};
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                #pragma unroll
                for (int o = 0; o < NO; ++o) {
                    const uint2 xo = *(const uint2 *)(xb + (size_t)(s0 + o * 8 + g) * K + grp * 64 + j * 16 + 4 * t);
                    if (X & 2) c[o][0] += (float)(a[j][0] ^ a[j][1] ^ a[j][2] ^ a[j][3] ^ xo.x ^ xo.y);
                    else if (grouped) mma_bf16(c[o], a[j][0], a[j][1], a[j][2], a[j][3], xo.x, xo.y);
                    else mma_bf16(tot[o], a[j][0], a[j][1], a[j][2], a[j][3], xo.x, xo.y);
                }
            if (grouped) {
                #pragma unroll
                for (int o = 0; o < NO; ++o) {
                    const float g0 = gs[(size_t)(s0 + o * 8 + 2 * t) * G + grp], g1 = gs[(size_t)(s0 + o * 8 + 2 * t + 1) * G + grp];
                    tot[o][0] = fmaf(ba, g0, fmaf(sa, c[o][0] - 16.0f * g0, tot[o][0]));
                    tot[o][1] = fmaf(ba, g1, fmaf(sa, c[o][1] - 16.0f * g1, tot[o][1]));
                    tot[o][2] = fmaf(bc, g0, fmaf(sc, c[o][2] - 16.0f * g0, tot[o][2]));
                    tot[o][3] = fmaf(bc, g1, fmaf(sc, c[o][3] - 16.0f * g1, tot[o][3]));
                }
            }
        } else {
            uint32_t a[4];
            if (X & 1) { a[0] = grp * 0x01010101u + lane; a[1] = 0x12345678u; a[2] = 0x9abcdef0u; a[3] = lane * 0x11111111u; }
            else frag_u4<F>(blk, lane, a);
            int ch[NO][4] = {}, cl[NO][4] = {};
            #pragma unroll
            for (int o = 0; o < NO; ++o) {
                const uint4 xo = *(const uint4 *)(xn + ((size_t)(s0 + o * 8 + g) * G + grp) * 16 + t * 4);
                if (X & 2) { ch[o][0] += (int)(a[0] ^ a[1] ^ xo.x ^ xo.y); cl[o][0] += (int)(a[2] ^ a[3] ^ xo.z ^ xo.w); }
                else if (grouped) { mma_u4s4(ch[o], a, xo.x, xo.y); mma_u4u4(cl[o], a, xo.z, xo.w); }
                else { mma_u4s4(itot[o], a, xo.x, xo.y); mma_u4u4(ilo[o], a, xo.z, xo.w); }      // exact int32 over the slice
            }
            if (X & 2) {
                #pragma unroll
                for (int o = 0; o < NO; ++o) { itot[o][0] += ch[o][0]; ilo[o][0] += cl[o][0]; }
            }
            if (grouped) {
                #pragma unroll
                for (int o = 0; o < NO; ++o) {
                    const size_t i0 = (size_t)(s0 + o * 8 + 2 * t) * G + grp, i1 = i0 + G;
                    const float m0 = gs[i0], m1 = gs[i1], g0 = gb[i0], g1 = gb[i1];      // activation scale, sum of x
                    tot[o][0] = fmaf(ba, g0, fmaf(sa * m0, (float)(16 * ch[o][0] + cl[o][0]), tot[o][0]));
                    tot[o][1] = fmaf(ba, g1, fmaf(sa * m1, (float)(16 * ch[o][1] + cl[o][1]), tot[o][1]));
                    tot[o][2] = fmaf(bc, g0, fmaf(sc * m0, (float)(16 * ch[o][2] + cl[o][2]), tot[o][2]));
                    tot[o][3] = fmaf(bc, g1, fmaf(sc * m1, (float)(16 * ch[o][3] + cl[o][3]), tot[o][3]));
                }
            }
        }
    }
    float *mine = part + ((size_t)(rw * SL + sl) * 32 + lane) * 4 * NO;
    #pragma unroll
    for (int i = 0; i < 4 * NO; ++i) mine[i] = integer && !grouped ? (float)(16 * itot[i >> 2][i & 3] + ilo[i >> 2][i & 3]) : tot[i >> 2][i & 3];
    __syncthreads();
    if (sl == 0 && live) {
        const int r0 = row0 + g, r1 = r0 + 8;
        const float sr0 = grouped ? 1.0f : srow[r0], sr1 = grouped ? 1.0f : srow[r1];
        #pragma unroll
        for (int o = 0; o < NO; ++o) {
            float v0 = 0, v1 = 0, v2 = 0, v3 = 0;
            for (int q = 0; q < SL; ++q) {
                const float *pq = part + ((size_t)(rw * SL + q) * 32 + lane) * 4 * NO + o * 4;
                v0 += pq[0]; v1 += pq[1]; v2 += pq[2]; v3 += pq[3];
            }
            const int sa_ = s0 + o * 8 + 2 * t;
            if (!grouped) {
                const float x0 = xt[2 * sa_], x1 = xt[2 * sa_ + 2], m0 = xt[2 * sa_ + 1], m1 = xt[2 * sa_ + 3], off = BF_OFF(F) + CENTRE(F);
                v0 = (v0 - off * x0) * m0 * sr0; v1 = (v1 - off * x1) * m1 * sr0;
                v2 = (v2 - off * x0) * m0 * sr1; v3 = (v3 - off * x1) * m1 * sr1;
            }
            float *ys = y + (size_t)sa_ * N;
            ys[r0] = v0; ys[N + r0] = v1; ys[r1] = v2; ys[N + r1] = v3;
        }
    }
}

// The same formats in a tall warp tile: one warp owns 128 rows (8 row sets) x a slice of K and loads every x fragment
// once for all 8 row sets (k_grp loads it once per row set). One block = 128 rows, SL slices. Same packed data.
template <int F, int NO, int X>
__global__ void k_tall(const unsigned char *T, const uint16_t *xb, const uint32_t *xn, const float *gs, const float *gb, const float *xt,
                       const float *srow, float *y, int N, int K, int nsg, int SL) {
    extern __shared__ float part[];                          // [SL][32 lanes][8 row sets][4 * NO]
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, sl = threadIdx.x >> 5;
    const int rb = blockIdx.x / nsg, sg = blockIdx.x % nsg, G = K / 64, s0 = sg * 8 * NO;
    const bool integer = F >= NIB_I4, grouped = F == NIB || F == NIB_I4;
    float tot[8][NO][4] = {};
    int ihi[8][NO][4] = {}, ilo[8][NO][4] = {};
    for (int grp = sl * G / SL; grp < (sl + 1) * G / SL; ++grp) {
        uint2 xf[4][NO]; uint4 xi[NO]; float g0[NO], g1[NO], m0[NO], m1[NO];
        #pragma unroll
        for (int o = 0; o < NO; ++o) {
            if (!integer) {
                #pragma unroll
                for (int j = 0; j < 4; ++j) xf[j][o] = *(const uint2 *)(xb + (size_t)(s0 + o * 8 + g) * K + grp * 64 + j * 16 + 4 * t);
            } else xi[o] = *(const uint4 *)(xn + ((size_t)(s0 + o * 8 + g) * G + grp) * 16 + t * 4);
            if (grouped) {
                const size_t i0 = (size_t)(s0 + o * 8 + 2 * t) * G + grp, i1 = i0 + G;
                g0[o] = gb[i0]; g1[o] = gb[i1]; m0[o] = gs[i0]; m1[o] = gs[i1];
            }
        }
        #pragma unroll
        for (int rsj = 0; rsj < 8; ++rsj) {
            const unsigned char *blk = T + ((size_t)(rb * 8 + rsj) * G + grp) * BLK(F);
            float sa = 0, ba = 0, sc = 0, bc = 0;
            if (grouped) {
                const uint2 sbv = (X & 1) ? make_uint2(0x3c003a00u, 0x3c003a00u) : *(const uint2 *)(blk + 512 + g * 8);
                sa = bf16v((uint16_t)sbv.x); ba = bf16v((uint16_t)(sbv.x >> 16)); sc = bf16v((uint16_t)sbv.y); bc = bf16v((uint16_t)(sbv.y >> 16));
            }
            if (!integer) {
                uint32_t a[4][4];
                if (X & 1) {
                    #pragma unroll
                    for (int j = 0; j < 4; ++j)
                        #pragma unroll
                        for (int i = 0; i < 4; ++i) a[j][i] = 0x41804180u + ((grp * 7 + lane + j * 4 + i + rsj) & 7) * 0x00080008u;
                } else frag_bf16<F>(blk, lane, a);
                float c[NO][4] = {};
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    #pragma unroll
                    for (int o = 0; o < NO; ++o) {
                        if (X & 2) c[o][0] += (float)(a[j][0] ^ a[j][1] ^ a[j][2] ^ a[j][3] ^ xf[j][o].x ^ xf[j][o].y);
                        else if (grouped) mma_bf16(c[o], a[j][0], a[j][1], a[j][2], a[j][3], xf[j][o].x, xf[j][o].y);
                        else mma_bf16(tot[rsj][o], a[j][0], a[j][1], a[j][2], a[j][3], xf[j][o].x, xf[j][o].y);
                    }
                #pragma unroll
                for (int o = 0; o < NO; ++o) {
                    if (grouped) {
                        tot[rsj][o][0] = fmaf(ba, g0[o], fmaf(sa, c[o][0] - 16.0f * g0[o], tot[rsj][o][0]));
                        tot[rsj][o][1] = fmaf(ba, g1[o], fmaf(sa, c[o][1] - 16.0f * g1[o], tot[rsj][o][1]));
                        tot[rsj][o][2] = fmaf(bc, g0[o], fmaf(sc, c[o][2] - 16.0f * g0[o], tot[rsj][o][2]));
                        tot[rsj][o][3] = fmaf(bc, g1[o], fmaf(sc, c[o][3] - 16.0f * g1[o], tot[rsj][o][3]));
                    } else if (X & 2) tot[rsj][o][0] += c[o][0];
                }
            } else {
                uint32_t a[4];
                if (X & 1) { a[0] = grp * 0x01010101u + lane + rsj; a[1] = 0x12345678u; a[2] = 0x9abcdef0u; a[3] = lane * 0x11111111u; }
                else frag_u4<F>(blk, lane, a);
                int ch[NO][4] = {}, cl[NO][4] = {};
                #pragma unroll
                for (int o = 0; o < NO; ++o) {
                    if (X & 2) { ihi[rsj][o][0] += (int)(a[0] ^ a[1] ^ xi[o].x ^ xi[o].y); ilo[rsj][o][0] += (int)(a[2] ^ a[3] ^ xi[o].z ^ xi[o].w); }
                    else if (grouped) { mma_u4s4(ch[o], a, xi[o].x, xi[o].y); mma_u4u4(cl[o], a, xi[o].z, xi[o].w); }
                    else { mma_u4s4(ihi[rsj][o], a, xi[o].x, xi[o].y); mma_u4u4(ilo[rsj][o], a, xi[o].z, xi[o].w); }
                    if (grouped) {
                        tot[rsj][o][0] = fmaf(ba, g0[o], fmaf(sa * m0[o], (float)(16 * ch[o][0] + cl[o][0]), tot[rsj][o][0]));
                        tot[rsj][o][1] = fmaf(ba, g1[o], fmaf(sa * m1[o], (float)(16 * ch[o][1] + cl[o][1]), tot[rsj][o][1]));
                        tot[rsj][o][2] = fmaf(bc, g0[o], fmaf(sc * m0[o], (float)(16 * ch[o][2] + cl[o][2]), tot[rsj][o][2]));
                        tot[rsj][o][3] = fmaf(bc, g1[o], fmaf(sc * m1[o], (float)(16 * ch[o][3] + cl[o][3]), tot[rsj][o][3]));
                    }
                }
            }
        }
    }
    float *mine = part + ((size_t)sl * 32 + lane) * 32 * NO;
    #pragma unroll
    for (int i = 0; i < 32 * NO; ++i) {
        const int j = i / (4 * NO), o = (i / 4) % NO, q = i & 3;
        mine[i] = integer && !grouped ? (float)(16 * ihi[j][o][q] + ilo[j][o][q]) : tot[j][o][q];
    }
    __syncthreads();
    if (sl == 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int o = 0; o < NO; ++o) {
                float v0 = 0, v1 = 0, v2 = 0, v3 = 0;
                for (int q = 0; q < SL; ++q) {
                    const float *pq = part + ((size_t)q * 32 + lane) * 32 * NO + (j * NO + o) * 4;
                    v0 += pq[0]; v1 += pq[1]; v2 += pq[2]; v3 += pq[3];
                }
                const int sa_ = s0 + o * 8 + 2 * t, r0 = (rb * 8 + j) * 16 + g, r1 = r0 + 8;
                if (!grouped) {
                    const float x0 = xt[2 * sa_], x1 = xt[2 * sa_ + 2], k0 = xt[2 * sa_ + 1], k1 = xt[2 * sa_ + 3], off = BF_OFF(F) + CENTRE(F);
                    v0 = (v0 - off * x0) * k0 * srow[r0]; v1 = (v1 - off * x1) * k1 * srow[r0];
                    v2 = (v2 - off * x0) * k0 * srow[r1]; v3 = (v3 - off * x1) * k1 * srow[r1];
                }
                float *ys = y + (size_t)sa_ * N;
                ys[r0] = v0; ys[N + r0] = v1; ys[r1] = v2; ys[N + r1] = v3;
            }
    }
}

// FITQ SyAv streams (t2: KS 8, 16 words; t3: KS 12, 24 words). Layout as TensorFold's decode path: a warp tile is
// 128 rows x 64 columns = 8 x 4 file tiles, lane (g, t) holds file tile (g, t); IMMA (j, f) covers tile rows 2j, 2j+1
// and column groups 2f, 2f+1 of every lane's tile, i.e. block rows 16 g + 2 j + b and columns 16 t + 8 f + 4 h + e.
// T: [N/128][K/64][W/4 chunks][32 lanes][16 bytes]; x8: int8 [stream][K]; xt as above. One block = 128 rows, SL slices.
template <int KS, int W> DEV uint32_t win32(const uint32_t *w, int e) {
    const int b = ((e - 32) % (32 * W) + 32 * W) % (32 * W), i0 = b >> 5, r = b & 31;
    return r == 0 ? w[i0] : __funnelshift_l(w[(i0 + 1) % W], w[i0], r);
}
DEV uint32_t syav(uint32_t x, int p) {
    const uint32_t r1 = x * (p == 0 ? 0x229C08B7u : p == 1 ? 0x1721C301u : p == 2 ? 0x1CBE79B1u : 0xEF93FDEDu);
    return (r1 & 0x87878787u) * 0x11u + r1;
}
// DEC 0: SyAv trellis streams (W words per lane and tile). DEC 1: plain 4-bit codes spread to bytes (W = 32), row scale
// only. DEC 2: today's model as it is: 4-bit codes spread to bytes, scale and bias per (row, group of 64) in 512 more
// bytes per warp tile ([8 g][16 rows][S, B] bf16), activations 8-bit with one scale per group (xt unused).
template <int DEC, int KS, int W, int NO, int X>
__global__ void k_fitq(const unsigned char *T, const signed char *x8, const float *gs, const float *gb, const float *xt, const float *srow,
                       float *y, int N, int K, int nsg, int SL) {
    extern __shared__ float fpart[];                         // [SL][32 lanes][8 j][4 * NO]
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, sl = threadIdx.x >> 5;
    const int rb = blockIdx.x / nsg, sg = blockIdx.x % nsg, KT = K / 64, s0 = sg * 8 * NO, UB = (W / 4) * 512 + (DEC == 2 ? 512 : 0);
    int acc[8][NO][4] = {};
    float tot[8][NO][4] = {};
    for (int kt = sl * KT / SL; kt < (sl + 1) * KT / SL; ++kt) {
        uint32_t w[W];
        const unsigned char *base = T + ((size_t)rb * KT + kt) * UB;
        const uint4 *p = (const uint4 *)base + lane;
        #pragma unroll
        for (int c = 0; c < W / 4; ++c) {
            const uint4 v = (X & 1) ? make_uint4(kt * 0x9E3779B9u + lane + c, 0x12345678u * (c + 1), 0x9abcdef0u + lane, lane * 0x11111111u + c) : p[c * 32];
            w[4 * c] = v.x; w[4 * c + 1] = v.y; w[4 * c + 2] = v.z; w[4 * c + 3] = v.w;
        }
        uint4 b[NO];
        #pragma unroll
        for (int o = 0; o < NO; ++o) b[o] = *(const uint4 *)(x8 + (size_t)(s0 + o * 8 + g) * K + kt * 64 + 16 * t);
        #pragma unroll
        for (int f = 0; f < 2; ++f)
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                uint32_t a[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int st = (2 * j + (i & 1)) * 4 + 2 * f + (i >> 1);
                    if (DEC == 0) a[i] = syav(win32<KS, W>(w, (st + 1) * KS), st & 3);
                    else {
                        uint32_t v = (st & 1) ? (w[st >> 1] >> 16) : (w[st >> 1] & 0xFFFFu);
                        v = (v | (v << 8)) & 0x00FF00FFu;
                        a[i] = (v | (v << 4)) & 0x0F0F0F0Fu;
                    }
                }
                #pragma unroll
                for (int o = 0; o < NO; ++o) {
                    const uint32_t b0 = f ? b[o].z : b[o].x, b1 = f ? b[o].w : b[o].y;
                    if (X & 2) acc[j][o][0] += (int)(a[0] ^ a[1] ^ a[2] ^ a[3] ^ b0 ^ b1);
                    else mma_u8s8(acc[j][o], a, b0, b1);
                }
            }
        if (DEC == 2) {                                      // per-group epilogue: scale and bias of the lane's 16 rows
            uint32_t sb[16];
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                const uint4 v = (X & 1) ? make_uint4(0x3c003a00u, 0x3c003a00u, 0x3c003a00u, 0x3c003a00u) : *(const uint4 *)(base + (W / 4) * 512 + g * 64 + c * 16);
                sb[4 * c] = v.x; sb[4 * c + 1] = v.y; sb[4 * c + 2] = v.z; sb[4 * c + 3] = v.w;
            }
            #pragma unroll
            for (int o = 0; o < NO; ++o) {
                const size_t i0 = (size_t)(s0 + o * 8 + 2 * t) * KT + kt, i1 = i0 + KT;
                const float m0 = gs[i0], m1 = gs[i1], g0 = gb[i0], g1 = gb[i1];
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float sa = bf16v((uint16_t)sb[2 * j]), ba = bf16v((uint16_t)(sb[2 * j] >> 16)), sc = bf16v((uint16_t)sb[2 * j + 1]), bc = bf16v((uint16_t)(sb[2 * j + 1] >> 16));
                    tot[j][o][0] = fmaf(ba, g0, fmaf(sa * m0, (float)acc[j][o][0], tot[j][o][0]));
                    tot[j][o][1] = fmaf(ba, g1, fmaf(sa * m1, (float)acc[j][o][1], tot[j][o][1]));
                    tot[j][o][2] = fmaf(bc, g0, fmaf(sc * m0, (float)acc[j][o][2], tot[j][o][2]));
                    tot[j][o][3] = fmaf(bc, g1, fmaf(sc * m1, (float)acc[j][o][3], tot[j][o][3]));
                    acc[j][o][0] = acc[j][o][1] = acc[j][o][2] = acc[j][o][3] = 0;
                }
            }
        }
    }
    float *mine = fpart + ((size_t)sl * 32 + lane) * 32 * NO;
    #pragma unroll
    for (int i = 0; i < 32 * NO; ++i) mine[i] = DEC == 2 ? tot[i / (4 * NO)][(i / 4) % NO][i & 3] : (float)acc[i / (4 * NO)][(i / 4) % NO][i & 3];
    __syncthreads();
    if (sl == 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            #pragma unroll
            for (int o = 0; o < NO; ++o) {
                float v[4] = {};
                for (int q = 0; q < SL; ++q) {
                    const float *pq = fpart + ((size_t)q * 32 + lane) * 32 * NO + (j * NO + o) * 4;
                    v[0] += pq[0]; v[1] += pq[1]; v[2] += pq[2]; v[3] += pq[3];
                }
                // mma row g -> block row 16 g + 2 j, row g + 8 -> 16 g + 2 j + 1; columns (streams) 2t, 2t+1
                const int sa_ = s0 + o * 8 + 2 * t, r0 = rb * 128 + 16 * g + 2 * j, r1 = r0 + 1;
                if (DEC != 2) {
                    const float x0 = xt[2 * sa_], x1 = xt[2 * sa_ + 2], m0 = xt[2 * sa_ + 1], m1 = xt[2 * sa_ + 3], cen = DEC == 0 ? 32347.0f / 256.0f : 7.5f;
                    v[0] = (v[0] - cen * x0) * m0 * srow[r0]; v[1] = (v[1] - cen * x1) * m1 * srow[r0];
                    v[2] = (v[2] - cen * x0) * m0 * srow[r1]; v[3] = (v[3] - cen * x1) * m1 * srow[r1];
                }
                float *ys = y + (size_t)sa_ * N;
                ys[r0] = v[0]; ys[N + r0] = v[1]; ys[r1] = v[2]; ys[N + r1] = v[3];
            }
    }
}

// ------------------------------------------------------------------------------------------------ host
static uint32_t rng_state = 12345;
static uint32_t rnd() { rng_state ^= rng_state << 13; rng_state ^= rng_state >> 17; rng_state ^= rng_state << 5; return rng_state; }
static float bf16f(float v) { uint32_t u; memcpy(&u, &v, 4); u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000u; memcpy(&v, &u, 4); return v; }
static uint16_t bfbits(float v) { uint32_t u; memcpy(&u, &v, 4); return (uint16_t)(u >> 16); }

struct Data {
    int N, K, B, G;
    std::vector<uint8_t> code;                 // logical codes [N][K] (0 .. 15)
    std::vector<float> x, S, Bi, srow;         // x [B][K] bf16-valued; S, Bi [N][G] bf16-valued
    std::vector<int8_t> xq, xqg;               // 8-bit x, one scale per vector / per group
    std::vector<float> xs, xsg;                // scales
};

static std::vector<unsigned char> pack(const Data &d, int F) {
    const int bits = (F == R3 || F == R3_I4) ? 3 : (F == R2 || F == R2_I4) ? 2 : 4, G = d.G;
    std::vector<unsigned char> T((size_t)(d.N / 16) * G * BLK(F), 0);
    auto cd = [&](int r, int c) { return (uint32_t)(d.code[(size_t)r * d.K + c] & ((1 << bits) - 1)); };
    for (int rs = 0; rs < d.N / 16; ++rs) for (int grp = 0; grp < G; ++grp) {
        unsigned char *blk = T.data() + ((size_t)rs * G + grp) * BLK(F);
        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 2, t = lane & 3;
            uint64_t lo = 0, hi = 0; int pos = 0;                                  // the lane's bit string, low bits first
            auto put = [&](uint32_t v, int n) { for (int b = 0; b < n; ++b, ++pos) { if ((v >> b) & 1) (pos < 64 ? lo : hi) |= 1ull << (pos & 63); } };
            if (F < NIB_I4) {                                                      // bf16 fragment order: 4 tiles x 4 registers x 2 codes
                for (int j = 0; j < 4; ++j) for (int i = 0; i < 4; ++i) for (int e = 0; e < 2; ++e)
                    put(cd(rs * 16 + g + 8 * (i & 1), grp * 64 + j * 16 + 2 * t + 8 * (i >> 1) + e), bits);
            } else {                                                               // m16n8k64 order: 4 registers x 8 codes
                for (int i = 0; i < 4; ++i) for (int e = 0; e < 8; ++e)
                    put(cd(rs * 16 + g + 8 * (i & 1), grp * 64 + 32 * (i >> 1) + 8 * t + e), bits);
            }
            if (bits == 3) { for (int w = 0; w < 3; ++w) { const uint32_t v = (uint32_t)(w == 0 ? lo : w == 1 ? lo >> 32 : hi); memcpy(blk + (w * 32 + lane) * 4, &v, 4); } }
            else if (bits == 2) memcpy(blk + lane * 8, &lo, 8);
            else { memcpy(blk + lane * 16, &lo, 8); memcpy(blk + lane * 16 + 8, &hi, 8); }
        }
        if (F == NIB || F == NIB_I4) for (int g = 0; g < 8; ++g) {
            const uint16_t v[4] = {bfbits(d.S[(size_t)(rs * 16 + g) * G + grp]), bfbits(d.Bi[(size_t)(rs * 16 + g) * G + grp]),
                                   bfbits(d.S[(size_t)(rs * 16 + g + 8) * G + grp]), bfbits(d.Bi[(size_t)(rs * 16 + g + 8) * G + grp])};
            memcpy(blk + 512 + g * 8, v, 8);
        }
    }
    return T;
}

// spec decoder of one SyAv tile (FORMAT.md 6.6)
static void decode_tile(const uint32_t *w, int KS, int W, uint8_t *q) {
    const long Bt = 64L * KS;
    static const uint32_t Kc[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
    for (int t = 0; t < 64; ++t) {
        uint32_t s = 0;
        for (int i = 0; i < 32; ++i) { long xb = ((long)(t + 1) * KS - 32 + i) % Bt; if (xb < 0) xb += Bt; s = (s << 1) | ((w[xb >> 5] >> (31 - (xb & 31))) & 1u); }
        const uint32_t r1 = s * Kc[t & 3], r = (r1 & 0x87878787u) * 0x11u + r1;
        for (int v = 0; v < 4; ++v) q[4 * t + v] = (uint8_t)(r >> (8 * v));
    }
    (void)W;
}

template <class Fn> static double time_min(cudaStream_t s, Fn launch, int reps) {
    double best = 1e30;
    for (int i = 0; i < reps + 1; ++i) {
        CK(cudaStreamSynchronize(s));
        const auto t0 = std::chrono::steady_clock::now();
        launch();
        CK(cudaStreamSynchronize(s));
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (i) best = std::min(best, us);
    }
    return best;
}

int main(int argc, char **argv) {
    const int RW = argc > 2 ? atoi(argv[1]) : 4, SL = argc > 2 ? atoi(argv[2]) : 8, SLF = 4;   // SLF: slices of the FITQ kernel
    const int K = 2048, G = K / 64, BMAX = 64;
    const int NBIG = 262144, NHOT = 32768;
    cudaStream_t s; CK(cudaStreamCreate(&s));
    Data d; d.N = NBIG; d.K = K; d.B = BMAX; d.G = G;
    d.code.resize((size_t)NBIG * K);
    for (size_t i = 0; i < d.code.size(); i += 4) { const uint32_t r = rnd(); d.code[i] = r & 15; d.code[i + 1] = (r >> 4) & 15; d.code[i + 2] = (r >> 8) & 15; d.code[i + 3] = (r >> 12) & 15; }
    d.x.resize((size_t)BMAX * K); d.S.resize((size_t)NBIG * G); d.Bi.resize((size_t)NBIG * G); d.srow.resize(NBIG);
    for (auto &v : d.x) v = bf16f(((int)(rnd() % 2001) - 1000) / 400.0f);
    for (auto &v : d.S) v = bf16f(0.002f + (rnd() % 100) * 1e-5f);
    for (auto &v : d.Bi) v = bf16f(-0.02f + (rnd() % 100) * 1e-5f);
    for (auto &v : d.srow) v = 0.01f + (rnd() % 100) * 1e-4f;
    // derived activations: bf16 fragment order, 8-bit per vector, 8-bit per group, nibble planes
    std::vector<uint16_t> xb((size_t)BMAX * K);
    std::vector<float> gsum((size_t)BMAX * G), xt_f((size_t)BMAX * 2), xt_q((size_t)BMAX * 2);
    d.xq.resize((size_t)BMAX * K); d.xqg.resize((size_t)BMAX * K); d.xs.resize(BMAX); d.xsg.resize((size_t)BMAX * G);
    std::vector<uint32_t> xnv((size_t)BMAX * G * 16), xng((size_t)BMAX * G * 16);
    for (int b = 0; b < BMAX; ++b) {
        const float *x = d.x.data() + (size_t)b * K;
        double tot = 0; float amax = 1e-8f;
        for (int i = 0; i < K; ++i) {
            const int j = i & 15, q = ((j & 6) << 1) | ((j & 8) >> 2) | (j & 1);
            xb[(size_t)b * K + (i & ~15) + q] = bfbits(x[i]);
            tot += x[i]; amax = std::max(amax, std::fabs(x[i]));
        }
        long qs = 0;
        for (int i = 0; i < K; ++i) { const int v = (int)std::lrint(x[i] * 127.0f / amax); d.xq[(size_t)b * K + i] = (int8_t)v; qs += v; }
        d.xs[b] = amax / 127.0f;
        xt_f[2 * b] = (float)tot; xt_f[2 * b + 1] = 1.0f;
        xt_q[2 * b] = (float)qs; xt_q[2 * b + 1] = d.xs[b];
        for (int grp = 0; grp < G; ++grp) {
            float gm = 1e-8f; double gsm = 0;
            for (int i = 0; i < 64; ++i) { gm = std::max(gm, std::fabs(x[grp * 64 + i])); gsm += x[grp * 64 + i]; }
            gsum[(size_t)b * G + grp] = (float)gsm; d.xsg[(size_t)b * G + grp] = gm / 127.0f;
            for (int i = 0; i < 64; ++i) d.xqg[(size_t)b * K + grp * 64 + i] = (int8_t)std::lrint(x[grp * 64 + i] * 127.0f / gm);
            for (int pl = 0; pl < 2; ++pl) {
                const int8_t *src = (pl ? d.xqg.data() : d.xq.data()) + (size_t)b * K + grp * 64;
                uint32_t *dst = (pl ? xng.data() : xnv.data()) + ((size_t)b * G + grp) * 16;
                for (int t = 0; t < 4; ++t) for (int h = 0; h < 2; ++h) for (int e = 0; e < 8; ++e) {
                    const int v = src[32 * h + 8 * t + e];
                    dst[t * 4 + h] |= (uint32_t)((v >> 4) & 15) << (4 * e);            // hi plane (signed nibble)
                    dst[t * 4 + 2 + h] |= (uint32_t)(v & 15) << (4 * e);               // lo plane (unsigned nibble)
                }
            }
        }
    }
    auto up = [&](const void *p, size_t n) { void *q; CK(cudaMalloc(&q, n)); CK(cudaMemcpy(q, p, n, cudaMemcpyHostToDevice)); return q; };
    const uint16_t *dxb = (const uint16_t *)up(xb.data(), xb.size() * 2);
    const uint32_t *dxnv = (const uint32_t *)up(xnv.data(), xnv.size() * 4), *dxng = (const uint32_t *)up(xng.data(), xng.size() * 4);
    const float *dgsum = (const float *)up(gsum.data(), gsum.size() * 4), *dxsg = (const float *)up(d.xsg.data(), d.xsg.size() * 4);
    const float *dxtf = (const float *)up(xt_f.data(), xt_f.size() * 4), *dxtq = (const float *)up(xt_q.data(), xt_q.size() * 4);
    const float *dsrow = (const float *)up(d.srow.data(), d.srow.size() * 4);
    const signed char *dx8 = (const signed char *)up(d.xq.data(), d.xq.size());
    float *dy; CK(cudaMalloc(&dy, (size_t)BMAX * NBIG * 4));
    std::vector<float> yh((size_t)BMAX * NBIG);
    const char *names[NFMT] = {"nib", "r4", "r3", "r2", "nib-i4", "r4-i4", "r3-i4", "r2-i4"};
    const float bpw[NFMT] = {4.5f, 4.0f, 3.0f, 2.0f, 4.5f, 4.0f, 3.0f, 2.0f};
    printf("K = %d, /16 layout %dx%d (row sets x slices per block), /128 layout 4 slices; us per pass and 1e12 weights/s (weights read and decoded, each used by all streams)\n", K, RW, SL);
    printf("big = %d rows (%.0f M weights, cold), hot = %d rows (in L2). nw = no weight loads, nt = no tensor products.\n", NBIG, NBIG * (double)K / 1e6, NHOT);
    printf("%-8s %5s %8s | %9s %9s %9s | %9s %9s %9s | %9s %9s | %9s %9s | %s\n", "format", "b/w", "streams", "big us", "Gw/s", "GB/s", "hot us", "Gw/s", "ns/kw", "hot nw", "hot nt", "max err", "ref max", "check");

#define LAUNCH(F, NO, X, Nn, nsg) { if (tallshape) k_tall<F, NO, X><<<(Nn / 128) * (nsg), SLF * 32, (size_t)SLF * 32 * 32 * NO * 4, s>>>( \
        dT, dxb, F == NIB_I4 ? dxng : dxnv, F == NIB_I4 ? dxsg : dgsum, dgsum, F >= NIB_I4 ? dxtq : dxtf, dsrow, dy, Nn, K, nsg, SLF); \
    else k_grp<F, NO, X><<<((Nn / 16 + RW - 1) / RW) * (nsg), RW * SL * 32, (size_t)RW * SL * 32 * 4 * NO * 4, s>>>( \
        dT, dxb, F == NIB_I4 ? dxng : dxnv, F == NIB_I4 ? dxsg : dgsum, dgsum, F >= NIB_I4 ? dxtq : dxtf, dsrow, dy, Nn, K, nsg, RW, SL); }
#define ROWS(F) { \
        std::vector<unsigned char> T = pack(d, F); \
        const unsigned char *dT = (const unsigned char *)up(T.data(), T.size()); \
        /* check: 64 rows, streams 0 .. 15 */ \
        LAUNCH(F, 2, 0, NHOT, 1); CK(cudaStreamSynchronize(s)); CK(cudaMemcpy(yh.data(), dy, (size_t)16 * NHOT * 4, cudaMemcpyDeviceToHost)); \
        double maxerr = 0, refmax = 0; \
        const int bits = (F == R3 || F == R3_I4) ? 3 : (F == R2 || F == R2_I4) ? 2 : 4; \
        for (int b = 0; b < 16; ++b) for (int r = 0; r < 64; ++r) { \
            double ref = 0; \
            if (F == NIB) { for (int grp = 0; grp < G; ++grp) { double sn = 0, sx = 0; for (int i = 0; i < 64; ++i) { const double xv = d.x[(size_t)b * K + grp * 64 + i]; sn += d.code[(size_t)r * K + grp * 64 + i] * xv; sx += xv; } \
                                ref += d.S[(size_t)r * G + grp] * sn + d.Bi[(size_t)r * G + grp] * sx; } } \
            else if (F == NIB_I4) { for (int grp = 0; grp < G; ++grp) { double sn = 0; for (int i = 0; i < 64; ++i) sn += d.code[(size_t)r * K + grp * 64 + i] * (double)d.xqg[(size_t)b * K + grp * 64 + i]; \
                                ref += d.S[(size_t)r * G + grp] * (double)d.xsg[(size_t)b * G + grp] * sn + d.Bi[(size_t)r * G + grp] * (double)gsum[(size_t)b * G + grp]; } } \
            else if (F < NIB_I4) { for (int i = 0; i < K; ++i) ref += ((d.code[(size_t)r * K + i] & ((1 << bits) - 1)) - CENTRE(F)) * (double)d.x[(size_t)b * K + i]; ref *= d.srow[r]; } \
            else { for (int i = 0; i < K; ++i) ref += ((d.code[(size_t)r * K + i] & ((1 << bits) - 1)) - CENTRE(F)) * (double)d.xq[(size_t)b * K + i]; ref *= (double)d.srow[r] * d.xs[b]; } \
            maxerr = std::max(maxerr, std::fabs(ref - yh[(size_t)b * NHOT + r])); refmax = std::max(refmax, std::fabs(ref)); } \
        for (int cfg = 0; cfg < 3; ++cfg) { \
            const int nsg = cfg == 2 ? 4 : 1, streams = cfg == 0 ? 8 : 16 * nsg; \
            double big, hot, nw, nt; \
            if (cfg == 0) { big = time_min(s, [&] { LAUNCH(F, 1, 0, NBIG, 1); }, 8); hot = time_min(s, [&] { LAUNCH(F, 1, 0, NHOT, 1); }, 20); nw = time_min(s, [&] { LAUNCH(F, 1, 1, NHOT, 1); }, 20); nt = time_min(s, [&] { LAUNCH(F, 1, 2, NHOT, 1); }, 20); } \
            else { big = time_min(s, [&] { LAUNCH(F, 2, 0, NBIG, nsg); }, 8); hot = time_min(s, [&] { LAUNCH(F, 2, 0, NHOT, nsg); }, 20); nw = time_min(s, [&] { LAUNCH(F, 2, 1, NHOT, nsg); }, 20); nt = time_min(s, [&] { LAUNCH(F, 2, 2, NHOT, nsg); }, 20); } \
            printf("%-8s %5.1f %8d | %9.0f %9.2f %9.1f | %9.1f %9.2f %9.2f | %9.1f %9.1f | %9.2e %9.2e | %s\n", (std::string(names[F]) + (tallshape ? "/128" : "/16")).c_str(), bpw[F], streams, big, NBIG * (double)K / big / 1e6, \
                   T.size() / big / 1e3, hot, NHOT * (double)K / hot / 1e6, hot * 1e6 / (NHOT * (double)K) , nw, nt, maxerr, refmax, maxerr <= 2e-4 * refmax + 1e-5 ? "ok" : "MISMATCH"); \
        } \
        CK(cudaFree((void *)dT)); }
    for (int tallshape = 0; tallshape < 2; ++tallshape) { ROWS(NIB) ROWS(R4) ROWS(R3) ROWS(R2) ROWS(NIB_I4) ROWS(R4_I4) ROWS(R3_I4) ROWS(R2_I4) }

    // 8-bit integer tensor cores, 128-row warp tile: FITQ streams (random words: every stream is legal, checked against
    // the spec decoder), plain 4-bit codes with a row scale, and today's model format with scale and bias per group.
    const signed char *dx8g = (const signed char *)up(d.xqg.data(), d.xqg.size());
#define FL(DEC, KS, W, NO, X, Nn, nsg) k_fitq<DEC, KS, W, NO, X><<<(Nn / 128) * (nsg), SLF * 32, (size_t)SLF * 32 * 32 * NO * 4, s>>>( \
        dT, DEC == 2 ? dx8g : dx8, dxsg, dgsum, dxtq, dsrow, dy, Nn, K, nsg, SLF)
#define FROWS(DEC, KS, W, name, bw) { \
        const int KT = K / 64, UW = (W / 4) * 128 + (DEC == 2 ? 128 : 0);   /* u32 words per warp tile */ \
        std::vector<uint32_t> T((size_t)(NBIG / 128) * KT * UW); \
        for (auto &v : T) v = rnd(); \
        if (DEC == 2) for (size_t u = 0; u < (size_t)(NBIG / 128) * KT; ++u) for (int e = 0; e < 128; ++e) \
            T[u * UW + (W / 4) * 128 + e] = (uint32_t)bfbits(0.002f + (rnd() % 100) * 1e-5f) | ((uint32_t)bfbits(-0.02f + (rnd() % 100) * 1e-5f) << 16); \
        const unsigned char *dT = (const unsigned char *)up(T.data(), T.size() * 4); \
        FL(DEC, KS, W, 2, 0, NHOT, 1); \
        CK(cudaStreamSynchronize(s)); CK(cudaMemcpy(yh.data(), dy, (size_t)16 * NHOT * 4, cudaMemcpyDeviceToHost)); \
        double maxerr = 0, refmax = 0; \
        std::vector<uint8_t> q((size_t)128 * K); \
        for (int g = 0; g < 8; ++g) for (int kt = 0; kt < KT; ++kt) for (int t = 0; t < 4; ++t) { \
            uint32_t w[W]; uint8_t tq[256]; \
            for (int c = 0; c < W / 4; ++c) memcpy(w + 4 * c, T.data() + (size_t)kt * UW + c * 128 + (g * 4 + t) * 4, 16); \
            if (DEC == 0) decode_tile(w, KS, W, tq); else for (int i = 0; i < 256; ++i) tq[i] = (w[i >> 3] >> (4 * (i & 7))) & 15; \
            for (int rr = 0; rr < 16; ++rr) for (int cc = 0; cc < 16; ++cc) q[(size_t)(16 * g + rr) * K + kt * 64 + 16 * t + cc] = tq[rr * 16 + cc]; } \
        for (int b = 0; b < 16; ++b) for (int r = 0; r < 128; ++r) { \
            double ref = 0; \
            if (DEC == 2) { \
                const int g = r / 16, rr = r % 16; \
                for (int kt = 0; kt < KT; ++kt) { \
                    const uint32_t v = T[(size_t)kt * UW + (W / 4) * 128 + g * 16 + rr]; \
                    uint32_t us = (v & 0xFFFFu) << 16, ub = (v >> 16) << 16; float fs, fb; memcpy(&fs, &us, 4); memcpy(&fb, &ub, 4); \
                    double sn = 0; for (int i = 0; i < 64; ++i) sn += q[(size_t)r * K + kt * 64 + i] * (double)d.xqg[(size_t)b * K + kt * 64 + i]; \
                    ref += fs * (double)d.xsg[(size_t)b * KT + kt] * sn + fb * (double)gsum[(size_t)b * KT + kt]; } \
            } else { \
                const double cen = DEC == 0 ? 32347.0 / 256.0 : 7.5; \
                for (int i = 0; i < K; ++i) ref += (q[(size_t)r * K + i] - cen) * (double)d.xq[(size_t)b * K + i]; \
                ref *= (double)d.srow[r] * d.xs[b]; } \
            maxerr = std::max(maxerr, std::fabs(ref - yh[(size_t)b * NHOT + r])); refmax = std::max(refmax, std::fabs(ref)); } \
        for (int cfg = 0; cfg < 3; ++cfg) { \
            const int nsg = cfg == 2 ? 4 : 1, streams = cfg == 0 ? 8 : 16 * nsg; \
            double big, hot, nw, nt; \
            if (cfg == 0) { big = time_min(s, [&] { FL(DEC, KS, W, 1, 0, NBIG, 1); }, 8); hot = time_min(s, [&] { FL(DEC, KS, W, 1, 0, NHOT, 1); }, 20); \
                            nw = time_min(s, [&] { FL(DEC, KS, W, 1, 1, NHOT, 1); }, 20); nt = time_min(s, [&] { FL(DEC, KS, W, 1, 2, NHOT, 1); }, 20); } \
            else { big = time_min(s, [&] { FL(DEC, KS, W, 2, 0, NBIG, nsg); }, 8); hot = time_min(s, [&] { FL(DEC, KS, W, 2, 0, NHOT, nsg); }, 20); \
                   nw = time_min(s, [&] { FL(DEC, KS, W, 2, 1, NHOT, nsg); }, 20); nt = time_min(s, [&] { FL(DEC, KS, W, 2, 2, NHOT, nsg); }, 20); } \
            printf("%-8s %5.1f %8d | %9.0f %9.2f %9.1f | %9.1f %9.2f %9.2f | %9.1f %9.1f | %9.2e %9.2e | %s\n", name, bw, streams, big, NBIG * (double)K / big / 1e6, \
                   T.size() * 4.0 / big / 1e3, hot, NHOT * (double)K / hot / 1e6, hot * 1e6 / (NHOT * (double)K), nw, nt, maxerr, refmax, maxerr <= 2e-4 * refmax + 1e-5 ? "ok" : "MISMATCH"); \
        } \
        CK(cudaFree((void *)dT)); }
    FROWS(2, 8, 32, "nib-i8/128", 4.5f) FROWS(1, 8, 32, "r4-i8/128", 4.0f) FROWS(0, 12, 24, "t3/128", 3.0f) FROWS(0, 8, 16, "t2/128", 2.0f)
    return 0;
}
