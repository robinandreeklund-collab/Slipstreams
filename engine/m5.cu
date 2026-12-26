// Slipstream on Mistral 5 Nano (95B parameters, 7B active), first version: the forward pass of tools/m5_ref.py, one
// stage per kernel, one token at a time, on the weights engine/pack_m5.py wrote. This version exists to be right and
// to be easy to compare: it writes the same tensors under the same names as the reference's --dump, and
// tools/compare_m5.py puts the two side by side, sublayer by sublayer. Nothing here is fast, and nothing is meant to be.
//
//   m5.exe <packed dir> --ids a,b,c [--greedy n] [--dump dir] [--all-logits]
//          [--no-bf16] [--no-act-quant] [--no-kv-quant] [--release dir] [--verify]
//
//   --ids          token ids, or @<file of ids>
//   --greedy n     continue with n greedy tokens (prints what the reference prints, so the two outputs can be diffed)
//   --one-pass      with --spec, read fresh text prompts of 64..384 tokens in one batch when they fit
//                   --batch-max (default 128). Other lengths keep the ordinary batch schedule.
//   --file-read     read ordered MXFP4 spans into pinned memory with buffered ReadFile
//   --file-order    read contiguous MXFP4 experts in shard order into their original slots
//   --split-refill  overlap W2 transfer with W1 on two-position MTP batches
//   --fixed-warmup   CLI only, with --sparse-prefill: capture graphs without adaptive cost calibration.
//   --sparse-prefill  CLI only, 2052..2560 tokens: four-row GPU masks after position 2048.
//                   Requires --file-read --split-refill and their normal dependencies.
//   --prefix-rows 1024|2048  optional grouped sparse CLI prefix, keeps --batch-max 512 for other batches.
//                   Reuses main-stream scratch. Larger prefixes require additional device memory.
//   --prefill-side  with --exact-tail --side-pick, overlap routed experts and mixer on wide text batches
//   --exact-tail    experimental --spec --batch-max 512 CLI text prefill up to 1280 tokens:
//                   preserve full chunks, combine the final 64..511 tokens into one pass.
//   --dump-only a,b  dump only these names (a long text is 13 GB otherwise)
//   --dump dir     the tensors of the pass over --ids as .npy, [tokens][...]; the greedy steps in dir\gen000, gen001, ...
//   --no-bf16, --no-act-quant, --no-kv-quant   the reference's three switches, to bisect a difference
//   --release dir  where the release's shards are (the routed experts are read from them); default: the directory the
//                  pack was made from, which the pack records
//   --expert-cache-gb g  how much of the card the routed experts may take (default: what is free less 2 GB, and never
//                  so much that less than ENGINE_MEMFLOOR MB, 2600, of the card is unused by all programs together; 0: none,
//                  every chosen expert is copied from the release's files, as the first version did)
//   --lock-experts   a page-locked copy in host memory of every routed expert (48 GB), read at the start
//   --expert-use f   a record of how often each expert is chosen: read to fill the card at the start, written at the end
//   --no-graphs    launch every kernel by itself (as when tensors are dumped or stages timed)
//   --bench        after the prompt: each kind of kernel timed by itself, then stop
//   --host-time    a token's time seen from the host, and how many layers of a token brought an expert
//   --time         where the time of a token goes, by stage (each stage then waits for the card)
//   --verify       CRC-32 of every blob of m5.bin before it is used
//
// Build, with the model's sizes from <packed dir>\m5-dims.txt (the defaults below are the released model):
//
//   set /p DIMS=<packed\m5-dims.txt
//   nvcc -O3 -std=c++17 -arch=sm_120 -fmad=false %DIMS% -I engine -o engine\m5.exe engine\m5.cu
//
// -fmad=false is part of the arithmetic, not a preference: with it off nvcc contracts a * b + c into one fused
// operation, and the residual write, the convolution and the delta rule would round differently from the reference.
// The engine tests this when it starts and refuses to run a build that contracts.
//
// HOW CLOSE TO THE REFERENCE. The reference is float32 on the CPU. Three kinds of arithmetic:
//   exact       every rounding to a grid (BF16, E4M3, the power-of-two scales) and every elementwise float32 step
//               (products with the residual factors, the convolution taps, the delta rule's update, the clamp and the
//               square) is done as the reference does it, in the same order: the same input gives the same bits.
//   sums        a dot product or a sum of squares cannot be made to round like a BLAS on another machine. They are
//               accumulated in double here and rounded to float32 once, so the result is the correctly rounded sum (to
//               a double rounding) and the distance to the reference is the reference's own rounding alone.
//   functions   exp, tanh and log1p are evaluated in double and rounded; sigmoid and SiLU are built from exp the way
//               PyTorch builds them (1 / (1 + exp(-x)), x / (1 + exp(-x))), rsqrt is 1 / sqrt in float32. On a few
//               values these are PyTorch's bits; on a long vector PyTorch's vectorised exp is not correctly rounded
//               and about 4 % of the sigmoids differ in the last bit (measured on torch 2.15, AVX-512).
// A difference of one unit in the last place before a rounding to BF16 or to E4M3 is usually rounded away and
// sometimes becomes one step of that grid; tools/compare_m5.py reports both the distance and the number of codes
// that differ.
//
// WHAT IS NOT HERE YET. The routed experts stay in the release's shards (49.6 GB); the experts a token routes to are
// copied to the card when the token needs them (expert_to_card). The cache of resident experts and the path that
// multiplies the rare ones on the host come later and replace that one function. The drafter (mtp_*) is not run.
// The key/value cache holds decoded floats, not the E4M3 bytes; the values are the same.
#include <cuda_runtime.h>
#ifdef M5_NSYS_VERIFY
#include <cuda_profiler_api.h>
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <nvml.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <functional>
#include <thread>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <string>
#include <vector>
#include "json.h"
#include "copy_draft.cuh"
#include "periodic_draft.h"
#include "m5_context_limit.h"
#include "m5_expert_budget.h"
#include "periodic_brake.h"
#include "m5_reasoning_prices.h"
#include "m5_kv_format.h"
#include "m5_expert_ranges.h"
#include "m5_score_layout.h"
#include "m5_wide_tiles.h"
#include "m5_prefill_plan.h"
#include "m5_pack_read.h"
#include "m5_load_workers.h"
#ifdef M5_ROW2_RESIDENT
#include "m5_scale_row2.h"
#include "m5_row2_prepare.h"
#include "m5_load_overlap.h"
#if defined(M5_NO_MAIN) && !defined(M5_ROW2_RESIDENT_SERVER)
#error M5_ROW2_RESIDENT is supported only by m5.cu and serve_m5.cu
#endif
#endif
#include "m5_history_snap.h"
#include "m5_state_snap.h"

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error: %s (line %d)\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

// The released model. A pack's m5-dims.txt overrides all of them (the tiny release of tools/m5_tiny.py has its own).
#ifndef M5_DIM
#define M5_DIM 3072
#define M5_V 262144
#define M5_STREAMS 3
#define M5_GH 24
#define M5_GK 128
#define M5_GV 64
#define M5_GHH 3
#define M5_CONV 4
#define M5_QH 16
#define M5_HD 256
#define M5_IH 4
#define M5_ID 128
#define M5_TOPK 2048
#define M5_FF 12288
#define M5_E 512
#define M5_EK 10
#define M5_EH 4096
#define M5_EL 768
#define M5_SH 4096
#define M5_EPS 1e-05
#define M5_IEPS 1e-06
#define M5_ESCALE 3.16
#define M5_CLAMP 16.0
#define M5_FORGET 0.1
#endif

namespace m5 {
constexpr int nD = M5_DIM, nV = M5_V, nS = M5_STREAMS;
constexpr int gH = M5_GH, gK = M5_GK, gV = M5_GV, gHH = M5_GHH, gCONV = M5_CONV;
constexpr int gQ = gH * gK, gKK = gH * gHH * gK, gVV = gH * gHH * gV, gC = gQ + gKK + gVV, gOUT = gH * gV;   // the convolution runs over q | k | v
constexpr int aQH = M5_QH, aHD = M5_HD, aOUT = aQH * aHD, aKVG = 128;        // one key/value scale per 128 values
constexpr int iH = M5_IH, iD = M5_ID, aTOPK = M5_TOPK;
constexpr int fFF = M5_FF, mE = M5_E, mEK = M5_EK, mEH = M5_EH, mEL = M5_EL, mSH = M5_SH;
constexpr float eps = (float)M5_EPS, ieps = (float)M5_IEPS, clampc = (float)M5_CLAMP;
// One routed expert on the card: w1 codes [EH][EL / 2], w1 scales [EH][EL / 32], w2 codes [EL][EH / 2], w2 scales [EL][EH / 32].
constexpr size_t e1c = (size_t)mEH * mEL / 2, e1s_raw = (size_t)mEH * mEL / 32, e2c = (size_t)mEL * mEH / 2, e2s_raw = (size_t)mEL * mEH / 32;
#ifdef M5_ROW2_RESIDENT
static_assert(mEH == 4096 && mEL == 768 && mE == 512, "row2 requires the released expert dimensions");
constexpr size_t e1s = m5_row2_scale_plane_bytes(mEH,mEL), e2s = e1s;
static_assert(e1s == 28672 && e1c + e1s + e2c + e2s == 3203072, "row2 expert stride");
// Set once before any product launch or graph capture, immutable afterwards.
__constant__ const uint8_t *g_row2_exceptions;
#else
constexpr size_t e1s = e1s_raw, e2s = e2s_raw;
#endif
constexpr size_t eBYTES = e1c + e1s + e2c + e2s;
constexpr int bB = 512, bDEF = 128;                           // the most positions of a prompt read in one batch (--batch-max), and without the switch
constexpr int BT = 256;                                      // threads of a kernel that is one block per vector, row or head
static_assert(nD % 32 == 0 && aOUT % 32 == 0 && fFF % 32 == 0 && mEH % 32 == 0 && mEL % 32 == 0 && mSH % 32 == 0, "activations are quantised in blocks of 32");
static_assert(32 % iH == 0 && BT % iH == 0 && aKVG % 32 == 0 && iD % 32 == 0 && aKVG <= 256 && iD <= 256, "a warp a group of 256 values at most, an indexer's heads within a warp");
static_assert(aHD % aKVG == 0 && gCONV >= 2 && mEK <= mE && nS >= 1, "key/value groups of 128, a convolution with a history");

// ---------------------------------------------------------------- number formats
__host__ __device__ inline uint32_t fbits(float f) {
#ifdef __CUDA_ARCH__
    return __float_as_uint(f);
#else
    uint32_t u; memcpy(&u, &f, 4); return u;
#endif
}
__host__ __device__ inline float bitsf(uint32_t u) {
#ifdef __CUDA_ARCH__
    return __uint_as_float(u);
#else
    float f; memcpy(&f, &u, 4); return f;
#endif
}
// Nearest BF16 value, ties to even: BF16 is the top 16 bits of a float32, so the rounding is one addition on the bit
// pattern (a carry out of the mantissa moves to the next exponent, which is the right value). on = 0: no rounding
// (--no-bf16).
__host__ __device__ inline float bf16r(float x, int on) {
    if (!on) return x;
    uint32_t u = fbits(x);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return bitsf(u & 0xFFFF0000u);
}
// Nearest E4M3 value, ties to even, saturating at +-448 (tools/m5_ref.py e4m3_round, line for line): in [2^e, 2^(e+1))
// the step is 2^(e-3), below 2^-6 it is 2^-9. frexp's exponent is one more than floor(log2 |x|). The division by a
// power of two is exact and rintf rounds half to even.
__device__ __forceinline__ float e4m3_rne(float x) {
    x = fminf(fmaxf(x, -448.0f), 448.0f);
    int e; (void)frexpf(fabsf(x), &e);
    const int s = e - 4 > -9 ? e - 4 : -9;
    const float step = ldexpf(1.0f, s);
    return rintf(x / step) * step;
}
// The value of an E4M3 byte: sign, 4 exponent bits (bias 7), 3 mantissa bits; exponent 0 is subnormal (steps of 2^-9).
__device__ __forceinline__ float e4m3_bits(uint32_t b) {       // the bits of the float32 are put together: (1 + m / 8) 2^(e - 7), or m 2^-9 when e is 0
    const uint32_t e = (b >> 3) & 15u, m = b & 7u;
    const uint32_t n = e ? ((e + 120u) << 23) | (m << 20) : fbits((float)m * bitsf((127u - 9u) << 23));
    return bitsf(n | ((b & 0x80u) << 24));
}
#ifdef M5_LIFT_WEIGHTS
// Lift the exponent and mantissa into binary32, then shift the bias.
// The product must preserve subnormals even when the caller uses FTZ.
__device__ __forceinline__ float lift_bits(uint32_t bits, uint32_t bias) {
    float out;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(out) : "f"(bitsf(bits)), "f"(bitsf((127u + bias) << 23)));
    return out;
}
#endif
// -DM5_E4TAB: the 256 values from a table on the card, filled at the start by e4m3_bits itself: the same floats, one load
// in place of the bit work.
#ifdef M5_E4TAB
__device__ float e4tab[256];
__device__ __forceinline__ float e4m3_val(uint32_t b) { return e4tab[b & 255u]; }
__global__ void k_e4tab() { e4tab[threadIdx.x] = e4m3_bits(threadIdx.x); }
#elif defined(M5_LIFT_WEIGHTS)
__device__ __forceinline__ float e4m3_val(uint32_t b) {
    return lift_bits(((b & 127u) << 20) | ((b & 128u) << 24), 120u);
}
#else
__device__ __forceinline__ float e4m3_val(uint32_t b) { return e4m3_bits(b); }
#endif
// An E8M0 scale byte is the float32 exponent field of the power of two it stands for: 2^(byte - 127), byte 1 .. 254.
__device__ __forceinline__ float e8m0_val(uint32_t b) { return bitsf(b << 23); }
// FP4 E2M1 by code, bit 3 is the sign.
// The eight magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6 are doubled in the hex digits of one constant: a table in a register, where
// an array would be written to the thread's local memory at every call.
__device__ __forceinline__ float e2m1_reference(uint32_t c) {
    const float v = (float)((0xC8643210u >> ((c & 7u) * 4u)) & 15u) * 0.5f;
    return bitsf(fbits(v) | ((c & 8u) << 28));
}
__device__ __forceinline__ float e2m1_val(uint32_t c) {
#ifdef M5_LIFT_WEIGHTS
    return lift_bits(((c & 7u) << 22) | ((c & 8u) << 28), 126u);
#else
    return e2m1_reference(c);
#endif
}
#ifdef M5_LIFT_WEIGHTS
// Verify every byte and nibble, including signed zeros and subnormals.
__global__ void k_lift_check(unsigned *bad) {
    const unsigned i = threadIdx.x;
    if (fbits(e4m3_val(i)) != fbits(e4m3_bits(i)) ||
        fbits(e2m1_val(i)) != fbits(e2m1_reference(i))) atomicAdd(bad, 1u);
}
#endif
// PyTorch's float32 sigmoid and SiLU on the CPU are 1 / (1 + exp(-x)) and x / (1 + exp(-x)); exp is taken in double
// and rounded, the additions and divisions are float32 as there.
__host__ __device__ inline float sigm(float x) { return 1.0f / (1.0f + (float)exp(-(double)x)); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + (float)exp(-(double)x)); }

// The sum of v over the block, in double, the same for every thread. sh: [blockDim.x].
// A block's sum by a tree (the warp's 32 by shuffles, then the warps' sums in order). -DM5_CHAIN_SUMS: one chain of
// blockDim additions that every thread walks, the form up to step 18 (a layer norm 34.5 us against 9.5). The two orders
// give sums that may differ in the last bit, so the builds are judged against each other by the measure of likeness,
// not by their bits (MISTRAL5.md, step 19). The block's size divides by 32.
template <class T> __device__ __forceinline__ T tree_sum(T v, T *sh) {
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);   // every lane has the warp's sum, the same bits
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
    __syncthreads();
    T s = 0;
    for (unsigned i = 0; i < blockDim.x / 32; ++i) s += sh[i];
    __syncthreads();
    return s;
}
__device__ double block_sum(double v, double *sh) {
#ifndef M5_CHAIN_SUMS
    return tree_sum<double>(v, sh);
#endif
    sh[threadIdx.x] = v;
    __syncthreads();
    double s = 0;
    for (unsigned i = 0; i < blockDim.x; ++i) s += sh[i];
    __syncthreads();                                         // sh is free again
    return s;
}

// The sums of products and of squares are in double unless the build says -DM5_FLOAT_SUMS: double is the form that compares with the
// reference to the last bits with the rounding off; float32 is many times faster on this card and is what a build that
// is meant to be used takes. With float32 each thread sums its own strided columns and the threads' sums are added in
// index order, so the result is the same on every run.
#ifdef M5_FLOAT_SUMS
typedef float lin_t;
#else
typedef double lin_t;
#endif
template <class T> __device__ T block_sum_t(T v, T *sh) {
#ifndef M5_CHAIN_SUMS
    return tree_sum<T>(v, sh);
#endif
    sh[threadIdx.x] = v;
    __syncthreads();
    T s = 0;
    for (unsigned i = 0; i < blockDim.x; ++i) s += sh[i];
    __syncthreads();
    return s;
}
struct FS { float v[nS]; };                                  // one factor per residual stream

// ---------------------------------------------------------------- kernels: the wide residual and the norms
// Is a * b + c two operations here? With contraction it is one, and the result is 2^-11 + 2^-24 instead of 2^-11.
__global__ void k_fmad(const float *v, float *o) { o[0] = v[0] * v[1] + v[2]; }

// mix = sum_s stream_s * factor_s, the streams in order, each product rounded to float32 before the sum.
__global__ void k_read(const float *st, FS f, float *y) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= nD) return;
    st += (size_t)blockIdx.y * nS * nD; y += (size_t)blockIdx.y * nD;   // a position of a batch
    float a = st[i] * f.v[0];
    for (int s = 1; s < nS; ++s) a = a + st[(size_t)s * nD + i] * f.v[s];
    y[i] = a;
}
// k_read and k_rms of one position in one launch, one block: the same operations in the same order (--no-merge: two).
__global__ void k_read_rms(const float *st, FS f, const float *w, float *y, float e, int bf) {
    __shared__ lin_t sh[BT];
    const int t = threadIdx.x, bd = blockDim.x;
    lin_t a = 0;
    for (int i = t; i < nD; i += bd) {
        float m = st[i] * f.v[0];
        for (int s = 1; s < nS; ++s) m = m + st[(size_t)s * nD + i] * f.v[s];
        y[i] = m;
        const lin_t v = bf16r(m, bf); a += v * v;
    }
    a = block_sum_t<lin_t>(a, sh);
    const float r = 1.0f / sqrtf((float)(a / nD) + e);
    for (int i = t; i < nD; i += bd) { const float v = bf16r(y[i], bf); y[i] = bf16r(v * r * w[i], bf); }
}
// stream_s <- R(update * write_s + stream_s * retention_s): the same update into every stream.
__global__ void k_write(float *st, const float *u, FS wr, FS ret, int bf) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= nD) return;
    st += (size_t)blockIdx.y * nS * nD; u += (size_t)blockIdx.y * nD;
    for (int s = 0; s < nS; ++s) { float *p = st + (size_t)s * nD + i; *p = bf16r(u[i] * wr.v[s] + *p * ret.v[s], bf); }
}
// y = R(R(x) * rsqrt(mean(R(x)^2) + eps) * w). One block. x may be y.
__global__ void k_rms(const float *x, const float *w, float *y, int n, float e, int bf) {
    __shared__ lin_t sh[BT];
    const int t = threadIdx.x, bd = blockDim.x;
    x += (size_t)blockIdx.x * n; y += (size_t)blockIdx.x * n;   // a block a position
    lin_t a = 0;
    for (int i = t; i < n; i += bd) { const lin_t v = bf16r(x[i], bf); a += v * v; }
    a = block_sum_t<lin_t>(a, sh);
    const float r = 1.0f / sqrtf((float)(a / n) + e);
    for (int i = t; i < n; i += bd) { const float v = bf16r(x[i], bf); y[i] = bf16r(v * r * w[i], bf); }
}
// One residual step in one launch (--step): the write that is waiting (the update u into every stream, k_write's
// operations), then one or two reads of the streams as they are after it, each through its norm (k_read's and k_rms's
// operations). One block of ST threads, a thread nD / ST values, so that the loads and stores of the 3,072 values go
// side by side. The norm's sum of squares is k_rms's to the bit: the squares lie in shared memory, the first BT threads
// each add those of the values k_rms's thread t added, in its order (t, t + BT, ..), and those BT sums are added as
// block_sum_t adds them in a block of BT threads.
constexpr int ST = 1024, SE = (nD + ST - 1) / ST;
struct StepArg { const float *u; FS wr, ret; int nr; FS f[2]; const float *w[2]; float *y[2]; };
__global__ void k_step(float *st, StepArg a, float e, int bf) {
    __shared__ lin_t sq[nD]; __shared__ lin_t sh[BT]; __shared__ float rr;
    const int t = threadIdx.x;
    float m[2][SE];
    for (int i = t, k = 0; i < nD; i += ST, ++k) {
        float p[nS];
        for (int s = 0; s < nS; ++s) {
            p[s] = st[(size_t)s * nD + i];
            if (a.u) { p[s] = bf16r(a.u[i] * a.wr.v[s] + p[s] * a.ret.v[s], bf); st[(size_t)s * nD + i] = p[s]; }
        }
        for (int q = 0; q < a.nr; ++q) { float v = p[0] * a.f[q].v[0]; for (int s = 1; s < nS; ++s) v = v + p[s] * a.f[q].v[s]; m[q][k] = v; }
    }
    for (int q = 0; q < a.nr; ++q) {
        for (int i = t, k = 0; i < nD; i += ST, ++k) { const lin_t v = bf16r(m[q][k], bf); sq[i] = v * v; }
        __syncthreads();
        if (t < BT) {                                        // whole warps: the first BT / 32
            lin_t c = 0;
            for (int i = t; i < nD; i += BT) c += sq[i];
#ifndef M5_CHAIN_SUMS
            for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
            if ((t & 31) == 0) sh[t >> 5] = c;
#else
            sh[t] = c;
#endif
        }
        __syncthreads();
        if (t == 0) {
            lin_t tot = 0;
#ifndef M5_CHAIN_SUMS
            for (int i = 0; i < BT / 32; ++i) tot += sh[i];
#else
            for (int i = 0; i < BT; ++i) tot += sh[i];
#endif
            rr = 1.0f / sqrtf((float)(tot / nD) + e);
        }
        __syncthreads();
        const float r = rr; const float *w = a.w[q]; float *y = a.y[q];
        for (int i = t, k = 0; i < nD; i += ST, ++k) { const float v = bf16r(m[q][k], bf); y[i] = bf16r(v * r * w[i], bf); }
    }
}
// y = R(LayerNorm(x; w, b)), the variance over all n values. One block. x may be y. The moments are taken in double
// and rounded once; the values are then ((x - mean) * rstd) * w + b in float32, the form that came closest to
// PyTorch's CPU kernel when tried against it (6 % of the values one unit in the last place away; it is not exact).
__global__ void k_lnorm(const float *x, const float *w, const float *b, float *y, int n, float e, int bf) {
    __shared__ double sh[BT];
    const int t = threadIdx.x, bd = blockDim.x;
    x += (size_t)blockIdx.x * n; y += (size_t)blockIdx.x * n;   // a block a position
    double a = 0;
    for (int i = t; i < n; i += bd) a += (double)x[i];
    const double mean = block_sum(a, sh) / n;
    a = 0;
    for (int i = t; i < n; i += bd) { const double d = (double)x[i] - mean; a += d * d; }
    const double var = block_sum(a, sh) / n;
    const float mf = (float)mean, rs = (float)(1.0 / sqrt(var + (double)e));
    for (int i = t; i < n; i += bd) y[i] = bf16r((x[i] - mf) * rs * w[i] + b[i], bf);
}

// ---------------------------------------------------------------- kernels: quantisers
// MXFP8 "dynamic": per 32 values amax, scale = 2^ceil(log2(amax / 448)), y = E4M3(x / scale) * scale; a block of zeros
// stays zeros (tools/m5_ref.py mxfp8_dynamic). amax * (1 / 448) is a float32 product with the float32 nearest to
// 1 / 448 (0x3b124925). One thread per block of 32. x may be y.
// A warp a block of 32 values, a lane a value.
__global__ void k_mxfp8(const float *x, float *y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;   // n divides by 32: a whole warp
    const float v = x[i];
    float amax = fabsf(v);
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    if (!(amax > 0)) { y[i] = 0; return; }
    const float pp = amax * bitsf(0x3b124925u);
    int e; const float m = frexpf(pp, &e);
    int ex = m > 0.5f ? e : e - 1;
    ex = ex < -127 ? -127 : ex > 127 ? 127 : ex;
    const float sc = ldexpf(1.0f, ex);
    y[i] = e4m3_rne(v / sc) * sc;
}
// FP8 with one power-of-two scale per `group` values (key/value cache, indexer): scale = amax / 448 rounded up to a
// power of two, q = E4M3(x / scale) (tools/m5_ref.py pow2_group_fp8). scaled: write q * scale, else q. sc: the scales,
// or null. A warp per group (launch with gridw(groups)). x may be q.
// posp: the result is the row *posp of q (rows of n values), the token's place in a store of keys or values; the position
// is read from the card so that the launch is the same for every token.
// rown: the length of a row of q when x holds several positions' rows one after another (n is then all of them).
template<bool Packed> __device__ __forceinline__ void pow2fp8(const float *x, float *q, float *sc, int n, int group, int scaled, const int *posp, int rown,
                                                             uint8_t *codes, float *scales) {
    // A warp a group, a lane every 32nd value of it (group divides by 32): the largest magnitude is the same whatever
    // the order it is found in, and each value is then quantised by itself, so the values are those of a thread a group.
    const int g = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (g * group >= n) return;   // a whole warp
    const size_t offset = posp ? (size_t)*posp * (rown ? rown : n) : 0;
    const float *p = x + (size_t)g * group;
    float amax = 0, pv[8];                                   // group <= 256
    for (int i = lane, k = 0; i < group; i += 32, ++k) { pv[k] = p[i]; amax = fmaxf(amax, fabsf(pv[k])); }
    for (int w = 16; w; w >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, w));
    float s = amax / 448.0f;
    int e; const float m = frexpf(s, &e);
    if (m != 0.5f) s = ldexpf(1.0f, e);
    if (!(amax > 0)) s = 0;
    const float inv = s > 0 ? 1.0f / s : 0.0f;
    for (int i = lane, k = 0; i < group; i += 32, ++k) {
        const float v = e4m3_rne(pv[k] * inv);
        if constexpr (Packed) codes[offset + (size_t)g * group + i] = m5_kv_e4m3_code(fbits(v));
        else q[offset + (size_t)g * group + i] = scaled ? v * s : v;
    }
    if constexpr (Packed) { if (lane == 0) scales[offset / group + g] = s; }
    else if (sc && lane == 0) sc[g] = s;
}
__global__ void k_pow2fp8(const float *x, float *q, float *sc, int n, int group, int scaled, const int *posp, int rown = 0) {
    pow2fp8<false>(x, q, sc, n, group, scaled, posp, rown, nullptr, nullptr);
}
// The identical rounding stores the code and the original float32 scale
// separately. A later float32 decode must multiply those same operands.
__global__ void k_pack_pow2fp8(const float *x, uint8_t *codes, float *scales, int n, int group, const int *posp, int rown = 0) {
    pow2fp8<true>(x, nullptr, nullptr, n, group, 1, posp, rown, codes, scales);
}
__device__ __forceinline__ float kv_fp8_value(const uint8_t *codes, const float *scales, size_t i, int group) {
    return bitsf(m5_kv_e4m3_bits(codes[i])) * scales[i / group];
}
// The unquantized drafter matrix products are already rounded to BF16.
// A packed write must never silently discard unexpected low bits.
__global__ void k_pack_bf16(const float *x, uint16_t *words, size_t n, const int *posp, int rown) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const uint32_t bits = fbits(x[i]);
    if (bits & 0xffffu) asm volatile("trap;");
    words[(posp ? (size_t)*posp * rown : 0) + i] = (uint16_t)(bits >> 16);
}
// Diagnostic only. Exhaust all finite codes, all positive float32 powers of
// two (including subnormals) and the all-zero group scale.
__global__ void k_kv_code_check(unsigned *bad) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x, scale_index = i >> 8, code = i & 255u;
    if (scale_index >= 278 || (code & 127u) == 127u) return;
    const int exponent = (int)scale_index - 150;
    const float scale = !scale_index ? 0.0f : exponent < -126 ? bitsf(1u << (exponent + 149)) : bitsf((uint32_t)(exponent + 127) << 23);
    const float rounded = e4m3_bits(code);
    const uint8_t packed = m5_kv_e4m3_code(fbits(rounded));
    if (packed != code || fbits(rounded) != m5_kv_e4m3_bits(packed) ||
        fbits(rounded * scale) != fbits(bitsf(m5_kv_e4m3_bits(packed)) * scale)) atomicAdd(bad, 1u);
}
__global__ void k_kv_test_input(float *x, int n) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < (unsigned)n) x[i] = bitsf(i << 16);    // every BF16 bit pattern
}
__global__ void k_kv_storage_check(const float *reference, const uint8_t *codes, const float *scales,
                                   size_t total, size_t first, size_t last, int group, unsigned *bad) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    if (i >= first && i < last) {
        if (fbits(reference[i]) != fbits(kv_fp8_value(codes, scales, i, group))) atomicAdd(bad, 1u);
    } else if (fbits(reference[i]) != 0xa5a5a5a5u || codes[i] != 0xa5u ||
               (i % group == 0 && fbits(scales[i / group]) != 0xa5a5a5a5u)) atomicAdd(bad, 1u);
}

// ---------------------------------------------------------------- kernels: the matrix product
// y = W x for a weight in its stored form, one block per output row, the row's products summed in double.
//   W_BF16   [rows][cols] BF16 bit patterns
//   W_E4M3   [rows][cols] E4M3 bytes, SC [rows][cols / 32] E8M0 bytes: an FP8 linear
//   W_MXFP4  [rows][cols / 2] two E2M1 codes per byte, the even column in the low nibble, SC [rows][cols / 32] E8M0
// A weight is code * scale, exact in float32; a product of two float32 is exact in double.
//   W_I8     [rows][cols] whole numbers of 8 bits, SC [rows][cols / 32] float32: an experiment (--gdp-i8, --head-i8), made
//            on the card at the start from a BF16 weight; a weight is (float32) code * scale
enum { W_BF16 = 1, W_E4M3 = 3, W_MXFP4 = 5, W_I8 = 7 };
// A BF16 weight as whole numbers of 8 bits with a scale of its own per 32 columns: scale = amax / 127 (1 for a group of
// zeros), code = the nearest whole number to value / scale, ties to even, within -127 .. 127; tools/m5_ref.py requantize
// "i8", operation for operation. One thread per group.
__global__ void k_i8pack(const uint16_t *bf, int8_t *q, float *sc, size_t groups) {
    const size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (g >= groups) return;
    const uint16_t *p = bf + g * 32; float amax = 0;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(bitsf((uint32_t)p[i] << 16)));
    const float s = amax > 0 ? amax / 127.0f : 1.0f;
    for (int i = 0; i < 32; ++i) { float v = rintf(bitsf((uint32_t)p[i] << 16) / s); v = v > 127.0f ? 127.0f : v < -127.0f ? -127.0f : v; q[g * 32 + i] = (int8_t)v; }
    sc[g] = s;
}
// A warp a row, eight rows a block. A thread takes words of the row: four E4M3 weights or FP4 bytes in a 32-bit word,
// four BF16 weights in a 64-bit one, the four inputs beside them in one load; lane l has the words l, l + 32, ...
// A row's sum is the 32 lanes' sums added pairwise by a fixed tree.
template <class T> __device__ __forceinline__ T warp_sum(T a) {
    for (int o = 16; o; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
    return a;
}
#ifndef M5_AHEAD
#define M5_AHEAD 24
// the copy's starting acceptance by match length (set from a measurement, see spec_reset)
#ifndef CPQ0_A
#define CPQ0_A 0.514
#define CPQ0_B 0.691
#define CPQ0_C 0.514
#define CPQ0_D 0.600
#endif
#endif
#ifndef M5_LT
#define M5_LT 256
#endif
constexpr int LT = M5_LT;                                    // threads a block of a product of one position: a warp a row
__device__ __forceinline__ lin_t lin_row(int kind, const uint8_t *W, const uint8_t *SC, int r, int cols, const float *x, int lane) {
    lin_t a = 0;
    if (kind == W_BF16) {
        const unsigned long long *w = (const unsigned long long *)(W + (size_t)r * cols * 2);
        for (int g = lane; g < cols / 4; g += 32) {
            const unsigned long long q = w[g]; const float4 v = ((const float4 *)x)[g];
            a += (lin_t)bitsf((uint32_t)(q & 0xFFFFu) << 16) * (lin_t)v.x;
            a += (lin_t)bitsf((uint32_t)((q >> 16) & 0xFFFFu) << 16) * (lin_t)v.y;
            a += (lin_t)bitsf((uint32_t)((q >> 32) & 0xFFFFu) << 16) * (lin_t)v.z;
            a += (lin_t)bitsf((uint32_t)(q >> 48) << 16) * (lin_t)v.w;
        }
    } else if (kind == W_E4M3) {
        const uint32_t *w = (const uint32_t *)(W + (size_t)r * cols); const uint8_t *s = SC + (size_t)r * (cols / 32);
#ifdef M5_AHEAD_ON
        for (int g0 = lane; g0 < cols / 4; g0 += 32 * M5_AHEAD) {
            uint32_t qq[M5_AHEAD]; uint8_t ss[M5_AHEAD]; int n = 0;
            for (int g = g0; g < cols / 4 && n < M5_AHEAD; g += 32, ++n) { qq[n] = w[g]; ss[n] = s[g >> 3]; }
            for (int i = 0; i < n; ++i) {
                const uint32_t q = qq[i]; const float4 v = ((const float4 *)x)[g0 + 32 * i]; const float sc = e8m0_val(ss[i]);
                a += (lin_t)(e4m3_val(q & 255u) * sc) * (lin_t)v.x;
                a += (lin_t)(e4m3_val((q >> 8) & 255u) * sc) * (lin_t)v.y;
                a += (lin_t)(e4m3_val((q >> 16) & 255u) * sc) * (lin_t)v.z;
                a += (lin_t)(e4m3_val(q >> 24) * sc) * (lin_t)v.w;
            }
        }
#else
        for (int g = lane; g < cols / 4; g += 32) {
            const uint32_t q = w[g]; const float4 v = ((const float4 *)x)[g]; const float sc = e8m0_val(s[g >> 3]);
            a += (lin_t)(e4m3_val(q & 255u) * sc) * (lin_t)v.x;
            a += (lin_t)(e4m3_val((q >> 8) & 255u) * sc) * (lin_t)v.y;
            a += (lin_t)(e4m3_val((q >> 16) & 255u) * sc) * (lin_t)v.z;
            a += (lin_t)(e4m3_val(q >> 24) * sc) * (lin_t)v.w;
        }
#endif
    } else if (kind == W_I8) {
        const uint32_t *w = (const uint32_t *)(W + (size_t)r * cols); const float *s = (const float *)SC + (size_t)r * (cols / 32);
#ifdef M5_AHEAD_ON
        // -DM5_AHEAD_ON, MEASURED SLOWER and off: the head 0.82 -> 1.87 ms, the GDP products 2.05 -> 2.44 ms.
        // The same words in the same order, but a lane asks for M5_AHEAD of its words and their scales before it
        // multiplies the first: the loads are in the air together where one at a time left the memory waiting.
        for (int g0 = lane; g0 < cols / 4; g0 += 32 * M5_AHEAD) {
            uint32_t qq[M5_AHEAD]; float ss[M5_AHEAD]; int n = 0;
            for (int g = g0; g < cols / 4 && n < M5_AHEAD; g += 32, ++n) { qq[n] = w[g]; ss[n] = s[g >> 3]; }
            for (int i = 0; i < n; ++i) {
                const uint32_t q = qq[i]; const float4 v = ((const float4 *)x)[g0 + 32 * i]; const float sc = ss[i];
                a += (lin_t)((float)(signed char)(q & 255u) * sc) * (lin_t)v.x;
                a += (lin_t)((float)(signed char)((q >> 8) & 255u) * sc) * (lin_t)v.y;
                a += (lin_t)((float)(signed char)((q >> 16) & 255u) * sc) * (lin_t)v.z;
                a += (lin_t)((float)(signed char)(q >> 24) * sc) * (lin_t)v.w;
            }
        }
#else
        for (int g = lane; g < cols / 4; g += 32) {
            const uint32_t q = w[g]; const float4 v = ((const float4 *)x)[g]; const float sc = s[g >> 3];
            a += (lin_t)((float)(signed char)(q & 255u) * sc) * (lin_t)v.x;
            a += (lin_t)((float)(signed char)((q >> 8) & 255u) * sc) * (lin_t)v.y;
            a += (lin_t)((float)(signed char)((q >> 16) & 255u) * sc) * (lin_t)v.z;
            a += (lin_t)((float)(signed char)(q >> 24) * sc) * (lin_t)v.w;
        }
#endif
    } else {
        const uint8_t *w = W + (size_t)r * (cols / 2), *s = SC + (size_t)r * (cols / 32);
        for (int c = lane; c < cols; c += 32) {
            const uint32_t byte = w[c >> 1], code = (c & 1) ? byte >> 4 : byte & 15u;
            a += (lin_t)(e2m1_val(code) * e8m0_val(s[c >> 5])) * (lin_t)x[c];
        }
    }
    return warp_sum(a);
}
__global__ void k_lin(int kind, const uint8_t *W, const uint8_t *SC, int rows, int cols, const float *x, float *y, int bf) {
    const int r = blockIdx.x * (LT / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (r >= rows) return;                                   // a whole warp
    const lin_t a = lin_row(kind, W, SC, r, cols, x, lane);
    if (lane == 0) y[r] = bf16r((float)a, bf);
}
// Several products in one launch: the rows of up to six matrices one after another, each with its own input and result.
// A short product by itself leaves the card half idle while it starts and ends.
struct LinSet { const uint8_t *w[6], *sc[6]; const float *x[6]; float *y[6]; int kind[6], end[6], cols[6], bf[6], n; };
__global__ void k_lins(LinSet L) {
    int r = blockIdx.x * (LT / 32) + (threadIdx.x >> 5); const int lane = threadIdx.x & 31;
    int j = 0; while (j < L.n && r >= L.end[j]) ++j;
    if (j == L.n) return;                                    // a whole warp
    if (j) r -= L.end[j - 1];
    const lin_t a = lin_row(L.kind[j], L.w[j], L.sc[j], r, L.cols[j], L.x[j], lane);
    if (lane == 0) L.y[j][r] = bf16r((float)a, L.bf[j]);
}

// THE SAME PRODUCTS FOR SEVERAL POSITIONS (a prompt read in batches). A warp still has a row, a lane its words; a word of
// the weight is read and decoded once and meets the inputs of up to LB positions, each with a sum of its own. A
// position's sum gets the same products in the same order as in k_lins, so its bits are those of the token read alone.
// x: [P][xs], y: [P][ys]. The grid's second dimension is the group of LB positions.
constexpr int LB = 8;
struct LinSetB { LinSet L; int xs[6], ys[6], P, pdl; };
// Tried and off (s46): bounds of 256 threads and 5 blocks an SM for four positions held them to 48 registers and made
// them slower (the window's products at 4 positions 3.55 -> 4.04 ms), and the bound changed the other widths' registers too.
template <int NPT, bool UnrollFP8 = false> __global__ void k_linsbt(LinSetB S) {
    const LinSet &L = S.L;
    int r = blockIdx.x * (BT / 32) + (threadIdx.x >> 5); const int lane = threadIdx.x & 31;
    int j = 0; while (j < L.n && r >= L.end[j]) ++j;
    if (S.pdl) {                                             // launched in the shadow of the kernel before (--lin-pdl): the row's weights and scales
        if (j < L.n) {                                       // to L2 first (not to registers: Qwen4 found that costs them and gave the gain back)
            const int rr = j ? r - L.end[j - 1] : r, kd = L.kind[j], cl = L.cols[j];
            const int wb = kd == W_BF16 ? cl * 2 : kd == W_MXFP4 ? cl / 2 : cl, sb = kd == W_I8 ? cl / 32 * 4 : kd == W_BF16 ? 0 : cl / 32;
            const uint8_t *wr = L.w[j] + (size_t)rr * wb, *sr = L.sc[j] ? L.sc[j] + (size_t)rr * sb : nullptr;
            for (int o = lane * 128; o < wb; o += 32 * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(wr + o));
            if (sr) for (int o = lane * 128; o < sb; o += 32 * 128) asm volatile("prefetch.global.L2 [%0];" :: "l"(sr + o));
        }
        asm volatile("griddepcontrol.wait;" ::: "memory");     // then the inputs, which depend on it; every warp waits before it may leave,
        asm volatile("griddepcontrol.launch_dependents;");     // and then lets the next kernel be placed (as Qwen4's PDL_WAIT)
    }
    if (j == L.n) return;                                    // a whole warp
    if (j) r -= L.end[j - 1];
    const int p0 = blockIdx.y * LB, np = S.P - p0 < LB ? S.P - p0 : LB, kind = L.kind[j], cols = L.cols[j]; const size_t xs = S.xs[j];
    const float *x = L.x[j] + (size_t)p0 * xs;
    lin_t a[LB]; for (int p = 0; p < LB; ++p) a[p] = 0;
    if (kind == W_BF16) {
        const unsigned long long *w = (const unsigned long long *)(L.w[j] + (size_t)r * cols * 2);
        for (int g = lane; g < cols / 4; g += 32) {
            const unsigned long long q = w[g];
            const lin_t w0 = (lin_t)bitsf((uint32_t)(q & 0xFFFFu) << 16), w1 = (lin_t)bitsf((uint32_t)((q >> 16) & 0xFFFFu) << 16),
                        w2 = (lin_t)bitsf((uint32_t)((q >> 32) & 0xFFFFu) << 16), w3 = (lin_t)bitsf((uint32_t)(q >> 48) << 16);
            _Pragma("unroll") for (int p = 0; p < (NPT ? NPT : np); ++p) {
                const float4 v = ((const float4 *)(x + (size_t)p * xs))[g];
                a[p] += w0 * (lin_t)v.x; a[p] += w1 * (lin_t)v.y; a[p] += w2 * (lin_t)v.z; a[p] += w3 * (lin_t)v.w;
            }
        }
    } else if (kind == W_E4M3) {
        const uint32_t *w = (const uint32_t *)(L.w[j] + (size_t)r * cols); const uint8_t *s = L.sc[j] + (size_t)r * (cols / 32);
        auto accumulate = [&](int g) {
            const uint32_t q = w[g]; const float sc = e8m0_val(s[g >> 3]);
            const lin_t w0 = (lin_t)(e4m3_val(q & 255u) * sc), w1 = (lin_t)(e4m3_val((q >> 8) & 255u) * sc),
                        w2 = (lin_t)(e4m3_val((q >> 16) & 255u) * sc), w3 = (lin_t)(e4m3_val(q >> 24) * sc);
            _Pragma("unroll") for (int p = 0; p < (NPT ? NPT : np); ++p) {
                const float4 v = ((const float4 *)(x + (size_t)p * xs))[g];
                a[p] += w0 * (lin_t)v.x; a[p] += w1 * (lin_t)v.y; a[p] += w2 * (lin_t)v.z; a[p] += w3 * (lin_t)v.w;
            }
        };
        if constexpr (UnrollFP8) {
            // Keep each lane's accumulation order but overlap four weight loads.
            #pragma unroll 4
            for (int g = lane; g < cols / 4; g += 32) accumulate(g);
        } else {
            for (int g = lane; g < cols / 4; g += 32) accumulate(g);
        }
    } else if (kind == W_I8) {
        const uint32_t *w = (const uint32_t *)(L.w[j] + (size_t)r * cols); const float *s = (const float *)L.sc[j] + (size_t)r * (cols / 32);
        for (int g = lane; g < cols / 4; g += 32) {
            const uint32_t q = w[g]; const float sc = s[g >> 3];
            const lin_t w0 = (lin_t)((float)(signed char)(q & 255u) * sc), w1 = (lin_t)((float)(signed char)((q >> 8) & 255u) * sc),
                        w2 = (lin_t)((float)(signed char)((q >> 16) & 255u) * sc), w3 = (lin_t)((float)(signed char)(q >> 24) * sc);
            _Pragma("unroll") for (int p = 0; p < (NPT ? NPT : np); ++p) {
                const float4 v = ((const float4 *)(x + (size_t)p * xs))[g];
                a[p] += w0 * (lin_t)v.x; a[p] += w1 * (lin_t)v.y; a[p] += w2 * (lin_t)v.z; a[p] += w3 * (lin_t)v.w;
            }
        }
    } else {
        const uint8_t *w = L.w[j] + (size_t)r * (cols / 2), *s = L.sc[j] + (size_t)r * (cols / 32);
        for (int c = lane; c < cols; c += 32) {
            const uint32_t byte = w[c >> 1], code = (c & 1) ? byte >> 4 : byte & 15u;
            const lin_t wv = (lin_t)(e2m1_val(code) * e8m0_val(s[c >> 5]));
            _Pragma("unroll") for (int p = 0; p < (NPT ? NPT : np); ++p) a[p] += wv * (lin_t)x[(size_t)p * xs + c];
        }
    }
    float *y = L.y[j] + (size_t)p0 * S.ys[j];
    _Pragma("unroll") for (int p = 0; p < (NPT ? NPT : np); ++p) { const lin_t t = warp_sum(a[p]); if (lane == 0) y[(size_t)p * S.ys[j] + r] = bf16r((float)t, L.bf[j]); }
}
// NPT = 0: the positions of a group counted at run time (as before). NPT = 1, 2, 3, 4, 8: a batch of exactly that many,
// the loop over them of a fixed length, unrolled, so that the positions' chains of sums run side by side. Each
// position's sum gets the same products in the same order either way.


// A token's routed experts in two kernels instead of five launches an expert. The arithmetic is k_lin's, k_relu2's,
// k_mxfp8's and k_axpy's, value for value; the first product's sum has its own order of additions.
constexpr int ET = 8;                                        // threads a hidden row in k_exp1
// THE CARD'S CHOICE OF EXPERTS, the host's operations in the host's order: score = sigm(logit), key = score + bias, the
// mEK largest keys, of equal keys the lower index first; the weights score / (float)(the scores' sum in double, in that
// order) * M5_ESCALE. A block of mE threads a position. sorted = 0 (the check): ix, wt in the order of the keys, as the
// host has them before it sorts, and wt[mEK..] the chosen experts' scores, which tell a differing exp from a differing
// sum. sorted = 1: in the order of the experts' index, the order the reference adds them in.
// g_pick_probe (--bench only, a measure of time: the choice is not the release's): 1 the sigmoid in float, 2 no rounds
// (the first ten taken), 3 both
// TWO (--pick-two): the rounds in two steps with one wait between: each warp its own top ten of its 32 keys by ten rounds
// of shuffles, then one warp the top ten of the 160 (5 a lane) by ten rounds. The comparison is the same (the larger
// key, of equal keys the lower index), and the top ten of all lie among the warps' top tens: the same choice, the same order.
// Tried in s58 and left off: the same choice, k_pick 10.0 -> 9.3 us, but fixed windows 1 and 4 slower by 0.05-0.13 ms.
__device__ int g_pick_probe = 0;
template <bool TWO = false>
__device__ __forceinline__ void pick_core(const float *lg, const float *bias, int *ix, float *wt, int sorted) {
    __shared__ float score[mE], wk[mE / 32]; __shared__ int wi[mE / 32], sel[mEK];
    const int e = threadIdx.x; lg += (size_t)blockIdx.x * mE; ix += blockIdx.x * mEK; wt += blockIdx.x * mEK;
    const int probe = g_pick_probe;
    const float sc = probe & 1 ? 1.0f / (1.0f + __expf(-lg[e])) : sigm(lg[e]); score[e] = sc; const float key = bias ? sc + bias[e] : sc; bool taken = false;
    if (probe & 2) { if (e < mEK) sel[e] = e; __syncthreads(); } else if (TWO) {
        constexpr int NC = mE / 32 * mEK, PL = (NC + 31) / 32;
        __shared__ float ck[NC]; __shared__ int ci[NC];
        const int l = e & 31, w = e >> 5;
        for (int r = 0; r < mEK; ++r) {                      // the warp's own rounds, no wait for the block
            float k = key; int i = taken ? mE : e;
            for (int o = 16; o; o >>= 1) {
                const float k2 = __shfl_xor_sync(0xffffffffu, k, o); const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
                if (i2 < mE && (i >= mE || k2 > k || (k2 == k && i2 < i))) { k = k2; i = i2; }
            }
            if (l == 0) { ck[w * mEK + r] = k; ci[w * mEK + r] = i; }
            if (i == e) taken = true;
        }
        __syncthreads();
        if (w == 0) {                                         // the top ten of the 160 by the first warp
            float kk[PL]; int ii[PL]; unsigned used = 0;
#pragma unroll
            for (int j = 0; j < PL; ++j) { const int c = l + 32 * j; kk[j] = c < NC ? ck[c] : 0.0f; ii[j] = c < NC ? ci[c] : mE; }
            for (int r = 0; r < mEK; ++r) {
                float k = 0.0f; int i = mE, bj = -1;
#pragma unroll
                for (int j = 0; j < PL; ++j) if (!((used >> j) & 1u) && ii[j] < mE && (i >= mE || kk[j] > k || (kk[j] == k && ii[j] < i))) { k = kk[j]; i = ii[j]; bj = j; }
                for (int o = 16; o; o >>= 1) {
                    const float k2 = __shfl_xor_sync(0xffffffffu, k, o); const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
                    if (i2 < mE && (i >= mE || k2 > k || (k2 == k && i2 < i))) { k = k2; i = i2; }
                }
                if (bj >= 0 && ii[bj] == i) used |= 1u << bj;
                if (l == 0) sel[r] = i;
            }
        }
        __syncthreads();
    } else
    // mEK rounds of the largest key that is left, of equal keys the lower index: the order the host's sort gives. (A
    // rank counted by every thread over all the keys was 262,144 comparisons in one block, most of this kernel's time.)
    for (int r = 0; r < mEK; ++r) {
        float k = key; int i = taken ? mE : e;               // one that is taken loses to every other: its index says so
        for (int o = 16; o; o >>= 1) {
            const float k2 = __shfl_xor_sync(0xffffffffu, k, o); const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
            if (i2 < mE && (i >= mE || k2 > k || (k2 == k && i2 < i))) { k = k2; i = i2; }
        }
        if ((e & 31) == 0) { wk[e >> 5] = k; wi[e >> 5] = i; }
        __syncthreads();
        if (e == 0) {
            for (int w = 1; w < mE / 32; ++w) if (wi[w] < mE && (i >= mE || wk[w] > k || (wk[w] == k && wi[w] < i))) { k = wk[w]; i = wi[w]; }
            sel[r] = i;
        }
        __syncthreads();
        if (sel[r] == e) taken = true;
    }
    if (e == 0) {
        double sum = 0; for (int i = 0; i < mEK; ++i) sum += (double)score[sel[i]];
        for (int i = 0; i < mEK; ++i) {
            float w = score[sel[i]] / (float)sum; w = w * (float)M5_ESCALE;
            if (!sorted) { ix[i] = sel[i]; wt[i] = w; wt[mEK + i] = score[sel[i]]; continue; }
            int at = 0; for (int j = 0; j < mEK; ++j) at += sel[j] < sel[i];
            ix[at] = sel[i]; wt[at] = w;
        }
    }
}
// --pick-warp: the same choice by the block's first warp alone: a lane holds 16 keys (expert lane + 32 j), each round
// its best untaken one (of equal keys the lower j, so the lower index), then the warp's best, of equal keys the lower
// index: the order pick_core gives, with no wait for the block. The scores and the weights as there, by lane 0.
__device__ int g_pick_warp = 0;
__device__ __forceinline__ void pick_warp(const float *lg, const float *bias, int *ix, float *wt, int sorted) {
    const int l = threadIdx.x; if (l >= 32) return;
    lg += (size_t)blockIdx.x * mE; ix += blockIdx.x * mEK; wt += blockIdx.x * mEK;
    constexpr int J = mE / 32; float key[J];
#pragma unroll
    for (int j = 0; j < J; ++j) { const int e = l + 32 * j; const float sc = sigm(lg[e]); key[j] = bias ? sc + bias[e] : sc; }
    unsigned taken = 0; int sel[mEK];
    for (int r = 0; r < mEK; ++r) {
        float k = 0.0f; int i = mE;
#pragma unroll
        for (int j = 0; j < J; ++j) if (!(taken >> j & 1u) && (i >= mE || key[j] > k)) { k = key[j]; i = l + 32 * j; }
        for (int o = 16; o; o >>= 1) {
            const float k2 = __shfl_xor_sync(0xffffffffu, k, o); const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
            if (i2 < mE && (i >= mE || k2 > k || (k2 == k && i2 < i))) { k = k2; i = i2; }
        }
        sel[r] = i; if ((i & 31) == l) taken |= 1u << (i >> 5);
    }
    if (l == 0) {
        float score[mEK]; for (int i = 0; i < mEK; ++i) score[i] = sigm(lg[sel[i]]);
        double sum = 0; for (int i = 0; i < mEK; ++i) sum += (double)score[i];
        for (int i = 0; i < mEK; ++i) {
            float w = score[i] / (float)sum; w = w * (float)M5_ESCALE;
            if (!sorted) { ix[i] = sel[i]; wt[i] = w; wt[mEK + i] = score[i]; continue; }
            int at = 0; for (int j = 0; j < mEK; ++j) at += sel[j] < sel[i];
            ix[at] = sel[i]; wt[at] = w;
        }
    }
}
__device__ int g_pick_two = 0;
__device__ __forceinline__ void pick_any(const float *lg, const float *bias, int *ix, float *wt, int sorted) {
    if (g_pick_warp) pick_warp(lg, bias, ix, wt, sorted); else if (g_pick_two) pick_core<true>(lg, bias, ix, wt, sorted); else pick_core<false>(lg, bias, ix, wt, sorted);
}
__global__ void k_pick(const float *lg, const float *bias, int *ix, float *wt, int sorted) { pick_any(lg, bias, ix, wt, sorted); }
__global__ void k_pick_old(const float *lg, const float *bias, int *ix, float *wt, int sorted) { pick_core<false>(lg, bias, ix, wt, sorted); }
__global__ void k_pick_two(const float *lg, const float *bias, int *ix, float *wt, int sorted) { pick_core<true>(lg, bias, ix, wt, sorted); }
__global__ void k_pick_warp(const float *lg, const float *bias, int *ix, float *wt, int sorted) { pick_warp(lg, bias, ix, wt, sorted); }
// An expert copied by a kernel from memory of the host that the card sees: units of 16 bytes, a warp's threads side by side.
__global__ void k_fetch(const uint4 *src, uint4 *dst, size_t units) {
    const size_t all = (size_t)gridDim.x * blockDim.x;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < units; i += all) dst[i] = src[i];
}
struct EP { const uint8_t *p[mEK]; float w[mEK]; };
// THE CARD KEEPS THE PLACES (--card-experts). What the host's expert_place does, on the card, so that a token is one
// graph and no layer waits for the host: place[layer * mE + e] is the expert's place or -1, owner[place] the expert in
// it or -1, used[place] the tick of its last use. One block of mE threads takes a layer's N choices (a position's mEK,
// or a batch's P * mEK): a tick; every chosen expert that has a place is touched FIRST, so that none of them can lose
// its place to another of the round; then the experts without one, each once, in the order of their index, each to the
// place used longest ago (of equal ticks the lower place), which by the touching is never one this layer uses in this
// round as long as there are more places than a layer has experts. The experts to fetch go to a list that k_fetchl
// copies from the host's memory. Which place an expert gets changes no number: a place holds the release's bytes.
struct PlaceTab { int *place, *owner; uint32_t *used, *clock, *hand; uint8_t *ref; uint8_t *const *pool, *const *host; unsigned long long *use; int *stat; unsigned long long *layer_stat; int ecap, etot;
#ifdef M5_TRACE_REUSE
    unsigned *visits, *touches, *loads;
#endif
#ifdef M5_REUSE_EXPERIMENT
    uint32_t *last_visit;
    uint8_t *frequency;
#endif
};
static_assert(eBYTES % 16 == 0, "an expert is fetched in units of 16 bytes");
// --route-record <file>: every choice that asks the places for an expert, in order (layer * 512 + expert, -1 between
// rounds of the layer), on the card while the text is written, to the file at the end: for simulating placements
__device__ int *g_rrec = nullptr; __device__ unsigned long long g_rrec_n = 0, g_rrec_cap = 0;
// mode 1 (--draft-skip, the drafter's layer): an expert without a place is not brought; it adds nothing to the draft
// (weight 0, its pointer one with a place), as Basalt's drafter does: a draft only has to be likely, the window verifies it.
// mode 2 (--place-clock): the place given up is the next from a hand around all places not used this round and not
// touched since the hand last passed (a second chance), not the least recently used of all (a search of every place).
// Both tried in s52 and left off: --draft-skip cut the drafts' acceptance (nothing was ever brought for the drafter's
// layer: struct's third draft 0.85 -> 0.41), --place-clock brought more experts and was no quicker (the search is 2 us).
__device__ int g_place_clock = 0;
#ifdef M5_REUSE_EXPERIMENT
__device__ unsigned g_decode_bonus = 0;
// Seed only from the current cache. Visits survive eviction within this decode.
__global__ void k_history_init(PlaceTab t) {
    const int id = blockIdx.x * mE + threadIdx.x;
    const int pl = t.place[id];
    t.last_visit[id] = pl >= 0 ? t.used[pl] : 0;
    t.frequency[id] = pl >= 0 ? 1 : 0;
}
// Log-frequency counter. An empty history is zero, one visit is encoded as 1.
// Entry i = round(32 * log2(1 + 2^(-i/32))). No floating-point work per eviction.
__device__ __constant__ uint8_t history_add[256] = {
    32, 32, 31, 31, 30, 30, 29, 29, 28, 28, 27, 27, 26, 26, 26, 25,
    25, 24, 24, 23, 23, 23, 22, 22, 22, 21, 21, 20, 20, 20, 19, 19,
    19, 18, 18, 18, 17, 17, 17, 17, 16, 16, 16, 15, 15, 15, 15, 14,
    14, 14, 13, 13, 13, 13, 12, 12, 12, 12, 12, 11, 11, 11, 11, 11,
    10, 10, 10, 10, 10, 9, 9, 9, 9, 9, 8, 8, 8, 8, 8, 8,
    8, 7, 7, 7, 7, 7, 7, 7, 6, 6, 6, 6, 6, 6, 6, 6,
    5, 5, 5, 5, 5, 5, 5, 5, 5, 5, 4, 4, 4, 4, 4, 4,
    4, 4, 4, 4, 4, 4, 3, 3, 3, 3, 3, 3, 3, 3, 3, 3,
    3, 3, 3, 3, 3, 3, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2,
    2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
    1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
    0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
};
__device__ __forceinline__ unsigned history512(unsigned old, unsigned age) {
    if (!old) return 1;
    // One half-life per 512 placements. Round elapsed time to 16-step units.
    const int d = (int)old - 1 - (int)((age >> 4) + ((age >> 3) & 1));
    const int score = max(0, d) + history_add[min(255, abs(d))];
    return 1 + min(254, score);
}
__device__ __forceinline__ unsigned history_credit(unsigned count) {
    if (g_decode_bonus == 512) return count - 1;
    return count > 4 ? 4 : count - 1; // called only after recording a visit
}
#endif
template<bool Revisit = false> __device__ __forceinline__ void place_core(PlaceTab t, int li, const int *pix, const float *pw, int N, EP *ep, const uint8_t **fsrc, uint8_t **fdst, int *fn, int mode = 0, int revisit_layers = 0) {
    if (g_rrec && threadIdx.x == 0) { const unsigned long long at = atomicAdd(&g_rrec_n, (unsigned long long)(N + 1)); if (at + N + 1 <= g_rrec_cap) { for (int n = 0; n < N; ++n) g_rrec[at + n] = li * mE + pix[n]; g_rrec[at + N] = -1; } }
    __shared__ int miss[mE], mlist[mE]; __shared__ unsigned long long wbest[mE / 32]; __shared__ uint32_t clk; __shared__ unsigned wmask[mE / 32];
    const int tid = threadIdx.x; int *place = t.place + (size_t)li * mE;
#ifdef M5_TRACE_REUSE
    // Diagnostic build only. One placement block per layer per batch.
    __shared__ unsigned visit;
    if (tid == 0) visit = atomicAdd(t.visits + li, 1u);
#endif
    miss[tid] = 0;
    if (tid == 0) { clk = *t.clock + 1u; *t.clock = clk; }
    __syncthreads();
    for (int n = tid; n < N; n += blockDim.x) {
        const int e = pix[n], pl = place[e];
#ifdef M5_TRACE_REUSE
        if (visit < 32) atomicOr(t.touches + (size_t)li * mE + e, 1u << visit);
#endif
        atomicAdd(t.use + (size_t)li * mE + e, 1ull);
        if (pl >= 0) {
            t.used[pl] = clk;
#ifdef M5_REUSE_EXPERIMENT
            if (g_decode_bonus == 116 || g_decode_bonus == 232 || g_decode_bonus == 512) atomicExch(&miss[e], -1);
            else
#endif
            if (t.ref) t.ref[pl] = 1;
        } else if (!(mode & 1)) miss[e] = 1;
    }
    __syncthreads();
#ifdef M5_REUSE_EXPERIMENT
    // Score each distinct expert once, including a miss before assignment.
    const bool history = g_decode_bonus == 232 || g_decode_bonus == 512;
    if (history && miss[tid]) {
        const int id = li * mE + tid;
        const unsigned decay = (clk - t.last_visit[id]) / 232u;
        const unsigned old = t.frequency[id];
        const unsigned next = old > decay ? old - decay + 1 : 1;
        t.frequency[id] = g_decode_bonus == 512 ? history512(old, clk - t.last_visit[id])
                                               : (next > 6 ? 6 : next);
        t.last_visit[id] = clk;
    }
    // Each distinct resident expert receives at most one credit per batch.
    if (miss[tid] < 0) {
        const int pl = place[tid];
        if (history) t.ref[pl] = history_credit(t.frequency[li * mE + tid]);
        else if (t.ref[pl] < 4) ++t.ref[pl];
        miss[tid] = 0;
    }
#endif
#ifdef M5_TRACE_REUSE
    if (visit < 32 && miss[tid]) atomicOr(t.loads + (size_t)li * mE + tid, 1u << visit);
#endif
    const unsigned mk = __ballot_sync(0xffffffffu, miss[tid] != 0);   // the experts without a place, listed in the order of their index
    if ((tid & 31) == 0) wmask[tid >> 5] = mk;
    __syncthreads();
    int M = 0, before = 0; for (int w = 0; w < mE / 32; ++w) { const int c = __popc(wmask[w]); M += c; if (w < (tid >> 5)) before += c; }
    if (miss[tid]) mlist[before + __popc(mk & ((1u << (tid & 31)) - 1u))] = tid;
    __syncthreads();
    if (g_place_clock && t.ref) {                            // the hand: one thread, a place at a time
        if (tid == 0) for (int m = 0; m < M; ++m) {
            uint32_t h = *t.hand; int pl = -1;
            for (int s = 0; s < 3 * t.etot; ++s) { const int c = (int)h; h = h + 1 == (uint32_t)t.etot ? 0 : h + 1;
                if (t.used[c] == clk) continue; if (t.ref[c]) { t.ref[c] = 0; continue; } pl = c; break; }
            if (pl < 0) { t.stat[0] = 1; break; }
            *t.hand = h; const int e = mlist[m], old = t.owner[pl];
            if (old >= 0) t.place[old] = -1;
            t.owner[pl] = li * mE + e; t.used[pl] = clk; t.ref[pl] = 1; place[e] = pl;
            fsrc[m] = t.host[li] + (size_t)e * eBYTES; fdst[m] = t.pool[pl / t.ecap] + (size_t)(pl % t.ecap) * eBYTES;
        }
        __syncthreads(); M = M;
    } else
    for (int m = 0; m < M; ++m) {                            // M is the block's: every thread walks the same rounds
        unsigned long long b = ~0ull;
        for (int i = tid; i < t.etot; i += blockDim.x) {
            uint32_t stamp = t.used[i];
            if constexpr (Revisit) {
                // In the second full batch the prior visits to layers after li
                // have age li+1 .. revisit_layers-1. Prefer evicting old entries
                // or completed layers. Never change real recency or rank a live
                // entry below another. The bias expires with this kernel.
                const uint32_t age = clk - stamp;
                if (stamp && age > (unsigned)li && age < (unsigned)revisit_layers) stamp = clk - 1;
            }
#ifdef M5_REUSE_EXPERIMENT
            // A hit gets extra lifetime. Protect every current slot, including
            // new loads, even if an older hit outranks the current timestamp.
            if (g_decode_bonus) {
                if (stamp == clk) continue;
                stamp += (unsigned)t.ref[i] * (g_decode_bonus == 512 ? 8u : g_decode_bonus == 232 ? 116u : g_decode_bonus);
            }
#endif
            const unsigned long long k = ((unsigned long long)stamp << 32) | (unsigned)i; b = k < b ? k : b;
        }
        for (int o = 16; o; o >>= 1) { const unsigned long long x = __shfl_xor_sync(0xffffffffu, b, o); b = x < b ? x : b; }
        if ((tid & 31) == 0) wbest[tid >> 5] = b;
        __syncthreads();
        if (tid == 0) {
            for (int w = 1; w < mE / 32; ++w) b = wbest[w] < b ? wbest[w] : b;
            const int pl = (int)(b & 0xffffffffu), e = mlist[m], old = t.owner[pl];
#ifdef M5_REUSE_EXPERIMENT
            // A boosted eviction key can equal clk even for an old slot.
            if (t.used[pl] == clk) t.stat[0] = 1;
#else
            if ((uint32_t)(b >> 32) == clk) t.stat[0] = 1;
#endif
            if (old >= 0) t.place[old] = -1;
            t.owner[pl] = li * mE + e; t.used[pl] = clk; place[e] = pl;
#ifdef M5_REUSE_EXPERIMENT
            if (g_decode_bonus) t.ref[pl] = history ? history_credit(t.frequency[li * mE + e]) : 0;
#endif
            fsrc[m] = t.host[li] + (size_t)e * eBYTES; fdst[m] = t.pool[pl / t.ecap] + (size_t)(pl % t.ecap) * eBYTES;
        }
        __syncthreads();
    }
    if (tid == 0) {
        *fn = M; t.stat[1] += M; t.stat[2] += M > 0; t.stat[3] += N;
        if (t.layer_stat) {     // the same serialized placement rounds as the aggregate counters
            unsigned long long *st = t.layer_stat + (size_t)li * 3;
            st[0] += M; st[1] += M > 0; st[2] += N;
        }
    }
    for (int n = tid; n < N; n += blockDim.x) { const int pl0 = place[pix[n]], pl = pl0 >= 0 ? pl0 : 0;   // mode 1: a place's expert, weighed 0
        ep[n / mEK].p[n % mEK] = t.pool[pl / t.ecap] + (size_t)(pl % t.ecap) * eBYTES; ep[n / mEK].w[n % mEK] = pl0 >= 0 ? pw[n] : 0.0f; }
}
__global__ void k_revisit(PlaceTab t, int li, const int *pix, const float *pw, int N, EP *ep, const uint8_t **fsrc, uint8_t **fdst, int *fn, int layers) {
    place_core<true>(t, li, pix, pw, N, ep, fsrc, fdst, fn, 0, layers);
}
__global__ void k_place(PlaceTab t, int li, const int *pix, const float *pw, int N, EP *ep, const uint8_t **fsrc, uint8_t **fdst, int *fn) { place_core(t, li, pix, pw, N, ep, fsrc, fdst, fn); }
// A token by itself: its choice and its places in one launch (a small launch costs about 5 us whatever it does).
__global__ void k_pickplace(const float *lg, const float *bias, int *pix, float *pw, PlaceTab t, int li, EP *ep, const uint8_t **fsrc, uint8_t **fdst, int *fn, int mode = 0) {
    pick_any(lg, bias, pix, pw, 1); __syncthreads(); place_core(t, li, pix, pw, mEK, ep, fsrc, fdst, fn, mode);
}
// The listed experts, from memory of the host that the card sees into their places. Nothing listed: nothing read.
// --fetch-skip (a measurement of time only, the text is wrong): the listed experts are not brought, their places keep what they held
__device__ int g_fetch_skip = 0;
// Opt-in timing for the single-stream server. Both branches finish before the
// next fork. Use the same device-wide clock as Qwen's k4_stamp, including in graphs.
constexpr int bWideVR = 8; // One anchor and seven verified periodic drafts.
constexpr int bMaxVR = 16; // Two groups of eight, opt-in for long periods.
struct ForkWidth { unsigned long long layers, misses, exposed, fetch; };
struct ForkTimes { unsigned long long layers, fetch, late, exposed, bad, serial_layers, serial_fetch;
    unsigned long long shared_ns, overlap_ns, tail_ns, routed_last;
    ForkWidth width[bMaxVR + 1]; };
__device__ ForkTimes g_fork_times;
__device__ unsigned long long g_fork_stamp[5];
__global__ void k_fork_stamp(int pos) {
    unsigned long long v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    g_fork_stamp[pos] = v;
}
// Wider batches run their fetch inline, with no side stream to hide it.
__global__ void k_serial_fetch_sum() {
    unsigned long long end;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(end));
    const auto start = g_fork_stamp[0];
    ++g_fork_times.serial_layers;
    if (end < start) ++g_fork_times.bad;
    else g_fork_times.serial_fetch += end - start;
}
__global__ void k_fork_sum(int width, const int *count) {
    const auto start = g_fork_stamp[0], end = g_fork_stamp[1];
    const auto routed = g_fork_stamp[2], main_ready = g_fork_stamp[3];
    ++g_fork_times.layers;
    const auto shared_start = g_fork_stamp[4];
    if (end < start || routed < end || main_ready < shared_start) { ++g_fork_times.bad; return; }
    const auto fetch = end - start, late = routed > main_ready ? routed - main_ready : 0ULL;
    // Intersection of the transfer and the main stream's shared expert.
    // The part after the routed result is ready cannot be hidden by that stream.
    const auto lo = start > shared_start ? start : shared_start;
    const auto hi = end < main_ready ? end : main_ready;
    const auto ready = routed > shared_start ? routed : shared_start;
    g_fork_times.shared_ns += main_ready - shared_start;
    if (hi > lo) g_fork_times.overlap_ns += hi - lo;
    if (main_ready > ready) g_fork_times.tail_ns += main_ready - ready;
    if (routed > main_ready) ++g_fork_times.routed_last;
    g_fork_times.fetch += fetch;
    g_fork_times.late += late;
    // Upper estimate for removing fetch with all other durations held fixed.
    g_fork_times.exposed += fetch < late ? fetch : late;
    // After the join, dfn still holds this layer's transfer count.
    // Bucket zero catches widths outside the single-stream verifier.
    auto &w = g_fork_times.width[width >= 1 && width <= bMaxVR ? width : 0];
    ++w.layers;
    w.misses += *count;
    w.exposed += fetch < late ? fetch : late;
    w.fetch += fetch;
}

// The two half-open intervals cover the full cached record including scales.
static_assert((e1c+e1s)%16==0 && eBYTES%16==0);
template<bool second>
__global__ void k_fetch_part(const uint8_t *const *src, uint8_t *const *dst, const int *count) {
    constexpr int start = second ? (e1c+e1s)/16 : 0;
    constexpr int stop = second ? eBYTES/16 : (e1c+e1s)/16;
    const int first = blockDim.x*blockIdx.x+threadIdx.x;
    const int step = blockDim.x*gridDim.x;
    const int n = g_fetch_skip ? 0 : *count;
    for (int j=0; j<n; ++j) {
        const auto *s = reinterpret_cast<const uint4 *>(src[j]);
        auto *d = reinterpret_cast<uint4 *>(dst[j]);
        for (int i=start+first; i<stop; i+=step) d[i]=s[i];
    }
}
__global__ void k_fetchl(const uint8_t *const *fsrc, uint8_t *const *fdst, const int *fn) {
    const int n = g_fetch_skip ? 0 : *fn; const size_t all = (size_t)gridDim.x * blockDim.x, first = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    for (int j = 0; j < n; ++j) { const uint4 *s = (const uint4 *)fsrc[j]; uint4 *d = (uint4 *)fdst[j]; for (size_t i = first; i < eBYTES / 16; i += all) d[i] = s[i]; }
}          // the experts in the order of their index, and their weights
// h = Q(R(relu2(W1 z))) for every chosen expert: one block per 32 hidden rows (a quantisation group), ET threads a row.
// A row's sum: ET strided partial sums, added in the order of the thread.
// The eight FP4 weights of a 32-bit word times the eight inputs beside them, added to a in their order.
__device__ __forceinline__ lin_t fp4_word(lin_t a, uint32_t q, float sc, const float4 *x) {
    const float4 u = x[0], v = x[1];
    a += (lin_t)(e2m1_val(q & 15u) * sc) * (lin_t)u.x;         a += (lin_t)(e2m1_val((q >> 4) & 15u) * sc) * (lin_t)u.y;
    a += (lin_t)(e2m1_val((q >> 8) & 15u) * sc) * (lin_t)u.z;  a += (lin_t)(e2m1_val((q >> 12) & 15u) * sc) * (lin_t)u.w;
    a += (lin_t)(e2m1_val((q >> 16) & 15u) * sc) * (lin_t)v.x; a += (lin_t)(e2m1_val((q >> 20) & 15u) * sc) * (lin_t)v.y;
    a += (lin_t)(e2m1_val((q >> 24) & 15u) * sc) * (lin_t)v.z; a += (lin_t)(e2m1_val(q >> 28) * sc) * (lin_t)v.w;
    return a;
}
// "The router's logits are written": a count in host memory the card sees. The host reads it without a call to the driver,
// while the card goes on with what does not depend on the host's choice.
__global__ void k_flag(uint32_t *count, uint32_t *seen) { if (threadIdx.x == 0) { const uint32_t c = *count + 1u; *count = c; *seen = c; } }
// The host's table of chosen experts, from host memory the card sees, into the card's own.
static_assert(sizeof(EP) <= 128 && sizeof(EP) % 4 == 0, "the table of chosen experts is copied by one warp");
// A token's embedding, from host memory the card sees, into every stream.
__global__ void k_embed(const float *e, float *st, int *posc, int pos) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i == 0) *posc = pos; if (i >= nD) return; const float v = e[i]; for (int s = 0; s < nS; ++s) st[(size_t)s * nD + i] = v; }
// The largest of the logits, equal values by the lower index (the host's rule: the first largest of one pass). A maximum
// with that rule is the same in any order of comparison. k_top1a: a block's best of TB values; k_top1b: the best of those.
constexpr int TB = 1024;
__device__ __forceinline__ void top_red(float &v, int &i, float v2, int i2) { if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; } }
__global__ void k_top1a(const float *lg, int n, float *bv, int *bi) {
    __shared__ float sv[32]; __shared__ int si[32];
    int i = blockIdx.x * TB + threadIdx.x; float v = i < n ? lg[i] : -INFINITY; if (i >= n) i = 0x7fffffff;
    for (int o = 16; o; o >>= 1) { const float v2 = __shfl_xor_sync(0xffffffffu, v, o); const int i2 = __shfl_xor_sync(0xffffffffu, i, o); top_red(v, i, v2, i2); }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = v; si[threadIdx.x >> 5] = i; }
    __syncthreads();
    if (threadIdx.x == 0) { for (unsigned w = 1; w < blockDim.x / 32; ++w) top_red(v, i, sv[w], si[w]); bv[blockIdx.x] = v; bi[blockIdx.x] = i; }
}
__global__ void k_top1b(const float *bv, const int *bi, int n, int *tok) {   // one block of BT threads, n <= BT
    __shared__ float sv[32]; __shared__ int si[32];
    float v = threadIdx.x < (unsigned)n ? bv[threadIdx.x] : -INFINITY; int i = threadIdx.x < (unsigned)n ? bi[threadIdx.x] : 0x7fffffff;
    for (int o = 16; o; o >>= 1) { const float v2 = __shfl_xor_sync(0xffffffffu, v, o); const int i2 = __shfl_xor_sync(0xffffffffu, i, o); top_red(v, i, v2, i2); }
    if ((threadIdx.x & 31) == 0) { sv[threadIdx.x >> 5] = v; si[threadIdx.x >> 5] = i; }
    __syncthreads();
    if (threadIdx.x == 0) { for (unsigned w = 1; w < blockDim.x / 32; ++w) top_red(v, i, sv[w], si[w]); *tok = i; }
}
// THE SCREENED HEAD (the drafter's first choice, --screen). The head's rows once more at 2 bits, made on the card at
// load from the 8-bit head: a scale (the group's root mean square, kept as bf16) per 128 values and four levels, those
// of a normal variable cut in four at least squared error (+-0.4528, +-1.510 times the scale). All 262,144 rows are
// screened at 2 bits, the best C of them taken (C <= 64) and only those multiplied by the 8-bit head, the same products
// as the full head's, so a candidate's logit has the full head's bits. The first choice of the candidates and its
// chance (a softmax over the candidates' logits) are the drafter's. A draft is only ever verified, so this changes
// how often drafts stand, never the text.
constexpr int SCR_G = 128;
__device__ __forceinline__ float scr_lv(uint32_t c) { const float m = ((c ^ (c >> 1)) & 1u) ? 0.4528f : 1.510f; return (c & 2u) ? m : -m; }
__global__ void k_screen_make(const uint8_t *W, const uint8_t *SC, int rows, int cols, uint32_t *W2, uint16_t *S2) {
    const int r = blockIdx.x * (LT / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (r >= rows) return;   // a whole warp
    const signed char *w = (const signed char *)W + (size_t)r * cols; const float *s = (const float *)SC + (size_t)r * (cols / 32);
    for (int g = 0; g < cols / SCR_G; ++g) {
        float v[4], ss = 0;
        for (int k = 0; k < 4; ++k) { const int c = g * SCR_G + 4 * lane + k; v[k] = (float)w[c] * s[c >> 5]; ss += v[k] * v[k]; }
        for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
        const uint16_t hs = (uint16_t)(__float_as_uint(sqrtf(ss / SCR_G)) >> 16); const float sig = __uint_as_float((uint32_t)hs << 16);
        uint32_t b = 0;
        for (int k = 0; k < 4; ++k) { const float t = sig > 0 ? v[k] / sig : 0.0f; const uint32_t c = t < -0.9816f ? 0u : t < 0.0f ? 1u : t < 0.9816f ? 2u : 3u; b |= c << (2 * k); }
        uint32_t word = b << ((lane & 3) * 8);               // four lanes, sixteen values, one word
        word |= __shfl_xor_sync(0xffffffffu, word, 1); word |= __shfl_xor_sync(0xffffffffu, word, 2);
        if ((lane & 3) == 0) W2[(size_t)r * (cols / 16) + g * 8 + (lane >> 2)] = word;
        if (lane == 0) S2[(size_t)r * (cols / SCR_G) + g] = hs;
    }
}
__global__ void k_screen(const uint32_t *W2, const uint16_t *S2, int rows, int cols, const float *x, float *y) {
    const int r = blockIdx.x * (LT / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (r >= rows) return;   // a whole warp
    const uint32_t *w = W2 + (size_t)r * (cols / 16); const uint16_t *s = S2 + (size_t)r * (cols / SCR_G); float a = 0;
    for (int g = lane; g < cols / 16; g += 32) {
        const uint32_t q = w[g]; const float4 *xv = (const float4 *)x + 4 * g; float p = 0;
        for (int k = 0; k < 4; ++k) { const float4 v = xv[k]; const uint32_t b = q >> (8 * k); p += scr_lv(b & 3u) * v.x + scr_lv((b >> 2) & 3u) * v.y + scr_lv((b >> 4) & 3u) * v.z + scr_lv((b >> 6) & 3u) * v.w; }
        a += p * __uint_as_float((uint32_t)s[g >> 3] << 16);
    }
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0) y[r] = a;
}
// The best C of each 1,024 values (the higher value first; equal values: the lower index), a block of 1,024 threads
// sorting its share. ix: the values' indices, or null for their places.
// Rows (the grid's second dimension): row y reads v + y * vs (and ix + y * vs) and writes ov, oi + y * os.
__global__ void k_topc(const float *v, const int *ix, int n, int C, float *ov, int *oi, int vs = 0, int os = 0) {
    __shared__ float sv[1024]; __shared__ int si[1024];
    v += (size_t)blockIdx.y * vs; if (ix) ix += (size_t)blockIdx.y * vs; ov += (size_t)blockIdx.y * os; oi += (size_t)blockIdx.y * os;
    const int t = threadIdx.x, i = blockIdx.x * 1024 + t;
    sv[t] = i < n ? v[i] : -INFINITY; si[t] = i < n ? (ix ? ix[i] : i) : 0x7fffffff; __syncthreads();
    for (int k = 2; k <= 1024; k <<= 1) for (int j = k >> 1; j > 0; j >>= 1) {
        const int p = t ^ j;
        if (p > t) {
            const bool pb = sv[p] > sv[t] || (sv[p] == sv[t] && si[p] < si[t]), tb = sv[t] > sv[p] || (sv[t] == sv[p] && si[t] < si[p]);
            if ((t & k) == 0 ? pb : tb) { const float a = sv[t]; sv[t] = sv[p]; sv[p] = a; const int b = si[t]; si[t] = si[p]; si[p] = b; }
        }
        __syncthreads();
    }
    if (t < C) { ov[blockIdx.x * C + t] = sv[t]; oi[blockIdx.x * C + t] = si[t]; }
}
// Exactly k_topc's comparator network. Exchange across warps through
// shared memory, and within a warp through registers. Both endpoints decide
// independently whether the original pair would swap; unordered NaNs keep
// both endpoints where they were, just as in the shared-memory network.
__global__ void k_topc_warp(const float *v, const int *ix, int n, int C, float *ov, int *oi, int vs = 0, int os = 0) {
    __shared__ float sv[1024]; __shared__ int si[1024];
    v += (size_t)blockIdx.y * vs; if (ix) ix += (size_t)blockIdx.y * vs; ov += (size_t)blockIdx.y * os; oi += (size_t)blockIdx.y * os;
    const int t = threadIdx.x, i = blockIdx.x * 1024 + t;
    float a = i < n ? v[i] : -INFINITY; int id = i < n ? (ix ? ix[i] : i) : 0x7fffffff;
    for (int k = 2; k <= 1024; k <<= 1) {
        int j = k >> 1;
        if (j >= 32) {
            sv[t] = a; si[t] = id; __syncthreads();
            for (; j >= 32; j >>= 1) {
                const int p = t ^ j;
                if (p > t) {
                    const bool pb = sv[p] > sv[t] || (sv[p] == sv[t] && si[p] < si[t]), tb = sv[t] > sv[p] || (sv[t] == sv[p] && si[t] < si[p]);
                    if ((t & k) == 0 ? pb : tb) { const float b = sv[t]; sv[t] = sv[p]; sv[p] = b; const int q = si[t]; si[t] = si[p]; si[p] = q; }
                }
                __syncthreads();
            }
            // Every thread reads its own cell, and is the only one that
            // writes that cell when the next cross-warp phase starts.
            a = sv[t]; id = si[t];
        }
        for (; j; j >>= 1) {
            const float b = __shfl_xor_sync(0xffffffffu, a, j); const int q = __shfl_xor_sync(0xffffffffu, id, j);
            const bool better = ((t & j) == 0) == ((t & k) == 0);
            const bool swap = better ? (b > a || (b == a && q < id)) : (a > b || (a == b && id < q));
            if (swap) { a = b; id = q; }
        }
    }
    if (t < C) { ov[blockIdx.x * C + t] = a; oi[blockIdx.x * C + t] = id; }
}
// The full head's rows of the C candidates (a warp each, the head's own products), then the first of them and its chance.
__global__ void k_head_rows(int kind, const uint8_t *W, const uint8_t *SC, int cols, const float *x, const int *cand, int C, float *y) {
    const int c = blockIdx.x * (LT / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (c >= C) return;   // a whole warp
    const lin_t a = lin_row(kind, W, SC, cand[c], cols, x, lane);
    if (lane == 0) y[c] = (float)a;
}
__global__ void k_screen_pick(const float *y, const int *cand, int C, int *tok, float *prob) {   // one warp, C <= 64
    const int lane = threadIdx.x; float v = -INFINITY; int i = 0x7fffffff;
    for (int c = lane; c < C; c += 32) top_red(v, i, y[c], cand[c]);
    for (int o = 16; o; o >>= 1) { const float v2 = __shfl_xor_sync(0xffffffffu, v, o); const int i2 = __shfl_xor_sync(0xffffffffu, i, o); top_red(v, i, v2, i2); }
    float z = 0; for (int c = lane; c < C; c += 32) z += expf(y[c] - v);
    for (int o = 16; o; o >>= 1) z += __shfl_xor_sync(0xffffffffu, z, o);
    if (lane == 0) { *tok = i; *prob = 1.0f / z; }
}
// The embeddings of P positions, each into the streams of its own position; the first one's position into the cell.
// The positions of a window's rows, each its own: rows[r] = *posc + r.
__global__ void k_posrows(const int *posc, int *rows, int P) { if (threadIdx.x < P) rows[threadIdx.x] = *posc + threadIdx.x; }
__global__ void k_embed_b(const float *e, float *st, int *posc, int pos, int P) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i == 0) *posc = pos; if (i >= (size_t)P * nD) return;
    const size_t p = i / nD, d = i % nD; const float v = e[i];
    for (int s = 0; s < nS; ++s) st[(p * nS + s) * nD + d] = v;
}
__global__ void k_table(const EP *from, EP *to) { from += blockIdx.x; to += blockIdx.x; if (threadIdx.x < sizeof(EP) / 4) ((uint32_t *)to)[threadIdx.x] = ((const uint32_t *)from)[threadIdx.x]; }
// g_exp_fast (--bench only, a measure of time: the numbers are not the release's): k_exp1's tanh in float, not double
__device__ __forceinline__ auto expert_scale_row(const uint8_t *matrix, int rows, int columns, int row) {
#ifdef M5_ROW2_RESIDENT
    return M5Row2ScaleRow(matrix, rows, columns / 4, row, g_row2_exceptions);
#else
    (void)rows; return matrix + (size_t)row * columns;
#endif
}
__device__ int g_exp_fast = 0;
__global__ void k_exp1(const EP *epp, const float *z, float *h, int bf, int aq) {
    __shared__ float v[32];
    __shared__ lin_t part[32][ET];
    const EP &ep = epp[blockIdx.y]; z += (size_t)blockIdx.y * mEL; h += (size_t)blockIdx.y * mEK * mEH;
    const int k = blockIdx.x / (mEH / 32), row = threadIdx.x / ET, j = threadIdx.x % ET, r = (blockIdx.x % (mEH / 32)) * 32 + row;
    const uint8_t *w = ep.p[k] + (size_t)r * (mEL / 2);
    const auto sc = expert_scale_row(ep.p[k] + e1c, mEH, mEL / 32, r);
    lin_t a = 0;
    for (int g = j; g < mEL / 8; g += ET) a = fp4_word(a, ((const uint32_t *)w)[g], e8m0_val(sc[g >> 2]), (const float4 *)z + 2 * g);   // a word is eight weights
    part[row][j] = a;
    __syncthreads();
    float y = 0;
    if (j == 0) {                                            // the row's first thread adds the parts in their order
        a = 0; for (int i = 0; i < ET; ++i) a += part[row][i];
        const float tn = g_exp_fast ? tanhf((float)a / clampc) : (float)tanh((double)((float)a / clampc));
        y = clampc * tn;
        y = y > 0 ? y : 0.0f;
        y = bf16r(y * y, bf);
        v[row] = y;
    }
    __syncthreads();
    if (j) return;
    if (aq) {
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
        if (!(amax > 0)) y = 0;
        else {
            const float pp = amax * bitsf(0x3b124925u);
            int e; const float m = frexpf(pp, &e);
            int ex = m > 0.5f ? e : e - 1;
            ex = ex < -127 ? -127 : ex > 127 ? 127 : ex;
            const float s = ldexpf(1.0f, ex);
            y = e4m3_rne(y / s) * s;
        }
    }
    h[(size_t)k * mEH + r] = y;
}
// r = sum over the experts, in the order of their index, of (W2 h) * weight: one block per latent row.
// One block per latent row, a warp per chosen expert: lane l has the words l, l + 32, ... of the expert's row. The
// experts' sums are weighted and added in the order of their index.
__global__ void k_exp2(const EP *epp, const float *h, float *r) {
    const EP &ep = epp[blockIdx.y]; h += (size_t)blockIdx.y * mEK * mEH; r += (size_t)blockIdx.y * mEL;
    __shared__ float part[mEK];
    const int row = blockIdx.x, k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint8_t *w = ep.p[k] + e1c + e1s + (size_t)row * (mEH / 2);
    const auto sc = expert_scale_row(ep.p[k] + e1c + e1s + e2c, mEL, mEH / 32, row);
    const float4 *x = (const float4 *)(h + (size_t)k * mEH);
    lin_t a = 0;
    for (int g = lane; g < mEH / 8; g += 32) a = fp4_word(a, ((const uint32_t *)w)[g], e8m0_val(sc[g >> 2]), x + 2 * g);
    a = warp_sum(a);
    if (lane == 0) part[k] = (float)a;
    __syncthreads();
    if (threadIdx.x) return;
    float acc = 0;
    for (int i = 0; i < mEK; ++i) acc = acc + part[i] * ep.w[i];
    r[row] = acc;
}

// --exp-v2 and --exp-group: tried in s54, the same bits, left off. --exp-v2 13 % quicker cold at one position but the
// engine's window 1 0.16 ms a round slower; --exp-group slower everywhere (the kernels wait on latency, not bytes, and
// it has fewer loads in flight than the old grid).
// --exp-v2 (step 1): k_exp1 and k_exp2 with every word of a thread loaded before any is used (the loads in flight
// together, not one after another) and k_exp1's activations in shared memory. Each thread has the same words, in the
// same order, and the sums are added in the same tree: the same bits.
static_assert((mEL / 8) % ET == 0 && (mEH / 8) % 32 == 0 && mEL % 4 == 0, "a thread's words in whole steps");
constexpr int NW1 = mEL / 8 / ET, NW2 = mEH / 8 / 32;
__device__ __forceinline__ float exp1_act(lin_t a, int bf) {
    const float tn = (float)tanh((double)((float)a / clampc));
    float y = clampc * tn; y = y > 0 ? y : 0.0f; return bf16r(y * y, bf);
}
__device__ __forceinline__ float exp1_quant(float y, const float *v) {   // a group of 32 rows (as k_exp1)
    float amax = 0;
    for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[i]));
    if (!(amax > 0)) return 0;
    const float pp = amax * bitsf(0x3b124925u);
    int e; const float m = frexpf(pp, &e);
    int ex = m > 0.5f ? e : e - 1;
    ex = ex < -127 ? -127 : ex > 127 ? 127 : ex;
    const float s = ldexpf(1.0f, ex);
    return e4m3_rne(y / s) * s;
}
__global__ void k_exp1b(const EP *epp, const float *z, float *h, int bf, int aq) {
    __shared__ float v[32]; __shared__ lin_t part[32][ET]; __shared__ float4 zs[mEL / 4];
    const EP &ep = epp[blockIdx.y]; z += (size_t)blockIdx.y * mEL; h += (size_t)blockIdx.y * mEK * mEH;
    const int k = blockIdx.x / (mEH / 32), row = threadIdx.x / ET, j = threadIdx.x % ET, r = (blockIdx.x % (mEH / 32)) * 32 + row;
    const uint8_t *w = ep.p[k] + (size_t)r * (mEL / 2);
    const auto sc = expert_scale_row(ep.p[k] + e1c, mEH, mEL / 32, r);
    uint32_t q[NW1]; uint8_t s8[NW1];
#pragma unroll
    for (int s = 0; s < NW1; ++s) { const int g = j + ET * s; q[s] = ((const uint32_t *)w)[g]; s8[s] = sc[g >> 2]; }
    for (int i = threadIdx.x; i < mEL / 4; i += blockDim.x) zs[i] = ((const float4 *)z)[i];
    __syncthreads();
    lin_t a = 0;
#pragma unroll
    for (int s = 0; s < NW1; ++s) { const int g = j + ET * s; a = fp4_word(a, q[s], e8m0_val(s8[s]), zs + 2 * g); }
    part[row][j] = a;
    __syncthreads();
    float y = 0;
    if (j == 0) { a = 0; for (int i = 0; i < ET; ++i) a += part[row][i]; y = exp1_act(a, bf); v[row] = y; }
    __syncthreads();
    if (j) return;
    if (aq) y = exp1_quant(y, v);
    h[(size_t)k * mEH + r] = y;
}
__global__ void k_exp2b(const EP *epp, const float *h, float *r) {
    const EP &ep = epp[blockIdx.y]; h += (size_t)blockIdx.y * mEK * mEH; r += (size_t)blockIdx.y * mEL;
    __shared__ float part[mEK];
    const int row = blockIdx.x, k = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint8_t *w = ep.p[k] + e1c + e1s + (size_t)row * (mEH / 2);
    const auto sc = expert_scale_row(ep.p[k] + e1c + e1s + e2c, mEL, mEH / 32, row);
    const float4 *x = (const float4 *)(h + (size_t)k * mEH);
    uint32_t q[NW2]; uint8_t s8[NW2];
#pragma unroll
    for (int s = 0; s < NW2; ++s) { const int g = lane + 32 * s; q[s] = ((const uint32_t *)w)[g]; s8[s] = sc[g >> 2]; }
    lin_t a = 0;
#pragma unroll
    for (int s = 0; s < NW2; ++s) { const int g = lane + 32 * s; a = fp4_word(a, q[s], e8m0_val(s8[s]), x + 2 * g); }
    a = warp_sum(a);
    if (lane == 0) part[k] = (float)a;
    __syncthreads();
    if (threadIdx.x) return;
    float acc = 0;
    for (int i = 0; i < mEK; ++i) acc = acc + part[i] * ep.w[i];
    r[row] = acc;
}
// --exp-group (step 2): the window's P positions' choices grouped by expert (k_plan: an expert is its place, the
// first to choose it first), and each expert's words read once for every position that chose it: k_exp1g a block a
// tile of 32 rows of an expert, k_exp2g a block a latent row and a warp an expert. Each position's sums have the
// words, the order and the tree they had in k_exp1b and k_exp2b: the same bits.
constexpr int GP = 8;
struct GPlan { const uint8_t *up[GP * mEK]; int n[GP * mEK]; int8_t pp[GP * mEK][GP], kk[GP * mEK][GP]; int nu; };
__global__ void k_plan(const EP *ep, int P, GPlan *g) {
    if (threadIdx.x) return;
    int nu = 0;
    for (int p = 0; p < P; ++p) for (int k = 0; k < mEK; ++k) {
        const uint8_t *a = ep[p].p[k]; int u = 0; while (u < nu && g->up[u] != a) ++u;
        if (u == nu) { g->up[u] = a; g->n[u] = 0; ++nu; }
        const int i = g->n[u]++; g->pp[u][i] = (int8_t)p; g->kk[u][i] = (int8_t)k;
    }
    g->nu = nu;
}
template <int NP>                                            // NP: the most positions an expert can have (the window's P)
__global__ void k_exp1g(const GPlan *g, const float *z, float *h, int bf, int aq) {
    __shared__ float v[32]; __shared__ lin_t part[32][ET]; __shared__ float4 zs[NP][mEL / 4];
    const int u = blockIdx.x / (mEH / 32); if (u >= g->nu) return;
    const int n = g->n[u], row = threadIdx.x / ET, j = threadIdx.x % ET, r = (blockIdx.x % (mEH / 32)) * 32 + row;
    const uint8_t *e = g->up[u], *w = e + (size_t)r * (mEL / 2);
    const auto sc = expert_scale_row(e + e1c, mEH, mEL / 32, r);
    uint32_t q[NW1]; uint8_t s8[NW1];
#pragma unroll
    for (int s = 0; s < NW1; ++s) { const int gw = j + ET * s; q[s] = ((const uint32_t *)w)[gw]; s8[s] = sc[gw >> 2]; }
    for (int i = 0; i < n; ++i) for (int t = threadIdx.x; t < mEL / 4; t += blockDim.x) zs[i][t] = ((const float4 *)(z + (size_t)g->pp[u][i] * mEL))[t];
    __syncthreads();
    lin_t a[NP];
#pragma unroll
    for (int i = 0; i < NP; ++i) a[i] = 0;
#pragma unroll
    for (int s = 0; s < NW1; ++s) {
        const int gw = j + ET * s; const float scv = e8m0_val(s8[s]);
#pragma unroll
        for (int i = 0; i < NP; ++i) if (i < n) a[i] = fp4_word(a[i], q[s], scv, zs[i] + 2 * gw);
    }
    for (int i = 0; i < n; ++i) {                            // a position at a time, the steps of k_exp1b
        part[row][j] = a[i];
        __syncthreads();
        float y = 0;
        if (j == 0) { lin_t b = 0; for (int t = 0; t < ET; ++t) b += part[row][t]; y = exp1_act(b, bf); v[row] = y; }
        __syncthreads();
        if (j == 0) { if (aq) y = exp1_quant(y, v); h[(size_t)g->pp[u][i] * mEK * mEH + (size_t)g->kk[u][i] * mEH + r] = y; }
        __syncthreads();
    }
}
constexpr int G2T = 256;                                      // k_exp2g's threads: eight warps, each taking every eighth expert
__global__ void __launch_bounds__(G2T) k_exp2g(const EP *epp, const GPlan *g, int P, const float *h, float *r) {
    __shared__ float part[GP][mEK];
    const int row = blockIdx.x, wp = threadIdx.x >> 5, nw = blockDim.x >> 5, lane = threadIdx.x & 31, nu = g->nu;
    for (int u = wp; u < nu; u += nw) {
        const uint8_t *e = g->up[u], *w = e + e1c + e1s + (size_t)row * (mEH / 2);
        const auto sc = expert_scale_row(e + e1c + e1s + e2c, mEL, mEH / 32, row);
        uint32_t q[NW2]; uint8_t s8[NW2];
#pragma unroll
        for (int s = 0; s < NW2; ++s) { const int gw = lane + 32 * s; q[s] = ((const uint32_t *)w)[gw]; s8[s] = sc[gw >> 2]; }
        const int n = g->n[u];
        for (int i = 0; i < n; ++i) {
            const int p = g->pp[u][i], k = g->kk[u][i];
            const float4 *x = (const float4 *)(h + (size_t)p * mEK * mEH + (size_t)k * mEH);
            lin_t a = 0;
#pragma unroll
            for (int s = 0; s < NW2; ++s) { const int gw = lane + 32 * s; a = fp4_word(a, q[s], e8m0_val(s8[s]), x + 2 * gw); }
            a = warp_sum(a);
            if (lane == 0) part[p][k] = (float)a;
        }
    }
    __syncthreads();
    if ((int)threadIdx.x >= P) return;
    const int p = threadIdx.x; float acc = 0;
    for (int i = 0; i < mEK; ++i) acc = acc + part[p][i] * epp[p].w[i];
    r[(size_t)p * mEL + row] = acc;
}

// THE SAME TWO PRODUCTS FOR 2 TO SP POSITIONS, AN EXPERT READ ONCE. Neighbouring positions choose many of the same
// experts. The blocks are those of k_exp1 and k_exp2, a set a position; the work on an expert is done by the first
// position that chose it, for all that did, and the others' blocks or warps end at once. Equal experts have equal places.
// A position's sum gets the products it had, in the order it had them.
constexpr int SP = 4;
// For a warp: the slot of the expert at (p, k) in each position, -1 where it is not chosen; false if an earlier position has it.
__device__ __forceinline__ bool exp_first(const EP *ep, int P, int p, int k, int *slot) {
    const int lane = threadIdx.x & 31; const uint8_t *mine = ep[p].p[k]; bool first = true;
    for (int q = 0; q < SP; ++q) {
        const unsigned m = __ballot_sync(0xffffffffu, q < P && lane < mEK && ep[q].p[lane < mEK ? lane : 0] == mine);
        slot[q] = m ? __ffs(m) - 1 : -1; if (m && q < p) first = false;
    }
    return first;
}
// fp4_word for every position that has the expert: the eight weights decoded once. x: where each position's inputs begin.
__device__ __forceinline__ void fp4_words(lin_t *a, const int *slot, uint32_t q, float sc, const float4 *const *x, int at) {
    lin_t w[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) w[i] = (lin_t)(e2m1_val((q >> (4 * i)) & 15u) * sc);
    #pragma unroll
    for (int p = 0; p < SP; ++p) if (slot[p] >= 0) {
        const float4 u = x[p][at], v = x[p][at + 1];
        a[p] += w[0] * (lin_t)u.x; a[p] += w[1] * (lin_t)u.y; a[p] += w[2] * (lin_t)u.z; a[p] += w[3] * (lin_t)u.w;
        a[p] += w[4] * (lin_t)v.x; a[p] += w[5] * (lin_t)v.y; a[p] += w[6] * (lin_t)v.z; a[p] += w[7] * (lin_t)v.w;
    }
}
__global__ void k_exp1s(const EP *ep, int P, const float *z, float *h, int bf, int aq) {
    __shared__ float v[SP][32]; __shared__ lin_t part[SP][32][ET];
    const int k = blockIdx.x / (mEH / 32), row = threadIdx.x / ET, j = threadIdx.x % ET, r = (blockIdx.x % (mEH / 32)) * 32 + row;
    int slot[SP]; if (!exp_first(ep, P, blockIdx.y, k, slot)) return;   // every warp of the block the same answer
    const uint8_t *e = ep[blockIdx.y].p[k], *w = e + (size_t)r * (mEL / 2);
    const auto sc = expert_scale_row(e + e1c, mEH, mEL / 32, r);
    const float4 *x[SP]; lin_t a[SP];
    for (int p = 0; p < SP; ++p) { a[p] = 0; x[p] = (const float4 *)(z + (size_t)p * mEL); }
    for (int g = j; g < mEL / 8; g += ET) fp4_words(a, slot, ((const uint32_t *)w)[g], e8m0_val(sc[g >> 2]), x, 2 * g);
    for (int p = 0; p < SP; ++p) part[p][row][j] = a[p];
    __syncthreads();
    if (j == 0) for (int p = 0; p < SP; ++p) if (slot[p] >= 0) {   // from here on k_exp1's steps, a position at a time
        lin_t t = 0; for (int i = 0; i < ET; ++i) t += part[p][row][i];
        const float tn = (float)tanh((double)((float)t / clampc));
        float y = clampc * tn;
        y = y > 0 ? y : 0.0f;
        v[p][row] = bf16r(y * y, bf);
    }
    __syncthreads();
    if (j) return;
    for (int p = 0; p < SP; ++p) if (slot[p] >= 0) {
        float y = v[p][row];
        if (aq) {
            float amax = 0;
            for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(v[p][i]));
            if (!(amax > 0)) y = 0;
            else {
                const float pp = amax * bitsf(0x3b124925u);
                int ee; const float m = frexpf(pp, &ee);
                int ex = m > 0.5f ? ee : ee - 1;
                ex = ex < -127 ? -127 : ex > 127 ? 127 : ex;
                const float s = ldexpf(1.0f, ex);
                y = e4m3_rne(y / s) * s;
            }
        }
        h[((size_t)p * mEK + slot[p]) * mEH + r] = y;
    }
}
// k_exp2 in two launches: every expert's sum of a latent row, for each position that chose it, into part [P][mEL][mEK];
// then each position's experts weighted and added in the order of their index.
__global__ void k_exp2s(const EP *ep, int P, const float *h, float *part) {
    const int row = blockIdx.x, k = threadIdx.x >> 5, lane = threadIdx.x & 31; int slot[SP];
    if (!exp_first(ep, P, blockIdx.y, k, slot)) return;      // a whole warp
    const uint8_t *e = ep[blockIdx.y].p[k] + e1c + e1s, *w = e + (size_t)row * (mEH / 2);
    const auto sc = expert_scale_row(e + e2c, mEL, mEH / 32, row);
    const float4 *x[SP]; lin_t a[SP];
    for (int p = 0; p < SP; ++p) { a[p] = 0; x[p] = (const float4 *)(h + ((size_t)p * mEK + (slot[p] < 0 ? 0 : slot[p])) * mEH); }
    for (int g = lane; g < mEH / 8; g += 32) fp4_words(a, slot, ((const uint32_t *)w)[g], e8m0_val(sc[g >> 2]), x, 2 * g);
    for (int p = 0; p < SP; ++p) if (slot[p] >= 0) { const lin_t t = warp_sum(a[p]); if (lane == 0) part[((size_t)p * mEL + row) * mEK + slot[p]] = (float)t; }
}
__global__ void k_exp2w(const EP *epp, const float *part, float *r) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x; if (row >= mEL) return;
    const EP &ep = epp[blockIdx.y]; part += ((size_t)blockIdx.y * mEL + row) * mEK;
    float acc = 0;
    for (int i = 0; i < mEK; ++i) acc = acc + part[i] * ep.w[i];
    r[(size_t)blockIdx.y * mEL + row] = acc;
}

// Tried in s56 and left off: the same bits, slower at 2 and 4 positions (P4 ten each 5.07 ms against 3.22 cold).
// --exp-tile (the form of the Qwen4 engine's k4_few and k_mmj): a block 8 warps and 64 rows of one expert, a warp 8
// rows as two groups of four rows of eight lanes, the lanes' chains those of k_exp1's threads (row r's chain j over
// the words j, j+8, ...); all of a lane's words and scales loaded before anything waits; every word multiplied into
// the chains of all the window's positions that chose the expert (k_plan's list), their activations in shared memory.
// A row's eight chains added in order by its first lane (shuffles, the old order), the groups of 32 rows for the
// rounding as k_exp1's. k_exp2t: a block 8 latent rows of one expert, a warp a row, its words once for every position,
// into part [P][mEL][mEK]; k_exp2w then adds each position's experts in the order of their index. The same bits.
constexpr int XR = 64, XG = 2;                                 // rows a block, groups of four rows a warp
static_assert(XR == 8 * 4 * XG && mEH % XR == 0 && XR % 32 == 0, "a block's rows in whole groups of 32");
template <int NP>
__global__ void __launch_bounds__(256) k_exp1t(const GPlan *g, const float *z, float *h, int bf, int aq) {
    __shared__ float4 zs[NP][mEL / 4]; __shared__ float vs[NP][XR];
    const int u = blockIdx.x / (mEH / XR); if (u >= g->nu) return;
    const int n = g->n[u], warp = threadIdx.x >> 5, lane = threadIdx.x & 31, j = lane & 7, rg = lane >> 3;
    const int r0 = (blockIdx.x % (mEH / XR)) * XR;
    const uint8_t *e = g->up[u];
    uint32_t q[XG][NW1]; uint8_t s8[XG][NW1];
#pragma unroll
    for (int gr = 0; gr < XG; ++gr) {
        const int r = r0 + warp * 4 * XG + gr * 4 + rg; const uint8_t *w = e + (size_t)r * (mEL / 2);
        const auto sc = expert_scale_row(e + e1c, mEH, mEL / 32, r);
#pragma unroll
        for (int s = 0; s < NW1; ++s) { const int gw = j + ET * s; q[gr][s] = ((const uint32_t *)w)[gw]; s8[gr][s] = sc[gw >> 2]; }
    }
    for (int i = 0; i < n; ++i) for (int t = threadIdx.x; t < mEL / 4; t += blockDim.x) zs[i][t] = ((const float4 *)(z + (size_t)g->pp[u][i] * mEL))[t];
    __syncthreads();
#pragma unroll
    for (int gr = 0; gr < XG; ++gr) {
        const int lr = warp * 4 * XG + gr * 4 + rg;            // the row within the block
#pragma unroll
        for (int i = 0; i < NP; ++i) {
            if (i >= n) break;
            lin_t a = 0;
#pragma unroll
            for (int s = 0; s < NW1; ++s) a = fp4_word(a, q[gr][s], e8m0_val(s8[gr][s]), zs[i] + 2 * (j + ET * s));
            lin_t b = 0;
#pragma unroll
            for (int t = 0; t < ET; ++t) b += __shfl_sync(0xffffffffu, a, (lane & ~7) + t);
            if (j == 0) vs[i][lr] = exp1_act(b, bf);
        }
    }
    __syncthreads();
    for (int x = threadIdx.x; x < n * XR; x += blockDim.x) {  // a value a thread: the group of 32 rows it is in, rounded
        const int i = x / XR, lr = x % XR; float y = vs[i][lr];
        if (aq) y = exp1_quant(y, &vs[i][lr & ~31]);
        h[(size_t)g->pp[u][i] * mEK * mEH + (size_t)g->kk[u][i] * mEH + r0 + lr] = y;
    }
}
constexpr int X2R = 8;                                        // k_exp2t: latent rows a block, a warp each
template <int NP>
__global__ void __launch_bounds__(32 * X2R) k_exp2t(const GPlan *g, const float *h, float *part) {
    const int u = blockIdx.x / (mEL / X2R); if (u >= g->nu) return;
    const int n = g->n[u], lane = threadIdx.x & 31, row = (blockIdx.x % (mEL / X2R)) * X2R + (threadIdx.x >> 5);
    const uint8_t *e = g->up[u] + e1c + e1s, *w = e + (size_t)row * (mEH / 2);
    const auto sc = expert_scale_row(e + e2c, mEL, mEH / 32, row);
    uint32_t q[NW2]; uint8_t s8[NW2];
#pragma unroll
    for (int s = 0; s < NW2; ++s) { const int gw = lane + 32 * s; q[s] = ((const uint32_t *)w)[gw]; s8[s] = sc[gw >> 2]; }
#pragma unroll
    for (int i = 0; i < NP; ++i) {
        if (i >= n) break;
        const int p = g->pp[u][i], k = g->kk[u][i];
        const float4 *x = (const float4 *)(h + (size_t)p * mEK * mEH + (size_t)k * mEH);
        lin_t a = 0;
#pragma unroll
        for (int s = 0; s < NW2; ++s) a = fp4_word(a, q[s], e8m0_val(s8[s]), x + 2 * (lane + 32 * s));
        a = warp_sum(a);
        if (lane == 0) part[((size_t)p * mEL + row) * mEK + k] = (float)a;
    }
}

// ---------------------------------------------------------------- kernels: feed-forward pieces
// y = R(relu(c * tanh(h / c))^2), float32 at every step. h may be y.
__global__ void k_relu2(const float *h, float *y, int n, int bf) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    const float tn = (float)tanh((double)(h[i] / clampc));
    float r = clampc * tn;
    r = r > 0 ? r : 0.0f;
    y[i] = bf16r(r * r, bf);
}
// r += y * w: one routed expert's output into the sum, in float32.
__global__ void k_axpy(float *r, const float *y, float w, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    r[i] = r[i] + y[i] * w;
}
__global__ void k_add(const float *a, const float *b, float *y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    y[i] = a[i] + b[i];
}
// (a + b) + c, or a + b when c is null, rounded once to BF16 when the rounding is on (the drafter's residual sums).
__global__ void k_addr(const float *a, const float *b, const float *c, float *y, int n, int bf) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    float v = a[i] + b[i]; if (c) v = v + c[i]; y[i] = bf16r(v, bf);
}
// w = w * c, then w = w * s (when s is given).
__global__ void k_scale(float *w, float c, const float *s, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= n) return;
    float v = w[i] * c;
    if (s) v = v * s[i];
    w[i] = v;
}

// ---------------------------------------------------------------- kernels: the Gated DeltaProduct mixer
// The causal depthwise convolution over time on q | k | v, then SiLU. hist: the last gCONV - 1 inputs, oldest first
// (zeros before the sequence starts); cw: [gC][gCONV], column gCONV - 1 multiplies the current token. The taps are
// added oldest first. The history moves one step.
__global__ void k_conv(float *hist, const float *in, const float *cw, float *y, int bf) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= gC) return;
    const float *w = cw + (size_t)c * gCONV;
    float a = hist[c] * w[0];
    for (int j = 1; j < gCONV - 1; ++j) a = a + hist[(size_t)j * gC + c] * w[j];
    a = a + in[c] * w[gCONV - 1];
    for (int j = 0; j < gCONV - 2; ++j) hist[(size_t)j * gC + c] = hist[(size_t)(j + 1) * gC + c];
    hist[(size_t)(gCONV - 2) * gC + c] = in[c];
    y[c] = bf16r(silu(a), bf);
}
// The convolution for P positions one after another: a thread a channel, the history moving a step a position.
template<bool Compact = false> __global__ void k_conv_b(float *hist, const float *in0, const float *cw, float *y0, int bf, int P, float *hsnap = nullptr) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= gC) return;
    const float *w = cw + (size_t)c * gCONV;
    if constexpr (Compact) if (hsnap) for (int j = 0; j < gCONV - 2; ++j)
        hsnap[(size_t)j * gC + c] = hist[(size_t)(j + 1) * gC + c];
    for (int p = 0; p < P; ++p) {
        const float *in = in0 + (size_t)p * gC; float *y = y0 + (size_t)p * gC;
        float a = hist[c] * w[0];
        for (int j = 1; j < gCONV - 1; ++j) a = a + hist[(size_t)j * gC + c] * w[j];
        a = a + in[c] * w[gCONV - 1];
        for (int j = 0; j < gCONV - 2; ++j) hist[(size_t)j * gC + c] = hist[(size_t)(j + 1) * gC + c];
        hist[(size_t)(gCONV - 2) * gC + c] = in[c];
        y[c] = bf16r(silu(a), bf);
        if (hsnap) {
            if constexpr (Compact) hsnap[((size_t)p + gCONV - 2) * gC + c] = in[c];
            else for (int j = 0; j < gCONV - 1; ++j) hsnap[((size_t)p * (gCONV - 1) + j) * gC + c] = hist[(size_t)j * gC + c];   // the history after this position
        }
    }
}
// One token of the recurrence, one block per head. S: [gH][gV][gK] float32, zero at the start. c: the convolved q | k | v.
//   S <- S * exp(log decay),  log decay = -exp(A_log) * softplus(decay + dt_bias)
//   three times:  kn = k / |k|;  r = v - S kn;  S <- S + (sigmoid(beta) * r) (x) kn
//   o = S (q / |q|) * gK^-0.5
// with z / |z| = z * rsqrt(sum z^2 + 1e-6). A thread owns rows of S (one value index); the normalised key is shared.
constexpr int gRT = BT / gV, gNP = 16;                       // threads a row of the state; parts of a sum of squares
static_assert(BT % gV == 0 && gK % gRT == 0 && gK % gNP == 0 && gK <= BT && gNP <= BT, "the GDP state's rows split evenly over a block");
// 1 / sqrt(sum z^2 + 1e-6) for the gK values of z, the same for every thread: gNP strided parts, added in their order.
__device__ float gdp_rnorm(const float *z, lin_t *part, float *out) {
    const int t = threadIdx.x;
    lin_t a = 0;
    if (t < gNP) for (int i = t; i < gK; i += gNP) a += (lin_t)z[i] * (lin_t)z[i];
    part[t] = a;
    __syncthreads();
    if (t == 0) { lin_t s = 0; for (int i = 0; i < gNP; ++i) s += part[i]; *out = 1.0f / sqrtf((float)s + 1e-6f); }
    __syncthreads();
    return *out;
}
// One block per head; a row of the state has gRT threads, each with every gRT-th column. A row's product with the key
// is gRT strided parts, added in their order.
__global__ void k_gdp(float *S, const float *c, const float *decay, const float *beta, const float *alog, const float *dtb,
                      float *o, float oscale, int bf) {
    __shared__ lin_t part[BT];
    __shared__ float kn[gK];
    __shared__ float rsh;
    const int h = blockIdx.x, t = threadIdx.x, v = t / gRT, jt = t % gRT;
    float *row = S + ((size_t)h * gV + v) * gK;
    const float sp_in = decay[h] + dtb[h];
    const float sp = sp_in > 20.0f ? sp_in : (float)log1p((double)(float)exp((double)sp_in));
    const float ld = -(float)exp((double)alog[h]) * sp;
    const float g = (float)exp((double)ld);
    for (int k = jt; k < gK; k += gRT) row[k] = row[k] * g;
    for (int j = 0; j < gHH; ++j) {
        const float *kj = c + gQ + (size_t)(h * gHH + j) * gK, *vj = c + gQ + gKK + (size_t)(h * gHH + j) * gV;
        const float rn = gdp_rnorm(kj, part, &rsh);
        if (t < gK) kn[t] = kj[t] * rn;
        __syncthreads();
        const float b = sigm(beta[h * gHH + j]);
        lin_t a = 0;
        for (int k = jt; k < gK; k += gRT) a += (lin_t)row[k] * (lin_t)kn[k];
        part[t] = a;
        __syncthreads();
        lin_t d = 0;
        for (int i = 0; i < gRT; ++i) d += part[v * gRT + i];
        const float br = b * (vj[v] - (float)d);
        for (int k = jt; k < gK; k += gRT) row[k] = row[k] + br * kn[k];
        __syncthreads();                                     // kn and the parts are rewritten next
    }
    const float *qh = c + (size_t)h * gK;
    const float rn = gdp_rnorm(qh, part, &rsh);
    if (t < gK) kn[t] = qh[t] * rn;
    __syncthreads();
    lin_t a = 0;
    for (int k = jt; k < gK; k += gRT) a += (lin_t)row[k] * (lin_t)kn[k];
    part[t] = a;
    __syncthreads();
    if (jt) return;
    lin_t d = 0;
    for (int i = 0; i < gRT; ++i) d += part[v * gRT + i];
    o[h * gV + v] = bf16r((float)d * oscale, bf);
}
// The recurrence over P positions in their order, inside one launch: k_gdp's steps, position after position. The state
// is a recursion, so nothing of it is made wider: a position's numbers are those of the token read alone.
__global__ void k_gdp_b(float *S, const float *c0, const float *decay0, const float *beta0, const float *alog, const float *dtb,
                        float *o0, float oscale, int bf, int P) {
    __shared__ lin_t part[BT];
    __shared__ float kn[gK];
    __shared__ float rsh;
    const int h = blockIdx.x, t = threadIdx.x, v = t / gRT, jt = t % gRT;
    float *row = S + ((size_t)h * gV + v) * gK;
    for (int p = 0; p < P; ++p) {
        const float *c = c0 + (size_t)p * gC, *decay = decay0 + (size_t)p * gH, *beta = beta0 + (size_t)p * gH * gHH; float *o = o0 + (size_t)p * gOUT;
        const float sp_in = decay[h] + dtb[h];
        const float sp = sp_in > 20.0f ? sp_in : (float)log1p((double)(float)exp((double)sp_in));
        const float ld = -(float)exp((double)alog[h]) * sp;
        const float g = (float)exp((double)ld);
        for (int k = jt; k < gK; k += gRT) row[k] = row[k] * g;
        for (int j = 0; j < gHH; ++j) {
            const float *kj = c + gQ + (size_t)(h * gHH + j) * gK, *vj = c + gQ + gKK + (size_t)(h * gHH + j) * gV;
            const float rn = gdp_rnorm(kj, part, &rsh);
            if (t < gK) kn[t] = kj[t] * rn;
            __syncthreads();
            const float b = sigm(beta[h * gHH + j]);
            lin_t a = 0;
            for (int k = jt; k < gK; k += gRT) a += (lin_t)row[k] * (lin_t)kn[k];
            part[t] = a;
            __syncthreads();
            lin_t d = 0;
            for (int i = 0; i < gRT; ++i) d += part[v * gRT + i];
            const float br = b * (vj[v] - (float)d);
            for (int k = jt; k < gK; k += gRT) row[k] = row[k] + br * kn[k];
            __syncthreads();
        }
        const float *qh = c + (size_t)h * gK;
        const float rn = gdp_rnorm(qh, part, &rsh);
        if (t < gK) kn[t] = qh[t] * rn;
        __syncthreads();
        lin_t a = 0;
        for (int k = jt; k < gK; k += gRT) a += (lin_t)row[k] * (lin_t)kn[k];
        part[t] = a;
        __syncthreads();
        if (!jt) {
            lin_t d = 0;
            for (int i = 0; i < gRT; ++i) d += part[v * gRT + i];
            o[h * gV + v] = bf16r((float)d * oscale, bf);
        }
        __syncthreads();                                     // kn and the parts are rewritten by the next position
    }
}
// THE SAME RECURRENCE WITHOUT THE WAITS. What a step multiplies the state with (the normalised keys and query, the
// decay, the betas) depends on the inputs alone and not on the state, so k_gdp_pre makes it for every position and head
// at once, with k_gdp's own operations. k_gdp_rec then has nothing to wait for: a thread keeps its gK / gRT columns of
// its row in registers over all the positions, and the gRT parts of a row's product, which sit in one warp, are added
// in their order through the warp. Every number is made by the operations of k_gdp in k_gdp's order.
// pre, per position and head: decay, gHH betas (after the sigmoid), gHH keys of gK, the query of gK.
constexpr int gPRE = 1 + gHH + (gHH + 1) * gK;
constexpr int bVR = 4;
static_assert(gRT <= 32 && 32 % gRT == 0, "a row's threads sit in one warp");
__global__ void k_gdp_pre(const float *c0, const float *decay0, const float *beta0, const float *alog, const float *dtb, float *pre0) {
    __shared__ lin_t part[BT];
    __shared__ float rsh;
    const int h = blockIdx.x, p = blockIdx.y, t = threadIdx.x;
    const float *c = c0 + (size_t)p * gC, *decay = decay0 + (size_t)p * gH, *beta = beta0 + (size_t)p * gH * gHH;
    float *pre = pre0 + ((size_t)p * gH + h) * gPRE;
    if (t == 0) {
        const float sp_in = decay[h] + dtb[h];
        const float sp = sp_in > 20.0f ? sp_in : (float)log1p((double)(float)exp((double)sp_in));
        const float ld = -(float)exp((double)alog[h]) * sp;
        pre[0] = (float)exp((double)ld);
    }
    if (t < gHH) pre[1 + t] = sigm(beta[h * gHH + t]);
    for (int j = 0; j <= gHH; ++j) {                         // the gHH keys, then the query
        const float *z = j < gHH ? c + gQ + (size_t)(h * gHH + j) * gK : c + (size_t)h * gK;
        const float rn = gdp_rnorm(z, part, &rsh);
        if (t < gK) pre[1 + gHH + (size_t)j * gK + t] = z[t] * rn;
        __syncthreads();                                     // the parts are rewritten by the next
    }
}
template<bool Checkpoint, bool Replay> __device__ __forceinline__ void gdp_rec(float *S, const float *pre0, const float *c0,
                                                                               float *o0, float oscale, int bf, int P, float *snap, int capacity) {
    const int h = blockIdx.x, t = threadIdx.x, v = t / gRT, jt = t % gRT, lane0 = (t & 31) - jt;
    float *row = S + ((size_t)h * gV + v) * gK;
    float r[gK / gRT];
    for (int i = 0; i < gK / gRT; ++i) r[i] = row[jt + i * gRT];
    for (int p = 0; p < P; ++p) {
        const float *pre = pre0 + ((size_t)p * gH + h) * gPRE;
        const float *c = c0 + (size_t)p * (Replay ? gVV : gC);
        const float g = pre[0];
        for (int i = 0; i < gK / gRT; ++i) r[i] = r[i] * g;
        // A rollback needs only the update of its retained state, not the
        // query product. Its precomputed values and keys are unchanged.
        for (int j = 0; j < gHH + (Replay ? 0 : 1); ++j) {
            const float *kn = pre + 1 + gHH + (size_t)j * gK + jt;
            lin_t a = 0;
            for (int i = 0; i < gK / gRT; ++i) a += (lin_t)r[i] * (lin_t)kn[i * gRT];
            lin_t d = 0;
            for (int i = 0; i < gRT; ++i) d += __shfl_sync(0xffffffffu, a, lane0 + i);
            if (j < gHH) {
                const float br = pre[1 + j] * (c[(Replay ? 0 : gQ + gKK) + (size_t)(h * gHH + j) * gV + v] - (float)d);
                for (int i = 0; i < gK / gRT; ++i) r[i] = r[i] + br * kn[i * gRT];
            } else if constexpr (!Replay) { if (!jt) o0[(size_t)p * gOUT + h * gV + v] = bf16r((float)d * oscale, bf); }
        }
        if constexpr (!Replay) {
            const int slot = Checkpoint ? m5_state_snap_index(p + 1, capacity, true) : p;
            if (snap && slot >= 0) {
                float *sr = snap + ((size_t)slot * gH * gV + (size_t)h * gV + v) * gK;
                for (int i = 0; i < gK / gRT; ++i) sr[jt + i * gRT] = r[i];
            }
        }
    }
    for (int i = 0; i < gK / gRT; ++i) row[jt + i * gRT] = r[i];
}
__global__ void k_gdp_rec(float *S, const float *pre0, const float *c0, float *o0, float oscale, int bf, int P, float *snap = nullptr) {
    gdp_rec<false, false>(S, pre0, c0, o0, oscale, bf, P, snap, 0);
}
__global__ void k_gdp_rec_checkpoint(float *S, const float *pre0, const float *c0, float *o0, float oscale, int bf, int P, float *snap, int capacity) {
    gdp_rec<true, false>(S, pre0, c0, o0, oscale, bf, P, snap, capacity);
}
__global__ void k_gdp_rec_replay(float *S, const float *pre0, const float *values, int P) {
    gdp_rec<false, true>(S, pre0, values, nullptr, 0.0f, 0, P, nullptr, 0);
}

// One position, one launch: the three keys' and the query's norms at once (gNP threads each, the parts of
// gdp_rnorm), three barriers in all, then k_gdp_rec's recurrence out of shared memory. k_gdp's numbers.
static_assert((gHH + 1) * gNP <= BT, "the norms' parts fit a block");
__global__ void k_gdp1(float *S, const float *c, const float *decay, const float *beta, const float *alog, const float *dtb,
                       float *o, float oscale, int bf) {
    __shared__ lin_t part[(gHH + 1) * gNP];
    __shared__ float kn[(gHH + 1) * gK], rn[gHH + 1];
    const int h = blockIdx.x, t = threadIdx.x, v = t / gRT, jt = t % gRT, lane0 = (t & 31) - jt;
    float *row = S + ((size_t)h * gV + v) * gK;
    float r[gK / gRT];
    for (int i = 0; i < gK / gRT; ++i) r[i] = row[jt + i * gRT];
    const float *zs[gHH + 1];
    for (int j = 0; j < gHH; ++j) zs[j] = c + gQ + (size_t)(h * gHH + j) * gK;
    zs[gHH] = c + (size_t)h * gK;
    if (t < (gHH + 1) * gNP) {
        const float *z = zs[t / gNP]; const int t0 = t % gNP;
        lin_t a = 0;
        for (int i = t0; i < gK; i += gNP) a += (lin_t)z[i] * (lin_t)z[i];
        part[t] = a;
    }
    __syncthreads();
    if (t <= gHH) { lin_t q = 0; for (int i = 0; i < gNP; ++i) q += part[t * gNP + i]; rn[t] = 1.0f / sqrtf((float)q + 1e-6f); }
    __syncthreads();
    for (int i = t; i < (gHH + 1) * gK; i += BT) kn[i] = zs[i / gK][i % gK] * rn[i / gK];
    __syncthreads();
    const float sp_in = decay[h] + dtb[h];
    const float sp = sp_in > 20.0f ? sp_in : (float)log1p((double)(float)exp((double)sp_in));
    const float ld = -(float)exp((double)alog[h]) * sp;
    const float g = (float)exp((double)ld);
    for (int i = 0; i < gK / gRT; ++i) r[i] = r[i] * g;
    for (int j = 0; j <= gHH; ++j) {
        const float *k1 = kn + (size_t)j * gK + jt;
        lin_t a = 0;
        for (int i = 0; i < gK / gRT; ++i) a += (lin_t)r[i] * (lin_t)k1[i * gRT];
        lin_t d = 0;
        for (int i = 0; i < gRT; ++i) d += __shfl_sync(0xffffffffu, a, lane0 + i);
        if (j < gHH) {
            const float br = sigm(beta[h * gHH + j]) * (c[gQ + gKK + (size_t)(h * gHH + j) * gV + v] - (float)d);
            for (int i = 0; i < gK / gRT; ++i) r[i] = r[i] + br * k1[i * gRT];
        } else if (!jt) o[h * gV + v] = bf16r((float)d * oscale, bf);
    }
    for (int i = 0; i < gK / gRT; ++i) row[jt + i * gRT] = r[i];
}
constexpr int gMegaWindow = 8;
// One persistent CTA per GDP head across the verification window.
// Keep the recurrent state in registers and normalized keys in shared memory.
// Match k_gdp1's sum order and round before the output gate.
__global__ void k_gdp_mega(float *S, const float *cv, const float *dec, const float *bet,
                           const float *alog, const float *dtb, const float *gate, const float *w,
                           float *gy, float oscale, int bf, int P, float *snap) {
    __shared__ float out[gV];
    __shared__ lin_t sh[BT];
    constexpr int Q = gHH + 1, W = gMegaWindow;
    __shared__ lin_t part[W * Q * gNP];
    __shared__ float kn[W * Q * gK], rn[W * Q], decay[W], beta[W * gHH];
    const int h = blockIdx.x, t = threadIdx.x, v = t / gRT, jt = t % gRT, lane0 = (t & 31) - jt;
    float *row = S + ((size_t)h * gV + v) * gK;
    float r[gK / gRT];
    for (int i = 0; i < gK / gRT; ++i) r[i] = row[jt + i * gRT];
    // Work on every position before entering the sequential recurrence.
    if (t < P) {
        const float sp_in = dec[t * gH + h] + dtb[h];
        const float sp = sp_in > 20.0f ? sp_in : (float)log1p((double)(float)exp((double)sp_in));
        const float ld = -(float)exp((double)alog[h]) * sp;
        decay[t] = (float)exp((double)ld);
    }
    if (t < P * gHH) beta[t] = sigm(bet[(t / gHH * gH + h) * gHH + t % gHH]);
    for (int l = t; l < P * Q * gNP; l += BT) {
        const int col = l / gNP, j = col % Q;
        const float *c = cv + (col / Q) * gC;
        const float *z = j < gHH ? c + gQ + (h * gHH + j) * gK : c + h * gK;
        lin_t a = 0;
        for (int i = l % gNP; i < gK; i += gNP) {
            float x = z[i];
            kn[col * gK + i] = x;
            a += (lin_t)x * (lin_t)x;
        }
        part[l] = a;
    }
    __syncthreads();
    if (t < P * Q) {
        lin_t q = 0;
        for (int i = 0; i < gNP; ++i) q += part[t * gNP + i];
        rn[t] = 1.0f / sqrtf((float)q + 1e-6f);
    }
    __syncthreads();
    for (int i = t; i < P * Q * gK; i += BT) kn[i] *= rn[i / gK];
    __syncthreads();
    for (int p = 0; p < P; ++p) {
        const float *c = cv + p * gC;
        const float g = decay[p];
        for (int i = 0; i < gK / gRT; ++i) r[i] = r[i] * g;
        for (int j = 0; j <= gHH; ++j) {
            const float *k1 = kn + (size_t)(p * Q + j) * gK + jt;
            lin_t a = 0;
            for (int i = 0; i < gK / gRT; ++i) a += (lin_t)r[i] * (lin_t)k1[i * gRT];
            lin_t d = 0;
            for (int i = 0; i < gRT; ++i) d += __shfl_sync(0xffffffffu, a, lane0 + i);
            if (j < gHH) {
                const float br = beta[p * gHH + j] * (c[gQ + gKK + (size_t)(h * gHH + j) * gV + v] - (float)d);
                for (int i = 0; i < gK / gRT; ++i) r[i] = r[i] + br * k1[i * gRT];
            } else if (!jt) out[v] = bf16r((float)d * oscale, bf);
        }
        if (snap) {
            float *sr = snap + ((size_t)p * gOUT + h * gV + v) * gK;
            for (int i = 0; i < gK / gRT; ++i) sr[jt + i * gRT] = r[i];
        }
        __syncthreads();
        const int idx = p * gOUT + h * gV + t;
        const float z = t < gV ? out[t] * silu(gate[idx]) : 0.0f;
        const lin_t sum = block_sum_t<lin_t>((lin_t)z * (lin_t)z, sh);
        if (t < gV) {
            const float norm = 1.0f / sqrtf((float)(sum / gV) + eps);
            gy[idx] = bf16r(z * norm * w[h * gV + t], bf);
        }
        __syncthreads();
    }
    for (int i = 0; i < gK / gRT; ++i) row[jt + i * gRT] = r[i];
}

// The output gate and the grouped norm, one block per head: z = o * silu(gate); y = R(z * rsqrt(mean(z^2) + eps) * w).
__global__ void k_gdp_gate(const float *o, const float *gate, const float *w, float *y, int bf) {
    __shared__ lin_t sh[BT];
    const int h = blockIdx.x, t = threadIdx.x, bd = blockDim.x;
    o += (size_t)blockIdx.y * gOUT; gate += (size_t)blockIdx.y * gOUT; y += (size_t)blockIdx.y * gOUT;
    lin_t a = 0;
    for (int i = t; i < gV; i += bd) { const float z = o[h * gV + i] * silu(gate[h * gV + i]); a += (lin_t)z * (lin_t)z; }
    a = block_sum_t<lin_t>(a, sh);
    const float r = 1.0f / sqrtf((float)(a / gV) + eps);
    for (int i = t; i < gV; i += bd) { const float z = o[h * gV + i] * silu(gate[h * gV + i]); y[h * gV + i] = bf16r(z * r * w[h * gV + i], bf); }
}

// Compact cache readers. The float32 specialization keeps vector loads and
// the existing sum order. Group is a compile-time constant for both stores.
template<int Group> struct KVFP8View {
    const uint8_t *codes; const float *scales;
    __device__ __forceinline__ float operator[](size_t i) const { return kv_fp8_value(codes, scales, i, Group); }
};
struct KVBF16View {
    const uint16_t *words;
    __device__ __forceinline__ float operator[](size_t i) const { return bitsf((uint32_t)words[i] << 16); }
};
__device__ __forceinline__ float4 kv4(const float *values, size_t i) { return *(const float4 *)(values + i); }
__device__ __forceinline__ float4 kv4(float *values, size_t i) { return kv4((const float *)values, i); }
template<int Group> __device__ __forceinline__ float4 kv4(KVFP8View<Group> values, size_t i) {
    // Four consecutive dimensions start at a four-byte boundary and share
    // a scale; both supported group widths are multiples of four.
    const uint32_t c = *(const uint32_t *)(values.codes + i);
    const float s = values.scales[i / Group];
    return make_float4(bitsf(m5_kv_e4m3_bits((uint8_t)c)) * s, bitsf(m5_kv_e4m3_bits((uint8_t)(c >> 8))) * s,
                       bitsf(m5_kv_e4m3_bits((uint8_t)(c >> 16))) * s, bitsf(m5_kv_e4m3_bits((uint8_t)(c >> 24))) * s);
}
__device__ __forceinline__ float4 kv4(KVBF16View values, size_t i) {
    const uint2 b = *(const uint2 *)(values.words + i);
    return make_float4(bitsf(b.x << 16), bitsf(b.x & 0xffff0000u), bitsf(b.y << 16), bitsf(b.y & 0xffff0000u));
}
// ---------------------------------------------------------------- kernels: sparse attention and its indexer
// One block per query head: p = softmax over the selected positions of (q . K_s) * scale, o = R(sum_s p_s V_s).
// K, V: [n][aHD], one key/value head. mask: one byte per position, or null for all of them. sc: [aQH][ctx] scratch.
// The softmax is PyTorch's: exp(x - max), then times the reciprocal of the sum.
// The attention of one token over the positions 0 .. *posp, in three launches.
// Scores: a warp a position reads the position's key once and makes its product with every head's query; a lane has
// eight of the key's values, and a product is the 32 lanes' sums added by the fixed tree. The launch covers a fixed
// number of positions; warps beyond the token's own return.
static_assert(aHD % 4 == 0, "a key is read four values at a time");
template<class KStore> __global__ void k_ascore(const float *q, KStore K, const int *posp, float scale, float *sc, int ctx) {
    const int n = *posp + 1 + blockIdx.y, i = blockIdx.x * (BT / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (i >= n) return;                                      // a whole warp
    q += (size_t)blockIdx.y * aOUT; sc += (size_t)blockIdx.y * aQH * ctx;   // a position of a batch sees up to itself
    const size_t key = (size_t)i * aHD;
    for (int h = 0; h < aQH; ++h) {
        const float4 *qh = (const float4 *)(q + (size_t)h * aHD);
        lin_t d = 0;
        for (int g = lane; g < aHD / 4; g += 32) {
            const float4 a = qh[g], b = kv4(K, key + (size_t)g * 4);
            d += (lin_t)a.x * (lin_t)b.x; d += (lin_t)a.y * (lin_t)b.y; d += (lin_t)a.z * (lin_t)b.z; d += (lin_t)a.w * (lin_t)b.w;
        }
        d = warp_sum(d);
        if (lane == 0) sc[(size_t)h * ctx + i] = (float)d * scale;
    }
}
// One bit per selected score. Within each original thread, enumerate positions
// t + BT*k in increasing k so even the floating-point sum order is unchanged.
template<int Words> __global__ void k_softbits(const int *idx, float *scores, int ctx) {
    __shared__ unsigned bits[Words][BT];
    __shared__ float maxima[BT/32];
    __shared__ lin_t sh[BT];
    const int t=threadIdx.x;
    float *s=scores+((size_t)blockIdx.y*aQH+blockIdx.x)*ctx;
    idx+=blockIdx.y*aTOPK;
    for(int w=0;w<Words;++w) bits[w][t]=0;
    __syncthreads();
    float mx=bitsf(0xFF800000u);
    for(int k=t;k<aTOPK;k+=BT){
        int i=idx[k];
        if(i>=0){
            atomicOr(&bits[i/(32*BT)][i%BT],1u<<((i/BT)%32));
            mx=fmaxf(mx,s[i]);
        }
    }
    for(int d=16;d;d>>=1) mx=fmaxf(mx,__shfl_xor_sync(0xffffffffu,mx,d));
    if((t&31)==0) maxima[t/32]=mx;
    __syncthreads();
    for(int w=0;w<BT/32;++w) mx=fmaxf(mx,maxima[w]);
    lin_t sum=0;
    for(int w=0;w<Words;++w){
        unsigned b=bits[w][t];
        while(b){
            int i=t+BT*(w*32+__ffs(b)-1);
            float e=(float)exp((double)(s[i]-mx));
            s[i]=e; sum+=(lin_t)e;
            b&=b-1;
        }
    }
    sum=block_sum_t<lin_t>(sum,sh);
    __syncthreads(); // normalization below uses list order, so the writer may be another thread
    const float inv=1.0f/(float)sum;
    for(int k=t;k<aTOPK;k+=BT){
        int i=idx[k]; if(i>=0) s[i]*=inv;
    }
}

// Softmax over the positions, a block a head; with a mask only its positions count.
// W: a window's rows past aTOPK, or attention_rows' row: whether the mask counts is decided here by the row's n, a row's
// mask mstr apart. Without W the kernel is as it was (s62: the test in every launch cost 0.48 ms a round below 2,048).
template <bool W = false> __global__ void k_asoft(const uint8_t *mask, const int *posp, float *sc, int ctx, int mstr = 0) {
    __shared__ lin_t sh[BT];
    __shared__ float shm[BT];
    const int n = *posp + 1 + blockIdx.y, h = blockIdx.x, t = threadIdx.x, bd = blockDim.x;
    if (W) { if (n <= aTOPK) mask = nullptr; else if (mask) mask += (size_t)blockIdx.y * mstr; }   // the indexer chose nothing: every position
    float *s = sc + ((size_t)blockIdx.y * aQH + h) * ctx;
    float mx = bitsf(0xFF800000u);                           // -inf
    for (int i = t; i < n; i += bd) if (!mask || mask[i]) mx = fmaxf(mx, s[i]);
    shm[t] = mx;
    __syncthreads();
    for (int i = 0; i < bd; ++i) mx = fmaxf(mx, shm[i]);
    lin_t a = 0;
    for (int i = t; i < n; i += bd) {
        if (mask && !mask[i]) continue;
        const float ev = (float)exp((double)(s[i] - mx));
        s[i] = ev; a += (lin_t)ev;
    }
    a = block_sum_t<lin_t>(a, sh);
    const float inv = 1.0f / (float)a;
    for (int i = t; i < n; i += bd) if (!mask || mask[i]) s[i] = s[i] * inv;
}
// The values weighted by the scores, a block a head: aMT threads a value dimension, each with every aMT-th position;
// their sums are added in their order.
constexpr int aMT = 4;
static_assert(aHD * aMT <= 1024, "a block has a thread for every part of every value dimension");
template<bool W = false, class VStore = const float *> __global__ void k_amix(VStore V, const uint8_t *mask, const int *posp, const float *sc, int ctx, float *o, int bf, int mstr = 0) {
    __shared__ lin_t part[aMT][aHD];
    const int n = *posp + 1 + blockIdx.y, h = blockIdx.x, d = threadIdx.x % aHD, j = threadIdx.x / aHD;
    if (W) { if (n <= aTOPK) mask = nullptr; else if (mask) mask += (size_t)blockIdx.y * mstr; }
    const float *s = sc + ((size_t)blockIdx.y * aQH + h) * ctx; o += (size_t)blockIdx.y * aOUT;
    lin_t acc = 0;
    for (int i = j; i < n; i += aMT) if (!mask || mask[i]) acc += (lin_t)s[i] * (lin_t)V[(size_t)i * aHD + d];
    part[j][d] = acc;
    __syncthreads();
    if (j) return;
    acc = 0; for (int k = 0; k < aMT; ++k) acc += part[k][d];
    o[h * aHD + d] = bf16r((float)acc, bf);
}
// The indexer's choice on the card: mask[i] = 1 for the aTOPK positions with the largest score, equal scores the earlier
// position first, as the host's stable sort chose them. The aTOPK-th largest is found digit by digit (11, 11 and 10 bits
// of the score's place in the order of the floats). The positions are split into stretches of ISEG, a block each, so the
// work is spread over the card: launch d (0, 1, 2) counts digit d of its stretch into a row of its own, launch 3 writes
// the mask. Each launch first finds the digit before it from all the rows: every block the same, so nothing is waited for
// between blocks. Of the positions with exactly the last score the first `need` count; the rows say how many lie in the
// stretches before. With aTOPK positions or fewer it does nothing.
constexpr int IMT = 1024, ISEG = 4096, IBIN = 2048;
static_assert(ISEG == IMT * 4, "a thread has four positions side by side");
struct ISel { uint32_t T; int need; };
// A window's rows (grid y): row y at position *posp + y, with its own scores, counts, digits and mask (sstr, hstr, mstr apart).
template <bool W = false> __global__ void k_imask(const float *score, const int *posp, int d, int *hist, ISel *st, uint8_t *mask, int sstr = 0, int hstr = 0, int mstr = 0) {
    __shared__ int h[IBIN]; __shared__ int part[IBIN / 32]; __shared__ ISel now; __shared__ int cnt[IMT / 32];
    if (W) { score += (size_t)blockIdx.y * sstr; hist += (size_t)blockIdx.y * hstr; st += blockIdx.y * 3; mask += (size_t)blockIdx.y * mstr; }
    const int n = *posp + 1 + (W ? blockIdx.y : 0), t = threadIdx.x, wi = t >> 5, lane = t & 31, b = blockIdx.x, i0 = b * ISEG + t * 4; if (n <= aTOPK || b * ISEG >= n) return;
    const int rows = (n + ISEG - 1) / ISEG;
    const auto order = [](float f) { const uint32_t u = fbits(f + 0.0f); return u >> 31 ? ~u : u | 0x80000000u; };   // a larger score, a larger number; -0 is 0
    const auto shift = [](int k) { return k == 0 ? 21 : k == 1 ? 10 : 0; };
    uint32_t T = 0; int need = aTOPK, digit = 0;
    if (d) {                                                 // the digit d - 1, from every stretch's count
        const int *hp = hist + (size_t)(d - 1) * IBIN; const int stride = 3 * IBIN; int a0 = 0, a1 = 0;
        for (int r = 0; r < rows; ++r) { a0 += hp[(size_t)r * stride + t]; a1 += hp[(size_t)r * stride + t + IMT]; }
        h[t] = a0; h[t + IMT] = a1;
        for (int o = 16; o; o >>= 1) { a0 += __shfl_xor_sync(0xffffffffu, a0, o); a1 += __shfl_xor_sync(0xffffffffu, a1, o); }
        if (lane == 0) { part[wi] = a0; part[wi + IMT / 32] = a1; }
        __syncthreads();
        if (t == 0) {
            ISel p; p.T = 0; p.need = aTOPK; if (d > 1) p = st[d - 2];
            int left = p.need, w = IBIN / 32 - 1; while (left > part[w]) left -= part[w--];
            int x = w * 32 + 31; while (left > h[x]) left -= h[x--];
            p.T |= (uint32_t)x << shift(d - 1); p.need = left; now = p; if (b == 0) st[d - 1] = p;
        }
        __syncthreads();
        T = now.T; need = now.need; digit = T & 1023u;
    }
    const float4 v = *(const float4 *)(score + i0); uint32_t u[4] = {order(v.x), order(v.y), order(v.z), order(v.w)};   // past the last position: read, never counted
    if (d < 3) {
        const int sh = shift(d), bits = d == 2 ? 10 : 11; const uint32_t above = d == 0 ? 0u : ~0u << (sh + bits);
        h[t] = 0; h[t + IMT] = 0;
        __syncthreads();
        for (int k = 0; k < 4; ++k) if (i0 + k < n && ((u[k] ^ T) & above) == 0) atomicAdd(&h[u[k] >> sh & ((1u << bits) - 1)], 1);
        __syncthreads();
        int *o = hist + ((size_t)b * 3 + d) * IBIN; o[t] = h[t]; o[t + IMT] = h[t + IMT];
        return;
    }
    int same = 0; for (int k = 0; k < 4; ++k) same += i0 + k < n && u[k] == T;
    int e = same, all = same;                                // the equal ones before this thread: in its warp, the warps before, the stretches before
    for (int o = 1; o < 32; o <<= 1) { const int g = __shfl_up_sync(0xffffffffu, e, o); if (lane >= o) e += g; }
    e -= same;
    for (int o = 16; o; o >>= 1) all += __shfl_xor_sync(0xffffffffu, all, o);
    if (lane == 0) cnt[wi] = all;
    __syncthreads();
    for (int w = 0; w < wi; ++w) e += cnt[w];
    if (lane == 0) { int c = 0; for (int r = 0; r < b; ++r) c += hist[((size_t)r * 3 + 2) * IBIN + digit]; part[wi] = c; }
    __syncthreads();
    e += part[wi];
    for (int k = 0; k < 4; ++k) if (i0 + k < n) mask[i0 + k] = u[k] > T || (u[k] == T && e++ < need);
}
// The positions the mask chose, in rising order (--mtp-sparse): k_mcount counts a stretch of ISEG a block, k_mlist
// writes each stretch's at the count of the stretches before it, a thread's four positions at its place in the block.
// A window's rows: grid y, row y at *posp + y with its mask mstr and its counts cstr apart, its list aTOPK apart. A row
// that sees aTOPK positions or fewer lists every one of them; the list's rest is -1.
__global__ void k_mcount(const uint8_t *mask, const int *posp, int *cnt, int mstr = 0, int cstr = 0) {
    __shared__ int w[IMT / 32];
    const int n = *posp + 1 + blockIdx.y, t = threadIdx.x, lane = t & 31, wi = t >> 5, i0 = blockIdx.x * ISEG + t * 4;
    mask += (size_t)blockIdx.y * mstr; cnt += (size_t)blockIdx.y * cstr; const bool all = n <= aTOPK;
    int c = 0; for (int k = 0; k < 4; ++k) c += i0 + k < n && (all || mask[i0 + k]);
    for (int o = 16; o; o >>= 1) c += __shfl_xor_sync(0xffffffffu, c, o);
    if (lane == 0) w[wi] = c;
    __syncthreads();
    if (t == 0) { int a = 0; for (int i = 0; i < IMT / 32; ++i) a += w[i]; cnt[blockIdx.x] = a; }
}
__global__ void k_mlist(const uint8_t *mask, const int *posp, const int *cnt, int *idx, int mstr = 0, int cstr = 0) {
    __shared__ int w[IMT / 32];
    const int n = *posp + 1 + blockIdx.y, t = threadIdx.x, lane = t & 31, wi = t >> 5, i0 = blockIdx.x * ISEG + t * 4;
    mask += (size_t)blockIdx.y * mstr; cnt += (size_t)blockIdx.y * cstr; idx += (size_t)blockIdx.y * aTOPK; const bool all = n <= aTOPK;
    if (blockIdx.x == 0) { const int m = all ? n : aTOPK; for (int k = m + t; k < aTOPK; k += IMT) idx[k] = -1; }   // a row with fewer than aTOPK
    int c = 0; for (int k = 0; k < 4; ++k) c += i0 + k < n && (all || mask[i0 + k]);
    int e = c; for (int o = 1; o < 32; o <<= 1) { const int g = __shfl_up_sync(0xffffffffu, e, o); if (lane >= o) e += g; }
    if (lane == 31) w[wi] = e;
    __syncthreads();
    if (t == 0) { int a = 0; for (int r = 0; r < (int)blockIdx.x; ++r) a += cnt[r]; for (int i = 0; i < IMT / 32; ++i) { const int v = w[i]; w[i] = a; a += v; } }
    __syncthreads();
    int o = w[wi] + e - c;
    for (int k = 0; k < 4; ++k) if (i0 + k < n && (all || mask[i0 + k])) idx[o++] = i0 + k;
}
// k_ascore and k_amix over the aTOPK listed positions (--mtp-sparse, the drafter's block): score j is position idx[j]'s
template<class KStore> __global__ void k_ascore_l(const float *q, KStore K, const int *idx, float scale, float *sc, int ctx) {
    const int j = blockIdx.x * (BT / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (j >= aTOPK) return;
    const size_t key = (size_t)idx[j] * aHD;
    for (int h = 0; h < aQH; ++h) {
        const float4 *qh = (const float4 *)(q + (size_t)h * aHD);
        lin_t d = 0;
        for (int g = lane; g < aHD / 4; g += 32) {
            const float4 a = qh[g], b = kv4(K, key + (size_t)g * 4);
            d += (lin_t)a.x * (lin_t)b.x; d += (lin_t)a.y * (lin_t)b.y; d += (lin_t)a.z * (lin_t)b.z; d += (lin_t)a.w * (lin_t)b.w;
        }
        d = warp_sum(d);
        if (lane == 0) sc[(size_t)h * ctx + j] = (float)d * scale;
    }
}
template<class VStore> __global__ void k_amix_l(VStore V, const int *idx, const float *sc, int ctx, float *o, int bf) {
    __shared__ lin_t part[aMT][aHD];
    const int h = blockIdx.x, d = threadIdx.x % aHD, j = threadIdx.x / aHD;
    const float *s = sc + (size_t)h * ctx;
    lin_t acc = 0;
    for (int i = j; i < aTOPK; i += aMT) acc += (lin_t)s[i] * (lin_t)V[(size_t)idx[i] * aHD + d];
    part[j][d] = acc;
    __syncthreads();
    if (j) return;
    acc = 0; for (int k = 0; k < aMT; ++k) acc += part[k][d];
    o[h * aHD + d] = bf16r((float)acc, bf);
}
// --attn-list, the trunk's token past aTOPK: the same bits as k_ascore and k_amix with the mask. A position's score is
// made alone (k_ascore's warp), so k_ascore_li makes the listed ones only, each at its own place; k_amix_li's thread j
// adds the listed positions i with i mod aMT = j in rising order, as k_amix's thread does skipping the unchosen.
template<class KStore> __global__ void k_ascore_li(const float *q, KStore K, const int *idx, float scale, float *sc, int ctx) {
    const int j = blockIdx.x * (BT / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (j >= aTOPK) return;
    q += (size_t)blockIdx.y * aOUT; sc += (size_t)blockIdx.y * aQH * ctx; idx += (size_t)blockIdx.y * aTOPK;   // a window's row
    const int i = idx[j]; if (i < 0) return;
    const size_t key = (size_t)i * aHD;
    for (int h = 0; h < aQH; ++h) {
        const float4 *qh = (const float4 *)(q + (size_t)h * aHD);
        lin_t d = 0;
        for (int g = lane; g < aHD / 4; g += 32) {
            const float4 a = qh[g], b = kv4(K, key + (size_t)g * 4);
            d += (lin_t)a.x * (lin_t)b.x; d += (lin_t)a.y * (lin_t)b.y; d += (lin_t)a.z * (lin_t)b.z; d += (lin_t)a.w * (lin_t)b.w;
        }
        d = warp_sum(d);
        if (lane == 0) sc[(size_t)h * ctx + i] = (float)d * scale;
    }
}
static_assert((aMT & (aMT - 1)) == 0, "a position's part is its index's low bits");
#if M5_HD == 256 && M5_TOPK == 2048
// Compact the selected positions by their contribution to the ordered sum.
// Each warp owns one consecutive chunk. Lane ranks and warp offsets are stable.
template<class VStore> __global__ void k_amix_group(VStore V, const int *idx, const float *sc, int ctx, float *o, int bf) {
    constexpr int NW = aHD * aMT / 32, Items = aTOPK / (NW * 32);
    static_assert(NW == 32 && aTOPK % (NW * 32) == 0 && aMT == 4);
    __shared__ int li[aMT][aTOPK], offsets[aMT][NW], lengths[aMT];
    __shared__ lin_t part[aMT][aHD];
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int h = blockIdx.x, d = t % aHD, j = t / aHD;
    idx += (size_t)blockIdx.y * aTOPK; o += (size_t)blockIdx.y * aOUT;
    int pos[Items], rank[Items], count[aMT] = {};
    #pragma unroll
    for (int k = 0; k < Items; ++k) {
        const int i = idx[(warp * Items + k) * 32 + lane];
        pos[k] = i; rank[k] = 0;
        #pragma unroll
        for (int g = 0; g < aMT; ++g) {
            const bool hit = i >= 0 && (i & (aMT - 1)) == g;
            unsigned bits = __ballot_sync(0xffffffffu, hit);
            if (hit) rank[k] = count[g] + __popc(bits & ((1u << lane) - 1));
            count[g] += __popc(bits);
        }
    }
    if (!lane) for (int g = 0; g < aMT; ++g) offsets[g][warp] = count[g];
    __syncthreads();
    if (warp < aMT) {
        int n = offsets[warp][lane], prefix = n;
        for (int delta = 1; delta < 32; delta <<= 1) {
            int v = __shfl_up_sync(0xffffffffu, prefix, delta);
            if (lane >= delta) prefix += v;
        }
        offsets[warp][lane] = prefix - n;
        if (lane == 31) lengths[warp] = prefix;
    }
    __syncthreads();
    for (int k = 0; k < Items; ++k) if (pos[k] >= 0) {
        int g = pos[k] & (aMT - 1);
        li[g][offsets[g][warp] + rank[k]] = pos[k];
    }
    __syncthreads();
    const float *s = sc + ((size_t)blockIdx.y * aQH + h) * ctx;
    lin_t acc = 0;
    #pragma unroll 4
    for (int k = 0; k < lengths[j]; ++k) {
        const int i = li[j][k];
        acc += (lin_t)s[i] * (lin_t)V[(size_t)i * aHD + d];
    }
    part[j][d] = acc;
    __syncthreads();
    if (j) return;
    acc = 0; for (int k = 0; k < aMT; ++k) acc += part[k][d];
    o[h * aHD + d] = bf16r((float)acc, bf);
}
#endif
template<class VStore> __global__ void k_amix_li(VStore V, const int *idx, const float *sc, int ctx, float *o, int bf) {
    __shared__ int li[aTOPK]; __shared__ lin_t part[aMT][aHD];
    const int h = blockIdx.x, d = threadIdx.x % aHD, j = threadIdx.x / aHD;
    idx += (size_t)blockIdx.y * aTOPK; o += (size_t)blockIdx.y * aOUT;   // a window's row
    for (int k = threadIdx.x; k < aTOPK; k += blockDim.x) li[k] = idx[k];
    __syncthreads();
    const float *s = sc + ((size_t)blockIdx.y * aQH + h) * ctx;
    lin_t acc = 0;
    for (int k = 0; k < aTOPK; ++k) { const int i = li[k]; if (i >= 0 && (i & (aMT - 1)) == j) acc += (lin_t)s[i] * (lin_t)V[(size_t)i * aHD + d]; }
    part[j][d] = acc;
    __syncthreads();
    if (j) return;
    acc = 0; for (int k = 0; k < aMT; ++k) acc += part[k][d];
    o[h * aHD + d] = bf16r((float)acc, bf);
}
// logit[s] = sum_h relu(q_h . key_s) * w_h for the positions s < n, the heads in order. iH threads per position.
template<bool W = false, class KStore = const float *> __global__ void k_ilog(const float *q, const float *w, KStore keys, const int *posp, float *out, int ostr = 0) {
    // A thread a position and head (the iH threads of a position side by side in a warp): each head's sum is the chain it
    // was, and the heads' terms are added in the heads' order by the first of them, so the bits are those of one thread.
    // A window's rows: grid y, row y at position *posp + y with its own query, weights and scores (ostr apart).
    if (W) { q += (size_t)blockIdx.y * iH * iD; w += (size_t)blockIdx.y * iH; out += (size_t)blockIdx.y * ostr; }
    const int n = *posp + 1 + (W ? blockIdx.y : 0), u = blockIdx.x * blockDim.x + threadIdx.x, i = u / iH, h = u % iH, lane = threadIdx.x & 31;
    const size_t key = (size_t)(i < n ? i : n - 1) * iD;   // past the last position: the last one again, never written
    lin_t d = 0;
    for (int j = 0; j < iD; ++j) d += (lin_t)q[h * iD + j] * (lin_t)keys[key + j];
    float r = (float)d; r = r > 0 ? r : 0.0f;
    const float term = r * w[h];
    float a = term;
    for (int o = 1; o < iH; ++o) { const float t = __shfl_sync(0xffffffffu, term, (lane + o) & 31); if (h == 0) a = a + t; }
    if (h == 0 && i < n) out[i] = a;
}

// Synthetic exact-reader diagnostics for the compact attention kernels.
__global__ void k_kv_reader_input(float *v, size_t n, unsigned seed) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const unsigned u = (unsigned)i * 1664525u + seed * 1013904223u;
        v[i] = bf16r((float)((int)((u >> 8) & 4095u) - 2048) / 2048.0f, 1);
    }
}
__global__ void k_kv_reader_index(int *ids, uint8_t *mask, int rows, int ctx) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows * aTOPK) ids[i] = i % aTOPK + 2 * (i / aTOPK);
    if (i < rows * ctx) mask[i] = i % 3 != 0;
}
__global__ void k_kv_compare(const float *a, const float *b, size_t n, unsigned *bad) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && fbits(a[i]) != fbits(b[i])) atomicAdd(bad, 1u);
}
// ---------------------------------------------------------------- the host side: files
static void die(const char *fmt, ...) { va_list ap; va_start(ap, fmt); vfprintf(stderr, fmt, ap); va_end(ap); fputc('\n', stderr); exit(1); }

struct M5HandleCloser {
    void operator()(HANDLE h) const noexcept { CloseHandle(h); }
};
using M5Handle = std::unique_ptr<void, M5HandleCloser>;

struct Map {                                                 // a whole file, read-only, in the address space
    const uint8_t *p = nullptr; uint64_t n = 0;
    bool open(const std::string &path, M5Handle *reader = nullptr) {
        const HANDLE f = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (f == INVALID_HANDLE_VALUE) return false;
        LARGE_INTEGER sz; if (!GetFileSizeEx(f, &sz)) { CloseHandle(f); return false; }
        n = (uint64_t)sz.QuadPart;
        const HANDLE m = CreateFileMappingA(f, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (m) { p = (const uint8_t *)MapViewOfFile(m, FILE_MAP_READ, 0, 0, 0); CloseHandle(m); }   // the view keeps the mapping
        // Reopen the mapped object rather than resolving the path a second time.
        if (reader && p) {
            HANDLE h = ReOpenFile(f, GENERIC_READ, FILE_SHARE_READ, FILE_FLAG_OVERLAPPED);
            if (h == INVALID_HANDLE_VALUE) {
                UnmapViewOfFile(p);
                p = nullptr;
            } else reader->reset(h);
        }
        CloseHandle(f);
        return p != nullptr;
    }
};
template <class T> static T rd(const uint8_t *p) { T v; memcpy(&v, p, sizeof v); return v; }
static std::string zstr(const uint8_t *p, size_t n) { size_t k = 0; while (k < n && p[k]) ++k; return std::string((const char *)p, k); }

static uint32_t crc32(const uint8_t *d, uint64_t n, uint32_t crc = 0) {      // zlib's
    static uint32_t tab[256]; static bool made = false;
    if (!made) { for (uint32_t i = 0; i < 256; ++i) { uint32_t c = i; for (int k = 0; k < 8; ++k) c = (c & 1) ? 0xEDB88320u ^ (c >> 1) : c >> 1; tab[i] = c; } made = true; }
    crc = ~crc;
    for (uint64_t i = 0; i < n; ++i) crc = tab[(crc ^ d[i]) & 0xFF] ^ (crc >> 8);
    return ~crc;
}
static void sha256(const uint8_t *d, uint64_t n, uint8_t out[32]) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    const auto rotr = [](uint32_t x, int k) { return (x >> k) | (x << (32 - k)); };
    const auto block = [&](const uint8_t *b) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i) w[i] = (uint32_t)b[4 * i] << 24 | (uint32_t)b[4 * i + 1] << 16 | (uint32_t)b[4 * i + 2] << 8 | (uint32_t)b[4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3), s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t v[8]; memcpy(v, h, sizeof v);
        for (int i = 0; i < 64; ++i) {
            const uint32_t S1 = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25), ch = (v[4] & v[5]) ^ (~v[4] & v[6]);
            const uint32_t t1 = v[7] + S1 + ch + K[i] + w[i];
            const uint32_t S0 = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22), maj = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            const uint32_t t2 = S0 + maj;
            v[7] = v[6]; v[6] = v[5]; v[5] = v[4]; v[4] = v[3] + t1; v[3] = v[2]; v[2] = v[1]; v[1] = v[0]; v[0] = t1 + t2;
        }
        for (int i = 0; i < 8; ++i) h[i] += v[i];
    };
    uint64_t i = 0;
    for (; i + 64 <= n; i += 64) block(d + i);
    uint8_t tail[128] = {0}; const size_t rest = (size_t)(n - i);
    memcpy(tail, d + i, rest); tail[rest] = 0x80;
    const size_t tn = rest + 9 <= 64 ? 64 : 128; const uint64_t bits = n * 8;
    for (int k = 0; k < 8; ++k) tail[tn - 1 - k] = (uint8_t)(bits >> (8 * k));
    block(tail); if (tn == 128) block(tail + 64);
    for (int k = 0; k < 8; ++k) { out[4 * k] = (uint8_t)(h[k] >> 24); out[4 * k + 1] = (uint8_t)(h[k] >> 16); out[4 * k + 2] = (uint8_t)(h[k] >> 8); out[4 * k + 3] = (uint8_t)h[k]; }
}

// A .npy file (version 1.0): descr "<f4" or "<i8", C order.
static void npy_write(const std::string &path, const char *descr, const std::vector<size_t> &shape, const void *data, size_t bytes) {
    std::string h = "{'descr': '"; h += descr; h += "', 'fortran_order': False, 'shape': (";
    for (size_t i = 0; i < shape.size(); ++i) { h += std::to_string(shape[i]); if (shape.size() == 1) h += ","; else if (i + 1 < shape.size()) h += ", "; }
    h += "), }";
    while ((10 + h.size() + 1) % 64) h += ' ';
    h += '\n';
    FILE *f = fopen(path.c_str(), "wb"); if (!f) die("cannot write %s", path.c_str());
    const unsigned char magic[8] = {0x93, 'N', 'U', 'M', 'P', 'Y', 1, 0}; const uint16_t hl = (uint16_t)h.size();
    fwrite(magic, 1, 8, f); fwrite(&hl, 2, 1, f); fwrite(h.data(), 1, h.size(), f);
    if (bytes && fwrite(data, 1, bytes, f) != bytes) die("cannot write %s", path.c_str());
    fclose(f);
}

// What --dump collects over the tokens of one pass: every tensor grows by one row per token.
struct Dumps {
    bool on = false; std::string dir;
    std::string only;                                        // --dump-only: ",name,name,", or empty for all
    bool light() const { return !on || only == ",logits," || only == ",final_normed," || only == ",logits,final_normed," || only == ",final_normed,logits,"; }   // nothing from inside a token
    bool want(const std::string &name) const { return on && (only.empty() || only.find("," + name + ",") != std::string::npos); }
    struct T { std::vector<size_t> tail; std::vector<float> v; };
    std::map<std::string, T> f; std::map<std::string, std::vector<std::vector<float>>> ragged; std::map<std::string, std::vector<long long>> ids;
    void begin(const std::string &d) { on = true; dir = d; f.clear(); ragged.clear(); ids.clear(); CreateDirectoryA(d.c_str(), nullptr); }
    float *grow(const std::string &name, const std::vector<size_t> &tail) {
        T &t = f[name]; t.tail = tail; size_t n = 1; for (const size_t k : tail) n *= k;
        t.v.resize(t.v.size() + n); return t.v.data() + t.v.size() - n;
    }
    void dev(const std::string &name, const float *d, const std::vector<size_t> &tail) {
        if (!want(name)) return;
        size_t n = 1; for (const size_t k : tail) n *= k;
        CK(cudaMemcpy(grow(name, tail), d, n * sizeof(float), cudaMemcpyDeviceToHost));
    }
    void host(const std::string &name, const float *h, size_t n) { if (want(name)) memcpy(grow(name, {n}), h, n * sizeof(float)); }
    void row(const std::string &name, const float *d, size_t n) {            // a row whose length grows with the position
        if (!want(name)) return;
        std::vector<float> r(n); CK(cudaMemcpy(r.data(), d, n * sizeof(float), cudaMemcpyDeviceToHost)); ragged[name].push_back(std::move(r));
    }
    void end() {
        if (!on) return;
        for (const auto &kv : f) {
            size_t n = 1; for (const size_t k : kv.second.tail) n *= k;
            std::vector<size_t> shape{kv.second.v.size() / n}; shape.insert(shape.end(), kv.second.tail.begin(), kv.second.tail.end());
            npy_write(dir + "\\" + kv.first + ".npy", "<f4", shape, kv.second.v.data(), kv.second.v.size() * sizeof(float));
        }
        for (const auto &kv : ragged) {                      // padded with -inf: the positions a token cannot see
            size_t w = 0; for (const auto &r : kv.second) w = std::max(w, r.size());
            std::vector<float> a(kv.second.size() * w, -INFINITY);
            for (size_t i = 0; i < kv.second.size(); ++i) memcpy(a.data() + i * w, kv.second[i].data(), kv.second[i].size() * sizeof(float));
            npy_write(dir + "\\" + kv.first + ".npy", "<f4", {kv.second.size(), w}, a.data(), a.size() * sizeof(float));
        }
        for (const auto &kv : ids) npy_write(dir + "\\" + kv.first + ".npy", "<i8", {kv.second.size() / mEK, (size_t)mEK}, kv.second.data(), kv.second.size() * sizeof(long long));
        on = false;
    }
};

// ---------------------------------------------------------------- the host side: the model
struct Lin { int kind = 0, rows = 0, cols = 0; const uint8_t *w = nullptr, *sc = nullptr; };     // a matrix on the card, in its stored form

struct KVStorage {
    uint8_t *codes = nullptr; float *scales = nullptr;
    uint16_t *words = nullptr;
    size_t bytes(size_t values, int group) const {
        return codes ? values + values / group * sizeof(float) : words ? values * sizeof(uint16_t) : values * sizeof(float);
    }
    template<int Group> KVFP8View<Group> fp8() const { return {codes, scales}; }
    KVBF16View bf16() const { return {words}; }
};
struct Block;
struct Block {
    bool gdp = false; int m = 0, f = 0, ffn = 0, index = 0;  // ffn: 0 none, 1 dense, 2 experts; index: 0 off, 1 own indexer, 2 the last indexer's choice
    FS rd_a, wr_a, ret_a, rd_s, rd_f, wr_f, ret_f; const float *norm_a = nullptr, *norm_s = nullptr, *norm_f = nullptr;
    Lin wq, wk, wv, wgate, wdecay, wbeta, wo;                // GDP; wq, wk, wv, wo also name the sparse attention's four
    float *Ssnap = nullptr, *Hsnap = nullptr;                // a round that can be taken back: the state and the history after each of its positions
    float *Psnap = nullptr, *Vsnap = nullptr;                // exact recurrence inputs following the first eight positions
    float *cw = nullptr, *hist = nullptr, *S = nullptr; const float *alog = nullptr, *dtb = nullptr, *onorm = nullptr;
    Lin iq, ik, iw; const float *iqn_w = nullptr, *iqn_b = nullptr, *ikn_w = nullptr, *ikn_b = nullptr;   // indexer
    float *K = nullptr, *V = nullptr, *IK = nullptr;         // [ctx][aHD] twice, [ctx][iD]
    KVStorage Kpack, Vpack, IKpack;                         // opt-in fixed-address compact arrays
    Lin f1, f2;                                              // the dense feed-forward, or the shared expert
    Lin gate, down, up; const float *bias = nullptr, *dbias = nullptr, *rnorm = nullptr; int layer = -1;   // bias: on the host, or null; dbias: the same on the card
};


// The card's memory as the driver counts it, every program's together (nvidia-smi's numbers), in bytes; zeros where nvml.dll
// or this call of it is missing. Loaded at run time: nothing to link.
struct CardMem { unsigned long long total = 0, used = 0; };
inline CardMem card_mem() {
    static decltype(&nvmlDeviceGetMemoryInfo_v2) info = nullptr; static nvmlDevice_t dev = nullptr;
    static const bool ok = [] {
        HMODULE m = LoadLibraryExA("nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32); if (!m) return false;
        const auto init = (decltype(&nvmlInit_v2))(void *)GetProcAddress(m, "nvmlInit_v2"); const auto by = (decltype(&nvmlDeviceGetHandleByPciBusId_v2))(void *)GetProcAddress(m, "nvmlDeviceGetHandleByPciBusId_v2");
        info = (decltype(info))(void *)GetProcAddress(m, "nvmlDeviceGetMemoryInfo_v2"); char id[64] = ""; int d = 0;
        return init && by && info && init() == NVML_SUCCESS && cudaGetDevice(&d) == cudaSuccess && cudaDeviceGetPCIBusId(id, sizeof id, d) == cudaSuccess && by(id, &dev) == NVML_SUCCESS;
    }();
    CardMem c; if (!ok) return c;
    nvmlMemory_v2_t v = {}; v.version = nvmlMemory_v2; if (info(dev, &v) == NVML_SUCCESS) { c.total = v.total; c.used = v.used; } return c;
}
struct Engine {
    struct Rec { std::string name; int kind = 0, ndim = 0, block = 0; uint32_t rows = 0, cols = 0, crc = 0; uint64_t off = 0, bytes = 0; uint8_t *dev = nullptr; };
    struct Shard { std::string name; uint64_t size = 0, header = 0; uint32_t crc = 0; uint8_t sha[32]; Map map; M5Handle reader; bool open = false; };
    struct ELayer { std::string prefix; int block = 0; uint32_t n = 0, hidden = 0, latent = 0, first = 0, flags = 0; };
    struct ERec { uint64_t off[4]; uint32_t bytes[4], shard[4]; };

    Map pack; std::vector<Rec> recs; std::map<std::string, int> by; std::vector<Shard> shards; std::vector<ELayer> layers; std::vector<ERec> experts;
    std::string release; std::vector<Block> blocks;
    std::vector<std::reference_wrapper<const Block>> eblocks;   // the blocks with routed experts, the drafter's last when it is loaded
    // --time: where a token's time goes. Each stage ends with a wait for the card, so the sum is a little above an untimed run.
    enum { T_GDP, T_GDPIN, T_GDPST, T_ATTN, T_DENSE, T_ROUTE, T_BRING, T_EXPERT, T_EXPERT2, T_SHARED, T_HEAD, T_REST, T_N };
    bool timing = false, btime = false;                      // --time; --time-batch: the same clocks inside the batches
    double tsum[T_N] = {}; std::chrono::steady_clock::time_point tlast;
    void tk(int c) { if (!timing) return; CK(cudaDeviceSynchronize()); const auto n = std::chrono::steady_clock::now(); tsum[c] += std::chrono::duration<double>(n - tlast).count(); tlast = n; }
    bool bf = true, act_quant = true, kv_quant = true, fp8_kv = false, fp8_idx = false;
    bool packed_trunk_kv = false;                          // server enables only supported single-slot configurations
    bool packed_mtp_kv = false;
    int prefix_rows = 0;  // fresh grouped CLI only, does not change graph keys or server scheduling
    bool compact_scores = getenv("M5_COMPACT_SCORES") && atoi(getenv("M5_COMPACT_SCORES")) == 1;
    const bool compact_history_snap = getenv("M5_COMPACT_HISTORY_SNAP") && atoi(getenv("M5_COMPACT_HISTORY_SNAP")) == 1;
    const bool compact_state_snap = getenv("M5_COMPACT_STATE_SNAP") && atoi(getenv("M5_COMPACT_STATE_SNAP")) == 1;
    int ctx = 0, n_seen = 0; bool have_mask = false;
    FS rd_out; const float *norm_out = nullptr; Lin head; const uint16_t *emb = nullptr;
    float oscale = 0, ascale = 0, iscale = 0;
    // scratch on the card
    float *st, *x, *shc, *y, *u, *u2, *tq, *qkv, *cv, *gate, *dec, *bet, *go, *gy, *aq, *ak, *av, *ao, *scores, *qin, *iqb, *iqs, *ikb, *iwb, *ilog,
        *h1, *rl, *z, *zq, *eh, *eh2, *ey, *r, *rn, *routed, *shared, *hf, *logits;
    uint8_t *mask, *ew; float *ehall; EP *dep;
    // Host memory that the card reads and writes directly: a router's logits come back and the table of chosen experts
    // goes out without a copy call, which costs 55 microseconds here where waiting for the card costs 16.
    float *hrl = nullptr, *drl = nullptr; EP *hep = nullptr, *dhep = nullptr; volatile uint32_t *hflag = nullptr; uint32_t *dflag = nullptr, *dcount = nullptr, hcount = 0;
    // The kernels between two points where the host has to act (choosing a layer's experts, a sparse attention block)
    // are captured once as a graph and launched as one from then on: the same kernels in the same order. Off while
    // tensors are dumped or stages are timed.
    // Where a token's time goes seen from the host (--host-time): waiting for the card at a router's logits, choosing
    // and placing, bringing missing experts. And how many of a token's layers had to bring one.
    // --pick-check: k_pick beside the host's choice in every expert layer of a token read by itself; nothing it computes is used
    bool pick_check = false; int *dpick_ix = nullptr; float *dpick_w = nullptr; long long pick_n = 0, pick_bad_ix = 0, pick_bad_w = 0, pick_bad_s = 0; double pick_max_w = 0, pick_max_s = 0;
    bool map_experts = false; std::vector<uint8_t *> edev;   // --map-experts: the experts' page-locked memory asked for with the mapping; edev: the card's pointers to it
    // --card-experts: the card chooses, places and fetches (k_pick, k_place, k_fetchl); the host's tables stand still from
    // the start on. --place-check: after every layer the card's tables and every fetched expert are read back and checked.
    // --card-read: the card keeps the places while a prompt is read in batches and the host while tokens are written; the
    // tables cross once at each seam (places_side), about 100 KB.
    bool card_experts = false, card_on = false, card_write = true, card_side = false, place_check = false; long long nseam = 0; double tseam = 0; PlaceTab pt = {}; int *dpix = nullptr, *dfn = nullptr; float *dpw = nullptr, *drc = nullptr;
    const uint8_t **dfsrc = nullptr; uint8_t **dfdst = nullptr; long long cstat[4] = {0, 0, 0, 0}, pc_layers = 0, pc_bad = 0, pc_fetched = 0, pc_bad_bytes = 0;
    bool fetch_layers = false;    // optional GPU fetches, miss rounds and choices per expert layer
    bool htime = false; double hsum[5] = {0, 0, 0, 0, 0}; long long hlaunch = 0; long long hmiss[64] = {0}; int tok_miss = 0;
    static double now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    // The token's position in a cell on the card, set with the embedding: the kernels of a sparse attention block read
    // it there, so that the block is part of a graph too. The indexer's launch covers `abucket` positions, a power of
    // two; when the position passes it, or the block needs the host (more positions than it attends to), the graphs
    // are captured again.
    int *dpos = nullptr, abucket = 256, gkey = -1;
    // The graphs of every key met (the bucket, whether the attention is inside, the width of a batch) are kept: a text
    // that comes back to a key launches what was captured then.
    // --side: a token's routed experts on a second stream beside the mixer and the shared expert. The router, the latent
    // projection and the card's choice go first on the main stream; the fetch, the experts' two products, their norm and the
    // projection up go on the side and meet the main stream before the layer's write. The side reads what was written
    // before the fork (dep, zq, the list to fetch) and writes its own (the places, ehall, r, rn, routed); the one scratch
    // both would use, a product's quantised input, the side has for itself (tq2). The same kernels on the same inputs:
    // the same bits.
    bool file_order = false, file_read = false;
    bool split_refill = false;
    cudaStream_t refill = nullptr;
    cudaEvent_t w1_ready = nullptr, w2_ready = nullptr;
    int half_sites = 0;
    cudaStream_t side = nullptr; cudaEvent_t ev_fork = nullptr, ev_join = nullptr; float *tq2 = nullptr; bool side_on = false, side_pick = false; long long nfork = 0;   // side_pick (--side-pick): the choice is the side's first kernel, not the main stream's last before the fork
    cudaStream_t sm = nullptr; bool graphs = true, guse = false, agraph = false; std::map<int, std::vector<cudaGraphExec_t>> gall; std::vector<cudaGraphExec_t> *gx = nullptr; int gseg = 0, gstate = 0;
    void gset(int key) { if (key != gkey || !gx) { gx = &gall[key]; gkey = key; } }
    bool snapping = false; int round_pos = -1, round_n = 0;  // see mark()
    bool gdp_mega = getenv("M5_GDP_MEGA") && atoi(getenv("M5_GDP_MEGA")) == 1;  // fixed before graph capture
    bool gdp_rec = true; float *gpre = nullptr;                // --gdp-old: the recurrence with the waits, as the token path has it
    bool batch = true; int bsmall = 2, bmax = bDEF; long long nbatched = 0;   // --no-batch; --batch-min: the narrowest batch; positions read in batches
    bool gopen() {                                           // true: issue the launches; false: the stored graph ran in their place
        if (!guse || gstate == 1) return true;
        if (gstate == 2) return false;
        wflush();                                            // a write waiting from launches outside the graphs
        std::vector<cudaGraphExec_t> &gexec = *gx;
        if (gseg < (int)gexec.size() && gexec[gseg]) { const double t0 = htime ? now_s() : 0; CK(cudaGraphLaunch(gexec[gseg], sm)); if (htime) { hsum[4] += now_s() - t0; ++hlaunch; } gstate = 2; return false; }
        tcap = now_s(); CK(cudaStreamBeginCapture(sm, cudaStreamCaptureModeGlobal)); gstate = 1; return true;
    }
    double tcap = 0, cap_s = 0; long long ncap = 0; bool cap_log = true;   // every capture of a graph is told: it is a pause where it happens
    void gclose() {
        if (!guse || gstate == 0) return;
        if (gstate == 1) {
            wflush();                                        // inside the graph: it leaves no write waiting
            std::vector<cudaGraphExec_t> &gexec = *gx;
            cudaGraph_t g; CK(cudaStreamEndCapture(sm, &g));
            if ((int)gexec.size() <= gseg) gexec.resize(gseg + 1, nullptr);
            CK(cudaGraphInstantiate(&gexec[gseg], g, 0)); CK(cudaGraphDestroy(g)); CK(cudaGraphLaunch(gexec[gseg], sm));
            const double dt = now_s() - tcap; ++ncap; cap_s += dt;
            if (cap_log) fprintf(stderr, "m5: a graph captured: %.1f ms, after %d tokens, the attention's bucket %d, key %d, part %d\n", dt * 1e3, n_seen, abucket, gkey, gseg);
        }
        ++gseg; gstate = 0;
    }
    // The routed experts that are on the card: `ecap` places for each expert layer, each one expert's four parts, shared
    // by all layers: a layer that keeps choosing the same experts leaves places to one that spreads its choices. A chosen
    // expert that has no place takes the one used longest ago of them all (never one the same layer is using now). The
    // numbers do not depend on what is cached: a place holds the release's bytes, wherever they were read.
    double efloor_mb = getenv("ENGINE_MEMFLOOR") ? atof(getenv("ENGINE_MEMFLOOR")) : 2600;     // MB the places leave unused, all programs counted (card_mem)
    int ecap = 0, ecap_max = 1 << 30, etot = 0; double ecache_gb = -1, ereserve_gb = 2.0;      // --expert-cache-gb: -1 what the card has free, 0 none
    bool expert_budget_auto = false;
    uint64_t expert_budget_total = 0, expert_budget_cap = 0, expert_budget_committed = 0;
    uint8_t *ebase = nullptr; std::vector<uint8_t *> epool; std::vector<std::vector<int>> eplace; std::vector<int> eowner_l, eowner_e; std::vector<long long> eused;
    long long eclock = 0, ehit = 0, emiss = 0;
    uint8_t *eslot(int pl) const { return epool[pl / ecap] + (size_t)(pl % ecap) * eBYTES; }
    // --lock-experts: a page-locked copy of every routed expert in host memory, read at the start by a few threads, so
    // that a later trip to the card goes at the speed of the bus and not of a mapped file. --expert-use <file>: how
    // often each expert has been chosen, read at the start to fill the places with the most used and written at the end.
    bool lock_experts = false; std::vector<uint8_t *> elock; std::vector<std::vector<uint8_t>> ehave;
#ifdef M5_ROW2_RESIDENT
    struct Row2Plan { size_t first[2] = {}, count[2] = {}; };
    std::vector<Row2Plan> row2_plans;
    std::vector<uint8_t> row2_host_table;
    uint8_t *row2_device_table = nullptr;
    size_t row2_experts = 0; bool row2_ready = false, row2_simd_bounds = false, row2_overlap_load = false;
#endif
    std::string use_file; std::vector<std::vector<uint64_t>> euse;
    // --force-experts <file>: A CHECK, not a way to run. The ten experts of every layer and position are taken from the
    // file (int32: positions, then [layer][position][10]) in place of the engine's own choice; the weights are still
    // the engine's own scores. It shows whether a difference from the reference is one of choice and nothing else.
    std::vector<int32_t> eforce; int eforce_n = 0; long long eforced = 0;
    void force(int layer, int pos, int *ix) {
        if (pos >= eforce_n) return;
        const int32_t *f = eforce.data() + ((size_t)layer * eforce_n + pos) * mEK; bool same = true;
        for (int k = 0; k < mEK; ++k) { bool in = false; for (int j = 0; j < mEK; ++j) in |= ix[j] == f[k]; same &= in; }
        if (!same) { ++eforced; fprintf(stderr, "m5: layer %d position %d: the file's experts in place of the engine's own choice\n", layer, pos); }
        for (int k = 0; k < mEK; ++k) ix[k] = f[k];
    }
    uint8_t *expert_have(int layer, int e) { return ecap && eplace[layer][e] >= 0 ? eslot(eplace[layer][e]) : nullptr; }
    uint8_t *expert_place(int layer, int e) {
        if (!ecap) return nullptr;
        int &pl = eplace[layer][e];
        if (pl >= 0) { ++ehit; eused[pl] = eclock; return eslot(pl); }
        ++emiss;
        int best = 0; for (int i = 1; i < etot; ++i) if (eused[i] < eused[best]) best = i;
        if (eowner_l[best] >= 0) eplace[eowner_l[best]][eowner_e[best]] = -1;
        uint8_t *slot = eslot(best);
        expert_to_card(layers[layer], e, slot);
        eowner_l[best] = layer; eowner_e[best] = e; eused[best] = eclock; pl = best;
        return slot;
    }
    Dumps dumps; float *hlogits = nullptr, *hemb = nullptr, *demb = nullptr;   // host memory the card sees: the logits come back in it, the embedding goes out

    // ---- loading
    Rec &rec(const std::string &name) { const auto it = by.find(name); if (it == by.end()) die("the pack has no tensor %s", name.c_str()); return recs[it->second]; }
    bool has(const std::string &name) const { return by.count(name) != 0; }
    Lin lin(const std::string &p, int rows, int cols) {
        Rec &w = rec(p + ".weight"); Lin L; L.rows = rows; L.cols = cols; L.w = w.dev;
        if (cols % 32 || ((uintptr_t)w.dev & 7)) die("%s: the product reads its row in words: the columns must divide by 32 and the weight start at a multiple of 8", w.name.c_str());
        if ((int)w.rows != rows || (int)w.cols != cols) die("%s is [%u][%u], this build expects [%d][%d]: build with the flags of the pack's m5-dims.txt", w.name.c_str(), w.rows, w.cols, rows, cols);
        if (w.kind == 3) {
            Rec &s = rec(p + ".qscale_weight");
            if (s.kind != 4 || (int)s.rows != rows || (int)s.cols * 32 != cols) die("%s: scales do not cover the weight in blocks of 1 x 32", s.name.c_str());
            L.kind = W_E4M3; L.sc = s.dev;
        } else if (w.kind == 1) L.kind = W_BF16;
        else die("%s: a matrix stored as kind %d", w.name.c_str(), w.kind);
        return L;
    }
    // The default since step 16, not a format of the release (--gdp-bf16, --head-bf16 give the release's 16 bits). The GDP mixers' seven BF16
    // matrices, or the head, are re-coded on the card at the start as whole numbers of 8 bits with a scale per row and
    // 32 columns (k_i8pack), and the BF16 copy leaves the card. No weight file is written or read for it.
    bool gdp_i8 = true, head_i8 = true; double i8_from = 0, i8_to = 0;
    Lin to_i8(const std::string &p, Lin L) {
        if (L.kind != W_BF16) return L;
        Rec &w = rec(p + ".weight"); const size_t n = (size_t)L.rows * L.cols;
        int8_t *q = card<int8_t>(n); float *sc = card<float>(n / 32);
        k_i8pack<<<grid(n / 32), BT>>>((const uint16_t *)w.dev, q, sc, n / 32);
        CK(cudaDeviceSynchronize()); CK(cudaFree(w.dev)); w.dev = nullptr;
        i8_from += 2.0 * n; i8_to += n + n / 8.0;
        L.kind = W_I8; L.w = (const uint8_t *)q; L.sc = (const uint8_t *)sc; return L;
    }
    const float *vec_host(const std::string &name, int n) {  // float32 values in the mapped pack (blobs start at multiples of 4096)
        Rec &v = rec(name);
        if (v.kind != 2 || (uint64_t)v.rows * v.cols != (uint64_t)n) die("%s: expected %d float32 values", name.c_str(), n);
        return (const float *)(pack.p + v.off);
    }
    const float *vec(const std::string &name, int n) { vec_host(name, n); return (const float *)rec(name).dev; }
    FS read_f(const std::string &name) { const float *l = vec_host(name, nS); FS f; for (int s = 0; s < nS; ++s) f.v[s] = bf16r(sigm(l[s]), bf); return f; }
    // write_s = 2 * sigmoid(write_logit), retention_s = 1 - max_forget * sigmoid(-retention_logit), float32, not rounded to BF16.
    FS write_f(const std::string &name) { const float *l = vec_host(name, nS); FS f; for (int s = 0; s < nS; ++s) f.v[s] = 2.0f * sigm(l[s]); return f; }
    FS keep_f(const std::string &name) {
        const float *l = vec_host(name, nS); FS f;
        for (int s = 0; s < nS; ++s) { volatile float t = (float)M5_FORGET * sigm(-l[s]); f.v[s] = 1.0f - t; }   // two float32 operations, never one
        return f;
    }
    // M5_POOL=<MB>, for a test of where the card's memory lies: the arrays of 64 KB and more cut from one allocation made first.
    static uint8_t *&pool_at() { static uint8_t *p = nullptr; return p; }
    static size_t &pool_left() { static size_t n = 0; return n; }
    static bool in_pool(const void *p) { static uint8_t *base = nullptr; if (!base && pool_at()) base = pool_at(); return base && (const uint8_t *)p >= base; }
    template <class T> T *card(size_t n, bool zero = false) {
        if (getenv("M5_POOL") && !pool_at()) { const size_t b = (size_t)atoll(getenv("M5_POOL")) << 20; CK(cudaMalloc((void **)&pool_at(), b)); pool_left() = b; in_pool(pool_at()); }
        const size_t want = (std::max<size_t>(n, 1) * sizeof(T) + 255) / 256 * 256;
        if (pool_at() && want >= 65536 && want <= pool_left()) { T *q = (T *)pool_at(); pool_at() += want; pool_left() -= want; if (zero) CK(cudaMemset(q, 0, want)); return q; }
        return card_own<T>(n, zero);
    }
    bool expert_budget_room(const char *phase, uint64_t extra, uint64_t margin, bool log) const {
        if (!expert_budget_auto || !expert_budget_cap) return true;
        const CardMem cm = card_mem();
        const bool ok = cm.total == expert_budget_total && extra <= expert_budget_cap &&
                        margin <= expert_budget_cap - extra &&
                        budget_has_margin(cm.total, cm.used, expert_budget_cap, extra + margin);
        if (log || !ok) fprintf(stderr, "m5: expert-budget-check phase=%s total=%llu used=%llu cap=%llu extra=%llu margin=%llu ok=%d\n",
            phase, cm.total, cm.used, (unsigned long long)expert_budget_cap, (unsigned long long)extra,
            (unsigned long long)margin, (int)ok);
        return ok;
    }
    void expert_budget_check_allocation(size_t bytes) const {
        if (!expert_budget_room("allocation", bytes, expert_budget_request_margin, false))
            die("automatic expert budget: a late allocation would exhaust the 16 GiB margin");
    }
    template <class T> T *card_own(size_t n, bool zero) {
        const size_t bytes = std::max<size_t>(n, 1) * sizeof(T);
        expert_budget_check_allocation(bytes);
        T *p; CK(cudaMalloc((void **)&p, bytes)); if (zero) CK(cudaMemset(p, 0, bytes)); return p;
    }

    static uint64_t expert_budget_bytes(double value, double scale, bool round_up) {
        const long double bytes = (long double)value * scale;
        if (!std::isfinite(value) || value < 0 || bytes >= (long double)std::numeric_limits<uint64_t>::max())
            die("invalid automatic expert budget byte limit");
        return (uint64_t)(round_up ? std::ceil(bytes) : std::floor(bytes));
    }
    int allocate_expert_budget(int used_layers) {
        if (used_layers <= 0) die("automatic expert budget: no routed expert layers");
        const int minimum = std::max(mEK, mE / used_layers + 1);
        int ceiling = std::min({mE, ecap_max, expert_budget_max_per_layer});
        const uint64_t driver_floor = expert_budget_bytes(efloor_mb, 1e6, true);
        const uint64_t cuda_reserve = expert_budget_bytes(ereserve_gb, 1e9, true);
        const uint64_t explicit_cap = ecache_gb > 0 ? expert_budget_bytes(ecache_gb, 1e9, false) : std::numeric_limits<uint64_t>::max();
        for (int attempt = 0; attempt < 8 && ceiling >= minimum; ++attempt) {
            CK(cudaDeviceSynchronize());
            size_t free, total; CK(cudaMemGetInfo(&free, &total));
            const CardMem before = card_mem();
            const ExpertBudgetPlan plan = expert_budget_plan({before.total, before.used, total, free,
                driver_floor, cuda_reserve, explicit_cap, eBYTES, used_layers, minimum, ceiling});
            fprintf(stderr, "m5: expert-budget-plan attempt=%d total=%llu used=%llu cuda_total=%zu cuda_free=%zu cap=%llu reserve=%llu driver_available=%llu cuda_available=%llu physical_available=%llu explicit_cap=%llu available=%llu per_layer=%d slots=%d bytes=%llu\n",
                attempt + 1, before.total, before.used, total, free, (unsigned long long)plan.limit,
                (unsigned long long)expert_budget_late, (unsigned long long)plan.driver_available,
                (unsigned long long)plan.cuda_available, (unsigned long long)plan.physical_available,
                (unsigned long long)explicit_cap, (unsigned long long)plan.available, plan.per_layer,
                plan.per_layer * used_layers, (unsigned long long)plan.cache_bytes);
            if (!plan.telemetry_valid || !plan.per_layer) die("automatic expert budget: invalid telemetry or too little physical memory for row2");
            uint8_t *candidate = nullptr;
            const cudaError_t err = cudaMalloc((void **)&candidate, (size_t)plan.cache_bytes);
            if (err == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError(); ceiling = plan.per_layer - 1;
                fprintf(stderr, "m5: expert-budget-retry allocation failure, max_per_layer=%d\n", ceiling);
                continue;
            }
            CK(err);
            // cudaMalloc alone may not be reflected in WDDM/NVML residency.
            // Touch even the cache slots that the expert-use seed will not fill.
            const cudaError_t touch = cudaMemset(candidate, 0, (size_t)plan.cache_bytes);
            if (touch == cudaErrorMemoryAllocation) {
                (void)cudaGetLastError(); CK(cudaFree(candidate)); ceiling = plan.per_layer - 1;
                fprintf(stderr, "m5: expert-budget-retry allocation failure, max_per_layer=%d\n", ceiling);
                continue;
            }
            CK(touch); CK(cudaDeviceSynchronize());
            const uint64_t predicted = before.used + plan.cache_bytes;
            CardMem after;
            // The driver can report the previous occupancy for a short time.
            // Charge the full allocation even if background memory fell.
            int waits = 0;
            for (;;) {
                after = card_mem();
                if (after.total != before.total || !after.used || after.used > after.total) { CK(cudaFree(candidate)); die("automatic expert budget: invalid NVML after allocation"); }
                if (after.used >= predicted || waits == 5) break;
                std::this_thread::sleep_for(std::chrono::milliseconds(50)); ++waits;
            }
            const uint64_t charged = std::max<uint64_t>(predicted, after.used);
            fprintf(stderr, "m5: expert-budget-resident-probe predicted=%llu observed=%llu charged=%llu wait_ms=%d\n",
                    (unsigned long long)predicted, after.used, (unsigned long long)charged, 50 * waits);
            if (!budget_has_margin(after.total, charged, plan.limit, expert_budget_late) ||
                driver_floor > budget_subtract(after.total, charged)) {
                CK(cudaFree(candidate)); ceiling = plan.per_layer - 1;
                fprintf(stderr, "m5: expert-budget-retry physical pressure used=%llu max_per_layer=%d\n", (unsigned long long)charged, ceiling);
                continue;
            }
            ebase = candidate; expert_budget_total = before.total; expert_budget_cap = plan.limit; expert_budget_committed = charged;
            fprintf(stderr, "m5: expert-budget-selected per_layer=%d slots=%d bytes=%llu used_after=%llu\n",
                plan.per_layer, plan.per_layer * used_layers, (unsigned long long)plan.cache_bytes, after.used);
            return plan.per_layer;
        }
        die("automatic expert budget: could not reserve contiguous row2 cache safely");
        return 0;
    }

    void load(const std::string &dir, const std::string &release_arg, bool verify) {
#ifdef M5_ROW2_RESIDENT
        const char *row2 = getenv("M5_ROW2_RESIDENT");
        if (!row2 || strcmp(row2, "1")) die("M5_ROW2_RESIDENT build requires M5_ROW2_RESIDENT=1");
        if (!lock_experts || !map_experts || !card_experts) die("M5_ROW2_RESIDENT requires all experts locked and mapped, with card placement");
        if (ecache_gb == 0) die("M5_ROW2_RESIDENT requires a nonzero expert cache");
        if (exp_mode || share_exp) die("M5_ROW2_RESIDENT currently requires the default decode expert products");
        if (const char *v = getenv("M5_PROD4")) if (atoi(v)) die("M5_ROW2_RESIDENT currently requires the default wide expert products");
#else
        if (const char *v = getenv("M5_ROW2_RESIDENT")) if (!strcmp(v, "1")) die("M5_ROW2_RESIDENT=1 requires a build with -DM5_ROW2_RESIDENT");
        if (const char *v = getenv("M5_ROW2_PREPARE_PAR")) if (!strcmp(v, "1")) die("M5_ROW2_PREPARE_PAR=1 requires a build with -DM5_ROW2_RESIDENT");
#endif
#ifdef M5_E4TAB
        k_e4tab<<<1, 256>>>(); CK(cudaDeviceSynchronize());
#endif
#ifdef M5_LIFT_WEIGHTS
        unsigned *bad = card_own<unsigned>(1, true), mismatches = 0;
        k_lift_check<<<1, 256>>>(bad);
        CK(cudaGetLastError());
        CK(cudaMemcpy(&mismatches, bad, sizeof mismatches, cudaMemcpyDeviceToHost));
        CK(cudaFree(bad));
        if (mismatches) die("FP4/FP8 conversion mismatch on %u codes", mismatches);
        fprintf(stderr, "m5: lift check passed\n");
#endif
        if (!pack.open(dir + "\\m5.bin")) die("cannot open %s\\m5.bin", dir.c_str());
        const uint8_t *p = pack.p;
        if (pack.n < 4096 || memcmp(p, "SLIPM5\0\0", 8) || rd<uint32_t>(p + 8) != 1) die("%s\\m5.bin is not a version 1 pack of this model", dir.c_str());
        if (rd<uint32_t>(p + 16) != 1) die("%s\\m5.bin is not complete: the packer is still at work, or stopped", dir.c_str());
        if (rd<uint64_t>(p + 104) != pack.n) die("%s\\m5.bin is %llu bytes, its header says %llu", dir.c_str(), (unsigned long long)pack.n, (unsigned long long)rd<uint64_t>(p + 104));
        M5PackLayout layout;
        if (!m5_pack_read_layout(p, pack.n, layout))
            die("%s\\m5.bin: a section lies outside the file or overlaps pack metadata", dir.c_str());
        const uint32_t n_rec = layout.records, n_shard = layout.shards, n_layer = layout.layers, n_exp = layout.experts;
        const uint64_t o_rec = layout.sections[0].offset, o_shard = layout.sections[1].offset,
                       o_layer = layout.sections[2].offset, o_exp = layout.sections[3].offset,
                       o_cfg = layout.sections[4].offset, n_cfg = layout.sections[4].bytes;
#ifdef M5_ROW2_RESIDENT
        try {
            // Validate the packer's metadata fingerprint before interpreting
            // any raw ERec. A valid in-range offset can still name wrong data.
            const auto metadata = m5_pack_fingerprint_input(p, layout);
            uint8_t fingerprint[32];
            sha256(metadata.data(), metadata.size(), fingerprint);
            if (memcmp(p + 112, fingerprint, sizeof fingerprint)) die("%s\\m5.bin: pack metadata fingerprint mismatch", dir.c_str());
        } catch (...) {
            die("%s\\m5.bin: pack metadata fingerprint validation failed", dir.c_str());
        }
#endif
        uint64_t previous_blob_end = layout.data_offset;
        recs.resize(n_rec);
        for (uint32_t i = 0; i < n_rec; ++i) {
            const uint8_t *q = p + o_rec + (uint64_t)i * 128; Rec &r = recs[i];
            r.name = zstr(q, 80); r.kind = rd<uint16_t>(q + 80); r.ndim = rd<uint16_t>(q + 82); r.rows = rd<uint32_t>(q + 84); r.cols = rd<uint32_t>(q + 88);
            r.block = rd<int32_t>(q + 92); r.off = rd<uint64_t>(q + 96); r.bytes = rd<uint64_t>(q + 104); r.crc = rd<uint32_t>(q + 112);
            const uint64_t item = r.kind == 1 ? 2 : r.kind == 2 ? 4 : 1;
            if (r.kind < 1 || r.kind > 4 || !m5_pack_blob_valid(r.off, r.bytes, r.rows, r.cols, item, previous_blob_end, pack.n))
                die("%s: a record that does not fit its blob", r.name.c_str());
            previous_blob_end = r.off + r.bytes;
            if (!by.emplace(r.name, (int)i).second) die("%s: duplicate tensor record", r.name.c_str());
        }
        shards.resize(n_shard);
        for (uint32_t i = 0; i < n_shard; ++i) {
            const uint8_t *q = p + o_shard + (uint64_t)i * 128; Shard &s = shards[i];
            s.name = zstr(q, 72); s.size = rd<uint64_t>(q + 72); s.header = rd<uint64_t>(q + 80); s.crc = rd<uint32_t>(q + 88); memcpy(s.sha, q + 96, 32);
        }
        layers.resize(n_layer);
        for (uint32_t i = 0; i < n_layer; ++i) {
            const uint8_t *q = p + o_layer + (uint64_t)i * 64; ELayer &l = layers[i];
            l.prefix = zstr(q, 24); l.block = rd<int32_t>(q + 24); l.n = rd<uint32_t>(q + 28); l.hidden = rd<uint32_t>(q + 32); l.latent = rd<uint32_t>(q + 36);
            l.first = rd<uint32_t>(q + 40); l.flags = rd<uint32_t>(q + 44);
            if ((uint64_t)l.first + l.n > n_exp) die("%s: its experts lie outside the table", l.prefix.c_str());
        }
        experts.resize(n_exp);
        for (uint32_t i = 0; i < n_exp; ++i) {
            const uint8_t *q = p + o_exp + (uint64_t)i * 64;
            for (int k = 0; k < 4; ++k) {
                ERec &x = experts[i];
                x.off[k] = rd<uint64_t>(q + 16 * k);
                x.bytes[k] = rd<uint32_t>(q + 16 * k + 8);
                x.shard[k] = rd<uint32_t>(q + 16 * k + 12);
                if (x.shard[k] >= shards.size()) die("expert record %u part %d names invalid shard %u", i, k, x.shard[k]);
            }
        }
        // the config: the block table, the two switches of the sparse attention, where the release was
        JParse jp{(const char *)p + o_cfg, (const char *)p + o_cfg + n_cfg}; const JVal cfg = jp.val();
        const JVal *jb = cfg.get("blocks"), *jpar = cfg.get("params"), *jdsa = jpar ? jpar->get("dsa") : nullptr, *jrel = cfg.get("release_dir");
        if (!jp.ok || !jb || !jdsa) die("%s\\m5.bin: the config does not parse", dir.c_str());
        fp8_kv = jdsa->get("fp8_kv_cache") && jdsa->get("fp8_kv_cache")->b; fp8_idx = jdsa->get("fp8_indexer") && jdsa->get("fp8_indexer")->b;
        release = !release_arg.empty() ? release_arg : jrel ? jrel->s : "";

        // everything the trunk multiplies with goes to the card as it is stored; the embedding is read a row at a time
        // from the mapped file, the drafter's tensors are left alone
        uint64_t total = 0;
        for (Rec &r : recs) {
            if (!m5_pack_upload_tensor(r, mtp_on)) continue;
            if (verify && crc32(p + r.off, r.bytes) != r.crc) die("%s: the blob does not have the recorded CRC", r.name.c_str());
            CK(cudaMalloc((void **)&r.dev, std::max<uint64_t>(r.bytes, 1))); CK(cudaMemcpy(r.dev, p + r.off, r.bytes, cudaMemcpyHostToDevice)); total += r.bytes;
        }
        fprintf(stderr, "m5: %u tensors, %.2f GB on the card; experts of %u layers stay in %s\n", n_rec, total / 1e9, n_layer, release.c_str());

        Rec &e = rec("tok_embeddings.weight");
        if (e.kind != 1 || (int)e.rows != nV || (int)e.cols != nD) die("the pack's embedding is [%u][%u], this build expects [%d][%d]: build with the flags of the pack's m5-dims.txt", e.rows, e.cols, nV, nD);
        emb = (const uint16_t *)(p + e.off);
        if (verify && crc32(p + e.off, e.bytes) != e.crc) die("%s: the blob does not have the recorded CRC", e.name.c_str());

        for (const JVal &b : jb->a) {
            const JVal *jm = b.get("mixer"), *jsub = b.get("sublayer"), *jix = b.get("indexer"), *jf = b.get("ffn"), *jmp = b.get("mixer_prefix"), *jfp = b.get("ffn_prefix"), *jel = b.get("expert_layer");
            if (!jm || !jsub || !jix || !jf || !jmp || !jfp || !jel) die("the config's block table lacks a field");
            Block B; B.gdp = jm->s == "gdp"; B.m = (int)jsub->n; B.f = B.m + 1;        // a feed-forward is the sublayer after its mixer
            B.ffn = jf->s == "dense" ? 1 : jf->s == "moe" ? 2 : 0; B.index = jix->s == "full" ? 1 : jix->s == "shared" ? 2 : 0; B.layer = (int)jel->n;
            const std::string m = jmp->s + ".", f = jfp->t == JVal::Str ? jfp->s + "." : "", a = m + "attention.";
            B.rd_a = read_f(m + "attention_connection.reader.read_logit"); B.norm_a = vec(m + "attention_norm.weight", nD);
            B.wr_a = write_f(m + "attention_connection.writer.write_logit"); B.ret_a = keep_f(m + "attention_connection.writer.discount.retention_logit");
            if (B.gdp) {
                B.wq = lin(a + "wq", gQ, nD); B.wk = lin(a + "wk", gKK, nD); B.wv = lin(a + "wv", gVV, nD); B.wgate = lin(a + "wo_gate", gOUT, nD);
                B.wdecay = lin(a + "w_decay", gH, nD); B.wbeta = lin(a + "w_beta", gH * gHH, nD); B.wo = lin(a + "wo", nD, gOUT);
                if (gdp_i8) { B.wq = to_i8(a + "wq", B.wq); B.wk = to_i8(a + "wk", B.wk); B.wv = to_i8(a + "wv", B.wv); B.wgate = to_i8(a + "wo_gate", B.wgate);
                              B.wdecay = to_i8(a + "w_decay", B.wdecay); B.wbeta = to_i8(a + "w_beta", B.wbeta); B.wo = to_i8(a + "wo", B.wo); }
                B.alog = vec(a + "decay.A_log", gH); B.dtb = vec(a + "decay.dt_bias", gH); B.onorm = vec(a + "o_norm.weight", gOUT);
                B.cw = card<float>((size_t)gC * gCONV);       // the three convolutions as one, in the order q | k | v
                const char *part[3] = {"q", "k", "v"}; const int ch[3] = {gQ, gKK, gVV}; size_t at = 0;
                for (int k = 0; k < 3; ++k) {
                    const float *w = vec_host(a + part[k] + "_conv1d.weight", ch[k] * gCONV);
                    CK(cudaMemcpy(B.cw + at, w, (size_t)ch[k] * gCONV * sizeof(float), cudaMemcpyHostToDevice)); at += (size_t)ch[k] * gCONV;
                }
            } else {
                B.wq = lin(a + "wq", aOUT, nD); B.wk = lin(a + "wk", aHD, nD); B.wv = lin(a + "wv", aHD, nD); B.wo = lin(a + "wo", nD, aOUT);
                if (B.index == 1) {
                    const std::string i = a + "indexer.";
                    B.iq = lin(i + "wq_b", iH * iD, nD); B.ik = lin(i + "wk", iD, nD); B.iw = lin(i + "weights_proj", iH, nD);
                    B.iqn_w = vec(i + "q_input_norm.weight", nD); B.iqn_b = vec(i + "q_input_norm.bias", nD);
                    B.ikn_w = vec(i + "k_norm.weight", iD); B.ikn_b = vec(i + "k_norm.bias", iD);
                }
            }
            if (B.ffn) {
                B.rd_f = read_f(f + "ffn_connection.reader.read_logit"); B.norm_f = vec(f + "ffn_norm.weight", nD);
                B.wr_f = write_f(f + "ffn_connection.writer.write_logit"); B.ret_f = keep_f(f + "ffn_connection.writer.discount.retention_logit");
            }
            if (B.ffn == 1) { B.f1 = lin(f + "ffn.ffn.w1", fFF, nD); B.f2 = lin(f + "ffn.ffn.w2", nD, fFF); }
            if (B.ffn == 2) {
                B.rd_s = read_f(f + "shortcut_moe_reader.read_logit"); B.norm_s = vec(f + "shortcut_moe_pre_norm.weight", nD);
                B.gate = lin(f + "gate", mE, nD); B.down = lin(f + "routed_expert_down_proj", mEL, nD); B.up = lin(f + "routed_expert_up_proj", nD, mEL);
                B.rnorm = vec(f + "routed_expert_norm.weight", mEL); B.bias = has(f + "router_biases") ? vec_host(f + "router_biases", mE) : nullptr; B.dbias = B.bias ? vec(f + "router_biases", mE) : nullptr;
                B.f1 = lin(f + "shared_experts.w1", mSH, nD); B.f2 = lin(f + "shared_experts.w2", nD, mSH);
                if (B.layer < 0 || B.layer >= (int)layers.size()) die("block of sublayer %d: no expert layer", B.m);
                const ELayer &l = layers[B.layer];
                if ((int)l.n != mE || (int)l.hidden != mEH || (int)l.latent != mEL) die("%s: %u experts of %u x %u, this build expects %d of %d x %d", l.prefix.c_str(), l.n, l.hidden, l.latent, mE, mEH, mEL);
            }
            blocks.push_back(B);
        }
        rd_out = read_f("wide_residual_readout.read_logit"); norm_out = vec("norm.weight", nD); head = lin("output", nV, nD);
        if (head_i8) head = to_i8("output", head);
        if (mtp_on) {                                        // the drafter: one block with a single stream, its own experts (the last expert layer)
            const JVal *jm = cfg.get("mtp"), *jel = jm ? jm->get("expert_layer") : nullptr, *jmp = jpar->get("mtp"), *jmd = jmp ? jmp->get("dsa") : nullptr;
            if (!jm || !jel || !has("mtp_linear.weight")) die("--mtp: the pack has no drafter");
            mtp_fp8_kv = jmd && jmd->get("fp8_kv_cache") && jmd->get("fp8_kv_cache")->b; mtp_fp8_idx = jmd && jmd->get("fp8_indexer") && jmd->get("fp8_indexer")->b;
            const std::string f = "mtp_layers.0.", a = f + "attention.";
            mn_e = vec("mtp_norm_e.weight", nD); mn_h = vec("mtp_norm_h.weight", nD); mn_out = vec("mtp_norm.weight", nD); mlin = lin("mtp_linear", nD, 2 * nD);
            Block &B = mb; B.m = 99; B.f = 100; B.ffn = 2; B.layer = (int)jel->n; B.index = has(a + "indexer.wk.weight") ? 1 : 0;
            B.norm_a = vec(f + "attention_norm.weight", nD); B.norm_s = vec(f + "shortcut_moe_pre_norm.weight", nD); B.norm_f = vec(f + "ffn_norm.weight", nD);
            B.wq = lin(a + "wq", aOUT, nD); B.wk = lin(a + "wk", aHD, nD); B.wv = lin(a + "wv", aHD, nD); B.wo = lin(a + "wo", nD, aOUT);
            if (B.index == 1) {
                const std::string i = a + "indexer.";
                B.iq = lin(i + "wq_b", iH * iD, nD); B.ik = lin(i + "wk", iD, nD); B.iw = lin(i + "weights_proj", iH, nD);
                B.iqn_w = vec(i + "q_input_norm.weight", nD); B.iqn_b = vec(i + "q_input_norm.bias", nD);
                B.ikn_w = vec(i + "k_norm.weight", iD); B.ikn_b = vec(i + "k_norm.bias", iD);
            }
            B.gate = lin(f + "gate", mE, nD); B.down = lin(f + "routed_expert_down_proj", mEL, nD); B.up = lin(f + "routed_expert_up_proj", nD, mEL);
            B.rnorm = vec(f + "routed_expert_norm.weight", mEL); B.bias = has(f + "router_biases") ? vec_host(f + "router_biases", mE) : nullptr; B.dbias = B.bias ? vec(f + "router_biases", mE) : nullptr;
            B.f1 = lin(f + "shared_experts.w1", mSH, nD); B.f2 = lin(f + "shared_experts.w2", nD, mSH);
            if (B.layer < 0 || B.layer >= (int)layers.size()) die("the drafter: no expert layer");
            const ELayer &l = layers[B.layer];
            if ((int)l.n != mE || (int)l.hidden != mEH || (int)l.latent != mEL) die("%s: %u experts of %u x %u, this build expects %d of %d x %d", l.prefix.c_str(), l.n, l.hidden, l.latent, mE, mEH, mEL);
            mtp_loaded = true;
            fprintf(stderr, "m5: the drafter loaded: expert layer %d, %s indexer, keys %s\n", B.layer, B.index ? "its own" : "no", mtp_fp8_kv ? "FP8" : "BF16");
        }
        for (Block &B : blocks) if (B.ffn == 2) eblocks.push_back(std::cref(B));
        if (mtp_loaded) eblocks.push_back(std::cref(mb));    // the drafter's experts share the places
        if (i8_to > 0) fprintf(stderr, "m5: %s%s%s as whole numbers of 8 bits, %.2f GB in place of %.2f GB of BF16\n", gdp_i8 ? "the GDP mixers' matrices" : "", gdp_i8 && head_i8 ? " and " : "", head_i8 ? "the head" : "", i8_to / 1e9, i8_from / 1e9);
        oscale = (float)pow((double)gK, -0.5); ascale = (float)pow((double)aHD, -0.5); iscale = (float)(pow((double)iD, -0.5) * pow((double)iH, -0.5));
#ifdef M5_ROW2_RESIDENT
        const char *trim = getenv("M5_PACK_TRIM_UPLOADS");
        if (trim && strcmp(trim,"0") && strcmp(trim,"1")) die("M5_PACK_TRIM_UPLOADS must be 0 or 1");
        if (trim && !strcmp(trim,"1")) {
            SYSTEM_INFO info{};
            GetSystemInfo(&info);
            if (info.dwPageSize == 4096) {
                size_t ranges = 0, errors = 0;
                uint64_t bytes = 0;
                const auto started = std::chrono::steady_clock::now();
                m5_pack_trim_uploaded(recs, mtp_on, [&](uint64_t off, uint64_t count) {
                    // For a read-only pack view, ERROR_NOT_LOCKED is the
                    // expected result when Windows removes these pages.
                    if (!VirtualUnlock((void *)(p + off), (SIZE_T)count) && GetLastError() != ERROR_NOT_LOCKED) ++errors;
                    ++ranges;
                    bytes += count;
                });
                fprintf(stderr, "m5: pack-trim ranges=%zu bytes=%llu errors=%zu ms=%.3f\n",
                        ranges, (unsigned long long)bytes, errors,
                        std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now() - started).count());
            } else fprintf(stderr, "m5: pack-trim skipped page_size=%lu\n", info.dwPageSize);
        }
#endif
    }

    // A shard of the release, mapped when an expert in it is first needed and refused when it is not the file the pack
    // was made from: its size, and the CRC-32 and SHA-256 of its header.
    const Map &shard(uint32_t i) {
        if (i >= shards.size()) die("an expert names shard %u of %zu", i, shards.size());
        Shard &s = shards[i];
        if (!s.open) {
            const std::string path = release + "\\" + s.name;
            if (!s.map.open(path, file_read ? &s.reader : nullptr)) die("cannot open %s (the routed experts are read from the release; --release <dir> says where it is)", path.c_str());
            uint8_t sha[32];
            if (s.map.n != s.size || s.header > s.size) die("%s is %llu bytes, the pack was made from one of %llu", path.c_str(), (unsigned long long)s.map.n, (unsigned long long)s.size);
            if (crc32(s.map.p, s.header) != s.crc) die("%s: the header's CRC is not the one the pack recorded", path.c_str());
            sha256(s.map.p, s.header, sha);
            if (memcmp(sha, s.sha, 32)) die("%s: the header's SHA-256 is not the one the pack recorded", path.c_str());
            s.open = true;
        }
        return s.map;
    }
#ifdef M5_ROW2_RESIDENT
    // Validate the ORIGINAL ERec part lengths and offsets against the
    // authenticated release mappings. Storage sizes never enter this check.
    template<bool Prepared = false>
    std::array<const uint8_t *,4> row2_raw_parts(int li, int e) {
        if (li < 0 || li >= (int)layers.size() || e < 0 || e >= mE) {
            if constexpr (Prepared) return {};
            die("row2 invalid expert identity");
        }
        const ELayer &l = layers[li];
        if (l.n != mE || l.hidden != mEH || l.latent != mEL || (uint64_t)l.first + e >= experts.size()) {
            if constexpr (Prepared) return {};
            die("row2 invalid expert layer %s", l.prefix.c_str());
        }
        const ERec &x = experts[l.first+e];
        const size_t want[4] = {e1c,e1s_raw,e2c,e2s_raw};
        std::array<const uint8_t *,4> result{};
        for (int k = 0; k < 4; ++k) {
            const Map *m;
            if constexpr (Prepared) {
                if (x.shard[k] >= shards.size()) return {};
                const Shard &source = shards[x.shard[k]];
                if (!source.open || !source.map.p) return {};
                m = &source.map;
            } else m = &shard(x.shard[k]);
            if (!m5_row2_raw_part_valid(x.off[k],x.bytes[k],want[k],shards[x.shard[k]].header,m->n)) {
                if constexpr (Prepared) return {};
                die("row2 %s expert %d: raw part %d is invalid", l.prefix.c_str(), e, k);
            }
            result[k] = m->p + x.off[k];
        }
        return result;
    }
    void row2_prepare() {
        if (row2_device_table) die("row2 table already allocated");
        const char *parallel_env = getenv("M5_ROW2_PREPARE_PAR");
        if (parallel_env && strcmp(parallel_env,"0") && strcmp(parallel_env,"1")) die("M5_ROW2_PREPARE_PAR must be 0 or 1");
        const bool parallel = parallel_env && !strcmp(parallel_env,"1");
        const char *simd = getenv("M5_ROW2_SIMD_BOUNDS");
        if (simd && strcmp(simd,"0") && strcmp(simd,"1")) die("M5_ROW2_SIMD_BOUNDS must be 0 or 1");
        row2_simd_bounds = simd && !strcmp(simd,"1");
        if (row2_simd_bounds && !M5_ROW2_SSE2_AVAILABLE) die("M5_ROW2_SIMD_BOUNDS requires an SSE2 host build");
        if (row2_simd_bounds) fprintf(stderr, "m5: row2-simd-bounds mode=sse2\n");
        const char *overlap = getenv("M5_ROW2_OVERLAP_LOAD");
        if (overlap && strcmp(overlap,"0") && strcmp(overlap,"1")) die("M5_ROW2_OVERLAP_LOAD must be 0 or 1");
        row2_overlap_load = overlap && !strcmp(overlap,"1");
        const auto started = std::chrono::steady_clock::now();
        std::vector<M5Row2CountTask> tasks;
        std::vector<Row2Plan *> ordered;
        if (parallel) { tasks.reserve(2*experts.size()); ordered.reserve(experts.size()); }
        row2_plans.resize(experts.size());
        std::vector<uint8_t> seen(layers.size(),0), seen_expert(experts.size(),0);
        size_t rows = 0;
        // Scan only scales to assign deterministic, disjoint global row
        // ranges before workers write directly to the pinned expert slots.
        for (const Block &B : eblocks) if (B.ffn == 2) {
            const int li = B.layer;
            if (li < 0 || li >= (int)layers.size() || seen[li]) die("row2 duplicate or invalid active expert layer");
            seen[li] = 1;
            const ELayer &l = layers[li];
            for (int e = 0; e < mE; ++e) {
                const auto raw = row2_raw_parts(li,e);
                const size_t index = (size_t)l.first + e;
                if (seen_expert[index]) die("row2 overlapping ERec ranges for active layers");
                seen_expert[index] = 1;
                Row2Plan &plan = row2_plans[index];
                if (parallel) ordered.push_back(&plan);
                for (int k = 0; k < 2; ++k) {
                    const int height = k == 0 ? mEH : mEL, words = (k == 0 ? mEL : mEH) / 128;
                    if (parallel) {
                        tasks.push_back({raw[2*k+1],height,words});
                        continue;
                    }
                    const bool counted = row2_simd_bounds ? m5_row2_count<true>(raw[2*k+1],height,words,plan.count[k])
                                                          : m5_row2_count(raw[2*k+1],height,words,plan.count[k]);
                    if (!counted || plan.count[k] > M5_ROW2_MAX_EXCEPTIONS - rows)
                        die("row2 global exception index exceeds uint16");
                    plan.first[k] = rows;
                    rows += plan.count[k];
                    (void)VirtualUnlock((void*)raw[2*k+1], k == 0 ? e1s_raw : e2s_raw);
                }
                ++row2_experts;
            }
        }
        if (!row2_experts) die("row2 has no active expert matrices");
        const auto enumerated = std::chrono::steady_clock::now();
        unsigned workers = 1;
        if (parallel) {
            // File mapping and authenticated ERec validation are already
            // complete. Worker threads never mutate Shard::open or plans.
            workers = (unsigned)std::min<std::size_t>(8,tasks.size());
            const auto release = [](const uint8_t *p,std::size_t bytes) { (void)VirtualUnlock((void*)p,bytes); };
            const bool counted = row2_simd_bounds ? m5_row2_count_tasks<true>(tasks,workers,rows,release)
                                                 : m5_row2_count_tasks(tasks,workers,rows,release);
            if (!counted) die("row2 prefix scan failed or global exception index exceeds uint16");
            if (ordered.size()!=row2_experts || tasks.size()!=2*ordered.size()) die("row2 prefix coverage mismatch");
            for (size_t i = 0; i < ordered.size(); ++i) for (int k = 0; k < 2; ++k) {
                ordered[i]->first[k] = tasks[2*i+k].first;
                ordered[i]->count[k] = tasks[2*i+k].count;
            }
        }
        const auto scanned = std::chrono::steady_clock::now();
        // Independent of the loader's page-locked fill marker. Includes
        // raw validation, scale counts, prefix assignment and page release;
        // excludes the subsequent host and device exception allocations.
        if (getenv("M5_ROW2_PREPARE_TRACE") && !strcmp(getenv("M5_ROW2_PREPARE_TRACE"),"1"))
            fprintf(stderr,"m5: row2-prefix-scan workers=%u matrices=%zu exceptions=%zu enumerate_ms=%.3f post_enumerate_ms=%.3f total_ms=%.3f\n",
                    workers,2*row2_experts,rows,std::chrono::duration<double,std::milli>(enumerated-started).count(),
                    std::chrono::duration<double,std::milli>(scanned-enumerated).count(),
                    std::chrono::duration<double,std::milli>(scanned-started).count());
        row2_host_table.resize(rows * M5_ROW2_RAW_ROW);
        // Allocate before the expert cache free-byte query, so the actual
        // exception payload is charged against the same card budget.
        row2_device_table = card_own<uint8_t>(row2_host_table.size(),false);
        fprintf(stderr,"m5: row2-plan experts=%zu native_slot=%zu packed_slot=%zu exceptions=%zu table_bytes=%zu\n",
                row2_experts,e1c+e1s_raw+e2c+e2s_raw,eBYTES,rows,row2_host_table.size());
    }
    template<bool Prepared = false>
    bool row2_pack_expert(int li, int e, uint8_t *dst) {
        const auto raw = row2_raw_parts<Prepared>(li,e);
        if constexpr (Prepared) if (!raw[0]) return false;
        const Row2Plan &plan = row2_plans[layers[li].first+e];
        const size_t table_rows = row2_host_table.size()/M5_ROW2_RAW_ROW;
        for (int k = 0; k < 2; ++k) {
            const size_t code = k == 0 ? e1c : e2c, scale = k == 0 ? e1s : e2s;
            const int height = k == 0 ? mEH : mEL, words = (k == 0 ? mEL : mEH)/128;
            uint8_t *part = dst + (k == 0 ? 0 : e1c+e1s);
            memcpy(part,raw[2*k],code);
            const bool packed = row2_simd_bounds ?
                m5_pack_row2_into<true>(raw[2*k+1],height,words,part+code,scale,row2_host_table.data(),
                                       table_rows,plan.first[k],plan.count[k]) :
                m5_pack_row2_into(raw[2*k+1],height,words,part+code,scale,row2_host_table.data(),
                                 table_rows,plan.first[k],plan.count[k]);
            if (!packed) return false;
            if (!m5_verify_row2_plane(raw[2*k+1],part+code,height,words,row2_host_table.data(),
                                     table_rows,plan.first[k],plan.count[k])) return false;
            (void)VirtualUnlock((void*)raw[2*k],code);
            (void)VirtualUnlock((void*)raw[2*k+1],k == 0 ? e1s_raw : e2s_raw);
        }
        return true;
    }
    size_t row2_load_overlap() {
        // Header digests and raw ERec ranges have been verified by
        // row2_prepare. Open any remaining shards on the main thread as
        // in the serial path. CPU workers use the read-only Prepared path.
        for (uint32_t i = 0; i < shards.size(); ++i) (void)shard(i);
        std::vector<int> active;
        for (const Block &B : eblocks) if (B.ffn == 2) active.push_back(B.layer);
        const auto allocate = [&](int li) {
            void *h = nullptr, *d = nullptr;
            if (!map_experts || cudaHostAlloc(&h, (size_t)mE * eBYTES, cudaHostAllocMapped) != cudaSuccess || !h) {
                fprintf(stderr, "row2 could not allocate mapped pinned experts for %s\n", layers[li].prefix.c_str());
                return false;
            }
            elock[li] = (uint8_t *)h;
            const cudaError_t mapped = cudaHostGetDevicePointer(&d, h, 0);
            if (mapped != cudaSuccess || !d) {
                fprintf(stderr, "row2 missing mapped device pointer for %s (CUDA %d)\n", layers[li].prefix.c_str(), (int)mapped);
                return false;
            }
            edev[li] = (uint8_t *)d;
            ehave[li].assign(mE, 0);
            return true;
        };
        const auto fill = [&](int li) {
            std::atomic<int> next{0};
            auto *dst = elock[li];
            auto &have = ehave[li];
            return m5_load_workers(8, [&](const std::atomic<bool> &failed) {
                for (int e; !failed.load() && (e = next.fetch_add(1)) < mE;) {
                    if (!row2_pack_expert<true>(li,e,dst+(size_t)e*eBYTES)) {
                        fprintf(stderr, "row2 packing/roundtrip failed for %s expert %d\n", layers[li].prefix.c_str(),e);
                        return false;
                    }
                    have[e] = 1;
                }
                return true;
            });
        };
        const auto result = load_layers_overlapped(active, allocate, fill);
        if (result.status != LayerLoadOverlap::Ready || result.layers != (int)active.size())
            die("row2 overlapped host load failed after %d of %zu layers (status %d)", result.layers, active.size(), (int)result.status);
        fprintf(stderr, "m5: row2-host-overlap layers=%d\n", result.layers);
        return (size_t)result.layers*mE;
    }
    void row2_publish() {
        if (!row2_device_table) die("row2 missing exception table");
        if (!row2_host_table.empty()) CK(cudaMemcpy(row2_device_table,row2_host_table.data(),row2_host_table.size(),cudaMemcpyHostToDevice));
        const uint8_t *table = row2_device_table;
        CK(cudaMemcpyToSymbol(g_row2_exceptions,&table,sizeof(table)));
        row2_ready = true;
        // Every expert was verified against its native scales by the loader
        // workers. The device pointer and table stay immutable for graphs.
        fprintf(stderr,"m5: row2-ready experts=%zu matrices=%zu verified_scale_bytes=%zu exceptions=%zu slot=%zu\n",
                row2_experts,2*row2_experts,row2_experts*(e1s_raw+e2s_raw),row2_host_table.size()/M5_ROW2_RAW_ROW,eBYTES);
        row2_plans.clear(); row2_plans.shrink_to_fit();
        row2_host_table.clear(); row2_host_table.shrink_to_fit();
    }
#endif
    // One routed expert from its shard into a slot on the card. THIS is the function the resident-expert cache replaces
    // (the slot becomes a place in a table that outlives the token) and where the host-side path branches off.
    void expert_to_card(const ELayer &l, int e, uint8_t *slot) {
        const int li = (int)(&l - layers.data());
        uint8_t *host = lock_experts && li < (int)elock.size() && elock[li] ? elock[li] + (size_t)e * eBYTES : nullptr;
        if (host && ehave[li][e]) { CK(cudaMemcpy(slot, host, eBYTES, cudaMemcpyHostToDevice)); return; }
#ifdef M5_ROW2_RESIDENT
        die("row2 expert %s/%d was not packed into locked memory", l.prefix.c_str(), e);
#else
        const ERec &x = experts[l.first + e]; const size_t want[4] = {e1c, e1s_raw, e2c, e2s_raw}; size_t at = 0;
        for (int k = 0; k < 4; ++k) {
            const Map &m = shard(x.shard[k]);
            if (x.bytes[k] != want[k] || x.off[k] < shards[x.shard[k]].header || !m5_pack_range_valid(x.off[k], x.bytes[k], m.n)) die("%s expert %d: part %d is not where the pack says", l.prefix.c_str(), e, k);
            if (host) memcpy(host + at, m.p + x.off[k], want[k]);
            else CK(cudaMemcpy(slot + at, m.p + x.off[k], want[k], cudaMemcpyHostToDevice));
            at += want[k];
        }
        if (host) { ehave[li][e] = 1; CK(cudaMemcpy(slot, host, eBYTES, cudaMemcpyHostToDevice)); }
#endif
    }
    void use_read() {
        euse.assign(layers.size(), std::vector<uint64_t>(mE, 0));
        if (use_file.empty()) return;
        FILE *f = fopen(use_file.c_str(), "rb"); if (!f) return;
        uint32_t head[4] = {0, 0, 0, 0}; bool ok = fread(head, 4, 4, f) == 4 && head[0] == 0x5535454du && head[1] == 1 && head[2] == layers.size() && head[3] == (uint32_t)mE;
        for (size_t i = 0; ok && i < layers.size(); ++i) ok = fread(euse[i].data(), 8, mE, f) == (size_t)mE;
        fclose(f);
        if (!ok) { fprintf(stderr, "m5: %s is not this model's record of expert use; starting an empty one\n", use_file.c_str()); euse.assign(layers.size(), std::vector<uint64_t>(mE, 0)); }
    }
    template <class T> T *card_from(const std::vector<T> &v) { T *d = card<T>(v.size()); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice)); return d; }
    void places_to_card() {
#ifdef M5_ROW2_RESIDENT
        if (!card_experts || !row2_device_table || !row2_ready) die("row2 requires ready mapped expert placement");
#endif
        if (!card_experts) return;
        const int nL = (int)layers.size(); bool ok = ecap && etot > mE && map_experts && (int)edev.size() == nL;
        for (const Block &B : eblocks) if (ok && B.ffn == 2) { ok = edev[B.layer] != nullptr; for (int e = 0; ok && e < mE; ++e) ok = ehave[B.layer][e] != 0; }
#ifdef M5_ROW2_RESIDENT
        if (!ok) die("row2 requires all active experts mapped and packed and more than one layer of cache slots");
#endif
        if (!ok) { fprintf(stderr, "m5: THE TOKEN'S KERNELS GO IN ONE ROW (as --row): the card's own choice needs more places on the card than a layer has experts and every expert in host memory the card sees; the host chooses as before\n"); return; }
        std::vector<int> pl((size_t)nL * mE, -1), ow(etot); std::vector<uint32_t> us(etot), ck(1, (uint32_t)(eclock + 1));
        for (int l = 0; l < nL; ++l) if (!eplace[l].empty()) for (int e = 0; e < mE; ++e) pl[(size_t)l * mE + e] = eplace[l][e];
        for (int i = 0; i < etot; ++i) { ow[i] = eowner_l[i] >= 0 ? eowner_l[i] * mE + eowner_e[i] : -1; us[i] = (uint32_t)(eused[i] + 1); }
        std::vector<uint8_t *> hp(edev.begin(), edev.end()), pp(epool.begin(), epool.end());
        pt.place = card_from(pl); pt.owner = card_from(ow); pt.used = card_from(us); pt.clock = card_from(ck); pt.pool = card_from(pp); pt.host = card_from(hp);
        pt.use = card<unsigned long long>((size_t)nL * mE, true); pt.stat = card<int>(4, true); pt.ecap = ecap; pt.etot = etot;
#ifdef M5_TRACE_REUSE
        pt.visits = card<unsigned>(nL, true);
        pt.touches = card<unsigned>((size_t)nL * mE, true);
        pt.loads = card<unsigned>((size_t)nL * mE, true);
#endif
        pt.layer_stat = fetch_layers ? card<unsigned long long>((size_t)nL * 3, true) : nullptr;
        pt.hand = card<uint32_t>(1, true); pt.ref = card<uint8_t>(etot, true);
#ifdef M5_REUSE_EXPERIMENT
        pt.last_visit = card<uint32_t>((size_t)nL * mE);
        pt.frequency = card<uint8_t>((size_t)nL * mE);
#endif
        if (place_clock) { const int one = 1; CK(cudaMemcpyToSymbol(g_place_clock, &one, sizeof one)); }
        if (pick_warp_on) { const int one = 1; CK(cudaMemcpyToSymbol(g_pick_warp, &one, sizeof one)); }
        if (pick_two_on) { const int one = 1; CK(cudaMemcpyToSymbol(g_pick_two, &one, sizeof one)); }
        dfsrc = card<const uint8_t *>(mE); dfdst = card<uint8_t *>(mE); dfn = card<int>(1, true);
        card_on = card_side = true; fprintf(stderr, "m5: the card chooses, places and fetches the experts itself (%d places)\n", etot);
    }
    // The places are kept by one side at a time. Called where a token or a batch begins, before its graph: the tables go
    // to the side that is about to choose. A tick is the same number on both sides (the card's is one more, 0 = never).
    void places_side(bool card) {
        if (!card_on || card == card_side) return;
        const double t0 = now_s(); const int nL = (int)layers.size(); CK(cudaStreamSynchronize(sm));
        std::vector<int> pl((size_t)nL * mE, -1), ow(etot); std::vector<uint32_t> us(etot); uint32_t ck;
        if (card) {
            for (int l = 0; l < nL; ++l) if (!eplace[l].empty()) for (int e = 0; e < mE; ++e) pl[(size_t)l * mE + e] = eplace[l][e];
            for (int i = 0; i < etot; ++i) { ow[i] = eowner_l[i] >= 0 ? eowner_l[i] * mE + eowner_e[i] : -1; us[i] = (uint32_t)(eused[i] + 1); }
            ck = (uint32_t)(eclock + 1);
            CK(cudaMemcpy(pt.place, pl.data(), pl.size() * sizeof(int), cudaMemcpyHostToDevice)); CK(cudaMemcpy(pt.owner, ow.data(), etot * sizeof(int), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(pt.used, us.data(), etot * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(pt.clock, &ck, 4, cudaMemcpyHostToDevice));
        } else {
            CK(cudaMemcpy(pl.data(), pt.place, pl.size() * sizeof(int), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(ow.data(), pt.owner, etot * sizeof(int), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(us.data(), pt.used, etot * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&ck, pt.clock, 4, cudaMemcpyDeviceToHost));
            for (int l = 0; l < nL; ++l) if (!eplace[l].empty()) for (int e = 0; e < mE; ++e) eplace[l][e] = pl[(size_t)l * mE + e];
            for (int i = 0; i < etot; ++i) { eowner_l[i] = ow[i] >= 0 ? ow[i] / mE : -1; eowner_e[i] = ow[i] >= 0 ? ow[i] % mE : -1; eused[i] = (long long)us[i] - 1; }
            eclock = (long long)ck - 1;
        }
        card_side = card; ++nseam; tseam += now_s() - t0;
    }
    // the card's counts of use and of fetches, added to the host's; the card's own set back to zero
    void places_from_card() {
        if (!card_on) return;
        const size_t n = layers.size() * (size_t)mE; std::vector<unsigned long long> u(n); int st[4];
        CK(cudaStreamSynchronize(sm)); CK(cudaMemcpy(u.data(), pt.use, n * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(st, pt.stat, sizeof st, cudaMemcpyDeviceToHost));
        CK(cudaMemset(pt.use, 0, n * 8)); CK(cudaMemset(pt.stat, 0, sizeof st));
        for (size_t i = 0; i < n; ++i) euse[i / mE][i % mE] += u[i];
        if (st[0]) die("the card found no place for an expert but one the same layer was using");
        for (int i = 1; i < 4; ++i) cstat[i] += st[i];
    }
    // --place-check, after a layer's k_place and k_fetchl: every chosen expert has a place that names it as its owner and
    // was touched in this tick (so no two of the round share one, and none lost its place to another of them), the table
    // of pointers says that place, and every expert fetched has the host's bytes in its place.
    void place_check_layer(int li, int N) {
        CK(cudaStreamSynchronize(sm));
        std::vector<int> px(N), pl(mE), ow(etot); std::vector<uint32_t> us(etot); std::vector<EP> ep((N + mEK - 1) / mEK); uint32_t ck; int fn;
        CK(cudaMemcpy(px.data(), dpix, N * sizeof(int), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(pl.data(), pt.place + (size_t)li * mE, mE * sizeof(int), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ow.data(), pt.owner, etot * sizeof(int), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(us.data(), pt.used, etot * 4, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(ep.data(), dep, ep.size() * sizeof(EP), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&ck, pt.clock, 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(&fn, dfn, 4, cudaMemcpyDeviceToHost));
        ++pc_layers; bool bad = false;
        for (int n = 0; n < N; ++n) { const int e = px[n], p = e >= 0 && e < mE ? pl[e] : -1; bad = bad || p < 0 || p >= etot || ow[p] != li * mE + e || us[p] != ck || ep[n / mEK].p[n % mEK] != eslot(p); }
        for (int k = 1; k < N; ++k) if (k % mEK) bad = bad || px[k] <= px[k - 1];   // a position's experts in the order of their index, each once
        if (fn < 0 || fn > mE) bad = true;
        else if (fn) {
            std::vector<const uint8_t *> fs(fn); std::vector<uint8_t *> fd(fn); std::vector<uint8_t> back(eBYTES);
            CK(cudaMemcpy(fs.data(), dfsrc, fn * sizeof(void *), cudaMemcpyDeviceToHost)); CK(cudaMemcpy(fd.data(), dfdst, fn * sizeof(void *), cudaMemcpyDeviceToHost));
            for (int j = 0; j < fn; ++j) {
                const long long e = (fs[j] - edev[li]) / (long long)eBYTES; ++pc_fetched;
                if (e < 0 || e >= mE || pl[e] < 0 || fd[j] != eslot(pl[e])) { bad = true; continue; }
                CK(cudaMemcpy(back.data(), fd[j], eBYTES, cudaMemcpyDeviceToHost)); pc_bad_bytes += memcmp(back.data(), elock[li] + (size_t)e * eBYTES, eBYTES) != 0;
            }
        }
        pc_bad += bad;
        if (bad && pc_bad <= 4) fprintf(stderr, "m5: place-check: layer %d at position %d: the card's tables do not agree\n", li, n_seen);
    }
    // at the end: every place holds the bytes of the expert the table says is in it
    void place_check_all() {
        if (!card_on || !place_check) return;
        places_side(true); CK(cudaStreamSynchronize(sm)); std::vector<int> ow(etot); std::vector<uint8_t> back(eBYTES); long long full = 0, wrong = 0;
        CK(cudaMemcpy(ow.data(), pt.owner, etot * sizeof(int), cudaMemcpyDeviceToHost));
        for (int i = 0; i < etot; ++i) if (ow[i] >= 0) { ++full; CK(cudaMemcpy(back.data(), eslot(i), eBYTES, cudaMemcpyDeviceToHost)); wrong += memcmp(back.data(), elock[ow[i] / mE] + (size_t)(ow[i] % mE) * eBYTES, eBYTES) != 0; }
        fprintf(stderr, "m5: place-check: %lld layers of rounds, %lld where the card's tables did not agree; %lld experts fetched, %lld with other bytes than the host's; at the end %lld places hold an expert, %lld with other bytes than its own\n", pc_layers, pc_bad, pc_fetched, pc_bad_bytes, full, wrong);
    }
    void use_write() {
        places_from_card();
        if (use_file.empty()) return;
        const std::string tmp = use_file + ".tmp"; FILE *f = fopen(tmp.c_str(), "wb"); if (!f) return;
        const uint32_t head[4] = {0x5535454du, 1, (uint32_t)layers.size(), (uint32_t)mE}; bool ok = fwrite(head, 4, 4, f) == 4;
        for (size_t i = 0; ok && i < layers.size(); ++i) ok = fwrite(euse[i].data(), 8, mE, f) == (size_t)mE;
        ok = fclose(f) == 0 && ok;
        if (ok) MoveFileExA(tmp.c_str(), use_file.c_str(), MOVEFILE_REPLACE_EXISTING); else DeleteFileA(tmp.c_str());
    }

    void save_state_tail(float *pre_tail, float *value_tail, const float *pre, const float *convolved, int P) {
        const size_t tail = P - 8;
        CK(cudaMemcpyAsync(pre_tail, pre + (size_t)8 * gH * gPRE, tail * gH * gPRE * sizeof(float), cudaMemcpyDeviceToDevice, sm));
        CK(cudaMemcpy2DAsync(value_tail, (size_t)gVV * sizeof(float), convolved + (size_t)8 * gC + gQ + gKK,
                            (size_t)gC * sizeof(float), (size_t)gVV * sizeof(float), tail, cudaMemcpyDeviceToDevice, sm));
    }
    void check_state_snap() {
        constexpr int width = 16;
        constexpr size_t state = (size_t)gH * gV * gK, inputs = (size_t)width * gC;
        float *a = card_own<float>(state, false), *b = card_own<float>(state, false), *restored = card_own<float>(state, false);
        float *in = card_own<float>(inputs, false), *decay = card_own<float>(width * gH, false), *beta = card_own<float>(width * gH * gHH, false);
        float *alog = card_own<float>(gH, false), *dtb = card_own<float>(gH, false);
        float *pre = card_own<float>((size_t)width * gH * gPRE, false);
        float *out_a = card_own<float>((size_t)width * gOUT, false), *out_b = card_own<float>((size_t)width * gOUT, false);
        float *full = card_own<float>((size_t)width * state, false);
        float *checkpoints = card_own<float>((size_t)m5_state_snap_count(width, true) * state, false);
        float *pre_tail = card_own<float>((size_t)(width - 8) * gH * gPRE, false), *value_tail = card_own<float>((size_t)(width - 8) * gVV, false);
        unsigned *bad = card_own<unsigned>(1, false);
        CK(cudaMemsetAsync(bad, 0, sizeof(unsigned), sm));
        k_kv_reader_input<<<grid(state), BT, 0, sm>>>(a, state, 8);
        CK(cudaMemcpyAsync(b, a, state * sizeof(float), cudaMemcpyDeviceToDevice, sm));
        k_kv_reader_input<<<grid(inputs), BT, 0, sm>>>(in, inputs, 9);
        k_kv_reader_input<<<grid(width * gH), BT, 0, sm>>>(decay, width * gH, 10);
        k_kv_reader_input<<<grid(width * gH * gHH), BT, 0, sm>>>(beta, width * gH * gHH, 11);
        k_kv_reader_input<<<grid(gH), BT, 0, sm>>>(alog, gH, 12);
        k_kv_reader_input<<<grid(gH), BT, 0, sm>>>(dtb, gH, 13);
        k_gdp_pre<<<dim3(gH, width), BT, 0, sm>>>(in, decay, beta, alog, dtb, pre);
        save_state_tail(pre_tail, value_tail, pre, in, width);
        k_gdp_rec<<<gH, BT, 0, sm>>>(a, pre, in, out_a, 0.125f, 1, width, full);
        k_gdp_rec_checkpoint<<<gH, BT, 0, sm>>>(b, pre, in, out_b, 0.125f, 1, width, checkpoints, width);
        k_kv_compare<<<grid(state), BT, 0, sm>>>(a, b, state, bad);
        k_kv_compare<<<grid(width * gOUT), BT, 0, sm>>>(out_a, out_b, (size_t)width * gOUT, bad);
        for (int k = 1; k <= width; ++k) {
            if (k == width) CK(cudaMemcpyAsync(restored, b, state * sizeof(float), cudaMemcpyDeviceToDevice, sm));
            else {
                const int base = m5_state_snap_base(k, true), slot = m5_state_snap_index(base, width, true);
                CK(cudaMemcpyAsync(restored, checkpoints + (size_t)slot * state, state * sizeof(float), cudaMemcpyDeviceToDevice, sm));
                if (base < k) k_gdp_rec_replay<<<gH, BT, 0, sm>>>(restored, pre_tail + (size_t)(base - 8) * gH * gPRE,
                                                                  value_tail + (size_t)(base - 8) * gVV, k - base);
            }
            k_kv_compare<<<grid(state), BT, 0, sm>>>(full + (size_t)(k - 1) * state, restored, state, bad);
        }
        unsigned failures = 0; CK(cudaMemcpyAsync(&failures, bad, sizeof failures, cudaMemcpyDeviceToHost, sm)); CK(cudaStreamSynchronize(sm));
        CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaFree(restored)); CK(cudaFree(in)); CK(cudaFree(decay)); CK(cudaFree(beta)); CK(cudaFree(alog)); CK(cudaFree(dtb));
        CK(cudaFree(pre)); CK(cudaFree(out_a)); CK(cudaFree(out_b)); CK(cudaFree(full)); CK(cudaFree(checkpoints)); CK(cudaFree(pre_tail)); CK(cudaFree(value_tail)); CK(cudaFree(bad));
        if (failures) die("m5: compact state checkpoint check: %u mismatches", failures);
        fprintf(stderr, "m5: compact state checkpoint check: %d rollback positions, outputs and final state passed\n", width);
    }
    void check_history_snap() {
        constexpr size_t history = (size_t)(gCONV - 1) * gC, inputs = (size_t)bMaxVR * gC;
        float *seed = card_own<float>(history, false), *a = card_own<float>(history, false), *b = card_own<float>(history, false);
        float *in = card_own<float>(inputs, false), *weights = card_own<float>((size_t)gC * gCONV, false);
        float *ya = card_own<float>(inputs, false), *yb = card_own<float>(inputs, false);
        float *full = card_own<float>(m5_history_snap_rows(bMaxVR, gCONV, false) * gC, false);
        float *packed = card_own<float>(m5_history_snap_rows(bMaxVR, gCONV, true) * gC, false);
        unsigned *bad = card_own<unsigned>(1, false);
        CK(cudaMemsetAsync(bad, 0, sizeof(unsigned), sm));
        k_kv_reader_input<<<grid(history), BT, 0, sm>>>(seed, history, 5);
        k_kv_reader_input<<<grid(inputs), BT, 0, sm>>>(in, inputs, 6);
        k_kv_reader_input<<<grid((size_t)gC * gCONV), BT, 0, sm>>>(weights, (size_t)gC * gCONV, 7);
        int comparisons = 0;
        for (int width = 1; width <= bMaxVR; width *= 2) {
            CK(cudaMemcpyAsync(a, seed, history * sizeof(float), cudaMemcpyDeviceToDevice, sm));
            CK(cudaMemcpyAsync(b, seed, history * sizeof(float), cudaMemcpyDeviceToDevice, sm));
            k_conv_b<<<grid(gC), BT, 0, sm>>>(a, in, weights, ya, 1, width, full);
            k_conv_b<true><<<grid(gC), BT, 0, sm>>>(b, in, weights, yb, 1, width, packed);
            k_kv_compare<<<grid((size_t)width * gC), BT, 0, sm>>>(ya, yb, (size_t)width * gC, bad);
            k_kv_compare<<<grid(history), BT, 0, sm>>>(a, b, history, bad);
            for (int accepted = 1; accepted <= width; ++accepted) {
                const size_t f = m5_history_snap_offset(accepted, gCONV, false) * gC;
                const size_t c = m5_history_snap_offset(accepted, gCONV, true) * gC;
                k_kv_compare<<<grid(history), BT, 0, sm>>>(full + f, packed + c, history, bad);
                ++comparisons;
            }
        }
        unsigned failures = 0; CK(cudaMemcpyAsync(&failures, bad, sizeof failures, cudaMemcpyDeviceToHost, sm)); CK(cudaStreamSynchronize(sm));
        CK(cudaFree(seed)); CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaFree(in)); CK(cudaFree(weights));
        CK(cudaFree(ya)); CK(cudaFree(yb)); CK(cudaFree(full)); CK(cudaFree(packed)); CK(cudaFree(bad));
        if (failures) die("m5: compact history snapshot check: %u mismatches", failures);
        fprintf(stderr, "m5: compact history snapshot check: %d rollback slices and convolution outputs passed\n", comparisons);
    }
    void check_kv_readers() {
        // The list kernels have release-specific assumptions. The raw
        // format check above/below is still applicable to tiny model builds.
        if (aHD != 256 || aKVG != 128 || iD != 128 || aTOPK != 2048) return;
        constexpr int rows = 2, n = aTOPK + 7, position = n - rows, out_ctx = n;
        constexpr size_t values = (size_t)n * aHD, score_values = (size_t)rows * aQH * n;
        float *source = card_own<float>(values, false), *reference = card_own<float>(values, false);
        uint8_t *codes = card_own<uint8_t>(values, false);
        float *scales = card_own<float>(values / aKVG, false);
        uint16_t *words = card_own<uint16_t>(values, false);
        float *queries = card_own<float>((size_t)rows * aOUT, false);
        float *weights = card_own<float>(rows * iH, false), *mix_scores = card_own<float>(score_values, false);
        int *pos = card_own<int>(1, false), *ids = card_own<int>(rows * aTOPK, false);
        uint8_t *masks = card_own<uint8_t>(rows * n, false);
        float *a = card_own<float>(score_values, false), *b = card_own<float>(score_values, false);
        unsigned *bad = card_own<unsigned>(1, false);
        CK(cudaMemcpyAsync(pos, &position, sizeof position, cudaMemcpyHostToDevice, sm));
        k_kv_reader_input<<<grid(values), BT, 0, sm>>>(source, values, 1);
        k_kv_reader_input<<<grid(rows * aOUT), BT, 0, sm>>>(queries, rows * aOUT, 2);
        k_kv_reader_input<<<grid(rows * iH), BT, 0, sm>>>(weights, rows * iH, 3);
        k_kv_reader_input<<<grid(score_values), BT, 0, sm>>>(mix_scores, score_values, 4);
        k_kv_reader_index<<<grid(rows * n), BT, 0, sm>>>(ids, masks, rows, n);
        k_pow2fp8<<<gridw(values / aKVG), BT, 0, sm>>>(source, reference, nullptr, (int)values, aKVG, 1, nullptr);
        k_pack_pow2fp8<<<gridw(values / aKVG), BT, 0, sm>>>(source, codes, scales, (int)values, aKVG, nullptr);
        k_pack_bf16<<<grid(values), BT, 0, sm>>>(source, words, values, nullptr, aHD);
        int tests = 0;
        const auto check_view = [&](const char *format, float *full, auto compact) {
            const auto compare = [&](const char *kernel, size_t count, auto launch) {
                CK(cudaMemsetAsync(a, 0xa5, count * sizeof(float), sm)); CK(cudaMemsetAsync(b, 0xa5, count * sizeof(float), sm));
                CK(cudaMemsetAsync(bad, 0, sizeof(unsigned), sm));
                launch(full, a); launch(compact, b);
                k_kv_compare<<<grid(count), BT, 0, sm>>>(a, b, count, bad);
                unsigned failures = 0; CK(cudaMemcpyAsync(&failures, bad, sizeof failures, cudaMemcpyDeviceToHost, sm)); CK(cudaStreamSynchronize(sm));
                if (failures) die("m5: KV reader check %s %s: %u mismatches", format, kernel, failures);
                ++tests;
            };
            compare("score", score_values, [&](auto v, float *out) { k_ascore<<<dim3(grid(n, BT / 32), rows), BT, 0, sm>>>(queries, v, pos, 0.125f, out, out_ctx); });
            compare("score-list", score_values, [&](auto v, float *out) { k_ascore_li<<<dim3(grid(aTOPK, BT / 32), rows), BT, 0, sm>>>(queries, v, ids, 0.125f, out, out_ctx); });
            compare("score-mtp-list", aQH * n, [&](auto v, float *out) { k_ascore_l<<<grid(aTOPK, BT / 32), BT, 0, sm>>>(queries, v, ids, 0.125f, out, out_ctx); });
            compare("mix", aOUT, [&](auto v, float *out) { k_amix<<<aQH, aHD * aMT, 0, sm>>>(v, masks, pos, mix_scores, out_ctx, out, 1); });
            compare("mix-rows", rows * aOUT, [&](auto v, float *out) { k_amix<true><<<dim3(aQH, rows), aHD * aMT, 0, sm>>>(v, masks, pos, mix_scores, out_ctx, out, 1, n); });
            compare("mix-list", rows * aOUT, [&](auto v, float *out) { k_amix_li<<<dim3(aQH, rows), aHD * aMT, 0, sm>>>(v, ids, mix_scores, out_ctx, out, 1); });
#if M5_HD == 256 && M5_TOPK == 2048
            compare("mix-group", rows * aOUT, [&](auto v, float *out) { k_amix_group<<<dim3(aQH, rows), aHD * aMT, 0, sm>>>(v, ids, mix_scores, out_ctx, out, 1); });
#endif
            compare("mix-mtp-list", aOUT, [&](auto v, float *out) { k_amix_l<<<aQH, aHD * aMT, 0, sm>>>(v, ids, mix_scores, out_ctx, out, 1); });
            compare("index", n, [&](auto v, float *out) { k_ilog<<<grid((size_t)n * iH), BT, 0, sm>>>(queries, weights, v, pos, out); });
            compare("index-rows", rows * n, [&](auto v, float *out) { k_ilog<true><<<dim3(grid((size_t)n * iH), rows), BT, 0, sm>>>(queries, weights, v, pos, out, n); });
        };
        check_view("FP8", reference, KVFP8View<aKVG>{codes, scales});
        check_view("BF16", source, KVBF16View{words});
        CK(cudaFree(source)); CK(cudaFree(reference)); CK(cudaFree(codes)); CK(cudaFree(scales)); CK(cudaFree(words));
        CK(cudaFree(queries)); CK(cudaFree(weights)); CK(cudaFree(mix_scores)); CK(cudaFree(pos)); CK(cudaFree(ids)); CK(cudaFree(masks));
        CK(cudaFree(a)); CK(cudaFree(b)); CK(cudaFree(bad));
        fprintf(stderr, "m5: KV reader check: %d FP8/BF16 kernel comparisons passed\n", tests);
    }
    void check_kv_format() {
        constexpr int row = 256, group = 128, prefix = 3, values = 1 << 16;
        constexpr size_t total = values + (prefix + 2) * row;
        float *input = card_own<float>(values, false), *reference = card_own<float>(total, false);
        uint8_t *codes = card_own<uint8_t>(total, false);
        float *scales = card_own<float>(total / group, false);
        int *position = card_own<int>(1, false);
        unsigned *bad = card_own<unsigned>(1, false);
        CK(cudaMemsetAsync(bad, 0, sizeof(unsigned), sm));
        CK(cudaMemsetAsync(reference, 0xa5, total * sizeof(float), sm));
        CK(cudaMemsetAsync(codes, 0xa5, total, sm));
        CK(cudaMemsetAsync(scales, 0xa5, total / group * sizeof(float), sm));
        const int offset = prefix; CK(cudaMemcpyAsync(position, &offset, sizeof offset, cudaMemcpyHostToDevice, sm));
        k_kv_code_check<<<grid(278 * 256), BT, 0, sm>>>(bad);
        k_kv_test_input<<<grid(values), BT, 0, sm>>>(input, values);
        k_pow2fp8<<<gridw(values / group), BT, 0, sm>>>(input, reference, nullptr, values, group, 1, position, row);
        k_pack_pow2fp8<<<gridw(values / group), BT, 0, sm>>>(input, codes, scales, values, group, position, row);
        k_kv_storage_check<<<grid(total), BT, 0, sm>>>(reference, codes, scales, total, prefix * row, prefix * row + values, group, bad);
        unsigned failures = 0; CK(cudaMemcpyAsync(&failures, bad, sizeof failures, cudaMemcpyDeviceToHost, sm)); CK(cudaStreamSynchronize(sm));
        CK(cudaFree(input)); CK(cudaFree(reference)); CK(cudaFree(codes)); CK(cudaFree(scales)); CK(cudaFree(position)); CK(cudaFree(bad));
        if (failures) die("m5: KV format check: %u mismatches", failures);
        fprintf(stderr, "m5: KV format check: 70612 code/scale pairs, %d BF16 inputs and guard rows passed\n", values);
        check_kv_readers();
    }
    void allocate_kv(float *&full, KVStorage &packed, size_t values, int group, bool compact, bool fp8) {
        if (!compact) { full = card<float>(values); return; }
        if (fp8) {
            packed.codes = card<uint8_t>(values);
            packed.scales = card<float>(values / group);
        } else packed.words = card<uint16_t>(values);
    }
    void setup(int context) {
        ctx = std::max(context, 1);
        if (packed_trunk_kv && !(bf && kv_quant && fp8_kv && fp8_idx && aHD == 256 && iD == 128))
            die("M5_PACKED_KV requires the released BF16/FP8 trunk formats");
        if (packed_mtp_kv && !(packed_trunk_kv && mtp_loaded && bf && kv_quant))
            die("M5_PACKED_MTP_KV requires a loaded drafter and packed trunk KV");
        if (split_refill) {
            CK(cudaStreamCreate(&refill));
            CK(cudaEventCreateWithFlags(&w1_ready, cudaEventDisableTiming));
            CK(cudaEventCreateWithFlags(&w2_ready, cudaEventDisableTiming));
        }
        CK(cudaStreamCreate(&side)); CK(cudaEventCreateWithFlags(&ev_fork, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&ev_join, cudaEventDisableTiming));
        CK(cudaStreamCreate(&sm));                           // a blocking stream: a synchronous copy waits for it
        if (getenv("M5_KV_FORMAT_CHECK") && atoi(getenv("M5_KV_FORMAT_CHECK")) == 1) check_kv_format();
        if (getenv("M5_HISTORY_SNAP_CHECK") && atoi(getenv("M5_HISTORY_SNAP_CHECK")) == 1) check_history_snap();
        if (getenv("M5_STATE_SNAP_CHECK") && atoi(getenv("M5_STATE_SNAP_CHECK")) == 1) check_state_snap();
        { // a build that contracts a * b + c is not this arithmetic
            const float in[3] = {1.0f + 0x1p-12f, 1.0f + 0x1p-12f, -1.0f}; float out = 0;
            float *d = card<float>(4); CK(cudaMemcpy(d, in, sizeof in, cudaMemcpyHostToDevice));
            k_fmad<<<1, 1, 0, sm>>>(d, d + 3); CK(cudaMemcpy(&out, d + 3, sizeof out, cudaMemcpyDeviceToHost)); CK(cudaFree(d));
            if (out != 0x1p-11f) die("this build contracts a * b + c into one operation: build with -fmad=false");
        }
        const size_t big = std::max({(size_t)nD, (size_t)aOUT, (size_t)fFF, (size_t)mSH, (size_t)mEH});
        const size_t W = std::max({bmax, visual_bmax, bDEF, prefix_rows});               // every scratch vector has room for a batch's positions, one after another
        st = card<float>(W * nS * nD); x = card<float>(W * nD); shc = card<float>(W * nD); y = card<float>(W * nD); u = card<float>(W * nD); u2 = card<float>(W * nD);
        tq = card<float>(W * big); tq2 = card<float>(W * big);
        const size_t score_values = m5_score_elements(W, aQH, ctx, aTOPK, round_capacity(), compact_scores);
        if (prefix_rows) {
            // GDP and attention are mutually exclusive. Dense follows their final writes on sm.
            // Keep the concurrent expert stream and both quantization buffers separate.
            const size_t gsize = W * (2*gC + 3*gOUT + gH + gH*gHH + gH*gPRE);
            const size_t asize = W * (2*aOUT + 2*aHD) + score_values;
            h1 = card<float>(std::max({gsize, asize, W*big}));
            qkv = h1; cv = qkv + W*gC; gate = cv + W*gC; dec = gate + W*gOUT;
            bet = dec + W*gH; go = bet + W*gH*gHH; gy = go + W*gOUT; gpre = gy + W*gOUT;
            aq = h1; ak = aq + W*aOUT; av = ak + W*aHD; ao = av + W*aHD; scores = ao + W*aOUT;
            if (gpre + W*gH*gPRE != h1 + gsize || scores + score_values != h1 + asize)
                die("invalid prefix scratch extent");
        } else {
            h1 = card<float>(W * big);
            qkv = card<float>(W * gC); cv = card<float>(W * gC); gate = card<float>(W * gOUT); dec = card<float>(W * gH); bet = card<float>(W * gH * gHH); go = card<float>(W * gOUT); gy = card<float>(W * gOUT); gpre = card<float>(W * gH * gPRE);
            aq = card<float>(W * aOUT); ak = card<float>(W * aHD); av = card<float>(W * aHD); ao = card<float>(W * aOUT); scores = card<float>(score_values);
        }
        mask = card<uint8_t>(ctx);
        if (compact_scores) fprintf(stderr, "m5: compact scores base=%zu bytes=%zu short_stride=%d verifier_rows=%d\n",
                                    W * aQH * ctx * sizeof(float), score_values * sizeof(float), std::min(ctx, aTOPK), round_capacity());
        tcnt = card<int>(grid(ctx, ISEG)); tidx = card<int>(aTOPK); tcntr = card<int>((size_t)round_capacity() * grid(ctx, ISEG)); tidxr = card<int>((size_t)round_capacity() * aTOPK); mcnt = card<int>(grid(ctx, ISEG)); midx = card<int>(aTOPK); dtop1 = card<int>(1); { const int v = aTOPK - 1; CK(cudaMemcpy(dtop1, &v, sizeof v, cudaMemcpyHostToDevice)); }
        dposr = card<int>(round_capacity()); maskr = card<uint8_t>((size_t)round_capacity() * ctx);   // attention_rows (allocated here: a window's rows may be captured in a graph)
        istr = grid(ctx, ISEG) * ISEG; hstr = grid(ctx, ISEG) * 3 * IBIN;   // the window's indexer, a row each (k_imask reads whole stretches)
        qinr = card<float>((size_t)round_capacity() * nD); iqbr = card<float>((size_t)round_capacity() * iH * iD); iqsr = card<float>((size_t)round_capacity() * iH); iwbr = card<float>((size_t)round_capacity() * iH);
        ilogr = card<float>((size_t)round_capacity() * istr); ihistr = card<int>((size_t)round_capacity() * hstr); iselr = card<ISel>((size_t)round_capacity() * 3);
        qin = card<float>(nD); iqb = card<float>(iH * iD); iqs = card<float>(iH); ikb = card<float>(W * iD); iwb = card<float>(iH); ilog = card<float>(ctx + 4);   // read four at a time
        ihist = card<int>((size_t)grid(ctx, ISEG) * 3 * IBIN); isel = card<ISel>(3);
        rl = card<float>(mE); z = card<float>(W * mEL); zq = card<float>(W * mEL); eh = card<float>(mEH); eh2 = card<float>(mEH); ey = card<float>(mEL); r = card<float>(W * mEL); rn = card<float>(W * mEL);
        routed = card<float>(W * nD); shared = card<float>(W * nD); hf = card<float>(W * nD); ew = card<uint8_t>((size_t)mEK * eBYTES); ehall = card<float>((prefix_rows ? bDEF : W) * mEK * mEH); dep = card<EP>(W); gplan = card<GPlan>(1, true); epart = card<float>((size_t)SP * mEL * mEK); dpos = card<int>(1, true);
        { void *h = nullptr, *d = nullptr; const size_t rb = (W * mE * sizeof(float) + 63) / 64 * 64, eb = W * 128;   // a batch's router logits and tables
          CK(cudaHostAlloc(&h, rb + eb + 64, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&d, h, 0));
          hrl = (float *)h; drl = (float *)d; hep = (EP *)((uint8_t *)h + rb); dhep = (EP *)((uint8_t *)d + rb);
          hflag = (volatile uint32_t *)((uint8_t *)h + rb + eb); dflag = (uint32_t *)((uint8_t *)d + rb + eb); *hflag = 0; dcount = card<uint32_t>(1, true); }
        { void *h = nullptr, *d = nullptr; CK(cudaHostAlloc(&h, ((size_t)nV + W * nD) * sizeof(float), cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&d, h, 0));
          hlogits = (float *)h; logits = (float *)d; hemb = hlogits + nV; demb = logits + nV; dlogits = card<float>(nV); dpick_ix = card<int>(mEK); dpick_w = card<float>(2 * mEK); }
        dpix = card<int>(W * mEK); dpw = card<float>(W * mEK); drc = card<float>(W * mE);
        for (Block &B : blocks) {
            if (B.gdp) { B.hist = card<float>((size_t)(gCONV - 1) * gC, true); B.S = card<float>((size_t)gH * gV * gK, true); }
            else {
                allocate_kv(B.K, B.Kpack, (size_t)ctx * aHD, aKVG, packed_trunk_kv, true);
                allocate_kv(B.V, B.Vpack, (size_t)ctx * aHD, aKVG, packed_trunk_kv, true);
                if (B.index == 1) allocate_kv(B.IK, B.IKpack, (size_t)ctx * iD, iD, packed_trunk_kv, true);
            }
        }
        if (mtp_loaded) {
            allocate_kv(mb.K, mb.Kpack, (size_t)ctx * aHD, aKVG, packed_mtp_kv, mtp_fp8_kv);
            allocate_kv(mb.V, mb.Vpack, (size_t)ctx * aHD, aKVG, packed_mtp_kv, mtp_fp8_kv);
            if (mb.index == 1) allocate_kv(mb.IK, mb.IKpack, (size_t)ctx * iD, iD, packed_mtp_kv, mtp_fp8_idx);
            memb = card<float>(nD); mcat = card<float>(2 * nD); mx = card<float>(nD); mres = card<float>(nD); msum = card<float>(nD); mstate = card<float>(nD); mout = card<float>(2 * nD);
        }
        if (packed_trunk_kv || (getenv("M5_KV_LAYOUT_TRACE") && atoi(getenv("M5_KV_LAYOUT_TRACE")) == 1)) {
            size_t trunk_kv = 0, trunk_ik = 0, draft_kv = 0, draft_ik = 0;
            int attention_blocks = 0, index_blocks = 0;
            for (const Block &B : blocks) if (!B.gdp) {
                ++attention_blocks;
                trunk_kv += B.Kpack.bytes((size_t)ctx * aHD, aKVG) + B.Vpack.bytes((size_t)ctx * aHD, aKVG);
                if (B.index == 1) { ++index_blocks; trunk_ik += B.IKpack.bytes((size_t)ctx * iD, iD); }
            }
            if (mtp_loaded) {
                draft_kv = mb.Kpack.bytes((size_t)ctx * aHD, aKVG) + mb.Vpack.bytes((size_t)ctx * aHD, aKVG);
                if (mb.index == 1) draft_ik = mb.IKpack.bytes((size_t)ctx * iD, iD);
            }
            fprintf(stderr, "m5: kv-layout rows=%d trunk_attention=%d trunk_indexers=%d trunk_kv=%zu trunk_ik=%zu draft_kv=%zu draft_ik=%zu scores=%zu trunk_fp8=%d/%d draft_fp8=%d/%d bf=%d packed_trunk=%d packed_mtp=%d\n",
                    ctx, attention_blocks, index_blocks, trunk_kv, trunk_ik, draft_kv, draft_ik,
                    score_values * sizeof(float), kv_quant && fp8_kv, kv_quant && fp8_idx,
                    kv_quant && mtp_fp8_kv, kv_quant && mtp_fp8_idx, bf, packed_trunk_kv, packed_mtp_kv);
        }
#ifdef M5_ROW2_RESIDENT
        row2_prepare();
#endif
        if (ecache_gb != 0) {                                // last: the expert places take what is left
            int used_layers = 0; for (const Block &B : eblocks) if (B.ffn == 2) ++used_layers;
            size_t fr = 0, tot = 0; CK(cudaMemGetInfo(&fr, &tot));
            double avail = (double)fr - ereserve_gb * 1e9;
            // What cudaMemGetInfo calls free does not follow what other programs hold on the card (the desktop: 700 to 1,400 MiB), and
            // where little is left Windows moves pages to the host. So the places also leave efloor_mb of what the driver says is
            // unused by everybody; the graphs and buffers made later come out of that.
            const CardMem cm = card_mem(); if (cm.total) { const double f = (double)cm.total - (double)cm.used - efloor_mb * 1e6; fprintf(stderr, "m5: before the experts %.0f of the card's %.0f MiB are in use, all programs together\n", cm.used / 1048576.0, cm.total / 1048576.0); if (f < avail) avail = f; }
            if (ecache_gb > 0) avail = std::min(avail, ecache_gb * 1e9);
            ecap = expert_budget_auto ? allocate_expert_budget(used_layers) :
                used_layers ? (int)std::min<double>(std::min(mE, ecap_max), std::floor(avail / ((double)used_layers * eBYTES))) : 0;
            if (ecap < mEK) ecap = 0;                        // a token's own experts must fit
#ifdef M5_ROW2_RESIDENT
            if (!ecap || ecap * used_layers <= mE)
                die("row2 requires one contiguous expert-cache allocation of more than one expert layer");
#endif
            if (ecap) {
                etot = ecap * used_layers; epool.clear(); eplace.assign(layers.size(), {}); eowner_l.assign(etot, -1); eowner_e.assign(etot, -1); eused.assign(etot, -1);
                // one block for all the places when the card gives it (place i at ebase + i * eBYTES), else a block a layer as before
                if ((!expert_budget_auto || !ebase) && cudaMalloc((void **)&ebase, (size_t)etot * eBYTES) != cudaSuccess) {
#ifdef M5_ROW2_RESIDENT
                    die("row2 could not allocate one contiguous expert cache");
#else
                    (void)cudaGetLastError(); ebase = nullptr;
                    fprintf(stderr, "m5: the places do not fit one block; a block a layer\n");
#endif
                }
                for (const Block &B : eblocks) if (B.ffn == 2) {
#ifdef M5_ROW2_RESIDENT
                    if (!ebase) die("row2 missing contiguous expert cache");
                    epool.push_back(ebase + epool.size() * (size_t)ecap * eBYTES);
#else
                    epool.push_back(ebase ? ebase + epool.size() * (size_t)ecap * eBYTES : card<uint8_t>((size_t)ecap * eBYTES));
#endif
                    eplace[B.layer].assign(mE, -1);
                }
                fprintf(stderr, "m5: %d of the %d experts of %d layers have a place on the card (%.2f GB)\n", etot, mE * used_layers, used_layers, (double)etot * eBYTES / 1e9);
            } else fprintf(stderr, "m5: NO EXPERT HAS A PLACE ON THE CARD: too little of its memory is free (%.1f GB after the margin of %.0f MB): every token fetches its experts from host memory, many times slower. Close what else uses the card and start again.\n", std::max(0.0, avail) / 1e9, efloor_mb);
        }
#ifdef M5_ROW2_RESIDENT
        if (!ecap || etot <= mE || !ebase) die("row2 requires one contiguous expert-cache allocation of more than one expert layer");
#endif
        use_read();
        if (lock_experts) {
            elock.assign(layers.size(), nullptr); ehave.assign(layers.size(), {}); edev.assign(layers.size(), nullptr);
            std::chrono::steady_clock::time_point f0;
            size_t packed_experts;
#ifdef M5_ROW2_RESIDENT
            if (row2_overlap_load) {
                f0 = std::chrono::steady_clock::now();
                packed_experts = row2_load_overlap();
            } else
#endif
            {
                for (const Block &B : eblocks) if (B.ffn == 2) {
                    void *h = nullptr;
#ifdef M5_ROW2_RESIDENT
                    if (!map_experts || cudaHostAlloc(&h, (size_t)mE * eBYTES, cudaHostAllocMapped) != cudaSuccess || !h)
                        die("row2 could not allocate mapped pinned experts for %s", layers[B.layer].prefix.c_str());
#else
                    if (map_experts && cudaHostAlloc(&h, (size_t)mE * eBYTES, cudaHostAllocMapped) != cudaSuccess) {
                        (void)cudaGetLastError(); h = nullptr; map_experts = false;
                        fprintf(stderr, "m5: THE MAPPING OF THE EXPERTS' HOST MEMORY TO THE CARD WAS REFUSED: the host chooses and brings the experts, the token's kernels in one row (as --row)\n");
                    }
                    if (!h && cudaHostAlloc(&h, (size_t)mE * eBYTES, cudaHostAllocDefault) != cudaSuccess) { (void)cudaGetLastError(); fprintf(stderr, "m5: no page-locked memory for the experts of %s; they come from the mapped file\n", layers[B.layer].prefix.c_str()); continue; }
#endif
                    elock[B.layer] = (uint8_t *)h; ehave[B.layer].assign(mE, 0);
                    if (map_experts) {
                        void *d = nullptr;
                        CK(cudaHostGetDevicePointer(&d, h, 0));
#ifdef M5_ROW2_RESIDENT
                        if (!d) die("row2 missing mapped device pointer for %s", layers[B.layer].prefix.c_str());
#endif
                        edev[B.layer] = (uint8_t *)d;
                    }
                }
                // filled now, by a few threads: a token must not wait for a mapped file
                f0 = std::chrono::steady_clock::now();
                for (uint32_t i = 0; i < shards.size(); ++i) (void)shard(i);
                std::vector<std::pair<int, int>> todo;
                for (const Block &B : eblocks) if (B.ffn == 2 && elock[B.layer]) for (int e = 0; e < mE; ++e) todo.push_back({B.layer, e});
#ifndef M5_ROW2_RESIDENT
                // The release uses lexical IDs. Visit adjacent file ranges together,
                // keeping layer and expert IDs as the destination, never the loop index.
                if (file_order) {
                    if (!map_experts || todo.empty()) die("--file-order requires all experts mapped");
                    const size_t want[4] = {e1c, e1s_raw, e2c, e2s_raw};
                    static_assert(e1c + e1s_raw + e2c + e2s_raw == eBYTES);
                    for (const auto &t : todo) {
                        const ERec &x = experts[layers[t.first].first + t.second];
                        if (x.shard[0] >= shards.size()) die("invalid expert shard");
                        const auto &s = shards[x.shard[0]];
                        if (!s.open || x.off[0] < s.header || !m5_pack_range_valid(x.off[0], eBYTES, s.map.n))
                            die("invalid expert range");
                        size_t at = 0;
                        for (int k = 0; k < 4; ++k) {
                            if (x.shard[k] != x.shard[0] || x.bytes[k] != want[k] || x.off[k] != x.off[0] + at)
                                die("--file-order requires contiguous expert tensors");
                            at += want[k];
                        }
                    }
                    std::sort(todo.begin(), todo.end(), [&](const auto &a, const auto &b) {
                        const ERec &x = experts[layers[a.first].first + a.second];
                        const ERec &y = experts[layers[b.first].first + b.second];
                        return std::make_pair(x.shard[0], x.off[0]) < std::make_pair(y.shard[0], y.off[0]);
                    });
                }
#endif
                std::atomic<size_t> next{0};
                const bool filled = m5_load_workers(8, [&](const std::atomic<bool> &failed) {
                    M5Handle event;
                    if (file_read) {
                        event.reset(CreateEventW(nullptr, TRUE, FALSE, nullptr));
                        if (!event) return false;
                    }
                    for (size_t i; !failed.load() && (i = next.fetch_add(1)) < todo.size();) {
                        const int li = todo[i].first, e = todo[i].second;
#ifdef M5_ROW2_RESIDENT
                        const bool ok = row2_pack_expert(li,e,elock[li]+(size_t)e*eBYTES);
                        if (!ok) {
                            fprintf(stderr, "row2 packing/roundtrip failed for %s expert %d\n", layers[li].prefix.c_str(),e);
                            return false;
                        }
#else
                        const ERec &x = experts[layers[li].first + e];
                        if (file_order) {
                            if (file_read) {
                                // Each worker owns its event. Never reuse a destination before completion.
                                static_assert(eBYTES <= MAXDWORD);
                                HANDLE h = shards[x.shard[0]].reader.get();
                                OVERLAPPED ov{};
                                ov.Offset = static_cast<DWORD>(x.off[0]);
                                ov.OffsetHigh = static_cast<DWORD>(x.off[0] >> 32);
                                ov.hEvent = event.get();
                                DWORD bytes = 0;
                                if (!h || !ResetEvent(ov.hEvent)) return false;
                                if (!ReadFile(h, elock[li] + (size_t)e * eBYTES, (DWORD)eBYTES, nullptr, &ov)
                                    && GetLastError() != ERROR_IO_PENDING) return false;
                                if (!GetOverlappedResult(h, &ov, &bytes, TRUE) || bytes != eBYTES) return false;
                                ehave[li][e] = 1;
                                continue;
                            }
                            const auto *p = shards[x.shard[0]].map.p + x.off[0];
                            memcpy(elock[li] + (size_t)e * eBYTES, p, eBYTES);
                            (void)VirtualUnlock((void *)p, eBYTES);
                            ehave[li][e] = 1;
                            continue;
                        }
                        const size_t want[4] = {e1c, e1s_raw, e2c, e2s_raw}; size_t at = 0; bool ok = true;
                        for (int k = 0; k < 4; ++k) { const Map &m = shards[x.shard[k]].map; ok = ok && x.bytes[k] == want[k] && x.off[k] >= shards[x.shard[k]].header && m5_pack_range_valid(x.off[k], x.bytes[k], m.n); if (ok) { memcpy(elock[li] + (size_t)e * eBYTES + at, m.p + x.off[k], want[k]); (void)VirtualUnlock((void *)(m.p + x.off[k]), want[k]); } at += want[k]; }   // VirtualUnlock of pages that are not locked takes them out of the working set: the file's pages are not held beside the copy
#endif
                        ehave[li][e] = ok;                           // a part out of place is reported when the expert is used
                    }
                    return true;
                });
                if (!filled) die("m5: expert loading worker failed");
                if (file_read) {
                    for (auto &s : shards) s.reader.reset();
                    fprintf(stderr, "m5: file-read experts %zu\n", todo.size());
                }
                if (file_order) fprintf(stderr, "m5: file-order experts %zu\n", todo.size());
                packed_experts = todo.size();
            }
#ifdef M5_ROW2_RESIDENT
            if (packed_experts != row2_experts) die("row2 active expert packing coverage mismatch");
            row2_publish();
#endif
            fprintf(stderr, "m5: %zu experts page-locked in host memory (%.1f GB) in %.1f s\n", packed_experts, (double)packed_experts * eBYTES / 1e9, std::chrono::duration<double>(std::chrono::steady_clock::now() - f0).count());
            if (map_experts) {                               // does a kernel read them where they lie? The last expert of every layer, copied by a kernel and compared on the host
                uint8_t *tmp = card<uint8_t>(eBYTES); std::vector<uint8_t> back(eBYTES); int nl = 0, same = 0, moved = 0; double us = 0;
                for (const Block &B : eblocks) if (B.ffn == 2 && edev[B.layer]) {
                    const uint8_t *src = edev[B.layer] + (size_t)(mE - 1) * eBYTES; const auto t0 = std::chrono::steady_clock::now();
                    k_fetch<<<128, BT, 0, sm>>>((const uint4 *)src, (uint4 *)tmp, eBYTES / 16); CK(cudaStreamSynchronize(sm));
                    us += 1e6 * std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
                    CK(cudaMemcpy(back.data(), tmp, eBYTES, cudaMemcpyDeviceToHost));
                    ++nl; same += memcmp(back.data(), elock[B.layer] + (size_t)(mE - 1) * eBYTES, eBYTES) == 0; moved += edev[B.layer] != elock[B.layer];
                }
                if (!in_pool(tmp)) CK(cudaFree(tmp));
#ifdef M5_ROW2_RESIDENT
                if (same != nl) die("row2 mapped expert byte check failed");
#endif
                fprintf(stderr, "m5: --map-experts: %d layers of experts mapped to the card (%d at another address than the host's); the last expert of each read by a kernel: %d of %d the same bytes, %.0f us each\n", nl, moved, same, nl, us / std::max(nl, 1));
            }
        }
        if (ecap && !use_file.empty()) {                     // the places start with the most used, the most used of all touched last
            long long n = 0; std::vector<std::pair<int, int>> all;
            for (const Block &B : eblocks) if (B.ffn == 2) for (int e = 0; e < mE; ++e) if (euse[B.layer][e]) all.push_back({B.layer, e});
            std::stable_sort(all.begin(), all.end(), [&](const std::pair<int, int> &a, const std::pair<int, int> &b) { return euse[a.first][a.second] > euse[b.first][b.second]; });
            if ((int)all.size() > etot) all.resize(etot);
            for (size_t k = all.size(); k-- > 0;) { ++eclock; (void)expert_place(all[k].first, all[k].second); ++n; }
            eclock += 1; ehit = emiss = 0;
            if (n) fprintf(stderr, "m5: %lld experts put on the card from the record of use\n", n);
        }
        places_to_card();
        if (expert_budget_auto) {
            CK(cudaDeviceSynchronize());
            const CardMem cm = card_mem();
            const uint64_t charged = std::max<uint64_t>(expert_budget_committed, cm.used);
            const bool ok = cm.total == expert_budget_total && cm.used > 0 && cm.used <= cm.total &&
                            budget_has_margin(cm.total, charged, expert_budget_cap, expert_budget_resident_margin);
            fprintf(stderr, "m5: expert-budget-resident total=%llu used=%llu charged=%llu cap=%llu margin=%llu ok=%d\n",
                    cm.total, cm.used, (unsigned long long)charged, (unsigned long long)expert_budget_cap,
                    (unsigned long long)expert_budget_resident_margin, (int)ok);
            if (!ok) die("automatic expert budget: insufficient physical memory after filling the cache");
        }
    }

    // ---- the forward pass
    static int grid(size_t n, int per = BT) { return (int)((n + per - 1) / per); }
    static int gridw(size_t warps) { return grid(warps, BT / 32); }   // blocks of BT threads for a kernel that takes a warp a unit
    // y = W x. An FP8 linear takes its input MXFP8-quantised (the quantisation belongs to the linear, so it is keyed on
    // the weight's stored form, as the reference keys it on the presence of a scale). round: the result is a BF16 tensor.
    // The head's 262,144 logits are written on the card and brought over in one copy: a kernel that wrote them row by row
    // into the host's memory took 825 us where the same kernel writing on the card takes 540 (--head-mapped: as before).
    bool head_mapped = false; float *dlogits = nullptr;
    // --card-pick: the first choice is taken on the card and one number comes to the host; the logits stay on the card.
    // pick_now: what the caller asks for this request (a draw with a temperature needs the logits: the path as before).
    // logits_host: whether the last step left its logits in hlogits; if not, its first choice is *htok.
    bool pick_card = false, pick_now = true, logits_host = true; float *dbv = nullptr; int *dbi = nullptr, *dtok = nullptr, *htok = nullptr; long long npick = 0;
    bool pick_on() const { return pick_card && pick_now && !dumps.on && !head_mapped && !timing && nV <= TB * BT; }
    int first_choice() const {
        if (!logits_host) return *htok;
        const float *h = hlogits; int best = 0; for (int i = 1; i < nV; ++i) if (h[i] > h[best]) best = i;   // equal values: the lower index
        return best;
    }
    void head_pick(const float *in) {
        if (!dbv) { dbv = card<float>(BT); dbi = card<int>(BT); dtok = card<int>(1); void *h = nullptr; CK(cudaHostAlloc(&h, 64, cudaHostAllocDefault)); htok = (int *)h; }
        mul(head, in, dlogits, false);
        k_top1a<<<(nV + TB - 1) / TB, TB, 0, sm>>>(dlogits, nV, dbv, dbi); k_top1b<<<1, BT, 0, sm>>>(dbv, dbi, (nV + TB - 1) / TB, dtok);
        CK(cudaMemcpyAsync(htok, dtok, sizeof(int), cudaMemcpyDeviceToHost, sm)); ++npick;
    }
    void headmul(const float *in) {
        if (head_mapped) { logits_host = true; mul(head, in, logits, false); return; }
        logits_host = true;                                  // whoever asks for the first choice after this reads the logits, not an older choice of the card's
        mul(head, in, dlogits, false); CK(cudaMemcpyAsync(hlogits, dlogits, (size_t)nV * sizeof(float), cudaMemcpyDeviceToHost, sm));
    }
    void mul(const Lin &L, const float *in, float *out, bool round) {
        if (L.kind == W_E4M3 && act_quant) { k_mxfp8<<<grid(L.cols), BT, 0, sm>>>(in, tq, L.cols); in = tq; }
        k_lin<<<(L.rows + LT / 32 - 1) / (LT / 32), LT, 0, sm>>>(L.kind, L.w, L.sc, L.rows, L.cols, in, out, round && bf);
    }
    // Up to six products in one launch. An E4M3 matrix gets its input quantised; those that share an input share that.
    struct MulSet { LinSet L; const float *qin[6]; int nq = 0; MulSet() { L.n = 0; } };
    void madd(MulSet &m, const Lin &l, const float *in, float *out, bool round) {
        int &n = m.L.n; if (n == 6) die("more than six products in one launch");
        const float *x = in;
        if (l.kind == W_E4M3 && act_quant) {
            if (m.nq && m.qin[0] != in) die("the products of one launch quantise one input");
            if (!m.nq) { k_mxfp8<<<grid(l.cols), BT, 0, sm>>>(in, tq, l.cols); m.qin[m.nq++] = in; }
            x = tq;
        }
        m.L.w[n] = l.w; m.L.sc[n] = l.sc; m.L.x[n] = x; m.L.y[n] = out; m.L.kind[n] = l.kind; m.L.cols[n] = l.cols; m.L.bf[n] = round && bf;
        m.L.end[n] = (n ? m.L.end[n - 1] : 0) + (l.rows + LT / 32 - 1) / (LT / 32) * (LT / 32); ++n;   // every matrix starts a block
    }
    void mrun(MulSet &m) { k_lins<<<(m.L.end[m.L.n - 1] + LT / 32 - 1) / (LT / 32), LT, 0, sm>>>(m.L); }
    bool merge = false;                                      // --merge: measured no quicker over HTTP (115 to 120 against 120 to 122 tok/s)
    // --step: a token's write into the streams waits for the read that follows it, and the two go in one launch (k_step).
    // The write is issued by itself (k_write, the same operations) wherever a stored graph begins or ends, so that a
    // graph never leaves a write to the host's memory of it, and before anything else that touches the streams.
    bool rstep = true; const float *pend_u = nullptr; FS pend_wr = {}, pend_ret = {}; long long nstep = 0;
    bool step_on() const { return rstep && !merge && dumps.light() && !timing; }
    void wflush() { if (pend_u) { k_write<<<grid(nD), BT, 0, sm>>>(st, pend_u, pend_wr, pend_ret, bf); pend_u = nullptr; } }
    void write(const float *uu, FS wr, FS ret) {
        if (!step_on()) { k_write<<<grid(nD), BT, 0, sm>>>(st, uu, wr, ret, bf); return; }
        wflush(); pend_u = uu; pend_wr = wr; pend_ret = ret;
    }
    void step_launch(int nr, FS fa, const float *wa, float *ya, FS fb, const float *wb, float *yb) {
        StepArg a = {}; a.u = pend_u; a.wr = pend_wr; a.ret = pend_ret; a.nr = nr; a.f[0] = fa; a.w[0] = wa; a.y[0] = ya; a.f[1] = fb; a.w[1] = wb; a.y[1] = yb;
        k_step<<<1, ST, 0, sm>>>(st, a, eps, bf); pend_u = nullptr; ++nstep;
    }
    void read_norm2(FS fa, const float *wa, float *ya, FS fb, const float *wb, float *yb) {   // two reads of the same streams
        if (step_on()) { step_launch(2, fa, wa, ya, fb, wb, yb); return; }
        read_norm(fa, wa, ya); read_norm(fb, wb, yb);
    }
    void read_norm(FS f, const float *w, float *out) {
        if (step_on()) { step_launch(1, f, w, out, f, w, out); return; }
        if (merge) { k_read_rms<<<1, BT, 0, sm>>>(st, f, w, out, eps, bf); return; }
        k_read<<<grid(nD), BT, 0, sm>>>(st, f, out); k_rms<<<1, BT, 0, sm>>>(out, w, out, nD, eps, bf);
    }

    void gdp(Block &B) {                                     // x -> u
        { MulSet m; madd(m, B.wq, x, qkv, true); madd(m, B.wk, x, qkv + gQ, true); madd(m, B.wv, x, qkv + gQ + gKK, true);
          madd(m, B.wgate, x, gate, true); madd(m, B.wdecay, x, dec, true); madd(m, B.wbeta, x, bet, true); mrun(m); } tk(T_GDPIN);
        k_conv<<<grid(gC), BT, 0, sm>>>(B.hist, qkv, B.cw, cv, bf);
        if (!grec.empty()) gdp_record(B, false);
        if (gdp_rec) k_gdp1<<<gH, BT, 0, sm>>>(B.S, cv, dec, bet, B.alog, B.dtb, go, oscale, bf);
        else k_gdp<<<gH, BT, 0, sm>>>(B.S, cv, dec, bet, B.alog, B.dtb, go, oscale, bf);
        k_gdp_gate<<<gH, BT, 0, sm>>>(go, gate, B.onorm, gy, bf); tk(T_GDPST);
        mul(B.wo, gy, u, true);
        if (!grec.empty()) gdp_record(B, true);
    }
    // --gdp-record <prefix> <a,b,..>: A RECORD, not a way to run (a token at a time, no graphs). For the GDP blocks with
    // these ordinals (0 = the first GDP block) every position's inputs of the recurrence are kept and written at the end
    // to <prefix>gdp-in-subNN.bin (NN the block's number in the dumps' names): int32 P, then float32 cv [P][gC] (the
    // convolved q | k | v), decay [P][gH], beta [P][gH * gHH], alog [gH], dtb [gH] (what engine/m5_prompt_probe.cu of
    // the prompt branch reads: 4 + P * 67,968 + 192 bytes), and after them the state after the last position,
    // [gH][gV][gK]. From position 0 and a zeroed state when the run starts there.
    struct GRec { int ord = 0; const Block *b = nullptr; std::vector<float> cv, dec, bet, s0, s1, xin; int P = 0; };
    std::vector<std::vector<int32_t>> grec_ids;             // the host's choice of experts, a layer's ten a position (--row)
    std::vector<GRec> grec; std::string grec_prefix;
    // --router-record <prefix>: A RECORD, not a way to run (a token at a time, no graphs, the host's choice). At every
    // expert layer the router's input (the norm's output shc, already rounded to BF16 when the model's rounding is on)
    // is kept as BF16, and the next expert layer's router is run on it to guess that layer's ten experts one layer
    // ahead. Written at the end: <prefix>router-in.bin, uint16 [layer][P][nD]; <prefix>router-guess.bin, int32
    // [layer][P][mEK], the guess for that layer made at the layer before (-1 for the first expert layer); <prefix>router-ids.bin,
    // int32 [layer][P][mEK], the host's own choice in the same run.
    std::string rrec_prefix; std::vector<std::vector<uint16_t>> rrec_in; std::vector<std::vector<int32_t>> rrec_guess, rrec_ids;
    long long rrec_inexact = 0; float *rrec_lg = nullptr;
    void router_record(const Block &B, const int *ix0) {
        if (rrec_in.size() < layers.size()) { rrec_in.resize(layers.size()); rrec_guess.resize(layers.size()); rrec_ids.resize(layers.size()); }
        rrec_ids[B.layer].insert(rrec_ids[B.layer].end(), ix0, ix0 + mEK);
        CK(cudaStreamSynchronize(sm)); std::vector<float> h(nD); CK(cudaMemcpy(h.data(), shc, nD * 4, cudaMemcpyDeviceToHost));
        std::vector<uint16_t> &o = rrec_in[B.layer];
        for (int i = 0; i < nD; ++i) { uint32_t b; memcpy(&b, &h[i], 4); rrec_inexact += (b & 0xffffu) != 0; o.push_back((uint16_t)(b >> 16)); }
        if (B.layer == 0) rrec_guess[0].insert(rrec_guess[0].end(), mEK, -1);
        const Block *N = nullptr; bool past = false;
        for (const Block &X : blocks) { if (past && X.ffn == 2) { N = &X; break; } if (&X == &B) past = true; }
        if (!N) return;
        if (!rrec_lg) rrec_lg = card<float>(mE);
        mul(N->gate, shc, rrec_lg, false); CK(cudaStreamSynchronize(sm));
        float lg[mE], key[mE]; int ix[mE]; CK(cudaMemcpy(lg, rrec_lg, sizeof lg, cudaMemcpyDeviceToHost));
        for (int e = 0; e < mE; ++e) { key[e] = sigm(lg[e]); if (N->bias) key[e] += N->bias[e]; ix[e] = e; }
        std::partial_sort(ix, ix + mEK, ix + mE, [&](int a, int b) { return key[a] > key[b] || (key[a] == key[b] && a < b); });
        rrec_guess[N->layer].insert(rrec_guess[N->layer].end(), ix, ix + mEK);
    }
    void router_record_write() {
        if (rrec_prefix.empty() || rrec_in.empty()) return;
        size_t n = 0; std::string name = rrec_prefix + "router-in.bin"; FILE *f = fopen(name.c_str(), "wb"); bool ok = f != nullptr;
        for (const auto &v : rrec_in) { ok = ok && fwrite(v.data(), 2, v.size(), f) == v.size(); n += v.size(); }
        if (!ok || fclose(f) != 0) die("the router's inputs were not written whole");
        fprintf(stderr, "m5: the router's inputs: %zu layers, %zu values as BF16 in %s; %lld of them were not BF16 already\n", rrec_in.size(), n, name.c_str(), rrec_inexact);
        name = rrec_prefix + "router-guess.bin"; f = fopen(name.c_str(), "wb"); ok = f != nullptr; n = 0;
        for (const auto &v : rrec_guess) { ok = ok && fwrite(v.data(), 4, v.size(), f) == v.size(); n += v.size(); }
        if (!ok || fclose(f) != 0) die("the guesses were not written whole");
        fprintf(stderr, "m5: the next layer's router on this layer's input: %zu numbers in %s\n", n, name.c_str());
        name = rrec_prefix + "router-ids.bin"; f = fopen(name.c_str(), "wb"); ok = f != nullptr; n = 0;
        for (const auto &v : rrec_ids) { ok = ok && fwrite(v.data(), 4, v.size(), f) == v.size(); n += v.size(); }
        if (!ok || fclose(f) != 0) die("the choices were not written whole");
        fprintf(stderr, "m5: the host's choice in the same run: %zu numbers in %s\n", n, name.c_str());
    }
    void gdp_record(Block &B, bool after) {
        int ord = 0; for (const Block &X : blocks) { if (&X == &B) break; ord += X.gdp; }
        for (GRec &g : grec) if (g.ord == ord) {
            const size_t nS_ = (size_t)gH * gV * gK; CK(cudaStreamSynchronize(sm)); g.b = &B;
            const auto take = [&](std::vector<float> &v, const float *d, size_t n) { const size_t at = v.size(); v.resize(at + n); CK(cudaMemcpy(v.data() + at, d, n * 4, cudaMemcpyDeviceToHost)); };
            if (after) { g.s1.clear(); take(g.s1, B.S, nS_); return; }
            if (!g.P) take(g.s0, B.S, nS_);
            take(g.xin, x, nD); take(g.cv, cv, gC); take(g.dec, dec, gH); take(g.bet, bet, (size_t)gH * gHH); ++g.P;
        }
    }
    void gdp_record_write() {
        for (GRec &g : grec) if (g.P && g.b) {
            char nn[32]; snprintf(nn, sizeof nn, "gdp-in-sub%02d.bin", g.b->m); const std::string name = grec_prefix + nn; FILE *f = fopen(name.c_str(), "wb"); if (!f) die("the GDP record cannot be written");
            std::vector<float> al(gH), dt(gH); CK(cudaMemcpy(al.data(), g.b->alog, gH * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(dt.data(), g.b->dtb, gH * 4, cudaMemcpyDeviceToHost));
            const int32_t P = g.P; bool ok = fwrite(&P, 4, 1, f) == 1;
            for (const std::vector<float> *v : {&g.cv, &g.dec, &g.bet, &al, &dt, &g.s1}) ok = ok && fwrite(v->data(), 4, v->size(), f) == v->size();
            ok = fclose(f) == 0 && ok; if (!ok) die("the GDP record was not written whole");
            fprintf(stderr, "m5: GDP block %d: %d positions recorded in %s\n", g.ord, g.P, name.c_str());
            snprintf(nn, sizeof nn, "gdp-x-sub%02d.bin", g.b->m); const std::string nx = grec_prefix + nn;   // the block's input after the read and the norm, [P][nD]
            f = fopen(nx.c_str(), "wb"); if (!f || fwrite(g.xin.data(), 4, g.xin.size(), f) != g.xin.size() || fclose(f) != 0) die("the GDP block's input was not written whole");
        }
        size_t nid = 0; for (const auto &v : grec_ids) nid += v.size();
        if (nid) {                                           // int32 [layer][P][mEK], the layers in their order, a position's ten largest first
            const std::string name = grec_prefix + "moe-ids-long.bin"; FILE *f = fopen(name.c_str(), "wb"); bool ok = f != nullptr;
            for (const auto &v : grec_ids) ok = ok && fwrite(v.data(), 4, v.size(), f) == v.size();
            if (!ok || fclose(f) != 0) die("the experts' numbers were not written whole");
            fprintf(stderr, "m5: the host's choice of experts: %zu layers, %zu numbers in %s\n", grec_ids.size(), nid, name.c_str());
        }
    }
    void store_kv_fp8(float *full, const KVStorage &packed, const float *source, int n, int group, int rown = 0, int threads = BT) {
        const int blocks = grid(n / group, threads / 32);
        if (packed.codes) k_pack_pow2fp8<<<blocks, threads, 0, sm>>>(source, packed.codes, packed.scales, n, group, dpos, rown);
        else k_pow2fp8<<<blocks, threads, 0, sm>>>(source, full, nullptr, n, group, 1, dpos, rown);
    }
    void store_kv_bf16(const KVStorage &packed, const float *source, size_t n, int rown) {
        k_pack_bf16<<<grid(n), BT, 0, sm>>>(source, packed.words, n, dpos, rown);
    }
    template<int Group, class Call> void read_kv(float *full, const KVStorage &packed, Call call) {
        if (packed.codes) call(packed.fp8<Group>());
        else if (packed.words) call(packed.bf16());
        else call(full);
    }
    template<class Call> void read_kv_pair(Block &B, Call call) {
        // Both stores in a block are created with the same format.
        if (B.Kpack.codes) call(B.Kpack.fp8<aKVG>(), B.Vpack.fp8<aKVG>());
        else if (B.Kpack.words) call(B.Kpack.bf16(), B.Vpack.bf16());
        else call(B.K, B.V);
    }
    // The indexer's scores of the positions 0 .. pos for the token at pos, into ilog. Its key joins the block's keys.
    void indexer(Block &B, int pos) {
        k_lnorm<<<1, BT, 0, sm>>>(x, B.iqn_w, B.iqn_b, qin, nD, ieps, bf);
        mul(B.iq, qin, iqb, true); mul(B.ik, x, ikb, true); mul(B.iw, x, iwb, true);
        k_lnorm<<<1, BT, 0, sm>>>(ikb, B.ikn_w, B.ikn_b, ikb, iD, ieps, bf);
        k_scale<<<1, BT, 0, sm>>>(iwb, iscale, nullptr, iH);
        if (kv_quant && fp8_idx) {                           // q stays as codes, its scale goes into the head's weight; the key is stored decoded
            k_pow2fp8<<<gridw(iH), BT, 0, sm>>>(iqb, iqb, iqs, iH * iD, iD, 0, nullptr);
            k_scale<<<1, BT, 0, sm>>>(iwb, 1.0f, iqs, iH);
            store_kv_fp8(B.IK, B.IKpack, ikb, iD, iD, 0, 32);
        } else if (B.IKpack.words) store_kv_bf16(B.IKpack, ikb, iD, iD);
        else CK(cudaMemcpy(B.IK + (size_t)pos * iD, ikb, iD * sizeof(float), cudaMemcpyDeviceToDevice));
        read_kv<iD>(B.IK, B.IKpack, [&](auto keys) { k_ilog<<<grid((size_t)abucket * iH), BT, 0, sm>>>(iqb, iwb, keys, dpos, ilog); });
    }
    // The indexer's choice made on the card (the default): past aTOPK positions the attention blocks then stay in the graphs.
    bool card_mask = true; bool mask_on() const { return card_mask && dumps.light() && !timing; }
    int *ihist = nullptr; ISel *isel = nullptr;
    void choose(int upto) { for (int d = 0; d < 4; ++d) k_imask<<<grid(upto, ISEG), IMT, 0, sm>>>(ilog, dpos, d, ihist, isel, mask); }
    void attention(Block &B, int pos) {                      // x -> u
        const int n = pos + 1;                               // the positions 0 .. pos are visible, the token's own included
        { MulSet m; madd(m, B.wq, x, aq, true); madd(m, B.wk, x, ak, true); madd(m, B.wv, x, av, true); mrun(m); }
        if (kv_quant && fp8_kv) {
            store_kv_fp8(B.K, B.Kpack, ak, aHD, aKVG);
            store_kv_fp8(B.V, B.Vpack, av, aHD, aKVG);
        } else if (B.Kpack.words) {
            store_kv_bf16(B.Kpack, ak, aHD, aHD);
            store_kv_bf16(B.Vpack, av, aHD, aHD);
        } else {
            CK(cudaMemcpy(B.K + (size_t)pos * aHD, ak, aHD * sizeof(float), cudaMemcpyDeviceToDevice));
            CK(cudaMemcpy(B.V + (size_t)pos * aHD, av, aHD * sizeof(float), cudaMemcpyDeviceToDevice));
        }
        if (B.index == 1) {
            indexer(B, pos);
            char name[64]; snprintf(name, sizeof name, "sub%02d_indexer_logits", B.m); dumps.row(name, ilog, n);
            have_mask = n > aTOPK;
            if ((have_mask || rows_mode) && mask_on()) choose(abucket);  // the same choice, made on the card (it does nothing up to aTOPK)
            else if (have_mask) {                            // the aTOPK positions with the largest score; equal scores: the earlier position
                std::vector<float> l(n); CK(cudaMemcpy(l.data(), ilog, n * sizeof(float), cudaMemcpyDeviceToHost));
                std::vector<int> ix(n); for (int i = 0; i < n; ++i) ix[i] = i;
                std::stable_sort(ix.begin(), ix.end(), [&](int a, int b) { return l[a] > l[b]; });
                std::vector<uint8_t> mk(n, 0); for (int i = 0; i < aTOPK; ++i) mk[ix[i]] = 1;
                CK(cudaMemcpy(mask, mk.data(), n, cudaMemcpyHostToDevice));
            }
        }
        read_kv_pair(B, [&](auto keys, auto values) {
            if (mtp_sparse && &B == &mb && !rows_mode && B.index != 0 && have_mask && n > aTOPK && mask_on()) {
                k_mcount<<<grid(n, ISEG), IMT, 0, sm>>>(mask, dpos, mcnt); k_mlist<<<grid(n, ISEG), IMT, 0, sm>>>(mask, dpos, mcnt, midx);
                k_ascore_l<<<grid(aTOPK, BT / 32), BT, 0, sm>>>(aq, keys, midx, ascale, scores, ctx);
                k_asoft<<<aQH, BT, 0, sm>>>(nullptr, dtop1, scores, ctx);          // the aTOPK listed scores: n = aTOPK
                k_amix_l<<<aQH, aHD * aMT, 0, sm>>>(values, midx, scores, ctx, ao, bf);
                mul(B.wo, ao, u, true);
                return;
            }
            if ((attn_list || attn_check) && &B != &mb && !rows_mode && B.index != 0 && abucket > aTOPK && mask_on()) {   // by the bucket: the graphs are kept by it
                // the list of the chosen positions, made by the layer that chooses; a layer that shares the choice uses it
                if (B.index == 1) { k_mcount<<<grid(abucket, ISEG), IMT, 0, sm>>>(mask, dpos, tcnt); k_mlist<<<grid(abucket, ISEG), IMT, 0, sm>>>(mask, dpos, tcnt, tidx); }
                const auto listed = [&] {
                    k_ascore_li<<<grid(aTOPK, BT / 32), BT, 0, sm>>>(aq, keys, tidx, ascale, scores, ctx);
                    k_asoft<true><<<aQH, BT, 0, sm>>>(mask, dpos, scores, ctx);
                    if (abucket >= amix_from) k_amix_li<<<aQH, aHD * aMT, 0, sm>>>(values, tidx, scores, ctx, ao, bf);
                    else k_amix<true><<<aQH, aHD * aMT, 0, sm>>>(values, mask, dpos, scores, ctx, ao, bf);
                };
                if (attn_check) {
                    cudaStreamCaptureStatus cs; CK(cudaStreamIsCapturing(sm, &cs)); if (cs != cudaStreamCaptureStatusNone) die("--attn-check runs without graphs (--no-graphs)");
                    std::vector<float> a(aOUT), b(aOUT);
                    listed(); CK(cudaMemcpyAsync(a.data(), ao, aOUT * 4, cudaMemcpyDeviceToHost, sm)); CK(cudaStreamSynchronize(sm));
                    k_ascore<<<grid(abucket, BT / 32), BT, 0, sm>>>(aq, keys, dpos, ascale, scores, ctx);
                    k_asoft<true><<<aQH, BT, 0, sm>>>(mask, dpos, scores, ctx);
                    k_amix<true><<<aQH, aHD * aMT, 0, sm>>>(values, mask, dpos, scores, ctx, ao, bf);
                    CK(cudaMemcpyAsync(b.data(), ao, aOUT * 4, cudaMemcpyDeviceToHost, sm)); CK(cudaStreamSynchronize(sm));
                    ++ac_n; if (memcmp(a.data(), b.data(), aOUT * 4)) ++ac_bad;
                } else listed();
                mul(B.wo, ao, u, true);
                return;
            }
            const bool sel = B.index != 0 && (rows_mode || (have_mask && n > aTOPK));   // in a window's rows the card decides by the row's position
            k_ascore<<<grid(abucket, BT / 32), BT, 0, sm>>>(aq, keys, dpos, ascale, scores, ctx);
            if (rows_mode) {                                     // the row's n decides on the card
                k_asoft<true><<<aQH, BT, 0, sm>>>(sel ? mask : nullptr, dpos, scores, ctx);
                k_amix<true><<<aQH, aHD * aMT, 0, sm>>>(values, sel ? mask : nullptr, dpos, scores, ctx, ao, bf);
            } else {
                k_asoft<<<aQH, BT, 0, sm>>>(sel ? mask : nullptr, dpos, scores, ctx);
                k_amix<<<aQH, aHD * aMT, 0, sm>>>(values, sel ? mask : nullptr, dpos, scores, ctx, ao, bf);
            }
            mul(B.wo, ao, u, true);
        });
    }
    void dense(Block &B, const float *in, float *out) {      // w2 relu2(w1 in); also the shared expert
        mul(B.f1, in, h1, true);
        k_relu2<<<grid(B.f1.rows), BT, 0, sm>>>(h1, h1, B.f1.rows, bf);
        mul(B.f2, h1, out, true);
    }
    // The routed experts on the shortcut input shc -> routed, the shared expert on y -> shared.
    bool card_layer(bool batched) const { return card_on && (batched || card_write) && dumps.light() && !eforce_n && !pick_check && !htime && !timing; }
    // A layer of routed experts with nothing asked of the host: P = 0 a token by itself, else a batch of P positions.
    bool revisit_enabled = false, revisit_active = false;
    void batch_place(Block &B, int rows) {
        if (revisit_active) k_revisit<<<1, mE, 0, sm>>>(pt, B.layer, dpix, dpw, rows * mEK, dep, dfsrc, dfdst, dfn, (int)layers.size() - 1);
        else k_place<<<1, mE, 0, sm>>>(pt, B.layer, dpix, dpw, rows * mEK, dep, dfsrc, dfdst, dfn);
    }
    void experts_card(Block &B, int P) {
        const int Q = P ? P : 1;
        if (gopen()) {
            if (P) { read_norm_b(B.rd_f, B.norm_f, y, P); MulSetB m(P); maddb(m, B.gate, shc, drc, false, mE); maddb(m, B.down, shc, z, true, mEL); mrunb(m); }
            else { read_norm(B.rd_f, B.norm_f, y); MulSet m; madd(m, B.gate, shc, drc, false); madd(m, B.down, shc, z, true); mrun(m); }
            if (P) { k_pick<<<Q, mE, 0, sm>>>(drc, B.dbias, dpix, dpw, 1); batch_place(B, Q); }
            else k_pickplace<<<1, mE, 0, sm>>>(drc, B.dbias, dpix, dpw, pt, B.layer, dep, dfsrc, dfdst, dfn);
            if (time_forks) k_fork_stamp<<<1, 1, 0, sm>>>(0);
            k_fetchl<<<128, BT, 0, sm>>>(dfsrc, dfdst, dfn);
            if (time_forks) k_serial_fetch_sum<<<1, 1, 0, sm>>>();
            if (place_check) place_check_layer(B.layer, Q * mEK);
            if (act_quant) k_mxfp8<<<grid((size_t)Q * mEL), BT, 0, sm>>>(z, zq, Q * mEL); else CK(cudaMemcpyAsync(zq, z, (size_t)Q * mEL * sizeof(float), cudaMemcpyDeviceToDevice, sm));
            if (P) dense_b(B, y, shared, P); else dense(B, y, shared);
            expert_products(Q);
            k_rms<<<Q, BT, 0, sm>>>(r, B.rnorm, rn, mEL, eps, bf);
            if (P) mulb(B.up, rn, routed, true, P); else mul(B.up, rn, routed, true);
            k_add<<<grid((size_t)Q * nD), BT, 0, sm>>>(routed, shared, u2, Q * nD);
            if (P) k_write<<<dim3(grid(nD), P), BT, 0, sm>>>(st, u2, B.wr_f, B.ret_f, bf); else write(u2, B.wr_f, B.ret_f);
        }
    }
    // A token's layer in two parts (--side). The first, before the mixer, inside the block's open graph: route, choice,
    // fork, the experts on the side. The second, after the mixer: the shared expert, the meeting, the sum and the write.
    // The same for a batch of up to LB positions (the default since it was measured: the same bits, 16 to 19 % quicker
    // batches of 2 and 4; --no-side-batch as before). share_exp (--share-experts): an expert that several of
    // 2 to SP positions chose is read once for them.
    bool side_batch = true, share_exp = false; float *epart = nullptr;
    bool visual_side = false;
    bool prefill_side = false;
    int prefill_forks = 0;
    bool side_layer_b(const Block &B, int P) const {
        // Only uncaptured wide batches can change the stream topology.
        const bool text_wide = prefill_side && !visual && !snapping && !guse &&
                               abucket <= aTOPK && P >= 64 && P <= std::max(512, prefix_rows);
        // The text and image readers share captured graphs for smaller widths.
        const bool wide = visual_side && visual && !guse && abucket <= aTOPK &&
                          (P >= 64 || (visual_tail && P > 32));
        return side_on && side_batch && (P <= LB || (snapping && P == bMaxVR && long_period) || wide || text_wide) && B.ffn == 2 && card_layer(true) && !place_check;
    }
    void expert_products(int P) {
#ifdef M5_ROW2_RESIDENT
        if (!row2_ready || share_exp || exp_mode) die("row2 requires ready default expert products");
#endif
        if (share_exp && P >= 2 && P <= SP) {
            k_exp1s<<<dim3(mEK * (mEH / 32), P), 32 * ET, 0, sm>>>(dep, P, zq, ehall, bf, act_quant);
            k_exp2s<<<dim3(mEL, P), 32 * mEK, 0, sm>>>(dep, P, ehall, epart);
            k_exp2w<<<dim3(grid(mEL), P), BT, 0, sm>>>(dep, epart, r);
        } else exps(dep, P);
    }
    // the routed experts' two products for P positions from the table d (zq -> ehall -> r): --exp-group, --exp-v2 or as before
    int exp_mode = 0; GPlan *gplan = nullptr;
    void exps(const EP *d, int P) {
        if (prefix_rows && P > bDEF) {
            // Expert placement spans the entire prefix batch. Only tile the hidden activations.
            if (share_exp || exp_mode || P > prefix_rows) die("unsupported prefix expert tile");
            for (int i = 0; i < P; i += bDEF) {
                const int count = std::min(P - i, bDEF);
                k_exp1<<<dim3(mEK * (mEH / 32), count), 32 * ET, 0, sm>>>(d+i, zq+i*mEL, ehall, bf, act_quant);
                k_exp2<<<dim3(mEL, count), 32 * mEK, 0, sm>>>(d+i, ehall, r+i*mEL);
            }
            return;
        }

#ifdef M5_ROW2_RESIDENT
        if (!row2_ready || exp_mode) die("row2 requires ready default expert products");
#endif
        if (exp_mode == 3 && P <= SP) {                       // --exp-tile
            k_plan<<<1, 32, 0, sm>>>(d, P, gplan);
            const int n1 = P * mEK * (mEH / XR), n2 = P * mEK * (mEL / X2R);
            if (P == 1) { k_exp1t<1><<<n1, 256, 0, sm>>>(gplan, zq, ehall, bf, act_quant); k_exp2t<1><<<n2, 32 * X2R, 0, sm>>>(gplan, ehall, epart); }
            else if (P == 2) { k_exp1t<2><<<n1, 256, 0, sm>>>(gplan, zq, ehall, bf, act_quant); k_exp2t<2><<<n2, 32 * X2R, 0, sm>>>(gplan, ehall, epart); }
            else { k_exp1t<SP><<<n1, 256, 0, sm>>>(gplan, zq, ehall, bf, act_quant); k_exp2t<SP><<<n2, 32 * X2R, 0, sm>>>(gplan, ehall, epart); }
            k_exp2w<<<dim3(grid(mEL), P), BT, 0, sm>>>(d, epart, r);
        } else if (exp_mode == 2 && P >= 2 && P <= GP) {               // one position: nothing to group (--exp-v2's kernels)
            k_plan<<<1, 32, 0, sm>>>(d, P, gplan);
            const int nb = P * mEK * (mEH / 32);
            if (P <= 2) k_exp1g<2><<<nb, 32 * ET, 0, sm>>>(gplan, zq, ehall, bf, act_quant);
            else if (P <= 4) k_exp1g<4><<<nb, 32 * ET, 0, sm>>>(gplan, zq, ehall, bf, act_quant);
            else k_exp1g<GP><<<nb, 32 * ET, 0, sm>>>(gplan, zq, ehall, bf, act_quant);
            k_exp2g<<<mEL, G2T, 0, sm>>>(d, gplan, P, ehall, r);
        } else if (exp_mode >= 1) {
            k_exp1b<<<dim3(mEK * (mEH / 32), P), 32 * ET, 0, sm>>>(d, zq, ehall, bf, act_quant);
            k_exp2b<<<dim3(mEL, P), 32 * mEK, 0, sm>>>(d, ehall, r);
        } else {
            k_exp1<<<dim3(mEK * (mEH / 32), P), 32 * ET, 0, sm>>>(d, zq, ehall, bf, act_quant);
            k_exp2<<<dim3(mEL, P), 32 * mEK, 0, sm>>>(d, ehall, r);
        }
    }
    int fork_fetch_blocks = getenv("M5_FORK_FETCH_BLOCKS") && !strcmp(getenv("M5_FORK_FETCH_BLOCKS"), "64") ? 64 : 128;
    bool time_forks = getenv("M5_TIME_FORKS") && atoi(getenv("M5_TIME_FORKS")) == 1;
    void experts_fork_b(Block &B, int P) {                   // experts_fork for P positions
        if (prefill_side && P >= 64 && !visual) ++prefill_forks;
        { MulSetB m(P); maddb(m, B.gate, shc, drc, false, mE); maddb(m, B.down, shc, z, true, mEL); mrunb(m); }
        if (act_quant) k_mxfp8<<<grid((size_t)P * mEL), BT, 0, sm>>>(z, zq, P * mEL); else CK(cudaMemcpyAsync(zq, z, (size_t)P * mEL * sizeof(float), cudaMemcpyDeviceToDevice, sm));
        CK(cudaEventRecord(ev_fork, sm)); CK(cudaStreamWaitEvent(side, ev_fork, 0));
        std::swap(sm, side); std::swap(tq, tq2);             // what follows is issued on the side
        k_pick<<<P, mE, 0, sm>>>(drc, B.dbias, dpix, dpw, 1); batch_place(B, P);
        if (time_forks) k_fork_stamp<<<1, 1, 0, sm>>>(0);
        if (split_refill && P == 2) {
            // The projections read disjoint byte ranges. Start W2 transfer
            // once W1 weights are resident and join it before the second product.
            ++half_sites;
            k_fetch_part<false><<<fork_fetch_blocks,BT,0,sm>>>(dfsrc,dfdst,dfn);
            CK(cudaEventRecord(w1_ready,sm));
            CK(cudaStreamWaitEvent(refill,w1_ready,0));
            k_fetch_part<true><<<fork_fetch_blocks,BT,0,refill>>>(dfsrc,dfdst,dfn);
            CK(cudaEventRecord(w2_ready,refill));
            k_exp1<<<dim3(mEK * (mEH / 32), P), 32 * ET, 0, sm>>>(dep, zq, ehall, bf, act_quant);
            CK(cudaStreamWaitEvent(sm,w2_ready,0));
            k_exp2<<<dim3(mEL, P), 32 * mEK, 0, sm>>>(dep, ehall, r);
        } else {
            k_fetchl<<<fork_fetch_blocks, BT, 0, sm>>>(dfsrc, dfdst, dfn);
            if (time_forks) k_fork_stamp<<<1, 1, 0, sm>>>(1);
            expert_products(P);
        }
        k_rms<<<P, BT, 0, sm>>>(r, B.rnorm, rn, mEL, eps, bf);
        mulb(B.up, rn, routed, true, P);
        std::swap(sm, side); std::swap(tq, tq2);
        if (time_forks) k_fork_stamp<<<1, 1, 0, side>>>(2);
        CK(cudaEventRecord(ev_join, side)); ++nfork;
    }
    void experts_join_b(Block &B, int P) {
        if (gopen()) {
            read_norm_b(B.rd_f, B.norm_f, y, P);
            if (time_forks) k_fork_stamp<<<1, 1, 0, sm>>>(4);
            dense_b(B, y, shared, P);
            if (time_forks) k_fork_stamp<<<1, 1, 0, sm>>>(3);
            CK(cudaStreamWaitEvent(sm, ev_join, 0));
            if (time_forks) k_fork_sum<<<1, 1, 0, sm>>>(P, dfn);
            k_add<<<grid((size_t)P * nD), BT, 0, sm>>>(routed, shared, u2, P * nD);
            k_write<<<dim3(grid(nD), P), BT, 0, sm>>>(st, u2, B.wr_f, B.ret_f, bf);
        }
    }
    bool side_layer(const Block &B) const { return side_on && B.ffn == 2 && card_layer(false) && !place_check && (B.gdp || agraph || !guse); }
    void experts_fork(Block &B) {
        { MulSet m; madd(m, B.gate, shc, drc, false); madd(m, B.down, shc, z, true); mrun(m); }
        if (!side_pick) k_pickplace<<<1, mE, 0, sm>>>(drc, B.dbias, dpix, dpw, pt, B.layer, dep, dfsrc, dfdst, dfn);
        if (act_quant) k_mxfp8<<<grid(mEL), BT, 0, sm>>>(z, zq, mEL); else CK(cudaMemcpyAsync(zq, z, mEL * sizeof(float), cudaMemcpyDeviceToDevice, sm));
        CK(cudaEventRecord(ev_fork, sm)); CK(cudaStreamWaitEvent(side, ev_fork, 0));
        std::swap(sm, side); std::swap(tq, tq2);             // what follows is issued on the side
        if (side_pick) k_pickplace<<<1, mE, 0, sm>>>(drc, B.dbias, dpix, dpw, pt, B.layer, dep, dfsrc, dfdst, dfn);
        if (time_forks) k_fork_stamp<<<1, 1, 0, sm>>>(0);
        k_fetchl<<<fork_fetch_blocks, BT, 0, sm>>>(dfsrc, dfdst, dfn);
        if (time_forks) k_fork_stamp<<<1, 1, 0, sm>>>(1);
        exps(dep, 1);
        k_rms<<<1, BT, 0, sm>>>(r, B.rnorm, rn, mEL, eps, bf);
        mul(B.up, rn, routed, true);
        std::swap(sm, side); std::swap(tq, tq2);
        if (time_forks) k_fork_stamp<<<1, 1, 0, side>>>(2);
        CK(cudaEventRecord(ev_join, side)); ++nfork;
    }
    void experts_join(Block &B) {
        if (gopen()) {
            read_norm(B.rd_f, B.norm_f, y);
            if (time_forks) k_fork_stamp<<<1, 1, 0, sm>>>(4);
            dense(B, y, shared);
            if (time_forks) k_fork_stamp<<<1, 1, 0, sm>>>(3);
            CK(cudaStreamWaitEvent(sm, ev_join, 0));
            if (time_forks) k_fork_sum<<<1, 1, 0, sm>>>(1, dfn);
            k_add<<<grid(nD), BT, 0, sm>>>(routed, shared, u2, nD);
            write(u2, B.wr_f, B.ret_f);
        }
    }
    void experts_ffn(Block &B) {
        if (card_layer(false)) { experts_card(B, 0); return; }
        char name[64]; const ELayer &l = layers[B.layer]; tk(T_REST);
        if (gopen()) {
            read_norm(B.rd_f, B.norm_f, y);
            { MulSet m; madd(m, B.gate, shc, drl, false);    // the router's logits stay float32; written to the host's memory
              madd(m, B.down, shc, z, true); mrun(m); }
            if (pick_check) k_pick<<<1, mE, 0, sm>>>(drl, B.dbias, dpick_ix, dpick_w, 0);
            k_flag<<<1, 32, 0, sm>>>(dcount, dflag);
            if (act_quant) k_mxfp8<<<grid(mEL), BT, 0, sm>>>(z, zq, mEL); else CK(cudaMemcpyAsync(zq, z, mEL * sizeof(float), cudaMemcpyDeviceToDevice, sm));
            tk(T_ROUTE); dense(B, y, shared); tk(T_SHARED);  // the shared expert does not wait for the host's choice
        }
        gclose();                                            // the host chooses, as soon as the logits are there
        float lg[mE], score[mE], key[mE]; int ix[mE]; const double h0 = htime ? now_s() : 0;
        { const uint32_t want = ++hcount; long long spins = 0;
          while (*hflag != want) if (++spins > 2000000000LL) { CK(cudaStreamSynchronize(sm)); if (*hflag != want) die("the card did not report a router's logits"); } }
        memcpy(lg, hrl, sizeof lg); const double h1 = htime ? now_s() : 0;
        for (int e = 0; e < mE; ++e) { score[e] = sigm(lg[e]); key[e] = B.bias ? score[e] + B.bias[e] : score[e]; ix[e] = e; }
        std::partial_sort(ix, ix + mEK, ix + mE, [&](int a, int b) { return key[a] > key[b] || (key[a] == key[b] && a < b); });   // the mEK largest, largest first; equal keys: the lower index
        if (pick_check) {                                    // the card's choice and weights against these, before anything is forced
            int cix[mEK]; float cw[2 * mEK], hw[mEK]; double hs = 0; for (int k = 0; k < mEK; ++k) hs += (double)score[ix[k]];
            for (int k = 0; k < mEK; ++k) { hw[k] = score[ix[k]] / (float)hs; hw[k] = hw[k] * (float)M5_ESCALE; }
            CK(cudaStreamSynchronize(sm)); CK(cudaMemcpy(cix, dpick_ix, sizeof cix, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(cw, dpick_w, sizeof cw, cudaMemcpyDeviceToHost));
            ++pick_n; const bool bi = memcmp(cix, ix, sizeof cix) != 0, bw = memcmp(cw, hw, sizeof hw) != 0; bool bs = false; pick_bad_ix += bi;
            if (!bi) { for (int k = 0; k < mEK; ++k) { const float hsc = score[ix[k]]; bs = bs || memcmp(&hsc, &cw[mEK + k], 4) != 0; pick_max_s = std::max(pick_max_s, fabs((double)cw[mEK + k] - hsc) / hsc); pick_max_w = std::max(pick_max_w, fabs((double)cw[k] - hw[k]) / hw[k]); }
                pick_bad_s += bs; pick_bad_w += bw && !bs; }   // a score differs: the exp; the scores the same and a weight not: the sum or the division
            if ((bi || bw) && pick_bad_ix + pick_bad_w + pick_bad_s <= 8) { fprintf(stderr, "m5: pick: layer %d position %d: the host", B.layer, n_seen); for (int k = 0; k < mEK; ++k) fprintf(stderr, " %d:%.9g", ix[k], hw[k]); fprintf(stderr, "; the card"); for (int k = 0; k < mEK; ++k) fprintf(stderr, " %d:%.9g", cix[k], cw[k]); fprintf(stderr, "\n"); }
        }
        force(B.layer, n_seen, ix);
        if (!rrec_prefix.empty()) router_record(B, ix);
        if (!grec.empty()) { if (grec_ids.size() < layers.size()) grec_ids.resize(layers.size()); grec_ids[B.layer].insert(grec_ids[B.layer].end(), ix, ix + mEK); }
        double sum = 0; for (int k = 0; k < mEK; ++k) sum += (double)score[ix[k]];
        float wt[mEK]; for (int k = 0; k < mEK; ++k) { wt[k] = score[ix[k]] / (float)sum; wt[k] = wt[k] * (float)M5_ESCALE; }
        if (dumps.on) {
            snprintf(name, sizeof name, "sub%02d_moe_router_logits", B.f); dumps.host(name, lg, mE);
            snprintf(name, sizeof name, "sub%02d_moe_topk_weights", B.f); dumps.host(name, wt, mEK);
            snprintf(name, sizeof name, "sub%02d_moe_topk_ids", B.f); for (int k = 0; k < mEK; ++k) dumps.ids[name].push_back(ix[k]);
        }
        // The reference adds the chosen experts in the order of their index, starting from zero.
        int order[mEK]; for (int k = 0; k < mEK; ++k) order[k] = k;
        std::sort(order, order + mEK, [&](int a, int b) { return ix[a] < ix[b]; });
        tk(T_ROUTE);
        ++eclock;
        EP ep; double hb = 0; const long long miss0 = emiss;
        for (int k = 0; k < mEK; ++k) {
            ++euse[B.layer][ix[order[k]]];
            uint8_t *slot = expert_place(B.layer, ix[order[k]]);
            if (!slot) { const double b0 = htime ? now_s() : 0; slot = ew + (size_t)k * eBYTES; expert_to_card(l, ix[order[k]], slot); if (htime) hb += now_s() - b0; }
            ep.p[k] = slot; ep.w[k] = wt[order[k]];
        }
        *hep = ep;
        tok_miss += emiss != miss0;
        if (htime) { const double h2 = now_s(); hsum[0] += h1 - h0; hsum[1] += h2 - h1 - hb; hsum[2] += hb; }
        tk(T_BRING);
        if (gopen()) {
            k_table<<<1, 32, 0, sm>>>(dhep, dep);
            exps(dep, 1);                                    // the hidden activations are quantised again before w2
            tk(T_EXPERT); tk(T_EXPERT2);
            k_rms<<<1, BT, 0, sm>>>(r, B.rnorm, rn, mEL, eps, bf);   // rounds its input to BF16 first, as the reference rounds the sum
            mul(B.up, rn, routed, true); tk(T_ROUTE);
            k_add<<<grid(nD), BT, 0, sm>>>(routed, shared, u2, nD);  // added in float32, rounded only by the write
            write(u2, B.wr_f, B.ret_f);
        }
        snprintf(name, sizeof name, "sub%02d_moe_routed", B.f); dumps.dev(name, routed, {(size_t)nD});
        snprintf(name, sizeof name, "sub%02d_moe_shared", B.f); dumps.dev(name, shared, {(size_t)nD});
    }

    // ---- A PROMPT READ IN BATCHES. P positions go through a block together: the products read a weight once for up to
    // LB of them, the recurrences (the convolution's history, the GDP state) take them in their order inside one
    // launch, a position of a sparse attention block sees the keys up to its own, and every position chooses its own
    // experts. Each position's arithmetic is the token path's, operation for operation, so the bits are meant to be the
    // same; tools check that against a pass a token at a time.
    struct MulSetB { LinSetB S; const float *qin = nullptr; MulSetB(int P) { S.L.n = 0; S.P = P; } };
    void maddb(MulSetB &m, const Lin &l, const float *in, float *out, bool round, int ys) {
        LinSet &L = m.S.L; int &n = L.n; if (n == 6) die("more than six products in one launch");
        if (l.rows % (BT / 32)) die("a batched product of %d rows: the kernel works in whole groups of %d (its rows past the matrix would write into the next position)", l.rows, BT / 32);
        const float *xin = in;
        if (l.kind == W_E4M3 && act_quant) {
            if (m.qin && m.qin != in) die("the products of one launch quantise one input");
            if (!m.qin) { k_mxfp8<<<grid((size_t)l.cols * m.S.P), BT, 0, sm>>>(in, tq, l.cols * m.S.P); m.qin = in; }
            xin = tq;
        }
        L.w[n] = l.w; L.sc[n] = l.sc; L.x[n] = xin; L.y[n] = out; L.kind[n] = l.kind; L.cols[n] = l.cols; L.bf[n] = round && bf;
        m.S.xs[n] = l.cols; m.S.ys[n] = ys;
        L.end[n] = (n ? L.end[n - 1] : 0) + (l.rows + BT / 32 - 1) / (BT / 32) * (BT / 32); ++n;
    }
    bool fp8_three = false;
    bool lin_width = true;                                   // a product kernel of fixed width for batches of 1, 2, 3, 4, 8 (the default since it was measured:
                                                             // the same bits, batches of 4 13.9 to 10.7 ms); --no-lin-width: the counted one
    bool lin_pdl = false;                                     // --lin-pdl: the batched products launched in the shadow of the kernel before; tried and off
                                                              // (s47: the window's products at 2 positions 3.10 -> 3.29 ms, conv 173 -> 168 tok/s)
    template <int N> void linsb_pdl(const LinSetB &S, dim3 gr) {
        cudaLaunchConfig_t c = {}; c.gridDim = gr; c.blockDim = dim3(BT); c.stream = sm; cudaLaunchAttribute at[1];
        at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1; c.attrs = at; c.numAttrs = 1;
        LinSetB T = S; T.pdl = 1; CK(cudaLaunchKernelEx(&c, k_linsbt<N>, T));
    }
    void linsb(const LinSetB &S0, int rows, bool fixed) {
        LinSetB S = S0; S.pdl = 0;
        const dim3 gr(rows / (BT / 32), (S.P + LB - 1) / LB);
        // A 16-position verifier has two complete groups, each using the width-eight kernel.
        const bool groups_of_eight = S.P == LB || (long_period && S.P == 2 * LB);
        if (lin_pdl) {
            if (fixed && S.P == 2) linsb_pdl<2>(S, gr); else if (fixed && S.P == 3) linsb_pdl<3>(S, gr); else if (fixed && S.P == 4) linsb_pdl<4>(S, gr);
            else if (fixed && groups_of_eight) linsb_pdl<8>(S, gr); else if (fixed && S.P == 1) linsb_pdl<1>(S, gr); else linsb_pdl<0>(S, gr);
            return;
        }
        if (fp8_three && fixed && S.P == 3 && S.L.n == 1 && S.L.kind[0] == W_E4M3) {
            k_linsbt<3, true><<<gr, BT, 0, sm>>>(S);
            return;
        }
        if (fixed && S.P == 2) k_linsbt<2><<<gr, BT, 0, sm>>>(S); else if (fixed && S.P == 3) k_linsbt<3><<<gr, BT, 0, sm>>>(S);
        else if (fixed && S.P == 4) k_linsbt<4><<<gr, BT, 0, sm>>>(S); else if (fixed && groups_of_eight) k_linsbt<8><<<gr, BT, 0, sm>>>(S);
        else if (fixed && S.P == 1) k_linsbt<1><<<gr, BT, 0, sm>>>(S); else k_linsbt<0><<<gr, BT, 0, sm>>>(S);
    }
    void mrunb(MulSetB &m) { linsb(m.S, m.S.L.end[m.S.L.n - 1], lin_width); }
    void mulb(const Lin &l, const float *in, float *out, bool round, int P) { MulSetB m(P); maddb(m, l, in, out, round, l.rows); mrunb(m); }
    void read_norm_b(FS f, const float *w, float *out, int P) { k_read<<<dim3(grid(nD), P), BT, 0, sm>>>(st, f, out); k_rms<<<P, BT, 0, sm>>>(out, w, out, nD, eps, bf); }
    void dense_b(Block &B, const float *in, float *out, int P) {
        mulb(B.f1, in, h1, true, P);
        k_relu2<<<grid((size_t)B.f1.rows * P), BT, 0, sm>>>(h1, h1, B.f1.rows * P, bf);
        mulb(B.f2, h1, out, true, P);
    }
    void gdp_b(Block &B, int P) {                            // x -> u
        { MulSetB m(P); maddb(m, B.wq, x, qkv, true, gC); maddb(m, B.wk, x, qkv + gQ, true, gC); maddb(m, B.wv, x, qkv + gQ + gKK, true, gC);
          maddb(m, B.wgate, x, gate, true, gOUT); maddb(m, B.wdecay, x, dec, true, gH); maddb(m, B.wbeta, x, bet, true, gH * gHH); mrunb(m); } tk(T_GDPIN);
        if (snapping && compact_history_snap) k_conv_b<true><<<grid(gC), BT, 0, sm>>>(B.hist, qkv, B.cw, cv, bf, P, B.Hsnap);
        else k_conv_b<<<grid(gC), BT, 0, sm>>>(B.hist, qkv, B.cw, cv, bf, P, snapping ? B.Hsnap : nullptr);
        if (gdp_mega && gdp_rec && P <= gMegaWindow) {
            k_gdp_mega<<<gH, BT, 0, sm>>>(B.S, cv, dec, bet, B.alog, B.dtb, gate, B.onorm, gy, oscale, bf, P, snapping ? B.Ssnap : nullptr);
        } else {
            if (gdp_rec) {
                k_gdp_pre<<<dim3(gH, P), BT, 0, sm>>>(cv, dec, bet, B.alog, B.dtb, gpre);
                if (snapping && compact_state_snap && P > 8) {
                    save_state_tail(B.Psnap, B.Vsnap, gpre, cv, P);
                    k_gdp_rec_checkpoint<<<gH, BT, 0, sm>>>(B.S, gpre, cv, go, oscale, bf, P, B.Ssnap, round_capacity());
                } else k_gdp_rec<<<gH, BT, 0, sm>>>(B.S, gpre, cv, go, oscale, bf, P, snapping ? B.Ssnap : nullptr);
            } else k_gdp_b<<<gH, BT, 0, sm>>>(B.S, cv, dec, bet, B.alog, B.dtb, go, oscale, bf, P);
            k_gdp_gate<<<dim3(gH, P), BT, 0, sm>>>(go, gate, B.onorm, gy, bf);
        } tk(T_GDPST);
        mulb(B.wo, gy, u, true, P);
    }
    // A window whose last row sees more than aTOPK positions (a round of drafts past 2,048): each row by the token's own
    // attention, with its own position, its own indexer's choice and its own mask, in the rows' order, so that the bits
    // are those of the tokens one at a time (s60: the batch below attended every position past aTOPK, and a round of 2 or
    // 4 wrote another text than a token at a time). A layer that shares the indexer's choice reads its row's mask.
    // The window's rows are kept in a graph by the bucket of positions and the width alone, so whether a row's mask counts
    // is decided on the card (k_asoft, k_amix: past aTOPK), and the choice is always launched (k_imask: nothing up to it).
    int *dposr = nullptr; uint8_t *maskr = nullptr; bool rows_mode = false;
    // --mtp-sparse: the drafter's token step past aTOPK attends the aTOPK chosen positions only, listed (as Basalt's sdsa);
    // the drafts' last bits may move (another order of the same sum), the trunk's code is untouched
    bool mtp_sparse = false; int *mcnt = nullptr, *midx = nullptr, *dtop1 = nullptr;
    // --attn-list: the trunk's token past aTOPK reads the chosen keys only (k_ascore_li) and, from a bucket of amix_from on,
    // mixes over the list (k_amix_li); the bits of the masked path. --attn-check runs both and counts the layers that differ.
    bool mix_group = false;
    bool soft_bits = false;
    bool attn_list = true, attn_check = false; int amix_from = 4 * aTOPK, *tcnt = nullptr, *tidx = nullptr, *tcntr = nullptr, *tidxr = nullptr; long long ac_n = 0, ac_bad = 0;
    float *qinr = nullptr, *iqbr = nullptr, *iqsr = nullptr, *iwbr = nullptr, *ilogr = nullptr; int *ihistr = nullptr; ISel *iselr = nullptr; int istr = 0, hstr = 0;
    bool win_rows = false, win_check = false; long long wc_n = 0, wc_bad = 0, wc_r = 0, wc_q = 0, wc_w = 0, wc_l = 0, wc_m = 0, wc_u = 0;   // --win-rows: attention_rows; --win-check: both, compared
    void attention_rows(Block &B, int pos, int P, const std::function<void(int)> &after = nullptr) {   // x -> u
        if (P > round_capacity()) die("attention past %d positions: %d rows in a window, at most %d", aTOPK, P, round_capacity());
        k_posrows<<<1, 32, 0, sm>>>(dpos, dposr, P);
        float *x0 = x, *u0 = u; int *d0 = dpos; uint8_t *m0 = mask; const bool hm = have_mask; rows_mode = true;
        for (int r = 0; r < P; ++r) {
            x = x0 + (size_t)r * nD; u = u0 + (size_t)r * nD; dpos = dposr + r; mask = maskr + (size_t)r * ctx;
            have_mask = pos + r + 1 > aTOPK;                 // what the token's indexer layer before this one left for it
            attention(B, pos + r);
            if (after) after(r);
        }
        x = x0; u = u0; dpos = d0; mask = m0; have_mask = hm; rows_mode = false;
    }
    // A window past aTOPK (by the bucket, as the graphs are kept: abucket >= pos + P): the batch below with the indexer's
    // choice a row at a time, each row's own mask (the bits of attention_rows: the same kernels, a row a grid y). With the
    // host's choice, or --win-rows, attention_rows; --win-check runs both and counts the windows whose output differs.
    void attention_b(Block &B, int pos, int P) {             // x -> u
        if (abucket > aTOPK && (win_rows || !mask_on())) { attention_rows(B, pos, P); return; }
        if (abucket > aTOPK && win_check) {
            cudaStreamCaptureStatus cs; CK(cudaStreamIsCapturing(sm, &cs)); if (cs != cudaStreamCaptureStatusNone) die("--win-check runs without graphs (--no-graphs, --no-mtp-graph)");
            std::vector<float> a((size_t)P * nD), b(a.size()), qb((size_t)P * iH * iD), wb((size_t)P * iH), lb((size_t)P * istr); std::vector<uint8_t> mb((size_t)P * ctx);
            const auto get = [&](void *h, const void *d, size_t n) { CK(cudaMemcpyAsync(h, d, n, cudaMemcpyDeviceToHost, sm)); CK(cudaStreamSynchronize(sm)); };
            attention_bb(B, pos, P); get(a.data(), u, a.size() * 4);
            if (B.index == 1) { get(qb.data(), iqbr, qb.size() * 4); get(wb.data(), iwbr, wb.size() * 4); get(lb.data(), ilogr, lb.size() * 4); }
            if (B.index != 0) get(mb.data(), maskr, mb.size());
            // each row's steps by the token's code against the batch's, where they first part: the query, the weights, the scores, the mask, the output
            attention_rows(B, pos, P, [&](int r) {
                const int n = pos + r + 1; ++wc_r;
                std::vector<float> t((size_t)std::max(std::max(n, iH * iD), nD)); std::vector<uint8_t> tm(n);   // t: the scores, a query, an output row
                if (B.index == 1 && n > aTOPK) {
                    get(t.data(), iqb, iH * iD * 4); if (memcmp(t.data(), &qb[(size_t)r * iH * iD], iH * iD * 4)) ++wc_q;
                    get(t.data(), iwb, iH * 4); if (memcmp(t.data(), &wb[(size_t)r * iH], iH * 4)) ++wc_w;
                    get(t.data(), ilog, (size_t)n * 4); if (memcmp(t.data(), &lb[(size_t)r * istr], (size_t)n * 4)) ++wc_l;
                }
                if (B.index != 0 && n > aTOPK) { get(tm.data(), mask, n); if (memcmp(tm.data(), &mb[(size_t)r * ctx], n)) ++wc_m; }
                get(t.data(), u, nD * 4); if (memcmp(t.data(), &a[(size_t)r * nD], nD * 4)) ++wc_u;
            });
            get(b.data(), u, b.size() * 4);
            ++wc_n; if (memcmp(a.data(), b.data(), a.size() * 4)) ++wc_bad;
            return;
        }
        attention_bb(B, pos, P);
    }
    // No position of the batch has more than aTOPK positions to see, so the indexer chooses nothing: only its key is
    // stored, for the tokens that come later. Past that (sp), the indexer's choice for every row too.
    void attention_bb(Block &B, int pos, int P) {            // x -> u
        const bool sp = abucket > aTOPK; if (sp && P > round_capacity()) die("a window past %d positions: %d rows, at most %d", aTOPK, P, round_capacity());
        const int score_ctx = m5_score_stride(ctx, aTOPK, sp, compact_scores);
        if (compact_scores && !sp && pos + P > score_ctx) die("compact score batch exceeds its stride");
        { MulSetB m(P); maddb(m, B.wq, x, aq, true, aOUT); maddb(m, B.wk, x, ak, true, aHD); maddb(m, B.wv, x, av, true, aHD); mrunb(m); }
        if (kv_quant && fp8_kv) {
            store_kv_fp8(B.K, B.Kpack, ak, P * aHD, aKVG, aHD);
            store_kv_fp8(B.V, B.Vpack, av, P * aHD, aKVG, aHD);
        } else if (B.Kpack.words) {
            store_kv_bf16(B.Kpack, ak, (size_t)P * aHD, aHD);
            store_kv_bf16(B.Vpack, av, (size_t)P * aHD, aHD);
        } else {
            CK(cudaMemcpyAsync(B.K + (size_t)pos * aHD, ak, (size_t)P * aHD * sizeof(float), cudaMemcpyDeviceToDevice, sm));
            CK(cudaMemcpyAsync(B.V + (size_t)pos * aHD, av, (size_t)P * aHD * sizeof(float), cudaMemcpyDeviceToDevice, sm));
        }
        if (B.index == 1) {
            mulb(B.ik, x, ikb, true, P);
            k_lnorm<<<P, BT, 0, sm>>>(ikb, B.ikn_w, B.ikn_b, ikb, iD, ieps, bf);
            if (kv_quant && fp8_idx) store_kv_fp8(B.IK, B.IKpack, ikb, P * iD, iD, iD);
            else if (B.IKpack.words) store_kv_bf16(B.IKpack, ikb, (size_t)P * iD, iD);
            else CK(cudaMemcpyAsync(B.IK + (size_t)pos * iD, ikb, (size_t)P * iD * sizeof(float), cudaMemcpyDeviceToDevice, sm));
            if (sp) {                                        // indexer(): the rows' queries and weights, then each row's scores over its own positions and its choice
                k_lnorm<<<P, BT, 0, sm>>>(x, B.iqn_w, B.iqn_b, qinr, nD, ieps, bf);
                mulb(B.iq, qinr, iqbr, true, P);
                // the weights a row at a time by the token's product: the batched one works in whole groups of BT / 32 rows and
                // has no bound of its own, so the four rows past iw's four wrote into the next position's weights (s62/s63)
                for (int r = 0; r < P; ++r) mul(B.iw, x + (size_t)r * nD, iwbr + (size_t)r * iH, true);
                k_scale<<<1, BT, 0, sm>>>(iwbr, iscale, nullptr, P * iH);
                if (kv_quant && fp8_idx) {
                    k_pow2fp8<<<gridw(P * iH), BT, 0, sm>>>(iqbr, iqbr, iqsr, P * iH * iD, iD, 0, nullptr);
                    k_scale<<<1, BT, 0, sm>>>(iwbr, 1.0f, iqsr, P * iH);
                }
                read_kv<iD>(B.IK, B.IKpack, [&](auto keys) { k_ilog<true><<<dim3(grid((size_t)abucket * iH), P), BT, 0, sm>>>(iqbr, iwbr, keys, dpos, ilogr, istr); });
                for (int d = 0; d < 4; ++d) k_imask<true><<<dim3(grid(abucket, ISEG), P), IMT, 0, sm>>>(ilogr, dpos, d, ihistr, iselr, maskr, istr, hstr, ctx);
            }
        }
        const uint8_t *ms = sp && B.index != 0 ? maskr : nullptr;   // a layer that shares the choice: the rows' masks of the layer before
        read_kv_pair(B, [&](auto keys, auto values) {
            if (sp && attn_list && &B != &mb && B.index != 0) {  // --attn-list: each row's chosen keys only, the bits of the masked rows
                if (B.index == 1) {
                    k_mcount<<<dim3(grid(abucket, ISEG), P), IMT, 0, sm>>>(maskr, dpos, tcntr, ctx, grid(ctx, ISEG));
                    k_mlist<<<dim3(grid(abucket, ISEG), P), IMT, 0, sm>>>(maskr, dpos, tcntr, tidxr, ctx, grid(ctx, ISEG));
                }
                k_ascore_li<<<dim3(grid(aTOPK, BT / 32), P), BT, 0, sm>>>(aq, keys, tidxr, ascale, scores, ctx);
                if (soft_bits && ctx <= 5*32*BT) k_softbits<5><<<dim3(aQH, P), BT, 0, sm>>>(tidxr, scores, ctx);
                else k_asoft<true><<<dim3(aQH, P), BT, 0, sm>>>(ms, dpos, scores, ctx, ctx);
#if M5_HD == 256 && M5_TOPK == 2048
                if (abucket >= amix_from && mix_group) k_amix_group<<<dim3(aQH, P), aHD * aMT, 0, sm>>>(values, tidxr, scores, ctx, ao, bf);
                else
#endif
                if (abucket >= amix_from) k_amix_li<<<dim3(aQH, P), aHD * aMT, 0, sm>>>(values, tidxr, scores, ctx, ao, bf);
                else k_amix<true><<<dim3(aQH, P), aHD * aMT, 0, sm>>>(values, ms, dpos, scores, ctx, ao, bf, ctx);
                mulb(B.wo, ao, u, true, P);
                return;
            }
            k_ascore<<<dim3(grid(abucket, BT / 32), P), BT, 0, sm>>>(aq, keys, dpos, ascale, scores, score_ctx);
            if (sp) {
                k_asoft<true><<<dim3(aQH, P), BT, 0, sm>>>(ms, dpos, scores, ctx, ctx);
                k_amix<true><<<dim3(aQH, P), aHD * aMT, 0, sm>>>(values, ms, dpos, scores, ctx, ao, bf, ctx);
            } else {
                k_asoft<<<dim3(aQH, P), BT, 0, sm>>>(nullptr, dpos, scores, score_ctx);
                k_amix<<<dim3(aQH, P), aHD * aMT, 0, sm>>>(values, nullptr, dpos, scores, score_ctx, ao, bf);
            }
            mulb(B.wo, ao, u, true, P);
        });
    }
    void experts_b(Block &B, int P) {
        if (card_layer(true)) { experts_card(B, P); return; }
        tk(T_REST);
        if (gopen()) {
            read_norm_b(B.rd_f, B.norm_f, y, P);
            { MulSetB m(P); maddb(m, B.gate, shc, drl, false, mE); maddb(m, B.down, shc, z, true, mEL); mrunb(m); }
            k_flag<<<1, 32, 0, sm>>>(dcount, dflag);
            if (act_quant) k_mxfp8<<<grid((size_t)P * mEL), BT, 0, sm>>>(z, zq, P * mEL); else CK(cudaMemcpyAsync(zq, z, (size_t)P * mEL * sizeof(float), cudaMemcpyDeviceToDevice, sm));
            tk(T_ROUTE); dense_b(B, y, shared, P); tk(T_SHARED);
        }
        gclose();
        { const uint32_t want = ++hcount; long long spins = 0;
          while (*hflag != want) if (++spins > 2000000000LL) { CK(cudaStreamSynchronize(sm)); if (*hflag != want) die("the card did not report a router's logits"); } }
        tk(T_ROUTE);
        ++eclock;                                            // one tick for the batch: none of its experts gives its place to another of them
        const long long miss0 = emiss;
        // each position's choice, as experts_ffn makes it; the choices on several threads when the batch is wide (they
        // depend on nothing but the position's own logits), the places after them, in the positions' order
        struct Pick { int ix[mEK]; float wt[mEK]; };
        static std::vector<Pick> picks; picks.resize(P);
        auto pick = [&](int p) {
            float lg[mE], score[mE], key[mE]; int ix[mE];
            memcpy(lg, hrl + (size_t)p * mE, sizeof lg);
            for (int e = 0; e < mE; ++e) { score[e] = sigm(lg[e]); key[e] = B.bias ? score[e] + B.bias[e] : score[e]; ix[e] = e; }
            std::partial_sort(ix, ix + mEK, ix + mE, [&](int a, int b) { return key[a] > key[b] || (key[a] == key[b] && a < b); });
            if (eforce_n) force(B.layer, n_seen + p, ix);
            double sum = 0; for (int k = 0; k < mEK; ++k) sum += (double)score[ix[k]];
            float wt[mEK]; for (int k = 0; k < mEK; ++k) { wt[k] = score[ix[k]] / (float)sum; wt[k] = wt[k] * (float)M5_ESCALE; }
            int order[mEK]; for (int k = 0; k < mEK; ++k) order[k] = k;
            std::sort(order, order + mEK, [&](int a, int b) { return ix[a] < ix[b]; });
            for (int k = 0; k < mEK; ++k) { picks[p].ix[k] = ix[order[k]]; picks[p].wt[k] = wt[order[k]]; }
        };
        const int nt = P >= 64 && !eforce_n ? 8 : 1;
        if (nt == 1) for (int p = 0; p < P; ++p) pick(p);
        else { std::vector<std::thread> th; for (int t = 0; t < nt; ++t) th.emplace_back([&, t] { for (int p = t; p < P; p += nt) pick(p); }); for (auto &x : th) x.join(); }
        for (int p = 0; p < P; ++p) {
            EP ep;
            for (int k = 0; k < mEK; ++k) { ++euse[B.layer][picks[p].ix[k]]; ep.p[k] = expert_place(B.layer, picks[p].ix[k]); ep.w[k] = picks[p].wt[k]; }
            hep[p] = ep;
        }
        tok_miss += emiss != miss0; tk(T_BRING);
        if (gopen()) {
            k_table<<<P, 32, 0, sm>>>(dhep, dep);
            exps(dep, P); tk(T_EXPERT); tk(T_EXPERT2);
            k_rms<<<P, BT, 0, sm>>>(r, B.rnorm, rn, mEL, eps, bf);
            mulb(B.up, rn, routed, true, P);
            k_add<<<grid((size_t)P * nD), BT, 0, sm>>>(routed, shared, u2, P * nD);
            k_write<<<dim3(grid(nD), P), BT, 0, sm>>>(st, u2, B.wr_f, B.ret_f, bf); tk(T_ROUTE);
        }
    }
    // Keep power-of-two widths by default. A short prompt can optionally
    // finish in one 65..127 row batch. These widths bypass graph capture.
    // The same schedule must be used for checking saved prefix boundaries.
    // A separate ceiling for visual prefill. Zero inherits the text policy.
    int visual_bmax = 0;
    bool visual_tail = false;
    bool short_tail = false;
    bool exact_tail = false;
    bool one_pass = false;  // Opt-in CLI policy. For a fresh text prefix only.
    int batch_width_at(size_t left, int pos) const {
        if (!batch || !dumps.light() || (timing && !btime) || htime || !ecap) return 0;
        const int limit = visual && visual_bmax ? visual_bmax : bmax;
        // Exact widths >=64 already bypass graph capture in step_batch.
        if (one_pass && pos == 0 && !visual && left >= 64 && left <= 384 &&
            left <= (size_t)limit && (int)left >= bsmall && etot >= 2 * mE &&
            (int)left <= aTOPK && (int)left <= ctx) return (int)left;
        if (prefix_rows && !visual && pos % prefix_rows == 0 && left >= (size_t)prefix_rows &&
            etot >= 2 * mE && pos + prefix_rows <= std::min(ctx, aTOPK)) return prefix_rows;
        // Only fresh CLI reads with full 512-token chunks before this tail.
        if (exact_tail && !visual && limit == 512 && pos % 512 == 0 &&
            left >= 64 && left < 512 && (int)left >= bsmall && etot >= 2 * mE &&
            pos + (int)left <= std::min(1280, std::min(aTOPK, ctx))) return (int)left;
        // Consume a visual suffix in one expert pass instead of 32 + smaller
        // launches. Keep the same rule for prefix compatibility checks.
        if (visual && visual_tail && left > 32 && left < 64 && left <= (size_t)limit &&
            (int)left >= bsmall && etot >= 2 * mE && pos + (int)left <= aTOPK &&
            pos + (int)left <= ctx) return (int)left;
        if (short_tail && limit == 128 && left > 64 && left < 128 && (int)left >= bsmall &&
            etot >= 2 * mE && pos + (int)left <= aTOPK && pos + (int)left <= ctx) return (int)left;
        for (int P = bB; P >= 2 && P >= bsmall; P /= 2) if (P <= limit)
            if (left >= (size_t)P && etot >= std::min(2 * P * mEK, 2 * mE) && pos + P <= aTOPK && pos + P <= ctx) return P;   // room for a batch's experts beside each other; the indexer chooses nothing
        return 0;
    }
    int batch_width(size_t left) const { return batch_width_at(left, n_seen); }
    // P tokens at once. logits: of every position (one head launch a position, in their order), or of the last when want.
    // A two-client decode step shares the expert and dense layers. Recurrence
    // and attention operate on separate states, never on a causal two-token prefix.
    struct PairRows { Block *blocks[2]; int pos[2]; };
    const void *visual = nullptr;
    const float *(*visual_row)(const void *, int) = nullptr;
    void step_batch(const int *ids, int P, bool all_logits, bool want, PairRows *pair = nullptr) {
        if (pair) {
            if (P != 2 || ctx > aTOPK || snapping) die("invalid paired batch");
            CK(cudaMemcpyAsync(dposr, pair->pos, sizeof pair->pos, cudaMemcpyHostToDevice, sm));
        }
        const int pos = n_seen; if (timing && pos == 0) tlast = std::chrono::steady_clock::now();
        for (int p = 0; p < P; ++p) {
            if (ids[p] < 0 || ids[p] >= nV) die("token id %d is outside the vocabulary of %d", ids[p], nV);
            if (visual) if (const float *v = visual_row(visual, pos+p)) {
                memcpy(hemb + (size_t)p*nD, v, nD*sizeof(float)); continue;
            }
            for (int i = 0; i < nD; ++i) hemb[(size_t)p * nD + i] = bitsf((uint32_t)emb[(size_t)ids[p] * nD + i] << 16);
        }
        k_embed_b<<<grid((size_t)P * nD), BT, 0, sm>>>(demb, st, dpos, pos, P);
        have_mask = false;
        guse = graphs && kv_quant && fp8_kv && fp8_idx && !timing && P < 64; gseg = 0; gstate = 0;   // a copy into the stores has the position in its address: not for a graph. A wide piece has few launches a position and a graph of its own to capture for every width and bucket: measured slower with graphs (204 against 313 tok/s at 512)
        // Avoid capturing a new graph for each non-power-of-two visual tail.
        if (visual && visual_tail && (P & (P-1))) guse = false;
        while (abucket < pos + P) abucket *= 2;
        if (abucket > aTOPK && (!mask_on() || win_check)) guse = false;     // attention_rows with the host's sort waits for the card
        places_side(card_layer(true));
        // Keep captured lane pointers separate from ordinary prompt graphs.
        gset((abucket * 2 + 1) * 1024 + P + (snapping ? bB + 1 : 0) + (pair ? 512 : 0)); tok_miss = 0;
        for (Block &B : blocks) {
            if (gopen()) {
                read_norm_b(B.rd_a, B.norm_a, x, P);
                if (B.ffn == 2) read_norm_b(B.rd_s, B.norm_s, shc, P);
                if (side_layer_b(B, P)) experts_fork_b(B, P);
                tk(T_REST);
                if (pair) {
                    const size_t index = &B - blocks.data();
                    float *x0 = x, *u0 = u; int *d0 = dpos;
                    for (int lane = 0; lane < 2; ++lane) {
                        x = x0 + lane * nD; u = u0 + lane * nD; dpos = dposr + lane;
                        Block &local = pair->blocks[lane][index];
                        if (B.gdp) gdp(local); else attention(local, pair->pos[lane]);
                    }
                    x = x0; u = u0; dpos = d0;
                } else if (B.gdp) gdp_b(B, P); else attention_b(B, pos, P);
                tk(B.gdp ? T_GDP : T_ATTN);
                k_write<<<dim3(grid(nD), P), BT, 0, sm>>>(st, u, B.wr_a, B.ret_a, bf);
            }
            if (B.ffn == 2) { if (side_layer_b(B, P)) experts_join_b(B, P); else experts_b(B, P); }
            else if (B.ffn == 1 && gopen()) { read_norm_b(B.rd_f, B.norm_f, y, P); tk(T_REST); dense_b(B, y, u2, P); tk(T_DENSE); k_write<<<dim3(grid(nD), P), BT, 0, sm>>>(st, u2, B.wr_f, B.ret_f, bf); }
        }
        gclose();
        n_seen += P; nbatched += P;
        read_norm_b(rd_out, norm_out, hf, P);
        for (int p = 0; p < P; ++p) {
            dumps.dev("final_normed", hf + (size_t)p * nD, {(size_t)nD});
            if (all_logits || (want && p == P - 1)) { headmul(hf + (size_t)p * nD); CK(cudaStreamSynchronize(sm)); dumps.host("logits", hlogits, nV); }
        }
        CK(cudaDeviceSynchronize()); tk(T_REST);
        hmiss[std::min(tok_miss, 63)] += P;
    }

    // One token. Everything a later token needs stays on the card: the streams are rebuilt, the GDP states, the
    // convolution histories and the keys and values persist. want: also the logits, to the host.
    double wt[5] = {0, 0, 0, 0, 0};                          // the last step on the host's clock: its start, the embedding sent, all launched, the head's wait over, the end
    void step(int id, bool want) {
        wt[0] = now_s();
        if (id < 0 || id >= nV) die("token id %d is outside the vocabulary of %d", id, nV);
        if (n_seen >= ctx) die("the context of %d tokens is full", ctx);
        const int pos = n_seen; char name[64]; if (timing && pos == 0) tlast = std::chrono::steady_clock::now();
        wflush();
        const float *vision = visual ? visual_row(visual, pos) : nullptr;
        if (vision) memcpy(hemb, vision, nD*sizeof(float));
        else for (int i = 0; i < nD; ++i) hemb[i] = bitsf((uint32_t)emb[(size_t)id * nD + i] << 16);
        k_embed<<<grid(nD), BT, 0, sm>>>(demb, st, dpos, pos);
        dumps.host("emb", hemb, nD); wt[1] = now_s();
        have_mask = false;
        guse = graphs && dumps.light() && !timing; gseg = 0; gstate = 0;
        while (abucket < pos + 1) abucket *= 2;
        agraph = guse && kv_quant && fp8_kv && fp8_idx && (pos + 1 <= aTOPK || mask_on());
        places_side(card_layer(false));
        gset((abucket * 2 + agraph) * 1024); tok_miss = 0; const double hs = htime ? now_s() : 0;
        for (Block &B : blocks) {
            const char *kind = B.gdp ? "gdp" : "attn", *fk = B.ffn == 2 ? "moe" : "ffn";
            if (!B.gdp && !agraph) gclose();                 // a sparse attention block that needs the host: launched as it is
            if ((!B.gdp && !agraph) || gopen()) {
                // both reads at the head of a block see the streams before the mixer writes
                if (B.ffn == 2) read_norm2(B.rd_a, B.norm_a, x, B.rd_s, B.norm_s, shc); else read_norm(B.rd_a, B.norm_a, x);
                if (side_layer(B)) experts_fork(B);
                tk(T_REST); if (B.gdp) gdp(B); else attention(B, pos); tk(B.gdp ? T_GDP : T_ATTN);
                write(u, B.wr_a, B.ret_a);
            }
            snprintf(name, sizeof name, "sub%02d_%s_in", B.m, kind); dumps.dev(name, x, {(size_t)nD});
            snprintf(name, sizeof name, "sub%02d_%s_out", B.m, kind); dumps.dev(name, u, {(size_t)nD});
            snprintf(name, sizeof name, "sub%02d_%s_streams", B.m, kind); dumps.dev(name, st, {(size_t)nS, (size_t)nD});
            if (B.ffn) {
                if (B.ffn == 2) { if (side_layer(B)) experts_join(B); else experts_ffn(B); }
                else if (gopen()) { read_norm(B.rd_f, B.norm_f, y); tk(T_REST); dense(B, y, u2); tk(T_DENSE); write(u2, B.wr_f, B.ret_f); }
                snprintf(name, sizeof name, "sub%02d_%s_in", B.f, fk); dumps.dev(name, y, {(size_t)nD});
                snprintf(name, sizeof name, "sub%02d_%s_out", B.f, fk); dumps.dev(name, u2, {(size_t)nD});
                snprintf(name, sizeof name, "sub%02d_%s_streams", B.f, fk); dumps.dev(name, st, {(size_t)nS, (size_t)nD});
            }
        }
        gclose();
        ++n_seen;
        read_norm(rd_out, norm_out, hf); wflush();           // the read took the last write with it; a token leaves none
        dumps.dev("final_normed", hf, {(size_t)nD}); wt[2] = wt[3] = now_s();
        if (want) {                                          // the head: BF16 weights, float32 result
            tk(T_REST); logits_host = !pick_on(); if (logits_host) headmul(hf); else head_pick(hf);
            wt[2] = now_s(); CK(cudaStreamSynchronize(sm)); wt[3] = now_s();                   // the product wrote them into the host's memory
            dumps.host("logits", hlogits, nV); tk(T_HEAD);
        }
        CK(cudaDeviceSynchronize()); tk(T_REST);
        ++hmiss[std::min(tok_miss, 63)]; if (htime) hsum[3] += now_s() - hs;
        wt[4] = now_s();
    }
    // --bench: each kind of kernel of a token 200 times in one graph, on the weights and the state as they are after the
    // prompt: microseconds a launch, how many a token makes, and their product. The state is spoilt: the run ends here.
    template <class F> void bench1(const char *what, int per_token, double &total, F f) {
        const int R = 200; cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(sm, cudaStreamCaptureModeGlobal)); for (int i = 0; i < R; ++i) f(); CK(cudaStreamEndCapture(sm, &g));
        CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphLaunch(ge, sm)); CK(cudaStreamSynchronize(sm));
        double best = 1e9;
        for (int rep = 0; rep < 3; ++rep) { const double t0 = now_s(); CK(cudaGraphLaunch(ge, sm)); CK(cudaStreamSynchronize(sm)); best = std::min(best, now_s() - t0); }
        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
        const double us = 1e6 * best / R; total += us * per_token / 1e3;
        fprintf(stderr, "m5: bench %-34s %8.1f us  x %4d = %6.2f ms a token\n", what, us, per_token, us * per_token / 1e3);
    }
    // --bench-window: the batched products of a round (k_linsbt) as a round launches them, every block in turn, at 1, 2, 3
    // and 4 positions, against the time their bytes take at the memory's ceiling (1.70 TB/s, measured by itself). By
    // kind of matrix: GDP (six and wo), attention (four), shared expert (two), router, down and up, dense ffn (two).
    static double lin_bytes(const Lin &l) {
        const double r = (double)l.rows * l.cols;
        return l.kind == W_BF16 ? 2 * r : l.kind == W_I8 ? r * (1 + 4.0 / 32) : l.kind == W_E4M3 ? r * (1 + 1.0 / 32) : r * (0.5 + 1.0 / 32);
    }
    // --bench-fetch: k_fetchl bringing n experts of the locked host copy to the card (as a miss does), against one
    // cudaMemcpyAsync of the same bytes: the bus's speed as the round sees it
    void bench_fetch() {
        if (!lock_experts || elock.empty()) die("--bench-fetch: needs --lock-experts");
        int li = 0; while (li < (int)elock.size() && !elock[li]) ++li; if (li == (int)elock.size()) die("--bench-fetch: no locked layer");
        const int most = 32; uint8_t *dst = card<uint8_t>((size_t)most * eBYTES); const uint8_t *hs[most]; uint8_t *hd[most];
        for (int j = 0; j < most; ++j) { hs[j] = elock[li] + (size_t)(j * 7 % mE) * eBYTES; hd[j] = dst + (size_t)j * eBYTES; }
        CK(cudaMemcpy((void *)dfsrc, hs, sizeof hs, cudaMemcpyHostToDevice)); CK(cudaMemcpy((void *)dfdst, hd, sizeof hd, cudaMemcpyHostToDevice));
        cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
        for (int n : {1, 3, 10, 30}) {
            CK(cudaMemcpy((void *)dfn, &n, sizeof n, cudaMemcpyHostToDevice)); float tk = 0, tc = 0, ms = 0;
            for (int r = 0; r < 12; ++r) {
                CK(cudaEventRecord(a, sm)); k_fetchl<<<128, BT, 0, sm>>>(dfsrc, dfdst, dfn); CK(cudaEventRecord(b, sm)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&ms, a, b)); if (r >= 2) tk += ms;
                CK(cudaEventRecord(a, sm)); for (int j = 0; j < n; ++j) CK(cudaMemcpyAsync(hd[j], hs[j], eBYTES, cudaMemcpyHostToDevice, sm)); CK(cudaEventRecord(b, sm)); CK(cudaEventSynchronize(b)); CK(cudaEventElapsedTime(&ms, a, b)); if (r >= 2) tc += ms;
            }
            tk /= 10; tc /= 10;
            fprintf(stderr, "m5: fetch %2d experts (%.1f MB): k_fetchl %.3f ms = %.1f GB/s; cudaMemcpyAsync %.3f ms = %.1f GB/s\n", n, n * eBYTES / 1e6, tk, n * eBYTES / tk / 1e6, tc, n * eBYTES / tc / 1e6);
        }
        int z = 0; CK(cudaMemcpy((void *)dfn, &z, sizeof z, cudaMemcpyHostToDevice));
    }
    void bench_window() {
        size_t big = 0; for (Block &B : blocks) for (const Lin *l : {&B.ik, &B.wq, &B.wk, &B.wv, &B.wgate, &B.wdecay, &B.wbeta, &B.wo, &B.f1, &B.f2, &B.gate, &B.down, &B.up}) if (l->w) big = std::max(big, (size_t)std::max(l->rows, l->cols));
        float *bi = card<float>(big * bVR), *bo = card<float>(6 * big * bVR); CK(cudaMemset(bi, 0, big * bVR * 4));
        const char *kname[5] = {"gdp, seven", "attention, five", "shared expert, two", "router, down, up", "dense ffn, two"};
        // the launches as a batch makes them (step_batch): products of one launch in a group
        using Grp = std::vector<std::vector<const Lin *>>;
        const auto mats = [&](Block &B, int k, Grp &v) {
            v.clear();
            if (k == 0 && B.gdp) v = {{&B.wq, &B.wk, &B.wv, &B.wgate, &B.wdecay, &B.wbeta}, {&B.wo}};
            if (k == 1 && !B.gdp) v = {{&B.wq, &B.wk, &B.wv}, {&B.ik}, {&B.wo}};
            if (k == 2 && B.ffn == 2) v = {{&B.f1}, {&B.f2}};
            if (k == 3 && B.ffn == 2) v = {{&B.gate, &B.down}, {&B.up}};
            if (k == 4 && B.ffn == 1) v = {{&B.f1}, {&B.f2}};
        };
        const auto launch = [&](const std::vector<const Lin *> &g, int P) {
            // Up to six products run concurrently. Give each its own output rows.
            MulSetB m(P);
            for (const Lin *l : g) if (l->w) maddb(m, *l, bi, bo + m.S.L.n * big * bVR, true, (int)big);
            if (m.S.L.n) mrunb(m);
        };
        const auto report = [](const double *times, double floor_us) {
            fprintf(stderr, "; at");
            for (int i = 1; i <= bVR; ++i) fprintf(stderr, "%s%d", i == 1 ? " " : ", ", i);
            fprintf(stderr, " positions");
            for (int i = 0; i < bVR; ++i) fprintf(stderr, " %7.1f", times[i]);
            fprintf(stderr, " us =");
            for (int i = 0; i < bVR; ++i) fprintf(stderr, " %.2f", times[i] / floor_us);
            fprintf(stderr, " of the floor\n");
        };
        double all[bVR] = {}, allb = 0;
        for (int k = 0; k < 5; ++k) for (Block &B : blocks) { Grp v; mats(B, k, v); if (v.empty()) continue;
            fprintf(stderr, "m5: window %-20s the launches of a block, rows (thread blocks of %d threads, 8 rows each):", kname[k], BT);
            for (const auto &g : v) { int r = 0; for (const Lin *l : g) if (l->w) r += (l->rows + BT / 32 - 1) / (BT / 32) * (BT / 32); fprintf(stderr, " %d (%d)", r, r / (BT / 32)); }
            fprintf(stderr, "\n"); break; }
        for (int k = 0; k < 5; ++k) {
            double bytes = 0; int n = 0, nl = 0; Grp v;
            for (Block &B : blocks) { mats(B, k, v); for (const auto &g : v) { int c = 0; for (const Lin *l : g) if (l->w) { bytes += lin_bytes(*l); ++n; ++c; } nl += c > 0; } }
            if (!n) continue;
            double t[bVR];
            for (int P = 1; P <= bVR; ++P) {
                char nm[96]; snprintf(nm, sizeof nm, "window: %s, %d positions", kname[k], P); double tt = 0;
                bench1(nm, 1, tt, [&] { for (Block &B : blocks) { mats(B, k, v); for (const auto &g : v) launch(g, P); } });
                t[P - 1] = tt * 1e3; all[P - 1] += t[P - 1];
            }
            allb += bytes; const double fl = bytes / 1.70e12 * 1e6;
            fprintf(stderr, "m5: window %-20s %4d products in %3d launches, %7.1f MB, floor %7.1f us", kname[k], n, nl, bytes / 1e6, fl);
            report(t, fl);
        }
        const double fl = allb / 1.70e12 * 1e6;
        fprintf(stderr, "m5: window, all its products: %.1f MB, floor %.1f us", allb / 1e6, fl);
        report(all, fl);
    }
    // --bench-lin: the batched product by itself at 1, 2, 4 and 8 positions. The same kernel on rows that stay in the card's
    // cache (the same few MB every launch), on one whole matrix, and on the matrices of all GDP blocks in turn, which no
    // cache holds. If a position costs as much from the cache as from the memory, the memory is not what it waits for.
    void bench_lin() {
        std::vector<Block *> gs; for (Block &B : blocks) if (B.gdp) gs.push_back(&B);
        const Lin &q = gs[0]->wq; const char *kn = q.kind == W_I8 ? "8 bits" : q.kind == W_BF16 ? "BF16" : q.kind == W_E4M3 ? "E4M3" : "FP4"; const double wb = q.kind == W_BF16 ? 2.0 : q.kind == W_I8 || q.kind == W_E4M3 ? 1.125 : 0.53;
        fprintf(stderr, "m5: product: wq of a GDP block, %d x %d, %s\n", q.rows, q.cols, kn);
        for (int c = 0; c < 4; ++c) {
            const int rows = c == 0 ? std::min(256, q.rows) : c == 1 ? std::min(2048, q.rows) : q.rows; const size_t nb = c == 3 ? gs.size() : 1; const double mac = (double)rows * q.cols * nb; double at[4], af[4];
            for (int i = 0; i < 4; ++i) {
                const int P = 1 << i; char nm[64]; snprintf(nm, sizeof nm, "product, %d rows x %zu, %d positions", rows, nb, P); double t = 0;
                const auto set = [&](size_t b, float *out) { const Lin &l = gs[b]->wq; LinSetB S = {}; S.P = P; S.L.n = 1; S.L.w[0] = l.w; S.L.sc[0] = l.sc; S.L.x[0] = x; S.L.y[0] = out; S.L.kind[0] = l.kind; S.L.cols[0] = l.cols; S.L.bf[0] = bf; S.L.end[0] = rows; S.xs[0] = l.cols; S.ys[0] = gC; return S; };
                bench1(nm, 1, t, [&] { for (size_t b = 0; b < nb; ++b) linsb(set(b, qkv), rows, false); });
                at[i] = t * 1e3; t = 0; snprintf(nm, sizeof nm, "fixed width, %d rows x %zu, %d positions", rows, nb, P);
                bench1(nm, 1, t, [&] { for (size_t b = 0; b < nb; ++b) linsb(set(b, qkv), rows, true); });
                af[i] = t * 1e3;
            }
            fprintf(stderr, "m5: product of %d rows x %zu blocks (%.1f MB): %.1f, %.1f, %.1f, %.1f us at 1, 2, 4, 8 positions; a position more %.2f us = %.2f T multiplications/s\n", rows, nb, mac * wb / 1e6, at[0], at[1], at[2], at[3],
                (at[2] - at[0]) / 3, mac / ((at[2] - at[0]) / 3) / 1e6);
            fprintf(stderr, "m5: product of %d rows x %zu blocks, the kernel of fixed width: %.1f, %.1f, %.1f, %.1f us at 1, 2, 4, 8 positions\n", rows, nb, af[0], af[1], af[2], af[3]);
        }
        // the bits: every position of 1 to 4 and 8, every row of every GDP block's wq, the fixed width against the counted one
        for (int P : {1, 2, 3, 4, 8}) {
            long long off = 0, all = 0; std::vector<float> a((size_t)P * gC), b((size_t)P * gC);
            for (size_t g = 0; g < gs.size(); ++g) {
                const Lin &l = gs[g]->wq; LinSetB S = {}; S.P = P; S.L.n = 1; S.L.w[0] = l.w; S.L.sc[0] = l.sc; S.L.x[0] = x; S.L.kind[0] = l.kind; S.L.cols[0] = l.cols; S.L.bf[0] = bf; S.L.end[0] = l.rows; S.xs[0] = l.cols; S.ys[0] = gC;
                S.L.y[0] = qkv; linsb(S, l.rows, false); S.L.y[0] = cv; linsb(S, l.rows, true); CK(cudaStreamSynchronize(sm));
                CK(cudaMemcpy(a.data(), qkv, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), cv, b.size() * 4, cudaMemcpyDeviceToHost));
                for (int p = 0; p < P; ++p) for (int r = 0; r < l.rows; ++r) { ++all; off += memcmp(&a[(size_t)p * gC + r], &b[(size_t)p * gC + r], 4) != 0; }
            }
            fprintf(stderr, "m5: product bits, %d positions: %lld of %lld results differ between the two kernels\n", P, off, all);
        }
    }
    // --bench-choice: the indexer's choice by itself at several depths, on made scores with many equal ones, against the host's stable sort.
    void bench_choice() {
        const int keep = n_seen; const int deep[3] = {4096, 16384, 65536}; int *hp; CK(cudaMallocHost((void **)&hp, sizeof(int)));
        float *l0 = ilog; uint8_t *m0 = mask; int *h0 = ihist, *p0 = dpos;
        ilog = card<float>(65536 + 4); mask = card<uint8_t>(65536); ihist = card<int>((size_t)grid(65536, ISEG) * 3 * IBIN); dpos = card<int>(1);
        for (int c = 0; c < 9; ++c) {
            const int n = deep[c / 3] - (c % 3 == 1 ? 1000 : 0); std::vector<float> l(n); uint32_t r = 12345u + c;   // c % 3: spread scores; spread, a part of a stretch; few values, many equal
            for (float &f : l) { r = r * 1664525u + 1013904223u; const int v = (int)(r >> 8) - (1 << 23); f = c % 3 == 2 ? (float)(v >> 19) : (float)v * 1e-5f; if (c % 3 == 2 && (r >> 8 & 63) == 0) f = -0.0f; }
            CK(cudaMemcpy(ilog, l.data(), n * sizeof(float), cudaMemcpyHostToDevice)); *hp = n - 1; CK(cudaMemcpy(dpos, hp, sizeof(int), cudaMemcpyHostToDevice));
            std::vector<int> ix(n); for (int i = 0; i < n; ++i) ix[i] = i;
            std::stable_sort(ix.begin(), ix.end(), [&](int a, int b) { return l[a] > l[b]; });
            std::vector<uint8_t> want(n, 0), got(n); for (int i = 0; i < aTOPK; ++i) want[ix[i]] = 1;
            choose(deep[c / 3]); CK(cudaStreamSynchronize(sm)); CK(cudaMemcpy(got.data(), mask, n, cudaMemcpyDeviceToHost));
            int off = 0; for (int i = 0; i < n; ++i) off += want[i] != got[i];
            double t = 0; char nm[64]; snprintf(nm, sizeof nm, "choice of %d, %s", n, c % 3 == 2 ? "many equal" : "spread"); bench1(nm, 8, t, [&] { choose(deep[c / 3]); });
            fprintf(stderr, "m5: choice %d of %d: %d positions differ from the host's sort, %.1f us\n", aTOPK, n, off, t * 1e3 / 8);
        }
        ilog = l0; mask = m0; ihist = h0; dpos = p0; n_seen = keep;
    }
    void bench() {
        Block *G = nullptr, *A = nullptr, *M = nullptr, *D = nullptr; int nG = 0, nA = 0, nM = 0, nD1 = 0;
        for (Block &B : blocks) { if (B.gdp) { ++nG; if (!G) G = &B; } else { ++nA; if (!A) A = &B; } if (B.ffn == 2) { ++nM; if (!M) M = &B; } if (B.ffn == 1) { ++nD1; if (!D) D = &B; } }
        double tot = 0; const int nB = nG + nA, n = n_seen;
        fprintf(stderr, "m5: bench after %d tokens: %d GDP mixers, %d attention blocks, %d expert layers, %d dense\n", n, nG, nA, nM, nD1);
        bench1("read and norm", nB + 2 * nM + nD1 + 1, tot, [&] { read_norm(G->rd_a, G->norm_a, x); });
        double tsmall = 0;                                   // the small kernels the trace of a written token pointed at, each by itself; the counts are the trace's
        bench1("small: a norm (k_rms)", 129, tsmall, [&] { k_rms<<<1, BT, 0, sm>>>(x, G->norm_a, x, nD, eps, bf); });
        if (M) {                                             // the card's own choosing and placing (--card-experts), each by itself
            bench1("small: the card's choice (k_pick)", nM, tsmall, [&] { k_pick<<<1, mE, 0, sm>>>(drc, M->dbias, dpix, dpw, 1); });
            {   // where k_pick's time goes (time only): the sigmoid in float, no rounds, both
                const char *pn[4] = {"", "small: k_pick, sigmoid in float", "small: k_pick, no rounds", "small: k_pick, neither"}; double tp = 0;
                for (int pr = 1; pr < 4; ++pr) { CK(cudaMemcpyToSymbol(g_pick_probe, &pr, sizeof pr)); bench1(pn[pr], nM, tp, [&] { k_pick<<<1, mE, 0, sm>>>(drc, M->dbias, dpix, dpw, 1); }); }
                const int zero = 0; CK(cudaMemcpyToSymbol(g_pick_probe, &zero, sizeof zero));
            }
            {   // the warp's choice against the block's on many rows of logits, spread and with many equal, both orders; then its time
                const int NR = 4096; std::vector<float> h((size_t)NR * mE); uint32_t q = 777u;
                for (int i = 0; i < NR * mE; ++i) { q = q * 1664525u + 1013904223u; const int v = (int)(q >> 8) - (1 << 23); h[i] = (i / mE) % 2 ? (float)(v >> 20) * 0.25f : (float)v * 1e-6f; }
                float *lg = card<float>((size_t)NR * mE); int *ia = card<int>((size_t)NR * mEK), *ib = card<int>((size_t)NR * mEK); float *wa = card<float>((size_t)NR * 2 * mEK), *wb = card<float>((size_t)NR * 2 * mEK);
                CK(cudaMemcpy(lg, h.data(), h.size() * 4, cudaMemcpyHostToDevice));
                for (int kind = 0; kind < 2; ++kind) { long long off = 0;
                for (int so = 0; so < 2; ++so) {
                    CK(cudaMemset(wa, 0, (size_t)NR * 2 * mEK * 4)); CK(cudaMemset(wb, 0, (size_t)NR * 2 * mEK * 4));
                    k_pick_old<<<NR, mE, 0, sm>>>(lg, M->dbias, ia, wa, so);
                    if (kind) k_pick_two<<<NR, mE, 0, sm>>>(lg, M->dbias, ib, wb, so); else k_pick_warp<<<NR, 32, 0, sm>>>(lg, M->dbias, ib, wb, so);
                    CK(cudaGetLastError()); CK(cudaStreamSynchronize(sm));
                    std::vector<int> a((size_t)NR * mEK), b(a.size()); std::vector<uint32_t> c((size_t)NR * 2 * mEK), d(c.size());
                    CK(cudaMemcpy(a.data(), ia, a.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(b.data(), ib, b.size() * 4, cudaMemcpyDeviceToHost));
                    CK(cudaMemcpy(c.data(), wa, c.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(d.data(), wb, d.size() * 4, cudaMemcpyDeviceToHost));
                    for (size_t i = 0; i < a.size(); ++i) off += a[i] != b[i]; if (so) for (size_t i = 0; i < (size_t)NR * mEK; ++i) off += c[i] != d[i];   // unsorted, a row's scores run into the next row's weights: the choice only
                }
                fprintf(stderr, "m5: %s against the block's on %d rows (half with many equal keys), both orders: %lld values differ\n", kind ? "--pick-two's choice" : "the warp's choice", NR, off);
                }
                bench1("small: --pick-two's choice (k_pick_two)", nM, tsmall, [&] { k_pick_two<<<1, mE, 0, sm>>>(drc, M->dbias, dpix, dpw, 1); });
                bench1("small: the warp's choice (pick_warp)", nM, tsmall, [&] { k_pick_warp<<<1, 32, 0, sm>>>(drc, M->dbias, dpix, dpw, 1); });
            }
            if (card_on) {
                bench1("small: the places (k_place)", nM, tsmall, [&] { k_place<<<1, mE, 0, sm>>>(pt, M->layer, dpix, dpw, mEK, dep, dfsrc, dfdst, dfn); });
                bench1("small: choice and places (k_pickplace)", nM, tsmall, [&] { k_pickplace<<<1, mE, 0, sm>>>(drc, M->dbias, dpix, dpw, pt, M->layer, dep, dfsrc, dfdst, dfn); });
                {   const int one = 1, zero = 0; CK(cudaMemcpyToSymbol(g_pick_two, &one, sizeof one));
                    bench1("small: choice and places, --pick-two", nM, tsmall, [&] { k_pickplace<<<1, mE, 0, sm>>>(drc, M->dbias, dpix, dpw, pt, M->layer, dep, dfsrc, dfdst, dfn); });
                    CK(cudaMemcpyToSymbol(g_pick_two, &zero, sizeof zero)); }
                bench1("small: nothing to fetch (k_fetchl)", nM, tsmall, [&] { k_fetchl<<<128, BT, 0, sm>>>(dfsrc, dfdst, dfn); });
            }
        }
        if (A) {
            bench1("small: a layer norm (k_lnorm)", 2 * nA, tsmall, [&] { k_lnorm<<<1, BT, 0, sm>>>(x, A->iqn_w, A->iqn_b, qin, nD, ieps, bf); });
            bench1("small: fp8 of four groups (k_pow2fp8)", 4 * nA, tsmall, [&] { k_pow2fp8<<<gridw(iH), BT, 0, sm>>>(iqb, iqb, iqs, iH * iD, iD, 0, nullptr); });
            bench1("small: indexer logits (k_ilog)", nA, tsmall, [&] { k_ilog<<<grid((size_t)abucket * iH), BT, 0, sm>>>(iqb, iwb, A->IK, dpos, ilog); });
            Block *I = nullptr; int nI = 0; for (Block &B : blocks) if (!B.gdp && B.index == 1) { ++nI; if (!I) I = &B; }
            if (I) {                                         // a window past aTOPK: a row at a time against its 4 rows in one launch (time only; not in the sums)
                double tw = 0;
                bench1("window: indexer logits, 1 row (k_ilog)", nI, tw, [&] { k_ilog<<<grid((size_t)abucket * iH), BT, 0, sm>>>(iqb, iwb, I->IK, dpos, ilog); });
                bench1("window: indexer logits, 4 rows (k_ilog)", nI, tw, [&] { k_ilog<true><<<dim3(grid((size_t)abucket * iH), 4), BT, 0, sm>>>(iqbr, iwbr, I->IK, dpos, ilogr, istr); });
                bench1("window: the choice, 1 row (k_imask x4)", nI, tw, [&] { choose(abucket); });
                bench1("window: the choice, 4 rows (k_imask x4)", nI, tw, [&] { for (int d = 0; d < 4; ++d) k_imask<true><<<dim3(grid(abucket, ISEG), 4), IMT, 0, sm>>>(ilogr, dpos, d, ihistr, iselr, maskr, istr, hstr, ctx); });
            }
        }
        bench1("one residual step, a write and two reads", nM, tot, [&] { pend_u = u; pend_wr = G->wr_a; pend_ret = G->ret_a; step_launch(2, G->rd_a, G->norm_a, x, G->rd_a, G->norm_a, y); });
        bench1("one residual step, a write and a read", nB + nD1 + 1, tot, [&] { pend_u = u; pend_wr = G->wr_a; pend_ret = G->ret_a; step_launch(1, G->rd_a, G->norm_a, x, G->rd_a, G->norm_a, x); });
        bench1("write", nB + nM + nD1, tot, [&] { k_write<<<grid(nD), BT, 0, sm>>>(st, u, G->wr_a, G->ret_a, bf); });
        if (G) {
            bench1("gdp wq", nG, tot, [&] { mul(G->wq, x, qkv, true); });
            bench1("gdp wk", nG, tot, [&] { mul(G->wk, x, qkv + gQ, true); });
            bench1("gdp wv", nG, tot, [&] { mul(G->wv, x, qkv + gQ + gKK, true); });
            bench1("gdp gate, decay, beta", nG, tot, [&] { mul(G->wgate, x, gate, true); mul(G->wdecay, x, dec, true); mul(G->wbeta, x, bet, true); });
            bench1("gdp convolution", nG, tot, [&] { k_conv<<<grid(gC), BT, 0, sm>>>(G->hist, qkv, G->cw, cv, bf); });
            bench1("gdp state", nG, tot, [&] { k_gdp1<<<gH, BT, 0, sm>>>(G->S, cv, dec, bet, G->alog, G->dtb, go, oscale, bf); });
            bench1("gdp gate and norm", nG, tot, [&] { k_gdp_gate<<<gH, BT, 0, sm>>>(go, gate, G->onorm, gy, bf); });
            bench1("gdp wo", nG, tot, [&] { mul(G->wo, gy, u, true); });
        }
        if (A) {
            bench1("attention wq, wk, wv", nA, tot, [&] { mul(A->wq, x, aq, true); mul(A->wk, x, ak, true); mul(A->wv, x, av, true); });
            bench1("attention over the positions", nA, tot, [&] { k_ascore<<<grid(abucket, BT / 32), BT, 0, sm>>>(aq, A->K, dpos, ascale, scores, ctx); k_asoft<<<aQH, BT, 0, sm>>>(nullptr, dpos, scores, ctx); k_amix<<<aQH, aHD * aMT, 0, sm>>>(A->V, nullptr, dpos, scores, ctx, ao, bf); });
            bench1("attention wo", nA, tot, [&] { mul(A->wo, ao, u, true); });
        }
        if (D) bench1("dense ffn", nD1, tot, [&] { dense(*D, y, u2); });
        if (M) {
            const ELayer &l = layers[M->layer]; EP ep; ++eclock;
            for (int k = 0; k < mEK; ++k) { uint8_t *slot = expert_place(M->layer, k); if (!slot) { slot = ew + (size_t)k * eBYTES; expert_to_card(l, k, slot); } ep.p[k] = slot; ep.w[k] = 0.1f; }
            CK(cudaMemcpy(dep, &ep, sizeof ep, cudaMemcpyHostToDevice));
            bench1("router", nM, tot, [&] { mul(M->gate, shc, rl, false); });
            bench1("down with its quantising", nM, tot, [&] { mul(M->down, shc, z, true); k_mxfp8<<<grid(mEL), BT, 0, sm>>>(z, zq, mEL); });
            bench1("experts, first product", nM, tot, [&] { k_exp1<<<mEK * (mEH / 32), 32 * ET, 0, sm>>>(dep, zq, ehall, bf, act_quant); });
            bench1("experts, second product", nM, tot, [&] { k_exp2<<<mEL, 32 * mEK, 0, sm>>>(dep, ehall, r); });
            bench1("norm and up", nM, tot, [&] { k_rms<<<1, BT, 0, sm>>>(r, M->rnorm, rn, mEL, eps, bf); mul(M->up, rn, routed, true); });
            bench1("shared expert", nM, tot, [&] { dense(*M, y, shared); });
            bench1("add", nM, tot, [&] { k_add<<<grid(nD), BT, 0, sm>>>(routed, shared, u2, nD); });
        }
        double cold = 0;                                     // the same over every block in turn: the weights come from memory, not from the card's cache
        bench1("cold: gdp, seven products, all mixers", 1, cold, [&] { for (Block &B : blocks) if (B.gdp) { mul(B.wq, x, qkv, true); mul(B.wk, x, qkv + gQ, true); mul(B.wv, x, qkv + gQ + gKK, true); mul(B.wgate, x, gate, true); mul(B.wdecay, x, dec, true); mul(B.wbeta, x, bet, true); mul(B.wo, gy, u, true); } });
        bench1("cold: gdp state, all mixers", 1, cold, [&] { for (Block &B : blocks) if (B.gdp) k_gdp<<<gH, BT, 0, sm>>>(B.S, cv, dec, bet, B.alog, B.dtb, go, oscale, bf); });
        bench1("cold: attention, four products, all", 1, cold, [&] { for (Block &B : blocks) if (!B.gdp) { mul(B.wq, x, aq, true); mul(B.wk, x, ak, true); mul(B.wv, x, av, true); mul(B.wo, ao, u, true); } });
        bench1("cold: attention over positions, all", 1, cold, [&] { for (Block &B : blocks) if (!B.gdp) { k_ascore<<<grid(abucket, BT / 32), BT, 0, sm>>>(aq, B.K, dpos, ascale, scores, ctx); k_asoft<<<aQH, BT, 0, sm>>>(nullptr, dpos, scores, ctx); k_amix<<<aQH, aHD * aMT, 0, sm>>>(B.V, nullptr, dpos, scores, ctx, ao, bf); } });
        bench1("cold: shared expert, router, down, up", 1, cold, [&] { for (Block &B : blocks) if (B.ffn == 2) { dense(B, y, shared); mul(B.gate, shc, rl, false); mul(B.down, shc, z, true); mul(B.up, rn, routed, true); } });
        bench1("cold: dense ffn, all", 1, cold, [&] { for (Block &B : blocks) if (B.ffn == 1) dense(B, y, u2); });
        if (M) {                                             // ten experts of each layer in turn: whichever have a place on the card
            std::vector<EP> eps;
            for (Block &B : blocks) if (B.ffn == 2) { EP ep; int k = 0; for (int e = 0; e < mE && k < mEK; ++e) if (uint8_t *slot = expert_have(B.layer, e)) { ep.p[k] = slot; ep.w[k] = 0.1f; ++k; } if (k == mEK) eps.push_back(ep); }
            EP *d = card<EP>(eps.size()); CK(cudaMemcpy(d, eps.data(), eps.size() * sizeof(EP), cudaMemcpyHostToDevice)); const int ne = (int)eps.size();
            fprintf(stderr, "m5: bench cold experts over %d layers\n", ne);
            bench1("cold: experts, first product", 1, cold, [&] { for (int i = 0; i < ne; ++i) k_exp1<<<mEK * (mEH / 32), 32 * ET, 0, sm>>>(d + i, zq, ehall, bf, act_quant); });
            bench1("cold: experts, second product", 1, cold, [&] { for (int i = 0; i < ne; ++i) k_exp2<<<mEL, 32 * mEK, 0, sm>>>(d + i, ehall, r); });
            fprintf(stderr, "m5: bench cold experts: the floor from bytes at 1.70 TB/s, 1 position: %.1f us a layer (%.1f MB)\n", mEK * eBYTES / 1.70e6, mEK * eBYTES / 1e6);
            {   // the activations of up to GP positions: values of either sign, so that the three forms are compared on real sums
                std::vector<float> hz((size_t)GP * mEL); uint32_t q = 4242u;
                for (float &f : hz) { q = q * 1664525u + 1013904223u; f = ((int)(q >> 8) - (1 << 23)) * 2e-7f; }
                CK(cudaMemcpy(zq, hz.data(), hz.size() * 4, cudaMemcpyHostToDevice));
            }
            for (int P : {1, 2, 4}) for (int same = 0; same < 2; ++same) {   // P positions a layer: each its own ten experts, or all the first's
                std::vector<EP> ev; int nl = 0;
                for (Block &B : blocks) if (B.ffn == 2) {
                    std::vector<EP> one(P); int k = 0, p = 0;
                    for (int e = 0; e < mE && p < P; ++e) if (uint8_t *slot = expert_have(B.layer, e)) { one[p].p[k] = slot; one[p].w[k] = 0.1f; if (++k == mEK) { k = 0; ++p; } }
                    if (p < P) continue;
                    if (same) for (int q = 1; q < P; ++q) one[q] = one[0];
                    ev.insert(ev.end(), one.begin(), one.end()); ++nl;
                }
                if (!nl || (P == 1 && same)) continue;
                EP *dv = card<EP>(ev.size()); CK(cudaMemcpy(dv, ev.data(), ev.size() * sizeof(EP), cudaMemcpyHostToDevice));
                {   // the bits: --exp-v2 and --exp-group against the kernels as before, on the first layer's table
                    const int keep = exp_mode; std::vector<uint32_t> h0((size_t)P * mEK * mEH), r0((size_t)P * mEL), h1(h0.size()), r1(r0.size()); long long off[4] = {0, 0, 0, 0};
                    for (int m = 0; m < 4; ++m) {
                        CK(cudaMemset(ehall, 0, h0.size() * 4)); CK(cudaMemset(r, 0, r0.size() * 4)); exp_mode = m; exps(dv, P); CK(cudaGetLastError()); CK(cudaStreamSynchronize(sm));
                        CK(cudaMemcpy(m ? h1.data() : h0.data(), ehall, h0.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(m ? r1.data() : r0.data(), r, r0.size() * 4, cudaMemcpyDeviceToHost));
                        if (m) { for (size_t i = 0; i < h0.size(); ++i) off[m] += h0[i] != h1[i]; for (size_t i = 0; i < r0.size(); ++i) off[m] += r0[i] != r1[i]; }
                    }
                    exp_mode = keep; long long nz = 0; for (uint32_t b : r0) nz += (b & 0x7fffffffu) != 0;
                    fprintf(stderr, "m5: experts' bits, %d positions, %s: --exp-v2 %lld values differ, --exp-group %lld, --exp-tile %lld (of %zu; %lld sums not zero)\n", P, same ? "the same ten" : "ten each", off[1], off[2], off[3], h0.size() + r0.size(), nz);
                }
                const double mb = (same ? 1 : P) * mEK * eBYTES / 1e6; char nm[96]; double t = 0;
                fprintf(stderr, "m5: bench cold experts, %d positions, %s, %d layers: the floor %.1f us a layer (%.1f MB)\n", P, same ? "the same ten" : "ten each", nl, mb / 1.70, mb);
                const int keep = exp_mode; const char *mn[4] = {"as before", "--exp-v2", "--exp-group", "--exp-tile"};
                for (int m = 0; m < 4; ++m) {
                    if (m == 2) continue;                           // s54: slower everywhere
                    exp_mode = m; snprintf(nm, sizeof nm, "cold: P%d %s, %s", P, same ? "same" : "each", mn[m]);
                    bench1(nm, 1, t, [&] { for (int i = 0; i < nl; ++i) exps(dv + (size_t)i * P, P); });
                }
                exp_mode = keep;
                // the two old kernels each by itself (k_exp2 on the hidden values k_exp1 left), against each one's floor
                const double f1 = (same ? 1 : P) * mEK * (double)(e1c + e1s) / 1.70e6, f2 = (same ? 1 : P) * mEK * (double)(e2c + e2s) / 1.70e6;
                fprintf(stderr, "m5: bench cold experts, %d positions, %s: the floor of the first product %.1f us a layer, of the second %.1f\n", P, same ? "the same ten" : "ten each", f1, f2);
                snprintf(nm, sizeof nm, "cold: P%d %s, k_exp1 alone", P, same ? "same" : "each"); bench1(nm, 1, t, [&] { for (int i = 0; i < nl; ++i) k_exp1<<<dim3(mEK * (mEH / 32), P), 32 * ET, 0, sm>>>(dv + (size_t)i * P, zq, ehall, bf, act_quant); });
                {   // the same with tanh in float (a measure of time only), then back
                    int one = 1, zero = 0; CK(cudaMemcpyToSymbol(g_exp_fast, &one, sizeof one));
                    snprintf(nm, sizeof nm, "cold: P%d %s, k_exp1 tanh in float", P, same ? "same" : "each"); bench1(nm, 1, t, [&] { for (int i = 0; i < nl; ++i) k_exp1<<<dim3(mEK * (mEH / 32), P), 32 * ET, 0, sm>>>(dv + (size_t)i * P, zq, ehall, bf, act_quant); });
                    CK(cudaMemcpyToSymbol(g_exp_fast, &zero, sizeof zero));
                }
                snprintf(nm, sizeof nm, "cold: P%d %s, k_exp2 alone", P, same ? "same" : "each"); bench1(nm, 1, t, [&] { for (int i = 0; i < nl; ++i) k_exp2<<<dim3(mEL, P), 32 * mEK, 0, sm>>>(dv + (size_t)i * P, ehall, r); });
            }
        }
        bench1("head", 1, tot, [&] { headmul(hf); });
        {                                                    // the window's head (head_best) for 1, 2 and 4 rows, not in the sum
            double t2 = 0; char nm[96];
            head_best_alloc(); head_pick(hf); CK(cudaStreamSynchronize(sm));   // the buffers before any capture
            for (int n = 1; n <= bVR; n *= 2) for (int C : {1, 20}) { snprintf(nm, sizeof nm, "head batched, %d rows, best %d on the card", n, C); bench1(nm, 1, t2, [&] { const float *v; const int *ix; head_best_launch(n, C, v, ix); }); }
            bench1("head, a row, its first choice on the card (the token's way)", 1, t2, [&] { mul(head, hf, dlogits, false); k_top1a<<<(nV + TB - 1) / TB, TB, 0, sm>>>(dlogits, nV, dbv, dbi); k_top1b<<<1, BT, 0, sm>>>(dbv, dbi, (nV + TB - 1) / TB, dtok); });
        }
        if (scr_on) {                                        // the screened head and its parts, none in the sum
            double t2 = 0; bench1("head, screened (not in the sum)", 1, t2, [&] { screen_launch(hf); });
            bench1("  screened: the 2-bit products", 1, t2, [&] { k_screen<<<(nV + LT / 32 - 1) / (LT / 32), LT, 0, sm>>>(scr_w, scr_s, nV, nD, hf, scr_y); });
            int n = nV, k = 0; const float *v = scr_y; const int *ix = nullptr; char nm[96];
            while (true) {
                const int nb = (n + 1023) / 1024; snprintf(nm, sizeof nm, "  screened: best %d of %d", scr_c, n);
                bench1(nm, 1, t2, [&] { topc_launch(dim3(nb), v, ix, n, scr_c, scr_v[k], scr_i[k]); });
                v = scr_v[k]; ix = scr_i[k]; n = nb * scr_c; k ^= 1; if (nb == 1) break;
            }
            bench1("  screened: 8-bit rows and the pick", 1, t2, [&] { k_head_rows<<<(scr_c + LT / 32 - 1) / (LT / 32), LT, 0, sm>>>(head.kind, head.w, head.sc, nD, hf, ix, scr_c, scr_ev); k_screen_pick<<<1, 32, 0, sm>>>(scr_ev, ix, scr_c, scr_tok, scr_pr); });
        }
        fprintf(stderr, "m5: bench, the kernels of a token in all: %.2f ms\n", tot);
    }
    // A new text: what the tokens before left behind is put away. The keys and values need nothing, a position is
    // written before it is read; the experts keep their places.
    void reset() {
        for (Block &B : blocks) if (B.gdp) { CK(cudaMemsetAsync(B.hist, 0, (size_t)(gCONV - 1) * gC * sizeof(float), sm)); CK(cudaMemsetAsync(B.S, 0, (size_t)gH * gV * gK * sizeof(float), sm)); }
        n_seen = 0; have_mask = false; abucket = 256;
    }
    // The graphs of a written token, one set for every size of the attention's bucket up to the context, captured now
    // by running one token of each on an empty state: a capture takes tens of milliseconds, and without this it falls
    // inside a reply, at the token where the bucket doubles. Nothing of those tokens stays: the state is reset, the count
    // of the experts' use and the place tables are put back as they were, and a place whose expert was replaced gets its
    // expert again, so the first request meets the card as it would without this.
    // The windows' costs on the card: 64 tokens read (ids spread over the vocabulary, so that rows choose different
    // experts), then five rounds of each window, each taken back to one token, and the drafter's step; the medians.
    void spec_calibrate() {
        if (ctx < 64 + 6 * bVR + 8) return;                   // no room: the costs stay the defaults
        reset(); std::vector<int> ids(64); for (int i = 0; i < 64; ++i) ids[i] = 1000 + (int)(((unsigned)i * 2654435761u) % 60000u);
        forward(ids, "", false); CK(cudaStreamSynchronize(sm));
        double t[5][5] = {}, td[5]; const int C = 20;
        for (int r = 0; r < 5; ++r) {
            for (int w : {1, 2, 4}) {
                int tw[bVR]; for (int i = 0; i < bVR; ++i) tw[i] = 2000 + (int)(((unsigned)(n_seen * 7 + i) * 40503u) % 50000u);
                const double t0 = now_s();
                if (w == 1) { step(tw[0], false); head_best(1, C); }
                else { mark(); snapping = true; step_batch(tw, w, false, false); snapping = false; round_n = w; head_best(w, C); keep(1); }
                CK(cudaStreamSynchronize(sm)); t[w][r] = (now_s() - t0) * 1e3;
            }
            const double t0 = now_s(); float cf; mtp_step(hf, 1000, n_seen - 1, true, mout); (void)head_screen(mout, &cf, nullptr); CK(cudaStreamSynchronize(sm)); td[r] = (now_s() - t0) * 1e3;
        }
        const auto med5 = [](double *v) { std::sort(v, v + 5); return v[2]; };
        for (int w : {1, 2, 4}) cal_w[w] = med5(t[w]); cal_d = med5(td);
        fprintf(stderr, "m5: the windows' costs on the card (medians of five): 1 %.2f, 2 %.2f, 4 %.2f ms; a draft %.2f ms\n", cal_w[1], cal_w[2], cal_w[4], cal_d);
        reset();
    }
    void warm_graphs(bool fixed_warmup = false) {
        if (!graphs) return;
        const double t0 = now_s(); const long long c0 = ncap; const bool log = cap_log; cap_log = false;
        places_side(false); CK(cudaDeviceSynchronize());
        const auto s_place = eplace; const auto s_ol = eowner_l, s_oe = eowner_e; const auto s_used = eused; const auto s_use = euse;
        const long long s_clock = eclock, s_hit = ehit, s_miss = emiss;
        for (int b = 256; ; b *= 2) {
            reset(); abucket = b; if (b > aTOPK) n_seen = aTOPK;   // past aTOPK positions the attention blocks leave the graphs: other graphs
            if (n_seen < ctx) step(1, true);
            if (mtp_on) for (int P = 2; P <= bVR; P *= 2) if (n_seen + P < ctx) {   // the windows of a round (--spec), taken back
                const int tw[bVR] = {1, 1, 1, 1}; mark(); snapping = true; step_batch(tw, P, false, false); snapping = false; round_n = P; keep(1); }
            if (b >= ctx) break;
        }
        // A fixed one-draft CLI never consults adaptive window prices.
        // Server callers retain calibration even if the first request uses fixed depth.
        if (mtp_on && scr_on && !fixed_warmup) spec_calibrate();
        CK(cudaDeviceSynchronize()); places_side(false); int back = 0;
        for (int i = 0; i < etot && i < (int)s_ol.size(); ++i) if (eowner_l[i] != s_ol[i] || eowner_e[i] != s_oe[i]) { if (s_ol[i] >= 0) expert_to_card(layers[s_ol[i]], s_oe[i], eslot(i)); ++back; }
        eplace = s_place; eowner_l = s_ol; eowner_e = s_oe; eused = s_used; euse = s_use; eclock = s_clock; ehit = s_hit; emiss = s_miss;
        if (card_on) {
            CK(cudaMemset(pt.use, 0, layers.size() * (size_t)mE * sizeof(unsigned long long))); CK(cudaMemset(pt.stat, 0, 4 * sizeof(int)));
            if (pt.layer_stat) CK(cudaMemset(pt.layer_stat, 0, layers.size() * 3 * sizeof(unsigned long long)));
        }
        reset(); CK(cudaDeviceSynchronize()); cap_log = log;
        fprintf(stderr, "m5: the written token's graphs captured ahead: %lld graphs in %.0f ms; %d places given their expert back\n", ncap - c0, (now_s() - t0) * 1e3, back);
    }
    // The tokens `ids`, continuing after everything given before; the logits of the last one are left in hlogits.
    // ---- what the drafter (engine/m5_mtp.cuh) is given; the agreement is in the notes, mistral-mtp-interface.md
    // The state after the final read and norm, [P][nD], of the positions of the last step. Valid until the next step.
    const float *final_state() const { return hf; }
    // The trunk's head on `rows` states, the first choice of each. One launch a row for now.
    void head_top1(const float *h, int rows, int *tok) {
        for (int r = 0; r < rows; ++r) {
            headmul(h + (size_t)r * nD); CK(cudaStreamSynchronize(sm));
            int b = 0; for (int i = 1; i < nV; ++i) if (hlogits[i] > hlogits[b]) b = i;
            tok[r] = b;
        }
    }
    const bool topc_warp = getenv("M5_TOPC_WARP") && !strcmp(getenv("M5_TOPC_WARP"), "1");
    void topc_launch(dim3 gr, const float *v, const int *ix, int n, int C, float *ov, int *oi, int vs = 0, int os = 0) {
        if (topc_warp) k_topc_warp<<<gr, 1024, 0, sm>>>(v, ix, n, C, ov, oi, vs, os);
        else k_topc<<<gr, 1024, 0, sm>>>(v, ix, n, C, ov, oi, vs, os);
    }
    // --screen: the screened head (k_screen above). scr_c candidates; made once, after the head is on the card.
    bool scr_on = false; int scr_c = 64; uint32_t *scr_w = nullptr; uint16_t *scr_s = nullptr; float *scr_y = nullptr, *scr_v[2] = {}, *scr_ev = nullptr, *scr_pr = nullptr; int *scr_i[2] = {}, *scr_tok = nullptr;
    void screen_make() {
        if (head.kind != W_I8) die("--screen: the head must be the 8-bit one (not --head-bf16)");
        if (scr_c < 1 || scr_c > 64) die("--screen-c: 1 to 64");
        scr_w = card<uint32_t>((size_t)nV * (nD / 16)); scr_s = card<uint16_t>((size_t)nV * (nD / SCR_G)); scr_y = card<float>(nV);
        const int nb = (nV + 1023) / 1024; for (int k = 0; k < 2; ++k) { scr_v[k] = card<float>((size_t)nb * scr_c); scr_i[k] = card<int>((size_t)nb * scr_c); }
        scr_ev = card<float>(64); scr_pr = card<float>(1); scr_tok = card<int>(1);
        k_screen_make<<<(nV + LT / 32 - 1) / (LT / 32), LT, 0, sm>>>(head.w, head.sc, nV, nD, scr_w, scr_s); CK(cudaStreamSynchronize(sm));
        if (topc_warp) fprintf(stderr, "m5: M5_TOPC_WARP=1: warp-local bitonic exchanges\n");
        fprintf(stderr, "m5: the screened head: %.0f MB at 2 bits, %d candidates\n", ((double)nV * nD / 4 + (double)nV * (nD / SCR_G) * 2) / 1e6, scr_c);
    }
    // Launches only (on sm): the candidates into scr_i[(levels) & 1], their logits into scr_ev, the pick into scr_tok and scr_pr.
    const int *screen_launch(const float *h) {
        k_screen<<<(nV + LT / 32 - 1) / (LT / 32), LT, 0, sm>>>(scr_w, scr_s, nV, nD, h, scr_y);
        int n = nV, k = 0; const float *v = scr_y; const int *ix = nullptr;
        while (true) { const int nb = (n + 1023) / 1024; topc_launch(dim3(nb), v, ix, n, scr_c, scr_v[k], scr_i[k]); v = scr_v[k]; ix = scr_i[k]; n = nb * scr_c; k ^= 1; if (nb == 1) break; }
        k_head_rows<<<(scr_c + LT / 32 - 1) / (LT / 32), LT, 0, sm>>>(head.kind, head.w, head.sc, nD, h, ix, scr_c, scr_ev);
        k_screen_pick<<<1, 32, 0, sm>>>(scr_ev, ix, scr_c, scr_tok, scr_pr);
        return ix;
    }
    // The screened first choice of one state, its chance, and (if cand) the candidates, on the host.
    int head_screen(const float *h, float *prob, int *cand) {
        const int *ix = screen_launch(h); int t = -1;
        CK(cudaMemcpyAsync(&t, scr_tok, sizeof(int), cudaMemcpyDeviceToHost, sm)); CK(cudaMemcpyAsync(prob, scr_pr, sizeof(float), cudaMemcpyDeviceToHost, sm));
        if (cand) CK(cudaMemcpyAsync(cand, ix, scr_c * sizeof(int), cudaMemcpyDeviceToHost, sm));
        CK(cudaStreamSynchronize(sm)); return t;
    }
    // A token's embedding as the trunk reads it, into nD floats on the host.
    void embedding(int token, float *out) const { for (int i = 0; i < nD; ++i) out[i] = bitsf((uint32_t)emb[(size_t)token * nD + i] << 16); }
    // An expert's place on the card, brought there if it is not (the trunk's places and their clock).
    const uint8_t *expert_at(int layer, int e) { places_side(false); ++eclock; return expert_place(layer, e); }
    // A round that can be taken back. mark(): before it. verify(): n tokens as one batch (the trunk's own choice and
    // the drafts after it), the trunk's first choice after each into chosen; returns how many of the tokens stand
    // (token i stands if every one before it stands and chosen[i - 1] == tok[i]). keep(k): the first k positions of
    // the round stay, the rest is taken back: the GDP states and histories return to what they were after position
    // k, and the keys and values of the later positions are written over by what is read next.
    void mark() {
        if (!gdp_rec) die("a round that can be taken back needs the GDP state kernel without the waits");
        round_pos = n_seen;
        const size_t history_rows = m5_history_snap_rows(round_capacity(), gCONV, compact_history_snap);
        const bool checkpoints = compact_state_snap && round_capacity() > 8;
        const size_t state_rows = m5_state_snap_count(round_capacity(), checkpoints);
        int allocated = 0;
        for (Block &B : blocks) if (B.gdp && !B.Ssnap) {
            B.Ssnap = card<float>(state_rows * gH * gV * gK);
            if (checkpoints) {
                const size_t tail = round_capacity() - 8;
                B.Psnap = card<float>(tail * gH * gPRE); B.Vsnap = card<float>(tail * gVV);
            }
            B.Hsnap = card<float>(history_rows * gC); ++allocated;
        }
        if (checkpoints && allocated) fprintf(stderr, "m5: compact state checkpoints blocks=%d capacity=%d checkpoints=%zu base=%zu bytes=%zu\n",
                allocated, round_capacity(), state_rows, (size_t)allocated * round_capacity() * gH * gV * gK * sizeof(float),
                (size_t)allocated * (state_rows * gH * gV * gK + (round_capacity() - 8) * (gH * gPRE + gVV)) * sizeof(float));
        if (compact_history_snap && allocated) fprintf(stderr, "m5: compact history snapshots blocks=%d capacity=%d base=%zu bytes=%zu\n",
                allocated, round_capacity(), (size_t)allocated * round_capacity() * (gCONV - 1) * gC * sizeof(float),
                (size_t)allocated * history_rows * gC * sizeof(float));
    }
    int verify(const int *tok, int n, int *chosen) {
        if (round_pos != n_seen || n < 2 || n > bVR || (n & (n - 1)) || !context_rows_fit(ctx, n_seen, n))
            die("verify: mark() first, 2 or 4 tokens, within physical context");
        snapping = true; step_batch(tok, n, false, false); snapping = false; round_n = n;
        head_top1(hf, n, chosen);
        int k = 1; while (k < n && chosen[k - 1] == tok[k]) ++k;
        return k;
    }
    void keep(int k) {
        if (round_n > round_capacity() || !context_rows_fit(ctx, round_pos, round_n) || n_seen != round_pos + round_n || k < 1 || k > round_n)
            die("keep: invalid verifier state or accepted prefix (position %d, window %d, kept %d, seen %d, context %d)", round_pos, round_n, k, n_seen, ctx);
        if (k < round_n) {
            for (Block &B : blocks) if (B.gdp) {
                const bool checkpoints = compact_state_snap && round_n > 8;
                const int base = m5_state_snap_base(k, checkpoints), slot = m5_state_snap_index(base, round_capacity(), checkpoints);
                CK(cudaMemcpyAsync(B.S, B.Ssnap + (size_t)slot * gH * gV * gK, (size_t)gH * gV * gK * sizeof(float), cudaMemcpyDeviceToDevice, sm));
                if (base < k) k_gdp_rec_replay<<<gH, BT, 0, sm>>>(B.S, B.Psnap + (size_t)(base - 8) * gH * gPRE,
                                                                  B.Vsnap + (size_t)(base - 8) * gVV, k - base);
                CK(cudaMemcpyAsync(B.hist, B.Hsnap + m5_history_snap_offset(k, gCONV, compact_history_snap) * gC, (size_t)(gCONV - 1) * gC * sizeof(float), cudaMemcpyDeviceToDevice, sm));
            }
            n_seen = round_pos + k; nbatched -= round_n - k;
        }
        round_pos = -1; round_n = 0;
    }
    // ---- the drafter (--mtp): the release's MTP block, a token at a time. Its keys and values are its own, kept for
    // every position; its experts share the trunk's places (layer mb.layer). Read from Mistral's code; the facit is
    // tools/m5_mtp.py.
    bool mtp_on = false, mtp_loaded = false, mtp_fp8_kv = false, mtp_fp8_idx = false; Block mb; Lin mlin;
    const float *mn_e = nullptr, *mn_h = nullptr, *mn_out = nullptr; float *memb = nullptr, *mcat = nullptr, *mx = nullptr, *mres = nullptr, *msum = nullptr, *mstate = nullptr, *mout = nullptr;
    int mpos_h = 0, mtp_depth = 3; bool mtp_count = false; long long mtp_steps = 0, mtp_fetched = 0; int mfn_h = 0;   // --mtp-check: how many of a step's experts were not on the card
    // One step of the block at position pos: from the state `in` (the trunk's after its final norm, or the step
    // before's out) and the token after it, into out (after mtp_norm). experts = false: only its keys and values.
    // --mtp-graph: a step with its experts as one graph, one for each (in, out, the attention's bucket, a mask or not,
    // --draft-skip); the embedding row and the position are copied to their fixed buffers before it. Only where the
    // trunk's attention goes in a graph too (FP8 stores, the indexer's choice on the card), and not under --mtp-check's
    // count (it reads the card inside the step).
    // s52: the whole step as one graph was never taken (the drafter's attention copies its keys with the position in the
    // address). Now two graphs around the attention, launched as it is: before (the norms and the product), keyed by
    // `in`, and after (the experts and the rest), keyed by `out`.
    bool mtp_graph = true;   // the default since s55 (the same text, 0.25 ms a round at fixed window 4); --no-mtp-graph
    std::map<const void *, cudaGraphExec_t> mgx_pre, mgx_post; long long mtp_graphed = 0;
    template <class F> void mtp_graph_run(std::map<const void *, cudaGraphExec_t> &m, const void *key, F f) {
        auto it = m.find(key);
        if (it == m.end()) {
            cudaGraph_t g; cudaGraphExec_t x; CK(cudaStreamBeginCapture(sm, cudaStreamCaptureModeThreadLocal)); f(); CK(cudaStreamEndCapture(sm, &g));
            CK(cudaGraphInstantiate(&x, g, 0)); CK(cudaGraphDestroy(g)); it = m.emplace(key, x).first;
        }
        CK(cudaGraphLaunch(it->second, sm));
    }
    void mtp_step(const float *in, int tok, int pos, bool experts, float *out) {
        if (!card_on) die("the drafter: its experts are chosen and placed by the card (the card's places and host memory it sees)");
        if (pos >= ctx) die("the drafter: position %d past the context of %d", pos, ctx);
        std::vector<float> e(nD); for (int i = 0; i < nD; ++i) e[i] = bitsf((uint32_t)emb[(size_t)tok * nD + i] << 16);
        CK(cudaMemcpyAsync(memb, e.data(), nD * sizeof(float), cudaMemcpyHostToDevice, sm));   // pageable: staged before the call returns
        mpos_h = pos; CK(cudaMemcpyAsync(dpos, &mpos_h, sizeof(int), cudaMemcpyHostToDevice, sm));
        const int ab = abucket; while (abucket < pos + 1) abucket *= 2;
        if (experts) places_side(true);                      // mtp_post places on the card's tables: the host's newer ones cross first, as before a trunk's step (nothing when the card has them)
        if (mtp_graph && experts && !mtp_count) {
            mtp_graph_run(mgx_pre, in, [&] { mtp_pre(in); });
            mtp_attn(pos);
            mtp_graph_run(mgx_post, out, [&] { mtp_post(out); }); ++mtp_graphed;
        } else { mtp_pre(in); mtp_attn(pos); if (experts) mtp_post(out); }
        abucket = ab;
    }
    void mtp_pre(const float *in) {
        k_rms<<<1, BT, 0, sm>>>(memb, mn_e, mcat, nD, eps, bf); k_rms<<<1, BT, 0, sm>>>(in, mn_h, mcat + nD, nD, eps, bf);
        mul(mlin, mcat, mx, true);                           // [norm_e(embedding) | norm_h(state)] -> x
        k_rms<<<1, BT, 0, sm>>>(mx, mb.norm_a, x, nD, eps, bf);
    }
    void mtp_attn(int pos) {
        const bool f8 = fp8_kv, fi = fp8_idx, hm = have_mask; fp8_kv = mtp_fp8_kv; fp8_idx = mtp_fp8_idx;
        attention(mb, pos);                                  // -> u; the keys and values into the block's own rows
        fp8_kv = f8; fp8_idx = fi; have_mask = hm;
    }
    void mtp_post(float *out) {
        k_addr<<<grid(nD), BT, 0, sm>>>(mx, u, nullptr, mres, nD, bf);           // r = x + attention
        k_rms<<<1, BT, 0, sm>>>(mx, mb.norm_s, shc, nD, eps, bf); k_rms<<<1, BT, 0, sm>>>(mres, mb.norm_f, y, nD, eps, bf);
        { MulSet m; madd(m, mb.gate, shc, drc, false); madd(m, mb.down, shc, z, true); mrun(m); }
        k_pickplace<<<1, mE, 0, sm>>>(drc, mb.dbias, dpix, dpw, pt, mb.layer, dep, dfsrc, dfdst, dfn, draft_skip ? 1 : 0);
        if (mtp_count) { CK(cudaMemcpyAsync(&mfn_h, dfn, sizeof(int), cudaMemcpyDeviceToHost, sm)); CK(cudaStreamSynchronize(sm)); ++mtp_steps; mtp_fetched += mfn_h; }
        if (!draft_skip) k_fetchl<<<128, BT, 0, sm>>>(dfsrc, dfdst, dfn);   // --draft-skip lists nothing to bring
        if (act_quant) k_mxfp8<<<grid(mEL), BT, 0, sm>>>(z, zq, mEL); else CK(cudaMemcpyAsync(zq, z, mEL * sizeof(float), cudaMemcpyDeviceToDevice, sm));
        dense(mb, y, shared); expert_products(1);
        k_rms<<<1, BT, 0, sm>>>(r, mb.rnorm, rn, mEL, eps, bf); mul(mb.up, rn, routed, true);
        k_addr<<<grid(nD), BT, 0, sm>>>(routed, shared, mres, msum, nD, bf);     // routed + shared + r
        k_rms<<<1, BT, 0, sm>>>(msum, mn_out, out, nD, eps, bf);
    }
    // --mtp-check <dir>: the text read by the trunk a token at a time; at every position P a round of up to three
    // drafts, each step given the text's next token (as tools/m5_mtp.py measures). Written to <dir>: mtp-state.f32
    // the trunk's state [T][nD]; mtp-out1.f32 the first step's out [T][nD] (row T-1 zero); mtp-drafts.i32 [depth][T] the
    // head's first choice on each step's out, -1 where the text ends first.
    void mtp_check(const std::vector<int> &ids, const std::string &dir) {
        if (!mtp_loaded) die("--mtp-check: no drafter");
        const int T = (int)ids.size(); if (T + 3 > aTOPK) fprintf(stderr, "m5: --mtp-check: %d positions: past %d the drafter's indexer chooses (tools/m5_mtp.py does not go there)\n", T, aTOPK);
        std::vector<float> st((size_t)T * nD), o1((size_t)T * nD, 0.0f); std::vector<int32_t> dr((size_t)mtp_depth * T, -1), sdr(scr_on ? dr.size() : 0, -1); std::vector<float> spr(scr_on ? dr.size() : 0, 0.0f); long long scr_n = 0, scr_same = 0, scr_in = 0;
        const double t0 = now_s(); mtp_count = true;
        for (int P = 0; P < T; ++P) {
            step(ids[P], false); CK(cudaMemcpy(st.data() + (size_t)P * nD, hf, nD * sizeof(float), cudaMemcpyDeviceToHost));
            if (P + 1 >= T) break;
            CK(cudaMemcpyAsync(mstate, hf, nD * sizeof(float), cudaMemcpyDeviceToDevice, sm)); const float *in = mstate;
            for (int j = 0; j < mtp_depth && P + 1 + j < T; ++j) {
                float *o = mout + (size_t)(j & 1) * nD; mtp_step(in, ids[P + 1 + j], P + j, true, o);
                if (j == 0) CK(cudaMemcpy(o1.data() + (size_t)P * nD, o, nD * sizeof(float), cudaMemcpyDeviceToHost));
                int t = -1; head_top1(o, 1, &t); dr[(size_t)j * T + P] = t; in = o;
                if (scr_on) {                                // the screened head beside the full one
                    float pr = 0; int cd[64]; const int ts = head_screen(o, &pr, cd); sdr[(size_t)j * T + P] = ts; spr[(size_t)j * T + P] = pr;
                    ++scr_n; scr_same += ts == t; for (int c = 0; c < scr_c; ++c) if (cd[c] == t) { ++scr_in; break; }
                }
            }
        }
        const double t1 = now_s();
        const auto put = [&](const char *n, const void *d, size_t b) { const std::string f = dir + "\\" + n; FILE *fp = fopen(f.c_str(), "wb"); if (!fp || fwrite(d, 1, b, fp) != b || fclose(fp) != 0) die("cannot write %s", f.c_str()); };
        put("mtp-state.f32", st.data(), st.size() * 4); put("mtp-out1.f32", o1.data(), o1.size() * 4); put("mtp-drafts.i32", dr.data(), dr.size() * 4);
        if (scr_on) { put("mtp-sdrafts.i32", sdr.data(), sdr.size() * 4); put("mtp-sprob.f32", spr.data(), spr.size() * 4);
            fprintf(stderr, "m5: the screened head (%d candidates): the same first choice as the full head in %lld of %lld drafts (%.3f %%); the full head's choice among the candidates in %lld\n", scr_c, scr_same, scr_n, 100.0 * scr_same / std::max(scr_n, 1LL), scr_in); }
        int stood[3] = {0, 0, 0}, cnt[3] = {0, 0, 0};       // a quick count against the text's own next tokens (the facit counts against the trunk's choice)
        for (int j = 0; j < std::min(3, mtp_depth); ++j) for (int P = 0; P + 2 + j < T; ++P) { ++cnt[j]; stood[j] += dr[(size_t)j * T + P] == ids[P + 2 + j]; }
        fprintf(stderr, "m5: the drafter's experts: %lld steps, %lld of %lld chosen were not on the card and were fetched (%.2f a step)\n", mtp_steps, mtp_fetched, mtp_steps * mEK, (double)mtp_fetched / std::max(mtp_steps, 1LL));
        fprintf(stderr, "m5: the drafter on %d positions in %.1f s: drafts equal to the text's token %d of %d, %d of %d, %d of %d; written to %s\n", T, t1 - t0, stood[0], cnt[0], stood[1], cnt[1], stood[2], cnt[2], dir.c_str());
    }
    // ---- WRITING WITH DRAFTS (--spec, part d). A round: the anchor a (the token the trunk picked last, at position L,
    // not yet read), drafts after it from the drafter (its first step at L - 1, from the trunk's state there) or from
    // the copy of earlier text (copy_draft.cuh); the anchor and n drafts read as one batch of n + 1 (n = 0, 1, 3), the
    // trunk's pick after each row by `pick` (the first choice, or a draw with the draw of the row's own index); a draft
    // stands while it equals the pick before it. The text is the one written a token at a time.
    // How many drafts: the chance of each draft (the screened head's softmax over its candidates) maps to how often a
    // draft of that chance stood (a table per depth, its bins those of tools' prob_table.py, begun from the drafter's
    // measured acceptance on the three answers of s38 and counted on in the run); the round taken is the one with the
    // most expected tokens a millisecond, its cost the measured time of each window (ms, counted on in the run).
    bool periodic_brake = getenv("M5_PERIODIC_BRAKE") && atoi(getenv("M5_PERIODIC_BRAKE")) == 1;
    PeriodicBrake period_gate;
    bool reasoning_prices_enabled = getenv("M5_REASONING_PRICES") && atoi(getenv("M5_REASONING_PRICES")) == 1;
    bool reasoning_prices_trace = getenv("M5_REASONING_PRICE_TRACE") && atoi(getenv("M5_REASONING_PRICE_TRACE")) == 1;
    ReasoningPrices reasoning_prices;
    bool wide_period = false, long_period = false;  // Fixed before allocating verifier scratch.
    int round_capacity() const { return long_period ? bMaxVR : wide_period ? bWideVR : bVR; }
    int spec_fixed = -1, copy_min = 3; bool spec_log = false;
    static constexpr int SPB = 8; const double spb_edge[SPB + 1] = {0, .3, .5, .7, .8, .9, .95, .99, 1.01};
    double spq[3][SPB] = {{.13, .30, .47, .60, .70, .76, .88, .98}, {.10, .22, .35, .58, .60, .75, .85, .95}, {.08, .25, .32, .40, .55, .77, .80, .95}}, spn[3][SPB] = {};
    double cw[5] = {0, 6.5, 7.4, 0, 10.7}, cdraft = 1.0, cqm[3] = {.62, .52, .45}; int cw_out[5] = {}, cd_out = 0;
    // The windows' costs: measured at the warm-up (spec_calibrate), where each reply begins; then only re-measured, in
    // rounds 16, 17, 18 of every 128 (windows 1, 2 and 4 whatever the rule says): the first measurement replaces the
    // warm-up's (whose rows share fewer experts than a text's), two give the lower, more the median of the last three,
    // so no slow round can hold a cost up. A text's rows share experts, so its windows cost less than made-up rows.
    double cal_w[5] = {0, 6.5, 7.4, 0, 10.7}, cal_d = 1.0, cring[5][3] = {}, cw0[5] = {}; int cn[5] = {};
    static double med3(const double *r) { return std::max(std::min(r[0], r[1]), std::min(std::max(r[0], r[1]), r[2])); }
    // a cost counts on unless a time is more than three times it (a capture, a stall), which counts only the third time in a row
    static void cost_add(double &c, int &out, double x) { if (x > 3 * c && ++out < 3) return; out = 0; c = 0.9 * c + 0.1 * x; }
    // The guard: over the last 32 rounds with drafts, if their tokens a ms fall below a window of one row's, no drafts
    // for the next 64 rounds. The drafts never make the text slower than without them.
    // the guard, one for each block of guesses: [0] the drafter's rounds, [1] the copy's; a block whose last 32 rounds give
    // fewer words a ms than the window of one pauses for 64 rounds, the other block goes on
    double gw[2][32] = {}, gt[2][32] = {}; int gn[2] = {0, 0}, gpause[2] = {0, 0}; int mtp_pause_rounds = 64; long long sp_paused = 0, sp_cpaused = 0;
    // --mtp-full-cost: include one-row history upkeep in the drafter guard baseline (ms).
    int price_first_draft = getenv("M5_PRICE_FIRST_DRAFT") ? atoi(getenv("M5_PRICE_FIRST_DRAFT")) : 0;
    long long priced_rounds = 0;
    // Per-request online costs. Include verification, expert I/O, rollback and
    // history maintenance. Copy proposals have different costs and stay separate.
    bool adaptive_cost = false;
    struct DraftCost {
        int samples = 0;
        double time = 0, tokens = 0;
        void add(double elapsed, int accepted) {
            if (!(elapsed > 0) || accepted < 1) return;
            const double decay = samples < 16 ? 1.0 : 0.9375;
            time = time * decay + elapsed;
            tokens = tokens * decay + accepted;
            ++samples;
        }
        double per_token() const { return tokens ? time / tokens : 0; }
    } cost[5];
    int cost_band = -1;
    void reset_cost(int position) {
        const int band = position < 2048 ? 0 : position < 8192 ? 1 : position < 16384 ? 2 : 3;
        if (cost_band != band) {
            for (auto &item : cost) item = DraftCost{};
            cost_band = band;
        }
    }
    bool mtp_full_cost = false; double chist = 0, chist_ring[3] = {}; int chist_n = 0;
    // While the drafter is paused its rows wait (the trunk's states and tokens kept) and are written four at a time
    // before its next step: a row's keys and values depend on its own input only.
    float *p_rows = nullptr; int p_tok[128], np_rows = 0, p_pos0 = 0; long long sp_deferred = 0;
    // --spec-record <file>: every position the drafter's three drafts and its chances, then the window of one (the
    // trunk's token): a record any rule can be replayed on, since a position's drafts depend only on the text before it
    FILE *sp_recf = nullptr;
    bool rows_wait = true;                                    // --no-rows-wait: a paused drafter's rows written at once
    int pause_test = 0;                                       // --pause-test: rounds 64 to 127 of every 128 paused, no guard (a check of the waiting rows)
    void rows_flush() { for (int i = 0; i < np_rows; i += bVR) mtp_rows(p_rows + (size_t)i * nD, p_tok + i, p_pos0 + i, std::min(bVR, np_rows - i)); np_rows = 0; }
    bool draft_rows_b = true;                               // the drafter's rows of a round as one batch (--draft-rows-1: a row at a time)
    float *mre = nullptr, *mrt = nullptr, *mrc = nullptr, *mrx = nullptr, *hre = nullptr;   // the rows' embeddings, a norm, [rows][2 nD], [rows][nD]; host
    float *dlogb = nullptr, *hcv = nullptr; int *dci = nullptr, *hci = nullptr; float *dcv[2] = {}; int *dcx[2] = {};   // the window's head: logits [rows][nV], the best C of each
    // The drafter's rows of n positions from pos: the trunk's states H [n][nD] and the token after each. Only its keys
    // and values matter; the batch's products are those of a position read alone (k_linsbt).
    void mtp_rows(const float *H, const int *toks, int pos, int n) {
        if (n <= 0) return;
        if (n == 1 || !draft_rows_b) { for (int r = 0; r < n; ++r) mtp_step(H + (size_t)r * nD, toks[r], pos + r, false, mout + nD); return; }
        if (!mre) { mre = card<float>((size_t)round_capacity() * nD); mrt = card<float>((size_t)round_capacity() * nD); mrc = card<float>((size_t)round_capacity() * 2 * nD); mrx = card<float>((size_t)round_capacity() * nD); void *h = nullptr; CK(cudaHostAlloc(&h, (size_t)round_capacity() * nD * sizeof(float), cudaHostAllocDefault)); hre = (float *)h; }
        CK(cudaStreamSynchronize(sm));                        // hre is the host's: the last rows' copy has left it
        for (int r = 0; r < n; ++r) for (int i = 0; i < nD; ++i) hre[(size_t)r * nD + i] = bitsf((uint32_t)emb[(size_t)toks[r] * nD + i] << 16);
        CK(cudaMemcpyAsync(mre, hre, (size_t)n * nD * sizeof(float), cudaMemcpyHostToDevice, sm));
        k_rms<<<n, BT, 0, sm>>>(mre, mn_e, mrt, nD, eps, bf); CK(cudaMemcpy2DAsync(mrc, 2 * nD * sizeof(float), mrt, nD * sizeof(float), nD * sizeof(float), n, cudaMemcpyDeviceToDevice, sm));
        k_rms<<<n, BT, 0, sm>>>(H, mn_h, mrt, nD, eps, bf); CK(cudaMemcpy2DAsync(mrc + nD, 2 * nD * sizeof(float), mrt, nD * sizeof(float), nD * sizeof(float), n, cudaMemcpyDeviceToDevice, sm));
        mulb(mlin, mrc, mrx, true, n);
        k_rms<<<n, BT, 0, sm>>>(mrx, mb.norm_a, x, nD, eps, bf);
        mpos_h = pos; CK(cudaMemcpyAsync(dpos, &mpos_h, sizeof(int), cudaMemcpyHostToDevice, sm));
        const int ab = abucket; while (abucket < pos + n) abucket *= 2;
        const bool f8 = fp8_kv, fi = fp8_idx, hm = have_mask; fp8_kv = mtp_fp8_kv; fp8_idx = mtp_fp8_idx;
        attention_b(mb, pos, n);
        fp8_kv = f8; fp8_idx = fi; have_mask = hm; abucket = ab;
    }
    // The window's head as one batched product over its n rows, the best C logits of each on the card (the higher
    // first; equal values: the lower index), those to the host: hcv, hci [n][C].
    void head_best(int n, int C) {
        if (n == 1 && C == 1 && tok_head1) {                 // a row's first choice: the token's head (0.54 ms against 0.59, s42)
            head_alloc(); head_pick(hf); CK(cudaStreamSynchronize(sm)); hci[0] = *htok; hcv[0] = 0; return;
        }
        if (head_graph && C <= 64) {                         // --head-graph: the same launches and copies, captured once a width
            head_alloc(); cudaGraphExec_t &g = hgx[n][C];
            if (!g) { cudaGraph_t gr; CK(cudaStreamBeginCapture(sm, cudaStreamCaptureModeThreadLocal)); head_best_copy(n, C); CK(cudaStreamEndCapture(sm, &gr));
                CK(cudaGraphInstantiate(&g, gr, 0)); CK(cudaGraphDestroy(gr)); }
            CK(cudaGraphLaunch(g, sm)); CK(cudaStreamSynchronize(sm)); return;
        }
        head_best_copy(n, C); CK(cudaStreamSynchronize(sm));
    }
    bool pick_two_on = false;                                 // --pick-two: see pick_core's TWO
    bool pick_warp_on = false;                                // --pick-warp: see pick_warp
    bool place_clock = false;                                 // --place-clock: see place_core
    bool draft_skip = false;                                  // --draft-skip: the drafter's experts without a place add nothing (place_core mode 1)
    bool head_graph = true;                                   // --no-head-graph: launched one by one (s51: the same text, 0.05 ms less a round)
    std::map<int, std::map<int, cudaGraphExec_t>> hgx;
    void head_best_copy(int n, int C) {
        const int *ix; const float *v; head_best_launch(n, C, v, ix);
        CK(cudaMemcpyAsync(hcv, v, (size_t)n * C * sizeof(float), cudaMemcpyDeviceToHost, sm)); CK(cudaMemcpyAsync(hci, ix, (size_t)n * C * sizeof(int), cudaMemcpyDeviceToHost, sm));
    }
    bool tok_head1 = true;                                    // --no-tok-head1: a row's first choice from the batched head too
    void head_alloc() { head_best_alloc(); }
    void head_best_alloc() {
        if (!dlogb) { dlogb = card<float>((size_t)round_capacity() * nV); const int nb = (nV + 1023) / 1024; for (int k = 0; k < 2; ++k) { dcv[k] = card<float>((size_t)round_capacity() * nb * 64); dcx[k] = card<int>((size_t)round_capacity() * nb * 64); }
            void *h = nullptr; CK(cudaHostAlloc(&h, (size_t)round_capacity() * 64 * (sizeof(float) + sizeof(int)), cudaHostAllocDefault)); hcv = (float *)h; hci = (int *)(hcv + round_capacity() * 64); }
    }
    void head_best_launch(int n, int C, const float *&vo, const int *&io) {   // launches only: the best C of each row at vo, io [n][C] on the card
        head_best_alloc();
        mulb(head, hf, dlogb, false, n);
        int m = nV, k = 0, vs = nV; const float *v = dlogb; const int *ix = nullptr;
        while (true) { const int nb = (m + 1023) / 1024; topc_launch(dim3(nb, n), v, ix, m, C, dcv[k], dcx[k], vs, nb * C); v = dcv[k]; ix = dcx[k]; vs = nb * C; m = nb * C; k ^= 1; if (nb == 1) break; }
        vo = v; io = ix;
    }   // ms a window of 1, 2, 4 rows; a draft step; the mean acceptance a depth
    double cpq[4] = {.6, .6, .6, .6}, cpn[4] = {};          // the copy: how often its token stood, by the match's length (<8, <16, <32, more)
    long long sp_rounds = 0, sp_words = 0, sp_win[bMaxVR + 1] = {}, sp_copy = 0, sp_copy_words = 0, sp_drafts = 0; double sp_tdraft = 0, sp_tver = 0, sp_thist = 0;
    // A round's time in parts (ms), each part waited for on its own: the drafter's steps, the screened head (its pick
    // to the host), the window's batch, its head (a product and the logits to the host a row), the pick on the host,
    // the drafter's rows, and the rest (the host between them).
    struct SpRound { int L, n, k; uint8_t drafts; bool copied, probe; double t[8]; };            // t: steps, screen, batch, head, pick, rows, rest, all
    std::vector<SpRound> sp_rec; double spt[8] = {}, sp_acc[8] = {};
    bool draft_check = getenv("M5_DRAFT_CHECK") && atoi(getenv("M5_DRAFT_CHECK")) == 1;
    uint64_t draft_check_hash = 14695981039346656037ull; long long draft_check_count = 0;
    double sp_clock() const { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() * 1e3; }
    // a new reply: its counts begin at zero; what the tables and costs learned stays
    double spq0[3][SPB] = {{.13, .30, .47, .60, .70, .76, .88, .98}, {.10, .22, .35, .58, .60, .75, .85, .95}, {.08, .25, .32, .40, .55, .77, .80, .95}}, cqm0[3] = {.62, .52, .45};
    long long sp_xr = 0, sp_xw = 0; double sp_xt = 0;     // the exploring rounds, their words and time (ms)
    // the copy's acceptance a draft by its match's length (<8, <16, <32, more), from the copy on s37's struct answer (MIN 3)
    double cpq0[4] = {CPQ0_A, CPQ0_B, CPQ0_C, CPQ0_D};
    long long sp_cxr = 0, sp_cxw = 0;                        // the rounds that try the copy whatever the rule says, their words
    void spec_reset() { period_gate = PeriodicBrake{}; reasoning_prices = ReasoningPrices{}; cost_band = -1; priced_rounds = 0; for (int w : {1, 2, 4}) { cw[w] = cal_w[w]; for (int i = 0; i < 3; ++i) cring[w][i] = cal_w[w]; cw0[w] = cw[w]; cn[w] = 0; } cdraft = cal_d; cd_out = 0; np_rows = 0; sp_deferred = 0; sp_xr = sp_xw = sp_cxr = sp_cxw = 0; sp_xt = 0; memcpy(spq, spq0, sizeof spq); memset(spn, 0, sizeof spn); memcpy(cqm, cqm0, sizeof cqm); for (int i = 0; i < 4; ++i) { cpq[i] = cpq0[i]; cpn[i] = 0; } sp_rounds = sp_words = sp_copy = sp_copy_words = sp_drafts = sp_paused = 0; for (long long &w : sp_win) w = 0; sp_tdraft = sp_tver = sp_thist = 0; sp_rec.clear(); for (int i = 0; i < 8; ++i) spt[i] = sp_acc[i] = 0; gn[0] = gn[1] = gpause[0] = gpause[1] = 0; sp_cpaused = 0; chist = 0; chist_n = 0; memset(chist_ring, 0, sizeof chist_ring); draft_check_hash = 14695981039346656037ull; draft_check_count = 0; }
    static int spbin(const double *edge, float c) { int b = 0; while (b < SPB - 1 && c >= edge[b + 1]) ++b; return b; }
    // The batch of n tokens read as a round, the trunk's pick after each into chosen (index of the draw: position + 2).
    int pick_c = 0;                                          // > 0: the window's picks from the best pick_c logits of each row (head_best)
    template <class F, class G> void picks(int L, int n, int *chosen, F &&pick, G &&pickc) {   // the trunk's pick after each of hf's n rows
        double c1 = sp_clock(), c0;
        if (pick_c > 0) { head_best(n, pick_c); c0 = sp_clock(); spt[3] += c0 - c1; for (int r = 0; r < n; ++r) chosen[r] = pickc(hcv + (size_t)r * pick_c, hci + (size_t)r * pick_c, pick_c, (uint64_t)(L + r + 2)); spt[4] += sp_clock() - c0; return; }
        for (int r = 0; r < n; ++r) { headmul(hf + (size_t)r * nD); CK(cudaStreamSynchronize(sm)); c0 = sp_clock(); spt[3] += c0 - c1; chosen[r] = pick(hlogits, (uint64_t)(L + r + 2)); c1 = sp_clock(); spt[4] += c1 - c0; }
    }
    template <class F, class G> int verify_pick(const int *tok, int n, int depth, int *chosen, F &&pick, G &&pickc) {
        if (round_pos != n_seen || n < 2 || n > round_capacity() || (n == 3 && depth != 2) ||
            (n > bVR && ((n != bWideVR && n != bMaxVR) || depth >= 0)) || !context_rows_fit(ctx, n_seen, n))
            die("verify_pick: mark() first, width three only in the two-draft experiment, within physical context");
#ifdef M5_NSYS_VERIFY
        // Diagnostic build only. Capture a warmed target-model pass, excluding MTP and the output head.
        if (sp_rounds == 24) { CK(cudaStreamSynchronize(sm)); CK(cudaProfilerStart()); }
#endif
        const int L = n_seen; double c0 = sp_clock(); snapping = true; step_batch(tok, n, false, false); snapping = false; round_n = n;
        CK(cudaStreamSynchronize(sm)); spt[2] += sp_clock() - c0;
#ifdef M5_NSYS_VERIFY
        if (sp_rounds == 24) { CK(cudaProfilerStop()); fprintf(stderr, "m5: traced verification pos=%d width=%d\n", L, n); }
#endif
        picks(L, n, chosen, pick, pickc);
        int k = 1; while (k < n && chosen[k - 1] == tok[k]) ++k;
        return k;
    }
    // The prompt, with the drafter's rows of its positions (each from the trunk's state there and the token after it;
    // the last position's waits for the first pick). The state of the last position into mstate.
    void spec_read(const std::vector<int> &ids, size_t start = 0, std::vector<int> *widths = nullptr,
                   size_t checkpoint_pos = 0, const std::function<void(const float *)> &checkpoint = {}, size_t early_pos = 0,
                   bool sparse4 = false) {
        if (sparse4 && (start || checkpoint || visual || n_seen)) die("sparse prefill requires fresh text");
        if (start) {
            if (start >= ids.size() || start != (size_t)n_seen) die("spec_read: append needs the restored prefix state and a suffix");
            // Prefill left the prefix's final drafter row waiting for its following token.
            mtp_step(mstate, ids[start], (int)start - 1, false, mout);
        }
        for (size_t i = start; i < ids.size();) {
            // Only the fresh CLI path opts in. Keep prefix reuse and decode schedules unchanged.
            const size_t left = ids.size() - i;
            int P = sparse4 && i >= aTOPK && left >= 4 ? 4 : batch_width(left);
            const bool last = i + std::max(P, 1) == ids.size();
            // Width 128 bypasses CUDA graph capture. A restored prefix has
            // unrelated cache history and must retain the ordinary policy.
            revisit_active = revisit_enabled && start == 0 && i == 128 && P == 128 && bmax == 128;
            if (P) step_batch(ids.data() + i, P, false, last); else { step(ids[i], last); P = 1; }
            revisit_active = false;
            if (widths) widths->push_back(P);
            for (int r = 0; r < P; ++r) if (i + r + 1 < ids.size()) mtp_step(hf + (size_t)r * nD, ids[i + r + 1], (int)(i + r), false, mout);
            if (last) CK(cudaMemcpyAsync(mstate, hf + (size_t)(P - 1) * nD, nD * sizeof(float), cudaMemcpyDeviceToDevice, sm));
            i += P;
            if ((i == checkpoint_pos || i == early_pos) && checkpoint) checkpoint(hf + (size_t)(P - 1) * nD);
        }
    }
    // Writes after `text` (the prompt, already read with spec_read and its logits on the host): each token as it becomes
    // known to emit, which says whether to go on. Ends too where the context has no room for another round.
    template <class F, class G, class E> void spec_write(std::vector<int> text, F &&pick, G &&pickc, E &&emit, const bool *use_two = nullptr,
                                                        const PeriodicProposal *periodic = nullptr, const bool *before_visible = nullptr) {
        const auto t0 = std::chrono::steady_clock::now();
        const auto tnow = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
        const auto ms = [&](double a) { return (tnow() - a) * 1e3; };
        CopyDraft cd; cd.MIN = std::max(copy_min, 2);
        const auto put = [&](int t) -> bool { text.push_back(t); return emit(t); };
        int a = pick(hlogits, (uint64_t)(n_seen + 1)); if (!put(a)) return;
        while (true) {
            // The stream callback can change the next window, never this one.
            const int depth = spec_fixed < 0 && use_two && *use_two ? 2 : spec_fixed;
            const bool price_phase = (reasoning_prices_enabled || reasoning_prices_trace) && before_visible && *before_visible && depth < 0 && !adaptive_cost && !price_first_draft && !mtp_full_cost;
            const bool recent_prices = price_phase && reasoning_prices_enabled;
            const auto verification_price = [&](int width) {
                return recent_prices ? reasoning_prices.price(width, cw[width], sp_words) : cw[width];
            };
            if (price_phase && reasoning_prices.active(sp_words)) ++reasoning_prices.eligible;
            const int L = n_seen;                            // the anchor a is at position L; the trunk has read 0 .. L - 1
            if (adaptive_cost) reset_cost(L);
            const double r0 = sp_clock(); if (sp_rec.empty()) for (int i = 0; i < 6; ++i) sp_acc[i] = spt[i];
            if (!context_rows_fit(ctx, L, bVR + 2)) { fprintf(stderr, "m5: --spec: the context of %d is full\n", ctx); return; }
            const auto drafts_before = sp_drafts;
            int tok[bMaxVR] = {a}, n = 0, plen = 0, pc[bVR]; float conf[3] = {0, 0, 0}; bool copy = false;
            // the copy: where the text's last tokens stood before, the three after them
            const bool paused = pause_test ? sp_rounds % 128 >= 64 : gpause[0] > 0, cpaused = gpause[1] > 0; if (paused) { --gpause[0]; ++sp_paused; } if (cpaused) { --gpause[1]; ++sp_cpaused; }
            // every 32nd round (by the rule) three drafts whatever the rule says: the tables of depth 2 and 3 keep learning
            const bool explore = depth < 0 && sp_rounds % 32 == 31;
            // the re-measurement of the windows' costs: rounds 16, 17, 18 of every 128 take windows 1, 2, 4
            const int rm = depth < 0 ? (int)(sp_rounds % 128) - 16 : -1; const bool remeasure = rm >= 0 && rm < 3;
            // and every 32nd, sixteen rounds later, the copy where it has three tokens: its table keeps learning too
            const bool cexplore = depth < 0 && sp_rounds % 32 == 15; bool ctried = false;
            const bool recording = sp_recf != nullptr;   // --spec-record: three drafts at every position, the window of one
            // A periodic proposal can verify a longer prefix than a
            // suffix copy. Keep it out of the suffix-length probability table.
            const int ordinary_width = long_period && context_rows_fit(ctx, L, bMaxVR + 3) ? bMaxVR :
                                       wide_period && context_rows_fit(ctx, L, bWideVR + 3) ? bWideVR : bVR;
            const bool may_period = periodic && depth < 0 && !cpaused && !explore && !remeasure && !recording;
            const int width = may_period && periodic_brake ? period_gate.width(ordinary_width, L) : ordinary_width;
            const int offered = may_period && width ? periodic->propose(text, width - 1, tok + 1) : 0;
            // A short period can still supply an ordinary eight-position proposal.
            const bool patterned = offered == width - 1 || (width == bMaxVR && offered >= bWideVR - 1);
            if (patterned) { copy = true; n = offered == width - 1 ? offered : bWideVR - 1; }
            if (!copy && copy_min > 0 && (!cpaused || cexplore) && !explore && !remeasure && !recording) {
                const int m = cd.propose([&](int i) { return text[i]; }, (int)text.size(), 3, pc, plen);
                if (m == 3) {
                    const int cb = plen < 8 ? 0 : plen < 16 ? 1 : plen < 32 ? 2 : 3; const double q = cpq[cb];
                    const double ec = (1 + q + q * q + q * q * q) / cw[4], em = (1 + cqm[0] + cqm[0] * cqm[1] + cqm[0] * cqm[1] * cqm[2]) / (cw[4] + 3 * cdraft);
                    if (depth < 0 ? cexplore || (ec > em && ec > (1 + cqm[0]) / (cw[2] + cdraft)) : false) { copy = true; ctried = cexplore; n = 3; for (int j = 0; j < 3; ++j) tok[1 + j] = pc[j]; }
                }
            }
            bool row_done = false;                           // the drafter's row of L - 1 (from the trunk's state and a) written
            const bool forced = explore || (remeasure && rm > 0) || recording;   // drafts whatever the rule and the guard say
            if (!copy && depth != 0 && (!paused || forced) && (recording || !(remeasure && rm == 0))) {   // the drafter, a step at a time, as long as more drafts pay
                if (np_rows) rows_flush();
                double t = tnow(); const float *in = mstate;
                // explore: one draft and three in turn (windows 2 and 4 both kept alive); re-measure: 1 or 3
                int want = recording ? 3 : depth > 0 ? depth : remeasure ? (rm == 1 ? 1 : 3) : explore ? ((sp_rounds / 32) % 2 ? 1 : 3) : 3;
                for (int j = 0; j < want; ++j) {
                    float *o = mout + (size_t)(j & 1) * nD; double c0 = sp_clock(); mtp_step(in, tok[j], L - 1 + j, true, o); in = o; row_done = true;
                    CK(cudaStreamSynchronize(sm)); double c1 = sp_clock(); spt[0] += c1 - c0;
                    tok[j + 1] = head_screen(o, &conf[j], nullptr); ++sp_drafts; n = j + 1; spt[1] += sp_clock() - c1;
                    if (draft_check) {
                        uint32_t bits; memcpy(&bits, &conf[j], sizeof bits);
                        const uint32_t words[2] = {(uint32_t)tok[j + 1], bits};
                        for (uint32_t word : words) for (int k = 0; k < 4; ++k) { draft_check_hash ^= (word >> (8 * k)) & 255u; draft_check_hash *= 1099511628211ull; }
                        ++draft_check_count;
                    }
                    if (depth > 0 || forced || j == 2) continue;
                    if (j == 0) {                            // one draft made: stop at 0 or 1, or go on to 3
                        const double q1 = spq[0][spbin(spb_edge, conf[0])];
                        // Optional throughput estimate for repeated rounds: charge the first
                        // draft once per round for all choices. Verification stays unchanged.
                        // Mode 2 requires both a reliable first draft and a reliable continuation.
                        const bool charge = price_first_draft == 1 ||
                            (price_first_draft == 2 && cqm[0] >= 0.85 && cqm[1] >= 0.70);
                        if (charge) ++priced_rounds;
                        const double first = charge ? cdraft : 0.0;
                        const double v0 = 1 / (verification_price(1) + first), v1 = (1 + q1) / (verification_price(2) + first), v3 = (1 + q1 + q1 * cqm[1] + q1 * cqm[1] * cqm[2]) / (cw[4] + 2 * cdraft + first);
                        if (adaptive_cost) {
                            // Start at width two. Periodic forced probes still sample
                            // the other widths, even when a previous choice was poor.
                            const double narrow = cost[2].samples >= 4 ? cost[2].per_token() : (cw[2] + cdraft) / (1 + q1);
                            const double wide = cost[4].samples >= 3 ? cost[4].per_token() : (cw[4] + 3 * cdraft) / (1 + q1 * (1 + cqm[1] * (1 + cqm[2])));
                            if (q1 < 0.65 || wide >= narrow || sp_rounds < 16) break;
                        } else if (v3 <= std::max(v0, v1)) break;
                    }
                }
                const double td = ms(t); cost_add(cdraft, cd_out, td / std::max(n, 1)); sp_tdraft += td;
                if (depth < 0 && !forced) {             // the drafts made: the window with the most expected tokens a ms
                    double q[3]; for (int j = 0; j < n; ++j) q[j] = spq[j][spbin(spb_edge, conf[j])];
                    double best = 1 / verification_price(1); int bn = 0;
                    if (n >= 1 && (1 + q[0]) / verification_price(2) > best) { best = (1 + q[0]) / verification_price(2); bn = 1; }
                    if (n >= 3 && (1 + q[0] + q[0] * q[1] + q[0] * q[1] * q[2]) / cw[4] > best) bn = 3;
                    // A first proposal is already available. Compare completion
                    // costs with a one-token step including its history update.
                    if (adaptive_cost && bn == 0 && n && (1 + q[0]) * (cw[1] + chist) > cw[2]) bn = 1;
                    n = bn;
                }
            }
            if (recording) { fprintf(sp_recf, "%d %d %d %d %d %.6f %.6f %.6f", L, a, tok[1], tok[2], tok[3], conf[0], conf[1], conf[2]); n = 0; }
            // the round: the anchor and n drafts
            int chosen[bMaxVR], k = 1; const double tv = tnow();
            if (n == 0) {
                double c0 = sp_clock(); step(a, pick_c == 0); CK(cudaStreamSynchronize(sm)); double c1 = sp_clock(); spt[2] += c1 - c0;
                if (pick_c > 0) picks(L, 1, chosen, pick, pickc); else { chosen[0] = pick(hlogits, (uint64_t)(L + 2)); spt[4] += sp_clock() - c1; }
            } else { mark(); k = verify_pick(tok, n + 1, depth, chosen, pick, pickc); keep(k); }
            const double dv = ms(tv); const int w = n + 1; sp_tver += dv;
            if (recording) { fprintf(sp_recf, " %d %.4f\n", chosen[0], dv); fflush(sp_recf); }
            if (price_phase && !copy && !recording) reasoning_prices.observe(w, dv);
            if (remeasure) { double *r = cring[w]; r[0] = r[1]; r[1] = r[2]; r[2] = dv; ++cn[w];
                cw[w] = cn[w] == 1 ? r[2] : cn[w] == 2 ? std::min(r[1], r[2]) : med3(r); } ++sp_win[w]; ++sp_rounds; sp_words += k;
            if (explore) { ++sp_xr; sp_xw += k; }
            if (ctried) { ++sp_cxr; sp_cxw += k; }
            // what stood: the tables count on
            if (copy) { const int cb = plen < 8 ? 0 : plen < 16 ? 1 : plen < 32 ? 2 : 3; ++sp_copy; sp_copy_words += k;
                if (patterned && periodic_brake) period_gate.observe(w, L, k, ordinary_width);
                for (int j = 0; !patterned && j < n && j < k; ++j) { const bool st = j + 1 < k; cpq[cb] = (cpq[cb] * (20 + cpn[cb]) + st) / (21 + cpn[cb]); cpn[cb] += 1; if (!st) break; } }
            else for (int j = 0; j < n; ++j) {
                if (j >= k) break; const bool st = j + 1 < k; const int b = spbin(spb_edge, conf[j]);
                spq[j][b] = (spq[j][b] * (20 + spn[j][b]) + st) / (21 + spn[j][b]); spn[j][b] += 1; cqm[j] = 0.98 * cqm[j] + 0.02 * st; if (!st) break;
            }
            if (spec_log) fprintf(stderr, "m5: spec round at %d: %s %d drafts (%d %d %d), %d stood, conf %.2f %.2f %.2f, %.2f ms\n", L, copy ? "copy" : paused ? "paused" : "mtp", n, n > 0 ? tok[1] : -1, n > 1 ? tok[2] : -1, n > 2 ? tok[3] : -1, k - 1, conf[0], conf[1], conf[2], dv);
            // the drafter's rows of the read positions from the trunk's states (its own steps wrote some from its own)
            const double th = tnow(); const double c0 = sp_clock();
            if (!row_done && paused && rows_wait && np_rows < 128) {     // the drafter paused: its row of L - 1 waits
                if (!p_rows) p_rows = card<float>((size_t)128 * nD);
                if (np_rows && p_pos0 + np_rows != L - 1) rows_flush();   // the waiting rows are one stretch of positions
                if (np_rows == 0) p_pos0 = L - 1;
                CK(cudaMemcpyAsync(p_rows + (size_t)np_rows * nD, mstate, nD * sizeof(float), cudaMemcpyDeviceToDevice, sm)); p_tok[np_rows++] = a; ++sp_deferred;
            } else if (!row_done) mtp_step(mstate, a, L - 1, false, mout + nD);
            mtp_rows(hf, tok + 1, L, k - 1);
            CK(cudaMemcpyAsync(mstate, hf + (size_t)(k - 1) * nD, nD * sizeof(float), cudaMemcpyDeviceToDevice, sm)); CK(cudaStreamSynchronize(sm)); spt[5] += sp_clock() - c0; sp_thist += ms(th);
            { SpRound q; q.L = L; q.n = n; q.k = k; q.drafts = (uint8_t)(sp_drafts - drafts_before); q.copied = copy; q.probe = explore || remeasure || (copy && cexplore);
              for (int i = 0; i < 6; ++i) q.t[i] = spt[i] - sp_acc[i]; q.t[7] = sp_clock() - r0; double sum = 0; for (int i = 0; i < 6; ++i) sum += q.t[i]; q.t[6] = q.t[7] - sum;
              for (int i = 0; i < 6; ++i) sp_acc[i] = spt[i]; sp_rec.push_back(q);
              // Round 16 is a forced window of one, without drafting; sample only immediate, backlog-free history work.
              if (adaptive_cost && !copy && !recording && !paused && depth < 0 && (w != 1 || !row_done))
                  cost[w].add(q.t[7], k);
              if ((mtp_full_cost || adaptive_cost) && rm == 0 && w == 1 && !paused && !recording && !row_done && !np_rows) {
                  double *r = chist_ring; r[0] = r[1]; r[1] = r[2]; r[2] = q.t[5]; ++chist_n;
                  chist = chist_n == 1 ? r[2] : chist_n == 2 ? std::min(r[1], r[2]) : med3(r);
              }
              if (explore || ctried || remeasure) sp_xt += explore ? q.t[7] : 0;                   // the exploring rounds: in the tables, not in the guard
              else if (copy || n > 0 || (!paused && depth != 0)) {   // the guard of the block this round drafted with (or for)
                  const int g = copy ? 1 : 0; gw[g][gn[g] % 32] = k; gt[g][gn[g] % 32] = q.t[7]; ++gn[g];
                  if (depth < 0 && gn[g] >= 32) { double sw = 0, st = 0; for (int i = 0; i < 32; ++i) { sw += gw[g][i]; st += gt[g][i]; } const double baseline = g == 0 && adaptive_cost && cost[1].samples ? cost[1].per_token() : (g == 0 ? verification_price(1) : cw[1]) + (g == 0 && (mtp_full_cost || adaptive_cost) ? chist : 0);
                      const bool pause = sw / st < 0.9 / baseline;
                      if (price_phase && g == 0) reasoning_prices.observe_guard(sw / st, cw[1], sp_words, pause);
                      if (pause) {
                          gpause[g] = g == 0 ? mtp_pause_rounds : 64;
                          if (adaptive_cost && g == 0) {
                              const double loss = st / (baseline * sw) - 1.0;
                              gpause[g] = std::min(128, std::max(8, (int)(128 * std::min(loss, 1.0))));
                          } gn[g] = 0; } } } }
            for (int r = 1; r < k; ++r) if (!put(tok[r])) return;
            a = chosen[k - 1]; if (!put(a)) return;
        }
    }
    // --round-test: the text read in rounds of four of which 1, 2, 3, 4, 1, ... are kept, the rest taken back and read
    // again. The logits of the kept positions, one row a position: they must be those of the text read straight.
    void round_test(const std::vector<int> &ids, const std::string &dump_dir) {
        if (!dump_dir.empty()) dumps.begin(dump_dir);
        int chosen[bVR]; size_t i = 0; long long rounds = 0, back = 0;
        while (i < ids.size()) {
            if (ids.size() - i >= bVR && n_seen + bVR <= aTOPK) {
                const int k = 1 + (int)(rounds++ % bVR);
                mark(); (void)verify(ids.data() + i, bVR, chosen);
                for (int p = 0; p < k; ++p) { headmul(hf + (size_t)p * nD); CK(cudaStreamSynchronize(sm)); dumps.host("logits", hlogits, nV); }
                keep(k); i += k; back += bVR - k;
            } else { step(ids[i], true); ++i; }
        }
        fprintf(stderr, "m5: %lld rounds of %d, %lld positions taken back and read again\n", rounds, bVR, back);
        dumps.end();
    }
    void forward(const std::vector<int> &ids, const std::string &dump_dir, bool all_logits) {
        if (!dump_dir.empty()) dumps.begin(dump_dir);
        for (size_t i = 0; i < ids.size();) {
            if (const int P = batch_width(ids.size() - i)) { step_batch(ids.data() + i, P, all_logits, i + P == ids.size()); i += P; }
            else { step(ids[i], all_logits || i + 1 == ids.size()); ++i; }
        }
        dumps.end();
    }
};
}  // namespace m5

#ifndef M5_NO_MAIN
int main(int argc, char **argv) {
    using namespace m5;
    if (argc < 2) { fprintf(stderr, "usage: m5 <packed dir> --ids a,b,c [--greedy n] [--dump dir] [--all-logits] [--no-bf16] [--no-act-quant] [--no-kv-quant] [--release dir] [--verify]\n"); return 1; }
    static Engine e;
    bool sparse4 = false, fixed_warmup = false;
    std::vector<int> prompt; std::string dump, release, mtp_check; double temp = 0, top_p = 1; int top_k = 0; unsigned long long seed = 1; bool stop_end = false, spec = false, no_screen = false, host_head = false; int greedy = 0; bool all_logits = false, verify = false, do_bench = false, bench_ch = false, bench_li = false, bench_win = false, bench_fe = false, round_test = false, row = false, warm = false; std::string rrec_file;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        // a second chain (the compiler's limit on nested blocks): flags taken here go no further
        if (a == "--file-read") { e.file_order = e.file_read = true; continue; }
        if (a == "--file-order") { e.file_order = true; continue; }
        if (a == "--split-refill") { e.split_refill = true; continue; }
        if (a == "--fixed-warmup") { fixed_warmup = true; continue; }
        if (a == "--prefix-rows") {
            if (++i >= argc || e.prefix_rows || (std::string(argv[i]) != "1024" && std::string(argv[i]) != "2048"))
                die("--prefix-rows requires exactly one width, 1024 or 2048");
            e.prefix_rows = atoi(argv[i]);
            e.compact_scores = true;
            continue;
        }
        if (a == "--sparse-prefill") { sparse4 = true; continue; }
        if (a == "--prefill-side") { e.prefill_side = true; continue; }
        if (a == "--exact-tail") { e.exact_tail = true; continue; }
        if (a == "--one-pass") { e.one_pass = true; continue; }
        if (a == "--draft-skip") { e.draft_skip = true; continue; }
        if (a == "--place-clock") { e.place_clock = true; continue; }
        if (a == "--mtp-graph") { e.mtp_graph = true; continue; }
        if (a == "--no-mtp-graph") { e.mtp_graph = false; continue; }
        if (a == "--pick-warp") { e.pick_warp_on = true; continue; }
        if (a == "--pick-two") { e.pick_two_on = true; continue; }
        if (a == "--mtp-sparse") { e.mtp_sparse = true; continue; }   // off: the same text, but with the rule on 12K took 3.09 s for 2.96 (s65)
        if (a == "--no-mtp-sparse") { e.mtp_sparse = false; continue; }
        if (a == "--mix-group") {
#if M5_HD == 256 && M5_TOPK == 2048
            e.mix_group = true; continue;  // same --amix-from threshold as the ordinary list path
#else
            die("--mix-group requires M5_HD=256 and M5_TOPK=2048");
#endif
        }
        if (a == "--attn-list") { e.attn_list = true; continue; }    // the default (s66: 0 of 78,496 layers differ, 32K 16.65 -> 12.91 ms a round)
        if (a == "--no-attn-list") { e.attn_list = false; continue; }    // the trunk's token past 2,048: the chosen keys only, the same bits
        if (a == "--attn-check") { e.attn_check = true; continue; }  // both, compared layer by layer (with --no-graphs)
        if (a == "--amix-from" && i + 1 < argc) { e.amix_from = atoi(argv[++i]); continue; }   // the drafter's step past 2,048: attention over the chosen positions only
        if (a == "--win-rows") { e.win_rows = true; continue; }     // a window past 2,048: a row at a time (b4dd883)
        if (a == "--win-check") { e.win_check = true; continue; }   // a window past 2,048: batched and a row at a time, compared
        if (a == "--exp-v2") { e.exp_mode = std::max(e.exp_mode, 1); continue; }
        if (a == "--exp-group") { e.exp_mode = 2; continue; }
        if (a == "--exp-tile") { e.exp_mode = 3; continue; }
        if (a == "--ids" && i + 1 < argc) {                  // ids, or @<file of ids>
            std::string ids = argv[++i]; if (!ids.empty() && ids[0] == '@') { std::ifstream f(ids.substr(1)); ids.assign(std::istreambuf_iterator<char>(f), {}); }
            for (char *p = strtok(&ids[0], ", \r\n\t"); p; p = strtok(nullptr, ", \r\n\t")) prompt.push_back(atoi(p)); }
        else if (a == "--greedy" && i + 1 < argc) greedy = atoi(argv[++i]);
        // --temp t [--top-k k] [--top-p p] [--seed s]: the written tokens drawn instead of the first choice: the k largest
        // logits, divided by t, their softmax, the smallest set of them whose chances reach p, drawn with the draw of the
        // token's own index (a hash of the seed and the index), so a round of drafts verified row by row writes the same text
        else if (a == "--temp" && i + 1 < argc) { temp = atof(argv[++i]); e.pick_card = false; }
        else if (a == "--top-k" && i + 1 < argc) top_k = atoi(argv[++i]);
        else if (a == "--top-p" && i + 1 < argc) top_p = atof(argv[++i]);
        else if (a == "--seed" && i + 1 < argc) seed = strtoull(argv[++i], nullptr, 10);
        else if (a == "--stop-end") stop_end = true;          // the written text ends at the end token (2)
        else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else if (a == "--release" && i + 1 < argc) release = argv[++i];
        else if (a == "--all-logits") all_logits = true;
        else if (a == "--dump-only" && i + 1 < argc) e.dumps.only = std::string(",") + argv[++i] + ",";
        else if (a == "--no-bf16") e.bf = false;
        else if (a == "--no-act-quant") e.act_quant = false;
        else if (a == "--no-kv-quant") e.kv_quant = false;
        else if (a == "--verify") verify = true;
        else if (a == "--time") e.timing = true;
        else if (a == "--time-batch") e.timing = e.btime = true;   // the clocks inside the batches too: no graphs, a wait after every part
        else if (a == "--no-graphs") e.graphs = false;
        else if (a == "--no-batch") e.batch = false;
        else if (a == "--gdp-old") e.gdp_rec = false;
        else if (a == "--merge") e.merge = true;
        else if (a == "--head-mapped") e.head_mapped = true;
        else if (a == "--force-experts" && i + 1 < argc) {
            FILE *f = fopen(argv[++i], "rb"); int32_t n = 0; if (!f || fread(&n, 4, 1, f) != 1) die("cannot read %s", argv[i]);
            fseek(f, 0, SEEK_END); const long sz = ftell(f) - 4; fseek(f, 4, SEEK_SET);
            e.eforce.resize(sz / 4); e.eforce_n = n; if (fread(e.eforce.data(), 4, sz / 4, f) != (size_t)(sz / 4)) die("short read of %s", argv[i]); fclose(f);
        }
        else if (a == "--gdp-i8") e.gdp_i8 = true;
        else if (a == "--gdp-bf16") e.gdp_i8 = false;         // the release's own 16 bits
        else if (a == "--head-bf16") e.head_i8 = false;
        else if (a == "--head-i8") e.head_i8 = true;
        else if (a == "--batch-max" && i + 1 < argc) { e.bmax = atoi(argv[++i]); if (e.bmax < 1 || e.bmax > bB) { fprintf(stderr, "--batch-max: 1 .. %d\n", bB); return 1; } }   // the widest batch, a power of two; the scratch memory follows it
        else if (a == "--batch-min" && i + 1 < argc) e.bsmall = std::max(2, atoi(argv[++i]));
        else if (a == "--host-time") e.htime = true;
        else if (a == "--bench") do_bench = true;
        else if (a == "--round-test") round_test = true;
        else if (a == "--mtp") e.mtp_on = true;              // load the drafter
        else if (a == "--screen") e.scr_on = true;
        else if (a == "--no-screen") no_screen = true;
        else if (a == "--spec") spec = true;                  // write with drafts (needs --mtp): the drafter and the copy of earlier text
        else if (a == "--spec-fixed" && i + 1 < argc) { e.spec_fixed = atoi(argv[++i]); if (e.spec_fixed != 0 && e.spec_fixed != 1 && e.spec_fixed != 3) { fprintf(stderr, "--spec-fixed: 0, 1 or 3\n"); return 1; } }   // drafts a round always 0, 1 or 3 (no rule; no copy)
        else if (a == "--copy-min" && i + 1 < argc) e.copy_min = atoi(argv[++i]);       // the copy's shortest match (0: no copy)
        else if (a == "--spec-log") e.spec_log = true;
        else if (a == "--spec-host-head") host_head = true;   // the window's head a row at a time with the logits to the host (as first measured)
        else if (a == "--draft-rows-1") e.draft_rows_b = false;   // the drafter's rows a position at a time
        else if (a == "--screen-c" && i + 1 < argc) e.scr_c = atoi(argv[++i]);
        else if (a == "--mtp-depth" && i + 1 < argc) e.mtp_depth = std::max(1, atoi(argv[++i]));   // --mtp-check: drafts a round (3, the release's)
        else if (a == "--mtp-check" && i + 1 < argc) { mtp_check = argv[++i]; e.mtp_on = true; }   // the drafter against tools/m5_mtp.py
        else if (a == "--expert-cache-gb" && i + 1 < argc) e.ecache_gb = atof(argv[++i]);
        else if (a == "--lock-experts") e.lock_experts = true;
        else if (a == "--row") row = true;                   // the token's kernels in one row and the host's choice of experts: what the default is checked against
        else if (a == "--step") e.rstep = true;              // the default since step 21
        else if (a == "--bench-choice") bench_ch = true;
        else if (a == "--bench-lin") bench_li = true;
        else if (a == "--bench-window") bench_win = true;
        else if (a == "--bench-fetch") bench_fe = true;
        else if (a == "--route-record" && i + 1 < argc) rrec_file = argv[++i];
        else if (a == "--fetch-skip") { const int one = 1; CK(cudaMemcpyToSymbol(g_fetch_skip, &one, sizeof one)); fprintf(stderr, "m5: --fetch-skip: no expert is brought to the card; a measurement of time only, the text is wrong\n"); }
        else if (a == "--no-rows-wait") e.rows_wait = false;
        else if (a == "--lin-pdl") e.lin_pdl = true;
        else if (a == "--head-graph") e.head_graph = true;
        else if (a == "--no-head-graph") e.head_graph = false;
        else if (a == "--spec-record" && i + 1 < argc) { e.sp_recf = fopen(argv[++i], "w"); if (!e.sp_recf) die("--spec-record: cannot write %s", argv[i]); }
        else if (a == "--pause-test") e.pause_test = 1;   // the batched products of a round against their bytes' floor
        else if (a == "--side-batch") e.side_batch = true;    // a batch's routed experts on the side stream (the default)
        else if (a == "--no-side-batch") e.side_batch = false;
        else if (a == "--fp8-three") e.fp8_three = true;
        else if (a == "--lin-width") e.lin_width = true;      // batches of 1, 2, 3, 4, 8: the product kernel of fixed width (the default)
        else if (a == "--no-lin-width") e.lin_width = false;
        else if (a == "--share-experts") e.share_exp = true;  // an expert several positions of a batch chose, read once
        else if (a == "--card-pick") e.pick_card = true;      // the first choice taken on the card
        else if (a == "--host-mask") e.card_mask = false;     // past aTOPK positions the indexer's choice by the host's sort, the attention outside the graphs, as before
        else if (a == "--warm-graphs") warm = true;          // the token's graphs captured before the prompt (the server does it at its start)
        else if (a == "--no-step") e.rstep = false;          // the write, the reads and the norms each a launch: what the default is checked against
        else if (a == "--map-experts") e.lock_experts = e.map_experts = true;
        else if (a == "--card-experts") e.lock_experts = e.map_experts = e.card_experts = true;
        else if (a == "--router-record" && i + 1 < argc) { e.rrec_prefix = argv[++i]; e.graphs = false; e.batch = false; }   // a record: the router's inputs and a guess a layer ahead (with --row)
        else if (a == "--gdp-record" && i + 2 < argc) { e.grec_prefix = argv[++i]; for (const char *c = argv[++i]; *c;) { Engine::GRec g; g.ord = (int)strtol(c, (char **)&c, 10); e.grec.push_back(g); if (*c == ',') ++c; else if (*c) break; } e.graphs = false; e.batch = false; }
        else if (a == "--side-pick") { e.lock_experts = e.map_experts = e.card_experts = true; e.side_on = e.side_pick = true; }
        else if (a == "--side") { e.lock_experts = e.map_experts = e.card_experts = true; e.side_on = true; }
        else if (a == "--card-read") { e.lock_experts = e.map_experts = e.card_experts = true; e.card_write = false; }
        else if (a == "--place-check") { e.place_check = true; e.graphs = false; }
        else if (a == "--pick-check") { e.pick_check = true; e.graphs = false; e.batch = false; }
        else if (a == "--expert-use" && i + 1 < argc) e.use_file = argv[++i];
        else if (a == "--expert-places" && i + 1 < argc) e.ecap_max = atoi(argv[++i]);   // at most this many a layer (to test the replacement)
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
#ifdef M5_ROW2_RESIDENT
    if (e.file_order || e.split_refill) die("--file-order and --split-refill require the standard MXFP4 layout");
#endif
    if (e.file_order && (row || !e.side_pick || !e.lock_experts || !e.map_experts))
        die("--file-order requires --side-pick and mapped experts");
    if (e.prefix_rows && (!sparse4 || !e.mix_group || e.amix_from != 4096 || do_bench || bench_ch ||
                          bench_li || bench_win || bench_fe || round_test || !dump.empty() || all_logits))
        die("--prefix-rows requires --sparse-prefill --mix-group --amix-from 4096 without benchmarks or dumps");
    if (fixed_warmup && (!sparse4 || !e.graphs || !spec || e.spec_fixed != 1 || e.copy_min != 0 || no_screen))
        die("--fixed-warmup requires --sparse-prefill --spec --spec-fixed 1 --copy-min 0 with graphs and screening");
    if (e.mix_group && (!e.attn_list || e.win_rows || e.win_check))
        die("--mix-group requires batched list attention");
    if (e.split_refill && (!e.prefill_side || e.spec_fixed != 1 || e.copy_min != 0 || e.time_forks))
        die("--split-refill requires --prefill-side --spec-fixed 1 --copy-min 0 without fork profiling");
    if (sparse4 && (!e.split_refill || !e.file_read || !e.mtp_on || !e.card_mask || e.win_rows ||
                    e.win_check || e.bsmall > 4 || !mtp_check.empty() || prompt.size() < aTOPK + 4 ||
                    prompt.size() > aTOPK + 512 || aTOPK != 2048))
        die("--sparse-prefill requires 2052..2560 tokens, --mtp --file-read --split-refill, GPU masks and batch-min <= 4");
    if (e.prefill_side && (!e.exact_tail || !e.side_pick || !e.side_batch || row ||
                           e.place_check || e.share_exp || e.exp_mode || !e.card_write || (!sparse4 && prompt.size() > 1280)))
        die("--prefill-side requires --exact-tail --side-pick with default batched expert kernels and at most 1280 prompt tokens unless --sparse-prefill is set");
    if (e.exact_tail && (!spec || !e.batch || e.bmax != 512 || e.one_pass))
        die("--exact-tail requires --spec --batch-max 512 with batching and without --one-pass");
    if (e.one_pass && (!spec || !e.batch)) die("--one-pass requires --spec with batching enabled");
    if (prompt.empty()) { fprintf(stderr, "no token ids (--ids a,b,c)\n"); return 1; }
    const auto t0 = std::chrono::steady_clock::now();
    // The default where the experts are page-locked: the card chooses, places and fetches them, and a token's routed
    // experts go on a second stream beside the mixer with the choice as its first kernel (--side-pick). --row: as before.
    if (row) { e.map_experts = e.card_experts = e.side_on = e.side_pick = false; e.card_write = true; }
    else if (e.lock_experts && !e.card_experts) { e.map_experts = e.card_experts = e.side_on = e.side_pick = true; }
    CK(cudaSetDeviceFlags(cudaDeviceMapHost));               // before the first call that touches the card
    e.load(argv[1], release, verify);                        // after the switches: the residual factors depend on --no-bf16
    e.setup((int)prompt.size() + std::max(greedy, 0) + (mtp_check.empty() ? 0 : e.mtp_depth + 1) + (spec ? bVR + 2 : 0));
    if ((e.file_order || e.split_refill) && (!e.card_layer(true) || !e.map_experts))
        die("requested GPU expert path unavailable");
    if (sparse4 && (!e.card_layer(false) || !e.mask_on() || e.round_capacity() < 4 ||
                    e.batch_width_at(prompt.size(), 0) != (e.prefix_rows ? e.prefix_rows : 512) || e.visual))
        die("requested sparse GPU path unavailable");
    if (spec) warm = true; if (e.mtp_on && !no_screen) e.scr_on = true; if (e.scr_on) e.screen_make(); if (warm) e.warm_graphs(fixed_warmup);
    if (fixed_warmup) fprintf(stderr, "m5: fixed warmup without adaptive calibration\n");
    if (!mtp_check.empty()) { e.mtp_check(prompt, mtp_check); e.use_write(); return 0; }
    int *rrec_d = nullptr; const unsigned long long rrec_cap = 12ull << 20;
    if (!rrec_file.empty()) { CK(cudaMalloc((void **)&rrec_d, rrec_cap * sizeof(int))); CK(cudaMemcpyToSymbol(g_rrec, &rrec_d, sizeof rrec_d)); CK(cudaMemcpyToSymbol(g_rrec_cap, &rrec_cap, sizeof rrec_cap)); }
    const auto t1 = std::chrono::steady_clock::now();
    if (spec && (!e.mtp_loaded || !e.scr_on || !dump.empty() || all_logits || round_test || e.pick_card)) die("--spec: needs --mtp, the screened head, the host's pick; no --dump, --all-logits, --round-test, --card-pick");
    if (round_test) e.round_test(prompt, dump);
    else if (spec) {
        e.prefill_forks = 0;
        e.spec_reset();
        if (sparse4) {
            std::vector<int> widths;
            e.spec_read(prompt, 0, &widths, 0, {}, 0, true);
            const auto groups = std::count(widths.begin(), widths.end(), 4);
            fprintf(stderr, "m5: sparse prefill %d four-row groups\n", (int)groups);
        } else e.spec_read(prompt);
    } else e.forward(prompt, dump, all_logits);
    if (bench_li) { e.bench_lin(); return 0; }
    if (bench_win) { e.bench_window(); return 0; }
    if (bench_fe) { e.bench_fetch(); return 0; }
    if (bench_ch) { e.bench_choice(); return 0; }
    if (do_bench) { e.bench(); return 0; }
    const long long miss_p = e.emiss, hit_p = e.ehit;        // the host's fetches up to the end of the prompt
    const auto tp = std::chrono::steady_clock::now(); std::vector<double> at; std::vector<std::array<double, 5>> wts;   // when each greedy token was chosen
    std::vector<int> out;
    // the pick after a position: the first choice (equal values: the lower index), or a draw (--temp) with the draw of index ix
    const auto pick = [&](const float *h, uint64_t ix) -> int {
        if (temp <= 0) { int b = 0; for (int i = 1; i < nV; ++i) if (h[i] > h[b]) b = i; return b; }
        const int k = top_k > 0 ? std::min(top_k, nV) : nV; std::vector<int> c(nV); for (int i = 0; i < nV; ++i) c[i] = i;
        std::partial_sort(c.begin(), c.begin() + k, c.end(), [&](int a, int b) { return h[a] > h[b] || (h[a] == h[b] && a < b); });
        std::vector<double> pr(k); double z = 0; for (int i = 0; i < k; ++i) { pr[i] = exp(((double)h[c[i]] - h[c[0]]) / temp); z += pr[i]; }
        int m = 0; double acc = 0; while (m < k) { acc += pr[m] / z; ++m; if (acc >= top_p) break; }
        double zm = 0; for (int i = 0; i < m; ++i) zm += pr[i];
        uint64_t x = seed + 0x9e3779b97f4a7c15ULL * ix;      // splitmix64 of the seed and the token's index
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL; x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; x ^= x >> 31;
        const double u = (double)(x >> 11) * 0x1.0p-53 * zm; double cum = 0; int pk = c[m - 1];
        for (int i = 0; i < m; ++i) { cum += pr[i]; if (u < cum) { pk = c[i]; break; } }
        return pk;
    };
    // the same pick from the best C logits of a row (the higher first, equal values by the lower index): those of --top-k
    const auto pickc = [&](const float *v, const int *id, int C, uint64_t ix) -> int {
        if (temp <= 0) return id[0];
        const int k = std::min(top_k, C); std::vector<double> pr(k); double z = 0; for (int i = 0; i < k; ++i) { pr[i] = exp(((double)v[i] - v[0]) / temp); z += pr[i]; }
        int m = 0; double acc = 0; while (m < k) { acc += pr[m] / z; ++m; if (acc >= top_p) break; }
        double zm = 0; for (int i = 0; i < m; ++i) zm += pr[i];
        uint64_t x = seed + 0x9e3779b97f4a7c15ULL * ix;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL; x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; x ^= x >> 31;
        const double u = (double)(x >> 11) * 0x1.0p-53 * zm; double cum = 0; int pk = id[m - 1];
        for (int i = 0; i < m; ++i) { cum += pr[i]; if (u < cum) { pk = id[i]; break; } }
        return pk;
    };
    if (spec && greedy > 0) {
        if (!host_head) e.pick_c = temp <= 0 ? 1 : top_k >= 1 && top_k <= 64 ? top_k : 0;   // the window's head on the card where the pick needs at most 64 logits
        e.spec_write(prompt, pick, pickc, [&](int t) -> bool {
            if ((int)out.size() >= greedy) return false;
            out.push_back(t); at.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count());
            return !(stop_end && t == 2) && (int)out.size() < greedy; });
        if (e.mtp_graph) fprintf(stderr, "m5: the drafter's steps as graphs: %lld steps, %zu + %zu graphs\n", e.mtp_graphed, e.mgx_pre.size(), e.mgx_post.size());
        if (e.draft_check) fprintf(stderr, "m5: draft-check: %016llx drafts=%lld\n", (unsigned long long)e.draft_check_hash, e.draft_check_count);
        fprintf(stderr, "m5: spec: %lld rounds, %lld words (%.2f a round); windows of 1, 2, 4: %lld, %lld, %lld; the copy %lld rounds, %lld words; %lld drafts; %lld rounds paused by the guard; ms a round: drafting %.2f, the window %.2f, the drafter's rows %.2f\n",
            e.sp_rounds, e.sp_words, (double)e.sp_words / std::max(e.sp_rounds, 1LL), e.sp_win[1], e.sp_win[2], e.sp_win[4], e.sp_copy, e.sp_copy_words, e.sp_drafts, e.sp_paused, e.sp_tdraft / std::max(e.sp_rounds, 1LL), e.sp_tver / std::max(e.sp_rounds, 1LL), e.sp_thist / std::max(e.sp_rounds, 1LL));
        if (!e.sp_rec.empty()) {                               // ms a round in parts, over all and by fifths of the rounds
            static const char *pn[8] = {"drafter steps", "screened head", "window batch", "window head", "host pick", "drafter rows", "rest", "all"};
            const size_t R = e.sp_rec.size();
            for (int f = -1; f < 5; ++f) {
                const size_t a0 = f < 0 ? 0 : R * f / 5, a1 = f < 0 ? R : R * (f + 1) / 5; if (a1 <= a0) continue; double t[8] = {}, w = 0;
                for (size_t i = a0; i < a1; ++i) { for (int c = 0; c < 8; ++c) t[c] += e.sp_rec[i].t[c]; w += e.sp_rec[i].k; }
                fprintf(stderr, "m5: spec, ms a round, %s (positions %d to %d, %.2f words a round, %.1f tokens/s):", f < 0 ? "all" : "a fifth", e.sp_rec[a0].L, e.sp_rec[a1 - 1].L, w / (a1 - a0), 1e3 * w / t[7]);
                for (int c = 0; c < 8; ++c) fprintf(stderr, " %s %.2f%s", pn[c], t[c] / (a1 - a0), c < 7 ? "," : "\n");
            }
        }
        if (e.win_check) fprintf(stderr, "m5: win-check: %lld of %lld window attentions past %d differ from a row at a time; of %lld rows, those whose step differs: query %lld, weights %lld, scores %lld, mask %lld, output %lld\n", e.wc_bad, e.wc_n, aTOPK, e.wc_r, e.wc_q, e.wc_w, e.wc_l, e.wc_m, e.wc_u);
        fprintf(stderr, "m5: spec: the windows' cost at the end, ms: 1 %.2f, 2 %.2f, 4 %.2f; a draft step %.2f\n", e.cw[1], e.cw[2], e.cw[4], e.cdraft);
        greedy = 0;                                          // the loop below writes nothing more
    }
    for (int n = 0; greedy > 0 || n == 0; ++n) {
        if (spec) break;
        const int top = e.logits_host ? std::min(5, nV) : 1; int ix[5];   // the five largest, equal values by the lower index: one pass
        if (!e.logits_host) ix[0] = e.first_choice();        // the card's choice: the logits are not here
        else { int n = 0; const float *h = e.hlogits;
          for (int i = 0; i < nV; ++i) {
              int k = n; while (k > 0 && h[ix[k - 1]] < h[i]) --k;
              if (k >= top) continue;
              for (int m = std::min(n, top - 1); m > k; --m) ix[m] = ix[m - 1];
              ix[k] = i; if (n < top) ++n;
          } }
        printf("after %d tokens: top", e.n_seen); for (int k = 0; k < top; ++k) if (e.logits_host) printf(" %d:%.4f", ix[k], e.hlogits[ix[k]]); else printf(" %d", ix[k]); printf("\n");
        if (n >= greedy) break;
        if (temp > 0) {                                      // a draw (--temp)
            if (!e.logits_host) die("--temp: the logits are not on the host");
            const int k = top_k > 0 ? std::min(top_k, nV) : nV; std::vector<int> c(nV); for (int i = 0; i < nV; ++i) c[i] = i;
            const float *h = e.hlogits; std::partial_sort(c.begin(), c.begin() + k, c.end(), [&](int a, int b) { return h[a] > h[b] || (h[a] == h[b] && a < b); });
            std::vector<double> pr(k); double z = 0; for (int i = 0; i < k; ++i) { pr[i] = exp(((double)h[c[i]] - h[c[0]]) / temp); z += pr[i]; }
            int m = 0; double acc = 0; while (m < k) { acc += pr[m] / z; ++m; if (acc >= top_p) break; }
            double zm = 0; for (int i = 0; i < m; ++i) zm += pr[i];
            uint64_t x = seed + 0x9e3779b97f4a7c15ULL * (uint64_t)(e.n_seen + 1);   // splitmix64 of the seed and the token's index
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL; x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL; x ^= x >> 31;
            const double u = (double)(x >> 11) * 0x1.0p-53 * zm; double cum = 0; int pick = c[m - 1];
            for (int i = 0; i < m; ++i) { cum += pr[i]; if (u < cum) { pick = c[i]; break; } }
            ix[0] = pick;
        }
        out.push_back(ix[0]); at.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - tp).count());
        char sub[32]; snprintf(sub, sizeof sub, "\\gen%03d", n);
        e.forward({out.back()}, dump.empty() ? std::string() : dump + sub, false); wts.push_back({e.wt[0], e.wt[1], e.wt[2], e.wt[3], e.wt[4]});
        if (stop_end && out.back() == 2) break;
    }
    if (!out.empty()) { printf("greedy: "); for (size_t i = 0; i < out.size(); ++i) printf(i ? ",%d" : "%d", out[i]); printf("\n"); }
    const auto t2 = std::chrono::steady_clock::now();
    if (at.size() > 2) { double w = 0; size_t wi = 0; std::vector<double> d; for (size_t i = 1; i < at.size(); ++i) { d.push_back(at[i] - at[i - 1]); if (d.back() > w) { w = d.back(); wi = i; } }
        if (e.attn_check) fprintf(stderr, "m5: attn-check: %lld of %lld token attentions past %d differ from the masked path\n", e.ac_bad, e.ac_n, aTOPK);
        std::sort(d.begin(), d.end()); fprintf(stderr, "m5: between two written tokens: median %.2f ms, the longest %.1f ms (before token %zu); %lld graphs captured in the run, %.0f ms\n", d[d.size() / 2] * 1e3, w * 1e3, wi, e.ncap, e.cap_s * 1e3);
        const double med = d[d.size() / 2]; const double b0 = std::chrono::duration<double>(tp.time_since_epoch()).count();
        for (size_t i = 1; i < at.size(); ++i) if (at[i] - at[i - 1] > 2 * med && i <= wts.size()) { const auto &q = wts[i - 1];   // word i was made by step i - 1
            fprintf(stderr, "m5: a slow word: %zu, %.1f ms, at %.3f s; before the step %.2f, embedding %.2f, launching %.2f, waiting for the head %.2f, for the rest %.2f, after %.2f ms\n", i, (at[i] - at[i - 1]) * 1e3, at[i],
                (q[0] - b0 - at[i - 1]) * 1e3, (q[1] - q[0]) * 1e3, (q[2] - q[1]) * 1e3, (q[3] - q[2]) * 1e3, (q[4] - q[3]) * 1e3, (b0 + at[i] - q[4]) * 1e3); } }
    if (at.size() > 1) fprintf(stderr, "m5: prompt of %d tokens in %.3f s (%.2f tokens/s); first token %.3f s after start; then %d tokens in %.3f s (%.3f tokens/s)\n", (int)prompt.size(),
        std::chrono::duration<double>(tp - t1).count(), prompt.size() / std::chrono::duration<double>(tp - t1).count(), std::chrono::duration<double>(tp - t0).count() + at[0], (int)at.size() - 1, at.back() - at[0], (at.size() - 1) / (at.back() - at[0]));
    if (e.pick_check) fprintf(stderr, "m5: the card's choice of experts beside the host's: %lld layers of positions, %lld with another expert or order, %lld with the same experts and another score (the exp; largest relative difference %.3g), %lld with the same scores and another weight (the sum; largest relative difference of a weight %.3g)\n", e.pick_n, e.pick_bad_ix, e.pick_bad_s, e.pick_max_s, e.pick_bad_w, e.pick_max_w);
    if (e.timing) { static const char *nm[Engine::T_N] = {"gdp, out and write", "gdp, six products in", "gdp, state", "attention", "dense ffn", "router and projections", "experts to the card", "expert products, in", "expert products, out", "shared expert", "head", "rest"}; double all = 0; for (const double v : e.tsum) all += v;
        for (int c = 0; c < Engine::T_N; ++c) fprintf(stderr, "m5: %-24s %8.3f s  %5.1f %%  %7.2f ms a token\n", nm[c], e.tsum[c], 100 * e.tsum[c] / all, 1e3 * e.tsum[c] / e.n_seen); }
    e.use_write(); e.place_check_all(); e.gdp_record_write(); e.router_record_write();
    if (rrec_d) {
        CK(cudaDeviceSynchronize()); unsigned long long n = 0; CK(cudaMemcpyFromSymbol(&n, g_rrec_n, sizeof n)); n = std::min(n, rrec_cap); std::vector<int> h(n); if (n) CK(cudaMemcpy(h.data(), rrec_d, n * sizeof(int), cudaMemcpyDeviceToHost));
        FILE *f = fopen(rrec_file.c_str(), "wb"); if (!f) die("--route-record: cannot write %s", rrec_file.c_str()); fwrite(h.data(), sizeof(int), n, f); fclose(f);
        fprintf(stderr, "m5: --route-record: %llu entries to %s%s\n", n, rrec_file.c_str(), n + 41 > rrec_cap ? " (FULL: the record stops early)" : "");
    }
    if (!out.empty() && e.ehit + e.emiss > hit_p + miss_p) fprintf(stderr, "m5: the written tokens, by the host: %lld experts chosen, %lld brought to the card (%.2f a token)\n", e.ehit + e.emiss - hit_p - miss_p, e.emiss - miss_p, (double)(e.emiss - miss_p) / out.size());
    if (e.nfork) fprintf(stderr, "m5: %lld layers of experts issued on the side stream\n", e.nfork);
    if (e.nseam) fprintf(stderr, "m5: the places crossed between the card and the host %lld times, %.0f us each\n", e.nseam, 1e6 * e.tseam / e.nseam);
    if (e.card_on) fprintf(stderr, "m5: experts, by the card: %lld chosen, %lld brought to the card (%.1f %%), in %lld layers of rounds\n", e.cstat[3], e.cstat[1], 100.0 * e.cstat[1] / std::max(e.cstat[3], 1LL), e.cstat[2]);
    if (e.ehit + e.emiss) fprintf(stderr, "m5: experts: %lld chosen, %lld brought to the card (%.1f %%)\n", e.ehit + e.emiss, e.emiss, 100.0 * e.emiss / (e.ehit + e.emiss));
    if (e.htime) {
        long long n = 0, lay = 0; for (int i = 0; i < 64; ++i) { n += e.hmiss[i]; lay += i * e.hmiss[i]; }
        fprintf(stderr, "m5: tokens by layers that brought an expert:"); for (int i = 0; i < 64; ++i) if (e.hmiss[i]) fprintf(stderr, " %d:%lld", i, e.hmiss[i]);
        fprintf(stderr, "\nm5: %lld tokens, %.1f %% without any, %.2f layers a token on average\n", n, 100.0 * e.hmiss[0] / n, (double)lay / n);
        fprintf(stderr, "m5: host, ms a token: %.2f in all; waiting for a router's logits %.2f, choosing and placing %.2f, bringing experts %.2f\n",
                1e3 * e.hsum[3] / n, 1e3 * e.hsum[0] / n, 1e3 * e.hsum[1] / n, 1e3 * e.hsum[2] / n);
        fprintf(stderr, "m5: host, ms a token: launching graphs %.2f (%.1f a token, %.1f us each)\n", 1e3 * e.hsum[4] / n, (double)e.hlaunch / n, 1e6 * e.hsum[4] / std::max(1LL, e.hlaunch));
    }
    if (e.split_refill) fprintf(stderr, "m5: split refill sites %d\n",e.half_sites);
    if (e.prefill_side) fprintf(stderr, "m5: wide text forks %d\n", e.prefill_forks);
    if (e.nbatched) fprintf(stderr, "m5: %lld positions were read in batches\n", e.nbatched);
    fprintf(stderr, "m5: loaded in %.1f s, %d tokens in %.1f s\n", std::chrono::duration<double>(t1 - t0).count(), e.n_seen, std::chrono::duration<double>(t2 - t1).count());
    return 0;
}
#endif
