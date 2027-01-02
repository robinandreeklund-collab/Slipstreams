// Slipstream, engine v1 for Qwen3.5 (MLX affine 4-bit) on sm_120. The model dimensions are compile-time
// constants (-D macros, see below); the defaults are Qwen3.5-2B.
// v1 = v0 + a quantized matvec that splits K across threads (full occupancy), residual+norm and the MLP
// activation fused into the matvec's input stage, a parallel Gated DeltaNet kernel, a device-side position
// counter, and CUDA Graph replay of the decode step. Shapes are baked in.
// The decode loop lives on the GPU: argmax writes the next token straight into the embed kernel's input,
// the host enqueues every step and reads the tokens only after the last one.
#include <cuda_runtime.h>
// Programmatic launch: a kernel waits for the one before it and then releases the next, whose blocks are placed while this one
// runs. Nothing at all in a graph with ordinary edges; pdl_graph turns them. sm_90 and later have the instructions.
#ifndef PDL_WAIT
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 900
#define PDL_WAIT() do { asm volatile("griddepcontrol.wait;" ::: "memory"); unsigned sms_; asm("mov.u32 %0, %%nsmid;" : "=r"(sms_)); if (gridDim.x * gridDim.y * gridDim.z <= sms_) asm volatile("griddepcontrol.launch_dependents;"); } while (0)
#else
#define PDL_WAIT()
#endif
#endif
#include <cstring>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <set>
#include <tuple>
#include <map>
#include <string>
#include <vector>

// First statement of every kernel in the decode chain: wait for the previous kernel's results, then let the
// next kernel launch early. Triggering only after the wait keeps a single successor resident; triggering first
// lets the whole chain pile up on the SMs (measured: 1010 -> 1340 us per step). No-ops without the PDL attribute.
// Programmatic dependent launch is an sm_90 feature: ptxas rejects griddepcontrol below it, and 445 errors out of
// one build of serve.cu for sm_86 were this one line. Below sm_90 the macro compiles to nothing, which is correct
// and slower - the intrinsics only wait for a predecessor the launch attribute nominated, and without the attribute
// the stream's own ordering already guarantees what they would have waited for. The host side matches: pdl is
// turned off for a card whose major version is under 9, so the attribute is never attached where it cannot work.
// -DNO_PDL removes the intrinsics from every kernel, which is the third arm of the measurement in
// bench/results/pdl-on-v2.txt: ENGINE_PDL=1 and the macro gone are two different numbers against one baseline, and
// if both land inside the noise then the step is insensitive either way, which answers whether the macro should
// stay. A plain -DPDL_SYNC= cannot do this - the definition below would redefine it straight back.
#if defined(NO_PDL) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 900)
#define PDL_SYNC
#else
#define PDL_SYNC cudaGridDependencySynchronize(); cudaTriggerProgrammaticLaunchCompletion();
#endif

// Model dimensions. The defaults are Qwen3.5-2B; engine/pack.py writes the flags for a model to dims.txt
// (Qwen3.5-9B: -DM_H=4096 -DM_LAYERS=32 -DM_INTER=12288 -DM_KH=16 -DM_VH=32 -DM_QH=16 -DM_KVH=4 -DM_UNTIED_HEAD=1).
#ifndef M_H
#define M_H 2048            // hidden size
#endif
#ifndef M_LAYERS
#define M_LAYERS 24         // layers (3 DeltaNet + 1 attention, repeated)
#endif
#ifndef M_INTER
#define M_INTER 6144        // MLP width
#endif
#ifndef M_KH
#define M_KH 16             // DeltaNet key heads
#endif
#ifndef M_VH
#define M_VH 16             // DeltaNet value heads (a multiple of M_KH)
#endif
#ifndef M_QH
#define M_QH 8              // attention query heads
#endif
#ifndef M_KVH
#define M_KVH 2             // attention key/value heads
#endif
#ifndef M_UNTIED_HEAD
#define M_UNTIED_HEAD 0     // 1: the output head is a matrix of its own ("head" in the weight stream), 0: the embedding
#endif
// A captured graph's edges between two kernels made programmatic (V2_PDL=0: left as they are). Every kernel of it must begin with
// PDL_WAIT or PDL_SYNC, also on the way to an early return, and before it reads what the kernel before wrote. Only for few
// streams and small matrices: 2B, one stream, 933 -> 867 us a step, 16 streams 1,298 -> 1,289, 32 slower; 9B gains nothing.
static void pdl_graph(cudaGraph_t g, int cols) {
    static const int most = getenv("V2_PDL") ? atoi(getenv("V2_PDL")) : M_H <= 2048 ? 16 : 0;   // streams at most
    if (cols > most) return;
    static const bool can = [] { int d; cudaDeviceProp pr; return cudaGetDevice(&d) == cudaSuccess && cudaGetDeviceProperties(&pr, d) == cudaSuccess && pr.major >= 9; }(); if (!can) return;
    size_t n = 0; if (cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &n) != cudaSuccess) return;
    std::vector<cudaGraphNode_t> f(n), t(n), rf, rt; std::vector<cudaGraphEdgeData> d(n), od, pd; cudaGraphGetEdges(g, f.data(), t.data(), d.data(), &n);
    cudaGraphEdgeData p = {}; p.from_port = cudaGraphKernelNodePortProgrammatic; p.type = cudaGraphDependencyTypeProgrammatic;
    for (size_t i = 0; i < n; ++i) {
        cudaGraphNodeType a, b; cudaGraphNodeGetType(f[i], &a); cudaGraphNodeGetType(t[i], &b);
        if (a == cudaGraphNodeTypeKernel && b == cudaGraphNodeTypeKernel && !d[i].type && !d[i].from_port) { rf.push_back(f[i]); rt.push_back(t[i]); od.push_back(d[i]); pd.push_back(p); }
    }
    if (rf.empty()) return;
    if (cudaGraphRemoveDependencies(g, rf.data(), rt.data(), od.data(), rf.size()) != cudaSuccess || cudaGraphAddDependencies(g, rf.data(), rt.data(), pd.data(), rf.size()) != cudaSuccess) { fprintf(stderr, "pdl_graph: the graph's edges could not be changed\n"); exit(1); }
}

constexpr int H = M_H, V = 248320, LAYERS = M_LAYERS, INTER = M_INTER;
// DeltaNet: KH key heads (q and k), LH value heads = heads of the recurrent state; key head h / VPK serves value
// head h. conv columns: [q KH x LD | k KH x LD | v LH x LD].
constexpr int KH = M_KH, LH = M_VH, LD = 128, VPK = LH / KH, CONV = (2 * KH + LH) * LD;
constexpr int QH = M_QH, KVH = M_KVH, HD = 256, ROT = 64;
// Merged input projections: DeltaNet [qkv CONV | z H | a LH | b LH], attention [q/gate QH x 2 HD | k | v].
constexpr int N_IN = CONV + LH * LD + 2 * LH, N_QKV = (2 * QH + 2 * KVH) * HD, N_GU = 2 * INTER;
constexpr int OFF_A = CONV + LH * LD, OFF_B = OFF_A + LH;   // a and b inside the DeltaNet projection
constexpr float EPS = 1e-6f;
static_assert(LH * LD == H && QH * HD == H, "the value heads and the query heads must each span the hidden size");
static_assert(LH % KH == 0 && QH % KVH == 0 && (QH / KVH) % 4 == 0, "head grouping");
static_assert(LH <= 32, "k_qmv2 MODE 3 keeps one norm per value head in aux[32]");
static_assert(H % 256 == 0 && INTER % 256 == 0 && (H & (H - 1)) == 0, "group, float4 and slice layout; inv_rms needs a power of two");
static_assert(N_IN % 4 == 0 && N_QKV % 4 == 0, "four-row matvec: rows in quads, 16-byte aligned planes");

constexpr int NMV = 4 * LAYERS;                              // matvecs per step before the head; the head's chunks carry mv = NMV
constexpr int PROG_MUL = NMV < 128 ? 128 : 2 * NMV;          // progress word = position * PROG_MUL + matvecs started (1 .. NMV)
// Layout of the per-stream int block st: 0 position, 1 output index, 2 progress word, 3-6 conveyor statistics,
// ST_LATE + m chunks of matvec m skipped as too late, ST_WAIT + m chunks that waited. v1 allocates ST_N ints
// (engine v2 keeps its own blocks of 256 per stream and never runs the conveyor on them).
constexpr int ST_LATE = 8, ST_WAIT = ST_LATE + NMV + 4, ST_N = ST_WAIT + NMV + 1 > 256 ? ST_WAIT + NMV + 1 : 256;

__device__ __forceinline__ float bf16r(float x) {            // round to nearest bf16, ties to even
    unsigned u = __float_as_uint(x);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return __uint_as_float(u);
}
__device__ __forceinline__ float bf16v(uint16_t b) { return __uint_as_float(((unsigned)b) << 16); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// Sum over the block (blockDim a power of two). Every thread gets the same result.
__device__ float block_sum(float v, float *red) {
    red[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    float r = red[0];
    __syncthreads();
    return r;
}
__device__ float block_max(float v, float *red) {
    red[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    float r = red[0];
    __syncthreads();
    return r;
}

__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float sum8(float v) {            // sum over the 8 lanes that share lane / 8
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 4);
    return v;
}

// h = dequantized embedding row of token tok[0].
__global__ void k_embed(const uint32_t *W, const uint16_t *S, const uint16_t *B, const int *tok, float *h) { PDL_WAIT();
    PDL_SYNC
    tok += blockIdx.x; h += (size_t)blockIdx.x * H;         // one block per stream (engine v2)
    const size_t n = (size_t)tok[0];
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        uint32_t w = W[(size_t)(d >> 3) * V + n];
        float code = (float)((w >> (4 * (d & 7))) & 15u);
        h[d] = bf16r(fmaf(bf16v(S[(size_t)(d >> 6) * V + n]), code, bf16v(B[(size_t)(d >> 6) * V + n])));
    }
}

// y = W x for affine 4-bit W [N][K], group 64. One thread per output row; words and tables are stored transposed.
template <int K>
__global__ void k_qmv(const uint32_t *W, const uint16_t *S, const uint16_t *B, const float *x, float *y, int N) { PDL_WAIT();
    __shared__ float xs[K];
    __shared__ float gs[K / 64];
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    for (int g = threadIdx.x; g < K / 64; g += blockDim.x) {
        float s = 0;
        for (int i = 0; i < 64; ++i) s += xs[g * 64 + i];
        gs[g] = s;
    }
    __syncthreads();
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float acc = 0;
    for (int g = 0; g < K / 64; ++g) {
        float p = 0;
        for (int j = 0; j < 8; ++j) {
            const uint32_t w = W[(size_t)(g * 8 + j) * N + n];
            const float *xx = &xs[g * 64 + j * 8];
            for (int s = 0; s < 8; ++s) p = fmaf((float)((w >> (4 * s)) & 15u), xx[s], p);
        }
        acc = fmaf(bf16v(S[(size_t)g * N + n]), p, acc);
        acc = fmaf(bf16v(B[(size_t)g * N + n]), gs[g], acc);
    }
    y[n] = bf16r(acc);
}

// Head: logits = E * norm(h + r), one thread per vocabulary row (already at the bandwidth floor). Logits are not
// stored: every block reduces its 256 rows to (best, index, second best) for the final argmax.
struct Top { float v; int i; float s; };
__device__ __forceinline__ void top_merge(Top &a, const Top &b) {
    if (b.v > a.v || (b.v == a.v && b.i < a.i)) { a.s = fmaxf(a.v, b.s); a.v = b.v; a.i = b.i; } else a.s = fmaxf(a.s, b.v);
}
// The pick as a token. Where no logit is a number nothing wins and the index is still the one the search started from;
// it addresses the embedding in the next step, so it must not leave the card as it is. A server asks for a word of the host's
// memory that tells it so (lost_word): a reply that goes on from there is nothing the model wrote.
#ifndef LOST_AT
#define LOST_AT -1                                           // a token that counts as lost, to try the servers' way out
#endif
__device__ int *lostp = nullptr;
__device__ __forceinline__ int picked(int i) { if (i != 0x7fffffff && (LOST_AT < 0 || i != LOST_AT)) return i; if (lostp) *(volatile int *)lostp = 1; return 0; }
volatile int *lost_word() {
    static int *host = nullptr; if (host) return host; int *dev = nullptr;
    if (cudaHostAlloc(&host, 64, cudaHostAllocMapped) != cudaSuccess || cudaHostGetDevicePointer(&dev, host, 0) != cudaSuccess) { fprintf(stderr, "no host memory for the word of lost picks\n"); exit(1); }
    *host = 0; if (cudaMemcpyToSymbol(lostp, &dev, sizeof dev) != cudaSuccess) { fprintf(stderr, "the word of lost picks did not reach the card\n"); exit(1); } return host;
}
// The matrix has N rows ([K/8][N] layout); map (optional) turns a row into its token id, which is how the same
// kernel serves a compact "hot vocabulary" matrix. snap (optional, two buffers of H) receives the normalized
// input, indexed by position parity; with direct = 1 the kernel instead reads the snapshot the previous step
// stored there, which is what the background verification of a speculative hot head runs on.
__global__ void k_head(const uint32_t *W, const uint16_t *S, const uint16_t *B, const float *h, const float *r,
                       const float *w, Top *blk, int N, const int *map, float *snap, int direct, const int *st) { PDL_WAIT();
    PDL_SYNC
    __shared__ float xs[H];
    __shared__ float gs[H / 64];
    __shared__ float red[256];
    const int V = N;
    if (direct) {
        const float *src = snap + ((st[0] + 1) & 1) * H;
        for (int i = threadIdx.x; i < H; i += 256) xs[i] = src[i];
    } else {
        float ss = 0;
        for (int i = threadIdx.x; i < H; i += 256) { const float v = bf16r(h[i] + r[i]); xs[i] = v; ss = fmaf(v, v, ss); }
        const float inv = 1.0f / sqrtf(block_sum(ss, red) / H + EPS);
        float *dst = snap ? snap + (st[0] & 1) * H : nullptr;
        for (int i = threadIdx.x; i < H; i += 256) {
            xs[i] = bf16r(w[i] * (xs[i] * inv));
            if (dst && blockIdx.x == 0) dst[i] = xs[i];
        }
    }
    __syncthreads();
    for (int g = threadIdx.x; g < H / 64; g += 256) {
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (int i = 0; i < 64; i += 4) { s0 += xs[g * 64 + i]; s1 += xs[g * 64 + i + 1]; s2 += xs[g * 64 + i + 2]; s3 += xs[g * 64 + i + 3]; }
        gs[g] = (s0 + s1) + (s2 + s3);
    }
    __syncthreads();
    // A grid smaller than the matrix makes every thread loop over several rows: a throttled head that leaves
    // SM thread slots to other kernels.
    Top t = {-INFINITY, 0x7fffffff, -INFINITY};
    for (int n = blockIdx.x * 256 + threadIdx.x; n < V; n += gridDim.x * 256) {
    float acc = 0;
    for (int g = 0; g < H / 64; ++g) {
        float p0 = 0, p1 = 0, p2 = 0, p3 = 0;
        for (int j = 0; j < 8; ++j) {
            const uint32_t wd = W[(size_t)(g * 8 + j) * V + n];
            const float *xx = &xs[g * 64 + j * 8];
            p0 = fmaf((float)(wd & 15u), xx[0], p0);
            p1 = fmaf((float)((wd >> 4) & 15u), xx[1], p1);
            p2 = fmaf((float)((wd >> 8) & 15u), xx[2], p2);
            p3 = fmaf((float)((wd >> 12) & 15u), xx[3], p3);
            p0 = fmaf((float)((wd >> 16) & 15u), xx[4], p0);
            p1 = fmaf((float)((wd >> 20) & 15u), xx[5], p1);
            p2 = fmaf((float)((wd >> 24) & 15u), xx[6], p2);
            p3 = fmaf((float)(wd >> 28), xx[7], p3);
        }
        acc = fmaf(bf16v(S[(size_t)g * V + n]), (p0 + p1) + (p2 + p3), acc);
        acc = fmaf(bf16v(B[(size_t)g * V + n]), gs[g], acc);
    }
    const Top one = {acc, map ? map[n] : n, -INFINITY};      // logits stay fp32: rounding them to bf16 creates ties
    top_merge(t, one);
    }
    __shared__ Top wt[8];
    for (int o = 16; o > 0; o >>= 1) {
        Top u = {__shfl_xor_sync(0xffffffffu, t.v, o), __shfl_xor_sync(0xffffffffu, t.i, o), __shfl_xor_sync(0xffffffffu, t.s, o)};
        top_merge(t, u);
    }
    if ((threadIdx.x & 31) == 0) wt[threadIdx.x >> 5] = t;
    __syncthreads();
    if (threadIdx.x == 0) { for (int i = 1; i < 8; ++i) top_merge(t, wt[i]); blk[blockIdx.x] = t; }
}

// Compact copy of selected rows of a [rows][n_src] matrix: dst[row][j] = src[row][map[j]].
template <class T>
__global__ void k_gather(const T *src, int n_src, const int *map, int n_dst, int rows, T *dst) { PDL_WAIT();
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * n_dst) return;
    const int row = (int)(i / n_dst), j = (int)(i % n_dst);
    dst[i] = src[(size_t)row * n_src + map[j]];
}

// Final argmax over the head's per-block results (lowest index on ties). Writes the next token to tok[0] and
// out[step], the best-vs-second logit margin to margin[step], and advances the position.
__global__ void k_argmax2(const Top *blk, int nblk, int *tok, int *out, float *margin, int *st) { PDL_WAIT();
    PDL_SYNC
    __shared__ Top red[32];
    Top t = {-INFINITY, 0x7fffffff, -INFINITY};
    if ((int)threadIdx.x < nblk) t = blk[threadIdx.x];
    for (int o = 16; o > 0; o >>= 1) {                       // (best, lowest index, second best) is order-independent
        Top u = {__shfl_xor_sync(0xffffffffu, t.v, o), __shfl_xor_sync(0xffffffffu, t.i, o), __shfl_xor_sync(0xffffffffu, t.s, o)};
        top_merge(t, u);
    }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = t;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 1; i < 32; ++i) top_merge(t, red[i]);
        const int step = st[1]; t.i = picked(t.i); tok[0] = t.i; out[step] = t.i; margin[step] = t.v - t.s; st[1] = step + 1; st[0] += 1;
    }
}

// Gated DeltaNet state update, GDB blocks of 512 threads per head (1024-thread blocks have too few registers for
// the loads held in flight): a warp owns one state row (32 lanes x 4 floats,
// one 128-byte read). What the kernel costs is memory round trips, not arithmetic (bench/results/gdn-breakdown.txt),
// so every load is issued at the start and none depends on another: the conv history is [column][4 slots], read
// whole (the slot of this step is picked in registers, and written without ever being one of the three used),
// warp 0 / warp 1 produce the normalized q / k (4 columns per lane), every warp its own v, and a single barrier
// separates that from the state update. Writes y (bf16); the output norm is fused into the following matvec
// (MODE 3). proj: [qkv CONV | z H | a LH | b LH]. With more value heads than key heads (VPK > 1) the blocks of
// VPK consecutive value heads compute the same q and k; only the first of them stores the conv history.
const int GDB = 8;
__device__ __forceinline__ float gdn_conv(const float4 r, const float4 c, const float cur, const int pos) {
    const float a[4] = {r.x, r.y, r.z, r.w};
    float acc = c.x * a[(pos + 1) & 3];
    acc = fmaf(c.y, a[(pos + 2) & 3], acc);
    acc = fmaf(c.z, a[(pos + 3) & 3], acc);
    acc = fmaf(c.w, cur, acc);
    return silu(acc);
}
__global__ void k_gdn4(const float *proj, const float4 *convw, float4 *ring, const float *a_log, const float *dt_bias,
                       float *S, float *y, float *sz, const int *st) { PDL_WAIT();
    PDL_SYNC
    __shared__ float qk[2][LD], gb[2];
    const int sb = blockIdx.x / (LH * GDB), bx = blockIdx.x % (LH * GDB);   // stream dimension (engine v2): buffers are [stream][...]
    proj += (size_t)sb * N_IN; ring += (size_t)sb * CONV; S += (size_t)sb * LH * LD * LD; y += (size_t)sb * H; sz += (size_t)sb * H; st += (size_t)sb * 256;
    const int h = bx / GDB, qd = bx % GDB, t = threadIdx.x, w = t >> 5, lane = t & 31;
    const int dv = qd * (LD / GDB) + w;
    // Loads, all independent. The state row comes from DRAM (the weight stream evicts it every step).
    float4 *row = (float4 *)(S + ((size_t)h * LD + dv) * LD) + lane;
    float4 rv = *row;
    const int pos = st[0];
    const float sp = proj[OFF_A + h] + dt_bias[h], al = a_log[h], bp = proj[OFF_B + h];
    const int cv = (2 * KH + h) * LD + dv;
    const float curv = proj[cv]; const float4 rgv = ring[cv], cwv = convw[cv];
    const int cq = ((w & 1) * KH + h / VPK) * LD + lane * 4; // warps 0 and 1: columns of q and k (of the key head)
    float4 pq = make_float4(0.f, 0.f, 0.f, 0.f), rg[4], cw[4];
    if (w < 2) {
        pq = *(const float4 *)(proj + cq);
        #pragma unroll
        for (int j = 0; j < 4; ++j) { rg[j] = ring[cq + j]; cw[j] = convw[cq + j]; }
    }
    if (qd == 0 && t >= 3 * LD && t < 4 * LD) sz[h * LD + t - 3 * LD] = silu(proj[CONV + h * LD + t - 3 * LD]);   // z gate for the output norm
    const float vd = gdn_conv(rgv, cwv, curv, pos);
    if (lane == 0) ((float *)ring)[cv * 4 + (pos & 3)] = curv;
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
            qk[w][lane * 4 + j] = w == 0 ? bf16r(v[j] * inv * (1.0f / LD)) : bf16r(v[j] * inv * 0.08838834764831845f);   // 1/sqrt(128)
    }
    if (w == 2) {                                            // decay and write strength: once per block, not per thread
        const float gv = expf(-expf(al) * (fmaxf(sp, 0.0f) + log1pf(expf(-fabsf(sp)))));
        const float bv = bf16r(sigm(bp));
        if (lane == 0) { gb[0] = gv; gb[1] = bv; }
    }
    __syncthreads();
    const float g = gb[0], beta = gb[1];
    const float *q4 = qk[0] + lane * 4, *k4 = qk[1] + lane * 4;
    rv.x *= g; rv.y *= g; rv.z *= g; rv.w *= g;
    float kv = rv.x * k4[0];
    kv = fmaf(rv.y, k4[1], kv); kv = fmaf(rv.z, k4[2], kv); kv = fmaf(rv.w, k4[3], kv);
    kv = warp_sum(kv);
    const float delta = (bf16r(vd) - kv) * beta;
    rv.x = fmaf(k4[0], delta, rv.x); rv.y = fmaf(k4[1], delta, rv.y); rv.z = fmaf(k4[2], delta, rv.z); rv.w = fmaf(k4[3], delta, rv.w);
    *row = rv;
    float yv = rv.x * q4[0];
    yv = fmaf(rv.y, q4[1], yv); yv = fmaf(rv.z, q4[2], yv); yv = fmaf(rv.w, q4[3], yv);
    yv = warp_sum(yv);
    if (lane == 0) y[h * LD + dv] = bf16r(yv);
}

// Block reductions with two barriers instead of one per tree level. block_sum_fast adds in exactly the order of
// block_sum over 32 * nw threads (strides nw*16 ... 32 across warps, then 16 ... 1 inside warp 0), so results
// are bit-identical; values of threads beyond 32 * nw must be zero.
__device__ __forceinline__ float block_sum_fast(float v, float *red, int nw) {
    red[threadIdx.x] = v;
    __syncthreads();
    if (threadIdx.x < 32) {
        float a[32];
        for (int w = 0; w < nw; ++w) a[w] = red[threadIdx.x + 32 * w];
        for (int st = nw / 2; st > 0; st >>= 1)
            for (int w = 0; w < st; ++w) a[w] += a[w + st];
        float c = a[0];
        for (int o = 16; o > 0; o >>= 1) c += __shfl_down_sync(0xffffffffu, c, o);
        if (threadIdx.x == 0) red[0] = c;
    }
    __syncthreads();
    const float r = red[0];
    __syncthreads();
    return r;
}
__device__ __forceinline__ float block_max_fast(float v, float *red) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
    __syncthreads();
    float m = red[0];
    for (int i = 1; i < (int)blockDim.x / 32; ++i) m = fmaxf(m, red[i]);
    __syncthreads();
    return m;
}

// Attention for one token in a single kernel: head norms and rotation for the query head and its key head, cache
// write, scores over positions 0..pos, softmax, value mix and output gate. One block of 1024 threads per query
// head. The key and value of the current position are used from shared memory, because the block that writes
// them to the cache (the first query head of each key head) runs concurrently.
// proj: [q/gate QH x 512 | k KVH x 256 | v KVH x 256].
__global__ void k_attn3(const float *proj, const float *qnw, const float *knw, const float *cs_all, const float *sn_all,
                        float *Kc, float *Vc, float *sc, float *mix, const int *st, int ctx) { PDL_WAIT();
    PDL_SYNC
    __shared__ float red[1024], tq[HD], tk[HD];
    __shared__ __align__(16) float q[HD], kl[HD], vl[HD];
    __shared__ float4 part[16 * 64];
    const int h = blockIdx.x, t = threadIdx.x, pos = st[0], T = pos + 1, kvh = h / (QH / KVH);
    {
        const float xq = t < HD ? proj[h * 512 + t] : 0.0f, xk = t < HD ? proj[QH * 512 + kvh * HD + t] : 0.0f;
        const float invq = 1.0f / sqrtf(block_sum_fast(xq * xq, red, HD / 32) / HD + 1e-6f);
        const float invk = 1.0f / sqrtf(block_sum_fast(xk * xk, red, HD / 32) / HD + 1e-6f);
        if (t < HD) { tq[t] = bf16r(qnw[t] * (xq * invq)); tk[t] = bf16r(knw[t] * (xk * invk)); }
        __syncthreads();
        if (t < HD) {
            const float *cs = cs_all + (size_t)pos * 32, *sn = sn_all + (size_t)pos * 32;
            float oq = tq[t], ok = tk[t];
            if (t < ROT / 2) {
                oq = bf16r(tq[t] * cs[t] - tq[t + ROT / 2] * sn[t]);
                ok = bf16r(tk[t] * cs[t] - tk[t + ROT / 2] * sn[t]);
            } else if (t < ROT) {
                oq = bf16r(tq[t] * cs[t - ROT / 2] + tq[t - ROT / 2] * sn[t - ROT / 2]);
                ok = bf16r(tk[t] * cs[t - ROT / 2] + tk[t - ROT / 2] * sn[t - ROT / 2]);
            }
            const float v = proj[QH * 512 + KVH * HD + kvh * HD + t];
            q[t] = oq; kl[t] = ok; vl[t] = v;
            if (h % (QH / KVH) == 0) {
                const size_t at = ((size_t)kvh * ctx + pos) * HD + t;
                Kc[at] = ok; Vc[at] = v;
            }
        }
        __syncthreads();
    }
    const float4 *K = (const float4 *)(Kc + (size_t)kvh * ctx * HD);
    const float4 *Vv = (const float4 *)(Vc + (size_t)kvh * ctx * HD);
    float *s = sc + (size_t)h * ctx;
    float mx = -INFINITY;
    {
        // Every thread runs the same number of iterations, so the warp shuffles below always see all 32 lanes.
        const int slot = t >> 2, c = t & 3;
        for (int base = 0; base < T; base += 256) {
            const int p = base + slot;
            const bool valid = p < T;
            float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
            if (valid) {
                const float4 *kk = (p == pos ? (const float4 *)kl : K + (size_t)p * 64) + c * 16;
                const float *qq = q + c * 64;
                #pragma unroll 4
                for (int i = 0; i < 16; ++i) {         // limited unroll: 1024 threads allow at most 64 registers each
                    const float4 k = kk[i];
                    d0 = fmaf(qq[4 * i], k.x, d0); d1 = fmaf(qq[4 * i + 1], k.y, d1); d2 = fmaf(qq[4 * i + 2], k.z, d2); d3 = fmaf(qq[4 * i + 3], k.w, d3);
                }
            }
            float d = (d0 + d1) + (d2 + d3);
            d += __shfl_xor_sync(0xffffffffu, d, 1);
            d += __shfl_xor_sync(0xffffffffu, d, 2);
            d *= 0.0625f;
            if (valid) { if (c == 0) s[p] = d; mx = fmaxf(mx, d); }
        }
    }
    mx = block_max_fast(mx, red);
    float l = 0;
    for (int p = t; p < T; p += 1024) { const float w = expf(s[p] - mx); s[p] = w; l += w; }
    l = block_sum_fast(l, red, 32);
    {
        const int d4 = t & 63, ps = t >> 6;
        float4 o = {0, 0, 0, 0};
        for (int p = ps; p < T; p += 16) {
            const float w = s[p];
            const float4 v = p == pos ? ((const float4 *)vl)[d4] : Vv[(size_t)p * 64 + d4];
            o.x = fmaf(w, v.x, o.x); o.y = fmaf(w, v.y, o.y); o.z = fmaf(w, v.z, o.z); o.w = fmaf(w, v.w, o.w);
        }
        part[ps * 64 + d4] = o;
    }
    __syncthreads();
    if (t < 64) {
        float4 o = part[t];
        for (int i = 1; i < 16; ++i) { const float4 u = part[i * 64 + t]; o.x += u.x; o.y += u.y; o.z += u.z; o.w += u.w; }
        const float *gate = proj + h * 512 + HD + t * 4;
        float *m = mix + h * HD + t * 4;
        m[0] = bf16r(bf16r(o.x / l) * sigm(gate[0])); m[1] = bf16r(bf16r(o.y / l) * sigm(gate[1]));
        m[2] = bf16r(bf16r(o.z / l) * sigm(gate[2])); m[3] = bf16r(bf16r(o.w / l) * sigm(gate[3]));
    }
}

// ---------------------------------------------------------------------------------------------------
// Attention, parallel over the context. The cache holds keys and values as bf16 bits (they are bf16 values, so
// nothing is lost and the cache traffic halves). The context is cut into chunks of CH positions.
//   k_attn_x: one block per chunk and group of query heads: head norms + rotation, cache write, scores, softmax
//     weights relative to the chunk's own score maximum, weight sum and weighted value sum. While the context
//     fits in one chunk the block also divides and applies the output gate.
//   k_attn_c: beyond one chunk, merges the chunks (weights rescaled to the overall maximum), divides, gates.
// The step time is now nearly flat in the context length (bench/results/attention-variants.txt: 4000 tokens
// average 874 us/step against 1404 for the single kernel k_attn3). Within a chunk every sum runs in the order
// of k_attn3, so contexts up to CH positions give bit-identical results.
// All loads that do not depend on the previous kernel (cached keys of earlier positions, norm weights, rotation
// table) are issued before the dependency wait, so their latency passes while the previous kernel still runs.
// The position counter is read there too: it was written by the last kernel of the previous step.
constexpr int CH = 128;                                      // positions per chunk
constexpr int QPK = QH / KVH;                                // query heads per key/value head
constexpr int MAXCH = 2048;                                  // chunks k_attn_c can merge
constexpr int CDP = 4;                                       // k_attn_c blocks per query head (16 float4 each)

// proj: [q/gate QH x 512 | k KVH x 256 | v KVH x 256]. HPB = query heads per block (1, 2 or 4): fewer heads per block
// spread the arithmetic of a chunk over more SMs, more heads per block read each cached row fewer times.
// Grid: QH / HPB * (ctx / CH) blocks of 512 threads.
// PF = 1 (prompt ingestion in chunks, engine v2): the columns are positions of one sequence. The cache is that of
// slot st[4], its keys and values for the whole chunk are already there (k_attn_kv), and nothing is written to it.
template <int HPB, int PF = 0>
__global__ void k_attn_x(const float *proj, const float *qnw, const float *knw, const float *cs_all, const float *sn_all,
                         uint16_t *K16, uint16_t *V16, float *mpart, float *lpart, float *opart, float *mix,
                         const int *st, int ctx) { PDL_WAIT();
    constexpr int NS = HPB + 1;                              // norm slots: HPB query heads, then the key head
    constexpr int NE = (NS + 1) / 2;                         // slots per thread: g, g + 2, g + 4
    constexpr int RH = HPB < 2 ? HPB : 2;                    // heads per reduction round
    // Stream dimension (engine v2): the grid may hold the blocks of several streams, each with its own buffers
    // laid out [stream][...]. With one stream sb is 0 and nothing changes.
    const int per = (QH / HPB) * (ctx / CH), sb = blockIdx.x / per, bx = blockIdx.x % per;
    st += (size_t)sb * 256;
    const int csb = PF ? st[4] : sb;
    proj += (size_t)sb * N_IN; K16 += (size_t)csb * KVH * ctx * HD; V16 += (size_t)csb * KVH * ctx * HD;
    mpart += (size_t)sb * QH * (ctx / CH); lpart += (size_t)sb * QH * (ctx / CH); opart += (size_t)sb * QH * (ctx / CH) * HD;
    mix += (size_t)sb * H;
    const int nch = ctx / CH, hb = bx / nch, chunk = bx % nch, t = threadIdx.x;
    const int h0 = hb * HPB, kvh = h0 / QPK;                 // first query head of the block, its key/value head
    const int pos = st[0], T = pos + 1;
    if (chunk * CH > pos) return;
    __shared__ float red[NS * HD], res[NS], lres[HPB], redm[HPB * 16], w[HPB * CH];
    __shared__ __align__(16) float q[HPB * HD];
    __shared__ __align__(16) uint16_t kl16[HD];
    __shared__ float4 part[RH * 16 * 64];
    // Scores use four threads per position (64 dims each); the eight 16-byte reads of a thread's quarter row.
    const int slot = t >> 2, c = t & 3, p = chunk * CH + slot;
    uint4 u[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) u[i] = make_uint4(0, 0, 0, 0);
    if (p < pos) {
        const uint4 *kk = (const uint4 *)(K16 + ((size_t)kvh * ctx + p) * HD + c * 64);
        #pragma unroll
        for (int i = 0; i < 8; ++i) u[i] = kk[i];
    }
    const int g = t >> 8, d = t & 255;
    const int dp = d < ROT / 2 ? d + ROT / 2 : d - ROT / 2;  // rotation partner, used for d < ROT
    const float wq = qnw[d], wk = knw[d];
    float wqp = 0, wkp = 0, csd = 0, snd = 0;
    if (d < ROT) { wqp = qnw[dp]; wkp = knw[dp]; csd = cs_all[(size_t)pos * 32 + (d & 31)]; snd = sn_all[(size_t)pos * 32 + (d & 31)]; }
    PDL_SYNC
    const bool here = chunk == pos / CH;                     // this block holds the current position
    const bool writer = !PF && here && h0 % QPK == 0;        // ... and stores its key and value in the cache
    const bool single = pos < CH;                            // one chunk: finish here
    const float *pk = proj + QH * 512 + kvh * HD, *pv = proj + QH * 512 + KVH * HD + kvh * HD;
    float x[NE], y[NE];
    #pragma unroll
    for (int k = 0; k < NE; ++k) {
        const int sl = g + 2 * k;
        x[k] = 0; y[k] = 0;
        if (sl < NS) {
            const float *src = sl < HPB ? proj + (h0 + sl) * 512 : pk;
            x[k] = src[d];
            if (d < ROT) y[k] = src[dp];
            red[sl * HD + d] = x[k] * x[k];
        }
    }
    if (writer && t < HD) V16[((size_t)kvh * ctx + pos) * HD + t] = (uint16_t)(__float_as_uint(pv[t]) >> 16);
    float4 gate[(HPB + 1) / 2];
    #pragma unroll
    for (int r = 0; r < (HPB + 1) / 2; ++r) gate[r] = make_float4(0, 0, 0, 0);
    if (single && t < RH * 64) {
        #pragma unroll
        for (int r = 0; r < (HPB + 1) / 2; ++r) gate[r] = *(const float4 *)(proj + (h0 + 2 * r + (t >> 6)) * 512 + HD + (t & 63) * 4);
    }
    __syncthreads();
    if (t < NS * 32) {                                       // warp gg sums slot gg in block_sum order over 8 warps
        const int gg = t >> 5, i = t & 31;
        float a[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) a[k] = red[gg * HD + i + 32 * k];
        for (int sp = 4; sp > 0; sp >>= 1)
            for (int k = 0; k < sp; ++k) a[k] += a[k + sp];
        float cc = a[0];
        for (int o = 16; o > 0; o >>= 1) cc += __shfl_down_sync(0xffffffffu, cc, o);
        if (i == 0) res[gg] = cc;
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < NE; ++k) {
        const int sl = g + 2 * k;
        if (sl >= NS) continue;
        const bool key = sl == HPB;
        const float inv = 1.0f / sqrtf(res[sl] / HD + 1e-6f), wn = key ? wk : wq, wnp = key ? wkp : wqp;
        float a = bf16r(wn * (x[k] * inv));
        if (d < ROT) {
            const float bb = bf16r(wnp * (y[k] * inv));
            if (d < ROT / 2) a = bf16r(a * csd - bb * snd); else a = bf16r(a * csd + bb * snd);
        }
        if (!key) q[sl * HD + d] = a;
        else {
            const uint16_t bits = (uint16_t)(__float_as_uint(a) >> 16);
            kl16[d] = bits;
            if (writer) K16[((size_t)kvh * ctx + pos) * HD + d] = bits;
        }
    }
    __syncthreads();
    const bool valid = p < T;
    if (p == pos) {                                          // the row of the current position, from this block
        #pragma unroll
        for (int i = 0; i < 8; ++i) u[i] = ((const uint4 *)kl16)[c * 8 + i];
    }
    float dd[HPB][4];
    #pragma unroll
    for (int h = 0; h < HPB; ++h) dd[h][0] = dd[h][1] = dd[h][2] = dd[h][3] = 0.0f;
    if (valid) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float k0 = bf16v((uint16_t)u[i].x), k1 = bf16v((uint16_t)(u[i].x >> 16)), k2 = bf16v((uint16_t)u[i].y), k3 = bf16v((uint16_t)(u[i].y >> 16));
            const float k4 = bf16v((uint16_t)u[i].z), k5 = bf16v((uint16_t)(u[i].z >> 16)), k6 = bf16v((uint16_t)u[i].w), k7 = bf16v((uint16_t)(u[i].w >> 16));
            #pragma unroll
            for (int h = 0; h < HPB; ++h) {
                const float *qq = q + h * HD + c * 64 + i * 8;
                dd[h][0] = fmaf(qq[0], k0, dd[h][0]); dd[h][1] = fmaf(qq[1], k1, dd[h][1]);
                dd[h][2] = fmaf(qq[2], k2, dd[h][2]); dd[h][3] = fmaf(qq[3], k3, dd[h][3]);
                dd[h][0] = fmaf(qq[4], k4, dd[h][0]); dd[h][1] = fmaf(qq[5], k5, dd[h][1]);
                dd[h][2] = fmaf(qq[6], k6, dd[h][2]); dd[h][3] = fmaf(qq[7], k7, dd[h][3]);
            }
        }
    }
    #pragma unroll
    for (int h = 0; h < HPB; ++h) {
        float v = (dd[h][0] + dd[h][1]) + (dd[h][2] + dd[h][3]);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v = valid ? v * 0.0625f : -INFINITY;                 // exp(-inf - max) = 0 masks the unused positions
        if (c == 0) w[h * CH + slot] = v;
        for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
        if ((t & 31) == 0) redm[h * 16 + (t >> 5)] = v;
    }
    // Values: thread (ps, d4) owns position slices ps and ps + 8 (of 16) for one float4 of dims. All 16 reads are
    // issued here, before the softmax barriers. The current position's value comes straight from proj, because
    // another block may be the one that stores it in the cache.
    const int d4 = t & 63, ps = t >> 6;
    uint2 uv[16];
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int pp = chunk * CH + ps + 8 * k;
        uv[k] = make_uint2(0, 0);
        if (pp < pos) uv[k] = *(const uint2 *)(V16 + ((size_t)kvh * ctx + pp) * HD + d4 * 4);
        else if (pp == pos) {
            const float4 f = *(const float4 *)(pv + d4 * 4);
            uv[k] = make_uint2((__float_as_uint(f.x) >> 16) | (__float_as_uint(f.y) & 0xffff0000u),
                               (__float_as_uint(f.z) >> 16) | (__float_as_uint(f.w) & 0xffff0000u));
        }
    }
    __syncthreads();
    for (int e = t; e < HPB * CH; e += 512) {
        const int hq = e >> 7;
        float mx = redm[hq * 16];
        #pragma unroll
        for (int i = 1; i < 16; ++i) mx = fmaxf(mx, redm[hq * 16 + i]);
        w[e] = expf(w[e] - mx);
        if ((e & 127) == 0) mpart[(h0 + hq) * nch + chunk] = mx;
    }
    __syncthreads();
    if ((t & 127) < 32 && (t >> 7) < HPB) {                  // weight sum per head, block_sum order
        const int hq = t >> 7, i = t & 31;
        const float *e = w + hq * CH;
        float cc = (e[i] + e[i + 64]) + (e[i + 32] + e[i + 96]);
        for (int o = 16; o > 0; o >>= 1) cc += __shfl_down_sync(0xffffffffu, cc, o);
        if (i == 0) { lres[hq] = cc; lpart[(h0 + hq) * nch + chunk] = cc; }
    }
    float4 o[HPB][2];
    #pragma unroll
    for (int h = 0; h < HPB; ++h) { o[h][0] = make_float4(0, 0, 0, 0); o[h][1] = make_float4(0, 0, 0, 0); }
    #pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int sl = ps + 8 * k;
        const float v0 = bf16v((uint16_t)uv[k].x), v1 = bf16v((uint16_t)(uv[k].x >> 16)), v2 = bf16v((uint16_t)uv[k].y), v3 = bf16v((uint16_t)(uv[k].y >> 16));
        #pragma unroll
        for (int h = 0; h < HPB; ++h) {
            const float ww = w[h * CH + sl];
            float4 &a = o[h][k & 1];
            a.x = fmaf(ww, v0, a.x); a.y = fmaf(ww, v1, a.y); a.z = fmaf(ww, v2, a.z); a.w = fmaf(ww, v3, a.w);
        }
    }
    #pragma unroll
    for (int r = 0; r < (HPB + 1) / 2; ++r) {                // up to two heads per round: 16 slices x 64 float4 each
        #pragma unroll
        for (int hh = 0; hh < RH; ++hh) {
            part[(hh * 16 + ps) * 64 + d4] = o[2 * r + hh][0];
            part[(hh * 16 + ps + 8) * 64 + d4] = o[2 * r + hh][1];
        }
        __syncthreads();
        if (t < RH * 64) {
            const int hh = t >> 6, dq = t & 63, h = h0 + 2 * r + hh;
            float4 a = part[hh * 16 * 64 + dq];
            #pragma unroll
            for (int i = 1; i < 16; ++i) { const float4 b = part[(hh * 16 + i) * 64 + dq]; a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; }
            if (single) {
                const float l = lres[2 * r + hh];
                float *m = mix + h * HD + dq * 4;
                m[0] = bf16r(bf16r(a.x / l) * sigm(gate[r].x)); m[1] = bf16r(bf16r(a.y / l) * sigm(gate[r].y));
                m[2] = bf16r(bf16r(a.z / l) * sigm(gate[r].z)); m[3] = bf16r(bf16r(a.w / l) * sigm(gate[r].w));
            } else *(float4 *)(opart + ((size_t)h * nch + chunk) * HD + dq * 4) = a;
        }
        if (r + 1 < (HPB + 1) / 2) __syncthreads();
    }
}

// Merges the chunks of k_attn_x once the context spans more than one: weights rescaled from each chunk's maximum
// to the overall maximum, division, output gate. Grid: QH * CDP blocks of 512 threads; a block owns 16 float4 of one head's output, thread (b, dl)
// reads chunks b, b + 32, ... for one of them, eight reads at a time.
__device__ __forceinline__ void attn_comb(const float *proj, const float *mpart, const float *lpart, const float *opart, float *mix, int n, int nch, int bx) {   // one column, n of nch chunks
    const int h = bx / CDP, t = threadIdx.x, lane = t & 31;
    const int b = t >> 4, dl = t & 15, dq = (bx % CDP) * 16 + dl;
    __shared__ float f[MAXCH], ls[MAXCH], redm[16], redl[16];
    __shared__ float4 part[32 * 16];
    const float4 *src = (const float4 *)(opart + (size_t)h * nch * HD + dq * 4);
    float4 v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) v[j] = b + 32 * j < n ? src[(size_t)(b + 32 * j) * (HD / 4)] : make_float4(0, 0, 0, 0);
    float4 gate = make_float4(0, 0, 0, 0);
    if (t < 16) gate = *(const float4 *)(proj + h * 512 + HD + dq * 4);
    float m = -INFINITY;
    for (int i = t; i < n; i += 512) { const float mi = mpart[h * nch + i]; f[i] = mi; ls[i] = lpart[h * nch + i]; m = fmaxf(m, mi); }
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) redm[t >> 5] = m;
    __syncthreads();
    float M = redm[0];
    #pragma unroll
    for (int i = 1; i < 16; ++i) M = fmaxf(M, redm[i]);
    float lt = 0;
    for (int i = t; i < n; i += 512) { const float fc = expf(f[i] - M); f[i] = fc; lt = fmaf(fc, ls[i], lt); }
    for (int o = 16; o > 0; o >>= 1) lt += __shfl_xor_sync(0xffffffffu, lt, o);
    if (lane == 0) redl[t >> 5] = lt;
    __syncthreads();
    float4 o = make_float4(0, 0, 0, 0);
    #pragma unroll 1
    for (int base = 0; base < n; base += 256) {
        if (base > 0) {
            #pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = base + b + 32 * j < n ? src[(size_t)(base + b + 32 * j) * (HD / 4)] : make_float4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int ci = base + b + 32 * j;
            const float fc = ci < n ? f[ci] : 0.0f;
            o.x = fmaf(fc, v[j].x, o.x); o.y = fmaf(fc, v[j].y, o.y); o.z = fmaf(fc, v[j].z, o.z); o.w = fmaf(fc, v[j].w, o.w);
        }
    }
    part[b * 16 + dl] = o;
    __syncthreads();
    if (t < 16) {
        float4 a = part[t];
        #pragma unroll
        for (int i = 1; i < 32; ++i) { const float4 bb = part[i * 16 + t]; a.x += bb.x; a.y += bb.y; a.z += bb.z; a.w += bb.w; }
        float l = redl[0];
        #pragma unroll
        for (int i = 1; i < 16; ++i) l += redl[i];
        float *mm = mix + h * HD + dq * 4;
        mm[0] = bf16r(bf16r(a.x / l) * sigm(gate.x)); mm[1] = bf16r(bf16r(a.y / l) * sigm(gate.y));
        mm[2] = bf16r(bf16r(a.z / l) * sigm(gate.z)); mm[3] = bf16r(bf16r(a.w / l) * sigm(gate.w));
    }
}
__global__ void k_attn_c(const float *proj, const float *mpart, const float *lpart, const float *opart, float *mix,
                         const int *st, int ctx) { PDL_WAIT();
    const int sb = blockIdx.x / (QH * CDP), nch = ctx / CH;  // stream dimension, as in k_attn_x
    st += (size_t)sb * 256;
    PDL_SYNC
    const int n = st[0] / CH + 1;
    if (n == 1) return;                                      // k_attn_x finished the step itself
    attn_comb(proj + (size_t)sb * N_IN, mpart + (size_t)sb * QH * nch, lpart + (size_t)sb * QH * nch, opart + (size_t)sb * QH * nch * HD, mix + (size_t)sb * H, n, nch, blockIdx.x % (QH * CDP));
}

// (hi, lo) += (a, b) without losing the rounding error of the leading sum.
__device__ __forceinline__ void two_sum(float &hi, float &lo, float a, float b) {
    const float t = hi + a, bb = t - hi;
    lo += ((hi - (t - bb)) + (a - bb)) + b;
    hi = t;
}
// (ih, il) = 1 / sqrt(tot * inv_k + 1e-6) to about 2^-46 relative, fp32 work only: fp32 rsqrt plus one Newton
// step whose residual 1 - m r^2 is evaluated error-free. tot = (th, tl); inv_k must be a power of two.
// (An fp64 sqrt + divide here cost 0.6 - 2.2 us per kernel, bench/results/prologue-variants.txt.)
__device__ __forceinline__ void inv_rms(float th, float tl, float inv_k, float &ih, float &il) {
    float mh = th * inv_k, ml = tl * inv_k;
    two_sum(mh, ml, 1e-6f, 2.5247573e-15f);                 // 1e-6 as an fp32 pair
    const float r0 = rsqrtf(mh);
    const float p = r0 * r0, pe = fmaf(r0, r0, -p);
    const float hi = mh * p, err = fmaf(mh, p, -hi) + mh * pe + ml * p;
    const float corr = 0.5f * r0 * ((1.0f - hi) - err);
    ih = r0 + corr; il = (r0 - ih) + corr;
}
// bf16(w * (v * inv)) with float64 semantics and fp32 work only: inv is carried as a (hi, lo) pair and both
// products keep their rounding error through fma, so q + e is the float64 product rounded to fp32 (it can differ
// only when that product lies within 2^-46 of an fp32 rounding boundary).
__device__ __forceinline__ float norm_mul(float w, float v, float ih, float il) {
    const float p = v * ih;
    const float e1 = fmaf(v, ih, -p) + v * il;
    const float q = w * p;
    const float e2 = fmaf(w, p, -q) + w * e1;
    return bf16r(q + e2);
}

// y = W x with K split across threads. A block covers R consecutive output rows; thread (row, slice) sums
// a contiguous run of groups and the slices are added in order. R rows of one slice are adjacent in memory.
// MODE selects how a block builds its input vector in shared memory, so that the small pointwise kernels
// disappear from the step:
//   0: x as given.
//   1: residual + RMS norm: v = add ? bf16(x[i] + r[i]) : x[i]; input = bf16(w * v * rsqrt(mean(v^2) + eps)).
//      Block 0 stores v to h_out (a different buffer than x, so other blocks never read a half-written stream).
//   2: MLP activation: input = bf16(silu(x[i]) * x[K + i]).
// Nibbles are used in place: (word & mask) OR-ed into the mantissa of 2^23, minus 2^23, is exactly 16^k * nibble
// (k = position in a 16-bit half) with no shift and no int->float conversion, which is the slow instruction of
// the old extract + convert + fma mix (bench/results/alu-ceiling.txt: 10.5 -> 13.2e12 weights/s). The factor
// 16^k is folded into the input: shared memory holds x[i] * 16^-(i mod 4). Powers of two, so every product and
// every sum is the same number as before and the results are bit-identical.
#define NIP(v, m) (__uint_as_float(((v) & (m)) | 0x4b000000u) - 8388608.0f)
__device__ __forceinline__ float4 nib_scale(float4 v) { return make_float4(v.x, v.y * 0.0625f, v.z * 0.00390625f, v.w * 0.000244140625f); }
__device__ __forceinline__ float nib_scale1(float v, int i) { return v * __uint_as_float(0x3f800000u - ((unsigned)(i & 3) << 25)); }   // 16^-(i mod 4)

// Q = rows per thread. Q = 1: thread (row, slice), software-pipelined loads. Q = 4: thread (row quad, slice):
// one 16-byte load brings the words of four rows, and the input values and group sums are read once for four
// rows (R then counts quads; N, the weight pointers and y must be 16-byte aligned). Per row the arithmetic and
// its order are the same in both, so they give bit-identical results (bench/results/mvcore-*.txt).
// EP = 1: rows come in (gate, up) pairs (the engine interleaves the rows of the MLP input matrix at load) and
// the kernel writes y[i] = bf16(silu(gate_i) * up_i), N / 2 values. The activation then runs once per element
// in the producer instead of once per block of the consumer (bench/results/prologue-variants.txt).
__host__ __device__ constexpr size_t qmv_dyn_bytes(int K, int R, int SL, int Q) {   // dynamic shared memory of k_qmv2<K, R, SL, ., Q>
    return (size_t)K * 4 + (size_t)SL * R * Q * 4 + 256 > 48 * 1024 ? (size_t)K * 4 : 0;
}
template <int K, int R, int SL, int MODE, int Q = 1, int EP = 0>
__global__ void k_qmv2(const uint32_t *W, const uint16_t *S, const uint16_t *B, const float *x, const float *r,
                       const float *w, float *h_out, int add, float *y, int N, int *prog = nullptr, int tag = 0) { PDL_WAIT();
    PDL_SYNC
    if (prog && blockIdx.x == 0 && threadIdx.x == 0) atomicExch(prog + 2, prog[0] * PROG_MUL + tag);
    // Q = 1, software pipelining: the first group's words are requested before the input stage, and every later
    // group is requested before the previous one is computed.
    const int e_n = blockIdx.x * R + threadIdx.x % R, e_g0 = (threadIdx.x / R) * (K / 64) / SL;
    uint32_t cw[8]; uint16_t c_s = 0, c_b = 0;
    if (Q == 1 && e_n < N) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) cw[j] = W[(size_t)(e_g0 * 8 + j) * N + e_n];
        c_s = S[(size_t)e_g0 * N + e_n]; c_b = B[(size_t)e_g0 * N + e_n];
    }
    // The input vector lives in shared memory. Static shared memory ends at 48 KB, so a kernel whose input does
    // not fit there (K = 12288 with the 9B dimensions) takes it as dynamic shared memory; Engine::matvec passes
    // the size. Kernels that fit are compiled exactly as before.
    constexpr bool DYN = qmv_dyn_bytes(K, R, SL, Q) != 0;
    extern __shared__ __align__(16) float xs_dyn[];
    __shared__ __align__(16) float xs_st[DYN ? 4 : K];
    float *const xs = DYN ? xs_dyn : xs_st;
    __shared__ __align__(16) float part[SL * R * Q];
    __shared__ float aux[32];
    const int BD = R * SL, lane = threadIdx.x & 31, warp = threadIdx.x >> 5, NW = BD / 32;
    float4 *xs4 = (float4 *)xs;
    // Everything the input stage reads is requested up front and held in registers, so that no load waits behind
    // a barrier. The weights of the four-row kernel are requested after the input stage: requesting them earlier
    // (before the input, right after it, or before the dependency wait with programmatic dependent launch)
    // measured 20-80 us per step slower each time (bench/results/early-weights.txt).
    constexpr int NX = (K / 4 + R * SL - 1) / (R * SL);      // float4 of input per thread
    constexpr bool HX = NX <= (MODE == 0 ? 4 : 3);           // few enough to hold in registers
    float4 xr[HX ? NX : 1], rr[HX ? NX : 1], wr[HX ? NX : 1];
    if (HX) {
        #pragma unroll
        for (int k = 0; k < NX; ++k) {
            const int i = threadIdx.x + k * BD;
            xr[k] = rr[k] = wr[k] = make_float4(0, 0, 0, 0);
            if (i < K / 4) {
                xr[k] = ((const float4 *)x)[i];
                if (MODE == 1 && add) rr[k] = ((const float4 *)r)[i];
                if (MODE == 1) wr[k] = ((const float4 *)w)[i];
                if (MODE == 2) rr[k] = ((const float4 *)(x + K))[i];
                if (MODE == 3) { rr[k] = ((const float4 *)r)[i]; wr[k] = ((const float4 *)w)[i % (LD / 4)]; }
            }
        }
    }
    // Input stage. Each loop visits float4 i = thread + k * BD; with HX the values come from the registers above.
#define XLOOP for (int k = 0, i = threadIdx.x; i < K / 4; ++k, i += BD)
#define XLOOPH for (int k = 0; k < NX; ++k) if (const int i = threadIdx.x + k * BD; i < K / 4)
    if (MODE == 0) {
        if (HX) {
            #pragma unroll
            XLOOPH xs4[i] = nib_scale(xr[k]);
        } else XLOOP xs4[i] = nib_scale(((const float4 *)x)[i]);
    } else if (MODE == 1) {
        // The reference computes the norm in float64. Consumer GPUs run fp64 at a small fraction of the fp32
        // rate, so the same result is produced with fp32 work: squares of bf16 values are exact in fp32, the sum
        // is carried as an error-free (hi, lo) pair, and the final products keep their rounding errors through fma.
        // The reciprocal square root is a (hi, lo) pair as well (inv_rms), so no fp64 instruction runs at all.
        // Pass 1: v = bf16(x + r), compensated sum of squares, one pair per warp.
        float hi = 0, lo = 0;
        const auto pass1 = [&](float4 v, const float4 q) {
            if (add) { v.x = bf16r(v.x + q.x); v.y = bf16r(v.y + q.y); v.z = bf16r(v.z + q.z); v.w = bf16r(v.w + q.w); }
            two_sum(hi, lo, v.x * v.x, 0.0f); two_sum(hi, lo, v.y * v.y, 0.0f);
            two_sum(hi, lo, v.z * v.z, 0.0f); two_sum(hi, lo, v.w * v.w, 0.0f);
            return v;
        };
        if (HX) {
            #pragma unroll
            XLOOPH xr[k] = pass1(xr[k], rr[k]);
        } else XLOOP xs4[i] = pass1(((const float4 *)x)[i], add ? ((const float4 *)r)[i] : make_float4(0, 0, 0, 0));
        for (int o = 16; o > 0; o >>= 1) two_sum(hi, lo, __shfl_xor_sync(0xffffffffu, hi, o), __shfl_xor_sync(0xffffffffu, lo, o));
        if (lane == 0) { aux[warp] = hi; part[warp] = lo; }
        __syncthreads();
        // (Letting every warp add the pairs itself, without this serial section and barrier, measured 5 us per
        // step slower.)
        if (threadIdx.x == 0) {
            float th = 0, tl = 0;
            for (int i = 0; i < NW; ++i) two_sum(th, tl, aux[i], part[i]);
            inv_rms(th, tl, 1.0f / K, aux[0], aux[1]);
        }
        __syncthreads();
        const float ih = aux[0], il = aux[1];
        // Pass 2: scale. Block 0 stores the residual stream v.
        const auto pass2 = [&](const int i, float4 v, const float4 ww) {
            if (add && blockIdx.x == 0) ((float4 *)h_out)[i] = v;
            v.x = norm_mul(ww.x, v.x, ih, il); v.y = norm_mul(ww.y, v.y, ih, il);
            v.z = norm_mul(ww.z, v.z, ih, il); v.w = norm_mul(ww.w, v.w, ih, il);
            xs4[i] = nib_scale(v);
        };
        if (HX) {
            #pragma unroll
            XLOOPH pass2(i, xr[k], wr[k]);
        } else XLOOP pass2(i, xs4[i], ((const float4 *)w)[i]);
    } else if (MODE == 2) {
        const auto act = [&](const float4 g, const float4 u) {
            return nib_scale(make_float4(bf16r(silu(g.x) * u.x), bf16r(silu(g.y) * u.y), bf16r(silu(g.z) * u.z), bf16r(silu(g.w) * u.w)));
        };
        if (HX) {
            #pragma unroll
            XLOOPH xs4[i] = act(xr[k], rr[k]);
        } else XLOOP xs4[i] = act(((const float4 *)x)[i], ((const float4 *)(x + K))[i]);
    } else {
        // 3: Gated DeltaNet output: per-head RMS norm of y (x), times silu(z) (r) and the norm weight (w, 128 wide).
        if (HX) {
            #pragma unroll
            XLOOPH xs4[i] = xr[k];
        } else XLOOP xs4[i] = ((const float4 *)x)[i];
        __syncthreads();
        for (int hd = warp; hd < LH; hd += NW) {             // a warp handles one head at a time
            const float *v = xs + hd * LD + lane * 4;
            float ss = v[0] * v[0];
            ss = fmaf(v[1], v[1], ss); ss = fmaf(v[2], v[2], ss); ss = fmaf(v[3], v[3], ss);
            ss = warp_sum(ss);
            if (lane == 0) aux[hd] = 1.0f / sqrtf(ss / LD + EPS);
        }
        __syncthreads();
        // r holds silu(z), computed once per element by the DeltaNet kernel.
        const auto fin = [&](const int i, const float4 v, const float4 z, const float4 ww) {
            const float a = aux[i / (LD / 4)];
            xs4[i] = nib_scale(make_float4(bf16r(z.x * (ww.x * (v.x * a))), bf16r(z.y * (ww.y * (v.y * a))),
                                           bf16r(z.z * (ww.z * (v.z * a))), bf16r(z.w * (ww.w * (v.w * a)))));
        };
        if (HX) {
            #pragma unroll
            XLOOPH fin(i, xr[k], rr[k], wr[k]);
        } else XLOOP fin(i, xs4[i], ((const float4 *)r)[i], ((const float4 *)w)[i % (LD / 4)]);
    }
#undef XLOOP
#undef XLOOPH
    __syncthreads();
    const int sl = threadIdx.x / R, G = K / 64, g0 = sl * G / SL, g1 = (sl + 1) * G / SL;
    if (Q == 4) {
        const int q = threadIdx.x % R, n = (blockIdx.x * R + q) * 4;
        float4 acc = {0, 0, 0, 0};
        if (n < N) {
            for (int g = g0; g < g1; ++g) {
                float pp[4][4] = {}, s0 = 0, s1 = 0, s2 = 0, s3 = 0;
                uint4 qw[8];
                #pragma unroll
                for (int j = 0; j < 8; ++j) qw[j] = *(const uint4 *)(W + (size_t)(g * 8 + j) * N + n);
                const uint2 q_s = *(const uint2 *)(S + (size_t)g * N + n), q_b = *(const uint2 *)(B + (size_t)g * N + n);
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const float *xx = &xs[g * 64 + j * 8];
                    const float x0 = xx[0], x1 = xx[1], x2 = xx[2], x3 = xx[3], x4 = xx[4], x5 = xx[5], x6 = xx[6], x7 = xx[7];
                    s0 += x0; s1 += x1; s2 += x2; s3 += x3;
                    s0 += x4; s1 += x5; s2 += x6; s3 += x7;
                    const uint32_t wr[4] = {qw[j].x, qw[j].y, qw[j].z, qw[j].w};
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        const uint32_t u = wr[t], uh = u >> 16;
                        pp[t][0] = fmaf(NIP(u, 0xfu), x0, pp[t][0]);
                        pp[t][1] = fmaf(NIP(u, 0xf0u), x1, pp[t][1]);
                        pp[t][2] = fmaf(NIP(u, 0xf00u), x2, pp[t][2]);
                        pp[t][3] = fmaf(NIP(u, 0xf000u), x3, pp[t][3]);
                        pp[t][0] = fmaf(NIP(uh, 0xfu), x4, pp[t][0]);
                        pp[t][1] = fmaf(NIP(uh, 0xf0u), x5, pp[t][1]);
                        pp[t][2] = fmaf(NIP(uh, 0xf00u), x6, pp[t][2]);
                        pp[t][3] = fmaf(NIP(uh, 0xf000u), x7, pp[t][3]);
                    }
                }
                const float gs = (s0 + s1 * 16.0f) + (s2 * 256.0f + s3 * 4096.0f);   // undo the input scaling (exact)
                acc.x = fmaf(bf16v((uint16_t)(q_s.x & 0xffffu)), (pp[0][0] + pp[0][1]) + (pp[0][2] + pp[0][3]), acc.x);
                acc.x = fmaf(bf16v((uint16_t)(q_b.x & 0xffffu)), gs, acc.x);
                acc.y = fmaf(bf16v((uint16_t)(q_s.x >> 16)), (pp[1][0] + pp[1][1]) + (pp[1][2] + pp[1][3]), acc.y);
                acc.y = fmaf(bf16v((uint16_t)(q_b.x >> 16)), gs, acc.y);
                acc.z = fmaf(bf16v((uint16_t)(q_s.y & 0xffffu)), (pp[2][0] + pp[2][1]) + (pp[2][2] + pp[2][3]), acc.z);
                acc.z = fmaf(bf16v((uint16_t)(q_b.y & 0xffffu)), gs, acc.z);
                acc.w = fmaf(bf16v((uint16_t)(q_s.y >> 16)), (pp[3][0] + pp[3][1]) + (pp[3][2] + pp[3][3]), acc.w);
                acc.w = fmaf(bf16v((uint16_t)(q_b.y >> 16)), gs, acc.w);
            }
        }
        float4 *part4 = (float4 *)part;
        part4[sl * R + q] = acc;
        __syncthreads();
        if (sl == 0 && n < N) {
            float4 sum = {0, 0, 0, 0};
            for (int i = 0; i < SL; ++i) { const float4 v = part4[i * R + q]; sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w; }
            if (EP == 1) *(float2 *)(y + n / 2) = make_float2(bf16r(silu(bf16r(sum.x)) * bf16r(sum.y)), bf16r(silu(bf16r(sum.z)) * bf16r(sum.w)));
            else *(float4 *)(y + n) = make_float4(bf16r(sum.x), bf16r(sum.y), bf16r(sum.z), bf16r(sum.w));
        }
        return;
    }
    const int row = threadIdx.x % R;
    const int n = blockIdx.x * R + row;
    float acc = 0;
    if (n < N) {
        for (int g = g0; g < g1; ++g) {
            float p0 = 0, p1 = 0, p2 = 0, p3 = 0, s0 = 0, s1 = 0, s2 = 0, s3 = 0;
            uint32_t nw[8]; uint16_t n_s = 0, n_b = 0;
            if (g + 1 < g1) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) nw[j] = W[(size_t)((g + 1) * 8 + j) * N + n];
                n_s = S[(size_t)(g + 1) * N + n]; n_b = B[(size_t)(g + 1) * N + n];
            }
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint32_t w = cw[j];
                const float *xx = &xs[g * 64 + j * 8];
                s0 += xx[0]; s1 += xx[1]; s2 += xx[2]; s3 += xx[3];
                s0 += xx[4]; s1 += xx[5]; s2 += xx[6]; s3 += xx[7];
                const uint32_t wh = w >> 16;
                p0 = fmaf(NIP(w, 0xfu), xx[0], p0);
                p1 = fmaf(NIP(w, 0xf0u), xx[1], p1);
                p2 = fmaf(NIP(w, 0xf00u), xx[2], p2);
                p3 = fmaf(NIP(w, 0xf000u), xx[3], p3);
                p0 = fmaf(NIP(wh, 0xfu), xx[4], p0);
                p1 = fmaf(NIP(wh, 0xf0u), xx[5], p1);
                p2 = fmaf(NIP(wh, 0xf00u), xx[6], p2);
                p3 = fmaf(NIP(wh, 0xf000u), xx[7], p3);
            }
            acc = fmaf(bf16v(c_s), (p0 + p1) + (p2 + p3), acc);
            acc = fmaf(bf16v(c_b), (s0 + s1 * 16.0f) + (s2 * 256.0f + s3 * 4096.0f), acc);
            #pragma unroll
            for (int j = 0; j < 8; ++j) cw[j] = nw[j];
            c_s = n_s; c_b = n_b;
        }
    }
    part[sl * R + row] = acc;
    __syncthreads();
    if (EP == 1) {
        if (sl == 0 && n < N && (row & 1) == 0) {            // R is even: a pair never straddles two blocks
            float sg = 0, su = 0;
            for (int i = 0; i < SL; ++i) { sg += part[i * R + row]; su += part[i * R + row + 1]; }
            y[n / 2] = bf16r(silu(bf16r(sg)) * bf16r(su));
        }
    } else if (sl == 0 && n < N) {
        float sum = 0;
        for (int i = 0; i < SL; ++i) sum += part[i * R + row];
        y[n] = bf16r(sum);
    }
}

// Weight conveyor: pull a byte range of the weight stream from DRAM into the L2 cache.
// L2-resident weights are read about 4x faster than DRAM (bench/results/l2-vs-dram.txt), so the matvec that
// consumes the range a few kernels later is no longer limited by DRAM bandwidth, and DRAM keeps streaming
// while the compute kernels are in their fixed-cost phases.
// One launch per step, running next to the compute chain. The prefetcher may run l2_mb megabytes ahead of
// what the compute chain has consumed, through the whole stream (layers, then the leading part of the output
// layer): the L2 holds about 100 MB (bench/results/l2-size.txt), and as the last layers drain it, it fills with
// output-layer weights, which are otherwise read at DRAM speed. Each chunk carries the number of matvecs that
// must have started before it may be read (computed by the host from the byte counts). A chunk is skipped if
// its matvec has already started (too late to help); in practice that is the step's first layer, which the
// prefetcher starts together with. Fetching that layer at the end of the previous step instead was measured
// and is no gain (bench/results/conveyor-sweep-v3.txt): the output layer already saturates DRAM at that point,
// while the first layer reads cold at a moment when nothing else uses the memory. Matvec kernels publish position * PROG_MUL + index in st[2]
// (atomics, because the L1 caches are not coherent); the position makes the value unique per step, so a
// prefetcher never acts on the previous step's progress and never waits on a value that was reset.
struct Chunk { const uint4 *p; size_t n16; int mv, need; };   // mv = matvec the range belongs to; need = matvecs started before it may be read
template <int U>
__global__ void k_prefetch(const Chunk *chunks, int n_chunks, int pf_sleep_ns, int *st, unsigned *sink) { PDL_WAIT();
    __shared__ int skip_chunk;
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x, total = (size_t)gridDim.x * blockDim.x;
    unsigned acc = 0;
    int base = 0;
    if (threadIdx.x == 0) base = atomicAdd(st, 0) * PROG_MUL;
    for (int k = 0; k < n_chunks; ++k) {
        if (threadIdx.x == 0) {
            int cur = atomicAdd(st + 2, 0) - base;                 // number of matvecs started in this step
            // Bounded wait: a prefetcher must never be able to stall the step. st[3] counts expired waits.
            int spins = 0;
            const int m = chunks[k].mv, need = chunks[k].need;
            // Polite wait: every poll is an atomic on the L2, and 40 blocks polling back to back slowed the whole
            // step down whenever the prefetcher was ahead (bench/results/conveyor-sweep-v3.txt). Sleep between polls.
            while (cur < need && ++spins < (1 << 14)) { __nanosleep(pf_sleep_ns); cur = atomicAdd(st + 2, 0) - base; }
            if (spins >= (1 << 14) && blockIdx.x == 0) atomicAdd(st + 3, 1);
            skip_chunk = m < NMV && cur > m;
            if (blockIdx.x == 0) { if (spins > 0) atomicAdd(st + 4, 1); if (skip_chunk) { atomicAdd(st + 5, 1); atomicAdd(st + ST_LATE + m, 1); } if (spins > 0) atomicAdd(st + ST_WAIT + min(m, NMV), 1); atomicAdd(st + 6, 1); }   // statistics
        }
        __syncthreads();
        const bool skip = skip_chunk;
        __syncthreads();
        if (skip) continue;
        // One 4-byte word per 32-byte sector: the L2 fetches whole sectors, so this brings in every byte at the
        // full DRAM rate with half the loads of reading everything in 16-byte pieces, and an eighth of the bytes
        // travel on to the SM (bench/results/touch-stride.txt). U independent loads in flight per thread.
        const size_t first = (size_t)chunks[k].p & ~(size_t)31, last = (size_t)chunks[k].p + chunks[k].n16 * 16;
        const unsigned *p = (const unsigned *)first; const size_t n32 = (last - first + 31) / 32;
        size_t i = tid;
        for (; i + (U - 1) * total < n32; i += U * total) {
            unsigned v[U];
            #pragma unroll
            for (int u = 0; u < U; ++u) v[u] = p[(i + u * total) * 8];
            #pragma unroll
            for (int u = 0; u < U; ++u) acc ^= v[u];
        }
        for (; i < n32; i += total) acc ^= p[i * 8];
    }
    if (acc == 0x9e3779b9u) sink[blockIdx.x & 63] = acc;   // keeps the loads alive
}

// End of a step without head: advance the position.
__global__ void k_advance(int *st) { PDL_WAIT(); PDL_SYNC st[0] += 1; }

// ---------------------------------------------------------------------------------------------------
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error: %s (line %d)\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

// name: the matrix's name in the manifest ("L0.in", "head"), and the key a quantized replacement is found by. The
// key used to be W, the 4-bit copy's address, which only worked while that copy was on the card - and with V2_Q it
// is not uploaded at all, since nothing reads it (89 % of weights.bin for the 9B).
struct QMat { const uint32_t *W; const uint16_t *S, *B; const char *name = ""; };
struct Layer {
    bool delta;
    const float *in_norm, *post_norm;
    QMat in, out, gu, down;                 // in = (qkv|z|a|b) or (q|k|v); out = out_proj or o_proj
    const float *convw, *a_log, *dt_bias, *gnorm, *q_norm, *k_norm;
    float *saved, *S, *Kc, *Vc;             // state
    uint16_t *K16, *V16;                    // attention cache as bf16 bits
};

struct Engine {
    std::map<std::string, size_t> off;
    std::deque<std::string> names;         // stable storage for QMat::name
    std::set<std::string> drop;            // matrices a quantized file replaces: their W, S and B are never uploaded
    std::set<std::string> have;            // every tensor the manifest names, uploaded or not: what the model HAS
    char *base = nullptr;
    Layer L[LAYERS];
    QMat embed, headm; const float *norm;      // headm = output matrix: embed when tied
    Top *blk; float *ybuf, *szbuf;
    float *h, *h2, *r, *x, *proj, *mix, *gu, *act, *logits, *qrot, *sc, *cs, *sn, *mpart, *lpart, *opart;
    int *tok, *out, *st; float *margin;
    cudaGraphExec_t g_head[2] = {nullptr, nullptr}, g_nohead[2] = {nullptr, nullptr};   // [0] short context, [1] long
    bool profile = false; double prof[10] = {0}; std::chrono::steady_clock::time_point last;
    int ctx; cudaStream_t s;

    template <class T> const T *p(const std::string &n) {
        auto it = off.find(n);
        if (it == off.end()) { fprintf(stderr, "missing tensor %s\n", n.c_str()); exit(1); }
        return (const T *)(base + it->second);
    }
    QMat q(const std::string &n) {
        names.push_back(n);
        const char *nm = names.back().c_str();
        if (drop.count(n)) return {nullptr, nullptr, nullptr, nm};   // replaced; reading these is a bug, so they are null
        return {p<uint32_t>(n + ".W"), p<uint16_t>(n + ".S"), p<uint16_t>(n + ".B"), nm};
    }
    template <class T> T *zalloc(size_t n) { T *d; CK(cudaMalloc(&d, n * sizeof(T))); CK(cudaMemset(d, 0, n * sizeof(T))); return d; }

    void load(const char *dir, int context) {
        ctx = context;
        std::string m = std::string(dir) + "/manifest.txt", w = std::string(dir) + "/weights.bin";
        FILE *f = fopen(m.c_str(), "r"); if (!f) { fprintf(stderr, "cannot open %s\n", m.c_str()); exit(1); }
        char name[128]; unsigned long long o, sz;
        std::vector<std::tuple<std::string, size_t, size_t>> tens;       // name, offset in the file, size
        while (fscanf(f, "%127s %llu %llu", name, &o, &sz) == 3) { tens.push_back({name, (size_t)o, (size_t)sz}); have.insert(name); }
        fclose(f);
        // A matrix that a quantized file replaces is not read by any kernel, so it is not uploaded and not even read
        // from disk: its name gets no entry in off, and q() hands out null pointers for it. What is left (the norms,
        // the embedding, the convolution) is packed together, so the card holds no gaps.
        size_t total = 0, skipped = 0;
        for (const auto &[n, fo, s2] : tens) {
            const size_t dot = n.rfind('.');
            const std::string stem = dot == std::string::npos ? n : n.substr(0, dot), suff = dot == std::string::npos ? "" : n.substr(dot + 1);
            if ((suff == "W" || suff == "S" || suff == "B") && drop.count(stem)) { skipped += s2; continue; }
            off[n] = total; total += s2;
        }
        std::vector<char> host(total);
        f = fopen(w.c_str(), "rb"); if (!f) { fprintf(stderr, "cannot read %s\n", w.c_str()); exit(1); }
        for (const auto &[n, fo, s2] : tens) {
            const auto it = off.find(n);
            if (it == off.end()) continue;
            _fseeki64(f, (long long)fo, SEEK_SET);
            if (fread(host.data() + it->second, 1, s2, f) != s2) { fprintf(stderr, "cannot read %s (%s)\n", w.c_str(), n.c_str()); exit(1); }
        }
        fclose(f);
        if (skipped) fprintf(stderr, "[load] %.2f GB of 4-bit matrices left on disk, replaced by the quantized file\n", skipped / 1073741824.0);
        // Interleave the output rows of every gate+up matrix: new row 2i = gate row i, 2i + 1 = up row i, so one
        // thread of the matvec holds both operands of the MLP activation (k_qmv2, EP = 1).
        for (int i = 0; i < LAYERS; ++i) {
            const std::string n = "L" + std::to_string(i) + ".gu";
            if (drop.count(n)) continue;                                  // not uploaded: the quantized copy is woven already
            auto weave = [&](const std::string &name, size_t elem, int rows) {
                char *a = host.data() + off.at(name);
                std::vector<char> tmp((size_t)N_GU * elem);
                for (int rw = 0; rw < rows; ++rw) {
                    char *line = a + (size_t)rw * N_GU * elem;
                    memcpy(tmp.data(), line, tmp.size());
                    for (int j = 0; j < INTER; ++j) {
                        memcpy(line + (size_t)(2 * j) * elem, tmp.data() + (size_t)j * elem, elem);
                        memcpy(line + (size_t)(2 * j + 1) * elem, tmp.data() + (size_t)(INTER + j) * elem, elem);
                    }
                }
            };
            weave(n + ".W", 4, H / 8); weave(n + ".S", 2, H / 64); weave(n + ".B", 2, H / 64);
        }
        CK(cudaMalloc(&base, total)); CK(cudaMemcpy(base, host.data(), total, cudaMemcpyHostToDevice));
        CK(cudaStreamCreate(&s));
        for (int i = 0; i < LAYERS; ++i) {
            std::string n = "L" + std::to_string(i) + ".";
            Layer &l = L[i];
            l.delta = have.count(n + "convw") != 0;      // the layer's kind is what the manifest says, as the head's is
            l.in_norm = p<float>(n + "in_norm"); l.post_norm = p<float>(n + "post_norm");
            l.gu = q(n + "gu"); l.down = q(n + "down");
            if (l.delta) {
                l.in = q(n + "in"); l.out = q(n + "out");
                {   // own 16-byte aligned copy: the kernel reads the four taps of a column as one float4
                    float *cw = zalloc<float>(4 * CONV);
                    CK(cudaMemcpy(cw, p<float>(n + "convw"), 4 * CONV * sizeof(float), cudaMemcpyDeviceToDevice));
                    l.convw = cw;
                } l.a_log = p<float>(n + "a_log"); l.dt_bias = p<float>(n + "dt_bias"); l.gnorm = p<float>(n + "gnorm");
                l.saved = zalloc<float>(4 * CONV); l.S = zalloc<float>((size_t)LH * LD * LD);
            } else {
                l.in = q(n + "qkv"); l.out = q(n + "o");
                l.q_norm = p<float>(n + "q_norm"); l.k_norm = p<float>(n + "k_norm");
                l.Kc = zalloc<float>((size_t)KVH * ctx * HD); l.Vc = zalloc<float>((size_t)KVH * ctx * HD);
                l.K16 = zalloc<uint16_t>((size_t)KVH * ctx * HD); l.V16 = zalloc<uint16_t>((size_t)KVH * ctx * HD);
            }
        }
        embed = q("embed"); norm = p<float>("norm");
        if ((have.count("head.W") != 0) != (M_UNTIED_HEAD != 0)) { fprintf(stderr, "weights %s an output head of their own: build with -DM_UNTIED_HEAD=%d (see dims.txt)\n", M_UNTIED_HEAD ? "lack" : "have", !M_UNTIED_HEAD); exit(1); }
        headm = M_UNTIED_HEAD ? q("head") : embed;
        h = zalloc<float>(H); h2 = zalloc<float>(H); r = zalloc<float>(H); x = zalloc<float>(H); proj = zalloc<float>(N_IN); mix = zalloc<float>(H);
        gu = zalloc<float>(N_GU); act = zalloc<float>(INTER); logits = zalloc<float>(V); qrot = zalloc<float>(QH * HD);
        sc = zalloc<float>((size_t)QH * ctx); tok = zalloc<int>(1); out = zalloc<int>(ctx); margin = zalloc<float>(ctx); st = zalloc<int>(ST_N); blk = zalloc<Top>((V + 255) / 256); ybuf = zalloc<float>(H); szbuf = zalloc<float>(H);
        if (ctx % CH || ctx / CH > MAXCH) { fprintf(stderr, "context must be a multiple of %d and at most %d\n", CH, CH * MAXCH); exit(1); }
        mpart = zalloc<float>(QH * (ctx / CH)); lpart = zalloc<float>(QH * (ctx / CH)); opart = zalloc<float>((size_t)QH * (ctx / CH) * HD);
        std::vector<float> c((size_t)ctx * 32), sv((size_t)ctx * 32);
        for (int pos = 0; pos < ctx; ++pos) for (int i = 0; i < 32; ++i) {
            const double ang = pos * std::pow(1e7, -(2.0 * i) / ROT);
            c[(size_t)pos * 32 + i] = (float)std::cos(ang); sv[(size_t)pos * 32 + i] = (float)std::sin(ang);
        }
        cs = zalloc<float>(c.size()); sn = zalloc<float>(c.size());
        CK(cudaMemcpy(cs, c.data(), c.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sn, sv.data(), c.size() * 4, cudaMemcpyHostToDevice));
    }

    // Profiling: sync after the kernel just launched and charge the elapsed time to a bucket.
    void tick(int bucket) {
        if (!profile) return;
        cudaStreamSynchronize(s);
        auto now = std::chrono::steady_clock::now();
        prof[bucket] += std::chrono::duration<double, std::micro>(now - last).count();
        last = now;
    }

    // Conveyor state. lead: 0 switches the conveyor off (it used to be the number of matvecs to run ahead; the
    // prefetcher is now throttled by bytes, l2_mb). head_mb = leading part of the output layer to prefetch.
    std::vector<Chunk> chunks; Chunk *d_chunks = nullptr;
    cudaStream_t s2 = nullptr; unsigned *sink = nullptr; cudaEvent_t ev_begin, ev_end;
    int lead = 4, pf_blocks = 40, pf_threads = 224, pf_u = 4, pf_carve = -1, pf_sleep = 500, mv = 0, n_layer_chunks = 0;
    // Budget: 48 MB is the 2B optimum. With the 9B dimensions a single gate+up matrix is 56 MB, so a 48 MB budget
    // never lets the prefetcher reach it in time (conveyor slower than no conveyor); 130-200 MB measured equal.
    double head_mb = 24, l2_mb = H > 2048 ? 160 : 48;
    bool state_pf = false;   // measured neutral (960 vs 962 us per step), kept as an option
    bool conveying = false;
    void add_chunk(const void *a, const void *b, int m) {
        const uintptr_t lo = (uintptr_t)a & ~(uintptr_t)15, hi = ((uintptr_t)b + 15) & ~(uintptr_t)15;
        chunks.push_back({(const uint4 *)lo, (hi - lo) / 16, m, 0});
    }
    void add_qmat(const QMat &m, int K, int N, int idx) { add_chunk(m.W, (const char *)m.B + (size_t)(K / 64) * N * 2, idx); }
    // Timing experiment (wrong output): every layer reads the weights of the first layer of its kind, so all layer
    // weights stay in L2. Shows what the compute chain costs when memory bandwidth is taken out of the picture.
    void alias_layers() {
        for (int i = 4; i < LAYERS; ++i) { Layer &l = L[i], &o = L[l.delta ? 0 : 3]; l.in = o.in; l.out = o.out; l.gu = o.gu; l.down = o.down; }
    }
    void build_chunks() {
        chunks.clear();
        n_layer_chunks = 0;
        for (int i = 0; i < LAYERS; ++i) {
            Layer &l = L[i];
            add_qmat(l.in, H, l.delta ? N_IN : N_QKV, 4 * i);
            // The recurrent state is evicted from L2 by every step's weight stream: bring it back with the layer.
            if (l.delta && state_pf) add_chunk(l.S, l.S + (size_t)LH * LD * LD, 4 * i);
            add_qmat(l.out, H, H, 4 * i + 1); add_qmat(l.gu, H, N_GU, 4 * i + 2); add_qmat(l.down, INTER, H, 4 * i + 3);
        }
        n_layer_chunks = (int)chunks.size();
        // Head: the kernel sweeps the matrix group by group, so prefetch the leading groups of W, S and B.
        const QMat &hm = n_hot ? hot : headm; const int hn = n_hot ? n_hot : V;
        // One group (64 input dims: 8 planes of W, one of S, one of B, 36 bytes per row) at a time, in kernel order.
        const int groups = std::min(H / 64, (int)(head_mb * 1048576 / ((size_t)hn * 36)));
        for (int g = 0; g < groups; ++g) {
            add_chunk(hm.W + (size_t)g * 8 * hn, hm.W + (size_t)(g + 1) * 8 * hn, NMV);
            add_chunk(hm.S + (size_t)g * hn, hm.S + (size_t)(g + 1) * hn, NMV);
            add_chunk(hm.B + (size_t)g * hn, hm.B + (size_t)(g + 1) * hn, NMV);
        }
        // need: the fewest started matvecs for which everything up to the end of this chunk, minus what the
        // finished matvecs have consumed, fits in the budget. cur matvecs started = matvecs 0 .. cur - 2 are done.
        std::vector<double> consumed(NMV + 2, 0.0);          // bytes of the chunks of matvecs < cur - 1
        for (int cur = 2; cur <= NMV + 1; ++cur) {
            consumed[cur] = consumed[cur - 1];
            for (const Chunk &ch : chunks) if (ch.mv == cur - 2) consumed[cur] += (double)ch.n16 * 16;
        }
        double cum = 0;
        for (Chunk &ch : chunks) {
            cum += (double)ch.n16 * 16;
            int need = 0;
            while (need < NMV && cum - consumed[need] > l2_mb * 1048576) ++need;
            ch.need = need;
        }
        d_chunks = zalloc<Chunk>(chunks.size());
        CK(cudaMemcpy(d_chunks, chunks.data(), chunks.size() * sizeof(Chunk), cudaMemcpyHostToDevice));
        CK(cudaEventCreateWithFlags(&ev_begin, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&ev_end, cudaEventDisableTiming));
        CK(cudaStreamCreate(&s2)); sink = zalloc<unsigned>(64);
    }
    int *prog() { return conveying ? st : nullptr; }
    void conveyor_begin(bool head) {
        conveying = lead > 0 && !profile && skip == 0;
        mv = 0;
        if (!conveying) return;
        CK(cudaEventRecord(ev_begin, s)); CK(cudaStreamWaitEvent(s2, ev_begin, 0));     // s2 joins the capture
        const int nc = head ? (int)chunks.size() : n_layer_chunks;
#define PF_CASE(U) case U: if (pf_carve >= 0) { CK(cudaFuncSetAttribute((const void *)k_prefetch<U>, cudaFuncAttributePreferredSharedMemoryCarveout, pf_carve)); } else same_carveout((const void *)k_prefetch<U>); k_prefetch<U><<<pf_blocks, pf_threads, 0, s2>>>(d_chunks, nc, pf_sleep, st, sink); break;
        switch (pf_u) { PF_CASE(1) PF_CASE(2) PF_CASE(3) PF_CASE(4) PF_CASE(6) PF_CASE(8) PF_CASE(16)
            default: fprintf(stderr, "ENGINE_PF_U must be 1, 2, 3, 4, 6, 8 or 16\n"); exit(1); }
#undef PF_CASE
    }
    void conveyor_end() {
        if (!conveying) return;
        CK(cudaEventRecord(ev_end, s2)); CK(cudaStreamWaitEvent(s, ev_end, 0));         // and joins back
        conveying = false;
    }

    // Speculative head (experiment): exact logits for a hot subset of the vocabulary on the critical path; the full
    // head for the same input runs in the background of the next step on its own stream.
    int n_hot = 0; int *hot_map = nullptr; QMat hot = {}; float *snap = nullptr; Top *blk_full = nullptr;
    cudaStream_t s3 = nullptr; cudaEvent_t ev3a, ev3b; bool verify = false, verifying = false;
    int verify_blocks = 128;
    void load_hot(const char *path) {
        FILE *f = fopen(path, "rb"); if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(1); }
        fseek(f, 0, SEEK_END); n_hot = (int)(ftell(f) / 4); fseek(f, 0, SEEK_SET);
        std::vector<int> ids(n_hot); fread(ids.data(), 4, n_hot, f); fclose(f);
        hot_map = zalloc<int>(n_hot); CK(cudaMemcpy(hot_map, ids.data(), n_hot * 4, cudaMemcpyHostToDevice));
        uint32_t *w = zalloc<uint32_t>((size_t)(H / 8) * n_hot); uint16_t *sc_ = zalloc<uint16_t>((size_t)(H / 64) * n_hot), *bi = zalloc<uint16_t>((size_t)(H / 64) * n_hot);
        const size_t nw = (size_t)(H / 8) * n_hot, ns = (size_t)(H / 64) * n_hot;
        k_gather<uint32_t><<<(unsigned)((nw + 255) / 256), 256, 0, s>>>(headm.W, V, hot_map, n_hot, H / 8, w);
        k_gather<uint16_t><<<(unsigned)((ns + 255) / 256), 256, 0, s>>>(headm.S, V, hot_map, n_hot, H / 64, sc_);
        k_gather<uint16_t><<<(unsigned)((ns + 255) / 256), 256, 0, s>>>(headm.B, V, hot_map, n_hot, H / 64, bi);
        CK(cudaStreamSynchronize(s));
        hot = {w, sc_, bi}; snap = zalloc<float>(2 * H); blk_full = zalloc<Top>(1024);
        CK(cudaStreamCreate(&s3));
        CK(cudaEventCreateWithFlags(&ev3a, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&ev3b, cudaEventDisableTiming));
    }

    // Query heads per attention block (1, 2, 4). One head per block is fastest while the context is short (the
    // arithmetic spreads over more SMs), two once it is long (each cached row is read half as often); the graphs
    // exist in both forms and the host switches at attn_switch positions. ENGINE_ATTN_HPB pins one value.
    int attn_hpb = 1, attn_switch = 512, attn_pin = 0;
    bool fused_attn = false;  // true (ENGINE_ATTN_OLD=1): the single-kernel attention, 8 blocks, float cache; for A/B
    FILE *dump = nullptr;  // ENGINE_DUMP=<file>: append h and r (2 x H fp32) before every head, for offline analysis
    int skip = 0;         // ablation mask (timing only, output becomes garbage): bit per kernel class

    void reset() {
        for (Layer &l : L) {
            if (l.delta) { CK(cudaMemset(l.saved, 0, 4 * CONV * sizeof(float))); CK(cudaMemset(l.S, 0, (size_t)LH * LD * LD * sizeof(float))); }
        }
        CK(cudaMemset(st, 0, 4 * sizeof(int)));
    }

    cudaGraphExec_t capture(bool head) {
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        step(head);
        CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
        return ge;
    }

    // Thread layout per matvec kind (in, out, gate+up, down): index into the (rows per block, slices) table below.
    // Defaults are the best of the in-engine sweeps with the conveyor on (bench/results/layout-sweep-v2.txt, -v3.txt).
    // With the 9B dimensions only a short sweep was run: the layouts are within noise of each other except down
    // (K = 12288), where the four-row kernel is a few percent ahead.
    int cfg[5] = {10, 4, 32, H > 2048 ? 10 : 4, 10};   // in (DeltaNet layers), out, gate+up, down, in (attention layers)
    template <int K, int MODE, int EP = 0> void matvec(int c, const QMat &m, const float *xin, const float *rr, const float *w, float *hout,
                                       int add, float *y, int N) {
        int *pr = prog(); const int tag = ++mv;
        switch (c) {
#define MV_CASE(i, R, SL) case i: dyn_smem = qmv_dyn_bytes(K, R, SL, 1); go(k_qmv2<K, R, SL, MODE, 1, EP>, (N + R - 1) / R, R * SL, m.W, m.S, m.B, xin, rr, w, hout, add, y, N, pr, tag); break;
        // (2 = 32x32 and 7 = 64x16 were removed: 1024-thread blocks leave 64 registers per thread, too few.)
        MV_CASE(0, 32, 8) MV_CASE(1, 32, 16) MV_CASE(3, 16, 16) MV_CASE(4, 16, 32)
        MV_CASE(5, 64, 4) MV_CASE(6, 64, 8) MV_CASE(8, 16, 8) MV_CASE(9, 8, 32)
#undef MV_CASE
#define MV_CASE4(i, R, SL) case i: dyn_smem = qmv_dyn_bytes(K, R, SL, 4); go(k_qmv2<K, R, SL, MODE, 4, EP>, (N / 4 + R - 1) / R, R * SL, m.W, m.S, m.B, xin, rr, w, hout, add, y, N, pr, tag); break;
        MV_CASE4(10, 16, 32) MV_CASE4(11, 8, 32) MV_CASE4(12, 16, 16) MV_CASE4(13, 4, 32) MV_CASE4(14, 2, 32) MV_CASE4(15, 8, 16)
        // One block per SM or fewer (128 blocks) is what gate+up wants; block sizes that are not a power of two
        // times 3 at most measured clearly slower (bench/results/layout-sweep-v3.txt).
        MV_CASE4(24, 24, 32) MV_CASE4(32, 24, 16)
        // More rows per block, for the wider matrices of the 9B dimensions (twice the rows per matvec).
        MV_CASE4(40, 48, 8) MV_CASE4(41, 32, 16) MV_CASE4(42, 32, 8) MV_CASE4(43, 64, 8)
#undef MV_CASE4
        default: fprintf(stderr, "unknown layout %d\n", c); exit(1);
        }
    }

    // One step at the device-side position st[0]. The token is read from tok[0] on the GPU.
    // head: compute logits + argmax -> tok[0], out[st[1]].
    // The residual stream alternates between h and h2: every fused residual+norm reads one and writes the other.
    // Launch on the compute stream with Programmatic Dependent Launch: the kernel may start while its
    // predecessor is still running and waits for it in PDL_SYNC, which takes the launch latency out of the
    // serial chain (bench/results/pdl.txt: 1.60 -> 1.21 us per short kernel).
    // In the full engine PDL measured neutral without the conveyor and 5 % slower with it, so it is off by default.
    bool pdl = false;
    template <class T> struct ident { using type = T; };
    // Kernels whose L1 / shared-memory split differs cannot have blocks on the same SM at the same time, so a
    // prefetch block would take its SM away from every compute kernel (bench/results/conveyor-sweep-v3.txt). All kernels
    // of the step therefore get the same carveout. carve < 0 keeps the driver's per-kernel choice.
    int carve = 50;
    std::vector<const void *> carved;
    void same_carveout(const void *k) {
        if (carve < 0 || std::find(carved.begin(), carved.end(), k) != carved.end()) return;
        CK(cudaFuncSetAttribute(k, cudaFuncAttributePreferredSharedMemoryCarveout, carve));
        carved.push_back(k);
    }
    // Dynamic shared memory of the next launch (set by matvec for the kernels that need it, consumed by go).
    size_t dyn_smem = 0;
    std::vector<const void *> dyn_set;
    template <class... A> void go(void (*k)(A...), int grid, int block, typename ident<A>::type... a) {
        same_carveout((const void *)k);
        const size_t dyn = dyn_smem; dyn_smem = 0;
        if (dyn && std::find(dyn_set.begin(), dyn_set.end(), (const void *)k) == dyn_set.end()) {
            CK(cudaFuncSetAttribute((const void *)k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dyn));
            dyn_set.push_back((const void *)k);
        }
        cudaLaunchConfig_t cfg = {};
        cfg.gridDim = dim3(grid); cfg.blockDim = dim3(block); cfg.dynamicSmemBytes = dyn; cfg.stream = s;
        cudaLaunchAttribute attr[1];
        attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
        attr[0].val.programmaticStreamSerializationAllowed = 1;
        cfg.attrs = attr; cfg.numAttrs = pdl ? 1 : 0;
        CK(cudaLaunchKernelEx(&cfg, k, a...));
    }

    void step(bool head) {
        float *hc = h, *hn = h2;
        conveyor_begin(head);
        if (head && n_hot && verify && !profile) {           // full head on the previous step's input, in the background
            CK(cudaEventRecord(ev3a, s)); CK(cudaStreamWaitEvent(s3, ev3a, 0));
            k_head<<<verify_blocks, 256, 0, s3>>>(headm.W, headm.S, headm.B, nullptr, nullptr, nullptr, blk_full, V, nullptr, snap, 1, st);
            verifying = true;
        }
        go(k_embed, 1, 256, embed.W, embed.S, embed.B, tok, h); tick(0);
        for (int i = 0; i < LAYERS; ++i) {
            Layer &l = L[i];
            const int n_in = l.delta ? N_IN : N_QKV, add = i != 0;
            if (!(skip & 1)) matvec<H, 1>(cfg[l.delta ? 0 : 4], l.in, hc, r, l.in_norm, hn, add, proj, n_in); tick(2);
            if (add) std::swap(hc, hn);
            if (l.delta) {
                if (!(skip & 2)) go(k_gdn4, LH * GDB, 32 * LD / GDB, proj, (const float4 *)l.convw, (float4 *)l.saved, l.a_log, l.dt_bias, l.S, ybuf, szbuf, st); tick(3);
            } else {
                if (!(skip & 4) && fused_attn) go(k_attn3, QH, 1024, proj, l.q_norm, l.k_norm, cs, sn, l.Kc, l.Vc, sc, mix, st, ctx);
                if (!(skip & 4) && !fused_attn) {
                    if (attn_hpb == 1) go(k_attn_x<1>, QH * (ctx / CH), 512, proj, l.q_norm, l.k_norm, cs, sn, l.K16, l.V16, mpart, lpart, opart, mix, st, ctx);
                    else if (attn_hpb == 2) go(k_attn_x<2>, QH / 2 * (ctx / CH), 512, proj, l.q_norm, l.k_norm, cs, sn, l.K16, l.V16, mpart, lpart, opart, mix, st, ctx);
                    else go(k_attn_x<4>, QH / 4 * (ctx / CH), 512, proj, l.q_norm, l.k_norm, cs, sn, l.K16, l.V16, mpart, lpart, opart, mix, st, ctx);
                    go(k_attn_c, QH * CDP, 512, proj, mpart, lpart, opart, mix, st, ctx);
                }
                tick(4);
            }
            if (!(skip & 8)) {
                if (l.delta) matvec<H, 3>(cfg[1], l.out, ybuf, szbuf, l.gnorm, nullptr, 0, r, H);
                else matvec<H, 0>(cfg[1], l.out, mix, nullptr, nullptr, nullptr, 0, r, H);
            }
            tick(5);
            if (!(skip & 16)) matvec<H, 1, 1>(cfg[2], l.gu, hc, r, l.post_norm, hn, 1, act, N_GU); tick(6);
            std::swap(hc, hn);
            if (!(skip & 32)) matvec<INTER, 0>(cfg[3], l.down, act, nullptr, nullptr, nullptr, 0, r, H); tick(7);
        }
        if (!head) { go(k_advance, 1, 1, st); conveyor_end(); return; }
        if (dump) {                                          // head input (residual stream and last MLP output) per step
            std::vector<float> buf(2 * H);
            CK(cudaStreamSynchronize(s));
            CK(cudaMemcpy(buf.data(), hc, H * sizeof(float), cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(buf.data() + H, r, H * sizeof(float), cudaMemcpyDeviceToHost));
            fwrite(buf.data(), sizeof(float), 2 * H, dump);
        }
        if (n_hot) {
            if (!(skip & 64)) go(k_head, (n_hot + 255) / 256, 256, hot.W, hot.S, hot.B, hc, r, norm, blk, n_hot, hot_map, snap, 0, st); tick(8);
            if (verifying) { CK(cudaEventRecord(ev3b, s3)); CK(cudaStreamWaitEvent(s, ev3b, 0)); verifying = false; }
            go(k_argmax2, 1, 1024, blk, (n_hot + 255) / 256, tok, out, margin, st); tick(9);
        } else {
            if (!(skip & 64)) go(k_head, (V + 255) / 256, 256, headm.W, headm.S, headm.B, hc, r, norm, blk, V, nullptr, nullptr, 0, st); tick(8);
            go(k_argmax2, 1, 1024, blk, (V + 255) / 256, tok, out, margin, st); tick(9);
        }
        conveyor_end();
    }
};

using clk = std::chrono::steady_clock;
static double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

// v1.exe <weights dir> <new tokens> <prompt id> <prompt id> ...
// Environment: ENGINE_CFG=<a,b,c,d> selects the matvec layouts, ENGINE_PROFILE=1 adds a per-kernel profile,
// ENGINE_EAGER=1 disables graph replay, ENGINE_LEAD=0 turns the weight conveyor off (ENGINE_PF_BLOCKS,
// ENGINE_PF_THREADS, ENGINE_PF_U, ENGINE_L2_MB, ENGINE_HEAD_MB tune it, ENGINE_PF_STATS=1 reports late chunks),
// ENGINE_SKIP=<mask> ablates kernels.
#ifndef SLIPSTREAM_NO_MAIN        // engine/v2.cu includes this file for its kernels and loader
int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: v1 <weights dir> <new tokens> <id> [id ...]\n"); return 2; }
    const int n_new = atoi(argv[2]);
    std::vector<int> prompt;
    for (int i = 3; i < argc; ++i) prompt.push_back(atoi(argv[i]));
    Engine e;
    auto t0 = clk::now();
    e.load(argv[1], getenv("ENGINE_CTX") ? atoi(getenv("ENGINE_CTX")) : 4096);
    if (getenv("ENGINE_SKIP")) e.skip = atoi(getenv("ENGINE_SKIP"));
    if (getenv("ENGINE_PDL")) e.pdl = true;
    { cudaDeviceProp pr; int dev = 0; CK(cudaGetDevice(&dev)); CK(cudaGetDeviceProperties(&pr, dev));
      if (e.pdl && pr.major < 9) {                       // the kernels carry no griddepcontrol there: see PDL_SYNC
          e.pdl = false;
          fprintf(stderr, "[pdl] this card is sm_%d%d: programmatic dependent launch is off (it needs sm_90)\n",
                  pr.major, pr.minor);
      } }
    if (getenv("ENGINE_ATTN_OLD")) e.fused_attn = true;
    if (getenv("ENGINE_ATTN_HPB")) e.attn_pin = e.attn_hpb = atoi(getenv("ENGINE_ATTN_HPB"));
    if (getenv("ENGINE_ATTN_SWITCH")) e.attn_switch = atoi(getenv("ENGINE_ATTN_SWITCH"));
    if (getenv("ENGINE_CFG")) { if (sscanf(getenv("ENGINE_CFG"), "%d,%d,%d,%d,%d", &e.cfg[0], &e.cfg[1], &e.cfg[2], &e.cfg[3], &e.cfg[4]) < 5) e.cfg[4] = e.cfg[0]; }
    if (getenv("ENGINE_LEAD")) e.lead = atoi(getenv("ENGINE_LEAD"));
    if (getenv("ENGINE_PF_BLOCKS")) e.pf_blocks = atoi(getenv("ENGINE_PF_BLOCKS"));
    if (getenv("ENGINE_ALIAS")) e.alias_layers();
    if (getenv("ENGINE_CARVE")) e.carve = atoi(getenv("ENGINE_CARVE"));
    if (getenv("ENGINE_PF_THREADS")) e.pf_threads = atoi(getenv("ENGINE_PF_THREADS"));
    if (getenv("ENGINE_PF_U")) e.pf_u = atoi(getenv("ENGINE_PF_U"));
    if (getenv("ENGINE_PF_SLEEP")) e.pf_sleep = atoi(getenv("ENGINE_PF_SLEEP"));   // ns between polls of a waiting prefetcher
    if (getenv("ENGINE_PF_CARVE")) e.pf_carve = atoi(getenv("ENGINE_PF_CARVE"));   // experiment: own carveout = own SMs
    if (getenv("ENGINE_HEAD_MB")) e.head_mb = atof(getenv("ENGINE_HEAD_MB"));
    if (getenv("ENGINE_L2_MB")) e.l2_mb = atof(getenv("ENGINE_L2_MB"));
    if (getenv("ENGINE_STATE_PF")) e.state_pf = true;
    if (getenv("ENGINE_HOT")) e.load_hot(getenv("ENGINE_HOT"));
    if (getenv("ENGINE_VERIFY")) { e.verify = true; e.verify_blocks = atoi(getenv("ENGINE_VERIFY")); }
    e.build_chunks();
    if (getenv("ENGINE_DUMP")) e.dump = fopen(getenv("ENGINE_DUMP"), "ab");
    const bool eager = getenv("ENGINE_EAGER") != nullptr || e.dump;
    CK(cudaDeviceSynchronize());
    if (!eager) {
        for (int v = 0; v < 2; ++v) {
            if (!e.attn_pin) e.attn_hpb = v + 1;
            e.g_nohead[v] = e.capture(false); e.g_head[v] = e.capture(true);
        }
        CK(cudaStreamSynchronize(e.s)); e.reset();
    }
    int at = 0;                                              // position of the next step
    auto launch = [&](bool head) {
        const int v = at++ >= e.attn_switch;
        if (eager) { if (!e.attn_pin) e.attn_hpb = v + 1; e.step(head); }
        else CK(cudaGraphLaunch(head ? e.g_head[v] : e.g_nohead[v], e.s));
    };
    auto t1 = clk::now();
    // Prompt: one token at a time (no batched prefill yet). The last prompt token yields the first new token.
    for (size_t i = 0; i < prompt.size(); ++i) {
        CK(cudaMemcpyAsync(e.tok, &prompt[i], sizeof(int), cudaMemcpyHostToDevice, e.s));
        const bool head = i + 1 == prompt.size();
        launch(head);
    }
    CK(cudaStreamSynchronize(e.s));
    auto t2 = clk::now();
    // Decode: every step is enqueued without the host waiting; tokens go GPU -> GPU.
    const int sync_every = getenv("ENGINE_SYNC_EVERY") ? atoi(getenv("ENGINE_SYNC_EVERY")) : 0;   // experiment: bound the launch queue
    for (int k = 1; k < n_new; ++k) {
        launch(true);
        if (sync_every && k % sync_every == 0) {
            CK(cudaStreamSynchronize(e.s));
            if (getenv("ENGINE_TRACE")) {                    // experiment: time per window of sync_every steps
                static auto last = t2; const auto now = clk::now();
                printf("WINDOW %d: %.1f us/step\n", k, std::chrono::duration<double, std::micro>(now - last).count() / sync_every);
                last = now;
            }
        }
    }
    CK(cudaStreamSynchronize(e.s));
    auto t3 = clk::now();
    std::vector<int> out(n_new);
    CK(cudaMemcpy(out.data(), e.out, n_new * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<float> mg(n_new);
    CK(cudaMemcpy(mg.data(), e.margin, n_new * sizeof(float), cudaMemcpyDeviceToHost));
    printf("MARGINS:");
    for (float v : mg) printf(" %.4f", v);
    printf("\n");
    if (getenv("ENGINE_PROFILE")) {
        // Profile pass: repeat decode steps with a sync after every kernel. Timings include the sync cost.
        const int steps = 32; e.profile = true; e.last = clk::now();
        for (int k = 0; k < steps; ++k) e.step(true);
        const char *names[10] = {"embed", "norm+act", "qmv in (qkv..)", "gdn", "attn prep+attn", "qmv out", "qmv gate+up", "qmv down", "qmv head", "argmax"};
        double total = 0; for (double v : e.prof) total += v;
        for (int i = 0; i < 10; ++i) printf("PROFILE: %-16s %9.1f us/step  %5.1f %%\n", names[i], e.prof[i] / steps, 100 * e.prof[i] / total);
        printf("PROFILE: %-16s %9.1f us/step\n", "total", total / steps);
    }
    if (getenv("ENGINE_PF_STATS")) { int h[ST_N]; CK(cudaMemcpy(h, e.st, sizeof h, cudaMemcpyDeviceToHost));
        printf("LATE by matvec:"); for (int m = 0; m < NMV; ++m) if (h[ST_LATE + m]) printf(" %d:%d", m, h[ST_LATE + m]); printf("\n");
        printf("WAITED by matvec:"); for (int m = 0; m <= NMV; ++m) if (h[ST_WAIT + m]) printf(" %d:%d", m, h[ST_WAIT + m]); printf("\n"); }
    { int stv[8]; CK(cudaMemcpy(stv, e.st, sizeof stv, cudaMemcpyDeviceToHost)); if (e.lead) printf("CONVEYOR: %d blocks, budget %.0f MB, chunks %d: %d waited for the budget, %d skipped as too late, %d waits expired\n", e.pf_blocks, e.l2_mb, stv[6], stv[4], stv[5], stv[3]); }
    if (e.dump) fclose(e.dump);
    printf("TOKENS:");
    for (int v : out) printf(" %d", v);
    printf("\n");
    printf("TIME: load %.0f ms, prompt %zu tokens %.2f ms (TTFT), decode %d tokens %.2f ms = %.1f tok/s (%.1f us/step)\n",
           ms(t0, t1), prompt.size(), ms(t1, t2), n_new - 1, ms(t2, t3), (n_new - 1) / ms(t2, t3) * 1e3, ms(t2, t3) / (n_new - 1) * 1e3);
    return 0;
}
#endif
