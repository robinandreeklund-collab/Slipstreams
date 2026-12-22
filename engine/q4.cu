// Slipstream on Qwen4-35B-A3B, first version: every stage of the forward pass as its own kernel, in the order of
// tools/q4_ref.py, on the weights engine/pack_q4.py wrote. This version exists to be right: it is checked value by
// value against the reference (tools/compare_q4.py) and is the base the fused and batched graph is measured against.
//
//   q4.exe <packed dir> <tag> --tokens a,b,c [--new n] [--streams b] [--ctx c] [--dump out.json] [--hs out.bin]
//   q4.exe random t4 --tokens ...        random weights in the built sizes (t3, t3p5 or t4 tiles): timing only
//
// --dump: per position the residual norm after every layer, the chosen experts and the top logits (stream 0).
// --hs: the residual streams of stream 0 after every layer as raw floats, [position][layer][4 H], which
// tools/q4_ref.py --force follows layer by layer.
//
// Built with the -D flags of <packed dir>/dims.txt. All streams run the same tokens here (their picks must agree).
// The matrix products are k_mmq of engine/v2.cu (trellis-coded tiles, int8 activations, integer sums on the tensor
// cores) and k_mmx below, the same product for a matrix chosen per job: the experts of a layer are one tile array and
// a job names an expert and the streams it serves. The n-gram table stays in host memory that the device addresses
// directly (bench/ngramprobe.cu: 16 rows cost 3 us more than from device memory).
#define V2_NO_MAIN
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <atomic>
#include <thread>
#include <immintrin.h>
#include <windows.h>                                         // file mappings for the n-gram table
// PROGRAMMATIC LAUNCH. Every captured graph turns its kernel-to-kernel edges programmatic, and every kernel starts by
// waiting for the one before it to finish with its writes seen (griddepcontrol.wait; nothing at all when it was not
// launched that way) and then releasing the one after it (launch_dependents): that kernel's blocks are placed on the
// card while this one runs and sit at their own wait, so the gap between two kernels - a grid retired, the next one
// issued and its blocks scheduled - is spent while there is still work. Nothing is read before the wait, so the
// arithmetic is the same to the bit.
// Every kernel releases the next one as soon as its own wait is over (not before it: placed several deep they were slower). A
// step 2,420 -> 2,326 us against the rule before, which let only grids of one block a multiprocessor release early. In a wide
// launch the blocks that only wait take room from the work, so the graphs of more than Q4_PDLB columns keep ordinary edges,
// those of drafted rounds only above Q4_PDLR: 64 to 104 columns at 32 streams, 1.8 % more tokens a second of everyday text.
// A kernel must not leave a block before its wait: the one after next may read what the kernel before wrote.
// Q4_PDL, Q4_PDLC, D_PDL=0: ordinary edges in a step's, a chunk's or the drafter's graphs.
// Asking for a product's first weights before the wait (V2_PDLW=1) costs registers and gave the gain back.
#define PDL_WAIT() do { asm volatile("griddepcontrol.wait;" ::: "memory"); \
                        asm volatile("griddepcontrol.launch_dependents;"); } while (0)
#define V2_GSELF 1                                         // the products scale a slice's integers in the warp that summed them
#include "v2.cu"
#include <fstream>
#include <iterator>

// kind: 0 a step, 1 a chunk (a launch of many columns), 2 the drafter's passes; Q4_PDL, Q4_PDLC, D_PDL switch each.
static void pdl_edges(cudaGraph_t g, int kind = 0, int cols = 1, bool round = false) {
    static const char *nm[3] = {"Q4_PDL", "Q4_PDLC", "D_PDL"};
    if (getenv(nm[kind]) && !atoi(getenv(nm[kind]))) return;
    static const int most = getenv("Q4_PDLB") ? atoi(getenv("Q4_PDLB")) : 64, mostr = getenv("Q4_PDLR") ? atoi(getenv("Q4_PDLR")) : 128; if (cols > (round ? mostr : most)) return;
    size_t n = 0; CK(cudaGraphGetEdges(g, nullptr, nullptr, nullptr, &n));
    std::vector<cudaGraphNode_t> f(n), t(n); std::vector<cudaGraphEdgeData> d(n);
    CK(cudaGraphGetEdges(g, f.data(), t.data(), d.data(), &n));
    std::vector<cudaGraphNode_t> rf, rt; std::vector<cudaGraphEdgeData> od, pd;
    cudaGraphEdgeData p = {}; p.from_port = cudaGraphKernelNodePortProgrammatic; p.type = cudaGraphDependencyTypeProgrammatic;
    for (size_t i = 0; i < n; ++i) {
        cudaGraphNodeType a, b; CK(cudaGraphNodeGetType(f[i], &a)); CK(cudaGraphNodeGetType(t[i], &b));
        if (a != cudaGraphNodeTypeKernel || b != cudaGraphNodeTypeKernel || d[i].type || d[i].from_port) continue;
        rf.push_back(f[i]); rt.push_back(t[i]); od.push_back(d[i]); pd.push_back(p);
    }
    if (rf.empty()) return;
    CK(cudaGraphRemoveDependencies(g, rf.data(), rt.data(), od.data(), rf.size()));
    CK(cudaGraphAddDependencies(g, rf.data(), rt.data(), pd.data(), rf.size()));
}

#include <set>
#include <xmmintrin.h>                                       // _mm_prefetch of the n-gram rows
namespace q4 {
constexpr int nH = Q4_H, nHC = Q4_HC, nR = Q4_R, nL = Q4_LAYERS, nV = Q4_V, tEOS = Q4_EOS, K4 = nHC * nH;
constexpr int gKH = Q4_KH, gVH = Q4_VH, gLD = Q4_LD, gCONV = (2 * gKH + gVH) * gLD, gNIN = gCONV + gVH * gLD + 2 * gVH, gOUT = gVH * gLD;
constexpr int aQH = Q4_QH, aKVH = Q4_KVH, aHD = Q4_HD, aROT = Q4_ROT, aIH = Q4_IH, aID = Q4_ID, aBUDGET = Q4_BUDGET, aRATIO = Q4_RATIO;
constexpr int aNQKV = aQH * 2 * aHD + 2 * aKVH * aHD + (aIH + 1) * aID, aOUT = aQH * aHD, aIDX = aQH * 2 * aHD + 2 * aKVH * aHD;
constexpr int mE = Q4_E, mTOPK = Q4_TOPK, mI = Q4_I, mSI = Q4_SI;
constexpr int pLAYER = Q4_PLE_LAYER, pHEADS = Q4_HEADS, pROWS = (Q4_NGRAM - 1) * pHEADS, pD = nH / pROWS, pRING = (Q4_PLE_K - 1) * Q4_NGRAM;
constexpr int MIXN = (nR + nHC + 15) / 16 * 16;             // rows of a residual gate's product: down, inject, padding
constexpr float eps = (float)Q4_EPS;
#ifndef Q4_EQB
#define Q4_EQB 8
#endif
#ifndef Q4_EQS
#define Q4_EQS 4
#endif
#ifndef Q4_GS
#define Q4_GS 4
#endif
// Q4_HALF: the recurrent state's rows in half precision. The state is read in full at every position and is the
// one thing on the card whose size decides whether it stays in L2, so halving it is worth more than the traffic
// it saves. Not bit-identical: a row is rounded to 11 bits of mantissa every time it is written, which has to be
// measured against the reference tokens and not assumed. The outputs are rounded harder than that already.
#ifndef Q4_HALF
#define Q4_HALF 0
#endif
// Q4_NOWRITE: the chunk path without its state write. The answers are wrong; the point is the clock, as the
// ceiling on what deferring that write could ever be worth before the work of deferring it is done.
#ifndef Q4_NOWRITE
#define Q4_NOWRITE 0
#endif
#if Q4_HALF
typedef __half Sty;
__device__ __forceinline__ float sld(const Sty *p, size_t i) { return __half2float(p[i]); }
__device__ __forceinline__ void sst(Sty *p, size_t i, float v) { p[i] = __float2half(v); }
#else
typedef float Sty;
__device__ __forceinline__ float sld(const Sty *p, size_t i) { return p[i]; }
__device__ __forceinline__ void sst(Sty *p, size_t i, float v) { p[i] = v; }
#endif
#ifndef Q4_SLMAX
#define Q4_SLMAX 16
#endif
__host__ __device__ constexpr int EQ(int k) { return k >= 8192 ? Q4_EQB : Q4_EQS; }       // values per thread of emit_q, so that a block holds the vector
static_assert(Q4_NGRAM == 3 && Q4_PLE_K == 4 && nHC == 4, "n-gram context of three tokens, convolution of four taps, four residual streams");
static_assert(nHC * 64 == 256 && nR % 8 == 0 && nH % 512 == 0 && K4 % 512 == 0 && gOUT % 512 == 0 && aOUT % 512 == 0 && mI % 512 == 0 && mSI % 512 == 0, "columns in tiles of 512");
static_assert(gNIN % 16 == 0 && aNQKV % 16 == 0 && nR % 16 == 0 && nV % 16 == 0 && nH % pROWS == 0, "rows in sets of 16");
static_assert((gLD & (gLD - 1)) == 0 && (aHD & (aHD - 1)) == 0 && (aID & (aID - 1)) == 0 && aROT <= aID && mE <= 1024 && mE % 8 == 0 && mTOPK <= 32, "block reductions");
static_assert(K4 / EQ(K4) <= 1024 && (K4 / EQ(K4) / 32) % 4 == 0, "a residual gate's vector in one block, its four streams in whole warps");

// ---------------------------------------------------------------- small pieces
__device__ __forceinline__ float softplus(float x) { return x > 20.0f ? x : log1pf(expf(x)); }
// Sum of v over the caller's quarter of the block (one of the four residual streams). wsum: [blockDim / 32].
__device__ float quarter_sum(float v, float *wsum) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int warp = threadIdx.x >> 5, wq = blockDim.x / 128;
    if ((threadIdx.x & 31) == 0) wsum[warp] = v;
    __syncthreads();
    float s = 0;
    for (int i = 0; i < wq; ++i) s += wsum[warp / wq * wq + i];
    __syncthreads();
    return s;
}
// dst = rotary(src * rsqrt(mean(src^2) + eps) * w) for a vector of n values: the first aROT values are rotated by pos.
__device__ void norm_rot(const float *src, int n, const float *w, int pos, const float *invf, float *dst) {
    float ss = 0;
    for (int d = 0; d < n; ++d) ss = fmaf(src[d], src[d], ss);
    const float inv = 1.0f / sqrtf(ss / n + eps);
    for (int j = 0; j < aROT / 2; ++j) {
        const float f = (float)pos * invf[j], c = cosf(f), s = sinf(f);
        const float a = src[j] * inv * w[j], b = src[j + aROT / 2] * inv * w[j + aROT / 2];
        dst[j] = a * c - b * s; dst[j + aROT / 2] = b * c + a * s;
    }
    for (int d = aROT; d < n; ++d) dst[d] = src[d] * inv * w[d];
}

// ---------------------------------------------------------------- the product for a matrix chosen per job
// T holds the tiles of mE matrices of N rows one after the other; a job is an expert and up to eight streams that
// read it (-1: unused). x8 / xt are indexed by stream, y by job: y[job * 8 + slot][ystride]. Otherwise k_mmq.
// Streams that chose the same expert share a job, so its weights are read once for up to eight of them.
struct XJob { int expert, stream[8], pad[7]; };
static_assert(sizeof(XJob) == 64 && mE % 4 == 0, "a job is four 16-byte words; the router's logits are read four at a load");
template <int CODE>
__global__ void k_mmx(const unsigned char *T, const signed char *x8, const float *xt, const float *srow, float *y, const XJob *jobs,
                      int N, int K, int njobs, int RW, int SL, int ystride, const int *live, int ng = 1, int xts = 2, int early = 0,
                      const int *gsel = nullptr, int gnsel = 0, XJob *gj1 = nullptr, XJob *gj2 = nullptr, int *gloc = nullptr, int *gnj = nullptr, unsigned *gmask = nullptr) {
    extern __shared__ int ipart[];                           // [RW][SL][32 lanes][4]
    constexpr int W = CODE == 2 ? 24 : CODE == 3 ? 28 : 32, KS = CODE == 2 ? 12 : CODE == 3 ? 6 : 8, CW = CODE == 2 ? 24 : CODE == 3 ? 12 : 16;
    constexpr float CEN = CODE == 2 ? 32347.0f / 256.0f : CODE == 3 ? 21.0f : 28.5f;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int rw = warp / SL, sl = warp % SL, rb = blockIdx.x / njobs, jb = blockIdx.x % njobs, KT = K / 512;
    // early: the jobs and the first tile's coarse words before the wait. Every edge between two kernels of the graph
    // is programmatic (pdl_edges), the ones from another stream too, so a kernel may start while each of its
    // parents is still running (past its own wait): only what the parents' parents wrote is complete. The experts'
    // down product qualifies (its one parent is the activation; the router is further back); the gate and up
    // product does not (the router's choice is one of its parents).
#ifndef Q4MX_EARLY
#define Q4MX_EARLY 1
#endif
    const bool ea = Q4MX_EARLY && early;
    if (!ea) PDL_WAIT();
    __shared__ XJob sJ; XJob &J = sJ;                     // in shared memory: indexed by a lane's column it was a 64-byte stack frame in local memory
    if (gsel && gmask && blockIdx.x != 0) {
        // gmask (Q4_XMASK, eight columns or fewer): the router has set bit b of gmask[e] for every column b that chose expert e.
        // The experts chosen are then the jobs, in rising order, and a job's slots are its mask's bits in rising order: the
        // tables block 0 writes below, read here without grouping anything.
        __shared__ unsigned pm[mE / 32];
        const int tid = threadIdx.x, lane = tid & 31;
        for (int base = 0; base < mE; base += blockDim.x) {
            const int e = base + tid; const unsigned m = e < mE ? __ldcg(gmask + e) : 0u;
            const unsigned bl = __ballot_sync(0xffffffffu, m != 0u);
            if (lane == 0 && e < mE) pm[e >> 5] = bl;
        }
        __syncthreads();
        int before = 0, wi = 0;
        for (; wi < mE / 32; ++wi) { const int c = __popc(pm[wi]); if (before + c > jb) break; before += c; }
        if (wi == mE / 32) return;                            // an empty job
        const int e = wi * 32 + (int)__fns(pm[wi], 0, jb - before + 1);
        unsigned m = __ldcg(gmask + e);
        if (tid == 0) J.expert = e;
        if (tid < 8) { int s = -1; for (int q = 0; m; ++q, m &= m - 1u) if (q == tid) { s = __ffs(m) - 1; break; } J.stream[tid] = s; }
    } else if (gsel) {
        // gsel: the router's choices (gnsel of them, eight columns or fewer), grouped per expert here instead of by
        // k4_group - a kernel less on the path. With eight columns or fewer an expert is chosen at most eight times,
        // so every expert chosen is one job: job j is the j-th smallest, its slots the choices that named it in
        // order. k4_group's tables exactly; block 0 writes them for the activation, the down product and the sum.
        __shared__ unsigned gm[mE / 32]; __shared__ int gs[64];
        const int tid = threadIdx.x;
        if (tid < mE / 32) gm[tid] = 0;
        __syncthreads();
        int e = -1, rank = 0, slot = 0;
        if (tid < gnsel) { e = gsel[tid]; gs[tid] = e; atomicOr(&gm[e >> 5], 1u << (e & 31)); }
        __syncthreads();
        int nd = 0;
        #pragma unroll
        for (int w = 0; w < mE / 32; ++w) nd += __popc(gm[w]);
        if (tid < gnsel) {
            rank = __popc(gm[e >> 5] & ((1u << (e & 31)) - 1u));
            for (int w = 0; w < (e >> 5); ++w) rank += __popc(gm[w]);
            for (int c = 0; c < tid; ++c) slot += gs[c] == e;
        }
        if (blockIdx.x == 0) {
            if (tid < gnsel && slot == 0) {
                XJob a; a.expert = e; for (int q = 0; q < 8; ++q) a.stream[q] = -1; for (int q = 0; q < 7; ++q) a.pad[q] = 0;
                gj1[rank] = a; gj2[rank] = a;
            }
            if (tid == 0) *gnj = nd;
            __syncthreads();
            if (tid < gnsel) { gj1[rank].stream[slot] = tid / mTOPK; gj2[rank].stream[slot] = rank * 8 + slot; gloc[tid] = rank * 8 + slot; }
        }
        if (jb >= nd) return;
        __shared__ int gjs[8], gje;
        if (tid < 8) gjs[tid] = -1;
        __syncthreads();
        if (tid < gnsel && rank == jb) { gjs[slot] = tid / mTOPK; if (slot == 0) gje = e; }
        __syncthreads();
        if (tid == 0) J.expert = gje;
        if (tid < 8) J.stream[tid] = gjs[tid];
    } else {
        if (jb >= *live) { if (ea) PDL_WAIT(); return; }    // the grid is laid out for the most jobs a step can have
        if (threadIdx.x < 16) ((int *)&J)[threadIdx.x] = ((const int *)(jobs + jb))[threadIdx.x];
    }
    __syncthreads();
    const int rs = rb * RW + rw;
    T += (size_t)J.expert * (N / 16) * KT * (W / 4) * 512; srow += (size_t)J.expert * N;
    const int kt0 = sl * KT / SL;
    uint32_t w0[Q4MX_EARLY ? CW : 1];
    if (ea && rs * 16 < N) {
        const uint4 *p0 = (const uint4 *)(T + ((size_t)rs * KT + kt0) * (W / 4) * 512) + lane;
        #pragma unroll
        for (int c = 0; c < CW / 4; ++c) { const uint4 v = p0[c * 32]; w0[4 * c] = v.x; w0[4 * c + 1] = v.y; w0[4 * c + 2] = v.z; w0[4 * c + 3] = v.w; }
    }
    if (ea) PDL_WAIT();
    const signed char *xp = J.stream[g] >= 0 ? x8 + (size_t)J.stream[g] * K : nullptr;
    int acc[4] = {};
    // A slice a group (ng == SL): the warp scales its own integers with its group's scale, asked for here.
    const bool gself = ng > 1 && ng == SL;
    float2 gq2[2] = {};
    if (gself) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) if (J.stream[2 * t + j] >= 0) gq2[j] = *(const float2 *)(xt + (size_t)J.stream[2 * t + j] * xts + sl * 2);
    }
    if (rs * 16 < N) for (int kt = sl * KT / SL; kt < (sl + 1) * KT / SL; ++kt) {
        uint32_t w[CW], fwv[4];
        const uint4 *p = (const uint4 *)(T + ((size_t)rs * KT + kt) * (W / 4) * 512) + lane;
        if (ea && kt == kt0) {
            #pragma unroll
            for (int i = 0; i < CW; ++i) w[i] = w0[i];
        } else {
            #pragma unroll
            for (int c = 0; c < CW / 4; ++c) { const uint4 v = p[c * 32]; w[4 * c] = v.x; w[4 * c + 1] = v.y; w[4 * c + 2] = v.z; w[4 * c + 3] = v.w; }
        }
        #pragma unroll
        for (int q = 0; q < 8; ++q) {
            if (CODE != 2 && !(q & 1)) { const uint4 v = p[(CW / 4 + q / 2) * 32]; fwv[0] = v.x; fwv[1] = v.y; fwv[2] = v.z; fwv[3] = v.w; }
            const uint4 xv = xp ? *(const uint4 *)(xp + kt * 512 + q * 64 + 16 * t) : make_uint4(0, 0, 0, 0);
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
                mma_u8s8(acc, a, f ? xv.z : xv.x, f ? xv.w : xv.y);
            }
        }
    }
    int *mine = ipart + ((size_t)(rw * SL + sl) * 32 + lane) * 4;
    if (gself) {
        float *mf = (float *)mine;
        const float c0 = CEN * (float)__float_as_int(gq2[0].x), c1 = CEN * (float)__float_as_int(gq2[1].x);
        mf[0] = ((float)acc[0] - c0) * gq2[0].y; mf[1] = ((float)acc[1] - c1) * gq2[1].y; mf[2] = ((float)acc[2] - c0) * gq2[0].y; mf[3] = ((float)acc[3] - c1) * gq2[1].y;
    } else { mine[0] = acc[0]; mine[1] = acc[1]; mine[2] = acc[2]; mine[3] = acc[3]; }
    __syncthreads();
    if (sl != 0 || rs * 16 >= N) return;
    if (gself) {
        const int r0 = rs * 16 + g, r1 = r0 + 8;
        float f[4] = {0, 0, 0, 0};
        for (int q = 0; q < SL; ++q) { const float *pq = (const float *)ipart + ((size_t)(rw * SL + q) * 32 + lane) * 4; f[0] += pq[0]; f[1] += pq[1]; f[2] += pq[2]; f[3] += pq[3]; }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (J.stream[2 * t + j] < 0) continue;
            float *ys = y + ((size_t)jb * 8 + 2 * t + j) * ystride;
            ys[r0] = f[j] * srow[r0]; ys[r1] = f[2 + j] * srow[r1];
        }
        return;
    }
    if (ng > 1) {                                            // a scale a group of the input (k4_emit_w): a group's integers are scaled before they are added
        const int r0 = rs * 16 + g, r1 = r0 + 8, spg = SL / ng;
        float f[4] = {0, 0, 0, 0};
        for (int gq = 0; gq < ng; ++gq) {
            int s[4] = {};
            for (int q = gq * spg; q < (gq + 1) * spg; ++q) { const int *pq = ipart + ((size_t)(rw * SL + q) * 32 + lane) * 4; s[0] += pq[0]; s[1] += pq[1]; s[2] += pq[2]; s[3] += pq[3]; }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int st = J.stream[2 * t + j];
                if (st < 0) continue;
                const float2 q = *(const float2 *)(xt + (size_t)st * xts + gq * 2);
                const float c = CEN * (float)__float_as_int(q.x);
                f[j] += ((float)s[j] - c) * q.y; f[2 + j] += ((float)s[2 + j] - c) * q.y;
            }
        }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (J.stream[2 * t + j] < 0) continue;
            float *ys = y + ((size_t)jb * 8 + 2 * t + j) * ystride;
            ys[r0] = f[j] * srow[r0]; ys[r1] = f[2 + j] * srow[r1];
        }
        return;
    }
    int s[4] = {};
    for (int q = 0; q < SL; ++q) { const int *pq = ipart + ((size_t)(rw * SL + q) * 32 + lane) * 4; s[0] += pq[0]; s[1] += pq[1]; s[2] += pq[2]; s[3] += pq[3]; }
    const int r0 = rs * 16 + g, r1 = r0 + 8;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {                            // the lane holds rows r0 and r1 of streams 2t and 2t + 1
        const int st = J.stream[2 * t + j];
        if (st < 0) continue;
        const float c = CEN * (float)__float_as_int(xt[(size_t)st * 2]), sc = xt[(size_t)st * 2 + 1];
        float *ys = y + ((size_t)jb * 8 + 2 * t + j) * ystride;
        ys[r0] = ((float)s[j] - c) * (sc * srow[r0]); ys[r1] = ((float)s[2 + j] - c) * (sc * srow[r1]);
    }
}

// k_mmq and k_mmx for a wide launch, with one scale a stream (GS false) or one a slice of the input (GS: a warp scales its
// own integers before they are added, as k_mmx's gself). There a block takes 16 rows a warp: it waits for its job, its
// inputs, its weights and its scales, and computes for a third of its time. Here a warp goes through MWR sets of 16 rows
// with the same inputs in registers, the next set's weights asked for while it computes. jobs null: streams 8 j to
// 8 j + 7 and one matrix. The same integers, and the same two products a value.
constexpr int MWR = 4;
template <int CODE, bool GS>
__global__ void k_mmw(const unsigned char *T, const signed char *x8, const float *xt, const float *srow, float *y, const XJob *jobs, int N, int K, int njobs, int RW, int SL, int ystride, const int *live, int xts) { PDL_WAIT();
    extern __shared__ int ipart[];                           // [MWR][RW][SL][32 lanes][4]
    constexpr int W = CODE == 2 ? 24 : CODE == 3 ? 28 : 32, KS = CODE == 2 ? 12 : CODE == 3 ? 6 : 8, CW = CODE == 2 ? 24 : CODE == 3 ? 12 : 16, WL = W / 4;
    constexpr float CEN = CODE == 2 ? 32347.0f / 256.0f : CODE == 3 ? 21.0f : 28.5f;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5, rw = warp / SL, sl = warp % SL, rb = blockIdx.x / njobs, jb = blockIdx.x % njobs, KT = K / 512;
    if (live && jb >= *live) return;
    int st[8], slot = jb * 8;
    if (jobs) {
        const XJob J = jobs[jb]; T += (size_t)J.expert * (N / 16) * KT * WL * 512; srow += (size_t)J.expert * N;
        #pragma unroll
        for (int q = 0; q < 8; ++q) st[q] = J.stream[q];
    } else {
        #pragma unroll
        for (int q = 0; q < 8; ++q) st[q] = jb * 8 + q;
    }
    float2 xs[2];                                            // the lane's two streams' scales (GS: this slice's)
    #pragma unroll
    for (int j = 0; j < 2; ++j) xs[j] = st[2 * t + j] >= 0 ? *(const float2 *)(xt + (size_t)st[2 * t + j] * xts + (GS ? sl * 2 : 0)) : make_float2(0, 0);
    const int rs0 = (rb * RW + rw) * MWR, k0 = sl * KT / SL, k1 = (sl + 1) * KT / SL, sets = min(MWR, N / 16 - rs0);
    const signed char *xp = st[g] >= 0 ? x8 + (size_t)st[g] * K : nullptr;
    #pragma unroll 1
    for (int kt = k0; kt < k1; ++kt) {
        uint4 wn[WL], xv[8];
        const auto ask = [&](int s) {
            const uint4 *p = (const uint4 *)(T + ((size_t)(rs0 + s) * KT + kt) * WL * 512) + lane;
            #pragma unroll
            for (int i = 0; i < WL; ++i) wn[i] = p[i * 32];
        };
        if (sets > 0) ask(0);
        #pragma unroll
        for (int q = 0; q < 8; ++q) xv[q] = xp ? *(const uint4 *)(xp + kt * 512 + q * 64 + 16 * t) : make_uint4(0, 0, 0, 0);
        #pragma unroll 1
        for (int s = 0; s < sets; ++s) {
            uint32_t w[CW]; uint4 fw4[4];
            #pragma unroll
            for (int i = 0; i < CW / 4; ++i) { w[4 * i] = wn[i].x; w[4 * i + 1] = wn[i].y; w[4 * i + 2] = wn[i].z; w[4 * i + 3] = wn[i].w; }
            if (CODE != 2) {
                #pragma unroll
                for (int i = 0; i < 4; ++i) fw4[i] = wn[(CW / 4 + i) % WL];
            }
            if (s + 1 < sets) ask(s + 1);
            int acc[4] = {};
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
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
                    const uint4 fq = fw4[m >> 2]; const uint32_t fw = (m & 3) == 0 ? fq.x : (m & 3) == 1 ? fq.y : (m & 3) == 2 ? fq.z : fq.w;
                    a[i] = c + ((i == 0 ? fw << 2 : i == 1 ? fw : fw >> (2 * i - 2)) & 0x0C0C0C0Cu);
                }
                const uint4 x = xv[m >> 1];
                mma_u8s8(acc, a, m & 1 ? x.z : x.x, m & 1 ? x.w : x.y);
            }
            int *mine = ipart + ((size_t)((s * RW + rw) * SL + sl) * 32 + lane) * 4;
            if (GS) {
                const float c0 = CEN * (float)__float_as_int(xs[0].x), c1 = CEN * (float)__float_as_int(xs[1].x);
                *(float4 *)mine = make_float4(((float)acc[0] - c0) * xs[0].y, ((float)acc[1] - c1) * xs[1].y, ((float)acc[2] - c0) * xs[0].y, ((float)acc[3] - c1) * xs[1].y);
            } else if (kt == k0) { mine[0] = acc[0]; mine[1] = acc[1]; mine[2] = acc[2]; mine[3] = acc[3]; }
            else { mine[0] += acc[0]; mine[1] += acc[1]; mine[2] += acc[2]; mine[3] += acc[3]; }
        }
    }
    __syncthreads();
    for (int s = sl; s < sets; s += SL) {                    // the warps of a row set share out its sums
        const int r0 = (rs0 + s) * 16 + g, r1 = r0 + 8;
        if (GS) {
            float f[4] = {0, 0, 0, 0};
            for (int q = 0; q < SL; ++q) { const float4 v = *(const float4 *)(ipart + ((size_t)((s * RW + rw) * SL + q) * 32 + lane) * 4); f[0] += v.x; f[1] += v.y; f[2] += v.z; f[3] += v.w; }
            #pragma unroll
            for (int j = 0; j < 2; ++j) if (st[2 * t + j] >= 0) { float *ys = y + (size_t)(slot + 2 * t + j) * ystride; ys[r0] = f[j] * srow[r0]; ys[r1] = f[2 + j] * srow[r1]; }
            continue;
        }
        int a[4] = {};
        for (int q = 0; q < SL; ++q) { const int4 v = *(const int4 *)(ipart + ((size_t)((s * RW + rw) * SL + q) * 32 + lane) * 4); a[0] += v.x; a[1] += v.y; a[2] += v.z; a[3] += v.w; }
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (st[2 * t + j] < 0) continue;
            const float cc = CEN * (float)__float_as_int(xs[j].x), sc = xs[j].y;
            float *ys = y + (size_t)(slot + 2 * t + j) * ystride;
            ys[r0] = ((float)a[j] - cc) * (sc * srow[r0]); ys[r1] = ((float)a[2 + j] - cc) * (sc * srow[r1]);
        }
    }
}

// ---------------------------------------------------------------- stages, one block per stream unless noted
// Start of a step: a stream's token is the forced one (a prompt token) or its own last pick. End: the next position.
// A chunk: the columns of a launch are consecutive positions of sequences instead of one token of every stream.
// Col: one column (slot < 0: unused). back: columns of the same sequence before it in the chunk; rem: after it;
// p1, p2: the two tokens before it. Seg: one sequence's run of columns. Every stage that is per stream in a step is per
// column here, with the same arithmetic; the stages that carry state across positions read the earlier columns.
struct Col { int slot, pos, back, rem, tok, p1, p2, pad; };
struct Seg { int slot, col0, n, head, pos0; };                    // head: the pick after its last column is the sequence's next token
__global__ void k4_cbegin(const Col *cc, int *tok, int n) { PDL_WAIT(); const int b = blockIdx.x * blockDim.x + threadIdx.x; if (b < n) tok[b] = cc[b].tok; }
__global__ void k4_cdone(const Seg *segs, const Col *cc, const int *cpick, int *pick, int *posd, int *hist, int head) { PDL_WAIT();
    const Seg sg = segs[threadIdx.x]; if (sg.n == 0) return;
    const Col last = cc[sg.col0 + sg.n - 1];
    posd[sg.slot] = last.pos + 1; hist[2 * sg.slot] = last.tok; hist[2 * sg.slot + 1] = last.p1;
    if (sg.head >= 2) pick[sg.slot] = cpick[sg.head - 2]; else if (sg.head && sg.col0 + sg.n <= head) pick[sg.slot] = cpick[sg.col0 + sg.n - 1];
}
// Pull a weight array into L2 ahead of the layer that reads it. A step moves 1.475 GB against a 96 MB L2, so there
// is no reuse to win - the win is overlap. Each layer spends about 113 us to move about 17 us worth of bytes, which
// says the reads are latency-bound rather than bandwidth-bound: too few requests in flight, not too few bytes a
// second. A second kernel reading the next layer's weights adds requests, on a stream of its own so it is never in
// the way. It writes nothing - the compare can never hold - so it cannot change an answer.
// A thread of a warm launch walked its share one 16-byte load at a time and waited for each, so sixteen blocks moved
// some 0.13 TB/s and the warm arrived after the layer it was for (and the step, which joins the stream at its end,
// waited for it: eight blocks made a step of 8 ms). One 4-byte load a 32-byte sector is enough to bring the sector
// in, and eight are in flight a thread.
__device__ __forceinline__ uint32_t warm_span(const unsigned char *p, size_t bytes, size_t first, size_t stride) {
    const size_t ns = bytes / 32;
    uint32_t a = 0;
    size_t i = first;
    for (; i + 7 * stride < ns; i += 8 * stride) {
        uint32_t v[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) v[k] = *(const uint32_t *)(p + (i + k * stride) * 32);
        #pragma unroll
        for (int k = 0; k < 8; ++k) a ^= v[k];
    }
    for (; i < ns; i += stride) a ^= *(const uint32_t *)(p + i * 32);
    return a;
}
__global__ void k4_warm(const uint4 *p, size_t n4, float *sink) { PDL_WAIT();
    const uint32_t a = warm_span((const unsigned char *)p, n4 * 16, (size_t)blockIdx.x * blockDim.x + threadIdx.x, (size_t)gridDim.x * blockDim.x);
    if (a == 0x9E3779B9u && n4 == 0) *sink = 1.0f;           // never true: the loads have a use the compiler cannot remove
}
// The routed experts, from the router's own job list. Which eight of the 256 a token wants is only known inside the
// layer that reads them, so they cannot be warmed a layer early - but the down weights are not read until the gate
// and up product and the activation have run, and that gap is real. Same contract as k4_warm: reads only.
__global__ void k4_warm_x(const unsigned char *T, const XJob *jobs, const int *live, size_t per, int nb, float *sink) { PDL_WAIT();
    const int jb = blockIdx.x / nb;
    if (jb >= *live) return;
    const uint32_t a = warm_span(T + (size_t)jobs[jb].expert * per, per, (size_t)(blockIdx.x % nb) * blockDim.x + threadIdx.x, (size_t)nb * blockDim.x);
    if (a == 0x9E3779B9u && per == 0) *sink = 1.0f;
}
// The residual streams are 16-bit floats (Q4_HS16): whatever a kernel writes to them is rounded, at every width, so a wide launch can keep them so in memory.
#ifndef Q4_HS16
#define Q4_HS16 1
#endif
constexpr bool HS16 = Q4_HS16;
__device__ __forceinline__ uint32_t rint_bits(float v) { return __float_as_uint(__fadd_rn(v, 12582912.0f)); }
__device__ __forceinline__ float hsg(const float *hs, size_t i, bool h) { return h ? __half2float(((const __half *)hs)[i]) : hs[i]; }   // h: they lie so (a wide launch, Eng::hsw)
__device__ __forceinline__ void hsp(float *hs, size_t i, float v, bool h) { if (h) ((__half *)hs)[i] = __float2half_rn(v); else hs[i] = v; }
__device__ __forceinline__ float hsr(float v) { return HS16 ? __half2float(__float2half_rn(v)) : v; }
__device__ __forceinline__ float4 hsr4(float4 v) { return make_float4(hsr(v.x), hsr(v.y), hsr(v.z), hsr(v.w)); }
// One of the drafter's taps: this model carries four residual streams of nH and the drafter reads one hidden,
// so the tap is their mean. Which quantity the drafter was trained on is not written down anywhere public; the
// mean is the only 2048-wide thing a layer has, and a wrong choice costs acceptance, never an answer.
// live: a launch wider than what the drafter looks back at (N columns). Column c0 + b is kept in row (c0 + b) % N if it is still in sight,
// which at most N neighbours are, so no two want the same row.
__global__ void k4_tap(const float *hs, const float *xf, float *dst, int B, int src, const int *live = nullptr, int c0 = 0, int N = 0) { PDL_WAIT();
    const int b = blockIdx.x;                                  // dst is [tap][column][nH]
    if (live) { if (live[c0 + b] < 0) return; dst += ((ptrdiff_t)((c0 + b) % N) - b) * nH; }
    for (int i = threadIdx.x; i < nH; i += blockDim.x) {
        float a;
        if (src) a = xf[(size_t)b * nH + i];                   // the 2048-wide sublayer input the mixer forms
        else { a = 0; for (int c = 0; c < nHC; ++c) a += hs[(size_t)b * K4 + (size_t)c * nH + i]; a /= (float)nHC; }
        dst[(size_t)b * nH + i] = a;
    }
}
__global__ void k4_begin(const int *ctl, const int *pick, int *tok, int n) { PDL_WAIT(); const int b = blockIdx.x * blockDim.x + threadIdx.x; if (b < n) tok[b] = ctl[b] >= 0 ? ctl[b] : pick[b]; }
__global__ void k4_advance(int *posd, const int *hold, int n) { PDL_WAIT(); const int b = blockIdx.x * blockDim.x + threadIdx.x; if (b < n && !hold[b]) posd[b] += 1; }   // a held stream (an empty server slot) stays where it is
#ifdef SLIPSTREAM_VISION
// A mixed launch can contain tokens from distinct conversations. Physical KV positions remain unchanged.
// Each image advances text positions by max(height,width) after spatial merging.
struct Vision4Grid { int start, h, w, offset; };
struct Vision4Layout { int count; Vision4Grid grid[4]; };
constexpr int visual_slots = 4, visual_capacity = 4096;
__device__ Vision4Layout visual_layouts[visual_slots];
__device__ float visual_rows[visual_slots][visual_capacity * nH];
__device__ __forceinline__ int visual_index(int slot, int pos, int pair, bool row) {
    const auto &visual_layout = visual_layouts[slot];
    int delta = 0;
    for (int i = 0; i < visual_layout.count; ++i) {
        const auto g = visual_layout.grid[i];
        const int k = pos - g.start;
        if (k < 0) break;
        if (k < g.h * g.w) {
            if (row) return g.offset + k;
            const int axis = pair % 3;
            return g.start + delta + (axis == 1 ? k/g.w : axis == 2 && pair < 30 ? k%g.w : 0);
        }
        delta += (g.h > g.w ? g.h : g.w) - g.h*g.w;
    }
    return row ? -1 : pos + delta;
}
#endif
__global__ void k4_embed(const uint16_t *embed, const int *tok, float *hs, bool h16 = false, const int *position = nullptr, const Col *cc = nullptr) { PDL_WAIT();
    const int b = blockIdx.x; const uint16_t *e = embed + (size_t)tok[b] * nH;
#ifdef SLIPSTREAM_VISION
    const int slot = cc ? cc[b].slot : (position ? b : -1);
    if ((unsigned)slot < visual_slots && visual_layouts[slot].count) {
        int row = visual_index(slot, cc ? cc[b].pos : position[b], 0, true);
        if (row >= 0) {
            for (int i = threadIdx.x; i < nH; i += blockDim.x)
                for (int s = 0; s < nHC; ++s) hsp(hs, (size_t)b * K4 + s * nH + i, hsr(visual_rows[slot][row*nH+i]), h16);
            return;
        }
    }
#endif
    for (int i = threadIdx.x; i < nH; i += blockDim.x) { const float v = bf16v(e[i]); for (int s = 0; s < nHC; ++s) hsp(hs, (size_t)b * K4 + s * nH + i, hsr(v), h16); }
}
// A float vector of K values, rotated and rounded for the product. K / EQ(K) threads.
template <int K>
__global__ void k4_emit(const float *x, int stride, const float *sign, signed char *x8, float *xt) { PDL_WAIT();
    __shared__ __align__(16) float xs[K];
    constexpr int E = EQ(K);
    const int b = blockIdx.x, i0 = threadIdx.x * E;
    for (int e = 0; e < E; ++e) xs[i0 + e] = x[(size_t)b * stride + i0 + e];
    __syncthreads();
    emit_q<K, E>(xs, sign, x8 + (size_t)b * K, xt + (size_t)b * 2);
}
// Residual gate, first half: hn = norm of each of the four streams; hn is kept and is the input of the gate's product.
__global__ void k4_mix_in(const float *hs, const float *hcn, float *hn, const float *sign, signed char *x8, float *xt) { PDL_WAIT();
    __shared__ __align__(16) float xs[K4];
    __shared__ float wsum[32];
    constexpr int E = EQ(K4);
    const int b = blockIdx.x, i0 = threadIdx.x * E;
    float v[E], ss = 0;
    for (int e = 0; e < E; ++e) { v[e] = hs[(size_t)b * K4 + i0 + e]; ss = fmaf(v[e], v[e], ss); }
    const float inv = 1.0f / sqrtf(quarter_sum(ss, wsum) / nH + eps);
    for (int e = 0; e < E; ++e) { const float o = v[e] * inv * hcn[i0 + e]; xs[i0 + e] = o; hn[(size_t)b * K4 + i0 + e] = o; }
    __syncthreads();
    emit_q<K4, E>(xs, sign, x8 + (size_t)b * K4, xt + (size_t)b * 2);
}
// The norm and the rounding as one kernel with a block a rotation group. K4 is two groups of 4,096 (qblock), each two
// residual streams, and the format rotates inside a group; only the scale spanned the vector, which is why the split
// norm above still needed a second kernel on one block. With a scale a group (the product's GRP form: a warp's slice
// of K lies inside one group) nothing spans the groups, so the two halves run side by side and the second kernel -
// one stage latency a gate, eighty a step - is gone. xtg: [stream][group]{sum, scale}.
static_assert(qblock(K4) * 2 == K4 && nHC == 4, "two rotation groups of two residual streams");
// WB: what is owed to the residual streams is paid here instead of in a kernel of its own, which every gate but the
// first used to wait for. 1: the mixer's output y. 2: the MLP's - the chosen experts weighted, plus the gated shared
// expert (k4_moe_fin's sum, in its order). Both go in through the inject weights of the gate before, which this
// gate's own up projection replaces only later. Each block owns two of the four streams, so nothing is written twice.
// THE ROTATION OVER MANY MULTIPROCESSORS. emit_q rotates a vector inside one block, because the upper levels of the
// transform and the one scale both reach across it: sixteen warps (the gate's norm), sixteen or thirty-two (the
// rounding of 2,048 or 4,096 values) on one multiprocessor that moves about four at a time. But the transform is a
// product, H(K) = H(K / 512) x H(512), and the upper factor can be taken first, straight from the input, which every
// block can read: block j of K / 512 adds the K / 512 pieces of the input with the signs of row j, then rotates its
// own 512 values in four warps. And the scale is one a piece of 512 instead of one a vector - the product reads a
// scale a group already (GRP) - which also rounds each piece against its own largest value rather than the vector's.
// Not the same floats as emit_q: the additions come in another order, and the scales are finer.
// v: the thread's four values of the block's 512 (thread t holds 4 t .. 4 t + 3). xt: {int sum, float scale}.
__device__ __forceinline__ void rot512_round(float *v, float *xs, int *qmax, signed char *x8, float *xt) {
    const int t = threadIdx.x, lane = t & 31, i0 = t * 4;
    if (t == 0) { *qmax = 0; *(int *)xt = 0; }
    { const float a = v[0] + v[1], b = v[0] - v[1], c = v[2] + v[3], d = v[2] - v[3]; v[0] = a + c; v[1] = b + d; v[2] = a - c; v[3] = b - d; }
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1)
        #pragma unroll
        for (int e = 0; e < 4; ++e) { const float o = __shfl_xor_sync(0xffffffffu, v[e], d); v[e] = (lane & d) ? o - v[e] : v[e] + o; }
    *(float4 *)(xs + i0) = make_float4(v[0], v[1], v[2], v[3]);
    __syncthreads();
    {   const int j = t >> 5; const float *base = xs + i0 - j * 128;
        #pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float u0 = base[e], u1 = base[e + 128], u2 = base[e + 256], u3 = base[e + 384];
            const float p = (j & 1) ? u0 - u1 : u0 + u1, q = (j & 1) ? u2 - u3 : u2 + u3;
            v[e] = (j & 2) ? p - q : p + q;
        }
    }
    float m = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) atomicMax(qmax, __float_as_int(m));       // non-negative floats order like their bits
    __syncthreads();
    const float mx = __int_as_float(*qmax), inv = mx > 0.0f ? 127.0f / mx : 0.0f;
    const int c = i0 & 63;
    const int q0 = (int)rintf(v[0] * inv), q1 = (int)rintf(v[1] * inv), q2 = (int)rintf(v[2] * inv), q3 = (int)rintf(v[3] * inv);
    *(uint32_t *)(x8 + (i0 & ~63) + ((c >> 2) & 3) * 16 + (c >> 5) * 8 + ((c >> 4) & 1) * 4) =
        (uint32_t)(q0 & 255) | (uint32_t)(q1 & 255) << 8 | (uint32_t)(q2 & 255) << 16 | (uint32_t)(q3 & 255) << 24;
    int sum = q0 + q1 + q2 + q3;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
    if (lane == 0) atomicAdd((int *)xt, sum);
    if (t == 0) xt[1] = mx * (1.0f / 127.0f);
}
constexpr int XTW = 32;                                      // floats a column in the group-scale array: sixteen groups at most
// Rounding of K floats for a product: a block a piece of 512, 128 threads. xtw: [column][group]{sum, scale}.
template <int K>
__global__ void k4_emit_w(const float *x, int stride, const float *sign, signed char *x8, float *xtw) {
    constexpr int M = K / 512;
    __shared__ __align__(16) float xs[512]; __shared__ int qmax;
    const int b = blockIdx.x / M, j = blockIdx.x % M, i0 = threadIdx.x * 4;
    float4 a[M], g[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) g[m] = *(const float4 *)(sign + m * 512 + i0);   // the signs before the wait
    PDL_WAIT();
    #pragma unroll
    for (int m = 0; m < M; ++m) a[m] = *(const float4 *)(x + (size_t)b * stride + m * 512 + i0);
    float v[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const float sg = (__popc(j & m) & 1) ? -1.0f : 1.0f;
        v[0] = fmaf(a[m].x * g[m].x, sg, v[0]); v[1] = fmaf(a[m].y * g[m].y, sg, v[1]); v[2] = fmaf(a[m].z * g[m].z, sg, v[2]); v[3] = fmaf(a[m].w * g[m].w, sg, v[3]);
    }
    rot512_round(v, xs, &qmax, x8 + (size_t)b * K + j * 512, xtw + (size_t)b * XTW + j * 2);
}
// A prompt's launch that picks: the head reads one column, the last of segment 0. Where that is only the launch knows, so it is
// moved to the front first, after everything else that reads the columns; its pick is then the first.
__global__ void k4_lastcol(const Seg *segs, signed char *x8, float *xtw, int K) { PDL_WAIT();
    const int c = segs[0].col0 + segs[0].n - 1, i = threadIdx.x; if (c <= 0) return;
    if (i * 16 < K) ((int4 *)x8)[i] = ((const int4 *)(x8 + (size_t)c * K))[i];
    if (i < XTW) xtw[i] = xtw[(size_t)c * XTW + i];
}
// The same for several sequences (chunk_pick): a segment whose head is 2 + r has its last column read by the head's row r, which no column
// uses. pc: the columns the rows stand for, for the draw; the last block writes it.
__global__ void k4_lastcols(const Seg *segs, const Col *cc, Col *pc, signed char *x8, float *xtw, int K, int nseg, int heads) { PDL_WAIT();
    const int i = threadIdx.x;
    if (blockIdx.x == nseg) {
        for (int r = i; r < heads; r += blockDim.x) { int c = r; for (int s = 0; s < nseg; ++s) if (segs[s].n && segs[s].head == 2 + r) c = segs[s].col0 + segs[s].n - 1; pc[r] = cc[c]; }
        return;
    }
    const Seg sg = segs[blockIdx.x]; if (sg.n == 0 || sg.head < 2) return;
    const int c = sg.col0 + sg.n - 1, r = sg.head - 2;
    if (i * 16 < K) ((int4 *)(x8 + (size_t)r * K))[i] = ((const int4 *)(x8 + (size_t)c * K))[i];
    if (i < XTW) xtw[(size_t)r * XTW + i] = xtw[(size_t)c * XTW + i];
}
__global__ void k4_cdone_last(const Seg *segs, const Col *cc, const int *cpick, int *pick, int *posd, int *hist) { PDL_WAIT();
    const Seg sg = segs[threadIdx.x]; if (sg.n == 0) return;
    const Col last = cc[sg.col0 + sg.n - 1];
    posd[sg.slot] = last.pos + 1; hist[2 * sg.slot] = last.tok; hist[2 * sg.slot + 1] = last.p1;
    if (threadIdx.x == 0) pick[sg.slot] = cpick[0];
}
// The gate's norm in that form: sixteen blocks a column (two rotation groups of eight pieces). A block reads the
// whole group - it needs every piece for its row of the upper factor anyway - so it has both residual streams'
// sums of squares without waiting for another block, and writes the normed values of its own piece to hn.
// P: pieces a block. At one, 80 columns are 1,280 blocks where the card holds 680: two waves of them.
template <int P = 1>
__global__ void __launch_bounds__(128) k4_mix_in_w(const float *hs, const float *hcn, float *hn, const float *sign, signed char *x8, float *xtw) {
    constexpr int G = K4 / 2, M = G / 512, MS = nH / 512;      // MS: pieces a residual stream
    __shared__ __align__(16) float xs[512]; __shared__ float wsum[2][4]; __shared__ int qmax[P];
    const int b = blockIdx.x / (2 * M / P), gq = blockIdx.x / (M / P) % 2, j0 = blockIdx.x % (M / P) * P, i0 = threadIdx.x * 4, warp = threadIdx.x >> 5;
    const size_t base = (size_t)b * K4 + (size_t)gq * G;
    float4 a[M], c[M], g[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) { c[m] = *(const float4 *)(hcn + (size_t)gq * G + m * 512 + i0); g[m] = *(const float4 *)(sign + (size_t)gq * G + m * 512 + i0); }
    PDL_WAIT();                                              // the weights above before it
    #pragma unroll
    for (int m = 0; m < M; ++m) a[m] = *(const float4 *)(hs + base + m * 512 + i0);
    float ss[2] = {0, 0};
    #pragma unroll
    for (int m = 0; m < M; ++m) { float &q = ss[m / MS]; q = fmaf(a[m].x, a[m].x, q); q = fmaf(a[m].y, a[m].y, q); q = fmaf(a[m].z, a[m].z, q); q = fmaf(a[m].w, a[m].w, q); }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o); ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o); }
    if ((threadIdx.x & 31) == 0) { wsum[0][warp] = ss[0]; wsum[1][warp] = ss[1]; }
    __syncthreads();
    const float inv[2] = {1.0f / sqrtf(((wsum[0][0] + wsum[0][1]) + (wsum[0][2] + wsum[0][3])) / nH + eps),
                          1.0f / sqrtf(((wsum[1][0] + wsum[1][1]) + (wsum[1][2] + wsum[1][3])) / nH + eps)};
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const float iv = inv[m / MS];
        a[m] = make_float4(a[m].x * iv * c[m].x, a[m].y * iv * c[m].y, a[m].z * iv * c[m].z, a[m].w * iv * c[m].w);
        if (m / P == j0 / P) *(float4 *)(hn + base + m * 512 + i0) = a[m];
    }
    #pragma unroll
    for (int p = 0; p < P; ++p) {
        const int j = j0 + p; float v[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 n = a[m]; const float sg = (__popc(j & m) & 1) ? -1.0f : 1.0f;
            v[0] = fmaf(n.x * g[m].x, sg, v[0]); v[1] = fmaf(n.y * g[m].y, sg, v[1]); v[2] = fmaf(n.z * g[m].z, sg, v[2]); v[3] = fmaf(n.w * g[m].w, sg, v[3]);
        }
        rot512_round(v, xs, qmax + p, x8 + base + j * 512, xtw + (size_t)b * XTW + (gq * M + j) * 2);
    }
}
// k4_mix_in_w for a wide launch: a block has a whole rotation group and makes all its eight pieces. There each of the
// eight blocks read the whole group, normed it and kept an eighth: 256 KB read for 32 KB of residual streams. A block goes
// through MCW columns with the same weights and signs in registers. The same additions in the same order.
constexpr int MCW = 4;
__global__ void __launch_bounds__(128) k4_mix_in_ww(const float *hs, const float *hcn, float *hn, const float *sign, signed char *x8, float *xtw, int B) { PDL_WAIT();
    constexpr int G = K4 / 2, M = G / 512, MS = nH / 512; static_assert(M == 8, "eight pieces a group");
    __shared__ __align__(16) float xs[M][512]; __shared__ float wsum[2][4]; __shared__ int qmax[M], qsum[M];
    const int b0 = blockIdx.x / 2 * MCW, b1 = min(b0 + MCW, B), gq = blockIdx.x & 1, t = threadIdx.x, i0 = t * 4, warp = t >> 5, lane = t & 31;
    float4 c[M], g[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) { c[m] = *(const float4 *)(hcn + (size_t)gq * G + m * 512 + i0); g[m] = *(const float4 *)(sign + (size_t)gq * G + m * 512 + i0); }
    #pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        const size_t base = (size_t)b * K4 + (size_t)gq * G;
        float4 a[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) a[m] = *(const float4 *)(hs + base + m * 512 + i0);
        float ss[2] = {0, 0};
        #pragma unroll
        for (int m = 0; m < M; ++m) { float &q = ss[m / MS]; q = fmaf(a[m].x, a[m].x, q); q = fmaf(a[m].y, a[m].y, q); q = fmaf(a[m].z, a[m].z, q); q = fmaf(a[m].w, a[m].w, q); }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) { ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o); ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o); }
        if (lane == 0) { wsum[0][warp] = ss[0]; wsum[1][warp] = ss[1]; }
        if (t < M) { qmax[t] = 0; qsum[t] = 0; }
        __syncthreads();
        const float inv[2] = {1.0f / sqrtf(((wsum[0][0] + wsum[0][1]) + (wsum[0][2] + wsum[0][3])) / nH + eps),
                              1.0f / sqrtf(((wsum[1][0] + wsum[1][1]) + (wsum[1][2] + wsum[1][3])) / nH + eps)};
        float v[M][4] = {};
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float iv = inv[m / MS];
            const float4 n = make_float4(a[m].x * iv * c[m].x, a[m].y * iv * c[m].y, a[m].z * iv * c[m].z, a[m].w * iv * c[m].w);
            *(float4 *)(hn + base + m * 512 + i0) = n;
            const float q[4] = {n.x * g[m].x, n.y * g[m].y, n.z * g[m].z, n.w * g[m].w};
            #pragma unroll
            for (int j = 0; j < M; ++j)                      // row j of the upper factor; fmaf(q, +-1, v) is v +- q
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    constexpr unsigned neg = 0x6996u;   // parity of a four-bit number
                    v[j][e] = (neg >> (j & m) & 1) == (neg & 1) ? v[j][e] + q[e] : v[j][e] - q[e];
                }
        }
        // rot512_round, the eight pieces at once
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            float *u = v[j];
            { const float p = u[0] + u[1], q = u[0] - u[1], x = u[2] + u[3], y = u[2] - u[3]; u[0] = p + x; u[1] = q + y; u[2] = p - x; u[3] = q - y; }
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1)
                #pragma unroll
                for (int e = 0; e < 4; ++e) { const float o = __shfl_xor_sync(0xffffffffu, u[e], d); u[e] = (lane & d) ? o - u[e] : u[e] + o; }
            *(float4 *)&xs[j][i0] = make_float4(u[0], u[1], u[2], u[3]);
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            const float *bs = &xs[j][i0 - warp * 128];
            const float4 p0 = *(const float4 *)bs, p1 = *(const float4 *)(bs + 128), p2 = *(const float4 *)(bs + 256), p3 = *(const float4 *)(bs + 384);
            const auto mix = [&](float u0, float u1, float u2, float u3) { const float p = (warp & 1) ? u0 - u1 : u0 + u1, q = (warp & 1) ? u2 - u3 : u2 + u3; return (warp & 2) ? p - q : p + q; };
            v[j][0] = mix(p0.x, p1.x, p2.x, p3.x); v[j][1] = mix(p0.y, p1.y, p2.y, p3.y); v[j][2] = mix(p0.z, p1.z, p2.z, p3.z); v[j][3] = mix(p0.w, p1.w, p2.w, p3.w);
            float m = fmaxf(fmaxf(fabsf(v[j][0]), fabsf(v[j][1])), fmaxf(fabsf(v[j][2]), fabsf(v[j][3])));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            if (lane == 0) atomicMax(&qmax[j], __float_as_int(m));
        }
        __syncthreads();
        const int cc = i0 & 63; float *xt = xtw + (size_t)b * XTW + gq * M * 2;
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            const float mx = __int_as_float(qmax[j]), iv = mx > 0.0f ? 127.0f / mx : 0.0f;
            const int q0 = (int)rintf(v[j][0] * iv), q1 = (int)rintf(v[j][1] * iv), q2 = (int)rintf(v[j][2] * iv), q3 = (int)rintf(v[j][3] * iv);
            *(uint32_t *)(x8 + base + j * 512 + (i0 & ~63) + ((cc >> 2) & 3) * 16 + (cc >> 5) * 8 + ((cc >> 4) & 1) * 4) =
                (uint32_t)(q0 & 255) | (uint32_t)(q1 & 255) << 8 | (uint32_t)(q2 & 255) << 16 | (uint32_t)(q3 & 255) << 24;
            int sum = q0 + q1 + q2 + q3;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
            if (lane == 0) atomicAdd(&qsum[j], sum);
            if (t == 0) xt[2 * j + 1] = mx * (1.0f / 127.0f);
        }
        __syncthreads();
        if (t < M) *(int *)(xt + 2 * t) = qsum[t];
        __syncthreads();
    }
}
// THE GATE'S NORM AND DOWN PRODUCT AS ONE KERNEL (a few columns). The down product (17 sets of 16 rows, K = 8,192) was
// 17 blocks of sixteen warps, a warp a slice of 512: 4.6 us a call on 17 multiprocessors, behind a norm kernel of its
// own that it had to wait for - two stages of latency a gate, 80 gates a step. Here a block is (column, slice p, four
// sets): it computes slice p of the normed, rotated and rounded input exactly as k4_mix_in_w's block for that slice
// does (the same floats, the same bytes, the same scale), then each warp multiplies its set's 16 rows by that slice.
// The weights are asked for before the wait. The slice's integers are scaled in the warp as the product's GRP form
// does (gself) and written as one float a row and slice to part[column][slice][row]; the up stage adds the sixteen
// slices in the product's order and applies the row scale (mixv), so ymix's every float is the same as before.
// Blocks of slice p recompute the same norm for every set group: 5 x the norm's reads, from L2, in parallel.
template <int CODE>
__global__ void __launch_bounds__(128) k4_mix_dn(const float *hs, const float *hcn, float *hn, const float *sign, const unsigned char *T, int N, float *part) {
    constexpr int G = K4 / 2, M = G / 512, MS = nH / 512, KT = K4 / 512, NSB = (MIXN / 16 + 3) / 4;
    constexpr int W = CODE == 2 ? 24 : CODE == 3 ? 28 : 32, KS = CODE == 2 ? 12 : CODE == 3 ? 6 : 8, CW = CODE == 2 ? 24 : CODE == 3 ? 12 : 16;
    constexpr float CEN = CODE == 2 ? 32347.0f / 256.0f : CODE == 3 ? 21.0f : 28.5f;
    __shared__ __align__(16) float xs[512]; __shared__ float wsum[2][4]; __shared__ int qmax;
    __shared__ __align__(16) signed char sx8[512]; __shared__ __align__(8) float sxt[2];
    const int b = blockIdx.x / (KT * NSB), pc = blockIdx.x / NSB % KT, sb = blockIdx.x % NSB, gq = pc / M, j = pc % M;
    const int i0 = threadIdx.x * 4, warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int set = sb * 4 + warp; const bool live = set * 16 < N;
    const size_t base = (size_t)b * K4 + (size_t)gq * G;
    // Before the wait: the norm's weights and signs, and the warp's whole tile of the product (coarse and fine words).
    float4 a[M], c[M], gs[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) { c[m] = *(const float4 *)(hcn + (size_t)gq * G + m * 512 + i0); gs[m] = *(const float4 *)(sign + (size_t)gq * G + m * 512 + i0); }
    uint32_t w[CW], fwv[4][4];
    const uint4 *pw = (const uint4 *)(T + ((size_t)(live ? set : 0) * KT + pc) * (W / 4) * 512) + lane;
    #pragma unroll
    for (int cc = 0; cc < CW / 4; ++cc) { const uint4 v = pw[cc * 32]; w[4 * cc] = v.x; w[4 * cc + 1] = v.y; w[4 * cc + 2] = v.z; w[4 * cc + 3] = v.w; }
    if (CODE != 2) {
        #pragma unroll
        for (int q2 = 0; q2 < 4; ++q2) { const uint4 v = pw[(CW / 4 + q2) * 32]; fwv[q2][0] = v.x; fwv[q2][1] = v.y; fwv[q2][2] = v.z; fwv[q2][3] = v.w; }
    }
    PDL_WAIT();
    // k4_mix_in_w's block (b, gq, j), down to the order of every addition.
    #pragma unroll
    for (int m = 0; m < M; ++m) a[m] = *(const float4 *)(hs + base + m * 512 + i0);
    float ss[2] = {0, 0};
    #pragma unroll
    for (int m = 0; m < M; ++m) { float &q = ss[m / MS]; q = fmaf(a[m].x, a[m].x, q); q = fmaf(a[m].y, a[m].y, q); q = fmaf(a[m].z, a[m].z, q); q = fmaf(a[m].w, a[m].w, q); }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) { ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o); ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o); }
    if (lane == 0) { wsum[0][warp] = ss[0]; wsum[1][warp] = ss[1]; }
    __syncthreads();
    const float inv[2] = {1.0f / sqrtf(((wsum[0][0] + wsum[0][1]) + (wsum[0][2] + wsum[0][3])) / nH + eps),
                          1.0f / sqrtf(((wsum[1][0] + wsum[1][1]) + (wsum[1][2] + wsum[1][3])) / nH + eps)};
    float v[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const float iv = inv[m / MS];
        const float4 n = make_float4(a[m].x * iv * c[m].x, a[m].y * iv * c[m].y, a[m].z * iv * c[m].z, a[m].w * iv * c[m].w);
        if (m == j && sb == 0) *(float4 *)(hn + base + m * 512 + i0) = n;
        const float sg = (__popc(j & m) & 1) ? -1.0f : 1.0f;
        v[0] = fmaf(n.x * gs[m].x, sg, v[0]); v[1] = fmaf(n.y * gs[m].y, sg, v[1]); v[2] = fmaf(n.z * gs[m].z, sg, v[2]); v[3] = fmaf(n.w * gs[m].w, sg, v[3]);
    }
    rot512_round(v, xs, &qmax, sx8, sxt);
    __syncthreads();
    if (!live) return;
    // The product's tile for this slice: k_mmq's loop body for one kt (NR = NO = 1), the column at n = 0.
    int acc[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int q = 0; q < 8; ++q) {
        const uint4 xv = g == 0 ? *(const uint4 *)(sx8 + q * 64 + 16 * t) : make_uint4(0, 0, 0, 0);
        #pragma unroll
        for (int f = 0; f < 2; ++f) {
            const int mm = q * 2 + f;
            uint32_t ar[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int bit = (63 - (mm * 4 + i)) * KS, i0b = bit >> 5, sh = bit & 31;
                uint32_t x = sh ? __funnelshift_r(w[i0b], w[(i0b + 1) % CW], sh) : w[i0b];
                if (CODE == 2) {
                    const uint32_t r1 = x * (i == 0 ? 0x229C08B7u : i == 1 ? 0x1721C301u : i == 2 ? 0x1CBE79B1u : 0xEF93FDEDu);
                    ar[i] = (r1 & 0x87878787u) * 0x11u + r1;
                    continue;
                }
                if (CODE == 3) x &= 0x00FFFFFFu;
                const uint32_t A = x * (i == 0 ? 0xA4B0A0D3u : i == 1 ? 0x56A38BFBu : i == 2 ? 0x67BC822Du : 0xED744423u);
                uint32_t cq = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
                if (CODE == 4) cq += (x * (i == 0 ? 0xCA260199u : i == 1 ? 0xE0A3BAE7u : i == 2 ? 0x30541CA5u : 0x6764AA37u)) & 0x0F0F0F0Fu;
                const uint32_t fw = CODE == 2 ? 0u : fwv[q >> 1][mm & 3];
                ar[i] = cq + ((i == 0 ? fw << 2 : i == 1 ? fw : fw >> (2 * i - 2)) & 0x0C0C0C0Cu);
            }
            mma_u8s8(acc, ar, f ? xv.z : xv.x, f ? xv.w : xv.y);
        }
    }
    if (t == 0) {                                            // rows g and g + 8 of the set, column 0
        const float ca = CEN * (float)__float_as_int(sxt[0]);
        float *pp = part + ((size_t)b * MIXN + set * 16 + g) * KT + pc;
        pp[0] = ((float)acc[0] - ca) * sxt[1]; pp[8 * KT] = ((float)acc[2] - ca) * sxt[1];
    }
}
// ymix[b][i] from k4_mix_dn's slices ([column][row][slice], a row's sixteen in four 16-byte loads): the down
// product's epilogue (GRP, gself), the slices added in order from zero.
__device__ __forceinline__ float mixv(const float *part, const float *srow, int b, int i) {
    const float4 *p4 = (const float4 *)(part + ((size_t)b * MIXN + i) * (K4 / 512));
    float4 u[K4 / 2048];
    #pragma unroll
    for (int k = 0; k < K4 / 2048; ++k) u[k] = p4[k];
    float f = 0;
    #pragma unroll
    for (int k = 0; k < K4 / 2048; ++k) { f += u[k].x; f += u[k].y; f += u[k].z; f += u[k].w; }
    return f * srow[i];
}
static_assert(nV % 16 == 0, "the head's rows in whole sets of sixteen");
static_assert(K4 / 512 * 2 <= XTW && gOUT / 512 * 2 <= XTW && aOUT / 512 * 2 <= XTW && (K4 / 2) % nH == 0 && nH / 512 == 4, "the group scales of a column fit; a rotation group of the gate is whole residual streams");
// Q4_YH16: an expert's output is rounded to a 16-bit float before the sum, whatever the launch, and a wide launch keeps it so in
// memory. KL against the float model on 48 short texts rose by 0.0043 +- 0.0018; the next token on 327,680 positions of new text,
// together with the 8-bit keys and values: +0.018 +- 0.034 points. 0: 32-bit floats.
#ifndef Q4_YH16
#define Q4_YH16 1
#endif
constexpr bool YH16 = Q4_YH16;
__device__ __forceinline__ float hround(float v) { return YH16 ? __half2float(__float2half_rn(v)) : v; }
__device__ __forceinline__ float4 hround4(float4 v) { return make_float4(hround(v.x), hround(v.y), hround(v.z), hround(v.w)); }
__device__ __forceinline__ float4 hwide4(ushort4 u) { return make_float4(__half2float(__ushort_as_half(u.x)), __half2float(__ushort_as_half(u.y)), __half2float(__ushort_as_half(u.z)), __half2float(__ushort_as_half(u.w))); }
__device__ __forceinline__ ushort4 hnarrow4(float4 v) { return make_ushort4(__half_as_ushort(__float2half_rn(v.x)), __half_as_ushort(__float2half_rn(v.y)), __half_as_ushort(__float2half_rn(v.z)), __half_as_ushort(__float2half_rn(v.w))); }
template <int WB>
__global__ void k4_mix_in_g(float *hs, const float *hcn, float *hn, const float *sign, signed char *x8, float *xtg,
                            const float *inj, const float *y, const float *wsel, const int *loc, const float *ysh, const float *sgw) {
    constexpr int G = K4 / 2, E = 8, WQ = nH / (32 * E);       // WQ: warps a residual stream
    __shared__ __align__(16) float xs[G];
    __shared__ float wsum[G / E / 32];
    const int b = blockIdx.x / 2, gq = blockIdx.x % 2, i0 = threadIdx.x * E, warp = threadIdx.x >> 5;
    const size_t base = (size_t)b * K4 + (size_t)gq * G;
    // Before the wait: everything but y, the output of the kernel just before (under a programmatic launch every
    // kernel before that one is complete): the streams, the inject weights and the router's choice. The shared
    // expert's output waits: its down product is a parent too (an edge from the side stream, programmatic as every
    // edge between kernels). Without a write back (WB == 0) the kernel before may have written the streams
    // themselves, and they wait.
    float4 a0[E / 4], dsh[E / 4];
    float wr[mTOPK]; int lr[mTOPK]; float in = 0, wsg = 0;
    #pragma unroll
    for (int e = 0; e < E; e += 4) if (WB) a0[e / 4] = *(const float4 *)(hs + base + i0 + e);
    if (WB) in = inj[b * nHC + gq * 2 + i0 / nH];
    if (WB == 2) {
        #pragma unroll
        for (int r = 0; r < mTOPK; ++r) { wr[r] = wsel[b * mTOPK + r]; lr[r] = loc[b * mTOPK + r]; }
        wsg = sgw[b];
    }
    PDL_WAIT();
    if (WB == 2) {
        #pragma unroll
        for (int e = 0; e < E; e += 4) dsh[e / 4] = *(const float4 *)(ysh + (size_t)b * nH + (i0 + e) % nH);
    }
    float v[E], ss = 0;
    #pragma unroll
    for (int e = 0; e < E; e += 4) {
        float4 a = WB ? a0[e / 4] : *(const float4 *)(hs + base + i0 + e);
        if (WB) {
            const int j = (i0 + e) % nH;
            float4 add;
            if (WB == 1) add = *(const float4 *)(y + (size_t)b * nH + j);
            else {
                add = make_float4(0, 0, 0, 0);
                #pragma unroll
                for (int r = 0; r < mTOPK; ++r) {
                    const float w = wr[r]; const float4 d = hround4(*(const float4 *)(y + (size_t)lr[r] * nH + j));
                    add.x += w * d.x; add.y += w * d.y; add.z += w * d.z; add.w += w * d.w;
                }
                const float w = wsg; const float4 d = dsh[e / 4];
                add.x += w * d.x; add.y += w * d.y; add.z += w * d.z; add.w += w * d.w;
            }
            a.x += in * add.x; a.y += in * add.y; a.z += in * add.z; a.w += in * add.w;
            a = hsr4(a); *(float4 *)(hs + base + i0 + e) = a;
        }
        v[e] = a.x; v[e + 1] = a.y; v[e + 2] = a.z; v[e + 3] = a.w;
        ss = fmaf(a.x, a.x, ss); ss = fmaf(a.y, a.y, ss); ss = fmaf(a.z, a.z, ss); ss = fmaf(a.w, a.w, ss);
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) wsum[warp] = ss;
    __syncthreads();
    float tot = 0;
    #pragma unroll
    for (int i = 0; i < WQ; ++i) tot += wsum[warp / WQ * WQ + i];
    const float inv = 1.0f / sqrtf(tot / nH + eps);
    #pragma unroll
    for (int e = 0; e < E; e += 4) {
        const float4 c = *(const float4 *)(hcn + (size_t)gq * G + i0 + e);
        const float4 o = make_float4(v[e] * inv * c.x, v[e + 1] * inv * c.y, v[e + 2] * inv * c.z, v[e + 3] * inv * c.w);
        *(float4 *)(xs + i0 + e) = o; *(float4 *)(hn + base + i0 + e) = o;
    }
    __syncthreads();
    emit_q<G, E>(xs, sign + (size_t)gq * G, x8 + base, xtg + ((size_t)b * 2 + gq) * 2);
}
// The same work as one block per stream, split so the four residual norms run on four multiprocessors instead of
// sharing one. The gate is 35.5 % of this model's step profile and its largest single stage is this norm - 889 us
// over 40 layers, 22 us a launch for 32 KB of reading, which is what a kernel on 1 of 170 multiprocessors looks
// like. The four norms are independent (quarter_sum reduces within a quarter of the block), so a quarter is a
// block. What cannot be split is emit_q: its scale is one per whole K4 vector, so the second kernel keeps one block
// per stream and reads the normed values back out of hn, which the first kernel already wrote for the up
// projection. Q4_WIDE_NORM=0 puts the original kernel back for an A/B on the same binary.
__global__ void k4_mix_norm(const float *hs, const float *hcn, float *hn) { PDL_WAIT();
    constexpr int EN = 4, TH = nH / EN;                       // a quarter of K4 per block, four values a thread
    __shared__ float wsum[TH / 32];
    const int b = blockIdx.x / nHC, q = blockIdx.x % nHC;
    const size_t base = (size_t)b * K4 + (size_t)q * nH;
    const int i0 = threadIdx.x * EN;
    float v[EN], ss = 0;
    for (int e = 0; e < EN; ++e) { v[e] = hs[base + i0 + e]; ss = fmaf(v[e], v[e], ss); }
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((threadIdx.x & 31) == 0) wsum[threadIdx.x >> 5] = ss;
    __syncthreads();
    float tot = 0;
    for (int i = 0; i < TH / 32; ++i) tot += wsum[i];
    const float inv = 1.0f / sqrtf(tot / nH + eps);
    for (int e = 0; e < EN; ++e) hn[base + i0 + e] = v[e] * inv * hcn[(size_t)q * nH + i0 + e];
}
// The rotation and the rounding, reading what k4_mix_norm wrote. One block per stream, because the scale is one.
__global__ void k4_mix_emit(const float *hn, const float *sign, signed char *x8, float *xt) { PDL_WAIT();
    __shared__ __align__(16) float xs[K4];
    constexpr int E = EQ(K4);
    const int b = blockIdx.x, i0 = threadIdx.x * E;
    for (int e = 0; e < E; ++e) xs[i0 + e] = hn[(size_t)b * K4 + i0 + e];
    __syncthreads();
    emit_q<K4, E>(xs, sign, x8 + (size_t)b * K4, xt + (size_t)b * 2);
}
// Residual gate, second half: m = sigmoid(up * silu(down / 4)), x = mean over streams of m * hn, inject = 2 sigmoid(. / 4).
// On the tensor cores: the up projection's weights are bf16 and the activations are rounded to it, the sums are 32-bit and
// take a row's nR values sixteen at a time from the first on, whatever the launch's width, so steps, drafts and prompts
// give the same floats. The weights lie as the instruction wants them (k4_mix_pack, once at load): a tile is sixteen rows,
// nR / 16 pieces of 32 lanes, a lane its four registers, so a warp's load is four whole lines.
static_assert(nR % 16 == 0 && nHC == 4 && nH % 32 == 0, "the tiles of the up projection");
constexpr int UPK = nR / 16, UPT = K4 / 16;                  // pieces a tile, tiles
__device__ __forceinline__ void mma_bf16(float *d, uint4 a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ uint16_t to_bf16(float v) { const uint32_t u = __float_as_uint(v); return (uint16_t)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16); }
// Lane t of a group holds k = 4 t .. 4 t + 3 of a piece: two in the first register, two in the second.
__global__ void k4_mix_pack(const uint16_t *w, uint4 *o) {
    const int tile = blockIdx.x, lane = threadIdx.x & 31, i = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    const uint16_t *a = w + ((size_t)tile * 16 + g) * nR + 16 * i + 4 * t, *e = a + 8 * nR;
    const auto two = [](const uint16_t *p) { return (uint32_t)p[0] | (uint32_t)p[1] << 16; };
    o[((size_t)tile * UPK + i) * 32 + lane] = make_uint4(two(a), two(e), two(a + 2), two(e + 2));
}
// Up to eight columns: a block has sixteen values of x, a warp a residual stream. FU: ymix as k4_mix_dn's slices and the
// row scales.
template <int NO, bool FU = false>
__global__ void k4_mix_un(const float *ymix, const float *hn, const uint4 *mixw, float *xf, float *inj, int B, const float *srow = nullptr) {
    __shared__ __align__(16) uint16_t a[NO][nR]; __shared__ float part[nHC][NO][16];
    const int b0 = blockIdx.x / (nH / 16) * NO, jt = blockIdx.x % (nH / 16), no = min(NO, B - b0), lane = threadIdx.x & 31, q = threadIdx.x >> 5, g = lane >> 2, t = lane & 3;
    // Before the wait: the weights, and hn, which the gate's norm wrote two kernels ago (under a programmatic launch every
    // kernel before the last is complete). Only ymix, the down product's, waits.
    uint4 w[UPK];
    #pragma unroll
    for (int i = 0; i < UPK; ++i) w[i] = mixw[((size_t)(q * (nH / 16) + jt) * UPK + i) * 32 + lane];
    float h[4] = {};
    const auto ask = [&]() {
        #pragma unroll
        for (int e = 0; e < 4; ++e) if (2 * t + (e & 1) < no) h[e] = hn[(size_t)(b0 + 2 * t + (e & 1)) * K4 + q * nH + jt * 16 + g + 8 * (e >> 1)];
    };
    if (!FU) ask();                                          // fused: the kernel just before wrote hn
    PDL_WAIT();
    if (FU) ask();
    for (int x = threadIdx.x; x < no * nR; x += blockDim.x) { const int o = x / nR, i = x % nR; a[o][i] = to_bf16(silu((FU ? mixv(ymix, srow, b0 + o, i) : ymix[(size_t)(b0 + o) * MIXN + i]) * (1.0f / nHC))); }
    if (inj && jt == 0 && threadIdx.x < no * nHC) { const int o = threadIdx.x / nHC, i = threadIdx.x % nHC; inj[(size_t)(b0 + o) * nHC + i] = 2.0f * sigm((FU ? mixv(ymix, srow, b0 + o, nR + i) : ymix[(size_t)(b0 + o) * MIXN + nR + i]) * (1.0f / nHC)); }
    __syncthreads();
    float d[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int i = 0; i < UPK; ++i) mma_bf16(d, w[i], g < no ? *(const uint2 *)&a[g][16 * i + 4 * t] : make_uint2(0, 0));
    #pragma unroll
    for (int e = 0; e < 4; ++e) if (2 * t + (e & 1) < no) part[q][2 * t + (e & 1)][g + 8 * (e >> 1)] = sigm(d[e]) * h[e];
    __syncthreads();
    for (int x = threadIdx.x; x < no * 16; x += blockDim.x) {
        const int o = x >> 4, i = x & 15; float acc = 0;
        #pragma unroll
        for (int s = 0; s < nHC; ++s) acc += part[s][o][i];
        xf[(size_t)(b0 + o) * nH + jt * 16 + i] = acc * (1.0f / nHC);
    }
}
// More: the activation once a column (k4_mix_act, in the order the product reads them: eight columns, piece, lane), then
// blocks of JS sets of sixteen values and NC eights of columns, a warp a set and residual stream.
__global__ void k4_mix_act(const float *ymix, uint2 *am, float *inj) { PDL_WAIT();
    const int b = blockIdx.x, t = threadIdx.x; const float *y = ymix + (size_t)b * MIXN;
    if (inj && t < nHC) inj[(size_t)b * nHC + t] = 2.0f * sigm(y[nR + t] * (1.0f / nHC));
    if (t >= nR / 4) return;
    const float4 v = *(const float4 *)(y + 4 * t);
    const auto f = [](float x) { return (uint32_t)to_bf16(silu(x * (1.0f / nHC))); };
    am[((size_t)(b >> 3) * UPK + (t >> 2)) * 32 + (b & 7) * 4 + (t & 3)] = make_uint2(f(v.x) | f(v.y) << 16, f(v.z) | f(v.w) << 16);
}
template <int NC, int JS>
__global__ void k4_mix_uw(const uint2 *am, const float *hn, const uint4 *mixw, float *xf, int B) { PDL_WAIT();
    extern __shared__ float4 part[];                         // [set][stream][eight][lane]
    const int c0 = blockIdx.x / (nH / 16 / JS) * NC, jb = blockIdx.x % (nH / 16 / JS) * JS, nc = min(NC, (B + 7) / 8 - c0), lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q = warp % nHC, js = warp / nHC, jt = jb + js, g = lane >> 2, t = lane & 3;
    const uint4 *wp = mixw + (size_t)(q * (nH / 16) + jt) * UPK * 32 + lane; const uint2 *ap = am + (size_t)c0 * UPK * 32 + lane;
    float d[NC][4] = {}; uint4 wn; uint2 an[NC];
    const auto ask = [&](int i) {
        wn = wp[i * 32];
        #pragma unroll
        for (int c = 0; c < NC; ++c) if (c < nc) an[c] = ap[(c * UPK + i) * 32];
    };
    ask(0);
    #pragma unroll 2
    for (int i = 0; i < UPK; ++i) {
        const uint4 w = wn; uint2 a[NC];
        #pragma unroll
        for (int c = 0; c < NC; ++c) a[c] = an[c];
        if (i + 1 < UPK) ask(i + 1);
        #pragma unroll
        for (int c = 0; c < NC; ++c) if (c < nc) mma_bf16(d[c], w, a[c]);
    }
    #pragma unroll
    for (int c = 0; c < NC; ++c) if (c < nc) {
        const float *h = hn + (size_t)((c0 + c) * 8 + 2 * t) * K4 + q * nH + jt * 16 + g;
        part[((js * nHC + q) * NC + c) * 32 + lane] = make_float4(sigm(d[c][0]) * h[0], sigm(d[c][1]) * h[K4], sigm(d[c][2]) * h[8], sigm(d[c][3]) * h[K4 + 8]);
    }
    __syncthreads();
    for (int c = q; c < nc; c += nHC) {                      // the warps of a set share out its eights of columns
        float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        #pragma unroll
        for (int s = 0; s < nHC; ++s) { const float4 v = part[((js * nHC + s) * NC + c) * 32 + lane]; s0 += v.x; s1 += v.y; s2 += v.z; s3 += v.w; }
        const int b = (c0 + c) * 8 + 2 * t; if (b >= B) continue;
        float *x = xf + (size_t)b * nH + jt * 16 + g;
        x[0] = s0 * (1.0f / nHC); x[8] = s2 * (1.0f / nHC); if (b + 1 < B) { x[nH] = s1 * (1.0f / nHC); x[nH + 8] = s3 * (1.0f / nHC); }
    }
}
// hs[stream s] += inject[s] * y.
// G blocks a stream, each over its own slice of nH. Nothing here reduces across j, so the split is exact rather
// than approximate: one block of 256 threads walked all 2,048 values of nH eight times on one multiprocessor, which
// the profile priced at 307 us over the step's write-backs. G = 1 is the original launch.
template <int G>
__global__ void k4_write(float *hs, const float *inj, const float *y, int ystride) { PDL_WAIT();
    const int b = blockIdx.x / G, j0 = (blockIdx.x % G) * (nH / G), j1 = j0 + nH / G;
    for (int j = j0 + threadIdx.x; j < j1; j += blockDim.x) { const float v = y[(size_t)b * ystride + j]; for (int s = 0; s < nHC; ++s) { float &h = hs[(size_t)b * K4 + s * nH + j]; h = hsr(h + inj[b * nHC + s] * v); } }
}

// block_sum with one barrier instead of one a level. The tree adds thread i and thread i + s for s = half the block
// down to one: across the warps first (same lane), then inside a warp, lane with lane ^ 16, ^ 8, ... - which is what
// the shuffles below do, pair for pair, so the result is the same float. red is written once and read once: a second
// sum in the same kernel needs an array of its own (the tree's last barrier is what let it reuse one).
template <int W>
__device__ __forceinline__ float block_sum_w(float v, float *red) {
    red[threadIdx.x] = v;
    __syncthreads();
    const int lane = threadIdx.x & 31;
    float a[W];
    #pragma unroll
    for (int w = 0; w < W; ++w) a[w] = red[w * 32 + lane];
    #pragma unroll
    for (int h = W / 2; h > 0; h >>= 1)
        #pragma unroll
        for (int i = 0; i < h; ++i) a[i] += a[i + h];
    float t = a[0];
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) t += __shfl_xor_sync(0xffffffffu, t, o);
    return t;
}
// DeltaNet's ring of earlier inputs: [slot][position % R][channel]. A kernel reads the same three positions of 128 neighbouring channels,
// so they are whole lines whatever R is. Q4_RINGC: [slot][channel][position % R], as it was: 12 -> 20 slots cost 10 us a round there.
#ifdef Q4_RINGC
__device__ __forceinline__ float *rg_at(float *ring, int slot, int c, int R) { return ring + ((size_t)slot * gCONV + c) * R; }
__device__ __forceinline__ const float *rg_at(const float *ring, int slot, int c, int R) { return ring + ((size_t)slot * gCONV + c) * R; }
__device__ __forceinline__ int rgi(int x) { return x; }
#else
__device__ __forceinline__ float *rg_at(float *ring, int slot, int c, int R) { return ring + (size_t)slot * gCONV * R + c; }
__device__ __forceinline__ const float *rg_at(const float *ring, int slot, int c, int R) { return ring + (size_t)slot * gCONV * R + c; }
__device__ __forceinline__ int rgi(int x) { return x * gCONV; }
#endif
// Gated DeltaNet. First the causal convolution (four taps) and SiLU on q, k, v, and the decay and beta of every head.
// R: slots of the ring, at least 3 (the three taps the convolution keeps). The value written at position p lives
// in slot p % R, so a rejected draft column writes a slot that no accepted position reads back: with R = 3 the
// write at p takes the very tap a restart at p needs, which is what makes a rejected column unrecoverable.
// gCV blocks a column, a thread a channel: one block of 1,024 threads walked the 8,192 channels eight at a time, each
// round of loads waited for before the next (5.5 us a layer in a step, 11 in a chunk).
#ifndef Q4_CVT
#define Q4_CVT 128
#endif
constexpr int gCV = gCONV / Q4_CVT;                          // four warps a block: a multiprocessor moves about four at a time
static_assert(gCONV % Q4_CVT == 0, "the convolution's channels in whole blocks");
static_assert(Q4_CVT == gLD, "a block of the convolution is one head's vector: the chunk's q and k are normalized there");
static_assert(gLD % 64 == 0 && (gLD / 32 & (gLD / 32 - 1)) == 0, "a head's block is a power of two of warps, two or more");
// A chunk's launch had three more kernels a DeltaNet layer than a step - the ring, the normalized q and k, the
// output's norm - which is most of why a launch of one column cost 0.38 ms more than a step. Two of them are here
// now. qkn: a block of this kernel is one head's q or k (Q4_CVT == gLD), so it has the 128 values the norm sums
// and writes the normalized vector itself, the sum in block_sum's order. ringin: every column writes its own slot
// of the ring here, which is safe when the ring has three slots more than the launch has columns (no column's slot
// is then a tap another column reads); a wider launch leaves it to k4_gdn_ring after this kernel, as before.
__global__ void k4_gdn_conv(const float *proj, int stride, const float *convw, float *ring, const float *a_log, const float *dt_bias, float *qkv, float *meta, const int *posd, const Col *cc, int R,
                            float *qkn = nullptr, int ringin = 0) { PDL_WAIT();
    __shared__ float red[Q4_CVT];
    const int b = blockIdx.x / gCV, c = (blockIdx.x % gCV) * Q4_CVT + threadIdx.x; const float *p = proj + (size_t)b * stride;
    const float4 w = *(const float4 *)(convw + (size_t)c * 4);
    if (cc) {                                                // a chunk: the taps come from the earlier columns, or from the ring
        const Col c0 = cc[b]; if (c0.slot < 0) return;
        const int pos = c0.pos;
        float *rg = rg_at(ring, c0.slot, c, R);
        const float cur = p[c];
        const float x3 = c0.back >= 3 ? p[c - 3 * stride] : rg[rgi((pos + 3 * R - 3) % R)], x2 = c0.back >= 2 ? p[c - 2 * stride] : rg[rgi((pos + 3 * R - 2) % R)], x1 = c0.back >= 1 ? p[c - stride] : rg[rgi((pos + 3 * R - 1) % R)];
        const float v = silu(w.x * x3 + w.y * x2 + w.z * x1 + w.w * cur);
        qkv[(size_t)b * gCONV + c] = v;
        if (ringin) rg[rgi(pos % R)] = cur;
        const int blk = blockIdx.x % gCV;
        if (qkn && blk < 2 * gKH) {
            const float n = block_sum_w<Q4_CVT / 32>(v * v, red);
            const int kh = blk % gKH, d = threadIdx.x;
            float *o = qkn + ((size_t)b * 2 * gKH + 2 * kh) * gLD;
            if (blk < gKH) o[d] = v * (1.0f / sqrtf(n + 1e-6f)) / sqrtf((float)gLD); else o[gLD + d] = v * (1.0f / sqrtf(n + 1e-6f));
        }
    } else {
        const int pos = posd[b];
        float *rg = rg_at(ring, b, c, R);
        const float cur = p[c], x3 = rg[rgi((pos + 3 * R - 3) % R)], x2 = rg[rgi((pos + 3 * R - 2) % R)], x1 = rg[rgi((pos + 3 * R - 1) % R)];
        qkv[(size_t)b * gCONV + c] = silu(w.x * x3 + w.y * x2 + w.z * x1 + w.w * cur);
        rg[rgi(pos % R)] = cur;
    }
    if (blockIdx.x % gCV == 0 && threadIdx.x < gVH) {
        const int h = threadIdx.x;
        meta[(size_t)b * 2 * gVH + h] = expf(-expf(a_log[h]) * softplus(p[gCONV + gVH * gLD + h] + dt_bias[h]));
        meta[(size_t)b * 2 * gVH + gVH + h] = sigm(p[gCONV + gVH * gLD + gVH + h]);
    }
}
__global__ void k4_gdn_ring(const float *proj, int stride, float *ring, const Col *cc, int R) { PDL_WAIT();
    // Only the last three columns of a chunk need to leave their value in the ring when the next chunk starts
    // right after the last one - which is true of a prefill and false of a draft, where the next launch starts at
    // the accepted position and wants the taps of columns that were not the last three. With more ring slots than
    // the chunk has columns, every column can write its own slot without taking another's tap, so it does.
    const int b = blockIdx.x / gCV, c = (blockIdx.x % gCV) * Q4_CVT + threadIdx.x; const Col c0 = cc[b];
    if (c0.slot < 0 || (c0.rem >= 3 && R <= c0.back + c0.rem + 1)) return;
    rg_at(ring, c0.slot, c, R)[rgi(c0.pos % R)] = proj[(size_t)b * stride + c];
}
// k4_gdn_state for a chunk, in three launches with the same arithmetic. (a) One block per (column, key head): the
// normalized q and k. (b) One block per (sequence, value head) walks that sequence's columns in order; a thread owns
// one value column of the state and needs nothing from the others, so the walk has no barrier. (c) One block per
// (column, value head): the normalized, gated output.
__global__ void k4_gdn_qk(const float *qkv, float *qkn) { PDL_WAIT();
    __shared__ float red[gLD];
    const int b = blockIdx.x / gKH, kh = blockIdx.x % gKH, d = threadIdx.x;
    const float *c = qkv + (size_t)b * gCONV;
    const float q = c[kh * gLD + d], k = c[gKH * gLD + kh * gLD + d];
    const float nq = block_sum(q * q, red), nk = block_sum(k * k, red);
    float *o = qkn + ((size_t)b * 2 * gKH + 2 * kh) * gLD;
    o[d] = q * (1.0f / sqrtf(nq + 1e-6f)) / sqrtf((float)gLD); o[gLD + d] = k * (1.0f / sqrtf(nk + 1e-6f));
}
// The state's update, S * dec + k * delta, with the contraction written out. Left to the compiler, the same source
// line became a different fused operation in different kernels (and in one kernel after an unrelated edit), which
// is one bit now and then and a different token a hundred positions later. This is the form the step had: a chunk
// agrees with the steps on 256 of 256 picks with it and on 251 with the other one.
__device__ __forceinline__ float GDN_UPD(float s, float dec, float k, float delta) { return fmaf(s, dec, __fmul_rn(k, delta)); }
// A partial sum over 32 keys is GCH interleaved chains, joined as (c0 + c1) + (c2 + c3): in one chain every addition waits
// four cycles for the one before, and a long prompt's state is nothing but such waits. Every form of the state adds so.
#ifndef Q4_GCH
#define Q4_GCH 4
#endif
constexpr int GCH = Q4_GCH;
__device__ __forceinline__ float gdn_join(const float *a) { return GCH == 4 ? (a[0] + a[GCH > 1]) + (a[GCH > 2 ? 2 : 0] + a[GCH > 3 ? 3 : 0]) : GCH == 2 ? a[0] + a[GCH > 1] : a[0]; }
// M: slots of the recurrent state, at least 1. Slot p % M holds the state AFTER position p, so a position reads
// the slot the position before it wrote and writes its own. Every element of the state is written at every
// position already, so reading one slot and writing another costs not one byte more - what the slots buy is a
// rejected draft column that leaves the committed state where it was. M = 1 makes both indices 0: the update in
// place, which is what this did before and what an A/B against it has to reproduce bit for bit.
// ONE: the one-slot case as its own instantiation. Two pointers over the same memory cost 6.9 % of the whole step
// measured against the version before the slots, binaries interleaved - the inner loops walk 128 values twice and
// a separate read and write address is apparently one address register too many. With ONE the write pointer IS
// the read pointer, which is the update in place this had before, and the slots cost nothing when unused.
template <bool ONE>
__global__ void k4_gdn_seq(const float *qkv, const float *qkn, const float *meta, Sty *Sg, float *out, const Seg *segs, int M) { PDL_WAIT();
    const Seg sg = segs[blockIdx.x / gVH]; const int h = blockIdx.x % gVH, d = threadIdx.x, kh = h / (gVH / gKH);
    Sty *const Sb = Sg + (size_t)sg.slot * M * gVH * gLD * gLD;
    for (int i = 0; i < sg.n; ++i) {
        const int b = sg.col0 + i, pos = sg.pos0 + i;
        Sty *const S = Sb + (ONE ? (size_t)h : (size_t)((pos + M - 1) % M) * gVH + h) * gLD * gLD;
        Sty *const Sw = ONE ? S : Sb + ((size_t)(pos % M) * gVH + h) * gLD * gLD;
        const float *qs = qkn + ((size_t)b * 2 * gKH + 2 * kh) * gLD, *ks = qs + gLD;
        const float v = qkv[(size_t)b * gCONV + 2 * gKH * gLD + h * gLD + d];
        const float dec = meta[(size_t)b * 2 * gVH + h], beta = meta[(size_t)b * 2 * gVH + gVH + h];
        float ska[Q4_GS][GCH] = {}, oa[Q4_GS][GCH] = {};
        for (int kk = 0; kk < gLD; kk += Q4_GS)
            #pragma unroll
            for (int u = 0; u < Q4_GS; ++u) ska[u][kk / Q4_GS % GCH] = fmaf(sld(S, (kk + u) * (size_t)gLD + d) * dec, ks[kk + u], ska[u][kk / Q4_GS % GCH]);
        float sk = 0; for (int u = 0; u < Q4_GS; ++u) sk += gdn_join(ska[u]);
        const float delta = (v - sk) * beta;
        for (int kk = 0; kk < gLD; kk += Q4_GS)
            #pragma unroll
            for (int u = 0; u < Q4_GS; ++u) { const float sn = GDN_UPD(sld(S, (kk + u) * (size_t)gLD + d), dec, ks[kk + u], delta);
#if !Q4_NOWRITE
                sst(Sw, (kk + u) * (size_t)gLD + d, sn);
#endif
                oa[u][kk / Q4_GS % GCH] = fmaf(sn, qs[kk + u], oa[u][kk / Q4_GS % GCH]); }
        float o = 0; for (int u = 0; u < Q4_GS; ++u) o += gdn_join(oa[u]);
        out[(size_t)b * gOUT + h * gLD + d] = o;
    }
}
// The chunk's state update without the slots: for a draft. k4_gdn_seq reads the whole state twice and writes it once
// for EVERY column - 32 heads of 128 x 128 a layer, 6 MB a column a layer, 1.4 GB a launch of eight columns over
// thirty layers, as much as the weights - because a rejected column must leave the committed state untouched and the
// slots are how. But a column's whole effect on the state is S <- S * dec + k (x) delta: one scalar and two vectors.
// So the state is read ONCE, carried through the columns in shared memory, and never written by them; each column
// leaves (dec, k, delta) in a log instead. The NEXT launch is told how many of those columns held, replays exactly
// those into the state it has just read, and writes that back: one read and one write of the state a launch,
// whatever its width. Thread d owns column d of the state and nothing crosses threads, so a head is gLQ blocks.
// The log is two buffers used in turn (par): a launch reads the last one's keys while writing its own.
// Laid out for latency, and for the SAME ARITHMETIC as k4_gdn_seq and the step: a block is one head's 32 columns of
// the state (a quarter of it) held in shared memory, loaded and stored as wide rows by all 128 threads at once.
// A column is then four threads, one for each of the four interleaved chains the step's sums are made of
// (Q4_GS == 4): each runs its own chain over 32 keys in order and the four are added in the step's order, so
// every sum is the same sequence of operations as before and a chunk still agrees with the steps bit for bit.
constexpr int gLOGW = 2 * gLD + 1, gLOGC = 8, gQC = 32;           // gLOGC: the guesses a launch can hold
constexpr size_t gLOGL = (size_t)2 * gLOGC * gVH * gLOGW;      // a lane's log: both parities
__device__ __forceinline__ float *gdn_log(float *lg, int par, int col, int h) { return lg + (((size_t)par * gLOGC + col) * gVH + h) * gLOGW; }
__device__ __forceinline__ float gdn_sum4(float a, int u) {   // ((s0 + s1) + s2) + s3 over the column's four lanes
    const float b = __shfl_xor_sync(0xffffffffu, a, 1);       // the pair's other half
    const float p = (u & 1) ? b + a : a + b;                  // s0 + s1 in lanes 0 and 1, s2 + s3's operands in 2 and 3
    const float s2 = __shfl_sync(0xffffffffu, a, (threadIdx.x & 28) | 2), s3 = __shfl_sync(0xffffffffu, a, (threadIdx.x & 28) | 3);
    const float p01 = __shfl_sync(0xffffffffu, p, threadIdx.x & 28);
    return (p01 + s2) + s3;
}
// Pend, a segment: np columns of the sequence's last draft launch held and are replayed first; par is the log's
// turn; commit says every column of THIS launch is certain (a prompt, or a column nobody guessed), so the state is
// written at the end and nothing is logged. One sequence drafts at a time, so there is one log.
struct Pend { int np, par, commit, lane; };                    // lane: which of the logs is this sequence's (Engine4::lanes)
// Q4_STAMP: the card's clock after every stage of a launch (nanoseconds). It waits for the kernel before it, so the
// difference between two stamps is what the stage between them took in place, with the memory traffic it really has.
__global__ void k4_stamp(unsigned long long *p) { PDL_WAIT(); unsigned long long v; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v)); *p = v; }
// A chunk's columns, segments and pending counts from the host's mapped lists, in a kernel instead of three copy
// nodes: a graph with copies in it launched in 35 us against 8.5 for one of kernels only (the copy engine's
// submissions), and that launch was the drafted round's longest wait on the host. Read when the kernel runs, as the
// copies were. Its only child is k4_cbegin, which reads the columns after its wait.
__global__ void k4_cin(const Col *hc, const Seg *hs, const Pend *hp, Col *dc, Seg *ds, Pend *dp, int n, int nseg) { PDL_WAIT();
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dc[i] = hc[i];
    if (i < nseg) { ds[i] = hs[i]; if (hp) dp[i] = hp[i]; }
}
__global__ void k4_cout(const int *cpick, int *hpick, int n) { PDL_WAIT(); const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) hpick[i] = cpick[i]; }
__global__ void k4_gdn_lazy(const float *qkv, const float *qkn, const float *meta, Sty *Sg, float *out, const Seg *segs, float *lg, const Pend *pend, int M) { PDL_WAIT();
    __shared__ __align__(16) float st[gLD][gQC];             // [key][column of this quarter]
    const int si = blockIdx.x / (gVH * 4), bx = blockIdx.x % (gVH * 4);
    const Seg sg = segs[si]; const Pend pd = pend[si]; lg += pd.lane * gLOGL;
    if (sg.n == 0 && pd.np == 0) return;
    const int h = bx / 4, d0 = (bx % 4) * gQC, t = threadIdx.x, dl = t >> 2, u = t & 3, d = d0 + dl, kh = h / (gVH / gKH);
    Sty *const S = Sg + ((size_t)sg.slot * M * gVH + h) * gLD * gLD;       // the committed state: sub-slot 0, [key][column]
    for (int c = 0; c < gQC; c += 4) *(float4 *)&st[t][c] = *(const float4 *)(S + (size_t)t * gLD + d0 + c);   // thread t: key row t
    __syncthreads();
    // A draft launch's first column is the settled token, so the state after it is settled too and is what goes
    // back: only the guesses behind it are logged, and the next launch replays those that held (np - 1 of them).
    const int np = pd.np > 0 ? pd.np - 1 : 0, par = pd.par; const bool commit = pd.commit && sg.n > 0;
    for (int i = 0; i < np; ++i) {                             // the guesses of the last launch that held
        const float *e = gdn_log(lg, 1 - par, i, h); const float dec = e[0], delta = e[1 + gLD + d];
        for (int kk = u; kk < gLD; kk += 4) st[kk][dl] = GDN_UPD(st[kk][dl], dec, e[1 + kk], delta);
    }
    if (np && sg.n == 0) {                                     // nothing new to read: the replay alone is written
        __syncthreads();
        for (int c = 0; c < gQC; c += 4) *(float4 *)(S + (size_t)t * gLD + d0 + c) = *(const float4 *)&st[t][c];
    }
    for (int i = 0; i < sg.n; ++i) {
        const int b = sg.col0 + i;
        const float *qs = qkn + ((size_t)b * 2 * gKH + 2 * kh) * gLD, *ks = qs + gLD;
        const float v = qkv[(size_t)b * gCONV + 2 * gKH * gLD + h * gLD + d];
        const float dec = meta[(size_t)b * 2 * gVH + h], beta = meta[(size_t)b * 2 * gVH + gVH + h];
        float skc[GCH] = {}, oac[GCH] = {};
        for (int kk = u; kk < gLD; kk += 4) skc[kk / 4 % GCH] = fmaf(st[kk][dl] * dec, ks[kk], skc[kk / 4 % GCH]);
        const float delta = (v - gdn_sum4(gdn_join(skc), u)) * beta;
        for (int kk = u; kk < gLD; kk += 4) { const float sn = GDN_UPD(st[kk][dl], dec, ks[kk], delta); st[kk][dl] = sn; oac[kk / 4 % GCH] = fmaf(sn, qs[kk], oac[kk / 4 % GCH]); }
        const float o = gdn_sum4(gdn_join(oac), u);
        if (u == 0) out[(size_t)b * gOUT + h * gLD + d] = o;
        if (!commit && i == 0) {                               // what is settled goes back BEFORE a guess touches it
            __syncthreads();
            for (int c = 0; c < gQC; c += 4) *(float4 *)(S + (size_t)t * gLD + d0 + c) = *(const float4 *)&st[t][c];
            __syncthreads();
        } else if (!commit) {
            float *e = gdn_log(lg, par, i - 1, h);
            if (u == 0) e[1 + gLD + d] = delta;
            if (d0 == 0) { e[1 + t] = ks[t]; if (t == 0) e[0] = dec; }
        }
    }
    if (commit) {
        __syncthreads();
        for (int c = 0; c < gQC; c += 4) *(float4 *)(S + (size_t)t * gLD + d0 + c) = *(const float4 *)&st[t][c];
    }
}
// k4_gdn_lazy with the state in registers: thread (column dl, lane u) holds keys u, u + 4, ... of its column, which
// are the only ones it ever reads or writes, so shared memory is only the staging for the coalesced loads and stores.
// The same products in the same order: every float is k4_gdn_lazy's. Q4_LAZYR=0 restores k4_gdn_lazy.
// QC columns a block, gLD / QC blocks a head (the columns of the state never meet: only the log is shared, and the
// block with column 0 writes its keys). The next column's keys are read while this one is computed.
template <int QC>
__global__ void __launch_bounds__(4 * QC) k4_gdn_lazyr(const float *qkv, const float *qkn, const float *meta, Sty *Sg, float *out, const Seg *segs, float *lg, const Pend *pend, int M) {
    // Before the wait: the state, and the replay of the last launch's held columns from its log - all written by
    // launches before this one. Only the columns' q, k, v, decay and beta (the kernels just before) wait.
    constexpr int NB = gLD / QC, NT = 4 * QC;
    __shared__ __align__(16) float st[gLD][QC];
    const int si = blockIdx.x / (gVH * NB), bx = blockIdx.x % (gVH * NB);
    const Seg sg = segs[si]; const Pend pd = pend[si]; lg += pd.lane * gLOGL;
    if (sg.n == 0 && pd.np == 0) { PDL_WAIT(); return; }
    const int h = bx / NB, d0 = (bx % NB) * QC, t = threadIdx.x, dl = t >> 2, u = t & 3, d = d0 + dl, kh = h / (gVH / gKH);
    Sty *const S = Sg + ((size_t)sg.slot * M * gVH + h) * gLD * gLD;
    for (int x = t; x < gLD * QC / 4; x += NT) { const int row = x / (QC / 4), c = (x % (QC / 4)) * 4; *(float4 *)&st[row][c] = *(const float4 *)(S + (size_t)row * gLD + d0 + c); }
    __syncthreads();
    float sv[gLD / 4];
    #pragma unroll
    for (int r = 0; r < gLD / 4; ++r) sv[r] = st[4 * r + u][dl];
    auto put = [&]() {                                         // registers -> shared -> the committed state
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < gLD / 4; ++r) st[4 * r + u][dl] = sv[r];
        __syncthreads();
        for (int x = t; x < gLD * QC / 4; x += NT) { const int row = x / (QC / 4), c = (x % (QC / 4)) * 4; *(float4 *)(S + (size_t)row * gLD + d0 + c) = *(const float4 *)&st[row][c]; }
    };
    const int np = pd.np > 0 ? pd.np - 1 : 0, par = pd.par; const bool commit = pd.commit && sg.n > 0;
    for (int i = 0; i < np; ++i) {
        const float *e = gdn_log(lg, 1 - par, i, h); const float dec = e[0], delta = e[1 + gLD + d];
        #pragma unroll
        for (int r = 0; r < gLD / 4; ++r) sv[r] = GDN_UPD(sv[r], dec, e[1 + 4 * r + u], delta);
    }
    if (np && sg.n == 0) put();
    PDL_WAIT();
    float kn[gLD / 4], qn[gLD / 4], vn = 0, dn = 0, bn = 0;
    auto fetch = [&](int b) {
        const float *qs = qkn + ((size_t)b * 2 * gKH + 2 * kh) * gLD, *ks = qs + gLD;
        #pragma unroll
        for (int r = 0; r < gLD / 4; ++r) { kn[r] = ks[4 * r + u]; qn[r] = qs[4 * r + u]; }
        vn = qkv[(size_t)b * gCONV + 2 * gKH * gLD + h * gLD + d];
        dn = meta[(size_t)b * 2 * gVH + h]; bn = meta[(size_t)b * 2 * gVH + gVH + h];
    };
    if (sg.n) fetch(sg.col0);
    for (int i = 0; i < sg.n; ++i) {
        const int b = sg.col0 + i;
        const float *ks = qkn + ((size_t)b * 2 * gKH + 2 * kh) * gLD + gLD;
        float kr[gLD / 4], qr[gLD / 4];
        #pragma unroll
        for (int r = 0; r < gLD / 4; ++r) { kr[r] = kn[r]; qr[r] = qn[r]; }
        const float v = vn, dec = dn, beta = bn;
        if (i + 1 < sg.n) fetch(b + 1);
        float skc[GCH] = {}, oac[GCH] = {};
        #pragma unroll
        for (int r = 0; r < gLD / 4; ++r) skc[r % GCH] = fmaf(sv[r] * dec, kr[r], skc[r % GCH]);
        const float delta = (v - gdn_sum4(gdn_join(skc), u)) * beta;
        #pragma unroll
        for (int r = 0; r < gLD / 4; ++r) { const float sn = GDN_UPD(sv[r], dec, kr[r], delta); sv[r] = sn; oac[r % GCH] = fmaf(sn, qr[r], oac[r % GCH]); }
        const float o = gdn_sum4(gdn_join(oac), u);
        if (u == 0) out[(size_t)b * gOUT + h * gLD + d] = o;
        if (!commit && i == 0) { put(); __syncthreads(); }
        else if (!commit) {
            float *e = gdn_log(lg, par, i - 1, h);
            if (u == 0) e[1 + gLD + d] = delta;
            if (d0 == 0) { for (int x = t; x < gLD; x += NT) e[1 + x] = ks[x]; if (t == 0) e[0] = dec; }
        }
    }
    if (commit) put();
}
// k4_gdn_lazyr for a prompt, with a column's keys on 8 threads (16 are no quicker than 4). The time of k4_gdn_lazyr goes with its instructions,
// some 400 a warp and column, and a multiprocessor had four warps of it, one for each of its schedulers: a warp cannot
// start an instruction every cycle, so most of the cycles went by empty. Thread u holds the keys u, u + NL, ...; the 16
// chains (kk mod 16) are those of gdn_join and gdn_sum4, so every float is k4_gdn_lazyr's.
static_assert(Q4_GS * GCH == 16, "gdn_sumn's sixteen chains");
template <int NL>
__device__ __forceinline__ float gdn_sumn(const float *a, int u) {
    if (NL == 4) return gdn_sum4((a[0] + a[16 / NL > 1]) + (a[16 / NL > 2 ? 2 : 0] + a[16 / NL > 3 ? 3 : 0]), u);
    float s;
    if (NL == 8) { s = a[0]; float z = a[16 / NL > 1]; s += __shfl_xor_sync(0xffffffffu, s, 4); z += __shfl_xor_sync(0xffffffffu, z, 4); s += z; }   // c0 + c1 over the lanes, c2 + c3 likewise
    else { s = a[0]; s += __shfl_xor_sync(0xffffffffu, s, 4); s += __shfl_xor_sync(0xffffffffu, s, 8); }
    return gdn_sum4(s, u & 3);
}
template <int QC, int NL>
__global__ void __launch_bounds__(NL * QC) k4_gdn_lazyn(const float *qkv, const float *qkn, const float *meta, Sty *Sg, float *out, const Seg *segs, float *lg, const Pend *pend, int M) {
    // Before the wait: the state, and the replay of the last launch's held columns from its log - all written by
    // launches before this one. Only the columns' q, k, v, decay and beta (the kernels just before) wait.
    constexpr int NB = gLD / QC, NT = NL * QC, NK = gLD / NL;
    __shared__ __align__(16) float st[gLD][QC];
    const int si = blockIdx.x / (gVH * NB), bx = blockIdx.x % (gVH * NB);
    const Seg sg = segs[si]; const Pend pd = pend[si]; lg += pd.lane * gLOGL;
    if (sg.n == 0 && pd.np == 0) { PDL_WAIT(); return; }
    const int h = bx / NB, d0 = (bx % NB) * QC, t = threadIdx.x, dl = t / NL, u = t % NL, d = d0 + dl, kh = h / (gVH / gKH);
    Sty *const S = Sg + ((size_t)sg.slot * M * gVH + h) * gLD * gLD;
    for (int x = t; x < gLD * QC / 4; x += NT) { const int row = x / (QC / 4), c = (x % (QC / 4)) * 4; *(float4 *)&st[row][c] = *(const float4 *)(S + (size_t)row * gLD + d0 + c); }
    __syncthreads();
    float sv[NK];
    #pragma unroll
    for (int r = 0; r < NK; ++r) sv[r] = st[NL * r + u][dl];
    auto put = [&]() {                                         // registers -> shared -> the committed state
        __syncthreads();
        #pragma unroll
        for (int r = 0; r < NK; ++r) st[NL * r + u][dl] = sv[r];
        __syncthreads();
        for (int x = t; x < gLD * QC / 4; x += NT) { const int row = x / (QC / 4), c = (x % (QC / 4)) * 4; *(float4 *)(S + (size_t)row * gLD + d0 + c) = *(const float4 *)&st[row][c]; }
    };
    const int np = pd.np > 0 ? pd.np - 1 : 0, par = pd.par; const bool commit = pd.commit && sg.n > 0;
    for (int i = 0; i < np; ++i) {
        const float *e = gdn_log(lg, 1 - par, i, h); const float dec = e[0], delta = e[1 + gLD + d];
        #pragma unroll
        for (int r = 0; r < NK; ++r) sv[r] = GDN_UPD(sv[r], dec, e[1 + NL * r + u], delta);
    }
    if (np && sg.n == 0) put();
    PDL_WAIT();
    float kn[NK], qn[NK], vn = 0, dn = 0, bn = 0;
    auto fetch = [&](int b) {
        const float *qs = qkn + ((size_t)b * 2 * gKH + 2 * kh) * gLD, *ks = qs + gLD;
        #pragma unroll
        for (int r = 0; r < NK; ++r) { kn[r] = ks[NL * r + u]; qn[r] = qs[NL * r + u]; }
        vn = qkv[(size_t)b * gCONV + 2 * gKH * gLD + h * gLD + d];
        dn = meta[(size_t)b * 2 * gVH + h]; bn = meta[(size_t)b * 2 * gVH + gVH + h];
    };
    if (sg.n) fetch(sg.col0);
    for (int i = 0; i < sg.n; ++i) {
        const int b = sg.col0 + i;
        const float *ks = qkn + ((size_t)b * 2 * gKH + 2 * kh) * gLD + gLD;
        float kr[NK], qr[NK];
        #pragma unroll
        for (int r = 0; r < NK; ++r) { kr[r] = kn[r]; qr[r] = qn[r]; }
        const float v = vn, dec = dn, beta = bn;
        if (i + 1 < sg.n) fetch(b + 1);
        float skc[16 / NL] = {}, oac[16 / NL] = {};
        #pragma unroll
        for (int r = 0; r < NK; ++r) skc[r % (16 / NL)] = fmaf(sv[r] * dec, kr[r], skc[r % (16 / NL)]);
        const float delta = (v - gdn_sumn<NL>(skc, u)) * beta;
        #pragma unroll
        for (int r = 0; r < NK; ++r) { const float sn = GDN_UPD(sv[r], dec, kr[r], delta); sv[r] = sn; oac[r % (16 / NL)] = fmaf(sn, qr[r], oac[r % (16 / NL)]); }
        const float o = gdn_sumn<NL>(oac, u);
        if (u == 0) out[(size_t)b * gOUT + h * gLD + d] = o;
        if (!commit && i == 0) { put(); __syncthreads(); }
        else if (!commit) {
            float *e = gdn_log(lg, par, i - 1, h);
            if (u == 0) e[1 + gLD + d] = delta;
            if (d0 == 0) { for (int x = t; x < gLD; x += NT) e[1 + x] = ks[x]; if (t == 0) e[0] = dec; }
        }
    }
    if (commit) put();
}
__global__ void k4_gdn_fin(const float *proj, int stride, const float *gnorm, float *out, const Col *cc) { PDL_WAIT();
    __shared__ float red[gLD];
    const int b = blockIdx.x / gVH, h = blockIdx.x % gVH, d = threadIdx.x;
    if (cc && cc[b].slot < 0) return;
    const float o = out[(size_t)b * gOUT + h * gLD + d];
    const float on = block_sum_w<gLD / 32>(o * o, red);   // the same sum with one barrier
    out[(size_t)b * gOUT + h * gLD + d] = gnorm[d] * (o * (1.0f / sqrtf(on / gLD + eps))) * sigm(proj[(size_t)b * stride + gCONV + h * gLD + d]);
}
// One block per (stream, value head), one thread per value column: the state update and the gated, normalized output.
template <bool ONE>
__global__ void k4_gdn_state(const float *qkv, const float *meta, const float *proj, int stride, Sty *Sg, const float *gnorm, float *out, const int *posd, int M) { PDL_WAIT();
    __shared__ float red[gLD], redk[gLD], redo[gLD], qs[gLD], ks[gLD];   // 27 barriers of block_sum were most of the stage alone: 4.9 us
    const int b = blockIdx.x / gVH, h = blockIdx.x % gVH, d = threadIdx.x, kh = h / (gVH / gKH);
    const float *c = qkv + (size_t)b * gCONV;
    const float q = c[kh * gLD + d], k = c[gKH * gLD + kh * gLD + d], v = c[2 * gKH * gLD + h * gLD + d];
    redk[d] = k * k;                                         // both sums behind the one barrier of the first
    const float nq = block_sum_w<gLD / 32>(q * q, red);
    float nk; { const int lane = d & 31; float a[gLD / 32];
        #pragma unroll
        for (int w = 0; w < gLD / 32; ++w) a[w] = redk[w * 32 + lane];
        #pragma unroll
        for (int h = gLD / 64; h > 0; h >>= 1)
            #pragma unroll
            for (int i2 = 0; i2 < h; ++i2) a[i2] += a[i2 + h];
        nk = a[0];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) nk += __shfl_xor_sync(0xffffffffu, nk, o); }
    qs[d] = q * (1.0f / sqrtf(nq + 1e-6f)) / sqrtf((float)gLD); ks[d] = k * (1.0f / sqrtf(nk + 1e-6f));
    __syncthreads();
    const float dec = meta[(size_t)b * 2 * gVH + h], beta = meta[(size_t)b * 2 * gVH + gVH + h];
    const int pos = ONE ? 0 : posd[b];                       // the slots are indexed by position, as k4_gdn_seq
    Sty *const S = Sg + ((ONE ? (size_t)b : (size_t)b * M + (pos + M - 1) % M) * gVH + h) * gLD * gLD;   // [key][column]
    Sty *const Sw = ONE ? S : Sg + (((size_t)b * M + pos % M) * gVH + h) * gLD * gLD;
    // Q4_GS partial sums per dot product, so that the additions of a column do not wait for each other.
    // The column is read once, every load out before any value is used: the stage was 12 us a layer for two
    // megabytes, because each group of Q4_GS loads was waited for before the next was asked (the skip map priced it
    // above the product that feeds it). The sums and their order are the ones below, unchanged.
    float sv[gLD];
    #pragma unroll
    for (int kk = 0; kk < gLD; ++kk) sv[kk] = sld(S, kk * (size_t)gLD + d);
    float ska[Q4_GS][GCH] = {}, oa[Q4_GS][GCH] = {};
    #pragma unroll
    for (int kk = 0; kk < gLD; kk += Q4_GS)
        #pragma unroll
        for (int u = 0; u < Q4_GS; ++u) ska[u][kk / Q4_GS % GCH] = fmaf(sv[kk + u] * dec, ks[kk + u], ska[u][kk / Q4_GS % GCH]);
    float sk = 0; for (int u = 0; u < Q4_GS; ++u) sk += gdn_join(ska[u]);
    const float delta = (v - sk) * beta;
    #pragma unroll
    for (int kk = 0; kk < gLD; kk += Q4_GS)
        #pragma unroll
        for (int u = 0; u < Q4_GS; ++u) { const float sn = GDN_UPD(sv[kk + u], dec, ks[kk + u], delta); sst(Sw, (kk + u) * (size_t)gLD + d, sn); oa[u][kk / Q4_GS % GCH] = fmaf(sn, qs[kk + u], oa[u][kk / Q4_GS % GCH]); }
    float o = 0; for (int u = 0; u < Q4_GS; ++u) o += gdn_join(oa[u]);
    const float on = block_sum_w<gLD / 32>(o * o, redo);
    out[(size_t)b * gOUT + h * gLD + d] = gnorm[d] * (o * (1.0f / sqrtf(on / gLD + eps))) * sigm(proj[(size_t)b * stride + gCONV + h * gLD + d]);
}

// k4_gdn_state over four blocks a head, a cluster of four, 128 blocks for one stream instead of 32: a column of the
// state lives in one thread either way, but a block now holds 32 columns and its four warps take the keys by their
// remainder mod 4 - which is exactly how k4_gdn_state's four partial sums (Q4_GS) split them, in the same order. The
// output norm's tree begins across the four warps of a head (column / 32), which are now the cluster's four blocks:
// each lane adds the four blocks' squares in that tree from distributed shared memory, then the same shuffles. So
// every float is the one k4_gdn_state computes; only the state is read by four times as many multiprocessors.
static_assert(Q4_GS == 4 && gLD == 128, "the cluster split mirrors four partial sums over 128 keys");
__device__ __forceinline__ void cl_sync() { asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }
__device__ __forceinline__ float cl_ld(const float *p, unsigned rank) {   // a float in the shared memory of block `rank` of the cluster
    const unsigned a = (unsigned)__cvta_generic_to_shared(p); unsigned r; float v;
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank));
    asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(r) : "memory");
    return v;
}
template <bool ONE>
__global__ void __cluster_dims__(4, 1, 1) k4_gdn_state4(const float *qkv, const float *meta, const float *proj, int stride, Sty *Sg, const float *gnorm, float *out, const int *posd, int M) { PDL_WAIT();
    __shared__ float red[gLD], redk[gLD], qs[gLD], ks[gLD], ps[4][32], po[4][32], sq[32];
    const int quarter = blockIdx.x & 3, bh = blockIdx.x >> 2, b = bh / gVH, h = bh % gVH, t = threadIdx.x, kh = h / (gVH / gKH);
    const int w = t >> 5, lane = t & 31, d = quarter * 32 + lane;
    const float *c = qkv + (size_t)b * gCONV;
    const float q = c[kh * gLD + t], k = c[gKH * gLD + kh * gLD + t];
    redk[t] = k * k;
    const float nq = block_sum_w<gLD / 32>(q * q, red);
    float nk; { float a[gLD / 32];
        #pragma unroll
        for (int i = 0; i < gLD / 32; ++i) a[i] = redk[i * 32 + lane];
        #pragma unroll
        for (int hh = gLD / 64; hh > 0; hh >>= 1)
            #pragma unroll
            for (int i2 = 0; i2 < hh; ++i2) a[i2] += a[i2 + hh];
        nk = a[0];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) nk += __shfl_xor_sync(0xffffffffu, nk, o); }
    qs[t] = q * (1.0f / sqrtf(nq + 1e-6f)) / sqrtf((float)gLD); ks[t] = k * (1.0f / sqrtf(nk + 1e-6f));
    __syncthreads();
    const float dec = meta[(size_t)b * 2 * gVH + h], beta = meta[(size_t)b * 2 * gVH + gVH + h];
    const int pos = ONE ? 0 : posd[b];
    Sty *const S = Sg + ((ONE ? (size_t)b : (size_t)b * M + (pos + M - 1) % M) * gVH + h) * gLD * gLD;
    Sty *const Sw = ONE ? S : Sg + (((size_t)b * M + pos % M) * gVH + h) * gLD * gLD;
    float sv[gLD / 4];
    #pragma unroll
    for (int r = 0; r < gLD / 4; ++r) sv[r] = sld(S, (size_t)(4 * r + w) * gLD + d);   // key 4r + w: remainder w
    float skc[GCH] = {};
    #pragma unroll
    for (int r = 0; r < gLD / 4; ++r) skc[r % GCH] = fmaf(sv[r] * dec, ks[4 * r + w], skc[r % GCH]);
    ps[w][lane] = gdn_join(skc);
    __syncthreads();
    const float sk = ((ps[0][lane] + ps[1][lane]) + ps[2][lane]) + ps[3][lane];   // 0 + s0 + s1 + s2 + s3, as there
    const float v = c[2 * gKH * gLD + h * gLD + d];
    const float delta = (v - sk) * beta;
    float oac[GCH] = {};
    #pragma unroll
    for (int r = 0; r < gLD / 4; ++r) { const float sn = GDN_UPD(sv[r], dec, ks[4 * r + w], delta); sst(Sw, (size_t)(4 * r + w) * gLD + d, sn); oac[r % GCH] = fmaf(sn, qs[4 * r + w], oac[r % GCH]); }
    po[w][lane] = gdn_join(oac);
    __syncthreads();
    const float o = ((po[0][lane] + po[1][lane]) + po[2][lane]) + po[3][lane];
    if (w == 0) sq[lane] = o * o;
    cl_sync();
    if (w == 0) {
        float a[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = cl_ld(sq + lane, i);
        a[0] += a[2]; a[1] += a[3]; float on = a[0] + a[1];
        #pragma unroll
        for (int x = 16; x > 0; x >>= 1) on += __shfl_xor_sync(0xffffffffu, on, x);
        out[(size_t)b * gOUT + h * gLD + d] = gnorm[d] * (o * (1.0f / sqrtf(on / gLD + eps))) * sigm(proj[(size_t)b * stride + gCONV + h * gLD + d]);
    }
    cl_sync();                                               // the others' squares are read before any block leaves
}

// k4_gdn_conv and k4_gdn_state4 in one kernel, for the step: a thread computes the convolution of the channels it
// reads (its q and k channel, its value column) from the in product and the ring, and the decay and beta of its
// head, with k4_gdn_conv's own expressions - the same floats - and the conv kernel and its round trip through qkv
// are gone. A q or k channel is read by the eight blocks of the key head's two value heads, so one block writes its
// ring slot (the value head's first, quarter 0) and a value column's warp 0 writes its own; the slot written,
// pos % R, is never a tap of this position when R is at least 4 (rslot is). Q4_CS4=0: the two kernels.
template <bool ONE>
__global__ void __cluster_dims__(4, 1, 1) k4_gdn_cs4(const float *proj, int stride, const float *convw, float *ring, int R, const float *a_log, const float *dt_bias,
                                                     Sty *Sg, const float *gnorm, float *out, const int *posd, int M) {
    __shared__ float red[gLD], redk[gLD], qs[gLD], ks[gLD], ps[4][32], po[4][32], sq[32];
    const int quarter = blockIdx.x & 3, bh = blockIdx.x >> 2, b = bh / gVH, h = bh % gVH, t = threadIdx.x, kh = h / (gVH / gKH);
    const int w = t >> 5, lane = t & 31, d = quarter * 32 + lane;
    // Before the wait: everything a kernel before the last one wrote (with a programmatic launch this kernel runs
    // only once the kernel before it is past its own wait, so every earlier kernel is complete) - the position, the
    // state, the ring's taps, the weights. Only the in product's output (proj) waits.
    const int cpos = posd[b];
    const int pos = ONE ? 0 : cpos;
    Sty *const S = Sg + ((ONE ? (size_t)b : (size_t)b * M + (pos + M - 1) % M) * gVH + h) * gLD * gLD;
    Sty *const Sw = ONE ? S : Sg + (((size_t)b * M + pos % M) * gVH + h) * gLD * gLD;
    float sv[gLD / 4];
    #pragma unroll
    for (int r = 0; r < gLD / 4; ++r) sv[r] = sld(S, (size_t)(4 * r + w) * gLD + d);
    const int chq = kh * gLD + t, chk = gKH * gLD + kh * gLD + t, chv = 2 * gKH * gLD + h * gLD + d;
    float4 cw[3]; float tp[3][3]; float *rg[3];
    const int chs[3] = {chq, chk, chv};
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        cw[j] = *(const float4 *)(convw + (size_t)chs[j] * 4);
        rg[j] = rg_at(ring, b, chs[j], R);
        tp[j][0] = rg[j][rgi((cpos + 3 * R - 3) % R)]; tp[j][1] = rg[j][rgi((cpos + 3 * R - 2) % R)]; tp[j][2] = rg[j][rgi((cpos + 3 * R - 1) % R)];
    }
    const float ea = expf(a_log[h]), dtb = dt_bias[h], gn = gnorm[d];
    PDL_WAIT();
    const float *p = proj + (size_t)b * stride;
    const bool qkw = h % (gVH / gKH) == 0 && quarter == 0;
    float cv[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        const float cur = p[chs[j]];
        if (j < 2 ? qkw : w == 0) rg[j][rgi(cpos % R)] = cur;
        cv[j] = silu(cw[j].x * tp[j][0] + cw[j].y * tp[j][1] + cw[j].z * tp[j][2] + cw[j].w * cur);
    }
    const float q = cv[0], k = cv[1], v = cv[2];
    const float dec = expf(-ea * softplus(p[gCONV + gVH * gLD + h] + dtb)), beta = sigm(p[gCONV + gVH * gLD + gVH + h]);
    const float zg = p[gCONV + h * gLD + d];
    redk[t] = k * k;
    const float nq = block_sum_w<gLD / 32>(q * q, red);
    float nk; { float a[gLD / 32];
        #pragma unroll
        for (int i = 0; i < gLD / 32; ++i) a[i] = redk[i * 32 + lane];
        #pragma unroll
        for (int hh = gLD / 64; hh > 0; hh >>= 1)
            #pragma unroll
            for (int i2 = 0; i2 < hh; ++i2) a[i2] += a[i2 + hh];
        nk = a[0];
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) nk += __shfl_xor_sync(0xffffffffu, nk, o); }
    qs[t] = q * (1.0f / sqrtf(nq + 1e-6f)) / sqrtf((float)gLD); ks[t] = k * (1.0f / sqrtf(nk + 1e-6f));
    __syncthreads();
    float skc[GCH] = {};
    #pragma unroll
    for (int r = 0; r < gLD / 4; ++r) skc[r % GCH] = fmaf(sv[r] * dec, ks[4 * r + w], skc[r % GCH]);
    ps[w][lane] = gdn_join(skc);
    __syncthreads();
    const float sk = ((ps[0][lane] + ps[1][lane]) + ps[2][lane]) + ps[3][lane];
    const float delta = (v - sk) * beta;
    float oac[GCH] = {};
    #pragma unroll
    for (int r = 0; r < gLD / 4; ++r) { const float sn = GDN_UPD(sv[r], dec, ks[4 * r + w], delta); sst(Sw, (size_t)(4 * r + w) * gLD + d, sn); oac[r % GCH] = fmaf(sn, qs[4 * r + w], oac[r % GCH]); }
    po[w][lane] = gdn_join(oac);
    __syncthreads();
    const float o = ((po[0][lane] + po[1][lane]) + po[2][lane]) + po[3][lane];
    if (w == 0) sq[lane] = o * o;
    cl_sync();
    if (w == 0) {
        float a[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) a[i] = cl_ld(sq + lane, i);
        a[0] += a[2]; a[1] += a[3]; float on = a[0] + a[1];
        #pragma unroll
        for (int x = 16; x > 0; x >>= 1) on += __shfl_xor_sync(0xffffffffu, on, x);
        out[(size_t)b * gOUT + h * gLD + d] = gn * (o * (1.0f / sqrtf(on / gLD + eps))) * sigm(zg);
    }
    cl_sync();
}

// A CHUNK'S DELTANET AS ONE KERNEL (k4_gdn_conv with its normalized q and k, k4_gdn_lazyr, k4_gdn_fin; the ring too
// when the launch is narrow enough): a cluster of four blocks a (sequence, value head), k4_gdn_cs4's layout - thread
// (warp w, lane) holds keys 4 r + w of value column quarter * 32 + lane - walking the segment's columns in order.
// Every expression is the one of the kernel it replaces, in the same order: the convolution's four taps, the norms'
// block_sum_w trees (the output's across the cluster, as cs4 does), the replay and the log of k4_gdn_lazyr, so the
// floats are the same. Three kernels and their round trips through qkv, qkn, meta and out leave a layer.
// ringin: each column writes its ring slot here (the launch has at most R - 3 columns); otherwise k4_gdn_ring after.
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(gLD) k4_gdn_cl4(const float *proj, int stride, const float *convw, float *ring, int R, const float *a_log,
        const float *dt_bias, float *Sg, const float *gnorm, float *out, const Col *cc, const Seg *segs, float *lg, const Pend *pend, int ringin) {
    // k4_gdn_lazyr's layout: thread t is lane u = t & 3 of value column quarter * 32 + (t >> 2) and holds keys 4 r + u,
    // so a column's sums are gdn_sum4's shuffles and need no barrier; a q and a k channel are thread t's.
    __shared__ float red[gLD], redk[gLD], qs[gLD], ks[gLD], sq[2][32];
    const int quarter = blockIdx.x & 3, sh = blockIdx.x >> 2, si = sh / gVH, h = sh % gVH, t = threadIdx.x, kh = h / (gVH / gKH);
    const int lane = t & 31, dl = t >> 2, u = t & 3, d = quarter * 32 + dl;
    // Before the wait: the segment, the state, the replay of the held columns (k4_gdn_lazyr's), the weights.
    const Seg sg = segs[si]; const Pend pd = pend[si]; lg += pd.lane * gLOGL;
    if (sg.n == 0 && pd.np == 0) { PDL_WAIT(); return; }                    // the cluster's four blocks share the segment
    float *const S = Sg + ((size_t)sg.slot * gVH + h) * gLD * gLD;
    float sv[gLD / 4];
    #pragma unroll
    for (int r = 0; r < gLD / 4; ++r) sv[r] = S[(size_t)(4 * r + u) * gLD + d];
    auto put = [&]() {
        #pragma unroll
        for (int r = 0; r < gLD / 4; ++r) S[(size_t)(4 * r + u) * gLD + d] = sv[r];
    };
    const int np = pd.np > 0 ? pd.np - 1 : 0, par = pd.par; const bool commit = pd.commit && sg.n > 0;
    for (int i = 0; i < np; ++i) {
        const float *e = gdn_log(lg, 1 - par, i, h); const float dec = e[0], delta = e[1 + gLD + d];
        #pragma unroll
        for (int r = 0; r < gLD / 4; ++r) sv[r] = GDN_UPD(sv[r], dec, e[1 + 4 * r + u], delta);
    }
    if (np && sg.n == 0) { put(); PDL_WAIT(); return; }
    const int chq = kh * gLD + t, chk = gKH * gLD + kh * gLD + t, chv = 2 * gKH * gLD + h * gLD + d;
    const int chs[3] = {chq, chk, chv};
    float4 cw[3]; float *rg[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) { cw[j] = *(const float4 *)(convw + (size_t)chs[j] * 4); rg[j] = rg_at(ring, sg.slot, chs[j], R); }
    const float ea = expf(a_log[h]), dtb = dt_bias[h], gn = gnorm[d];
    const bool qkw = h % (gVH / gKH) == 0 && quarter == 0;
    // The taps: the ring's values of the three positions before the segment, then each column's own input - k4_gdn_conv
    // reads x3, x2, x1 from the earlier columns of the chunk where there are some and from the ring where not, which
    // is the same three values a column (tp[j][0] the oldest).
    float tp[3][3];
    {   const int p0 = cc[sg.col0].pos;
        #pragma unroll
        for (int j = 0; j < 3; ++j) { tp[j][0] = rg[j][rgi((p0 + 3 * R - 3) % R)]; tp[j][1] = rg[j][rgi((p0 + 3 * R - 2) % R)]; tp[j][2] = rg[j][rgi((p0 + 3 * R - 1) % R)]; }
    }
    PDL_WAIT();
    // A column's inputs from the in product, the next column's asked for while this one is computed.
    float ncur[3], nda, nbe, nz;
    auto fetch = [&](int b) {
        const float *p = proj + (size_t)b * stride;
        #pragma unroll
        for (int j = 0; j < 3; ++j) ncur[j] = p[chs[j]];
        nda = p[gCONV + gVH * gLD + h]; nbe = p[gCONV + gVH * gLD + gVH + h]; nz = p[gCONV + h * gLD + d];
    };
    fetch(sg.col0);
    for (int i = 0; i < sg.n; ++i) {
        const int b = sg.col0 + i, pos = cc[b].pos;
        float cv[3], cur[3];
        #pragma unroll
        for (int j = 0; j < 3; ++j) cur[j] = ncur[j];
        const float rda = nda, rbe = nbe, zg = nz;
        if (i + 1 < sg.n) fetch(b + 1);
        #pragma unroll
        for (int j = 0; j < 3; ++j) {
            cv[j] = silu(cw[j].x * tp[j][0] + cw[j].y * tp[j][1] + cw[j].z * tp[j][2] + cw[j].w * cur[j]);
            tp[j][0] = tp[j][1]; tp[j][1] = tp[j][2]; tp[j][2] = cur[j];
        }
        const float q = cv[0], k = cv[1], v = cv[2];
        const float dec = expf(-ea * softplus(rda + dtb)), beta = sigm(rbe);
        // Both norms' trees (block_sum_w's, each in its own array) behind one barrier.
        red[t] = q * q; redk[t] = k * k;
        __syncthreads();
        float nq, nk;
        {   float a[gLD / 32], c[gLD / 32];
            #pragma unroll
            for (int x = 0; x < gLD / 32; ++x) { a[x] = red[x * 32 + lane]; c[x] = redk[x * 32 + lane]; }
            #pragma unroll
            for (int hh = gLD / 64; hh > 0; hh >>= 1)
                #pragma unroll
                for (int x = 0; x < hh; ++x) { a[x] += a[x + hh]; c[x] += c[x + hh]; }
            nq = a[0]; nk = c[0];
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) { nq += __shfl_xor_sync(0xffffffffu, nq, o); nk += __shfl_xor_sync(0xffffffffu, nk, o); }
        }
        qs[t] = q * (1.0f / sqrtf(nq + 1e-6f)) / sqrtf((float)gLD); ks[t] = k * (1.0f / sqrtf(nk + 1e-6f));
        __syncthreads();
        float skc[GCH] = {}, oac[GCH] = {};
        #pragma unroll
        for (int r = 0; r < gLD / 4; ++r) skc[r % GCH] = fmaf(sv[r] * dec, ks[4 * r + u], skc[r % GCH]);
        const float delta = (v - gdn_sum4(gdn_join(skc), u)) * beta;
        #pragma unroll
        for (int r = 0; r < gLD / 4; ++r) { const float sn = GDN_UPD(sv[r], dec, ks[4 * r + u], delta); sv[r] = sn; oac[r % GCH] = fmaf(sn, qs[4 * r + u], oac[r % GCH]); }
        const float o = gdn_sum4(gdn_join(oac), u);
        if (u == 0) sq[i & 1][dl] = o * o;
        cl_sync();
        {   // the output norm's tree across the cluster (cs4's), in every warp: no barrier to hand its sum over
            float a[4];
            #pragma unroll
            for (int x = 0; x < 4; ++x) a[x] = cl_ld(sq[i & 1] + lane, x);
            a[0] += a[2]; a[1] += a[3]; float on = a[0] + a[1];
            #pragma unroll
            for (int x = 16; x > 0; x >>= 1) on += __shfl_xor_sync(0xffffffffu, on, x);
            if (u == 0) out[(size_t)b * gOUT + h * gLD + d] = gn * (o * (1.0f / sqrtf(on / gLD + eps))) * sigm(zg);
        }
        if (ringin) {
            if (qkw) { rg[0][rgi(pos % R)] = cur[0]; rg[1][rgi(pos % R)] = cur[1]; }
            if (u == 0) rg[2][rgi(pos % R)] = cur[2];
        }
        if (!commit && i == 0) put();                        // what is settled goes back before a guess touches it
        else if (!commit) {
            float *e = gdn_log(lg, par, i - 1, h);
            if (u == 0) e[1 + gLD + d] = delta;
            if (quarter == 0) { e[1 + t] = ks[t]; if (t == 0) e[0] = dec; }
        }
        // No barrier here: the squares alternate between two arrays, and a block rewrites one only after the next
        // column's cluster barrier, which every block reaches after its reads of this one.
    }
    cl_sync();                                               // before any block leaves, the others' last squares are read
    if (commit) put();
}

// Attention: queries (normalized, rotated), this token's keys and values into the cache, the indexer's queries and
// raw key, and the key of a block of aRATIO tokens when this token completes it. One block per (stream, vector), one
// thread per value.
// Where a slot's keys and values begin, in positions. Every slot has room for the same number, and slot 0 can have more
// (Engine4::load, lng), so one long conversation does not need that much in every slot. The raw indexer keys are only
// read back within their block of aRATIO tokens, so they go around a ring of aRAW positions. An argument of the kernels:
// as a __constant__ it made the step 2.5 % slower.
struct Room { int each, more; __device__ __forceinline__ size_t at(int sb) const { return (size_t)sb * each + (sb ? more : 0); } };
constexpr int aRAW = 4096;
static_assert(aRAW % aRATIO == 0, "a block of keys does not straddle the ring's end");
// The attention's keys and values are kept in eight bits, a vector of 256 with a scale for each 64 (Ks, Vs: the largest is 127). A column
// reads 2,048 of each a key head. Every path reads what is kept, so they agree. Keys are always read four neighbours at a time
// (a block of the selection), so the values lie as the value sum takes them: [block][key head][value][the four keys].
typedef signed char Kty; constexpr int aQV = 64, aQN = aHD / aQV;
__device__ __forceinline__ void kv_put(float v, int d, Kty *to, int step, float *scale, float *red) {   // thread d of aHD has value d
    static_assert(aHD == 4 * aQV, "four scales"); const int lane = d & 31, w = d >> 5; float m = fabsf(v);
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
    if (lane == 0) red[w] = m;
    __syncthreads();
    m = fmaxf(red[w & ~1], red[w | 1]);
    to[d * step] = (Kty)__float2int_rn(m > 0 ? v * (127.0f / m) : 0.0f); if (d % aQV == 0) scale[d / aQV] = m / 127.0f;
    __syncthreads();
}
template <class T> __device__ __forceinline__ T *v_at(T *Vc, size_t key, int kv) { return Vc + ((key / aRATIO * aKVH + kv) * aHD) * aRATIO + key % aRATIO; }
constexpr int aVEC = aQH + 2 * aKVH + aIH + 1, aTH = aHD > aID ? aHD : aID;
__global__ void k4_attn_prep(const float *proj, int stride, const float *q_norm, const float *k_norm, const float *iq_norm, const float *ik_norm,
                             const float *invf, float *qn, Kty *Kc, Kty *Vc, float *Ks, float *Vs, float *iqb, float *IKraw, float *IG, const int *posd, const Room rm, int ctx,
                             const Col *cc, int vid0, int nv, int mode) { PDL_WAIT();
    // A chunk (cc) launches this twice: mode 1 with every vector, where the block key only stores its raw key, then
    // mode 2 with the block keys alone (vid0 = aVEC - 1, nv = 1), which read the raw keys of the columns before.
    __shared__ float red[aTH], sv[aTH];
    const int b = blockIdx.x / nv, vid = vid0 + blockIdx.x % nv, d = threadIdx.x; const float *p = proj + (size_t)b * stride;
    if (cc && cc[b].slot < 0) return;
    const int pos = cc ? cc[b].pos : posd[b], sb = cc ? cc[b].slot : b;
    const float *src, *w; float *dst; Kty *kd = nullptr; float *ks = nullptr; int n = aHD, rp = pos;
    if (vid < aQH) { src = p + vid * 2 * aHD; w = q_norm; dst = qn + ((size_t)b * aQH + vid) * aHD; }
    else if (vid < aQH + aKVH) { const int kv = vid - aQH; src = p + aQH * 2 * aHD + kv * aHD; w = k_norm; dst = nullptr; ks = Ks + ((rm.at(sb) + pos) * aKVH + kv) * aQN; kd = Kc + ((rm.at(sb) + pos) * aKVH + kv) * aHD; }
    else if (vid < aQH + 2 * aKVH) {
        const int kv = vid - aQH - aKVH;
        static_assert(aTH == aHD, "a thread a value"); const size_t y = (rm.at(sb) + pos) * aKVH + kv;
        kv_put(p[aQH * 2 * aHD + aKVH * aHD + kv * aHD + d], d, v_at(Vc, rm.at(sb) + pos, kv), aRATIO, Vs + y * aQN, red);
        return;
    } else if (vid < aQH + 2 * aKVH + aIH) { const int ih = vid - aQH - 2 * aKVH; n = aID; src = p + aIDX + ih * aID; w = iq_norm; dst = iqb + ((size_t)b * aIH + ih) * aID; }
    else { n = aID; src = nullptr; w = ik_norm; rp = pos + 1 - aRATIO; dst = IG + (rm.at(sb) / aRATIO + (pos + 1) / aRATIO - 1) * aID; }
    float x = 0;
    if (src) { if (d < n) x = src[d]; }
    else {
        float *raw = IKraw + ((size_t)sb * aRAW + pos % aRAW) * aID;
        const float cur = d < n ? p[aIDX + aIH * aID + d] : 0.0f;
        if (d < n && mode != 2) raw[d] = cur;
        if ((pos + 1) % aRATIO != 0 || mode == 1) return;
        if (d < n) { float m = cur; for (int r = 1; r < aRATIO; ++r) m += raw[d - r * aID]; x = m / aRATIO; }   // newest first
    }
    const float inv = 1.0f / sqrtf(block_sum(x * x, red) / n + eps);
    sv[d] = d < n ? x * inv * w[d] : 0.0f;
    __syncthreads();
    if (d >= n) return;
    if (d < aROT) {                                          // the first aROT values are rotated by the position
        const int j = d < aROT / 2 ? d : d - aROT / 2;
#ifdef SLIPSTREAM_VISION
        if ((unsigned)sb < visual_slots && visual_layouts[sb].count) rp = visual_index(sb, rp, j, false);
#endif
        const float f = (float)rp * invf[j], c = cosf(f), sn = sinf(f);
        x = d < aROT / 2 ? sv[d] * c - sv[d + aROT / 2] * sn : sv[d] * c + sv[j] * sn;
    } else x = sv[d];
    if (kd) kv_put(x, d, kd, 1, ks, red); else dst[d] = x;
}
// k4_attn_prep for a wide launch (mode 1), a block a column: a warp takes a whole vector, eight values a lane, 32 apart, so block_sum's tree and the
// rotation's pairs stay in a lane's registers down to the distance of 32, no barrier is left, and the sines are made once a warp. The same bits.
__global__ void __launch_bounds__(256) k4_attn_prepw(const float *proj, int stride, const float *q_norm, const float *k_norm, const float *iq_norm, const float *invf, float *qn, Kty *Kc, Kty *Vc,
                                                     float *Ks, float *Vs, float *iqb, float *IKraw, const Room rm, const Col *cc) { PDL_WAIT();
    constexpr int HR = aROT / 2, R1 = HR / 32, N8 = aHD / 32; static_assert(aHD == 256 && aID == 128 && HR % 32 == 0 && aHD == 4 * aQV, "whole warps");
    const int b = blockIdx.x, lane = threadIdx.x & 31, warp = threadIdx.x >> 5; const Col c0 = cc[b]; if (c0.slot < 0) return;
    const int pos = c0.pos, sb = c0.slot; const float *const p = proj + (size_t)b * stride; const size_t y = (rm.at(sb) + pos) * aKVH;
    float cs[R1], sn[R1];
    #pragma unroll
    for (int i = 0; i < R1; ++i) {
        const int j = lane + 32 * i;
        int rp = pos;
#ifdef SLIPSTREAM_VISION
        if ((unsigned)sb < visual_slots && visual_layouts[sb].count) rp = visual_index(sb, pos, j, false);
#endif
        const float f = (float)rp * invf[j]; cs[i] = cosf(f); sn[i] = sinf(f);
    }
    #pragma unroll 1
    for (int vid = warp; vid < aVEC; vid += blockDim.x / 32) {
        if (vid == aVEC - 1) {                               // the block keys' raw values
            float *const raw = IKraw + ((size_t)sb * aRAW + pos % aRAW) * aID + lane;
            #pragma unroll
            for (int i = 0; i < 4; ++i) raw[32 * i] = p[aIDX + aIH * aID + lane + 32 * i];
            continue;
        }
        const int kq = vid - aQH, kv = kq - aKVH, ih = kv - aKVH; const bool isq = kq < 0, isk = !isq && kv < 0, isv = !isq && !isk && ih < 0, isi = !isq && !isk && !isv;
        const float *const src = p + lane + (isq ? vid * 2 * aHD : isk ? aQH * 2 * aHD + kq * aHD : isv ? aQH * 2 * aHD + aKVH * aHD + kv * aHD : aIDX + ih * aID); float x[N8];
        #pragma unroll
        for (int i = 0; i < N8; ++i) x[i] = i < 4 || !isi ? src[32 * i] : 0.0f;
        if (!isv) {
            const float *const w = (isq ? q_norm : isk ? k_norm : iq_norm) + lane; float s[N8];
            #pragma unroll
            for (int i = 0; i < N8; ++i) s[i] = __fmul_rn(x[i], x[i]);   // k4_attn_prep rounds the square too
            #pragma unroll
            for (int d = N8 / 2; d > 0; d >>= 1)
                #pragma unroll
                for (int i = 0; i < d; ++i) s[i] += s[i + d];
            #pragma unroll
            for (int d = 16; d > 0; d >>= 1) s[0] += __shfl_xor_sync(0xffffffffu, s[0], d);
            const int n = isi ? aID : aHD; const float inv = 1.0f / sqrtf(s[0] / n + eps);
            #pragma unroll
            for (int i = 0; i < N8; ++i) s[i] = i < 4 || !isi ? x[i] * inv * w[32 * i] : 0.0f;
            #pragma unroll
            for (int i = 0; i < N8; ++i) x[i] = i < R1 ? s[i] * cs[i % R1] - s[(i + R1) % N8] * sn[i % R1] : i < 2 * R1 ? s[i] * cs[i % R1] + s[i >= R1 ? i - R1 : 0] * sn[i % R1] : s[i];
        }
        if (isq || isi) {
            float *const dst = isq ? qn + ((size_t)b * aQH + vid) * aHD + lane : iqb + ((size_t)b * aIH + ih) * aID + lane;
            #pragma unroll
            for (int i = 0; i < N8; ++i) if (i < 4 || isq) dst[32 * i] = x[i];
            continue;
        }
        const int h = isk ? kq : kv, step = isk ? 1 : aRATIO; Kty *const to = isk ? Kc + (y + h) * aHD + lane : v_at(Vc, rm.at(sb) + pos, h) + lane * aRATIO; float *const sc = (isk ? Ks : Vs) + (y + h) * aQN;
        #pragma unroll
        for (int q = 0; q < aQN; ++q) {                      // kv_put
            float m = fmaxf(fabsf(x[2 * q]), fabsf(x[2 * q + 1]));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
            #pragma unroll
            for (int i = 2 * q; i < 2 * q + 2; ++i) to[32 * i * step] = (Kty)__float2int_rn(m > 0 ? x[i] * (127.0f / m) : 0.0f);
            if (lane == 0) sc[q] = m / 127.0f;
        }
    }
}
// The attention, in blocks of keys. The first form walked the cache one key at a time in every thread - a
// load and a multiply-add a key, each load waited for - so a step grew by 2.2 us a position: 4.35 ms at position 15,
// 6.46 ms at position 940, on ten attention layers. Nothing in the sum is sequential. Here a block takes aCK keys of
// one key head and all eight query heads that read it: scores (a warp four keys, a lane eight values of each), a
// softmax inside the block around the block's own maximum, and the block's share of the value sum. k4_attn_comb then
// rescales the blocks to the common maximum and adds them. The grid covers the whole context and a block past the
// position returns at once, so the graph is the same at every position.
// W: [column][key head][block][query head of it][aHD]; MS: the same down to the query head, {maximum, sum}.
// Past the budget only the chosen blocks of keys are read, through their list (k4_ichoose): aBUDGET keys and the
// few behind the last finished block, so the work stops growing with the position.
constexpr int aCK = 128, aHK = aQH / aKVH, aCAP = aBUDGET / aRATIO;
__host__ __device__ constexpr int anck(int ctx) { return ctx / aCK < aBUDGET / aCK + 1 ? ctx / aCK : aBUDGET / aCK + 1; }   // blocks of keys a column's attention has
// The selection, in two kernels, run only by launches that may pass the budget (Engine4::beyond). The first form gave a
// thread one block of keys at a time, a load and a multiply-add a value, and ranked every score against every other;
// it also did the scores where nothing was to be chosen: 884 us a step at position 1,900, against 144 for the softmax.
// q4_iselect.cuh has them for every launch width.
constexpr int aMOST = 256 * 256;                             // blocks of aRATIO tokens at all (a thread marks at most 256)
static_assert(aBUDGET % aCK == 0, "the budget in whole blocks of the attention's");
// The attention on the tensor cores, keys and values in eight bits with a scale for each 64. The stage waits for what it reads
// (2,048 keys and values of 256 a column and key head), so a byte a value is half the wait and half the memory. The sums are
// integers, the same in whatever order: a query is taken to sixteen bits and a weight to sixteen, each as two bytes, and the
// two sums put together, at most 2^30. A chunk is 128 keys: eight warps, each 16 keys by the 8 heads that share them (the
// scores) and 32 values of the output by the 128 keys (the sum). Steps, drafts and prompts all run this kernel, so they
// agree bit for bit; a block goes through PER chunks with its queries read once.
// Which of a key's values and which keys a lane holds is free as long as both factors agree: lane t of a group has the
// values 64 i + 16 t .. + 15, so a load is 64 bytes in a row of a key, and 32 keys in a row.
static_assert(aHD == 256 && aHK == 8 && aCK == 128 && aRATIO == 4 && sizeof(Kty) == 1, "the fragments of k4_attn_mm");
__device__ __forceinline__ void mma_f16(float *d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_s8s8(int *d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_s8u8(int *d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.u8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t h2(float a, float b) { const __half2 v = __floats2half2_rn(a, b); return *(const uint32_t *)&v; }
__device__ __forceinline__ uint32_t lo2(uint32_t a, uint32_t b) { return (a & 0xFFFFu) | b << 16; }
__device__ __forceinline__ uint32_t hi2(uint32_t a, uint32_t b) { return a >> 16 | (b & 0xFFFF0000u); }
// The partial sums of a head go together in groups of aGP chunks, in order: a running maximum, and what was there and what comes scaled to it.
// A wide launch's block goes through a group and writes its one sum; a block of one chunk (a step, a draft) writes the chunk's, and
// k4_attn_comb makes the group's with the same operations. The groups then meet at their common maximum.
constexpr int aGP = 5;
__device__ __forceinline__ void att_fold(float &m, float mc, float &fa, float &fb) { const float x = fmaxf(m, mc); fa = m == -INFINITY ? 0.0f : expf(m - x); fb = mc == -INFINITY ? 0.0f : expf(mc - x); m = x; }
__device__ __forceinline__ float att_add(float acc, float fa, float v, float fb) { return fmaf(v, fb, __fmul_rn(acc, fa)); }
template <int SB>
__global__ void __launch_bounds__(256 * SB) k4_attn_mm(const float *qn, const Kty *Kc, const Kty *Vc, const float *Ks, const float *Vs, const int *list, float *W, float *MS,
                                                  const int *posd, const Room rm, int ctx, const Col *cc, int per) { PDL_WAIT();
    __shared__ __align__(16) unsigned short sws[SB][aQN][aHK][aCK]; __shared__ float reds[SB][8][aHK], redv[SB][8][aQN], sums[SB][8][aHK], qss[SB][aHK], gfs[SB][aHK][4]; __shared__ float4 acs[SB][aHK][aHD / 4];   // acs: the group's sums so far; gfs: its maximum, its sum, the chunk's two factors. In shared memory: the kernel may not pass 128 registers
    const int sub = threadIdx.x >> 8; auto &sw = sws[sub]; auto &red = reds[sub]; auto &rv = redv[sub]; auto &su = sums[sub]; float *const qs = qss[sub];
    const int nck = anck(ctx), ng = (nck + per - 1) / per, b = blockIdx.x / (aKVH * ng) * SB + sub, kv = blockIdx.x / ng % aKVH, c0 = blockIdx.x % ng * per;
    if (cc && cc[b].slot < 0) return;
    const int pos = cc ? cc[b].pos : posd[b], sb = cc ? cc[b].slot : b, n = pos + 1, done = n / aRATIO, lane = threadIdx.x & 31, w = (threadIdx.x >> 5) & 7, g = lane >> 2, t = lane & 3;
    const bool all = done <= aCAP;
    const int nc = all ? (n + aCK - 1) / aCK : aBUDGET / aCK + (done * aRATIO < n), c1 = min(c0 + per, nc);
    if (c0 >= c1) return;
    const bool grp = per > 1; auto &ac = acs[sub]; auto &gf = gfs[sub];
    const size_t at = rm.at(sb);
    const int *ls = list + (size_t)b * aCAP;
    uint32_t qh[16], ql[16];                                 // head g, values 64 i + 16 t .. + 15: 256 qh + ql, both signed
    {
        const float4 *qp = (const float4 *)(qn + ((size_t)b * aQH + kv * aHK + g) * aHD + 16 * t);
        float4 f[16]; float m = 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) f[i] = qp[(i >> 2) * 16 + (i & 3)];
        #pragma unroll
        for (int i = 0; i < 16; ++i) m = fmaxf(m, fmaxf(fmaxf(fabsf(f[i].x), fabsf(f[i].y)), fmaxf(fabsf(f[i].z), fabsf(f[i].w))));
        m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 1)); m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, 2));
        const float up = m > 0 ? 32512.0f / m : 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t x[4] = {rint_bits(f[i].x * up), rint_bits(f[i].y * up), rint_bits(f[i].z * up), rint_bits(f[i].w * up)};
            ql[i] = qh[i] = 0;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { ql[i] |= (x[j] & 255u) << 8 * j; qh[i] |= ((x[j] + 128u) >> 8 & 255u) << 8 * j; }
        }
        if (w == 0 && t == 0) qs[g] = m / 32512.0f / sqrtf((float)aHD);
    }
    __syncthreads();
    const float qs0 = qs[2 * t], qs1 = qs[2 * t + 1];        // the scores' scales of heads 2 t, 2 t + 1
    const Kty *const Kb = Kc + (at * aKVH + kv) * aHD, *const Vb = Vc + (at / aRATIO * aKVH + kv) * aHD * aRATIO; const float *const Ksb = Ks + (at * aKVH + kv) * aQN, *const Vsb = Vs + (at * aKVH + kv) * aQN;
    const auto chunk = [&](auto usual, int c) {              // usual: 128 keys from the list, none of them missing
        constexpr bool U = decltype(usual)::value;
        const bool all = !U && done <= aCAP, tail = !U && !all && c == aBUDGET / aCK;   // tail: the keys behind the last finished block
        const int *const lc = ls + c * (aCK / aRATIO);
        auto key = [&](int j) { return U ? lc[j / aRATIO] * aRATIO + j % aRATIO : all ? c * aCK + j : tail ? min(done * aRATIO + j, ctx - 1) : ls[(c * aCK + j) / aRATIO] * aRATIO + j % aRATIO; };
        auto on = [&](int j) { return U ? true : all ? c * aCK + j < n : !tail || done * aRATIO + j < n; };
        const int ya = key(16 * w + g) * aKVH, yb = key(16 * w + g + 8) * aKVH;
        float ka[aQN], kb[aQN], va[aQN], vb[aQN], d[4] = {0, 0, 0, 0};
        const auto four = [](const float *p, float *v) { const float4 x = *(const float4 *)p; v[0] = x.x; v[1] = x.y; v[2] = x.z; v[3] = x.w; };
        four(Ksb + (size_t)ya * aQN, ka); four(Ksb + (size_t)yb * aQN, kb); four(Vsb + (size_t)ya * aQN, va); four(Vsb + (size_t)yb * aQN, vb);
        {
            const uint4 *pa = (const uint4 *)(Kb + 16 * t + (size_t)ya * aHD), *pb = (const uint4 *)(Kb + 16 * t + (size_t)yb * aHD);
            uint4 a[4], e[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) { a[i] = pa[i * 4]; e[i] = pb[i * 4]; }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {                    // 64 values, one scale a key
                int dh[4] = {0, 0, 0, 0}, dl[4] = {0, 0, 0, 0};
                mma_s8s8(dh, a[i].x, e[i].x, a[i].y, e[i].y, qh[4 * i], qh[4 * i + 1]); mma_s8s8(dl, a[i].x, e[i].x, a[i].y, e[i].y, ql[4 * i], ql[4 * i + 1]);
                mma_s8s8(dh, a[i].z, e[i].z, a[i].w, e[i].w, qh[4 * i + 2], qh[4 * i + 3]); mma_s8s8(dl, a[i].z, e[i].z, a[i].w, e[i].w, ql[4 * i + 2], ql[4 * i + 3]);
                #pragma unroll
                for (int j = 0; j < 4; ++j) d[j] = __fadd_rn(d[j], __fmul_rn((float)(dh[j] * 256 + dl[j]), j < 2 ? ka[i] : kb[i]));
            }
        }
        const bool oa = on(16 * w + g), ob = on(16 * w + g + 8);
        const float s[4] = {oa ? d[0] * qs0 : -INFINITY, oa ? d[1] * qs1 : -INFINITY, ob ? d[2] * qs0 : -INFINITY, ob ? d[3] * qs1 : -INFINITY};   // keys g, g + 8 of heads 2 t, 2 t + 1
        float m0 = fmaxf(s[0], s[2]), m1 = fmaxf(s[1], s[3]), mv[aQN];
        #pragma unroll
        for (int i = 0; i < aQN; ++i) mv[i] = fmaxf(oa ? va[i] : 0.0f, ob ? vb[i] : 0.0f);
        #pragma unroll
        for (int o = 4; o < 32; o <<= 1) { m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o));
            #pragma unroll
            for (int i = 0; i < aQN; ++i) mv[i] = fmaxf(mv[i], __shfl_xor_sync(0xffffffffu, mv[i], o)); }
        if (g == 0) { red[w][2 * t] = m0; red[w][2 * t + 1] = m1; if (t == 0) for (int i = 0; i < aQN; ++i) rv[w][i] = mv[i]; }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) { m0 = fmaxf(m0, red[i][2 * t]); m1 = fmaxf(m1, red[i][2 * t + 1]);
            #pragma unroll
            for (int j = 0; j < aQN; ++j) mv[j] = fmaxf(mv[j], rv[i][j]); }
        const float p[4] = {oa ? expf(s[0] - m0) : 0.0f, oa ? expf(s[1] - m1) : 0.0f, ob ? expf(s[2] - m0) : 0.0f, ob ? expf(s[3] - m1) : 0.0f};
        // a weight with its key's scale in it, against the chunk's largest scale
        const auto tw = [](int h, int j) { return (j + 8 * h) & (aCK - 1); };   // a head's row is turned: the lanes of a warp ask different banks
        const auto wq = [&](float x, float u) { return (unsigned short)rint_bits(x * u); };
        #pragma unroll
        for (int i = 0; i < aQN; ++i) {
            const float up = mv[i] > 0 ? 65535.0f / mv[i] : 0.0f, ua = va[i] * up, ub = vb[i] * up;
            sw[i][2 * t][tw(2 * t, 16 * w + g)] = wq(p[0], ua); sw[i][2 * t + 1][tw(2 * t + 1, 16 * w + g)] = wq(p[1], ua);
            sw[i][2 * t][tw(2 * t, 16 * w + g + 8)] = wq(p[2], ub); sw[i][2 * t + 1][tw(2 * t + 1, 16 * w + g + 8)] = wq(p[3], ub);
        }
        float u0 = p[0] + p[2], u1 = p[1] + p[3];
        #pragma unroll
        for (int o = 4; o < 32; o <<= 1) { u0 += __shfl_xor_sync(0xffffffffu, u0, o); u1 += __shfl_xor_sync(0xffffffffu, u1, o); }
        if (g == 0) { su[w][2 * t] = u0; su[w][2 * t + 1] = u1; }
        if (grp && w == 0 && g == 0)
            #pragma unroll
            for (int i = 0; i < 2; ++i) { float *const f = gf[2 * t + i]; float a, b, m = c == c0 ? -INFINITY : f[0]; att_fold(m, i ? m1 : m0, a, b); f[0] = m; f[2] = a; f[3] = b; }
        __syncthreads();
        const bool last = c + 1 == c1; const int ci = grp ? c0 / per : c;   // where a block's sums go
        if (w == 0 && g == 0) {
            float *ms = MS + ((((size_t)b * aKVH + kv) * nck + ci) * aHK + 2 * t) * 2; float x0 = 0, x1 = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) { x0 += su[i][2 * t]; x1 += su[i][2 * t + 1]; }
            if (grp) {
                float *const f = gf[2 * t], *const h = gf[2 * t + 1]; x0 = att_add(c == c0 ? 0.0f : f[1], f[2], x0, f[3]); x1 = att_add(c == c0 ? 0.0f : h[1], h[2], x1, h[3]);
                f[1] = x0; h[1] = x1; if (last) { ms[0] = f[0]; ms[1] = x0; ms[2] = h[0]; ms[3] = x1; }
            } else { ms[0] = m0; ms[1] = x0; ms[2] = m1; ms[3] = x1; }
        }
        int o0[2][4] = {}, o1[2][4] = {};                    // values v0 + 0, 1 and v0 + 2, 3 (rows g, g + 8) of heads 2 t, 2 t + 1, by the weights' high and low byte
        const int v0 = 32 * w + 4 * g;
        #pragma unroll 2
        for (int i = 0; i < 4; ++i) {                        // eight keys: two blocks of four in a row
            const uint4 pw = *(const uint4 *)&sw[w >> 1][g][tw(g, 32 * t + 8 * i)];   // head g's weights of them
            uint4 r[2];                                      // [.][value v0 + .]: the bytes of four keys
            #pragma unroll
            for (int h = 0; h < 2; ++h) r[h] = *(const uint4 *)(Vb + v0 * aRATIO + (size_t)(U ? lc[8 * t + 2 * i + h] : min(key(32 * t + 8 * i + 4 * h), ctx - aRATIO) / aRATIO) * (aKVH * aHD * aRATIO));
            const uint32_t b1[2] = {__byte_perm(pw.x, pw.y, 0x7531), __byte_perm(pw.z, pw.w, 0x7531)}, b0[2] = {__byte_perm(pw.x, pw.y, 0x6420), __byte_perm(pw.z, pw.w, 0x6420)};
            mma_s8u8(o0[0], r[0].x, r[0].y, r[1].x, r[1].y, b1[0], b1[1]); mma_s8u8(o0[1], r[0].x, r[0].y, r[1].x, r[1].y, b0[0], b0[1]);
            mma_s8u8(o1[0], r[0].z, r[0].w, r[1].z, r[1].w, b1[0], b1[1]); mma_s8u8(o1[1], r[0].z, r[0].w, r[1].z, r[1].w, b0[0], b0[1]);
        }
        const float dn = mv[w >> 1] / 65535.0f; const auto val = [&](const int (*o)[4], int i) { return (float)(o[0][i] * 256 + o[1][i]) * dn; };
        float4 a0 = make_float4(val(o0, 0), val(o0, 2), val(o1, 0), val(o1, 2)), a1 = make_float4(val(o0, 1), val(o0, 3), val(o1, 1), val(o1, 3));
        if (grp) {
            const float4 z = make_float4(0, 0, 0, 0), q0 = c == c0 ? z : ac[2 * t][v0 / 4], q1 = c == c0 ? z : ac[2 * t + 1][v0 / 4];
            const auto add = [](float4 q, float fa, float4 v, float fb) { return make_float4(att_add(q.x, fa, v.x, fb), att_add(q.y, fa, v.y, fb), att_add(q.z, fa, v.z, fb), att_add(q.w, fa, v.w, fb)); };
            a0 = add(q0, gf[2 * t][2], a0, gf[2 * t][3]); a1 = add(q1, gf[2 * t + 1][2], a1, gf[2 * t + 1][3]);
            if (!last) { ac[2 * t][v0 / 4] = a0; ac[2 * t + 1][v0 / 4] = a1; return; }
        }
        float *wp = W + ((((size_t)b * aKVH + kv) * nck + ci) * aHK + 2 * t) * aHD + v0;
        *(float4 *)wp = a0; *(float4 *)(wp + aHD) = a1;
    };
    #pragma unroll 1
    for (int c = c0; c < c1; ++c) if (!all && c < aBUDGET / aCK) chunk(std::true_type(), c); else chunk(std::false_type(), c);
}
// The blocks of one query head, brought to the common maximum and added. A block that held no key has weight zero,
// and what it left in W is an older finite sum, so the product is an exact zero and the loop needs no branch.
__global__ void k4_attn_comb(const float *W, const float *MS, const float *proj, int stride, float *out, const int *posd, int ctx, const Col *cc, int per) { PDL_WAIT();
    extern __shared__ float wsh[];                           // [anck(ctx)] weights, 8 for the reductions, [anck(ctx)][2] the factors inside a group
    const int b = blockIdx.x / aQH, hq = blockIdx.x % aQH; if (cc && cc[b].slot < 0) return;
    const int kv = hq / aHK, h = hq % aHK, pos = cc ? cc[b].pos : posd[b], nck = anck(ctx), done = (pos + 1) / aRATIO, nc = done <= aCAP ? (pos + aCK) / aCK : aBUDGET / aCK + (done * aRATIO < pos + 1), d = threadIdx.x, lane = d & 31;
    float *red = wsh + nck, *fac = red + 8; const int ng = (nc + aGP - 1) / aGP;   // groups of chunks
    const float *ms = MS + ((((size_t)b * aKVH + kv) * nck) * aHK + h) * 2;
    const float *wv = W + ((((size_t)b * aKVH + kv) * nck) * aHK + h) * aHD + d;
    float gm = -INFINITY, gs = 0;                            // thread d < ng: group d's maximum and sum
    if (d < ng) {
        if (per > 1) { gm = ms[(size_t)d * aHK * 2]; gs = ms[(size_t)d * aHK * 2 + 1]; }
        else for (int c = d * aGP; c < min((d + 1) * aGP, nc); ++c) { float fa, fb; att_fold(gm, ms[(size_t)c * aHK * 2], fa, fb); gs = att_add(gs, fa, ms[(size_t)c * aHK * 2 + 1], fb); fac[2 * c] = fa; fac[2 * c + 1] = fb; }
    }
    float mx = gm;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[d >> 5] = mx;
    __syncthreads();
    mx = red[0];
    #pragma unroll
    for (int i = 1; i < aHD / 32; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float part = 0;
    if (d < ng) { const float wgt = gm == -INFINITY ? 0.0f : expf(gm - mx); wsh[d] = wgt; part = __fmul_rn(wgt, gs); }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
    if (lane == 0) red[d >> 5] = part;
    __syncthreads();
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < aHD / 32; ++i) sum += red[i];
    float acc = 0;
    if (per > 1) for (int e = 0; e < ng; ++e) acc = fmaf(wsh[e], wv[(size_t)e * aHK * aHD], acc);
    else for (int e = 0; e < ng; ++e) {
        float x = 0;
        #pragma unroll
        for (int i = 0; i < aGP; ++i) { const int c = e * aGP + i; if (c < nc) x = att_add(x, fac[2 * c], wv[(size_t)c * aHK * aHD], fac[2 * c + 1]); }
        acc = fmaf(wsh[e], x, acc);
    }
    out[(size_t)b * aOUT + hq * aHD + d] = acc / sum * sigm(proj[(size_t)b * stride + hq * 2 * aHD + aHD + d]);
}
// Router logits, and the attention's select, on the tensor cores with 16-bit operands.
#include "q4_rlog.cuh"
#include "q4_gdn16.cuh"
#include "q4_slice.cuh"
#include "q4_iselect.cuh"
// Softmax over the experts, the best mTOPK renormalized, as job tables for the two expert products; and the gate of
// the shared expert. 256 threads.
__global__ void k4_router(const float *rl, XJob *j1, XJob *j2, float *wsel, float *sgw, int *sel, int *loc, int *njobs, unsigned *gmask = nullptr) { PDL_WAIT();
    // The choice was 17.7 us a layer in the step - the dearest single kernel of it - for 256 numbers: every thread
    // ranked its logit with 256 scalar reads, and then thread 0 wrote the eight jobs, their weights and their slots
    // alone, some three hundred stores one after another. The same comparisons four at a load, and a thread a job.
    __shared__ __align__(16) float lg[mE]; __shared__ float red[256], ws[mTOPK];
    __shared__ int se[mTOPK];
    const int b = blockIdx.x;
    float mx = -INFINITY;
    for (int e = threadIdx.x; e < mE; e += 256) { const float v = rl[(size_t)b * (mE + 1) + e]; lg[e] = v == v ? v : -INFINITY; mx = fmaxf(mx, lg[e]); }   // not-a-number never wins: the index addresses memory
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));   // a maximum has no order: one barrier, not ten
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = red[0];
    #pragma unroll
    for (int w = 1; w < 8; ++w) mx = fmaxf(mx, red[w]);
    for (int e = threadIdx.x; e < mE; e += 256) {
        const float me = lg[e];
        int rank = 0;
        #pragma unroll 8
        for (int o = 0; o < mE; o += 4) {
            const float4 v = *(const float4 *)(lg + o);
            rank += (v.x > me || (v.x == me && o < e)) + (v.y > me || (v.y == me && o + 1 < e)) + (v.z > me || (v.z == me && o + 2 < e)) + (v.w > me || (v.w == me && o + 3 < e));
        }
        if (rank < mTOPK) { se[rank] = e; ws[rank] = expf(me - mx); }
    }
    __syncthreads();
    const int r = threadIdx.x;
    if (gmask && r < mTOPK) atomicOr(gmask + se[r], 1u << b);   // Q4_XMASK: the column masks k_mmx reads its jobs from
    if (r < mTOPK) {
        float sum = 0;
        for (int q = 0; q < mTOPK; ++q) sum += ws[q];
        const int job = b * mTOPK + r, ex = se[r];
        uint4 *a = (uint4 *)(j1 + job), *c = (uint4 *)(j2 + job);
        a[0] = make_uint4(ex, b, 0xffffffffu, 0xffffffffu); c[0] = make_uint4(ex, job * 8, 0xffffffffu, 0xffffffffu);
        a[1] = c[1] = make_uint4(0xffffffffu, 0xffffffffu, 0xffffffffu, 0xffffffffu);
        a[2] = c[2] = make_uint4(0xffffffffu, 0, 0, 0);
        a[3] = c[3] = make_uint4(0, 0, 0, 0);
        wsel[job] = ws[r] / sum; sel[job] = ex; loc[job] = job * 8;
    } else if (r == mTOPK) sgw[b] = sigm(rl[(size_t)b * (mE + 1) + mE]);
    else if (r == mTOPK + 1 && b == 0) *njobs = gridDim.x * mTOPK;
}
// Q4_SELDUMP (analysis only): a record of a launch's router logits, [kind, layer, B, 0] then B rows of mE + 1, appended where
// the counter says. kind 0: layer l's router on its attention input (a guess before attention), 1: its own logits, 2: layer
// l + 1's router on layer l's expert input (a guess a layer early).
__global__ void k4_seldump(const float *rl, int B, int kind, int layer, float *buf, unsigned long long *ctr, unsigned long long cap) {
    __shared__ unsigned long long at;
    const unsigned long long n = 4ull + (unsigned long long)B * (mE + 1);
    if (threadIdx.x == 0) at = atomicAdd(ctr, n);
    __syncthreads();
    if (at + n > cap) return;
    float *o = buf + at;
    if (threadIdx.x == 0) { o[0] = kind; o[1] = layer; o[2] = B; o[3] = 0; }
    for (unsigned long long i = threadIdx.x; i < (unsigned long long)B * (mE + 1); i += blockDim.x) o[4 + i] = rl[i];
}
// k4_router for a wide launch whose jobs the grouping makes: a warp a column, eight logits a lane, and the best of what is left taken mTOPK times,
// the lower index where two are equal. k4_router has 256 threads compare their own with all the others. <<<(B + 7) / 8, 256>>>
__global__ void k4_routerw(const float *rl, float *wsel, float *sgw, int *sel, int B) { PDL_WAIT();
    static_assert(mE == 256, "eight logits a lane"); const int b = blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (b >= B) return;
    const float *const p = rl + (size_t)b * (mE + 1); float v[8], val[mTOPK]; int idx[mTOPK]; unsigned left = 0xff;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { const float x = p[lane + 32 * i]; v[i] = x == x ? x : -INFINITY; }   // not-a-number never wins
    #pragma unroll
    for (int k = 0; k < mTOPK; ++k) {
        float m = -INFINITY; int e = 1 << 20;
        #pragma unroll
        for (int i = 0; i < 8; ++i) if (left >> i & 1) m = fmaxf(m, v[i]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        #pragma unroll
        for (int i = 7; i >= 0; --i) if ((left >> i & 1) && v[i] == m) e = lane + 32 * i;
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) e = min(e, __shfl_xor_sync(0xffffffffu, e, o));
        val[k] = m; idx[k] = e; if ((e & 31) == lane) left &= ~(1u << (e >> 5));
    }
    float sum = 0; const float mx = val[0];
    #pragma unroll
    for (int k = 0; k < mTOPK; ++k) { val[k] = expf(val[k] - mx); sum += val[k]; }
    if (lane < mTOPK) {
        float w = 0; int x = 0;
        #pragma unroll
        for (int k = 0; k < mTOPK; ++k) if (k == lane) { w = val[k]; x = idx[k]; }
        wsel[b * mTOPK + lane] = w / sum; sel[b * mTOPK + lane] = x;
    } else if (lane == mTOPK) sgw[b] = sigm(p[mE]);
}
// Many streams: the choices grouped per expert. One block, a thread per expert: it collects the choices that named
// it (lst: [mE][streams]) and makes a job of every eight. j1 reads x of the streams, j2 the activations of the job's
// own slots; loc[choice] = job * 8 + slot is where k4_moe_fin finds that choice's output.
// The grouping of a wide launch: a bit a column for every expert (a column chooses an expert once), so an expert's columns
// are counted and listed from a few words and a choice finds its place by counting the bits below its own. k4_group has
// every expert look at every choice: 15 us a layer at 128 columns. The same tables.
constexpr int GWC = 512;
__global__ void k4_groupw(const int *sel, int nstreams, XJob *j1, XJob *j2, int *loc, int *njobs) { PDL_WAIT();
    __shared__ unsigned m[mE][GWC / 32]; __shared__ int base[mE], wtot[8];
    const int e = threadIdx.x, lane = e & 31, w = e >> 5, nw = (nstreams + 31) / 32, nsel = nstreams * mTOPK;
    for (int i = 0; i < nw; ++i) m[e][i] = 0;
    __syncthreads();
    for (int i = e; i < nsel; i += mE) { const int x = sel[i], c = i / mTOPK; if (x >= 0 && x < mE) atomicOr(&m[x][c >> 5], 1u << (c & 31)); }
    __syncthreads();
    int n = 0; for (int i = 0; i < nw; ++i) n += __popc(m[e][i]);
    const int c = (n + 7) / 8;
    int inc = c;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int u = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += u; }
    if (lane == 31) wtot[w] = inc;
    __syncthreads();
    int b = inc - c; for (int o = 0; o < w; ++o) b += wtot[o];
    base[e] = b;
    if (e == mE - 1) *njobs = b + c;
    __syncthreads();
    int i = 0; unsigned left = m[e][0];
    for (int k = 0; k < c; ++k) {
        XJob a = {e, {-1, -1, -1, -1, -1, -1, -1, -1}, {}}, z = a;
        for (int g = 0; g < 8 && k * 8 + g < n; ++g) {
            while (!left) left = m[e][++i];
            a.stream[g] = i * 32 + __ffs(left) - 1; z.stream[g] = (b + k) * 8 + g; left &= left - 1;
        }
        j1[b + k] = a; j2[b + k] = z;
    }
    for (int q = e; q < nsel; q += mE) {
        const int x = sel[q], col = q / mTOPK; if (x < 0 || x >= mE) continue;
        int at = __popc(m[x][col >> 5] & ((1u << (col & 31)) - 1u)); for (int y = 0; y < (col >> 5); ++y) at += __popc(m[x][y]);
        loc[q] = base[x] * 8 + at;
    }
}
#include "q4_wide.cuh"
#include "q4_dense.cuh"
#include "q4_exp.cuh"
__global__ void k4_group(const int *sel, int nsel, int *lst, int nstreams, XJob *j1, XJob *j2, int *loc, int *njobs) { PDL_WAIT();
    // The jobs before an expert's were a loop over the experts before it in shared memory - 255 reads in a row for
    // the last thread, 3.4 us a layer in a draft launch. A scan over the warps instead: the same integers.
    static_assert(mE == 256, "a block of 256 threads, eight warps");
    __shared__ int wtot[8];
    const int e = threadIdx.x, lane = e & 31, w = e >> 5; int *mine = lst + (size_t)e * nstreams, n = 0;
    // Through shared memory: 256 loads of 128 columns' choices one after another from the cache were 32 us a layer.
    constexpr int GS = 4096;
    __shared__ __align__(16) int gs[GS];
    const bool sh = nsel <= GS;
    if (sh) { for (int q = e; q < nsel; q += mE) gs[q] = sel[q]; __syncthreads(); }
    int i = 0;
    for (; i + 4 <= nsel; i += 4) {                          // four choices a load, every thread the same addresses
        const int4 v = sh ? *(const int4 *)(gs + i) : *(const int4 *)(sel + i);
        if (v.x == e) mine[n++] = i; if (v.y == e) mine[n++] = i + 1; if (v.z == e) mine[n++] = i + 2; if (v.w == e) mine[n++] = i + 3;
    }
    for (; i < nsel; ++i) if (sel[i] == e) mine[n++] = i;
    const int c = (n + 7) / 8;
    int inc = c;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int u = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += u; }
    if (lane == 31) wtot[w] = inc;
    __syncthreads();
    int base = inc - c;
    for (int o = 0; o < w; ++o) base += wtot[o];
    const int total = ((wtot[0] + wtot[1]) + (wtot[2] + wtot[3])) + ((wtot[4] + wtot[5]) + (wtot[6] + wtot[7]));
    for (int k = 0; k < (n + 7) / 8; ++k) {
        XJob a = {e, {-1, -1, -1, -1, -1, -1, -1, -1}, {}}, c = a;
        for (int g = 0; g < 8 && k * 8 + g < n; ++g) { const int ch = mine[k * 8 + g]; a.stream[g] = ch / mTOPK; c.stream[g] = (base + k) * 8 + g; loc[ch] = (base + k) * 8 + g; }
        j1[base + k] = a; j2[base + k] = c;
    }
    if (e == mE - 1) *njobs = total;
}
// gate/up rows (woven) -> silu(gate) * up, rotated and rounded for the down product. One block per vector, I / 4 threads.
template <int I>
__global__ void k4_act(const float *gu, int stride, const float *sign, signed char *x8, float *xt, const XJob *jobs, const int *njobs, int jlate = 0, unsigned *zap = nullptr) {
    __shared__ __align__(16) float xs[I];
    // Before the wait: the jobs (the router's, a parent of the kernel before) and the signs; the product's output
    // waits. The signs multiply here instead of in emit_q, the same products of the same two floats.
    if (jlate) PDL_WAIT();                                   // jlate: the jobs come from the product before (k_mmx gsel)
    if (zap && blockIdx.x == 0) for (int i = threadIdx.x; i < mE; i += blockDim.x) zap[i] = 0;   // Q4_XMASK: the gate and up product, complete now, has read them
    if (jobs && ((int)blockIdx.x / 8 >= *njobs || jobs[blockIdx.x / 8].stream[blockIdx.x % 8] < 0)) { if (!jlate) PDL_WAIT(); return; }   // with jobs: a block per (job, slot)
    const float4 g = *(const float4 *)(sign + threadIdx.x * 4);
    PDL_WAIT();
    const float2 *p = (const float2 *)(gu + (size_t)blockIdx.x * stride);
    float a[4];
    for (int e = 0; e < 4; ++e) { const float2 v = p[threadIdx.x * 4 + e]; a[e] = silu(v.x) * v.y; }
    xs[threadIdx.x * 4] = a[0] * g.x; xs[threadIdx.x * 4 + 1] = a[1] * g.y; xs[threadIdx.x * 4 + 2] = a[2] * g.z; xs[threadIdx.x * 4 + 3] = a[3] * g.w;
    __syncthreads();
    emit_q<I, 4>(xs, nullptr, x8 + (size_t)blockIdx.x * I, xt + (size_t)blockIdx.x * 2);
}
// k4_act of values that are activated already (k_mmj's ACT): the signs and the rounding alone.
template <int I>
__global__ void k4_acted(const float *av, int stride, const float *sign, signed char *x8, float *xt, const XJob *jobs, const int *njobs) {
    __shared__ __align__(16) float xs[I];
    if ((int)blockIdx.x / 8 >= *njobs || jobs[blockIdx.x / 8].stream[blockIdx.x % 8] < 0) { PDL_WAIT(); return; }
    const float4 g = *(const float4 *)(sign + threadIdx.x * 4);
    PDL_WAIT();
    const float4 a = *(const float4 *)(av + (size_t)blockIdx.x * stride + threadIdx.x * 4);
    xs[threadIdx.x * 4] = a.x * g.x; xs[threadIdx.x * 4 + 1] = a.y * g.y; xs[threadIdx.x * 4 + 2] = a.z * g.z; xs[threadIdx.x * 4 + 3] = a.w * g.w;
    __syncthreads();
    emit_q<I, 4>(xs, nullptr, x8 + (size_t)blockIdx.x * I, xt + (size_t)blockIdx.x * 2);
}
// The MLP's output: the chosen experts weighted, plus the gated shared expert; written back through the inject weights.
// G blocks a stream, as k4_write: the sum over the eight chosen experts is per j and reduces nothing across it, so
// a slice of nH is a block. The profile priced this stage at 367 us. G = 1 is the original launch.
template <int G>
__global__ void k4_moe_fin(const float *yd, const float *wsel, const int *loc, const float *ysh, const float *sgw, const float *inj, float *hs) { PDL_WAIT();
    const int b = blockIdx.x / G, j0 = (blockIdx.x % G) * (nH / G), j1 = j0 + nH / G;
    for (int j = j0 + threadIdx.x; j < j1; j += blockDim.x) {
        float acc = 0;
        for (int r = 0; r < mTOPK; ++r) acc += wsel[b * mTOPK + r] * hround(yd[(size_t)loc[b * mTOPK + r] * nH + j]);
        acc += sgw[b] * ysh[(size_t)b * nH + j];
        for (int s = 0; s < nHC; ++s) { float &h = hs[(size_t)b * K4 + s * nH + j]; h = hsr(h + inj[b * nHC + s] * acc); }
    }
}

// The element-wise write backs of a wide launch, four values a load: a block a column, 128 threads of sixteen values. The same sums.
template <bool YH, bool H = false>                                          // YH: yd holds 16-bit floats
__global__ void k4_moe_fin4(const float *yd, const float *wsel, const int *loc, const float *ysh, const float *sgw, const float *inj, float *hs) { PDL_WAIT();
    const int b = blockIdx.x; float w[mTOPK], in[nHC]; size_t y[mTOPK]; const float ws = sgw[b];
    #pragma unroll
    for (int r = 0; r < mTOPK; ++r) { w[r] = wsel[b * mTOPK + r]; y[r] = (size_t)loc[b * mTOPK + r] * (nH / 4); }
    #pragma unroll
    for (int s = 0; s < nHC; ++s) in[s] = inj[b * nHC + s];
    const float4 *sh = (const float4 *)(ysh + (size_t)b * nH); float4 *h = (float4 *)(hs + (size_t)b * K4);
    for (int j = threadIdx.x; j < nH / 4; j += blockDim.x) {
        float4 a = make_float4(0, 0, 0, 0), q[nHC];
        #pragma unroll
        for (int s = 0; s < nHC; ++s) q[s] = H ? hwide4(((const ushort4 *)hs)[(size_t)b * (K4 / 4) + s * (nH / 4) + j]) : h[s * (nH / 4) + j];
        #pragma unroll
        for (int r = 0; r < mTOPK; ++r) { const float4 d = YH ? hwide4(((const ushort4 *)yd)[y[r] + j]) : hround4(((const float4 *)yd)[y[r] + j]); a.x = fmaf(w[r], d.x, a.x); a.y = fmaf(w[r], d.y, a.y); a.z = fmaf(w[r], d.z, a.z); a.w = fmaf(w[r], d.w, a.w); }
        const float4 d = sh[j]; a.x = fmaf(ws, d.x, a.x); a.y = fmaf(ws, d.y, a.y); a.z = fmaf(ws, d.z, a.z); a.w = fmaf(ws, d.w, a.w);
        #pragma unroll
        for (int s = 0; s < nHC; ++s) { const float4 v = make_float4(fmaf(in[s], a.x, q[s].x), fmaf(in[s], a.y, q[s].y), fmaf(in[s], a.z, q[s].z), fmaf(in[s], a.w, q[s].w)); if (H) ((ushort4 *)hs)[(size_t)b * (K4 / 4) + s * (nH / 4) + j] = hnarrow4(v); else h[s * (nH / 4) + j] = hsr4(v); }
    }
}
__global__ void k4_write4(float *hs, const float *inj, const float *y, int ystride) { PDL_WAIT();
    const int b = blockIdx.x; float in[nHC];
    #pragma unroll
    for (int s = 0; s < nHC; ++s) in[s] = inj[b * nHC + s];
    const float4 *v = (const float4 *)(y + (size_t)b * ystride); float4 *h = (float4 *)(hs + (size_t)b * K4);
    for (int j = threadIdx.x; j < nH / 4; j += blockDim.x) {
        float4 q[nHC]; const float4 a = v[j];
        #pragma unroll
        for (int s = 0; s < nHC; ++s) q[s] = h[s * (nH / 4) + j];
        #pragma unroll
        for (int s = 0; s < nHC; ++s) h[s * (nH / 4) + j] = hsr4(make_float4(fmaf(in[s], a.x, q[s].x), fmaf(in[s], a.y, q[s].y), fmaf(in[s], a.z, q[s].z), fmaf(in[s], a.w, q[s].w)));
    }
}
#include "q4_gate.cuh"
#include "q4_few.cuh"
#include "q4_outround.cuh"
// Hashed n-gram embedding: 8 hashes of the last two tokens and 8 of the last three name 16 rows of the table (host
// memory); their concatenation is the input of the key/value product. hist: the two tokens before this one.
__global__ void k4_ple_rows(const int *tok, int *hist, const long long *mult, const long long *sizes, const long long *offs, const void *table, int f32tab,
                            const float *sign, signed char *x8, float *xt, const Col *cc) { PDL_WAIT();
    __shared__ __align__(16) float xs[nH];
    const int b = blockIdx.x, t0 = cc ? cc[b].tok : tok[b], p1 = cc ? cc[b].p1 : hist[2 * b], p2 = p1 == tEOS ? tEOS : cc ? cc[b].p2 : hist[2 * b + 1];   // a context stops at an end-of-sequence token
    for (int e = 0; e < 4; ++e) {
        const int i = threadIdx.x * 4 + e, head = i / pD;
        unsigned long long m = (unsigned long long)t0 * (unsigned long long)mult[0] ^ (unsigned long long)p1 * (unsigned long long)mult[1];
        if (head >= pHEADS) m ^= (unsigned long long)p2 * (unsigned long long)mult[2];
        long long r = (long long)m % sizes[head];
        if (r < 0) r += sizes[head];
        const size_t at = (size_t)(r + offs[head]) * pD + i % pD;
        xs[i] = f32tab ? ((const float *)table)[at] : bf16v(((const uint16_t *)table)[at]);
    }
    __syncthreads();
    if (threadIdx.x == 0 && !cc) { hist[2 * b + 1] = hist[2 * b]; hist[2 * b] = t0; }
    emit_q<nH, 4>(xs, sign, x8 + (size_t)b * nH, xt + (size_t)b * 2);
}
// The same input from rows the host looked up: mail holds, per stream, the 16 rows one after the other.
// gate (a server that queues the next step before it has the rows): wait until the host has written this step's
// rows and then its number at *gate; ctr counts the steps finished before this one. The rows are then read past the
// caches, being written while the graph already runs.
__global__ void k4_bump(int *c) { PDL_WAIT(); if (threadIdx.x == 0) *c += 1; }   // a gated launch counted, at its end
__global__ void k4_ple_mail(const void *mail, int f32tab, const float *sign, signed char *x8, float *xt, const int *gate = nullptr, const int *ctr = nullptr) { PDL_WAIT();
    __shared__ __align__(16) float xs[nH];
    const int b = blockIdx.x;
    if (gate) {
        if (threadIdx.x == 0) { const int want = *ctr + 1; while (*(const volatile int *)gate < want) __nanosleep(256); __threadfence_system(); }
        __syncthreads();
        for (int e = 0; e < 4; ++e) {
            const int i = threadIdx.x * 4 + e; const size_t at = (size_t)b * nH + i;
            xs[i] = f32tab ? __ldcv((const float *)mail + at) : bf16v(__ldcv((const unsigned short *)mail + at));
        }
    } else
    for (int e = 0; e < 4; ++e) {
        const int i = threadIdx.x * 4 + e; const size_t at = (size_t)b * nH + i;
        xs[i] = f32tab ? ((const float *)mail)[at] : bf16v(((const uint16_t *)mail)[at]);
    }
    __syncthreads();
    emit_q<nH, 4>(xs, sign, x8 + (size_t)b * nH, xt + (size_t)b * 2);
}
// key (per stream) against the normalized residual streams gates the value; plus a causal convolution with taps
// three tokens apart on the normalized gated value. Added to all four streams. K4 / EQ(K4) threads.
__global__ void k4_ple_fin(const float *ykv, float *hs, const float *nkey, const float *nquery, const float *nconv, const float *convw, float *ring, int P, const int *posd) { PDL_WAIT();
    __shared__ float wsum[32];
    constexpr int E = EQ(K4);
    const int b = blockIdx.x, i0 = threadIdx.x * E, pos = posd[b];
    float key[E], qv[E], ssk = 0, ssq = 0;
    for (int e = 0; e < E; ++e) { key[e] = ykv[(size_t)b * 5 * nH + i0 + e]; qv[e] = hs[(size_t)b * K4 + i0 + e]; ssk = fmaf(key[e], key[e], ssk); ssq = fmaf(qv[e], qv[e], ssq); }
    const float ik = 1.0f / sqrtf(quarter_sum(ssk, wsum) / nH + eps), iq = 1.0f / sqrtf(quarter_sum(ssq, wsum) / nH + eps);
    float dot = 0;
    for (int e = 0; e < E; ++e) dot = fmaf(key[e] * ik * nkey[i0 + e], qv[e] * iq * nquery[i0 + e], dot);
    float g = quarter_sum(dot, wsum) / sqrtf((float)nH);
    g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * (g > 0 ? 1.0f : g < 0 ? -1.0f : 0.0f);
    const float sg = sigm(g);
    float gv[E], ssg = 0;
    for (int e = 0; e < E; ++e) { gv[e] = sg * ykv[(size_t)b * 5 * nH + K4 + (i0 + e) % nH]; ssg = fmaf(gv[e], gv[e], ssg); }
    const float ig = 1.0f / sqrtf(quarter_sum(ssg, wsum) / nH + eps);
    for (int e = 0; e < E; ++e) {
        const int i = i0 + e;
        float *rg = ring + (size_t)b * P * K4 + i; const float *w = convw + (size_t)i * 4;   // [slot][position][K4]
        const float gvn = gv[e] * ig * nconv[i];
        const float acc = w[0] * rg[(size_t)((pos + 3 * P - 9) % P) * K4] + w[1] * rg[(size_t)((pos + 3 * P - 6) % P) * K4] + w[2] * rg[(size_t)((pos + 3 * P - 3) % P) * K4] + w[3] * gvn;
        rg[(size_t)(pos % P) * K4] = gvn;                    // P, not pRING: a longer ring (a draft's) is still read at P
        hs[(size_t)b * K4 + i] = hsr(qv[e] + (gv[e] + silu(acc)));
    }
}
// k4_ple_fin over four blocks a column, one a residual stream: every sum it takes is a quarter's (one stream's),
// so a block holds the quarter's eight warps and adds them in quarter_sum's order. One block of 1,024 threads read
// the column's 8,192 values a thread's eight at a time through one multiprocessor: 25.8 us hot, 33 us in the step,
// which waited for it. The same floats. Q4_PLE4=0: the one-block kernel.
__device__ __forceinline__ float sum8w(float v, float *wsum) {   // quarter_sum for a block of exactly one quarter
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    const int warp = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) wsum[warp] = v;
    __syncthreads();
    float s = 0;
    for (int i = 0; i < (int)(blockDim.x >> 5); ++i) s += wsum[i];
    __syncthreads();
    return s;
}
template <bool CHUNK>
__global__ void k4_ple_fin4(const float *ykv, float *hs, const float *nkey, const float *nquery, const float *nconv, const float *convw, float *ring, int P, const int *posd, float *pgv, float *pgn, bool h16 = false) { PDL_WAIT();
    __shared__ float wsum[32];
    constexpr int E = EQ(K4);
    const int b = blockIdx.x >> 2, i0 = ((blockIdx.x & 3) * blockDim.x + threadIdx.x) * E;
    float key[E], qv[E], ssk = 0, ssq = 0;
    for (int e = 0; e < E; ++e) { key[e] = ykv[(size_t)b * 5 * nH + i0 + e]; qv[e] = hsg(hs, (size_t)b * K4 + i0 + e, CHUNK && h16); ssk = fmaf(key[e], key[e], ssk); ssq = fmaf(qv[e], qv[e], ssq); }
    const float ik = 1.0f / sqrtf(sum8w(ssk, wsum) / nH + eps), iq = 1.0f / sqrtf(sum8w(ssq, wsum) / nH + eps);
    float dot = 0;
    for (int e = 0; e < E; ++e) dot = fmaf(key[e] * ik * nkey[i0 + e], qv[e] * iq * nquery[i0 + e], dot);
    float g = sum8w(dot, wsum) / sqrtf((float)nH);
    g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * (g > 0 ? 1.0f : g < 0 ? -1.0f : 0.0f);
    const float sg = sigm(g);
    float gv[E], ssg = 0;
    for (int e = 0; e < E; ++e) { gv[e] = sg * ykv[(size_t)b * 5 * nH + K4 + (i0 + e) % nH]; ssg = fmaf(gv[e], gv[e], ssg); }
    const float ig = 1.0f / sqrtf(sum8w(ssg, wsum) / nH + eps);
    if (CHUNK) { for (int e = 0; e < E; ++e) { const int i = i0 + e; pgv[(size_t)b * K4 + i] = gv[e]; pgn[(size_t)b * K4 + i] = gv[e] * ig * nconv[i]; } return; }
    const int pos = posd[b];
    for (int e = 0; e < E; ++e) {
        const int i = i0 + e;
        float *rg = ring + (size_t)b * P * K4 + i; const float *w = convw + (size_t)i * 4;
        const float gvn = gv[e] * ig * nconv[i];
        const float acc = w[0] * rg[(size_t)((pos + 3 * P - 9) % P) * K4] + w[1] * rg[(size_t)((pos + 3 * P - 6) % P) * K4] + w[2] * rg[(size_t)((pos + 3 * P - 3) % P) * K4] + w[3] * gvn;
        rg[(size_t)(pos % P) * K4] = gvn;
        hs[(size_t)b * K4 + i] = hsr(qv[e] + (gv[e] + silu(acc)));
    }
}
// k4_ple_fin for a chunk, in three launches: the gated value and its normalized form of every column (a), the
// convolution over the columns before and the ring (b), the ring (c).
__global__ void k4_ple_fin_a(const float *ykv, const float *hs, const float *nkey, const float *nquery, const float *nconv, float *pgv, float *pgn) { PDL_WAIT();
    __shared__ float wsum[32];
    constexpr int E = EQ(K4);
    const int b = blockIdx.x, i0 = threadIdx.x * E;
    float key[E], qv[E], ssk = 0, ssq = 0;
    for (int e = 0; e < E; ++e) { key[e] = ykv[(size_t)b * 5 * nH + i0 + e]; qv[e] = hs[(size_t)b * K4 + i0 + e]; ssk = fmaf(key[e], key[e], ssk); ssq = fmaf(qv[e], qv[e], ssq); }
    const float ik = 1.0f / sqrtf(quarter_sum(ssk, wsum) / nH + eps), iq = 1.0f / sqrtf(quarter_sum(ssq, wsum) / nH + eps);
    float dot = 0;
    for (int e = 0; e < E; ++e) dot = fmaf(key[e] * ik * nkey[i0 + e], qv[e] * iq * nquery[i0 + e], dot);
    float g = quarter_sum(dot, wsum) / sqrtf((float)nH);
    g = sqrtf(fmaxf(fabsf(g), 1e-6f)) * (g > 0 ? 1.0f : g < 0 ? -1.0f : 0.0f);
    const float sg = sigm(g);
    float gv[E], ssg = 0;
    for (int e = 0; e < E; ++e) { gv[e] = sg * ykv[(size_t)b * 5 * nH + K4 + (i0 + e) % nH]; ssg = fmaf(gv[e], gv[e], ssg); }
    const float ig = 1.0f / sqrtf(quarter_sum(ssg, wsum) / nH + eps);
    for (int e = 0; e < E; ++e) { const int i = i0 + e; pgv[(size_t)b * K4 + i] = gv[e]; pgn[(size_t)b * K4 + i] = gv[e] * ig * nconv[i]; }
}
__global__ void k4_ple_fin_b(const float *pgv, const float *pgn, float *hs, const float *convw, const float *ring, const Col *cc, int P, bool h16 = false) { PDL_WAIT();
    const int b = blockIdx.x; const Col c0 = cc[b]; if (c0.slot < 0) return;
    const int pos = c0.pos;
    for (int i = threadIdx.x; i < K4; i += blockDim.x) {
        const float *rg = ring + (size_t)c0.slot * P * K4 + i; const float *w = convw + (size_t)i * 4; const float *g = pgn + (size_t)b * K4 + i;
        const float gvn = g[0];
        const float x9 = c0.back >= 9 ? g[-9 * K4] : rg[(size_t)((pos + 3 * P - 9) % P) * K4], x6 = c0.back >= 6 ? g[-6 * K4] : rg[(size_t)((pos + 3 * P - 6) % P) * K4], x3 = c0.back >= 3 ? g[-3 * K4] : rg[(size_t)((pos + 3 * P - 3) % P) * K4];
        const float acc = w[0] * x9 + w[1] * x6 + w[2] * x3 + w[3] * gvn;
        hsp(hs, (size_t)b * K4 + i, hsr(hsg(hs, (size_t)b * K4 + i, h16) + (pgv[(size_t)b * K4 + i] + silu(acc))), h16);
    }
}
// The same rule as k4_gdn_ring and the same fault. With pRING slots exactly, a column writes the very slot it just
// read as its nine-back tap: right when the next chunk starts after the last column, wrong for a draft, where the
// next launch starts at the accepted position and the rejected columns have taken the taps it needs. This ring
// reaches back nine positions, so it needs nine slots more than the chunk has columns before every column can write
// its own. This - not the state and not the convolution ring - is what made a drafted run that accepted two guesses
// answer differently, twenty-six tokens later, which is how long a difference this small takes to reach an argmax.
__global__ void k4_ple_ring(const float *pgn, float *ring, const Col *cc, int P) { PDL_WAIT();
    const int b = blockIdx.x; const Col c0 = cc[b];
    if (c0.slot < 0 || c0.rem >= P) return;                  // the last P: the next launch may start before the end (chunk_hold)
    for (int i = threadIdx.x; i < K4; i += blockDim.x) ring[((size_t)c0.slot * P + c0.pos % P) * K4 + i] = pgn[(size_t)b * K4 + i];
}
__global__ void k4_argmax(const float *logits, int *pick) { PDL_WAIT();
    __shared__ Top red[32];
    const int b = blockIdx.x; const float *lg = logits + (size_t)b * nV;
    Top t = {-INFINITY, 0x7fffffff, -INFINITY};
    for (int n = threadIdx.x; n < nV; n += blockDim.x) { const Top one = {lg[n], n, -INFINITY}; top_merge(t, one); }
    for (int o = 16; o > 0; o >>= 1) { const Top u = {__shfl_xor_sync(0xffffffffu, t.v, o), __shfl_xor_sync(0xffffffffu, t.i, o), __shfl_xor_sync(0xffffffffu, t.s, o)}; top_merge(t, u); }
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = t;
    __syncthreads();
    if (threadIdx.x == 0) { for (int i = 1; i < (int)blockDim.x / 32; ++i) top_merge(t, red[i]); pick[b] = picked(t.i); }
}

// SAMPLING. The pick of a column is drawn by v2.cu's kernels (k_samp_*), which keep a stream's numbers 256 ints apart; here
// a column is a stream. This hands them what a column needs: its position, whether anybody wants its pick, and its
// slot's temperature, top_p, top_k and seed. The random number of a pick comes from the seed and the position alone, so a guess
// holds when it is the very token the draw gives, and the text is the same with and without the drafter.
// cc: a launch of columns (sg: only the last of segment 0); else a step, a column a slot.
static_assert(nV == V, "k_samp_* run over v2.cu's vocabulary");
__global__ void k4_samp_at(const Samp *want, const Col *cc, const Seg *sg, const int *posd, const int *hold, int *st, Samp *samp, int n) { PDL_WAIT();
    const int c = blockIdx.x * blockDim.x + threadIdx.x; if (c >= n) return;
    int slot = c, pos = 0; bool off = false;
    if (cc) { const Col q = cc[sg ? sg->col0 + sg->n - 1 : c]; slot = q.slot; pos = q.pos; off = slot < 0; } else { pos = posd[c]; off = hold[c] != 0; }
    int *sb = st + c * 256; sb[0] = pos; sb[1] = 0; sb[3] = off; samp[c] = off ? Samp{0.0f, 1.0f, 0, 0} : want[slot];
}

// ---------------------------------------------------------------- host
struct QT { unsigned char *T = nullptr; float *srow = nullptr, *sign = nullptr; int code = 0, N = 0, K = 0; };
struct Files {
    std::map<std::string, std::pair<unsigned long long, unsigned long long>> q, d;
    FILE *qf = nullptr, *df = nullptr; std::string qp, dp;
    std::vector<char> host; CardLoad big;                     // big: the tiles and the embedding, which nothing reads before big.finish()
    int rnd = 0;                                             // random weights of this tile code (timing only)
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    uint64_t next() { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; }
    void *put(size_t n) { void *p; CK(cudaMalloc(&p, n)); CK(cudaMemcpy(p, host.data(), n, cudaMemcpyHostToDevice)); return p; }
    static void table(const std::string &path, std::map<std::string, std::pair<unsigned long long, unsigned long long>> &t) {
        FILE *f = fopen(path.c_str(), "r"); if (!f) { fprintf(stderr, "cannot open %s (run engine/pack_q4.py)\n", path.c_str()); exit(1); }
        char name[128]; unsigned long long o, sz;
        while (fscanf(f, "%127s %llu %llu", name, &o, &sz) == 3) t[name] = {o, sz};
        fclose(f);
    }
    // `densebase` names the small file: the target's is q4-dense, the drafter's d-dense.
    void open(const std::string &dir, const std::string &tag, const std::string &densebase = "q4-dense") {
        if (dir == "random") { rnd = tag == "t3" ? 2 : tag == "t3p5" ? 3 : 4; return; }
        table(dir + "/q-" + tag + ".txt", q); table(dir + "/" + densebase + ".txt", d);
        qp = dir + "/q-" + tag + ".bin"; dp = dir + "/" + densebase + ".bin"; qf = fopen(qp.c_str(), "rb"); df = fopen(dp.c_str(), "rb");
        if (!qf || !df) { fprintf(stderr, "cannot open the weight files in %s\n", dir.c_str()); exit(1); }
    }
    struct Up { bool tiles; std::string name; void *p; size_t n; }; std::vector<Up> ups;   // what up() has put on the card
    // The tensor `name` on the device; want = expected bytes (0: any).
    void *up(bool tiles, const std::string &name, size_t want = 0, size_t *got = nullptr) {
        auto &t = tiles ? q : d;
        const auto it = t.find(name);
        if (it == t.end() || (want && it->second.second != want)) { fprintf(stderr, "%s: missing or of the wrong size (%llu bytes, expected %zu)\n", name.c_str(), it == t.end() ? 0ull : it->second.second, want); exit(1); }
        const size_t n = it->second.second; if (got) *got = n;
        void *p; CK(cudaMalloc(&p, n)); ups.push_back(Up{tiles, name, p, n}); if (n >= (size_t)1 << 20 && (tiles || name == "embed")) { big.add(tiles ? qp : dp, it->second.first, p, n); return p; }
        host.resize(n);
        FILE *f = tiles ? qf : df;
        _fseeki64(f, (long long)it->second.first, SEEK_SET);
        if (fread(host.data(), 1, n, f) != n) { fprintf(stderr, "cannot read %s\n", name.c_str()); exit(1); }
        CK(cudaMemcpy(p, host.data(), n, cudaMemcpyHostToDevice));
        return p;
    }
    QT mat(const std::string &name, int N, int K) {
        QT m; m.N = N; m.K = K;
        if (rnd) {
            m.code = rnd;
            const size_t nb = (size_t)(N / 16) * (K / 512) * 512 * (rnd + 4);
            host.resize(nb); for (size_t i = 0; i < nb; i += 8) { const uint64_t v = next(); memcpy(host.data() + i, &v, 8); }
            m.T = (unsigned char *)put(nb);
            std::vector<float> sr(N, 0.12f / sqrtf((float)K) / sqrtf((float)K)), sg(K, 1.0f);
            host.assign((char *)sr.data(), (char *)sr.data() + (size_t)N * 4); m.srow = (float *)put((size_t)N * 4);
            host.assign((char *)sg.data(), (char *)sg.data() + (size_t)K * 4); m.sign = (float *)put((size_t)K * 4);
            return m;
        }
        const auto it = q.find(name + ".Q");
        if (it == q.end()) { fprintf(stderr, "%s.Q missing\n", name.c_str()); exit(1); }
        const size_t per = (size_t)(N / 16) * (K / 512) * 512;
        m.code = (int)(it->second.second / per) - 4;
        if (m.code < 2 || m.code > 4 || it->second.second % per) { fprintf(stderr, "%s.Q: %llu bytes do not fit [%d x %d]\n", name.c_str(), it->second.second, N, K); exit(1); }
        m.T = (unsigned char *)up(true, name + ".Q", per * (m.code + 4));
        m.srow = (float *)up(true, name + ".R", (size_t)N * 4); m.sign = (float *)up(true, name + ".G", (size_t)K * 4);
        return m;
    }
    template <class T> T *dense(const std::string &name, size_t count) {
        if (!rnd) return (T *)up(false, name, count * sizeof(T));
        host.resize(count * sizeof(T));
        for (size_t i = 0; i < count; ++i) {
            const float v = (float)(next() >> 40) * (1.0f / 16777216.0f) * 0.1f - 0.03f;   // small, mostly positive
            if (sizeof(T) == 4) memcpy(host.data() + i * 4, &v, 4);
            else if (sizeof(T) == 2) { uint32_t u; memcpy(&u, &v, 4); const uint16_t h = (uint16_t)(u >> 16); memcpy(host.data() + i * 2, &h, 2); }
            else { const long long w = name == "ple.mult" ? (long long)(next() | 1) : name == "ple.sizes" ? 1000 : (long long)i * 1000; memcpy(host.data() + i * 8, &w, 8); }
        }
        return (T *)put(count * sizeof(T));
    }
};
struct Hyper { QT mix; float *hcn; uint4 *mixw; };
struct Lay {
    bool delta; Hyper a, m;
    QT in, out, sgu, sdown, egu, edown;
    float *convw, *a_log, *dt_bias, *gnorm, *ring, *lg; Sty *S;                         // DeltaNet
    float *q_norm, *k_norm, *iq_norm, *ik_norm, *IKraw, *IG; Kty *Kc, *Vc; float *Ks, *Vs;                   // attention
    uint32_t *rlw;
};
inline void (*oom_hint)(size_t) = nullptr;                // the server's line for an allocation the card has no room for
struct Engine4 {
    int B = 1, B8 = 8, ctx = 256, J = 0;
    Lay L[nL]; Hyper mixer; QT head, plekv;
    uint16_t *embed; float *pnkey, *pnquery, *pnconv, *pconvw, *pring; long long *pmult, *psizes, *poffs;
    void *table = nullptr, *table_dev = nullptr; int f32tab = 0, rnd = 0;
    // The n-gram table stays in the files (mapped, so the system's file cache holds what is used) and the host looks
    // up each step's rows into a small pinned mailbox that the device reads: nothing of the table's size is read or
    // locked at start. The host must then know every stream's token before it launches the step (rows()).
    // Q4_PIN_TABLE=1: the whole table in pinned memory, addressed by the device itself, no host in the step.
    struct Shard { const char *base; size_t row0, rows; };
    const int *rgate = nullptr, *rctr = nullptr;
    // The same gate for a chunk captured with it (cgate): the host launches it first and writes the rows behind it.
    const int *cgate = nullptr, *cctr = nullptr; bool rows_later = false;            // a step graph that waits for its rows (k4_ple_mail's gate), while captured
    bool hostrows = false; std::vector<Shard> shards; void *mail = nullptr, *mail_dev = nullptr; int elem = 2;
    std::vector<long long> h_mult, h_sizes, h_offs; std::vector<int> hh;   // hh: per stream the two tokens before this one, on the host
    void rows_reset(int b) { hh[2 * b] = hh[2 * b + 1] = tEOS; }
    // The rows of stream b's next step, whose token is t0.
    void rows(int b, int t0) { rows_put(b, t0, hh[2 * b], hh[2 * b + 1]); hh[2 * b + 1] = hh[2 * b]; hh[2 * b] = t0; }
    // The rows of column `col` of the next launch: token t0 after p1 (and p2 before that).
    const char *row_src(int head, int t0, int p1, int p2) const {
        unsigned long long m = (unsigned long long)t0 * (unsigned long long)h_mult[0] ^ (unsigned long long)p1 * (unsigned long long)h_mult[1];
        if (head >= pHEADS) m ^= (unsigned long long)p2 * (unsigned long long)h_mult[2];
        long long r = (long long)m % h_sizes[head];
        if (r < 0) r += h_sizes[head];
        const size_t row = (size_t)(r + h_offs[head]);
        size_t k = 0; while (k + 1 < shards.size() && row >= shards[k + 1].row0) ++k;
        return shards[k].base + (row - shards[k].row0) * rowb;
    }
    // The table at 4 bits (tools/stream_ngram4.cu), 72 bytes a row: four fp16 scales, then 128 indices into the levels,
    // value v in byte 8 + v / 2, the low nibble for even v. 11.5 GB against 41, so it is read into memory whole at
    // start: from the mapped bf16 files a text not seen before waited for the disk row by row. A row is decoded here
    // into the bf16 the device reads - sixteen products a scale, then two byte shuffles for its 32 values.
    bool nl4 = false; size_t rowb = 0;
    static void row_nl4(const char *src, uint16_t *dst) {
        static const float LV[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        const __m128 d4 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)src)); float d[4]; _mm_storeu_ps(d, d4);
        const __m128i lo4 = _mm_set1_epi8(15);
        for (int g = 0; g < 4; ++g) {
            alignas(16) uint8_t tl[16], th[16];
            for (int i = 0; i < 16; ++i) {                   // to bf16, nearest even, as the coder's own decoding
                const float v = d[g] * LV[i]; uint32_t u; memcpy(&u, &v, 4); u += 0x7FFF + ((u >> 16) & 1);
                tl[i] = (uint8_t)(u >> 16); th[i] = (uint8_t)(u >> 24);
            }
            const __m128i q = _mm_loadu_si128((const __m128i *)(src + 8 + 16 * g)), a = _mm_and_si128(q, lo4), b = _mm_and_si128(_mm_srli_epi16(q, 4), lo4);
            const __m128i L = _mm_load_si128((const __m128i *)tl), H = _mm_load_si128((const __m128i *)th);
            const __m128i ix[2] = {_mm_unpacklo_epi8(a, b), _mm_unpackhi_epi8(a, b)};
            for (int h = 0; h < 2; ++h) {
                const __m128i l = _mm_shuffle_epi8(L, ix[h]), u = _mm_shuffle_epi8(H, ix[h]);
                _mm_storeu_si128((__m128i *)(dst + 32 * g + 16 * h), _mm_unpacklo_epi8(l, u)); _mm_storeu_si128((__m128i *)(dst + 32 * g + 16 * h + 8), _mm_unpackhi_epi8(l, u));
            }
        }
    }
    void rows_put(int col, int t0, int p1, int p2) {
        if (p1 == tEOS) p2 = tEOS;
        char *dst = (char *)mail + (size_t)col * nH * elem;
        const char *src[pROWS];
        // Every row asked for before the first is copied: the rows are random lines of a 41 GB mapped file, and one
        // at a time each copy waited for its own miss (5 us a column of sixteen rows in a drafted round).
        for (int head = 0; head < pROWS; ++head) {
            src[head] = row_src(head, t0, p1, p2);
            for (size_t c = 0; c < rowb; c += 64) _mm_prefetch(src[head] + c, _MM_HINT_T0);
            if (nl4) _mm_prefetch(src[head] + rowb - 1, _MM_HINT_T0);
        }
        if (nl4) { for (int head = 0; head < pROWS; ++head) row_nl4(src[head], (uint16_t *)dst + (size_t)head * pD); return; }
        for (int head = 0; head < pROWS; ++head) memcpy(dst + (size_t)head * pD * elem, src[head], (size_t)pD * elem);
    }
    // Chunks. cap: the columns a launch can carry (the scratch buffers); the state is kept for `slots` sequences.
    Col *hcol_d = nullptr; Seg *hseg_d = nullptr; Pend *hpend_d = nullptr; int *hpick_d = nullptr; bool cin_k = !getenv("Q4_CINK") || atoi(getenv("Q4_CINK"));   // Q4_CINK=0: copy nodes
    int cap = 0, slots = 0, csegs = 1; Col *ccol = nullptr, *hcol = nullptr; Seg *cseg = nullptr, *hseg = nullptr; int *cpick = nullptr, *hpick = nullptr; float *pgv = nullptr, *pgn = nullptr, *qkn = nullptr;
    void chunk_clear() { for (int i = 0; i < cap; ++i) { hcol[i] = Col{-1, 0, 0, 0, 0, tEOS, tEOS, 0}; hseg[i] = Seg{0, 0, 0, 0}; hpend[i] = Pend{0, 0, 1, 0}; } }
    // A second set of what a launch reads from host memory - its columns, segments, pendings and rows - so that the next
    // launch's can be written while one runs (serve_q4.cu, ENGINE_PREFILL2). chunk_use(k): set k is the one chunk_clear and
    // chunk_seg write. Every graph is captured reading set 0; one that is to read set 1 has those pointers changed in its
    // instance (serve_q4.cu, bind).
    struct HostSet { Col *col, *col_d; Seg *seg, *seg_d; Pend *pend, *pend_d; void *mail, *mail_d; };
    HostSet hset[2] = {}; int hcur = 0; size_t mailn = 0;
    void chunk_second() {
        hset[0] = HostSet{hcol, hcol_d, hseg, hseg_d, hpend, hpend_d, mail, mail_dev}; HostSet &h = hset[1];
        CK(cudaHostAlloc(&h.col, std::max(cap, 1) * sizeof(Col), cudaHostAllocMapped)); CK(cudaHostAlloc(&h.seg, std::max(cap, 1) * sizeof(Seg), cudaHostAllocMapped));
        CK(cudaHostAlloc(&h.pend, std::max(cap, 1) * sizeof(Pend), cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&h.col_d, h.col, 0)); CK(cudaHostGetDevicePointer(&h.seg_d, h.seg, 0)); CK(cudaHostGetDevicePointer(&h.pend_d, h.pend, 0));
        if (mailn) { CK(cudaHostAlloc(&h.mail, mailn, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&h.mail_d, h.mail, 0)); memset(h.mail, 0, mailn); }
        chunk_use(1); chunk_clear(); chunk_use(0);
    }
    void chunk_use(int k) {
        if (k == hcur) return;
        const HostSet &h = hset[k]; hcol = h.col; hcol_d = h.col_d; hseg = h.seg; hseg_d = h.seg_d; hpend = h.pend; hpend_d = h.pend_d; mail = h.mail; mail_dev = h.mail_d; hcur = k;
    }
    // Segment `seg` of the next chunk: the n tokens t of `slot` from position pos0, in the columns from col0; p1 and
    // p2 are the two tokens before them (tEOS at the start of a sequence).
    void chunk_seg(int seg, int slot, int pos0, const int *t, int n, int col0, int p1, int p2, int head = 1) {
        hseg[seg] = Seg{slot, col0, n, head, pos0};
        for (int i = 0; i < n; ++i) {
            hcol[col0 + i] = Col{slot, pos0 + i, i, n - 1 - i, t[i], p1, p2, 0};
            if (hostrows && !rows_later) rows_put(col0 + i, t[i], p1, p2);
            p2 = p1; p1 = t[i];
        }
        if (hostrows) { hh[2 * slot] = p1; hh[2 * slot + 1] = p2; }
    }
    bool picks = false; Col *pcol = nullptr;                 // picks: some of this launch's segments may ask for the pick after their last column in a row of the head's own (chunk_pick)
    void chunk_pick(int seg, int row) { hseg[seg].head = 2 + row; }
    void chunk_hold(int seg, int hold) { hpend[seg].commit = 1 + hold; }   // the launch's last columns hold, but its sequence can also go on from `hold` positions before its end (gdn_base_after)
    float *invf;
    // per step
    int *tok, *pick, *hist, *sel, *ctl, *posd, *hold; float *rl; float *hs, *hn, *xf, *inj, *xt, *ymix, *proj, *yout, *ysgu, *ysh, *ykv, *logits, *xts, *xte, *yg, *yd, *wsel, *sgw;
    // beyond: the launches captured now may carry a position past the attention's budget, so they choose what to read. A
    // graph captured without it is for positions below aBUDGET only, and spends nothing on the choice.
    bool beyond = true; int *alist = nullptr; int lng = 0, each = 0; Room rm{};      // lng: the context slot 0 gets, set before load
    float *aW = nullptr, *aMS = nullptr;   // the attention in blocks of keys
    float *qkv, *meta, *gout, *qn, *iqb, *score, *aout; signed char *x8, *x8s, *x8e; XJob *j1, *j2; int *loc, *njobs, *lst; bool grouped = false; unsigned *wmask; unsigned short *wcnt, *wpre; int *wbase; WJob *wjob;
    cudaStream_t s = nullptr;
    // --profile: every stage is launched PROF times in a row between two synchronizations and its time is the mean.
    // (A synchronization costs more than most stages here, so timing single launches says nothing.) The state is
    // advanced PROF times too: the tokens of such a run mean nothing.
    static constexpr int PROF = 32;
    const char *skip = getenv("Q4_SKIP"); std::set<std::string> names;
    bool prof = false; std::map<std::string, double> pt, pcur;   // pt: per stage, the best step's total
    // --calib <file>: the integer inputs the products actually read, position by position, for the calibration of a
    // pack (tools/stream_calib4.py). A record is: u16 name length, the name, u8 kind, u32 rows, u32 cols, payload;
    // kind 0 is rows * cols signed bytes followed by rows pairs of float (what emit_q put in xt), kind 1 is rows
    // int32. A row's pair is what emit_q wrote: the first float carries the int32 sum of the row's bytes as a bit
    // pattern (read it as an int, not a float), the second is the scale. The bytes are rotated and in the
    // fragment order the product reads, the same as V2_DUMP of engine/v2.cu.
    // Before every step comes a record "@pos" of kind 1: the position and the number of streams. Row b of a
    // kind-0 record is stream b; for the experts the rows are the choices (stream b's r-th choice is row
    // b * TOPK + r) and the record "L<i>.expert" gives each choice's expert.
    FILE *calf = nullptr; std::vector<char> calb; std::vector<int> cali;
    void cal_read(void *dst, const void *src, size_t n) { CK(cudaStreamSynchronize(s)); CK(cudaMemcpy(dst, src, n, cudaMemcpyDeviceToHost)); }
    void cal_head(const char *name, int kind, int rows, int cols) {
        const unsigned short nl = (unsigned short)strlen(name); const unsigned char k = (unsigned char)kind;
        const unsigned r = (unsigned)rows, c = (unsigned)cols;
        fwrite(&nl, 2, 1, calf); fwrite(name, 1, nl, calf); fwrite(&k, 1, 1, calf); fwrite(&r, 4, 1, calf); fwrite(&c, 4, 1, calf);
    }
    void cal_x(const char *name, const signed char *x, const float *xtp, int rows, int cols) {
        if (!calf) return;
        calb.resize((size_t)rows * cols + (size_t)rows * 8);
        cal_read(calb.data(), x, (size_t)rows * cols);
        cal_read(calb.data() + (size_t)rows * cols, xtp, (size_t)rows * 8);
        cal_head(name, 0, rows, cols); fwrite(calb.data(), 1, calb.size(), calf);
    }
    void cal_ints(const char *name, const int *p, int rows) {
        if (!calf) return;
        cali.resize(rows); cal_read(cali.data(), p, (size_t)rows * 4);
        cal_head(name, 1, rows, 1); fwrite(cali.data(), 4, rows, calf);
    }
    void cal_pos(int pos) { if (!calf) return; const int v[2] = {pos, B}; cal_head("@pos", 1, 2, 1); fwrite(v, 4, 2, calf); }
    // The expert rows in the order of the choices: stream b's r-th choice is row b * mTOPK + r, whatever job the
    // router put it in (loc), with its expert in "<pre>.expert".
    void cal_experts(const char *pre, int cols) {
        if (!calf) return;
        const int nch = B * mTOPK;
        std::vector<int> loch(nch), selh(nch);
        cal_read(loch.data(), loc, (size_t)nch * 4); cal_read(selh.data(), sel, (size_t)nch * 4);
        std::vector<char> all((size_t)jcap(J) * 8 * cols); std::vector<float> allt((size_t)jcap(J) * 8 * 2);
        cal_read(all.data(), x8e, all.size()); cal_read(allt.data(), xte, allt.size() * 4);
        calb.resize((size_t)nch * cols + (size_t)nch * 8);
        for (int ch = 0; ch < nch; ++ch) {
            const size_t row = (size_t)loch[ch];
            memcpy(calb.data() + (size_t)ch * cols, all.data() + row * cols, cols);
            memcpy(calb.data() + (size_t)nch * cols + (size_t)ch * 8, &allt[row * 2], 8);
        }
        char nm[64]; snprintf(nm, sizeof nm, "%s.act", pre);
        cal_head(nm, 0, nch, cols); fwrite(calb.data(), 1, calb.size(), calf);
        snprintf(nm, sizeof nm, "%s.expert", pre);
        cal_head(nm, 1, nch, 1); fwrite(selh.data(), 4, nch, calf);
    }
    // Q4_STAMP=1 (with Q4_NOFORK=1, or the second stream's stages overlap the first's): a launch's timeline, summed by stage.
    unsigned long long *stampd = nullptr; std::vector<std::string> stampn; std::map<std::string, double> stampt; int stampl = 0;
    void stamp_begin() { if (!stampd) return; stampn.clear(); k4_stamp<<<1, 1, 0, s>>>(stampd); }
    void stamp_add() {
        if (!stampd) return;
        std::vector<unsigned long long> v(stampn.size() + 1); CK(cudaMemcpy(v.data(), stampd, v.size() * 8, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < stampn.size(); ++i) stampt[stampn[i]] += (double)(long long)(v[i + 1] - v[i]) * 1e-6; ++stampl;
    }
    void stamp_out() {
        if (!stampd || !stampl) return;
        std::vector<std::pair<double, std::string>> v; double sum = 0; for (auto &k : stampt) { v.push_back({k.second / stampl, k.first}); sum += k.second / stampl; }
        std::sort(v.rbegin(), v.rend()); printf("timeline: ms a launch, %d launches, %.3f in all\n", stampl, sum);
        for (auto &x : v) printf("  %-34s %8.3f  %5.1f %%\n", x.second.c_str(), x.first, 100 * x.first / sum);
    }
    void prof_step() { for (const auto &kv : pcur) { auto it = pt.find(kv.first); if (it == pt.end() || kv.second < it->second) pt[kv.first] = kv.second; } pcur.clear(); }
    template <class Fn> void run(const char *name, Fn fn) {
        // Q4_SKIP=<stage>: leave one stage out of the step. The step time with and without it is that stage's cost
        // inside the captured graph (the tokens are then meaningless); Q4_SKIP=? lists the stage names.
        if (skip) { if (names.insert(name).second && skip[0] == '?') printf("stage: %s\n", name); if (!strcmp(skip, name)) return; }
        // Q4_TWICE=<stage>: that stage twice. The second finds its data in the cache, so what it adds is the computing.
        if (stampd) { static const char *tw = getenv("Q4_TWICE"); fn(); if (tw && !strcmp(tw, name)) fn(); if ((int)stampn.size() < 4095) { k4_stamp<<<1, 1, 0, s>>>(stampd + 1 + stampn.size()); stampn.push_back(name); } return; }
        if (!prof) { fn(); return; }
        CK(cudaStreamSynchronize(s));
        const auto a = std::chrono::steady_clock::now();
        for (int i = 0; i < PROF; ++i) fn();
        CK(cudaStreamSynchronize(s));
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / PROF;
        pcur[name] += us;
    }
    std::map<int, size_t> room;                               // Q4_MEM=1: the bytes a line of this file asked for
    // Work space that is never in use at the same time lies in the same memory. Alt: what one stage needs; a Shared is laid out as the
    // largest of its Alts, and together() puts several Shareds one after the other, so that a stage before or after them all can have the whole.
    struct Need { void **p; size_t n; }; typedef std::vector<Need> Alt;
    template <class T> static Need need(T *&p, size_t n) { return {(void **)&p, (n * sizeof(T) + 4095) / 4096 * 4096}; }
    static size_t bytes(const Alt &a) { size_t n = 0; for (const Need &x : a) n += x.n; return n; }
    static void lay(const Alt &a, char *at) { for (const Need &x : a) { *x.p = at; at += x.n; } }
    void together(const Alt &whole, const std::vector<std::vector<Alt>> &parts) {
        if (!hnlean) { for (const Need &x : whole) *x.p = z<char>(x.n); for (const auto &s : parts) for (const Alt &a : s) for (const Need &x : a) *x.p = z<char>(x.n); return; }
        size_t sum = 0; for (const auto &s : parts) { size_t m = 0; for (const Alt &a : s) m = std::max(m, bytes(a)); sum += m; }
        char *at = z<char>(std::max(sum, bytes(whole))); lay(whole, at);
        for (const auto &s : parts) { size_t m = 0; for (const Alt &a : s) { lay(a, at); m = std::max(m, bytes(a)); } at += m; }
    }
    template <class T> T *z(size_t n, int line = __builtin_LINE()) { T *p; const cudaError_t ze = cudaMalloc(&p, n * sizeof(T)); if (ze == cudaErrorMemoryAllocation && oom_hint) oom_hint(n * sizeof(T)); CK(ze); room[line] += n * sizeof(T); CK(cudaMemset(p, 0, n * sizeof(T))); return p; }

    Hyper hyper(Files &f, const std::string &n, bool inject) {
        Hyper h; h.mix = f.mat(n + ".mix", inject ? MIXN : nR, K4); h.hcn = f.dense<float>(n + ".hcn", K4); uint16_t *u = f.dense<uint16_t>(n + ".mixu", (size_t)K4 * nR);
        if (!mixtmp) mixtmp = z<uint16_t>((size_t)K4 * nR);
        CK(cudaMemcpyAsync(mixtmp, u, (size_t)K4 * nR * 2, cudaMemcpyDeviceToDevice, s)); k4_mix_pack<<<UPT, UPK * 32, 0, s>>>(mixtmp, (uint4 *)u); CK(cudaStreamSynchronize(s)); h.mixw = (uint4 *)u;
        return h;
    }
    void load(const std::string &dir, const std::string &tag, int streams, int context, int cols = 0) {
        slots = streams; const int NS = streams;             // the state below is per sequence, everything else per column of a launch
        B = std::max(streams, cols); B8 = (B + 7) / 8 * 8; cap = B8; ctx = (context + aCK - 1) / aCK * aCK; J = B * mTOPK;      // whole blocks of keys (aCK is a multiple of aRATIO)
        // lng: slot 0 has room for that many tokens and the others for ctx. Afterwards ctx is the longest of them, which
        // the launches are laid out for, and each is what the other slots have.
        each = ctx; ctx = std::max(ctx, lng / aCK * aCK); const size_t npos = (size_t)NS * each + (ctx - each);
        if (ctx / aRATIO > aMOST) { fprintf(stderr, "a context of at most %d tokens\n", aMOST * aRATIO); exit(1); }
        rm = Room{each, ctx - each};
        CK(cudaSetDeviceFlags(cudaDeviceMapHost));
        CK(cudaStreamCreate(&s)); s0 = s2 = s3 = s; if (!prof && !skip && !getenv("Q4_NOFORK")) CK(cudaStreamCreate(&s2));
        CK(cudaFuncSetAttribute(k4_rlogw<16, 1>, cudaFuncAttributeMaxDynamicSharedMemorySize, rlw_bytes(16, 1))); CK(cudaFuncSetAttribute(k4_rlogw<32, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, rlw_bytes(32, 4))); CK(cudaFuncSetAttribute(k4_iscore<64, ISG>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536)); CK(cudaFuncSetAttribute(k4_ichoose, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)choose_bytes(CHM * aRATIO)));
        CK(cudaFuncSetAttribute(k_mms<2, 4, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536)); CK(cudaFuncSetAttribute(k_mms<3, 4, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536)); CK(cudaFuncSetAttribute(k_mms<4, 4, true, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize, 65536));

        if (getenv("Q4_STAMP")) CK(cudaMalloc(&stampd, 4096 * 8));
        if ((warm || warmx || warmg) && !prof && !skip) { CK(cudaStreamCreate(&s3)); CK(cudaMalloc(&wsink, 4)); CK(cudaMemset(wsink, 0, 4)); }
        if (warmg && s3 != s0) { const size_t nb = (size_t)nL * J * sizeof(XJob);
                                 CK(cudaMalloc(&jsnap, nb)); CK(cudaMemset(jsnap, 0, nb)); }
        Files f; f.open(dir, tag);
        if (xmaskon) xmask = z<unsigned>(mE);                 // zero
        if (seldump) { sdcap = 200ull << 20; sdbuf = z<float>(sdcap); sdrl = z<float>(64 * (mE + 1)); unsigned long long *c = nullptr; CK(cudaMalloc(&c, 8)); CK(cudaMemset(c, 0, 8)); sdctr = c; }
        embed = f.dense<uint16_t>("embed", (size_t)nV * nH);
        for (int i = 0; i < nL; ++i) {
            Lay &l = L[i]; const std::string n = "L" + std::to_string(i);
            l.delta = i % 4 != 3;
            l.a = hyper(f, n + ".a", true); l.m = hyper(f, n + ".m", true);
            if (l.delta) {
                l.in = f.mat(n + ".in", gNIN, nH); l.out = f.mat(n + ".out", nH, gOUT);
                l.convw = f.dense<float>(n + ".convw", (size_t)gCONV * 4); l.a_log = f.dense<float>(n + ".a_log", gVH); l.dt_bias = f.dense<float>(n + ".dt_bias", gVH); l.gnorm = f.dense<float>(n + ".gnorm", gLD);
                l.ring = z<float>((size_t)NS * gCONV * rslot); l.S = z<Sty>((size_t)NS * gdn_words()); if (g16 && !g16S) g16S = l.S;
                if (!g16) l.lg = z<float>(lanes * gLOGL);
            } else {
                l.in = f.mat(n + ".qkv", aNQKV, nH); l.out = f.mat(n + ".o", nH, aOUT);
                l.q_norm = f.dense<float>(n + ".q_norm", aHD); l.k_norm = f.dense<float>(n + ".k_norm", aHD); l.iq_norm = f.dense<float>(n + ".iq_norm", aID); l.ik_norm = f.dense<float>(n + ".ik_norm", aID);
                l.Kc = z<Kty>(npos * aKVH * aHD); l.Vc = z<Kty>(npos * aKVH * aHD); l.Ks = z<float>(npos * aKVH * aQN); l.Vs = z<float>(npos * aKVH * aQN);
                l.IKraw = z<float>((size_t)NS * aRAW * aID); l.IG = z<float>(npos / aRATIO * aID);
            }
            {   // the router's rows and the shared expert's gate as the tiles of q4_rlog.cuh, in the rows' own memory
                static_assert((size_t)RTL * RST * 32 * 16 <= (size_t)mE * nH * 4, "16-bit tiles where 32-bit rows were");
                float *rows = f.dense<float>(n + ".router", (size_t)mE * nH), *gate = f.dense<float>(n + ".sgate", nH);
                std::vector<float> hr((size_t)mE * nH), hg(nH); CK(cudaMemcpy(hr.data(), rows, hr.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hg.data(), gate, hg.size() * 4, cudaMemcpyDeviceToHost));
                const auto w = rlog_pack(hr.data(), hg.data()); l.rlw = (uint32_t *)rows; CK(cudaMemcpy(l.rlw, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
            }
            l.sgu = f.mat(n + ".sgu", 2 * mSI, nH); l.sdown = f.mat(n + ".sdown", nH, mSI);
            l.egu = f.mat(n + ".egu", mE * 2 * mI, nH); l.edown = f.mat(n + ".edown", mE * nH, mI);
        }
        rnd = f.rnd;
        mixer = hyper(f, "mixer", false); head = f.mat("head", nV, nH); plekv = f.mat("ple.kv", 5 * nH, nH);
        pnkey = f.dense<float>("ple.nkey", K4); pnquery = f.dense<float>("ple.nquery", K4); pnconv = f.dense<float>("ple.nconv", K4); pconvw = f.dense<float>("ple.convw", (size_t)K4 * 4);
        pmult = f.dense<long long>("ple.mult", 3); psizes = f.dense<long long>("ple.sizes", pROWS); poffs = f.dense<long long>("ple.offs", pROWS);
        pring = z<float>((size_t)NS * K4 * pslot);
        load_table(dir);
        std::vector<float> fr(aROT / 2);
        for (int j = 0; j < aROT / 2; ++j) fr[j] = 1.0f / powf((float)Q4_THETA, (float)(2 * j) / (float)aROT);
        invf = z<float>(aROT / 2); CK(cudaMemcpy(invf, fr.data(), fr.size() * 4, cudaMemcpyHostToDevice));
        ctl = z<int>(B8); posd = z<int>(B8); hold = z<int>(B8); rl = z<float>((size_t)B8 * (mE + 1));
        tok = z<int>(B8); pick = z<int>(B8); hist = z<int>(2 * B8); sel = z<int>(J);
        const int T8 = slice > 0 && B8 > slice && B8 % slice == 0 ? slice : B8; narrow = T8;
        // Where every launch of widex columns or more keeps 16-bit floats (wfu) and activates its own products (actin), the 32-bit ones
        // need room for the narrow launches alone.
        if (getenv("Q4_TIGHT")) hnlean = atoi(getenv("Q4_TIGHT")) != 0;
        const bool half = hnlean && wfw && wide && w4 && nofuse && wrot_want && gate_grp && ple4 && HS16 && YH16 && xact && nH / 512 == 4 && !calf && !prof && widex > 16 && widex > nww && wctb <= widex;
        const int N8 = half ? std::min(B8, (std::max(widex, NS) + 7) / 8 * 8) : B8; const size_t jn = (size_t)jcap(N8 * mTOPK) * 8, jw = (size_t)jcap(J) * 8;
        hs = z<float>(std::max((size_t)N8 * K4, half ? (size_t)B8 * K4 / 2 : 0)); hn = z<float>((size_t)(hnlean && wfw ? std::min(B8, std::max(widex, NS) + 8) : T8) * K4); hinv = z<float>((size_t)B8 * nHC); xf = z<float>((size_t)B8 * nH); inj = z<float>(B8 * nHC); xt = z<float>(B8 * 2);
        const int kmax = std::max(std::max(K4, gOUT), aOUT), pmax = std::max(gNIN, aNQKV);
        x8 = z<signed char>((size_t)B8 * kmax); ymix = z<float>((size_t)B8 * MIXN); mixa = z<uint2>((size_t)B8 / 8 * UPK * 32); mpart = z<float>((size_t)T8 * (K4 / 512) * MIXN); proj = z<float>((size_t)T8 * pmax); yout = z<float>((size_t)T8 * nH);
        ysgu = z<float>((size_t)B8 * 2 * mSI); ysh = z<float>((size_t)B8 * nH); const int hB = std::max((NS + 7) / 8 * 8, std::min(B8, 512)); logits = z<float>((size_t)hB * nV); topn = hB; mroom = std::min(B8, 512); tops = z<Top>((size_t)hB * (nV / 16));   // the head is never put on more columns
        x8s = z<signed char>((size_t)B8 * mSI); xts = z<float>(B8 * 2); loc = z<int>(J); njobs = z<int>(8); lst = z<int>((size_t)mE * B8); wmask = z<unsigned>((size_t)TMAX * mE * 2); wcnt = z<unsigned short>((size_t)mE * TMAX); wpre = z<unsigned short>((size_t)mE * TMAX); wbase = z<int>(mE); wjob = z<WJob>(wide_cap(B8, 4) + 1);
        if (g16) {
            // Room for the groups a launch can have. They go by its segments far more than by its columns, and a wide launch has few
            // segments: with one for every column the work space was 1 MB a column, 2 GB at 2,048.
            const int c = std::max(cap, B8), m = std::max(NS, segcap ? std::min(c, segcap) : c), g = gmax = gdn_room(std::min(c, T8), m); g16s = z<GSeg>(c); g16i = z<int2>((size_t)g * ((c + T8 - 1) / T8)); gseg = m; }
        ccol = z<Col>(cap); cseg = z<Seg>(cap); cpick = z<int>(cap); pcol = z<Col>(cap);
        CK(cudaHostAlloc(&hpend, std::max(cap, 1) * sizeof(Pend), cudaHostAllocMapped)); pendd = z<Pend>(std::max(cap, 1));
        CK(cudaHostAlloc(&hcol, std::max(cap, 1) * sizeof(Col), cudaHostAllocMapped)); CK(cudaHostAlloc(&hseg, std::max(cap, 1) * sizeof(Seg), cudaHostAllocMapped)); CK(cudaHostAlloc(&hpick, std::max(cap, 1) * sizeof(int), cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&hcol_d, hcol, 0)); CK(cudaHostGetDevicePointer(&hseg_d, hseg, 0)); CK(cudaHostGetDevicePointer(&hpend_d, hpend, 0)); CK(cudaHostGetDevicePointer(&hpick_d, hpick, 0));
        chunk_clear();
        wsel = z<float>(J); sgw = z<float>(B8); j1 = z<XJob>(J); j2 = z<XJob>(J);
        const int aB = std::max(NS, std::min(B, aSLICE));
        xtg = z<float>((size_t)B8 * 4); xtw = z<float>((size_t)B8 * XTW);
        alist = z<int>((size_t)T8 * aCAP);
        if (T8 < B8) for (int k = 1; k < std::min(pipe, B8 / T8); ++k) {
            Own o{}; CK(cudaStreamCreate(&o.sp)); o.hinv = z<float>((size_t)T8 * nHC); o.ymix = z<float>((size_t)T8 * MIXN); o.mpart = z<float>((size_t)T8 * (K4 / 512) * MIXN); o.proj = z<float>((size_t)T8 * pmax); o.yout = z<float>((size_t)T8 * nH);
            o.xtk = z<float>((size_t)slice * XTW); o.mixa = z<uint2>((size_t)T8 / 8 * UPK * 32);
            o.alist = z<int>((size_t)T8 * aCAP); o.x8k = z<signed char>((size_t)slice * kmax); own.push_back(o); }
        if (T8 < B8) { x8k = z<signed char>((size_t)slice * kmax); xtk = z<float>((size_t)slice * XTW); ccs = z<Col>(cap); csk = z<Seg>(cap); pdk = z<Pend>(cap); }
        {   // A lane is in DeltaNet or in attention, the experts run when the lanes are done, and the n-gram stage when the layer before it is:
            // what each hands on (hs, x8, xtw, ysh, the job lists) is not here.
            std::vector<std::vector<Alt>> parts;
            const auto lane = [&](auto &o) {
                Alt d = {need(o.qkv, (size_t)T8 * gCONV), need(o.meta, (size_t)T8 * 2 * gVH), need(o.gout, (size_t)T8 * gOUT), need(o.qkn, (size_t)T8 * 2 * gKH * gLD)};
                if (g16) { d.push_back(need(o.g16p, (size_t)gmax * gKH)); d.push_back(need(o.g16c, (size_t)gmax * gVH)); d.push_back(need(o.g16t, (size_t)gseg * GLOG * gKH * gLD)); }
                parts.push_back({d, {need(o.qn, (size_t)T8 * aQH * aHD), need(o.iqb, (size_t)T8 * aIH * aID), need(o.score, (size_t)std::max(NS, std::min(T8, aSEL)) * (ctx / aRATIO)), need(o.aout, (size_t)T8 * aOUT),
                    need(o.aW, (size_t)aB * aKVH * anck(ctx) * aHK * aHD), need(o.aMS, (size_t)aB * aKVH * anck(ctx) * aHK * 2)}}); };
            lane(*this); for (Own &o : own) lane(o);
            parts.push_back({{need(yg, half ? std::max(jn * 2 * mI, jw * mI) : jw * 2 * mI), need(yd, half ? std::max(jn * nH, jw * nH / 2) : jw * nH), need(x8e, jw * mI), need(xte, jw * 2)}});
            together({need(ykv, (size_t)B8 * 5 * nH), need(pgv, (size_t)cap * K4), need(pgn, (size_t)cap * K4)}, parts);
        }
        configure(NS);
        std::vector<int> h0(2 * B8, tEOS); CK(cudaMemcpy(hist, h0.data(), h0.size() * 4, cudaMemcpyHostToDevice)); f.big.finish();
    }
    // The first n of the loaded streams take part in the steps launched (or captured) from here on. Every buffer is
    // indexed by stream with a stride that does not depend on the count, so a smaller count uses a prefix.
    // Q4_FUSE: the two write-backs of a layer done by the gate that follows them, eighty kernels fewer a step. Built,
    // measured and left off: 3,945 us against 3,951 - the write-backs were already wide and cheap, and their loads
    // (nine rows a value for the MLP's sum) lengthen the norm by what the two launches cost. Never on where something
    // reads the residual streams between layers (a dump, the calibration, the profile).
    bool nofuse = getenv("Q4_FUSE") == nullptr, fuse = false;
    // Q4_WROT=0: the rotations in one block again (emit_q), one scale a vector or a rotation group.
    bool wrot_want = !getenv("Q4_WROT") || atoi(getenv("Q4_WROT"));
    bool wrot() const { return wrot_want && gate_grp && !calf && !fuse; }
    bool gate_grp = !getenv("Q4_GATE_GRP") || atoi(getenv("Q4_GATE_GRP"));     // a scale a rotation group into the gate's down product; 0: one scale
    float *xtg = nullptr, *xtw = nullptr; Top *tops = nullptr;
    bool wide_norm = !getenv("Q4_WIDE_NORM") || atoi(getenv("Q4_WIDE_NORM"));   // the split norm; 0 restores one block
    // A wide launch: the gate after a write back pays it, and the normed streams are never written (q4_gate.cuh). Not where something reads the streams between layers.
    bool wfw = !getenv("Q4_WF") || atoi(getenv("Q4_WF")); float *hinv = nullptr;
    int segcap = 0, gmax = 0, gseg = 0;   // segcap: the most segments a launch will have, set before load (0: one a column); gmax, gseg: what there is room for
    bool hnlean = false;   // the normed streams have room only for the launches that write them (the server; a profile runs the kernels that do)
    bool wfu() const { return wfw && wdx() && wrot() && B > nww && !prof && (ple4 || !HS16); }
    bool hsw() const { return HS16 && wfu(); }               // the residual streams lie in 16-bit floats
    bool wdx() const { return B >= widex && B > 16 && wide && w4 && !fuse; }
    bool yhw() const { return YH16 && wdx(); }                // the experts' outputs lie in 16-bit floats
    // A launch of more columns than `slice` goes through everything but the experts in slices of that many, each as a launch of its own, and
    // through the experts whole: their weights, some 400 MB a layer, are read once for all its columns, while what the other stages hand each
    // other stays in the cache. A slice works in the buffers' first columns; what the experts and the next gate read lies where a whole launch puts it.
    int narrow = 1 << 30;                                   // the widest launch the stages before the experts have room for
    int slice = getenv("Q4_SLICE") ? atoi(getenv("Q4_SLICE")) : 1024; signed char *x8k = nullptr, *x8o = nullptr; float *xtk = nullptr, *xtwo = nullptr; Col *ccs = nullptr; Seg *csk = nullptr; Pend *pdk = nullptr;
    int slw() const { return slice >= widex && slice > nww && slice % 64 == 0 && B > slice && B % slice == 0 && wfu() && g16 && B / slice * csegs <= cap ? slice : 0; }
    // TWO SLICES OF A LAYER AT A TIME (Q4_PIPE): the odd ones on a stream of their own, with buffers of their own, so that one's work fills the
    // ends of the other's kernels. A slice waits for the one before only where it reads what that one wrote: DeltaNet's state, attention's keys.
    int pipe = getenv("Q4_PIPE") ? atoi(getenv("Q4_PIPE")) : 2, plane = 0; cudaEvent_t pev = nullptr;   // pipe: slices at a time
    struct Own { float *hinv, *ymix, *mpart, *proj, *yout, *qkn, *g16t, *qkv, *meta, *gout, *qn, *iqb, *score, *aout, *aW, *aMS, *xtk; uint2 *mixa; GPack *g16p; GCoef *g16c; int *alist; signed char *x8k; cudaStream_t sp; }; std::vector<Own> own;   // own[k - 1]: lane k's while lane 0 is in, lane 0's while lane k is
    void swap_own(int k) { Own &o = own[k - 1]; std::swap(o.hinv, hinv); std::swap(o.ymix, ymix); std::swap(o.mpart, mpart); std::swap(o.proj, proj); std::swap(o.yout, yout); std::swap(o.qkn, qkn); std::swap(o.g16t, g16t); std::swap(o.qkv, qkv); std::swap(o.meta, meta);
        std::swap(o.gout, gout); std::swap(o.qn, qn); std::swap(o.iqb, iqb); std::swap(o.score, score); std::swap(o.aout, aout); std::swap(o.aW, aW); std::swap(o.aMS, aMS); std::swap(o.xtk, xtk); std::swap(o.mixa, mixa); std::swap(o.g16p, g16p); std::swap(o.g16c, g16c); std::swap(o.alist, alist); std::swap(o.x8k, x8k); std::swap(o.sp, s); }
    void lane_to(int k) { if (k == plane) return; if (plane) swap_own(plane); if (k) swap_own(k); plane = k; }
    struct Whole { int B, B8; float *hs, *xf, *inj, *wsel, *ysh, *sgw, *xtw; signed char *x8; int *loc; Seg *cseg; GSeg *g16s; int2 *g16i; const Col *cc; };
    Whole whole(const Col *cc) const { return {B, B8, hs, xf, inj, wsel, ysh, sgw, xtw, x8, loc, cseg, g16s, g16i, cc}; }
    void back_to(const Whole &w) { B = w.B; B8 = w.B8; hs = w.hs; xf = w.xf; inj = w.inj; wsel = w.wsel; ysh = w.ysh; sgw = w.sgw; xtw = w.xtw; x8 = w.x8; loc = w.loc; cseg = w.cseg; g16s = w.g16s; g16i = w.g16i; x8o = nullptr; xtwo = nullptr; }
    const Col *to_slice(const Whole &w, int k, int SW) {
        const size_t c = (size_t)k * SW; B = B8 = SW; hs = w.hs + (HS16 ? c * (K4 / 2) : c * K4); xf = w.xf + c * nH; inj = w.inj + c * nHC; wsel = w.wsel + c * mTOPK; loc = w.loc + c * mTOPK; ysh = w.ysh + c * nH; sgw = w.sgw + c;
        x8 = x8k; xtw = xtk; x8o = w.x8 + c * nH; xtwo = w.xtw + c * XTW; cseg = csk + k * csegs; g16s = w.g16s + k * csegs; g16i = w.g16i + k * gdn_room(SW, csegs); return ccs + c;
    }
    bool w4 = !getenv("Q4_W4") || atoi(getenv("Q4_W4"));                       // wide launches: four values a load
    bool wide = !getenv("Q4_WIDE") || atoi(getenv("Q4_WIDE"));                 // the element-wise stages over several blocks
    // Slots of the recurrent state and of the convolution ring, both indexed by position. One state slot and three
    // ring slots are the update in place: correct for plain decoding, and the reason a rejected draft column cannot
    // be undone. D slots above the minimum leave room for D - 1 draft columns a pass. The state is 2 MB a layer and
    // sequence, so the slots are the one real cost; Q4_SLOTS sets them and 1 restores the original layout exactly.
    // The ring needs three slots more than the state, not the same count. A launch of n columns at pos0 writes ring
    // slots pos0 .. pos0 + n - 1, and the launch after it reads the taps of pos0 + k - 2 .. pos0 + k, so a clobber
    // happens where pos0 + j and pos0 - d meet modulo R for j < n and d <= 3 - that is j + d = R, and j + d reaches
    // n + 2. With R >= n + 3 it cannot. Found by a drafted run that answered differently only when a launch used
    // its full width, which is the one case where j reaches n - 1.
    // mslot: sub-slots of the DeltaNet state, for a draft WITHOUT k4_gdn_lazy (which needs none). rs: positions a
    // draft may run ahead of what is settled; the two rings are indexed by position and only have to be that much
    // longer than their reach. Not the default: a longer n-gram ring is summed in another order (signature
    // 1be98a05 against 25e072b0) and the step is 1.2 % slower with it, so only a run that drafts asks for it.
    int mslot = getenv("Q4_SLOTS") ? atoi(getenv("Q4_SLOTS")) : 1;
    int rs = std::max(mslot, getenv("Q4_RSLOTS") ? atoi(getenv("Q4_RSLOTS")) : 1), rslot = rs < 3 ? 4 : rs + 3;   // 4: a step's ring write (pos % R) is never one of its taps (k4_gdn_cs4)
    int pslot = rs < 2 ? pRING : rs + pRING;             // the n-gram ring reaches back nine, so nine more than the columns
    bool lean_off = getenv("Q4_LEAN") && !atoi(getenv("Q4_LEAN"));   // Q4_LEAN=0: the chunk's ring and q, k norms as kernels of their own again
    int xskip = getenv("Q4_XSKIP") ? atoi(getenv("Q4_XSKIP")) : 0;
    int lazyr = getenv("Q4_LAZYR") ? atoi(getenv("Q4_LAZYR")) : 32; bool st4 = !getenv("Q4_ST4") || atoi(getenv("Q4_ST4"));   // the state over a cluster of four blocks a head (k4_gdn_state4)   // timing experiments: leave a kernel out (the tokens mean nothing then)
    int warmc = getenv("Q4_WARMC") ? atoi(getenv("Q4_WARMC")) : 8;   // chunks of up to this many columns warm the next layer as a step does
    int few = getenv("Q4_FEW") ? atoi(getenv("Q4_FEW")) : 5;
    bool ple4 = !getenv("Q4_PLE4") || atoi(getenv("Q4_PLE4"));
    bool cs4 = !getenv("Q4_CS4") || atoi(getenv("Q4_CS4"));
    // The choices grouped per expert from this many columns. With k4_group, two and three columns were quicker
    // ungrouped (2.90 -> 2.86 and 3.30 -> 3.26 ms a launch); with the grouping inside the product (xgrp) they are
    // quicker grouped (2.90 -> 2.84, 3.27 -> 3.25).
    int gmin = getenv("Q4_GMIN") ? atoi(getenv("Q4_GMIN")) : 2;
    // Up to eight columns the expert product groups the choices itself (k_mmx gsel) instead of k4_group. Q4_XGRP=0: off.
    bool xgrp_on = !getenv("Q4_XGRP") || atoi(getenv("Q4_XGRP"));
    bool xgrp() const { return grouped && xgrp_on && B <= 8 && !calf; }
    bool bkskip = !getenv("Q4_BKSKIP") || atoi(getenv("Q4_BKSKIP"));   // the chunk's block keys only where the selection can run
    int mmwide = getenv("Q4_MMWIDE") ? atoi(getenv("Q4_MMWIDE")) : 56;   // the experts' products too, over this many columns
    // Q4_FEWSEGS: a launch of this many sequences or fewer (a prompt's piece, a round of few replies) keeps the limits of 32 for
    // the three below; more, and they are 56 (rounds of many replies, where most launches have 33 to 56 columns). 0: always 56.
    int fewsegs = getenv("Q4_FEWSEGS") ? atoi(getenv("Q4_FEWSEGS")) : 4, mmwide_w = 0, mixunw_w = 0, finw_w = 0;
    void few_limits(int segs) { if (!mmwide_w) { mmwide_w = mmwide; mixunw_w = mixunw; finw_w = finw; } const bool few = fewsegs > 0 && segs <= fewsegs;
        mmwide = few ? std::min(32, mmwide_w) : mmwide_w; mixunw = few ? std::min(32, mixunw_w) : mixunw_w; finw = few ? std::min(32, finw_w) : finw_w; }
    int partw = getenv("Q4_PARTW") ? atoi(getenv("Q4_PARTW")) : 16;   // launches wider than this: the prompt's form of the attention
    int gdnl = getenv("Q4_GDNL") ? atoi(getenv("Q4_GDNL")) : 8;            // threads a column of the state in a wide launch (4: k4_gdn_lazyr)
    int mi2 = getenv("Q4_MI2") ? atoi(getenv("Q4_MI2")) : 32;   // wider than that: the gate's norm two pieces a block
    int nww = getenv("Q4_NWW") ? atoi(getenv("Q4_NWW")) : 128;   // wider than that: the gate's norm a block a rotation group
    int cl4max = getenv("Q4_CL4") ? atoi(getenv("Q4_CL4")) : 5;   // 1 to 4 columns faster so (2.42 -> 2.38, 3.04 -> 2.93, 3.41 -> 3.33, 3.48 -> 3.44 ms a launch), six even, eight slower
    // Jobs of eight there can be: an expert's last is all that can be short of eight columns. And a launch's attention goes
    // aSLICE columns at a time, so that its scores and partial sums (300 KB a column) do not grow with the launch.
    static int jcap(int J) { return std::min(J, (J + 7 * mE) / 8); }
    // The choice of keys goes aSEL at a time: its scores are small, and the end of every kernel leaves part of the card idle.
    static constexpr int aSLICE = 256, aSEL = 1024;
    int mmpw = getenv("Q4_MMP") ? atoi(getenv("Q4_MMP")) : 256;          // launches this wide: the products by q4_dense.cuh
    bool actin() const { return xact && wct() > 4 && wrot() && nH / 512 == 4 && !calf; }   // the experts' first product activates its own output
    bool xact = !getenv("Q4_XACT") || atoi(getenv("Q4_XACT"));
    int wct() const { return B >= wctb && wdx() ? WCJ : 4; }   // jobs of eight a wide job: one table for both products, so the same for both
    int wctb = getenv("Q4_WCT") ? atoi(getenv("Q4_WCT")) : 384;             // launches this wide: 48 columns a weight tile
    int widex = getenv("Q4_WIDEX") ? atoi(getenv("Q4_WIDEX")) : 384;       // launches this wide: the experts by q4_wide.cuh
    void configure(int n) { B = n; B8 = (B + 7) / 8 * 8; J = B * mTOPK; grouped = B >= gmin && !getenv("Q4_NOGROUP"); }
    // The n-gram table: the shards, one after the other, in pinned host memory that the device addresses directly.
    void load_table(const std::string &dir) {
        if (rnd) {                                           // the sizes the random hash parameters address
            const size_t n = (size_t)pROWS * 1000 * pD * 2;
            CK(cudaHostAlloc(&table, n, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&table_dev, table, 0));
            for (size_t i = 0; i < n / 2; ++i) ((uint16_t *)table)[i] = (uint16_t)(0x3C00 + (i * 2654435761u >> 22));
            return;
        }
        // ngram4.txt beside it names the 4-bit table; Q4_NG4=0 keeps to the bf16 files.
        FILE *f = !getenv("Q4_NG4") || atoi(getenv("Q4_NG4")) ? fopen((dir + "/ngram4.txt").c_str(), "r") : nullptr;
        if (!f) f = fopen((dir + "/ngram.txt").c_str(), "r"); if (!f) { fprintf(stderr, "cannot open ngram.txt\n"); exit(1); }
        struct Sh { std::string path; unsigned long long off, rows; }; std::vector<Sh> sh;
        char line[2048]; size_t rows = 0; int elem = 0;
        while (fgets(line, sizeof line, f)) {
            char *p1 = strchr(line, '|'); if (!p1) continue;
            *p1 = 0; unsigned long long off, r; int dim; char dt[16];
            if (sscanf(p1 + 1, "%llu|%llu|%d|%15s", &off, &r, &dim, dt) != 4 || dim != pD) { fprintf(stderr, "ngram.txt: bad line\n"); exit(1); }
            if (!strcmp(dt, "NL4")) nl4 = true;
            const int e = !strcmp(dt, "F32") ? 4 : !strcmp(dt, "BF16") || nl4 ? 2 : 0;
            if (!e || (elem && e != elem)) { fprintf(stderr, "ngram.txt: unsupported type %s\n", dt); exit(1); }
            elem = e; sh.push_back({line, off, r}); rows += r;
        }
        fclose(f);
        if (rows != (size_t)Q4_NGRAM_ROWS) { fprintf(stderr, "ngram.txt: %zu rows, built for %d\n", rows, Q4_NGRAM_ROWS); exit(1); }
        f32tab = elem == 4; this->elem = elem; rowb = nl4 ? 72 : (size_t)pD * elem;
        if (nl4 && (sh.size() != 1 || pD != 128)) { fprintf(stderr, "ngram4.txt: one file of rows of 128 values\n"); exit(1); }
        if (nl4 || !getenv("Q4_PIN_TABLE")) {
            hostrows = true; size_t row0 = 0;
            if (nl4 && !getenv("Q4_NGMAP")) {                // Q4_NGMAP: the file as Windows holds it, for short runs: no copy of 11.5 GB at the start
                const size_t n = rows * rowb, PC = (size_t)64 << 20; char *m = (char *)VirtualAlloc(nullptr, n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
                if (!m) { fprintf(stderr, "no host memory for the n-gram table (%.1f GB)\n", n / 1e9); exit(1); }
                std::atomic<size_t> at{0}; std::atomic<bool> bad{false}; std::vector<std::thread> th;
                for (int t = 0; t < 8; ++t) th.emplace_back([&] {
                    const HANDLE h = CreateFileA(sh[0].path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
                    if (h == INVALID_HANDLE_VALUE) { bad = true; return; }
                    for (size_t o; !bad && (o = at.fetch_add(PC)) < n;) {
                        const DWORD w = (DWORD)std::min(PC, n - o); DWORD got = 0; const unsigned long long fo = sh[0].off + o;
                        OVERLAPPED ov = {}; ov.Offset = (DWORD)fo; ov.OffsetHigh = (DWORD)(fo >> 32);
                        if (!ReadFile(h, m + o, w, &got, &ov) || got != w) bad = true;
                    }
                    CloseHandle(h);
                });
                for (auto &t : th) t.join();
                if (bad) { fprintf(stderr, "cannot read %s\n", sh[0].path.c_str()); exit(1); }
                shards.push_back({m, 0, rows});
            } else for (const Sh &x : sh) {
                const HANDLE fh = CreateFileA(x.path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
                const HANDLE mh = fh == INVALID_HANDLE_VALUE ? nullptr : CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
                const char *v = mh ? (const char *)MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0) : nullptr;
                if (!v) { fprintf(stderr, "cannot map %s\n", x.path.c_str()); exit(1); }
                shards.push_back({v + x.off, row0, (size_t)x.rows}); row0 += x.rows;
            }
            const size_t n = mailn = (size_t)B8 * nH * elem;
            CK(cudaHostAlloc(&mail, n, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&mail_dev, mail, 0)); memset(mail, 0, n);
            h_mult.resize(3); h_sizes.resize(pROWS); h_offs.resize(pROWS); hh.assign(2 * B8, tEOS);
            CK(cudaMemcpy(h_mult.data(), pmult, 3 * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h_sizes.data(), psizes, pROWS * 8, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h_offs.data(), poffs, pROWS * 8, cudaMemcpyDeviceToHost));
            return;
        }
        CK(cudaHostAlloc(&table, rows * pD * elem, cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&table_dev, table, 0));
        char *dst = (char *)table;
        for (const Sh &x : sh) {
            FILE *g = fopen(x.path.c_str(), "rb"); if (!g) { fprintf(stderr, "cannot open %s\n", x.path.c_str()); exit(1); }
            _fseeki64(g, (long long)x.off, SEEK_SET);
            const size_t n = (size_t)x.rows * pD * elem;
            if (fread(dst, 1, n, g) != n) { fprintf(stderr, "cannot read %s\n", x.path.c_str()); exit(1); }
            fclose(g); dst += n;
        }
    }

    // y[stream][ystride] = M x for the B8 streams of x8.
    void wmm(const QT &M, int N, const signed char *x, const float *xtp, float *y, const XJob *jobs, int J, int ystride, int ng, int xts) {   // the experts' products of a launch of more than mmwide columns
        const int SL = std::min(M.K / 512, 4), W = std::max(1, 8 / SL), g = (N + W * MWR * 16 - 1) / (W * MWR * 16) * J; const size_t m = (size_t)MWR * W * SL * 32 * 16;
#define Q4MW(C, G) k_mmw<C, G><<<g, W * SL * 32, m, s>>>(M.T, x, xtp, M.srow, y, jobs, N, M.K, J, W, SL, ystride, jobs ? njobs : nullptr, xts)
        if (ng > 1) { if (M.code == 2) Q4MW(2, true); else if (M.code == 3) Q4MW(3, true); else Q4MW(4, true); }
        else { if (M.code == 2) Q4MW(2, false); else if (M.code == 3) Q4MW(3, false); else Q4MW(4, false); }
#undef Q4MW
    }
    // A warp unpacks sixteen rows' weights and multiplies them by 8 columns; a wide launch by 8 times this. The card does 510 T
    // products a second, and with eight columns the unpacking left it at a fifth of that. Q4_SHARE: at most that many.
    int shmax = getenv("Q4_SHARE") ? atoi(getenv("Q4_SHARE")) : 4, shmin = getenv("Q4_SHAREMIN") ? atoi(getenv("Q4_SHAREMIN")) : 64;
    int share(int B8) const { return B8 < shmin ? 1 : shmax >= 4 && B8 % 32 == 0 ? 4 : shmax >= 2 && B8 % 16 == 0 ? 2 : 1; }
    void mm(const QT &M, const signed char *x, const float *xtp, float *y, int ystride, int B8 = 0) {       // B8: of the first B8 streams only (default: all)
        if (!B8) B8 = this->B8;
        const int KT = M.K / 512, SL = std::min(KT, Q4_SLMAX), RW = std::max(1, (B8 > 8 ? 16 : mmw) / SL), grid = (M.N + RW * 16 - 1) / (RW * 16) * (B8 / 8);   // SL: slices of K, a warp each
        const int no = share(B8); const size_t sm = (size_t)RW * SL * 32 * 16 * no;
#define Q4MM(C, O) k_mmq<C, O, 0><<<grid / O, RW * SL * 32, sm, s>>>(M.T, x, xtp, M.srow, y, M.N, M.K, B8 / 8 / O, RW, SL, ystride, 0)
#define Q4MO(C) if (no == 4) Q4MM(C, 4); else if (no == 2) Q4MM(C, 2); else Q4MM(C, 1)
        if (M.code == 2) { Q4MO(2); } else if (M.code == 3) { Q4MO(3); } else { Q4MO(4); }
#undef Q4MO
#undef Q4MM
    }
    // The same product for an input with a scale a rotation group (two groups; xtg: [stream][2]{sum, scale}).
    // Q4_MRND: launches this wide go up to a multiple of 32, where the weights are unpacked once for 32 columns. mroom: the columns there is room for.
    int mrnd = getenv("Q4_MRND") ? atoi(getenv("Q4_MRND")) : 72, mroom = 0;
    void mmg(const QT &M, const signed char *x, const float *xtp, float *y, int ystride, int ng = 2, int xts = 4, int B8 = 0) {
        const int nc = B8 ? B8 : B; if (!B8) { B8 = this->B8; if (B8 >= mrnd && (B8 + 31) / 32 * 32 <= mroom) B8 = (B8 + 31) / 32 * 32; }
        const int KT = M.K / 512, SL = std::min(KT, Q4_SLMAX), RW = std::max(1, (B8 > 8 ? 16 : mmw) / SL), grid = (M.N + RW * 16 - 1) / (RW * 16) * (B8 / 8);
        if ((pfew >> (KT == 16 ? 0 : KT == 8 ? 1 : 2) & 1) && nc <= (pfew16 > 8 ? std::min(pfew16, 16) : pfew16 ? 16 : 8) && M.code == 4 && ng == KT && xts == XTW && M.N % 16 == 0 && (KT == 4 || KT == 8 || KT == 16)) {   // every weight before the wait (q4_few.cuh)
            const auto few = [&](auto kt) { constexpr int K = decltype(kt)::value; if (nc > 8) k4_few<K, 16><<<M.N / 16, K * 32, 0, s>>>(M.T, M.srow, x, xtp, y, ystride, nc); else k4_few<K><<<M.N / 16, K * 32, 0, s>>>(M.T, M.srow, x, xtp, y, ystride, nc); };
            if (KT == 4) few(std::integral_constant<int, 4>()); else if (KT == 8) few(std::integral_constant<int, 8>()); else few(std::integral_constant<int, 16>());
            return;
        }
        const int no = share(B8); const size_t sm = (size_t)RW * SL * 32 * 16 * no;
        if (B8 >= (M.N < 1024 ? 2 * mmpw : mmpw) && ng == KT) {                           // a tile of weights unpacked once for 64 columns (q4_dense.cuh)
            const bool few = M.N < 1024; const int WC = few ? 4 : 8, W = few ? 4 : 8, nr = (M.N / 16 + W - 1) / W, nc = (B8 + 8 * WC - 1) / (8 * WC);
#define Q4MP(C, A, W_) k_mmp<C, A, W_><<<nr * nc, W_ * 32, (size_t)A * 4096, s>>>(M.T, x, xtp, M.srow, y, M.N, M.K, B8, ystride, xts)
#define Q4MQ(C) if (few) Q4MP(C, 4, 4); else Q4MP(C, 8, 8)
            if (M.code == 2) { Q4MQ(2); } else if (M.code == 3) { Q4MQ(3); } else { Q4MQ(4); }
#undef Q4MQ
#undef Q4MP
            return;
        }
        if (SL % ng) { fprintf(stderr, "mmg: %d slices do not divide into %d groups\n", SL, ng); exit(1); }
#define Q4MG(C, O) k_mmq<C, O, 0, 1, 0, 1><<<grid / O, RW * SL * 32, sm, s>>>(M.T, x, xtp, M.srow, y, M.N, M.K, B8 / 8 / O, RW, SL, ystride, 0, Pre1{}, 0, 0, ng, xts)
#define Q4MO(C) if (no == 4) Q4MG(C, 4); else if (no == 2) Q4MG(C, 2); else Q4MG(C, 1)
        if (M.code == 2) { Q4MO(2); } else if (M.code == 3) { Q4MO(3); } else { Q4MO(4); }
#undef Q4MO
#undef Q4MG
    }
    // THE HEAD WITHOUT ITS LOGITS. A greedy pick needs the largest logit, not the 248,320 of them: every set of
    // sixteen rows of the head's product keeps its best row (k_mmq's TOP epilogue) and the pick is the best of the
    // 15,520 sets. A megabyte a column is then neither written nor read back by one block of 1,024 threads, which
    // was 14.9 us a step for the argmax alone. The same comparisons, lowest row on a tie, so the same pick.
    // Q4_TOPH=0, or anything that reads the logits (--logits, --dump), keeps them.
    bool toph_want = !getenv("Q4_TOPH") || atoi(getenv("Q4_TOPH")), need_logits = false;
    bool toph() const { return toph_want && !need_logits && wrot() && !prof && !sampled; }
    // sampled: the launch being built draws its picks (k4_samp_at); a slot at temperature 0 still gets its best token. slot_samp: what
    // each slot asked for, in mapped memory, read when the launch runs. A greedy launch has none of this.
    bool sampled = false; Samp *slot_samp = nullptr, *slot_samp_d = nullptr, *ssp = nullptr; int scap = 0;
    Top *stop = nullptr; unsigned long long *shm = nullptr, *stot = nullptr, *ssum = nullptr; int *shc = nullptr, *scut = nullptr, *sst = nullptr, *sout = nullptr; float *smar = nullptr;
    void samp_init(int nslots, int cols) {
        scap = cols; CK(cudaHostAlloc(&slot_samp, nslots * sizeof(Samp), cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&slot_samp_d, slot_samp, 0));
        for (int i = 0; i < nslots; ++i) slot_samp[i] = Samp{0.0f, 1.0f, 0, 0};
        ssp = z<Samp>(cols); stop = z<Top>((size_t)cols * SNS); shm = z<unsigned long long>((size_t)cols * 2 * SBINS); shc = z<int>((size_t)cols * 2 * SBINS);
        stot = z<unsigned long long>((size_t)cols * SNS); ssum = z<unsigned long long>((size_t)cols * SNS); scut = z<int>((size_t)cols * 4); sst = z<int>((size_t)cols * 256); sout = z<int>(cols); smar = z<float>(cols);
    }
    void draw(int n, const Col *cc, const Seg *sg, int *to) {
        if (n > scap) { fprintf(stderr, "%d columns to draw for, room for %d\n", n, scap); exit(1); }
        k4_samp_at<<<(n + 255) / 256, 256, 0, s>>>(slot_samp_d, cc, sg, posd, hold, sst, ssp, n);
        const int g = n * SNS;
        k_samp_max<<<g, 1024, 0, s>>>(logits, stop, shm, shc, scut, sst);
        k_samp_h1<<<g, 1024, 0, s>>>(logits, ssp, stop, shm, shc, stot, sst);
        k_samp_h1b<<<g, 1024, 0, s>>>(logits, ssp, stop, shm, shc, stot, sst);
        k_samp_h2<<<g, 1024, 0, s>>>(logits, ssp, stop, shm, shc, stot, sst);
        k_samp_sum<<<g, 1024, 0, s>>>(logits, ssp, stop, shm, shc, stot, ssum, scut, sst);
        k_samp_pick<<<g, 1024, 0, s>>>(logits, ssp, stop, ssum, scut, to, sout, smar, sst, 1);
    }
    // rows: only the head's first rows (a multiple of 16; the drafter's vocabulary), the sets still nV / 16 apart.
    // gl: the sets of sixteen rows to run over (nl of them), in place of all: the result of list entry i goes to set
    // slot i, with the rows' own ids (k_mmq's glist).
    // Q4_HSHMIN: from this many columns the head goes by 32 of them a block, the last block with some empty (topn: the columns there is
    // room for). The unpacking is most of its work: eight columns a block took 0.55 ms for 80. Q4_HSH=1: always eight.
    int hsh = getenv("Q4_HSH") ? atoi(getenv("Q4_HSH")) : 4, hshmin = getenv("Q4_HSHMIN") ? atoi(getenv("Q4_HSHMIN")) : 40, topn = 0;
    void head_top(const signed char *x, const float *xtp, Top *top, int B8 = 0, int rows = 0, const int *gl = nullptr, int nl = 0, int room = 0) {
        if (!B8) B8 = this->B8;
        if (hsh >= 4 && B8 >= hshmin && (B8 + 31) / 32 * 32 <= room) B8 = (B8 + 31) / 32 * 32;
        const QT &M = head; const int ng = M.K / 512, NN = gl ? nl * 16 : rows ? rows : M.N;
        const int KT = M.K / 512, SL = std::min(KT, Q4_SLMAX), RW = std::max(1, (B8 > 8 ? 16 : mmw) / SL), grid = (NN + RW * 16 - 1) / (RW * 16) * (B8 / 8);
        const int no = hsh >= 4 && B8 % 32 == 0 ? 4 : 1; const size_t sm = (size_t)RW * SL * 32 * 16 * no;
#define Q4MT1(C, O) k_mmq<C, O, 1, 1, 0, 1><<<grid / O, RW * SL * 32, sm, s>>>(M.T, x, xtp, M.srow, (float *)top, gl ? M.N : NN, M.K, B8 / 8 / O, RW, SL, nV / 16, 0, Pre1{}, 0, 0, ng, XTW, gl)
#define Q4MT(C) { if (no == 4) Q4MT1(C, 4); else if (no == 2) Q4MT1(C, 2); else Q4MT1(C, 1); }
        if (M.code == 2) Q4MT(2) else if (M.code == 3) Q4MT(3) else Q4MT(4)
#undef Q4MT1
#undef Q4MT
    }
    // The product of what the last rounding left in x8: with the wide rotation a scale a piece of 512 (xtw), else
    // the one scale of xt.
    int mixun8 = getenv("Q4_MIXUN8") ? atoi(getenv("Q4_MIXUN8")) : 4;   // the gates' up at 7 and 8 columns, four columns a block
    int mixun16 = getenv("Q4_MIXUN16") ? atoi(getenv("Q4_MIXUN16")) : 4;   // 2, 4 or 8 (0: off): k4_mix_un for the gates' up at 9 to 16 columns
    int mixunw = getenv("Q4_MIXUNW") ? atoi(getenv("Q4_MIXUNW")) : 56, mixun32 = getenv("Q4_MIXUN32") ? atoi(getenv("Q4_MIXUN32")) : 8;   // the narrow form up to this many columns, and its columns a block past 16
    int finw = getenv("Q4_FINW") ? atoi(getenv("Q4_FINW")) : 56;           // past this many columns the write-backs take four values a load (k4_write4, k4_moe_fin4)
    int pfew16 = getenv("Q4_PFEW16") ? atoi(getenv("Q4_PFEW16")) : 1;   // k4_few for 9 to this many columns too (1: 16; 0: off), two tiles on weights unpacked once
    int pfew = getenv("Q4_PFEW") ? atoi(getenv("Q4_PFEW")) : 7;   // k4_few for the products of eight columns or fewer; bits: 1 = 16 slices (the gates' down product), 2 = 8, 4 = 4
    void pm(const QT &M, float *y, int ystride, int B8 = 0) {
        if (wrot()) mmg(M, x8, xtw, y, ystride, M.K / 512, XTW, B8); else mm(M, x8, xt, y, ystride, B8);
    }
    // y[job * 8 + slot][ystride] = (matrix jobs[job].expert of M, N rows each) x.
    // Q4_RW: the rows a block takes. The default 16 / SL leaves the expert products short of blocks - the down product
    // is 72 blocks of a 170-multiprocessor card, so 58 % of it is idle while the step waits. RW is already a runtime
    // argument of the kernel, so narrowing it is a sweep rather than a rewrite, and the arithmetic per output row does
    // not change, so the answers do not either.
    int rw_over = getenv("Q4_RW") ? atoi(getenv("Q4_RW")) : 0;
    // Q4_MMW, Q4_MXW: warps a block of a product (the slices of one set of rows stay together, so never fewer than
    // SL). Sixteen was the form's own number; a multiprocessor moves about four warps at a time, so with sixteen on
    // it a tile takes four turns. Up to eight columns; a wider chunk keeps the form it was measured with.
    int mmw = getenv("Q4_MMW") ? atoi(getenv("Q4_MMW")) : 4, mxw = getenv("Q4_MXW") ? atoi(getenv("Q4_MXW")) : 4;
    // Q4_XMASK (on; 0: off): up to eight columns k_mmx finds its jobs in the router's column masks, a bit per column in a word per expert.
    int xmaskon = getenv("Q4_XMASK") ? atoi(getenv("Q4_XMASK")) : 1; unsigned *xmask = nullptr;   // k_mmx's jobs from the router's column masks
    // The router sets them, k_mmx reads them, and k4_act's block 0 clears them after its wait (the product is complete then).
    // All three are captured in the same layer of the same graph, and a graph runs to its end on the card, so whatever the host
    // does between launches (an error, a client gone, another width) finds them clean. Never where the activation is not
    // its own kernel (k_mmj's ACT on the wide path).
    bool xmsw = false;                                       // the sliced path calls the router more than once a layer: no masks there
    bool xmuse() const { return xmask && xgrp() && B <= 8 && !xmsw && !actin(); }
    // The rule held, not trusted: a product that read the masks leaves them owed (xmowed) until k4_act of its layer has taken
    // them. A router that finds them still owed means some path read them without that k4_act: the masks are cleared
    // there and Q4_XMASK is off from then on, with a line on stderr, so the text stays right whatever the path was.
    bool xmowed = false;
    const char *seldump = getenv("Q4_SELDUMP"); float *sdbuf = nullptr, *sdrl = nullptr; unsigned long long *sdctr = nullptr, sdcap = 0;   // analysis: routers' logits
    void seld(const float *src, int kind, int layer) {
        if (!sdbuf || B > 64) return;
        k4_seldump<<<1, 256, 0, s>>>(src, B, kind, layer, sdbuf, sdctr, sdcap);
    }
    void seld_guess(const float *x, const Lay &by, int kind, int layer) {   // by's router logits on x, then a record
        if (!sdbuf || B > 64) return;
        k4_rlogn<<<RTL * ((B + 7) / 8), 128, 0, s>>>(x, by.rlw, sdrl, B); seld(sdrl, kind, layer);
    }
    void seld_write() {
        if (!sdbuf) return;
        CK(cudaDeviceSynchronize()); unsigned long long n = 0; CK(cudaMemcpy(&n, sdctr, 8, cudaMemcpyDeviceToHost)); n = std::min(n, sdcap);
        std::vector<float> h(n); CK(cudaMemcpy(h.data(), sdbuf, n * 4, cudaMemcpyDeviceToHost));
        FILE *f = fopen(seldump, "wb"); if (f) { fwrite(h.data(), 4, n, f); fclose(f); }
        fprintf(stderr, "[q4] Q4_SELDUMP: %llu floats to %s\n", n, seldump);
    }
    void xmcheck() {
        if (!xmowed) return;
        fprintf(stderr, "[q4] Q4_XMASK: a product read the masks without k4_act after it in the same layer; the masks are off\n");
        CK(cudaMemsetAsync(xmask, 0, mE * sizeof(unsigned), s)); xmask = nullptr; xmowed = false;
    }
    const int *gx_sel = nullptr;                             // the expert product groups the choices itself (k_mmx gsel)
    void mx(const QT &M, int N, const signed char *x, const float *xtp, float *y, const XJob *jobs, int ystride, int ng = 1, int xts = 2, int early = 0, bool yh = false, bool act = false) {
        const int KT = M.K / 512, SL = std::min(KT, 4);
        const int RW = rw_over > 0 ? rw_over : std::max(1, (B > std::max(8, mmwide) ? 16 : mxw) / SL);
        const int J = jcap(this->J), grid = (N + RW * 16 - 1) / (RW * 16) * J;   // an expert's last job is all that can be short of eight columns, so this many jobs at most
        const size_t sm = (size_t)RW * SL * 32 * 16;
        if (B >= widex && (ng == 1 || ng == M.K / 512)) {       // 32 columns an unpacked tile
            const int nw = wide_cap(B, wct()), n16 = N / 16;
            if (wct() > 4) {                                    // 48 columns an unpacked tile (q4_exp.cuh): as many as the inputs of four slices leave room for in shared memory
#define Q4J(C, KS, G, MS, Y, A) { const auto kf = k_mmj<C, WCJ, KS, G, MS, Y, A>; const size_t by = exp_bytes(KS, WCJ); static const bool set = [&] { CK(cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)by)); return true; }(); (void)set; \
                kf<<<(n16 + 8 * MS - 1) / (8 * MS) * nw, 256, by, s>>>(M.T, x, xtp, M.srow, y, jobs, wjob, N, nw, ystride, xts, njobs + 1); }
                if (act) { if (M.code == 2) Q4J(2, 4, true, 4, false, true) else if (M.code == 3) Q4J(3, 4, true, 4, false, true) else Q4J(4, 4, true, 4, false, true) }
                else if (ng > 1) { if (M.code == 2) Q4J(2, 4, true, 4, false, false) else if (M.code == 3) Q4J(3, 4, true, 4, false, false) else Q4J(4, 4, true, 4, false, false) }
                else { if (M.code == 2) Q4J(2, 1, false, 2, YH16, false) else if (M.code == 3) Q4J(3, 1, false, 2, YH16, false) else Q4J(4, 1, false, 2, YH16, false) }
#undef Q4J
                return;
            }
#define Q4WX(C) if (ng > 1) k_mms<C, 4, true, 4><<<(n16 + 63) / 64 * nw, 512, 65536, s>>>(M.T, x, xtp, M.srow, y, jobs, wjob, N, M.K, nw, 16, ystride, xts, njobs + 1); \
                else if (yh) k_mmz<C, 4, false, true><<<(n16 + 7) / 8 * nw, 256, 16384, s>>>(M.T, x, xtp, M.srow, y, jobs, wjob, N, M.K, nw, 8, ystride, xts, njobs + 1); \
                else k_mmz<C, 4, false><<<(n16 + 7) / 8 * nw, 256, 16384, s>>>(M.T, x, xtp, M.srow, y, jobs, wjob, N, M.K, nw, 8, ystride, xts, njobs + 1)
            if (M.code == 2) { Q4WX(2); } else if (M.code == 3) { Q4WX(3); } else { Q4WX(4); }
#undef Q4WX
            return;
        }
        if (B > mmwide && !gx_sel && (ng == 1 || ng == M.K / 512 && ng <= 4)) { wmm(M, N, x, xtp, y, jobs, J, ystride, ng, xts); return; }
#define Q4MX(C) k_mmx<C><<<grid, RW * SL * 32, sm, s>>>(M.T, x, xtp, M.srow, y, jobs, N, M.K, J, RW, SL, ystride, njobs, ng, xts, gx_sel ? 0 : early, gx_sel, this->J, j1, j2, loc, njobs, gx_sel && xmuse() ? (xmowed = true, xmask) : nullptr)
        if (M.code == 2) Q4MX(2); else if (M.code == 3) Q4MX(3); else Q4MX(4);
#undef Q4MX
    }
    cudaEvent_t routed = nullptr;
    int rlnb = getenv("Q4_RLNB") ? atoi(getenv("Q4_RLNB")) : 128;   // launches up to this wide: the router by k4_rlogn
    void router(const Lay &route) {
        xmcheck();
        side_after_main();
        side([&] {
            run("router: logits", [&] {
                if (B <= rlnb) k4_rlogn<<<RTL * ((B + 7) / 8), 128, 0, s>>>(xf, route.rlw, rl, B);
                else if (B < RLB) k4_rlogw<16, 1><<<(B + 15) / 16, RTL * 32, rlw_bytes(16, 1), s>>>(xf, route.rlw, rl, B);
                else         k4_rlogw<32, 4><<<(B + 31) / 32, RTL * 32, rlw_bytes(32, 4), s>>>(xf, route.rlw, rl, B); });
            run("router: choice", [&] { if (grouped && !xgrp() && B >= widex && B > 64) k4_routerw<<<(B + 7) / 8, 256, 0, s>>>(rl, wsel, sgw, sel, B); else k4_router<<<B, 256, 0, s>>>(rl, j1, j2, wsel, sgw, sel, loc, njobs, xmuse() ? xmask : nullptr); });
            if (grouped && !xgrp()) run("router: group", [&] { if (B >= widex) { const int nt = (B + TC - 1) / TC; k4_grpa<<<nt, 256, 0, s>>>(sel, B, wmask, wcnt);
                    k4_grpb<<<1, 256, 0, s>>>(B, wcnt, wpre, wbase, j1, j2, njobs, wjob, njobs + 1, wct()); k4_grpc<<<nt, 256, 0, s>>>(sel, B, wmask, wpre, wbase, j1, j2, loc); }
                else if (B > 8 && B <= GWC) k4_groupw<<<1, mE, 0, s>>>(sel, B, j1, j2, loc, njobs); else k4_group<<<1, mE, 0, s>>>(sel, J, lst, B, j1, j2, loc, njobs); });
        });
        routed = side_mark();
    }
    // The residual gate `h` on hs: x (floats in xf, rounded in x8 with the signs of the product that reads it) and inject.
    void gate(const Hyper &h, const float *next_sign, bool inject, const Lay *route = nullptr, const char *n_mix = nullptr, const char *n_x = nullptr, int wb = 0) {
        const bool grp = gate_grp && !calf;
        const bool wf = wfu(), wr = wrot() && (wb == 0 || wf);
        // The norm inside the down product (k4_mix_dn) for one column. Two and three columns were slower so (3.05 ->
        // 3.13 and 3.38 -> 3.65 ms a launch): 160 and 240 blocks, each its own norm. Q4_MIXDN=0: two kernels.
        if (wr && mixdn && !calf && B == 1) {
            run("gate: norm and down product", [&] {
                const int nb = B * (K4 / 512) * ((MIXN / 16 + 3) / 4);
                if (h.mix.code == 2) k4_mix_dn<2><<<nb, 128, 0, s>>>(hs, h.hcn, hn, h.mix.sign, h.mix.T, h.mix.N, mpart);
                else if (h.mix.code == 3) k4_mix_dn<3><<<nb, 128, 0, s>>>(hs, h.hcn, hn, h.mix.sign, h.mix.T, h.mix.N, mpart);
                else k4_mix_dn<4><<<nb, 128, 0, s>>>(hs, h.hcn, hn, h.mix.sign, h.mix.T, h.mix.N, mpart); });
            run("gate: up and mix", [&] { k4_mix_un<1, true><<<nH / 16, 128, 0, s>>>(mpart, hn, h.mixw, xf, inject ? inj : nullptr, B, h.mix.srow); });
        } else {
        run("gate: norm", [&] {
            if (wf && wb == 2) k4_mix_in_wf<2, 1><<<B, 128, 0, s>>>(hs, h.hcn, hinv, h.mix.sign, x8, xtw, B, inj, yd, wsel, loc, ysh, sgw);
            else if (wf && wb == 1) k4_mix_in_wf<1, 1><<<B, 128, 0, s>>>(hs, h.hcn, hinv, h.mix.sign, x8, xtw, B, inj, yout, nullptr, nullptr, nullptr, nullptr);
            else if (wf) k4_mix_in_wf<0, 1><<<B, 128, 0, s>>>(hs, h.hcn, hinv, h.mix.sign, x8, xtw, B, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
            else if (wr && B > nww) k4_mix_in_ww<<<(B + MCW - 1) / MCW * 2, 128, 0, s>>>(hs, h.hcn, hn, h.mix.sign, x8, xtw, B);
            else if (wr && B > mi2) k4_mix_in_w<2><<<B * (K4 / 1024), 128, 0, s>>>(hs, h.hcn, hn, h.mix.sign, x8, xtw);
            else if (wr) k4_mix_in_w<1><<<B * (K4 / 512), 128, 0, s>>>(hs, h.hcn, hn, h.mix.sign, x8, xtw);
            else if (grp && wb == 1) k4_mix_in_g<1><<<B * 2, K4 / 16, 0, s>>>(hs, h.hcn, hn, h.mix.sign, x8, xtg, inj, yout, nullptr, nullptr, nullptr, nullptr);
            else if (grp && wb == 2) k4_mix_in_g<2><<<B * 2, K4 / 16, 0, s>>>(hs, h.hcn, hn, h.mix.sign, x8, xtg, inj, yd, wsel, loc, ysh, sgw);
            else if (grp) k4_mix_in_g<0><<<B * 2, K4 / 16, 0, s>>>(hs, h.hcn, hn, h.mix.sign, x8, xtg, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
            else if (wide_norm) { k4_mix_norm<<<B * nHC, nH / 4, 0, s>>>(hs, h.hcn, hn);
                             k4_mix_emit<<<B, K4 / EQ(K4), 0, s>>>(hn, h.mix.sign, x8, xt); }
            else k4_mix_in<<<B, K4 / EQ(K4), 0, s>>>(hs, h.hcn, hn, h.mix.sign, x8, xt); });
        if (calf && n_mix) cal_x(n_mix, x8, xt, B, h.mix.K);
        run("gate: down product", [&] { if (wr) mmg(h.mix, x8, xtw, ymix, MIXN, K4 / 512, XTW); else if (grp) mmg(h.mix, x8, xtg, ymix, MIXN); else mm(h.mix, x8, xt, ymix, MIXN); });
        // A few columns: a set of blocks a column, as a step has. Eight columns in one block is eight times the work in
        // the same threads, and the stage is waited for, not computed: 827 us of a step's profile, 1,538 of a chunk's.
        // Blocks of sixteen outputs up to three columns (384 blocks): beyond that they outnumber what the card runs at
        // once and the wider blocks are quicker - four and five columns 4.46 and 4.87 ms a launch against 4.34 and 4.69.
        run("gate: up and mix", [&] { float *const ij = inject ? inj : nullptr;
            if (B <= 3)      k4_mix_un<1><<<B * (nH / 16), 128, 0, s>>>(ymix, hn, h.mixw, xf, ij, B);
            else if (B <= 6) k4_mix_un<2><<<(B + 1) / 2 * (nH / 16), 128, 0, s>>>(ymix, hn, h.mixw, xf, ij, B);
            else if (B <= 8 && mixun8 == 2) k4_mix_un<2><<<(B + 1) / 2 * (nH / 16), 128, 0, s>>>(ymix, hn, h.mixw, xf, ij, B);   // Q4_MIXUN8: columns a block at 7 and 8 (2, 4 or 8)
            else if (B <= 8 && mixun8 == 4) k4_mix_un<4><<<(B + 3) / 4 * (nH / 16), 128, 0, s>>>(ymix, hn, h.mixw, xf, ij, B);
            else if (B <= 8) k4_mix_un<8><<<nH / 16, 128, 0, s>>>(ymix, hn, h.mixw, xf, ij, B);
            else if (B <= mixunw && !wf && (B > 16 ? mixun32 : mixun16) == 2) k4_mix_un<2><<<(B + 1) / 2 * (nH / 16), 128, 0, s>>>(ymix, hn, h.mixw, xf, ij, B);   // Q4_MIXUN16, Q4_MIXUN32: the narrow form at 9 to 16 and from there to mixunw
            else if (B <= mixunw && !wf && (B > 16 ? mixun32 : mixun16) == 4) k4_mix_un<4><<<(B + 3) / 4 * (nH / 16), 128, 0, s>>>(ymix, hn, h.mixw, xf, ij, B);
            else if (B <= mixunw && !wf && (B > 16 ? mixun32 : mixun16) == 8) k4_mix_un<8><<<(B + 7) / 8 * (nH / 16), 128, 0, s>>>(ymix, hn, h.mixw, xf, ij, B);
            else { k4_mix_act<<<B, nR / 4, 0, s>>>(ymix, mixa, ij);
                if (wf) k4_mix_ux<4, 4><<<(B + 31) / 32 * (nH / 64), 512, 32 * nHC * 64 * 4, s>>>(mixa, hs, hinv, h.hcn, h.mixw, xf, B);
                else if (B > 64) k4_mix_uw<8, 2><<<(B + 63) / 64 * (nH / 32), 256, 8 * 2 * nHC * 32 * 16, s>>>(mixa, hn, h.mixw, xf, B);
                else        k4_mix_uw<8, 1><<<(B + 63) / 64 * (nH / 16), 128, 8 * nHC * 32 * 16, s>>>(mixa, hn, h.mixw, xf, B); } });
        }
        if (route && !x8o) router(*route);
        if (sdbuf) {                                         // Q4_SELDUMP
            const int li = route ? (int)(route - L) : -1;
            if (route) { CK(cudaStreamWaitEvent(s, routed)); seld(rl, 1, li); if (li + 1 < nL) seld_guess(xf, L[li + 1], 2, li + 1); }
            else for (int i = 0; i < nL; ++i) if (&L[i].a == &h) { seld_guess(xf, L[i], 0, i); break; }
        }
        run("gate: round", [&] { if (wf) k4_emit_ww<nH><<<(B + 1) / 2, 128, 0, s>>>(xf, nH, next_sign, route && x8o ? x8o : x8, route && x8o ? xtwo : xtw, B);
                                 else if (wrot()) k4_emit_w<nH><<<B * (nH / 512), 128, 0, s>>>(xf, nH, next_sign, x8, xtw);
                                 else k4_emit<nH><<<B, nH / EQ(nH), 0, s>>>(xf, nH, next_sign, x8, xt); });
        if (calf && n_x) cal_x(n_x, x8, xt, B, nH);
    }
    // One token for every stream. The positions and the tokens live on the device, so the step is the same chain of
    // kernels every time and is captured as a graph.
    cudaGraphExec_t graph = nullptr;
    // A second stream carries the stages that do not feed the next one on the main chain (the router beside the
    // rounding of x, the shared expert beside the routed ones); events order the two. Captured, they become
    // branches of the graph.
    float *dtap = nullptr; int taps[8] = {0}, ntap = 0; const int *tlive = nullptr; int twin = 0;   // tlive, twin: k4_tap's live and N
    // Called while a launch is captured, right after the last tap is written: the drafter's absorb hangs its
    // branch of the graph here, beside the target's last layers and head.
    void (*tap_hook)(void *) = nullptr; void *tap_arg = nullptr;
    int tapshift = getenv("Q4_TAPSHIFT") ? atoi(getenv("Q4_TAPSHIFT")) : 0;   // an experiment: the taps a layer later or earlier
    // k4_gdn_lazy for every chunk launch: float state and one sub-slot. A segment commits unless chunk_draft says
    // its columns are guesses; np is how many columns of that sequence's last draft launch held.
    // The state in groups of sixteen positions (q4_gdn16.cuh); Q4_G16=0: position by position. A slot's state, its log and
    // where the state stands lie together, gdn_words() of them. Q4_G16CL: the widest launch in one kernel (k4_g16_cl4).
    bool g16 = sizeof(Sty) == 4 && mslot == 1 && (!getenv("Q4_G16") || atoi(getenv("Q4_G16"))); int g16cl = getenv("Q4_G16CL") ? atoi(getenv("Q4_G16CL")) : 8;
    bool g16st = !getenv("Q4_G16ST") || atoi(getenv("Q4_G16ST"));
    int g16fw = getenv("Q4_G16FW") ? atoi(getenv("Q4_G16FW")) : 8;   // launches up to this many columns (eight at most) walk the new positions only, a kernel a width
    int outround = getenv("Q4_OUTR") ? atoi(getenv("Q4_OUTR")) : 1; bool gdnr() const { return wfu() && outround; }   // a wide launch: the output's norm in the rounding after it
    int g16wc = getenv("Q4_G16WC") ? atoi(getenv("Q4_G16WC")) : 2; bool g16rg = !getenv("Q4_G16RG") || atoi(getenv("Q4_G16RG")); float *g16t = nullptr;   // a wide launch in two kernels
    GSeg *g16s = nullptr; int2 *g16i = nullptr; GPack *g16p = nullptr; GCoef *g16c = nullptr; Sty *g16S = nullptr;
    size_t gdn_words() const { return g16 ? (size_t)gSW : (size_t)mslot * gVH * gLD * gLD; }
    bool lazy = sizeof(Sty) == 4 && mslot == 1 && !getenv("Q4_NOLAZY"); Pend *pendd = nullptr, *hpend = nullptr; int lanes = 1, lpar[64] = {0};   // lanes: how many sequences may have guesses pending at once, set before load
    void seg_rows(int col0, const int *t, int n, int p1, int p2) {   // chunk_seg's rows, when it left them (rows_later)
        for (int i = 0; i < n; ++i) { rows_put(col0 + i, t[i], p1, p2); p2 = p1; p1 = t[i]; }
    }
    void chunk_draft(int seg, int np, bool commit = false, int lane = 0) { if ((unsigned)lane >= 64) { fprintf(stderr, "lane %d: room for 64\n", lane); exit(1); } lpar[lane] ^= 1; hpend[seg] = Pend{np, lpar[lane], commit ? 1 : 0, lane}; }
    cudaStream_t s0 = nullptr, s2 = nullptr, s3 = nullptr; std::vector<cudaEvent_t> evs; size_t evn = 0;
    // Q4_WARM: blocks a warm launch, 0 for none. Q4_WARMN: how many layers ahead.
    // Sixteen blocks, measured: four is far too few to cover the bytes before the layer wants them and the join at
    // the end waits for the stream, which costs more than three times the step; above twenty-four the warm takes
    // multiprocessors away from the compute it is meant to serve. Sixteen is 3.6 % with the step varying 0.2 %.
    // At a 2.38 ms step the balance moved: 8 / 12 / 16 / 20 / 24 / 28 / 32 blocks 2.683 / 2.476 / 2.385 / 2.380 /
    // 2.369 / 2.407 / 2.442 ms (24 against 16 alternated three times, 15 us each time): twenty-four.
    int warm = getenv("Q4_WARM") ? atoi(getenv("Q4_WARM")) : 24, warmn = getenv("Q4_WARMN") ? atoi(getenv("Q4_WARMN")) : 1;
    float *wsink = nullptr;
    // Q4_WARMX: blocks a job for the routed experts of THIS layer, from the router's own list. Measured and off: the
    // gap between the choice and the down product is not enough, and the warm only contends - 4,339 us off against
    // 4,355 to 4,418 us on, at one to eight blocks a job.
    int warmx = getenv("Q4_WARMX") ? atoi(getenv("Q4_WARMX")) : 0;
    // Q4_WARMG: the same, but a layer early and from the PREVIOUS token's choice, which is a guess. A wrong guess reads
    // bytes nobody wants, and since the card is using 15 % of its bandwidth that costs almost nothing, while a right
    // one covers the 12 MB a layer that the honest warm cannot reach. Reads only either way, so it cannot change an
    // answer. The snapshot starts zeroed, so the first token warms expert 0 rather than wherever garbage points.
    int warmg = getenv("Q4_WARMG") ? atoi(getenv("Q4_WARMG")) : 0;
    XJob *jsnap = nullptr;
    void warm_x(const QT &M, int N, const XJob *jobs) {
        if (!M.T || !warmx || s3 == s0) return;
        const size_t per = (size_t)(N / 16) * (M.K / 512) * (M.code + 4) * 512;
        k4_warm_x<<<J * warmx, 256, 0, s3>>>(M.T, jobs, njobs, per, warmx, wsink);
    }
    // Q4_WARMH: the next layer's two residual gates as well - a megabyte of tiles and four of bf16 rows each.
    // Measured and off: 4,135 us without, 4,265 with. The gate's stages wait on their own chain, not on these bytes.
    uint16_t *mixtmp = nullptr; uint2 *mixa = nullptr;
    bool mixdn = !getenv("Q4_MIXDN") || atoi(getenv("Q4_MIXDN")); float *mpart = nullptr;
    int warmh = getenv("Q4_WARMH") ? atoi(getenv("Q4_WARMH")) : 0;
    // Q4_WARMP: the warm launches wait for the place in the main chain that is a few stages before the bytes are
    // wanted. Without it the warm stream depends on nothing but itself: it runs through the forty layers at its own
    // speed, and how far ahead of the compute it is - too far and the layer's own traffic has pushed the bytes out
    // again - is an accident of how slow the warm kernel is. Bits: 1 the layer's in product (asked at the layer's
    // start), 2 its out product and 4 its second gate (asked before the in product), 8 the shared expert and 16
    // the next layer's first gate (asked before the second gate).
    // Measured, one stream: no warm 3,536 us a step; the unpaced warm 3,422 with the old kernel and 3,731 with the
    // fast one (it ran ahead); paced 3,426, of which the in product alone is 3,442 - the other products do not wait
    // for their bytes. What pacing buys is the chunks: with it a chunk of one to eight columns is 0.05 to 0.17 ms
    // shorter warm than not, where the unpaced warm made a chunk of eight longer (Q4_WARMC is 8 for that reason).
    int warmp = getenv("Q4_WARMP") ? atoi(getenv("Q4_WARMP")) : 31;
    void pace() { CK(cudaStreamWaitEvent(s3, mark(s0))); }
    void warm_gate(const Hyper &h) { warm_one(h.mix); warm_raw(h.mixw, (size_t)K4 * nR * 2); }
    void warm_raw(const void *p, size_t bytes) { if (p) k4_warm<<<warm, 256, 0, s3>>>((const uint4 *)p, bytes / 16, wsink); }
    void warm_one(const QT &M) {
        if (!M.T) return;
        const size_t bytes = (size_t)(M.N / 16) * (M.K / 512) * 512 * (M.code + 4);
        k4_warm<<<warm, 256, 0, s3>>>((const uint4 *)M.T, bytes / 16, wsink);
    }
    cudaEvent_t mark(cudaStream_t on) { if (evn == evs.size()) { cudaEvent_t e; CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming)); evs.push_back(e); } CK(cudaEventRecord(evs[evn], on)); return evs[evn++]; }
    bool forked() const { return s2 != s0; }
    void side_after_main() { if (forked()) CK(cudaStreamWaitEvent(s2, mark(s0))); }
    void main_after(cudaEvent_t e) { if (forked()) CK(cudaStreamWaitEvent(s0, e)); }
    cudaEvent_t side_mark() { return forked() ? mark(s2) : nullptr; }
    template <class Fn> void side(Fn fn) { s = s2; fn(); s = s0; }
    void capture() {
        cudaGraph_t g;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        step([](int) {});
        CK(cudaStreamEndCapture(s, &g)); pdl_edges(g); CK(cudaGraphInstantiate(&graph, g, 0)); CK(cudaGraphDestroy(g));
    }
    // Set slot 0 up for a plain step at `pos` carrying `t` after `p1` (and `p2` before that). A drafted launch leaves
    // the engine's own position and history pointing past the accepted token, because the chunk's last column is not
    // where the sequence actually stopped; this puts them back so the step path and the chunk path can be mixed at
    // will. Which matters because a one-column chunk costs 18 % more than a step, so a launch with nothing to guess
    // must be a step and not a narrow chunk if drafting is never to lose.
    void step_at(int pos, int t, int p1, int p2) {
        CK(cudaMemcpyAsync(ctl, &t, 4, cudaMemcpyHostToDevice, this->s));   // ctl forces the token; tok is k4_begin's output
        CK(cudaMemcpyAsync(posd, &pos, 4, cudaMemcpyHostToDevice, this->s));
        const int h2[2] = {p1, p1 == tEOS ? tEOS : p2};
        CK(cudaMemcpyAsync(hist, h2, 8, cudaMemcpyHostToDevice, this->s));
        const int go = 0; CK(cudaMemcpyAsync(hold, &go, 4, cudaMemcpyHostToDevice, this->s));
        if (hostrows) rows_put(0, t, p1, p2);
    }
    template <class Fn> void step(Fn after_layer) {
        evn = 0;
        k4_begin<<<(B + 255) / 256, 256, 0, s>>>(ctl, pick, tok, B);
        layers(after_layer, nullptr);
        run("head product", [&] { if (toph()) head_top(x8, xtw, tops); else pm(head, logits, nV); });
        run("argmax", [&] { if (sampled) draw(B, nullptr, nullptr, pick); else if (toph()) k_argmax_only<<<B, 1024, 0, s>>>(tops, nV / 16, pick); else k4_argmax<<<B, 1024, 0, s>>>(logits, pick); });
        k4_advance<<<(B + 255) / 256, 256, 0, s>>>(posd, hold, B);
    }
    // One chunk: the columns and segments of hcol / hseg (chunk_clear, chunk_seg), for the count of configure().
    // heads: the pick after each of the first `heads` columns (a multiple of 8, or all) goes to hpick, and that of a
    // sequence's last column becomes its next token if the segment asks for it.
    static constexpr int LAST = -1;                          // heads: one, for the last column of segment 0
    void chunk(int heads) {
        const bool lastc = heads == LAST; if (lastc) { if (!wrot() || slw()) { fprintf(stderr, "a launch of %d columns cannot pick after its last\n", B); exit(1); } heads = 1; }
        const bool with_head = heads > 0; if (heads > B) heads = B;
        evn = 0;
        if (cin_k) k4_cin<<<(std::max(B, csegs) + 255) / 256, 256, 0, s>>>(hcol_d, hseg_d, lazy ? hpend_d : nullptr, ccol, cseg, pendd, B, csegs);
        else {
            CK(cudaMemcpyAsync(ccol, hcol, B * sizeof(Col), cudaMemcpyHostToDevice, s)); CK(cudaMemcpyAsync(cseg, hseg, csegs * sizeof(Seg), cudaMemcpyHostToDevice, s));
            if (lazy) CK(cudaMemcpyAsync(pendd, hpend, csegs * sizeof(Pend), cudaMemcpyHostToDevice, s));
        }
        k4_cbegin<<<(B + 255) / 256, 256, 0, s>>>(ccol, tok, B);
        few_limits(csegs);
        stamp_begin();
        stateonly = !with_head && !calf && exit_at <= 0 && !getenv("Q4_WHOLE") && !keep_hs;
        layers([](int) {}, ccol);
        stateonly = false;
        if (lastc) k4_lastcol<<<1, std::max(head.K / 16, XTW), 0, s>>>(cseg, x8, xtw, head.K);
        const bool lastm = with_head && !lastc && picks; if (lastm) k4_lastcols<<<csegs + 1, std::max(head.K / 16, XTW), 0, s>>>(cseg, ccol, pcol, x8, xtw, head.K, csegs, heads);
        if (with_head) {
            run("head product", [&] { if (toph()) head_top(x8, xtw, tops, (heads + 7) / 8 * 8, 0, nullptr, 0, topn); else pm(head, logits, nV, (heads + 7) / 8 * 8); });
            run("argmax", [&] { if (sampled) draw(heads, lastm ? pcol : ccol, lastc ? cseg : nullptr, cpick); else if (toph()) k_argmax_only<<<heads, 1024, 0, s>>>(tops, nV / 16, cpick); else k4_argmax<<<heads, 1024, 0, s>>>(logits, cpick); });
            if (cin_k) k4_cout<<<(heads + 255) / 256, 256, 0, s>>>(cpick, hpick_d, heads);
            else CK(cudaMemcpyAsync(hpick, cpick, heads * sizeof(int), cudaMemcpyDeviceToHost, s));
        }
        if (lastc) k4_cdone_last<<<1, csegs, 0, s>>>(cseg, ccol, cpick, pick, posd, hist);
        else k4_cdone<<<1, csegs, 0, s>>>(cseg, ccol, cpick, pick, posd, hist, heads);
    }
    cudaGraphExec_t capture_chunk(int heads) {
        cudaGraph_t g; cudaGraphExec_t x;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        chunk(heads);
        CK(cudaStreamEndCapture(s, &g)); pdl_edges(g, 1, B); CK(cudaGraphInstantiate(&x, g, 0)); CK(cudaGraphDestroy(g));
        return x;
    }
    // Q4_EXIT: stop after this many layers and put the head on what the residual stream holds there. The weights for
    // it already exist - it is the model's own head on a shallower state - so this costs nothing to try and answers a
    // question worth answering: how often a fraction of the depth picks the same token as all of it. That fraction is
    // what a draft from the model itself would cost, and the agreement is what it would be worth.
    int exit_at = getenv("Q4_EXIT") ? atoi(getenv("Q4_EXIT")) : 0;
    // A launch whose picks nobody reads (a prompt's) needs of the last layer only what later positions read: its keys and
    // values, or its state. Nothing after that is computed. Q4_WHOLE=1: everything. keep_hs: everything too, because
    // something reads every column's last residual streams afterwards (the MTP head, q4_mtp.cuh).
    bool stateonly = false, keep_hs = false;
    template <class Fn> void layers(Fn after_layer, const Col *cc) {
        const int sw = cc && x8k ? slw() : 0, ns = sw ? B / sw : 1; const Whole W = whole(cc);
        if (!sw && B > narrow) { fprintf(stderr, "a launch of %d columns does not go in slices of %d\n", B, slice); exit(1); }
        if (sw) {                                            // a plan a slice, in order: each says where the next one's groups start
            k4_slices<<<(B + 255) / 256, 256, 0, s>>>(cc, cseg, pendd, ccs, csk, pdk, B, csegs, sw);
            for (int k = 0; k < ns; ++k) k4_g16_plan<<<1, 32, 0, s>>>(csk + k * csegs, pdk + k * csegs, nullptr, g16s + k * csegs, g16i + k * gdn_room(sw, csegs), (float *)g16S, csegs, gdn_room(sw, csegs));
        }
        const int g16n = cc ? csegs : B;
        if (g16 && (g16n > gseg || gdn_room(sw ? sw : B, g16n) > gmax)) { fprintf(stderr, "a launch of %d columns in %d segments: more than segcap has room for\n", B, g16n); exit(2); }
        if (g16 && !sw) k4_g16_plan<<<1, 32, 0, s>>>(cseg, pendd, cc ? nullptr : posd, g16s, g16i, (float *)g16S, g16n, gdn_room(B, g16n));
        const int *pos = posd;
        const int nLuse = exit_at > 0 && exit_at < nL ? exit_at : nL;
        // Only for a single column. A chunk already has work for the whole card, so there the warm only contends:
        // measured, a chunk of eight columns goes 9.878 -> 10.242 ms with it on. A step has the card half idle.
        const bool warming = (warm > 0 || warmx > 0 || warmg > 0) && s3 != s0 && (!cc || B <= warmc);
        if (warming) CK(cudaStreamWaitEvent(s3, mark(s0)));
        fuse = gate_grp && !calf && !prof && !nofuse;
        bool owed = false;                                   // the MLP's write-back is still to be done, by the next gate
        run("embed", [&] { k4_embed<<<B, 256, 0, s>>>(embed, tok, hs, hsw(), cc ? nullptr : pos, cc); });
        const bool pp = sw && own.size() && !prof && !calf;
        for (int i = 0; i < nLuse; ++i) {
            if (warmp && warm > 0 && warming && (warmp & 1)) { pace(); warm_one(L[i].in); }
            if (!warmp && warm > 0 && warming && i + warmn < nLuse) {  // the next layer's weights, while this one computes
                Lay &w = L[i + warmn];
                warm_one(w.in); warm_one(w.out); warm_one(w.sgu); warm_one(w.sdown);
                if (warmh) { warm_one(w.a.mix); warm_raw(w.a.mixw, (size_t)K4 * nR * 2); warm_one(w.m.mix); warm_raw(w.m.mixw, (size_t)K4 * nR * 2); }
            }
            if (warmg > 0 && warming && jsnap && i + 1 < nLuse) {   // and its experts, guessed from the token before
                Lay &w = L[i + 1];
                const XJob *g = jsnap + (size_t)(i + 1) * J;
                const size_t pg = (size_t)(2 * mI / 16) * (w.egu.K / 512) * (w.egu.code + 4) * 512;
                const size_t pd = (size_t)(nH / 16) * (w.edown.K / 512) * (w.edown.code + 4) * 512;
                k4_warm_x<<<J * warmg, 256, 0, s3>>>(w.egu.T, g, njobs, pg, warmg, wsink);
                k4_warm_x<<<J * warmg, 256, 0, s3>>>(w.edown.T, g, njobs, pd, warmg, wsink);
            }
            Lay &l = L[i];
            if (i == pLAYER) {
                run("n-gram: rows", [&] { if (hostrows) k4_ple_mail<<<B, nH / 4, 0, s>>>(mail_dev, f32tab, plekv.sign, x8, xt, cc ? cgate : rgate, cc ? cctr : rctr);
                    else k4_ple_rows<<<B, nH / 4, 0, s>>>(tok, hist, pmult, psizes, poffs, table_dev, f32tab, plekv.sign, x8, xt, cc); });
                        if (calf) cal_x("ple.kv", x8, xt, B, nH);
                run("n-gram: product", [&] { mm(plekv, x8, xt, ykv, 5 * nH); });
                if (!cc && ple4) run("n-gram: gate", [&] { k4_ple_fin4<false><<<B * 4, K4 / EQ(K4) / 4, 0, s>>>(ykv, hs, pnkey, pnquery, pnconv, pconvw, pring, pslot, pos, nullptr, nullptr); });
                else if (!cc) run("n-gram: gate", [&] { k4_ple_fin<<<B, K4 / EQ(K4), 0, s>>>(ykv, hs, pnkey, pnquery, pnconv, pconvw, pring, pslot, pos); });
                else run("n-gram: gate", [&] {
                    if (ple4) k4_ple_fin4<true><<<B * 4, K4 / EQ(K4) / 4, 0, s>>>(ykv, hs, pnkey, pnquery, pnconv, pconvw, pring, pslot, nullptr, pgv, pgn, hsw());
                    else k4_ple_fin_a<<<B, K4 / EQ(K4), 0, s>>>(ykv, hs, pnkey, pnquery, pnconv, pgv, pgn);
                    k4_ple_fin_b<<<B, 1024, 0, s>>>(pgv, pgn, hs, pconvw, pring, cc, pslot, hsw());
                    k4_ple_ring<<<B, 1024, 0, s>>>(pgn, pring, cc, pslot); });
            }
            char cn[6][64];                                  // the names of this layer's records
            if (calf) { const char *k = l.delta ? "in" : "qkv", *o = l.delta ? "out" : "o";
                snprintf(cn[0], 64, "L%d.a.mix", i); snprintf(cn[1], 64, "L%d.%s", i, k); snprintf(cn[2], 64, "L%d.%s", i, o);
                snprintf(cn[3], 64, "L%d.m.mix", i); snprintf(cn[4], 64, "L%d.gu", i); snprintf(cn[5], 64, "L%d", i); }
            bool ended = false;
            if (pp) { const cudaEvent_t e = mark(s); for (Own &o : own) CK(cudaStreamWaitEvent(o.sp, e)); }
            for (int sk = 0; sk < ns; ++sk) {
            if (pp) lane_to(sk % (int)(own.size() + 1));
            const auto after = [&] { if (pp && sk) CK(cudaStreamWaitEvent(s, pev)); };   // what the slice before leaves to this one
            const auto left = [&] { if (pp) pev = mark(s); };
            if (sw) cc = to_slice(W, sk, sw);
            gate(l.a, l.in.sign, true, nullptr, calf ? cn[0] : nullptr, calf ? cn[1] : nullptr, owed ? 2 : 0);
            // The drafter reads the target here: "the hidden state after layer t" of a model whose residual is four
            // streams wide is the mixed, nH-wide vector ENTERING layer t + 1 - what its attention side is given.
            for (int t = 0; t < ntap; ++t)
                if (taps[t] + 1 + tapshift == i) { if (tlive && W.B > twin) k4_tap<<<B, 256, 0, s>>>(hs, xf, dtap + (size_t)t * twin * nH, B, 1, tlive, sk * sw, twin); else k4_tap<<<B, 256, 0, s>>>(hs, xf, dtap + ((size_t)t * W.B + (size_t)sk * sw) * nH, B, 1); }
            if (tap_hook && ntap && pp && sk + 1 == ns) for (int t = 0, last = 0; t < ntap; ++t) { last = std::max(last, taps[t] + 1 + tapshift); if (t + 1 == ntap && i == last) for (Own &o : own) CK(cudaStreamWaitEvent(s, mark(o.sp))); }   // every slice has written its taps
            if (tap_hook && ntap && sk + 1 == ns) { if (sw) back_to(W); int last = 0; for (int t = 0; t < ntap; ++t) last = std::max(last, taps[t] + 1 + tapshift); if (i == last) tap_hook(tap_arg); if (sw) to_slice(W, sk, sw); }
            if (warmp && warm > 0 && warming && (warmp & 6)) { pace(); if (warmp & 2) warm_one(l.out); if (warmp & 4) warm_gate(l.m); }
            if (l.delta) {
                run("deltanet: in product", [&] { pm(l.in, proj, gNIN); });
                after(); const bool cin = cc && !lean_off, ringin = cin && B <= rslot - 3;
                const bool g16f = g16 && !calf && g16cl && B <= (cc ? g16cl : 8 * g16n) && (!cc || cin);   // convolution, state and norm in one kernel
                const bool fcs = !g16 && !cc && cs4 && st4 && !calf;
                // A chunk's DeltaNet in one kernel (k4_gdn_cl4) up to Q4_CL4 columns; 0: conv, state, norm apart.
                const bool fcl = !g16 && cc && cin && lazy && lazyr == 32 && !calf && !xskip && B <= cl4max;
                if (fcl) run("deltanet: conv and state (chunk)", [&] {
                    k4_gdn_cl4<<<csegs * gVH * 4, gLD, 0, s>>>(proj, gNIN, l.convw, l.ring, rslot, l.a_log, l.dt_bias, (float *)l.S, l.gnorm, gout, cc, cseg, l.lg, pendd, ringin ? 1 : 0);
                    if (!ringin) k4_gdn_ring<<<B * gCV, Q4_CVT, 0, s>>>(proj, gNIN, l.ring, cc, rslot); });
                if (g16f) run("deltanet: one kernel", [&] {
                    const auto one = [&](auto nc) { k4_g16_cl4<decltype(nc)::value><<<g16n * gVH * 4, 128, 0, s>>>(proj, gNIN, l.convw, l.ring, rslot, l.a_log, l.dt_bias, (float *)l.S, l.gnorm, gout, g16s, !cc || ringin ? 1 : 0); };
                    const auto few = [&](auto nc) { k4_g16_few<decltype(nc)::value><<<g16n * gVH * 4, 128, 0, s>>>(proj, gNIN, l.convw, l.ring, rslot, l.a_log, l.dt_bias, (float *)l.S, l.gnorm, gout, g16s, !cc || ringin ? 1 : 0); };
                    if (!cc || B == 1) { if (g16st) k4_g16_step<<<g16n * gVH * 4, 128, 0, s>>>(proj, gNIN, l.convw, l.ring, rslot, l.a_log, l.dt_bias, (float *)l.S, l.gnorm, gout, g16s, !cc || ringin ? 1 : 0); else one(std::integral_constant<int, 1>()); } else if (B <= std::min(8, g16fw)) { switch (B) { case 2: few(std::integral_constant<int, 2>()); break; case 3: few(std::integral_constant<int, 3>()); break; case 4: few(std::integral_constant<int, 4>()); break; case 5: few(std::integral_constant<int, 5>()); break; case 6: few(std::integral_constant<int, 6>()); break; case 7: few(std::integral_constant<int, 7>()); break; default: few(std::integral_constant<int, 8>()); } } else if (B <= 4) one(std::integral_constant<int, 4>()); else one(std::integral_constant<int, 8>());
                    if (cc && !ringin) k4_gdn_ring<<<B * gCV, Q4_CVT, 0, s>>>(proj, gNIN, l.ring, cc, rslot); });
                const bool g16w = g16 && g16wc && !g16f && !calf && cin && !ringin;
                if (g16w) { run("deltanet: conv and packets", [&] { k4_g16_prepc<<<gdn_room(B, g16n) * gKH, 128, 0, s>>>(proj, gNIN, l.convw, l.ring, rslot, l.a_log, l.dt_bias, (float *)l.S, g16s, g16i, g16p, g16c, g16t); });
                    if (g16wc == 2) { run("deltanet: conv v", [&] { k4_g16_convv<<<(B + CVW - 1) / CVW * (gVH / 2), 256, 0, s>>>(proj, gNIN, l.convw, l.ring, qkv, cc, rslot, B); });
                        run("deltanet: walk", [&] { k4_g16_state<true><<<g16n * gVH * 4, 128, 0, s>>>(qkv, qkn, meta, (float *)l.S, gout, g16s, g16p, g16c, g16t); });
                        if (!gdnr()) run("deltanet: output norm", [&] { k4_gdn_fin<<<B * gVH, gLD, 0, s>>>(proj, gNIN, l.gnorm, gout, cc); }); }
                    else run("deltanet: walk and norm", [&] { k4_g16_walkc<<<g16n * gVH * 4, 128, 0, s>>>(proj, gNIN, l.convw, l.ring, rslot, (float *)l.S, l.gnorm, gout, g16s, g16p, g16c, g16t); });
                    run("deltanet: ring", [&] { if (g16rg) k4_g16_ring<<<g16n * gCV, Q4_CVT, 0, s>>>(proj, gNIN, l.ring, cseg, rslot); else k4_gdn_ring<<<B * gCV, Q4_CVT, 0, s>>>(proj, gNIN, l.ring, cc, rslot); }); }
                if (!fcs && !fcl && !g16f && !g16w) run("deltanet: conv", [&] { k4_gdn_conv<<<B * gCV, Q4_CVT, 0, s>>>(proj, gNIN, l.convw, l.ring, l.a_log, l.dt_bias, qkv, meta, pos, cc, rslot, cin ? qkn : nullptr, ringin);
                    if (cc && !ringin && g16 && g16rg) k4_g16_ring<<<g16n * gCV, Q4_CVT, 0, s>>>(proj, gNIN, l.ring, cseg, rslot); else if (cc && !ringin && !(xskip & 1)) k4_gdn_ring<<<B * gCV, Q4_CVT, 0, s>>>(proj, gNIN, l.ring, cc, rslot); });
                if (g16 && !g16f && !g16w) run("deltanet: state", [&] { if (!cin) k4_gdn_qk<<<B * gKH, gLD, 0, s>>>(qkv, qkn);
                    if (B <= 8 || !cc) k4_g16_state<false><<<g16n * gVH * 4, 128, 0, s>>>(qkv, qkn, meta, (float *)l.S, gout, g16s, g16p, g16c);   // more columns: the log could be written before a neighbour has read it
                    else { k4_g16_prep<<<gdn_room(B, g16n) * gKH, 128, 0, s>>>(qkn, meta, (float *)l.S, g16s, g16i, g16p, g16c); k4_g16_state<true><<<g16n * gVH * 4, 128, 0, s>>>(qkv, qkn, meta, (float *)l.S, gout, g16s, g16p, g16c); } });
                else if (!fcl && !g16) run("deltanet: state", [&] { if (cc) { if (!cin && !(xskip & 2)) k4_gdn_qk<<<B * gKH, gLD, 0, s>>>(qkv, qkn); if (lazy && lazyr == 16) k4_gdn_lazyr<16><<<csegs * gVH * (gLD / 16), 64, 0, s>>>(qkv, qkn, meta, l.S, gout, cseg, l.lg, pendd, mslot); else if (lazy && lazyr == 8) k4_gdn_lazyr<8><<<csegs * gVH * (gLD / 8), 32, 0, s>>>(qkv, qkn, meta, l.S, gout, cseg, l.lg, pendd, mslot); else if (lazy && lazyr && B > 64 && gdnl == 8) k4_gdn_lazyn<32, 8><<<csegs * gVH * 4, 256, 0, s>>>(qkv, qkn, meta, l.S, gout, cseg, l.lg, pendd, mslot); else if (lazy && lazyr) k4_gdn_lazyr<32><<<csegs * gVH * 4, gLD, 0, s>>>(qkv, qkn, meta, l.S, gout, cseg, l.lg, pendd, mslot); else if (lazy) k4_gdn_lazy<<<csegs * gVH * 4, gLD, 0, s>>>(qkv, qkn, meta, l.S, gout, cseg, l.lg, pendd, mslot); else if (mslot == 1) k4_gdn_seq<true><<<csegs * gVH, gLD, 0, s>>>(qkv, qkn, meta, l.S, gout, cseg, 1);
                                                             else k4_gdn_seq<false><<<csegs * gVH, gLD, 0, s>>>(qkv, qkn, meta, l.S, gout, cseg, mslot); }
                    else if (fcs && mslot == 1) k4_gdn_cs4<true><<<B * gVH * 4, gLD, 0, s>>>(proj, gNIN, l.convw, l.ring, rslot, l.a_log, l.dt_bias, l.S, l.gnorm, gout, pos, 1);
                    else if (fcs) k4_gdn_cs4<false><<<B * gVH * 4, gLD, 0, s>>>(proj, gNIN, l.convw, l.ring, rslot, l.a_log, l.dt_bias, l.S, l.gnorm, gout, pos, mslot);
                    else if (st4 && mslot == 1) k4_gdn_state4<true><<<B * gVH * 4, gLD, 0, s>>>(qkv, meta, proj, gNIN, l.S, l.gnorm, gout, pos, 1);
                    else if (st4) k4_gdn_state4<false><<<B * gVH * 4, gLD, 0, s>>>(qkv, meta, proj, gNIN, l.S, l.gnorm, gout, pos, mslot);
                    else if (mslot == 1) k4_gdn_state<true><<<B * gVH, gLD, 0, s>>>(qkv, meta, proj, gNIN, l.S, l.gnorm, gout, pos, 1);
                    else k4_gdn_state<false><<<B * gVH, gLD, 0, s>>>(qkv, meta, proj, gNIN, l.S, l.gnorm, gout, pos, mslot); });
                if (!fcl && !g16f && !g16w && (cc || g16) && !(xskip & 4)) run("deltanet: output norm", [&] { k4_gdn_fin<<<B * gVH, gLD, 0, s>>>(proj, gNIN, l.gnorm, gout, cc); });
                left(); if (stateonly && i + 1 == nLuse) { ended = true; continue; }
                run("out: round", [&] { if (g16w && g16wc == 2 && gdnr()) k4_gdn_round<<<B, 128, 0, s>>>(proj, gNIN, l.gnorm, gout, l.out.sign, x8, xtw);
                                        else if (wfu()) k4_emit_ww<gOUT><<<B, 128, 0, s>>>(gout, gOUT, l.out.sign, x8, xtw, B);
                                        else if (wrot()) k4_emit_w<gOUT><<<B * (gOUT / 512), 128, 0, s>>>(gout, gOUT, l.out.sign, x8, xtw);
                                        else k4_emit<gOUT><<<B, gOUT / EQ(gOUT), 0, s>>>(gout, gOUT, l.out.sign, x8, xt); });
                if (calf) cal_x(cn[2], x8, xt, B, gOUT);
            } else {
                run("attention: in product", [&] { pm(l.in, proj, aNQKV); });
                after(); run("attention: prepare", [&] { if (cc && B >= 64) k4_attn_prepw<<<B, 256, 0, s>>>(proj, aNQKV, l.q_norm, l.k_norm, l.iq_norm, invf, qn, l.Kc, l.Vc, l.Ks, l.Vs, iqb, l.IKraw, rm, cc);
                    else k4_attn_prep<<<B * aVEC, aTH, 0, s>>>(proj, aNQKV, l.q_norm, l.k_norm, l.iq_norm, l.ik_norm, invf, qn, l.Kc, l.Vc, l.Ks, l.Vs, iqb, l.IKraw, l.IG, pos, rm, ctx, cc, 0, aVEC, cc ? 1 : 0);
                    // The block keys are read only by the selection, which a context within the budget never runs:
                    // then a chunk's second launch (one block a column, 2.3 us a layer on the path) is left out.
                    if (cc && (ctx > aBUDGET || !bkskip)) k4_attn_prep<<<B, aTH, 0, s>>>(proj, aNQKV, l.q_norm, l.k_norm, l.iq_norm, l.ik_norm, invf, qn, l.Kc, l.Vc, l.Ks, l.Vs, iqb, l.IKraw, l.IG, pos, rm, ctx, cc, aVEC - 1, 1, 2); });
                left(); if (stateonly && i + 1 == nLuse) { ended = true; continue; }
                // The choice among finished blocks matters only past the budget: a context that fits keeps every key.
                if (ctx > aBUDGET && beyond) for (int c0 = 0; c0 < (cc ? B : 1); c0 += aSEL) {
                    const int n = cc ? std::min(B - c0, aSEL) : B; const Col *const c1 = cc ? cc + c0 : nullptr; const float *const ib = iqb + (size_t)c0 * aIH * aID; int *const al = alist + (size_t)c0 * aCAP;
                    run("attention: select", [&] {
                        const int pk = (ctx / aRATIO + 127) / 128;
                        if (n <= 16) k4_iscore<1><<<n * pk, 256, 0, s>>>(ib, l.IG, score, pos, rm, ctx, c1, n);
                        else         k4_iscore<64, ISG><<<(n + 63) / 64 * ((pk + ISG - 1) / ISG), 256, 65536, s>>>(ib, l.IG, score, pos, rm, ctx, c1, n);
                        k4_ichoose<<<n, 256, choose_bytes(ctx), s>>>(score, al, pos, ctx, c1); });
                }
                for (int c0 = 0; c0 < (cc ? B : 1); c0 += aSLICE) {   // steps go whole: a stream's slot is its index
                    const int n = cc ? std::min(B - c0, aSLICE) : B; const Col *const c1 = cc ? cc + c0 : nullptr;
                    const float *const pr = proj + (size_t)c0 * aNQKV; int *const al = alist + (size_t)c0 * aCAP;
                    run("attention: softmax", [&] { const int per = B > partw ? aGP : 1; k4_attn_mm<1><<<n * aKVH * ((anck(ctx) + per - 1) / per), aHD, 0, s>>>(qn + (size_t)c0 * aQH * aHD, l.Kc, l.Vc, l.Ks, l.Vs, al, aW, aMS, pos, rm, ctx, c1, per); });
                    run("attention: combine", [&] {
                        k4_attn_comb<<<n * aQH, aHD, (anck(ctx) * 3 + 8) * sizeof(float), s>>>(aW, aMS, pr, aNQKV, aout + (size_t)c0 * aOUT, pos, ctx, c1, B > partw ? aGP : 1); });
                }
                run("out: round", [&] { if (wfu()) k4_emit_ww<aOUT><<<B, 128, 0, s>>>(aout, aOUT, l.out.sign, x8, xtw, B);
                                        else if (wrot()) k4_emit_w<aOUT><<<B * (aOUT / 512), 128, 0, s>>>(aout, aOUT, l.out.sign, x8, xtw);
                                        else k4_emit<aOUT><<<B, aOUT / EQ(aOUT), 0, s>>>(aout, aOUT, l.out.sign, x8, xt); });
                if (calf) cal_x(cn[2], x8, xt, B, aOUT);
            }
            run("out product", [&] { pm(l.out, yout, nH); });
            if (!fuse && !wfu()) run("write back", [&] { if (wide && B > finw && w4) k4_write4<<<B, 128, 0, s>>>(hs, inj, yout, nH); else if (wide) k4_write<16><<<B * 16, 128, 0, s>>>(hs, inj, yout, nH);
                                               else      k4_write<1><<<B,     256, 0, s>>>(hs, inj, yout, nH); });
            if (warmp && warm > 0 && warming && (warmp & 24)) { pace(); if (warmp & 8) { warm_one(l.sgu); warm_one(l.sdown); } if ((warmp & 16) && i + 1 < nLuse) warm_gate(L[i + 1].a); }
            gate(l.m, l.sgu.sign, true, &l, calf ? cn[3] : nullptr, calf ? cn[4] : nullptr, fuse || wfu() ? 1 : 0);
            }
            if (pp) { lane_to(0); for (Own &o : own) CK(cudaStreamWaitEvent(s, mark(o.sp))); }
            if (sw) { back_to(W); cc = W.cc; }
            if (ended) { if (warming) CK(cudaStreamWaitEvent(s0, mark(s3))); return; }
            if (sw) { xmsw = true; router(l); xmsw = false; }
            side_after_main();
            side([&] {
                run("shared: gate+up product", [&] { pm(l.sgu, ysgu, 2 * mSI); });
                run("shared: activation", [&] { k4_act<mSI><<<B, mSI / 4, 0, s>>>(ysgu, 2 * mSI, l.sdown.sign, x8s, xts, nullptr, nullptr); });
                if (calf) { char nm[64]; snprintf(nm, 64, "L%d.sdown", i); cal_x(nm, x8s, xts, B, mSI); }
                run("shared: down product", [&] { mm(l.sdown, x8s, xts, ysh, nH); });
            });
            if (warmg > 0 && jsnap)                       // this layer's choice, for the next token to guess from
                CK(cudaMemcpyAsync(jsnap + (size_t)i * J, j1, (size_t)J * sizeof(XJob), cudaMemcpyDeviceToDevice, s));
            const cudaEvent_t shared_done = side_mark();
            main_after(routed);
            if (warmx && s3 != s0) {                         // the jobs are known now; the down weights are wanted later
                CK(cudaStreamWaitEvent(s3, routed ? routed : mark(s0)));
                warm_x(l.edown, nH, j2);
            }
            if (xgrp()) gx_sel = sel;
            const bool act = actin();
            run("experts: gate+up product", [&] { if (act) mx(l.egu, 2 * mI, x8, xtw, yg, j1, mI, nH / 512, XTW, 0, false, true); else if (wrot()) mx(l.egu, 2 * mI, x8, xtw, yg, j1, 2 * mI, nH / 512, XTW); else mx(l.egu, 2 * mI, x8, xt, yg, j1, 2 * mI); });
            const bool xg = gx_sel != nullptr;
            gx_sel = nullptr;
            run("experts: activation", [&] { if (act) k4_acted<mI><<<jcap(J) * 8, mI / 4, 0, s>>>(yg, mI, l.edown.sign, x8e, xte, j2, njobs); else k4_act<mI><<<jcap(J) * 8, mI / 4, 0, s>>>(yg, 2 * mI, l.edown.sign, x8e, xte, j2, njobs, xgrp() ? 1 : 0, xg && xmuse() ? (xmowed = false, xmask) : nullptr); });
            if (calf) cal_experts(cn[5], mI);
            run("experts: down product", [&] { mx(l.edown, nH, x8e, xte, yd, j2, nH, 1, 2, B <= 8, yhw()); });   // early: 32 columns lost 0.36 ms a launch with it
            main_after(shared_done);
            owed = (fuse || wfu()) && i + 1 != pLAYER;                  // the n-gram stage reads the streams before its layer's gate
            if (!owed) run("experts: sum and write back", [&] {
                if (wide && B > finw && w4) { if (hsw()) { if (yhw()) k4_moe_fin4<true, true><<<B, 128, 0, s>>>(yd, wsel, loc, ysh, sgw, inj, hs); else k4_moe_fin4<false, true><<<B, 128, 0, s>>>(yd, wsel, loc, ysh, sgw, inj, hs); } else if (yhw()) k4_moe_fin4<true><<<B, 128, 0, s>>>(yd, wsel, loc, ysh, sgw, inj, hs); else k4_moe_fin4<false><<<B, 128, 0, s>>>(yd, wsel, loc, ysh, sgw, inj, hs); } else if (wide) k4_moe_fin<16><<<B * 16, 128, 0, s>>>(yd, wsel, loc, ysh, sgw, inj, hs);
                else      k4_moe_fin<1><<<B,     256, 0, s>>>(yd, wsel, loc, ysh, sgw, inj, hs); });
            after_layer(i);
        }
        if (warming) CK(cudaStreamWaitEvent(s0, mark(s3)));   // joined once, so the capture closes
        gate(mixer, head.sign, false, nullptr, calf ? "mixer.mix" : nullptr, calf ? "head" : nullptr, owed ? 2 : 0);
    }
    // One attention layer of the main model's form on the streams in hs, the columns cc (q4_mtp.cuh: the MTP head's
    // layer, its own keys and values). The attention branch of layers() as a narrow chunk runs it, stage by stage the
    // same calls: no slices, no lanes, no taps, no warm stream, nothing owed to the next gate. B below widex, so the
    // streams are floats and every write-back is the layer's own.
    void mtp_layer(Lay &l, const Col *cc) {
        if (wfu() || B > narrow || !cc) { fprintf(stderr, "mtp_layer: %d columns are not a narrow chunk\n", B); exit(1); }
        const int *pos = posd;
        gate(l.a, l.in.sign, true, nullptr, nullptr, nullptr, 0);
        run("mtp: attention in product", [&] { pm(l.in, proj, aNQKV); });
        run("mtp: attention prepare", [&] { if (B >= 64) k4_attn_prepw<<<B, 256, 0, s>>>(proj, aNQKV, l.q_norm, l.k_norm, l.iq_norm, invf, qn, l.Kc, l.Vc, l.Ks, l.Vs, iqb, l.IKraw, rm, cc);
            else k4_attn_prep<<<B * aVEC, aTH, 0, s>>>(proj, aNQKV, l.q_norm, l.k_norm, l.iq_norm, l.ik_norm, invf, qn, l.Kc, l.Vc, l.Ks, l.Vs, iqb, l.IKraw, l.IG, pos, rm, ctx, cc, 0, aVEC, 1);
            if (ctx > aBUDGET || !bkskip) k4_attn_prep<<<B, aTH, 0, s>>>(proj, aNQKV, l.q_norm, l.k_norm, l.iq_norm, l.ik_norm, invf, qn, l.Kc, l.Vc, l.Ks, l.Vs, iqb, l.IKraw, l.IG, pos, rm, ctx, cc, aVEC - 1, 1, 2); });
        if (ctx > aBUDGET && beyond) for (int c0 = 0; c0 < B; c0 += aSEL) {
            const int n = std::min(B - c0, aSEL); const Col *const c1 = cc + c0; const float *const ib = iqb + (size_t)c0 * aIH * aID; int *const al = alist + (size_t)c0 * aCAP;
            run("mtp: attention select", [&] {
                const int pk = (ctx / aRATIO + 127) / 128;
                if (n <= 16) k4_iscore<1><<<n * pk, 256, 0, s>>>(ib, l.IG, score, pos, rm, ctx, c1, n);
                else         k4_iscore<64, ISG><<<(n + 63) / 64 * ((pk + ISG - 1) / ISG), 256, 65536, s>>>(ib, l.IG, score, pos, rm, ctx, c1, n);
                k4_ichoose<<<n, 256, choose_bytes(ctx), s>>>(score, al, pos, ctx, c1); });
        }
        for (int c0 = 0; c0 < B; c0 += aSLICE) {
            const int n = std::min(B - c0, aSLICE); const Col *const c1 = cc + c0;
            const float *const pr = proj + (size_t)c0 * aNQKV; int *const al = alist + (size_t)c0 * aCAP;
            run("mtp: attention softmax", [&] { const int per = B > partw ? aGP : 1; k4_attn_mm<1><<<n * aKVH * ((anck(ctx) + per - 1) / per), aHD, 0, s>>>(qn + (size_t)c0 * aQH * aHD, l.Kc, l.Vc, l.Ks, l.Vs, al, aW, aMS, pos, rm, ctx, c1, per); });
            run("mtp: attention combine", [&] { k4_attn_comb<<<n * aQH, aHD, (anck(ctx) * 3 + 8) * sizeof(float), s>>>(aW, aMS, pr, aNQKV, aout + (size_t)c0 * aOUT, pos, ctx, c1, B > partw ? aGP : 1); });
        }
        run("mtp: out round", [&] { if (wrot()) k4_emit_w<aOUT><<<B * (aOUT / 512), 128, 0, s>>>(aout, aOUT, l.out.sign, x8, xtw);
                                    else k4_emit<aOUT><<<B, aOUT / EQ(aOUT), 0, s>>>(aout, aOUT, l.out.sign, x8, xt); });
        run("mtp: out product", [&] { pm(l.out, yout, nH); });
        run("mtp: write back", [&] { if (wide && B > finw && w4) k4_write4<<<B, 128, 0, s>>>(hs, inj, yout, nH); else if (wide) k4_write<16><<<B * 16, 128, 0, s>>>(hs, inj, yout, nH);
                                     else      k4_write<1><<<B,     256, 0, s>>>(hs, inj, yout, nH); });
        gate(l.m, l.sgu.sign, true, &l, nullptr, nullptr, 0);
        side_after_main();
        side([&] {
            run("mtp: shared gate+up product", [&] { pm(l.sgu, ysgu, 2 * mSI); });
            run("mtp: shared activation", [&] { k4_act<mSI><<<B, mSI / 4, 0, s>>>(ysgu, 2 * mSI, l.sdown.sign, x8s, xts, nullptr, nullptr); });
            run("mtp: shared down product", [&] { mm(l.sdown, x8s, xts, ysh, nH); });
        });
        const cudaEvent_t shared_done = side_mark();
        main_after(routed);
        if (xgrp()) gx_sel = sel;
        const bool act = actin();
        run("mtp: experts gate+up product", [&] { if (act) mx(l.egu, 2 * mI, x8, xtw, yg, j1, mI, nH / 512, XTW, 0, false, true); else if (wrot()) mx(l.egu, 2 * mI, x8, xtw, yg, j1, 2 * mI, nH / 512, XTW); else mx(l.egu, 2 * mI, x8, xt, yg, j1, 2 * mI); });
        const bool xg = gx_sel != nullptr;
        gx_sel = nullptr;
        run("mtp: experts activation", [&] { if (act) k4_acted<mI><<<jcap(J) * 8, mI / 4, 0, s>>>(yg, mI, l.edown.sign, x8e, xte, j2, njobs); else k4_act<mI><<<jcap(J) * 8, mI / 4, 0, s>>>(yg, 2 * mI, l.edown.sign, x8e, xte, j2, njobs, xgrp() ? 1 : 0, xg && xmuse() ? (xmowed = false, xmask) : nullptr); });
        run("mtp: experts down product", [&] { mx(l.edown, nH, x8e, xte, yd, j2, nH, 1, 2, B <= 8, yhw()); });
        main_after(shared_done);
        run("mtp: experts sum and write back", [&] {
            if (wide && B > finw && w4) { if (yhw()) k4_moe_fin4<true><<<B, 128, 0, s>>>(yd, wsel, loc, ysh, sgw, inj, hs); else k4_moe_fin4<false><<<B, 128, 0, s>>>(yd, wsel, loc, ysh, sgw, inj, hs); } else if (wide) k4_moe_fin<16><<<B * 16, 128, 0, s>>>(yd, wsel, loc, ysh, sgw, inj, hs);
            else      k4_moe_fin<1><<<B,     256, 0, s>>>(yd, wsel, loc, ysh, sgw, inj, hs); });
    }
    // --bench: one stage launched R times in a row inside a captured graph, on the buffers the last step left. The
    // weights of one stage are in the cache after its first launch, so this is the stage's own latency - what it
    // costs when nothing has to come from memory - which the skip map (in place, with its memory) cannot separate.
    // It leaves the state of the model meaningless and is the last thing a run does.
    template <class Fn> void bench1(const char *name, Fn fn, int R = 400) {
        cudaGraph_t g; cudaGraphExec_t x;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < R; ++i) fn();
        CK(cudaStreamEndCapture(s, &g)); pdl_edges(g); CK(cudaGraphInstantiate(&x, g, 0)); CK(cudaGraphDestroy(g));
        double best = 1e30;
        for (int r = 0; r < 12; ++r) {
            CK(cudaStreamSynchronize(s));
            const auto a = std::chrono::steady_clock::now();
            CK(cudaGraphLaunch(x, s)); CK(cudaStreamSynchronize(s));
            best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / R);
        }
        printf("  bench %-28s %7.2f us a launch\n", name, best);
        CK(cudaGraphExecDestroy(x));
    }
    void bench() {
        if (B != 1) { printf("bench: one stream only\n"); return; }
        s = s0; int li = 2; while (!L[li].delta) ++li;
        Lay &l = L[li]; const Hyper &h = l.a;
        const auto once = [&](auto fn) { fn(); CK(cudaStreamSynchronize(s)); };
        bench1("empty kernel", [&] { k4_advance<<<1, 32, 0, s>>>(posd, hold, 0); });
        if (wrot()) { bench1("gate: norm", [&] { k4_mix_in_w<1><<<B * (K4 / 512), 128, 0, s>>>(hs, h.hcn, hn, h.mix.sign, x8, xtw); });
                      bench1("gate: down product", [&] { mmg(h.mix, x8, xtw, ymix, MIXN, K4 / 512, XTW); }); }
        bench1("gate: norm (one block a group)", [&] { k4_mix_in_g<0><<<B * 2, K4 / 16, 0, s>>>(hs, h.hcn, hn, h.mix.sign, x8, xtg, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr); });
        bench1("gate: down product (2 groups)", [&] { mmg(h.mix, x8, xtg, ymix, MIXN); });
        bench1("n-gram: gate", [&] { k4_ple_fin<<<B, K4 / EQ(K4), 0, s>>>(ykv, hs, pnkey, pnquery, pnconv, pconvw, pring, pslot, posd); });
        bench1("n-gram: gate (4 blocks)", [&] { k4_ple_fin4<false><<<B * 4, K4 / EQ(K4) / 4, 0, s>>>(ykv, hs, pnkey, pnquery, pnconv, pconvw, pring, pslot, posd, nullptr, nullptr); });
        bench1("gate: up and mix", [&] { k4_mix_un<1><<<B * (nH / 16), 128, 0, s>>>(ymix, hn, h.mixw, xf, inj, B); });
        bench1("gate: round (one block)", [&] { k4_emit<nH><<<B, nH / EQ(nH), 0, s>>>(xf, nH, l.in.sign, x8, xt); });
        if (wrot()) bench1("gate: round", [&] { k4_emit_w<nH><<<B * (nH / 512), 128, 0, s>>>(xf, nH, l.in.sign, x8, xtw); });
        bench1("deltanet: in product", [&] { pm(l.in, proj, gNIN); });
        bench1("deltanet: conv", [&] { k4_gdn_conv<<<B * gCV, Q4_CVT, 0, s>>>(proj, gNIN, l.convw, l.ring, l.a_log, l.dt_bias, qkv, meta, posd, nullptr, rslot); });
        if (mslot == 1) bench1("deltanet: state", [&] { k4_gdn_state<true><<<B * gVH, gLD, 0, s>>>(qkv, meta, proj, gNIN, l.S, l.gnorm, gout, posd, 1); });
        if (mslot == 1) bench1("deltanet: state (cluster of 4)", [&] { k4_gdn_state4<true><<<B * gVH * 4, gLD, 0, s>>>(qkv, meta, proj, gNIN, l.S, l.gnorm, gout, posd, 1); });
        bench1("out: round (one block)", [&] { k4_emit<gOUT><<<B, gOUT / EQ(gOUT), 0, s>>>(gout, gOUT, l.out.sign, x8, xt); });
        if (wrot()) bench1("out: round", [&] { k4_emit_w<gOUT><<<B * (gOUT / 512), 128, 0, s>>>(gout, gOUT, l.out.sign, x8, xtw); });
        bench1("out product", [&] { pm(l.out, yout, nH); });
        bench1("write back", [&] { k4_write<16><<<B * 16, 128, 0, s>>>(hn, inj, yout, nH); });
        once([&] { k4_emit<nH><<<B, nH / EQ(nH), 0, s>>>(xf, nH, l.sgu.sign, x8, xt); if (wrot()) k4_emit_w<nH><<<B * (nH / 512), 128, 0, s>>>(xf, nH, l.sgu.sign, x8, xtw); });
        bench1("router: logits", [&] { k4_rlogn<<<RTL * ((B + 7) / 8), 128, 0, s>>>(xf, l.rlw, rl, B); });
        bench1("router: choice", [&] { k4_router<<<B, 256, 0, s>>>(rl, j1, j2, wsel, sgw, sel, loc, njobs); });
        bench1("shared: gate+up product", [&] { pm(l.sgu, ysgu, 2 * mSI); });
        bench1("shared: activation", [&] { k4_act<mSI><<<B, mSI / 4, 0, s>>>(ysgu, 2 * mSI, l.sdown.sign, x8s, xts, nullptr, nullptr); });
        bench1("shared: down product", [&] { mm(l.sdown, x8s, xts, ysh, nH); });
        bench1("experts: gate+up product", [&] { if (wrot()) mx(l.egu, 2 * mI, x8, xtw, yg, j1, 2 * mI, nH / 512, XTW); else mx(l.egu, 2 * mI, x8, xt, yg, j1, 2 * mI); });
        bench1("experts: activation", [&] { k4_act<mI><<<J * 8, mI / 4, 0, s>>>(yg, 2 * mI, l.edown.sign, x8e, xte, j2, njobs); });
        bench1("experts: down product", [&] { mx(l.edown, nH, x8e, xte, yd, j2, nH); });
        bench1("experts: sum (to hn)", [&] { k4_moe_fin<16><<<B * 16, 128, 0, s>>>(yd, wsel, loc, ysh, sgw, inj, hn); });
        bench1("head product (logits)", [&] { pm(head, logits, nV); }, 40);
        bench1("argmax (logits)", [&] { k4_argmax<<<B, 1024, 0, s>>>(logits, pick); }, 40);
        if (wrot()) { bench1("head product", [&] { head_top(x8, xtw, tops); }, 40);
                      bench1("argmax", [&] { k_argmax_only<<<B, 1024, 0, s>>>(tops, nV / 16, pick); }, 40); }
    }
};
}  // namespace q4

#include "dflash.cuh"
#include "q4_mtp.cuh"

#ifndef Q4_NO_MAIN
// Quality, a column a block: how unlikely the engine found the token that came next (its negative log-likelihood, in nats), and
// with the rows of another model (ref) how far it is from that one: KL(ref || engine), and whether both pick the same token.
__global__ void k4_score(const float *lg, const float *ref, const int *next, double *out, int V) {
    __shared__ double a[1024]; const int t = threadIdx.x, n = blockDim.x;
    const auto sum = [&](double v) { a[t] = v; __syncthreads(); for (int s = n / 2; s; s >>= 1) { if (t < s) a[t] += a[t + s]; __syncthreads(); } const double r = a[0]; __syncthreads(); return r; };
    const auto top = [&](const float *x, int &at) { float m = -1e30f; at = 0; for (int i = t; i < V; i += n) if (x[i] > m) { m = x[i]; at = i; }
        a[t] = m; __syncthreads(); for (int s = n / 2; s; s >>= 1) { if (t < s) a[t] = fmax(a[t], a[t + s]); __syncthreads(); } const float all = (float)a[0]; __syncthreads();
        a[t] = m == all ? (double)-at : -1e30; __syncthreads(); for (int s = n / 2; s; s >>= 1) { if (t < s) a[t] = fmax(a[t], a[t + s]); __syncthreads(); } at = (int)-a[0]; __syncthreads(); return all; };
    const float *q = lg + (size_t)blockIdx.x * V, *p = ref ? ref + (size_t)blockIdx.x * V : nullptr; double *o = out + 3 * blockIdx.x;
    int qt, pt = -1; const double qm = top(q, qt); double z = 0; for (int i = t; i < V; i += n) z += exp((double)q[i] - qm); const double lq = log(sum(z)) + qm;
    double kl = 0; if (p) { const double pm = top(p, pt); z = 0; for (int i = t; i < V; i += n) z += exp((double)p[i] - pm); const double lp = log(sum(z)) + pm;
        z = 0; for (int i = t; i < V; i += n) { const double l = (double)p[i] - lp; z += exp(l) * (l - ((double)q[i] - lq)); } kl = sum(z); }
    if (!t) { o[0] = next[blockIdx.x] >= 0 ? lq - (double)q[next[blockIdx.x]] : 0.0; o[1] = kl; o[2] = p ? (double)(pt == qt) : (double)qt; }
}
// Q4_TIMES=<file>: the time of every generated step, or of every launch when drafting (with its columns and its first position), in microseconds, a line each.
// Q4_CTIMES=<file>: the same for every launch of --chunk that is full.
// Two builds that give the same tokens do the same work in their n-th step, so they can be compared step by step
// (tools/proof.py), which leaves out most of what makes two runs differ.
static std::vector<double> q4_times; static std::vector<std::pair<int, int>> q4_wide;
static void q4_times_out() { if (const char *p = getenv("Q4_TIMES")) if (FILE *f = fopen(p, "w")) { for (size_t i = 0; i < q4_times.size(); ++i) if (i < q4_wide.size()) fprintf(f, "%.2f %d %d\n", q4_times[i], q4_wide[i].first, q4_wide[i].second); else fprintf(f, "%.2f\n", q4_times[i]); fclose(f); } }
int main(int argc, char **argv) {
    using namespace q4;
    if (argc < 3) { fprintf(stderr, "usage: q4 <packed dir> <tag> --tokens a,b,c [--new n] [--streams b] [--ctx c] [--dump out.json] [--hs out.bin] [--profile] [--vary] [--variant v] [--chunk columns [--seg positions]] [--logits out.bin [--docs file] [--calib out.cal]] [--score out.txt [--docs file --against ref.npy [--skip n]]] [--verify columns]\n"); return 1; }
    static Engine4 e;
    bool benchm = false, widthmap = false;
    std::vector<int> prompt; const char *dfdir = nullptr; int n_new = 8, streams = 1, ctx = 256, variant = 0, chunk = 0, seg = 0, verify = 0, draft = 0, mtpk = 0; bool vary = false; const char *dump = nullptr, *hsdump = nullptr, *docsf = nullptr, *logitsf = nullptr, *calibf = nullptr, *tapsf = nullptr, *scoref = nullptr, *refnpy = nullptr; int skipn = 8;
    for (int i = 3; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--drafter" && i + 1 < argc) dfdir = argv[++i];
        else if (a == "--tokens" && i + 1 < argc) {   // ids, or @<file of ids>
            std::string ids = argv[++i]; if (ids[0] == '@') { std::ifstream f(ids.substr(1)); ids.assign(std::istreambuf_iterator<char>(f), {}); }
            for (char *p = strtok(ids.data(), ","); p; p = strtok(nullptr, ",")) prompt.push_back(atoi(p)); }
        else if (a == "--new" && i + 1 < argc) n_new = atoi(argv[++i]);
        else if (a == "--streams" && i + 1 < argc) streams = atoi(argv[++i]);
        else if (a == "--ctx" && i + 1 < argc) ctx = atoi(argv[++i]);
        else if (a == "--dump" && i + 1 < argc) dump = argv[++i];
        else if (a == "--hs" && i + 1 < argc) hsdump = argv[++i];
        else if (a == "--profile") e.prof = true;
        else if (a == "--vary") vary = true;
        else if (a == "--variant" && i + 1 < argc) variant = atoi(argv[++i]);
        else if (a == "--chunk" && i + 1 < argc) chunk = atoi(argv[++i]);
        else if (a == "--seg" && i + 1 < argc) seg = atoi(argv[++i]);
        else if (a == "--verify" && i + 1 < argc) verify = atoi(argv[++i]);
        else if (a == "--bench") benchm = true;
        else if (a == "--widthmap") widthmap = true;
        else if (a == "--draft" && i + 1 < argc) draft = atoi(argv[++i]);
        else if (a == "--mtp" && i + 1 < argc) mtpk = atoi(argv[++i]);
        else if (a == "--docs" && i + 1 < argc) docsf = argv[++i];
        else if (a == "--logits" && i + 1 < argc) logitsf = argv[++i];
        else if (a == "--score" && i + 1 < argc) scoref = argv[++i];
        else if (a == "--against" && i + 1 < argc) refnpy = argv[++i];
        else if (a == "--skip" && i + 1 < argc) skipn = atoi(argv[++i]);
        else if (a == "--calib" && i + 1 < argc) calibf = argv[++i];
        else if (a == "--taps" && i + 1 < argc) tapsf = argv[++i];
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (tapsf) {
        // --taps <out> --docs <file>: the drafter's training data. Every line of --docs is a document (token ids); they
        // run side by side, one stream each, by steps. For every position of every document, document after document:
        // <out> gets the five taps the drafter reads (layers 19, 23, 27, 31, 35) as bfloat16 [5][2048], and
        // <out>.pick the engine's greedy pick after that position (int32), which in a reply the engine wrote is the
        // document's next token.
        std::vector<std::vector<int>> docs;
        FILE *f = docsf ? fopen(docsf, "r") : nullptr; if (!f) { fprintf(stderr, "--taps needs --docs\n"); return 1; }
        std::string line; int c;
        while ((c = fgetc(f)) != EOF || !line.empty()) {
            if (c == '\n' || c == EOF) {
                std::vector<int> d; for (char *q = strtok(&line[0], ", \r\t"); q; q = strtok(nullptr, ", \r\t")) d.push_back(atoi(q));
                if (!d.empty()) docs.push_back(d);
                line.clear(); if (c == EOF) break;
            } else line += (char)c;
        }
        fclose(f);
        size_t T = 0; std::vector<long long> first(docs.size() + 1, 0);
        for (size_t d = 0; d < docs.size(); ++d) { T = std::max(T, docs[d].size()); first[d + 1] = first[d] + (long long)docs[d].size(); }
        if (docs.empty() || (int)T > ctx) { fprintf(stderr, "--taps: every document within --ctx\n"); return 1; }
        const int D = (int)docs.size();
        e.load(argv[1], argv[2], D, ctx, 0); e.configure(D);
        static const int tl[] = {19, 23, 27, 31, 35};
        e.ntap = 5; for (int t = 0; t < 5; ++t) e.taps[t] = tl[t];
        CK(cudaMalloc(&e.dtap, (size_t)5 * e.B8 * nH * sizeof(float)));
        e.capture();
        const std::string pf = std::string(tapsf) + ".pick";
        FILE *tf = fopen(tapsf, "wb"), *pkf = fopen(pf.c_str(), "wb"); if (!tf || !pkf) { fprintf(stderr, "cannot write %s\n", tapsf); return 1; }
        std::vector<int> tk(e.B8, 0), pk(e.B8); std::vector<float> tv((size_t)5 * D * nH); std::vector<uint16_t> row((size_t)5 * nH);
        const auto a = std::chrono::steady_clock::now();
        for (size_t n = 0; n < T; ++n) {
            for (int b = 0; b < D; ++b) tk[b] = n < docs[b].size() ? docs[b][n] : 0;
            CK(cudaMemcpy(e.ctl, tk.data(), e.B8 * 4, cudaMemcpyHostToDevice));
            if (e.hostrows) for (int b = 0; b < D; ++b) e.rows(b, tk[b]);
            CK(cudaGraphLaunch(e.graph, e.s)); CK(cudaStreamSynchronize(e.s));
            CK(cudaMemcpy(tv.data(), e.dtap, tv.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(pk.data(), e.pick, e.B8 * 4, cudaMemcpyDeviceToHost));
            for (int b = 0; b < D; ++b) {
                if (n >= docs[b].size()) continue;
                for (int t = 0; t < 5; ++t) for (int i = 0; i < nH; ++i) {      // round to nearest even, as bfloat16 does
                    uint32_t u; memcpy(&u, &tv[((size_t)t * D + b) * nH + i], 4); u += 0x7fffu + ((u >> 16) & 1u); row[(size_t)t * nH + i] = (uint16_t)(u >> 16);
                }
                const long long at = first[b] + (long long)n;
                _fseeki64(tf, at * 5 * nH * 2, SEEK_SET); fwrite(row.data(), 2, row.size(), tf);
                _fseeki64(pkf, at * 4, SEEK_SET); fwrite(&pk[b], 4, 1, pkf);
            }
        }
        fclose(tf); fclose(pkf);
        printf("taps: %d documents, %lld positions to %s in %.1f s\n", D, first[D], tapsf, std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
        return 0;
    }
    if (logitsf || dump || (scoref && !getenv("Q4_SCOREPICKS"))) e.need_logits = true;                // they read the logits; a greedy run never writes them
    if (logitsf) {
        // --logits <file> [--docs <file>]: the logits after every position of every document, as float32 [vocabulary]
        // rows: document after document, position after position (row p of a document predicts its token p + 1). A
        // document is --tokens, or each line of --docs (token ids separated by commas or spaces). The documents run
        // side by side, one stream each, by steps; nothing is generated.
        std::vector<std::vector<int>> docs;
        if (docsf) {
            FILE *f = fopen(docsf, "r"); if (!f) { fprintf(stderr, "cannot open %s\n", docsf); return 1; }
            std::vector<char> line(1 << 20);
            while (fgets(line.data(), (int)line.size(), f)) {
                std::vector<int> d; char *p = line.data();
                for (;;) { while (*p == ',' || *p == ' ' || *p == '\t') ++p; char *q; const long v = strtol(p, &q, 10); if (q == p) break; d.push_back((int)v); p = q; }
                if (!d.empty()) docs.push_back(d);
            }
            fclose(f);
        } else if (!prompt.empty()) docs.push_back(prompt);
        size_t T = 0; std::vector<long long> first(docs.size() + 1, 0);
        for (size_t d = 0; d < docs.size(); ++d) { T = std::max(T, docs[d].size()); first[d + 1] = first[d] + (long long)docs[d].size(); }
        if (docs.empty() || (int)T > ctx) { fprintf(stderr, "--logits: need --tokens or --docs, every document within --ctx\n"); return 1; }
        const int D = (int)docs.size();
        e.load(argv[1], argv[2], D, ctx, 0); e.configure(D);
        if (calibf) {                                    // the integer inputs of every product, read back per step: no graph
            e.calf = fopen(calibf, "wb"); if (!e.calf) { fprintf(stderr, "cannot write %s\n", calibf); return 1; }
            fwrite("Q4CALIB1", 1, 8, e.calf);
        } else if (!getenv("Q4_NOGRAPH")) e.capture();
        FILE *lf = fopen(logitsf, "wb"); if (!lf) { fprintf(stderr, "cannot write %s\n", logitsf); return 1; }
        std::vector<int> tk(e.B8, 0), pk(e.B8); std::vector<float> lg((size_t)D * nV);
        long long rows = 0, off = 0; const auto a = std::chrono::steady_clock::now();
        for (size_t n = 0; n < T; ++n) {
            for (int b = 0; b < D; ++b) tk[b] = n < docs[b].size() ? docs[b][n] : 0;     // a finished document idles on token 0
            CK(cudaMemcpy(e.ctl, tk.data(), e.B8 * 4, cudaMemcpyHostToDevice));
            if (e.hostrows) for (int b = 0; b < D; ++b) e.rows(b, tk[b]);
            e.cal_pos((int)n);
            if (e.graph) CK(cudaGraphLaunch(e.graph, e.s)); else e.step([](int) {});
            CK(cudaStreamSynchronize(e.s));
            CK(cudaMemcpy(lg.data(), e.logits, (size_t)D * nV * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(pk.data(), e.pick, e.B8 * 4, cudaMemcpyDeviceToHost));
            for (int b = 0; b < D; ++b) {
                if (n >= docs[b].size()) continue;
                const float *r = lg.data() + (size_t)b * nV; int top = 0;
                for (int v = 1; v < nV; ++v) if (r[v] > r[top]) top = v;
                off += top != pk[b];
                _fseeki64(lf, (first[b] + (long long)n) * (long long)nV * 4, SEEK_SET);
                if (fwrite(r, 4, nV, lf) != (size_t)nV) { fprintf(stderr, "write failed\n"); return 1; }
                ++rows;
            }
        }
        fclose(lf);
        if (e.calf) { fclose(e.calf); e.calf = nullptr; printf("calib: written to %s\n", calibf); }
        printf("logits: %d documents, %lld rows of %d float32 to %s in %.2f s; rows whose largest logit is not the engine's pick: %lld\n",
               D, rows, nV, logitsf, std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count(), off);
        return 0;
    }
    if (scoref && refnpy) {
        // --score <file> --docs <file> --against <ref.npy> [--skip n]: the documents, all as long, side by side by steps, held
        // against the logits another model gave (float32 [documents * (length - n)][vocabulary], numpy's format 1). A line a
        // position: KL(other || engine), 1 if both pick the same token, and the nats the next token took.
        std::vector<std::vector<int>> docs; std::ifstream df(docsf ? docsf : ""); std::string line;
        while (std::getline(df, line)) { std::vector<int> d; for (char *p = strtok(line.data(), ", \r"); p; p = strtok(nullptr, ", \r")) d.push_back(atoi(p)); if (!d.empty()) docs.push_back(d); }
        const int D = (int)docs.size(), T = D ? (int)docs[0].size() : 0; for (auto &d : docs) if ((int)d.size() != T) { fprintf(stderr, "--against: documents of one length\n"); return 1; }
        FILE *rf = fopen(refnpy, "rb"); unsigned char h[10]; if (!D || T <= skipn || T > ctx || !rf || fread(h, 1, 10, rf) != 10 || memcmp(h, "\x93NUMPY\x01", 7)) { fprintf(stderr, "--against: no documents or no reference\n"); return 1; }
        const long long at0 = 10 + h[8] + 256 * h[9], per = T - skipn; _fseeki64(rf, 0, SEEK_END); if (_ftelli64(rf) != at0 + D * per * nV * 4) { fprintf(stderr, "--against: the reference is of other documents\n"); return 1; }
        e.load(argv[1], argv[2], D, ctx, 0); e.configure(D); e.capture();
        std::vector<int> tk(e.B8, 0), nx(D); std::vector<float> row((size_t)D * nV); std::vector<double> o(3 * D), all((size_t)3 * D * per); float *ref; double *od; int *nd;
        CK(cudaMalloc(&ref, row.size() * 4)); CK(cudaMalloc(&od, o.size() * 8)); CK(cudaMalloc(&nd, D * 4));
        for (int n = 0; n < T; ++n) {
            for (int b = 0; b < D; ++b) { tk[b] = docs[b][n]; nx[b] = n + 1 < T ? docs[b][n + 1] : -1; }
            CK(cudaMemcpy(e.ctl, tk.data(), e.B8 * 4, cudaMemcpyHostToDevice)); if (e.hostrows) for (int b = 0; b < D; ++b) e.rows(b, tk[b]);
            CK(cudaGraphLaunch(e.graph, e.s)); CK(cudaStreamSynchronize(e.s)); if (n < skipn) continue;
            for (int b = 0; b < D; ++b) { _fseeki64(rf, at0 + (b * per + n - skipn) * nV * 4, SEEK_SET); if (fread(row.data() + (size_t)b * nV, 4, nV, rf) != (size_t)nV) { fprintf(stderr, "the reference cannot be read\n"); return 1; } }
            CK(cudaMemcpy(ref, row.data(), row.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(nd, nx.data(), D * 4, cudaMemcpyHostToDevice));
            k4_score<<<D, 1024, 0, e.s>>>(e.logits, ref, nd, od, nV); CK(cudaMemcpy(o.data(), od, o.size() * 8, cudaMemcpyDeviceToHost));
            for (int b = 0; b < D; ++b) memcpy(&all[3 * (b * per + n - skipn)], &o[3 * b], 24);
        }
        fclose(rf); FILE *f = fopen(scoref, "w"); if (!f) { fprintf(stderr, "cannot write %s\n", scoref); return 1; }
        for (size_t i = 0; i < all.size(); i += 3) fprintf(f, "%.6f %d %.6f\n", all[i + 1], (int)all[i + 2], all[i]);
        fclose(f); printf("score: %d documents, %lld positions against the reference\n", D, D * per); return 0;
    }
    if (scoref) {
        // --score <file> --tokens <a long text> [--chunk C] [--draft w]: how well the engine foretells a text, in the launches a
        // reply is written with. Of every 4,096 tokens the first 512 are scored, the text itself read whatever the engine would
        // have said: by plain steps, or with --draft in launches of 1 to w columns, all widths in turn, the way a drafted reply
        // goes when every guess holds. The others are read in launches of C columns. A line a scored token: its position, the
        // nats it took, the engine's pick there. Q4_SCOREPICKS=1: only the picks, with the head a greedy reply uses.
        const int T = (int)prompt.size() - 1, EV = 4096, TL = 512; const bool only = getenv("Q4_SCOREPICKS") != nullptr; if (chunk <= 0) chunk = 256;
        if (T < TL || T + 1 > ctx || chunk % 8 || draft > 8) { fprintf(stderr, "--score: a text of at least 512 tokens within --ctx, --chunk a multiple of 8, --draft at most 8\n"); return 1; }
        e.load(argv[1], argv[2], 1, ctx, std::max(chunk, draft)); if (draft > 0 && (!e.lazy || e.rs <= draft)) { fprintf(stderr, "--score --draft %d needs Q4_RSLOTS=%d\n", draft, draft + 1); return 1; }
        e.csegs = 1; e.configure(chunk); cudaGraphExec_t rd = e.capture_chunk(0), cw[9] = {nullptr}; if (draft > 0) for (int w = 1; w <= draft; ++w) { e.configure(w); cw[w] = e.capture_chunk(w); } else { e.configure(1); e.capture(); }
        const auto before = [&](int p, int k) { return p >= k ? prompt[p - k] : tEOS; }; double o[24], *od; int nx[8], *nd; CK(cudaMalloc(&od, sizeof o)); CK(cudaMalloc(&nd, sizeof nx));
        FILE *f = fopen(scoref, "w"); if (!f) { fprintf(stderr, "cannot write %s\n", scoref); return 1; } double sum = 0; long long cnt = 0, hit = 0;
        for (int p0 = 0; p0 < T; p0 += EV) {
            const int te = std::min(T, p0 + TL), re = std::min(T, p0 + EV); static const int cyc[8] = {8, 3, 5, 1, 7, 2, 6, 4}; int held = 0, turn = 0;
            for (int p = p0; p < te;) {
                int n = 1; if (draft > 0) { n = std::min(cyc[turn++ % 8], draft); n = std::min(n, te - p); }
                e.configure(n);
                if (draft > 0) { const bool last = p + n == te; e.chunk_clear(); e.chunk_seg(0, 0, p, prompt.data() + p, n, 0, before(p, 1), before(p, 2)); e.chunk_draft(0, held, last); held = last ? 0 : n; CK(cudaGraphLaunch(cw[n], e.s)); }
                else { e.step_at(p, prompt[p], before(p, 1), before(p, 2)); CK(cudaGraphLaunch(e.graph, e.s)); }
                for (int i = 0; i < n; ++i) nx[i] = prompt[p + i + 1];
                if (!only) { CK(cudaMemcpyAsync(nd, nx, n * 4, cudaMemcpyHostToDevice, e.s)); k4_score<<<n, 1024, 0, e.s>>>(e.logits, nullptr, nd, od, nV); CK(cudaMemcpyAsync(o, od, n * 24, cudaMemcpyDeviceToHost, e.s)); }
                int pk = 0; CK(cudaStreamSynchronize(e.s)); if (draft <= 0) CK(cudaMemcpy(&pk, e.pick, 4, cudaMemcpyDeviceToHost));
                for (int i = 0; i < n; ++i) { const int t = draft > 0 ? e.hpick[i] : pk; const double v = only ? 0.0 : o[3 * i]; fprintf(f, "%d %.6f %d\n", p + i, v, t); sum += v; ++cnt; hit += t == nx[i]; }
                p += n;
            }
            e.configure(chunk);
            for (int p = te; p < re; p += chunk) { const int n = std::min(chunk, re - p); e.chunk_clear(); e.chunk_seg(0, 0, p, prompt.data() + p, n, 0, before(p, 1), before(p, 2)); CK(cudaGraphLaunch(rd, e.s)); CK(cudaStreamSynchronize(e.s)); }
        }
        fclose(f); printf("score: %lld positions, %.5f nats a token, %.2f %% foretold\n", cnt, sum / cnt, 100.0 * hit / cnt); return 0;
    }
    const int total = (getenv("Q4_FORCE") ? 1 : (int)prompt.size()) + n_new - 1;
    if (prompt.empty() || total > ctx) { fprintf(stderr, "need --tokens, and prompt + new tokens within --ctx\n"); return 1; }
    // --mtp K: the model's own MTP head drafts (q4_mtp.cuh, the side file q-<Q4_MTP>.bin of the packed folder, "mtp" by
    // default): K chained guesses a round, launches of up to K + 1 columns (--draft, if not given).
    if (mtpk > 0) {
        if (dfdir || streams != 1 || vary || variant) { fprintf(stderr, "--mtp: one stream, without --drafter\n"); return 1; }
        if (draft <= 0) draft = mtpk + 1;
        if (draft < 2 || mtpk > draft - 1) { fprintf(stderr, "--mtp %d: launches of %d columns hold at most %d guesses\n", mtpk, draft, draft - 1); return 1; }
        e.keep_hs = true;                                     // every prompt column's last streams are the head's input
    }
    const auto t0 = std::chrono::steady_clock::now();
    e.load(argv[1], argv[2], streams + (verify > 0 || widthmap), ctx, std::max(std::max(chunk, std::max(verify, widthmap ? (getenv("Q4_WMAP") ? 256 : 8) : 0)), draft));
    static Drafter dr;
    if (dfdir) {                                              // the taps the drafter reads, one set a column
        static const int tl[] = {19, 23, 27, 31, 35};
        e.ntap = (int)(sizeof(tl) / sizeof(*tl));
        for (int t = 0; t < e.ntap; ++t) e.taps[t] = tl[t];
        CK(cudaMalloc(&e.dtap, (size_t)e.ntap * e.B8 * nH * sizeof(float)));
        CK(cudaMemset(e.dtap, 0, (size_t)e.ntap * e.B8 * nH * sizeof(float)));
        dr.e = &e; dr.load(dfdir, "t4");
    }   // --verify uses one more sequence
    static Mtp mt;
    if (mtpk > 0) { mt.e = &e; mt.load(argv[1], getenv("Q4_MTP") ? getenv("Q4_MTP") : "mtp", mtpk, e.cap); }
    e.configure(streams);
    fprintf(stderr, "[q4] loaded in %.1f s, %d streams\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), streams);
    if (getenv("Q4_MEM")) {                                   // what the engine keeps and works in, the weights apart, by the line that asks for it
        size_t all = 0; for (auto &x : e.room) all += x.second; printf("memory: %.2f MB\n", all / 1048576.0);
        for (auto &x : e.room) if (x.second >= 1 << 20) printf("memory at line %d: %.2f MB\n", x.first, x.second / 1048576.0);
    }
    FILE *df = dump ? fopen(dump, "w") : nullptr, *hf = hsdump ? fopen(hsdump, "wb") : nullptr;
    if (df || hf) { e.nofuse = true; e.wfw = false; }                           // a dump reads the residual streams after every layer
    if (df) { fprintf(df, "{\"prompt\": ["); for (size_t i = 0; i < prompt.size(); ++i) fprintf(df, "%s%d", i ? ", " : "", prompt[i]); fprintf(df, "], \"steps\": [\n"); }
    std::vector<int> out, tk(e.B8, 0), pk(e.B8), sel(e.J);
    std::vector<float> hsv(K4), lg(nV);
    double gen_us = 0, best_us = 1e30; int gen_n = 0, disagree = 0; std::vector<unsigned> sig(e.B8, 0);   // sig: a hash of a stream's generated tokens
    int n0 = 0;
    auto ptok = [&](int n, int b) { return (prompt[n] + 7 * ((vary ? b : 0) + variant)) % nV; };
    if (chunk > 0 && prompt.size() > 1) {
        // --chunk C [--seg n]: all but the last prompt token in chunks of C columns, each carrying C / n sequences with n
        // positions (default: one sequence per chunk); the last prompt token and the generation by steps as usual.
        if (seg <= 0) seg = chunk;
        const int T1 = (int)prompt.size() - 1, per = std::min(chunk / seg, streams);
        if (chunk % 8 || seg > chunk || per < 1) { fprintf(stderr, "--chunk: a multiple of 8; --seg: at most the chunk\n"); return 1; }
        e.configure(chunk); e.csegs = per; const bool h16c = e.hsw();   // h16c: a launch of this width leaves its streams in 16-bit floats
        cudaGraphExec_t cg = e.prof || getenv("Q4_NOGRAPH") ? nullptr : e.capture_chunk(0);
        std::vector<int> nx(seg);                             // --mtp: the tokens after a launch's columns
        std::vector<int> t(seg); int launches = 0;
        FILE *ctf = getenv("Q4_CTIMES") ? fopen(getenv("Q4_CTIMES"), "w") : nullptr;
        CK(cudaStreamSynchronize(e.s)); const auto a = std::chrono::steady_clock::now(); auto ca = a;
        for (int b0 = 0; b0 < streams; b0 += per)
            for (int p0 = 0; p0 < T1; p0 += seg) {
                const int n = std::min(seg, T1 - p0);
                e.chunk_clear();
                for (int b = b0; b < std::min(streams, b0 + per); ++b) {
                    for (int i = 0; i < n; ++i) t[i] = ptok(p0 + i, b);
                    e.chunk_seg(b - b0, b, p0, t.data(), n, (b - b0) * seg, p0 >= 1 ? ptok(p0 - 1, b) : tEOS, p0 >= 2 ? ptok(p0 - 2, b) : tEOS);
                }
                if (cg) CK(cudaGraphLaunch(cg, e.s)); else e.chunk(0);
                CK(cudaStreamSynchronize(e.s)); ++launches; if (n == seg && p0 >= 2048) e.stamp_add();
                if (mtpk > 0) { for (int i = 0; i < n; ++i) nx[i] = ptok(p0 + i + 1, 0); mt.prompt(0, p0, n, nx.data(), h16c); }
                if (ctf) { const auto c = std::chrono::steady_clock::now(); if (n == seg) fprintf(ctf, "%.2f\n", std::chrono::duration<double, std::micro>(c - ca).count()); ca = std::chrono::steady_clock::now(); }
                static const int un = getenv("Q4_UNION") ? atoi(getenv("Q4_UNION")) : 0;
                if (un && launches % un == 0 && p0 >= 4096 && n == seg) {      // the last attention layer's choices: how many blocks of keys G neighbours read between them
                    std::vector<int> li((size_t)chunk * aCAP); CK(cudaMemcpy(li.data(), e.alist, li.size() * 4, cudaMemcpyDeviceToHost));
                    printf("union at %d:", p0);
                    for (int G : {1, 4, 8, 16, 32, 64, 128}) if (G <= chunk) { double s = 0; for (int g = 0; g + G <= chunk; g += G) { std::set<int> u(li.begin() + (size_t)g * aCAP, li.begin() + (size_t)(g + G) * aCAP); s += (double)u.size(); } printf("  %d: %.2f x", G, s / (chunk / G) / aCAP); }
                    printf("\n");
                }
            }
        e.stamp_out(); if (ctf) fclose(ctf);
        const double msv = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
        printf("chunks: %d prompt tokens per sequence, %d sequences, %d columns with %d sequence(s) each: %d launches, %.2f ms in all, %.3f ms per launch%s\n",
               T1, streams, chunk, per, launches, msv, msv / std::max(1, launches), cg ? "" : " [no graph]");
        e.configure(streams); n0 = T1;
    }
    // --draft N: N columns a launch instead of one. Column 0 carries the token the launch before it settled and
    // columns 1..N-1 carry a drafter's guesses; the head runs on every column, so the pick after column i is the
    // model's own token for the position after it. Accept every guess the model confirms, in order, and then the
    // first token it chooses for itself - that one is right whatever the guesses were, so a launch always yields at
    // least one token and never a wrong one. The arithmetic is the model's own, not an approximation of it.
    //
    // The drafter is the context itself: the last three committed tokens are looked up in what came before, most
    // recent occurrence first, and what followed there is the guess. It costs nothing, it knows nothing the text has
    // not already said, and on quoted, repeated or structured text it is right often enough to pay for the launch.
    // Two tokens, then one, are tried when three do not match.
    //
    // What makes a rejected column harmless is Q4_SLOTS: the state and the ring are indexed by position, so a column
    // past the accepted point wrote a slot that no accepted position ever reads. N + 1 slots are needed for N
    // columns and the engine refuses rather than quietly getting it wrong.
    if (draft > 0) {
        if (draft > e.cap) { fprintf(stderr, "--draft: at most %d columns\n", e.cap); return 1; }
        if (e.lazy ? e.rs <= draft || draft > gLOGC : e.mslot <= draft) {
            fprintf(stderr, "--draft %d needs %s=%d or more: a rejected column would take a slot an accepted position reads\n",
                    draft, e.lazy ? "Q4_RSLOTS" : "Q4_SLOTS", draft + 1); return 1; }
        // Q4_FORCE=n: --tokens is a text, its first n tokens the prompt and the rest what is written, whatever the engine would have
        // said. Two engines that say different things are then asked for the same text: how many launches does each need?
        std::vector<int> force; if (getenv("Q4_FORCE") && (int)prompt.size() > std::max(1, atoi(getenv("Q4_FORCE")))) { force = prompt; prompt.resize(std::max(1, atoi(getenv("Q4_FORCE")))); }
        std::vector<int> seq; for (int i = 0; i < (int)prompt.size(); ++i) seq.push_back(ptok(i, 0));
        for (int t : out) seq.push_back(t);                  // whatever the prompt phase already settled
        // Two graphs: one column for a launch with nothing to guess, the full width for one with guesses. A narrow
        // launch costs 5.31 ms against 8.69 for a width of eight, so this is most of the difference back. It is NOT
        // the plain step, which would be cheaper still at 4.51 ms - mixing the two paths was tried and it is not
        // exact, because the step path and the chunk path run different DeltaNet kernels with the same arithmetic
        // but not the same rounding, and switching between them every few tokens accumulates. Staying in one path
        // keeps the answers identical to plain decoding, which is the whole claim this feature makes.
        int held = 0;                                    // columns of the last launch that read right tokens
        e.configure(1); e.csegs = 1;
        cudaGraphExec_t cg1 = e.prof || getenv("Q4_NOGRAPH") ? nullptr : e.capture_chunk(1);
        e.configure(draft); e.csegs = 1;
        cudaGraphExec_t cg = e.prof || getenv("Q4_NOGRAPH") ? nullptr : e.capture_chunk(draft);
        // A block is as wide as its guesses are sure (Q4_DTHR, the selector's share of each pick multiplied along the
        // block): a graph a width, since a launch of n columns is the fixed part of a launch and n times a column.
        const float dthr = getenv("Q4_DTHR") ? (float)atof(getenv("Q4_DTHR")) : 0.2f;
        // Q4_WPOL=1: the block as wide as maximizes E(w) / cost(w), E the expected tokens - one, plus the product of
        // the selector's shares up to each column - and cost the mean launch at that width measured so far (before
        // four of them, wc0 + wc1 per column) plus the proposal (Q4_WPROP ms).
        const bool wpol = getenv("Q4_WPOL") && atoi(getenv("Q4_WPOL"));
        const double wc0 = 2.95, wc1 = 0.32, wprop = getenv("Q4_WPROP") ? atof(getenv("Q4_WPROP")) : 0.75;
        std::vector<cudaGraphExec_t> cgw(draft + 1, nullptr); cgw[1] = cg1; cgw[draft] = cg;
        if ((dfdir || mtpk > 0) && !(getenv("Q4_NODRAFT") && atoi(getenv("Q4_NODRAFT"))) && dthr > 0 && cg) for (int w = 2; w < draft; ++w) { e.configure(w); cgw[w] = e.capture_chunk(w); }
        long long widths = 0; std::vector<double> msw(draft + 1, 0.0), minw(draft + 1, 1e9); std::vector<long long> nw(draft + 1, 0);
        std::vector<int> col(draft), guess(draft);
        long long launches = 0, accepted = 0, guessed = 0, confirmed = 0, steps = 0; double msd = 0, dms = 0;
        bool mt_have = false; long long mt_rounds = 0, mt_off = 0; std::vector<long long> mt_held(std::max(mtpk, 0), 0);   // --mtp: guesses ready, rounds and guesses offered, held by depth
        int lastcol = 0;                                 // the column of the last launch that settled a token
        bool proposed = false; cudaEvent_t tev; CK(cudaEventCreateWithFlags(&tev, cudaEventDisableTiming));
        if (dfdir && dr.tails && dr.graphs && !getenv("Q4_DFTIME")) for (int w = 1; w <= draft; ++w) if (cgw[w]) dr.tail_graph(w);
        double ams = 0; const bool dftime = getenv("Q4_DFTIME") != nullptr;
        const int want = n_new;
        // The prompt first, every token but the last, in chunks of the same width: the drafting loop's first launch
        // carries the prompt's last token, so without this it would start from an empty state and answer something
        // else entirely - which is exactly what it did before this was here.
        if (n0 == 0) for (int p0 = 0; p0 < (int)prompt.size() - 1; p0 += draft) {
            const int n = std::min(draft, (int)prompt.size() - 1 - p0);
            e.chunk_clear();
            e.chunk_seg(0, 0, p0, seq.data() + p0, n, 0, p0 >= 1 ? seq[p0 - 1] : tEOS, p0 >= 2 ? seq[p0 - 2] : tEOS);
            if (cg) CK(cudaGraphLaunch(cg, e.s)); else e.chunk(draft);
            if (dfdir) dr.absorb(n, e.B, p0);                // the drafter's context: every position the target has read
            CK(cudaStreamSynchronize(e.s));
            if (mtpk > 0) mt.prompt(0, p0, n, seq.data() + p0 + 1, false);   // the MTP head's: its keys and values of these positions
        }
        CK(cudaStreamSynchronize(e.s)); const auto a0 = std::chrono::steady_clock::now();
        while (accepted < want && (int)seq.size() < ctx - draft) {
            // The drafter: the LONGEST match first, not the shortest. A three-token context repeats everywhere and
            // predicts almost nothing - it guessed on nearly every launch and was confirmed 2 to 9 % of the time, which
            // cost more than it won. A long match is a quotation, a repeated structure or a loop the text is already
            // in, and what followed it last time is worth a column. Below MINM a match is noise and no guess is made,
            // because an empty launch is cheaper than a wrong one.
            int ng = 0;
            static const bool nodraft = getenv("Q4_NODRAFT") && atoi(getenv("Q4_NODRAFT"));
            static const int MINM = getenv("Q4_DRAFTM") ? atoi(getenv("Q4_DRAFTM")) : 6, MAXM = 32;
            if (dfdir && !nodraft) {                          // the block drafter: one pass fills the whole block
                if (!proposed) {                              // the last round's tail has not already done it
                    const auto d0 = std::chrono::steady_clock::now();
                    dr.propose(seq.back());
                    CK(cudaStreamSynchronize(e.s));
                    dms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d0).count();
                }
                // a mask position's output is the token AT that position; the anchor's own output is not used
                float sure = 1.0f;
                if (wpol && cg) {                            // the width that gives most tokens a millisecond
                    int bw = 1; double best = 0, e = 1.0, p = 1.0;
                    for (int w = 1; w <= draft && w <= dBLOCK; ++w) {
                        if (w > 1) { p *= dr.hconf[w - 1]; e += p; }
                        if (!cgw[w] && w != draft) continue;
                        const double c = (nw[w] >= 4 ? msw[w] / nw[w] : wc0 + wc1 * (w - 1)) + wprop;
                        if (e / c > best) { best = e / c; bw = w; }
                    }
                    for (int i = 0; i < bw - 1; ++i) guess[ng++] = dr.hpick[i + 1];
                } else
                for (int i = 0; i < draft - 1 && i + 1 < dBLOCK; ++i) {
                    if (dthr > 0 && cg && (sure *= dr.hconf[i + 1]) < dthr) break;
                    guess[ng++] = dr.hpick[i + 1];
                }
                if (getenv("Q4_DFLOG") && launches < atoi(getenv("Q4_DFLOG"))) {
                    printf("  draft at %d from column %d, anchor %d ->", (int)seq.size() - 1, lastcol, seq.back());
                    for (int i = 0; i < dBLOCK; ++i) printf(" %d", dr.hpick[i]);
                    printf("\n");
                }
            }
            static const int mtpg = getenv("Q4_MTPG") ? atoi(getenv("Q4_MTPG")) : 1 << 30;   // Q4_MTPG: at most this many of the head's guesses a launch
            if (mtpk > 0 && !nodraft && mt_have) for (int i = 0; i < mtpk && i < mtpg && i < draft - 1; ++i) guess[ng++] = mt.hg[i];
            for (int m = std::min(MAXM, (int)seq.size() - 1); m >= MINM && ng == 0 && !nodraft && !dfdir && mtpk <= 0; --m) {
                for (int j = (int)seq.size() - m - 1; j >= 0 && ng == 0; --j) {
                    bool hit = true;
                    for (int u = 0; u < m; ++u) if (seq[j + u] != seq[(int)seq.size() - m + u]) { hit = false; break; }
                    if (!hit) continue;
                    for (int u = 0; u < draft - 1 && j + m + u < (int)seq.size(); ++u) guess[ng++] = seq[j + m + u];
                }
            }
            const int n = 1 + ng, pos0 = (int)seq.size() - 1;
            const int p1 = pos0 >= 1 ? seq[pos0 - 1] : tEOS, p2 = pos0 >= 2 ? seq[pos0 - 2] : tEOS;
            col[0] = seq.back(); for (int i = 0; i < ng; ++i) col[1 + i] = guess[i];
            const auto a = std::chrono::steady_clock::now();
            const int wd = !ng ? 1 : cgw[n] ? n : draft;     // the launch's width
            e.configure(wd); widths += wd;
            e.chunk_clear();
            e.chunk_seg(0, 0, pos0, col.data(), n, 0, p1, p2);
            if (e.lazy) e.chunk_draft(0, held);
            cudaGraphExec_t use = cgw[wd];
            if (use) CK(cudaGraphLaunch(use, e.s)); else e.chunk(wd);
            static const int accmax = getenv("Q4_ACCEPTMAX") ? atoi(getenv("Q4_ACCEPTMAX")) : 1 << 30;
            proposed = false;
            if (dfdir && !nodraft && use && !dftime && force.empty()) {       // absorb, accept and the next proposal behind the launch
                CK(cudaEventRecord(tev, e.s));
                proposed = dr.tail(n, wd, pos0, col.data(), std::min(ng, accmax));
                if (proposed) CK(cudaEventSynchronize(tev));
            }
            if (!proposed) CK(cudaStreamSynchronize(e.s));
            if (e.prof && ng) e.prof_step();
            if (!ng) ++steps;
            { const double m1 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); msd += m1; msw[wd] += m1; ++nw[wd]; if (m1 < minw[wd]) minw[wd] = m1; }
            ++launches; guessed += ng;
            // Q4_ACCEPTMAX: run the guessed columns and accept at most this many. 0 accepts none, which separates two
            // questions that look like one - whether running extra columns leaves anything behind, and whether taking
            // their work as done does. Running them leaves nothing behind; taking it as done was where the fault was.
            if (proposed) { const auto d0 = std::chrono::steady_clock::now(); CK(cudaStreamSynchronize(e.s));
                            dms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d0).count(); }
            if (!force.empty()) for (int i = 0; i <= ng; ++i) e.hpick[i] = pos0 + 1 + i < (int)force.size() ? force[pos0 + 1 + i] : tEOS;
            int k = 0; while (k < ng && k < accmax && e.hpick[k] == col[1 + k]) ++k;   // a guess holds while confirmed
            if (getenv("Q4_DRAFTLOG") && launches <= atoi(getenv("Q4_DRAFTLOG"))) {
                fprintf(stderr, "[draft] launch %lld at pos %d: %d columns", launches, pos0, n);
                fprintf(stderr, "\n         columns:"); for (int i = 0; i < n; ++i) fprintf(stderr, " %d", col[i]);
                fprintf(stderr, "\n         picks  :"); for (int i = 0; i < n; ++i) fprintf(stderr, " %d", e.hpick[i]);
                fprintf(stderr, "\n         accepted %d of %d guesses, then %d\n", k, ng, e.hpick[k]);
            }
            if (dfdir && ng && getenv("D_DUMP")) {           // a round a line, for tools/dflash_accept.py
                static FILE *rf = fopen((std::string(getenv("D_DUMP")) + "/rounds.txt").c_str(), "w");
                fprintf(rf, "%d %d %d", pos0, col[0], k); for (int i = 0; i < ng; ++i) fprintf(rf, " %d", col[1 + i]);
                fprintf(rf, "\n"); fflush(rf);
            }
            if (dfdir && ng && getenv("Q4_CONFLOG")) {      // each tested guess: its share and whether it held
                static FILE *cf = fopen(getenv("Q4_CONFLOG"), "w");
                for (int i = 0; i <= k && i < ng; ++i) fprintf(cf, "%d %.5f %d\n", i + 1, dr.hconf[i + 1], i < k ? 1 : 0);
                fflush(cf);
            }
            q4_times.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count());
            q4_wide.push_back({wd, pos0}); confirmed += k;
            lastcol = k;                                 // the taps of the next round come from this column
            held = k + 1;
            if (proposed) dr.nctx = pos0 + k + 1;
            else if (dfdir) {                                // columns 0..k read right tokens: they are context now
                const auto d0 = std::chrono::steady_clock::now();
                dr.absorb(k + 1, e.B, pos0);
                if (dftime) { CK(cudaStreamSynchronize(e.s)); ams += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - d0).count(); }
            }
            // A guess that held may be the end itself: the text stops there, as a plain run's would (the bonus pick's
            // check below never sees it). It was missed while no drafter guessed the end; the MTP head does.
            int eos_at = -1; if (force.empty()) for (int i = 0; i < k && eos_at < 0; ++i) if (col[1 + i] == tEOS) eos_at = i;
            if (eos_at >= 0) { for (int i = 0; i <= eos_at; ++i) { seq.push_back(col[1 + i]); out.push_back(col[1 + i]); } accepted += eos_at + 1; break; }
            for (int i = 0; i < k; ++i) { seq.push_back(col[1 + i]); out.push_back(col[1 + i]); }
            if (mtpk > 0 && mt_have) { ++mt_rounds; for (int i = 0; i < ng && i < (int)mt_held.size(); ++i) mt_held[i] += k > i; mt_off += ng; }
            const int bonus = e.hpick[k];
            seq.push_back(e.hpick[k]); out.push_back(e.hpick[k]);        // right whatever was guessed
            accepted += k + 1;
            if (mtpk > 0 && !nodraft && accepted < want) { mt.round(0, pos0, col.data(), k, bonus); mt_have = true; }   // the next round's guesses
            if (e.hpick[k] == tEOS && (force.empty() || (int)seq.size() > (int)force.size())) break;
        }
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a0).count();
        q4_times_out();
        if (dfdir && getenv("D_DUMP")) { FILE *sf = fopen((std::string(getenv("D_DUMP")) + "/seq.txt").c_str(), "w");
                                         for (int t : seq) fprintf(sf, "%d\n", t); fclose(sf); }
        printf("drafts: %lld launches of up to %d columns (%lld of them plain steps, nothing to guess), %lld guessed "
               "and %lld confirmed (%.1f %%), %lld tokens in %.1f ms = %.1f a second, %.2f tokens a launch%s\n",
               launches, draft, steps, guessed, confirmed, guessed ? 100.0 * confirmed / guessed : 0.0, accepted, ms,
               accepted * 1000.0 / ms, (double)accepted / (double)std::max(1LL, launches), cg ? "" : " [no graph]");
        if (e.prof) {
            std::vector<std::pair<double, std::string>> v; double sum = 0;
            for (const auto &kv : e.pt) { v.push_back({kv.second, kv.first}); sum += kv.second; }
            std::sort(v.rbegin(), v.rend());
            for (const auto &x : v) printf("  %-28s %9.1f us  %5.1f %%\n", x.second.c_str(), x.first, 100 * x.first / sum);
            printf("  %-28s %9.1f us per launch of %d columns (each stage alone, mean of 32 launches, best launch)\n", "sum", sum, draft);
        }
        if (dfdir) dr.treport();
        if (getenv("Q4_DFTIME")) for (int w = 1; w <= draft; ++w) if (nw[w]) printf("  width %d: %lld launches, %.2f ms mean, %.2f best\n", w, nw[w], msw[w] / nw[w], minw[w]);
        if (dfdir) printf("drafter: %.2f ms a launch in the target, %.2f proposing, %.2f absorbing%s\n", msd / launches, dms / launches, ams / launches, dftime ? "" : " (not timed apart)");
        if (mtpk > 0) {
            printf("mtp: %lld rounds with guesses, %lld guesses, the first i held in a share of the rounds:", mt_rounds, mt_off);
            for (int i = 0; i < mtpk; ++i) printf(" %d: %.3f", i + 1, mt_rounds ? (double)mt_held[i] / mt_rounds : 0.0);
            printf("\nmtp: %.3f ms a round in the head (%lld rounds), %.3f ms a launch in the target\n", mt.rounds ? mt.ms / mt.rounds : 0.0, mt.rounds, msd / std::max(1LL, launches));
            if (getenv("Q4_MTPBENCH")) mt.bench(0, (int)seq.size());
        }
        {   // the same hash as a plain run's: of the first --new tokens written
            unsigned sg = 0; for (int i = 0; i < (int)out.size() && i < n_new; ++i) sg = sg * 1000003u + (unsigned)out[i];
            printf("signatures: %08x\n", sg); }
        printf("generated:"); for (int t : out) printf(" %d", t); printf("\n");
        if (benchm) { CK(cudaStreamSynchronize(e.s)); dr.bench(); }
        return 0;
    }
    if (!df && !hf && !e.prof && !getenv("Q4_NOGRAPH") && !e.graph) e.capture();
    const bool stept = getenv("Q4_STEPT") != nullptr; std::vector<double> stepv;   // Q4_STEPT: the step's time by position, 64 at a time
    for (int n = n0; n < total; ++n) {
        const int tok = n < (int)prompt.size() ? prompt[n] : out.back();
        const int forced = n < (int)prompt.size() ? tok : -1;
        // --vary: stream b reads the prompt shifted by 7 * (b + variant), so the streams differ (and choose different
        // experts); --variant v alone gives every stream the prompt of stream v of such a run.
        if (n == n0 || n <= (int)prompt.size()) { for (int b = 0; b < e.B; ++b) tk[b] = forced < 0 ? -1 : (forced + 7 * ((vary ? b : 0) + variant)) % nV; CK(cudaMemcpy(e.ctl, tk.data(), e.B8 * 4, cudaMemcpyHostToDevice)); }
        if (e.hostrows) for (int b = 0; b < e.B; ++b) e.rows(b, forced < 0 ? pk[b] : (forced + 7 * ((vary ? b : 0) + variant)) % nV);
        if (df) fprintf(df, "%s{\"pos\": %d, \"token\": %d, \"layers\": [", n ? ",\n" : "", n, tok);
        const auto a = std::chrono::steady_clock::now();
        e.pcur.clear();
        if (e.graph) CK(cudaGraphLaunch(e.graph, e.s));
        else e.step([&](int i) {
            if (!df && !hf) return;
            CK(cudaStreamSynchronize(e.s));
            CK(cudaMemcpy(hsv.data(), e.hs, K4 * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(sel.data(), e.sel, e.J * 4, cudaMemcpyDeviceToHost));
            if (hf) fwrite(hsv.data(), 4, K4, hf);
            if (!df) return;
            double ss = 0; for (float v : hsv) ss += (double)v * v;
            fprintf(df, "%s{\"layer\": %d, \"norm\": %.9g, \"head\": [%.9g, %.9g, %.9g, %.9g], \"experts\": [", i ? ", " : "", i, sqrt(ss), hsv[0], hsv[1], hsv[2], hsv[3]);
            for (int r = 0; r < mTOPK; ++r) fprintf(df, "%s%d", r ? ", " : "", sel[r]);
            fprintf(df, "]}");
        });
        CK(cudaStreamSynchronize(e.s));
        if (n >= (int)prompt.size()) e.prof_step();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count();
        CK(cudaMemcpy(pk.data(), e.pick, e.B8 * 4, cudaMemcpyDeviceToHost));
        for (int b = 1; b < e.B; ++b) disagree += pk[b] != pk[0];
        if (n >= (int)prompt.size() - 1) for (int b = 0; b < e.B; ++b) sig[b] = sig[b] * 1000003u + (unsigned)pk[b];
        if (n >= (int)prompt.size() - 1) out.push_back(pk[0]);
        if (n >= (int)prompt.size() && !df && !hf) { gen_us += us; ++gen_n; best_us = std::min(best_us, us); q4_times.push_back(us); }
        if (stept && n >= (int)prompt.size()) { stepv.push_back(us); if (stepv.size() == 64) { std::sort(stepv.begin(), stepv.end()); printf("steps at position %d..%d: median %.0f us, best %.0f\n", n - 63, n, stepv[32], stepv[0]); stepv.clear(); } }
        if (df) {
            CK(cudaMemcpy(lg.data(), e.logits, (size_t)nV * 4, cudaMemcpyDeviceToHost));
            std::vector<int> idx(nV); for (int i = 0; i < nV; ++i) idx[i] = i;
            std::partial_sort(idx.begin(), idx.begin() + 5, idx.end(), [&](int x, int y) { return lg[x] > lg[y] || (lg[x] == lg[y] && x < y); });
            fprintf(df, "], \"top\": [");
            for (int i = 0; i < 5; ++i) fprintf(df, "%s[%d, %.9g]", i ? ", " : "", idx[i], lg[idx[i]]);
            fprintf(df, "]}");
        }
    }
    if (df) { fprintf(df, "\n], \"generated\": ["); for (size_t i = 0; i < out.size(); ++i) fprintf(df, "%s%d", i ? ", " : "", out[i]); fprintf(df, "]}\n"); fclose(df); }
    if (hf) fclose(hf);
    q4_times_out();
    printf("generated:"); for (int t : out) printf(" %d", t); printf("\n");
    if (verify > 0) {
        // --verify C: the prompt and what stream 0 generated, again, as chunks of C columns with the head on every
        // column, in a fresh sequence: the pick after every position against the token the steps chose there.
        const int T1 = (int)prompt.size() - 1, fresh = streams;
        std::vector<int> seq(total); for (int n = 0; n < total; ++n) seq[n] = n <= T1 ? ptok(n, 0) : out[n - T1 - 1];
        // Q4_EXITV: the verify pass only, so what it checks against was generated at full depth. Setting Q4_EXIT for a
        // whole run and then verifying it compares a shallow run with itself, which agrees perfectly and says nothing.
        if (getenv("Q4_EXITV")) e.exit_at = atoi(getenv("Q4_EXITV"));
        e.configure(verify); e.csegs = 1;
        cudaGraphExec_t cg = getenv("Q4_NOGRAPH") ? nullptr : e.capture_chunk(verify);
        int differ = 0, checked = 0, launches = 0, first = -1; double msv = 0;
        for (int p0 = 0; p0 < total; p0 += verify) {
            const int n = std::min(verify, total - p0);
            e.chunk_clear(); e.chunk_seg(0, fresh, p0, seq.data() + p0, n, 0, p0 >= 1 ? seq[p0 - 1] : tEOS, p0 >= 2 ? seq[p0 - 2] : tEOS);
            CK(cudaStreamSynchronize(e.s)); const auto a = std::chrono::steady_clock::now();
            if (cg) CK(cudaGraphLaunch(cg, e.s)); else e.chunk(verify);
            CK(cudaStreamSynchronize(e.s)); msv += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); ++launches;
            for (int i = 0; i < n; ++i) if (p0 + i >= T1) { ++checked; if (e.hpick[i] != out[p0 + i - T1]) { ++differ; if (first < 0) first = p0 + i - T1; } }
        }
        printf("verify: chunks of %d columns with the head: %d picks checked against the steps, %d differ%s; %d launches, %.3f ms per launch\n",
               verify, checked, differ, differ ? (" (first at generated token " + std::to_string(first) + ")").c_str() : "", launches, msv / launches);
    }
    { printf("signatures:"); for (int b = 0; b < streams; ++b) printf(" %08x", sig[b]); printf("\n"); }
    if (e.prof && gen_n) {
        std::vector<std::pair<double, std::string>> v; double sum = 0;
        for (const auto &kv : e.pt) { v.push_back({kv.second, kv.first}); sum += kv.second; }
        std::sort(v.rbegin(), v.rend());
        for (const auto &x : v) printf("  %-28s %9.1f us  %5.1f %%\n", x.second.c_str(), x.first, 100 * x.first / sum);
        printf("  %-28s %9.1f us per step (each stage alone, mean of 32 launches, best step)\n", "sum", sum);
    }
    if (streams > 1) printf("streams that disagree with stream 0: %d\n", disagree);
    if (gen_n && !e.prof) printf("%.1f us/step mean, %.1f best, over %d generated tokens (%d streams, %.1f tokens/s at the mean)%s\n", gen_us / gen_n, best_us, gen_n, streams, streams * 1e6 / (gen_us / gen_n), e.graph ? "" : " [no graph]");
    if (widthmap) {
        // --widthmap: what each stage costs in a launch of 1, 2, 3, 4, 6 and 8 columns - the launch with the stage
        // left out against the whole one, every width in this one process (the skip map by environment variable loads
        // the model once a stage and a width). A launch of two columns cost 0.67 ms more than one of one when a
        // column's own bytes are 0.25 ms; this says which stages the rest is in. The tokens mean nothing afterwards.
        const int T1 = (int)prompt.size() - 1, fresh = streams;
        std::vector<int> seq(total); for (int n = 0; n < total; ++n) seq[n] = n <= T1 ? ptok(n, 0) : out[n - T1 - 1];
        // Q4_WMAP=128,256: these widths instead, and Q4_WMFROM: the position the launches start from (past 2,048 the
        // attention chooses what it reads).
        std::vector<int> widths{1, 2, 3, 4, 6, 8}; if (const char *v = getenv("Q4_WMAP")) { widths.clear(); for (const char *q = v; *q; q = strchr(q, ',') ? strchr(q, ',') + 1 : "") widths.push_back(atoi(q)); }
        const int NW = (int)widths.size(), from = getenv("Q4_WMFROM") ? atoi(getenv("Q4_WMFROM")) : 0;
        std::vector<std::string> stages; std::map<std::string, std::vector<double>> cost; std::vector<double> basems(NW);
        const auto timed = [&](int W) {
            cudaGraphExec_t cg = e.capture_chunk(W); double best = 1e30;
            for (int rep = 0; rep < 2; ++rep) {
                double ms = 0; int n = 0;
                for (int p0 = from; p0 + W <= total && n < 40; p0 += W, ++n) {
                    e.chunk_clear(); e.chunk_seg(0, fresh, p0, seq.data() + p0, W, 0, p0 >= 1 ? seq[p0 - 1] : tEOS, p0 >= 2 ? seq[p0 - 2] : tEOS);
                    CK(cudaStreamSynchronize(e.s)); const auto a = std::chrono::steady_clock::now();
                    CK(cudaGraphLaunch(cg, e.s)); CK(cudaStreamSynchronize(e.s));
                    const double t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count();
                    if (n >= 2) ms += t;
                }
                if (n > 2) best = std::min(best, ms / (n - 2));
            }
            CK(cudaGraphExecDestroy(cg));
            return best;
        };
        for (int w = 0; w < NW; ++w) {
            e.configure(widths[w]); e.csegs = 1;
            e.skip = "\x01"; e.names.clear(); basems[w] = timed(widths[w]);
            if (w == 0) stages.assign(e.names.begin(), e.names.end());
            for (const std::string &st : stages) { e.skip = st.c_str(); cost[st].push_back(basems[w] - timed(widths[w])); }
        }
        e.skip = nullptr;
        printf("widthmap: ms a launch a stage accounts for, by columns\n  %-28s", "stage");
        for (int w = 0; w < NW; ++w) printf(" %7d", widths[w]);
        printf("\n  %-28s", "the whole launch");
        for (int w = 0; w < NW; ++w) printf(" %7.3f", basems[w]);
        printf("\n");
        std::sort(stages.begin(), stages.end(), [&](const std::string &a, const std::string &b) { return cost[a][NW - 1] > cost[b][NW - 1]; });
        for (const std::string &st : stages) { printf("  %-28s", st.c_str()); for (int w = 0; w < NW; ++w) printf(" %7.3f", cost[st][w]); printf("\n"); }
    }
    if (benchm) e.bench();
    e.seld_write();
    return 0;
}
#endif
