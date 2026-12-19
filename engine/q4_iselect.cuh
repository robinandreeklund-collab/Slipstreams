// Attention select for every launch width: block scores on the tensor cores, and the choice from one read of the scores.
// Include in namespace q4 after q4_rlog.cuh (hf2) and mma_f16.
// Scores: queries and block keys rounded to 16-bit floats, a head's sum one chain of eight steps of sixteen in 32 bits, the
// four heads (h0 + h1) + (h2 + h3). Tiles of 16 keys by two columns of four heads, whatever the launch: the same bits.
//   steps / narrow  k4_iscore<1>   <<<n * per, 256>>>                     per = (ctx / aRATIO + 127) / 128
//   wide            k4_iscore<64, ISG> <<<(n + 63) / 64 * ((per + ISG - 1) / ISG), 256, 65536>>>  (needs cudaFuncSetAttribute)
//   A wide block loads the queries of its 64 columns once and takes ISG times 128 keys with them.
// Choice: k4_ichoose <<<n, 256, choose_bytes(ctx)>>>, ascending, ties to the older block (needs cudaFuncSetAttribute above 48 KB).
constexpr int ISG = 4;
template <int NC, int KG = 1>
__global__ void k4_iscore(const float *iqb, const float *IG, float *score, const int *posd, const Room rm, int ctx, const Col *cc, int B) { PDL_WAIT();
    extern __shared__ __align__(16) unsigned char isq[];
    static_assert(aIH == 4 && aID == 128, "two columns of four heads a tile"); constexpr int NP = (NC + 1) / 2;
    const int nb = ctx / aRATIO, per = ((nb + 127) / 128 + KG - 1) / KG, k0 = blockIdx.x % per * 128 * KG, b0 = blockIdx.x / per * NC, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, w = threadIdx.x >> 5;
    __shared__ int2 col[NC];                                 // slot (-1: nothing to score), finished blocks
    if (threadIdx.x < NC) {
        const int b = b0 + threadIdx.x; int slot = -1, done = 0;
        if (b < B) { const int pos = cc ? cc[b].pos : posd[b]; slot = cc ? cc[b].slot : b; done = (pos + 1) / aRATIO; if (done <= aCAP || done <= k0) slot = -1; }
        col[threadIdx.x] = make_int2(slot, done);
    }
    uint2 *sx = (uint2 *)isq, q1[NC == 1 ? 8 : 1];           // wide: [pair][step][lane]
    const auto half4 = [](float4 v) { return make_uint2(hf2(v.x, v.y), hf2(v.z, v.w)); };
    if (NC == 1) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) q1[NC == 1 ? i : 0] = g < 4 ? half4(*(const float4 *)(iqb + ((size_t)b0 * aIH + g) * aID + i * 16 + 4 * t)) : make_uint2(0, 0);
    } else for (int i = threadIdx.x; i < NP * 256; i += 256) {
        const int b = b0 + (i >> 8) * 2 + ((i & 31) >> 4), h = (i & 15) >> 2;
        sx[i] = b < B ? half4(*(const float4 *)(iqb + ((size_t)b * aIH + h) * aID + ((i >> 5) & 7) * 16 + 4 * (i & 3))) : make_uint2(0, 0);
    }
    __syncthreads();
    for (int c0 = 0, sb; c0 < NC; ) {                        // the columns' slots one after another (a prompt's launch has one or two)
        if ((sb = col[c0].x) < 0) { ++c0; continue; }
        int top = 0, next = NC; bool first = true;
        for (int c = 0; c < NC; ++c) { if (col[c].x == sb) { top = max(top, col[c].y); if (c < c0) first = false; } else if (c > c0 && next == NC) next = c; }
        c0 = next; if (!first) continue;                     // a slot met before
        #pragma unroll 1
        for (int k = k0; k < min(k0 + 128 * KG, top); k += 128) {
        const int ka = k + w * 16 + g, kb = ka + 8; uint4 a[8];
        const float *G = IG + (rm.at(sb) / aRATIO) * aID + 4 * t;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint2 x = ka < top ? half4(*(const float4 *)(G + (size_t)ka * aID + i * 16)) : make_uint2(0, 0), y = kb < top ? half4(*(const float4 *)(G + (size_t)kb * aID + i * 16)) : make_uint2(0, 0);
            a[i] = make_uint4(x.x, y.x, x.y, y.y);
        }
        for (int p = 0; p < NP; ++p) {
            const int b = p * 2 + (t >> 1); const int2 me = b < NC ? col[b] : make_int2(-1, 0);
            float d[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int i = 0; i < 8; ++i) { const uint2 q = NC == 1 ? q1[NC == 1 ? i : 0] : sx[(p * 8 + i) * 32 + lane]; mma_f16(d, a[i].x, a[i].y, a[i].z, a[i].w, q.x, q.y); }
            float u = fmaxf(d[0], 0.0f) + fmaxf(d[1], 0.0f), v = fmaxf(d[2], 0.0f) + fmaxf(d[3], 0.0f);
            u += __shfl_xor_sync(0xffffffffu, u, 1); v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (!(t & 1) && me.x == sb) { float *s = score + (size_t)(b0 + b) * nb; if (ka < me.y) s[ka] = u; if (kb < me.y) s[kb] = v; }
        }
        }
    }
}
// A byte of the scores' bits at a time, by counting, for what the fast one does not hold: more than CHM blocks, a threshold far below the best, many ties.
__device__ __noinline__ void choose_slow(const float *score, int *list, int b, int done, int ctx, int *hist, int *wt, unsigned *pickp, int *leftp, int *tiesp) {
    const int t = threadIdx.x, lane = t & 31, w = t >> 5; unsigned &pick = *pickp; int &left = *leftp, &ties = *tiesp;
    const float *sc = score + (size_t)b * (ctx / aRATIO);
    const auto bits = [&](int i) { return __float_as_uint(sc[i] + 0.0f); };
    if (t == 0) left = aCAP;
    unsigned pre = 0;
    for (int sh = 24; sh >= 0; sh -= 8) {
        hist[t] = 0;
        __syncthreads();
        for (int i = t; i < done; i += 256) { const unsigned u = bits(i); if (sh == 24 || u >> (sh + 8) == pre) atomicAdd(&hist[u >> sh & 255], 1); }
        __syncthreads();
        if (w == 0) {                                        // lane l: the eight bins from 255 - 8 l down
            const int need = left; int sum = 0;
            #pragma unroll
            for (int i = 0; i < 8; ++i) sum += hist[255 - 8 * lane - i];
            int inc = sum;
            #pragma unroll
            for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
            int before = inc - sum;
            if (before < need && need <= inc) for (int i = 0; i < 8; ++i) {
                const int v = 255 - 8 * lane - i, h = hist[v];
                if (before + h >= need) { pick = pre << 8 | v; left = need - before; ties = h; break; }
                before += h;
            }
        }
        __syncthreads();
        pre = pick;
        __syncthreads();
    }
    static_assert(aMOST <= 256 * 256, "keep has 256 marks a thread, 65,536 blocks in all");   // the longest context (Engine4) is exactly that many
    const int per = (done + 255) / 256, i0 = t * per, want = left, nt = ties; unsigned keep[8] = {}; int n = 0;
    for (int j = 0; j < per && i0 + j < done; ++j) {
        const unsigned u = bits(i0 + j); bool k = u > pre;
        if (u == pre) { k = true; if (nt > want) { int r = 0; for (int o = 0; o < i0 + j; ++o) r += bits(o) == pre; k = r < want; } }
        if (k) { keep[j >> 5] |= 1u << (j & 31); ++n; }
    }
    int inc = n;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
    if (lane == 31) wt[w] = inc;
    __syncthreads();
    int at = inc - n; for (int i = 0; i < w; ++i) at += wt[i];
    for (int j = 0; j < per; ++j) if (keep[j >> 5] >> (j & 31) & 1) list[(size_t)b * aCAP + at++] = i0 + j;
}

constexpr int CHM = 40960, CHB = 1024, CHE = 384;            // blocks held, bins below the best score, scores of the threshold's bin
inline size_t choose_bytes(int ctx) { const int n = ctx / aRATIO; return n <= CHM ? (size_t)((n + 7) / 8 * 8) * 2 : 8; }
// The scores' upper 16 bits (128 steps an octave) in shared memory. Counted from the best down in CHB bins the aCAP-th falls
// in one of them; only that bin's scores are told apart by all their bits, ties to the older block.
__global__ void k4_ichoose(const float *score, int *list, const int *posd, int ctx, const Col *cc) { PDL_WAIT();
    extern __shared__ __align__(8) unsigned short hi[];
    __shared__ __align__(16) int hist[CHB]; __shared__ int wt[8], left, ties, fb; __shared__ unsigned pick, ev[CHE]; __shared__ int ei[CHE], ne;
    const int b = blockIdx.x; if (cc && cc[b].slot < 0) return;
    const int pos = cc ? cc[b].pos : posd[b], done = (pos + 1) / aRATIO, t = threadIdx.x, lane = t & 31, w = t >> 5; if (done <= aCAP) return;
    if (ctx / aRATIO > CHM) { choose_slow(score, list, b, done, ctx, hist, wt, &pick, &left, &ties); return; }
    const float *sc = score + (size_t)b * (ctx / aRATIO); int mx = 0;
    #pragma unroll 4
    for (int i = t * 4; i < done; i += 1024) {
        const float4 v = *(const float4 *)(sc + i);
        const unsigned h[4] = {__float_as_uint(v.x + 0.0f) >> 16, __float_as_uint(v.y + 0.0f) >> 16, __float_as_uint(v.z + 0.0f) >> 16, __float_as_uint(v.w + 0.0f) >> 16};
        *(ushort4 *)(hi + i) = make_ushort4(h[0], h[1], h[2], h[3]);
        #pragma unroll
        for (int e = 0; e < 4; ++e) if (i + e < done) mx = max(mx, (int)h[e]);
    }
    #pragma unroll
    for (int e = 0; e < CHB / 256; ++e) hist[t + 256 * e] = 0;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = max(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) wt[w] = mx;
    if (t == 0) { fb = -1; ne = 0; }
    __syncthreads();
    #pragma unroll
    for (int o = 0; o < 8; ++o) mx = max(mx, wt[o]);
    #pragma unroll 4
    for (int i = t * 4; i < done; i += 1024) {
        const ushort4 v = *(const ushort4 *)(hi + i); const int h[4] = {v.x, v.y, v.z, v.w};
        #pragma unroll
        for (int e = 0; e < 4; ++e) if (i + e < done && mx - h[e] < CHB) atomicAdd(&hist[mx - h[e]], 1);
    }
    __syncthreads();
    int n4 = 0; const int4 hv = *(const int4 *)(hist + t * 4); n4 = hv.x + hv.y + hv.z + hv.w;
    int inc = n4;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
    __syncthreads();
    if (lane == 31) wt[w] = inc;
    __syncthreads();
    int before = inc - n4; for (int o = 0; o < w; ++o) before += wt[o];
    if (before < aCAP && before + n4 >= aCAP) {
        const int h[4] = {hv.x, hv.y, hv.z, hv.w}; int e = 0;
        while (before + h[e] < aCAP) before += h[e++];
        fb = t * 4 + e; left = aCAP - before; ties = h[e];
    }
    __syncthreads();
    const int bin = fb, need = left, nt = ties;
    __syncthreads();
    if (bin < 0 || nt > CHE) { choose_slow(score, list, b, done, ctx, hist, wt, &pick, &left, &ties); return; }
    const int pre = mx - bin;
    if (need < nt) {                                         // the bin's best by all bits are raised above it
        for (int i = t; i < done; i += 256) if (hi[i] == pre) { const int e = atomicAdd(&ne, 1); ei[e] = i; ev[e] = __float_as_uint(sc[i] + 0.0f); }
        __syncthreads();
        for (int e = t; e < nt; e += 256) { int r = 0; const unsigned u = ev[e]; const int x = ei[e]; for (int o = 0; o < nt; ++o) r += ev[o] > u || (ev[o] == u && ei[o] < x); if (r < need) hi[x] = 0xffff; }
        __syncthreads();
    }
    const int lim = need < nt ? pre + 1 : pre, pert = (done + 255) / 256, i0 = t * pert; unsigned keep[5] = {}; int n = 0;
    for (int j = 0; j < pert && i0 + j < done; ++j) if (hi[i0 + j] >= lim) { keep[j >> 5] |= 1u << (j & 31); ++n; }
    inc = n;
    #pragma unroll
    for (int o = 1; o < 32; o <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
    if (lane == 31) wt[w] = inc;
    __syncthreads();
    int to = inc - n; for (int i = 0; i < w; ++i) to += wt[i];
    for (int q = 0; q < 5; ++q) for (unsigned m = keep[q]; m; m &= m - 1) list[(size_t)b * aCAP + to++] = i0 + q * 32 + __ffs(m) - 1;
}
