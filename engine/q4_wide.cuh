// The experts of a wide launch (384 columns and more): the grouping for up to 4,096 columns, and products whose block
// unpacks a weight tile once for 32 columns (four jobs of eight). The same tables and the same floats as k4_groupw and
// k_mmw. Included in q4.cu, inside namespace q4.
//   k4_grpa<<<(B + 63) / 64, 256>>>, k4_grpb<<<1, 256>>>, k4_grpc<<<(B + 63) / 64, 256>>>; wide_cap(B, 4) wide jobs at most
//   gate+up: k_mms<C, 4, true, 4>, 512 threads, 65,536 bytes of shared memory; down: k_mmz<C, 4, false>, 256 threads, 16,384
struct WJob { int expert, job0, n, pad; };                    // n consecutive jobs of eight (one expert)
inline int wide_cap(int B, int WT) { return (B * mTOPK / 8 + mE) / WT + mE; }
constexpr int TC = 64, TMAX = 64;                             // columns a tile, tiles at most
__global__ void k4_grpa(const int *sel, int B, unsigned *mask, unsigned short *cnt) { PDL_WAIT();
    __shared__ unsigned m[mE][2]; const int e = threadIdx.x, t = blockIdx.x, q0 = t * TC * mTOPK, q1 = min(B * mTOPK, q0 + TC * mTOPK);
    m[e][0] = m[e][1] = 0; __syncthreads();
    for (int q = q0 + e; q < q1; q += mE) { const int x = sel[q], c = (q - q0) / mTOPK; if (x >= 0 && x < mE) atomicOr(&m[x][c >> 5], 1u << (c & 31)); }
    __syncthreads();
    ((uint2 *)mask)[t * mE + e] = make_uint2(m[e][0], m[e][1]); cnt[e * TMAX + t] = (unsigned short)(__popc(m[e][0]) + __popc(m[e][1]));
}
__device__ __forceinline__ int scan256(int v, int *wtot, int &total) {   // exclusive scan over 256 threads
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5; int inc = v;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int u = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += u; }
    if (lane == 31) wtot[w] = inc;
    __syncthreads();
    int b = inc - v; total = 0;
    #pragma unroll
    for (int o = 0; o < 8; ++o) { if (o < w) b += wtot[o]; total += wtot[o]; }
    __syncthreads(); return b;
}
__global__ void k4_grpb(int B, const unsigned short *cnt, unsigned short *pre, int *base, XJob *j1, XJob *j2, int *njobs, WJob *wj, int *nwj, int WT) { PDL_WAIT();
    __shared__ int wtot[8]; const int e = threadIdx.x, nt = (B + TC - 1) / TC;
    ushort4 v[TMAX / 4]; const ushort4 *p = (const ushort4 *)(cnt + e * TMAX);
    #pragma unroll
    for (int i = 0; i < TMAX / 4; ++i) v[i] = i * 4 < nt ? p[i] : make_ushort4(0, 0, 0, 0);
    int n = 0; ushort4 *o = (ushort4 *)(pre + e * TMAX);
    #pragma unroll
    for (int i = 0; i < TMAX / 4; ++i) if (i * 4 < nt) {
        const unsigned short a = n, b = a + (i * 4 + 0 < nt ? v[i].x : 0), c = b + (i * 4 + 1 < nt ? v[i].y : 0), d = c + (i * 4 + 2 < nt ? v[i].z : 0);
        o[i] = make_ushort4(a, b, c, d); n = d + (i * 4 + 3 < nt ? v[i].w : 0);
    }
    int tj, tw; const int c = (n + 7) / 8, b = scan256(c, wtot, tj), w = (c + WT - 1) / WT, bw = scan256(w, wtot, tw);
    base[e] = b;
    for (int s = n; s < c * 8; ++s) { j1[b + s / 8].stream[s & 7] = -1; j2[b + s / 8].stream[s & 7] = -1; }
    for (int i = 0; i < w; ++i) *(int4 *)&wj[bw + i] = make_int4(e, b + i * WT, min(WT, c - i * WT), 0);
    if (e == 0) { *njobs = tj; *nwj = tw; }
}
__global__ void k4_grpc(const int *sel, int B, const unsigned *mask, const unsigned short *pre, const int *base, XJob *j1, XJob *j2, int *loc) { PDL_WAIT();
    const int t = blockIdx.x, q0 = t * TC * mTOPK, q1 = min(B * mTOPK, q0 + TC * mTOPK);
    for (int q = q0 + threadIdx.x; q < q1; q += blockDim.x) {
        const int x = sel[q], c = (q - q0) / mTOPK; if (x < 0 || x >= mE) continue;
        const uint2 m = ((const uint2 *)mask)[t * mE + x]; const unsigned lo = (1u << (c & 31)) - 1u;
        const int r = pre[x * TMAX + t] + (c < 32 ? __popc(m.x & lo) : __popc(m.x) + __popc(m.y & lo)), at = base[x] * 8 + r;
        loc[q] = at; XJob &a = j1[at >> 3], &z = j2[at >> 3];
        a.stream[at & 7] = q / mTOPK; z.stream[at & 7] = at; if ((at & 7) == 0) a.expert = z.expert = x;
    }
}
template <int CODE, int WCT, bool GS, bool YH = false>      // YH: y in 16-bit floats, rounded as hround
__global__ void k_mmz(const unsigned char *T, const signed char *x8, const float *xt, const float *srow, float *y, const XJob *jobs,
                      const WJob *wj, int N, int K, int nw, int RW, int ystride, int xts, const int *nwj) { PDL_WAIT();
    extern __shared__ __align__(16) unsigned char wxraw[];
    uint4 *sx = (uint4 *)wxraw;                                // [column tile][8 of 64 bytes][lane]
    constexpr int W = CODE == 2 ? 24 : CODE == 3 ? 28 : 32, KS = CODE == 2 ? 12 : CODE == 3 ? 6 : 8, CW = CODE == 2 ? 24 : CODE == 3 ? 12 : 16, WL = W / 4;
    constexpr float CEN = CODE == 2 ? 32347.0f / 256.0f : CODE == 3 ? 21.0f : 28.5f;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5, rb = blockIdx.x / nw, KT = K / 512;
    const int iw = blockIdx.x % nw; if (iw >= *nwj) return; const WJob J = wj[iw];
    const int rs = rb * RW + warp; const bool live = rs < N / 16;
    T += (size_t)J.expert * (N / 16) * KT * WL * 512; srow += (size_t)J.expert * N;
    int st[WCT][2];                                          // the lane's two streams a column tile
    #pragma unroll
    for (int c = 0; c < WCT; ++c) { st[c][0] = st[c][1] = -1; if (c < J.n) { st[c][0] = jobs[J.job0 + c].stream[2 * t]; st[c][1] = jobs[J.job0 + c].stream[2 * t + 1]; } }
    float f[WCT][4];
    #pragma unroll
    for (int c = 0; c < WCT; ++c) f[c][0] = f[c][1] = f[c][2] = f[c][3] = 0.0f;
    int acc[WCT][4];
    #pragma unroll 1
    for (int kt = 0; kt < KT; ++kt) {
        uint4 wn[WL];
        if (live) {
            const uint4 *p = (const uint4 *)(T + ((size_t)rs * KT + kt) * WL * 512) + lane;
            #pragma unroll
            for (int i = 0; i < WL; ++i) wn[i] = p[i * 32];
        }
        for (int i = threadIdx.x; i < J.n * 256; i += blockDim.x) {
            const int c = i >> 8, q = (i >> 5) & 7, l = i & 31, s = jobs[J.job0 + c].stream[l >> 2];
            sx[i] = s < 0 ? make_uint4(0, 0, 0, 0) : *(const uint4 *)(x8 + (size_t)s * K + kt * 512 + q * 64 + 16 * (l & 3));
        }
        __syncthreads();
        if (live) {
            uint32_t w[CW]; uint4 fw4[4];
            #pragma unroll
            for (int i = 0; i < CW / 4; ++i) { w[4 * i] = wn[i].x; w[4 * i + 1] = wn[i].y; w[4 * i + 2] = wn[i].z; w[4 * i + 3] = wn[i].w; }
            #pragma unroll
            for (int i = 0; i < 4; ++i) fw4[i] = wn[(CW / 4 + i) % WL];
            if (GS || kt == 0) {
                #pragma unroll
                for (int c = 0; c < WCT; ++c) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0;
            }
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                uint32_t a[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int bit = (63 - (m * 4 + i)) * KS, i0 = bit >> 5, sh = bit & 31;
                    uint32_t x = sh ? __funnelshift_r(w[i0], w[(i0 + 1) % CW], sh) : w[i0];
                    if (CODE == 2) { const uint32_t r1 = x * (i == 0 ? 0x229C08B7u : i == 1 ? 0x1721C301u : i == 2 ? 0x1CBE79B1u : 0xEF93FDEDu); a[i] = (r1 & 0x87878787u) * 0x11u + r1; continue; }
                    if (CODE == 3) x &= 0x00FFFFFFu;
                    const uint32_t A = x * (i == 0 ? 0xA4B0A0D3u : i == 1 ? 0x56A38BFBu : i == 2 ? 0x67BC822Du : 0xED744423u);
                    uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
                    if (CODE == 4) c += (x * (i == 0 ? 0xCA260199u : i == 1 ? 0xE0A3BAE7u : i == 2 ? 0x30541CA5u : 0x6764AA37u)) & 0x0F0F0F0Fu;
                    const uint4 fq = fw4[m >> 2]; const uint32_t fw = (m & 3) == 0 ? fq.x : (m & 3) == 1 ? fq.y : (m & 3) == 2 ? fq.z : fq.w;
                    a[i] = c + ((i == 0 ? fw << 2 : i == 1 ? fw : fw >> (2 * i - 2)) & 0x0C0C0C0Cu);
                }
                #pragma unroll
                for (int c = 0; c < WCT; ++c) if (c < J.n) {
                    const uint2 x = *(const uint2 *)((const char *)&sx[(c * 8 + (m >> 1)) * 32 + lane] + (m & 1) * 8);
                    mma_u8s8(acc[c], a, x.x, x.y);
                }
            }
            if (GS) {
                #pragma unroll
                for (int c = 0; c < WCT; ++c) if (c < J.n) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float2 xs = st[c][j] >= 0 ? *(const float2 *)(xt + (size_t)st[c][j] * xts + kt * 2) : make_float2(0, 0);
                        const float c0 = CEN * (float)__float_as_int(xs.x);
                        f[c][j] = __fadd_rn(f[c][j], __fmul_rn((float)acc[c][j] - c0, xs.y)); f[c][2 + j] = __fadd_rn(f[c][2 + j], __fmul_rn((float)acc[c][2 + j] - c0, xs.y));   // two roundings, as k_mmw
                    }
                }
            }
        }
        if (kt + 1 < KT) __syncthreads();
    }
    if (!live) return;
    const int r0 = rs * 16 + g, r1 = r0 + 8; const float s0 = srow[r0], s1 = srow[r1];
    #pragma unroll
    for (int c = 0; c < WCT; ++c) if (c < J.n) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (st[c][j] < 0) continue;
            float *ys = y + ((size_t)(J.job0 + c) * 8 + 2 * t + j) * ystride;
            if (GS) { ys[r0] = f[c][j] * s0; ys[r1] = f[c][2 + j] * s1; }
            else { const float2 xs = *(const float2 *)(xt + (size_t)st[c][j] * xts); const float cc = CEN * (float)__float_as_int(xs.x);
                   const float v0 = ((float)acc[c][j] - cc) * (xs.y * s0), v1 = ((float)acc[c][2 + j] - cc) * (xs.y * s1);
                   if (YH) { __half *yh = (__half *)y + ((size_t)(J.job0 + c) * 8 + 2 * t + j) * ystride; yh[r0] = __float2half_rn(v0); yh[r1] = __float2half_rn(v1); }
                   else { ys[r0] = v0; ys[r1] = v1; } }
        }
    }
}

// k_mms: all of the job's inputs in shared memory first ([kt][column tile][8][lane]), then a warp goes through MS sets of 16 rows alone, no
// barrier between them, the next weights asked for while it computes.
template <int CODE, int WCT, bool GS, int MS>
__global__ void k_mms(const unsigned char *T, const signed char *x8, const float *xt, const float *srow, float *y, const XJob *jobs,
                      const WJob *wj, int N, int K, int nw, int RW, int ystride, int xts, const int *nwj) { PDL_WAIT();
    extern __shared__ __align__(16) unsigned char wxraw[];
    uint4 *sx = (uint4 *)wxraw;                                // [column tile][8 of 64 bytes][lane]
    constexpr int W = CODE == 2 ? 24 : CODE == 3 ? 28 : 32, KS = CODE == 2 ? 12 : CODE == 3 ? 6 : 8, CW = CODE == 2 ? 24 : CODE == 3 ? 12 : 16, WL = W / 4;
    constexpr float CEN = CODE == 2 ? 32347.0f / 256.0f : CODE == 3 ? 21.0f : 28.5f;
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5, rb = blockIdx.x / nw, KT = K / 512;
    const int iw = blockIdx.x % nw; if (iw >= *nwj) return; const WJob J = wj[iw];
    T += (size_t)J.expert * (N / 16) * KT * WL * 512; srow += (size_t)J.expert * N;
    int st[WCT][2];                                          // the lane's two streams a column tile
    #pragma unroll
    for (int c = 0; c < WCT; ++c) { st[c][0] = st[c][1] = -1; if (c < J.n) { st[c][0] = jobs[J.job0 + c].stream[2 * t]; st[c][1] = jobs[J.job0 + c].stream[2 * t + 1]; } }
    for (int i = threadIdx.x; i < KT * WCT * 256; i += blockDim.x) {
        const int kt = i / (WCT * 256), c = (i >> 8) % WCT, q = (i >> 5) & 7, l = i & 31; if (c >= J.n) continue;
        const int s = jobs[J.job0 + c].stream[l >> 2];
        sx[i] = s < 0 ? make_uint4(0, 0, 0, 0) : *(const uint4 *)(x8 + (size_t)s * K + kt * 512 + q * 64 + 16 * (l & 3));
    }
    const int rs0 = (rb * RW + warp) * MS, sets = min(MS, N / 16 - rs0), all = sets * KT;
    uint4 wn[WL];
    const auto ask = [&](int u) {                            // the u-th (set, kt) of this warp
        const uint4 *p = (const uint4 *)(T + ((size_t)rs0 * KT + u) * WL * 512) + lane;
        #pragma unroll
        for (int i = 0; i < WL; ++i) wn[i] = p[i * 32];
    };
    if (sets > 0) ask(0);
    __syncthreads();
    #pragma unroll 1
    for (int e = 0, u = 0; e < sets; ++e) {
        const int rs = rs0 + e;
        float f[WCT][4]; int acc[WCT][4];
        #pragma unroll
        for (int c = 0; c < WCT; ++c) f[c][0] = f[c][1] = f[c][2] = f[c][3] = 0.0f;
        #pragma unroll 1
        for (int kt = 0; kt < KT; ++kt, ++u) {
            uint32_t w[CW]; uint4 fw4[4];
            #pragma unroll
            for (int i = 0; i < CW / 4; ++i) { w[4 * i] = wn[i].x; w[4 * i + 1] = wn[i].y; w[4 * i + 2] = wn[i].z; w[4 * i + 3] = wn[i].w; }
            #pragma unroll
            for (int i = 0; i < 4; ++i) fw4[i] = wn[(CW / 4 + i) % WL];
            if (u + 1 < all) ask(u + 1);
            if (GS || kt == 0) {
                #pragma unroll
                for (int c = 0; c < WCT; ++c) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0;
            }
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                uint32_t a[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int bit = (63 - (m * 4 + i)) * KS, i0 = bit >> 5, sh = bit & 31;
                    uint32_t x = sh ? __funnelshift_r(w[i0], w[(i0 + 1) % CW], sh) : w[i0];
                    if (CODE == 2) { const uint32_t r1 = x * (i == 0 ? 0x229C08B7u : i == 1 ? 0x1721C301u : i == 2 ? 0x1CBE79B1u : 0xEF93FDEDu); a[i] = (r1 & 0x87878787u) * 0x11u + r1; continue; }
                    if (CODE == 3) x &= 0x00FFFFFFu;
                    const uint32_t A = x * (i == 0 ? 0xA4B0A0D3u : i == 1 ? 0x56A38BFBu : i == 2 ? 0x67BC822Du : 0xED744423u);
                    uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
                    if (CODE == 4) c += (x * (i == 0 ? 0xCA260199u : i == 1 ? 0xE0A3BAE7u : i == 2 ? 0x30541CA5u : 0x6764AA37u)) & 0x0F0F0F0Fu;
                    const uint4 fq = fw4[m >> 2]; const uint32_t fw = (m & 3) == 0 ? fq.x : (m & 3) == 1 ? fq.y : (m & 3) == 2 ? fq.z : fq.w;
                    a[i] = c + ((i == 0 ? fw << 2 : i == 1 ? fw : fw >> (2 * i - 2)) & 0x0C0C0C0Cu);
                }
                #pragma unroll
                for (int c = 0; c < WCT; ++c) if (c < J.n) {
                    const uint2 x = *(const uint2 *)((const char *)&sx[((kt * WCT + c) * 8 + (m >> 1)) * 32 + lane] + (m & 1) * 8);
                    mma_u8s8(acc[c], a, x.x, x.y);
                }
            }
            if (GS) {
                #pragma unroll
                for (int c = 0; c < WCT; ++c) if (c < J.n) {
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const float2 xs = st[c][j] >= 0 ? *(const float2 *)(xt + (size_t)st[c][j] * xts + kt * 2) : make_float2(0, 0);
                        const float c0 = CEN * (float)__float_as_int(xs.x);
                        f[c][j] = __fadd_rn(f[c][j], __fmul_rn((float)acc[c][j] - c0, xs.y)); f[c][2 + j] = __fadd_rn(f[c][2 + j], __fmul_rn((float)acc[c][2 + j] - c0, xs.y));   // two roundings, as k_mmw
                    }
                }
            }
        }
    const int r0 = rs * 16 + g, r1 = r0 + 8; const float s0 = srow[r0], s1 = srow[r1];
    #pragma unroll
    for (int c = 0; c < WCT; ++c) if (c < J.n) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            if (st[c][j] < 0) continue;
            float *ys = y + ((size_t)(J.job0 + c) * 8 + 2 * t + j) * ystride;
            if (GS) { ys[r0] = f[c][j] * s0; ys[r1] = f[c][2 + j] * s1; }
            else { const float2 xs = *(const float2 *)(xt + (size_t)st[c][j] * xts); const float cc = CEN * (float)__float_as_int(xs.x);
                   ys[r0] = ((float)acc[c][j] - cc) * (xs.y * s0); ys[r1] = ((float)acc[c][2 + j] - cc) * (xs.y * s1); }
        }
    }
    }
}

