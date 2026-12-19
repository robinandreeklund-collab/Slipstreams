// The experts' products of a launch of many columns: a weight tile unpacked once for 8 WCT columns of one expert (WJob: up to WCT jobs of
// eight). The same integers and the same floats as k_mms and k_mmz. All inputs of the job, their sums and scales, and which column a slot is, lie in
// shared memory first; then a warp goes through MS sets of sixteen rows alone, the next tile's weights asked for while it computes.
// ACT: the rows are gate and value in turn; silu(gate) x value is made here and written alone, half of the numbers (k4_acted).
// Include in namespace q4 after q4_wide.cuh and q4_dense.cuh (unp). KT: slices of 512 a row; GS: a scale a slice.
//   <<<(N / 16 + RW * MS - 1) / (RW * MS) * nw, RW * 32, exp_bytes(KT, WCT)>>>
constexpr int WCJ = 6;                                        // jobs of eight a wide job: 4 slices x 6 x 4,096 bytes is what shared memory holds
constexpr size_t exp_bytes(int KT, int WCT) { return (size_t)KT * WCT * 4096 + (size_t)KT * WCT * 64 + WCT * 32; }
template <int CODE, int WCT, int KT, bool GS, int MS, bool YH, bool ACT>
__global__ void k_mmj(const unsigned char *T, const signed char *x8, const float *xt, const float *srow, float *y, const XJob *jobs, const WJob *wj, int N, int nw, int ystride, int xts, const int *nwj) { PDL_WAIT();
    extern __shared__ __align__(16) unsigned char mmjraw[];
    uint4 *const sx = (uint4 *)mmjraw; float2 *const sc = (float2 *)(mmjraw + (size_t)KT * WCT * 4096); int *const sst = (int *)(sc + KT * WCT * 8);
    constexpr int K = KT * 512, WL = CODE == 2 ? 6 : CODE == 3 ? 7 : 8; constexpr float CEN = CODE == 2 ? 32347.0f / 256.0f : CODE == 3 ? 21.0f : 28.5f;
    const int x = threadIdx.x, lane = x & 31, g = lane >> 2, t = lane & 3, warp = x >> 5, RW = blockDim.x >> 5, rb = blockIdx.x / nw, iw = blockIdx.x % nw;
    if (iw >= *nwj) return; const WJob J = wj[iw]; const int NS = J.n * 8;
    T += (size_t)J.expert * (N / 16) * KT * WL * 512; srow += (size_t)J.expert * N;
    for (int i = x; i < NS; i += blockDim.x) {
        const int s = jobs[J.job0 + (i >> 3)].stream[i & 7]; sst[i] = s;
        #pragma unroll
        for (int z = 0; z < KT; ++z) { const float2 v = s >= 0 ? *(const float2 *)(xt + (size_t)s * xts + z * 2) : make_float2(0, 0); sc[z * WCT * 8 + i] = make_float2(CEN * (float)__float_as_int(v.x), v.y); }
    }
    for (int i = x; i < KT * J.n * 256; i += blockDim.x) {
        const int c = (i >> 8) % J.n, kt = (i >> 8) / J.n, q = (i >> 5) & 7, s = jobs[J.job0 + c].stream[lane >> 2];
        sx[((kt * WCT + c) * 8 + q) * 32 + lane] = s < 0 ? make_uint4(0, 0, 0, 0) : *(const uint4 *)(x8 + (size_t)s * K + kt * 512 + q * 64 + 16 * t);
    }
    const int rs0 = (rb * RW + warp) * MS, sets = min(MS, N / 16 - rs0), all = sets * KT;
    uint4 wn[WL];
    const auto ask = [&](int u) {
        const uint4 *p = (const uint4 *)(T + ((size_t)rs0 * KT + u) * WL * 512) + lane;
        #pragma unroll
        for (int i = 0; i < WL; ++i) wn[i] = p[i * 32];
    };
    if (sets > 0) ask(0);
    __syncthreads();
    #pragma unroll 1
    for (int e = 0, u = 0; e < sets; ++e) {
        float f[WCT][4]; int acc[WCT][4];
        #pragma unroll
        for (int c = 0; c < WCT; ++c) f[c][0] = f[c][1] = f[c][2] = f[c][3] = 0.0f;
        #pragma unroll 1
        for (int kt = 0; kt < KT; ++kt, ++u) {
            uint4 w[WL];
            #pragma unroll
            for (int i = 0; i < WL; ++i) w[i] = wn[i];
            if (u + 1 < all) ask(u + 1);
            if (GS || kt == 0) {
                #pragma unroll
                for (int c = 0; c < WCT; ++c) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0;
            }
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                uint32_t a[4]; unp<CODE>(w, m, a);
                #pragma unroll
                for (int c = 0; c < WCT; ++c) if (c < J.n) { const uint2 v = ((const uint2 *)&sx[((kt * WCT + c) * 8 + (m >> 1)) * 32 + lane])[m & 1]; mma_u8s8(acc[c], a, v.x, v.y); }
            }
            if (GS) {
                #pragma unroll
                for (int c = 0; c < WCT; ++c) if (c < J.n)
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) { const float2 s = sc[(kt * WCT + c) * 8 + 2 * t + j]; f[c][j] = __fadd_rn(f[c][j], __fmul_rn((float)acc[c][j] - s.x, s.y)); f[c][2 + j] = __fadd_rn(f[c][2 + j], __fmul_rn((float)acc[c][2 + j] - s.x, s.y)); }
            }
        }
        const int r0 = (rs0 + e) * 16 + g, r1 = r0 + 8; const float s0 = srow[r0], s1 = srow[r1];
        #pragma unroll
        for (int c = 0; c < WCT; ++c) if (c < J.n)
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const int at = c * 8 + 2 * t + j; if (!ACT && sst[at] < 0) continue;
                float v0, v1;
                if (GS) { v0 = f[c][j] * s0; v1 = f[c][2 + j] * s1; } else { const float2 s = sc[at]; v0 = ((float)acc[c][j] - s.x) * (s.y * s0); v1 = ((float)acc[c][2 + j] - s.x) * (s.y * s1); }
                const size_t o = ((size_t)J.job0 * 8 + at) * ystride;
                if (ACT) {                                   // lane + 4 has the next row: even rows' lanes take r0's pair, odd rows' r1's
                    const float v = __shfl_xor_sync(0xffffffffu, g & 1 ? v0 : v1, 4);
                    if (sst[at] >= 0) y[o + ((g & 1 ? r1 : r0) >> 1)] = g & 1 ? silu(v) * v1 : silu(v0) * v;
                    continue;
                }
                if (YH) { __half *p = (__half *)y + o; p[r0] = __float2half_rn(v0); p[r1] = __float2half_rn(v1); } else { y[o + r0] = v0; y[o + r1] = v1; }
            }
    }
}
