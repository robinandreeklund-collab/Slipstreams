// A matrix product of a wide chunk: k_mmq's integers, so its output to the bit, with a tile of weights unpacked once for 8 WC
// columns instead of once for 32 (q4_dense.cuh, for a vector with one scale). The inputs lie in shared memory 512 values at a
// time, a warp has a set of 16 rows and its sums in registers, and the next slice's inputs and weights are asked for before
// the products and put in place after them.
//   <<<nr * nc, RW * 32, WC * 4096>>>   nr = ceil(N / 16 / RW), nc = ceil(B / (8 * WC))
template <int CODE> __device__ __forceinline__ void unp1(const uint4 *wn, int m, uint32_t *a) {   // the m-th of a tile's sixteen operands, as k_mmq's
    constexpr int KS = CODE == 2 ? 12 : CODE == 3 ? 6 : 8, CW = CODE == 2 ? 24 : CODE == 3 ? 12 : 16, WL = CODE == 2 ? 6 : CODE == 3 ? 7 : 8;
    const auto W = [&](int i) { const uint4 v = wn[i >> 2]; return (i & 3) == 0 ? v.x : (i & 3) == 1 ? v.y : (i & 3) == 2 ? v.z : v.w; };
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int bit = (63 - (m * 4 + i)) * KS, i0 = bit >> 5, sh = bit & 31;
        uint32_t x = sh ? __funnelshift_r(W(i0), W((i0 + 1) % CW), sh) : W(i0);
        if (CODE == 2) { const uint32_t r1 = x * (i == 0 ? 0x229C08B7u : i == 1 ? 0x1721C301u : i == 2 ? 0x1CBE79B1u : 0xEF93FDEDu); a[i] = (r1 & 0x87878787u) * 0x11u + r1; continue; }
        if (CODE == 3) x &= 0x00FFFFFFu;
        const uint32_t A = x * (i == 0 ? 0xA4B0A0D3u : i == 1 ? 0x56A38BFBu : i == 2 ? 0x67BC822Du : 0xED744423u);
        uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
        if (CODE == 4) c += (x * (i == 0 ? 0xCA260199u : i == 1 ? 0xE0A3BAE7u : i == 2 ? 0x30541CA5u : 0x6764AA37u)) & 0x0F0F0F0Fu;
        const uint32_t fw = W((CW / 4 + (m >> 2)) % WL * 4 + (m & 3));
        a[i] = c + ((i == 0 ? fw << 2 : i == 1 ? fw : fw >> (2 * i - 2)) & 0x0C0C0C0Cu);
    }
}
template <int CODE, int WC, int RW>
__global__ void __launch_bounds__(RW * 32, 1) k_mmw(const unsigned char *T, const signed char *x8, const float *xt, const float *srow, float *y, int N, int K, int B, int ystride, int rnd) {
    PDL_WAIT();
    extern __shared__ __align__(16) unsigned char mmwraw[]; uint4 *const sx = (uint4 *)mmwraw;   // [eight][8 of 64 bytes][lane]
    constexpr int WL = CODE == 2 ? 6 : CODE == 3 ? 7 : 8, NX = (WC * 8 + RW - 1) / RW; constexpr float CEN = CODE == 2 ? 32347.0f / 256.0f : CODE == 3 ? 21.0f : 28.5f;
    const int KT = K / 512, nc = (B + 8 * WC - 1) / (8 * WC), rb = blockIdx.x / nc, c0 = blockIdx.x % nc * 8 * WC, x = threadIdx.x, lane = x & 31, g = lane >> 2, t = lane & 3, warp = x >> 5;
    const int rs = rb * RW + warp; const bool live = rs < N / 16;
    int acc[WC][4]; uint4 wn[WL], nx[NX];
    #pragma unroll
    for (int c = 0; c < WC; ++c) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0;
    const auto ask = [&](int z) {
        const uint4 *p = (const uint4 *)(T + ((size_t)(live ? rs : 0) * KT + z) * WL * 512) + lane;
        #pragma unroll
        for (int i = 0; i < WL; ++i) wn[i] = p[i * 32];
        #pragma unroll
        for (int i = 0; i < NX; ++i) { const int u = warp + i * RW, b = c0 + (u >> 3) * 8 + g; nx[i] = u < WC * 8 && b < B ? *(const uint4 *)(x8 + (size_t)b * K + z * 512 + (u & 7) * 64 + 16 * t) : make_uint4(0, 0, 0, 0); }
    };
    ask(0);
    #pragma unroll 1
    for (int z = 0; z < KT; ++z) {
        if (z) __syncthreads();
        #pragma unroll
        for (int i = 0; i < NX; ++i) { const int u = warp + i * RW; if (u < WC * 8) sx[u * 32 + lane] = nx[i]; }
        uint4 w[WL];
        #pragma unroll
        for (int i = 0; i < WL; ++i) w[i] = wn[i];
        __syncthreads();
        if (z + 1 < KT) ask(z + 1);
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            uint32_t u[4]; unp1<CODE>(w, m, u);
            #pragma unroll
            for (int c = 0; c < WC; ++c) { const uint2 v = ((const uint2 *)&sx[(c * 8 + (m >> 1)) * 32 + lane])[m & 1]; mma_u8s8(acc[c], u, v.x, v.y); }
        }
    }
    if (!live) return;
    const int r0 = rs * 16 + g; const float s0 = srow[r0], s1 = srow[r0 + 8];
    #pragma unroll
    for (int c = 0; c < WC; ++c)
        #pragma unroll
        for (int i = 0; i < 2; ++i) {                        // the roundings of k_mmq, in its order
            const int b = c0 + c * 8 + 2 * t + i; if (b >= B) continue;
            const float2 q = *(const float2 *)(xt + (size_t)b * 2); const float cc = CEN * (float)__float_as_int(q.x);
            float v0 = ((float)acc[c][i] - cc) * (q.y * s0), v1 = ((float)acc[c][2 + i] - cc) * (q.y * s1);
            if (rnd) { v0 = bf16r(v0); v1 = bf16r(v1); }
            float *ys = y + (size_t)b * ystride + r0; ys[0] = v0; ys[8] = v1;
        }
}
