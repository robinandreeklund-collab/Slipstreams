// A matrix product of a wide launch, all columns through one matrix: the same integers and the same floats as k_mmq with a
// scale a slice, the slices added in their order. The card does 120 G of these instructions a second, and unpacking the weights
// adds to that time, it does not hide behind it (750 instructions a tile of 16 rows by 512). So a tile is unpacked once for
// 8 WC columns: their inputs lie in shared memory a slice of 512 values at a time, with the scales (a load of those in the
// loop stopped every tile), a warp has a set of 16 rows and its sums in registers, and the next slice's inputs and weights
// are asked for before the products and put in place after them. Included in q4.cu, inside namespace q4.
//   <<<nr * nc, RW * 32, WC * 4096>>>   nr = ceil(N / 16 / RW), nc = ceil(B / (8 * WC))
template <int CODE> __device__ __forceinline__ void unp(const uint4 *wn, int m, uint32_t *a) {   // the m-th of a tile's sixteen operands, as k_mmq's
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
__global__ void __launch_bounds__(RW * 32, 1) k_mmp(const unsigned char *T, const signed char *x8, const float *xt, const float *srow, float *y, int N, int K, int B, int ystride, int xts) {
    PDL_WAIT();
    extern __shared__ __align__(16) unsigned char mmpraw[]; uint4 *const sx = (uint4 *)mmpraw;   // [eight][8 of 64 bytes][lane]
    __shared__ float2 sc[WC * 8];
    constexpr int WL = CODE == 2 ? 6 : CODE == 3 ? 7 : 8, NX = (WC * 8 + RW - 1) / RW; constexpr float CEN = CODE == 2 ? 32347.0f / 256.0f : CODE == 3 ? 21.0f : 28.5f;
    const int KT = K / 512, nc = (B + 8 * WC - 1) / (8 * WC), rb = blockIdx.x / nc, c0 = blockIdx.x % nc * 8 * WC, x = threadIdx.x, lane = x & 31, g = lane >> 2, t = lane & 3, warp = x >> 5;
    const int rs = rb * RW + warp; const bool live = rs < N / 16;
    float f[WC][4]; uint4 wn[WL], nx[NX]; float2 sn;
    #pragma unroll
    for (int c = 0; c < WC; ++c) f[c][0] = f[c][1] = f[c][2] = f[c][3] = 0.0f;
    const auto ask = [&](int z) {
        const uint4 *p = (const uint4 *)(T + ((size_t)(live ? rs : 0) * KT + z) * WL * 512) + lane;
        #pragma unroll
        for (int i = 0; i < WL; ++i) wn[i] = p[i * 32];
        #pragma unroll
        for (int i = 0; i < NX; ++i) { const int u = warp + i * RW, b = c0 + (u >> 3) * 8 + g; nx[i] = u < WC * 8 && b < B ? *(const uint4 *)(x8 + (size_t)b * K + z * 512 + (u & 7) * 64 + 16 * t) : make_uint4(0, 0, 0, 0); }
        if (x < WC * 8) { const float2 v = c0 + x < B ? *(const float2 *)(xt + (size_t)(c0 + x) * xts + z * 2) : make_float2(0, 0); sn = make_float2(CEN * (float)__float_as_int(v.x), v.y); }
    };
    ask(0);
    #pragma unroll 1
    for (int z = 0; z < KT; ++z) {
        if (z) __syncthreads();
        #pragma unroll
        for (int i = 0; i < NX; ++i) { const int u = warp + i * RW; if (u < WC * 8) sx[u * 32 + lane] = nx[i]; }
        if (x < WC * 8) sc[x] = sn;
        uint4 w[WL];
        #pragma unroll
        for (int i = 0; i < WL; ++i) w[i] = wn[i];
        __syncthreads();
        if (z + 1 < KT) ask(z + 1);
        int acc[WC][4];
        #pragma unroll
        for (int c = 0; c < WC; ++c) acc[c][0] = acc[c][1] = acc[c][2] = acc[c][3] = 0;
        #pragma unroll
        for (int m = 0; m < 16; ++m) {
            uint32_t u[4]; unp<CODE>(w, m, u);
            #pragma unroll
            for (int c = 0; c < WC; ++c) { const uint2 v = ((const uint2 *)&sx[(c * 8 + (m >> 1)) * 32 + lane])[m & 1]; mma_u8s8(acc[c], u, v.x, v.y); }
        }
        #pragma unroll
        for (int c = 0; c < WC; ++c)
            #pragma unroll
            for (int i = 0; i < 2; ++i) { const float2 s = sc[c * 8 + 2 * t + i]; f[c][i] = __fadd_rn(f[c][i], __fmul_rn((float)acc[c][i] - s.x, s.y)); f[c][2 + i] = __fadd_rn(f[c][2 + i], __fmul_rn((float)acc[c][2 + i] - s.x, s.y)); }
    }
    if (!live) return;
    const int r0 = rs * 16 + g; const float s0 = srow[r0], s1 = srow[r0 + 8];
    #pragma unroll
    for (int c = 0; c < WC; ++c)
        #pragma unroll
        for (int i = 0; i < 2; ++i) { const int b = c0 + c * 8 + 2 * t + i; if (b < B) { float *ys = y + (size_t)b * ystride + r0; ys[0] = f[c][i] * s0; ys[8] = f[c][2 + i] * s1; } }
}
