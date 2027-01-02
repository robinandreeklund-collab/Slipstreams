// A PRODUCT OF A FEW COLUMNS, NC at most (8 or 16): k_mmq's sums with every weight asked for and unpacked before the wait for the input.
// A block has a set of 16 rows, a warp a slice of 512 inputs (KT of them), and that is all of its weights: they fit the registers.
// Sixteen columns are two tiles of eight on the same unpacked weights: the wider launches read and unpack them once, not once a tile.
template <int KT, int NC = 8>
__global__ void __launch_bounds__(KT * 32) k4_few(const unsigned char *T, const float *srow, const signed char *x8, const float *xtw, float *y, int ystride, int B) {
    constexpr int NH = NC / 8;                               // tiles of eight columns
    __shared__ __align__(16) float sh[NH][KT * 128];
    const int th = threadIdx.x, lane = th & 31, warp = th >> 5, g = lane >> 2, t = lane & 3, k = blockIdx.x;
    const uint4 *pw = (const uint4 *)(T + ((size_t)k * KT + warp) * 8 * 512) + lane; uint32_t w[16], fwv[4][4], ar[16][4];
    #pragma unroll
    for (int c = 0; c < 4; ++c) { const uint4 v = pw[c * 32]; w[4 * c] = v.x; w[4 * c + 1] = v.y; w[4 * c + 2] = v.z; w[4 * c + 3] = v.w; }
    #pragma unroll
    for (int c = 0; c < 4; ++c) { const uint4 v = pw[(4 + c) * 32]; fwv[c][0] = v.x; fwv[c][1] = v.y; fwv[c][2] = v.z; fwv[c][3] = v.w; }
    const float sr = srow[k * 16 + (th & 15)];
    #pragma unroll
    for (int mm = 0; mm < 16; ++mm)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int bit = (63 - (mm * 4 + i)) * 8, i0b = bit >> 5, sf = bit & 31;
            const uint32_t x = sf ? __funnelshift_r(w[i0b], w[(i0b + 1) % 16], sf) : w[i0b];
            const uint32_t A = x * (i == 0 ? 0xA4B0A0D3u : i == 1 ? 0x56A38BFBu : i == 2 ? 0x67BC822Du : 0xED744423u);
            const uint32_t cq = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu) + ((x * (i == 0 ? 0xCA260199u : i == 1 ? 0xE0A3BAE7u : i == 2 ? 0x30541CA5u : 0x6764AA37u)) & 0x0F0F0F0Fu), fw = fwv[mm >> 2][mm & 3];
            ar[mm][i] = cq + ((i == 0 ? fw << 2 : i == 1 ? fw : fw >> (2 * i - 2)) & 0x0C0C0C0Cu);
        }
    PDL_WAIT();
    #pragma unroll
    for (int hh = 0; hh < NH; ++hh) {
        const int c0 = hh * 8;
        if (c0 >= B) break;
        uint4 xv[8]; const signed char *xp = x8 + (size_t)(c0 + g) * (KT * 512) + warp * 512 + 16 * t;
        #pragma unroll
        for (int q = 0; q < 8; ++q) xv[q] = c0 + g < B ? *(const uint4 *)(xp + q * 64) : make_uint4(0, 0, 0, 0);
        const int ca0 = c0 + 2 * t, cb0 = ca0 + 1;
        const float2 qa = ca0 < B ? *(const float2 *)(xtw + (size_t)ca0 * XTW + warp * 2) : make_float2(0, 0), qb = cb0 < B ? *(const float2 *)(xtw + (size_t)cb0 * XTW + warp * 2) : make_float2(0, 0);
        int acc[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int q = 0; q < 8; ++q)
            #pragma unroll
            for (int f = 0; f < 2; ++f) mma_u8s8(acc, ar[q * 2 + f], f ? xv[q].z : xv[q].x, f ? xv[q].w : xv[q].y);
        const float ca = 28.5f * (float)__float_as_int(qa.x), cb = 28.5f * (float)__float_as_int(qb.x);
        float *pp = sh[hh] + warp * 128;                     // [slice][column][row]
        pp[2 * t * 16 + g] = ((float)acc[0] - ca) * qa.y; pp[(2 * t + 1) * 16 + g] = ((float)acc[1] - cb) * qb.y; pp[2 * t * 16 + g + 8] = ((float)acc[2] - ca) * qa.y; pp[(2 * t + 1) * 16 + g + 8] = ((float)acc[3] - cb) * qb.y;
    }
    __syncthreads();
    for (int o = th; o < B * 16; o += KT * 32) {
        const int hh = o >> 7, i = o & 127;
        float f = 0;
        #pragma unroll
        for (int q = 0; q < KT; ++q) f += sh[hh][q * 128 + i];
        y[(size_t)(o >> 4) * ystride + k * 16 + (o & 15)] = f * sr;
    }
}
