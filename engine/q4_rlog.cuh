// Router logits on the tensor cores: the weights and x rounded to 16-bit floats, the sums in 32 bits. Include in namespace q4
// after mma_f16. A value is RCH chains of nH / RCH products each, every chain in rising k, the chains added in pairs: the
// same operations for every launch width, so a column's logits do not depend on its company.
//   weights  rlog_pack(router, sgate) on the host: [17 row tiles][nH / 16 steps][32 lanes] four registers, 1.1 MB a layer
//   narrow   k4_rlogn<<<17 * RCH / 4 * ((B + 7) / 8), 128>>>                  up to eight columns a block
//   wide     k4_rlogw<<<(B + 15) / 16, 17 * 32, RLW_BYTES>>>                  sixteen columns a block (needs cudaFuncSetAttribute)
#ifndef Q4_RCH
#define Q4_RCH 8
#endif
constexpr int RCH = Q4_RCH, RST = nH / 16, RCS = RST / RCH, RTL = mE / 16 + 1, RLW_BYTES = 16 * nH * 2;
static_assert(RCH % 4 == 0 && (RCH == 4 || RCH == 8) && mE % 16 == 0 && nH % (16 * RCH) == 0, "router tiles");
// Within a step of sixteen k a lane's four are neighbours in memory (t = lane % 4 takes k 4 t .. 4 t + 3).
inline std::vector<uint32_t> rlog_pack(const float *router, const float *sgate) {
    std::vector<uint32_t> o((size_t)RTL * RST * 32 * 4);
    const auto hf = [](float v) { const __half h = __float2half_rn(v); unsigned short u; memcpy(&u, &h, 2); return (uint32_t)u; };
    for (int r = 0; r < RTL; ++r) for (int s = 0; s < RST; ++s) for (int l = 0; l < 32; ++l) {
        const int g = l >> 2, t = l & 3; uint32_t *q = &o[(((size_t)r * RST + s) * 32 + l) * 4];
        const auto w = [&](int row, int k) { const int e = r * 16 + row; return hf(e < mE ? router[(size_t)e * nH + s * 16 + k] : e == mE ? sgate[s * 16 + k] : 0.0f); };
        q[0] = w(g, 4 * t) | w(g, 4 * t + 1) << 16; q[1] = w(g + 8, 4 * t) | w(g + 8, 4 * t + 1) << 16;
        q[2] = w(g, 4 * t + 2) | w(g, 4 * t + 3) << 16; q[3] = w(g + 8, 4 * t + 2) | w(g + 8, 4 * t + 3) << 16;
    }
    return o;
}
__device__ __forceinline__ uint32_t hf2(float a, float b) { const __half2 h = __floats2half2_rn(a, b); return *(const uint32_t *)&h; }
__device__ __forceinline__ float rsum(const float *c) {
    if (RCH == 4) return (c[0] + c[1]) + (c[2] + c[3]);
    return ((c[0] + c[1]) + (c[2] + c[3])) + ((c[4 % RCH] + c[5 % RCH]) + (c[6 % RCH] + c[7 % RCH]));
}
__global__ void __launch_bounds__(128) k4_rlogn(const float *xf, const uint32_t *W, float *rl, int B) {
    constexpr int CW = RCH / 4;                              // chains a warp
    __shared__ float part[CW][4][32][4];
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5, r = blockIdx.x % RTL, b = blockIdx.x / RTL * 8 + g;
    uint4 w[CW][RCS]; float4 x[CW][RCS];
    #pragma unroll
    for (int c = 0; c < CW; ++c)
        #pragma unroll
        for (int i = 0; i < RCS; ++i) w[c][i] = ((const uint4 *)W)[((size_t)r * RST + (warp * CW + c) * RCS + i) * 32 + lane];
    PDL_WAIT();
    #pragma unroll
    for (int c = 0; c < CW; ++c)
        #pragma unroll
        for (int i = 0; i < RCS; ++i) x[c][i] = b < B ? *(const float4 *)(xf + (size_t)b * nH + ((warp * CW + c) * RCS + i) * 16 + 4 * t) : make_float4(0, 0, 0, 0);
    #pragma unroll
    for (int c = 0; c < CW; ++c) {
        float a[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int i = 0; i < RCS; ++i) mma_f16(a, w[c][i].x, w[c][i].y, w[c][i].z, w[c][i].w, hf2(x[c][i].x, x[c][i].y), hf2(x[c][i].z, x[c][i].w));
        *(float4 *)part[c][warp][lane] = make_float4(a[0], a[1], a[2], a[3]);
    }
    __syncthreads();
    // a warp a register of the result: rows g and g + 8, columns 2 t and 2 t + 1
    const int e = r * 16 + g + (warp >> 1) * 8, col = blockIdx.x / RTL * 8 + 2 * t + (warp & 1);
    if (e > mE || col >= B) return;
    float c[RCH];
    #pragma unroll
    for (int i = 0; i < RCH; ++i) c[i] = part[i % CW][i / CW][lane][warp];
    rl[(size_t)col * (mE + 1) + e] = rsum(c);
}
__global__ void __launch_bounds__(RTL * 32, 1) k4_rlogw(const float *xf, const uint32_t *W, float *rl, int B) { PDL_WAIT();
    extern __shared__ __align__(16) unsigned char rlwx[]; uint2 *sx = (uint2 *)rlwx;   // [step][column tile][lane]
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, r = threadIdx.x >> 5, b0 = blockIdx.x * 16;
    for (int i = threadIdx.x; i < RST * 64; i += blockDim.x) {
        const int s = i >> 6, c = (i >> 5) & 1, l = i & 31, b = b0 + c * 8 + (l >> 2);
        const float4 v = b < B ? *(const float4 *)(xf + (size_t)b * nH + s * 16 + 4 * (l & 3)) : make_float4(0, 0, 0, 0);
        sx[i] = make_uint2(hf2(v.x, v.y), hf2(v.z, v.w));
    }
    const uint4 *p = (const uint4 *)W + (size_t)r * RST * 32 + lane;
    uint4 w[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) w[i] = p[i * 32];
    __syncthreads();
    float a[2][RCH][4];
    #pragma unroll
    for (int c = 0; c < RCH; ++c) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) a[0][c][q] = a[1][c][q] = 0.0f;
        #pragma unroll 1
        for (int i = 0; i < RCS; i += 4) {
            const int s = c * RCS + i; uint4 v[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) v[q] = w[q];
            if (s + 4 < RST) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) w[q] = p[(s + 4 + q) * 32];
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q)
                #pragma unroll
                for (int o = 0; o < 2; ++o) { const uint2 x = sx[((s + q) * 2 + o) * 32 + lane]; mma_f16(a[o][c], v[q].x, v[q].y, v[q].z, v[q].w, x.x, x.y); }
        }
    }
    #pragma unroll
    for (int o = 0; o < 2; ++o)
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int e = r * 16 + g + (q >> 1) * 8, col = b0 + o * 8 + 2 * t + (q & 1); if (e > mE || col >= B) continue;
            float c[RCH];
            #pragma unroll
            for (int i = 0; i < RCH; ++i) c[i] = a[o][i][q];
            rl[(size_t)col * (mE + 1) + e] = rsum(c);
        }
}
