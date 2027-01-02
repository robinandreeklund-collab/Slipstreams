// What lies between the products of a wide piece: the residual streams, the norms, the convolution and the gate. One launch
// writes a block's result into the streams, reads what the next products want, norms it and rounds it into the form they
// take, so that a position's streams are fetched once. The streams are BF16 here, which is what k_write rounds them to.
// Needs m5_prompt_prod.cuh. The formulas are k_write's, k_read's, k_rms's, k_conv_b's and k_gdp_gate's; sums are added in another order.
enum { R_NONE, R_BF16, R_FP8, R_I16 };                       // the form a normed row leaves in: as P_BF16, P_FP8 and P_I16 take it
struct RowOut { uint8_t *code = nullptr; void *scale = nullptr; };
// Eight neighbours of a row, the first at `at` of the whole array (a lane's, l = lane): a group of 32 is four lanes.
template <int F> __device__ __forceinline__ void put_row(const RowOut &o, size_t at, int lane, const float *v) {
    if (F == R_BF16) { *(uint4 *)(o.code + at * 2) = make_uint4(fbits(v[0]) >> 16 | (fbits(v[1]) & 0xFFFF0000u), fbits(v[2]) >> 16 | (fbits(v[3]) & 0xFFFF0000u), fbits(v[4]) >> 16 | (fbits(v[5]) & 0xFFFF0000u), fbits(v[6]) >> 16 | (fbits(v[7]) & 0xFFFF0000u)); return; }
    float a = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) a = fmaxf(a, fabsf(v[i]));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1)); a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    if (F == R_FP8) {                                        // k_quant8's rounding
        const uint32_t e = mx_scale(a); const float inv = mx_inverse(e); uint32_t h[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) h[i] = __nv_cvt_float2_to_fp8x2(make_float2(v[2 * i] * inv, v[2 * i + 1] * inv), __NV_SATFINITE, __NV_E4M3);
        *(uint2 *)(o.code + at) = make_uint2(h[0] | h[1] << 16, h[2] | h[3] << 16); if ((lane & 3) == 0) ((uint8_t *)o.scale)[at / 32] = (uint8_t)e;
    } else {                                                 // k_quant16's
        const int e = max((int)(fbits(a) >> 23), 40) - 126 - 15; const float inv = bitsf((uint32_t)(127 - e) << 23); uint32_t up[2] = {0, 0}, lo[2] = {0, 0};
        #pragma unroll
        for (int i = 0; i < 8; ++i) { const int q = min(max(__float2int_rn(v[i] * inv), -32768), 32767); up[i >> 2] |= (uint32_t)(q >> 8 & 255) << 8 * (i & 3); lo[i >> 2] |= (uint32_t)(q & 255) << 8 * (i & 3); }
        uint8_t *c = o.code + at / 64 * 128 + at % 64; *(uint2 *)c = make_uint2(up[0], up[1]); *(uint2 *)(c + 64) = make_uint2(lo[0], lo[1]);
        if ((lane & 3) == 0) ((float *)o.scale)[at / 32] = bitsf((uint32_t)(e + 127) << 23);
    }
}
__device__ __forceinline__ float half_of(const uint4 &v, int i) { const uint32_t u = i < 4 ? (i < 2 ? v.x : v.y) : (i < 6 ? v.z : v.w); return bitsf(i & 1 ? u & 0xFFFF0000u : u << 16); }
// Four positions a block, two warps a position. W: 0 writes nothing, 1 writes u, 2 writes u + u2. A and B: the forms of the
// two reads (R_NONE: no read). st [P][nS][nD] BF16; u, u2 [P][nD] float32.
constexpr int RN = nD / 2 / 256;
static_assert(nD % 512 == 0 && nS == 3, "half a row is a whole number of warps' loads");
struct StreamStep { FS wr, ret, rd[2]; const float *norm[2]; RowOut out[2]; };
template <int W, int A, int B>
__global__ void k_stream(uint16_t *st, const float *u, const float *u2, StreamStep S, int P) {
    __shared__ float ss[8][2];
    const int wi = threadIdx.x >> 5, lane = threadIdx.x & 31, p = blockIdx.x * 4 + (wi >> 1); const bool in = p < P; float a0 = 0, a1 = 0; uint4 x[A ? RN : 1], y[B ? RN : 1];
    if (in) {
        #pragma unroll
        for (int k = 0; k < RN; ++k) {
            const int i = (wi & 1) * (nD / 2) + k * 256 + lane * 8; uint4 *at = (uint4 *)(st + (size_t)p * nS * nD + i); uint4 s[3]; float v[8], z[8];
            #pragma unroll
            for (int j = 0; j < 3; ++j) s[j] = at[j * (nD / 8)];
            uint4 n[3]; float4 f0, f1, g0, g1;
            if (W) { const float4 *r = (const float4 *)(u + (size_t)p * nD + i); f0 = r[0]; f1 = r[1]; }
            if (W == 2) { const float4 *r = (const float4 *)(u2 + (size_t)p * nD + i); g0 = r[0]; g1 = r[1]; f0.x += g0.x; f0.y += g0.y; f0.z += g0.z; f0.w += g0.w; f1.x += g1.x; f1.y += g1.y; f1.z += g1.z; f1.w += g1.w; }
            const float d[8] = {f0.x, f0.y, f0.z, f0.w, f1.x, f1.y, f1.z, f1.w};
            #pragma unroll
            for (int j = 0; j < 3; ++j) {
                uint32_t h[8];
                #pragma unroll
                for (int e = 0; e < 8; ++e) {
                    float t = half_of(s[j], e); if (W) t = bf16r(d[e] * S.wr.v[j] + t * S.ret.v[j], 1); h[e] = fbits(t);
                    if (A) v[e] = j ? v[e] + t * S.rd[0].v[j] : t * S.rd[0].v[j];
                    if (B) z[e] = j ? z[e] + t * S.rd[1].v[j] : t * S.rd[1].v[j];
                }
                n[j] = make_uint4(h[0] >> 16 | h[1], h[2] >> 16 | h[3], h[4] >> 16 | h[5], h[6] >> 16 | h[7]);
            }
            if (W)
                #pragma unroll
                for (int j = 0; j < 3; ++j) at[j * (nD / 8)] = n[j];
            #pragma unroll
            for (int e = 0; e < 8; ++e) { if (A) { v[e] = bf16r(v[e], 1); a0 += v[e] * v[e]; } if (B) { z[e] = bf16r(z[e], 1); a1 += z[e] * z[e]; } }
            const auto pack = [](const float *q) { return make_uint4(fbits(q[0]) >> 16 | fbits(q[1]), fbits(q[2]) >> 16 | fbits(q[3]), fbits(q[4]) >> 16 | fbits(q[5]), fbits(q[6]) >> 16 | fbits(q[7])); };
            if (A) x[k] = pack(v); if (B) y[k] = pack(z);
        }
        if (A) a0 = warp_sum(a0); if (B) a1 = warp_sum(a1);
    }
    if (!A && !B) return;
    if (lane == 0) { ss[wi][0] = a0; ss[wi][1] = a1; }
    __syncthreads(); if (!in) return;
    const float r0 = 1.0f / sqrtf((ss[wi & ~1][0] + ss[wi | 1][0]) / nD + eps), r1 = 1.0f / sqrtf((ss[wi & ~1][1] + ss[wi | 1][1]) / nD + eps);
    #pragma unroll
    for (int k = 0; k < RN; ++k) {
        const int i = (wi & 1) * (nD / 2) + k * 256 + lane * 8; float v[8];
        const auto norm = [&](const uint4 &q, const float *w, float r) {
            const float4 w0 = ((const float4 *)(w + i))[0], w1 = ((const float4 *)(w + i))[1]; const float z[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            #pragma unroll
            for (int e = 0; e < 8; ++e) v[e] = bf16r(half_of(q, e) * r * z[e], 1);
        };
        if (A) { norm(x[k], S.norm[0], r0); put_row<A>(S.out[0], (size_t)p * nD + i, lane, v); }
        if (B) { norm(y[k], S.norm[1], r1); put_row<B>(S.out[1], (size_t)p * nD + i, lane, v); }
    }
}
// The convolution over the positions: a block has 1,024 channels and 32 positions, and keeps the last three inputs as it goes.
// hist [gCONV - 1][gC], oldest first, is what came before the piece; conv_kept puts the piece's last inputs there (P of 3 or
// more). expf where k_conv_b has the double's exp: the result is rounded to eight bits, and few of them can tell.
constexpr int CP = 32;
static_assert(gCONV == 4 && gC % 4 == 0, "a window of four");
__global__ void k_convw(const float *hist, const float *in, const float *cw, float *y, int P) {
    const int c = (blockIdx.x * 256 + threadIdx.x) * 4, p0 = blockIdx.y * CP, p1 = min(p0 + CP, P); if (c >= gC || p0 >= P) return;
    const float4 *w = (const float4 *)cw + c; const float4 w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3]; float4 h[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) { const int p = p0 - 3 + j; h[j] = *(const float4 *)(p < 0 ? hist + (size_t)(p + 3) * gC + c : in + (size_t)p * gC + c); }
    #pragma unroll 1
    for (int p = p0; p < p1; ++p) {
        const float4 v = *(const float4 *)(in + (size_t)p * gC + c);
        const auto one = [](float a, float b, float d, float e, const float4 &k) { const float s = a * k.x + b * k.y + d * k.z + e * k.w; return bf16r(s / (1.0f + expf(-s)), 1); };
        *(float4 *)(y + (size_t)p * gC + c) = make_float4(one(h[0].x, h[1].x, h[2].x, v.x, w0), one(h[0].y, h[1].y, h[2].y, v.y, w1), one(h[0].z, h[1].z, h[2].z, v.z, w2), one(h[0].w, h[1].w, h[2].w, v.w, w3));
        h[0] = h[1]; h[1] = h[2]; h[2] = v;
    }
}
inline void conv_kept(float *hist, const float *in, int P, cudaStream_t sm) { CK(cudaMemcpyAsync(hist, in + (size_t)(P - 3) * gC, (size_t)3 * gC * sizeof(float), cudaMemcpyDeviceToDevice, sm)); }
// The gate and the norm of a GDP head, a warp a head, into the form the product out of the block takes (R_I16).
static_assert(gV == 64, "a head is a warp's, two values a lane, and one pair of groups of 32");
__global__ void k_gatew(const float *o, const float *gate, const float *w, RowOut out, int P) {
    const size_t r = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5); const int lane = threadIdx.x & 31, h = (int)(r % gH); if (r >= (size_t)P * gH) return;
    const float2 a = ((const float2 *)(o + r * gV))[lane], g = ((const float2 *)(gate + r * gV))[lane], k = ((const float2 *)(w + (size_t)h * gV))[lane];
    const float x = a.x * (g.x / (1.0f + expf(-g.x))), y = a.y * (g.y / (1.0f + expf(-g.y)));
    const float s = __shfl_sync(0xffffffffu, warp_sum(x * x + y * y), 0), n = 1.0f / sqrtf(s / gV + eps), u = bf16r(x * n * k.x, 1), v = bf16r(y * n * k.y, 1); float m = fmaxf(fabsf(u), fabsf(v));
    #pragma unroll
    for (int b = 8; b; b >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, b));
    const int e = max((int)(fbits(m) >> 23), 40) - 126 - 15; const float inv = bitsf((uint32_t)(127 - e) << 23);
    const int p = min(max(__float2int_rn(u * inv), -32768), 32767), q = min(max(__float2int_rn(v * inv), -32768), 32767);
    uint16_t *c = (uint16_t *)(out.code + r * 128) + lane; c[0] = (uint16_t)((p >> 8 & 255) | (q >> 8 & 255) << 8); c[32] = (uint16_t)((p & 255) | (q & 255) << 8);
    if ((lane & 15) == 0) ((float *)out.scale)[r * 2 + (lane >> 4)] = bitsf((uint32_t)(e + 127) << 23);
}
