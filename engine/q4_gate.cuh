// The gate of a wide launch with less memory traffic. Include in namespace q4 after k4_moe_fin4.
//   k4_mix_in_wf  k4_mix_in_ww that first pays what is owed to the residual streams (WB 1: the attention side's y, WB 2: the experts' sum),
//                 so they are read and written once instead of twice, and does not write the normed streams: only each stream's factor (hinv).
//   k4_mix_ux     the up product and the mix: the normed values are made again from the streams, which are still in the cache: the same
//                 three floats multiplied in the same order, so the same bits.
// A block goes through NCW columns, the first rotation group of all of them and then the second, with a group's weights in registers.
// THE ROTATION IN A BLOCK, eight pieces of 512 at once, without a value going from lane to lane: rot512_round swaps each value five times between the
// lanes and reads four times what it keeps after. Here a thread has 32 values at a time and takes five levels of the transform in its registers; between
// the passes they change places in shared memory. The same additions in the same order, so the same bits. Pass 1 (the upper factor and the
// two lowest levels) is the caller's: v[j][e], piece j, values 4 t + e of it. Then levels 2 .. 6; then 7, 8 and the rounding, a warp two whole pieces,
// which needs no word from the other warps. Include in namespace q4 before q4_gate.cuh.
//   xs: 4,096 floats of shared memory. Value e + 4 l + 128 w of piece j lies at rot_at(j, w, l) + e: so no two lanes ask one bank in any of the passes.
__device__ __forceinline__ int rot_at(int j, int w, int l) { return j * 512 + w * 128 + (l ^ (w | (j & 1) << 2)) * 4; }
// at(j): where piece j's 512 bytes go; xt(j): its {sum, scale}; live(j): whether it is one. Called with the pieces 2 w and 2 w + 1 of warp w.
template <class At, class Xt, class Live>
__device__ __forceinline__ void rot_round8(float (*v)[4], float *xs, const At &at, const Xt &xt, const Live &live) {
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float *u = v[j]; const float p = u[0] + u[1], q = u[0] - u[1], x = u[2] + u[3], z = u[2] - u[3];
        *(float4 *)&xs[rot_at(j, warp, lane)] = make_float4(p + x, q + z, p - x, q - z);
    }
    __syncthreads();
    {
        const int e = t & 3, w = (t >> 2) & 3, j = t >> 4; float r[32];
        #pragma unroll
        for (int l = 0; l < 32; ++l) r[l] = xs[rot_at(j, w, l) + e];
        #pragma unroll
        for (int d = 1; d < 32; d <<= 1)
            #pragma unroll
            for (int l = 0; l < 32; ++l) if (!(l & d)) { const float a = r[l], b = r[l | d]; r[l] = a + b; r[l | d] = a - b; }
        #pragma unroll
        for (int l = 0; l < 32; ++l) xs[rot_at(j, w, l) + e] = r[l];
    }
    __syncthreads();
    #pragma unroll
    for (int y = 0; y < 2; ++y) {
        const int j = 2 * warp + y; float o[4][4], m = 0;
        {   float4 p[4];
            #pragma unroll
            for (int w = 0; w < 4; ++w) p[w] = *(const float4 *)&xs[rot_at(j, w, lane)];
            const auto mix = [&](int e, float u0, float u1, float u2, float u3) { const float a = u0 + u1, b = u0 - u1, c = u2 + u3, d = u2 - u3; o[0][e] = a + c; o[1][e] = b + d; o[2][e] = a - c; o[3][e] = b - d; };
            mix(0, p[0].x, p[1].x, p[2].x, p[3].x); mix(1, p[0].y, p[1].y, p[2].y, p[3].y); mix(2, p[0].z, p[1].z, p[2].z, p[3].z); mix(3, p[0].w, p[1].w, p[2].w, p[3].w); }
        #pragma unroll
        for (int w = 0; w < 4; ++w)
            #pragma unroll
            for (int e = 0; e < 4; ++e) m = fmaxf(m, fabsf(o[w][e]));
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, d));
        if (!live(j)) continue;
        const float inv = m > 0.0f ? 127.0f / m : 0.0f; int sum = 0; signed char *const x8 = at(j);
        #pragma unroll
        for (int w = 0; w < 4; ++w) {
            const int i0 = w * 128 + lane * 4, c = i0 & 63; const uint32_t q0 = rint_bits(o[w][0] * inv), q1 = rint_bits(o[w][1] * inv), q2 = rint_bits(o[w][2] * inv), q3 = rint_bits(o[w][3] * inv);
            *(uint32_t *)(x8 + (i0 & ~63) + ((c >> 2) & 3) * 16 + (c >> 5) * 8 + ((c >> 4) & 1) * 4) = (uint32_t)(q0 & 255) | (uint32_t)(q1 & 255) << 8 | (uint32_t)(q2 & 255) << 16 | (uint32_t)(q3 & 255) << 24;
            sum += (int)(q0 + q1 + q2 + q3 - 4u * 0x4B400000u);
        }
        #pragma unroll
        for (int d = 16; d > 0; d >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, d);
        if (lane == 0) { float *const x = xt(j); *(int *)x = sum; x[1] = m * (1.0f / 127.0f); }
    }
}
// k4_emit_w for a wide launch: 4,096 values a block, one column of K = 4,096 or two of 2,048. <<<(B + 4096 / K - 1) / (4096 / K), 128>>>
template <int K>
__global__ void __launch_bounds__(128) k4_emit_ww(const float *x, int stride, const float *sign, signed char *x8, float *xtw, int B) { PDL_WAIT();
    constexpr int M = K / 512, NC = 8 / M; __shared__ __align__(16) float xs[4096]; const int i0 = threadIdx.x * 4, b0 = blockIdx.x * NC; float v[8][4] = {};
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const float4 g = *(const float4 *)(sign + m * 512 + i0);
        #pragma unroll
        for (int c = 0; c < NC; ++c) {
            const float4 a = b0 + c < B ? *(const float4 *)(x + (size_t)(b0 + c) * stride + m * 512 + i0) : make_float4(0, 0, 0, 0); const float q[4] = {__fmul_rn(a.x, g.x), __fmul_rn(a.y, g.y), __fmul_rn(a.z, g.z), __fmul_rn(a.w, g.w)};   // rounded before the sum, as k4_emit_w
            #pragma unroll
            for (int j = 0; j < M; ++j)
                #pragma unroll
                for (int e = 0; e < 4; ++e) v[c * M + j][e] = (0x6996u >> (j & m) & 1) ? v[c * M + j][e] - q[e] : v[c * M + j][e] + q[e];
        }
    }
    rot_round8(v, xs, [&](int j) { return x8 + (size_t)(b0 + j / M) * K + j % M * 512; }, [&](int j) { return xtw + (size_t)(b0 + j / M) * XTW + j % M * 2; }, [&](int j) { return b0 + j / M < B; });
}
template <int WB, int NCW>
__global__ void __launch_bounds__(128) k4_mix_in_wf(float *hs, const float *hcn, float *hinv, const float *sign, signed char *x8, float *xtw, int B, const float *inj, const float *y,
                                                    const float *wsel, const int *loc, const float *ysh, const float *sgw) { PDL_WAIT();
    constexpr int G = K4 / 2, M = G / 512, MS = nH / 512; static_assert(M == 8 && MS == 4, "eight pieces a group");
    __shared__ __align__(16) float xs[M * 512]; __shared__ float4 own[WB == 2 ? NCW : 1][WB == 2 ? MS : 1][128]; __shared__ float wsum[2][4];
    const int b0 = blockIdx.x * NCW, b1 = min(b0 + NCW, B), t = threadIdx.x, i0 = t * 4, warp = t >> 5, lane = t & 31;
    #pragma unroll 1
    for (int gq = 0; gq < 2; ++gq) {
    float4 c[M], g[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) { c[m] = *(const float4 *)(hcn + (size_t)gq * G + m * 512 + i0); g[m] = *(const float4 *)(sign + (size_t)gq * G + m * 512 + i0); }
    #pragma unroll 1
    for (int b = b0; b < b1; ++b) {
        const size_t base = (size_t)b * K4 + (size_t)gq * G;
        float4 a[M];
        #pragma unroll
        for (int m = 0; m < M; ++m) a[m] = HS16 ? hwide4(((const ushort4 *)hs)[(base + m * 512 + i0) / 4]) : *(const float4 *)(hs + base + m * 512 + i0);
        if (WB) {
            float4 s[MS];
            if (WB == 1) {
                #pragma unroll
                for (int m = 0; m < MS; ++m) s[m] = *(const float4 *)(y + (size_t)b * nH + m * 512 + i0);
            } else if (gq == 0) {                            // the experts' sum, in k4_moe_fin's order; kept for the other group
                #pragma unroll
                for (int m = 0; m < MS; ++m) s[m] = make_float4(0, 0, 0, 0);
                #pragma unroll
                for (int r = 0; r < mTOPK; ++r) {
                    const float w = wsel[b * mTOPK + r]; const size_t p = (size_t)loc[b * mTOPK + r] * (nH / 4) + t;
                    #pragma unroll
                    for (int m = 0; m < MS; ++m) { const float4 d = YH16 ? hwide4(((const ushort4 *)y)[p + m * 128]) : ((const float4 *)y)[p + m * 128]; s[m].x = fmaf(w, d.x, s[m].x); s[m].y = fmaf(w, d.y, s[m].y); s[m].z = fmaf(w, d.z, s[m].z); s[m].w = fmaf(w, d.w, s[m].w); }
                }
                const float w = sgw[b];
                #pragma unroll
                for (int m = 0; m < MS; ++m) { const float4 d = *(const float4 *)(ysh + (size_t)b * nH + m * 512 + i0); s[m].x = fmaf(w, d.x, s[m].x); s[m].y = fmaf(w, d.y, s[m].y); s[m].z = fmaf(w, d.z, s[m].z); s[m].w = fmaf(w, d.w, s[m].w); own[b - b0][m][t] = s[m]; }
            } else {
                #pragma unroll
                for (int m = 0; m < MS; ++m) s[m] = own[b - b0][m][t];
            }
            const float in[2] = {inj[b * nHC + gq * 2], inj[b * nHC + gq * 2 + 1]};
            #pragma unroll
            for (int m = 0; m < M; ++m) {
                const float4 d = s[m % MS]; const float k = in[m / MS];
                a[m].x = fmaf(k, d.x, a[m].x); a[m].y = fmaf(k, d.y, a[m].y); a[m].z = fmaf(k, d.z, a[m].z); a[m].w = fmaf(k, d.w, a[m].w);
                if (HS16) { const ushort4 z = hnarrow4(a[m]); ((ushort4 *)hs)[(base + m * 512 + i0) / 4] = z; a[m] = hwide4(z); } else *(float4 *)(hs + base + m * 512 + i0) = a[m];
            }
        }
        float ss[2] = {0, 0};
        #pragma unroll
        for (int m = 0; m < M; ++m) { float &q = ss[m / MS]; q = fmaf(a[m].x, a[m].x, q); q = fmaf(a[m].y, a[m].y, q); q = fmaf(a[m].z, a[m].z, q); q = fmaf(a[m].w, a[m].w, q); }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) { ss[0] += __shfl_xor_sync(0xffffffffu, ss[0], o); ss[1] += __shfl_xor_sync(0xffffffffu, ss[1], o); }
        if (lane == 0) { wsum[0][warp] = ss[0]; wsum[1][warp] = ss[1]; }
        __syncthreads();
        const float inv[2] = {1.0f / sqrtf(((wsum[0][0] + wsum[0][1]) + (wsum[0][2] + wsum[0][3])) / nH + eps),
                              1.0f / sqrtf(((wsum[1][0] + wsum[1][1]) + (wsum[1][2] + wsum[1][3])) / nH + eps)};
        if (t == 0) *(float2 *)(hinv + (size_t)b * nHC + gq * 2) = make_float2(inv[0], inv[1]);
        float v[M][4] = {};
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float iv = inv[m / MS];
            const float4 n = make_float4(a[m].x * iv * c[m].x, a[m].y * iv * c[m].y, a[m].z * iv * c[m].z, a[m].w * iv * c[m].w);
            const float q[4] = {n.x * g[m].x, n.y * g[m].y, n.z * g[m].z, n.w * g[m].w};
            #pragma unroll
            for (int j = 0; j < M; ++j)                      // row j of the upper factor; fmaf(q, +-1, v) is v +- q
                #pragma unroll
                for (int e = 0; e < 4; ++e) {
                    constexpr unsigned neg = 0x6996u;        // parity of a four-bit number
                    v[j][e] = (neg >> (j & m) & 1) == (neg & 1) ? v[j][e] + q[e] : v[j][e] - q[e];
                }
        }
        rot_round8(v, xs, [&](int j) { return x8 + base + j * 512; }, [&](int j) { return xtw + (size_t)b * XTW + (gq * M + j) * 2; }, [](int) { return true; });
    }
    }
}
// The up product and the mix of a wide launch. First a warp a set of sixteen outputs and residual stream makes the factors into shared memory,
// then a thread takes four neighbouring values of a column from all the streams. The streams are read sixteen bytes a lane, whole lines, where
// k4_mix_uw read four single floats a lane. NC eights of columns, JS sets of sixteen outputs a block; the normed values are made from the streams.
template <int NC, int JS>
__global__ void k4_mix_ux(const uint2 *am, const float *hs, const float *hinv, const float *hcn, const uint4 *mixw, float *xf, int B) { PDL_WAIT();
    extern __shared__ __align__(16) float fac[];             // [column][stream][JS * 16]
    constexpr int JV = JS * 16;
    const int c0 = blockIdx.x / (nH / JV) * NC, jb = blockIdx.x % (nH / JV) * JS, nc = min(NC, (B + 7) / 8 - c0), lane = threadIdx.x & 31, warp = threadIdx.x >> 5, q = warp % nHC, js = warp / nHC, g = lane >> 2, t = lane & 3;
    {
        const uint4 *wp = mixw + (size_t)(q * (nH / 16) + jb + js) * UPK * 32 + lane; const uint2 *ap = am + (size_t)c0 * UPK * 32 + lane;
        float d[NC][4] = {}; uint4 wn; uint2 an[NC];
        const auto ask = [&](int i) {
            wn = wp[i * 32];
            #pragma unroll
            for (int c = 0; c < NC; ++c) if (c < nc) an[c] = ap[(c * UPK + i) * 32]; };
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
            float *f = fac + ((c * 8 + 2 * t) * nHC + q) * JV + js * 16 + g;
            f[0] = sigm(d[c][0]); f[nHC * JV] = sigm(d[c][1]); f[8] = sigm(d[c][2]); f[nHC * JV + 8] = sigm(d[c][3]);
        }
    }
    __syncthreads();
    const int nb = min(NC * 8, B - c0 * 8);
    #pragma unroll 1
    for (int x = threadIdx.x; x < nb * (JV / 4); x += blockDim.x) {
        const int b = x / (JV / 4), v = x % (JV / 4) * 4, j = jb * 16 + v; const size_t co = c0 * 8 + b;
        const size_t h0 = (co * K4 + j) / 4; const float4 *cw = (const float4 *)(hcn + j), *f = (const float4 *)(fac + (size_t)b * nHC * JV + v); const float4 iv = *(const float4 *)(hinv + co * nHC);
        float4 hh[nHC], cc[nHC];
        #pragma unroll
        for (int s = 0; s < nHC; ++s) { hh[s] = HS16 ? hwide4(((const ushort4 *)hs)[h0 + s * (nH / 4)]) : ((const float4 *)hs)[h0 + s * (nH / 4)]; cc[s] = cw[s * (nH / 4)]; }
        const float in[4] = {iv.x, iv.y, iv.z, iv.w}; float4 o = make_float4(0, 0, 0, 0);
        #pragma unroll
        for (int s = 0; s < nHC; ++s) {
            const float4 m = f[s * (JV / 4)]; const float i = in[s];
            o.x = __fadd_rn(o.x, __fmul_rn(m.x, __fmul_rn(__fmul_rn(hh[s].x, i), cc[s].x))); o.y = __fadd_rn(o.y, __fmul_rn(m.y, __fmul_rn(__fmul_rn(hh[s].y, i), cc[s].y)));
            o.z = __fadd_rn(o.z, __fmul_rn(m.z, __fmul_rn(__fmul_rn(hh[s].z, i), cc[s].z))); o.w = __fadd_rn(o.w, __fmul_rn(m.w, __fmul_rn(__fmul_rn(hh[s].w, i), cc[s].w)));
        }
        *(float4 *)(xf + co * nH + j) = make_float4(o.x * (1.0f / nHC), o.y * (1.0f / nHC), o.z * (1.0f / nHC), o.w * (1.0f / nHC));
    }
}
