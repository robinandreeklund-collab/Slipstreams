// The gate of a wide launch with less memory traffic. Include in namespace q4 after k4_moe_fin4.
//   k4_mix_in_wf  k4_mix_in_ww that first pays what is owed to the residual streams (WB 1: the attention side's y, WB 2: the experts' sum),
//                 so they are read and written once instead of twice, and does not write the normed streams: only each stream's factor (hinv).
//   k4_mix_ux     the up product and the mix: the normed values are made again from the streams, which are still in the cache: the same
//                 three floats multiplied in the same order, so the same bits.
// A block goes through NCW columns, the first rotation group of all of them and then the second, with a group's weights in registers.
template <int WB, int NCW>
__global__ void __launch_bounds__(128) k4_mix_in_wf(float *hs, const float *hcn, float *hinv, const float *sign, signed char *x8, float *xtw, int B, const float *inj, const float *y,
                                                    const float *wsel, const int *loc, const float *ysh, const float *sgw) { PDL_WAIT();
    constexpr int G = K4 / 2, M = G / 512, MS = nH / 512; static_assert(M == 8 && MS == 4, "eight pieces a group");
    __shared__ __align__(16) float xs[M][512]; __shared__ float4 own[WB == 2 ? NCW : 1][WB == 2 ? MS : 1][128]; __shared__ float wsum[2][4]; __shared__ int qmax[M], qsum[M];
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
        for (int m = 0; m < M; ++m) a[m] = *(const float4 *)(hs + base + m * 512 + i0);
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
                *(float4 *)(hs + base + m * 512 + i0) = a[m];
            }
        }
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
        // rot512_round, the eight pieces at once
        #pragma unroll
        for (int j = 0; j < M; ++j) {
            float *u = v[j];
            { const float p = u[0] + u[1], q = u[0] - u[1], x = u[2] + u[3], z = u[2] - u[3]; u[0] = p + x; u[1] = q + z; u[2] = p - x; u[3] = q - z; }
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
        const float4 *h = (const float4 *)(hs + co * K4 + j), *cw = (const float4 *)(hcn + j), *f = (const float4 *)(fac + (size_t)b * nHC * JV + v); const float4 iv = *(const float4 *)(hinv + co * nHC);
        float4 hh[nHC], cc[nHC];
        #pragma unroll
        for (int s = 0; s < nHC; ++s) { hh[s] = h[s * (nH / 4)]; cc[s] = cw[s * (nH / 4)]; }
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
