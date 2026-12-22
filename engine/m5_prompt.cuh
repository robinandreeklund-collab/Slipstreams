// Reading a long prompt with Mistral 5 Nano: the kernels of wide pieces. Included in namespace m5, after m5.cu's formats.
//
// THE GDP STATE IN GROUPS OF EIGHT POSITIONS. k_gdp_rec takes a position at a time, three steps of the delta rule and a
// read of the state each. Here a row of the state meets all 24 keys and 8 queries of a group at once, and what the steps
// inside the group do to each other is put right with the inner products of the keys:
//   x(s) = P(s) (S k_s) + sum_i<s  c(i, s) d_i        d_s = beta_s (v_s - x(s))        c(i, s) = (k_i . k_s) W(i, s)
// with W(i, s) the decays of the positions after i's up to s's, P(s) those from the group's start up to s's, and the same
// x for a query gives the output. A whole group then moves the state: S <- P S + sum_i W(i, end) d_i k_i.
// The norms go into the coefficients, so the keys are read as the convolution left them (BF16 values, nothing new stored).
// The same mathematics as k_gdp in another order of addition: not its bits. The groups count from the start of the read, so
// the bits do not depend on how a text is cut, as long as every piece but the last is a multiple of eight.
constexpr int pG = 8, pST = pG * gHH, pCO = pST + pG;         // positions a group, its steps, its columns (steps, then queries)
static_assert(pST == 24 && pCO == 32 && gK == 128 && gV == 64, "a group's columns are a warp");
struct GdCo { float ct[pST][pCO], p[pCO], be[pST], w[pST], pe, pad[15]; };   // a group's scalars, a head's; ct[i][s]: what step i does to column s
static_assert(sizeof(GdCo) % 16 == 0, "read four floats at a time");
__device__ __forceinline__ int col_pos(int s) { return s < pST ? s / gHH : s - pST; }
// Column s of the group at p0, head h, in the convolved q | k | v.
__device__ __forceinline__ const float *col_key(const float *cv, int p0, int h, int s) {
    const float *c = cv + (size_t)(p0 + col_pos(s)) * gC;
    return s < pST ? c + gQ + (size_t)(h * gHH + s % gHH) * gK : c + (size_t)h * gK;
}
// The scalars: a block per (head, group), 128 threads. A lane a column, a warp a quarter of the key.
__global__ void __launch_bounds__(128) k_gdp_coef(const float *cv, const float *decay, const float *beta, const float *alog, const float *dtb, GdCo *co, int P) {
    __shared__ __align__(16) float B[pST][gK], part[4][pST / 4][32][4];
    __shared__ float sq[4][32], g[pG], rn[pCO], be[pST];
    const int h = blockIdx.x, gx = blockIdx.y, p0 = gx * pG, x = threadIdx.x, s = x & 31, w = x >> 5; GdCo &o = co[(size_t)gx * gH + h];
    const bool in = p0 + col_pos(s) < P; const float4 *src = (const float4 *)col_key(cv, p0, h, s) + w * 8;
    float4 m[8];
    #pragma unroll
    for (int q = 0; q < 8; ++q) m[q] = in ? src[q] : make_float4(0, 0, 0, 0);
    if (s < pST) for (int q = 0; q < 8; ++q) ((float4 *)B[s])[w * 8 + q] = m[q];
    float a = 0;
    #pragma unroll
    for (int q = 0; q < 8; ++q) { a = fmaf(m[q].x, m[q].x, a); a = fmaf(m[q].y, m[q].y, a); a = fmaf(m[q].z, m[q].z, a); a = fmaf(m[q].w, m[q].w, a); }
    sq[w][s] = a;
    if (x < pG) {                                             // the decay, as k_gdp makes it; none behind the text's end
        const int p = p0 + x; float v = 1.0f;
        if (p < P) {
            const float y = decay[(size_t)p * gH + h] + dtb[h], sp = y > 20.0f ? y : (float)log1p((double)(float)exp((double)y));
            v = (float)exp((double)(-(float)exp((double)alog[h]) * sp));
        }
        g[x] = v;
    } else if (w == 1 && s < pST) { const int p = p0 + s / gHH; be[s] = p < P ? sigm(beta[((size_t)p * gH + h) * gHH + s % gHH]) : 0.0f; }
    __syncthreads();
    float d[pST];
    #pragma unroll
    for (int i = 0; i < pST; ++i) d[i] = 0;
    #pragma unroll
    for (int q = 0; q < 8; ++q)
        #pragma unroll
        for (int i = 0; i < pST; ++i) { const float4 k = ((const float4 *)B[i])[w * 8 + q]; d[i] = fmaf(k.x, m[q].x, d[i]); d[i] = fmaf(k.y, m[q].y, d[i]); d[i] = fmaf(k.z, m[q].z, d[i]); d[i] = fmaf(k.w, m[q].w, d[i]); }
    #pragma unroll
    for (int i = 0; i < pST; i += 4) *(float4 *)part[w][i / 4][s] = make_float4(d[i], d[i + 1], d[i + 2], d[i + 3]);
    if (w == 0) rn[s] = 1.0f / sqrtf(sq[0][s] + sq[1][s] + sq[2][s] + sq[3][s] + 1e-6f);
    __syncthreads();                                         // sq was behind the first barrier; the parts and rn are behind this one
    const int ps = col_pos(s);
    for (int n = w; n < pST / 4; n += 4) {
        const float4 a0 = *(const float4 *)part[0][n][s], a1 = *(const float4 *)part[1][n][s], a2 = *(const float4 *)part[2][n][s], a3 = *(const float4 *)part[3][n][s];
        const float t[4] = {a0.x + a1.x + a2.x + a3.x, a0.y + a1.y + a2.y + a3.y, a0.z + a1.z + a2.z + a3.z, a0.w + a1.w + a2.w + a3.w};
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int i = 4 * n + r, pi = i / gHH; const bool on = s < pST ? i < s : pi <= ps;
            float W = 1.0f; for (int u = pi + 1; u <= ps; ++u) W *= g[u];
            o.ct[i][s] = on ? t[r] * rn[i] * rn[s] * W : 0.0f;
        }
    }
    if (w == 0) { float W = 1.0f; for (int u = 0; u <= ps; ++u) W *= g[u]; o.p[s] = rn[s] * W; }
    if (w == 1 && s < pST) { float W = 1.0f; for (int u = ps + 1; u < pG; ++u) W *= g[u]; o.w[s] = rn[s] * W; o.be[s] = be[s]; }
    if (x == 64) { float W = 1.0f; for (int u = 0; u < pG; ++u) W *= g[u]; o.pe = W; }
}
// The walk: a block per (head, VB rows of the state), 128 threads. A lane has one row and KP of its columns in registers for
// the whole piece. The next group is asked for before this one is worked on.
template <int VB, int FEED = 0, bool STATIC_OUT = false, bool SHARED_REDUCE = false>   // FEED = 1, for a test only: the next group is never fetched, the first one's keys, scalars and values serve every group
__global__ void __launch_bounds__(128) k_gdp_walk(float *S, const float *cv, const GdCo *co, float *out, float oscale, int bf, int P) {
    constexpr int SD = 32 / VB, KP = gK / (4 * SD), KQ = KP / 4, NV = (pST * VB + 127) / 128, NC = (int)(sizeof(GdCo) / 16), NCT = (NC + 127) / 128;
    static_assert(32 % VB == 0 && gV % VB == 0 && KP % 4 == 0, "rows a block");
    __shared__ __align__(16) float K[pCO][gK], part[4][pCO / 4][32][4];
    __shared__ __align__(16) GdCo C;
    __shared__ float vb[pST][VB];
    const int h = blockIdx.x / (gV / VB), u0 = blockIdx.x % (gV / VB) * VB, x = threadIdx.x, lane = x & 31, w = x >> 5, v = lane % VB, kp = w * SD + lane / VB, G = (P + pG - 1) / pG;
    float4 *row = (float4 *)(S + ((size_t)h * gV + u0 + v) * gK) + kp * KQ;
    float4 r[KQ], nk[8], nc[NCT]; float nv[NV];
    #pragma unroll
    for (int q = 0; q < KQ; ++q) r[q] = row[q];
    const auto ask = [&](int m) {
        const int p0 = m * pG; const float4 *a = (const float4 *)&co[(size_t)m * gH + h];
        #pragma unroll
        for (int i = 0; i < 8; ++i) { const int s = 4 * i + w; nk[i] = p0 + col_pos(s) < P ? ((const float4 *)col_key(cv, p0, h, s))[lane] : make_float4(0, 0, 0, 0); }
        #pragma unroll
        for (int i = 0; i < NCT; ++i) if (x + 128 * i < NC) nc[i] = a[x + 128 * i];
        #pragma unroll
        for (int i = 0; i < NV; ++i) { const int n = x + 128 * i, s = n / VB, p = p0 + s / gHH; nv[i] = n < pST * VB && p < P ? cv[(size_t)p * gC + gQ + gKK + (size_t)(h * gHH + s % gHH) * gV + u0 + n % VB] : 0.0f; }
    };
    const auto land = [&]() {
        #pragma unroll
        for (int i = 0; i < 8; ++i) ((float4 *)K[4 * i + w])[lane] = nk[i];
        #pragma unroll
        for (int i = 0; i < NCT; ++i) if (x + 128 * i < NC) ((float4 *)&C)[x + 128 * i] = nc[i];
        #pragma unroll
        for (int i = 0; i < NV; ++i) { const int n = x + 128 * i; if (n < pST * VB) vb[n / VB][n % VB] = nv[i]; }
        __syncthreads();
    };
    ask(0); land();
    #pragma unroll 1
    for (int m = 0; m < G; ++m) {
        if (!FEED && m + 1 < G) ask(m + 1);
        float y[pCO], e[pST];
        #pragma unroll
        for (int s = 0; s < pCO; ++s) y[s] = 0;
        #pragma unroll
        for (int q = 0; q < KQ; ++q)
            #pragma unroll
            for (int s = 0; s < pCO; ++s) { const float4 k = ((const float4 *)K[s])[kp * KQ + q]; y[s] = fmaf(r[q].x, k.x, y[s]); y[s] = fmaf(r[q].y, k.y, y[s]); y[s] = fmaf(r[q].z, k.z, y[s]); y[s] = fmaf(r[q].w, k.w, y[s]); }
        #pragma unroll
        for (int s = 0; s < pCO; s += 4) *(float4 *)part[w][s / 4][lane] = make_float4(y[s], y[s + 1], y[s + 2], y[s + 3]);
        __syncthreads();
        const auto reduce = [&](int s) {
            float4 a = make_float4(0, 0, 0, 0);
            #pragma unroll
            for (int n = 0; n < 4; ++n)
                #pragma unroll
                for (int z = 0; z < SD; ++z) { const float4 b = *(const float4 *)part[n][s / 4][v + z * VB]; if (n + z == 0) a = b; else { a.x += b.x; a.y += b.y; a.z += b.z; a.w += b.w; } }
            const float4 f = *(const float4 *)&C.p[s];
            return make_float4(a.x * f.x, a.y * f.y, a.z * f.z, a.w * f.w);
        };
        if constexpr (SHARED_REDUCE) {
            // Eight half-warps each own four columns. Only the owner reads the partial
            // sums for (s,v), so it can reuse the first partial after the ordered sum.
            static_assert(VB == 16 && pCO == 32, "one float4 per thread");
            const int j = w + 4 * (lane / VB);
            *(float4 *)part[0][j][v] = reduce(4 * j);
            __syncthreads();
        }
        #pragma unroll
        for (int s = 0; s < pCO; s += 4) {
            const float4 a = SHARED_REDUCE ? *(const float4 *)part[0][s / 4][v] : reduce(s);
            y[s] = a.x; y[s + 1] = a.y; y[s + 2] = a.z; y[s + 3] = a.w;
        }
        #pragma unroll
        for (int i = 0; i < pST; ++i) {
            const float d = C.be[i] * (vb[i][v] - y[i]);
            #pragma unroll
            for (int s = (i + 1) & ~3; s < pCO; s += 4) {
                if (s >= pST && s + 3 - pST < i / gHH) continue;                  // queries of positions before this step's
                const float4 c = *(const float4 *)&C.ct[i][s]; const float cc[4] = {c.x, c.y, c.z, c.w};
                #pragma unroll
                for (int n = 0; n < 4; ++n) if (s + n < pST ? s + n > i : s + n - pST >= i / gHH) y[s + n] = fmaf(cc[n], d, y[s + n]);
            }
            e[i] = C.w[i] * d;
        }
        if constexpr (STATIC_OUT) {
            // Fixed indices keep y in registers. Warp ownership and arithmetic are unchanged.
            #pragma unroll
            for (int p = 0; p < pG; ++p) if (lane < VB && w == (p & 3) && m * pG + p < P)
                out[(size_t)(m * pG + p) * gOUT + h * gV + u0 + v] = bf16r(y[pST + p] * oscale, bf);
        } else if (lane < VB) {
            #pragma unroll
            for (int p = w; p < pG; p += 4) if (m * pG + p < P) out[(size_t)(m * pG + p) * gOUT + h * gV + u0 + v] = bf16r(y[pST + p] * oscale, bf);
        }
        const float pe = C.pe;
        #pragma unroll
        for (int q = 0; q < KQ; ++q) { r[q].x *= pe; r[q].y *= pe; r[q].z *= pe; r[q].w *= pe; }
        #pragma unroll
        for (int i = 0; i < pST; ++i)
            #pragma unroll
            for (int q = 0; q < KQ; ++q) { const float4 k = ((const float4 *)K[i])[kp * KQ + q]; r[q].x = fmaf(e[i], k.x, r[q].x); r[q].y = fmaf(e[i], k.y, r[q].y); r[q].z = fmaf(e[i], k.z, r[q].z); r[q].w = fmaf(e[i], k.w, r[q].w); }
        __syncthreads();                                     // the shared arrays are free for the next group
        if (!FEED && m + 1 < G) land();
    }
    #pragma unroll
    for (int q = 0; q < KQ; ++q) row[q] = r[q];
}
// P positions from the state S, in stretches of at most PW so the scalars' room stays small (10 KB a position).
constexpr int PW = 4096;
inline size_t gdp_coefs(int P) { return (size_t)((std::min(P, PW) + pG - 1) / pG) * gH; }
template <int VB, int FEED = 0, bool STATIC_OUT = false, bool SHARED_REDUCE = false>
void gdp_prompt(float *S, const float *cv, const float *decay, const float *beta, const float *alog, const float *dtb, GdCo *co, float *out, float oscale, int bf, int P, cudaStream_t sm) {
    for (int a = 0; a < P; a += PW) {
        const int n = std::min(PW, P - a); const float *c = cv + (size_t)a * gC;
        k_gdp_coef<<<dim3(gH, (n + pG - 1) / pG), 128, 0, sm>>>(c, decay + (size_t)a * gH, beta + (size_t)a * gH * gHH, alog, dtb, co, n);
        k_gdp_walk<VB, FEED, STATIC_OUT, SHARED_REDUCE><<<gH * gV / VB, 128, 0, sm>>>(S, c, co, out + (size_t)a * gOUT, oscale, bf, n);
    }
}
