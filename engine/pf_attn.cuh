// Attention for a chunk of a prompt. The columns are positions of one sequence, so PAC of them in a row ask the same
// cached keys: a block takes the CH keys of one key head and answers the QPK heads of all PAC columns, with the keys held
// in registers and the queries passing by. k_attn_x reads the keys again for every column and head: at 16K tokens that was
// three quarters of the time. Every sum runs in the order of k_attn_x and k_attn_c, so the output has the same bits.
constexpr int PAC = 16, PAQ = PAC * QPK;
struct PfGrp { int slot, pos0, n, col0; };                   // n consecutive positions of a slot, in the columns from col0
constexpr size_t PA_DYN = (size_t)PAQ * HD * 4 + (size_t)PAQ * CH * 4;
static_assert(PAQ * HD * 4 == CH * HD * 2 && PAQ == 64 && HD == 256 && CH == 128, "the queries and the values take the same room, one after the other");
// The groups of a chunk: each segment cut in runs of at most PAC columns. Runs beside k_pf_setup; ng: the room.
__global__ void k_pf_groups(const PfTab *pf, PfGrp *grp, int ng) { PDL_WAIT();
    int g = 0;
    for (int i = 0; i < pf->nseg; ++i) { const Pf p = pf->seg[i]; for (int k = 0; k < p.n && g < ng; k += PAC) grp[g++] = PfGrp{p.slot, p.pos0 + k, min(PAC, p.n - k), p.col0 + k}; }
    for (; g < ng; ++g) grp[g] = PfGrp{0, 0, 0, 0};
}
// The queries of every column, normed and turned as in k_attn_x; laid out [column][head][4][quarter][value mod 4][4]: what the lanes of k_attn_pf ask for at a time lies in a row.
__global__ void k_attn_q(const float *proj, const float *qnw, const float *cs_all, const float *sn_all, float *qt, const int *st2) { PDL_WAIT();
    __shared__ float red[HD], res;
    const int c = blockIdx.x / QH, h = blockIdx.x % QH, d = threadIdx.x; const int *sc = st2 + c * 256;
    if (sc[5] < 0) return;
    const int pos = sc[0], dp = d < ROT / 2 ? d + ROT / 2 : d - ROT / 2;
    const float *pq = proj + (size_t)c * N_IN + h * 512; const float x = pq[d], xp = d < ROT ? pq[dp] : 0.0f;
    red[d] = x * x;
    __syncthreads();
    if (d < 32) {
        float a[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) a[k] = red[d + 32 * k];
        for (int sp = 4; sp > 0; sp >>= 1) for (int k = 0; k < sp; ++k) a[k] += a[k + sp];
        float cc = a[0];
        for (int o = 16; o > 0; o >>= 1) cc += __shfl_down_sync(0xffffffffu, cc, o);
        if (d == 0) res = cc;
    }
    __syncthreads();
    const float inv = 1.0f / sqrtf(res / HD + 1e-6f);
    float a = bf16r(qnw[d] * (x * inv));
    if (d < ROT) {
        const float bb = bf16r(qnw[dp] * (xp * inv)), csd = cs_all[(size_t)pos * 32 + (d & 31)], snd = sn_all[(size_t)pos * 32 + (d & 31)];
        if (d < ROT / 2) a = bf16r(a * csd - bb * snd); else a = bf16r(a * csd + bb * snd);
    }
    const int v = d & 63; qt[((size_t)c * QH + h) * HD + (v >> 4) * 64 + (d >> 6) * 16 + (v & 3) * 4 + (v >> 2 & 3)] = a;
}
// Grid: groups * KVH * chunks of keys, 512 threads. grp: the groups of this launch; the sums go to [group * PAC + column][head][chunk].
__global__ void __launch_bounds__(512) k_attn_pf(const float *qt, const uint16_t *K16, const uint16_t *V16, float *mpart, float *lpart, float *opart, const PfGrp *grp, int ctx) { PDL_WAIT();
    extern __shared__ __align__(16) float sm[];              // the queries, later the values; then the weights [query][position mod 16][8]
    const int nch = ctx / CH, g = blockIdx.x / (KVH * nch), kvh = blockIdx.x / nch % KVH, chunk = blockIdx.x % nch, t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const PfGrp G = grp[g];
    if (G.n <= 0 || chunk * CH > G.pos0 + G.n - 1) return;
    float *const w = sm + PAQ * HD; const int nq = G.n * QPK;
    const size_t row = ((size_t)(G.slot * KVH + kvh) * ctx + chunk * CH) * HD;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { const int e = t + 512 * i, q = e >> 6; if (q < nq) ((float4 *)sm)[e] = ((const float4 *)(qt + ((size_t)(G.col0 + q / QPK) * QH + kvh * QPK + q % QPK) * HD))[e & 63]; }
    {
        // A lane loads a quarter of one key (c) and swaps with its three neighbours: it then has every fourth value of that quarter of four keys, one running sum each.
        const int pg = t >> 4, c = (t >> 2) & 3, j = t & 3;
        float kv[4][16];
        {
            const uint4 *kk = (const uint4 *)(K16 + row + (size_t)(pg * 4 + j) * HD + c * 64); uint32_t u[32];
            #pragma unroll
            for (int i = 0; i < 8; ++i) { const uint4 a = kk[i]; u[4 * i] = a.x; u[4 * i + 1] = a.y; u[4 * i + 2] = a.z; u[4 * i + 3] = a.w; }
            #pragma unroll
            for (int x = 0; x < 4; ++x)
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    uint32_t v = (j ^ x) & 2 ? u[2 * i + 1] : u[2 * i];
                    if (x) v = __shfl_xor_sync(0xffffffffu, v, x);
                    kv[x][i] = __uint_as_float(j & 1 ? v & 0xffff0000u : v << 16);
                }
        }
        __syncthreads();
        const int pi = pg * 4 + j, at = (pi & 15) * 8 + (pi >> 4), p = chunk * CH + pi;
        #pragma unroll 1
        for (int q = 0; q < nq; ++q) {
            const float4 *qq = (const float4 *)(sm + q * HD + c * 16 + j * 4); float d[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int i = 0; i < 4; ++i) { const float4 f = qq[16 * i];
                #pragma unroll
                for (int x = 0; x < 4; ++x) { d[x] = fmaf(f.x, kv[x][4 * i], d[x]); d[x] = fmaf(f.y, kv[x][4 * i + 1], d[x]); d[x] = fmaf(f.z, kv[x][4 * i + 2], d[x]); d[x] = fmaf(f.w, kv[x][4 * i + 3], d[x]); } }
            const float s0 = d[0] + __shfl_xor_sync(0xffffffffu, d[1], 1), s2 = d[2] + __shfl_xor_sync(0xffffffffu, d[3], 1);
            float s = s0 + __shfl_xor_sync(0xffffffffu, s2, 2);
            s += __shfl_xor_sync(0xffffffffu, s, 4); s += __shfl_xor_sync(0xffffffffu, s, 8);
            if (c == 0) w[q * CH + at] = p <= G.pos0 + q / QPK ? s * 0.0625f : -INFINITY;
        }
    }
    __syncthreads();
    const auto out = [&](int q) { return ((size_t)(g * PAC + q / QPK) * QH + kvh * QPK + q % QPK) * nch + chunk; };
    #pragma unroll
    for (int k = 0; k < 4; ++k) {                            // the softmax, a warp four queries
        const int q = warp * 4 + k; if (q >= nq) break;
        const auto at = [&](int p) { return q * CH + (p & 15) * 8 + (p >> 4); };
        const int i0 = at(lane), i1 = at(lane + 64), i2 = at(lane + 32), i3 = at(lane + 96);
        float a = w[i0], b = w[i1], c = w[i2], d = w[i3], m = fmaxf(fmaxf(a, b), fmaxf(c, d));
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) m = fmaxf(m, __shfl_xor_sync(0xffffffffu, m, o));
        const bool none = m == -INFINITY;                    // a column before this chunk of keys; k_attn_c does not read its sums
        a = none ? 0.0f : expf(a - m); b = none ? 0.0f : expf(b - m); c = none ? 0.0f : expf(c - m); d = none ? 0.0f : expf(d - m);
        w[i0] = a; w[i1] = b; w[i2] = c; w[i3] = d;
        float cc = (a + b) + (c + d);
        for (int o = 16; o > 0; o >>= 1) cc += __shfl_down_sync(0xffffffffu, cc, o);
        if (lane == 0) { mpart[out(q)] = m; lpart[out(q)] = cc; }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < 8; ++i) ((uint4 *)sm)[t + 512 * i] = ((const uint4 *)(V16 + row))[t + 512 * i];
    __syncthreads();
    if (warp * 4 >= nq) return;
    // The values: a lane eight of them for the warp's four queries, the sixteen part sums one after another.
    float o[4][8];
    #pragma unroll 1
    for (int s = 0; s < 16; ++s) {
        float v[8][8];
        #pragma unroll
        for (int m = 0; m < 8; ++m) { const uint4 u = ((const uint4 *)sm)[(s + 16 * m) * 32 + lane];
            v[m][0] = __uint_as_float(u.x << 16); v[m][1] = __uint_as_float(u.x & 0xffff0000u); v[m][2] = __uint_as_float(u.y << 16); v[m][3] = __uint_as_float(u.y & 0xffff0000u);
            v[m][4] = __uint_as_float(u.z << 16); v[m][5] = __uint_as_float(u.z & 0xffff0000u); v[m][6] = __uint_as_float(u.w << 16); v[m][7] = __uint_as_float(u.w & 0xffff0000u); }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float4 *wp = (const float4 *)(w + (warp * 4 + k) * CH + s * 8); const float4 a = wp[0], b = wp[1]; const float ww[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                float x = 0.0f;
                #pragma unroll
                for (int m = 0; m < 8; ++m) x = fmaf(ww[m], v[m][d], x);
                o[k][d] = s ? o[k][d] + x : x;
            }
        }
    }
    #pragma unroll
    for (int k = 0; k < 4; ++k) { const int q = warp * 4 + k; if (q >= nq) break;
        float4 *op = (float4 *)(opart + out(q) * HD + lane * 8); op[0] = make_float4(o[k][0], o[k][1], o[k][2], o[k][3]); op[1] = make_float4(o[k][4], o[k][5], o[k][6], o[k][7]); }
}
// k_attn_c for the columns of the groups; one chunk of keys too (its factor is 1). Grid: groups * PAC * QH * CDP blocks of 512 threads.
__global__ void k_attn_pfc(const float *proj, const float *mpart, const float *lpart, const float *opart, float *mix, const PfGrp *grp, int ctx) { PDL_WAIT();
    const int sb = blockIdx.x / (QH * CDP); const PfGrp G = grp[sb / PAC]; const int i = sb % PAC, nch = ctx / CH;
    if (i >= G.n) return;
    attn_comb(proj + (size_t)(G.col0 + i) * N_IN, mpart + (size_t)sb * QH * nch, lpart + (size_t)sb * QH * nch, opart + (size_t)sb * QH * nch * HD, mix + (size_t)(G.col0 + i) * H,
              (G.pos0 + i) / CH + 1, nch, blockIdx.x % (QH * CDP));
}
