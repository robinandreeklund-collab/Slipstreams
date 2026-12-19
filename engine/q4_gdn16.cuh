// DeltaNet's state in groups of sixteen positions on the tensor cores, the same floats for every way a text is read.
// Include in namespace q4 after mma_f16 and hf2.
//
// A group is the positions 16 m .. 16 m + 15 of the TEXT, never of a launch. The kept state S stands at a group's start;
// the positions after it are a log of (k, decay, delta). A position is computed from S and the positions of its own group
// before it, always in the same order:
//   a(t) = P(t) (S k_t) + sum_j<t  c(t, j) delta_j      delta_t = beta_t (v_t - a(t))      c(t, j) = (k_j . k_t) W(j, t)
//   o(t) = P(t) (S q_t) + sum_j<=t e(t, j) delta_j                                        e(t, j) = (k_j . q_t) W(j, t)
// W(j, t): the decays of j + 1 .. t; P(t): of the group's start .. t. A whole group then moves S: P(15) S + sum_j k_j W(j, 15) delta_j.
// Nothing in it looks at a later position or at the launch, so a step, a draft of eight and a prompt of 4,096 agree to the bit.
//
// GSeg: pos0 the first new position, base the position S stands at (a multiple of 16, pos0 - base < 32). commit: every new
// position is certain (a prompt, a step); else only the first is (the guesses follow it), and S is moved no further than that allows.
// A step leaves a group it has filled to the launch after it, which moves S before its wait, while the kernel before it runs.
// The state stands at gdn_base_after(seg) when the launch is done. A rejected draft is undone by a smaller pos0.
struct GSeg { int slot, col0, n, pos0, base, commit, g0, pad; };   // g0: the segment's first group in the packets
constexpr int GG = 16, GLOG = 32;                          // commit: 0: the columns behind the first are guesses; else they hold, and the state stays where a sequence can go on from commit - 1 positions before the end
__host__ __device__ __forceinline__ int gdn_groups(const GSeg &s) { return (s.pos0 + s.n - s.base + GG - 1) / GG; }
__host__ __device__ __forceinline__ int gdn_base_after(const GSeg &s) { return (s.pos0 + (s.n < 2 ? 0 : s.commit ? s.n - (s.commit - 1) : 1)) / GG * GG; }
struct GLog { float k[GLOG][gKH][gLD], delta[GLOG][gVH][gLD], dec[GLOG][gVH]; int base, pad[3]; };   // by position % 32
constexpr size_t gSW = (size_t)gVH * gLD * gLD + sizeof(GLog) / 4;                  // a slot's words in a layer: the state, then its log
__device__ __forceinline__ GLog &gdn_glog(float *Sg, int slot) { return *(GLog *)(Sg + slot * gSW + (size_t)gVH * gLD * gLD); }
struct GPack { uint4 ka[8][32], qa[8][32], kt[8][32]; };                           // a group's keys and queries as fragments; a key head's
struct GCoef { float c[GG][GG], e[GG][GG], p[GG], w[GG], beta[GG]; float pad[16]; };   // a group's scalars; a value head's
static_assert(gLD == 128 && gVH == 2 * gKH, "fragments of 128 keys");
__device__ __forceinline__ void trans8(uint32_t &d, uint32_t s) { asm volatile("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(d) : "r"(s)); }

struct GWork { float kf[GG][gLD], qf[GG][gLD], raw[2][GG][GG], dd[2][GG]; };       // raw[0][t][j] = k_j . k_t, raw[1]: k_j . q_t
// The fragments, the dots and the scalars of sixteen keys and queries that stand in shared memory, behind a barrier.
template <class Out>
__device__ __forceinline__ void g16_fragments(const float (*kf)[gLD], const float (*qf)[gLD], float (*raw)[GG][GG], const float (*dd)[GG], GPack &o, const Out &coef) {
    const int x = threadIdx.x, lane = x & 31, w = x >> 5, g = lane >> 2, t = lane & 3;
    for (int s = w; s < 8; s += 4) {
        const int a = 16 * s + 2 * t, b = a + 8, r = 16 * s + g, u = 2 * t, y = u + 8;
        o.ka[s][lane] = make_uint4(hf2(kf[g][a], kf[g][a + 1]), hf2(kf[g + 8][a], kf[g + 8][a + 1]), hf2(kf[g][b], kf[g][b + 1]), hf2(kf[g + 8][b], kf[g + 8][b + 1]));
        o.qa[s][lane] = make_uint4(hf2(qf[g][a], qf[g][a + 1]), hf2(qf[g + 8][a], qf[g + 8][a + 1]), hf2(qf[g][b], qf[g][b + 1]), hf2(qf[g + 8][b], qf[g + 8][b + 1]));
        o.kt[s][lane] = make_uint4(hf2(kf[u][r], kf[u + 1][r]), hf2(kf[u][r + 8], kf[u + 1][r + 8]), hf2(kf[y][r], kf[y + 1][r]), hf2(kf[y][r + 8], kf[y + 1][r + 8]));
    }
    __syncthreads();
    {   // the dots: rows j (keys), columns t (warp 0, 1: keys; 2, 3: queries)
        const float (*const B)[gLD] = w < 2 ? kf : qf; const int c0 = (w & 1) * 8; float d[4] = {0, 0, 0, 0};
        #pragma unroll
        for (int s = 0; s < 8; ++s) { const int a = 16 * s + 2 * t; const uint4 f = o.ka[s][lane]; mma_f16(d, f.x, f.y, f.z, f.w, hf2(B[c0 + g][a], B[c0 + g][a + 1]), hf2(B[c0 + g][a + 8], B[c0 + g][a + 9])); }
        float (*const R)[GG] = raw[w >> 1];
        R[c0 + 2 * t][g] = d[0]; R[c0 + 2 * t + 1][g] = d[1]; R[c0 + 2 * t][g + 8] = d[2]; R[c0 + 2 * t + 1][g + 8] = d[3];
    }
    __syncthreads();
    if (x < 2 * (GG + 1)) {                                  // a thread a (value head, j); j = -1: products from the group's start
        const int v = x / (GG + 1), j = x % (GG + 1) - 1; float P = 1;
        if (GCoef *C = coef(v)) {
            #pragma unroll
            for (int u = 0; u < GG; ++u) {
                if (j < 0) { P = u ? __fmul_rn(P, dd[v][u]) : dd[v][0]; C->p[u] = P; continue; }
                if (u > j) P = u == j + 1 ? dd[v][u] : __fmul_rn(P, dd[v][u]);
                C->c[u][j] = u > j ? __fmul_rn(raw[0][u][j], P) : 0.0f; C->e[u][j] = u >= j ? __fmul_rn(raw[1][u][j], P) : 0.0f;
                if (u == GG - 1) C->w[j] = P;
            }
        }
    }
}
// A group's packet for one key head, by the block's first 128 threads. C: the scalars of its value heads [v], where ask(v) says so.
template <class Out>
__device__ __forceinline__ void g16_packet(const float *qkn, const float *meta, const GLog &L, const GSeg &sg, int m, int kh, GWork &W, GPack &o, const Out &coef) {
    const int x = threadIdx.x, lane = x & 31, w = x >> 5, g = lane >> 2, t = lane & 3, p0 = sg.base + GG * m;
    #pragma unroll
    for (int j = 0; j < GG; ++j) {
        const int pos = p0 + j, b = sg.col0 + pos - sg.pos0; float k = 0, q = 0;
        if (pos < sg.pos0) k = L.k[pos % GLOG][kh][x];
        else if (pos < sg.pos0 + sg.n) { const float *s = qkn + ((size_t)b * 2 * gKH + 2 * kh) * gLD; q = s[x]; k = s[gLD + x]; }
        W.kf[j][x] = k; W.qf[j][x] = q;
    }
    if (x < 2 * GG) {
        const int v = x / GG, j = x % GG, pos = p0 + j, h = 2 * kh + v; float d = 1, be = 0;
        if (pos < sg.pos0) d = L.dec[pos % GLOG][h];
        else if (pos < sg.pos0 + sg.n) { const float *u = meta + (size_t)(sg.col0 + pos - sg.pos0) * 2 * gVH; d = u[h]; be = u[gVH + h]; }
        W.dd[v][j] = d; if (GCoef *C = coef(v)) C->beta[j] = be;
    }
    __syncthreads();
    g16_fragments(W.kf, W.qf, W.raw, W.dd, o, coef);
}
// Packets of a wide launch: a block per (group, key head), 128 threads. gi: the groups' (segment, index) list.
__global__ void __launch_bounds__(128) k4_g16_prep(const float *qkn, const float *meta, float *Sg, const GSeg *segs, const int2 *gi, GPack *gp, GCoef *gc) { PDL_WAIT();
    __shared__ GWork W; __shared__ __align__(16) GPack P; __shared__ __align__(16) GCoef C[2];
    const int gx = blockIdx.x / gKH, kh = blockIdx.x % gKH; if (gi[gx].x < 0) return; const GSeg sg = segs[gi[gx].x];
    g16_packet(qkn, meta, gdn_glog(Sg, sg.slot), sg, gi[gx].y, kh, W, P, [&](int v) { return &C[v]; });
    __syncthreads();
    uint4 *a = (uint4 *)&gp[(size_t)gx * gKH + kh]; const uint4 *s = (const uint4 *)&P; for (int i = threadIdx.x; i < (int)(sizeof P / 16); i += 128) a[i] = s[i];
    a = (uint4 *)&gc[(size_t)gx * gVH + 2 * kh]; s = (const uint4 *)C; for (int i = threadIdx.x; i < (int)(sizeof C / 16); i += 128) a[i] = s[i];
}
// Sixteen positions from the state S at their start. v: what a position adds, or its delta where it is settled (m0, m1: not).
__device__ __forceinline__ void g16_group(const float (*S)[4], const GPack &K, const GCoef &C, const float2 *v, bool m0, bool m1, float *dl, float *o) {
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    float a[4] = {0, 0, 0, 0}; o[0] = o[1] = o[2] = o[3] = 0;      // positions g, g + 8 by columns d0, d0 + 1
    #pragma unroll
    for (int s = 0; s < 8; ++s) { uint32_t b0, b1; trans8(b0, hf2(S[s][0], S[s][1])); trans8(b1, hf2(S[s][2], S[s][3])); const uint4 k = K.ka[s][lane], q = K.qa[s][lane]; mma_f16(a, k.x, k.y, k.z, k.w, b0, b1); mma_f16(o, q.x, q.y, q.z, q.w, b0, b1); }
    float be[2]; const bool mine[2] = {m0, m1};
    #pragma unroll
    for (int r = 0; r < 2; ++r) {
        const float p = C.p[g + 8 * r]; be[r] = C.beta[g + 8 * r];
        a[2 * r] = __fmul_rn(p, a[2 * r]); a[2 * r + 1] = __fmul_rn(p, a[2 * r + 1]); o[2 * r] = __fmul_rn(p, o[2 * r]); o[2 * r + 1] = __fmul_rn(p, o[2 * r + 1]);
        dl[2 * r] = v[r].x; dl[2 * r + 1] = v[r].y;
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        float c[2][4], e[2][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i) { const float4 u = *(const float4 *)&C.c[g + 8 * i][4 * q], z = *(const float4 *)&C.e[g + 8 * i][4 * q]; c[i][0] = u.x; c[i][1] = u.y; c[i][2] = u.z; c[i][3] = u.w; e[i][0] = z.x; e[i][1] = z.y; e[i][2] = z.z; e[i][3] = z.w; }
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int j = 4 * q + n, r = j >> 3;
            if (g == (j & 7) && mine[r]) { dl[2 * r] = __fmul_rn(__fsub_rn(dl[2 * r], a[2 * r]), be[r]); dl[2 * r + 1] = __fmul_rn(__fsub_rn(dl[2 * r + 1], a[2 * r + 1]), be[r]); }
            const float y = __shfl_sync(0xffffffffu, dl[2 * r], (j & 7) * 4 + t), z = __shfl_sync(0xffffffffu, dl[2 * r + 1], (j & 7) * 4 + t);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {                // a coefficient that is none is zero, and leaves the sum as it was
                if (i >= r) { a[2 * i] = fmaf(c[i][n], y, a[2 * i]); a[2 * i + 1] = fmaf(c[i][n], z, a[2 * i + 1]); o[2 * i] = fmaf(e[i][n], y, o[2 * i]); o[2 * i + 1] = fmaf(e[i][n], z, o[2 * i + 1]); }
            }
        }
    }
}
__device__ __forceinline__ void g16_move(float (*S)[4], const GPack &K, const GCoef &C, const float *dl) {
    const int lane = threadIdx.x & 31, g = lane >> 2;
    const float w0 = C.w[g], w1 = C.w[g + 8], ps = C.p[GG - 1]; uint32_t b0, b1;
    trans8(b0, hf2(__fmul_rn(dl[0], w0), __fmul_rn(dl[1], w0))); trans8(b1, hf2(__fmul_rn(dl[2], w1), __fmul_rn(dl[3], w1)));
    #pragma unroll
    for (int s = 0; s < 8; ++s) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) S[s][i] = __fmul_rn(S[s][i], ps);
        const uint4 k = K.kt[s][lane]; mma_f16(S[s], k.x, k.y, k.z, k.w, b0, b1);
    }
}
// The walk: a block per (segment, value head, 32 value columns), a warp for eight of them with their whole state in registers.
// PK: the packets come from k4_g16_prep, two in shared memory in turn; else the block makes its own (a step, a draft).
template <bool PK>
__global__ void __launch_bounds__(128) k4_g16_state(const float *qkv, const float *qkn, const float *meta, float *Sg, float *out, const GSeg *segs, const GPack *gp, const GCoef *gc, const float *tail = nullptr) {
    struct Stage { GPack k; GCoef c; };
    __shared__ __align__(16) Stage sm[PK ? 2 : 1]; __shared__ __align__(16) unsigned char wk[PK ? 16 : sizeof(GWork)];
    const int bx = blockIdx.x % (gVH * 4), h = bx / 4, kh = h / 2, x = threadIdx.x, lane = x & 31, g = lane >> 2, t = lane & 3, d0 = (bx % 4) * 32 + (x >> 5) * 8 + 2 * t;
    const GSeg sg = segs[blockIdx.x / (gVH * 4)]; const int G = gdn_groups(sg), fin = gdn_base_after(sg), end = sg.pos0 + sg.n; if (sg.n == 0 && fin == sg.base) { PDL_WAIT(); return; }
    float *const Sp = Sg + sg.slot * gSW + (size_t)h * gLD * gLD + d0; GLog &L = gdn_glog(Sg, sg.slot);
    float S[8][4];                                           // keys 16 s + g, + 8; value columns d0, + 1
    #pragma unroll
    for (int s = 0; s < 8; ++s) { const float2 a = *(const float2 *)(Sp + (16 * s + g) * gLD), b = *(const float2 *)(Sp + (16 * s + g + 8) * gLD); S[s][0] = a.x; S[s][1] = a.y; S[s][2] = b.x; S[s][3] = b.y; }
    PDL_WAIT();
    constexpr int N4 = sizeof(Stage) / 16, NT = (N4 + 127) / 128; uint4 nx[NT]; float2 vn[2];
    const auto ask = [&](int m) {
        if (PK) {
            const uint4 *a = (const uint4 *)&gp[(size_t)(sg.g0 + m) * gKH + kh], *b = (const uint4 *)&gc[(size_t)(sg.g0 + m) * gVH + h];
            #pragma unroll
            for (int i = 0; i < NT; ++i) { const int y = x + 128 * i, k = (int)(sizeof(GPack) / 16); if (y < N4) nx[i] = y < k ? a[y] : b[y - k]; }
        }
        #pragma unroll
        for (int r = 0; r < 2; ++r) {                        // a pending position: its delta in v's place
            const int pos = sg.base + GG * m + g + 8 * r;
            vn[r] = pos < sg.pos0 ? *(const float2 *)&L.delta[pos % GLOG][h][d0] : pos < end ? *(const float2 *)(qkv + (size_t)(sg.col0 + pos - sg.pos0) * gCONV + 2 * gKH * gLD + h * gLD + d0) : make_float2(0, 0);
        }
    };
    const auto land = [&](int m) {
        if (PK) {
            uint4 *const o = (uint4 *)&sm[PK ? m & 1 : 0];
            #pragma unroll
            for (int i = 0; i < NT; ++i) if (x + 128 * i < N4) o[x + 128 * i] = nx[i];
        }
        __syncthreads();
    };
    ask(0); land(0);
    #pragma unroll 1
    for (int m = 0; m < G; ++m) {
        const int p0 = sg.base + GG * m; const Stage &M = sm[PK ? m & 1 : 0]; const float2 v[2] = {vn[0], vn[1]};
        if (!PK) { g16_packet(qkn, meta, L, sg, m, kh, *(GWork *)wk, sm[0].k, [&](int q) { return q == (h & 1) ? &sm[0].c : (GCoef *)nullptr; }); __syncthreads(); }
        if (m + 1 < G) ask(m + 1);
        float dl[4], o[4]; g16_group(S, M.k, M.c, v, p0 + g >= sg.pos0, p0 + g + 8 >= sg.pos0, dl, o);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int pos = p0 + g + 8 * r; if (pos < sg.pos0 || pos >= end) continue;
            *(float2 *)(out + (size_t)(sg.col0 + pos - sg.pos0) * gOUT + h * gLD + d0) = make_float2(o[2 * r], o[2 * r + 1]);
            if (pos >= fin) *(float2 *)&L.delta[pos % GLOG][h][d0] = make_float2(dl[2 * r], dl[2 * r + 1]);
        }
        if (p0 + GG <= end) {                                // the group is whole: the state after it
            g16_move(S, M.k, M.c, dl);
            if (p0 + GG == fin) {
                #pragma unroll
                for (int s = 0; s < 8; ++s) { *(float2 *)(Sp + (16 * s + g) * gLD) = make_float2(S[s][0], S[s][1]); *(float2 *)(Sp + (16 * s + g + 8) * gLD) = make_float2(S[s][2], S[s][3]); }
            }
        }
        if (m + 1 < G) land(m + 1);
    }
    if (bx % 4 == 0)                                         // the log's keys and decays, once a key head and a value head
        for (int pos = max(fin, sg.pos0); pos < end; ++pos) {
            const size_t b = sg.col0 + pos - sg.pos0;
            if (x == 0) L.dec[pos % GLOG][h] = tail ? gc[(size_t)(sg.g0 + (pos - sg.base) / GG) * gVH + h].pad[pos % GG] : meta[b * 2 * gVH + h];
            if (!(h & 1)) L.k[pos % GLOG][kh][x] = tail ? tail[(((size_t)(blockIdx.x / (gVH * 4)) * GLOG + pos % GLOG) * gKH + kh) * gLD + x] : qkn[(b * 2 * gKH + 2 * kh + 1) * gLD + x];
        }
}
// A launch's segments for the kernels above, once before its layers. S0: the first DeltaNet
// layer's states; where a slot's stands is kept in its log there, the same for every layer. ng groups in gi, the rest -1. pos: a plain step instead, stream b in column b.
__global__ void k4_g16_plan(const Seg *cs, const Pend *pd, const int *pos, GSeg *gs, int2 *gi, float *S0, int nseg, int ng) { PDL_WAIT();
    if (threadIdx.x) return;
    int g = 0;
    for (int i = 0; i < nseg; ++i) {
        GSeg o = {0, 0, 0, 0, 0, 1, g, 0};
        if (pos) { o.slot = i; o.col0 = i; o.n = 1; o.pos0 = pos[i]; } else { o.slot = cs[i].slot; o.col0 = cs[i].col0; o.n = cs[i].n; o.pos0 = cs[i].pos0; o.commit = pd[i].commit; }
        if (o.n > 0) { int &at = gdn_glog(S0, o.slot).base; if (o.pos0 == 0) at = 0; o.base = at; at = gdn_base_after(o); } else { o.pos0 = o.base = 0; }
        const int k = gdn_groups(o); for (int m = 0; m < k && g < ng; ++m) gi[g++] = make_int2(i, m);
        gs[i] = o;
    }
    for (; g < ng; ++g) gi[g] = make_int2(-1, 0);
}
__host__ __device__ __forceinline__ int gdn_room(int B, int nseg) { return B / GG + 3 * nseg; }   // pos0 - base < 32

// A narrow launch's DeltaNet as one kernel: convolution, norms, the walk and the output's norm and gate. A cluster of four
// blocks a (segment, value head), 128 threads. NC: the most columns a segment may have (at most 8, so two groups at most).
// Writes the ring itself if ringin (else k4_gdn_ring after). Every float is that of the kernels apart.
template <int NC>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(128) k4_g16_cl4(const float *proj, int stride, const float *convw, float *ring, int R, const float *a_log, const float *dt_bias,
        float *Sg, const float *gnorm, float *out, const GSeg *segs, int ringin) {
    static_assert(NC <= 8, "two groups");
    __shared__ float kk[2 * GG][gLD], qf[GG][gLD], raw[2][GG][GG], dd[2][GG], be[2 * GG], dc[2 * GG], nq[NC][gLD], vs[NC][32], ov[NC][32], sq[NC][32];
    __shared__ __align__(16) GPack K; __shared__ __align__(16) GCoef C;
    const int quarter = blockIdx.x & 3, sh = blockIdx.x >> 2, h = sh % gVH, kh = h / 2, x = threadIdx.x, lane = x & 31, g = lane >> 2, t = lane & 3, dw = (x >> 5) * 8 + 2 * t, d0 = quarter * 32 + dw;
    const GSeg sg = segs[sh / gVH]; const int G = gdn_groups(sg), fin = gdn_base_after(sg), end = sg.pos0 + sg.n; if (sg.n == 0) { PDL_WAIT(); return; }
    // Before the wait: what earlier launches left - the state, the log, the ring's taps - and the weights.
    float *const Sp = Sg + sg.slot * gSW + (size_t)h * gLD * gLD + d0; GLog &L = gdn_glog(Sg, sg.slot); float S[8][4]; float2 vo[2][2];
    #pragma unroll
    for (int s = 0; s < 8; ++s) { const float2 a = *(const float2 *)(Sp + (16 * s + g) * gLD), b = *(const float2 *)(Sp + (16 * s + g + 8) * gLD); S[s][0] = a.x; S[s][1] = a.y; S[s][2] = b.x; S[s][3] = b.y; }
    #pragma unroll
    for (int i = 0; i < 4; ++i) { const int pos = sg.base + g + 8 * i; vo[i >> 1][i & 1] = pos < sg.pos0 ? *(const float2 *)&L.delta[pos % GLOG][h][d0] : make_float2(0, 0); }
    #pragma unroll
    for (int j = 0; j < 2 * GG; ++j) kk[j][x] = sg.base + j < sg.pos0 ? L.k[(sg.base + j) % GLOG][kh][x] : 0.0f;
    if (x < 2 * GG) { const int pos = sg.base + x; dc[x] = pos < sg.pos0 ? L.dec[pos % GLOG][h] : 1.0f; be[x] = 0; }
    const int chs[3] = {kh * gLD + x, gKH * gLD + kh * gLD + x, 2 * gKH * gLD + h * gLD + quarter * 32 + lane}; const bool vw = x < 32, qkw = quarter == 0 && !(h & 1);
    float4 cw[3]; float *rg[3]; float tp[3][3 + NC];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        cw[j] = *(const float4 *)(convw + (size_t)chs[j] * 4); rg[j] = rg_at(ring, sg.slot, chs[j], R);
        #pragma unroll
        for (int i = 0; i < 3; ++i) tp[j][i] = rg[j][rgi((sg.pos0 + 3 * R - 3 + i) % R)];
    }
    const float ea = expf(a_log[h]), dtb = dt_bias[h], gn = gnorm[quarter * 32 + lane];
    PDL_WAIT();
    float z[NC], q[NC], k[NC];
    #pragma unroll
    for (int i = 0; i < NC; ++i) {
        const float *p = proj + (size_t)(sg.col0 + (i < sg.n ? i : 0)) * stride;
        #pragma unroll
        for (int j = 0; j < 3; ++j) tp[j][3 + i] = p[chs[j]];
        z[i] = p[gCONV + h * gLD + quarter * 32 + lane];
        if (x == i && i < sg.n) { const int at = sg.pos0 - sg.base + i; dc[at] = expf(-ea * softplus(p[gCONV + gVH * gLD + h] + dtb)); be[at] = sigm(p[gCONV + gVH * gLD + gVH + h]); }
    }
    #pragma unroll
    for (int i = 0; i < NC; ++i) {
        float c[3];
        #pragma unroll
        for (int j = 0; j < 3; ++j) c[j] = silu(cw[j].x * tp[j][i] + cw[j].y * tp[j][i + 1] + cw[j].z * tp[j][i + 2] + cw[j].w * tp[j][i + 3]);
        q[i] = c[0]; k[i] = c[1]; if (vw) vs[i][lane] = c[2];
        qf[i][x] = c[0] * c[0]; qf[NC + i][x] = c[1] * c[1];
        if (ringin && i < sg.n) { const int at = (sg.pos0 + i) % R; if (qkw) { rg[0][rgi(at)] = tp[0][3 + i]; rg[1][rgi(at)] = tp[1][3 + i]; } if (vw) rg[2][rgi(at)] = tp[2][3 + i]; }
    }
    __syncthreads();
    #pragma unroll
    for (int i = 0; i < NC; ++i) {                           // block_sum_w's trees
        float n[2];
        #pragma unroll
        for (int y = 0; y < 2; ++y) {
            const float *r = qf[y * NC + i] + lane; n[y] = (r[0] + r[64]) + (r[32] + r[96]);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) n[y] += __shfl_xor_sync(0xffffffffu, n[y], o);
        }
        nq[i][x] = q[i] * (1.0f / sqrtf(n[0] + 1e-6f)) / sqrtf((float)gLD); k[i] = k[i] * (1.0f / sqrtf(n[1] + 1e-6f));
        if (i < sg.n) { const int pos = sg.pos0 + i; kk[pos - sg.base][x] = k[i]; if (qkw && pos >= fin) L.k[pos % GLOG][kh][x] = k[i]; }
    }
    if (quarter == 0 && x < sg.n && sg.pos0 + x >= fin) L.dec[(sg.pos0 + x) % GLOG][h] = dc[sg.pos0 + x - sg.base];
    __syncthreads();
    #pragma unroll 1
    for (int m = 0; m < G; ++m) {
        const int p0 = sg.base + GG * m, i0 = p0 - sg.pos0;
        #pragma unroll
        for (int j = 0; j < GG; ++j) qf[j][x] = i0 + j >= 0 && i0 + j < sg.n ? nq[i0 + j][x] : 0.0f;
        if (x < GG) { dd[0][x] = dd[1][x] = dc[GG * m + x]; C.beta[x] = be[GG * m + x]; }
        __syncthreads();
        g16_fragments(kk + GG * m, qf, raw, dd, K, [&](int y) { return y ? (GCoef *)nullptr : &C; });
        __syncthreads();
        float2 v[2]; float dl[4], o[4];
        #pragma unroll
        for (int r = 0; r < 2; ++r) { const int i = i0 + g + 8 * r; v[r] = i < 0 ? vo[m & 1][r] : i < sg.n ? make_float2(vs[i][dw], vs[i][dw + 1]) : make_float2(0, 0); }
        g16_group(S, K, C, v, i0 + g >= 0, i0 + g + 8 >= 0, dl, o);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int i = i0 + g + 8 * r, pos = p0 + g + 8 * r; if (i < 0 || i >= sg.n) continue;
            ov[i][dw] = o[2 * r]; ov[i][dw + 1] = o[2 * r + 1]; sq[i][dw] = o[2 * r] * o[2 * r]; sq[i][dw + 1] = o[2 * r + 1] * o[2 * r + 1];
            if (pos >= fin) *(float2 *)&L.delta[pos % GLOG][h][d0] = make_float2(dl[2 * r], dl[2 * r + 1]);
        }
        if (p0 + GG <= end) {
            g16_move(S, K, C, dl);
            if (p0 + GG == fin) {
                #pragma unroll
                for (int s = 0; s < 8; ++s) { *(float2 *)(Sp + (16 * s + g) * gLD) = make_float2(S[s][0], S[s][1]); *(float2 *)(Sp + (16 * s + g + 8) * gLD) = make_float2(S[s][2], S[s][3]); }
            }
        }
        if (m + 1 < G) __syncthreads();
    }
    cl_sync();
    if (vw)
        #pragma unroll
        for (int i = 0; i < NC; ++i) {                       // k4_gdn_fin's tree, its four warps the cluster's blocks
            float a[4];
            #pragma unroll
            for (int y = 0; y < 4; ++y) a[y] = cl_ld(sq[i] + lane, y);
            float on = (a[0] + a[2]) + (a[1] + a[3]);
            #pragma unroll
            for (int y = 16; y > 0; y >>= 1) on += __shfl_xor_sync(0xffffffffu, on, y);
            if (i < sg.n) out[(size_t)(sg.col0 + i) * gOUT + h * gLD + quarter * 32 + lane] = gn * (ov[i][lane] * (1.0f / sqrtf(on / gLD + eps))) * sigm(z[i]);
        }
    cl_sync();                                               // the others have read this block's squares
}

// One new position a segment (a step): k4_g16_cl4's floats for it and nothing for the fifteen others. Every delta before it is
// known, so its sums need no walk; a group that is whole in the log already moves the state before the wait.
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(128) k4_g16_step(const float *proj, int stride, const float *convw, float *ring, int R, const float *a_log, const float *dt_bias,
        float *Sg, const float *gnorm, float *out, const GSeg *segs, int ringin) {
    __shared__ float kk[GG][gLD], sqk[2][gLD], qk[2][gLD], dc[2 * GG], W[GG], c[2][GG], sq[32], ws[GG];
    const int quarter = blockIdx.x & 3, sh = blockIdx.x >> 2, h = sh % gVH, kh = h / 2, x = threadIdx.x, lane = x & 31, w = x >> 5, g = lane >> 2, t = lane & 3, qc = quarter * 32, d0 = qc + w * 8 + 2 * t;
    const GSeg sg = segs[sh / gVH]; if (sg.n == 0) { PDL_WAIT(); return; }
    const bool two = sg.pos0 - sg.base >= GG; const int b0 = sg.base + (two ? GG : 0), T = sg.pos0 - b0;   // T: the position's place in its group
    float *const Sp = Sg + sg.slot * gSW + (size_t)h * gLD * gLD + d0; GLog &L = gdn_glog(Sg, sg.slot); float S[8][4];
    #pragma unroll
    for (int s = 0; s < 8; ++s) { const float2 a = *(const float2 *)(Sp + (16 * s + g) * gLD), b = *(const float2 *)(Sp + (16 * s + g + 8) * gLD); S[s][0] = a.x; S[s][1] = a.y; S[s][2] = b.x; S[s][3] = b.y; }
    const int chs[3] = {kh * gLD + x, gKH * gLD + kh * gLD + x, 2 * gKH * gLD + h * gLD + qc + lane}; const bool vw = x < 32, qkw = quarter == 0 && !(h & 1), own = g == 0;
    float4 cw[3]; float *rg[3]; float tp[3][3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        cw[j] = *(const float4 *)(convw + (size_t)chs[j] * 4); rg[j] = rg_at(ring, sg.slot, chs[j], R);
        #pragma unroll
        for (int i = 0; i < 3; ++i) tp[j][i] = rg[j][rgi((sg.pos0 + 3 * R - 3 + i) % R)];
    }
    const float ea = expf(a_log[h]), dtb = dt_bias[h], gn = gnorm[qc + lane];
    if (x < 2 * GG) { const int pos = sg.base + x; dc[x] = pos < sg.pos0 ? L.dec[pos % GLOG][h] : 1.0f; }
    // A whole group from keys in kk, decays and this thread's deltas (positions g, g + 8): P(15) S + sum of k w delta.
    const auto move = [&](const float *dec, const float *dl) {
        if (x < GG) { float p = 1; for (int u = x + 1; u < GG; ++u) p = u == x + 1 ? dec[u] : __fmul_rn(p, dec[u]); ws[x] = p; }
        if (x == GG) { float p = dec[0]; for (int u = 1; u < GG; ++u) p = __fmul_rn(p, dec[u]); sq[0] = p; }
        __syncthreads();
        const float w0 = ws[g], w1 = ws[g + 8], ps = sq[0]; uint32_t e0, e1; const int u = 2 * t, y = u + 8;
        trans8(e0, hf2(__fmul_rn(dl[0], w0), __fmul_rn(dl[1], w0))); trans8(e1, hf2(__fmul_rn(dl[2], w1), __fmul_rn(dl[3], w1)));
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int r = 16 * s + g;
            #pragma unroll
            for (int i = 0; i < 4; ++i) S[s][i] = __fmul_rn(S[s][i], ps);
            mma_f16(S[s], hf2(kk[u][r], kk[u + 1][r]), hf2(kk[u][r + 8], kk[u + 1][r + 8]), hf2(kk[y][r], kk[y + 1][r]), hf2(kk[y][r + 8], kk[y + 1][r + 8]), e0, e1);
        }
    };
    const auto deltas = [&](int at, float *dl) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) { const int pos = at + g + 8 * r; const float2 a = pos < sg.pos0 ? *(const float2 *)&L.delta[pos % GLOG][h][d0] : make_float2(0, 0); dl[2 * r] = a.x; dl[2 * r + 1] = a.y; }
    };
    float dl[4] = {0, 0, 0, 0};
    if (two) {
        deltas(sg.base, dl);
        #pragma unroll
        for (int j = 0; j < GG; ++j) kk[j][x] = L.k[(sg.base + j) % GLOG][kh][x];
        __syncthreads(); move(dc, dl);
        #pragma unroll
        for (int s = 0; s < 8; ++s) { *(float2 *)(Sp + (16 * s + g) * gLD) = make_float2(S[s][0], S[s][1]); *(float2 *)(Sp + (16 * s + g + 8) * gLD) = make_float2(S[s][2], S[s][3]); }
        __syncthreads();
    }
    #pragma unroll
    for (int j = 0; j < GG; ++j) kk[j][x] = j < T ? L.k[(b0 + j) % GLOG][kh][x] : 0.0f;
    float2 dj[GG];                                           // the group's deltas at this lane's two value columns
    #pragma unroll
    for (int j = 0; j < GG; ++j) dj[j] = own && j < T ? *(const float2 *)&L.delta[(b0 + j) % GLOG][h][d0] : make_float2(0, 0);
    uint32_t sb[8][2];
    #pragma unroll
    for (int s = 0; s < 8; ++s) { trans8(sb[s][0], hf2(S[s][0], S[s][1])); trans8(sb[s][1], hf2(S[s][2], S[s][3])); }
    __syncthreads();                                         // the decays, before and the keys
    const float *const dec = dc + (two ? GG : 0); float pw = 1;   // the decays of j + 1 .. T - 1; of 0 .. T - 1 for the group's start (thread GG)
    if (x <= GG) { const int from = x == GG ? 0 : x + 1; for (int u = from; u < T; ++u) pw = u == from ? dec[u] : __fmul_rn(pw, dec[u]); }
    PDL_WAIT();
    const float *p = proj + (size_t)sg.col0 * stride; float cur[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) cur[j] = p[chs[j]];
    const float z = p[gCONV + h * gLD + qc + lane], rda = p[gCONV + gVH * gLD + h], rbe = p[gCONV + gVH * gLD + gVH + h];
    float cv[3];
    #pragma unroll
    for (int j = 0; j < 3; ++j) cv[j] = silu(cw[j].x * tp[j][0] + cw[j].y * tp[j][1] + cw[j].z * tp[j][2] + cw[j].w * cur[j]);
    const float dt = expf(-ea * softplus(rda + dtb)), beta = sigm(rbe);
    if (ringin) { const int at = sg.pos0 % R; if (qkw) { rg[0][rgi(at)] = cur[0]; rg[1][rgi(at)] = cur[1]; } if (vw) rg[2][rgi(at)] = cur[2]; }
    sqk[0][x] = cv[0] * cv[0]; sqk[1][x] = cv[1] * cv[1]; if (vw) sq[lane] = cv[2];
    if (x < GG) W[x] = x >= T ? 1.0f : x == T - 1 ? dt : __fmul_rn(pw, dt);
    if (x == GG) ws[0] = T == 0 ? dt : __fmul_rn(pw, dt);
    __syncthreads();
    float n[2];
    #pragma unroll
    for (int y = 0; y < 2; ++y) {
        const float *r = sqk[y] + lane; n[y] = (r[0] + r[64]) + (r[32] + r[96]);
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) n[y] += __shfl_xor_sync(0xffffffffu, n[y], o);
    }
    const float kv = cv[1] * (1.0f / sqrtf(n[1] + 1e-6f)), v0 = sq[w * 8 + 2 * t], v1 = sq[w * 8 + 2 * t + 1], P = ws[0];
    qk[0][x] = kv; qk[1][x] = cv[0] * (1.0f / sqrtf(n[0] + 1e-6f)) / sqrtf((float)gLD); kk[T][x] = kv;
    if (qkw) L.k[sg.pos0 % GLOG][kh][x] = kv; if (quarter == 0 && x == 0) L.dec[sg.pos0 % GLOG][h] = dt;
    __syncthreads();
    if (w == 0) {                                            // k_j . k and k_j . q
        float d[4] = {0, 0, 0, 0}; const bool two8 = g < 2;
        #pragma unroll
        for (int s = 0; s < 8; ++s) { const int a = 16 * s + 2 * t, b = a + 8; mma_f16(d, hf2(kk[g][a], kk[g][a + 1]), hf2(kk[g + 8][a], kk[g + 8][a + 1]), hf2(kk[g][b], kk[g][b + 1]), hf2(kk[g + 8][b], kk[g + 8][b + 1]), two8 ? hf2(qk[g & 1][a], qk[g & 1][a + 1]) : 0u, two8 ? hf2(qk[g & 1][b], qk[g & 1][b + 1]) : 0u); }
        if (t == 0) {                                        // the results' lanes: rows g and g + 8, columns 2 t and 2 t + 1
            c[0][g] = __fmul_rn(d[0], W[g]); c[1][g] = __fmul_rn(d[1], W[g]); c[0][g + 8] = __fmul_rn(d[2], W[g + 8]); c[1][g + 8] = __fmul_rn(d[3], W[g + 8]);
        }
    }
    float a[4] = {0, 0, 0, 0};                               // rows 0: k, 8: q
    #pragma unroll
    for (int s = 0; s < 8; ++s) { const int y = 16 * s + 2 * t, b = y + 8; mma_f16(a, own ? hf2(qk[0][y], qk[0][y + 1]) : 0u, own ? hf2(qk[1][y], qk[1][y + 1]) : 0u, own ? hf2(qk[0][b], qk[0][b + 1]) : 0u, own ? hf2(qk[1][b], qk[1][b + 1]) : 0u, sb[s][0], sb[s][1]); }
    __syncthreads();
    float e0 = 0, e1 = 0, o0 = 0, o1 = 0;
    if (own) {
        float a0 = __fmul_rn(P, a[0]), a1 = __fmul_rn(P, a[1]); o0 = __fmul_rn(P, a[2]); o1 = __fmul_rn(P, a[3]);
        #pragma unroll
        for (int j = 0; j < GG - 1; ++j) if (j < T) { const float y = c[0][j], u = c[1][j]; a0 = fmaf(y, dj[j].x, a0); a1 = fmaf(y, dj[j].y, a1); o0 = fmaf(u, dj[j].x, o0); o1 = fmaf(u, dj[j].y, o1); }
        e0 = __fmul_rn(__fsub_rn(v0, a0), beta); e1 = __fmul_rn(__fsub_rn(v1, a1), beta); o0 = fmaf(c[1][T], e0, o0); o1 = fmaf(c[1][T], e1, o1);
        *(float2 *)&L.delta[sg.pos0 % GLOG][h][d0] = make_float2(e0, e1);
        sq[w * 8 + 2 * t] = o0 * o0; sq[w * 8 + 2 * t + 1] = o1 * o1; qk[0][w * 8 + 2 * t] = o0; qk[0][w * 8 + 2 * t + 1] = o1;
    }
    cl_sync();
    if (vw) {
        float y[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = cl_ld(sq + lane, i);
        float on = (y[0] + y[2]) + (y[1] + y[3]);
        #pragma unroll
        for (int i = 16; i > 0; i >>= 1) on += __shfl_xor_sync(0xffffffffu, on, i);
        out[(size_t)sg.col0 * gOUT + h * gLD + qc + lane] = gn * (qk[0][lane] * (1.0f / sqrtf(on / gLD + eps))) * sigm(z);
    }
    cl_sync();                                               // the others have read this block's squares
}

// Two to NC new positions a segment (a draft): k4_g16_cl4's floats, again without the positions that are settled. Sixteen rows
// hold eight keys and eight queries, so the state is read once for all of them; the settled deltas are added as they stand in the
// log, and only the new ones are walked. A launch that crosses into the next group does that group in a second turn.
template <int NC>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(128) k4_g16_few(const float *proj, int stride, const float *convw, float *ring, int R, const float *a_log, const float *dt_bias,
        float *Sg, const float *gnorm, float *out, const GSeg *segs, int ringin) {
    static_assert(NC <= 8, "eight keys and eight queries");
    __shared__ float kk[GG][gLD], sqk[2 * NC][gLD], qn[2][NC][gLD], dc[2 * GG], be[8], W[8][GG + 1], c[2][8][GG], vs[NC][32], ov[NC][32], sq[NC][32], ws[GG + 1];
    const int quarter = blockIdx.x & 3, sh = blockIdx.x >> 2, h = sh % gVH, kh = h / 2, x = threadIdx.x, lane = x & 31, w = x >> 5, g = lane >> 2, t = lane & 3, qc = quarter * 32, dw = w * 8 + 2 * t, d0 = qc + dw;
    const GSeg sg = segs[sh / gVH]; if (sg.n == 0) { PDL_WAIT(); return; }
    const bool two = sg.pos0 - sg.base >= GG; const int b0 = sg.base + (two ? GG : 0), T0 = sg.pos0 - b0, fin = gdn_base_after(sg), n0 = min(sg.n, GG - T0);   // n0: new positions in the first turn
    float *const Sp = Sg + sg.slot * gSW + (size_t)h * gLD * gLD + d0; GLog &L = gdn_glog(Sg, sg.slot); float S[8][4];
    #pragma unroll
    for (int s = 0; s < 8; ++s) { const float2 a = *(const float2 *)(Sp + (16 * s + g) * gLD), b = *(const float2 *)(Sp + (16 * s + g + 8) * gLD); S[s][0] = a.x; S[s][1] = a.y; S[s][2] = b.x; S[s][3] = b.y; }
    const int chs[3] = {kh * gLD + x, gKH * gLD + kh * gLD + x, 2 * gKH * gLD + h * gLD + qc + lane}; const bool vw = x < 32, qkw = quarter == 0 && !(h & 1);
    float4 cw[3]; float *rg[3]; float tp[3][3 + NC];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        cw[j] = *(const float4 *)(convw + (size_t)chs[j] * 4); rg[j] = rg_at(ring, sg.slot, chs[j], R);
        #pragma unroll
        for (int i = 0; i < 3; ++i) tp[j][i] = rg[j][rgi((sg.pos0 + 3 * R - 3 + i) % R)];
    }
    const float ea = expf(a_log[h]), dtb = dt_bias[h], gn = gnorm[qc + lane];
    if (x < 2 * GG) { const int pos = sg.base + x; dc[x] = pos < sg.pos0 ? L.dec[pos % GLOG][h] : 1.0f; }
    // A whole group from the keys in kk, its decays and this thread's deltas (positions g, g + 8).
    const auto move = [&](const float *dec, const float *dl) {
        if (x < GG) { float p = 1; for (int u = x + 1; u < GG; ++u) p = u == x + 1 ? dec[u] : __fmul_rn(p, dec[u]); ws[x] = p; }
        if (x == GG) { float p = dec[0]; for (int u = 1; u < GG; ++u) p = __fmul_rn(p, dec[u]); ws[GG] = p; }
        __syncthreads();
        const float w0 = ws[g], w1 = ws[g + 8], ps = ws[GG]; uint32_t e0, e1; const int u = 2 * t, y = u + 8;
        trans8(e0, hf2(__fmul_rn(dl[0], w0), __fmul_rn(dl[1], w0))); trans8(e1, hf2(__fmul_rn(dl[2], w1), __fmul_rn(dl[3], w1)));
        #pragma unroll
        for (int s = 0; s < 8; ++s) {
            const int r = 16 * s + g;
            #pragma unroll
            for (int i = 0; i < 4; ++i) S[s][i] = __fmul_rn(S[s][i], ps);
            mma_f16(S[s], hf2(kk[u][r], kk[u + 1][r]), hf2(kk[u][r + 8], kk[u + 1][r + 8]), hf2(kk[y][r], kk[y + 1][r]), hf2(kk[y][r + 8], kk[y + 1][r + 8]), e0, e1);
        }
    };
    const auto keep = [&] {
        #pragma unroll
        for (int s = 0; s < 8; ++s) { *(float2 *)(Sp + (16 * s + g) * gLD) = make_float2(S[s][0], S[s][1]); *(float2 *)(Sp + (16 * s + g + 8) * gLD) = make_float2(S[s][2], S[s][3]); }
    };
    float dl[4];                                             // the first turn's deltas at positions g and g + 8, for its move
    const auto deltas = [&](int at) {
        #pragma unroll
        for (int r = 0; r < 2; ++r) { const int pos = at + g + 8 * r; const float2 a = pos < sg.pos0 ? *(const float2 *)&L.delta[pos % GLOG][h][d0] : make_float2(0, 0); dl[2 * r] = a.x; dl[2 * r + 1] = a.y; }
    };
    if (two) {
        deltas(sg.base);
        #pragma unroll
        for (int j = 0; j < GG; ++j) kk[j][x] = L.k[(sg.base + j) % GLOG][kh][x];
        __syncthreads(); move(dc, dl); keep(); __syncthreads();
    }
    deltas(b0);
    #pragma unroll
    for (int j = 0; j < GG; ++j) kk[j][x] = j < T0 ? L.k[(b0 + j) % GLOG][kh][x] : 0.0f;
    float2 dj[GG];                                           // the settled deltas at this lane's two value columns
    #pragma unroll
    for (int j = 0; j < GG; ++j) dj[j] = j < T0 ? *(const float2 *)&L.delta[(b0 + j) % GLOG][h][d0] : make_float2(0, 0);
    uint32_t sb[8][2];
    const auto turned = [&] {
        #pragma unroll
        for (int s = 0; s < 8; ++s) { trans8(sb[s][0], hf2(S[s][0], S[s][1])); trans8(sb[s][1], hf2(S[s][2], S[s][3])); }
    };
    turned();
    __syncthreads();
    float *const dec = dc + (two ? GG : 0); float pw = 1;    // the decays of j + 1 .. T0 - 1; thread GG: of 0 .. T0 - 1
    if (x <= GG) { const int from = x == GG ? 0 : x + 1; for (int u = from; u < T0; ++u) pw = u == from ? dec[u] : __fmul_rn(pw, dec[u]); }
    // The decays from a key (thread GG: from the group's start) to each new position i0 .. i1 - 1 of a turn, the first at place T.
    const auto weigh = [&](const float *de, int i0, int i1, int T) {
        if (x <= GG) { const int from = x == GG ? 0 : x + 1; float p = pw; for (int i = i0; i < i1; ++i) { const int u = T + i - i0; if (u >= from) p = u == from ? de[u] : __fmul_rn(p, de[u]); W[i][x] = p; } }
    };
    PDL_WAIT();
    float z[NC], q[NC], k[NC];
    #pragma unroll
    for (int i = 0; i < NC; ++i) {
        const float *p = proj + (size_t)(sg.col0 + (i < sg.n ? i : 0)) * stride;
        #pragma unroll
        for (int j = 0; j < 3; ++j) tp[j][3 + i] = p[chs[j]];
        z[i] = p[gCONV + h * gLD + qc + lane];
        if (x == i && i < sg.n) { dec[T0 + i] = expf(-ea * softplus(p[gCONV + gVH * gLD + h] + dtb)); be[i] = sigm(p[gCONV + gVH * gLD + gVH + h]); }
    }
    #pragma unroll
    for (int i = 0; i < NC; ++i) {
        float a[3];
        #pragma unroll
        for (int j = 0; j < 3; ++j) a[j] = silu(cw[j].x * tp[j][i] + cw[j].y * tp[j][i + 1] + cw[j].z * tp[j][i + 2] + cw[j].w * tp[j][i + 3]);
        q[i] = a[0]; k[i] = a[1]; if (vw) vs[i][lane] = a[2];
        sqk[i][x] = a[0] * a[0]; sqk[NC + i][x] = a[1] * a[1];
        if (ringin && i < sg.n) { const int at = (sg.pos0 + i) % R; if (qkw) { rg[0][rgi(at)] = tp[0][3 + i]; rg[1][rgi(at)] = tp[1][3 + i]; } if (vw) rg[2][rgi(at)] = tp[2][3 + i]; }
    }
    __syncthreads();
    weigh(dec, 0, n0, T0);
    #pragma unroll
    for (int i = 0; i < NC; ++i) {                           // block_sum_w's trees
        float n[2];
        #pragma unroll
        for (int y = 0; y < 2; ++y) {
            const float *r = sqk[y * NC + i] + lane; n[y] = (r[0] + r[64]) + (r[32] + r[96]);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) n[y] += __shfl_xor_sync(0xffffffffu, n[y], o);
        }
        qn[1][i][x] = q[i] * (1.0f / sqrtf(n[0] + 1e-6f)) / sqrtf((float)gLD); qn[0][i][x] = k[i] = k[i] * (1.0f / sqrtf(n[1] + 1e-6f));
        if (i < n0) kk[T0 + i][x] = k[i];
        if (i < sg.n && qkw && sg.pos0 + i >= fin) L.k[(sg.pos0 + i) % GLOG][kh][x] = k[i];
    }
    if (quarter == 0 && x < sg.n && sg.pos0 + x >= fin) L.dec[(sg.pos0 + x) % GLOG][h] = dec[T0 + x];
    __syncthreads();
    const bool row = g < NC; const int gr = row ? g : 0;
    for (int i0 = 0, i1 = n0, T = T0;; ) {
        if (w < 2) {                                         // k_j . k_i (warp 0) and k_j . q_i (warp 1), times the decays between them
            float d[4] = {0, 0, 0, 0};
            #pragma unroll
            for (int s = 0; s < 8; ++s) { const int a = 16 * s + 2 * t, b = a + 8; const float *f = qn[w][gr]; mma_f16(d, hf2(kk[g][a], kk[g][a + 1]), hf2(kk[g + 8][a], kk[g + 8][a + 1]), hf2(kk[g][b], kk[g][b + 1]), hf2(kk[g + 8][b], kk[g + 8][b + 1]), row ? hf2(f[a], f[a + 1]) : 0u, row ? hf2(f[b], f[b + 1]) : 0u); }
            #pragma unroll
            for (int r = 0; r < 2; ++r) { const int i = 2 * t + r; if (i >= i0 && i < i1) { c[w][i][g] = __fmul_rn(d[r], W[i][g]); c[w][i][g + 8] = __fmul_rn(d[2 + r], W[i][g + 8]); } }
        }
        float a[4] = {0, 0, 0, 0};                           // rows g: the keys, g + 8: the queries
        #pragma unroll
        for (int s = 0; s < 8; ++s) { const int y = 16 * s + 2 * t, b = y + 8; const float *f = qn[0][gr], *u = qn[1][gr]; mma_f16(a, row ? hf2(f[y], f[y + 1]) : 0u, row ? hf2(u[y], u[y + 1]) : 0u, row ? hf2(f[b], f[b + 1]) : 0u, row ? hf2(u[b], u[b + 1]) : 0u, sb[s][0], sb[s][1]); }
        __syncthreads();
        const bool own = g >= i0 && g < i1; float e0 = 0, e1 = 0;
        if (own) {
            const float P = W[g][GG];
            #pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = __fmul_rn(P, a[i]);
            #pragma unroll
            for (int j = 0; j < GG - 1; ++j) if (j < T) { const float y = c[0][g][j], u = c[1][g][j]; a[0] = fmaf(y, dj[j].x, a[0]); a[1] = fmaf(y, dj[j].y, a[1]); a[2] = fmaf(u, dj[j].x, a[2]); a[3] = fmaf(u, dj[j].y, a[3]); }
        }
        #pragma unroll
        for (int n = 0; n < NC; ++n) if (n >= i0 && n < i1) {   // the new ones, each after the one before it
            const int u = T + n - i0;
            if (g == n) { const float b = be[n]; e0 = __fmul_rn(__fsub_rn(vs[n][dw], a[0]), b); e1 = __fmul_rn(__fsub_rn(vs[n][dw + 1], a[1]), b); if (sg.pos0 + n >= fin) *(float2 *)&L.delta[(sg.pos0 + n) % GLOG][h][d0] = make_float2(e0, e1); }
            const float y = __shfl_sync(0xffffffffu, e0, n * 4 + t), v = __shfl_sync(0xffffffffu, e1, n * 4 + t);
            if (u == g) { dl[0] = y; dl[1] = v; } if (u == g + 8) { dl[2] = y; dl[3] = v; }
            if (own && g > n) { const float f = c[0][g][u]; a[0] = fmaf(f, y, a[0]); a[1] = fmaf(f, v, a[1]); }
            if (own && g >= n) { const float f = c[1][g][u]; a[2] = fmaf(f, y, a[2]); a[3] = fmaf(f, v, a[3]); }
        }
        if (own) { ov[g][dw] = a[2]; ov[g][dw + 1] = a[3]; sq[g][dw] = a[2] * a[2]; sq[g][dw + 1] = a[3] * a[3]; }
        if (T + i1 - i0 < GG || i0 || (i1 == sg.n && b0 + GG != fin)) break;   // the group is not whole yet, was the second, or is for the next launch
        __syncthreads();
        move(dec, dl); if (b0 + GG == fin) keep();
        if (i1 == sg.n) break;
        __syncthreads();                                     // the others have read the keys
        turned(); i0 = i1; i1 = sg.n; T = 0; pw = 1; weigh(dec + GG, i0, i1, 0);
        #pragma unroll
        for (int j = 0; j < GG; ++j) kk[j][x] = 0.0f;
        #pragma unroll
        for (int i = 0; i < NC; ++i) if (i >= i0 && i < i1) kk[i - i0][x] = k[i];
        __syncthreads();
    }
    cl_sync();
    if (vw)
        #pragma unroll
        for (int i = 0; i < NC; ++i) {                       // k4_gdn_fin's tree, its four warps the cluster's blocks
            float a[4];
            #pragma unroll
            for (int y = 0; y < 4; ++y) a[y] = cl_ld(sq[i] + lane, y);
            float on = (a[0] + a[2]) + (a[1] + a[3]);
            #pragma unroll
            for (int y = 16; y > 0; y >>= 1) on += __shfl_xor_sync(0xffffffffu, on, y);
            if (i < sg.n) out[(size_t)(sg.col0 + i) * gOUT + h * gLD + qc + lane] = gn * (ov[i][lane] * (1.0f / sqrtf(on / gLD + eps))) * sigm(z[i]);
        }
    cl_sync();                                               // the others have read this block's squares
}

// A wide launch's DeltaNet in two kernels: the convolutions, the norms and the gate in the packets' kernel and in the walk, from the
// in product's own output. What went to memory and back between five kernels (q, k, v, the outputs) no longer does. Same floats.
// A position's raw input of one channel: this launch's columns, or the ring for the three positions before them.
__device__ __forceinline__ float g16_raw(const float *proj, int stride, const float *ring, int R, const GSeg &sg, int pos, int ch) {
    if (pos >= sg.pos0) return pos < sg.pos0 + sg.n ? proj[(size_t)(sg.col0 + pos - sg.pos0) * stride + ch] : 0.0f;
    return pos >= sg.pos0 - 3 ? rg_at(ring, sg.slot, ch, R)[rgi((pos + 3 * R) % R)] : 0.0f;
}
// tail: the keys of the positions past the state, by segment, position % 32 and key head; the walk puts them in the log.
__global__ void __launch_bounds__(128) k4_g16_prepc(const float *proj, int stride, const float *convw, const float *ring, int R, const float *a_log, const float *dt_bias, float *Sg,
        const GSeg *segs, const int2 *gi, GPack *gp, GCoef *gc, float *tail) { PDL_WAIT();
    __shared__ GWork W; __shared__ __align__(16) GPack P; __shared__ __align__(16) GCoef C[2]; __shared__ float nv[2 * GG];
    const int gx = blockIdx.x / gKH, kh = blockIdx.x % gKH, x = threadIdx.x, lane = x & 31; if (gi[gx].x < 0) return;
    const GSeg sg = segs[gi[gx].x]; const int p0 = sg.base + GG * gi[gx].y, fin = gdn_base_after(sg), end = sg.pos0 + sg.n; const GLog &L = gdn_glog(Sg, sg.slot);
    const int cq = kh * gLD + x, ck = gKH * gLD + kh * gLD + x; const float4 wq = *(const float4 *)(convw + (size_t)cq * 4), wk = *(const float4 *)(convw + (size_t)ck * 4);
    float q[GG], k[GG];
    {
        float a[3], b[3];
        #pragma unroll
        for (int i = 0; i < 3; ++i) { a[i] = g16_raw(proj, stride, ring, R, sg, p0 - 3 + i, cq); b[i] = g16_raw(proj, stride, ring, R, sg, p0 - 3 + i, ck); }
        #pragma unroll
        for (int j = 0; j < GG; ++j) {
            const float c = g16_raw(proj, stride, ring, R, sg, p0 + j, cq), d = g16_raw(proj, stride, ring, R, sg, p0 + j, ck);
            q[j] = silu(wq.x * a[0] + wq.y * a[1] + wq.z * a[2] + wq.w * c); k[j] = silu(wk.x * b[0] + wk.y * b[1] + wk.z * b[2] + wk.w * d);
            a[0] = a[1]; a[1] = a[2]; a[2] = c; b[0] = b[1]; b[1] = b[2]; b[2] = d;
            W.qf[j][x] = q[j] * q[j]; W.kf[j][x] = k[j] * k[j];
        }
    }
    if (x < 2 * GG) {
        const int v = x / GG, j = x % GG, pos = p0 + j, h = 2 * kh + v; float d = 1, be = 0;
        if (pos < sg.pos0) d = L.dec[pos % GLOG][h];
        else if (pos < end) { const float *p = proj + (size_t)(sg.col0 + pos - sg.pos0) * stride; d = expf(-expf(a_log[h]) * softplus(p[gCONV + gVH * gLD + h] + dt_bias[h])); be = sigm(p[gCONV + gVH * gLD + gVH + h]); }
        W.dd[v][j] = d; C[v].beta[j] = be; C[v].pad[j] = d;
    }
    __syncthreads();
    {                                                        // block_sum_w's trees, for 32 sums: eight a warp, halved with every exchange
        static_assert(2 * GG == 32, "eight sums a warp");
        const int w = x >> 5, b4 = lane >> 4 & 1, b3 = lane >> 3 & 1, b2 = lane >> 2 & 1; float v[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) { const int s = 8 * w + i; const float *r = (s < GG ? W.qf[s] : W.kf[s - GG]) + lane; v[i] = (r[0] + r[64]) + (r[32] + r[96]); }
        #pragma unroll
        for (int i = 0; i < 4; ++i) { const float a = b4 ? v[i + 4] : v[i], z = b4 ? v[i] : v[i + 4]; v[i] = a + __shfl_xor_sync(0xffffffffu, z, 16); }
        #pragma unroll
        for (int i = 0; i < 2; ++i) { const float a = b3 ? v[i + 2] : v[i], z = b3 ? v[i] : v[i + 2]; v[i] = a + __shfl_xor_sync(0xffffffffu, z, 8); }
        { const float a = b2 ? v[1] : v[0], z = b2 ? v[0] : v[1]; v[0] = a + __shfl_xor_sync(0xffffffffu, z, 4); }
        v[0] += __shfl_xor_sync(0xffffffffu, v[0], 2); v[0] += __shfl_xor_sync(0xffffffffu, v[0], 1);
        if ((lane & 3) == 0) nv[8 * w + 4 * b4 + 2 * b3 + b2] = 1.0f / sqrtf(v[0] + 1e-6f);
    }
    __syncthreads();
    #pragma unroll
    for (int j = 0; j < GG; ++j) {
        q[j] = q[j] * nv[j] / sqrtf((float)gLD); k[j] = k[j] * nv[GG + j];
        const int pos = p0 + j; if (pos < sg.pos0) { q[j] = 0; k[j] = L.k[pos % GLOG][kh][x]; } else if (pos >= end) q[j] = k[j] = 0;
        else if (pos >= fin) tail[(((size_t)gi[gx].x * GLOG + pos % GLOG) * gKH + kh) * gLD + x] = k[j];
    }
    #pragma unroll
    for (int j = 0; j < GG; ++j) { W.qf[j][x] = q[j]; W.kf[j][x] = k[j]; }
    __syncthreads();
    g16_fragments(W.kf, W.qf, W.raw, W.dd, P, [&](int v) { return &C[v]; });
    __syncthreads();
    uint4 *a = (uint4 *)&gp[(size_t)gx * gKH + kh]; const uint4 *s = (const uint4 *)&P; for (int i = x; i < (int)(sizeof P / 16); i += 128) a[i] = s[i];
    a = (uint4 *)&gc[(size_t)gx * gVH + 2 * kh]; s = (const uint4 *)C; for (int i = x; i < (int)(sizeof C / 16); i += 128) a[i] = s[i];
}
// The walk of k4_g16_state with v's convolution before it and the output's norm and gate after: a cluster of four blocks a value head.
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(128) k4_g16_walkc(const float *proj, int stride, const float *convw, const float *ring, int R, float *Sg, const float *gnorm, float *out,
        const GSeg *segs, const GPack *gp, const GCoef *gc, const float *tail) {
    struct Stage { GPack k; GCoef c; };
    __shared__ __align__(16) Stage sm[2]; __shared__ float vr[2][GG + 3][32], sq[2][GG][32], ov[GG][32];      // vr: raw inputs from three positions before the group
    const int bx = blockIdx.x % (gVH * 4), h = bx / 4, kh = h / 2, x = threadIdx.x, lane = x & 31, w = x >> 5, g = lane >> 2, t = lane & 3, qc = (bx % 4) * 32, dw = w * 8 + 2 * t, d0 = qc + dw;
    const int si = blockIdx.x / (gVH * 4); const GSeg sg = segs[si]; const int G = gdn_groups(sg), fin = gdn_base_after(sg), end = sg.pos0 + sg.n; if (sg.n == 0) { PDL_WAIT(); return; }
    float *const Sp = Sg + sg.slot * gSW + (size_t)h * gLD * gLD + d0; GLog &L = gdn_glog(Sg, sg.slot); const int ch = 2 * gKH * gLD + h * gLD + d0;
    float S[8][4];
    #pragma unroll
    for (int s = 0; s < 8; ++s) { const float2 a = *(const float2 *)(Sp + (16 * s + g) * gLD), b = *(const float2 *)(Sp + (16 * s + g + 8) * gLD); S[s][0] = a.x; S[s][1] = a.y; S[s][2] = b.x; S[s][3] = b.y; }
    const float4 w0 = *(const float4 *)(convw + (size_t)ch * 4), w1 = *(const float4 *)(convw + (size_t)(ch + 1) * 4); const float gn = gnorm[qc + lane];
    PDL_WAIT();
    constexpr int N4 = sizeof(Stage) / 16, NT = (N4 + 127) / 128; uint4 nx[NT]; float2 rn[2], old[2], rl = make_float2(0, 0); float zn[4];
    const auto raw2 = [&](int pos) {
        if (pos >= sg.pos0) return pos < end ? *(const float2 *)(proj + (size_t)(sg.col0 + pos - sg.pos0) * stride + ch) : make_float2(0, 0);
        return make_float2(g16_raw(proj, stride, ring, R, sg, pos, ch), g16_raw(proj, stride, ring, R, sg, pos, ch + 1));
    };
    const auto ask = [&](int m) {
        const uint4 *a = (const uint4 *)&gp[(size_t)(sg.g0 + m) * gKH + kh], *b = (const uint4 *)&gc[(size_t)(sg.g0 + m) * gVH + h];
        #pragma unroll
        for (int i = 0; i < NT; ++i) { const int y = x + 128 * i, k = (int)(sizeof(GPack) / 16); if (y < N4) nx[i] = y < k ? a[y] : b[y - k]; }
        #pragma unroll
        for (int r = 0; r < 2; ++r) { const int pos = sg.base + GG * m + g + 8 * r; rn[r] = raw2(pos); old[r] = pos < sg.pos0 ? *(const float2 *)&L.delta[pos % GLOG][h][d0] : make_float2(0, 0); }
        #pragma unroll
        for (int i = 0; i < 4; ++i) { const int c = sg.base + GG * m + 4 * w + i - sg.pos0; zn[i] = c >= 0 && c < sg.n ? proj[(size_t)(sg.col0 + c) * stride + gCONV + h * gLD + qc + lane] : 0.0f; }
    };
    const auto land = [&](int m) {                           // rl: the group before's raw inputs at positions 8 .. 15
        uint4 *const o = (uint4 *)&sm[m & 1];
        #pragma unroll
        for (int i = 0; i < NT; ++i) if (x + 128 * i < N4) o[x + 128 * i] = nx[i];
        if (g >= 5) *(float2 *)&vr[m & 1][g - 5][dw] = rl;
        *(float2 *)&vr[m & 1][3 + g][dw] = rn[0]; *(float2 *)&vr[m & 1][11 + g][dw] = rn[1]; rl = rn[1];
        __syncthreads();
    };
    if (g >= 5) rl = raw2(sg.base + g - 8);
    ask(0); land(0);
    #pragma unroll 1
    for (int m = 0; m < G; ++m) {
        const int p0 = sg.base + GG * m; const Stage &M = sm[m & 1]; float2 v[2]; float z[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) z[i] = zn[i];
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int j = g + 8 * r; const float (*const y)[32] = vr[m & 1] + j;
            v[r] = p0 + j < sg.pos0 ? old[r] : make_float2(silu(w0.x * y[0][dw] + w0.y * y[1][dw] + w0.z * y[2][dw] + w0.w * y[3][dw]), silu(w1.x * y[0][dw + 1] + w1.y * y[1][dw + 1] + w1.z * y[2][dw + 1] + w1.w * y[3][dw + 1]));
        }
        if (m + 1 < G) ask(m + 1);
        float dl[4], o[4]; g16_group(S, M.k, M.c, v, p0 + g >= sg.pos0, p0 + g + 8 >= sg.pos0, dl, o);
        #pragma unroll
        for (int r = 0; r < 2; ++r) {
            const int pos = p0 + g + 8 * r, j = g + 8 * r; ov[j][dw] = o[2 * r]; ov[j][dw + 1] = o[2 * r + 1]; sq[m & 1][j][dw] = o[2 * r] * o[2 * r]; sq[m & 1][j][dw + 1] = o[2 * r + 1] * o[2 * r + 1];
            if (pos >= fin && pos >= sg.pos0 && pos < end) *(float2 *)&L.delta[pos % GLOG][h][d0] = make_float2(dl[2 * r], dl[2 * r + 1]);
        }
        if (p0 + GG <= end) {
            g16_move(S, M.k, M.c, dl);
            if (p0 + GG == fin) {
                #pragma unroll
                for (int s = 0; s < 8; ++s) { *(float2 *)(Sp + (16 * s + g) * gLD) = make_float2(S[s][0], S[s][1]); *(float2 *)(Sp + (16 * s + g + 8) * gLD) = make_float2(S[s][2], S[s][3]); }
            }
        }
        cl_sync();
        #pragma unroll
        for (int i = 0; i < 4; ++i) {                        // k4_gdn_fin's tree, its four warps the cluster's blocks; a warp takes four positions
            const int j = 4 * w + i, c = p0 + j - sg.pos0; float a[4];
            #pragma unroll
            for (int y = 0; y < 4; ++y) a[y] = cl_ld(&sq[m & 1][j][lane], y);
            float on = (a[0] + a[2]) + (a[1] + a[3]);
            #pragma unroll
            for (int y = 16; y > 0; y >>= 1) on += __shfl_xor_sync(0xffffffffu, on, y);
            if (c >= 0 && c < sg.n) out[(size_t)(sg.col0 + c) * gOUT + h * gLD + qc + lane] = gn * (ov[j][lane] * (1.0f / sqrtf(on / gLD + eps))) * sigm(z[i]);
        }
        if (m + 1 < G) { __syncthreads(); land(m + 1); }   // ov is read before it is written again
    }
    cl_sync();                                               // the others have read this block's squares
    if (bx % 4 == 0)
        for (int pos = max(fin, sg.pos0); pos < end; ++pos) {
            if (x == 0) L.dec[pos % GLOG][h] = gc[(size_t)(sg.g0 + (pos - sg.base) / GG) * gVH + h].pad[pos % GG];
            if (!(h & 1)) L.k[pos % GLOG][kh][x] = tail[(((size_t)si * GLOG + pos % GLOG) * gKH + kh) * gLD + x];
        }
}

// k4_gdn_ring for a wide launch: only the columns that write: as many of a segment's last as the ring holds, since its sequence may go on from before the end (chunk_hold).
__global__ void k4_g16_ring(const float *proj, int stride, float *ring, const Seg *segs, int R) { PDL_WAIT();
    const int c = (blockIdx.x % gCV) * Q4_CVT + threadIdx.x; const Seg sg = segs[blockIdx.x / gCV]; float *const rg = rg_at(ring, sg.slot, c, R);
    for (int i = max(0, sg.n - R); i < sg.n; ++i) rg[rgi((sg.pos0 + i) % R)] = proj[(size_t)(sg.col0 + i) * stride + c];   // a block a part of the channels: one for each column too, most of them empty, took 35 us at 32 sequences
}
// v's convolution alone (k4_g16_prepc does q's and k's): k4_gdn_conv's chunk form for its upper half. A block goes through CVW columns
// in a row, so that a column is read once and not four times: where the column before is the position before, its inputs move up one.
constexpr int CVW = 8;
__global__ void k4_g16_convv(const float *proj, int stride, const float *convw, const float *ring, float *qkv, const Col *cc, int R, int B) { PDL_WAIT();
    const int b0 = blockIdx.x / (gVH / 2) * CVW, c = 2 * gKH * gLD + (blockIdx.x % (gVH / 2)) * 256 + threadIdx.x;
    const float4 w = *(const float4 *)(convw + (size_t)c * 4); float x3 = 0, x2 = 0, x1 = 0, x0 = 0;
    #pragma unroll 1
    for (int b = b0; b < min(b0 + CVW, B); ++b) {
        const Col c0 = cc[b]; if (c0.slot < 0) continue;
        const float *p = proj + (size_t)b * stride + c;
        if (b > b0 && c0.back >= 1) { x3 = x2; x2 = x1; x1 = x0; }
        else {
            const float *rg = rg_at(ring, c0.slot, c, R); const int pos = c0.pos;
            x3 = c0.back >= 3 ? p[-3 * stride] : rg[rgi((pos + 3 * R - 3) % R)]; x2 = c0.back >= 2 ? p[-2 * stride] : rg[rgi((pos + 3 * R - 2) % R)]; x1 = c0.back >= 1 ? p[-stride] : rg[rgi((pos + 3 * R - 1) % R)];
        }
        x0 = *p;
        qkv[(size_t)b * gCONV + c] = silu(w.x * x3 + w.y * x2 + w.z * x1 + w.w * x0);
    }
}
