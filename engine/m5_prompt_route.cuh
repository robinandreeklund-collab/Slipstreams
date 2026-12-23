// A wide piece's experts outside the products: every position's choice, the positions in the experts' order, the tasks of the
// products, and the weighted sum of what comes back. Also the rounding of keys and values. Needs m5_prompt_rest.cuh.

// pick_core's choice and weights, operation for operation, with a warp a position in place of a block: a lane has 16 keys and
// finds its best of those left again only when that one was taken. ix, wt: in the order of the experts' index.
static_assert(mE == 512 && mEK <= 32, "sixteen keys a lane");
__global__ void k_pickw(const float *lg, const float *bias, int *ix, float *wt, int P) {
    const int p = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (p >= P) return; lg += (size_t)p * mE; float key[16]; uint32_t left = 0xFFFFu;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float4 v = ((const float4 *)lg)[i * 32 + lane], b = bias ? ((const float4 *)bias)[i * 32 + lane] : make_float4(0, 0, 0, 0);
        key[4 * i] = sigm(v.x); key[4 * i + 1] = sigm(v.y); key[4 * i + 2] = sigm(v.z); key[4 * i + 3] = sigm(v.w);
        if (bias) { key[4 * i] += b.x; key[4 * i + 1] += b.y; key[4 * i + 2] += b.z; key[4 * i + 3] += b.w; }
    }
    const auto index = [&](int i) { return (i >> 2) * 128 + lane * 4 + (i & 3); };
    float best = 0; int at = mE; const auto find = [&] {
        at = mE; best = 0;
        #pragma unroll
        for (int i = 0; i < 16; ++i) if ((left >> i & 1) && (at == mE || key[i] > best)) { best = key[i]; at = index(i); }   // rising index: of equal keys the first stays
    };
    find(); int mine = mE;                                   // lane r keeps the r-th choice
    #pragma unroll 1
    for (int r = 0; r < mEK; ++r) {
        float k = best; int i = at;
        #pragma unroll
        for (int o = 16; o; o >>= 1) {
            const float k2 = __shfl_xor_sync(0xffffffffu, k, o); const int i2 = __shfl_xor_sync(0xffffffffu, i, o);
            if (i2 < mE && (i >= mE || k2 > k || (k2 == k && i2 < i))) { k = k2; i = i2; }
        }
        if (lane == r) mine = i;
        if (i == at && at < mE) { left &= ~(1u << ((at >> 7) * 4 + (at & 3))); find(); }
    }
    const float s = lane < mEK ? sigm(lg[mine]) : 0.0f; double sum = 0; int before = 0;
    #pragma unroll
    for (int r = 0; r < mEK; ++r) { sum += (double)__shfl_sync(0xffffffffu, s, r); before += __shfl_sync(0xffffffffu, mine, r) < mine; }
    if (lane < mEK) { float w = s / (float)sum; w = w * (float)M5_ESCALE; ix[(size_t)p * mEK + before] = mine; wt[(size_t)p * mEK + before] = w; }
}
// THE ORDER OF THE ROWS: the experts one after another, in each the positions that chose it, rising. A warp has 32 positions
// and marks them in a word an expert; a position's rank among them is the marks below its own, so nothing depends on timing.
// count [experts][groups of 32]: k_mark writes how many of a group chose an expert, k_spread makes it where the group begins
// inside the expert, with each expert's total; k_tasks finds where each expert begins, and k_seat writes the rows.
constexpr int RGP = 32;
inline int groups_of(int P) { return (P + RGP - 1) / RGP; }
__global__ void k_mark(const int *ix, int *count, int G, int P) {
    __shared__ uint32_t mark[4][mE]; const int wi = threadIdx.x >> 5, lane = threadIdx.x & 31, g = blockIdx.x * 4 + wi, p = g * RGP + lane;
    for (int e = lane; e < mE; e += 32) mark[wi][e] = 0;
    __syncthreads();
    if (p < P) for (int k = 0; k < mEK; ++k) atomicOr(&mark[wi][ix[(size_t)p * mEK + k]], 1u << lane);
    __syncthreads();
    if (g < G) for (int e = lane; e < mE; e += 32) count[(size_t)e * G + g] = __popc(mark[wi][e]);
}
__global__ void k_spread(int *count, int *total, int G) {    // a warp an expert
    const int e = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (e >= mE) return; count += (size_t)e * G; int sum = 0;
    for (int a = 0; a < G; a += 32) {
        const int c = a + lane < G ? count[a + lane] : 0; int s = c;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { const int u = __shfl_up_sync(0xffffffffu, s, o); if (lane >= o) s += u; }
        if (a + lane < G) count[a + lane] = sum + s - c;
        sum += __shfl_sync(0xffffffffu, s, 31);
    }
    if (lane == 0) total[e] = sum;
}
// The products' tasks: an expert's rows in lots of bR, for both of its matrices (w1, s1, w2, s2: a table of addresses an
// expert). most = tasks_most(P) of them are written, the ones past the last with no rows, which k_prod leaves at once.
struct ExpertAt { const uint8_t *w1, *s1, *w2, *s2; };
inline int tasks_most(int P) { return P * mEK / bR + mE; }
template<bool Slice> __device__ __forceinline__ void expert_tasks(const int *total, int *start, const ExpertAt *at,
                                                                   PTask *in, PTask *out, int most, int lo, int hi) {
    __shared__ int sn[mE], st[mE];
    const int e = threadIdx.x, n = total[e], active = (!Slice || (e >= lo && e < hi)) ? n : 0;
    // Row offsets still include *every* expert. Only the task offsets are
    // per subpass, so k_seat and the final ordered gather remain unchanged.
    sn[e] = n; st[e] = (active + bR - 1) / bR; __syncthreads();
    for (int o = 1; o < mE; o <<= 1) { const int a = e >= o ? sn[e - o] : 0, b = e >= o ? st[e - o] : 0; __syncthreads(); sn[e] += a; st[e] += b; __syncthreads(); }
    if constexpr (Slice) if (st[mE - 1] != most) asm volatile("trap;");
    const int first = sn[e] - n, t0 = st[e] - (active + bR - 1) / bR; start[e] = first; const ExpertAt x = at[e];
    for (int a = 0; a < active; a += bR) { const int t = t0 + a / bR; PTask q; q.a0 = first + a; q.n = min(bR, active - a); q.w = x.w1; q.sc = x.s1; in[t] = q; q.w = x.w2; q.sc = x.s2; out[t] = q; }
    for (int t = st[mE - 1] + e; t < most; t += mE) { PTask q; q.w = q.sc = nullptr; q.a0 = q.n = 0; in[t] = q; out[t] = q; }
}
__global__ void k_tasks(const int *total, int *start, const ExpertAt *at, PTask *in, PTask *out, int most) {
    expert_tasks<false>(total, start, at, in, out, most, 0, mE);
}
__global__ void k_tasks_range(const int *total, int *start, const ExpertAt *at, PTask *in, PTask *out, int tasks, int lo, int hi) {
    expert_tasks<true>(total, start, at, in, out, tasks, lo, hi);
}
// A hidden page only changes the product task's local row coordinate.
// W1's original positions and W2's global yx are offset by the page base.
__global__ void k_rebase_tasks(PTask *in, PTask *out, int tasks, int base) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= tasks) return;
    in[t].a0 -= base;
    if (out) out[t].a0 -= base;
}
__global__ void k_seat(const int *ix, const int *count, const int *start, int *pos, int *seat, int G, int P) {
    __shared__ uint32_t mark[4][mE]; const int wi = threadIdx.x >> 5, lane = threadIdx.x & 31, g = blockIdx.x * 4 + wi, p = g * RGP + lane;
    for (int e = lane; e < mE; e += 32) mark[wi][e] = 0;
    __syncthreads();
    if (p < P) for (int k = 0; k < mEK; ++k) atomicOr(&mark[wi][ix[(size_t)p * mEK + k]], 1u << lane);
    __syncthreads();
    if (p < P) for (int k = 0; k < mEK; ++k) { const int e = ix[(size_t)p * mEK + k], r = start[e] + count[(size_t)e * G + g] + __popc(mark[wi][e] & ((1u << lane) - 1)); pos[r] = p; seat[(size_t)p * mEK + k] = r; }
}
// A position's experts' results y [rows][mEL], weighted and added in the order of their index as k_exp2 does, then k_rms
// with its input rounded first, to BF16. A warp a position.
static_assert(mEL % 128 == 0, "four values a lane at a time");
__global__ void k_gather(const float *y, const int *seat, const float *wt, const float *norm, uint16_t *out, int P) {
    const int p = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (p >= P) return; float4 a[mEL / 128];
    #pragma unroll
    for (int i = 0; i < mEL / 128; ++i) a[i] = make_float4(0, 0, 0, 0);
    #pragma unroll 1
    for (int k = 0; k < mEK; ++k) {
        const float4 *r = (const float4 *)(y + (size_t)seat[(size_t)p * mEK + k] * mEL) + lane; const float w = wt[(size_t)p * mEK + k];
        #pragma unroll
        for (int i = 0; i < mEL / 128; ++i) { const float4 v = r[i * 32]; a[i].x += v.x * w; a[i].y += v.y * w; a[i].z += v.z * w; a[i].w += v.w * w; }
    }
    float s = 0;
    #pragma unroll
    for (int i = 0; i < mEL / 128; ++i) { a[i].x = bf16r(a[i].x, 1); a[i].y = bf16r(a[i].y, 1); a[i].z = bf16r(a[i].z, 1); a[i].w = bf16r(a[i].w, 1); s += a[i].x * a[i].x + a[i].y * a[i].y + a[i].z * a[i].z + a[i].w * a[i].w; }
    const float r = 1.0f / sqrtf(__shfl_sync(0xffffffffu, warp_sum(s), 0) / mEL + eps);
    #pragma unroll
    for (int i = 0; i < mEL / 128; ++i) {
        const float4 w = ((const float4 *)norm)[i * 32 + lane];
        ((uint2 *)(out + (size_t)p * mEL))[i * 32 + lane] = make_uint2(fbits(bf16r(a[i].x * r * w.x, 1)) >> 16 | fbits(bf16r(a[i].y * r * w.y, 1)), fbits(bf16r(a[i].z * r * w.z, 1)) >> 16 | fbits(bf16r(a[i].w * r * w.w, 1)));
    }
}
// k_pow2fp8 with the values as BF16, which holds a code times its power of two exactly: groups of 128, a warp each.
__global__ void k_kvw(const float *x, uint16_t *y, size_t groups) {
    const size_t g = (size_t)blockIdx.x * 8 + (threadIdx.x >> 5); const int lane = threadIdx.x & 31; if (g >= groups) return;
    const float4 v = ((const float4 *)(x + g * 128))[lane]; float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    #pragma unroll
    for (int o = 16; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    float s = a / 448.0f; int e; const float m = frexpf(s, &e); if (m != 0.5f) s = ldexpf(1.0f, e); if (!(a > 0)) s = 0; const float inv = s > 0 ? 1.0f / s : 0.0f;
    ((uint2 *)(y + g * 128))[lane] = make_uint2(fbits(e4m3_rne(v.x * inv) * s) >> 16 | (fbits(e4m3_rne(v.y * inv) * s) & 0xFFFF0000u), fbits(e4m3_rne(v.z * inv) * s) >> 16 | (fbits(e4m3_rne(v.w * inv) * s) & 0xFFFF0000u));
}
