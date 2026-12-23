// Sparse attention for a wide piece of a prompt: many positions a launch, for the same formulas as k_ilog, k_ascore, k_asoft
// and k_amix. Three kernels: every position's score of every earlier one (k_iscore), the aTOPK best of them (k_iselect), and
// the attention over those (k_attn). Needs bf_step, bitsf, fbits and bf16r. Queries, keys and values are BF16, which holds
// each of them exactly: a query is rounded to BF16 where it is made, a key or value is an E4M3 code times a power of two.
//
// An m16n8k16 product gives lane l the rows g and g + 8 (g = l / 4) and, with j = l % 4, the columns 2j and 2j + 1 of the
// result; of the left side it holds the pairs j and j + 4 of its two rows, of the right side the same pairs of column g. A
// sum does not mind which pair of dimensions is called which, so lane j takes an unbroken quarter of a key: whole lines.
constexpr int AP = 16, AKEYS = 1024, ACH = 512;              // positions and keys a block of k_iscore; keys k_attn takes at a time
static_assert(iH == 4 && iD == 128 && aHD == 256 && aQH == 16 && aTOPK % 16 == 0, "the shapes the products below are laid out for");

// out[p][s] = sum over h of relu(q[p][h] . key[s]) * w[p][h], for the positions pos0 + p and the earlier ones s, themselves included.
// Two E4M3 codes (the low 16 bits of w, the lower dimension in the low byte) times s, as two BF16 in a word: exact, as a
// code times a power of two has four significant bits.
__device__ __forceinline__ uint32_t two8(uint32_t w, float s) {
    const auto one = [&](uint32_t b) { const uint32_t e = b >> 3 & 15, m = b & 7;
        const float a = e ? __uint_as_float((e + 120) << 23 | m << 20) : (float)m * 0.001953125f; return fbits((b & 0x80 ? -a : a) * s) >> 16; };
    return one(w & 255) | one(w >> 8 & 255) << 16;
}
// The indexer's keys 0 .. N - 1 as E4M3 codes and a power of two a key, from the engine's rounded floats: a warp a key. A
// key's values are codes times its power of two, so the codes are exact and code times scale gives the same float back.
template<class KStore> __global__ void k_ik8(KStore IK, uint8_t *codes, float *scales, int N) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (r >= N) return;
    const float4 v = kv4(IK, (size_t)r * iD + lane * 4); float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int o = 16; o; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    float s = amax / 448.0f; int ex; const float mt = frexpf(s, &ex); if (mt != 0.5f) s = ldexpf(1.0f, ex); if (!(amax > 0)) s = 0;
    const float inv = s > 0 ? 1.0f / s : 0.0f;
    const auto code = [&](float x) { const float f = x * inv; const uint32_t b = fbits(f), sg = b >> 24 & 0x80, a = b & 0x7fffffffu; if (!a) return sg;
        const int e = (int)(a >> 23) - 127; return e >= -6 ? sg | (uint32_t)(e + 7) << 3 | (a >> 20 & 7) : sg | (uint32_t)(__uint_as_float(a) * 512.0f); };
    ((uint32_t *)(codes + (size_t)r * iD))[lane] = code(v.x) | code(v.y) << 8 | code(v.z) << 16 | code(v.w) << 24;
    if (lane == 0) scales[r] = s;
}
// APX positions a block (16 or 32); F8: the keys from K8 and S8 (k_ik8) in place of K, the same BF16 values.
template <int APX = 16, bool F8 = false>
__global__ void __launch_bounds__(256, 2) k_iscore(const uint16_t *q, const float *w, const uint16_t *K, int pos0, int P, float *out, int stride, const uint8_t *K8 = nullptr, const float *S8 = nullptr) {
    constexpr int AP = APX;
    __shared__ uint4 sq[AP / 4][iD / 16][32]; __shared__ float sw[AP * iH];
    const int t = threadIdx.x, wi = t >> 5, lane = t & 31, g = lane >> 2, j = lane & 3, p0 = blockIdx.y * AP, s1 = blockIdx.x * AKEYS, last = pos0 + min(p0 + AP, P) - 1;
    if (p0 >= P || s1 > last) return;
    for (int i = t; i < (AP / 4) * (iD / 16) * 32; i += 256) {   // the queries, as the lanes take them: row r of a tile is head r % 4 of its position r / 4
        const int m = i >> 8, u = i >> 5 & 7, l = i & 31, r = l >> 2, pr = (l & 3) * (iD / 8) + 2 * u;
        const auto two = [&](int row) { const int p = p0 + m * 4 + (row >> 2); return p < P ? *(const uint2 *)(q + ((size_t)p * iH + (row & 3)) * iD + pr * 2) : make_uint2(0, 0); };
        const uint2 a = two(r), b = two(r + 8); sq[m][u][l] = make_uint4(a.x, b.x, a.y, b.y);
    }
    for (int i = t; i < AP * iH; i += 256) sw[i] = p0 + i / iH < P ? w[(size_t)p0 * iH + i] : 0.0f;
    __syncthreads();
    #pragma unroll 1
    for (int b = wi; b < AKEYS / 8; b += 8) {
        const int s0 = s1 + b * 8; if (s0 > last) break;
        const int key = min(s0 + g, last); uint4 v[iD / 32]; float4 c[AP / 4];
        if (F8) {
            const uint4 *k8 = (const uint4 *)(K8 + (size_t)key * iD + j * (iD / 4)); const float s = S8[key];
            #pragma unroll
            for (int h = 0; h < 2; ++h) { const uint4 b = k8[h]; v[2 * h] = make_uint4(two8(b.x, s), two8(b.x >> 16, s), two8(b.y, s), two8(b.y >> 16, s)); v[2 * h + 1] = make_uint4(two8(b.z, s), two8(b.z >> 16, s), two8(b.w, s), two8(b.w >> 16, s)); }
        } else {
            const uint4 *k = (const uint4 *)(K + (size_t)key * iD + j * (iD / 4));
            #pragma unroll
            for (int u = 0; u < iD / 32; ++u) v[u] = k[u];
        }
        #pragma unroll
        for (int m = 0; m < AP / 4; ++m) {
            c[m] = make_float4(0, 0, 0, 0);
            #pragma unroll
            for (int u = 0; u < iD / 32; ++u) { bf_step(c[m], sq[m][2 * u][lane], make_uint2(v[u].x, v[u].y)); bf_step(c[m], sq[m][2 * u + 1][lane], make_uint2(v[u].z, v[u].w)); }
            const float w0 = sw[m * 16 + g], w1 = sw[m * 16 + g + 8]; float4 d = make_float4(fmaxf(c[m].x, 0.0f) * w0, fmaxf(c[m].y, 0.0f) * w0, fmaxf(c[m].z, 0.0f) * w1, fmaxf(c[m].w, 0.0f) * w1);
            #pragma unroll
            for (int o = 4; o <= 8; o <<= 1) { d.x += __shfl_xor_sync(0xffffffffu, d.x, o); d.y += __shfl_xor_sync(0xffffffffu, d.y, o); d.z += __shfl_xor_sync(0xffffffffu, d.z, o); d.w += __shfl_xor_sync(0xffffffffu, d.w, o); }
            const int p = p0 + m * 4 + (g >> 2);
            if ((g & 3) == 0) { if (p < P) *(float2 *)(out + (size_t)p * stride + s0 + 2 * j) = make_float2(d.x, d.y); if (p + 2 < P) *(float2 *)(out + (size_t)(p + 2) * stride + s0 + 2 * j) = make_float2(d.z, d.w); }
        }
    }
}
// A block a position: the aTOPK largest of its scores, equal ones the earlier first, as positions in rising order. The
// aTOPK-th largest is found digit by digit (11, 11 and 10 bits), then each warp writes its stretch. stride: a multiple of 32.
__global__ void k_iselect(const float *score, int pos0, int stride, int *ids) {
    __shared__ int hist[2048]; __shared__ int cnt[8][2]; __shared__ uint32_t sT; __shared__ int sneed;
    const int t = threadIdx.x, wi = t >> 5, lane = t & 31, n = pos0 + blockIdx.x + 1; if (n <= aTOPK) return;
    score += (size_t)blockIdx.x * stride; ids += (size_t)blockIdx.x * aTOPK;
    const auto order = [](float f) { const uint32_t b = fbits(f + 0.0f); return b >> 31 ? ~b : b | 0x80000000u; };   // larger score, larger number; -0 is 0
    uint32_t T = 0; int need = aTOPK;
    #pragma unroll 1
    for (int d = 0; d < 3; ++d) {
        const int sh = d == 0 ? 21 : d == 1 ? 10 : 0, bits = d == 2 ? 10 : 11; const uint32_t above = d == 0 ? 0u : ~0u << (sh + bits);
        for (int i = t; i < 2048; i += 256) hist[i] = 0;
        __syncthreads();
        for (int i = t; i < n; i += 256) { const uint32_t u = order(score[i]); if (((u ^ T) & above) == 0) atomicAdd(&hist[u >> sh & ((1u << bits) - 1)], 1); }
        __syncthreads();
        int mine = 0; for (int i = 0; i < 8; ++i) mine += hist[t * 8 + i];   // 256 sums of 8 digits; one thread walks them
        __shared__ int part[256]; part[t] = mine; __syncthreads();
        if (t == 0) {
            int left = need, a = 255; while (left > part[a]) left -= part[a--];
            int x = a * 8 + 7; while (left > hist[x]) left -= hist[x--];
            sT = T | (uint32_t)x << sh; sneed = left;
        }
        __syncthreads(); T = sT; need = sneed; __syncthreads();
    }
    const int rows = (n + 31) / 32, each = (rows + 7) / 8, r0 = wi * each, r1 = min(r0 + each, rows); int over = 0, same = 0;
    for (int r = r0; r < r1; ++r) { const int i = r * 32 + lane; const uint32_t u = i < n ? order(score[i]) : 0u; over += __popc(__ballot_sync(0xffffffffu, i < n && u > T)); same += __popc(__ballot_sync(0xffffffffu, i < n && u == T)); }
    if (lane == 0) { cnt[wi][0] = over; cnt[wi][1] = same; }
    __syncthreads();
    over = same = 0; for (int i = 0; i < wi; ++i) { over += cnt[i][0]; same += cnt[i][1]; }
    const uint32_t before = (1u << lane) - 1;
    for (int r = r0; r < r1; ++r) {
        const int i = r * 32 + lane; const uint32_t u = i < n ? order(score[i]) : 0u, mo = __ballot_sync(0xffffffffu, i < n && u > T), me = __ballot_sync(0xffffffffu, i < n && u == T);
        const int o = over + __popc(mo & before), e = same + __popc(me & before);   // of the equal ones only the first `need` count
        if (i < n && (u > T || (u == T && e < need))) ids[o + min(e, need)] = i;
        over += __popc(mo); same += __popc(me);
    }
}
// k_iselectT<TH>: k_iselect with TH threads a block (256, 512 or 1024) and nothing else changed: the same ids in the same order.
template <int TH>
__global__ void __launch_bounds__(TH) k_iselectT(const float *score, int pos0, int stride, int *ids) {
    constexpr int W = TH / 32, PER = 2048 / TH;
    __shared__ int hist[2048]; __shared__ int cnt[W][2]; __shared__ uint32_t sT; __shared__ int sneed; __shared__ int part[TH];
    const int t = threadIdx.x, wi = t >> 5, lane = t & 31, n = pos0 + blockIdx.x + 1; if (n <= aTOPK) return;
    score += (size_t)blockIdx.x * stride; ids += (size_t)blockIdx.x * aTOPK;
    const auto order = [](float f) { const uint32_t b = fbits(f + 0.0f); return b >> 31 ? ~b : b | 0x80000000u; };
    uint32_t T = 0; int need = aTOPK;
    #pragma unroll 1
    for (int d = 0; d < 3; ++d) {
        const int sh = d == 0 ? 21 : d == 1 ? 10 : 0, bits = d == 2 ? 10 : 11; const uint32_t above = d == 0 ? 0u : ~0u << (sh + bits);
        for (int i = t; i < 2048; i += TH) hist[i] = 0;
        __syncthreads();
        for (int i = t; i < n; i += TH) { const uint32_t u = order(score[i]); if (((u ^ T) & above) == 0) atomicAdd(&hist[u >> sh & ((1u << bits) - 1)], 1); }
        __syncthreads();
        int mine = 0; for (int i = 0; i < PER; ++i) mine += hist[t * PER + i];
        part[t] = mine; __syncthreads();
        if (t == 0) {
            int left = need, a = TH - 1; while (left > part[a]) left -= part[a--];
            int x = a * PER + PER - 1; while (left > hist[x]) left -= hist[x--];
            sT = T | (uint32_t)x << sh; sneed = left;
        }
        __syncthreads(); T = sT; need = sneed; __syncthreads();
    }
    const int rows = (n + 31) / 32, each = (rows + W - 1) / W, r0 = wi * each, r1 = min(r0 + each, rows); int over = 0, same = 0;
    for (int r = r0; r < r1; ++r) { const int i = r * 32 + lane; const uint32_t u = i < n ? order(score[i]) : 0u; over += __popc(__ballot_sync(0xffffffffu, i < n && u > T)); same += __popc(__ballot_sync(0xffffffffu, i < n && u == T)); }
    if (lane == 0) { cnt[wi][0] = over; cnt[wi][1] = same; }
    __syncthreads();
    over = same = 0; for (int i = 0; i < wi; ++i) { over += cnt[i][0]; same += cnt[i][1]; }
    const uint32_t before = (1u << lane) - 1;
    for (int r = r0; r < r1; ++r) {
        const int i = r * 32 + lane; const uint32_t u = i < n ? order(score[i]) : 0u, mo = __ballot_sync(0xffffffffu, i < n && u > T), me = __ballot_sync(0xffffffffu, i < n && u == T);
        const int o = over + __popc(mo & before), e = same + __popc(me & before);
        if (i < n && (u > T || (u == T && e < need))) ids[o + min(e, need)] = i;
        over += __popc(mo); same += __popc(me);
    }
}
// k_iselect3: k_iselect's digits, then the ids written in one pass over the row in place of two: the block takes 256
// scores at a time, a row of 32 a warp, and each warp's place comes from the counts of the warps before it in that step
// and of the steps before (kept by every thread alike). The same ids in the same order as k_iselect.
__global__ void __launch_bounds__(256) k_iselect3(const float *score, int pos0, int stride, int *ids) {
    __shared__ int hist[2048]; __shared__ int cnt[2][8][2]; __shared__ uint32_t sT; __shared__ int sneed; __shared__ int part[256];
    const int t = threadIdx.x, wi = t >> 5, lane = t & 31, n = pos0 + blockIdx.x + 1; if (n <= aTOPK) return;
    score += (size_t)blockIdx.x * stride; ids += (size_t)blockIdx.x * aTOPK;
    const auto order = [](float f) { const uint32_t b = fbits(f + 0.0f); return b >> 31 ? ~b : b | 0x80000000u; };   // larger score, larger number; -0 is 0
    uint32_t T = 0; int need = aTOPK;
    #pragma unroll 1
    for (int d = 0; d < 3; ++d) {
        const int sh = d == 0 ? 21 : d == 1 ? 10 : 0, bits = d == 2 ? 10 : 11; const uint32_t above = d == 0 ? 0u : ~0u << (sh + bits);
        for (int i = t; i < 2048; i += 256) hist[i] = 0;
        __syncthreads();
        for (int i = t; i < n; i += 256) { const uint32_t u = order(score[i]); if (((u ^ T) & above) == 0) atomicAdd(&hist[u >> sh & ((1u << bits) - 1)], 1); }
        __syncthreads();
        int mine = 0; for (int i = 0; i < 8; ++i) mine += hist[t * 8 + i];
        part[t] = mine; __syncthreads();
        if (t == 0) {
            int left = need, a = 255; while (left > part[a]) left -= part[a--];
            int x = a * 8 + 7; while (left > hist[x]) left -= hist[x--];
            sT = T | (uint32_t)x << sh; sneed = left;
        }
        __syncthreads(); T = sT; need = sneed; __syncthreads();
    }
    const uint32_t before = (1u << lane) - 1; int over = 0, same = 0;   // over and same: in the steps before this one
    for (int c = 0, k = 0; c * 256 < n; ++c, k ^= 1) {
        const int i = c * 256 + wi * 32 + lane; const uint32_t u = i < n ? order(score[i]) : 0u;
        const uint32_t mo = __ballot_sync(0xffffffffu, i < n && u > T), me = __ballot_sync(0xffffffffu, i < n && u == T);
        if (lane == 0) { cnt[k][wi][0] = __popc(mo); cnt[k][wi][1] = __popc(me); }
        __syncthreads();                                     // two sets of counts: the next step writes the other while this one is read
        int o = over, e = same; for (int w = 0; w < 8; ++w) { if (w < wi) { o += cnt[k][w][0]; e += cnt[k][w][1]; } over += cnt[k][w][0]; same += cnt[k][w][1]; }
        o += __popc(mo & before); e += __popc(me & before);
        if (i < n && (u > T || (u == T && e < need))) ids[o + min(e, need)] = i;
    }
}
// k_iselect2: the same choice, the same ids in the same order. What differs is how the digits are counted: four scores a
// thread a step from one 16-byte read, and the lanes of a warp that fall in the same bin add once together (the bins of
// near scores are few, so plain atomics on them queue). The output passes are k_iselect's.
template <bool WRITE = true>   // false: the digits only, for timing them apart
__global__ void __launch_bounds__(256) k_iselect2(const float *score, int pos0, int stride, int *ids) {
    __shared__ int hist[2048]; __shared__ int cnt[8][2]; __shared__ uint32_t sT; __shared__ int sneed; __shared__ int part[256];
    const int t = threadIdx.x, wi = t >> 5, lane = t & 31, n = pos0 + blockIdx.x + 1; if (n <= aTOPK) return;
    score += (size_t)blockIdx.x * stride; ids += (size_t)blockIdx.x * aTOPK;
    const auto order = [](float f) { const uint32_t b = fbits(f + 0.0f); return b >> 31 ? ~b : b | 0x80000000u; };   // larger score, larger number; -0 is 0
    uint32_t T = 0; int need = aTOPK; const int n4 = (n + 3) / 4;
    #pragma unroll 1
    for (int d = 0; d < 3; ++d) {
        const int sh = d == 0 ? 21 : d == 1 ? 10 : 0, bits = d == 2 ? 10 : 11; const uint32_t above = d == 0 ? 0u : ~0u << (sh + bits), low = (1u << bits) - 1;
        for (int i = t; i < 2048; i += 256) hist[i] = 0;
        __syncthreads();
        for (int b4 = t; b4 - lane < n4; b4 += 256) {            // whole warps go round together, for the warp's votes
            float4 v = make_float4(0, 0, 0, 0); if (b4 < n4) v = ((const float4 *)score)[b4];   // a row has room to a multiple of 32
            const float f[4] = {v.x, v.y, v.z, v.w};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint32_t u = order(f[q]); const bool in = b4 * 4 + q < n && ((u ^ T) & above) == 0; const uint32_t bin = in ? u >> sh & low : 0xFFFFFFFFu;
                const uint32_t same = __match_any_sync(0xffffffffu, bin);
                if (in && lane == __ffs(same) - 1) atomicAdd(&hist[bin], __popc(same));
            }
        }
        __syncthreads();
        int mine = 0; for (int i = 0; i < 8; ++i) mine += hist[t * 8 + i];
        part[t] = mine; __syncthreads();
        if (t == 0) {
            int left = need, a = 255; while (left > part[a]) left -= part[a--];
            int x = a * 8 + 7; while (left > hist[x]) left -= hist[x--];
            sT = T | (uint32_t)x << sh; sneed = left;
        }
        __syncthreads(); T = sT; need = sneed; __syncthreads();
    }
    if (!WRITE) { if (t == 0) ids[0] = (int)T; return; }
    const int rows = (n + 31) / 32, each = (rows + 7) / 8, r0 = wi * each, r1 = min(r0 + each, rows); int over = 0, same = 0;
    for (int r = r0; r < r1; ++r) { const int i = r * 32 + lane; const uint32_t u = i < n ? order(score[i]) : 0u; over += __popc(__ballot_sync(0xffffffffu, i < n && u > T)); same += __popc(__ballot_sync(0xffffffffu, i < n && u == T)); }
    if (lane == 0) { cnt[wi][0] = over; cnt[wi][1] = same; }
    __syncthreads();
    over = same = 0; for (int i = 0; i < wi; ++i) { over += cnt[i][0]; same += cnt[i][1]; }
    const uint32_t before = (1u << lane) - 1;
    for (int r = r0; r < r1; ++r) {
        const int i = r * 32 + lane; const uint32_t u = i < n ? order(score[i]) : 0u, mo = __ballot_sync(0xffffffffu, i < n && u > T), me = __ballot_sync(0xffffffffu, i < n && u == T);
        const int o = over + __popc(mo & before), e = same + __popc(me & before);
        if (i < n && (u > T || (u == T && e < need))) ids[o + min(e, need)] = i;
        over += __popc(mo); same += __popc(me);
    }
}
// Read eight already rounded BF16 values. In packed mode the four pairs
// are reconstructed from the original E4M3 codes and scale, exactly as
// k_halves would truncate the decoded float32 store.
__device__ __forceinline__ uint4 kv8half(const uint16_t *values, size_t i) { return *(const uint4 *)(values + i); }
template<int Group> __device__ __forceinline__ uint4 kv8half(KVFP8View<Group> values, size_t i) {
    static_assert(Group % 8 == 0, "an eight-value tile lies within a group");
    const uint2 b = *(const uint2 *)(values.codes + i);
    const float s = values.scales[i / Group];
    return make_uint4(two8(b.x, s), two8(b.x >> 16, s), two8(b.y, s), two8(b.y >> 16, s));
}
// A block a position: aQH heads over its chosen keys (the rows of ids), or over all it sees while those are aTOPK or fewer.
// The keys come ACH at a time. The softmax's largest score is the largest so far: when it grows, the sums so far are scaled.
// A weight goes into the value product as two BF16 numbers, the second what the first leaves out (16 bits together).
template<class KStore, class VStore> __global__ void __launch_bounds__(256, 2) k_attn(const uint16_t *q, KStore K, VStore V, const int *ids, int pos0, float scale, uint16_t *out) {
    __shared__ uint4 sq[aHD / 16][32]; __shared__ uint4 sc[ACH / 8][32]; __shared__ float sm[8][16];
    const int t = threadIdx.x, wi = t >> 5, lane = t & 31, g = lane >> 2, j = lane & 3, seen = pos0 + blockIdx.x + 1, n = min(seen, aTOPK); const bool all = seen <= aTOPK;
    const float none = bitsf(0xFF800000u);                   // -inf
    q += (size_t)blockIdx.x * aOUT; ids += (size_t)blockIdx.x * aTOPK; out += (size_t)blockIdx.x * aOUT;
    for (int i = t; i < (aHD / 16) * 32; i += 256) {
        const int u = i >> 5, l = i & 31, r = l >> 2, pr = (l & 3) * (aHD / 8) + 2 * u; const uint2 a = *(const uint2 *)(q + r * aHD + pr * 2), b = *(const uint2 *)(q + (r + 8) * aHD + pr * 2);
        sq[u][l] = make_uint4(a.x, b.x, a.y, b.y);
    }
    __syncthreads();
    const auto key = [&](int s) { return s < n ? all ? s : ids[s] : 0; };
    float top0 = none, top1 = none, sum0 = 0, sum1 = 0; float4 acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) acc[i] = make_float4(0, 0, 0, 0);
    #pragma unroll 1
    for (int c0 = 0; c0 < n; c0 += ACH) {
        const int nc = min(ACH, n - c0); float m0 = none, m1 = none;
        #pragma unroll 1
        for (int b = wi; b * 8 < nc; b += 8) {               // eight keys a tile
            const size_t k = (size_t)key(c0 + b * 8 + g) * aHD + j * (aHD / 4); float4 c = make_float4(0, 0, 0, 0);
            #pragma unroll
            for (int u = 0; u < aHD / 32; ++u) { const uint4 v = kv8half(K, k + (size_t)u * 8); bf_step(c, sq[2 * u][lane], make_uint2(v.x, v.y)); bf_step(c, sq[2 * u + 1][lane], make_uint2(v.z, v.w)); }
            const int s = b * 8 + 2 * j; c.x = s < nc ? c.x * scale : none; c.z = s < nc ? c.z * scale : none; c.y = s + 1 < nc ? c.y * scale : none; c.w = s + 1 < nc ? c.w * scale : none;
            m0 = fmaxf(m0, fmaxf(c.x, c.y)); m1 = fmaxf(m1, fmaxf(c.z, c.w)); *(float4 *)&sc[b][lane] = c;
        }
        #pragma unroll
        for (int o = 1; o <= 2; ++o) { m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, o)); m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, o)); }
        if (j == 0) { sm[wi][g] = m0; sm[wi][g + 8] = m1; }
        __syncthreads();
        m0 = top0; m1 = top1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { m0 = fmaxf(m0, sm[i][g]); m1 = fmaxf(m1, sm[i][g + 8]); }
        const float f0 = expf(top0 - m0), f1 = expf(top1 - m1); top0 = m0; top1 = m1; sum0 *= f0; sum1 *= f1;
        #pragma unroll
        for (int i = 0; i < 8; ++i) { acc[i].x *= f0; acc[i].y *= f0; acc[i].z *= f1; acc[i].w *= f1; }
        #pragma unroll 1
        for (int b = wi; b * 8 < nc; b += 8) {
            const float4 c = *(const float4 *)&sc[b][lane]; const float p[4] = {expf(c.x - m0), expf(c.y - m0), expf(c.z - m1), expf(c.w - m1)}; uint32_t hi[4], lo[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) { const float h = bf16r(p[i], 1); hi[i] = fbits(h) >> 16; lo[i] = fbits(bf16r(p[i] - h, 1)) >> 16; }
            sum0 += p[0] + p[1]; sum1 += p[2] + p[3];
            sc[b][lane] = make_uint4(hi[0] | hi[1] << 16, hi[2] | hi[3] << 16, lo[0] | lo[1] << 16, lo[2] | lo[3] << 16);
        }
        __syncthreads();
        #pragma unroll 1
        for (int b = wi >> 2; b * 16 < nc; b += 2) {         // sixteen keys a tile; a warp has 64 dimensions and every other tile
            const uint4 x = sc[2 * b][lane], y = b * 16 + 8 < nc ? sc[2 * b + 1][lane] : make_uint4(0, 0, 0, 0); const uint4 hi = make_uint4(x.x, x.y, y.x, y.y), lo = make_uint4(x.z, x.w, y.z, y.w); uint32_t v[4][4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) { const uint4 z = kv8half(V, (size_t)key(c0 + b * 16 + 2 * j + (i & 1) + (i >> 1) * 8) * aHD + (wi & 3) * 64 + g * 8); v[i][0] = z.x; v[i][1] = z.y; v[i][2] = z.z; v[i][3] = z.w; }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const auto pair = [&](int o) { const uint32_t e = v[o][i >> 1], f = v[o + 1][i >> 1]; return i & 1 ? e >> 16 | (f & 0xFFFF0000u) : (e & 0xFFFFu) | f << 16; };
                const uint2 d = make_uint2(pair(0), pair(2)); bf_step(acc[i], hi, d); bf_step(acc[i], lo, d);
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int o = 1; o <= 2; ++o) { sum0 += __shfl_xor_sync(0xffffffffu, sum0, o); sum1 += __shfl_xor_sync(0xffffffffu, sum1, o); }
    if (j == 0) { sm[wi][g] = sum0; sm[wi][g + 8] = sum1; }
    float *const so = (float *)sc; const int dim = (wi & 3) * 64 + 16 * j;   // column 2j of tile i is dimension dim + i
    if (wi < 4)
        #pragma unroll
        for (int i = 0; i < 8; ++i) { float *a = so + g * aHD + dim + i, *b = a + 8 * aHD; a[0] = acc[i].x; a[8] = acc[i].y; b[0] = acc[i].z; b[8] = acc[i].w; }
    __syncthreads();
    if (wi < 4) return;
    sum0 = sum1 = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) { sum0 += sm[i][g]; sum1 += sm[i][g + 8]; }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float *a = so + g * aHD + dim + i, *b = a + 8 * aHD; uint16_t *o = out + g * aHD + dim + i, *r = o + 8 * aHD;
        o[0] = fbits(bf16r((a[0] + acc[i].x) / sum0, 1)) >> 16; o[8] = fbits(bf16r((a[8] + acc[i].y) / sum0, 1)) >> 16;
        r[0] = fbits(bf16r((b[0] + acc[i].z) / sum1, 1)) >> 16; r[8] = fbits(bf16r((b[8] + acc[i].w) / sum1, 1)) >> 16;
    }
}
