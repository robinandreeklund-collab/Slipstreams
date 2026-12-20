// THE PRODUCTS OF A WIDE PIECE ON THE TENSOR CORES, in the model's own formats. Included in namespace m5, after m5.cu.
//
// One kernel, four forms of weight. A block has 128 rows of input by 128 rows of weight, 256 threads: a warp 64 by 32. A
// stage is 128 bytes of every input row. The bytes are put down in shared memory as the fragments a lane asks for, four
// words an input tile, so a lane makes one load where a row layout wants a matrix load, and all four forms share it:
//   P_FP8   input E4M3 with a power-of-two scale per 32, weight the same (an FP8 linear as the pack has it)
//   P_FP4   the same input, weight E2M1 with such a scale (a routed expert as the pack has it, codes and scales in two planes)
//   P_BF16  input and weight BF16
//   P_I8    input BF16, weight whole numbers of 8 bits with a float32 scale per 32: exact as BF16, so two steps of sixteen
//           columns are summed and the scale meets their sum
// The sums are the card's float32, another order than k_lins: the values agree to rounding, not to the bit.
enum { P_FP8, P_FP4, P_BF16, P_I8 };
constexpr int bR = 128;                                      // rows of input, and of weight, a block
struct PTask { const uint8_t *w, *sc; int a0, n; };          // up to bR rows of input from a0 (or ids[a0 ..]), for the matrix at w
__device__ __forceinline__ void mx_step(float4 &c, const uint4 &a, uint2 b, uint32_t sa, uint32_t sb, int ks, bool f4) {
    // the scales of a row's four groups of 32 are the bytes of one word; ks, known at compile time, says which is meant
#define M5_MX(T, K) asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3." T ".f32.ue8m0 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {" K ",0}, {%11}, {" K ",0};" \
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y), "r"(sa), "r"(sb))
    if (f4) { if (ks == 0) M5_MX("e2m1", "0"); else if (ks == 1) M5_MX("e2m1", "1"); else if (ks == 2) M5_MX("e2m1", "2"); else M5_MX("e2m1", "3"); }
    else { if (ks == 0) M5_MX("e4m3", "0"); else if (ks == 1) M5_MX("e4m3", "1"); else if (ks == 2) M5_MX("e4m3", "2"); else M5_MX("e4m3", "3"); }
#undef M5_MX
}
__device__ __forceinline__ void bf_step(float4 &c, const uint4 &a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+f"(c.x), "+f"(c.y), "+f"(c.z), "+f"(c.w) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
// Four E2M1 codes, the first in the low bits, each to bits 5..2 of a byte, where the instruction reads them.
__device__ __forceinline__ uint32_t fp4_bytes(uint32_t h) { return ((h & 0xFu) | (h & 0xF0u) << 4 | (h & 0xF00u) << 8 | (h & 0xF000u) << 12) << 2; }
// Two whole numbers of 8 bits as two BF16 values: exact, seven bits and a leading one hold -128 to 127.
__device__ __forceinline__ uint32_t i8_bf16(uint32_t h) {
    const uint32_t a = fbits((float)(signed char)(h & 255u)), b = fbits((float)(signed char)(h >> 8 & 255u)); return (a >> 16) | (b & 0xFFFF0000u);
}
// A: [..][cb] bytes, cb = the bytes of a row (a multiple of 128); as: [..][cb / 128] words of scales (P_FP8, P_FP4).
// ids: the rows the tasks mean, or null. y: [..][ys]; a task's results go to the rows a0 .. of y.
// Launch: <<<dim3(rows / bR, tasks), 256>>>, or the two turned round with TURN (a tile of weight for all its tasks in a row).
template <int KIND, bool TURN>
__global__ void __launch_bounds__(256) k_prod(const PTask *tasks, const uint8_t *A, const uint32_t *as, const int *ids, int cb, float *y, int ys, int bf) {
    constexpr bool MX = KIND <= P_FP4, THIN = KIND == P_FP4 || KIND == P_I8; constexpr int NB = THIN ? 2 : 4;   // thin: half a byte of weight where the input has one
    __shared__ __align__(16) uint4 sa[bR / 16][4][32];
    __shared__ __align__(16) uint32_t sw[bR / 8][4][THIN ? 1 : 2][32];
    __shared__ uint32_t asc[bR], wsc[bR][KIND == P_I8 ? 2 : 1];
    const PTask T = tasks[TURN ? blockIdx.x : blockIdx.y]; const int wt = TURN ? blockIdx.y : blockIdx.x;
    const int x = threadIdx.x, lane = x & 31, g = lane >> 2, t = lane & 3, tm = (x >> 5) >> 2, wn = (x >> 5) & 3, nk = cb / 128;
    uint4 ia[4], iw[NB]; uint32_t is = 0, iz[KIND == P_I8 ? 2 : 1];
    const auto ask = [&](int k) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int n = x + 256 * i, r = n >> 3;
            ia[i] = r < T.n ? ((const uint4 *)(A + (size_t)(ids ? ids[T.a0 + r] : T.a0 + r) * cb + k * 128))[n & 7] : make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int n = x + 256 * i, sh = THIN ? 2 : 3;
            iw[i] = ((const uint4 *)(T.w + (size_t)(wt * bR + (n >> sh)) * (THIN ? cb / 2 : cb) + k * (THIN ? 64 : 128)))[n & ((1 << sh) - 1)];
        }
        if (MX) {
            if (x < bR) is = x < T.n ? as[(size_t)(ids ? ids[T.a0 + x] : T.a0 + x) * nk + k] : 0x7F7F7F7Fu;
            else is = ((const uint32_t *)T.sc)[(size_t)(wt * bR + x - bR) * nk + k];
        }
        if (KIND == P_I8) iz[0] = ((const uint32_t *)T.sc)[(size_t)(wt * bR + (x >> 1)) * nk * 2 + k * 2 + (x & 1)];
    };
    const auto land = [&]() {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {                        // sixteen bytes: four words, for four lanes of the row's group
            const int n = x + 256 * i, r = n >> 3, q = n & 7, l = (r & 7) * 4, c = (r >> 3 & 1) + 2 * (q & 1); uint4 *const o = sa[r >> 4][q >> 1];
            ((uint32_t *)&o[l])[c] = ia[i].x; ((uint32_t *)&o[l + 1])[c] = ia[i].y; ((uint32_t *)&o[l + 2])[c] = ia[i].z; ((uint32_t *)&o[l + 3])[c] = ia[i].w;
        }
        #pragma unroll
        for (int i = 0; i < NB; ++i) {
            const int n = x + 256 * i;
            if (!THIN) { const int r = n >> 3, q = n & 7, l = (r & 7) * 4; uint32_t *const o = sw[r >> 3][q >> 1][THIN ? 0 : q & 1]; o[l] = iw[i].x; o[l + 1] = iw[i].y; o[l + 2] = iw[i].z; o[l + 3] = iw[i].w; }
            else {                                           // a step's halfwords h0 .. h7: lane t wants h(t) and h(t + 4)
                const int r = n >> 2, q = n & 3, l = (r & 7) * 4; uint32_t *const o = sw[r >> 3][q][0]; const uint4 u = iw[i];
                o[l] = (u.x & 0xFFFFu) | u.z << 16; o[l + 1] = u.x >> 16 | (u.z & 0xFFFF0000u); o[l + 2] = (u.y & 0xFFFFu) | u.w << 16; o[l + 3] = u.y >> 16 | (u.w & 0xFFFF0000u);
            }
        }
        if (MX) { if (x < bR) asc[x] = is; else wsc[x - bR][0] = is; }
        if (KIND == P_I8) wsc[x >> 1][KIND == P_I8 ? x & 1 : 0] = iz[0];
        __syncthreads();
    };
    float4 c[4][4];                                          // [tile of 16 rows][tile of 8 weight rows]
    #pragma unroll
    for (int i = 0; i < 16; ++i) c[i >> 2][i & 3] = make_float4(0, 0, 0, 0);
    const int live = (T.n - tm * 64 + 15) / 16;               // tiles of this warp that have a row
    ask(0); land();
    #pragma unroll 1
    for (int k = 0; k < nk; ++k) {
        if (k + 1 < nk) ask(k + 1);
        if (live > 0) {
            uint32_t za[4], zw[4]; float2 f[4][2];
            if (MX)
                #pragma unroll
                for (int i = 0; i < 4; ++i) { za[i] = asc[tm * 64 + i * 16 + ((lane & 1) << 3 | g)]; zw[i] = wsc[wn * 32 + i * 8 + g][0]; }
            if (KIND == P_I8)
                #pragma unroll
                for (int i = 0; i < 8; ++i) { const int r = wn * 32 + (i >> 1) * 8 + 2 * t, h = KIND == P_I8 ? i & 1 : 0; f[i >> 1][i & 1] = make_float2(bitsf(wsc[r][h]), bitsf(wsc[r + 1][h])); }
            const auto weight = [&](int r, int s) {
                const uint32_t(*const w)[32] = sw[wn * 4 + r][s];
                if (KIND == P_FP4) { const uint32_t u = w[0][lane]; return make_uint2(fp4_bytes(u & 0xFFFFu), fp4_bytes(u >> 16)); }
                if (KIND == P_I8) { const uint32_t u = w[0][lane]; return make_uint2(i8_bf16(u & 0xFFFFu), i8_bf16(u >> 16)); }
                return make_uint2(w[0][lane], w[THIN ? 0 : 1][lane]);
            };
            if (KIND == P_I8) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint2 b[4][2];
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) b[r >> 1][r & 1] = weight(r >> 1, 2 * h + (r & 1));
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) if (m < live) {
                        const uint4 a0 = sa[tm * 4 + m][2 * h][lane], a1 = sa[tm * 4 + m][2 * h + 1][lane];
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            float4 u = make_float4(0, 0, 0, 0); bf_step(u, a0, b[r][0]); bf_step(u, a1, b[r][1]); const float2 z = f[r][h]; float4 &d = c[m][r];
                            d.x = fmaf(u.x, z.x, d.x); d.y = fmaf(u.y, z.y, d.y); d.z = fmaf(u.z, z.x, d.z); d.w = fmaf(u.w, z.y, d.w);
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int s = 0; s < 4; ++s) {
                    uint2 b[4];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) b[r] = weight(r, s);
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) if (m < live) {
                        const uint4 a = sa[tm * 4 + m][s][lane];
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) { if (MX) mx_step(c[m][r], a, b[r], za[m], zw[r], s, KIND == P_FP4); else bf_step(c[m][r], a, b[r]); }
                    }
                }
            }
        }
        __syncthreads();                                     // the stage is free for the next
        if (k + 1 < nk) land();
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int m = i >> 2, r = tm * 64 + m * 16 + g; float *o = y + (size_t)(T.a0 + r) * ys + wt * bR + wn * 32 + (i & 3) * 8 + 2 * t; const float4 d = c[m][i & 3];
        if (r < T.n) *(float2 *)o = make_float2(bf16r(d.x, bf), bf16r(d.y, bf));
        if (r + 8 < T.n) *(float2 *)(o + (size_t)8 * ys) = make_float2(bf16r(d.z, bf), bf16r(d.w, bf));
    }
}
// k_mxfp8's rounding with the codes and scales kept: a lane has four values, a warp four groups of 32. cols: a multiple of 128.
__global__ void k_quant8(const float *x, uint8_t *code, uint32_t *scale, size_t n) {
    const size_t wx = (size_t)blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); const int lane = threadIdx.x & 31; if (wx * 128 >= n) return;
    const float4 v = ((const float4 *)x)[wx * 32 + lane];
    float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int o = 4; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const uint32_t u = fbits(a * bitsf(0x3b124925u)); uint32_t e = a > 0 ? (u + 0x7FFFFFu) >> 23 : 127u; if (e > 254) e = 254;   // the next power of two
    const float inv = ldexpf(1.0f, 127 - (int)e);
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3), hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
    ((uint32_t *)code)[wx * 32 + lane] = lo | hi << 16;
    const uint32_t s = e | __shfl_down_sync(0xffffffffu, e, 8) << 8 | __shfl_down_sync(0xffffffffu, e, 16) << 16 | __shfl_down_sync(0xffffffffu, e, 24) << 24;
    if (lane == 0) scale[wx] = s;
}
