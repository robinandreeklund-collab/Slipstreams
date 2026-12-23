// THE PRODUCTS OF A WIDE PIECE ON THE TENSOR CORES, in the model's own formats. Included in namespace m5, after m5.cu.
//
// One kernel, four forms of weight. A block has 128 rows of input by 128 rows of weight, 256 threads: a warp 64 by 32. A
// stage is 128 bytes of every input row. The next stage is copied straight to shared memory while this one is worked on
// (two in turn), so no thread holds it in registers and two blocks fit an SM. All four forms share the input's layout:
//   P_FP8   input E4M3 with a power-of-two scale per 32, weight the same (an FP8 linear as the pack has it)
//   P_FP4   the same input, weight E2M1 with such a scale (a routed expert as the pack has it, codes and scales in two planes)
//   P_BF16  input and weight BF16
//   P_I16   the same weight on the eight-bit cores, which are four times as quick as the BF16 ones: the input is a whole number
//           of 16 bits with a power of two per 32 columns, its upper and lower bytes two products, the first moved up eight
//           bits before the second is added. A BF16 value has eight bits, so it is exact down to 2^-7 of its group's largest,
//           and below that off by at most 2^-16 of it. The sum of 32 columns is exact in 32 bits, see I16_TOP.
//   P_I8    input BF16, weight whole numbers of 8 bits with a float32 scale per 32: exact as BF16, so two steps of sixteen
//           columns are summed and the scale meets their sum
// The sums are the card's float32, another order than k_lins: the values agree to rounding, not to the bit.
enum { P_FP8, P_FP4, P_BF16, P_I8, P_I16 };
// The room in P_I16's sum: the upper byte is -128 to 127, the lower 0 to 255, a weight -128 to 127, 32 columns a scale:
// 32 * 128 * 128 * 256 + 32 * 255 * 128 = 135,262,208, a sixteenth of what 32 bits with a sign hold. Nothing wraps on the way.
constexpr long long I16_TOP = 32ll * 128 * 128 * 256 + 32ll * 255 * 128;
static_assert(I16_TOP * 15 < (1ll << 31), "32 columns of 16 by 8 bits fit a sum of 32");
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
__device__ __forceinline__ void s8_step(int4 &c, const uint4 &a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c.x), "+r"(c.y), "+r"(c.z), "+r"(c.w) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ void u8_step(int4 &c, const uint4 &a, uint2 b) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c.x), "+r"(c.y), "+r"(c.z), "+r"(c.w) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b.x), "r"(b.y));
}
__device__ __forceinline__ unsigned sh_addr(const void *p) { return (unsigned)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void copy16(void *to, const void *from) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(sh_addr(to)), "l"(from)); }
// A row is 128 bytes; its eight pieces of sixteen are turned by the row's number, so eight rows' same piece lies in eight
// places of the banks and a matrix load has no conflict.
__device__ __forceinline__ int turned(int r, int q) { return r * 128 + ((q ^ (r & 7)) << 4); }
__device__ __forceinline__ int turned64(int r, int q) { return r * 64 + ((q ^ (r >> 1 & 3)) << 4); }   // the same for rows of 64 bytes
// Four E2M1 codes, the first in the low bits, each to bits 5..2 of a byte, where the instruction reads them.
__device__ __forceinline__ uint32_t fp4_bytes(uint32_t h) { return ((h & 0xFu) | (h & 0xF0u) << 4 | (h & 0xF00u) << 8 | (h & 0xF000u) << 12) << 2; }
// Two whole numbers of 8 bits as two BF16 values: exact, seven bits and a leading one hold -128 to 127.
__device__ __forceinline__ uint32_t i8_bf16(uint32_t h) {
    const uint32_t a = fbits((float)(signed char)(h & 255u)), b = fbits((float)(signed char)(h >> 8 & 255u)); return (a >> 16) | (b & 0xFFFF0000u);
}
// k_mxfp8's scale for a group's largest magnitude: the power of two at or above a / 448, as the byte of it; and one over it.
__device__ __forceinline__ uint32_t mx_scale(float a) { const uint32_t e = (fbits(a * bitsf(0x3b124925u)) + 0x7FFFFFu) >> 23; return a > 0 ? (e > 254u ? 254u : e) : 127u; }
__device__ __forceinline__ float mx_inverse(uint32_t e) { return e < 254u ? bitsf((254u - e) << 23) : bitsf(1u << 22); }
// A: [..][cb] bytes, cb = the bytes of a row (a multiple of 128); as: [..][cb / 128] words of scales (P_FP8, P_FP4).
// ids: the rows the tasks mean, or null. y: [..][ys]; a task's results go to the rows a0 .. of y.
// HID: the result is an expert's hidden row: squared ReLU behind the soft clamp, and k_mxfp8's rounding, as codes hc [..][ys]
// and scales hs [..][ys / 32] in place of y. A warp has whole groups of 32. tanhf where k_exp1 has the double's.
// Launch: <<<dim3(rows / bR, tasks), 256>>>, or the two turned round with TURN (a tile of weight for all its tasks in a row).
// MANY: several matrices of one input in one launch (not with TURN): part s has the tiles of weight from[s] .., its tasks at
// tasks + lot[s], its results in y[s] with the stride ys[s]. Every tile is computed as in a launch of its own.
// The expert's soft clamp in the read: tanhf. The token path (m5.cu k_relu2, k_exp1) takes tanh in double and rounds it; the
// read does not, for its speed (not measured). M5_TANHSW builds a switch for a probe: m5_tanhd = 1 gives the token path's.
#ifdef M5_TANHSW
__device__ int m5_tanhd = 0;
__device__ __forceinline__ float m5_tanh(float x) { return m5_tanhd ? (float)tanh((double)x) : tanhf(x); }
#else
__device__ __forceinline__ float m5_tanh(float x) { return tanhf(x); }
#endif
struct Parts { int n = 0; int from[6] = {}, lot[6] = {}, ys[6] = {}; float *y[6] = {}; };
// MODE, for m5_prompt_xpart only: 1 the copies alone (no products, nothing written), 2 the products and the writing alone
// (nothing copied, the stages as they lie), 3 all but the writing, 4 all but the storing (the end's arithmetic
// done, nothing stored), 5 all of it with the results put together in shared memory and stored as whole rows, 6 all but the
// input's copies (the input stages as they lie), 7 all but the weight's loads (FP4: made up in registers). Modes 2, 4 to 7
// compute and use every product; 1 and 3 do not, and ptxas then drops products: their times are not the products'. 0, the engine's, is all of it.
template <int KIND, bool TURN, bool HID = false, bool MANY = false, int MODE = 0, int MIN_BLOCKS = 2, bool FIXED_TILE = false>
__global__ void __launch_bounds__(256, MIN_BLOCKS) k_prod(const PTask *tasks, const uint8_t *A, const uint32_t *as, const int *ids, int cb, float *y, int ys, int bf, uint8_t *hc = nullptr, uint8_t *hs = nullptr, Parts pp = Parts()) {
    constexpr bool MX = KIND <= P_FP4, THIN = KIND == P_FP4 || KIND == P_I8; constexpr bool I16 = KIND == P_I16; constexpr int NB = THIN ? 2 : 4, WB = I16 ? 64 : 128;   // thin: half a byte of weight where the input has one
    __shared__ __align__(16) uint8_t sa[2][bR * 128], sb[THIN ? 1 : 2][THIN ? 16 : bR * WB];
    __shared__ __align__(16) uint32_t sw[THIN ? bR / 8 : 1][4][KIND == P_I8 ? 2 : 1][32];
    __shared__ uint32_t asc[bR][I16 ? 2 : 1], wsc[bR][KIND == P_I8 || I16 ? 2 : 1];
    int px = TURN ? blockIdx.y : blockIdx.x; const PTask *tl = tasks;
    if (MANY) { int s = 0; while (s + 1 < pp.n && px >= pp.from[s + 1]) ++s; px -= pp.from[s]; tl = tasks + pp.lot[s]; y = pp.y[s]; ys = pp.ys[s]; }
    const PTask T = tl[TURN ? blockIdx.x : blockIdx.y]; if (!T.n) return; const int wt = px;
    const int x = threadIdx.x, lane = x & 31, g = lane >> 2, t = lane & 3, tm = (x >> 5) >> 2, wn = (x >> 5) & 3, nk = cb / 128;
    uint4 iw[THIN ? NB : 1]; uint32_t is = 0, iz[KIND == P_I8 ? 2 : 1];
    const auto ask = [&](int k) {
        if (MODE == 2) {
            #pragma unroll
            for (int i = 0; i < (THIN ? NB : 0); ++i) iw[THIN ? i : 0] = make_uint4(x, k, i, 0);
            if (MX) is = 0x7F7F7F7Fu;
            return;
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int n = x + 256 * i, r = n >> 3;
            // Keep the I16 inner loop uniform. A nonempty tail has a valid first row,
            // and the epilogue masks stores for all rows outside the task.
            if constexpr (FIXED_TILE) {
                static_assert(I16 && !MANY && MODE == 0 && !HID, "fixed I16 product");
                const int row = T.a0 + (r < T.n ? r : 0);
                copy16(sa[k & 1] + turned(r, n & 7), A + (size_t)(ids ? ids[row] : row) * cb + k * 128 + (n & 7) * 16);
            } else if (MODE != 6 && r < T.n) copy16(sa[k & 1] + turned(r, n & 7), A + (size_t)(ids ? ids[T.a0 + r] : T.a0 + r) * cb + k * 128 + (n & 7) * 16);
            if (I16) { if (i < 2) { const int w = n >> 2, q = n & 3; copy16(sb[I16 ? k & 1 : 0] + (I16 ? turned64(w, q) : 0), T.w + (size_t)(wt * bR + w) * (cb / 2) + k * 64 + q * 16); } }
            else if (!THIN) copy16(sb[THIN ? 0 : k & 1] + turned(r, n & 7), T.w + (size_t)(wt * bR + r) * cb + k * 128 + (n & 7) * 16);
        }
        #pragma unroll
        for (int i = 0; i < (THIN ? NB : 0); ++i) { const int n = x + 256 * i; if (MODE == 7) { iw[THIN ? i : 0] = make_uint4(x, k, i, n); continue; } iw[THIN ? i : 0] = ((const uint4 *)(T.w + (size_t)(wt * bR + (n >> 2)) * (cb / 2) + k * 64))[n & 3]; }
        asm volatile("cp.async.commit_group;" ::);
        if (MX) {
            if (x < bR) is = x < T.n ? as[(size_t)(ids ? ids[T.a0 + x] : T.a0 + x) * nk + k] : 0x7F7F7F7Fu;
            else {
#ifdef M5_ROW2_RESIDENT
                if constexpr (KIND == P_FP4) {
                    static_assert(!MANY && MODE == 0, "row2 wide products use only the ordinary expert task path");
                    is = m5_row2_scale_word(T.sc, HID ? mEH : mEL, nk, wt * bR + x - bR, k, g_row2_exceptions);
                } else
#endif
                is = ((const uint32_t *)T.sc)[(size_t)(wt * bR + x - bR) * nk + k];
            }
        }
        if (I16) { const int q = x >> 1; is = q < T.n ? as[(size_t)(ids ? ids[T.a0 + q] : T.a0 + q) * nk * 2 + k * 2 + (x & 1)] : 0u; }
        if (KIND == P_I8 || I16) iz[0] = ((const uint32_t *)T.sc)[(size_t)(wt * bR + (x >> 1)) * nk * 2 + k * 2 + (x & 1)];
    };
    const auto land = [&]() {
        #pragma unroll
        for (int i = 0; i < (THIN ? NB : 0); ++i) {          // a step's halfwords h0 .. h7: lane t wants h(t) and h(t + 4)
            const int n = x + 256 * i, r = n >> 2, l = (r & 7) * 4; uint32_t(*const o)[32] = sw[THIN ? r >> 3 : 0][n & 3]; const uint4 u = iw[THIN ? i : 0];
            const uint32_t h[4] = {(u.x & 0xFFFFu) | u.z << 16, u.x >> 16 | (u.z & 0xFFFF0000u), (u.y & 0xFFFFu) | u.w << 16, u.y >> 16 | (u.w & 0xFFFF0000u)};
            #pragma unroll
            for (int j = 0; j < 4; ++j) { if (KIND == P_I8) { o[0][l + j] = i8_bf16(h[j] & 0xFFFFu); o[KIND == P_I8 ? 1 : 0][l + j] = i8_bf16(h[j] >> 16); } else o[0][l + j] = h[j]; }
        }
        if (I16) asc[x >> 1][I16 ? x & 1 : 0] = is;
        if (MX) { if (x < bR) asc[x][0] = is; else wsc[x - bR][0] = is; }
        if (KIND == P_I8 || I16) wsc[x >> 1][KIND == P_I8 || I16 ? x & 1 : 0] = iz[0];
        asm volatile("cp.async.wait_group 0;" ::);
        __syncthreads();
    };
    float4 c[4][4];                                          // [tile of 16 rows][tile of 8 weight rows]
    #pragma unroll
    for (int i = 0; i < 16; ++i) c[i >> 2][i & 3] = make_float4(0, 0, 0, 0);
    const int live = FIXED_TILE ? 4 : (T.n - tm * 64 + 15) / 16;               // tiles of this warp that have a row
    ask(0); land();
    #pragma unroll 1
    for (int k = 0; k < nk; ++k) {
        if (k + 1 < nk) ask(k + 1);
        if (MODE != 1 && live > 0) {
            uint32_t za[4], zw[4];
            const auto input = [&](int m, int q) {           // a tile's fragment of step q: sixteen rows by its two pieces
                const unsigned at = sh_addr(sa[k & 1] + turned(tm * 64 + m * 16 + (lane & 15), 2 * q + (lane >> 4))); uint4 v;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(at)); return v; };
            if (MX)
                #pragma unroll
                for (int i = 0; i < 4; ++i) { za[i] = asc[tm * 64 + i * 16 + ((lane & 1) << 3 | g)][0]; zw[i] = wsc[wn * 32 + i * 8 + g][0]; }
            const auto weight = [&](int r, int s) {
                const int wr = wn * 4 + r;
                if (KIND == P_FP4) { const uint32_t u = sw[THIN ? wr : 0][s][0][lane]; return make_uint2(fp4_bytes(u & 0xFFFFu), fp4_bytes(u >> 16)); }
                if (KIND == P_I8) return make_uint2(sw[THIN ? wr : 0][s][0][lane], sw[THIN ? wr : 0][s][KIND == P_I8 ? 1 : 0][lane]);
                if (I16) {
                    const unsigned at = sh_addr(sb[I16 ? k & 1 : 0] + (I16 ? turned64(wr * 8 + (lane & 7), 2 * s + (lane >> 3 & 1)) : 0)); uint2 v;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(at)); return v;
                }
                const unsigned at = sh_addr(sb[THIN ? 0 : k & 1] + (THIN ? 0 : turned(wr * 8 + (lane & 7), 2 * s + (lane >> 3 & 1)))); uint2 v;
                asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(at)); return v;
            };
            if (I16) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint2 b[4]; float2 f[4]; const int j = I16 ? h : 0;
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) { const int i = wn * 32 + r * 8 + 2 * t; f[r] = make_float2(bitsf(wsc[i][j]), bitsf(wsc[i + 1][j])); b[r] = weight(r, h); }
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) if (m < live) {
                        const uint4 up = input(m, h), lo = input(m, 2 + h); const int i = tm * 64 + m * 16 + g; const float z0 = bitsf(asc[i][j]), z1 = bitsf(asc[i + 8][j]);
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            int4 u = make_int4(0, 0, 0, 0); s8_step(u, up, b[r]); u.x <<= 8; u.y <<= 8; u.z <<= 8; u.w <<= 8; u8_step(u, lo, b[r]); float4 &d = c[m][r];
                            d.x = fmaf((float)u.x * z0, f[r].x, d.x); d.y = fmaf((float)u.y * z0, f[r].y, d.y); d.z = fmaf((float)u.z * z1, f[r].x, d.z); d.w = fmaf((float)u.w * z1, f[r].y, d.w);
                        }
                    }
                }
            } else if (KIND == P_I8) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint2 b[4][2]; float2 f[4];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) { const int i = wn * 32 + r * 8 + 2 * t, j = KIND == P_I8 ? h : 0; f[r] = make_float2(bitsf(wsc[i][j]), bitsf(wsc[i + 1][j])); }
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) b[r >> 1][r & 1] = weight(r >> 1, 2 * h + (r & 1));
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) if (m < live) {
                        const uint4 a0 = input(m, 2 * h), a1 = input(m, 2 * h + 1);
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            float4 u = make_float4(0, 0, 0, 0); bf_step(u, a0, b[r][0]); bf_step(u, a1, b[r][1]); const float2 z = f[r]; float4 &d = c[m][r];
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
                        const uint4 a = input(m, s);
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) { if (MX) mx_step(c[m][r], a, b[r], za[m], zw[r], s, KIND == P_FP4); else bf_step(c[m][r], a, b[r]); }
                    }
                }
            }
        }
        __syncthreads();                                     // the stage is free for the next
        if (k + 1 < nk) land();
    }
    if (MODE == 1 || MODE == 3) { if (c[0][0].x == 1234.5f && MODE == 3) { if (HID) hc[0] = 0; else y[0] = 0; } return; }
    uint32_t sink = 0;                                       // MODE 4: the end's arithmetic with nothing stored
    if (HID) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {                        // a row: tile i >> 1, its upper or lower half
            const int m = i >> 1, r = tm * 64 + m * 16 + g + 8 * (i & 1); float v[8], top = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { const float4 d = c[m][j >> 1]; const float u = i & 1 ? (j & 1 ? d.w : d.z) : (j & 1 ? d.y : d.x), z = fmaxf(clampc * m5_tanh(u / clampc), 0.0f); v[j] = bf16r(z * z, bf); top = fmaxf(top, v[j]); }
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1)); top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
            const uint32_t e = mx_scale(top); const float inv = mx_inverse(e); if (r >= T.n) continue;
            const size_t at = (size_t)(T.a0 + r) * ys + wt * bR + wn * 32;
            #pragma unroll
            for (int j = 0; j < 4; ++j) { const uint16_t h = __nv_cvt_float2_to_fp8x2(make_float2(v[2 * j] * inv, v[2 * j + 1] * inv), __NV_SATFINITE, __NV_E4M3);
                if (MODE == 4) sink = sink * 31 + h; else if (MODE == 5) *(uint16_t *)(sa[0] + r * 128 + ((wn * 32 + 8 * j + 2 * t) ^ ((r & 7) << 4))) = h; else *(uint16_t *)(hc + at + 8 * j + 2 * t) = h; }
            if (MODE == 4) sink += e; else if (MODE == 5) { if (t == 0) sa[1][r * 4 + wn] = (uint8_t)e; } else if (t == 0) hs[at / 32] = (uint8_t)e;
        }
        if (MODE == 5) {                                     // the stages are free: a row's 128 codes as eight stores of 16, its four scales as one word
            __syncthreads();
            #pragma unroll
            for (int q = 0; q < 4; ++q) { const int n = x + 256 * q, r = n >> 3, u = n & 7; if (r < T.n) *(uint4 *)(hc + (size_t)(T.a0 + r) * ys + wt * bR + u * 16) = *(const uint4 *)(sa[0] + r * 128 + ((u * 16) ^ ((r & 7) << 4))); }
            if (x < T.n) *(uint32_t *)(hs + ((size_t)(T.a0 + x) * ys + wt * bR) / 32) = *(const uint32_t *)(sa[1] + x * 4);
        }
        if (MODE == 4 && sink == 0x9E3779B9u) hc[0] = 0;
        return;
    }
    if (MODE == 5) {                                         // half the rows at a time put together in the stages, then stored as rows of 16-byte pieces
        float *st = (float *)sa[0];
        #pragma unroll 1
        for (int h = 0; h < 2; ++h) {
            if (tm == h)
                #pragma unroll
                for (int i = 0; i < 16; ++i) {
                    const int m = i >> 2, rr = m * 16 + g, col = wn * 32 + (i & 3) * 8 + 2 * t; const float4 d = c[m][i & 3];
                    *(float2 *)(st + rr * 128 + (col ^ ((rr & 7) << 3))) = make_float2(bf16r(d.x, bf), bf16r(d.y, bf));
                    *(float2 *)(st + (rr + 8) * 128 + (col ^ ((rr & 7) << 3))) = make_float2(bf16r(d.z, bf), bf16r(d.w, bf));
                }
            __syncthreads();
            #pragma unroll
            for (int q = 0; q < 8; ++q) { const int n = x + 256 * q, rr = n >> 5, c4 = (n & 31) * 4, r = h * 64 + rr; if (r < T.n) *(float4 *)(y + (size_t)(T.a0 + r) * ys + wt * bR + c4) = *(const float4 *)(st + rr * 128 + (c4 ^ ((rr & 7) << 3))); }
            __syncthreads();
        }
        return;
    }
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int m = i >> 2, r = tm * 64 + m * 16 + g; float *o = y + (size_t)(T.a0 + r) * ys + wt * bR + wn * 32 + (i & 3) * 8 + 2 * t; const float4 d = c[m][i & 3];
        if (MODE == 4) { sink = sink * 31 + fbits(bf16r(d.x, bf)) + fbits(bf16r(d.y, bf)) * 3 + fbits(bf16r(d.z, bf)) * 5 + fbits(bf16r(d.w, bf)) * 7; continue; }
        if (r < T.n) *(float2 *)o = make_float2(bf16r(d.x, bf), bf16r(d.y, bf));
        if (r + 8 < T.n) *(float2 *)(o + (size_t)8 * ys) = make_float2(bf16r(d.z, bf), bf16r(d.w, bf));
    }
    if (MODE == 4 && sink == 0x9E3779B9u) y[0] = 0;
}
// k_mxfp8's rounding with the codes and scales kept: a lane has four values, a warp four groups of 32. cols: a multiple of 128.
__global__ void k_quant8(const float *x, uint8_t *code, uint32_t *scale, size_t n) {
    const size_t wx = (size_t)blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); const int lane = threadIdx.x & 31; if (wx * 128 >= n) return;
    const float4 v = ((const float4 *)x)[wx * 32 + lane];
    float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int o = 4; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const uint32_t e = mx_scale(a); const float inv = mx_inverse(e);
    const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3), hi = __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
    ((uint32_t *)code)[wx * 32 + lane] = lo | hi << 16;
    const uint32_t s = e | __shfl_down_sync(0xffffffffu, e, 8) << 8 | __shfl_down_sync(0xffffffffu, e, 16) << 16 | __shfl_down_sync(0xffffffffu, e, 24) << 24;
    if (lane == 0) scale[wx] = s;
}
// Floats as P_I16 takes them: a lane has four values, a warp four groups of 32; the groups' scales are floats. The bytes of 64
// columns lie together, the 64 upper ones and then the 64 lower, which is a stage of the product. cols: a multiple of 128.
__global__ void k_quant16(const float *x, uint8_t *code, float *scale, size_t n) {
    const size_t wx = (size_t)blockIdx.x * (blockDim.x / 32) + (threadIdx.x >> 5); const int lane = threadIdx.x & 31; if (wx * 128 >= n) return;
    const float4 v = ((const float4 *)x)[wx * 32 + lane];
    float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    for (int o = 4; o; o >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, o));
    const int e = max((int)(fbits(a) >> 23), 40) - 126 - 15;  // a < 2^(e + 15): a BF16 value's eight bits leave room for it below 32,768
    const float s = bitsf((uint32_t)(e + 127) << 23), inv = bitsf((uint32_t)(127 - e) << 23);
    const auto whole = [&](float f) { return min(max(__float2int_rn(f * inv), -32768), 32767); };
    const int q[4] = {whole(v.x), whole(v.y), whole(v.z), whole(v.w)}; uint32_t up = 0, lo = 0;
    #pragma unroll
    for (int i = 0; i < 4; ++i) { up |= (uint32_t)(q[i] >> 8 & 255) << 8 * i; lo |= (uint32_t)(q[i] & 255) << 8 * i; }
    uint32_t *const o = (uint32_t *)(code + wx * 256 + (lane >> 4) * 128) + (lane & 15); o[0] = up; o[16] = lo;
    if ((lane & 7) == 0) scale[wx * 4 + (lane >> 3)] = s;
}
// k_prod4: k_prod's P_FP4 (a routed expert's products, both of them, as HID says) with stages of 64 bytes in place of 128,
// three in turn, two copied ahead while one is worked on: the same shared memory and two blocks an SM, the copies sooner.
// Every result is summed in the same order as k_prod's (its stage of 128 is two of these, its steps of 32 in order), with
// the same scales: the same bits. Launch as k_prod<P_FP4, false, HID>.
template <bool HID>
__global__ void __launch_bounds__(256, 2) k_prod4(const PTask *tasks, const uint8_t *A, const uint32_t *as, const int *ids, int cb, float *y, int ys, int bf, uint8_t *hc = nullptr, uint8_t *hs = nullptr) {
    constexpr int NS = 3;
    __shared__ __align__(16) uint8_t sa[NS][bR * 64];
    __shared__ __align__(16) uint32_t sw[NS][bR / 8][2][32];
    __shared__ uint32_t asc[NS][bR], wsc[NS][bR];
    const PTask T = tasks[blockIdx.y]; if (!T.n) return; const int wt = blockIdx.x;
    const int x = threadIdx.x, lane = x & 31, g = lane >> 2, t = lane & 3, tm = (x >> 5) >> 2, wn = (x >> 5) & 3, nk = cb / 64, nw = cb / 128;
    uint4 iw0, iw1; uint32_t is0, is1;   // two stages' worth, named: an index known only at run time would put them in local memory
    const auto ask = [&](int k) {                            // stage k: the input's 64 bytes a row to shared memory, the weight's 32 to registers
        #pragma unroll
        for (int i = 0; i < 2; ++i) { const int n = x + 256 * i, r = n >> 2; if (r < T.n) copy16(sa[k % NS] + turned64(r, n & 3), A + (size_t)(ids ? ids[T.a0 + r] : T.a0 + r) * cb + k * 64 + (n & 3) * 16); }
        asm volatile("cp.async.commit_group;" ::);
        const uint4 w = ((const uint4 *)(T.w + (size_t)(wt * bR + (x >> 1)) * (cb / 2) + k * 32))[x & 1];
        const uint32_t z = x < bR ? (x < T.n ? as[(size_t)(ids ? ids[T.a0 + x] : T.a0 + x) * nw + (k >> 1)] : 0x7F7F7F7Fu) :
#ifdef M5_ROW2_RESIDENT
            m5_row2_scale_word(T.sc, HID ? mEH : mEL, nw, wt * bR + x - bR, k >> 1, g_row2_exceptions);
#else
            ((const uint32_t *)T.sc)[(size_t)(wt * bR + x - bR) * nw + (k >> 1)];
#endif
        if (k & 1) { iw1 = w; is1 = z; } else { iw0 = w; is0 = z; }
    };
    const auto put = [&](int k) {                            // stage k's weight and scales from registers to shared memory
        const int r = x >> 1, l = (r & 7) * 4; uint32_t(*const o)[32] = sw[k % NS][r >> 3]; const uint4 u = k & 1 ? iw1 : iw0; const uint32_t z = k & 1 ? is1 : is0;
        const uint32_t h[4] = {(u.x & 0xFFFFu) | u.z << 16, u.x >> 16 | (u.z & 0xFFFF0000u), (u.y & 0xFFFFu) | u.w << 16, u.y >> 16 | (u.w & 0xFFFF0000u)};
        #pragma unroll
        for (int j = 0; j < 4; ++j) o[x & 1][l + j] = h[j];
        if (x < bR) asc[k % NS][x] = z; else wsc[k % NS][x - bR] = z;
    };
    float4 c[4][4];
    #pragma unroll
    for (int i = 0; i < 16; ++i) c[i >> 2][i & 3] = make_float4(0, 0, 0, 0);
    const int live = (T.n - tm * 64 + 15) / 16;
    ask(0); if (nk > 1) ask(1);
    put(0); if (nk > 1) asm volatile("cp.async.wait_group 1;" ::); else asm volatile("cp.async.wait_group 0;" ::);
    __syncthreads();
    #pragma unroll 1
    for (int k = 0; k < nk; ++k) {
        if (k + 2 < nk) ask(k + 2);
        if (live > 0) {
            const int b = k % NS; uint32_t za[4], zw[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) { za[i] = asc[b][tm * 64 + i * 16 + ((lane & 1) << 3 | g)]; zw[i] = wsc[b][wn * 32 + i * 8 + g]; }
            #pragma unroll
            for (int hh = 0; hh < 2; ++hh) if ((k & 1) == hh)
                #pragma unroll
                for (int s = 0; s < 2; ++s) {
                    uint2 w4[4];
                    #pragma unroll
                    for (int r = 0; r < 4; ++r) { const uint32_t u = sw[b][wn * 4 + r][s][lane]; w4[r] = make_uint2(fp4_bytes(u & 0xFFFFu), fp4_bytes(u >> 16)); }
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) if (m < live) {
                        const unsigned at = sh_addr(sa[b] + turned64(tm * 64 + m * 16 + (lane & 15), 2 * s + (lane >> 4))); uint4 a;
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(at));
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) mx_step(c[m][r], a, w4[r], za[m], zw[r], 2 * hh + s, true);
                    }
                }
        }
        if (k + 1 < nk) {                                    // stage k + 1 ready: its weight put down, its copies waited for (k + 2's may fly on)
            put(k + 1);
            if (k + 2 < nk) asm volatile("cp.async.wait_group 1;" ::); else asm volatile("cp.async.wait_group 0;" ::);
        }
        __syncthreads();
    }
    if constexpr (HID) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int m = i >> 1, r = tm * 64 + m * 16 + g + 8 * (i & 1); float v[8], top = 0;
            #pragma unroll
            for (int j = 0; j < 8; ++j) { const float4 d = c[m][j >> 1]; const float u = i & 1 ? (j & 1 ? d.w : d.z) : (j & 1 ? d.y : d.x), z = fmaxf(clampc * m5_tanh(u / clampc), 0.0f); v[j] = bf16r(z * z, bf); top = fmaxf(top, v[j]); }
            top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 1)); top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, 2));
            const uint32_t e = mx_scale(top); const float inv = mx_inverse(e); if (r >= T.n) continue;
            const size_t at = (size_t)(T.a0 + r) * ys + wt * bR + wn * 32;
            #pragma unroll
            for (int j = 0; j < 4; ++j) *(uint16_t *)(hc + at + 8 * j + 2 * t) = __nv_cvt_float2_to_fp8x2(make_float2(v[2 * j] * inv, v[2 * j + 1] * inv), __NV_SATFINITE, __NV_E4M3);
            if (t == 0) hs[at / 32] = (uint8_t)e;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int m = i >> 2, r = tm * 64 + m * 16 + g; float *o = y + (size_t)(T.a0 + r) * ys + wt * bR + wn * 32 + (i & 3) * 8 + 2 * t; const float4 d = c[m][i & 3];
            if (r < T.n) *(float2 *)o = make_float2(bf16r(d.x, bf), bf16r(d.y, bf));
            if (r + 8 < T.n) *(float2 *)(o + (size_t)8 * ys) = make_float2(bf16r(d.z, bf), bf16r(d.w, bf));
        }
    }
}
