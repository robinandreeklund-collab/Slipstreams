// The DFlash2 block drafter of Qwen4-35B-A3B (tools/pack_dflash.py packs it). It is not a language model of its
// own: it shares the target's embedding and head, reads the target's hidden states at five layers, and fills a
// block of D_BLOCK positions in ONE pass - position 0 carries the token the target has settled, the rest carry
// <|MASK|> - so a round of speculation costs one small forward pass rather than one a guessed token.
//
// The block's positions are the engine's eight streams, which is why every product here is the engine's own mm.
//
// What it does, after the reference implementations (vLLM's qwen3_dflash2.py, ollama's mlxrunner/model/dflash):
//   the context   EVERY position the target has read gives one key and one value a layer: its five taps side by
//                 side through fc [H][TAPN * H], normed by hidden_norm, then that layer's k and v projections, the
//                 key normed a head and rotated to its position. The drafter reads no token of the text but the
//                 anchor; the text is those keys and values. (absorb)
//   the taps      "after layer t" of a target whose residual is four streams wide is the mixed, H-wide vector
//                 ENTERING layer t + 1, which is what the engine's k4_tap copies.
//   the block     causal: the anchor at the next position, masks after it, each reading the context and the block
//                 up to itself. A mask's output is the token AT its position; the anchor's output is not used.
//   the convs     Conv(x)_p = k[0] . x_p + k[1] . x_{p-1} inside the block, one before and one after each sublayer;
//                 the kernel is base_kernel [2 places][2 taps][H] plus kernel_projection(normed input), one
//                 correction a group of sixteen channels.
//   the selector  the sixteen best tokens a position, then a greedy walk: a candidate's score is its logit plus
//                 sum_r predecessor[previous][r] * (W hidden)[r] * successor[candidate][r].
// The engine verifies the block against the target exactly, so a wrong guess costs a column and never an answer.
#pragma once
#ifdef D_H

namespace q4 {

#ifndef D_NSPL
#define D_NSPL 4
#endif
static constexpr int dH = D_H, dI = D_I, dL = D_LAYERS, dQH = D_QH, dKVH = D_KVH, dHD = D_HD;
static constexpr int dR = D_R, dTOPK = D_TOPK, dBLOCK = D_BLOCK, dTAPN = D_TAPN, dCG = D_CGROUP;
static constexpr int dWIN = 2048, dMAXC = dWIN + 64;                 // the sliding window, and the ring its keys and values live in:
                                                                // position p at p % dMAXC, so a text never outgrows it
static_assert(dMAXC >= dWIN + 64, "the ring holds the window and what a launch writes ahead of it");
// Several sequences may draft in one round (the server's lanes). A batch is then dBLOCK positions for each of them, one
// after the other, and posd holds where each block sits and, dNL further on, whose context it reads.
static constexpr int dNL = 32;                               // at most 64: Q4Engine::lpar (q4.cu)
static constexpr int dSPL = dH / 256, dNSPL = D_NSPL;                    // blocks a position in the elementwise kernels
static constexpr int dKV = dKVH * dHD, dQKV = dH + 2 * dKV, dCW = 2 * 2 * (dH / dCG);

// RMSNorm of one position's hidden, times a weight.
__global__ void d_norm(const float *x, const float *w, float *y, int n) { PDL_WAIT();
    __shared__ float sh[32];
    const int b = blockIdx.x; const float *p = x + (size_t)b * dH;
    float a = 0;
    for (int i = threadIdx.x; i < dH; i += blockDim.x) a += p[i] * p[i];
    for (int d = 16; d; d >>= 1) a += __shfl_xor_sync(0xffffffffu, a, d);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x < 32) {
        a = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.0f;
        for (int d = 16; d; d >>= 1) a += __shfl_xor_sync(0xffffffffu, a, d);
        if (threadIdx.x == 0) sh[0] = rsqrtf(a / dH + (float)D_EPS);
    }
    __syncthreads();
    const float g = sh[0];                                   // every block of a position sums the whole row, in the same
    const int sl = dH / gridDim.y, i0 = blockIdx.y * sl;     // order, and writes its gridDim.y-th of it
    for (int i = i0 + threadIdx.x; i < i0 + sl; i += blockDim.x) y[(size_t)b * dH + i] = p[i] * g * w[i];
}

// The shared embedding of the block's tokens (the target's table, bf16, the same width).
__global__ void d_embed(const uint16_t *embed, const int *tok, float *hd) { PDL_WAIT();
    const int b = blockIdx.x; const uint16_t *e = embed + (size_t)tok[b] * dH;
    for (int i = threadIdx.x; i < dH; i += blockDim.x) hd[(size_t)b * dH + i] = bf16v(e[i]);
}

// Per-head RMSNorm of q and k, then the rotation. qkv is [block][dQKV]: q, then k, then v.
__global__ void d_rope(float *qkv, const float *qn, const float *kn, const int *pos0, int blk, int rotp) { PDL_WAIT();
    const int b = blockIdx.x / (dQH + dKVH), h = blockIdx.x % (dQH + dKVH);
    const bool isq = h < dQH;
    float *v = qkv + (size_t)b * dQKV + (isq ? (size_t)h * dHD : (size_t)dH + (size_t)(h - dQH) * dHD);
    const float *w = isq ? qn : kn;
    __shared__ float sh[32];
    float a = 0;
    for (int i = threadIdx.x; i < dHD; i += blockDim.x) a += v[i] * v[i];
    for (int d = 16; d; d >>= 1) a += __shfl_xor_sync(0xffffffffu, a, d);
    if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = a;
    __syncthreads();
    if (threadIdx.x < 32) {
        a = threadIdx.x < (blockDim.x >> 5) ? sh[threadIdx.x] : 0.0f;
        for (int d = 16; d; d >>= 1) a += __shfl_xor_sync(0xffffffffu, a, d);
        if (threadIdx.x == 0) sh[0] = rsqrtf(a / dHD + (float)D_EPS);
    }
    __syncthreads();
    const float g = sh[0];
    for (int i = threadIdx.x; i < dHD; i += blockDim.x) v[i] *= g * w[i];
    __syncthreads();
    const int p = pos0[b / dBLOCK] + b % dBLOCK;               // the block's absolute positions
    for (int i = threadIdx.x; i < dHD / 2; i += blockDim.x) {
        const float f = __powf((float)D_THETA, -2.0f * i / (float)dHD), c = __cosf(p * f), sn = __sinf(p * f);
        const int j0 = rotp ? 2 * i : i, j1 = rotp ? 2 * i + 1 : i + dHD / 2;   // halves, or adjacent pairs
        const float a0 = v[j0], a1 = v[j1];
        v[j0] = a0 * c - a1 * sn; v[j1] = a0 * sn + a1 * c;
    }
}

// One context position a column: the key (normed a head, rotated to its position) and the value of one layer,
// from the target's fused taps. This is the drafter's whole view of the text - it reads no token but the anchor.
__global__ void d_ctx(const float *qkv, const float *kn, float *K, float *V, const int *ctl, const int *lane) { PDL_WAIT();
    const int pos0 = ctl[0], ncols = ctl[1];
    const int b = blockIdx.x / dKVH, h = blockIdx.x % dKVH, i = threadIdx.x;   // blockDim == dHD
    if (b >= ncols) return;
    const float *k = qkv + (size_t)b * dQKV + dH + (size_t)h * dHD, *v = k + dKV;
    __shared__ float sh[32]; __shared__ float kk[dHD];
    float a = k[i] * k[i];
    for (int d = 16; d; d >>= 1) a += __shfl_xor_sync(0xffffffffu, a, d);
    if ((i & 31) == 0) sh[i >> 5] = a;
    __syncthreads();
    if (i == 0) { float t = 0; for (int w = 0; w < dHD / 32; ++w) t += sh[w]; sh[0] = rsqrtf(t / dHD + (float)D_EPS); }
    __syncthreads();
    kk[i] = k[i] * sh[0] * kn[i];
    __syncthreads();
    const size_t o = ((size_t)*lane * dMAXC + (unsigned)(pos0 + b) % (unsigned)dMAXC) * dKV + (size_t)h * dHD;
    if (i < dHD / 2) {
        const float f = __powf((float)D_THETA, -2.0f * i / (float)dHD), c = __cosf((pos0 + b) * f), sn = __sinf((pos0 + b) * f);
        K[o + i] = kk[i] * c - kk[i + dHD / 2] * sn; K[o + i + dHD / 2] = kk[i] * sn + kk[i + dHD / 2] * c;
    }
    V[o + i] = v[i];
}

// The same for every column of a launch, each into the context of its sequence's lane (-1: of none).
// A launch of T columns, more than the N rows there are: row b is of the one column b, b + N, .. still in sight (k4_tap).
__global__ void d_ctx_m(const float *qkv, const float *kn, float *K, float *V, const Col *cc, const int *lane, int N, int T) { PDL_WAIT();
    const int b = blockIdx.x / dKVH, h = blockIdx.x % dKVH, i = threadIdx.x;   // blockDim == dHD
    int c = b; while (c < T && lane[c] < 0) c += N;
    if (c >= T) return;
    const int ln = lane[c], at = cc[c].pos;
    const float *k = qkv + (size_t)b * dQKV + dH + (size_t)h * dHD, *v = k + dKV;
    __shared__ float sh[32]; __shared__ float kk[dHD];
    float a = k[i] * k[i];
    for (int d = 16; d; d >>= 1) a += __shfl_xor_sync(0xffffffffu, a, d);
    if ((i & 31) == 0) sh[i >> 5] = a;
    __syncthreads();
    if (i == 0) { float t = 0; for (int w = 0; w < dHD / 32; ++w) t += sh[w]; sh[0] = rsqrtf(t / dHD + (float)D_EPS); }
    __syncthreads();
    kk[i] = k[i] * sh[0] * kn[i];
    __syncthreads();
    const size_t o = ((size_t)ln * dMAXC + (unsigned)at % (unsigned)dMAXC) * dKV + (size_t)h * dHD;
    if (i < dHD / 2) {
        const float f = __powf((float)D_THETA, -2.0f * i / (float)dHD), c = __cosf(at * f), sn = __sinf(at * f);
        K[o + i] = kk[i] * c - kk[i + dHD / 2] * sn; K[o + i + dHD / 2] = kk[i] * sn + kk[i + dHD / 2] * c;
    }
    V[o + i] = v[i];
}

// The same attention in blocks of keys (the target's k4_attn_part and k4_attn_comb, for the same reason: d_attn
// below reads the context one key at a time in every thread, so a proposal grew with the position). A block takes
// dAK context keys of one key head, or the block's own keys (block dANC), with the eight query heads that read them:
// scores, a softmax around the block's own maximum, its share of the value sum. d_attn_comb adds the blocks.
// W: [block position][key head][blocks of keys][query head of it][dHD]; MS: the same down to the query head, {max, sum}.
static constexpr int dAK = 32, dANC = dWIN / dAK, dAHK = dQH / dKVH;
static_assert(dHD == 128 && dAHK == 8 && dBLOCK <= dAK, "a lane holds four values of a key and lanes 0..7 the eight query heads");
__global__ void d_attn_part(const float *qkv, const float *K, const float *V, float *W, float *MS, const int *nctxp) { PDL_WAIT();
    __shared__ float sco[dAHK][dAK];
    const int b = blockIdx.x / (dKVH * (dANC + 1)), bq = b / dBLOCK, bl = b % dBLOCK, kvh = blockIdx.x / (dANC + 1) % dKVH, c = blockIdx.x % (dANC + 1);
    const int nctx = nctxp[bq], c0 = nctx > dWIN ? nctx - dWIN : 0, nc = nctx - c0;
    K += (size_t)nctxp[dNL + bq] * dMAXC * dKV; V += (size_t)nctxp[dNL + bq] * dMAXC * dKV;
    const bool own = c == dANC;
    const int nk = own ? bl + 1 : nc - c * dAK;               // keys of this block that exist
    if (nk <= 0) return;
    const int lane = threadIdx.x & 31, w = threadIdx.x >> 5, d = threadIdx.x;
    float q[dAHK][4];
    #pragma unroll
    for (int h = 0; h < dAHK; ++h) {
        const float4 a = *(const float4 *)(qkv + (size_t)b * dQKV + (size_t)(kvh * dAHK + h) * dHD + 4 * lane);
        q[h][0] = a.x; q[h][1] = a.y; q[h][2] = a.z; q[h][3] = a.w;
    }
    float4 kk[8];                                            // the eight keys of this warp, all loads out before any is used
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int j = w + 4 * g;
        const float *k = own ? qkv + (size_t)(bq * dBLOCK + min(j, dBLOCK - 1)) * dQKV + dH + (size_t)kvh * dHD
                             : K + (size_t)((unsigned)(c0 + c * dAK + j) % (unsigned)dMAXC) * dKV + (size_t)kvh * dHD;
        kk[g] = *(const float4 *)(k + 4 * lane);
    }
    const float scale = rsqrtf((float)dHD);
    #pragma unroll
    for (int g = 0; g < 8; ++g) {
        float mine = 0;
        #pragma unroll
        for (int h = 0; h < dAHK; ++h) {
            float v = kk[g].x * q[h][0];
            v = fmaf(kk[g].y, q[h][1], v); v = fmaf(kk[g].z, q[h][2], v); v = fmaf(kk[g].w, q[h][3], v);
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
            if (lane == h) mine = v;
        }
        if (lane < dAHK) sco[lane][w + 4 * g] = w + 4 * g < nk ? mine * scale : -INFINITY;
    }
    __syncthreads();
    if (w == 0) {
        float mxs[dAHK], sms[dAHK];
        #pragma unroll
        for (int h = 0; h < dAHK; ++h) {
            const float sv = sco[h][lane];
            float mx = sv;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
            const float pr = sv == -INFINITY ? 0.0f : __expf(sv - mx);
            float sm = pr;
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) sm += __shfl_xor_sync(0xffffffffu, sm, o);
            sco[h][lane] = pr; mxs[h] = mx; sms[h] = sm;
        }
        if (lane < dAHK) {
            float *ms = MS + ((((size_t)b * dKVH + kvh) * (dANC + 1) + c) * dAHK + lane) * 2;
            float m = mxs[0], z = sms[0];
            #pragma unroll
            for (int h = 1; h < dAHK; ++h) if (lane == h) { m = mxs[h]; z = sms[h]; }
            ms[0] = m; ms[1] = z;
        }
    }
    __syncthreads();
    float acc[dAHK] = {};
    #pragma unroll
    for (int j0 = 0; j0 < dAK; j0 += 8) {
        float v[8];
        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int j = j0 + u;
            v[u] = own ? qkv[(size_t)(bq * dBLOCK + min(j, dBLOCK - 1)) * dQKV + dH + dKV + (size_t)kvh * dHD + d]
                       : V[(size_t)((unsigned)(c0 + c * dAK + j) % (unsigned)dMAXC) * dKV + (size_t)kvh * dHD + d];
        }
        #pragma unroll
        for (int u = 0; u < 8; ++u)
            #pragma unroll
            for (int h = 0; h < dAHK; ++h) acc[h] = fmaf(sco[h][j0 + u], v[u], acc[h]);
    }
    float *wp = W + ((((size_t)b * dKVH + kvh) * (dANC + 1) + c) * dAHK) * dHD + d;
    #pragma unroll
    for (int h = 0; h < dAHK; ++h) wp[(size_t)h * dHD] = acc[h];
}
__global__ void d_attn_comb(const float *W, const float *MS, float *out, const int *nctxp) { PDL_WAIT();
    __shared__ float wsh[dANC + 1], red[dHD / 32];
    const int b = blockIdx.x / dQH, nctx = nctxp[b / dBLOCK], nc = nctx > dWIN ? dWIN : nctx, nb = (nc + dAK - 1) / dAK;   // blocks of context keys in use
    const int hq = blockIdx.x % dQH, kvh = hq / dAHK, h = hq % dAHK, d = threadIdx.x, lane = d & 31;
    const float *ms = MS + ((((size_t)b * dKVH + kvh) * (dANC + 1)) * dAHK + h) * 2;
    const float *wv = W + ((((size_t)b * dKVH + kvh) * (dANC + 1)) * dAHK + h) * dHD + d;
    // thread i takes block i of the context; thread dHD - 1 the block's own keys (dANC + 1 <= dHD)
    const int mine = d < nb ? d : d == dHD - 1 ? dANC : -1;
    float mx = mine >= 0 ? ms[(size_t)mine * dAHK * 2] : -INFINITY;
    const float m0 = mx;
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
    if (lane == 0) red[d >> 5] = mx;
    __syncthreads();
    mx = red[0];
    #pragma unroll
    for (int i = 1; i < dHD / 32; ++i) mx = fmaxf(mx, red[i]);
    __syncthreads();
    float part = 0;
    if (mine >= 0) { const float wgt = __expf(m0 - mx); wsh[mine] = wgt; part = wgt * ms[(size_t)mine * dAHK * 2 + 1]; }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) part += __shfl_xor_sync(0xffffffffu, part, o);
    if (lane == 0) red[d >> 5] = part;
    __syncthreads();
    float sum = 0;
    #pragma unroll
    for (int i = 0; i < dHD / 32; ++i) sum += red[i];
    float acc = wsh[dANC] * wv[(size_t)dANC * dAHK * dHD];
    #pragma unroll 8
    for (int c = 0; c < nb; ++c) acc = fmaf(wsh[c], wv[(size_t)c * dAHK * dHD], acc);
    out[(size_t)b * dH + (size_t)hq * dHD + d] = acc / sum;
}
// Causal: block position b reads the context (the last dWIN positions) and the block up to itself.
__global__ void d_attn(const float *qkv, const float *K, const float *V, float *out, const int *nctxp) { PDL_WAIT();
    const int nctx = *nctxp;
    const int b = blockIdx.x / dQH, h = blockIdx.x % dQH, kvh = h / (dQH / dKVH), t = threadIdx.x;   // blockDim == dHD
    const float *q = qkv + (size_t)b * dQKV + (size_t)h * dHD;
    __shared__ float sc[dWIN + dBLOCK]; __shared__ float red[dHD]; __shared__ float one;
    const int c0 = nctx > dWIN ? nctx - dWIN : 0, nc = nctx - c0, nk = nc + b + 1;
    float m = -1e30f;
    for (int j = t; j < nk; j += blockDim.x) {
        const float *k = j < nc ? K + (size_t)((unsigned)(c0 + j) % (unsigned)dMAXC) * dKV + (size_t)kvh * dHD
                                : qkv + (size_t)(j - nc) * dQKV + dH + (size_t)kvh * dHD;
        float a = 0;
        for (int i = 0; i < dHD; ++i) a += q[i] * k[i];
        a *= rsqrtf((float)dHD); sc[j] = a; m = fmaxf(m, a);
    }
    red[t] = m; __syncthreads();
    if (t == 0) { float x = -1e30f; for (int i = 0; i < dHD; ++i) x = fmaxf(x, red[i]); one = x; }
    __syncthreads();
    m = one; float sum = 0;
    for (int j = t; j < nk; j += blockDim.x) { sc[j] = __expf(sc[j] - m); sum += sc[j]; }
    __syncthreads();
    red[t] = sum; __syncthreads();
    if (t == 0) { float x = 0; for (int i = 0; i < dHD; ++i) x += red[i]; one = 1.0f / x; }
    __syncthreads();
    float a = 0;
    for (int j = 0; j < nk; ++j)
        a += sc[j] * (j < nc ? V[(size_t)((unsigned)(c0 + j) % (unsigned)dMAXC) * dKV + (size_t)kvh * dHD + t]
                             : qkv[(size_t)(j - nc) * dQKV + dH + dKV + (size_t)kvh * dHD + t]);
    out[(size_t)b * dH + (size_t)h * dHD + t] = a * one;
}

// Conv(x)_p = k[0] . x_p + k[1] . x_{p-1}, the kernel being the base plus one correction a group of channels.
// Position 0 has no predecessor inside the block; it is given zero, which the description leaves open.
// A position's dH values over gridDim.y blocks (elementwise, so any split is the same floats): eight blocks for a
// round's eight positions left the card idle, 3.5 us a launch. ADD: y += the result (the residual add, fused).
template <bool ADD = false>
__global__ void d_conv(const float *x, const float *base, const float *corr, float *y, int place) { PDL_WAIT();
    const int b = blockIdx.x;                                  // written to its own buffer: positions share no block
    const float *bk = base + (size_t)place * 2 * dH;
    const int sl = dH / gridDim.y, i0 = blockIdx.y * sl;
    for (int i = i0 + threadIdx.x; i < i0 + sl; i += blockDim.x) {
        const int g = i / dCG;
        const float k0 = bk[i] + corr[(size_t)b * dCW + ((size_t)place * 2 + 0) * (dH / dCG) + g];
        const float k1 = bk[dH + i] + corr[(size_t)b * dCW + ((size_t)place * 2 + 1) * (dH / dCG) + g];
        const float prv = b % dBLOCK ? x[(size_t)(b - 1) * dH + i] : 0.0f;
        const float r = k0 * x[(size_t)b * dH + i] + k1 * prv;
        if (ADD) y[(size_t)b * dH + i] += r; else y[(size_t)b * dH + i] = r;
    }
}

// The dTOPK largest logits of each position, in two passes over the vocabulary instead of one a candidate. First
// every thread's own largest; the dTOPK-th largest of those is a floor no candidate can be under (that many values
// are already at or above it). Then everything at or above the floor - a few dozen values - is gathered and ranked.
// Ties are broken by the lower token, as an argmax a candidate would.
static constexpr int dGATH = 512;
__global__ void d_topk(const float *logits, int *cand, float *una) { PDL_WAIT();
    const int b = blockIdx.x, t = threadIdx.x, nt = blockDim.x; const float *p = logits + (size_t)b * nV;
    __shared__ float mx[1024]; __shared__ float gv[dGATH]; __shared__ int gi[dGATH]; __shared__ int cnt; __shared__ float floorv;
    float m = -3.0e38f;
    for (int i = t; i < nV; i += nt) m = fmaxf(m, p[i]);
    mx[t] = m; if (t == 0) cnt = 0;
    __syncthreads();
    int above = 0;
    for (int i = 0; i < nt; ++i) above += (mx[i] > m) || (mx[i] == m && i < t);
    if (above == dTOPK - 1) floorv = m;                       // exactly one thread has this rank
    __syncthreads();
    const float f = floorv;
    for (int i = t; i < nV; i += nt) {
        const float v = p[i];
        if (v >= f) { const int at = atomicAdd(&cnt, 1); if (at < dGATH) { gv[at] = v; gi[at] = i; } }
    }
    __syncthreads();
    const int n = min(cnt, dGATH);
    for (int j = t; j < n; j += nt) {
        int r = 0;
        for (int i = 0; i < n; ++i) r += (gv[i] > gv[j]) || (gv[i] == gv[j] && gi[i] < gi[j]);
        if (r < dTOPK) { cand[b * dTOPK + r] = gi[j]; una[b * dTOPK + r] = gv[j]; }
    }
}

// The same from the head's TOP epilogue: the best row of every set of sixteen rows, so 15,520 values a position and
// not 248,320, and no logit written. A candidate that shares its set with a better one is not seen (the set keeps
// one row); the best is always there. A proposal is a guess either way - the target decides what is kept.
// The floor is the dTOPK-th largest value itself, found by a radix select over the values' order-preserving bits:
// four passes of a 256-bin histogram, each narrowing the prefix by a byte. Every thread counting its rank among the
// 1,024 thread maxima (the floor before) was 1,024 reads of shared memory a thread, 21 us of a 0.54 ms round. What is
// gathered is then the values at or above the dTOPK-th, and the ranking below is the same, so the same candidates.
__device__ __forceinline__ unsigned d_okey(float v) { const unsigned u = __float_as_uint(v); return u & 0x80000000u ? ~u : u | 0x80000000u; }
__global__ void __launch_bounds__(1024) d_topk_t(const Top *tops, int stride, int *cand, float *una, int nset) { PDL_WAIT();
    const int b = blockIdx.x, t = threadIdx.x, nt = blockDim.x; const Top *p = tops + (size_t)b * stride;
    __shared__ float gv[dGATH]; __shared__ int gi[dGATH]; __shared__ int cnt; __shared__ unsigned hist[256], pre_s; __shared__ int k_s;
    constexpr int PER = (nV / 16 + 1023) / 1024;             // values a thread: every set of the head at most
    unsigned key[PER];
    #pragma unroll
    for (int j = 0; j < PER; ++j) { const int i = t + j * nt; key[j] = i < nset ? d_okey(p[i].v) : 0u; }
    if (t == 0) cnt = 0;
    unsigned pre = 0, mask = 0; int k = dTOPK;               // the k-th largest key among those with this prefix
    #pragma unroll 1
    for (int sh = 24; sh >= 0; sh -= 8) {
        for (int i = t; i < 256; i += nt) hist[i] = 0;
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < PER; ++j) if (t + j * nt < nset && (key[j] & mask) == pre) atomicAdd(&hist[(key[j] >> sh) & 255], 1u);
        __syncthreads();
        if (t < 32) {                                        // lane l: bins 255 - 8 l down to 248 - 8 l
            unsigned c[8], sum = 0;
            #pragma unroll
            for (int q = 0; q < 8; ++q) { c[q] = hist[255 - 8 * t - q]; sum += c[q]; }
            unsigned inc = sum;
            #pragma unroll
            for (int d = 1; d < 32; d <<= 1) { const unsigned u = __shfl_up_sync(0xffffffffu, inc, d); if (t >= d) inc += u; }
            const unsigned exc = inc - sum;
            if (exc < (unsigned)k && (unsigned)k <= inc) {
                unsigned acc = exc; int bin = 255 - 8 * t - 7;
                #pragma unroll
                for (int q = 0; q < 8; ++q) if (acc + c[q] >= (unsigned)k) { bin = 255 - 8 * t - q; break; } else acc += c[q];
                pre_s = pre | ((unsigned)bin << sh); k_s = k - (int)acc;
            }
        }
        __syncthreads();
        pre = pre_s; k = k_s; mask |= 255u << sh;
    }
    #pragma unroll
    for (int j = 0; j < PER; ++j) {
        const int i = t + j * nt;
        if (i < nset && key[j] >= pre) { const Top e = p[i]; const int at = atomicAdd(&cnt, 1); if (at < dGATH) { gv[at] = e.v; gi[at] = e.i; } }
    }
    __syncthreads();
    const int n = min(cnt, dGATH);
    for (int j = t; j < n; j += nt) {
        int r = 0;
        for (int i = 0; i < n; ++i) r += (gv[i] > gv[j]) || (gv[i] == gv[j] && gi[i] < gi[j]);
        if (r < dTOPK) { cand[b * dTOPK + r] = gi[j]; una[b * dTOPK + r] = gv[j]; }
    }
}

// THE ROUND WITHOUT THE HOST IN IT. What the target accepted is decided where its picks are: a guess holds while the
// pick before it is that guess, the first pick after is the target's own and the next block's anchor, and the block
// sits behind the accepted positions. The host reads the same picks afterwards and counts the same way.
// ctl: [0] the launch's first position, [1] its columns, [2] how many guesses may hold, [3..] the columns' tokens.
// The sets of the tokens the context has read join the hot ones (D_HOT): a reply repeats its prompt's names, which a
// corpus does not know. ctl[1] tokens from tok; a set not yet listed takes the next free slot of the list's tail.
// The list's tail is a ring: past cap the set that came first leaves, so it holds the latest ones.
__device__ __forceinline__ void hot_put(int st, int *mark, int *list, int *cnt, int cap) {
    const int p = (int)((unsigned)atomicAdd(cnt, 1) % (unsigned)cap), old = atomicExch(&list[p], st);
    if (old >= 0) mark[old] = 0;
}
__global__ void d_hotadd(const int *tok, const int *ctl, int *mark, int *list, int *cnt, int cap) { PDL_WAIT();
    for (int i = threadIdx.x; i < ctl[1]; i += blockDim.x) {
        const int st = tok[i] / 16;
        if (st >= 0 && st < nV / 16 && atomicExch(&mark[st], 1) == 0) hot_put(st, mark, list, cnt, cap);
    }
}
__global__ void d_hotadd_m(const int *tok, const int *lane, int n, int *mark, int *list, int *cnt, int cap) { PDL_WAIT();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        if (lane[i] == -1) continue;
        const int st = tok[i] / 16;
        if (st >= 0 && st < nV / 16 && atomicExch(&mark[st], 1) == 0) hot_put(st, mark, list, cnt, cap);
    }
}
// A round of several lanes. Each has a place in the batch: its lane, the position and column of its first token in the
// launch, how many guesses follow it (-1: none of it is decoded yet, and tok[0] is the token its prompt ends with).
struct DRound { int lane[dNL], pos[dNL], col[dNL], k[dNL], tok[dNL][dBLOCK]; };
__global__ void d_accept_m(const DRound *hr, const int *cpick, int *tok, int *posd, int Q) { PDL_WAIT();
    const int q = threadIdx.x; if (q >= Q) return;
    const int kmax = hr->k[q], c0 = hr->col[q]; int k = 0;
    if (kmax >= 0) while (k < kmax && cpick[c0 + k] == hr->tok[q][1 + k]) ++k;
    tok[q * dBLOCK] = kmax >= 0 ? cpick[c0 + k] : hr->tok[q][0];
    for (int i = 1; i < dBLOCK; ++i) tok[q * dBLOCK + i] = D_MASK;
    posd[q] = hr->pos[q] + (kmax >= 0 ? k + 1 : 0); posd[dNL + q] = hr->lane[q];
}
// A graph's host lists and results through mapped memory, not copy nodes: a copy node hands the graph to the copy
// engine and back, 20 to 55 us each way where these are a kernel of a few. They read and write when they run, as the
// copies did. In: n ints of the host's list into dst, or (pos set) the block's tokens and its position.
__global__ void d_hin(const int *src, int *dst, int n, int *posd) { PDL_WAIT();
    if (posd) { if (threadIdx.x < dBLOCK) dst[threadIdx.x] = src[threadIdx.x]; if (threadIdx.x == 0) posd[0] = src[dBLOCK]; return; }
    for (int i = threadIdx.x; i < n; i += blockDim.x) dst[i] = src[i];
}
__global__ void d_hout(const int *pick, const float *conf, int *hp, float *hc, int n) { PDL_WAIT();
    if (threadIdx.x < n) { hp[threadIdx.x] = pick[threadIdx.x]; if (conf) hc[threadIdx.x] = conf[threadIdx.x]; }
}
__global__ void d_accept(const int *cpick, const int *ctl, int *tok, int *posd) { PDL_WAIT();
    if (threadIdx.x) return;
    int k = 0; while (k < ctl[2] && cpick[k] == ctl[3 + 1 + k]) ++k;
    tok[0] = cpick[k]; for (int i = 1; i < dBLOCK; ++i) tok[i] = D_MASK;
    posd[0] = ctl[0] + k + 1;
}

// The selector's walk. A candidate's score is its logit plus how well it follows the token chosen before it:
// sum over the rank of predecessor[prev] * hidden * successor[candidate]. Greedy, a position after the other, which
// is what makes the block a sentence instead of eight separate best guesses. One block of dR threads.
__global__ void d_walk(const int *cand, const float *una, const float *hp, const uint16_t *pred, const uint16_t *succ,
                       const int *tok, int *pick, float *conf, int blk) { PDL_WAIT();
    __shared__ float part[dTOPK][dR / 32]; __shared__ int prev;
    const int t = threadIdx.x;
    if (t == 0) { prev = tok[0]; pick[0] = tok[0]; }
    __syncthreads();
    for (int p = 1; p < blk; ++p) {
        const float ph = bf16v(pred[(size_t)prev * dR + t]) * hp[(size_t)p * dR + t];
        for (int c = 0; c < dTOPK; ++c) {
            float a = ph * bf16v(succ[(size_t)cand[p * dTOPK + c] * dR + t]);
            for (int d = 16; d; d >>= 1) a += __shfl_xor_sync(0xffffffffu, a, d);
            if ((t & 31) == 0) part[c][t >> 5] = a;
        }
        __syncthreads();
        if (t == 0) {
            float bv = -3.0e38f, sc[dTOPK]; int bc = 0;
            for (int c = 0; c < dTOPK; ++c) {
                float a = una[p * dTOPK + c];
                for (int w = 0; w < dR / 32; ++w) a += part[c][w];
                sc[c] = a; if (a > bv) { bv = a; bc = c; }
            }
            float z = 0; for (int c = 0; c < dTOPK; ++c) z += __expf(sc[c] - bv);
            conf[p] = 1.0f / z;                               // the pick's share among the candidates: how sure the walk is
            prev = cand[p * dTOPK + bc]; pick[p] = prev;
        }
        __syncthreads();
    }
}

// The walk in two kernels. Its scores depend on the token before only through which of that position's dTOPK
// candidates it was, so every score the walk could ask for - each position, each candidate before it, each candidate
// - is computed at once, one block per (position, candidate before), with the walk's own arithmetic in its order.
// The walk itself is then a table lookup a position in one warp. The single block did seven positions in a row,
// each a round trip for the predecessor row and sixteen for the successor rows: 13.5 us of a round.
// sc: [position][candidate before][candidate]; at position 1 only row 0 (the token before is the settled one).
__global__ void d_wscore(const int *cand, const float *una, const float *hp, const uint16_t *pred, const uint16_t *succ,
                         const int *tok, float *sc) {
    __shared__ float part[dTOPK][dR / 32];
    const int bq = blockIdx.x / ((dBLOCK - 1) * dTOPK);       // whose block of the batch
    cand += bq * dBLOCK * dTOPK; una += bq * dBLOCK * dTOPK; hp += (size_t)bq * dBLOCK * dR; tok += bq * dBLOCK; sc += (size_t)bq * dBLOCK * dTOPK * dTOPK;
    const int p = 1 + blockIdx.x / dTOPK % (dBLOCK - 1), cp = blockIdx.x % dTOPK, t = threadIdx.x;
    if (p == 1 && cp) { PDL_WAIT(); return; }
    const float hv = hp[(size_t)p * dR + t];                 // the selector's projection: from the kernel two back
    PDL_WAIT();
    const int prev = p == 1 ? tok[0] : cand[(p - 1) * dTOPK + cp];
    const float ph = bf16v(pred[(size_t)prev * dR + t]) * hv;
    float sv[dTOPK];
    #pragma unroll
    for (int c = 0; c < dTOPK; ++c) sv[c] = bf16v(succ[(size_t)cand[p * dTOPK + c] * dR + t]);
    #pragma unroll
    for (int c = 0; c < dTOPK; ++c) {
        float a = ph * sv[c];
        for (int d = 16; d; d >>= 1) a += __shfl_xor_sync(0xffffffffu, a, d);
        if ((t & 31) == 0) part[c][t >> 5] = a;
    }
    __syncthreads();
    if (t < dTOPK) {
        float a = una[p * dTOPK + t];
        for (int w = 0; w < dR / 32; ++w) a += part[t][w];
        sc[((size_t)p * dTOPK + cp) * dTOPK + t] = a;
    }
}
__global__ void d_walk2(const int *cand, const float *sc, const int *tok, int *pick, float *conf, int blk) { PDL_WAIT();
    __shared__ float s[dBLOCK * dTOPK * dTOPK];
    const int bq = blockIdx.x;                               // whose block of the batch
    cand += bq * dBLOCK * dTOPK; sc += (size_t)bq * dBLOCK * dTOPK * dTOPK; tok += bq * dBLOCK; pick += bq * dBLOCK; conf += bq * dBLOCK;
    // The table into shared memory by a block of 256 threads, all loads out before any store: a warp alone, a load
    // waited for a time, was 8.7 us.
    constexpr int TN = dBLOCK * dTOPK * dTOPK / 256;
    float v8[TN];
    #pragma unroll
    for (int j = 0; j < TN; ++j) { const int i = threadIdx.x + 256 * j; v8[j] = i >= dTOPK * dTOPK && i < blk * dTOPK * dTOPK ? sc[i] : 0.0f; }
    #pragma unroll
    for (int j = 0; j < TN; ++j) s[threadIdx.x + 256 * j] = v8[j];
    __syncthreads();
    if (threadIdx.x >= 32) return;
    // The chain is only which candidate won: a lane a candidate, the best by shuffles (the lowest on a tie, as the
    // loop's strict > keeps the first). Picks and shares after it, a lane a position, the sum in the loop's order.
    const int l = threadIdx.x;
    int bcp = 0, mine = 0;                                   // lane p keeps position p's winner
    for (int p = 1; p < blk; ++p) {
        float v = l < dTOPK ? s[((size_t)p * dTOPK + bcp) * dTOPK + l] : -3.0e38f; int c = l < dTOPK ? l : dTOPK;
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, v, d); const int oc = __shfl_xor_sync(0xffffffffu, c, d);
            if (ov > v || (ov == v && oc < c)) { v = ov; c = oc; }
        }
        bcp = c; if (l == p) mine = c;
    }
    const int before = __shfl_up_sync(0xffffffffu, mine, 1);  // position l - 1's winner: the row position l was read from
    if (l == 0) pick[0] = tok[0];
    if (l >= 1 && l < blk) {
        const float *row = s + ((size_t)l * dTOPK + (l == 1 ? 0 : before)) * dTOPK;
        const float bv = row[mine];
        float z = 0; for (int c = 0; c < dTOPK; ++c) z += __expf(row[c] - bv);
        conf[l] = 1.0f / z; pick[l] = cand[l * dTOPK + mine];
    }
}

// silu(gate) * up of the woven gate/up rows, rotated and rounded for the down product. Eight values a thread: dI / 4
// threads would be more than a block may hold, and a launch that asks for them does not run and does not say so.
__global__ void d_act(const float *gu, const float *sign, signed char *x8, float *xt) { PDL_WAIT();
    __shared__ __align__(16) float xs[dI];
    const float2 *p = (const float2 *)(gu + (size_t)blockIdx.x * 2 * dI);
    for (int e = 0; e < 8; ++e) { const float2 v = p[threadIdx.x * 8 + e]; xs[threadIdx.x * 8 + e] = silu(v.x) * v.y; }
    __syncthreads();
    emit_q<dI, 8>(xs, sign, x8 + (size_t)blockIdx.x * dI, xt + (size_t)blockIdx.x * 2);
}
static_assert(dI / 8 <= 1024 && dI % 256 == 0, "the activation's vector in one block of whole warps");
// The same in pieces of 512 (k4_emit_w's form): eight blocks of 768 threads were 5.6 us a layer on eight
// multiprocessors. The down matrix's rotation is H(2048) in blocks (qblock(dI)), H(4) x H(512): block j of a column
// adds the four pieces of its group of 2,048 with the signs of its row of H(4), then rotates its own 512, with a
// scale of its own (the product reads one a group). Not emit_q's floats: the drafter's guesses may move, the
// target checks every one of them.
__global__ void d_act_w(const float *gu, const float *sign, signed char *x8, float *xtw) {
    constexpr int M = dI / 512, G = qblock(dI) / 512;        // pieces a column, pieces a rotation group
    static_assert(qblock(dI) % 512 == 0 && G <= 4 && M * 2 <= XTW, "the activation's rotation groups in pieces of 512");
    __shared__ __align__(16) float xs[512]; __shared__ int qmax;
    const int b = blockIdx.x / M, j = blockIdx.x % M, jj = j % G, p0 = j - jj, i0 = threadIdx.x * 4;
    float4 g[G];
    #pragma unroll
    for (int m = 0; m < G; ++m) g[m] = *(const float4 *)(sign + (p0 + m) * 512 + i0);
    PDL_WAIT();
    float v[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int m = 0; m < G; ++m) {
        const float4 *q = (const float4 *)(gu + (size_t)b * 2 * dI + 2 * ((p0 + m) * 512 + i0));
        const float4 u = q[0], w = q[1];                     // (gate, up) of four values
        const float a0 = silu(u.x) * u.y, a1 = silu(u.z) * u.w, a2 = silu(w.x) * w.y, a3 = silu(w.z) * w.w;
        const float sg = (__popc(jj & m) & 1) ? -1.0f : 1.0f;
        v[0] = fmaf(a0 * g[m].x, sg, v[0]); v[1] = fmaf(a1 * g[m].y, sg, v[1]); v[2] = fmaf(a2 * g[m].z, sg, v[2]); v[3] = fmaf(a3 * g[m].w, sg, v[3]);
    }
    rot512_round(v, xs, &qmax, x8 + (size_t)b * dI + j * 512, xtw + (size_t)b * XTW + j * 2);
}

// A product's input rounded straight from what it is made of, in k4_emit_w's form (a block a piece of 512, H(4) x H(512)):
// every block reads the four pieces of its group anyway, so the stage before it comes along. NORM (MODE 0): x is
// the residual stream, normed with w (each block sums the whole row), and the block's own piece of the normed row is
// written to y for the convolution after the product. CONV (MODE 1): x is the normed row, the value the two-tap
// convolution d_conv computes (w its base, corr the product's corrections, place 0). One kernel a stage less, twice
// a side, five layers.
template <int MODE>
__global__ void d_emit_f(const float *x, const float *w, const float *corr, float *y, const float *sign, signed char *x8, float *xtw) {
    constexpr int M = dH / 512;
    static_assert(qblock(dH) == dH && M <= 4, "one rotation group a row");
    __shared__ __align__(16) float xs[512]; __shared__ int qmax; __shared__ float wsum[4];
    const int b = blockIdx.x / M, j = blockIdx.x % M, i0 = threadIdx.x * 4, lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float4 g[M], wv[M], cv[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) { g[m] = *(const float4 *)(sign + m * 512 + i0); wv[m] = *(const float4 *)(w + m * 512 + i0); if (MODE == 1) cv[m] = *(const float4 *)(w + dH + m * 512 + i0); }
    PDL_WAIT();
    float4 a[M];
    #pragma unroll
    for (int m = 0; m < M; ++m) a[m] = *(const float4 *)(x + (size_t)b * dH + m * 512 + i0);
    if (MODE == 0) {
        float q = 0;
        #pragma unroll
        for (int m = 0; m < M; ++m) { q = fmaf(a[m].x, a[m].x, q); q = fmaf(a[m].y, a[m].y, q); q = fmaf(a[m].z, a[m].z, q); q = fmaf(a[m].w, a[m].w, q); }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) q += __shfl_xor_sync(0xffffffffu, q, o);
        if (lane == 0) wsum[warp] = q;
        __syncthreads();
        const float gn = rsqrtf(((wsum[0] + wsum[1]) + (wsum[2] + wsum[3])) / dH + (float)D_EPS);
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            a[m] = make_float4(a[m].x * gn * wv[m].x, a[m].y * gn * wv[m].y, a[m].z * gn * wv[m].z, a[m].w * gn * wv[m].w);
            if (m == j) *(float4 *)(y + (size_t)b * dH + m * 512 + i0) = a[m];
        }
    } else {
        #pragma unroll
        for (int m = 0; m < M; ++m) {
            const float4 pv = b % dBLOCK ? *(const float4 *)(x + (size_t)(b - 1) * dH + m * 512 + i0) : make_float4(0, 0, 0, 0);
            const int gi = (m * 512 + i0) / dCG;                 // a thread's four values share a group (dCG >= 4)
            const float c0 = corr[(size_t)b * dCW + gi], c1 = corr[(size_t)b * dCW + (dH / dCG) + gi];
            a[m] = make_float4((wv[m].x + c0) * a[m].x + (cv[m].x + c1) * pv.x, (wv[m].y + c0) * a[m].y + (cv[m].y + c1) * pv.y,
                               (wv[m].z + c0) * a[m].z + (cv[m].z + c1) * pv.z, (wv[m].w + c0) * a[m].w + (cv[m].w + c1) * pv.w);
        }
    }
    float v[4] = {0, 0, 0, 0};
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        const float sg = (__popc(j & m) & 1) ? -1.0f : 1.0f;
        v[0] = fmaf(a[m].x * g[m].x, sg, v[0]); v[1] = fmaf(a[m].y * g[m].y, sg, v[1]); v[2] = fmaf(a[m].z * g[m].z, sg, v[2]); v[3] = fmaf(a[m].w * g[m].w, sg, v[3]);
    }
    rot512_round(v, xs, &qmax, x8 + (size_t)b * dH + j * 512, xtw + (size_t)b * XTW + j * 2);
}
static_assert(dCG % 4 == 0, "a thread's four values in one group of the convolution's corrections");

// The fused taps' five products added in d_add's order (from zero, tap 0 first), one kernel for the five.
__global__ void d_sum5(float *dst, const float *src, int st) { PDL_WAIT();
    const int b = blockIdx.x, sl = dH / gridDim.y, i0 = blockIdx.y * sl;
    for (int i = i0 + threadIdx.x; i < i0 + sl; i += blockDim.x) {
        float a = 0.0f;
        #pragma unroll
        for (int t = 0; t < 5; ++t) a += src[((size_t)t * st + b) * dH + i];
        dst[(size_t)b * dH + i] = a;
    }
}
__global__ void d_add(float *dst, const float *src, int n) { PDL_WAIT();
    const int b = blockIdx.x, sl = dH / gridDim.y, i0 = blockIdx.y * sl;
    for (int i = i0 + threadIdx.x; i < i0 + sl; i += blockDim.x) dst[(size_t)b * dH + i] += src[(size_t)b * dH + i];
}


// Two places of the card change contents: a block a piece of at most 64 KB.
struct DSwap { uint4 *a, *b; int n; };
__global__ void d_swap(const DSwap *t) { const DSwap w = t[blockIdx.x]; for (int i = threadIdx.x; i < w.n; i += blockDim.x) { const uint4 x = w.a[i]; w.a[i] = w.b[i]; w.b[i] = x; } }

// One round of the drafter: the block's eight positions are the engine's eight streams, so every product is the
// engine's own mm and the only new kernels are the ones above.
struct Drafter {
    Engine4 *e = nullptr;
    Files f;
    QT fc[dTAPN], sel;
    struct DLay { QT qkv, o, gu, down, ac, mc; float *in_norm, *post_norm, *q_norm, *k_norm, *ac_base, *mc_base; };
    DLay L[dL];
    float *hidden_norm = nullptr, *outn = nullptr;
    uint16_t *pred = nullptr, *succ = nullptr;
    int conv = getenv("D_CONV_OFF") ? 0 : 1, rotp = getenv("D_ROPE_PAIRS") ? 1 : 0;
    float *aW = nullptr, *aMS = nullptr; bool attn_old = getenv("D_ATTN_OLD") != nullptr;   // attention in blocks of keys; D_ATTN_OLD: a key at a time
    int lanes = 1, wcols = 0;                                // set before load: contexts held at once, and the widest launch absorb_cols takes
    float *hd = nullptr, *hn = nullptr, *qkvb = nullptr, *att = nullptr, *tmp = nullptr, *gub = nullptr;
    float *ht = nullptr, *cw = nullptr, *logits = nullptr;
    float *ctxK[dL], *ctxV[dL]; int nctx = 0;               // a layer's context keys and values, a position each
    signed char *x8 = nullptr; float *xt = nullptr;
    // D_WROT=0: the rounding before a product in one block of sixteen warps a position again. Default: the target's
    // wide rotation (k4_emit_w), four blocks of four warps a position and a scale a piece of 512. A proposal has
    // some twenty-seven of these roundings. It changes the drafter's floats, never the reply: the target decides.
    float *xtw = nullptr; bool wrot = !getenv("D_WROT") || atoi(getenv("D_WROT")), actw = !getenv("D_ACTW") || atoi(getenv("D_ACTW")), femit = !getenv("D_FEMIT") || atoi(getenv("D_FEMIT"));
    // D_VOC: the drafter proposes only among the head's first D_VOC rows (rounded to 16). The tokenizer numbers its
    // pieces in the order they were merged, which is roughly how common they are, so the first rows are the words a
    // proposal mostly needs; a guess outside them is never made, and the target decides as always.
    int voc = getenv("D_VOC") ? (std::min(atoi(getenv("D_VOC")), nV) + 15) / 16 * 16 : 0;
    // D_HOT=n: the head over the n sets of sixteen rows whose tokens are most frequent in a corpus (hot-sets.bin next
    // to the drafter, tools/hot_sets4.py), in id order, and the sets of the tokens the context has read (D_HOTCTX of
    // them at most). A proposal outside them is never made; the target decides. The whole head was 155 us of a
    // 0.67 ms round; 4,096 + 512 sets proposed better than all of them (3.04 tokens a launch against 3.01), the
    // context's names being what a corpus does not have. D_HOT=0: the whole head.
    int nhot = 0, nhot0 = 0, hcap = getenv("D_HOTCTX") ? atoi(getenv("D_HOTCTX")) : 512; int *hotd = nullptr, *hmark = nullptr, *hcnt = nullptr;
    std::vector<int> hmark0;
    void hot_reset() {                                       // a new context: the corpus's sets only
        if (!nhot) return;
        CK(cudaMemsetAsync(hotd + nhot0, 0xff, hcap * sizeof(int), e->s)); CK(cudaMemsetAsync(hcnt, 0, sizeof(int), e->s));
        CK(cudaMemcpyAsync(hmark, hmark0.data(), hmark0.size() * sizeof(int), cudaMemcpyHostToDevice, e->s));
    }
    // ENGINE_DRAFTLOG only: the last proposal's dTOPK candidates a position (cand: dBLOCK * dTOPK) and, a set of sixteen
    // rows each, whether the head reads it now (mark; empty when it reads the whole head). Copies and one wait.
    void snap(int *cand, std::vector<int> &mark) {
        CK(cudaMemcpyAsync(cand, candd, (size_t)dBLOCK * dTOPK * sizeof(int), cudaMemcpyDeviceToHost, e->s));
        mark.resize(nhot ? hmark0.size() : 0);
        if (nhot) CK(cudaMemcpyAsync(mark.data(), hmark, mark.size() * sizeof(int), cudaMemcpyDeviceToHost, e->s));
        CK(cudaStreamSynchronize(e->s));
    }
    int topn = 0; Top *tops = nullptr; bool toph_want = !getenv("D_TOPH") || atoi(getenv("D_TOPH"));   // D_TOPH=0: the head writes its logits and the candidates are picked from them
    signed char *a8 = nullptr; float *at = nullptr;
    int *tokd = nullptr, *posd = nullptr, *pickd = nullptr;
    float *confd = nullptr, *hconf = nullptr;               // a guess's share among its candidates
    int *candd = nullptr; float *unad = nullptr, *hproj = nullptr, *wsc = nullptr; bool walk1 = getenv("D_WALK1") != nullptr; int selector = getenv("D_NOSEL") ? 0 : 1;   // D_WALK1: the walk in one block
    int *hpick = nullptr;
    // A pass is captured once and launched as a graph: launched kernel by kernel it is 135 calls of about 6 us each
    // on the host, more than the pass computes. What varies - the block's tokens, where it sits, which columns are
    // absorbed - goes through pinned memory to the device and is read there.
    int *hin = nullptr, *hin_d = nullptr, *hpick_d = nullptr, *actl = nullptr; float *hconf_d = nullptr;
    bool hmap = !getenv("D_HMAP") || atoi(getenv("D_HMAP"));   // the host lists by kernel (d_hin, d_hout), not copies
    void put_ctl(int off, int n, cudaStream_t s) {           // hin[off..] into actl, as the graph runs
        if (hmap) d_hin<<<1, 32, 0, s>>>(hin_d + off, actl, n, nullptr);
        else CK(cudaMemcpyAsync(actl, hin + off, n * sizeof(int), cudaMemcpyHostToDevice, s));
    }
    void put_block(cudaStream_t s) {                         // the block's tokens and position
        if (hmap) d_hin<<<1, 32, 0, s>>>(hin_d, tokd, 0, posd);
        else { CK(cudaMemcpyAsync(tokd, hin, dBLOCK * sizeof(int), cudaMemcpyHostToDevice, s)); CK(cudaMemcpyAsync(posd, hin + 8, sizeof(int), cudaMemcpyHostToDevice, s)); }
    } cudaGraphExec_t pg = nullptr; std::map<int, cudaGraphExec_t> ag;
    bool graphs = !getenv("D_NOGRAPH");

    template <class T> T *z(size_t n) { void *p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return (T *)p; }

    void load(const std::string &dir, const std::string &tag) {
        f.open(dir, tag, "d-dense");
        const int hwant = getenv("D_HOT") ? atoi(getenv("D_HOT")) : 4096;   // with hot-sets.bin there: 4096 sets, a quarter of the head
        FILE *hf = hwant > 0 ? fopen((dir + "/hot-sets.bin").c_str(), "rb") : nullptr;
        if (hf) { int ns = 0;
            if (fread(&ns, 4, 1, hf) != 1 || ns != nV / 16) { fprintf(stderr, "D_HOT: hot-sets.bin in %s is for another vocabulary\n", dir.c_str()); exit(1); }
            std::vector<int> h(ns); if (fread(h.data(), 4, ns, hf) != (size_t)ns) exit(1); fclose(hf);
            nhot0 = std::min(hwant, ns); h.resize(nhot0); std::sort(h.begin(), h.end());
            hcap = std::max(0, std::min(hcap, ns - nhot0)); nhot = nhot0 + hcap;
            hmark0.assign(ns, 0); for (int x : h) hmark0[x] = 1;
            CK(cudaMalloc(&hotd, nhot * sizeof(int))); CK(cudaMemcpy(hotd, h.data(), nhot0 * sizeof(int), cudaMemcpyHostToDevice));
            CK(cudaMalloc(&hmark, ns * sizeof(int))); CK(cudaMalloc(&hcnt, sizeof(int)));
            CK(cudaMemset(hotd + nhot0, 0xff, hcap * sizeof(int))); CK(cudaMemset(hcnt, 0, sizeof(int)));
            CK(cudaMemcpy(hmark, hmark0.data(), ns * sizeof(int), cudaMemcpyHostToDevice));
            printf("drafter head: %d of %d sets of sixteen rows (D_HOT), and up to %d of the context's (D_HOTCTX)\n", nhot0, ns, hcap);
        }
        for (int t = 0; t < dTAPN; ++t) fc[t] = f.mat("fc" + std::to_string(t), dH, dH);
        sel = f.mat("sel", dR, dH);
        hidden_norm = f.dense<float>("hidden_norm", dH);
        outn = f.dense<float>("norm", dH);
        for (int i = 0; i < dL; ++i) {
            const std::string n = "D" + std::to_string(i);
            DLay &l = L[i];
            l.qkv = f.mat(n + ".qkv", dQKV, dH); l.o = f.mat(n + ".o", dH, dH);
            l.gu = f.mat(n + ".gu", 2 * dI, dH); l.down = f.mat(n + ".down", dH, dI);
            l.ac = f.mat(n + ".ac", dCW, dH); l.mc = f.mat(n + ".mc", dCW, dH);
            l.in_norm = f.dense<float>(n + ".in_norm", dH); l.post_norm = f.dense<float>(n + ".post_norm", dH);
            l.q_norm = f.dense<float>(n + ".q_norm", dHD); l.k_norm = f.dense<float>(n + ".k_norm", dHD);
            l.ac_base = f.dense<float>(n + ".ac_base", 2 * 2 * dH); l.mc_base = f.dense<float>(n + ".mc_base", 2 * 2 * dH);
        }
        size_t got = 0;
        pred = (uint16_t *)f.up(false, "pred", 0, &got); succ = (uint16_t *)f.up(false, "succ", 0, &got);
        const int nP = lanes * dBLOCK;                       // positions of the largest batch
        hd = z<float>((size_t)nP * dH); hn = z<float>((size_t)nP * dH); tmp = z<float>((size_t)nP * dH);
        aW = z<float>((size_t)nP * dKVH * (dANC + 1) * dAHK * dHD); aMS = z<float>((size_t)nP * dKVH * (dANC + 1) * dAHK * 2);
        att = z<float>((size_t)nP * dH); qkvb = z<float>((size_t)nP * dQKV); gub = z<float>((size_t)nP * 2 * dI);
        cw = z<float>((size_t)nP * dCW);
        ht = z<float>((size_t)dBLOCK * dH);
        if (apar) {
            for (int i = 0; i < 5; ++i) { CK(cudaStreamCreateWithFlags(&bs[i], cudaStreamNonBlocking)); bx8[i] = z<signed char>((size_t)dBLOCK * dH); bxtw[i] = z<float>((size_t)dBLOCK * XTW); }
            for (int i = 0; i < 12; ++i) CK(cudaEventCreateWithFlags(&bev[i], cudaEventDisableTiming));
            btmp = z<float>((size_t)5 * dBLOCK * dH); bqkv = z<float>((size_t)5 * dBLOCK * dQKV);
            CK(cudaStreamCreateWithFlags(&as, cudaStreamNonBlocking));
            CK(cudaEventCreateWithFlags(&fev, cudaEventDisableTiming)); CK(cudaEventCreateWithFlags(&jev, cudaEventDisableTiming));
        }
        for (int i = 0; i < dL; ++i) { ctxK[i] = z<float>((size_t)lanes * dMAXC * dKV); ctxV[i] = z<float>((size_t)lanes * dMAXC * dKV); }
        logits = z<float>((size_t)dBLOCK * (size_t)nV); topn = nP; tops = z<Top>((size_t)nP * (nV / 16));
        x8 = z<signed char>((size_t)nP * dH); xt = z<float>((size_t)nP * 2); xtw = z<float>((size_t)nP * XTW);
        a8 = z<signed char>((size_t)nP * dI); at = z<float>((size_t)nP * 2);
        confd = z<float>(nP);
        candd = z<int>(nP * dTOPK); unad = z<float>(nP * dTOPK); hproj = z<float>((size_t)nP * dR); wsc = z<float>((size_t)nP * dTOPK * dTOPK);
        tokd = z<int>(nP); posd = z<int>(2 * dNL); pickd = z<int>(nP);
        CK(cudaHostAlloc(&hpick, nP * sizeof(int), cudaHostAllocMapped)); CK(cudaHostAlloc(&hconf, nP * sizeof(float), cudaHostAllocMapped));
        CK(cudaHostAlloc(&hin, 32 * sizeof(int), cudaHostAllocMapped)); actl = z<int>(16);
        CK(cudaHostGetDevicePointer(&hin_d, hin, 0)); CK(cudaHostGetDevicePointer(&hpick_d, hpick, 0)); CK(cudaHostGetDevicePointer(&hconf_d, hconf, 0));
        for (int i = 0; i < nP; ++i) { hpick[i] = 0; hconf[i] = 1.0f; }
        if (wcols) {
            const int W8 = (wcols + 7) / 8 * 8, W = wrows = many() ? std::min(W8, dWIN) : W8;
            for (int i = 0; i < 5; ++i) { wx8[i] = z<signed char>((size_t)W * dH); wxt[i] = z<float>((size_t)W * XTW); }
            wtmp = z<float>((size_t)5 * W * dH); wqkv = z<float>((size_t)5 * W * dQKV); wht = z<float>((size_t)W * dH); wlane = z<int>(W8);
            CK(cudaHostAlloc(&hlane, W8 * sizeof(int), cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&hlane_d, hlane, 0)); for (int i = 0; i < W8; ++i) hlane[i] = -1;
            CK(cudaHostAlloc(&hround, sizeof(DRound), cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&hround_d, hround, 0)); memset(hround, 0, sizeof(DRound));
        }
        f.big.finish(); printf("drafter: %d layers, block %d, taps %d, tiles and codebooks loaded\n", dL, dBLOCK, dTAPN);
    }

    // A SECOND SET OF WEIGHTS of the same shape (a drafter trained on tool calls), for the requests it guesses better for. The graphs
    // hold the addresses of the first set, so the two change places on the card (135 MB, once a change of request) and every graph is
    // both sets'. The codebooks of the selector are the first one's: the second was trained with them. Whatever set is on, the
    // target decides; a context read with the other set gives other guesses, never another reply.
    Files f2; DSwap *swaps = nullptr; int nswaps = 0, worn = 0; long long nwear = 0;
    bool load_second(const std::string &dir, const std::string &tag) {
        f2.open(dir, tag, "d-dense"); std::vector<DSwap> t; size_t sum = 0;
        for (const Files::Up &u : f.ups) {
            if (u.name == "pred" || u.name == "succ") continue;
            const auto &m = u.tiles ? f2.q : f2.d; const auto it = m.find(u.name);
            if (u.n % 16 || it == m.end() || it->second.second != u.n) { fprintf(stderr, "[serve] %s: %s has another shape than the first drafter's: not used\n", dir.c_str(), u.name.c_str()); return false; }
        }
        for (const Files::Up &u : f.ups) if (u.name != "pred" && u.name != "succ") {
            char *a = (char *)u.p, *b = (char *)f2.up(u.tiles, u.name, u.n); sum += u.n;
            for (size_t o = 0; o < u.n; o += 65536) t.push_back(DSwap{(uint4 *)(a + o), (uint4 *)(b + o), (int)(std::min<size_t>(65536, u.n - o) / 16)});
        }
        f2.big.finish(); nswaps = (int)t.size(); CK(cudaMalloc(&swaps, nswaps * sizeof(DSwap))); CK(cudaMemcpy(swaps, t.data(), nswaps * sizeof(DSwap), cudaMemcpyHostToDevice));
        printf("drafter: a second set of weights, %.0f MB\n", sum / 1e6); return true;
    }
    void wear(int set) {                                     // nothing of the drafter's may be in flight on another stream than e->s
        if (!nswaps || set == worn) return;
        d_swap<<<nswaps, 256, 0, e->s>>>(swaps); CK(cudaGetLastError()); worn = set; ++nwear;
    }

    // x [block][dH] -> rounded into x8/xt with the sign vector of M, then y = M x.
    void prod(const QT &M, const float *x, int n, float *y, int ystride) {
        round_mm(M, x, y, ystride, n);
    }
    void round_mm(const QT &M, const float *x, float *y, int ystride, int n = dBLOCK) {
        if (wrot) { k4_emit_w<dH><<<n * (dH / 512), 128, 0, e->s>>>(x, dH, M.sign, x8, xtw); e->mmg(M, x8, xtw, y, ystride, dH / 512, XTW, n); }
        else { k4_emit<dH><<<n, dH / EQ(dH), 0, e->s>>>(x, dH, M.sign, x8, xt); e->mm(M, x8, xt, y, ystride, n); }
    }

    // Columns 0..ncols-1 of the target's last launch (B columns wide) sat at positions pos0.. and read right tokens:
    // their five taps, fused by fc and normed, become one key and one value a layer.
    // What the drafter holds of the sequence it follows, to or from a buffer of keep_bytes(): its ring and the head's hot sets.
    // (the last dWIN positions before n, which is all a proposal reads). hot: the hot sets too - with other lanes at work
    // they are everybody's, and stay.
    size_t keep_bytes() const { return (size_t)dL * 2 * dWIN * dKV * 4 + (nhot ? (hcap + 1 + hmark0.size()) * sizeof(int) : 0); }
    void keep(char *k, bool save, int lane, int n, bool hot = true) {
        auto mv = [&](void *live, size_t b) { CK(cudaMemcpyAsync(save ? k : live, save ? live : k, b, cudaMemcpyDeviceToDevice, e->s)); k += b; };
        const int p0 = std::max(0, n - dWIN) % dMAXC, a = std::min(dWIN, dMAXC - p0); const size_t row = (size_t)dKV * 4;
        for (int i = 0; i < dL; ++i) for (float *c : {ctxK[i], ctxV[i]}) {
            float *l = c + (size_t)lane * dMAXC * dKV; mv(l + (size_t)p0 * dKV, a * row); if (a < dWIN) mv(l, (dWIN - a) * row);
        }
        if (nhot && hot) { mv(hotd + nhot0, hcap * sizeof(int)); mv(hcnt, sizeof(int)); mv(hmark, hmark0.size() * sizeof(int)); }
    }
    // The passes for one sequence read and write this lane from now on (nothing of the last one may be in flight).
    void seat(int lane) { CK(cudaStreamSynchronize(e->s)); CK(cudaMemcpy(posd + dNL, &lane, sizeof(int), cudaMemcpyHostToDevice)); }
    // EVERY COLUMN OF A LAUNCH AT ONCE, each into its lane (hlane, written by the host before the launch; -1: none, -2: read, but out of
    // the drafter's sight when the launch ends - its place in the ring is a later column's, and it costs nothing here), as a
    // branch of the launch beside the target's last layers. A prompt's columns went eight at a time after the launch.
    signed char *wx8[5] = {}; float *wxt[5] = {}, *wtmp = nullptr, *wqkv = nullptr, *wht = nullptr; int *hlane = nullptr, *hlane_d = nullptr, *wlane = nullptr; DRound *hround = nullptr, *hround_d = nullptr;
    int wrows = 0;                                           // the columns there is room for at once
    void absorb_cols(int T8) {                               // captured inside the target's launch (Engine::tap_hook)
        cudaStream_t s = e->s, m = as; const int T = std::min(T8, wrows), W = (T + 7) / 8 * 8;
        CK(cudaEventRecord(fev, s)); CK(cudaStreamWaitEvent(m, fev, 0));
        d_hin<<<1, 256, 0, m>>>(hlane_d, wlane, T8, nullptr);
        if (nhot && hcap) d_hotadd_m<<<1, 256, 0, m>>>(e->tok, wlane, T8, hmark, hotd + nhot0, hcnt, hcap);
        CK(cudaEventRecord(bev[0], m));
        for (int t = 0; t < dTAPN; ++t) {
            CK(cudaStreamWaitEvent(bs[t], bev[0], 0)); e->s = bs[t];
            k4_emit_w<dH><<<T * (dH / 512), 128, 0, bs[t]>>>(e->dtap + (size_t)t * T * dH, dH, fc[t].sign, wx8[t], wxt[t]);
            e->mmg(fc[t], wx8[t], wxt[t], wtmp + (size_t)t * W * dH, dH, dH / 512, XTW, W);
            CK(cudaEventRecord(bev[1 + t], bs[t])); CK(cudaStreamWaitEvent(m, bev[1 + t], 0));
        }
        d_sum5<<<dim3(T, dSPL), 256, 0, m>>>(wht, wtmp, W);
        d_norm<<<T, 512, 0, m>>>(wht, hidden_norm, wht, dH);
        CK(cudaEventRecord(bev[6], m));
        for (int i = 0; i < dL; ++i) {
            CK(cudaStreamWaitEvent(bs[i], bev[6], 0)); e->s = bs[i];
            float *q = wqkv + (size_t)i * W * dQKV;
            k4_emit_w<dH><<<T * (dH / 512), 128, 0, bs[i]>>>(wht, dH, L[i].qkv.sign, wx8[i], wxt[i]);
            e->mmg(L[i].qkv, wx8[i], wxt[i], q, dQKV, dH / 512, XTW, W);
            d_ctx_m<<<T * dKVH, dHD, 0, bs[i]>>>(q, L[i].k_norm, ctxK[i], ctxV[i], e->ccol, wlane, T, T8);
            CK(cudaEventRecord(bev[7 + i], bs[i])); CK(cudaStreamWaitEvent(m, bev[7 + i], 0));
        }
        e->s = s; CK(cudaEventRecord(jev, m));               // the capture joins it before it ends
    }
    bool many() const { return wcols && br() && toph_want && selector && !walk1 && !attn_old && hmap; }
    // The rest of a round of Q lanes (hround, written before the launch), queued behind it: what held of each, and
    // each one's next block; hpick and hconf have them dBLOCK apart in the batch's order.
    std::map<int, cudaGraphExec_t> mg;
    void tail_many(int Q) {
        cudaStream_t s = e->s; cudaGraphExec_t &g = mg[Q];
        if (!g) {
            cudaGraph_t cg; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
            d_accept_m<<<1, 32, 0, s>>>(hround_d, e->cpick, tokd, posd, Q);
            run(Q * dBLOCK);
            CK(cudaStreamEndCapture(s, &cg)); pdl_edges(cg, 2); CK(cudaGraphInstantiate(&g, cg, 0)); CK(cudaGraphDestroy(cg));
            return;                                          // captured ahead of the first request, not launched
        }
        CK(cudaGraphLaunch(g, s));
    }
    void absorb(int ncols, int B, int pos0, int c0 = 0) {      // c0: the first of those columns in the launch
        for (; ncols > dBLOCK; ncols -= dBLOCK, pos0 += dBLOCK, c0 += dBLOCK) absorb(dBLOCK, B, pos0, c0);
        cudaStream_t s = e->s;
        if (graphs && c0 == 0 && !dumpdir && !timed) {       // the hot case: the columns of a block
            hin[9] = pos0; hin[10] = ncols;
            cudaGraphExec_t &g = ag[B];
            if (!g) {
                cudaGraph_t cg; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
                put_ctl(9, 2, s);
                absorb_body(B, 0);
                CK(cudaStreamEndCapture(s, &cg)); pdl_edges(cg, 2); CK(cudaGraphInstantiate(&g, cg, 0)); CK(cudaGraphDestroy(cg));
            }
            CK(cudaGraphLaunch(g, s));
        } else {
            const int ctl[2] = {pos0, ncols};
            CK(cudaMemcpyAsync(actl, ctl, sizeof(ctl), cudaMemcpyHostToDevice, s));
            absorb_body(B, c0);
        }
        nctx = pos0 + ncols;
        CK(cudaGetLastError());
        if (dumpdir) { char n[64]; snprintf(n, 64, "taps_%d_%d_%d.bin", pos0, ncols, B); dump(n, e->dtap, (size_t)dTAPN * B * dH);
                       snprintf(n, 64, "ht_%d.bin", pos0); dump(n, ht, (size_t)dBLOCK * dH); }
    }
    // The rest of a round, queued behind the target's launch and not waited for: every column of the launch becomes
    // context (the rows past the accepted ones sit above the context's end and the next launch writes over them),
    // the device counts what held, and the next block is proposed from the pick after it. One wait a round, not
    // three, and the host is back with the tokens and the next guesses together. After it the caller sets nctx to
    // pos0 + accepted + 1. False: not this time (a dump, a timed run) - absorb and propose as before.
    std::map<int, cudaGraphExec_t> tg; bool tails = !getenv("D_TAIL") || atoi(getenv("D_TAIL"));
    // THE ABSORB INSIDE THE TARGET'S LAUNCH. The absorb reads the taps alone, and the last tap is written as layer 36
    // begins: four layers and the head before the launch ends. A launch captured with the hook (absorb_branch) has
    // the absorb as a branch from there, beside them, and the round's tail is then the acceptance and the proposal.
    // The branch reads its positions and columns from hin when it runs, so the host writes them before the launch
    // (tail_ctl); a round that will not tail writes no columns, and the branch absorbs nothing. D_ABR=0: as before.
    bool abr = !getenv("D_ABR") || atoi(getenv("D_ABR")); cudaStream_t as = nullptr; cudaEvent_t fev = nullptr, jev = nullptr;
    bool br() const { return abr && apar && wrot && graphs && tails && !dumpdir && !timed && as; }
    bool tail_ctl(int n, int pos0, const int *col, int kmax, bool want) {
        const bool ok = want && br() && n <= dBLOCK;
        hin[9] = pos0; hin[10] = ok ? n : 0; hin[11] = kmax; for (int i = 0; i < n && i < dBLOCK; ++i) hin[12 + i] = col[i];
        return ok;
    }
    void absorb_branch(int B) {                              // captured inside the target's launch (Engine::tap_hook)
        cudaStream_t s = e->s;
        CK(cudaEventRecord(fev, s)); CK(cudaStreamWaitEvent(as, fev, 0));
        e->s = as; put_ctl(9, 11, as); absorb_body(B, 0); e->s = s;
        CK(cudaEventRecord(jev, as));                        // the capture joins it before it ends
    }
    std::map<int, cudaGraphExec_t> tgb;
    bool tail(int n, int B, int pos0, const int *col, int kmax) {
        if (!tails || !graphs || dumpdir || timed || n > dBLOCK) return false;
        cudaStream_t s = e->s;
        if (br()) {                                          // the launch absorbed (tail_ctl wrote these before it)
            if (hin[9] != pos0 || hin[10] != n) return false;
            cudaGraphExec_t &g = tgb[B];
            if (!g) {
                cudaGraph_t cg; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
                d_accept<<<1, 32, 0, s>>>(e->cpick, actl, tokd, posd);
                run(dBLOCK);
                CK(cudaStreamEndCapture(s, &cg)); pdl_edges(cg, 2); CK(cudaGraphInstantiate(&g, cg, 0)); CK(cudaGraphDestroy(cg));
            }
            CK(cudaGraphLaunch(g, s));
            return true;
        }
        hin[9] = pos0; hin[10] = n; hin[11] = kmax; for (int i = 0; i < n; ++i) hin[12 + i] = col[i];
        cudaGraphExec_t &g = tail_graph(B);
        CK(cudaGraphLaunch(g, s));
        return true;
    }
    cudaGraphExec_t &tail_graph(int B) {                     // captured once a width; prepare them before a timed run
        cudaStream_t s = e->s;
        cudaGraphExec_t &g = tg[B];
        if (!g) {
            cudaGraph_t cg; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
            put_ctl(9, 11, s);
            absorb_body(B, 0);
            d_accept<<<1, 32, 0, s>>>(e->cpick, actl, tokd, posd);
            run(dBLOCK);
            CK(cudaStreamEndCapture(s, &cg)); pdl_edges(cg, 2); CK(cudaGraphInstantiate(&g, cg, 0)); CK(cudaGraphDestroy(cg));
        }
        return g;
    }
    // The absorb as branches of the graph: the five taps' products side by side, then the five layers' keys and
    // values side by side - a chain of one product and one layer where it was five of each. Each branch has its own
    // rounding buffers. D_APAR=0: in a row.
    bool apar = (!getenv("D_APAR") || atoi(getenv("D_APAR"))) && dTAPN == 5 && dL <= 5;
    cudaStream_t bs[5] = {}; cudaEvent_t bev[12] = {}; signed char *bx8[5] = {}; float *bxtw[5] = {}, *btmp = nullptr, *bqkv = nullptr;
    void absorb_par(int B, int c0) {
        cudaStream_t s = e->s;
        if (nhot && hcap) d_hotadd<<<1, 256, 0, s>>>(e->tok + c0, actl, hmark, hotd + nhot0, hcnt, hcap);
        CK(cudaEventRecord(bev[0], s));
        for (int t = 0; t < dTAPN; ++t) {
            CK(cudaStreamWaitEvent(bs[t], bev[0], 0)); e->s = bs[t];
            k4_emit_w<dH><<<dBLOCK * (dH / 512), 128, 0, bs[t]>>>(e->dtap + ((size_t)t * B + c0) * dH, dH, fc[t].sign, bx8[t], bxtw[t]);
            e->mmg(fc[t], bx8[t], bxtw[t], btmp + (size_t)t * dBLOCK * dH, dH, dH / 512, XTW, 8);
            e->s = s; CK(cudaEventRecord(bev[1 + t], bs[t])); CK(cudaStreamWaitEvent(s, bev[1 + t], 0));
        }
        d_sum5<<<dim3(dBLOCK, dSPL), 256, 0, s>>>(ht, btmp, dBLOCK);
        d_norm<<<dBLOCK, 512, 0, s>>>(ht, hidden_norm, ht, dH);
        CK(cudaEventRecord(bev[6], s));
        for (int i = 0; i < dL; ++i) {
            CK(cudaStreamWaitEvent(bs[i], bev[6], 0)); e->s = bs[i];
            float *q = bqkv + (size_t)i * dBLOCK * dQKV;
            k4_emit_w<dH><<<dBLOCK * (dH / 512), 128, 0, bs[i]>>>(ht, dH, L[i].qkv.sign, bx8[i], bxtw[i]);
            e->mmg(L[i].qkv, bx8[i], bxtw[i], q, dQKV, dH / 512, XTW, 8);
            d_ctx<<<dBLOCK * dKVH, dHD, 0, bs[i]>>>(q, L[i].k_norm, ctxK[i], ctxV[i], actl, posd + dNL);
            e->s = s; CK(cudaEventRecord(bev[7 + i], bs[i])); CK(cudaStreamWaitEvent(s, bev[7 + i], 0));
        }
    }
    void absorb_body(int B, int c0) {
        cudaStream_t s = e->s;
        if (apar && wrot && !dumpdir && !timed) { absorb_par(B, c0); return; }
        if (nhot && hcap) d_hotadd<<<1, 256, 0, s>>>(e->tok + c0, actl, hmark, hotd + nhot0, hcnt, hcap);
        CK(cudaMemsetAsync(ht, 0, (size_t)dBLOCK * dH * sizeof(float), s));
        for (int t = 0; t < dTAPN; ++t) {
            round_mm(fc[t], e->dtap + ((size_t)t * B + c0) * dH, tmp, dH);
            d_add<<<dim3(dBLOCK, dSPL), 256, 0, s>>>(ht, tmp, dH);
        }
        d_norm<<<dBLOCK, 512, 0, s>>>(ht, hidden_norm, ht, dH);   // in place: one block a position
        for (int i = 0; i < dL; ++i) {
            prod(L[i].qkv, ht, dBLOCK, qkvb, dQKV);
            d_ctx<<<dBLOCK * dKVH, dHD, 0, s>>>(qkvb, L[i].k_norm, ctxK[i], ctxV[i], actl, posd + dNL);
        }
    }
    const char *dumpdir = getenv("D_DUMP"); int dumped = 0;
    // D_TIME: the round's sections, each ended by a synchronization (so the sum is more than an untimed round).
    bool timed = getenv("D_TIME") != nullptr; double tsec[8] = {0}; long long trounds = 0; std::chrono::steady_clock::time_point tq;
    void tick(int i) { if (!timed) return; CK(cudaStreamSynchronize(e->s)); const auto n = std::chrono::steady_clock::now();
                       tsec[i] += std::chrono::duration<double, std::micro>(n - tq).count(); tq = n; }
    void treport() { if (!timed || !trounds) return; const char *nm[8] = {"embed", "attention side", "feed-forward side", "norm and head", "candidates and walk", "", "", ""};
                     for (int i = 0; i < 5; ++i) printf("  drafter %-20s %8.1f us a round\n", nm[i], tsec[i] / trounds); }
    void dump(const char *name, const float *dev, size_t n) {
        CK(cudaStreamSynchronize(e->s));
        std::vector<float> h(n); CK(cudaMemcpy(h.data(), dev, n * sizeof(float), cudaMemcpyDeviceToHost));
        FILE *fp = fopen((std::string(dumpdir) + "/" + name).c_str(), "wb"); fwrite(h.data(), sizeof(float), n, fp); fclose(fp);
    }

    // anchor: the token the target has settled and not yet read, at position nctx; the rest of the block is <|MASK|>.
    void propose(int anchor) {
        hin[0] = anchor; for (int i = 1; i < dBLOCK; ++i) hin[i] = D_MASK;
        hin[8] = nctx;
        cudaStream_t s = e->s;
        if (graphs && !dumpdir && !timed) {
            if (!pg) {
                cudaGraph_t cg; CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
                put_block(s);
                run(dBLOCK);
                CK(cudaStreamEndCapture(s, &cg)); pdl_edges(cg, 2); CK(cudaGraphInstantiate(&pg, cg, 0)); CK(cudaGraphDestroy(cg));
            }
            CK(cudaGraphLaunch(pg, s));
            return;
        }
        CK(cudaMemcpyAsync(tokd, hin, dBLOCK * sizeof(int), cudaMemcpyHostToDevice, s));
        CK(cudaMemcpyAsync(posd, hin + 8, sizeof(int), cudaMemcpyHostToDevice, s));
        run(dBLOCK);
    }

    // --bench with a drafter: each stage of a proposal alone, launched 400 times in a captured graph on hot caches
    // (the engine's bench1), on whatever the last proposal left in the buffers.
    void bench() {
        cudaStream_t s = e->s; DLay &l = L[dL / 2]; const int blk = dBLOCK;
        printf("drafter, a stage alone (a proposal has %d layers):\n", dL);
        e->bench1("d: norm", [&] { d_norm<<<dim3(dBLOCK, dNSPL), 512, 0, s>>>(hd, l.in_norm, hn, dH); });
        e->bench1("d: round (wide)", [&] { k4_emit_w<dH><<<dBLOCK * (dH / 512), 128, 0, s>>>(hn, dH, l.qkv.sign, x8, xtw); });
        e->bench1("d: round (one block)", [&] { k4_emit<dH><<<dBLOCK, dH / EQ(dH), 0, s>>>(hn, dH, l.qkv.sign, x8, xt); });
        if (conv) { e->bench1("d: conv product", [&] { e->mmg(l.ac, x8, xtw, cw, dCW, dH / 512, XTW, 8); });
                    e->bench1("d: conv", [&] { d_conv<<<dim3(dBLOCK, dSPL), 256, 0, s>>>(hn, l.ac_base, cw, tmp, 0); }); }
        e->bench1("d: qkv product", [&] { e->mmg(l.qkv, x8, xtw, qkvb, dQKV, dH / 512, XTW, 8); });
        e->bench1("d: rope", [&] { d_rope<<<dBLOCK * (dQH + dKVH), 128, 0, s>>>(qkvb, l.q_norm, l.k_norm, posd, blk, rotp); });
        e->bench1("d: attention, parts", [&] { d_attn_part<<<dBLOCK * dKVH * (dANC + 1), dHD, 0, s>>>(qkvb, ctxK[dL / 2], ctxV[dL / 2], aW, aMS, posd); });
        e->bench1("d: attention, combine", [&] { d_attn_comb<<<dBLOCK * dQH, dHD, 0, s>>>(aW, aMS, att, posd); });
        e->bench1("d: o product", [&] { e->mmg(l.o, x8, xtw, tmp, dH, dH / 512, XTW, 8); });
        e->bench1("d: add", [&] { d_add<<<dim3(dBLOCK, dSPL), 256, 0, s>>>(hd, tmp, dH); });
        e->bench1("d: gate+up product", [&] { e->mmg(l.gu, x8, xtw, gub, 2 * dI, dH / 512, XTW, 8); });
        e->bench1("d: activation", [&] { d_act<<<dBLOCK, dI / 8, 0, s>>>(gub, l.down.sign, a8, at); });
        e->bench1("d: down product", [&] { e->mm(l.down, a8, at, tmp, dH, 8); });
        e->bench1("d: head product", [&] { e->mmg(e->head, x8, xtw, logits, nV, dH / 512, XTW, 8); }, 40);
        if (selector) { e->bench1("d: selector product", [&] { e->mmg(sel, x8, xtw, hproj, dR, dH / 512, XTW, 8); });
                        e->bench1("d: top candidates (logits)", [&] { d_topk<<<dBLOCK, 1024, 0, s>>>(logits, candd, unad); }, 40);
                        e->bench1("d: head product (sets)", [&] { e->head_top(x8, xtw, tops, 8); }, 40);
                        e->bench1("d: top candidates (sets)", [&] { d_topk_t<<<dBLOCK, 1024, 0, s>>>(tops, nV / 16, candd, unad, nV / 16); }, 40);
                        if (voc) { e->bench1("d: head product (vocabulary)", [&] { e->head_top(x8, xtw, tops, 8, voc); }, 40);
                                   e->bench1("d: top candidates (vocabulary)", [&] { d_topk_t<<<dBLOCK, 1024, 0, s>>>(tops, nV / 16, candd, unad, voc / 16); }, 40); }
                        e->bench1("d: walk", [&] { d_walk<<<1, dR, 0, s>>>(candd, unad, hproj, pred, succ, tokd, pickd, confd, blk); });
                        e->bench1("d: walk, scores", [&] { d_wscore<<<(blk - 1) * dTOPK, dR, 0, s>>>(candd, unad, hproj, pred, succ, tokd, wsc); });
                        e->bench1("d: walk, the walk", [&] { d_walk2<<<1, 256, 0, s>>>(candd, wsc, tokd, pickd, confd, blk); }); }
        e->bench1("d: embed", [&] { d_embed<<<dBLOCK, 256, 0, s>>>(e->embed, tokd, hd); });
    }
    void run(int blk) {
        cudaStream_t s = e->s;
        d_embed<<<blk, 256, 0, s>>>(e->embed, tokd, hd);
        if (timed) { CK(cudaStreamSynchronize(s)); tq = std::chrono::steady_clock::now(); ++trounds; }
        const bool dm = dumpdir && !dumped++;
        const bool fz = femit && conv && wrot && !dm && !timed;
        if (dm) { FILE *fp = fopen((std::string(dumpdir) + "/nctx.txt").c_str(), "w"); fprintf(fp, "%d", nctx); fclose(fp); }
        if (dm) dump("emb.bin", hd, (size_t)dBLOCK * dH);
        tick(0);
        for (int i = 0; i < dL; ++i) {
            DLay &l = L[i];
            // attention side: norm, the two-tap convolution before it, the heads, o, the convolution after it
            if (fz) {                                         // the norm and the convolution inside the roundings (d_emit_f)
                d_emit_f<0><<<blk * (dH / 512), 128, 0, s>>>(hd, l.in_norm, nullptr, hn, l.ac.sign, x8, xtw); e->mmg(l.ac, x8, xtw, cw, dCW, dH / 512, XTW, blk);
                d_emit_f<1><<<blk * (dH / 512), 128, 0, s>>>(hn, l.ac_base, cw, nullptr, l.qkv.sign, x8, xtw); e->mmg(l.qkv, x8, xtw, qkvb, dQKV, dH / 512, XTW, blk);
            } else {
            d_norm<<<dim3(blk, dNSPL), 512, 0, s>>>(hd, l.in_norm, hn, dH);
            const float *ain = hn;
            if (conv) { prod(l.ac, hn, blk, cw, dCW); d_conv<<<dim3(blk, dSPL), 256, 0, s>>>(hn, l.ac_base, cw, tmp, 0); ain = tmp; }
            if (dm) { char n[32]; snprintf(n, 32, "ain_%d.bin", i); dump(n, ain, (size_t)dBLOCK * dH); }
            prod(l.qkv, ain, blk, qkvb, dQKV);
            }
            d_rope<<<blk * (dQH + dKVH), 128, 0, s>>>(qkvb, l.q_norm, l.k_norm, posd, blk, rotp);
            if (attn_old) d_attn<<<blk * dQH, dHD, 0, s>>>(qkvb, ctxK[i], ctxV[i], att, posd);
            else { d_attn_part<<<blk * dKVH * (dANC + 1), dHD, 0, s>>>(qkvb, ctxK[i], ctxV[i], aW, aMS, posd);
                   d_attn_comb<<<blk * dQH, dHD, 0, s>>>(aW, aMS, att, posd); }
            if (dm) { char n[32]; snprintf(n, 32, "att_%d.bin", i); dump(n, att, (size_t)dBLOCK * dH); }
            prod(l.o, att, blk, tmp, dH);
            if (dm) { char n[32]; snprintf(n, 32, "o_%d.bin", i); dump(n, tmp, (size_t)dBLOCK * dH); }
            if (conv) d_conv<true><<<dim3(blk, dSPL), 256, 0, s>>>(tmp, l.ac_base, cw, hd, 1);
            else d_add<<<dim3(blk, dSPL), 256, 0, s>>>(hd, tmp, dH);
            if (dm) { char n[32]; snprintf(n, 32, "hm_%d.bin", i); dump(n, hd, (size_t)dBLOCK * dH); }
            tick(1);
            // the feed-forward side, the same shape
            if (fz) {
                d_emit_f<0><<<blk * (dH / 512), 128, 0, s>>>(hd, l.post_norm, nullptr, hn, l.mc.sign, x8, xtw); e->mmg(l.mc, x8, xtw, cw, dCW, dH / 512, XTW, blk);
                d_emit_f<1><<<blk * (dH / 512), 128, 0, s>>>(hn, l.mc_base, cw, nullptr, l.gu.sign, x8, xtw); e->mmg(l.gu, x8, xtw, gub, 2 * dI, dH / 512, XTW, blk);
            } else {
            d_norm<<<dim3(blk, dNSPL), 512, 0, s>>>(hd, l.post_norm, hn, dH);
            const float *min_ = hn;
            if (conv) { prod(l.mc, hn, blk, cw, dCW); d_conv<<<dim3(blk, dSPL), 256, 0, s>>>(hn, l.mc_base, cw, tmp, 0); min_ = tmp; }
            prod(l.gu, min_, blk, gub, 2 * dI);
            }
            if (wrot && actw) { d_act_w<<<blk * (dI / 512), 128, 0, s>>>(gub, l.down.sign, a8, xtw); e->mmg(l.down, a8, xtw, tmp, dH, dI / 512, XTW, blk); }
            else { d_act<<<blk, dI / 8, 0, s>>>(gub, l.down.sign, a8, at); e->mm(l.down, a8, at, tmp, dH, blk); }
            if (conv) d_conv<true><<<dim3(blk, dSPL), 256, 0, s>>>(tmp, l.mc_base, cw, hd, 1);
            else d_add<<<dim3(blk, dSPL), 256, 0, s>>>(hd, tmp, dH);
            if (dm) { char n[32]; snprintf(n, 32, "hd_%d.bin", i); dump(n, hd, (size_t)dBLOCK * dH); }
            tick(2);
        }
        const bool toph = wrot && toph_want && !dm;
        if (fz && toph) d_emit_f<0><<<blk * (dH / 512), 128, 0, s>>>(hd, outn, nullptr, hn, e->head.sign, x8, xtw);
        else d_norm<<<dim3(blk, dNSPL), 512, 0, s>>>(hd, outn, hn, dH);
        if (dm) dump("final.bin", hn, (size_t)dBLOCK * dH);
        if (toph) { if (!fz) k4_emit_w<dH><<<blk * (dH / 512), 128, 0, s>>>(hn, dH, e->head.sign, x8, xtw); e->head_top(x8, xtw, tops, blk, voc, hotd, nhot, topn); }
        else prod(e->head, hn, blk, logits, nV);            // the target's own head, shared
        tick(3);
        if (selector) {                                     // top candidates a position, then the walk through them
            prod(sel, hn, blk, hproj, dR);
            if (toph) d_topk_t<<<blk, 1024, 0, s>>>(tops, nV / 16, candd, unad, nhot ? nhot : voc ? voc / 16 : nV / 16);
            else d_topk<<<blk, 1024, 0, s>>>(logits, candd, unad);
            if (walk1) d_walk<<<1, dR, 0, s>>>(candd, unad, hproj, pred, succ, tokd, pickd, confd, blk);
            else { d_wscore<<<blk / dBLOCK * (dBLOCK - 1) * dTOPK, dR, 0, s>>>(candd, unad, hproj, pred, succ, tokd, wsc); d_walk2<<<blk / dBLOCK, 256, 0, s>>>(candd, wsc, tokd, pickd, confd, dBLOCK); }
            if (!hmap) CK(cudaMemcpyAsync(hconf, confd, (size_t)dBLOCK * 4, cudaMemcpyDeviceToHost, s));
        } else if (toph) k_argmax_only<<<blk, 1024, 0, s>>>(tops, nV / 16, pickd);
        else k4_argmax<<<blk, 1024, 0, s>>>(logits, pickd);
        if (hmap) d_hout<<<1, std::max(blk, 32), 0, s>>>(pickd, selector ? confd : nullptr, hpick_d, hconf_d, blk);
        else CK(cudaMemcpyAsync(hpick, pickd, (size_t)dBLOCK * 4, cudaMemcpyDeviceToHost, s));
        tick(4);
        CK(cudaGetLastError());                             // a launch that could not start says so only here
    }
};

}  // namespace q4
#else
namespace q4 {
// Built without the drafter pack's dims: the flag is refused at load and the rest are never reached.
static constexpr int dBLOCK = 8, dTOPK = 16;
struct Drafter {
    Engine4 *e = nullptr; std::vector<int> hpick = std::vector<int>(dBLOCK, 0);
    std::vector<float> hconf = std::vector<float>(dBLOCK, 1.0f);
    void load(const std::string &, const std::string &) {
        fprintf(stderr, "--drafter: this binary was built without the drafter (add the -D flags of the drafter pack's dims.txt)\n"); exit(1); }
    int nctx = 0;
    bool tail(int, int, int, const int *, int) { return false; }
    bool br() const { return false; } bool tail_ctl(int, int, const int *, int, bool) { return false; } void absorb_branch(int) {} cudaEvent_t jev = nullptr;
    void hot_reset() {} size_t keep_bytes() const { return 0; } void keep(char *, bool) {}
    void snap(int *, std::vector<int> &mark) { mark.clear(); }
    void absorb(int, int, int, int = 0) {}
    void propose(int) {}
};
}  // namespace q4
#endif
