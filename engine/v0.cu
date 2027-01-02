// Engine v0 for Qwen3.5-2B (MLX affine 4-bit) on sm_120.
// Goal of v0: output that matches the reference. Kernels are plain and unfused; shapes are baked in.
// The decode loop lives on the GPU: argmax writes the next token straight into the embed kernel's input,
// the host enqueues every step and reads the tokens only after the last one.
#include <cuda_runtime.h>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

constexpr int H = 2048, V = 248320, LAYERS = 24, INTER = 6144;
constexpr int LH = 16, LD = 128, CONV = 6144;
constexpr int QH = 8, KVH = 2, HD = 256, ROT = 64;
constexpr int N_IN = 8224, N_QKV = 5120, N_GU = 12288;
constexpr float EPS = 1e-6f;

__device__ __forceinline__ float bf16r(float x) {            // round to nearest bf16, ties to even
    unsigned u = __float_as_uint(x);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    return __uint_as_float(u);
}
__device__ __forceinline__ float bf16v(uint16_t b) { return __uint_as_float(((unsigned)b) << 16); }
__device__ __forceinline__ float silu(float x) { return x / (1.0f + expf(-x)); }
__device__ __forceinline__ float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

// Sum over the block (blockDim a power of two). Every thread gets the same result.
__device__ float block_sum(float v, float *red) {
    red[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    float r = red[0];
    __syncthreads();
    return r;
}
__device__ float block_max(float v, float *red) {
    red[threadIdx.x] = v;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + s]);
        __syncthreads();
    }
    float r = red[0];
    __syncthreads();
    return r;
}

// h = dequantized embedding row of token tok[0].
__global__ void k_embed(const uint32_t *W, const uint16_t *S, const uint16_t *B, const int *tok, float *h) {
    const size_t n = (size_t)tok[0];
    for (int d = threadIdx.x; d < H; d += blockDim.x) {
        uint32_t w = W[(size_t)(d >> 3) * V + n];
        float code = (float)((w >> (4 * (d & 7))) & 15u);
        h[d] = bf16r(fmaf(bf16v(S[(size_t)(d >> 6) * V + n]), code, bf16v(B[(size_t)(d >> 6) * V + n])));
    }
}

// (h += r if add) ; x = w * h * rsqrt(mean(h^2) + eps). One block, 256 threads.
__global__ void k_resnorm(float *h, const float *r, const float *w, float *x, int add) {
    __shared__ float red[256];
    float ss = 0;
    for (int i = threadIdx.x; i < H; i += 256) {
        float v = h[i];
        if (add) { v = bf16r(v + r[i]); h[i] = v; }
        ss = fmaf(v, v, ss);
    }
    float inv = 1.0f / sqrtf(block_sum(ss, red) / H + EPS);
    for (int i = threadIdx.x; i < H; i += 256) x[i] = bf16r(w[i] * (h[i] * inv));
}

// y = W x for affine 4-bit W [N][K], group 64. One thread per output row; words and tables are stored transposed.
template <int K>
__global__ void k_qmv(const uint32_t *W, const uint16_t *S, const uint16_t *B, const float *x, float *y, int N) {
    __shared__ float xs[K];
    __shared__ float gs[K / 64];
    for (int i = threadIdx.x; i < K; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    for (int g = threadIdx.x; g < K / 64; g += blockDim.x) {
        float s = 0;
        for (int i = 0; i < 64; ++i) s += xs[g * 64 + i];
        gs[g] = s;
    }
    __syncthreads();
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= N) return;
    float acc = 0;
    for (int g = 0; g < K / 64; ++g) {
        float p = 0;
        for (int j = 0; j < 8; ++j) {
            const uint32_t w = W[(size_t)(g * 8 + j) * N + n];
            const float *xx = &xs[g * 64 + j * 8];
            for (int s = 0; s < 8; ++s) p = fmaf((float)((w >> (4 * s)) & 15u), xx[s], p);
        }
        acc = fmaf(bf16v(S[(size_t)g * N + n]), p, acc);
        acc = fmaf(bf16v(B[(size_t)g * N + n]), gs[g], acc);
    }
    y[n] = bf16r(acc);
}

// Gated DeltaNet for one token: convolution + SiLU, norms, state update, output norm. One block per head.
// proj: [qkv 6144 | z 2048 | a 16 | b 16].
__global__ void k_gdn(const float *proj, const float *convw, float *saved, const float *a_log, const float *dt_bias,
                      const float *gnorm, float *S, float *mix) {
    __shared__ float red[LD], qs[LD], ks[LD];
    const int h = blockIdx.x, j = threadIdx.x;
    float val[3];
    for (int part = 0; part < 3; ++part) {
        const int col = (part * LH + h) * LD + j;
        const float s0 = saved[col], s1 = saved[CONV + col], s2 = saved[2 * CONV + col], cur = proj[col];
        float acc = convw[col * 4] * s0;
        acc = fmaf(convw[col * 4 + 1], s1, acc);
        acc = fmaf(convw[col * 4 + 2], s2, acc);
        acc = fmaf(convw[col * 4 + 3], cur, acc);
        val[part] = silu(acc);
        saved[col] = s1; saved[CONV + col] = s2; saved[2 * CONV + col] = cur;
    }
    const float ssq = block_sum(val[0] * val[0], red);
    const float ssk = block_sum(val[1] * val[1], red);
    const float q = bf16r(val[0] * (1.0f / sqrtf(ssq / LD + 1e-6f / LD)) * (1.0f / LD));
    const float k = bf16r(val[1] * (1.0f / sqrtf(ssk / LD + 1e-6f / LD)) * 0.08838834764831845f);   // 1/sqrt(128)
    const float v = bf16r(val[2]);
    qs[j] = q; ks[j] = k;
    __syncthreads();
    const float s = proj[8192 + h] + dt_bias[h];
    const float g = expf(-expf(a_log[h]) * (fmaxf(s, 0.0f) + log1pf(expf(-fabsf(s)))));
    const float beta = bf16r(sigm(proj[8208 + h]));
    float *row = S + ((size_t)h * LD + j) * LD;
    float kv = 0;
    for (int d = 0; d < LD; ++d) { const float t = row[d] * g; row[d] = t; kv = fmaf(t, ks[d], kv); }
    const float delta = (v - kv) * beta;
    float y = 0;
    for (int d = 0; d < LD; ++d) { const float t = fmaf(ks[d], delta, row[d]); row[d] = t; y = fmaf(t, qs[d], y); }
    y = bf16r(y);
    const float inv = 1.0f / sqrtf(block_sum(y * y, red) / LD + EPS);
    mix[h * LD + j] = bf16r(silu(proj[CONV + h * LD + j]) * (gnorm[j] * (y * inv)));
}

// Head norm + rotation. Blocks 0..7: query heads -> qrot. Blocks 8..9: key heads -> cache at position pos; values are copied.
// proj: [q/gate 8 x 512 | k 2 x 256 | v 2 x 256].
__global__ void k_attn_prep(const float *proj, const float *qnw, const float *knw, const float *cs, const float *sn,
                            float *qrot, float *Kc, float *Vc, int pos, int ctx) {
    __shared__ float red[HD], t[HD];
    const int b = blockIdx.x, d = threadIdx.x;
    const bool isq = b < QH;
    const float x = isq ? proj[b * 512 + d] : proj[4096 + (b - QH) * HD + d];
    const float inv = 1.0f / sqrtf(block_sum(x * x, red) / HD + 1e-6f);
    t[d] = bf16r((isq ? qnw[d] : knw[d]) * (x * inv));
    __syncthreads();
    float o = t[d];
    if (d < ROT / 2) o = bf16r(t[d] * cs[d] - t[d + ROT / 2] * sn[d]);
    else if (d < ROT) o = bf16r(t[d] * cs[d - ROT / 2] + t[d - ROT / 2] * sn[d - ROT / 2]);
    if (isq) qrot[b * HD + d] = o;
    else {
        const size_t at = ((size_t)(b - QH) * ctx + pos) * HD + d;
        Kc[at] = o;
        Vc[at] = proj[4608 + (b - QH) * HD + d];
    }
}

// Attention over positions 0..T-1 for one query row, with the output gate. One block per query head.
__global__ void k_attn(const float *qrot, const float *Kc, const float *Vc, const float *proj, float *sc, float *mix,
                       int T, int ctx) {
    __shared__ float red[HD], q[HD];
    const int h = blockIdx.x, tid = threadIdx.x;
    const float *K = Kc + (size_t)(h / (QH / KVH)) * ctx * HD;
    const float *Vv = Vc + (size_t)(h / (QH / KVH)) * ctx * HD;
    float *s = sc + (size_t)h * ctx;
    q[tid] = qrot[h * HD + tid];
    __syncthreads();
    float mx = -INFINITY;
    for (int p = tid; p < T; p += HD) {
        float d = 0;
        for (int i = 0; i < HD; ++i) d = fmaf(q[i], K[(size_t)p * HD + i], d);
        d *= 0.0625f;
        s[p] = d;
        mx = fmaxf(mx, d);
    }
    mx = block_max(mx, red);
    float l = 0;
    for (int p = tid; p < T; p += HD) { const float w = expf(s[p] - mx); s[p] = w; l += w; }
    l = block_sum(l, red);
    float o = 0;
    for (int p = 0; p < T; ++p) o = fmaf(s[p], Vv[(size_t)p * HD + tid], o);
    mix[h * HD + tid] = bf16r(bf16r(o / l) * sigm(proj[h * 512 + HD + tid]));
}

__global__ void k_act(const float *gu, float *act) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < INTER) act[i] = bf16r(silu(gu[i]) * gu[INTER + i]);
}

// Argmax over V (lowest index on ties). Writes the next token to tok[0] and out[step], and the logit margin
// between the best and the second best token to margin[step].
__global__ void k_argmax(const float *logits, int *tok, int *out, float *margin, int step) {
    __shared__ float bv[1024], sv[1024];
    __shared__ int bi[1024];
    float best = -INFINITY, second = -INFINITY; int idx = 0x7fffffff;
    for (int i = threadIdx.x; i < V; i += 1024) {
        const float v = logits[i];
        if (v > best) { second = best; best = v; idx = i; } else if (v > second) second = v;
    }
    bv[threadIdx.x] = best; sv[threadIdx.x] = second; bi[threadIdx.x] = idx;
    __syncthreads();
    for (int s = 512; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float ov = bv[threadIdx.x + s], os = sv[threadIdx.x + s]; const int oi = bi[threadIdx.x + s];
            if (ov > bv[threadIdx.x] || (ov == bv[threadIdx.x] && oi < bi[threadIdx.x])) {
                sv[threadIdx.x] = fmaxf(bv[threadIdx.x], os); bv[threadIdx.x] = ov; bi[threadIdx.x] = oi;
            } else sv[threadIdx.x] = fmaxf(sv[threadIdx.x], ov);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) { tok[0] = bi[0]; out[step] = bi[0]; margin[step] = bv[0] - sv[0]; }
}

// ---------------------------------------------------------------------------------------------------
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error: %s (line %d)\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

struct QMat { const uint32_t *W; const uint16_t *S, *B; };
struct Layer {
    bool delta;
    const float *in_norm, *post_norm;
    QMat in, out, gu, down;                 // in = (qkv|z|a|b) or (q|k|v); out = out_proj or o_proj
    const float *convw, *a_log, *dt_bias, *gnorm, *q_norm, *k_norm;
    float *saved, *S, *Kc, *Vc;             // state
};

struct Engine {
    std::map<std::string, size_t> off;
    char *base = nullptr;
    Layer L[LAYERS];
    QMat embed; const float *norm;
    float *h, *r, *x, *proj, *mix, *gu, *act, *logits, *qrot, *sc, *cs, *sn;
    int *tok, *out; float *margin;
    bool profile = false; double prof[10] = {0}; std::chrono::steady_clock::time_point last;
    int ctx; cudaStream_t s;

    template <class T> const T *p(const std::string &n) {
        auto it = off.find(n);
        if (it == off.end()) { fprintf(stderr, "missing tensor %s\n", n.c_str()); exit(1); }
        return (const T *)(base + it->second);
    }
    QMat q(const std::string &n) { return {p<uint32_t>(n + ".W"), p<uint16_t>(n + ".S"), p<uint16_t>(n + ".B")}; }
    template <class T> T *zalloc(size_t n) { T *d; CK(cudaMalloc(&d, n * sizeof(T))); CK(cudaMemset(d, 0, n * sizeof(T))); return d; }

    void load(const char *dir, int context) {
        ctx = context;
        std::string m = std::string(dir) + "/manifest.txt", w = std::string(dir) + "/weights.bin";
        FILE *f = fopen(m.c_str(), "r"); if (!f) { fprintf(stderr, "cannot open %s\n", m.c_str()); exit(1); }
        char name[128]; unsigned long long o, sz; size_t total = 0;
        while (fscanf(f, "%127s %llu %llu", name, &o, &sz) == 3) { off[name] = o; total = o + sz; }
        fclose(f);
        std::vector<char> host(total);
        f = fopen(w.c_str(), "rb"); if (!f || fread(host.data(), 1, total, f) != total) { fprintf(stderr, "cannot read %s\n", w.c_str()); exit(1); }
        fclose(f);
        CK(cudaMalloc(&base, total)); CK(cudaMemcpy(base, host.data(), total, cudaMemcpyHostToDevice));
        CK(cudaStreamCreate(&s));
        for (int i = 0; i < LAYERS; ++i) {
            std::string n = "L" + std::to_string(i) + ".";
            Layer &l = L[i];
            l.delta = off.count(n + "convw") != 0;
            l.in_norm = p<float>(n + "in_norm"); l.post_norm = p<float>(n + "post_norm");
            l.gu = q(n + "gu"); l.down = q(n + "down");
            if (l.delta) {
                l.in = q(n + "in"); l.out = q(n + "out");
                l.convw = p<float>(n + "convw"); l.a_log = p<float>(n + "a_log"); l.dt_bias = p<float>(n + "dt_bias"); l.gnorm = p<float>(n + "gnorm");
                l.saved = zalloc<float>(3 * CONV); l.S = zalloc<float>((size_t)LH * LD * LD);
            } else {
                l.in = q(n + "qkv"); l.out = q(n + "o");
                l.q_norm = p<float>(n + "q_norm"); l.k_norm = p<float>(n + "k_norm");
                l.Kc = zalloc<float>((size_t)KVH * ctx * HD); l.Vc = zalloc<float>((size_t)KVH * ctx * HD);
            }
        }
        embed = q("embed"); norm = p<float>("norm");
        h = zalloc<float>(H); r = zalloc<float>(H); x = zalloc<float>(H); proj = zalloc<float>(N_IN); mix = zalloc<float>(H);
        gu = zalloc<float>(N_GU); act = zalloc<float>(INTER); logits = zalloc<float>(V); qrot = zalloc<float>(QH * HD);
        sc = zalloc<float>((size_t)QH * ctx); tok = zalloc<int>(1); out = zalloc<int>(ctx); margin = zalloc<float>(ctx);
        std::vector<float> c((size_t)ctx * 32), sv((size_t)ctx * 32);
        for (int pos = 0; pos < ctx; ++pos) for (int i = 0; i < 32; ++i) {
            const double ang = pos * std::pow(1e7, -(2.0 * i) / ROT);
            c[(size_t)pos * 32 + i] = (float)std::cos(ang); sv[(size_t)pos * 32 + i] = (float)std::sin(ang);
        }
        cs = zalloc<float>(c.size()); sn = zalloc<float>(c.size());
        CK(cudaMemcpy(cs, c.data(), c.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sn, sv.data(), c.size() * 4, cudaMemcpyHostToDevice));
    }

    // Profiling: sync after the kernel just launched and charge the elapsed time to a bucket.
    void tick(int bucket) {
        if (!profile) return;
        cudaStreamSynchronize(s);
        auto now = std::chrono::steady_clock::now();
        prof[bucket] += std::chrono::duration<double, std::micro>(now - last).count();
        last = now;
    }

    template <int K> void qmv(const QMat &m, const float *in, float *o, int N) {
        k_qmv<K><<<(N + 255) / 256, 256, 0, s>>>(m.W, m.S, m.B, in, o, N);
    }

    // One step at position pos. The token is read from tok[0] on the GPU. head: compute logits + argmax -> tok[0], out[step].
    void step(int pos, bool head, int out_step) {
        k_embed<<<1, 256, 0, s>>>(embed.W, embed.S, embed.B, tok, h); tick(0);
        for (int i = 0; i < LAYERS; ++i) {
            Layer &l = L[i];
            k_resnorm<<<1, 256, 0, s>>>(h, r, l.in_norm, x, i != 0); tick(1);
            if (l.delta) {
                qmv<H>(l.in, x, proj, N_IN); tick(2);
                k_gdn<<<LH, LD, 0, s>>>(proj, l.convw, l.saved, l.a_log, l.dt_bias, l.gnorm, l.S, mix); tick(3);
            } else {
                qmv<H>(l.in, x, proj, N_QKV); tick(2);
                k_attn_prep<<<QH + KVH, HD, 0, s>>>(proj, l.q_norm, l.k_norm, cs + (size_t)pos * 32, sn + (size_t)pos * 32, qrot, l.Kc, l.Vc, pos, ctx);
                k_attn<<<QH, HD, 0, s>>>(qrot, l.Kc, l.Vc, proj, sc, mix, pos + 1, ctx); tick(4);
            }
            qmv<H>(l.out, mix, r, H); tick(5);
            k_resnorm<<<1, 256, 0, s>>>(h, r, l.post_norm, x, 1); tick(1);
            qmv<H>(l.gu, x, gu, N_GU); tick(6);
            k_act<<<INTER / 256, 256, 0, s>>>(gu, act); tick(1);
            qmv<INTER>(l.down, act, r, H); tick(7);
        }
        if (!head) return;
        k_resnorm<<<1, 256, 0, s>>>(h, r, norm, x, 1); tick(1);
        qmv<H>(embed, x, logits, V); tick(8);
        k_argmax<<<1, 1024, 0, s>>>(logits, tok, out, margin, out_step); tick(9);
    }
};

using clk = std::chrono::steady_clock;
static double ms(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

// v0.exe <weights dir> <new tokens> <prompt id> <prompt id> ...
int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "usage: v0 <weights dir> <new tokens> <id> [id ...]\n"); return 2; }
    const int n_new = atoi(argv[2]);
    std::vector<int> prompt;
    for (int i = 3; i < argc; ++i) prompt.push_back(atoi(argv[i]));
    Engine e;
    auto t0 = clk::now();
    e.load(argv[1], 4096);
    CK(cudaDeviceSynchronize());
    auto t1 = clk::now();
    // Prompt: one token at a time (v0 has no batched prefill). The last prompt token yields the first new token.
    for (size_t i = 0; i < prompt.size(); ++i) {
        CK(cudaMemcpyAsync(e.tok, &prompt[i], sizeof(int), cudaMemcpyHostToDevice, e.s));
        e.step((int)i, i + 1 == prompt.size(), 0);
    }
    CK(cudaStreamSynchronize(e.s));
    auto t2 = clk::now();
    // Decode: every step is enqueued without the host waiting; tokens go GPU -> GPU.
    for (int k = 1; k < n_new; ++k) e.step((int)prompt.size() + k - 1, true, k);
    CK(cudaStreamSynchronize(e.s));
    auto t3 = clk::now();
    std::vector<int> out(n_new);
    CK(cudaMemcpy(out.data(), e.out, n_new * sizeof(int), cudaMemcpyDeviceToHost));
    std::vector<float> mg(n_new);
    CK(cudaMemcpy(mg.data(), e.margin, n_new * sizeof(float), cudaMemcpyDeviceToHost));
    printf("MARGINS:");
    for (float v : mg) printf(" %.4f", v);
    printf("\n");
    if (getenv("ENGINE_PROFILE")) {
        // Profile pass: repeat decode steps with a sync after every kernel. Timings include the sync cost.
        const int steps = 32; e.profile = true; e.last = clk::now();
        for (int k = 0; k < steps; ++k) e.step((int)prompt.size() + n_new - 1 + k, true, 0);
        const char *names[10] = {"embed", "norm+act", "qmv in (qkv..)", "gdn", "attn prep+attn", "qmv out", "qmv gate+up", "qmv down", "qmv head", "argmax"};
        double total = 0; for (double v : e.prof) total += v;
        for (int i = 0; i < 10; ++i) printf("PROFILE: %-16s %9.1f us/step  %5.1f %%\n", names[i], e.prof[i] / steps, 100 * e.prof[i] / total);
        printf("PROFILE: %-16s %9.1f us/step\n", "total", total / steps);
    }
    printf("TOKENS:");
    for (int v : out) printf(" %d", v);
    printf("\n");
    printf("TIME: load %.0f ms, prompt %zu tokens %.2f ms (TTFT), decode %d tokens %.2f ms = %.1f tok/s (%.1f us/step)\n",
           ms(t0, t1), prompt.size(), ms(t1, t2), n_new - 1, ms(t2, t3), (n_new - 1) / ms(t2, t3) * 1e3, ms(t2, t3) / (n_new - 1) * 1e3);
    return 0;
}
