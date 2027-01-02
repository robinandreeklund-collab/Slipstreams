// The products of a wide piece by themselves: m5_prompt_prod.cuh's four forms at the model's sizes, in time and in
// distance from the same product in double, with the token path's kernel beside it. The weights are made up; none are read.
//   m5_prompt_prod.exe [rows of text, 16384]
//   m5_prompt_prod.exe --in x w         a GDP block's own input and matrices: float32 x [P][nD], BF16 w [gC + gOUT][nD] (q, k, v, gate)
// Build as m5.cu, with -DM5_FLOAT_SUMS, the flags of m5-dims.txt and -gencode arch=compute_120a,code=sm_120a for -arch (the block-scaled products).
#define M5_NO_MAIN
#include <cuda_fp8.h>
#include <functional>
#include "m5.cu"
namespace m5 {
#include "m5_prompt_prod.cuh"
__device__ uint64_t mix(uint64_t z) { z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
__global__ void k_bits(uint64_t *y, size_t n, uint64_t seed) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n) y[i] = mix(seed + i); }
__global__ void k_gauss(float *y, size_t n, uint64_t seed) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i >= n) return; const uint64_t z = mix(seed + i);
    y[i] = sqrtf(-2.0f * logf(((uint32_t)z + 1.0f) / 4294967808.0f)) * cosf(6.2831853f * ((uint32_t)(z >> 32) / 4294967296.0f));
}
__global__ void k_scales(uint8_t *s, size_t n) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n) s[i] = 120 + mix(77 + i) % 5; }
__global__ void k_scalesf(float *s, size_t n) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n) s[i] = 0.0005f * (1.0f + (mix(99 + i) & 1023) / 1024.0f); }
__global__ void k_tobf(const float *x, uint16_t *y, size_t n) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n) y[i] = fbits(bf16r(x[i], 1)) >> 16; }
// The stored input as the floats it stands for.
__global__ void k_back(const uint8_t *a, const uint32_t *as, float *x, size_t n, int mx) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i >= n) return;
    x[i] = mx ? e4m3_val(a[i]) * e8m0_val(((const uint8_t *)as)[i >> 5]) : bitsf((uint32_t)((const uint16_t *)a)[i] << 16);
}
__global__ void k_same(const float *a, const float *b, size_t n, unsigned long long *bad) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n && fbits(a[i] + 0.0f) != fbits(b[i] + 0.0f)) atomicAdd(bad, 1ull); }
// A row of weight by a row of input in double: a warp each.
__global__ void k_exact(int kind, const uint8_t *W, const uint8_t *SC, int rows, int cols, const float *x, double *y) {
    const int r = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31; if (r >= rows) return; x += (size_t)blockIdx.y * cols; double a = 0;
    for (int c = lane; c < cols; c += 32) {
        const size_t i = (size_t)r * cols + c, b = (size_t)r * (cols / 32) + c / 32; double w;
        if (kind == P_FP8) w = (double)e4m3_val(W[i]) * e8m0_val(SC[b]); else if (kind == P_FP4) w = (double)e2m1_val(W[i >> 1] >> (c & 1) * 4 & 15) * e8m0_val(SC[b]);
        else if (kind == P_BF16) w = bitsf((uint32_t)((const uint16_t *)W)[i] << 16); else w = (double)(signed char)W[i] * ((const float *)SC)[b];
        a += w * x[c];
    }
    for (int o = 16; o; o >>= 1) a += __shfl_down_sync(0xffffffffu, a, o);
    if (lane == 0) y[(size_t)blockIdx.y * rows + r] = a;
}
// THE CEILING: the same 16 accumulators a warp and the same instruction, with nothing loaded. Products: blocks * 8 warps * 16 * n of them.
template <int KIND, bool LOW = false> __global__ void __launch_bounds__(256, 2) k_peak(float *y, int n, uint32_t v) {
    const uint4 a = make_uint4(v, v + 1, v + 2, v + 3); const uint2 b[4] = {make_uint2(v, v), make_uint2(v + 1, v), make_uint2(v, v + 1), make_uint2(v + 2, v)}; float4 c[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) c[i] = make_float4(0, 0, 0, 0);
    #pragma unroll 1
    for (int k = 0; k < n; ++k)
        #pragma unroll
        for (int i = 0; i < 16; ++i) { if (KIND == P_BF16) bf_step(c[i], a, b[i & 3]); else if (KIND == P_I16) { if (LOW) u8_step(*(int4 *)&c[i], a, b[i & 3]); else s8_step(*(int4 *)&c[i], a, b[i & 3]); } else mx_step(c[i], a, b[i & 3], 0x7F7F7F7Fu, 0x7F7F7F7Fu, i & 3, KIND == P_FP4); }
    float s = 0;
    #pragma unroll
    for (int i = 0; i < 16; ++i) s += c[i].x + c[i].y + c[i].z + c[i].w;
    if (s == 12345.0f) y[0] = s;                             // so the sums are wanted
}
__global__ void k_relu2f(const float *x, float *y, size_t n) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n) { const float z = fmaxf(clampc * tanhf(x[i] / clampc), 0.0f); y[i] = bf16r(z * z, 1); } }
__global__ void k_samew(const uint32_t *a, const uint32_t *b, size_t n, unsigned long long *bad) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n && a[i] != b[i]) atomicAdd(bad, 1ull); }
template <class T> T *dev(size_t n) { void *p; CK(cudaMalloc(&p, n * sizeof(T))); return (T *)p; }
template <class T> std::vector<T> host(const T *d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
double ms_of(const std::function<void()> &f, int runs = 9) {
    std::vector<double> t;
    for (int i = 0; i <= runs; ++i) {
        CK(cudaDeviceSynchronize()); const auto a = std::chrono::steady_clock::now(); f(); CK(cudaDeviceSynchronize());
        if (i) t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
    }
    std::sort(t.begin(), t.end()); return t[t.size() / 2];
}
double top_of(const std::vector<float> &a, const std::vector<double> &b, size_t row) {   // the largest single error, over its row's rms
    double t = 0; for (size_t i = 0; i + row <= b.size(); i += row) { double m = 0, q = 0; for (size_t j = i; j < i + row; ++j) { m = std::max(m, std::abs(a[j] - b[j])); q += b[j] * b[j]; } if (q > 0) t = std::max(t, m / std::sqrt(q / row)); } return t; }
double apart(const std::vector<float> &a, const std::vector<double> &b) { double e = 0, s = 0; for (size_t i = 0; i < b.size(); ++i) { const double d = a[i] - b[i]; e += d * d; s += b[i] * b[i]; } return std::sqrt(e / s); }
unsigned grid256(size_t n) { return (unsigned)((n + 255) / 256); }
}
int main(int argc, char **argv) {
    using namespace m5;
    std::vector<float> xin; std::vector<uint16_t> win;
    if (argc == 4 && std::string(argv[1]) == "--in") {
        const auto read = [](const char *n, auto &v) { std::ifstream f(n, std::ios::binary | std::ios::ate); if (!f) { fprintf(stderr, "cannot read %s\n", n); exit(1); } v.resize((size_t)f.tellg() / sizeof v[0]); f.seekg(0); f.read((char *)v.data(), v.size() * sizeof v[0]); };
        read(argv[2], xin); read(argv[3], win); if (win.size() != (size_t)(gC + gOUT) * nD) { fprintf(stderr, "the matrices have another size\n"); return 1; }
    }
    const bool own = !xin.empty(); const int R = own ? (int)(xin.size() / nD) : argc > 1 ? atoi(argv[1]) : 16384; if (!own && (R < 128 || R % 128)) { fprintf(stderr, "a multiple of 128\n"); return 1; }
    bool good = true; double total = 0; const cudaStream_t sm = 0;
    {
        int sms = 0; CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0)); float *y = dev<float>(1); const int n = 20000, nb = sms * 2;
        const double per = (double)nb * 8 * 16 * n, t0 = ms_of([&] { k_peak<P_FP8><<<nb, 256, 0, sm>>>(y, n, 0x10101010u); }), t1 = ms_of([&] { k_peak<P_FP4><<<nb, 256, 0, sm>>>(y, n, 0x10101010u); }), t2 = ms_of([&] { k_peak<P_BF16><<<nb, 256, 0, sm>>>(y, n, 0x3C003C00u); }), t3 = ms_of([&] { k_peak<P_I16><<<nb, 256, 0, sm>>>(y, n, 0x10101010u); }), t4 = ms_of([&] { k_peak<P_I16, true><<<nb, 256, 0, sm>>>(y, n, 0x10101010u); });
        printf("the ceiling, nothing loaded, %d SMs: FP8 %.0f T products/s, FP4 by FP8 %.0f, BF16 %.0f, s8 by s8 %.0f, u8 by s8 %.0f; a 16 by 8 bit product takes one of each: %.0f\n", sms, per * 4096 / t0 / 1e9, per * 4096 / t1 / 1e9, per * 2048 / t2 / 1e9, per * 4096 / t3 / 1e9, per * 4096 / t4 / 1e9, per * 4096 / (t3 + t4) / 1e9); CK(cudaFree(y));
    }
    struct Case { const char *name; int kind, rows, cols, layers; bool experts; };
    std::vector<Case> cases = {
        {"GDP q k v gate decay beta", P_I8, gC + gOUT + bR, nD, 32, false},      // decay and beta: 96 rows, a block's worth
        {"GDP out", P_I8, nD, gOUT, 32, false},
        {"GDP in, 16-bit input", P_I16, gC + gOUT + bR, nD, 32, false}, {"GDP out, 16-bit input", P_I16, nD, gOUT, 32, false},
        {"shared expert in", P_FP8, mSH, nD, 28, false}, {"shared expert out", P_FP8, nD, mSH, 28, false},
        {"dense in", P_FP8, fFF, nD, 4, false}, {"dense out", P_FP8, nD, fFF, 4, false},
        {"router", P_BF16, mE, nD, 28, false}, {"latent in", P_BF16, mEL, nD, 28, false}, {"latent out", P_BF16, nD, mEL, 28, false},
        {"experts in", P_FP4, mEH, mEL, 28, true}, {"experts out", P_FP4, mEL, mEH, 28, true}};
    if (own) cases = {{"GDP in, its own, BF16 input", P_I8, gC + gOUT, nD, 32, false}, {"GDP in, its own, 16-bit", P_I16, gC + gOUT, nD, 32, false}};
    for (const Case &c : cases) {
        const bool mx = c.kind <= P_FP4, f4 = c.kind == P_FP4; const int nw = c.experts ? mE : 1, cb = mx ? c.cols : c.cols * 2; const size_t wn = (size_t)c.rows * c.cols;
        const size_t wbytes = f4 ? wn / 2 : c.kind == P_BF16 ? wn * 2 : wn, sbytes = c.kind == P_I8 || c.kind == P_I16 ? wn / 32 * 4 : wn / 32;
        const int pairs = c.experts ? R * mEK : R, stored = c.experts && c.cols == mEL ? R : pairs;   // the latent rows are shared by a position's ten experts
        uint8_t *W = dev<uint8_t>(wbytes * nw), *SC = dev<uint8_t>(sbytes * nw), *A = dev<uint8_t>((size_t)stored * cb); uint32_t *as = dev<uint32_t>((size_t)stored * c.cols / (c.kind == P_I16 ? 32 : 128));
        const size_t an = (size_t)stored * c.cols; float *x = dev<float>(an);
        k_gauss<<<grid256(an), 256, 0, sm>>>(x, an, 1ull << 40); if (own) CK(cudaMemcpy(x, xin.data(), an * 4, cudaMemcpyHostToDevice));
        double tq = 0;
        if (mx) {
            tq = ms_of([&] { k_quant8<<<grid256(an / 4), 256, 0, sm>>>(x, A, as, an); });
            float *q = dev<float>(an), *b = dev<float>(an); unsigned long long *bad = dev<unsigned long long>(1); CK(cudaMemset(bad, 0, 8));
            k_mxfp8<<<grid256(an), 256, 0, sm>>>(x, q, (int)std::min<size_t>(an, 1u << 30)); k_back<<<grid256(an), 256, 0, sm>>>(A, as, b, an, 1); k_same<<<grid256(an), 256, 0, sm>>>(q, b, an, bad);
            const auto n = host(bad, 1)[0]; if (n) { good = false; printf("%s: %llu rounded inputs are not k_mxfp8's\n", c.name, n); }
            CK(cudaFree(q)); CK(cudaFree(b)); CK(cudaFree(bad));
        } else k_tobf<<<grid256(an), 256, 0, sm>>>(x, (uint16_t *)A, an);
        k_back<<<grid256(an), 256, 0, sm>>>(A, as, x, an, mx);
        if (c.kind == P_I16) tq = ms_of([&] { k_quant16<<<grid256(an / 4), 256, 0, sm>>>(x, A, (float *)as, an); });   // x stays the BF16 values: the distance has the rounding in it
        if (c.kind == P_FP8 || c.kind == P_BF16) {           // a weight as a rounded normal number
            float *g = dev<float>(wn); k_gauss<<<grid256(wn), 256, 0, sm>>>(g, wn, 2ull << 40);
            if (mx) k_quant8<<<grid256(wn / 4), 256, 0, sm>>>(g, W, (uint32_t *)SC, wn); else k_tobf<<<grid256(wn), 256, 0, sm>>>(g, (uint16_t *)W, wn);
            CK(cudaDeviceSynchronize()); CK(cudaFree(g));
        } else {
            k_bits<<<grid256(wbytes * nw / 8), 256, 0, sm>>>((uint64_t *)W, wbytes * nw / 8, 3ull << 40);
            if (f4) k_scales<<<grid256(sbytes * nw), 256, 0, sm>>>(SC, sbytes * nw); else k_scalesf<<<grid256(sbytes / 4), 256, 0, sm>>>((float *)SC, sbytes / 4);
            if (own) { uint16_t *b = dev<uint16_t>(wn); CK(cudaMemcpy(b, win.data(), wn * 2, cudaMemcpyHostToDevice)); k_i8pack<<<grid256(wn / 32), 256, 0, sm>>>(b, (int8_t *)W, (float *)SC, wn / 32); CK(cudaDeviceSynchronize()); CK(cudaFree(b)); }
        }
        std::vector<PTask> tasks; std::vector<int> ids(pairs); std::vector<std::pair<int, int>> of;   // the expert and first row of some
        if (c.experts) {                                     // the positions spread unevenly: an expert has half to one and a half times its share
            uint64_t z = 5; int at = 0; const int share = pairs / mE;
            for (int e = 0; e < mE; ++e) {
                z = z * 6364136223846793005ull + 1442695040888963407ull; const int left = mE - 1 - e, n = e == mE - 1 ? pairs - at : std::min(share / 2 + (int)((z >> 33) % (share + 1)), pairs - at - left);
                if (e < 2) of.push_back({e, at});
                for (int a = 0; a < n; a += bR) tasks.push_back({W + wbytes * e, SC + sbytes * e, at + a, std::min(bR, n - a)});
                at += n;
            }
            for (int i = 0; i < pairs; ++i) ids[i] = (int)((i * 7919ull) % stored);
        } else { for (int a = 0; a < R; a += bR) tasks.push_back({W, SC, a, std::min(bR, R - a)}); of.push_back({0, 0}); }
        PTask *dt = dev<PTask>(tasks.size()); CK(cudaMemcpy(dt, tasks.data(), tasks.size() * sizeof(PTask), cudaMemcpyHostToDevice));
        int *di = nullptr; if (stored != pairs) { di = dev<int>(pairs); CK(cudaMemcpy(di, ids.data(), (size_t)pairs * 4, cudaMemcpyHostToDevice)); }
        float *y = dev<float>((size_t)pairs * c.rows); const int nt = (int)tasks.size(), wt = c.rows / bR;
        const auto go = [&](bool turn) {
            const auto with = [&](auto k) {
                constexpr int K = decltype(k)::value;
                if (turn) k_prod<K, true><<<dim3(nt, wt), 256, 0, sm>>>(dt, A, as, di, cb, y, c.rows, 0); else k_prod<K, false><<<dim3(wt, nt), 256, 0, sm>>>(dt, A, as, di, cb, y, c.rows, 0); };
            if (c.kind == P_FP8) with(std::integral_constant<int, P_FP8>()); else if (f4) with(std::integral_constant<int, P_FP4>());
            else if (c.kind == P_BF16) with(std::integral_constant<int, P_BF16>()); else if (c.kind == P_I16) with(std::integral_constant<int, P_I16>()); else with(std::integral_constant<int, P_I8>());
        };
        const double t0 = ms_of([&] { go(false); }), t1 = ms_of([&] { go(true); }), t = std::min(t0, t1);
        double th = 0;
        if (f4 && di) {                                      // the hidden rows rounded in the product, against the product, the activation and the rounding one after another
            const size_t n = (size_t)pairs * c.rows; uint8_t *hc = dev<uint8_t>(n), *hs = dev<uint8_t>(n / 32), *qc = dev<uint8_t>(n), *qs = dev<uint8_t>(n / 32); unsigned long long *bad = dev<unsigned long long>(1); CK(cudaMemset(bad, 0, 8));
            th = ms_of([&] { k_prod<P_FP4, false, true><<<dim3(wt, nt), 256, 0, sm>>>(dt, A, as, di, cb, nullptr, c.rows, 1, hc, hs); });
            float *h = dev<float>(n); k_relu2f<<<grid256(n), 256, 0, sm>>>(y, h, n); k_quant8<<<grid256(n / 4), 256, 0, sm>>>(h, qc, (uint32_t *)qs, n);
            k_samew<<<grid256(n / 4), 256, 0, sm>>>((uint32_t *)hc, (uint32_t *)qc, n / 4, bad); k_samew<<<grid256(n / 128), 256, 0, sm>>>((uint32_t *)hs, (uint32_t *)qs, n / 128, bad);
            const auto w = host(bad, 1)[0]; if (w) { good = false; printf("the hidden rows: %llu words are not those of the three steps\n", w); }
            printf("%-26s with the activation and the rounding in the product: %.3f ms a layer\n", c.name, th);
            for (void *q : {(void *)hc, (void *)hs, (void *)qc, (void *)qs, (void *)bad, (void *)h}) CK(cudaFree(q));
        }
        double e0 = 0, e1 = 0, m0 = 0; const int np = own ? R : 64; float *xs = dev<float>((size_t)np * c.cols), *ys = dev<float>((size_t)np * c.rows); double *yd = dev<double>((size_t)np * c.rows);
        for (const auto &o : of) {                           // 64 rows against double, and the token path's kernel against the same
            for (int p = 0; p < np; ++p) CK(cudaMemcpy(xs + (size_t)p * c.cols, x + (size_t)(di ? ids[o.second + p] : o.second + p) * c.cols, (size_t)c.cols * 4, cudaMemcpyDeviceToDevice));
            k_exact<<<dim3((c.rows + 7) / 8, np), 256, 0, sm>>>(c.kind, W + wbytes * o.first, SC + sbytes * o.first, c.rows, c.cols, xs, yd);
            const int kinds[] = {W_E4M3, W_MXFP4, W_BF16, W_I8, W_I8}; LinSetB L = {}; L.L.w[0] = W + wbytes * o.first; L.L.sc[0] = SC + sbytes * o.first; L.L.x[0] = xs; L.L.y[0] = ys; L.L.kind[0] = kinds[c.kind];
            L.L.end[0] = c.rows; L.L.cols[0] = c.cols; L.L.n = 1; L.xs[0] = c.cols; L.ys[0] = c.rows; L.P = np; k_linsb<<<dim3((c.rows + 7) / 8, (np + LB - 1) / LB), BT, 0, sm>>>(L); CK(cudaDeviceSynchronize());
            const auto d = host(yd, (size_t)np * c.rows); const auto mine = host(y + (size_t)o.second * c.rows, d.size()); m0 = std::max(m0, top_of(mine, d, c.rows)); e0 = std::max(e0, apart(mine, d)); e1 = std::max(e1, apart(host(ys, d.size()), d));
        }
        good &= e0 <= 1e-5;
        const double ops = (double)pairs * wn; if (c.kind != P_I8) total += ((th > 0 ? th : t) + (c.experts && !di ? 0 : tq)) * c.layers;   // the hidden rows come rounded from the product before
        printf("%-26s %6d x %5d: %7.3f ms a layer (the other order %7.3f), %4.0f T products/s, rounding the input %.3f ms; from double %.1e (the largest, over its row's rms, %.1e), the token path's kernel %.1e\n", c.name, c.rows, c.cols, t, std::max(t0, t1), ops / t / 1e9, tq, e0, m0, e1);
        for (void *p : {(void *)W, (void *)SC, (void *)A, (void *)as, (void *)x, (void *)dt, (void *)di, (void *)y, (void *)xs, (void *)ys, (void *)yd}) if (p) CK(cudaFree(p));
    }
    // the GDP products are counted in the 16-bit form
    printf("all layers, %d rows: %.0f ms = %.0f tokens/s if nothing else took time\n", R, total, R / total * 1e3);
    printf(good ? "PASSED: within 1e-5 of double\n" : "NOT PASSED\n"); return good ? 0 : 2;
}
