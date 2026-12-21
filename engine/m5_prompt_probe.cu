// The GDP state of a long read by itself: the token path's recurrence (k_gdp_pre, k_gdp_rec) beside m5_prompt.cuh's groups
// of eight, in time a step and layer and in distance from the same recurrence in double. No weights are read.
//   m5_prompt_probe.exe [--in file]     file: int32 P, then float32 cv [P][gC], decay [P][gH], beta [P][gH * gHH], alog [gH], dtb [gH],
//                                     and, if they are there, the state before the first position and the one after the last, [gH][gV][gK] each, or the last alone
//   m5_prompt_probe.exe --shared-check    bitwise VB16 reduction check on synthetic inputs
// Build as m5.cu, with -DM5_FLOAT_SUMS and the flags of m5-dims.txt.
#define M5_NO_MAIN
#include <functional>
#include "m5.cu"
namespace m5 {
#include "m5_prompt.cuh"
__device__ float gauss(uint64_t z) {                         // a number of its own for every z
    z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; z ^= z >> 31;
    const float u = ((uint32_t)z + 1.0f) / 4294967808.0f, v = (uint32_t)(z >> 32) / 4294967296.0f;
    return sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
}
// [P][n]: a part rho of the variance is the same at every position, so the keys of a head point much the same way.
__global__ void k_fill(float *y, int P, int n, float rho, float scale, uint64_t seed) {
    const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; if (i >= (size_t)P * n) return;
    y[i] = bf16r(scale * (sqrtf(rho) * gauss(seed + i % n) + sqrtf(1.0f - rho) * gauss(seed + 1000003 + i)), 1);
}
// The recurrence in double from the same inputs: what both are measured against.
__global__ void k_gdp_ref(double *S, const float *cv, const float *decay, const float *beta, const float *alog, const float *dtb, double *out, double oscale, int P) {
    const int h = blockIdx.x, t = threadIdx.x, v = t / gRT, jt = t % gRT, l0 = (t & 31) - jt; constexpr int N = gK / gRT;
    double *row = S + ((size_t)h * gV + v) * gK, r[N];
    for (int i = 0; i < N; ++i) r[i] = row[jt + i * gRT];
    for (int p = 0; p < P; ++p) {
        const float *c = cv + (size_t)p * gC; const double g = exp(-exp((double)alog[h]) * log1p(exp((double)decay[(size_t)p * gH + h] + (double)dtb[h])));
        for (int i = 0; i < N; ++i) r[i] *= g;
        for (int j = 0; j <= gHH; ++j) {
            const float *k = j < gHH ? c + gQ + (size_t)(h * gHH + j) * gK : c + (size_t)h * gK; double q = 0, a = 0;
            for (int i = 0; i < N; ++i) { const double z = k[jt + i * gRT]; q += z * z; a += r[i] * z; }
            double sq = 0, d = 0; for (int i = 0; i < gRT; ++i) { sq += __shfl_sync(0xffffffffu, q, l0 + i); d += __shfl_sync(0xffffffffu, a, l0 + i); }
            const double rn = 1.0 / sqrt(sq + 1e-6); d *= rn;
            if (j == gHH) { if (!jt) out[(size_t)p * gOUT + h * gV + v] = d * oscale; continue; }
            const double b = 1.0 / (1.0 + exp(-(double)beta[((size_t)p * gH + h) * gHH + j])) * (c[gQ + gKK + (size_t)(h * gHH + j) * gV + v] - d) * rn;
            for (int i = 0; i < N; ++i) r[i] += b * k[jt + i * gRT];
        }
    }
    for (int i = 0; i < N; ++i) row[jt + i * gRT] = r[i];
}
template <class T> T *dev(size_t n) { void *p; CK(cudaMalloc(&p, n * sizeof(T))); return (T *)p; }
template <class T> std::vector<T> host(const T *d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
double ms_of(const std::function<void()> &f, int runs = 9) {  // the median, the card idle before each
    std::vector<double> t;
    for (int i = 0; i <= runs; ++i) {
        CK(cudaDeviceSynchronize()); const auto a = std::chrono::steady_clock::now(); f(); CK(cudaDeviceSynchronize());
        if (i) t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count());
    }
    std::sort(t.begin(), t.end()); return t[t.size() / 2];
}
struct Far { double rms, top; size_t codes; };               // over the reference's rms; BF16 codes that are not the reference's
Far apart(const std::vector<float> &a, const std::vector<double> &b) {
    double e = 0, s = 0, m = 0; size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) { const double d = a[i] - b[i]; e += d * d; s += b[i] * b[i]; m = std::max(m, std::abs(d)); n += bf16r(a[i], 1) != bf16r((float)b[i], 1); }
    const double r = std::sqrt(s / a.size()); return {std::sqrt(e / a.size()) / r, m / r, n};
}
}
int main(int argc, char **argv) {
    using namespace m5;
    const bool shared_check = argc == 2 && std::string(argv[1]) == "--shared-check";
    int P = shared_check ? 4100 : 16384; FILE *f = argc > 2 && std::string(argv[1]) == "--in" ? fopen(argv[2], "rb") : nullptr;
    if (argc > 1 && !f && !shared_check) { fprintf(stderr, "usage: m5_prompt_probe [--in file | --shared-check]\n"); return 1; }
    if (f && (fread(&P, 4, 1, f) != 1 || P < 1 || P > 16384)) { fprintf(stderr, "the file's first number is its positions, 1 to 16384\n"); return 1; }
    const size_t nS_ = (size_t)gH * gV * gK, nO = (size_t)P * gOUT; const float osc = (float)(1.0 / std::sqrt((double)gK)); const cudaStream_t sm = 0;
    float *cv = dev<float>((size_t)P * gC), *dec = dev<float>((size_t)P * gH), *bet = dev<float>((size_t)P * gH * gHH), *alog = dev<float>(gH), *dtb = dev<float>(gH);
    float *S = dev<float>(nS_), *o = dev<float>(nO), *pre = dev<float>((size_t)P * gH * gPRE); double *Sd = dev<double>(nS_), *od = dev<double>(nO); GdCo *co = dev<GdCo>(gdp_coefs(P));
    std::vector<float> first(nS_, 0.0f), last; const auto zero = [&]() { CK(cudaMemcpy(S, first.data(), nS_ * 4, cudaMemcpyHostToDevice)); };
    const auto old_way = [&](int n, int bf) { k_gdp_pre<<<dim3(gH, n), BT, 0, sm>>>(cv, dec, bet, alog, dtb, pre); k_gdp_rec<<<gH, BT, 0, sm>>>(S, pre, cv, o, osc, bf, n); };
    const auto groups = [&](int vb, int a, int n, int bf) {
        const auto go = [&](auto t) { gdp_prompt<decltype(t)::value>(S, cv + (size_t)a * gC, dec + (size_t)a * gH, bet + (size_t)a * gH * gHH, alog, dtb, co, o + (size_t)a * gOUT, osc, bf, n, sm); };
        if (vb == 16) go(std::integral_constant<int, 16>()); else if (vb == 8) go(std::integral_constant<int, 8>()); else if (vb == 4) go(std::integral_constant<int, 4>()); else go(std::integral_constant<int, 32>());
    };
    bool good = true;
    for (int kind = 0; kind < (f ? 1 : 3); ++kind) {
        const float rho = kind == 0 ? 0.0f : kind == 1 ? 0.5f : 0.95f;
        if (f) {
            const auto take = [&](float *d, size_t n) { std::vector<float> h(n); if (fread(h.data(), 4, n, f) != n) { fprintf(stderr, "the file is short\n"); exit(1); } CK(cudaMemcpy(d, h.data(), n * 4, cudaMemcpyHostToDevice)); };
            take(cv, (size_t)P * gC); take(dec, (size_t)P * gH); take(bet, (size_t)P * gH * gHH); take(alog, gH); take(dtb, gH);
            std::vector<float> a(nS_), b(nS_); if (fread(a.data(), 4, nS_, f) == nS_) { if (fread(b.data(), 4, nS_, f) == nS_) { first = a; last = b; } else last = a; }
            printf("recorded, %d positions\n", P);
        } else {
            const auto fill = [&](float *y, int n, float r, float s, uint64_t seed) { k_fill<<<(unsigned)(((size_t)P * n + 255) / 256), 256, 0, sm>>>(y, P, n, r, s, seed << 40); };
            fill(cv, gC, rho, 1, 1); fill(dec, gH, 0, 0.5f, 2); fill(bet, gH * gHH, 0, 1, 3);
            float al[gH], dt[gH]; for (int h = 0; h < gH; ++h) { const double y = 0.001 * std::pow(100.0, (h + 0.5) / gH); al[h] = std::log(1.0f + h % 4); dt[h] = (float)std::log(std::expm1(y)); }
            CK(cudaMemcpy(alog, al, sizeof al, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dtb, dt, sizeof dt, cudaMemcpyHostToDevice));
            printf("made up, the keys' common part %.2f, %d positions\n", rho, P);
        }
        if (shared_check) {
            for (size_t j = 0; j < nS_; ++j) first[j] = float(int(j % 127) - 63) / 128.f;
            for (int n : {1, 3, 7, 8, 9, 16, 17, 3072, 3696, 4095, 4096, 4097, 4099}) for (int bf : {0, 1}) {
                const size_t len = (size_t)n * gOUT;
                zero(); CK(cudaMemset(o, 0x55, (len + gOUT) * sizeof(float)));
                gdp_prompt<16,0,true>(S, cv, dec, bet, alog, dtb, co, o, osc, bf, n, sm);
                const auto ref = host(o, len + gOUT), state = host(S, nS_);
                zero(); CK(cudaMemset(o, 0xaa, len * sizeof(float)));
                gdp_prompt<16,0,true,true>(S, cv, dec, bet, alog, dtb, co, o, osc, bf, n, sm);
                const auto out = host(o, len + gOUT), end = host(S, nS_);
                if (memcmp(ref.data(), out.data(), out.size() * sizeof(float)) ||
                    memcmp(state.data(), end.data(), nS_ * sizeof(float)) ||
                    std::any_of(out.begin() + len, out.end(), [](float x) { return memcmp(&x, "UUUU", 4) != 0; })) {
                    fprintf(stderr, "shared reduction mismatch at rho=%g n=%d bf=%d\n", rho, n, bf);
                    return 2;
                }
            }
            printf("PASS shared reduction, output, guard and state at rho=%g\n", rho);
            continue;
        }
        if (f) for (int n : {512, 1024, 2048}) if (n < P) {  // does the distance grow with the text?
            const std::vector<double> d(first.begin(), first.end()); CK(cudaMemcpy(Sd, d.data(), nS_ * 8, cudaMemcpyHostToDevice));
            k_gdp_ref<<<gH, BT, 0, sm>>>(Sd, cv, dec, bet, alog, dtb, od, osc, n); CK(cudaDeviceSynchronize()); const auto rs = host(Sd, nS_), ro = host(od, (size_t)n * gOUT);
            zero(); old_way(n, 0); const Far a = apart(host(S, nS_), rs), b = apart(host(o, ro.size()), ro); zero(); groups(16, 0, n, 0); const Far c = apart(host(S, nS_), rs), e = apart(host(o, ro.size()), ro);
            printf("  after %4d: state rms, token path %.2e, groups %.2e; output rms %.2e, %.2e\n", n, a.rms, c.rms, b.rms, e.rms);
        }
        { const std::vector<double> d(first.begin(), first.end()); CK(cudaMemcpy(Sd, d.data(), nS_ * 8, cudaMemcpyHostToDevice)); } k_gdp_ref<<<gH, BT, 0, sm>>>(Sd, cv, dec, bet, alog, dtb, od, osc, P); CK(cudaDeviceSynchronize());
        const auto rs = host(Sd, nS_), ro = host(od, nO);
        const auto say = [&](const char *name, const std::vector<float> &s, const std::vector<float> &y) {
            const Far a = apart(s, rs), b = apart(y, ro);
            printf("  %-12s from double: state rms %.2e top %.2e, output rms %.2e top %.2e, BF16 output codes that differ %.4f %%\n", name, a.rms, a.top, b.rms, b.top, 100.0 * b.codes / y.size()); return b.rms; };
        zero(); old_way(P, 0); const double e0 = say("token path", host(S, nS_), host(o, nO));
        if (!last.empty()) { const bool same = host(S, nS_) == last; good &= same; printf("  the engine's own last state: the token path here has %s\n", same ? "its bits" : "OTHER BITS"); say("the engine's", last, host(o, nO)); }
        zero(); groups(16, 0, P, 0); const auto s1 = host(S, nS_), o1 = host(o, nO); const double e1 = say("groups of 8", s1, o1);
        good &= e1 <= 2 * e0;
        for (int vb : {8, 4}) {                              // 8 or 4 rows a block: the parts of a row summed in another order
            zero(); groups(vb, 0, P, 0); char nm[24]; snprintf(nm, sizeof nm, "%d rows a block", vb); const auto sv = host(S, nS_), ov = host(o, nO); const double ev = say(nm, sv, ov); good &= ev <= 2 * e0;
            CK(cudaMemset(o, 0, nO * 4)); zero(); for (int a = 0; a < P; a += 512) groups(vb, a, std::min(512, P - a), 0);
            const bool same = host(S, nS_) == sv && host(o, nO) == ov; good &= same; printf("    in pieces of 512: %s\n", same ? "the same bits" : "OTHER BITS");
        }
        if (!last.empty()) { const Far a = apart(s1, std::vector<double>(last.begin(), last.end())); printf("  groups of 8 from the engine's own last state: rms %.2e top %.2e\n", a.rms, a.top); }
        for (int cut : {4096, 512, 8}) {
            CK(cudaMemset(o, 0, nO * 4)); zero(); for (int a = 0; a < P; a += cut) groups(16, a, std::min(cut, P - a), 0);
            const bool same = host(S, nS_) == s1 && host(o, nO) == o1; good &= same; printf("  pieces of %d: %s\n", cut, same ? "the same bits" : "OTHER BITS");
        }
    }
    if (shared_check) return 0;
    printf("time, the output rounded to BF16, us a step and layer (the whole budget of 14,068 tokens/s is 71 us a position, 2.2 a layer)\n");
    for (int n : {512, 4096, 16384}) {
        if (n > P) break;
        const int c = std::min(n, PW);
        const double a = ms_of([&] { old_way(n, 1); }), b = ms_of([&] { groups(32, 0, n, 1); }), d = ms_of([&] { groups(16, 0, n, 1); }), d8 = ms_of([&] { groups(8, 0, n, 1); }), d4 = ms_of([&] { groups(4, 0, n, 1); });
        const double e = ms_of([&] { k_gdp_coef<<<dim3(gH, (c + pG - 1) / pG), 128, 0, sm>>>(cv, dec, bet, alog, dtb, co, c); });
        printf("  %5d rows: token path %.3f | groups, 32 rows a block %.3f, 16 rows %.3f, 8 rows %.3f, 4 rows %.3f (the scalars alone %.3f)\n", n, a * 1e3 / n, b * 1e3 / n, d * 1e3 / n, d8 * 1e3 / n, d4 * 1e3 / n, e * 1e3 / c);
    }
    printf(good ? "PASSED: at most twice the token path's distance, and the cut does not show\n" : "NOT PASSED\n");
    return good ? 0 : 2;
}
