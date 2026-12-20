// The sparse attention of a wide piece by itself (m5_prompt_attn.cuh): its time at two lengths of conversation, and its
// choices and results against the same sums in double on the host. Queries, keys and values are made up; none are read.
//   m5_prompt_attn.exe [positions a piece, 16384]
// Build as m5_prompt_prod.cu.
#define M5_NO_MAIN
#include <cuda_fp8.h>
#include <functional>
#include "m5.cu"
namespace m5 {
#include "m5_prompt_prod.cuh"
#include "m5_prompt_attn.cuh"
__device__ uint64_t mix(uint64_t z) { z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
__device__ float gauss(uint64_t z) { z = mix(z); return sqrtf(-2.0f * logf(((uint32_t)z + 1.0f) / 4294967808.0f)) * cosf(6.2831853f * ((uint32_t)(z >> 32) / 4294967296.0f)); }
__global__ void k_made(uint16_t *y, size_t n, uint64_t seed, float f) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n) y[i] = fbits(bf16r(gauss(seed + i) * f, 1)) >> 16; }
__global__ void k_madef(float *y, size_t n, uint64_t seed, float f) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n) y[i] = gauss(seed + i) * f; }
// Choices that lie together, as a text's may: the last half of aTOPK positions and as many spread evenly over the earlier ones.
__global__ void k_near(int *ids, int pos0) {
    const int n = pos0 + blockIdx.x + 1, h = aTOPK / 2, old = n - h; if (n <= aTOPK) return; ids += (size_t)blockIdx.x * aTOPK;
    for (int i = threadIdx.x; i < aTOPK; i += 256) ids[i] = i < h ? (int)((long long)i * old / h) : old + i - h;
}
template <class T> T *dev(size_t n) { void *p; CK(cudaMalloc(&p, n * sizeof(T))); return (T *)p; }
template <class T> std::vector<T> host(const T *d, size_t n) { std::vector<T> h(n); CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost)); return h; }
double ms_of(const std::function<void()> &f, int runs = 7) {
    std::vector<double> t;
    for (int i = 0; i <= runs; ++i) { CK(cudaDeviceSynchronize()); const auto a = std::chrono::steady_clock::now(); f(); CK(cudaDeviceSynchronize()); if (i) t.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count()); }
    std::sort(t.begin(), t.end()); return t[t.size() / 2];
}
double of16(uint16_t v) { const uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }
}
int main(int argc, char **argv) {
    using namespace m5;
    const int P = argc > 1 ? atoi(argv[1]) : 16384, most = P * 4; if (P < 4096 || P % 1024) { fprintf(stderr, "positions: 4,096 or more, a multiple of 1,024\n"); return 1; }
    const auto grid256 = [](size_t n) { return (unsigned)((n + 255) / 256); };
    const float ascale = 1.0f / 16, iscale = (float)(1 / sqrt(512.0)); cudaStream_t sm; CK(cudaStreamCreate(&sm)); bool ok = true;
    uint16_t *q = dev<uint16_t>((size_t)P * aOUT), *iq = dev<uint16_t>((size_t)P * iH * iD), *K = dev<uint16_t>((size_t)most * aHD), *V = dev<uint16_t>((size_t)most * aHD), *IK = dev<uint16_t>((size_t)most * iD), *out = dev<uint16_t>((size_t)P * aOUT);
    float *w = dev<float>((size_t)P * iH), *sc = dev<float>((size_t)1024 * most); int *ids = dev<int>((size_t)P * aTOPK);
    const auto make = [&](uint16_t *y, size_t n, uint64_t seed, float f) { k_made<<<grid256(n), 256, 0, sm>>>(y, n, seed << 40, f); };
    make(q, (size_t)P * aOUT, 1, 2); make(iq, (size_t)P * iH * iD, 2, 1); make(K, (size_t)most * aHD, 3, 1); make(V, (size_t)most * aHD, 4, 1); make(IK, (size_t)most * iD, 5, 1); k_madef<<<grid256((size_t)P * iH), 256, 0, sm>>>(w, (size_t)P * iH, 6ull << 40, iscale);
    for (const int pos0 : {0, most - P}) {
        const int N = pos0 + P; double best = 1e9; std::vector<uint16_t> first; std::vector<int> firstid;
        printf("positions %d to %d\n", pos0, N - 1);
        for (const int st : {128, 256, 512, 1024}) {         // positions whose scores are held at a time
            const auto score = [&](int a) { k_iscore<<<dim3((N + AKEYS - 1) / AKEYS, (st + AP - 1) / AP), 256, 0, sm>>>(iq + (size_t)a * iH * iD, w + (size_t)a * iH, IK, pos0 + a, st, sc, most); };
            const auto choose = [&](int a) { k_iselect<<<st, 256, 0, sm>>>(sc, pos0 + a, most, ids + (size_t)a * aTOPK); };
            const double both = ms_of([&] { for (int a = 0; a < P; a += st) if (pos0 + a + st > aTOPK) { score(a); choose(a); } }, 5), alone = ms_of([&] { for (int a = 0; a < P; a += st) if (pos0 + a + st > aTOPK) score(a); }, 5);
            const double t = ms_of([&] { k_attn<<<P, 256, 0, sm>>>(q, K, V, ids, pos0, ascale, out); });
            printf("  %4d at a time: scores %7.3f ms, the choice %7.3f ms, attention %7.3f ms; all %d layers %7.1f ms\n", st, alone, both - alone, t, M5_SPARSE, M5_SPARSE * (both + t)); best = std::min(best, M5_SPARSE * (both + t));
            auto o = host(out, (size_t)P * aOUT); std::vector<int> id;
            for (int p = 0; p < P; p += 97) if (pos0 + p + 1 > aTOPK) { const auto r = host(ids + (size_t)p * aTOPK, aTOPK); id.insert(id.end(), r.begin(), r.end()); }
            if (first.empty()) { first = o; firstid = id; } else if (o != first || id != firstid) { printf("  NOT THE SAME BITS as with 128 at a time\n"); ok = false; }
        }
        { k_near<<<P, 256, 0, sm>>>(ids, pos0); const double t = ms_of([&] { k_attn<<<P, 256, 0, sm>>>(q, K, V, ids, pos0, ascale, out); }); printf("  attention over the last %d positions and %d spread over the others: %7.3f ms\n", aTOPK / 2, aTOPK / 2, t);
          for (int a = 0; a < P; a += 1024) if (pos0 + a + 1024 > aTOPK) { k_iscore<<<dim3((N + AKEYS - 1) / AKEYS, 1024 / AP), 256, 0, sm>>>(iq + (size_t)a * iH * iD, w + (size_t)a * iH, IK, pos0 + a, 1024, sc, most); k_iselect<<<1024, 256, 0, sm>>>(sc, pos0 + a, most, ids + (size_t)a * aTOPK); } }   // the choices as they were
        printf("  best %.1f ms of the budget's 1,160\n", best);
        const auto hK = host(K, (size_t)N * aHD), hV = host(V, (size_t)N * aHD), hI = host(IK, (size_t)N * iD);
        double worst = 0, far1 = 0; long long off = 0, values = 0; int other = 0, chosen = 0;
        for (const int p : {0, 1, 14, 600, 2046, 2047, 2048, 2049, 3333, P - 1}) {
            const int n = pos0 + p + 1; const auto hq = host(q + (size_t)p * aOUT, aOUT), hi = host(iq + (size_t)p * iH * iD, iH * iD); const auto hw = host(w + (size_t)p * iH, iH); std::vector<int> ix(n); for (int i = 0; i < n; ++i) ix[i] = i;
            if (n > aTOPK) {
                // the choice by the sums in double, and the card's own choice: it must be what a sort of the card's own scores gives
                std::vector<double> l(n, 0.0); for (int s = 0; s < n; ++s) for (int h = 0; h < iH; ++h) { double d = 0; for (int k = 0; k < iD; ++k) d += of16(hi[h * iD + k]) * of16(hI[(size_t)s * iD + k]); if (d > 0) l[s] += d * hw[h]; }
                k_iscore<<<dim3((N + AKEYS - 1) / AKEYS, 1), 256, 0, sm>>>(iq + (size_t)p * iH * iD, w + (size_t)p * iH, IK, pos0 + p, 1, sc, most); CK(cudaStreamSynchronize(sm)); const auto mine = host(sc, n);
                double e = 0, a = 0; for (int s = 0; s < n; ++s) { e += (mine[s] - l[s]) * (mine[s] - l[s]); a += l[s] * l[s]; } far1 = std::max(far1, sqrt(e / a));
                auto jx = ix; std::stable_sort(ix.begin(), ix.end(), [&](int x, int y) { return l[x] > l[y]; }); std::stable_sort(jx.begin(), jx.end(), [&](int x, int y) { return mine[x] > mine[y]; });
                ix.resize(aTOPK); jx.resize(aTOPK); std::sort(ix.begin(), ix.end()); std::sort(jx.begin(), jx.end()); const auto got = host(ids + (size_t)p * aTOPK, aTOPK);
                if (got != jx) { printf("  position %d: NOT the best of the card's own scores\n", n - 1); ok = false; }
                std::vector<int> both; std::set_intersection(ix.begin(), ix.end(), got.begin(), got.end(), std::back_inserter(both)); other += aTOPK - (int)both.size(); chosen += aTOPK; ix = got;
            }
            double e = 0, a = 0;
            for (int h = 0; h < aQH; ++h) {
                std::vector<double> s(ix.size()); double m = -1e300, z = 0;
                for (size_t i = 0; i < ix.size(); ++i) { double d = 0; for (int k = 0; k < aHD; ++k) d += of16(hq[h * aHD + k]) * of16(hK[(size_t)ix[i] * aHD + k]); s[i] = d * ascale; m = std::max(m, s[i]); }
                for (double &v : s) { v = exp(v - m); z += v; }
                for (int k = 0; k < aHD; ++k) { double d = 0; for (size_t i = 0; i < ix.size(); ++i) d += s[i] * of16(hV[(size_t)ix[i] * aHD + k]); d /= z; const double x = of16(first[((size_t)p * aQH + h) * aHD + k]) - d; e += x * x; a += d * d; ++values; off += bf16r((float)d, 1) != (float)(x + d); }
            }
            worst = std::max(worst, sqrt(e / a));
        }
        // a BF16 number is off by at most 2^-8 of itself, about 1.6e-3 rms: a result much past that has an error of its own
        printf("  from double: scores %.1e, results %.2e (rounding to BF16 alone is about 1.6e-3); %lld of %lld results are not the double sum's own rounding; %d of %d choices differ from the ones made in double\n", far1, worst, off, values, other, chosen); ok = ok && far1 < 1e-5 && worst < 2.4e-3 && off * 50 < values;
    }
    printf(ok ? "PASSED\n" : "FAILED\n"); return ok ? 0 : 1;
}
