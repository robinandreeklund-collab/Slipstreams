// What a Radeon can give this engine, measured before the engine is built: the product kernel's answers against plain
// C++, the bandwidth a kernel reaches, the product kernel's rate from memory and from the cache, what a dispatch costs,
// and how the rate holds up over time. Uses random tiles, so it needs no weight files.
//
//   vk-probe.exe --matrix <q-tag.bin> <offsets of .Q .R .G> <N> <K> <3 or 4> <x.bin> <y.bin>     one product on real weights (tools/vk_check.py)
//   vk-probe.exe [--device <part of the name>] [--mb <weights to read, default 1536>] [--seconds <long run, default 60>] [--check]
//
// --check: the answers only. Exits with 1 when one differs.
#include "vk.h"
#include "kernels.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <random>

struct PMul { VkDeviceAddress T, x8, xt, srow, y; int N, K, ystride, pad; VkDeviceAddress jobs; };
struct PEmit { VkDeviceAddress x, sign, x8, xt; int stride, per; VkDeviceAddress st; };
struct PRead { VkDeviceAddress p, o; uint32_t first, pad; };
struct PTiny { VkDeviceAddress p; };

static int words(int code) { return code == 3 ? 28 : 32; }
static float centre(int code) { return code == 3 ? 21.0f : 28.5f; }

// The value of every weight of a matrix, by the rules of engine/qformat.py and not by the shader's: [N][K].
static std::vector<uint8_t> decode(const uint32_t *T, int N, int K, int code) {
    static const uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u}, K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    const int W = words(code), ks = code == 3 ? 6 : 8, L = code == 3 ? 24 : 32, cw = code == 3 ? 12 : 16;
    std::vector<uint8_t> q((size_t)N * K);
    for (int rs = 0; rs < N / 16; ++rs) for (int kt = 0; kt < K / 512; ++kt) for (int lane = 0; lane < 32; ++lane) {
        uint32_t w[32]; const uint32_t *t0 = T + ((size_t)rs * (K / 512) + kt) * W * 32;
        for (int i = 0; i < W; ++i) w[i] = t0[(i / 4 * 32 + lane) * 4 + i % 4];
        const int g = lane >> 2, t = lane & 3;
        for (int st = 0; st < 64; ++st) {
            uint64_t win = 0;                                // the window is gathered a bit at a time
            for (int b = 0; b < L; ++b) { const int at = ((63 - st) * ks + b) % (cw * 32); win |= (uint64_t)(w[at >> 5] >> (at & 31) & 1) << b; }
            const uint32_t x = (uint32_t)win, a = x * K0[st & 3], m = st >> 2, i = st & 3;
            for (int v = 0; v < 4; ++v) {
                const uint32_t ab = a >> (8 * v) & 255; uint32_t c = (ab & 15) + (ab >> 4);
                if (code == 4) c += (x * K1[i]) >> (8 * v) & 15;
                const uint32_t fine = w[cw + m] >> (8 * v + 2 * i) & 3;
                q[(size_t)(rs * 16 + (i & 1) * 8 + g) * K + kt * 512 + m * 32 + (i >> 1) * 16 + t * 4 + v] = (uint8_t)(c + 4 * fine);
            }
        }
    }
    return q;
}

static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }

struct Bench {
    Gpu g; std::mt19937 rng{12345};
    Kernel emit(int K) { return g.kernel(spv_emit, sizeof spv_emit, sizeof(PEmit), {256, (uint32_t)K}); }
    Kernel mmq(int code, int SL, int NO) { return g.kernel(spv_mmq, sizeof spv_mmq, sizeof(PMul), {(uint32_t)SL * 32, (uint32_t)code, (uint32_t)SL, (uint32_t)NO}); }

    bool check(int code, int N, int K, int SL, int NO) {
        Buf T = g.alloc((size_t)N / 16 * (K / 512) * words(code) * 128), x = g.alloc((size_t)NO * K * 4), sign = g.alloc(K * 4), x8 = g.alloc((size_t)NO * K), xt = g.alloc(NO * 8), sr = g.alloc(N * 4), y = g.alloc((size_t)NO * N * 4, true);
        std::vector<uint32_t> t(T.n / 4); for (auto &v : t) v = rng(); memcpy(T.p, t.data(), T.n);
        std::normal_distribution<float> nd; std::vector<float> xs(NO * K), sg(K), rs(N);
        for (auto &v : xs) v = nd(rng); for (auto &v : sg) v = (rng() & 1 ? 1.0f : -1.0f) / std::sqrt((float)K); for (auto &v : rs) v = 0.001f + 0.001f * (rng() % 1000);
        memcpy(x.p, xs.data(), x.n); memcpy(sign.p, sg.data(), sign.n); memcpy(sr.p, rs.data(), sr.n);
        Kernel ke = emit(K), km = mmq(code, SL, NO);
        { Rec r(g); r.run(ke, PEmit{x.a, sign.a, x8.a, xt.a, K, 0}, NO); r.wait(); r.run(km, PMul{T.a, x8.a, xt.a, sr.a, y.a, N, K, N, 0}, N / 16); r.end(); r.go(); }
        const auto q = decode(t.data(), N, K, code); const uint32_t *gw = (const uint32_t *)x8.p; const float *gy = (const float *)y.p;
        size_t badx = 0, bady = 0; double worst = 0;
        for (int o = 0; o < NO; ++o) {
            std::vector<float> a(K); for (int i = 0; i < K; ++i) a[i] = xs[o * K + i] * sg[i];
            for (int h = 1; h < K; h *= 2) for (int b = 0; b < K; b += 2 * h) for (int i = b; i < b + h; ++i) { const float u = a[i], v = a[i + h]; a[i] = u + v; a[i + h] = u - v; }
            float mx = 0; for (float v : a) mx = std::max(mx, std::fabs(v));
            const float inv = 127.0f / mx; std::vector<int> xi(K); int sum = 0;
            for (int i = 0; i < K; ++i) { xi[i] = (int)std::nearbyint(a[i] * inv); sum += xi[i]; }
            std::vector<int> dev(K);                         // the device's int8 values; the sums below use them, so one rounding does not hide a wrong product
            for (int w = 0; w < K / 4; ++w) { const uint32_t v = gw[o * (K / 4) + (w & ~127) + (w & 3) * 32 + ((w >> 2) & 31)]; for (int j = 0; j < 4; ++j) { dev[w * 4 + j] = (int8_t)(v >> (8 * j)); badx += dev[w * 4 + j] != xi[w * 4 + j]; } }
            sum = 0; for (int v : dev) sum += v;
            const float sc = ((const float *)xt.p)[2 * o + 1], c = centre(code) * (float)sum; int dsum; memcpy(&dsum, (const char *)xt.p + 8 * o, 4); badx += dsum != sum;
            worst = std::max(worst, (double)std::fabs(sc / (mx * (1.0f / 127.0f)) - 1));
            for (int n = 0; n < N; ++n) { int s = 0; for (int k = 0; k < K; ++k) s += (int)q[(size_t)n * K + k] * dev[k]; const float e = ((float)s - c) * (sc * rs[n]); bady += memcmp(&e, &gy[o * N + n], 4) != 0; }
        }
        const bool ok = !bady && badx * 1000 <= (size_t)NO * K && worst < 1e-5;
        printf("  t%s %5d x %4d, %d subgroup%s, %d column%s: %zu of %d int8 values and %zu of %d sums differ, scale off by %.1e  %s\n", code == 3 ? "3p5" : "4  ", N, K, SL, SL > 1 ? "s" : " ", NO, NO > 1 ? "s" : " ", badx, NO * K, bady, NO * N, worst, ok ? "ok" : "WRONG");
        g.free(ke); g.free(km); for (Buf *b : {&T, &x, &sign, &x8, &xt, &sr, &y}) g.free(*b); return ok;
    }

    // GB/s of `rec` over `bytes`, the median of some submits. The stamps are round the work.
    double rate(Rec &r, double bytes, int times = 7) { std::vector<double> v; r.go(); for (int i = 0; i < times; ++i) { r.go(); v.push_back(bytes / r.us(0, 1) / 1e3); } return median(v); }

    // Weights of mb MB in pieces the size of a layer's, read by the product once: one column, or NO.
    double product(const std::vector<Buf> &W, size_t bytes, int code, int K, int SL, int NO, int repeat = 1) {
        const size_t set = (size_t)(K / 512) * words(code) * 128; const int N = (int)std::min<size_t>(bytes / set * 16, 65536 * 8);
        Buf x8 = g.alloc((size_t)NO * K), xt = g.alloc(NO * 8), sr = g.alloc(N * 4), y = g.alloc((size_t)NO * N * 4); memset(x8.p, 1, x8.n); memset(xt.p, 0, xt.n); memset(sr.p, 0, sr.n);
        Kernel k = mmq(code, SL, NO); double did = 0, out;
        { Rec r(g); r.stamp();
          for (int rep = 0; rep < repeat; ++rep) { size_t left = bytes; for (const Buf &b : W) for (size_t o = 0; o + set <= b.n && left >= set;) {
              const size_t sets = std::min<size_t>({(size_t)N / 16, (b.n - o) / set, left / set}); r.run(k, PMul{b.a + o, x8.a, xt.a, sr.a, y.a, N, K, N, 0}, (uint32_t)sets);
              o += sets * set; left -= sets * set; did += (double)(sets * set); }
            if (repeat > 1) r.wait(); }
          r.wait(); r.stamp(); r.end(); out = rate(r, did); }
        g.free(k); for (Buf *b : {&x8, &xt, &sr, &y}) g.free(*b); return out;
    }
};

// What a chain of stages costs: the same stages alone and in turns, each waiting for the one before. us a link.
static void chain(Bench &b) {
    Gpu &g = b.g; const int L = 240; Buf W = g.alloc((size_t)1 << 30), x = g.alloc(1 << 20), x8 = g.alloc(1 << 16), xt = g.alloc(256), sr = g.alloc(1 << 20), y = g.alloc(1 << 20); memset(x.p, 0, x.n); memset(sr.p, 0, sr.n); memset(x8.p, 0, x8.n);
    { uint64_t s = 88172645463325252ull; uint64_t *p = (uint64_t *)W.p; for (size_t i = 0; i < W.n / 8; ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; p[i] = s; } }
    struct S { const char *name; int N, K, SL; }; const S ps[] = {{"1.1 MB (gate, 272 x 8192)", 272, 8192, 8}, {"1.0 MB (2048 x 1024)", 2048, 1024, 2}, {"4.2 MB (2048 x 4096)", 2048, 4096, 2}, {"8.4 MB (8192 x 2048)", 8192, 2048, 1}, {"12.6 MB (12352 x 2048)", 12352, 2048, 1}};
    const auto time = [&](Rec &r) { std::vector<double> v; for (int i = 0; i < 9; ++i) { r.go(); v.push_back(r.us(0, 1)); } return median(v); };
    for (int args = 0; args < 2; ++args) {
        printf("\nA CHAIN, %s (us a link, median of 9)\n", args ? "each wait also for indirect arguments" : "each wait for compute alone");
        double em[2] = {};
        for (int K : {2048, 4096}) { Kernel e = b.emit(K); Rec r(g); r.stamp(); for (int i = 0; i < L; ++i) { r.run(e, PEmit{x.a, x.a, x8.a, xt.a, K, 0}, 1); r.wait(args); } r.stamp(); r.end(); em[K == 4096] = time(r) / L; printf("  emit %d alone: %.2f\n", K, em[K == 4096]); } // the kernel stays: the recording uses it
        Kernel e = b.emit(2048);
        for (const S &s : ps) {
            Kernel k = b.mmq(4, s.SL, 1); const size_t n = (size_t)s.N * s.K / 2; double t[3];
            for (int mode = 0; mode < 3; ++mode) {           // the product alone, in turns with emit, and two emits side by side between products
                Rec r(g); size_t at = 0; r.stamp();
                for (int i = 0; i < L; ++i) {
                    if (at + n > W.n) at = 0;
                    if (mode) { for (int q = 0; q < mode; ++q) r.run(e, PEmit{x.a, x.a, x8.a + 32768 + q * 4096, xt.a + 128 + q * 8, 2048, 0}, 1); r.wait(args); }
                    r.run(k, PMul{W.a + at, x8.a, xt.a, sr.a, y.a, s.N, s.K, s.N, 0}, s.N / 16); r.wait(args); at += n;
                }
                r.stamp(); r.end(); t[mode] = time(r) / L;
            }
            printf("  product %-24s alone %6.2f (%3.0f GB/s), with emit before it %6.2f: emit adds %5.2f; two emits add %5.2f\n", s.name, t[0], n / t[0] * 1e-3, t[1], t[1] - t[0], t[2] - t[0]); fflush(stdout); g.free(k);
        }
        g.free(e);
    }
    for (Buf *q : {&W, &x, &x8, &xt, &sr, &y}) g.free(*q);
}

// One product on a matrix of a weight file: x.bin holds a vector of K floats, y.bin gets N.
static int matrix(Bench &b, char **a) {
    Gpu &g = b.g; const unsigned long long at[3] = {_strtoui64(a[1], nullptr, 10), _strtoui64(a[2], nullptr, 10), _strtoui64(a[3], nullptr, 10)}; const int N = atoi(a[4]), K = atoi(a[5]), code = atoi(a[6]);
    Buf T = g.alloc((size_t)N / 16 * (K / 512) * words(code) * 128), sr = g.alloc(N * 4), sg = g.alloc(K * 4), x = g.alloc(K * 4), x8 = g.alloc(K), xt = g.alloc(8), y = g.alloc(N * 4, true);
    const auto get = [](const char *f, unsigned long long off, Buf &d) { FILE *h = fopen(f, "rb"); if (!h || _fseeki64(h, off, SEEK_SET) || fread(d.p, 1, d.n, h) != d.n) { fprintf(stderr, "cannot read %s\n", f); exit(1); } fclose(h); };
    get(a[0], at[0], T); get(a[0], at[1], sr); get(a[0], at[2], sg); get(a[7], 0, x);
    Kernel ke = b.emit(K), km = b.mmq(code, 1, 1); { Rec r(g); r.run(ke, PEmit{x.a, sg.a, x8.a, xt.a, K, 0}, 1); r.wait(); r.run(km, PMul{T.a, x8.a, xt.a, sr.a, y.a, N, K, N, 0}, N / 16); r.end(); r.go(); }
    FILE *h = fopen(a[8], "wb"); if (!h || fwrite(y.p, 1, y.n, h) != y.n) { fprintf(stderr, "cannot write %s\n", a[8]); return 1; } fclose(h); return 0;
}

int main(int argc, char **argv) {
    if (argc >= 11 && !strcmp(argv[1], "--matrix")) { Bench b; b.g.open(getenv("VK_DEVICE")); return matrix(b, argv + 2); }
    const char *want = nullptr; size_t mb = 1536; int secs = 60; bool only = false, links = false;
    for (int i = 1; i < argc; ++i) { const std::string a = argv[i];
        if (a == "--device" && i + 1 < argc) want = argv[++i]; else if (a == "--mb" && i + 1 < argc) mb = atoi(argv[++i]); else if (a == "--seconds" && i + 1 < argc) secs = atoi(argv[++i]); else if (a == "--check") only = true; else if (a == "--chain") links = true;
        else { fprintf(stderr, "vk-probe [--device name] [--mb n] [--seconds n] [--check] [--chain]\n"); return 2; } }
    Bench b; Gpu &g = b.g; g.open(want);
    printf("%s, %s, subgroups %u-%u, largest allocation %.1f GiB\n", g.name.c_str(), g.driver.c_str(), g.p13.minSubgroupSize, g.p13.maxSubgroupSize, g.p11.maxMemoryAllocationSize / 1073741824.0);
    for (uint32_t i = 0; i < g.mem.memoryHeapCount; ++i) printf("  heap %u: %.1f GiB%s\n", i, g.mem.memoryHeaps[i].size / 1073741824.0, g.mem.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT ? ", device" : "");
    printf("\nANSWERS against plain C++\n"); bool ok = true;
    for (int code : {4, 3}) { ok &= b.check(code, 256, 512, 1, 1); ok &= b.check(code, 512, 2048, 1, 1); ok &= b.check(code, 512, 2048, 2, 1); ok &= b.check(code, 512, 4096, 4, 1); ok &= b.check(code, 512, 2048, 1, 4); ok &= b.check(code, 256, 2048, 4, 8); }
    printf(ok ? "all right\n" : "SOMETHING IS WRONG: the figures below mean nothing\n"); fflush(stdout);
    if (only || !ok) { g.close(); return ok ? 0 : 1; }

    if (links) { chain(b); g.close(); return 0; }
    std::vector<Buf> W; const size_t piece = (size_t)512 << 20;
    for (size_t left = mb << 20; left;) { const size_t n = std::min(left, piece); W.push_back(g.alloc(n)); left -= n; }
    for (Buf &w : W) { uint64_t s = 88172645463325252ull; uint64_t *p = (uint64_t *)w.p; for (size_t i = 0; i < w.n / 8; ++i) { s ^= s << 13; s ^= s >> 7; s ^= s << 17; p[i] = s; } }
    printf("\nBANDWIDTH, plain reads (GB/s; %s memory)\n", W[0].local ? "device" : "HOST");
    Buf o = g.alloc(64);
    for (int wg : {32, 64, 128}) { Kernel k = g.kernel(spv_read, sizeof spv_read, sizeof(PRead), {(uint32_t)wg, 16});
        printf("  %3d lanes a group:", wg);
        for (size_t m : {(size_t)1, (size_t)8, (size_t)24, (size_t)128, mb}) {
            const size_t per = (size_t)16 * 256 * 16 * (wg / 32); Rec r(g); r.stamp(); double did = 0; const int rep = (int)std::max<size_t>(1, std::min<size_t>(64, mb / m));
            for (int q = 0; q < rep; ++q) { size_t left = m << 20; for (Buf &w : W) { const size_t n = std::min(left, w.n) / per; if (!n) break; r.run(k, PRead{w.a, o.a, 0, 0}, (uint32_t)n); did += (double)n * per; left -= n * per; } r.wait(); }
            r.stamp(); r.end(); printf("  %zu MB %.0f", m, b.rate(r, did)); fflush(stdout); }
        printf("\n"); g.free(k); }

    printf("\nPRODUCT, weights read once from memory (GB/s of weights; the tiles are decoded and multiplied)\n");
    for (int code : {4, 3}) for (int K : {512, 2048, 4096}) { printf("  t%s, %4d columns wide:", code == 3 ? "3p5" : "4  ", K);
        for (int SL : {1, 2, 4}) if (SL <= K / 512) { printf("  %d subgroup%s %.0f", SL, SL > 1 ? "s" : "", b.product(W, mb << 20, code, K, SL, 1)); fflush(stdout); } printf("\n"); }
    printf("\nPRODUCT by vectors at once, 2048 wide, one subgroup (GB/s of weights)\n");
    for (int code : {4, 3}) { printf("  t%s:", code == 3 ? "3p5" : "4  "); for (int NO : {1, 2, 4, 8, 16}) { printf("  %d %.0f", NO, b.product(W, mb << 20, code, 2048, 1, NO)); fflush(stdout); } printf("\n"); }
    printf("\nPRODUCT from the cache, 8 MB over and over: what the arithmetic alone allows (GB/s of weights)\n");
    for (int code : {4, 3}) { printf("  t%s:", code == 3 ? "3p5" : "4  "); for (int NO : {1, 4, 8, 16}) { printf("  %d %.0f", NO, b.product(W, (size_t)8 << 20, code, 2048, 1, NO, 48)); fflush(stdout); } printf("\n"); }

    printf("\nA DISPATCH (us each, 512 in a chain)\n");
    { Kernel k = g.kernel(spv_tiny, sizeof spv_tiny, sizeof(PTiny), {32}); Buf p = g.alloc(1 << 20); memset(p.p, 0, p.n);
      for (int groups : {1, 64, 1024}) for (int dep = 1; dep >= 0; --dep) { Rec r(g); r.stamp(); for (int i = 0; i < 512; ++i) { r.run(k, PTiny{p.a}, groups); if (dep) r.wait(); } r.wait(); r.stamp(); r.end(); std::vector<double> v; for (int i = 0; i < 9; ++i) { r.go(); v.push_back(r.us(0, 1) / 512); }
          printf("  %4d groups, %s: %.2f\n", groups, dep ? "each waits for the one before" : "none waits", median(v)); }
      Rec r(g); r.stamp(); r.run(k, PTiny{p.a}, 1); r.stamp(); r.end(); std::vector<double> v; for (int i = 0; i < 200; ++i) { const auto a = std::chrono::steady_clock::now(); r.go(); v.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count()); }
      printf("  a submit and the wait for it, seen from the processor: %.0f\n", median(v)); g.free(k); g.free(p); }

    if (secs > 0) { printf("\nOVER TIME: t4, 2048 wide, one vector, from memory (GB/s, mean of each 5 s)\n ");
        const int K = 2048; const size_t set = (size_t)(K / 512) * 32 * 128; Buf x8 = g.alloc(K), xt = g.alloc(8), sr = g.alloc((piece / set) * 64), y = g.alloc((piece / set) * 64); memset(x8.p, 1, K); memset(xt.p, 0, 8); memset(sr.p, 0, sr.n);
        Kernel k = b.mmq(4, 1, 1); { Rec r(g); r.stamp(); double did = 0; for (Buf &w : W) { r.run(k, PMul{w.a, x8.a, xt.a, sr.a, y.a, (int)(w.n / set * 16), K, 0, 0}, (uint32_t)std::min<size_t>(w.n / set, 65535)); did += (double)std::min<size_t>(w.n / set, 65535) * set; } r.wait(); r.stamp(); r.end();
          const auto t0 = std::chrono::steady_clock::now(); double sum = 0, us = 0; int mark = 5;
          for (;;) { r.go(); sum += did; us += r.us(0, 1); const double t = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); if (t >= mark) { printf(" %.0f", sum / us / 1e3); fflush(stdout); sum = us = 0; mark += 5; } if (t >= secs) break; } }
        printf("\n"); g.free(k); for (Buf *q : {&x8, &xt, &sr, &y}) g.free(*q); }
    g.free(o); for (Buf &w : W) g.free(w); g.close(); return 0;
}
