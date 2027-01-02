// Offline beam encoder for FITQ-style tail-biting bitshift-trellis codes on 16 x 16 tiles (study tool, not the engine).
// One GPU thread per tile. The decoder side is FORMAT.md 6.2 / 6.3 of the FITQ toolkit: step t reads an L-bit window
// of the tile's circular bit stream (kS new bits per step) and maps it to 4 byte values with multiplies and masks.
// The encoder searches the kS-bit chunks: beam of B survivors, every survivor expanded by all 2^kS chunks.
// Tail-biting as QTIP Alg. 4: pass 1 on the sequence rolled by n/2 fixes the overlap (the L - kS bits before step 0),
// pass 2 starts from the overlap and is forced to end in it; the beam is widened by WID for the last free steps.
// The result is checked independently: tools/fmt_quality.py decodes the chunks circularly with its own decoder.
//
//   trellis_enc.exe <mode> <beam> <widen> <targets.f32> <chunks.u16>
//   mode 0/1/2 = t2/t2p5/t3 (SyAv, kS 8/10/12), 3 = t3p5 (Q2 + 2 fine bits), 4 = t4, 5 = t5 (Q3 + 2 / 3 fine bits)
//   targets: [tiles][256] float32, the wanted value q of every weight (tile row-major); chunks: [tiles][64] u16.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

struct Par { int mode, kS, L, B, BW, fb; float sc, delta; };
constexpr int NS = 64;

__device__ __forceinline__ uint32_t code_word(int mode, uint32_t x, int ph) {
    if (mode <= 2) {
        const uint32_t K[4] = {0x229C08B7u, 0x1721C301u, 0x1CBE79B1u, 0xEF93FDEDu};
        const uint32_t r1 = x * K[ph];
        return (r1 & 0x87878787u) * 0x11u + r1;
    }
    const uint32_t K0[4] = {0xA4B0A0D3u, 0x56A38BFBu, 0x67BC822Du, 0xED744423u}, K1[4] = {0xCA260199u, 0xE0A3BAE7u, 0x30541CA5u, 0x6764AA37u};
    const uint32_t A = x * K0[ph];
    uint32_t c = (A & 0x0F0F0F0Fu) + ((A >> 4) & 0x0F0F0F0Fu);
    if (mode >= 4) c += (x * K1[ph]) & 0x0F0F0F0Fu;
    return c;
}

// Squared error of one step: 4 byte lanes of r against 4 targets; split codes pick the best fine value per weight.
__device__ __forceinline__ float step_err(const Par &p, uint32_t r, const float *tg) {
    float e = 0;
    #pragma unroll
    for (int v = 0; v < 4; ++v) {
        float q = (float)((r >> (8 * v)) & 255u);
        if (p.fb) {
            const float base = p.sc * q;
            const float f = fminf(fmaxf(rintf((tg[v] - base) / p.delta), 0.0f), (float)((1 << p.fb) - 1));
            q = base + p.delta * f;
        }
        const float d = q - tg[v];
        e = fmaf(d, d, e);
    }
    return e;
}

// One pass over the 64 steps starting at step t0 (rolled), from window w0. If cons: the last L - kS stream bits are
// forced to ov. Leaves the chosen chunks in ch[0..63] (indexed by true step) and returns the path cost.
__device__ float pass(const Par &p, const float *tg, int t0, uint32_t w0, bool cons, uint32_t ov, uint32_t *win, float *cost,
                      uint32_t *bp, uint16_t *ch) {
    const uint32_t lmask = p.L == 32 ? 0xFFFFFFFFu : ((1u << p.L) - 1u);
    const int ovb = p.L - p.kS;
    int nc = 1;
    win[0] = w0; cost[0] = 0.0f;
    for (int i = 0; i < NS; ++i) {
        const int t = (t0 + i) & (NS - 1);
        // forced low bits of this step's chunk (only in the constrained pass, only near the end)
        int fbits = 0; uint32_t fval = 0;
        if (cons) {
            const int over = (i + 1) * p.kS - (NS * p.kS - ovb);
            fbits = over < 0 ? 0 : (over > p.kS ? p.kS : over);
            // stream bits of the overlap that belong to this chunk: the chunk's low fbits bits
            const int after = (NS - 1 - i) * p.kS;                 // overlap bits that come after this chunk
            fval = (ov >> after) & ((1u << fbits) - 1u);
        }
        const int nfree = 1 << (p.kS - fbits);
        // widen the beam for the last free steps before the forced tail
        const int J = (ovb + p.kS - 1) / p.kS;
        const int cap = (cons && i >= NS - J - 3) ? p.BW : p.B;
        uint32_t *nw = win + ((i + 1) & 1) * p.BW; float *ncst = cost + ((i + 1) & 1) * p.BW;
        const uint32_t *cw = win + (i & 1) * p.BW; const float *ccst = cost + (i & 1) * p.BW;
        uint32_t *bpt = bp + (size_t)i * p.BW;
        int cnt = 0, mi = 0; float mx = -1.0f;
        for (int s = 0; s < nc; ++s) {
            const uint32_t base = cw[s] << p.kS; const float c0 = ccst[s];
            if (cnt == cap && c0 >= mx) continue;
            for (int c = 0; c < nfree; ++c) {
                const uint32_t chunk = ((uint32_t)c << fbits) | fval;
                const uint32_t x = (base | chunk) & lmask;
                const float e = c0 + step_err(p, code_word(p.mode, x, t & 3), tg + 4 * t);
                if (cnt < cap) {
                    nw[cnt] = x; ncst[cnt] = e; bpt[cnt] = ((uint32_t)s << 16) | chunk;
                    if (e > mx) { mx = e; mi = cnt; }
                    ++cnt;
                } else if (e < mx) {
                    nw[mi] = x; ncst[mi] = e; bpt[mi] = ((uint32_t)s << 16) | chunk;
                    mx = ncst[0]; mi = 0;
                    for (int k = 1; k < cap; ++k) if (ncst[k] > mx) { mx = ncst[k]; mi = k; }
                }
            }
        }
        nc = cnt;
    }
    const float *fc = cost + (NS & 1) * p.BW;
    int best = 0;
    for (int k = 1; k < nc; ++k) if (fc[k] < fc[best]) best = k;
    const float res = fc[best];
    for (int i = NS - 1; i >= 0; --i) {
        const uint32_t b = bp[(size_t)i * p.BW + best];
        ch[(t0 + i) & (NS - 1)] = (uint16_t)(b & 0xFFFFu);
        best = (int)(b >> 16);
    }
    return res;
}

__global__ void k_enc(Par p, const float *tg, uint16_t *out, float *ocost, uint32_t *win, float *cost, uint32_t *bp, int nt) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= nt) return;
    tg += (size_t)id * 256; out += (size_t)id * NS;
    win += (size_t)id * 2 * p.BW; cost += (size_t)id * 2 * p.BW; bp += (size_t)id * NS * p.BW;
    uint16_t ch[NS];
    pass(p, tg, NS / 2, 0u, false, 0u, win, cost, bp, ch);
    // overlap: the L - kS stream bits before step 0 = the tail of chunks ... 62, 63
    const int ovb = p.L - p.kS;
    uint64_t acc = 0; int have = 0;
    for (int t = NS - 1; have < ovb; --t) { acc |= (uint64_t)ch[t] << have; have += p.kS; }
    const uint32_t ov = (uint32_t)(acc & ((1ull << ovb) - 1ull));
    ocost[id] = pass(p, tg, 0, ov, true, ov, win, cost, bp, ch);
    for (int t = 0; t < NS; ++t) out[t] = ch[t];
}

int main(int argc, char **argv) {
    if (argc < 6) { printf("usage: trellis_enc <mode> <beam> <widen> <targets.f32> <chunks.u16>\n"); return 1; }
    Par p{};
    p.mode = atoi(argv[1]); p.B = atoi(argv[2]); p.BW = p.B * atoi(argv[3]);
    const int kS[6] = {8, 10, 12, 6, 8, 8}, L[6] = {32, 32, 32, 24, 32, 32}, fb[6] = {0, 0, 0, 2, 2, 3};
    const float sc[6] = {1, 1, 1, 1, 1, 4}, dl[6] = {0, 0, 0, 4, 4, 7};
    p.kS = kS[p.mode]; p.L = L[p.mode]; p.fb = fb[p.mode]; p.sc = sc[p.mode]; p.delta = dl[p.mode];
    FILE *f = fopen(argv[4], "rb"); if (!f) { printf("cannot open %s\n", argv[4]); return 1; }
    _fseeki64(f, 0, SEEK_END); const long long bytes = _ftelli64(f); _fseeki64(f, 0, SEEK_SET);
    const long long nt = bytes / (256 * 4);
    std::vector<float> tg((size_t)nt * 256);
    if (fread(tg.data(), 4, tg.size(), f) != tg.size()) { printf("short read\n"); return 1; }
    fclose(f);
    const size_t per = (size_t)p.BW * (2 * 4 + 2 * 4 + NS * 4);
    long long T = std::min<long long>(nt, (long long)((3ull << 30) / per));
    T = std::max<long long>(256, T / 256 * 256);
    float *dtg, *dcost, *dc; uint16_t *dout; uint32_t *dwin, *dbp;
    CK(cudaMalloc(&dtg, (size_t)T * 256 * 4)); CK(cudaMalloc(&dout, (size_t)T * NS * 2)); CK(cudaMalloc(&dc, (size_t)T * 4));
    CK(cudaMalloc(&dwin, (size_t)T * 2 * p.BW * 4)); CK(cudaMalloc(&dcost, (size_t)T * 2 * p.BW * 4)); CK(cudaMalloc(&dbp, (size_t)T * NS * p.BW * 4));
    std::vector<uint16_t> out((size_t)nt * NS); std::vector<float> oc((size_t)nt);
    const auto t0 = std::chrono::steady_clock::now();
    for (long long o = 0; o < nt; o += T) {
        const int m = (int)std::min<long long>(T, nt - o);
        CK(cudaMemcpy(dtg, tg.data() + (size_t)o * 256, (size_t)m * 256 * 4, cudaMemcpyHostToDevice));
        k_enc<<<(m + 255) / 256, 256>>>(p, dtg, dout, dc, dwin, dcost, dbp, m);
        CK(cudaMemcpy(out.data() + (size_t)o * NS, dout, (size_t)m * NS * 2, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(oc.data() + (size_t)o, dc, (size_t)m * 4, cudaMemcpyDeviceToHost));
    }
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    double tot = 0; for (float c : oc) tot += c;
    f = fopen(argv[5], "wb"); fwrite(out.data(), 2, out.size(), f); fclose(f);
    printf("tiles %lld mode %d beam %d widen %d: %.2f s GPU, mean squared error per weight (q units) %.4f\n", nt, p.mode, p.B, p.BW / p.B, sec, tot / (double)(nt * 256));
    return 0;
}
