// Copying the experts while the card computes (m5_prompt_lend.cuh), with the model's own weights in their own order: places
// are lent, every layer's products run over a piece of made-up rows, and the experts without a place arrive a layer ahead.
// Times: the products alone, the copies alone, and both. Checks: every layer's result is the same bits when each copy and
// each layer is waited for; the buffers have the host's bytes; after the places are back, so do they, and a short text gives
// the logits it gave before the loan. The products here are about half of what a whole pass computes, so a copy that is hidden here is hidden there.
//   m5_prompt_lend.exe <packed dir> [positions, 16384] [release dir]
// Build as m5_prompt_prod.cu.
#define M5_NO_MAIN
#include <cuda_fp8.h>
#include <functional>
#include "m5.cu"
namespace m5 {
#include "m5_prompt_prod.cuh"
#include "m5_prompt_rest.cuh"
#include "m5_prompt_route.cuh"
#include "m5_prompt_lend.cuh"
__device__ uint64_t mix(uint64_t z) { z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
__global__ void k_made(float *y, size_t n, uint64_t seed) {
    const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i >= n) return; const uint64_t z = mix(seed + i);
    y[i] = sqrtf(-2.0f * logf(((uint32_t)z + 1.0f) / 4294967808.0f)) * cosf(6.2831853f * ((uint32_t)(z >> 32) / 4294967296.0f));
}
__global__ void k_hash(const uint32_t *y, size_t n, unsigned long long *h) {   // a sum over the words and their places: any order gives the same
    unsigned long long a = 0; for (size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; i < n; i += (size_t)gridDim.x * 256) a += mix((uint64_t)i << 32 ^ y[i]); atomicAdd(h, a);
}
template <class T> T *dev(size_t n) { void *p; CK(cudaMalloc(&p, n * sizeof(T))); return (T *)p; }
}
int main(int argc, char **argv) {
    using namespace m5;
    if (argc < 2) { fprintf(stderr, "m5_prompt_lend <packed dir> [positions] [release dir]\n"); return 1; }
    const int R = argc > 2 ? atoi(argv[2]) : 16384, Q = 4096; if (R < Q || R % Q) { fprintf(stderr, "positions: a multiple of %d\n", Q); return 1; }
    static Engine e; e.lock_experts = e.map_experts = e.card_experts = e.side_on = e.side_pick = true; CK(cudaSetDeviceFlags(cudaDeviceMapHost)); e.load(argv[1], argc > 3 ? argv[3] : "", false); e.setup(2048);
    const auto now = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }; const auto grid256 = [](size_t n) { return (unsigned)((n + 255) / 256); };
    bool ok = true; const cudaStream_t sm = e.sm; if (!e.ebase || !e.card_on) die("no places in one block, or the card does not choose");
    e.places_side(false); for (int x = 0; x < mE; ++x) for (const Block &B : e.blocks) if (B.ffn == 2 && x < e.ecap) (void)e.expert_place(B.layer, x);   // every place taken, the layers side by side
    std::vector<int> text(48); for (int i = 0; i < 48; ++i) text[i] = 1000 + i * 37; e.forward(text, "", false); const std::vector<float> before(e.hlogits, e.hlogits + nV);
    // what the read works in: the products' inputs and results; the GDP ones go Q positions at a time
    const size_t pairs = (size_t)R * mEK; size_t work = 0; const auto part = [&](size_t bytes) { const size_t at = work; work += (bytes + 4095) / 4096 * 4096; return at; };
    const size_t oA = part((size_t)R * nD * 2), oAs = part((size_t)R * nD / 8), oB = part((size_t)R * nD), oBs = part((size_t)R * nD / 32), oL = part((size_t)R * mEL), oLs = part((size_t)R * mEL / 32), oH = part(pairs * mEH), oHs = part(pairs * mEH / 32), oY = part(pairs * mEL * 4), oG = part((size_t)Q * (gC + gOUT) * 4), oF = part((size_t)R * fFF * 4);
    e.places_side(false); Loan loan; const double l0 = now(); const int n = loan_for(e, work); if (!n || !lend(e, n, loan)) die("the places cannot be lent");
    uint8_t *const w = loan.base; Feeder feed; feed.plan(e, w + work, loan.bytes - work); const double l1 = now(); size_t miss = 0; for (const auto &o : feed.out) miss += o.size();
    printf("%d positions: %d of %d places lent (%.2f GB, %.2f of it the read's own), %zu experts come from the host, at most %d a layer; %.1f ms to lend and plan\n", R, n, n + e.etot, loan.bytes / 1e9, work / 1e9, miss, feed.room, l1 - l0);
    {   // the inputs
        float *t = dev<float>((size_t)R * nD); const size_t N = (size_t)R * nD, M = (size_t)R * mEL; k_made<<<grid256(N), 256, 0, sm>>>(t, N, 1ull << 40);
        k_quant16<<<grid256(N / 4), 256, 0, sm>>>(t, w + oA, (float *)(w + oAs), N); k_quant8<<<grid256(N / 4), 256, 0, sm>>>(t, w + oB, (uint32_t *)(w + oBs), N); k_quant8<<<grid256(M / 4), 256, 0, sm>>>(t, w + oL, (uint32_t *)(w + oLs), M); CK(cudaStreamSynchronize(sm)); CK(cudaFree(t));
    }
    float *lg = dev<float>((size_t)R * mE), *wt = dev<float>(pairs); int *ix = dev<int>(pairs), *count = dev<int>((size_t)mE * groups_of(R)), *tot = dev<int>(mE), *start = dev<int>(mE), *pos = dev<int>(pairs), *seat = dev<int>(pairs); const int most = tasks_most(R), G = groups_of(R), nx = (int)feed.layer.size();
    PTask *tin = dev<PTask>(most), *tout = dev<PTask>(most); unsigned long long *hash = dev<unsigned long long>(nx); k_made<<<grid256((size_t)R * mE), 256, 0, sm>>>(lg, (size_t)R * mE, 2ull << 40); k_pickw<<<(R + 7) / 8, 256, 0, sm>>>(lg, nullptr, ix, wt, R);
    std::map<const uint8_t *, PTask *> lots; const auto tasks = [&](const Lin &l) { PTask *&d = lots[l.w]; if (!d) { std::vector<PTask> t; for (int a = 0; a < R; a += bR) t.push_back({l.w, l.sc, a, bR}); d = dev<PTask>(t.size()); CK(cudaMemcpy(d, t.data(), t.size() * sizeof(PTask), cudaMemcpyHostToDevice)); } return d; };
    const auto fp8 = [&](const Lin &l, const uint8_t *a, const uint8_t *as, float *y) { if (l.kind != W_E4M3) die("not an E4M3 matrix"); k_prod<P_FP8, false><<<dim3(l.rows / bR, R / bR), 256, 0, sm>>>(tasks(l), a, (const uint32_t *)as, nullptr, l.cols, y, l.rows, 1); };
    const auto i16 = [&](const Lin &l, int a, int rows, float *y, int ys) { if (l.kind != W_I8) die("not a matrix of 8-bit whole numbers"); k_prod<P_I16, false><<<dim3(l.rows / bR, rows / bR), 256, 0, sm>>>(tasks(l) + a / bR, w + oA, (const uint32_t *)(w + oAs), nullptr, l.cols * 2, y - (size_t)a * ys, ys, 1); };
    float *const Y = (float *)(w + oY), *const F = (float *)(w + oF), *const GO = (float *)(w + oG); const auto mixer = [&](const Block &B) {
        if (B.gdp) for (int a = 0; a < R; a += Q) { i16(B.wq, a, Q, GO, gC + gOUT); i16(B.wk, a, Q, GO + gQ, gC + gOUT); i16(B.wv, a, Q, GO + gQ + gKK, gC + gOUT); i16(B.wgate, a, Q, GO + gC, gC + gOUT); }   // out of the block: an input half as wide, not run
        else { fp8(B.wq, w + oB, w + oBs, F); fp8(B.wk, w + oB, w + oBs, F); fp8(B.wv, w + oB, w + oBs, F); }
    };
    // one pass: what = 1 the products, 2 the copies, 3 both
    double issued = 0; const auto pass = [&](int what, bool hashes) {
        CK(cudaDeviceSynchronize()); const double t0 = now(); int i = 0; if (what & 2) feed.begin();
        for (const Block &B : e.blocks) {
            if (what & 1) { mixer(B); if (B.ffn) fp8(B.f1, w + oB, w + oBs, F); }
            if (B.ffn != 2) continue;
            if (what & 1) {
                k_mark<<<(G + 3) / 4, 128, 0, sm>>>(ix, count, G, R); k_spread<<<mE / 8, 256, 0, sm>>>(count, tot, G); k_tasks<<<1, mE, 0, sm>>>(tot, start, feed.tab + (size_t)i * mE, tin, tout, most); k_seat<<<(G + 3) / 4, 128, 0, sm>>>(ix, count, start, pos, seat, G, R);
            }
            if (what & 2) feed.ready(i, sm);
            if (what & 1) {
                k_prod<P_FP4, false, true><<<dim3(mEH / bR, most), 256, 0, sm>>>(tin, w + oL, (const uint32_t *)(w + oLs), pos, mEL, nullptr, mEH, 1, w + oH, w + oHs);
                k_prod<P_FP4, false><<<dim3(mEL / bR, most), 256, 0, sm>>>(tout, w + oH, (const uint32_t *)(w + oHs), nullptr, mEH, Y, mEL, 0);
                if (hashes) k_hash<<<1024, 256, 0, sm>>>((const uint32_t *)Y, pairs * mEL, hash + i);
            }
            if (what & 2) feed.done(i, sm); ++i;
        }
        issued = now() - t0; CK(cudaDeviceSynchronize()); return now() - t0;
    };
    const auto median = [&](int what) { std::vector<double> t; for (int r = 0; r < 6; ++r) { const double v = pass(what, false); if (r) t.push_back(v); } std::sort(t.begin(), t.end()); return t[t.size() / 2]; };
    const double both = median(3), host = issued, alone = median(1), copies = median(2);
    printf("products alone %.1f ms, copies alone %.1f ms (%.2f GB, %.1f GB/s), both %.1f ms, so %.1f ms of copying shows; the host had issued all of it after %.1f ms\n", alone, copies, feed.moved / 1e9, feed.moved / 1e6 / copies, both, both - alone, host);
    feed.clock = true; (void)pass(3, false); feed.clock = false; (void)([](const std::vector<double> &w, double copies) { double s = 0; for (double v : w) s += v; printf("the card waited %.1f ms for experts", s); if (copies > 0) printf(", so %.1f %% of the copying was hidden", 100 * (1 - s / copies)); printf("; layer by layer:"); for (double v : w) printf(" %.1f", v); printf("\n"); return s; })(feed.waits(), copies);
    const auto hashed = [&](bool slow) { feed.wait_each = slow; CK(cudaMemset(hash, 0, nx * 8)); (void)pass(3, true); feed.wait_each = false; std::vector<unsigned long long> h(nx); CK(cudaMemcpy(h.data(), hash, nx * 8, cudaMemcpyDeviceToHost)); return h; };
    const auto a = hashed(false), b = hashed(true); int other = 0; for (int i = 0; i < nx; ++i) other += a[i] != b[i]; std::vector<uint8_t> back(eBYTES); long long wrong = 0, looked = 0;
    for (int i = nx - 2; i < nx; ++i) for (size_t k = 0; k < feed.out[i].size(); ++k) { CK(cudaMemcpy(back.data(), feed.buf[i & 1] + k * eBYTES, eBYTES, cudaMemcpyDeviceToHost)); ++looked; wrong += memcmp(back.data(), e.elock[feed.layer[i]] + (size_t)feed.out[i][k] * eBYTES, eBYTES) != 0; }
    printf("%d of %d layers' results differ from the pass that waits for every copy; %lld of the last two layers' %lld experts with other bytes than the host's\n", other, nx, wrong, looked); ok = ok && !other && !wrong;
    {   // what the sparse layers' own matrices take, all of them: wq, wk, wv and wo, the indexer's query as wide as another wk and wv
        std::vector<double> t; for (int r = 0; r < 6; ++r) { CK(cudaDeviceSynchronize()); const double t0 = now(); for (const Block &B : e.blocks) if (!B.gdp) { mixer(B); fp8(B.wq, w + oB, w + oBs, F); if (B.index == 1) { fp8(B.iq, w + oB, w + oBs, F); } } CK(cudaDeviceSynchronize()); if (r) t.push_back(now() - t0); }
        std::sort(t.begin(), t.end()); printf("the sparse layers' E4M3 matrices, the one out of the block timed as the query's (as many products): %.1f ms a pass\n", t[t.size() / 2]);
    }
    const double g0 = now(); const int was = loan.n; give_back(e, loan); const double g1 = now(); feed.close();
    long long full = 0, bad = 0; for (int i = 0; i < e.etot; ++i) if (e.eowner_l[i] >= 0) { ++full; CK(cudaMemcpy(back.data(), e.eslot(i), eBYTES, cudaMemcpyDeviceToHost)); bad += e.eplace[e.eowner_l[i]][e.eowner_e[i]] != i || memcmp(back.data(), e.elock[e.eowner_l[i]] + (size_t)e.eowner_e[i] * eBYTES, eBYTES) != 0; }
    e.reset(); e.forward(text, "", false); const bool same = !memcmp(before.data(), e.hlogits, (size_t)nV * 4);
    printf("%d places given back in %.1f ms; %lld of %lld places with another expert than the table says; the short text's logits are %s\n", was, g1 - g0, bad, full, same ? "the same bits" : "NOT the same"); ok = ok && !bad && same;
    printf(ok ? "PASSED\n" : "FAILED\n"); return ok ? 0 : 1;
}
