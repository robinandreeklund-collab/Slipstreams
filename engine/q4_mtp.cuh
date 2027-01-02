// THE MODEL'S OWN DRAFTER: Qwen4-35B-A3B's multi-token-prediction head (the mtp.* tensors, tools/pack_mtp4.py packs
// them beside the model: q-<tag>.bin / .txt and <tag>-dense.bin / .txt in the packed folder, tag "mtp" by default).
//
// The head is one more layer of the main model's attention form with its own hyper-connections, keys and values,
// and its own final mixer; it shares the embedding and the head. Its input at the position after p is
//   stream s:  fc_hidden rms(h_p,s) + fc_embedding rms(embed(token p + 1))       (rms over each stream's 2,048)
// where h_p are the main model's four residual streams after its last layer (before the final mixer) at p. Its
// output, after the layer and its mixer, is a guess for token p + 2. A chain feeds the head its own streams (before
// its mixer) and its own guess in place of h and the token. tools/mtpcount.py (the scratchpad's) is the reference,
// checked against the engine's own rounds.
//
// The head's keys and values are by position. Position j's are made from the main model's h at j - 1 and the token
// at j, the main model's own: every column a launch of the target settles gives the head one teacher-forced pass
// (the catch-up), and the last of them is the chain's first step. The chain's steps write the positions after it with
// keys made of guesses; the next round's catch-up writes those positions again with the settled tokens before any
// later position reads them, which is how a rejected guess is undone - the main model's own way.
// The head attends to positions 1 .. j (no row has position 0), so a row of position j is put at the engine's
// position j - 1: the rotation sees only differences of positions, so the scores are the same, and slot 0 is used.
//
// A guess never changes an answer: the target verifies every column as with any drafter.
#pragma once

namespace q4 {

// Column b's input of the head's first product, [4][2 H] a column: stream s of it is [rms(h_s) nh_s ; rms(embed) ne].
// h: the source streams (column c0 + b; h16: in 16-bit floats), the token from tokd[b] or else cc[b].tok. A block a
// stream and one for the embedding, 256 threads of eight values.
__global__ void __launch_bounds__(256) k_mtp_in(const float *h, bool h16, int c0, const Col *cc, const int *tokd, const uint16_t *embed, const float *nh, const float *ne, float *xin) { PDL_WAIT();
    __shared__ float red[8];
    const int b = blockIdx.x / (nHC + 1), s = blockIdx.x % (nHC + 1), t = threadIdx.x; constexpr int PER = nH / 256;
    float v[PER], ss = 0;
    if (s < nHC) {
        const size_t base = (size_t)(c0 + b) * K4 + (size_t)s * nH;
        #pragma unroll
        for (int j = 0; j < PER; ++j) { v[j] = hsg(h, base + t + 256 * j, h16); ss = fmaf(v[j], v[j], ss); }
    } else {
        const int tok = tokd ? tokd[b] : cc[b].tok; const uint16_t *e = embed + (size_t)(tok >= 0 && tok < nV ? tok : 0) * nH;
        #pragma unroll
        for (int j = 0; j < PER; ++j) { v[j] = bf16v(e[t + 256 * j]); ss = fmaf(v[j], v[j], ss); }
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) ss += __shfl_xor_sync(0xffffffffu, ss, o);
    if ((t & 31) == 0) red[t >> 5] = ss;
    __syncthreads();
    const float inv = 1.0f / sqrtf((((red[0] + red[1]) + (red[2] + red[3])) + ((red[4] + red[5]) + (red[6] + red[7]))) / nH + eps);
    if (s < nHC) {
        float *o = xin + ((size_t)b * nHC + s) * (2 * nH);
        #pragma unroll
        for (int j = 0; j < PER; ++j) o[t + 256 * j] = v[j] * inv * nh[s * nH + t + 256 * j];
    } else
        for (int q = 0; q < nHC; ++q) {
            float *o = xin + ((size_t)b * nHC + q) * (2 * nH) + nH;
            #pragma unroll
            for (int j = 0; j < PER; ++j) o[t + 256 * j] = v[j] * inv * ne[t + 256 * j];
        }
}
// The sets of sixteen head rows of the tokens the head has read join its hot ones (as the DFlash drafter's d_hotadd).
__global__ void k_mtp_hot(const Col *cc, int n, int *mark, int *list, int *cnt, int cap) { PDL_WAIT();
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const int st = cc[i].tok / 16;
        if (st >= 0 && st < nV / 16 && atomicExch(&mark[st], 1) == 0) {
            const int p = (int)((unsigned)atomicAdd(cnt, 1) % (unsigned)cap), old = atomicExch(&list[p], st);
            if (old >= 0) mark[old] = 0;
        }
    }
}
__global__ void k_mtp_tops(Top *t, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) t[i] = Top{-INFINITY, 0x7fffffff, -INFINITY}; }

struct Mtp {
    Engine4 *e = nullptr;
    Lay l{}; Hyper mixer{}; QT fc;
    float *nh = nullptr, *ne = nullptr;                      // pre_fc_norm_hidden [4 H], pre_fc_norm_embedding [H], as 1 + weight
    int K = 0, cap = 0, piece = 256;                         // K: guesses a round; cap: columns a catch-up launch has room for; piece: at most this many at once
    float *hs = nullptr, *xin = nullptr, *xtw = nullptr; signed char *x8 = nullptr;
    Col *hcol = nullptr, *hcol_d = nullptr, *dcol = nullptr; int ncol = 0;
    int *g = nullptr, *hg = nullptr, *hg_d = nullptr;       // the guesses: on the device, mapped
    Top *tops = nullptr;
    // THE HOT HEAD. The head's product over all 248,320 rows is 254 MB, some 150 us, more than the rest of a pass. A guess
    // is only a guess, so the head reads Q4_MTPHOT sets of sixteen rows (default 4,096: 65,536 rows, 64 MB), the sets
    // whose tokens are most frequent in a corpus (hot-sets.bin, the DFlash drafter's, tools/hot_sets4.py), and up to
    // Q4_MTPHOTCTX (512) sets of the tokens the head has read in this sequence (prompt and reply), the latest kept. A
    // token outside them is never guessed. Q4_MTPHOT=0: the whole head.
    int nhot = 0, nhot0 = 0, hcap = 0; int *hot = nullptr, *hmark = nullptr, *hcnt = nullptr; std::vector<int> hmark0;
    bool graphs = !getenv("Q4_MTPGRAPH") || atoi(getenv("Q4_MTPGRAPH")); std::map<int, cudaGraphExec_t> rg;
    template <class T> T *z(size_t n) { void *p; CK(cudaMalloc(&p, n * sizeof(T))); CK(cudaMemset(p, 0, n * sizeof(T))); return (T *)p; }

    void load(const std::string &dir, const std::string &tag, int guesses, int cols) {
        if (!e->wrot()) { fprintf(stderr, "--mtp: needs the rotated rounding (Q4_WROT)\n"); exit(1); }
        K = guesses; cap = std::max(cols, 1); piece = std::min(piece, cap);
        Files f; f.open(dir, tag, tag + "-dense");
        l.delta = false;
        l.a = e->hyper(f, "M.a", true); l.m = e->hyper(f, "M.m", true);
        l.in = f.mat("M.qkv", aNQKV, nH); l.out = f.mat("M.o", nH, aOUT);
        l.q_norm = f.dense<float>("M.q_norm", aHD); l.k_norm = f.dense<float>("M.k_norm", aHD); l.iq_norm = f.dense<float>("M.iq_norm", aID); l.ik_norm = f.dense<float>("M.ik_norm", aID);
        const size_t npos = (size_t)e->slots * e->rm.each + e->rm.more;   // as the target's attention layers: Engine4::load
        l.Kc = z<Kty>(npos * aKVH * aHD); l.Vc = z<Kty>(npos * aKVH * aHD); l.Ks = z<float>(npos * aKVH * aQN); l.Vs = z<float>(npos * aKVH * aQN);
        l.IKraw = z<float>((size_t)e->slots * aRAW * aID); l.IG = z<float>(npos / aRATIO * aID);
        {
            float *rows = f.dense<float>("M.router", (size_t)mE * nH), *gate = f.dense<float>("M.sgate", nH);
            std::vector<float> hr((size_t)mE * nH), hgt(nH); CK(cudaMemcpy(hr.data(), rows, hr.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(hgt.data(), gate, hgt.size() * 4, cudaMemcpyDeviceToHost));
            const auto w = rlog_pack(hr.data(), hgt.data()); l.rlw = (uint32_t *)rows; CK(cudaMemcpy(l.rlw, w.data(), w.size() * 4, cudaMemcpyHostToDevice));
        }
        l.sgu = f.mat("M.sgu", 2 * mSI, nH); l.sdown = f.mat("M.sdown", nH, mSI);
        l.egu = f.mat("M.egu", mE * 2 * mI, nH); l.edown = f.mat("M.edown", mE * nH, mI);
        mixer = e->hyper(f, "M.mixer", false);
        fc = f.mat("M.fc", nH, 2 * nH);
        nh = f.dense<float>("M.nh", K4); ne = f.dense<float>("M.ne", nH);
        f.big.finish();
        const int c8 = (cap + 7) / 8 * 8;
        hs = z<float>((size_t)(c8 + 2) * K4); xin = z<float>((size_t)4 * c8 * 2 * nH); x8 = z<signed char>((size_t)4 * c8 * 2 * nH); xtw = z<float>((size_t)4 * c8 * XTW);
        ncol = cap + K + 8;
        CK(cudaHostAlloc(&hcol, ncol * sizeof(Col), cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&hcol_d, hcol, 0)); dcol = z<Col>(ncol);
        for (int i = 0; i < ncol; ++i) hcol[i] = Col{-1, 0, 0, 0, 0, tEOS, tEOS, 0};
        g = z<int>(std::max(K, 1) + 8); CK(cudaHostAlloc(&hg, (K + 8) * sizeof(int), cudaHostAllocMapped)); CK(cudaHostGetDevicePointer(&hg_d, hg, 0));
        tops = z<Top>((size_t)8 * (nV / 16)); k_mtp_tops<<<(8 * (nV / 16) + 255) / 256, 256, 0, e->s>>>(tops, 8 * (nV / 16));
        const int hwant = getenv("Q4_MTPHOT") ? atoi(getenv("Q4_MTPHOT")) : 4096; hcap = getenv("Q4_MTPHOTCTX") ? atoi(getenv("Q4_MTPHOTCTX")) : 512;
        FILE *hf = nullptr;
        if (hwant > 0) for (const std::string &p : {std::string(getenv("Q4_MTPHOTF") ? getenv("Q4_MTPHOTF") : ""), dir + "/hot-sets.bin", dir + "/../packad-dflash/hot-sets.bin"}) if (!p.empty() && (hf = fopen(p.c_str(), "rb"))) break;
        if (hf) { int ns = 0;
            if (fread(&ns, 4, 1, hf) != 1 || ns != nV / 16) { fprintf(stderr, "Q4_MTPHOT: hot-sets.bin is for another vocabulary\n"); exit(1); }
            std::vector<int> h(ns); if (fread(h.data(), 4, ns, hf) != (size_t)ns) exit(1); fclose(hf);
            nhot0 = std::min(hwant, ns); h.resize(nhot0); std::sort(h.begin(), h.end());
            hcap = std::max(0, std::min(hcap, ns - nhot0)); nhot = nhot0 + hcap;
            hmark0.assign(ns, 0); for (int x : h) hmark0[x] = 1;
            hot = z<int>(nhot); CK(cudaMemcpy(hot, h.data(), nhot0 * sizeof(int), cudaMemcpyHostToDevice));
            hmark = z<int>(ns); hcnt = z<int>(1); hot_reset(); CK(cudaStreamSynchronize(e->s));
        } else if (hwant > 0) fprintf(stderr, "[q4] --mtp: no hot-sets.bin found, the head reads every row\n");
        printf("mtp: %d guesses a round, head over %s\n", K, nhot ? (std::to_string(nhot0) + " sets of sixteen rows and up to " + std::to_string(hcap) + " of the context's").c_str() : "every row");
    }
    void hot_reset() {                                       // a new sequence: the corpus's sets only
        if (!nhot) return;
        CK(cudaMemsetAsync(hot + nhot0, 0xff, hcap * sizeof(int), e->s)); CK(cudaMemsetAsync(hcnt, 0, sizeof(int), e->s));
        CK(cudaMemcpyAsync(hmark, hmark0.data(), hmark0.size() * sizeof(int), cudaMemcpyHostToDevice, e->s));
    }
    // One launch of the head's layer on n columns: their streams from hsrc's columns c0.. (h16: 16-bit floats), the
    // tokens from tokd, or else from the columns cc. Leaves the head's streams after its layer in hs[0 .. n).
    void pass(const float *hsrc, bool h16, int c0, const Col *cc, const int *tokd, int n) {
        cudaStream_t s = e->s; e->configure(n);
        e->run("mtp: input", [&] { k_mtp_in<<<n * (nHC + 1), 256, 0, s>>>(hsrc, h16, c0, cc, tokd, e->embed, nh, ne, xin); });
        e->run("mtp: input round", [&] { k4_emit_w<2 * nH><<<4 * n * (2 * nH / 512), 128, 0, s>>>(xin, 2 * nH, fc.sign, x8, xtw); });
        e->run("mtp: input product", [&] { e->mmg(fc, x8, xtw, hs, nH, 2 * nH / 512, XTW, (4 * n + 7) / 8 * 8); });
        float *const h0 = e->hs; e->hs = hs; e->mtp_layer(l, cc); e->hs = h0;
    }
    // The head's own mixer on its streams in column `col` and the head over the hot sets: the guess to `to`.
    void head(int col, int *to) {
        e->configure(1); float *const h0 = e->hs; e->hs = hs + (size_t)col * K4;
        e->gate(mixer, e->head.sign, false);
        e->hs = h0;
        e->run("mtp: head product", [&] { e->head_top(e->x8, e->xtw, tops, 8, 0, nhot ? hot : nullptr, nhot); });
        e->run("mtp: argmax", [&] { k_argmax_only<<<1, 1024, 0, e->s>>>(tops, nhot ? nhot : nV / 16, to); });
    }
    // The columns hcol[at .. at + n) on the device, as the launch runs (the host has written them before).
    void cols_in(int at, int n) { k4_cin<<<(n + 255) / 256, 256, 0, e->s>>>(hcol_d + at, nullptr, nullptr, dcol + at, nullptr, nullptr, n, 0); }
    // A round's work after the target's launch: the catch-up over its n settled columns (hcol[0 .. n)), the guess
    // after the last, then K - 1 chained passes (hcol[n ..]), the K guesses to hg.
    void round_body(int n) {
        e->evn = 0;
        cols_in(0, n + K - 1);
        if (nhot && hcap) k_mtp_hot<<<1, 256, 0, e->s>>>(dcol, n, hmark, hot + nhot0, hcnt, hcap);
        pass(e->hs, false, 0, dcol, nullptr, n);
        head(n - 1, g);
        for (int st = 1; st < K; ++st) {
            pass(hs, false, st == 1 ? n - 1 : 0, dcol + n + st - 1, g + st - 1, 1);
            head(0, g + st);
        }
        k4_cout<<<1, 32, 0, e->s>>>(g, hg_d, K);
    }
    // After a target's launch at pos0 that settled its columns 0 .. k (col[1 .. k] the guesses that held) and then
    // `bonus`: the next round's K guesses, in hg once this returns.
    double ms = 0; long long rounds = 0;
    void round(int slot, int pos0, const int *col, int k, int bonus) {
        const auto a = std::chrono::steady_clock::now();
        const int n = k + 1, B0 = e->B;
        if (n > cap) { fprintf(stderr, "mtp: %d columns, room for %d\n", n, cap); exit(1); }
        for (int c = 0; c < n; ++c) hcol[c] = Col{slot, pos0 + c, 0, 0, c < k ? col[c + 1] : bonus, 0, 0, 0};   // the head's position j - 1 for its row of j
        for (int st = 1; st < K; ++st) hcol[n + st - 1] = Col{slot, pos0 + k + st, 0, 0, 0, 0, 0, 0};
        if (graphs) {
            auto it = rg.find(n);
            if (it == rg.end()) {
                cudaGraph_t gr; cudaGraphExec_t x;
                CK(cudaStreamBeginCapture(e->s, cudaStreamCaptureModeGlobal)); round_body(n); CK(cudaStreamEndCapture(e->s, &gr));
                pdl_edges(gr); CK(cudaGraphInstantiate(&x, gr, 0)); CK(cudaGraphDestroy(gr)); it = rg.emplace(n, x).first;
            }
            CK(cudaGraphLaunch(it->second, e->s));
        } else round_body(n);
        CK(cudaStreamSynchronize(e->s));
        e->configure(B0);
        ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); ++rounds;
    }
    // A prompt's launch at p0 that read n columns: the head's keys and values of positions p0 + 1 .. p0 + n, from the
    // main model's streams of those columns (h16: in 16-bit floats, a wide launch) and the tokens after them (next[i]
    // is the token at p0 + i + 1). Launched kernel by kernel, `piece` columns at a time; nothing is guessed.
    void prompt(int slot, int p0, int n, const int *next, bool h16) {
        const int B0 = e->B;
        for (int c0 = 0; c0 < n; c0 += piece) {
            const int m = std::min(piece, n - c0);
            if (c0 + m > ncol) { fprintf(stderr, "mtp: a prompt launch of %d columns, room for %d\n", n, ncol); exit(1); }
            for (int i = 0; i < m; ++i) hcol[c0 + i] = Col{slot, p0 + c0 + i, 0, 0, next[c0 + i], 0, 0, 0};
            e->evn = 0;
            cols_in(c0, m);
            if (nhot && hcap) k_mtp_hot<<<1, 256, 0, e->s>>>(dcol + c0, m, hmark, hot + nhot0, hcnt, hcap);
            pass(e->hs, h16, c0, dcol + c0, nullptr, m);
            CK(cudaStreamSynchronize(e->s));                  // hcol's next piece is written after this one is read
        }
        e->configure(B0);
    }
    // C: one chained pass (a column through the layer, the mixer, the head) launched R times in a graph, best of
    // twelve; and the layer alone, and the head alone. The state of the head is meaningless afterwards.
    void bench(int slot, int pos) {
        const int B0 = e->B, R = 100;
        hcol[0] = Col{slot, pos, 0, 0, 0, 0, 0, 0};
        CK(cudaStreamSynchronize(e->s)); e->evn = 0; cols_in(0, 1); CK(cudaStreamSynchronize(e->s));
        const auto timed = [&](const char *name, auto fn) {
            cudaGraph_t gr; cudaGraphExec_t x;
            CK(cudaStreamBeginCapture(e->s, cudaStreamCaptureModeGlobal));
            for (int i = 0; i < R; ++i) { e->evn = 0; fn(); }
            CK(cudaStreamEndCapture(e->s, &gr)); pdl_edges(gr); CK(cudaGraphInstantiate(&x, gr, 0)); CK(cudaGraphDestroy(gr));
            double best = 1e30;
            for (int r = 0; r < 12; ++r) {
                CK(cudaStreamSynchronize(e->s)); const auto a = std::chrono::steady_clock::now();
                CK(cudaGraphLaunch(x, e->s)); CK(cudaStreamSynchronize(e->s));
                best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count() / R);
            }
            CK(cudaGraphExecDestroy(x));
            printf("  mtp bench %-34s %8.1f us\n", name, best);
        };
        timed("pass (input, layer, mixer, hot head)", [&] { pass(hs, false, 0, dcol, g, 1); head(0, g + 1); });
        timed("input and layer", [&] { pass(hs, false, 0, dcol, g, 1); });
        timed("mixer and hot head", [&] { head(0, g + 1); });
        if (nhot) { const int keep = nhot; nhot = 0; timed("mixer and whole head", [&] { head(0, g + 1); }); nhot = keep; }
        e->configure(B0);
    }
};

}  // namespace q4
