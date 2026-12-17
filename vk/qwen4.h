// Qwen4-35B-A3B in Vulkan: one stream, one token a step. The weights are the files engine/pack_q4.py wrote, the sizes
// come from dims.txt when the model is opened (as specialization constants, so one program runs every size), and the
// arithmetic is that of tools/q4_ref.py --q. The step is recorded once and submitted for every token; what changes from
// token to token is in StepIn and in the n-gram rows, which the processor looks up.
#pragma once
#include "vk.h"
#include "build/kernels.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <map>
#include <thread>

struct StepIn { int pos, tok, done, pad; uint32_t igroups[4], sgroups[4]; float c[64], s[64], bc[64], bs[64]; };

static void die(const char *a, const std::string &b = "") { fprintf(stderr, "%s%s\n", a, b.c_str()); exit(1); }

// Memory handed out in pieces of a few large allocations. Everything starts as zeros.
struct Arena {
    Gpu &g; bool host; std::vector<Buf> all; size_t used = 0;
    struct At { VkDeviceAddress a = 0; void *p = nullptr; size_t n = 0; };
    At get(size_t n) {
        n = (n + 255) & ~(size_t)255;
        if (all.empty() || used + n > all.back().n) { all.push_back(g.alloc(std::max(n, (size_t)32 << 20), host)); memset(all.back().p, 0, all.back().n); used = 0; }
        At r = {all.back().a + used, (char *)all.back().p + used, n}; used += n; return r;
    }
    ~Arena() { for (auto &b : all) g.free(b); }
};

static void read_into(const std::string &path, uint64_t off, char *dst, size_t n) {
    const size_t PC = (size_t)32 << 20; std::atomic<size_t> at{0}; std::atomic<bool> bad{false}; std::vector<std::thread> th;
    for (int t = 0; t < 4; ++t) th.emplace_back([&] {
        const HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) { bad = true; return; }
        for (size_t o; !bad && (o = at.fetch_add(PC)) < n;) {
            const DWORD w = (DWORD)std::min(PC, n - o); DWORD got = 0; OVERLAPPED ov = {}; ov.Offset = (DWORD)(off + o); ov.OffsetHigh = (DWORD)((off + o) >> 32);
            if (!ReadFile(h, dst + o, w, &got, &ov) || got != w) bad = true;
        }
        CloseHandle(h);
    });
    for (auto &t : th) t.join();
    if (bad) die("cannot read ", path);
}

// A packed file and its manifest (name, offset, bytes), in allocations the driver accepts.
struct Blob {
    struct E { uint64_t off; size_t n; int seg; }; std::map<std::string, E> e; std::vector<Buf> seg; std::vector<uint64_t> base; std::string txt;
    void open(Gpu &g, const std::string &stem) {
        txt = stem + ".txt"; FILE *f = fopen(txt.c_str(), "r"); if (!f) die("cannot open ", txt);
        char name[256]; unsigned long long off, n; std::vector<std::pair<std::string, E>> in; while (fscanf(f, "%255s %llu %llu", name, &off, &n) == 3) in.push_back({name, {off, (size_t)n, 0}}); fclose(f);
        if (in.empty()) die("nothing in ", txt);
        const uint64_t most = (uint64_t)1 << 30;
        for (size_t i = 0; i < in.size();) {
            size_t j = i + 1; while (j < in.size() && in[j].second.off + in[j].second.n - in[i].second.off <= most) ++j;
            const uint64_t b = in[i].second.off, len = in[j - 1].second.off + in[j - 1].second.n - b; Buf m = g.alloc((size_t)((len + 15) & ~15ull));
            read_into(stem + ".bin", b, (char *)m.p, (size_t)len);
            for (; i < j; ++i) { in[i].second.seg = (int)seg.size(); e[in[i].first] = in[i].second; }
            seg.push_back(m); base.push_back(b);
        }
    }
    const E &at(const std::string &n) const { const auto i = e.find(n); if (i == e.end()) die("missing in the packed files: ", n); return i->second; }
    VkDeviceAddress a(const std::string &n) const { const E &x = at(n); return seg[x.seg].a + (x.off - base[x.seg]); }
    const void *p(const std::string &n) const { const E &x = at(n); return (const char *)seg[x.seg].p + (x.off - base[x.seg]); }
};

// The n-gram table as Windows maps it: 16 rows a token, f32, bf16 or the 4-bit rows of tools/stream_ngram4.cu.
struct Ngram {
    struct Sh { const char *p; uint64_t rows; }; std::vector<Sh> sh; int dim = 0, kind = 0; size_t rowb = 0;
    void open(const std::string &dir, int want_dim, uint64_t want_rows) {
        dim = want_dim; FILE *f = fopen((dir + "/ngram4.txt").c_str(), "r"); if (!f) f = fopen((dir + "/ngram.txt").c_str(), "r"); if (!f) die("cannot open ngram.txt in ", dir);
        char line[2048]; uint64_t rows = 0;
        while (fgets(line, sizeof line, f)) {
            char *b = strchr(line, '|'); if (!b) continue; *b = 0; unsigned long long off, r; int d; char dt[16];
            if (sscanf(b + 1, "%llu|%llu|%d|%15s", &off, &r, &d, dt) != 4 || d != dim) die("ngram.txt: bad line for ", line);
            kind = !strcmp(dt, "F32") ? 0 : !strcmp(dt, "BF16") ? 1 : !strcmp(dt, "NL4") ? 2 : -1; if (kind < 0 || (kind == 2 && dim != 128)) die("ngram.txt: unsupported type ", dt);
            rowb = kind == 0 ? dim * 4 : kind == 1 ? dim * 2 : 72;
            std::string path = line;                         // a table that was moved lies beside the list that names it
            if (GetFileAttributesA(path.c_str()) == INVALID_FILE_ATTRIBUTES) path = dir + "/" + path.substr(path.find_last_of("/\\") + 1);
            const HANDLE fh = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING, FILE_FLAG_RANDOM_ACCESS, nullptr);
            const HANDLE mh = fh == INVALID_HANDLE_VALUE ? nullptr : CreateFileMappingA(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
            const char *v = mh ? (const char *)MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0) : nullptr; if (!v) die("cannot map ", path);
            sh.push_back({v + off, r}); rows += r;
        }
        fclose(f); if (rows != want_rows) die("ngram.txt: the number of rows is not the model's");
    }
    static float half(uint16_t h) {
        const int e = h >> 10 & 31, m = h & 1023; const float v = e == 0 ? ldexpf((float)m, -24) : e == 31 ? INFINITY : ldexpf((float)(m + 1024), e - 25); return h & 0x8000 ? -v : v;
    }
    void row(uint64_t r, float *out) const {
        static const float LV[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        size_t s = 0; while (s < sh.size() && r >= sh[s].rows) r -= sh[s++].rows; if (s == sh.size()) die("an n-gram row past the table");
        const char *p = sh[s].p + r * rowb;
        if (kind == 0) memcpy(out, p, rowb);
        else if (kind == 1) for (int i = 0; i < dim; ++i) { uint16_t b; memcpy(&b, p + 2 * i, 2); const uint32_t u = (uint32_t)b << 16; memcpy(out + i, &u, 4); }
        else for (int i = 0; i < dim; ++i) { uint16_t d; memcpy(&d, p + 2 * (i / 32), 2); out[i] = half(d) * LV[(uint8_t)p[8 + i / 2] >> (4 * (i & 1)) & 15]; }
    }
};

struct Qwen4 {
    Gpu &g; std::map<std::string, double> dim; Blob w, d; Ngram ng; Arena mem{g, false}, back{g, true}; std::map<std::string, Kernel> kern;
    int H, HC, R, L, V, KH, VH, LD, QH, KVH, HD, ROT, IH, ID, BB, RATIO, E, TOPK, I, SI, PLE, NGRAM, HEADS, EOS, ctx = 0, pos = 0; uint32_t eps = 0; double theta = 0;
    std::vector<int> hist; std::vector<float> inv; std::vector<Arena::At> state;
    VkBuffer in_buf = VK_NULL_HANDLE; size_t in_off = 0; Arena::At st, hs, l, pick, jobs, router; bool rbf = false; int sl_min = 160, sl_experts = 0; bool old_wait = false, merge = true; StepIn *in = nullptr; float *emb = nullptr;
    std::vector<Rec *> recs; std::vector<std::string> lab; bool trace = false, prof = false;
    explicit Qwen4(Gpu &gpu) : g(gpu) {}
    ~Qwen4() { vkDeviceWaitIdle(g.dev); for (auto r : recs) delete r; for (auto &k : kern) g.free(k.second); for (auto &b : w.seg) g.free(b); for (auto &b : d.seg) g.free(b); }

    int D(const char *n) const { const auto i = dim.find(n); if (i == dim.end()) die("dims.txt lacks ", n); return (int)i->second; }
    const Kernel &K(const char *name, const uint32_t *code, size_t bytes, uint32_t push, const std::vector<uint32_t> &spec) {
        std::string key = name; for (uint32_t v : spec) key += " " + std::to_string(v);
        auto i = kern.find(key); if (i == kern.end()) i = kern.emplace(key, g.kernel(code, bytes, push, spec)).first; return i->second;
    }
#define KN(name, P, ...) K(#name, spv_##name, sizeof spv_##name, sizeof(P), {__VA_ARGS__})

    // tr: a submit a layer instead of one for the step, and what the processor compares in memory it reads fast.
    void open(const std::string &dir, const std::string &tag, int context, bool tr = false, bool profile = false) {
        trace = tr; prof = profile; FILE *f = fopen((dir + "/dims.txt").c_str(), "r"); if (!f) die("cannot open dims.txt in ", dir);
        char tok[256]; while (fscanf(f, "%255s", tok) == 1) { char *q = strchr(tok, '='); if (!strncmp(tok, "-DQ4_", 5) && q) { *q = 0; dim[tok + 5] = atof(q + 1); } } fclose(f);
        H = D("H"); HC = D("HC"); R = D("R"); L = D("LAYERS"); V = D("V"); KH = D("KH"); VH = D("VH"); LD = D("LD"); QH = D("QH"); KVH = D("KVH"); HD = D("HD"); ROT = D("ROT"); IH = D("IH"); ID = D("ID");
        RATIO = D("RATIO"); BB = D("BUDGET") / RATIO; E = D("E"); TOPK = D("TOPK"); I = D("I"); SI = D("SI"); PLE = D("PLE_LAYER"); NGRAM = D("NGRAM"); HEADS = D("HEADS"); EOS = D("EOS"); theta = dim.at("THETA");
        const float ep = (float)dim.at("EPS"); memcpy(&eps, &ep, 4);
        if (H % 512 || I % 512 || HC * H > 8192 || (HC * H) % 4096 * (HC * H > 4096) || ROT > 128 || HD > 256 || NGRAM != 3 || D("PLE_K") != 4) die("sizes this engine does not run");
        ctx = (context + RATIO - 1) / RATIO * RATIO;
        for (int i = 0; i < ROT; i += 2) inv.push_back(1.0f / powf((float)theta, (float)i / (float)ROT));
        d.open(g, dir + "/q4-dense"); w.open(g, dir + "/q-" + tag); ng.open(dir, H / (2 * HEADS), (uint64_t)dim.at("NGRAM_ROWS"));
        pack_router(); st = mem.get(sizeof(StepIn)); in = (StepIn *)st.p; in_buf = mem.all.back().b; in_off = mem.used - st.n; record(); reset();
    }
    // The router's rows as bf16, half the bytes, if that loses nothing: the real model's were bf16 to begin with.
    void pack_router() {
        std::vector<uint16_t> v((size_t)L * E * H); rbf = true;
        for (int i = 0; i < L && rbf; ++i) {
            const size_t n = (size_t)E * H; std::vector<uint32_t> w(n); memcpy(w.data(), d.p("L" + std::to_string(i) + ".router"), n * 4);
            for (size_t k = 0; k < n; ++k) { rbf = rbf && !(w[k] & 0xFFFF); v[i * n + k] = (uint16_t)(w[k] >> 16); }
        }
        if (rbf) { router = mem.get(v.size() * 2); memcpy(router.p, v.data(), v.size() * 2); }
    }
    void reset() { for (auto &s : state) memset(s.p, 0, s.n); hist.assign(NGRAM - 1, EOS); pos = 0; }

    // ---- recording ----
    Rec *r = nullptr;
    void stamp(const char *n) { if (prof) { r->stamp(); lab.push_back(n); } }
    void then(const char *n) { r->wait(old_wait); stamp(n); }        // what follows needs what came before; with a profile, the time goes to n
    struct PMM { VkDeviceAddress T, x8, xt, srow, y; int N, K, ystride, pad; VkDeviceAddress jobs; };
    struct PEM { VkDeviceAddress x, sign, x8, xt; int stride, pad; };
    template <int N> struct PA { VkDeviceAddress a[N]; };
    // y = matrix x. njobs > 0: the matrices jobs names, N rows each; xj: each with a vector of its own.
    void mm(const std::string &m, VkDeviceAddress x8, VkDeviceAddress xt, VkDeviceAddress y, int N = 0, int njobs = 0, bool xj = false) {
        const size_t rows = w.at(m + ".R").n / 4, k = w.at(m + ".G").n / 4, q = w.at(m + ".Q").n; const int code = q == rows * k / 2 ? 4 : q == rows * k * 7 / 16 ? 3 : 0;
        if (!code) die("a code this engine does not have: ", m); if (!N) N = (int)rows;
        uint32_t SL = 1; while (SL < 8 && SL * 2 <= k / 512 && N / 16 * std::max(njobs, 1) * (int)SL < sl_min) SL *= 2;    // a wide part needs enough subgroups to go around
        if (njobs && sl_experts) SL = std::min<uint32_t>(sl_experts, (uint32_t)(k / 512));
        r->run(KN(mmq, PMM, 32 * SL, (uint32_t)code, SL, 1, njobs ? 1u : 0u, xj ? 1u : 0u), PMM{w.a(m + ".Q"), x8, xt, w.a(m + ".R"), y, N, (int)k, N, 0, jobs.a}, N / 16, std::max(njobs, 1));
    }
    void emit(const std::string &m, VkDeviceAddress x, VkDeviceAddress x8, VkDeviceAddress xt, bool act = false, int n = 1) {
        const int k = (int)(w.at(m + ".G").n / 4); r->run(KN(emit, PEM, 256, (uint32_t)k, act ? 1u : 0u), PEM{x, w.a(m + ".G"), x8, xt, act ? 2 * k : k, 0}, n);
    }
    struct Tmp { VkDeviceAddress hn, rot, mx, x8, xt, y, x, inj, o, yg, yg2, x8b, xtb, x8s, xts, yd, ysh, sg, we, qkv, qn, iq, score, list, emb, rl; } t;
    void gate(const std::string &n, bool inj) {
        const uint32_t W = HC * H, B = std::min(W, 4096u);
        r->run(KN(q4_gate_in, PA<11>, 256, (uint32_t)H, B, eps, (uint32_t)HC, (uint32_t)TOPK, (uint32_t)pend), PA<11>{hs.a, d.a(n + "hcn"), w.a(n + "mix.G"), t.hn, t.rot, t.mx, t.inj, pend == 2 ? t.yd : t.y, t.we, t.ysh, t.sg}, W / B); then("gate in"); landed();
        r->run(KN(q4_quant, PA<4>, 256, W, W / B), PA<4>{t.rot, t.mx, t.x8, t.xt}, 1); then("gate in");
        mm(n + "mix", t.x8, t.xt, t.y); then("gate down");
        r->run(KN(q4_gate_out, PA<5>, 256, (uint32_t)H, (uint32_t)HC, (uint32_t)R, inj ? 1u : 0u), PA<5>{t.y, t.hn, d.a(n + "mixu"), t.x, t.inj}, (H + 7) / 8); then("gate up");
    }
    // A sublayer's output waits (pend 1: t.y, 2: the experts') for the next gate, which adds it to the streams as it reads them.
    // Where something else reads the streams first, flush() adds it.
    int pend = 0; bool cut = false;
    void done(int what) { pend = what; cut = trace && what == 2; if (!merge) flush(); }
    void landed() { pend = 0; if (cut) { cut = false; r->end(); begin(); } }       // with trace, a submit ends when a layer's streams are whole
    void flush() {
        if (pend == 1) r->run(KN(q4_write, PA<3>, 64, (uint32_t)H, (uint32_t)HC), PA<3>{hs.a, t.inj, t.y}, (HC * H + 63) / 64);
        if (pend == 2) r->run(KN(q4_moe_out, PA<8>, 64, (uint32_t)H, (uint32_t)HC, (uint32_t)TOPK, 1), PA<8>{t.yd, t.we, t.ysh, 0, t.x, t.sg, t.inj, hs.a}, (H + 63) / 64);
        if (pend) { then("write"); landed(); }
    }
    Arena::At keep(size_t n) { const auto a = mem.get(n); state.push_back(a); return a; }
    void gdn(int i) {
        const std::string n = "L" + std::to_string(i) + "."; const int C = (2 * KH + VH) * LD; const auto ring = keep(3 * C * 4), S = keep((size_t)VH * LD * LD * 4);
        emit(n + "in", t.x, t.x8, t.xt); then("emit"); mm(n + "in", t.x8, t.xt, t.y); then("linear in");
        const PA<10> p = {t.y, d.a(n + "convw"), ring.a, t.qkv, d.a(n + "a_log"), d.a(n + "dt_bias"), d.a(n + "gnorm"), S.a, t.o, st.a}; const uint32_t ld = LD, kh = KH, vh = VH;
        r->run(KN(q4_gdn, PA<10>, ld, kh, vh, ld, 0, eps), p, 2 * KH + VH); then("linear state"); r->run(KN(q4_gdn, PA<10>, ld, kh, vh, ld, 1, eps), p, VH); then("linear state");
        emit(n + "out", t.o, t.x8, t.xt); then("emit"); mm(n + "out", t.x8, t.xt, t.y); then("linear out");
    }
    void attn(int i) {
        const std::string n = "L" + std::to_string(i) + "."; const size_t kv = (size_t)ctx * KVH * HD * 4; const auto Kc = mem.get(kv), Vc = mem.get(kv), IG = mem.get((size_t)ctx / RATIO * ID * 4), raw = keep(RATIO * ID * 4);
        emit(n + "qkv", t.x, t.x8, t.xt); then("emit"); mm(n + "qkv", t.x8, t.xt, t.y); then("attention in");
        const PA<12> p = {t.y, d.a(n + "q_norm"), d.a(n + "k_norm"), d.a(n + "iq_norm"), d.a(n + "ik_norm"), t.qn, Kc.a, Vc.a, t.iq, raw.a, IG.a, st.a};
        const uint32_t qh = QH, kvh = KVH, hd = HD, ih = IH, id = ID, rot = ROT, ra = RATIO, bb = BB;
        r->run(KN(q4_attn_prep, PA<12>, hd, qh, kvh, hd, ih, id, rot, ra, 0, eps), p, QH + KVH); r->run(KN(q4_attn_prep, PA<12>, id, qh, kvh, hd, ih, id, rot, ra, 1, eps), p, IH + 1); then("attention");
        r->run_at(KN(q4_iscore, PA<4>, 64, ih, id), PA<4>{t.iq, IG.a, t.score, st.a}, in_buf, in_off + offsetof(StepIn, igroups)); r->wait(old_wait);
        r->run_at(KN(q4_iselect, PA<3>, 256, bb), PA<3>{t.score, t.list, st.a}, in_buf, in_off + offsetof(StepIn, sgroups)); then("attention");
        r->run(KN(q4_attn, PA<7>, 256, qh, kvh, hd, bb, ra), PA<7>{t.qn, Kc.a, Vc.a, t.list, t.y, t.o, st.a}, QH); then("attention");
        emit(n + "o", t.o, t.x8, t.xt); then("emit"); mm(n + "o", t.x8, t.xt, t.y); then("attention out");
    }
    void moe(int i) {
        const std::string n = "L" + std::to_string(i) + "."; const uint32_t h = H, hc = HC, k = TOPK;
        const PA<8> p = {t.yd, t.we, t.ysh, d.a(n + "sgate"), t.x, t.sg, t.inj, hs.a};
        emit(n + "sgu", t.x, t.x8, t.xt); const PA<5> q = {rbf ? router.a + (size_t)i * E * H * 2 : d.a(n + "router"), t.x, t.rl, jobs_at(i), t.we}; const uint32_t e = E;
        r->run(KN(q4_router, PA<5>, 256, h, e, k, 0, rbf ? 1u : 0u), q, (E + 7) / 8);
        r->run(KN(q4_moe_out, PA<8>, 256, h, hc, k, 0), p, 1); then("router"); jobs = {jobs_at(i), nullptr, 0};
        r->run(KN(q4_router, PA<5>, 256, h, e, k, 1, 0), q, 1); mm(n + "sgu", t.x8, t.xt, t.yg2); then("router");
        mm(n + "egu", t.x8, t.xt, t.yg, 2 * I, TOPK); then("experts up");
        emit(n + "edown", t.yg, t.x8b, t.xtb, true, TOPK); emit(n + "sdown", t.yg2, t.x8s, t.xts, true); then("emit");
        mm(n + "edown", t.x8b, t.xtb, t.yd, H, TOPK, true); mm(n + "sdown", t.x8s, t.xts, t.ysh); then("experts down"); done(2);
    }
    Arena::At alljobs; VkDeviceAddress jobs_at(int i) const { return alljobs.a + (size_t)i * TOPK * 4; }
    const uint32_t *experts(int i) const { return (const uint32_t *)alljobs.p + (size_t)i * TOPK; }
    void begin() { r = new Rec(g, prof ? 4096 : 1); recs.push_back(r); stamp("start"); }
    void record() {
        Arena &o = trace ? back : mem; const int W = HC * H, C = (2 * KH + VH) * LD, in_rows = std::max({C + VH * LD + 2 * VH, QH * 2 * HD + 2 * KVH * HD + (IH + 1) * ID, 5 * H, R + 16});
        hs = o.get(W * 4); l = o.get((size_t)V * 4); pick = back.get(4); alljobs = o.get((size_t)L * TOPK * 4);
        const auto a = [&](size_t n) { return mem.get(n * 4).a; };
        t.hn = a(W); t.rot = a(W); t.mx = a(16); t.x8 = a(std::max(W, 2 * H)); t.xt = a(2); t.y = a(in_rows + 16); t.x = a(H); t.inj = a(HC); t.o = a(std::max(VH * LD, QH * HD)); t.yg = a((size_t)TOPK * 2 * I); t.yg2 = a(2 * SI);
        t.x8b = a((size_t)TOPK * I); t.xtb = a(2 * TOPK); t.x8s = a(SI); t.xts = a(2); t.yd = a((size_t)TOPK * H); t.ysh = a(H); t.sg = a(4); t.we = a(TOPK); t.qkv = a(C); t.qn = a(QH * HD); t.iq = a(IH * ID); t.score = a(ctx / RATIO + 1); t.list = a(BB); t.rl = a(E);
        const auto em = mem.get(H * 4); t.emb = em.a; emb = (float *)em.p; jobs = {alljobs.a, nullptr, 0};
        begin(); r->run(KN(q4_embed, PA<3>, 64, (uint32_t)H, (uint32_t)HC), PA<3>{d.a("embed"), hs.a, st.a}, (H + 63) / 64); then("embed");
        for (int i = 0; i < L; ++i) {
            const std::string n = "L" + std::to_string(i) + ".";
            if (i == PLE) {
                flush();
                emit("ple.kv", t.emb, t.x8, t.xt); then("n-gram"); mm("ple.kv", t.x8, t.xt, t.y); then("n-gram");
                r->run(KN(q4_ple, PA<8>, 256, (uint32_t)H, (uint32_t)HC, eps), PA<8>{t.y, hs.a, d.a("ple.nkey"), d.a("ple.nquery"), d.a("ple.nconv"), d.a("ple.convw"), keep(9 * W * 4).a, st.a}, HC); then("n-gram");
            }
            gate(n + "a.", true); if (i % 4 == 3) attn(i); else gdn(i); done(1); gate(n + "m.", true); moe(i);
        }
        gate("mixer.", false); emit("head", t.x, t.x8, t.xt); then("emit"); mm("head", t.x8, t.xt, l.a); then("head");
        const PA<3> q = {l.a, mem.get((size_t)(V + 1023) / 1024 * 8).a, pick.a};
        r->run(KN(q4_pick, PA<3>, 256, (uint32_t)V, 0), q, (V + 8191) / 8192); then("pick"); r->run(KN(q4_pick, PA<3>, 256, (uint32_t)V, 1), q, 1); then("pick"); r->end();
    }

    // ---- running ----
    void rows(int tok) {                                     // the n-gram rows of the newest token (tools/q4_ref.py, ngram_rows)
        hist.push_back(tok); const int64_t *mult = (const int64_t *)d.p("ple.mult"), *sz = (const int64_t *)d.p("ple.sizes"), *of = (const int64_t *)d.p("ple.offs"); const size_t n = hist.size();
        uint64_t sh[3]; bool cut = false;
        for (int s = 0; s < NGRAM; ++s) { cut = cut || (s > 0 && hist[n - 1 - s] == EOS); sh[s] = cut ? (uint64_t)EOS : (uint64_t)hist[n - 1 - s]; }
        uint64_t m = sh[0] * (uint64_t)mult[0]; const int dw = H / (2 * HEADS);
        for (int k = 2; k <= NGRAM; ++k) {
            m ^= sh[k - 1] * (uint64_t)mult[k - 1];
            for (int h = (k - 2) * HEADS; h < (k - 1) * HEADS; ++h) { int64_t q = (int64_t)m % sz[h]; if (q < 0) q += sz[h]; ng.row((uint64_t)(q + of[h]), emb + h * dw); }
        }
    }
    int step(int tok, const std::function<void(int)> &layer = nullptr) {
        if (pos >= ctx) die("the context is full"); rows(tok);
        in->pos = pos; in->tok = tok; in->done = (pos + 1) / RATIO; const bool sel = in->done > BB;
        in->igroups[0] = sel ? (in->done + 63) / 64 : 0; in->igroups[1] = in->igroups[2] = 1; in->sgroups[0] = sel; in->sgroups[1] = in->sgroups[2] = 1;
        const int bp = pos / RATIO * RATIO;
        for (int i = 0; i < ROT / 2; ++i) { const float a = (float)pos * inv[i], b = (float)bp * inv[i]; in->c[i] = cosf(a); in->s[i] = sinf(a); in->bc[i] = cosf(b); in->bs[i] = sinf(b); }
        for (size_t i = 0; i < recs.size(); ++i) { recs[i]->go(); if (layer && i < (size_t)L) layer((int)i); }
        ++pos; return (int)*(const uint32_t *)pick.p;
    }
};
