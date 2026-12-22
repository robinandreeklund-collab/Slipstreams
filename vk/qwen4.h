// Qwen4-35B-A3B in Vulkan: one stream. The weights are the files engine/pack_q4.py wrote, the sizes come from dims.txt
// when the model is opened (as specialization constants, so one program runs every size), and the arithmetic is that of
// tools/q4_ref.py --q.
//
// A launch takes the next n tokens, a column each. It is recorded once for every width B and submitted for any n <= B; what
// changes from launch to launch is in ColIn and in the n-gram rows, which the processor looks up. One column and many run the
// same kernels, and the order of every sum within a column is the same, so a prompt leaves the same state however it was cut.
#pragma once
#include "vk.h"
#include "build/kernels.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <map>
#include <thread>

struct ColIn { int pos, tok, done, n, base, odd, see, p1; float c[64], s[64], bc[64], bs[64]; };

static void die(const char *a, const std::string &b = "") { fprintf(stderr, "%s%s\n", a, b.c_str()); exit(1); }

// Memory handed out in pieces of a few large allocations. Everything starts as zeros.
struct Arena {
    Gpu &g; bool host; std::vector<Buf> all; size_t used = 0;
    struct At { VkDeviceAddress a = 0; void *p = nullptr; size_t n = 0; VkBuffer b = VK_NULL_HANDLE; size_t off = 0; };
    At get(size_t n) {
        n = (n + 255) & ~(size_t)255;
        if (all.empty() || used + n > all.back().n) { all.push_back(g.alloc(std::max(n, (size_t)32 << 20), host)); memset(all.back().p, 0, all.back().n); used = 0; }
        At r = {all.back().a + used, (char *)all.back().p + used, n, all.back().b, used}; used += n; return r;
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

// The images of a prompt: where each one's rows stand, as merged height x width, and the rows themselves, H floats each. As in engine/q4.cu a
// row takes the place of its image token's embedding, and text after an image goes on at the larger of its two sides: rotary positions run by
// time, height and width there, while keys and values stay where the token is.
struct Images {
    struct Grid { int start, h, w, off; }; std::vector<Grid> grids; std::vector<float> rows;
    bool same(const Images &o) const { return grids.size() == o.grids.size() && rows.size() == o.rows.size() && (grids.empty() || !memcmp(grids.data(), o.grids.data(), grids.size() * sizeof(Grid))) && (rows.empty() || !memcmp(rows.data(), o.rows.data(), rows.size() * 4)); }
    int row(int p) const { for (auto &g : grids) if (p >= g.start && p < g.start + g.h * g.w) return g.off + p - g.start; return -1; }
    int rotary(int p, int pair) const {                      // pair: which of the ROT / 2 rotated pairs, dealt out to time, height and width in turn
        int d = 0;
        for (auto &g : grids) {
            const int k = p - g.start; if (k < 0) break;
            if (k < g.h * g.w) { const int axis = pair % 3; return g.start + d + (axis == 1 ? k / g.w : axis == 2 && pair < 30 ? k % g.w : 0); }
            d += std::max(g.h, g.w) - g.h * g.w;
        }
        return p + d;
    }
};

struct Qwen4 {
    Gpu &g; std::map<std::string, double> dim; Blob w, d; Ngram ng; Arena mem{g, false}, back{g, true}; std::map<std::string, Kernel> kern;
    int H, HC, R, L, V, KH, VH, LD, QH, KVH, HD, ROT, IH, ID, BB, RATIO, E, TOPK, I, SI, PLE, NGRAM, HEADS, EOS, ctx = 0, pos = 0; uint32_t eps = 0; double theta = 0;
    std::vector<int> hist; std::vector<float> inv; std::vector<Arena::At> state;
    static constexpr int SEE = 4096; Images images; Arena::At seen_at;     // SEE: rows of all the images of a prompt together
    Arena::At st, ind, args, hs, l, pick, router, alljobs, lists; bool rbf = false; int sl_min = 160, sl_experts = 0, odd = 0, RN = 0; ColIn *in = nullptr; float *emb = nullptr;
    struct Launch { int B, NO; std::vector<Rec *> body, tail; std::vector<std::string> lab, tlab; }; std::vector<Launch> launches;      // widths, ascending; tail: the logits of the last column
    bool trace = false, prof = false, merge = false; int gate1[3] = {1, 1, 256}; bool gdn1 = true;    // one column: values h a subgroup sums at once, how many times, lanes a workgroup; the state's two last parts in one
    explicit Qwen4(Gpu &gpu) : g(gpu) {}
    ~Qwen4() { vkDeviceWaitIdle(g.dev); for (auto &u : launches) { for (auto q : u.body) delete q; for (auto q : u.tail) delete q; } delete save; delete load; for (auto &k : kern) g.free(k.second); for (auto &b : w.seg) g.free(b); for (auto &b : d.seg) g.free(b); }

    int D(const char *n) const { const auto i = dim.find(n); if (i == dim.end()) die("dims.txt lacks ", n); return (int)i->second; }
    const Kernel &K(const char *name, const uint32_t *code, size_t bytes, uint32_t push, const std::vector<uint32_t> &spec) {
        std::string key = name; for (uint32_t v : spec) key += " " + std::to_string(v);
        auto i = kern.find(key); if (i == kern.end()) i = kern.emplace(key, g.kernel(code, bytes, push, spec)).first; return i->second;
    }
#define KN(name, P, ...) K(#name, spv_##name, sizeof spv_##name, sizeof(P), {__VA_ARGS__})

    // widths: the launches to record, each with the vectors a product takes at once. tr: a submit a layer, and what the processor
    // compares in memory it reads fast.
    void open(const std::string &dir, const std::string &tag, int context, std::vector<std::pair<int, int>> widths, bool tr = false, bool profile = false) {
        trace = tr; prof = profile; FILE *f = fopen((dir + "/dims.txt").c_str(), "r"); if (!f) die("cannot open dims.txt in ", dir);
        char tok[256]; while (fscanf(f, "%255s", tok) == 1) { char *q = strchr(tok, '='); if (!strncmp(tok, "-DQ4_", 5) && q) { *q = 0; dim[tok + 5] = atof(q + 1); } } fclose(f);
        H = D("H"); HC = D("HC"); R = D("R"); L = D("LAYERS"); V = D("V"); KH = D("KH"); VH = D("VH"); LD = D("LD"); QH = D("QH"); KVH = D("KVH"); HD = D("HD"); ROT = D("ROT"); IH = D("IH"); ID = D("ID");
        RATIO = D("RATIO"); BB = D("BUDGET") / RATIO; E = D("E"); TOPK = D("TOPK"); I = D("I"); SI = D("SI"); PLE = D("PLE_LAYER"); NGRAM = D("NGRAM"); HEADS = D("HEADS"); EOS = D("EOS"); theta = dim.at("THETA");
        const float ep = (float)dim.at("EPS"); memcpy(&eps, &ep, 4);
        if (H % 512 || I % 512 || HC * H > 8192 || (HC * H) % 4096 * (HC * H > 4096) || ROT > 128 || HD > 256 || NGRAM != 3 || D("PLE_K") != 4) die("sizes this engine does not run");
        ctx = (context + RATIO - 1) / RATIO * RATIO;
        for (int i = 0; i < ROT; i += 2) inv.push_back(1.0f / powf((float)theta, (float)i / (float)ROT));
        d.open(g, dir + "/q4-dense"); w.open(g, dir + "/q-" + tag); ng.open(dir, H / (2 * HEADS), (uint64_t)dim.at("NGRAM_ROWS"));
        if (HC != 4 || IH != 4 || ID != 128 || R > 256 || R % 8) die("the gate and the index are written for 4 streams, 4 index heads of 128 and at most 256 gate values");
        pack_router(); std::sort(widths.begin(), widths.end()); if (widths.empty() || widths[0].first != 1) die("the launches need one of a single column");
        room(widths.back().first); for (auto &v : widths) { layer_at = 0; record(v.first, std::min(v.first, v.second)); } reset();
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
    // The images of the prompt that comes next. What was read before is kept only if it was read with the same ones.
    void see(Images &&v) {
        if (v.same(images)) return;
        images = std::move(v); reset(); mark = -1; if (images.rows.empty()) return;
        if (!seen_at.p || images.rows.size() > (size_t)SEE * H) die("more image rows than there is room for");
        memcpy(seen_at.p, images.rows.data(), images.rows.size() * 4);
    }
    void reset() { for (auto &s : state) memset(s.p, 0, s.n); hist.assign(NGRAM - 1, EOS); pos = odd = 0; }

    // ---- recording ----
    Rec *r = nullptr; std::vector<Rec *> *into = nullptr; std::vector<std::string> *lab = nullptr; int B = 1, NO = 1;
    void stamp(const char *n) { if (prof) { r->stamp(); lab->push_back(n); } }
    void then(const char *n, bool ind_args = false) { r->wait(ind_args); stamp(n); }    // what follows needs what came before; with a profile, the time goes to n
    void begin() { r = new Rec(g, prof ? 4096 : 1); into->push_back(r); stamp("start"); }
    struct PMM { VkDeviceAddress T, x8, xt, srow, y; int N, K, ystride, pad; VkDeviceAddress jobs; };
    struct PEM { VkDeviceAddress x, sign, x8, xt; int stride, per; VkDeviceAddress st; };
    template <int N> struct PA { VkDeviceAddress a[N]; };
    uint32_t rows_of(const std::string &m) const { return (uint32_t)(w.at(m + ".R").n / 4); }
    // y = matrix x, for every column, or (N rows of it an expert) for the experts the columns chose: x and y number j are job j's, or
    // with xj false x is the job's column's.
    void mm(const std::string &m, VkDeviceAddress x8, VkDeviceAddress xt, VkDeviceAddress y, int N = 0, bool xj = false, VkDeviceAddress jobs = 0) {
        const size_t rows = rows_of(m), k = w.at(m + ".G").n / 4, q = w.at(m + ".Q").n; const int code = q == rows * k / 2 ? 4 : q == rows * k * 7 / 16 ? 3 : 0; const bool ex = N != 0;
        if (!code) die("a code this engine does not have: ", m); if (!ex) N = (int)rows;
        const int many = ex ? B * TOPK / NO : (B + NO - 1) / NO;
        uint32_t SL = 1; while (SL < 8 && SL * 2 <= k / 512 && N / 16 * many * (int)SL < sl_min) SL *= 2;              // a wide part needs enough subgroups to go around
        if (ex && sl_experts) SL = std::min<uint32_t>(sl_experts, (uint32_t)(k / 512));
        const uint32_t mode = ex ? B == 1 ? 1 : 2 : B == 1 ? 0 : 3; if (!ex) jobs = st.a;
        const Kernel &kn = KN(mmq, PMM, 32 * SL, (uint32_t)code, SL, (uint32_t)NO, mode, xj ? 1u : 0u, (uint32_t)TOPK);
        const PMM p = {w.a(m + ".Q"), x8, xt, w.a(m + ".R"), y, N, (int)k, N, 0, mode == 2 ? lists.a : jobs};
        if (mode == 2) r->run_at(kn, p, args.b, args.off + (xj ? 16 : 0)); else r->run(kn, p, N / 16, ex ? TOPK : many);
    }
    void emit(const std::string &m, VkDeviceAddress x, VkDeviceAddress x8, VkDeviceAddress xt, bool act = false, int n = 1) {
        const int k = (int)(w.at(m + ".G").n / 4); r->run(KN(emit, PEM, 256, (uint32_t)k, act ? 1u : 0u), PEM{x, w.a(m + ".G"), x8, xt, act ? 2 * k : k, n, st.a}, n * B);
    }
    struct Tmp { VkDeviceAddress hn, rot, mx, x8, xt, y, x, inj, o, yg, yg2, x8b, xtb, x8s, xts, yd, ysh, sg, we, qkv, qn, iq, score, list, aw, emb, rl, gv, best; } t;
    void gate(const std::string &n, bool inj) {
        const uint32_t W = HC * H, KB = std::min(W, 4096u);
        r->run(KN(q4_gate_in, PA<12>, 256, (uint32_t)H, KB, eps, (uint32_t)HC, (uint32_t)TOPK, (uint32_t)pend), PA<12>{hs.a, d.a(n + "hcn"), w.a(n + "mix.G"), t.hn, t.rot, t.mx, t.inj, pend == 2 ? t.yd : t.y, t.we, t.ysh, t.sg, st.a}, W / KB, B); then("gate in"); landed();
        r->run(KN(q4_quant, PA<5>, 256, W, W / KB), PA<5>{t.rot, t.mx, t.x8, t.xt, st.a}, 1, B); then("gate in");
        mm(n + "mix", t.x8, t.xt, t.y); then("gate down");
        const int hr = B == 1 ? gate1[0] : std::max(1, 8 / NO), qn = B == 1 ? gate1[1] : NO, gl = B == 1 ? gate1[2] : 256, gr = gl / 32 * hr * qn;
        r->run(KN(q4_gate_out, PA<6>, (uint32_t)gl, (uint32_t)H, (uint32_t)HC, (uint32_t)R, inj ? 1u : 0u, rows_of(n + "mix"), (uint32_t)NO, (uint32_t)hr, (uint32_t)qn), PA<6>{t.y, t.hn, d.a(n + "mixu"), t.x, t.inj, st.a}, (H + gr - 1) / gr, (B + NO - 1) / NO); then("gate up");
    }
    // A sublayer's output (pend 1: t.y, 2: the experts') is added to the streams by flush(); with merge it waits for the next gate,
    // which adds it as it reads them. That saves a stage and was still 3.5 % slower on a Z13. A wide launch, and any with trace, is a submit a layer: Windows
    // resets a driver that is busy for two seconds.
    int pend = 0; bool cut = false;
    void done(int what) { pend = what; cut = (trace || B > 8) && what == 2; if (!merge) flush(); }
    void landed() { pend = 0; if (cut) { cut = false; r->end(); begin(); } }
    void flush() {
        if (pend == 1) r->run(KN(q4_write, PA<4>, 64, (uint32_t)H, (uint32_t)HC), PA<4>{hs.a, t.inj, t.y, st.a}, (HC * H + 63) / 64, B);
        if (pend == 2) r->run(KN(q4_moe_out, PA<9>, 64, (uint32_t)H, (uint32_t)HC, (uint32_t)TOPK, 1), PA<9>{t.yd, t.we, t.ysh, 0, t.x, t.sg, t.inj, hs.a, st.a}, (H + 63) / 64, B);
        if (pend) { then("write"); landed(); }
    }
    // What the conversation leaves behind, layer by layer: made by the first recording, found again by the others.
    struct Keep { Arena::At a[4]; }; std::vector<Keep> kept; size_t layer_at = 0;
    Keep &keep(std::vector<size_t> n, size_t zeroed) {       // the first `zeroed` of them start every conversation as zeros
        if (layer_at == kept.size()) { Keep k; for (size_t i = 0; i < n.size(); ++i) { k.a[i] = mem.get(n[i]); if (i < zeroed) state.push_back(k.a[i]); } kept.push_back(k); }
        return kept[layer_at++];
    }
    void gdn(int i) {
        const std::string n = "L" + std::to_string(i) + "."; const size_t C = (2 * KH + VH) * LD; const Keep &k = keep({6 * C * 4, (size_t)VH * LD * LD * 4}, 2);
        emit(n + "in", t.x, t.x8, t.xt); then("emit"); mm(n + "in", t.x8, t.xt, t.y); then("linear in");
        const PA<10> p = {t.y, d.a(n + "convw"), k.a[0].a, t.qkv, d.a(n + "a_log"), d.a(n + "dt_bias"), d.a(n + "gnorm"), k.a[1].a, t.o, st.a}; const uint32_t ld = LD, kh = KH, vh = VH, ps = rows_of(n + "in");
        r->run(KN(q4_gdn, PA<10>, ld, kh, vh, ld, 0, eps, ps), p, 2 * KH + VH, B); then("linear state"); r->run(KN(q4_gdn, PA<10>, 4 * ld, kh, vh, ld, B == 1 && gdn1 ? 3u : 1u, eps, ps), p, VH); then("linear state");
        if (B > 1 || !gdn1) r->run(KN(q4_gdn, PA<10>, ld, kh, vh, ld, 2, eps, ps), p, VH, B), then("linear state");
        emit(n + "out", t.o, t.x8, t.xt); then("emit"); mm(n + "out", t.x8, t.xt, t.y); then("linear out");
    }
    void attn(int i) {
        const std::string n = "L" + std::to_string(i) + "."; const size_t kv = (size_t)ctx * KVH * HD * 4; const Keep &k = keep({(size_t)RN * ID * 4, kv, kv, (size_t)ctx / RATIO * ID * 4}, 1);
        emit(n + "qkv", t.x, t.x8, t.xt); then("emit"); mm(n + "qkv", t.x8, t.xt, t.y); then("attention in");
        const VkDeviceAddress Kc = k.a[1].a, Vc = k.a[2].a, IG = k.a[3].a;
        const PA<12> p = {t.y, d.a(n + "q_norm"), d.a(n + "k_norm"), d.a(n + "iq_norm"), d.a(n + "ik_norm"), t.qn, Kc, Vc, t.iq, k.a[0].a, IG, st.a};
        const uint32_t qh = QH, kvh = KVH, hd = HD, ih = IH, id = ID, rot = ROT, ra = RATIO, bb = BB, ps = rows_of(n + "qkv"), rn = RN, sb = ctx / RATIO, sl = ((BB + 1) * RATIO + 255) / 256;
        r->run(KN(q4_attn_prep, PA<12>, hd, qh, kvh, hd, ih, id, rot, ra, 0, eps, ps, rn), p, QH + KVH, B); r->run(KN(q4_attn_prep, PA<12>, id, qh, kvh, hd, ih, id, rot, ra, 1, eps, ps, rn), p, IH + 1, B); then("attention");
        r->run_at(KN(q4_iscore, PA<4>, 256, ih, id, (uint32_t)NO, sb), PA<4>{t.iq, IG, t.score, st.a}, ind.b, ind.off); then("index, score");
        r->run_at(KN(q4_iselect, PA<3>, 256, bb, sb), PA<3>{t.score, t.list, st.a}, ind.b, ind.off + 16); then("index, choose");
        const PA<8> q = {t.qn, Kc, Vc, t.list, t.y, t.o, t.aw, st.a};
        r->run(KN(q4_attn, PA<8>, 256, qh, kvh, hd, bb, ra, ps, 0), q, KVH * sl, B); then("attention"); r->run(KN(q4_attn, PA<8>, 256, qh, kvh, hd, bb, ra, ps, 1), q, KVH, B); then("attention");
        emit(n + "o", t.o, t.x8, t.xt); then("emit"); mm(n + "o", t.x8, t.xt, t.y); then("attention out");
    }
    void moe(int i) {
        const std::string n = "L" + std::to_string(i) + "."; const uint32_t h = H, hc = HC, k = TOPK, e = E; const VkDeviceAddress jobs = jobs_at(i);
        emit(n + "sgu", t.x, t.x8, t.xt); const PA<6> q = {rbf ? router.a + (size_t)i * E * H * 2 : d.a(n + "router"), t.x, t.rl, jobs, t.we, st.a};
        r->run(KN(q4_router, PA<6>, 256, h, e, k, 0, rbf ? 1u : 0u), q, (E + 7) / 8, B);
        r->run(KN(q4_moe_out, PA<9>, 256, h, hc, k, 0), PA<9>{t.yd, t.we, t.ysh, d.a(n + "sgate"), t.x, t.sg, t.inj, hs.a, st.a}, 1, B); then("router");
        r->run(KN(q4_router, PA<6>, 256, h, e, k, 1, 0), q, 1, B); if (B == 1) mm(n + "sgu", t.x8, t.xt, t.yg2); then("router");
        if (B > 1) { r->run(KN(q4_group, PA<4>, 256, e, k, (uint32_t)NO, (uint32_t)(2 * I / 16), h / 16), PA<4>{jobs, lists.a, args.a, st.a}, 1); mm(n + "sgu", t.x8, t.xt, t.yg2); then("router", true); }
        mm(n + "egu", t.x8, t.xt, t.yg, 2 * I, false, jobs); then("experts up");
        emit(n + "edown", t.yg, t.x8b, t.xtb, true, TOPK); emit(n + "sdown", t.yg2, t.x8s, t.xts, true); then("emit", B > 1);
        mm(n + "edown", t.x8b, t.xtb, t.yd, H, true, jobs); mm(n + "sdown", t.x8s, t.xts, t.ysh); then("experts down"); done(2);
    }
    size_t M = 1;                                            // the widest launch: what the buffers have room for
    VkDeviceAddress jobs_at(int i) const { return alljobs.a + (size_t)i * M * TOPK * 4; }
    const uint32_t *experts(int i, int col) const { return (const uint32_t *)alljobs.p + ((size_t)i * M + col) * TOPK; }
    void room(int widest) {
        M = (size_t)(widest + 7) / 8 * 8; RN = (int)M + 12; Arena &o = trace ? back : mem; const size_t W = HC * H, C = (2 * KH + VH) * LD, in_rows = std::max({C + VH * LD + 2 * VH, (size_t)(QH * 2 * HD + 2 * KVH * HD + (IH + 1) * ID), (size_t)5 * H, (size_t)R + 16});
        st = mem.get(M * sizeof(ColIn)); in = (ColIn *)st.p; ind = mem.get(32); args = mem.get(32); lists = mem.get((M * TOPK + E) * 2 * 4 + E * 64);
        seen_at = mem.get((size_t)SEE * H * 4); hs = o.get(M * W * 4); l = o.get((size_t)V * 4); pick = back.get(4); alljobs = o.get(L * M * TOPK * 4);
        const auto a = [&](size_t n) { return mem.get(M * n * 4).a; };
        t.hn = a(W); t.rot = a(W); t.mx = a(16); t.x8 = a(std::max(W, (size_t)2 * H) / 4); t.xt = a(2); t.y = a(in_rows + 16); t.x = a(H); t.inj = a(HC); t.o = a(std::max(VH * LD, QH * HD)); t.yg = a((size_t)TOPK * 2 * I); t.yg2 = a(2 * SI);
        t.x8b = a((size_t)TOPK * I / 4); t.xtb = a(2 * TOPK); t.x8s = a(SI / 4); t.xts = a(2); t.yd = a((size_t)TOPK * H); t.ysh = a(H); t.sg = a(1); t.we = a(TOPK); t.qkv = a(C); t.qn = a(QH * HD); t.iq = a(IH * ID);
        t.score = a(ctx / RATIO); t.list = a(BB); t.aw = a((size_t)QH * (BB + 1) * RATIO); t.rl = a(E); t.gv = a(W); t.best = mem.get((size_t)(V + 1023) / 1024 * 8).a;
        const auto em = mem.get(M * H * 4); t.emb = em.a; emb = (float *)em.p;
    }
    void record(int columns, int at_once) {
        launches.push_back({columns, at_once}); Launch &u = launches.back(); B = columns; NO = at_once; into = &u.body; lab = &u.lab; const uint32_t h = H, hc = HC;
        begin(); r->run(KN(q4_embed, PA<4>, 64, h, hc, 0), PA<4>{d.a("embed"), hs.a, st.a, seen_at.a}, (H + 63) / 64, B); then("embed");
        for (int i = 0; i < L; ++i) {
            const std::string n = "L" + std::to_string(i) + ".";
            if (i == PLE) {
                flush(); const PA<9> p = {t.y, hs.a, d.a("ple.nkey"), d.a("ple.nquery"), d.a("ple.nconv"), d.a("ple.convw"), keep({(size_t)RN * HC * H * 4}, 1).a[0].a, t.gv, st.a};
                emit("ple.kv", t.emb, t.x8, t.xt); then("n-gram"); mm("ple.kv", t.x8, t.xt, t.y); then("n-gram");
                r->run(KN(q4_ple, PA<9>, 256, h, hc, eps, 0, (uint32_t)RN), p, HC, B); then("n-gram"); r->run(KN(q4_ple, PA<9>, 256, h, hc, eps, 1, (uint32_t)RN), p, HC * H / 256, B); then("n-gram");
            }
            gate(n + "a.", true); if (i % 4 == 3) attn(i); else gdn(i); done(1); gate(n + "m.", true); moe(i);
        }
        // The logits: of the last column, which first becomes column 0, and then as for one.
        if (B > 1) flush();
        if (B > 1) { r->end(); into = &u.tail; lab = &u.tlab; begin(); r->run(KN(q4_embed, PA<4>, 64, h, hc, 1), PA<4>{0, hs.a, st.a, 0}, (H * HC + 63) / 64); then("head"); B = NO = 1; }
        gate("mixer.", false); emit("head", t.x, t.x8, t.xt); then("emit"); mm("head", t.x8, t.xt, l.a); then("head");
        const PA<3> q = {l.a, t.best, pick.a};
        r->run(KN(q4_pick, PA<3>, 256, (uint32_t)V, 0), q, (V + 8191) / 8192); then("pick"); r->run(KN(q4_pick, PA<3>, 256, (uint32_t)V, 1), q, 1); then("pick"); r->end();
    }

    // ---- running ----
    // The n-gram rows of the launch's tokens (tools/q4_ref.py, ngram_rows), read by several threads when there are many: the
    // table is a file Windows maps, so the first touch of a row is a read from the disk.
    void rows(const int *tok, int n) {
        const int64_t *mult = (const int64_t *)d.p("ple.mult"), *sz = (const int64_t *)d.p("ple.sizes"), *of = (const int64_t *)d.p("ple.offs"); const int dw = H / (2 * HEADS); const size_t n0 = hist.size();
        hist.insert(hist.end(), tok, tok + n); std::atomic<int> at{0};
        const auto work = [&] { for (int c; (c = at.fetch_add(1)) < n;) {
            const size_t e = n0 + c; uint64_t sh[3]; bool cut = false;
            for (int s = 0; s < NGRAM; ++s) { cut = cut || (s > 0 && hist[e - s] == EOS); sh[s] = cut ? (uint64_t)EOS : (uint64_t)hist[e - s]; }
            uint64_t m = sh[0] * (uint64_t)mult[0];
            for (int k = 2; k <= NGRAM; ++k) {
                m ^= sh[k - 1] * (uint64_t)mult[k - 1];
                for (int h = (k - 2) * HEADS; h < (k - 1) * HEADS; ++h) { int64_t q = (int64_t)m % sz[h]; if (q < 0) q += sz[h]; ng.row((uint64_t)(q + of[h]), emb + (size_t)c * H + h * dw); }
            } } };
        if (n < 16) work(); else { std::vector<std::thread> th; for (int i = 0; i < 16; ++i) th.emplace_back(work); for (auto &x : th) x.join(); }
    }
    using Seen = std::function<void(int layer, int n)>;      // after a layer, with trace: hs and experts hold its n columns
    // The next n tokens in one launch; with logits, the token picked after the last of them.
    int launch(const int *tok, int n, bool logits, const Seen &seen = nullptr, const std::function<void(const Launch &, bool)> &timed = nullptr) {
        if (pos + n > ctx) die("the context is full"); const Launch *u = nullptr; for (auto &v : launches) if (v.B >= n) { u = &v; break; } if (!u) die("a launch wider than any recorded"); rows(tok, n);
        for (int c = 0; c < n; ++c) {
            ColIn &q = in[c]; const int p = pos + c, bp = p / RATIO * RATIO; q.pos = p; q.tok = tok[c]; q.done = (p + 1) / RATIO; q.n = n; q.base = pos; q.odd = odd; q.see = images.row(p) + 1;
            for (int i = 0; i < ROT / 2; ++i) { const float a = (float)images.rotary(p, i) * inv[i], b = (float)images.rotary(bp, i) * inv[i]; q.c[i] = cosf(a); q.s[i] = sinf(a); q.bc[i] = cosf(b); q.bs[i] = sinf(b); }
        }
        const int most = (pos + n) / RATIO; const bool sel = most > BB; uint32_t *x = (uint32_t *)ind.p;     // few blocks: the attention reads them all
        x[0] = sel ? (most + 63) / 64 : 0; x[1] = (n + u->NO - 1) / u->NO; x[2] = 1; x[4] = sel; x[5] = n; x[6] = 1;
        for (size_t i = 0; i < u->body.size(); ++i) { u->body[i]->go(); if (seen && i < (size_t)L) seen((int)i, n); }
        if (timed) timed(*u, false); if (logits) for (Rec *q : u->tail) q->go(); if (timed && logits) timed(*u, true);
        pos += n; odd ^= 1; return (int)*(const uint32_t *)pick.p;
    }
    // A point of the conversation to come back to. Keys, values and index blocks lie by position and need no copy: what comes after the
    // point is written again.
    Arena::At mark_at; int mark = -1, mark_odd = 0; Rec *save = nullptr, *load = nullptr;
    void set_mark() {
        if (!save) {
            size_t all = 0; for (auto &s : state) all += s.n; mark_at = mem.get(all); std::vector<std::pair<std::pair<VkBuffer, size_t>, std::pair<VkBuffer, size_t>>> to, from; std::vector<size_t> n; size_t o = mark_at.off;
            for (auto &s : state) { to.push_back({{s.b, s.off}, {mark_at.b, o}}); from.push_back({{mark_at.b, o}, {s.b, s.off}}); n.push_back(s.n); o += s.n; }
            save = new Rec(g, 1); save->copies(to, n); save->end(); load = new Rec(g, 1); load->copies(from, n); load->end();
        }
        save->go(); mark = pos; mark_odd = odd;
    }
    void to_mark() { load->go(); pos = mark; odd = mark_odd; hist.resize(NGRAM - 1 + pos); }
    // The state after the first tokens of t, as many of them as it can be made to hold without reading: all that was read if t goes on from
    // it, else what the mark holds, else none. At least one token is left to read.
    int resume(const std::vector<int> &t) {
        int same = 0; while (same < pos && same < (int)t.size() && hist[NGRAM - 1 + same] == t[same]) ++same;
        if (same < pos || same == (int)t.size()) { if (mark > 0 && mark <= same && mark < (int)t.size()) to_mark(); else { reset(); mark = -1; } }
        return pos;
    }
    // What differs from another conversation's end, given as its copy(): nothing if the two left the same state, bit for bit.
    std::vector<std::vector<char>> copy() const {
        std::vector<std::vector<char>> r; const auto add = [&](const Arena::At &a, size_t off, size_t n) { r.emplace_back((const char *)a.p + off, (const char *)a.p + off + n); };
        for (auto &k : kept) {
            if (k.a[2].p) { add(k.a[0], 0, k.a[0].n); for (int i = 1; i < 3; ++i) add(k.a[i], 0, (size_t)pos * KVH * HD * 4); add(k.a[3], 0, (size_t)(pos / RATIO) * ID * 4); }
            else if (k.a[1].p) { const size_t h = (size_t)3 * (2 * KH + VH) * LD * 4; add(k.a[0], odd * h, h); add(k.a[1], 0, k.a[1].n); }
            else add(k.a[0], 0, k.a[0].n);
        }
        add(l, 0, (size_t)V * 4); return r;
    }
    int step(int tok, const Seen &seen = nullptr) { return launch(&tok, 1, true, seen); }
    // A prompt, in launches of at most `widest`; gives the token after it.
    int read(const std::vector<int> &tok, int widest = 1 << 30) {
        widest = std::min(widest, launches.back().B); int next = 0; for (size_t i = 0; i < tok.size();) { const int n = (int)std::min<size_t>(widest, tok.size() - i); next = launch(&tok[i], n, i + n == tok.size()); i += n; } return next;
    }
};
