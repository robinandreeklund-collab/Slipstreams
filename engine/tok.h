// Slipstream tokenizer: the byte-level BPE of the Qwen family, from the tables in tok.bin (tools/make_tok.py).
// Text -> ids follows the reference pipeline step by step: added tokens are cut out of the raw text, the rest is
// NFC-normalized, split by the pre-tokenizer pattern
//   (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
// (hand-written below, alternative by alternative, with the backtracking the pattern implies), and every piece is
// merged pair by pair in rank order. Checked against the reference tokenizer by tools/check_tok.py.
// A table made from a tiktoken vocabulary (Qwen4) follows that library instead: no normalization, a piece that is a
// token by itself is taken whole, and otherwise the adjacent pair whose concatenation has the lowest id is merged,
// one occurrence at a time. Its chat protocol encodes message data with encode(text, false), so that text which
// looks like a control token stays text.
// A table made from a tekken.json (Mistral 5) merges the same way and splits by another pattern (piece_tekken); its
// control tokens are never matched in text, and the chat protocol puts their ids in by name (special_id).
#pragma once
#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>
#include <atomic>

// THREADS THAT HELP WITH ONE LONG TEXT, asleep between texts. The caller takes jobs like the others, so a thread that wakes late
// costs nothing: run() closes the door when the jobs are out and waits only for those that are inside.
struct Crew {
    std::mutex one, mx; std::condition_variable go, gone; const std::function<void(size_t)> *f = nullptr;
    size_t n = 0; int seats = 0, in = 0, made = 0; std::atomic<size_t> next{0};
    static Crew &all() { static Crew *c = new Crew; return *c; }                       // never taken down: its threads sleep until the process ends
    void work() { for (size_t i; (i = next.fetch_add(1)) < n;) (*f)(i); }
    void live() {
        std::unique_lock<std::mutex> l(mx);
        for (;;) { go.wait(l, [&] { return seats > 0; }); --seats; ++in; l.unlock(); work(); l.lock(); if (!--in) gone.notify_one(); }
    }
    void staff(int k) { std::lock_guard<std::mutex> l(mx); for (; made < k; ++made) std::thread([this] { live(); }).detach(); }
    // f(0) .. f(jobs - 1), each once, on the caller and up to `help` others. False, and nothing done, when another text has the crew.
    bool run(const std::function<void(size_t)> &g, size_t jobs, int help) {
        std::unique_lock<std::mutex> o(one, std::try_to_lock); if (!o.owns_lock()) return false;
        staff(help);
        { std::lock_guard<std::mutex> l(mx); f = &g; n = jobs; next = 0; seats = help; }
        for (int i = 0; i < help; ++i) go.notify_one();
        work();
        std::unique_lock<std::mutex> l(mx); seats = 0; gone.wait(l, [&] { return !in; }); return true;
    }
};

struct Tok {
    std::vector<uint32_t> offs; std::vector<unsigned char> blob, flags;
    uint32_t byte_id[256];
    struct Merge { uint32_t rank, id; };
    std::unordered_map<uint64_t, Merge> merge;               // (a << 32 | b) -> rank and merged id
    std::vector<uint32_t> added, eos;
    struct Range { uint32_t lo, hi, c; };
    std::vector<Range> ranges;                               // sorted; class bits: 1 letter, 2 mark, 4 number, 8 space
    std::unordered_map<uint32_t, uint32_t> ccc;
    struct Dec { uint32_t off, len; };
    std::unordered_map<uint32_t, Dec> dec; std::vector<uint32_t> seq;
    std::unordered_map<uint64_t, uint32_t> comp;
    // piece -> ids, a table a thread: a server encodes on two, the network's (a request's text) and the engine's (a reply it reads
    // ahead). With one table between them it broke now and then: a search that never ended, or a crash. uid: whose pieces they are.
    typedef std::unordered_map<std::string, std::vector<int>> Pieces; int uid = 0;
    Pieces &pieces() const { static thread_local Pieces m; static thread_local int of = 0; if (of != uid) { m.clear(); of = uid; } return m; }
    std::unordered_map<std::string, int> whole;              // tiktoken tables: token bytes -> id
    bool norm = true, tik = false, tek = false;

    bool load(const char *path) {
        static std::atomic<int> loads{0}; uid = ++loads;
        FILE *f = fopen(path, "rb"); if (!f) return false;
        fseek(f, 0, SEEK_END); const long n = ftell(f); fseek(f, 0, SEEK_SET); if (n < 12) { fclose(f); return false; }
        std::vector<unsigned char> d(n); if (fread(d.data(), 1, n, f) != (size_t)n) { fclose(f); return false; } fclose(f);
        if (memcmp(d.data(), "SLTK", 4)) return false;
        size_t p = 4; bool whole_file = true;                 // false when the file ends before what it says it holds
        const auto left = [&]() { return p < (size_t)n ? (size_t)n - p : (size_t)0; };
        auto u = [&]() { uint32_t v = 0; if (left() < 4) { whole_file = false; return v; } memcpy(&v, d.data() + p, 4); p += 4; return v; };
        auto count = [&](size_t bytes) { const uint32_t v = u(); if (v > left() / bytes) { whole_file = false; return 0u; } return v; };   // of entries of so many bytes
        auto pad = [&]() { p = (p + 3) & ~(size_t)3; };
        const uint32_t ver = u(); if (ver != 1 && ver != 2) return false;
        if (ver == 2) { const uint32_t fl = u(); norm = fl & 1; tik = fl & 2; tek = fl & 4; }
        const uint32_t n_ids = count(4);
        offs.resize(n_ids + 1); for (uint32_t &v : offs) v = u();
        if (!whole_file || !std::is_sorted(offs.begin(), offs.end()) || (size_t)offs[n_ids] + n_ids > left()) return false;
        blob.assign(d.begin() + p, d.begin() + p + offs[n_ids]); p += offs[n_ids]; pad(); if (left() < n_ids) return false;
        flags.assign(d.begin() + p, d.begin() + p + n_ids); p += n_ids; pad();
        for (uint32_t &v : byte_id) v = u();
        const uint32_t nm = count(12); merge.reserve(nm * 2);
        for (uint32_t r = 0; r < nm; ++r) { const uint64_t a = u(), b = u(); const uint32_t m = u(); merge.emplace(a << 32 | b, Merge{tik ? m : r, m}); }
        added.resize(count(4)); for (uint32_t &v : added) v = u();
        eos.resize(count(4)); for (uint32_t &v : eos) v = u();
        ranges.resize(count(12)); for (Range &r : ranges) { r.lo = u(); r.hi = u(); r.c = u(); }
        const uint32_t nc = count(8); for (uint32_t i = 0; i < nc; ++i) { const uint32_t cp = u(); ccc[cp] = u(); }
        const uint32_t nd = count(12); for (uint32_t i = 0; i < nd; ++i) { const uint32_t cp = u(); Dec e; e.off = u(); e.len = u(); dec[cp] = e; }
        seq.resize(count(4)); for (uint32_t &v : seq) v = u();
        const uint32_t nk = count(12); for (uint32_t i = 0; i < nk; ++i) { const uint64_t a = u(), b = u(); comp[a << 32 | b] = u(); }
        if (!whole_file || p != (size_t)n) return false;
        for (uint32_t v : added) if (v >= n_ids) return false;
        for (const auto &e : dec) if ((size_t)e.second.off + e.second.len > seq.size()) return false;
        // Longest added token first, so that a scan takes the longest match at a position.
        std::sort(added.begin(), added.end(), [&](uint32_t a, uint32_t b) { return offs[a + 1] - offs[a] > offs[b + 1] - offs[b]; });
        if (tik) {
            whole.reserve(n_ids * 2);
            for (uint32_t i = 0; i < n_ids; ++i) if (!flags[i] && offs[i + 1] > offs[i]) whole.emplace(std::string((const char *)blob.data() + offs[i], offs[i + 1] - offs[i]), (int)i);
        }
        return true;
    }
    int n_ids() const { return (int)offs.size() - 1; }
    bool is_eos(int id) const { return std::find(eos.begin(), eos.end(), (uint32_t)id) != eos.end(); }
    bool is_special(int id) const { return id >= 0 && id < n_ids() && (flags[id] & 2); }
    // The bytes of a token (empty for ids outside the table).
    void bytes(int id, std::string &out) const { if (id >= 0 && id < n_ids()) out.append((const char *)blob.data() + offs[id], offs[id + 1] - offs[id]); }

    int cls(uint32_t cp) const {
        size_t lo = 0, hi = ranges.size();
        while (lo < hi) { const size_t m = (lo + hi) / 2; if (ranges[m].hi < cp) lo = m + 1; else hi = m; }
        return lo < ranges.size() && ranges[lo].lo <= cp ? (int)ranges[lo].c : 0;
    }

    static size_t utf8_one(const char *s, size_t n, size_t i, uint32_t &cp) {           // the character at i and its length; an invalid byte is U+FFFD
        const unsigned char c = s[i];
        const int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
        cp = len == 1 ? c : len == 2 ? c & 31 : len == 3 ? c & 15 : c & 7;
        bool ok = len != 0 && i + len <= n;
        for (int k = 1; ok && k < len; ++k) { ok = ((unsigned char)s[i + k] >> 6) == 2; cp = cp << 6 | ((unsigned char)s[i + k] & 63); }
        if (ok && (len == 2 ? cp < 0x80 : len == 3 ? cp < 0x800 || (cp >= 0xD800 && cp < 0xE000) : len == 4 ? cp < 0x10000 || cp > 0x10FFFF : false)) ok = false;
        if (!ok) { cp = 0xFFFD; return 1; }
        return (size_t)len;
    }
    static void utf8_decode(const char *s, size_t n, std::vector<uint32_t> &out) { for (size_t i = 0; i < n;) { uint32_t cp; i += utf8_one(s, n, i, cp); out.push_back(cp); } }
    static void utf8_put(uint32_t cp, std::string &o) {
        if (cp < 0x80) o += (char)cp;
        else if (cp < 0x800) { o += (char)(0xC0 | cp >> 6); o += (char)(0x80 | (cp & 63)); }
        else if (cp < 0x10000) { o += (char)(0xE0 | cp >> 12); o += (char)(0x80 | (cp >> 6 & 63)); o += (char)(0x80 | (cp & 63)); }
        else { o += (char)(0xF0 | cp >> 18); o += (char)(0x80 | (cp >> 12 & 63)); o += (char)(0x80 | (cp >> 6 & 63)); o += (char)(0x80 | (cp & 63)); }
    }

    // NFC: canonical decomposition, canonical ordering, canonical composition (the reference algorithm of UAX #15).
    uint32_t cc(uint32_t cp) const { const auto it = ccc.find(cp); return it == ccc.end() ? 0 : it->second; }
    uint32_t pair(uint32_t a, uint32_t b) const {
        if (a >= 0x1100 && a < 0x1113 && b >= 0x1161 && b < 0x1176) return 0xAC00 + ((a - 0x1100) * 21 + (b - 0x1161)) * 28;
        if (a >= 0xAC00 && a < 0xD7A4 && (a - 0xAC00) % 28 == 0 && b > 0x11A7 && b < 0x11C3) return a + (b - 0x11A7);
        const auto it = comp.find((uint64_t)a << 32 | b);
        return it == comp.end() ? 0 : it->second;
    }
    void nfc(std::vector<uint32_t> &t) const {
        bool need = false;
        for (uint32_t c : t) if (c >= 0x300) { need = true; break; }  // below U+0300 nothing decomposes or combines
        if (!need) return;
        std::vector<uint32_t> d; d.reserve(t.size() + 8);
        for (uint32_t c : t) {
            if (c >= 0xAC00 && c < 0xD7A4) {
                const uint32_t s = c - 0xAC00;
                d.push_back(0x1100 + s / 588); d.push_back(0x1161 + s % 588 / 28); if (s % 28) d.push_back(0x11A7 + s % 28);
                continue;
            }
            const auto it = dec.find(c);
            if (it == dec.end()) d.push_back(c); else d.insert(d.end(), seq.begin() + it->second.off, seq.begin() + it->second.off + it->second.len);
        }
        for (size_t i = 0; i < d.size();) {                           // stable order by combining class inside a run of marks
            if (!cc(d[i])) { ++i; continue; }
            size_t j = i; while (j < d.size() && cc(d[j])) ++j;
            std::stable_sort(d.begin() + i, d.begin() + j, [&](uint32_t a, uint32_t b) { return cc(a) < cc(b); });
            i = j;
        }
        if (d.empty()) { t.clear(); return; }
        size_t sp = 0, cp = 1; uint32_t sc = d[0]; int last = (int)cc(sc); if (last) last = 256;
        for (size_t i = 1; i < d.size(); ++i) {
            const uint32_t ch = d[i]; const int k = (int)cc(ch); const uint32_t m = pair(sc, ch);
            if (m && (last < k || last == 0)) { d[sp] = m; sc = m; }
            else { if (k == 0) { sp = cp; sc = ch; } last = k; d[cp++] = ch; }
        }
        d.resize(cp); t.swap(d);
    }

    // The id of a control token by its name, -1 if there is none.
    int special_id(const char *name) const {
        const size_t len = strlen(name);
        for (int i = 0; i < n_ids(); ++i) if ((flags[i] & 2) && offs[i + 1] - offs[i] == len && !memcmp(blob.data() + offs[i], name, len)) return i;
        return -1;
    }

    // The Tekken pattern, alternative by alternative:
    //   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+ | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
    //   | \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N})) | \p{N}{1,2} |  ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
    // U: upper, title, modifier and other letters and marks. W: lower, modifier and other letters and marks. Modifier and other
    // letters and marks are in both, which is where the first alternative has to give characters back.
    size_t piece_tekken(const std::vector<uint32_t> &t, size_t i) const {
        const size_t n = t.size();
        auto L = [&](size_t k) { return (cls(t[k]) & 1) != 0; };
        auto N = [&](size_t k) { return (cls(t[k]) & 4) != 0; };
        auto S = [&](size_t k) { return (cls(t[k]) & 8) != 0; };
        auto RN = [&](size_t k) { return t[k] == '\r' || t[k] == '\n'; };
        auto U = [&](size_t k) { const int c = cls(t[k]); return (c & 2) || ((c & 1) && !(c & 32)); };
        auto W = [&](size_t k) { const int c = cls(t[k]); return (c & 2) || ((c & 1) && !(c & 16)); };
        auto LOW = [&](size_t k) { return (cls(t[k]) & 32) != 0; };
        auto X = [&](size_t k) { return (cls(t[k]) & 13) == 0; };      // neither white space, letter nor number: marks are in
        // U*W+ from s: U* takes all it can; if a lower-case letter follows, W+ runs on from there. Otherwise U* gives back until
        // its last character is one of W, and W+ is that one alone (what follows it was U only, or the end of the run).
        const auto first = [&](size_t s) -> size_t {
            size_t a = s; while (a < n && U(a)) ++a;
            if (a < n && LOW(a)) { size_t e = a; while (e < n && W(e)) ++e; return e; }
            for (size_t k = a; k-- > s;) if (W(k)) return k + 1;
            return 0;
        };
        const auto second = [&](size_t s) -> size_t {                   // U+W*
            size_t a = s; while (a < n && U(a)) ++a;
            if (a == s) return 0;
            while (a < n && W(a)) ++a; return a;
        };
        const bool pre = !RN(i) && !L(i) && !N(i) && i + 1 < n;
        size_t e;
        if (pre && (e = first(i + 1))) return e;
        if ((e = first(i))) return e;
        if (pre && (e = second(i + 1))) return e;
        if ((e = second(i))) return e;
        if (N(i)) {                                                   // digits in threes, counted from the end of the run
            size_t r = i; while (r < n && N(r)) ++r;
            const size_t len = r - i; return i + (len % 3 ? len % 3 : 3);
        }
        {
            size_t j = t[i] == ' ' && i + 1 < n && X(i + 1) ? i + 1 : i;
            if (X(j)) { while (j < n && X(j)) ++j; while (j < n && (RN(j) || t[j] == '/')) ++j; return j; }
        }
        size_t w = i; while (w < n && S(w)) ++w;
        if (w == i) return i + 1;
        for (size_t p = w; p-- > i;) if (RN(p)) return p + 1;
        if (w == n) return w;
        if (w - i >= 2) return w - 1;
        return w;
    }

    // End of the pre-tokenizer piece that starts at i.
    size_t piece(const std::vector<uint32_t> &t, size_t i) const {
        if (tek) return piece_tekken(t, i);
        const size_t n = t.size();
        auto L = [&](size_t k) { return (cls(t[k]) & 1) != 0; };
        auto LM = [&](size_t k) { return (cls(t[k]) & 3) != 0; };
        auto N = [&](size_t k) { return (cls(t[k]) & 4) != 0; };
        auto S = [&](size_t k) { return (cls(t[k]) & 8) != 0; };
        auto RN = [&](size_t k) { return t[k] == '\r' || t[k] == '\n'; };
        auto X = [&](size_t k) { return cls(t[k]) == 0; };
        auto low = [&](size_t k) { const uint32_t c = t[k]; return c == 0x17F ? (uint32_t)'s' : c >= 'A' && c <= 'Z' ? c + 32 : c; };
        if (t[i] == '\'' && i + 1 < n) {                              // (?i:'s|'t|'re|'ve|'m|'ll|'d)
            const uint32_t a = low(i + 1), b = i + 2 < n ? low(i + 2) : 0;
            if (a == 's' || a == 't') return i + 2;
            if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e')) return i + 3;
            if (a == 'm') return i + 2;
            if (a == 'l' && b == 'l') return i + 3;
            if (a == 'd') return i + 2;
        }
        if (!RN(i) && !L(i) && !N(i) && i + 1 < n && LM(i + 1)) {     // [^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+ with the prefix
            size_t j = i + 2; while (j < n && LM(j)) ++j; return j;
        }
        if (LM(i)) { size_t j = i + 1; while (j < n && LM(j)) ++j; return j; }
        if (N(i)) return i + 1;                                       // \p{N}
        {                                                             //  ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
            size_t j = t[i] == ' ' && i + 1 < n && X(i + 1) ? i + 1 : i;
            if (X(j)) { while (j < n && X(j)) ++j; while (j < n && RN(j)) ++j; return j; }
        }
        size_t e = i; while (e < n && S(e)) ++e;                      // the white space run
        if (e == i) return i + 1;                                     // cannot happen: every class is covered above
        for (size_t p = e; p-- > i;) if (RN(p)) return p + 1;         // \s*[\r\n]+
        if (e == n) return e;                                         // \s+(?!\S)
        if (e - i >= 2) return e - 1;
        return e;                                                     // \s+
    }

    // A LONG PIECE. bpe() below looks through the whole piece for every merge, which is the fastest way for a word and takes
    // seconds for text that never splits: Thai, Chinese without punctuation, DNA, a line of one character. Here the pairs
    // wait in a heap, lowest rank first and leftmost among equals, and the symbols are a linked list: the same merges in the
    // same order, in n log n. Plain C++, as all of this file: nothing that one maker's processor has and another's lacks.
    static constexpr size_t HEAP_OVER = 128;
    void bpe_long(const std::string &w, std::vector<int> &out) const {
        struct Pair { uint32_t rank, at, a, b, id; };
        const auto later = [](const Pair &x, const Pair &y) { return x.rank != y.rank ? x.rank > y.rank : x.at > y.at; };
        const uint32_t n = (uint32_t)w.size(), GONE = 0xffffffffu;
        std::vector<uint32_t> id(n), next(n), prev(n); std::vector<Pair> heap; heap.reserve(n);
        for (uint32_t i = 0; i < n; ++i) { id[i] = byte_id[(unsigned char)w[i]]; next[i] = i + 1; prev[i] = i ? i - 1 : n; }
        const auto look = [&](uint32_t p) {                           // the pair that starts at p, if it can be merged
            if (p >= n || next[p] >= n) return false;
            const auto it = merge.find((uint64_t)id[p] << 32 | id[next[p]]);
            if (it != merge.end()) heap.push_back(Pair{it->second.rank, p, id[p], id[next[p]], it->second.id});
            return it != merge.end();
        };
        for (uint32_t i = 0; i < n; ++i) look(i);
        std::make_heap(heap.begin(), heap.end(), later);
        while (!heap.empty()) {
            std::pop_heap(heap.begin(), heap.end(), later); const Pair m = heap.back(); heap.pop_back();
            if (id[m.at] != m.a || next[m.at] >= n || id[next[m.at]] != m.b) continue;    // one of the two has been merged since
            const uint32_t gone = next[m.at]; id[m.at] = m.id; id[gone] = GONE; next[m.at] = next[gone];
            if (next[gone] < n) prev[next[gone]] = m.at;
            if (look(m.at)) std::push_heap(heap.begin(), heap.end(), later);
            if (look(prev[m.at])) std::push_heap(heap.begin(), heap.end(), later);
        }
        for (uint32_t p = 0; p < n; p = next[p]) out.push_back((int)id[p]);
    }

    void bpe(const std::string &w, std::vector<int> &out) const {
        Pieces &cache = pieces(); const auto hit = cache.find(w);
        if (hit != cache.end()) { out.insert(out.end(), hit->second.begin(), hit->second.end()); return; }
        if (tik) { const auto wh = whole.find(w); if (wh != whole.end()) { out.push_back(wh->second); return; } }
        if (w.size() > HEAP_OVER) { bpe_long(w, out); return; }
        std::vector<int> ids(w.size());
        for (size_t i = 0; i < w.size(); ++i) ids[i] = (int)byte_id[(unsigned char)w[i]];
        while (ids.size() > 1) {
            uint32_t best = 0xffffffffu, id = 0; int a = 0, b = 0; size_t at = 0;
            for (size_t i = 0; i + 1 < ids.size(); ++i) {
                const auto it = merge.find((uint64_t)(uint32_t)ids[i] << 32 | (uint32_t)ids[i + 1]);
                if (it != merge.end() && it->second.rank < best) { best = it->second.rank; id = it->second.id; a = ids[i]; b = ids[i + 1]; at = i; }
            }
            if (best == 0xffffffffu) break;
            if (tik) { ids[at] = (int)id; ids.erase(ids.begin() + at + 1); continue; }
            size_t o = 0;
            for (size_t i = 0; i < ids.size(); ++i) {
                if (i + 1 < ids.size() && ids[i] == a && ids[i + 1] == b) { ids[o++] = (int)id; ++i; } else ids[o++] = ids[i];
            }
            ids.resize(o);
        }
        if (cache.size() < 200000 && w.size() <= 64) cache.emplace(w, ids);
        out.insert(out.end(), ids.begin(), ids.end());
    }

    void encode_plain(const char *s, size_t n, std::vector<int> &out) const {
        if (!n) return;
        std::vector<uint32_t> t; utf8_decode(s, n, t); if (norm) nfc(t);
        std::string w;
        for (size_t i = 0; i < t.size();) {
            const size_t e = piece(t, i);
            w.clear(); for (size_t k = i; k < e; ++k) utf8_put(t[k], w);
            bpe(w, out); i = e;
        }
    }
    // WHERE A TEXT MAY BE CUT IN TWO and each half encoded on its own, for the same ids. Let a be the character before the cut and b the
    // one after. No piece looks back, so it is enough that every piece that starts before the cut ends before it or at it, and that it
    // ends at the same place when the text stops there. By the alternatives of piece(), in order, for
    //   1. a a number (b anything)        2. a a letter or a mark, b neither        3. a a line break, b not white space:
    //   's 't 're ...    reads a letter as its 2nd and 3rd character: a is none in 1 and 3, and b is none in 2 (nor does it start at a).
    //   x?[letters]+     goes over the cut only if a (as its x or one of its letters) is followed by a letter: a number is neither, a line
    //                    break is no x, and in 2 b is no letter. It asks nothing else of b.
    //   number           one character.
    //    ?[other]+[\r\n]*   a number or a letter ends it before a. A line break can be its last character, and b, not being one, ends it there
    //                    as the end of the text does. (The space before: a is no space.)
    //   white space      a number or a letter ends the run before a. In 3 the run ends at the cut with or without b, and its last line break is a.
    // Bytes: a is taken only if the bytes before the cut are one valid character, whose first byte always starts a character; b is read from
    // the cut on. A broken character before the cut is broken with or without b: were b's first byte to continue it, a would not be whole.
    // With NFC both must be ASCII: those never change, never combine with what stands before them, and keep every mark behind them.
    bool apart(const char *s, size_t n, size_t p) const {
        uint32_t a = (unsigned char)s[p - 1], b = (unsigned char)s[p];
        if ((a | b) & 0x80) {
            if (norm) return false;
            if (a & 0x80) { size_t q = p - 1; while (q && p - q < 4 && ((unsigned char)s[q] >> 6) == 2) --q; if (utf8_one(s, p, q, a) != p - q) return false; }
            utf8_one(s, n, p, b);
        }
        if (tek) {
            // The Tekken pattern: digits are counted from the end of their run, so a cut after a number needs the run to end there;
            // a mark can stand inside a run of signs, so only a letter closes a word; and a '/' after a line break can belong to the
            // run of signs before it.
            if (a == '\r' || a == '\n') return !(cls(b) & 8) && b != '/';
            const int c = cls(a), d = cls(b); return ((c & 4) && !(d & 4)) || ((c & 1) && !(d & 3));
        }
        if (a == '\r' || a == '\n') return !(cls(b) & 8);
        const int c = cls(a); return (c & 4) || ((c & 3) && !(cls(b) & 3));
    }

    // MANY THREADS FOR A LONG TEXT (ENGINE_TOKTHREADS, the caller among them; 1: never). Texts that are shorter together than `least`
    // bytes stay on the caller: waking the others costs more than they save.
    int team = 0; size_t least = 4096, grain = 0;            // team 0: the setting; grain: bytes a job, 0: by the length
    int threads() const {
        static const int d = getenv("ENGINE_TOKTHREADS") ? std::max(1, std::min(64, atoi(getenv("ENGINE_TOKTHREADS")))) : std::max(1, std::min(8, (int)std::thread::hardware_concurrency() / 2));
        return team ? team : d;
    }
    struct Text { const char *s; size_t n; bool special; std::vector<int> ids; };
    bool encode_all(std::vector<Text> &texts) const {        // every text's ids, each text on its own; false, and nothing done, when one thread should do it
        size_t total = 0; for (const Text &x : texts) total += x.n;
        const int k = threads(); if (k < 2 || total < least) return false;
        struct Part { const char *s; size_t n; int id; }; struct Work { size_t from, to; std::vector<int> ids; };   // a part: plain text, or an added token
        const size_t g = grain ? grain : std::max<size_t>(2048, std::min<size_t>(16384, total / (k * 4)));
        std::vector<Part> parts; std::vector<Work> jobs; std::vector<size_t> first;
        for (const Text &x : texts) {
            first.push_back(jobs.size()); size_t from = parts.size(), have = 0;
            const auto close = [&] { if (parts.size() > from) jobs.push_back(Work{from, parts.size(), {}}); from = parts.size(); have = 0; };
            const auto plain = [&](const char *s, size_t n) {
                while (n) {
                    size_t p = std::min(n, g - have); while (p < n && !apart(s, n, p)) ++p;
                    parts.push_back(Part{s, p, -1}); s += p; n -= p; have += p; if (have >= g) close();
                }
            };
            if (x.special) walk(x.s, x.n, plain, [&](int id) { parts.push_back(Part{nullptr, 0, id}); }); else plain(x.s, x.n);
            close();
        }
        first.push_back(jobs.size()); if (jobs.size() < 2) return false;
        const std::function<void(size_t)> one = [&](size_t i) {
            std::vector<int> v; size_t n = 0; for (size_t q = jobs[i].from; q < jobs[i].to; ++q) n += parts[q].n; v.reserve(n / 3 + 16);
            for (size_t q = jobs[i].from; q < jobs[i].to; ++q) if (parts[q].id >= 0) v.push_back(parts[q].id); else encode_plain(parts[q].s, parts[q].n, v);
            jobs[i].ids.swap(v);
        };
        if (!Crew::all().run(one, jobs.size(), (int)std::min<size_t>(k, jobs.size()) - 1)) return false;
        for (size_t t = 0; t < texts.size(); ++t) {
            size_t n = 0; for (size_t i = first[t]; i < first[t + 1]; ++i) n += jobs[i].ids.size();
            texts[t].ids.clear(); texts[t].ids.reserve(n); for (size_t i = first[t]; i < first[t + 1]; ++i) texts[t].ids.insert(texts[t].ids.end(), jobs[i].ids.begin(), jobs[i].ids.end());
        }
        return true;
    }

    // Text -> ids, with the added tokens (<|im_start|> and so on) matched in the raw text unless special is false.
    std::vector<int> encode(const std::string &text, bool special = true) const {
        if (text.size() >= least && threads() > 1) { std::vector<Text> one(1); one[0].s = text.data(); one[0].n = text.size(); one[0].special = special; if (encode_all(one)) return std::move(one[0].ids); }
        std::vector<int> out;
        if (!special) { encode_plain(text.data(), text.size(), out); return out; }
        walk(text.data(), text.size(), [&](const char *s, size_t n) { encode_plain(s, n, out); }, [&](int id) { out.push_back(id); });
        return out;
    }
    // The raw text in order: plain(bytes, count) for what stands between the added tokens, token(id) for each of them.
    template <class P, class T> void walk(const char *s, size_t n, const P &plain, const T &token) const {
        size_t from = 0;
        for (size_t i = 0; i < n;) {
            int found = -1; size_t len = 0;
            if (s[i] == '<') for (uint32_t a : added) {
                len = offs[a + 1] - offs[a];
                if (len && i + len <= n && !memcmp(s + i, blob.data() + offs[a], len)) { found = (int)a; break; }
            }
            if (found < 0) { ++i; continue; }
            plain(s + from, i - from); token(found);
            i += len; from = i;
        }
        plain(s + from, n - from);
    }
    std::string decode(const std::vector<int> &ids, bool skip_special = true) const {
        std::string o; for (int id : ids) if (!(skip_special && is_special(id))) bytes(id, o); return o;
    }
};

// Streaming text out of token bytes: emits only whole UTF-8 characters, keeps an unfinished tail for the next token.
struct Utf8Stream {
    std::string held;
    // Appends the complete characters of held + add to out; invalid bytes become U+FFFD.
    void push(const std::string &add, std::string &out, bool flush = false) {
        held += add;
        size_t i = 0; const size_t n = held.size();
        while (i < n) {
            const unsigned char c = held[i];
            const int len = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 0;
            if (!len) { out += "\xEF\xBF\xBD"; ++i; continue; }
            if (i + len > n) {                                         // unfinished: wait unless the tail is already wrong
                bool ok = true; for (size_t k = i + 1; k < n; ++k) ok = ok && ((unsigned char)held[k] >> 6) == 2;
                if (ok && !flush) break;
                out += "\xEF\xBF\xBD"; ++i; continue;
            }
            bool ok = true; for (int k = 1; k < len; ++k) ok = ok && ((unsigned char)held[i + k] >> 6) == 2;
            if (!ok) { out += "\xEF\xBF\xBD"; ++i; continue; }
            out.append(held, i, len); i += len;
        }
        held.erase(0, i);
    }
};
