// The part of the tokenizer suite that needs no reference: tok_suite <tok.bin>. Run by tools/tok_suite.py.
//   order   the heap of Tok::bpe_long against the plain rule (look through the piece, merge the lowest rank, leftmost first)
//   time    pieces that never split, up to 1 MB: how long, and that ten times the text does not take a hundred times as long
//   threads four texts at a time against each on its own
//   sum     a checksum over every id, the same from every build of this file
// Exit code 0: all passed.
#include "../engine/tok.h"
#include <chrono>
#include <random>
#include <thread>
static double ms_since(std::chrono::steady_clock::time_point a) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - a).count(); }
static uint64_t sum = 1469598103934665603ull;
static void add(const std::vector<int> &v) { for (int x : v) sum = (sum ^ (uint32_t)x) * 1099511628211ull; sum = (sum ^ v.size()) * 1099511628211ull; }

static std::vector<int> plain_rule(const Tok &t, const std::string &w) {
    std::vector<int> ids; for (unsigned char c : w) ids.push_back((int)t.byte_id[c]);
    for (;;) {
        uint32_t best = 0xffffffffu, id = 0; size_t at = 0;
        for (size_t i = 0; i + 1 < ids.size(); ++i) { const auto it = t.merge.find((uint64_t)(uint32_t)ids[i] << 32 | (uint32_t)ids[i + 1]); if (it != t.merge.end() && it->second.rank < best) { best = it->second.rank; id = it->second.id; at = i; } }
        if (best == 0xffffffffu) return ids;
        ids[at] = (int)id; ids.erase(ids.begin() + at + 1);
    }
}

struct Kind { const char *name; std::vector<std::string> parts; };
static std::string make(const Kind &k, size_t bytes, std::mt19937 &r) { std::string s; while (s.size() < bytes) s += k.parts[r() % k.parts.size()]; return s; }

int main(int argc, char **argv) {
    Tok t; if (argc < 2 || !t.load(argv[1])) { fprintf(stderr, "cannot load the table\n"); return 2; }
    std::vector<Kind> kinds = {
        {"letters", {}}, {"DNA", {"A", "C", "G", "T"}}, {"one sign", {"="}}, {"spaces", {" "}}, {"line ends", {"\n"}}, {"punctuation", {"-", "=", ".", "*", "#", "/", "|"}},
        {"Thai", {"\xe0\xb8\xa0\xe0\xb8\xb2\xe0\xb8\xa9\xe0\xb8\xb2", "\xe0\xb9\x80\xe0\xb8\x9b\xe0\xb9\x87\xe0\xb8\x99", "\xe0\xb8\xa3\xe0\xb8\xb0", "\xe0\xb8\x97\xe0\xb8\xb5\xe0\xb9\x88"}}, {"Chinese", {}}, {"emoji", {"\xf0\x9f\x98\x80", "\xf0\x9f\x91\x8d", "\xf0\x9f\x8f\xbd"}}};
    for (char c = 'a'; c <= 'z'; ++c) kinds[0].parts.push_back(std::string(1, c));
    for (uint32_t cp = 0x4e00; cp < 0x5a00; ++cp) { std::string s; Tok::utf8_put(cp, s); kinds[7].parts.push_back(s); }
    int failed = 0; std::mt19937 r(7);

    size_t n = 0, bad = 0;
    for (const Kind &k : kinds) for (int i = 0; i < 160; ++i) {
        const size_t len = i < 40 ? 1 + r() % 40 : i < 120 ? 100 + r() % 60 : 200 + r() % 1400;      // short, around the change of method, long
        const std::string w = make(k, len, r); const std::vector<int> want = plain_rule(t, w); std::vector<int> got; t.bpe_long(w, got);
        ++n; if (got != want) { if (!bad++) printf("  order: first difference in %s, %zu bytes\n", k.name, w.size()); }
        std::vector<int> whole; t.bpe(w, whole); add(whole);                                      // bpe() as the server calls it
        if (!t.tik || t.whole.find(w) == t.whole.end()) if (whole != want) { if (!bad++) printf("  order: first difference in bpe(), %s, %zu bytes\n", k.name, w.size()); }
    }
    printf("  order  %zu pieces against the plain rule: %zu differ\n", n, bad); failed += bad != 0;

    double worst = 0, growth = 0; const char *wk = "", *gk = "";
    for (const Kind &k : kinds) {
        double took[2];
        for (int j = 0; j < 2; ++j) {
            const std::string s = make(k, j ? 1000000 : 100000, r); double best = 1e30; std::vector<int> ids;
            for (int rep = 0; rep < 3 && (!rep || best < 1000); ++rep) { const auto a = std::chrono::steady_clock::now(); ids = t.encode(s, false); best = std::min(best, ms_since(a)); }
            if (best > 5000) { printf("  time   %s: 100 kB took %.0f ms: FAILED\n", k.name, best); return 1; }      // quadratic: a megabyte would take an hour
            took[j] = best; add(ids); if (t.decode(ids, false) != s && !t.norm) { printf("  time: %s does not decode to itself\n", k.name); ++failed; }
        }
        printf("  time   %-12s 100 kB %7.1f ms   1 MB %8.1f ms\n", k.name, took[0], took[1]);
        if (took[0] > worst) { worst = took[0]; wk = k.name; } if (took[1] / took[0] > growth) { growth = took[1] / took[0]; gk = k.name; }
    }
    // Wide limits, for slow machines: the old way took 24,000 ms for 100 kB and grew a hundredfold.
    const bool ok = worst < 500 && growth < 40; printf("  time   slowest 100 kB %.1f ms (%s), ten times the text at most %.1f times the time (%s): %s\n", worst, wk, growth, gk, ok ? "passed" : "FAILED"); failed += !ok;
    // As a server does it: a request's text on one thread while a reply is read ahead on another. Every round starts with empty tables.
    size_t wrong = 0;
    for (int round = 0; round < 30; ++round) {
        Tok u; if (!u.load(argv[1])) return 2;
        std::vector<std::string> texts; std::vector<std::vector<int>> want;
        for (int i = 0; i < 4; ++i) { std::string s; while (s.size() < 60000) { for (int k = 1 + r() % 9; k--;) s += (char)('a' + r() % 26); s += " "; } texts.push_back(s); want.push_back(t.encode(s, false)); }
        std::vector<std::vector<int>> got(4); std::vector<std::thread> th; for (int i = 0; i < 4; ++i) th.emplace_back([&, i] { got[i] = u.encode(texts[i], false); });
        for (std::thread &x : th) x.join(); for (int i = 0; i < 4; ++i) wrong += got[i] != want[i];
    }
    printf("  threads 120 texts, four at once, against one at a time: %zu differ\n", wrong); failed += wrong != 0;
    printf("  sum    %016llx\n", (unsigned long long)sum);
    return failed != 0;
}
