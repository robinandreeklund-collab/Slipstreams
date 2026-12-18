// Many threads against one in engine/tok.h and engine/chat_q4.h: the same ids, and what it saves.
//   tok_threads <tok.bin> check <texts> [files]     made-up texts and pieces of the files, whole and cut everywhere, 1 to 16 threads
//   tok_threads <tok.bin> bodies <files>            chat requests (JSON, or HTTP with its head), encoded by the chat protocol
//   tok_threads <tok.bin> time <files>              ms a prompt by length and threads, on text taken from the files
// With -DWAS="\"<dir>/chat_q4.h\"" an older copy of the two files is the reference (and is timed) in place of one thread.
#include "../engine/chat_q4.h"
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <random>
#ifdef WAS
namespace was {
#include WAS
}
#else
namespace was { using ::Tok; using ::ChatQ4; using ::SegIds; using ::JVal; using ::JParse; }
#endif
typedef std::chrono::steady_clock clk;
static double ms(clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); }
static std::string slurp(const std::string &p) { std::ifstream f(p, std::ios::binary); return std::string(std::istreambuf_iterator<char>(f), {}); }
static double mid(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
static std::mt19937_64 rnd(7);
static size_t upto(size_t n) { return (size_t)(rnd() % n); }

static std::string made(const std::vector<std::string> &files, int kind, size_t size) {
    static const std::vector<std::vector<std::string>> parts = {
        {"int ", "for (", "i = 0", "; ", "++i) {", "\n", "\r\n", "    ", "\t", "}", "}\n\n", "// comment", "a[i]", "->", "==", "\"str\\n\"", "0x1F", "foo_bar", "x2y", " ", "  ", "\n        ", "don't", "();\n"},
        {"och ", "att ", "\xc3\xa5", "\xc3\xa4r ", "\xc3\xb6", "Sm\xc3\xb6rg\xc3\xa5sbord", ", ", ". ", "\n", "\n\n", "Stockholm", " 1999", " kr", "\xc3\x85\xc3\x84\xc3\x96", "a\xcc\x8a", "e\xcc\x81", " - ", "\xe2\x80\x93", "\xe2\x80\x9d", "?", "!\n"},
        {"\xe6\x97\xa5", "\xe6\x9c\xac", "\xe8\xaa\x9e", "\xe3\x81\xae", "\xe3\x83\x86", "\xe3\x80\x82", "\xef\xbc\x8c", "\xe4\xb8\xad\xe6\x96\x87", "\xed\x95\x9c\xea\xb5\xad", "\xe1\x84\x80\xe1\x85\xa1\xe1\x86\xa8", "\xe3\x80\x80", "\n", "\n\xe3\x80\x80", "A", "1", "\xe0\xb8\xa0\xe0\xb8\xb2\xe0\xb8\xa9\xe0\xb8\xb2", "\xe0\xb9\x80\xe0\xb8\x9b\xe0\xb9\x87\xe0\xb8\x99", " "},
        {"\xf0\x9f\x98\x80", "\xf0\x9f\x91\x8d\xf0\x9f\x8f\xbd", "\xf0\x9f\x91\xa8\xe2\x80\x8d\xf0\x9f\x91\xa9", "\xe2\x9c\x88\xef\xb8\x8f", " ", "\n", "ok", "7", "\xcc\x81", "\xe2\x83\xa3", "!", "'s"},
        {" ", "  ", "\n", "\r", "\r\n", "\t", "\v", "\f", "\xc2\x85", "\xc2\xa0", "\xe2\x80\xa8", "\xe2\x80\x83", "\xe3\x80\x80", "\xe2\x80\x8b", "\x1c", "x", "1", ".", "\xcc\x81", "       ", "\n\n\n\n"},
        {"0", "1", "42", "3.14", "1e-5", "\xd9\xa1\xd9\xa2", "\xe2\x85\x93", "\xc2\xb2", "\xe2\x91\xa0", " ", "a", "\n", "-", "'", "\xcc\x81", "1234567890"},
        {"'", "'s", "'S", "'ll", "'l", "l", "L", "'re", "'r", "e", "E", "'ve", "'v", "'d", "'m", "'t", "\xc5\xbf", "'\xc5\xbf", " ", "\n", "\xcc\x81", "1", "''", "\xe2\x80\x99s", ".", "r", "v"},
        {"\xff", "\xc3", "\xe3", "\xe3\x81", "\xf0\x9f", "\xf0\x9f\x98", "\x80", "\xbf", "\xed\xa0\x80", "\xc0\x80", "\xf4\x90\x80\x80", "\xe4", "\xe4\xbd\xa0", "\xc3\xa5", "a", "1", " ", "\n", "\xef\xbf\xbd", ".", std::string(1, '\0'), "\x7f"},
        {"<|im_start|>", "<|im_end|>", "<|im_start", "|>", "<", "<<", "<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_call", ">", "<|endoftext|>", "user\n", "\n", " ", "a", "1", "<|", "'s", "\xe6\x97\xa5", "<|reserved_token_5|>"},
        {"a", "b", "c", "E", "\xc3\xa5", "n", "s", "t"}, {"="}, {" "}, {"\n"}, {"\xe4\xb8\x80", "\xe4\xba\xba", "\xe5\xa4\xa7"}, {"-", "=", ".", "*", "#", "/", "\xe2\x94\x80"}};
    std::string s; const int K = (int)parts.size();
    if (kind < K) { while (s.size() < size) s += parts[kind][upto(parts[kind].size())]; return s; }
    if (kind == K) { while (s.size() < size) { const std::vector<std::string> &p = parts[upto(K)]; for (size_t n = 1 + upto(12); n--;) s += p[upto(p.size())]; } return s; }    // all of them, in short runs
    if (kind == K + 1) { while (s.size() < size) s += (char)upto(256); return s; }                                                                                                  // any bytes
    if (kind == K + 2) { while (s.size() < size) { static const uint32_t lim[] = {0x80, 0x400, 0x3100, 0x10000, 0x20000, 0x110000}; uint32_t c = (uint32_t)upto(lim[upto(6)]); if (c >= 0xD800 && c < 0xE000) c = 'x'; Tok::utf8_put(c, s); } return s; }   // any characters
    if (files.empty()) return made(files, K, size);
    const std::string &f = files[upto(files.size())]; const size_t a = upto(f.size()); s = f.substr(a, size);                                                                        // a piece of a file, cut where it falls
    if (kind == K + 4) for (size_t n = 1 + s.size() / 50; n--;) s[upto(s.size())] = (char)upto(256);                                                                                // and with bytes changed
    return s;
}
static constexpr int KINDS = 20;

static int check(Tok &t, const was::Tok &w, const std::vector<std::string> &files, int count) {
    long long texts = 0, runs = 0, bad = 0, tokens = 0, bytes = 0; std::map<int, long long> cuts;
    const size_t grains[] = {1, 1, 2, 5, 17, 64, 300, 2000};
    for (int i = 0; i < count; ++i) {
        const int kind = i % KINDS; size_t size = (size_t)exp(log(1.0) + (log(6000.0)) * (double)upto(10001) / 10000); if (i % 97 == 0) size = 20000 + upto(200000);
        const std::string s = made(files, kind, size); ++texts; bytes += s.size();
        for (int special = 0; special < 2; ++special) {
#ifndef WAS
            t.team = 1;
#endif
            const std::vector<int> want = w.encode(s, special != 0); tokens += want.size();
            for (int k = 1; k <= 16; ++k) {
                if (size > 6000 && k % 5 != 1) continue;
                t.team = k; t.least = 0; t.grain = size > 6000 ? (k == 6 ? 1 : k == 11 ? 0 : 700) : grains[upto(8)];
                ++runs; if (t.encode(s, special != 0) != want) { if (++bad <= 10) fprintf(stderr, "DIFFERENT: kind %d, %zu bytes, %d threads, grain %zu, special %d\n", kind, s.size(), k, t.grain, special); }
            }
        }
        for (size_t p = 1; p < s.size() && size <= 6000; ++p) cuts[kind] += t.apart(s.data(), s.size(), p);
    }
    printf("check: %lld texts, %.1f MB, %lld tokens, %lld runs with 1 to 16 threads, %lld different; places to cut by kind:", texts, bytes / 1e6, tokens, runs, bad);
    for (auto &c : cuts) printf(" %lld", c.second); printf("\n");
    // Two callers at once, as the network's thread and the engine's: one has the crew, the other does its text alone.
    std::vector<std::string> s; std::vector<std::vector<int>> want; t.team = 1; for (int i = 0; i < 40; ++i) { s.push_back(made(files, i % KINDS, 3000 + upto(30000))); want.push_back(t.encode(s[i])); }
    t.team = 6; t.least = 0; t.grain = 200; std::atomic<int> off{0};
    const auto many = [&](int from) { for (int r = 0; r < 1500; ++r) { const int i = (r * 7 + from) % 40; if (t.encode(s[i]) != want[i]) ++off; } };
    std::thread a(many, 0), b(many, 3), c(many, 11); a.join(); b.join(); c.join();
    printf("check: 4500 runs by three callers at once, %d different\n", off.load());
    return bad || off ? 1 : 0;
}

template <class J, class P> static bool body(const std::string &raw, J &j) {
    const size_t h = raw.compare(0, 1, "{") ? raw.find("\r\n\r\n") : std::string::npos; const size_t at = h == std::string::npos ? 0 : h + 4;
    P p{raw.data() + at, raw.data() + raw.size()}; j = p.val(); return p.ok && j.get("messages") && j.get("messages")->t == J::Arr;
}
template <class C, class J> static bool chat(C &c, const J &j, std::string &eff) { return c.encode(*j.get("messages"), j.get("tools"), j.get("enable_thinking"), j.get("reasoning_effort"), j.get("preserve_thinking"), eff); }

static int bodies(Tok &t, was::Tok &w, int n, char **f) {
    long long seen = 0, bad = 0, runs = 0, tokens = 0; size_t most = 0; SegIds kept[3];
    for (int i = 0; i < n; ++i) {
        const std::string raw = slurp(f[i]); JVal j; was::JVal o; if (!body<JVal, JParse>(raw, j) || !body<was::JVal, was::JParse>(raw, o)) continue;
        ++seen; std::string eff, eff2;
#ifndef WAS
        t.team = 1;
#endif
        was::ChatQ4 r(w); const bool ok = chat(r, o, eff); tokens += r.ids.size(); most = std::max(most, r.ids.size());
        for (int k = 1; k <= 16; ++k) for (int keep = 0; keep < 2; ++keep) {
            t.team = k; t.least = k % 2 ? 0 : 4096; t.grain = k % 3 == 0 ? 1 + upto(40) : 0; if (keep && k > 3) continue;
            ChatQ4 c(t); if (keep) c.kept = &kept[k - 1];
            ++runs; if (chat(c, j, eff2) != ok || (ok && (c.ids != r.ids || eff != eff2))) { if (++bad <= 10) fprintf(stderr, "DIFFERENT: %s, %d threads, kept %d\n", f[i], k, keep); }
        }
    }
    printf("bodies: %lld chat requests, %lld tokens, the longest %zu, %lld runs with 1 to 16 threads, %lld different\n", seen, tokens, most, runs, bad);
    return bad ? 1 : 0;
}

static void timing(Tok &t, was::Tok &w, const std::vector<std::string> &files) {
    std::string all; for (const std::string &f : files) all += f; std::vector<int> teams = {1, 2, 4, 6, 8, 12}; t.least = 0;
    const auto text = [&](size_t n) { std::string s; size_t a = upto(all.size()); while (s.size() < n) { s += all.substr(a, n - s.size()); a = 0; } return s; };
    for (int cold = 0; cold < 2; ++cold) for (size_t want : {500, 1000, 2000, 4000, 8000, 32000, 128000}) {
        const int reps = 42; std::vector<std::vector<double>> v(teams.size() + 1); double tk = 0;
        for (int r = 0; r < reps; ++r) {
            const std::string s = text(want * 7 / 2);          // a new text every time, the same for all
            for (size_t q = 0; q <= teams.size(); ++q) {
                const size_t k = (q + r) % (teams.size() + 1); if (cold) { t.uid += 1000; w.uid += 1000; }
                std::this_thread::sleep_for(std::chrono::milliseconds(2)); const auto a = clk::now(); size_t n;      // a request comes alone: the crew is asleep
                if (k == teams.size()) { t.team = 1; n = w.encode(s, false).size(); } else { t.team = teams[k]; n = t.encode(s, false).size(); }
                v[k].push_back(ms(a)); tk += (double)n / (teams.size() + 1) / reps;
            }
        }
        printf("%s %7.0f tokens, ms: before %.4f ", cold ? "no piece known " : "pieces known   ", tk, mid(v.back())); for (size_t k = 0; k < teams.size(); ++k) printf(" | %d: %.4f", teams[k], mid(v[k])); printf("\n"); fflush(stdout);
    }
    // Short requests, which stay on one thread: before and now in turns, nothing between them, so that a microsecond shows.
    t.least = Tok().least; t.team = 0;
    for (size_t want : {15, 60, 250, 1000, 1900}) {
        std::vector<double> v[2];
        for (int r = 0; r < 3000; ++r) {
            std::string b = "{\"messages\": [{\"role\": \"user\", \"content\": \""; jesc(text(want * 7 / 2), b); b += "\"}]}"; JVal j; was::JVal o; body<JVal, JParse>(b, j); body<was::JVal, was::JParse>(b, o); std::string eff;
            for (int q = 0; q < 2; ++q) if ((q + r) % 2) { was::SegIds kp; was::ChatQ4 c(w); c.kept = &kp; const auto a = clk::now(); chat(c, o, eff); v[0].push_back(ms(a)); } else { SegIds kp; ChatQ4 c(t); c.kept = &kp; const auto a = clk::now(); chat(c, j, eff); v[1].push_back(ms(a)); }
        }
        printf("one message of %zu tokens, the whole encoding in us: before %.1f, now %.1f\n", want, mid(v[0]) * 1e3, mid(v[1]) * 1e3); fflush(stdout);
    }
    // A whole request by the chat protocol, as the server does it: body -> value -> ids; one user message, or 40 messages.
    for (int many = 0; many < 2; ++many) for (size_t want : {60, 1000, 8000, 32000, 128000}) {
        std::vector<double> json, was1, was2, now1, now2, copy; size_t n = 0, bytes = 0;
        for (int r = 0; r < (40); ++r) {
            std::string b = "{\"model\": \"slipstream\", \"messages\": ["; const int m = many ? 40 : 1;
            for (int i = 0; i < m; ++i) { if (i) b += ", "; b += i % 2 ? "{\"role\": \"assistant\", \"content\": \"" : "{\"role\": \"user\", \"content\": \""; jesc(text(want * 7 / 2 / m), b); b += "\"}"; } b += "]}";
            std::this_thread::sleep_for(std::chrono::milliseconds(2)); auto a = clk::now(); JVal j; body<JVal, JParse>(b, j); json.push_back(ms(a)); was::JVal o; body<was::JVal, was::JParse>(b, o); bytes = b.size();
            a = clk::now(); const std::string again = b.substr(0); copy.push_back(ms(a)); std::string eff;
            for (int q = 0; q < 2; ++q) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
                if ((q + r) % 2) { was::SegIds kp; was::ChatQ4 c(w); c.kept = &kp; a = clk::now(); chat(c, o, eff); was1.push_back(ms(a)); was2.push_back(c.tokms); }
                else { t.team = 0; SegIds kp; ChatQ4 c(t); c.kept = &kp; a = clk::now(); chat(c, j, eff); now1.push_back(ms(a)); now2.push_back(c.tokms); n = c.ids.size(); }
            }
        }
        printf("%2d messages, %6zu tokens, %7zu bytes: json %.4f  copy of the body %.4f  encode before %.4f (tokenizer %.4f)  now %.4f (tokenizer %.4f)\n", many ? 40 : 1, n, bytes, mid(json), mid(copy), mid(was1), mid(was2), mid(now1), mid(now2)); fflush(stdout);
    }
}

int main(int argc, char **argv) {
    if (argc < 4) { fprintf(stderr, "tok_threads <tok.bin> check <texts> [files] | bodies <files> | time <files>\n"); return 2; }
    Tok t; if (!t.load(argv[1])) { fprintf(stderr, "cannot load %s\n", argv[1]); return 2; }
#ifdef WAS
    was::Tok w; if (!w.load(argv[1])) return 2;
#else
    Tok &w = t;
#endif
    const std::string op = argv[2]; std::vector<std::string> files;
    if (op == "bodies") return bodies(t, w, argc - 3, argv + 3);
    for (int i = op == "check" ? 4 : 3; i < argc; ++i) { files.push_back(slurp(argv[i])); if (files.back().empty()) files.pop_back(); }
    if (op == "check") return check(t, w, files, atoi(argv[3]));
    if (files.empty()) return 2;
    timing(t, w, files); return 0;
}
