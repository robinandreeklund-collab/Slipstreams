// Load generator for OpenAI-compatible /v1/completions servers: N concurrent streaming requests, one thread and one
// kept-alive connection per request, so that the client is never what limits the measurement (a Python client
// parsing every event stops at roughly 17,000 events per second on this machine).
//
//   loadgen <host> <port> <model> <concurrency list, e.g. 1,8,32,64> <max tokens> <runs> <out dir> <tag> [extra JSON fields]
//
// Same protocol as bench/bench_client.py: a different short prompt per request, greedy, exactly <max tokens> new
// tokens (the extra fields default to "ignore_eos":true), streaming with usage. Per level: one untimed warm-up
// batch, then <runs> timed batches; the median run is reported and everything is written to <out dir>/<tag>_c<N>.json.
//   tokens per second = sum of completion tokens / wall time of the batch (first request sent -> last stream closed)
//   time to first token = request sent -> first event with non-empty text, per request
// Builds with cl (Windows) and g++ (Linux): cl /O2 /EHsc /std:c++17 loadgen.cpp   |   g++ -O2 -std=c++17 -pthread loadgen.cpp
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#pragma comment(lib, "ws2_32.lib")
typedef SOCKET sock_t;
#define CLOSESOCK closesocket
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>
typedef int sock_t;
#define INVALID_SOCKET (-1)
#define CLOSESOCK close
#endif
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using clk = std::chrono::steady_clock;
static double secs(clk::time_point a, clk::time_point b) { return std::chrono::duration<double>(b - a).count(); }

static const char *SUBJECTS[32] = {"France", "Germany", "Japan", "Brazil", "Canada", "Egypt", "India", "Italy", "Spain", "Sweden", "Norway", "Finland",
    "Poland", "Greece", "Turkey", "Mexico", "Peru", "Chile", "Argentina", "Kenya", "Nigeria", "Morocco", "Thailand", "Vietnam", "Australia", "Portugal",
    "Ireland", "Austria", "Hungary", "Denmark", "Iceland", "Cuba"};
static std::string prompt_of(int i) {
    i %= 64;
    return std::string(i < 32 ? "The capital of " : "The most famous dish from ") + SUBJECTS[i % 32] + " is";
}

struct Result { double ttft = -1, latency = 0; long tokens = -1, chunks = 0; bool ok = false; std::string head, err; };

struct Client {
    std::string host; int port; sock_t s = INVALID_SOCKET; std::string buf;
    bool connect_() {
        if (s != INVALID_SOCKET) return true;
        s = socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a = {}; a.sin_family = AF_INET; a.sin_port = htons((unsigned short)port); inet_pton(AF_INET, host.c_str(), &a.sin_addr);
        if (connect(s, (sockaddr *)&a, sizeof a)) { CLOSESOCK(s); s = INVALID_SOCKET; return false; }
        int one = 1; setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof one);
        return true;
    }
    void drop() { if (s != INVALID_SOCKET) CLOSESOCK(s); s = INVALID_SOCKET; buf.clear(); }
    bool fill() { char t[65536]; const int n = (int)recv(s, t, sizeof t, 0); if (n <= 0) return false; buf.append(t, n); return true; }
    // One event's data line: text non-empty? usage? done?
    static void event(const std::string &line, Result &r, clk::time_point t0, bool &done) {
        if (line.compare(0, 5, "data:")) return;
        size_t p = 5; while (p < line.size() && line[p] == ' ') ++p;
        if (!line.compare(p, 6, "[DONE]")) { done = true; return; }
        size_t u = line.find("\"completion_tokens\"");
        if (u != std::string::npos) { u = line.find(':', u); if (u != std::string::npos) r.tokens = strtol(line.c_str() + u + 1, nullptr, 10); }
        size_t t = line.find("\"text\"");
        if (t == std::string::npos) return;
        t = line.find(':', t); if (t == std::string::npos) return;
        ++t; while (t < line.size() && line[t] == ' ') ++t;
        if (t + 1 >= line.size() || line[t] != '"' || line[t + 1] == '"') return;      // null or empty text
        if (r.ttft < 0) r.ttft = secs(t0, clk::now());
        ++r.chunks;
        if (r.head.size() < 80) { size_t e = t + 1; while (e < line.size() && !(line[e] == '"' && line[e - 1] != '\\')) ++e; r.head.append(line, t + 1, std::min<size_t>(e - t - 1, 80 - r.head.size())); }
    }
    Result request(const std::string &model, const std::string &prompt, int max_tokens, const std::string &extra) {
        Result r;
        if (!connect_()) { r.err = "connect failed"; return r; }
        const std::string body = "{\"model\":\"" + model + "\",\"prompt\":\"" + prompt + "\",\"max_tokens\":" + std::to_string(max_tokens)
            + ",\"temperature\":0.0,\"top_p\":1.0,\"stream\":true,\"stream_options\":{\"include_usage\":true}" + (extra.empty() ? "" : "," + extra) + "}";
        const std::string req = "POST /v1/completions HTTP/1.1\r\nHost: " + host + ":" + std::to_string(port) + "\r\nContent-Type: application/json\r\nAccept: text/event-stream\r\nContent-Length: "
            + std::to_string(body.size()) + "\r\nConnection: keep-alive\r\n\r\n" + body;
        const auto t0 = clk::now();
        for (size_t o = 0; o < req.size();) { const int n = (int)send(s, req.data() + o, (int)(req.size() - o), 0); if (n <= 0) { r.err = "send failed"; drop(); return r; } o += n; }
        size_t he;
        while ((he = buf.find("\r\n\r\n")) == std::string::npos) if (!fill()) { r.err = "closed before the headers"; drop(); return r; }
        std::string head = buf.substr(0, he); buf.erase(0, he + 4);
        for (char &c : head) c = (char)tolower((unsigned char)c);
        if (head.compare(0, 12, "http/1.1 200")) { r.err = head.substr(0, head.find('\r')); drop(); return r; }
        const bool chunked = head.find("transfer-encoding: chunked") != std::string::npos;
        std::string text; bool done = false, end = false; size_t line0 = 0;
        auto lines = [&]() {
            for (size_t nl; (nl = text.find('\n', line0)) != std::string::npos; line0 = nl + 1) {
                std::string l = text.substr(line0, nl - line0); if (!l.empty() && l.back() == '\r') l.pop_back();
                event(l, r, t0, done);
            }
            text.erase(0, line0); line0 = 0;
        };
        if (chunked) {
            while (!end) {
                size_t nl;
                while ((nl = buf.find("\r\n")) == std::string::npos) if (!fill()) { r.err = "closed inside a chunk"; drop(); return r; }
                const size_t len = (size_t)strtoul(buf.c_str(), nullptr, 16);
                while (buf.size() < nl + 2 + len + 2) if (!fill()) { r.err = "closed inside a chunk"; drop(); return r; }
                text.append(buf, nl + 2, len); buf.erase(0, nl + 2 + len + 2);
                if (!len) end = true; else lines();
            }
        } else {                                              // not chunked: read until [DONE], then the connection is not reused
            while (!done) { text += buf; buf.clear(); lines(); if (!done && !fill()) break; }
            drop();
        }
        r.latency = secs(t0, clk::now()); r.ok = done;
        if (!done) r.err = "stream ended without [DONE]";
        return r;
    }
};

static std::string gpu_state() {
#ifdef _WIN32
    FILE *p = _popen("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>nul", "r");
#else
    FILE *p = popen("nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader,nounits 2>/dev/null", "r");
#endif
    char l[128] = ""; if (p) { if (!fgets(l, sizeof l, p)) l[0] = 0;
#ifdef _WIN32
        _pclose(p);
#else
        pclose(p);
#endif
    }
    std::string s = l; while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}
static double median(std::vector<double> v) { if (v.empty()) return -1; std::sort(v.begin(), v.end()); return v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2; }

int main(int argc, char **argv) {
    if (argc < 9) { fprintf(stderr, "usage: loadgen <host> <port> <model> <concurrency list> <max tokens> <runs> <out dir> <tag> [extra JSON fields]\n"); return 2; }
#ifdef _WIN32
    WSADATA w; WSAStartup(MAKEWORD(2, 2), &w);
#endif
    const std::string host = argv[1], model = argv[3], out_dir = argv[7], tag = argv[8], extra = argc > 9 ? argv[9] : "\"ignore_eos\":true";
    const int port = atoi(argv[2]), max_tokens = atoi(argv[5]), runs = atoi(argv[6]);
    std::vector<int> levels; for (char *p = argv[4]; *p;) { levels.push_back((int)strtol(p, &p, 10)); if (*p == ',') ++p; }
    for (int n : levels) {
        std::vector<Client> cl(n); for (Client &c : cl) { c.host = host; c.port = port; }
        struct Run { double wall, tps, ttft_med, ttft_mean, ttft_max; long total, mn, mx; std::string gpu, sample, src; };
        std::vector<Run> rs;
        for (int run = -1; run < runs; ++run) {                   // run -1 is the warm-up
            if (run >= 0) std::this_thread::sleep_for(std::chrono::seconds(1));
            std::string gpu = gpu_state();
            // Another process may be timing something. LOADGEN_NOWAIT=1 skips the wait (a server that polls shows load when idle).
            for (int tries = 0; run >= 0 && !getenv("LOADGEN_NOWAIT") && tries < 5 && atoi(gpu.c_str()) > 10; ++tries) {
                fprintf(stderr, "[loadgen] GPU at %s before the run, waiting 60 s\n", gpu.c_str());
                std::this_thread::sleep_for(std::chrono::seconds(60)); gpu = gpu_state();
            }
            std::vector<Result> res(n); std::vector<std::thread> th;
            std::mutex mx; std::condition_variable cv; bool go = false; std::atomic<int> ready{0};
            for (int i = 0; i < n; ++i) th.emplace_back([&, i] {
                cl[i].connect_(); ++ready;
                { std::unique_lock<std::mutex> g(mx); cv.wait(g, [&] { return go; }); }
                res[i] = cl[i].request(model, prompt_of(i), max_tokens, extra);
            });
            while (ready < n) std::this_thread::sleep_for(std::chrono::milliseconds(1));
            const auto t0 = clk::now();
            { std::lock_guard<std::mutex> g(mx); go = true; } cv.notify_all();
            for (std::thread &t : th) t.join();
            Run r = {}; r.wall = secs(t0, clk::now()); r.total = 0; r.mn = 1 << 30; r.mx = 0; r.gpu = gpu; r.src = "usage";
            std::vector<double> tt; double sum = 0;
            for (const Result &x : res) {
                if (!x.ok) { fprintf(stderr, "[loadgen] request failed: %s\n", x.err.c_str()); return 1; }
                const long t = x.tokens >= 0 ? x.tokens : x.chunks; if (x.tokens < 0) r.src = "stream_chunks";
                r.total += t; r.mn = std::min(r.mn, t); r.mx = std::max(r.mx, t);
                if (x.ttft >= 0) { tt.push_back(x.ttft); sum += x.ttft; r.ttft_max = tt.size() == 1 ? x.ttft : std::max(r.ttft_max, x.ttft); }
            }
            r.tps = r.total / r.wall; r.ttft_med = median(tt); r.ttft_mean = tt.empty() ? -1 : sum / tt.size(); if (tt.empty()) r.ttft_max = -1;
            r.sample = res[0].head;                          // still JSON-escaped; the cut at 80 bytes may have split an escape or a character
            { std::string &t = r.sample;
              size_t u = t.rfind("\\u"); if (u != std::string::npos && t.size() - u < 6) t.erase(u);
              size_t b = 0; while (b < t.size() && t[t.size() - 1 - b] == '\\') ++b; if (b & 1) t.pop_back();
              size_t k = t.size(); while (k > 0 && ((unsigned char)t[k - 1] & 0xC0) == 0x80) --k;
              if (k > 0 && (unsigned char)t[k - 1] >= 0xC0) { const unsigned char c = t[k - 1]; if (t.size() - k + 1 < (c >= 0xF0 ? 4u : c >= 0xE0 ? 3u : 2u)) t.erase(k - 1); } }
            if (run >= 0) rs.push_back(r);
        }
        std::vector<double> a, b, c; for (const Run &r : rs) { a.push_back(r.tps); b.push_back(r.ttft_med); c.push_back(r.wall); }
        const std::string path = out_dir + "/" + tag + "_c" + std::to_string(n) + ".json";
        FILE *f = fopen(path.c_str(), "w"); if (!f) { fprintf(stderr, "cannot write %s\n", path.c_str()); return 1; }
        fprintf(f, "{\n  \"engine\": \"%s\",\n  \"client\": \"bench/loadgen.cpp\",\n  \"concurrency\": %d,\n  \"max_new_tokens\": %d,\n  \"decoding\": \"greedy (temperature=0), EOS ignored\",\n  \"runs\": [\n", tag.c_str(), n, max_tokens);
        for (size_t i = 0; i < rs.size(); ++i) {
            const Run &r = rs[i];
            fprintf(f, "    {\"wall_s\": %.6f, \"total_completion_tokens\": %ld, \"tokens_per_s\": %.2f, \"ttft_median_s\": %.6f, \"ttft_mean_s\": %.6f, \"ttft_max_s\": %.6f, "
                       "\"min_tokens_per_request\": %ld, \"max_tokens_per_request\": %ld, \"token_count_source\": \"%s\", \"gpu_util_mem_before\": \"%s\", \"sample_output\": \"%s\"}%s\n",
                    r.wall, r.total, r.tps, r.ttft_med, r.ttft_mean, r.ttft_max, r.mn, r.mx, r.src.c_str(), r.gpu.c_str(), r.sample.c_str(), i + 1 < rs.size() ? "," : "");
        }
        fprintf(f, "  ],\n  \"median_tokens_per_s\": %.2f,\n  \"median_ttft_s\": %.6f,\n  \"median_wall_s\": %.6f\n}\n", median(a), median(b), median(c));
        fclose(f);
        printf("c=%d: %.1f tok/s, TTFT %.1f ms (median of %d runs; tokens/request %ld-%ld, GPU before: %s)\n", n, median(a), median(b) * 1e3, runs, rs[0].mn, rs[0].mx, rs[0].gpu.c_str());
        fflush(stdout);
    }
    return 0;
}
