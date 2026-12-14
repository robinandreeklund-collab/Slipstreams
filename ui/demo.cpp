// A stand-in for engine/serve.exe that needs no card, no weights and no Python: one file a person can download
// and double-click to see the interface. It serves the three embedded files and answers /v1/chat/completions
// with a canned answer, paced token by token at the rate the engine was measured at.
//
// It is not an engine. It runs no model and computes nothing, so no number it reports is a measurement of
// anything -- the pacing is a stopwatch, not a result. The engine's own figures come from bench/, and the only
// honest way to see them is to run engine/serve.exe on a card.
//
//      cl /O2 /EHsc /std:c++17 demo.cpp /Fe:slipstream-chat-demo.exe
//
// Build it with ui/build-demo.bat, which regenerates demo-assets.h from the three files first.

#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <shellapi.h>
#include <timeapi.h>
#include <stdio.h>
#include <string>
#include <thread>
#include <vector>
#include "demo-assets.h"

#pragma comment(lib, "ws2_32.lib")
#pragma comment(lib, "winmm.lib")
#pragma comment(lib, "shell32.lib")

// The engine's own measurement of one request over HTTP, 2B: 1,620.9 tok/s and 2.9 ms to the first token,
// median of three runs on a quiet card (commit 0afc1d0, bench/results/). It is the engine's figure for its own
// answer, borrowed here as a pace. When the engine gets faster this goes stale: the README's table is the
// number of record, and --rate overrides it.
static double g_rate = 1621.0;                  // tokens a second
static double g_ttft = 0.0029;                  // seconds before the first token
static int    g_ctx  = 1024;                    // the context to claim and to refuse past
static long   g_seq  = 0;

// The same two blocks the Python stand-in answers with, so the two agree on what a reply looks like.
static const char *THOUGHT = R"TEXT(
The question is about how the step is driven. I should start from the graph and the mailbox, since
that is the part that is actually unusual, and then say what it costs -- the measured numbers are the point, not
the design on its own. A short code fence for the mailbox kernel would help. Keep it to one screen.
</think>

)TEXT";

static const char *ANSWER = R"TEXT(Right. The decode step is one captured CUDA graph, so the host makes no call per token -- it writes a
small control array into a pinned mailbox, the graph reads it, and the picks come back the same way.

Two steps stay in flight. Step k + 1 is launched before the picks of step k are read, which is why the GPU never
waits for the host:

```c
// the host sees a step finish as a new number in the mailbox
__global__ void k_mail_out(const int *tok, int *mail, int n, int *counter) {
    if ((int)threadIdx.x < n) mail[16 + threadIdx.x] = tok[threadIdx.x];
    __syncthreads();
    if (threadIdx.x == 0) { const int c = *counter + 1; *counter = c; mail[0] = c; }
}
```

The cost of that is **nothing measurable**: 8 streams take 1,385 us against the engine's own 1,379, and 64 streams
2,697 against 2,678, in the same session.

- All streams take their step together and share one read of the weights.
- A step with no forced token and no flag change skips the control part of the graph entirely.
- Prompt tokens go in as chunks of up to 256 columns, in front of the step.

Anything else you want to know about it?)TEXT";

// ---- the clock -------------------------------------------------------------------------------------------

static double g_tick = 0.0;

static double now() {
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    return (double)c.QuadPart * g_tick;
}

// A token is due every 0.62 ms at the engine's rate, and Sleep cannot see a millisecond, so the last stretch of
// every wait is spun. One core busy for the third of a second an answer takes is the price of honest pacing.
static void wait_until(double due) {
    for (;;) {
        const double left = due - now();
        if (left <= 0.0) return;
        if (left > 0.002) Sleep((DWORD)((left - 0.001) * 1000.0));
        else YieldProcessor();
    }
}

// ---- small helpers ---------------------------------------------------------------------------------------

static bool send_all(SOCKET s, const char *p, int n) {
    while (n > 0) {
        const int k = send(s, p, n, 0);
        if (k <= 0) return false;
        p += k; n -= k;
    }
    return true;
}

static bool send_all(SOCKET s, const std::string &v) { return send_all(s, v.data(), (int)v.size()); }

static std::string json_escape(const std::string &in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"':  out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n";  break;
            case '\r': out += "\\r";  break;
            case '\t': out += "\\t";  break;
            default:
                if (c < 0x20) { char b[8]; sprintf_s(b, "\\u%04x", c); out += b; }
                else out += (char)c;
        }
    }
    return out;
}

static std::string reply(int code, const char *reason, const char *type, const std::string &body) {
    char head[256];
    sprintf_s(head, "HTTP/1.1 %d %s\r\nContent-Type: %s\r\nContent-Length: %d\r\nConnection: keep-alive\r\n\r\n",
              code, reason, type, (int)body.size());
    return std::string(head) + body;
}

// The demo reads a request the way a demo may: it looks for the few fields the page sends and takes the first
// one it finds. An engine must not do this; serve.cu parses properly.
static bool has_flag(const std::string &body, const char *key, bool dflt) {
    const size_t at = body.find(key);
    if (at == std::string::npos) return dflt;
    const size_t t = body.find("true", at), f = body.find("false", at);
    const size_t colon = body.find(':', at);
    if (colon == std::string::npos) return dflt;
    if (t != std::string::npos && t < colon + 4) return true;
    if (f != std::string::npos && f < colon + 4) return false;
    return dflt;
}

static long number_after(const std::string &body, const char *key, long dflt) {
    const size_t at = body.find(key);
    if (at == std::string::npos) return dflt;
    size_t i = body.find(':', at);
    if (i == std::string::npos) return dflt;
    for (++i; i < body.size() && (body[i] == ' ' || body[i] == '"'); ++i) {}
    if (i >= body.size() || body[i] < '0' || body[i] > '9') return dflt;
    return strtol(body.c_str() + i, nullptr, 10);
}

// Roughly a token each: a run of letters and digits, a run of spaces, or a run of anything else. The same split
// the Python stand-in makes, which is close enough to a tokenizer to look right on a screen.
static std::vector<std::string> split_tokens(const std::string &text) {
    std::vector<std::string> out;
    const auto kind = [](unsigned char c) -> int {
        if (c == ' ' || c == '\t' || c == '\n' || c == '\r') return 1;
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') || c >= 0x80) return 2;
        return 3;
    };
    size_t i = 0;
    while (i < text.size()) {
        const int k = kind((unsigned char)text[i]);
        size_t j = i + 1;
        while (j < text.size() && kind((unsigned char)text[j]) == k) ++j;
        out.push_back(text.substr(i, j - i));
        i = j;
    }
    return out;
}

// ---- the routes ------------------------------------------------------------------------------------------

static std::string head_json(long id, bool chat) {
    char b[192];
    sprintf_s(b, "\"id\":\"%s-%ld\",\"object\":\"%s\",\"created\":%lld,\"model\":\"slipstream-demo\"",
              chat ? "chatcmpl" : "cmpl", id, chat ? "chat.completion.chunk" : "text_completion",
              (long long)time(nullptr));
    return b;
}

static bool frame(SOCKET s, const std::string &payload) {
    char size[32];
    sprintf_s(size, "%x\r\n", (unsigned)(payload.size() + 8));           // "data: " + payload + "\n\n"
    return send_all(s, std::string(size) + "data: " + payload + "\n\n\r\n");
}

static void completions(SOCKET s, const std::string &path, const std::string &body) {
    const bool chat = path.find("/chat/") != std::string::npos;
    const long id = InterlockedIncrement(&g_seq);

    long prompt_tokens = 8;                                              // a rough count, as a demo may
    for (size_t at = body.find("\"role\""); at != std::string::npos; at = body.find("\"role\"", at + 1))
        prompt_tokens += 8;
    prompt_tokens += (long)body.size() / 6;
    if (prompt_tokens >= g_ctx) {
        send_all(s, reply(400, "Bad Request", "application/json",
                          "{\"error\":{\"message\":\"the prompt does not fit in the context\","
                          "\"type\":\"invalid_request_error\"}}"));
        return;
    }

    std::string text;
    if (has_flag(body, "\"enable_thinking\"", true)) text += THOUGHT;
    text += ANSWER;

    std::vector<std::string> pieces = split_tokens(text);
    long limit = number_after(body, "\"max_tokens\"", 256);
    if (limit > g_ctx - prompt_tokens + 1) limit = g_ctx - prompt_tokens + 1;   // as the engine clamps
    const char *why = "stop";
    if ((long)pieces.size() > limit && limit > 0) { pieces.resize(limit); why = "length"; }

    if (!has_flag(body, "\"stream\"", false)) {
        wait_until(now() + g_ttft + pieces.size() / g_rate);
        std::string whole;
        for (const auto &p : pieces) whole += p;
        char tail[256];
        sprintf_s(tail, ",\"usage\":{\"prompt_tokens\":%ld,\"completion_tokens\":%d,\"total_tokens\":%ld}}",
                  prompt_tokens, (int)pieces.size(), prompt_tokens + (long)pieces.size());
        send_all(s, reply(200, "OK", "application/json",
                          "{" + head_json(id, chat) + ",\"choices\":[{\"index\":0,\"message\":{\"role\":"
                          "\"assistant\",\"content\":\"" + json_escape(whole) + "\"},\"finish_reason\":\"" +
                          why + "\"}]" + tail));
        return;
    }

    send_all(s, "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\n"
                "Transfer-Encoding: chunked\r\nConnection: keep-alive\r\n\r\n");

    wait_until(now() + g_ttft);
    const double start = now();
    const std::string header = head_json(id, chat);
    for (size_t i = 0; i < pieces.size(); ++i) {
        std::string payload = "{" + header + ",\"choices\":[{\"index\":0,\"delta\":{";
        if (i == 0) payload += "\"role\":\"assistant\",";
        payload += "\"content\":\"" + json_escape(pieces[i]) + "\"},\"finish_reason\":";
        payload += (i + 1 == pieces.size()) ? std::string("\"") + why + "\"" : "null";
        payload += "}]}";
        if (!frame(s, payload)) return;                                  // the page dropped it: that is a stop
        wait_until(start + (double)(i + 1) / g_rate);
    }

    if (has_flag(body, "\"include_usage\"", false)) {
        const double decode_ms = (now() - start) * 1e3;
        const double tps = (pieces.size() > 1 && decode_ms > 0.0) ? (pieces.size() - 1) * 1e3 / decode_ms : 0.0;
        char u[320];
        sprintf_s(u, ",\"choices\":[],\"usage\":{\"prompt_tokens\":%ld,\"completion_tokens\":%d,"
                     "\"total_tokens\":%ld,\"ttft_ms\":%.2f,\"decode_ms\":%.2f,\"tokens_per_second\":%.1f}}",
                  prompt_tokens, (int)pieces.size(), prompt_tokens + (long)pieces.size(),
                  g_ttft * 1e3, decode_ms, tps);
        if (!frame(s, "{" + header + u)) return;
    }
    send_all(s, "e\r\ndata: [DONE]\n\n\r\n0\r\n\r\n");
}

static void get(SOCKET s, const std::string &path) {
    const std::string want = (path == "/") ? "/index.html" : path;
    for (const Asset &a : ASSETS) {
        if (want == a.path) {
            char head[256];
            sprintf_s(head, "HTTP/1.1 200 OK\r\nContent-Type: %s\r\nContent-Length: %d\r\n"
                            "Cache-Control: no-store\r\nConnection: keep-alive\r\n\r\n", a.type, a.len);
            send_all(s, head, (int)strlen(head));
            send_all(s, (const char *)a.bytes, a.len);
            return;
        }
    }
    if (path == "/health") { send_all(s, reply(200, "OK", "text/plain", "ok")); return; }
    if (path == "/v1/models") {
        send_all(s, reply(200, "OK", "application/json",
                          "{\"object\":\"list\",\"data\":[{\"id\":\"slipstream-demo\",\"object\":\"model\","
                          "\"owned_by\":\"slipstream\"}]}"));
        return;
    }
    if (path == "/v1/info") {
        char b[512];
        sprintf_s(b, "{\"model\":\"slipstream-demo\",\"format\":\"s3p5h\",\"hidden\":2048,\"layers\":24,"
                     "\"vocab\":248320,\"context\":%d,\"slots\":8,"
                     "\"device\":\"no card: this is the interface demo\"}", g_ctx);
        send_all(s, reply(200, "OK", "application/json", b));
        return;
    }
    send_all(s, reply(404, "Not Found", "application/json",
                      "{\"error\":{\"message\":\"unknown path\",\"type\":\"invalid_request_error\"}}"));
}

static void serve(SOCKET s) {
    const int one = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, (const char *)&one, sizeof one);
    std::string buf;
    for (;;) {
        size_t end;
        while ((end = buf.find("\r\n\r\n")) == std::string::npos) {
            char chunk[4096];
            const int n = recv(s, chunk, sizeof chunk, 0);
            if (n <= 0) { closesocket(s); return; }
            buf.append(chunk, n);
            if (buf.size() > (1u << 20)) { closesocket(s); return; }
        }
        const std::string head = buf.substr(0, end);
        const size_t sp1 = head.find(' '), sp2 = head.find(' ', sp1 + 1);
        const std::string method = head.substr(0, sp1);
        std::string path = head.substr(sp1 + 1, sp2 - sp1 - 1);
        if (const size_t q = path.find('?'); q != std::string::npos) path.resize(q);

        long want = 0;
        for (size_t at = 0; (at = head.find("ontent-Length:", at)) != std::string::npos; ) {
            want = strtol(head.c_str() + at + 14, nullptr, 10);
            break;
        }
        std::string body = buf.substr(end + 4);
        while ((long)body.size() < want) {
            char chunk[4096];
            const int n = recv(s, chunk, sizeof chunk, 0);
            if (n <= 0) { closesocket(s); return; }
            body.append(chunk, n);
        }
        buf = body.substr(want);
        body.resize(want);

        if (method == "POST") {
            if (path == "/v1/chat/completions" || path == "/v1/completions") completions(s, path, body);
            else send_all(s, reply(404, "Not Found", "application/json",
                                   "{\"error\":{\"message\":\"unknown path\","
                                   "\"type\":\"invalid_request_error\"}}"));
        } else if (method == "GET" || method == "HEAD") {
            get(s, path);
        } else {
            send_all(s, reply(405, "Method Not Allowed", "text/plain", "no"));
        }
    }
}

int main(int argc, char **argv) {
    int port = 8212;
    bool open_browser = true;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--port" && i + 1 < argc) port = atoi(argv[++i]);
        else if (a == "--rate" && i + 1 < argc) g_rate = atof(argv[++i]);
        else if (a == "--ttft" && i + 1 < argc) g_ttft = atof(argv[++i]) / 1000.0;
        else if (a == "--context" && i + 1 < argc) g_ctx = atoi(argv[++i]);
        else if (a == "--no-browser") open_browser = false;
        else {
            printf("slipstream-chat-demo [--port 8212] [--rate 1621] [--ttft 2.9] [--context 1024] [--no-browser]\n");
            return a == "--help" || a == "-h" ? 0 : 2;
        }
    }

    LARGE_INTEGER f;
    QueryPerformanceFrequency(&f);
    g_tick = 1.0 / (double)f.QuadPart;
    timeBeginPeriod(1);

    WSADATA w;
    if (WSAStartup(MAKEWORD(2, 2), &w) != 0) { printf("winsock would not start\n"); return 1; }

    SOCKET sv = INVALID_SOCKET;
    for (int tries = 0; tries < 8; ++tries, ++port) {
        sv = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (sv == INVALID_SOCKET) { printf("no socket\n"); return 1; }
        sockaddr_in at{};
        at.sin_family = AF_INET;
        at.sin_addr.s_addr = htonl(INADDR_LOOPBACK);            // loopback only, as the engine binds
        at.sin_port = htons((u_short)port);
        if (bind(sv, (sockaddr *)&at, sizeof at) == 0 && listen(sv, 16) == 0) break;
        closesocket(sv);
        sv = INVALID_SOCKET;
    }
    if (sv == INVALID_SOCKET) { printf("ports 8212 to 8219 are all busy\n"); return 1; }

    char url[64];
    sprintf_s(url, "http://127.0.0.1:%d/", port);
    printf("Slipstream chat, on its own\n\n"
           "  %s\n\n"
           "This is the interface, not the engine: it runs no model and measures nothing. The answer is stored,\n"
           "and handed out at %.0f tokens a second because that is what the engine measured for one request over\n"
           "HTTP on a quiet card -- its figure for its own answer, borrowed here as a pace. Nothing you see timed\n"
           "on this page was timed. The engine's figures are the README's table and bench/; this is a stopwatch.\n"
           "Close this window to stop.\n\n", url, g_rate);
    fflush(stdout);
    if (open_browser) ShellExecuteA(nullptr, "open", url, nullptr, nullptr, SW_SHOWNORMAL);

    for (;;) {
        const SOCKET c = accept(sv, nullptr, nullptr);
        if (c == INVALID_SOCKET) continue;
        std::thread(serve, c).detach();
    }
}
