// Where --spec on the long read's state parts from writing a token at a time on it: a prompt read by the long read, then
// greedy 300 tokens (a) a token at a time (Engine::forward, as serve without --spec) and (b) by Engine::spec_write after
// prompt_spec (as serve with --spec), with --spec-log's rounds; the first token where they part and the rounds around it.
// With "ref", the same two on the token path (forward against spec_read + spec_write) as the reference.
//   m5_prompt_spec3.exe <packed dir> <ids file> [T, 15064] [ref]
// Build as m5_prompt_pass.cu.
#define M5_NO_MAIN
#include <cuda_fp8.h>
#include <functional>
#include "m5.cu"
namespace m5 {
#include "m5_prompt.cuh"
#include "m5_prompt_prod.cuh"
#include "m5_prompt_rest.cuh"
#include "m5_prompt_route.cuh"
#include "m5_prompt_attn.cuh"
#include "m5_prompt_lend.cuh"
#include "m5_prompt_pass.cuh"
}
using namespace m5;
static int top(const float *h, int n) { int b = 0; for (int i = 1; i < n; ++i) if (h[i] > h[b]) b = i; return b; }
int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "m5_prompt_spec3 <packed dir> <ids file> [T] [ref]\n"); return 1; }
    std::vector<int> ids; { std::ifstream f(argv[2]); std::string s((std::istreambuf_iterator<char>(f)), {}); for (char *p = strtok(&s[0], ", \r\n\t"); p; p = strtok(nullptr, ", \r\n\t")) ids.push_back(atoi(p)); }
    const int T = argc > 3 ? atoi(argv[3]) : 15064; const bool ref = argc > 4 && !strcmp(argv[4], "ref"); ids.resize(T); const int W = 300;
    static Engine e; e.lock_experts = e.map_experts = e.card_experts = e.side_on = e.side_pick = true; e.mtp_on = true;
    CK(cudaSetDeviceFlags(cudaDeviceMapHost)); const int ctx = T + W + 64; e.load(argv[1], "", false); e.setup(ctx + bVR + 2); e.scr_on = true; e.screen_make(); e.warm_graphs();
    LongRead lr(e); lr.mtp = true; if (!lr.prepare(std::min(ctx, 32768))) die("the long read cannot be made"); lr.warm();
    const auto plain = [&](bool lng) { std::vector<int> o; e.reset(); if (lng) { if (!lr.prompt(ids, LongRead::AS_NEEDED)) die("prompt refused"); e.logits_host = true; } else e.forward(ids, "", false);
        int t = top(e.hlogits, nV); while ((int)o.size() < W) { o.push_back(t); e.forward({t}, "", false); t = top(e.hlogits, nV); } return o; };
    const auto spec = [&](bool lng) { std::vector<int> o; e.reset(); e.spec_reset(); e.pick_c = 0;
        if (lng) { if (!lr.prompt_spec(ids, LongRead::AS_NEEDED)) die("prompt_spec refused"); e.logits_host = true; } else e.spec_read(ids);
        e.spec_write(ids, [&](const float *h, uint64_t) { return top(h, nV); }, [&](const float *v, const int *id, int c, uint64_t) { return id[top(v, c)]; },
                     [&](int t) { o.push_back(t); return (int)o.size() < W; }); return o; };
    const auto part = [](const char *what, const std::vector<int> &a, const std::vector<int> &b) {
        size_t i = 0; while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
        if (i == a.size() && i == b.size()) printf("%s: the same %zu tokens\n", what, i); else printf("%s: the same for %zu tokens, then %d against %d (positions from %zu)\n", what, i, i < a.size() ? a[i] : -1, i < b.size() ? b[i] : -1, i);
        fflush(stdout); return i; };
    e.spec_log = false; const auto a = plain(true); fprintf(stderr, "===== spec_write on the long read's state, the rounds:\n"); e.spec_log = true; const auto b = spec(true); e.spec_log = false;
    const size_t k = part("long read: a token at a time against spec_write", a, b);
    printf("  the token where they part is the reply's %zu-th, at position %zu of the text (T = %d)\n", k, (size_t)T + k, T);
    if (ref) { const auto c = plain(false); const auto d = spec(false); part("token path: a token at a time against spec_write", c, d); part("a token at a time: long read against token path", a, c); }
    return 0;
}
