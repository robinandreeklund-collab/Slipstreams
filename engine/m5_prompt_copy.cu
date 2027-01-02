// How fast the card's copy engine fetches scattered experts from page-locked memory of the host: the number the plan for a
// long read rests on. Memory asked for with and without the mapping, 1, 64 and 512 experts at a time, one asynchronous
// copy each or all of them in one batched call; the sources are other experts in every round, the places in their order.
//   m5_prompt_copy.exe [gigabytes a kind, 8]
// Build as m5.cu.
#define M5_NO_MAIN
#include "m5.cu"
int main(int argc, char **argv) {
    using namespace m5;
    const size_t gb = argc > 1 ? atoi(argv[1]) : 8; const int n = (int)((gb << 30) / eBYTES), most = 512; void *up = nullptr; cudaStream_t sm; CK(cudaStreamCreate(&sm));
    if (n < 2 * most) { fprintf(stderr, "4 GB or more\n"); return 1; }
    CK(cudaMalloc(&up, (size_t)most * eBYTES)); uint64_t z = 1; const auto pick = [&] { z = z * 6364136223846793005ull + 1442695040888963407ull; return (int)((z >> 33) % n); };
    printf("experts of %.3f MB, %d of them a kind\n", eBYTES / 1e6, n);
    for (int kind = 0; kind < 2; ++kind) {
        void *h = nullptr; CK(cudaHostAlloc(&h, (size_t)n * eBYTES, kind ? cudaHostAllocMapped : cudaHostAllocDefault)); memset(h, 1, (size_t)n * eBYTES);
        for (int count : {1, 64, 512}) for (int batch = 0; batch < 2; ++batch) {
            std::vector<double> t, call; const int rounds = count == 1 ? 200 : 20;
            for (int r = 0; r <= rounds; ++r) {
                std::vector<void *> to(count); std::vector<const void *> from(count); std::vector<size_t> size(count, eBYTES);
                for (int i = 0; i < count; ++i) { to[i] = (char *)up + (size_t)i * eBYTES; from[i] = (char *)h + (size_t)pick() * eBYTES; }
                CK(cudaStreamSynchronize(sm)); const auto a = std::chrono::steady_clock::now();
                if (batch) {
                    cudaMemcpyAttributes at = {}; at.srcAccessOrder = cudaMemcpySrcAccessOrderStream; at.flags = cudaMemcpyFlagPreferOverlapWithCompute; size_t first = 0;
                    CK(cudaMemcpyBatchAsync(to.data(), from.data(), size.data(), (size_t)count, &at, &first, 1, sm));
                } else for (int i = 0; i < count; ++i) CK(cudaMemcpyAsync(to[i], from[i], eBYTES, cudaMemcpyHostToDevice, sm));
                const auto b = std::chrono::steady_clock::now(); CK(cudaStreamSynchronize(sm)); const auto c = std::chrono::steady_clock::now();
                if (r) { t.push_back(std::chrono::duration<double>(c - a).count()); call.push_back(std::chrono::duration<double, std::micro>(b - a).count()); }
            }
            std::sort(t.begin(), t.end()); std::sort(call.begin(), call.end()); const double by = (double)count * eBYTES / 1e9;
            printf("  %-8s %3d at a time, %-12s %5.1f GB/s (slowest of %d %5.1f), %8.1f us, the call itself %7.1f us\n", kind ? "mapped" : "plain", count, batch ? "one batch:" : "one by one:", by / t[t.size() / 2], rounds, by / t.back(), t[t.size() / 2] * 1e6, call[call.size() / 2]);
        }
        CK(cudaFreeHost(h));
    }
    return 0;
}
