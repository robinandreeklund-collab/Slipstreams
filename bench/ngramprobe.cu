// N-gram table probe: can the device read rows of a table that stays in host memory, with no host work per step?
// Qwen4's hashed n-gram table is 160 million rows of 128 bf16 values (41 GB), and a token needs 16 rows of it.
// The table is allocated as pinned host memory that the device addresses directly (cudaHostAllocMapped); a kernel
// hashes (stream, head) to a row, reads the 256 bytes and sums them. Compared with the same rows in device memory.
//
//   ngramprobe.exe <table GB> [streams ...]
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error: %s (%s:%d)\n", cudaGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

__host__ __device__ inline uint64_t mix(uint64_t v) { v += 0x9E3779B97F4A7C15ull; v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull; v = (v ^ (v >> 27)) * 0x94D049BB133111EBull; return v ^ (v >> 31); }
// One block per stream, 16 warps: warp h reads the row of head h, a lane reads 8 bytes of it (4 values).
__global__ void k_rows(const uint16_t *table, uint64_t rows, uint64_t seed, float *out) {
    const int b = blockIdx.x, h = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const uint64_t row = mix(seed + (uint64_t)b * 16 + h) % rows;
    const uint16_t *p = table + row * 128 + lane * 4;
    float s = (float)p[0] + (float)p[1] + (float)p[2] + (float)p[3];
    #pragma unroll
    for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(0xffffffffu, s, o);
    if (lane == 0) out[b * 16 + h] = s;
}

int main(int argc, char **argv) {
    const double gb = argc > 1 ? atof(argv[1]) : 1.0;
    const uint64_t rows = (uint64_t)(gb * (1ull << 30) / 256);
    std::vector<int> Bs; for (int i = 2; i < argc; ++i) Bs.push_back(atoi(argv[i]));
    if (Bs.empty()) Bs = {1, 16, 64, 256};
    CK(cudaSetDeviceFlags(cudaDeviceMapHost));
    uint16_t *host = nullptr, *mapped = nullptr;
    auto t0 = std::chrono::steady_clock::now();
    CK(cudaHostAlloc(&host, rows * 256, cudaHostAllocMapped));
    CK(cudaHostGetDevicePointer(&mapped, host, 0));
    auto t1 = std::chrono::steady_clock::now();
    // Every row gets a value that depends on its index, so a wrong or stale read shows in the sum.
    for (uint64_t r = 0; r < rows; ++r) { uint16_t *p = host + r * 128; const uint16_t v = (uint16_t)(mix(r) & 0x3ff); for (int i = 0; i < 128; ++i) p[i] = (uint16_t)(v + i); }
    auto t2 = std::chrono::steady_clock::now();
    printf("table %.1f GB, %llu rows: pinned and mapped in %.1f s, filled in %.1f s\n", gb, (unsigned long long)rows,
           std::chrono::duration<double>(t1 - t0).count(), std::chrono::duration<double>(t2 - t1).count());
    // The same rows in device memory, as far as a 2 GB slice goes, for the comparison.
    const uint64_t drows = rows < (2ull << 30) / 256 ? rows : (2ull << 30) / 256;
    uint16_t *dev; CK(cudaMalloc(&dev, drows * 256)); CK(cudaMemcpy(dev, host, drows * 256, cudaMemcpyHostToDevice));
    float *out; CK(cudaMalloc(&out, 4096 * 16 * sizeof(float)));
    std::vector<float> got(4096 * 16);
    for (int B : Bs) {
        for (int where = 0; where < 2; ++where) {
            const uint16_t *tab = where ? dev : mapped; const uint64_t n = where ? drows : rows;
            const int reps = 400; double best = 1e30, sum = 0; int bad = 0;
            for (int warm = 0; warm < 20; ++warm) k_rows<<<B, 512>>>(tab, n, 1000 + warm, out);
            CK(cudaDeviceSynchronize());
            for (int it = 0; it < reps; ++it) {
                const uint64_t seed = 77777 + (uint64_t)it * 4096;            // new rows every time: nothing is cached anywhere
                const auto a = std::chrono::steady_clock::now();
                k_rows<<<B, 512>>>(tab, n, seed, out);
                CK(cudaDeviceSynchronize());
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count();
                best = us < best ? us : best; sum += us;
                if (it % 50 == 0) {
                    CK(cudaMemcpy(got.data(), out, (size_t)B * 16 * sizeof(float), cudaMemcpyDeviceToHost));
                    for (int i = 0; i < B * 16; ++i) { const uint64_t r = mix(seed + i) % n; const float want = 128.0f * (float)(mix(r) & 0x3ff) + 8128.0f; if (got[i] != want) ++bad; }
                }
            }
            printf("  %4d streams (%5d rows, %7.1f KB) %-18s  %7.1f us mean, %7.1f us best, %d wrong sums\n", B, B * 16, B * 16 * 256 / 1024.0, where ? "device memory" : "mapped host memory", sum / reps, best, bad);
        }
    }
    // A launch that does nothing, for the floor of the timing itself.
    { double sum = 0; for (int it = 0; it < 400; ++it) { const auto a = std::chrono::steady_clock::now(); k_rows<<<1, 32>>>(dev, 1, 0, out); CK(cudaDeviceSynchronize()); sum += std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count(); }
      printf("  launch and synchronize alone: %.1f us\n", sum / 400); }
    return 0;
}
