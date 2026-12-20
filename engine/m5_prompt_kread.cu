// The cheap assumption under the indexer's new scores: how long the keys' reading alone takes in the second piece at 64K
// (positions 32,768 .. 65,535, each seeing the keys up to itself), with a block per AP positions and AKEYS keys as k_iscore
// lays them out, the keys as BF16 (256 bytes, today) or as E4M3 codes (128 bytes) and a scale of 4 bytes apart. No products: every lane folds
// what it reads into one word, written once, so the reads stay. Eight layers' worth.
//   m5_prompt_kread.exe
// Build as m5_prompt_prod.cu.
#define M5_NO_MAIN
#include <cuda_fp8.h>
#include "m5.cu"
template <int AP, bool FP8>
__global__ void __launch_bounds__(256) k_kread(const uint8_t *K, int pos0, int P, uint32_t *out) {
    constexpr int AKEYS = 1024, ROW = FP8 ? 128 : 256;   // FP8: codes [N][128], then the scales [N] as floats, as the format chosen
    const int t = threadIdx.x, wi = t >> 5, lane = t & 31, p0 = blockIdx.y * AP, s1 = blockIdx.x * AKEYS, last = pos0 + min(p0 + AP, P) - 1;
    if (p0 >= P || s1 > last) return;
    uint32_t h = 0;
    for (int b = wi; b < AKEYS / 8; b += 8) {                // a warp 8 keys at a time, as k_iscore: lane l takes key l / 4's quarter l % 4
        const int s0 = s1 + b * 8; if (s0 > last) break;
        const int key = min(s0 + (lane >> 2), last); const uint8_t *k = K + (size_t)key * ROW + (lane & 3) * (ROW / 4);
        if (FP8) { const uint4 *w = (const uint4 *)k; for (int i = 0; i < 2; ++i) { const uint4 v = w[i]; h ^= v.x ^ v.y ^ v.z ^ v.w; } if ((lane & 3) == 0) h ^= ((const uint32_t *)(K + (size_t)65536 * 128))[key]; }
        else { const uint4 *w = (const uint4 *)k; for (int i = 0; i < ROW / 64; ++i) { const uint4 v = w[i]; h ^= v.x ^ v.y ^ v.z ^ v.w; } }
    }
    if (h == 0x9E3779B9u) out[blockIdx.y * gridDim.x + blockIdx.x] = h;   // almost never: the reads cannot be left out
}
int main() {
    using namespace m5; const int N = 65536, P = 32768, pos0 = 32768; uint8_t *K; uint32_t *o; CK(cudaMalloc(&K, (size_t)N * 256)); CK(cudaMemset(K, 1, (size_t)N * 256)); CK(cudaMalloc(&o, 1 << 24));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    const auto run = [&](auto kernel, int ap, const char *name) {
        const dim3 g(N / 1024, P / ap); for (int k = 0; k < 2; ++k) kernel<<<g, 256>>>(K, pos0, P, o);
        CK(cudaEventRecord(a)); for (int l = 0; l < 8; ++l) kernel<<<g, 256>>>(K, pos0, P, o); CK(cudaEventRecord(b)); CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms, a, b));
        printf("%-34s %7.1f ms for eight layers\n", name, ms); };
    run(k_kread<16, false>, 16, "16 positions a block, BF16 keys"); run(k_kread<64, false>, 64, "64 positions a block, BF16 keys");
    run(k_kread<16, true>, 16, "16 positions a block, FP8 keys"); run(k_kread<64, true>, 64, "64 positions a block, FP8 keys");
    return 0;
}
