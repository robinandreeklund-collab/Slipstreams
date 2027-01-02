// Is the GDP products' time the arithmetic's or the memory's? The same kernel (k_prod, 16-bit input by 8-bit weights) over the
// same number of products, with input and weights that stay in the card's cache from one launch to the next, and with ones
// that do not. Made-up values: the kernel's time does not depend on them.   Build as m5_prompt_prod.cu.
#define M5_NO_MAIN
#include <cuda_fp8.h>
#include "m5.cu"
namespace m5 {
#include "m5_prompt_prod.cuh"
}
int main() {
    using namespace m5; cudaStream_t sm; CK(cudaStreamCreate(&sm)); constexpr int C = 3072, RW = 18432, RA = 16384; uint8_t *w, *a; float *ws, *as, *y; PTask *t;
    CK(cudaMalloc((void **)&w, (size_t)RW * C)); CK(cudaMalloc((void **)&ws, (size_t)RW * C / 8)); CK(cudaMalloc((void **)&a, (size_t)RA * C * 2)); CK(cudaMalloc((void **)&as, (size_t)RA * C / 8)); CK(cudaMalloc((void **)&y, (size_t)RA * RW * 4)); CK(cudaMalloc((void **)&t, 128 * sizeof(PTask)));
    CK(cudaMemset(w, 3, (size_t)RW * C)); CK(cudaMemset(a, 5, (size_t)RA * C * 2)); CK(cudaMemset(ws, 0, (size_t)RW * C / 8)); CK(cudaMemset(as, 0, (size_t)RA * C / 8));
    printf("rows of input, of weights: MB read; ms for 16,384 x 18,432 x 3,072 products' worth; T products/s\n");
    for (const int rw : {2048, 4608, 9216, 18432}) for (const int ra : {512, 1024, 2048, 4096, 16384}) {
        PTask h[128]; for (int i = 0; i < ra / bR; ++i) h[i] = {w, (const uint8_t *)ws, i * bR, bR}; CK(cudaMemcpy(t, h, ra / bR * sizeof(PTask), cudaMemcpyHostToDevice)); const int n = (int)((long long)RA * RW / ((long long)ra * rw)); std::vector<double> v;
        for (int k = 0; k < 6; ++k) { CK(cudaDeviceSynchronize()); const auto t0 = std::chrono::steady_clock::now(); for (int i = 0; i < n; ++i) k_prod<P_I16, false><<<dim3(rw / bR, ra / bR), 256, 0, sm>>>(t, a, (const uint32_t *)as, nullptr, C * 2, y, rw, 1); CK(cudaDeviceSynchronize()); if (k) v.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count()); }
        std::sort(v.begin(), v.end()); printf("%6d x %6d: %6.1f MB, results %7.1f MB, %5d launches of %5d blocks: %7.2f ms, %5.0f T/s\n", ra, rw, (ra * 2.125 + rw * 1.125) * C / 1e6, (double)ra * rw * 4 / 1e6, n, ra / bR * (rw / bR), v[2], (double)RA * RW * C / v[2] / 1e9); fflush(stdout);
    }
    return 0;
}
