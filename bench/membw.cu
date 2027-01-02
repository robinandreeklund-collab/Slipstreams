// Memory read bandwidth probe: how fast the GPU reads a large buffer with the access shape of the DeltaNet state
// (each warp reads NR rows of 256 bytes, 8 bytes per lane and row). Prints GB/s for a few block shapes.
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error: %s\n", cudaGetErrorString(e_)); exit(1); } } while (0)
template <int NR>
__global__ void k_read(const unsigned long long *buf, float *out, size_t rows_per_block) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31, nw = blockDim.x / 32;
    const unsigned long long *p = buf + ((size_t)blockIdx.x * nw + w) * NR * 32 + lane;
    unsigned long long a = 0;
    #pragma unroll
    for (int r = 0; r < NR; ++r) a ^= p[r * 32];
    for (int o = 16; o > 0; o >>= 1) a ^= __shfl_xor_sync(0xffffffffu, a, o);
    if (lane == 0 && w == 0) out[blockIdx.x & 1023] = (float)(a & 1);
}
int main() {
    const size_t bytes = (size_t)6 << 30;                    // 6 GB, far beyond the caches
    unsigned long long *buf; float *out;
    CK(cudaMalloc(&buf, bytes)); CK(cudaMemset(buf, 1, bytes)); CK(cudaMalloc(&out, 4096));
    for (int nr : {4, 8, 16}) for (int nw : {4, 16}) {
        const size_t per_block = (size_t)nw * nr * 256, blocks = bytes / per_block;
        double best = 1e9;
        for (int rep = 0; rep < 5; ++rep) {
            CK(cudaDeviceSynchronize()); const auto a = std::chrono::steady_clock::now();
            if (nr == 4) k_read<4><<<(unsigned)blocks, nw * 32>>>(buf, out, 0); else if (nr == 8) k_read<8><<<(unsigned)blocks, nw * 32>>>(buf, out, 0); else k_read<16><<<(unsigned)blocks, nw * 32>>>(buf, out, 0);
            CK(cudaDeviceSynchronize()); best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
        }
        printf("rows per warp %2d, warps per block %2d: %.0f GB/s\n", nr, nw, bytes / best / 1e9);
    }
    unsigned long long *dst; CK(cudaMalloc(&dst, bytes)); double best = 1e9;
    for (int rep = 0; rep < 3; ++rep) { CK(cudaDeviceSynchronize()); const auto a = std::chrono::steady_clock::now(); CK(cudaMemcpy(dst, buf, bytes, cudaMemcpyDeviceToDevice)); CK(cudaDeviceSynchronize()); best = std::min(best, std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count()); }
    printf("device-to-device copy: %.0f GB/s read plus the same written\n", bytes / best / 1e9);
    return 0;
}
