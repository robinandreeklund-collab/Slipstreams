// Phase 4: what do the tensor cores give at most? mma m16n8k16 (bf16 -> fp32) on register operands only, no loads,
// with NA independent accumulators per warp. Reports multiply-adds per second for several block sizes, and the same
// with the x fragment read from shared memory or from global memory (L1).
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

__device__ __forceinline__ void mma_bf16(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    float d0, d1, d2, d3;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
    c[0] = d0; c[1] = d1; c[2] = d2; c[3] = d3;
}

// SRC 0: operands from registers; 1: x fragment from shared memory; 2: x fragment from global memory.
template <int NA, int SRC>
__global__ void k_raw(const uint32_t *gx, float *sink, int iters) {
    __shared__ uint32_t sx[4096];
    for (int i = threadIdx.x; i < 4096; i += blockDim.x) sx[i] = gx[i];
    __syncthreads();
    float c[NA][4] = {};
    uint32_t a0 = 0x41804180u + threadIdx.x * 8, a1 = a0 + 16, a2 = a0 + 24, a3 = a0 + 40;
    const uint32_t *px = SRC == 1 ? sx : gx + (size_t)blockIdx.x * 4096;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int q = 0; q < NA; ++q) {
            uint32_t b0, b1;
            if (SRC == 0) { b0 = 0x3f803f80u + q; b1 = 0x3f803f80u + i; }
            else { const int o = ((i * NA + q) * 64 + threadIdx.x * 2) & 4094; b0 = px[o]; b1 = px[o + 1]; }
            mma_bf16(c[q], a0, a1, a2, a3, b0, b1);
        }
        a0 ^= (uint32_t)(i & 7) << 3;                        // keeps the A operand from being hoisted
    }
    float t = 0;
    #pragma unroll
    for (int q = 0; q < NA; ++q) t += c[q][0] + c[q][1] + c[q][2] + c[q][3];
    if (t == 12345.678f) sink[blockIdx.x] = t;
}

template <int NA, int SRC>
static double run(cudaStream_t s, const uint32_t *gx, float *sink, int grid, int block, int iters) {
    k_raw<NA, SRC><<<grid, block, 0, s>>>(gx, sink, iters); CK(cudaStreamSynchronize(s));
    std::vector<double> t;
    for (int k = 0; k < 5; ++k) {
        auto a = std::chrono::steady_clock::now();
        k_raw<NA, SRC><<<grid, block, 0, s>>>(gx, sink, iters); CK(cudaStreamSynchronize(s));
        t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
    }
    std::sort(t.begin(), t.end());
    return (double)grid * (block / 32) * iters * NA * 2048.0 / t[0];   // 16 x 8 x 16 multiply-adds per mma
}

int main() {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    const int GRID = 170 * 8;
    uint32_t *gx; float *sink;
    CK(cudaMalloc(&gx, (size_t)GRID * 4096 * 4)); CK(cudaMemset(gx, 0x3f, (size_t)GRID * 4096 * 4)); CK(cudaMalloc(&sink, GRID * 4));
    printf("multiply-adds per second (e12), %d blocks; columns: threads per block\n", GRID);
    printf("%-44s %8s %8s %8s %8s\n", "", "128", "256", "512", "1024");
    const int blocks[4] = {128, 256, 512, 1024};
#define ROW(NA, SRC, name) { printf("%-44s", name); for (int b : blocks) printf(" %8.1f", run<NA, SRC>(s, gx, sink, GRID, b, 20000 / NA) / 1e12); printf("\n"); }
    ROW(1, 0, "registers, 1 accumulator")
    ROW(2, 0, "registers, 2 accumulators")
    ROW(4, 0, "registers, 4 accumulators")
    ROW(8, 0, "registers, 8 accumulators")
    ROW(2, 1, "x from shared memory, 2 accumulators")
    ROW(8, 1, "x from shared memory, 8 accumulators")
    ROW(2, 2, "x from global memory (L1), 2 accumulators")
    ROW(8, 2, "x from global memory (L1), 8 accumulators")
    return 0;
}
