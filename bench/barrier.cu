// What a barrier across the grid costs against what a kernel boundary costs. The question behind it: a step of the
// engine is about 160 kernels, half of them input stages that run on one or two blocks and cost 2.7 to 5.5 us each
// in latency, and the products between them read weights at the card's floor. If the stages were inside the product
// kernels - one block computing the stage while every other block loads its weights, then a barrier - the stage's
// latency would hide under a load that happens anyway. That is only worth building if a barrier is cheaper than the
// boundary it replaces. This measures both, with nothing else in the way.
//
// build: nvcc -O3 -std=c++17 -arch=sm_120 -o bench\barrier.exe bench\barrier.cu
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <cuda_runtime.h>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

__device__ unsigned g_cnt[256];

// Arrive and wait: every block adds one, every block waits until all have. One thread a block touches the counter.
__device__ __forceinline__ void grid_barrier(int slot, int nblocks) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(&g_cnt[slot], 1u);
        volatile unsigned *c = &g_cnt[slot];
        // Waiting without backing off means every block hammers one line in L2, which takes bandwidth from the loads
        // the other blocks are making - the thing the barrier is supposed to let run. __nanosleep spaces the polls.
        for (int spin = 0; *c < (unsigned)nblocks; ++spin) __nanosleep(spin < 4 ? 32 : 256);
    }
    __syncthreads();
}

// The work a product's block does first: ask for 16 bytes of weights. The work a stage does: read 2,048 floats,
// reduce them, write the result - the shape of k_prep_norm.
__device__ __forceinline__ float stage(const float *x, float *out, float *red) {
    float s = 0;
    for (int i = threadIdx.x; i < 2048; i += blockDim.x) s += x[i] * x[i];
    red[threadIdx.x & 31] = s;
    __syncthreads();
    if (threadIdx.x == 0) { float t = 0; for (int i = 0; i < 32; ++i) t += red[i]; *out = t; }
    __syncthreads();
    return *out;
}

// A product's block reads its slice of the matrix: LD 16-byte loads a thread, which is what takes the microseconds.
__device__ __forceinline__ unsigned load_tile(const uint4 *w, int ld) {
    unsigned acc = 0;
    for (int i = 0; i < ld; ++i) { const uint4 v = w[(size_t)i * 256 + threadIdx.x]; acc += v.x + v.y + v.z + v.w; }
    return acc;
}
__global__ void k_stage_only(const float *x, float *out) { __shared__ float red[32]; stage(x, out + 1, red); }
__global__ void k_load_only(const uint4 *w, float *out, int ld, int nt, int r, int nblocks) {
    const unsigned acc = load_tile(w + (size_t)(((size_t)blockIdx.x + (size_t)r * nblocks) % nt) * 256 * ld, ld);
    if (threadIdx.x == 0) out[2 + blockIdx.x] = (float)acc;                // written always, so no load is dropped
}
__global__ void k_boundary(const float *w, const float *x, float *out, int do_stage) {
    __shared__ float red[32];
    const uint4 v = ((const uint4 *)w)[blockIdx.x * 32 + (threadIdx.x & 31)];
    if (do_stage && blockIdx.x == 0) stage(x, out + 1, red);
    if (threadIdx.x == 0 && v.x == 0xffffffffu) out[2 + blockIdx.x] = 1;   // never true: keeps the load
}
// The two arrangements, with a real tile read: today's (a stage of its own, then the product) against one kernel
// where block 0 computes the stage while every block reads its tile, and a barrier closes it.
__global__ void k_split_stage(const float *x, float *out) { __shared__ float red[32]; stage(x, out + 1, red); }
__global__ void k_one(const uint4 *w, const float *x, float *out, int ld, int nblocks, int reps, int do_stage, int nt) {
    __shared__ float red[32];
    for (int r = 0; r < reps; ++r) {
        if (do_stage && blockIdx.x == 0) stage(x, out + 1, red);
        const unsigned acc = load_tile(w + (size_t)(((size_t)blockIdx.x + (size_t)r * nblocks) % nt) * 256 * ld, ld);
        if (threadIdx.x == 0) out[2 + blockIdx.x] = (float)acc;
        grid_barrier(r & 255, nblocks);
    }
}

__global__ void k_barriers(const float *w, const float *x, float *out, int reps, int nblocks, int do_stage) {
    __shared__ float red[32];
    for (int r = 0; r < reps; ++r) {
        const uint4 v = ((const uint4 *)w)[(blockIdx.x * 32 + (threadIdx.x & 31)) + r * 4096];
        if (do_stage && blockIdx.x == 0) stage(x, out + 1, red);
        if (threadIdx.x == 0 && v.x == 0xffffffffu) out[2 + blockIdx.x] = 1;
        grid_barrier(r & 255, nblocks);
        if (threadIdx.x == 0 && (r & 255) == 255) { }                      // slots are reused after 256 barriers
        if ((r & 255) == 255) { if (threadIdx.x == 0) g_cnt[0] = g_cnt[0]; }
    }
}

int main(int argc, char **argv) {
    const int reps = argc > 1 ? atoi(argv[1]) : 200;
    float *w, *x, *out;
    CK(cudaMalloc(&w, (size_t)1 << 29)); CK(cudaMalloc(&x, 2048 * 4)); CK(cudaMalloc(&out, 4096 * 4));
    CK(cudaMemset(w, 0, (size_t)1 << 29)); CK(cudaMemset(x, 0, 2048 * 4)); CK(cudaMemset(out, 0, 4096 * 4));
    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    printf("%-46s %10s %10s\n", "", "us total", "us each");
    for (int nb : {32, 64, 128, 170}) {
        for (int st : {0, 1}) {
            // A: reps separate launches in a graph, the way the engine launches
            cudaGraph_t g; cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
            for (int r = 0; r < reps; ++r) k_boundary<<<nb, 256, 0, s>>>(w + (size_t)r * 4096, x, out, st);
            CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
            double best_a = 1e9;
            for (int it = 0; it < 5; ++it) {
                CK(cudaEventRecord(a, s)); CK(cudaGraphLaunch(ge, s)); CK(cudaEventRecord(b, s)); CK(cudaStreamSynchronize(s));
                float ms; CK(cudaEventElapsedTime(&ms, a, b)); if (ms * 1e3 < best_a) best_a = ms * 1e3;
            }
            CK(cudaGraphExecDestroy(ge));
            // B: one kernel, the same work, a barrier across the grid between repetitions
            double best_b = 1e9;
            for (int it = 0; it < 5; ++it) {
                CK(cudaMemset(out, 0, 4096 * 4));
                CK(cudaMemcpyToSymbol(g_cnt, std::vector<unsigned>(256, 0).data(), 256 * 4));
                CK(cudaEventRecord(a, s)); k_barriers<<<nb, 256, 0, s>>>(w, x, out, reps < 256 ? reps : 255, nb, st);
                CK(cudaEventRecord(b, s)); CK(cudaStreamSynchronize(s));
                float ms; CK(cudaEventElapsedTime(&ms, a, b)); if (ms * 1e3 < best_b) best_b = ms * 1e3;
            }
            const int rb = reps < 256 ? reps : 255;
            printf("%3d blocks, stage %d: kernel boundary        %10.1f %10.3f\n", nb, st, best_a, best_a / reps);
            printf("%3d blocks, stage %d: barrier in one kernel   %10.1f %10.3f\n", nb, st, best_b, best_b / rb);
        }
    }
    // The decisive pair: a stage of 2,048 floats and a tile read of ld x 16 bytes a thread, as the engine does it
    // (a stage kernel, then the product) and as one kernel would (the stage under the read, then a barrier).
    printf("\n%-56s %9s %9s %9s\n", "tile read a block", "stage+load", "one kernel", "saved");
    for (int ld : {4, 16, 64, 256}) {
        for (int nb : {32, 64, 128}) {
            const int rb = 64, nt = (int)(((size_t)1 << 29) / (256ull * ld * 16));   // tiles that fit in the buffer
            cudaGraph_t g; cudaGraphExec_t ge;
            CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
            for (int r = 0; r < rb; ++r) { k_split_stage<<<1, 256, 0, s>>>(x, out); k_load_only<<<nb, 256, 0, s>>>((const uint4 *)w, out, ld, nt, r, nb); }
            CK(cudaStreamEndCapture(s, &g)); CK(cudaGraphInstantiate(&ge, g, 0)); CK(cudaGraphDestroy(g));
            double ba = 1e9, bb = 1e9;
            for (int it = 0; it < 5; ++it) {
                CK(cudaEventRecord(a, s)); CK(cudaGraphLaunch(ge, s)); CK(cudaEventRecord(b, s)); CK(cudaStreamSynchronize(s));
                float ms; CK(cudaEventElapsedTime(&ms, a, b)); if (ms * 1e3 < ba) ba = ms * 1e3;
            }
            CK(cudaGraphExecDestroy(ge));
            for (int it = 0; it < 5; ++it) {
                CK(cudaMemcpyToSymbol(g_cnt, std::vector<unsigned>(256, 0).data(), 256 * 4));
                CK(cudaEventRecord(a, s)); k_one<<<nb, 256, 0, s>>>((const uint4 *)w, x, out, ld, nb, rb, 1, nt);
                CK(cudaEventRecord(b, s)); CK(cudaStreamSynchronize(s));
                float ms; CK(cudaEventElapsedTime(&ms, a, b)); if (ms * 1e3 < bb) bb = ms * 1e3;
            }
            const double gb = (double)nb * ld * 256 * 16 / 1e9;          // bytes a repetition
            printf("%3d x 16 B a thread (%4d KB a block), %3d blocks: %8.3f %8.3f %+8.3f us   %6.0f / %6.0f GB/s\n",
                   ld, ld * 4, nb, ba / rb, bb / rb, ba / rb - bb / rb, gb / (ba / rb) * 1e6, gb / (bb / rb) * 1e6);
        }
    }
    return 0;
}
