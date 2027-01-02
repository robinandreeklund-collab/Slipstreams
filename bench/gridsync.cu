// Probe: what does a stage boundary cost inside one kernel, against a kernel launch inside a captured graph?
//
// The Qwen4 step is a serial chain of about 900 small kernels; one stream spends its time in that chain, not in the
// arithmetic. Two ways to cross a stage boundary are timed here with the same trivial stage (every block adds one to
// its slice of a buffer, so a missing barrier shows as a wrong sum):
//   graph:  N kernels of `blocks` blocks captured in one graph
//   grid:   one cooperative kernel with N grid-wide barriers (cooperative_groups::grid_group::sync)
//   spin:   one ordinary kernel with N barriers built on one atomic counter per stage (all blocks must be resident)
//
//   gridsync.exe [stages 1024]
#include <cooperative_groups.h>
#include <cuda_runtime.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
namespace cg = cooperative_groups;
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "CUDA error: %s (line %d)\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

__global__ void k_stage(int *buf) { buf[blockIdx.x * 256 + threadIdx.x] += 1; }

__global__ void k_grid(int *buf, int stages) {
    cg::grid_group g = cg::this_grid();
    for (int s = 0; s < stages; ++s) { buf[blockIdx.x * 256 + threadIdx.x] += 1; g.sync(); }
}

// Barrier on one counter per stage: a block adds one when its stage is done and waits until all blocks have.
__global__ void k_spin(int *buf, volatile int *count, int stages) {
    for (int s = 0; s < stages; ++s) {
        buf[blockIdx.x * 256 + threadIdx.x] += 1;
        __syncthreads();
        if (threadIdx.x == 0) { atomicAdd((int *)&count[s], 1); while (count[s] < (int)gridDim.x) {} }
        __syncthreads();
    }
}

template <class Fn> static double best_us(Fn fn, cudaStream_t st) {
    double best = 1e30;
    for (int r = 0; r < 20; ++r) {
        CK(cudaStreamSynchronize(st));
        const auto a = std::chrono::steady_clock::now();
        fn();
        CK(cudaStreamSynchronize(st));
        best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - a).count());
    }
    return best;
}

int main(int argc, char **argv) {
    const int stages = argc > 1 ? atoi(argv[1]) : 1024;
    cudaStream_t st; CK(cudaStreamCreate(&st));
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    int per_sm = 0; CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, k_grid, 256, 0));
    printf("%s: %d multiprocessors, %d resident blocks of 256 threads each; %d stages\n", p.name, p.multiProcessorCount, per_sm, stages);
    int *buf, *count; CK(cudaMalloc(&buf, 4096 * 256 * 4)); CK(cudaMalloc(&count, (size_t)stages * 4));
    printf("%8s %14s %14s %14s   (us per stage boundary)\n", "blocks", "graph", "grid.sync", "spin");
    for (int blocks : {1, 8, 64, 170, 340, 680, 1360}) {
        if (blocks > p.multiProcessorCount * per_sm) break;
        // empty-launch baselines, so that a boundary's cost is what is left
        const double g0 = best_us([&] { k_stage<<<blocks, 256, 0, st>>>(buf); }, st);
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
        for (int s = 0; s < stages; ++s) k_stage<<<blocks, 256, 0, st>>>(buf);
        CK(cudaStreamEndCapture(st, &g)); CK(cudaGraphInstantiate(&ge, g, 0));
        CK(cudaMemset(buf, 0, 4096 * 256 * 4));
        const double tg = best_us([&] { CK(cudaGraphLaunch(ge, st)); }, st);
        void *args[] = {&buf, (void *)&stages};
        const double tc = best_us([&] { CK(cudaLaunchCooperativeKernel((void *)k_grid, dim3(blocks), dim3(256), args, 0, st)); }, st);
        const double ts = best_us([&] { CK(cudaMemsetAsync(count, 0, (size_t)stages * 4, st)); k_spin<<<blocks, 256, 0, st>>>(buf, count, stages); }, st);
        std::vector<int> h(blocks * 256); CK(cudaMemcpy(h.data(), buf, h.size() * 4, cudaMemcpyDeviceToHost));
        long long sum = 0; for (int v : h) sum += v;
        const long long want = (long long)blocks * 256 * stages * 60;       // 20 runs of each of the three
        printf("%8d %14.2f %14.2f %14.2f   %s (one launch %.0f us)\n", blocks, tg / stages, tc / stages, ts / stages, sum == want ? "sums ok" : "SUMS WRONG", g0);
        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g));
    }
    return 0;
}
