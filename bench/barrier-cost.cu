// What a grid-wide barrier costs, against what a kernel launch costs.
//
// A decode step is a chain: every stage reads what the stage before it wrote, and the stages have different shapes -
// a whole-vector rotation in one block, then a product across every multiprocessor. That fan-in is why the stages
// cannot simply be merged: a merged kernel's block cannot know the previous stage finished unless it either
// recomputes that stage (measured: a loss) or waits at a barrier.
//
// So the launch cost measured in graph-node-cost.cu is collectible only if a barrier is cheaper than the node it
// would replace. This measures the barrier, with a cooperative launch and grid.sync(), at the grid sizes a step
// actually uses.
//
// The yardstick is a GRAPH node, not a stream launch. The first version of this file compared against a stream
// launch at about 6 us and made the barrier look like an easy win; the second card pointed out that the engine
// already launches every step from a captured graph, so a stream launch is a cost nobody pays. Both are measured
// here now, and the like-for-like is the graph column: each barrier iteration does one add, so it is compared with
// a graph node that does the same add.
//
// Build on Windows: nvcc -O3 -std=c++17 -arch=sm_120 -rdc=true -Xcompiler /Zc:preprocessor
// cooperative_groups pulls in libcu++, which refuses MSVC's traditional preprocessor and anything before C++17.
#include <cstdio>
#include <cstdlib>
#include <cooperative_groups.h>
#include <cuda_runtime.h>
namespace cg = cooperative_groups;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

__global__ void k_barriers(int n, float *p) {
    cg::grid_group g = cg::this_grid();
    for (int i = 0; i < n; ++i) {
        if (threadIdx.x == 0 && blockIdx.x == 0) *p += 1.0f;   // a little work, so nothing is optimized away
        g.sync();
    }
}
__global__ void k_empty(float *p) { if (threadIdx.x == 0 && blockIdx.x == 0) *p += 1.0f; }

static double timeit(void (*launch)(int, int, int, float *, cudaStream_t), int n, int blocks, int threads, float *p) {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    for (int i = 0; i < 5; ++i) launch(n, blocks, threads, p, s);
    CK(cudaStreamSynchronize(s));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    double best = 1e30;
    for (int r = 0; r < 7; ++r) {
        CK(cudaEventRecord(a, s));
        for (int i = 0; i < 10; ++i) launch(n, blocks, threads, p, s);
        CK(cudaEventRecord(b, s));
        CK(cudaStreamSynchronize(s));
        float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
        if (ms / 10.0 < best) best = ms / 10.0;
    }
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b)); CK(cudaStreamDestroy(s));
    return best * 1e3;
}

static void launch_coop(int n, int blocks, int threads, float *p, cudaStream_t s) {
    void *args[] = {&n, &p};
    CK(cudaLaunchCooperativeKernel((const void *)k_barriers, dim3(blocks), dim3(threads), args, 0, s));
}
static void launch_plain(int n, int blocks, int threads, float *p, cudaStream_t s) {
    for (int i = 0; i < n; ++i) k_empty<<<blocks, threads, 0, s>>>(p);
}

// The same n kernels as one captured graph: what the engine actually pays a step.
static double time_graph(int n, int blocks, int threads, float *p) {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < n; ++i) k_empty<<<blocks, threads, 0, s>>>(p);
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    for (int i = 0; i < 10; ++i) CK(cudaGraphLaunch(ge, s));
    CK(cudaStreamSynchronize(s));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    double best = 1e30;
    for (int r = 0; r < 7; ++r) {
        CK(cudaEventRecord(a, s));
        for (int i = 0; i < 10; ++i) CK(cudaGraphLaunch(ge, s));
        CK(cudaEventRecord(b, s));
        CK(cudaStreamSynchronize(s));
        float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
        if (ms / 10.0 < best) best = ms / 10.0;
    }
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); CK(cudaStreamDestroy(s));
    return best * 1e3;
}

int main(int argc, char **argv) {
    const int n = argc > 1 ? atoi(argv[1]) : 297;
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    int coop = 0; CK(cudaDeviceGetAttribute(&coop, cudaDevAttrCooperativeLaunch, 0));
    printf("%s, %d multiprocessors, cooperative launch: %s\n", pr.name, pr.multiProcessorCount, coop ? "yes" : "no");
    if (!coop) return 1;
    float *p = nullptr; CK(cudaMalloc(&p, 4)); CK(cudaMemset(p, 0, 4));
    printf("\n  %d barriers in one kernel, against %d separate launches on a stream\n\n", n, n);
    printf("  %-28s %11s %11s %11s %11s\n", "grid", "a barrier", "a graph node", "a launch", "barrier vs node");
    for (int blocks : {1, 4, 16, 64, pr.multiProcessorCount, 2 * pr.multiProcessorCount}) {
        int maxb = 0;                                          // a cooperative grid must fit on the card at once
        CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&maxb, (const void *)k_barriers, 256, 0));
        if (blocks > maxb * pr.multiProcessorCount) { printf("  %-28d  does not fit (at most %d blocks)\n", blocks, maxb * pr.multiProcessorCount); continue; }
        const double bar = timeit(launch_coop, n, blocks, 256, p) / n;
        const double gra = time_graph(n, blocks, 256, p) / n;
        const double lau = timeit(launch_plain, n, blocks, 256, p) / n;
        char g[32]; snprintf(g, sizeof g, "%d blocks of 256", blocks);
        printf("  %-28s %8.3f us %8.3f us %8.3f us %11.0f %%\n", g, bar, gra, lau, 100.0 * (bar / gra - 1.0));
    }
    CK(cudaFree(p));
    return 0;
}
