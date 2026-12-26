// What a node in a captured graph costs on this card, with nothing in it.
//
// A decoding step of the engine is 297 kernels at one stream, and about 460 us of the step is fixed - it does not
// move when the weights get smaller. If a graph node costs a microsecond and a half, the launches alone are a third
// of the step and the case for fewer, larger kernels is made by arithmetic. If a node costs a tenth of that, the
// launch count is a red herring and the fixed time is somewhere else. The engine cannot answer this: its kernels do
// work. An empty kernel can.
//
// Three shapes, because the step contains all three: one block (the input stages, a whole-vector rotation that
// cannot be split), a block per multiprocessor (the products), and four blocks (the small stages).
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

__global__ void k_nothing() {}
__global__ void k_touch(float *p) { if (threadIdx.x == 0 && blockIdx.x == 0) *p += 1.0f; }

static double run(int nodes, int blocks, int threads, float *p, bool touch) {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    cudaGraph_t g; cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int i = 0; i < nodes; ++i) {
        if (touch) k_touch<<<blocks, threads, 0, s>>>(p);
        else k_nothing<<<blocks, threads, 0, s>>>();
    }
    CK(cudaStreamEndCapture(s, &g));
    CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
    for (int i = 0; i < 20; ++i) CK(cudaGraphLaunch(ge, s));   // warm: the first launch of anything is slow
    CK(cudaStreamSynchronize(s));
    cudaEvent_t a, b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    double best = 1e30;
    for (int r = 0; r < 7; ++r) {
        CK(cudaEventRecord(a, s));
        for (int i = 0; i < 20; ++i) CK(cudaGraphLaunch(ge, s));
        CK(cudaEventRecord(b, s));
        CK(cudaStreamSynchronize(s));
        float ms = 0; CK(cudaEventElapsedTime(&ms, a, b));
        if (ms / 20.0 < best) best = ms / 20.0;
    }
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b));
    CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); CK(cudaStreamDestroy(s));
    return best * 1e3;                                        // microseconds for the whole graph
}

int main(int argc, char **argv) {
    const int nodes = argc > 1 ? atoi(argv[1]) : 297;
    cudaDeviceProp pr; CK(cudaGetDeviceProperties(&pr, 0));
    float *p = nullptr; CK(cudaMalloc(&p, 4)); CK(cudaMemset(p, 0, 4));
    printf("%s, %d multiprocessors, a graph of %d nodes\n\n", pr.name, pr.multiProcessorCount, nodes);
    printf("  %-34s %10s %12s\n", "shape of each node", "the graph", "a node");
    struct { const char *name; int blocks, threads; bool touch; } cases[] = {
        {"empty, 1 block of 512", 1, 512, false},
        {"empty, 1 block of 128", 1, 128, false},
        {"empty, a block per multiprocessor", pr.multiProcessorCount, 256, false},
        {"empty, 4 blocks of 512", 4, 512, false},
        {"one add, 1 block of 512", 1, 512, true},
        {"one add, a block per multiprocessor", pr.multiProcessorCount, 256, true},
    };
    for (auto &c : cases) {
        const double us = run(nodes, c.blocks, c.threads, p, c.touch);
        printf("  %-34s %8.1f us %10.3f us\n", c.name, us, us / nodes);
    }
    // How the cost scales with the node count: is it a per-node cost or a per-graph one?
    printf("\n  %-34s %10s %12s\n", "nodes, empty 1 block of 512", "the graph", "a node");
    for (int n : {1, 8, 32, 64, 128, 297, 512, 1024}) {
        const double us = run(n, 1, 512, p, false);
        printf("  %-34d %8.1f us %10.3f us\n", n, us, us / n);
    }
    // The same total work, cut into graphs of different lengths. A node cost half a microsecond in a short graph and
    // twice that in a long one above - if that is the graph's length rather than the measurement, then a step could
    // be launched as several shorter graphs for nothing, without touching a single kernel.
    printf("\n  1024 empty nodes in all, 1 block of 512, cut into graphs of\n\n");
    printf("  %-28s %12s %12s\n", "graph length", "all of it", "a node");
    for (int len : {16, 32, 64, 128, 256, 512, 1024}) {
        const int reps = 1024 / len;
        cudaStream_t s; CK(cudaStreamCreate(&s));
        cudaGraph_t g; cudaGraphExec_t ge;
        CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
        for (int i = 0; i < len; ++i) k_nothing<<<1, 512, 0, s>>>();
        CK(cudaStreamEndCapture(s, &g));
        CK(cudaGraphInstantiate(&ge, g, nullptr, nullptr, 0));
        for (int i = 0; i < 20 * reps; ++i) CK(cudaGraphLaunch(ge, s));
        CK(cudaStreamSynchronize(s));
        cudaEvent_t a2, b2; CK(cudaEventCreate(&a2)); CK(cudaEventCreate(&b2));
        double best = 1e30;
        for (int r = 0; r < 7; ++r) {
            CK(cudaEventRecord(a2, s));
            for (int i = 0; i < 10 * reps; ++i) CK(cudaGraphLaunch(ge, s));
            CK(cudaEventRecord(b2, s));
            CK(cudaStreamSynchronize(s));
            float ms = 0; CK(cudaEventElapsedTime(&ms, a2, b2));
            if (ms / 10.0 < best) best = ms / 10.0;            // one round = 1024 nodes, however it is cut
        }
        printf("  %-28d %9.1f us %9.3f us\n", len, best * 1e3, best * 1e3 / 1024);
        CK(cudaEventDestroy(a2)); CK(cudaEventDestroy(b2));
        CK(cudaGraphExecDestroy(ge)); CK(cudaGraphDestroy(g)); CK(cudaStreamDestroy(s));
    }
    CK(cudaFree(p));
    return 0;
}
