// Phase 4 groundwork: how fast is the quantized matrix product when several streams share one read of the weights?
//   scalar: the engine's arithmetic (nibble in the mantissa, fma), 4 rows x 8 streams per thread.
//   tensor: bf16 tensor cores (mma m16n8k16, fp32 accumulators). The A fragment is built straight from the
//           packed nibbles with shifts and masks: the bf16 word 0x4180 | n << 3 is exactly 16 + n, so a product
//           sum comes out as 16 * sum(x) + sum(n * x), and the group sum of x is already needed for the bias.
// A block holds x for at most 16 streams (64 KB of shared memory; 128 KB is refused), so more streams means more
// blocks reading the same weights from L2.
// Checks the tensor result against the CPU, then measures stream-weights per second on a hot (L2) weight buffer.
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>
#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA error %s line %d\n", cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)

const int K = 2048;

__device__ __forceinline__ void mma_bf16(float *c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    float d0, d1, d2, d3;
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};"
                 : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
    c[0] = d0; c[1] = d1; c[2] = d2; c[3] = d3;
}
// Two nibbles (one byte) -> two bf16 values 16 + n.
__device__ __forceinline__ uint32_t frag(uint32_t word, int t) {
    const uint32_t b = (word >> (8 * t)) & 0xffu;
    return 0x41804180u | ((b & 15u) << 3) | ((b >> 4) << 19);
}

// One warp: 16 rows x NS * 8 streams over all of K. W is [K/8][N] (8 nibbles per word, low nibble first),
// xg is [streams][K] bf16 bits. out: [rows][streams], sum over all groups of (D - 16 * group sum).
template <int NS>
__global__ void k_tc(const uint32_t *W, int N, const uint16_t *xg, const float *gsum, float *out, int passes, int check) {
    extern __shared__ uint16_t xs[];
    for (int i = threadIdx.x; i < NS * 8 * K / 2; i += blockDim.x) ((uint32_t *)xs)[i] = ((const uint32_t *)xg)[i];
    __syncthreads();
    const int lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3, warp = threadIdx.x >> 5;
    const int row0 = ((blockIdx.x * (blockDim.x / 32) + warp) * 16) % N;
    float tot[NS][4] = {};
    for (int p = 0; p < passes; ++p) {
        for (int grp = 0; grp < K / 64; ++grp) {
            float c[NS][4] = {};
            #pragma unroll
            for (int tile = 0; tile < 4; ++tile) {
                const int j = grp * 8 + tile * 2;
                const uint32_t a0 = frag(W[(size_t)j * N + row0 + g], t), a1 = frag(W[(size_t)j * N + row0 + g + 8], t);
                const uint32_t a2 = frag(W[(size_t)(j + 1) * N + row0 + g], t), a3 = frag(W[(size_t)(j + 1) * N + row0 + g + 8], t);
                #pragma unroll
                for (int s = 0; s < NS; ++s) {
                    const uint16_t *xp = xs + (size_t)(s * 8 + g) * K + grp * 64 + tile * 16 + 2 * t;
                    mma_bf16(c[s], a0, a1, a2, a3, *(const uint32_t *)xp, *(const uint32_t *)(xp + 8));
                }
            }
            #pragma unroll
            for (int s = 0; s < NS; ++s) {                   // c0, c1: row g, streams 2t, 2t+1; c2, c3: row g + 8
                const float g0 = gsum[(s * 8 + 2 * t) * (K / 64) + grp], g1 = gsum[(s * 8 + 2 * t + 1) * (K / 64) + grp];
                tot[s][0] += c[s][0] - 16.0f * g0; tot[s][1] += c[s][1] - 16.0f * g1;
                tot[s][2] += c[s][2] - 16.0f * g0; tot[s][3] += c[s][3] - 16.0f * g1;
            }
        }
    }
    if (check) {
        #pragma unroll
        for (int s = 0; s < NS; ++s) {
            out[(row0 + g) * (NS * 8) + s * 8 + 2 * t] = tot[s][0]; out[(row0 + g) * (NS * 8) + s * 8 + 2 * t + 1] = tot[s][1];
            out[(row0 + g + 8) * (NS * 8) + s * 8 + 2 * t] = tot[s][2]; out[(row0 + g + 8) * (NS * 8) + s * 8 + 2 * t + 1] = tot[s][3];
        }
    } else if (lane == 0) out[blockIdx.x * 32 + warp] = tot[0][0];
}

#define NIP(v, m) (__uint_as_float(((v) & (m)) | 0x4b000000u) - 8388608.0f)
// The engine's arithmetic: a thread owns 4 rows (one 16-byte load per 8 columns) and SB streams.
template <int SB>
__global__ void k_sc(const uint32_t *W, int N, const float *xg, float *out, int passes) {
    extern __shared__ float xf[];                            // [K][SB], scaled by 16^-(k mod 4)
    for (int i = threadIdx.x; i < K * SB; i += blockDim.x) xf[i] = xg[i];
    __syncthreads();
    const int n = (int)(((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 4 % N);
    float acc[4][SB] = {};
    for (int p = 0; p < passes; ++p) {
        for (int j = 0; j < K / 8; ++j) {
            const uint4 q = *(const uint4 *)(W + (size_t)j * N + n);
            const uint32_t wr[4] = {q.x, q.y, q.z, q.w};
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t u = wr[r], uh = u >> 16;
                const float v[8] = {NIP(u, 0xfu), NIP(u, 0xf0u), NIP(u, 0xf00u), NIP(u, 0xf000u), NIP(uh, 0xfu), NIP(uh, 0xf0u), NIP(uh, 0xf00u), NIP(uh, 0xf000u)};
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float *xx = xf + (j * 8 + k) * SB;
                    #pragma unroll
                    for (int s = 0; s < SB; ++s) acc[r][s] = fmaf(v[k], xx[s], acc[r][s]);
                }
            }
        }
    }
    float tot = 0;
    #pragma unroll
    for (int r = 0; r < 4; ++r) for (int s = 0; s < SB; ++s) tot += acc[r][s];
    if (threadIdx.x == 0) out[blockIdx.x] = tot;
}

static float bf16(float v) { uint32_t u; memcpy(&u, &v, 4); u = (u + 0x7fffu + ((u >> 16) & 1u)) & 0xffff0000u; memcpy(&v, &u, 4); return v; }

int main() {
    cudaStream_t s; CK(cudaStreamCreate(&s));
    const int N = 170 * 16 * 16, STREAMS = 32;
    std::vector<uint32_t> hw((size_t)K / 8 * N);
    uint32_t seed = 12345;
    auto rnd = [&]() { seed = seed * 1664525u + 1013904223u; return seed; };
    for (auto &v : hw) v = rnd() ^ (rnd() >> 11);
    std::vector<float> hx((size_t)STREAMS * K);
    for (auto &v : hx) v = bf16(((int)(rnd() >> 8) % 20001 - 10000) / 4000.0f);
    std::vector<uint16_t> hxb(hx.size());
    for (size_t i = 0; i < hx.size(); ++i) { uint32_t u; memcpy(&u, &hx[i], 4); hxb[i] = (uint16_t)(u >> 16); }
    std::vector<float> hgs((size_t)STREAMS * (K / 64));
    for (int st = 0; st < STREAMS; ++st) for (int g = 0; g < K / 64; ++g) { float a = 0; for (int i = 0; i < 64; ++i) a += hx[(size_t)st * K + g * 64 + i]; hgs[st * (K / 64) + g] = a; }
    std::vector<float> hxf((size_t)K * 16);                  // scalar layout [K][16 streams], scaled
    for (int k = 0; k < K; ++k) for (int st = 0; st < 16; ++st) hxf[(size_t)k * 16 + st] = hx[(size_t)st * K + k] * powf(16.0f, -(float)(k & 3));
    uint32_t *W; uint16_t *xb; float *gs, *xf, *out;
    CK(cudaMalloc(&W, hw.size() * 4)); CK(cudaMalloc(&xb, hxb.size() * 2)); CK(cudaMalloc(&gs, hgs.size() * 4));
    CK(cudaMalloc(&xf, hxf.size() * 4)); CK(cudaMalloc(&out, (size_t)N * STREAMS * 4));
    CK(cudaMemcpy(W, hw.data(), hw.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(xb, hxb.data(), hxb.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(gs, hgs.data(), hgs.size() * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(xf, hxf.data(), hxf.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaFuncSetAttribute(k_tc<1>, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * K * 2));
    CK(cudaFuncSetAttribute(k_tc<2>, cudaFuncAttributeMaxDynamicSharedMemorySize, 16 * K * 2));
    CK(cudaFuncSetAttribute(k_sc<8>, cudaFuncAttributeMaxDynamicSharedMemorySize, K * 8 * 4));
    CK(cudaFuncSetAttribute(k_sc<4>, cudaFuncAttributeMaxDynamicSharedMemorySize, K * 4 * 4));

    // Correctness: 64 rows, 16 streams, one pass, against float64 on the CPU.
    {
        k_tc<2><<<1, 128, 16 * K * 2, s>>>(W, N, xb, gs, out, 1, 1);
        cudaError_t e = cudaStreamSynchronize(s);
        if (e != cudaSuccess) { printf("bf16 mma failed to run: %s\n", cudaGetErrorString(e)); return 1; }
        std::vector<float> got(64 * 16); CK(cudaMemcpy(got.data(), out, got.size() * 4, cudaMemcpyDeviceToHost));
        double worst = 0, scale = 0; float worst32 = 0;
        for (int r = 0; r < 64; ++r) for (int st = 0; st < 16; ++st) {
            double exact = 0; float plain = 0;
            for (int k = 0; k < K; ++k) { const int nib = (hw[(size_t)(k / 8) * N + r] >> (4 * (k % 8))) & 15; exact += (double)nib * hx[(size_t)st * K + k]; plain += (float)nib * hx[(size_t)st * K + k]; }
            worst = std::max(worst, fabs(got[r * 16 + st] - exact)); worst32 = std::max(worst32, (float)fabs(plain - exact)); scale = std::max(scale, fabs(exact));
        }
        printf("tensor result vs float64: max abs error %.3g (largest value %.1f); plain fp32 loop on the CPU: %.3g\n", worst, scale, (double)worst32);
    }
    const auto run = [&](const char *name, auto launch, double weights_per_pass, int passes) {
        std::vector<double> t;
        for (int k = 0; k < 5; ++k) {
            auto a = std::chrono::steady_clock::now();
            launch(passes);
            CK(cudaStreamSynchronize(s));
            t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - a).count());
        }
        std::sort(t.begin(), t.end());
        const double rate = weights_per_pass * passes / t[2];
        // 2.12e9 weights per stream and step (1,059 MB of nibbles)
        printf("%-44s %8.1f e12 stream-weights/s\n", name, rate / 1e12);
        return rate;
    };
    printf("\n%-44s %s\n", "170 blocks, hot weights (45 MB)", "rate");
    for (int warps : {4, 8, 16, 32}) {
        char nm[96];
        snprintf(nm, sizeof nm, "tensor, 8 streams,  %2d warps per block", warps);
        run(nm, [&](int p) { k_tc<1><<<170, warps * 32, 8 * K * 2, s>>>(W, N, xb, gs, out, p, 0); }, 170.0 * warps * 16 * K * 8, 40);
        snprintf(nm, sizeof nm, "tensor, 16 streams, %2d warps per block", warps);
        run(nm, [&](int p) { k_tc<2><<<170, warps * 32, 16 * K * 2, s>>>(W, N, xb, gs, out, p, 0); }, 170.0 * warps * 16 * K * 16, 40);
    }
    for (int threads : {128, 256, 512}) {
        char nm[96];
        snprintf(nm, sizeof nm, "scalar, 4 streams per thread, %4d threads", threads);
        run(nm, [&](int p) { k_sc<4><<<170, threads, K * 4 * 4, s>>>(W, N, xf, out, p); }, 170.0 * threads * 4 * K * 4, 40);
        snprintf(nm, sizeof nm, "scalar, 8 streams per thread, %4d threads", threads);
        run(nm, [&](int p) { k_sc<8><<<170, threads, K * 8 * 4, s>>>(W, N, xf, out, p); }, 170.0 * threads * 4 * K * 8, 40);
    }
    printf("\nFor scale: one step reads 2.12e9 weights per stream; 64 streams x 12,120 tok/s needs 25.7e12 stream-weights/s,\n"
           "the scalar single-stream ceiling is 13.2e12 weights/s (bench/results/alu-ceiling.txt).\n");
    return 0;
}
