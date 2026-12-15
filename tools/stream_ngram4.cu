// The n-gram (per-layer embedding) table of Qwen4 at 4 bits a value, coded on the GPU.
//
// The table is 160,003,584 rows of 128 bf16 values (41 GB), read straight from the checkpoint's shards that
// ngram.txt in a packed directory lists. Every 32 values of a row share one signed fp16 scale d and take 4-bit
// indices into the 16-level non-uniform codebook below (the IQ4_NL levels): value = d * level[index]. The scale is
// the best of 17 candidates by squared error, each refit by least squares on the indices it gives, after which the
// scale is rounded to fp16 and the indices are chosen again against the rounded scale.
//
// Output, a row 72 bytes, rows in table order:
//   bytes 0..7    four fp16 scales (values 0-31, 32-63, 64-95, 96-127)
//   bytes 8..71   64 bytes of indices, value v in byte 8 + v / 2, the low nibble for even v
// 160,003,584 rows make 11.52 GB, against the 40.96 GB of bf16.
//
//   stream_ngram4 <packed dir> <out file> [dequant bf16 out file] [max rows]
//
// With a dequant file the decoded values are also written as bf16 rows, the table's own layout, so that a packed
// directory whose ngram.txt names that file runs the unchanged engine on the 4-bit table (quality measurement).
// Prints the relative RMS error of the whole table and of each 1/16 of it.
//
// Build: nvcc -O3 -std=c++17 -arch=sm_120 -o stream_ngram4.exe tools/stream_ngram4.cu
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

constexpr int D = 128, BLK = 32, NB = D / BLK, ROWB = 2 * NB + D / 2;     // 72 bytes a row
__constant__ float LV[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};

__device__ __forceinline__ float bf2f(uint16_t v) { return __uint_as_float((uint32_t)v << 16); }
__device__ __forceinline__ uint16_t f2bf(float f) {          // round to nearest even
    uint32_t u = __float_as_uint(f); u += 0x7FFF + ((u >> 16) & 1); return (uint16_t)(u >> 16);
}
__device__ __forceinline__ int nearest(float y) {             // index of the level nearest y
    int lo = 0, hi = 15;
    while (hi - lo > 1) { const int m = (lo + hi) >> 1; if (y < LV[m]) hi = m; else lo = m; }
    return (y - LV[lo] <= LV[hi] - y) ? lo : hi;
}
__device__ __forceinline__ float wsum(float v) { for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o); return v; }
__device__ __forceinline__ float wmax(float v) { for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o)); return v; }

// One warp a block of 32 values, lane = value. err2/x2: the sums of squared error and squared value, per 1/16 part.
__global__ void k_code(const uint16_t *in, uint8_t *out, uint16_t *dq, long long rows, long long row0, long long total,
                       double *err2, double *x2) {
    const long long w = (long long)blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    const int lane = threadIdx.x & 31;
    __shared__ float se[8], sx[8];
    float e2 = 0, xx = 0;
    if (w < rows * NB) {
        const long long r = w / NB; const int b = (int)(w % NB);
        const float x = bf2f(in[r * D + b * BLK + lane]);
        const float ax = fabsf(x), amax = wmax(ax);
        // the signed peak: the value whose magnitude is amax (the lowest lane holding it)
        const unsigned who = __ballot_sync(~0u, ax == amax);
        const float peak = __shfl_sync(~0u, x, __ffs(who) - 1);
        float bd = 0; int bi = 8; float be = 3.4e38f;
        if (amax > 0) {
            for (int t = -8; t <= 8; ++t) {
                const float id = (t + LV[0]) / peak;           // the peak maps near level 0 (-127), shifted by t
                const int i = nearest(x * id);
                const float q = LV[i], sxq = wsum(x * q), sqq = wsum(q * q);
                const float d = sqq > 0 ? sxq / sqq : 0.f;
                const float e = wsum((x - d * q) * (x - d * q));
                if (e < be) { be = e; bd = d; }
            }
            bd = __half2float(__float2half_rn(bd));
            bi = bd != 0 ? nearest(x / bd) : 8;
        }
        const float v = bd * LV[bi];
        e2 = (x - v) * (x - v); xx = x * x;
        uint8_t *o = out + r * ROWB;
        if (lane == 0) ((__half *)o)[b] = __float2half_rn(bd);
        const int nib = __shfl_down_sync(~0u, bi, 1);
        if (!(lane & 1)) o[2 * NB + (b * BLK + lane) / 2] = (uint8_t)(bi | (nib << 4));
        if (dq) dq[r * D + b * BLK + lane] = f2bf(v);
    }
    e2 = wsum(e2); xx = wsum(xx);
    if (lane == 0) { se[threadIdx.x / 32] = e2; sx[threadIdx.x / 32] = xx; }
    __syncthreads();
    if (threadIdx.x == 0 && (long long)blockIdx.x * (blockDim.x / 32) < rows * NB) {
        double a = 0, c = 0; for (int i = 0; i < (int)blockDim.x / 32; ++i) { a += se[i]; c += sx[i]; }
        const long long rr = row0 + ((long long)blockIdx.x * (blockDim.x / 32)) / NB;
        const int part = (int)(rr * 16 / total);
        atomicAdd(err2 + part, a); atomicAdd(x2 + part, c);
    }
}

int main(int argc, char **argv) {
    if (argc < 3) { fprintf(stderr, "stream_ngram4 <packed dir> <out file> [dequant bf16 out file] [max rows]\n"); return 1; }
    const std::string dir = argv[1];
    const char *dqname = argc > 3 && strcmp(argv[3], "-") ? argv[3] : nullptr;
    struct Sh { std::string path; unsigned long long off, rows; }; std::vector<Sh> sh; long long total = 0;
    { FILE *f = fopen((dir + "/ngram.txt").c_str(), "r"); if (!f) { fprintf(stderr, "cannot open ngram.txt\n"); return 1; }
      char line[2048];
      while (fgets(line, sizeof line, f)) {
          char *p = strchr(line, '|'); if (!p) continue; *p = 0;
          unsigned long long off, r; int dim; char dt[16];
          if (sscanf(p + 1, "%llu|%llu|%d|%15s", &off, &r, &dim, dt) != 4 || dim != D || strcmp(dt, "BF16")) { fprintf(stderr, "ngram.txt: bad line\n"); return 1; }
          sh.push_back({line, off, r}); total += (long long)r;
      }
      fclose(f); }
    long long limit = argc > 4 ? atoll(argv[4]) : total; if (limit > total) limit = total;
    FILE *fo = fopen(argv[2], "wb"); if (!fo) { fprintf(stderr, "cannot write %s\n", argv[2]); return 1; }
    FILE *fd = dqname ? fopen(dqname, "wb") : nullptr; if (dqname && !fd) { fprintf(stderr, "cannot write %s\n", dqname); return 1; }

    const long long CH = 1 << 22;                              // rows a chunk: 1 GiB of bf16
    uint16_t *hin, *hdq = nullptr; uint8_t *hout;
    CK(cudaHostAlloc(&hin, CH * D * 2, 0)); CK(cudaHostAlloc(&hout, CH * ROWB, 0)); if (fd) CK(cudaHostAlloc(&hdq, CH * D * 2, 0));
    uint16_t *din, *ddq = nullptr; uint8_t *dout; double *derr, *dx2;
    CK(cudaMalloc(&din, CH * D * 2)); CK(cudaMalloc(&dout, CH * ROWB)); if (fd) CK(cudaMalloc(&ddq, CH * D * 2));
    CK(cudaMalloc(&derr, 16 * 8)); CK(cudaMalloc(&dx2, 16 * 8)); CK(cudaMemset(derr, 0, 128)); CK(cudaMemset(dx2, 0, 128));

    long long done = 0;
    for (const Sh &s : sh) {
        if (done >= limit) break;
        FILE *g = fopen(s.path.c_str(), "rb"); if (!g) { fprintf(stderr, "cannot open %s\n", s.path.c_str()); return 1; }
        _fseeki64(g, (long long)s.off, SEEK_SET);
        long long left = std::min<long long>((long long)s.rows, limit - done);
        while (left > 0) {
            const long long n = std::min(left, CH);
            if (fread(hin, 2 * D, (size_t)n, g) != (size_t)n) { fprintf(stderr, "cannot read %s\n", s.path.c_str()); return 1; }
            CK(cudaMemcpy(din, hin, n * D * 2, cudaMemcpyHostToDevice));
            const long long warps = n * NB; const int per = 8;
            k_code<<<(unsigned)((warps + per - 1) / per), per * 32>>>(din, dout, ddq, n, done, limit, derr, dx2);
            CK(cudaGetLastError());
            CK(cudaMemcpy(hout, dout, n * ROWB, cudaMemcpyDeviceToHost));
            if (fwrite(hout, ROWB, (size_t)n, fo) != (size_t)n) { fprintf(stderr, "write failed\n"); return 1; }
            if (fd) { CK(cudaMemcpy(hdq, ddq, n * D * 2, cudaMemcpyDeviceToHost)); if (fwrite(hdq, 2 * D, (size_t)n, fd) != (size_t)n) { fprintf(stderr, "write failed\n"); return 1; } }
            done += n; left -= n;
            fprintf(stderr, "\r%lld / %lld rows", done, limit);
        }
        fclose(g);
    }
    fclose(fo); if (fd) fclose(fd);
    double e[16], x[16], E = 0, X = 0;
    CK(cudaMemcpy(e, derr, 128, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(x, dx2, 128, cudaMemcpyDeviceToHost));
    printf("\nrows %lld, %lld bytes (%.3f bits a value)\n", done, done * ROWB, ROWB * 8.0 / D);
    for (int i = 0; i < 16; ++i) { E += e[i]; X += x[i]; if (x[i] > 0) printf("  part %2d: relative RMS %.4f %%\n", i, 100 * sqrt(e[i] / x[i])); }
    printf("whole table: relative RMS %.4f %%\n", 100 * sqrt(E / X));
    return 0;
}
