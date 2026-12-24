#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>
#include <cstring>

// Pilot-only mixed layout: scales, wide flags, rank bases, raw, books, selectors, triples.
constexpr int n = 2 * 768 * 4096;
constexpr int groups = n / 32, words = groups / 32;
constexpr int wide = 11776, narrow = groups - wide;
constexpr int raw_start = groups + 6 * words;
constexpr int bytes_in = raw_start + 16 * wide + 256 + narrow / 2 + 12 * narrow;
__device__ __constant__ float levels[16] = {
    0.f,.5f,1.f,1.5f,2.f,3.f,4.f,6.f,-0.f,-.5f,-1.f,-1.5f,-2.f,-3.f,-4.f,-6.f
};

__global__ void unpack_mixed(const unsigned char* src, float* out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = t / 4, lane = t % 4;
    const auto* flags = reinterpret_cast<const unsigned*>(src + groups);
    const auto* bases = reinterpret_cast<const unsigned short*>(flags + words);
    const auto* raw = src + raw_start;
    const unsigned mask = flags[g / 32], bit = 1u << (g % 32);
    const int before = bases[g / 32] + __popc(mask & (bit - 1));
    const int exponent = int(src[g]) - 127;
    if (mask & bit) {
        const auto bits = reinterpret_cast<const unsigned*>(raw)[4 * before + lane];
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            out[8*t+j] = ldexpf(levels[(bits >> (4*j)) & 15],exponent);
    } else {
        const int idx = g - before;
        const auto* books = reinterpret_cast<const __half*>(raw + 16 * wide);
        const auto* selectors = raw + 16 * wide + 256;
        const auto* p = selectors + narrow/2 + 12*idx + 3*lane;
        const unsigned bits = p[0] | (unsigned(p[1]) << 8) | (unsigned(p[2]) << 16);
        const int book = (selectors[idx/2] >> ((idx%2)*4)) & 15;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            out[8*t+j] = ldexpf(__half2float(books[8*book+((bits >> (3*j)) & 7)]),exponent);
    }
}

extern "C" __declspec(dllexport) int decode_mixed(const unsigned char* src, int bytes,
                                                  float* result, int count) {
    static_assert(n % (256*8) == 0);
    if (!src || !result || bytes != bytes_in || count != n) return -1;
    unsigned rank = 0;
    for (int i = 0; i < words; ++i) {
        unsigned mask;
        unsigned short base;
        std::memcpy(&mask,src+groups+4*i,4);
        std::memcpy(&base,src+groups+4*words+2*i,2);
        if (rank != base) return -2;
        while (mask) { mask &= mask-1; ++rank; }
    }
    if (rank != wide) return -2;
    unsigned char* input = nullptr;
    float* output = nullptr;
    cudaError_t rc = cudaMalloc(&input,bytes);
    if (rc == cudaSuccess) rc = cudaMalloc(&output,n*sizeof(float));
    if (rc == cudaSuccess) rc = cudaMemcpy(input,src,bytes,cudaMemcpyHostToDevice);
    if (rc == cudaSuccess) {
        unpack_mixed<<<n/(8*256),256>>>(input,output);
        rc = cudaGetLastError();
    }
    if (rc == cudaSuccess) rc = cudaMemcpy(result,output,n*sizeof(float),cudaMemcpyDeviceToHost);
    if (output) cudaFree(output);
    if (input) cudaFree(input);
    return int(rc);
}
