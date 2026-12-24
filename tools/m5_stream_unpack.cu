#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cmath>

// MSP1 mode 3, all blocks narrow. One thread unpacks eight adjacent symbols.
constexpr int n = 2 * 768 * 4096;
constexpr int groups = n / 32;
constexpr int payload = 256 + groups / 2 + n * 3 / 8;

__global__ void unpack(const unsigned char* scales, const unsigned char* data, float* out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    const int g = t / 4;
    const auto* books = reinterpret_cast<const __half*>(data);
    const auto* selectors = data + 256;
    const auto* p = selectors + groups / 2 + 3 * t;
    unsigned bits = p[0] | (unsigned(p[1]) << 8) | (unsigned(p[2]) << 16);
    const int book = (selectors[g / 2] >> ((g & 1) * 4)) & 15;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        float v = __half2float(books[book * 8 + ((bits >> (j * 3)) & 7)]);
        out[8 * t + j] = ldexpf(v, int(scales[g]) - 127);
    }
}

extern "C" __declspec(dllexport) int decode_msp1(const unsigned char* src, int bytes,
                                                 float* result, int count) {
    static_assert(n % (256*8) == 0);
    if (!src || !result || bytes != groups + payload || count != n) return -1;
    unsigned char* input = nullptr;
    float* output = nullptr;
    cudaError_t rc = cudaMalloc(&input, bytes);
    if (rc == cudaSuccess) rc = cudaMalloc(&output, n*sizeof(float));
    if (rc == cudaSuccess) rc = cudaMemcpy(input,src,bytes,cudaMemcpyHostToDevice);
    if (rc == cudaSuccess) {
        unpack<<<n/(8*256),256>>>(input,input+groups,output);
        rc = cudaGetLastError();
    }
    if (rc == cudaSuccess) rc = cudaMemcpy(result,output,n*sizeof(float),cudaMemcpyDeviceToHost);
    if (output) cudaFree(output);
    if (input) cudaFree(input);
    return int(rc);
}
