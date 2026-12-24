#include "m5_stream_mixed.cuh"

__global__ void unpack_mixed(const unsigned char* src, float* out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    unpack8(src,t,out+8*t);
}

extern "C" __declspec(dllexport) int decode_mixed(const unsigned char* src, int bytes,
                                                  float* result, int count) {
    static_assert(n % (256*8) == 0);
    if (!src || !result || bytes != bytes_in || count != n) return -1;
    if (validate_ranks(src)) return -2;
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
