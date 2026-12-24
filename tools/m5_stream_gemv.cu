#include "m5_stream_mixed.cuh"

// Independent W1 and W2 projections. Each warp consumes one row in registers.
template<int cols,int offset>
__global__ void mixed_mv(const unsigned char* src,const float* x,float* y) {
    const int lane = threadIdx.x % 32;
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    float sum = 0.f;
    #pragma unroll 1
    for (int k = lane*8; k < cols; k += 256) {
        float w[8];
        unpack8(src,(offset+row*cols+k)/8,w);
        #pragma unroll
        for (int j=0; j<8; ++j) sum = fmaf(w[j],x[k+j],sum);
    }
    #pragma unroll
    for (int delta=16; delta; delta/=2) sum += __shfl_down_sync(0xffffffff,sum,delta);
    if (!lane) y[row] = sum;
}

extern "C" __declspec(dllexport) int project_mixed(const unsigned char* src,int bytes,
        const float* x,int cols,float* y,int rows) {
    if (!src || !x || !y || bytes!=bytes_in ||
        !((cols==768 && rows==4096) || (cols==4096 && rows==768))) return -1;
    if (validate_ranks(src)) return -2;
    unsigned char* buf = nullptr;
    cudaError_t rc = cudaMalloc(&buf,bytes+(cols+rows)*sizeof(float));
    if (rc!=cudaSuccess) return int(rc);
    auto* input = reinterpret_cast<float*>(buf+bytes);
    auto* output = input+cols;
    rc = cudaMemcpy(buf,src,bytes,cudaMemcpyHostToDevice);
    if (rc==cudaSuccess) rc = cudaMemcpy(input,x,cols*sizeof(float),cudaMemcpyHostToDevice);
    if (rc==cudaSuccess) {
        if (cols==768) mixed_mv<768,0><<<rows/8,256>>>(buf,input,output);
        else mixed_mv<4096,n/2><<<rows/8,256>>>(buf,input,output);
        rc = cudaGetLastError();
    }
    if (rc==cudaSuccess) rc = cudaMemcpy(y,output,rows*sizeof(float),cudaMemcpyDeviceToHost);
    cudaFree(buf);
    return int(rc);
}
