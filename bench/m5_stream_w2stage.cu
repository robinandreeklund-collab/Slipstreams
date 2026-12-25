#include <cuda_runtime.h>
// 4096x768 nibbles per matrix, 1 scale per 32 weights. W2 byte
// columns transposed into 2048 slabs of 768 bytes each.
constexpr int prefix = (1572864 + 2*98304)/16;
constexpr int stride = prefix + 1572864/16;

__global__ void fetch(const uint4 *src, uint4 *dst, const float2 *h, int mode) {
    int e = blockIdx.y;
    int offset = e*stride;
    int begin = mode==2 ? prefix : 0;
    int end = mode==1 ? prefix : stride;
    for(int j=begin+blockIdx.x*blockDim.x+threadIdx.x;j<end;j+=gridDim.x*blockDim.x) {
        if(mode==2) {
            float2 a=h[e*2048+(j-prefix)/48];
            if(a.x==0.f && a.y==0.f) continue;
        }
        dst[offset+j]=src[offset+j];
    }
}
extern "C" __declspec(dllexport) int stage(void *host, uint4 *dst, const float2 *h,
                int count, int sparse, cudaStream_t stream) {
    void *dev=nullptr;
    auto rc=cudaHostGetDevicePointer(&dev,host,0);
    if(rc!=cudaSuccess) return int(rc);
    dim3 grid(128,count);
    fetch<<<grid,256,0,stream>>>((const uint4*)dev,dst,h,sparse?1:0);
    if(sparse) fetch<<<grid,256,0,stream>>>((const uint4*)dev,dst,h,2);
    return int(cudaGetLastError());
}
