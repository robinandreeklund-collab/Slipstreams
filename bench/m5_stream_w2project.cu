#include "m5_stream_w2stage.cu"
__device__ float nib(unsigned c) {
    constexpr float mag[8]={0,.5f,1,1.5f,2,3,4,6};
    return c&8 ? -mag[c&7] : mag[c&7];
}
// Same arithmetic in all arms. Shard by 32 pairs to expose PCIe concurrency.
__global__ void w2(const unsigned char *codes,const unsigned char *scales,
                   const float2 *h,float *partial) {
    int e=blockIdx.z, row=blockIdx.x*128+threadIdx.x;
    int start=blockIdx.y*32;
    codes+=e*stride*16+prefix*16;
    scales+=e*stride*16+1671168+row*128;
    float sum=0;
    for(int p=start;p<start+32;++p) {
        float2 a=h[e*2048+p];
        if(a.x==0.f && a.y==0.f) continue;
        unsigned char c=codes[p*768+row];
        float f=__uint_as_float(unsigned(scales[p/16])<<23);
        sum+=a.x*(f*nib(c&15))+a.y*(f*nib(c>>4));
    }
    partial[(e*64+blockIdx.y)*768+row]=sum;
}
__global__ void join(const float *partial,float *out) {
    int row=blockIdx.x*128+threadIdx.x,e=blockIdx.y;
    float sum=0;
    for(int p=0;p<64;++p) sum+=partial[(e*64+p)*768+row];
    out[e*768+row]=sum;
}
extern "C" __declspec(dllexport) int project(void *host,uint4 *dst,const float2 *h,
              int count,int mode,cudaStream_t stream,float *tmp,float *out) {
    void *dev=nullptr;
    auto rc=cudaHostGetDevicePointer(&dev,host,0);
    if(rc!=cudaSuccess) return int(rc);
    dim3 grid(128,count);
    fetch<<<grid,256,0,stream>>>((const uint4*)dev,dst,h,mode?1:0);
    if(mode==1) fetch<<<grid,256,0,stream>>>((const uint4*)dev,dst,h,2);
    w2<<<dim3(6,64,count),128,0,stream>>>((const unsigned char*)(mode==2?dev:dst),
         (const unsigned char*)dst,h,tmp);
    join<<<dim3(6,count),128,0,stream>>>(tmp,out);
    return int(cudaGetLastError());
}
