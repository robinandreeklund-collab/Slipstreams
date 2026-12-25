__global__ void prime(const uint4 *src,uint4 *dst,const int *id,const int *slot,
                      const int *miss,unsigned *valid,int partial){
    int e=blockIdx.y;
    if(!miss[e]) return;
    int j=blockIdx.x*256+threadIdx.x;
    if(partial && j<64) valid[slot[e]*64+j]=0;
    for(;j<(partial?prefix:stride);j+=gridDim.x*256)
        dst[slot[e]*stride+j]=src[id[e]*stride+j];
}
__global__ void refill(const uint4 *src,uint4 *dst,const int *id,const int *slot,
                     const float2 *h,unsigned *valid,int *counts){
    int e=blockIdx.y, s=slot[e], pair=blockIdx.x*8+threadIdx.x/32;
    int lane=threadIdx.x%32;
    float2 v=h[e*2048+pair];
    if(v.x==0 && v.y==0) return;
    unsigned bit=1u<<(pair%32);
    unsigned *word=valid+s*64+pair/32;
    unsigned resident=0;
    if(lane==0) resident=atomicOr(word,bit);
    if(__shfl_sync(0xffffffff,resident,0)&bit) return;
    if(counts && lane==0) atomicAdd(counts+e,1);
    int j=prefix+48*pair+lane;
    dst[s*stride+j]=src[id[e]*stride+j];
    if(lane<16) dst[s*stride+j+32]=src[id[e]*stride+j+32];
}
// No readers of the marked payload until the refill kernel has completed.
// Within a step each slot appears at most once.
extern "C" __declspec(dllexport) int replay(void *host,uint4 *dst,float2 *h,
  int steps,int partial,cudaStream_t stream,unsigned char *tmp,float *out,const float *z,
  const int *ids,const int *slots,const int *miss,unsigned *valid,int *counts){
    void *dev=nullptr;
    auto rc=cudaHostGetDevicePointer(&dev,host,0);
    if(rc!=cudaSuccess) return int(rc);
    for(int t=0;t<steps;t++){
        int i=t*10;
        prime<<<dim3(128,10),256,0,stream>>>((const uint4*)dev,dst,ids+i,slots+i,miss+i,valid,partial);
        m5::k_exp1<<<dim3(128,10),256,0,stream>>>(slots+i,(const uint8_t*)dst,z+i*768,(float*)h,0,1);
        if(partial){
            refill<<<dim3(256,10),256,0,stream>>>((const uint4*)dev,dst,ids+i,slots+i,h,valid,counts?counts+i:nullptr);
            restore<<<dim3(1536,10),256,0,stream>>>(slots+i,(const unsigned char*)dst,tmp);
        }
        m5::k_exp2<<<dim3(768,10),32,0,stream>>>(partial?nullptr:slots+i,partial?tmp:(const unsigned char*)dst,
                (float*)h,out+i*768);
    }
    return int(cudaGetLastError());
}
