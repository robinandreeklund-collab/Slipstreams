// Diagnostic only. No weights or cached data modified.
__device__ unsigned mask_state[28][512][32];
__device__ unsigned mask_report[28][7];
__device__ int mask_enable;
__global__ void mask_reset(int li,const uint8_t *base,const uint8_t *const *src,const int *fn){
    if(!mask_enable) return;
    if(!threadIdx.x){
        ++mask_report[li][0];
        mask_report[li][1]+=*fn;
    }
    for(int j=threadIdx.x;j<*fn*32;j+=blockDim.x){
        size_t e=(src[j/32]-base)/eBYTES;
        if(e>=512 || base+e*eBYTES!=src[j/32]) asm("trap;");
        mask_state[li][e][j%32]=0;
    }
}
__global__ void mask_track(int li,const float4 *h,const int *pix){
    if(!mask_enable) return;
    int j=blockIdx.x/4,e=pix[j],i=threadIdx.x+256*(blockIdx.x%4);
    float4 a=h[j*1024+i];
    unsigned bits=__ballot_sync(0xffffffff,a.x!=0 || a.y!=0 || a.z!=0 || a.w!=0);
    if(!(threadIdx.x%32) && bits){
        unsigned prior=atomicOr(&mask_state[li][e][i/32],bits);
        atomicAdd(&mask_report[li][2],__popc(bits));
        atomicAdd(&mask_report[li][3],__popc(bits&~prior));
    }
}
__global__ void mask_end(PlaceTab t){
    int li=blockIdx.x,e=threadIdx.x;
    int slot=t.place[li*512+e];
    if(slot<0) return;
    if(t.owner[slot]!=li*512+e) asm("trap;");
    unsigned missing=0;
    for(int i=0;i<32;++i) missing+=__popc(~mask_state[li][e][i]);
    atomicAdd(&mask_report[li][4],unsigned(missing!=0));
    atomicAdd(&mask_report[li][5],missing);
    atomicAdd(&mask_report[li][6],1u);
}
