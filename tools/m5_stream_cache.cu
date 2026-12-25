#include <cuda_runtime.h>

// Replay pre-sorted, distinct, global expert IDs for one token/layer.
// One block per policy. Keys sort by last visit then slot, as in place_core.
constexpr int experts=28*512, threads=256, width=8192;

__global__ void replay_cache(const int* trace,int begin,int end,int steps,
                            const int* capacities,const int* pins,int* tags,int* index,
                            int* stamps,int* misses,int* status) {
    int b=blockIdx.x, t=threadIdx.x;
    int cap=capacities[b], fixed=pins[b];
    tags+=b*width; index+=b*experts; stamps+=b*width;
    __shared__ int requests[10], missing[10];
    __shared__ unsigned best[8];
    for(int row=begin;row<end;++row) {
        if(t<10) {
            int id=trace[10*row+t], slot=index[id];
            requests[t]=id;
            missing[t]=(slot<0);
            if(slot>=0) {
                if(slot>=cap || tags[slot]!=id) atomicOr(status,1);
                stamps[slot]=row+1;
            }
        }
        __syncthreads();
        int n=0;
        for(int j=0;j<10;++j) {
            if(!missing[j]) continue;
            ++n;
            unsigned key=~0u;
            for(int i=t+fixed;i<cap;i+=threads)
                key=min(key,(unsigned(stamps[i])<<13)|unsigned(i));
            key=__reduce_min_sync(0xffffffff,key);
            if((t&31)==0) best[t>>5]=key;
            __syncthreads();
            if(t<32) {
                unsigned k=__reduce_min_sync(0xffffffff,t<8 ? best[t] : ~0u);
                if(!t) {
                    int slot=k&8191, old=tags[slot];
                    if(slot<fixed || slot>=cap || stamps[slot]==row+1) atomicOr(status,2);
                    if(old>=0) index[old]=-1;
                    tags[slot]=requests[j];
                    index[requests[j]]=slot;
                    stamps[slot]=row+1;
                }
            }
            __syncthreads();
        }
        if(!t) misses[b*steps+row]=n;
        if(t<10) {
            int slot=index[requests[t]];
            if(slot<0 || slot>=cap || tags[slot]!=requests[t]) atomicOr(status,4);
        }
        __syncthreads();
    }
}

extern "C" __declspec(dllexport) int simulate_cache(cudaStream_t stream,int count,int steps,
        const int* trace,const int* caps,const int* fixed,int* tags,int* index,int* stamps,
        int* misses,int* status) {
    if(count<1 || count>128 || steps<1 || steps>100000 || !trace || !caps || !fixed ||
       !tags || !index || !stamps || !misses || !status) return -1;
    for(int r=0;r<steps;r+=512) {
        replay_cache<<<count,threads,0,stream>>>(trace,r,min(steps,r+512),steps,
            caps,fixed,tags,index,stamps,misses,status);
        auto rc=cudaGetLastError();
        if(rc!=cudaSuccess) return int(rc);
    }
    return 0;
}
