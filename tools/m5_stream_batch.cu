#include <cuda_runtime.h>

// Replay pre-sorted, distinct, global expert IDs for a single layer visit (one or many tokens).
// One block per policy. Add a bounded retention credit, never evict a current request.
#ifdef M5_TRACE_MTP
constexpr int experts=29*512;
#else
constexpr int experts=28*512;
#endif
constexpr int  threads=256, width=8192;

__global__ void replay_batch(const int* trace,const int* offsets,const int* bonus,int activate,int begin,int end,int steps,
                            const int* capacities,const int* pins,int* tags,int* index,
                            int* stamps,int* misses,int* status
#ifdef M5_REUSE
                            ,const int* strength
#elif defined(M5_FUTURE)
        ,int* future
#endif
                            ) {
    int b=blockIdx.x, t=threadIdx.x;
    int cap=capacities[b], fixed=pins[b];
#ifdef M5_FUTURE
    // Diagnostic only. One next-visit timestamp per request on a frozen trace.
    const int horizon=future[b];
    const int* next_row=future+gridDim.x;
    int* next_slot=future+gridDim.x+offsets[steps]+b*width;
#endif
#ifdef M5_HISTORY
    // State is private to this policy and survives eviction and kernel boundaries.
    const int period=strength[gridDim.x+b];
    int* history=const_cast<int*>(strength)+2*gridDim.x+b*experts;
#endif
    bonus+=b*experts;
    tags+=b*width; index+=b*experts; stamps+=b*width;
#ifdef M5_ORDERED_SEED
    // Host preload inserts the least popular first and advances the clock
    // once again before the first placement. Preserve that gap for credits.
    if(!begin) {
        for(int i=t;i<cap;i+=threads)
            if(tags[i]>=0) stamps[i]=i+2;
        __syncthreads();
    }
    const int base=cap+2;
#else
    const int base=0;
#endif
    __shared__ int requests[512], missing[512];
    __shared__ unsigned best[8];
    for(int row=begin;row<end;++row) {
        int size=offsets[row+1]-offsets[row];
        for(int j=t;j<size;j+=threads) {
            int id=trace[offsets[row]+j], slot=index[id];
            requests[j]=id;
            missing[j]=(slot<0);
#ifdef M5_HISTORY
            if (row>=activate && period>0) {
                int old=history[id];
                int age=row+1-(old&0x3ffff);
                int hits=max(0,(old>>18)-age/period);
                history[id]=(min(4,hits+1)<<18)|(row+1);
            }
#endif
            if(slot>=0) {
                if(slot>=cap || tags[slot]!=id) atomicOr(status,1);
#ifdef M5_FUTURE
                if(next_slot[slot]!=row) atomicOr(status,8);
                next_slot[slot]=next_row[offsets[row]+j];
#endif
#ifdef M5_REUSE
#ifdef M5_PAIR
                // Credit only the latest visit, when both verifier rows chose this expert.
                int hits=row>=activate && strength[gridDim.x+offsets[row]+j];
#else
                // Repeated visits after prefill only. Eviction removes all evidence.
                int hits=min(3,(stamps[slot]>>18)+(row>=activate));
#endif
#ifdef M5_HISTORY
                if(period>0 && row>=activate) hits=(history[id]>>18)-1;
#endif
                stamps[slot]=(hits<<18)|(base+row+1);
#else
                stamps[slot]=base+row+1;
#endif
            }
        }
        __syncthreads();
        int n=0;
        for(int j=0;j<size;++j) {
            if(!missing[j]) continue;
            ++n;
            unsigned key=~0u;
            for(int i=t+fixed;i<cap;i+=threads) {
                unsigned score=stamps[i]&0x3ffff;
                if(score==base+row+1) continue;
                if(row>=activate && tags[i]>=0) {
                    int credit=bonus[tags[i]];
#ifdef M5_REUSE
                    credit=min(255,credit+(stamps[i]>>18)*strength[b]);
#endif
                    score+=credit;
#ifdef M5_FUTURE
                    // Earlier uses have larger scores. Keep current requests
                    // protected via the stamp test even at the full horizon.
                    int next=next_slot[i];
                    if(next<steps && next-row<=horizon) score=400000u-unsigned(next);
#endif
                }
                key=min(key,(score<<13)|unsigned(i));
            }
            key=__reduce_min_sync(0xffffffff,key);
            if((t&31)==0) best[t>>5]=key;
            __syncthreads();
            if(t<32) {
                unsigned k=__reduce_min_sync(0xffffffff,t<8 ? best[t] : ~0u);
                if(!t) {
                    int slot=k&8191, old=tags[slot];
                    if(slot<fixed || slot>=cap || (stamps[slot]&0x3ffff)==base+row+1) atomicOr(status,2);
                    if(old>=0) index[old]=-1;
                    tags[slot]=requests[j];
#ifdef M5_FUTURE
                    next_slot[slot]=next_row[offsets[row]+j];
#endif
                    index[requests[j]]=slot;
                    stamps[slot]=base+row+1;
#ifdef M5_HISTORY
                    if(period>0 && row>=activate)
                        stamps[slot]|=((history[requests[j]]>>18)-1)<<18;
#endif
#ifdef M5_PAIR
                    if(row>=activate && strength[gridDim.x+offsets[row]+j]) stamps[slot]|=1<<18;
#endif
                }
            }
            __syncthreads();
        }
        if(!t) misses[b*steps+row]=n;
        for(int j=t;j<size;j+=threads) {
            int slot=index[requests[j]];
            if(slot<0 || slot>=cap || tags[slot]!=requests[j]) atomicOr(status,4);
        }
        __syncthreads();
    }
}

extern "C" __declspec(dllexport) int simulate_batch(cudaStream_t stream,int count,int steps,
        const int* trace,const int* offsets,const int* bonus,const int* caps,const int* fixed,int* tags,int* index,int* stamps,
        int* misses,int* status
#ifdef M5_DELAYED
        ,int activate
#endif
#ifdef M5_REUSE
        ,const int* strength
#elif defined(M5_FUTURE)
        ,int* future
#endif
        ) {
#ifndef M5_DELAYED
    constexpr int activate=0;
#endif
    if(count<1 || count>128 || steps<1 || steps>100000 || !trace || !offsets || !bonus || !caps || !fixed ||
       !tags || !index || !stamps || !misses || !status) return -1;
    for(int r=0;r<steps;r+=64) {
        replay_batch<<<count,threads,0,stream>>>(trace,offsets,bonus,activate,r,min(steps,r+64),steps,
            caps,fixed,tags,index,stamps,misses,status
#ifdef M5_REUSE
            ,strength
#elif defined(M5_FUTURE)
            ,future
#endif
            );
        auto rc=cudaGetLastError();
        if(rc!=cudaSuccess) return int(rc);
    }
    return 0;
}
