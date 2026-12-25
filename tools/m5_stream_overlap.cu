#include "m5_stream_resident.cu"
#include <cuda_bf16.h>
#include <cuda_fp8.h>

__global__ void activate_mxfp8(float* h) {
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    float x = 16.f * tanhf(h[j] * 0.0625f);
    x = fmaxf(0.f,x);
    x = __bfloat162float(__float2bfloat16_rn(x*x));
    float peak = x;
    #pragma unroll
    for (int d=16;d;d/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffff,peak,d));
    if (peak==0.f) { h[j]=0.f; return; }
    int e;
    float m=frexpf(peak*(1.f/448.f),&e);
    e=max(-127,min(127,e-int(m==0.5f)));
    __nv_fp8_e4m3 v(ldexpf(x,-e));
    h[j]=ldexpf(float(v),e);
}

__global__ void reduce_experts(const float* w,const float* y,float* out) {
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    float sum=0.f;
    #pragma unroll
    for(int k=0;k<10;++k) sum=fmaf(w[k],y[768*k+j],sum);
    out[j]=sum;
}


// In each row, protected resident experts precede cold experts. Each partition
// has its own dense index space. Timing excludes routing and preparing rows.
template<int fmt, bool indexed, bool linked>
static void projections(cudaStream_t stream,int count,const unsigned char* records,
        const int* ids,const float* x1,const float* x2,float* y1,float* y2) {
    if (!count) return;
    resident<768,0,fmt,indexed><<<dim3(512,count),256,0,stream>>>(records,x1,y1,nullptr,ids);
    if constexpr(linked) {
        activate_mxfp8<<<16*count,256,0,stream>>>(y1);
        x2=y1;
    }
    resident<4096,n/2,fmt,indexed><<<dim3(96,count),256,0,stream>>>(records,x2,y2,nullptr,ids);
}

// mode 0: indexed resident control, 1: serialized transfer, 2: overlap with
// resident projections of the SAME position, no next-position lookahead.
template<int fmt,bool linked=false,int capacity=10>
static int replay(cudaStream_t compute,cudaStream_t copy,int mode,int steps,
        const int* counts,const int* host_ids,const int* ids,const unsigned char* hot,
        const unsigned char* cold,unsigned char* stage,const float* x1,const float* x2,
        float* y1,float* y2) {
    constexpr int stride = fmt==0 ? groups+n/2 : bytes_in;
    cudaEvent_t ready=nullptr, done=nullptr;
    cudaError_t rc=cudaSuccess;
    if (mode>=2) {
        rc=cudaEventCreateWithFlags(&ready,cudaEventDisableTiming);
        if (rc==cudaSuccess) rc=cudaEventCreateWithFlags(&done,cudaEventDisableTiming);
    }
    for (int t=0;t<steps && rc==cudaSuccess;++t) {
        int h=counts[t], c=10-h, base=t*10;
        if (h<0 || h>10) {rc=cudaErrorInvalidValue; break;}
        if (c && mode) {
            cudaStream_t tx = mode>=2 ? copy : compute;
            if (mode>=2) {
                rc=cudaEventRecord(done,compute);
                if (rc==cudaSuccess) rc=cudaStreamWaitEvent(copy,done,0);
            }
            for (int j=0;j<c && rc==cudaSuccess;++j) {
                int id=host_ids[base+h+j];
                if (mode==3 && id==-1) continue;
                int dest = mode==3 ? id/512 : j;
                if (mode==3) id%=512;
                if (dest<0 || dest>=capacity || id<0 || id>=512) {rc=cudaErrorInvalidValue; break;}
                rc=cudaMemcpyAsync(stage+dest*stride,cold+id*stride,stride,cudaMemcpyHostToDevice,tx);
            }
            if (mode>=2 && rc==cudaSuccess) rc=cudaEventRecord(ready,copy);
            if (rc!=cudaSuccess) break;
        }
        const float* in=linked ? x1+base*768 : x1;
        projections<0,true,linked>(compute,h,hot,ids+base,in,x2,y1+base*4096,y2+base*768);
        if (!c) {
            if constexpr(linked) reduce_experts<<<3,256,0,compute>>>(x2+base,y2+base*768,y2+(steps*10+t)*768);
            continue;
        }
        if (mode>=2) {
            rc=cudaStreamWaitEvent(compute,ready,0);
            if (rc!=cudaSuccess) break;
        }
        if (mode==3) projections<fmt,true,linked>(compute,c,stage,ids+base+h,in+h*768,x2,
                                        y1+(base+h)*4096,y2+(base+h)*768);
        else if (mode) projections<fmt,false,linked>(compute,c,stage,nullptr,in+h*768,linked ? x2 : x2+h*4096,
                                        y1+(base+h)*4096,y2+(base+h)*768);
        else projections<fmt,true,linked>(compute,c,cold,ids+base+h,in+h*768,linked ? x2 : x2+h*4096,
                                   y1+(base+h)*4096,y2+(base+h)*768);
        if constexpr(linked) reduce_experts<<<3,256,0,compute>>>(x2+base,y2+base*768,y2+(steps*10+t)*768);
    }
    if (ready) cudaEventDestroy(ready);
    if (done) cudaEventDestroy(done);
    return int(rc==cudaSuccess ? cudaGetLastError() : rc);
}

extern "C" __declspec(dllexport) int project_overlap(cudaStream_t stream,cudaStream_t copy,
        int fmt,int mode,int steps,const int* counts,const int* host_ids,const int* ids,
        const unsigned char* hot,const unsigned char* cold,unsigned char* stage,
        const float* x1,const float* x2,float* y1,float* y2) {
    if (!counts || !host_ids || !ids || !hot || !cold || !stage || !x1 || !x2 || !y1 || !y2 ||
        steps<1 || steps>1024 || mode<0 || mode>2 || (fmt!=0 && fmt!=3) || stream==copy) return -1;
    if (fmt==0) return replay<0>(stream,copy,mode,steps,counts,host_ids,ids,hot,cold,stage,x1,x2,y1,y2);
    return replay<3>(stream,copy,mode,steps,counts,host_ids,ids,hot,cold,stage,x1,x2,y1,y2);
}

extern "C" __declspec(dllexport) int project_linked(cudaStream_t stream,cudaStream_t copy,
        int fmt,int mode,int steps,const int* counts,const int* host_ids,const int* ids,
        const unsigned char* hot,const unsigned char* cold,unsigned char* stage,
        const float* x1,const float* x2,float* y1,float* y2) {
    if (!counts || !host_ids || !ids || !hot || !cold || !stage || !x1 || !x2 || !y1 || !y2 ||
        steps<1 || steps>1024 || mode<0 || mode>3 || (fmt!=0 && fmt!=3) || stream==copy) return -1;
    if (fmt==0) return replay<0,true>(stream,copy,mode,steps,counts,host_ids,ids,hot,cold,stage,x1,x2,y1,y2);
    return replay<3,true>(stream,copy,mode,steps,counts,host_ids,ids,hot,cold,stage,x1,x2,y1,y2);
}

// Causal schedule for a trace replay. Preserve hits for every current
// route before choosing victims. Never consult a subsequent position.
// Commands encode 512*destination+source, or -1 for no copy.
template<int capacity>
__global__ void plan_split(int steps,const int* counts,const int* routes,
                           int* indexed,int* commands) {
    int tags[capacity],age[capacity];
    for(int k=0;k<capacity;++k) {tags[k]=-1;age[k]=-1;}
    for(int t=0;t<steps;++t) {
        int base=t*10,h=counts[t];
        for(int j=0;j<10;++j) {
            int i=base+j;
            commands[i]=-1;
            indexed[i]=j<h ? routes[i] : -1;
            if(j<h) continue;
            for(int k=0;k<capacity;++k) if(tags[k]==routes[i]) {
                indexed[i]=k;
                age[k]=t;
                break;
            }
        }
        for(int j=h;j<10;++j) {
            int i=base+j;
            if(indexed[i]>=0) continue;
            int k=0;
            for(int v=1;v<capacity;++v) if(age[v]<age[k]) k=v;
            tags[k]=routes[i]; age[k]=t;
            commands[i]=512*k+routes[i];
            indexed[i]=k;
        }
    }
}

extern "C" __declspec(dllexport) int make_lru10(cudaStream_t stream,int steps,
        const int* counts,const int* routes,int* indexed,int* commands) {
    if(!counts || !routes || !indexed || !commands || steps<1 || steps>1024) return -1;
    plan_split<10><<<1,1,0,stream>>>(steps,counts,routes,indexed,commands);
    return int(cudaGetLastError());
}

// Same 144 MXFP4 slots in all configurations. Each command selects an
// existing cache slot or a miss transfer. No mixed-format weights.
extern "C" __declspec(dllexport) int make_split(cudaStream_t stream,int capacity,int steps,
        const int* counts,const int* routes,int* indexed,int* commands) {
    if(!counts || !routes || !indexed || !commands || steps<1 || steps>1024) return -1;
    #define PLAN(N) case N: plan_split<N><<<1,1,0,stream>>>(steps,counts,routes,indexed,commands); break;
    switch(capacity) { PLAN(10) PLAN(24) PLAN(48) PLAN(80) PLAN(112) PLAN(144) default:return -1; }
    #undef PLAN
    return int(cudaGetLastError());
}

extern "C" __declspec(dllexport) int project_split(cudaStream_t stream,cudaStream_t copy,
        int capacity,int steps,const int* counts,const int* host_ids,const int* ids,
        const unsigned char* hot,const unsigned char* cold,unsigned char* stage,
        const float* x1,const float* x2,float* y1,float* y2) {
    if (!counts || !host_ids || !ids || !hot || !cold || !stage || !x1 || !x2 || !y1 || !y2 ||
        steps<1 || steps>1024 || stream==copy) return -1;
    #define SPLIT(N) case N: return replay<0,true,N>(stream,copy,3,steps,counts,host_ids,ids,hot,cold,stage,x1,x2,y1,y2);
    switch(capacity) { SPLIT(10) SPLIT(24) SPLIT(48) SPLIT(80) SPLIT(112) SPLIT(144) default:return -1; }
    #undef SPLIT
}
