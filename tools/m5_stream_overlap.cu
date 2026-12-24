#include "m5_stream_resident.cu"

// In each row, protected resident experts precede cold experts. Each partition
// has its own dense index space. Timing excludes routing and preparing rows.
template<int fmt, bool indexed>
static void projections(cudaStream_t stream,int count,const unsigned char* records,
        const int* ids,const float* x1,const float* x2,float* y1,float* y2) {
    if (!count) return;
    resident<768,0,fmt,indexed><<<dim3(512,count),256,0,stream>>>(records,x1,y1,nullptr,ids);
    resident<4096,n/2,fmt,indexed><<<dim3(96,count),256,0,stream>>>(records,x2,y2,nullptr,ids);
}

// mode 0: indexed resident control, 1: serialized transfer, 2: overlap with
// resident projections of the SAME position, no next-position lookahead.
template<int fmt>
static int replay(cudaStream_t compute,cudaStream_t copy,int mode,int steps,
        const int* counts,const int* host_ids,const int* ids,const unsigned char* hot,
        const unsigned char* cold,unsigned char* stage,const float* x1,const float* x2,
        float* y1,float* y2) {
    constexpr int stride = fmt==0 ? groups+n/2 : bytes_in;
    cudaEvent_t ready=nullptr, done=nullptr;
    cudaError_t rc=cudaSuccess;
    if (mode==2) {
        rc=cudaEventCreateWithFlags(&ready,cudaEventDisableTiming);
        if (rc==cudaSuccess) rc=cudaEventCreateWithFlags(&done,cudaEventDisableTiming);
    }
    for (int t=0;t<steps && rc==cudaSuccess;++t) {
        int h=counts[t], c=10-h, base=t*10;
        if (h<0 || h>10) {rc=cudaErrorInvalidValue; break;}
        if (c && mode) {
            cudaStream_t tx = mode==2 ? copy : compute;
            if (mode==2) {
                rc=cudaEventRecord(done,compute);
                if (rc==cudaSuccess) rc=cudaStreamWaitEvent(copy,done,0);
            }
            for (int j=0;j<c && rc==cudaSuccess;++j) {
                int id=host_ids[base+h+j];
                if (id<0 || id>=380) {rc=cudaErrorInvalidValue; break;}
                rc=cudaMemcpyAsync(stage+j*stride,cold+id*stride,stride,cudaMemcpyHostToDevice,tx);
            }
            if (mode==2 && rc==cudaSuccess) rc=cudaEventRecord(ready,copy);
            if (rc!=cudaSuccess) break;
        }
        projections<0,true>(compute,h,hot,ids+base,x1,x2,y1+base*4096,y2+base*768);
        if (!c) continue;
        if (mode==2) {
            rc=cudaStreamWaitEvent(compute,ready,0);
            if (rc!=cudaSuccess) break;
        }
        if (mode) projections<fmt,false>(compute,c,stage,nullptr,x1+h*768,x2+h*4096,
                                        y1+(base+h)*4096,y2+(base+h)*768);
        else projections<fmt,true>(compute,c,cold,ids+base+h,x1+h*768,x2+h*4096,
                                   y1+(base+h)*4096,y2+(base+h)*768);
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
