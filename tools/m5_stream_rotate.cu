#include "m5_stream_resident.cu"

// Routes are checked CUDA int32 rows of ten distinct IDs in [0,512).
// Both input vectors are independent. This measures projections only.
template<int format>
void sweep_routes(cudaStream_t stream,const unsigned char* records,const int* routes,int steps,
                  const float* x1,const float* x2,float* y1,float* y2) {
    for(int t=0;t<steps;t++) {
        const int* ids = routes+10*t;
        resident<768,0,format,true><<<dim3(512,10),256,0,stream>>>(records,x1,y1,nullptr,ids);
        resident<4096,n/2,format,true><<<dim3(96,10),256,0,stream>>>(records,x2,y2,nullptr,ids);
    }
}

extern "C" __declspec(dllexport) int project_routes(cudaStream_t stream,int format,
        const unsigned char* records,const int* routes,int steps,
        const float* x1,const float* x2,float* y1,float* y2) {
    if(!records || !routes || !x1 || !x2 || !y1 || !y2 || steps<1 || steps>1024) return -1;
    if(format==0) sweep_routes<0>(stream,records,routes,steps,x1,x2,y1,y2);
    else if(format==1) sweep_routes<1>(stream,records,routes,steps,x1,x2,y1,y2);
    else if(format==3) sweep_routes<3>(stream,records,routes,steps,x1,x2,y1,y2);
    else return -2;
    return int(cudaGetLastError());
}
