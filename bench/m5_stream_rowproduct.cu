#define M5_NO_MAIN
#include "../engine/m5.cu"

extern "C" __declspec(dllexport) int rowproduct(cudaStream_t stream,const m5::EP *ep,
                                               const float *z,float *h) {
    using namespace m5;
    static_assert(sizeof(EP)==120 && mEK==10 && mEH==4096 && mEL==768);
    k_exp1<<<dim3(mEK*(mEH/32),2),32*ET,0,stream>>>(ep,z,h,1,1);
    return int(cudaGetLastError());
}
