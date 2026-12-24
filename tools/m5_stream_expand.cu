#include "m5_stream_mixed.cuh"

// Internal replay path. All buffers are owned by PyTorch on the calling stream.
// Mixed input must be framed by device_input after validating the record hash.
template<bool Mixed>
__global__ void expand_expert(const unsigned char* src, float* out) {
    const int t = blockIdx.x * blockDim.x + threadIdx.x;
    if constexpr (Mixed) {
        unpack8(src,t,out+8*t);
    } else {
        const unsigned codes = reinterpret_cast<const unsigned*>(src+groups)[t];
        const float factor = ldexpf(1.f,int(src[t/4])-127);
        #pragma unroll
        for (int j=0;j<8;++j)
            out[8*t+j] = levels[(codes>>(4*j))&15]*factor;
    }
}

extern "C" __declspec(dllexport) int expand_device(const unsigned char* input,
        int bytes,float* output,int count,int mixed,cudaStream_t stream) {
    static_assert(n%(8*256)==0);
    if (!input || !output || count!=n || (mixed!=0 && mixed!=1) ||
        bytes!=(mixed ? bytes_in : groups+n/2)) return -1;
    if (mixed) expand_expert<true><<<n/(8*256),256,0,stream>>>(input,output);
    else expand_expert<false><<<n/(8*256),256,0,stream>>>(input,output);
    return int(cudaGetLastError());
}
