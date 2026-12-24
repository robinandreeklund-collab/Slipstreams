#include "m5_stream_mixed.cuh"

// Fast path requires E8M0 exponents in [1,254], checked by the harness.
__device__ __forceinline__ void fast8(const unsigned char* src,int t,float* out) {
    const int g = t / 4, lane = t % 4;
    const auto* flags = reinterpret_cast<const unsigned*>(src + groups);
    const auto* bases = reinterpret_cast<const unsigned short*>(flags + words);
    const auto* raw = src + raw_start;
    const unsigned mask = flags[g / 32], bit = 1u << (g % 32);
    const int before = bases[g / 32] + __popc(mask & (bit - 1));
    const float scale = __uint_as_float(unsigned(src[g])<<23);
    if (mask & bit) {
        const auto bits = reinterpret_cast<const unsigned*>(raw)[4 * before + lane];
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            {
                int code = (bits >> (4*j)) & 15;
                float mag = float((0xC8643210u >> ((code&7)*4)) & 15)*.5f;
                out[j] = (code&8 ? -mag : mag)*scale;
            }
    } else {
        const int idx = g - before;
        const auto* books = reinterpret_cast<const __half*>(raw + 16 * wide);
        const auto* selectors = raw + 16 * wide + 256;
        const auto* p = selectors + narrow/2 + 12*idx + 3*lane;
        const unsigned bits = p[0] | (unsigned(p[1]) << 8) | (unsigned(p[2]) << 16);
        const int book = (selectors[idx/2] >> ((idx%2)*4)) & 15;
        #pragma unroll
        for (int j = 0; j < 8; ++j)
            out[j] = __half2float(books[8*book+((bits >> (3*j)) & 7)])*scale;
    }
}

// Timed projections operate entirely on resident CUDA buffers. No host transfers.
template<int cols, int offset, int format, bool indexed=false>
__global__ void resident(const unsigned char* records,const float* input,float* output,
                        const signed char* gains,const int* routes=nullptr) {
    constexpr int rows = (n/2)/cols;
    constexpr int stride = format==0 ? n/2+groups : bytes_in;
    int expert = blockIdx.y;
    int row = (blockIdx.x * blockDim.x + threadIdx.x)/32;
    int lane = threadIdx.x%32;
    int record = indexed ? routes[expert] : expert;
    auto* src = records + record*stride;
    auto* x = input + expert*cols;
    float sum = 0.f;
    #pragma unroll 1
    for(int k=lane*8;k<cols;k+=256) {
        const int t = (offset+row*cols+k)/8;
        float w[8];
        if constexpr(format==0) {
            unsigned bits = reinterpret_cast<const unsigned*>(src+groups)[t];
            const float scale = __uint_as_float(unsigned(src[t/4])<<23);
            #pragma unroll
            for(int j=0;j<8;j++) {
                int code = (bits>>(4*j))&15;
                // E2M1 magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6.
                float mag = float((0xC8643210u >> ((code&7)*4)) & 15)*.5f;
                w[j] = (code&8 ? -mag : mag)*scale;
            }
        } else {
            if constexpr(format>=3) fast8(src,t,w);
            else unpack8(src,t,w);
        }
        float gain = 1.f;
        if constexpr((format==2 || format==4) && cols==4096)
            gain += float(gains[record*512+k/8])*(1.f/1024.f);
        #pragma unroll
        for(int j=0;j<8;j++) sum = fmaf(w[j]*gain,x[k+j],sum);
    }
    #pragma unroll
    for(int d=16;d;d/=2) sum += __shfl_down_sync(0xffffffff,sum,d);
    if(!lane) output[expert*rows+row] = sum;
}

template<int format>
void launch(cudaStream_t stream,int count,int cols,const unsigned char* w,const float* x,
            float* y,const signed char* gains) {
    if(cols==768)
        resident<768,0,format><<<dim3(512,count),256,0,stream>>>(w,x,y,gains);
    else
        resident<4096,n/2,format><<<dim3(96,count),256,0,stream>>>(w,x,y,gains);
}

extern "C" __declspec(dllexport) int project_batch(cudaStream_t stream,int count,int cols,
        int format,const unsigned char* w,const float* x,float* y,const signed char* gains,int reps) {
    if(!w || !x || !y || !gains || count<1 || count>24 || (cols!=768 && cols!=4096)
       || format<0 || format>4 || reps<1 || reps>256) return -1;
    for(int i=0;i<reps;i++) {
        if(format==0) launch<0>(stream,count,cols,w,x,y,gains);
        if(format==1) launch<1>(stream,count,cols,w,x,y,gains);
        if(format==3) launch<3>(stream,count,cols,w,x,y,gains);
        if(format==4) launch<4>(stream,count,cols,w,x,y,gains);
        if(format==2) launch<2>(stream,count,cols,w,x,y,gains);
    }
    return int(cudaGetLastError());
}
