// Compare fixed and masked I16 GDP tiles on synthetic inputs, including a guard row.
// Build as m5_prompt_prod.cu. Timings are CUDA event medians in microseconds.
#define M5_NO_MAIN
#include <cuda_fp8.h>
#include <functional>
#include "m5.cu"
namespace m5 {
#include "m5_prompt_prod.cuh"
__device__ uint64_t mix(uint64_t z) { z += 0x9E3779B97F4A7C15ull; z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull; z = (z ^ (z >> 27)) * 0x94D049BB133111EBull; return z ^ (z >> 31); }
__global__ void k_bits(uint64_t *y, size_t n, uint64_t seed) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n) y[i] = mix(seed + i); }
__global__ void k_scalesf(float *s, size_t n) { const size_t i = (size_t)blockIdx.x * 256 + threadIdx.x; if (i < n) s[i] = 0.0005f * (1.0f + (mix(99 + i) & 1023) / 1024.0f); }
template<typename T> T *allocate(size_t n) { T *p; CK(cudaMalloc(&p,n*sizeof(T))); return p; }
__global__ void compare_bits(const unsigned *a,const unsigned *b,size_t n,unsigned *bad) {
    size_t i=(size_t)blockIdx.x*256+threadIdx.x;
    if(i<n && a[i]!=b[i]) atomicAdd(bad,1);
}
}
int main() {
    using namespace m5;
    constexpr int M=7168,maxK=nD,N=gKK;
    static_assert(gOUT <= maxK && gQ <= N && gVV <= N && gOUT <= N && nD <= N && bR <= N);
    auto bytes=[](size_t n,int seed) {
        auto z=allocate<uint64_t>(n/8);
        k_bits<<<(n/8+255)/256,256>>>(z,n/8,(uint64_t)seed<<40); return (uint8_t*)z;
    };
    auto scales=[](int n) {
        auto x=allocate<float>(n); k_scalesf<<<(n+255)/256,256>>>(x,n); return (uint32_t*)x;
    };
    auto A=bytes(M*maxK*2,3),W=bytes(N*maxK,5);
    auto AS=scales(M*maxK/32),WS=scales(N*maxK/32);
    auto ref=allocate<float>((M+1)*N),out=allocate<float>((M+1)*N);
    auto bad=allocate<unsigned>(1);
    auto tasks=allocate<PTask>(M/128);
    cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    struct Shape { int cols, rows; bool qkv; };
    const Shape shapes[] = {{nD,gQ,true}, {nD,gVV,true}, {nD,gKK,true},
                            {nD,gOUT,false}, {gOUT,nD,false}, {nD,bR,false}};
    for(int m:{1,15,16,17,63,64,65,127,128,129,3679,3696,4096,7168}) for (const Shape &shape : shapes) {
        const int K = shape.cols, n = shape.rows;
        int gx=n/128,gy=(m+127)/128;
        std::vector<PTask> ts;
        for(int i=0;i<gy;++i) ts.push_back({W,(uint8_t*)WS,i*128,std::min(128,m-i*128)});
        CK(cudaMemcpy(tasks,ts.data(),ts.size()*sizeof(PTask),cudaMemcpyHostToDevice));
        constexpr int num = 2;
        auto launch=[&](int v,float *dst,int bf){
            if (v) k_prod<P_I16,false,false,false,0,1,true><<<dim3(gx,gy),256>>>(tasks,A,AS,nullptr,K*2,dst,n,bf);
            else if (!shape.qkv) k_prod<P_I16,false><<<dim3(gx,gy),256>>>(tasks,A,AS,nullptr,K*2,dst,n,bf);
            else k_prod<P_I16,false,false,false,0,1><<<dim3(gx,gy),256>>>(tasks,A,AS,nullptr,K*2,dst,n,bf);
        };
        for(int bf:{0,1}){
            const size_t len = size_t(m) * n;
            CK(cudaMemset(ref, 0, len * sizeof(float)));
            CK(cudaMemset(out, 255, len * sizeof(float)));
            CK(cudaMemset(out + len, 0x55, n * sizeof(float)));
            launch(0, ref, bf);
            launch(1, out, bf);
            CK(cudaMemset(bad, 0, sizeof(unsigned)));
            compare_bits<<<(len+255)/256,256>>>((unsigned*)ref, (unsigned*)out, len, bad);
            unsigned count;
            CK(cudaMemcpy(&count, bad, sizeof(count), cudaMemcpyDeviceToHost));
            std::vector<unsigned> guard(n);
            CK(cudaMemcpy(guard.data(), out + len, n * sizeof(float), cudaMemcpyDeviceToHost));
            if (count || std::any_of(guard.begin(), guard.end(), [](unsigned u) { return u != 0x55555555u; })) {
                printf("FAIL rows=%d width=%d bf=%d mismatches=%u or bad guard\n", m, n, bf, count);
                return 1;
            }
        }
        printf("PASS %d %d both modes with guard\n", m, n); fflush(stdout);
        if(m<3000)continue;

        std::vector<float> timings[num];
        for(int it=0;it<6*num;++it) for(int j=0;j<num;++j) {
            int k=((it%2?num-1-j:j)+it/2)%num;
            CK(cudaEventRecord(a)); launch(k,out,1); CK(cudaEventRecord(b));
            CK(cudaEventSynchronize(b)); float ms; CK(cudaEventElapsedTime(&ms,a,b)); timings[k].push_back(ms*1000);
        }
        printf("median_us %d %d %d",m,K,n);
        for(int k=0;k<num;++k) {
            auto &t=timings[k]; std::sort(t.begin(),t.end());
            printf(" %d=%.2f",k,(t[3*num]+t[3*num-1])/2);
        }
        puts(""); fflush(stdout);
    }
}
