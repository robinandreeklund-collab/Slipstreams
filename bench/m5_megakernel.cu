// Build using the serving flags, including -fmad=false and M5_FLOAT_SUMS.
#define M5_NO_MAIN
#include "../engine/m5.cu"
#include <random>
#include <cstring>
int main() {
    using namespace m5;
    std::mt19937 gen(123);
    auto alloc = [&](int n){
        std::vector<float> x(n);
        for (auto &v:x) v = (int(gen()%2049)-1024)/2048.f;
        float *p; CK(cudaMalloc(&p, n*4)); CK(cudaMemcpy(p,x.data(),n*4,cudaMemcpyHostToDevice)); return p;
    };
    constexpr int N = gOUT*gK;
    static_assert(gMegaWindow == 8, "update probe allocation sizes when changing the window");
    float *S=alloc(N), *init=alloc(N), *snap=alloc(8*N), *cv=alloc(8*gC), *dec=alloc(8*gH), *bet=alloc(8*gH*gHH);
    float *alog=alloc(gH), *dtb=alloc(gH), *gate=alloc(8*gOUT), *w=alloc(gOUT), *gy=alloc(8*gOUT), *go=alloc(8*gOUT), *pre=alloc(8*gH*gPRE);
    const float scale=1.f/sqrtf(float(gK));
    cudaStream_t sm; CK(cudaStreamCreate(&sm));
    cudaEvent_t a,b; CK(cudaEventCreate(&a)); CK(cudaEventCreate(&b));
    // The reference and candidate use the same stream and input buffers. Poison
    // outputs differently before each run to expose omitted writes.
    for (int P=1; P<=8; ++P) for(int save : {0,1}) for(int bf : {0,1}) {
        auto launch=[&](int fused) {
            float *ss=save?snap:nullptr;
            if(fused) k_gdp_mega<<<gH,BT,0,sm>>>(S,cv,dec,bet,alog,dtb,gate,w,gy,scale,bf,P,ss);
            else {
                k_gdp_pre<<<dim3(gH,P),BT,0,sm>>>(cv,dec,bet,alog,dtb,pre);
                k_gdp_rec<<<gH,BT,0,sm>>>(S,pre,cv,go,scale,bf,P,ss);
                k_gdp_gate<<<dim3(gH,P),BT,0,sm>>>(go,gate,w,gy,bf);
            }
        };
        std::vector<float> ref;
        for(int arm:{0,1}) {
            CK(cudaMemcpyAsync(S,init,N*4,cudaMemcpyDeviceToDevice,sm));
            CK(cudaMemsetAsync(gy,arm?0xff:0x55,8*gOUT*4,sm));
            CK(cudaMemsetAsync(snap,arm?0xff:0x55,8*N*4,sm));
            launch(arm); CK(cudaStreamSynchronize(sm));
            std::vector<float> out(N+P*gOUT+save*P*N);
            CK(cudaMemcpy(out.data(),S,N*4,cudaMemcpyDeviceToHost));
            CK(cudaMemcpy(out.data()+N,gy,P*gOUT*4,cudaMemcpyDeviceToHost));
            if(save) { CK(cudaMemcpy(out.data()+N+P*gOUT,snap,P*N*4,cudaMemcpyDeviceToHost)); }
            if(!arm) ref=out;
            else if(memcmp(out.data(),ref.data(),out.size()*4)) { printf("Mismatch P=%d snap=%d bf=%d\n",P,save,bf); return 1; }
        }
        if(!bf) continue;
        // Reuse a single layer for timing. This is a hot-cache comparison.
        cudaGraphExec_t ex[2];
        constexpr int repeat=32;
        for(int arm:{0,1}) {
            cudaGraph_t graph;
            CK(cudaStreamBeginCapture(sm,cudaStreamCaptureModeGlobal));
            for(int i=0;i<repeat;++i) launch(arm);
            CK(cudaStreamEndCapture(sm,&graph)); CK(cudaGraphInstantiate(&ex[arm],graph,0)); CK(cudaGraphDestroy(graph));
            CK(cudaGraphLaunch(ex[arm],sm)); CK(cudaStreamSynchronize(sm));
        }
        std::vector<float> times[2];
        for(int k=0;k<6;++k) for(int arm:{0,1,1,0}) {
            CK(cudaMemcpyAsync(S,init,N*4,cudaMemcpyDeviceToDevice,sm));
            CK(cudaEventRecord(a,sm));
            for(int j=0;j<8;++j) { CK(cudaGraphLaunch(ex[arm],sm)); }
            CK(cudaEventRecord(b,sm)); CK(cudaEventSynchronize(b));
            float ms; CK(cudaEventElapsedTime(&ms,a,b)); times[arm].push_back(ms*1000/(8*repeat));
        }
        float med[2];
        for(int arm:{0,1}) {
            auto &t=times[arm]; std::sort(t.begin(),t.end()); med[arm]=(t[5]+t[6])/2;
            CK(cudaGraphExecDestroy(ex[arm]));
        }
        printf("P=%d snap=%d bitwise PASS graph us/step %.3f -> %.3f (%+.2f%%)\n",P,save,med[0],med[1],100*(med[1]/med[0]-1)); fflush(stdout);
    }
    CK(cudaEventDestroy(a)); CK(cudaEventDestroy(b)); CK(cudaStreamDestroy(sm));
    for (auto *p : {S,init,snap,cv,dec,bet,alog,dtb,gate,w,gy,go,pre}) { CK(cudaFree(p)); }
}
