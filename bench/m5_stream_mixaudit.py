"""Instrument actual batched attention outputs. Only the diagnostic binary has shadow work."""
from pathlib import Path
src=Path("engine/m5.cu").read_text(encoding="utf-8")
def change(a,b):
    global src
    if src.count(a)!=1:
        raise ValueError(a)
    src=src.replace(a,b)
a="template<class VStore> __global__ void k_amix_group("
change(a,r"""
__device__ unsigned mix_ref[4*aOUT];
__device__ unsigned long long mix_stats[3];
__global__ void mix_check(const float *out,int n,int action) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i>=n) return;
    if(!action) mix_ref[i]=__float_as_uint(out[i]);
    else {
        if(i==0) atomicAdd(&mix_stats[action-1],(unsigned long long)n);
        if(mix_ref[i]!=__float_as_uint(out[i])) atomicAdd(&mix_stats[2],1ull);
    }
}
"""+a)
a="                if (abucket >= amix_from && mix_group) k_amix_group<<<dim3(aQH, P), aHD * aMT, 0, sm>>>(values, tidxr, scores, ctx, ao, bf);"
change(a,"""                if (abucket >= amix_from && mix_group) {
                    if(P>4) die("mix audit limited to four rows");
                    k_amix<true><<<dim3(aQH, P), aHD * aMT, 0, sm>>>(values, ms, dpos, scores, ctx, ao, bf, ctx);
                    mix_check<<<grid(P*aOUT),BT,0,sm>>>(ao,P*aOUT,0);
                    k_amix_group<<<dim3(aQH, P), aHD * aMT, 0, sm>>>(values, tidxr, scores, ctx, ao, bf);
                    mix_check<<<grid(P*aOUT),BT,0,sm>>>(ao,P*aOUT,snapping?2:1);
                }""")
a="    int *rrec_d = nullptr; const unsigned long long rrec_cap"
change(a,"""    CK(cudaDeviceSynchronize());
    unsigned long long mix_host[3]={};
    CK(cudaMemcpyToSymbol(mix_stats,mix_host,sizeof mix_host));
"""+a)
a="    if (e.split_refill) fprintf(stderr,"
change(a,r'''    CK(cudaDeviceSynchronize());
    CK(cudaMemcpyFromSymbol(mix_host,mix_stats,sizeof mix_host));
    fprintf(stderr,"m5: mix audit %llu %llu %llu\n",mix_host[0],mix_host[1],mix_host[2]);
'''+a)
Path(".stream-lab/m5_mixaudit.cu").write_text(src,encoding="utf-8")
