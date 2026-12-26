"""Diagnostic exact two-position I8 vocabulary projection, reference checked on device."""
from pathlib import Path
src=Path("engine/m5.cu").read_text(encoding="utf-8")
def replace(a,b):
    global src
    assert src.count(a)==1,a
    src=src.replace(a,b)
anchor="struct LinSetB {"
replace(anchor,r'''
__device__ unsigned head2_stats[2];
__device__ float head2_ref[2*nV];
__global__ void head2_compare(const float *y) {
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    if (!i) atomicAdd(head2_stats,1u);
    if (__float_as_uint(y[i])!=__float_as_uint(head2_ref[i])) atomicAdd(head2_stats+1,1u);
}
__global__ void head2_i8(const uint32_t *__restrict__ w,const float *__restrict__ sc,
                         const float4 *__restrict__ x,float *__restrict__ y) {
    static_assert(nD%128==0 && nV%8==0);
    int r=blockIdx.x*8+(threadIdx.x>>5), lane=threadIdx.x&31;
    lin_t a=0,b=0;
    #pragma unroll 4
    for(int g=lane;g<nD/4;g+=32) {
        uint32_t q=w[r*(nD/4)+g];
        float s=sc[r*(nD/32)+(g>>3)];
        float4 v=x[g], u=x[nD/4+g];
        #pragma unroll
        for(int j=0;j<4;++j) {
            lin_t f=(lin_t)((float)(signed char)(q>>(8*j))*s);
            a+=f*(lin_t)(j==0?v.x:j==1?v.y:j==2?v.z:v.w);
            b+=f*(lin_t)(j==0?u.x:j==1?u.y:j==2?u.z:u.w);
        }
    }
    a=warp_sum(a); b=warp_sum(b);
    if(!lane) { y[r]=(float)a; y[nV+r]=(float)b; }
}
'''+anchor)
anchor="    void head_best_launch(int n, int C, const float *&vo, const int *&io)"
replace(anchor,'''    int head2_mode=getenv("M5_HEAD2")?atoi(getenv("M5_HEAD2")):0;
    bool head2_seen=false;
'''+anchor)
replace("        mulb(head, hf, dlogb, false, n);",r'''        if (head2_mode && n==2 && C==1 && head.kind==W_I8) {
            head2_seen=true;
            if (head2_mode==2) {
                float *ref=nullptr;
                CK(cudaGetSymbolAddress((void**)&ref,head2_ref));
                mulb(head,hf,ref,false,n);
            }
            head2_i8<<<nV/8,256,0,sm>>>((const uint32_t*)head.w,(const float*)head.sc,(const float4*)hf,dlogb);
            if(head2_mode==2) head2_compare<<<2*nV/256,256,0,sm>>>(dlogb);
        } else mulb(head, hf, dlogb, false, n);''')
anchor='    if (e.split_refill) fprintf(stderr,'
replace(anchor,r'''    unsigned stats[2]={};
    CK(cudaMemcpyFromSymbol(stats,head2_stats,sizeof(stats)));
    fprintf(stderr,"m5: head2 %d %d %u %u\n",e.head2_mode,int(e.head2_seen),stats[0],stats[1]);
'''+anchor)
Path(".stream-lab/m5_headtwo.cu").write_text(src,encoding="utf-8")
