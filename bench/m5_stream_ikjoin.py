"""Diagnostic grouped attention. Batch index key with QKV and audit before normalization."""
from pathlib import Path
src=Path("engine/m5.cu").read_text(encoding="utf-8")


def change(a,b):
    global src
    if src.count(a)!=1:
        raise ValueError(a)
    src=src.replace(a,b)


a="__device__ unsigned long long g_fork_stamp[5];"
change(a,r"""
__device__ unsigned long long ik_stats[2];
__global__ void audit_ik(const float *fused,const float *separate,int count) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i==0) atomicAdd(&ik_stats[0],(unsigned long long)count);
    if(i<count && __float_as_uint(fused[i])!=__float_as_uint(separate[i]))
        atomicAdd(&ik_stats[1],1ull);
}
"""+a)
a="    bool mix_group = false;"
change(a,a+"""
    bool ik_audit = getenv("M5_IK_AUDIT")!=nullptr;
    float *ik_reference=nullptr;
""")
a="        qin = card<float>(nD);"
change(a,"        if (ik_audit) ik_reference=card<float>(2*iD);\n"+a)
a="maddb(m, B.wv, x, av, true, aHD); mrunb(m); }"
change(a,"""maddb(m, B.wv, x, av, true, aHD);
          if (B.index==1 && snapping && P==2) maddb(m,B.ik,x,ikb,true,iD);
          mrunb(m); }""")
a="            mulb(B.ik, x, ikb, true, P);"
change(a,"""            if (!snapping || P!=2) mulb(B.ik,x,ikb,true,P);
            else if (ik_audit) {
                mulb(B.ik,x,ik_reference,true,P);
                audit_ik<<<grid(P*iD),BT,0,sm>>>(ikb,ik_reference,P*iD);
            }""")
a="    const long long miss_p = e.emiss,"
change(a,"""    unsigned long long ik_host[2]={};
    if(e.ik_audit) { CK(cudaDeviceSynchronize()); CK(cudaMemcpyToSymbol(ik_stats,ik_host,sizeof ik_host)); }
"""+a)
a="    if (e.split_refill) fprintf(stderr,"
change(a,r'''    if(e.ik_audit) {
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpyFromSymbol(ik_host,ik_stats,sizeof ik_host));
        fprintf(stderr,"m5: ik audit %d %llu %llu\n",iD,ik_host[0],ik_host[1]);
    }
'''+a)
if __name__=="__main__":
    Path(".stream-lab/m5_ikjoin.cu").write_text(src,encoding="utf-8")
