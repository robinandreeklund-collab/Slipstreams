"""Diagnostic fixed-width INT8 GDP input projections with a same-stream shadow."""
from pathlib import Path
src=Path("engine/m5.cu").read_text(encoding="utf-8")


def change(a,b):
    global src
    if src.count(a)!=1:
        raise ValueError(a)
    src=src.replace(a,b)


a="__device__ unsigned long long g_fork_stamp[5];"
change(a,r"""
__device__ unsigned long long gd_stats[2];
__global__ void audit_gd(const float *out,const float *ref,int count) {
    int i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i==0) atomicAdd(&gd_stats[0],(unsigned long long)count);
    if(i<count && __float_as_uint(out[i])!=__float_as_uint(ref[i]))
        atomicAdd(&gd_stats[1],1ull);
}
"""+a)
a="    bool mix_group = false;"
change(a,a+"""
    static constexpr int gd_rows=gC+gOUT+gH+gH*gHH;
    bool gd_audit = getenv("M5_GDP_AUDIT")!=nullptr;
    float *gd_ref=nullptr;
""")
a="        qin = card<float>(nD);"
change(a,"        if (gd_audit) gd_ref=card<float>(2*gd_rows);\n"+a)
a="// NPT = 0: the positions of a group counted at run time"
base=src[src.index("__global__ void k_linsbt("):src.index(a)]
body=base.split("} else if (kind == W_I8) {")[1].split("    } else {")[0]
body=body.replace("        for (int g = lane;", "        #pragma unroll 4\n        for (int g = lane;")
tail=base[base.index("    float *y = L.y[j]"):]
change(a,"""__global__ void k_gd_pair(LinSetB S) {
    const LinSet &L=S.L;
    int r=blockIdx.x*(BT/32)+(threadIdx.x>>5);
    int j=0; while(j<6 && r>=L.end[j]) ++j;
    if(j==6) return;
    if(j) r-=L.end[j-1];
    const int lane=threadIdx.x&31;
    constexpr int cols=nD,xs=nD,NPT=2,np=2,p0=0;
    const float *x=L.x[j];
    lin_t a[2]={};
"""+body+tail+a)
a="maddb(m, B.wbeta, x, bet, true, gH * gHH); mrunb(m); } tk(T_GDPIN);"
change(a,"""maddb(m, B.wbeta, x, bet, true, gH * gHH);
          bool pair=snapping && P==2 && lin_width && !lin_pdl && m.S.L.end[5]==gd_rows;
          for(int j=0;j<6;++j) pair &= m.S.L.kind[j]==W_I8 && m.S.L.cols[j]==nD;
          if (!pair) mrunb(m);
          else {
              m.S.pdl=0;
              k_gd_pair<<<gd_rows/(BT/32),BT,0,sm>>>(m.S);
              if(gd_audit) {
                  float *q=gd_ref,*g=q+2*gC,*d=g+2*gOUT,*b=d+2*gH;
                  float *ys[]={q,q+gQ,q+gQ+gKK,g,d,b};
                  for(int j=0;j<6;++j) m.S.L.y[j]=ys[j];
                  mrunb(m);
                  audit_gd<<<grid(2*gC),BT,0,sm>>>(qkv,q,2*gC);
                  audit_gd<<<grid(2*gOUT),BT,0,sm>>>(gate,g,2*gOUT);
                  audit_gd<<<grid(2*gH),BT,0,sm>>>(dec,d,2*gH);
                  audit_gd<<<grid(2*gH*gHH),BT,0,sm>>>(bet,b,2*gH*gHH);
              }
          } } tk(T_GDPIN);""")
a="    const long long miss_p = e.emiss,"
change(a,"""    unsigned long long gd_host[2]={};
    if(e.gd_audit) { CK(cudaDeviceSynchronize()); CK(cudaMemcpyToSymbol(gd_stats,gd_host,sizeof gd_host)); }
"""+a)
a="    if (e.split_refill) fprintf(stderr,"
change(a,r'''    if(e.gd_audit) {
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpyFromSymbol(gd_host,gd_stats,sizeof gd_host));
        fprintf(stderr,"m5: gd audit %d %llu %llu\n",e.gd_rows,gd_host[0],gd_host[1]);
    }
'''+a)
if __name__=="__main__":
    Path(".stream-lab/m5_gdpair.cu").write_text(src,encoding="utf-8")
