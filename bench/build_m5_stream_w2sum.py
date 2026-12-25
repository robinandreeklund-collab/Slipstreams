"""Run unmodified engine k_exp1 and k_exp2 including the weighted sum."""
from pathlib import Path
import build_m5_stream_w2duo
s=Path(".stream-lab/w2duo.cu").read_text(encoding="utf-8")
engine=Path("engine/m5.cu").read_text(encoding="utf-8")
a=engine.index("__global__ void k_exp2(")
b=engine.index("\n}",a)+2
s=engine[:b]+"""
}
__global__ void pointers(const unsigned char *base,const int *slots,const float *w,m5::EP *ep){
    int i=threadIdx.x;
    if(i>=20) return;
    ep[i/10].p[i%10]=base+slots[i]*3342336;
    ep[i/10].w[i%10]=w[i];
}
"""+s[s.index('#include "m5_stream_w2stage.cu"'):]
s=s.replace("int *counts){\n    void *dev", "int *counts,const float *w){\n    void *dev")
a=s.index("        m5::k_exp1<<<")
b=s.index("        if(partial)",a)
s=s[:a]+"""        auto *ep=(m5::EP*)tmp;
        pointers<<<1,32,0,stream>>>((const unsigned char*)dst,slots+i,w+i,ep);
        m5::k_exp1<<<dim3(1280,2),256,0,stream>>>(ep,z+t*1536,(float*)h,0,1);
"""+s[b:]
a=s.index("        m5::k_exp2<<<")
b=s.index("    }",a)
s=s[:a]+"""        m5::k_exp2<<<dim3(768,2),320,0,stream>>>(ep,(float*)h,out+t*1536);
"""+s[b:]
Path(".stream-lab/w2sum.cu").write_text(s,encoding="utf-8")
