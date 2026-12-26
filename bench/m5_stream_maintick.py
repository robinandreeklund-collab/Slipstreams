"""Profile verifier main-stream segments by mixer and whether a routed branch is active."""
from pathlib import Path
src=Path("engine/m5.cu").read_text(encoding="utf-8")


def change(anchor,text):
    global src
    if src.count(anchor)!=1:
        raise ValueError(anchor)
    src=src.replace(anchor,text)


anchor="__device__ unsigned long long g_fork_stamp[5];"
change(anchor,r"""
using MainTick=unsigned long long;
__device__ MainTick mt_last, mt_data[16][3];
__global__ void mt_step(int segment) {
    MainTick v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    if(segment>=0) {
        ++mt_data[segment][0];
        if(v<mt_last) ++mt_data[segment][2];
        else mt_data[segment][1]+=v-mt_last;
    }
    mt_last=v;
}
"""+anchor)
def tick(x):
    return "if (snapping && P==2) mt_step<<<1,1,0,sm>>>("+x+");"
import sys
index_profile=sys.argv[1:]==["index"]
attention=index_profile or sys.argv[1:]==["attention"]
gdp_profile=sys.argv[1:]==["gdp"]
if gdp_profile:
    start=src.index("    void gdp_b(")
    stop=src.index("    void attention_b(",start)
    body=src[start:stop]
    body=body.replace("        { MulSetB m(P);", "        "+tick("-1")+"\n        { MulSetB m(P);",1)
    for i,anchor in enumerate(("tk(T_GDPIN);","snapping ? B.Hsnap : nullptr);",
            "B.dtb, gpre);","go, oscale, bf, P, snapping ? B.Ssnap : nullptr);","B.onorm, gy, bf);","mulb(B.wo, gy, u, true, P);")):
        if body.count(anchor)!=1:
            raise ValueError(anchor)
        body=body.replace(anchor,anchor+"\n        "+tick(f"{i}+(B.ffn==2?0:6)"))
    src=src[:start]+body+src[stop:]
elif attention:
    start=src.index("    void attention_bb(")
    stop=src.index("    void experts_b(",start)
    body=src[start:stop]
    def mark(anchor,idx,after=False,count=1):
        global body
        lines=body.splitlines(keepends=True)
        hits=[i for i,line in enumerate(lines) if line.strip().startswith(anchor)]
        if len(hits)!=count:
            raise ValueError(anchor)
        for i in reversed(hits):
            lines.insert(i+int(after),"            "+tick(str(idx))+"\n")
        body="".join(lines)
    mark("{ MulSetB m(P);",-1)
    mark("if (kv_quant && fp8_kv)",0)
    i=body.index("        if (B.index == 1)")
    body=body[:i]+"        "+tick("1")+"\n"+body[i:]
    mark("read_kv<iD>",2,True)
    mark("for (int d = 0; d < 4;",3,True)
    mark("k_mlist<<<",4,True)
    mark("k_ascore_li<<<",5,True)
    mark("else k_asoft<true>",6,True)
    mark("else k_amix<true>",7,True)
    if index_profile:
        mark("k_lnorm<<<P, BT, 0, sm>>>(x, B.iqn_w",8)
        mark("mulb(B.iq,",9,True)
        mark("read_kv<iD>",10)
    else:
        mark("k_ascore<<<",8,True)
        mark("k_asoft<true>",9,True)
        mark("k_asoft<<<",9,True)
        mark("k_amix<true>",10,True)
        mark("k_amix<<<",10,True)
    mark("mulb(B.wo,",11,True,2)
    src=src[:start]+body+src[stop:]
else:
    anchor="                read_norm_b(B.rd_a, B.norm_a, x, P);"
    change(anchor,"                "+tick("-1")+"\n"+anchor)
    anchor="                if (side_layer_b(B, P)) experts_fork_b(B, P);"
    change(anchor,anchor+"\n                "+tick("B.ffn==2 ? 0 : 1"))
    anchor="                } else if (B.gdp) gdp_b(B, P); else attention_b(B, pos, P);"
    change(anchor,anchor+"\n                "+tick("(B.ffn==2 ? 2 : 4)+int(B.gdp)"))
    anchor="                k_write<<<dim3(grid(nD), P), BT, 0, sm>>>(st, u, B.wr_a, B.ret_a, bf);"
    change(anchor,anchor+"\n                "+tick("6"))
    anchor="            dense_b(B, y, shared, P);"
    change(anchor,anchor+"\n            "+tick("7"))
    anchor="            CK(cudaStreamWaitEvent(sm, ev_join, 0));"
    start=src.index("    void experts_join_b(")
    i=src.index(anchor,start)+len(anchor)
    src=src[:i]+"\n            "+tick("8")+src[i:]
    anchor="            k_write<<<dim3(grid(nD), P), BT, 0, sm>>>(st, u2, B.wr_f, B.ret_f, bf);"
    i=src.index(anchor,start)+len(anchor)
    src=src[:i]+"\n            "+tick("9")+src[i:]
    anchor="            else if (B.ffn == 1 && gopen()) { read_norm_b(B.rd_f, B.norm_f, y, P); tk(T_REST); dense_b(B, y, u2, P); tk(T_DENSE); k_write<<<dim3(grid(nD), P), BT, 0, sm>>>(st, u2, B.wr_f, B.ret_f, bf); }"
    change(anchor,anchor[:-1]+tick("10")+" }")
anchor="    const long long miss_p = e.emiss,"
change(anchor,"""    CK(cudaDeviceSynchronize());
    MainTick mt_host[16][3]={};
    CK(cudaMemcpyToSymbol(mt_data,mt_host,sizeof mt_host));
"""+anchor)
anchor="    if (e.split_refill) fprintf(stderr,"
change(anchor,r'''    CK(cudaDeviceSynchronize());
    CK(cudaMemcpyFromSymbol(mt_host,mt_data,sizeof mt_host));
    for (int i=0;i<11;++i)
        fprintf(stderr,"m5: maintick %d %llu %llu %llu\n",i,mt_host[i][0],mt_host[i][1],mt_host[i][2]);
'''+anchor)
if attention or gdp_profile:
    change("for (int i=0;i<11;++i)\n        fprintf(stderr,\"m5: maintick", "for (int i=0;i<12;++i)\n        fprintf(stderr,\"m5: attick")
if index_profile:
    change("m5: attick %d","m5: idxtick %d")
if gdp_profile:
    change("m5: attick %d","m5: gdptick %d")
Path(".stream-lab/m5_gdptick.cu" if gdp_profile else ".stream-lab/m5_idxtick.cu" if index_profile else ".stream-lab/m5_attick.cu" if attention else ".stream-lab/m5_maintick.cu").write_text(src,encoding="utf-8")
