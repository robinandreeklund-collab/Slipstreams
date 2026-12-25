"""Instrument only split two-row GPU verifier forks, never production timings."""
from pathlib import Path
src=Path("engine/m5.cu").read_text(encoding="utf-8")


def replace(a,b):
    global src
    if src.count(a)!=1:
        raise ValueError(a)
    src=src.replace(a,b)


anchor="__device__ unsigned long long g_fork_stamp[5];"
replace(anchor,r"""
using Tick = unsigned long long;
__device__ Tick vtime[9], vstat[12];
__global__ void vstamp(int i) {
    Tick v;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(v));
    vtime[i]=v;
}
__global__ void vsum(const int *miss) {
    const auto *t=vtime;
    if (t[0]>t[1] || t[1]>t[2] || t[2]>t[3] || t[2]>t[4] ||
        t[3]>t[5] || t[4]>t[5] || t[5]>t[6] || t[6]>t[7] ||
        t[0]>t[8] || *miss<0 || *miss>20) { ++vstat[11]; return; }
    ++vstat[0];
    vstat[1]+=*miss;
    vstat[2]+=t[1]-t[0]; // fork to placement completion
    vstat[3]+=t[2]-t[1]; // W1 refill
    vstat[4]+=t[3]-t[2]; // W2 ready from W1 completion
    vstat[5]+=t[4]-t[2]; // first product from W1 completion
    vstat[6]+=t[5]-t[4]; // exposed W2 wait including stream synchronization
    vstat[7]+=t[6]-t[5]; // second product
    vstat[8]+=t[7]-t[6]; // routed normalization and up projection
    vstat[9]+=t[8]-t[0]; // parallel main branch
    if (t[7]>t[8]) vstat[10]+=t[7]-t[8]; // exposed routed tail
}
"""+anchor)
a=src.index("    void experts_fork_b(")
b=src.index("    void experts_fork(",a)
body=src[a:b]
for anchor,i,stream,after in (
    ("CK(cudaEventRecord(ev_fork, sm))",0,"sm",False),
    ("k_fetch_part<false>",1,"sm",False),
    ("CK(cudaEventRecord(w1_ready",2,"sm",False),
    ("CK(cudaEventRecord(w2_ready",3,"refill",False),
    ("CK(cudaStreamWaitEvent(sm,w2_ready",4,"sm",False),
    ("k_exp2<<<",5,"sm",False),
    ("k_exp2<<<",6,"sm",True),
    ("CK(cudaEventRecord(ev_join, side))",7,"side",False),
    ("CK(cudaStreamWaitEvent(sm, ev_join",8,"sm",False),
    ("CK(cudaStreamWaitEvent(sm, ev_join",9,"sm",True)):
    if body.count(anchor)!=1:
        raise ValueError(anchor)
    pos=body.index(anchor)
    at=body.index("\n",pos)+1 if after else body.rindex("\n",0,pos)+1
    call=f"vstamp<<<1,1,0,{stream}>>>({i});" if i<9 else "vsum<<<1,1,0,sm>>>(dfn);"
    body=body[:at]+"        if (split_refill && snapping && P==2) "+call+"\n"+body[at:]
src=src[:a]+body+src[b:]
a="    const long long miss_p = e.emiss,"
replace(a,"""    CK(cudaDeviceSynchronize());
    Tick stats[12]={};
    CK(cudaMemcpyToSymbol(vstat,stats,sizeof stats));
"""+a)
a="    if (e.split_refill) fprintf(stderr,"
replace(a,r'''    CK(cudaDeviceSynchronize());
    CK(cudaMemcpyFromSymbol(stats,vstat,sizeof stats));
    fprintf(stderr,"m5: verifier ticks");
    for (Tick v:stats) fprintf(stderr," %llu",v);
    fprintf(stderr,"\n");
'''+a)
Path(".stream-lab/m5_verifierticks.cu").write_text(src,encoding="utf-8")
