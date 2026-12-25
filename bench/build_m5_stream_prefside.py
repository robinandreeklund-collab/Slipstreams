"""Measure dense text prefill using the existing wide visual fork on a CLI-only build."""
from pathlib import Path
import build_m5_stream_fixdoc

src=Path(".stream-lab/m5_resident_fixdoccombo.cu").read_text(encoding="utf-8")
def once(old,new):
    global src
    if src.count(old)!=1:
        raise ValueError(old)
    src=src.replace(old,new)

anchor="__global__ void k_fetchl("
once(anchor,r'''struct PrefSample { unsigned long long t[8]; int layer,width,miss; };
__device__ PrefSample pre_samples[256];
__global__ void pre_stamp(int i,int event,int layer,int width,const int *miss){
    unsigned long long t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    pre_samples[i].t[event]=t;
    if(!event){ pre_samples[i].layer=layer; pre_samples[i].width=width; }
    if(event==3) pre_samples[i].miss=*miss;
}
'''+anchor)
anchor="    bool visual_side = false;"
once(anchor,anchor+r'''
    bool pre_side=getenv("M5_PREF_SIDE")!=nullptr;
    bool pre_trace=getenv("M5_PREF_TRACE")!=nullptr;
    int pre_count=0, pre_width=0, pre_layer=0, pre_rows=0;
    void pre_mark(int k){
        if(!pre_trace || !pre_width) return;
        if(pre_count>=256) die("pre profile overflow");
        pre_stamp<<<1,1,0,sm>>>(pre_count,k,pre_layer,pre_width,dfn);
    }''')
once("const bool wide = visual_side && visual && !guse && abucket <= aTOPK &&",
     "const bool wide = ((visual_side && visual) || (pre_side && !visual && !snapping && P>=64)) && !guse && abucket <= aTOPK &&")
a=src.index("    void step_batch(")
b=src.index("        n_seen += P; nbatched += P;",a)
part=src[a:b]
new=part.replace("                if (side_layer_b(B, P)) experts_fork_b(B, P);",'''                if(P>=64 && !guse && B.ffn==2 && !snapping && !visual){
                    pre_width=P; pre_layer=B.layer; pre_rows+=P;
                    if(side_layer_b(B,P)!=pre_side) die("unexpected wide topology");
                    pre_mark(0);
                }
                if (side_layer_b(B, P)) experts_fork_b(B, P);''')
new=new.replace("            if (B.ffn == 2) { if (side_layer_b(B, P)) experts_join_b(B, P); else experts_b(B, P); }",
'''            if (B.ffn == 2) {
                pre_mark(1);
                if (side_layer_b(B, P)) experts_join_b(B, P); else experts_b(B, P);
                if(pre_width){ pre_mark(7); ++pre_count; pre_width=0; }
            }''')
if new.count("pre_mark(")!=3:
    raise ValueError("unmatched prefill loop")
once(part,new)
for start,end in (("    void experts_card(","    bool side_batch"),("    void experts_fork_b(","    void experts_join_b(")):
    a=src.index(start)
    b=src.index(end,a)
    old=src[a:b]
    new=old.replace("k_fetchl<<<","pre_mark(2); k_fetchl<<<").replace("sm>>>(dfsrc, dfdst, dfn);","sm>>>(dfsrc, dfdst, dfn); pre_mark(3);")
    if "card" in start:
        new=new.replace("if (P) dense_b(B, y, shared, P); else dense(B, y, shared);","pre_mark(4); if (P) dense_b(B, y, shared, P); else dense(B, y, shared); pre_mark(5);")
    for p in ("P","Q"):
        new=new.replace(f"expert_products({p});",f"expert_products({p}); pre_mark(6);")
    if new.count("pre_mark(")!=(5 if "card" in start else 3):
        raise ValueError(start)
    once(old,new)
a=src.index("    void experts_join_b(")
b=src.index("    bool side_layer(",a)
part=src[a:b]
once(part,part.replace("dense_b(B, y, shared, P);","pre_mark(4); dense_b(B, y, shared, P); pre_mark(5);"))
anchor="        e.spec_reset(); e.spec_read(prompt);"
once(anchor,"        e.pre_count=e.pre_rows=0;\n"+anchor)
anchor="        finish_prompt<<<29,512>>>"
once(anchor,r'''        fprintf(stderr,"pre_topology %d %d %d %d %d\n",seq,int(e.pre_side),int(e.pre_trace),e.pre_count,e.pre_rows);
        if(e.pre_trace){
            PrefSample samples[256];
            CK(cudaMemcpyFromSymbol(samples,pre_samples,sizeof samples));
            for(int i=0;i<e.pre_count;i++){
                auto &q=samples[i]; auto t=q.t;
                fprintf(stderr,"pre_times %d %d %d %d %d %llu %llu %llu %llu %llu %llu %llu %llu\n",
                    seq,i,q.layer,q.width,q.miss,t[0],t[1],t[2],t[3],t[4],t[5],t[6],t[7]);
            }
        }
'''+anchor)
Path(".stream-lab/m5_resident_prefside.cu").write_text(src,encoding="utf-8")
