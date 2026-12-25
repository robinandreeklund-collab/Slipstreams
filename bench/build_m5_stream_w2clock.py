"""Instrument selected routed layers, identical timestamp launches in both arms."""
from pathlib import Path
import build_m5_stream_w2target
from build_m5_stream_fork import instrument

src=instrument(Path(".stream-lab/m5_resident_w2target.cu").read_text(encoding="utf-8"))
def once(old,new):
    global src
    if src.count(old)!=1:
        raise ValueError(old)
    src=src.replace(old,new)

once("    ForkWidth width[bMaxVR + 1];","    unsigned long long costs[2][21][8];\n    ForkWidth width[bMaxVR + 1];")
once("g_fork_stamp[5];","g_fork_stamp[8];")
once("void k_fork_sum(int width, const int *count)","void k_fork_sum(int width, const int *count,int li)")
for p in ("P","1"):
    once(f"k_fork_sum<<<1, 1, 0, sm>>>({p}, dfn);",f"k_fork_sum<<<1, 1, 0, sm>>>({p}, dfn,B.layer);")
once("    w.fetch += fetch;",'''    w.fetch += fetch;
    if(width==2 && (li==2 || li==4)){
        auto first=g_fork_stamp[5], patch=g_fork_stamp[6], second=g_fork_stamp[7];
        if(*count<0 || *count>20 || end>first || first>patch || patch>second || second>routed){
            ++g_fork_times.bad; return;
        }
        auto *v=g_fork_times.costs[li==4][*count];
        ++v[0]; v[1]+=fetch; v[2]+=first-end; v[3]+=patch-first;
        v[4]+=second-patch; v[5]+=routed-second;
        v[6]+=late; v[7]+=main_ready-shared_start;
    }''')
once("        if(idx>=0 && P==2){\n            k_exp1", "        if((B.layer==2 || B.layer==4) && P==2){\n            k_exp1")
once("            w2_patch<<<",'''            k_fork_stamp<<<1,1,0,sm>>>(5);
            if(idx>=0) w2_patch<<<''')
once("            k_exp2<<<dim3(768,2),320,0,sm>>>(dep,ehall,r);",'''            k_fork_stamp<<<1,1,0,sm>>>(6);
            k_exp2<<<dim3(768,2),320,0,sm>>>(dep,ehall,r);
            k_fork_stamp<<<1,1,0,sm>>>(7);''')
anchor='        if (e.mtp_graph) fprintf(stderr,'
once(anchor,r'''        for(int i=0;i<2;++i) for(int j=0;j<=20;++j){
            auto v=ft.costs[i][j];
            if(v[0]) fprintf(stderr,"w2cost %d %d %d %llu %llu %llu %llu %llu %llu %llu %llu\n",
                seq,2+2*i,j,v[0],v[1],v[2],v[3],v[4],v[5],v[6],v[7]);
        }
'''+anchor)
Path(".stream-lab/m5_resident_w2clock.cu").write_text(src,encoding="utf-8")
