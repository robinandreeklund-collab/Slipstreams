"""Standalone CLI only, two layers selected by original weight name."""
from pathlib import Path
import build_m5_stream_fixdoc

src=Path(".stream-lab/m5_resident_fixdoccombo.cu").read_text(encoding="utf-8")
def once(old,new):
    global src
    if src.count(old)!=1:
        raise ValueError(old)
    src=src.replace(old,new)

anchor="__global__ void k_fetchl("
once(anchor,Path("bench/m5_stream_w2cli.cu").read_text()+"\n"+anchor)
anchor="                const ELayer &l = layers[B.layer];"
once(anchor,anchor+'''
                if(f=="layers.64.") pilot_li[0]=B.layer;
                if(f=="layers.66.") pilot_li[1]=B.layer;''')
anchor="    for (int seq=0;seq<16;++seq) {"
once(anchor,r'''    pilot_on=std::getenv("M5_W2_CLI")!=nullptr;
    if(e.exp_mode || e.share_exp || !e.side_pick || !e.side_batch || !e.card_write ||
       !e.card_experts || pilot_li[0]<0 || pilot_li[1]<0 || pilot_li[0]==pilot_li[1])
        die("unsupported W2 run");
    void *vp,*cp;
    CK(cudaGetSymbolAddress(&vp,pilot_valid));
    CK(cudaGetSymbolAddress(&cp,pilot_count));
    for(int i=0;i<2;++i){
        int li=pilot_li[i];
        if(!e.edev[li] || li>=28) die("missing host layer");
        void *h,*dev;
        CK(cudaHostAlloc(&h,size_t(512)*e2c,cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&dev,h,0));
        pilot_dev[i]=(unsigned short*)dev;
        w2_layout<<<dim3(32,24,512),256>>>(e.edev[li],pilot_dev[i]);
        CK(cudaDeviceSynchronize());
    }
    fprintf(stderr,"w2cli %d %d %d\n",int(pilot_on),pilot_li[0],pilot_li[1]);
'''+anchor+r'''
    CK(cudaMemset(vp,255,sizeof pilot_valid));
    CK(cudaMemset(cp,0,sizeof pilot_count));
    CK(cudaDeviceSynchronize());''')
a=src.index("    void experts_fork_b(")
b=src.index("    void experts_join_b(",a)
old=src[a:b]
new=old.replace("        k_fetchl<<<",'''        const int idx=pilot_index(B.layer);
        if(idx>=0 && P==2)
            w2_prime<<<fork_fetch_blocks,BT,0,sm>>>(dfsrc,dfdst,dfn,edev[B.layer],idx);
        else {
            if(idx>=0) w2_guard<<<1,1,0,sm>>>(idx);
            k_fetchl<<<''').replace("dfdst, dfn);\n            if (time_forks)","dfdst, dfn);\n        }\n            if (time_forks)")
if new.count("{")!=new.count("}"):
    raise ValueError("unmatched diagnostic fork")
new=new.replace("        expert_products(P);",'''        if(idx>=0 && P==2){
            k_exp1<<<dim3(1280,2),256,0,sm>>>(dep,zq,ehall,bf,act_quant);
            w2_patch<<<dim3(1024,20),128,0,sm>>>(idx,pilot_dev[idx],dpix,dep,(float2*)ehall);
            k_exp2<<<dim3(768,2),320,0,sm>>>(dep,ehall,r);
        } else expert_products(P);''')
once(old,new)
for anchor in ("            k_fetchl<<<128, BT, 0, sm>>>(dfsrc, dfdst, dfn);","        k_fetchl<<<fork_fetch_blocks, BT, 0, sm>>>(dfsrc, dfdst, dfn);"):
    start=src.index("    void experts_fork(Block") if "fork_fetch" in anchor else src.index("    void batch_place(")
    loc=src.index(anchor,start)
    src=src[:loc]+"        if(pilot_index(B.layer)>=0) w2_guard<<<1,1,0,sm>>>(pilot_index(B.layer));\n"+src[loc:]
anchor='    if (e.nbatched) fprintf(stderr,'
once(anchor,r'''    if(pilot_on){
        CK(cudaDeviceSynchronize());
        const auto start_repair=std::chrono::steady_clock::now();
        for(int i=0;i<2;i++)
            w2_finish<<<dim3(32,512),256>>>(e.pt,pilot_li[i],i);
        CK(cudaDeviceSynchronize());
        const auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start_repair).count();
        unsigned stats[2][3];
        CK(cudaMemcpyFromSymbol(stats,pilot_count,sizeof stats));
        fprintf(stderr,"w2repair %d %u %u %u %u %u %u %.9f\n",seq,
            stats[0][0],stats[0][1],stats[0][2],stats[1][0],stats[1][1],stats[1][2],elapsed);
    }
'''+anchor)
# Capture both kernels before warmup. During graph calibration and prefill
# the device flag selects dense loads. Only decode can create partials.
a=src.index("    pilot_on=std::getenv")
b=src.index("    for (int seq=0;seq<16;++seq) {",a)
setup=src[a:b]
src=src[:a]+src[b:]
once("if (warm) e.warm_graphs();","\n"+setup+"    if (warm) e.warm_graphs();")
once("    CK(cudaMemset(vp,255,sizeof pilot_valid));","""    const int off=0,on=1;
    CK(cudaMemcpyToSymbol(pilot_decode,&off,sizeof off));
    CK(cudaMemset(vp,255,sizeof pilot_valid));""")
once("        finish_prompt<<<29,512>>>","""        CK(cudaMemcpyToSymbol(pilot_decode,&on,sizeof on));
        finish_prompt<<<29,512>>>""")
Path(".stream-lab/m5_resident_w2cli.cu").write_text(src,encoding="utf-8")
