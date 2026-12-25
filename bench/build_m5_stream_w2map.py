"""Profile actual W2 demand across all trunk layers on dense weights."""
from pathlib import Path
import build_m5_stream_fixdoc

src=Path(".stream-lab/m5_resident_fixdoccombo.cu").read_text(encoding="utf-8")
def once(old,new):
    global src
    if src.count(old)!=1:
        raise ValueError(old)
    src=src.replace(old,new)

anchor="__global__ void k_fetchl("
once(anchor,Path("bench/m5_stream_w2map.cu").read_text()+"\n"+anchor)
anchor="                const ELayer &l = layers[B.layer];"
once(anchor,anchor+r'''
                fprintf(stderr,"mask_layer %d %s\n",B.layer,f.c_str());''')
anchor="    for (int seq=0;seq<16;++seq) {"
once(anchor,r'''    if(e.exp_mode || e.share_exp || !e.side_pick || !e.side_batch || !e.card_write ||
       !e.card_experts) die("unsupported W2 run");
    void *vp,*cp;
    CK(cudaGetSymbolAddress(&vp,mask_state));
    CK(cudaGetSymbolAddress(&cp,mask_report));
'''+anchor+r'''
    const int off=0,on=1;
    CK(cudaMemcpyToSymbol(mask_enable,&off,sizeof off));
    CK(cudaMemset(vp,255,sizeof mask_state));
    CK(cudaMemset(cp,0,sizeof mask_report));
    CK(cudaDeviceSynchronize());''')
a=src.index("    void experts_fork_b(")
b=src.index("    void experts_join_b(",a)
old=src[a:b]
new=old.replace("        expert_products(P);",'''        expert_products(P);
        if(P==2){
            mask_reset<<<1,256,0,sm>>>(B.layer,edev[B.layer],dfsrc,dfn);
            mask_track<<<80,256,0,sm>>>(B.layer,(const float4*)ehall,dpix);
        }''')
once(old,new)
once("        finish_prompt<<<29,512>>>","""        CK(cudaMemcpyToSymbol(mask_enable,&on,sizeof on));
        finish_prompt<<<29,512>>>""")
anchor='    if (e.nbatched) fprintf(stderr,'
once(anchor,r'''    CK(cudaDeviceSynchronize());
    mask_end<<<28,512>>>(e.pt);
    unsigned stats[28][7];
    CK(cudaMemcpyFromSymbol(stats,mask_report,sizeof stats));
    for(int li=0;li<28;li++){
        auto v=stats[li];
        fprintf(stderr,"mask_row %d %d %u %u %u %u %u %u %u\n",seq,li,v[0],v[1],v[2],v[3],v[4],v[5],v[6]);
    }
'''+anchor)
Path(".stream-lab/m5_resident_w2map.cu").write_text(src,encoding="utf-8")
