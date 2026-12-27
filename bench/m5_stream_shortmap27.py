"""Profile actual W2 demand with 2 and 4 channel groups in the split CUDA path."""
from pathlib import Path
from m5_stream_splitgrid27 import replace_once
import m5_stream_shortfull27

lab=Path(".stream-lab")
def sources(src):
    s=(src/"serve_m5.cu").read_text(encoding="utf-8")
    e=(src/"m5_scratch27.cu").read_text(encoding="utf-8")
    four=Path("bench/m5_stream_w2map.cu").read_text()
    two=four.replace("mask_","duo27_").replace("[512][32]","[512][64]").replace("*fn*32","*fn*64").replace("j/32","j/64").replace("j%32","j%64")
    two=two.replace("float4","float2").replace("blockIdx.x/4","blockIdx.x/8").replace("blockIdx.x%4","blockIdx.x%8").replace("j*1024","j*2048").replace(" || a.z!=0 || a.w!=0","").replace("i<32","i<64")
    anchor="__global__ void k_fetchl("
    e=replace_once(e,anchor,four+"\n"+two+"\n"+anchor)
    anchor="            CK(cudaStreamWaitEvent(sm,w2_ready,0));"
    e=replace_once(e,anchor,anchor+r"""
            mask_reset<<<1,256,0,sm>>>(B.layer,edev[B.layer],dfsrc,dfn);
            mask_track<<<80,256,0,sm>>>(B.layer,(const float4*)ehall,dpix);
            duo27_reset<<<1,256,0,sm>>>(B.layer,edev[B.layer],dfsrc,dfn);
            duo27_track<<<160,256,0,sm>>>(B.layer,(const float2*)ehall,dpix);
""")
    anchor="            int active27=!strcmp(getenv(\"M5_CREDIT27\"),\"116\");"
    end="                const FetchStats after = fetch_snapshot();"
    for name in ("mask","duo27"):
        s=replace_once(s,anchor,r"""
            {
                void *vp,*cp;
                const int on=1;
                CK(cudaGetSymbolAddress(&vp,m5::NAME_state));
                CK(cudaGetSymbolAddress(&cp,m5::NAME_report));
                CK(cudaMemset(vp,255,sizeof m5::NAME_state));
                CK(cudaMemset(cp,0,sizeof m5::NAME_report));
                CK(cudaMemcpyToSymbol(m5::NAME_enable,&on,sizeof on));
            }
""".replace("NAME",name)+anchor)
        s=replace_once(s,end,end+r"""
                {
                    const int off=0;
                    CK(cudaDeviceSynchronize());
                    CK(cudaMemcpyToSymbol(m5::NAME_enable,&off,sizeof off));
                    m5::NAME_end<<<28,512>>>(e.pt);
                    unsigned stats[28][7];
                    CK(cudaMemcpyFromSymbol(stats,m5::NAME_report,sizeof stats));
                    for(int li=0;li<28;li++) {
                        auto v=stats[li];
                        fprintf(stderr,"NAME_row %s %d %u %u %u %u %u %u %u\n",job->id.c_str(),li,v[0],v[1],v[2],v[3],v[4],v[5],v[6]);
                    }
                }
""".replace("NAME",name))
    return s,e

src=lab/"shortfull27"
dest=lab/"shortmap27"
dest.mkdir(exist_ok=True)
s,e=sources(src)
(dest/"serve_m5.cu").write_text(s,encoding="utf-8")
(dest/"m5_scratch27.cu").write_text(e,encoding="utf-8")
(lab/"build-shortmap27.cmd").write_text(
    (lab/"build-shortfull27.cmd").read_text().replace("shortfull27","shortmap27"),encoding="ascii")
