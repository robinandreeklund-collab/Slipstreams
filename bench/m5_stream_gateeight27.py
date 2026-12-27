"""Offline-only mixed-width verifier. Both scalar and two-row paths refill W2."""
from m5_stream_splitgrid27 import replace_once
from m5_stream_shortfour27 import build
import m5_stream_shortbyte27 as byte
import m5_stream_shortmap27 as probe
import m5_stream_widegate27

lab=byte.lab
src=lab/"widegate27"
s,e=probe.sources(src)
a=e.index("    void experts_fork(Block &B)")
b=e.index("    void experts_join(Block &B)",a)
anchor="        exps(dep, 1);"
e=e[:a]+replace_once(e[a:b],anchor,anchor+r"""
        mask_reset<<<1,256,0,sm>>>(B.layer,edev[B.layer],dfsrc,dfn);
        mask_track<<<40,256,0,sm>>>(B.layer,(const float4*)ehall,dpix);
        duo27_reset<<<1,256,0,sm>>>(B.layer,edev[B.layer],dfsrc,dfn);
        duo27_track<<<80,256,0,sm>>>(B.layer,(const float2*)ehall,dpix);
""")+e[b:]
dest=lab/"gatemap27"
dest.mkdir(exist_ok=True)
(dest/"serve_m5.cu").write_text(s,encoding="utf-8")
(dest/"m5_scratch27.cu").write_text(e,encoding="utf-8")
(lab/"build-gatemap27.cmd").write_text(
    (lab/"build-widegate27.cmd").read_text().replace("widegate27","gatemap27"),encoding="ascii")

s,e=byte.sources(src)
a=e.index("    void experts_fork(Block &B)")
b=e.index("    void experts_join(Block &B)",a)
part=e[a:b]
start=part.index("        if(pilot_index(B.layer)>=0)")
end=part.index("        k_rms<<<",start)
part=part[:start]+r"""
        const int idx27=pilot_index(B.layer);
        if(idx27>=0){
            w2_prime<<<32,BT,0,sm>>>(dfsrc,dfdst,dfn,edev[B.layer],idx27);
            k_exp1<<<dim3(1280,1),256,0,sm>>>(dep,zq,ehall,bf,act_quant);
            patch27<<<dim3(512,10),128,0,sm>>>(idx27,pilot_dev[idx27],dpix,dep,(float2*)ehall);
            k_exp2<<<dim3(768,1),320,0,sm>>>(dep,ehall,r);
        } else {
            k_fetchl<<<fork_fetch_blocks, BT, 0, sm>>>(dfsrc, dfdst, dfn);
            exps(dep, 1);
        }
"""+part[end:]
e=e[:a]+part+e[b:]
anchor="    m5::pilot_on=atoi(byte27)!=0;"
s=replace_once(s,anchor,r"""
    if(!sv.e.side_pick || !sv.e.side_batch || sv.e.exp_mode || sv.e.share_exp || sv.e.time_forks)
        m5::die("unsupported scalar expert path");
"""+anchor)
build("gateeight27",(0,1,2,3,4,5,8,27),inputs=(s,e))
