"""Reuse the actual k_exp1 arithmetic with independent cold expert pointers."""
from pathlib import Path
src = Path("engine/m5.cu").read_text(encoding="utf-8")
a = src.index("__global__ void k_exp1(")
b = src.index("\n}",a)+2
body = src[a:b]
for old,new in (("const EP *epp","const uint8_t *base"),
                ("const EP &ep = epp[blockIdx.y];","const uint8_t *expert=base+blockIdx.y*3342336;"),
                ("blockIdx.y * mEK * mEH","blockIdx.y * mEH"),("ep.p[k]","expert")):
    if old not in body:
        raise ValueError(old)
    body = body.replace(old,new)
kernel = Path("bench/m5_stream_w2project.cu").read_text()
kernel = kernel.replace("int project(","int cold(").replace("const float2 *h,\n              int count","float2 *h,\n              int count").replace("float *tmp,float *out)","float *tmp,float *out,const float *z)")
anchor = "    if(mode==1) fetch"
assert kernel.count(anchor)==1
kernel = kernel.replace(anchor,"""    m5::k_exp1<<<dim3(128,count),256,0,stream>>>((const uint8_t*)dst,z,(float*)h,0,1);
"""+anchor)
Path(".stream-lab/w2cold.cu").write_text(src[:a]+body+"\n}\n"+kernel,encoding="utf-8")
