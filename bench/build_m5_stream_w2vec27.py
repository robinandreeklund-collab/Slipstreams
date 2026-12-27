"""Three eight-byte loads per lane for each 768-byte selected W2 slab."""
from pathlib import Path
import build_m5_stream_w2pair27
from m5_stream_splitgrid27 import replace_once

s=Path(".stream-lab/w2pair27.cu").read_text(encoding="utf-8")
a=s.index("__global__ void scatter_pair27")
b=s.index('extern "C"',a)
kernel=s[a:b].replace("scatter_pair27","scatter_vec27")
kernel=kernel[:kernel.index("    #pragma unroll")]+r"""
    #pragma unroll
    for(int k=0;k<3;k++){
        uint2 v=reinterpret_cast<const uint2*>(p)[k*32+lane];
        #pragma unroll
        for(int j=0;j<4;j++){
            q[((k*32+lane)*8+j)*2048]=static_cast<unsigned char>(v.x>>(8*j));
            q[((k*32+lane)*8+j+4)*2048]=static_cast<unsigned char>(v.y>>(8*j));
        }
    }
}
"""
s=s[:b]+kernel+s[b:]
s=replace_once(s,"if(partial==2){",r"""if(partial==3){
            scatter_vec27<<<dim3(512,20),128,0,stream>>>((const unsigned char*)dev,(unsigned char*)dst,
                ids+i,slots+i,h,valid,counts?counts+i:nullptr);
        } else if(partial==2){""")
Path(".stream-lab/w2vec27.cu").write_text(s,encoding="utf-8")
