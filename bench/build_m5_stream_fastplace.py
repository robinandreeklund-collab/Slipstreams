"""Diagnostic 4032-slot placement with bounded 20-bit timestamps and register keys."""
from build_m5_stream_place import Path,header,body,core,credit,wrapper,real,fetch,traffic


def optimize(src,boost):
    # All accesses in a visit have already been touched. Each miss removes
    # one eligible victim; no new entry can be evicted during this visit.
    start = src.index("    } else\n    for (int m = 0; m < M;")
    end = src.index("            const int pl = (int)(b &",start)
    tail = src[end:].replace("if ((uint32_t)(b >> 32) == clk)", "if (t.used[pl] == clk)")
    tail = tail.replace("        __syncthreads();\n    }\n    if (tid == 0) {", """        __syncthreads();
        }
    }
    if (tid == 0) {""",1)
    hot = """    } else if (M) {
        __shared__ unsigned winners[16], chosen;
        unsigned keys[8];
        if (clk>=1048463 || t.etot!=4032) { if(!tid) t.stat[0]=1; return; }
        #pragma unroll
        for (int j=0;j<8;++j) {
            int i=tid+j*512;
            unsigned key=~0u;
            if (i<4032) {
                unsigned stamp=t.used[i];
                if (stamp!=clk) key=((stamp+CREDIT)<<12)|unsigned(i);
            }
            keys[j]=key;
        }
        for (int m=0;m<M;++m) {
            unsigned k=~0u;
            #pragma unroll
            for(int j=0;j<8;++j) k=min(k,keys[j]);
            k=__reduce_min_sync(0xffffffff,k);
            if(!(tid&31)) winners[tid>>5]=k;
            __syncthreads();
            if(tid<32) {
                unsigned v=__reduce_min_sync(0xffffffff,tid<16?winners[tid]:~0u);
                if(!tid) chosen=v;
            }
            __syncthreads();
            unsigned best=chosen;
            #pragma unroll
            for(int j=0;j<8;++j) if(keys[j]==best) keys[j]=~0u;
            if (!tid) {
                unsigned b=best&4095;
"""
    return src[:start]+hot.replace("CREDIT","t.ref[i]" if boost else "0u")+tail


kernels = body[:body.index("template<bool Revisit = false>")]+optimize(core,False)+optimize(credit,True)
for name,code in (("fastplace",header+kernels+wrapper),("fasttraffic",real+kernels+fetch+traffic)):
    Path(".stream-lab/m5_stream_"+name+".cu").write_text(code,encoding="utf-8")

# Matched original LRU vs register-based credit, including actual decode fetch.
Path(".stream-lab/m5_stream_abtraffic.cu").write_text(
    real+body+optimize(credit,True)+fetch+traffic,encoding="utf-8")
