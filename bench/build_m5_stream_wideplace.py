"""Diagnostic full-clock eviction keys for a variable number of slots."""
from build_m5_stream_fastplace import Path,header,body,core,credit,wrapper,optimize


def wide(src,boost):
    s = optimize(src,boost)
    a = s.index("        __shared__ unsigned winners")
    b = s.index("            if (!tid) {\n                unsigned b=best&4095;",a)
    b = s.index("\n",s.index("unsigned b=best&4095;",b))
    # Lexicographic (stamp + credit, slot) packed into 46 bits. No 20-bit
    # cutoff. The engine's underlying 32-bit clock must still not wrap.
    hot = """        using Key = unsigned long long;
        __shared__ Key winners[16], chosen;
        Key keys[16];
        if (!clk || t.etot>8192 || t.etot<512) { if(!tid) t.stat[0]=1; return; }
        #pragma unroll
        for (int j=0;j<16;++j) {
            int i=tid+j*512;
            Key key=~0ull;
            if (i<t.etot) {
                unsigned stamp=t.used[i];
                if (stamp!=clk) key=((Key(stamp)+CREDIT)<<13)|unsigned(i);
            }
            keys[j]=key;
        }
        for (int m=0;m<M;++m) {
            Key k=~0ull;
            #pragma unroll
            for(int j=0;j<16;++j) k=min(k,keys[j]);
            k=warp_min_key(k);
            if(!(tid&31)) winners[tid>>5]=k;
            __syncthreads();
            if(tid<32) {
                Key v=warp_min_key(tid<16?winners[tid]:~0ull);
                if(!tid) chosen=v;
            }
            __syncthreads();
            Key best=chosen;
            #pragma unroll
            for(int j=0;j<16;++j) if(keys[j]==best) keys[j]=~0ull;
            if (!tid) {
                unsigned b=unsigned(best)&8191;"""
    return s[:a]+hot.replace("CREDIT","t.ref[i]" if boost else "0u")+s[b:]


helper = """
__device__ __forceinline__ unsigned long long warp_min_key(unsigned long long v) {
    unsigned hi=unsigned(v>>32);
    unsigned h=__reduce_min_sync(0xffffffff,hi);
    unsigned l=__reduce_min_sync(0xffffffff,hi==h?unsigned(v):~0u);
    return (static_cast<unsigned long long>(h)<<32)|l;
}
"""
kernels = body[:body.index("template<bool Revisit = false>")]+helper+wide(core,False)+wide(credit,True)
wrapper = wrapper.replace("int* misses) {","int* misses,int cap) {").replace(
    "t.ecap=4032; t.etot=4032;","t.ecap=cap; t.etot=cap;")
Path(".stream-lab/m5_stream_wideplace.cu").write_text(header+kernels+wrapper,encoding="utf-8")

from build_m5_stream_place import real,fetch,traffic
traffic = traffic.replace("int* misses) {","int* misses,int cap) {").replace(
    "t.ecap=4032; t.etot=4032;","t.ecap=cap; t.etot=cap;")
Path(".stream-lab/m5_stream_widetraffic.cu").write_text(
    real+body+helper+wide(credit,True)+fetch+traffic,encoding="utf-8")

# One recorded visit per row. Host launch descriptors supply a static
# graph schedule only. All expert IDs and cache decisions remain on GPU.
mtp = traffic.replace("int* misses,int cap)","int* misses,int cap,const int* visits)")
a = mtp.index("    int rounds=")
b = mtp.index("        if(credit)",a)
mtp = mtp[:a]+"""    int rounds=tokens<0 ? -tokens : tokens;
    for(int r=0;r<rounds;++r) {
        const int li=visits[3*r], off=visits[3*r+1], n=visits[3*r+2];
        if(li<0 || li>=29 || off<0 || n<10 || n>1280 || n%10) return -2;
"""+mtp[b:].replace("r%28,ids+r*n","li,ids+off")
Path(".stream-lab/m5_stream_mtptraffic.cu").write_text(
    real+body+helper+wide(credit,True)+fetch+mtp,encoding="utf-8")
