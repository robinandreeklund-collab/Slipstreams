"""Profile-picked layers 2 and 4. Only restore groups that were never requested."""
from pathlib import Path
from build_m5_stream_w2cli import src

a=src.index("__global__ void w2_finish(")
b=src.index("__global__ void w2_guard",a)
src=src[:a]+r"""
__global__ void w2_finish(PlaceTab t,int li,int idx,const unsigned short *src){
    int e=blockIdx.y,pl=t.place[li*512+e];
    if(pl<0) return;
    if(t.owner[pl]!=li*512+e) asm("trap;");
    int w=blockIdx.x;
    unsigned missing=~pilot_valid[idx][e][w];
    if(!missing) return;
    if(!threadIdx.x){
        bool first=true;
        for(int i=0;i<w;i++) first &= pilot_valid[idx][e][i]==~0u;
        if(first) atomicAdd(&pilot_count[idx][2],1u);
        atomicAdd(&repair_groups[idx],unsigned(__popc(missing)));
    }
    auto dst=(unsigned short*)(t.pool[pl/t.ecap]+size_t(pl%t.ecap)*eBYTES+e1c+e1s);
    while(missing){
        int g=w*32+__ffs(missing)-1;
        #pragma unroll
        for(int r=threadIdx.x;r<768;r+=256) dst[r*1024+g]=src[(e*1024+g)*768+r];
        missing&=missing-1;
    }
}
"""+src[b:]
for old,new in (('f=="layers.64."','f=="layers.9."'),('f=="layers.66."','f=="layers.14."'),
                ('__device__ unsigned pilot_count','__device__ unsigned repair_groups[2];\n__device__ unsigned pilot_count'),
                ('(e.pt,pilot_li[i],i);','(e.pt,pilot_li[i],i,pilot_dev[i]);'),
                ('    CK(cudaMemset(cp,0,sizeof pilot_count));','''    unsigned groups[2]={};
    CK(cudaMemcpyToSymbol(repair_groups,groups,sizeof groups));
    CK(cudaMemset(cp,0,sizeof pilot_count));'''),
                ('        unsigned stats[2][3];',r'''        CK(cudaMemcpyFromSymbol(groups,repair_groups,sizeof groups));
        fprintf(stderr,"repair_groups %d %u %u\n",seq,groups[0],groups[1]);
        unsigned stats[2][3];''')):
    if src.count(old)!=1:
        raise ValueError(old)
    src=src.replace(old,new)
Path(".stream-lab/m5_resident_w2target.cu").write_text(src,encoding="utf-8")
