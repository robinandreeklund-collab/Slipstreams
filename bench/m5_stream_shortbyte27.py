"""Two-layer, mapped W2 pair refill on the offline fixed-depth short path."""
from pathlib import Path
from m5_stream_splitgrid27 import replace_once
import m5_stream_shortfull27

lab=Path(".stream-lab")
def sources(src):
    s=(src/"serve_m5.cu").read_text(encoding="utf-8")
    e=(src/"m5_scratch27.cu").read_text(encoding="utf-8")
    w=Path("bench/m5_stream_w2cli.cu").read_text()
    w=w[:w.index("__global__ void w2_patch")].replace("unsigned short","unsigned char").replace("1024","2048")
    w=w.replace("pilot_li[2]={-1,-1}","pilot_li[2]={2,4}").replace("[512][32]","[512][64]").replace("first<32","first<64").replace("pilot_count[2][3]","pilot_count[2][4]")
    w+=r"""
__device__ void copy27(const unsigned char *src,unsigned char *dst,int e,int g){
    int lane=threadIdx.x%32;
    const unsigned char *p=src+(e*2048+g)*768;
    #pragma unroll
    for(int k=0;k<6;k++){
        unsigned v=reinterpret_cast<const unsigned*>(p)[k*32+lane];
        #pragma unroll
        for(int j=0;j<4;j++) dst[((k*32+lane)*4+j)*2048+g]=static_cast<unsigned char>(v>>(8*j));
    }
}
__global__ void patch27(int idx,const unsigned char *src,const int *pix,EP *ep,const float2 *h){
    if(!pilot_decode) return;
    int j=blockIdx.y,g=blockIdx.x*4+threadIdx.x/32,e=pix[j],need=0;
    if(!(threadIdx.x%32)){
        float2 a=h[j*2048+g];
        unsigned bit=1u<<(g%32);
        need=(a.x!=0 || a.y!=0) && !(atomicOr(&pilot_valid[idx][e][g/32],bit)&bit);
        if(need && pilot_decode==2) atomicAdd(&pilot_count[idx][2],1u);
    }
    if(__shfl_sync(0xffffffffu,need,0))
        copy27(src,(unsigned char*)(ep[j/10].p[j%10]+e1c+e1s),e,g);
}
__global__ void repair27(PlaceTab t,int li,int idx,const unsigned char *src){
    int e=blockIdx.y,pl=t.place[li*512+e];
    if(pl<0) return;
    if(t.owner[pl]!=li*512+e) asm("trap;");
    auto dst=(unsigned char*)(t.pool[pl/t.ecap]+size_t(pl%t.ecap)*eBYTES+e1c+e1s);
    for(int g=blockIdx.x*4+threadIdx.x/32;g<2048;g+=gridDim.x*4){
        if(pilot_valid[idx][e][g/32]&(1u<<(g%32))) continue;
        if(!(threadIdx.x%32) && pilot_decode==2) atomicAdd(&pilot_count[idx][3],1u);
        copy27(src,dst,e,g);
    }
}
__global__ void guard27(){ if(pilot_decode) asm("trap;"); }
"""
    anchor="__global__ void k_fetchl("
    e=replace_once(e,anchor,w+"\n"+anchor)
    anchor="        if (split_refill && P == 2) {"
    e=replace_once(e,anchor,r"""
        const int idx27=pilot_index(B.layer);
        if(idx27>=0 && split_refill && P==2){
            ++half_sites;
            w2_prime<<<32,BT,0,sm>>>(dfsrc,dfdst,dfn,edev[B.layer],idx27);
            k_exp1<<<dim3(1280,2),256,0,sm>>>(dep,zq,ehall,bf,act_quant);
            patch27<<<dim3(512,20),128,0,sm>>>(idx27,pilot_dev[idx27],dpix,dep,(float2*)ehall);
            k_exp2<<<dim3(768,2),320,0,sm>>>(dep,ehall,r);
        } else if (split_refill && P == 2) {""")
    for anchor in ("            k_fetchl<<<128, BT, 0, sm>>>(dfsrc, dfdst, dfn);","            k_fetchl<<<fork_fetch_blocks, BT, 0, sm>>>(dfsrc, dfdst, dfn);","        k_fetchl<<<fork_fetch_blocks, BT, 0, sm>>>(dfsrc, dfdst, dfn);"):
        e=replace_once(e,"\n"+anchor,"\n        if(pilot_index(B.layer)>=0) guard27<<<1,1,0,sm>>>();\n"+anchor)
    anchor="if (warm_g) sv.e.warm_graphs(sv.sparse_ids);"
    s=replace_once(s,anchor,r"""
    const char *byte27=getenv("M5_BYTE27");
    if (!byte27 || script.empty() || !sv.fetch_stats || !sv.e.split_refill ||
        (strcmp(byte27,"0") && strcmp(byte27,"1") && strcmp(byte27,"2"))) return 2;
    m5::pilot_on=atoi(byte27)!=0;
    for(int i=0;i<2;++i){
        int li=m5::pilot_li[i];
        if(!sv.e.edev[li]) return 2;
        void *h,*dev;
        CK(cudaHostAlloc(&h,size_t(512)*m5::e2c,cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&dev,h,0));
        m5::pilot_dev[i]=(unsigned char*)dev;
        m5::w2_layout<<<dim3(64,24,512),256>>>(sv.e.edev[li],m5::pilot_dev[i]);
        CK(cudaDeviceSynchronize());
    }
    fprintf(stderr,"byte27 mode=%s\n",byte27);
    """+anchor)
    anchor="            int active27=!strcmp(getenv(\"M5_CREDIT27\"),\"116\");"
    s=replace_once(s,anchor,r"""
            if(m5::pilot_on){
                int mode=atoi(getenv("M5_BYTE27"));
                void *vp,*cp;
                CK(cudaGetSymbolAddress(&vp,m5::pilot_valid));
                CK(cudaGetSymbolAddress(&cp,m5::pilot_count));
                CK(cudaMemset(vp,255,sizeof m5::pilot_valid));
                CK(cudaMemset(cp,0,sizeof m5::pilot_count));
                CK(cudaDeviceSynchronize());
                CK(cudaMemcpyToSymbol(m5::pilot_decode,&mode,sizeof mode));
            }
"""+anchor)
    anchor="                const FetchStats after = fetch_snapshot();"
    s=replace_once(s,anchor,anchor+r"""
                if(m5::pilot_on){
                    CK(cudaDeviceSynchronize());
                    const auto begin27=clk::now();
                    for(int i=0;i<2;++i)
                        m5::repair27<<<dim3(32,512),128>>>(e.pt,m5::pilot_li[i],i,m5::pilot_dev[i]);
                    CK(cudaDeviceSynchronize());
                    int off=0;
                    CK(cudaMemcpyToSymbol(m5::pilot_decode,&off,sizeof off));
                    const double repair_ms=ms(begin27,clk::now());
                    unsigned stats[2][4];
                    CK(cudaMemcpyFromSymbol(stats,m5::pilot_count,sizeof stats));
                    for(int i=0;i<2;i++){
                        auto v=stats[i];
                        fprintf(stderr,"repair27 %s %d %u %u %u %u %.6f\n",job->id.c_str(),m5::pilot_li[i],v[0],v[1],v[2],v[3],repair_ms);
                    }
                }
""")
    return s,e

src=lab/"shortfull27"
dest=lab/"shortbyte27"
dest.mkdir(exist_ok=True)
s,e=sources(src)
(dest/"serve_m5.cu").write_text(s,encoding="utf-8")
(dest/"m5_scratch27.cu").write_text(e,encoding="utf-8")
(lab/"build-shortbyte27.cmd").write_text(
    (lab/"build-shortfull27.cmd").read_text().replace("shortfull27","shortbyte27"),encoding="ascii")
