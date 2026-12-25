static_assert(eBYTES==3342336 && mEK==10 && mE==512 && mEL==768 && mEH==4096);
static int pilot_li[2]={-1,-1};
static unsigned short *pilot_dev[2]={};
static bool pilot_on=false;
static int pilot_index(int li){return !pilot_on ? -1 : li==pilot_li[0]?0:li==pilot_li[1]?1:-1;}
__device__ int pilot_decode=0;
__device__ unsigned pilot_valid[2][512][32];
__device__ unsigned pilot_count[2][3];
// Original host copy stays intact. Only transpose W2 codes for selected layers.
__global__ void w2_layout(const unsigned char *src,unsigned short *dst){
    __shared__ unsigned short tile[32][33];
    int row0=blockIdx.y*32,g0=blockIdx.x*32,e=blockIdx.z;
    int x=threadIdx.x%32,y=threadIdx.x/32;
    auto w=(const unsigned short*)(src+size_t(e)*eBYTES+e1c+e1s);
    for(int i=y;i<32;i+=8) tile[i][x]=w[(row0+i)*1024+g0+x];
    __syncthreads();
    for(int i=y;i<32;i+=8) dst[(e*1024+g0+i)*768+row0+x]=tile[x][i];
}
__global__ void w2_prime(const uint8_t *const *src,uint8_t *const *dst,const int *fn,
                         const uint8_t *base,int idx){
    int first=blockIdx.x*blockDim.x+threadIdx.x;
    if(!pilot_decode){
        for(int j=0;j<*fn;j++){
            const auto s=(const uint4*)src[j]; auto d=(uint4*)dst[j];
            for(int i=first;i<208896;i+=gridDim.x*blockDim.x) d[i]=s[i];
        }
        return;
    }
    if(!first){atomicAdd(&pilot_count[idx][0],1u); atomicAdd(&pilot_count[idx][1],unsigned(*fn));}
    for(int j=0;j<*fn;j++){
        const auto s=(const uint4*)src[j]; auto d=(uint4*)dst[j];
        if(first<32){
            size_t e=(src[j]-base)/eBYTES;
            if(e>=512 || src[j]!=base+e*eBYTES) asm("trap;");
            pilot_valid[idx][e][first]=0;
        }
        for(int i=first;i<110592;i+=gridDim.x*blockDim.x){
            int k=i+(i>=104448?98304:0);
            d[k]=s[k];
        }
    }
}
__global__ void w2_patch(int idx,const unsigned short *src,const int *pix,EP *ep,const float2 *h){
    if(!pilot_decode) return;
    int j=blockIdx.y,g=blockIdx.x,e=pix[j];
    __shared__ int need;
    if(!threadIdx.x){
        float2 a=h[j*2048+2*g],b=h[j*2048+2*g+1];
        unsigned bit=1u<<(g%32);
        need=(a.x!=0 || a.y!=0 || b.x!=0 || b.y!=0) &&
             !(atomicOr(&pilot_valid[idx][e][g/32],bit)&bit);
    }
    __syncthreads();
    if(!need) return;
    auto dst=(unsigned short*)(ep[j/10].p[j%10]+e1c+e1s);
    #pragma unroll
    for(int r=threadIdx.x;r<768;r+=128) dst[r*1024+g]=src[(e*1024+g)*768+r];
}
// Restore resident partials before any different graph or next prompt.
// Evicted experts have no place. A later cold assignment initializes its mask.
__global__ void w2_finish(PlaceTab t,int li,int idx){
    int e=blockIdx.y,pl=t.place[li*512+e];
    if(pl<0) return;
    if(t.owner[pl]!=li*512+e) asm("trap;");
    bool full=true;
    for(int i=0;i<32;i++) full &= pilot_valid[idx][e][i]==~0u;
    if(full) return;
    auto dst=(uint4*)(t.pool[pl/t.ecap]+size_t(pl%t.ecap)*eBYTES+e1c+e1s);
    auto src=(const uint4*)(t.host[li]+size_t(e)*eBYTES+e1c+e1s);
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    if(!j) atomicAdd(&pilot_count[idx][2],1u);
    for(;j<98304;j+=blockDim.x*gridDim.x) dst[j]=src[j];
}
__global__ void w2_guard(int idx){
    if(pilot_count[idx][1]) asm("trap;");
}
