"""Lossless row2 transport pilot, one layer, pinned host to native GPU layout."""
import ctypes
import json
from pathlib import Path
import statistics
import sys
import torch
import check_m5_cuda_panel as gpu

C,S,P=1572864,98304,28672


def pack(raw,rows):
    x=raw[:,C:].reshape(-1,S//rows)
    base=x.amin(1)
    delta=x-base[:,None]
    ids=torch.where((base==0)|(delta.amax(1)>3))[0]
    if len(ids)>65536:
        raise ValueError("exception overflow")
    esc=torch.zeros(max(1,len(ids)),128,dtype=torch.uint8)
    esc[:len(ids),:x.shape[1]]=x[ids]
    base[ids]=0
    d=delta[:,::4]|(delta[:,1::4]<<2)|(delta[:,2::4]<<4)|(delta[:,3::4]<<6)
    d[ids]=0
    indices=torch.arange(len(ids))
    d[ids,0]=indices.byte()
    d[ids,1]=(indices>>8).byte()
    out=torch.zeros(len(raw),C+P,dtype=torch.uint8)
    out[:,:C]=raw[:,:C]
    out[:,C:C+rows]=base.view(len(raw),rows)
    out[:,C+rows:C+rows+S//4]=d.view(len(raw),S//4)
    return out,esc,len(ids)


def load_plane(store,k,rows):
    host=torch.empty(512,C+S,device="cpu",dtype=torch.uint8,pin_memory=True)
    for e in range(512):
        if e%32==0:
            gpu.check()
        name=f"{store.mixed_prefix}.experts.{e}.{k}.weight"
        for suffix,dst in (("",host[e,:C]),("_scale",host[e,C:])):
            data=store.raw(name+suffix)[0]
            if suffix and tuple(data.shape)!=(rows,S//rows):
                raise ValueError(f"scale shape {data.shape}")
            buf=memoryview(data).cast("B")
            if len(buf)!=len(dst):
                raise ValueError("layout")
            dst.copy_(torch.frombuffer(bytearray(buf),dtype=torch.uint8))
    return host


def measure(fn,store,k,rows,reverse=False,replay=None,scatter=False,destination=None):
    host=load_plane(store,k,rows)
    raw=host.to("cuda")
    coded,esc,n=pack(raw,rows)
    packed=torch.empty(coded.shape,dtype=torch.uint8,device="cpu",pin_memory=True)
    packed.copy_(coded)
    del coded
    out=torch.empty_like(raw) if destination is None else destination
    if out.shape!=raw.shape or out.dtype!=raw.dtype or not out.is_contiguous():
        raise ValueError('invalid native destination')
    stream=torch.cuda.current_stream()
    if not (host.is_pinned() and packed.is_pinned() and out.is_cuda and esc.is_cuda):
        raise ValueError("bad CUDA buffers")
    if scatter:
        # Mirrored permutation keeps each native slot comparable to raw.
        ids=(torch.arange(512,dtype=torch.int64)*179+71)%512
        if ids.unique().numel()!=512:
            raise ValueError("invalid permutation")
        ptrs=[(ids*t.stride(0)+t.data_ptr()).contiguous() for t in (host,packed,out)]
        if not all(t.is_cuda and t.dtype==torch.int64 for t in ptrs):
            raise ValueError("CUDA list required")
    def launch(arm,start,count,blocks,transfer=None):
        src=(host,packed)[arm]
        if start+count>512:
            raise ValueError("bad CUDA buffers")
        sp,dp=(ptrs[arm],ptrs[2]) if scatter else (src,out)
        rc=fn((stream if transfer is None else transfer).cuda_stream,sp[start].data_ptr(),dp[start].data_ptr(),esc.data_ptr(),count,rows,arm,blocks)
        if rc:
            raise ValueError(rc)
    results={}
    for blocks in (64,128):
        for arm in (0,1):
            gpu.check()
            out.fill_(255)
            launch(arm,0,512,blocks)
            if not torch.equal(raw,out):
                raise ValueError((k,arm,blocks,"byte mismatch"))
        if replay:
            results=replay(launch,stream,out,raw,k)
            break
        for count in (1,4,8):
            graphs=[]
            for arm in (0,1):
                g=torch.cuda.CUDAGraph()
                with torch.cuda.graph(g,stream=stream):
                    for j in range(64):
                        launch(arm,((j*37)%64 if reverse else j)*count,count,blocks)
                graphs.append(g)
            samples=[[],[]]
            a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
            for i,arm in enumerate((0,1,0,1,1,0,1,0,0,1)):
                gpu.check()
                if reverse:
                    arm=1-arm
                a.record()
                graphs[arm].replay()
                b.record()
                b.synchronize()
                if i>=2:
                    samples[arm].append(a.elapsed_time(b)*1000/64)
            if not torch.equal(raw,out):
                raise ValueError("graph output")
            results[f"{blocks}_{count}"]=samples
            print(k,blocks,count,[round(statistics.median(x),2) for x in samples],flush=True)
    return dict(exceptions=n,verified_bytes=raw.numel(),**({"traces":results} if replay else {"samples_us":results}))


def main(series="rowfetch",reverse=False,replay=None):
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.25)
    torch.set_num_threads(1)
    fn=ctypes.CDLL(str((gpu.LAB/f"m5_stream_{series}.dll").resolve())).rowfetch
    fn.argtypes=[ctypes.c_void_p]*4+[ctypes.c_int]*4
    fn.restype=ctypes.c_int
    with torch.inference_mode(),torch.device("cuda"),torch.cuda.stream(torch.cuda.Stream()):
        store=gpu.Store({"records":{}})
        result=dict(device=torch.cuda.get_device_name(),prefix=store.mixed_prefix,
                    native=C+S,packed=C+P)
        for k,rows in (("w1",4096),("w2",768)):
            result[k]=measure(fn,store,k,rows,reverse,replay,scatter=series=="rowlist")
    if replay:
        series+="trace"
    if reverse:
        series+="rev"
        result["reverse"]=True
    with Path(f"bench/m5_stream_cuda_{series}.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__=="__main__":
    main()
