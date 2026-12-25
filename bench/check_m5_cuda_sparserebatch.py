"""CUDA replay with rebatched sparse prompt visits and untouched decode visits."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_sparsecache import gpu,parse,simulate,load


def batch(seq,width):
    # Input [layer,token,choice]. Group complete windows then step the remainder.
    n=seq.shape[1]
    end=n-n%width
    x=seq[:,:end].reshape(28,-1,width*10).transpose(0,1).reshape(-1,width*10)
    x=x.sort(1).values
    keep=torch.nn.functional.pad(x.diff(dim=1)!=0,(1,0),value=True)
    ids=torch.cat((x[keep],seq[:,end:].transpose(0,1).sort(2).values.flatten()))
    sizes=torch.cat((keep.sum(1,dtype=torch.int32),torch.full((28*(n-end),),10,dtype=torch.int32)))
    return ids.int(),sizes


def source(r):
    count=(gpu.LAB/"mtptraces"/r["record"]).stat().st_size//4
    return parse(dict(r,routes=r["digest"],entries=count,prompt=r["length"]),
                 prompt_ids=True,record=r["record"])


def run():
    caps=(1885,2030,2204,2262,5974)
    bonus=torch.zeros((len(caps),29*512),dtype=torch.int32)
    policies=[(cap,0,bonus[0,:0]) for cap in caps]
    cases={}
    for n in (2112,2305,2499,2560):
        series="sparselong16" if n>2305 else "sparsewide16"
        ref=load(f"{series}_{n}_0")
        (ids,sizes),_,cut,_,seq=source(ref)
        prefix=int(sizes[:112].sum())
        suffix=int(sizes[:cut].sum())
        rows={}
        for w in (1,2,3,4,5,6,7,8,9,10,12,16,24,32):
            gpu.check()
            middle,visits=batch(seq[:,2048:],w)
            part=(torch.cat((ids[:prefix],middle,ids[suffix:])),
                  torch.cat((sizes[:112],visits,sizes[cut:])))
            end=112+len(visits)
            m=simulate([part],policies,bonus,activate=end,mtp=True)
            control=w in ((1,4,8) if n>2305 else (1,4,8,16,32))
            if control:
                r=load(f"{series}_{n}_{0 if w==1 else w}")
                actual,_,bound,_,_=source(r)
                if (r["slots"]!=caps[0] or bound!=end or int(m[0].sum())!=r["misses"]
                        or not all(torch.equal(a,b) for a,b in zip(part,actual,strict=True))):
                    raise ValueError((n,w,"reconstructed visits differ from measured"))
            rows[w]=dict(control=control,windows=len(visits)//28,
                         sparse=m[:,112:end].sum(1).tolist(),decode=m[:,end:].sum(1).tolist())
        cases[n]=dict(digest=ref["digest"],rows=rows)
        print(n,[(w,r["windows"],r["sparse"][0]) for w,r in rows.items()],flush=True)
    return dict(device=torch.cuda.get_device_name(),capacities=caps,cases=cases)


if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result=run()
    with Path("bench/m5_stream_cuda_sparserebatch.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
