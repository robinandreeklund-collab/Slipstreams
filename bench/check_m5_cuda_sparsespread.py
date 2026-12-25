"""CUDA replay of causal prompt-only retention on verified 256-token traces."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_sparserebatch import source,gpu,simulate,load


def run():
    cases={}
    for n in (2499,2560):
        gpu.check()
        row=load(f"sparsedecode16_{n}_4")
        larger=load(f"sparsefit16_{n}")
        if row["digest"]!=larger["digest"] or row["generated"]!=256:
            raise ValueError("unmatched controls")
        part,freq,cut,layers,seq=source(row)
        counts=[("whole",freq)]
        for size in (128,512):
            recent=torch.bincount(seq[:,-size:].flatten(),minlength=29*512)
            counts.extend([(f"last{size}",recent),(f"blend{size}",freq*size+recent*n)])
        # Favor experts occurring in many distinct 32-token blocks over local bursts.
        block=(torch.arange(n)//32)[None,:,None]
        ids=torch.unique(block*16384+seq)
        spread=torch.bincount(ids%16384,minlength=29*512)
        counts.append(("spread",spread*(n+1)+freq))
        if not torch.equal(torch.bincount(seq.flatten(),minlength=29*512),freq):
            raise ValueError("prefill count drift")
        for r in (row,larger):
            cap=r["slots"]
            labels=["stock"]
            values=[torch.zeros_like(freq,dtype=torch.int32)]
            for name,count in counts:
                order=count[:28*512].argsort(descending=True,stable=True)
                for strength in (112,224):
                    bonus=torch.zeros_like(values[0])
                    selected=order[:cap*5//6]
                    bonus[selected[count[selected]>0]]=strength
                    values.append(bonus)
                    labels.append(f"{name}_{strength}")
            m=simulate([part],[(cap,0,values[0][:0])]*len(values),torch.stack(values),activate=cut,mtp=True)
            d=m[:,cut:]
            trunk=d[:,layers!=28]
            draft=d[:,layers==28]
            profile=load(f"{'verifierfit' if cap==2262 else 'verifierticks'}_{n}_0")
            if (int(m[0].sum())!=r["misses"] or not (m[:,:cut]==m[:1,:cut]).all() or
                    int(trunk[0].sum())!=profile["ticks"]["misses"] or trunk.shape[1]!=28*r["rounds"]):
                raise ValueError("unmatched verifier replay")
            key=f"{n}_{cap}"
            cases[key]=dict(digest=row["digest"],total=d.sum(1).tolist(),draft=draft.sum(1).tolist(),
                            trunk=trunk.sum(1).tolist(),late=trunk[:,trunk.shape[1]//2:].sum(1).tolist())
            print(key,cases[key]["total"],flush=True)
    return dict(device=torch.cuda.get_device_name(),labels=labels,cases=cases)


if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result=run()
    with Path("bench/m5_stream_cuda_sparsespread.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
