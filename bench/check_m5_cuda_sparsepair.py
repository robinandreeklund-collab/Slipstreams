"""CUDA transfer screen using same-visit expert overlap in the two-row verifier."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_sparsecache import gpu,parse,simulate,load


def run():
    result={}
    for n in (2499,2560):
        gpu.check()
        row=load(f"sparsedecode16_{n}_4")
        count=(gpu.LAB/"mtptraces"/row["record"]).stat().st_size//4
        part,freq,cut,layers,paired=parse(dict(row,routes=row["digest"],entries=count,prompt=n),
                                         record=row["record"],paired=True)
        for ref in (row,load(f"sparsefit16_{n}")):
            cap=ref["slots"]
            if row["digest"]!=ref["digest"] or not paired.any():
                raise ValueError("unmatched or empty pair trace")
            strengths=[0,28,56,112,224]
            labels=[]
            bonuses=[]
            order=freq[:28*512].argsort(descending=True,stable=True)
            for prompt in (0,112):
                for credit in strengths:
                    bonus=torch.zeros_like(freq,dtype=torch.int32)
                    bonus[order[:cap*5//6]]=prompt
                    bonuses.append(bonus)
                    labels.append(f"prompt{prompt}_pair{credit}")
            m=simulate([part],[(cap,0,bonuses[0][:0])]*len(labels),torch.stack(bonuses),
                       activate=cut,mtp=True,reuse=torch.tensor(strengths*2,dtype=torch.int32),paired=paired)
            d=m[:,cut:]
            key=f"{n}_{cap}"
            old=load("sparsespread")["cases"][key]
            if (int(m[0].sum())!=ref["misses"] or not (m[:,:cut]==m[:1,:cut]).all() or
                    d[[0,5]].sum(1).tolist()!=old["total"][:2] or
                    d[[0,5]][:,layers==28].sum(1).tolist()!=old["draft"][:2]):
                raise ValueError("stock/whole controls failed")
            result[key]=dict(digest=row["digest"],paired=int(paired.sum()),total=d.sum(1).tolist(),
                             draft=d[:,layers==28].sum(1).tolist(),trunk=d[:,layers!=28].sum(1).tolist())
            print(key,result[key]["paired"],result[key]["total"],flush=True)
    return dict(device=torch.cuda.get_device_name(),labels=labels,cases=result)


if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result=run()
    with Path("bench/m5_stream_cuda_sparsepair.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
