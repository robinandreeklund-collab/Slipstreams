"""Offline-only attribution of rejected speculative rows on frozen GPU traces."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_sparsecache import gpu,parse,simulate,load


def analyze(n):
    r=load(f"draftlog_{n}")
    count=(gpu.LAB/"mtptraces"/r["record"]).stat().st_size//4
    part,_,cut,layers,visits,ids=parse(dict(r,routes=r["digest"],entries=count,prompt=n),
                                     record=r["record"],schedule=True)
    rounds=r["rounds"]
    pos,ok,confidence=torch.tensor(r["draft_log"],dtype=torch.float64).T
    if (pos[0]!=n or not torch.equal(pos.diff(),1+ok[:-1]) or
            not r["generated"]-1<=pos[-1]+1+ok[-1]-n<=r["generated"] or not ((confidence>=0)&(confidence<=1)).all()):
        raise ValueError("round alignment")
    visits=visits.to("cuda")
    trunk=layers!=28
    if (not torch.equal(layers[trunk],torch.arange(28).repeat(rounds))
            or not (visits[cut:,2][trunk]==20).all()):
        raise ValueError("trunk alignment")
    rows=torch.arange(len(visits)).repeat_interleave(visits[:,2])
    keys=rows*16384+visits[rows,0]*512+ids
    second=(torch.arange(len(ids))-visits[rows,1])>=10
    bonus=torch.zeros(2,29*512,dtype=torch.int32)
    policies=[(cap,0,bonus[0,:0]) for cap in (2262,5974)]
    def replay(p):
        return simulate([p],policies,bonus,activate=cut,mtp=True)
    base=replay(part)
    if base.sum(1).tolist()!=[load(f"sparsefetch16_{n}" if n>2100 else f"fetchrepeat16_{n}_64")["misses"],r["misses"]]:
        raise ValueError("miss drift")
    def omit(mask):
        # Keep each anchor and all draft calls unchanged. Not an online policy.
        drop=torch.zeros(len(visits),dtype=torch.bool)
        drop[cut:][trunk]=mask.repeat_interleave(28)
        unique=torch.unique(keys[~(second&drop[rows])],sorted=True)
        sizes=torch.bincount(unique//16384,minlength=len(visits)).int()
        assert torch.equal(sizes[:cut],part[1][:cut]) and sizes.min()>=10
        delta=base-replay((unique.remainder(16384).int(),sizes))
        return dict(rounds=int(mask.sum()),accepted=int(ok[mask].sum()),net_misses_saved=delta.sum(1).tolist())
    out=dict(digest=r["digest"],rounds=rounds,accepted=int(ok.sum()),
             after_reject=[int((ok[:-1]==0).sum()),int(ok[1:][ok[:-1]==0].sum())],
             after_accept=[int((ok[:-1]==1).sum()),int(ok[1:][ok[:-1]==1].sum())],
             rejected_only=omit(ok==0),below_30=omit(confidence<.3),below_50=omit(confidence<.5))
    print(n,rounds,out["accepted"],out["rejected_only"],out["below_50"],flush=True)
    return out


if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result=dict(device=torch.cuda.get_device_name(),slots=[2262,5974],offline_only=True,
                    cases={str(n):analyze(n) for n in (2499,2560,2052,2054)})
    with Path("bench/m5_stream_cuda_draftcost.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
