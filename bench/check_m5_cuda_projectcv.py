"""Compare expert allocation before and after the actual routed norm and up projection."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_jointrank import run,gpu

def audit(layer,exact=False):
    model,pre,z,r,original,packed,error=run(layer,return_terms=True)
    lengths=[]
    for source,keys in (("cal65" if layer==65 else "calwide","calwide_ids"),("calplus","calplus_ids")):
        cases=gpu.load("cuda_"+source)["cases"]
        lengths.extend(cases[k]["positions"] for k in gpu.load(keys))
    if len(lengths)!=16 or sum(lengths)!=len(z) or not z.is_cuda:
        raise ValueError("invalid calibration")
    labels=torch.repeat_interleave(torch.arange(16),torch.tensor(lengths))
    _,identity=torch.unique(z,dim=0,return_inverse=True)
    order=r.argsort(1)
    def accumulate(parts):
        # Same ascending expert order as the reference model.
        out=torch.zeros_like(parts[:,0])
        for i in range(10):
            out+=parts[torch.arange(len(parts)),order[:,i]]
        return out
    def project(x):
        norm=model.rms_norm(model.R(x),model.vec(pre+".routed_expert_norm.weight"),model.eps)
        return model.lin(norm,pre+".routed_expert_up_proj")
    base=project(accumulate(original))
    energy=base.double().square().sum(1).clamp_min(1e-20)
    def loss(parts):
        return (project(accumulate(parts))-base).double().square().sum(1)/energy
    if not base.is_cuda or loss(original).max()!=0:
        raise ValueError("projected reference drift")
    local=error.double().square().sum(2)/original.double().sum(1).square().sum(1).clamp_min(1e-20)[:,None]
    projected=torch.empty_like(local)
    for i in range(10):
        gpu.check()
        parts=original.clone()
        parts[:,i]=packed[:,i] if exact else original[:,i]+error[:,i]
        projected[:,i]=loss(parts)
    def scores(impact,mask):
        return torch.zeros(512,dtype=torch.float64).scatter_add_(0,r.flatten(),(impact*mask[:,None]).flatten())
    joint=gpu.load("cuda_jointrank")[str(layer)]
    count=len(joint["keep"])
    def keep(impact,mask):
        return scores(impact,mask).argsort(descending=True,stable=True)[:count]
    all_rows=torch.ones(len(r),dtype=torch.bool)
    if keep(local,all_rows).tolist()!=joint["keep"] or not torch.isfinite(projected).all():
        raise ValueError("ranking or projection drift")
    def evaluate(ids):
        mixed=torch.where(torch.isin(r,ids)[:,:,None],original,packed if exact else original+error)
        return loss(mixed)
    folds=[]
    for i in range(16):
        gpu.check()
        train=labels!=i
        seen=torch.bincount(identity[train],minlength=len(z))[identity]
        test=(~train)&(seen==0)
        if not test.any():
            raise ValueError("empty fold")
        a,b=[keep(x,train) for x in (local,projected)]
        raw,up=[evaluate(ids)[test].mean() for ids in (a,b)]
        folds.append(dict(fold=i,positions=int(test.sum()),raw=float(raw),up=float(up),
                          changed=int((~torch.isin(a,b)).sum())))
    ids=keep(projected,all_rows)
    result=dict(layer=layer,folds=folds,keep=ids.tolist(),scores=scores(projected,all_rows).tolist(),bytes=joint["bytes"],
                raw=float(evaluate(torch.tensor(joint["keep"])).mean()),up=float(evaluate(ids).mean()))
    for key in ("raw","up"):
        result[key+"_cv"]=sum(x[key] for x in folds)/16
    result["wins"]=sum(x["up"]<x["raw"] for x in folds)
    result["passed"]=result["wins"]>=12 and result["up_cv"]<result["raw_cv"] and result["up"]<result["raw"]
    print(layer,result["wins"],result["raw_cv"],result["up_cv"],result["passed"],flush=True)
    return result

def main(exact=False):
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.25)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode(),torch.device("cuda"):
        result=[audit(f,exact) for f in (65,67)]
    with Path("bench/m5_stream_cuda_projectexact.json" if exact else "bench/m5_stream_cuda_projectcv.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")

if __name__=='__main__':
    main()
