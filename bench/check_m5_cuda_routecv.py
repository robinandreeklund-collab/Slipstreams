"""Leave-one-prompt-out expert allocation diagnostics, restricted to 16 calibration prompts."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_jointrank import run,gpu

def audit(layer):
    z,r,error,energy=run(layer,return_errors=True)
    lengths=[]
    for source,keys in (("cal65" if layer==65 else "calwide","calwide_ids"),("calplus","calplus_ids")):
        cases=gpu.load("cuda_"+source)["cases"]
        lengths.extend(cases[k]["positions"] for k in gpu.load(keys))
    if len(lengths)!=16 or sum(lengths)!=len(z) or not z.is_cuda or not torch.isfinite(z).all():
        raise ValueError("calibration drift")
    labels=torch.repeat_interleave(torch.arange(16),torch.tensor(lengths))
    _,identity=torch.unique(z,dim=0,return_inverse=True)
    impact=error.square().sum(2)/energy[:,None]
    count=140 if layer==65 else 134
    joint=gpu.load("cuda_jointrank")[str(layer)]
    def score(weights):
        values=impact*weights[:,None]
        return torch.stack([values[r==e].sum() for e in range(512)])
    full=score(torch.ones_like(energy))
    if not torch.allclose(full,torch.tensor(joint["scores"],dtype=torch.float64),rtol=1e-7,atol=1e-12):
        raise ValueError("joint scores changed")
    def keep(s):
        return s.argsort(descending=True,stable=True)[:count]
    if keep(full).tolist()!=joint["keep"]:
        raise ValueError("joint ranking changed")
    rows=[]
    for fold in range(16):
        gpu.check()
        train=labels!=fold
        # Fit on 15 prompts. Score only activations absent from training.
        mult=torch.bincount(identity[train],minlength=len(z))[identity]
        test=(~train)&(mult==0)
        if not test.any():
            raise ValueError("empty unique holdout")
        counts=torch.bincount(r[train].flatten(),minlength=512)
        hits=counts[r[test]]
        def loss(ids):
            mask=torch.isin(r[test],ids)
            return (error[test].masked_fill(mask[:,:,None],0).sum(1).square().sum(1)/energy[test]).mean()
        raw=score(train.double())
        distinct=score(train.double()/mult.clamp_min(1))
        freq=counts.double()
        evaluated={key:float(loss(keep(s))) for key,s in (("raw",raw),("distinct",distinct),("frequency",freq))}
        rows.append(dict(fold=fold,unique=int(test.sum()),calls=hits.numel(),unseen=int((hits==0).sum()),
                         rare=int((hits<5).sum()),changed=int((~torch.isin(keep(raw),keep(distinct))).sum()),**evaluated))
    result=dict(layer=layer,positions=len(z),unique=int(identity.max())+1,rows=rows,bytes=joint["bytes"])
    for key in ("raw","distinct","frequency"):
        result[key]=sum(x[key] for x in rows)/16
    print(layer,result["unique"],[result[k] for k in ("raw","distinct","frequency")],flush=True)
    return result

if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode(),torch.device("cuda"):
        result=[audit(f) for f in (65,67)]
    with Path("bench/m5_stream_cuda_routecv.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
