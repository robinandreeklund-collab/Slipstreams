"""Calibration-only expert swaps minimizing mean and worst prompt residual jointly."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_layerprotect import run,gpu
from check_m5_cuda_pairpanel import digest


def optimize():
    pack=gpu.load("cuda_momentpack")
    prior=gpu.load("cuda_layerprotect")
    cal=gpu.load("cuda_calwide")
    keys=list(gpu.load("calwide_ids"))
    if prior["calibration_sha256"]!=digest(cal) or pack["calibration_sha256"]!=digest(cal):
        raise ValueError("calibration identity")
    ids,err,energy=run(moment=True,return_errors=True)
    lengths=torch.tensor([cal["cases"][k]["positions"] for k in keys])
    group=torch.arange(len(keys)).repeat_interleave(lengths)
    # Exact per-token residual inner products, including cancellation among experts.
    dots=err@err.transpose(1,2)/energy[:,None,None]/lengths[group,None,None]
    idx=(group[:,None,None]*512+ids[:,:,None])*512+ids[:,None,:]
    gram=torch.zeros(len(keys)*512*512,dtype=torch.float64)
    gram.scatter_add_(0,idx.flatten(),dots.flatten())
    gram=gram.view(-1,512,512)
    packed=torch.ones(512,dtype=torch.float64)
    packed[prior["keep"]]=0
    size=torch.tensor([pack["experts"][str(i)]["bytes"] for i in range(512)])
    delta=gpu.codec.ROW2-size
    budget=int(.85*pack["row2_bytes"])
    def payload():
        return size.sum()+delta[packed==0].sum()+64
    def direct():
        residual=(err*packed[ids][:,:,None]).sum(1).square().sum(1)/energy
        return torch.zeros_like(lengths,dtype=torch.float64).scatter_add_(0,group,residual)/lengths
    if int(payload())!=prior["bytes"]:
        raise ValueError("initial byte mismatch")
    initial=direct()
    diag=gram.diagonal(dim1=1,dim2=2)
    swaps=[]
    for step in range(48):
        gpu.check()
        grad=2*(gram@packed)
        current=(grad@packed)/2
        if not torch.allclose(current,direct(),rtol=1e-8,atol=1e-12):
            raise ValueError("residual drift")
        # Restore i, compress j, holding the exact-expert count constant.
        scores=current[:,None,None]+(diag-grad)[:,:,None]+(diag+grad)[:,None,:]-2*gram
        valid=(packed[:,None]==1)&(packed[None,:]==0)&(payload()+delta[:,None]-delta[None,:]<=budget)
        loss=(scores.mean(0)+scores.amax(0)).masked_fill(~valid,torch.inf)
        best=loss.argmin()
        if loss.flatten()[best]>=current.mean()+current.max()-1e-12:
            break
        i,j=int(best//512),int(best%512)
        packed[i],packed[j]=0,1
        if not torch.allclose(scores[:,i,j],direct(),rtol=1e-8,atol=1e-12):
            raise ValueError("swap mismatch")
        swaps.append([i,j])
    final=direct()
    keep=torch.where(packed==0)[0].tolist()
    records={k:v for k,v in pack["experts"].items() if int(k) not in keep}
    if len(keep)!=132 or int(payload())>budget or not torch.isfinite(final).all():
        raise ValueError("invalid result")
    return dict(device=torch.cuda.get_device_name(),layer=67,keep=keep,bytes=int(payload()),
                swaps=swaps,keys=keys,initial=initial.tolist(),final=final.tolist(),
                passed=bool((final.mean()<initial.mean())&(final.max()<initial.max())),
                calibration_sha256=digest(cal),records_sha256=digest(records))


if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.20)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    with torch.inference_mode(),torch.device("cuda"):
        result=optimize()
    print(len(result["swaps"]),result["passed"],result["bytes"],flush=True)
    with Path("bench/m5_stream_cuda_robustkeep.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
