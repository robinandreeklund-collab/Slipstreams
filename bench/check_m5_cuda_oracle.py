"""Diagnostic oracle: constrain only top-10 membership at 67, keeping current sigmoid scores."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_pairpanel import Pair,candidate,digest,exposure,prefix
from report_m5_cuda_panel import KEYS
from check_m5_cuda_expand import enable_mixed


class Oracle(Pair):
    allowed = None

    def vec(self,name):
        bias = super().vec(name)
        if self.allowed is not None and name==gpu.replay.PRE+".router_biases":
            # Bias enters selection only; normalized expert weights still use
            # the unmodified scores of the current, perturbed shortcut.
            return bias.expand_as(self.allowed).masked_fill(~self.allowed,-torch.inf)
        return bias


def run(key,early,late):
    gpu.check()
    old = gpu.load("cuda_pairpanel_"+key)
    early.hybrid = False
    gpu.store = early
    ids,sha = gpu.fixture(key)
    if (sha!=old["input_sha256"] or old["records65"]!=digest(early.records)
            or old["records67"]!=digest(late.records) or old["device"]!=torch.cuda.get_device_name()):
        raise ValueError("unpaired diagnostic")
    model = Oracle(early,json.loads((gpu.ROOT/"params.json").read_bytes()))
    model.check = gpu.check
    if not prefix.read(model,key,sha,65,len(ids)):
        raise ValueError("missing validated prefix")
    model.at65 = model.inputs
    model.advance65(early,late,False)
    original,base = model.branch(False)
    mask = torch.zeros(len(ids),512,dtype=torch.bool).scatter_(1,base,True)
    model.allowed = mask
    control,same = model.branch(False)
    if not torch.equal(control,original) or not torch.equal(same,base):
        raise ValueError("oracle changes unmodified model")
    model.allowed = None
    r = model.advance65(early,late,True)
    if exposure(early,r)!=old["calls65"]:
        raise ValueError("early exposure")
    results = {}
    for mode,hybrid in (("only65",False),("both",True)):
        gpu.check()
        late.used.clear()
        natural,route = model.branch(hybrid)
        changed = ~mask.gather(1,route).all(1)
        if int(changed.sum())!=old["switched"] or (hybrid and exposure(late,route)!=old["calls67_after65"]):
            raise ValueError("routing drift")
        model.allowed = mask
        late.used.clear()
        fixed,forced = model.branch(hybrid)
        model.allowed = None
        if not torch.equal(forced.sort(1).values,base.sort(1).values) or (
                hybrid and exposure(late,forced)!=old["calls67"]):
            raise ValueError("oracle set mismatch")
        metrics = {}
        for label,state in (("natural",natural),("fixed",fixed)):
            token = torch.empty(len(ids),dtype=torch.float64)
            row = gpu.score(late,torch.stack((original,state)),ids,token)
            prior = old["results"][mode]
            if row["reference_nll"]!=prior["reference_nll"] or (label=="natural" and
                    any(prior[k]!=v for k,v in row.items())):
                raise ValueError("natural control drift")
            row["switched_kl_sum"] = float(token[changed].sum())
            row["stable_kl_sum"] = float(token[~changed].sum())
            row["passed"] = row["first_equal"] and row["kl"]<=.01 and row["ppl_pct"]<=.5
            metrics[label] = row
        results[mode] = metrics
    return dict(task=key,input_sha256=sha,positions=len(ids),switched=old["switched"],
                pair_sha256=digest(old),device=torch.cuda.get_device_name(),results=results)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        early,late = candidate(65),candidate(67)
        enable_mixed(late)
        for key in sys.argv[2:]:
            if key not in KEYS:
                raise ValueError("unknown fixture")
            path = Path(f"bench/m5_stream_cuda_oracle_{key}.json")
            if path.exists():
                continue
            result = run(key,early,late)
            print(key,[x["kl"] for x in result["results"]["both"].values()],flush=True)
            with path.open("x") as f:
                json.dump(result,f,indent=2,allow_nan=False)
                f.write("\n")
