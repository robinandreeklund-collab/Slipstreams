"""Require exact agreement with a separate CUDA placement replay on both CLI arms."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_mtpcache import KEYS, parse, simulate


def verified_counts(mode,key,cap):
    arms = {"fixedbase":[], "fixedcredit":[]}
    for trial in range(4):
        row = gpu.load(f"cuda_{mode}_{key}_{trial}")
        ref = gpu.load(f"cuda_{row['arm']}_{key}")
        if (row["slots"]!=cap or row["trial"]!=trial or
                any(row[k]!=ref[k] for k in ("input_sha256","output_sha256","generated","choices","binary"))):
            raise ValueError(f"{mode} {key} {trial} changed")
        arms[row["arm"]].append(row["misses"])
    if any(len(v)!=2 or v[0]!=v[1] for v in arms.values()):
        raise ValueError(f"unstable counts {mode} {key}")
    return [v[0] for v in arms.values()]


def stability(mode,cases):
    # Split by AB/BA direction, not chronological first/second, then
    # omit one entire prompt at a time to expose unusually influential cases.
    times = []
    for key in KEYS:
        trials = [gpu.load(f"cuda_{mode}_{key}_{i}") for i in range(4)]
        ordered = [trials[:2],trials[2:]]
        ordered.sort(key=lambda pair: pair[0]["arm"])
        if [[r["arm"] for r in pair] for pair in ordered] != [
                ["fixedbase","fixedcredit"],["fixedcredit","fixedbase"]]:
            raise ValueError(f"{mode} {key} unbalanced order")
        times.append([[r["decode_s"] for r in ordered[0]],
                      [r["decode_s"] for r in reversed(ordered[1])]])
    t = torch.tensor(times,dtype=torch.float64,device="cuda")
    if not torch.isfinite(t).all() or t.min()<=0:
        raise ValueError("invalid elapsed times")
    def gain(x):
        return 100*(x[...,0]/x[...,1]-1)
    per_case = t.sum(1)
    total = per_case.sum(0)
    loo = gain(total-per_case)
    loads = torch.tensor([cases[key]["decode"] for key in KEYS],device="cuda").sum(0)
    emitted = sum(cases[k]["generated"] for k in KEYS)
    return dict(order_ab_ba_gain_pct=gain(t.sum(0)).tolist(),
                pooled_gain_pct=float(gain(total)),
                omit_one_range_pct=[float(loo.min()),float(loo.max())],
                decode_misses=loads.tolist(),
                payload_bytes_per_emitted_token=(loads.double()*3342336/emitted).tolist())


def run(mode=None):
    pairs = gpu.load("cuda_fixedpair")
    cap = pairs["slots"] if not mode else {"fixedtime":5974,"fixed16":1885,"fit16":2436}[mode]
    result = {}
    for key in KEYS:
        gpu.check()
        row = gpu.load("cuda_fixedbase_"+key)
        part,freq,cut,layers = parse(row)
        order = freq[:28*512].argsort(descending=True,stable=True)
        bonus = torch.zeros(2,29*512,dtype=torch.int32)
        bonus[1,order[:cap*5//6]]=224
        m = simulate([part],[(cap,0,bonus[0,:0])]*2,bonus,activate=cut,mtp=True)
        expected = verified_counts(mode,key,cap) if mode else pairs["cases"][key]["misses"]
        if (m.sum(1).tolist()!=expected
                or not torch.equal(m[0,:cut],m[1,:cut])):
            raise ValueError(f"{key} mismatch {m.sum(1).tolist()}")
        d = m[:,cut:]
        result[key] = dict(prefill=int(m[0,:cut].sum()),decode=d.sum(1).tolist(),
                           draft=d[:,layers==28].sum(1).tolist(),generated=row["generated"])
        print(key,result[key],flush=True)
    report = dict(device=torch.cuda.get_device_name(),cases=result)
    if mode:
        report["stability"] = stability(mode,result)
    return report


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        if sys.argv[2:]==["budgets"]:
            result = {mode:run(mode) for mode in ("fixedtime","fixed16")}
            name = "budgetreplay"
        elif sys.argv[2:]==["fit16"]:
            result = run("fit16")
            name = "fitreplay"
        elif not sys.argv[2:]:
            result = run()
            name = "fixedreplay"
        else:
            raise ValueError("unexpected mode")
    with Path(f"bench/m5_stream_cuda_{name}.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
