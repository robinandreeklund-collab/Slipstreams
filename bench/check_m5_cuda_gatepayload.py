"""Audit predicted traffic against actual CUDA counters. No wall-time claims."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_sparsecache import gpu,parse,simulate,load

STRIDE=3342336
CAPS=(1885,2262,5974)


def schedules(n):
    prior=load("gatecost")["cases"][str(n)]
    outputs={}
    for mode in ("draftlog","gate50"):
        gpu.check()
        row=load(f"{mode}_{n}")
        size=(gpu.LAB/"mtptraces"/row["record"]).stat().st_size//4
        part,_,cut,layers=parse(dict(row,routes=row["digest"],entries=size,prompt=n),record=row["record"])
        if prior[mode]["digest"]!=row["digest"]:
            raise ValueError("unmatched gate routes")
        bonus=torch.zeros(6,29*512,dtype=torch.int32)
        m=simulate([part],[(cap,0,bonus[0,:0]) for cap in CAPS for _ in range(2)],bonus,
                   activate=cut,mtp=True,reuse=torch.tensor([0,116]*3,dtype=torch.int32))
        if not (m[::2,:cut]==m[1::2,:cut]).all():
            raise ValueError("prefill drift")
        decode=m[:,cut:]
        total=decode.sum(1)
        draft=decode[:,layers==28].sum(1)
        for i in range(2):
            for name,counts in (("total",total),("draft",draft)):
                if prior[mode][name][i][:2]!=counts[2*i+2:2*i+4].tolist():
                    raise ValueError("cross-budget drift")
        if mode=="draftlog":
            for idx,budget in ((0,"small"),(4,"full")):
                payload=load(f"payload{budget}_{n}")
                stock=load(f"sparsefetch{budget}_{n}")
                if (stock["digest"]!=row["digest"] or payload["slots"]!=CAPS[idx//2]
                        or payload["output_sha256"]!=row["output_sha256"]
                        or int(m[idx].sum())!=payload["misses"] or int(total[idx])*STRIDE!=payload["decode_bytes"]):
                    raise ValueError("counter drift")
        elif int(m[5].sum())!=load(f"gatehitfull_{n}")["misses"]:
            raise ValueError("combined drift")
        outputs[mode]=dict(record=row["record"],digest=row["digest"],rounds=row["rounds"],
                           estimated_decode_bytes=(total*STRIDE).tolist(),draft_misses=draft.tolist(),
                           total_misses=m.sum(1).tolist(),trunk=decode[:,layers!=28])
    return outputs


if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        cases={}
        for n in (2499,2560):
            data=schedules(n)
            for mode,row in data.items():
                counts=row.pop("trunk")
                if counts.shape!=(6,28*row["rounds"]) or counts.min()<0 or counts.max()>20:
                    raise ValueError("visit alignment")
                print(n,mode,row["estimated_decode_bytes"],flush=True)
            cases[str(n)]=data
        result=dict(device=torch.cuda.get_device_name(),cases=cases,bytes_per_expert=STRIDE,
                    arms=[[cap,credit] for cap in CAPS for credit in (0,116)])
    with Path("bench/m5_stream_cuda_gatepayload.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
