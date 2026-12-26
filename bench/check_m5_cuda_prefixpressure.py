"""CUDA replay of the actual CLI prefix traces. No simulated speed or VRAM claims."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_sparsecache import gpu,parse,simulate,load
from check_m5_cuda_prefixcli import PANEL,EDGE,audit

CAPS=(1885,2117,2262,5974)
STRIDE=3342336

def run(item):
    n=item["length"]
    stock=load(f"sparsefetch16_{n}" if n>2100 else f"fetchrepeat16_{n}_64")
    rows={}
    for width in (512,1024,2048):
        gpu.check()
        row=load(f"prefixcli_{n}_{width}")
        record=row["record"]
        entries=(gpu.LAB/"mtptraces"/record).stat().st_size//4
        part,_,cut,layers=parse(dict(row,routes=row["digest"],entries=entries,prompt=n),record=record)
        if cut!=row["wide_forks"]+28*((n-2048)//4+(n-2048)%4):
            raise ValueError("prefill boundary")
        bonus=torch.zeros(2*len(CAPS),29*512,dtype=torch.int32)
        m=simulate([part],[(cap,0,bonus[0,:0]) for cap in CAPS for _ in range(2)],bonus,
                   activate=cut,mtp=True,reuse=torch.tensor([0,116]*len(CAPS),dtype=torch.int32))
        if not torch.equal(m[::2,:cut],m[1::2,:cut]):
            raise ValueError("unexpected prefill intervention")
        pre=m[:,:cut].sum(1)
        decode=m[:,cut:]
        draft=decode[:,layers==28].sum(1)
        trunk=decode[:,layers!=28].reshape(len(m),row["rounds"],28)
        total=decode.sum(1)
        counters=load(f"stackbytes_{n}_{int(width==2048)}" if width!=1024 else f"widescratch_{n}")
        if (int(pre[-2]+total[-2])!=row["misses"] or int(total[-2])*STRIDE!=counters["decode_bytes"]
                or int(pre[-2])*STRIDE!=counters["prompt_bytes"] or row["output_sha256"]!=stock["output_sha256"]
                or (width==512 and int(m[4].sum())!=stock["misses"])):
            raise ValueError("CUDA counter mismatch")
        if not torch.equal(total,draft+trunk.sum((1,2))):
            raise ValueError("unaccounted transfer")
        rows[str(width)]=dict(digest=row["digest"],prefill_misses=pre.tolist(),decode_misses=total.tolist(),
            draft_misses=draft.tolist(),rounds=row["rounds"],generated=row["generated"],
            trunk_p95=torch.quantile(trunk.sum(2).float(),.95,dim=1).tolist(),
            trunk_by_layer=trunk.sum(1).tolist())
        print(n,width,"2262 stock/credit",total[4:6].tolist(),"draft",draft[4:6].tolist(),flush=True)
    return rows

if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    audit()
    torch.cuda.set_per_process_memory_fraction(.08)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result=dict(arms=[[s,b] for s in CAPS for b in (0,116)],stride=STRIDE,
                    device=torch.cuda.get_device_name(),cases={str(i["length"]):run(i) for i in PANEL+EDGE})
    with Path("bench/m5_stream_cuda_prefixpressure.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
