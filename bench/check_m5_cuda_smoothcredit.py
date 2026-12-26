"""CUDA trace replay of continuous prompt-frequency credits, no answer lookahead."""
import json
from pathlib import Path
import sys
import torch
from check_m5_cuda_sparsecache import gpu,parse,simulate,load


def run():
    cases={}
    labels=["stock","binary112","log56","log112","log168","sqrt112","sqrt224"]
    for n in (2499,2560,2052,2054):
        gpu.check()
        refs=[load(f"sparsefetch{budget}_{n}" if n>2100 else f"fetchrepeat{budget}_{n}_64")
              for budget in ("16","full")]
        r=refs[0]
        if r["generated"]!=256 or any(r[k]!=refs[1][k] for k in ("digest","choices","output_sha256","binary")):
            raise ValueError("unmatched capacity controls")
        count=(gpu.LAB/"mtptraces"/r["record"]).stat().st_size//4
        part,freq,cut,layers=parse(dict(r,routes=r["digest"],entries=count,prompt=n),record=r["record"])
        order=freq[:28*512].argsort(descending=True,stable=True)
        for ref in refs:
            cap=ref["slots"]
            # Scale by the prompt-only frequency at a fixed rank; a smooth
            # credit avoids an arbitrary cliff across tied expert counts.
            x=freq.float()/freq[order[cap*5//6-1]].clamp_min(1)
            binary=torch.zeros_like(freq,dtype=torch.int32)
            binary[order[:cap*5//6]]=112
            values=[torch.zeros_like(binary),binary]
            for f,gains in ((torch.log2(1+x),(56,112,168)),(x.sqrt(),(112,224))):
                values.extend((f*g).round().clamp(0,255).int() for g in gains)
            m=simulate([part],[(cap,0,binary[:0])]*len(values),torch.stack(values),activate=cut,mtp=True)
            d=m[:,cut:]
            total=d.sum(1)
            if int(m[0].sum())!=ref["misses"] or not (m[:,:cut]==m[:1,:cut]).all():
                raise ValueError("replay drift")
            if n>2100:
                if cap==2262 and total[:2].tolist()!=load("sparsespread")["cases"][f"{n}_{cap}"]["total"][:2]:
                    raise ValueError("credit control mismatch")
                if cap==5974 and int(total[0])*3342336!=load(f"payloadfull_{n}")["decode_bytes"]:
                    raise ValueError("CUDA payload mismatch")
            key=f"{n}_{cap}"
            by_layer=torch.stack([d[:,layers==i].sum(1) for i in range(29)],dim=1)
            if not torch.equal(by_layer.sum(1),total):
                raise ValueError("layer accounting")
            cases[key]=dict(digest=r["digest"],total=total.tolist(),per_layer=by_layer.tolist())
            print(key,total.tolist(),flush=True)
    return dict(device=torch.cuda.get_device_name(),labels=labels,cases=cases)


if __name__=="__main__":
    gpu.owner=sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.06)
    torch.set_num_threads(1)
    with torch.inference_mode(),torch.device("cuda"):
        result=run()
    with Path("bench/m5_stream_cuda_smoothcredit.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
