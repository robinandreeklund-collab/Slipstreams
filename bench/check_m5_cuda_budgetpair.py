"""Calibration-ranked layer 65 at the indexed byte limit, 67 frozen at 134 protected."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_expand import Expand
from check_m5_cuda_pairpanel import candidate,digest,run
from check_m5_cuda_refinepanel import prepare
from report_m5_cuda_panel import KEYS


def budget():
    pack = gpu.load("cuda_pack65")
    scores = gpu.load("cuda_protect65")["scores"]
    # Original and mixed MSP1 headers and lossless scales are identical in length.
    groups = gpu.codec.N//32
    wide = 11776
    mixed = groups//8+wide*16+256+(groups-wide)//2+12*(groups-wide)
    delta = gpu.codec.N//2-mixed
    if delta%64:
        raise ValueError("record alignment")
    size = 64+512*16+sum((r["bytes"]+63)//64*64 for r in pack["experts"].values())
    count = (pack["row2_bytes"]*85//100-size)//delta
    keep = sorted(range(512),key=lambda e:-scores[e])[:count]
    records = {e:r for e,r in pack["experts"].items() if int(e) not in keep}
    if not 132<count<200:
        raise ValueError("unexpected budget")
    return dict(records=records,keep=keep,narrow=[],bytes=size+count*delta,manifest_sha256=digest(records))


def early_store(plan):
    store = candidate(65)
    if not set(plan["records"])<=set(store.records):
        raise ValueError("unexpected policy")
    store.records = plan["records"]
    direct = Expand(store)
    baseline = store.expert
    store.hybrid = True
    for e in sorted(map(int,store.records)):
        gpu.check()
        a,b = baseline(store.mixed_prefix,e),direct.expert(store.mixed_prefix,e)
        if not all(torch.equal(x.view(torch.int32),y.view(torch.int32)) for x,y in zip(a,b,strict=True)):
            raise ValueError("sublayer 65 decoder drift")
    def select(prefix,e):
        if store.hybrid and prefix==store.mixed_prefix and str(e) in store.records:
            return direct.expert(prefix,e)
        return baseline(prefix,e)
    store.expert = select
    return store


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        plan = budget()
        print(len(plan["keep"]),plan["bytes"],flush=True)
        early,late = early_store(plan),prepare(True)
        for key in KEYS:
            path = Path(f"bench/m5_stream_cuda_budgetpair_{key}.json")
            if path.exists():
                continue
            row = run(key,early,late,control="rerankpanel")
            if not row["prefix_hit"]:
                raise ValueError("unexpected prefix")
            row.update(keep65=len(plan["keep"]),bytes65=plan["bytes"])
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            print(key,row["switched"],row["results"]["both"]["ppl_pct"],flush=True)
