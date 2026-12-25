"""Require identical ordered expert IDs, including MTP and verified windows."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_warmcli import LAB, KEYS, launch


def capture(owner):
    manifest = LAB/"exact-route-manifest.json"
    if manifest.exists():
        return json.loads(manifest.read_bytes())
    record = LAB/"mtptraces"/f"exact-audit-{time.time_ns()}.bin"
    run = launch(owner,"audit",True,record=record)
    prior = json.loads(Path("bench/m5_stream_cuda_exact16_1.json").read_bytes())
    if (not record.is_file() or record.stat().st_size>=4*(12<<20)
            or any(r[k]!=p[k] for r,p in zip(run["rows"],prior["rows"],strict=True)
                   for k in ("choices","misses","task","output_sha256"))):
        raise ValueError(f"unmatched recorded run {record}")
    info = dict(binary=run["binary"],log=run["log"],peak_mib=run["peak_mib"],
                record=record.name,sha256=hashlib.sha256(record.read_bytes()).hexdigest())
    with manifest.open("x") as f:
        json.dump(info,f,indent=2)
    time.sleep(6)
    return info


def verify(owner,info):
    import torch
    import numpy as np
    import check_m5_cuda_panel as gpu
    from check_m5_cuda_mtpcache import parse
    gpu.owner = owner
    gpu.guard(owner,True)
    torch.cuda.set_per_process_memory_fraction(.10)
    torch.set_num_threads(1)
    raw = (LAB/"mtptraces"/info["record"]).read_bytes()
    if (hashlib.sha256(raw).hexdigest()!=info["sha256"] or
            hashlib.sha256((LAB/"m5_resident_audit.exe").read_bytes()).hexdigest()!=info["binary"]):
        raise ValueError("record or build drift")
    with torch.inference_mode(),torch.device("cuda"):
        got = gpu.upload(np.frombuffer(raw,"<i4"))
        want = []
        counts = {}
        for key in KEYS:
            gpu.check()
            ref = gpu.load("cuda_fixedbase_"+key)
            _,_,cut,_,seq = parse(ref,prompt_ids=True)
            data = (LAB/"mtptraces"/(ref["routes"]+".bin")).read_bytes()
            x = gpu.upload(np.frombuffer(data,"<i4"))
            decode = x[seq.numel()+cut:]
            pre = torch.nn.functional.pad(seq.int().reshape(28,-1),(0,1),value=-1).flatten()
            expected = torch.cat((pre,decode))
            if int((expected>=0).sum())!=ref["choices"]:
                raise ValueError("invalid reference")
            want.append(expected)
            counts[key] = dict(prefill=seq.numel(),decode=ref["choices"]-seq.numel())
        expected = torch.cat(want*2)
        if got.shape!=expected.shape:
            raise ValueError(f"trace sizes {got.shape} vs {expected.shape}")
        if not torch.equal(got,expected):
            bad = torch.where(got!=expected)[0]
            raise ValueError(f"route drift {len(bad)} entries, first {int(bad[0])}")
        return dict(**info,passes=2,cases=counts,matched_ids=int((got>=0).sum()),
                    matched_visits=int((got==-1).sum()),device=torch.cuda.get_device_name())


if __name__=="__main__":
    report = verify(sys.argv[1],capture(sys.argv[1]))
    print(report)
    with Path("bench/m5_stream_cuda_exactaudit.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
