"""CUDA equality of all ordered routing IDs against the validated one-pass trace."""
import hashlib
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_warmcli import LAB, launch


def capture(owner,tag):
    folder = LAB/"mtptraces"
    manifest = LAB/f"{tag}-audit-manifest.json"
    if manifest.exists():
        return json.loads(manifest.read_bytes())
    record = folder/f"{tag}-{time.time_ns()}.bin"
    run = launch(owner,"linearaudit",tag=="linear16",record=record)
    prior = json.loads(Path(f"bench/m5_stream_cuda_{tag}_1.json").read_bytes())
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


def verify(owner,runs):
    import torch
    import numpy as np
    import check_m5_cuda_panel as gpu
    gpu.owner = owner
    gpu.guard(owner,True)
    torch.cuda.set_per_process_memory_fraction(.10)
    torch.set_num_threads(1)
    def read(info):
        gpu.check()
        data = (LAB/"mtptraces"/info["record"]).read_bytes()
        if hashlib.sha256(data).hexdigest()!=info["sha256"]:
            raise ValueError("trace drift")
        return gpu.upload(np.frombuffer(data,"<i4"))
    digest = hashlib.sha256((LAB/"m5_resident_linearaudit.exe").read_bytes()).hexdigest()
    with torch.inference_mode(),torch.device("cuda"):
        ref = gpu.load("cuda_exactaudit")
        expected = read(ref)
        if int((expected>=0).sum())!=ref["matched_ids"] or int((expected==-1).sum())!=ref["matched_visits"]:
            raise ValueError("unmatched reference")
        for tag,info in runs.items():
            got = read(info)
            if info["binary"]!=digest or not torch.equal(got,expected):
                raise ValueError(f"routing or binary changed: {tag}")
        return dict(runs=runs,reference=ref["sha256"],matched_ids_per_budget=ref["matched_ids"],
                    visits_per_budget=ref["matched_visits"],device=torch.cuda.get_device_name())


if __name__=="__main__":
    owner = sys.argv[1]
    report = verify(owner,{tag:capture(owner,tag) for tag in ("linear16","linearfull")})
    print(report)
    with Path("bench/m5_stream_cuda_linearaudit.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
