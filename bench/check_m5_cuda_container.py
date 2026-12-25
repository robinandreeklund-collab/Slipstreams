"""Serialize one indexed, 64-byte aligned diagnostic layer. Never touch original weights."""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import sys
import zlib
import numpy as np
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_coldpack import Narrow
from check_m5_cuda_expand import Expand
from check_m5_cuda_pairpanel import candidate
from report_m5_cuda_allocation import report

HEADER = struct.Struct("<8sIIII32s8x")
ENTRY = struct.Struct("<QII")
START = HEADER.size+512*ENTRY.size


def align(n):
    return (n+63)//64*64


def run(layer=67,budget=False):
    variant = "cold"
    if budget:
        from report_m5_cuda_pairpanel import allocation,report as paired
        if paired(True)["pending"]:
            raise ValueError("incomplete paired diagnostics")
        identity,active,expected_size = allocation(layer==65)
        pack = gpu.load("cuda_pack65" if layer==65 else "cuda_momentpack")
        records = {e:r for e,r in pack["experts"].items() if int(e) in active}
        plan = dict(keep=sorted(set(range(512))-active),narrow=[],records=records,manifest_sha256=identity)
        variant = "budget"
    else:
        plan = gpu.load("cuda_coldpack")
        if layer!=67 or report("cold")["pending"]:
            raise ValueError("incomplete allocation")
    store = candidate(layer)
    store.records = plan["records"]
    compact = Narrow()
    expand = Expand(store)
    layout = []
    c = gpu.codec
    folder = gpu.LAB
    file = folder/f"layer{layer}-{variant}-v1.msl"
    if shutil.disk_usage(folder).free<10*2**30:
        raise SystemExit(75)

    def source(e):
        if e in plan["keep"]:
            frame = expand.frame(store.mixed_prefix,e,False)
            n = c.N//32
            return c.record(layer,e,0,zlib.compress(frame[:n]),frame[n:]),0
        if e in plan["narrow"]:
            blob = (folder/"layer67-cold-v1"/f"{e:03d}.msp1").read_bytes()
            if hashlib.sha256(blob).hexdigest()!=store.records[str(e)]["sha256"]:
                raise ValueError("compact file drift")
            return blob,4
        return store.record(e),3

    if not file.exists():
        temp = file.with_suffix(".msl.part")
        with temp.open("xb") as f:
            f.write(bytes(START))
            for e in range(512):
                if e%16==0:
                    gpu.check()
                blob,kind = source(e)
                layout.append(ENTRY.pack(f.tell(),len(blob),kind))
                f.write(blob)
                f.write(bytes(align(len(blob))-len(blob)))
            index = b"".join(layout)
            f.seek(0)
            f.write(HEADER.pack(b"MSLAB001",layer,512,ENTRY.size,64,hashlib.sha256(index).digest()))
            f.write(index)
        temp.rename(file)
    totals = {0:0,3:0,4:0}
    offset = START
    digest = hashlib.sha256()
    with file.open("rb") as f:
        header = f.read(HEADER.size)
        index = f.read(512*ENTRY.size)
        if HEADER.unpack(header)!=(b"MSLAB001",layer,512,ENTRY.size,64,hashlib.sha256(index).digest()):
            raise ValueError("bad layer header")
        digest.update(header+index)
        for e,(pos,size,kind) in enumerate(ENTRY.iter_unpack(index)):
            if e%8==0:
                gpu.check()
            expected,tag = source(e)
            if pos!=offset or size!=len(expected) or kind!=tag or pos%64:
                raise ValueError("invalid index")
            chunk = f.read(align(size))
            digest.update(chunk)
            blob = chunk[:size]
            if blob!=expected or chunk[size:]!=bytes(align(size)-size):
                raise ValueError("payload mismatch")
            totals[kind] += size
            offset += len(chunk)
            if kind==4:
                # Match the exact previously bit-verified record and require finite CUDA output.
                if not torch.isfinite(compact.decode(blob,e)).all():
                    raise ValueError("compact nonfinite")
                continue
            store.hybrid = kind==3
            if store.hybrid:
                frame = gpu.device_input(blob)
            else:
                _,_,_,_,ns,_,_ = c.HEADER.unpack_from(blob)
                body = blob[c.HEADER.size:]
                frame = zlib.decompress(body[:ns])+body[ns:]
            actual = expand.decode(gpu.upload(np.frombuffer(frame,np.uint8)),store.hybrid)
            target = store.expert(store.mixed_prefix,e)
            if not all(torch.equal(x.view(torch.int32),y.view(torch.int32))
                       for x,y in zip(actual,target,strict=True)):
                raise ValueError("weight mismatch")
    size = file.stat().st_size
    if offset!=size:
        raise ValueError("container length")
    if budget and expected_size!=size:
        raise ValueError("indexed size mismatch")
    return dict(layer=layer,records=512,bytes=size,header_index=START,payload=totals,
                padding=size-START-sum(totals.values()),sha256=digest.hexdigest(),
                plan=plan["manifest_sha256"],device=torch.cuda.get_device_name(),
                saved_pct=100*(1-size/(512*c.ROW2)),passed_budget=size<=.85*512*c.ROW2)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.15)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        budget = sys.argv[2:]==["budget"]
        result = [run(65,True),run(67,True)] if budget else run()
    tag = "budgetfiles" if budget else "container"
    print(result,flush=True)
    with Path(f"bench/m5_stream_cuda_{tag}.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
