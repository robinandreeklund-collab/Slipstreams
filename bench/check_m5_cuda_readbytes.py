"""CUDA byte check for the staged reader using the same ordered pinned destinations."""
import hashlib
import json
from pathlib import Path
import sys
from check_m5_cuda_exacttail import LAB, capture
from m5_stream_fill_audit import instrument


def run(owner, budget):
    if budget not in ("full","compact"):
        raise ValueError(budget)
    source=LAB/"m5_fileread.cu"
    digest=hashlib.sha256(source.read_bytes()).hexdigest()
    if digest!="29ede9878084ed0024d6fa70616d05655422e73dd04907fe196b6908d8ffd513":
        raise ValueError("unmatched reader source")
    if (LAB/"m5_readbytes.cu").read_text(encoding="utf-8")!=instrument(source.read_text(encoding="utf-8")):
        raise ValueError("unexpected diagnostic changes")
    exe=LAB/"m5_readbytes.exe"
    binary=hashlib.sha256(exe.read_bytes()).hexdigest()
    path=Path(f"bench/m5_stream_cuda_readbytes{budget}.json")
    ref=json.loads(Path(f"bench/m5_stream_cuda_readct{budget}_1_1.json").read_bytes())
    if not ref["evidence"]["file_read"]:
        raise ValueError("wrong reference arm")
    expected=29*512*2*(4096*768//2+4096*768//32)
    row=capture(owner,1,True,exe=exe,pre_side=True,timing=budget,split=True,verify_fill=True)
    status=(LAB/"mtptraces"/row["log"]).read_text(errors="replace")
    if (status.count(f"GPU fill verification 14848 {expected} bytes identical")!=1
            or binary!=hashlib.sha256(exe.read_bytes()).hexdigest()
            or not 0<row["peak_mib"]<(16384 if budget=="compact" else 29000)
            or any(row[k]!=ref[k] for k in ("task","prompt","choices","misses","n","side","output_sha256"))):
        raise ValueError(f"unmatched reader byte audit {row['log']}")
    row.update(binary=binary,budget=budget,verified_bytes=expected,source_sha256=digest,
               telemetry_fields=ref["telemetry_fields"])
    with path.open("x") as f:
        json.dump(row,f,indent=2,allow_nan=False)
        f.write("\n")
    print(budget,"verified bytes",expected,"peak",row["peak_mib"],flush=True)


if __name__=="__main__":
    run(sys.argv[1],"full")
