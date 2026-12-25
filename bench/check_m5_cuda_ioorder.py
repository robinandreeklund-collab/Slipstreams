"""Mirrored startup I/O crossover in the actual GPU CLI, with no route tracing."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_exacttail import LAB, capture


def run(owner, budget, read=False, *, split=False):
    if split and not read:
        raise ValueError("split requires read crossover")
    tag="splitread" if split else "ioread" if read else "ioorder"
    audit="splitcheck" if split else "readcheck" if read else "ioaudit"
    exe=LAB/f"m5_{tag}.exe"
    binary=hashlib.sha256(exe.read_bytes()).hexdigest()
    layouts=["stock","sorted","read"] if read else ["stock","single","sorted"]
    # Separate correctness launches: no byte-check time in the mirrored trials.
    expected=29*512*2*(4096*768//2+4096*768//32)
    ref=json.loads(Path(f"bench/m5_stream_cuda_prefcold{budget}_1_1.json").read_bytes())
    for mode in layouts[1:]:
        path=Path(f"bench/m5_stream_cuda_{audit}{budget}_{mode}.json")
        if path.exists():
            row=json.loads(path.read_bytes())
        else:
            row=capture(owner,1,True,exe=exe,pre_side=True,timing=budget,split=split,fill=mode,verify_fill=True)
            status=(LAB/"mtptraces"/row["log"]).read_text(errors="replace")
            marker=f"GPU fill verification 14848 {expected} bytes identical"
            if (status.count(marker)!=1 or f"pilot fill {mode} 14848 " not in status
                    or "the card chooses, places and fetches the experts itself" not in status):
                raise ValueError(f"unverified GPU byte check {row['log']}")
            row.update(binary=binary,budget=budget,layout=mode,verified_bytes=expected,
                       telemetry_fields=ref["telemetry_fields"])
        if ((row["binary"],row["budget"],row["layout"],row["verified_bytes"])!=(binary,budget,mode,expected)
                or any(row[x]!=ref[x] for x in ("task","prompt","choices","misses","n","side","output_sha256"))):
            raise ValueError(f"unmatched GPU audit {path}")
        print("GPU audit",mode,expected,row["peak_mib"],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)
    # Reverse the relative order of the two experimental paths at 16 GiB.
    if read and budget=="compact":
        layouts=["stock","read","sorted"]
    for j,i in enumerate((1,4,7)):
        ref=json.loads(Path(f"bench/m5_stream_cuda_prefcold{budget}_{i}_{0 if i==7 else 1}.json").read_bytes())
        order=layouts[j:]+layouts[:j]
        for k,mode in enumerate(order+order[::-1]):
            path=Path(f"bench/m5_stream_cuda_{tag}{budget}_{i}_{k}.json")
            if hashlib.sha256(exe.read_bytes()).hexdigest()!=binary or not ref["side"]:
                raise ValueError("reference mismatch")
            if path.exists():
                row=json.loads(path.read_bytes())
            else:
                row=capture(owner,i,True,exe=exe,pre_side=True,timing=budget,split=split,fill=mode)
                status=(LAB/"mtptraces"/row["log"]).read_text(errors="replace")
                pattern=r"pilot fill (\w+) 14848 ([\d.]+)"
                matches=re.findall(pattern,status)
                slots=5974 if budget=="full" else 1885
                if (len(matches)!=1 or matches[0][0]!=mode
                        or f"the card chooses, places and fetches the experts itself ({slots} places)" not in status
                        or "29 of 29 the same bytes" not in status):
                    raise ValueError(f"unverified GPU path or fill {row['log']}")
                if read:
                    metrics=re.findall(r"io metrics (\d+) (\d+) (\d+)",status)
                    if len(metrics)!=1:
                        raise ValueError(f"missing I/O metrics {path}")
                    faults,ops,volume=map(int,metrics[0])
                    if mode=="read" and (ops<14848 or volume<expected):
                        raise ValueError(f"missing read operations {metrics}")
                    row.update(page_faults=faults,read_ops=ops,read_bytes=volume)
                row.update(binary=binary,budget=budget,layout=mode,fill_s=float(matches[0][1]),
                           telemetry_fields=ref["telemetry_fields"])
            if ((row["binary"],row["budget"],row["layout"])!=(binary,budget,mode)
                    or not 0<row["fill_s"]<row["cold"]-row["prefill"]
                    or any(row[x]!=ref[x] for x in ("task","prompt","choices","misses","n","side","output_sha256"))):
                raise ValueError(f"unmatched trial {path}")
            print(budget,i,k,mode,row["fill_s"],row["cold"],row["peak_mib"],flush=True)
            if not path.exists():
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(6)


if __name__=="__main__":
    run(sys.argv[1],"full")
