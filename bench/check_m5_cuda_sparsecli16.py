"""Audit the real M5 CLI opt-in at both limits, all remainders and frozen controls."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

EXE=Path(".stream-lab/m5_sparsecli.exe")


def reject_invalid():
    # A missing model directory makes any unexpected attempt to load fail closed.
    flags=["--mtp","--spec","--side-pick","--spec-fixed","1","--copy-min","0","--batch-max","512",
           "--file-read","--exact-tail","--prefill-side","--split-refill","--sparse-prefill"]
    for n,extra,drop,reason in (
            (2051,[],None,"--sparse-prefill requires"),
            (2561,[],None,"--sparse-prefill requires"),
            (2052,["--host-mask"],None,"--sparse-prefill requires"),
            (2052,["--batch-min","5"],None,"--sparse-prefill requires"),
            (2052,[],"--file-read","--sparse-prefill requires"),
            (2052,[],"--split-refill","--sparse-prefill requires"),
            (2052,[],"--sparse-prefill","--prefill-side requires")):
        args=[str(EXE),".stream-lab/absent-model","--ids",",".join(["1"]*n)]
        p=subprocess.run(args+[a for a in flags if a!=drop]+extra,capture_output=True,timeout=10)
        if p.returncode==0 or reason.encode() not in p.stderr:
            raise ValueError((n,extra,drop,p.returncode,p.stderr[-300:]))
    print("verified seven CLI rejection paths",flush=True)


def audit(owner,*,extended=False,full=False):
    tagname='sparsedecode16' if extended else 'sparsecli16'
    if full:
        if not extended:
            raise ValueError("full comparison requires extended decode")
        tagname="sparsedecodefull"
    import check_m5_cuda_sparseprobe as base
    binary=hashlib.sha256(EXE.read_bytes()).hexdigest()
    for panel in (("sparselong",) if extended else ("sparseedge","sparseprobe","sparselong")):
        for item in json.loads(Path(f"bench/m5_stream_{panel}_manifest.json").read_bytes()):
            n=item["length"]
            control=Path(f"bench/m5_stream_cuda_{tagname}_{n}_0.json")
            for w in (0,4):
                if hashlib.sha256(EXE.read_bytes()).hexdigest()!=binary:
                    raise ValueError("binary drift")
                path=Path(f"bench/m5_stream_cuda_{tagname}_{n}_{w}.json")
                if not path.exists():
                    row=base.capture(owner,item,w,True,exe=EXE,compact=not full,overlap=bool(w),cli=True,cap=256 if extended else 64)
                    row["binary"]=binary
                    with path.open("x") as f:
                        json.dump(row,f,indent=2,allow_nan=False)
                        f.write("\n")
                    time.sleep(6)
                row=json.loads(path.read_bytes())
                if (not row["cli"] or row["slots"]!=(5974 if full else 1885) or not 0<row["peak_mib"]<(29000 if full else 16384)
                        or row["binary"]!=binary or row["width"]!=w or any(row[k]!=v for k,v in item.items())
                        or row["sparse_groups"]!=((n-2048)//4 if w else 0)
                        or row.get("wide_forks",0)!=(112 if w else 0)
                        or (row.get("split_sites",0)>=28)!=bool(w)):
                    raise ValueError("CLI path drift")
                if w:
                    scalar=json.loads(control.read_bytes())
                    subprocess.run([sys.executable,"-B",base.__file__,owner,"compare",str(control),str(path)],check=True)
                    if any(row[k]!=scalar[k] for k in ("output_sha256","generated","choices")):
                        raise ValueError("output drift")
                    time.sleep(4)
                if extended:
                    old=json.loads(Path(f"bench/m5_stream_cuda_sparsecli16_{n}_{w}.json").read_bytes())
                    if row["cap"]!=256 or row["binary"]!=old["binary"] or row["first64"]!=old["output_sha256"]:
                        raise ValueError("short control drift")
                    if full:
                        compact=json.loads(Path(f"bench/m5_stream_cuda_sparsedecode16_{n}_{w}.json").read_bytes())
                        if any(row[key]!=compact[key] for key in ("input_sha256","output_sha256","generated","choices","eos","digest")):
                            raise ValueError("full vs compact trace drift")
                elif panel!="sparseedge":
                    tag=f"sparsefork16_{n}_{w}_{int(bool(w))}" if panel=="sparseprobe" else f"sparselong16_{n}_{w}"
                    ref=json.loads(Path(f"bench/m5_stream_cuda_{tag}.json").read_bytes())
                    if any(row[k]!=ref[k] for k in ("input_sha256","output_sha256","generated","choices","misses","digest")):
                        raise ValueError("frozen trace drift")
                print(n,w,row["choices"],row["peak_mib"],flush=True)


if __name__=="__main__":
    reject_invalid()
    if sys.argv[1]!="reject":
        audit(sys.argv[1])
