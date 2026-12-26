"""Mirrored fresh CLI launches with the actual sparse flag disabled/enabled."""
from pathlib import Path
import json
from report_m5_cuda_sparsect import report,load


def trials(series="sparsecli",*,full=False):
    budget="full" if full else "16"
    panel=json.loads(Path("bench/m5_stream_sparselong_manifest.json").read_bytes())
    for item in panel:
        n=item["length"]
        ref={w:load(f"{series}{budget}_{n}_{w}") for w in (0,4)}
        for w,r in ref.items():
            if (not r["cli"] or r["slots"]!=(5974 if full else 1885) or r["width"]!=w
                    or r["sparse_groups"]!=((n-2048)//4 if w else 0)
                    or any(r[k]!=ref[0][k] for k in ("input_sha256","binary","generated","choices","output_sha256"))):
                raise ValueError("unmatched CLI controls")
            ref[w]=dict(r,overlap=bool(w))
        for k,w in enumerate((0,4,4,0,4,0,0,4)):
            yield f"{series}time{budget}_{n}_{k}",item,k,w,ref[w]


if __name__=="__main__":
    import sys
    if len(sys.argv)>1:
        from check_m5_cuda_sparsecli16 import EXE
        from check_m5_cuda_sparsect import run
        run(sys.argv[1],exe=EXE,schedule=trials,compact=True)
    report(trials)
