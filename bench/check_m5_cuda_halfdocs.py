"""Independent BAAB on 16 pinned documentation prompts, fixed one-draft MTP."""
import hashlib
import json
from pathlib import Path
import sys
import time


def verify(row, ref, control, binary, enabled, compact, *, balanced=False, panel="halfdocs", scored=False):
    if panel not in ("halfdocs","halves") or (scored and panel!="halves"):
        raise ValueError("unexpected panel")
    if balanced and not (compact and enabled):
        raise ValueError("unexpected budget")
    if (row["arm"]!=panel or row["binary"]!=binary or row["slots"]!=(2262 if balanced else 1885 if compact else 5974)
            or not row["side"] or row["profile"] or row["halves"]!=enabled
            or row["coverage"]!=ref["coverage"] or len(row["rows"])!=(11 if scored else 16)
            or not 0<max(t[1] for t in row["telemetry"])<=row["peak_mib"]<(16384 if compact else 29000)):
        raise ValueError("configuration drift")
    for x,y,z in zip(row["rows"],ref["rows"],control["rows"],strict=True):
        if scored and not (x["correct"] and x["eos"] and y["correct"] and y["eos"]):
            raise ValueError("incorrect or incomplete answer")
        if any(x[k]!=y[k] for k in ("task","generated","choices","drafts","output_sha256",
                    "prompt_choices","windows","paused","copies")):
            raise ValueError(f"unmatched task {x['task']}")
        if any(x[k]!=z[k] for k in ("misses","prompt_misses","decode_misses")):
            raise ValueError(f"unmatched cache {x['task']}")


def run(owner, compact):
    from check_m5_cuda_prefside import parse
    from check_m5_cuda_warmcli import LAB, launch
    budget="compact" if compact else "full"
    binary=hashlib.sha256((LAB/"m5_resident_halfdocs.exe").read_bytes()).hexdigest()
    ref=json.loads(Path("bench/m5_stream_cuda_prefsidefull_3.json").read_bytes())
    control=ref
    for i,enabled in enumerate((True,False,False,True)):
        path=Path(f"bench/m5_stream_cuda_halfdocs{budget}_{i}.json")
        if path.exists():
            row=json.loads(path.read_bytes())
        else:
            samples=[]
            row=launch(owner,"halfdocs",compact,second=True,onepass=True,keep=True,
                       pre_side=True,compact=compact,telemetry=samples,halves=enabled)
            parse(row,True,False)
            row.update(halves=enabled,telemetry=samples,
                       telemetry_fields="seconds mib sm_mhz mem_mhz temp_c power_w util_pct pcie_gen pcie_width".split())
        if compact and i==0:
            control=row
        verify(row,ref,control,binary,enabled,compact)
        print(budget,i,enabled,row["peak_mib"],flush=True)
        if not path.exists():
            with path.open("x") as f:
                json.dump(row,f,indent=2,allow_nan=False)
                f.write("\n")
            time.sleep(6)


if __name__=="__main__":
    run(sys.argv[1],False)
