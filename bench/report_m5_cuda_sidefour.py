"""Audit four-layer controls independently of timing and graph warm-up."""
from pathlib import Path
from statistics import median
import sys
from report_m5_cuda_sparsect import load


def audit(timed):
    extra=set()
    for n in (2499,2560):
        case=load("smoothcredit")["cases"][f"{n}_5974"]
        ref=load(f"sidefourfull_{n}_1")
        if ref["digest"]!=case["digest"] or ref["side_escapes"]<=0:
            raise ValueError("unmatched verifier reference")
        visits=sum(case["per_layer"][0][24:28])
        extra.add((ref["side_calls"]-4*ref["rounds"],ref["side_loads"]-visits))
        times=[]
        for flag in (0,1):
            control=load(f"sidefourfull_{n}_{flag}")
            rows=[control]
            if timed:
                rows.extend(load(f"sidefourtimefull_{n}_{i}") for i,arm in enumerate((0,1,1,0,1,0,0,1)) if arm==flag)
            for row in rows:
                if any(row[key]!=control[key] for key in ("sidefour","side_calls","side_loads","side_escapes",
                        "rounds","output_sha256","choices","misses","binary","input_sha256")):
                    raise ValueError(f"W2 handling drift {row['log']}")
                if bool(row["side_ms"]>0)!=bool(flag) or row["sidefour"]!=flag:
                    raise ValueError("timing arm mismatch")
            if timed and flag:
                times=[r["side_ms"] for r in rows[1:]]
        print(n,"replayed W2 misses",visits,"nominal bytes saved",visits*(98304-25344),
              "median preparation ms",median(times) if times else "pending")
    if len(extra)!=1 or min(next(iter(extra)))<0:
        raise ValueError(f"inconsistent non-verifier counts {extra}")
    print("extra calls and fetches outside replay",next(iter(extra)))


if __name__=="__main__":
    audit("--timed" in sys.argv)
