"""BAAB selective W2 vs dense, with repair time charged to the request."""
import hashlib
import json
from pathlib import Path
import re
import sys
import time
from check_m5_cuda_warmcli import LAB,launch


def run(owner,arm="w2cli"):
    gate=arm=="w2gate"
    target=gate or arm=="w2target"
    binary=hashlib.sha256((LAB/f"m5_resident_{arm}.exe").read_bytes()).hexdigest()
    result={}
    for small in (False,True):
        budget="16" if small else "full"
        if target and not Path(f"bench/m5_stream_cuda_w2map{budget}.json").exists():
            raise SystemExit(75)
        if gate:
            clock=Path(f"bench/m5_stream_cuda_w2clock{budget}_dense.json")
            if not clock.exists():
                raise SystemExit(75)
            bins=json.loads(clock.read_bytes())["bins"]
        prior=json.loads(Path(f"bench/m5_stream_cuda_fixdoc{budget}_1.json").read_bytes())
        assert prior["arm"]=="fixdoccombo"
        runs=[]
        for i,partial in enumerate((True,False,False,True)):
            path=Path(f"bench/m5_stream_cuda_{arm}{budget}_{i}.json")
            if path.exists():
                row=json.loads(path.read_bytes())
            else:
                row=launch(owner,arm,small,second=True,onepass=True,keep=True,partial=partial)
                log=(LAB/"mtptraces"/row["log"]).read_text(errors="replace")
                if gate and "w2 threshold 3\n" not in log:
                    raise ValueError("gate disabled")
                marker=re.findall(r"^w2cli (\d+) (\d+) (\d+)$",log,re.M)
                layers=(2,4) if target else (26,27)
                if marker!=[(str(int(partial)),*map(str,layers))]:
                    raise ValueError(f"mapping {marker}")
                row["partial"]=partial
                repairs=[l.split()[1:] for l in log.splitlines() if l.startswith("w2repair ")]
                if len(repairs)!=(16 if partial else 0):
                    raise ValueError("missing repair")
                if target and partial:
                    groups=[list(map(int,l.split()[1:])) for l in log.splitlines() if l.startswith("repair_groups ")]
                    if len(groups)!=16:
                        raise ValueError("unverified group counters")
                    profile=json.loads(Path(f"bench/m5_stream_cuda_w2map{budget}.json").read_bytes())["records"]
                for j,rec in enumerate(repairs):
                    seq,a,b,c,d,e,f=map(int,rec[:-1])
                    if (j!=seq or a!=d or a!=row["rows"][j]["drafts"] or not 0<=c<=b or not 0<=f<=e):
                        raise ValueError(f"unexpected sparse counters {rec}")
                    if target:
                        if groups[j][0]!=j:
                            raise ValueError("group index")
                        for k,li in enumerate(layers):
                            r=profile[28*j+li]
                            if gate:
                                if not ((b,e)[k]<=r[3] and (c,f)[k]<=r[6] and 0<=groups[j][1+k]<=r[7]):
                                    raise ValueError(f"invalid gated coverage {j} {li}")
                            elif (r[3],r[6],r[7])!=((b,e)[k],(c,f)[k],groups[j][1+k]):
                                raise ValueError(f"unmatched demand {j} {li} {groups[j]} {r}")
                        row["rows"][j]["groups"]=groups[j][1:]
                    row["rows"][j].update(repair=float(rec[-1]),partial_misses=[b,e],restored=[c,f])
            if row["binary"]!=binary or row["arm"]!=arm or row["partial"]!=partial or row["slots"]!=prior["slots"]:
                raise ValueError("build drift")
            for x,y in zip(row["rows"],prior["rows"],strict=True):
                if any(x[k]!=y[k] for k in ("task","output_sha256","generated","choices","drafts","windows","prompt_misses","decode_misses")):
                    raise ValueError(f"output drift {x['task']}")
            if gate and partial:
                for k,li in enumerate((2,4)):
                    expected=sum(m*q[0] for m,q in enumerate(bins[str(li)]) if m>=3)
                    if sum(x["partial_misses"][k] for x in row["rows"])!=expected:
                        raise ValueError("threshold count mismatch")
            runs.append(row["rows"])
            print(budget,i,partial,row["peak_mib"],flush=True)
            if not path.exists():
                with path.open("x") as f:
                    json.dump(row,f,indent=2,allow_nan=False)
                    f.write("\n")
                time.sleep(5)
        for label,x,y in (("partial",0,3),("dense",1,2)):
            rows=runs[x]+runs[y]
            def rate(group):
                return sum(r["generated"]-1 for r in group)/sum(r["decode"] for r in group)
            result[f"{budget}_{label}"]=dict(decode_tps=rate(rows),pair=[rate(runs[x]),rate(runs[y])],
                repair_s=sum(r.get("repair",0) for r in rows),
                total_tps=sum(r["generated"] for r in rows)/sum(r["decode"]+r["ttft"]+r.get("repair",0) for r in rows))
    return result


if __name__=="__main__":
    report=run(sys.argv[1])
    with Path("bench/m5_stream_cuda_w2cli.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
