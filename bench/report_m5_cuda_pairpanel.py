"""Audit matched two-layer CUDA experiments, including top-10 routing and conditional KL."""
import argparse
import hashlib
import json
import math
from pathlib import Path

from report_m5_cuda_gainpanel import stats
from report_m5_cuda_panel import KEYS,audit,load


def manifest(early):
    pack = load("cuda_pack65" if early else "cuda_momentpack")
    plan = load("cuda_protect65" if early else "cuda_layerprotect")
    active = {k:v for k,v in pack["experts"].items() if int(k) not in plan["keep"]}
    identity = hashlib.sha256(json.dumps(active,sort_keys=True).encode()).hexdigest()
    if (len(active)!=380 or pack["calibration_sha256"]!=plan["calibration_sha256"]
            or not plan["passed"] or (early and identity!=plan["records_sha256"])
            or sum(v["bytes"] for v in active.values())+132*3203072+64!=plan["bytes"]
            or plan["bytes"]>.85*pack["row2_bytes"]):
        raise ValueError("invalid calibration")
    return identity,set(map(int,active))


def allocation(early):
    pack = load("cuda_pack65" if early else "cuda_momentpack")
    plan = load("cuda_protect65" if early else "cuda_momentprotect")
    rank = sorted(range(512),key=lambda e:-plan["scores"][e])
    keep = rank[:140 if early else 134]
    records = {e:r for e,r in pack["experts"].items() if int(e) not in keep}
    size = 8256+sum((r["bytes"]+63)//64*64 for r in pack["experts"].values())+622080*len(keep)
    identity = hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()
    if (size>.85*pack["row2_bytes"] or not plan["passed"]
            or pack["calibration_sha256"]!=plan["calibration_sha256"]
            or (early and size+622080<=.85*pack["row2_bytes"])
            or (not early and identity!=plan["records_sha256"])):
        raise ValueError("budget identity")
    return identity,set(map(int,records)),size


def joined(early,distinct=False,project=False):
    f = 65 if early else 67
    rank = load("cuda_projectrank" if project else "cuda_distinctrank" if distinct else "cuda_jointrank")[str(f)]
    pack = load("cuda_pack65" if early else "cuda_momentpack")
    keep = sorted(range(512),key=lambda e:-rank["scores"][e])[:140 if early else 134]
    records = {e:r for e,r in pack["experts"].items() if int(e) not in keep}
    sha = hashlib.sha256(json.dumps(records,sort_keys=True).encode()).hexdigest()
    if (rank["keep"]!=keep or sha!=rank["manifest_sha256"] or rank["positions"]!=1685
            or rank["bytes"]!=allocation(early)[2] or rank["candidate"]["total"]>=rank["original"]["total"]):
        raise ValueError("unmatched joined policy")
    return sha,set(map(int,records))


def report(budget=False,joint=False,distinct=False,project=False):
    joint=joint or distinct or project
    left,_ = manifest(True)
    right,active = manifest(False)
    tag = "budgetpair" if budget else "pairpanel"
    if budget:
        left,_,size = allocation(True)
        right,active,_ = allocation(False)
    if joint:
        tag = "projectpair" if project else "distinctpair" if distinct else "jointpair"
        left,_ = joined(True,distinct,project)
        right,active = joined(False)
    cases = {}
    groups = {name:{} for name in ("only65","only67","both")}
    for key in KEYS:
        path = Path(f"bench/m5_stream_cuda_{tag}_{key}.json")
        if not path.exists():
            continue
        row = cases[key] = json.loads(path.read_bytes())
        old = load(("cuda_jointcontrol_" if joint else "cuda_rerankpanel_" if budget else "cuda_momentpanel_")+key)
        if joint:
            reference = load("cuda_panel_"+key)
            if (not row["prefix_hit"] or not old["prefix_hit"] or
                    any(old[k]!=reference[k] for k in ("input_sha256","reference_nll","device","route_counts"))):
                raise ValueError("unmatched joined reference")
        if budget and (row["bytes65"]!=size or row["keep65"]!=140 or not row["prefix_hit"]):
            raise ValueError("budget drift")
        audit(key,old,right,active)
        n = old["positions"]
        h = row["overlap_histogram"]
        if (row["records65"]!=left or row["records67"]!=right
                or any(row[k]!=old[k] for k in ("task","device","positions","input_sha256"))
                or len(h)!=11 or any(type(x)!=int or x<0 for x in h) or sum(h)!=n
                or row["switched"]!=n-h[10] or row["replaced"]!=sum((10-i)*x for i,x in enumerate(h))
                or row["calls67"]!=sum(old["route_counts"][i] for i in active)
                or abs(row["calls67_after65"]-row["calls67"])>row["replaced"]
                or not all(0<row[k]<=10*n for k in ("calls65","calls67","calls67_after65"))):
            raise ValueError("routing mismatch: "+key)
        for name,rows in groups.items():
            s = row["results"][name]
            if name=="only67" and any(s[k]!=old[k] for k in
                    ("kl","mixed_nll","changed","ppl_pct","first_equal","passed")):
                raise ValueError("single-layer result changed")
            if (s["reference_nll"]!=old["reference_nll"] or not 0<=s["kl"]<math.inf
                    or not math.isclose(s["switched_kl_sum"]+s["stable_kl_sum"],s["kl"]*n,abs_tol=1e-10)
                    or min(s["switched_kl_sum"],s["stable_kl_sum"]) < -1e-10
                    or not math.isclose(100*math.expm1(s["mixed_nll"]-s["reference_nll"]),s["ppl_pct"],abs_tol=1e-10)
                    or s["passed"] is not (s["kl"]<=.01 and s["ppl_pct"]<=.5 and s["first_equal"])):
                raise ValueError("metrics mismatch: "+key)
            rows[key] = dict(s,positions=n)
    positions = sum(r["positions"] for r in cases.values())
    switched = sum(r["switched"] for r in cases.values())
    replaced = sum(r["replaced"] for r in cases.values())
    results = {}
    if positions:
        for name,rows in groups.items():
            results[name] = stats(rows)
            for tag,count in (("switched",switched),("stable",positions-switched)):
                total = math.fsum(s[tag+"_kl_sum"] for s in rows.values())
                results[name][tag+"_mean_kl"] = total/count if count else None
    return dict(completed=len(cases),pending=[k for k in KEYS if k not in cases],
                positions=positions,switched=switched,replaced=replaced,
                top10_overlap=1-replaced/(10*positions) if positions else None,results=results)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save",action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--budget",action="store_true")
    modes.add_argument("--joint",action="store_true")
    modes.add_argument('--distinct',action='store_true')
    modes.add_argument('--project',action='store_true')
    args = parser.parse_args()
    result = report(args.budget,args.joint,args.distinct,args.project)
    print(json.dumps(result,indent=2))
    if args.save:
        if result["pending"]:
            parser.error("incomplete")
        tag = "projectpair" if args.project else "distinctpair" if args.distinct else "jointpair" if args.joint else "budgetpair" if args.budget else "pair"
        with Path(f"bench/m5_stream_cuda_{tag}_summary.json").open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
