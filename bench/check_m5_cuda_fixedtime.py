"""Cold CLI starts, ABBA or BAAB by prompt. Measure decode after first token."""
import json
from pathlib import Path
import sys
import time
from check_m5_cuda_mtptrace import capture, KEYS, BUDGETS


def run(owner,mode):
    places,_,limit = BUDGETS[mode]
    arms = ["fixedbase","fixedcredit"]
    rows = {a:[] for a in arms}
    for i,key in enumerate(KEYS):
        ref = json.loads(Path(f"bench/m5_stream_cuda_fixedbase_{key}.json").read_bytes())
        for trial,idx in enumerate((0,1,1,0)):
            arm = arms[idx^(i%2)]
            path = Path(f"bench/m5_stream_cuda_{mode}_{key}_{trial}.json")
            fresh = not path.exists()
            capture(key,owner,arm,trial,mode)
            r = json.loads(path.read_bytes())
            # Adaptive scheduling can change expert visits, never the greedy text.
            if mode=="adaptive16":
                if r["schedule"]!="adaptive" or r["choices"]<=0:
                    raise ValueError(f"missing schedule: {path}")
            elif r["choices"]!=ref["choices"]:
                raise ValueError(f"choice drift: {path}")
            arm_ref = json.loads(Path(f"bench/m5_stream_cuda_{arm}_{key}.json").read_bytes())
            if r["arm"]!=arm or r["slots"]!=29*places or r["peak_mib"]>=limit or r["trial"]!=trial or any(
                arm_ref[k]!=r[k] for k in ("input_sha256","output_sha256","generated","task","binary")):
                raise ValueError(f"drift: {path}")
            rows[arm].append(r)
            print(key,arm,r["tps"],flush=True)
            if fresh:
                time.sleep(5)
    result = {}
    for a,data in rows.items():
        if len({r["binary"] for r in data})!=1:
            raise ValueError("build drift")
        result[a] = dict(tps=sum(r["generated"]-1 for r in data)/sum(r["decode_s"] for r in data),
                         peak_mib=max(r["peak_mib"] for r in data),
                         prefill_s=sum(r["prefill_s"] for r in data),
                         cold_first_s=sum(r["cold_first_s"] for r in data)/len(data),
                         misses=sum(r["misses"] for r in data))
        if mode=="adaptive16":
            result[a].update(windows=list(map(sum,zip(*(r["windows"] for r in data)))),
                             drafts=sum(r["drafts"] for r in data),paused=sum(r["paused"] for r in data),
                             copies=sum(r["copies"] for r in data))
    result["paired_decode_gain_pct"] = {key:100*(sum(r["decode_s"] for r in rows[arms[0]] if r["task"]==key)/
        sum(r["decode_s"] for r in rows[arms[1]] if r["task"]==key)-1) for key in KEYS}
    return result


if __name__=="__main__":
    mode = sys.argv[2] if len(sys.argv)>2 else "fixedtime"
    report = run(sys.argv[1],mode)
    print(report)
    with Path(f"bench/m5_stream_cuda_{mode}.json").open("x") as f:
        json.dump(report,f,indent=2)
        f.write("\n")
