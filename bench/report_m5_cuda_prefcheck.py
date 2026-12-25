"""Compare complete mirrored prefill runs and report prompt-length dependence."""
from pathlib import Path
import json
import sys


def report(budget,panel):
    if budget not in ("16","full","compact","repeat") or panel not in ("prefside","prefcheck"):
        raise ValueError("unknown experiment")
    def read(i):
        return json.loads(Path(f"bench/m5_stream_cuda_{panel}{budget}_{i}.json").read_bytes())
    rows=[read(i) for i in range(2,6)]
    if panel=="prefcheck":
        for i in (0,1):
            gate=read(i)
            if (gate["binary"]!=rows[0]["binary"] or gate["side"]!=bool(i) or len(gate["rows"])!=11
                    or any(not r["eos"] or not r["correct"] for r in gate["rows"])):
                raise ValueError("missing EOS evidence")
        if budget!="repeat":
            rows=[rows[i] for i in (1,0,3,2)]
    if ([r["side"] for r in rows]!=[False,True,True,False] or
            any(r["profile"] or r["binary"]!=rows[0]["binary"] or len(r["rows"])!=16 for r in rows)):
        raise ValueError("invalid quartet")
    for group in zip(*(r["rows"] for r in rows),strict=True):
        for k in ("task","generated","choices","drafts","output_sha256","prompt_choices",
                  "prompt_misses","decode_misses","windows","paused","copies"):
            if any(r[k]!=group[0][k] for r in group):
                raise ValueError("unmatched runs")
    print(panel,budget,"peak MiB",max(r["peak_mib"] for r in rows))
    for lo,hi in ((0,1281),(0,513),(513,1025),(1025,1281)):
        def selected(i):
            return [r for r in rows[i]["rows"] if lo<=r["prompt_choices"]//280<hi]
        a,b,c,d=map(selected,range(4))
        if not a:
            continue
        def metrics(g):
            tokens=sum(r["generated"] for r in g)
            read=sum(r["ttft"] for r in g)
            decode=sum(r["decode"] for r in g)
            return [read*1000/len(g),sum(r["prompt_choices"]/280 for r in g)/read,
                    (tokens-len(g))/decode,tokens/(decode+read)]
        x,y=metrics(a+d),metrics(b+c)
        print(lo,hi,"n",len(a),"TTFT ms, prompt tokens/TTFT, decode, request",
              [round(q,2) for q in x],"->",[round(q,2) for q in y])
        print("TTFT change %",round(100*(y[0]/x[0]-1),2),"pairs",
              [round(100*(metrics(t)[0]/metrics(u)[0]-1),2) for u,t in ((a,b),(d,c))],
              "wins",[sum(j["ttft"]<i["ttft"] for i,j in zip(u,t,strict=True)) for u,t in ((a,b),(d,c))])


if __name__=="__main__":
    report(*sys.argv[1:])
