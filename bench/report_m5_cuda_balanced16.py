"""Report a matched 65 vs 78 slots/layer crossover on a single resident GPU."""
import json
from pathlib import Path
from check_m5_cuda_halfdocs import verify


def collect():
    ref=json.loads(Path("bench/m5_stream_cuda_halfdocscompact_0.json").read_bytes())
    arms=[[],[]]
    logs=set()
    controls={False:ref}
    for i,balanced in enumerate((False,True,True,False)):
        row=json.loads(Path(f"bench/m5_stream_cuda_balanced16_{i}.json").read_bytes())
        verify(row,ref,controls.setdefault(balanced,row),ref["binary"],True,True,balanced=balanced)
        if row["log"] in logs or row["log"]==ref["log"]:
            raise ValueError("duplicate launch")
        logs.add(row["log"])
        print(i,row["slots"],row["peak_mib"])
        arms[balanced].extend(row["rows"])
    return arms


def summarize(arms):
    def metrics(rows):
        ttft=sum(x["ttft"] for x in rows)
        decode=sum(x["decode"] for x in rows)
        tokens=sum(x["generated"] for x in rows)
        return dict(decode_tps=(tokens-len(rows))/decode,total_tps=tokens/(decode+ttft),
                    ttft_s=ttft/len(rows),prompt_misses=sum(x["prompt_misses"] for x in rows),
                    decode_misses=sum(x["decode_misses"] for x in rows))
    a,b=map(metrics,arms)
    for k in a:
        print(k,round(a[k],4),round(b[k],4),round(100*(b[k]/a[k]-1),2),"%")
    for k in ("ttft","decode","decode_misses"):
        print(k,"wins",sum(y[k]<x[k] for x,y in zip(*arms,strict=True)),"/",len(arms[0]))


if __name__=="__main__":
    summarize(collect())
