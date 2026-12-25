"""Extract phase evidence from fresh CLI logs, alongside timing JSON."""
from pathlib import Path
import hashlib
import json
import re
from statistics import median
import sys
from report_m5_cuda_prefcold import report


def phase_evidence(budget):
    report(budget)
    slots = 5974 if budget == "full" else 1885
    rows = []
    for i in (1, 3, 4, 7):
        for k in range(4):
            path = Path(f"bench/m5_stream_cuda_prefcold{budget}_{i}_{k}.json")
            r = json.loads(path.read_bytes())
            raw = (Path(".stream-lab/mtptraces") / r["log"]).read_bytes()
            status = raw.decode("utf-8", errors="replace")
            copy = re.findall(r"14848 experts page-locked in host memory \(49\.6 GB\) in ([\d.]+) s",status)
            graphs = re.findall(r"graphs captured ahead: (\d+) graphs in (\d+) ms",status)
            gpu = f"the card chooses, places and fetches the experts itself ({slots} places)"
            if (len(copy)!=1 or len(graphs)!=1 or status.count(gpu)!=1
                    or "29 layers of experts mapped to the card" not in status
                    or "29 of 29 the same bytes" not in status
                    or "THE MAPPING" in status or "no page-locked memory" in status):
                raise ValueError(f"unverified GPU path {path}")
            count, ms = map(int,graphs[0])
            fill = float(copy[0])
            if not (0 < fill < r["cold"]-r["prefill"] and count and ms):
                raise ValueError(f"unmatched startup {path}")
            rows.append(dict(log=r["log"],sha256=hashlib.sha256(raw).hexdigest(),
                             task=r["task"],side=r["side"],cold=r["cold"],prefill=r["prefill"],
                             expert_fill=fill,graphs=count,graph_ms=ms,gpu_slots=slots,mapped_checks=29))
    for key in ("cold","expert_fill","graph_ms","prefill"):
        values = [r[key] for r in rows]
        print(key,"min median max",min(values),median(values),max(values))
    print("expert fill fraction of total cold TTFT",sum(r["expert_fill"] for r in rows)/sum(r["cold"] for r in rows))
    out = Path(f"bench/m5_stream_cuda_coldphase{budget}.json")
    payload = json.dumps(rows,indent=2,allow_nan=False)+"\n"
    if out.exists():
        if out.read_text()!=payload:
            raise ValueError("changed phase evidence")
    else:
        with out.open("x") as f:
            f.write(payload)


if __name__=="__main__":
    phase_evidence(sys.argv[1])
