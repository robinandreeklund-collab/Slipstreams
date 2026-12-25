"""Verify the frozen combined executable, paired route records, timings and EOS gates."""
import json
from pathlib import Path
import sys
from report_m5_cuda_prefcold import report


def run(budget, eos, *, file_read=False):
    if budget not in ("full","compact"):
        raise ValueError(budget)
    tag="fileread" if file_read else "combined"
    series="readeos" if file_read else "comboeos"
    audit=json.loads(Path(f"bench/m5_stream_cuda_{tag}.json").read_bytes())
    original=json.loads(Path("bench/m5_stream_cuda_exacttail.json").read_bytes())
    ref={r["task"]:r for r in original["rows"] if r["enabled"]}
    for enabled in (False,True):
        rows=[r for r in audit["rows"] if r["split"]==enabled]
        if len(rows)!=4 or {r["task"] for r in rows}!=ref.keys():
            raise ValueError("incomplete audit")
        for r in rows:
            if (r["binary"]!=audit["binary"] or r["side"]!=enabled
                    or any(r[k]!=ref[r["task"]][k] for k in
                           ("prompt","choices","entries","digest","output_sha256","chunks"))):
                raise ValueError(f"unmatched routes {r['task']}")
        print("combined",enabled,"ordered choices",sum(r["choices"] for r in rows))
    report(budget,combined=True,file_read=file_read)
    if eos:
        answers=json.loads(Path("bench/m5_stream_cuda_func16_funcbase.json").read_bytes())["rows"]
        logs=set()
        total=peak=0
        for a in answers:
            key=a["task"]
            r=json.loads(Path(f"bench/m5_stream_cuda_{series}{budget}_{key}.json").read_bytes())
            source=json.loads(Path(f"bench/m5_stream_cuda_answer_{key}.json").read_bytes())
            if (r["binary"]!=audit["binary"] or r["input_sha256"]!=source["input_sha256"]
                    or not r["correct"] or not r["eos"] or r["slots"]!=(1885 if budget=="compact" else 5974)
                    or not 0<r["peak_mib"]<(16384 if budget=="compact" else 29000)
                    or any(r[k]!=a[k] for k in ("task","generated","choices","output_sha256"))):
                raise ValueError(f"unmatched answer {key}")
            logs.add(r["log"])
            total+=r["generated"]
            peak=max(peak,r["peak_mib"])
        if len(logs)!=11:
            raise ValueError("missing independent processes")
        print(budget,"matched EOS",len(logs),"tokens",total,"peak MiB",peak)


if __name__=="__main__":
    run(sys.argv[1],"--eos" in sys.argv[2:],file_read="--file-read" in sys.argv[2:])
