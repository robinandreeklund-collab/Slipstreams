"""Change only layer 65 when the projected allocation transfers across calibration prompts."""
import json
from pathlib import Path
from check_m5_cuda_jointpair import main,gpu,digest

if __name__=="__main__":
    row=gpu.load("cuda_projectexact")[0]
    prior=gpu.load("cuda_projectcv")[0]
    if (row["layer"]!=65 or not row["passed"] or row["wins"]!=16 or len(row["folds"])!=16
            or row["keep"]!=prior["keep"] or len(set(row["keep"]))!=140):
        raise ValueError("projected allocation control")
    records={k:v for k,v in gpu.load("cuda_pack65")["experts"].items() if int(k) not in row["keep"]}
    result={"65":dict(row,manifest_sha256=digest(records),original=dict(total=row["raw"]),
                      candidate=dict(total=row["up"]),positions=gpu.load("cuda_jointrank")["65"]["positions"])}
    path=Path("bench/m5_stream_cuda_projectrank.json")
    if not path.exists():
        with path.open("x") as f:
            json.dump(result,f,indent=2,allow_nan=False)
            f.write("\n")
    if json.loads(path.read_bytes())!=result:
        raise ValueError("stale policy")
    main(project=True)
