"""Audit predictor exposure summaries against the frozen paired reports."""
import json
import math
from pathlib import Path

import numpy as np


def main():
    folder = Path(__file__).resolve().parent
    lab = folder.parent/".stream-lab"
    plan = json.loads((folder/"m5_stream_reserve_plan.json").read_bytes())
    summary = {}
    for key in json.loads((folder/"m5_stream_fare_ids.json").read_bytes()):
        old = json.loads((folder/f"m5_stream_reserve_{key}.json").read_bytes())
        new = json.loads((lab/f"{key}-locality.json").read_bytes())
        summary[key] = new.pop("locality")
        if new != old:
            raise ValueError(f"{key} baseline drift")
        ids = np.load(lab/old["control"]["fixture"]/"sub67_moe_topk_ids.npy")[:-1]
        for name,cfg in plan["policies"].items():
            mask = np.isin(ids,list(set(plan["selected"])-set(cfg["keep"]))).any(1)
            r = summary[key][name]
            a,b = r["exposed"],r["unexposed"]
            if a["n"] != mask.sum() or b["n"] != (~mask).sum() or r["peak_exposed"] != mask[r["peak_position"]]:
                raise ValueError("coverage mismatch")
            m = old["results"][name]["prompt_next"]
            if not math.isclose(a["net"]+b["net"],m["n"]*(m["nll_b"]-m["nll_a"]),abs_tol=1e-10):
                raise ValueError("loss mismatch")
            print(key,name,round(a["net"],5),round(b["net"],5),round(r["peak_delta"],5))
    with (folder/"m5_stream_fare_locality.json").open("x") as f:
        json.dump(summary,f,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
