"""Check the mixed calibration manifest against the frozen sweep and plan."""
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
from m5_stream_mixed_gate import audit


def load(name):
    return json.loads(Path(__file__).with_name(f"m5_stream_{name}.json").read_bytes())


if __name__=="__main__":
    print(audit(load("mixed_calibration"),load("sweep_calibration"),load("reserve_plan")))
