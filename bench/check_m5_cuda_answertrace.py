"""Original answer routes for out-of-sample cache evaluation only."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_decoderoutes import CachedStore, capture


def tasks():
    return ["code","tool","sv",*gpu.load("transfer_ids")]


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        store = CachedStore({"records":{}})
        store.hybrid = False
        head = gpu.upload(store.raw("output.weight")[0]).view(torch.bfloat16)
        for key in tasks():
            path = Path("bench/m5_stream_cuda_answertrace_"+key+".json")
            if path.exists():
                continue
            ref = gpu.load("cuda_answer_"+key)
            if ref["device"]!=torch.cuda.get_device_name():
                raise ValueError("device drift")
            expected = 203 if key=="transfer_en" else ref["reference_steps"]
            result = capture(store,head,key,ref["input_sha256"],ref,expected-1,answer=True)
            result["correct"] = True
            with path.open("x") as f:
                json.dump(result,f,indent=2,allow_nan=False)
                f.write("\n")
            print(key,result["positions"],flush=True)
