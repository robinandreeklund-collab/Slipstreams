"""Longer paired diagnostic only. Preserve the frozen 192-step incomplete verdict."""
import json
from pathlib import Path
import sys
import torch

import check_m5_cuda_answers as answers
import check_m5_cuda_panel as gpu
from check_m5_cuda_layeranswers import CachedLayer
from check_m5_cuda_pairpanel import candidate,digest
from check_m5_cuda_expand import enable_mixed


def run():
    key = "transfer_en"
    prior = gpu.load("cuda_layeranswer_"+key)
    reference = gpu.load("cuda_extend_"+key+"_reference")
    if (prior["reference_eos"] or prior["mixed_eos"] or prior["first_difference"] is not None
            or prior["reference_steps"]!=192 or prior["mixed_steps"]!=192):
        raise ValueError("not a matched truncation")
    store = CachedLayer({"records":candidate(67).records})
    answers.manifest_hash = digest(store.records)
    enable_mixed(store)
    raw,dtype = store.raw("output.weight")
    if dtype!="BF16":
        raise ValueError("head dtype")
    row = answers.run(key,store,gpu.upload(raw).view(torch.bfloat16),panel_tag="momentpanel",limit=384)
    if (any(row[k]!=prior[k] for k in ("input_sha256","manifest_sha256","task","device"))
            or reference["input_sha256"]!=row["input_sha256"] or reference["device"]!=row["device"]
            or reference["target_sha256"]!=prior["target_sha256"]
            or any(row["reference_"+k]!=reference[k] for k in ("eos","correct","steps"))
            or min(row["mixed_steps"],row["reference_steps"])<=192
            or (row["first_difference"] is not None and row["first_difference"]<192)):
        raise ValueError("unmatched English diagnostic")
    row.update(target_sha256=prior["target_sha256"],limit=384)
    return row


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        result = run()
    print({k:v for k,v in result.items() if k!="active"},flush=True)
    with Path("bench/m5_stream_cuda_layerextend.json").open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
