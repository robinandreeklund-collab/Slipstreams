"""Diagnostic 384-token reruns only for incomplete sides. Keep the 192-token gate frozen."""
import json
from pathlib import Path
import sys
import time

import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_answers import advance, predict, score
from report_m5_cuda_answers import report


class DenseCache:
    """Cache only invariant dense tensors, never switched expert weights."""
    def __init__(self, *args):
        super().__init__(*args)
        self.fixed = {}
        self.size = 0

    def linear(self, prefix):
        if prefix in self.fixed:
            return self.fixed[prefix]
        w = super().linear(prefix)
        size = w.numel()*w.element_size()
        if self.size+size <= 3*2**30:
            self.fixed[prefix] = w
            self.size += size
        return w


class CachedStore(DenseCache,gpu.Store):
    pass


def rerun(key,side,prior,store,head):
    ids,digest = gpu.fixture(key)
    panel = gpu.load("cuda_panel_"+key)
    if (digest!=prior["input_sha256"] or prior[side+"_steps"]!=192 or
            prior[side+"_eos"] or prior["device"]!=torch.cuda.get_device_name()):
        raise ValueError("unexpected rerun")
    model = gpu.Model(store,json.loads((gpu.ROOT/"params.json").read_bytes()))
    model.check = gpu.check
    tail = [{},{}]
    tokens = []
    store.used.clear()
    started = time.monotonic()
    for step in range(384):
        gpu.check()
        advance(model,ids if not tokens else tokens[-1:])
        token,r = predict(model,side=="mixed",tail,head)
        if not step and torch.bincount(r.flatten(),minlength=512).tolist()!=panel["route_counts"]:
            raise ValueError("prefill route drift")
        tokens.append(token)
        if token==2:
            if len(tokens)<=192:
                raise ValueError("truncation did not reproduce")
            break
        if len(tokens)%32==0:
            print(key,side,len(tokens),flush=True)
    if bool(store.used)!=(side=="mixed"):
        raise ValueError("wrong expert policy")
    return dict(task=key,side=side,input_sha256=digest,target_sha256=prior["target_sha256"],
                manifest_sha256=prior["manifest_sha256"],limit=384,steps=len(tokens),
                eos=tokens[-1]==2,correct=score(key,tokens),device=torch.cuda.get_device_name(),
                seconds=time.monotonic()-started,cache_bytes=store.size,
                peak_allocated=torch.cuda.max_memory_allocated())


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    if report()["pending"]:
        raise ValueError("incomplete answer panel")
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        store = CachedStore(gpu.load("mixed_calibration"))
        raw,dtype = store.raw("output.weight")
        if dtype!="BF16":
            raise ValueError("head dtype")
        head = gpu.upload(raw).view(torch.bfloat16)
        for key in gpu.load("transfer_ids"):
            prior = gpu.load("cuda_answer_"+key)
            for side in ("reference","mixed"):
                path = Path(f"bench/m5_stream_cuda_extend_{key}_{side}.json")
                if prior[side+"_eos"] or path.exists():
                    continue
                torch.cuda.reset_peak_memory_stats()
                result = rerun(key,side,prior,store,head)
                print(result,flush=True)
                with path.open("x") as f:
                    json.dump(result,f,indent=2,allow_nan=False)
                    f.write("\n")
