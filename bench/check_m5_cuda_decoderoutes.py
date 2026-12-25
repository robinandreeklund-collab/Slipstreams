"""Original CUDA greedy generation. Retain only expert IDs, no generated text."""
import hashlib
import json
from pathlib import Path
import struct
import sys
import time
import torch

import check_m5_cuda_panel as gpu
from check_m5_cuda_extend import CachedStore
from check_m5_cuda_answers import advance, predict


class Trace(gpu.Model):
    def dump(self,name,x):
        super().dump(name,x)
        if name.endswith("_moe_topk_ids"):
            self.all_ids[int(name[3:5])] = x


def capture(store,head,key,sha,ref,limit=48,answer=False,panel=False):
    start = time.monotonic()
    folder = "hold_"+key if answer and not key.startswith("transfer_") else key
    ids = list(map(int,(gpu.LAB/folder/"ids.txt").read_text().split(",")))
    if hashlib.sha256(struct.pack(f"<{len(ids)}q",*ids)).hexdigest()!=sha or sha!=ref["input_sha256"]:
        raise ValueError("input drift")
    model = Trace(store,json.loads((gpu.ROOT/"params.json").read_bytes()))
    model.check = gpu.check
    layers = gpu.load("cuda_allroutes")["layers"]
    tail = [{},{}]
    parts = []
    tokens = []
    for step in range(limit+1):
        gpu.check()
        model.all_ids = {}
        batch = [token] if step else ids
        advance(model,batch)
        token,_ = predict(model,False,tail,head)
        tokens.append(token)
        if list(model.all_ids)!=layers or store.used:
            raise ValueError("layer coverage")
        r = torch.stack(list(model.all_ids.values()),dim=1)
        if (not r.is_cuda or r.shape!=(len(batch),28,10) or (r<0).any()
                or (r>=512).any() or (r.sort(2).values.diff(dim=2)<=0).any()):
            raise ValueError("invalid trace")
        if not step:
            data = r.short().contiguous().cpu().numpy().tobytes()
            prefill = hashlib.sha256(data).hexdigest()
            if panel and torch.bincount(r[:,-1].flatten().long(),minlength=512).tolist()!=ref["route_counts"]:
                raise ValueError("unmatched initial routing")
            if answer or panel:
                dest = gpu.LAB/"allroutes"/(prefill+".bin")
                if not dest.exists():
                    with dest.open("xb") as f:
                        f.write(data)
                if dest.read_bytes()!=data:
                    raise ValueError("answer prompt persistence")
            elif prefill!=ref["routes"]:
                raise ValueError("prefill drift")
            print(key,"prefill verified",flush=True)
        else:
            parts.append(r.short())
        if token==2:
            break
    if answer:
        from check_m5_cuda_answers import score
        if not score(key,tokens) or len(tokens)!=limit+1:
            raise ValueError("answer correctness or length drift")
    if not parts:
        raise ValueError("no decode")
    raw = torch.cat(parts).contiguous().cpu().numpy().tobytes()
    digest = hashlib.sha256(raw).hexdigest()
    path = gpu.LAB/"allroutes"/(digest+".bin")
    if not path.exists():
        with path.open("xb") as f:
            f.write(raw)
    if path.read_bytes()!=raw:
        raise ValueError("trace persistence")
    return dict(device=torch.cuda.get_device_name(),input_sha256=sha,prefill=prefill,prompt_length=len(ids),
                routes=digest,positions=len(parts),limit=limit,eos=token==2,
                diagnostic_seconds=round(time.monotonic()-start,2))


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
        for key,sha in gpu.load("calplus_ids").items():
            path = Path("bench/m5_stream_cuda_decoderoutes_"+key+".json")
            if path.exists():
                continue
            result = capture(store,head,key,sha,gpu.load("cuda_allroutes")["cases"][key])
            with path.open("x") as f:
                json.dump(result,f,indent=2,allow_nan=False)
                f.write("\n")
            print(key,result["positions"],result["diagnostic_seconds"],flush=True)
