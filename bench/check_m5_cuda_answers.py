"""Free-running held-out answers on CUDA. No model text is logged or executed."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

import check_m5_cuda_panel as gpu
from check_m5_answer import visible


def score(key, tokens):
    if tokens[-1]!=2:
        return None
    exe = Path.home()/".cache/inferensmotor/venv-mistral-common/Scripts/python.exe"
    code = """
import json,sys
from pathlib import Path
sys.path.insert(0,"bench")
from check_m5_answer import correct
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
tk=Tekkenizer.from_file(Path.home()/".cache/inferensmotor/mistral5-nano-release/tekken.json")
key,ids=json.load(sys.stdin)
if key.startswith("transfer_"):
    targets=json.loads(Path("bench/m5_stream_transfer_expected.json").read_bytes())
    print(int(tk.decode(ids).strip()==targets[key]))
else:
    print(int(correct(key,tk.decode(ids))))
"""
    return subprocess.check_output([str(exe),"-B","-c",code],text=True,
                                   input=json.dumps([key,visible(tokens)])).strip()=="1"


def advance(model, ids):
    model.s.hybrid = False
    try:
        model.forward(ids)
    except gpu.PrefixReady:
        # forward normally updates this counter after the final block.
        model.n_seen += len(ids)
        return
    raise ValueError("branch point missing")


def predict(model, hybrid, tail, head):
    h,routes = model.branch(hybrid,tail)
    if not h.is_cuda:
        raise ValueError("CPU fallback")
    logits = torch.cat([h[-1:]@w.float().T for w in head.split(8192)],dim=1)
    if not torch.isfinite(logits).all():
        raise ValueError("invalid logits")
    return int(logits.argmax()),routes


def run(key, store, head, gain=None, panel_tag="panel",limit=192):
    transfer = key.startswith("transfer_")
    if transfer:
        ids,digest = gpu.fixture(key)
        if gain is None:
            panel = gpu.load("cuda_"+panel_tag+"_"+key)
        else:
            panel = gpu.load("cuda_groupgainpanel_"+key)
            if panel["gain_sha256"]!=gain["gain_sha256"]:
                raise ValueError("unpaired gain manifest")
        if panel["manifest_sha256"]!=manifest_hash or panel["input_sha256"]!=digest:
            raise ValueError("unpaired CUDA panel")
    else:
        ids = list(map(int,(gpu.LAB/("hold_"+key)/"ids.txt").read_text().split(",")))
        digest = hashlib.sha256(np.asarray(ids,dtype="<i8").tobytes()).hexdigest()
        if digest!=gpu.load("reserve_hold_"+key)["control"]["input_sha256"]:
            raise ValueError("input drift")
    start = time.monotonic()
    store.used.clear()
    def fresh():
        model = gpu.Model(store,json.loads((gpu.ROOT/"params.json").read_bytes()))
        model.check = gpu.check
        return model
    reference = fresh()
    candidate = reference
    a,b = [],[]
    ta,tb = [{},{}],[{},{}]
    first = None
    for step in range(limit):
        gpu.check()
        shared = candidate is reference
        if not a or a[-1]!=2:
            advance(reference,ids if not a else a[-1:])
            token,r = predict(reference,False,ta,head)
            a.append(token)
        if not b or b[-1]!=2:
            if not shared:
                advance(candidate,b[-1:])
            token,s = predict(candidate,True,tb,head)
            b.append(token)
            if shared and not torch.equal(r,s):
                raise ValueError("unpaired routing")
        if transfer and step==0:
            if ((a[0]==b[0])!=panel["first_equal"] or
                    torch.bincount(r.flatten(),minlength=512).tolist()!=panel["route_counts"]):
                raise ValueError("prompt replay drift")
        if shared and a[-1]!=b[-1]:
            first = step
            # Fork the recurrent state exactly once. Never force one answer
            # along the other model's trajectory after divergence.
            candidate = fresh()
            candidate.n_seen = reference.n_seen
            candidate.state = [{k:v.clone() for k,v in st.items()} for st in reference.state]
        if a[-1]==b[-1]==2:
            break
        if (step+1)%10==0:
            print(key,step+1,"steps",flush=True)
    if not store.used:
        raise ValueError("no mixed exposure")
    complete = a[-1]==b[-1]==2
    return dict(task=key,input_sha256=digest,manifest_sha256=manifest_hash,
                reference_steps=len(a),mixed_steps=len(b),reference_eos=a[-1]==2,
                mixed_eos=b[-1]==2,first_difference=first,active=sorted(store.used),
                visible_equal=visible(a)==visible(b) if complete else None,
                reference_correct=score(key,a),mixed_correct=score(key,b),
                device=torch.cuda.get_device_name(),seconds=time.monotonic()-start,
                peak_allocated=torch.cuda.max_memory_allocated())


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    manifest = gpu.load("mixed_calibration")
    manifest_hash = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    if (manifest_hash!=gpu.load("cuda_direct")["manifest_sha256"] or
            not gpu.audit(manifest,gpu.load("sweep_calibration"),gpu.load("reserve_plan"))["passed"]):
        raise ValueError("calibration drift")
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        store = gpu.Store(manifest)
        raw,dtype = store.raw("output.weight")
        if dtype!="BF16":
            raise ValueError("head dtype")
        head = gpu.upload(raw).view(torch.bfloat16)
        for key in sys.argv[2:]:
            if key not in ("sv","code","tool",*gpu.load("transfer_ids")):
                raise ValueError("unknown answer")
            path = Path(f"bench/m5_stream_cuda_answer_{key}.json")
            if path.exists():
                continue
            torch.cuda.reset_peak_memory_stats()
            stats = run(key,store,head)
            if key.startswith("transfer_"):
                target = gpu.load("transfer_expected")[key]
                stats["target_sha256"] = hashlib.sha256(target.encode()).hexdigest()
            print(stats,flush=True)
            with path.open("x") as f:
                json.dump(stats,f,indent=2,allow_nan=False)
                f.write("\n")
