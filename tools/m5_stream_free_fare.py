"""Compare complete answers on the frozen fare and transfer panels, no external calls."""
import argparse
import gc
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

import m5_ref as ref
from m5_stream_answer import guard, LAB
from m5_stream_free import Hybrid, MomentHybrid

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"bench"))
from check_m5_answer import visible


def correct(ids, target="235"):
    # Only the visible answer reaches the tokenizer environment.
    exe = Path.home()/".cache/inferensmotor/venv-mistral-common/Scripts/python.exe"
    code = """
import json,sys
from pathlib import Path
from mistral_common.tokens.tokenizers.tekken import Tekkenizer
tk=Tekkenizer.from_file(Path.home()/".cache/inferensmotor/mistral5-nano-release/tekken.json")
assert tk.eos_id==2 and tk.id_to_piece(34)=="[THINK]" and tk.id_to_piece(35)=="[/THINK]"
ids,target=json.load(sys.stdin)
print(int(tk.decode(ids).strip()==target))
"""
    return subprocess.check_output([str(exe),"-B","-c",code],input=json.dumps([ids,target]),text=True).strip()=="1"


@torch.inference_mode()
def generate(prompt, folder, plan, manifest=None, first_changed=False):
    guard(True)
    release = Path.home()/".cache/inferensmotor/mistral5-nano-release"
    if manifest:
        store = MomentHybrid(release,plan,manifest,"sweep")
    else:
        store = Hybrid(release,plan) if plan else ref.Store(release)
    model = ref.Model(store,json.loads((release/"params.json").read_bytes()),keep_weights=True)
    tokens = []
    saved = np.load(folder/"logits.npy")[-1]
    for i in range(192):
        guard()
        logits = model.forward(prompt if i==0 else tokens[-1:])[-1]
        token = int(logits.argmax())
        if i==0:
            if (token != int(saved.argmax())) != first_changed:
                raise ValueError("first-token control")
            if not plan and not np.array_equal(saved,logits.numpy()):
                raise ValueError("reference prefill drift")
            if plan and not store.visits:
                raise ValueError("no compressed exposure")
        tokens.append(token)
        if (i+1)%10==0 or token==2:
            print("hybrid" if plan else "reference",i+1,"steps",flush=True)
        if token==2:
            break
    return tokens, len(store.decoded) if plan else 0


def run(key):
    torch.set_num_threads(2)
    folder = LAB/key
    plan = json.loads(Path("bench/m5_stream_reserve_plan.json").read_bytes())
    transfer = key.startswith("transfer_")
    tag = "sweep" if transfer else "reserve"
    frozen = json.loads(Path(f"bench/m5_stream_{tag}_{key}.json").read_bytes())
    manifest = frozen["restoration"]["manifest_sha256"] if transfer else None
    target = json.loads(Path("bench/m5_stream_transfer_expected.json").read_bytes())[key] if transfer else "235"
    prompt = list(map(int,(folder/"ids.txt").read_text().split(",")))
    digest = hashlib.sha256(np.asarray(prompt,dtype="<i8").tobytes()).hexdigest()
    plan_hash = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    if digest!=frozen["control"]["input_sha256"] or plan_hash!=frozen["control"]["plan_sha256"]:
        raise ValueError("frozen identity")
    mode = "sweep" if transfer else "sensitivity"
    changed = bool(frozen["results"][mode]["generation"]["changes"])
    if changed and not transfer:
        raise ValueError("first-token agreement prerequisite")
    a,_ = generate(prompt,folder,None)
    gc.collect()
    b,active = generate(prompt,folder,plan,manifest,changed)
    result = dict(input_sha256=digest,plan_sha256=plan_hash,active_experts=active,
                  reference_steps=len(a),hybrid_steps=len(b),reference_eos=a[-1]==2,hybrid_eos=b[-1]==2,
                  first_difference=next((i for i,(x,y) in enumerate(zip(a,b)) if x!=y),None),
                  visible_tokens_equal=None,reference_correct=None,hybrid_correct=None)
    if transfer:
        result.update(manifest_sha256=manifest,target_sha256=hashlib.sha256(target.encode()).hexdigest())
    if a[-1]==2:
        result["reference_correct"] = correct(visible(a),target)
    if b[-1]==2:
        result["hybrid_correct"] = correct(visible(b),target)
    if a[-1]==b[-1]==2:
        result["visible_tokens_equal"] = visible(a)==visible(b)
    return result


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    transfer = json.loads(Path("bench/m5_stream_transfer_ids.json").read_bytes())
    parser.add_argument("key",choices=["fare_fr","fare_es","fare_en",*transfer])
    args = parser.parse_args()
    output = Path(f"bench/m5_stream_free_{args.key}.json")
    if output.exists():
        raise FileExistsError(output)
    result = run(args.key)
    print(result)
    with output.open("x") as f:
        json.dump(result,f,indent=2,allow_nan=False)
        f.write("\n")
