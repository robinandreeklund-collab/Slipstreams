"""Free-running reserve check after a teacher-forced divergence."""
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

import m5_ref as ref
import m5_stream_pilot as codec
from m5_stream_answer import guard, LAB
from m5_stream_suffix import PRE


class Hybrid(ref.Store):
    def __init__(self, release, plan):
        super().__init__(release)
        self.records = plan["records"]
        self.active = set(plan["selected"])-set(plan["policies"]["sensitivity"]["keep"])
        if len(self.active) != 24:
            raise ValueError("unexpected selection")
        self.decoded = {}
        self.visits = 0

    def expert(self, prefix, e):
        if prefix != PRE or e not in self.active:
            return super().expert(prefix,e)
        self.visits += 1
        if e not in self.decoded:
            def parts(suffix):
                return [self.raw(f"{prefix}.experts.{e}.w{i}.weight"+suffix)[0] for i in (1,2)]
            packed = np.concatenate([r.reshape(-1,16) for r in parts("")])
            scales = np.concatenate([r.ravel() for r in parts("_scale")])
            blob = next(b for name,b in codec.encode(packed,scales,67,e) if name=="adaptive-all")
            expected = self.records[str(e)]
            if len(blob)!=expected["bytes"] or hashlib.sha256(blob).hexdigest()!=expected["sha256"]:
                raise ValueError("unexpected payload")
            self.decoded[e] = codec.decode(blob,67,e)
        return self.decoded[e]


class MomentHybrid(Hybrid):
    def __init__(self, release, plan, digest, policy="moments"):
        from m5_stream_suffix import prepare
        super().__init__(release, plan)
        self.plan = plan
        self.policy = policy
        self.manifest = json.loads(Path(f"bench/m5_stream_{policy}_calibration.json").read_bytes())
        if hashlib.sha256(json.dumps(self.manifest,sort_keys=True).encode()).hexdigest()!=digest:
            raise ValueError("moment manifest drift")
        if set(map(int,self.manifest["records"])) != self.active:
            raise ValueError("expert set drift")
        self.control = ref.Model(ref.Store(release),json.loads((release/"params.json").read_bytes()))
        folder = LAB/"calibration"
        ids = np.asarray(list(map(int,(folder/"ids.txt").read_text().split(","))),dtype="<i8")
        if hashlib.sha256(ids.tobytes()).hexdigest()!=plan["calibration_ids_sha256"]:
            raise ValueError("calibration drift")
        step, = prepare(self.control,folder,ids)
        self.inputs = step[2]

    def expert(self, prefix, e):
        from m5_stream_suffix import candidates
        if prefix != PRE or e not in self.active:
            return ref.Store.expert(self,prefix,e)
        self.visits += 1
        if e not in self.decoded:
            options = candidates(self.control,e,self.inputs,{},self.plan,self.manifest)
            self.decoded[e] = next(weights for key,weights in options if key==self.policy)
        return self.decoded[e]


@torch.inference_mode()
def run(policy="sensitivity"):
    torch.set_num_threads(2)
    guard(True)
    release = Path.home()/".cache/inferensmotor/mistral5-nano-release"
    plan = json.loads(Path("bench/m5_stream_reserve_plan.json").read_bytes())
    summary = json.loads(Path("bench/m5_stream_answer_sv.json").read_bytes())
    previous = json.loads((LAB/"answer_sv-replay.json").read_bytes())
    prompt = list(map(int,(LAB/"answer_sv/ids.txt").read_text().split(",")))
    if hashlib.sha256(np.asarray(prompt,dtype="<i8").tobytes()).hexdigest()!=summary["input_sha256"]:
        raise ValueError("input drift")
    if hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()!=summary["plan_sha256"]:
        raise ValueError("plan drift")
    if policy!="sensitivity":
        previous = json.loads((LAB/f"answer_sv-{policy}.json").read_bytes())
        audit = json.loads(Path(f"bench/m5_stream_{policy}_answer_sv.json").read_bytes())
        if audit["input_sha256"] != summary["input_sha256"]:
            raise ValueError("answer drift")
        pos = audit["first_difference"]
        if (previous["forced_top1"]["original"] != json.loads((LAB/"answer_sv-replay.json").read_bytes())["forced_top1"]["original"]
                or previous["restoration"]["manifest_sha256"]!=audit["manifest_sha256"]):
            raise ValueError("reference or manifest changed")
        store = MomentHybrid(release,plan,audit["manifest_sha256"],policy)
    else:
        pos = summary["policies"]["sensitivity"]["first_difference"]
        store = Hybrid(release,plan)
    forced = previous["forced_top1"]
    if pos is None or forced["original"][:pos]!=forced[policy][:pos] or forced["original"][pos]==forced[policy][pos]:
        raise ValueError("no prior divergence")
    model = ref.Model(store,json.loads((release/"params.json").read_bytes()),keep_weights=True)
    tokens = []
    for i in range(192):
        guard()
        logits = model.forward(prompt if i==0 else tokens[-1:])
        token = int(logits[-1].argmax())
        if i <= pos and token != forced[policy][i]:
            raise ValueError(f"replay mismatch at step {i}")
        tokens.append(token)
        if i==pos or (i+1)%10==0:
            print("steps",i+1,"active experts",len(store.decoded),flush=True)
        if token==2:
            break
    if len(tokens)<=pos or not store.visits:
        raise ValueError("missing intervention")
    result = dict(steps=len(tokens),eos=tokens[-1]==2,first_difference=pos,
                  active_experts=len(store.decoded),input_sha256=summary["input_sha256"],
                  plan_sha256=summary["plan_sha256"],visible_tokens_equal=None)
    if policy!="sensitivity":
        result["manifest_sha256"] = audit["manifest_sha256"]
    if result["eos"]:
        from check_m5_answer import visible
        result["visible_tokens_equal"] = visible(tokens)==visible(forced["original"])
    return result


if __name__ == "__main__":
    import sys
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"bench"))
    import argparse
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--moments",dest="policy",action="store_const",const="moments")
    group.add_argument("--sweep",dest="policy",action="store_const",const="sweep")
    parser.set_defaults(policy="sensitivity")
    args = parser.parse_args()
    name = args.policy+"_free" if args.policy!="sensitivity" else "free"
    result = run(args.policy)
    print(result)
    with Path(f"bench/m5_stream_{name}_sv.json").open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
