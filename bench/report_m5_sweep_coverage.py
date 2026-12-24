"""Coverage census for frozen sweep replays. Counts describe exposure only."""
import hashlib
import json
from pathlib import Path

import numpy as np
from check_m5_protection import check_routes

HERE = Path(__file__).resolve().parent
LAB = HERE.parent/".stream-lab"


def load(name):
    return json.loads((HERE/f"m5_stream_{name}.json").read_bytes())


def census():
    plan = load("reserve_plan")
    digest = hashlib.sha256(json.dumps(plan,sort_keys=True).encode()).hexdigest()
    active = sorted(set(plan["selected"])-set(plan["policies"]["sensitivity"]["keep"]))
    seen = set()
    prompts = set()
    totals = {}

    def add(panel,paths,control):
        if control["plan_sha256"]!=digest:
            raise ValueError("plan changed")
        ids = np.concatenate([np.load(p/"sub67_moe_topk_ids.npy") for p in paths])
        check_routes(ids,control["positions"])
        if int(np.isin(ids,active).sum())!=control["sensitivity_compressed_calls"]:
            raise ValueError("route count changed")
        # A held-out prefill can also occur in the translated panel.
        if panel!="archive":
            token_ids = np.asarray(list(map(int,(paths[0]/"ids.txt").read_text().split(","))),dtype="<i8")
            identity = hashlib.sha256(token_ids.tobytes()).hexdigest()
            if identity!=control.get("input_sha256",identity):
                raise ValueError("prefill drift")
            if identity in prompts and paths[0] not in seen:
                raise ValueError("duplicated prompt in distinct fixtures")
            prompts.add(identity)
        bucket = totals.setdefault(panel,np.zeros(512,dtype=np.int64))
        for path in paths:
            if path not in seen:
                seen.add(path)
                routes = np.load(path/"sub67_moe_topk_ids.npy")
                bucket += np.bincount(routes.ravel(),minlength=512)

    for panel in ("fare","dispatch","transfer","development"):
        keys = ("sv ferry code tools queue_chat queue_plain routes".split()
                if panel=="development" else load(panel+"_ids"))
        for key in keys:
            control = load("sweep_"+key)["control"]
            add(panel,[LAB/control["fixture"]],control)
    for key in ("sv","code","tool"):
        folder = LAB/("answer_"+key)
        replay = json.loads((LAB/f"answer_{key}-sweep.json").read_bytes())
        # Reuse the prefill from the 12-step prefix. Count continuation rows only once.
        old = LAB/("hold_"+key)
        if not np.array_equal(np.load(folder/"sub67_moe_topk_ids.npy"),np.load(old/"sub67_moe_topk_ids.npy")):
            raise ValueError("prefill routing drift")
        if (folder/"ids.txt").read_bytes()!=(old/"ids.txt").read_bytes():
            raise ValueError("answer prompt changed")
        steps = load("sweep_answer_"+key)["reference_steps"]
        add("answer_replay",[old]+[folder/f"gen{i:03d}" for i in range(steps)],replay["control"])
    archive = Path.home()/".cache/inferensmotor/mistral5-ref-out"
    paths = []
    for i in range(1,5):
        d = archive/f"f{i}"
        paths.extend([d,*sorted(d.glob("gen[0-9][0-9][0-9]"))])
    add("archive",paths,load("sweep_archive")["control"])

    def stats(counts):
        return dict(positions=int(counts.sum()//10),calls=int(counts[active].sum()),
                    missed=[k for k in active if not counts[k]],
                    by_expert={str(k):int(counts[k]) for k in active})

    fresh = sum(v for k,v in totals.items() if k!="archive")
    return dict(plan_sha256=digest,unique_fresh_prompts=len(prompts),
                panels={k:stats(v) for k,v in totals.items()},fresh=stats(fresh),
                including_archive=stats(fresh+totals["archive"]))


if __name__=="__main__":
    result = census()
    for key,row in {**result["panels"],"fresh":result["fresh"],"including_archive":result["including_archive"]}.items():
        print(key,row["positions"],row["calls"],row["missed"])
    with (HERE/"m5_stream_sweep_coverage.json").open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
