"""Read every block of one mixed pilot record through the independent scalar view."""
import hashlib
import json
from pathlib import Path
import sys
import zlib

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"tools"))
import m5_ref as ref
import m5_stream_pilot as codec
from m5_stream_answer import guard, LAB
from m5_stream_moments import encode,moments
from m5_stream_rank import MixedView
from m5_stream_suffix import PRE,prepare
from m5_stream_sweep_restore import restore,RESTORE


@torch.inference_mode()
def run():
    guard(True)
    torch.set_num_threads(2)
    root = Path.home()/".cache/inferensmotor/mistral5-nano-release"
    model = ref.Model(ref.Store(root),json.loads((root/"params.json").read_bytes()))
    plan = json.loads(Path("bench/m5_stream_reserve_plan.json").read_bytes())
    e = next(k for k in plan["selected"] if k not in plan["policies"]["sensitivity"]["keep"])
    folder = LAB/"calibration"
    tokens = np.array(list(map(int,(folder/"ids.txt").read_text().split(","))),dtype="<i8")
    if hashlib.sha256(tokens.tobytes()).hexdigest()!=plan["calibration_ids_sha256"]:
        raise ValueError("wrong calibration")
    step, = prepare(model,folder,tokens)
    x = step[2]
    def parts(suffix):
        return [model.s.raw(f"{PRE}.experts.{e}.w{i}.weight"+suffix)[0] for i in (1,2)]
    packed = np.concatenate([a.reshape(-1,16) for a in parts("")])
    scales = np.concatenate([a.ravel() for a in parts("_scale")])
    original = model.s.expert(PRE,e)
    pre = x@original[0].T
    hidden = ref.mxfp8_dynamic(model.relu2(pre))
    base,_ = encode(packed,scales,e,x,hidden,sweep=True)
    frozen = json.loads(Path("bench/m5_stream_sweep_calibration.json").read_bytes())
    if hashlib.sha256(base).hexdigest()!=frozen["records"][str(e)]["sweep"]["sha256"]:
        raise ValueError("sweep drift")
    gain = codec.output_gain(pre,original[1],model.clamp)
    blob,_ = restore(base,packed,original,[moments(a.numpy()) for a in (x,hidden)],gain,e)
    size = codec.HEADER.unpack_from(blob)[4]
    body = memoryview(blob)[codec.HEADER.size:]
    view = MixedView(body[size:],zlib.decompress(body[:size]),RESTORE)
    dense = np.concatenate([a.numpy().reshape(-1,32) for a in codec.decode(blob,67,e)])
    order = np.random.default_rng(451).permutation(len(dense))
    for start in range(0,len(order),4096):
        guard()
        ix = order[start:start+4096]
        actual = np.stack([view.block(int(i)) for i in ix])
        if not np.array_equal(actual.view(np.uint32),dense[ix].view(np.uint32)):
            raise ValueError("mixed read mismatch")
    return dict(expert=e,blocks=len(order),values=dense.size,wide=RESTORE,
                mismatches=0,sha256=hashlib.sha256(blob).hexdigest())


if __name__=="__main__":
    result = run()
    print(result)
    with Path("bench/m5_stream_mixed_view.json").open("x") as f:
        json.dump(result,f,indent=2)
        f.write("\n")
