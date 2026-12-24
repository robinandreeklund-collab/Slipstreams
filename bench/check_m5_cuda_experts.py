"""Separate codec error from CUDA arithmetic on frozen real routed inputs."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch

import check_m5_cuda_unpack as unpack
import m5_ref as ref
import m5_stream_pilot as codec
import m5_stream_suffix as replay


def contrast(a,b):
    if not torch.isfinite(a).all() or not torch.isfinite(b).all():
        raise ValueError("nonfinite outputs")
    diff = a.double()-b.double()
    return dict(sse=float(diff.square().sum()),energy=float(a.double().square().sum()),
                max_abs=float(diff.abs().max()),changed=int((a!=b).sum()))


@torch.inference_mode()
def run(owner, moments=False, sweep=False):
    unpack.guard(owner,True)
    torch.set_num_threads(2)
    torch.cuda.set_per_process_memory_fraction(.03,0)
    torch.backends.cuda.matmul.allow_tf32 = False
    root = Path.home()/".cache/inferensmotor/mistral5-nano-release"
    model = ref.Model(ref.Store(root),json.loads((root/"params.json").read_bytes()))
    data = {}
    stats = {}
    lab = Path(".stream-lab")
    for suite in ("fare","dispatch"):
        ids = json.loads(Path(f"bench/m5_stream_{suite}_ids.json").read_bytes())
        for key,digest in ids.items():
            d = lab/("hold_sv" if key=="fare_sv" else key)
            tokens = np.array(list(map(int,(d/"ids.txt").read_text().split(","))),dtype="<i8")
            if hashlib.sha256(tokens.tobytes()).hexdigest()!=digest:
                raise ValueError("input drift")
            step, = replay.prepare(model,d,tokens,prompt_only=True)
            data[key] = step
            stats[key] = dict(calls=0,comparisons={})

    def observe(e,store,cpu,out):
        original = store.expert(replay.PRE,e)
        cuda_decoded = tuple(torch.from_numpy(a.reshape(shape)).cuda()
                             for a,shape in zip(np.split(out,2),codec.SHAPES,strict=True))
        gpu_cpu = tuple(w.cuda() for w in cpu)
        gpu_original = tuple(w.cuda() for w in original)
        for key,(_,routes,z,_) in data.items():
            ix = torch.where(routes==e)[0]
            if not len(ix):
                continue
            x = z[ix]
            gx = x.cuda()
            a = codec.forward(model,x,original)
            b = codec.forward(model,x,cpu)
            c = codec.forward(model,gx,gpu_original).cpu()
            d = codec.forward(model,gx,gpu_cpu).cpu()
            f = codec.forward(model,gx,cuda_decoded).cpu()
            if not torch.equal(d.view(torch.int32),f.view(torch.int32)):
                raise ValueError("decoder changed GPU expert output")
            stats[key]["calls"] += len(ix)
            for name,lhs,rhs in (("original_cpu_gpu",a,c),("compressed_cpu_gpu",b,f),
                                 ("cpu_codec",a,b),("gpu_codec",c,f)):
                row = contrast(lhs,rhs)
                total = stats[key]["comparisons"].setdefault(name,dict(sse=0.,energy=0.,max_abs=0.,changed=0))
                for k,v in row.items():
                    total[k] = max(total[k],v) if k=="max_abs" else total[k]+v

    encoder = None
    if moments or sweep:
        mode = "sweep" if sweep else "moments"
        from m5_stream_moments import encode
        manifest = json.loads(Path(f"bench/m5_stream_{mode}_calibration.json").read_bytes())
        plan = json.loads(Path("bench/m5_stream_reserve_plan.json").read_bytes())
        d = lab/"calibration"
        tokens = np.array(list(map(int,(d/"ids.txt").read_text().split(","))),dtype="<i8")
        if hashlib.sha256(tokens.tobytes()).hexdigest()!=plan["calibration_ids_sha256"]:
            raise ValueError("calibration identity")
        step, = replay.prepare(model,d,tokens)
        x = step[2]

        def encoder(e,packed,scales):
            w1,_ = model.s.expert(replay.PRE,e)
            hidden = ref.mxfp8_dynamic(model.relu2(x@w1.T))
            blob,changed = encode(packed,scales,e,x,hidden,sweep=sweep)
            expected = manifest["records"][str(e)][mode]
            if changed!=expected["changed"]:
                raise ValueError("selector count")
            return blob,expected

    report = unpack.run(owner,observe,encoder)
    for key,row in stats.items():
        old = json.loads(Path(f"bench/m5_stream_reserve_{key}.json").read_bytes())
        if row["calls"]!=old["control"]["sensitivity_compressed_calls"] or not row["calls"]:
            raise ValueError("expert coverage")
    return dict(device=torch.cuda.get_device_name(),peak_torch_bytes=torch.cuda.max_memory_allocated(),
                decoder=report,cases=stats,decoder_output_bit_mismatches=0)


if __name__=="__main__":
    report = run(sys.argv[1])
    print("verified calls",sum(r["calls"] for r in report["cases"].values()))
    with Path("bench/m5_stream_cuda_experts.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
