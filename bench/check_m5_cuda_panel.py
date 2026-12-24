"""Paired CUDA prefill. Share the unchanged prefix and replay both tails on-device."""
import ctypes
import hashlib
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import torch

from check_m5_cuda_mixed import device_input, codec, guard
from check_m5_mixed import audit, load
from m5_stream_records import read
import m5_ref as ref
import m5_stream_suffix as replay

LAB = Path(".stream-lab")
ROOT = Path.home()/".cache/inferensmotor/mistral5-nano-release"


def upload(a):
    return torch.from_numpy(np.array(a, copy=True)).to("cuda")


class Store(ref.Store):
    mixed_prefix = replay.PRE

    def __init__(self, manifest):
        super().__init__(ROOT)
        self.records = manifest["records"]
        self.grid = upload(ref.E2M1)
        self.hybrid = False
        self.used = set()
        self.dll = ctypes.CDLL(str((LAB/"m5_stream_unpack_mixed.dll").resolve()))
        self.decode = self.dll.decode_mixed
        self.decode.argtypes = [ctypes.c_void_p,ctypes.c_int]*2
        self.decode.restype = ctypes.c_int

    def f32(self, name, rows=None):
        a,kind = self.raw(name)
        x = upload(a if rows is None else a[rows])
        if kind=="BF16":
            return x.view(torch.bfloat16).float()
        return x if kind=="U8" else x.float()

    def linear(self, prefix):
        w = self.f32(prefix+".weight")
        if self.quantized(prefix):
            return ref.fp8_block_decode(w,upload(self.raw(prefix+".qscale_weight")[0]))
        return w

    def record(self,e):
        return read(self.records[str(e)]['mixed'])

    def expert(self, prefix, e):
        if self.hybrid and prefix==self.mixed_prefix and str(e) in self.records:
            data = device_input(self.record(e))
            out = np.empty(codec.N,np.float32)
            if self.decode(data,len(data),out.ctypes.data,out.size):
                raise RuntimeError("CUDA mixed decode")
            self.used.add(e)
            return [x.view(shape) for x,shape in zip(upload(out).chunk(2),codec.SHAPES,strict=True)]
        result = []
        for k in ("w1","w2"):
            name = f"{prefix}.experts.{e}.{k}.weight"
            p = upload(self.raw(name)[0])
            scale = upload(self.raw(name+"_scale")[0]).int()-127
            codes = torch.stack((p&15,p>>4),dim=-1).reshape(len(p),-1,32)
            vals = self.grid[codes.int()]
            factor = torch.ldexp(torch.ones_like(scale,dtype=torch.float32),scale)
            result.append((vals*factor.unsqueeze(-1)).flatten(1))
        return result


class PrefixReady(Exception):
    pass


class Model(ref.Model):
    stop_at = 67

    def dump(self,name,x):
        if name=="sub66_gdp_streams":
            self.streams = x
        if name=="sub67_moe_topk_ids":
            self.routes = x
        if name.endswith("_streams"):
            self.check()

    def moe(self,blk,y,shortcut):
        if blk["f"]==self.stop_at:
            self.inputs = blk,y,shortcut
            raise PrefixReady
        return super().moe(blk,y,shortcut)

    def branch(self,hybrid,tail=None):
        self.s.hybrid = hybrid
        blk,y,shortcut = self.inputs
        routed,shared = super().moe(blk,y,shortcut)
        conn = self.name(blk,"ffn_connection.reader.read_logit")[:-len(".reader.read_logit")]
        streams = self.write(self.streams,routed+shared,conn)
        self.wcache.clear()
        h = replay.dense_tail(self,streams,[{},{}] if tail is None else tail)
        self.wcache.clear()
        return h,self.routes


def score(store, states, ids, token_kl=None):
    totals = torch.zeros(3,dtype=torch.float64)
    changed = 0
    size = len(ids)
    targets = torch.tensor(ids[1:])
    full = torch.empty(2,size,262144)
    for i in range(0,262144,8192):
        w = store.f32("output.weight",slice(i,i+8192))
        full[:,:,i:i+8192] = states @ w.T
    for start in range(0,size,32):
        stop = min(start+32,size)
        logits = full[:,start:stop]
        p,q = logits.double().log_softmax(-1).unbind()
        terms = p.exp()*(p-q)
        totals[0] += terms.sum()
        if token_kl is not None:
            token_kl[start:stop] = terms.sum(1)
        del terms
        idx = targets[start:stop,None]
        for j,r in enumerate((p,q)):
            totals[1+j] -= r[:len(idx)].gather(1,idx).sum()
        changed += int((p.argmax(1)!=q.argmax(1)).sum())
        if stop==size:
            first = bool(p[-1].argmax()==q[-1].argmax())
    if not torch.isfinite(totals).all():
        raise ValueError("nonfinite metrics")
    kl,a,b = totals.tolist()
    return dict(kl=kl/size,ppl_pct=100*math.expm1((b-a)/(size-1)),first_equal=first,
                changed=changed,reference_nll=a/(size-1),mixed_nll=b/(size-1))


def fixture(key):
    panel = key.split("_")[0]
    folder = LAB/("hold_sv" if key=="fare_sv" else key)
    ids = list(map(int,(folder/"ids.txt").read_text().split(",")))
    digest = hashlib.sha256(np.asarray(ids,dtype="<i8").tobytes()).hexdigest()
    if panel in ("breadth","fare","transfer","dispatch"):
        if digest!=load(panel+"_ids")[key]:
            raise ValueError("fixture drift")
    else:
        if key not in "sv ferry code tools queue_chat queue_plain routes".split():
            raise ValueError("unexpected task")
        if not torch.equal(upload(np.load(folder/"emb.npy")),store.f32("tok_embeddings.weight",np.asarray(ids))):
            raise ValueError("embedding drift")
    return ids,digest


def check():
    if (Path("../slipstream-handoff/engine/tools/gpu.lock/owner").read_text().strip()!=owner
        or (LAB/"pause.flag").exists() or any(Path("..").glob("slip*/bench/results/codex-chat/interactive.flag"))):
        raise SystemExit(75)
    free,total = torch.cuda.mem_get_info()
    if free < 4*2**30 or total-free-torch.cuda.memory_reserved()>4096*2**20:
        raise SystemExit(75)


def run(key,cache_prefix=False):
    check()
    start = time.monotonic()
    ids,digest = fixture(key)
    store.used.clear()
    store.hybrid = False
    model = Model(store,json.loads((ROOT/"params.json").read_bytes()))
    model.check = check
    hit = False
    if cache_prefix:
        import m5_cuda_prefix as prefix
        hit = prefix.read(model,key,digest,67,len(ids))
    if not hit:
        try:
            model.forward(ids)
        except PrefixReady:
            model.state.clear()
        else:
            raise ValueError("missing branch")
    a,r = model.branch(False)
    control,rc = model.branch(False)
    if not torch.equal(a,control) or not torch.equal(r,rc):
        raise ValueError("CUDA control drift")
    b,s = model.branch(True)
    if not a.is_cuda or not b.is_cuda or not torch.equal(r,s):
        raise ValueError("unpaired CUDA branches")
    if set(r.flatten().tolist()).intersection(map(int,store.records))!=store.used:
        raise ValueError("exposure mismatch")
    stats = score(store,torch.stack((a,b)),ids)
    stats.update(task=key,input_sha256=digest,positions=len(ids),active=sorted(store.used),
                 route_counts=torch.bincount(r.flatten(),minlength=512).tolist(),
                 manifest_sha256=manifest_hash,device=torch.cuda.get_device_name(),
                 peak_allocated=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-start)
    stats["passed"] = bool(store.used and stats["kl"]<=.01 and stats["ppl_pct"]<=.5 and stats["first_equal"])
    if cache_prefix:
        old = load("cuda_panel_"+key)
        if any(stats[k]!=old[k] for k in ("input_sha256","reference_nll","device","route_counts")):
            raise ValueError("snapshot control mismatch")
        stats["prefix_hit"] = hit
        store.hybrid = False
        if not hit:
            prefix.save(model,key,digest,model.streams,model.inputs)
    return stats


if __name__=="__main__":
    owner = sys.argv[1]
    guard(owner,True)
    manifest = load("mixed_calibration")
    if not audit(manifest,load("sweep_calibration"),load("reserve_plan"))["passed"]:
        raise ValueError("calibration failed")
    manifest_hash = hashlib.sha256(json.dumps(manifest,sort_keys=True).encode()).hexdigest()
    if manifest_hash!=load("cuda_direct")["manifest_sha256"]:
        raise ValueError("direct fixture changed")
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        store = Store(manifest)
        for key in sys.argv[2:]:
            path = Path(f"bench/m5_stream_cuda_panel_{key}.json")
            if path.exists():
                continue
            print("start",key,flush=True)
            torch.cuda.reset_peak_memory_stats()
            stats = run(key)
            print({k:v for k,v in stats.items() if k!="route_counts"},flush=True)
            with path.open("x") as f:
                json.dump(stats,f,indent=2,allow_nan=False)
                f.write("\n")
