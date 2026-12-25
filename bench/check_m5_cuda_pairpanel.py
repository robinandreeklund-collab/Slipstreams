"""CUDA 2x2 replay: intervene at 65, 67, both or neither. No change to routing."""
import hashlib
import json
from pathlib import Path
import sys

import torch

import check_m5_cuda_panel as gpu
import m5_cuda_prefix as prefix
from check_m5_cuda_layerpanel import LayerStore
from report_m5_cuda_panel import KEYS


def digest(obj):
    return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()


def candidate(layer):
    early = layer==65
    pack = gpu.load("cuda_pack65" if early else "cuda_momentpack")
    plan = gpu.load("cuda_protect65" if early else "cuda_layerprotect")
    records = {k:v for k,v in pack["experts"].items() if int(k) not in plan["keep"]}
    budget = 132*gpu.codec.ROW2+64+sum(v["bytes"] for v in records.values())
    if (pack["layer"]!=layer or plan["layer"]!=layer or not plan["passed"]
            or set(map(int,pack["experts"]))!=set(range(512)) or len(records)!=380
            or pack["calibration_sha256"]!=plan["calibration_sha256"]
            or budget!=plan["bytes"] or budget>.85*pack["row2_bytes"]
            or (early and digest(records)!=plan["records_sha256"])):
        raise ValueError("invalid calibration, identity or budget")
    store = LayerStore({"records":records})
    store.folder = f"layer{layer}-moment-v1"
    store.mixed_prefix = f"layers.{layer-1}"
    return store


class Pair(gpu.Model):
    stop_at = 65

    def dump(self,name,x):
        if name in ("sub64_gdp_streams","sub64_attn_streams"):
            self.before = x
        if name=="sub65_moe_topk_ids":
            self.r65 = x
        super().dump(name,x)

    def advance65(self,early,late,hybrid):
        self.s = early
        early.hybrid = hybrid
        early.used.clear()
        block,y,shortcut = self.at65
        routed,shared = gpu.ref.Model.moe(self,block,y,shortcut)
        conn = self.name(block,"ffn_connection.reader.read_logit").removesuffix(".reader.read_logit")
        streams = self.write(self.before,routed+shared,conn)
        self.wcache.clear()
        self.s = late
        blk, = [b for b in self.blocks if b["m"]==66]
        if blk["mixer"]!="gdp" or blk["f"]!=67:
            raise ValueError("block layout")
        x = self.read_norm(streams,"layers.66.attention_connection.reader.read_logit",
                           "layers.66.attention_norm.weight")
        shortcut = self.read_norm(streams,self.name(blk,"shortcut_moe_reader.read_logit"),
                                  self.name(blk,"shortcut_moe_pre_norm")+".weight")
        self.streams = self.write(streams,self.gdp(blk,{},x),"layers.66.attention_connection")
        y = self.read_norm(self.streams,self.name(blk,"ffn_connection.reader.read_logit"),
                           self.name(blk,"ffn_norm")+".weight")
        self.inputs = blk,y,shortcut
        return self.r65


def exposure(store,route):
    ids = torch.tensor(list(map(int,store.records)))
    mask = torch.isin(route,ids)
    if not mask.any() or set(route[mask].tolist())!=store.used:
        raise ValueError("missing or unpaired intervention")
    return int(mask.sum())


def run(key,early,late,control='momentpanel'):
    gpu.check()
    old = gpu.load("cuda_"+control+"_"+key)
    gpu.store = early
    ids,sha = gpu.fixture(key)
    if sha!=old["input_sha256"] or digest(late.records)!=old["manifest_sha256"]:
        raise ValueError("fixture or late manifest mismatch")
    early.hybrid = False
    model = Pair(early,json.loads((gpu.ROOT/"params.json").read_bytes()))
    model.check = gpu.check
    hit = prefix.read(model,key,sha,65,len(ids))
    if not hit:
        try:
            model.forward(ids)
        except gpu.PrefixReady:
            model.state.clear()
        else:
            raise ValueError("missing split")
    model.at65 = model.inputs
    r = model.advance65(early,late,False)
    original67 = model.streams,model.inputs
    a,u = model.branch(False)
    late.used.clear()
    c,v = model.branch(True)
    count_c = exposure(late,v)
    s = model.advance65(early,late,True)
    count_b = exposure(early,s)
    b,w = model.branch(False)
    late.used.clear()
    d,t = model.branch(True)
    count_d = exposure(late,t)
    if (not torch.equal(r,s) or not torch.equal(u,v) or not torch.equal(w,t)
            or torch.bincount(u.flatten(),minlength=512).tolist()!=old["route_counts"]
            or not all(x.is_cuda for x in (a,b,c,d))):
        raise ValueError("unpaired CUDA routing")
    shared = (u[:,:,None]==w[:,None,:]).any(2).sum(1)
    results = {}
    token_kl = torch.empty(len(ids),dtype=torch.float64)
    for name,x in (("only67",c),("only65",b),("both",d)):
        gpu.check()
        stats = gpu.score(late,torch.stack((a,x)),ids,token_kl)
        if stats["reference_nll"]!=old["reference_nll"] or (name=="only67" and
                any(old[k]!=v for k,v in stats.items())):
            raise ValueError("original or 67-only control changed")
        stats["passed"] = stats["kl"]<=.01 and stats["ppl_pct"]<=.5 and stats["first_equal"]
        # Association only: a changed route may coincide with a larger upstream error.
        stats["switched_kl_sum"] = float(token_kl[shared<10].sum())
        stats["stable_kl_sum"] = float(token_kl[shared==10].sum())
        results[name] = stats
    # Publish only the original branches after both frozen CUDA controls match.
    late.hybrid = False
    if not hit:
        prefix.save(model,key,sha,model.before,model.at65)
    prefix.save(model,key,sha,*original67)
    return dict(task=key,input_sha256=sha,positions=len(ids),device=torch.cuda.get_device_name(),
                prefix_hit=hit,
                records65=digest(early.records),records67=digest(late.records),
                calls65=count_b,calls67=count_c,calls67_after65=count_d,
                switched=int((shared<10).sum()),replaced=int((10-shared).sum()),
                overlap_histogram=torch.bincount(shared,minlength=11).tolist(),results=results)


if __name__=="__main__":
    gpu.owner = sys.argv[1]
    gpu.guard(gpu.owner,True)
    torch.cuda.set_per_process_memory_fraction(.30)
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    with torch.inference_mode(),torch.device("cuda"):
        early,late = candidate(65),candidate(67)
        for key in sys.argv[2:]:
            if key not in KEYS:
                raise ValueError("non-development fixture")
            path = Path(f"bench/m5_stream_cuda_pairpanel_{key}.json")
            if path.exists():
                continue
            result = run(key,early,late)
            print(key,result["switched"],result["results"]["both"],flush=True)
            with path.open("x") as f:
                json.dump(result,f,indent=2,allow_nan=False)
                f.write("\n")
