"""Replay full vocabulary after sublayer 65, with and without route replacement."""
import json
import math
from pathlib import Path

import numpy as np
import torch

import m5_ref as ref
import m5_stream_pilot as codec
import m5_stream_next_router as router
from m5_stream_suffix import PRE, head, metrics, read


def routed(model,x,scores,ids):
    weights = scores.gather(1,ids)
    weights = weights/weights.sum(-1,keepdim=True)*model.p["moe"]["routed_scale"]
    z = ref.mxfp8_dynamic(model.lin(x,PRE+".routed_expert_down_proj"))
    out = torch.zeros_like(z)
    for expert in ids.unique(sorted=True).tolist():
        rows,slot = torch.where(ids==expert)
        w = ref.Store.expert(model.s,PRE,expert)
        out[rows] += codec.forward(model,z[rows],w)*weights[rows,slot,None]
    norm = model.rms_norm(model.R(out),model.vec(PRE+".routed_expert_norm.weight"),model.eps)
    return model.lin(norm,PRE+".routed_expert_up_proj")


def tail(model,streams,route,original_ids):
    x,ids,_,scores = route
    for block in model.blocks[-3:]:
        m = block["m"]
        att = f"layers.{m}.attention_connection"
        hidden = model.read_norm(streams,att+".reader.read_logit",f"layers.{m}.attention_norm.weight")
        streams = model.write(streams,model.gdp(block,{},hidden),att)
        conn = model.name(block,"ffn_connection.reader.read_logit")[:-len(".reader.read_logit")]
        y = model.read_norm(streams,conn+".reader.read_logit",model.name(block,"ffn_norm")+".weight")
        if block["f"]==67:
            dynamic,shared = model.moe(block,y,x)
            if not torch.equal(dynamic,routed(model,x,scores,ids)):
                raise ValueError("dynamic routing control")
            update = (dynamic if original_ids is None else routed(model,x,scores,original_ids))+shared
        else:
            update = model.dense_ffn(block,y)
        streams = model.write(streams,update,conn)
    return model.read_norm(streams,"wide_residual_readout.read_logit","norm.weight")


@torch.inference_mode()
def run():
    base = Path.home()/".cache/inferensmotor"
    lines = (base/"mistral5-nano-packed/fixed-prompts.txt").read_text().splitlines()
    labels, switches, logits = [],[],[]
    def collect(model,d,outputs,original,candidate):
        tokens = np.array(list(map(int,lines[int(d.name[1:])-1].split(","))))
        if not torch.equal(read(d,"emb"),model.s.f32("tok_embeddings.weight",rows=tokens)):
            raise ValueError("prompt drift")
        labels.extend([*tokens[1:],-1])
        changed = (original[1].sort(1).values!=candidate[1].sort(1).values).any(1)
        switches.append(changed)
        a = tail(model,outputs["original"],original,None)
        b = tail(model,outputs["adaptive-all"],candidate,None)
        c = tail(model,outputs["adaptive-all"],candidate,original[1]) if changed.any() else b
        if changed.any() and not torch.equal(b[:int(changed.nonzero()[0,0])],c[:int(changed.nonzero()[0,0])]):
            raise ValueError("pre-switch causal drift")
        logits.append(head(model,torch.cat([a,b,c,read(d,"final_normed")])).chunk(4))
    report = router.run(collect)
    if report != json.loads(Path("bench/m5_stream_next_router.json").read_bytes()):
        raise ValueError("router report drift")
    a,b,c,saved = [torch.cat(parts) for parts in zip(*logits)]
    targets = torch.tensor(labels)
    switch = torch.cat(switches)
    result = {}
    for name,lhs,rhs in (("dynamic",a,b),("fixed_membership",a,c),("replacement_effect",c,b),
                         ("archive_control",a,saved)):
        row = dict(all=metrics(lhs,rhs,None,targets>=-1),prompt=metrics(lhs,rhs,targets,targets>=0),
                   switched=metrics(lhs,rhs,None,switch))
        row["ppl_pct"] = 100*math.expm1(row["prompt"]["nll_b"]-row["prompt"]["nll_a"])
        result[name] = row
        print(name,row["ppl_pct"],row["all"],flush=True)
    return result


if __name__=="__main__":
    report = run()
    with Path("bench/m5_stream_router_tail.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
