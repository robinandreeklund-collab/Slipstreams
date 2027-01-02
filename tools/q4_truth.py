"""Ground truth for Qwen4-35B-A3B from the reference implementation (transformers, models/qwen4_moe), text only.

Runs the reference model class unmodified, in float32, without loading the 114 GB checkpoint into memory:
the dense weights are converted to float32 (about 18 GB), the 256 experts per layer stay memory-mapped and are
converted when one is indexed, and the n-gram table stays memory-mapped and is read by row. The vision tower is
left unloaded. Needs a transformers version that has qwen4_moe, and accelerate.

    python tools/q4_truth.py <model dir> --tokens 1,2,3 [--new 8] [--dump truth.json] [--against ref.json]

The dump has the same layout as tools/q4_ref.py writes; --against compares the two.
"""
import argparse
import json
import os
import struct
import sys
import warnings

import numpy as np
import torch
from torch import nn

torch.set_grad_enabled(False)
warnings.filterwarnings("ignore", message=".*non-writable.*")
NP_TYPES = {"BF16": (np.int16, torch.bfloat16), "F32": (np.float32, torch.float32), "F16": (np.float16, torch.float16), "I64": (np.int64, torch.int64)}


class Checkpoint:
    def __init__(self, d):
        self.where = {n: os.path.join(d, f) for n, f in json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"].items()}
        self.maps, self.heads = {}, {}

    def raw(self, name):
        f = self.where[name]
        if f not in self.heads:
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                self.heads[f] = (json.loads(fh.read(n)), 8 + n)
            self.maps[f] = np.memmap(f, dtype=np.uint8, mode="r")
        head, base = self.heads[f]
        info = head[name]
        npt, tt = NP_TYPES[info["dtype"]]
        a, b = info["data_offsets"]
        t = torch.from_numpy(self.maps[f][base + a : base + b].view(npt))
        return (t.view(tt) if tt is not t.dtype else t).reshape(info["shape"])


class LazyFloat:
    """Stands in for a stacked expert parameter: indexing gives that expert in float32."""

    def __init__(self, t):
        self.t = t
        self.dtype, self.device, self.shape = torch.float32, t.device, t.shape

    def __getitem__(self, i):
        return self.t[i].float()


class ShardRows(nn.Module):
    """Stands in for the n-gram nn.Embedding: rows read from the checkpoint's shards, in float32."""

    def __init__(self, shards, axis):
        super().__init__()
        self.shards, self.axis = shards, axis
        self.weight = torch.zeros(1)                                   # the caller only asks for its device
        self.starts = np.cumsum([0] + [s.shape[0] for s in shards]) if axis == 0 else None

    def forward(self, ids):
        flat = ids.reshape(-1).tolist()
        if self.axis == 1:
            rows = [torch.cat([s[r] for s in self.shards]).float() for r in flat]
        else:
            rows = []
            for r in flat:
                j = int(np.searchsorted(self.starts, r, side="right")) - 1
                rows.append(self.shards[j][r - int(self.starts[j])].float())
        return torch.stack(rows).reshape(*ids.shape, -1)


def build(d):
    from accelerate import init_empty_weights
    from transformers import AutoConfig
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    cfg = AutoConfig.from_pretrained(d)
    with init_empty_weights():
        model = M.Qwen4MoeForConditionalGeneration(cfg)
    ck = Checkpoint(d)
    dense, shards = {}, {}
    for name in ck.where:
        if name.startswith("mtp.") or ".visual." in name or name.startswith("model.visual"):
            continue
        if ".ngram_embedding.shard_" in name:
            pre, n = name.split(".ngram_embedding.shard_")
            shards.setdefault(pre, {})[int(n.split(".")[0])] = ck.raw(name)
        elif name.endswith("experts.gate_up_proj") or name.endswith("experts.down_proj"):
            mod = model.get_submodule(name.rsplit(".", 1)[0])
            leaf = name.rsplit(".", 1)[1]
            del mod._parameters[leaf]
            object.__setattr__(mod, leaf, LazyFloat(ck.raw(name)))
        else:
            t = ck.raw(name)
            dense[name] = t.float() if t.is_floating_point() else t.clone()
    for pre, parts in shards.items():
        parts = [parts[i] for i in range(len(parts))]
        emb = model.get_submodule(pre)
        want = emb.ngram_embedding.weight.shape                        # [rows][dims per head]
        axis = 0 if parts[0].shape[1] == want[1] else 1
        total = sum(p.shape[axis] for p in parts)
        assert total == want[axis], (total, tuple(want), tuple(parts[0].shape))
        print(f"n-gram table: {len(parts)} shards along axis {axis}, {tuple(want)}", flush=True)
        emb.ngram_embedding = ShardRows(parts, axis)
    res = model.load_state_dict(dense, strict=False, assign=True)
    left = [k for k in res.missing_keys if "visual" not in k and "ngram_embedding" not in k and "experts." not in k]
    print("missing (text):", left, "| unexpected:", res.unexpected_keys[:8], flush=True)
    assert not left
    # The plain per-expert loop of the model file, not the batched variants that want the stacked tensor whole.
    for m in model.modules():
        if type(m).__name__.endswith("Experts"):
            m.config._experts_implementation = "eager"
    return model.eval(), cfg


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--tokens", required=True)
    ap.add_argument("--new", type=int, default=8)
    ap.add_argument("--dump")
    ap.add_argument("--against")
    a = ap.parse_args()
    toks = [int(t) for t in a.tokens.split(",")]
    model, cfg = build(a.dir)
    out, steps = [], []
    seq = list(toks)
    for n in range(a.new):
        r = model(input_ids=torch.tensor([seq]), use_cache=False, output_hidden_states=True)
        logits = r.logits[0].float()
        first = 0 if n == 0 else len(seq) - 1                          # earlier positions do not change
        for p in range(first, len(seq)):
            top = logits[p].topk(5)
            # The recorded states are the input of the first layer and the output of every layer, the last output
            # replaced by the final mix of the streams: the wide ones after the first are layers 0 to L - 2.
            wide = [h for h in r.hidden_states if h.shape[-1] == cfg.text_config.hidden_size * cfg.text_config.hc_count][1:]
            layers = [{"layer": i, "norm": float(h[0, p].float().norm()), "head": [float(v) for v in h[0, p, :4]]} for i, h in enumerate(wide)]
            steps.append({"pos": p, "token": seq[p], "top": [(int(i), float(v)) for v, i in zip(top.values, top.indices)], "layers": layers})
            print(f"pos {p} token {seq[p]}: top {[(int(i), round(float(v), 3)) for v, i in zip(top.values, top.indices)]}", flush=True)
        out.append(int(logits[-1].argmax()))
        seq.append(out[-1])
    print("generated:", out)
    if a.dump:
        json.dump({"prompt": toks, "generated": out, "steps": steps}, open(a.dump, "w"))
    if a.against:
        ref = json.load(open(a.against))
        print("tokens equal:", ref["generated"][: len(out)] == out[: len(ref["generated"])], ref["generated"], out)
        worst = 0.0
        for s, t in zip(ref["steps"], steps):
            assert s["pos"] == t["pos"] and s["token"] == t["token"], (s["pos"], t["pos"], s["token"], t["token"])
            dl = max(abs(a_[1] - dict(map(tuple, t["top"])).get(a_[0], float("nan"))) for a_ in s["top"][:1])
            rel = [abs(x["norm"] - y["norm"]) / y["norm"] for x, y in zip(s["layers"], t["layers"])]
            hd = max(abs(u - v) for x, y in zip(s["layers"], t["layers"]) for u, v in zip(x["head"], y["head"]))
            first_bad = next((i for i, v in enumerate(rel) if v > 1e-3), None)
            worst = max(worst, max(rel))
            print(f"pos {s['pos']}: top-1 logit diff {dl:.2e}, worst layer norm diff {max(rel):.2e}, worst value diff {hd:.2e}, first layer over 1e-3: {first_bad}")
        print(f"worst relative norm difference: {worst:.2e} over {len(steps)} positions, {len(steps[0]['layers'])} layers compared")


if __name__ == "__main__":
    sys.exit(main())
