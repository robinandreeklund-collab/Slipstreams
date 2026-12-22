"""train.py <drafter> <target dir> <tool data> <chat data> <out> [...]: DFlash2 on the engine's own picks, through the selector's walk: the head gives sixteen
candidates, the walk scores them with the codebooks (frozen) and the hidden state's projection (trained). Loss: the walk's cross-entropy over the candidates,
the true one always among them, and a part of the head's own so that it gets among them. Documents whose file starts with h are held out."""
import argparse, glob, math, os, random, sys, time
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dmodel import Drafter, st_load, st_save, BLK, MASK, H
ap = argparse.ArgumentParser(); [ap.add_argument(x) for x in ("drafter", "target", "tools", "chat", "out")]
ap.add_argument("--steps", type=int, default=3000); ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--anchors", type=int, default=64); ap.add_argument("--docs", type=int, default=4); ap.add_argument("--gamma", type=float, default=4.0)
ap.add_argument("--mix", type=float, default=0.5); ap.add_argument("--full", type=float, default=0.3); ap.add_argument("--eval-every", type=int, default=500); ap.add_argument("--start", default="")
a = ap.parse_args(); torch.manual_seed(0); random.seed(0); dev = "cuda"
def load(d, pre):
    out = []
    for gd in sorted(glob.glob(os.path.join(d, pre + "*.docs"))):
        tp = np.memmap(gd[:-5] + ".taps", np.uint16, "r"); pk = np.fromfile(gd[:-5] + ".taps.pick", np.int32); off = 0
        for line in open(gd):
            p, r = line.split("|"); p, r = [int(v) for v in p.split()], [int(v) for v in r.split()]; t = p + r; out.append(dict(tok=np.array(t, np.int64), P=len(p), taps=tp, off=off, pick=pk[off:off + len(t)])); off += len(t)
        assert off * 5 * H == tp.shape[0], (gd, off, tp.shape)
    return [d for d in out if len(d["tok"]) - d["P"] > 8]
held, tools, chat = load(a.tools, "h"), load(a.tools, "g"), load(a.chat, "g"); random.Random(1).shuffle(chat); cheld, chat = chat[:48], chat[48:]
n = lambda L: f"{len(L)} documents, {sum(len(d['tok']) - d['P'] for d in L)} reply tokens"; print("tools", n(tools), "| held sectors", n(held), "| chat", n(chat), flush=True)
tw = st_load(sorted(glob.glob(os.path.join(a.target, "model-00032-*.safetensors")))[0], {"lm_head.weight", "model.language_model.embed_tokens.weight"}); head, embt = tw["lm_head.weight"], tw["model.language_model.embed_tokens.weight"]
src = st_load(a.start or a.drafter); model = Drafter(src).to(dev); S = "candidate_selector."; pred, succ = src[S + "predecessor_codebook"], src[S + "successor_codebook"]; proj = nn.Parameter(src[S + "hidden_projection.weight"].float())
wpos = torch.exp(-torch.arange(BLK - 1, device=dev).float() / a.gamma)
def run(d, n, rng, walk=False):
    L, P = len(d["tok"]), d["P"]; an = np.sort(rng.choice(np.arange(P, L - 1), min(n, L - 1 - P), replace=False)); taps = torch.from_numpy(np.array(d["taps"][d["off"] * 5 * H:(d["off"] + L) * 5 * H])).view(torch.bfloat16).to(dev).reshape(L, 5 * H)
    bt = np.full((len(an), BLK), MASK, np.int64); bt[:, 0] = d["tok"][an]; lab = np.full((len(an), BLK - 1), -100, np.int64); pv = np.zeros((len(an), BLK - 1), np.int64)
    for p in range(1, BLK):
        i = an + p - 1; ok = i < L - 1; lab[ok, p - 1] = d["tok"][i[ok] + 1]; ok = i < L; pv[ok, p - 1] = d["tok"][i[ok]]
    lab, pv, an = (torch.from_numpy(x).to(dev) for x in (lab, pv, an)); ok = lab >= 0; y = lab.clamp_min(0)
    with torch.autocast("cuda", torch.bfloat16): hid = model(taps, embt[torch.from_numpy(bt).to(dev)], an)[:, 1:]
    lg = (hid.reshape(-1, H).to(torch.bfloat16) @ head.T).float().reshape(len(an), BLK - 1, -1); u, c = lg.topk(16, -1); hp = hid.float() @ proj.T
    if walk:                                                 # as the engine walks: its own pick before each
        prev = torch.from_numpy(bt[:, 0]).to(dev); g = []
        for p in range(BLK - 1): sc = u[:, p] + (succ[c[:, p]].float() @ (pred[prev].float() * hp[:, p])[..., None])[..., 0]; prev = c[:, p].gather(1, sc.argmax(-1)[:, None])[:, 0]; g.append(prev)
        hit = (torch.stack(g, 1) == lab); return hit[ok.all(1)]
    c = torch.cat((c, y[..., None]), -1); uu = lg.gather(-1, c); sc = uu + torch.einsum("npkd,npd->npk", succ[c].float(), pred[pv].float() * hp); dup = (c[..., :16] == y[..., None]); sc = torch.cat((sc[..., :16].masked_fill(dup, -1e9), sc[..., 16:]), -1)   # the true one last, and once
    w = ok.float() * wpos; l1 = (-sc.log_softmax(-1)[..., 16] * w).sum() / w.sum(); l2 = (F.cross_entropy(lg.flatten(0, 1), y.flatten(), reduction="none").view_as(w) * w).sum() / w.sum(); return l1 + a.full * l2
@torch.no_grad()
def ev(L):
    rng = np.random.default_rng(5); h = torch.cat([run(d, 48, rng, True) for d in L]).float(); k = torch.cumprod(h, 1); return f"{1 + k.sum(1).mean():.3f} (" + " ".join(f"{v:.3f}" for v in k.mean(0)) + ")"
print("before: held tools", ev(held), "chat", ev(cheld), flush=True)
ps = list(model.parameters()) + [proj]; opt = torch.optim.AdamW(ps, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0); rng = np.random.default_rng(0); t0 = time.time(); ema = None
for st in range(1, a.steps + 1):
    lr = a.lr * min(1, st / 100) * 0.5 * (1 + math.cos(math.pi * st / a.steps)); [g.__setitem__("lr", lr) for g in opt.param_groups]; tot = 0
    for _ in range(a.docs): l = run(random.choice(tools if random.random() < a.mix else chat), a.anchors, rng) / a.docs; l.backward(); tot += l.item()
    torch.nn.utils.clip_grad_norm_(ps, 1.0); opt.step(); opt.zero_grad(set_to_none=True); ema = tot if ema is None else 0.98 * ema + 0.02 * tot
    if st % a.eval_every == 0 or st == a.steps:
        print(f"step {st} loss {ema:.4f} {time.time() - t0:.0f} s | held tools", ev(held), "chat", ev(cheld), flush=True)
sd = dict(st_load(a.drafter, dev="cpu")); sd.update(model.export()); sd[S + "hidden_projection.weight"] = proj; st_save(a.out, sd); print("saved", flush=True)
