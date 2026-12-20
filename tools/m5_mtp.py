"""The drafter of Mistral 5 Nano (the tensors mtp_* of the release), read from Mistral's code, and a measure of how
often the trunk would take what it proposes. No engine is involved: this is the reference (tools/m5_ref.py).

What the drafter is [vllm/models/mistral/mistral_large5/nvidia/mtp.py, 273-297 and 167-192; the proposer in
v1/worker/gpu/spec_decode/target_dependent_ar/speculator.py, 300-345 and 362-400]:

  The trunk has read the tokens up to position P and chosen token P+1. Its state at P is the one AFTER the final read
  and norm (the trunk's forward returns read_normed, model.py:831): the same vector the head sees.

  step 1   x = mtp_linear([mtp_norm_e(embedding of token P+1) | mtp_norm_h(trunk state at P)])   6144 -> 3072, FP8
           one block with a single stream, mtp_layers.0:
             a   = sparse attention(attention_norm(x)), 16 query heads of 256, one key/value head, its own indexer;
                   its keys and values are BF16 (mtp.dsa.fp8_kv_cache is false) and are stored at position P
             r   = x + a
             routed, shared = the latent mixture of experts, 512 experts of its own:
                   router and routed experts from shortcut_moe_pre_norm(x), the shared expert from ffn_norm(r)
             out = mtp_norm(routed + shared + r)
           draft of token P+2 = the trunk's head on out
  step j   the same block again at position P+j-1, with the embedding of the draft just made in place of the token
           and `out` of the step before in place of the trunk state (it goes through mtp_norm_h again). It sees the
           rows 0..P that step 1 wrote and the rows of the steps before it in this round.
  The release says depth 3: three drafts a round. The rows the steps after the first write are overwritten when the
  trunk has decided.

The measure. The trunk then reads token P+1 and the drafts together and its own choices decide: draft 1 stands if it
is the trunk's choice for P+2, draft 2 if draft 1 stood and it is the trunk's choice for P+3, and so on. A round
gives 1 + (the drafts that stood) tokens, and the text is the trunk's own.
Given a text and the trunk's state at every position of it, every position is taken as the start of a round. Draft 1
is counted at every position. A deeper draft is counted where the drafts before it stood AND the text went on with
them (on a text the model wrote itself that is every such position; on another text it is a subset, and an easier
one, which is said in the output).

  python -I tools/m5_mtp.py --release <release> --ids <ids or @file> --state <final_normed.npy> [--skip N]

--state: the trunk's state after the final norm at every position of --ids, (T, 3072); the engine's dump
final_normed or the reference's. --skip: positions at the start that are not counted (a prompt).
Only texts of at most 2,048 positions: beyond that the drafter's indexer chooses, which is not written here.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m5_ref as ref  # noqa: E402

PRE = "mtp_layers.0"


def head_top1(m, h):
    """The head's first choice for every row of h, a slice of the vocabulary at a time (float32, as the trunk)."""
    w, _ = m.s.raw("output.weight")
    best = torch.full((h.shape[0],), float("-inf"))
    arg = torch.zeros(h.shape[0], dtype=torch.int64)
    for r in range(0, w.shape[0], 8192):
        v, i = (h @ torch.from_numpy(ref.bf16_bits_to_f32(w[r:r + 8192])).T).max(1)
        upd = v > best
        best[upd] = v[upd]
        arg[upd] = i[upd] + r
    return arg


def drafts(m, ids, h, depth, keep=None):
    """out[j][P]: the draft of token P+2+j made in a round that starts from the trunk state h[P] and token P+1, the
    drafts before it taken to be the text's tokens P+2 .. P+1+j. Row P of out[j] exists for P < len(ids) - 1 - j."""
    hd, nq = m.p["head_dim"], m.p["n_heads"]
    a = PRE + ".attention."
    if len(ids) + depth > m.p["mtp"]["dsa"]["topk"]:
        raise ValueError("more positions than the drafter's attention sees without its indexer")
    blk = {"fpre": PRE, "f": 99}
    ids = np.asarray(ids, dtype=np.int64)
    state = h
    K = V = None
    own = []                                                # the rows the later steps of a round wrote: (k, v) each
    out = []
    for j in range(depth):
        T = len(ids) - 1 - j
        e = m.rms_norm(m.s.f32("tok_embeddings.weight", rows=ids[1 + j:1 + j + T]), m.vec("mtp_norm_e.weight"), m.eps)
        s = m.rms_norm(state[:T], m.vec("mtp_norm_h.weight"), m.eps)
        x = m.lin(torch.cat([e, s], 1), "mtp_linear")
        xa = m.rms_norm(x, m.vec(PRE + ".attention_norm.weight"), m.eps)
        q = m.lin(xa, a + "wq").reshape(T, nq, hd)
        k = m.lin(xa, a + "wk")
        v = m.lin(xa, a + "wv")
        if j == 0:
            K, V = k, v
        else:
            own.append((k, v))
        sc = torch.einsum("thd,nd->thn", q, K[:T])          # the rows of step 1, up to the round's own
        sc = sc.masked_fill(torch.arange(T)[None, None, :] > torch.arange(T)[:, None, None], float("-inf"))
        extra = [torch.einsum("thd,td->th", q, ok[:T]) for ok, _ in own]
        if extra:
            sc = torch.cat([sc, torch.stack(extra, 2)], 2)
        p = torch.softmax(sc * hd ** -0.5, -1)
        o = torch.einsum("thn,nd->thd", p[:, :, :T], V[:T])
        for i, (_, ov) in enumerate(own):
            o = o + p[:, :, T + i, None] * ov[:T, None, :]
        att = m.lin(m.R(o.reshape(T, nq * hd)), a + "wo")
        r = m.R(x + att)
        routed, shared = m.moe(blk, m.rms_norm(r, m.vec(PRE + ".ffn_norm.weight"), m.eps),
                               m.rms_norm(x, m.vec(PRE + ".shortcut_moe_pre_norm.weight"), m.eps))
        state = m.rms_norm(m.R(routed + shared + r), m.vec("mtp_norm.weight"), m.eps)
        if keep is not None:
            keep.append(state.clone())
        out.append(head_top1(m, state))
    return out


def measure(ids, choice, d, skip=0):
    """ids: the text; choice[P]: the trunk's choice for token P+1; d: drafts(). Returns per depth (stood, counted)
    and the tokens a round gives."""
    ids = torch.as_tensor(ids)
    n = len(ids)
    res = []
    alive = torch.ones(n, dtype=torch.bool)                 # the round from P is still standing and the text followed
    alive[:skip] = False
    for j, dj in enumerate(d):
        T = n - 1 - j
        ok = torch.zeros(n, dtype=torch.bool)
        ok[:T] = dj == choice[1 + j:1 + j + T]               # the trunk's choice for token P+2+j
        cnt = alive.clone()
        cnt[T:] = False
        res.append((int((ok & cnt).sum()), int(cnt.sum())))
        follows = torch.zeros(n, dtype=torch.bool)
        if n - 2 - j > 0:
            follows[:n - 2 - j] = ids[2 + j:] == choice[1 + j:n - 1]   # the text's token P+2+j is the trunk's choice
        alive = alive & ok & follows
    tokens, run = 1.0, 1.0
    for s, c in res:
        run *= s / c if c else 0.0
        tokens += run
    return res, tokens


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--release", required=True)
    ap.add_argument("--ids", required=True)
    ap.add_argument("--state", required=True)
    ap.add_argument("--skip", type=int, default=0)
    ap.add_argument("--depth", type=int, default=0, help="the release's depth when 0")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--label", default="")
    ap.add_argument("--no-bf16", action="store_true", help="the reference's switches, as tools/m5_ref.py")
    ap.add_argument("--no-act-quant", action="store_true")
    ap.add_argument("--no-kv-quant", action="store_true")
    ap.add_argument("--dump", default="", help="a directory: mtp-out1.f32 (the first step's state, [T][dim], the last row zero) and "
                    "mtp-drafts.i32 ([depth][T], -1 where the text ends first), the engine's --mtp-check layout")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    with open(os.path.join(a.release, "params.json"), "r", encoding="utf-8") as f:
        params = json.load(f)
    mt = params["mtp"]
    if mt.get("norm_strategy") != "megatron" or not mt.get("is_moe") or not mt.get("shortcut_moe") or mt.get("n_layers") != 1 or mt["dsa"].get("fp8_kv_cache"):
        raise ValueError("this drafter is written for one block with experts, the shortcut, both input norms and BF16 keys")
    m = ref.Model(ref.Store(a.release), params, bf16=not a.no_bf16, act_quant=not a.no_act_quant, kv_quant=not a.no_kv_quant)
    ids = [int(t) for t in (open(a.ids[1:]).read() if a.ids.startswith("@") else a.ids).split(",")]
    h = torch.from_numpy(np.load(a.state).astype(np.float32))
    if h.shape != (len(ids), m.dim):
        raise ValueError("the state is %s, the text has %d positions" % (tuple(h.shape), len(ids)))
    with torch.no_grad():
        choice = head_top1(m, h)
        kept = []
        d = drafts(m, ids, h, a.depth or mt["depth"], kept)
    if a.dump:
        T = len(ids)
        o1 = np.zeros((T, m.dim), dtype=np.float32)
        o1[:kept[0].shape[0]] = kept[0].numpy()
        o1.tofile(os.path.join(a.dump, "mtp-out1.f32"))
        dr = np.full((len(d), T), -1, dtype=np.int32)
        for j, dj in enumerate(d):
            dr[j, :dj.shape[0]] = dj.numpy()
        dr.tofile(os.path.join(a.dump, "mtp-drafts.i32"))
    own = float((torch.as_tensor(ids[1:]) == choice[:-1]).float().mean())
    res, tokens = measure(ids, choice, d, a.skip)
    print("%s%d positions, %d counted from; the text is the trunk's own choice at %.1f %% of them" % (a.label + ": " if a.label else "", len(ids), a.skip, 100 * own))
    for j, (s, c) in enumerate(res):
        print("  draft %d stood %d of %d = %.1f %%%s" % (j + 1, s, c, 100.0 * s / max(c, 1), "" if j == 0 else "  (where the drafts before it stood and the text went on with them)"))
    print("  tokens a round: %.2f of %d" % (tokens, 1 + len(res)))


if __name__ == "__main__":
    main()
