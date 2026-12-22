"""The float model's logits for a set of documents on the card, one layer at a time.

The original does not fit on the card (about 67 GB in bf16), so every layer's weights go to the card once and all
documents pass through it before the next layer is loaded. The arithmetic is tools/q4_ref.py's, in float32 (no TF32),
batched over documents and positions instead of one token at a time:
  - attention is full causal: with the indexer's budget (2048 tokens) every block of a document this short is kept,
    which the step-by-step reference also does (asserted below);
  - the DeltaNet recurrence runs position by position over all documents at once;
  - the n-gram rows and the embedding come from tools/q4_ref.py's own functions.

    python floatgpu.py <model dir> <set dir> [<out dir>]       writes <out dir>/logits-float.npy and doc.npy
"""
import json, math, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q4_ref import Checkpoint, Model, rms

torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
dev = "cuda"


def main(mdir, setdir, outdir):
    meta = json.load(open(os.path.join(setdir, "tokens.json")))
    docs, skip = meta["docs"], meta["skip"]
    B, T = len(docs), len(docs[0])
    assert all(len(d) == T for d in docs)
    c = json.load(open(os.path.join(mdir, "config.json")))["text_config"]
    assert T <= c["indexer_budget"], "longer documents need the indexer"
    ck, P = Checkpoint(mdir), "model.language_model."
    Hd, HC, eps, L = c["hidden_size"], c["hc_count"], c["rms_norm_eps"], c["num_hidden_layers"]
    N = B * T
    t0 = time.time()

    def W(name, full=False):
        t = ck.raw(name if full else P + name)
        return t.to(dev).float()

    def hpre(name):
        return Model.hpre(name)

    def mix(hs, name, combine=True):
        pre = hpre(name)
        hn = rms(hs, W(pre + "hc_norm.weight"), eps, Hd)
        d = hn @ W(pre + "input_mix_weight_down.weight").T / HC
        m = torch.sigmoid(F.silu(d) @ W(pre + "input_mix_weight_up.weight").T)
        x = (m * hn).reshape(N, HC, Hd).mean(1)
        if not combine:
            return x
        inj = hn @ W(pre + "block_inject_weight.weight").T / HC
        return x, 2 * torch.sigmoid(inj)

    def write(hs, y, inj):
        return hs + (inj[:, :, None] * y[:, None, :]).reshape(N, -1)

    rd = int(c["head_dim"] * c["rope_parameters"]["partial_rotary_factor"])
    inv = 1.0 / (c["rope_parameters"]["rope_theta"] ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
    f = torch.arange(T, dtype=torch.float32)[:, None] * inv[None, :]          # the same products as rope(pos)
    cos = torch.cat((f.cos(), f.cos()), -1).to(dev)                             # [T][rd]
    sin = torch.cat((f.sin(), f.sin()), -1).to(dev)

    def rot(x):                                                                 # x [B][T][heads][dim]
        n = rd
        a, rest = x[..., :n], x[..., n:]
        half = torch.cat((-a[..., n // 2:], a[..., :n // 2]), dim=-1)
        return torch.cat((a * cos[None, :, None, :] + half * sin[None, :, None, :], rest), dim=-1)

    def causal_conv(x, w, dil=1):                                               # x [B][T][C], w [C][1][K]
        K = w.shape[-1]
        y = F.conv1d(F.pad(x.transpose(1, 2), ((K - 1) * dil, 0)), w, groups=w.shape[0], dilation=dil)
        return y.transpose(1, 2)

    def gdn(i, x):
        pre = f"layers.{i}.linear_attn."
        nk, nv, dk, dv = c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"], c["linear_value_head_dim"]
        qkv, z, pa, pb = [x @ W(pre + "in_proj_" + p + ".weight").T for p in ("qkv", "z", "a", "b")]
        beta = torch.sigmoid(pb).reshape(B, T, nv)
        g = (-W(pre + "A_log").exp() * F.softplus(pa + W(pre + "dt_bias"))).reshape(B, T, nv)
        qkv = F.silu(causal_conv(qkv.reshape(B, T, -1), W(pre + "conv1d.weight")))
        q = qkv[..., :nk * dk].reshape(B, T, nk, dk).repeat_interleave(nv // nk, dim=2)
        k = qkv[..., nk * dk:2 * nk * dk].reshape(B, T, nk, dk).repeat_interleave(nv // nk, dim=2)
        v = qkv[..., 2 * nk * dk:].reshape(B, T, nv, dv)
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / math.sqrt(dk)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        S = torch.zeros(B, nv, dk, dv, device=dev)
        o = torch.empty(B, T, nv, dv, device=dev)
        for t in range(T):
            S = S * g[:, t].exp()[:, :, None, None]
            kt = k[:, t]
            delta = (v[:, t] - (S * kt[:, :, :, None]).sum(2)) * beta[:, t, :, None]
            S = S + kt[:, :, :, None] * delta[:, :, None, :]
            o[:, t] = (S * q[:, t, :, :, None]).sum(2)
        o = W(pre + "norm.weight") * (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps))
        act = torch.sigmoid if (c.get("output_gate_type") or c["hidden_act"]) == "sigmoid" else F.silu
        return (o.reshape(N, nv, dv) * act(z.reshape(N, nv, dv))).reshape(N, -1) @ W(pre + "out_proj.weight").T

    def attn(i, x):
        pre = f"layers.{i}.self_attn."
        nh, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        qg = (x @ W(pre + "q_proj.weight").T).reshape(B, T, nh, 2 * hd)
        q, gate = qg[..., :hd], qg[..., hd:]
        q = rot(rms(q, W(pre + "q_norm.weight"), eps))
        k = rot(rms((x @ W(pre + "k_proj.weight").T).reshape(B, T, nkv, hd), W(pre + "k_norm.weight"), eps))
        v = (x @ W(pre + "v_proj.weight").T).reshape(B, T, nkv, hd)
        rep = nh // nkv
        k, v = k.repeat_interleave(rep, dim=2), v.repeat_interleave(rep, dim=2)        # [B][T][heads][hd]
        s = torch.einsum("bqhd,bkhd->bhqk", q, k) * hd ** -0.5
        s = s.masked_fill(torch.triu(torch.ones(T, T, dtype=torch.bool, device=dev), 1), float("-inf"))
        o = torch.einsum("bhqk,bkhd->bqhd", torch.softmax(s, -1), v)
        return (o * torch.sigmoid(gate)).reshape(N, -1) @ W(pre + "o_proj.weight").T

    def moe(i, x):
        pre = f"layers.{i}.mlp."
        probs = torch.softmax(x @ W(pre + "gate.weight").T, dim=-1)
        val, idx = probs.topk(c["num_experts_per_tok"], dim=-1)
        val = val / val.sum(-1, keepdim=True)
        gu = ck.raw(P + pre + "experts.gate_up_proj").to(dev)                        # bf16 on the card, 1 GB
        dn = ck.raw(P + pre + "experts.down_proj").to(dev)
        inter = c["moe_intermediate_size"]
        out = torch.zeros(N, Hd, device=dev)
        for e in range(c["num_experts"]):
            tok, slot = (idx == e).nonzero(as_tuple=True)
            if not len(tok):
                continue
            h = x[tok] @ gu[e].float().T
            a = F.silu(h[:, :inter]) * h[:, inter:]
            out.index_add_(0, tok, val[tok, slot, None] * (a @ dn[e].float().T))
        del gu, dn
        sh = F.silu(x @ W(pre + "shared_expert.gate_proj.weight").T) * (x @ W(pre + "shared_expert.up_proj.weight").T)
        sh = sh @ W(pre + "shared_expert.down_proj.weight").T
        return out + torch.sigmoid(x @ W(pre + "shared_expert_gate.weight").T) * sh

    class Hist:                                                                 # what q4_ref's n-gram functions read
        pass
    hist = Hist()
    hist.cfg, hist.ck, hist.P, hist.cache = c, ck, P, {}
    hist.eos = c["eos_token_id"][0] if isinstance(c["eos_token_id"], list) else c["eos_token_id"]
    hist.ngram_rows = lambda i: Model.ngram_rows(hist, i)

    def ple(i, hs):
        pre = f"layers.{i}.ple."
        emb = []
        for d in docs:
            for t in range(T):
                hist.tokens = d[:t + 1]
                emb.append(Model.ngram_embed(hist, i))
        emb = torch.stack(emb).to(dev)
        key, value = emb @ W(pre + "key_proj.weight").T, emb @ W(pre + "value_proj.weight").T
        key = rms(key, W(pre + "norm_key.weight"), eps, Hd).reshape(N, HC, Hd)
        query = rms(hs, W(pre + "norm_query.weight"), eps, Hd).reshape(N, HC, Hd)
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(Hd)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate) * value[:, None, :]).reshape(N, -1)
        gvn = rms(gv, W(pre + "norm_conv.weight"), eps, Hd)
        conv = causal_conv(gvn.reshape(B, T, -1), W(pre + "conv1d.weight"), dil=c["ngram_size"]).reshape(N, -1)
        return gv + F.silu(conv)

    ids = torch.tensor(docs).reshape(-1)
    hs = ck.raw(P + "embed_tokens.weight")[ids].float().to(dev).repeat(1, HC)          # [N][HC * H]
    ple_layers = [v - 1 for v in c["ple_layer_ids"]]
    for i in range(L):
        if i in ple_layers:
            hs = hs + ple(i, hs)
        x, inj = mix(hs, f"L{i}.a")
        hs = write(hs, gdn(i, x) if c["layer_types"][i] == "linear_attention" else attn(i, x), inj)
        x, inj = mix(hs, f"L{i}.m")
        hs = write(hs, moe(i, x), inj)
        print(f"layer {i + 1} / {L}  {time.time() - t0:.0f} s", flush=True)
    x = mix(hs, "mixer", combine=False).reshape(B, T, Hd)[:, skip:].reshape(-1, Hd)
    head = W("lm_head.weight", full=True)
    os.makedirs(outdir, exist_ok=True)
    part = os.path.join(outdir, "logits-float.part.npy")
    out = np.lib.format.open_memmap(part, "w+", np.float32, (x.shape[0], head.shape[0]))
    for a in range(0, x.shape[0], 256):
        out[a:a + 256] = (x[a:a + 256] @ head.T).cpu().numpy()
    out.flush(); del out
    os.replace(part, os.path.join(outdir, "logits-float.npy"))
    np.save(os.path.join(outdir, "doc.npy"), np.repeat(np.arange(B), T - skip))
    if os.path.abspath(outdir) != os.path.abspath(setdir):
        json.dump(meta, open(os.path.join(outdir, "tokens.json"), "w"))
    print(f"done: {B} documents, {x.shape[0]} positions, {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else sys.argv[2])
