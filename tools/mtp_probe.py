"""Which forward does the draft head (mtp.*) of a Qwen3.5 float checkpoint implement?

transformers ignores the mtp.* keys, so there is no reference forward. This runs the float model on a token
sequence, builds the head's input from the last hidden state and the embedding of the next token in the candidate
ways, runs the head's one layer (the library's own decoder layer with the mtp weights), and reports for each
candidate how often its pick equals the token two positions ahead. The right forward is the one that predicts.

  python -I tools/mtp_probe.py <float model dir> <file with token ids> [threads]
"""
import copy, os, sys
import torch
from safetensors.torch import load_file
from transformers import AutoConfig
from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5RMSNorm, Qwen3_5TextModel

d, idsf = sys.argv[1], sys.argv[2]
torch.set_num_threads(int(sys.argv[3]) if len(sys.argv) > 3 else 3)
cfg = AutoConfig.from_pretrained(d).text_config
sd = load_file(os.path.join(d, "model.safetensors"))
pre = "model.language_model."
main = Qwen3_5TextModel(cfg).eval()
print("main:", main.load_state_dict({k[len(pre):]: v.float() for k, v in sd.items() if k.startswith(pre)}, strict=False))
ids = torch.tensor([[int(x) for x in open(idsf).read().split()]])
cap = {}
hook = main.norm.register_forward_hook(lambda m, i, o: cap.update(pre=i[0].detach(), post=o.detach()))
with torch.no_grad():
    main(input_ids=ids)
hook.remove()
E = main.embed_tokens.weight.detach()
pred1 = (cap["post"][0] @ E.T).argmax(-1)                   # at position t: the model's pick for token t + 1
T = ids.shape[1]
print(f"tokens {T}; main model picks the next token of this text at {(pred1[:-1] == ids[0, 1:]).float().mean():.3f}")

m = {k[4:]: v.float() for k, v in sd.items() if k.startswith("mtp.")}
mc = copy.deepcopy(cfg); mc.num_hidden_layers = 1; mc.layer_types = ["full_attention"]
mtp = Qwen3_5TextModel(mc).eval()
st = {k: v for k, v in m.items() if k.startswith("layers.") or k.startswith("norm.")}
st["embed_tokens.weight"] = E
print("mtp:", mtp.load_state_dict(st, strict=False))
ne = Qwen3_5RMSNorm(cfg.hidden_size, cfg.rms_norm_eps); ne.weight.data = m["pre_fc_norm_embedding.weight"]
nh = Qwen3_5RMSNorm(cfg.hidden_size, cfg.rms_norm_eps); nh.weight.data = m["pre_fc_norm_hidden.weight"]
fc = m["fc.weight"]
emb_next = E[ids[0, 1:]]                                     # embedding of token t + 1, t = 0 .. T - 2
with torch.no_grad():
    for hname in ("pre", "post"):                            # hidden state before / after the model's final norm
        h = cap[hname][0, :-1]
        for order in ("emb,hidden", "hidden,emb"):
            a, b = ne(emb_next), nh(h)
            x = (torch.cat([a, b], -1) if order == "emb,hidden" else torch.cat([b, a], -1)) @ fc.T
            for fin in ("mtp norm", "model norm"):
                if fin == "mtp norm":
                    out = mtp(inputs_embeds=x[None]).last_hidden_state[0]
                else:
                    cap2 = {}
                    hk = mtp.norm.register_forward_hook(lambda mm, i, o: cap2.update(pre=i[0].detach()))
                    mtp(inputs_embeds=x[None]); hk.remove()
                    out = main.norm(cap2["pre"])[0]
                p2 = (out @ E.T).argmax(-1)                  # at index t: the head's pick for token t + 2
                print(f"hidden {hname:4s}  fc input [{order}]  {fin:10s}:  equals the text's token t+2 {(p2[:-1] == ids[0, 2:]).float().mean():.3f}"
                      f"  equals the model's own pick {(p2[:-1] == pred1[1:-1]).float().mean():.3f}"
                      f"  (equals token t+1: {(p2 == ids[0, 1:]).float().mean():.3f})")

# A second draft from the head's own output: the layer's output before its norm takes the place of the hidden state,
# the embedding is that of token t + 2. With the true token t + 2 (an upper bound) and with the head's own first pick.
with torch.no_grad():
    def run(x):
        c = {}
        hk = mtp.norm.register_forward_hook(lambda mm, i, o: c.update(pre=i[0].detach()))
        out = mtp(inputs_embeds=x[None]).last_hidden_state[0]; hk.remove()
        return out, c["pre"][0]
    x1 = torch.cat([ne(emb_next), nh(cap["pre"][0, :-1])], -1) @ fc.T
    o1, h1 = run(x1)
    p2 = (o1 @ E.T).argmax(-1)                               # pick for t + 2 at index t
    for name, tok2 in (("true token t+2", ids[0, 2:]), ("the head's own pick for t+2", p2[:-1])):
        x2 = torch.cat([ne(E[tok2]), nh(h1[:-1])], -1) @ fc.T
        o2, _ = run(x2)
        p3 = (o2 @ E.T).argmax(-1)                           # pick for t + 3 at index t
        ok2 = p2[:-2] == ids[0, 2:-1]; ok3 = p3[:-1] == ids[0, 3:]
        print(f"second draft, input {name}: equals the text's token t+3 {ok3.float().mean():.3f}; both drafts right {(ok2 & ok3).float().mean():.3f}"
              f"; second right given first right {(ok2 & ok3).float().sum() / ok2.float().sum():.3f}")

# How much of the head's accuracy comes from its attention over earlier positions? Without any (each position alone:
# the attention then passes its own value through), and with the context starting at a later position (a head that
# is only run from where the answer starts).
with torch.no_grad():
    x1 = torch.cat([ne(emb_next), nh(cap["post"][0, :-1])], -1) @ fc.T
    alone = (mtp(inputs_embeds=x1[:, None, :]).last_hidden_state[:, 0] @ E.T).argmax(-1)
    print(f"no context (each position alone): equals the text's token t+2 {(alone[:-1] == ids[0, 2:]).float().mean():.3f}")
    for start in (15, 60):
        late = (mtp(inputs_embeds=x1[None, start:]).last_hidden_state[0] @ E.T).argmax(-1)
        full = (mtp(inputs_embeds=x1[None]).last_hidden_state[0] @ E.T).argmax(-1)
        print(f"context from position {start}: {(late[:-1] == ids[0, start + 2:]).float().mean():.3f} (full context on the same positions: {(full[start:-1] == ids[0, start + 2:]).float().mean():.3f})")
