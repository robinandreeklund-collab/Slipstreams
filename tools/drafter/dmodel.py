"""DFlash2 drafter of Qwen4-35B-A3B in PyTorch, for fine-tuning against the engine's own target.
Follows tools/dflash_ref.py (which matches the engine): context K/V from hidden_norm(fc(taps)) at every layer, a causal
block of the anchor and seven masks, a two-tap grouped convolution before and after each sublayer."""
import json, struct, torch, torch.nn as nn, torch.nn.functional as F
H, HD, QH, KVH, EPS, THETA, G, I, NL, BLK, MASK = 2048, 128, 16, 2, 1e-6, 1e7, 16, 6144, 5, 8, 248077

def st_load(path, names=None, dev='cuda'):
    f = open(path, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); out = {}
    for k, e in h.items():
        if k == '__metadata__' or (names is not None and k not in names): continue
        a, b = e['data_offsets']; f.seek(8 + n + a); raw = bytearray(f.read(b - a))
        dt = {'BF16': torch.bfloat16, 'F32': torch.float32}[e['dtype']]
        out[k] = torch.frombuffer(raw, dtype=dt).reshape(e['shape']).to(dev)
    return out

NAMES = ['input_layernorm.weight', 'post_attention_layernorm.weight', 'self_attn.q_proj.weight', 'self_attn.k_proj.weight',
         'self_attn.v_proj.weight', 'self_attn.o_proj.weight', 'self_attn.q_norm.weight', 'self_attn.k_norm.weight',
         'mlp.gate_proj.weight', 'mlp.up_proj.weight', 'mlp.down_proj.weight', 'attention_conv.base_kernel',
         'attention_conv.kernel_projection.weight', 'mlp_conv.base_kernel', 'mlp_conv.kernel_projection.weight']
def rms(x, w): return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + EPS).to(x.dtype) * w

def rope_tab(pos):                       # pos [n] float -> cos, sin [n, HD/2]
    f = THETA ** (-2.0 * torch.arange(HD // 2, device=pos.device, dtype=torch.float64) / HD)
    a = pos.double()[:, None] * f[None]; return a.cos().float(), a.sin().float()
def rope(x, c, s):                       # x [..., n, heads, HD]; c, s [n, HD/2]
    c, s = c[:, None, :], s[:, None, :]; x0, x1 = x[..., :HD // 2], x[..., HD // 2:]
    return torch.cat([x0 * c - x1 * s, x0 * s + x1 * c], -1)

class Drafter(nn.Module):
    def __init__(self, sd):
        super().__init__()
        P = lambda k: nn.Parameter(sd[k].float())
        self.fc = P('fc.weight'); self.hidden_norm = P('hidden_norm.weight'); self.norm = P('norm.weight')
        self.L = nn.ModuleList()
        for i in range(NL):
            m = nn.Module(); g = lambda n: P(f'layers.{i}.{n}')
            for n in NAMES:
                setattr(m, n.replace('.', '_'), g(n))
            self.L.append(m)

    def forward(self, taps, emb, anchors):
        """taps [L, 5H] (one document), emb [N, 8, H] the embedded blocks, anchors [N] (long): block n sits at positions
        anchors[n] .. anchors[n] + 7 and reads the context positions below anchors[n]. Returns the final normed hidden
        [N, 8, H]."""
        dt = torch.bfloat16; L = taps.shape[0]; N = emb.shape[0]; dev = taps.device
        hctx = rms(taps.to(dt) @ self.fc.to(dt).T, self.hidden_norm.to(dt))                     # [L, H]
        cc, cs = rope_tab(torch.arange(L, device=dev).float())
        bpos = (anchors[:, None] + torch.arange(BLK, device=dev)[None]).reshape(-1).float(); bc, bs = rope_tab(bpos)
        # the mask over [context L | all blocks N*8]: context j < anchor, and the own block up to itself
        qi = torch.arange(N * BLK, device=dev); qb, qp = qi // BLK, qi % BLK
        mctx = torch.arange(L, device=dev)[None, :] < anchors[qb][:, None]
        mblk = (qb[:, None] == qb[None, :]) & (qp[None, :] <= qp[:, None])
        mask = torch.cat([mctx, mblk], 1)                                                        # [N*8, L + N*8]
        x = emb.to(dt)
        def conv(v, delta, base):     # v [N, 8, H], delta [N, 8, 2 taps, H/G], base [2 taps, H]
            k = base.to(dt).reshape(1, 1, 2, H // G, G) + delta.unsqueeze(-1)                    # [N, 8, 2, H/G, G]
            vb = v.reshape(N, BLK, H // G, G); out = k[:, :, 0] * vb
            out = out + torch.cat([torch.zeros_like(vb[:, :1]), k[:, 1:, 1] * vb[:, :-1]], 1)
            return out.reshape(N, BLK, H)
        for m in self.L:
            w = lambda n: getattr(m, n).to(dt)
            for side in (0, 1):
                n_ = rms(x, w('input_layernorm_weight') if side == 0 else w('post_attention_layernorm_weight'))
                pre = 'attention_conv_' if side == 0 else 'mlp_conv_'
                co = (n_ @ w(pre + 'kernel_projection_weight').T).reshape(N, BLK, 2, 2, H // G)
                base = w(pre + 'base_kernel')                                                    # [2 places, 2 taps, H]
                h = conv(n_, co[:, :, 0], base[0])
                if side == 0:
                    q = rms((h @ w('self_attn_q_proj_weight').T).reshape(N * BLK, QH, HD), w('self_attn_q_norm_weight'))
                    q = rope(q, bc, bs)
                    kb = rope(rms((h @ w('self_attn_k_proj_weight').T).reshape(N * BLK, KVH, HD), w('self_attn_k_norm_weight')), bc, bs)
                    vb = (h @ w('self_attn_v_proj_weight').T).reshape(N * BLK, KVH, HD)
                    kc = rope(rms((hctx @ w('self_attn_k_proj_weight').T).reshape(L, KVH, HD), w('self_attn_k_norm_weight')), cc, cs)
                    vc = (hctx @ w('self_attn_v_proj_weight').T).reshape(L, KVH, HD)
                    K = torch.cat([kc, kb]).transpose(0, 1); V = torch.cat([vc, vb]).transpose(0, 1)  # [KVH, L+NB, HD]
                    o = F.scaled_dot_product_attention(q.transpose(0, 1)[None], K[None], V[None], attn_mask=mask[None, None], enable_gqa=True)
                    y = o[0].transpose(0, 1).reshape(N, BLK, H) @ w('self_attn_o_proj_weight').T
                else:
                    y = (F.silu(h @ w('mlp_gate_proj_weight').T) * (h @ w('mlp_up_proj_weight').T)) @ w('mlp_down_proj_weight').T
                x = x + conv(y, co[:, :, 1], base[1])
        return rms(x, self.norm.to(dt))

    def export(self):
        sd = {'fc.weight': self.fc, 'hidden_norm.weight': self.hidden_norm, 'norm.weight': self.norm}
        for i, m in enumerate(self.L):
            for n in NAMES: sd[f'layers.{i}.{n}'] = getattr(m, n.replace('.', '_'))
        return sd

def st_save(path, tensors):
    hdr, off, blobs = {}, 0, []
    for k, t in tensors.items():
        b = t.detach().to(torch.bfloat16).contiguous().cpu().view(torch.uint16).numpy().tobytes()
        hdr[k] = {'dtype': 'BF16', 'shape': list(t.shape), 'data_offsets': [off, off + len(b)]}; off += len(b); blobs.append(b)
    h = json.dumps(hdr).encode(); h += b' ' * ((8 - len(h) % 8) % 8)
    with open(path, 'wb') as f:
        f.write(struct.pack('<Q', len(h))); f.write(h); [f.write(b) for b in blobs]
