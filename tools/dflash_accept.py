"""How many guesses hold with the drafter's weights in float, against the engine's four-bit tiles, on the same run.

    python -I tools/dflash_accept.py <drafter model.safetensors> <dump dir> <target dir with safetensors>

The dump dir is what `q4 ... --draft 8 --drafter <dir>` writes with D_DUMP=<dir> and D_NOSEL=1: the target's taps of
every position (taps_*.bin), a line a round (rounds.txt: position of the anchor, the anchor, how many guesses held,
the guesses) and the tokens of the whole run (seq.txt). For every round the float drafter here proposes its own
block from the same context and the same anchor, and both blocks are scored against what the target went on to
say. The forward is that of tools/dflash_ref.py."""
import glob, json, os, struct, sys
import numpy as np

def st_open(p):
    f = open(p, 'rb'); n = struct.unpack('<Q', f.read(8))[0]; h = json.loads(f.read(n)); return f, h, 8 + n
def st_get(st, name):
    f, h, base = st; e = h[name]; a, b = e['data_offsets']; f.seek(base + a); raw = f.read(b - a)
    if e['dtype'] == 'BF16': x = (np.frombuffer(raw, np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif e['dtype'] == 'F32': x = np.frombuffer(raw, np.float32)
    else: raise SystemExit(e['dtype'])
    return x.reshape(e['shape']).astype(np.float32)

H, HD, QH, KVH, EPS, THETA, G, NB, MASK = 2048, 128, 16, 2, 1e-6, 1e7, 16, 8, 248077
def rms(x, w): return x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)) * w
def rope(x, pos):
    f = THETA ** (-2.0 * np.arange(HD // 2) / HD); a = pos[:, None, None] * f
    c, s = np.cos(a), np.sin(a); x0, x1 = x[..., :HD // 2], x[..., HD // 2:]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], -1).astype(np.float32)
def conv(x, delta, base):
    k = base[None].reshape(1, 2, H // G, G) + delta[..., None]
    xb = x.reshape(-1, H // G, G); out = k[:, 0] * xb
    out[1:] += k[1:, 1] * xb[:-1]
    return out.reshape(-1, H)

d = st_open(sys.argv[1]); dump = sys.argv[2]
taps = {}
for p in glob.glob(os.path.join(dump, 'taps_*.bin')):
    pos0, ncols, B = map(int, os.path.basename(p)[5:-4].split('_'))
    t = np.fromfile(p, np.float32).reshape(5, B, H)
    for c in range(ncols): taps[pos0 + c] = t[:, c].reshape(-1)
n = 0
while n in taps: n += 1
seq = [int(l) for l in open(os.path.join(dump, 'seq.txt'))]
rounds = [[int(v) for v in l.split()] for l in open(os.path.join(dump, 'rounds.txt'))]
E = W = None
for p in sorted(glob.glob(os.path.join(sys.argv[3], '*.safetensors'))):
    t = st_open(p)
    for name in t[1]:
        if name.endswith('lm_head.weight'): W = st_get(t, name)
        if name.endswith('embed_tokens.weight'): E = st_get(t, name)
print('context positions with taps:', n, ' rounds:', len(rounds), ' tokens:', len(seq))
hctx = rms(np.stack([taps[i] for i in range(n)]) @ st_get(d, 'fc.weight').T, st_get(d, 'hidden_norm.weight'))
P = []
for i in range(5):
    L = 'layers.%d.' % i; g = lambda nm: st_get(d, L + nm)
    lay = {k: g(k) for k in ('input_layernorm.weight', 'post_attention_layernorm.weight', 'attention_conv.base_kernel', 'attention_conv.kernel_projection.weight',
                             'mlp_conv.base_kernel', 'mlp_conv.kernel_projection.weight', 'self_attn.q_proj.weight', 'self_attn.k_proj.weight', 'self_attn.v_proj.weight',
                             'self_attn.q_norm.weight', 'self_attn.k_norm.weight', 'self_attn.o_proj.weight', 'mlp.gate_proj.weight', 'mlp.up_proj.weight', 'mlp.down_proj.weight')}
    lay['kc'] = rope(rms((hctx @ lay['self_attn.k_proj.weight'].T).reshape(n, KVH, HD), lay['self_attn.k_norm.weight']), np.arange(n).astype(np.float32))
    lay['vc'] = (hctx @ lay['self_attn.v_proj.weight'].T).reshape(n, KVH, HD)
    P.append(lay)
fnorm = st_get(d, 'norm.weight')
def block(first, anchor):
    x = np.stack([E[anchor]] + [E[MASK]] * (NB - 1)); pos = first + np.arange(NB).astype(np.float32)
    for g in P:
        for side in ('attn', 'mlp'):
            nn = rms(x, g['input_layernorm.weight' if side == 'attn' else 'post_attention_layernorm.weight'])
            cv = 'attention_conv.' if side == 'attn' else 'mlp_conv.'
            base = g[cv + 'base_kernel']; co = (nn @ g[cv + 'kernel_projection.weight'].T).reshape(NB, 2, 2, H // G)
            h = conv(nn, co[:, 0], base[0])
            if side == 'attn':
                q = rope(rms((h @ g['self_attn.q_proj.weight'].T).reshape(NB, QH, HD), g['self_attn.q_norm.weight']), pos)
                kb = rope(rms((h @ g['self_attn.k_proj.weight'].T).reshape(NB, KVH, HD), g['self_attn.k_norm.weight']), pos)
                vb = (h @ g['self_attn.v_proj.weight'].T).reshape(NB, KVH, HD)
                K = np.concatenate([g['kc'][:first], kb]); V = np.concatenate([g['vc'][:first], vb]); o = np.zeros((NB, QH, HD), np.float32)
                for b in range(NB):
                    nk = first + b + 1
                    for hh in range(QH):
                        kv = hh // (QH // KVH); sc = K[:nk, kv] @ q[b, hh] / np.sqrt(HD); sc = np.exp(sc - sc.max()); sc /= sc.sum()
                        o[b, hh] = sc @ V[:nk, kv]
                y = o.reshape(NB, H) @ g['self_attn.o_proj.weight'].T
            else:
                y = (h @ g['mlp.gate_proj.weight'].T); y = y / (1 + np.exp(-y)) * (h @ g['mlp.up_proj.weight'].T); y = y @ g['mlp.down_proj.weight'].T
            x = x + conv(y, co[:, 1], base[1])
    lg = rms(x, fnorm) @ W.T; top = np.argsort(-lg[1:], -1)[:, :4]
    return top[:, 0], top
miss = second = third = 0
ke = kf = same = cnt = 0; pe = [0] * 7; pf = [0] * 7; reach = [0] * 7
for r in rounds:
    pos0, anchor, k, g = r[0], r[1], r[2], r[3:]
    if pos0 > n or pos0 + 8 > len(seq): continue
    truth = seq[pos0 + 1:pos0 + 8]; fp, top = block(pos0, anchor)
    a = 0
    while a < 7 and a < len(g) and g[a] == truth[a]: a += 1
    b = 0
    while b < 7 and int(fp[b]) == truth[b]: b += 1
    if b < 7: miss += 1; second += int(top[b, 1]) == truth[b]; third += truth[b] in (int(top[b, 2]), int(top[b, 3]))
    ke += a; kf += b; cnt += 1; same += sum(int(fp[i]) == g[i] for i in range(min(7, len(g))))
    for i in range(min(7, len(g))): pe[i] += g[i] == truth[i]; pf[i] += int(fp[i]) == truth[i]
print('rounds scored: %d' % cnt)
print('held a round, engine tiles: %.3f   float: %.3f   the two agree on %.1f %% of the guesses' % (ke / cnt, kf / cnt, 100.0 * same / (7 * cnt)))
print('right at offset 1..7, engine:', ' '.join('%.3f' % (v / cnt) for v in pe))
print('right at offset 1..7, float :', ' '.join('%.3f' % (v / cnt) for v in pf))
print('where the float block first goes wrong (%d rounds): the second candidate was the token %.1f %% of the time, the third or fourth %.1f %%' % (miss, 100.0 * second / max(1, miss), 100.0 * third / max(1, miss)))
