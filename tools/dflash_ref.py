"""A float reference of the DFlash2 drafter in numpy, for checking the engine's drafter stage by stage.

    python -I tools/dflash_ref.py <drafter model.safetensors> <dump dir> [<target dir with safetensors, for the head>]

The dump dir is what the engine writes with D_DUMP=<dir>: the target's taps a launch, the embedded block, the hidden
after every layer and the final normed hidden. The forward here follows the published reference implementation:
context keys and values from hidden_norm(fc(taps)) at every context position, a causal block of the anchor and
masks after it, a two-tap grouped convolution before and after each sublayer."""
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

H, HD, QH, KVH, EPS, THETA, G = 2048, 128, 16, 2, 1e-6, 1e7, 16
def rms(x, w): return x * (1.0 / np.sqrt((x * x).mean(-1, keepdims=True) + EPS)) * w
def rope(x, pos):                       # x [n, heads, HD], neox: halves
    f = THETA ** (-2.0 * np.arange(HD // 2) / HD); a = pos[:, None, None] * f
    c, s = np.cos(a), np.sin(a); x0, x1 = x[..., :HD // 2], x[..., HD // 2:]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], -1).astype(np.float32)
def conv(x, delta, base):               # x [n, H], delta [n, taps, groups], base [taps, H]
    k = base[None].reshape(1, 2, H // G, G) + delta[..., None]
    xb = x.reshape(-1, H // G, G); out = k[:, 0] * xb
    out[1:] += k[1:, 1] * xb[:-1]
    return out.reshape(-1, H)
NOCONV = bool(os.environ.get('D_CONV_OFF'))
def cos(a, b): return float((a * b).sum() / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

d = st_open(sys.argv[1]); dump = sys.argv[2]
def ld(n, shape): return np.fromfile(os.path.join(dump, n), np.float32).reshape(shape)
taps = {}
for p in glob.glob(os.path.join(dump, 'taps_*.bin')):
    pos0, ncols, B = map(int, os.path.basename(p)[5:-4].split('_'))
    t = np.fromfile(p, np.float32).reshape(5, B, H)
    for c in range(ncols): taps[pos0 + c] = t[:, c].reshape(-1)
nctx = 0
while nctx in taps: nctx += 1
emb = ld('emb.bin', (8, H))
if not os.path.exists(os.path.join(dump, 'final.bin')): raise SystemExit('no final.bin')
# the context a propose saw is the positions below the first block; later absorbs wrote taps too
first = int(open(os.path.join(dump, 'nctx.txt')).read()) if os.path.exists(os.path.join(dump, 'nctx.txt')) else nctx
feats = np.stack([taps[i] for i in range(first)])
print('context positions', first, ' tap rms a tap:', ' '.join('%.3f' % np.sqrt((feats[:, t * H:(t + 1) * H] ** 2).mean()) for t in range(5)))
hctx = rms(feats @ st_get(d, 'fc.weight').T, st_get(d, 'hidden_norm.weight'))
if os.path.exists(os.path.join(dump, 'ht_0.bin')):
    print('fused context, engine against float: cosine a position', ' '.join('%.3f' % cos(ld('ht_0.bin', (8, H))[i], hctx[i]) for i in range(min(8, first))))
def cmp(label, n, v):
    if os.path.exists(os.path.join(dump, n)): e = ld(n, v.shape); print(label, ' '.join('%.3f' % cos(e[b], v[b]) for b in range(8)), ' rms %.3f/%.3f' % (np.sqrt((e**2).mean()), np.sqrt((v**2).mean())))
x = emb.copy(); pos = first + np.arange(8).astype(np.float32); cpos = np.arange(first).astype(np.float32)
for i in range(5):
    L = 'layers.%d.' % i; g = lambda n: st_get(d, L + n)
    for side in ('attn', 'mlp'):
        n = rms(x, g('input_layernorm.weight' if side == 'attn' else 'post_attention_layernorm.weight'))
        cv = 'attention_conv.' if side == 'attn' else 'mlp_conv.'
        base = g(cv + 'base_kernel'); co = (n @ g(cv + 'kernel_projection.weight').T).reshape(8, 2, 2, H // G)
        h = n if NOCONV else conv(n, co[:, 0], base[0])
        if side == 'attn': cmp('  attn input %d' % i, 'ain_%d.bin' % i, h)
        if side == 'attn':
            q = rope(rms((h @ g('self_attn.q_proj.weight').T).reshape(8, QH, HD), g('self_attn.q_norm.weight')), pos)
            kb = rope(rms((h @ g('self_attn.k_proj.weight').T).reshape(8, KVH, HD), g('self_attn.k_norm.weight')), pos)
            vb = (h @ g('self_attn.v_proj.weight').T).reshape(8, KVH, HD)
            kc = rope(rms((hctx @ g('self_attn.k_proj.weight').T).reshape(first, KVH, HD), g('self_attn.k_norm.weight')), cpos)
            vc = (hctx @ g('self_attn.v_proj.weight').T).reshape(first, KVH, HD)
            K = np.concatenate([kc, kb]); V = np.concatenate([vc, vb]); o = np.zeros((8, QH, HD), np.float32)
            for b in range(8):
                nk = first + b + 1
                for hh in range(QH):
                    kv = hh // (QH // KVH); sc = K[:nk, kv] @ q[b, hh] / np.sqrt(HD); sc = np.exp(sc - sc.max()); sc /= sc.sum()
                    o[b, hh] = sc @ V[:nk, kv]
            cmp('  heads out  %d' % i, 'att_%d.bin' % i, o.reshape(8, H)); y = o.reshape(8, H) @ g('self_attn.o_proj.weight').T; cmp('  o product  %d' % i, 'o_%d.bin' % i, y)
        else:
            y = (h @ g('mlp.gate_proj.weight').T); y = y / (1 + np.exp(-y)) * (h @ g('mlp.up_proj.weight').T); y = y @ g('mlp.down_proj.weight').T
        x = x + (y if NOCONV else conv(y, co[:, 1], base[1]))
        if side == 'attn': cmp('  after attn %d' % i, 'hm_%d.bin' % i, x)
    e = ld('hd_%d.bin' % i, (8, H))
    print('after layer %d: cosine a position' % i, ' '.join('%.3f' % cos(e[b], x[b]) for b in range(8)))
fin = rms(x, st_get(d, 'norm.weight')); ef = ld('final.bin', (8, H))
print('final          : cosine a position', ' '.join('%.3f' % cos(ef[b], fin[b]) for b in range(8)))
if len(sys.argv) > 3:
    for p in sorted(glob.glob(os.path.join(sys.argv[3], '*.safetensors'))):
        t = st_open(p)
        for name in t[1]:
            if name.endswith('lm_head.weight'):
                W = st_get(t, name); print('float picks :', ' '.join(str(int(v)) for v in (fin @ W.T).argmax(-1)))
                print('engine hidden, float head:', ' '.join(str(int(v)) for v in (ef @ W.T).argmax(-1)))
