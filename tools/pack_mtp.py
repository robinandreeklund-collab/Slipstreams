"""Packs the draft head (mtp.*) of a Qwen3.5 float checkpoint for the engine: <out dir>/mtp.bin and mtp.txt.

The matrices are quantized the way an MLX 4-bit file is (16 levels between the smallest and the largest weight of
every 64 inputs of a row, scale and bias in bf16), in the layout of engine/pack.py: words [K/8][N], scale and bias
[K/64][N], every tensor on a 256-byte boundary. The gate and up projections are stored interleaved (row 2i = gate i,
row 2i + 1 = up i), which is what the engine does to a layer's gate+up matrix when it loads it. Norm weights are
stored as the factor (the float file holds the factor minus one).

  python -I tools/pack_mtp.py <float model dir> <out dir>
"""
import json, os, struct, sys
import numpy as np

src, out = sys.argv[1], sys.argv[2]
fh = open(os.path.join(src, "model.safetensors"), "rb")
n = struct.unpack("<Q", fh.read(8))[0]
hdr = json.loads(fh.read(n)); base = 8 + n

def raw(key):
    e = hdr[key]; a, b = e["data_offsets"]; fh.seek(base + a); buf = fh.read(b - a)
    if e["dtype"] == "BF16": v = (np.frombuffer(buf, np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif e["dtype"] == "F16": v = np.frombuffer(buf, np.float16).astype(np.float32)
    else: v = np.frombuffer(buf, np.float32)
    return v.reshape(e["shape"])

def bf16(x):                                                 # float32 -> bf16 bits, round to nearest even
    u = np.ascontiguousarray(x, np.float32).view(np.uint32).astype(np.uint64)
    return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16).astype(np.uint16)

def unbf16(b): return (b.astype(np.uint32) << 16).view(np.float32)

blob = open(os.path.join(out, "mtp.bin"), "wb"); manifest = []
def put(name, arr):
    blob.write(b"\0" * ((-blob.tell()) % 256))
    data = np.ascontiguousarray(arr).tobytes(); manifest.append((name, blob.tell(), len(data))); blob.write(data)

def qmat(name, w):
    N, K = w.shape; g = w.reshape(N, K // 64, 64)
    lo, hi = g.min(-1), g.max(-1)
    sb, bb = bf16((hi - lo) / 15.0), bf16(lo)
    s, b = unbf16(sb), unbf16(bb)
    code = np.clip(np.rint((g - b[..., None]) / np.where(s == 0, 1, s)[..., None]), 0, 15).astype(np.uint32)
    err = np.sqrt(((code * s[..., None] + b[..., None] - g) ** 2).sum() / (g ** 2).sum())
    words = (code.reshape(N, K // 8, 8) << (4 * np.arange(8, dtype=np.uint32))).sum(-1, dtype=np.uint32)
    put(name + ".W", words.T); put(name + ".S", sb.T); put(name + ".B", bb.T)
    print(f"{name:8s} {N:6d} x {K:5d}  relative error {err:.4f}")

L = "mtp.layers.0."
qmat("M.fc", raw("mtp.fc.weight"))
qmat("M.qkv", np.concatenate([raw(L + f"self_attn.{p}_proj.weight") for p in "qkv"], 0))
qmat("M.o", raw(L + "self_attn.o_proj.weight"))
gate, up = raw(L + "mlp.gate_proj.weight"), raw(L + "mlp.up_proj.weight")
gu = np.empty((2 * gate.shape[0], gate.shape[1]), np.float32); gu[0::2] = gate; gu[1::2] = up
qmat("M.gu", gu)
qmat("M.down", raw(L + "mlp.down_proj.weight"))
for name, key in (("M.in_norm", L + "input_layernorm.weight"), ("M.post_norm", L + "post_attention_layernorm.weight"),
                  ("M.q_norm", L + "self_attn.q_norm.weight"), ("M.k_norm", L + "self_attn.k_norm.weight"),
                  ("M.ne", "mtp.pre_fc_norm_embedding.weight"), ("M.nh", "mtp.pre_fc_norm_hidden.weight"), ("M.norm", "mtp.norm.weight")):
    put(name, (raw(key) + 1.0).astype(np.float32))
total = blob.tell(); blob.close()
with open(os.path.join(out, "mtp.txt"), "w") as f:
    for name, off, size in manifest: f.write(f"{name} {off} {size}\n")
print(f"{len(manifest)} tensors, {total / 1e6:.1f} MB -> {out}")
