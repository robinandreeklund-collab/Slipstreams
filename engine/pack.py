"""Packs a Qwen3.5 MLX 4-bit model (2B, 9B, ...) into the engine's weight stream.

Layout:
- Tensors are stored in the order a decode step reads them (layers 0..23, then embedding/head).
- Projections that share an input are merged into one matrix (qkv+z+a+b, q+k+v, gate+up): one kernel, one read.
- Quantized matrices are stored transposed: words [K/8][N], scale/bias [K/64][N] (bf16 bits), so that
  the threads of a warp (one thread per output row) read adjacent addresses.
- Every tensor starts on a 256-byte boundary.

  python engine/pack.py <model dir> <out dir>
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
from qwen35_ref import HEAD_PRE, PRE, Checkpoint, Dims  # noqa: E402

ALIGN = 256


def main(model_dir, out_dir):
    ck = Checkpoint(model_dir)
    d = Dims(model_dir)
    os.makedirs(out_dir, exist_ok=True)
    blob = open(os.path.join(out_dir, "weights.bin"), "wb")
    manifest = []

    def put(name, arr):
        pad = (-blob.tell()) % ALIGN
        blob.write(b"\0" * pad)
        data = np.ascontiguousarray(arr).tobytes()
        manifest.append((name, blob.tell(), len(data)))
        blob.write(data)

    def bits(name, pre=PRE):
        return np.frombuffer(ck.read(pre + name), dtype=np.uint16).reshape(ck.h[pre + name]["shape"])

    def qmat(name, parts, pre=PRE):
        w = np.concatenate([ck.raw(p + ".weight", pre) for p in parts], axis=0)      # [N, K/8] u32
        s = np.concatenate([bits(p + ".scales", pre) for p in parts], axis=0)        # [N, K/64] bf16 bits
        b = np.concatenate([bits(p + ".biases", pre) for p in parts], axis=0)
        put(name + ".W", w.T)
        put(name + ".S", s.T)
        put(name + ".B", b.T)
        return w.shape[0]

    def f32(name, src):
        put(name, ck.raw(src).astype(np.float32))

    for i in range(d.LAYERS):
        p = f"layers.{i}."
        f32(f"L{i}.in_norm", p + "input_layernorm.weight")
        if (PRE + p + "linear_attn.A_log") in ck.h:
            a = p + "linear_attn."
            n = qmat(f"L{i}.in", [a + "in_proj_qkv", a + "in_proj_z", a + "in_proj_a", a + "in_proj_b"])
            assert n == d.CONV + d.VH * d.LD + 2 * d.VH
            put(f"L{i}.convw", ck.raw(a + "conv1d.weight").reshape(d.CONV, 4).astype(np.float32))
            f32(f"L{i}.a_log", a + "A_log")
            f32(f"L{i}.dt_bias", a + "dt_bias")
            f32(f"L{i}.gnorm", a + "norm.weight")
            qmat(f"L{i}.out", [a + "out_proj"])
        else:
            a = p + "self_attn."
            n = qmat(f"L{i}.qkv", [a + "q_proj", a + "k_proj", a + "v_proj"])
            assert n == (2 * d.QH + 2 * d.KVH) * d.HD
            f32(f"L{i}.q_norm", a + "q_norm.weight")
            f32(f"L{i}.k_norm", a + "k_norm.weight")
            qmat(f"L{i}.o", [a + "o_proj"])
        f32(f"L{i}.post_norm", p + "post_attention_layernorm.weight")
        qmat(f"L{i}.gu", [p + "mlp.gate_proj", p + "mlp.up_proj"])
        qmat(f"L{i}.down", [p + "mlp.down_proj"])
    f32("norm", "norm.weight")
    qmat("embed", ["embed_tokens"])
    untied = (HEAD_PRE + "lm_head.weight") in ck.h
    if untied:                                       # output head of its own (9B); otherwise the engine uses "embed"
        qmat("head", ["lm_head"], HEAD_PRE)
    total = blob.tell()
    blob.close()
    with open(os.path.join(out_dir, "dims.txt"), "w") as f:      # the -D flags the engine is built with for this model
        f.write(f"-DM_H={d.H} -DM_LAYERS={d.LAYERS} -DM_INTER={d.INTER} -DM_KH={d.KH} -DM_VH={d.VH} -DM_QH={d.QH} -DM_KVH={d.KVH}{" -DM_UNTIED_HEAD=1" if untied else ""}\n")
    with open(os.path.join(out_dir, "manifest.txt"), "w") as f:
        for name, off, size in manifest:
            f.write(f"{name} {off} {size}\n")
    print(f"{len(manifest)} tensors, {total / 1e6:.1f} MB -> {out_dir}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
