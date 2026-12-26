"""Packs Qwen4-35B-A3B (bf16 / fp32 safetensors) for the engine: trellis-coded tiles for every matrix product
(engine/qformat.py, the kernel k_mmq) and one small file with everything else.

  python engine/pack_q4.py <model dir> <packed dir> <tag> [codes] [--beam 64] [--only dense|tiles] [--layers n]

<tag> names the tile file; codes is e.g. "t4,egu=t3p5,head=t3" (default code, then exceptions by matrix name or the
part of the name after the last dot); without it the tag is the code. No calibration data: every weight is rounded
towards the original. The tile file is written matrix by matrix and a rerun continues after the last complete one.

Matrices, in the engine's row order (N rows in sets of 16, K columns in tiles of 512). Matrices that read the same
vector share one sign vector, so the engine rotates and rounds that vector once.

  L<i>.a.mix   [R + 16][4H]   attention-side residual gate: input_mix_weight_down, then block_inject (4 rows), 12 zero rows
  L<i>.m.mix                  the same for the MLP side;  mixer.mix [R][4H]: the final mixer (no inject)
  L<i>.in      Gated DeltaNet: in_proj_qkv, z, a, b          L<i>.out  [H][2H]
  L<i>.qkv     attention: q_proj (query and gate per head), k_proj, v_proj, indexer.index_qk_proj      L<i>.o  [H][2H]
  L<i>.sgu     shared expert, rows 2j = gate j, 2j + 1 = up j;   L<i>.sdown [H][I]
  L<i>.egu     [E * 2I][H]  expert e is rows e * 2I .., woven like sgu (signs shared with sgu)
  L<i>.edown   [E * H][I]   expert e is rows e * H ..          (signs shared with sdown)
  ple.kv       [5H][H]      key_proj, then value_proj of the n-gram layer
  head         [V][H]

q4-dense.bin / q4-dense.txt (name, offset, bytes; f32 unless noted). Norm scales are stored as 1 + weight.
  embed (bf16 [V][H]); per layer: a.hcn, m.hcn [4H]; a.mixu, m.mixu (bf16 [4H][R]); convw [C][4], a_log, dt_bias, gnorm;
  q_norm, k_norm, iq_norm, ik_norm; router [E][H], sgate [H]; mixer.hcn, mixer.mixu;
  ple.nkey, ple.nquery, ple.nconv [4H], ple.convw [4H][kernel], ple.mult, ple.sizes, ple.offs (int64).
ngram.txt: the n-gram table stays where it is; one line per shard: file, byte offset, rows, values per row, type.
dims.txt: the -D flags the engine is built with for this model.
"""
import argparse
import json
import os
import struct
import subprocess
import sys
import tempfile
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qformat as qf  # noqa: E402

ENC = os.path.join(HERE, "..", "tools", "trellis_enc.exe")
ALIGN = 256
P = "model.language_model."


class Checkpoint:
    """The tensors of a sharded safetensors checkpoint, memory-mapped read-only."""

    def __init__(self, d):
        self.d, self.info, self.maps = d, {}, {}
        for name, fn in json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"].items():
            self.info[name] = fn
        self.heads = {}

    def entry(self, name):
        fn = self.info[name]
        if fn not in self.heads:
            with open(os.path.join(self.d, fn), "rb") as f:
                n = struct.unpack("<Q", f.read(8))[0]
                self.heads[fn] = (json.loads(f.read(n)), 8 + n)
                self.maps[fn] = np.memmap(os.path.join(self.d, fn), dtype=np.uint8, mode="r")
        head, base = self.heads[fn]
        e = head[name]
        return fn, base + e["data_offsets"][0], e["dtype"], e["shape"]

    def has(self, name):
        return name in self.info

    def raw(self, name):
        """The stored values (bf16 as uint16), shaped."""
        fn, off, dt, shape = self.entry(name)
        t = {"BF16": np.uint16, "F32": np.float32, "F16": np.float16, "I64": np.int64}[dt]
        n = int(np.prod(shape)) * np.dtype(t).itemsize
        return self.maps[fn][off:off + n].view(t).reshape(shape), dt

    def f32(self, name):
        return to_f32(*self.raw(name))


def to_f32(a, dt):
    if dt == "BF16":
        return (np.asarray(a).astype(np.uint32) << 16).view(np.float32)
    return np.asarray(a, dtype=np.float32)


def bf16_bits(a):
    """float32 -> bf16 bits, round to nearest even (what a bf16 checkpoint already holds is returned unchanged)."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


class Rows:
    """A matrix as a list of segments read on demand: (rows, fn(r0, r1) -> float32 [r1 - r0][K])."""

    def __init__(self, k, unit=16):
        self.k, self.unit, self.seg, self.n = k, unit, [], 0

    def add(self, n, fn):
        self.seg.append((self.n, n, fn))
        self.n += n
        return self

    def tensor(self, ck, name):
        a, dt = ck.raw(name)
        assert a.ndim == 2 and a.shape[1] == self.k, (name, a.shape)
        return self.add(a.shape[0], lambda r0, r1: to_f32(a[r0:r1], dt))

    def zeros(self, n):
        return self.add(n, lambda r0, r1: np.zeros((r1 - r0, self.k), np.float32))

    def get(self, r0, r1):
        out = [fn(max(r0, s) - s, min(r1, s + n) - s) for s, n, fn in self.seg if s < r1 and s + n > r0]
        return np.ascontiguousarray(np.concatenate(out, axis=0))


def woven(gate, up):
    """Rows 2j = gate j, 2j + 1 = up j."""
    return np.ascontiguousarray(np.stack([gate, up], axis=1).reshape(2 * len(gate), -1))


def matrices(ck, cfg, layers):
    """(engine name, name the sign vector is drawn from, Rows) in the order the engine reads them."""
    H, HC, E, I = cfg["hidden_size"], cfg["hc_count"], cfg["num_experts"], cfg["moe_intermediate_size"]
    out = []

    def mix(name, pre, inject=True):
        r = Rows(HC * H).tensor(ck, pre + "input_mix_weight_down.weight")
        if inject:
            r.tensor(ck, pre + "block_inject_weight.weight")
            r.zeros(-r.n % 16)
        out.append((name, name, r))

    for i in range(layers):
        p = P + f"layers.{i}."
        if i == cfg["ple_layer_ids"][0] - 1:
            out.append(("ple.kv", "ple.kv", Rows(H).tensor(ck, p + "ple.key_proj.weight").tensor(ck, p + "ple.value_proj.weight")))
        mix(f"L{i}.a.mix", p + "attn_hyper_connection.")
        if cfg["layer_types"][i] == "linear_attention":
            a = p + "linear_attn."
            r = Rows(H)
            for part in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b"):
                r.tensor(ck, a + part + ".weight")
            out.append((f"L{i}.in", f"L{i}.in", r))
            out.append((f"L{i}.out", f"L{i}.out", Rows(ck.entry(a + "out_proj.weight")[3][1]).tensor(ck, a + "out_proj.weight")))
        else:
            a = p + "self_attn."
            r = Rows(H)
            for part in ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"):
                r.tensor(ck, a + part + ".weight")
            out.append((f"L{i}.qkv", f"L{i}.qkv", r))
            out.append((f"L{i}.o", f"L{i}.o", Rows(ck.entry(a + "o_proj.weight")[3][1]).tensor(ck, a + "o_proj.weight")))
        mix(f"L{i}.m.mix", p + "mlp_hyper_connection.")
        m = p + "mlp."
        sg, sgt = ck.raw(m + "shared_expert.gate_proj.weight")
        su, sut = ck.raw(m + "shared_expert.up_proj.weight")
        SI = sg.shape[0]
        out.append((f"L{i}.sgu", f"L{i}.gu", Rows(H, 2 * SI).add(2 * SI, lambda r0, r1, sg=sg, su=su, sgt=sgt, sut=sut: woven(to_f32(sg, sgt), to_f32(su, sut))[r0:r1])))
        out.append((f"L{i}.sdown", f"L{i}.down", Rows(SI).tensor(ck, m + "shared_expert.down_proj.weight")))
        gu, gut = ck.raw(m + "experts.gate_up_proj")                  # [E][2I][H]: gate rows, then up rows
        dn, dnt = ck.raw(m + "experts.down_proj")                     # [E][H][I]
        assert gu.shape == (E, 2 * I, H) and dn.shape == (E, H, I), (gu.shape, dn.shape)

        def egu(r0, r1, gu=gu, gut=gut):                              # whole experts only (Rows.unit)
            w = to_f32(gu[r0 // (2 * I):r1 // (2 * I)], gut)
            return np.ascontiguousarray(w.reshape(-1, 2, I, H).transpose(0, 2, 1, 3).reshape(-1, H))

        out.append((f"L{i}.egu", f"L{i}.gu", Rows(H, 2 * I).add(E * 2 * I, egu)))
        out.append((f"L{i}.edown", f"L{i}.down", Rows(I, H).add(E * H, lambda r0, r1, dn=dn, dnt=dnt: to_f32(dn[r0 // H:r1 // H], dnt).reshape(-1, I))))
    if layers == cfg["num_hidden_layers"]:
        mix("mixer.mix", P + "hyper_connection_mixer.", inject=False)
        out.append(("head", "head", Rows(H).tensor(ck, "lm_head.weight")))
    return out


def dense(ck, cfg, out_dir, model_dir):
    H, HC, L = cfg["hidden_size"], cfg["hc_count"], cfg["num_hidden_layers"]
    blob = open(os.path.join(out_dir, "q4-dense.bin"), "wb")
    manifest = []

    def put(name, arr):
        blob.write(b"\0" * ((-blob.tell()) % ALIGN))
        data = np.ascontiguousarray(arr).tobytes()
        manifest.append((name, blob.tell(), len(data)))
        blob.write(data)

    def f32(name, src, one=False):
        put(name, ck.f32(src) + np.float32(1.0) if one else ck.f32(src))

    def bf16(name, src):
        a, dt = ck.raw(src)
        put(name, a if dt == "BF16" else bf16_bits(to_f32(a, dt)))

    def hyper(name, pre):
        f32(name + "hcn", pre + "hc_norm.weight", one=True)
        bf16(name + "mixu", pre + "input_mix_weight_up.weight")

    bf16("embed", P + "embed_tokens.weight")
    for i in range(L):
        p = P + f"layers.{i}."
        hyper(f"L{i}.a.", p + "attn_hyper_connection.")
        hyper(f"L{i}.m.", p + "mlp_hyper_connection.")
        if cfg["layer_types"][i] == "linear_attention":
            a = p + "linear_attn."
            cw = ck.f32(a + "conv1d.weight")
            put(f"L{i}.convw", cw.reshape(cw.shape[0], cw.shape[-1]))
            f32(f"L{i}.a_log", a + "A_log")
            f32(f"L{i}.dt_bias", a + "dt_bias")
            f32(f"L{i}.gnorm", a + "norm.weight")
        else:
            a = p + "self_attn."
            f32(f"L{i}.q_norm", a + "q_norm.weight", one=True)
            f32(f"L{i}.k_norm", a + "k_norm.weight", one=True)
            f32(f"L{i}.iq_norm", a + "indexer.q_layernorm.weight", one=True)
            f32(f"L{i}.ik_norm", a + "indexer.k_layernorm.weight", one=True)
        f32(f"L{i}.router", p + "mlp.gate.weight")
        f32(f"L{i}.sgate", p + "mlp.shared_expert_gate.weight")
    hyper("mixer.", P + "hyper_connection_mixer.")
    assert len(cfg["ple_layer_ids"]) == 1
    p = P + f"layers.{cfg['ple_layer_ids'][0] - 1}.ple."
    for name, src in (("ple.nkey", "norm_key"), ("ple.nquery", "norm_query"), ("ple.nconv", "norm_conv")):
        f32(name, p + src + ".weight", one=True)
    cw = ck.f32(p + "conv1d.weight")
    put("ple.convw", cw.reshape(cw.shape[0], cw.shape[-1]))
    for name, src in (("ple.mult", "layer_multipliers"), ("ple.sizes", "ngram_heads_vocab_sizes"), ("ple.offs", "ngram_heads_offsets")):
        put(name, np.asarray(ck.raw(p + "ple_embedding." + src)[0], np.int64))
    total = blob.tell()
    blob.close()
    with open(os.path.join(out_dir, "q4-dense.txt"), "w") as f:
        for name, off, size in manifest:
            f.write(f"{name} {off} {size}\n")
    rows = 0
    with open(os.path.join(out_dir, "ngram.txt"), "w") as f:
        n = 0
        while ck.has(p + f"ple_embedding.ngram_embedding.shard_{n}.weight"):
            fn, off, dt, shape = ck.entry(p + f"ple_embedding.ngram_embedding.shard_{n}.weight")
            f.write(f"{os.path.abspath(os.path.join(model_dir, fn))}|{off}|{shape[0]}|{shape[1]}|{dt}\n")
            rows += shape[0]
            n += 1
    c = cfg
    eos = c["eos_token_id"][0] if isinstance(c["eos_token_id"], list) else c["eos_token_id"]
    flags = dict(Q4_H=H, Q4_HC=HC, Q4_R=c["hc_lowrank"], Q4_LAYERS=L, Q4_V=c["vocab_size"], Q4_EOS=eos,
                 Q4_KH=c["linear_num_key_heads"], Q4_VH=c["linear_num_value_heads"], Q4_LD=c["linear_key_head_dim"],
                 Q4_QH=c["num_attention_heads"], Q4_KVH=c["num_key_value_heads"], Q4_HD=c["head_dim"],
                 Q4_ROT=int(c["head_dim"] * c["rope_parameters"]["partial_rotary_factor"]), Q4_IH=c["indexer_n_heads"], Q4_ID=c["indexer_head_dim"],
                 Q4_BUDGET=c["indexer_budget"], Q4_RATIO=c["indexer_compress_ratio"],
                 Q4_E=c["num_experts"], Q4_TOPK=c["num_experts_per_tok"], Q4_I=c["moe_intermediate_size"], Q4_SI=c["shared_expert_intermediate_size"],
                 Q4_PLE_LAYER=c["ple_layer_ids"][0] - 1, Q4_NGRAM=c["ngram_size"], Q4_HEADS=c["heads_per_ngram"], Q4_PLE_K=c["ple_conv_kernel_size"],
                 Q4_NGRAM_ROWS=rows)
    assert c["linear_key_head_dim"] == c["linear_value_head_dim"] and c["indexer_kv_heads"] == 1 and c["linear_conv_kernel_dim"] == 4
    assert all(t == ("full_attention" if i % 4 == 3 else "linear_attention") for i, t in enumerate(c["layer_types"]))
    with open(os.path.join(out_dir, "dims.txt"), "w") as f:
        f.write(" ".join(f"-D{k}={v}" for k, v in flags.items()) + f" -DQ4_THETA={float(c['rope_parameters']['rope_theta'])!r} -DQ4_EPS={float(c['rms_norm_eps'])!r}\n")
    print(f"dense: {len(manifest)} tensors, {total / 1e6:.1f} MB; n-gram table {rows} rows in {n} shards", flush=True)


def encode(code, tg, beam, tmp):
    """Targets [tiles, 64, 4] (wanted value per weight) -> chunks [tiles, 64] uint16."""
    a, b = os.path.join(tmp, "t.f32"), os.path.join(tmp, "c.u16")
    np.ascontiguousarray(tg, np.float32).tofile(a)
    env = dict(os.environ)
    cuda = env.get("CUDA_PATH", "")
    env["PATH"] = cuda + r"\bin\x64;" + cuda + r"\bin;" + env["PATH"]
    r = subprocess.run([ENC, str(qf.CODES[code][0]), str(beam), "4", a, b], capture_output=True, text=True, env=env)
    if r.returncode != 0 or not os.path.exists(b):
        sys.exit(f"trellis_enc failed: {r.stdout[-300:]} {r.stderr[-300:]}")
    ch = np.fromfile(b, np.uint16).reshape(-1, 64)
    os.remove(b)
    return ch


def tiles(ck, cfg, out_dir, tag, spec, beam, layers):
    special = dict(e.split("=") for e in spec[1:])

    def code_for(name):
        for key in (name, name.rsplit(".", 1)[-1]):
            if key in special:
                return special[key]
        return spec[0]

    mpath, bpath = os.path.join(out_dir, f"q-{tag}.txt"), os.path.join(out_dir, f"q-{tag}.bin")
    done, end = set(), 0
    if os.path.exists(mpath) and os.path.exists(bpath):            # continue after the last complete matrix
        lines = [l.split() for l in open(mpath)]
        keep = len(lines) // 3 * 3
        for name, off, size in lines[:keep]:
            done.add(name.rsplit(".", 1)[0])
            end = max(end, int(off) + int(size))
        with open(mpath, "w") as f:
            f.writelines(" ".join(l) + "\n" for l in lines[:keep])
    blob = open(bpath, "r+b" if done else "wb")
    blob.truncate(end)
    blob.seek(end)
    man = open(mpath, "a")

    def put(name, arr):
        blob.write(b"\0" * ((-blob.tell()) % ALIGN))
        data = np.ascontiguousarray(arr).tobytes()
        man.write(f"{name} {blob.tell()} {len(data)}\n")
        blob.write(data)

    t0 = time.time()
    tot_e = tot_w = 0.0
    with tempfile.TemporaryDirectory() as tmp:
        for name, sign_name, rows in matrices(ck, cfg, layers):
            if name in done:
                continue
            n, k = rows.n, rows.k
            code = code_for(name)
            centre, unit = qf.CODES[code][4:6]
            assert n % 16 == 0 and k % 512 == 0 and rows.unit % 16 == 0, (name, n, k)
            block = qf.block_of(k)
            sg = np.random.default_rng(zlib.crc32(sign_name.encode())).choice(np.array([-1.0, 1.0], np.float32), k)
            words, rs = [], []
            err = en = 0.0
            step = max(rows.unit, (1 << 25) // k // rows.unit * rows.unit)      # rows per pass: about 32 M weights
            for r0 in range(0, n, step):
                wt = qf.fwht(rows.get(r0, min(n, r0 + step)) * sg[None, :], block) * np.float32(1.0 / np.sqrt(block))
                s = np.sqrt((wt.astype(np.float64) ** 2).mean(axis=1)).astype(np.float32)
                s = np.where(s == 0, np.float32(2.0 ** -14), s)
                tg = qf.to_steps(wt / (s[:, None] * np.float32(unit)) + np.float32(centre))
                ch = encode(code, tg, beam, tmp)
                c = qf.coarse_values(code, ch).astype(np.float32)
                f = np.clip(np.rint((tg - c) / 4.0), 0, 3) if qf.FINE[code] else np.zeros_like(c)
                wd = qf.pack_words(code, ch, f.astype(np.uint8))
                q = qf.unpack_words(code, wd)                             # what the engine will see
                assert np.array_equal(q, c + 4.0 * f), name
                d = (qf.from_steps(q, *wt.shape) - np.float32(centre)) * (s[:, None] * np.float32(unit)) - wt
                err += float((d.astype(np.float64) ** 2).sum())
                en += float((wt.astype(np.float64) ** 2).sum())
                words.append(qf.tile_bytes(wd))
                rs.append(s * np.float32(unit / np.sqrt(block)))
            put(name + ".Q", np.concatenate(words, axis=0))
            put(name + ".R", np.concatenate(rs))
            put(name + ".G", sg)
            blob.flush()
            man.flush()
            os.fsync(blob.fileno())
            os.fsync(man.fileno())
            tot_e += err
            tot_w += en
            print(f"{name:<12} {code:<5} [{n:>7} x {k:>5}] error {100 * err / max(en, 1e-30):.3f} %   {time.time() - t0:7.0f} s", flush=True)
    total = blob.tell()
    blob.close()
    man.close()
    if tot_w:
        print(f"{total / 1e6:.1f} MB, relative squared weight error of this run {100 * tot_e / tot_w:.3f} %", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("tag")
    ap.add_argument("codes", nargs="?")
    ap.add_argument("--beam", type=int, default=64)
    ap.add_argument("--only", choices=["dense", "tiles"])
    ap.add_argument("--layers", type=int)
    a = ap.parse_args()
    cfg = json.load(open(os.path.join(a.model, "config.json")))["text_config"]
    ck = Checkpoint(a.model)
    os.makedirs(a.out, exist_ok=True)
    if a.only != "tiles":
        dense(ck, cfg, a.out, a.model)
    if a.only != "dense":
        tiles(ck, cfg, a.out, a.tag, (a.codes or a.tag).split(","), a.beam, a.layers or cfg["num_hidden_layers"])


if __name__ == "__main__":
    main()
