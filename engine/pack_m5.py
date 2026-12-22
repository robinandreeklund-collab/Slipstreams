"""Packs Mistral 5 Nano (95B parameters, mixture of experts) for the engine, with the release's own numbers.

  python -I engine/pack_m5.py <release dir> <packed dir> [--threads 2] [--low-priority] [--dry-run] [--fresh] [--recheck]

Nothing is re-coded in this version: every value the engine multiplies with is exactly the value the reference
(tools/m5_ref.py) multiplies with.

  FP8 linears   (those with a `qscale_weight`): the release stores a BF16 weight and one power-of-two scale per output
                row and 32 input columns, and the weight is rounded at load: q = E4M3(clamp(W / scale, +-448)), nearest,
                ties to even. That rounding is done here, with the reference's own function, and stored as one E4M3
                byte per weight plus one E8M0 byte per scale (value 2^(byte - 127)):  W = e4m3(byte) * 2^(scale - 127).
  BF16 matrices stay BF16 bit patterns (embedding, output head, every GDP linear, router, latent projections ...).
  Vectors       (norm weights and biases, residual logits, A_log, dt_bias, router biases) and the convolution weights
                are float32; widening BF16 to float32 is exact.
  Routed experts (MXFP4, 49.6 GB of the release's 63 GB) are NOT copied. The pack holds a table that points into the
                release's shards: for every expert the file, byte offset and length of its four tensors (w1 codes,
                w1 scales, w2 codes, w2 scales), taken from the safetensors headers. The engine maps the shards and
                reads an expert in place. Every shard is recorded with its size and the CRC-32 and SHA-256 of its
                header (the first 8 + n bytes), so a different file under the same name is refused.
  Vision tensors are skipped and listed.

Files written to <packed dir>:

  m5.bin        everything except the routed experts, see below
  m5.txt        one line per finished blob: name kind rows cols offset length crc32. It is the restart journal: a
                rerun skips what is listed (--recheck reads those blobs back and compares the CRC first)
  m5-dims.txt   the model's sizes as -D flags, as the other packers write them

m5.bin, little-endian. Every section and every blob starts at a multiple of 4096 bytes; the gaps are zero.

  header, 4096 bytes at offset 0
     0  char[8]  "SLIPM5\\0\\0"
     8  u32      version (1)                  12  u32  alignment (4096)
    16  u32      1 when every blob is written, 0 while the packer is still at work
    20  u32      number of tensor records     24  u64  offset of the tensor records      32  u64  their bytes
    40  u32      number of shards             44  u32  number of expert layers           48  u32  number of experts, all layers
    56  u64      offset of the shard records  64  u64  offset of the expert-layer records
    72  u64      offset of the expert records 80  u64  offset of the config (JSON, UTF-8) 88  u64  its bytes
    96  u64      offset of the first blob    104  u64  size of the file
   112  u8[32]   SHA-256 of the records and the config as planned (CRC fields zero): the same release gives the same plan

  tensor record, 128 bytes, in the order the forward pass uses the tensors
     0  char[80] name: the release's tensor name, zero padded
    80  u16      kind: 1 BF16 bit patterns (u16), 2 float32, 3 E4M3 bytes of an FP8 linear, 4 E8M0 scale bytes
    82  u16      dimensions (1 or 2)          84  u32  rows        88  u32  columns (1 for a vector)
    92  i32      block (0 .. 39), -1 for the embedding and the output, -2 for the drafter (mtp_*)
    96  u64      offset in the file          104  u64  bytes      112  u32  CRC-32 of the blob
   An FP8 linear is two records, one after the other: "<linear>.weight" (kind 3, [out][in]) and
   "<linear>.qscale_weight" (kind 4, [out][in / 32]).

  shard record, 128 bytes
     0  char[72] file name inside the release directory
    72  u64      size of the file             80  u64  bytes of its header (8 + n: where the tensor data starts)
    88  u32      CRC-32 of the header         96  u8[32]  SHA-256 of the header

  expert-layer record, 64 bytes, in forward order, the drafter's last
     0  char[24] prefix ("layers.5", "mtp_layers.0")
    24  i32      block (-2 for the drafter)   28  u32  experts     32  u32  hidden width     36  u32  latent width
    40  u32      index of its first expert record                  44  u32  flags: bit 0 = the four tensors of every
                                                                           expert lie back to back in one shard
    48  u64      bytes of one expert (the four tensors together)

  expert record, 64 bytes: four times (u64 offset in the shard file, u32 bytes, u32 shard number), for
     w1 codes [hidden][latent / 2], w1 scales [hidden][latent / 32], w2 codes [latent][hidden / 2],
     w2 scales [latent][hidden / 32].  Two E2M1 codes per byte, the even column in the low nibble; a scale byte is
     the E8M0 factor 2^(byte - 127) of 32 consecutive columns of a row (tools/m5_ref.py mxfp4_decode).

  config: JSON with params.json (without the vision part), the resolved block table (mixer, feed-forward, tensor
     name prefixes, first record and record count of every block), the expert layers, and what was skipped.

A later version that copies the experts into a file of its own (when there is disk for it, or to stop depending on
the release directory) needs no new format: write the four tensors of every expert back to back, each expert at a
multiple of 4096, add that file as one more shard record (header bytes 0), and point the expert records at it. The
engine reads experts through the expert records only, so it would not notice.

The packer works on one tensor at a time in pieces of at most 8 million weights, so it needs well under 2 GB of memory.
tools/check_pack_m5.py compares a pack with the reference's weight store.
"""
import argparse
import hashlib
import json
import os
import shutil
import struct
import sys
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
import torch  # noqa: E402

import m5_ref as m5  # noqa: E402

MAGIC = b"SLIPM5\0\0"
VERSION = 1
ALIGN = 4096
KINDS = {"bf16": 1, "f32": 2, "e4m3": 3, "e8m0": 4}
ITEM = {"bf16": 2, "f32": 4, "e4m3": 1, "e8m0": 1}
TENSOR_REC = struct.Struct("<80sHHIIiQQI12x")
SHARD_REC = struct.Struct("<72sQQI4x32s")
LAYER_REC = struct.Struct("<24siIIIIIQ8x")
EXPERT_REC = struct.Struct("<" + "QII" * 4)
HEADER = struct.Struct("<8sIIIIQQIII4xQQQQQQQ32s")
PIECE = 1 << 23                                            # weights per pass
VISION = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
EXPERT_PARTS = ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")
assert TENSOR_REC.size == 128 and SHARD_REC.size == 128 and LAYER_REC.size == 64 and EXPERT_REC.size == 64 and HEADER.size == 144


def e4m3_table():
    """The value of every E4M3 byte as float32: 1 sign, 4 exponent (bias 7), 3 mantissa bits; exponent 0 is subnormal."""
    t = np.zeros(256, np.float32)
    for b in range(256):
        e, man = (b >> 3) & 15, b & 7
        v = man / 8.0 * 2.0 ** -6 if e == 0 else (1 + man / 8.0) * 2.0 ** (e - 7)
        t[b] = -v if b & 0x80 else v
    return t


E4M3 = e4m3_table()


def e4m3_bytes(q):
    """float32 values that lie on the E4M3 grid (|q| <= 448) -> their bytes. The exponent and the top three mantissa
    bits of the float32 are the byte's own; below 2^-6 the byte counts steps of 2^-9."""
    u = np.ascontiguousarray(q, np.float32).view(np.uint32)
    ex = ((u >> np.uint32(23)) & np.uint32(0xFF)).astype(np.int32) - 120
    normal = (ex.astype(np.uint32) << np.uint32(3)) | ((u >> np.uint32(20)) & np.uint32(7))
    sub = (np.abs(q) * np.float32(512.0)).astype(np.uint32)
    b = (np.where(ex >= 1, normal, sub) | ((u >> np.uint32(24)) & np.uint32(0x80))).astype(np.uint8)
    if not np.array_equal(E4M3[b].view(np.uint32), u):
        raise ValueError("a value is not on the E4M3 grid")
    return b


class Release:
    """The release directory: the reference's weight store plus what the safetensors headers say."""

    def __init__(self, d):
        self.dir = d
        self.store = m5.Store(d)
        self.where = self.store.where

    def has(self, name):
        return name in self.where

    def info(self, name):
        """(file, dtype, shape, offset of the data in the file, bytes)."""
        fname = self.where[name]
        _, base, header = self.store._shard(fname)
        e = header[name]
        return fname, e["dtype"], tuple(e["shape"]), base + e["data_offsets"][0], e["data_offsets"][1] - e["data_offsets"][0]

    def shard(self, fname):
        mm, base, _ = self.store._shard(fname)
        head = mm[:base]
        return dict(name=fname, size=len(mm), header=base, crc=zlib.crc32(head), sha=hashlib.sha256(head).digest())


def scale_bytes(rel, prefix, out, cin):
    """The scales of an FP8 linear as E8M0 bytes [out][cin / 32]."""
    a, dt = rel.store.raw(prefix + ".qscale_weight")
    if tuple(a.shape) != (out, cin // 32) or cin % 32:
        raise ValueError("%s: scales %s do not cover [%d][%d] in blocks of 1 x 32" % (prefix, a.shape, out, cin))
    if dt == "U8":
        b = np.array(a)
    elif dt == "F32":
        u = np.ascontiguousarray(a).view(np.uint32)
        if (u & np.uint32(0x807FFFFF)).any():
            raise ValueError(prefix + ": a scale is not a positive power of two")
        b = (u >> np.uint32(23)).astype(np.uint8)
    else:
        raise ValueError("%s: scales stored as %s" % (prefix, dt))
    if b.min() < 1 or b.max() > 254:
        raise ValueError(prefix + ": a scale is outside the E8M0 range")
    return b


def pieces(rel, rec):
    """The bytes of one blob, a piece at a time."""
    rows, cols = rec["rows"], rec["cols"]
    step = max(1, PIECE // cols)
    if rec["kind"] == "e8m0":
        yield scale_bytes(rel, rec["src"][:-len(".qscale_weight")], rows, cols * 32)
        return
    a, dt = rel.store.raw(rec["src"])
    a = a.reshape(rows, cols)
    if rec["kind"] == "bf16":
        for r in range(0, rows, step):
            yield np.ascontiguousarray(a[r:r + step])
    elif rec["kind"] == "f32":
        for r in range(0, rows, step):
            p = a[r:r + step]
            yield m5.bf16_bits_to_f32(p) if dt == "BF16" else np.ascontiguousarray(p, np.float32)
    else:
        prefix = rec["src"][:-len(".weight")]
        ex = scale_bytes(rel, prefix, rows, cols).astype(np.int32) - 127
        for r in range(0, rows, step):
            w = torch.from_numpy(m5.bf16_bits_to_f32(a[r:r + step]))
            s = torch.from_numpy(np.ldexp(np.float32(1.0), ex[r:r + step]).astype(np.float32)).repeat_interleave(32, 1)
            yield e4m3_bytes(m5.e4m3_round(w / s).numpy())


def make_plan(rel, params):
    """What goes where: the tensor records in forward order, the expert layers and experts, the block table."""
    blocks = m5.parse_pattern(params["hybrid_layer_pattern"], params["dsa"].get("sharing"))
    recs, used, layers, experts = [], set(), [], []
    shards = [rel.shard(fname) for fname in sorted(set(rel.where.values()))]      # every shard, in file-name order
    shard_no = {s["name"]: i for i, s in enumerate(shards)}

    def add(name, block, optional=False, kind=None):
        if not rel.has(name):
            if optional:
                return False
            raise KeyError("the release has no tensor " + name)
        _, dt, shape, _, _ = rel.info(name)
        if len(shape) not in (1, 2) or dt not in ("BF16", "F32"):
            raise ValueError("%s: unexpected %s %s" % (name, dt, shape))
        if kind is None:
            kind = "f32" if dt == "F32" or len(shape) == 1 or name.endswith("_conv1d.weight") else "bf16"
        rows, cols = shape[0], shape[1] if len(shape) == 2 else 1
        recs.append(dict(name=name, src=name, kind=kind, ndim=len(shape), rows=rows, cols=cols, block=block,
                         length=rows * cols * ITEM[kind]))
        used.add(name)
        return True

    def linear(prefix, block, optional=False):
        if rel.has(prefix + ".qscale_weight"):
            add(prefix + ".weight", block, kind="e4m3")
            add(prefix + ".qscale_weight", block, kind="e8m0")
            return True
        return add(prefix + ".weight", block, optional)

    def gdp(a, block):
        for n in ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta"):
            linear(a + n, block)
        for n in ("q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight", "decay.A_log", "decay.dt_bias", "o_norm.weight"):
            add(a + n, block)
        linear(a + "wo", block)

    def sparse(a, block, indexer):
        for n in ("wq", "wk", "wv"):
            linear(a + n, block)
        if indexer:
            i = a + "indexer."
            add(i + "q_input_norm.weight", block)
            add(i + "q_input_norm.bias", block)
            linear(i + "wq_b", block)
            linear(i + "wk", block)
            add(i + "k_norm.weight", block)
            add(i + "k_norm.bias", block)
            linear(i + "weights_proj", block)
        linear(a + "wo", block)

    def moe(pre, block, want):
        """The tensors of a mixture of experts under `pre` (ends with a dot), then its experts into the table."""
        linear(pre + "gate", block)
        add(pre + "router_biases", block, optional=True)
        linear(pre + "routed_expert_down_proj", block)
        add(pre + "routed_expert_norm.weight", block)
        linear(pre + "routed_expert_up_proj", block)
        linear(pre + "shared_experts.w1", block)
        linear(pre + "shared_experts.w2", block)
        n = 0
        while rel.has("%sexperts.%d.w1.weight" % (pre, n)):
            n += 1
        hid, half = rel.info(pre + "experts.0.w1.weight")[2]
        lat = half * 2
        if (n, hid, lat) != want:
            raise ValueError("%s: %d experts of %d x %d, params.json says %s" % (pre, n, hid, lat, want))
        shapes = ((hid, lat // 2), (hid, lat // 32), (lat, hid // 2), (lat, hid // 32))
        first, adjacent = len(experts), True
        for e in range(n):
            parts = []
            for part, shape in zip(EXPERT_PARTS, shapes):
                name = "%sexperts.%d.%s" % (pre, e, part)
                fname, dt, sh, off, nb = rel.info(name)
                if dt != "U8" or sh != shape or nb != shape[0] * shape[1]:
                    raise ValueError("%s: %s %s, expected U8 %s" % (name, dt, sh, shape))
                parts.append((off, nb, shard_no[fname]))
                used.add(name)
            adjacent &= all(parts[i][2] == parts[0][2] and parts[i][0] == parts[i - 1][0] + parts[i - 1][1] for i in range(1, 4))
            experts.append(parts)
        layers.append(dict(prefix=pre[:-1], block=block, experts=n, hidden=hid, latent=lat, first=first, adjacent=adjacent,
                           bytes=sum(s[0] * s[1] for s in shapes)))

    def conn_read(p, block, optional=False):
        return add(p + ".reader.read_logit", block, optional)

    def conn_write(p, block, optional=False):
        add(p + ".writer.write_logit", block, optional)
        add(p + ".writer.discount.retention_logit", block, optional)

    mo = params["moe"]
    want = (mo["num_experts"], mo["expert_hidden_dim"], mo["expert_latent_dim"])
    table = []
    add("tok_embeddings.weight", -1)
    for b, blk in enumerate(blocks):
        first = len(recs)
        m = "layers.%d." % blk["m"]
        f = None
        if blk["ffn"] != "none":                           # a mixture of experts sits under the mixer's index
            probe = "ffn.ffn.w1.weight" if blk["ffn"] == "dense" else "gate.weight"
            f = next(("layers.%d." % i for i in (blk["f"], blk["m"]) if rel.has("layers.%d.%s" % (i, probe))), None)
            if f is None:
                raise KeyError("no feed-forward tensors for sublayer %d" % blk["f"])
        conn_read(m + "attention_connection", b)
        add(m + "attention_norm.weight", b)
        if blk["ffn"] == "moe":                            # read before the mixer writes
            add(f + "shortcut_moe_reader.read_logit", b)
            add(f + "shortcut_moe_pre_norm.weight", b)
        if blk["mixer"] == "gdp":
            gdp(m + "attention.", b)
        else:
            sparse(m + "attention.", b, blk["index"] == "full")
        conn_write(m + "attention_connection", b)
        if f is not None:
            conn_read(f + "ffn_connection", b)
            add(f + "ffn_norm.weight", b)
            if blk["ffn"] == "dense":
                linear(f + "ffn.ffn.w1", b)
                linear(f + "ffn.ffn.w2", b)
            else:
                moe(f, b, want)
            conn_write(f + "ffn_connection", b)
        table.append(dict(block=b, mixer=blk["mixer"], sublayer=blk["m"], indexer=blk["index"], ffn=blk["ffn"], ffn_sublayer=blk["f"],
                          mixer_prefix=m[:-1], ffn_prefix=f[:-1] if f else None, first_record=first, records=len(recs) - first,
                          expert_layer=len(layers) - 1 if blk["ffn"] == "moe" else -1))
    add("wide_residual_readout.read_logit", -1)
    add("norm.weight", -1)
    add("output.weight", -1)
    mtp = None
    if rel.has("mtp_linear.weight"):                       # the drafter: one stream, one sparse block with experts
        first, p = len(recs), "mtp_layers.0."
        add("mtp_norm_e.weight", -2)
        add("mtp_norm_h.weight", -2)
        linear("mtp_linear", -2)
        add(p + "attention_norm.weight", -2)
        add(p + "shortcut_moe_pre_norm.weight", -2, optional=True)
        sparse(p + "attention.", -2, rel.has(p + "attention.indexer.wk.weight"))
        add(p + "ffn_norm.weight", -2)
        n = 0
        while rel.has("%sexperts.%d.w1.weight" % (p, n)):
            n += 1
        hid, half = rel.info(p + "experts.0.w1.weight")[2]
        moe(p, -2, (n, hid, half * 2))
        add("mtp_norm.weight", -2)
        mtp = dict(prefix="mtp_layers.0", first_record=first, records=len(recs) - first, expert_layer=len(layers) - 1)
    rest = sorted(n for n in rel.where if n not in used)
    unknown = [n for n in rest if not n.startswith(VISION)]
    if unknown:
        raise ValueError("%d tensors of the release are neither packed nor known to be skipped, e.g. %s" % (len(unknown), unknown[:5]))
    skipped = dict(tensors=len(rest), bytes=sum(rel.info(n)[4] for n in rest), names=rest)

    config = dict(format=VERSION, model="mistral-5-nano", release_dir=os.path.abspath(rel.dir),
                  params={k: v for k, v in params.items() if k != "vision_encoder"}, blocks=table, mtp=mtp,
                  expert_layers=layers, shards=[s["name"] for s in shards], skipped=skipped)
    cfg = json.dumps(config, indent=1).encode("utf-8")
    up = lambda x: (x + ALIGN - 1) // ALIGN * ALIGN
    lay = dict(index=ALIGN)
    lay["shards"] = up(lay["index"] + len(recs) * TENSOR_REC.size)
    lay["layers"] = up(lay["shards"] + len(shards) * SHARD_REC.size)
    lay["experts"] = up(lay["layers"] + len(layers) * LAYER_REC.size)
    lay["config"] = up(lay["experts"] + len(experts) * EXPERT_REC.size)
    lay["data"] = off = up(lay["config"] + len(cfg))
    for r in recs:
        r["offset"] = off
        off = up(off + r["length"])
    lay["size"] = off
    return dict(recs=recs, shards=shards, layers=layers, experts=experts, cfg=cfg, config=config, lay=lay, blocks=blocks)


def meta_bytes(plan, crcs, complete):
    """Everything before the first blob."""
    lay, recs = plan["lay"], plan["recs"]
    out = bytearray(lay["data"])

    def sections(crc_of):
        index = b"".join(TENSOR_REC.pack(r["name"].encode(), KINDS[r["kind"]], r["ndim"], r["rows"], r["cols"], r["block"],
                                         r["offset"], r["length"], crc_of(r)) for r in recs)
        sh = b"".join(SHARD_REC.pack(s["name"].encode(), s["size"], s["header"], s["crc"], s["sha"]) for s in plan["shards"])
        ly = b"".join(LAYER_REC.pack(l["prefix"].encode(), l["block"], l["experts"], l["hidden"], l["latent"], l["first"],
                                     int(l["adjacent"]), l["bytes"]) for l in plan["layers"])
        ex = b"".join(EXPERT_REC.pack(*[x for part in e for x in part]) for e in plan["experts"])
        return index, sh, ly, ex, plan["cfg"]

    for r in recs:
        if len(r["name"].encode()) > 79:
            raise ValueError("name too long for a record: " + r["name"])
    finger = hashlib.sha256(b"".join(sections(lambda r: 0))).digest()
    index, sh, ly, ex, cfg = sections(lambda r: crcs.get(r["name"], 0))
    for key, data in (("index", index), ("shards", sh), ("layers", ly), ("experts", ex), ("config", cfg)):
        out[lay[key]:lay[key] + len(data)] = data
    out[:HEADER.size] = HEADER.pack(MAGIC, VERSION, ALIGN, int(complete), len(recs), lay["index"], len(index), len(plan["shards"]),
                                    len(plan["layers"]), len(plan["experts"]), lay["shards"], lay["layers"], lay["experts"],
                                    lay["config"], len(cfg), lay["data"], lay["size"], finger)
    return bytes(out), finger


def dims(params, plan):
    p, g, d, mo = params, params["gdp"], params["dsa"], params["moe"]
    by = {r["name"]: r for r in plan["recs"]}
    shared = next((r["rows"] for r in plan["recs"] if r["name"].endswith("shared_experts.w1.weight")), 0)
    count = lambda k, v: sum(b[k] == v for b in plan["blocks"])
    flags = dict(M5_DIM=p["dim"], M5_V=by["tok_embeddings.weight"]["rows"], M5_SUBLAYERS=len(p["hybrid_layer_pattern"]), M5_BLOCKS=len(plan["blocks"]),
                 M5_GDP=count("mixer", "gdp"), M5_SPARSE=count("mixer", "sparse"), M5_DENSE=count("ffn", "dense"), M5_MOE=count("ffn", "moe"),
                 M5_STREAMS=p["residual"]["wide_residual"]["num_residuals"],
                 M5_GH=g["n_qk_heads"], M5_GK=g["qk_head_dim"], M5_GV=g["v_head_dim"], M5_GHH=g["num_householder"], M5_CONV=g["conv_kernel_size"],
                 M5_QH=p["n_heads"], M5_HD=p["head_dim"], M5_IH=d["n_heads"], M5_ID=d["head_dim"], M5_TOPK=d["topk"],
                 M5_FF=p["hidden_dim"], M5_E=mo["num_experts"], M5_EK=mo["num_experts_per_tok"], M5_EH=mo["expert_hidden_dim"],
                 M5_EL=mo["expert_latent_dim"], M5_SH=shared, M5_MTP=int(plan["config"]["mtp"] is not None))
    return " ".join("-D%s=%d" % kv for kv in flags.items()) + " -DM5_EPS=%r -DM5_IEPS=%r -DM5_ESCALE=%r -DM5_CLAMP=%r -DM5_FORGET=%r\n" % (
        float(p["norm_eps"]), float(d["norm_eps"]), float(mo["routed_scale"]), float(p["squared_relu_tanh_clamp_scale"]),
        float(p["residual"]["wide_residual"]["retention"]["max_forget"]))


def low_priority():
    if os.name == "nt":
        import ctypes
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        if not k.SetPriorityClass(k.GetCurrentProcess(), 0x00000040):       # IDLE_PRIORITY_CLASS
            print("could not lower the priority", flush=True)
    else:
        os.nice(19)


def gb(n):
    return "%.3f GB" % (n / 1e9)


def report(plan):
    lay = plan["lay"]
    kinds = {}
    for r in plan["recs"]:
        k = kinds.setdefault(r["kind"], [0, 0])
        k[0] += 1
        k[1] += r["length"]
    for k, (n, b) in kinds.items():
        print("  %-5s %5d blobs  %15d bytes  %s" % (k, n, b, gb(b)))
    print("  m5.bin %d bytes (%s): %d bytes of header, records and config, %d of alignment" % (
        lay["size"], gb(lay["size"]), lay["data"], lay["size"] - lay["data"] - sum(r["length"] for r in plan["recs"])))
    per = {}
    for e in plan["experts"]:
        for off, nb, sh in e:
            per[sh] = per.get(sh, 0) + nb
    print("  experts, left in the release: %d layers, %d experts, %s" % (len(plan["layers"]), len(plan["experts"]), gb(sum(per.values()))))
    for i, s in enumerate(plan["shards"]):
        print("    shard %d %s  %d bytes, %s of experts" % (i, s["name"], s["size"], gb(per.get(i, 0))))
    loose = [l["prefix"] for l in plan["layers"] if not l["adjacent"]]
    print("    the four tensors of an expert lie back to back in every layer" if not loose else "    experts NOT back to back in: " + ", ".join(loose))
    sk = plan["config"]["skipped"]
    print("  skipped (vision): %d tensors, %s" % (sk["tensors"], gb(sk["bytes"])))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("release", help="directory with params.json, consolidated.safetensors.index.json and the shards")
    ap.add_argument("out", help="directory for m5.bin, m5.txt and m5-dims.txt")
    ap.add_argument("--threads", type=int, default=2, help="threads for the FP8 rounding (default 2)")
    ap.add_argument("--low-priority", action="store_true", help="run at idle priority")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the sizes, write nothing")
    ap.add_argument("--list", action="store_true", help="with --dry-run: every record")
    ap.add_argument("--fresh", action="store_true", help="start over even if a pack is already there")
    ap.add_argument("--recheck", action="store_true", help="read the blobs of an earlier run back and compare their CRC before skipping them")
    a = ap.parse_args()
    torch.set_num_threads(max(1, a.threads))
    if a.low_priority:
        low_priority()
    t0 = time.time()
    with open(os.path.join(a.release, "params.json"), "r", encoding="utf-8") as f:
        params = json.load(f)
    rel = Release(a.release)
    plan = make_plan(rel, params)                          # reads every shard's header; an incomplete shard stops it here
    recs, lay = plan["recs"], plan["lay"]
    print("plan: %d tensors in %d blobs, %d shards" % (len({r['src'] for r in recs}), len(recs), len(plan["shards"])), flush=True)
    report(plan)
    if a.dry_run:
        if a.list:
            for i, r in enumerate(recs):
                print("%5d %-70s %-5s [%d x %d] block %d at %d, %d bytes" % (i, r["name"], r["kind"], r["rows"], r["cols"], r["block"], r["offset"], r["length"]))
        return
    os.makedirs(a.out, exist_ok=True)
    bpath, jpath = os.path.join(a.out, "m5.bin"), os.path.join(a.out, "m5.txt")
    meta, finger = meta_bytes(plan, {}, False)
    done = {}
    if not a.fresh and os.path.exists(bpath) and os.path.exists(jpath):      # continue an earlier run of the same plan
        with open(bpath, "rb") as f:
            old = f.read(HEADER.size)
        if len(old) == HEADER.size and old[:8] == MAGIC and HEADER.unpack(old)[-1] == finger:
            by = {r["name"]: r for r in recs}
            with open(jpath, "r") as f:
                text = f.read()
            for line in text[:text.rfind("\n") + 1].splitlines():
                p = line.split()
                r = by.get(p[0]) if len(p) == 7 else None
                if r is None or (int(p[4]), int(p[5])) != (r["offset"], r["length"]):
                    sys.exit("m5.txt does not match this release (line %r): run with --fresh" % line)
                done[p[0]] = int(p[6], 16)
            size = os.path.getsize(bpath)
            for name in [n for n in done if by[n]["offset"] + by[n]["length"] > size]:
                del done[name]
        else:
            sys.exit("%s was packed from something else (or by another version): run with --fresh to overwrite it" % bpath)
    todo = sum(r["length"] for r in recs if r["name"] not in done)
    free = shutil.disk_usage(a.out).free
    if free < todo + (1 << 28):
        sys.exit("not enough disk: %s to write, %s free" % (gb(todo), gb(free)))
    blob = open(bpath, "r+b" if done else "wb")
    if a.recheck:
        for r in recs:
            if r["name"] in done:
                blob.seek(r["offset"])
                crc, left = 0, r["length"]
                while left:
                    data = blob.read(min(left, 1 << 26))
                    if not data:
                        break
                    crc, left = zlib.crc32(data, crc), left - len(data)
                if left or crc != done[r["name"]]:
                    print("recheck: %s differs, packing it again" % r["name"], flush=True)
                    del done[r["name"]]
    blob.seek(0)
    blob.write(meta)                                       # "not complete" until the last blob is in
    blob.flush()
    os.fsync(blob.fileno())
    with open(jpath, "w") as f:                            # the journal, without a torn last line
        for r in recs:
            if r["name"] in done:
                f.write("%s %s %d %d %d %d %08x\n" % (r["name"], r["kind"], r["rows"], r["cols"], r["offset"], r["length"], done[r["name"]]))
    man = open(jpath, "a")
    if done:
        print("continuing: %d of %d blobs are already there" % (len(done), len(recs)), flush=True)
    total, written = sum(r["length"] for r in recs), sum(r["length"] for r in recs if r["name"] in done)
    for i, r in enumerate(recs):
        if r["name"] in done:
            continue
        t1 = time.time()
        blob.seek(r["offset"])
        crc = n = 0
        for piece in pieces(rel, r):
            data = memoryview(piece).cast("B")
            blob.write(data)
            crc = zlib.crc32(data, crc)
            n += len(data)
        if n != r["length"]:
            sys.exit("%s: %d bytes written, %d planned" % (r["name"], n, r["length"]))
        blob.write(b"\0" * (-n % ALIGN))
        blob.flush()
        os.fsync(blob.fileno())
        man.write("%s %s %d %d %d %d %08x\n" % (r["name"], r["kind"], r["rows"], r["cols"], r["offset"], r["length"], crc))
        man.flush()
        os.fsync(man.fileno())
        done[r["name"]] = crc
        written += n
        print("[%4d/%d] %-62s %-5s [%6d x %5d] %9.1f MB %6.1f s   %.2f of %.2f GB, %.0f s" % (
            i + 1, len(recs), r["name"], r["kind"], r["rows"], r["cols"], n / 1e6, time.time() - t1, written / 1e9, total / 1e9, time.time() - t0), flush=True)
    man.close()
    blob.truncate(lay["size"])
    blob.seek(0)
    blob.write(meta_bytes(plan, done, True)[0])
    blob.flush()
    os.fsync(blob.fileno())
    blob.close()
    with open(os.path.join(a.out, "m5-dims.txt"), "w") as f:
        f.write(dims(params, plan))
    print("done in %.0f s: %s" % (time.time() - t0, bpath), flush=True)
    report(plan)


if __name__ == "__main__":
    main()
