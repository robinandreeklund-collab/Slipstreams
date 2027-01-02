"""Checks a pack of Mistral 5 Nano (engine/pack_m5.py) against the reference's weight store (tools/m5_ref.py).

    python -I tools/check_pack_m5.py <release dir> <packed dir> [--sample 3 | --all] [--seed 0] [--threads 2]

The pack is read here from its documented layout alone (nothing is imported from the packer), and compared with what
the reference multiplies with:

  structure   header complete, sections and blobs aligned and inside the file, no two blobs overlap, every tensor of
              the release is a record, an expert or a skipped vision tensor, the shards have the recorded size and
              header hashes
  FP8 linear  E4M3 byte * 2^(scale byte - 127), each scale over 32 columns of a row, equals Store.linear() exactly
  BF16        the same bit patterns as the release;  float32: the same bits as Store.f32()
  expert      the four byte ranges of the expert table, read from the shard file and decoded with the reference's
              MXFP4 decoder, equal Store.expert() exactly
  CRC         of every blob that is compared

--sample N compares N random tensors of each kind and N random experts of each layer (default 3); --all compares
everything (the experts alone are 49.6 GB to read). The structure is always checked in full.
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import time
import zlib

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch  # noqa: E402

import m5_ref as m5  # noqa: E402

KINDS = {1: "bf16", 2: "f32", 3: "e4m3", 4: "e8m0"}
ITEM = {"bf16": 2, "f32": 4, "e4m3": 1, "e8m0": 1}
VISION = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
PARTS = ("w1.weight", "w1.weight_scale", "w2.weight", "w2.weight_scale")


def e4m3_values():
    """Every E4M3 byte as float32, from the format's definition: sign, 4 exponent bits (bias 7), 3 mantissa bits."""
    t = np.zeros(256, np.float32)
    for b in range(256):
        e, man = (b >> 3) & 15, b & 7
        v = np.ldexp(man / 8.0, -6) if e == 0 else np.ldexp(1 + man / 8.0, e - 7)
        t[b] = -v if b >> 7 else v
    return t


class Pack:
    def __init__(self, d):
        self.path = os.path.join(d, "m5.bin")
        self.f = open(self.path, "rb")
        self.size = os.path.getsize(self.path)
        h = self.f.read(4096)
        (magic, self.version, self.align, self.complete, n_rec, index_off, index_len, n_shards, n_layers, n_experts,
         shards_off, layers_off, experts_off, config_off, config_len, self.data_off, self.file_size, self.finger) = struct.unpack_from("<8sIIIIQQIII4xQQQQQQQ32s", h)
        if magic != b"SLIPM5\0\0" or self.version != 1:
            sys.exit("not a version 1 pack: " + self.path)
        self.sections = dict(index=(index_off, index_len), shards=(shards_off, n_shards * 128), layers=(layers_off, n_layers * 64),
                             experts=(experts_off, n_experts * 64), config=(config_off, config_len))
        self.recs = []
        for i in range(n_rec):
            name, kind, ndim, rows, cols, block, off, length, crc = struct.unpack_from("<80sHHIIiQQI", self.read(index_off + 128 * i, 128))
            self.recs.append(dict(name=name.rstrip(b"\0").decode(), kind=KINDS.get(kind, "?%d" % kind), ndim=ndim, rows=rows, cols=cols,
                                  block=block, offset=off, length=length, crc=crc))
        self.shards = []
        for i in range(n_shards):
            name, size, head, crc, sha = struct.unpack_from("<72sQQI4x32s", self.read(shards_off + 128 * i, 128))
            self.shards.append(dict(name=name.rstrip(b"\0").decode(), size=size, header=head, crc=crc, sha=sha))
        self.layers = []
        for i in range(n_layers):
            prefix, block, n, hid, lat, first, flags, nbytes = struct.unpack_from("<24siIIIIIQ", self.read(layers_off + 64 * i, 64))
            self.layers.append(dict(prefix=prefix.rstrip(b"\0").decode(), block=block, experts=n, hidden=hid, latent=lat, first=first,
                                    flags=flags, bytes=nbytes))
        self.experts = []
        for i in range(n_experts):
            v = struct.unpack_from("<" + "QII" * 4, self.read(experts_off + 64 * i, 64))
            self.experts.append([v[3 * j:3 * j + 3] for j in range(4)])
        self.config = json.loads(self.read(config_off, config_len).decode("utf-8"))

    def read(self, off, n):
        self.f.seek(off)
        data = self.f.read(n)
        if len(data) != n:
            sys.exit("the pack ends inside a read at %d" % off)
        return data


class Check:
    def __init__(self):
        self.bad, self.n = 0, 0

    def ok(self, cond, what):
        self.n += 1
        if not cond:
            self.bad += 1
            print("FAIL " + what, flush=True)
        return cond


def structure(pk, rel_dir, where, ck):
    if not ck.ok(pk.complete == 1, "the header says the pack is not complete (the packer was interrupted: run it again)"):
        return
    ck.ok(pk.align == 4096 and pk.file_size == pk.size and pk.size % 4096 == 0, "file size %d, header says %d" % (pk.size, pk.file_size))
    end = 4096
    for key in ("index", "shards", "layers", "experts", "config"):
        off, n = pk.sections[key]
        ck.ok(off % 4096 == 0 and off >= end and off + n <= pk.data_off, "section %s at %d + %d" % (key, off, n))
        end = off + n
    end = pk.data_off
    names = set()
    for r in pk.recs:                                      # blobs lie in record order
        fine = r["offset"] % 4096 == 0 and r["offset"] >= end and r["offset"] + r["length"] <= pk.size
        fine &= r["kind"] in ITEM and r["length"] == r["rows"] * r["cols"] * ITEM.get(r["kind"], 0) and r["name"] not in names
        ck.ok(fine, "record %s: %s [%d x %d] at %d + %d" % (r["name"], r["kind"], r["rows"], r["cols"], r["offset"], r["length"]))
        end = r["offset"] + r["length"]
        names.add(r["name"])
    ck.ok(len(pk.experts) == sum(l["experts"] for l in pk.layers), "expert records do not add up to the layers")
    expert_names = set()
    for l in pk.layers:
        ck.ok(l["first"] + l["experts"] <= len(pk.experts), "layer %s runs past the expert table" % l["prefix"])
        for e in range(l["experts"]):
            expert_names.update("%s.experts.%d.%s" % (l["prefix"], e, p) for p in PARTS)
    rest = [n for n in where if n not in names and n not in expert_names]
    ck.ok(all(n.startswith(VISION) for n in rest), "tensors of the release that the pack neither holds nor skips: %s" % [n for n in rest if not n.startswith(VISION)][:5])
    ck.ok(sorted(rest) == sorted(pk.config["skipped"]["names"]), "the list of skipped tensors differs")
    ck.ok(not [n for n in names | expert_names if n not in where], "the pack names tensors the release does not have")
    for s in pk.shards:
        path = os.path.join(rel_dir, s["name"])
        if not ck.ok(os.path.exists(path) and os.path.getsize(path) == s["size"], "shard %s is missing or not %d bytes" % (s["name"], s["size"])):
            continue
        with open(path, "rb") as f:
            head = f.read(s["header"])
        ck.ok(struct.unpack("<Q", head[:8])[0] + 8 == s["header"] and zlib.crc32(head) == s["crc"] and hashlib.sha256(head).digest() == s["sha"],
              "shard %s: header differs from the one that was packed" % s["name"])
    blocks = m5.parse_pattern(pk.config["params"]["hybrid_layer_pattern"], pk.config["params"]["dsa"].get("sharing"))
    ck.ok(len(blocks) == len(pk.config["blocks"]) and all(t["mixer"] == b["mixer"] and t["ffn"] == b["ffn"] and t["sublayer"] == b["m"] and
          all(r["block"] == t["block"] for r in pk.recs[t["first_record"]:t["first_record"] + t["records"]]) for t, b in zip(pk.config["blocks"], blocks)),
          "the block table does not match the layer pattern")
    ck.ok(sum(t["records"] for t in pk.config["blocks"]) == sum(r["block"] >= 0 for r in pk.recs), "records outside their block's range")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("release")
    ap.add_argument("packed")
    ap.add_argument("--sample", type=int, default=3, help="tensors per kind and experts per layer to compare (default 3)")
    ap.add_argument("--all", action="store_true", help="compare everything")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    torch.set_num_threads(max(1, a.threads))
    t0 = time.time()
    store = m5.Store(a.release)
    pk = Pack(a.packed)
    ck = Check()
    structure(pk, a.release, store.where, ck)
    print("structure: %d records, %d shards, %d expert layers, %d experts, %d checks, %d failed" % (
        len(pk.recs), len(pk.shards), len(pk.layers), len(pk.experts), ck.n, ck.bad), flush=True)
    if ck.bad:                                             # the comparisons below rely on the structure
        print("FAILED")
        sys.exit(1)
    rng = np.random.default_rng(a.seed)
    table = e4m3_values()
    by = {r["name"]: r for r in pk.recs}

    def pick(items):
        if a.all or len(items) <= a.sample:
            return list(items)
        return [items[i] for i in sorted(rng.choice(len(items), a.sample, replace=False))]

    def blob(r, dtype):
        """The blob as an array [rows][cols], its CRC checked on the way."""
        data = pk.read(r["offset"], r["length"])
        ck.ok(zlib.crc32(data) == r["crc"], "%s: CRC of the blob" % r["name"])
        return np.frombuffer(data, dtype).reshape(r["rows"], r["cols"])

    counts = {}
    # FP8 linears: weight and scale record together
    fp8 = [r for r in pk.recs if r["kind"] == "e4m3"]
    ck.ok(len(fp8) == sum(n.endswith(".qscale_weight") for n in store.where) == sum(r["kind"] == "e8m0" for r in pk.recs),
          "FP8 linears: the pack does not have one weight and one scale record for every qscale_weight of the release")
    for r in pick(fp8):
        prefix = r["name"][:-len(".weight")]
        s = by.get(prefix + ".qscale_weight")
        if not ck.ok(s is not None and s["kind"] == "e8m0" and (s["rows"], s["cols"] * 32) == (r["rows"], r["cols"]), prefix + ": no matching scale record"):
            continue
        scale = np.ldexp(np.float32(1.0), blob(s, np.uint8).astype(np.int32) - 127).astype(np.float32)
        codes = blob(r, np.uint8)
        got = (table[codes].reshape(r["rows"], -1, 32) * scale[:, :, None]).reshape(r["rows"], r["cols"])
        want = store.linear(prefix).numpy()
        ck.ok((codes & 0x7F).max() <= 0x7E, prefix + ": a byte beyond +-448")
        ck.ok(got.shape == want.shape and np.array_equal(got, want), prefix + ": decoded FP8 weight differs from the reference")
        counts["e4m3"] = counts.get("e4m3", 0) + 1
    for kind in ("bf16", "f32"):
        for r in pick([r for r in pk.recs if r["kind"] == kind]):
            raw, dt = store.raw(r["name"])
            if not ck.ok(int(np.prod(raw.shape)) == r["rows"] * r["cols"] and len(raw.shape) == r["ndim"], r["name"] + ": shape"):
                continue
            raw = raw.reshape(r["rows"], r["cols"])
            if kind == "bf16":
                ck.ok(dt == "BF16", r["name"] + ": stored as BF16 but the release has " + dt)
                step, crc, same = max(1, (1 << 25) // r["cols"]), 0, True
                for i in range(0, r["rows"], step):          # the embedding and the head are 1.6 GB each: a slice at a time
                    data = pk.read(r["offset"] + 2 * i * r["cols"], 2 * min(step, r["rows"] - i) * r["cols"])
                    crc = zlib.crc32(data, crc)
                    same &= np.array_equal(np.frombuffer(data, np.uint16).reshape(-1, r["cols"]), raw[i:i + step])
                ck.ok(crc == r["crc"], r["name"] + ": CRC of the blob")
                ck.ok(same, r["name"] + ": BF16 bits differ from the release")
            else:
                want = store.f32(r["name"]).numpy().reshape(r["rows"], r["cols"])
                ck.ok(np.array_equal(blob(r, np.float32).view(np.uint32), want.view(np.uint32)), r["name"] + ": float32 bits differ from the reference")
            counts[kind] = counts.get(kind, 0) + 1
    # experts: the byte ranges of the table, read from the shard files
    files = {}
    n_exp = 0
    for l in pk.layers:
        hid, lat = l["hidden"], l["latent"]
        shapes = ((hid, lat // 2), (hid, lat // 32), (lat, hid // 2), (lat, hid // 32))
        ck.ok(l["bytes"] == sum(s[0] * s[1] for s in shapes), l["prefix"] + ": bytes per expert")
        back = True
        for e in range(l["experts"]):                        # the table itself against the safetensors headers, every expert
            parts = pk.experts[l["first"] + e]
            for (off, nb, sh), part, shape in zip(parts, PARTS, shapes):
                name = "%s.experts.%d.%s" % (l["prefix"], e, part)
                _, base, header = store._shard(store.where[name])
                h = header[name]
                ck.ok(sh < len(pk.shards) and pk.shards[sh]["name"] == store.where[name] and off == base + h["data_offsets"][0] and
                      nb == h["data_offsets"][1] - h["data_offsets"][0] == shape[0] * shape[1] and h["dtype"] == "U8" and tuple(h["shape"]) == shape,
                      name + ": table entry does not match the safetensors header")
            back &= all(parts[i][2] == parts[0][2] and parts[i][0] == parts[i - 1][0] + parts[i - 1][1] for i in range(1, 4))
        ck.ok(bool(l["flags"] & 1) == back, l["prefix"] + ": the back-to-back flag")
        for e in pick(list(range(l["experts"]))):
            arrs = []
            for (off, nb, sh), shape in zip(pk.experts[l["first"] + e], shapes):
                if sh not in files:
                    files[sh] = open(os.path.join(a.release, pk.shards[sh]["name"]), "rb")
                files[sh].seek(off)
                arrs.append(np.frombuffer(files[sh].read(nb), np.uint8).reshape(shape))
            w1, w2 = store.expert(l["prefix"], e)
            g1, g2 = m5.mxfp4_decode(arrs[0], arrs[1]), m5.mxfp4_decode(arrs[2], arrs[3])
            ck.ok(g1.shape == (hid, lat) and g2.shape == (lat, hid) and torch.equal(g1, w1) and torch.equal(g2, w2),
                  "%s expert %d: the indexed bytes decode to something else" % (l["prefix"], e))
            n_exp += 1
    print("compared: " + ", ".join("%d %s" % (v, k) for k, v in counts.items()) + ", %d experts; %d checks, %d failed, %.0f s" % (
        n_exp, ck.n, ck.bad, time.time() - t0), flush=True)
    print("FAILED" if ck.bad else "ok")
    sys.exit(1 if ck.bad else 0)


if __name__ == "__main__":
    main()
