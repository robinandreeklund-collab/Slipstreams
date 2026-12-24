"""CPU-only STREAM feasibility pilot. Never modifies the pack or release.
Fixed geometry, 32-value blocks, both matrices concatenated in release order.
Rates name nominal mantissa bits only. Reported byte lengths include metadata.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import zlib

import numpy as np
import torch
import m5_ref as ref

SHAPES = ((4096, 768), (768, 4096))
N = 4096 * 768 * 2
ROW2 = 3203072
HEADER = struct.Struct("<4sHHIIII")
# Fixed pilot codebook. Sign is retained even for original signed zeros.
BOOK = np.array([.33, 1.23, 2.45, 4.52, -.33, -1.23, -2.45, -4.52], np.float32)
MAP = np.array([0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7], np.uint8)


def pack3(q):
    # Three bytes per eight symbols, little endian.
    v = q.reshape(-1, 8).astype(np.uint32)
    word = np.bitwise_or.reduce(v << np.arange(0, 24, 3, dtype=np.uint32), axis=1)
    return word.astype("<u4").view(np.uint8).reshape(-1, 4)[:, :3].tobytes()


def unpack3(data):
    raw = np.frombuffer(data, np.uint8).reshape(-1, 3).astype(np.uint32)
    word = raw[:, 0] | (raw[:, 1] << 8) | (raw[:, 2] << 16)
    return ((word[:, None] >> np.arange(0, 24, 3, dtype=np.uint32)) & 7).astype(np.uint8).reshape(-1, 32)


def nibbles(raw):
    return np.stack((raw & 15, raw >> 4), axis=-1).reshape(-1, 32)


def adaptive(codes):
    """Learn 16 local 8-entry dictionaries per expert from its weights alone."""
    # Histograms avoid computing every candidate reconstruction of every group.
    hist = np.zeros((len(codes), 16), np.float32)
    for k in range(16):
        hist[:, k] = (codes == k).sum(1)
    sample = hist[::13]
    rng = np.random.default_rng(42)
    values = ref.E2M1
    # Signed zeros are identical in the lossy path.
    books = np.sort(values[rng.integers(0, 16, (16, 8))], axis=1)
    books[0] = np.sort(BOOK)
    for step in range(10):
        dist = (books[:, :, None] - values)**2
        nearest = dist.argmin(1)
        costs = dist.min(1)
        if step == 9:
            break
        which = (sample @ costs.T).argmin(1)
        for k in range(16):
            counts = sample[which == k].sum(0)
            for i in range(8):
                mass = counts * (nearest[k] == i)
                if mass.sum():
                    books[k, i] = np.float16((mass @ values) / mass.sum())
                else:
                    books[k, i] = values[(counts * costs[k]).argmax()]
    selectors = (hist @ costs.T).argmin(1).astype(np.uint8)
    q = nearest[selectors[:, None], codes].astype(np.uint8)
    return books.astype("<f2"), selectors, q


def record(f, e, mode, compressed, payload):
    body = compressed + payload
    return HEADER.pack(b"MSP1", f, e, mode, len(compressed), len(body), zlib.crc32(body)) + body


def weighted_loss(residual, scales, importance):
    """Diagonal activation second moment, normalized independently per matrix."""
    if len(importance) != 2:
        raise ValueError("two input profiles required")
    parts = []
    for err, profile, (rows, cols) in zip(np.split(residual, 2), importance, SHAPES):
        v = np.asarray(profile, dtype=np.float32)
        if v.shape != (cols,) or not np.isfinite(v).all() or v.min() < 0 or v.mean() <= 0:
            raise ValueError("invalid input importance")
        # A quarter uniform prior avoids abandoning unseen channels.
        weights = .25 + .75 * (v / v.mean())
        parts.append(((err.reshape(rows, cols)**2) * weights).reshape(-1, 32).sum(1))
    return np.ldexp(np.concatenate(parts), 2 * (scales.astype(np.int32) - 127))


def output_gain(pre, w2, clamp):
    """Mean squared smooth activation derivative times downstream column energy."""
    t = torch.tanh(pre/clamp)
    derivative = 2*clamp*torch.relu(t)*(1-t.square())
    return (derivative.square().mean(0)*w2.square().sum(0)).numpy()


def propagated_loss(residual, scales, importance, gain):
    """Diagonal estimate of expert output error in common units for W1 and W2."""
    if gain.shape != (SHAPES[0][0],) or not np.isfinite(gain).all() or gain.min() < 0:
        raise ValueError("invalid output gain")
    score = weighted_loss(residual, scales, importance)
    first,second = np.split(score,2)
    first.reshape(len(gain),-1)[:] *= (.25*gain.mean()+.75*gain[:,None])*importance[0].mean()
    second *= importance[1].mean()
    return score


def encode(packed, scales, f, e, importance=None, *, repair=False, restore_units=(), gain=None):
    codes = nibbles(packed)
    q = MAP[codes]
    diff = ref.E2M1[codes] - BOOK[q]
    error = np.ldexp((diff * diff).sum(1), 2 * (scales.astype(np.int32) - 127))
    order = np.argsort(error, kind="stable")
    compressed = zlib.compress(scales.tobytes(), 1)
    narrow = np.frombuffer(pack3(q), np.uint8).reshape(-1, 12)
    if not np.array_equal(unpack3(narrow), q):
        raise ValueError("3-bit packing mismatch")
    # Identity control includes both original sign bits and raw scale bytes.
    for name, fraction in (("lossless", 0), ("3.75", .25), ("3.50", .5), ("3.35", .65), ("3.00", 1)):
        mask = np.zeros(len(scales), bool)
        mask[order[:int(fraction * len(scales))]] = True
        mode = 1 if fraction == 1 else 0 if not fraction else 2
        bitmap = np.packbits(mask).tobytes() if mode == 2 else b""
        payload = bitmap + packed[~mask].tobytes() + narrow[mask].tobytes()
        yield name, record(f, e, mode, compressed, payload)

    books, selectors, q = adaptive(codes)
    residual = ref.E2M1[codes] - books[selectors[:, None], q].astype(np.float32)
    loss = np.ldexp((residual**2).sum(1), 2 * (scales.astype(np.int32) - 127))
    order = np.argsort(loss, kind="stable")
    variants = [("adaptive", .75, order), ("adaptive-all", 1, order)]
    if importance is not None:
        score = weighted_loss(residual, scales, importance)
        variants.append(("activation", .75, np.argsort(score, kind="stable")))
    if repair:
        if importance is None:
            raise ValueError("repair comparison requires calibration")
        fraction = (len(scales)-11776)/len(scales)
        variants.extend([("restore", fraction, order),
                         ("restore-weighted", fraction, np.argsort(score, kind="stable"))])
    if gain is not None:
        propagated = propagated_loss(residual, scales, importance, gain)
        variants.append(("propagated", (len(scales)-11776)/len(scales),
                         np.argsort(propagated,kind="stable")))
    if restore_units:
        if importance is None or any(k not in (0,1,2,4,8,16) for k in restore_units):
            raise ValueError("invalid restoration grid")
        ranked = np.argsort(score, kind="stable")
        for k in restore_units:
            variants.append((f"units-{k}", (len(scales)-11776*k)/len(scales), ranked))
    for name, fraction, order in variants:
        mask = np.zeros(len(scales), bool)
        mask[order[:int(fraction * len(scales))]] = True
        sel = selectors[mask]
        ids = (sel[::2] | (sel[1::2] << 4)).tobytes()
        payload = np.packbits(mask).tobytes() + packed[~mask].tobytes() + books.tobytes() + ids + pack3(q[mask])
        yield name, record(f, e, 3, compressed, payload)


def decode(blob, f, e):
    magic, layer, expert, mode, size, length, crc = HEADER.unpack_from(blob)
    body = memoryview(blob)[HEADER.size:]
    if (magic, layer, expert) != (b"MSP1", f, e) or mode > 3 or length != len(body) or zlib.crc32(body) != crc:
        raise ValueError("invalid pilot record")
    scales = np.frombuffer(zlib.decompress(body[:size]), np.uint8)
    if len(scales) != N // 32:
        raise ValueError("scale count")
    if mode in (2, 3):
        mask = np.unpackbits(np.frombuffer(body[size:size+len(scales)//8], np.uint8)).astype(bool)
        size += len(scales)//8
    else:
        mask = np.full(len(scales), bool(mode))
    end = size + int((~mask).sum()) * 16
    packed = np.frombuffer(body[size:end], np.uint8).reshape(-1, 16)
    if mode == 3:
        books = np.frombuffer(body[end:end+256], "<f2").reshape(16, 8)
        end += 256
        count = int(mask.sum())
        if count % 2:
            raise ValueError("unpaired dictionary selector")
        ids = np.frombuffer(body[end:end+count//2], np.uint8)
        sel = np.stack((ids & 15, ids >> 4), axis=1).reshape(-1)
        end += count//2
    if len(body) != end + int(mask.sum()) * 12:
        raise ValueError("payload size")
    values = np.empty((len(scales), 32), np.float32)
    values[~mask] = ref.E2M1[nibbles(packed)]
    q = unpack3(body[end:])
    values[mask] = books[sel[:, None], q] if mode == 3 else BOOK[q]
    np.ldexp(values, scales.astype(np.int32)[:, None] - 127, out=values)
    return tuple(torch.from_numpy(x.reshape(s)) for x, s in zip(np.split(values, 2), SHAPES))


def inputs(model, root, f):
    pre = f"layers.{f-1}"
    z, ids = [], []
    for name in ("f1", "f2", "f3", "f4"):
        d = root / name
        streams, = d.glob(f"sub{f-2:02}_*_streams.npy")
        shortcut = model.read_norm(torch.from_numpy(np.load(streams)),
                                   pre+".shortcut_moe_reader.read_logit", pre+".shortcut_moe_pre_norm.weight")
        logits = shortcut @ model.vec(pre+".gate.weight").T
        tag = f"sub{f:02}_moe_"
        np.testing.assert_allclose(logits.numpy(), np.load(d/(tag+"router_logits.npy")), atol=1e-4, rtol=1e-5)
        score = logits.sigmoid() + model.vec(pre+".router_biases")
        route = torch.argsort(score, dim=-1, descending=True, stable=True)[:, :10].numpy()
        np.testing.assert_array_equal(route, np.load(d/(tag+"topk_ids.npy")))
        ids.append(route)
        z.append(ref.mxfp8_dynamic(model.lin(shortcut, pre+".routed_expert_down_proj")))
    return torch.cat(z), np.concatenate(ids)


def forward(model, x, weights):
    a, b = weights
    return ref.mxfp8_dynamic(model.relu2(x @ a.T)) @ b.T


def stats(a, b):
    a, b = a.reshape(-1).double(), b.reshape(-1).double()
    return float((a-b).norm()/a.norm()), float(torch.nn.functional.cosine_similarity(a, b, dim=0))


def run(base):
    torch.set_num_threads(2)
    release, root = base/"mistral5-nano-release", base/"mistral5-ref-out"
    model = ref.Model(ref.Store(release), json.loads((release/"params.json").read_bytes()))
    rng = np.random.default_rng(20261224)
    rows = []
    for f in (6, 24, 46, 67):
        z, ids = inputs(model, root, f)
        freq = np.bincount(np.load(root/"meng"/f"sub{f:02}_moe_topk_ids.npy").ravel(), minlength=512)
        active = np.unique(ids)
        # Stratify within routed experts. Selection uses no output errors.
        for band, group in enumerate(np.array_split(active[np.argsort(freq[active], kind="stable")], 4)):
            for e in rng.choice(group, 2, replace=False).tolist():
                pre = f"layers.{f-1}"
                x = z[np.where(ids == e)[0]]
                target = model.s.expert(pre, e)
                y = forward(model, x, target)
                raw = [model.s.raw(f"{pre}.experts.{e}.w{i}.weight")[0] for i in (1, 2)]
                scale = [model.s.raw(f"{pre}.experts.{e}.w{i}.weight_scale")[0] for i in (1, 2)]
                packed = np.concatenate([r.reshape(-1, 16) for r in raw])
                scales = np.concatenate([r.ravel() for r in scale])
                row = dict(layer=f, expert=e, band=band, frequency=int(freq[e]), hits=len(x), results={})
                norm = sum(float((w*w).sum()) for w in target)
                for name, blob in encode(packed, scales, f, e):
                    weights = decode(blob, f, e)
                    if name == "lossless":
                        for w, t in zip(weights, target):
                            if not torch.equal(w.view(torch.int32), t.view(torch.int32)):
                                raise ValueError("lossless bit mismatch")
                    output = forward(model, x, weights)
                    if name == "lossless" and not torch.equal(y, output):
                        raise ValueError("lossless forward mismatch")
                    rel, cos = stats(y, output)
                    err = (sum(float((w-t).square().sum()) for w,t in zip(weights,target))/norm)**.5
                    row["results"][name] = dict(bytes=len(blob), sha256=hashlib.sha256(blob).hexdigest(),
                                               weight_rel=err, output_rel=rel, cosine=cos)
                rows.append(row)
                print(len(rows), f, e, len(x), flush=True)
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", type=Path, default=Path.home()/".cache/inferensmotor")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    with torch.inference_mode():
        rows = run(args.base)
    args.out.write_text(json.dumps(dict(row2_bytes=ROW2, rows=rows), indent=2, allow_nan=False)+"\n")
