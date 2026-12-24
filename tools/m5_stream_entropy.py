"""Estimate bit-exact MXFP4 coding potential on the fixed 32-expert sample.

Empirical entropy is an optimistic model-specific estimate. It omits
tables, headers and alignment. The zlib control is measured separately.
"""
import json
from pathlib import Path
import zlib

import numpy as np


def bits(hist):
    h = np.asarray(hist,dtype=np.float64)
    totals = h.sum(axis=-1,keepdims=True)
    mask = h > 0
    return float((h[mask]*np.log2(np.broadcast_to(totals,h.shape)[mask]/h[mask])).sum())


def measure(packed, scales):
    packed = np.asarray(packed).reshape(-1,16)
    scales = np.asarray(scales).reshape(-1)
    if packed.dtype != np.uint8 or scales.dtype != np.uint8 or len(packed) != len(scales):
        raise ValueError("expected one uint8 scale per 32 MXFP4 values")
    symbols = np.stack((packed & 15,packed >> 4),axis=-1).reshape(-1,32)
    raw = packed.tobytes()
    encoded = zlib.compress(raw,1)
    if zlib.decompress(encoded) != raw:
        raise ValueError("packed data drift")
    scale_blob = zlib.compress(scales.tobytes(),1)
    if zlib.decompress(scale_blob) != scales.tobytes():
        raise ValueError("scale drift")
    hist = np.bincount(symbols.ravel(),minlength=16)
    joint = 16*scales[:,None].astype(np.int32)+symbols
    conditional = np.bincount(joint.ravel(),minlength=4096).reshape(256,16)
    if not np.array_equal(conditional.sum(0),hist):
        raise ValueError("histogram coverage")
    return dict(values=symbols.size, raw_bytes=len(raw), zlib_bytes=len(encoded),
                scales_zlib_bytes=len(scale_blob), scales_bits=bits(np.bincount(scales)),
                symbol_bits=bits(hist), given_scale_bits=bits(conditional))


def run():
    import m5_ref as ref
    import m5_stream_pilot as codec
    plan = json.loads(Path("bench/m5_stream_reserve_plan.json").read_bytes())
    store = ref.Store(Path.home()/".cache/inferensmotor/mistral5-nano-release")
    rows = {}
    for expert in plan["selected"]:
        for matrix in ("w1","w2"):
            prefix = f"layers.66.experts.{expert}.{matrix}.weight"
            rows[f"{expert}.{matrix}"] = measure(store.raw(prefix)[0],store.raw(prefix+"_scale")[0])
    totals = {k:sum(r[k] for r in rows.values()) for k in next(iter(rows.values()))}
    if len(rows) != 64 or totals["values"] != codec.N*32:
        raise ValueError("geometry")
    size = 32*codec.ROW2
    summary = dict(row2_bytes=size, target_bytes=int(.85*size),
                   estimated_bytes=(totals["given_scale_bits"]+totals["scales_bits"])/8,
                   zlib_bytes=totals["zlib_bytes"]+totals["scales_zlib_bytes"])
    print(summary)
    return dict(summary=summary,totals=totals,rows=rows)


if __name__ == "__main__":
    report = run()
    with Path("bench/m5_stream_entropy.json").open("x") as f:
        json.dump(report,f,indent=2,allow_nan=False)
        f.write("\n")
