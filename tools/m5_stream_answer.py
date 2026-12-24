"""Continue a frozen holdout with CPU reference greedy decoding until EOS.

Rebuild the recurrent state from the prompt, checking all existing prefix
steps. Use a fresh directory so the original 12-step benchmark stays fixed.
"""
import argparse
import ctypes
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch

import m5_ref as ref

LAB = Path(".stream-lab")
FIELDS = set("emb sub65_moe_streams sub66_gdp_streams sub67_moe_topk_ids sub67_moe_topk_weights sub67_moe_shared sub67_moe_streams final_normed logits".split())


class MemoryStatus(ctypes.Structure):
    _fields_ = [("length", ctypes.c_uint32), ("load", ctypes.c_uint32),
                ("total", ctypes.c_uint64), ("available", ctypes.c_uint64),
                ("other", ctypes.c_uint64 * 5)]


def guard(initial=False):
    mem = MemoryStatus()
    mem.length = ctypes.sizeof(mem)
    if not ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)):
        raise OSError("memory query failed")
    if ((LAB/"pause.flag").exists() or mem.available < (70 if initial else 20)*2**30
            or shutil.disk_usage(LAB).free < 10*2**30):
        raise SystemExit(75)
    return mem.available//2**30


def check_prefix(old, new):
    for field in sorted(FIELDS):
        name = field+".npy"
        if not np.array_equal(np.load(old/name), np.load(new/name)):
            raise ValueError(f"prefix drift at {old.name}/{field}")


@torch.inference_mode()
def run(key, limit):
    torch.set_num_threads(2)
    guard(True)
    source = LAB/("hold_"+key)
    dest = LAB/("answer_"+key)
    tokens = list(map(int,(source/"ids.txt").read_text().split(",")))
    control = json.loads(Path(f"bench/m5_stream_reserve_hold_{key}.json").read_bytes())["control"]
    if hashlib.sha256(np.asarray(tokens,dtype="<i8").tobytes()).hexdigest() != control["input_sha256"]:
        raise ValueError("unexpected input")
    release = Path.home()/".cache/inferensmotor/mistral5-nano-release"
    model = ref.Model(ref.Store(release), json.loads((release/"params.json").read_bytes()), keep_weights=True)
    model.dump_only = FIELDS
    dest.mkdir()
    shutil.copyfile(source/"ids.txt", dest/"ids.txt")
    start = time.monotonic()
    logits = model.forward(tokens, dest)
    check_prefix(source, dest)
    for i in range(limit):
        free = guard()
        token = int(logits[-1].argmax())
        step = f"gen{i:03d}"
        logits = model.forward([token], dest/step)
        if i < 12:
            check_prefix(source/step, dest/step)
        if i == 11 or (i+1)%10 == 0 or token == 2:
            print(key, i+1, "steps", round(time.monotonic()-start,1), "seconds", free, "GiB free", flush=True)
        if token == 2:
            break
    summary = dict(steps=i+1, eos=token==2, seconds=time.monotonic()-start)
    (dest/"complete.json").write_text(json.dumps(summary)+"\n")
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("key", choices=["code","tool","sv"])
    p.add_argument("--limit", type=int, default=192)
    args = p.parse_args()
    if not 12 <= args.limit <= 256:
        p.error("expected a bounded trace of 12 to 256 steps")
    run(args.key, args.limit)
