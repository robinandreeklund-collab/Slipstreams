"""Writes hot-vocabulary lists (int32 token ids, ascending) chosen from training-prompt head statistics.

  python tools/make_hot_vocab.py <model.safetensors> <states-train.bin> <out dir>
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ref"))
from qwen35_ref import Checkpoint, bf16  # noqa: E402

H = 2048
ck = Checkpoint(sys.argv[1])
W = ck.linear("embed_tokens").astype(np.float32)
wn = ck.raw("norm.weight").astype(np.float64)
d = np.fromfile(sys.argv[2], dtype=np.float32).reshape(-1, 2, H)
v = bf16(d[:, 0].astype(np.float64) + d[:, 1]).astype(np.float64)
x = bf16(wn * (v / np.sqrt((v * v).mean(axis=1, keepdims=True) + 1e-6))).astype(np.float32)
logits = x @ W.T
score = np.sort(logits, axis=0)[-len(logits) // 10:].mean(axis=0)      # mean of each row's top-decile logits
order = np.argsort(-score)
for n in (32768, 65536):
    ids = np.sort(order[:n]).astype(np.int32)
    path = os.path.join(sys.argv[3], f"hot-{n // 1024}k.bin")
    ids.tofile(path)
    print(path, len(ids))
