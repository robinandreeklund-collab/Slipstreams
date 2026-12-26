"""Ranks the output layer's sets of sixteen rows by how often their tokens occur in a corpus, for the drafter's head.

  python tools/hot_sets4.py texts <corpus.jsonl.gz> <texts out>          every text and message, zero-separated
  tools/tok_count.exe <packed dir>/tok.bin <texts> <counts>              the engine's own tokenizer counts them
  python tools/hot_sets4.py rank <counts> <n ids> <out file>

The drafter's head can run over a list of sets instead of all of them (k_mmq's glist): the ones whose tokens a reply
mostly needs. The out file is int32: the number of sets, then every set id, most frequent first (sets with no token
seen follow in id order).
"""
import gzip, json, sys

import numpy as np

if sys.argv[1] == "texts":
    n = 0
    with gzip.open(sys.argv[2], "rt", encoding="utf-8") as f, open(sys.argv[3], "wb") as o:
        for line in f:
            d = json.loads(line)
            parts = [d["text"]] if d.get("text") else []
            parts += [m["content"] for m in d.get("messages") or [] if isinstance(m, dict) and isinstance(m.get("content"), str) and m["content"]]
            for p in parts:
                o.write(p.replace("\0", " ").encode("utf-8") + b"\0"); n += 1
    print(n, "texts")
else:
    cnt = np.fromfile(sys.argv[2], dtype=np.int64)
    n_ids = int(sys.argv[3]); out = sys.argv[4]
    c = np.zeros(n_ids, np.int64); c[:min(n_ids, len(cnt))] = cnt[:n_ids]
    nset = (n_ids + 15) // 16
    sc = np.zeros(nset * 16, np.int64); sc[:n_ids] = c
    sc = sc.reshape(nset, 16).sum(axis=1)
    order = np.lexsort((np.arange(nset), -sc)).astype(np.int32)
    tot = c.sum()
    print(f"{tot} tokens, {(sc > 0).sum()} of {nset} sets seen")
    for s in (1024, 2048, 3072, 4096, 6144, 8192):
        print(f"  {s} sets ({s * 16} rows): {100 * sc[order[:s]].sum() / tot:.3f} %")
    with open(out, "wb") as fo:
        np.array([nset], np.int32).tofile(fo); order.tofile(fo)
    print(out)
