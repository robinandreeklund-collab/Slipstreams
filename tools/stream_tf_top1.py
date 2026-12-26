"""Top-1 agreement of a server's next token with the float model, on the positions of tools/stream_eval4.py.

For a server that returns no logprobs, KL cannot be measured, but the top-1 agreement on the same positions can:
for every scored position p of every document, the prompt is the document's first p + 1 tokens and the server is
asked for one token at temperature 0; that token is compared with the argmax of the float model's logits at p. This
is the "top-1 same" column of stream_eval4.py, measured the same way for both engines.

  python tools/stream_tf_top1.py <eval dir> <model dir> <base url> <model name> [concurrent requests] [--text]

<eval dir> is the out dir of stream_eval4.py (tokens.json and logits-float.npy). The prompt is sent as a list of token
ids; with --text it is sent as decoded text instead (the server tokenizes again, which can differ at the edges).
The answer is compared as text: the decoded float argmax against the text the server returns.
"""
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np


def main(eval_dir, mdir, url, model, conc=16, as_text=False):
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(os.path.join(mdir, "tokenizer-compat", "tokenizer.json"))
    meta = json.load(open(os.path.join(eval_dir, "tokens.json")))
    docs, skip = meta["docs"], meta["skip"]
    ref = np.load(os.path.join(eval_dir, "logits-float.npy"), mmap_mode="r")
    per = len(docs[0]) - skip
    docs = docs[:len(ref) // per]
    jobs = []
    for di, ids in enumerate(docs):
        for j in range(skip, len(ids)):
            top = int(np.argmax(ref[di * per + j - skip]))
            jobs.append((di, j, ids[:j + 1], top))

    def ask(job):
        di, j, prompt, top = job
        body = {"model": model, "prompt": tok.decode(prompt) if as_text else prompt, "max_tokens": 1, "temperature": 0}
        req = urllib.request.Request(url.rstrip("/") + "/v1/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        for attempt in range(3):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    return json.load(r)["choices"][0]["text"]
            except Exception as e:  # noqa: BLE001
                err = e
                time.sleep(1 + attempt)
        return f"<error {err}>"

    t0 = time.time()
    with ThreadPoolExecutor(int(conc)) as ex:
        got = list(ex.map(ask, jobs))
    want = [tok.decode([top]) for *_, top in jobs]
    errors = sum(g.startswith("<error") for g in got)
    same = np.array([g == w for g, w in zip(got, want)])
    doc = np.array([d for d, *_ in jobs])
    nd = len(docs)
    per_doc = np.bincount(doc, same, nd) / np.bincount(doc, minlength=nd)
    print(f"{len(jobs)} positions in {nd} documents, {errors} failed requests, {time.time() - t0:.0f} s")
    print(f"top-1 same as float: {100 * same.mean():.1f} % +- {100 * per_doc.std(ddof=1) / np.sqrt(nd):.1f} (over documents)")
    json.dump([{"doc": d, "pos": j, "float": w, "server": g} for (d, j, _, _), w, g in zip(jobs, want, got)],
              open(os.path.join(eval_dir, "server-top1.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--text"]
    main(*args, as_text="--text" in sys.argv)
