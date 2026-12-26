"""Reference tokens for a model without TensorFold: greedy continuations of the golden prompts from the numpy
reference, in the format engine/compare.py reads (ref_ids, ref_margins).

  python ref/make_ref.py <model dir> <out json> [new tokens] [number of prompts]
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tokenizers import Tokenizer  # noqa: E402

from golden import PROMPTS  # noqa: E402
from qwen35_ref import Model  # noqa: E402

model_dir, out = sys.argv[1], sys.argv[2]
n_new = int(sys.argv[3]) if len(sys.argv) > 3 else 48
prompts = PROMPTS[:int(sys.argv[4])] if len(sys.argv) > 4 else PROMPTS
tok = Tokenizer.from_file(os.path.join(model_dir, "tokenizer.json"))
t0 = time.time()
m = Model(model_dir)
print(f"reference loaded in {time.time() - t0:.0f} s", flush=True)
rows = []
for p in prompts:
    ids = tok.encode(p, add_special_tokens=False).ids
    t0 = time.time()
    got, margins = m.generate(ids, n_new)
    rows.append({"prompt": p, "prompt_ids": ids, "ref_ids": got, "tf_ids": got, "ref_text": tok.decode(got),
                 "ref_margins": [round(float(v), 4) for v in margins]})
    print(f"{(time.time() - t0) / (len(ids) + len(got)):.1f} s/token  {p[:30]!r} -> {tok.decode(got)[:70]!r}", flush=True)
    json.dump(rows, open(out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
