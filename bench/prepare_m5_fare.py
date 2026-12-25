"""Prepare and verify the paired fare prompts, reusing the Swedish prefill."""
import argparse
import hashlib
import json
from pathlib import Path

from mistral_common.tokens.tokenizers.tekken import Tekkenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite",choices=["fare","dispatch","transfer","breadth","confirm","calwide","calplus"],default="fare")
    suite = parser.parse_args().suite
    folder = Path(__file__).resolve().parent
    lab = folder.parent/".stream-lab"
    tk = Tekkenizer.from_file(Path.home()/".cache/inferensmotor/mistral5-nano-release/tekken.json")
    plan = json.loads((folder/"m5_stream_reserve_plan.json").read_bytes())
    prompts = json.loads((folder/f"m5_stream_{suite}.json").read_bytes())
    if set(prompts) != {suite+"_"+lang for lang in "en sv de fr es zh ja ar".split()}:
        raise ValueError("language coverage")
    digests = {}
    for key, text in prompts.items():
        body = tk.encode(text, bos=False, eos=False)
        if tk.decode(body) != text:
            raise ValueError(f"{key} tokenizer drift")
        ids = plan["header"]["tokens"] + body + [4]
        d = lab/("hold_sv" if key == "fare_sv" else key)
        if not d.exists() and key != "fare_sv":
            d.mkdir()
            with (d/"ids.txt").open("x") as f:
                f.write(",".join(map(str,ids)))
        if list(map(int,(d/"ids.txt").read_text().split(","))) != ids:
            raise ValueError(f"{key} input mismatch")
        digests[key] = hashlib.sha256(b"".join(i.to_bytes(8,"little") for i in ids)).hexdigest()
        print(key, len(ids))
    if len(set(digests.values())) != 8:
        raise ValueError("coverage")
    if suite in ("breadth","confirm","calwide","calplus"):
        excluded = {plan["calibration_ids_sha256"],*plan["additional_calibration_sha256"]}
        for prior in ("fare","dispatch","transfer"):
            excluded.update(json.loads((folder/f"m5_stream_{prior}_ids.json").read_bytes()).values())
        for path in lab.glob("*/ids.txt"):
            if path.parent.name in digests:
                continue
            ids = list(map(int,path.read_text().split(",")))
            excluded.add(hashlib.sha256(b"".join(i.to_bytes(8,"little") for i in ids)).hexdigest())
        if excluded.intersection(digests.values()):
            raise ValueError(f"duplicate {suite} fixture")
    file = folder/f"m5_stream_{suite}_ids.json"
    if not file.exists():
        with file.open("x") as f:
            json.dump(digests, f, indent=2)
            f.write("\n")
    if json.loads(file.read_bytes()) != digests:
        raise ValueError("tokenization drift")


if __name__ == "__main__":
    main()
