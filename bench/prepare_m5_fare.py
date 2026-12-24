"""Prepare and verify the paired fare prompts, reusing the Swedish prefill."""
import hashlib
import json
from pathlib import Path

from mistral_common.tokens.tokenizers.tekken import Tekkenizer


def main():
    folder = Path(__file__).resolve().parent
    lab = folder.parent/".stream-lab"
    tk = Tekkenizer.from_file(Path.home()/".cache/inferensmotor/mistral5-nano-release/tekken.json")
    plan = json.loads((folder/"m5_stream_reserve_plan.json").read_bytes())
    prompts = json.loads((folder/"m5_stream_fare.json").read_bytes())
    digests = {}
    for key, text in prompts.items():
        ids = plan["header"]["tokens"] + tk.encode(text, bos=False, eos=False) + [4]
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
    file = folder/"m5_stream_fare_ids.json"
    if not file.exists():
        with file.open("x") as f:
            json.dump(digests, f, indent=2)
            f.write("\n")
    if json.loads(file.read_bytes()) != digests:
        raise ValueError("tokenization drift")


if __name__ == "__main__":
    main()
