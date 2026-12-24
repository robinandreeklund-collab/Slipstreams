"""Verify frozen prompts and classify greedy agreement without exposing hidden text."""
import json
from pathlib import Path

from mistral_common.tokens.tokenizers.tekken import Tekkenizer


def main():
    folder = Path(__file__).resolve().parent
    dumps = folder.parent / ".stream-lab"
    tk = Tekkenizer.from_file(Path.home()/".cache/inferensmotor/mistral5-nano-release/tekken.json")
    plan = json.loads((folder/"m5_stream_reserve_plan.json").read_bytes())
    prompts = json.loads((folder/"m5_stream_holdout.json").read_bytes())
    for key, text in prompts.items():
        ids = plan["header"]["tokens"] + tk.encode(text, bos=False, eos=False) + [4]
        if ids != list(map(int,(dumps/key/"ids.txt").read_text().split(","))):
            raise ValueError(f"{key} input mismatch")
        if tk.eos_id != 2 or tk.id_to_piece(34) != "[THINK]" or tk.id_to_piece(35) != "[/THINK]":
            raise ValueError("unexpected control tokens")
        print(key, len(ids), "prompt verified")
        report = folder/f"m5_stream_reserve_{key}.json"
        if not report.exists():
            print("pending replay")
            continue
        top = json.loads(report.read_bytes())["forced_top1"]
        ref = top["original"]
        if len(ref) != 12 or len(top["sensitivity"]) != 12:
            raise ValueError("incomplete trace")
        stop = ref.index(2)+1 if 2 in ref else len(ref)
        prefix = ref[:stop]
        mismatch = next((i for i in range(stop) if ref[i] != top["sensitivity"][i]), None)
        print("first mismatch (zero-based)", mismatch, "EOS", 2 in prefix,
              "open reasoning", prefix.count(34) > prefix.count(35))


if __name__ == "__main__":
    main()
