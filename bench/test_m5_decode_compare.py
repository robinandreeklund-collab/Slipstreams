import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

compare = runpy.run_path(str(Path(__file__).with_name("m5_decode_compare.py")))["compare"]


class DecodeComparison(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        folders = (root / "a", root / "b")
        for folder in folders:
            folder.mkdir()
            for case in ("conv", "prose", "struct"):
                (folder / f"{case}.ids").write_text("1,2,3")
                (folder / f"{case}.txt").write_text("sample")
        self.args = SimpleNamespace(
            prompts=folders, texts=folders,
            basalt=[p / "basalt.log" for p in folders],
            slipstream=[p / "slip.log" for p in folders],
        )
        for path, speed in zip(self.args.basalt, (150, 200)):
            path.write_text("".join(
                f"  run 1 {case}  {speed} tok/s, 12 tokens\n"
                for case in ("conv", "struct", "prose")))
        for path, speed in zip(self.args.slipstream, (100, 125)):
            path.write_text("".join(
                f"{case}: 10 tokens (stop), server {speed} tok/s, client 99 tok/s\n"
                for case in ("conv", "struct", "prose")))

    def test_denominators_and_different_engine_lengths(self):
        row = compare(self.args)["struct"]
        self.assertEqual(row["increase_to_match_spec_pct"], 60)
        self.assertEqual(row["slipstream_spec_gain_pct"], 25)
        self.assertEqual(row["basalt_spec"]["tokens"], 12)

    def test_rejects_bad_inputs(self):
        for path, bad in [
            (self.args.prompts[1] / "conv.ids", "1,3,2"),
            (self.args.texts[1] / "struct.txt", "different"),
            (self.args.basalt[0], ""),
            (self.args.basalt[1], self.args.basalt[1].read_text() * 2),
            (self.args.slipstream[0], self.args.slipstream[0].read_text().replace("10 tokens", "11 tokens")),
        ]:
            with self.subTest(path=path):
                original = path.read_bytes()
                path.write_text(bad)
                with self.assertRaises(ValueError):
                    compare(self.args)
                path.write_bytes(original)


if __name__ == "__main__":
    unittest.main()
