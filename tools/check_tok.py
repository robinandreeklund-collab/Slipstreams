"""Check engine/tok.h against the reference tokenizer: python tools/check_tok.py <model dir> <packed dir> <tok_test exe>.

With a tiktoken.model in the model directory (Qwen4) the reference is tiktoken, built the way the model's own
tokenizer builds it, and both encodings are checked: data (control tokens not matched) and scaffolding (matched)."""
import base64, glob, json, os, random, struct, subprocess, sys, tempfile, unicodedata

model, packed, exe = sys.argv[1:4]
native = os.path.exists(model + "/tiktoken.model")
if native:
    import tiktoken
    ranks = {base64.b64decode(t): int(r) for t, r in (l.split() for l in open(model + "/tiktoken.model", "rb").read().splitlines() if l)}
    known = {int(i): t["content"] for i, t in json.load(open(model + "/tokenizer_config.json", encoding="utf-8"))["added_tokens_decoder"].items()}
    n_ids = json.load(open(model + "/config.json"))["text_config"]["vocab_size"]
    pat = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    enc = tiktoken.Encoding(name="qwen4", pat_str=pat, mergeable_ranks=ranks, special_tokens={known.get(i, f"<|reserved_token_{i}|>"): i for i in range(len(ranks), n_ids)})
else:
    from tokenizers import Tokenizer
    ref = Tokenizer.from_file(model + "/tokenizer.json")
rnd = random.Random(1)
cases = ["", " ", "  ", "\n", " \n", "\n\n ", "a", "The capital of France is", "don't I'LL they'Ve it'S x'd 'Tis", "  leading and trailing  ",
         "tabs\tand\r\nnewlines\n\n\nend ", "1234567890 3.14 1e-5", "x = y**2 + (a[i] - b) // 7;  # comment\n", "<|im_start|>user\nHej!<|im_end|>\n<|im_start|>assistant\n",
         "<think>\n\n</think>\n\nok", "<|endoftext|><|endoftext|>", "< |im_start|> <|im_start", "Stockholm är huvudstad i Sverige och ligger vid Mälaren.",
         "e\u0301 a\u030a o\u0308 \u0041\u030a n\u0303 A\u0308\u0301 q\u0323\u0307 q\u0307\u0323", "\u1100\u1161\u11a8 \ud55c\uad6d\uc5b4 \uac00\u11a8", "日本語のテキスト、中文文本。한국어",
         "emoji 😀👍🏽 👨‍👩‍👧 ✈️", "\u00a0nbsp\u2003em\u3000ideo\u2028ls \u0085nel", "ſ'ſ it'ſ", "١٢٣ ⅓ ② x²", "a\u0300\u0301\u0302b", "\u0301start", "naïve café coöperate",
         "!!!???...   ---\n\n", " ,.;:", "\r\r\n \t \n x", "word " * 40, " " * 37 + "x", "\n" * 9, "\t\t\tif (a) {\n\t\t\t\treturn;\n\t\t\t}\n"]
files = [f for f in glob.glob("*.md") + glob.glob("engine/*.py") + glob.glob("tools/*.py") + glob.glob("engine/v2.cu")]
texts = [open(f, encoding="utf-8").read() for f in files]
for t in texts:
    cases.append(t[:20000])
    for _ in range(150):
        a = rnd.randrange(len(t)); cases.append(t[a:a + rnd.randrange(1, 300)])
pool = [chr(c) for c in list(range(32, 127)) * 3 + list(range(0xa0, 0x250)) + list(range(0x300, 0x370)) + list(range(0x370, 0x400)) + list(range(0x400, 0x460))
        + list(range(0x5d0, 0x5eb)) + list(range(0x600, 0x670)) + list(range(0x900, 0x970)) + list(range(0xe00, 0xe50)) + list(range(0x1100, 0x1200))
        + list(range(0x2000, 0x2070)) + list(range(0x3040, 0x30a0)) + list(range(0x4e00, 0x4e80)) + list(range(0xac00, 0xac80)) + list(range(0x1f600, 0x1f620))
        + [9, 10, 13, 10, 32, 32, 32, 39, 39]]
for _ in range(3000):
    cases.append("".join(rnd.choice(pool) for _ in range(rnd.randrange(1, 40))))
for _ in range(1500):
    cases.append("".join(rnd.choice(" \t\n\r'abcSTdlLvVeEmMrR.,1x\u00e5\u0301<|>") for _ in range(rnd.randrange(1, 24))))
# Long text that never splits, which tok.h merges in another way than a word (bpe_long): on both sides of 128 bytes, and far over.
long_ = [list("ACGT"), [chr(c) for c in range(97, 123)], ["ภาษา", "เป็น", "ระ", "ที่", "เสียง"], [chr(c) for c in range(0x4e00, 0x5a00)], [chr(c) for c in range(0x3041, 0x3097)], ["="], [" "], ["\n"], list("-=.*#/|"), ["😀", "👍", "🏽"]]
for parts in long_:
    for n in [124, 125, 126, 127, 128, 129, 130, 131, 132] + [rnd.randrange(100, 4000) for _ in range(20)] + [20000]:
        s = ""
        while len(s.encode("utf-8")) < n:
            s += "".join(rnd.choice(parts) for _ in range(max(1, (n - len(s.encode("utf-8"))) // 16)))
        cases.append(s); cases.append("so " + s + " end")
d = tempfile.mkdtemp()
with open(d + "/in.bin", "wb") as f:
    f.write(struct.pack("<I", len(cases)))
    for c in cases:
        b = c.encode("utf-8"); f.write(struct.pack("<I", len(b)) + b)
bad_all = 0
for mode in (["plain", "special"] if native else ["special"]):
    subprocess.run([exe, packed + "/tok.bin", d + "/in.bin", d + "/out.bin"] + (["plain"] if mode == "plain" else []), check=True)
    raw = open(d + "/out.bin", "rb").read(); p = 0; bad = 0; total = 0
    for c in cases:
        n = struct.unpack_from("<I", raw, p)[0]; p += 4
        ids = list(struct.unpack_from("<%dI" % n, raw, p)); p += 4 * n
        if native:
            want = enc.encode(c, disallowed_special=()) if mode == "plain" else enc.encode(c, allowed_special="all")
        else:
            want = ref.encode(c, add_special_tokens=False).ids
        total += len(want)
        if ids != want:
            bad += 1
            if bad <= 8:
                k = next((i for i, (a, b) in enumerate(zip(ids, want)) if a != b), min(len(ids), len(want)))
                show = (lambda x: ascii(enc.decode_single_token_bytes(x))) if native else (lambda x: ascii(ref.decode([x], skip_special_tokens=False)))
                print("MISMATCH", ascii(c[:80]), "at", k, "got", ids[max(0, k - 2):k + 4], "want", want[max(0, k - 2):k + 4], [show(x) for x in want[max(0, k - 2):k + 4]])
    print(f"{mode}: {len(cases)} strings, {total} tokens, {bad} mismatches")
    bad_all += bad
sys.exit(1 if bad_all else 0)
