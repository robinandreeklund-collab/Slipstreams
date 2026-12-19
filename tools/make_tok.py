"""Tokenizer tables for engine/serve.cu: <packed dir>/tok.bin from a model's tokenizer.json.

    python tools/make_tok.py <model dir with tokenizer.json> <packed dir>
    python tools/make_tok.py <model dir with tiktoken.model and tokenizer_config.json> <packed dir>     (Qwen4)
    python tools/make_tok.py <model dir with tekken.json> <packed dir>                                  (Mistral 5)

From a tiktoken vocabulary the table follows that library (version 2, flags 2): the id of a token is its rank,
every way to split a token into two tokens is a merge whose rank is the id of the result, and nothing is normalized.

A tekken.json (flags 2 | 4) is a tiktoken vocabulary too, with the control tokens BEFORE it: the id of a token is its
rank plus the number of control tokens. Its pattern is another one (engine/tok.h, piece_tekken), which tells upper case
from lower, so the class ranges carry two more bits. Control tokens are never matched in text: the list of added tokens
is empty, and the chat protocol puts their ids in by name.

The file holds what a byte-level BPE tokenizer of the Qwen family needs, with nothing to parse at load time:
token bytes per id, the merges in rank order as id triples, the added (special) tokens, Unicode classes for the
pre-tokenizer's pattern (letter, mark, number, white space) and the tables of NFC normalization.

Layout (little-endian u32 unless noted):
    magic 'SLTK', version 1, or version 2 followed by flags (1 = NFC-normalize, 2 = tiktoken merging, 4 = the Tekken
                                                              pattern; version 1 is flags 1)
    n_ids, offsets[n_ids + 1], blob bytes (padded to 4)       token bytes per id (empty for unused ids)
    flags[n_ids] as u8 (padded to 4)                          1 = added token, 2 = special (skipped when decoding)
    byte_id[256]                                              id of the one-byte token
    n_merges, (a, b, merged)[n_merges]                        rank = index
    n_added, ids[n_added]                                     added tokens, to be matched in the raw text
    n_eos, ids[n_eos]
    n_ranges, (lo, hi, class)[n_ranges]                       class bits: 1 letter, 2 mark, 4 number, 8 white space;
                                                              with flag 4 also 16 upper or title case, 32 lower case
    n_ccc, (code point, class)[n_ccc]                         canonical combining classes that are not 0
    n_dec, (code point, offset, length)[n_dec], n_seq, seq[]  full canonical decompositions
    n_comp, (first, second, composed)[n_comp]                 primary composites, sorted by (first, second)
"""
import base64
import json
import os
import struct
import sys
import unicodedata


def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def from_tiktoken(model):
    """Token bytes, flags, byte ids, merges and added tokens of a tiktoken vocabulary with the specials after it."""
    ranks = {}
    for line in open(model + "/tiktoken.model", "rb").read().splitlines():
        if line:
            t, r = line.split()
            ranks[base64.b64decode(t)] = int(r)
    assert sorted(ranks.values()) == list(range(len(ranks))) and all(bytes([b]) in ranks for b in range(256))
    known = {int(i): t for i, t in json.load(open(model + "/tokenizer_config.json", encoding="utf-8"))["added_tokens_decoder"].items()}
    n_ids = json.load(open(model + "/config.json"))["text_config"]["vocab_size"]
    tok = [b""] * n_ids
    flags = bytearray(n_ids)
    for t, r in ranks.items():
        tok[r] = t
    for i in range(len(ranks), n_ids):
        tok[i] = (known[i]["content"] if i in known else f"<|reserved_token_{i}|>").encode("utf-8")
        flags[i] = 3
    merges = sorted((ranks[t[:k]], ranks[t[k:]], r) for t, r in ranks.items() for k in range(1, len(t)) if t[:k] in ranks and t[k:] in ranks)
    merges.sort(key=lambda m: m[2])
    added = [{"id": i, "content": known[i]["content"]} for i in sorted(known)]
    return tok, flags, [ranks[bytes([b])] for b in range(256)], merges, added


TEKKEN_PATTERN = (r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|"
                  r"\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+")


def from_tekken(model):
    """The same from a tekken.json: control tokens first, then the vocabulary by rank."""
    tj = json.load(open(model + "/tekken.json", encoding="utf-8"))
    cfg = tj["config"]
    assert cfg["pattern"] == TEKKEN_PATTERN, "the pattern differs from the one engine/tok.h implements:\n" + cfg["pattern"]
    ns, n_ids = cfg["default_num_special_tokens"], cfg["default_vocab_size"]
    special = {t["rank"]: t["token_str"] for t in tj["special_tokens"]}
    assert len(special) <= ns and all(0 <= r < ns for r in special)
    ranks = {}
    for t in tj["vocab"][:n_ids - ns]:
        ranks[base64.b64decode(t["token_bytes"])] = t["rank"]
    assert sorted(ranks.values()) == list(range(len(ranks))) and all(bytes([b]) in ranks for b in range(256))
    tok = [b""] * n_ids
    flags = bytearray(n_ids)
    for i in range(ns):
        tok[i] = special.get(i, f"<SPECIAL_{i}>").encode("utf-8")
        flags[i] = 3
    for t, r in ranks.items():
        tok[ns + r] = t
    merges = [(ns + ranks[t[:k]], ns + ranks[t[k:]], ns + r) for t, r in ranks.items() for k in range(1, len(t)) if t[:k] in ranks and t[k:] in ranks]
    merges.sort(key=lambda m: m[2])
    eos = [i for i, t in special.items() if t == "</s>"]
    assert len(eos) == 1
    return tok, flags, [ns + ranks[bytes([b])] for b in range(256)], merges, eos


def main():
    model, packed = sys.argv[1], sys.argv[2]
    if os.path.exists(model + "/tekken.json"):
        tok, flags, byte_id, merges, eos = from_tekken(model)
        write(packed, 2 | 4, tok, flags, byte_id, merges, [], len(tok), eos)
        return
    native = os.path.exists(model + "/tiktoken.model")
    if native:
        tok, flags, byte_id, merges, added = from_tiktoken(model)
        n_ids = len(tok)
    tj = {} if native else json.load(open(model + "/tokenizer.json", encoding="utf-8"))
    if not native:
        main_json(tj, locals_ := {})
        tok, flags, byte_id, merges, added, n_ids = (locals_[k] for k in ("tok", "flags", "byte_id", "merges", "added", "n_ids"))
    write(packed, 2 if native else 0, tok, flags, byte_id, merges, added, n_ids)


def main_json(tj, res):
    assert tj["model"]["type"] == "BPE" and tj["normalizer"] == {"type": "NFC"}, "unexpected tokenizer"
    pat = tj["pre_tokenizer"]["pretokenizers"][0]["pattern"]["Regex"]
    want = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    assert pat == want, "the pre-tokenizer pattern differs from the one engine/serve.cu implements:\n" + pat
    u2b = bytes_to_unicode()
    vocab = tj["model"]["vocab"]
    added = tj["added_tokens"]
    n_ids = max(max(vocab.values()), max(a["id"] for a in added)) + 1
    tok = [b""] * n_ids
    flags = bytearray(n_ids)
    for s, i in vocab.items():
        tok[i] = bytes(u2b[c] for c in s)
    for a in added:
        tok[a["id"]] = a["content"].encode("utf-8")
        flags[a["id"]] = 1 | (2 if a["special"] else 0)
        assert not a["lstrip"] and not a["rstrip"] and not a["single_word"] and not a["normalized"], a
    byte_id = [vocab[c] for c, b in sorted(u2b.items(), key=lambda kv: kv[1])]
    merges = []
    for m in tj["model"]["merges"]:
        a, b = m if isinstance(m, list) else m.split(" ")
        merges.append((vocab[a], vocab[b], vocab[a + b]))
    res.update(tok=tok, flags=flags, byte_id=byte_id, merges=merges, added=added, n_ids=n_ids)


def write(packed, native, tok, flags, byte_id, merges, added, n_ids, eos=None):
    """native: 0 for a tokenizer.json (version 1), otherwise the flags of version 2."""
    if eos is None:
        eos = [a["id"] for a in added if a["content"] in ("<|im_end|>", "<|endoftext|>")]
    fine = bool(native & 4)

    # Unicode classes of the pattern. White space is the Unicode White_Space property, as the regex engine reads \s.
    ws = set([0x85, 0xA0, 0x1680, 0x2028, 0x2029, 0x202F, 0x205F, 0x3000]) | set(range(9, 14)) | {0x20} | set(range(0x2000, 0x200B))
    def cls(cp):
        cat = unicodedata.category(chr(cp))
        c = cat[0]
        case = (16 if cat in ("Lu", "Lt") else 32 if cat == "Ll" else 0) if fine else 0
        return (1 if c == "L" else 2 if c == "M" else 4 if c == "N" else 0) | (8 if cp in ws else 0) | case
    ranges = []
    lo, cur = 0, cls(0)
    for cp in range(1, 0x110000):
        c = cls(cp)
        if c != cur:
            if cur: ranges.append((lo, cp - 1, cur))
            lo, cur = cp, c
    if cur: ranges.append((lo, 0x10FFFF, cur))

    # NFC tables. Hangul syllables are composed and decomposed by arithmetic in the engine.
    ccc = [(cp, unicodedata.combining(chr(cp))) for cp in range(0x110000) if unicodedata.combining(chr(cp))]
    dec, seq, comp = [], [], []
    for cp in range(0x110000):
        if 0xAC00 <= cp <= 0xD7A3: continue
        d = unicodedata.decomposition(chr(cp))
        if not d or d.startswith("<"): continue
        full = [ord(c) for c in unicodedata.normalize("NFD", chr(cp))]
        dec.append((cp, len(seq), len(full))); seq += full
        parts = [int(x, 16) for x in d.split()]
        if len(parts) == 2 and unicodedata.normalize("NFC", chr(parts[0]) + chr(parts[1])) == chr(cp):
            comp.append((parts[0], parts[1], cp))
    comp.sort()

    out = bytearray(b"SLTK") + (struct.pack("<II", 2, native) if native else struct.pack("<I", 1))
    def u32s(v): out.extend(struct.pack("<%dI" % len(v), *v))
    def pad():
        while len(out) % 4: out.append(0)
    offs, blob = [0], bytearray()
    for t in tok:
        blob += t; offs.append(len(blob))
    u32s([n_ids]); u32s(offs); out.extend(blob); pad()
    out.extend(flags); pad()
    u32s(byte_id)
    u32s([len(merges)]); u32s([x for m in merges for x in m])
    u32s([len(added)]); u32s([a["id"] for a in added])
    u32s([len(eos)]); u32s(eos)
    u32s([len(ranges)]); u32s([x for r in ranges for x in r])
    u32s([len(ccc)]); u32s([x for r in ccc for x in r])
    u32s([len(dec)]); u32s([x for r in dec for x in r]); u32s([len(seq)]); u32s(seq)
    u32s([len(comp)]); u32s([x for r in comp for x in r])
    os.makedirs(packed, exist_ok=True)
    open(packed + "/tok.bin", "wb").write(out)
    print(f"{packed}/tok.bin: {len(out) / 1e6:.1f} MB, {n_ids} ids, {len(merges)} merges, {len(added)} added tokens, "
          f"{len(ranges)} class ranges, {len(dec)} decompositions, {len(comp)} composites, eos {eos}")


if __name__ == "__main__":
    main()
