"""Packs Qwen4-35B-A3B's multi-token-prediction head (the mtp.* tensors) as a side file of a packed model, for the
engine's --mtp drafter (engine/q4.cu, Mtp).

  python -I tools/pack_mtp4.py <model dir> <packed dir> [tag] [--beam 64] [--enc <trellis_enc.exe>]

Writes <packed dir>/q-<tag>.bin / .txt (tiles, default tag "mtp") and <packed dir>/<tag>-dense.bin / .txt; nothing
else in the folder is touched. Plain coding, as pack_q4.py does: every weight rounded towards the original, no
calibration statistics (the experts too), code t4 (the engine's tile code 4) for every matrix.

The head is one attention layer of the main model's form, so its matrices and small tensors are packed under the
same names the engine reads a layer by, with "M" for the layer index (M.a.mix, M.qkv, M.o, M.m.mix, M.sgu, M.sdown,
M.egu, M.edown; M.a.hcn ... M.sgate), and two more:

  M.fc     [H][2H]   fc_hidden and fc_embedding side by side: the head's input for stream s is
                     fc_hidden rms(h_s) + fc_embedding rms(embed(next token)) = M.fc [rms(h_s); rms(embed)]
  M.mixer  [R][4H]   hyper_connection_mixer (no inject), the head's own final mixer; then the main model's head
  dense:   M.nh, M.ne (pre_fc_norm_hidden, pre_fc_norm_embedding, as 1 + weight), M.mixer.hcn, M.mixer.mixu.
"""
import argparse
import json
import os
import sys
import tempfile
import time
import zlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "engine"))
import pack_q4  # noqa: E402
import qformat as qf  # noqa: E402

Rows = pack_q4.Rows


def matrices(ck, cfg):
    H, HC, E, I = cfg["hidden_size"], cfg["hc_count"], cfg["num_experts"], cfg["moe_intermediate_size"]
    p = "mtp.layers.0."
    out = []

    def mix(name, pre, inject=True):
        r = Rows(HC * H).tensor(ck, pre + "input_mix_weight_down.weight")
        if inject:
            r.tensor(ck, pre + "block_inject_weight.weight")
            r.zeros(-r.n % 16)
        out.append((name, name, r))

    fh, fht = ck.raw("mtp.fc_hidden.weight")
    fe, fet = ck.raw("mtp.fc_embedding.weight")
    assert fh.shape == (H, H) and fe.shape == (H, H), (fh.shape, fe.shape)
    out.append(("M.fc", "M.fc", Rows(2 * H).add(H, lambda r0, r1: np.concatenate((pack_q4.to_f32(fh[r0:r1], fht), pack_q4.to_f32(fe[r0:r1], fet)), axis=1))))
    mix("M.a.mix", p + "attn_hyper_connection.")
    a = p + "self_attn."
    r = Rows(H)
    for part in ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj"):
        r.tensor(ck, a + part + ".weight")
    out.append(("M.qkv", "M.qkv", r))
    out.append(("M.o", "M.o", Rows(ck.entry(a + "o_proj.weight")[3][1]).tensor(ck, a + "o_proj.weight")))
    mix("M.m.mix", p + "mlp_hyper_connection.")
    m = p + "mlp."
    sg, sgt = ck.raw(m + "shared_expert.gate_proj.weight")
    su, sut = ck.raw(m + "shared_expert.up_proj.weight")
    SI = sg.shape[0]
    out.append(("M.sgu", "M.gu", Rows(H, 2 * SI).add(2 * SI, lambda r0, r1: pack_q4.woven(pack_q4.to_f32(sg, sgt), pack_q4.to_f32(su, sut))[r0:r1])))
    out.append(("M.sdown", "M.down", Rows(SI).tensor(ck, m + "shared_expert.down_proj.weight")))
    gu, gut = ck.raw(m + "experts.gate_up_proj")
    dn, dnt = ck.raw(m + "experts.down_proj")
    assert gu.shape == (E, 2 * I, H) and dn.shape == (E, H, I), (gu.shape, dn.shape)

    def egu(r0, r1):
        w = pack_q4.to_f32(gu[r0 // (2 * I):r1 // (2 * I)], gut)
        return np.ascontiguousarray(w.reshape(-1, 2, I, H).transpose(0, 2, 1, 3).reshape(-1, H))

    out.append(("M.egu", "M.gu", Rows(H, 2 * I).add(E * 2 * I, egu)))
    out.append(("M.edown", "M.down", Rows(I, H).add(E * H, lambda r0, r1: pack_q4.to_f32(dn[r0 // H:r1 // H], dnt).reshape(-1, I))))
    mix("M.mixer.mix", "mtp.hyper_connection_mixer.", inject=False)
    return out


def dense(ck, out_dir, tag):
    blob = open(os.path.join(out_dir, f"{tag}-dense.bin"), "wb")
    manifest = []

    def put(name, arr):
        blob.write(b"\0" * ((-blob.tell()) % pack_q4.ALIGN))
        data = np.ascontiguousarray(arr).tobytes()
        manifest.append((name, blob.tell(), len(data)))
        blob.write(data)

    def f32(name, src, one=False):
        put(name, ck.f32(src) + np.float32(1.0) if one else ck.f32(src))

    def bf16(name, src):
        a, dt = ck.raw(src)
        put(name, a if dt == "BF16" else pack_q4.bf16_bits(pack_q4.to_f32(a, dt)))

    def hyper(name, pre):
        f32(name + "hcn", pre + "hc_norm.weight", one=True)
        bf16(name + "mixu", pre + "input_mix_weight_up.weight")

    p = "mtp.layers.0."
    hyper("M.a.", p + "attn_hyper_connection.")
    hyper("M.m.", p + "mlp_hyper_connection.")
    a = p + "self_attn."
    f32("M.q_norm", a + "q_norm.weight", one=True)
    f32("M.k_norm", a + "k_norm.weight", one=True)
    f32("M.iq_norm", a + "indexer.q_layernorm.weight", one=True)
    f32("M.ik_norm", a + "indexer.k_layernorm.weight", one=True)
    f32("M.router", p + "mlp.gate.weight")
    f32("M.sgate", p + "mlp.shared_expert_gate.weight")
    hyper("M.mixer.", "mtp.hyper_connection_mixer.")
    f32("M.nh", "mtp.pre_fc_norm_hidden.weight", one=True)
    f32("M.ne", "mtp.pre_fc_norm_embedding.weight", one=True)
    total = blob.tell()
    blob.close()
    with open(os.path.join(out_dir, f"{tag}-dense.txt"), "w") as f:
        for name, off, size in manifest:
            f.write(f"{name} {off} {size}\n")
    print(f"dense: {len(manifest)} tensors, {total / 1e6:.1f} MB", flush=True)


def code_plain(code, wt, beam, tmp):
    """stream_pack4.code_plain: rotated rows wt [n, K] -> tile bytes, row scales, squared error, squared weights."""
    n, k = wt.shape
    centre, unit = qf.CODES[code][4:6]
    s = np.sqrt((wt.astype(np.float64) ** 2).mean(axis=1)).astype(np.float32)
    s = np.where(s == 0, np.float32(2.0 ** -14), s)
    tg = qf.to_steps(wt / (s[:, None] * np.float32(unit)) + np.float32(centre))
    ch = pack_q4.encode(code, tg, beam, tmp)
    c = qf.coarse_values(code, ch).astype(np.float32)
    f = np.clip(np.rint((tg - c) / 4.0), 0, 3) if qf.FINE[code] else np.zeros_like(c)
    wd = qf.pack_words(code, ch, f.astype(np.uint8))
    q = qf.unpack_words(code, wd)
    assert np.array_equal(q, c + 4.0 * f)
    d = (qf.from_steps(q, n, k) - np.float32(centre)) * (s[:, None] * np.float32(unit)) - wt
    return qf.tile_bytes(wd), s * np.float32(unit / np.sqrt(qf.block_of(k))), float((d.astype(np.float64) ** 2).sum()), float((wt.astype(np.float64) ** 2).sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("out")
    ap.add_argument("tag", nargs="?", default="mtp")
    ap.add_argument("--beam", type=int, default=64)
    ap.add_argument("--enc", default=pack_q4.ENC)
    a = ap.parse_args()
    pack_q4.ENC = a.enc
    cfg = json.load(open(os.path.join(a.model, "config.json")))["text_config"]
    ck = pack_q4.Checkpoint(a.model)
    for must in ("q-%s.bin" % a.tag, "%s-dense.bin" % a.tag):
        assert must not in ("q-s4.bin", "q4-dense.bin"), "never over the main model's files"
    dense(ck, a.out, a.tag)
    code = "t4"
    bpath, mpath = os.path.join(a.out, f"q-{a.tag}.bin"), os.path.join(a.out, f"q-{a.tag}.txt")
    blob, man = open(bpath, "wb"), open(mpath, "w")

    def put(name, arr):
        blob.write(b"\0" * ((-blob.tell()) % pack_q4.ALIGN))
        data = np.ascontiguousarray(arr).tobytes()
        man.write(f"{name} {blob.tell()} {len(data)}\n")
        blob.write(data)

    t0 = time.time()
    with tempfile.TemporaryDirectory() as tmp:
        for name, sign_name, rows in matrices(ck, cfg):
            n, k = rows.n, rows.k
            assert n % 16 == 0 and k % 512 == 0 and rows.unit % 16 == 0, (name, n, k)
            block = qf.block_of(k)
            sg = np.random.default_rng(zlib.crc32(sign_name.encode())).choice(np.array([-1.0, 1.0], np.float32), k)
            words, rs, e2, w2 = [], [], 0.0, 0.0
            step = max(rows.unit, (1 << 25) // k // rows.unit * rows.unit)
            for r0 in range(0, n, step):
                wt = qf.fwht(np.ascontiguousarray(rows.get(r0, min(n, r0 + step)) * sg[None, :], np.float32), block) * np.float32(1.0 / np.sqrt(block))
                q, r, e, w = code_plain(code, wt, a.beam, tmp)
                words.append(q)
                rs.append(r)
                e2 += e
                w2 += w
            put(name + ".Q", np.concatenate(words, axis=0))
            put(name + ".R", np.concatenate(rs))
            put(name + ".G", sg)
            blob.flush()
            man.flush()
            print(f"{name:<12} {code:<5} [{n:>7} x {k:>5}] weight error {100 * e2 / max(w2, 1e-30):6.3f} %  {time.time() - t0:7.0f} s", flush=True)
    total = blob.tell()
    blob.close()
    man.close()
    print(f"{a.tag}: {total / 1e6:.1f} MB of tiles", flush=True)


if __name__ == "__main__":
    main()
