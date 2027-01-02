"""Packs the DFlash2 block drafter of Qwen4-35B-A3B for the engine: the same trellis-coded tiles as the target
(engine/pack_q4.py, read by the kernel k_mmq), so the drafter's products use the engine's own matrix kernel.

  python -I tools/pack_dflash.py <drafter dir> <packed dir> <tag> [codes] [--beam 64]

The drafter is not a language model of its own. It shares the target's embedding, head and tokenizer, reads the
target's hidden states at layers 19, 23, 27, 31 and 35, and predicts a whole block of eight positions in ONE pass:
position 0 carries the token the target has settled and positions 1 to 7 carry <|MASK|> (248077). So a round of
speculation costs one small forward pass, not one a guessed token.

Matrices, in the order the engine reads them (N rows in sets of 16, K columns in tiles of 512):

  fc           [H][5H]      the five taps, concatenated, down to one hidden
  D<i>.qkv     [H + 2Dk][H] q_proj, then k_proj, then v_proj (16 query heads, 2 key/value heads, head dim 128)
  D<i>.o       [H][H]
  D<i>.gu      [2I][H]      rows 2j = gate j, 2j + 1 = up j, the way the engine reads a gate+up matrix
  D<i>.down    [H][I]
  D<i>.ac      [512][H]     attention_conv.kernel_projection: the per-token part of a two-tap convolution
  D<i>.mc      [512][H]     mlp_conv.kernel_projection
  sel          [R][H]       candidate_selector.hidden_projection, R = 256

d-dense.bin / d-dense.txt (name, offset, bytes; f32 unless noted). Norm scales are stored as the factor itself,
which is what this checkpoint holds.

  hidden_norm, norm; per layer: in_norm, post_norm, q_norm, k_norm [128], ac_base, mc_base [2][2][H]
  pred, succ (bf16 [V][R]): the selector's codebooks. They score ADJACENT PAIRS of candidates - the score of a going
  to b is <pred[a], succ[b]> - so a walk over eight positions of sixteen candidates reads 128 rows of 256 values,
  not the 127 MB the table weighs. They are kept exact for that reason: quantizing a table that is only ever read
  sixteen rows at a time buys nothing.
"""
import argparse, json, os, struct, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine"))
import pack_q4 as P

ap = argparse.ArgumentParser()
ap.add_argument("src"); ap.add_argument("out"); ap.add_argument("tag")
ap.add_argument("codes", nargs="?", default=None)
ap.add_argument("--beam", type=int, default=64)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)

cfg = json.load(open(os.path.join(a.src, "config.json")))
H = cfg["hidden_size"]; I = cfg["intermediate_size"]; L = cfg["num_hidden_layers"]
QH = cfg["num_attention_heads"]; KVH = cfg["num_key_value_heads"]; HD = cfg["head_dim"]
R = cfg["dflash_config"]["selector_rank"]; TAPS = cfg["dflash_config"]["target_layer_ids"]

idx = os.path.join(a.src, "model.safetensors.index.json")          # the drafter ships one file and no index
if not os.path.exists(idx):
    with open(os.path.join(a.src, "model.safetensors"), "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(n))
    hdr.pop("__metadata__", None)
    json.dump({"weight_map": {k: "model.safetensors" for k in hdr}}, open(idx, "w"))

ck = P.Checkpoint(a.src)


def matrices(_ck, _cfg, _layers):
    # fc reads the five taps side by side. Split by tap into five products of [H][H] and sum: identical arithmetic,
    # and it keeps every rounded vector H wide, which is the only width the engine's emit_q has threads for.
    w = ck.f32("fc.weight")
    out = [(f"fc{t}", f"fc{t}", P.Rows(H).add(H, lambda r0, r1, t=t: w[r0:r1, t * H:(t + 1) * H]))
           for t in range(len(TAPS))]
    for i in range(L):
        p = f"layers.{i}."
        qkv = P.Rows(H)
        for t in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"):
            qkv.tensor(ck, p + t + ".weight")
        out.append((f"D{i}.qkv", f"D{i}.x", qkv))
        out.append((f"D{i}.o", f"D{i}.o", P.Rows(H).tensor(ck, p + "self_attn.o_proj.weight")))
        gu = P.woven(ck.f32(p + "mlp.gate_proj.weight"), ck.f32(p + "mlp.up_proj.weight"))
        out.append((f"D{i}.gu", f"D{i}.h", P.Rows(H).add(2 * I, lambda r0, r1, g=gu: g[r0:r1])))
        out.append((f"D{i}.down", f"D{i}.a", P.Rows(I).tensor(ck, p + "mlp.down_proj.weight")))
        out.append((f"D{i}.ac", f"D{i}.x", P.Rows(H).tensor(ck, p + "attention_conv.kernel_projection.weight")))
        out.append((f"D{i}.mc", f"D{i}.h", P.Rows(H).tensor(ck, p + "mlp_conv.kernel_projection.weight")))
    out.append(("sel", "sel", P.Rows(H).tensor(ck, "candidate_selector.hidden_projection.weight")))
    return out


def dense():
    blob = open(os.path.join(a.out, "d-dense.bin"), "wb")
    man = open(os.path.join(a.out, "d-dense.txt"), "w")

    def put(name, arr):
        blob.write(b"\0" * ((-blob.tell()) % 256))
        d = np.ascontiguousarray(arr).tobytes()
        man.write(f"{name} {blob.tell()} {len(d)}\n")
        blob.write(d)

    put("hidden_norm", ck.f32("hidden_norm.weight"))
    put("norm", ck.f32("norm.weight"))
    for i in range(L):
        p = f"layers.{i}."
        put(f"D{i}.in_norm", ck.f32(p + "input_layernorm.weight"))
        put(f"D{i}.post_norm", ck.f32(p + "post_attention_layernorm.weight"))
        put(f"D{i}.q_norm", ck.f32(p + "self_attn.q_norm.weight"))
        put(f"D{i}.k_norm", ck.f32(p + "self_attn.k_norm.weight"))
        put(f"D{i}.ac_base", ck.f32(p + "attention_conv.base_kernel"))
        put(f"D{i}.mc_base", ck.f32(p + "mlp_conv.base_kernel"))
    put("pred", P.bf16_bits(ck.f32("candidate_selector.predecessor_codebook")))
    put("succ", P.bf16_bits(ck.f32("candidate_selector.successor_codebook")))
    blob.close(); man.close()
    print(f"dense: {os.path.getsize(os.path.join(a.out, 'd-dense.bin')) / 1e6:.1f} MB")


def dims():
    d = cfg["dflash_config"]
    flags = [("H", H), ("I", I), ("LAYERS", L), ("QH", QH), ("KVH", KVH), ("HD", HD), ("R", R),
             ("TOPK", d["selector_top_k"]), ("BLOCK", d["block_size"]), ("MASK", d["mask_token_id"]),
             ("WINDOW", cfg["sliding_window"]), ("CONV", d["conv_kernel_size"]),
             ("CGROUP", d["conv_group_size"]), ("TAPN", len(TAPS)), ("THETA", cfg["rope_theta"]),
             ("EPS", cfg["rms_norm_eps"])]
    with open(os.path.join(a.out, "dims.txt"), "w") as f:
        f.write(" ".join(f"-DD_{k}={v}" for k, v in flags) + "\n")
        f.write("# target taps: " + ",".join(str(t) for t in TAPS) + "\n")


print(f"drafter: {L} layers, hidden {H}, inner {I}, {QH} query and {KVH} key/value heads of {HD}, "
      f"block {cfg['dflash_config']['block_size']}, taps {TAPS}")
dense()
dims()
P.matrices = matrices
spec = (a.codes or a.tag).split(",")
P.tiles(ck, cfg, a.out, a.tag, spec, a.beam, L)
