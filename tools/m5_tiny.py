"""A tiny random Mistral 5 Nano release in the layout of the real one: the same tensor names, stored types and
encodings (BF16, BF16 + qscale_weight for the FP8 linears, MXFP4 nibbles + E8M0 scale bytes for the routed experts),
the same naming quirk (a mixture of experts sits under the index of the mixer before it), several shards with the
tensors in name order as the release has them, and a params.json tools/m5_ref.py runs on. No real weights needed.

    python tools/m5_tiny.py <out dir> [--seed 0] [--shards 3] [--split-anywhere]

Blocks (pattern "M-M*EME*EM-"): a GDP mixer with a dense feed-forward, a GDP mixer with none, sparse attention with
its own indexer and a mixture of experts, a GDP mixer with a mixture of experts, sparse attention again, and a GDP
mixer with a dense feed-forward; then the drafter (mtp_*: one sparse-attention block with a mixture of experts) and
a few tensors of the vision part, which packers skip.

Made to be hard on a packer rather than to be a sensible model: the FP8 scales are small enough that some weights
saturate at +-448, there are exact ties, a block of zeros and a negative zero, and a layer's experts continue in the
next shard (the release does that too). With --split-anywhere a shard may also end between the four tensors of one
expert, which the release has not been seen to do.
"""
import argparse
import json
import os
import struct

import numpy as np

D, HD, NH, FF, V = 64, 128, 2, 128, 50                     # width, attention head width, query heads, dense hidden, vocabulary
G = dict(n_qk_heads=2, n_v_heads=2, qk_head_dim=32, v_head_dim=16, conv_kernel_size=4, num_householder=3)
MOE = dict(num_experts=12, num_experts_per_tok=3, routed_scale=3.16, expert_hidden_dim=64, expert_latent_dim=32,
           num_shared_experts=1)
SHARED = 64                                                # hidden width of the shared expert
IH, ID = 2, 128                                            # indexer heads and their width
PATTERN = "M-M*EME*EM-"
SHARING = "off,off,off,full,off,off,off,full,off,off,off"
VISION = ("vision_encoder.patch_conv.weight", "vision_encoder.ln_pre.weight", "patch_merger.merging_layer.weight",
          "pre_mm_projector_norm.weight", "vision_language_adapter.w_in.weight", "vision_language_adapter.w_out.weight")


def params():
    dsa = dict(topk=4, n_heads=IH, head_dim=ID, norm_eps=1e-6, sharing=SHARING, fp8_indexer=True, fp8_kv_cache=True)
    return dict(dim=D, n_layers=len(PATTERN), head_dim=HD, hidden_dim=FF, n_heads=NH, n_kv_heads=1, norm_eps=1e-5, vocab_size=V,
                nope="nope", dsa=dsa, moe=MOE, gdp=G, hybrid_layer_pattern=PATTERN, squared_relu_tanh_clamp_scale=16.0,
                unemb_logits_in_fp32=True, residual=dict(wide_residual=dict(num_residuals=3, retention=dict(max_forget=0.1))),
                mtp=dict(n_layers=1, depth=3, is_moe=True, nope="nope", shortcut_moe=True, dsa=dict(dsa, sharing=None, fp8_kv_cache=False)),
                quantization=dict(qformat_weight="fp8_e4m3", block_size_out=1, block_size_in=32, use_ue8m0_for_qscales=True))


def bf16_bits(a):
    """float32 -> BF16 bit patterns, round to nearest even."""
    u = np.ascontiguousarray(a, np.float32).view(np.uint32)
    return ((u + np.uint32(0x7FFF) + ((u >> np.uint32(16)) & np.uint32(1))) >> np.uint32(16)).astype(np.uint16)


def tensors(seed):
    """name -> (dtype, shape, bytes)."""
    rng = np.random.default_rng(seed)
    T = {}

    def bf(name, *shape, s=1.0):
        T[name] = ("BF16", shape, bf16_bits(rng.standard_normal(shape) * s).tobytes())

    def q8(name, o, i):
        """An FP8 linear: BF16 weight and one power-of-two float32 scale per row and 32 columns."""
        w = (rng.standard_normal((o, i)) * i ** -0.5).astype(np.float32)
        ex = rng.integers(-13, -8, (o, i // 32))
        sc = np.ldexp(np.float32(1), ex).astype(np.float32)
        w[0, :4] = np.array([1.0625, 1.1875, -1.0625, 17.0], np.float32) * sc[0, 0]     # ties: -> 1.0, 1.25, -1.0, 16
        w[0, 4:8] = np.array([500.0, -500.0, 448.0, 464.0], np.float32) * sc[0, 0]      # saturate at +-448
        w[o - 1, :32] = 0                                                               # a block of zeros
        w[o - 1, 1] = -0.0
        T[name + ".weight"] = ("BF16", (o, i), bf16_bits(w).tobytes())
        T[name + ".qscale_weight"] = ("F32", (o, i // 32), sc.tobytes())

    def conn(p):
        bf(p + ".reader.read_logit", 3)
        bf(p + ".writer.write_logit", 3)
        bf(p + ".writer.discount.retention_logit", 3)

    def sparse(m, indexer):
        q8(m + "attention.wq", NH * HD, D)
        q8(m + "attention.wk", HD, D)
        q8(m + "attention.wv", HD, D)
        q8(m + "attention.wo", D, NH * HD)
        if indexer:
            i = m + "attention.indexer."
            q8(i + "wq_b", IH * ID, D)
            bf(i + "wk.weight", ID, D, s=D ** -0.5)
            bf(i + "weights_proj.weight", IH, D, s=D ** -0.5)
            for n, o in (("q_input_norm", D), ("k_norm", ID)):
                bf(i + n + ".weight", o)
                bf(i + n + ".bias", o, s=0.1)

    def moe(m):
        E, hid, lat = MOE["num_experts"], MOE["expert_hidden_dim"], MOE["expert_latent_dim"]
        bf(m + "ffn_norm.weight", D)
        bf(m + "shortcut_moe_pre_norm.weight", D)
        bf(m + "gate.weight", E, D, s=0.3)
        T[m + "router_biases"] = ("F32", (E,), (rng.standard_normal(E) * 0.05).astype(np.float32).tobytes())
        bf(m + "routed_expert_down_proj.weight", lat, D, s=D ** -0.5)
        bf(m + "routed_expert_up_proj.weight", D, lat, s=0.2)
        bf(m + "routed_expert_norm.weight", lat)
        q8(m + "shared_experts.w1", SHARED, D)
        q8(m + "shared_experts.w2", D, SHARED)
        for e in range(E):
            for k, (o, i) in (("w1", (hid, lat)), ("w2", (lat, hid))):
                T[m + "experts.%d.%s.weight" % (e, k)] = ("U8", (o, i // 2), rng.integers(0, 256, (o, i // 2), dtype=np.uint8).tobytes())
                T[m + "experts.%d.%s.weight_scale" % (e, k)] = ("U8", (o, i // 32), rng.integers(121, 125, (o, i // 32), dtype=np.uint8).tobytes())

    bf("tok_embeddings.weight", V, D)
    bf("norm.weight", D)
    bf("output.weight", V, D, s=0.1)
    bf("wide_residual_readout.read_logit", 3)
    sharing = SHARING.split(",")
    i = 0
    while i < len(PATTERN):
        m = "layers.%d." % i
        conn(m + "attention_connection")
        bf(m + "attention_norm.weight", D)
        if PATTERN[i] == "M":
            H, dk, dv, nh = G["n_qk_heads"], G["qk_head_dim"], G["v_head_dim"], G["num_householder"]
            for n, o in (("wq", H * dk), ("wk", H * nh * dk), ("wv", H * nh * dv), ("wo_gate", H * dv), ("w_decay", H), ("w_beta", H * nh)):
                bf(m + "attention.%s.weight" % n, o, D, s=D ** -0.5)
            for n, o in (("q", H * dk), ("k", H * nh * dk), ("v", H * nh * dv)):
                bf(m + "attention.%s_conv1d.weight" % n, o, G["conv_kernel_size"], s=0.5)
            bf(m + "attention.decay.A_log", H)
            bf(m + "attention.decay.dt_bias", H)
            bf(m + "attention.o_norm.weight", H * dv)
            bf(m + "attention.wo.weight", D, H * dv, s=0.1)
        else:
            sparse(m, sharing[i] == "full")
        nxt = PATTERN[i + 1] if i + 1 < len(PATTERN) else ""
        if nxt == "-":                                     # a dense feed-forward is stored under its own index
            f = "layers.%d." % (i + 1)
            conn(f + "ffn_connection")
            bf(f + "ffn_norm.weight", D)
            q8(f + "ffn.ffn.w1", FF, D)
            q8(f + "ffn.ffn.w2", D, FF)
        elif nxt == "E":                                   # a mixture of experts under the mixer's index
            conn(m + "ffn_connection")
            bf(m + "shortcut_moe_reader.read_logit", 3)
            moe(m)
        i += 2 if nxt in ("-", "E") else 1
    # the drafter: one stream, so no connections and no shortcut reader
    q8("mtp_linear", D, 2 * D)
    for n in ("mtp_norm", "mtp_norm_e", "mtp_norm_h"):
        bf(n + ".weight", D)
    bf("mtp_layers.0.attention_norm.weight", D)
    sparse("mtp_layers.0.", True)
    moe("mtp_layers.0.")
    for n in VISION:
        bf(n, 8, 16)
    return T


def build(out, seed=0, shards=3, split_anywhere=False):
    """Writes the release into `out` and returns its params."""
    os.makedirs(out, exist_ok=True)
    T = tensors(seed)
    names = sorted(T)                                      # the release stores its tensors in name order
    total = sum(len(T[n][2]) for n in names)
    groups, size = [[]], 0
    for n in names:
        whole = split_anywhere or ".experts." not in n or n.endswith(".w1.weight")
        if whole and len(groups) < shards and size >= total * len(groups) / shards:
            groups.append([])
        groups[-1].append(n)
        size += len(T[n][2])
    where = {}
    for g, group in enumerate(groups):
        fname = "consolidated-%05d-of-%05d.safetensors" % (g + 1, len(groups))
        header, off = {}, 0
        for n in group:
            dt, shape, data = T[n]
            header[n] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(data)]}
            off += len(data)
            where[n] = fname
        hj = json.dumps(header).encode()
        hj += b" " * (-len(hj) % 8)
        with open(os.path.join(out, fname), "wb") as f:
            f.write(struct.pack("<Q", len(hj)))
            f.write(hj)
            for n in group:
                f.write(T[n][2])
    with open(os.path.join(out, "consolidated.safetensors.index.json"), "w") as f:
        json.dump({"metadata": {"total_size": total}, "weight_map": where}, f)
    p = params()
    with open(os.path.join(out, "params.json"), "w") as f:
        json.dump(p, f, indent=2)
    return p


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shards", type=int, default=3)
    ap.add_argument("--split-anywhere", action="store_true", help="a shard may end inside an expert")
    a = ap.parse_args()
    build(a.out, a.seed, a.shards, a.split_anywhere)
    print("tiny release in %s: pattern %s, %d experts per layer, %d shards" % (a.out, PATTERN, MOE["num_experts"], a.shards))


if __name__ == "__main__":
    main()
