"""Reference forward pass for Mistral 5 Nano (95B total, 7B active), text only, one token sequence.

Written by reading the reference implementation (Mistral's vLLM fork, commit 16916ca; paths below are relative to
vllm/ in that tree, "ml5/" = models/mistral/mistral_large5/nvidia/). It is the arithmetic an engine has to
reproduce, written the plainest way: float32 on the CPU, one layer at a time over the whole sequence, a recurrent
state for the linear-attention mixers and ordinary causal attention for the sparse ones. Nothing here is fast.

    python -I tools/m5_ref.py --release <dir> --ids 1,2,3 [--dump <dir>] [--greedy N]
    python -I tools/m5_ref.py --selftest                       unit tests on random tensors, no weights needed
    python -I tools/m5_ref.py --release <dir> --check-fp8-grid layers.5.attention.wq
                                                               is a stored BF16 weight already on its FP8 grid?

The model in one paragraph. 72 "sublayers" given by params.json hybrid_layer_pattern: M = Gated DeltaProduct
linear-attention mixer, * = sparse (top-k) full attention mixer, - = dense feed-forward, E = latent mixture of
experts. A feed-forward belongs to the mixer just before it, so the 72 sublayers are 40 blocks. The residual is
"wide": three streams of width 3072, each sublayer reads a learned mix of them and writes its output back to all
three with learned gains and retention. No positional encoding anywhere ("nope").

Numerics. The fork runs in BF16 with FP32 inside kernels; three switches say how much of that is imitated:
  bf16=True       round to BF16 where the fork stores a BF16 tensor (streams, norm outputs, linear outputs)
  act_quant=True  MXFP8 "dynamic" activation quantisation of the input of every linear whose weight is FP8
                  (those with a `qscale_weight` in the checkpoint) and of the routed experts
  kv_quant=True   FP8 key/value cache of the sparse attention and FP8 indexer (params.json dsa.fp8_*)
With all three off this is the ideal real-valued model on the stored (FP8-/MXFP4-decoded) weights.

Where a formula comes from is written next to it as [file:lines]. Things that are my reading rather than a
statement of the source are marked INTERPRETATION; open points are marked UNSURE.
"""
import argparse
import json
import mmap
import os
import struct
import sys

import numpy as np
import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)

# ----------------------------------------------------------------------------------------------------------------
# Number formats
# ----------------------------------------------------------------------------------------------------------------


def bf16_bits_to_f32(u16):
    """BF16 bit patterns (numpy uint16) -> float32: BF16 is the top 16 bits of a float32."""
    return (u16.astype(np.uint32) << 16).view(np.float32)


def round_bf16(x):
    """Nearest BF16 value (ties to even), returned as float32."""
    return x.to(torch.bfloat16).to(torch.float32)


def e4m3_round(x):
    """Nearest FP8 E4M3 value, ties to even, saturating at +-448; float32 in, float32 out.

    E4M3: 1 sign, 4 exponent (bias 7), 3 mantissa bits. Normal numbers 2^-6 .. 448 have 8 steps per binade, so in
    [2^e, 2^(e+1)) the step is 2^(e-3); below 2^-6 the step is 2^-9 (subnormals). The fork clamps to +-448 before
    every cast, so "saturating" is the behaviour that matters [ml5/model.py:181-183, ml5/wide_residual.py:95]."""
    x = x.clamp(-448.0, 448.0)
    _, e = torch.frexp(x.abs())  # |x| = m * 2^e with m in [0.5, 1)  ->  floor(log2|x|) = e - 1
    step = torch.ldexp(torch.ones_like(x), (e - 4).clamp(min=-9))
    return torch.round(x / step) * step  # torch.round is half-to-even


def mxfp8_dynamic(x):
    """MXFP8 "dynamic" activation quantisation: what a quantised linear sees instead of x.

    Per row, per block of 32 consecutive features: amax = max|x|; scale = 2^ceil(log2(amax / 448)) (an E8M0 power
    of two); q = E4M3(x / scale), round to nearest even. The value used in the product is q * scale.
    [ml5/wide_residual.py:84-99 (bit-exact kernel form: amax * (1/448) in float32, exponent rounded up when the
    mantissa is non-zero); model_executor/layers/quantization/utils/mxfp8_utils.py:43-74 (torch form, same thing
    through log2/ceil)]. An all-zero block gives zeros."""
    shape = x.shape
    b = x.reshape(*shape[:-1], shape[-1] // 32, 32)
    amax = b.abs().amax(-1, keepdim=True)
    p = amax * torch.tensor(1.0 / 448.0, dtype=torch.float32)
    m, e = torch.frexp(p)  # p = m * 2^e, m in [0.5, 1): ceil(log2 p) = e if m > 0.5 else e - 1
    ex = torch.where(m > 0.5, e, e - 1).clamp(-127, 127)
    scale = torch.ldexp(torch.ones_like(p), ex)
    out = e4m3_round(b / scale) * scale
    return torch.where(amax > 0, out, torch.zeros_like(out)).reshape(shape)


def pow2_group_fp8(x, group):
    """FP8 with one power-of-two scale per `group` consecutive features (KV cache, indexer).

    scale = amax / 448 rounded UP to a power of two: (bits + 0x7FFFFF) & 0x7F800000; q = E4M3(clamp(x / scale)).
    Returns (q, scale): the value is q * scale. [ml5/sparse_mqa_fp8_cache.py:52-60, ml5/indexer.py:92-105].
    The amax floors in those kernels are 0 for this model (transformers_utils/configs/mistral.py:607-615).
    UNSURE: these two kernels cast with Triton's default rounding (no fp_downcast_rounding given); nearest-even is
    assumed here."""
    shape = x.shape
    b = x.reshape(*shape[:-1], shape[-1] // group, group)
    amax = b.abs().amax(-1, keepdim=True)
    s = amax / 448.0
    m, e = torch.frexp(s)
    s = torch.where(m == 0.5, s, torch.ldexp(torch.ones_like(s), e))
    s = torch.where(amax > 0, s, torch.zeros_like(s))
    inv = torch.where(s > 0, 1.0 / s, torch.zeros_like(s))
    q = e4m3_round(b * inv)
    return q.reshape(shape), s.squeeze(-1)


def fp8_block_decode(w, scale):
    """An FP8 weight as the fork uses it. The checkpoint stores the weight as BF16 plus `qscale_weight`, one
    positive power-of-two float32 scale per (1 row x 32 columns) block; at load the fork computes
    q = E4M3(clamp(W / scale, +-448)) and multiplies with q * scale from then on [ml5/model.py:152-184].
    The division is exact (a power of two) and done in float32; the cast is torch's float -> float8_e4m3fn, which
    rounds to nearest with ties to even; values beyond +-448 saturate because of the clamp before it. One scale
    covers one output row and 32 consecutive input columns: qscale_weight is (out, in / 32).
    The stored BF16 values are NOT already q * scale: in layers.5.attention.wq 11,799,135 of 12,582,912 values
    change (largest change 0.0039, largest weight 0.126), so this rounding is part of the model
    (--check-fp8-grid)."""
    if scale.dtype == torch.uint8:  # E8M0 exponent form, 2^(e - 127)  [ml5/model.py:173-174]
        scale = torch.ldexp(torch.ones(scale.shape), scale.to(torch.int32) - 127)
    rm, rn = w.shape[0] // scale.shape[0], w.shape[1] // scale.shape[1]
    s = scale.repeat_interleave(rm, 0).repeat_interleave(rn, 1)
    return e4m3_round(w / s) * s


def requantize(w, fmt, group=32):
    """AN EXPERIMENT, not the model: a BF16 weight (the GDP mixers' linears are stored so) re-coded with one
    power-of-two scale per row and 32 columns, as the release codes its other weights. fp8: E4M3, the scale the
    smallest power of two with amax / scale <= 448. fp4: E2M1 (0, 0.5, 1, 1.5, 2, 3, 4, 6), the scale the smallest
    power of two with amax / scale <= 6, each value to the nearest of the eight. --gdp-format measures what this
    costs, to judge a smaller format before the engine takes it.
    i8: a whole number of 8 bits, -127 to 127, times a scale of its own per group (amax / 127): not a format of the
    release. A format name may end in g16: a scale per 16 columns."""
    if fmt.endswith("g16"):
        fmt, group = fmt[:-3], 16
    shape = w.shape
    b = w.reshape(shape[0], shape[1] // group, group)
    amax = b.abs().amax(-1, keepdim=True)
    if fmt == "i8":
        s = torch.where(amax > 0, amax / 127.0, torch.ones_like(amax))
        return (torch.round(b / s).clamp(-127, 127) * s).reshape(shape)
    top = 448.0 if fmt == "fp8" else 6.0
    s = amax / top
    m, e = torch.frexp(s)
    s = torch.where(m == 0.5, s, torch.ldexp(torch.ones_like(s), e))
    s = torch.where(amax > 0, s, torch.ones_like(s))
    x = b / s
    if fmt == "fp8":
        q = e4m3_round(x)
    else:
        grid = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
        ax = x.abs().clamp(max=6.0)
        idx = (ax.unsqueeze(-1) - grid).abs().argmin(-1)
        q = torch.sign(x) * grid[idx]
    return (q * s).reshape(shape)


# FP4 E2M1 by 4-bit code, the high bit is the sign [model_executor/layers/quantization/utils/mxfp4_utils.py, _E2M1_VALUES]
E2M1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)


def mxfp4_decode(packed, scale):
    """Packed MXFP4 weight -> float32 (out, in).

    packed: uint8 (out, in/2), two E2M1 codes per byte, the EVEN input index in the LOW nibble.
    scale:  uint8 (out, in/32), E8M0: the 32 consecutive inputs of a row share the factor 2^(scale - 127).
    [mxfp4_utils.py:255-270 dequantize_mxfp4_e8m0; ml5/mxfp4_routed_experts.py:82-158]"""
    packed = np.asarray(packed)
    out, half = packed.shape
    codes = np.empty((out, half, 2), dtype=np.uint8)
    codes[:, :, 0] = packed & 0xF
    codes[:, :, 1] = packed >> 4
    vals = E2M1[codes.reshape(out, half * 2)]
    fac = np.ldexp(np.float32(1.0), np.asarray(scale).astype(np.int32) - 127).astype(np.float32)
    return torch.from_numpy((vals.reshape(out, -1, 32) * fac[:, :, None]).reshape(out, half * 2))


# ----------------------------------------------------------------------------------------------------------------
# Weights: a sharded safetensors checkpoint, memory-mapped, one tensor at a time
# ----------------------------------------------------------------------------------------------------------------

NP_TYPES = {"BF16": np.uint16, "F32": np.float32, "U8": np.uint8, "F16": np.float16, "I64": np.int64, "I32": np.int32}


class Store:
    """Tensors by name. Nothing is read until asked for; a shard that is missing or not completely written is an
    error only when a tensor in it is needed."""

    def __init__(self, release):
        self.dir = release
        with open(os.path.join(release, "consolidated.safetensors.index.json"), "r", encoding="utf-8") as f:
            self.where = json.load(f)["weight_map"]
        self.shards = {}

    def _shard(self, fname):
        if fname not in self.shards:
            path = os.path.join(self.dir, fname)
            if not os.path.exists(path):
                raise FileNotFoundError("shard not present: " + path)
            f = open(path, "rb")
            (n,) = struct.unpack("<Q", f.read(8))
            header = json.loads(f.read(n))
            header.pop("__metadata__", None)
            need = 8 + n + max(v["data_offsets"][1] for v in header.values())
            if os.path.getsize(path) != need:
                f.close()
                raise IOError("shard incomplete (%d of %d bytes): %s" % (os.path.getsize(path), need, path))
            self.shards[fname] = (mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ), 8 + n, header)
        return self.shards[fname]

    def has(self, name):
        return name in self.where

    def raw(self, name):
        """The stored array, a read-only view of the file (BF16 as uint16 bit patterns)."""
        mm, base, header = self._shard(self.where[name])
        info = header[name]
        dt = NP_TYPES[info["dtype"]]
        count = int(np.prod(info["shape"], dtype=np.int64))
        a = np.frombuffer(mm, dtype=dt, count=count, offset=base + info["data_offsets"][0])
        return a.reshape(info["shape"]), info["dtype"]

    def f32(self, name, rows=None):
        """A float tensor as float32 (optionally only some rows); a uint8 tensor stays uint8."""
        a, dtype = self.raw(name)
        if rows is not None:
            a = a[rows]
        if dtype == "BF16":
            return torch.from_numpy(bf16_bits_to_f32(a))
        if dtype == "U8":
            return torch.from_numpy(np.array(a))
        return torch.from_numpy(np.array(a, dtype=np.float32))

    def quantized(self, prefix):
        """A linear is FP8 (weights and its input activations) exactly when the checkpoint has a scale for it:
        modules without scales are excluded from quantisation [ml5/fp8_scales.py:26-27, 159-172]."""
        return (prefix + ".qscale_weight") in self.where

    def linear(self, prefix):
        """The weight (out, in) of a linear as the fork multiplies with it, float32."""
        w = self.f32(prefix + ".weight")
        if self.quantized(prefix):
            a, _ = self.raw(prefix + ".qscale_weight")
            w = fp8_block_decode(w, torch.from_numpy(np.array(a)))
        elif getattr(self, "gdp_format", "bf16") != "bf16" and ".attention." in prefix and prefix.rsplit(".", 1)[-1] in ("wq", "wk", "wv", "wo_gate", "w_decay", "w_beta", "wo"):
            w = requantize(w, self.gdp_format)
        return w

    def expert(self, prefix, e):
        """(w1 (hidden, latent), w2 (latent, hidden)) of routed expert e, decoded from MXFP4."""
        out = []
        for k in ("w1", "w2"):
            p, _ = self.raw("%s.experts.%d.%s.weight" % (prefix, e, k))
            s, _ = self.raw("%s.experts.%d.%s.weight_scale" % (prefix, e, k))
            out.append(mxfp4_decode(p, s))
        return out


# ----------------------------------------------------------------------------------------------------------------
# The layer pattern
# ----------------------------------------------------------------------------------------------------------------


def parse_pattern(pattern, sharing):
    """hybrid_layer_pattern -> blocks [models/mistral/common/layer_pattern.py:19-52, 78-125].

    Each character is a sublayer; M and * start a block, a following - or E is that block's feed-forward.
    dsa.sharing has one entry per SUBLAYER; for a * mixer: "full" = sparse with its own indexer, "shared" = sparse,
    reusing the top-k of the previous indexer, "off" = attends to everything
    [transformers_utils/configs/mistral.py:618-630]. In this model all eight * are "full"."""
    sharing = sharing.split(",") if sharing else ["full"] * len(pattern)
    blocks = []
    for i, c in enumerate(pattern):
        if c in "M*":
            blocks.append({"mixer": "gdp" if c == "M" else "sparse", "m": i, "ffn": "none", "f": None,
                           "index": sharing[i] if c == "*" else "off"})
        elif c in "-E" and blocks and blocks[-1]["ffn"] == "none":
            blocks[-1]["ffn"] = "dense" if c == "-" else "moe"
            blocks[-1]["f"] = i
        else:
            raise ValueError("unexpected %r at %d in the layer pattern" % (c, i))
    return blocks


# ----------------------------------------------------------------------------------------------------------------
# The model
# ----------------------------------------------------------------------------------------------------------------


class Model:
    def __init__(self, store, params, bf16=True, act_quant=True, kv_quant=True, keep_weights=False):
        self.s = store
        self.p = params
        self.bf16, self.act_quant, self.kv_quant, self.keep = bf16, act_quant, kv_quant, keep_weights
        p = params
        if p.get("nope") != "nope":
            raise ValueError("only the position-free model is described here")
        self.dim = p["dim"]
        self.eps = p["norm_eps"]  # every RMSNorm of the trunk: 1e-5
        wr = p["residual"]["wide_residual"]
        self.n_streams = wr["num_residuals"]
        self.max_forget = wr["retention"]["max_forget"]
        self.clamp = float(p["squared_relu_tanh_clamp_scale"])
        self.blocks = parse_pattern(p["hybrid_layer_pattern"], p["dsa"].get("sharing"))
        self.state = [{} for _ in self.blocks]
        self.n_seen = 0  # tokens already in the state (context length so far)
        self.wcache = {}
        self.dump_only = None                                    # --dump-only: the names to dump, or all
        self.dump_dir = None

    # ---- small helpers ----

    def R(self, x):
        """A point where the fork holds the value in a BF16 tensor."""
        return round_bf16(x) if self.bf16 else x

    def W(self, key, load):
        if key not in self.wcache:
            self.wcache[key] = load()
        return self.wcache[key]

    def vec(self, name):
        return self.W(name, lambda: self.s.f32(name))

    def lin(self, x, prefix):
        """y = W x for a linear of the checkpoint. If the linear is FP8 its input is MXFP8-quantised first
        (kernels/linear/mxfp8/*.py apply_weights; for the reads of the residual the same quantisation is fused
        into the read kernel, ml5/wide_residual.py:84-112). The product is accumulated in float32 and the result
        is a BF16 tensor."""
        w = self.W(prefix, lambda: self.s.linear(prefix))
        if self.act_quant and self.s.quantized(prefix):
            x = mxfp8_dynamic(x)
        return self.R(x @ w.T)

    def dump(self, name, x):
        if self.dump_dir is not None and (self.dump_only is None or name in self.dump_only):
            np.save(os.path.join(self.dump_dir, name + ".npy"), x.detach().cpu().numpy())

    def name(self, blk, rest):
        """Tensor name of a feed-forward part. In this checkpoint the tensors of a MoE (E) are stored under the
        sublayer index of the mixer before it ("layers.5.gate.weight" for the E at sublayer 6), those of a dense
        feed-forward (-) under their own index ("layers.1.ffn.ffn.w1.weight"). Both map to the same block
        [ml5/model.py:288-301, layer_pattern.py:41-52], so either is looked up."""
        for i in (blk["f"], blk["m"]):
            n = "layers.%d.%s" % (i, rest)
            if self.s.has(n) or self.s.has(n + ".weight"):
                return n
        raise KeyError("no tensor %s for sublayers %s/%s" % (rest, blk["m"], blk["f"]))

    # ---- wide residual [ml5/wide_residual.py:433-484 reference, 115-237 fused kernel] ----

    def rms_norm(self, x, weight, eps):
        """y = x * rsqrt(mean(x^2) + eps) * w  [ir/ops/layernorm.py:10-21; ml5/wide_residual.py:74-79].
        The fused kernel rounds its input and its output to BF16 and computes in float32 in between."""
        x = self.R(x)
        return self.R(x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight)

    def read(self, streams, logit_name):
        """mix = sum_s sigmoid(read_logit[s]) * stream_s  [wide_residual.py:442-445]. The factor is rounded to
        BF16 before use (reference: factors.to(residuals.dtype); kernel line 197: factor.to(x.dtype))."""
        f = self.R(torch.sigmoid(self.vec(logit_name)))
        return (streams * f[None, :, None]).sum(1)

    def read_norm(self, streams, logit_name, norm_name):
        return self.rms_norm(self.read(streams, logit_name), self.vec(norm_name), self.eps)

    def write(self, streams, update, conn):
        """stream_s <- stream_s * retention_s + update * write_s, with
        write_s = 2 * sigmoid(write_logit[s]),  retention_s = 1 - max_forget * sigmoid(-retention_logit[s])
        [wide_residual.py:474-484; kernel 176-181]. The same update goes to all streams.
        UNSURE (rounding only): the reference rounds write_s and retention_s to BF16 first, the fused kernel
        (followed here) keeps them in float32; both round the new stream to BF16."""
        wr = 2.0 * torch.sigmoid(self.vec(conn + ".writer.write_logit"))
        ret = 1.0 - self.max_forget * torch.sigmoid(-self.vec(conn + ".writer.discount.retention_logit"))
        return self.R(update[:, None, :] * wr[None, :, None] + streams * ret[None, :, None])

    # ---- activation of the feed-forwards ----

    def relu2(self, h):
        """relu(c * tanh(h / c))^2 with c = 16, float32 throughout, BF16 only at the end
        [ml5/mlp.py:17-37 kernel, 74-109 module]."""
        return self.R(torch.relu(self.clamp * torch.tanh(h / self.clamp)).square())

    # ---- Gated DeltaProduct mixer (M) [ml5/gdp.py] ----

    def gdp(self, blk, st, x):
        """x: (T, dim) = attention_norm(read). Returns the mixer's update (T, dim).

        Parameters (all BF16, none quantised): wq, wk, wv, wo_gate, w_decay, w_beta, {q,k,v}_conv1d, decay.A_log,
        decay.dt_bias, o_norm, wo. State carried from token to token: the last (kernel-1) inputs of the
        convolution and the matrix S (heads, v_dim, k_dim), float32, zero at the start of the sequence
        [gdp.py:889-901: recurrent state float32 "as the trainer keeps it"]."""
        g = self.p["gdp"]
        H, dk, dv, nh, ks = g["n_qk_heads"], g["qk_head_dim"], g["v_head_dim"], g["num_householder"], g["conv_kernel_size"]
        a = "layers.%d.attention." % blk["m"]
        T = x.shape[0]
        # projections [gdp.py:1533-1541: wqkv_gate = wq | wk | wv | wo_gate stacked; 1543-1554: w_decay | w_beta]
        q = self.lin(x, a + "wq")            # (T, H*dk)
        k = self.lin(x, a + "wk")            # (T, H*nh*dk)
        v = self.lin(x, a + "wv")            # (T, H*nh*dv)
        gate = self.lin(x, a + "wo_gate")    # (T, H*dv)
        decay = self.lin(x, a + "w_decay")   # (T, H)
        beta = self.lin(x, a + "w_beta")     # (T, H*nh), head-major: view (H, nh)  [gdp.py:961-964]
        # causal depthwise convolution over time on each of the q|k|v channels, then SiLU
        # [gdp.py:777-784 weights stacked like q,k,v; 1408-1436; model_executor/layers/mamba/ops/causal_conv1d.py].
        # weight (channels, kernel): column kernel-1 multiplies the current token, column 0 the oldest; no bias;
        # zeros before the start of the sequence.
        qkv = torch.cat([q, k, v], -1)
        cw = self.W(a + "conv", lambda: torch.cat([self.s.f32(a + n + "_conv1d.weight") for n in "qkv"], 0))
        hist = st.get("conv", torch.zeros(ks - 1, qkv.shape[1]))
        seq = torch.cat([hist, qkv], 0)
        conv = sum(seq[j:j + T] * cw[:, j] for j in range(ks))
        st["conv"] = seq[-(ks - 1):].clone()
        qkv = self.R(F.silu(conv))
        q, k, v = qkv.split([H * dk, H * nh * dk, H * nh * dv], -1)
        q = q.reshape(T, H, dk)              # [gdp.py:936-959 _split_qkv]
        k = k.reshape(T, H, nh, dk)
        v = v.reshape(T, H, nh, dv)
        # gates, float32 [gdp.py:672-681, 930-935]: log decay = -exp(A_log) * softplus(decay + dt_bias)
        # (softplus linear above 20; no lower bound in this model), beta = sigmoid(beta logits)
        log_decay = -self.vec(a + "decay.A_log").exp() * F.softplus(decay + self.vec(a + "decay.dt_bias"))
        beta = torch.sigmoid(beta).reshape(T, H, nh)
        # the recurrence, one token at a time [tests/models/nemotron_shortcut/test_gdp_kernels.py:60-82 _step;
        # FLA fused_recurrent.py:318-336]: keys and queries L2-normalised with x * rsqrt(sum x^2 + 1e-6)
        S = st.get("S", torch.zeros(H, dv, dk))
        l2 = lambda z: z * torch.rsqrt(z.square().sum(-1, keepdim=True) + 1e-6)
        out = torch.empty(T, H, dv)
        for t in range(T):
            S = S * log_decay[t].exp()[:, None, None]
            for j in range(nh):
                kh = l2(k[t, :, j])                                    # (H, dk)
                r = v[t, :, j] - torch.einsum("hvk,hk->hv", S, kh)     # what the state does not yet return for kh
                S = S + (beta[t, :, j, None] * r)[:, :, None] * kh[:, None, :]
            out[t] = torch.einsum("hvk,hk->hv", S, l2(q[t])) * dk ** -0.5
        st["S"] = S
        o = self.R(out.reshape(T, H * dv))
        # output gate and grouped norm ("mamba2"): y = rms_norm_per_group_of_dv(o * silu(gate)) * o_norm.weight
        # [model_executor/layers/layernorm.py:345-392 RMSNormGated, norm_before_gate=False, group_size = dv]
        y = (o * F.silu(gate)).reshape(T, H, dv)
        y = (y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + self.eps)).reshape(T, H * dv)
        y = self.R(y * self.vec(a + "o_norm.weight"))
        return self.lin(y, a + "wo")

    # ---- sparse attention (*) [ml5/sparse_mqa.py:718-813] and its indexer [ml5/indexer.py:570-704] ----

    def indexer(self, blk, st, h, n0):
        """Scores of every earlier position for every new token, used to pick the top-k positions the attention
        may look at. h: (T, dim) the normed mixer input, NOT quantised. Returns logits (T, n0+T), -inf above the
        diagonal.

        q_in = LayerNorm(h; q_input_norm, eps 1e-6);  q = wq_b q_in -> (heads 4, 128)   (wq_b is an FP8 linear)
        k = LayerNorm(wk h; k_norm, eps 1e-6) (128), rounded to BF16;  w = weights_proj h (4)
        FP8 (dsa.fp8_indexer): each head of q and each k get one power-of-two scale and E4M3 values; the q scale
        is folded into w:  w_h <- w_h * qscale_h * (128^-0.5 * 4^-0.5)
        logit[t, s] = sum_h w[t, h] * relu(q8[t, h] . k8[s]) * kscale[s]      for s <= t
        [indexer.py:657-704; v1/attention/ops/rocm_aiter_mla_sparse.py:994-1041 fp8_mqa_logits_torch;
        indexer.py:300-361 for the k side]."""
        d = self.p["dsa"]
        H, D = d["n_heads"], d["head_dim"]
        a = "layers.%d.attention.indexer." % blk["m"]
        T = h.shape[0]
        q_in = self.R(F.layer_norm(h, (h.shape[1],), self.vec(a + "q_input_norm.weight"), self.vec(a + "q_input_norm.bias"), d["norm_eps"]))
        q = self.lin(q_in, a + "wq_b").reshape(T, H, D)
        k = self.lin(h, a + "wk")
        w = self.lin(h, a + "weights_proj")
        k = self.R(F.layer_norm(k, (D,), self.vec(a + "k_norm.weight"), self.vec(a + "k_norm.bias"), d["norm_eps"]))
        w = w * (D ** -0.5 * H ** -0.5)
        if self.kv_quant and d.get("fp8_indexer"):
            q, qs = pow2_group_fp8(q, D)        # qs (T, H, 1)
            w = w * qs.squeeze(-1)
            k, ksc = pow2_group_fp8(k, D)       # ksc (T, 1)
            k = k * ksc
        keys = torch.cat([st["ik"], k], 0) if "ik" in st else k
        st["ik"] = keys
        logits = (torch.relu(torch.einsum("thd,nd->thn", q, keys)) * w[:, :, None]).sum(1)
        pos = torch.arange(keys.shape[0])[None, :]
        return logits.masked_fill(pos > (n0 + torch.arange(T))[:, None], float("-inf"))

    def sparse_attention(self, blk, st, x, n0):
        """x: (T, dim) = attention_norm(read). Multi-query attention: 16 query heads of 256, ONE key/value head.
        No positional encoding of any kind.

        q = wq x (16 x 256), k = wk x (256), v = wv x (256); all three linears are FP8 (input quantised).
        K and V go through the cache first, the current token's included: with dsa.fp8_kv_cache each of K and V
        is stored as E4M3 with one power-of-two scale per 128 values [ml5/sparse_mqa_fp8_cache.py:21-66].
        out_h = softmax_s(q_h . K_s * 256^-0.5) V_s over the selected positions s <= t; heads concatenated (4096)
        -> wo (FP8 linear).

        What the indexer changes: the softmax runs over the top-k (2048) positions by indexer logit instead of
        over all s <= t. While the context is at most 2048 tokens every position is selected and this is exactly
        full causal attention; the indexer's output is then irrelevant (it is still computed and dumped).
        UNSURE beyond 2048: tie-breaking of the top-k and the precision the fork's logits are accumulated in."""
        hd, nq = self.p["head_dim"], self.p["n_heads"]
        a = "layers.%d.attention." % blk["m"]
        T = x.shape[0]
        q = self.lin(x, a + "wq").reshape(T, nq, hd)
        k = self.lin(x, a + "wk")
        v = self.lin(x, a + "wv")
        if self.kv_quant and self.p["dsa"].get("fp8_kv_cache"):
            kq, ksc = pow2_group_fp8(k, 128)
            k = (kq.reshape(T, -1, 128) * ksc[:, :, None]).reshape(T, hd)
            vq, vsc = pow2_group_fp8(v, 128)
            v = (vq.reshape(T, -1, 128) * vsc[:, :, None]).reshape(T, hd)
        K = torch.cat([st["K"], k], 0) if "K" in st else k
        V = torch.cat([st["V"], v], 0) if "V" in st else v
        st["K"], st["V"] = K, V
        topk = self.p["dsa"]["topk"]
        if blk["index"] == "full":
            logits = self.indexer(blk, st, x, n0)
            self.dump("sub%02d_indexer_logits" % blk["m"], logits)
            self.last_index_logits = logits
        elif blk["index"] == "shared":
            logits = self.last_index_logits
        else:
            logits = None
        out = torch.empty(T, nq, hd)
        for t in range(T):
            n = n0 + t + 1  # positions 0 .. n-1 are visible
            if logits is None or n <= topk:
                Ks, Vs = K[:n], V[:n]
            else:
                sel = torch.topk(logits[t, :n], topk).indices
                Ks, Vs = K[sel], V[sel]
            p = torch.softmax((q[t] @ Ks.T) * hd ** -0.5, -1)   # (16, n)
            out[t] = p @ Vs
        return self.lin(self.R(out.reshape(T, nq * hd)), a + "wo")

    # ---- feed-forwards ----

    def dense_ffn(self, blk, y):
        """w2 relu2(w1 y), 3072 -> 12288 -> 3072, both linears FP8 [ml5/mlp.py:74-109]."""
        p = self.name(blk, "ffn.ffn.w1")[:-3]
        return self.lin(self.relu2(self.lin(y, p + ".w1")), p + ".w2")

    def moe(self, blk, y, shortcut):
        """Latent mixture of experts [ml5/moe.py:277-453]. Two inputs:
          shortcut = shortcut_moe_pre_norm(read with shortcut_moe_reader) of the streams as they were BEFORE the
                     block's mixer -> router and routed experts
          y        = ffn_norm(read with ffn_connection.reader) of the streams AFTER the mixer -> shared expert
        Returns (routed, shared); the block's update is routed + shared.

        router  logits = gate shortcut (512; BF16 weight, float32 result), score = sigmoid(logits)
                pick the 10 experts with the largest score + router_biases (bias in "score" space; equal keys:
                lower index first), weight_e = score_e / sum of the 10 scores * 3.16
                [moe.py:154-185 sigmoid_bias_routing, 51-103 kernel]
        routed  z = routed_expert_down_proj shortcut (3072 -> 768, BF16, not quantised)
                each picked expert: w2_e relu2(w1_e z), 768 -> 4096 -> 768, MXFP4 weights
                r = sum_e weight_e * expert_e(z) -> routed_expert_norm (RMSNorm 768) -> routed_expert_up_proj
        shared  w2 relu2(w1 y), 3072 -> 4096 -> 3072, FP8 linears."""
        m = self.p["moe"]
        pre = self.name(blk, "gate")[:-5]
        T = y.shape[0]
        logits = shortcut @ self.vec(pre + ".gate.weight").T
        score = torch.sigmoid(logits)
        key = score + self.vec(pre + ".router_biases") if self.s.has(pre + ".router_biases") else score
        ids = torch.argsort(key, dim=-1, descending=True, stable=True)[:, :m["num_experts_per_tok"]]
        wts = score.gather(1, ids)
        wts = wts / wts.sum(-1, keepdim=True) * m["routed_scale"]
        z = self.lin(shortcut, pre + ".routed_expert_down_proj")
        # The experts kernel takes MXFP8-quantised inputs ("w4a8": MXFP4 weights x MXFP8 dynamic activations)
        # [ml5/flashinfer_cutedsl_mxfp4_moe.py:328-331; ml5/mxfp4_routed_experts.py activation_quant_key].
        zq = mxfp8_dynamic(z) if self.act_quant else z
        r = torch.zeros(T, z.shape[1])
        for e in sorted(set(ids.flatten().tolist())):
            rows, slots = torch.where(ids == e)
            w1, w2 = self.s.expert(pre, e)
            hid = self.relu2(zq[rows] @ w1.T)
            # INTERPRETATION: the hidden activations are MXFP8-quantised again before the second product. The
            # kernel itself is not in the tree (flashinfer.fused_moe.cute_dsl_fused_moe); this follows the
            # reference written for the same kernel in tests/models/nemotron_shortcut/moe/test_kernels.py:161-171
            # (activated.bfloat16() -> MXFP8 -> second product; routing weight applied after it).
            if self.act_quant:
                hid = mxfp8_dynamic(hid)
            r[rows] += (hid @ w2.T) * wts[rows, slots, None]
        r = self.R(r)
        r = self.rms_norm(r, self.vec(pre + ".routed_expert_norm.weight"), self.eps)
        routed = self.lin(r, pre + ".routed_expert_up_proj")
        shared = self.lin(self.relu2(self.lin(y, pre + ".shared_experts.w1")), pre + ".shared_experts.w2")
        tag = "sub%02d_moe_" % blk["f"]
        self.dump(tag + "router_logits", logits)
        self.dump(tag + "topk_ids", ids)
        self.dump(tag + "topk_weights", wts)
        self.dump(tag + "routed", routed)
        self.dump(tag + "shared", shared)
        return routed, shared

    # ---- the whole pass ----

    def forward(self, ids, dump_dir=None, all_logits=False):
        """Run the tokens `ids` (continuing after everything given before) and return the logits of the last
        token, or of all of them. Dumps, when a directory is given (T = len(ids), S = 3 streams):
          emb (T, dim); per mixer sublayer i: sub{i}_{gdp|attn}_in (normed input), _out (update),
          _streams (T, S, dim) after the write; per feed-forward sublayer i: sub{i}_{ffn|moe}_in, _out, _streams;
          final_normed (T, dim); logits."""
        self.dump_dir = dump_dir
        if dump_dir:
            os.makedirs(dump_dir, exist_ok=True)
        T, n0 = len(ids), self.n_seen
        # embedding, repeated into every stream [ml5/model.py:794-798]
        emb = self.s.f32("tok_embeddings.weight", rows=np.asarray(ids, dtype=np.int64))
        self.dump("emb", emb)
        streams = emb[:, None, :].repeat(1, self.n_streams, 1)
        for blk, st in zip(self.blocks, self.state):
            m = blk["m"]
            kind = "gdp" if blk["mixer"] == "gdp" else "attn"
            # Both reads at the head of a block see the streams before the mixer writes: the mixer's own input
            # and, for a MoE block, the "shortcut" input of the router and the routed experts
            # [ml5/model.py:415-445 input_reads; params.json moe.shortcut_moe_pos1].
            x = self.read_norm(streams, "layers.%d.attention_connection.reader.read_logit" % m, "layers.%d.attention_norm.weight" % m)
            if blk["ffn"] == "moe":
                shortcut = self.read_norm(streams, self.name(blk, "shortcut_moe_reader.read_logit"), self.name(blk, "shortcut_moe_pre_norm") + ".weight")
            upd = self.gdp(blk, st, x) if blk["mixer"] == "gdp" else self.sparse_attention(blk, st, x, n0)
            streams = self.write(streams, upd, "layers.%d.attention_connection" % m)
            self.dump("sub%02d_%s_in" % (m, kind), x)
            self.dump("sub%02d_%s_out" % (m, kind), upd)
            self.dump("sub%02d_%s_streams" % (m, kind), streams)
            if blk["ffn"] != "none":
                f = blk["f"]
                conn = self.name(blk, "ffn_connection.reader.read_logit")[:-len(".reader.read_logit")]
                y = self.read_norm(streams, conn + ".reader.read_logit", self.name(blk, "ffn_norm") + ".weight")
                if blk["ffn"] == "dense":
                    upd = self.dense_ffn(blk, y)
                else:
                    routed, shared = self.moe(blk, y, shortcut)
                    upd = routed + shared  # added in float32 inside the write [wide_residual.py:165-174]
                streams = self.write(streams, upd, conn)
                self.dump("sub%02d_%s_in" % (f, blk["ffn"] if blk["ffn"] == "moe" else "ffn"), y)
                self.dump("sub%02d_%s_out" % (f, blk["ffn"] if blk["ffn"] == "moe" else "ffn"), upd)
                self.dump("sub%02d_%s_streams" % (f, blk["ffn"] if blk["ffn"] == "moe" else "ffn"), streams)
            if not self.keep:
                self.wcache.clear()
        self.n_seen += T
        # final read + norm [ml5/model.py:831, wide_residual.py:447-448], then the output head in float32
        # (params.json unemb_logits_in_fp32 -> head_dtype float32, transformers_utils/configs/mistral.py:636-637;
        # output.weight is BF16 and not quantised: mistral.py:327)
        h = self.read_norm(streams, "wide_residual_readout.read_logit", "norm.weight")
        self.dump("final_normed", h)
        if not all_logits:
            h = h[-1:]
        w, _ = self.s.raw("output.weight")
        logits = torch.empty(h.shape[0], w.shape[0])
        for r in range(0, w.shape[0], 8192):  # the head is 262144 x 3072: a slice at a time
            logits[:, r:r + 8192] = h @ torch.from_numpy(bf16_bits_to_f32(w[r:r + 8192])).T
        self.dump("logits", logits)
        # --head-formats, an experiment: the same final state through the head re-coded, one dump a format
        # (logits_fp8, logits_fp4), so a format is set against BF16 on the very same pass.
        for fmt in getattr(self, "head_formats", ()):
            alt = torch.empty(h.shape[0], w.shape[0])
            for r in range(0, w.shape[0], 8192):
                alt[:, r:r + 8192] = h @ requantize(torch.from_numpy(bf16_bits_to_f32(w[r:r + 8192])), fmt).T
            self.dump("logits_" + fmt, alt)
        self.dump_dir = None
        return logits

    def mtp(self, *args):
        """TODO, not implemented: the multi-token-prediction drafter (tensors mtp_*). From ml5/mtp.py:107-297:
        x = mtp_linear([mtp_norm_e(embedding of the next token) | mtp_norm_h(final hidden state)]) (6144 -> 3072,
        FP8 linear); one ordinary single-stream pre-norm block mtp_layers.0 (sparse attention with its own
        indexer + latent MoE with shortcut = norm of the block input); mtp_norm; the trunk's output head.
        Whether "final hidden state" is before or after the trunk's final norm has not been traced."""
        raise NotImplementedError


# ----------------------------------------------------------------------------------------------------------------
# Unit tests on random tensors (no weights)
# ----------------------------------------------------------------------------------------------------------------


def selftest():
    torch.manual_seed(0)
    # E4M3 rounding against the 256 codes themselves: every value maps to itself, midpoints go to the even code
    codes = []
    for bits in range(128):
        e, mant = bits >> 3, bits & 7
        codes.append((mant / 8.0) * 2.0 ** -6 if e == 0 else (1 + mant / 8.0) * 2.0 ** (e - 7))
    grid = torch.tensor(codes[:127], dtype=torch.float32)  # code 127 would be 480 > 448: NaN/unused in e4m3fn
    assert grid.max().item() == 448.0
    assert torch.equal(e4m3_round(grid), grid) and torch.equal(e4m3_round(-grid), -grid)
    mid = (grid[:-1] + grid[1:]) / 2
    even = torch.where(torch.arange(126) % 2 == 0, grid[:-1], grid[1:])
    assert torch.equal(e4m3_round(mid), even)
    x = torch.randn(200000) * torch.logspace(-4, 3, 200000)
    nearest = grid[(x.abs().clamp(max=448)[:, None] - grid[None, :]).abs().argmin(1)] * torch.sign(x)
    assert torch.equal(e4m3_round(x).abs(), nearest.abs())
    if hasattr(torch, "float8_e4m3fn"):
        try:
            ref = x.clamp(-448, 448).to(torch.float8_e4m3fn).float()
            print("e4m3 vs torch cast: %d of %d differ" % ((ref != e4m3_round(x)).sum().item(), x.numel()))
        except Exception as err:  # the cast is not available on every build
            print("torch float8 cast unavailable:", err)
    # MXFP8 dynamic against the torch form in the fork's mxfp8_utils.py
    x = torch.randn(64, 96) * torch.logspace(-3, 3, 64)[:, None]
    b = x.view(64, 3, 32)
    amax = b.abs().amax(-1).clamp(min=torch.finfo(torch.float32).tiny)
    sb = (torch.ceil(torch.log2(amax / 448.0)) + 127.0).clamp(0, 254)
    desc = torch.exp2(sb - 127.0)
    ref = (e4m3_round(b / desc[:, :, None]) * desc[:, :, None]).view(64, 96)
    assert torch.equal(mxfp8_dynamic(x), ref)
    assert (mxfp8_dynamic(x) - x).abs().max() <= x.abs().max() / 448 * 32  # coarse sanity
    assert torch.equal(mxfp8_dynamic(torch.zeros(2, 32)), torch.zeros(2, 32))
    # power-of-two group scale: bit trick of the kernel
    x = torch.randn(50, 256) * torch.logspace(-3, 3, 50)[:, None]
    q, s = pow2_group_fp8(x, 128)
    a = (x.view(50, 2, 128).abs().amax(-1) / 448.0).numpy().view(np.uint32)
    ref_s = ((a + 0x7FFFFF) & 0x7F800000).view(np.float32)
    assert np.array_equal(s.numpy(), ref_s)
    assert q.abs().max() <= 448
    # MXFP4: every code in both nibbles, and a scale
    packed = np.arange(256, dtype=np.uint8).reshape(1, 256).repeat(2, 0)
    packed = np.concatenate([packed, packed], 1)[:, :512]
    scale = np.full((2, 32), 127, dtype=np.uint8)
    scale[1] = 125
    w = mxfp4_decode(packed, scale)
    assert w.shape == (2, 1024)
    for byte in (0x00, 0x21, 0xF7, 0x9C):
        assert w[0, 2 * byte].item() == E2M1[byte & 15] and w[0, 2 * byte + 1].item() == E2M1[byte >> 4]
        assert w[1, 2 * byte].item() == E2M1[byte & 15] / 4
    # BF16 bit patterns
    v = torch.randn(1000)
    bits = (round_bf16(v).numpy().view(np.uint32) >> 16).astype(np.uint16)
    assert np.array_equal(bf16_bits_to_f32(bits), round_bf16(v).numpy())
    # FP8 weights as the fork makes them at load: per (row, 32 columns) scale, torch's own cast as the reference.
    # Ties (odd multiples of half a step), values past the clamp and a block of zeros are put in by hand.
    g = torch.Generator().manual_seed(3)
    w = round_bf16(torch.randn(8, 96, generator=g) * 0.05)
    sc = torch.ldexp(torch.ones(8, 3), torch.randint(-12, -6, (8, 3), generator=g))
    w[0, :4] = torch.tensor([1.0625, 1.1875, -1.0625, 17.0]) * sc[0, 0]      # ties at step 1/8 (-> 1.0, 1.25, -1.0) and at step 2 (-> 16)
    w[1, 32:36] = torch.tensor([500.0, -500.0, 448.0, 464.0]) * sc[1, 1]     # saturates at +-448
    w[2, 64:96] = 0
    big = sc.repeat_interleave(32, 1)
    want = (w / big).clamp(-448, 448).to(torch.float8_e4m3fn).float() * big
    got = fp8_block_decode(w, sc)
    assert torch.equal(got, want), "FP8 weight rounding differs from torch's cast"
    assert torch.equal(got[0, :4] / sc[0, 0], torch.tensor([1.0, 1.25, -1.0, 16.0])) and torch.equal(got[1, 32:36] / sc[1, 1], torch.tensor([448.0, -448.0, 448.0, 448.0]))
    e8 = (sc.view(torch.int32) >> 23).to(torch.uint8)                       # the same scales as E8M0 exponents
    assert torch.equal(fp8_block_decode(w, e8), want)
    print("fp8 weights vs torch cast: ties to even, saturation, both scale forms ok")
    # the released pattern
    pat = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
    blocks = parse_pattern(pat, None)
    count = lambda k, val: sum(b[k] == val for b in blocks)
    assert (len(pat), len(blocks), count("mixer", "gdp"), count("mixer", "sparse"), count("ffn", "dense"), count("ffn", "moe"), count("ffn", "none")) == (72, 40, 32, 8, 4, 28, 8)
    assert [b["m"] for b in blocks if b["mixer"] == "sparse"] == [5, 12, 21, 30, 39, 48, 57, 64]
    print("selftest ok")


# ----------------------------------------------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--release", help="directory with params.json, consolidated.safetensors.index.json and the shards")
    ap.add_argument("--ids", help="comma-separated token ids")
    ap.add_argument("--dump", help="directory for the .npy dumps of the pass over --ids (greedy steps: gen000/, gen001/, ...)")
    ap.add_argument("--greedy", type=int, default=0, help="continue with N greedy tokens")
    ap.add_argument("--no-bf16", action="store_true", help="no BF16 rounding of intermediate tensors")
    ap.add_argument("--no-act-quant", action="store_true", help="no MXFP8 activation quantisation")
    ap.add_argument("--no-kv-quant", action="store_true", help="no FP8 key/value cache, no FP8 indexer")
    ap.add_argument("--keep-weights", action="store_true", help="keep every decoded weight in memory (about 40 GB) instead of re-reading per pass")
    ap.add_argument("--dump-only", help="comma-separated names, e.g. logits: dump only these (a long text is 13 GB otherwise)")
    ap.add_argument("--gdp-format", default="bf16", choices=["bf16", "fp8", "fp4", "i8", "i8g16", "fp8g16"], help="an experiment: the GDP mixers' BF16 linears re-coded with a scale per 32 (g16: 16) columns")
    ap.add_argument("--head-formats", default="", help="an experiment: comma-separated fp8,fp4; the head re-coded too, dumped beside the logits as logits_fp8, logits_fp4")
    ap.add_argument("--all-logits", action="store_true", help="dump the logits of every position, not only the last")
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--check-fp8-grid", metavar="LINEAR", help="e.g. layers.5.attention.wq: compare the stored BF16 weight with its FP8 decode")
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    if a.selftest:
        return selftest()
    store = Store(a.release)
    store.gdp_format = a.gdp_format
    if a.check_fp8_grid:
        w = store.f32(a.check_fp8_grid + ".weight")
        d = (store.linear(a.check_fp8_grid) - w).abs()
        print("%s: %d of %d values change, largest change %.3g (largest weight %.3g)" % (a.check_fp8_grid, (d > 0).sum().item(), d.numel(), d.max().item(), w.abs().max().item()))
        return
    with open(os.path.join(a.release, "params.json"), "r", encoding="utf-8") as f:
        params = json.load(f)
    model = Model(store, params, bf16=not a.no_bf16, act_quant=not a.no_act_quant, kv_quant=not a.no_kv_quant, keep_weights=a.keep_weights)
    model.head_formats = [f for f in a.head_formats.split(",") if f]
    ids = [int(t) for t in (open(a.ids[1:]).read() if a.ids.startswith("@") else a.ids).split(",")]
    model.dump_only = set(a.dump_only.split(",")) if a.dump_only else None
    logits = model.forward(ids, a.dump, a.all_logits)
    out = []
    for n in range(a.greedy + 1):
        top = torch.topk(logits[-1], 5)
        print("after %d tokens: top " % model.n_seen + " ".join("%d:%.4f" % (i, v) for v, i in zip(top.values.tolist(), top.indices.tolist())))
        if n == a.greedy:
            break
        out.append(int(top.indices[0]))
        logits = model.forward([out[-1]], os.path.join(a.dump, "gen%03d" % n) if a.dump else None)
    if out:
        print("greedy: " + ",".join(str(t) for t in out))


if __name__ == "__main__":
    main()
