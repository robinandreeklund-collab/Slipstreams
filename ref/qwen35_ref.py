"""Reference implementation of the Qwen3.5 text path (2B, 9B, ...: dimensions come from config.json) (MLX affine 4-bit, group 64) in numpy.

Purpose: correctness oracle for the engine. Speed does not matter here.
The math follows the checkpoint definition; the rounding points (bf16 after every op) follow
TensorFold's CPU reference so that greedy tokens can be compared. The summation order inside the
matrix products is the BLAS one, so the last bit can differ. The head multiplies by the dequantized
(unrounded) embedding matrix, like engines that work on the codes, and the logits are not rounded: an
earlier version used the bf16-rounded matrix, which put about +-0.15 of noise on every logit.
"""
import glob
import json
import os
import struct

import numpy as np

EPS, THETA, GROUP, CONV_TAPS = 1e-6, 1e7, 64, 4
PRE = "language_model.model."
HEAD_PRE = "language_model."


def bf16(x):
    """Round to nearest bf16 (ties to even), returned as float32."""
    u = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = (u + 0x7FFF + ((u >> 16) & 1)) & 0xFFFF0000
    return u.astype(np.uint32).view(np.float32)


def from_bf16_bits(raw):
    return (raw.astype(np.uint32) << 16).view(np.float32)


def silu(x):
    return x / (1.0 + np.exp(-x))


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def model_dir_of(path):
    return path if os.path.isdir(path) else os.path.dirname(os.path.abspath(path))


class Dims:
    """Text-path dimensions from config.json. KH key heads feed VH value heads (VH / KH value heads per key head)."""

    def __init__(self, path):
        c = json.load(open(os.path.join(model_dir_of(path), "config.json"), encoding="utf-8"))["text_config"]
        self.H, self.V, self.LAYERS, self.INTER = c["hidden_size"], c["vocab_size"], c["num_hidden_layers"], c["intermediate_size"]
        self.KH, self.VH = c["linear_num_key_heads"], c["linear_num_value_heads"]
        self.LD = c["linear_key_head_dim"]
        assert c["linear_value_head_dim"] == self.LD and c["linear_conv_kernel_dim"] == CONV_TAPS and self.VH % self.KH == 0
        self.CONV = (2 * self.KH + self.VH) * self.LD
        self.QH, self.KVH, self.HD = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        self.ROT = int(self.HD * c["rope_parameters"]["partial_rotary_factor"])
        assert c["rope_parameters"]["rope_theta"] == THETA and c["rms_norm_eps"] == EPS


class Checkpoint:
    """One or several safetensors shards (model.safetensors or model-0000i-of-0000n.safetensors) in a model dir."""

    def __init__(self, path):
        files = [path] if os.path.isfile(path) else sorted(glob.glob(os.path.join(path, "model*.safetensors")))
        self.h, self.where = {}, {}
        for fn in files:
            f = open(fn, "rb")
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
            h.pop("__metadata__", None)
            for k, e in h.items():
                self.where[k] = (f, 8 + n)
            self.h.update(h)

    def read(self, key):
        """Raw bytes of a tensor by its full key."""
        e = self.h[key]
        f, base = self.where[key]
        a, b = e["data_offsets"]
        f.seek(base + a)
        return f.read(b - a)

    def raw(self, name, pre=PRE):
        e = self.h[pre + name]
        buf = self.read(pre + name)
        dt = {"BF16": np.uint16, "U32": np.uint32, "F32": np.float32}[e["dtype"]]
        arr = np.frombuffer(buf, dtype=dt).reshape(e["shape"])
        return from_bf16_bits(arr) if e["dtype"] == "BF16" else arr

    def linear(self, name, pre=PRE):
        """Dequantized weight [N, K] in float32: w = scale * code + bias per group of 64 inputs."""
        words = self.raw(name + ".weight", pre)                       # [N, K/8], nibble e at bit 4*(e%8)
        n = words.shape[0]
        shifts = (4 * np.arange(8, dtype=np.uint32))[None, None, :]
        codes = ((words[:, :, None] >> shifts) & 0xF).reshape(n, -1).astype(np.float32)
        s = np.repeat(self.raw(name + ".scales", pre), GROUP, axis=1)
        b = np.repeat(self.raw(name + ".biases", pre), GROUP, axis=1)
        return codes * s + b


class Model:
    def __init__(self, path, linear=None):
        """linear(name, pre) may return another weight for a matrix (float original, another format); None = the file's."""
        ck = Checkpoint(path)
        file_linear = ck.linear

        def lin(name, pre=PRE):
            w = linear(name, pre) if linear else None
            return file_linear(name, pre) if w is None else np.ascontiguousarray(w, dtype=np.float32)
        self.d = d = Dims(path)
        emb = lin("embed_tokens")                           # [V, H] dequantized
        self.embed = bf16(emb)                                    # embedding rows are bf16 activations
        # The output head is tied with the embedding (2B) or a matrix of its own (9B: language_model.lm_head).
        head = lin("lm_head", HEAD_PRE) if (HEAD_PRE + "lm_head.weight") in ck.h else None
        if head is None and linear:                               # tied in the file, but the caller may have a head of its own
            head = linear("lm_head", HEAD_PRE)
        self.head = emb if head is None else np.ascontiguousarray(head, dtype=np.float32)
        self.norm = ck.raw("norm.weight")
        self.layers = []
        for i in range(d.LAYERS):
            p = f"layers.{i}."
            L = {"in_norm": ck.raw(p + "input_layernorm.weight"),
                 "post_norm": ck.raw(p + "post_attention_layernorm.weight"),
                 "gate": lin(p + "mlp.gate_proj"), "up": lin(p + "mlp.up_proj"),
                 "down": lin(p + "mlp.down_proj")}
            if (PRE + p + "linear_attn.A_log") in ck.h:
                a = p + "linear_attn."
                L.update(kind="delta", qkv=lin(a + "in_proj_qkv"), z=lin(a + "in_proj_z"),
                         a=lin(a + "in_proj_a"), b=lin(a + "in_proj_b"),
                         out=lin(a + "out_proj"), a_log=ck.raw(a + "A_log").astype(np.float64),
                         dt_bias=ck.raw(a + "dt_bias").astype(np.float64),
                         conv=ck.raw(a + "conv1d.weight").reshape(d.CONV, CONV_TAPS).astype(np.float64),
                         gnorm=ck.raw(a + "norm.weight").astype(np.float64))
            else:
                a = p + "self_attn."
                L.update(kind="attn", q=lin(a + "q_proj"), k=lin(a + "k_proj"),
                         v=lin(a + "v_proj"), o=lin(a + "o_proj"),
                         q_norm=ck.raw(a + "q_norm.weight").astype(np.float64),
                         k_norm=ck.raw(a + "k_norm.weight").astype(np.float64))
            self.layers.append(L)
        half = d.ROT // 2
        self.inv_freq = THETA ** (-(2.0 * np.arange(half)) / d.ROT)

    def new_state(self):
        st = []
        for L in self.layers:
            if L["kind"] == "delta":
                st.append({"conv": np.zeros((CONV_TAPS - 1, self.d.CONV), np.float32),
                           "S": np.zeros((self.d.VH, self.d.LD, self.d.LD), np.float32)})
            else:
                st.append({"k": [], "v": []})
        return {"layers": st, "pos": 0}

    @staticmethod
    def rmsnorm(x, w):
        x64 = x.astype(np.float64)
        inv = 1.0 / np.sqrt(np.mean(x64 * x64) + EPS)
        return bf16(w.astype(np.float64) * (x64 * inv))

    @staticmethod
    def proj(W, x):
        return bf16(W @ x)

    def rotate(self, x, pos):
        """x: [heads, head dim]; the first ROT dims are rotated as (i, i + ROT/2) pairs."""
        half, ROT_DIM = self.d.ROT // 2, self.d.ROT
        ang = pos * self.inv_freq
        cs, sn = np.cos(ang), np.sin(ang)
        x = x.astype(np.float64)
        out = x.copy()
        a, b = x[:, :half], x[:, half:ROT_DIM]
        out[:, :half] = a * cs - b * sn
        out[:, half:ROT_DIM] = b * cs + a * sn
        return bf16(out)

    def delta(self, L, st, x):
        qkv = self.proj(L["qkv"], x)
        z = self.proj(L["z"], x).astype(np.float64)
        a = self.proj(L["a"], x).astype(np.float64)
        b = self.proj(L["b"], x).astype(np.float64)
        KH, VH, LD = self.d.KH, self.d.VH, self.d.LD
        win = np.concatenate([st["conv"], qkv[None, :]], axis=0).astype(np.float64)   # [4, CONV]
        c = silu((L["conv"].T * win).sum(axis=0)).reshape(2 * KH + VH, LD)
        st["conv"] = win[1:].astype(np.float32)
        qk = c[:2 * KH]
        inv = 1.0 / np.sqrt((qk * qk).sum(axis=1, keepdims=True) / LD + 1e-6 / LD)
        # every key head serves VH / KH consecutive value heads
        q = np.repeat(bf16(qk[:KH] * inv[:KH] / LD), VH // KH, axis=0)
        k = np.repeat(bf16(qk[KH:] * inv[KH:] / np.sqrt(LD)), VH // KH, axis=0)
        v = bf16(c[2 * KH:])
        s = a + L["dt_bias"]
        softplus = np.maximum(s, 0.0) + np.log1p(np.exp(-np.abs(s)))
        g = np.exp(-np.exp(L["a_log"]) * softplus).astype(np.float32)
        beta = bf16(sigmoid(b))
        S = st["S"] * g[:, None, None]                                   # [h, dv, dk]
        kv_mem = np.einsum("hvk,hk->hv", S, k)
        d = (v - kv_mem) * beta[:, None]
        S = S + d[:, :, None] * k[:, None, :]
        st["S"] = S.astype(np.float32)
        y = bf16(np.einsum("hvk,hk->hv", st["S"], q)).astype(np.float64)
        inv = 1.0 / np.sqrt((y * y).mean(axis=1, keepdims=True) + EPS)
        mix = bf16(silu(z.reshape(self.d.VH, self.d.LD)) * (L["gnorm"][None, :] * (y * inv)))
        return self.proj(L["out"], mix.reshape(-1))

    def attn(self, L, st, x, pos):
        Q_HEADS, KV_HEADS, HEAD_DIM = self.d.QH, self.d.KVH, self.d.HD
        qraw = self.proj(L["q"], x).reshape(Q_HEADS, 2 * HEAD_DIM).astype(np.float64)
        k = self.proj(L["k"], x).reshape(KV_HEADS, HEAD_DIM).astype(np.float64)
        v = self.proj(L["v"], x).reshape(KV_HEADS, HEAD_DIM)

        def hnorm(t, w):
            inv = 1.0 / np.sqrt((t * t).mean(axis=1, keepdims=True) + 1e-6)
            return bf16(w[None, :] * (t * inv))

        q = self.rotate(hnorm(qraw[:, :HEAD_DIM], L["q_norm"]), pos).astype(np.float64)
        st["k"].append(self.rotate(hnorm(k, L["k_norm"]), pos))
        st["v"].append(v)
        K = np.stack(st["k"]).astype(np.float64)                         # [T, kvh, 256]
        V = np.stack(st["v"]).astype(np.float64)
        y = np.empty((Q_HEADS, HEAD_DIM), np.float32)
        for h in range(Q_HEADS):
            kh = h // (Q_HEADS // KV_HEADS)
            sc = (K[:, kh, :] @ q[h]) / np.sqrt(HEAD_DIM)
            w = np.exp(sc - sc.max())
            y[h] = bf16((w @ V[:, kh, :]) / w.sum())
        mix = bf16(y.astype(np.float64) * sigmoid(qraw[:, HEAD_DIM:]))
        return self.proj(L["o"], mix.reshape(-1))

    def step(self, state, token):
        """Run one token through the model; returns logits [V] and updates the state."""
        h = self.embed[token].copy()
        r = None
        for i, L in enumerate(self.layers):
            if r is not None:
                h = bf16(h.astype(np.float64) + r)
            x = self.rmsnorm(h, L["in_norm"])
            st = state["layers"][i]
            r = self.delta(L, st, x) if L["kind"] == "delta" else self.attn(L, st, x, state["pos"])
            h = bf16(h.astype(np.float64) + r)
            x = self.rmsnorm(h, L["post_norm"])
            act = bf16(silu(self.proj(L["gate"], x).astype(np.float64)) * self.proj(L["up"], x))
            r = self.proj(L["down"], act)
        h = bf16(h.astype(np.float64) + r)
        x = self.rmsnorm(h, self.norm)
        state["pos"] += 1
        return self.head @ x

    def generate(self, prompt_ids, max_new, eos=(248044, 248046)):
        state = self.new_state()
        logits = None
        for t in prompt_ids:
            logits = self.step(state, t)
        out, margins = [], []
        for _ in range(max_new):
            top2 = np.argpartition(logits, -2)[-2:]
            top2 = top2[np.argsort(logits[top2])[::-1]]
            nxt = int(top2[0])
            out.append(nxt)
            margins.append(float(logits[top2[0]] - logits[top2[1]]))
            if nxt in eos:
                break
            logits = self.step(state, nxt)
        return out, margins
