"""Reference forward pass for Qwen4-35B-A3B, text only, one stream, one token at a time.

Written from the model's config.json and the reference implementation (transformers, models/qwen4_moe): this is the
arithmetic the engine has to reproduce, in the order the engine runs it (a step per token, all state explicit).
Everything is float32 on the CPU; the weights stay memory-mapped in their stored type and are converted where used,
so the 114 GB checkpoint does not have to fit in memory (a token touches 9 of 257 experts per layer and 16 rows of
the n-gram table).

    python tools/q4_ref.py <model dir> --tokens 1,2,3 [--new 8] [--dump out.json]
    python tools/q4_ref.py <model dir> --prompt "text" [--new 8]      (tokenizer-compat/tokenizer.json)
    python tools/q4_ref.py <model dir> --q <packed dir> <tag> ...     the arithmetic of the engine on packed weights

--force <file> (with --q): the residual streams engine/q4.exe --hs wrote. After every layer the difference to the
engine's is recorded and the engine's values are taken over, so every layer is compared on the same input and a
difference cannot grow from layer to layer. (One int8 value of an input that rounds the other way changes a layer's
output by about 1e-3; that happens about once per token and is what an unforced comparison amplifies.)

--q reads the matrices engine/pack_q4.py wrote and computes every product the way the kernel k_mmq does: the input
is rotated (signs, Hadamard), rounded to int8 with one scale, multiplied with the integer tile values, and the row
scale is applied to the exact integer sum. What is left between this and the engine is float rounding.

--dump writes, per position, the hidden state after every layer (norm and first values) and the top logits, for
comparison with another implementation.
"""
import argparse
import json
import math
import os
import struct
import sys

import warnings

import numpy as np
import torch
import torch.nn.functional as F

torch.set_grad_enabled(False)
warnings.filterwarnings("ignore", message=".*non-writable.*")
NP_TYPES = {"BF16": (np.int16, torch.bfloat16), "F32": (np.float32, torch.float32), "F16": (np.float16, torch.float16), "I64": (np.int64, torch.int64)}


class Checkpoint:
    """The tensors of a sharded safetensors checkpoint as memory-mapped torch tensors."""

    def __init__(self, d):
        self.where = {}
        self.maps = {}
        for name, f in json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"].items():
            self.where[name] = os.path.join(d, f)
        self.heads = {}

    def _head(self, f):
        if f not in self.heads:
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                self.heads[f] = (json.loads(fh.read(n)), 8 + n)
        return self.heads[f]

    def raw(self, name):
        f = self.where[name]
        head, base = self._head(f)
        info = head[name]
        npt, tt = NP_TYPES[info["dtype"]]
        if f not in self.maps:
            self.maps[f] = np.memmap(f, dtype=np.uint8, mode="r")      # read-only: a private mapping would be charged in full
        a, b = info["data_offsets"]
        t = torch.from_numpy(self.maps[f][base + a : base + b].view(npt))
        return (t.view(tt) if tt is not t.dtype else t).reshape(info["shape"])

    def f32(self, name):
        return self.raw(name).float()

    def has(self, name):
        return name in self.where


def rms(x, w, eps, group=None):
    """x * rsqrt(mean(x^2) + eps) * (1 + w), per group of `group` values when given."""
    shape = x.shape
    if group is not None:
        x = x.reshape(-1, group)
    x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    return x.reshape(shape) * (1.0 + w)


class Model:
    def __init__(self, d):
        self.cfg = json.load(open(os.path.join(d, "config.json")))["text_config"]
        c = self.cfg
        self.ck = Checkpoint(d)
        self.P = "model.language_model."
        self.H, self.HC, self.eps = c["hidden_size"], c["hc_count"], c["rms_norm_eps"]
        self.L = c["num_hidden_layers"]
        self.types = c["layer_types"]
        self.eos = c["eos_token_id"][0] if isinstance(c["eos_token_id"], list) else c["eos_token_id"]
        self.cache = {}
        # Rotary: a quarter of the attention head dimension; text positions are the same on all three axes.
        rd = int(c["head_dim"] * c["rope_parameters"]["partial_rotary_factor"])
        self.inv_freq = 1.0 / (c["rope_parameters"]["rope_theta"] ** (torch.arange(0, rd, 2, dtype=torch.float32) / rd))
        self.reset()

    def w(self, name):
        """A dense weight as float32, converted once."""
        if name not in self.cache:
            self.cache[name] = self.ck.f32(self.P + name)
        return self.cache[name]

    def reset(self):
        c = self.cfg
        self.pos = 0
        self.tokens = []
        nk, nv, dk = c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"]
        conv = 2 * nk * dk + nv * c["linear_value_head_dim"]
        self.gdn_conv = {i: torch.zeros(conv, c["linear_conv_kernel_dim"] - 1) for i in range(self.L) if self.types[i] == "linear_attention"}
        self.gdn_S = {i: torch.zeros(nv, dk, c["linear_value_head_dim"]) for i in self.gdn_conv}
        self.att_k = {i: [] for i in range(self.L) if self.types[i] != "linear_attention"}
        self.att_v = {i: [] for i in self.att_k}
        self.idx_k = {i: [] for i in self.att_k}          # raw indexer keys per token
        self.idx_g = {i: [] for i in self.att_k}          # finished block keys (mean, norm, rotary of the block's first position)
        self.ple_conv = None
        self.forced = []

    def rope(self, pos):
        f = pos * self.inv_freq
        return torch.cat((f.cos(), f.cos())), torch.cat((f.sin(), f.sin()))

    @staticmethod
    def rot(x, cos, sin):
        """Rotary on the first len(cos) values of the last axis."""
        n = cos.shape[-1]
        a, rest = x[..., :n], x[..., n:]
        half = torch.cat((-a[..., n // 2 :], a[..., : n // 2]), dim=-1)
        return torch.cat((a * cos + half * sin, rest), dim=-1)

    # ---- the matrix products, by the engine's matrix names (QModel replaces these) ---------------------------------
    @staticmethod
    def hpre(name):
        """Engine name of a residual gate ("L3.a", "L3.m", "mixer") -> prefix in the checkpoint."""
        if name == "mixer":
            return "hyper_connection_mixer."
        i, side = name[1:].split(".")
        return f"layers.{i}." + ("attn" if side == "a" else "mlp") + "_hyper_connection."

    def p_mix(self, name, hn):
        pre = self.hpre(name)
        inj = self.w(pre + "block_inject_weight.weight") @ hn / self.HC if name != "mixer" else None
        return self.w(pre + "input_mix_weight_down.weight") @ hn / self.HC, inj

    def p_mixu(self, name, a):
        return self.w(self.hpre(name) + "input_mix_weight_up.weight") @ a

    def p_gdn_in(self, i, x):
        pre = f"layers.{i}.linear_attn.in_proj_"
        return [self.w(pre + part + ".weight") @ x for part in ("qkv", "z", "a", "b")]

    def p_gdn_out(self, i, v):
        return self.w(f"layers.{i}.linear_attn.out_proj.weight") @ v

    def p_attn_in(self, i, x):
        pre = f"layers.{i}.self_attn."
        return [self.w(pre + part + ".weight") @ x for part in ("q_proj", "k_proj", "v_proj", "indexer.index_qk_proj")]

    def p_attn_out(self, i, v):
        return self.w(f"layers.{i}.self_attn.o_proj.weight") @ v

    def p_shared(self, i, x):
        pre = f"layers.{i}.mlp.shared_expert."
        return self.w(pre + "gate_proj.weight") @ x, self.w(pre + "up_proj.weight") @ x

    def p_sdown(self, i, a):
        return self.w(f"layers.{i}.mlp.shared_expert.down_proj.weight") @ a

    def p_egu(self, i, e, x):
        h = self.ck.raw(self.P + f"layers.{i}.mlp.experts.gate_up_proj")[e].float() @ x
        inter = self.cfg["moe_intermediate_size"]
        return h[:inter], h[inter:]

    def p_edown(self, i, e, a):
        return self.ck.raw(self.P + f"layers.{i}.mlp.experts.down_proj")[e].float() @ a

    def p_ple(self, i, emb):
        return self.w(f"layers.{i}.ple.key_proj.weight") @ emb, self.w(f"layers.{i}.ple.value_proj.weight") @ emb

    def p_head(self, x):
        if "lm_head" not in self.cache:
            self.cache["lm_head"] = self.ck.f32("lm_head.weight")
        return self.cache["lm_head"] @ x

    def p_embed(self, tok):
        return self.ck.raw(self.P + "embed_tokens.weight")[tok].float()

    # ---- the gated residual around every sublayer: 4 streams in, one mixed input, write-back weights -------------
    def mix(self, hs, name, combine=True):
        hn = rms(hs, self.w(self.hpre(name) + "hc_norm.weight"), self.eps, self.H)
        d, inj = self.p_mix(name, hn)
        m = torch.sigmoid(self.p_mixu(name, F.silu(d)))
        x = (m * hn).reshape(self.HC, self.H).mean(0)
        if not combine:
            return x
        return x, 2 * torch.sigmoid(inj)

    def write(self, hs, y, inj):
        return hs + (inj[:, None] * y[None, :]).reshape(-1)

    # ---- Gated DeltaNet, one token -------------------------------------------------------------------------------
    def gdn(self, i, x):
        c, pre = self.cfg, f"layers.{i}.linear_attn."
        nk, nv, dk, dv = c["linear_num_key_heads"], c["linear_num_value_heads"], c["linear_key_head_dim"], c["linear_value_head_dim"]
        qkv, z, pa, pb = self.p_gdn_in(i, x)
        z = z.reshape(nv, dv)
        beta = torch.sigmoid(pb)
        g = -self.w(pre + "A_log").exp() * F.softplus(pa + self.w(pre + "dt_bias"))
        win = torch.cat((self.gdn_conv[i], qkv[:, None]), dim=1)              # [channels][kernel]
        self.gdn_conv[i] = win[:, 1:].clone()
        qkv = F.silu((win * self.w(pre + "conv1d.weight")[:, 0, :]).sum(1))
        q, k, v = qkv[: nk * dk].reshape(nk, dk), qkv[nk * dk : 2 * nk * dk].reshape(nk, dk), qkv[2 * nk * dk :].reshape(nv, dv)
        q, k = q.repeat_interleave(nv // nk, dim=0), k.repeat_interleave(nv // nk, dim=0)
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6) / math.sqrt(dk)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
        S = self.gdn_S[i] * g.exp()[:, None, None]
        delta = (v - (S * k[:, :, None]).sum(1)) * beta[:, None]
        S = S + k[:, :, None] * delta[:, None, :]
        self.gdn_S[i] = S
        o = (S * q[:, :, None]).sum(1)                                        # [value heads][dv]
        o = self.w(pre + "norm.weight") * (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + self.eps))
        act = torch.sigmoid if (c.get("output_gate_type") or c["hidden_act"]) == "sigmoid" else F.silu
        return self.p_gdn_out(i, (o * act(z)).reshape(-1))

    # ---- sparse attention, one token -----------------------------------------------------------------------------
    def attn(self, i, x):
        c, pre = self.cfg, f"layers.{i}.self_attn."
        nh, nkv, hd = c["num_attention_heads"], c["num_key_value_heads"], c["head_dim"]
        cos, sin = self.rope(self.pos)
        qg, pk, pv, qk = self.p_attn_in(i, x)
        qg = qg.reshape(nh, 2 * hd)
        q, gate = qg[:, :hd], qg[:, hd:]
        q = self.rot(rms(q, self.w(pre + "q_norm.weight"), self.eps), cos, sin)
        k = self.rot(rms(pk.reshape(nkv, hd), self.w(pre + "k_norm.weight"), self.eps), cos, sin)
        v = pv.reshape(nkv, hd)
        self.att_k[i].append(k)
        self.att_v[i].append(v)
        # Indexer: blocks of `ratio` tokens, scored by the mean of their keys; the best budget / ratio finished blocks
        # and the unfinished block (which holds this token) are attended.
        ih, ikh, idim, ratio = c["indexer_n_heads"], c["indexer_kv_heads"], c["indexer_head_dim"], c["indexer_compress_ratio"]
        assert ikh == 1
        iq = self.rot(rms(qk[: ih * idim].reshape(ih, idim), self.w(pre + "indexer.q_layernorm.weight"), self.eps), cos, sin)
        self.idx_k[i].append(qk[ih * idim :])
        n = self.pos + 1
        if n % ratio == 0:                                                    # a block is finished by this token
            gk = rms(torch.stack(self.idx_k[i][n - ratio : n]).mean(0), self.w(pre + "indexer.k_layernorm.weight"), self.eps)
            gcos, gsin = self.rope(n - ratio)
            self.idx_g[i].append(self.rot(gk, gcos, gsin))
        done = n // ratio
        keep = list(range(done * ratio, n))
        if done:
            sc = (torch.stack(self.idx_g[i]) @ iq.T).relu().sum(-1) / math.sqrt(idim)   # [blocks]
            top = sc.topk(min(c["indexer_budget"] // ratio, done)).indices.tolist()
            keep = sorted(t for b in top for t in range(b * ratio, b * ratio + ratio)) + keep
        K, V = torch.stack([self.att_k[i][t] for t in keep]), torch.stack([self.att_v[i][t] for t in keep])   # [T][kv heads][hd]
        rep = nh // nkv
        K, V = K.repeat_interleave(rep, dim=1), V.repeat_interleave(rep, dim=1)                              # [T][heads][hd]
        p = torch.softmax((K * q[None]).sum(-1) * hd ** -0.5, dim=0)                                         # [T][heads]
        o = (p[:, :, None] * V).sum(0)
        return self.p_attn_out(i, (o * torch.sigmoid(gate)).reshape(-1))

    # ---- routed experts plus the shared one ----------------------------------------------------------------------
    def moe(self, i, x):
        c, pre = self.cfg, f"layers.{i}.mlp."
        probs = torch.softmax(self.w(pre + "gate.weight") @ x, dim=-1)
        val, idx = probs.topk(c["num_experts_per_tok"])
        val = val / val.sum()                                                 # norm_topk_prob
        out = torch.zeros(self.H)
        for e, wgt in zip(idx.tolist(), val.tolist()):
            g, u = self.p_egu(i, e, x)
            out += wgt * self.p_edown(i, e, F.silu(g) * u)
        g, u = self.p_shared(i, x)
        sh = self.p_sdown(i, F.silu(g) * u)
        self.last_experts = idx.tolist()
        return out + torch.sigmoid(self.w(pre + "shared_expert_gate.weight") @ x) * sh

    # ---- hashed n-gram embedding, added to all streams before the layer that owns it ------------------------------
    def ngram_rows(self, i):
        """The 16 table rows of the newest token: 8 hashes of the last two tokens, 8 of the last three."""
        c, pre = self.cfg, f"layers.{i}.ple.ple_embedding."
        mult = [int(v) for v in self.ck.raw(self.P + pre + "layer_multipliers").tolist()]
        sizes = self.ck.raw(self.P + pre + "ngram_heads_vocab_sizes").tolist()
        offs = self.ck.raw(self.P + pre + "ngram_heads_offsets").tolist()
        hist = [self.eos] * (c["ngram_size"] - 1) + self.tokens
        # A context does not reach back past an end-of-sequence token (or the start): those slots read as eos.
        shifted = []
        for s in range(c["ngram_size"]):
            t = hist[-1 - s]
            if any(hist[-1 - j] == self.eos for j in range(1, s + 1)) and s:
                t = self.eos
            shifted.append(t)

        def wrap(v):                                                          # int64 arithmetic as the reference does it
            v &= (1 << 64) - 1
            return v - (1 << 64) if v >> 63 else v

        rows, hp = [], c["heads_per_ngram"]
        for n in range(2, c["ngram_size"] + 1):
            m = wrap(shifted[0] * mult[0])
            for p in range(1, n):
                m ^= wrap(shifted[p] * mult[p])
            for h in range((n - 2) * hp, (n - 1) * hp):
                rows.append(m % sizes[h] + offs[h])                           # python's % is torch.remainder for a positive modulus
        return rows

    def ngram_embed(self, i):
        pre = self.P + f"layers.{i}.ple.ple_embedding.ngram_embedding."
        if "shards" not in self.cache:
            n = 0
            while self.ck.has(pre + f"shard_{n}.weight"):
                n += 1
            self.cache["shards"] = [self.ck.raw(pre + f"shard_{j}.weight") for j in range(n)]
        sh = self.cache["shards"]
        rows = self.ngram_rows(i)
        if sh[0].shape[1] * len(sh) == self.cfg["ple_embed_dim"] // len(rows) and sh[0].shape[1] != self.cfg["ple_embed_dim"] // len(rows):
            # split along the embedding dimension: a row is the concatenation of the shards' rows
            return torch.cat([torch.cat([s[r].float() for s in sh]) for r in rows])
        out = []                                                              # split along the rows
        for r in rows:
            for s in sh:
                if r < s.shape[0]:
                    out.append(s[r].float())
                    break
                r -= s.shape[0]
        return torch.cat(out)

    def ple(self, i, hs):
        c, pre = self.cfg, f"layers.{i}.ple."
        emb = self.ngram_embed(i)
        key, value = self.p_ple(i, emb)
        key = rms(key, self.w(pre + "norm_key.weight"), self.eps, self.H).reshape(self.HC, self.H)
        query = rms(hs, self.w(pre + "norm_query.weight"), self.eps, self.H).reshape(self.HC, self.H)
        gate = (key * query).sum(-1, keepdim=True) / math.sqrt(self.H)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gv = (torch.sigmoid(gate) * value[None, :]).reshape(-1)
        gvn = rms(gv, self.w(pre + "norm_conv.weight"), self.eps, self.H)
        kk, dil = c["ple_conv_kernel_size"], c["ngram_size"]
        if self.ple_conv is None:
            self.ple_conv = torch.zeros(gvn.shape[0], (kk - 1) * dil)
        win = torch.cat((self.ple_conv, gvn[:, None]), dim=1)                 # the last (kk - 1) * dil inputs and this one
        self.ple_conv = win[:, 1:].clone()
        taps = win[:, ::dil]                                                  # kernel tap j reads the input (kk - 1 - j) * dil steps back
        return gv + F.silu((taps * self.w(pre + "conv1d.weight")[:, 0, :]).sum(1))

    # ---- one token in, logits out --------------------------------------------------------------------------------
    def step(self, tok, trace=None, force=None):
        self.tokens.append(tok)
        hs = self.p_embed(tok).repeat(self.HC)
        ple_layers = [v - 1 for v in self.cfg["ple_layer_ids"]]
        for i in range(self.L):
            if i in ple_layers:
                hs = hs + self.ple(i, hs)
            x, inj = self.mix(hs, f"L{i}.a")
            y = self.gdn(i, x) if self.types[i] == "linear_attention" else self.attn(i, x)
            hs = self.write(hs, y, inj)
            x, inj = self.mix(hs, f"L{i}.m")
            hs = self.write(hs, self.moe(i, x), inj)
            if force is not None:
                self.forced.append((self.pos, i, float((hs - force[i]).norm() / force[i].norm())))
                hs = force[i].clone()
            if trace is not None:
                trace.append({"layer": i, "norm": float(hs.norm()), "head": [float(v) for v in hs[:4]], "experts": self.last_experts})
        x = self.mix(hs, "mixer", combine=False)
        self.pos += 1
        return self.p_head(x)


class QModel(Model):
    """The same forward pass on the weights engine/pack_q4.py wrote, every product computed as k_mmq computes it."""

    def __init__(self, d, packed, tag):
        super().__init__(d)
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine"))
        import qformat
        self.qf = qformat
        self.qt, self.dt = {}, {}
        for tab, fn in ((self.qt, f"q-{tag}.txt"), (self.dt, "q4-dense.txt")):
            for line in open(os.path.join(packed, fn)):
                name, off, size = line.split()
                tab[name] = (int(off), int(size))
        self.qb = np.memmap(os.path.join(packed, f"q-{tag}.bin"), dtype=np.uint8, mode="r")
        self.db = np.memmap(os.path.join(packed, "q4-dense.bin"), dtype=np.uint8, mode="r")
        self.qcache = {}

    def part(self, tab, blob, name, dtype):
        off, size = tab[name]
        return blob[off:off + size].view(dtype)

    def bf16(self, name, cols):
        if name not in self.qcache:
            bits = np.asarray(self.part(self.dt, self.db, name, np.uint16)).astype(np.uint32) << 16
            self.qcache[name] = torch.from_numpy(bits.view(np.float32).reshape(-1, cols).copy())
        return self.qcache[name]

    def qlin(self, name, x, r0=0, r1=None):
        """Rows r0 .. r1 (multiples of 16) of the packed matrix `name` times x."""
        qf = self.qf
        rs = self.part(self.qt, self.qb, name + ".R", np.float32)
        sg = self.part(self.qt, self.qb, name + ".G", np.float32)
        n, k = len(rs), len(sg)
        r1 = n if r1 is None else r1
        code = qf.code_of_size(self.qt[name + ".Q"][1], n, k)
        key = (name, r0, r1)
        if key not in self.qcache:                                        # the integer tile values, [rows][K]
            per = qf.words_per_tile(code) * 4 * 32 * (k // 512)           # bytes per set of 16 rows
            off = self.qt[name + ".Q"][0]
            raw = self.qb[off + r0 // 16 * per:off + r1 // 16 * per].tobytes()
            if len(self.qcache) > 6000:                                   # the real model: 3 MB per expert used, do not keep them all
                for kk in [kk for kk in self.qcache if isinstance(kk, tuple) and kk[2] - kk[1] < 4096]: del self.qcache[kk]
            self.qcache[key] = qf.from_steps(qf.unpack_words(code, qf.tile_words(raw, code)), r1 - r0, k).astype(np.uint8)
        q = self.qcache[key]
        xr = qf.fwht(np.ascontiguousarray((x.numpy() * sg)[None, :], np.float32), qf.block_of(k))[0]
        mx = np.float32(np.abs(xr).max())
        inv = np.float32(127.0) / mx if mx > 0 else np.float32(0)
        x8 = np.rint(xr * inv)
        exact = np.float64 if k * 63 * 127 >= 1 << 24 else np.float32   # the sums are integers: keep them exact
        s = (q.astype(exact) @ x8.astype(exact)).astype(np.int64).astype(np.float32)
        c0 = np.float32(qf.CODES[code][4]) * np.float32(x8.sum())
        return torch.from_numpy((s - c0) * ((mx * np.float32(1.0 / 127.0)) * rs[r0:r1]))

    def p_mix(self, name, hn):
        y = self.qlin(name + ".mix", hn) / self.HC
        R = self.cfg["hc_lowrank"]
        return y[:R], (y[R:R + self.HC] if name != "mixer" else None)

    def p_mixu(self, name, a):
        return self.bf16(name + ".mixu", self.cfg["hc_lowrank"]) @ a

    def p_gdn_in(self, i, x):
        c = self.cfg
        nq = 2 * c["linear_num_key_heads"] * c["linear_key_head_dim"] + c["linear_num_value_heads"] * c["linear_value_head_dim"]
        nz, nv = c["linear_num_value_heads"] * c["linear_value_head_dim"], c["linear_num_value_heads"]
        y = self.qlin(f"L{i}.in", x)
        return y[:nq], y[nq:nq + nz], y[nq + nz:nq + nz + nv], y[nq + nz + nv:]

    def p_gdn_out(self, i, v):
        return self.qlin(f"L{i}.out", v)

    def p_attn_in(self, i, x):
        c = self.cfg
        a, b = c["num_attention_heads"] * 2 * c["head_dim"], c["num_key_value_heads"] * c["head_dim"]
        y = self.qlin(f"L{i}.qkv", x)
        return y[:a], y[a:a + b], y[a + b:a + 2 * b], y[a + 2 * b:]

    def p_attn_out(self, i, v):
        return self.qlin(f"L{i}.o", v)

    def p_shared(self, i, x):
        y = self.qlin(f"L{i}.sgu", x)
        return y[0::2], y[1::2]

    def p_sdown(self, i, a):
        return self.qlin(f"L{i}.sdown", a)

    def p_egu(self, i, e, x):
        n = 2 * self.cfg["moe_intermediate_size"]
        y = self.qlin(f"L{i}.egu", x, e * n, (e + 1) * n)
        return y[0::2], y[1::2]

    def p_edown(self, i, e, a):
        return self.qlin(f"L{i}.edown", a, e * self.H, (e + 1) * self.H)

    def p_ple(self, i, emb):
        y = self.qlin("ple.kv", emb)
        return y[:self.HC * self.H], y[self.HC * self.H:]

    def p_head(self, x):
        return self.qlin("head", x)

    def p_embed(self, tok):
        return self.bf16("embed", self.H)[tok]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--tokens")
    ap.add_argument("--prompt")
    ap.add_argument("--new", type=int, default=8)
    ap.add_argument("--dump")
    ap.add_argument("--q", nargs=2, metavar=("PACKED", "TAG"))
    ap.add_argument("--force")
    a = ap.parse_args()
    if a.tokens:
        toks = [int(t) for t in a.tokens.split(",")]
    else:
        from tokenizers import Tokenizer
        toks = Tokenizer.from_file(os.path.join(a.dir, "tokenizer-compat", "tokenizer.json")).encode(a.prompt).ids
    m = QModel(a.dir, *a.q) if a.q else Model(a.dir)
    print("prompt tokens:", toks, flush=True)
    out, dump = [], []
    force = torch.from_numpy(np.fromfile(a.force, np.float32).reshape(-1, m.L, m.HC * m.H)) if a.force else None
    for n in range(len(toks) + a.new - 1 if force is None else len(force)):
        tok = toks[n] if n < len(toks) else out[-1]
        trace = [] if a.dump else None
        logits = m.step(tok, trace, None if force is None else force[n])
        top = logits.topk(5)
        if n >= len(toks) - 1:
            out.append(int(top.indices[0]))
        print(f"pos {n} token {tok}: top {[(int(i), round(float(v), 3)) for v, i in zip(top.values, top.indices)]}", flush=True)
        if a.dump:
            dump.append({"pos": n, "token": tok, "top": [(int(i), float(v)) for v, i in zip(top.values, top.indices)], "layers": trace})
    print("generated:", out)
    if force is not None:
        d = np.array([v for _, _, v in m.forced]).reshape(-1, m.L)
        print("per layer, relative difference of the residual streams on the same input (positions x layers):")
        for i in range(m.L):
            c = d[:, i]
            print(f"  layer {i:2d} ({m.types[i][:6]}): median {np.median(c):.1e}, max {c.max():.1e} at pos {int(c.argmax())}, over 1e-5: {int((c > 1e-5).sum())}, over 1e-2: {int((c > 1e-2).sum())}")
        print(f"all: median {np.median(d):.2e}, share over 1e-5 {100 * (d > 1e-5).mean():.1f} %, max {d.max():.2e}")
    if a.dump:
        json.dump({"prompt": toks, "generated": out, "steps": dump}, open(a.dump, "w"))


if __name__ == "__main__":
    sys.exit(main())
