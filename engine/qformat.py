"""Trellis-coded weight tiles of the engine's integer product kernel (k_mmq in engine/v2.cu).

The code itself is FITQ's (t3p5 / t4, FORMAT.md 6 of the FITQ toolkit, Apache-2.0): a tile is 64 steps of 4 weights,
every step reads an L-bit window of the tile's circular bit stream (kS new bits per step) and maps it to four values
with multiplies and masks, plus two uncoded fine bits per weight. What is ours is the container: which weights form a
tile and how its words are laid out, so that a lane of the kernel decodes straight into its tensor-core registers.

A matrix W [N, K] is stored as W~ = W diag(sign) H / sqrt(b), H = Hadamard on blocks of b columns (b = largest power
of two dividing K, at most 4096). The rotation makes the weights of a row close to Gaussian with one scale, so a
single scale per row is enough. The engine rotates the activations the same way: W x = W~ (H diag(sign) x / sqrt(b)).

    weight~[row, col] = (value - centre) * unit * rms[row],   value = c + 4 f
"""
import numpy as np

K0 = np.array([0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423], np.uint32)
K1 = np.array([0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37], np.uint32)
K_SYAV = np.array([0x229C08B7, 0x1721C301, 0x1CBE79B1, 0xEF93FDED], np.uint32)
# name: encoder mode, coarse bits per step (kS), window bits (L), coarse words per tile, centre, unit (in row rms)
# t3: the whole step is trellis coded (value = byte of the code word, no fine bits). t3p5, t4: value = c + 4 f.
CODES = {"t3": (2, 12, 32, 24, 32347 / 256, 0.02089974470436573),
         "t3p5": (3, 6, 24, 12, 21.0, 0.14546477794647217), "t4": (4, 8, 32, 16, 28.5, 0.12019883841276169)}
FINE = {"t3": 0, "t3p5": 2, "t4": 2}                              # uncoded fine bits per weight


def words_per_tile(code):
    return CODES[code][3] + (16 if FINE[code] else 0)


def code_of_size(nbytes, n, k):
    """The code of a matrix from the size of its tile data."""
    return {words_per_tile(c): c for c in CODES}[nbytes * 64 // (n * k)]


def block_of(k):
    b = 1
    while k % (2 * b) == 0 and 2 * b <= 4096:
        b *= 2
    return b


def fwht(a, block):
    """Unnormalized Sylvester-Hadamard transform of consecutive blocks along the last axis, in place. a: [n, k] f32."""
    n, k = a.shape
    h = 1
    while h < block:
        v = a.reshape(n, k // (2 * h), 2, h)
        x = v[:, :, 0, :].copy()
        v[:, :, 0, :] += v[:, :, 1, :]
        v[:, :, 1, :] = x - v[:, :, 1, :]
        h *= 2
    return a


def to_steps(wt):
    """[N, K] -> [tiles, 64, 4] in the order k_mmq reads: tile = (row set, 512 columns, lane (g, t)), step = 4 m + i."""
    n, k = wt.shape
    a = wt.reshape(n // 16, 2, 8, k // 512, 8, 2, 2, 4, 4)             # rs, i & 1, g, kt, q, f, i >> 1, t, v
    return a.transpose(0, 3, 2, 7, 4, 5, 6, 1, 8).reshape(-1, 64, 4)


def from_steps(s, n, k):
    return s.reshape(n // 16, k // 512, 8, 4, 8, 2, 2, 2, 4).transpose(0, 7, 2, 1, 4, 5, 6, 3, 8).reshape(n, k)


def coarse_values(code, ch):
    """Coarse value c of every weight, [tiles, 64, 4] uint8, from the kS-bit chunks [tiles, 64]."""
    mode, ks, L = CODES[code][:3]
    win = np.zeros(ch.shape, np.uint64)
    for j in range((L + ks - 1) // ks):
        win |= np.roll(ch, j, axis=1).astype(np.uint64) << np.uint64(ks * j)
    x = (win & np.uint64((1 << L) - 1)).astype(np.uint32)
    ph = np.arange(64) & 3
    if mode <= 2:
        r1 = x * K_SYAV[ph][None, :]
        return np.ascontiguousarray((r1 & np.uint32(0x87878787)) * np.uint32(0x11) + r1).view(np.uint8).reshape(len(ch), 64, 4)
    a = x * K0[ph][None, :]
    c = (a & np.uint32(0x0F0F0F0F)) + ((a >> np.uint32(4)) & np.uint32(0x0F0F0F0F))
    if mode >= 4:
        c = c + ((x * K1[ph][None, :]) & np.uint32(0x0F0F0F0F))
    return np.ascontiguousarray(c).view(np.uint8).reshape(len(ch), 64, 4)


def pack_words(code, ch, f):
    """Chunks [tiles, 64] and fine bits [tiles, 64, 4] -> the tile's words [tiles, W] uint32.

    Coarse: chunk st at bit (63 - st) * kS, so the window of step st starts there. Fine: word m holds steps 4m .. 4m+3,
    the two bits of byte v of step i at bit 8 v + 2 i."""
    ks = CODES[code][1]
    n = len(ch)
    rev = np.ascontiguousarray(ch[:, ::-1])
    if ks == 8:
        coarse = rev.astype(np.uint8).view(np.uint32)
    else:
        bits = ((rev[:, :, None] >> np.arange(ks, dtype=np.uint16)) & 1).astype(np.uint8).reshape(n, 64 * ks)
        coarse = np.packbits(bits, axis=1, bitorder="little").view(np.uint32)
    if not FINE[code]:
        return np.ascontiguousarray(coarse)
    sh = (8 * np.arange(4, dtype=np.uint32)[None, :] + 2 * np.arange(4, dtype=np.uint32)[:, None])      # [i, v]
    fine = (f.reshape(n, 16, 4, 4).astype(np.uint32) << sh[None, None]).sum(axis=(2, 3), dtype=np.uint32)
    return np.concatenate([coarse, fine], axis=1)


def unpack_words(code, w):
    """Inverse of pack_words: words [tiles, W] -> values c + 4 f, [tiles, 64, 4] float32."""
    ks, _, cw = CODES[code][1:4]
    n = len(w)
    cb = np.ascontiguousarray(w[:, :cw]).view(np.uint8)
    if ks == 8:
        rev = cb.astype(np.uint16)
    else:
        bits = np.unpackbits(cb, axis=1, bitorder="little").reshape(n, 64, ks)
        rev = (bits.astype(np.uint16) << np.arange(ks, dtype=np.uint16)).sum(axis=2, dtype=np.uint16)
    ch = np.ascontiguousarray(rev[:, ::-1])
    if not FINE[code]:
        return coarse_values(code, ch).astype(np.float32)
    sh = (8 * np.arange(4, dtype=np.uint32)[None, :] + 2 * np.arange(4, dtype=np.uint32)[:, None])
    f = ((w[:, cw:, None, None] >> sh[None, None]) & np.uint32(3)).reshape(n, 64, 4)
    return coarse_values(code, ch).astype(np.float32) + 4.0 * f.astype(np.float32)


def tile_bytes(words):
    """[tiles = groups of 32 lanes, W] -> file order [group][W / 4][32 lanes][4 words]: a warp reads 512 bytes per load."""
    n, w = words.shape
    return np.ascontiguousarray(words.reshape(n // 32, 32, w // 4, 4).transpose(0, 2, 1, 3))


def tile_words(raw, code):
    w = words_per_tile(code)
    a = np.frombuffer(raw, np.uint32).reshape(-1, w // 4, 32, 4)
    return np.ascontiguousarray(a.transpose(0, 2, 1, 3)).reshape(-1, w)


class QFile:
    """Reader of q-<code>.bin / .txt: decoded matrices in the original basis, for the reference implementation."""

    def __init__(self, packed_dir, tag):
        import os
        code = tag
        self.f = open(os.path.join(packed_dir, f"q-{code}.bin"), "rb")
        self.t = {}
        for line in open(os.path.join(packed_dir, f"q-{code}.txt")):
            name, off, size = line.split()
            self.t[name] = (int(off), int(size))

    def raw(self, name):
        off, size = self.t[name]
        self.f.seek(off)
        return self.f.read(size)

    def matrix(self, name):
        """The engine's matrix `name` ([N, K], engine row order), decoded and rotated back."""
        r = np.frombuffer(self.raw(name + ".R"), np.float32)             # row scale, unit and 1 / sqrt(block) folded in
        sg = np.frombuffer(self.raw(name + ".G"), np.float32)
        n, k = len(r), len(sg)
        code = code_of_size(self.t[name + ".Q"][1], n, k)
        q = from_steps(unpack_words(code, tile_words(self.raw(name + ".Q"), code)), n, k)
        wt = np.ascontiguousarray((q - np.float32(CODES[code][4])) * r[:, None])
        return fwht(wt, block_of(k)) * sg[None, :]                       # W = W~ H diag(sign) / sqrt(b)
