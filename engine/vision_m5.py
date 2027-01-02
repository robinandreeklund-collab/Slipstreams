"""Mistral 5 Nano's Pixtral image tower and language projector.

The original checkpoint is needed because the packed text engine omits the
vision tensors. This implementation follows the Pixtral path in the Mistral
vLLM reference, including its MistralLarge5-specific GELU configuration.
Weights are read from the safetensors shards one at a time, keeping GPU and
CPU allocations independent of the total model size.
"""

import json
import math
import struct
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image


class _VisionWeights:
    """Selective BF16 reads from a sharded Mistral safetensors checkpoint."""

    def __init__(self, model_dir: Path, device: torch.device, dtype=torch.bfloat16):
        self.model_dir = model_dir
        self.device = device
        self.dtype = dtype
        index = model_dir / "consolidated.safetensors.index.json"
        self.locations = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
        self.headers = {}

    def __call__(self, name: str) -> torch.Tensor:
        shard = self.locations[name]
        with (self.model_dir / shard).open("rb") as f:
            if shard not in self.headers:
                header_size = struct.unpack("<Q", f.read(8))[0]
                header = json.loads(f.read(header_size))
                self.headers[shard] = (8 + header_size, header)
            base, header = self.headers[shard]
            entry = header[name]
            start, end = entry["data_offsets"]
            shape = entry["shape"]
            if entry["dtype"] != "BF16" or end - start != 2 * math.prod(shape):
                raise ValueError(f"Unexpected Mistral vision tensor format: {name}")
            f.seek(base + start)
            data = bytearray(end - start)
            if f.readinto(data) != len(data):
                raise IOError(f"Incomplete Mistral vision tensor: {name}")
        weight = torch.frombuffer(data, dtype=torch.bfloat16).reshape(shape)
        return weight.to(self.device, dtype=self.dtype)


def _preprocess(image: Image.Image, config: dict) -> tuple[torch.Tensor, int, int]:
    """Apply mistral_common's image resizing and CLIP normalization."""
    width, height = image.size
    if width <= 0 or height <= 0:
        raise ValueError("An image must have positive dimensions")
    max_size = config["max_image_size"]
    merged_patch = config["patch_size"] * config["spatial_merge_size"]
    ratio = max(width / max_size, height / max_size)
    if ratio > 1:
        width = max(round(width / ratio), 1)
        height = max(round(height / ratio), 1)
    grid_w = (width + merged_patch - 1) // merged_patch
    grid_h = (height + merged_patch - 1) // merged_patch

    if image.mode != "RGB":
        rgba = image.convert("RGBA")
        background = Image.new("RGBA", rgba.size, "white")
        background.paste(rgba, (0, 0), rgba)
        image = background.convert("RGB")
    pixels = cv2.resize(
        np.asarray(image, dtype=np.float32),
        (grid_w * merged_patch, grid_h * merged_patch),
        interpolation=cv2.INTER_AREA,
    )
    pixels /= np.float32(255.0)
    pixels -= np.array((0.48145466, 0.4578275, 0.40821073), dtype=np.float32)
    pixels /= np.array((0.26862954, 0.26130258, 0.27577711), dtype=np.float32)
    chw = torch.from_numpy(pixels).permute(2, 0, 1).contiguous()
    return chw, grid_h, grid_w


def _rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    f32 = x.float()
    normalized = f32 * torch.rsqrt(f32.square().mean(dim=-1, keepdim=True) + eps)
    return normalized.to(weight.dtype) * weight


def _rotary_frequencies(
    height: int, width: int, head_dim: int, theta: float, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    # Pixtral partitions complex channels by axis, with alternate frequency
    # scales assigned to the height and width respectively.
    inverse = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    row = torch.outer(torch.arange(height, device=device).float(), inverse[::2])
    col = torch.outer(torch.arange(width, device=device).float(), inverse[1::2])
    phase = torch.cat(
        (row[:, None, :].expand(-1, width, -1), col[None, :, :].expand(height, -1, -1)),
        dim=-1,
    ).reshape(height * width, 1, head_dim // 2)
    return phase.cos(), phase.sin()


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    pairs = x.float().reshape(*x.shape[:-1], -1, 2)
    real, imag = pairs.unbind(dim=-1)
    rotated = torch.stack((real * cos - imag * sin, real * sin + imag * cos), dim=-1)
    return rotated.flatten(-2).to(x.dtype)


def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    # Full bidirectional attention, chunked only along queries so the complete
    # key/value sequence is visible. This bounds temporary memory even when a
    # memory-efficient SDPA backend is unavailable.
    q, k, v = (t.transpose(0, 1).unsqueeze(0) for t in (q, k, v))
    chunks = [F.scaled_dot_product_attention(part, k, v) for part in q.split(512, dim=-2)]
    return torch.cat(chunks, dim=-2)[0].transpose(0, 1).flatten(1)


@torch.inference_mode()
def encode(
    model_dir: Path, image: Image.Image, device: str, *, fp32=False
) -> tuple[torch.Tensor, int, int]:
    """Encode a single image into CPU float32 text embeddings and merged grid.

    Output rows are in row-major order. Mistral's prompt contains one ID 10
    per output embedding, with grid rows separated by ID 12 and terminated by
    ID 13. Only the ID 10 token embeddings are replaced by the returned rows.
    """
    model_dir = Path(model_dir)
    params = json.loads((model_dir / "params.json").read_text(encoding="utf-8"))
    config = params["vision_encoder"]
    if config["mm_projector_id"] != "patch_merge" or config["adapter_bias"]:
        raise ValueError("Unsupported Mistral vision projector configuration")
    target = torch.device(device)
    dtype = torch.float32 if fp32 else torch.bfloat16
    weights = _VisionWeights(model_dir, target, dtype)
    pixels, grid_h, grid_w = _preprocess(image, config)
    pixels = pixels.unsqueeze(0).to(device=target, dtype=dtype)

    size = config["hidden_size"]
    heads = config["num_attention_heads"]
    head_dim = size // heads
    patch_size = config["patch_size"]
    merge = config["spatial_merge_size"]
    height, width = grid_h * merge, grid_w * merge

    # Patch convolution, expressed as the reference's nonoverlapping linear
    # patch projection. Patch order is top-to-bottom, left-to-right.
    patches = F.unfold(pixels, patch_size, stride=patch_size)[0].transpose(0, 1)
    patch_weight = weights("vision_encoder.patch_conv.weight").flatten(1)
    x = F.linear(patches.contiguous(), patch_weight)
    del patches, patch_weight, pixels
    x = _rms_norm(x, weights("vision_encoder.ln_pre.weight"))
    cos, sin = _rotary_frequencies(height, width, head_dim, config["rope_theta"], target)

    for layer in range(config["num_hidden_layers"]):
        prefix = f"vision_encoder.transformer.layers.{layer}."
        norm = _rms_norm(x, weights(prefix + "attention_norm.weight"))
        q = F.linear(norm, weights(prefix + "attention.wq.weight")).reshape(-1, heads, head_dim)
        k = F.linear(norm, weights(prefix + "attention.wk.weight")).reshape(-1, heads, head_dim)
        v = F.linear(norm, weights(prefix + "attention.wv.weight")).reshape(-1, heads, head_dim)
        attn = _attention(_rotate(q, cos, sin), _rotate(k, cos, sin), v)
        del q, k, v
        x = x + F.linear(attn, weights(prefix + "attention.wo.weight"))
        del attn

        norm = _rms_norm(x, weights(prefix + "ffn_norm.weight"))
        gate = F.linear(norm, weights(prefix + "feed_forward.w1.weight"))
        up = F.linear(norm, weights(prefix + "feed_forward.w3.weight"))
        hidden = (F.silu(gate.float()) * up.float()).to(x.dtype)
        del gate, up, norm
        x = x + F.linear(hidden, weights(prefix + "feed_forward.w2.weight"))
        del hidden

    if config["add_pre_mm_projector_layer_norm"]:
        x = _rms_norm(x, weights("pre_mm_projector_norm.weight"), params["norm_eps"])
    # The learned merger consumes channel-major 2x2 sub-grids (F.unfold's
    # flattening convention), unlike concatenating four token vectors.
    x = x.reshape(height, width, size).permute(2, 0, 1).unsqueeze(0)
    x = F.unfold(x, merge, stride=merge)[0].transpose(0, 1).contiguous()
    x = F.linear(x, weights("patch_merger.merging_layer.weight"))
    x = F.linear(x, weights("vision_language_adapter.w_in.weight"))
    approximate = "tanh" if config["projector_gelu_tanh_approximate"] else "none"
    x = F.gelu(x, approximate=approximate)
    x = F.linear(x, weights("vision_language_adapter.w_out.weight"))
    if x.shape != (grid_h * grid_w, params["dim"]):
        raise ValueError(f"Unexpected projected image shape: {tuple(x.shape)}")
    return x.to(device="cpu", dtype=torch.float32).contiguous(), grid_h, grid_w
