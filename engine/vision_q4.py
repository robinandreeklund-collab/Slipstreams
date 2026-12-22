"""Image encoder for Qwen4-MoE's original, unquantized vision weights.

Only the visual tensors are read from the model's safetensors shards. The
language engine receives the pooled, row-major image embeddings and merged
height/width, and handles the image tokens and multimodal rotary positions.
"""

import json
import math
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open


class _VisionWeights:
    """Keep the shard mappings open and transfer only the tensors being used."""

    def __init__(self, path, device, dtype, stack):
        index_path = path / "model.safetensors.index.json"
        index = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
        self.index = {
            key.removeprefix("model.visual."): shard
            for key, shard in index.items()
            if key.startswith("model.visual.")
        }
        if not self.index:
            raise ValueError(f"Qwen4 visual weights were not found in {index_path}")
        self.path = path
        self.device = device
        self.dtype = dtype
        self.stack = stack
        self.shards = {}

    def get(self, name):
        shard = self.index[name]
        if shard not in self.shards:
            self.shards[shard] = self.stack.enter_context(
                safe_open(str(self.path / shard), framework="pt", device="cpu")
            )
        tensor = self.shards[shard].get_tensor("model.visual." + name)
        return tensor.to(device=self.device, dtype=self.dtype)

    def linear(self, x, name):
        return F.linear(x, self.get(name + ".weight"), self.get(name + ".bias"))

    def norm(self, x, name):
        return F.layer_norm(
            x, (x.shape[-1],), self.get(name + ".weight"), self.get(name + ".bias"), 1e-6
        )


def _resize_shape(height, width, factor, min_pixels, max_pixels):
    # The processor uses pixel-area limits, with sizes rounded to the merged patch stride.
    if min(height, width) < 1:
        raise ValueError("Qwen4 image dimensions must be positive")
    if max(height, width) / min(height, width) > 200:
        raise ValueError("Qwen4 image aspect ratio must be at most 200:1")
    resized_h = round(height / factor) * factor
    resized_w = round(width / factor) * factor
    if resized_h * resized_w > max_pixels:
        scale = math.sqrt(height * width / max_pixels)
        resized_h = max(factor, math.floor(height / scale / factor) * factor)
        resized_w = max(factor, math.floor(width / scale / factor) * factor)
    elif resized_h * resized_w < min_pixels:
        scale = math.sqrt(min_pixels / (height * width))
        resized_h = math.ceil(height * scale / factor) * factor
        resized_w = math.ceil(width * scale / factor) * factor
    return resized_h, resized_w


def _image_patches(image, config, processor):
    patch = config["patch_size"]
    merge = config["spatial_merge_size"]
    temporal = config["temporal_patch_size"]
    size = processor["size"]
    height, width = _resize_shape(
        image.height, image.width, patch * merge, size["shortest_edge"], size["longest_edge"]
    )
    image = image.convert("RGB")
    if image.size != (width, height):
        image = image.resize((width, height), Image.Resampling.BICUBIC)
    pixels = torch.from_numpy(np.array(image, dtype=np.uint8)).permute(2, 0, 1).float()
    pixels = pixels * (1.0 / 255.0)
    mean = torch.tensor(processor["image_mean"]).view(3, 1, 1)
    std = torch.tensor(processor["image_std"]).view(3, 1, 1)
    pixels = (pixels - mean) / std

    grid_h, grid_w = height // patch, width // patch
    # Group the patches in merge blocks. A still image fills all temporal slots
    # of the Conv3d patch kernel by repeating the same pixels.
    patches = pixels.reshape(3, grid_h // merge, merge, patch, grid_w // merge, merge, patch)
    patches = patches.permute(1, 4, 2, 5, 0, 3, 6)
    patches = patches.unsqueeze(5).expand(-1, -1, -1, -1, -1, temporal, -1, -1)
    return patches.reshape(grid_h * grid_w, -1), grid_h, grid_w


def _merge_order(grid_h, grid_w, merge, device):
    indices = torch.arange(grid_h * grid_w, device=device)
    return indices.reshape(grid_h // merge, merge, grid_w // merge, merge).transpose(1, 2).flatten()


def _positions(weights, config, grid_h, grid_w, head_dim, merge):
    # Interpolate the learned square position table with aligned corners, then
    # lay it out in exactly the same order as the patch extractor.
    count = config["num_position_embeddings"]
    hidden = config["hidden_size"]
    side = math.isqrt(count)
    order = _merge_order(grid_h, grid_w, merge, weights.device)
    table = weights.get("pos_embed.weight").float().T.reshape(1, hidden, side, side)
    table = F.interpolate(table, size=(grid_h, grid_w), mode="bilinear", align_corners=True)
    learned = table[0].permute(1, 2, 0).reshape(-1, hidden)[order].to(weights.dtype)

    # Qwen4 vision uses a separate, full-head axial RoPE with theta=10000 by
    # default. The height and width frequencies occupy each half of a head.
    theta = (config.get("rope_parameters") or {}).get("rope_theta", 10000.0)
    spatial_dim = head_dim // 2
    inv_freq = theta ** (-torch.arange(0, spatial_dim, 2, device=weights.device).float() / spatial_dim)
    coords = torch.stack((order // grid_w, order % grid_w), dim=-1).float()
    phase = (coords[..., None] * inv_freq).flatten(1)
    phase = torch.cat((phase, phase), dim=-1).unsqueeze(1)
    return learned, phase.cos(), phase.sin()


def _rotate(x, cos, sin):
    dtype = x.dtype
    x = x.float()
    first, second = x.chunk(2, dim=-1)
    return (x * cos + torch.cat((-second, first), dim=-1) * sin).to(dtype)


def _block(x, weights, name, num_heads, cos, sin):
    seq_len, hidden = x.shape
    qkv = weights.linear(weights.norm(x, name + ".norm1"), name + ".attn.qkv")
    q, k, v = qkv.reshape(seq_len, 3, num_heads, -1).unbind(1)
    q = _rotate(q, cos, sin).transpose(0, 1).unsqueeze(0)
    k = _rotate(k, cos, sin).transpose(0, 1).unsqueeze(0)
    v = v.transpose(0, 1).unsqueeze(0)
    # Single-image attention is bidirectional across all its visual patches.
    attended = F.scaled_dot_product_attention(q, k, v)
    attended = attended[0].transpose(0, 1).reshape(seq_len, hidden)
    x = x + weights.linear(attended, name + ".attn.proj")

    ff = weights.linear(weights.norm(x, name + ".norm2"), name + ".mlp.linear_fc1")
    ff = F.gelu(ff, approximate="tanh")
    return x + weights.linear(ff, name + ".mlp.linear_fc2")


@torch.inference_mode()
def encode(model_dir: Path, image: Image.Image, device: str, *, fp32=False) -> tuple[torch.Tensor, int, int]:
    """Encode a still image and return CPU float32 embeddings and merged dimensions."""
    model_dir = Path(model_dir)
    config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))["vision_config"]
    processor = json.loads((model_dir / "preprocessor_config.json").read_text(encoding="utf-8"))
    if config["model_type"] != "qwen4_moe_vision" or config.get("deepstack_visual_indexes"):
        raise ValueError("Unsupported Qwen4 visual encoder architecture")
    hidden, num_heads = config["hidden_size"], config["num_heads"]
    merge = config["spatial_merge_size"]
    device = torch.device(device)
    # CPU float32 avoids requiring accelerated BF16 instructions. CUDA can use
    # the original BF16 weight dtype on compatible cards.
    dtype = torch.bfloat16 if not fp32 and device.type == "cuda" and torch.cuda.is_bf16_supported() else torch.float32
    patches, grid_h, grid_w = _image_patches(image, config, processor)
    patches = patches.to(device=device, dtype=dtype)

    with ExitStack() as stack:
        weights = _VisionWeights(model_dir, device, dtype, stack)
        # Flattening the full Conv3d kernel is equivalent for non-overlapping
        # patches and lets the projection use a dense matrix multiplication.
        kernel = weights.get("patch_embed.proj.weight").flatten(1)
        x = F.linear(patches, kernel, weights.get("patch_embed.proj.bias"))
        del patches, kernel
        learned, cos, sin = _positions(weights, config, grid_h, grid_w, hidden // num_heads, merge)
        x = x + learned
        del learned
        for layer in range(config["depth"]):
            x = _block(x, weights, f"blocks.{layer}", num_heads, cos, sin)

        x = weights.norm(x, "merger.norm").reshape(-1, hidden * merge * merge)
        x = F.gelu(weights.linear(x, "merger.linear_fc1"))
        x = weights.linear(x, "merger.linear_fc2")
        return x.to(device="cpu", dtype=torch.float32).contiguous(), grid_h // merge, grid_w // merge
