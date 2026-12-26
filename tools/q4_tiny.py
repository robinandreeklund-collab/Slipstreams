"""A tiny random Qwen4 checkpoint in the layout of the real one, for checking tools/q4_ref.py against the reference.

The real model selects every earlier token until a prompt is longer than 2,048 tokens, so short prompts on it never
exercise the block selection of the sparse attention. Here the budget is 8 tokens in blocks of 4, the n-gram tables
are a thousand rows, and every weight (norm scales and the n-gram convolution included, which start at zero in a
fresh model) is random, so every term of the forward pass matters after a handful of tokens.

    python tools/q4_tiny.py <real model dir> <out dir> [--seed 1] [--engine | --wide]

Needs a transformers version that has qwen4_moe. Then run q4_ref.py and q4_truth.py on <out dir>.
"""
import argparse
import json
import os
import sys

import torch
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("real")
    ap.add_argument("out")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--engine", action="store_true", help="sizes the engine can run (hidden 512)")
    ap.add_argument("--wide", action="store_true", help="the real model's widths, 4 layers, 16 experts")
    a = ap.parse_args()
    from transformers.models.qwen4_moe import configuration_qwen4_moe as C
    from transformers.models.qwen4_moe import modeling_qwen4_moe as M

    cfg = json.load(open(os.path.join(a.real, "config.json")))
    t = cfg["text_config"]
    t.update(hidden_size=64, num_hidden_layers=8, layer_types=(["linear_attention"] * 3 + ["full_attention"]) * 2,
             num_attention_heads=4, num_key_value_heads=2, head_dim=32,
             linear_num_key_heads=2, linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16,
             hc_lowrank=16, num_experts=8, num_experts_per_tok=2, moe_intermediate_size=32, shared_expert_intermediate_size=32,
             vocab_size=300, eos_token_id=299, bos_token_id=299,
             indexer_n_heads=2, indexer_head_dim=16, indexer_budget=8, indexer_compress_ratio=4,
             ngram_vocab_size_base=1000, ple_embed_dim=64, split_ngram_parts=4, make_ngram_vocab_size_divisible_by=8,
             dtype="float32")
    if a.engine:
        # Sizes the engine's kernels accept (rows in sets of 16, columns in tiles of 512) with the proportions of the
        # real model: value heads twice the width, attention heads twice the width, 16 n-gram rows per token.
        t.update(hidden_size=512, num_attention_heads=4, num_key_value_heads=2, head_dim=256,
                 linear_num_key_heads=8, linear_num_value_heads=16, linear_key_head_dim=64, linear_value_head_dim=64,
                 hc_lowrank=64, num_experts=16, num_experts_per_tok=4, moe_intermediate_size=512, shared_expert_intermediate_size=512,
                 vocab_size=1024, eos_token_id=1023, bos_token_id=1023, indexer_n_heads=4, indexer_head_dim=128, ple_embed_dim=512)
    if a.wide:
        # The widths of the real model (so the engine runs the kernels it will run there) with 4 layers, 16 experts
        # and a small vocabulary; the attention budget stays at 8 tokens so that the block selection is exercised.
        real = json.load(open(os.path.join(a.real, "config.json")))["text_config"]
        keep = dict(num_hidden_layers=4, layer_types=["linear_attention"] * 3 + ["full_attention"], num_experts=16, vocab_size=4096,
                    eos_token_id=4095, bos_token_id=4095, indexer_budget=8, ngram_vocab_size_base=1000, split_ngram_parts=4,
                    make_ngram_vocab_size_divisible_by=8, dtype="float32")
        t.clear(); t.update(real); t.update(keep)
    cfg["vision_config"].update(depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64)
    os.makedirs(a.out, exist_ok=True)
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)

    torch.manual_seed(a.seed)
    model = M.Qwen4MoeTextModel(C.Qwen4MoeTextConfig(**t)).eval()
    sd = {}
    for name, p in model.state_dict().items():
        if p.is_floating_point():
            # Norm scales are stored as an offset from one; everything else gets a spread that keeps activations alive.
            p = torch.randn_like(p) * (0.3 if p.ndim == 1 else 1.5 / p.shape[-1] ** 0.5)
            if name.endswith("A_log"):
                p = torch.empty_like(p).uniform_(0.01, 4).log()
        if name.endswith("ngram_embedding.weight"):
            parts = p.chunk(t["split_ngram_parts"], dim=0)
            for i, s in enumerate(parts):
                sd[f"model.language_model.{name[:-len('.weight')]}.shard_{i}.weight"] = s.contiguous()
            continue
        sd["model.language_model." + name] = p.contiguous()
    sd["lm_head.weight"] = torch.randn(t["vocab_size"], t["hidden_size"]) * 0.3
    save_file(sd, os.path.join(a.out, "model-00001-of-00001.safetensors"))
    json.dump({"metadata": {}, "weight_map": {k: "model-00001-of-00001.safetensors" for k in sd}}, open(os.path.join(a.out, "model.safetensors.index.json"), "w"))
    print(len(sd), "tensors,", sum(v.numel() for v in sd.values()), "values ->", a.out)


if __name__ == "__main__":
    sys.exit(main())
