"""Single-rank checkpoint loader; expert and hash-table storage stays memory mapped."""

from __future__ import annotations

import importlib
import json
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open

HERE = Path(__file__).resolve().parent


def upstream_model():
    # Upstream uses absolute sibling imports, including the deliberately shadowed kernel.
    for directory in (HERE / "deepseek", HERE):
        path = str(directory)
        if path not in sys.path:
            sys.path.insert(0, path)
    return importlib.import_module("model")


def runtime_name(name):
    name = name.removeprefix("model.").replace("self_attn", "attn")
    if not name.startswith("vision."):
        name = name.replace("mlp", "ffn")
    return name.replace("weight_scale_inv", "scale").replace("e_score_correction_bias", "bias")


class MappedCheckpoint:
    """Retain safe_open handles for the lifetime of their zero-copy tensor views."""

    def __init__(self, directory):
        self.directory = Path(directory)
        index = json.loads((self.directory / "model.safetensors.index.json").read_text())
        self.names = {runtime_name(k): (k, v) for k, v in index["weight_map"].items()}
        self.handles = {}

    def tensor(self, name):
        source, shard = self.names[name]
        if shard not in self.handles:
            self.handles[shard] = safe_open(str(self.directory / shard), framework="pt", device="cpu")
        return self.handles[shard].get_tensor(source)


def dequantize_weight(weight, scale):
    """The exact stored FP4 nibble ordering and FP8 block layout used by convert.py."""
    if weight.dtype in (torch.int8, torch.float4_e2m1fn_x2):
        raw = weight.view(torch.uint8)
        table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
        values = torch.stack((table[(raw & 15).long()], table[(raw >> 4).long()]), -1).flatten(-2)
        return values * scale.float().repeat_interleave(32, -1)
    rows = weight.shape[0] // scale.shape[0]
    cols = weight.shape[1] // scale.shape[1]
    return weight.float() * scale.float().repeat_interleave(rows, 0).repeat_interleave(cols, 1)


def _materialize_buffers(model, args, tokenizer, upstream):
    # Cached RoPE tensors created under the meta context must never escape it.
    upstream.precompute_freqs_cis.cache_clear()
    for module in model.modules():
        for name, tensor in list(module._buffers.items()):
            if tensor is None:
                continue
            if name == "freqs_cis":
                compressed = bool(module.compress_ratio)
                module._buffers[name] = upstream.precompute_freqs_cis(
                    module.rope_head_dim,
                    args.max_seq_len,
                    args.original_seq_len if compressed else 0,
                    args.compress_rope_theta if compressed else args.rope_theta,
                    args.rope_factor,
                    args.beta_fast,
                    args.beta_slow,
                )
            else:
                module._buffers[name] = torch.full(
                    tensor.shape,
                    -torch.inf if name == "score_state" else 0,
                    dtype=tensor.dtype,
                    device="cpu",
                )
    if model.engram_layout is not None:
        model.engram_hash = upstream.NgramHashState(args, model.engram_layout, tokenizer)


def load_reference(checkpoint, max_seq_len=8192, config_path=None, max_batch_size=1):
    """Build on meta, assign mmap views, and allocate only runtime buffers and required casts.

    All backbone, draft, and vision parameters are checked against the checkpoint. The
    two conversions performed by upstream are preserved: FP4 int8 storage is viewed
    as packed FP4, and wo_a is dequantized to bf16. Declared fp32 weights (head,
    compressor, hyperconnections) follow load_model's dtype conversion semantics.
    Successful loading retains the bf16 default dtype required by upstream's
    one-model-per-process runtime and quantized GEMM output contract. A failed
    load restores the caller's previous default dtype.
    """
    from transformers import AutoTokenizer

    started = time.monotonic()
    checkpoint = Path(checkpoint)
    upstream = upstream_model()
    config = json.loads(Path(config_path or checkpoint / "inference/config.json").read_text())
    config.update(max_seq_len=max_seq_len, max_batch_size=max_batch_size, temperature=0)
    args = upstream.ModelArgs(**config)
    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint), local_files_only=True)
    previous_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("meta"):
            model = upstream.Transformer(args, tokenizer)
        mapped = MappedCheckpoint(checkpoint)
        converted_bytes = 0
        for name, parameter in list(model.named_parameters(remove_duplicate=False)):
            if name.startswith("mtp.") and name.split(".", 2)[-1] in ("embed.weight", "head.weight"):
                continue
            value = mapped.tensor(name)
            if name.endswith("wo_a.weight"):
                value = dequantize_weight(value, mapped.tensor(name.replace("weight", "scale"))).bfloat16()
                converted_bytes += value.numel() * value.element_size()
            elif parameter.dtype == torch.float4_e2m1fn_x2:
                value = value.view(torch.float4_e2m1fn_x2)
            elif value.dtype != parameter.dtype:
                value = value.to(parameter.dtype)
                converted_bytes += value.numel() * value.element_size()
            if value.shape != parameter.shape:
                raise ValueError(f"Shape mismatch for {name}: {value.shape} != {parameter.shape}")
            owner_name, _, key = name.rpartition(".")
            owner = model.get_submodule(owner_name) if owner_name else model
            owner._parameters[key] = torch.nn.Parameter(value, requires_grad=False)
        # Assignments replace Parameter objects, so restore both scale and tied aliases.
        for module in model.modules():
            if isinstance(module, upstream.Linear) and module.scale is not None:
                module.weight.scale = module.scale
        for draft in model.mtp:
            draft.embed, draft.head = model.embed, model.head
        _materialize_buffers(model, args, tokenizer, upstream)
    except BaseException:
        torch.set_default_dtype(previous_dtype)
        raise
    model.eval()
    model._mapped_checkpoint = mapped
    model.reference_args = args
    metadata = dict(
        load_seconds=time.monotonic() - started,
        converted_bytes=converted_bytes,
        mapped_shards=len(mapped.handles),
        max_seq_len=max_seq_len,
    )
    return model, tokenizer, metadata
