"""Live compressed state computed on host from the device's current outputs.

This is an explicit host boundary, not an oracle: no reference activations or
selected positions are read. State belongs to one model and resets per sequence.
"""

import json
import math
from types import SimpleNamespace

import torch

from .indexer import HostCompressor, HostIndexer


class AppendCache:
    """Geometrically grown CPU rows; reset keeps allocation but hides old data."""

    def __init__(self, width):
        self.width = width
        self.storage = None
        self.length = 0

    def append(self, rows):
        if rows.ndim != 3 or rows.shape[0] != 1 or rows.shape[-1] != self.width:
            raise ValueError("Compressed cache requires one batch and matching row width")
        needed = self.length + rows.shape[1]
        if self.storage is None or needed > self.storage.shape[1]:
            capacity = max(32, 1 << (needed - 1).bit_length())
            storage = torch.empty(1, capacity, self.width, dtype=rows.dtype, device=rows.device)
            if self.length:
                storage[:, : self.length] = self.storage[:, : self.length]
            self.storage = storage
        self.storage[:, self.length : needed] = rows
        self.length = needed
        return self.view()

    def view(self):
        return self.storage[:, : self.length] if self.storage is not None else None

    def reset(self):
        self.length = 0


def compressed_frequencies(args, length):
    """Adjacent-pair compressed-context YaRN frequencies, matching the checkpoint."""
    dim = args.rope_head_dim
    base = args.compress_rope_theta
    frequencies = 1 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if args.original_seq_len > 0:

        def corrected(rotations):
            return dim * math.log(args.original_seq_len / (rotations * 2 * math.pi)) / (2 * math.log(base))

        low = max(math.floor(corrected(args.beta_fast)), 0)
        high = min(math.ceil(corrected(args.beta_slow)), dim - 1)
        ramp = ((torch.arange(dim // 2, dtype=torch.float32) - low) / max(high - low, 1e-3)).clamp(0, 1)
        smooth = 1 - ramp
        frequencies = frequencies / args.rope_factor * (1 - smooth) + frequencies * smooth
    angles = torch.outer(torch.arange(length, dtype=torch.float32), frequencies)
    return torch.polar(torch.ones_like(angles), angles)


class CompressedState:
    """Shared recurrent KV/index state for a model's compressed attention layers.

    update consumes actual normalized attention input and actual device q_norm
    output on index-source layers only. Other layers reuse the explicit source's
    selected rows. Calls must be ordered by model layer and contiguous position.
    This implementation is eager-only until the host boundary is moved outside
    per-layer traces. It never silently falls back to reference data.
    """

    def __init__(self, weights, args=None, *, index_activation_quantization=True):
        self.weights = weights
        self.args = args or SimpleNamespace(**json.loads((weights.directory / "inference/config.json").read_text()))
        self.index_activation_quantization = index_activation_quantization
        self.kv_sources = tuple(self.args.kv_source_layers)
        self.index_sources = tuple(self.args.index_source_layers)
        self.compressors = {}
        self.indexers = {}
        self.kv = {layer: AppendCache(self.args.head_dim) for layer in self.kv_sources}
        self.frequencies = None
        self.reset()

    def reset(self):
        for compressor in self.compressors.values():
            compressor.kv_state = compressor.score_state = None
            compressor.next_position = 0
        for indexer in self.indexers.values():
            indexer.keys = None
            indexer.key_store.reset()
        for cache in self.kv.values():
            cache.reset()
        self.next_positions = {}
        self.source_positions = {}
        self.index_positions = {}
        self.selections = {}
        self.candidates = None
        self.candidate_position = None
        self.last_ids = {}

    def needs_inputs(self, layer):
        return layer in self.index_sources

    def index_source(self, layer):
        """The index source whose selection a compressed layer reads."""
        return max(source for source in self.index_sources if source <= layer)

    def _ensure_frequencies(self, position):
        if self.frequencies is None or position >= self.frequencies.shape[0]:
            length = max(8192, 1 << position.bit_length())
            self.frequencies = compressed_frequencies(self.args, length)
            for indexer in self.indexers.values():
                indexer.freqs_cis = self.frequencies

    def _indexer(self, layer):
        if layer not in self.indexers:
            indexer = HostIndexer(
                self.weights,
                layer,
                self.args,
                self.frequencies,
                activation_quantization=self.index_activation_quantization,
            )
            indexer.key_store = AppendCache(self.args.index_head_dim)
            self.indexers[layer] = indexer
        return self.indexers[layer]

    def update(self, layer, position, x=None, qr=None, *, follower=False, materialize=True):
        """Return fixed selected KV rows/mask from current live stream state.

        A follower reads the device selection its index source already wrote, so
        it advances the same bookkeeping and builds no rows. ``materialize=False``
        advances the state and returns the index ids only, for a caller that
        builds one shared slab over several rows.
        """
        from models.demos.blackhole.deepseek_v41.reference.kernel import fp4_act_quant

        if not 0 <= layer < self.args.n_layers or self.args.compress_ratios[layer] <= 0:
            raise ValueError("Live compressed state requires a compressed backbone layer")
        if position != self.next_positions.get(layer, 0):
            raise ValueError(f"Noncontiguous compressed state: layer={layer}, position={position}")
        self._ensure_frequencies(position)
        ratio = self.args.compress_ratios[layer]
        kv_source = max(source for source in self.kv_sources if source <= layer)
        index_source = max(source for source in self.index_sources if source <= layer)
        latent = None
        if self.needs_inputs(layer):
            if x is None or qr is None or tuple(x.shape) != (1, 1, self.args.dim):
                raise ValueError("Index source requires actual one-row device input and query latent")
            if tuple(qr.shape) != (1, 1, self.args.q_lora_rank):
                raise ValueError("Query latent shape does not match checkpoint")
        if layer in self.kv_sources:
            if layer not in self.compressors:
                self.compressors[layer] = HostCompressor.from_weights(self.weights, layer, ratio, self.args.norm_eps)
            latent = self.compressors[layer](x, position)
            self.source_positions[layer] = position
        elif self.source_positions.get(kv_source) != position:
            raise RuntimeError(f"Compressed source layer={kv_source} has not run at position={position}")
        if layer in self.index_sources:
            owner = self._indexer(kv_source)
            indexer = self._indexer(layer)
            if indexer.uses_candidates and self.candidate_position != position:
                raise RuntimeError("Candidate source has not run for the current token")
            ids, candidate = indexer(
                x, qr, latent, position, shared_keys=owner.keys, candidates=self.candidates, offset=0
            )
            self.selections[layer] = ids
            self.index_positions[layer] = position
            if indexer.is_candidate_source:
                self.candidates = candidate
                self.candidate_position = position
        elif self.index_positions.get(index_source) != position:
            raise RuntimeError(f"Index source layer={index_source} has not run at position={position}")
        if latent is not None:
            # Index keys consumed the unrotated latent before this in-place write.
            rd = self.args.rope_head_dim
            tail = latent[..., -rd:]
            complex_tail = torch.view_as_complex(tail.float().unflatten(-1, (-1, 2)).contiguous())
            phase = self.frequencies[position + 1 - ratio].reshape(1, 1, -1)
            tail.copy_(torch.view_as_real(complex_tail * phase).flatten(-2))
            fp4_act_quant(latent, 16, True, scale_dtype=torch.float8_e4m3fn)
            self.kv[kv_source].append(latent)
        if not materialize:
            self.next_positions[layer] = position + 1
            return self.selections[index_source]
        cache = self.kv[kv_source].view()
        ids = self.selections[index_source]
        self.last_ids[layer] = ids.clone()
        if follower:
            self.next_positions[layer] = position + 1
            return None
        valid = ids[0, 0] >= 0
        chosen = ids[0, 0, valid].long()
        rows = torch.zeros(1, 1, self.args.index_topk, self.args.head_dim, dtype=torch.bfloat16)
        mask = torch.full((1, 1, 1, self.args.index_topk), -torch.inf, dtype=torch.bfloat16)
        if chosen.numel():
            if cache is None or chosen.max() >= self.kv[kv_source].length:
                raise RuntimeError("Selected compressed position exceeds the live cache")
            rows[0, 0, : chosen.numel()] = cache[0, chosen]
            mask[..., : chosen.numel()] = 0
        self.next_positions[layer] = position + 1
        return rows, mask
