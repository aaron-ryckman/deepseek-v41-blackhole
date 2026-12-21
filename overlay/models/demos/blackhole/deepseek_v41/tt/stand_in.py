# SPDX-License-Identifier: Apache-2.0
"""Host approximations of a missing expert and the source weights for on-card slices.

The slice packer uses this loader to retain just the selected hidden channels from each expert.

- ``drop``: the expert is left out.
- ``slice``: the expert's own weights, keeping its strongest hidden channels.
- ``linear``: a fitted low-rank linear map from the layer's input to the expert's output.

Weight preparation uses the bundled channel tables by default. The optional
``--recalibrate`` mode selects channels with the functions in ``tools/make_stand_ins.py``.
The served configuration only needs the channel tables. A separate fit is
required to use the optional linear approximation.
"""

from collections import OrderedDict
from pathlib import Path

import numpy as np
import torch

LIMIT = 10.0
FP4 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=np.float32)
BYTE_PAIRS = np.stack((FP4[np.arange(256) & 15], FP4[np.arange(256) >> 4]), -1)  # [byte, (low, high)]
SCALE = torch.arange(256, dtype=torch.uint8).view(torch.float8_e8m0fnu).float().numpy()  # E8M0 byte -> value
# One slice is about 18 MB, so this bounds the cache near 54 GB.
MAX_CACHED = 3000


def silu(values):
    return values / (1.0 + np.exp(np.clip(-values, -60.0, 60.0)))


class StandIns:
    def __init__(self, kind, root, checkpoint, *, rank=256, cached=MAX_CACHED):
        if kind not in ("drop", "slice", "linear"):
            raise ValueError(f"Unknown stand-in {kind!r}")
        self.kind, self.root, self.rank, self.cached = kind, Path(root), rank, min(cached, MAX_CACHED)
        self.entries, self.tables = OrderedDict(), {}
        self.checkpoint = None
        if kind == "slice":
            from ..reference.loader import MappedCheckpoint

            self.checkpoint = MappedCheckpoint(checkpoint)

    def table(self, name, layer):
        key = (name, layer)
        if key not in self.tables:
            self.tables[key] = np.load(self.root / f"{name}-L{layer:02d}.npy", mmap_mode="r")
        return self.tables[key]

    def load_slice(self, layer, expert):
        """The kept channels of the expert, dequantized without expanding the rest of each matrix."""
        channels = np.asarray(self.table("channels", layer)[expert][: self.rank]).astype(np.int64)
        prefix = f"layers.{layer}.ffn.experts.{expert}."

        def raw(name, kind):
            return self.checkpoint.tensor(prefix + name + "." + kind).view(torch.uint8).numpy()

        def rows(name):
            # Packed FP4, two values per byte (low nibble first); one scale per 32 values along the last dimension.
            pairs = np.take(BYTE_PAIRS, raw(name, "weight")[channels], axis=0).reshape(len(channels), -1)
            scale = np.take(SCALE, raw(name, "scale")[channels], axis=0)
            pairs.reshape(len(channels), -1, 32)[...] *= scale[:, :, None]
            return pairs

        # w2 keeps columns: pick each channel's byte, then its nibble and its 32-wide scale block.
        nibble = (np.take(raw("w2", "weight"), channels >> 1, axis=1) >> ((channels & 1) * 4).astype(np.uint8)) & 15
        w2 = FP4.take(nibble, mode="wrap")
        w2 *= np.take(np.take(SCALE, raw("w2", "scale"), mode="clip"), channels >> 5, axis=1)
        return rows("w1"), w2, rows("w3")

    def load_linear(self, layer, expert):
        return (
            np.asarray(self.table("in-mean", layer)[expert], dtype=np.float32),
            np.asarray(self.table("out-mean", layer)[expert], dtype=np.float32),
            np.asarray(self.table("linear-in", layer)[expert][:, : self.rank], dtype=np.float32),
            np.asarray(self.table("linear-out", layer)[expert][:, : self.rank], dtype=np.float32),
        )

    def entry(self, layer, expert):
        key = (layer, expert)
        found = self.entries.get(key)
        if found is None:
            found = self.load_slice(layer, expert) if self.kind == "slice" else self.load_linear(layer, expert)
            self.entries[key] = found
            if len(self.entries) > self.cached:
                self.entries.popitem(last=False)
        return found

    def add(self, layer, expert, weight, x, out):
        """out += weight * stand-in(x)"""
        if self.kind == "drop":
            return
        if self.kind == "slice":
            w1, w2, w3 = self.entry(layer, expert)
            hidden = silu(np.minimum(w1 @ x, LIMIT)) * np.clip(w3 @ x, -LIMIT, LIMIT)
            out += weight * (w2 @ hidden)
            return
        in_mean, out_mean, into, outof = self.entry(layer, expert)
        out += weight * (out_mean + outof @ ((x - in_mean) @ into))
