# SPDX-License-Identifier: Apache-2.0
"""Route-history next-use model for the zero-stall pager.

Ten causal features, one ridge per layer, trained to predict tokens until the
next pick. The pager minimises ``_value``, so the victim score is the negation
of that distance: the resident with the furthest predicted next use loses.
Nothing here imports torch. The weight file is read when a pager is constructed
with the route flag. This optional policy requires separate weights.
"""

from __future__ import annotations

from collections import deque
from pathlib import Path

import numpy as np

N_LAYER = 40
N_EXPERT = 384
N_PICK = 6
N_FEATURES = 10
HORIZON = 128
LOG_CAP = float(np.log1p(HORIZON))
_DEFAULT_MODEL = Path(__file__).with_name("evict_route_v1.npz")
_WIN16 = np.float32(1.0 / 16.0)
_WIN64 = np.float32(1.0 / 64.0)


def load_route_model(path=None):
    """Load ``dist``, ``norm``, ``has`` and ``freq`` from a numpy archive."""
    source = _DEFAULT_MODEL if path is None or path == "" else Path(path)
    if not source.is_file():
        raise ValueError("route eviction model is missing: %s" % source)
    with np.load(source) as archive:
        missing = [key for key in ("dist", "norm", "has", "freq") if key not in archive.files]
        if missing:
            raise ValueError("route eviction model %s lacks %s" % (source.name, ", ".join(missing)))
        dist = np.asarray(archive["dist"], dtype=np.float32)
        norm = np.asarray(archive["norm"], dtype=np.float32)
        has = np.asarray(archive["has"], dtype=bool)
        freq = np.asarray(archive["freq"], dtype=np.float32)
    shape = (N_LAYER, N_FEATURES)
    if dist.shape != shape or not np.isfinite(dist).all():
        raise ValueError("route distance weights must be finite with shape %s" % (shape,))
    table = (N_LAYER, N_EXPERT, N_EXPERT)
    if norm.shape != table or not np.isfinite(norm).all():
        raise ValueError("route transition table must be finite with shape %s" % (table,))
    if has.shape != (N_LAYER, N_EXPERT) or freq.shape != (N_LAYER, N_EXPERT):
        raise ValueError("route frequency tables must cover every layer and expert")
    if not np.isfinite(freq).all():
        raise ValueError("route frequency table must be finite")
    return {
        "path": source,
        "dist": np.ascontiguousarray(dist),
        "norm": np.ascontiguousarray(norm),
        "has": np.ascontiguousarray(has),
        "freq": np.ascontiguousarray(freq),
    }


class RouteHistory:
    """Per-expert route features and the cached victim score.

    ``observe`` matches the training update: one row is one step, a repeated
    pick counts once toward the session rate and once toward ``now``, and the
    16- and 64-row windows count every repeat. Those windows are rebuilt when
    the score is taken, from the same rings the training update keeps.
    ``victim_score`` is the negation of the predicted distance.
    """

    def __init__(self, path=None, model=None):
        # ``model`` is the already-checked dict. The hidden blend passes the
        # probability head's route tables this way. A path still loads the file.
        if model is None:
            model = load_route_model(path)
        self.path = model["path"]
        self.dist = model["dist"]
        self.norm = model["norm"]
        self.has = model["has"]
        self.freq = model["freq"]
        self.step = 0
        self.stamp = np.full((N_LAYER, N_EXPERT), -1, dtype=np.int32)
        self.count = np.zeros((N_LAYER, N_EXPERT), dtype=np.int32)
        self.ring16 = deque()
        self.ring64 = deque()
        self.now = np.zeros((N_LAYER, N_EXPERT), dtype=np.float32)
        self.prev = np.zeros((N_LAYER, N_EXPERT), dtype=np.float32)
        self.scores = np.zeros((N_LAYER, N_EXPERT), dtype=np.float32)
        self._fresh = False
        self._layers = np.arange(N_LAYER)[:, None]
        self._pick_layers = np.repeat(np.arange(N_LAYER, dtype=np.int64), N_PICK)
        self._planes = np.empty((N_FEATURES, N_LAYER, N_EXPERT), dtype=np.float32)

    def observe_rows(self, true_rows):
        """Observe each committed row. ``true_rows`` is ``[layer][row][picks]``.

        A pass that does not cover all 40 layers, or a ragged row, is left
        unseen. Decode passes are rectangular. A partial prompt pass must not
        advance some layers and not others.
        """
        if len(true_rows) != N_LAYER:
            return 0
        width = len(true_rows[0])
        rows = []
        for row_index in range(width):
            row = np.empty((N_LAYER, N_PICK), dtype=np.int64)
            for layer in range(N_LAYER):
                picks = true_rows[layer][row_index] if len(true_rows[layer]) == width else None
                if picks is None or len(picks) != N_PICK:
                    return 0
                row[layer] = picks
            rows.append(row)
        for row in rows:
            self.observe(row)
        return width

    def observe(self, row):
        row = np.asarray(row, dtype=np.int64)
        if row.shape != (N_LAYER, N_PICK):
            raise ValueError("a route row is 40 layers of 6 picks")
        if not row.flags.c_contiguous:
            row = np.ascontiguousarray(row)
        self._fresh = False
        self.step += 1
        self.prev, self.now = self.now, self.prev
        self.now.fill(0.0)
        layers = self._layers
        self.now[layers, row] = 1.0
        self.stamp[layers, row] = self.step
        self.count[layers, row] += 1
        kept = row.copy()
        self.ring16.append(kept)
        self.ring64.append(kept)
        if len(self.ring16) > 16:
            self.ring16.popleft()
        if len(self.ring64) > 64:
            self.ring64.popleft()

    def _window(self, ring):
        """Pick counts over a ring. Repeated picks in one row each count."""
        if not ring:
            return np.zeros((N_LAYER, N_EXPERT), dtype=np.float32)
        ids = [self._pick_layers * N_EXPERT + row.ravel() for row in ring]
        counts = np.bincount(np.concatenate(ids), minlength=N_LAYER * N_EXPERT)
        return counts.reshape(N_LAYER, N_EXPERT).astype(np.float32, copy=False)

    def _transition(self):
        """Mean training transition out of this row's unique picks."""
        mask = (self.now > 0.0) & self.has
        counts = mask.sum(axis=1).astype(np.float32)
        acc = np.zeros((N_LAYER, N_EXPERT), dtype=np.float32)
        ys, xs = np.nonzero(mask)
        if len(ys) == 0:
            return acc
        src = np.full((N_LAYER, N_PICK), -1, dtype=np.int32)
        change = np.empty(len(ys), dtype=bool)
        change[0] = True
        change[1:] = ys[1:] != ys[:-1]
        index = np.arange(len(ys))
        starts = np.maximum.accumulate(np.where(change, index, 0))
        slot = index - starts
        keep = slot < N_PICK
        src[ys[keep], slot[keep]] = xs[keep]
        for column in range(N_PICK):
            rows = np.flatnonzero(src[:, column] >= 0)
            if len(rows):
                acc[rows] += self.norm[rows, src[rows, column]]
        nz = counts > 0
        acc[nz] /= counts[nz, None]
        return acc

    def feature_planes(self):
        """Ten causal features, shape ``(10, 40, 384)``, after the rows observed so far."""
        planes = self._planes
        planes[0] = 1.0
        seen = self.stamp >= 0
        inv = np.zeros((N_LAYER, N_EXPERT), dtype=np.float32)
        if seen.any():
            age = self.step - self.stamp[seen]
            inv[seen] = np.float32(1.0) / (np.float32(1.0) + age.astype(np.float32))
        planes[1] = inv
        planes[2] = self._window(self.ring16) * _WIN16
        planes[3] = self._window(self.ring64) * _WIN64
        planes[4] = self.now
        planes[5] = self.prev
        neighbor = np.zeros_like(self.now)
        neighbor[1:] += self.now[:-1]
        neighbor[:-1] += self.now[1:]
        planes[6] = neighbor * np.float32(0.5)
        planes[7] = self.count * np.float32(1.0 / max(self.step, 1))
        planes[8] = self.freq
        planes[9] = self._transition()
        return planes

    def score_residents(self, residents):
        """Cache ``-distance`` for every expert. Residents are the eviction set.

        One plane over the whole table matches the training matmul. ``residents``
        is accepted so the pager can pass the live sets; the score of an expert
        does not depend on which of them are currently installed.
        """
        del residents
        planes = self.feature_planes()
        log_d = np.einsum("ld,dle->le", self.dist, planes, optimize=True)
        np.clip(log_d, 0.0, LOG_CAP, out=log_d)
        # Negate so the pager's minimum is the furthest predicted next use.
        self.scores = -np.expm1(log_d)
        self._fresh = True

    def victim_score(self, layer, expert):
        """Lower means further predicted next use, which is what ``min`` evicts."""
        if not self._fresh:
            self.score_residents(())
        return float(self.scores[layer, expert])

    def distance(self, layer, expert):
        return -self.victim_score(layer, expert)
