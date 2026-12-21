# SPDX-License-Identifier: Apache-2.0
"""Hidden/route blend for the zero-stall pager.

The policy combines the hidden share times P(reuse
within 16) from the 128-d router-input projection with the remainder from the
route-history probability head. The pager minimises ``_value``, so the blend
itself is the victim score. A lower probability is evicted.

The served decode path does not copy the 5120-d router input back to the host
unless ``QWEN38_DS41_FID_EVICT_HIDDEN_LIVE=1``. That switch projects each layer
on device with the frozen basis and offers the ``(40, 128)`` result before
``end_token_rows``. With the switch off, or before an offer arrives, the hidden
head sees the training-mean vector. That is the bias column only.
``offer_projection`` accepts that projection or the raw ``(40, 5120)`` input.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .evict_route import N_EXPERT, N_LAYER, RouteHistory
from .fidelity import COUNTERS

FEAT = 128
ROUTER_DIM = 5120
_BUCKET = ROUTER_DIM // FEAT


def hidden_weight(raw=None):
    """Hidden share in ``[0, 1]``. Blank, out of range, or non-finite is 0.25."""
    if raw is None or raw == "":
        return 0.25
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return 0.25
    if value != value or value < 0.0 or value > 1.0:
        return 0.25
    return value


def project_router_input(vector, perm, signs):
    """Signed sparse buckets. ``input[perm[j]] * signs[j]`` adds into bucket ``j // 40``."""
    values = np.asarray(vector, dtype=np.float64)
    if values.shape != (ROUTER_DIM,):
        raise ValueError("a router input is %d values" % ROUTER_DIM)
    gathered = values[np.asarray(perm, dtype=np.int64)] * np.asarray(signs, dtype=np.float64)
    return gathered.reshape(FEAT, _BUCKET).sum(axis=1)


def load_hidden_model(path):
    """Load the blend. Raises ``ValueError`` when the file is missing or unusable."""
    source = Path(path) if path else None
    if source is None or not source.is_file():
        raise ValueError("hidden eviction model is missing: %s" % source)
    with np.load(source) as archive:
        required = ("hidden_prob", "mean", "std", "route_prob", "freq", "norm", "has")
        missing = [key for key in required if key not in archive.files]
        if missing:
            raise ValueError("hidden eviction model %s lacks %s" % (source.name, ", ".join(missing)))
        hidden_prob = np.asarray(archive["hidden_prob"], dtype=np.float32)
        mean = np.asarray(archive["mean"], dtype=np.float64)
        std = np.asarray(archive["std"], dtype=np.float64)
        route_prob = np.asarray(archive["route_prob"], dtype=np.float32)
        freq = np.asarray(archive["freq"], dtype=np.float32)
        norm = np.asarray(archive["norm"], dtype=np.float32)
        has = np.asarray(archive["has"], dtype=bool)
        perm = np.asarray(archive["perm"], dtype=np.int32) if "perm" in archive.files else None
        signs = np.asarray(archive["signs"], dtype=np.float32) if "signs" in archive.files else None
    if hidden_prob.shape != (N_LAYER, FEAT + 1, N_EXPERT) or not np.isfinite(hidden_prob).all():
        raise ValueError("hidden probability weights must be finite with shape (40, 129, 384)")
    if mean.shape != (N_LAYER, FEAT) or std.shape != (N_LAYER, FEAT):
        raise ValueError("hidden standardizer must cover 40 layers and 128 features")
    if not np.isfinite(mean).all() or not np.isfinite(std).all() or np.any(std <= 0.0):
        raise ValueError("hidden standardizer must be finite and std must be positive")
    if route_prob.shape != (N_LAYER, 10) or not np.isfinite(route_prob).all():
        raise ValueError("route probability weights must be finite with shape (40, 10)")
    if freq.shape != (N_LAYER, N_EXPERT) or norm.shape != (N_LAYER, N_EXPERT, N_EXPERT):
        raise ValueError("route tables must cover every layer and expert")
    if has.shape != (N_LAYER, N_EXPERT) or not np.isfinite(freq).all() or not np.isfinite(norm).all():
        raise ValueError("route frequency tables must be finite")
    if perm is not None and (perm.shape != (ROUTER_DIM,) or signs is None or signs.shape != (ROUTER_DIM,)):
        raise ValueError("projection basis must be a permutation and signs of length %d" % ROUTER_DIM)
    return {
        "path": source,
        "hidden_prob": np.ascontiguousarray(hidden_prob),
        "mean": np.ascontiguousarray(mean),
        "std": np.ascontiguousarray(std),
        "route_prob": np.ascontiguousarray(route_prob),
        "freq": np.ascontiguousarray(freq),
        "norm": np.ascontiguousarray(norm),
        "has": np.ascontiguousarray(has),
        "perm": None if perm is None else np.ascontiguousarray(perm),
        "signs": None if signs is None else np.ascontiguousarray(signs),
    }


class HiddenEvict(RouteHistory):
    """Blend scorer. A missing blend file falls back to route-distance weights.

    ``blend_active`` is false on that fallback, and the inherited distance score
    is what ``_value`` reads. One offered projection is consumed by the next score.
    """

    def __init__(self, path=None, hidden_w=0.25):
        self.beta = hidden_weight(hidden_w)
        self.fallback = False
        self._projection = None
        self.hidden_prob = None
        self.mean = None
        self.std = None
        self.perm = None
        self.signs = None
        packed = None
        if path not in (None, ""):
            try:
                packed = load_hidden_model(path)
            except (OSError, ValueError):
                packed = None
        if packed is None:
            super().__init__(None)
            self.fallback = True
            COUNTERS.add(evict_hidden_fallbacks=1)
            return
        super().__init__(
            model={
                "path": packed["path"],
                "dist": packed["route_prob"],
                "norm": packed["norm"],
                "has": packed["has"],
                "freq": packed["freq"],
            }
        )
        self.hidden_prob = packed["hidden_prob"]
        self.mean = packed["mean"]
        self.std = packed["std"]
        self.perm = packed["perm"]
        self.signs = packed["signs"]

    @property
    def blend_active(self):
        return not self.fallback

    def offer_projection(self, values):
        """Stash one token's router inputs. ``(40, 128)`` is the projection; ``(40, 5120)`` is raw."""
        if self.fallback:
            return False
        array = np.asarray(values, dtype=np.float64)
        if array.shape == (N_LAYER, FEAT):
            projection = array
        elif array.shape == (N_LAYER, ROUTER_DIM):
            if self.perm is None:
                raise ValueError("hidden model has no projection basis")
            projection = np.empty((N_LAYER, FEAT), dtype=np.float64)
            for layer in range(N_LAYER):
                projection[layer] = project_router_input(array[layer], self.perm, self.signs)
        else:
            raise ValueError("hidden projection must be (40, 128) or (40, 5120)")
        if not np.isfinite(projection).all():
            raise ValueError("hidden projection must be finite")
        self._projection = projection
        self._fresh = False
        return True

    def _hidden_probability(self):
        weight = self.hidden_prob
        if self._projection is None:
            raw = weight[:, FEAT, :].astype(np.float64, copy=False)
            proxy = True
        else:
            scaled = (self._projection - self.mean) / self.std
            design = np.concatenate([scaled, np.ones((N_LAYER, 1), dtype=np.float64)], axis=1)
            raw = np.einsum("lf,lfe->le", design, weight.astype(np.float64), optimize=True)
            proxy = False
        return np.clip(raw, 0.0, 1.0).astype(np.float32), proxy

    def score_residents(self, residents):
        if self.fallback:
            return super().score_residents(residents)
        from time import perf_counter

        started = perf_counter()
        planes = self.feature_planes()
        route_raw = np.einsum("ld,dle->le", self.dist, planes, optimize=True)
        route_p = np.clip(route_raw, 0.0, 1.0)
        hidden_p, proxy = self._hidden_probability()
        self.scores = (self.beta * hidden_p + (1.0 - self.beta) * route_p).astype(np.float32, copy=False)
        self._projection = None
        self._fresh = True
        elapsed = (perf_counter() - started) * 1000.0
        COUNTERS.add(evict_hidden_ms=elapsed, evict_hidden_calls=1)
        if proxy:
            COUNTERS.add(evict_hidden_fallbacks=1)
        return self.scores
