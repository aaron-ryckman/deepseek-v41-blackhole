# SPDX-License-Identifier: Apache-2.0
"""Topic-shift warm-up. Off unless ``QWEN38_DS41_FID_SHIFT=1``.

The detector is an online route drift score: a past window of 64 tokens
against a non-overlapping recent window of 8, hot set 100, alarm when the
across-layer coverage loss strictly exceeds the library threshold, then a
cooldown of 64 tokens. It sees expert ids only.

On an alarm the topic library (``QWEN38_DS41_FID_SHIFT_LIBRARY``) picks the
cluster that best explains the recent window and nominates at most
``QWEN38_DS41_FID_SHIFT_K`` experts per layer (default 4). Those ids go to
the idle prefetch queue (source ``shift``, priority 0). This token has
already run, so the nominations are for the layers of later tokens. Ids seen
in the recent window are skipped: the pager is already demanding those.

A missing prefetch module or a missing library counts ``shift_no_prefetch``
and does not load anything. Importing this module does not import prefetch
and does not read the environment.
"""

from __future__ import annotations

import heapq
import importlib
import json
import math
from collections import deque

from .fidelity import COUNTERS, env_on, env_str, note_counter_error

EXPERTS = 384
REFERENCE = 64
WINDOW = 8
HOT_N = 100
COOLDOWN = 64
SMOOTHING = 0.05
SHIFT_PRIORITY = 0.0
SHIFT_SOURCE = "shift"

_LIVE = None


def shift_enabled():
    """True only when ``QWEN38_DS41_FID_SHIFT`` is ``1``."""
    return env_on("QWEN38_DS41_FID_SHIFT")


def shift_k():
    """Experts nominated per layer. Blank means 4. A bad value means 4. Below 0 means 0."""
    raw = env_str("QWEN38_DS41_FID_SHIFT_K", "")
    if raw.strip() == "":
        return 4
    try:
        value = int(raw)
    except ValueError:
        return 4
    if value < 0:
        return 0
    return value


def reset_live():
    """Drop the process detector. Tests call this so the next observation rereads the env."""
    global _LIVE
    _LIVE = None


class TopicLibrary:
    """Document-balanced topic prototypes, one probability row per layer.

    ``predict`` is the smoothed mean log-likelihood. ``nominate`` walks that
    cluster's positive-support ranking (higher probability, then lower id) and
    skips ids in ``seen``.
    """

    def __init__(
        self,
        prototypes,
        threshold,
        reference=REFERENCE,
        window=WINDOW,
        hot_n=HOT_N,
        cooldown=COOLDOWN,
        smoothing=SMOOTHING,
        cluster_groups=None,
        training_groups=None,
    ):
        if not prototypes or not prototypes[0] or not prototypes[0][0]:
            raise ValueError("topic library prototypes are empty")
        self.prototypes = prototypes
        self.threshold = float(threshold)
        self.reference = int(reference)
        self.window = int(window)
        self.hot_n = int(hot_n)
        self.cooldown = int(cooldown)
        self.smoothing = float(smoothing)
        self.cluster_groups = list(cluster_groups or [])
        self.training_groups = list(training_groups or [])
        self.clusters = len(prototypes)
        self.layers = len(prototypes[0])
        self.experts = len(prototypes[0][0])
        if not 0.0 < self.smoothing <= 1.0:
            raise ValueError("library smoothing must be within (0, 1]")
        floor = self.smoothing / self.experts
        scale = 1.0 - self.smoothing
        self.ranked = []
        self.log_smooth = []
        for cluster in prototypes:
            if len(cluster) != self.layers:
                raise ValueError("library clusters have different layer counts")
            ranked_layers = []
            logged_layers = []
            for probs in cluster:
                if len(probs) != self.experts:
                    raise ValueError("library layer width is not the expert count")
                order = [(index, float(prob)) for index, prob in enumerate(probs) if float(prob) > 0.0]
                order.sort(key=lambda item: (-item[1], item[0]))
                ranked_layers.append([index for index, _prob in order])
                logged_layers.append(
                    tuple(math.log(scale * max(0.0, float(prob)) + floor) for prob in probs)
                )
            self.ranked.append(ranked_layers)
            self.log_smooth.append(logged_layers)

    def predict(self, tokens):
        """Cluster index for ``tokens`` shaped ``[token][layer][picks]``. Lower index wins a tie."""
        if not tokens:
            raise ValueError("prediction needs observed routes")
        scores = [0.0] * self.clusters
        for layer in range(self.layers):
            counts = [0] * self.experts
            total = 0
            for token in tokens:
                for expert in token[layer]:
                    expert = int(expert)
                    if expert < 0 or expert >= self.experts:
                        continue
                    counts[expert] += 1
                    total += 1
            if total == 0:
                continue
            inv = 1.0 / total
            for cluster in range(self.clusters):
                logged = self.log_smooth[cluster][layer]
                acc = 0.0
                for expert, count in enumerate(counts):
                    if count:
                        acc += count * inv * logged[expert]
                scores[cluster] += acc
        return max(range(self.clusters), key=lambda cluster: (scores[cluster], -cluster))

    def nominate(self, cluster, layer, seen, k):
        """Up to ``k`` ranked experts in this layer, skipping ``seen``."""
        if k <= 0:
            return []
        chosen = []
        for expert in self.ranked[cluster][layer]:
            if expert in seen:
                continue
            chosen.append(expert)
            if len(chosen) >= k:
                break
        return chosen


def load_library(path):
    """Read the topic library fitted from decode data."""
    with open(path, "r", encoding="utf-8") as handle:
        body = json.load(handle)
    return TopicLibrary(
        prototypes=body["prototypes"],
        threshold=body["threshold"],
        reference=body.get("reference", REFERENCE),
        window=body.get("window", WINDOW),
        hot_n=body.get("hot_n", HOT_N),
        cooldown=body.get("cooldown", COOLDOWN),
        smoothing=body.get("smoothing", SMOOTHING),
        cluster_groups=body.get("cluster_groups"),
        training_groups=body.get("training_groups"),
    )


class ShiftDetector:
    """Causal coverage-loss detector. Update coverage scores one token at a time.

    The first ``reference + window - 1`` tokens arm the windows and do not score.
    """

    def __init__(
        self,
        reference=REFERENCE,
        window=WINDOW,
        hot_n=HOT_N,
        cooldown=COOLDOWN,
        threshold=None,
        library=None,
        experts=EXPERTS,
    ):
        if reference < 1 or window < 1:
            raise ValueError("reference and window must be positive")
        if cooldown < 0:
            raise ValueError("cooldown must be >= 0")
        self.reference = int(reference)
        self.window = int(window)
        self.hot_n = min(int(hot_n), int(experts))
        self.cooldown = int(cooldown)
        self.threshold = None if threshold is None else float(threshold)
        self.library = library
        self.experts = int(experts)
        self.seen = 0
        self.layers = None
        self.picks = None
        self.history = deque()
        self.old = None
        self.recent = None
        self.last_alarm = None

    def observe_token(self, token):
        """One token, ``[layer][picks]``. Returns an alarm dict, or None."""
        token = [[int(expert) for expert in row] for row in token]
        if not token or not token[0]:
            raise ValueError("a shift observation needs a layer and a pick")
        if self.layers is None:
            self.layers = len(token)
            self.picks = len(token[0])
            self.old = [[0] * self.experts for _ in range(self.layers)]
            self.recent = [[0] * self.experts for _ in range(self.layers)]
        elif len(token) != self.layers or any(len(row) != self.picks for row in token):
            raise ValueError("shift observation changed shape")
        t = self.seen
        start = self.reference + self.window - 1
        if t > start:
            leaving = self.history[0]
            entering = self.history[self.reference]
            self._add(self.old, leaving, -1)
            self._add(self.old, entering, 1)
            self._add(self.recent, entering, -1)
            self._add(self.recent, token, 1)
        self.history.append(token)
        if len(self.history) > self.reference + self.window:
            self.history.popleft()
        self.seen += 1
        if t < start:
            return None
        if t == start:
            self._rebuild()
        per_layer = self._per_layer()
        score = sum(per_layer) / self.layers
        if self.threshold is None or not score > self.threshold:
            return None
        if self.last_alarm is not None and t - self.last_alarm < self.cooldown:
            return None
        self.last_alarm = t
        return {"token": t, "score": score, "per_layer": per_layer}

    def recent_tokens(self):
        rows = list(self.history)
        return rows[-self.window :]

    def _per_layer(self):
        old_denom = float(self.reference * self.picks)
        new_denom = float(self.window * self.picks)
        per_layer = []
        for layer in range(self.layers):
            hot = _top_hot(self.old[layer], self.hot_n, self.experts)
            old_mass = 0
            new_mass = 0
            old = self.old[layer]
            recent = self.recent[layer]
            for expert in hot:
                old_mass += old[expert]
                new_mass += recent[expert]
            per_layer.append(old_mass / old_denom - new_mass / new_denom)
        return per_layer

    def _rebuild(self):
        for layer in range(self.layers):
            self.old[layer] = [0] * self.experts
            self.recent[layer] = [0] * self.experts
        rows = list(self.history)
        for token in rows[: self.reference]:
            self._add(self.old, token, 1)
        for token in rows[self.reference :]:
            self._add(self.recent, token, 1)

    def _add(self, grid, token, sign):
        for layer, picks in enumerate(token):
            row = grid[layer]
            for expert in picks:
                if 0 <= expert < self.experts:
                    row[expert] += sign


def _top_hot(counts, hot_n, experts):
    """Up to ``hot_n`` experts with a positive count. Higher count, then lower id."""
    best = []
    for expert in range(experts):
        count = counts[expert]
        if count <= 0:
            continue
        item = (count, -expert, expert)
        if len(best) < hot_n:
            heapq.heappush(best, item)
        elif item > best[0]:
            heapq.heapreplace(best, item)
    return [expert for _count, _neg, expert in best]


def live_detector():
    """The process detector. Built on the first observation that finds the switch on."""
    global _LIVE
    if _LIVE is None:
        _LIVE = _build_live()
    return _LIVE


def _build_live():
    path = env_str("QWEN38_DS41_FID_SHIFT_LIBRARY", "").strip()
    if not path:
        return ShiftDetector(threshold=None, library=None)
    try:
        library = load_library(path)
    except Exception:
        note_counter_error("shift-library")
        return ShiftDetector(threshold=None, library=None)
    return ShiftDetector(
        reference=library.reference,
        window=library.window,
        hot_n=library.hot_n,
        cooldown=library.cooldown,
        threshold=library.threshold,
        library=library,
        experts=library.experts,
    )


def _enqueue_idle():
    """Import the idle prefetch queue on use. Return None if unavailable."""
    try:
        module = importlib.import_module(__package__ + ".fid_prefetch")
    except ImportError:
        return None
    enqueue = getattr(module, "enqueue_idle", None)
    if not callable(enqueue):
        return None
    return enqueue


def _seen_by_layer(tokens, layers):
    seen = [set() for _ in range(layers)]
    for token in tokens:
        for layer, picks in enumerate(token):
            seen[layer].update(picks)
    return seen


def act(detector, event):
    """Count the alarm and nominate into the idle queue. Never raises for a missing queue."""
    COUNTERS.shift_last_token = int(event["token"])
    COUNTERS.add(shift_detected=1)
    library = detector.library
    k = shift_k()
    if library is None or k <= 0:
        if library is None:
            COUNTERS.add(shift_no_prefetch=1)
        return 0
    enqueue = _enqueue_idle()
    if enqueue is None:
        COUNTERS.add(shift_no_prefetch=1)
        return 0
    try:
        recent = detector.recent_tokens()
        cluster = library.predict(recent)
        seen = _seen_by_layer(recent, detector.layers)
        order = sorted(range(detector.layers), key=lambda layer: (-event["per_layer"][layer], layer))
        accepted = 0
        for layer in order:
            ids = library.nominate(cluster, layer, seen[layer], k)
            if not ids:
                continue
            accepted += int(enqueue(layer, ids, SHIFT_SOURCE, SHIFT_PRIORITY))
        COUNTERS.add(shift_enqueued=accepted)
        event["cluster"] = cluster
        event["enqueued"] = accepted
        return accepted
    except Exception:
        COUNTERS.add(shift_no_prefetch=1)
        note_counter_error("shift")
        return 0


def observe_committed(true_rows, detector=None):
    """Feed one committed pass. ``true_rows`` is ``[layer][row][picks]``, one row per token.

    Does nothing when the switch is off, including leaving ``detector`` untouched.
    Returns the alarm dicts, in row order.
    """
    if not shift_enabled() or not true_rows:
        return []
    if detector is None:
        detector = live_detector()
    alarms = []
    width = len(true_rows[0])
    for row in range(width):
        token = [[int(expert) for expert in layer_rows[row]] for layer_rows in true_rows]
        event = detector.observe_token(token)
        if event is None:
            continue
        act(detector, event)
        alarms.append(event)
    return alarms
