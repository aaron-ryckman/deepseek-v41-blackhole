# SPDX-License-Identifier: Apache-2.0
"""A learned expert policy: hot sets per kind of work, a next-set predictor and a value for every expert.

The policy can affect three parts of the expert lifecycle.

- ``seed``: the startup residency, ranked by the traffic-weighted mix of the kinds of work and by value.
- ``prior``: a bonus the pager adds where it ranks experts (admission, eviction, the wanted order).
- ``prefetch``: the experts the predictor expects next, which an idle owner loads after a pass's own misses.

The predictor keeps decayed counts of the recent rows, reads which kinds of work they look like, and mixes those
kinds' hot sets with the counts. The bonus comes from the kinds' hot sets only (the pager's heat already holds the
recent counts), scaled by how well the recent rows match a learned kind, so unfamiliar work falls back to plain heat.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

FORMAT = 1
LAYERS, EXPERTS, OWNERS, PER_OWNER, PICKS = 40, 384, 4, 96, 6
# Layers 36-39 hold all 96 experts of an owner, so only 0-35 page.
PAGED = 36
MODES = ("seed", "prior", "prefetch")
DEFAULT_PARAMS = dict(
    half_life=32.0,  # rows: the recent counts' memory
    mix=0.5,  # weight of the recent counts against the kinds' hot sets
    temperature=20.0,  # sharpness of the kind posterior over cosine similarity
    gain=0.5,  # bonus scale: the steady heat the kinds' predicted demand would reach, times this
    recent_gain=0.0,  # the same for the recent counts: a faster memory than the pager's 200-token heat
    value_gain=0.0,  # a standing bonus from the value score, same units
    advise=2,  # predicted experts offered per owner and layer
    period=16,  # decode rows between predictor refreshes (every prompt pass refreshes)
    # How much the recent rows look like a learned kind: cosine similarity at which the kinds' share of the bonus
    # starts and where it is full. The learner sets both from its training windows (10th and 50th percentile).
    sim_lo=0.3,
    sim_hi=0.6,
    modes="prior,prefetch",  # policy modes enabled by default
)
HEAT_HALF_LIFE_TOKENS = 200.0  # the pager's, see zero_stall_pager.py
STEADY = 1.0 / (1.0 - 0.5 ** (1.0 / HEAT_HALF_LIFE_TOKENS))


def features(counts):
    """Unit vector of per-layer pick shares over the paged layers; ``counts`` is [..., 40, 384]."""
    counts = np.asarray(counts, dtype=np.float32)[..., :PAGED, :]
    totals = counts.sum(-1, keepdims=True)
    shares = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    flat = shares.reshape(*shares.shape[:-2], PAGED * EXPERTS)
    norm = np.linalg.norm(flat, axis=-1, keepdims=True)
    return np.divide(flat, norm, out=np.zeros_like(flat), where=norm > 0)


class Policy:
    """The artifact: ``centroids`` [K, 36*384] (unit), ``profiles`` [K, 40, 384] (weighted picks per row), ``share``
    [K] (traffic share), ``value`` [40, 384] (weighted picks per row over all traffic) and ``params``."""

    def __init__(self, centroids, profiles, share, value, params=None, meta=None):
        self.centroids = np.asarray(centroids, dtype=np.float32)
        self.profiles = np.asarray(profiles, dtype=np.float32)
        self.share = np.asarray(share, dtype=np.float32)
        self.value = np.asarray(value, dtype=np.float32)
        self.params = dict(DEFAULT_PARAMS, **(params or {}))
        self.meta = dict(meta or {})
        k = len(self.share)
        if (
            self.centroids.shape != (k, PAGED * EXPERTS)
            or self.profiles.shape != (k, LAYERS, EXPERTS)
            or self.value.shape != (LAYERS, EXPERTS)
        ):
            raise ValueError("policy arrays do not match K clusters over 40 layers of 384 experts")

    @property
    def clusters(self):
        return len(self.share)

    def with_params(self, **params):
        return Policy(self.centroids, self.profiles, self.share, self.value, dict(self.params, **params), self.meta)

    def save(self, directory):
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        np.savez(directory / "policy.npz", centroids=self.centroids, profiles=self.profiles, share=self.share,
                 value=self.value)
        digest = hashlib.sha256((directory / "policy.npz").read_bytes()).hexdigest()
        meta = dict(self.meta, format=FORMAT, params=self.params, clusters=self.clusters, policy_sha256=digest)
        (directory / "meta.json").write_text(json.dumps(meta, indent=1, sort_keys=True) + "\n")
        self.meta = meta

    @classmethod
    def load(cls, directory):
        directory = resolve(directory)
        meta = json.loads((directory / "meta.json").read_text())
        if meta.get("format") != FORMAT:
            raise ValueError(f"{directory}: policy format {meta.get('format')} is not {FORMAT}")
        arrays = np.load(directory / "policy.npz")
        policy = cls(arrays["centroids"], arrays["profiles"], arrays["share"], arrays["value"], meta["params"], meta)
        policy.meta["path"] = str(directory)
        return policy

    def standing(self):
        """What the policy expects with no context: the traffic-weighted mix of kinds, plus value."""
        return np.tensordot(self.share, self.profiles, axes=1) + self.params["value_gain"] * self.value

    def seed_plan(self, capacity):
        """Per layer and owner, ``capacity`` experts least to most expected: the order the backend inserts them."""
        capacities = [capacity] * LAYERS if type(capacity) is int else list(capacity)
        if len(capacities) != LAYERS or any(type(s) is not int or not 1 <= s <= PER_OWNER for s in capacities):
            raise ValueError("seed capacity must be an integer in 1..96, or one per layer")
        score = self.standing()
        plan = []
        for layer in range(LAYERS):
            owners = []
            for owner in range(OWNERS):
                ids = np.arange(owner * PER_OWNER, (owner + 1) * PER_OWNER)
                ranked = ids[np.lexsort((ids, -score[layer, ids]))]
                owners.append([int(e) for e in reversed(ranked[: capacities[layer]])])
            plan.append(owners)
        contract = dict(
            mode="expert-policy",
            root=self.meta.get("path"),
            version=self.meta.get("version"),
            policy_sha256=self.meta.get("policy_sha256"),
            capacity=capacity,
            layers=LAYERS,
            plan_sha256=hashlib.sha256(json.dumps(plan, separators=(",", ":")).encode()).hexdigest(),
            ordering="traffic-weighted cluster mix plus value, descending, then expert ID; reversed for insertion",
        )
        return plan, contract


def resolve(path):
    """A policy directory, or a store root whose ``CURRENT`` names one."""
    path = Path(path)
    if (path / "meta.json").is_file():
        return path
    current = path / "CURRENT"
    if current.is_file():
        return path / "policy" / current.read_text().strip()
    raise FileNotFoundError(f"{path}: no policy (meta.json) and no CURRENT")


class PolicyRuntime:
    """Online side: recent counts in, the pager's bonus and advice out. Runs on the token thread after a commit."""

    def __init__(self, policy, modes=("prior", "prefetch")):
        unknown = set(modes) - set(MODES)
        if unknown:
            raise ValueError(f"unknown policy modes {sorted(unknown)}")
        self.policy, self.modes = policy, frozenset(modes)
        p = policy.params
        self.decay = 0.5 ** (1.0 / float(p["half_life"]))
        self.mix, self.temperature, self.gain = float(p["mix"]), float(p["temperature"]), float(p["gain"])
        self.advise_count, self.period = int(p["advise"]), int(p["period"])
        self.sim_lo, self.sim_hi = float(p["sim_lo"]), float(p["sim_hi"])
        self.recent_gain = float(p["recent_gain"])
        self.standing_prior = (float(p["value_gain"]) * STEADY) * policy.value
        self.pager = None
        self.reset()

    def reset(self):
        self.recent = np.zeros((LAYERS, EXPERTS), dtype=np.float64)
        self.mass = 0.0
        self.since = 0
        self.posterior = self.policy.share.astype(np.float64)
        self.confidence = 0.0
        self.refreshes = getattr(self, "refreshes", 0)  # counted over the server's life, not per request

    def turn(self, cold):
        """A request starts. A cold one (no prefix reused) is likely new work: forget the recent rows."""
        if cold:
            self.reset()

    def rows(self, plan, true, consumed, stats=None):
        """Engine hook (``RowPlan.commit``): the rows the pager just received."""
        if self.pager is None:
            self.pager = plan.pager
        self.observe(true, prefill=bool(getattr(plan, "prefill", False)))

    def observe(self, true, *, prefill=False):
        picks = np.asarray(true, dtype=np.int64)  # [layers, rows, 6]
        if picks.ndim != 3 or not picks.shape[1]:
            return
        layers, rows = picks.shape[:2]
        self.recent *= self.decay**rows
        self.mass = self.mass * self.decay**rows + rows
        flat = (np.arange(layers)[:, None, None] * EXPERTS + picks).reshape(-1)
        self.recent[:layers] += np.bincount(flat, minlength=layers * EXPERTS).reshape(layers, EXPERTS)
        self.since += rows
        if prefill or self.since >= self.period:
            self.refresh()

    def demand(self):
        """Expected picks per row, (layer, expert): from the kinds the recent rows resemble, and from the rows."""
        sims = self.policy.centroids @ features(self.recent)
        weights = np.exp(self.temperature * (sims - sims.max()))
        self.posterior = weights / weights.sum()
        span = max(self.sim_hi - self.sim_lo, 1e-6)
        self.confidence = float(np.clip((sims.max() - self.sim_lo) / span, 0.0, 1.0))
        expected = self.confidence * np.tensordot(self.posterior, self.policy.profiles, axes=1)
        return expected, self.recent / max(self.mass, 1e-9)

    def refresh(self):
        self.since = 0
        self.refreshes += 1
        if self.pager is None or not self.modes & {"prior", "prefetch"}:
            return
        expected, recent = self.demand()
        demand = self.mix * recent + (1.0 - self.mix) * expected
        prior = None
        if "prior" in self.modes:
            # Lists: the pager reads one value per comparison, and list indexing is the cheap way.
            prior = (STEADY * (self.gain * expected + self.recent_gain * recent) + self.standing_prior).tolist()
        advised = None
        if "prefetch" in self.modes and self.advise_count:
            advised = []
            for layer in range(LAYERS):
                if layer >= PAGED:
                    advised.append(())
                    continue
                row = demand[layer].reshape(OWNERS, PER_OWNER)
                top = np.argsort(-row, axis=1, kind="stable")[:, : self.advise_count]
                advised.append((top + np.arange(OWNERS)[:, None] * PER_OWNER).reshape(-1).tolist())
        self.pager.advise(prior, advised)

    def summary(self):
        return dict(
            version=self.policy.meta.get("version") or self.policy.meta.get("candidate"),
            modes=sorted(self.modes),
            refreshes=self.refreshes,
            advised_loads=getattr(self.pager, "advised_loads", None),
            confidence=round(self.confidence, 3),
            posterior=[round(float(p), 3) for p in self.posterior],
        )


def policy_modes(policy, requested):
    """``--expert-policy-mode``: ``policy`` takes what the learner chose, otherwise a comma list of MODES."""
    text = policy.params.get("modes", "") if requested in (None, "", "policy") else requested
    modes = tuple(mode for mode in str(text).split(",") if mode)
    unknown = set(modes) - set(MODES)
    if unknown:
        raise ValueError(f"unknown policy modes {sorted(unknown)}")
    return modes


def open_policy(path, requested="policy"):
    """(policy, online runtime or None, modes) for ``--expert-policy PATH``; (None, None, ()) when off."""
    if not path or str(path) == "off":
        return None, None, ()
    policy = Policy.load(path)
    modes = policy_modes(policy, requested)
    online = tuple(mode for mode in modes if mode != "seed")
    runtime = PolicyRuntime(policy, online) if online else None
    print("EXPERT_POLICY " + json.dumps(dict(event="open", path=policy.meta.get("path"),
                                             version=policy.meta.get("version"), modes=modes)), flush=True)
    return policy, runtime, modes
