"""Bounded inactive loading with guarded boundary or completed-layer publication."""

import os
from collections import deque
from threading import Condition, Thread
from time import perf_counter

from .fidelity import (
    COUNTERS,
    RANK_WEIGHTS,
    env_float,
    env_int,
    env_on,
    env_str,
    pick_weight,
    resolved_pins,
    router_prefetch_enabled,
    stats_enabled,
)
from .fid_prefetch import (
    ROUTER_PRIORITY,
    HistoryAhead,
    drain_idle,
    enqueue_idle,
    fresh_router_ids,
    has_idle,
    note_demand,
    note_evicted,
    note_installed,
    note_step,
    note_wasted,
)
from .fid_evict_adaptive import AdaptiveEvict, parse_half_lives, parse_window

# Experts stay resident by recent use: each true pick adds one to a score that halves every
# HEAT_HALF_LIFE_TOKENS. A miss is loaded only once it has passed the coldest resident expert of
# its owner by ADMISSION_MARGIN, so one-off picks neither spend pager time nor evict a useful
# expert.
# QWEN38_DS41_FID_EVICT=heat8 keeps a second score (half-life 8 unless overridden) and uses it
# only to rank victims. Admission stays on the 200-token heat. Adaptive mode selects the decay from recent misses.
HEAT_HALF_LIFE_TOKENS = 200.0
ADMISSION_MARGIN = 0.5
HEAT_DECAY = 0.5 ** (1.0 / HEAT_HALF_LIFE_TOKENS)
# Token end raises this once per touched expert. Steps past the table use the power.
HEAT_TABLE_STEPS = 8192
_HEAT_CACHE_LOGGED = False
_HEAT_TABLE_LOGGED = False
_HEAT_PLAIN_LOGGED = False
_PAGER_GAP_LOGGED = False
_PAGER_ORDER_LOGGED = False
_PAGER_SPARE_LOGGED = False
_FID_EVICT_LOGGED = False
_FID_PREFETCH_LOGGED = False


PICKS_PER_ROW = 6
# Disabling the pager makes decode use the initial full bank and the on-card slices.
DECODE_PAGER_OFF = os.environ.get("QWEN38_DS41_DECODE_PAGER") == "off"
# Redo-aware residency: what an exact redo loads stays as a resident, and each eviction takes the lowest-value
# resident, value = heat (routed use) + ADAPT_REDO x redo heat (times a redo asked for the expert), both decaying
# over tokens. 0 (unset) keeps the default victims. No load happens outside a redo because of this.
ADAPT_REDO = float(os.environ.get("QWEN38_DS41_ADAPT_REDO", "0") or 0)


def publish_inactive_batch(changes):
    """Retain all upload owners through one CQ0 fence; fail closed as a unit."""
    import ttnn
    from contextlib import ExitStack

    changes = list(changes)
    if not changes:
        return
    if len({id(backend) for backend, _ in changes}) != len(changes):
        raise ValueError("duplicate backend in publication batch")
    mesh = changes[0][0].mesh
    if any(backend.mesh is not mesh for backend, _ in changes):
        raise ValueError("publication batch requires one mesh")
    with ExitStack() as locks:
        for backend, _ in changes:
            lock = getattr(backend, "_lock", None)
            if lock is not None:
                locks.enter_context(lock)
        prepared = [(backend, backend.prepare_inactive_publication(rows)) for backend, rows in changes]
        for backend, state in prepared:
            backend._zero_pending_publication = state
            backend._membership_current = False
        try:
            for backend, state in prepared:
                backend.enqueue_inactive_publication(state)
            ttnn.synchronize_device(mesh, cq_id=0)
            for backend, state in prepared:
                backend.finish_inactive_publication(state)
        except BaseException:
            for backend, state in prepared:
                backend._poisoned = True
                backend._membership_current = False
                # Keep TTNN host tensors reachable when completion is unknown.
                backend._zero_pending_publication = state
            raise
        for backend, _ in prepared:
            del backend._zero_pending_publication


def publish_inactive_rolling(backend, replacements, *, order=False):
    """Publish one completed layer on CQ1, retaining all owners through completion.

    ``order`` waits on the replay queue until the map copy, which was queued after the
    weight write on this same queue, has finished. The CPU map changes after that wait.
    """
    import ttnn

    state = backend.prepare_inactive_publication(replacements, rolling=True)
    backend._zero_pending_publication = state
    try:
        backend.enqueue_inactive_publication(state, cq_id=1)
        if order:
            published = ttnn.record_event(backend.mesh, 1)
            ttnn.wait_for_event(0, published)
        ttnn.synchronize_device(backend.mesh, cq_id=1)
        backend.finish_inactive_publication(state)
    except BaseException:
        backend._poisoned = True
        backend._membership_current = False
        raise
    del backend._zero_pending_publication


class ZeroStallPager:
    # Set by the live trace for the duration of prompt passes when DS41_PROMPT_PAGING=off.
    prompt_paging_paused = False

    def __init__(self, drive, loaders=None, *, cq_id=None, batch_publication=None, publication_mode=None):
        if loaders is None:
            ffns = [block.ffn for block in drive.model.blocks]
            self.backends = [ffn.backend for ffn in ffns]
            self.loaders = [ffn.pager.loader for ffn in ffns]
            self._ages = [dict(getattr(ffn.pager, "_age", {})) for ffn in ffns]
            cq_id = getattr(drive, "zero_stall_pager_queue", 1) if cq_id is None else cq_id
        else:
            self.backends, self.loaders = list(drive), list(loaders)
            self._ages = [{} for _ in self.backends]
            cq_id = 1 if cq_id is None else cq_id
        if cq_id not in (0, 1) or len(self.backends) != len(self.loaders):
            raise ValueError("inactive pager needs matching loaders and queue zero or one")
        if any(getattr(backend, "transfer", "cq") != "cq" for backend in self.backends):
            raise ValueError("inactive pager currently requires CQ expert transfers")
        # Route-history victim is opt-in. Unset, this stays None and _value stays heat.
        # Hidden mode blends feature and route scores, with route-only fallback.
        self._route = None
        evict_mode = env_str("QWEN38_DS41_FID_EVICT", "off")
        if evict_mode == "route":
            from .evict_route import RouteHistory

            self._route = RouteHistory(env_str("QWEN38_DS41_FID_EVICT_MODEL", "") or None)
        elif evict_mode == "hidden":
            from .evict_hidden import HiddenEvict, hidden_weight

            self._route = HiddenEvict(
                env_str("QWEN38_DS41_FID_EVICT_MODEL", "") or None,
                hidden_weight(env_str("QWEN38_DS41_FID_EVICT_HIDDEN_W", "")),
            )
        self.publication_mode = publication_mode or getattr(drive, "zero_stall_publication_mode", "boundary")
        if self.publication_mode not in ("boundary", "rolling"):
            raise ValueError("publication mode must be boundary or rolling")
        if self.publication_mode == "rolling" and cq_id != 1:
            raise ValueError("rolling publication requires queue one")
        self._eligible = set(range(len(self.backends)))
        self._publishing = set()
        # Prompt picks still waiting for a page, per layer.
        self._wanted = [set() for _ in self.backends]
        self._layer_versions = [0] * len(self.backends)
        self._segment = None
        self._token_maps = self._token_versions = None
        self._last_end_published = 0
        self._reservation_wait_ms = self._publication_ms = 0.0
        self.batch_publication = (
            bool(getattr(drive, "zero_stall_batch_publication", False))
            if batch_publication is None
            else bool(batch_publication)
        )
        self.cq_id = cq_id
        self.original_residency = tuple(backend.residency for backend in self.backends)
        self._condition = Condition()
        self._queue, self._ready, self._outstanding = deque(), {}, set()
        # Experts an exact re-pass must keep. Empty during ordinary paging, so victim
        # choice is unchanged. A forced load refuses a round that would evict one.
        self._pinned, self._desired = set(), set()
        self._writing = self._running = self._closing = self._closed = False
        self._poisoned, self._error = False, None
        self.generation = self.loads_completed = self._reported_loads = self._last_end_loads = 0
        self._clock = max((age for ages in self._ages for age in ages.values()), default=0)
        self._heats = [{} for _ in self.backends]
        self._redo_heats = [{} for _ in self.backends]
        # Victim score only. None leaves _value on the admission heat, which is the default ranking.
        self._fast_heats = None
        self._fast_decay = None
        if env_str("QWEN38_DS41_FID_EVICT") == "heat8":
            half_life = env_float("QWEN38_DS41_FID_EVICT_HALF_LIFE", 8.0)
            if not half_life > 0.0:
                half_life = 8.0
            self._fast_decay = 0.5 ** (1.0 / half_life)
            self._fast_heats = [{} for _ in self.backends]
        # Miss loads compare against the coldest resident of one owner. That resident stays
        # coldest until this clock touches it or the owner's map is replaced.
        self._heat_cache = os.environ.get("QWEN38_DS41_HEAT_CACHE") == "1"
        # Token end was allocating a tuple per touched expert and a set per row.
        self._heat_plain = os.environ.get("QWEN38_DS41_HEAT_PLAIN") == "1"
        # off: one heat per pick. gate: heat tracks gate weight. heat8: fast-decay victim score.
        # route, hidden, and adaptive are later victim rules merged alongside these.
        self._fid_evict = env_str("QWEN38_DS41_FID_EVICT", "off")
        if self._fid_evict not in ("off", "gate", "heat8", "route", "hidden", "adaptive"):
            raise ValueError(
                "QWEN38_DS41_FID_EVICT must be off, gate, heat8, route, hidden or adaptive, not %r"
                % (self._fid_evict,)
            )
        self._decay = None
        if os.environ.get("QWEN38_DS41_HEAT_TABLE") == "1":
            self._decay = tuple(HEAT_DECAY ** step for step in range(HEAT_TABLE_STEPS))
        self._cold = {}
        # Victim half-life tuner. Unset (and every value other than "adaptive") leaves
        # _value on the served heat. The env is read here, not at import.
        self._fid_adaptive = False
        self._fid_adapt = None
        self._fid_half_lives = None
        self._fid_window = None
        if self._fid_evict == "adaptive":
            self._fid_half_lives = parse_half_lives(env_str("QWEN38_DS41_FID_EVICT_HLS", ""))
            self._fid_window = parse_window(env_str("QWEN38_DS41_FID_EVICT_WINDOW", ""))
        # Region writes hold the GIL and the second queue. A replay pauses them; the gap after it runs them.
        self.replay_gap = os.environ.get("QWEN38_DS41_PAGER_GAP") == "1"
        # The gap's write overlaps the replay. Order keeps that overlap, but the device write starts
        # only once the replay queue is idle, and the route map changes only after a replay-queue wait.
        self.order_gap = self.replay_gap and os.environ.get("QWEN38_DS41_PAGER_ORDER") == "1"
        # Spare keeps the device write in the gap, into the unpublished landing slot. The route map
        # is copied after that write, and the next pass waits on the copy's queue event. Order wins.
        self.spare_gap = self.replay_gap and os.environ.get("QWEN38_DS41_PAGER_SPARE") == "1" and not self.order_gap
        self._writes_held = False
        self._ordered_prepare = False
        self._ordered_layers = []
        self._ordered_meta = {}
        self._write_events = {}
        self._spare_event = None
        for layer, backend in enumerate(self.backends):
            for owner in backend.residency:
                by_age = sorted(
                    (expert for expert in owner if expert is not None),
                    key=lambda expert: (self._ages[layer].get(expert, 0), expert),
                )
                for index, expert in enumerate(by_age):
                    score = (index + 1) / 8.0
                    stamped = [score, self._clock] if self._heat_plain else (score, self._clock)
                    self._heats[layer][expert] = stamped
                    if self._fast_heats is not None:
                        self._fast_heats[layer][expert] = [score, self._clock] if self._heat_plain else (score, self._clock)
        self.last_stats = {}
        self._published_total = self._enqueued_total = self._substitutions_total = self._discarded_ready = 0
        # Read here, not at import. Empty unless FID_PIN_SINKS or FID_PIN is set,
        # and then every later victim choice treats these experts as kept.
        ordered_pins = resolved_pins()
        self._fid_pin_order = ordered_pins
        self._fid_pins = set(ordered_pins)
        self._fid_pin_layers = [set() for _ in self.backends]
        for layer, expert in ordered_pins:
            if 0 <= layer < len(self.backends):
                self._fid_pin_layers[layer].add(expert)
        plans = []
        for layer, backend in enumerate(self.backends):
            slots = []
            for owner_index, owner in enumerate(backend.residency):
                slots.append(self._landing_slot(layer, owner_index, owner))
            active = sum(expert is not None for owner in backend.residency for expert in owner)
            active -= sum(backend.residency[owner][slot] is not None for owner, slot in enumerate(slots))
            if active < 6 or getattr(backend, "_native_residency_owner", None) is not None:
                raise ValueError("zero-stall requires six active experts and no native attachment")
            plans.append(slots)
        touched = []
        try:
            for backend, slots in zip(self.backends, plans):
                touched.append(backend)
                backend.configure_inactive_slots(slots)
        except BaseException:
            # No raw page writes or worker exist yet. Retain the drive owners,
            # poison publication state and remove orphaned pager ownership.
            for backend in touched:
                backend._poisoned = True
                backend._zero_token_running = False
                if hasattr(backend, "_zero_inactive_slots"):
                    del backend._zero_inactive_slots
                getattr(backend, "_zero_staged", {}).clear()
            raise
        self._maps = [backend.residency for backend in self.backends]
        self._active_sets = [self._experts(mapping) for mapping in self._maps]
        self._token_active = [None] * len(self.backends)
        self._maximum_active = max(len(owner) - 1 for mapping in self._maps for owner in mapping)
        if self._heat_cache:
            global _HEAT_CACHE_LOGGED
            if not _HEAT_CACHE_LOGGED:
                print('{"event": "heat_cache"}', flush=True)
                _HEAT_CACHE_LOGGED = True
        if self._decay is not None:
            global _HEAT_TABLE_LOGGED
            if not _HEAT_TABLE_LOGGED:
                print('{"event": "heat_table", "steps": %d}' % len(self._decay), flush=True)
                _HEAT_TABLE_LOGGED = True
        if self._heat_plain:
            global _HEAT_PLAIN_LOGGED
            if not _HEAT_PLAIN_LOGGED:
                print('{"event": "heat_plain"}', flush=True)
                _HEAT_PLAIN_LOGGED = True
        if self.replay_gap:
            global _PAGER_GAP_LOGGED
            if not _PAGER_GAP_LOGGED:
                print('{"event": "pager_gap", "window": "host"}', flush=True)
                _PAGER_GAP_LOGGED = True
        if self.order_gap:
            global _PAGER_ORDER_LOGGED
            if not _PAGER_ORDER_LOGGED:
                print('{"event": "pager_order"}', flush=True)
                _PAGER_ORDER_LOGGED = True
        if self.spare_gap:
            global _PAGER_SPARE_LOGGED
            if not _PAGER_SPARE_LOGGED:
                print('{"event": "pager_spare"}', flush=True)
                _PAGER_SPARE_LOGGED = True
        if self._fid_evict != "off":
            global _FID_EVICT_LOGGED
            if not _FID_EVICT_LOGGED:
                if self._fid_evict == "hidden":
                    fallback = 1 if getattr(self._route, "fallback", False) else 0
                    print(
                        '{"event": "fid_evict", "mode": "hidden", "fallback": %d}' % fallback,
                        flush=True,
                    )
                else:
                    print('{"event": "fid_evict", "mode": "%s"}' % self._fid_evict, flush=True)
                _FID_EVICT_LOGGED = True
        for backend in self.backends:
            backend._zero_segment_active = False
            backend._zero_rolling_publication = False
        # Heavy-miss priority is off unless the flag or a later escalation window forces it.
        # Read here, not at import, so a test can patch the environment before construction.
        self._fid_priority = env_on("QWEN38_DS41_FID_PRIORITY")
        self._fid_min_gate = env_float("QWEN38_DS41_FID_MIN_GATE", 0.25)
        self._fid_cand = [dict() for _ in self.backends]
        self._fid_prio = {}
        self._fid_hot = set()
        self._fid_age = {}
        self.fid_force_priority = False
        # Idle prefetch copies only when no demand is queued. Unset (and every
        # value other than "idle") leaves the worker on the default wait.
        self._fid_prefetch = env_str("QWEN38_DS41_FID_PREFETCH", "off") == "idle"
        self._prefetch_budget = env_int("QWEN38_DS41_FID_PREFETCH_BUDGET", 2)
        if self._prefetch_budget < 0:
            self._prefetch_budget = 0
        self._prefetch_used = 0
        self._prefetch_staged = {}
        self._used_last = [set() for _ in self.backends]
        self._history = HistoryAhead(len(self.backends)) if self._fid_prefetch else None
        if self._fid_prefetch:
            global _FID_PREFETCH_LOGGED
            if not _FID_PREFETCH_LOGGED:
                print('{"event": "fid_prefetch", "mode": "idle"}', flush=True)
                _FID_PREFETCH_LOGGED = True
        if self._fid_half_lives is not None:
            self._fid_adapt = AdaptiveEvict.from_pager(self, self._fid_half_lives, self._fid_window)
            self._fid_adaptive = True
        # Picks for the layer being touched, applied together at choose. One call
        # per expert does not fit in the host budget.
        self._fid_batch = None
        self._worker = Thread(target=self._work, name="inactive-expert-loader", daemon=False)
        self._worker.start()
        # Pins are not loaded here. Rolling publication is refused until
        # enable_zero_stall attaches a resident-only bias controller, which
        # happens after this constructor returns. install_fid_pins runs then.

    def install_fid_pins(self):
        """Load missing pins once deferred publication is legal.

        No-op when no pin switch is set, and when every in-range pin is already
        in the seed: no loader call and no publication. A rolling or batched
        publication before the resident-only controller exists is the startup
        crash, so that case raises before any weight write. Call this after
        ``enable_zero_stall`` and before the first prompt pass reserves the map.
        """
        if not self._fid_pins:
            return
        if self.publication_mode == "rolling" or self.batch_publication:
            for backend in self.backends:
                controller = getattr(backend, "residency_bias", None)
                if controller is None or not getattr(controller, "resident_only", False):
                    raise RuntimeError("deferred publication requires resident-only bias controller")
        try:
            self._install_fid_pins()
        except BaseException:
            self._closing = True
            with self._condition:
                self._condition.notify_all()
            self._worker.join(timeout=5)
            raise

    @property
    def poisoned(self):
        return self._poisoned or any(getattr(backend, "_poisoned", False) for backend in self.backends)

    @property
    def busy(self):
        with self._condition:
            return bool(self._queue or self._writing or self._running)

    def _healthy(self):
        if self.poisoned or self._closing or self._closed:
            raise RuntimeError("inactive pager is poisoned or closed") from self._error

    @staticmethod
    def _experts(mapping):
        return {expert for owner in mapping for expert in owner if expert is not None}

    def _fid_kept(self, layer, expert):
        """True for an expert the pin switches must not evict. Empty when they are off."""
        return (layer, expert) in self._fid_pins

    def _landing_slot(self, layer, owner_index, owner):
        """One inactive seat. A pin that is already in the seed is not that seat.

        With no pins this is the first empty slot, or the oldest expert. That is
        the choice the pager made before the pin switches existed.
        """
        empty = next((slot for slot, expert in enumerate(owner) if expert is None), None)
        if empty is not None:
            return empty
        rank = lambda slot: (self._ages[layer].get(owner[slot], 0), slot)
        choice = min(range(len(owner)), key=rank)
        if not self._fid_pins or (layer, owner[choice]) not in self._fid_pins:
            return choice
        rest = [slot for slot in range(len(owner)) if (layer, owner[slot]) not in self._fid_pins]
        if not rest:
            raise ValueError("layer %d owner %d has no unpinned landing slot" % (layer, owner_index))
        return min(rest, key=rank)

    def _install_fid_pins(self):
        """Make every in-range pin resident before the caller returns.

        ``LiveDecodeTrace._activate_zero`` calls ``install_fid_pins`` after
        ``enable_zero_stall`` and before capture, so the first prompt pass,
        including the BOS row, reserves this map. A pin already in the seed stays
        there. One the seed left out is loaded on its owner (``expert // 96``)
        through the forced-residency path, ahead of heat. A pin that still cannot
        land raises: a later pass must not slice it.
        """
        missing = [
            (layer, expert)
            for layer, expert in self._fid_pin_order
            if layer < len(self._active_sets) and expert not in self._active_sets[layer]
        ]
        if not missing:
            return
        _loaded, absent = self.force_resident(missing, seconds=30.0)
        if absent:
            raise RuntimeError("pinned experts were not resident before the first pass: %s" % (absent,))
        with self._condition:
            self._shield_loaded_pins(missing)

    def _shield_loaded_pins(self, loaded):
        """A pin just loaded has no heat. Give it the owner's hottest heat.

        Admission compares a miss with the coldest resident. A zero-heat pin
        would be that resident and open the gate. Seeded pins already have heat
        and are not in ``loaded``.
        """
        for layer, expert in loaded:
            if expert not in self._active_sets[layer]:
                continue
            owner = expert // 96
            others = [
                self._heat(layer, resident)
                for resident in self._maps[layer][owner]
                if resident is not None and resident != expert
            ]
            if not others:
                continue
            floor = max(others)
            if self._heat(layer, expert) < floor:
                self._heats[layer][expert] = [floor, self._clock] if self._heat_plain else (floor, self._clock)
            if self._fast_heats is not None and self._fast_heat(layer, expert) < floor:
                if self._heat_plain:
                    entry = self._fast_heats[layer].get(expert)
                    if entry is None:
                        self._fast_heats[layer][expert] = [floor, self._clock]
                    else:
                        entry[0] = floor
                        entry[1] = self._clock
                else:
                    self._fast_heats[layer][expert] = (floor, self._clock)
            self._forget_cold(layer)

    def _note_pin_rows(self, layer, trues, selections, *, prompt):
        """Count pinned picks that ran resident versus as a slice. Once per row."""
        pins = self._fid_pin_layers[layer]
        full = sliced = 0
        for true, selected in zip(trues, selections):
            chosen = set(selected)
            seen = set()
            for expert in true:
                if expert in seen or expert not in pins:
                    continue
                seen.add(expert)
                if expert in chosen:
                    full += 1
                else:
                    sliced += 1
        if prompt:
            fields = {}
            if full:
                fields["pin_prompt_full"] = full
            if sliced:
                fields["pin_prompt_slice"] = sliced
        else:
            fields = {}
            if full:
                fields["pin_full"] = full
            if sliced:
                fields["pin_slice"] = sliced
        if fields:
            COUNTERS.add(**fields)

    def _store_map(self, layer, mapping):
        """Keep the resident set with the map. Token end was rebuilding it."""
        self._maps[layer] = mapping
        self._active_sets[layer] = self._experts(mapping)

    def _heat(self, layer, expert):
        entry = self._heats[layer].get(expert)
        if entry is None:
            return 0.0
        delta = self._clock - entry[1]
        table = self._decay
        if table is not None and type(delta) is int and 0 <= delta < len(table):
            factor = table[delta]
        else:
            factor = HEAT_DECAY ** delta
        return entry[0] * factor

    def _touch_plain(self, layer, expert, amount=1.0):
        """Same heat as ``_touch`` without a new tuple. Entries are lists."""
        heats = self._heats[layer]
        entry = heats.get(expert)
        clock = self._clock
        if entry is None:
            before = 0.0
            heats[expert] = [amount, clock]
        else:
            before = entry[0] * HEAT_DECAY ** (clock - entry[1])
            entry[0] = before + amount
            entry[1] = clock
        self._touch_fast(layer, expert)
        if self._heat_cache:
            owner = expert // 96
            hit = self._cold.get((layer, owner))
            if hit is not None and hit[0] == clock and expert in self._maps[layer][owner] and before <= hit[1]:
                self._cold.pop((layer, owner), None)
        self._observe_adapt(layer, expert)

    def _touch(self, layer, expert, amount=1.0):
        if self._heat_plain:
            self._touch_plain(layer, expert, amount)
            return
        before = self._heat(layer, expert)
        self._heats[layer][expert] = (before + amount, self._clock)
        self._touch_fast(layer, expert)
        if self._heat_cache:
            owner = expert // 96
            hit = self._cold.get((layer, owner))
            # Heating any other resident leaves the coldest one in place.
            if hit is not None and hit[0] == self._clock and expert in self._maps[layer][owner] and before <= hit[1]:
                self._cold.pop((layer, owner), None)
        self._observe_adapt(layer, expert)

    def _observe_adapt(self, layer, expert):
        if not self._fid_adaptive:
            return
        clock = self._clock
        batch = self._fid_batch
        if batch is None or batch[0] != layer or batch[1] != clock:
            if batch is not None:
                self._fid_adapt.observe_many(batch[0], batch[2], batch[1])
            self._fid_batch = [layer, clock, [expert]]
            return
        batch[2].append(expert)

    def _fid_choose(self, layer):
        if not self._fid_adaptive:
            return
        batch = self._fid_batch
        if batch is not None:
            self._fid_adapt.observe_many(batch[0], batch[2], batch[1])
            self._fid_batch = None
        self._fid_adapt.choose(layer, self._clock)

    def _forget_cold(self, layer):
        if not self._heat_cache or not self._cold:
            return
        for key in [key for key in self._cold if key[0] == layer]:
            self._cold.pop(key, None)

    def _coldest_resident(self, layer, owner):
        key = (layer, owner)
        hit = self._cold.get(key)
        if hit is not None and hit[0] == self._clock:
            return hit[1]
        residents = (resident for resident in self._maps[layer][owner] if resident is not None)
        coldest = min((self._heat(layer, resident) for resident in residents), default=-ADMISSION_MARGIN)
        self._cold[key] = (self._clock, coldest)
        return coldest

    def _fast_heat(self, layer, expert):
        entry = self._fast_heats[layer].get(expert)
        if entry is None:
            return 0.0
        return entry[0] * self._fast_decay ** (self._clock - entry[1])

    def _touch_fast(self, layer, expert):
        """One pick on the victim score. Same lazy decay as ``_touch``, shorter half-life."""
        if self._fast_heats is None:
            return
        table = self._fast_heats[layer]
        entry = table.get(expert)
        clock = self._clock
        before = 0.0 if entry is None else entry[0] * self._fast_decay ** (clock - entry[1])
        stored = before + 1.0
        if self._heat_plain:
            if entry is None:
                table[expert] = [stored, clock]
            else:
                entry[0] = stored
                entry[1] = clock
            return
        table[expert] = (stored, clock)

    def _value(self, layer, expert):
        """What a resident is worth keeping: routed use, plus redo demand when redo-aware residency is on.

        ``QWEN38_DS41_FID_EVICT=route`` replaces that with the route model's
        predicted next-use score. ``hidden`` uses the blend probability, or the
        route score when the blend file is missing. ``adaptive`` uses the chosen half-life's heat,
        then ``heat8`` the fast-decay heat, otherwise the 200-token heat.
        Lower is evicted sooner. Admission stays on the 200-token heat.
        """
        if self._route is not None:
            return self._route.victim_score(layer, expert)
        if self._fid_adaptive:
            heat = self._fid_adapt.victim_heat(layer, expert, self._clock)
        elif self._fast_heats is not None:
            heat = self._fast_heat(layer, expert)
        else:
            heat = self._heat(layer, expert)
        if not ADAPT_REDO:
            return heat
        entry = self._redo_heats[layer].get(expert)
        return heat if entry is None else heat + ADAPT_REDO * entry[0] * HEAT_DECAY ** (self._clock - entry[1])

    def _note_redo_demand(self, ordered):
        """Each expert a redo asked for gains one unit of redo heat at this token."""
        if not ADAPT_REDO:
            return
        if not hasattr(self, "_redo_heats"):
            self._redo_heats = [{} for _ in self.backends]
        clock = self._clock
        for layer, expert in ordered:
            heats = self._redo_heats[layer]
            entry = heats.get(expert)
            before = 0.0 if entry is None else entry[0] * HEAT_DECAY ** (clock - entry[1])
            heats[expert] = (before + 1.0, clock)

    def _worth_loading(self, layer, expert):
        if DECODE_PAGER_OFF:
            return False
        owner = expert // 96
        if self._heat_cache:
            coldest = self._coldest_resident(layer, owner)
        else:
            residents = (resident for resident in self._maps[layer][owner] if resident is not None)
            coldest = min((self._heat(layer, resident) for resident in residents), default=-ADMISSION_MARGIN)
        return self._heat(layer, expert) > coldest + ADMISSION_MARGIN

    def _replacements(self, layer, completed):
        backend = self.backends[layer]
        replacements = []
        for owner, landing, expert in completed:
            candidates = [slot for slot in range(len(backend.slot_ids[owner])) if slot != landing]

            def retention(slot):
                resident = backend.slot_ids[owner][slot]
                if resident is None:
                    # An empty seat still beats every resident. Route scores are
                    # negative distances, so the flag-off sentinel of -1 would not.
                    if self._route is None:
                        return (-1.0, 0, slot)
                    return (-1.0e300, 0, slot)
                if (layer, resident) in self._pinned or self._fid_kept(layer, resident):
                    return (float("inf"), float("inf"), slot)
                return (self._value(layer, resident), self._ages[layer].get(resident, 0), slot)

            victim = min(candidates, key=retention)
            resident = backend.slot_ids[owner][victim]
            if resident is not None and ((layer, resident) in self._pinned or self._fid_kept(layer, resident)):
                raise RuntimeError(f"forced load on layer {layer} owner {owner} has no unpinned victim")
            if resident is not None and getattr(self._route, "blend_active", False) and stats_enabled():
                COUNTERS.add(evict_hidden_victims=1)
            replacements.append((owner, landing, expert, victim))
        return replacements

    def hold_writes(self, held):
        """Stop new expert writes. An in-flight write finishes; the next one waits."""
        with self._condition:
            self._writes_held = bool(held)
            self._condition.notify_all()

    def open_ordered_prepare(self):
        """Pack expert bytes while the replay queue is busy. Do not write the card yet."""
        with self._condition:
            self._healthy()
            self._ordered_prepare = True
            self._writes_held = False
            self._condition.notify_all()

    def flush_ordered_writes(self, *, reopen=False):
        """Queue every packed write. The replay queue is idle. Record one event per layer; do not wait."""
        import ttnn

        with self._condition:
            self._healthy()
            self._ordered_prepare = False
            self._writes_held = True
            self._condition.notify_all()
            self._condition.wait_for(lambda: not self._writing or self._poisoned)
            self._healthy()
            layers = list(self._ordered_layers)
            self._ordered_layers.clear()
            meta = {layer: self._ordered_meta.pop(layer) for layer in layers}
        for layer in layers:
            backend = self.backends[layer]
            try:
                backend.submit_ordered_inactive(cq_id=self.cq_id)
                if self.publication_mode != "rolling":
                    # Boundary publication has no replay-queue wait. The host sync is that wait.
                    ttnn.synchronize_device(backend.mesh, cq_id=self.cq_id)
                event = ttnn.record_event(backend.mesh, 1)
            except BaseException as error:
                with self._condition:
                    self._poisoned, self._error = True, error
                    self._condition.notify_all()
                raise
            with self._condition:
                self._write_events[layer] = event
                self._ready[layer] = meta[layer]
                self.loads_completed += len(meta[layer])
                self._condition.notify_all()
        if reopen:
            self.open_ordered_prepare()

    def fence_ordered(self, layers):
        """Make the replay queue wait for pending weight writes to these layers, and no others."""
        import ttnn

        pending = []
        with self._condition:
            for layer in layers:
                event = self._write_events.pop(layer, None)
                if event is not None:
                    pending.append(event)
        for event in pending:
            ttnn.wait_for_event(0, event)

    def fence_spare(self):
        """Wait on the replay queue for the latest spare map copy. One event covers every layer."""
        import ttnn

        with self._condition:
            event = self._spare_event
            self._spare_event = None
        if event is not None:
            ttnn.wait_for_event(0, event)

    def _ready_publication(self):
        if self.publication_mode != "rolling" or self._closing:
            return None
        return next((layer for layer in self._ready if layer in self._eligible), None)

    def _publish_allowed(self):
        """A finished segment may publish between passes even while the gap is holding new writes.

        The prepare window is the replay itself. The route map stays put until that window closes,
        including when the write hold is down so payloads can be packed.
        """
        if self._ready_publication() is None or self._ordered_prepare:
            return False
        if not self._writes_held:
            return True
        # Order and spare both publish between passes while new writes are held.
        return self.order_gap or self.spare_gap

    def _worker_ready(self):
        if self._closing or self._poisoned:
            return True
        if self._publish_allowed():
            return True
        if self._writes_held or not self._queue:
            # Off: this is False, the same answer as before. On: wake when a
            # prefetch page can be copied without a demand waiting.
            return self._prefetch_ready_to_issue()
        if self.cq_id == 0 and self._running:
            return False
        return True

    def _prefetch_ready_to_issue(self):
        """True when one idle page may be copied without passing a demand."""
        if (
            not self._fid_prefetch
            or DECODE_PAGER_OFF
            or self._prefetch_used >= self._prefetch_budget
            or self._writes_held
            or self._ordered_prepare
            or self._queue
            or self._writing
            or self._outstanding
            or self._ready
            or self._publishing
        ):
            return False
        if self.cq_id == 0 and self._running:
            return False
        return has_idle()

    def _prefetch_protected(self, layer, resident):
        """A prefetch must not evict a pin or a page used on the last token."""
        if resident is None:
            return False
        if (layer, resident) in self._pinned or self._fid_kept(layer, resident):
            return True
        if 0 <= layer < len(self._used_last) and resident in self._used_last[layer]:
            return True
        return False

    def _prefetch_victim(self, layer, owner, landing):
        """Lowest-value resident that a speculative copy is allowed to replace.

        An empty seat wins. None means every seat is pinned or was used last step,
        and the copy must not be installed.
        """
        backend = self.backends[layer]
        best = None
        for slot, resident in enumerate(backend.slot_ids[owner]):
            if slot == landing or self._prefetch_protected(layer, resident):
                continue
            if resident is None:
                key = (-1.0e300, 0, slot)
            else:
                key = (self._value(layer, resident), self._ages[layer].get(resident, 0), slot)
            if best is None or key < best[0]:
                best = (key, slot, resident)
        if best is None:
            return None
        return best[1], best[2]

    def _prefetch_can_copy(self, layer, expert):
        if type(layer) is not int or type(expert) is not int:
            return False
        if not 0 <= layer < len(self.backends) or not 0 <= expert < 384:
            return False
        if expert in self._active_sets[layer]:
            return False
        owner = expert // 96
        backend = self.backends[layer]
        if owner < 0 or owner >= len(backend.slot_ids):
            return False
        if owner in self._prefetch_staged.get(layer, ()):
            return False
        slot = backend._zero_inactive_slots[owner]
        if backend.slot_ids[owner][slot] is not None or backend._zero_staged.get(owner) is not None:
            return False
        return self._prefetch_victim(layer, owner, slot) is not None

    def _claim_prefetch_locked(self):
        """Pop one idle page and reserve its budget. Caller holds ``_condition``.

        Returns ``(layer, owner, slot, expert)`` or None. A page that cannot be
        installed without evicting a protected resident is counted wasted and
        is not copied. Copies already in ``stage_inactive`` cannot be cancelled,
        so the worker claims one page and looks at the demand queue again
        before claiming the next.
        """
        if not self._prefetch_ready_to_issue():
            return None
        pages = drain_idle(1)
        if not pages:
            return None
        self._prefetch_used += 1
        layer, expert = pages[0]
        if not self._prefetch_can_copy(layer, expert):
            note_wasted(layer, expert)
            return None
        owner = expert // 96
        slot = self.backends[layer]._zero_inactive_slots[owner]
        return (layer, owner, slot, expert)

    def _prefetch_conflicts(self, layer, owner, expert):
        """True when a queued or ready demand needs this owner's landing slot."""

        def clashes(requests):
            for want_owner, wanted in requests:
                if want_owner == owner and wanted != expert:
                    return True
            return False

        for queued, requests in self._queue:
            if queued == layer and clashes(requests):
                return True
        ready = self._ready.get(layer)
        if ready is not None and clashes((want_owner, wanted) for want_owner, _slot, wanted in ready):
            return True
        return False

    def _copy_prefetch(self, backend, job):
        """Write one prefetch into the landing slot. Do not publish it here."""
        layer, owner, slot, expert = job
        backend.stage_inactive([(owner, slot, expert, self.loaders[layer](expert))], cq_id=self.cq_id)
        with self._condition:
            if self._poisoned:
                return
            # One copy cannot be cancelled. If a demand now wants this owner for
            # a different expert, drop the bytes so that demand can stage. A
            # demand for this same expert reuses the bytes and does not copy again.
            if self._prefetch_conflicts(layer, owner, expert):
                staged = backend._zero_staged.get(owner)
                if staged == (slot, expert):
                    del backend._zero_staged[owner]
                note_wasted(layer, expert)
                return
            self._prefetch_staged.setdefault(layer, {})[owner] = (slot, expert)
            note_installed(layer, expert)

    def _take_prefetch_assignments(self, layer, backend, requests):
        """Reuse a staged prefetch that is the demanded expert. Drop any other."""
        staged = self._prefetch_staged.get(layer, {})
        fresh = []
        reused = []
        for owner, expert in requests:
            slot = backend._zero_inactive_slots[owner]
            found = staged.get(owner)
            if found == (slot, expert):
                staged.pop(owner, None)
                note_demand(layer, expert)
                reused.append((owner, slot, expert))
                continue
            if found is not None:
                staged.pop(owner, None)
                if backend._zero_staged.get(owner) == found:
                    del backend._zero_staged[owner]
                note_evicted(layer, found[1])
            fresh.append((owner, slot, expert, self.loaders[layer](expert)))
        if not staged:
            self._prefetch_staged.pop(layer, None)
        return fresh, reused

    def _publish_prefetch_staged(self):
        """Install staged prefetch pages. Caller holds ``_condition`` and no token is running.

        A page with no legal victim is discarded. Pins and last-step residents stay.
        """
        if not self._prefetch_staged:
            return 0
        published = 0
        for layer, owners in list(self._prefetch_staged.items()):
            if layer in self._ready or layer in self._outstanding:
                continue
            backend = self.backends[layer]
            rows = []
            victims = []
            for owner, (slot, expert) in list(owners.items()):
                staged = backend._zero_staged.get(owner)
                if staged != (slot, expert) or slot != backend._zero_inactive_slots[owner]:
                    owners.pop(owner, None)
                    note_wasted(layer, expert)
                    continue
                victim = self._prefetch_victim(layer, owner, slot)
                if victim is None:
                    owners.pop(owner, None)
                    del backend._zero_staged[owner]
                    note_wasted(layer, expert)
                    continue
                victim_slot, resident = victim
                rows.append((owner, slot, expert, victim_slot))
                victims.append(resident)
            if not rows:
                if not owners:
                    self._prefetch_staged.pop(layer, None)
                continue
            if self.batch_publication:
                publish_inactive_batch([(backend, rows)])
            else:
                backend.commit_inactive(rows)
            for resident in victims:
                if resident is not None:
                    note_evicted(layer, resident)
            self._store_map(layer, backend.residency)
            self._forget_cold(layer)
            self._layer_versions[layer] += 1
            published += len(rows)
            self._prefetch_staged.pop(layer, None)
        self._published_total += published
        return published

    def _discard_prefetch_staged(self):
        for layer, owners in list(self._prefetch_staged.items()):
            for _owner, (_slot, expert) in owners.items():
                note_evicted(layer, expert)
        self._prefetch_staged.clear()

    def _demanded_experts(self, layer):
        found = set()
        for queued, requests in self._queue:
            if queued != layer:
                continue
            for _owner, expert in requests:
                found.add(expert)
        for _owner, _slot, expert in self._ready.get(layer, ()):
            found.add(expert)
        for _owner, (_slot, expert) in self._prefetch_staged.get(layer, {}).items():
            found.add(expert)
        return found

    def _prefetch_after_token(self, true_rows, selected_rows):
        """Record this token and queue recent non-resident experts. Off mode returns."""
        if not self._fid_prefetch or self._history is None or DECODE_PAGER_OFF:
            return
        layers = len(self.backends)
        self._used_last = [set() for _ in range(layers)]
        for layer in range(min(layers, len(selected_rows))):
            for row in selected_rows[layer]:
                self._used_last[layer].update(int(expert) for expert in row)
        for layer in range(min(layers, len(true_rows))):
            for row in true_rows[layer]:
                for expert in row:
                    note_demand(layer, int(expert))
        note_step()
        self._prefetch_used = 0
        ranked = []
        for target in range(layers):
            skip = set(self._active_sets[target]) | self._demanded_experts(target)
            # History at the target is what layer L = target-k would have named
            # for L+k. Layer 0 has no predecessor, so every layer is read here.
            for expert, priority in self._history.predict_layer(target, skip, limit=6):
                ranked.append((priority + (layers - target) * 1.0e-4, target, expert))
        ranked.sort(reverse=True)
        seen = set()
        for priority, target, expert in ranked:
            if (target, expert) in seen:
                continue
            seen.add((target, expert))
            enqueue_idle(target, [expert], "history", priority)
        for layer in range(min(layers, len(true_rows))):
            for row in true_rows[layer]:
                self._history.observe(layer, row)

    def offer_router(self, predictions):
        """Queue non-resident router-ahead ids. Returns how many were newly accepted.

        Called once per token from the route readback, before history is recorded.
        Priority is above history. Off mode, including router without idle, accepts
        nothing. Residents and experts already demanded this token are skipped.
        """
        if not router_prefetch_enabled() or not predictions:
            return 0
        accepted = 0
        with self._condition:
            self._healthy()
            for target, ids in predictions:
                try:
                    target = int(target)
                except (TypeError, ValueError):
                    continue
                if target < 0 or target >= len(self.backends):
                    continue
                skip = set(self._active_sets[target]) | self._demanded_experts(target)
                fresh = fresh_router_ids(ids, skip)
                if fresh:
                    accepted += enqueue_idle(target, fresh, "router", ROUTER_PRIORITY)
            if accepted:
                self._condition.notify_all()
        return accepted

    def _work(self):
        if os.environ.get("QWEN38_DS41_HOST_ROLES") == "1":
            from .host_roles import pin_current

            try:
                pin_current("pager")
            except BaseException as error:
                with self._condition:
                    self._poisoned, self._error = True, error
                    self._queue.clear()
                    self._ordered_layers.clear()
                    self._ordered_meta.clear()
                    self._condition.notify_all()
                return
        while True:
            with self._condition:
                # The idle switch polls so an enqueue from outside the pager is
                # noticed without a demand. Off mode waits exactly as before.
                if self._fid_prefetch:
                    self._condition.wait_for(self._worker_ready, timeout=0.05)
                else:
                    self._condition.wait_for(self._worker_ready)
                if self._poisoned or (self._closing and not self._queue):
                    return
                prepare_only = False
                publication = self._publish_allowed()
                prefetch_job = None
                if publication:
                    layer = self._ready_publication()
                    replacements = self._replacements(layer, self._ready[layer])
                    self._publishing.add(layer)
                    self.backends[layer]._zero_rolling_publication = True
                elif self._queue:
                    layer, requests = self._queue.popleft()
                    prepare_only = self.order_gap and self._ordered_prepare
                elif self._fid_prefetch:
                    prefetch_job = self._claim_prefetch_locked()
                    if prefetch_job is None:
                        continue
                    layer = prefetch_job[0]
                else:
                    continue
                self._writing = True
            pinned = None
            try:
                if os.environ.get("QWEN38_DS41_HOST_ROLES_DECODE") == "1" and os.environ.get("QWEN38_DS41_HOST_ROLES") != "1":
                    from .host_roles import pager_pin_if_decode

                    pinned = pager_pin_if_decode()
                backend = self.backends[layer]
                if prefetch_job is not None:
                    self._copy_prefetch(backend, prefetch_job)
                elif publication:
                    evicted = None
                    if self._fid_prefetch:
                        evicted = [
                            backend.slot_ids[owner][victim]
                            for owner, _landing, _expert, victim in replacements
                        ]
                    started = perf_counter()
                    publish_inactive_rolling(backend, replacements, order=self.order_gap)
                    # The map copy is already on CQ1, behind the weight write. A later event on
                    # that queue covers every layer published while this window is open.
                    spare_event = None
                    if self.spare_gap:
                        import ttnn

                        spare_event = ttnn.record_event(backend.mesh, 1)
                    with self._condition:
                        if spare_event is not None:
                            self._spare_event = spare_event
                        self._store_map(layer, backend.residency)
                        self._forget_cold(layer)
                        self._layer_versions[layer] += 1
                        self._published_total += len(replacements)
                        self._publication_ms += (perf_counter() - started) * 1000
                        del self._ready[layer]
                        self._outstanding.remove(layer)
                        self._fid_hot.discard(layer)
                        if evicted:
                            for resident in evicted:
                                if resident is not None:
                                    note_evicted(layer, resident)
                else:
                    reused = []
                    if self._fid_prefetch and layer in self._prefetch_staged and not prepare_only:
                        assignments, reused = self._take_prefetch_assignments(layer, backend, requests)
                    else:
                        assignments = [
                            (owner, backend._zero_inactive_slots[owner], expert, self.loaders[layer](expert))
                            for owner, expert in requests
                        ]
                    if prepare_only:
                        backend.stage_inactive(assignments, cq_id=self.cq_id, submit=False)
                        with self._condition:
                            self._ordered_meta[layer] = [
                                (owner, slot, expert) for owner, slot, expert, _ in assignments
                            ]
                            self._ordered_layers.append(layer)
                    else:
                        if assignments:
                            backend.stage_inactive(assignments, cq_id=self.cq_id)
                        with self._condition:
                            ready = [(owner, slot, expert) for owner, slot, expert, _ in assignments]
                            ready.extend(reused)
                            self._ready[layer] = ready
                            self.loads_completed += len(assignments)
            except BaseException as error:
                with self._condition:
                    self._poisoned, self._error = True, error
                    self._queue.clear()
                    self._ordered_layers.clear()
                    self._ordered_meta.clear()
            finally:
                if pinned is not None:
                    from .host_roles import restore_affinity

                    restore_affinity(pinned)
                with self._condition:
                    if publication:
                        self._publishing.discard(layer)
                        if not self._poisoned:
                            self.backends[layer]._zero_rolling_publication = False
                    self._writing = False
                    self._condition.notify_all()
            if self._poisoned:
                return

    def reserve_segment(self, touched_layers, *, body_layers):
        """Exclude every queued/running layer before dispatch; retain body versions."""
        started = perf_counter()
        with self._condition:
            self._healthy()
            touched, bodies = frozenset(touched_layers), frozenset(body_layers)
            if (
                self.publication_mode != "rolling"
                or not self._running
                or self._segment is not None
                or not touched
                or not bodies <= touched
                or any(type(layer) is not int or not 0 <= layer < len(self.backends) for layer in touched)
            ):
                raise RuntimeError("invalid rolling segment reservation")
            self._eligible.difference_update(touched)
            self._condition.wait_for(lambda: not self._publishing.intersection(touched) or self.poisoned)
            self._healthy()
            if any(self._token_maps[layer] is not None for layer in bodies):
                raise RuntimeError("layer body already reserved this token")
            ticket = object()
            self._segment = (ticket, touched, bodies)
            for layer in touched:
                self.backends[layer]._zero_segment_active = True
            for layer in bodies:
                self._token_maps[layer] = self._maps[layer]
                self._token_active[layer] = self._active_sets[layer]
                self._token_versions[layer] = self._layer_versions[layer]
            self._reservation_wait_ms += (perf_counter() - started) * 1000
            return ticket

    def complete_segment(self, ticket, *, release_bodies=True):
        """Caller must first prove actual CQ0 completion, never just enqueue return.

        ``release_bodies`` stays false while a wide encoder pass still has to run
        these bodies. The segment lock drops either way. Leaving the bodies
        ineligible keeps the map ``reserve_segment`` recorded, which is the map
        ``end_token_rows`` checks.
        """
        with self._condition:
            self._healthy()
            if self._segment is None or ticket is not self._segment[0]:
                raise RuntimeError("unknown rolling segment completion")
            _, touched, bodies = self._segment
            for layer in touched:
                self.backends[layer]._zero_segment_active = False
            if release_bodies:
                self._eligible.update(bodies)
            self._segment = None
            self._condition.notify_all()

    def relock_segment(self, touched_layers, *, body_layers):
        """Lock a segment whose bodies this token already snapshotted.

        A wide pass replays every body once per 32-row group inside one token.
        ``reserve_segment`` refuses a second snapshot. The later group re-locks
        the same bodies, and only if the live version is still that snapshot.
        """
        started = perf_counter()
        with self._condition:
            self._healthy()
            touched, bodies = frozenset(touched_layers), frozenset(body_layers)
            if (
                self.publication_mode != "rolling"
                or not self._running
                or self._segment is not None
                or not touched
                or not bodies <= touched
                or any(type(layer) is not int or not 0 <= layer < len(self.backends) for layer in touched)
                or any(self._token_maps[layer] is None for layer in bodies)
            ):
                raise RuntimeError("invalid rolling segment reservation")
            self._eligible.difference_update(touched)
            self._condition.wait_for(lambda: not self._publishing.intersection(touched) or self.poisoned)
            self._healthy()
            if any(self._token_versions[layer] != self._layer_versions[layer] for layer in bodies):
                raise RuntimeError("layer body already reserved this token")
            ticket = object()
            self._segment = (ticket, touched, bodies)
            for layer in touched:
                self.backends[layer]._zero_segment_active = True
            self._reservation_wait_ms += (perf_counter() - started) * 1000
            return ticket

    def token_residency(self, layers=None):
        """The map each layer ran on this token; ``layers`` for a pass that stopped after that many."""
        with self._condition:
            maps = None if self._token_maps is None else self._token_maps[:layers]
            if maps is None or any(mapping is None for mapping in maps):
                raise RuntimeError("incomplete token body versions")
            return tuple(maps)

    def begin_token(self):
        started = perf_counter()
        with self._condition:
            self._healthy()
            if self._running:
                raise RuntimeError("token is already running")
            if self.cq_id == 0:
                self._condition.wait_for(lambda: not self._writing or self.poisoned)
                self._healthy()
            published = 0
            if self.publication_mode == "rolling":
                self._eligible.clear()
                self._token_maps = [None] * len(self.backends)
                self._token_active = [None] * len(self.backends)
                self._token_versions = [None] * len(self.backends)
                self._reservation_wait_ms = 0.0
            else:
                published += self._publish_boundary()
            # Demand pages publish first. A speculative page never takes a landing
            # slot that a demanded load already staged. Rolling keeps its own
            # publication path; prefetch bytes there are reused by a later demand
            # or discarded, and are not committed through the boundary swap.
            if self._fid_prefetch and self.publication_mode != "rolling":
                self._condition.wait_for(lambda: not self._writing or self.poisoned)
                self._healthy()
                published += self._publish_prefetch_staged()
            self.generation += 1
            self._running = True
            for backend in self.backends:
                backend._zero_token_running = True
            self.last_stats = dict(
                generation=self.generation,
                published=published,
                queued=sum(len(requests) for _, requests in self._queue),
                loads_completed=self.loads_completed,
                background_loads=self.loads_completed - self._reported_loads,
                maximum_active_per_owner=self._maximum_active,
                inactive_per_owner=1,
                cq_id=self.cq_id,
                boundary_ms=(perf_counter() - started) * 1000,
                publication_mode=(
                    "rolling-CQ1-layer-fence"
                    if self.publication_mode == "rolling"
                    else ("batched-CQ0-fence" if self.batch_publication else "per-layer-synchronous")
                ),
            )
            self._reported_loads = self.loads_completed
            return dict(self.last_stats)

    def end_token(self, true_picks, selected_picks):
        with self._condition:
            self._healthy()
            if not self._running:
                raise RuntimeError("no token is running")
            if self._segment is not None:
                raise RuntimeError("cannot end a token with a queued/running segment")
            if self.publication_mode == "rolling":
                self.token_residency()
            if len(true_picks) != len(self.backends) or len(selected_picks) != len(self.backends):
                raise ValueError("picks must cover every layer")
            for rows in (true_picks, selected_picks):
                if any(
                    len(row) != 6
                    or len(set(row)) != 6
                    or any(type(expert) is not int or not 0 <= expert < 384 for expert in row)
                    for row in rows
                ):
                    raise ValueError("each layer needs six integer expert picks")
            substitutions, queued = 0, 0
            self._clock += 1
            for layer, (true, selected) in enumerate(zip(true_picks, selected_picks)):
                active = {expert for owner in self._maps[layer] for expert in owner if expert is not None}
                token_active = (
                    {expert for owner in self._token_maps[layer] for expert in owner if expert is not None}
                    if self.publication_mode == "rolling"
                    else active
                )
                if not set(selected) <= token_active:
                    self._reject_unpublished(layer, selected, token_active)
                substitutions += len(set(true) - set(selected))
                for expert in selected:
                    self._ages[layer][expert] = self._clock
                for expert in true:
                    self._touch(layer, expert)
                self._fid_choose(layer)
                if layer not in self._outstanding:
                    requests = {}
                    for expert in true:
                        if expert not in active and self._worth_loading(layer, expert):
                            requests.setdefault(expert // 96, expert)
                    if requests:
                        self._queue.append((layer, list(requests.items())))
                        self._outstanding.add(layer)
                        queued += len(requests)
            self._prefetch_after_token([[row] for row in true_picks], [[row] for row in selected_picks])
            self._running = False
            if self.publication_mode == "rolling":
                self._eligible.update(range(len(self.backends)))
                self.last_stats.update(
                    published=self._published_total - self._last_end_published,
                    layer_versions=list(self._token_versions),
                    reservation_wait_ms=self._reservation_wait_ms,
                    publication_total_ms=self._publication_ms,
                )
            self._last_end_published = self._published_total
            for backend in self.backends:
                backend._zero_token_running = False
            self._enqueued_total += queued
            self._substitutions_total += substitutions
            self.last_stats.update(
                substitutions=substitutions,
                background_enqueued=queued,
                background_loads=self.loads_completed - self._last_end_loads,
                loads_completed=self.loads_completed,
            )
            self._last_end_loads = self.loads_completed
            self._condition.notify_all()
            return dict(self.last_stats)

    def _reject_unpublished(self, layer, selected, token_active):
        """Name the layer, the missing experts and the map version the pass reserved."""
        missing = [int(expert) for expert in selected if expert not in token_active]
        live = {expert for owner in self._maps[layer] for expert in owner if expert is not None}
        others = []
        for other, mapping in enumerate(self._token_maps or ()):
            if other == layer or mapping is None:
                continue
            resident = {expert for owner in mapping for expert in owner if expert is not None}
            hit = [expert for expert in missing if expert in resident]
            if hit:
                others.append([other, hit])
        version = None if not self._token_versions else self._token_versions[layer]
        raise RuntimeError(
            "selected picks include an unpublished expert "
            f"layer={layer} missing={missing} selected={list(selected)} "
            f"map_version={version} live_version={self._layer_versions[layer]} "
            f"in_live={[expert for expert in missing if expert in live]} in_other={others}"
        )

    def _note_prompt_rows(self, layer, trues, active):
        """Every true pick of a prompt pass reaches heat and recency, in row and rank order.

        A row's first pick ends newest, so it breaks heat ties last. Substituted
        experts get no age from serving a row they were not picked for.
        """
        ages, wanted = self._ages[layer], self._wanted[layer]
        clock = self._clock
        for true in trues:
            clock += PICKS_PER_ROW
            for rank, expert in enumerate(true):
                ages[expert] = clock - rank
                self._touch(layer, expert)
                if expert not in active:
                    wanted.add(expert)

    def _wanted_requests(self, layer, active):
        """Per owner, the hottest missing prompt pick that has passed its coldest resident."""
        if self.prompt_paging_paused:
            return {}
        ages, wanted = self._ages[layer], self._wanted[layer]
        wanted -= active
        requests = {}
        for expert in sorted(wanted, key=lambda expert: (self._heat(layer, expert), ages.get(expert, 0)), reverse=True):
            if expert // 96 not in requests and self._worth_loading(layer, expert):
                requests[expert // 96] = expert
        return requests

    def settle_prompt(self, seconds):
        """Keep loading what the prompt's last rows wanted, for at most ``seconds``; return pages queued."""
        deadline = perf_counter() + seconds
        total = 0
        with self._condition:
            while perf_counter() < deadline:
                self._healthy()
                for layer, wanted in enumerate(self._wanted):
                    if wanted and layer not in self._outstanding:
                        active = {expert for owner in self._maps[layer] for expert in owner if expert is not None}
                        requests = self._wanted_requests(layer, active)
                        if requests:
                            self._queue.append((layer, list(requests.items())))
                            self._outstanding.add(layer)
                            total += len(requests)
                self._condition.notify_all()
                if not self._outstanding:
                    break
                self._condition.wait(timeout=0.02)
            self._wanted = [set() for _ in self.backends]
        return total

    def _fid_active(self):
        return self._fid_priority or self.fid_force_priority

    def _fid_touch(self, layer, expert, weight, *, rank=None):
        """Heat one decode pick. Omitting ``rank`` keeps the old three-argument call.

        Gate mode adds 6 times the pick's gate weight, so a full row still averages +1
        and the 0.5 admission margin stays on the default scale. Clamp to [0.05, 6]. NaN
        adds 1. With no weight, use the rank table. Off mode adds 1, as before.
        """
        if self._fid_evict == "gate" and weight is not None:
            scaled = 6.0 * weight
            amount = 1.0 if scaled != scaled else min(6.0, max(0.05, scaled))
        elif self._fid_evict == "gate":
            amount = 6.0 * RANK_WEIGHTS[rank]
        else:
            amount = 1.0
        self._touch(layer, expert, amount)

    def _fid_request(self, layer, expert, weight, requests, rank=None):
        if not self._fid_active():
            if self._worth_loading(layer, expert):
                requests.setdefault(expert // 96, expert)
            return
        # Misses accumulate for the whole pass. The choice is made in _fid_finalize,
        # so the first miss in row order does not win just by arriving first.
        owed = weight if weight is not None else RANK_WEIGHTS[rank]
        bucket = self._fid_cand[layer].setdefault(expert // 96, {})
        bucket[expert] = bucket.get(expert, 0.0) + owed

    def _fid_finalize(self, layer, requests, active):
        if not self._fid_active():
            return requests
        chosen = {}
        priority = 0.0
        bypass = 0
        for owner, experts in self._fid_cand[layer].items():
            ordered = sorted(experts.items(), key=lambda item: (-item[1], item[0]))
            for expert, summed in ordered:
                if expert in active:
                    continue
                worth = self._worth_loading(layer, expert)
                if not worth and summed < self._fid_min_gate:
                    continue
                if not worth:
                    bypass += 1
                chosen[owner] = expert
                priority += summed
                break
        self._fid_cand[layer].clear()
        self._fid_prio[layer] = priority
        if bypass and stats_enabled():
            COUNTERS.add(bypass_requests=bypass)
        for owner, expert in chosen.items():
            requests[owner] = expert
        return requests

    def _fid_enqueue(self, layer, requests):
        self._queue.append((layer, list(requests.items())))
        self._outstanding.add(layer)
        count = len(requests)
        if not self._fid_active():
            return count
        # A layer that just joined has not waited. Age then counts this enqueue for
        # every layer still queued, so an older low-priority layer climbs.
        self._fid_age[layer] = 0
        pending = sorted(
            self._queue,
            key=lambda item: self._fid_prio.get(item[0], 0.0) + 0.01 * self._fid_age.get(item[0], 0),
            reverse=True,
        )
        self._queue.clear()
        self._queue.extend(pending)
        for queued_layer, _rows in self._queue:
            self._fid_age[queued_layer] = self._fid_age.get(queued_layer, 0) + 1
        if self._fid_prio.get(layer, 0.0) >= self._fid_min_gate:
            self._fid_hot.add(layer)
            if stats_enabled():
                COUNTERS.add(priority_requests=1)
        return count

    def offer_hidden(self, values):
        """Stash this token's router projection for the next hidden-mode score.

        Ignored unless ``QWEN38_DS41_FID_EVICT=hidden`` and the blend file loaded.
        ``values`` is ``(40, 128)`` or the raw ``(40, 5120)`` router inputs.
        """
        offer = getattr(self._route, "offer_projection", None)
        if offer is None:
            return False
        # The score reads this stash from the pager lock. Condition is re-entrant,
        # so a caller that already holds it (end_token_rows) can offer too.
        with self._condition:
            return offer(values)

    def end_token_rows(self, true_rows, selected_rows, *, prompt=False, weights=None):
        """Finish a multi-row pass; rows are [layer][row][six picks], committed rows only."""
        # Rank weights only when a caller passed gates, or a fidelity flag is on.
        # With every flag unset and no weights, each pick is handed None.
        score = weights is not None or stats_enabled()
        with self._condition:
            self._healthy()
            if not self._running:
                raise RuntimeError("no token is running")
            if self._segment is not None:
                raise RuntimeError("cannot end a token with a queued/running segment")
            # An encoder pass stops partway through the model and reports its first layers.
            reported = len(true_rows)
            if self.publication_mode == "rolling":
                self.token_residency(reported)
            if len(selected_rows) != reported or (reported != len(self.backends) and not prompt):
                raise ValueError("picks must cover every layer")
            substitutions, queued = 0, 0
            if not getattr(self, "_active_logged", False):
                self._active_logged = True
                print('{"event": "active_set", "layers": %d}' % len(self._active_sets), flush=True)
            for layer, (trues, selections) in enumerate(zip(true_rows, selected_rows)):
                active = self._active_sets[layer]
                token_active = self._token_active[layer] if self.publication_mode == "rolling" else active
                requests = {}
                clock = self._clock
                for row_index, (true, selected) in enumerate(zip(trues, selections)):
                    clock += 1
                    if self._heat_plain:
                        # Six picks. Membership without building a set per row.
                        for expert in selected:
                            if expert not in token_active:
                                self._reject_unpublished(layer, selected, token_active)
                                break
                        missing = 0
                        for index, expert in enumerate(true):
                            if expert in selected:
                                continue
                            earlier = False
                            for previous in range(index):
                                if true[previous] == expert:
                                    earlier = True
                                    break
                            if not earlier:
                                missing += 1
                        substitutions += missing
                    else:
                        if not set(selected) <= token_active:
                            self._reject_unpublished(layer, selected, token_active)
                        substitutions += len(set(true) - set(selected))
                    if prompt:
                        continue
                    for expert in selected:
                        self._ages[layer][expert] = clock
                    for rank, expert in enumerate(true):
                        weight = pick_weight(weights, layer, row_index, rank) if score else None
                        self._fid_touch(layer, expert, weight, rank=rank)
                        if expert not in active:
                            self._fid_request(layer, expert, weight, requests, rank=rank)
                if self._fid_pin_layers[layer]:
                    self._note_pin_rows(layer, trues, selections, prompt=prompt)
                if prompt:
                    self._note_prompt_rows(layer, trues, active)
                    requests = {} if layer in self._outstanding else self._wanted_requests(layer, active)
                else:
                    requests = self._fid_finalize(layer, requests, active)
                self._fid_choose(layer)
                if requests and layer not in self._outstanding:
                    queued += self._fid_enqueue(layer, requests)
            self._prefetch_after_token(true_rows, selected_rows)
            self._clock += (PICKS_PER_ROW if prompt else 1) * max((len(rows) for rows in selected_rows), default=0)
            if self._route is not None:
                self._route.observe_rows(true_rows)
                self._route.score_residents(self._active_sets)
            self._running = False
            if self.publication_mode == "rolling":
                self._eligible.update(range(len(self.backends)))
                self.last_stats.update(
                    published=self._published_total - self._last_end_published,
                    layer_versions=list(self._token_versions),
                    reservation_wait_ms=self._reservation_wait_ms,
                    publication_total_ms=self._publication_ms,
                )
            self._last_end_published = self._published_total
            for backend in self.backends:
                backend._zero_token_running = False
            self._enqueued_total += queued
            self._substitutions_total += substitutions
            self.last_stats.update(
                substitutions=substitutions,
                background_enqueued=queued,
                background_loads=self.loads_completed - self._last_end_loads,
                loads_completed=self.loads_completed,
            )
            self._last_end_loads = self.loads_completed
            self._condition.notify_all()
            return dict(self.last_stats)

    def log_fid_evict(self):
        """One histogram line for the request. Silent unless this pager is adaptive."""
        if self._fid_adaptive:
            self._fid_adapt.log_line()

    def stats(self):
        """Return cumulative actual counters, including final drained writes."""
        with self._condition:
            return dict(
                loads_completed=self.loads_completed,
                published_total=self._published_total,
                background_enqueued_total=self._enqueued_total,
                substitutions_total=self._substitutions_total,
                discarded_ready=self._discarded_ready,
                pending_layers=len(self._outstanding),
                ready_pages=sum(len(rows) for rows in self._ready.values()),
                queued_pages=sum(len(rows) for _, rows in self._queue),
                generation=self.generation,
                cq_id=self.cq_id,
                publication_mode=self.publication_mode,
                layer_versions=list(self._layer_versions),
                publication_total_ms=self._publication_ms,
                published_since_last_row=self._published_total - self._last_end_published,
                poisoned=self.poisoned,
                closed=self._closed,
                active_counts=[
                    [sum(expert is not None for expert in owner) for owner in mapping] for mapping in self._maps
                ],
            )

    def _publish_boundary(self):
        """Publish every ready layer. Caller holds ``_condition``. Returns pages published."""
        published = 0
        changes = []
        for layer, completed in list(self._ready.items()):
            changes.append((layer, self.backends[layer], self._replacements(layer, completed)))
        evicted = []
        if self._fid_prefetch:
            for layer, backend, rows in changes:
                for owner, _landing, _expert, victim in rows:
                    evicted.append((layer, backend.slot_ids[owner][victim]))
        try:
            if self.batch_publication:
                publish_inactive_batch([(backend, rows) for _, backend, rows in changes])
            else:
                for _, backend, rows in changes:
                    backend.commit_inactive(rows)
        except BaseException as error:
            self._poisoned, self._error = True, error
            raise
        for layer, backend, rows in changes:
            self._store_map(layer, backend.residency)
            self._forget_cold(layer)
            self._layer_versions[layer] += 1
            published += len(rows)
            del self._ready[layer]
            self._outstanding.remove(layer)
            self._fid_hot.discard(layer)
        self._published_total += published
        for layer, resident in evicted:
            if resident is not None:
                note_evicted(layer, resident)
        return published

    def _resident_sets(self):
        return [{expert for owner in mapping for expert in owner if expert is not None} for mapping in self._maps]

    def _settled(self):
        """True when nothing is queued, writing, or waiting to be published.

        Boundary mode does not publish from the worker, so a finished write sits
        in ``_ready`` with the layer still outstanding until ``_publish_boundary``.
        That is not idle: treating it as idle would skip the publish and report
        the expert missing.
        """
        if self._queue or self._writing or self._ready or self._outstanding:
            return False
        if self.publication_mode == "rolling":
            return not self._publishing
        return True

    def _publish_if_boundary_ready(self):
        if self.publication_mode == "rolling" or self._writing or not self._ready:
            return 0
        return self._publish_boundary()

    def _recompute_pins(self, ordered):
        """Pin residents that still fit once wanted experts take the first seats.

        A resident past that cut is the victim of a higher-priority miss. Pins are
        recomputed only when the previous load has landed, so an in-flight expert
        is not dropped from the set mid-write.
        """
        self._pinned.clear()
        self._desired.clear()
        by_layer = {}
        for layer, expert in ordered:
            by_layer.setdefault(layer, []).append(expert)
        for layer, mapping in enumerate(self._maps):
            wanted = by_layer.get(layer, [])
            backend = self.backends[layer]
            for owner, slots in enumerate(mapping):
                landing = backend._zero_inactive_slots[owner]
                residents = [expert for slot, expert in enumerate(slots) if expert is not None and slot != landing]
                if ADAPT_REDO:
                    # The most valuable residents keep their seats; without this the cut falls by slot order.
                    residents.sort(key=lambda expert: self._value(layer, expert), reverse=True)
                room = sum(1 for slot in range(len(slots)) if slot != landing)
                desired = []
                for expert in wanted:
                    if expert // 96 == owner and expert not in desired:
                        desired.append(expert)
                for expert in residents:
                    if expert not in desired:
                        desired.append(expert)
                for expert in desired[:room]:
                    self._desired.add((layer, expert))
                    if expert in residents:
                        self._pinned.add((layer, expert))

    def _unpinned_victim(self, layer, owner):
        backend = self.backends[layer]
        landing = backend._zero_inactive_slots[owner]
        for slot, resident in enumerate(backend.slot_ids[owner]):
            if slot == landing:
                continue
            if resident is None or ((layer, resident) not in self._pinned and not self._fid_kept(layer, resident)):
                return True
        return False

    def _queue_forced(self, ordered):
        """Queue at most one missing desired expert per owner. Skip an owner with no unpinned victim."""
        resident = self._resident_sets()
        pending = {}
        for layer, expert in ordered:
            if (layer, expert) not in self._desired or layer in self._outstanding:
                continue
            if not 0 <= expert < 384 or expert in resident[layer]:
                continue
            owner = expert // 96
            requests = pending.setdefault(layer, {})
            if owner in requests or not self._unpinned_victim(layer, owner):
                continue
            requests[owner] = expert
        queued = 0
        for layer, requests in pending.items():
            if not requests:
                continue
            self._queue.append((layer, list(requests.items())))
            self._outstanding.add(layer)
            queued += len(requests)
        return queued

    def abandon_token(self):
        """Drop the running token without learning its routes or queueing loads.

        The next ``begin_token`` is legal. Used when a pass will be replayed; the
        replay's own commit is what updates heat.
        """
        with self._condition:
            self._healthy()
            if not self._running:
                raise RuntimeError("no token is running")
            if self._segment is not None:
                raise RuntimeError("cannot abandon a token with a queued/running segment")
            self._running = False
            if self.publication_mode == "rolling":
                self._eligible.update(range(len(self.backends)))
            for backend in self.backends:
                backend._zero_token_running = False
            self._condition.notify_all()

    def fid_wait(self, budget_ms):
        """Wait for hot priority pages to land, bounded by ``budget_ms``.

        Returns at once when a token is running, a segment is reserved, the budget
        is empty, or no hot layer is still outstanding. The write hold drops for
        the wait and is restored before return, including when the worker raises.
        """
        budget = float(budget_ms)
        with self._condition:
            self._healthy()
            if self._running or self._segment is not None or budget <= 0 or not (self._fid_hot & self._outstanding):
                return {"ms": 0.0, "pages": 0, "timeout": False}
            held = self._writes_held
            self._writes_held = False
            before = self.loads_completed
            deadline = perf_counter() + budget / 1000.0
            started = perf_counter()
            hot = set(self._fid_hot)
            timeout = False
            self._condition.notify_all()
            try:
                while hot & self._outstanding and perf_counter() < deadline:
                    self._healthy()
                    self._publish_if_boundary_ready()
                    self._condition.notify_all()
                    remaining = deadline - perf_counter()
                    if remaining <= 0:
                        break
                    self._condition.wait(timeout=min(0.002, remaining))
                landed = [layer for layer in hot if layer not in self._outstanding]
                self._fid_hot.difference_update(landed)
                timeout = bool(hot & self._outstanding)
            finally:
                self._writes_held = held
                self._condition.notify_all()
            return {
                "ms": (perf_counter() - started) * 1000.0,
                "pages": self.loads_completed - before,
                "timeout": timeout,
            }

    def force_resident(self, wanted, seconds=30.0):
        """Load these ``(layer, expert)`` pairs, bypassing the heat gate.

        One landing slot means one expert per owner per round. Residents that
        still belong in the owner's seats are pinned so a later round of this
        call does not evict them. The pager gap holds writes across prepare and
        finish; this releases that hold for the wait and puts it back, so the
        reload can run and the next prepare does not share the host with it.
        Returns ``(loaded, missing)`` counted from residency before and after,
        not from how many writes were queued. Decode paging being off does not
        apply: that gate is only the ordinary token-end enqueue.
        """
        deadline = perf_counter() + float(seconds)
        with self._condition:
            self._healthy()
            if self._running:
                raise RuntimeError("cannot force residency while a token is running")
            ordered, seen = [], set()
            for layer, expert in wanted:
                key = (int(layer), int(expert))
                if key not in seen:
                    seen.add(key)
                    ordered.append(key)
            before = self._resident_sets()
            self._note_redo_demand(ordered)
            held = self._writes_held
            self._writes_held = False
            try:
                while True:
                    self._healthy()
                    self._publish_if_boundary_ready()
                    if self._settled():
                        self._recompute_pins(ordered)
                        if not self._queue_forced(ordered):
                            break
                    if perf_counter() >= deadline:
                        self._publish_if_boundary_ready()
                        break
                    self._condition.notify_all()
                    self._condition.wait(timeout=0.02)
                after = self._resident_sets()
            finally:
                self._writes_held = held
                self._pinned.clear()
                self._desired.clear()
                self._condition.notify_all()
            loaded, missing = 0, []
            for layer, expert in ordered:
                if expert in after[layer]:
                    if expert not in before[layer]:
                        loaded += 1
                else:
                    missing.append((layer, expert))
            return loaded, missing

    def abort_token(self, error):
        with self._condition:
            self._poisoned, self._error, self._running = True, error, False
            self._queue.clear()
            for backend in self.backends:
                backend._zero_token_running = False
            self._condition.notify_all()

    def quiesce(self):
        with self._condition:
            if self._running:
                raise RuntimeError("cannot drain a running token")
            self._condition.wait_for(lambda: not self._queue and not self._writing)
            if self.poisoned:
                raise RuntimeError("inactive write failed; retain owners until recovery") from self._error

    def wait_inflight(self):
        """Wait out a write that has already started. A live token is not joined.

        Reset calls this before it drops sequence state. A running, closing, or
        closed pager returns immediately. A poisoned write is not re-raised:
        the sequence is being discarded.
        """
        with self._condition:
            if self._running or self._closing or self._closed:
                return
            self._condition.wait_for(lambda: not self._writing or self._poisoned)

    def close(self):
        with self._condition:
            if self._closed:
                return
            if self._running:
                raise RuntimeError("cannot close a running token")
            self._closing = True
            self._condition.notify_all()
        try:
            self.quiesce()
        except BaseException:
            self._worker.join()
            raise
        self._worker.join()
        with self._condition:
            for backend in self.backends:
                backend._zero_staged.clear()
                if getattr(backend, "_zero_ordered_pending", None) is not None:
                    backend._zero_ordered_pending = None
                    backend._zero_ordered_owners = set()
                del backend._zero_inactive_slots
            self._discarded_ready += sum(len(rows) for rows in self._ready.values())
            self._discarded_ready += sum(len(rows) for rows in self._ordered_meta.values())
            if self._fid_prefetch:
                self._discard_prefetch_staged()
            self._ready.clear()
            self._ordered_layers.clear()
            self._ordered_meta.clear()
            self._write_events.clear()
            self._spare_event = None
            self._outstanding.clear()
            self._closed = True
