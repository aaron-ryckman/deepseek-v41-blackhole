# SPDX-License-Identifier: Apache-2.0
"""Self-tuning victim half-life. Off unless the pager was built with the flag.

The live admission heat stays the served 200-token score. This module keeps one
extra decayed heat per candidate half-life and a demand shadow cache per
candidate. The victim score is the heat of the candidate with the fewest
windowed shadow misses. Constructors read the environment; importing this
module does not.
"""

from __future__ import annotations

import ctypes
import json
import os

PER_DIE = 96
N_EXPERT = 384
MARGIN = 0.02
DEFAULT_HALF_LIVES = (4, 8, 16, 32, 64, 200)
DEFAULT_WINDOW = 256.0
SERVED_HALF_LIFE = 200.0
SERVED_DECAY = 0.5 ** (1.0 / SERVED_HALF_LIFE)
ADMISSION_MARGIN = 0.5
# One power per candidate per gap, reused by every expert. Past the table, fall back to pow.
DECAY_TABLE_STEPS = 8192
_SCAN_MAX_H = 8
_SCAN_MAX_OWNERS = 8
_LIB = None


def parse_half_lives(raw):
    """Comma list of positive token half-lives. Empty means the default six."""
    if raw is None or str(raw).strip() == "":
        return DEFAULT_HALF_LIVES
    found = []
    for piece in str(raw).split(","):
        piece = piece.strip()
        if piece == "":
            continue
        try:
            value = int(piece)
        except ValueError as error:
            raise ValueError(f"half-life list {raw!r} has a non-integer") from error
        if value <= 0:
            raise ValueError(f"half-life must be positive, got {value}")
        if value in found:
            raise ValueError(f"duplicate half-life {value}")
        found.append(value)
    if not found:
        raise ValueError("half-life list is empty")
    return tuple(found)


def parse_window(raw):
    """Window half-life in tokens. Empty means 256."""
    if raw is None or str(raw).strip() == "":
        return DEFAULT_WINDOW
    try:
        value = float(raw)
    except ValueError as error:
        raise ValueError(f"window half-life {raw!r} is not a number") from error
    if not value > 0.0:
        raise ValueError(f"window half-life must be positive, got {raw}")
    return value


def decay_of(half_life):
    """Same power the served pager uses when the half-life is 200 tokens."""
    if half_life == 200 or float(half_life) == SERVED_HALF_LIFE:
        return SERVED_DECAY
    return 0.5 ** (1.0 / float(half_life))


def _library():
    """Load the scan library on first use. A missing library keeps the Python scan."""
    global _LIB
    if _LIB is False:
        return None
    if _LIB is not None:
        return _LIB
    path = os.path.join(os.path.dirname(__file__), "fid_evict_scan.so")
    if not os.path.exists(path):
        _LIB = False
        return None
    try:
        lib = ctypes.CDLL(path)
    except OSError:
        _LIB = False
        return None
    c_int = ctypes.c_int32
    c_long = ctypes.c_int64
    c_double = ctypes.c_double
    pointer = ctypes.c_void_p
    lib.scan_new.argtypes = [c_int, c_int, c_int]
    lib.scan_new.restype = pointer
    lib.scan_free.argtypes = [pointer]
    lib.scan_free.restype = None
    lib.scan_bind.argtypes = [pointer, ctypes.POINTER(c_double), ctypes.POINTER(c_double), c_int]
    lib.scan_bind.restype = None
    lib.scan_set_heat.argtypes = [pointer, c_int, c_int, c_double, c_long]
    lib.scan_set_heat.restype = None
    lib.scan_init_group.argtypes = [pointer, c_int, c_int, c_int, c_int, ctypes.POINTER(c_int), c_int, c_long]
    lib.scan_init_group.restype = None
    lib.scan_observe.argtypes = [pointer, c_int, ctypes.POINTER(c_int), c_int, c_long, ctypes.POINTER(c_int)]
    lib.scan_observe.restype = None
    lib.scan_heat.argtypes = [pointer, c_int, c_int, c_int, c_long]
    lib.scan_heat.restype = c_double
    lib.scan_members.argtypes = [pointer, c_int, c_int, c_int, ctypes.POINTER(c_int), c_int]
    lib.scan_members.restype = c_int
    _LIB = lib
    return lib


class AdaptiveEvict:
    """Per-layer candidate heats, demand shadows, and the chosen victim half-life.

    A shadow holds as many experts as that owner had active when the pager was
    built. A miss always admits, evicting the lowest candidate heat (lower
    expert id on a tie). Window misses decay with half-life ``window`` tokens.
    The chosen half-life starts at the longest candidate. It changes only when
    the leader's window misses are below ``1 - MARGIN`` times the current
    choice's window misses. Equal miss counts elect the longer half-life, and
    that tie alone does not switch.
    """

    def __init__(self, *, n_layers, n_owners, half_lives, window, caps, seed_residents, seed_heats, clock, native=None):
        self.half_lives = tuple(int(h) for h in half_lives)
        self.n_h = len(self.half_lives)
        if self.n_h == 0:
            raise ValueError("adaptive eviction needs a half-life")
        self.window = float(window)
        if not self.window > 0.0:
            raise ValueError("window half-life must be positive")
        self.n_layers = int(n_layers)
        self.n_owners = int(n_owners)
        self.decays = tuple(decay_of(h) for h in self.half_lives)
        self.tables = [[decay ** step for step in range(DECAY_TABLE_STEPS)] for decay in self.decays]
        self.caps = [[int(caps[layer][owner]) for owner in range(self.n_owners)] for layer in range(self.n_layers)]
        self.misses = [[0.0] * self.n_h for _ in range(self.n_layers)]
        self.miss_clock = [int(clock)] * self.n_layers
        longest = max(range(self.n_h), key=lambda index: self.half_lives[index])
        self.choice = [longest] * self.n_layers
        self.switches = [0] * self.n_layers
        self._scan = None
        self._lib = None
        self.native = False
        seeded_clock = int(clock)
        lib = None if native is False else _library()
        use_native = (
            lib is not None
            and 0 < self.n_h <= _SCAN_MAX_H
            and 0 < self.n_owners <= _SCAN_MAX_OWNERS
            and self.n_layers > 0
        )
        if native is True and not use_native:
            raise RuntimeError("adaptive scan library is unavailable")
        if use_native:
            self._init_native(lib, seed_residents, seed_heats, seeded_clock)
        else:
            self._init_python(seed_residents, seed_heats, seeded_clock)

    def _init_native(self, lib, seed_residents, seed_heats, seeded_clock):
        scan = lib.scan_new(self.n_layers, self.n_owners, self.n_h)
        if not scan:
            raise RuntimeError("adaptive scan library is unavailable")
        self._scan = scan
        self._lib = lib
        steps = DECAY_TABLE_STEPS
        decays = (ctypes.c_double * self.n_h)(*self.decays)
        table = (ctypes.c_double * (self.n_h * steps))()
        for cand, row in enumerate(self.tables):
            base = cand * steps
            for step, value in enumerate(row):
                table[base + step] = value
        self._decay_buf = decays
        self._table_buf = table
        lib.scan_bind(scan, decays, table, steps)
        for layer, mapping in enumerate(seed_heats):
            for expert, entry in mapping.items():
                expert = int(expert)
                lib.scan_set_heat(scan, layer, expert, float(entry[0]), int(entry[1]))
        member_buf = (ctypes.c_int32 * PER_DIE)()
        self._member_buf = member_buf
        self._miss_buf = (ctypes.c_int32 * self.n_h)()
        self._expert_buf = (ctypes.c_int32 * 256)()
        try:
            for layer in range(self.n_layers):
                for owner in range(self.n_owners):
                    present = _present(seed_residents[layer][owner], owner)
                    cap = self.caps[layer][owner]
                    for cand in range(self.n_h):
                        kept = present
                        if len(present) > cap:
                            kept = self._trim(layer, cand, present, cap, seeded_clock)
                        for index, expert in enumerate(kept):
                            member_buf[index] = expert
                        lib.scan_init_group(scan, layer, cand, owner, cap, member_buf, len(kept), seeded_clock)
        except BaseException:
            self._free()
            raise
        self.native = True

    def _init_python(self, seed_residents, seed_heats, seeded_clock):
        self.heats = [[[0.0] * N_EXPERT for _ in range(self.n_h)] for _ in range(self.n_layers)]
        self.clocks = [[[-1] * N_EXPERT for _ in range(self.n_h)] for _ in range(self.n_layers)]
        self.mem = [
            [[bytearray(PER_DIE) for _ in range(self.n_owners)] for _ in range(self.n_h)]
            for _ in range(self.n_layers)
        ]
        self.members = [[[[] for _ in range(self.n_owners)] for _ in range(self.n_h)] for _ in range(self.n_layers)]
        # After a victim scan at a clock, every member of that shadow is stored
        # at that clock. Later misses in the same token compare raw values.
        self.synced = [[[-1] * self.n_owners for _ in range(self.n_h)] for _ in range(self.n_layers)]
        for layer, mapping in enumerate(seed_heats):
            heats = self.heats[layer]
            clocks = self.clocks[layer]
            for expert, entry in mapping.items():
                expert = int(expert)
                if expert < 0 or expert >= N_EXPERT:
                    continue
                value, stored = float(entry[0]), int(entry[1])
                for cand in range(self.n_h):
                    heats[cand][expert] = value
                    clocks[cand][expert] = stored
        for layer in range(self.n_layers):
            for owner in range(self.n_owners):
                present = _present(seed_residents[layer][owner], owner)
                cap = self.caps[layer][owner]
                for cand in range(self.n_h):
                    kept = present
                    if len(present) > cap:
                        kept = self._trim(layer, cand, present, cap, seeded_clock)
                    group = self.members[layer][cand][owner]
                    mask = self.mem[layer][cand][owner]
                    base = owner * PER_DIE
                    for expert in kept:
                        local = expert - base
                        if mask[local]:
                            continue
                        mask[local] = 1
                        group.append(expert)
                    clk = self.clocks[layer][cand]
                    same = True
                    for expert in group:
                        if clk[expert] != seeded_clock:
                            same = False
                            break
                    self.synced[layer][cand][owner] = seeded_clock if same or not group else -1

    def _free(self):
        scan = self._scan
        lib = self._lib
        self._scan = None
        self._lib = None
        self.native = False
        if scan is not None and lib is not None:
            lib.scan_free(scan)

    def __del__(self):
        free = getattr(self, "_free", None)
        if free is not None:
            try:
                free()
            except Exception:
                return

    @classmethod
    def from_pager(cls, pager, half_lives, window):
        """Seed from the pager's current residents and served heat entries."""
        n_layers = len(pager.backends)
        n_owners = len(pager._maps[0]) if n_layers else 0
        caps = []
        residents = []
        heats = []
        for layer in range(n_layers):
            layer_caps = []
            layer_residents = []
            for owner in pager._maps[layer]:
                present = [int(expert) for expert in owner if expert is not None]
                layer_residents.append(present)
                layer_caps.append(len(present))
            caps.append(layer_caps)
            residents.append(layer_residents)
            heats.append(
                {int(expert): (float(entry[0]), int(entry[1])) for expert, entry in pager._heats[layer].items()}
            )
        return cls(
            n_layers=n_layers,
            n_owners=n_owners,
            half_lives=half_lives,
            window=window,
            caps=caps,
            seed_residents=residents,
            seed_heats=heats,
            clock=int(pager._clock),
        )

    def _trim(self, layer, candidate, present, cap, clock):
        ranked = sorted(present, key=lambda expert: (self.heat(layer, candidate, expert, clock), expert))
        return ranked[len(ranked) - cap :]

    def _factor(self, candidate, delta):
        if delta <= 0:
            return 1.0
        table = self.tables[candidate]
        if delta < DECAY_TABLE_STEPS:
            return table[delta]
        return self.decays[candidate] ** delta

    def heat(self, layer, candidate, expert, clock):
        """Decayed candidate heat. An expert that was never touched is 0.

        A positive gap is written back, so the next read at this clock is the
        stored value. That is the same number the served pager recomputes.
        """
        if self.native:
            return float(self._lib.scan_heat(self._scan, int(layer), int(candidate), int(expert), int(clock)))
        if expert < 0 or expert >= N_EXPERT:
            return 0.0
        clock = int(clock)
        row = self.heats[layer][candidate]
        clk = self.clocks[layer][candidate]
        stored = clk[expert]
        if stored < 0:
            return 0.0
        delta = clock - stored
        value = row[expert]
        if delta <= 0:
            return value
        value = value * self._factor(candidate, delta)
        row[expert] = value
        clk[expert] = clock
        return value

    def victim_heat(self, layer, expert, clock):
        """Heat the live victim ranking should use for this layer's choice."""
        return self.heat(layer, self.choice[layer], expert, clock)

    def chosen_half_life(self, layer):
        return self.half_lives[self.choice[layer]]

    def observe(self, layer, expert, clock):
        """One true pick. Same work as :meth:`observe_many` for a single id."""
        self.observe_many(layer, (expert,), clock)

    def observe_many(self, layer, experts, clock):
        """True picks at one clock. Updates every candidate heat and shadow.

        Token end hands a layer's rows here together. A call per expert does
        not fit in the per-token host budget at the live active counts.
        """
        if self.native:
            self._observe_native(layer, experts, clock)
            return
        if layer < 0 or layer >= self.n_layers:
            return
        clock = int(clock)
        heats = self.heats[layer]
        clocks = self.clocks[layer]
        tables = self.tables
        decays = self.decays
        limit = DECAY_TABLE_STEPS
        n_h = self.n_h
        n_owners = self.n_owners
        mem = self.mem[layer]
        scores = self.misses[layer]
        groups = self.members[layer]
        owner_caps = self.caps[layer]
        synced = self.synced[layer]
        window_ready = False
        for expert in experts:
            expert = int(expert)
            if expert < 0 or expert >= N_EXPERT:
                continue
            owner = expert // PER_DIE
            in_owner = owner < n_owners
            local = expert - owner * PER_DIE if in_owner else 0
            missed = None
            for candidate in range(n_h):
                row = heats[candidate]
                clk = clocks[candidate]
                stored = clk[expert]
                if stored < 0:
                    row[expert] = 1.0
                else:
                    delta = clock - stored
                    if delta > 0:
                        factor = tables[candidate][delta] if delta < limit else decays[candidate] ** delta
                        row[expert] = row[expert] * factor + 1.0
                    else:
                        row[expert] = row[expert] + 1.0
                clk[expert] = clock
                if in_owner and not mem[candidate][owner][local]:
                    if missed is None:
                        missed = [candidate]
                    else:
                        missed.append(candidate)
            if not missed:
                continue
            if not window_ready:
                self._decay_window(layer, clock)
                window_ready = True
            for candidate in missed:
                scores[candidate] += 1.0
                cap = owner_caps[owner]
                if cap <= 0:
                    continue
                group = groups[candidate][owner]
                if len(group) >= cap:
                    row = heats[candidate]
                    best_i = 0
                    best_e = group[0]
                    if synced[candidate][owner] == clock:
                        best_h = row[best_e]
                        for index in range(1, len(group)):
                            other = group[index]
                            heat = row[other]
                            if heat < best_h or (heat == best_h and other < best_e):
                                best_h = heat
                                best_e = other
                                best_i = index
                    else:
                        clk = clocks[candidate]
                        table = tables[candidate]
                        decay = decays[candidate]
                        best_h = _stored_heat(row, clk, best_e, clock, table, decay, limit)
                        for index in range(1, len(group)):
                            other = group[index]
                            heat = _stored_heat(row, clk, other, clock, table, decay, limit)
                            if heat < best_h or (heat == best_h and other < best_e):
                                best_h = heat
                                best_e = other
                                best_i = index
                        synced[candidate][owner] = clock
                    last = group.pop()
                    if best_i != len(group):
                        group[best_i] = last
                    mem[candidate][owner][best_e - owner * PER_DIE] = 0
                if len(group) < cap:
                    mem[candidate][owner][local] = 1
                    group.append(expert)

    def _observe_native(self, layer, experts, clock):
        if layer < 0 or layer >= self.n_layers:
            return
        buf = self._expert_buf
        width = len(buf)
        count = 0
        for expert in experts:
            if count == width:
                grown = (ctypes.c_int32 * (width * 2))()
                for index in range(width):
                    grown[index] = buf[index]
                self._expert_buf = grown
                buf = grown
                width = len(buf)
            buf[count] = int(expert)
            count += 1
        miss = self._miss_buf
        self._lib.scan_observe(self._scan, int(layer), buf, count, int(clock), miss)
        total = 0
        for cand in range(self.n_h):
            total += miss[cand]
        if not total:
            return
        self._decay_window(layer, clock)
        scores = self.misses[layer]
        for cand in range(self.n_h):
            hits = miss[cand]
            if hits:
                scores[cand] += hits

    def _decay_window(self, layer, clock):
        delta = int(clock) - self.miss_clock[layer]
        if delta <= 0:
            return
        factor = 0.5 ** (delta / self.window)
        row = self.misses[layer]
        for index in range(self.n_h):
            row[index] *= factor
        self.miss_clock[layer] = int(clock)

    def _add_miss(self, layer, candidate, clock):
        self._decay_window(layer, clock)
        self.misses[layer][candidate] += 1.0

    def choose(self, layer, clock):
        """Elect a half-life for this layer. Returns the half-life now in use."""
        self._decay_window(layer, clock)
        scores = self.misses[layer]
        half_lives = self.half_lives
        best = 0
        best_score = scores[0]
        best_half = half_lives[0]
        for index in range(1, self.n_h):
            score = scores[index]
            half = half_lives[index]
            if score < best_score or (score == best_score and half > best_half):
                best = index
                best_score = score
                best_half = half
        current = self.choice[layer]
        if best != current:
            current_score = scores[current]
            # 2% of the current choice's window misses. A tie does not switch.
            if current_score > 0.0 and best_score < current_score * (1.0 - MARGIN):
                self.choice[layer] = best
                self.switches[layer] += 1
        return self.half_lives[self.choice[layer]]

    def shadow_members(self, layer, half_life, owner):
        candidate = self.half_lives.index(half_life)
        if self.native:
            buf = self._member_buf
            count = int(self._lib.scan_members(self._scan, int(layer), int(candidate), int(owner), buf, PER_DIE))
            return {int(buf[index]) for index in range(min(count, PER_DIE))}
        return set(self.members[layer][candidate][owner])

    def request_record(self):
        """Per-layer choice and the histogram of those choices."""
        chosen = [self.half_lives[index] for index in self.choice]
        hist = {}
        for half in chosen:
            hist[half] = hist.get(half, 0) + 1
        return {
            "half_lives": chosen,
            "switches": list(self.switches),
            "hist": {str(half): hist[half] for half in sorted(hist)},
        }

    def log_line(self):
        record = {"event": "fid_evict_adaptive"}
        record.update(self.request_record())
        print(json.dumps(record, separators=(",", ":")), flush=True)


def _present(raw, owner):
    present = []
    seen = set()
    for expert in raw:
        if expert is None:
            continue
        expert = int(expert)
        if expert in seen or expert // PER_DIE != owner:
            continue
        seen.add(expert)
        present.append(expert)
    return present


def _stored_heat(row, clk, expert, clock, table, decay, limit):
    """Decayed heat of one resident, written back when the gap is positive."""
    stored = clk[expert]
    if stored < 0:
        return 0.0
    delta = clock - stored
    value = row[expert]
    if delta <= 0:
        return value
    factor = table[delta] if delta < limit else decay ** delta
    value = value * factor
    row[expert] = value
    clk[expert] = clock
    return value


def _pager_of(engine):
    verifier = getattr(engine, "verifier", None)
    plan = getattr(verifier, "plan", None) if verifier is not None else None
    pager = getattr(plan, "pager", None) if plan is not None else None
    if pager is not None:
        return pager
    trace = getattr(engine, "trace", None)
    pager = getattr(trace, "_zero_pager", None) if trace is not None else None
    if pager is not None:
        return pager
    return getattr(engine, "pager", None)


def log_engine(engine, _depth=0):
    """One request line when this engine's pager was built with the flag on."""
    if engine is None or _depth > 3:
        return
    pager = _pager_of(engine)
    if pager is not None:
        log = getattr(pager, "log_fid_evict", None)
        if log is not None:
            log()
        return
    base = getattr(engine, "base", None)
    if base is not None and base is not engine:
        log_engine(base, _depth + 1)


def _bump(store, expert, clock, decay):
    entry = store.get(expert)
    if entry is None:
        store[expert] = (1.0, clock)
        return 1.0
    value, stored = entry
    delta = clock - stored
    value = value + 1.0 if delta <= 0 else value * (decay ** delta) + 1.0
    store[expert] = (value, clock)
    return value


def _read(store, expert, clock, decay):
    entry = store.get(expert)
    if entry is None:
        return 0.0
    value, stored = entry
    delta = clock - stored
    if delta <= 0:
        return value
    return value * (decay ** delta)


def replay_one_owner(rows, *, cap, seed, half_lives=DEFAULT_HALF_LIVES, window=DEFAULT_WINDOW, fixed=None, native=None):
    """One owner, one layer. Served admission, fixed or adaptive victim heat.

    A load queued on row t is resident before row t+1. ``seed`` is the starting
    resident list, oldest first, scored ``(index + 1) / 8`` the way the pager
    seeds a handed residency. Experts are on owner 0. Returns misses per row
    and the half-life chosen after each row.
    """
    cap = int(cap)
    seed = [int(expert) for expert in seed]
    if len(seed) > cap:
        raise ValueError("seed is larger than the resident cap")
    if any(expert < 0 or expert >= PER_DIE for expert in seed):
        raise ValueError("replay_one_owner keeps one owner")
    lives = (int(fixed),) if fixed is not None else tuple(half_lives)
    served = {expert: ((index + 1) / 8.0, 0) for index, expert in enumerate(seed)}
    adapt = AdaptiveEvict(
        n_layers=1,
        n_owners=1,
        half_lives=lives,
        window=window,
        caps=[[len(seed)]],
        seed_residents=[[seed]],
        seed_heats=[served],
        clock=0,
        native=native,
    )
    residents = set(seed)
    pending = None
    misses = []
    chosen = []
    clock = 0
    for row in rows:
        if pending is not None and pending not in residents:
            if len(residents) >= cap:
                victim = min(residents, key=lambda expert: (adapt.victim_heat(0, expert, clock), expert))
                residents.remove(victim)
            if len(residents) < cap:
                residents.add(pending)
        row_misses = 0
        for expert in row:
            if int(expert) not in residents:
                row_misses += 1
        misses.append(row_misses)
        clock += 1
        for expert in row:
            expert = int(expert)
            _bump(served, expert, clock, SERVED_DECAY)
            adapt.observe(0, expert, clock)
        chosen.append(adapt.choose(0, clock))
        taken = None
        for expert in row:
            expert = int(expert)
            if expert in residents or taken is not None:
                continue
            coldest = min(
                (_read(served, resident, clock, SERVED_DECAY) for resident in residents),
                default=-ADMISSION_MARGIN,
            )
            if _read(served, expert, clock, SERVED_DECAY) > coldest + ADMISSION_MARGIN:
                taken = expert
        pending = taken
    return {"misses": misses, "chosen": chosen, "total": sum(misses)}
