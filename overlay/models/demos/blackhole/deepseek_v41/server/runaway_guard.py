"""Default-off guard for a thinking block that is not moving toward ``</think>``.

``QWEN38_DS41_GUARD=1`` scores the open think after ``QWEN38_DS41_GUARD_MIN_TOKENS``
(default 2048) and again every ``QWEN38_DS41_GUARD_EVERY`` tokens (default 64).
``QWEN38_DS41_GUARD_PATIENCE`` weak checks in a row (default 4) tell the session
to force ``</think>`` and the nudge sentence. The switch is off unless it is ``1``.

``QWEN38_DS41_GUARD_ACT=1`` (default off) makes that fire end in an action. When
the request has tools, the session also forces the V4.1 calls opener so the
next tokens are a tool call. A guard-fired reply that repeats a block of 8 or
more tokens, three times or more, stops at the first copy of that block.

The live score is the rank and pool probability of the close token, kept as a
window best, a running max, and a trend, times how long the think has already
run. A high score means "not converging". The line is 0.5. A file in
``QWEN38_DS41_GUARD_MODEL`` replaces that score when its features are on the host.
The final hidden state is not copied back in this serving tree, so a hidden
file falls back to the host score until a probe leaves a host vector.
"""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

from ..tt.fidelity import CLOSE_TOKEN, close_rank, close_rank_dense, env_int, env_on, env_str

# The sentence that rescued stuck deliberation. Loops are left to the repeat check.
NUDGE_TEXT = "I will take the next concrete step now.\n"
# DeepSeek tool-call markers. The close prefix is enough; the sampler's full
# close string starts with it. Kept here so this module does not import torch.
MARKUP_OPEN = "<｜DSML｜"
MARKUP_CLOSE_PREFIX = "</｜DSML｜"
HOST_THRESHOLD = 0.5
_TREND_EPS = 1e-6
_HOST_FEATURES = (
    "close_log_prob",
    "close_log_rank",
    "top_prob",
    "entropy",
    "running_max_prob",
    "trend",
    "log_think_tokens",
    "window_best",
)
_HOST_FEATURE_SET = set(_HOST_FEATURES)


def closeness(rank, prob):
    """How near ``</think>`` is. Rank 1 is 1. A missing rank is 0 unless ``prob`` says otherwise.

    The pool probability and ``1/rank`` are combined with max. A rank-1 token
    with a small pool-softmax is still converging.
    """
    rank_score = 0.0
    if rank is not None and rank >= 1:
        rank_score = 1.0 / float(rank)
    prob_score = 0.0
    if prob is not None:
        prob_score = max(0.0, min(1.0, float(prob)))
    return max(rank_score, prob_score)


def _as_list(values):
    if hasattr(values, "detach"):
        values = values.detach()
    if hasattr(values, "tolist"):
        values = values.tolist()
    return list(values)


def signal_from_pool(values, ids, token=CLOSE_TOKEN):
    """Rank and pool-softmax of ``token``, plus the pool's top probability and entropy.

    Scores are deduped by id (best score wins) before the softmax, matching
    ``close_rank``. This is not a full-vocabulary probability. An empty pool
    returns None (no information). A pool that lacks the token returns rank
    None and probability 0, which is a real weak signal.
    """
    scores = _as_list(values)
    names = [int(item) for item in _as_list(ids)]
    width = min(len(scores), len(names))
    best = {}
    for index in range(width):
        value = float(scores[index])
        if value != value or value in (float("inf"), float("-inf")):
            continue
        name = names[index]
        current = best.get(name)
        if current is None or value > current:
            best[name] = value
    if not best:
        return None
    peak = max(best.values())
    weights = {name: math.exp(value - peak) for name, value in best.items()}
    total = sum(weights.values())
    if not total:
        return None
    probs = {name: weight / total for name, weight in weights.items()}
    top_prob = max(probs.values())
    entropy = 0.0
    for prob in probs.values():
        if prob > 0.0:
            entropy -= prob * math.log(prob)
    rank = close_rank(list(best.values()), list(best.keys()), token)
    return {
        "rank": rank,
        "prob": 0.0 if rank is None else float(probs.get(int(token), 0.0)),
        "top_prob": float(top_prob),
        "entropy": float(entropy),
    }


def _best_pool_signal(pools):
    best = None
    best_c = -1.0
    for pool in pools:
        if not pool or len(pool) < 2:
            continue
        sig = signal_from_pool(pool[0], pool[1], CLOSE_TOKEN)
        if sig is None:
            continue
        score = closeness(sig.get("rank"), sig.get("prob"))
        if score > best_c:
            best, best_c = sig, score
    return best


def _best_logit_signal(logits):
    """Rank only. A full-vocabulary softmax is the expensive path and is not taken."""
    shape = getattr(logits, "shape", None)
    if shape is not None:
        width = int(shape[0])
        row_at = logits.__getitem__
    else:
        logits = list(logits)
        width = len(logits)
        row_at = logits.__getitem__
    best = None
    best_c = -1.0
    for row in range(width):
        rank = close_rank_dense(row_at(row), CLOSE_TOKEN)
        score = closeness(rank, None)
        if score > best_c:
            best, best_c = {"rank": rank, "prob": None}, score
    return best


def note_from_verify(result, *, want, read_pool):
    """Best close signal from one verify, or None when the batch has no information.

    Candidate pools are cheap and are always used. Full logits or one pool
    readback run only when ``want`` is set (the batch that lands on a check).
    ``read_pool`` returns those pools, or None.
    """
    candidates = getattr(result, "candidates", None)
    if candidates:
        return _best_pool_signal(candidates)
    if want:
        logits = getattr(result, "logits", None)
        if logits is not None:
            return _best_logit_signal(logits)
        extra = read_pool() if read_pool is not None else None
        if extra:
            return _best_pool_signal(extra)
    predictions = getattr(result, "predictions", None) or []
    for token in predictions:
        try:
            if int(token) == CLOSE_TOKEN:
                return {"rank": 1, "prob": None}
        except (TypeError, ValueError):
            continue
    return None


def committed_verify(result, consumed):
    """The verify rows whose tokens were committed.

    A speculative verify also carries the rows the sampler rejected. Scoring
    the best ``</think>`` across those rows treats a discarded draft as the
    think closing. ``consumed`` is the number of committed tokens. ``None``
    leaves ``result`` unchanged.
    """
    if consumed is None or result is None:
        return result
    try:
        kept = int(consumed)
    except (TypeError, ValueError):
        return result
    if kept < 1:
        kept = 1
    pools = getattr(result, "candidates", None)
    if pools:
        return SimpleNamespace(candidates=list(pools)[:kept], logits=None, predictions=None)
    logits = getattr(result, "logits", None)
    if logits is not None:
        try:
            sliced = logits[:kept]
        except Exception:
            return result
        return SimpleNamespace(candidates=None, logits=sliced, predictions=None)
    predictions = getattr(result, "predictions", None)
    if predictions:
        return SimpleNamespace(candidates=None, logits=None, predictions=list(predictions)[:kept])
    return result


def prompt_thinking(token_ids, template):
    """True when the prompt still has an unmatched think-start token."""
    start = getattr(template, "think_start_id", None)
    end = getattr(template, "think_end_id", None)
    if start is None:
        return False
    open_ = False
    for token in token_ids:
        if token == start:
            open_ = True
        elif end is not None and token == end:
            open_ = False
    return open_


def encode_literal(template, text, label):
    """Token ids for ``text``. Raises before any engine call when encoding is unusable."""
    encode = getattr(template, "encode", None)
    if encode is None:
        raise ValueError(f"runaway guard needs a template that encodes the {label}")
    try:
        raw = encode(text, add_special_tokens=False)
    except TypeError:
        raw = encode(text)
    ids = [int(token) for token in list(raw)]
    if not ids:
        raise ValueError(f"runaway guard {label} encoded to no tokens")
    end = getattr(template, "think_end_id", None)
    eos = getattr(template, "eos_token_id", None)
    if end is not None and end in ids:
        raise ValueError(f"runaway guard {label} contains the think-end token")
    if eos is not None and eos in ids:
        raise ValueError(f"runaway guard {label} contains the end-of-sequence token")
    decode = getattr(template, "decode", None)
    if decode is not None:
        try:
            got = decode(ids, skip_special_tokens=False)
        except TypeError:
            got = decode(ids)
        if got != text:
            raise ValueError(f"runaway guard {label} does not round-trip")
    return ids


def encode_nudge(template):
    """Token ids for ``NUDGE_TEXT``. Raises before any engine call when encoding is unusable."""
    return encode_literal(template, NUDGE_TEXT, "nudge")


def encode_calls_open(template):
    """Token ids for the V4.1 calls opener the grammar and the parser both use."""
    from .protocol import CALLS_START

    return encode_literal(template, CALLS_START, "tool-call opener")


def repetition_start(tokens, min_period=8, repeats=3):
    """Index of the first copy in a suffix that repeats, or None.

    The block is at least ``min_period`` tokens and occurs at least ``repeats``
    times back to back, ending at the last token. The index is that run's first
    copy, so the caller can drop the loop and keep the preamble.
    """
    items = list(tokens)
    count = len(items)
    if repeats < 2 or min_period < 1 or count < min_period * repeats:
        return None
    last = items[-1]
    for period in range(min_period, count // repeats + 1):
        if items[count - 1 - period] != last or items[count - 1 - 2 * period] != last:
            continue
        block = items[count - period : count]
        if items[count - 2 * period : count - period] != block:
            continue
        if items[count - 3 * period : count - 2 * period] != block:
            continue
        copies = 3
        while count - (copies + 1) * period >= 0:
            earlier = items[count - (copies + 1) * period : count - copies * period]
            if earlier != block:
                break
            copies += 1
        return count - copies * period
    return None


def _sigmoid(logit):
    if logit >= 0.0:
        z = math.exp(-logit)
        return 1.0 / (1.0 + z)
    z = math.exp(logit)
    return z / (1.0 + z)


def _logit(vector, mean, scale, coefficient, intercept):
    total = float(intercept)
    for index, value in enumerate(vector):
        denom = float(scale[index]) or 1.0
        total += ((float(value) - float(mean[index])) / denom) * float(coefficient[index])
    return total


def _host_features(guard):
    prob = guard.last_prob
    rank = guard.last_rank
    return {
        "close_log_prob": math.log(prob) if prob is not None and prob > 0.0 else 0.0,
        "close_log_rank": math.log1p(rank) if rank is not None and rank >= 1 else 0.0,
        "top_prob": 0.0 if guard.last_top_prob is None else float(guard.last_top_prob),
        "entropy": 0.0 if guard.last_entropy is None else float(guard.last_entropy),
        "running_max_prob": float(guard.running_max_prob),
        "trend": float(guard._window_best - guard._prev_window_best),
        "log_think_tokens": math.log(guard.tokens) if guard.tokens > 0 else 0.0,
        "window_best": float(guard._window_best),
    }


class GuardModel:
    """A logistic file. ``polarity`` ``close`` stores ``1 - p`` so a high score is a runaway."""

    def __init__(self, mean, scale, coefficient, intercept, features, polarity, threshold):
        self.mean = [float(value) for value in mean]
        self.scale = [float(value) for value in scale]
        self.coefficient = [float(value) for value in coefficient]
        self.intercept = float(intercept)
        self.features = list(features)
        self.polarity = polarity
        self.threshold = None if threshold is None else float(threshold)
        width = len(self.coefficient)
        if len(self.mean) != width or len(self.scale) != width:
            raise ValueError("guard model mean, scale, and coefficient lengths differ")
        if not self.features or len(self.features) != width and self.features != ["hidden"]:
            raise ValueError("guard model features do not match the coefficient")
        hidden = "hidden" in self.features
        if hidden and self.features != ["hidden"]:
            raise ValueError("guard model mixes hidden state with host features")
        if not hidden:
            unknown = [name for name in self.features if name not in _HOST_FEATURE_SET]
            if unknown or len(self.features) != width:
                raise ValueError("guard model features are not host signals: %s" % (unknown,))
        if polarity not in ("close", "runaway"):
            raise ValueError("guard model polarity must be close or runaway")
        self.hidden = hidden

    def applies(self, guard):
        if not self.hidden:
            return True
        row = guard.hidden
        return isinstance(row, (list, tuple)) and len(row) == len(self.coefficient)

    def runaway_score(self, guard):
        if self.hidden:
            vector = [float(value) for value in guard.hidden]
        else:
            values = _host_features(guard)
            vector = [values[name] for name in self.features]
        probability = _sigmoid(_logit(vector, self.mean, self.scale, self.coefficient, self.intercept))
        if self.polarity == "runaway":
            return probability
        return 1.0 - probability


def _model_body(raw):
    """The logistic object. A stage-2 file wraps it under ``model`` and must not be calibrated."""
    if isinstance(raw, dict):
        wrapped = raw.get("model")
        if isinstance(wrapped, dict) and "coefficient" in wrapped:
            return wrapped
        if "coefficient" in raw:
            return raw
    raise ValueError("guard model file has no logistic coefficient")


def load_model(path):
    """Read one logistic JSON file. A missing or unreadable file raises."""
    try:
        with open(path, encoding="utf-8") as handle:
            raw = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError) as error:
        raise ValueError("QWEN38_DS41_GUARD_MODEL is not a readable logistic file") from error
    if not isinstance(raw, dict):
        raise ValueError("QWEN38_DS41_GUARD_MODEL is not a logistic object")
    body = _model_body(raw)
    try:
        coefficient = list(body["coefficient"])
        mean = list(body["mean"])
        scale = list(body["scale"])
        intercept = body["intercept"]
    except (KeyError, TypeError) as error:
        raise ValueError("guard model file is missing mean, scale, coefficient, or intercept") from error
    features = body.get("features")
    if features is None:
        if len(coefficient) == 65:
            features = ["hidden"]
        else:
            raise ValueError("guard model file does not name its features")
    polarity = body.get("polarity", "close")
    threshold = body.get("threshold")
    try:
        return GuardModel(mean, scale, coefficient, intercept, features, polarity, threshold)
    except (TypeError, ValueError) as error:
        raise ValueError("guard model file is not a usable logistic") from error


class RunawayGuard:
    """Host policy for one request. The session owns emission and the counters."""

    def __init__(self, *, min_tokens, every, patience, model=None):
        self.min_tokens = int(min_tokens)
        self.every = int(every)
        self.patience = int(patience)
        self.model = model
        self.tokens = 0
        self.checked_at = -1
        self.streak = 0
        self.fired = False
        self.open = True
        self.in_markup = False
        self.hidden = None
        self._window_best = 0.0
        self._prev_window_best = 0.0
        self.running_max = 0.0
        self.running_max_prob = 0.0
        self.last_rank = None
        self.last_prob = None
        self.last_top_prob = None
        self.last_entropy = None
        self.last_score = 0.0
        self.last_source = 0
        self._since = []

    def note_token(self, token):
        self.tokens += 1
        self._since.append(int(token))

    def close(self):
        self.open = False

    def due(self):
        if self.fired or not self.open or self.tokens < self.min_tokens or self.tokens == self.checked_at:
            return False
        return (self.tokens - self.min_tokens) % self.every == 0

    def tokens_until_check(self):
        """Tokens of thinking still to take before the next score, or 0 when a check is waiting.

        0 is only returned while ``due`` is true, before ``evaluate`` records the check.
        After a check the next decode is capped at ``every``.
        """
        if self.fired or not self.open:
            return 0
        if self.tokens < self.min_tokens:
            return self.min_tokens - self.tokens
        if self.due():
            return 0
        if self.checked_at == self.tokens:
            return self.every
        into = (self.tokens - self.min_tokens) % self.every
        return self.every - into

    def observe(self, signal):
        """Fold one batch. None means this batch had no close signal and is ignored."""
        if not signal:
            return
        rank = signal.get("rank")
        prob = signal.get("prob")
        if rank is not None:
            try:
                rank = int(rank)
            except (TypeError, ValueError):
                rank = None
        if prob is not None:
            prob = float(prob)
        score = closeness(rank, prob)
        if score > self._window_best:
            self._window_best = score
        if score > self.running_max:
            self.running_max = score
        if rank is not None:
            self.last_rank = rank
        if prob is not None:
            self.last_prob = prob
            if prob > self.running_max_prob:
                self.running_max_prob = prob
        if signal.get("top_prob") is not None:
            self.last_top_prob = float(signal["top_prob"])
        if signal.get("entropy") is not None:
            self.last_entropy = float(signal["entropy"])

    def host_score(self):
        """High means the think is not converging. The weights are part of the v1 contract."""
        weak = 1.0 - min(1.0, self._window_best * 3.0)
        trend = self._window_best - self._prev_window_best
        stalled = 0.0 if trend > _TREND_EPS else 1.0
        forgotten = 1.0 - min(1.0, self.running_max)
        length = min(1.0, self.tokens / float(self.min_tokens)) if self.min_tokens else 1.0
        return (0.5 * weak + 0.3 * stalled + 0.2 * forgotten) * (0.5 + 0.5 * length)

    def _score(self):
        if self.model is not None and self.model.applies(self):
            self.last_source = 2
            return float(self.model.runaway_score(self))
        self.last_source = 1
        return float(self.host_score())

    def _threshold(self):
        model = self.model
        if self.last_source == 2 and model is not None and model.threshold is not None:
            return float(model.threshold)
        return HOST_THRESHOLD

    def evaluate(self):
        """Score this boundary. True when the weak streak has reached patience."""
        self.checked_at = self.tokens
        self.last_score = self._score()
        self._prev_window_best = self._window_best
        self._window_best = 0.0
        if self.last_score >= self._threshold():
            self.streak = min(self.patience, self.streak + 1)
        else:
            self.streak = 0
        return self.streak >= self.patience

    def resolve(self, *, loop, markup):
        """``fire``, ``suppress``, ``markup``, or ``continue``. Markup keeps the streak."""
        if self.streak < self.patience:
            return "continue"
        if markup:
            return "markup"
        if loop:
            return "suppress"
        self.fired = True
        return "fire"

    def drop_chunk(self):
        self._since = []

    def refresh_markup(self, decode):
        """Update the tool-call flag from tokens since the last check, 64 ids at a time.

        A slice with neither marker leaves the flag as it was, so an opener that
        has scrolled out of the latest slice stays open until a close prefix.
        """
        ids = self._since
        self._since = []
        if not ids or decode is None:
            return self.in_markup
        for start in range(0, len(ids), 64):
            try:
                text = decode(ids[start : start + 64])
            except Exception:
                continue
            if not isinstance(text, str):
                continue
            opened = text.rfind(MARKUP_OPEN)
            closed = text.rfind(MARKUP_CLOSE_PREFIX)
            if opened < 0 and closed < 0:
                continue
            self.in_markup = opened > closed
        return self.in_markup


def load_guard():
    """The request's guard, or None when the switch is off.

    Off returns before the model path is read. A bad interval or a model path
    that cannot be read raises. Call this before the engine is mutated.
    """
    if not env_on("QWEN38_DS41_GUARD"):
        return None
    every = env_int("QWEN38_DS41_GUARD_EVERY", 64)
    minimum = env_int("QWEN38_DS41_GUARD_MIN_TOKENS", 2048)
    patience = env_int("QWEN38_DS41_GUARD_PATIENCE", 4)
    if every < 1 or minimum < 1 or patience < 1:
        raise ValueError("QWEN38_DS41_GUARD_MIN_TOKENS, GUARD_EVERY, and GUARD_PATIENCE must be >= 1")
    path = env_str("QWEN38_DS41_GUARD_MODEL", "").strip()
    model = load_model(path) if path else None
    return RunawayGuard(min_tokens=minimum, every=every, patience=patience, model=model)
