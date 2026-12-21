# SPDX-License-Identifier: Apache-2.0
"""Decide when a decode pass should run again on the true experts.

The served route on the slice path is already the unbiased top-6. A miss is that
expert's own slice, so the pass becomes exact by loading those experts and
replaying, not by changing the bonus. The server's default trigger is a loop
starting: a repeated n-gram, or a pass that emits far more tokens than the
recent ones. A positive margin or top probability also replays an uncertain
pass. Callers log every trip.
"""

from __future__ import annotations

from math import exp


DEFAULT_MARGIN = 0.0
DEFAULT_TOP_PROB = 0.0
DEFAULT_NGRAM = 8
WINDOW = 128
JUMP_TOKENS = 6
JUMP_FACTOR = 2.0
JUMP_HISTORY = 4
JUMP_WINDOW = 8


def pool_top(values):
    """Return ``(top1 - top2, softmax top-1)`` over one row's reported logits.

    A single reported logit has margin 0: there is no visible runner-up. Ties
    also have margin 0. The probability is over the reported pool, not the
    whole vocabulary.
    """
    values = [float(value) for value in values]
    if not values:
        return 0.0, 0.0
    best = max(values)
    # Skip the first maximum so a tie stays at margin 0 and a lone logit has no runner-up.
    runner = None
    taken = False
    for value in values:
        if value == best and not taken:
            taken = True
            continue
        if runner is None or value > runner:
            runner = value
    margin = 0.0 if runner is None else best - runner
    weights = [exp(value - best) for value in values]
    total = sum(weights)
    return margin, (max(weights) / total if total else 0.0)


def row_is_doubt(values, margin, top_prob):
    """True when this pool's top two are close, or its top token is unlikely."""
    if not values:
        return False
    gap, prob = pool_top(values)
    return gap < margin or prob < top_prob


def doubt_rows(pools, margin, top_prob, limit):
    """Row indexes inside ``limit`` whose reported pool is an uncertain decision."""
    found = []
    for row, pool in enumerate(pools[:limit]):
        values = pool[0] if pool else ()
        if row_is_doubt(values, margin, top_prob):
            found.append(row)
    return found


def slice_confidence(pools, pre_ids, post_ids):
    """Each slice row's margin and top probability, and whether the replay's top id differs.

    ``pre_ids`` is the slice pass. ``post_ids`` is the replay. Both are argmax ids.
    A row with an empty pool is omitted.
    """
    found = []
    for index, pool in enumerate(pools):
        values = pool[0] if pool else ()
        if not values:
            continue
        gap, prob = pool_top(values)
        pre = pre_ids[index] if index < len(pre_ids) else None
        post = post_ids[index] if index < len(post_ids) else None
        found.append(
            dict(
                gap=round(float(gap), 4),
                prob=round(float(prob), 4),
                pre=None if pre is None else int(pre),
                post=None if post is None else int(post),
                flip=pre is not None and post is not None and int(pre) != int(post),
            )
        )
    return found


def _pool_argmax(values, ids):
    """The top id, using a row's own argmax when it has one.

    A raw list is ranked by ``value`` when a score carries that attribute, so
    the comparison does not call ``float`` on the pool. An empty row has no top.
    """
    if values is None or ids is None:
        return None
    try:
        size = len(values)
        id_size = len(ids)
    except TypeError:
        return None
    if size == 0 or id_size == 0:
        return None
    argmax = getattr(values, "argmax", None)
    if argmax is not None:
        index = int(argmax())
    else:
        index = max(range(size), key=lambda i: getattr(values[i], "value", values[i]))
    if index < 0 or index >= id_size:
        return None
    return int(ids[index])


def _written_place(values, ids, written_id):
    """Top-two gap, and how far the written id sits below the best logit.

    Only a mismatch calls this. ``off`` is that distance. ``rank`` is 1-based.
    Both stay empty when the written id is not in the pool.
    """
    scored = [float(value) for value in values]
    id_list = [] if ids is None else [int(token) for token in ids]
    gap, prob = pool_top(scored)
    best = None
    written_logit = None
    for index, score in enumerate(scored):
        if best is None or score > best:
            best = score
        token = id_list[index] if index < len(id_list) else None
        if token == written_id and (written_logit is None or score > written_logit):
            written_logit = score
    off = rank = None
    if written_logit is not None and best is not None:
        off = round(best - written_logit, 4)
        rank = 1 + sum(score > written_logit for score in scored)
    return round(float(gap), 4), round(float(prob), 4), off, rank


def written_against_argmax(pools, written, argmax_ids=None):
    """Each committed token against that row's argmax.

    ``written`` is what the pass committed. The gap, the top probability, the
    written id's own distance, and its rank are filled only when that id differs
    from the argmax, so a matching row does not walk the pool into Python floats.
    A row with no pool uses ``argmax_ids`` when the list has one, and otherwise
    treats the written id as the argmax.
    """
    if pools is None:
        pools = ()
    if argmax_ids is None:
        argmax_ids = ()
    found = []
    for index, token in enumerate(written):
        written_id = int(token)
        pool = pools[index] if index < len(pools) else None
        values = ids = None
        if pool:
            values = pool[0]
            ids = pool[1] if len(pool) > 1 else None
        top = _pool_argmax(values, ids)
        if top is None and index < len(argmax_ids) and argmax_ids[index] is not None:
            top = int(argmax_ids[index])
        if top is None:
            top = written_id
        matched = top == written_id
        gap = prob = off = rank = None
        if not matched and values is not None:
            try:
                has_values = len(values) > 0
            except TypeError:
                has_values = False
            if has_values:
                gap, prob, off, rank = _written_place(values, ids, written_id)
        found.append(
            dict(
                argmax=top,
                written=written_id,
                match=matched,
                gap=gap,
                prob=prob,
                off=off,
                rank=rank,
            )
        )
    return found


def ngram_repeat(tokens, n, window=WINDOW):
    """True when the last ``n`` tokens already occur earlier in the recent window."""
    if n < 1:
        return False
    recent = list(tokens[-window:]) if window else list(tokens)
    if len(recent) < n * 2:
        return False
    gram = tuple(recent[-n:])
    # The search stops before the gram's last token, so the gram cannot match itself.
    haystack = recent[:-1]
    for start in range(len(haystack) - n + 1):
        if tuple(haystack[start : start + n]) == gram:
            return True
    return False


def _median(values):
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def pass_jump(lengths, this_count, tokens=JUMP_TOKENS, factor=JUMP_FACTOR):
    """True when this pass emits far more tokens than the recent passes.

    Needs a few passes first, so the opening of a request is not a jump.
    """
    if len(lengths) < JUMP_HISTORY:
        return False
    return this_count >= tokens and this_count >= factor * _median(lengths[-JUMP_WINDOW:])


def jump_confirms(jump, seen):
    """A long accept is a redo only after an earlier pass in this reply jumped.

    That earlier jump does not have to be the pass just before this one. One
    long accept is a draft streak. A second one in the same reply is the loop.
    An n-gram that already appeared is its own reason and does not need this.
    """
    return bool(jump and seen)


def jump_start_rows(count):
    """Row indexes a jump redo should load.

    Accepted tokens are a prefix, so the long run starts at row 0. Later rows
    of that pass are the run that followed, and they stay on their slices.
    """
    if count < 1:
        return ()
    return (0,)


def leading_accept(top_ids, proposals):
    """How many leading drafts equal that row's top token."""
    accepted = 0
    for top, draft in zip(top_ids, proposals):
        if top != draft:
            break
        accepted += 1
    return accepted


def exact_reason(*, exact_decode, doubt, ngram, jump):
    """A ``+``-joined reason, or ``\"\"`` when this pass stays approximate."""
    parts = []
    if exact_decode:
        parts.append("exact-decode")
    if doubt:
        parts.append("doubt")
    if ngram:
        parts.append("ngram")
    if jump:
        parts.append("jump")
    if not exact_decode and not (doubt or ngram or jump):
        return ""
    return "+".join(parts)


def experts_to_load(true_rows, selected_rows, first_rows=(), limit=None, ranks=None, rows=None):
    """``(layer, expert)`` for true picks the full bank did not hold.

    ``true_rows`` / ``selected_rows`` are ``[layer][row][picks]`` after the route
    book. Picks are in gate-weight order, highest first. On the slice path the
    difference is the sliced expert, not the spare id written into the selected
    buffer. ``ranks`` keeps only that many leading picks per layer and row, so
    2 loads a miss at rank 1 or 2 and leaves a rank-6 miss on its slice. Doubt
    rows come first. Rows at or past ``limit`` are padding and are not loaded.
    ``rows`` loads only that list, so a jump can keep the row where it started
    and leave the rest of the pass on slices. Each pair is returned once.
    """
    if not true_rows or not selected_rows:
        return []
    width = min(len(true_rows), len(selected_rows))
    row_count = min((len(true_rows[layer]) for layer in range(width)), default=0)
    if limit is None:
        limit = row_count
    limit = max(0, min(int(limit), row_count))
    if rows is not None:
        order = []
        seen_rows = set()
        for row in rows:
            if 0 <= row < limit and row not in seen_rows:
                seen_rows.add(row)
                order.append(row)
    else:
        first = [row for row in first_rows if 0 <= row < limit]
        order = first + [row for row in range(limit) if row not in set(first)]
    loaded, seen = [], set()
    for row in order:
        for layer in range(width):
            true = true_rows[layer][row]
            selected = selected_rows[layer][row]
            held = set(selected)
            for index, expert in enumerate(true):
                if ranks is not None and index >= ranks:
                    break
                key = (layer, int(expert))
                if expert not in held and key not in seen:
                    seen.add(key)
                    loaded.append(key)
    return loaded
