"""Checkpoint context bounds and host-history allocation accounting."""

MAX_CONTEXT = 1048576


def validate_capacity(value, *, limit=MAX_CONTEXT):
    if type(limit) is not int or not 0 < limit <= MAX_CONTEXT:
        raise ValueError("invalid checkpoint context limit")
    if type(value) is not int or not 0 < value <= limit:
        raise ValueError(f"context capacity must be an integer in 1..{limit}")
    return value


def sequence_memory_bytes(capacity, *, history=0):
    """Bound persistent history buffers; exclude model weights and score scratch.

    Current checkpoint has four KV/key owners (three ratio-two, one ratio-one).
    Raw device rings and selected 512-row device buffers do not grow with context.
    """
    validate_capacity(capacity)
    if type(history) is not int or not 0 <= history <= capacity:
        raise ValueError("history must fit context capacity")
    rounded = 1 << (history - 1).bit_length() if history else 0
    parts = dict(
        kv_and_keys=3200 * max(32, rounded) if history else 0,
        live_rope=256 * max(8192, rounded),
        upstream_rope=512 * capacity,
        hash=8 * capacity,
    )
    return dict(parts, total=sum(parts.values()))
