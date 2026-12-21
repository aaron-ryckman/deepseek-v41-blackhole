"""Host n-gram index over a session's committed tokens.

The needle is the last 4 tokens, then the last 3. A 2-gram matched often and
the copied token was usually a different branch, so it is not proposed. The
index keeps the latest occurrence and the one before it. A rollback or a
same-length restore has to rebuild: two slots cannot see a token that was
dropped and then replaced.
"""

from __future__ import annotations


class PromptLookup:
    """Rightmost n-gram continuations. ``propose`` does not read past the committed tokens."""

    orders = (4, 3)

    def __init__(self):
        self.tokens = []
        self.last = {order: {} for order in self.orders}
        self.prev = {order: {} for order in self.orders}

    def extend(self, ids):
        """Append committed ids. Callers pass only a suffix the index does not already hold."""
        for token in ids:
            self.tokens.append(int(token))
            end = len(self.tokens)
            for order in self.orders:
                if end < order:
                    continue
                key = tuple(self.tokens[end - order : end])
                previous = self.last[order].get(key)
                if previous is not None:
                    self.prev[order][key] = previous
                self.last[order][key] = end - order

    def propose(self, limit, suffix=()):
        """Up to ``limit`` tokens that followed this needle earlier in the session.

        ``suffix`` is the device drafts for this pass. They are not committed.
        The continuation is copied from the committed tokens only.
        """
        count = len(self.tokens)
        if limit <= 0 or count < 3:
            return []
        tail = tuple(int(token) for token in suffix)
        width = count + len(tail)
        for order in self.orders:
            if width < order + 1:
                continue
            if len(tail) >= order:
                key = tail[-order:]
            else:
                need = order - len(tail)
                if count < need:
                    continue
                key = tuple(self.tokens[-need:]) + tail
            start = self.last[order].get(key)
            # The needle itself has no continuation. The occurrence before it might.
            if not tail and start == count - order:
                start = self.prev[order].get(key)
            if start is None:
                continue
            origin = start + order
            if origin >= count:
                start = self.prev[order].get(key)
                if start is None:
                    continue
                origin = start + order
                if origin >= count:
                    continue
            copied = self.tokens[origin : origin + limit]
            if copied:
                return list(copied)
        return []
