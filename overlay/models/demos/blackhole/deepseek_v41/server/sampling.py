# SPDX-License-Identifier: Apache-2.0
"""Temperature and nucleus sampling over the candidates the cards report for each verified row.

The cards keep the eight largest logits of each scanning core's vocabulary share (16 cores a card, 512 a row over four
cards), so the pool always holds the true top 8; past that it is the plausible head of the row, not the whole row.
``top_k`` 0 samples over the whole pool. Penalties follow the shared server's rules: presence and frequency over the
request's output, repetition over prompt and output.

``greedy_markup`` takes the argmax instead of a draw from the first ``<｜DSML｜`` tag of a tool-call block until
``</｜DSML｜ calls>`` closes it: reasoning and text are sampled, the call's markup and arguments are not, so one unlikely
token cannot break the structure the server parses.

Speculative verification stays exact: each verified row draws its own token from the target's distribution, and a
draft is kept only while it equals the row's draw (a draft is a point mass, so this is the standard accept rule).
A draft that breaks an attached DSML grammar is rejected the same way. With no grammar the check is equality.
``min_p`` drops tokens below ``min_p`` times the top probability before that draw, so the accept sees the same
truncated distribution.
"""

from __future__ import annotations

from collections import Counter

import torch

from ..tt.fidelity import note_dsml

# DeepSeek's recommended sampling for V4.1 (model card): temperature 1.0, top_p 1.0, no top-k.
DEFAULT_TEMPERATURE = 1.0
DEFAULT_TOP_P = 1.0
MARKUP_OPEN = "<｜DSML｜"
MARKUP_CLOSE = "</｜DSML｜ calls>"
WINDOW = 64


class DS41Sampler:
    def __init__(
        self,
        parameters,
        generator,
        prompt_ids=(),
        *,
        vocab_size=None,
        decode=None,
        greedy_markup=False,
        dsml=None,
        encode=None,
    ):
        self.temperature = float(parameters.temperature)
        if not self.temperature > 0:
            raise ValueError("a sampler needs a positive temperature")
        self.top_p = float(parameters.top_p)
        self.top_k = int(parameters.top_k)
        self.min_p = float(getattr(parameters, "min_p", 0.0))
        self.presence = float(getattr(parameters, "presence_penalty", 0.0))
        self.frequency = float(getattr(parameters, "frequency_penalty", 0.0))
        self.repetition = float(getattr(parameters, "repetition_penalty", 1.0))
        self.generator = generator
        self.vocab_size = vocab_size
        self.output = Counter()
        self.prompt = set(prompt_ids) if self.repetition != 1.0 else set()
        self.draws = 0
        if greedy_markup and decode is None:
            raise ValueError("greedy markup needs a token decoder")
        if dsml is not None and decode is None:
            raise ValueError("a DSML grammar needs a token decoder")
        self.decode, self.greedy_markup = decode, greedy_markup
        self.dsml, self.encode = dsml, encode
        self._piece_cache = {}
        self.window, self.in_markup = "", False
        self.greedy_rows = 0

    def restart_reply(self):
        """Drop penalty and grammar state for a reply that will be drawn again.

        Draw counts and the decoded-piece cache stay. They are not part of the reply.
        """
        self.output = Counter()
        self.window, self.in_markup = "", False
        if self.dsml is not None:
            self.dsml.reset()

    def emitted(self, token):
        """The session reports every token the client receives, for the penalties and the markup state."""
        self.output[token] += 1
        if self.greedy_markup:
            self.window, self.in_markup = self._advance(self.window, self.in_markup, token)
        if self.dsml is not None:
            self.dsml.feed(self._piece(token))

    def _piece(self, token):
        token = int(token)
        piece = self._piece_cache.get(token)
        if piece is None:
            piece = self.decode(token)
            self._piece_cache[token] = piece
        return piece

    def _constraint_view(self, earlier):
        """A grammar positioned after ``earlier``, or ``None`` when this draw is free.

        Outside a calls block, and with no earlier tokens this pass, this does not
        decode. Structural positions clone the grammar so the check is side-effect free.
        """
        grammar = self.dsml
        if grammar is None:
            return None
        if not earlier and not grammar.constraining():
            return None
        view = grammar.clone()
        if earlier and not view.feed("".join(self._piece(token) for token in earlier)):
            return None
        if not view.constraining():
            return None
        return view

    def _apply_mask(self, view, values, tokens):
        # Each kept candidate is one cached decode plus a walk of that short string.
        # The pool is the row's candidate head, at most 512. No device work.
        keep = []
        rejects = 0
        for index, token in enumerate(tokens.tolist()):
            if view.allows(self._piece(token)):
                keep.append(index)
            else:
                rejects += 1
        note_dsml(dsml_constrained_tokens=1, dsml_mask_rejects=rejects)
        if not keep:
            return values, tokens, self._forced_id(view)
        picked = torch.tensor(keep, dtype=torch.long, device=values.device)
        return values[picked], tokens[picked], None

    def _forced_id(self, view):
        """First token of the one legal tag, when the pool has none of it."""
        literal = view.forced_literal()
        encode = self.encode
        if not literal or encode is None:
            return None
        try:
            encoded = encode(literal, add_special_tokens=False)
        except TypeError:
            encoded = encode(literal)
        ids = _id_list(encoded)
        if not ids:
            return None
        first = ids[0]
        if view.allows(self._piece(first)):
            return first
        return None

    def draft_allowed(self, draft, earlier=()):
        """False when an equal draft is illegal structure. Counts that reject."""
        view = self._constraint_view(earlier)
        if view is None:
            return True
        if view.allows(self._piece(draft)):
            return True
        note_dsml(dsml_mask_rejects=1)
        return False

    def _advance(self, window, inside, token):
        """The rolling text tail and whether a tool-call block is open after ``token``: the later marker wins."""
        window = (window + self.decode(token))[-WINDOW:]
        opened, closed = window.rfind(MARKUP_OPEN), window.rfind(MARKUP_CLOSE)
        if opened >= 0 or closed >= 0:
            inside = opened > closed
        return window, inside

    def _markup(self, earlier):
        window, inside = self.window, self.in_markup
        for token in earlier:
            window, inside = self._advance(window, inside, token)
        return inside

    def choose(self, values, tokens, earlier=()):
        """One draw from a row's candidates; ``earlier`` are this pass's tokens before the row (accepted if it is used)."""
        values = values.to(torch.float64)
        tokens = tokens.to(torch.int64)
        if self.vocab_size is not None:
            keep = tokens < self.vocab_size
            values, tokens = values[keep], tokens[keep]
        if self.dsml is not None:
            # One check when the grammar is idle. The mask runs only inside a calls block.
            view = self._constraint_view(earlier)
            if view is not None:
                values, tokens, forced = self._apply_mask(view, values, tokens)
                if forced is not None:
                    self.draws += 1
                    return forced
        if self.greedy_markup and self._markup(earlier):
            # The argmax as the cards' greedy scan picks it: the largest value, the lowest id on a tie.
            best = values.max()
            self.greedy_rows += 1
            return int(tokens[values == best].min())
        if self.presence or self.frequency or self.repetition != 1.0:
            values = self._penalize(values, tokens, earlier)
        order = torch.argsort(values, descending=True, stable=True)
        values, tokens = values[order], tokens[order]
        if self.top_k:
            values, tokens = values[: self.top_k], tokens[: self.top_k]
        probabilities = torch.softmax(values / self.temperature, dim=0)
        keep = torch.ones_like(probabilities, dtype=torch.bool)
        if self.min_p:
            keep &= probabilities >= self.min_p * probabilities[0]
        if self.top_p < 1.0:
            # The smallest head whose mass reaches top_p: a token stays if the mass before it is under top_p.
            before = torch.cumsum(probabilities, dim=0) - probabilities
            keep &= before < self.top_p
        probabilities = torch.where(keep, probabilities, torch.zeros_like(probabilities))
        pick = int(torch.multinomial(probabilities.float(), 1, generator=self.generator))
        self.draws += 1
        return int(tokens[pick])

    def _penalize(self, values, tokens, earlier):
        counts = Counter(self.output)
        counts.update(earlier)
        values = values.clone()
        for i, token in enumerate(tokens.tolist()):
            seen = counts.get(token, 0)
            if self.repetition != 1.0 and (seen or token in self.prompt):
                values[i] = values[i] / self.repetition if values[i] > 0 else values[i] * self.repetition
            if seen:
                values[i] -= self.presence + self.frequency * seen
        return values


def _id_list(encoded):
    if encoded is None or isinstance(encoded, str):
        return ()
    if isinstance(encoded, int):
        return (encoded,)
    if isinstance(encoded, dict) and "input_ids" in encoded:
        encoded = encoded["input_ids"]
    elif hasattr(encoded, "input_ids"):
        encoded = encoded.input_ids
    if hasattr(encoded, "tolist"):
        encoded = encoded.tolist()
    if isinstance(encoded, int):
        return (encoded,)
    return tuple(int(item) for item in encoded)


def draft_matches(draw, draft, sampler, earlier=()):
    """True when a point-mass draft equals the row's draw and the grammar allows it.

    ``dsml is None`` compares token IDs directly. An illegal structural
    draft is a mismatch even when it is the token the sampler drew.
    """
    if draw != draft:
        return False
    if sampler is None or getattr(sampler, "dsml", None) is None:
        return True
    return sampler.draft_allowed(draft, earlier)
