"""CPU engines behind a consume-on-decode session contract.

prefill appends input ids; decode_next returns and consumes one generated id.
All methods are synchronous. on_event is polled before every prefill step and
may raise to cancel. The stub can drop a token suffix. The reference window
cannot, so its rollback returns 0 and the session resets. The device engine
rewinds its own ring.
"""

from __future__ import annotations

from typing import Callable, Protocol, Sequence


class DS41Engine(Protocol):
    capacity: int
    poisoned: bool

    def reset(self) -> None: ...
    def prefill(self, token_ids: Sequence[int], on_event: Callable | None = None) -> None: ...
    def decode_next(self) -> int: ...


class StubEngine:
    def __init__(self, token_ids=(), *, capacity=8192):
        self.script = list(token_ids)
        self.capacity = capacity
        self.poisoned = False
        self.prefill_calls = []
        self.reset()

    def reset(self):
        self.tokens = []
        self.cursor = 0

    def rollback(self, keep):
        keep = int(keep)
        if keep < 0 or keep > len(self.tokens):
            return 0
        dropped = self.tokens[keep:]
        self.tokens = self.tokens[:keep]
        # decode_next consumes the script in order. Give back a suffix of that
        # script when the dropped tokens end with it, so the next decode is the
        # same token a fresh prefill of the kept list would script next.
        consumed = self.script[: self.cursor]
        give_back = 0
        while (
            give_back < len(consumed)
            and give_back < len(dropped)
            and dropped[-1 - give_back] == consumed[-1 - give_back]
        ):
            give_back += 1
        self.cursor -= give_back
        return keep

    def prefill(self, token_ids, on_event=None):
        self.prefill_calls.append(list(token_ids))
        for token in token_ids:
            if on_event:
                on_event({"phase": "prefill", "position": len(self.tokens)})
            if len(self.tokens) >= self.capacity:
                raise ValueError("engine capacity exceeded")
            self.tokens.append(int(token))

    def decode_next(self):
        if len(self.tokens) >= self.capacity:
            raise ValueError("engine capacity exceeded")
        if self.cursor >= len(self.script):
            raise RuntimeError("StubEngine scripted output exhausted")
        token = int(self.script[self.cursor])
        self.cursor += 1
        self.tokens.append(token)
        return token

    def rewind_extension(self, length):
        """Drop tokens past ``length``. The script cursor stays, so the next decode is new.

        Device engines do not implement this. Rolling a real request back rebuilds
        the KV cache from the prompt; the session does that when this hook is absent.
        """
        if type(length) is not int or length < 0 or length > len(self.tokens):
            raise ValueError("rewind length is outside the engine ledger")
        del self.tokens[length:]


class ReferenceEngine:
    def __init__(self, checkpoint, *, capacity=8192, threads=16):
        import sys
        from pathlib import Path
        import torch

        reference = Path(__file__).resolve().parents[1] / "reference"
        sys.path.insert(0, str(reference))
        from loader import load_reference

        torch.set_num_threads(threads)
        torch.manual_seed(33377335)
        self.model, self.tokenizer, self.metadata = load_reference(checkpoint, max_seq_len=capacity)
        import kernel
        import fast_kernels

        fast_kernels.register_model(self.model)
        kernel.set_mode("fast", weight_transform="exact")
        self.model.temperature = 0
        self.capacity = capacity
        self.poisoned = False
        self.reset()

    def reset(self):
        # A position-zero forward initializes all live state; rows past the new
        # position are unreachable until overwritten by the new conversation.
        self.position = 0
        self.pending = None
        self.prediction = None

    def rollback(self, keep):
        # One window of slack and no prompt snapshot. Replaying is a full prefill.
        del keep
        return 0

    def _forward(self, ids):
        import torch

        if self.position + len(ids) > self.capacity:
            raise ValueError("engine capacity exceeded")
        with torch.inference_mode():
            output, _, _ = self.model(torch.tensor([ids], dtype=torch.long), self.position)
        self.position += len(ids)
        self.prediction = int(output.reshape(-1)[-1])

    def _flush(self):
        if self.pending is not None:
            token, self.pending = self.pending, None
            self._forward([token])

    def prefill(self, token_ids, on_event=None):
        ids = list(token_ids)
        if not ids:
            return
        if self.position == 0 and self.pending is None:
            if on_event:
                on_event({"phase": "prefill", "position": 0})
            self._forward(ids)
        else:
            self._flush()
            # Upstream supports one-row continuation after the initial prefill.
            for token in ids:
                if on_event:
                    on_event({"phase": "prefill", "position": self.position})
                self._forward([token])

    def decode_next(self):
        self._flush()
        if self.prediction is None:
            raise RuntimeError("decode requires prefill")
        if self.position >= self.capacity:
            raise ValueError("engine capacity exceeded")
        token = self.prediction
        # Logically consumed immediately; its forward is deferred to the next
        # operation, matching the reference runner without an extra final step.
        self.pending = token
        return token
