"""CPU-only state ledger and cancellation contract checks."""

from types import SimpleNamespace
import pytest
from models.demos.blackhole.deepseek_v41.server.engines import StubEngine
from models.demos.blackhole.deepseek_v41.server.session import DS41Session


def session(script=(11, 12, 13, 14), capacity=32):
    return DS41Session(SimpleNamespace(think_end_id=99), StubEngine(script, capacity=capacity))


def test_append_only_reuses_generated_prefix_and_prefills_only_suffix():
    s = session()
    assert s.complete([1, 2], 2).token_ids == [11, 12]
    result = s.complete([1, 2, 11, 12, 3], 1)
    assert result.prefix_reused == 4
    assert result.token_ids == [13]
    assert s.engine.prefill_calls == [[1, 2], [3]]


def test_changed_prefix_resets_state():
    s = session()
    s.complete([1], 1)
    result = s.complete([2], 1)
    assert result.reset and result.prefix_reused == 0
    assert result.token_ids == [11]


def test_cancel_during_prefill_resets_partial_engine_state():
    s = session()
    polls = iter([None, None, "deadline"])
    result = s.complete([1, 2, 3], 1, should_stop=lambda: next(polls))
    assert result.finish_reason == "deadline"
    assert s.committed == s.engine.tokens == []
    assert not s.poisoned


def test_cancel_decode_keeps_matching_prefix():
    s = session()
    polls = iter([None, None, None, "shutdown"])
    result = s.complete([1], 2, should_stop=lambda: next(polls))
    assert result.finish_reason == "shutdown"
    assert s.committed == s.engine.tokens == [1, 11]


def test_disconnect_commits_delivered_token():
    s = session()

    def disconnected(token):
        raise OSError("closed")

    result = s.complete([1], 2, on_token=disconnected)
    assert result.finish_reason == "disconnected"
    assert s.committed == [1, 11]
    assert not s.poisoned


def test_capacity_refused_before_mutation():
    s = session(capacity=3)
    with pytest.raises(ValueError, match="context_length_exceeded"):
        s.complete([1, 2], 2)
    assert s.engine.prefill_calls == []


def test_thinking_budget_forces_closing_token_into_engine_state():
    s = session()
    result = s.complete([1], 3, think_budget=1)
    assert result.token_ids == [11, 99, 12]
    assert s.engine.tokens == s.committed == [1, 11, 99, 12]


def test_engine_failure_poisoned_but_invalid_sampling_is_not():
    s = session(script=())
    with pytest.raises(ValueError, match="^this DeepSeek engine decodes greedily only$"):
        s.complete([1], 1, sampling=SimpleNamespace(parameters=SimpleNamespace(temperature=1)))
    assert not s.poisoned
    assert s.engine.prefill_calls == []
    with pytest.raises(RuntimeError, match="exhausted"):
        s.complete([1], 1)
    assert s.poisoned and s.engine.poisoned


def test_cancel_during_forced_think_marker_resets_partial_state():
    class CancelAfterWrite(StubEngine):
        def prefill(self, ids, on_event=None):
            if ids == [99]:
                self.tokens.extend(ids)
                on_event()
            else:
                super().prefill(ids, on_event)

    s = DS41Session(SimpleNamespace(think_end_id=99), CancelAfterWrite([11], capacity=32))
    result = s.complete([1], 2, think_budget=0, should_stop=lambda: "deadline" if 99 in s.engine.tokens else None)
    assert result.finish_reason == "deadline"
    assert s.committed == s.engine.tokens == []


def batch_session():
    class BatchEngine(StubEngine):
        def decode_batch(self, max_tokens, stop_ids=()):
            result = []
            for _ in range(min(3, max_tokens)):
                token = self.decode_next()
                result.append(token)
                if token in stop_ids:
                    break
            return result

    return DS41Session(SimpleNamespace(think_end_id=99), BatchEngine([11, 12, 13, 14], capacity=32))


def test_batched_decode_keeps_stream_and_engine_ledger_equal():
    s = batch_session()
    observed = []
    result = s.complete([1], 4, on_token=observed.append)
    assert observed == result.token_ids == [11, 12, 13, 14]
    assert s.committed == s.engine.tokens == [1, 11, 12, 13, 14]


def test_batched_disconnect_resets_unpublished_target_rows():
    s = batch_session()

    def disconnected(token):
        raise OSError("closed")

    result = s.complete([1], 4, on_token=disconnected)
    assert result.finish_reason == "disconnected"
    assert s.committed == s.engine.tokens == []
    assert not s.poisoned


def test_batched_cancel_resets_unpublished_target_rows():
    s = batch_session()
    polls = iter([None, None, None, "deadline"])
    result = s.complete([1], 4, should_stop=lambda: next(polls))
    assert result.token_ids == [11]
    assert result.finish_reason == "deadline"
    assert s.committed == s.engine.tokens == []


def test_batched_decode_stops_before_consuming_after_eos():
    s = batch_session()
    result = s.complete([1], 4, stop_ids=(12,))
    assert result.token_ids == [11]
    assert result.finish_reason == "stop"
    assert s.committed == s.engine.tokens == [1, 11, 12]


def test_batched_decode_respects_forced_thinking_boundary():
    s = batch_session()
    result = s.complete([1], 4, think_budget=1)
    assert result.token_ids == [11, 99, 12, 13]
    assert s.committed == s.engine.tokens == [1, 11, 99, 12, 13]
