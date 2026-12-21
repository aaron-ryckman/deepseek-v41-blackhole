# SPDX-License-Identifier: Apache-2.0
"""Host contracts; native concurrency gates additionally run against the built module."""

from threading import RLock
from types import SimpleNamespace

import pytest

from models.demos.blackhole.deepseek_v41.tt.moe_token_driver import (
    PreparedTokenDriver,
    ResidencyTransactions,
    physical_ids,
)


def backend():
    return SimpleNamespace(layer_id=5, residency=[[1], [97], [], []], _poisoned=False, _lock=RLock())


class HostState:
    def __init__(self, layers):
        self.mapping, self.poisoned = {}, set()

    def mutate(self, layer, callback):
        if layer in self.poisoned:
            raise RuntimeError("poisoned")
        try:
            self.mapping[layer] = callback()
        except BaseException:
            self.poisoned.add(layer)
            self.mapping.pop(layer, None)
            raise

    def poison(self, layer):
        self.poisoned.add(layer)

    def is_protected(self, layer):
        return False


@pytest.mark.parametrize("mapping", [[[97], [], [], []], [[1, 1], [], [], []], [[384], [], [], []]])
def test_physical_mapping_rejects_wrong_owner_duplicates_and_invalid_ids(mapping):
    model = backend()
    model.residency = mapping
    with pytest.raises(RuntimeError, match="physical"):
        physical_ids(model)


def test_publication_uses_physical_slots_and_poison_is_terminal():
    model = backend()
    state = ResidencyTransactions({5: model}, native_module=SimpleNamespace(NativeMoEResidency=HostState))
    assert state.native.mapping[5] == [1, 97]

    def write():
        model.residency[0] = [2]

    state.mutate(5, write)
    assert state.native.mapping[5] == [2, 97]

    def partial_failure():
        model.residency[0] = [3]
        raise IOError("partial DMA")

    with pytest.raises(IOError):
        state.mutate(5, partial_failure)
    assert 5 not in state.native.mapping
    with pytest.raises(RuntimeError, match="poisoned"):
        state.mutate(5, lambda: None)


def test_unverified_captures_are_rejected_before_native_preparation():
    serving = SimpleNamespace(backend=backend(), verified=False, traces=[])
    with pytest.raises(RuntimeError, match="capture"):
        PreparedTokenDriver([serving])


def test_distinct_backend_for_same_layer_rejected():
    one = SimpleNamespace(backend=backend(), verified=True, traces=[1, 2], verify=lambda: None)
    two = SimpleNamespace(backend=backend(), verified=True, traces=[3, 4], verify=lambda: None)
    with pytest.raises(ValueError, match="different backends"):
        PreparedTokenDriver([one, two])


def test_shared_residency_cannot_detach_live_programs():
    model = backend()
    state = ResidencyTransactions({5: model}, native_module=SimpleNamespace(NativeMoEResidency=HostState))
    state._drivers = 2
    with pytest.raises(RuntimeError, match="close prepared"):
        state.close()
    assert model._native_residency_owner is state
    state._drivers = 0
    state.close()
    assert model._native_residency_owner is None
