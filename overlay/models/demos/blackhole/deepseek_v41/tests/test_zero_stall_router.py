"""Resident-only routing preserves unbiased weights and true demand routes."""

import torch
import pytest
from types import SimpleNamespace as NS


def test_resident_mask_guarantees_selection_even_with_huge_nonresident_scores():
    from models.demos.blackhole.deepseek_v41.tt.moe_residency_bias import selection_bias, biased_routes

    scores = torch.full((384,), 1e30)
    resident = torch.zeros(384, dtype=torch.bool)
    resident[90:96] = True
    scores[90:96] = torch.arange(1, 7).float()
    base = torch.linspace(-0.1, 0.1, 384)
    effective, _ = selection_bias(base, None, resident, resident_only=True)
    assert torch.isneginf(effective[~resident]).all()
    assert torch.equal(effective[resident], base[resident])
    weights, picks, _ = biased_routes(scores, base, resident, resident_only=True)
    assert resident[picks].all()
    torch.testing.assert_close(weights, scores[picks] / scores[picks].sum() * 1.5)
    with pytest.raises(ValueError, match="six"):
        selection_bias(base, None, torch.zeros(384, dtype=torch.bool), resident_only=True)


def test_exact_zero_keeps_existing_bias_without_mask():
    from models.demos.blackhole.deepseek_v41.tt.moe_residency_bias import selection_bias

    base = torch.linspace(-1, 1, 384)
    effective, mean = selection_bias(base, None, None, epsilon=0)
    assert torch.equal(base, effective) and mean is None


def test_zero_stall_activation_is_decode_only_and_reversible(monkeypatch):
    from threading import RLock
    from models.demos.blackhole.deepseek_v41.tt import serving_bias

    events = []

    class Controller:
        epsilon = 0
        resident_only = False
        base_bias = torch.zeros(384)

        def publish(self, backend, *, cq_id):
            events.append(("publish", self.resident_only))

    controller = Controller()
    monkeypatch.setattr(serving_bias, "_make_controller", lambda *a, **kw: controller)
    router = NS()

    def enable(base):
        events.append(("allocate",))
        router._true_bias = object()
        router._zero_stall = True

    router.enable_zero_stall = enable
    backend = NS(
        router=router, _lock=RLock(), _poisoned=False, _membership_current=True, residency=[list(range(6)), [], [], []]
    )
    serving_bias.install_serving_bias(backend, torch.zeros(384), 0, zero_stall=True)
    assert events == [("publish", False)]
    serving_bias.enable_zero_stall(backend)
    assert controller.resident_only and router._zero_stall
    drive = NS(residency_bias=0, model=NS(blocks=[NS(ffn=NS(backend=backend))]))
    active_snapshot = serving_bias.bias_provenance(drive)
    serving_bias.disable_zero_stall(backend)
    assert active_snapshot["policy"]["zero_stall_active"] is True
    assert active_snapshot["policy"]["mode"] == "resident-only"
    assert not controller.resident_only and not router._zero_stall
    assert backend.residency_bias_metadata["exact"]
    serving_bias.enable_zero_stall(backend)
    assert events.count(("allocate",)) == 1


def test_bias_provenance_is_immutable_across_later_publications():
    from models.demos.blackhole.deepseek_v41.tt.serving_bias import bias_provenance

    policy = dict(epsilon=0.005, zero_stall_active=True, nested={"owners": [31, 31]})
    backend = NS(residency_bias_metadata=policy)
    drive = NS(residency_bias=0.005, model=NS(blocks=[NS(ffn=NS(backend=backend))]))
    captured = bias_provenance(drive)
    policy["zero_stall_active"] = False
    policy["nested"]["owners"][0] = 32
    assert captured["policy"]["zero_stall_active"] is True
    assert captured["policy"]["nested"]["owners"] == [31, 31]
    assert captured["requested_epsilon"] == 0.005 and captured["resolved_backend_count"] == 1
