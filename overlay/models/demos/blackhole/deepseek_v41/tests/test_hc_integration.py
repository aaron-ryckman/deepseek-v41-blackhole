"""Validate the HC backend policy, coefficient layout and host split."""
from types import SimpleNamespace

import pytest
import torch

from models.demos.blackhole.deepseek_v41.tt.hc import pack_hc_constants, validate_hc_backend


def config(**changes):
    return SimpleNamespace(**dict(dict(hc_mult=4, hc_sinkhorn_iters=20, hc_eps=1e-6), **changes))


def test_fused_policy_requires_exact_supported_numerics_and_explicit_backend():
    validate_hc_backend(config(), "fused")
    validate_hc_backend(config(hc_mult=3, hc_sinkhorn_iters=8, hc_eps=1e-5), "host")
    for change in (dict(hc_mult=3), dict(hc_sinkhorn_iters=19), dict(hc_eps=2e-6)):
        with pytest.raises(ValueError, match="fused"):
            validate_hc_backend(config(**change), "fused")
    with pytest.raises(ValueError, match="backend"):
        validate_hc_backend(config(), "unknown")


def test_constants_pack_preserves_live_values_and_zeros_all_padding():
    scale, base = torch.tensor([0.25, -0.5, 1.25]), torch.arange(24, dtype=torch.float32)
    rows = pack_hc_constants(scale, base)
    for row, values in zip(rows, (scale, base)):
        assert row.shape == (1, 1, 1, 32) and row.dtype == torch.float32
        assert torch.equal(row.flatten()[: values.numel()], values)
        assert torch.count_nonzero(row.flatten()[values.numel() :]) == 0
    with pytest.raises(ValueError, match="constants"):
        pack_hc_constants(scale[:2], base)


def test_host_backend_preserves_nonfused_hc_width(monkeypatch):
    import sys
    from models.demos.blackhole.deepseek_v41.tt.hc import HyperConnections, sinkhorn_host

    values = torch.linspace(-1, 1, 15).reshape(1, 1, 15)
    tensor = SimpleNamespace(shape=(1, 1, 1, 15), dtype=torch.float32, layout="tile")
    fake = SimpleNamespace(
        float32=torch.float32,
        TILE_LAYOUT="tile",
        get_device_tensors=lambda source: [source],
        to_torch=lambda source: values,
        ReplicateTensorToMesh=lambda mesh: None,
        from_torch=lambda source, **options: source,
    )
    monkeypatch.setitem(sys.modules, "ttnn", fake)
    host = HyperConnections.__new__(HyperConnections)
    host.hc_backend, host.config, host.mesh = "host", config(hc_mult=3, hc_sinkhorn_iters=3), None
    host.scale, host.base = torch.tensor([1.0, 2.0, 3.0]), torch.arange(15).float() / 20
    actual = host.split(tensor)
    expected = sinkhorn_host(values, host.scale, host.base, hc=3, iterations=3)
    for left, right in zip(actual, expected):
        assert torch.equal(left.reshape_as(right), right)
