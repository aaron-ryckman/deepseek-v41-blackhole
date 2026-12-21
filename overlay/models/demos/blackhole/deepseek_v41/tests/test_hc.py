import torch
from models.demos.blackhole.deepseek_v41.tt.hc import sinkhorn_host, hc_pre_host, hc_post_host
from models.demos.blackhole.deepseek_v41.reference.kernel import hc_split_sinkhorn


def test_sinkhorn_matches_reference_and_mass():
    torch.manual_seed(31)
    mixes = torch.randn(1, 7, 24)
    scale = torch.tensor([0.4, -0.3, 0.2])
    base = torch.randn(24)
    actual = sinkhorn_host(mixes, scale, base)
    expected = hc_split_sinkhorn(mixes, scale, base)
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, rtol=0, atol=0)
    torch.testing.assert_close(actual[2].sum(-2), torch.ones(1, 7, 4), atol=3e-6, rtol=0)


def test_post_mix_orientation_and_previous_pre():
    x = torch.arange(4.0).reshape(1, 1, 4, 1)
    pre = torch.tensor([[[0.0, 1.0, 0.0, 0.0]]])
    assert hc_pre_host(x, pre).item() == 1
    comb = torch.zeros(1, 1, 4, 4)
    comb[0, 0, 0, 3] = 1
    actual = hc_post_host(torch.zeros(1, 1, 1), x, torch.zeros(1, 1, 4), comb)
    assert actual.flatten().tolist() == [0.0, 0.0, 0.0, 0.0]
    comb[0, 0, 2, 1] = 2
    assert hc_post_host(torch.ones(1, 1, 1), x, torch.ones(1, 1, 4), comb).flatten().tolist() == [1.0, 5.0, 1.0, 1.0]
