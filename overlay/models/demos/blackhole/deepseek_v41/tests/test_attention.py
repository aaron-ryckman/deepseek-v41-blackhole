import torch
from models.demos.blackhole.deepseek_v41.tt.attention import rotate_tail, window_mask, attention_host


def test_window_ring_mask_wrap():
    assert window_mask(0).sum() == 1
    assert window_mask(126).sum() == 127
    assert window_mask(127).sum() == 128
    assert window_mask(256).sum() == 128


def test_rope_tail_inverse_preserves_nope():
    torch.manual_seed(9)
    x = torch.randn(1, 1, 16, 512)
    phase = torch.randn(32)
    rotation = torch.polar(torch.ones(32), phase)
    y = rotate_tail(x, rotation)
    assert torch.equal(y[..., :448], x[..., :448])
    torch.testing.assert_close(rotate_tail(y, rotation, inverse=True), x, atol=1e-6, rtol=1e-6)


def test_attention_sink_is_denominator_only_and_sentinels_mask():
    q = torch.ones(1, 1, 2, 4)
    kv = torch.full((1, 3, 4), 2.0)
    ids = torch.tensor([[[0, -1, 2]]])
    sink = torch.tensor([0.0, 10.0])
    out = attention_host(q, kv, sink, ids, 0.5)
    expected = 2 * (2 * torch.exp(torch.tensor(4.0))) / (2 * torch.exp(torch.tensor(4.0)) + sink.exp())
    torch.testing.assert_close(out[0, 0, :, 0], expected)
    assert out[0, 0, 1, 0] < out[0, 0, 0, 0]


def test_e4m3_arithmetic_rounding_matches_fp8():
    from models.demos.blackhole.deepseek_v41.tt.attention import e4m3_round_host

    values = torch.cat((torch.linspace(-448, 448, 20001), torch.tensor([0.0, 2**-10, 3 * 2**-10, 448.0, -448.0])))
    expected = values.to(torch.float8_e4m3fn).float()
    torch.testing.assert_close(e4m3_round_host(values), expected, rtol=0, atol=0)
