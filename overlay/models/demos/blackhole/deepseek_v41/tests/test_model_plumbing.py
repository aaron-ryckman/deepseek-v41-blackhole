import torch
import pytest

from models.demos.blackhole.deepseek_v41.config import Config
from models.demos.blackhole.deepseek_v41.weights import decode_weight, tp_slice, pcc, load_dump


def test_fp4_nibbles_and_signed_scale():
    raw = torch.tensor([[0x21, 0xBA] * 8], dtype=torch.uint8).view(torch.int8)
    scale = torch.tensor([[2.0]])
    expected = torch.tensor([[1.0, 2.0, -2.0, -3.0] * 8])
    assert torch.equal(decode_weight(raw, scale), expected)


def test_fp8_block_scales_and_tp_contract():
    weight = torch.ones(64, 128).to(torch.float8_e4m3fn)
    scale = torch.arange(1.0, 9.0).reshape(2, 4)
    dense = decode_weight(weight, scale)
    assert dense[40, 90] == 7
    assert torch.equal(tp_slice("layers.0.attn.wo_b.weight", dense, 2), dense[:, 64:96])
    assert torch.equal(tp_slice("layers.0.attn.wq_b.weight", dense, 2), dense[32:48])
    assert torch.equal(tp_slice("layers.0.attn.wkv.weight", dense, 2), dense)
    with pytest.raises(ValueError):
        tp_slice("head.weight", torch.ones(65, 32), 0)


def test_config_tp_geometry():
    c = Config.from_dict(
        dict(dim=5120, n_heads=64, o_groups=8, n_layers=40, compress_ratios=[0, 0] + [2] * 18 + [1] * 20)
    )
    assert c.local_heads == 16
    assert c.local_groups == 2
    with pytest.raises(ValueError):
        Config.from_dict(dict(n_heads=63, o_groups=8))


def test_pcc_rejects_shape_and_nonfinite():
    assert pcc(torch.tensor([1.0, 2.0, 3.0]), torch.tensor([2.0, 4.0, 6.0])) == pytest.approx(1)
    assert pcc(torch.ones(3), torch.ones(3)) == 1
    assert pcc(torch.zeros(3), torch.ones(3)) == 0
    with pytest.raises(ValueError):
        pcc(torch.ones(3), torch.ones(1, 3))
    assert pcc(torch.tensor([float("nan")]), torch.ones(1)) == 0


def test_dump_loader_fails_closed(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_dump(tmp_path, "decode-001", 0)
    (tmp_path / "prefill").mkdir()
    torch.save({"block_input": torch.ones(1, 1, 4, 8)}, tmp_path / "prefill/layer-000.pt")
    assert load_dump(tmp_path, "prefill", 0)["block_input"].shape == (1, 1, 4, 8)


def test_embedding_host_rows_and_copy_expansion():
    from models.demos.blackhole.deepseek_v41.tt.embedding import embedding_row

    table = torch.arange(24.0).reshape(3, 8)
    row = embedding_row(table, 2, 4)
    assert row.shape == (1, 1, 4, 8)
    assert torch.equal(row[0, 0, 0], table[2].bfloat16())
    assert torch.equal(row[0, 0, 3], row[0, 0, 0])
    with pytest.raises(ValueError):
        embedding_row(table, -1, 4)


def test_model_refuses_missing_layers():
    from models.demos.blackhole.deepseek_v41.tt.model import DecodeModel

    with pytest.raises(ValueError, match="40"):
        DecodeModel([], None, None, Config())
