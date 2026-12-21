"""Optional compiled decoder verification; compilation is an explicit operator step."""
import ctypes
import os
from pathlib import Path
import sys

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fast_kernels
import kernel


@pytest.fixture
def decoder():
    path = Path(os.environ.get('QWEN38_REFERENCE_DEQUANT_HELPER', ''))
    if not path.is_file():
        pytest.skip('Optional CPU helper has not been explicitly compiled')
    library = ctypes.CDLL(str(path))
    function = library.reference_dequant_fp4_e8m0
    function.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_int64] * 2 + [ctypes.c_int]
    function.restype = ctypes.c_int
    return function


def test_all_packed_codes_and_finite_scales_bitwise(decoder):
    packed = torch.arange(256, dtype=torch.uint8).repeat(255, 16).reshape(255, 4096).view(torch.float4_e2m1fn_x2)
    scale = torch.arange(255, dtype=torch.uint8)[:, None].expand(255, 256).contiguous().view(torch.float8_e8m0fnu)
    expected = kernel._fp4_decode(packed) * scale.float().repeat_interleave(32, -1)
    actual = torch.empty_like(expected)
    assert decoder(packed.data_ptr(), scale.data_ptr(), actual.data_ptr(), actual.shape[0], actual.shape[1], 1) == 0
    assert torch.equal(expected.view(torch.int32), actual.view(torch.int32))


def test_nan_scale_and_invalid_shape(decoder):
    packed = torch.zeros(1, 16, dtype=torch.uint8)
    scale = torch.full((1, 1), 255, dtype=torch.uint8)
    actual = torch.empty(1, 32, dtype=torch.float32)
    assert decoder(packed.data_ptr(), scale.data_ptr(), actual.data_ptr(), 1, 32, 1) == 0
    assert actual.isnan().all()
    assert decoder(packed.data_ptr(), scale.data_ptr(), actual.data_ptr(), 1, 31, 1) != 0


def test_optional_helper_dispatch_and_fallback(decoder, monkeypatch):
    packed = torch.arange(64, dtype=torch.uint8).reshape(2,32).view(torch.float4_e2m1fn_x2)
    scale = torch.ones(2,2).to(torch.float8_e8m0fnu)
    expected = kernel._fp4_decode(packed) * scale.float().repeat_interleave(32,-1)
    fast_kernels.configure()
    assert torch.equal(fast_kernels._dequantize_fp4(packed,scale),expected)
    assert fast_kernels.stats()['fp4_dequant_backend'] == 'native'
    monkeypatch.setenv('QWEN38_REFERENCE_DEQUANT_HELPER','')
    fast_kernels.configure()
    assert torch.equal(fast_kernels._dequantize_fp4(packed,scale),expected)
    assert fast_kernels.stats()['fp4_dequant_backend'] == 'torch'
    fast_kernels.configure()


def test_fp4_cache_recycles_only_unaliased_owned_storage(decoder):
    first = torch.zeros(2,16,dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    second = torch.full((1,32),0x22,dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    scale = torch.ones(2,1).to(torch.float8_e8m0fnu)
    second_scale = torch.ones(1,2).to(torch.float8_e8m0fnu)
    original = first.view(torch.uint8).clone()
    fast_kernels.configure(cache_bytes=256)
    pointer = fast_kernels._cached(first,scale,'fp4',32).data_ptr()
    result = fast_kernels._cached(second,second_scale,'fp4',32)
    assert result.data_ptr() == pointer
    assert fast_kernels.stats()['operations']['fp4_recycled_allocations']['calls'] == 1
    assert fast_kernels.stats()['expert_cache_bytes'] == 256
    assert torch.equal(first.view(torch.uint8),original)
    assert torch.equal(result,kernel._fp4_decode(second))
    fast_kernels.configure(cache_bytes=256)
    retained = fast_kernels._cached(first,scale,'fp4',32)
    fast_kernels._cached(second,second_scale,'fp4',32)
    assert torch.equal(retained,kernel._fp4_decode(first))
    assert 'fp4_recycled_allocations' not in fast_kernels.stats()['operations']
    fast_kernels.configure(cache_bytes=256)
    detached = fast_kernels._cached(first,scale,'fp4',32).detach()
    fast_kernels._cached(second,second_scale,'fp4',32)
    assert torch.equal(detached,kernel._fp4_decode(first))
    assert 'fp4_recycled_allocations' not in fast_kernels.stats()['operations']
    fast_kernels.configure()


@pytest.mark.parametrize('m',[1,3,8,9])
def test_native_smallm_float32_against_float64(decoder,m):
    torch.manual_seed(81)
    x=torch.randn(m,96,dtype=torch.float32)
    weight=torch.randn(32,96,dtype=torch.float32)
    fast_kernels.configure()
    actual=fast_kernels._float32_matmul(x,weight)
    expected=(x.double()@weight.double().T).float()
    torch.testing.assert_close(actual,expected,rtol=2e-6,atol=5e-6)
    counters=fast_kernels.stats()['operations']
    assert ('native_smallm_matmul' if m<=8 else 'torch_float32_matmul') in counters
    fast_kernels.configure()


def test_native_matmul_rejects_invalid_inputs_before_cabi(monkeypatch):
    def forbidden(*args):
        raise AssertionError('C ABI must not be called for invalid input')
    monkeypatch.setattr(fast_kernels,'_native_decoder',lambda:None)
    monkeypatch.setattr(fast_kernels,'_NATIVE_MATMUL',forbidden)
    cases=[
        (torch.ones(1,64),torch.ones(2,32)),
        (torch.ones(1,32),torch.ones(32)),
        (torch.empty(1,32,device='meta'),torch.ones(2,32)),
        (torch.ones(1,32),torch.empty(2,32,device='meta')),
    ]
    for activation,weight in cases:
        with pytest.raises(ValueError):
            fast_kernels._float32_matmul(activation,weight)


def test_native_dequant_rejects_invalid_storage_before_cabi(monkeypatch):
    def forbidden(*args):
        raise AssertionError('C ABI must not be called for invalid input')
    monkeypatch.setattr(fast_kernels,'_native_decoder',lambda:forbidden)
    packed=torch.zeros(2,16,dtype=torch.uint8).view(torch.float4_e2m1fn_x2)
    scale=torch.ones(2,1).to(torch.float8_e8m0fnu)
    outputs=[torch.empty(2,32,dtype=torch.bfloat16),torch.empty(2,31),torch.empty(32,2).T,torch.empty(2,32,device='meta')]
    for output in outputs:
        with pytest.raises(ValueError):
            fast_kernels._dequantize_fp4(packed,scale,out=output)
    with pytest.raises(ValueError):
        fast_kernels._dequantize_fp4(torch.zeros(2,16,dtype=torch.float32),scale)
