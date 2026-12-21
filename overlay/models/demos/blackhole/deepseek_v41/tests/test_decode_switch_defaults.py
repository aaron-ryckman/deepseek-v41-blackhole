"""Decode options default to off and can be enabled independently."""

from types import SimpleNamespace

from models.demos.blackhole.deepseek_v41.tt.fidelity import (
    COUNTERS,
    FidelityCounters,
    active_flags,
    note_decode_pass,
    stats_enabled,
)
from models.demos.blackhole.deepseek_v41.tt.format_fusion import (
    enabled as format_enabled,
    hc_input_shard_enabled,
    publication_kwargs,
)
from models.demos.blackhole.deepseek_v41.tt.host_dispatch import NATIVE_SWITCH, SWITCH as INLINE
from models.demos.blackhole.deepseek_v41.tt.host_dispatch import configure as configure_dispatch
from models.demos.blackhole.deepseek_v41.tt.moe_cap96 import cap96_helper_enabled
from models.demos.blackhole.deepseek_v41.tt.moe_startup import moe_startup_options
from models.demos.blackhole.deepseek_v41.tt.prompt_finish import read_control
from models.demos.blackhole.deepseek_v41.tt.zero_stall_trace import resident_rows

_SWITCHES = (
    "QWEN38_DS41_FMT_FUSE",
    "QWEN38_DS41_HC_WEIGHT_SHARE",
    "QWEN38_DS41_MOE_CAP96",
    "QWEN38_DS41_MOE_DIRECT_SLOT",
    "QWEN38_DS41_ROUTE_BOOK_CACHE",
    "QWEN38_DS41_ENGRAM_INLINE_DISPATCH",
    "QWEN38_DS41_PROMPT_FINISH",
    "QWEN38_DS41_MOE_SLICE_TILIZE_CORES",
)
_QUALIFIED = dict(
    capacity=96,
    rows=5,
    intermediate_size=256,
    ring_size=8,
    local_output=True,
    bf4_w01=True,
    bf4_w2=False,
    bf2_w2=True,
    bf16_activations=True,
    bf16_intermediates=True,
    fp32_dest_acc_en=True,
)


def _clear(monkeypatch):
    for name in _SWITCHES:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("QWEN38_DS41_FID_STATS", raising=False)


def _classic_rows(rows, mapping):
    resident = {expert for owner in mapping for expert in owner if expert is not None}
    fixed = []
    for picks in rows:
        if all(expert in resident for expert in picks):
            fixed.append(list(picks))
            continue
        spare = iter(sorted(resident - set(picks)))
        fixed.append([expert if expert in resident else next(spare) for expert in picks])
    return fixed


def test_helpers_are_inert_when_unset(monkeypatch):
    _clear(monkeypatch)
    assert format_enabled() is False
    assert publication_kwargs(SimpleNamespace()) == {}
    assert hc_input_shard_enabled(None, SimpleNamespace(shape=(1, 5))) is False
    assert cap96_helper_enabled(
        capacity=96, rows=5, ring_size=8, local_output=True, bf4_weights=True,
        bf16_activations=True, bf16_intermediates=True, fp32_dest_acc_en=True,
    ) is False
    assert moe_startup_options(**_QUALIFIED) == {}
    assert read_control() is None
    env = {}
    assert configure_dispatch(env, modules={}) is None
    assert NATIVE_SWITCH not in env
    assert INLINE not in env


def test_one_switch_does_not_turn_the_others_on(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FMT_FUSE", "1")
    assert format_enabled() is True
    assert cap96_helper_enabled(
        capacity=96, rows=5, ring_size=8, local_output=True, bf4_weights=True,
        bf16_activations=True, bf16_intermediates=True, fp32_dest_acc_en=True,
    ) is False
    assert moe_startup_options(**_QUALIFIED) == {}
    assert read_control() is None


def test_direct_slot_keyword_appears_only_when_asked(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_MOE_DIRECT_SLOT", "1")
    assert moe_startup_options(**_QUALIFIED) == {"direct_slot": True}
    monkeypatch.setenv("QWEN38_DS41_MOE_DIRECT_SLOT", "0")
    assert moe_startup_options(**_QUALIFIED) == {}


def test_route_cache_preserves_spare_order(monkeypatch):
    _clear(monkeypatch)
    mapping = ((1, 2, None), (3, 4, 9))
    rows = ((1, 2, 3), (8, 1, 2), (9, 4, 3))
    classic = _classic_rows(rows, mapping)
    assert resident_rows(rows, mapping) == classic
    assert resident_rows(rows, mapping, cache=False) == classic
    assert resident_rows(rows, mapping, cache=True) == classic


def test_fidelity_block_hides_decode_until_a_switch_is_on(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("QWEN38_DS41_FID_STATS", "1")
    hidden = FidelityCounters().as_dict()
    assert "decode_fmt" not in hidden
    assert "QWEN38_DS41_FMT_FUSE" not in active_flags()
    before = COUNTERS.decode_fmt
    note_decode_pass()
    assert COUNTERS.decode_fmt == before
    assert "decode_fmt" not in COUNTERS.as_dict()
    monkeypatch.setenv("QWEN38_DS41_FMT_FUSE", "1")
    assert stats_enabled()
    shown = COUNTERS.as_dict()
    assert "decode_fmt" in shown
    assert "decode_cap96" not in shown
    note_decode_pass()
    assert COUNTERS.decode_fmt == before + 1
    assert active_flags()["QWEN38_DS41_FMT_FUSE"] == "1"
    assert "QWEN38_DS41_MOE_CAP96" not in active_flags()


def test_inline_zero_is_explicit_and_absent_is_untouched():
    env = {INLINE: "0"}
    receipt = configure_dispatch(env, modules={})
    assert receipt["enabled"] is False
    assert env[NATIVE_SWITCH] == "0"
    # A module that already imported ttnn cannot change the policy.
    try:
        configure_dispatch({INLINE: "1", NATIVE_SWITCH: "0"}, modules={"ttnn": object()})
    except RuntimeError as error:
        assert "before importing ttnn" in str(error)
    else:
        raise AssertionError("a late inline switch must fail closed")
