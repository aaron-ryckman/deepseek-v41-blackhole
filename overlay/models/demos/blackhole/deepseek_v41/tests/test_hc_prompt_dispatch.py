"""Dense HC dispatch selects prompt kernels only for prefill."""

import sys
from functools import partial
from types import SimpleNamespace

FOLD = "QWEN38_DS41_HC_PROMPT_FOLD_SHARDS"
SINK = "QWEN38_DS41_HC_PROMPT_SINKHORN_ROWS"


def test_dense_dispatch_only_passes_prompt_role_for_prefill(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan
    from models.demos.blackhole.deepseek_v41.tt.fused.kernel_variants import baseline_kernel_variants

    # The selector returns callables. Keep this test independent of TTNN.
    def band_mixes():
        raise AssertionError("dispatch should not execute a kernel")

    bands = SimpleNamespace(band_mixes=band_mixes, band_pre=None, band_post=None)
    monkeypatch.setitem(sys.modules, "models.demos.blackhole.deepseek_v41.tt.fused.hc_bands", bands)
    monkeypatch.delenv(FOLD, raising=False)
    monkeypatch.delenv(SINK, raising=False)
    plan = SimpleNamespace(dense=True, prefill=True)
    assert RowPlan.hc_kernels(plan)[0] is band_mixes
    monkeypatch.setenv(FOLD, "32")
    prompt = RowPlan.hc_kernels(plan)[0]
    assert isinstance(prompt, partial) and prompt.func is band_mixes and prompt.keywords == {"prompt": True}
    plan.prefill = False
    assert RowPlan.hc_kernels(plan)[0] is band_mixes
    plan.prefill = True
    with baseline_kernel_variants():
        assert RowPlan.hc_kernels(plan)[0] is band_mixes
