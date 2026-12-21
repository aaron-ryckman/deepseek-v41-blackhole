"""Draft builds isolate kernel settings across threads, tasks and nested calls."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from contextvars import Context
import os

import pytest


def test_scoped_baseline_restores_on_exception_and_nested_use_without_environment_writes(monkeypatch):
    from models.demos.blackhole.deepseek_v41.tt.fused.kernel_variants import (
        baseline_kernel_variants,
        kernel_variants_enabled,
    )

    monkeypatch.setenv("QWEN38_DS41_HC_ROW_GROUPS", "3")
    before = dict(os.environ)
    assert kernel_variants_enabled()
    with pytest.raises(RuntimeError, match="stop"):
        with baseline_kernel_variants():
            assert not kernel_variants_enabled()
            with baseline_kernel_variants():
                assert not kernel_variants_enabled()
            assert not kernel_variants_enabled()
            raise RuntimeError("stop")
    assert kernel_variants_enabled()
    assert dict(os.environ) == before


def test_baseline_scope_does_not_bleed_to_an_independent_thread_or_context():
    from models.demos.blackhole.deepseek_v41.tt.fused.kernel_variants import (
        baseline_kernel_variants,
        kernel_variants_enabled,
    )

    with ThreadPoolExecutor(max_workers=1) as pool:
        with baseline_kernel_variants():
            assert not kernel_variants_enabled()
            assert pool.submit(kernel_variants_enabled).result()
            assert Context().run(kernel_variants_enabled)
            assert not kernel_variants_enabled()
    assert kernel_variants_enabled()


def test_async_sibling_context_keeps_target_variants_enabled():
    from models.demos.blackhole.deepseek_v41.tt.fused.kernel_variants import (
        baseline_kernel_variants,
        kernel_variants_enabled,
    )

    async def scenario():
        entered, checked = asyncio.Event(), asyncio.Event()

        async def draft():
            with baseline_kernel_variants():
                entered.set()
                await checked.wait()
                assert not kernel_variants_enabled()

        async def target():
            await entered.wait()
            assert kernel_variants_enabled()
            checked.set()

        await asyncio.gather(draft(), target())

    asyncio.run(scenario())
    assert kernel_variants_enabled()
