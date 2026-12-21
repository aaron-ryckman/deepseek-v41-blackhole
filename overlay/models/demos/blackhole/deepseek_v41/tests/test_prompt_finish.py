"""Host-only exact booking and final-trace preparation contracts."""

import json
import os
from threading import Event
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

from models.demos.blackhole.deepseek_v41.tt import zero_stall_trace as routes


class PreparedRoutesTests(unittest.TestCase):
    def test_prepared_rows_preserve_order_duplicates_none_and_fault_order(self):
        prepare = getattr(routes, "prepare_residency", None)
        self.assertIsNotNone(prepare, "prepared residency helper is required")
        mapping = ((9, None, 1, 7), (3, 2, 8, 6), (0, 5, 4, 4))
        picks = [[9, 1, 7, 3, 2, 8], [99, 1, 98, 7, 97, 3], [99, 99, 1, 1, 7, 7]]
        tables = prepare((mapping,))
        self.assertEqual(routes.resident_rows(picks, mapping), routes.resident_rows_prepared(picks, tables[0]))
        self.assertEqual(routes.route_faults([picks], [mapping]), routes.route_faults_prepared([picks], tables))
        self.assertEqual(routes.resident_rows_prepared(picks, tables[0])[1], [0, 1, 2, 7, 4, 3])
        self.assertEqual(routes.resident_rows_prepared(picks, tables[0])[2], [0, 2, 1, 1, 7, 7])

    def test_prepared_tables_are_private_immutable_snapshots(self):
        prepare = getattr(routes, "prepare_residency", None)
        self.assertIsNotNone(prepare, "prepared residency helper is required")
        live = [[0, 1, 2, 3, 4, 5, None]]
        table = prepare([live])[0]
        live[0][:] = [100]
        self.assertEqual(routes.resident_rows_prepared([[0, 1, 2, 3, 4, 99]], table), [[0, 1, 2, 3, 4, 5]])
        self.assertIsInstance(table[0], frozenset)
        self.assertIsInstance(table[1], tuple)


class PromptFinishTests(unittest.TestCase):
    def module(self):
        from models.demos.blackhole.deepseek_v41.tt import prompt_finish

        return prompt_finish

    def test_unset_ignores_control_and_explicit_zero_arms_strict_controls(self):
        module = self.module()
        with patch.dict(os.environ, {}, clear=True), patch("builtins.open", side_effect=AssertionError("control read")):
            self.assertIsNone(module.read_control())
        with patch.dict(os.environ, {"QWEN38_DS41_PROMPT_FINISH": "0"}, clear=True):
            self.assertEqual(module.read_control(), dict(arm="A", enabled=False, check=False))
            os.environ["QWEN38_DS41_PROMPT_FINISH"] = "yes"
            with self.assertRaisesRegex(ValueError, "0 or 1"):
                module.read_control()
        for bad in (
            {"arm": "B", "enabled": 1, "check": False},
            {"arm": "B", "enabled": True},
            {"arm": 2, "enabled": True, "check": False},
        ):
            with (
                patch.dict(
                    os.environ,
                    {"QWEN38_DS41_PROMPT_FINISH": "0", "QWEN38_DS41_PROMPT_FINISH_CONTROL": "control.json"},
                    clear=True,
                ),
                patch("pathlib.Path.read_text", return_value=json.dumps(bad)),
            ):
                with self.assertRaises(ValueError):
                    module.read_control()
        expected = dict(arm="B1", enabled=True, check=True)
        with (
            patch.dict(
                os.environ,
                {"QWEN38_DS41_PROMPT_FINISH": "0", "QWEN38_DS41_PROMPT_FINISH_CONTROL": "control.json"},
                clear=True,
            ),
            patch("pathlib.Path.read_text", return_value=json.dumps(expected)),
        ):
            self.assertEqual(module.read_control(), expected)

    def test_a_timed_pass_has_no_worker_and_all_budget_values_are_numeric(self):
        module = self.module()
        state = module.PromptFinish()
        budget = {}
        try:
            state.prepare(
                dict(arm="A1", enabled=False, check=False), position=32, encoder=True, layers=20, budget=budget
            )
            with patch.object(module, "ThreadPoolExecutor", side_effect=AssertionError("A worker")):
                state.start(None, budget)
                state.completed(budget)
                mapping = ((0, 1, 2, 3, 4, 5, 6),)
                rows = [[[[0, 1, 2, 3, 4, 99]]], [[[99, 2, 3, 4, 5, 6]]]]
                # This focused pure fixture uses one layer, independently of the encoder marker.
                state.layers = 1
                selected, found = state.book(rows, [mapping], True, budget)
                self.assertEqual(selected, [[[0, 1, 2, 3, 4, 5]]])
                self.assertEqual(found, [(0, 0, 99)])
            self.assertTrue(all(type(value) in (int, float) for value in budget.values()))
            self.assertEqual(budget["prompt_finish_tables"], 0)
        finally:
            state.close()

    def test_worker_can_finish_during_last_trace_and_consumes_only_reserved_maps(self):
        module = self.module()
        entered, release = Event(), Event()
        original = module.prepare_residency

        def build(maps):
            entered.set()
            self.assertTrue(release.wait(3))
            return original(maps)

        live = [[0, 1, 2, 3, 4, 5, None]]
        maps = (live,)
        budget = {}
        state = module.PromptFinish()
        try:
            state.prepare(dict(arm="B1", enabled=True, check=True), position=0, encoder=False, layers=1, budget=budget)
            with patch.object(module, "prepare_residency", side_effect=build):
                state.start(maps, budget)
                self.assertTrue(entered.wait(3))
                live[0][:] = [100]  # A later publication cannot mutate the submitted snapshot.
                release.set()
                state.future.result(timeout=3)
                state.completed(budget)
                frozen = (((0, 1, 2, 3, 4, 5, None),),)
                selected, found = state.book([[[[0, 1, 2, 3, 4, 99]]], [[[99, 1, 2, 3, 4, 5]]]], frozen, True, budget)
            self.assertEqual(selected, [[[0, 1, 2, 3, 4, 5]]])
            self.assertEqual(found, [(0, 0, 99)])
            self.assertEqual(budget["prompt_finish_check_mismatches"], 0)
            self.assertLessEqual(budget["prompt_finish_worker_end_ns"], budget["prompt_finish_completed_ns"])
            self.assertIsNone(state.future)
        finally:
            release.set()
            state.close()

    def test_redo_error_and_close_clear_each_epoch_without_stale_result(self):
        module = self.module()
        state = module.PromptFinish()
        control = dict(arm="B", enabled=True, check=False)
        maps = (((0, 1, 2, 3, 4, 5),),)
        try:
            first = {}
            state.prepare(control, position=0, encoder=False, layers=1, budget=first)
            with patch.object(module, "prepare_residency", side_effect=ValueError("metadata failed")):
                state.start(maps, first)
                with self.assertRaisesRegex(ValueError, "metadata failed"):
                    state.book([[[[0] * 6]], [[[0] * 6]]], maps, False, first)
            self.assertEqual(first["prompt_finish_worker_errors"], 1)
            state.abort()
            second = {}
            state.prepare(control, position=0, encoder=False, layers=1, budget=second)
            self.assertGreater(second["prompt_finish_epoch"], first["prompt_finish_epoch"])
            state.start(maps, second)
            state.completed(second)
            self.assertEqual(state.book([[[[0] * 6]], [[[0] * 6]]], maps, False, second)[0], [[[0] * 6]])
            self.assertIsNone(state.future)
        finally:
            state.close()
        self.assertIsNone(state.executor)
        self.assertIsNone(state.future)

    def test_check_records_full_integer_mismatch_without_aborting(self):
        module = self.module()
        state = module.PromptFinish()
        maps = (((0, 1, 2, 3, 4, 5, 6),),)
        budget = {}
        try:
            state.prepare(dict(arm="B", enabled=True, check=True), position=0, encoder=False, layers=1, budget=budget)
            state.start(maps, budget)
            state.completed(budget)
            with patch.object(module, "resident_rows_prepared", return_value=[[6, 1, 2, 3, 4, 5]]):
                selected, _ = state.book([[[[99, 1, 2, 3, 4, 5]]], [[[0, 1, 2, 3, 4, 5]]]], maps, False, budget)
            self.assertEqual(selected[0][0][0], 6)
            self.assertEqual(budget["prompt_finish_check_count"], 1)
            self.assertEqual(budget["prompt_finish_check_mismatches"], 1)
            self.assertEqual(budget["prompt_finish_mismatch_baseline"], 0)
            self.assertEqual(budget["prompt_finish_mismatch_prepared"], 6)
        finally:
            state.close()

    def test_audit_compares_actual_prepared_result_even_when_digest_collides(self):
        module = self.module()
        state = module.PromptFinish()
        maps = (((0, 1, 2, 3, 4, 5, 6),),)
        budget = {}
        try:
            state.prepare(dict(arm="B", enabled=True, check=True), position=0, encoder=False, layers=1, budget=budget)
            state.start(maps, budget)
            state.completed(budget)
            wrong, correct = [[6, 1, 2, 3, 4, 5]], [[0, 1, 2, 3, 4, 5]]
            with (
                patch.object(module, "resident_rows_prepared", side_effect=[wrong, correct]) as prepare,
                patch.object(module, "_digest", return_value=7),
            ):
                selected, _ = state.book([[[[99, 1, 2, 3, 4, 5]]], [[[0, 1, 2, 3, 4, 5]]]], maps, False, budget)
            self.assertEqual(selected, [wrong])
            self.assertEqual(prepare.call_count, 1)
            self.assertEqual(budget["prompt_finish_check_mismatches"], 1)
            self.assertEqual(budget["prompt_finish_baseline_crc"], budget["prompt_finish_prepared_crc"])
        finally:
            state.close()

    def test_check_audits_fault_order_even_when_live_route_check_is_disabled(self):
        module = self.module()
        state = module.PromptFinish()
        maps = (((0, 1, 2, 3, 4, 5, 6),),)
        budget = {}
        try:
            state.prepare(dict(arm="B", enabled=True, check=True), position=0, encoder=False, layers=1, budget=budget)
            state.start(maps, budget)
            state.completed(budget)
            with patch.object(module, "route_faults_prepared", return_value=[(0, 0, 100)]):
                _, found = state.book([[[[0, 1, 2, 3, 4, 5]]], [[[99, 1, 2, 3, 4, 5]]]], maps, False, budget)
            self.assertEqual(found, [])
            self.assertEqual(budget["prompt_finish_check_mismatches"], 1)
            self.assertEqual(budget["prompt_finish_mismatch_component"], 3)
            self.assertEqual(budget["prompt_finish_mismatch_baseline"], 99)
            self.assertEqual(budget["prompt_finish_mismatch_prepared"], 100)
        finally:
            state.close()

    def test_abort_running_epoch_cannot_supply_a_redo_and_close_joins_only_cpu_work(self):
        module = self.module()
        state = module.PromptFinish()
        entered, release = Event(), Event()
        maps = (((0, 1, 2, 3, 4, 5),),)
        original = module.prepare_residency

        def build(snapshot):
            entered.set()
            self.assertTrue(release.wait(3))
            return original(snapshot)

        first, second = {}, {}
        control = dict(arm="B", enabled=True, check=False)
        try:
            state.prepare(control, position=0, encoder=False, layers=1, budget=first)
            with patch.object(module, "prepare_residency", side_effect=build):
                state.start(maps, first)
                self.assertTrue(entered.wait(3))
                old = state.future
                state.abort()
                self.assertIsNone(state.future)
                self.assertIsNone(state.maps)
                state.prepare(control, position=0, encoder=False, layers=1, budget=second)
                state.start(maps, second)
                self.assertIsNot(state.future, old)
                release.set()
                state.completed(second)
                state.book([[[[0] * 6]], [[[0] * 6]]], maps, False, second)
            self.assertGreater(second["prompt_finish_epoch"], first["prompt_finish_epoch"])
            self.assertEqual(second["prompt_finish_worker_errors"], 0)
        finally:
            release.set()
            state.close()


class NativePromptFinishTests(unittest.TestCase):
    def test_encoder_proxy_prepares_exactly_twenty_and_full_forty_layers(self):
        from models.demos.blackhole.deepseek_v41.tt.row_plan import EncoderPlan, RowPlan
        from models.demos.blackhole.deepseek_v41.tt.prompt_finish import PromptFinish

        plan = RowPlan.__new__(RowPlan)
        plan.prefill, plan.layers, plan.encoder_layers = True, 40, 20
        plan.pager = NS(publication_mode="rolling")
        plan.card_slices = True
        try:
            with patch.dict(os.environ, {"QWEN38_DS41_PROMPT_FINISH": "0"}, clear=True):
                for encoder, layers in ((True, 20), (False, 40)):
                    plan.budget = {}
                    plan.prepare_prompt_finish(64, encoder=encoder)
                    self.assertEqual(plan._prompt_finish.layers, layers)
                    self.assertEqual(plan.budget["prompt_finish_layers"], layers)
            self.assertIsInstance(plan._prompt_finish, PromptFinish)
            proxy = EncoderPlan.__new__(EncoderPlan)
            proxy.plan = plan
            self.assertIs(proxy._prompt_finish, plan._prompt_finish)
            seen = []
            plan.prompt_finish_ready = lambda: seen.append("ready")
            plan.prompt_finish_completed = lambda: seen.append("completed")
            plan.abort_prompt_finish = lambda: seen.append("abort")
            proxy.prompt_finish_ready()
            proxy.prompt_finish_completed()
            proxy.abort_prompt_finish()
            self.assertEqual(seen, ["ready", "completed", "abort"])
        finally:
            if hasattr(plan, "_prompt_finish"):
                plan._prompt_finish.close()

    def test_unset_prepare_preserves_original_path_without_new_clocks_or_control(self):
        from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan

        plan = RowPlan.__new__(RowPlan)
        plan.prefill = True
        plan.budget = {}
        with (
            patch.dict(os.environ, {}, clear=True),
            patch(
                "models.demos.blackhole.deepseek_v41.tt.prompt_finish.perf_counter_ns",
                side_effect=AssertionError("new clock"),
            ),
            patch(
                "models.demos.blackhole.deepseek_v41.tt.prompt_finish.read_control",
                side_effect=AssertionError("control"),
            ),
        ):
            plan.prepare_prompt_finish(0, encoder=False)
            plan.prompt_finish_ready()
            plan.prompt_finish_completed()
            plan.abort_prompt_finish()
        self.assertFalse(hasattr(plan, "_prompt_finish"))
        self.assertEqual(plan.budget, {})

    def test_real_book_routes_applies_fault_and_balance_side_effects_once_per_arm(self):
        from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan
        from models.demos.blackhole.deepseek_v41.tt.prompt_finish import PromptFinish

        maps = (((0, 1, 2, 3, 4, 5, 6),),)
        raw = [[[[99, 1, 2, 3, 4, 5]]], [[[98, 1, 2, 3, 4, 5]]]]
        for enabled in (False, True):
            plan = RowPlan.__new__(RowPlan)
            plan.prefill = plan.card_slices = plan.route_check = True
            plan._stands_logged = True
            plan.pager = NS(token_residency=lambda layers: maps)
            plan.budget = {}
            plan._prompt_finish = PromptFinish()
            calls = []
            plan.note_route_faults = lambda found: calls.append(("faults", found))
            plan.note_expert_balance = lambda picks, mapping: calls.append(("balance", picks, mapping))
            try:
                plan._prompt_finish.prepare(
                    dict(arm="B" if enabled else "A", enabled=enabled, check=True),
                    position=0,
                    encoder=False,
                    layers=1,
                    budget=plan.budget,
                )
                plan.prompt_finish_ready()
                plan.prompt_finish_completed()
                self.assertEqual(plan.book_routes(raw, 1, True), 1)
                self.assertEqual(plan.true, raw[0])
                self.assertEqual(plan.selected_picks, [[[0, 1, 2, 3, 4, 5]]])
                self.assertEqual([item[0] for item in calls], ["faults", "balance"])
                self.assertEqual(calls[0][1], [(0, 0, 98)])
                self.assertEqual(plan.budget["prompt_finish_check_mismatches"], 0)
            finally:
                plan._prompt_finish.close()

    def test_decode_never_parses_prompt_control_and_rejects_unsupported_preparation(self):
        from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan

        plan = RowPlan.__new__(RowPlan)
        plan.prefill = False
        with patch.dict(os.environ, {"QWEN38_DS41_PROMPT_FINISH": "bad"}, clear=True):
            plan.prepare_prompt_finish(0, encoder=False)
        self.assertFalse(hasattr(plan, "_prompt_finish"))
        plan.prefill, plan.card_slices = True, False
        with patch.dict(os.environ, {"QWEN38_DS41_PROMPT_FINISH": "1"}, clear=True):
            with self.assertRaisesRegex(ValueError, "rolling card slices"):
                plan.prepare_prompt_finish(0, encoder=False)

    def test_native_trace_failure_cancels_metadata_without_completing_final_ticket(self):
        from models.demos.blackhole.deepseek_v41.tests.test_native_zero import fake_plan, NativeRunner
        from models.demos.blackhole.deepseek_v41.tt.zero_stall_native import NativeZeroPlan
        from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan
        from models.demos.blackhole.deepseek_v41.tt import prompt_finish as module

        plan, events = fake_plan()
        plan._prompt_finish = module.PromptFinish()
        plan.budget = {}
        plan._prompt_finish.prepare(
            dict(arm="B", enabled=True, check=False), position=0, encoder=False, layers=1, budget=plan.budget
        )
        plan.pager.token_residency = lambda layers: (((0, 1, 2, 3, 4, 5),),)
        plan.prompt_finish_ready = lambda: RowPlan.prompt_finish_ready(plan)
        plan.prompt_finish_completed = lambda: RowPlan.prompt_finish_completed(plan)
        plan.abort_prompt_finish = lambda: RowPlan.abort_prompt_finish(plan)
        entered, release = Event(), Event()
        original = module.prepare_residency

        def build(maps):
            entered.set()
            self.assertTrue(release.wait(3))
            return original(maps)

        specs = plan.native_segment_specs()

        def fail():
            self.assertTrue(entered.wait(3))
            raise RuntimeError("final-trace failure")

        specs[-1]["trace"] = fail
        plan.traces[-1] = fail
        wrapper = NativeZeroPlan(
            plan,
            num_command_queues=2,
            native_module=NS(NativeMoEResidency=lambda n: object(), NativeMoETokenRunner=NativeRunner),
            verify=lambda: None,
        )
        try:
            with patch.object(module, "prepare_residency", side_effect=build):
                with self.assertRaisesRegex(RuntimeError, "final-trace failure"):
                    wrapper.replay_live("current")
            self.assertTrue(wrapper.poisoned)
            self.assertIsNone(plan._prompt_finish.future)
            self.assertIsNone(plan._prompt_finish.maps)
            self.assertNotIn(("complete", (8,)), events)
            self.assertEqual(wrapper.native.last_trace_replays, 9)
            self.assertEqual(wrapper.native.last_trace_completions, 8)
            self.assertEqual(plan.budget["prompt_finish_completed_ns"], 0)
        finally:
            release.set()
            wrapper.close()
            plan._prompt_finish.close()

    def test_native_last_trace_overlaps_pure_worker_without_releasing_ticket_early(self):
        from models.demos.blackhole.deepseek_v41.tests.test_native_zero import fake_plan, NativeRunner
        from models.demos.blackhole.deepseek_v41.tt.zero_stall_native import NativeZeroPlan
        from models.demos.blackhole.deepseek_v41.tt.row_plan import RowPlan
        from models.demos.blackhole.deepseek_v41.tt import prompt_finish as module

        plan, events = fake_plan()
        plan._prompt_finish = module.PromptFinish()
        plan.budget = {}
        plan._prompt_finish.prepare(
            dict(arm="B", enabled=True, check=False), position=0, encoder=False, layers=40, budget=plan.budget
        )
        maps = tuple(((0, 1, 2, 3, 4, 5, 6),) for _ in range(40))
        plan.pager.token_residency = lambda layers: events.append(("snapshot", layers)) or maps[:layers]
        plan.pager.spare_gap = True
        plan.pager.fence_spare = lambda: events.append("fence")
        plan.prompt_finish_ready = lambda: RowPlan.prompt_finish_ready(plan)
        plan.prompt_finish_completed = lambda: RowPlan.prompt_finish_completed(plan)
        plan.abort_prompt_finish = lambda: RowPlan.abort_prompt_finish(plan)
        entered, done = Event(), Event()
        original = module.prepare_residency

        def build(snapshot):
            self.assertTrue(entered.wait(3))
            tables = original(snapshot)
            done.set()
            return tables

        specs = plan.native_segment_specs()

        def last_trace():
            events.append(("compiled-trace", 8))
            entered.set()
            self.assertTrue(done.wait(3))
            self.assertNotIn(("complete", (8,)), events)

        specs[-1]["trace"] = last_trace
        plan.traces[-1] = last_trace
        wrapper = NativeZeroPlan(
            plan,
            num_command_queues=2,
            native_module=NS(NativeMoEResidency=lambda n: object(), NativeMoETokenRunner=NativeRunner),
            verify=lambda: None,
        )
        try:
            with patch.object(module, "prepare_residency", side_effect=build):
                _, stats = wrapper.replay_live("current")
            self.assertEqual(stats["native_trace_replays"], 9)
            self.assertEqual(stats["native_trace_completions"], 9)
            self.assertEqual(stats["native_host_callbacks"], 10)
            self.assertLess(events.index(("snapshot", 40)), events.index(("compiled-trace", 8)))
            self.assertEqual(events[events.index(("snapshot", 40)) - 1], "fence")
            self.assertLess(events.index(("compiled-trace", 8)), events.index(("complete", (8,))))
            self.assertGreater(plan.budget["prompt_finish_completed_ns"], plan.budget["prompt_finish_ready_ns"])
            rows = [[[[0, 1, 2, 3, 4, 99]]] * 40, [[[0, 1, 2, 3, 4, 5]]] * 40]
            self.assertEqual(len(plan._prompt_finish.book(rows, maps, False, plan.budget)[0]), 40)
            self.assertGreater(plan.budget["prompt_finish_overlap_ms"], 0)
        finally:
            entered.set()
            wrapper.close()
            plan._prompt_finish.close()


if __name__ == "__main__":
    unittest.main()
