"""Host-only contracts for opt-in device attribution; no native runtime import."""
import importlib.util
import builtins
import ctypes
import json
import os
from pathlib import Path
import tempfile
import sys
from types import ModuleType
from types import SimpleNamespace
import unittest
from unittest.mock import patch


SOURCE = Path(__file__).parents[1] / "server" / "device_attribution.py"


def load_module():
    spec = importlib.util.spec_from_file_location("device_attribution_test_module", SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class AttributionTests(unittest.TestCase):
    def test_generic_launch_map_uses_exact_ids_and_rejects_ambiguous_ranges(self):
        module=load_module()
        counter=[100]
        class Operation:
            python_fully_qualified_name="ttnn.generic_op"
            def __call__(self,tensors,descriptor):
                counter[0]+=descriptor.increments
                return "result"
        descriptor=SimpleNamespace(increments=1,kernels=[SimpleNamespace(
            kernel_source="models/demos/blackhole/deepseek_v41/tt/fused/hc_fast/compute.cpp")])
        fake=SimpleNamespace(_ttnn=SimpleNamespace(get_device_operation_id=lambda:counter[0]),
            begin_trace_capture=lambda *a,**kw:7,end_trace_capture=lambda *a,**kw:None)
        decorators=SimpleNamespace(FastOperation=Operation,Operation=Operation)
        with tempfile.TemporaryDirectory() as directory:
            capture=module.GenericLaunchMap(Path(directory))
            capture.install(fake,decorators)
            fake.begin_trace_capture(object(),cq_id=0)
            self.assertEqual(Operation()([],descriptor),"result")
            fake.end_trace_capture(object(),7,cq_id=0)
            entry=capture.for_program(2,(100<<10)|2)
            self.assertEqual(entry["trace_id"],7)
            self.assertIn("hc_fast",entry["name"])
            self.assertEqual(entry["base_runtime_id"],100)
            descriptor.increments=2
            Operation()([],descriptor)
            self.assertIsNone(capture.for_program(2,(101<<10)|2))
            self.assertTrue(any(row.get("reason")=="ambiguous_device_id_range" for row in capture.records))

    def test_generic_capture_refines_native_name_only_for_the_exact_encoded_id(self):
        module=load_module()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            recorder=module.Recorder(root,"profile",keep_per_rows=1)
            recorder.mesh=object()
            capture=module.GenericLaunchMap(root)
            capture.by_base[100]=dict(name="ds41.generic.hc_pre_rows",base_runtime_id=100,trace_id=7,
                source="exact_generic_launch_id",kernel_sources=["models/demos/blackhole/deepseek_v41/tt/fused/hc_fast/compute.cpp"],
                callers=[],declared_meta=None)
            recorder.generic_launches=capture
            report=root/"profiler/.logs/cpp_device_perf_report.csv"
            def read(mesh):
                report.parent.mkdir(parents=True,exist_ok=True)
                report.write_text("GLOBAL CALL COUNT,METAL TRACE ID,METAL TRACE REPLAY SESSION ID,DEVICE ID,OP NAME\n102400,7,1,0,GenericOp\n103424,7,1,0,GenericOp\n")
            def program(runtime):
                return SimpleNamespace(program_execution_uid=SimpleNamespace(runtime_id=runtime,trace_id=7,trace_id_counter=1),
                    program_analyses_results={},core_count=1)
            fake=SimpleNamespace(ReadDeviceProfiler=read,profiler=SimpleNamespace(get_latest_programs_perf_data=lambda:{0:[program(102400),program(103424)]}))
            with patch.object(module.importlib,"import_module",return_value=fake),patch.object(module.time,"sleep",side_effect=AssertionError("profile artificial gap")):
                result=recorder._read("pass-1")
            refined,unknown=result["programs"]
            self.assertEqual(refined["op_name"],"ds41.generic.hc_pre_rows")
            self.assertEqual(refined["native_op_name"],"GenericOp")
            self.assertEqual(unknown["op_name"],"GenericOp")
            self.assertNotIn("op_evidence",unknown)
            self.assertEqual(result["generic_named_programs"],1)
            self.assertIn("native_read_cpp_csv",result["component_ns"])

    def test_all_arms_enable_native_op_registry_and_control_gap_is_configurable(self):
        for mode in ("control", "control-gap", "profile"):
            module=load_module()
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory, patch.dict(os.environ,{},clear=True):
                os.environ.update(QWEN38_DS41_ATTR=mode,QWEN38_DS41_ATTR_OUT=directory,QWEN38_DS41_ATTR_GAP_MS="13500")
                config=module.configure()
                self.assertEqual(os.environ["TTNN_OP_PROFILER"],"1")
                self.assertEqual(os.environ["TT_METAL_DEVICE_PROFILER"],"1" if mode=="profile" else "0")
                self.assertEqual(config["gap_ms"],13500 if mode=="control-gap" else 0)

    def test_control_gap_sleeps_only_after_pass_and_records_actual_duration(self):
        module=load_module()
        with tempfile.TemporaryDirectory() as directory:
            recorder=module.Recorder(Path(directory),"control-gap",keep_per_rows=1,gap_ms=13500)
            engine,plan=SimpleNamespace(),SimpleNamespace(rows=5)
            recorder.begin_pass(engine,plan,12)
            with patch.object(module.importlib,"import_module",side_effect=AssertionError("native control import")):
                with patch.object(module,"_hold_gil_pause") as sleep, patch.object(module.time,"perf_counter_ns",
                        side_effect=[1500000000,1600000000,15100000000,15200000000]):
                    recorder.finish_pass(engine,plan,1,1.1,1.3,1.4)
            sleep.assert_called_once_with(13.5)
            row=[json.loads(line) for line in (Path(directory)/"attribution.jsonl").read_text().splitlines() if json.loads(line)["event"]=="pass"][0]
            self.assertEqual(row["control_gap"]["elapsed_ns"],13500000000)
            self.assertGreaterEqual(row["control_gap"]["start_ns"],row["finished_ns"])
            self.assertEqual(row["control_gap"]["requested_ms"],13500)
            self.assertEqual(row["control_gap"]["gil_mode"],"held_via_PyDLL_nanosleep")

    def test_gil_held_pause_uses_nanosleep_and_retries_eintr_remaining_time(self):
        module=load_module()
        calls=[]
        class Pause:
            def __call__(self,request,remaining):
                calls.append((request._obj.tv_sec,request._obj.tv_nsec))
                if len(calls)==1:
                    remaining._obj.tv_sec=0
                    remaining._obj.tv_nsec=250000000
                    return -1
                return 0
        fake=SimpleNamespace(nanosleep=Pause())
        with patch.object(ctypes,"PyDLL",return_value=fake) as loader,patch.object(ctypes,"get_errno",return_value=4):
            module._hold_gil_pause(13.5)
        loader.assert_called_once_with(None,use_errno=True)
        self.assertEqual(calls,[(13,500000000),(0,250000000)])

    def test_other_modes_do_not_run_control_gap_pause(self):
        module=load_module()
        for mode in ("control","profile"):
            with self.subTest(mode=mode), tempfile.TemporaryDirectory() as directory:
                recorder=module.Recorder(Path(directory),mode,keep_per_rows=1,gap_ms=13500)
                engine,plan=SimpleNamespace(),SimpleNamespace(rows=5)
                with patch.object(recorder,"_read",return_value=dict(enabled=False,programs=[])),patch.object(
                        module,"_hold_gil_pause",side_effect=AssertionError("unexpected artificial gap")):
                    recorder.begin_pass(engine,plan,12)
                    recorder.finish_pass(engine,plan,1,1.1,1.3,1.4)
                self.assertEqual(recorder.gap_ms,0)

    def test_authoritative_row_policy_restores_original_settings_and_rejects_invalid_control(self):
        module=load_module()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            recorder=module.Recorder(root,"control",keep_per_rows=1,cohort_rows=True)
            engine=SimpleNamespace(redraft=4,redraft_min=.5,redraft_last=.2,stop_costs=(40,4),device_drafts=4,suffix=0)
            plan=SimpleNamespace(rows=9)
            control=root/"control.json"
            control.write_text('{"desired_rows":9}')
            recorder.begin_pass(engine,plan,12,max_tokens=20)
            self.assertEqual((engine.redraft,engine.redraft_min,engine.redraft_last,engine.stop_costs),(4,0,0,None))
            recorder.finish_pass(engine,plan,1,1.1,1.3,1.4)
            control.write_text('{"desired_rows":5}')
            recorder.begin_pass(engine,plan,12,max_tokens=20)
            self.assertEqual((engine.redraft,engine.redraft_min,engine.redraft_last,engine.stop_costs),(0,.5,.2,(40,4)))
            recorder.finish_pass(engine,plan,1,1.1,1.3,1.4)
            control.write_text('{"desired_rows":7}')
            with self.assertRaisesRegex(ValueError,"desired_rows"):
                recorder.begin_pass(engine,plan,12,max_tokens=20)
            self.assertEqual((engine.redraft,engine.redraft_min,engine.redraft_last,engine.stop_costs),(4,.5,.2,(40,4)))

    def test_native_cpp_report_names_are_joined_by_exact_chip_runtime_id(self):
        module=load_module()
        with tempfile.TemporaryDirectory() as directory:
            root=Path(directory)
            recorder=module.Recorder(root,"profile",keep_per_rows=1)
            report=root/"profiler/.logs/cpp_device_perf_report.csv"
            report.parent.mkdir(parents=True)
            report.write_text("GLOBAL CALL COUNT,METAL TRACE ID,METAL TRACE REPLAY SESSION ID,DEVICE ID,OP NAME\n3072,7,1,0,ttnn.matmul\n3073,7,1,1,ttnn.add\n")
            names=recorder._native_names()
            self.assertEqual(names["0:3072"]["name"],"ttnn.matmul")
            self.assertEqual(names["1:3073"]["name"],"ttnn.add")
            with report.open("a") as stream:stream.write("4096,8,1,0,GenericOp\n")
            names=recorder._native_names()
            self.assertEqual(names["0:4096"]["name"],"GenericOp")
            self.assertEqual(len(names),3)
            self.assertEqual(names["0:3072"]["observations"],1)

    def test_session_quota_stops_only_after_batch_emission_and_resets_each_request(self):
        module=load_module()
        spec=importlib.util.spec_from_file_location("models.demos.blackhole.deepseek_v41.server.attribution_session_test",SOURCE.with_name("session.py"))
        session_module=importlib.util.module_from_spec(spec)
        with patch.dict(sys.modules,{spec.name:session_module}):spec.loader.exec_module(session_module)
        with tempfile.TemporaryDirectory() as directory:
            recorder=module.Recorder(Path(directory),"control",keep_per_rows=1,passes_per_request=2)
            plan=SimpleNamespace(rows=5)
            class Engine:
                capacity=1000
                poisoned=False
                _device_attribution=recorder
                calls=0
                def reset(self): pass
                def prefill(self,tokens,on_event=None): pass
                def decode_batch(self,budget,stop_ids=()):
                    self.calls+=1
                    recorder.begin_pass(self,plan,self.calls)
                    recorder.finish_pass(self,plan,1,1.1,1.3,1.4)
                    return [11,12,13]
            engine=Engine()
            session=session_module.DS41ChatSession(SimpleNamespace(think_end_id=99),engine)
            for prompt in ([1],[2]):
                emitted=[]
                result=session.complete(prompt,50,on_token=emitted.append)
                self.assertEqual(result.token_ids,[11,12,13]*2)
                self.assertEqual(emitted,result.token_ids)
                self.assertEqual(result.finish_reason,"length")
                self.assertEqual(recorder.request_passes,2)
            self.assertEqual(engine.calls,4)

    def test_raw_retention_skips_warmup_rows_before_selecting_samples(self):
        module=load_module()
        with tempfile.TemporaryDirectory() as directory:
            recorder=module.Recorder(Path(directory),"profile",keep_per_rows=2,skip_per_rows=3)
            engine,plan=SimpleNamespace(),SimpleNamespace(rows=5)
            selected=[]
            def read(label,keep=False):
                if label.startswith("pass-"):selected.append(keep)
                return dict(enabled=True,programs=[],raw=dict(retained=keep))
            with patch.object(recorder,"_read",side_effect=read):
                for _ in range(7):
                    recorder.begin_pass(engine,plan,12)
                    recorder.finish_pass(engine,plan,1,1.1,1.3,1.4)
            self.assertEqual(selected,[False,False,False,True,True,False,False])

    def test_fused_integration_preserves_window_completion_and_submission_order(self):
        attribution = load_module()
        native_source = SOURCE.parents[1] / "tt" / "zero_stall_native.py"
        spec = importlib.util.spec_from_file_location("models.demos.blackhole.deepseek_v41.tt.native_zero_attribution_test", native_source)
        native = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(native)

        def execute(recorder):
            events = []
            pager = SimpleNamespace(
                publication_mode="rolling", replay_gap=True, order_gap=False, spare_gap=False,
                reserve_segment=lambda touched, **kwargs: events.append(("reserve", touched)) or "ticket",
                complete_segment=lambda ticket: events.append(("complete", ticket)),
                hold_writes=lambda held: events.append(("hold_writes", held)),
            )
            drive = SimpleNamespace()
            if recorder is not None:
                drive._device_attribution = recorder
            plan = SimpleNamespace(mesh=object(), drive=drive, rows=5, prefill=False, budget={})
            owner = native.NativeZeroPlan.__new__(native.NativeZeroPlan)
            owner.specs = [dict(trace=t, touched=[t], bodies=[t]) for t in (1, 2)]
            owner.plan, owner.pager, owner.ticket, owner.reservation_ms = plan, pager, None, 0.0
            fake = SimpleNamespace(
                execute_trace=lambda mesh, trace, **kwargs: events.append(("execute", trace, kwargs)),
                record_event=lambda mesh, cq: events.append(("record_event", cq)) or "done",
                event_synchronize=lambda event: events.append(("synchronize", event)),
            )
            if recorder is not None:
                recorder.begin_pass(SimpleNamespace(), plan, 12)
            with patch.dict(sys.modules, {"ttnn": fake}), patch.object(native, "perf_counter", side_effect=[1.0, 1.1, 2.0, 2.25]):
                if recorder is None:
                    result = owner._replay_fused()
                else:
                    with patch.object(recorder, "_read", side_effect=AssertionError("readout inside fused")):
                        with patch.object(attribution.time, "perf_counter_ns", side_effect=[2000000010, 2000000011, 2000000020, 2000000021]):
                            result = owner._replay_fused()
            self.assertIsNone(owner.ticket)
            self.assertEqual(plan.budget["fuse_ms"], 250.0)
            return result, events

        ordinary, ordinary_events = execute(None)
        with tempfile.TemporaryDirectory() as directory:
            recorder = attribution.Recorder(Path(directory), "control", keep_per_rows=1)
            controlled, controlled_events = execute(recorder)
            self.assertEqual(controlled, ordinary)
            self.assertEqual(controlled, ([250000000], 250.0))
            self.assertEqual(controlled_events, ordinary_events)
            self.assertEqual([event[0] for event in controlled_events], [
                "reserve", "execute", "execute", "record_event", "hold_writes", "synchronize", "hold_writes", "complete"])
            window = recorder.active["fused"][0]
            self.assertEqual((window["start_ns"], window["end_ns"]), (2000000000, 2250000000))
            self.assertEqual(window["traces"], [1, 2])
            self.assertEqual([s["trace_id"] for s in recorder.active["submissions"]], [1, 2])
            self.assertEqual([s["start_ns"] for s in recorder.active["submissions"]], [2000000010, 2000000020])

    def test_server_configures_profiler_before_importing_native_dependency(self):
        module = load_module()
        package = ModuleType("models.demos.blackhole.deepseek_v41.attribution_main_test")
        package.__path__ = []
        package.device_attribution = module
        spec = importlib.util.spec_from_file_location("models.demos.blackhole.deepseek_v41.attribution_main_test.main", SOURCE.with_name("main.py"))
        server = importlib.util.module_from_spec(spec)
        original_import = builtins.__import__
        reached_dependency = []

        class StopBeforeNativeImport(Exception):
            pass

        def import_guard(name, *args, **kwargs):
            if name == "models.demos.blackhole.qwen38_flash_next.tools.qwen38_chat_http":
                reached_dependency.append(name)
                self.assertEqual(os.environ.get("TT_METAL_DEVICE_PROFILER"), "1")
                self.assertEqual(os.environ.get("TT_METAL_TRACE_PROFILER"), "0")
                raise StopBeforeNativeImport()
            return original_import(name, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            os.environ.update(QWEN38_DS41_ATTR="profile", QWEN38_DS41_ATTR_OUT=directory)
            with patch.dict(sys.modules, {"models.demos.blackhole.deepseek_v41.attribution_main_test": package,
                                         "models.demos.blackhole.deepseek_v41.attribution_main_test.device_attribution": module}):
                with patch.object(builtins, "__import__", side_effect=import_guard):
                    with self.assertRaises(StopBeforeNativeImport):
                        spec.loader.exec_module(server)
        self.assertEqual(len(reached_dependency), 1)

    def test_unset_is_noop_and_does_not_create_output(self):
        module = load_module()
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            path = Path(directory) / "unused"
            os.environ["QWEN38_DS41_ATTR_OUT"] = str(path)
            self.assertIsNone(module.configure())
            self.assertIsNone(module.install(SimpleNamespace()))
            self.assertFalse(path.exists())
            self.assertNotIn("TT_METAL_DEVICE_PROFILER", os.environ)

    def test_profile_configuration_precedes_native_import(self):
        module = load_module()
        with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {}, clear=True):
            os.environ.update(QWEN38_DS41_ATTR="profile", QWEN38_DS41_ATTR_OUT=directory)
            with patch.object(module.importlib, "import_module", side_effect=AssertionError("native import")):
                module.configure()
            self.assertEqual(os.environ["TT_METAL_DEVICE_PROFILER"], "1")
            self.assertEqual(os.environ["TT_METAL_TRACE_PROFILER"], "0")
            self.assertEqual(os.environ["TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT"], "8192")

    def test_control_never_reads_device_and_pass_ids_survive_mtp_flush(self):
        module = load_module()
        with tempfile.TemporaryDirectory() as directory:
            recorder = module.Recorder(Path(directory), "control", keep_per_rows=1)
            engine = SimpleNamespace(passes=[])
            plan = SimpleNamespace(rows=5, prefill=False)
            with patch.object(module.importlib, "import_module", side_effect=AssertionError("native import")):
                for expected in (1, 2):
                    recorder.begin_pass(engine, plan, 12)
                    self.assertEqual(engine._attr_pass_id, expected)
                    recorder.fused(plan, [{"trace": "MeshTraceId(7)"}], 1.1, 1.2)
                    recorder.finish_pass(engine, plan, 1.0, 1.05, 1.3, 1.4)
                    engine.passes.clear()
            records = [json.loads(line) for line in (Path(directory) / "attribution.jsonl").read_text().splitlines()]
            passes = [row for row in records if row["event"] == "pass"]
            self.assertEqual([row["pass_id"] for row in passes], [1, 2])
            self.assertEqual(passes[0]["start_ns"], 1000000000)
            self.assertEqual(passes[0]["drafted_ns"], 1050000000)
            self.assertEqual(passes[0]["verified_ns"], 1300000000)
            self.assertEqual(passes[0]["finished_ns"], 1400000000)
            fused = next(row for row in records if row["event"] == "fused")
            self.assertEqual((fused["start_ns"], fused["end_ns"]), (1100000000, 1200000000))
            self.assertEqual(fused["traces"], [7])

    def test_profile_serializes_uids_and_retains_only_bounded_raw_samples(self):
        module = load_module()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            recorder = module.Recorder(root, "profile", keep_per_rows=1)
            engine = SimpleNamespace(passes=[])
            plan = SimpleNamespace(rows=5, prefill=False)
            result = SimpleNamespace(start_timestamp=10, end_timestamp=20, duration=7.0)
            invalid = SimpleNamespace(start_timestamp=2**64-1, end_timestamp=0, duration=0.0)
            program = SimpleNamespace(program_execution_uid=SimpleNamespace(runtime_id=3, trace_id=7, trace_id_counter=9),
                program_analyses_results={"DEVICE KERNEL DURATION [ns]": result, "DEVICE FW DURATION [ns]": invalid},
                core_count=1)
            raw = root / "profiler" / ".logs" / "profile_log_device.csv"
            def read(mesh):
                raw.parent.mkdir(parents=True, exist_ok=True)
                raw.write_text("raw markers\n")
            fake = SimpleNamespace(ReadDeviceProfiler=read, profiler=SimpleNamespace(get_latest_programs_perf_data=lambda: {0: [program]}))
            recorder.mesh = object()
            with patch.object(module.importlib, "import_module", return_value=fake):
                for _ in range(2):
                    recorder.begin_pass(engine, plan, 12)
                    recorder.fused(plan, [{"trace": "MeshTraceId(7)"}], 1.1, 1.2)
                    recorder.finish_pass(engine, plan, 1.0, 1.05, 1.3, 1.4)
            passes = [json.loads(line) for line in (root/"attribution.jsonl").read_text().splitlines() if json.loads(line)["event"] == "pass"]
            self.assertTrue(passes[0]["readout"]["raw"]["retained"])
            self.assertFalse(passes[1]["readout"]["raw"]["retained"])
            self.assertEqual(len(list((root/"raw").glob("*.csv"))), 1)
            p = passes[0]["readout"]["programs"][0]
            self.assertEqual((p["chip"], p["runtime_id"], p["trace_id"], p["trace_counter"]), (0, 3, 7, 9))
            self.assertEqual(p["analyses"]["DEVICE KERNEL DURATION [ns]"]["start_cycle"], 10)
            self.assertNotIn("DEVICE FW DURATION [ns]", p["analyses"])

    def test_read_failure_is_reported_and_raised(self):
        module = load_module()
        with tempfile.TemporaryDirectory() as directory:
            recorder = module.Recorder(Path(directory), "profile", keep_per_rows=1)
            recorder.mesh = object()
            fake = SimpleNamespace(ReadDeviceProfiler=lambda mesh: (_ for _ in ()).throw(RuntimeError("read failed")))
            with patch.object(module.importlib, "import_module", return_value=fake):
                with self.assertRaisesRegex(RuntimeError, "read failed"):
                    recorder.begin_pass(SimpleNamespace(), SimpleNamespace(rows=5), 12)
            records = [json.loads(line) for line in (Path(directory)/"attribution.jsonl").read_text().splitlines()]
            self.assertEqual(records[-1]["event"], "read_error")


if __name__ == "__main__":
    unittest.main()
