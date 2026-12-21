"""CPU-only prompt attribution integration and native callback-bound contracts."""
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from threading import Lock
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).parents[1]


def load(relative, name):
    name = f"models.demos.blackhole.deepseek_v41.{Path(relative).parent.name}.{name}"
    spec = importlib.util.spec_from_file_location(name, ROOT / relative)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class PromptAttributionTests(unittest.TestCase):
    def test_configuration_gates_prompt_only_and_default_retention(self):
        module = load("server/device_attribution.py", "prompt_attr_config")
        with tempfile.TemporaryDirectory() as out, patch.dict(os.environ, {}, clear=True):
            os.environ.update(QWEN38_DS41_ATTR="control", QWEN38_DS41_ATTR_OUT=out,
                              QWEN38_DS41_ATTR_PROMPT="1", QWEN38_DS41_ATTR_PROMPT_ONLY="1")
            config = module.configure()
            self.assertTrue(config["prompt_enabled"])
            self.assertTrue(config["prompt_only"])
            self.assertEqual((config["prompt_skip"], config["prompt_keep"]), (3, 2))
            os.environ["QWEN38_DS41_ATTR_PROMPT"] = "0"
            with self.assertRaisesRegex(ValueError, "PROMPT_ONLY"):
                module.configure()

    def test_prompt_only_decode_does_not_drain_pause_or_apply_quota(self):
        module = load("server/device_attribution.py", "prompt_attr_only")
        with tempfile.TemporaryDirectory() as out:
            recorder = module.Recorder(out, "control-gap", keep_per_rows=2, gap_ms=14000,
                                       passes_per_request=1, prompt_only=True)
            with patch.object(recorder, "_read", side_effect=AssertionError("decode drain")), \
                 patch.object(module, "_hold_gil_pause", side_effect=AssertionError("decode pause")):
                recorder.begin_pass(SimpleNamespace(), SimpleNamespace(), 0)
                recorder.finish_pass(None, None, 1, 2, 3, 4)
            self.assertFalse(recorder.request_limit_reached())
            self.assertFalse((Path(out) / "attribution.jsonl").exists())

    def test_prompt_retention_is_by_type_and_preserves_exact_phase_windows(self):
        module = load("server/device_attribution.py", "prompt_attr_retention")
        with tempfile.TemporaryDirectory() as out:
            recorder = module.PromptRecorder(out, "profile", keep_per_type=2, skip_per_type=3)
            plan = SimpleNamespace(rows=32, prefill=True)
            engine = SimpleNamespace(specs=[dict(trace=7, touched=[0, 1], bodies=[0])])
            reads = []
            def read(label, *, keep=False):
                reads.append((label, keep))
                return dict(enabled=True, programs=[], raw=dict(retained=keep))
            with patch.object(recorder, "_read", side_effect=read):
                for encoder in (True, False):
                    for _ in range(6):
                        recorder.begin_prompt(plan, engine, 32, 0, encoder=encoder, read=False)
                        recorder.prompt_attempt(0, 1.1, 1.2, {})
                        recorder.finish_prompt(plan, 1, 1.1, 1.2, 1.3)
            rows = [json.loads(x) for x in (Path(out)/"prompt-attribution.jsonl").read_text().splitlines()]
            passes = [r for r in rows if r["event"] == "prompt_pass"]
            self.assertEqual(len(passes), 12)
            for kind in ("prompt_encoder", "prompt_full"):
                cohort = [r for r in passes if r["kind"] == kind]
                self.assertEqual([r["readout"]["raw"]["retained"] for r in cohort],
                                 [False, False, False, True, True, False])
                self.assertEqual([r["type_sample_index"] for r in cohort], list(range(1, 7)))
                self.assertEqual(cohort[0]["start_ns"], 1_000_000_000)
                self.assertEqual(cohort[0]["finished_ns"], 1_300_000_000)
                self.assertEqual(cohort[0]["body_layers"], [0])
                self.assertEqual(cohort[0]["touched_layers"], [0, 1])
            self.assertFalse((Path(out)/"attribution.jsonl").exists())
            self.assertEqual(sum(keep for _, keep in reads), 4)

    def test_actual_prefill_method_drains_before_start_and_reads_after_finish(self):
        attribution = load("server/device_attribution.py", "prompt_attr_integration")
        live = load("tt/live_trace.py", "prompt_live_integration")
        with tempfile.TemporaryDirectory() as out:
            recorder = attribution.PromptRecorder(out, "profile", keep_per_type=1, skip_per_type=0)
            order = []
            def read(label, *, keep=False):
                order.append("baseline" if label.startswith("prompt-baseline") else "dump")
                return dict(enabled=True, programs=[], raw=dict(retained=keep))
            plan = SimpleNamespace(rows=32, budget={}, token_rows=None,
                prepare_host=lambda *a, **kw: order.append("prepare"),
                commit=lambda n: order.append("commit") or {})
            engine = SimpleNamespace(specs=[dict(trace=7, touched=[0], bodies=[0])],
                replay_live=lambda stream: (order.append("replay") or None, {}))
            plan.input_stream = object()
            trace = live.LiveDecodeTrace.__new__(live.LiveDecodeTrace)
            trace._lifecycle = Lock()
            trace._usable = lambda: None
            trace.prefill_rows = 32
            trace.drive = SimpleNamespace(next_position=0, _prompt_attribution=recorder)
            trace.prefill_engine = trace.encoder_engine = engine
            trace._prefill_plan = lambda: plan
            trace.prefill_retries = 0
            trace.prompt_pass_observer = None
            trace.poisoned = False
            def clock():
                order.append("clock")
                return {1: 1.0, 2: 1.1, 3: 1.2, 4: 1.3}[order.count("clock")]
            with patch.object(recorder, "_read", side_effect=read), patch.object(live.time, "perf_counter", side_effect=clock):
                trace.prefill_pass([0]*32, 32, 0)
            self.assertEqual(order, ["baseline", "clock", "prepare", "clock", "replay", "clock", "commit", "clock", "dump"])
            self.assertIsNone(recorder.active)
            passes = [json.loads(x) for x in (Path(out)/"prompt-attribution.jsonl").read_text().splitlines() if '"event":"prompt_pass"' in x]
            self.assertEqual(passes[0]["attempts"][0]["start_ns"], 1_100_000_000)
            self.assertEqual(passes[0]["attempts"][0]["end_ns"], 1_200_000_000)

    def test_prompt_failure_clears_active_and_surfaces_error(self):
        module = load("server/device_attribution.py", "prompt_attr_error")
        with tempfile.TemporaryDirectory() as out:
            recorder = module.PromptRecorder(out, "control", keep_per_type=1, skip_per_type=0)
            recorder.begin_prompt(SimpleNamespace(rows=32), SimpleNamespace(specs=[]), 31, 0,
                                  encoder=True, read=False)
            recorder.abort_prompt(RuntimeError("prepare failed"))
            self.assertIsNone(recorder.active)
            rows = [json.loads(x) for x in (Path(out)/"prompt-attribution.jsonl").read_text().splitlines()]
            self.assertEqual(rows[-1]["event"], "prompt_error")
            self.assertEqual(rows[-1]["valid_rows"], 31)

    def test_native_callback_bounds_preserve_order_and_exact_trace_ids(self):
        module = load("server/device_attribution.py", "prompt_attr_bounds")
        with tempfile.TemporaryDirectory() as out:
            recorder = module.PromptRecorder(out, "control", keep_per_type=1, skip_per_type=0)
            plan = SimpleNamespace(rows=32)
            engine = SimpleNamespace(specs=[dict(trace=7, touched=[0], bodies=[0]),
                                           dict(trace=9, touched=[1], bodies=[1])], native_from=0)
            recorder.begin_prompt(plan, engine, 32, 0, encoder=False, read=False)
            with patch.object(module.time, "perf_counter_ns", side_effect=[100, 200, 210, 400]):
                recorder.native_ready(engine, 0)
                recorder.native_completed(engine, 1)
                recorder.native_ready(engine, 1)
                recorder.native_completed(engine, 2)
            recorder.finish_prompt(plan, 0, 0, 0, 1)
            row = [json.loads(x) for x in (Path(out)/"prompt-attribution.jsonl").read_text().splitlines() if '"event":"prompt_pass"' in x][0]
            self.assertEqual([(v["trace_id"], v["start_ns"], v["end_ns"]) for v in row["submissions"]], [(7,100,200),(9,210,400)])
            self.assertTrue(all(v["bound_kind"] == "native_ready_to_completed" for v in row["submissions"]))

    def test_missing_native_completion_emits_error_and_clears_active(self):
        module = load("server/device_attribution.py", "prompt_missing_completion")
        with tempfile.TemporaryDirectory() as out:
            recorder = module.PromptRecorder(out, "control", keep_per_type=1, skip_per_type=0)
            plan = SimpleNamespace(rows=32)
            engine = SimpleNamespace(specs=[dict(trace=7, touched=[0], bodies=[0])])
            recorder.begin_prompt(plan, engine, 32, 0, encoder=False, read=False)
            recorder.native_ready(engine, 0)
            with self.assertRaisesRegex(RuntimeError, "completion bounds missing"):
                recorder.finish_prompt(plan, 1, 2, 3, 4)
            self.assertIsNone(recorder.active)
            rows = [json.loads(x) for x in (Path(out)/"prompt-attribution.jsonl").read_text().splitlines()]
            self.assertEqual(rows[-1]["event"], "prompt_error")

    def test_actual_native_callbacks_bracket_completed_trace_after_preparation(self):
        attribution = load("server/device_attribution.py", "prompt_native_integration")
        native = load("tt/zero_stall_native.py", "prompt_native_zero")
        with tempfile.TemporaryDirectory() as out:
            recorder = attribution.PromptRecorder(out, "control", keep_per_type=1, skip_per_type=0)
            owner = native.NativeZeroPlan.__new__(native.NativeZeroPlan)
            owner.native_from = 0
            owner.native = SimpleNamespace(last_trace_completions=0)
            owner.specs = [dict(trace=7, touched=[0], bodies=[0]), dict(trace=9, touched=[1], bodies=[1])]
            events = []
            owner.pager = SimpleNamespace(publication_mode="boundary")
            owner.host_ms = 0
            owner.plan = SimpleNamespace(rows=32, drive=SimpleNamespace(_prompt_attribution=recorder),
                                          prepare_source_group=lambda index: events.append(index) or 2)
            recorder.begin_prompt(owner.plan, owner, 32, 0, encoder=False, read=False)
            with patch.object(attribution.time, "perf_counter_ns", side_effect=[10, 20, 30, 40, 50]):
                owner.before_segment(0)
                owner.native.last_trace_completions = 1
                owner.before_segment(1)
                owner.native.last_trace_completions = 2
                owner.before_segment(2)
            self.assertEqual(events, [0])
            self.assertEqual(owner.host_ms, 2)
            self.assertEqual([(v["trace_id"],v["start_ns"],v["end_ns"]) for v in recorder.active["submissions"]],
                             [(7,20,30),(9,40,50)])
            recorder.abort_prompt(RuntimeError("test cleanup"))

    def test_native_run_window_excludes_early_trace_and_keeps_original_endpoints(self):
        module = load("server/device_attribution.py", "prompt_native_window")
        with tempfile.TemporaryDirectory() as out:
            recorder = module.PromptRecorder(out, "control", keep_per_type=1, skip_per_type=0)
            plan = SimpleNamespace(rows=32)
            engine = SimpleNamespace(specs=[dict(trace=7),dict(trace=9)],native_from=1)
            recorder.begin_prompt(plan,engine,32,0,encoder=False,read=False)
            recorder.native_window(engine,1.1,1.2)
            self.assertEqual(recorder.active["native_windows"][0]["traces"],[9])
            self.assertEqual(recorder.active["native_windows"][0]["start_ns"],1_100_000_000)
            self.assertEqual(recorder.active["native_windows"][0]["end_ns"],1_200_000_000)
            recorder.abort_prompt(RuntimeError("test cleanup"))

    def test_actual_prefill_off_path_and_prepare_exception_do_not_leave_active_state(self):
        attribution = load("server/device_attribution.py", "prompt_off_error")
        live = load("tt/live_trace.py", "prompt_live_off_error")
        with tempfile.TemporaryDirectory() as out:
            recorder = attribution.PromptRecorder(out,"control",keep_per_type=1,skip_per_type=0)
            order=[]
            plan=SimpleNamespace(rows=32,budget={},input_stream=object(),token_rows=None,
                prepare_host=lambda *a,**k:order.append("prepare"),commit=lambda n:order.append("commit") or {})
            engine=SimpleNamespace(specs=[],replay_live=lambda x:(order.append("replay") or None,{}))
            trace=live.LiveDecodeTrace.__new__(live.LiveDecodeTrace)
            trace._lifecycle=Lock();trace._usable=lambda:None;trace.prefill_rows=32
            trace.drive=SimpleNamespace(next_position=0);trace.prefill_engine=engine
            trace._prefill_plan=lambda:plan;trace.prefill_retries=0;trace.prompt_pass_observer=None;trace.poisoned=False
            with patch.object(attribution.importlib,"import_module",side_effect=AssertionError("off native read")):
                trace.prefill_pass([0]*32,32,0)
            self.assertEqual(order,["prepare","replay","commit"])
            self.assertFalse((Path(out)/"prompt-attribution.jsonl").exists())
            trace.drive._prompt_attribution=recorder
            def fail(*args,**kwargs):
                raise RuntimeError("prepare failed")
            plan.prepare_host=fail
            with self.assertRaisesRegex(RuntimeError,"prepare failed"):
                trace.prefill_pass([0]*32,32,0)
            self.assertTrue(trace.poisoned)
            self.assertIsNone(recorder.active)
            rows=[json.loads(x) for x in (Path(out)/"prompt-attribution.jsonl").read_text().splitlines()]
            self.assertEqual(rows[-1]["event"],"prompt_error")

    def test_actual_native_replay_uses_existing_timer_and_completes_all_prompt_bounds(self):
        attribution = load("server/device_attribution.py", "prompt_native_replay_attr")
        native = load("tt/zero_stall_native.py", "prompt_native_replay")
        class Runner:
            last_trace_replays = last_trace_completions = last_host_callbacks = 0
            last_trace_wall_ns = []
            last_hits = last_miss_callbacks = 0
            def __init__(self,state):
                self.entries=[]
            def append_callback(self,callback):
                self.entries.append(callback)
            def append_trace(self,mesh,trace,cq_id=0):
                self.entries.append(trace)
            def run(self,pipeline_b=False):
                self.last_trace_replays=self.last_trace_completions=self.last_host_callbacks=0
                self.last_trace_wall_ns=[]
                for entry in self.entries:
                    if callable(entry):
                        self.last_host_callbacks+=1
                        entry()
                    else:
                        self.last_trace_replays+=1
                        self.last_trace_completions+=1
                        self.last_trace_wall_ns.append(1000)
        with tempfile.TemporaryDirectory() as out:
            recorder=attribution.PromptRecorder(out,"control",keep_per_type=1,skip_per_type=0)
            specs=[dict(trace=7,touched=[0],bodies=[0]),dict(trace=9,touched=[1],bodies=[1])]
            finish=[]
            def completed(**kwargs):
                finish.append(kwargs)
                return None,{}
            plan=SimpleNamespace(rows=32,prefill=True,drive=SimpleNamespace(mesh=object(),_prompt_attribution=recorder),
                pager=SimpleNamespace(publication_mode="boundary"),traces=[7,9],native_segment_specs=lambda:specs,
                begin_live=lambda stream:None,prepare_source_group=lambda index:0,
                finish_live=completed,budget={})
            owner=native.NativeZeroPlan(plan,num_command_queues=2,
                native_module=SimpleNamespace(NativeMoEResidency=lambda n:object(),NativeMoETokenRunner=Runner),
                verify=lambda:None)
            recorder.begin_prompt(plan,owner,32,0,encoder=False,read=False)
            with patch.object(native,"perf_counter",side_effect=[1.1,1.2]), \
                 patch.object(recorder,"_read",side_effect=AssertionError("read inside native replay")):
                _,stats=owner.replay_live(object())
            recorder.prompt_attempt(0,1.05,1.25,stats)
            window=recorder.active["native_windows"][0]
            self.assertEqual(window["start_ns"],1_100_000_000)
            self.assertEqual(window["end_ns"],1_200_000_000)
            self.assertAlmostEqual((window["end_ns"]-window["start_ns"])/1e6,finish[0]["dispatch_ms"])
            self.assertEqual([s["trace_id"] for s in recorder.active["submissions"]],[7,9])
            recorder.finish_prompt(plan,1,1.05,1.25,1.3)
            record=[json.loads(x) for x in (Path(out)/"prompt-attribution.jsonl").read_text().splitlines() if '"event":"prompt_pass"' in x][0]
            self.assertTrue(record["trace_bounds_complete"])
            self.assertEqual(record["expected_trace_executions"],2)

    def test_prompt_quota_is_explicit_and_only_counts_completed_full_passes(self):
        module=load("server/device_attribution.py","prompt_quota")
        with tempfile.TemporaryDirectory() as out:
            recorder=module.PromptRecorder(out,"control",keep_per_type=0,skip_per_type=0,full_limit=2)
            plan=SimpleNamespace(rows=32);engine=SimpleNamespace(specs=[])
            for encoder in (True,True,False,False):
                recorder.check_prompt_quota(0)
                recorder.begin_prompt(plan,engine,32,0,encoder=encoder,read=False)
                recorder.finish_prompt(plan,1,2,3,4)
            with self.assertRaises(module.PromptQuotaReached):
                recorder.check_prompt_quota(128)
            rows=[json.loads(x) for x in (Path(out)/"prompt-attribution.jsonl").read_text().splitlines()]
            self.assertEqual(rows[-1]["event"],"prompt_quota")
            self.assertEqual(rows[-1]["completed_full_passes"],2)
            self.assertEqual(rows[-1]["next_position"],128)
            self.assertEqual(rows[-1]["prompt_pass_id"],4)

    def test_control_prompt_gap_is_type_specific_and_after_finished(self):
        module=load("server/device_attribution.py","prompt_gap")
        with tempfile.TemporaryDirectory() as out:
            recorder=module.PromptRecorder(out,"control-gap",keep_per_type=0,skip_per_type=0,
                encoder_gap_ms=8000,full_gap_ms=16000)
            plan=SimpleNamespace(rows=32);engine=SimpleNamespace(specs=[])
            with patch.object(module,"_hold_gil_pause") as pause:
                for encoder in (True,False):
                    recorder.begin_prompt(plan,engine,32,0,encoder=encoder,read=False)
                    with patch.object(module.time,"perf_counter_ns",side_effect=[5_000_000_000,5_100_000_000,22_000_000_000,22_100_000_000]):
                        recorder.finish_prompt(plan,1,2,3,4)
            self.assertEqual([c.args for c in pause.call_args_list],[(8.0,),(16.0,)])
            rows=[json.loads(x) for x in (Path(out)/"prompt-attribution.jsonl").read_text().splitlines() if '"event":"prompt_pass"' in x]
            self.assertTrue(all(r["control_gap"]["start_ns"]>=r["finished_ns"] for r in rows))
            self.assertEqual([r["control_gap"]["requested_ms"] for r in rows],[8000,16000])

    def test_actual_prefill_quota_stops_before_timer_preparation_and_poison_handler(self):
        attribution=load("server/device_attribution.py","prompt_quota_live_attr")
        live=load("tt/live_trace.py","prompt_quota_live")
        with tempfile.TemporaryDirectory() as out:
            recorder=attribution.PromptRecorder(out,"control",keep_per_type=0,skip_per_type=0,full_limit=1)
            recorder.seen_rows["prompt_full"]=1
            recorder.sequence=7
            trace=live.LiveDecodeTrace.__new__(live.LiveDecodeTrace)
            trace._lifecycle=Lock();trace._usable=lambda:None;trace.prefill_rows=32;trace.poisoned=False
            trace.drive=SimpleNamespace(next_position=96,_prompt_attribution=recorder)
            trace._prefill_plan=lambda:(_ for _ in ()).throw(AssertionError("quota must precede plan/preparation"))
            with patch.object(live.time,"perf_counter",side_effect=AssertionError("quota must precede timed window")):
                with self.assertRaises(attribution.PromptQuotaReached):
                    trace.prefill_pass([0]*32,32,96)
            self.assertFalse(trace.poisoned)
            self.assertFalse(trace._lifecycle.locked())
            self.assertEqual(recorder.sequence,7)
            self.assertIsNone(recorder.active)

    def test_prompt_full_limit_requires_explicit_prompt_only_and_finite_gaps(self):
        module=load("server/device_attribution.py","prompt_quota_gate")
        with tempfile.TemporaryDirectory() as out,patch.dict(os.environ,{},clear=True):
            os.environ.update(QWEN38_DS41_ATTR="control-gap",QWEN38_DS41_ATTR_OUT=out,
                QWEN38_DS41_ATTR_PROMPT="1",QWEN38_DS41_ATTR_PROMPT_FULL_LIMIT="13")
            with self.assertRaisesRegex(ValueError,"PROMPT_ONLY"):
                module.configure()
            os.environ["QWEN38_DS41_ATTR_PROMPT_ONLY"]="1"
            os.environ["QWEN38_DS41_ATTR_PROMPT_ENCODER_GAP_MS"]="8000"
            os.environ["QWEN38_DS41_ATTR_PROMPT_FULL_GAP_MS"]="16000"
            config=module.configure()
            self.assertEqual((config["prompt_limit"],config["prompt_encoder_gap"],config["prompt_full_gap"]),(13,8000,16000))
            os.environ["QWEN38_DS41_ATTR_PROMPT_FULL_GAP_MS"]="nan"
            with self.assertRaisesRegex(ValueError,"finite"):
                module.configure()

    def test_install_routes_requests_and_reports_effective_prompt_gap_configuration(self):
        for mode in ("control-gap","profile"):
            module=load("server/device_attribution.py","prompt_install_"+mode.replace("-","_"))
            with self.subTest(mode=mode),tempfile.TemporaryDirectory() as out,patch.dict(os.environ,{},clear=True):
                os.environ.update(QWEN38_DS41_ATTR=mode,QWEN38_DS41_ATTR_OUT=out,
                    QWEN38_DS41_ATTR_PROMPT="1",QWEN38_DS41_ATTR_PROMPT_ONLY="1",
                    QWEN38_DS41_ATTR_PROMPT_FULL_LIMIT="13",QWEN38_DS41_ATTR_PROMPT_ENCODER_GAP_MS="8000",
                    QWEN38_DS41_ATTR_PROMPT_FULL_GAP_MS="16000",QWEN38_DS41_ATTR_PASSES_PER_REQUEST="13")
                module.configure()
                drive=SimpleNamespace(mesh=object())
                engine=SimpleNamespace(base=SimpleNamespace(drive=drive),verifier=object())
                recorder=module.install(engine)
                recorder.begin_request()
                self.assertIs(recorder.prompt_recorder,drive._prompt_attribution)
                self.assertTrue(recorder.prompt_only)
                self.assertFalse(recorder.request_limit_reached())
                rows=[json.loads(x) for x in (Path(out)/"prompt-attribution.jsonl").read_text().splitlines()]
                self.assertEqual(rows[0]["full_limit"],13)
                self.assertEqual((rows[0]["encoder_gap_ms"],rows[0]["full_gap_ms"]),
                                 (8000,16000) if mode=="control-gap" else (0,0))
                self.assertEqual(rows[-1]["event"],"request_begin")
                self.assertEqual(rows[-1]["request_id"],1)


if __name__ == "__main__":
    unittest.main()
