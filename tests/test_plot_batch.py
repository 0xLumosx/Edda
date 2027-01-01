import concurrent.futures
import contextlib
import io
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace
from unittest import TestCase, main, mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "worker"))
import plot_batch


class Agent:
    def __init__(self, kind="transformers"):
        self.role = "infer"
        self.engine = kind
        self.infer_engine = SimpleNamespace(gpu_lock=threading.RLock(), load=lambda: None, is_loaded=lambda: True,
                                            base_model_id="local", active_model_key=None, port=1234)
        self.active_infer_stops = {}
        self.active_run_id = None
        self.status = "inferring"
        self.messages = []
        self.plots = plot_batch.PlotBatcher(self)

    def emit_threadsafe(self, data):
        self.messages.append(data)

    def submit(self, i, **opts):
        msg = dict(requestId=str(i), messages=[{"role":"user","content":str(i)}], **opts)
        event = threading.Event()
        self.active_infer_stops[str(i)] = event
        self.plots.submit(msg, event)
        return event

    def finish(self):
        deadline = time.monotonic()+4
        while self.active_infer_stops and time.monotonic()<deadline:
            time.sleep(.005)
        self.plots.close()
        self.plots.thread.join(2)
        assert not self.active_infer_stops
        return {x["requestId"]:x["content"] for x in self.messages if x["type"]=="infer_chunk"}


class BatchChecks(TestCase):
    def setUp(self):
        config=mock.patch.dict(os.environ, EDDA_PLOT_BATCH="4", EDDA_PLOT_VLLM_PYTHON="")
        config.start()
        self.addCleanup(config.stop)

    def test_memory_barrier_uses_visible_device_and_honors_interrupt(self):
        cuda=mock.Mock()
        cuda.is_available.return_value=True
        cuda.mem_get_info.side_effect=[(1356,2352),(2100,2352),(1356,2352)]
        with mock.patch.dict(sys.modules,torch=SimpleNamespace(cuda=cuda)), \
             mock.patch.object(plot_batch.time,"sleep") as sleep:
            plot_batch.wait_for_gpu_memory(.88,lambda:False)
            sleep.assert_called_once_with(.5)
            with self.assertRaises(MemoryError):
                plot_batch.wait_for_gpu_memory(.88,lambda:False,timeout=0)
            plot_batch.wait_for_gpu_memory(.88,lambda:True)
        self.assertEqual(cuda.mem_get_info.call_count,3)

    def test_recovery_and_idle_reuse_until_writer(self):
        agent=Agent()
        p=agent.plots
        p.python="isolated"
        agent._emit_telemetry_now=mock.Mock()
        engine=agent.infer_engine
        engine.max_model_len=16384
        engine.active_model_path="base"
        engine.loaded_loras={}
        engine.precision_mode="4bit"
        engine._unload_unlocked=mock.Mock()
        engine._load_unlocked=mock.Mock()
        side=mock.Mock(precision_mode="vllm-4bit",gpu_memory_utilization=.88)
        mod=SimpleNamespace(VllmInferenceEngine=lambda *a:side)
        def wait_until(fn):
            deadline=time.monotonic()+3
            while not fn() and time.monotonic()<deadline: time.sleep(.005)
            self.assertTrue(fn())
        def send(i):
            agent.submit(i,bulk=True)
            wait_until(lambda: not agent.active_infer_stops)
        with mock.patch.dict(sys.modules,inference_engine=mod), \
                mock.patch.object(plot_batch,"native_generate",return_value=[("native","stop")]), \
                mock.patch.object(plot_batch,"vllm_generate",return_value=("fast","stop")), \
                mock.patch.object(plot_batch,"wait_for_gpu_memory",side_effect=[MemoryError(),None]) as check, \
                mock.patch.object(p.cond,"wait",wraps=p.cond.wait) as waits:
            send(0)
            self.assertEqual(p.runtime(),("transformers","4bit"))
            self.assertGreater(p.retry_at,time.monotonic())
            self.assertEqual(p.python,"isolated")
            send(1)
            self.assertEqual(check.call_count,1)
            with p.cond: p.retry_at=time.monotonic()-1
            send(2)
            wait_until(lambda:agent.status=="idle")
            self.assertEqual(p.runtime(),("vllm","vllm-4bit"))
            self.assertEqual(p.failures,0)
            self.assertEqual(waits.call_args,mock.call())
            send(3)
            side.load.assert_called_once()
            p.yield_to_writer()
            wait_until(lambda:p.sidecar is None)
            self.assertEqual(p.runtime(),("transformers","4bit"))
            send(4)
            self.assertEqual(agent.finish(),{"0":"native","1":"native","2":"fast","3":"fast","4":"native"})
            self.assertEqual(check.call_count,2)
            self.assertEqual(len([m for m in agent.messages if m["type"]=="infer_done"]),5)

    def test_retry_is_bounded_and_shared_by_failed_batch(self):
        p=Agent().plots
        with mock.patch.object(plot_batch.time,"monotonic",return_value=100):
            for delay in [30,60,120,240,300,300]:
                p.retry_at=0
                p._defer_retry(OSError())
                p._defer_retry(OSError())
                self.assertEqual(p.retry_at,100+delay)

    def test_temperature_and_cancellation(self):
        agent=Agent()
        sizes=[]
        def native(engine, group):
            self.assertEqual(len({msg["temperature"] for msg,event in group}),1)
            sizes.append(len(group))
            return [(msg["requestId"],"stop") for msg,event in group]
        with mock.patch.object(plot_batch,"native_generate",side_effect=native):
            with agent.plots.cond:
                for i in range(8):
                    event=agent.submit(i,temperature=.35 if i<4 else .45)
                    if i==5:event.set()
            self.assertEqual(agent.finish(),{str(i):str(i) for i in range(8) if i!=5})
        self.assertEqual(sizes,[4,3])
        self.assertEqual(agent.status,"idle")

    def test_oom_isolation_and_smaller_batches(self):
        agent=Agent()
        sizes=[]
        class OOM(Exception):pass
        def native(engine, group):
            sizes.append(len(group))
            if len(group)>2:raise OOM("split")
            if any(msg["requestId"]=="1" for msg,ev in group):raise ValueError("input too long")
            return [(msg["requestId"],"stop") for msg,event in group]
        fake=SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=OOM, empty_cache=mock.Mock()))
        with mock.patch.object(plot_batch,"native_generate",side_effect=native),mock.patch.dict(sys.modules,torch=fake):
            with agent.plots.cond:
                for i in range(4):agent.submit(i)
            self.assertEqual(agent.finish(),{"0":"0","2":"2","3":"3"})
        self.assertEqual(agent.plots.size,2)
        self.assertEqual(sizes,[4,2,1,1,2])
        self.assertEqual([m["requestId"] for m in agent.messages if m["type"]=="infer_error"],["1"])

    def test_continuous_admission_while_slow_row_waits(self):
        agent=Agent("vllm")
        fifth=threading.Event()
        def begin(req,timeout):
            body=json.loads(req.data)
            i=body["messages"][0]["content"]
            if i=="0":self.assertTrue(fifth.wait(2))
            if i=="4":fifth.set()
            self.assertEqual(body["response_format"],{"type":"json_object"})
            self.assertFalse(body["chat_template_kwargs"]["enable_thinking"])
            self.assertEqual(body["presence_penalty"],0)
            return io.BytesIO(json.dumps({"choices":[{"finish_reason":"stop","message":{"content":i}}]}).encode())
        with mock.patch.object(plot_batch.urllib.request,"urlopen",side_effect=begin):
            for i in range(7):agent.submit(i)
            self.assertEqual(agent.finish(),{str(i):str(i) for i in range(7)})
        self.assertTrue(fifth.is_set())
        self.assertLessEqual(max(m.get("plotBatch",0) for m in agent.messages),4)

    def test_vllm_failure_restores_native_and_loras(self):
        agent=Agent()
        agent.plots.python="isolated"
        agent._emit_telemetry_now=mock.Mock()
        engine=agent.infer_engine
        engine.max_model_len=16384
        engine.active_model_path="base"
        engine.loaded_loras={"abc":"./path"}
        engine.mount_adapter=mock.Mock()
        engine._unload_unlocked=mock.Mock()
        engine._load_unlocked=mock.Mock()
        sidecar=mock.Mock()
        sidecar.gpu_memory_utilization=.88
        sidecar.load.side_effect=ValueError("unavailable")
        mod=SimpleNamespace(VllmInferenceEngine=lambda *a:sidecar)
        with mock.patch.dict(sys.modules,inference_engine=mod),mock.patch.object(plot_batch,"native_generate",return_value=[("a","stop")]):
            agent.submit(0,bulk=True)
            self.assertEqual(agent.finish(),{"0":"a"})
        engine._load_unlocked.assert_called_once()
        engine.mount_adapter.assert_called_once_with("abc",Path("path"))
        self.assertEqual(agent.plots.backend,"transformers")
        sidecar.unload.assert_called_once()

    def test_vllm_request_failure_only_replays_failed_row_on_native(self):
        agent=Agent()
        agent.plots.python="isolated"
        agent._emit_telemetry_now=mock.Mock()
        engine=agent.infer_engine
        engine.max_model_len=16384
        engine.active_model_path="base"
        engine.loaded_loras={}
        engine._unload_unlocked=mock.Mock()
        engine._load_unlocked=mock.Mock()
        sidecar=mock.Mock()
        sidecar.gpu_memory_utilization=.88
        mod=SimpleNamespace(VllmInferenceEngine=lambda *a:sidecar)
        def handle(_,msg,stop):
            if msg["requestId"]=="1":raise OSError("closed")
            return "a","stop"
        with mock.patch.dict(sys.modules,inference_engine=mod),mock.patch.object(plot_batch,"vllm_generate",side_effect=handle), \
                mock.patch.object(plot_batch,"native_generate",return_value=[("b","stop")]) as native:
            with agent.plots.cond:
                agent.submit(0,bulk=True)
                agent.submit(1,bulk=True)
            self.assertEqual(agent.finish(),{"0":"a","1":"b"})
            self.assertEqual([m["requestId"] for m,event in native.call_args.args[1]],["1"])
        self.assertEqual(len([m for m in agent.messages if m["type"]=="infer_done"]),2)
        self.assertEqual(agent.plots.backend,"transformers")

    def test_real_tensor_padding_eos_and_independent_caps(self):
        import torch
        if not hasattr(torch,"tensor"):
            self.skipTest("other suites installed a stub; run this file separately")
        class Tokenizer:
            pad_token_id=0
            eos_token_id=2
            def apply_chat_template(self,msg,**opts):
                assert opts==dict(tokenize=False,add_generation_prompt=True,enable_thinking=False)
                return msg[0]["content"]
            def encode(self,text,**opts):return list(map(int,text))
            def decode(self,ids,**opts):return str(ids)
        def generate(**kw):
            self.assertEqual(kw["input_ids"].tolist(),[[0,0,3],[4,5,6]])
            self.assertEqual(kw["attention_mask"].tolist(),[[0,0,1],[1,1,1]])
            self.assertNotIn("logits_processor",kw)
            self.assertNotIn("streamer",kw)
            self.assertEqual(kw["max_new_tokens"],24)
            ids=torch.ones(2,3+17,dtype=torch.long)
            self.assertEqual(kw["stopping_criteria"][0](ids,None).tolist(),[True,False])
            return torch.tensor([[0,0,3]+[8]*16+[2],[4,5,6,7,2]+[0]*15])
        model=SimpleNamespace(device="cpu",generate=generate,generation_config=SimpleNamespace(eos_token_id=[2,9]),
                              disable_adapter=mock.Mock(return_value=contextlib.nullcontext()))
        engine=SimpleNamespace(model=model,tokenizer=Tokenizer(),max_model_len=50,has_peft_wrapper=True)
        items=[(dict(messages=[{"content":s}],maxTokens=n),threading.Event()) for s,n in [("3",16),("456",24)]]
        result=plot_batch.native_generate(engine,items)
        self.assertEqual(result,[(str([8]*16),"length"),("[7]","stop")])
        model.disable_adapter.assert_called_once()
        engine.max_model_len=25
        with self.assertRaises(ValueError):plot_batch.native_generate(engine,items)


if __name__=="__main__":
    main()
