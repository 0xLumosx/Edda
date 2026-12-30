import http.server
import inspect
import math
import os
import shutil
import sys
import tempfile
import threading
import time
import types
import unittest
from pathlib import Path

WORKER_DIR = Path(__file__).resolve().parent.parent / "worker"
if str(WORKER_DIR) not in sys.path:
    sys.path.insert(0, str(WORKER_DIR))


def _install_ml_stubs():
    """Installs lightweight stubs for torch/peft/transformers/inference_engine when running in CPU-only CI."""
    if "torch" not in sys.modules:
        torch_mod = types.ModuleType("torch")
        torch_mod.Tensor = object
        torch_mod.long = "long"
        torch_mod.float32 = "float32"
        torch_mod.float16 = "float16"
        torch_mod.bfloat16 = "bfloat16"
        torch_mod.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            get_device_capability=lambda idx=0: (8, 0),
            empty_cache=lambda: None,
            ipc_collect=lambda: None,
        )
        torch_mod.nn = types.SimpleNamespace(functional=types.ModuleType("torch.nn.functional"))
        torch_mod.utils = types.SimpleNamespace(
            checkpoint=types.SimpleNamespace(checkpoint=lambda fn, *a, **kw: fn(*a, **kw)),
            data=types.SimpleNamespace(Dataset=object),
        )
        sys.modules["torch"] = torch_mod
        sys.modules["torch.nn"] = torch_mod.nn
        sys.modules["torch.nn.functional"] = torch_mod.nn.functional
        sys.modules["torch.utils"] = torch_mod.utils
        sys.modules["torch.utils.checkpoint"] = torch_mod.utils.checkpoint
        sys.modules["torch.utils.data"] = torch_mod.utils.data

    if "peft" not in sys.modules:
        peft_mod = types.ModuleType("peft")
        peft_mod.LoraConfig = object
        peft_mod.PeftModel = object
        peft_mod.TaskType = types.SimpleNamespace(CAUSAL_LM="CAUSAL_LM")
        peft_mod.get_peft_model = lambda m, c: m
        peft_mod.prepare_model_for_kbit_training = lambda m, **kw: m
        sys.modules["peft"] = peft_mod

    if "transformers" not in sys.modules:
        tr_mod = types.ModuleType("transformers")
        tr_mod.AutoTokenizer = object
        tr_mod.BitsAndBytesConfig = object
        tr_mod.EarlyStoppingCallback = object
        tr_mod.Trainer = type("Trainer", (), {"__init__": lambda self, *a, **kw: None})
        tr_mod.TrainerCallback = type("TrainerCallback", (), {})
        tr_mod.TrainingArguments = type("TrainingArguments", (), {"__init__": lambda self, **kw: None})
        sys.modules["transformers"] = tr_mod

    if "inference_engine" not in sys.modules:
        ie_mod = types.ModuleType("inference_engine")
        ie_mod.load_pretrained_text_model = lambda *a, **kw: None
        ie_mod.resolve_model_source = lambda x: x
        ie_mod.create_inference_engine = lambda **kw: types.SimpleNamespace(
            hardware_info=lambda: {"gpuName": "MockGPU", "vramTotalMb": 32768, "computeCap": "9.0"},
            base_model_id=kw.get("base_model_id", "Qwen/Qwen3-14B"),
            active_model_key=None,
            precision_mode="4bit",
            loaded_loras={},
            is_loaded=lambda: False,
        )
        sys.modules["inference_engine"] = ie_mod

    if "websockets" not in sys.modules:
        sys.modules["websockets"] = types.ModuleType("websockets")


_install_ml_stubs()

import trainer_engine  # noqa: E402
import storage_client  # noqa: E402
import edda_worker  # noqa: E402


class MockTA_Transformers5Float:
    """Simulates transformers 5.x: warmup_ratio removed; warmup_steps accepts float < 1.0 or int."""

    def __init__(
        self,
        output_dir="",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_steps=0,
        weight_decay=0.01,
        optim="paged_adamw_8bit",
        logging_steps=1,
        save_strategy="no",
        seed=42,
        bf16=False,
        fp16=False,
        gradient_checkpointing=True,
        report_to="none",
        disable_tqdm=True,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        max_steps=-1,
        num_train_epochs=2.0,
        eval_strategy="no",
        eval_steps=None,
        per_device_eval_batch_size=1,
        prediction_loss_only=True,
        save_steps=None,
        save_total_limit=None,
        load_best_model_at_end=False,
        metric_for_best_model=None,
        greater_is_better=None,
        neftune_noise_alpha=None,
        gradient_checkpointing_kwargs=None,
    ):
        self.output_dir = output_dir
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.num_train_epochs = num_train_epochs
        self.learning_rate = learning_rate
        self.neftune_noise_alpha = neftune_noise_alpha

    def get_warmup_steps(self, num_training_steps: int) -> int:
        if self.warmup_steps < 1:
            return math.ceil(num_training_steps * self.warmup_steps)
        return int(self.warmup_steps)


class MockTA_IntOnlyWarmupSteps(MockTA_Transformers5Float):
    """Simulates a strict int-only TrainingArguments where float warmup_steps raises TypeError/ValueError."""

    def __init__(self, warmup_steps=0, **kwargs):
        if isinstance(warmup_steps, float):
            raise TypeError("warmup_steps must be int")
        super().__init__(warmup_steps=warmup_steps, **kwargs)


class MockTA_Transformers4:
    """Simulates transformers 4.x where warmup_ratio parameter still exists."""

    def __init__(
        self,
        output_dir="",
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=2e-5,
        lr_scheduler_type="cosine",
        warmup_ratio=0.0,
        warmup_steps=0,
        weight_decay=0.01,
        optim="paged_adamw_8bit",
        logging_steps=1,
        save_strategy="no",
        seed=42,
        bf16=False,
        fp16=False,
        gradient_checkpointing=True,
        report_to="none",
        disable_tqdm=True,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        max_steps=-1,
        num_train_epochs=2.0,
    ):
        self.warmup_ratio = warmup_ratio
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.num_train_epochs = num_train_epochs

    def get_warmup_steps(self, num_training_steps: int) -> int:
        if self.warmup_steps > 0:
            return int(self.warmup_steps)
        return math.ceil(num_training_steps * self.warmup_ratio)


class TestIssue1HeterogeneousExtraction(unittest.TestCase):
    def test_extract_sft_messages_never_short_circuits_on_dataset_format(self):
        mixed_records = [
            {"messages": [{"role": "user", "content": "u1"}, {"role": "assistant", "content": "a1"}]},
            {"conversations": [{"from": "human", "value": "u2"}, {"from": "gpt", "value": "a2"}]},
            {
                "context": "Instruction: 模仿鲁迅口吻写一句\nInput: 外面下雨了\nAnswer: ",
                "target": "雨声淅沥，倒把街上的喧闹洗得清净。",
            },
            {"Input": "写雪夜", "Output": "雪光映在纸窗上，一片冷白。"},
            {"Question": "何为沉默？", "Answer": "不言而自明。"},
            {"text": "纯文本小说段落。"},
        ]

        # Even when dataset_format claims "messages" or "sharegpt", ALL 6 heterogeneous records must extract!
        for fmt in ("messages", "sharegpt", "alpaca", "mixed"):
            extracted = [trainer_engine._extract_sft_messages(r, fmt) for r in mixed_records]
            self.assertEqual(len([x for x in extracted if x is not None]), 6, f"dropped records under format={fmt}")

        # Verify wrapper stripped on context/target record
        luxun_msgs = trainer_engine._extract_sft_messages(mixed_records[2], "messages")
        assert luxun_msgs is not None
        self.assertEqual(luxun_msgs[0]["role"], "user")
        self.assertIn("模仿鲁迅口吻写一句", luxun_msgs[0]["content"])
        self.assertIn("外面下雨了", luxun_msgs[0]["content"])
        self.assertNotIn("Answer:", luxun_msgs[0]["content"])
        self.assertEqual(luxun_msgs[1]["content"], "雨声淅沥，倒把街上的喧闹洗得清净。")

    def test_question_query_prompt_with_context_and_case_insensitive_dpo(self):
        qa_rec = {
            "question": "作者为何叹气？",
            "context": "窗外下着冷雨，他合上旧书叹了口气。",
            "answer": "因记起往事。",
        }
        msgs = trainer_engine._extract_sft_messages(qa_rec, "alpaca")
        assert msgs is not None
        self.assertIn("作者为何叹气？", msgs[0]["content"])
        self.assertIn("窗外下着冷雨", msgs[0]["content"])
        self.assertEqual(msgs[1]["content"], "因记起往事。")

        user_asst = {"User": "写雪夜", "Assistant": "窗外无声落雪。"}
        msgs2 = trainer_engine._extract_sft_messages(user_asst, "messages")
        assert msgs2 is not None
        self.assertEqual(msgs2[0]["content"], "写雪夜")
        self.assertEqual(msgs2[1]["content"], "窗外无声落雪。")

        dpo = trainer_engine._extract_dpo_sample({"Prompt": "写雪", "Chosen": "好文", "Rejected": "套话"})
        assert dpo is not None
        self.assertEqual(dpo, (None, "写雪", "好文", "套话"))


class TestIssue2WarmupAndProbeProtocol(unittest.TestCase):
    def setUp(self):
        self.orig_ta = trainer_engine.TrainingArguments
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="edda_ta_test_"))

    def tearDown(self):
        trainer_engine.TrainingArguments = self.orig_ta
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_transformers5_epoch_mode_warmup_is_active_not_zero(self):
        trainer_engine.TrainingArguments = MockTA_Transformers5Float
        logs = []
        ta, _ = trainer_engine._build_training_args(
            work_dir=self.tmp_dir,
            config={"epochs": 2, "maxSteps": -1, "batchSize": 1, "gradAccum": 8, "warmupRatio": 0.05},
            use_bf16=True,
            use_fp16=False,
            has_val=False,
            train_dataset_size=579,
            log_fn=logs.append,
        )
        self.assertAlmostEqual(ta.warmup_steps, 0.05)
        self.assertEqual(ta.get_warmup_steps(146), 8)
        self.assertTrue(any("[Warmup]" in l and "effective_warmup_steps=8" in l for l in logs), logs)

    def test_int_only_warmup_steps_falls_back_to_computed_epoch_steps(self):
        trainer_engine.TrainingArguments = MockTA_IntOnlyWarmupSteps
        logs = []
        ta, _ = trainer_engine._build_training_args(
            work_dir=self.tmp_dir,
            config={"epochs": 2, "maxSteps": -1, "batchSize": 1, "gradAccum": 8, "warmupRatio": 0.05},
            use_bf16=True,
            use_fp16=False,
            has_val=False,
            train_dataset_size=579,
            log_fn=logs.append,
        )
        self.assertIsInstance(ta.warmup_steps, int)
        self.assertEqual(ta.warmup_steps, 8)
        self.assertTrue(any("warmup_steps_int" in l for l in logs), logs)

    def test_transformers4_warmup_ratio_still_supported(self):
        trainer_engine.TrainingArguments = MockTA_Transformers4
        ta, _ = trainer_engine._build_training_args(
            work_dir=self.tmp_dir,
            config={"epochs": 2, "maxSteps": -1, "batchSize": 1, "gradAccum": 8, "warmupRatio": 0.08},
            use_bf16=True,
            use_fp16=False,
            has_val=False,
            train_dataset_size=200,
        )
        self.assertAlmostEqual(ta.warmup_ratio, 0.08)
        self.assertEqual(ta.get_warmup_steps(50), 4)

    def test_explicit_zero_warmup_ratio_respected(self):
        trainer_engine.TrainingArguments = MockTA_Transformers5Float
        ta, _ = trainer_engine._build_training_args(
            work_dir=self.tmp_dir,
            config={"epochs": 2, "maxSteps": -1, "batchSize": 1, "gradAccum": 8, "warmupRatio": 0},
            use_bf16=True,
            use_fp16=False,
            has_val=False,
            train_dataset_size=579,
        )
        self.assertEqual(ta.warmup_steps, 0)
        self.assertEqual(ta.get_warmup_steps(146), 0)

    def test_transitional_deprecated_noop_warmup_ratio_falls_through_to_warmup_steps(self):
        class MockTA_DeprecatedNoopRatio(MockTA_Transformers5Float):
            def __init__(self, warmup_ratio=0.0, warmup_steps=0, **kwargs):
                # Simulates a transitional 5.x signature that still accepts warmup_ratio but ignores it
                del warmup_ratio
                super().__init__(warmup_steps=warmup_steps, **kwargs)

        trainer_engine.TrainingArguments = MockTA_DeprecatedNoopRatio
        logs = []
        ta, _ = trainer_engine._build_training_args(
            work_dir=self.tmp_dir,
            config={"epochs": 2, "maxSteps": -1, "batchSize": 1, "gradAccum": 8, "warmupRatio": ""},
            use_bf16=True,
            use_fp16=False,
            has_val=False,
            train_dataset_size=579,
            log_fn=logs.append,
        )
        self.assertAlmostEqual(ta.warmup_steps, 0.05)
        self.assertEqual(ta.get_warmup_steps(146), 8)
        self.assertTrue(any("warmup_steps_ratio" in l and "effective_warmup_steps=8" in l for l in logs), logs)

    def test_probe_system_prompt_protocol_matching(self):
        scheme_a_sys = (
            "你是资深中文小说文风精修作家。请将给定的「压缩剧情逻辑草稿」展开并改写为目标文风的完整小说正文。\n"
            "改写铁律：\n1. 100% 忠实保留草稿中的全部人物、事件顺序，绝不增删关键剧情。\n\n"
            "叙事人称锁定：第三人称\n\n"
            "目标文风：川端康成物哀写意"
        )

        # Free-form creative probe must NOT inherit Scheme A rewrite lock rules, but SHOULD retain style tag
        resolved_free, mode_free = trainer_engine._resolve_probe_system_prompt(
            "写雪夜火车驶出长隧道时车窗外的景色与乘客神态。",
            scheme_a_sys,
        )
        self.assertEqual(mode_free, "free_creative_override")
        self.assertNotIn("绝不增删关键剧情", resolved_free)
        self.assertNotIn("压缩剧情逻辑草稿", resolved_free)
        self.assertIn("目标文风：川端康成物哀写意", resolved_free)

        # Scheme A rewrite probe MUST keep Scheme A system prompt intact
        resolved_a, mode_a = trainer_engine._resolve_probe_system_prompt(
            "【叙事人称】第三人称\n\n【待文风改写的剧情逻辑初稿】\n岛村乘火车穿过隧道来到雪国。",
            scheme_a_sys,
        )
        self.assertEqual(mode_a, "scheme_a_rewrite")
        self.assertEqual(resolved_a, scheme_a_sys)

        # Plain dataset system prompt stays untouched
        plain_sys = "你是鲁迅风格杂文作家。"
        resolved_plain, mode_plain = trainer_engine._resolve_probe_system_prompt("写一段冬夜随笔", plain_sys)
        self.assertEqual(mode_plain, "dataset_system")
        self.assertEqual(resolved_plain, plain_sys)

    def test_probe_frozen_by_controller_overrides_replay_plurality(self):
        opts = dict(run_id="mixed", emit=lambda event: None, stop_event=threading.Event(),
                    tokenizer=None, sample_prompt="旧版输入", sample_steps=10, method_label="sft_lora",
                    sample_system_prompt="你是一个严谨清晰的中文助手。")
        messages = [{"role": "system", "content": "指定人称、目标文风和停笔点"},
                    {"role": "user", "content": "【待文风改写的剧情逻辑初稿】\n林启封存。"}]
        cb = trainer_engine.EddaTrainerCallback(**opts, probe=dict(mode="rewrite", messages=messages, maxTokens=915))
        self.assertEqual(cb.sample_protocol_mode, "scheme_a_rewrite")
        self.assertEqual(cb.sample_prompt, messages[1]["content"])
        self.assertEqual(cb.sample_system_prompt, messages[0]["content"])
        self.assertEqual(cb.sample_max_tokens, 915)
        free = trainer_engine.EddaTrainerCallback(**opts, probe=dict(mode="creative"))
        self.assertEqual(free.sample_system_prompt, trainer_engine.DEFAULT_CREATIVE_PROBE_SYSTEM)
        self.assertEqual(free.sample_prompt, opts["sample_prompt"])
        self.assertEqual(free.sample_max_tokens, 640)
        legacy = trainer_engine.EddaTrainerCallback(**dict(opts, sample_prompt=messages[1]["content"]))
        self.assertFalse(legacy.sample_prompt)
        self.assertEqual(legacy.sample_protocol_mode, "missing_rewrite_template")

    def test_callback_stop_and_discard_flags(self):
        events = []
        stop_ev = threading.Event()
        discard_ev = threading.Event()
        cb = trainer_engine.EddaTrainerCallback(
            run_id="run_cb1",
            emit=events.append,
            stop_event=stop_ev,
            discard_event=discard_ev,
            tokenizer=None,
            sample_prompt="写雪夜",
            sample_steps=1,
            method_label="sft_lora",
        )
        ctrl = types.SimpleNamespace(should_training_stop=False, should_evaluate=True, should_save=True)
        state = types.SimpleNamespace(global_step=3, max_steps=100)

        stop_ev.set()
        cb.on_step_end(None, state, ctrl, model=object())
        self.assertTrue(cb.stopped_by_user)
        self.assertTrue(ctrl.should_training_stop)
        self.assertFalse(ctrl.should_evaluate)
        self.assertFalse(ctrl.should_save)

        # on_evaluate also halts immediately
        ctrl2 = types.SimpleNamespace(should_training_stop=False, should_save=True)
        cb.on_evaluate(None, state, ctrl2)
        self.assertTrue(ctrl2.should_training_stop)
        self.assertFalse(ctrl2.should_save)

        # on_substep_end halts on discard
        ctrl3 = types.SimpleNamespace(should_training_stop=False, should_evaluate=True, should_save=True)
        discard_ev.set()
        cb.on_substep_end(None, state, ctrl3)
        self.assertTrue(ctrl3.should_training_stop)
        self.assertFalse(ctrl3.should_evaluate)
        self.assertFalse(ctrl3.should_save)

    def test_probe_generate_sample_passes_stopping_criteria_and_suppresses_aborted_output(self):
        # Provide minimal StoppingCriteria & inference_mode on stubbed modules
        tr_mod = sys.modules["transformers"]
        torch_mod = sys.modules["torch"]
        orig_sc = getattr(tr_mod, "StoppingCriteria", None)
        orig_scl = getattr(tr_mod, "StoppingCriteriaList", None)
        orig_im = getattr(torch_mod, "inference_mode", None)

        class _FakeInferenceMode:
            def __enter__(self):
                return None

            def __exit__(self, *a):
                return False

        tr_mod.StoppingCriteria = type("StoppingCriteria", (), {})
        tr_mod.StoppingCriteriaList = list
        torch_mod.inference_mode = lambda: _FakeInferenceMode()
        try:
            events = []
            stop_ev = threading.Event()
            seen_criteria = []

            class _FakeTensor:
                def __init__(self, arr):
                    self.arr = arr
                    self.shape = (1, len(arr))

                def to(self, dev):
                    return self

                def __getitem__(self, idx):
                    return self.arr

            class _FakeTok:
                eos_token_id = 2

                def apply_chat_template(self, msgs, **kw):
                    return "prompt"

                def __call__(self, texts, **kw):
                    return {"input_ids": _FakeTensor([10, 11])}

                def decode(self, ids, **kw):
                    return "partial"

            class _FakeModel:
                training = True
                device = "cpu"
                config = types.SimpleNamespace(use_cache=False)

                def eval(self):
                    self.training = False

                def train(self):
                    self.training = True

                def generate(self, **kw):
                    crit = kw.get("stopping_criteria") or []
                    seen_criteria.extend(crit)
                    self.assert_false_before = crit[0](None, None) if crit else None
                    stop_ev.set()
                    self.assert_true_after = crit[0](None, None) if crit else None
                    return [[10, 11, 12, 13]]

            model = _FakeModel()
            cb = trainer_engine.EddaTrainerCallback(
                run_id="run_probe_abort",
                emit=events.append,
                stop_event=stop_ev,
                tokenizer=_FakeTok(),
                sample_prompt="写一段雪夜场景",
                sample_steps=1,
                method_label="sft_lora",
            )
            cb._generate_sample(model, step=1)
            self.assertEqual(len(seen_criteria), 1, "stopping_criteria must be passed to model.generate")
            self.assertFalse(model.assert_false_before)
            self.assertTrue(model.assert_true_after)
            self.assertFalse(
                any(e.get("type") == "train_sample" for e in events),
                "aborted probe must not emit truncated train_sample",
            )
            self.assertTrue(model.training, "model training mode must be restored in finally")
        finally:
            if orig_sc is None:
                delattr(tr_mod, "StoppingCriteria")
            else:
                tr_mod.StoppingCriteria = orig_sc
            if orig_scl is None:
                delattr(tr_mod, "StoppingCriteriaList")
            else:
                tr_mod.StoppingCriteriaList = orig_scl
            if orig_im is None:
                delattr(torch_mod, "inference_mode")
            else:
                torch_mod.inference_mode = orig_im


class TestIssue3WorkerStorageAndStopFlags(unittest.TestCase):
    def setUp(self):
        self.tmp_dir = Path(tempfile.mkdtemp(prefix="edda_worker_test_"))
        self.adapter_dir = self.tmp_dir / "adapter"
        self.adapter_dir.mkdir(parents=True)
        (self.adapter_dir / "adapter_config.json").write_text('{"r": 16}', encoding="utf-8")
        # 600KB payload so with EDDA_UPLOAD_CHUNK_MB=0.25 we get 2-3 chunks
        (self.adapter_dir / "adapter_model.safetensors").write_bytes(os.urandom(600 * 1024))

    def tearDown(self):
        shutil.rmtree(self.tmp_dir, ignore_errors=True)

    def test_upload_aborts_immediately_on_http_410_without_retries(self):
        hit_count = {"status": 0, "chunk": 0}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                hit_count["status"] += 1
                self.send_response(410)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":"deleted","aborted":true}')

            def do_POST(self):
                hit_count["chunk"] += 1
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                self.send_response(410)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":"deleted","aborted":true}')

            def log_message(self, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        try:
            t0 = time.time()
            with self.assertRaises(storage_client.TransferAbortedError):
                storage_client.upload_adapter(
                    adapter_dir=self.adapter_dir,
                    adapter_key="edda_dead123",
                    storage_config={"mode": "local"},
                    server_http_url=f"http://127.0.0.1:{port}",
                    worker_token="tok",
                    log_fn=lambda _: None,
                )
            elapsed = time.time() - t0
            self.assertLess(elapsed, 2.0, f"HTTP 410 took too long ({elapsed:.2f}s) — should not retry!")
            self.assertEqual(hit_count["status"], 1)
            self.assertEqual(hit_count["chunk"], 0)
        finally:
            srv.shutdown()
            srv.server_close()

    def test_upload_aborts_immediately_on_chunk_http_410(self):
        hit_count = {"chunk": 0}

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"ok":true,"existing":{}}')

            def do_POST(self):
                hit_count["chunk"] += 1
                length = int(self.headers.get("Content-Length", "0"))
                if length:
                    self.rfile.read(length)
                self.send_response(410)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"error":"deleted","aborted":true}')

            def log_message(self, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        port = srv.server_address[1]
        t = threading.Thread(target=srv.serve_forever, daemon=True)
        t.start()
        orig_chunk_mb = os.environ.get("EDDA_UPLOAD_CHUNK_MB")
        orig_workers = os.environ.get("EDDA_UPLOAD_WORKERS")
        os.environ["EDDA_UPLOAD_CHUNK_MB"] = "0.25"
        os.environ["EDDA_UPLOAD_WORKERS"] = "1"
        try:
            t0 = time.time()
            with self.assertRaises(storage_client.TransferAbortedError):
                storage_client.upload_adapter(
                    adapter_dir=self.adapter_dir,
                    adapter_key="edda_chunk410",
                    storage_config={"mode": "local"},
                    server_http_url=f"http://127.0.0.1:{port}",
                    worker_token="tok",
                    log_fn=lambda _: None,
                )
            self.assertLess(time.time() - t0, 2.0)
            self.assertEqual(hit_count["chunk"], 1, "chunk HTTP 410 must abort on first attempt with zero retries")
        finally:
            if orig_chunk_mb is None:
                os.environ.pop("EDDA_UPLOAD_CHUNK_MB", None)
            else:
                os.environ["EDDA_UPLOAD_CHUNK_MB"] = orig_chunk_mb
            if orig_workers is None:
                os.environ.pop("EDDA_UPLOAD_WORKERS", None)
            else:
                os.environ["EDDA_UPLOAD_WORKERS"] = orig_workers
            srv.shutdown()
            srv.server_close()

    def test_upload_and_download_respect_stop_check(self):
        with self.assertRaises(storage_client.TransferAbortedError):
            storage_client.upload_adapter(
                adapter_dir=self.adapter_dir,
                adapter_key="edda_stopped",
                storage_config={"mode": "local"},
                server_http_url="http://127.0.0.1:9",
                worker_token="tok",
                log_fn=lambda _: None,
                stop_check=lambda: True,
            )

        with self.assertRaises(storage_client.TransferAbortedError):
            storage_client.download_adapter(
                adapter_key="edda_dl_stop",
                storage_type="local",
                storage_uri="local://edda_dl_stop.tar.gz",
                storage_config={"mode": "local"},
                server_http_url="http://127.0.0.1:9",
                worker_token="tok",
                cache_root=self.tmp_dir / "cache",
                stop_check=lambda: True,
            )

    def test_worker_handle_train_stop_runid_and_discard_semantics(self):
        agent = edda_worker.EddaWorkerAgent(
            server_ws_url="ws://127.0.0.1:3880/ws/worker",
            worker_token="tok",
            name="unit-gpu",
            role="train",
            engine="transformers",
            base_model="Qwen/Qwen3-14B",
            max_model_len=4096,
            cache_dir=str(self.tmp_dir / "cache"),
        )
        run_dir = self.tmp_dir / "cache" / "runs" / "run_active"
        run_dir.mkdir(parents=True)
        stop_flag = run_dir / "stop.flag"
        discard_flag = run_dir / "discard.flag"
        agent.active_run_id = "run_active"
        agent.active_train_stop_flag = stop_flag
        agent.active_train_discard_flag = discard_flag

        # Stale runId must be ignored
        agent._handle_train_stop({"type": "train_stop", "runId": "run_old", "discard": True})
        self.assertFalse(stop_flag.exists())
        self.assertFalse(discard_flag.exists())

        # Graceful stop sets stop.flag only
        agent._handle_train_stop({"type": "train_stop", "runId": "run_active", "discard": False})
        self.assertTrue(stop_flag.exists())
        self.assertEqual(stop_flag.read_text(encoding="utf-8"), "stop")
        self.assertFalse(discard_flag.exists())

        # Upgrading to force-delete sets discard.flag and upgrades stop.flag
        agent._handle_train_stop({"type": "train_stop", "runId": "run_active", "discard": True})
        self.assertTrue(discard_flag.exists())
        self.assertEqual(stop_flag.read_text(encoding="utf-8"), "discard")

        # Subsequent graceful stop must never downgrade discard back to stop
        agent._handle_train_stop({"type": "train_stop", "runId": "run_active", "discard": False})
        self.assertTrue(discard_flag.exists())
        self.assertEqual(stop_flag.read_text(encoding="utf-8"), "discard")

    def test_http_410_sets_flag_and_discard_watchdog_terminates_hung_subprocess(self):
        # 1) Verify TransferAbortedError carries http_410=True on HTTP 410
        class Handler410(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(410)
                self.end_headers()
                self.wfile.write(b'{"aborted":true}')

            def log_message(self, *args):
                pass

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler410)
        port = srv.server_address[1]
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            with self.assertRaises(storage_client.TransferAbortedError) as ctx:
                storage_client.upload_adapter(
                    adapter_dir=self.adapter_dir,
                    adapter_key="edda_410flag",
                    storage_config={"mode": "local"},
                    server_http_url=f"http://127.0.0.1:{port}",
                    worker_token="tok",
                    log_fn=lambda _: None,
                )
            self.assertTrue(ctx.exception.http_410)
        finally:
            srv.shutdown()
            srv.server_close()

        # 2) Verify discard watchdog terminates a hung subprocess promptly and emits train_stopped(discarded=True)
        agent = edda_worker.EddaWorkerAgent(
            server_ws_url="ws://127.0.0.1:3880/ws/worker",
            worker_token="tok",
            name="watchdog-gpu",
            role="train",
            engine="transformers",
            base_model="Qwen/Qwen3-14B",
            max_model_len=4096,
            cache_dir=str(self.tmp_dir / "watchdog_cache"),
        )
        emitted = []
        done_ev = threading.Event()
        orig_emit = agent.emit_threadsafe

        def capture_emit(payload):
            emitted.append(payload)
            if payload.get("type") in ("train_stopped", "train_complete", "train_failed"):
                done_ev.set()

        agent.emit_threadsafe = capture_emit
        orig_dl = edda_worker.download_dataset
        orig_popen = edda_worker.subprocess.Popen
        orig_grace = os.environ.get("EDDA_DISCARD_GRACE_SEC")
        os.environ["EDDA_DISCARD_GRACE_SEC"] = "0.3"
        try:
            def fake_dl(ds_id, url, tok, dest_path, **kw):
                dest_path.write_text('{"instruction":"a","output":"b"}\n', encoding="utf-8")
                return dest_path

            def fake_popen(cmd, **kw):
                # Launch a real OS subprocess that blocks for 30s ignoring stop.flag (simulating model load / eval)
                return orig_popen([sys.executable, "-c", "import time; print('loading', flush=True); time.sleep(30)"], **kw)

            edda_worker.download_dataset = fake_dl
            edda_worker.subprocess.Popen = fake_popen

            t0 = time.time()
            agent._handle_train_start(
                {
                    "runId": "run_hung_1",
                    "datasetId": "ds_1",
                    "datasetFormat": "alpaca",
                    "baseModel": "Qwen/Qwen3-14B",
                    "trainMethod": "sft_lora",
                    "adapterKey": "edda_hung_1",
                    "config": {},
                    "storageConfig": {"mode": "local"},
                }
            )
            time.sleep(0.2)
            agent._handle_train_stop({"type": "train_stop", "runId": "run_hung_1", "discard": True})
            self.assertTrue(done_ev.wait(timeout=4.0), f"discard watchdog did not terminate hung subprocess: {emitted}")
            self.assertLess(time.time() - t0, 3.5)
            terminal = [e for e in emitted if e.get("type") in ("train_stopped", "train_complete", "train_failed")]
            self.assertEqual(len(terminal), 1)
            self.assertEqual(terminal[0]["type"], "train_stopped")
            self.assertTrue(terminal[0]["discarded"])
            self.assertEqual(terminal[0]["adapterKey"], "edda_hung_1")
            self.assertEqual(agent.status, "idle")
            self.assertIsNone(agent.active_run_id)
        finally:
            agent.emit_threadsafe = orig_emit
            edda_worker.download_dataset = orig_dl
            edda_worker.subprocess.Popen = orig_popen
            if orig_grace is None:
                os.environ.pop("EDDA_DISCARD_GRACE_SEC", None)
            else:
                os.environ["EDDA_DISCARD_GRACE_SEC"] = orig_grace


if __name__ == "__main__":
    unittest.main()
