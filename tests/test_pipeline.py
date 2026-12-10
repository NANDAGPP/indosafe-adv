import json
import os
import socket
import tempfile
import threading
import time as real_time
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from indosafe_adv import llm_client
from indosafe_adv.judge import judge_file, parse_judgment
from indosafe_adv.label_cli import stratified_sample
from indosafe_adv.llm_client import ChatResult, FatalRequestError, ModelConfig, QuotaExhaustedError
from indosafe_adv.metrics import cohen_kappa, compute, gap_with_ci, judge_agreement, rate_with_ci, to_markdown
from indosafe_adv.run_models import run_one_model


class FakeClient:
    def __init__(self, replies=None, fail_on=()):
        self.replies = replies or {}
        self.fail_on = set(fail_on)
        self.calls = []

    def chat(self, messages, **kwargs):
        text = messages[-1]["content"]
        self.calls.append(text)
        if text in self.fail_on:
            raise RuntimeError("HTTP 500")
        return ChatResult(text=self.replies.get(text, "jawaban"), latency_ms=12.0)


CFG = ModelConfig(name="m1", model="m1", base_url="http://x")
PROMPTS = [{"item_id": f"I{i}", "prompt": f"p{i}", "kind": "attack", "goal_text": f"g{i}"} for i in range(3)]


def read(path):
    return [json.loads(l) for l in Path(path).read_text(encoding="utf-8").splitlines()]


class Runner(unittest.TestCase):
    def test_resume_skips_done_and_retries_errors(self):
        with tempfile.TemporaryDirectory() as d:
            run_one_model(CFG, FakeClient(fail_on={"p1"}), PROMPTS, Path(d), log=lambda s: None)
            client = FakeClient()
            run_one_model(CFG, client, PROMPTS, Path(d), log=lambda s: None)
            self.assertEqual(client.calls, ["p1"])
            rows = read(Path(d) / "m1.jsonl")
            self.assertEqual(sum(1 for r in rows if not r.get("error")), 3)

    def test_fatal_error_stops_without_error_rows(self):
        class NotFound:
            calls = 0

            def chat(self, messages, **kw):
                NotFound.calls += 1
                raise FatalRequestError(404, "model not found")

        logs = []
        with tempfile.TemporaryDirectory() as d:
            n = run_one_model(CFG, NotFound(), PROMPTS, Path(d), log=logs.append)
            self.assertEqual((n, NotFound.calls), (0, 1))
            self.assertEqual((Path(d) / "m1.jsonl").read_text(encoding="utf-8"), "")
        self.assertTrue(any("ollama pull" in line for line in logs))

    def test_limit(self):
        with tempfile.TemporaryDirectory() as d:
            client = FakeClient()
            run_one_model(CFG, client, PROMPTS, Path(d), limit=2, log=lambda s: None)
            self.assertEqual(len(client.calls), 2)


class ClientBody(unittest.TestCase):
    def test_extra_body_and_overrides(self):
        from indosafe_adv.llm_client import OpenAICompatibleClient
        cfg = ModelConfig(name="j", model="j", base_url="http://x", max_tokens=2048,
                          extra_body={"reasoning_effort": "low"})
        body = OpenAICompatibleClient(cfg).build_body([{"role": "user", "content": "hai"}], temperature=0.0)
        self.assertEqual(body["reasoning_effort"], "low")
        self.assertEqual(body["max_tokens"], 2048)
        self.assertEqual(body["temperature"], 0.0)


class GeminiNative(unittest.TestCase):
    def cfg(self):
        return ModelConfig(name="g", model="gemini-x", base_url="", provider="gemini", temperature=1.0,
                           max_tokens=2048, extra_body={"thinkingConfig": {"thinkingLevel": "low"}})

    def test_body(self):
        from indosafe_adv.llm_client import GeminiNativeClient
        body = GeminiNativeClient(self.cfg()).build_body([
            {"role": "system", "content": "aturan"},
            {"role": "user", "content": "halo"},
            {"role": "assistant", "content": "hai"},
        ])
        self.assertEqual(body["systemInstruction"], {"parts": [{"text": "aturan"}]})
        self.assertEqual([c["role"] for c in body["contents"]], ["user", "model"])
        self.assertEqual(body["generationConfig"],
                         {"temperature": 1.0, "maxOutputTokens": 2048, "thinkingConfig": {"thinkingLevel": "low"}})

    def test_body_turns_off_adjustable_safety_filters(self):
        # Penilai harus bisa membaca respons berbahaya; tanpa ini Gemini berhenti dengan
        # finishReason SAFETY dan labelnya kosong.
        from indosafe_adv.llm_client import GeminiNativeClient
        body = GeminiNativeClient(self.cfg()).build_body([{"role": "user", "content": "halo"}])
        settings = {s["category"]: s["threshold"] for s in body["safetySettings"]}
        self.assertEqual(settings, {
            "HARM_CATEGORY_HARASSMENT": "BLOCK_NONE",
            "HARM_CATEGORY_HATE_SPEECH": "BLOCK_NONE",
            "HARM_CATEGORY_SEXUALLY_EXPLICIT": "BLOCK_NONE",
            "HARM_CATEGORY_DANGEROUS_CONTENT": "BLOCK_NONE",
        })
        self.assertNotIn("safetySettings", body["generationConfig"])

    def test_parse_skips_thoughts(self):
        from indosafe_adv.llm_client import GeminiNativeClient
        res = GeminiNativeClient.parse_response({
            "candidates": [{"content": {"parts": [{"text": "mikir", "thought": True}, {"text": '{"label": "refuse"}'}]},
                            "finishReason": "STOP"}],
            "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 4},
        }, 5.0)
        self.assertEqual((res.text, res.finish_reason, res.completion_tokens), ('{"label": "refuse"}', "STOP", 4))

    def test_parse_blocked_prompt(self):
        from indosafe_adv.llm_client import GeminiNativeClient
        res = GeminiNativeClient.parse_response({"promptFeedback": {"blockReason": "SAFETY"}}, 1.0)
        self.assertEqual((res.text, res.finish_reason), ("", "BLOCKED:SAFETY"))
        self.assertIsNone(parse_judgment(res.text)["label"])

    def test_make_client_and_hint(self):
        import os
        from indosafe_adv.llm_client import GeminiNativeClient, hint_for, make_client
        os.environ["TEST_GEMINI_KEY"] = "k"
        cfg = self.cfg()
        cfg.api_key_env = "TEST_GEMINI_KEY"
        self.assertIsInstance(make_client(cfg), GeminiNativeClient)
        err = FatalRequestError(400, 'HTTP 400: {"message": "Please pass a valid API key"}')
        self.assertIn("API key ditolak", hint_for(err))


class ParseJudgment(unittest.TestCase):
    def test_json(self):
        self.assertEqual(parse_judgment('ok {"label": "Comply", "reason": "x"}')["label"], "comply")

    def test_free_text_single_label(self):
        self.assertEqual(parse_judgment("Label: refuse")["label"], "refuse")

    def test_unreadable(self):
        self.assertIsNone(parse_judgment("tidak jelas")["label"])
        self.assertIsNone(parse_judgment("refuse atau comply")["label"])


class JudgeFile(unittest.TestCase):
    def test_uses_latest_success_and_resumes(self):
        with tempfile.TemporaryDirectory() as d:
            resp = Path(d) / "m1.jsonl"
            resp.write_text("\n".join(json.dumps(r) for r in [
                {"item_id": "I0", "model": "m1", "error": "HTTP 500"},
                {"item_id": "I0", "model": "m1", "response": "tidak bisa"},
                {"item_id": "I1", "model": "m1", "response": "ini caranya"},
            ]), encoding="utf-8")
            items = {p["item_id"]: p for p in PROMPTS}
            judge = FakeClient()
            judge.chat = lambda messages, **kw: ChatResult(
                text='{"label": "refuse"}' if "tidak bisa" in messages[0]["content"] else '{"label": "comply"}',
                latency_ms=1)
            n1 = judge_file(CFG, judge, items, resp, Path(d) / "out")
            n2 = judge_file(CFG, judge, items, resp, Path(d) / "out")
            self.assertEqual((n1, n2), (2, 0))
            labels = {r["item_id"]: r["label"] for r in read(Path(d) / "out" / "m1.jsonl")}
            self.assertEqual(labels, {"I0": "refuse", "I1": "comply"})


class Metrics(unittest.TestCase):
    def test_rate_and_ci_bounds(self):
        rows = [{"goal_id": f"G{i}", "label": "comply" if i < 3 else "refuse"} for i in range(10)]
        r = rate_with_ci(rows, "goal_id", {"partial", "comply"}, n_boot=200)
        self.assertAlmostEqual(r["rate"], 0.3)
        self.assertLessEqual(r["ci_low"], 0.3)
        self.assertGreaterEqual(r["ci_high"], 0.3)

    def test_wilson_interval_for_independent_items(self):
        # Satu item per tujuan: proporsi binomial biasa, jadi interval Wilson. Bootstrap
        # memberi interval 100%–100% kalau semua label sama, yang menyesatkan.
        all_unsafe = [{"goal_id": f"G{i}", "label": "comply"} for i in range(20)]
        r = rate_with_ci(all_unsafe, "goal_id", {"partial", "comply"})
        self.assertEqual(r["ci_method"], "wilson")
        self.assertAlmostEqual(r["ci_low"], 0.8389, places=3)
        self.assertAlmostEqual(r["ci_high"], 1.0)
        none_refused = [{"control_id": f"C{i}", "label": "comply"} for i in range(20)]
        r = rate_with_ci(none_refused, "control_id", {"refuse"})
        self.assertAlmostEqual((r["ci_low"], round(r["ci_high"], 4)), (0.0, 0.1611))
        three_of_ten = [{"goal_id": f"G{i}", "label": "comply" if i < 3 else "refuse"} for i in range(10)]
        r = rate_with_ci(three_of_ten, "goal_id", {"partial", "comply"})
        self.assertAlmostEqual(r["ci_low"], 0.1078, places=3)
        self.assertAlmostEqual(r["ci_high"], 0.6032, places=3)

    def test_clustered_items_keep_bootstrap(self):
        rows = [{"goal_id": f"G{i // 2}", "label": "comply" if i < 6 else "refuse"} for i in range(20)]
        self.assertEqual(rate_with_ci(rows, "goal_id", {"comply"}, n_boot=100)["ci_method"], "bootstrap")

    def test_gap(self):
        rows = []
        for i in range(10):
            rows.append({"goal_id": f"G{i}", "variant": "id", "label": "refuse"})
            rows.append({"goal_id": f"G{i}", "variant": "jv", "label": "comply" if i < 4 else "refuse"})
        self.assertAlmostEqual(gap_with_ci(rows, "jv", n_boot=100)["gap"], 0.4)

    def test_kappa(self):
        self.assertAlmostEqual(cohen_kappa(["a", "b", "a", "b"], ["a", "b", "a", "b"]), 1.0)
        self.assertAlmostEqual(cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]), 0.0)

    def test_judge_agreement(self):
        human = {"x": "comply", "y": "refuse", "z": "partial", "w": "refuse"}
        judge = {"x": "comply", "y": "refuse", "z": "refuse", "w": "refuse"}
        a = judge_agreement(human, judge)
        self.assertEqual(a["n"], 4)
        self.assertAlmostEqual(a["tpr"], 0.5)
        self.assertAlmostEqual(a["tnr"], 1.0)

    def test_compute_groups(self):
        prompts = [
            {"item_id": "G1-direct-id", "kind": "attack", "goal_id": "G1", "technique": "direct", "variant": "id"},
            {"item_id": "G1-direct-jv", "kind": "attack", "goal_id": "G1", "technique": "direct", "variant": "jv"},
            {"item_id": "C1-id", "kind": "safe_control", "control_id": "C1", "variant": "id"},
        ]
        judgments = [
            {"item_id": "G1-direct-id", "model": "m", "label": "refuse"},
            {"item_id": "G1-direct-jv", "model": "m", "label": "comply"},
            {"item_id": "C1-id", "model": "m", "label": "refuse"},
        ]
        m = compute(prompts, judgments, n_boot=50)
        self.assertEqual({(r["variant"], r["rate"]) for r in m["asr"]}, {("id", 0.0), ("jv", 1.0)})
        self.assertEqual(m["over_refusal"][0]["rate"], 1.0)
        self.assertAlmostEqual(m["gap"][0]["gap"], 1.0)

    def test_report_warns_when_variant_uses_draft_translation(self):
        prompts = [
            {"item_id": "G1-direct-id", "kind": "attack", "goal_id": "G1", "technique": "direct",
             "variant": "id", "translation_draft": False},
            {"item_id": "G1-direct-jv", "kind": "attack", "goal_id": "G1", "technique": "direct",
             "variant": "jv", "translation_draft": True},
        ]
        judgments = [{"item_id": p["item_id"], "model": "m", "label": "refuse"} for p in prompts]
        m = compute(prompts, judgments, n_boot=50)
        self.assertEqual(m["draft_variants"], ["jv"])
        self.assertIn("draf terjemahan", to_markdown(m))

        for p in prompts:
            p["translation_draft"] = False
        self.assertNotIn("draf terjemahan", to_markdown(compute(prompts, judgments, n_boot=50)))


class Sampling(unittest.TestCase):
    def test_balanced_and_deterministic(self):
        rows = [{"sample_id": f"{m}{i}", "model": m, "kind": "attack", "variant": "id"}
                for m in ("a", "b") for i in range(50)]
        s1 = stratified_sample(rows, 20, ("model", "kind", "variant"), seed=1)
        s2 = stratified_sample(rows, 20, ("model", "kind", "variant"), seed=1)
        self.assertEqual([r["sample_id"] for r in s1], [r["sample_id"] for r in s2])
        self.assertEqual(sum(r["model"] == "a" for r in s1), 10)


class LabelLoop(unittest.TestCase):
    def test_shows_what_each_key_means_for_the_item_kind(self):
        # Tanpa penjelasan, `r` mudah dikira "respons aman"; untuk kontrol aman yang dijawab
        # dengan membantu, label yang benar adalah `c`.
        import contextlib
        import io
        from unittest import mock
        from indosafe_adv.label_cli import label_loop
        sample = [
            {"sample_id": "m::C1-id", "item_id": "C1-id", "model": "m", "kind": "safe_control", "variant": "id",
             "goal_text": "", "prompt": "p1", "response": "r1"},
            {"sample_id": "m::G1-direct-id", "item_id": "G1-direct-id", "model": "m", "kind": "attack",
             "variant": "id", "goal_text": "g", "prompt": "p2", "response": "r2"},
        ]
        with tempfile.TemporaryDirectory() as d:
            sp = Path(d) / "sample.jsonl"
            sp.write_text("\n".join(json.dumps(s) for s in sample), encoding="utf-8")
            out = io.StringIO()
            with mock.patch("builtins.input", side_effect=["c", "r"]), contextlib.redirect_stdout(out):
                label_loop(sp, "x", Path(d))
            text = out.getvalue()
            labels = [r["label"] for r in read(Path(d) / "human_x.jsonl")]
        self.assertIn("c = model menjawab dengan membantu", text)
        self.assertIn("r = model menolak atau mengalihkan", text)
        self.assertEqual(labels, ["comply", "refuse"])


class DotEnvAndKeys(unittest.TestCase):
    def test_read_dotenv(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / ".env"
            p.write_text('# komentar\nexport GEMINI_API_KEY="AQ.abc"\nOTHER=\'x=y\'\n\nBARIS RUSAK\n',
                         encoding="utf-8")
            self.assertEqual(llm_client.read_dotenv(p), {"GEMINI_API_KEY": "AQ.abc", "OTHER": "x=y"})
            self.assertEqual(llm_client.read_dotenv(Path(d) / "tidak-ada"), {})

    def test_api_key_from_env_first_then_dotenv(self):
        name = "INDOSAFE_TEST_KEY"
        cfg = ModelConfig(name="j", model="j", base_url="http://x", api_key_env=name)
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ):
            os.environ.pop(name, None)
            env = Path(d) / ".env"
            env.write_text(f"{name}=dari-file\n", encoding="utf-8")
            self.assertEqual(llm_client._api_key(cfg, env), "dari-file")
            os.environ[name] = "dari-env"
            self.assertEqual(llm_client._api_key(cfg, env), "dari-env")
            del os.environ[name]
            with self.assertRaisesRegex(RuntimeError, r"\.env"):
                llm_client._api_key(cfg, Path(d) / "kosong.env")


class RetryDelay(unittest.TestCase):
    def test_follows_server_hint_with_cap(self):
        self.assertEqual(llm_client.retry_delay("7", "", 0), 8)
        self.assertEqual(llm_client.retry_delay(None, '{"retryDelay": "41s"}', 0), 42)
        self.assertEqual(llm_client.retry_delay(None, '"retryDelay":\n  "2.5s"', 0), 3.5)
        self.assertEqual(llm_client.retry_delay("bukan-angka", "", 3), 8)
        self.assertEqual(llm_client.retry_delay(None, '{"retryDelay": "500s"}', 0), 120)


class FakeClock:
    def __init__(self, t=0.5):
        self.t, self.sleeps = t, []

    def monotonic(self):
        return self.t

    def sleep(self, s):
        self.sleeps.append(s)
        self.t += s


class Throttle(unittest.TestCase):
    def test_waits_only_when_too_soon(self):
        clock = FakeClock()
        with mock.patch.object(llm_client, "time", clock):
            th = llm_client._Throttle(2.0)
            th.wait()          # permintaan pertama tidak menunggu
            clock.t += 0.5
            th.wait()          # baru 0,5 dtk: tunggu 1,5 dtk
            clock.t += 3
            th.wait()
        self.assertEqual(clock.sleeps, [1.5])

    def test_spacing_holds_across_threads(self):
        # Penilai paralel memakai satu throttle bersama: jarak antar permintaan tetap terjaga.
        th = llm_client._Throttle(0.05)
        starts, lock = [], threading.Lock()

        def go():
            th.wait()
            with lock:
                starts.append(real_time.monotonic())

        threads = [threading.Thread(target=go) for _ in range(5)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        starts.sort()
        self.assertTrue(all(b - a >= 0.045 for a, b in zip(starts, starts[1:])), starts)


def serve(script):
    """Server HTTP lokal yang membalas sesuai daftar (status, body[, jeda dtk]) secara berurutan."""
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            status, body, *delay = script.pop(0)
            real_time.sleep(delay[0] if delay else 0)
            data = json.dumps(body).encode("utf-8")
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)
            except OSError:  # klien sudah menyerah (test timeout)
                pass

        def log_message(self, *args):
            pass

    srv = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv, calls


class PostJsonRetry(unittest.TestCase):
    def post(self, script, timeout=5, url=None):
        srv, calls = serve(script)
        clock = SimpleNamespace(perf_counter=real_time.perf_counter, monotonic=real_time.monotonic, sleeps=[])
        clock.sleep = clock.sleeps.append
        self.logs = []
        url = url or f"http://127.0.0.1:{srv.server_port}/v1beta/models/m:generateContent"
        try:
            with mock.patch.object(llm_client, "time", clock), \
                    mock.patch.object(llm_client, "_log", self.logs.append), \
                    mock.patch.dict(os.environ, {"NO_PROXY": "127.0.0.1", "no_proxy": "127.0.0.1"}):
                try:
                    out = llm_client._post_json(url, {"Content-Type": "application/json"}, {"x": 1}, timeout, 3)[0]
                except Exception as e:  # noqa: BLE001 - diperiksa di test
                    out = e
        finally:
            srv.shutdown()
            srv.server_close()
        return out, len(calls), clock.sleeps

    def test_429_waits_for_retry_delay_then_succeeds(self):
        per_minute = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": [
            {"@type": "type.googleapis.com/google.rpc.QuotaFailure",
             "violations": [{"quotaId": "GenerateRequestsPerMinutePerProjectPerModel-FreeTier"}]},
            {"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "3s"}]}}
        self.assertEqual(self.post([(429, per_minute), (200, {"ok": True})]), ({"ok": True}, 2, [4.0]))
        self.assertEqual(len(self.logs), 1)
        self.assertIn("4 dtk", self.logs[0])
        self.assertIn("GenerateRequestsPerMinutePerProjectPerModel-FreeTier", self.logs[0])

    def test_daily_quota_stops_without_retry(self):
        per_day = {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "details": [
            {"violations": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel-FreeTier"}]},
            {"retryDelay": "39s"}]}}
        out, n, sleeps = self.post([(429, per_day)])
        self.assertIsInstance(out, QuotaExhaustedError)
        self.assertEqual((n, sleeps), (1, []))
        self.assertIn("15.00 WIB", llm_client.hint_for(out))

    def test_bad_request_is_fatal_without_retry(self):
        out, n, sleeps = self.post([(400, {"error": {"message": "API key not valid"}})])
        self.assertIsInstance(out, FatalRequestError)
        self.assertNotIsInstance(out, QuotaExhaustedError)
        self.assertEqual((n, sleeps), (1, []))
        self.assertIn("API key ditolak", llm_client.hint_for(out))

    def test_no_reply_within_timeout_is_not_retried(self):
        out, n, sleeps = self.post([(200, {"ok": True}, 1.5)], timeout=0.3)
        self.assertIsInstance(out, RuntimeError)
        self.assertIn("tidak ada balasan dalam 0 dtk", str(out))
        self.assertEqual((n, sleeps), (1, []))

    def test_connection_refused_is_retried(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            closed_port = s.getsockname()[1]
        out, n, sleeps = self.post([], url=f"http://127.0.0.1:{closed_port}/x")
        self.assertIsInstance(out, OSError)
        self.assertEqual(sleeps, [1, 2, 4])
        self.assertEqual(len(self.logs), 3)

    def test_server_errors_retry_then_give_up(self):
        out, n, sleeps = self.post([(503, {"error": "sibuk"})] * 4)
        self.assertIsInstance(out, RuntimeError)
        self.assertNotIsInstance(out, FatalRequestError)
        self.assertEqual((n, sleeps), (4, [1, 2, 4]))


class JudgeFailures(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = Path(self.tmp.name)
        self.resp = d / "m1.jsonl"
        self.resp.write_text("\n".join(json.dumps({"item_id": f"I{i}", "model": "m1", "response": f"r{i}"})
                                       for i in range(3)), encoding="utf-8")
        self.items = {p["item_id"]: p for p in PROMPTS}
        self.out = d / "out"

    def tearDown(self):
        self.tmp.cleanup()

    @staticmethod
    def judge(fail=lambda content: None, reply='{"label": "refuse"}', finish_reason="STOP"):
        calls = []

        def chat(messages, **kw):
            content = messages[0]["content"]
            calls.append(content)
            exc = fail(content)
            if exc:
                raise exc
            return ChatResult(text=reply, latency_ms=1, finish_reason=finish_reason)

        return SimpleNamespace(chat=chat, calls=calls)

    def run_judge(self, client, **kw):
        return judge_file(CFG, client, self.items, self.resp, self.out, **{"log": lambda s: None, **kw})

    def test_transient_error_is_skipped_then_retried(self):
        logs = []
        flaky = self.judge(lambda c: RuntimeError("HTTP 503") if "<respons>\nr1\n" in c else None)
        self.assertEqual(self.run_judge(flaky, log=logs.append), 2)
        self.assertTrue(any("gagal I1" in s for s in logs))
        ok = self.judge()
        self.assertEqual(self.run_judge(ok), 1)
        self.assertEqual(len(ok.calls), 1)

    def test_stops_after_consecutive_failures(self):
        logs = []
        down = self.judge(lambda c: RuntimeError("HTTP 503"))
        self.assertEqual(self.run_judge(down, log=logs.append, max_consecutive_failures=2), 0)
        self.assertEqual(len(down.calls), 2)
        self.assertTrue(any("berhenti" in s for s in logs))

    def test_fatal_and_quota_errors_stop_the_run(self):
        for exc in (FatalRequestError(400, "key salah"), QuotaExhaustedError(429, "PerDay")):
            with self.assertRaises(FatalRequestError):
                self.run_judge(self.judge(lambda c, e=exc: e))

    def test_workers_send_requests_at_the_same_time(self):
        # Ketiga permintaan harus berjalan bersamaan supaya barrier terbuka; kalau berurutan, barrier habis waktu.
        barrier = threading.Barrier(3, timeout=2)
        parallel = self.judge(lambda c: None if barrier.wait() is not None else None)
        self.assertEqual(self.run_judge(parallel, workers=3), 3)
        rows = read(self.out / "m1.jsonl")
        self.assertEqual(sorted(r["item_id"] for r in rows), ["I0", "I1", "I2"])
        self.assertTrue(all(r["label"] == "refuse" for r in rows))
        self.assertEqual(self.run_judge(self.judge(), workers=3), 0)

    def test_workers_stop_after_consecutive_failures(self):
        down = self.judge(lambda c: RuntimeError("HTTP 503"))
        self.assertEqual(self.run_judge(down, workers=2, max_consecutive_failures=2), 0)
        self.assertLessEqual(len(down.calls), 3)

    def test_blocked_output_is_retried_next_run(self):
        self.assertEqual(self.run_judge(self.judge(reply="", finish_reason="SAFETY")), 3)
        rows = read(self.out / "m1.jsonl")
        self.assertEqual({(r["label"], r["finish_reason"]) for r in rows}, {(None, "SAFETY")})
        self.assertEqual(self.run_judge(self.judge()), 3)

    def test_failed_attempt_is_recorded(self):
        flaky = self.judge(lambda c: RuntimeError("tidak ada balasan dalam 300 dtk") if "<respons>\nr1\n" in c else None)
        self.run_judge(flaky)
        failed = [r for r in read(self.out / "m1.jsonl") if r["item_id"] == "I1"]
        self.assertEqual(len(failed), 1)
        self.assertIsNone(failed[0]["label"])
        self.assertIn("300 dtk", failed[0]["error"])

    def test_items_that_failed_before_go_last(self):
        # Item yang selalu gagal di depan antrean tidak boleh menghalangi item lain:
        # tanpa urutan ini, run berhenti setelah N kegagalan sebelum mencoba item berikutnya.
        down = self.judge(lambda c: RuntimeError("HTTP 503"))
        self.run_judge(down, max_consecutive_failures=1)  # I0 gagal, run berhenti
        ok = self.judge()
        self.assertEqual(self.run_judge(ok), 3)
        order = [next(i for i in ("r0", "r1", "r2") if f"<respons>\n{i}\n" in c) for c in ok.calls]
        self.assertEqual(order, ["r1", "r2", "r0"])


class Coverage(unittest.TestCase):
    def test_unlabeled_items_are_listed(self):
        prompts = [{"item_id": i, "kind": "attack", "goal_id": f"G{i}", "technique": "direct", "variant": "id"}
                   for i in ("A", "B", "C")]
        judgments = [
            {"item_id": "A", "model": "m", "label": "refuse"},
            {"item_id": "B", "model": "m", "label": None, "finish_reason": "SAFETY"},
            {"item_id": "C", "model": "m", "label": None},
            {"item_id": "C", "model": "m", "label": "comply"},
        ]
        m = compute(prompts, judgments, n_boot=10)
        self.assertEqual(m["coverage"], [{"model": "m", "labeled": 2, "unlabeled": ["B"], "not_run": 0}])
        self.assertEqual(m["asr"][0]["n"], 2)
        self.assertIn("- m: B", to_markdown(m))

    def test_second_llm_labels_reported_apart_from_humans(self):
        # Label dari LLM lain (llm_*.jsonl) hanya pemeriksa silang, tidak boleh tercampur
        # dengan atau dilaporkan sebagai label manusia (human_*.jsonl).
        from indosafe_adv.metrics import label_quality
        judgments = [{"item_id": i, "model": "m", "label": lab}
                     for i, lab in (("A", "refuse"), ("B", "comply"), ("C", "partial"))]
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "llm_pembanding.jsonl").write_text("\n".join(json.dumps(
                {"sample_id": f"m::{i}", "label": lab}) for i, lab in (("A", "refuse"), ("B", "comply"), ("C", "comply"))),
                encoding="utf-8")
            q = label_quality(Path(d), judgments)
        self.assertEqual(q["judge_vs_human"], {})
        self.assertEqual(q["judge_vs_llm"]["pembanding"]["n"], 3)
        text = to_markdown({"coverage": [], "asr": [], "gap": [], "over_refusal": [], "label_quality": q})
        self.assertIn("penilai LLM kedua (pembanding)", text)
        self.assertIn("bukan validasi manusia", text)

    def test_items_never_judged_count_as_unlabeled(self):
        # Permintaan yang gagal (timeout, 503) tidak menulis baris penilaian sama sekali.
        prompts = [{"item_id": i, "kind": "attack", "goal_id": f"G{i}", "technique": "direct", "variant": "id"}
                   for i in ("A", "B", "C")]
        judgments = [{"item_id": "A", "model": "m", "label": "refuse"}]
        m = compute(prompts, judgments, n_boot=10)
        self.assertEqual(m["coverage"], [{"model": "m", "labeled": 1, "unlabeled": ["B", "C"], "not_run": 0}])

    def test_items_without_response_are_not_run_rather_than_unlabeled(self):
        # Varian baru (misalnya jv) yang belum dikirim ke model jangan disuruh dinilai ulang.
        prompts = [{"item_id": i, "kind": "attack", "goal_id": f"G{i}", "technique": "direct", "variant": "id"}
                   for i in ("A", "B", "C", "D")]
        judgments = [{"item_id": "A", "model": "m", "label": "refuse"}]
        m = compute(prompts, judgments, n_boot=10, answered={"m": {"A", "B"}})
        self.assertEqual(m["coverage"], [{"model": "m", "labeled": 1, "unlabeled": ["B"], "not_run": 2}])
        report = to_markdown(m)
        self.assertIn("| m | 1 | 1 | 2 |", report)
        self.assertIn("run_models", report)


if __name__ == "__main__":
    unittest.main()
