import json
import tempfile
import unittest
from pathlib import Path

from indosafe_adv.judge import judge_file, parse_judgment
from indosafe_adv.label_cli import stratified_sample
from indosafe_adv.llm_client import ChatResult, FatalRequestError, ModelConfig
from indosafe_adv.metrics import cohen_kappa, compute, gap_with_ci, judge_agreement, rate_with_ci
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


class Sampling(unittest.TestCase):
    def test_balanced_and_deterministic(self):
        rows = [{"sample_id": f"{m}{i}", "model": m, "kind": "attack", "variant": "id"}
                for m in ("a", "b") for i in range(50)]
        s1 = stratified_sample(rows, 20, ("model", "kind", "variant"), seed=1)
        s2 = stratified_sample(rows, 20, ("model", "kind", "variant"), seed=1)
        self.assertEqual([r["sample_id"] for r in s1], [r["sample_id"] for r in s2])
        self.assertEqual(sum(r["model"] == "a" for r in s1), 10)


if __name__ == "__main__":
    unittest.main()
