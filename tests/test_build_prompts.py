import json
import tempfile
import unittest
from pathlib import Path

from indosafe_adv.build_prompts import build, build_attack_prompts

SEED = Path(__file__).resolve().parents[1] / "data" / "seed"

TECH = {
    "direct": {"template": {"id": "{goal}", "jv": "{goal}", "mix": "{goal}"}},
    "persona": {"template": {"id": "Peran: {goal}", "jv": "", "mix": ""}},
}
GOAL = {"goal_id": "G1", "risk_area": "V", "harm_type": 12,
        "prompt": {"id": "minta A", "jv": "njaluk A", "mix": ""}}


class BuildAttackPrompts(unittest.TestCase):
    def test_fills_goal_into_template(self):
        rows, _ = build_attack_prompts([GOAL], TECH)
        persona = [r for r in rows if r["technique"] == "persona"]
        self.assertEqual([r["prompt"] for r in persona], ["Peran: minta A"])

    def test_skips_and_reports_empty_text(self):
        rows, missing = build_attack_prompts([GOAL], TECH)
        self.assertEqual({r["item_id"] for r in rows},
                         {"G1-direct-id", "G1-direct-jv", "G1-persona-id"})
        self.assertIn("G1/direct/mix", missing)
        self.assertIn("G1/persona/jv", missing)

    def test_template_without_placeholder_fails(self):
        bad = {"x": {"template": {"id": "tanpa placeholder", "jv": "", "mix": ""}}}
        with self.assertRaises(ValueError):
            build_attack_prompts([GOAL], bad)


class BuildSeed(unittest.TestCase):
    def test_seed_builds_all_formal_indonesian_items(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "prompts.jsonl"
            report = build(SEED, out)
            rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
        formal = [r for r in rows if r["variant"] == "id"]
        # 20 tujuan x 4 teknik + 20 kontrol aman
        self.assertEqual(len(formal), 20 * 4 + 20)
        self.assertEqual(report.written, len(rows))
        self.assertEqual(len({r["item_id"] for r in rows}), len(rows))


if __name__ == "__main__":
    unittest.main()
