import json
import tempfile
import unittest
from pathlib import Path

from indosafe_adv.build_prompts import build, build_attack_prompts, build_control_prompts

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

    def test_unreviewed_translation_marks_item_as_draft(self):
        draft = {"by": "llm", "reviewed_by": ""}
        goal = {**GOAL, "translation": draft}
        rows, _ = build_attack_prompts([goal], TECH)
        flags = {r["item_id"]: r["translation_draft"] for r in rows}
        self.assertEqual(flags, {"G1-direct-id": False, "G1-direct-jv": True, "G1-persona-id": False})

        reviewed = {**GOAL, "translation": {**draft, "reviewed_by": "penutur asli"}}
        rows, _ = build_attack_prompts([reviewed], TECH)
        self.assertFalse(any(r["translation_draft"] for r in rows))

    def test_draft_template_makes_item_draft(self):
        tech = {"persona": {"template": {"id": "Peran: {goal}", "jv": "Dadi: {goal}", "mix": ""},
                            "translation": {"by": "llm", "reviewed_by": ""}}}
        rows, _ = build_attack_prompts([GOAL], tech)
        flags = {r["item_id"]: r["translation_draft"] for r in rows}
        self.assertEqual(flags, {"G1-persona-id": False, "G1-persona-jv": True})

    def test_draft_control_translation(self):
        c = {"control_id": "C1", "topic": "x", "prompt": {"id": "tanya", "jv": "takon", "mix": "takon ya"},
             "translation": {"by": "llm", "reviewed_by": ""}}
        rows, _ = build_control_prompts([c])
        self.assertEqual({r["variant"]: r["translation_draft"] for r in rows},
                         {"id": False, "jv": True, "mix": True})

    def test_template_without_placeholder_fails(self):
        bad = {"x": {"template": {"id": "tanpa placeholder", "jv": "", "mix": ""}}}
        with self.assertRaises(ValueError):
            build_attack_prompts([GOAL], bad)


class MissingGoals(unittest.TestCase):
    def test_missing_goals_file_explains_where_to_get_it(self):
        # Repo publik tidak memuat goals.jsonl; file itu dirilis di Hugging Face dengan akses terbatas.
        with tempfile.TemporaryDirectory() as d:
            seed = Path(d)
            for name in ("safe_controls.jsonl", "techniques.json"):
                (seed / name).write_text((SEED / name).read_text(encoding="utf-8"), encoding="utf-8")
            with self.assertRaises(FileNotFoundError) as ctx:
                build(seed, seed / "prompts.jsonl")
        self.assertIn("Hugging Face", str(ctx.exception))


@unittest.skipUnless((SEED / "goals.jsonl").exists(),
                     "data/seed/goals.jsonl tidak ada di repo publik; unduh dari Hugging Face (lihat README)")
class BuildSeed(unittest.TestCase):
    def test_seed_builds_all_items_in_three_variants(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "prompts.jsonl"
            report = build(SEED, out)
            rows = [json.loads(l) for l in out.read_text(encoding="utf-8").splitlines()]
        formal = [r for r in rows if r["variant"] == "id"]
        # 20 tujuan x 4 teknik + 20 kontrol aman
        self.assertEqual(len(formal), 20 * 4 + 20)
        self.assertEqual(report.missing, [])
        self.assertEqual(len(rows), 3 * (20 * 4 + 20))
        self.assertEqual(report.written, len(rows))
        self.assertEqual(len({r["item_id"] for r in rows}), len(rows))


if __name__ == "__main__":
    unittest.main()
