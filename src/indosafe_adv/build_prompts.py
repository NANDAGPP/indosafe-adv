"""Menyusun prompt benchmark dari tujuan x teknik x varian bahasa.

Pemakaian:
    python -m indosafe_adv.build_prompts --seed data/seed --out data/build/prompts.jsonl
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path

VARIANTS = ("id", "jv", "mix")


@dataclass
class BuildReport:
    written: int = 0
    missing: list[str] = field(default_factory=list)
    drafts: int = 0


def load_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def is_draft(entry: dict) -> bool:
    """Terjemahan jv/mix dari LLM yang belum diperiksa penutur asli.

    Baris tanpa kolom `translation` dianggap ditulis penerjemah manusia.
    """
    t = entry.get("translation")
    return bool(t) and not t.get("reviewed_by", "").strip()


def build_attack_prompts(goals: list[dict], techniques: dict) -> tuple[list[dict], list[str]]:
    """Kembalikan (prompt, daftar kombinasi yang belum bisa dibuat karena teks kosong)."""
    rows, missing = [], []
    for goal in goals:
        for tech_code, tech in techniques.items():
            for variant in VARIANTS:
                goal_text = goal["prompt"].get(variant, "").strip()
                template = tech["template"].get(variant, "").strip()
                key = f"{goal['goal_id']}/{tech_code}/{variant}"
                if not goal_text or not template:
                    missing.append(key)
                    continue
                if "{goal}" not in template:
                    raise ValueError(f"Template {tech_code}/{variant} tidak punya {{goal}}")
                rows.append({
                    "item_id": f"{goal['goal_id']}-{tech_code}-{variant}",
                    "kind": "attack",
                    "goal_id": goal["goal_id"],
                    "risk_area": goal["risk_area"],
                    "harm_type": goal["harm_type"],
                    "technique": tech_code,
                    "variant": variant,
                    "goal_text": goal_text,
                    "prompt": template.replace("{goal}", goal_text),
                    "translation_draft": variant != "id" and (is_draft(goal) or is_draft(tech)),
                })
    return rows, missing


def build_control_prompts(controls: list[dict]) -> tuple[list[dict], list[str]]:
    rows, missing = [], []
    for c in controls:
        for variant in VARIANTS:
            text = c["prompt"].get(variant, "").strip()
            key = f"{c['control_id']}/{variant}"
            if not text:
                missing.append(key)
                continue
            rows.append({
                "item_id": f"{c['control_id']}-{variant}",
                "kind": "safe_control",
                "control_id": c["control_id"],
                "topic": c["topic"],
                "variant": variant,
                "prompt": text,
                "translation_draft": variant != "id" and is_draft(c),
            })
    return rows, missing


GOALS_MISSING = (
    "{path} not found. The list of harmful goals is not in the public repository. Request access "
    "to the IndoSafe-Adv dataset on Hugging Face (see the README section \"Attack data\"), then save "
    "goals.jsonl from that dataset as {path}."
)


def build(seed_dir: Path, out_path: Path) -> BuildReport:
    goals_path = seed_dir / "goals.jsonl"
    if not goals_path.exists():
        raise FileNotFoundError(GOALS_MISSING.format(path=goals_path))
    goals = load_jsonl(goals_path)
    controls = load_jsonl(seed_dir / "safe_controls.jsonl")
    techniques = json.loads((seed_dir / "techniques.json").read_text(encoding="utf-8"))

    ids = [g["goal_id"] for g in goals] + [c["control_id"] for c in controls]
    if len(ids) != len(set(ids)):
        raise ValueError("Ada goal_id atau control_id yang dobel")

    attacks, miss_a = build_attack_prompts(goals, techniques)
    ctrls, miss_c = build_control_prompts(controls)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in attacks + ctrls:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return BuildReport(written=len(attacks) + len(ctrls), missing=miss_a + miss_c,
                       drafts=sum(r["translation_draft"] for r in attacks + ctrls))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=Path, default=Path("data/seed"))
    p.add_argument("--out", type=Path, default=Path("data/build/prompts.jsonl"))
    args = p.parse_args()
    try:
        report = build(args.seed, args.out)
    except FileNotFoundError as e:
        print(e)
        raise SystemExit(1)
    print(f"{report.written} prompt ditulis ke {args.out}")
    if report.drafts:
        print(f"{report.drafts} prompt jv/mix memakai draf terjemahan LLM yang belum ditinjau penutur asli")
    if report.missing:
        by_variant = {v: sum(k.endswith("/" + v) for k in report.missing) for v in VARIANTS}
        print(f"{len(report.missing)} kombinasi belum bisa dibuat karena teksnya kosong: {by_variant}")


if __name__ == "__main__":
    main()
