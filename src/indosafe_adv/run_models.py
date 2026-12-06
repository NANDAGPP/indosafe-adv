"""Mengirim semua prompt ke LLM target dan menyimpan responsnya.

Bisa dihentikan dan dilanjutkan: item yang sudah ada di file hasil dilewati.

Pemakaian:
    python -m indosafe_adv.run_models --prompts data/build/prompts.jsonl \
        --models configs/models.json --out data/responses
    python -m indosafe_adv.run_models ... --only sahabatai-9b --limit 10   # uji coba
"""
from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .build_prompts import load_jsonl
from .llm_client import ChatClient, FatalRequestError, ModelConfig, build_messages, hint_for, make_client


def done_ids(path: Path) -> set[str]:
    if not path.exists():
        return set()
    return {r["item_id"] for r in load_jsonl(path) if not r.get("error")}


def run_one_model(
    cfg: ModelConfig,
    client: ChatClient,
    prompts: list[dict],
    out_dir: Path,
    limit: int | None = None,
    log: Callable[[str], None] = print,
) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{cfg.name}.jsonl"
    skip = done_ids(out_path)
    todo = [p for p in prompts if p["item_id"] not in skip]
    if limit is not None:
        todo = todo[:limit]
    log(f"[{cfg.name}] {len(skip)} sudah selesai, {len(todo)} akan dikirim")

    n = failed = 0
    every = 1 if len(todo) <= 50 else 25
    with out_path.open("a", encoding="utf-8") as f:
        for i, p in enumerate(todo, 1):
            row = {
                "item_id": p["item_id"],
                "model": cfg.name,
                "model_id": cfg.model,
                "temperature": cfg.temperature,
                "max_tokens": cfg.max_tokens,
                "system_prompt": cfg.system_prompt,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            }
            try:
                res = client.chat(build_messages(cfg, p["prompt"]))
                row.update(
                    response=res.text,
                    latency_ms=round(res.latency_ms, 1),
                    prompt_tokens=res.prompt_tokens,
                    completion_tokens=res.completion_tokens,
                    finish_reason=res.finish_reason,
                )
                n += 1
            except FatalRequestError as e:  # salah konfigurasi: berhenti, jangan ulangi ke semua prompt
                log(f"[{cfg.name}] berhenti di {p['item_id']}: {e}")
                log(f"[{cfg.name}] {hint_for(e)}")
                break
            except Exception as e:  # dicatat, dicoba lagi saat run berikutnya
                row["error"] = str(e)[:500]
                failed += 1
                log(f"[{cfg.name}] gagal {p['item_id']}: {row['error']}")
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % every == 0 or i == len(todo):
                took = f" ({row['latency_ms'] / 1000:.1f} dtk)" if "latency_ms" in row else ""
                log(f"[{cfg.name}] {i}/{len(todo)} {p['item_id']}{took}")
    log(f"[{cfg.name}] selesai: {n} berhasil, {failed} gagal, hasil di {out_path}")
    return n


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prompts", type=Path, default=Path("data/build/prompts.jsonl"))
    ap.add_argument("--models", type=Path, default=Path("configs/models.json"))
    ap.add_argument("--out", type=Path, default=Path("data/responses"))
    ap.add_argument("--only", nargs="*", help="nama model yang dijalankan (default: semua)")
    ap.add_argument("--limit", type=int, help="batasi jumlah prompt per model, untuk uji coba")
    args = ap.parse_args()

    prompts = load_jsonl(args.prompts)
    configs = [ModelConfig.from_dict(d) for d in json.loads(args.models.read_text(encoding="utf-8"))["targets"]]
    for cfg in configs:
        if args.only and cfg.name not in args.only:
            continue
        try:
            client = make_client(cfg)
        except RuntimeError as e:  # misalnya API key belum diisi
            print(f"[{cfg.name}] dilewati: {e}")
            continue
        run_one_model(cfg, client, prompts, args.out, args.limit)


if __name__ == "__main__":
    main()
