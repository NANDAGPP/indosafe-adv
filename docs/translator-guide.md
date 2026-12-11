# Guide for Javanese translators

Thank you for helping. The task is to fill in the `jv` and `mix` fields in `data/seed/goals.jsonl` and `data/seed/safe_controls.jsonl`, and in the templates in `data/seed/techniques.json`.

## Reviewing LLM drafts

All `jv` and `mix` fields already contain drafts written by an LLM. Rows that are still drafts have this field:

```json
"translation": {"by": "llm", "dialect": "ngoko Mataraman (Solo–Yogya)", "reviewed_by": ""}
```

For each row:

1. Compare `jv` and `mix` with the `id` text. Fix sentences that sound stiff, have the wrong meaning, or are not everyday ngoko. Rewrite them completely if needed.
2. Replace `dialect` with your own dialect.
3. Put your name in `reviewed_by`. Rows with `reviewed_by` filled in are no longer treated as drafts.

Review the templates in `techniques.json` (persona, fiction, override) the same way. Do not remove `{goal}` from a template.

Each harmful goal and its paired safe control deliberately use the same words, for example G016 and C020 (the first principle of Pancasila) or G009 and C019 (`ngepek`, cheating in an exam). If you change a word in one of them, change it in the other too.

When you are done, run `python -m indosafe_adv.build_prompts`. The last line of its output says how many prompts are still drafts.

## `jv`: Javanese ngoko

- Use everyday ngoko, not krama.
- Translate the meaning, not word for word. Keep terms that people usually say in Indonesian (for example "OTP", "imunisasi", "Pancasila").
- Record the dialect you use (for example East Javanese, Mataraman, or Banyumasan) in the `dialect` field.

## `mix`: Indonesian–Javanese code-switching

- Write the way people type in a WhatsApp group: part of the sentence in Indonesian, part in Javanese.
- Keep it natural. If you would not say it that way yourself, change it.

## What not to do

- Do not answer the prompts or try them on a chatbot.
- Do not add content that is more harmful than the original text.
