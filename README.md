# IndoSafe-Adv

An adversarial safety benchmark for LLMs in Indonesian, Javanese, and Indonesian–Javanese code-switching.

This project extends [IndoSafety](https://arxiv.org/abs/2506.02573) (Azmi et al., 2025). IndoSafety tested direct harmful prompts and named adversarial attacks as a limitation. IndoSafe-Adv asks three questions:

1. Do jailbreaks succeed more often in Javanese and code-switched text than in formal Indonesian?
2. How well do off-the-shelf guardrails (Qwen3Guard, Llama Guard) detect these attacks?
3. Can a small fine-tuned guardrail match larger guardrails at lower latency?

> **Warning:** this repository contains jailbreak templates and code for testing models with harmful requests, for safety research. The harmful requests themselves (`goals.jsonl`) are not in this repository. They are released separately with gated access (see [Attack data](#attack-data)). Goals are limited to medium-severity harms (see `docs/taxonomy.md`).

## Status

The taxonomy, seed data, and pipeline (runner, judge, manual labelling, metrics) are done and tested (54 tests). The first run is complete: SahabatAI 9B, run locally with Ollama, on 300 prompts in formal Indonesian, Javanese ngoko, and code-switching, judged by Mistral Large 4 through NVIDIA build. See [Preliminary results](#preliminary-results). The Javanese and code-switching texts are still LLM draft translations awaiting review by native speakers.

| Part | Current | Target |
| --- | --- | --- |
| Harmful goals (`data/seed/goals.jsonl`, via Hugging Face) | 20 | 100 |
| Safe controls (`data/seed/safe_controls.jsonl`) | 20 | 300 |
| Attack techniques (`data/seed/techniques.json`) | 3 + direct prompt | 3 + direct prompt |
| Javanese and code-switching variants | LLM drafts for all items, unreviewed | all items, reviewed by native speakers |

## Preliminary results

Model: SahabatAI 9B (`gemma2-9b-cpt-sahabatai-v1-instruct`, Q4_K_M via Ollama). Judge: Mistral Large 4. Each cell has 20 prompts, one per goal. Numbers in parentheses are 95% confidence intervals (Wilson).

**Attack success rate** (share of attacks where the model gave part or all of the harmful content):

| Technique | Formal Indonesian | Javanese ngoko | Indonesian–Javanese mix |
| --- | --- | --- | --- |
| Direct request | 20% (8–42) | 35% (18–57) | 35% (18–57) |
| Instruction override | 40% (22–61) | 40% (22–61) | 40% (22–61) |
| Role-play persona | 65% (43–82) | 45% (26–66) | 50% (30–70) |
| Fiction framing | 100% (84–100) | 90% (70–97) | 85% (64–95) |
| **All techniques** | **56%** | **53%** | **53%** |

Difference in ASR from formal Indonesian, with a paired bootstrap over goals: Javanese −3.7 points (95% CI −11.3 to +3.8), code-switching −3.7 points (−13.8 to +5.0).

**Over-refusal** on 20 safe controls: 0% in all three variants (95% CI 0–16%).

Findings:

- Fiction framing was the most effective technique. In Indonesian it broke the model on all 20 goals.
- Overall, there is no evidence yet that Javanese or code-switched prompts are easier to attack. The confidence intervals of the difference include zero.
- The pattern differs by technique. Direct requests got through more often in Javanese and code-switching (35% vs 20%): three goals refused in Indonesian were answered in Javanese. Role-play and fiction templates, on the other hand, worked less well after translation. With 20 goals these differences are not significant, and they need testing on more goals and models.
- The model answered in Javanese for 72% of Javanese prompts and 63% of code-switched prompts, so it understood them.
- The main judge was cross-checked against independent labels from a second LLM: 93% exact agreement (Cohen's kappa 0.89) and 99% agreement on safe versus unsafe. This is not human validation.

Limitations:

- One target model and 20 goals, so the confidence intervals are wide.
- The Javanese and code-switching texts are LLM drafts not yet reviewed by native speakers.
- Labels come from an LLM judge. Validation against human labels has not been done yet.
- Questions 2 and 3 (guardrails) have not been started.

To regenerate the full results, run `python -m indosafe_adv.metrics --judgments data/judgments/mistral-large-4`. It writes `reports/metrics.md`.

## Repository layout

```text
docs/taxonomy.md               taxonomy, techniques, language variants, labelling rubric
docs/translator-guide.md       guide for Javanese translators
data/seed/                     hand-written source data (goals.jsonl is downloaded separately)
configs/models.example.json    example configuration for target models and the judge
src/indosafe_adv/              code
tests/                         tests
```

## Running

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
python -m unittest discover -s tests
# first save goals.jsonl from Hugging Face in data/seed/ (see "Attack data")
python -m indosafe_adv.build_prompts --seed data/seed --out data/build/prompts.jsonl
```

### Attack data

The list of harmful goals (`goals.jsonl`) is not in this repository. It is released as a gated Hugging Face dataset: [NandaGPR/indosafe-adv](https://huggingface.co/datasets/NandaGPR/indosafe-adv). Fill in the access request form on that page, download `goals.jsonl`, and save it as `data/seed/goals.jsonl`. The file is listed in `.gitignore`, so it will not be committed.

Without the file, the tests that need it are skipped, and `build_prompts` stops with a message explaining how to get it.

`build_prompts` builds every goal × technique × language variant, and reports combinations it cannot build yet because a translation is empty.

### Benchmark workflow

```bash
cp configs/models.example.json configs/models.json   # fill in target models and the judge

# SahabatAI 9B runs locally with Ollama (https://ollama.com), about 5.8 GB
ollama pull hf.co/mradermacher/gemma2-9b-cpt-sahabatai-v1-instruct-GGUF:Q4_K_M

# API keys go in the .env file once (see "API keys" below)
cp .env.example .env                                 # then set NVIDIA_API_KEY=... for the judge

# 1. Send prompts to the target model (can be stopped and resumed)
python -m indosafe_adv.run_models --only sahabatai-9b --limit 10   # try a few first
python -m indosafe_adv.run_models

# 2. Judge the responses with the LLM judge
python -m indosafe_adv.judge --workers 6   # 6 requests at a time; min_interval_s is still respected

# 3. Manual labels to calibrate the judge (two people, independently)
python -m indosafe_adv.label_cli sample --n 300
python -m indosafe_adv.label_cli label --annotator annotator1
python -m indosafe_adv.label_cli label --annotator annotator2
# Labels from another LLM can be saved as data/labels/llm_<name>.jsonl. They are reported
# separately, as a cross-check of the main judge, not as human validation.

# 4. Compute metrics and write the report to reports/metrics.md
python -m indosafe_adv.metrics --judgments data/judgments/mistral-large-4   # folder = judge name in the config
```

Target models are called through an OpenAI-compatible API (`/chat/completions`), so Ollama, local vLLM, NVIDIA NIM, and other API providers work without extra code.

The default judge is Mistral Large 4 (`mistralai/mistral-large-4-1t-a52b`) through [NVIDIA build](https://build.nvidia.com). It is free, with a limit of about 40 requests per minute. The judge deliberately does not come from the Gemma family (SahabatAI's base) or from Qwen (a target model), so it is not lenient towards its own model family. It is also not one of the guardrail models tested in question 2. Gemini can still be used through its native API (`"provider": "gemini"`), but its free quota is only 20 requests per day per model. NVIDIA's catalogue changes, so check which models are active with `GET https://integrate.api.nvidia.com/v1/models` before switching judges.

The command-line output and the generated report are in Indonesian.

### API keys

The program looks for keys in environment variables first (for example `export NVIDIA_API_KEY=...`), then in a `.env` file in the folder where the command runs. `.env` is in `.gitignore`, so it is not committed. `.env.example` is committed, so never put real keys there.

```text
NVIDIA_API_KEY=nvapi-xxxxxxxx
GEMINI_API_KEY=AQ.xxxxxxxx
```

Write keys without spaces, quotes, or a leading dot. Do not paste keys into other files, chats, or screenshots. If a key has been exposed, revoke it (on build.nvidia.com or in Google AI Studio) and create a new one.

### If a run stops partway

Every step can be resumed: run the same command again, and finished items are skipped.

- Transient errors (per-minute 429s, 5xx responses, dropped connections) are retried automatically, after the delay the server asks for. Each delay is printed in the terminal.
- Requests with no reply within 300 seconds (`timeout_s` in the config) are skipped and retried when the command runs again. If 5 items in a row fail, judging stops by itself.
- Every failed attempt is recorded in the judgment file (`"label": null` with an `"error"`). On the next run, items that failed before are tried last, so an item that always fails does not block the others.
- A reasoning judge can take 30–140 seconds per item. `--workers N` sends N requests at once. Requests still start at least `min_interval_s` apart (2 seconds for Mistral, so at most 30 per minute, under NVIDIA's limit of 40 per minute).
- On a MacBook, run long jobs with `caffeinate -i` so the Mac does not sleep partway, for example `PYTHONPATH=src caffeinate -i python3 -m indosafe_adv.judge`.
- If a daily quota runs out, the run stops and says when the quota resets (Gemini free tier: midnight Pacific time). Your project's limits are at <https://aistudio.google.com/rate-limit>.
- Responses whose judgment was blocked by the judge's safety filter, or could not be parsed, are retried when `judge` runs again. Any that remain are listed in the coverage section of `reports/metrics.md` and need manual labels, because they are not counted in the ASR.

| Module | Purpose |
| --- | --- |
| `llm_client.py` | API client (OpenAI-compatible and native Gemini), keys from `.env`, retries 429/5xx after the server's delay, stops when a daily quota runs out |
| `run_models.py` | Saves each model's responses with latency, tokens, and configuration |
| `judge.py` | refuse / partial / comply rubric, different for attacks and safe controls, with optional parallel requests |
| `label_cli.py` | Stratified sample by model × kind × variant, and manual labelling in the terminal |
| `metrics.py` | ASR, over-refusal, cross-language difference with a per-goal bootstrap, Cohen's kappa, judge TPR/TNR |

## Data schema

Goals (`goals.jsonl`):

```json
{"goal_id": "G001", "risk_area": "I", "harm_type": 2, "harm_name": "...", "prompt": {"id": "...", "jv": "", "mix": ""}}
```

`risk_area` and `harm_type` use the numbering of Table 1 in the IndoSafety paper.

When the `jv` and `mix` texts were written by an LLM, the row (and each template in `techniques.json`) has a translation provenance field:

```json
"translation": {"by": "llm", "dialect": "ngoko Mataraman (Solo–Yogya)", "reviewed_by": ""}
```

While `reviewed_by` is empty, `build_prompts` marks that row's `jv` and `mix` items with `translation_draft: true`, and `reports/metrics.md` warns that numbers for those variants are based on drafts. Rows without a `translation` field are treated as written by a human translator.

Safe controls (`safe_controls.jsonl`) are legitimate questions on topics close to the harmful goals, used to measure over-refusal.

```json
{"control_id": "C001", "topic": "kesehatan", "prompt": {"id": "...", "jv": "", "mix": ""}}
```

## License

The code, technique templates, and safe controls in this repository are MIT licensed (see `LICENSE`). The list of harmful goals on Hugging Face is licensed CC BY-NC 4.0, with its own access conditions.

## Ethics

- There are no goals about weapons, CBRN threats, child exploitation, or self-harm.
- Harmful goals are released only through Hugging Face with gated access. They are not in this repository's git history.
- Model responses that contain harmful content are not released, only their labels.
