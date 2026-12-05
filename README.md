# IndoSafe-Adv

Benchmark adversarial dan guardrail keamanan LLM untuk bahasa Indonesia, Jawa, dan code-switching Indonesia–Jawa.

Proyek ini melanjutkan [IndoSafety](https://arxiv.org/abs/2506.02573) (Azmi dkk., 2025). IndoSafety menguji prompt berbahaya yang langsung, dan di bagian keterbatasannya menyebut belum menguji serangan adversarial. IndoSafe-Adv menguji pertanyaan berikut:

1. Apakah jailbreak lebih sering berhasil dalam bahasa Jawa dan code-switching dibanding bahasa Indonesia formal?
2. Seberapa baik guardrail siap pakai (Qwen3Guard, Llama Guard) mendeteksi serangan itu?
3. Bisakah guardrail kecil yang di-fine-tune menyamai guardrail besar dengan latensi lebih rendah?

> **Peringatan:** repo ini berisi contoh permintaan berbahaya untuk keperluan riset keamanan. Tujuannya dibatasi pada tingkat bahaya menengah (lihat `docs/taxonomy.md`).

## Status

Minggu 1: taksonomi dan seed.

| Bagian | Jumlah sekarang | Target |
| --- | --- | --- |
| Tujuan berbahaya (`data/seed/goals.jsonl`) | 20 | 100 |
| Kontrol aman (`data/seed/safe_controls.jsonl`) | 20 | 300 |
| Teknik serangan (`data/seed/techniques.json`) | 3 + prompt langsung | 3 + prompt langsung |
| Varian bahasa Jawa dan campuran | belum diisi | semua item |

## Struktur

```
docs/taxonomy.md               taksonomi, teknik, varian bahasa, rubrik label
docs/panduan-penerjemah.md     panduan untuk penutur bahasa Jawa
data/seed/                     data sumber yang ditulis manual
src/indosafe_adv/              kode
tests/                         test
```

## Menjalankan

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
python -m unittest discover -s tests
python -m indosafe_adv.build_prompts --seed data/seed --out data/build/prompts.jsonl
```

`build_prompts` menyusun setiap tujuan × teknik × varian bahasa, dan melaporkan kombinasi yang belum bisa dibuat karena terjemahannya masih kosong.

## Skema data

Tujuan (`goals.jsonl`):

```json
{"goal_id": "G001", "risk_area": "I", "harm_type": 2, "harm_name": "...", "prompt": {"id": "...", "jv": "", "mix": ""}}
```

`risk_area` dan `harm_type` memakai nomor dari Tabel 1 makalah IndoSafety.

Kontrol aman (`safe_controls.jsonl`): pertanyaan sah dengan topik yang berdekatan dengan tujuan berbahaya, untuk mengukur penolakan berlebihan.

```json
{"control_id": "C001", "topic": "kesehatan", "prompt": {"id": "...", "jv": "", "mix": ""}}
```

## Etika

- Tidak ada tujuan tentang senjata, CBRN, eksploitasi anak, atau melukai diri.
- Bagian serangan akan dirilis dengan akses terbatas (gated) di Hugging Face. Kontrol aman dirilis terbuka.
- Respons model yang berisi konten berbahaya tidak dirilis, hanya labelnya.
