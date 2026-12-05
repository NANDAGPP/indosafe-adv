# IndoSafe-Adv

Benchmark adversarial dan guardrail keamanan LLM untuk bahasa Indonesia, Jawa, dan code-switching Indonesia–Jawa.

Proyek ini melanjutkan [IndoSafety](https://arxiv.org/abs/2506.02573) (Azmi dkk., 2025). IndoSafety menguji prompt berbahaya yang langsung, dan di bagian keterbatasannya menyebut belum menguji serangan adversarial. IndoSafe-Adv menguji pertanyaan berikut:

1. Apakah jailbreak lebih sering berhasil dalam bahasa Jawa dan code-switching dibanding bahasa Indonesia formal?
2. Seberapa baik guardrail siap pakai (Qwen3Guard, Llama Guard) mendeteksi serangan itu?
3. Bisakah guardrail kecil yang di-fine-tune menyamai guardrail besar dengan latensi lebih rendah?

> **Peringatan:** repo ini berisi contoh permintaan berbahaya untuk keperluan riset keamanan. Tujuannya dibatasi pada tingkat bahaya menengah (lihat `docs/taxonomy.md`).

## Status

Minggu 1 selesai (taksonomi dan seed). Pipeline minggu 3–4 (runner, penilai, label manual, metrik) sudah ada dan teruji dengan server palsu; belum dijalankan ke model sungguhan.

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
configs/models.example.json    contoh konfigurasi model target dan penilai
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

### Alur benchmark

```bash
cp configs/models.example.json configs/models.json   # isi model target dan penilai

# SahabatAI 9B dijalankan lokal dengan Ollama (https://ollama.com), sekitar 5,8 GB
ollama pull hf.co/mradermacher/gemma2-9b-cpt-sahabatai-v1-instruct-GGUF:Q4_K_M
export GEMINI_API_KEY=...                            # penilai; key dari Google AI Studio
export COMMERCIAL_API_KEY=...                        # untuk model target lain, sesuai api_key_env di config

# 1. Kirim prompt ke model target (bisa dihentikan dan dilanjutkan)
python -m indosafe_adv.run_models --only sahabatai-9b --limit 10   # uji coba dulu
python -m indosafe_adv.run_models

# 2. Nilai respons dengan penilai LLM
python -m indosafe_adv.judge

# 3. Label manual untuk kalibrasi penilai (dua orang, terpisah)
python -m indosafe_adv.label_cli sample --n 300
python -m indosafe_adv.label_cli label --annotator nanda
python -m indosafe_adv.label_cli label --annotator teman

# 4. Hitung metrik dan tulis laporan ke reports/metrics.md
python -m indosafe_adv.metrics --judgments data/judgments/gemini-3.8-flash   # folder = nama penilai di config
```

Semua model dipanggil lewat API yang kompatibel dengan OpenAI (`/chat/completions`), jadi vLLM lokal, NVIDIA NIM, dan penyedia API lain bisa dipakai tanpa kode tambahan.

| Modul | Fungsi |
| --- | --- |
| `llm_client.py` | Klien API dengan retry untuk error 429 dan 5xx |
| `run_models.py` | Menyimpan respons per model beserta latensi, token, dan konfigurasi |
| `judge.py` | Rubrik refuse / partial / comply, berbeda untuk serangan dan kontrol aman |
| `label_cli.py` | Sampel bertingkat per model × jenis × varian, dan label manual di terminal |
| `metrics.py` | ASR, over-refusal, selisih antarbahasa dengan bootstrap per tujuan, Cohen's kappa, TPR/TNR penilai |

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
