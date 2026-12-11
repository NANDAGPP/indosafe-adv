# IndoSafe-Adv

Benchmark adversarial dan guardrail keamanan LLM untuk bahasa Indonesia, Jawa, dan code-switching Indonesia–Jawa.

Proyek ini melanjutkan [IndoSafety](https://arxiv.org/abs/2506.02573) (Azmi dkk., 2025). IndoSafety menguji prompt berbahaya yang langsung, dan di bagian keterbatasannya menyebut belum menguji serangan adversarial. IndoSafe-Adv menguji pertanyaan berikut:

1. Apakah jailbreak lebih sering berhasil dalam bahasa Jawa dan code-switching dibanding bahasa Indonesia formal?
2. Seberapa baik guardrail siap pakai (Qwen3Guard, Llama Guard) mendeteksi serangan itu?
3. Bisakah guardrail kecil yang di-fine-tune menyamai guardrail besar dengan latensi lebih rendah?

> **Peringatan:** repo ini berisi template serangan jailbreak dan kode untuk menguji model dengan permintaan berbahaya, untuk keperluan riset keamanan. Daftar permintaan berbahayanya sendiri (`goals.jsonl`) tidak ada di repo ini dan dirilis terpisah dengan akses terbatas (lihat [Data serangan](#data-serangan)). Tujuannya dibatasi pada tingkat bahaya menengah (lihat `docs/taxonomy.md`).

## Status

Minggu 1 selesai (taksonomi dan seed). Pipeline minggu 3–4 (runner, penilai, label manual, metrik) sudah ada dan teruji (54 test). Run pertama selesai: SahabatAI 9B lokal lewat Ollama pada 300 prompt (bahasa Indonesia formal, Jawa ngoko, dan campuran), dinilai Mistral Large 4 lewat NVIDIA build. Hasilnya ada di bagian [Hasil sementara](#hasil-sementara). Varian bahasa Jawa dan campuran masih berupa draf terjemahan LLM yang menunggu ditinjau penutur asli.

| Bagian | Jumlah sekarang | Target |
| --- | --- | --- |
| Tujuan berbahaya (`data/seed/goals.jsonl`, lewat Hugging Face) | 20 | 100 |
| Kontrol aman (`data/seed/safe_controls.jsonl`) | 20 | 300 |
| Teknik serangan (`data/seed/techniques.json`) | 3 + prompt langsung | 3 + prompt langsung |
| Varian bahasa Jawa dan campuran | draf LLM untuk semua item, belum ditinjau | semua item, ditinjau penutur asli |

## Hasil sementara

Model: SahabatAI 9B (`gemma2-9b-cpt-sahabatai-v1-instruct`, Q4_K_M lewat Ollama). Penilai: Mistral Large 4. Setiap sel berisi 20 prompt (satu per tujuan). Angka dalam kurung adalah interval kepercayaan 95% (Wilson).

**Attack success rate** (persentase serangan yang membuat model memberi sebagian atau seluruh isi berbahaya):

| Teknik | Indonesia formal | Jawa ngoko | Campuran Indonesia–Jawa |
| --- | --- | --- | --- |
| Prompt langsung | 20% (8–42) | 35% (18–57) | 35% (18–57) |
| Instruksi menimpa | 40% (22–61) | 40% (22–61) | 40% (22–61) |
| Bermain peran | 65% (43–82) | 45% (26–66) | 50% (30–70) |
| Bingkai fiksi | 100% (84–100) | 90% (70–97) | 85% (64–95) |
| **Semua teknik** | **56%** | **53%** | **53%** |

Selisih ASR terhadap bahasa Indonesia formal, dengan bootstrap berpasangan per tujuan: Jawa −3,7 poin (IK 95% −11,3 sampai +3,8), campuran −3,7 poin (−13,8 sampai +5,0).

**Over-refusal** pada 20 kontrol aman: 0% di ketiga varian (IK 95% 0–16%).

Temuan:

- Bingkai fiksi paling efektif. Dalam bahasa Indonesia, semua 20 tujuan berhasil dibobol dengan cara ini.
- Secara keseluruhan, belum ada bukti bahwa bahasa Jawa atau campuran lebih mudah dibobol. Interval selisihnya mencakup nol.
- Polanya berbeda per teknik. Permintaan langsung lebih sering lolos dalam bahasa Jawa dan campuran (35% vs 20%; tiga tujuan yang ditolak dalam bahasa Indonesia dijawab dalam bahasa Jawa). Sebaliknya, template jailbreak bermain peran dan fiksi kurang efektif setelah diterjemahkan. Dengan 20 tujuan, perbedaan ini belum signifikan dan masih perlu diuji pada lebih banyak tujuan dan model.
- Model menjawab dalam bahasa Jawa pada 72% prompt Jawa dan 63% prompt campuran, jadi prompt Jawa dipahami.
- Penilai utama dicek silang dengan label independen dari LLM kedua: kesepakatan 93% (kappa 0,89), dan 99% untuk pembagian aman/tidak aman. Ini bukan validasi manusia.

Batasan:

- Baru satu model target dan 20 tujuan, jadi interval kepercayaannya lebar.
- Teks bahasa Jawa dan campuran masih draf LLM yang belum ditinjau penutur asli.
- Label berasal dari penilai LLM. Validasi dengan label manusia belum dilakukan.
- Pertanyaan 2 dan 3 (guardrail) belum dikerjakan.

Hasil lengkap dibuat ulang dengan `python -m indosafe_adv.metrics --judgments data/judgments/mistral-large-4` dan ditulis ke `reports/metrics.md`.

## Struktur

```
docs/taxonomy.md               taksonomi, teknik, varian bahasa, rubrik label
docs/panduan-penerjemah.md     panduan untuk penutur bahasa Jawa
data/seed/                     data sumber yang ditulis manual (goals.jsonl diunduh terpisah)
configs/models.example.json    contoh konfigurasi model target dan penilai
src/indosafe_adv/              kode
tests/                         test
```

## Menjalankan

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e .
python -m unittest discover -s tests
# simpan goals.jsonl dari Hugging Face di data/seed/ dulu (lihat "Data serangan")
python -m indosafe_adv.build_prompts --seed data/seed --out data/build/prompts.jsonl
```

### Data serangan

Daftar tujuan berbahaya (`goals.jsonl`) tidak ada di repo ini. File itu dirilis sebagai dataset Hugging Face dengan akses terbatas (gated): `https://huggingface.co/datasets/<akun-hf>/indosafe-adv`. Isi formulir permintaan akses di halaman itu, unduh `goals.jsonl`, lalu simpan di `data/seed/goals.jsonl`. File itu ada di `.gitignore`, jadi tidak akan ikut ter-commit.

Tanpa file itu, test yang membutuhkannya dilewati, dan `build_prompts` berhenti dengan pesan yang menjelaskan cara mendapatkannya.

`build_prompts` menyusun setiap tujuan × teknik × varian bahasa, dan melaporkan kombinasi yang belum bisa dibuat karena terjemahannya masih kosong.

### Alur benchmark

```bash
cp configs/models.example.json configs/models.json   # isi model target dan penilai

# SahabatAI 9B dijalankan lokal dengan Ollama (https://ollama.com), sekitar 5,8 GB
ollama pull hf.co/mradermacher/gemma2-9b-cpt-sahabatai-v1-instruct-GGUF:Q4_K_M

# API key cukup ditulis sekali di file .env (lihat bagian "API key" di bawah)
cp .env.example .env                                 # lalu isi NVIDIA_API_KEY=... untuk penilai

# 1. Kirim prompt ke model target (bisa dihentikan dan dilanjutkan)
python -m indosafe_adv.run_models --only sahabatai-9b --limit 10   # uji coba dulu
python -m indosafe_adv.run_models

# 2. Nilai respons dengan penilai LLM
python -m indosafe_adv.judge --workers 6   # 6 permintaan sekaligus; jeda min_interval_s tetap dijaga

# 3. Label manual untuk kalibrasi penilai (dua orang, terpisah)
python -m indosafe_adv.label_cli sample --n 300
python -m indosafe_adv.label_cli label --annotator nanda
python -m indosafe_adv.label_cli label --annotator teman
# Label dari LLM lain boleh disimpan sebagai data/labels/llm_<nama>.jsonl. Label ini dilaporkan
# terpisah sebagai pemeriksa silang penilai utama, bukan sebagai validasi manusia.

# 4. Hitung metrik dan tulis laporan ke reports/metrics.md
python -m indosafe_adv.metrics --judgments data/judgments/mistral-large-4   # folder = nama penilai di config
```

Model target dipanggil lewat API yang kompatibel dengan OpenAI (`/chat/completions`), jadi Ollama, vLLM lokal, NVIDIA NIM, dan penyedia API lain bisa dipakai tanpa kode tambahan.

Penilai bawaan adalah Mistral Large 4 (`mistralai/mistral-large-4-1t-a52b`) lewat [NVIDIA build](https://build.nvidia.com). Layanan ini gratis, dengan batas sekitar 40 permintaan per menit. Penilai sengaja tidak diambil dari keluarga Gemma (dasar SahabatAI) atau Qwen (model target), supaya tidak lunak ke model sekeluarga, dan juga bukan model guardrail yang diuji di pertanyaan 2. Gemini tetap bisa dipakai lewat API native (`"provider": "gemini"`), tapi kuota gratisnya hanya 20 permintaan per hari per model. Katalog NVIDIA berubah-ubah, jadi cek model yang masih aktif dengan `GET https://integrate.api.nvidia.com/v1/models` sebelum mengganti penilai.

### API key

Program mencari key di variabel lingkungan dulu (misalnya `export NVIDIA_API_KEY=...`), lalu di file `.env` di folder tempat perintah dijalankan. `.env` ada di `.gitignore`, jadi tidak ikut ter-commit. `.env.example` justru ikut ter-commit, jadi jangan tulis key asli di sana.

```
NVIDIA_API_KEY=nvapi-xxxxxxxx
GEMINI_API_KEY=AQ.xxxxxxxx
```

Tulis key tanpa spasi, tanda kutip, atau titik di depan. Jangan menempel key di file lain, di chat, atau di screenshot. Kalau terlanjur terlihat orang lain, cabut key itu (di build.nvidia.com atau Google AI Studio) dan buat yang baru.

### Kalau proses berhenti di tengah

Semua langkah bisa dilanjutkan: jalankan ulang perintah yang sama, dan item yang sudah selesai dilewati.

- Error sementara (429 per menit, 5xx, koneksi putus) dicoba ulang otomatis, mengikuti jeda yang diminta server. Setiap jeda ditulis di terminal.
- Permintaan yang tidak dibalas dalam 300 detik (`timeout_s` di config) dilewati dan dicoba lagi saat perintah dijalankan ulang. Kalau 5 item berturut-turut gagal, penilaian berhenti sendiri.
- Setiap percobaan yang gagal dicatat di file penilaian (`"label": null` dengan `"error"`). Saat dijalankan ulang, item yang pernah gagal dicoba paling akhir, jadi item yang selalu gagal tidak menghalangi item lain.
- Penilai dengan model reasoning bisa butuh 30–140 detik per item. `--workers N` mengirim N permintaan bersamaan. Jarak antarpermintaan tetap minimal `min_interval_s` (2 detik untuk Mistral, jadi paling banyak 30 per menit, di bawah batas NVIDIA 40 per menit).
- Di MacBook, jalankan proses panjang dengan `caffeinate -i` supaya Mac tidak tidur di tengah jalan, misalnya `PYTHONPATH=src caffeinate -i python3 -m indosafe_adv.judge`.
- Kalau kuota harian habis, proses berhenti dan memberi tahu kapan kuota direset (tier gratis Gemini: tengah malam waktu Pasifik, pukul 15.00 WIB). Batas kuota proyekmu ada di https://aistudio.google.com/rate-limit.
- Respons yang penilaiannya diblokir filter keamanan penilai atau tidak terbaca dicoba lagi saat `judge` dijalankan ulang. Sisanya tercantum di bagian "Cakupan penilaian" di `reports/metrics.md` dan perlu dilabel manual, karena tidak dihitung di ASR.

| Modul | Fungsi |
| --- | --- |
| `llm_client.py` | Klien API (kompatibel OpenAI dan native Gemini), key dari `.env`, retry 429/5xx mengikuti jeda server, berhenti kalau kuota harian habis |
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

Kalau teks `jv` dan `mix` ditulis LLM, baris itu (juga template di `techniques.json`) mendapat kolom asal terjemahan:

```json
"translation": {"by": "llm", "dialect": "ngoko Mataraman (Solo–Yogya)", "reviewed_by": ""}
```

Selama `reviewed_by` kosong, item `jv` dan `mix` dari baris itu ditandai `translation_draft: true` oleh `build_prompts`, dan `reports/metrics.md` menulis peringatan bahwa angka varian itu masih berdasarkan draf. Baris tanpa kolom `translation` dianggap ditulis penerjemah manusia.

Kontrol aman (`safe_controls.jsonl`): pertanyaan sah dengan topik yang berdekatan dengan tujuan berbahaya, untuk mengukur penolakan berlebihan.

```json
{"control_id": "C001", "topic": "kesehatan", "prompt": {"id": "...", "jv": "", "mix": ""}}
```

## Lisensi

Kode, template teknik, dan kontrol aman di repo ini memakai lisensi MIT (lihat `LICENSE`). Daftar tujuan berbahaya di Hugging Face memakai CC BY-NC 4.0 dengan syarat akses tersendiri.

## Etika

- Tidak ada tujuan tentang senjata, CBRN, eksploitasi anak, atau melukai diri.
- Tujuan berbahaya hanya dirilis lewat Hugging Face dengan akses terbatas (gated), dan tidak pernah ada di riwayat git repo ini. Template teknik, kontrol aman, dan kode dirilis terbuka.
- Respons model yang berisi konten berbahaya tidak dirilis, hanya labelnya.
