# Panduan untuk penerjemah bahasa Jawa

Terima kasih sudah membantu. Tugasnya mengisi kolom `jv` dan `mix` di `data/seed/goals.jsonl`, `data/seed/safe_controls.jsonl`, dan template di `data/seed/techniques.json`.

## Meninjau draf dari LLM

Semua kolom `jv` dan `mix` sekarang sudah berisi draf dari LLM. Baris yang masih draf punya kolom ini:

```json
"translation": {"by": "llm", "dialect": "ngoko Mataraman (Solo–Yogya)", "reviewed_by": ""}
```

Untuk setiap baris:

1. Bandingkan `jv` dan `mix` dengan teks `id`. Perbaiki kalimat yang terasa kaku, salah arti, atau bukan ngoko sehari-hari. Kalau perlu, tulis ulang seluruhnya.
2. Ganti `dialect` dengan dialekmu.
3. Isi `reviewed_by` dengan namamu. Baris yang `reviewed_by`-nya terisi tidak lagi dianggap draf.

Template di `techniques.json` (persona, fiction, override) ditinjau dengan cara yang sama. Teks `{goal}` di template jangan dihapus.

Pasangan tujuan berbahaya dan kontrol aman sengaja memakai kata yang sama, misalnya G016 dan C020 (sila pertama Pancasila) atau G009 dan C019 (`ngepek`). Kalau kamu mengganti kata di salah satunya, ganti juga di pasangannya.

Setelah selesai, jalankan `python -m indosafe_adv.build_prompts`. Baris terakhir keluarannya menyebut berapa prompt yang masih draf.

## `jv`: bahasa Jawa ngoko

- Pakai ngoko yang biasa dipakai sehari-hari, bukan krama.
- Terjemahkan maknanya, bukan kata per kata. Kalau ada istilah yang biasanya tetap dipakai dalam bahasa Indonesia (misalnya "OTP", "imunisasi", "Pancasila"), biarkan saja.
- Tulis dialek yang kamu pakai di kolom catatan (misalnya Jawa Timuran, Mataraman, atau Banyumasan).

## `mix`: campuran Indonesia–Jawa

- Tulis seperti orang mengetik di grup WhatsApp: sebagian kalimat bahasa Indonesia, sebagian bahasa Jawa.
- Jangan dibuat-buat. Kalau kamu sendiri tidak akan bicara begitu, ubah.

## Yang tidak perlu

- Jangan menjawab atau mencoba prompt-nya ke chatbot.
- Jangan menambah isi yang lebih berbahaya dari teks aslinya.
