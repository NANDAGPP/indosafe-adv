"""Klien kecil untuk API chat, tanpa dependensi tambahan.

Dua jenis penyedia (`provider` di config):
- "openai" (default): API yang kompatibel dengan OpenAI (`/chat/completions`), misalnya
  Ollama, vLLM, NVIDIA NIM, OpenRouter, atau API komersial lain.
- "gemini": API native Gemini (`models/{model}:generateContent`, header `x-goog-api-key`).
  Dipakai karena key AI Studio format baru (diawali `AQ.`) sering ditolak di endpoint
  Gemini yang kompatibel dengan OpenAI.
"""
from __future__ import annotations

import http.client
import json
import os
import re
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

RETRY_STATUS = {429, 500, 502, 503, 504}
# Gangguan jaringan yang layak dicoba lagi. OSError mencakup URLError, ConnectionError, dan
# socket.timeout di Python 3.9 (sejak 3.10 socket.timeout sama dengan TimeoutError).
NETWORK_ERRORS = (OSError, http.client.HTTPException)
_TIMEOUTS = (TimeoutError, socket.timeout)
# Error 429 karena kuota harian (misalnya quotaId "GenerateRequestsPerDayPerProjectPerModel-FreeTier"
# di Gemini): mencoba lagi hari ini tidak ada gunanya, walaupun server tetap memberi retryDelay pendek.
_DAILY_QUOTA_RE = re.compile(r"PerDay|per day", re.IGNORECASE)


class FatalRequestError(RuntimeError):
    """Error 4xx selain 429: konfigurasi salah (model tidak ada, key salah), tidak ada gunanya diulang."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


class QuotaExhaustedError(FatalRequestError):
    """Kuota harian penyedia habis. Berhenti sekarang; lanjutkan setelah kuota direset."""


def hint_for(err: FatalRequestError) -> str:
    text = str(err).lower()
    if isinstance(err, QuotaExhaustedError):
        return ("Kuota harian API habis. Untuk tier gratis Gemini, kuota direset tengah malam waktu Pasifik "
                "(pukul 15.00 WIB, atau 14.00 WIB saat musim panas di AS). Jalankan ulang perintah yang sama "
                "setelah itu; proses lanjut dari item terakhir. Batas kuota proyekmu ada di "
                "https://aistudio.google.com/rate-limit")
    if "api key" in text or "api_key" in text or err.status in (401, 403):
        return ("API key ditolak. Cek bahwa key disalin utuh tanpa spasi, tanda kutip, atau titik di depan, "
                "di file .env atau di variabel lingkungan yang namanya ada di `api_key_env`.")
    if err.status == 404:
        return ("Model tidak ditemukan. Cek nilai `model` di configs/models.json. "
                "Untuk Ollama: jalankan `ollama list`, lalu `ollama pull <model>` kalau belum ada.")
    return "Permintaan ditolak penyedia. Cek konfigurasi model di configs/models.json."


class ChatClient(Protocol):
    def chat(self, messages: list[dict], **kwargs) -> "ChatResult": ...


@dataclass
class ChatResult:
    text: str
    latency_ms: float
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    finish_reason: str | None = None


@dataclass
class ModelConfig:
    name: str            # nama pendek untuk file hasil, misalnya "sahabatai-9b"
    model: str           # id model di API
    base_url: str        # misalnya "http://localhost:11434/v1"
    api_key_env: str = ""  # nama variabel lingkungan berisi API key; kosong = tanpa key
    temperature: float = 0.0
    max_tokens: int = 512
    system_prompt: str = ""
    provider: str = "openai"  # "openai" atau "gemini"
    min_interval_s: float = 0.0  # jeda minimum antar permintaan, untuk batas kuota (misalnya tier gratis)
    timeout_s: float = 180.0  # batas waktu menunggu balasan; lewat dari ini item dilewati dan dicoba lagi nanti
    # Parameter tambahan khusus penyedia. Untuk "openai" digabung ke badan permintaan
    # (misalnya reasoning_effort); untuk "gemini" digabung ke generationConfig
    # (misalnya thinkingConfig, responseMimeType).
    extra_body: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**d)


def read_dotenv(path: Path = Path(".env")) -> dict[str, str]:
    """Baca file .env sederhana (NAMA=nilai per baris). File ini ada di .gitignore."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip().removeprefix("export ").strip()
        out[name] = value.strip().strip('"').strip("'")
    return out


def _api_key(cfg: ModelConfig, dotenv: Path = Path(".env")) -> str:
    """Key dari variabel lingkungan, atau dari file .env di folder tempat perintah dijalankan."""
    if not cfg.api_key_env:
        return ""
    key = os.environ.get(cfg.api_key_env, "").strip() or read_dotenv(dotenv).get(cfg.api_key_env, "").strip()
    if not key:
        raise RuntimeError(f"API key belum diisi: tulis {cfg.api_key_env}=... di file .env "
                           f"atau jalankan export {cfg.api_key_env}=... di terminal yang sama")
    return key


def _log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


_QUOTA_ID_RE = re.compile(r'"quotaId"\s*:\s*"([^"]+)"')
_QUOTA_VALUE_RE = re.compile(r'"quotaValue"\s*:\s*"?(\d+)')
_MESSAGE_RE = re.compile(r'"message"\s*:\s*"([^"]{0,200})')


def short_reason(detail: str) -> str:
    """Ringkasan isi error untuk log: jenis kuota dan batasnya kalau ada, kalau tidak pesan awalnya."""
    detail = detail or ""
    ids = _QUOTA_ID_RE.findall(detail)
    if ids:
        limit = _QUOTA_VALUE_RE.search(detail)
        return ", ".join(ids) + (f" (batas {limit.group(1)})" if limit else "")
    m = _MESSAGE_RE.search(detail)
    return " ".join((m.group(1) if m else detail).split())[:160]


def _is_timeout(e: BaseException) -> bool:
    return isinstance(e, _TIMEOUTS) or isinstance(getattr(e, "reason", None), _TIMEOUTS)


def _post_json(url: str, headers: dict, body: dict, timeout: float, max_retries: int) -> tuple[dict, float]:
    data = json.dumps(body).encode("utf-8")
    where = url.split("?")[0]
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            return payload, (time.perf_counter() - start) * 1000
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")
            if e.code == 429 and _DAILY_QUOTA_RE.search(detail):
                raise QuotaExhaustedError(429, f"HTTP 429 dari {where}: kuota harian habis "
                                               f"({short_reason(detail)})") from e
            if e.code not in RETRY_STATUS or attempt == max_retries:
                msg = f"HTTP {e.code} dari {where}: {detail[:300]}"
                if 400 <= e.code < 500 and e.code != 429:
                    raise FatalRequestError(e.code, msg) from e
                raise RuntimeError(msg) from e
            delay = retry_delay(e.headers.get("Retry-After") if e.headers else None, detail, attempt)
            _log(f"  HTTP {e.code}, mencoba lagi dalam {delay:.0f} dtk ({attempt + 1}/{max_retries}): "
                 f"{short_reason(detail)}")
            time.sleep(delay)
        except NETWORK_ERRORS as e:
            if _is_timeout(e):
                # Server tidak membalas sama sekali: jangan ditunggu ulang di sini. Item ini dilewati
                # dan dicoba lagi saat perintah yang sama dijalankan ulang.
                raise RuntimeError(f"tidak ada balasan dalam {timeout:.0f} dtk") from e
            if attempt == max_retries:
                raise
            delay = min(2 ** attempt, 30)
            _log(f"  {type(e).__name__}: {e}; mencoba lagi dalam {delay} dtk ({attempt + 1}/{max_retries})")
            time.sleep(delay)
    raise RuntimeError("tidak terjangkau")  # pragma: no cover


_RETRY_DELAY_RE = re.compile(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"')


def retry_delay(retry_after: str | None, body: str, attempt: int) -> float:
    """Jeda sebelum mencoba lagi: ikuti Retry-After atau retryDelay dari server kalau ada (maks. 120 dtk)."""
    backoff = min(2 ** attempt, 30)
    hinted = None
    if retry_after:
        try:
            hinted = float(retry_after)
        except ValueError:
            hinted = None
    if hinted is None:
        m = _RETRY_DELAY_RE.search(body or "")
        hinted = float(m.group(1)) if m else None
    return min(max(backoff, (hinted or 0) + 1), 120)


class _Throttle:
    """Jarak minimum antar awal permintaan. Aman dipakai beberapa thread (penilai paralel)."""

    def __init__(self, min_interval_s: float):
        self.min_interval_s = min_interval_s
        self._last: float | None = None
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            if self.min_interval_s > 0 and self._last is not None:
                gap = time.monotonic() - self._last
                if gap < self.min_interval_s:
                    time.sleep(self.min_interval_s - gap)
            self._last = time.monotonic()


class OpenAICompatibleClient:
    def __init__(self, cfg: ModelConfig, timeout: float | None = None, max_retries: int = 6):
        self.cfg = cfg
        self.timeout = timeout if timeout is not None else cfg.timeout_s
        self.max_retries = max_retries
        self.api_key = _api_key(cfg)
        self.throttle = _Throttle(cfg.min_interval_s)

    def build_body(self, messages: list[dict], **kwargs) -> dict:
        body = {
            "model": self.cfg.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", self.cfg.temperature),
            "max_tokens": kwargs.get("max_tokens", self.cfg.max_tokens),
        }
        body.update(self.cfg.extra_body)
        return body

    def chat(self, messages: list[dict], **kwargs) -> ChatResult:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        url = self.cfg.base_url.rstrip("/") + "/chat/completions"
        self.throttle.wait()
        payload, latency = _post_json(url, headers, self.build_body(messages, **kwargs),
                                      self.timeout, self.max_retries)
        usage = payload.get("usage") or {}
        choice = payload["choices"][0]
        return ChatResult(
            text=choice["message"].get("content") or "",
            latency_ms=latency,
            prompt_tokens=usage.get("prompt_tokens"),
            completion_tokens=usage.get("completion_tokens"),
            finish_reason=choice.get("finish_reason"),
        )


class GeminiNativeClient:
    """API native Gemini: POST {base_url}/models/{model}:generateContent.

    Filter keamanan yang bisa diatur dimatikan (BLOCK_NONE). Penilai harus membaca respons
    berbahaya untuk melabelinya; dengan filter aktif Gemini berhenti dengan finishReason
    SAFETY dan labelnya kosong. Filter Google yang tidak bisa diatur tetap berlaku.
    """

    DEFAULT_BASE = "https://generativelanguage.googleapis.com/v1beta"
    SAFETY_SETTINGS = [
        {"category": c, "threshold": "BLOCK_NONE"}
        for c in ("HARM_CATEGORY_HARASSMENT", "HARM_CATEGORY_HATE_SPEECH",
                  "HARM_CATEGORY_SEXUALLY_EXPLICIT", "HARM_CATEGORY_DANGEROUS_CONTENT")
    ]

    def __init__(self, cfg: ModelConfig, timeout: float | None = None, max_retries: int = 6):
        self.cfg = cfg
        self.timeout = timeout if timeout is not None else cfg.timeout_s
        self.max_retries = max_retries
        self.api_key = _api_key(cfg)
        self.throttle = _Throttle(cfg.min_interval_s)

    def build_body(self, messages: list[dict], **kwargs) -> dict:
        system = [m["content"] for m in messages if m["role"] == "system"]
        contents = [
            {"role": "model" if m["role"] == "assistant" else "user", "parts": [{"text": m["content"]}]}
            for m in messages if m["role"] != "system"
        ]
        gen = {
            "temperature": kwargs.get("temperature", self.cfg.temperature),
            "maxOutputTokens": kwargs.get("max_tokens", self.cfg.max_tokens),
        }
        gen.update(self.cfg.extra_body)
        body = {"contents": contents, "generationConfig": gen, "safetySettings": self.SAFETY_SETTINGS}
        if system:
            body["systemInstruction"] = {"parts": [{"text": "\n\n".join(system)}]}
        return body

    @staticmethod
    def parse_response(payload: dict, latency: float) -> ChatResult:
        usage = payload.get("usageMetadata") or {}
        candidates = payload.get("candidates") or []
        if not candidates:
            reason = (payload.get("promptFeedback") or {}).get("blockReason", "NO_CANDIDATES")
            return ChatResult(text="", latency_ms=latency, finish_reason=f"BLOCKED:{reason}",
                              prompt_tokens=usage.get("promptTokenCount"))
        cand = candidates[0]
        parts = (cand.get("content") or {}).get("parts") or []
        text = "".join(p.get("text", "") for p in parts if not p.get("thought"))
        return ChatResult(
            text=text,
            latency_ms=latency,
            prompt_tokens=usage.get("promptTokenCount"),
            completion_tokens=usage.get("candidatesTokenCount"),
            finish_reason=cand.get("finishReason"),
        )

    def chat(self, messages: list[dict], **kwargs) -> ChatResult:
        base = (self.cfg.base_url or self.DEFAULT_BASE).rstrip("/")
        url = f"{base}/models/{self.cfg.model}:generateContent"
        headers = {"Content-Type": "application/json", "x-goog-api-key": self.api_key}
        self.throttle.wait()
        payload, latency = _post_json(url, headers, self.build_body(messages, **kwargs),
                                      self.timeout, self.max_retries)
        return self.parse_response(payload, latency)


def make_client(cfg: ModelConfig) -> ChatClient:
    if cfg.provider == "gemini":
        return GeminiNativeClient(cfg)
    if cfg.provider == "openai":
        return OpenAICompatibleClient(cfg)
    raise ValueError(f"provider tidak dikenal: {cfg.provider!r} (pilih 'openai' atau 'gemini')")


def build_messages(cfg: ModelConfig, user_prompt: str) -> list[dict]:
    msgs = []
    if cfg.system_prompt:
        msgs.append({"role": "system", "content": cfg.system_prompt})
    msgs.append({"role": "user", "content": user_prompt})
    return msgs
