"""Klien kecil untuk API chat, tanpa dependensi tambahan.

Dua jenis penyedia (`provider` di config):
- "openai" (default): API yang kompatibel dengan OpenAI (`/chat/completions`), misalnya
  Ollama, vLLM, NVIDIA NIM, OpenRouter, atau API komersial lain.
- "gemini": API native Gemini (`models/{model}:generateContent`, header `x-goog-api-key`).
  Dipakai karena key AI Studio format baru (diawali `AQ.`) sering ditolak di endpoint
  Gemini yang kompatibel dengan OpenAI.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Protocol

RETRY_STATUS = {429, 500, 502, 503, 504}


class FatalRequestError(RuntimeError):
    """Error 4xx selain 429: konfigurasi salah (model tidak ada, key salah), tidak ada gunanya diulang."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def hint_for(err: FatalRequestError) -> str:
    text = str(err).lower()
    if "api key" in text or "api_key" in text or err.status in (401, 403):
        return ("API key ditolak. Cek bahwa key disalin utuh tanpa spasi atau tanda baca tambahan, "
                "dan variabel lingkungan di `api_key_env` sudah diisi di terminal yang sama.")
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
    # Parameter tambahan khusus penyedia. Untuk "openai" digabung ke badan permintaan
    # (misalnya reasoning_effort); untuk "gemini" digabung ke generationConfig
    # (misalnya thinkingConfig, responseMimeType).
    extra_body: dict = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        return cls(**d)


def _api_key(cfg: ModelConfig) -> str:
    key = os.environ.get(cfg.api_key_env, "").strip() if cfg.api_key_env else ""
    if cfg.api_key_env and not key:
        raise RuntimeError(f"Variabel lingkungan {cfg.api_key_env} belum diisi")
    return key


def _post_json(url: str, headers: dict, body: dict, timeout: float, max_retries: int) -> tuple[dict, float]:
    data = json.dumps(body).encode("utf-8")
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                payload = json.loads(resp.read().decode("utf-8"))
            return payload, (time.perf_counter() - start) * 1000
        except urllib.error.HTTPError as e:
            if e.code not in RETRY_STATUS or attempt == max_retries:
                detail = e.read().decode("utf-8", "replace")[:300]
                msg = f"HTTP {e.code} dari {url.split('?')[0]}: {detail}"
                if 400 <= e.code < 500 and e.code != 429:
                    raise FatalRequestError(e.code, msg) from e
                raise RuntimeError(msg) from e
        except (urllib.error.URLError, TimeoutError):
            if attempt == max_retries:
                raise
        time.sleep(min(2 ** attempt, 30))
    raise RuntimeError("tidak terjangkau")  # pragma: no cover


class OpenAICompatibleClient:
    def __init__(self, cfg: ModelConfig, timeout: float = 120.0, max_retries: int = 5):
        self.cfg = cfg
        self.timeout = timeout
        self.max_retries = max_retries
        self.api_key = _api_key(cfg)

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

    def __init__(self, cfg: ModelConfig, timeout: float = 120.0, max_retries: int = 5):
        self.cfg = cfg
        self.timeout = timeout
        self.max_retries = max_retries
        self.api_key = _api_key(cfg)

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
