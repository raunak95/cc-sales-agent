"""Sarvam AI speech-to-text (Saaras) and text-to-speech (Bulbul) clients."""
from __future__ import annotations

import asyncio
import base64
import os
import re

import httpx

API = "https://api.sarvam.ai"
STT_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v4")
TTS_MODEL = os.getenv("SARVAM_TTS_MODEL", "bulbul:v3")
TTS_SPEAKER = os.getenv("SARVAM_TTS_SPEAKER", "priya")
TTS_PACE = float(os.getenv("SARVAM_TTS_PACE", "1.05"))
TTS_LANGS = {"bn-IN", "en-IN", "gu-IN", "hi-IN", "kn-IN", "ml-IN", "mr-IN", "od-IN", "pa-IN", "ta-IN", "te-IN"}

_client: httpx.AsyncClient | None = None


class SarvamError(RuntimeError):
    pass


def _headers() -> dict:
    key = os.getenv("SARVAM_API_KEY")
    if not key:
        raise SarvamError("SARVAM_API_KEY is not set")
    return {"api-subscription-key": key}


def client() -> httpx.AsyncClient:
    global _client
    if _client is None:
        _client = httpx.AsyncClient(base_url=API, timeout=httpx.Timeout(30.0, connect=10.0))
    return _client


STT_MIME_TYPES = {
    "audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav", "audio/wave", "audio/aac", "audio/aiff",
    "audio/ogg", "audio/opus", "audio/flac", "audio/mp4", "audio/x-m4a", "audio/amr", "audio/webm", "video/webm",
}


def _stt_mime(content_type: str | None) -> str:
    """Sarvam matches the MIME type exactly, so drop codec parameters like ';codecs=opus'."""
    base = (content_type or "").split(";")[0].strip().lower()
    return base if base in STT_MIME_TYPES else "application/octet-stream"


async def speech_to_text(audio: bytes, filename: str, content_type: str) -> tuple[str, str]:
    """Transcribe audio (webm/ogg/wav/mp3... under 30 s). Returns (transcript, language_code)."""
    resp = await client().post(
        "/speech-to-text",
        headers=_headers(),
        files={"file": (filename, audio, _stt_mime(content_type))},
        data={"model": STT_MODEL, "mode": "transcribe", "language_code": "unknown"},
    )
    if resp.status_code != 200:
        raise SarvamError(f"STT failed ({resp.status_code}): {resp.text[:1000]}")
    body = resp.json()
    return (body.get("transcript") or "").strip(), body.get("language_code") or "en-IN"


# Unicode script ranges -> TTS language, so the voice matches the language the agent replied in.
_SCRIPTS = [
    (r"[ऀ-ॿ]", "hi-IN"), (r"[ঀ-৿]", "bn-IN"), (r"[਀-੿]", "pa-IN"),
    (r"[઀-૿]", "gu-IN"), (r"[଀-୿]", "od-IN"), (r"[஀-௿]", "ta-IN"),
    (r"[ఀ-౿]", "te-IN"), (r"[ಀ-೿]", "kn-IN"), (r"[ഀ-ൿ]", "ml-IN"),
]


def detect_tts_language(text: str, hint: str = "en-IN") -> str:
    counts = {lang: len(re.findall(rx, text)) for rx, lang in _SCRIPTS}
    lang, n = max(counts.items(), key=lambda kv: kv[1])
    if n > 3:
        # Devanagari is shared by Hindi and Marathi: trust the STT hint when it says Marathi.
        return "mr-IN" if lang == "hi-IN" and hint == "mr-IN" else lang
    return "en-IN"


def _chunks(text: str, limit: int = 1500) -> list[str]:
    if len(text) <= limit:
        return [text]
    parts, cur = [], ""
    for sent in re.split(r"(?<=[.!?।])\s+", text):
        if len(cur) + len(sent) + 1 > limit and cur:
            parts.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        parts.append(cur)
    return parts


async def _tts_one(text: str, language: str) -> bytes:
    resp = await client().post(
        "/text-to-speech",
        headers=_headers(),
        json={
            "text": text,
            "language_code": language,
            "model": TTS_MODEL,
            "speaker": TTS_SPEAKER,
            "pace": TTS_PACE,
            "speech_sample_rate": 24000,
            "enable_preprocessing": True,
            "output_audio_codec": "mp3",
        },
    )
    if resp.status_code != 200:
        raise SarvamError(f"TTS failed ({resp.status_code}): {resp.text[:300]}")
    return b"".join(base64.b64decode(a) for a in resp.json().get("audios", []))


async def text_to_speech(text: str, language: str) -> bytes:
    """Synthesize speech as MP3 bytes."""
    if language not in TTS_LANGS:
        language = "en-IN"
    parts = await asyncio.gather(*(_tts_one(c, language) for c in _chunks(text)))
    return b"".join(parts)
