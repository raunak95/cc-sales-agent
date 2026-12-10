"""Sarvam AI speech-to-text (Saaras) and text-to-speech (Bulbul) clients."""
from __future__ import annotations

import asyncio
import base64
import os
import re

import httpx

API = "https://api.sarvam.ai"
STT_MODEL = os.getenv("SARVAM_STT_MODEL", "saaras:v4")
TTS_MODEL = os.getenv("SARVAM_TTS_MODEL", "bulbul:v4-flash")      # expressive, low-latency tier for voice agents
TTS_FALLBACK_MODEL = "bulbul:v3"                                     # other languages + safety net
DEFAULT_VOICE = os.getenv("SARVAM_DEFAULT_VOICE", "simran")
TTS_PACE_SCALE = float(os.getenv("SARVAM_TTS_PACE_SCALE", "1.0"))   # global speed multiplier
TTS_LANGS = {"bn-IN", "en-IN", "gu-IN", "hi-IN", "kn-IN", "ml-IN", "mr-IN", "od-IN", "pa-IN", "ta-IN", "te-IN"}

_client: httpx.AsyncClient | None = None
_client_loop: asyncio.AbstractEventLoop | None = None


class SarvamError(RuntimeError):
    pass


def _headers() -> dict:
    key = os.getenv("SARVAM_API_KEY")
    if not key:
        raise SarvamError("SARVAM_API_KEY is not set")
    return {"api-subscription-key": key}


def client() -> httpx.AsyncClient:
    """Shared connection pool, rebuilt if the event loop changed (serverless runtimes may use a new loop)."""
    global _client, _client_loop
    loop = asyncio.get_running_loop()
    if _client is None or _client_loop is not loop or _client.is_closed:
        _client = httpx.AsyncClient(base_url=API, timeout=httpx.Timeout(30.0, connect=10.0))
        _client_loop = loop
    return _client


STT_MIME_TYPES = {
    "audio/mpeg", "audio/mp3", "audio/wav", "audio/x-wav", "audio/wave", "audio/aac", "audio/aiff",
    "audio/ogg", "audio/opus", "audio/flac", "audio/mp4", "audio/x-m4a", "audio/amr", "audio/webm", "video/webm",
}


def _stt_mime(content_type: str | None) -> str:
    """Sarvam matches the MIME type exactly, so drop codec parameters like ';codecs=opus'."""
    base = (content_type or "").split(";")[0].strip().lower()
    return base if base in STT_MIME_TYPES else "application/octet-stream"


STT_LANGS = TTS_LANGS | {"as-IN", "ur-IN", "ne-IN"}


async def speech_to_text(audio: bytes, filename: str, content_type: str,
                         language: str | None = None) -> tuple[str, str]:
    """Transcribe audio (webm/ogg/wav/mp3... under 30 s). Returns (transcript, language_code).

    `language` is the call's chosen language once known (better accuracy on short answers like a city name);
    otherwise Sarvam auto-detects.
    """
    resp = await client().post(
        "/speech-to-text",
        headers=_headers(),
        files={"file": (filename, audio, _stt_mime(content_type))},
        data={"model": STT_MODEL, "mode": "transcribe",
              "language_code": language if language in STT_LANGS else "unknown"},
    )
    if resp.status_code != 200:
        raise SarvamError(f"STT failed ({resp.status_code}): {resp.text[:1000]}")
    body = resp.json()
    return (body.get("transcript") or "").strip(), body.get("language_code") or language or "en-IN"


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


# ----------------------------------------------------------------------------- voices & tone
# Bulbul has no emotion tags or SSML. Expressiveness comes from (a) bulbul:v4-flash personas, whose ID encodes a
# delivery style (<name>_<lang>_<style>), and (b) prosody: pace, pitch, loudness and temperature.
# Each voice keeps the same speaker name across tones so the caller hears one person whose energy changes.
TONES = ("excited", "warm", "empathetic", "neutral", "serious")

VOICES: dict[str, dict] = {
    "simran": {
        "label": "Simran (female, warm)", "gender": "female", "v3": "simran",
        "en-IN": {"excited": "simran_en_sales", "warm": "simran_en_conversation", "empathetic": "simran_en_customer",
                  "neutral": "simran_en_conversation", "serious": "simran_en_customer"},
        "hi-IN": {"excited": "simran_hi_sales", "warm": "simran_hi_conversation", "empathetic": "simran_hi_conversation",
                  "neutral": "simran_hi_assistant", "serious": "simran_hi_assistant"},
    },
    "ishita": {
        "label": "Ishita (female, friendly)", "gender": "female", "v3": "ishita",
        "en-IN": {"excited": "ishita_enhi_customer_expressive", "warm": "ishita_enhi_customer_expressive", "empathetic": "ishita_en_customer",
                  "neutral": "ishita_en_customer", "serious": "ishita_en_customer"},
        "hi-IN": {"excited": "ishita_hi_ads_informal", "warm": "ishita_hi_banking", "empathetic": "ishita_hi_banking",
                  "neutral": "ishita_hi_banking", "serious": "ishita_hi_banking"},
    },
    "shubh": {
        "label": "Shubh (male, confident)", "gender": "male", "v3": "shubh",
        "en-IN": {"excited": "shubh_enhi_banking", "warm": "shubh_enhi_banking", "empathetic": "shubh_en_narration_gentle",
                  "neutral": "shubh_enhi_banking", "serious": "shubh_en_narration"},
        "hi-IN": {"excited": "shubh_hi_ecomm", "warm": "shubh_hi_ecomm", "empathetic": "shubh_hi_customer",
                  "neutral": "shubh_hi_customer", "serious": "shubh_hi_customer"},
    },
}

# Prosody per tone (Sarvam ranges: pace 0.5-2, pitch -0.5..0.5, loudness 0.1-2.5, temperature 0.01-1).
PROSODY: dict[str, dict] = {
    "excited":    {"pace": 1.05, "pitch": 0.02,  "loudness": 1.05, "temperature": 0.65},
    "warm":       {"pace": 1.02, "pitch": 0.01,  "loudness": 1.00, "temperature": 0.60},
    "empathetic": {"pace": 0.95, "pitch": -0.03, "loudness": 1.00, "temperature": 0.60},
    "neutral":    {"pace": 1.04, "pitch": 0.0,   "loudness": 1.00, "temperature": 0.60},
    "serious":    {"pace": 0.97, "pitch": -0.04, "loudness": 1.00, "temperature": 0.45},
}


def voice_options() -> list[dict]:
    return [{"id": k, "label": v["label"], "name": k.capitalize()} for k, v in VOICES.items()]


def resolve_voice(voice: str | None) -> str:
    return voice if voice in VOICES else DEFAULT_VOICE


def pick_speaker(voice: str, language: str, tone: str, model: str | None = None) -> tuple[str, str]:
    """Return (model, speaker) for a voice/language/tone. v4-flash personas exist for en/hi; else use v3."""
    profile = VOICES[resolve_voice(voice)]
    tone = tone if tone in TONES else "neutral"
    model = model or TTS_MODEL
    if model.startswith("bulbul:v4") and language in profile:
        return model, profile[language][tone]
    return TTS_FALLBACK_MODEL, profile["v3"]


async def _tts_one(text: str, language: str, model: str, speaker: str, tone: str) -> bytes:
    p = PROSODY.get(tone, PROSODY["neutral"])
    resp = await client().post(
        "/text-to-speech",
        headers=_headers(),
        json={
            "text": text,
            "language_code": language,
            "model": model,
            "speaker": speaker,
            "pace": round(min(2.0, max(0.5, p["pace"] * TTS_PACE_SCALE)), 2),
            "pitch": p["pitch"],
            "loudness": p["loudness"],
            "temperature": p["temperature"],
            "speech_sample_rate": 24000,
            "enable_preprocessing": True,
            "output_audio_codec": "mp3",
        },
    )
    if resp.status_code != 200:
        raise SarvamError(f"TTS failed ({resp.status_code}, {model}/{speaker}): {resp.text[:300]}")
    return b"".join(base64.b64decode(a) for a in resp.json().get("audios", []))


async def text_to_speech(text: str, language: str, voice: str = DEFAULT_VOICE, tone: str = "neutral",
                         model: str | None = None) -> bytes:
    """Synthesize speech as MP3 bytes in the given voice and tone; falls back to bulbul:v3 on error."""
    if language not in TTS_LANGS:
        language = "en-IN"
    voice = resolve_voice(voice)
    model, speaker = pick_speaker(voice, language, tone, model)
    chunks = _chunks(text)
    try:
        parts = await asyncio.gather(*(_tts_one(c, language, model, speaker, tone) for c in chunks))
    except SarvamError:
        if model == TTS_FALLBACK_MODEL:
            raise
        fb = VOICES[voice]["v3"]
        parts = await asyncio.gather(*(_tts_one(c, language, TTS_FALLBACK_MODEL, fb, tone) for c in chunks))
    return b"".join(parts)
