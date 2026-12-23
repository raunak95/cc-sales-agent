"""Model registry for the three model calls in a turn (speech-to-text, LLM, text-to-speech) and the OpenAI speech
clients. The UI lists these options; each request names the ones to use, so models can be switched mid-call.
"""
from __future__ import annotations

import asyncio
import logging
import os
import time

from agents import ModelSettings
from openai import AsyncOpenAI
from openai.types.shared import Reasoning

from . import sarvam, speech_text

# ----------------------------------------------------------------------------- LLM (sales agent)
DEFAULT_LLM = os.getenv("OPENAI_MODEL", "gpt-6-luna")
_DEFAULT_EFFORT = os.getenv("OPENAI_REASONING_EFFORT", "none")

# effort: the lowest reasoning effort the model accepts (fastest first word); None = not a reasoning model.
# verbosity: GPT-5 family only.
LLMS: dict[str, dict] = {
    "gpt-6-luna":    {"label": "GPT-6 Luna", "effort": "none", "verbosity": True},
    "gpt-5.6-luna":  {"label": "GPT-5.6 Luna", "effort": "none", "verbosity": True},
    "gpt-5.6-terra": {"label": "GPT-5.6 Terra", "effort": "none", "verbosity": True},
    "gpt-5.6-sol":   {"label": "GPT-5.6 Sol", "effort": "none", "verbosity": True},
    "gpt-5.5":       {"label": "GPT-5.5", "effort": "none", "verbosity": True},
    "gpt-5.4-mini":  {"label": "GPT-5.4 mini", "effort": "none", "verbosity": True},
    "gpt-5.4-nano":  {"label": "GPT-5.4 nano", "effort": "none", "verbosity": True},
    "gpt-5-mini":    {"label": "GPT-5 mini", "effort": "minimal", "verbosity": True},
    "gpt-4.1":       {"label": "GPT-4.1", "effort": None, "verbosity": False},
    "gpt-4.1-mini":  {"label": "GPT-4.1 mini", "effort": None, "verbosity": False},
}
if DEFAULT_LLM not in LLMS:
    LLMS = {DEFAULT_LLM: {"label": DEFAULT_LLM, "effort": _DEFAULT_EFFORT, "verbosity": DEFAULT_LLM.startswith("gpt-5")},
            **LLMS}
elif DEFAULT_LLM in LLMS and os.getenv("OPENAI_REASONING_EFFORT"):
    LLMS[DEFAULT_LLM] = {**LLMS[DEFAULT_LLM], "effort": _DEFAULT_EFFORT}


# USD per 1M tokens: (input, cached input, output). OpenAI's list prices, checked Dec 2026 on each model's page at
# developers.openai.com/docs/models (short-context rates). A model missing here has no cost shown; add it to price it.
PRICES: dict[str, tuple[float, float, float]] = {
    "gpt-6-luna": (0.10, 0.01, 0.50),
    "gpt-5.6-luna": (0.20, 0.02, 1.20),
}


def llm_cost(model: str | None, input_tokens: int, cached_tokens: int, output_tokens: int) -> float | None:
    """USD for one LLM call, or None if the model isn't priced. Cached tokens are part of input_tokens. `model` may
    carry a dated suffix (gpt-6-luna-2026-…), so the longest matching price key wins."""
    key = max((k for k in PRICES if (model or "").startswith(k)), key=len, default=None)
    if key is None:
        return None
    inp, cached, out = PRICES[key]
    return ((input_tokens - cached_tokens) * inp + cached_tokens * cached + output_tokens * out) / 1_000_000


def resolve_llm(model: str | None) -> str:
    return model if model in LLMS else DEFAULT_LLM


def llm_settings(model: str, effort: str | None = "auto", verbosity: str | None = "low") -> ModelSettings:
    spec = LLMS.get(model, {"effort": None, "verbosity": False})
    eff = spec["effort"] if effort == "auto" else effort
    kw = {}
    if spec["effort"] is not None and eff:
        kw["reasoning"] = Reasoning(effort=eff)
    if spec["verbosity"] and verbosity:
        kw["verbosity"] = verbosity
    return ModelSettings(**kw)


# ----------------------------------------------------------------------------- speech-to-text
STTS: dict[str, dict] = {
    f"sarvam/{sarvam.STT_MODEL}": {"label": f"Sarvam {sarvam.STT_MODEL.replace('saaras:', 'Saaras ')}", "provider": "sarvam"},
    "openai/gpt-transcribe":         {"label": "OpenAI gpt-transcribe", "provider": "openai"},
    "openai/gpt-4o-transcribe":      {"label": "OpenAI gpt-4o-transcribe", "provider": "openai"},
    "openai/gpt-4o-mini-transcribe": {"label": "OpenAI gpt-4o-mini-transcribe", "provider": "openai"},
    "openai/whisper-1":              {"label": "OpenAI Whisper", "provider": "openai"},
}
DEFAULT_STT = os.getenv("DEFAULT_STT", f"sarvam/{sarvam.STT_MODEL}")

# ----------------------------------------------------------------------------- text-to-speech
TTSS: dict[str, dict] = {
    f"sarvam/{sarvam.TTS_MODEL}": {"label": f"Sarvam {sarvam.TTS_MODEL.replace('bulbul:', 'Bulbul ')}", "provider": "sarvam"},
    "sarvam/bulbul:v3":         {"label": "Sarvam Bulbul v3", "provider": "sarvam"},
    "openai/gpt-4o-mini-tts":   {"label": "OpenAI gpt-4o-mini-tts", "provider": "openai"},
    "openai/tts-1":             {"label": "OpenAI tts-1", "provider": "openai"},
}
DEFAULT_TTS = os.getenv("DEFAULT_TTS", f"sarvam/{sarvam.TTS_MODEL}")


log = logging.getLogger("app")

# Provider fallback. If Sarvam fails (out of credits, auth, outage), the call switches to OpenAI speech instead of
# going silent, and Sarvam is skipped for FALLBACK_SECONDS so every turn doesn't pay for a failing round trip first.
FALLBACK_STT = os.getenv("FALLBACK_STT", "openai/gpt-transcribe")
FALLBACK_TTS = os.getenv("FALLBACK_TTS", "openai/gpt-4o-mini-tts")
FALLBACK_SECONDS = float(os.getenv("FALLBACK_SECONDS", "300"))
_down_until: dict[str, float] = {}


def _usable(model: str) -> bool:
    provider = model.split("/", 1)[0]
    if provider == "openai" and not os.getenv("OPENAI_API_KEY"):
        return False
    return _down_until.get(provider, 0) <= time.monotonic()


def _mark_down(model: str, exc: Exception) -> None:
    provider = model.split("/", 1)[0]
    _down_until[provider] = time.monotonic() + FALLBACK_SECONDS
    log.warning("%s failed (%s); using the fallback for %.0f s", provider, str(exc)[:160], FALLBACK_SECONDS)


def _fallback(model: str, fallback: str) -> str | None:
    return fallback if fallback != model and _usable(fallback) else None


def resolve_stt(model: str | None) -> str:
    m = model if model in STTS else (DEFAULT_STT if DEFAULT_STT in STTS else next(iter(STTS)))
    return m if _usable(m) else (_fallback(m, FALLBACK_STT) or m)


def resolve_tts(model: str | None) -> str:
    m = model if model in TTSS else (DEFAULT_TTS if DEFAULT_TTS in TTSS else next(iter(TTSS)))
    return m if _usable(m) else (_fallback(m, FALLBACK_TTS) or m)


def tts_fallback_active(model: str | None) -> bool:
    """True if the chosen (or default) TTS model's provider is down, so the backup voice is being used."""
    m = model if model in TTSS else (DEFAULT_TTS if DEFAULT_TTS in TTSS else next(iter(TTSS)))
    return not _usable(m) and bool(_fallback(m, FALLBACK_TTS))


def options() -> dict:
    def listing(reg):
        return [{"id": k, "label": v["label"]} for k, v in reg.items()]
    return {
        "stt": {"default": resolve_stt(None), "options": listing(STTS)},
        "llm": {"default": DEFAULT_LLM, "options": listing(LLMS)},
        "tts": {"default": resolve_tts(None), "options": listing(TTSS)},
    }


# ----------------------------------------------------------------------------- OpenAI speech
_oa: AsyncOpenAI | None = None
_oa_loop: asyncio.AbstractEventLoop | None = None


def openai_client() -> AsyncOpenAI:
    global _oa, _oa_loop
    loop = asyncio.get_running_loop()
    if _oa is None or _oa_loop is not loop:
        _oa, _oa_loop = AsyncOpenAI(timeout=30.0, max_retries=1), loop
    return _oa


# Vocabulary hint: card names are easy to mis-hear, and amounts are rupees (not dollars).
STT_PROMPT = ("HDFC Bank credit card call in India; amounts in rupees. Millennia, Regalia Gold, Infinia, Diners Club "
              "Black, MoneyBack Plus, Freedom, IndianOil, IRCTC, Swiggy, Tata Neu, PhonePe, PIXEL, Marriott Bonvoy, SmartBuy.")


async def speech_to_text(stt: str, audio: bytes, filename: str, content_type: str,
                         language: str | None = None) -> tuple[str, str]:
    """Returns (transcript, language_code) using the chosen STT model, or the fallback if its provider fails."""
    try:
        return await _stt_once(stt, audio, filename, content_type, language)
    except sarvam.SarvamError as exc:
        fb = _fallback(stt, FALLBACK_STT)
        if not fb:
            raise
        _mark_down(stt, exc)
        return await _stt_once(fb, audio, filename, content_type, language)


async def _stt_once(stt: str, audio: bytes, filename: str, content_type: str,
                    language: str | None = None) -> tuple[str, str]:
    provider, model = stt.split("/", 1)
    if provider == "sarvam":
        return await sarvam.speech_to_text(audio, filename, content_type, language)
    kw = {"prompt": STT_PROMPT}
    if language and language != "en-IN" and language in sarvam.STT_LANGS:
        kw["language"] = language.split("-")[0]
    try:
        r = await openai_client().audio.transcriptions.create(
            model=model, file=(filename, audio, (content_type or "audio/wav").split(";")[0]), **kw)
    except Exception as exc:
        raise sarvam.SarvamError(f"OpenAI STT failed ({model}): {exc}") from exc
    text = (r.text or "").strip()
    if text and text.rstrip(".") in STT_PROMPT:       # hallucinated prompt on near-silence
        text = ""
    return text, sarvam.detect_tts_language(text, language or "en-IN") if text else (language or "en-IN")


OPENAI_VOICES = {   # persona -> OpenAI voice (gpt-4o-mini-tts has marin/cedar; tts-1 has the older set)
    "gpt-4o-mini-tts": {"simran": "marin", "ishita": "coral", "shubh": "cedar"},
    "tts-1": {"simran": "nova", "ishita": "shimmer", "shubh": "onyx"},
}
TONE_STYLE = {
    "warm": "Warm, friendly and confident, with a gentle smile in the voice.",
    "neutral": "Calm, clear and matter-of-fact.",
    "excited": "Genuinely pleased and upbeat, but still professional and not over the top.",
    "empathetic": "Soft, reassuring and patient.",
    "serious": "Calm, firm and serious.",
}
LANG_NAMES = {"en-IN": "Indian English", "hi-IN": "Hindi", "bn-IN": "Bengali", "gu-IN": "Gujarati", "kn-IN": "Kannada",
              "ml-IN": "Malayalam", "mr-IN": "Marathi", "od-IN": "Odia", "pa-IN": "Punjabi", "ta-IN": "Tamil",
              "te-IN": "Telugu"}


async def text_to_speech(tts: str, text: str, language: str, voice: str, tone: str = "neutral") -> bytes:
    """MP3 bytes for `text` in the chosen TTS model, persona voice and tone, or the fallback if its provider fails."""
    text = speech_text.speakable(text, language)      # "10X" -> "ten X"; phone numbers stay digit by digit
    try:
        return await _tts_once(tts, text, language, voice, tone)
    except sarvam.SarvamError as exc:
        fb = _fallback(tts, FALLBACK_TTS)
        if not fb:
            raise
        _mark_down(tts, exc)
        return await _tts_once(fb, text, language, voice, tone)


async def _tts_once(tts: str, text: str, language: str, voice: str, tone: str) -> bytes:
    provider, model = tts.split("/", 1)
    if provider == "sarvam":
        return await sarvam.text_to_speech(text, language, voice, tone, model=model)
    voice = sarvam.resolve_voice(voice)
    kw = {}
    if model == "gpt-4o-mini-tts":
        gender = sarvam.VOICES[voice]["gender"]
        kw["instructions"] = (
            f"You are {voice.capitalize()}, a {gender} relationship manager at a bank in Mumbai, on a phone call. "
            f"Accent: a clear, educated Indian accent, as spoken by professionals in Mumbai or Delhi: Indian vowels, "
            f"syllable-timed rhythm and Indian intonation. Never an American or British accent. Language: "
            f"{LANG_NAMES.get(language, 'Indian English')}. Conversational, at a relaxed, brisk pace. Read rupee "
            f"amounts the Indian way (lakh, crore). {TONE_STYLE.get(tone, TONE_STYLE['neutral'])}")
    try:
        r = await openai_client().audio.speech.create(
            model=model, voice=OPENAI_VOICES[model][voice], input=text, response_format="mp3", **kw)
    except Exception as exc:
        raise sarvam.SarvamError(f"OpenAI TTS failed ({model}): {exc}") from exc
    return r.content
