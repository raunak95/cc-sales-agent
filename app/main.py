"""FastAPI app: serves the voice UI and runs STT -> agent -> TTS for each turn."""
from __future__ import annotations

import asyncio
import base64
import logging
import os
import re
import secrets
import time
from collections import OrderedDict
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from . import agent, leads, sarvam, storage  # noqa: E402

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

STATIC = Path(__file__).resolve().parent.parent / "static"
MAX_AUDIO_BYTES = 3 * 1024 * 1024
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

app = FastAPI(title="HDFC Bank Credit Card Sales Voice Agent")
_greeting_audio: dict[str, bytes] = {}
# Idempotency for client retries: (session_id, turn_id) -> in-flight or finished result.
_turns: "OrderedDict[tuple[str, str], asyncio.Future]" = OrderedDict()
_TURN_CACHE = 300


@app.middleware("http")
async def access_log(request: Request, call_next):
    """One line per API request, so a request that never arrives (or dies) is visible in the logs."""
    t = time.perf_counter()
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        log.info("%s %s -> %s in %dms (%s bytes in)", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - t) * 1000, request.headers.get("content-length", "0"))
    return response


async def _once(session_id: str, turn_id: str | None, work):
    """Run `work()` once per (session, turn_id); a retried request awaits or reuses the first result."""
    if not turn_id:
        return await work()
    key = (session_id, turn_id[:64])
    fut = _turns.get(key)
    if fut is not None:
        log.info("turn %s retry of %s: reusing result", session_id[:6], turn_id)
        return await asyncio.shield(fut)
    fut = asyncio.get_running_loop().create_future()
    _turns[key] = fut
    while len(_turns) > _TURN_CACHE:
        _turns.popitem(last=False)
    try:
        result = await work()
        fut.set_result(result)
        return result
    except BaseException as exc:
        _turns.pop(key, None)          # let a retry run it again
        if not fut.done():
            fut.set_exception(exc)
            fut.exception()            # mark retrieved
        raise


@app.exception_handler(Exception)
async def unhandled(request: Request, exc: Exception):
    """Log the traceback (visible in Vercel/Render logs) and return a short JSON reason to the UI."""
    log.exception("unhandled error on %s", request.url.path)
    return JSONResponse({"detail": f"server error: {type(exc).__name__}: {str(exc)[:160]}"}, status_code=500)


def _check_session(session_id: str) -> str:
    if not SESSION_RE.match(session_id):
        raise HTTPException(400, "invalid session id")
    return session_id


def _persona(voice: str | None) -> tuple[str, str, str]:
    """(voice_id, agent_name, gender) for a requested voice."""
    v = sarvam.resolve_voice(voice)
    return v, v.capitalize(), sarvam.VOICES[v]["gender"]


def _tts_language(text: str, declared: str | None, hint: str) -> str:
    """Trust the script actually written; use the agent's declared language to split Hindi vs Marathi (both Devanagari)."""
    lang = sarvam.detect_tts_language(text, declared or hint)
    if declared in ("hi-IN", "mr-IN") and lang in ("hi-IN", "mr-IN"):
        return declared
    return lang


async def _speak(text: str, hint: str, voice: str, tone: str, declared: str | None = None) -> tuple[str | None, str]:
    lang = _tts_language(text, declared, hint)
    try:
        audio = await sarvam.text_to_speech(text, lang, voice, tone)
        return base64.b64encode(audio).decode(), lang
    except Exception as exc:
        log.error("TTS error: %s", exc)
        return None, lang


@app.get("/api/health")
async def health():
    return {"ok": True, "model": agent.MODEL, "stt": sarvam.STT_MODEL, "tts": sarvam.TTS_MODEL,
            "storage": storage.backend()}


@app.get("/api/voices")
async def voices():
    return {"default": sarvam.DEFAULT_VOICE, "voices": sarvam.voice_options()}


class NewSession(BaseModel):
    voice: str | None = None


@app.post("/api/session")
async def new_session(body: NewSession | None = None):
    """Start a call: AI disclosure + introduction, spoken in the chosen voice."""
    voice, name, _ = _persona(body.voice if body else None)
    session_id = secrets.token_urlsafe(16)
    text = await agent.seed_greeting(session_id, name)
    if voice not in _greeting_audio:
        try:  # English disclosure + a Hindi line, each in its own language, joined into one clip
            parts = await asyncio.gather(*(sarvam.text_to_speech(t, lang, voice, "warm")
                                           for t, lang in agent.greeting_parts(name)))
            _greeting_audio[voice] = b"".join(parts)
        except Exception as exc:
            log.error("greeting TTS error: %s", exc)
    audio = _greeting_audio.get(voice)
    return {
        "session_id": session_id,
        "voice": voice,
        "agent_name": name,
        "reply": text,
        "tone": "warm",
        "audio": base64.b64encode(audio).decode() if audio else None,
        "audio_mime": "audio/mpeg",
    }


async def _turn(session_id: str, user_text: str, language: str, voice: str | None, interrupted: bool,
                heard_fraction: float | None, t0: float, t_stt: float) -> dict:
    voice, name, gender = _persona(voice)
    reply, blocked = await agent.respond(session_id, user_text, language, name, gender, interrupted, heard_fraction)
    t_agent = time.perf_counter()
    audio_b64, tts_lang = await _speak(reply.text, language, voice, reply.tone, reply.language)
    t_tts = time.perf_counter()
    timings = {
        "stt_ms": round((t_stt - t0) * 1000),
        "agent_ms": round((t_agent - t_stt) * 1000),
        "tts_ms": round((t_tts - t_agent) * 1000),
    }
    log.info("turn %s lang=%s voice=%s tone=%s interrupted=%s blocked=%s %s",
             session_id[:6], language, voice, reply.tone, interrupted, blocked, timings)
    return {
        "transcript": user_text,
        "language": language,
        "reply": reply.text,
        "tone": reply.tone,
        "reply_language": tts_lang,
        "audio": audio_b64,
        "audio_mime": "audio/mpeg",
        "guardrail_blocked": blocked,
        "timings": timings,
    }


@app.post("/api/turn")
async def voice_turn(
    session_id: str = Form(...),
    audio: UploadFile = File(...),
    voice: str | None = Form(None),
    interrupted: bool = Form(False),
    heard_fraction: float | None = Form(None),
    language: str | None = Form(None),
    turn_id: str | None = Form(None),
):
    """One voice turn: Sarvam STT -> OpenAI agent -> Sarvam TTS."""
    _check_session(session_id)
    data = await audio.read()
    if not data:
        raise HTTPException(400, "empty audio")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "audio too long; keep each turn under 30 seconds")
    if heard_fraction is not None:
        heard_fraction = min(1.0, max(0.0, heard_fraction))

    async def work():
        t0 = time.perf_counter()
        try:
            transcript, lang = await sarvam.speech_to_text(
                data, audio.filename or "speech.wav", audio.content_type or "audio/wav", language)
        except sarvam.SarvamError as exc:
            log.error("STT error: %s", exc)
            raise HTTPException(502, "speech recognition failed") from exc
        t_stt = time.perf_counter()
        if not transcript:
            return {"transcript": "", "reply": "", "audio": None, "empty": True}
        return await _turn(session_id, transcript, lang, voice, interrupted, heard_fraction, t0, t_stt)

    return await _once(session_id, turn_id, work)


class TextTurn(BaseModel):
    session_id: str
    text: str
    language: str = "en-IN"
    voice: str | None = None
    interrupted: bool = False
    heard_fraction: float | None = None
    turn_id: str | None = None


@app.post("/api/text")
async def text_turn(body: TextTurn):
    """Typed fallback (same agent loop, still answered with Sarvam TTS)."""
    _check_session(body.session_id)
    text = body.text.strip()[:1000]
    if not text:
        raise HTTPException(400, "empty text")
    t = time.perf_counter()
    hf = min(1.0, max(0.0, body.heard_fraction)) if body.heard_fraction is not None else None
    return await _once(body.session_id, body.turn_id,
                       lambda: _turn(body.session_id, text, body.language, body.voice, body.interrupted, hf, t, t))


@app.get("/api/leads")
async def get_leads(token: str):
    """Captured applications and callbacks (protected by ADMIN_TOKEN)."""
    admin = os.getenv("ADMIN_TOKEN")
    if not admin or not secrets.compare_digest(token, admin):
        raise HTTPException(403, "forbidden")
    return JSONResponse(leads.list_leads())


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
