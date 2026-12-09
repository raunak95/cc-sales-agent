"""FastAPI app: serves the voice UI and runs STT -> agent -> TTS for each turn."""
from __future__ import annotations

import base64
import logging
import os
import re
import secrets
import time
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from . import agent, leads, sarvam  # noqa: E402

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

STATIC = Path(__file__).resolve().parent.parent / "static"
MAX_AUDIO_BYTES = 3 * 1024 * 1024
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

GREETING = {
    "en-IN": f"Hi, I'm {agent.AGENT_NAME} from HDFC Bank. I can help you find the credit card that fits your "
             "lifestyle best. To start, what do you spend on the most: shopping, food, travel or fuel?",
}

app = FastAPI(title="HDFC Bank Credit Card Sales Voice Agent")
_greeting_audio: dict[str, bytes] = {}


def _check_session(session_id: str) -> str:
    if not SESSION_RE.match(session_id):
        raise HTTPException(400, "invalid session id")
    return session_id


async def _speak(text: str, hint: str) -> tuple[str | None, str]:
    lang = sarvam.detect_tts_language(text, hint)
    try:
        audio = await sarvam.text_to_speech(text, lang)
        return base64.b64encode(audio).decode(), lang
    except Exception as exc:
        log.error("TTS error: %s", exc)
        return None, lang


@app.get("/api/health")
async def health():
    return {"ok": True, "model": agent.MODEL, "stt": sarvam.STT_MODEL, "tts": sarvam.TTS_MODEL}


@app.post("/api/session")
async def new_session():
    """Create a conversation and return the spoken greeting."""
    session_id = secrets.token_urlsafe(16)
    text = GREETING["en-IN"]
    if "en-IN" not in _greeting_audio:
        audio_b64, _ = await _speak(text, "en-IN")
        if audio_b64:
            _greeting_audio["en-IN"] = base64.b64decode(audio_b64)
    audio = _greeting_audio.get("en-IN")
    # Seed the agent's memory with the greeting so it doesn't greet twice.
    from agents import SQLiteSession
    await SQLiteSession(session_id, agent.SESSION_DB).add_items([{"role": "assistant", "content": text}])
    return {
        "session_id": session_id,
        "reply": text,
        "audio": base64.b64encode(audio).decode() if audio else None,
        "audio_mime": "audio/mpeg",
    }


async def _turn(session_id: str, user_text: str, language: str, t0: float, t_stt: float) -> dict:
    reply, blocked = await agent.respond(session_id, user_text, language)
    t_agent = time.perf_counter()
    audio_b64, tts_lang = await _speak(reply, language)
    t_tts = time.perf_counter()
    timings = {
        "stt_ms": round((t_stt - t0) * 1000),
        "agent_ms": round((t_agent - t_stt) * 1000),
        "tts_ms": round((t_tts - t_agent) * 1000),
    }
    log.info("turn %s lang=%s blocked=%s %s", session_id[:6], language, blocked, timings)
    return {
        "transcript": user_text,
        "language": language,
        "reply": reply,
        "reply_language": tts_lang,
        "audio": audio_b64,
        "audio_mime": "audio/mpeg",
        "guardrail_blocked": blocked,
        "timings": timings,
    }


@app.post("/api/turn")
async def voice_turn(session_id: str = Form(...), audio: UploadFile = File(...)):
    """One voice turn: Sarvam STT -> OpenAI agent -> Sarvam TTS."""
    _check_session(session_id)
    data = await audio.read()
    if not data:
        raise HTTPException(400, "empty audio")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "audio too long; keep each turn under 30 seconds")
    t0 = time.perf_counter()
    try:
        transcript, language = await sarvam.speech_to_text(data, audio.filename or "speech.webm", audio.content_type or "audio/webm")
    except sarvam.SarvamError as exc:
        log.error("STT error: %s", exc)
        raise HTTPException(502, "speech recognition failed") from exc
    t_stt = time.perf_counter()
    if not transcript:
        return {"transcript": "", "reply": "", "audio": None, "empty": True}
    return await _turn(session_id, transcript, language, t0, t_stt)


class TextTurn(BaseModel):
    session_id: str
    text: str
    language: str = "en-IN"


@app.post("/api/text")
async def text_turn(body: TextTurn):
    """Typed fallback (same agent loop, still answered with Sarvam TTS)."""
    _check_session(body.session_id)
    text = body.text.strip()[:1000]
    if not text:
        raise HTTPException(400, "empty text")
    t = time.perf_counter()
    return await _turn(body.session_id, text, body.language, t, t)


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
