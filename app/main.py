"""FastAPI app: serves the voice UI and runs STT -> agent -> TTS for each turn."""
from __future__ import annotations

import asyncio
import base64
import json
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
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse  # noqa: E402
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
# Each turn runs as a background job whose events are recorded, so the agent turn completes (and is saved to memory)
# even if the client disconnects, and a client retry with the same turn_id replays the events instead of re-running.
class TurnJob:
    def __init__(self) -> None:
        self.events: list[dict] = []
        self.done = False
        self.cond = asyncio.Condition()
        self.task: asyncio.Task | None = None

    async def emit(self, event: dict) -> None:
        async with self.cond:
            self.events.append(event)
            self.cond.notify_all()

    async def finish(self) -> None:
        async with self.cond:
            self.done = True
            self.cond.notify_all()

    async def follow(self):
        i = 0
        while True:
            async with self.cond:
                while i >= len(self.events) and not self.done:
                    await self.cond.wait()
                batch, finished = self.events[i:], self.done
            for ev in batch:
                yield (json.dumps(ev, ensure_ascii=False) + "\n").encode()
            i += len(batch)
            if finished and i >= len(self.events):
                return


_jobs: "OrderedDict[tuple[str, str], TurnJob]" = OrderedDict()
_JOB_CACHE = 300


@app.middleware("http")
async def access_log(request: Request, call_next):
    """One line per API request (time to response headers), so a request that never arrives is visible in logs."""
    t = time.perf_counter()
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        log.info("%s %s -> %s in %dms (%s bytes in)", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - t) * 1000, request.headers.get("content-length", "0"))
    return response


def _stream_job(session_id: str, turn_id: str | None, run) -> StreamingResponse:
    """Start `run(job)` once per (session, turn_id) and stream its events as NDJSON."""
    key = (session_id, (turn_id or secrets.token_hex(8))[:64])
    job = _jobs.get(key)
    if job is not None:
        log.info("turn %s retry of %s: replaying", session_id[:6], key[1])
    else:
        job = _jobs[key] = TurnJob()
        while len(_jobs) > _JOB_CACHE:
            _jobs.popitem(last=False)

        async def runner():
            try:
                await run(job)
            except Exception as exc:
                log.exception("turn %s failed", session_id[:6])
                detail = exc.detail if isinstance(exc, HTTPException) else f"server error: {type(exc).__name__}"
                await job.emit({"type": "error", "detail": detail})
                _jobs.pop(key, None)        # let a retry run it again
            finally:
                await job.finish()

        job.task = asyncio.create_task(runner())
    return StreamingResponse(job.follow(), media_type="application/x-ndjson",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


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


_SENTENCE_END = re.compile(r"[.!?।॥](?=\s)|[.!?।॥]$")
_FIRST_CUT = re.compile(r"[.!?।॥:;](?=\s)|[.!?।॥]$")


def _next_chunk(buf: str, first: bool) -> int:
    """Index to cut a speakable chunk from the streamed text, or 0 to wait for more.

    The first chunk is cut as early as a sentence (or long clause) ends, to start audio sooner; later chunks are
    whole sentences, merged up to ~220 chars so the voice keeps its flow.
    """
    min_len = 18 if first else 60
    cut = 0
    for m in (_FIRST_CUT if first else _SENTENCE_END).finditer(buf):
        end = m.end()
        if end >= min_len:
            cut = end
            if first or end >= 220:
                break
    if not cut and first and len(buf) > 90:          # long first sentence: cut at a clause boundary
        k = max(buf.rfind(", ", 0, 160), buf.rfind(" - ", 0, 160), buf.rfind("— ", 0, 160))
        cut = k + 1 if k > 40 else 0
    return cut


# Spoken while a tool call runs, so the caller isn't left in silence. Cached per voice and language.
FILLERS = {
    "en-IN": {"female": "One moment, let me check that.", "male": "One moment, let me check that."},
    "hi-IN": {"female": "एक सेकंड, मैं चेक करती हूँ।", "male": "एक सेकंड, मैं चेक करता हूँ।"},
}
_filler_cache: dict[tuple[str, str, str], bytes] = {}


async def _filler_audio(phrase: str, language: str, voice: str) -> bytes:
    key = (voice, language, phrase)
    if key not in _filler_cache:
        _filler_cache[key] = await sarvam.text_to_speech(phrase, language, voice, "neutral")
    return _filler_cache[key]


async def _run_turn(job: TurnJob, session_id: str, user_text: str, language: str, voice: str | None,
                    interrupted: bool, heard_fraction: float | None, t0: float, t_stt: float) -> None:
    """Agent text streams in; each finished chunk is synthesised at once (in parallel) and emitted in order."""
    voice, name, gender = _persona(voice)
    tone, lang = "warm", language
    buf, first = "", True
    tts_tasks: list[tuple[str, asyncio.Task]] = []
    t_first_audio = None
    gen = 0                      # bumped on retract: queued audio from the retracted reply is dropped

    def synth(chunk: str) -> None:
        chunk = chunk.strip()
        if chunk:
            tts_lang = _tts_language(chunk, lang, language)
            tts_tasks.append((chunk, asyncio.create_task(sarvam.text_to_speech(chunk, tts_lang, voice, tone))))

    async def emitter():
        nonlocal t_first_audio
        i, my_gen = 0, gen
        while True:
            if my_gen != gen:
                i, my_gen = 0, gen
            while i >= len(tts_tasks):
                if agent_done.is_set():
                    return
                await asyncio.sleep(0.01)
                if my_gen != gen:
                    i, my_gen = 0, gen
            chunk, task = tts_tasks[i]
            try:
                audio = await task
            except Exception as exc:
                if my_gen != gen:
                    continue
                log.error("TTS error: %s", exc)
                audio = None
            if my_gen != gen:
                continue
            await job.emit({"type": "audio", "seq": i, "text": chunk,
                            "audio": base64.b64encode(audio).decode() if audio else None})
            if audio and t_first_audio is None:
                t_first_audio = time.perf_counter()
            i += 1

    agent_done = asyncio.Event()
    emit_task = asyncio.create_task(emitter())
    final = None
    try:
        async for ev in agent.respond_stream(session_id, user_text, language, name, gender, interrupted, heard_fraction):
            if ev["type"] == "retract":
                gen += 1
                for _, task in tts_tasks:
                    task.cancel()
                tts_tasks.clear()
                buf, first = "", True
                await job.emit({"type": "retract"})
            elif ev["type"] == "filler":
                phrase = FILLERS.get(language, {}).get(gender)
                if phrase and not tts_tasks:
                    tts_tasks.append((phrase, asyncio.create_task(_filler_audio(phrase, language, voice))))
            elif ev["type"] == "start":
                tone, lang = ev["tone"], ev["language"]
                await job.emit({"type": "reply_start", "tone": tone, "language": lang})
            elif ev["type"] == "delta":
                await job.emit({"type": "text", "text": ev["text"]})
                buf += ev["text"]
                while (k := _next_chunk(buf, first)):
                    synth(buf[:k]); buf = buf[k:]; first = False
            elif ev["type"] == "final":
                final = ev
        synth(buf)
    finally:
        agent_done.set()
    t_agent = time.perf_counter()
    await emit_task
    t_end = time.perf_counter()
    reply = final["reply"]
    timings = {
        "stt_ms": round((t_stt - t0) * 1000),
        "agent_first_ms": final.get("first_ms"),
        "agent_ms": round((t_agent - t_stt) * 1000),
        "first_audio_ms": round(((t_first_audio or t_end) - t0) * 1000),
        "total_ms": round((t_end - t0) * 1000),
    }
    log.info("turn %s lang=%s voice=%s tone=%s interrupted=%s blocked=%s chunks=%d %s", session_id[:6], language,
             voice, reply.tone, interrupted, final["blocked"], len(tts_tasks), timings)
    await job.emit({"type": "done", "reply": reply.text, "tone": reply.tone, "reply_language": reply.language,
                    "guardrail_blocked": final["blocked"], "timings": timings})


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
    """One voice turn, streamed as NDJSON: transcript, reply text as it is written, audio chunk by chunk, done."""
    _check_session(session_id)
    data = await audio.read()
    if not data:
        raise HTTPException(400, "empty audio")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "audio too long; keep each turn under 30 seconds")
    if heard_fraction is not None:
        heard_fraction = min(1.0, max(0.0, heard_fraction))
    filename, ctype = audio.filename or "speech.wav", audio.content_type or "audio/wav"

    async def run(job: TurnJob):
        t0 = time.perf_counter()
        try:
            transcript, lang = await sarvam.speech_to_text(data, filename, ctype, language)
        except sarvam.SarvamError as exc:
            log.error("STT error: %s", exc)
            raise HTTPException(502, "speech recognition failed") from exc
        t_stt = time.perf_counter()
        if not transcript:
            await job.emit({"type": "empty"})
            return
        await job.emit({"type": "transcript", "transcript": transcript, "language": lang})
        await _run_turn(job, session_id, transcript, lang, voice, interrupted, heard_fraction, t0, t_stt)

    return _stream_job(session_id, turn_id, run)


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
    """Typed fallback: same streamed agent loop, still answered with Sarvam TTS."""
    _check_session(body.session_id)
    text = body.text.strip()[:1000]
    if not text:
        raise HTTPException(400, "empty text")
    hf = min(1.0, max(0.0, body.heard_fraction)) if body.heard_fraction is not None else None

    async def run(job: TurnJob):
        t = time.perf_counter()
        await _run_turn(job, body.session_id, text, body.language, body.voice, body.interrupted, hf, t, t)

    return _stream_job(body.session_id, body.turn_id, run)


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
