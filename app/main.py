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
from datetime import timedelta
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, File, Form, Header, HTTPException, Request, UploadFile  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from . import agent, evaluator, leads, models, sarvam, speech_text, storage, traces  # noqa: E402
from .voice import FILLERS, next_chunk as _next_chunk, persona as _persona, tts_language as _tts_language  # noqa: E402

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

STATIC = Path(__file__).resolve().parent.parent / "static"
MAX_AUDIO_BYTES = 3 * 1024 * 1024
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

app = FastAPI(title="HDFC Bank Credit Card Sales Voice Agent")
_greeting_audio: dict[tuple[str, str], bytes] = {}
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


@app.get("/api/health")
async def health():
    return {"ok": True, "llm": models.DEFAULT_LLM, "stt": models.resolve_stt(None), "tts": models.resolve_tts(None),
            "guardrail": agent.GUARDRAIL_MODEL, "evaluator": evaluator.EVAL_MODEL, "storage": storage.backend(),
            "livekit": _livekit_config() is not None}


@app.get("/api/models")
async def model_options():
    """Speech-to-text, LLM and text-to-speech models the UI can switch between."""
    return models.options()


@app.get("/api/voices")
async def voices():
    return {"default": sarvam.DEFAULT_VOICE, "voices": sarvam.voice_options()}


class NewSession(BaseModel):
    voice: str | None = None
    stt: str | None = None
    llm: str | None = None
    tts: str | None = None


@app.post("/api/session")
async def new_session(body: NewSession | None = None):
    """Start a call: introduction + language question, spoken in the chosen voice."""
    body = body or NewSession()
    voice, name, _ = _persona(body.voice)
    tts = models.resolve_tts(body.tts)
    session_id = secrets.token_urlsafe(16)
    text = await agent.seed_greeting(session_id, name)
    if (tts, voice) not in _greeting_audio:
        try:  # English introduction + a Hindi line, each in its own language, joined into one clip
            parts = await asyncio.gather(*(models.text_to_speech(tts, t, lang, voice, "warm")
                                           for t, lang in agent.greeting_parts(name)))
            _greeting_audio[(tts, voice)] = b"".join(parts)
        except Exception as exc:
            log.error("greeting TTS error: %s", exc)
    audio = _greeting_audio.get((tts, voice))
    await traces.start_call(session_id, voice=voice, agent_name=name, greeting=text,
                            models={"stt": models.resolve_stt(body.stt), "llm": models.resolve_llm(body.llm), "tts": tts})
    return {
        "session_id": session_id,
        "voice": voice,
        "agent_name": name,
        "reply": text,
        "tone": "warm",
        "audio": base64.b64encode(audio).decode() if audio else None,
        "tts_fallback": models.tts_fallback_active(body.tts),
        "audio_mime": "audio/mpeg",
    }


_filler_cache: dict[tuple[str, str, str, str], bytes] = {}


async def _filler_audio(tts: str, phrase: str, language: str, voice: str) -> bytes:
    key = (tts, voice, language, phrase)
    if key not in _filler_cache:
        _filler_cache[key] = await models.text_to_speech(tts, phrase, language, voice, "neutral")
    return _filler_cache[key]


class LiveKitCall(NewSession):
    pause: str | None = None      # short | normal | long: how long to wait before replying


def _livekit_config() -> tuple[str, str, str] | None:
    url, key, secret = os.getenv("LIVEKIT_URL"), os.getenv("LIVEKIT_API_KEY"), os.getenv("LIVEKIT_API_SECRET")
    return (os.getenv("LIVEKIT_PUBLIC_URL") or url, key, secret) if url and key and secret else None


@app.post("/api/livekit/session")
async def livekit_session(body: LiveKitCall | None = None):
    """Start a call over LiveKit: a room per call, a token for the caller, and our voice worker dispatched into it.

    The worker (app/voice_worker.py) speaks the greeting, so nothing is synthesised here."""
    from livekit import api   # optional dependency: only needed for LiveKit calls

    cfg = _livekit_config()
    if cfg is None:
        raise HTTPException(503, "LiveKit is not configured: set LIVEKIT_URL, LIVEKIT_API_KEY and LIVEKIT_API_SECRET")
    url, key, secret = cfg
    body = body or LiveKitCall()
    voice, name, _ = _persona(body.voice)
    session_id = secrets.token_urlsafe(16)
    chosen = {"stt": models.resolve_stt(body.stt), "llm": models.resolve_llm(body.llm), "tts": models.resolve_tts(body.tts)}
    await traces.start_call(session_id, voice=voice, agent_name=name, greeting=agent.greeting(name), models=chosen,
                            transport="livekit")
    meta = json.dumps({"voice": voice, "pause": body.pause or "normal", **chosen})
    token = (api.AccessToken(key, secret)
             .with_identity(f"caller-{session_id[:8]}").with_name("Caller").with_ttl(timedelta(hours=1))
             .with_grants(api.VideoGrants(room_join=True, room=session_id, can_publish=True, can_subscribe=True,
                                          can_publish_data=True))
             .with_room_config(api.RoomConfiguration(agents=[
                 api.RoomAgentDispatch(agent_name=os.getenv("LIVEKIT_AGENT_NAME", "card-agent"), metadata=meta)]))
             .to_jwt())
    return {"session_id": session_id, "url": url, "token": token, "voice": voice, "agent_name": name,
            "tts_fallback": models.tts_fallback_active(body.tts)}


class Prefs(BaseModel):
    """Models chosen in the UI for this turn (validated against the registry)."""
    stt: str | None = None
    llm: str | None = None
    tts: str | None = None

    def resolved(self) -> "Prefs":
        return Prefs(stt=models.resolve_stt(self.stt), llm=models.resolve_llm(self.llm), tts=models.resolve_tts(self.tts))


async def _run_turn(job: TurnJob, session_id: str, user_text: str, language: str, voice: str | None,
                    interrupted: bool, heard_fraction: float | None, t0: float, t_stt: float,
                    prefs: Prefs, stt_span: dict | None = None, client: dict | None = None,
                    requested_tts: str | None = None) -> None:
    """Agent text streams in; each finished chunk is synthesised at once (in parallel) and emitted in order."""
    voice, name, gender = _persona(voice)
    tts = prefs.tts
    tts_spans: list[dict] = []

    async def speak(text: str, lang_: str, tone_: str, filler: bool = False) -> bytes:
        s = time.perf_counter()
        err = None
        try:
            if filler:
                return await _filler_audio(tts, text, lang_, voice)
            return await models.text_to_speech(tts, text, lang_, voice, tone_)
        except Exception as exc:
            err = str(exc)[:300]
            raise
        finally:
            spoken = speech_text.speakable(text, lang_)
            tts_spans.append({"kind": "tts", "name": tts + (" (filler)" if filler else ""), "input": text,
                              "output": f"spoken as: {spoken}" if spoken != text else None,
                              "language": lang_, "tone": tone_, "start_ms": round((s - t0) * 1000),
                              "dur_ms": round((time.perf_counter() - s) * 1000), "error": err})
    tone, lang = "warm", language
    buf, first = "", True
    tts_tasks: list[tuple[str, asyncio.Task]] = []
    t_first_audio = None
    gen = 0                      # bumped on retract: queued audio from the retracted reply is dropped

    def synth(chunk: str) -> None:
        chunk = chunk.strip()
        if chunk:
            tts_lang = _tts_language(chunk, lang, language)
            tts_tasks.append((chunk, asyncio.create_task(speak(chunk, tts_lang, tone))))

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
        async for ev in agent.respond_stream(session_id, user_text, language, name, gender, interrupted, heard_fraction,
                                             model=prefs.llm, t_ref=t0):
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
                    tts_tasks.append((phrase, asyncio.create_task(speak(phrase, language, "neutral", filler=True))))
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
        **{k: v for k, v in (client or {}).items() if v is not None},   # browser-side: pause waited, early STT
    }
    log.info("turn %s lang=%s voice=%s tone=%s interrupted=%s blocked=%s chunks=%d %s", session_id[:6], language,
             voice, reply.tone, interrupted, final["blocked"], len(tts_tasks), timings)
    await job.emit({"type": "done", "reply": reply.text, "tone": reply.tone, "reply_language": reply.language,
                    "guardrail_blocked": final["blocked"], "timings": timings,
                    "tts_fallback": models.tts_fallback_active(requested_tts)})
    # Trace written after the client has everything it needs, so it never delays the caller.
    tr = final.get("trace") or {}
    spans = ([stt_span] if stt_span else []) + tr.get("spans", []) + tts_spans
    await traces.add_turn(session_id, {
        "user_text": user_text, "language": language, "input_mode": "voice" if stt_span else "text",
        "reply": reply.text, "tone": reply.tone, "reply_language": reply.language,
        "interrupted": interrupted, "heard_fraction": heard_fraction, "blocked": final["blocked"],
        "held_for_guardrail": tr.get("held_for_guardrail"), "retracted": tr.get("retracted"),
        "agent_input": tr.get("input"), "trace_id": tr.get("trace_id"), "timings": timings,
        "models": {"stt": prefs.stt if stt_span else "typed", "llm": prefs.llm, "tts": tts},
        "spans": sorted(spans, key=lambda s: s.get("start_ms", 0)),
    })


async def _read_audio(audio: UploadFile) -> tuple[bytes, str, str]:
    data = await audio.read()
    if not data:
        raise HTTPException(400, "empty audio")
    if len(data) > MAX_AUDIO_BYTES:
        raise HTTPException(413, "audio too long; keep each turn under 30 seconds")
    return data, audio.filename or "speech.wav", audio.content_type or "audio/wav"


@app.post("/api/stt")
async def transcribe(
    session_id: str = Form(...),
    audio: UploadFile = File(...),
    language: str | None = Form(None),
    stt: str | None = Form(None),
):
    """Transcribe only. The browser calls this early, during the customer's pause, so STT time is off the critical
    path: if they stay quiet, /api/turn gets the transcript; if they keep talking, the result is discarded."""
    _check_session(session_id)
    data, filename, ctype = await _read_audio(audio)
    model = models.resolve_stt(stt)
    t = time.perf_counter()
    try:
        transcript, lang = await models.speech_to_text(model, data, filename, ctype, language)
    except sarvam.SarvamError as exc:
        log.error("early STT error: %s", exc)
        raise HTTPException(502, "speech recognition failed") from exc
    return {"transcript": transcript, "language": lang, "stt_ms": round((time.perf_counter() - t) * 1000),
            "model": model}


@app.post("/api/turn")
async def voice_turn(
    session_id: str = Form(...),
    audio: UploadFile | None = File(None),
    transcript: str | None = Form(None),
    transcript_language: str | None = Form(None),
    stt_ms: int | None = Form(None),
    stt_wait_ms: int | None = Form(None),
    audio_kb: int | None = Form(None),
    pause_ms: int | None = Form(None),
    voice: str | None = Form(None),
    interrupted: bool = Form(False),
    heard_fraction: float | None = Form(None),
    language: str | None = Form(None),
    turn_id: str | None = Form(None),
    stt: str | None = Form(None),
    llm: str | None = Form(None),
    tts: str | None = Form(None),
):
    """One voice turn, streamed as NDJSON: transcript, reply text as it is written, audio chunk by chunk, done.

    Send either `audio` (transcribed here) or `transcript` (already transcribed by /api/stt during the pause)."""
    _check_session(session_id)
    early = (transcript or "").strip()[:1000]
    if not early and audio is None:
        raise HTTPException(400, "send audio or a transcript")
    data, filename, ctype = await _read_audio(audio) if not early else (b"", "", "")
    if heard_fraction is not None:
        heard_fraction = min(1.0, max(0.0, heard_fraction))
    prefs = Prefs(stt=stt, llm=llm, tts=tts).resolved()
    client = {"pause_ms": pause_ms}

    async def run(job: TurnJob):
        t0 = time.perf_counter()
        if early:
            text, lang = early, transcript_language or language or "en-IN"
            client.update(stt_early_ms=stt_ms, stt_wait_ms=stt_wait_ms)
            stt_span = {"kind": "stt", "name": prefs.stt + " (early, during pause)", "start_ms": 0, "dur_ms": 0,
                        "input": f"{audio_kb or '?'} KB audio, language hint {language or 'auto'}; transcribed in "
                                 f"{stt_ms} ms while the customer paused, {stt_wait_ms or 0} ms of it after the pause",
                        "output": f"{text} [{lang}]"}
        else:
            try:
                text, lang = await models.speech_to_text(prefs.stt, data, filename, ctype, language)
            except sarvam.SarvamError as exc:
                log.error("STT error: %s", exc)
                raise HTTPException(502, "speech recognition failed") from exc
            stt_span = {"kind": "stt", "name": prefs.stt, "start_ms": 0,
                        "dur_ms": round((time.perf_counter() - t0) * 1000),
                        "input": f"{len(data) // 1024} KB {ctype}, language hint {language or 'auto'}"}
            if not text:
                await job.emit({"type": "empty"})
                return
            stt_span["output"] = f"{text} [{lang}]"
        t_stt = time.perf_counter()
        await job.emit({"type": "transcript", "transcript": text, "language": lang})
        await _run_turn(job, session_id, text, lang, voice, interrupted, heard_fraction, t0, t_stt, prefs, stt_span,
                        client=client, requested_tts=tts)

    return _stream_job(session_id, turn_id, run)


class TextTurn(BaseModel):
    session_id: str
    text: str
    language: str = "en-IN"
    voice: str | None = None
    interrupted: bool = False
    heard_fraction: float | None = None
    turn_id: str | None = None
    llm: str | None = None
    tts: str | None = None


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
        await _run_turn(job, body.session_id, text, body.language, body.voice, body.interrupted, hf, t, t,
                        Prefs(llm=body.llm, tts=body.tts).resolved(), requested_tts=body.tts)

    return _stream_job(body.session_id, body.turn_id, run)


@app.get("/api/leads")
async def get_leads(token: str):
    """Captured applications and callbacks (protected by ADMIN_TOKEN)."""
    admin = os.getenv("ADMIN_TOKEN")
    if not admin or not secrets.compare_digest(token, admin):
        raise HTTPException(403, "forbidden")
    return JSONResponse(leads.list_leads())


class EndCall(BaseModel):
    session_id: str


@app.post("/api/session/end")
async def end_call(body: EndCall):
    """Mark the call ended and grade it. The caller doesn't wait for this (fire-and-forget from the UI), so the
    evaluation never competes with a live call; it runs inside this request so it also completes on serverless."""
    _check_session(body.session_id)
    call = await traces.update_call(body.session_id, ended_at=time.time())
    if call is None or not call.get("turns"):
        return {"ok": True, "evaluated": False}
    result = await evaluator.evaluate(body.session_id)
    return {"ok": True, "evaluated": bool(result and result.get("eval_status") == "done")}


# ----------------------------------------------------------------------------- observability (admin only)
def _admin(token: str | None) -> None:
    admin = os.getenv("ADMIN_TOKEN")
    if not admin:
        raise HTTPException(503, "set ADMIN_TOKEN on the server to use the observability page")
    if not token or not secrets.compare_digest(token, admin):
        raise HTTPException(403, "wrong admin token")


@app.get("/api/obs/calls")
async def obs_calls(x_admin_token: str | None = Header(None), limit: int = 200):
    _admin(x_admin_token)
    return {"calls": await traces.list_calls(min(max(limit, 1), 500)), "storage": storage.backend(),
            "models": models.options(), "evaluator": evaluator.EVAL_MODEL,
            "criteria": [{"key": k, "label": label} for k, label, _ in evaluator.CRITERIA]}


@app.get("/api/obs/calls/{call_id}")
async def obs_call(call_id: str, x_admin_token: str | None = Header(None)):
    _admin(x_admin_token)
    call = await traces.get_call(_check_session(call_id))
    if call is None:
        raise HTTPException(404, "no trace for this call")
    return call


@app.get("/api/obs/latency")
async def obs_latency(x_admin_token: str | None = Header(None), limit: int = 200):
    """Per-step latency of every turn in the recent calls; the page averages it by transport, input and lookups."""
    _admin(x_admin_token)
    return {"steps": [{"key": k, "label": label} for k, label in traces.LATENCY_STEPS],
            "turns": await traces.latency_rows(max(1, min(limit, 500)))}


class EvalRequest(BaseModel):
    model: str | None = None


@app.post("/api/obs/calls/{call_id}/evaluate")
async def obs_evaluate(call_id: str, body: EvalRequest | None = None, x_admin_token: str | None = Header(None)):
    _admin(x_admin_token)
    call = await evaluator.evaluate(_check_session(call_id), model=body.model if body else None, force=True)
    if call is None:
        raise HTTPException(404, "no trace for this call")
    return call


@app.get("/api/obs/prompt")
async def obs_prompt(x_admin_token: str | None = Header(None)):
    _admin(x_admin_token)
    return {"system_prompt": agent.system_prompt_preview()}


@app.get("/")
async def index():
    return FileResponse(STATIC / "index.html")


@app.get("/observe")
async def observe():
    return FileResponse(STATIC / "observe.html")


app.mount("/static", StaticFiles(directory=STATIC), name="static")
