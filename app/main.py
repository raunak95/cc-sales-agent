"""FastAPI app: the call page, LiveKit call tokens, observability (/observe), leads, and the call evaluator. The
conversation itself runs in the LiveKit voice worker (app/voice_worker.py)."""
from __future__ import annotations

import json
import logging
import os
import re
import secrets
import time
from datetime import timedelta
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from fastapi import FastAPI, Header, HTTPException, Request  # noqa: E402
from fastapi.responses import FileResponse, JSONResponse  # noqa: E402
from fastapi.staticfiles import StaticFiles  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from . import agent, evaluator, leads, models, sarvam, storage, traces  # noqa: E402
from .voice import persona as _persona  # noqa: E402

logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("app")

STATIC = Path(__file__).resolve().parent.parent / "static"
SESSION_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

app = FastAPI(title="HDFC Bank Credit Card Sales Voice Agent")
@app.middleware("http")
async def access_log(request: Request, call_next):
    """One line per API request (time to response headers), so a request that never arrives is visible in logs."""
    t = time.perf_counter()
    response = await call_next(request)
    if request.url.path.startswith("/api/"):
        log.info("%s %s -> %s in %dms (%s bytes in)", request.method, request.url.path, response.status_code,
                 (time.perf_counter() - t) * 1000, request.headers.get("content-length", "0"))
    return response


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
