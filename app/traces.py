"""Call traces for the observability page.

One record per call (models, outcome, evaluation) and one per turn (transcript, reply, timings and spans: STT,
safety classifier, each LLM call with token usage, tool calls with arguments and results, TTS chunks).

Same backends as conversation memory (see storage.py): Redis when REDIS_URL is set, else SQLite in DATA_DIR.
Writes happen after a turn's audio has been sent, and failures are logged and swallowed, so tracing never slows
or breaks a call.
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
import sqlite3
import threading
import time

from . import models, storage

log = logging.getLogger("app.traces")
TTL = int(os.getenv("TRACE_TTL_SECONDS", str(30 * 24 * 3600)))
_PREFIX = "cardagent:obs"

# ----------------------------------------------------------------------------- backends
_lock = threading.Lock()
_db: sqlite3.Connection | None = None


def _sql() -> sqlite3.Connection:
    global _db
    if _db is None:
        _db = sqlite3.connect(str(storage.data_dir() / "traces.db"), check_same_thread=False)
        _db.execute("PRAGMA journal_mode=WAL")
        _db.execute("CREATE TABLE IF NOT EXISTS calls (id TEXT PRIMARY KEY, started_at REAL, data TEXT)")
        _db.execute("CREATE TABLE IF NOT EXISTS turns (call_id TEXT, idx INTEGER, data TEXT, PRIMARY KEY (call_id, idx))")
        _db.commit()
    return _db


_redis = None
_redis_loop = None


def _r():
    global _redis, _redis_loop
    import redis.asyncio as aioredis

    loop = asyncio.get_running_loop()
    if _redis is None or _redis_loop is not loop:
        _redis, _redis_loop = aioredis.from_url(storage.REDIS_URL, decode_responses=True), loop
    return _redis


async def _load_call(call_id: str) -> dict | None:
    if storage.REDIS_URL:
        raw = await _r().get(f"{_PREFIX}:call:{call_id}")
        return json.loads(raw) if raw else None

    def q():
        with _lock:
            row = _sql().execute("SELECT data FROM calls WHERE id=?", (call_id,)).fetchone()
        return json.loads(row[0]) if row else None
    return await asyncio.to_thread(q)


async def _save_call(call: dict) -> None:
    if storage.REDIS_URL:
        r = _r()
        await r.set(f"{_PREFIX}:call:{call['id']}", json.dumps(call, ensure_ascii=False), ex=TTL)
        await r.zadd(f"{_PREFIX}:calls", {call["id"]: call["started_at"]})
        await r.zremrangebyscore(f"{_PREFIX}:calls", 0, time.time() - TTL)
        return

    def w():
        with _lock:
            db = _sql()
            db.execute("INSERT OR REPLACE INTO calls (id, started_at, data) VALUES (?,?,?)",
                       (call["id"], call["started_at"], json.dumps(call, ensure_ascii=False)))
            db.commit()
    await asyncio.to_thread(w)


async def _append_turn(call_id: str, turn: dict) -> int:
    if storage.REDIS_URL:
        r = _r()
        key = f"{_PREFIX}:turns:{call_id}"
        n = await r.rpush(key, json.dumps(turn, ensure_ascii=False))
        await r.expire(key, TTL)
        return n - 1

    def w():
        with _lock:
            db = _sql()
            idx = db.execute("SELECT COALESCE(MAX(idx)+1, 0) FROM turns WHERE call_id=?", (call_id,)).fetchone()[0]
            db.execute("INSERT INTO turns (call_id, idx, data) VALUES (?,?,?)",
                       (call_id, idx, json.dumps({**turn, "idx": idx}, ensure_ascii=False)))
            db.commit()
            return idx
    return await asyncio.to_thread(w)


async def _load_turns(call_id: str) -> list[dict]:
    if storage.REDIS_URL:
        rows = await _r().lrange(f"{_PREFIX}:turns:{call_id}", 0, -1)
        return [{**json.loads(x), "idx": i} for i, x in enumerate(rows)]

    def q():
        with _lock:
            rows = _sql().execute("SELECT data FROM turns WHERE call_id=? ORDER BY idx", (call_id,)).fetchall()
        return [json.loads(r[0]) for r in rows]
    return await asyncio.to_thread(q)


async def _recent_ids(limit: int) -> list[str]:
    if storage.REDIS_URL:
        return await _r().zrevrange(f"{_PREFIX}:calls", 0, limit - 1)

    def q():
        with _lock:
            return [r[0] for r in _sql().execute("SELECT id FROM calls ORDER BY started_at DESC LIMIT ?", (limit,))]
    return await asyncio.to_thread(q)


# ----------------------------------------------------------------------------- latency breakdown
# The critical path of one turn, from the end of the caller's speech to the first audio of the reply. The steps
# follow each other, so they add up to the reply time. Calls from the retired HTTP pipeline ("http" transport) are
# mapped onto the same steps, and older turns are computed from what they recorded, so history is included.
LATENCY_STEPS = [
    ("end_of_turn", "End-of-turn wait"),          # silence + turn detection (LiveKit: includes transcription)
    ("stt_after_turn", "Transcription after the turn"),   # HTTP only: STT still running when the pause ended
    ("agent", "Agent to first words"),            # turn start until the first speakable text (or filler) reaches TTS
    ("tts", "First clip voiced"),                 # TTS of the first clip
    ("handoff", "Hand-off to playback"),          # decoding, queueing and sending the first audio
]


def latency(turn: dict) -> dict | None:
    """Per-step latency of one turn, or None if it didn't record enough (e.g. no audio was produced)."""
    tm = turn.get("timings") or {}
    spans = turn.get("spans") or []
    if tm.get("first_audio_ms") is None:
        return None
    transport = turn.get("transport") or tm.get("transport") or "http"
    voice = turn.get("input_mode") != "text"
    tts = sorted((sp for sp in spans if sp.get("kind") == "tts"), key=lambda sp: sp.get("start_ms") or 0)
    if transport == "livekit":
        stt_after = 0                            # transcription ran inside the end-of-turn wait
        # Newer turns are timed from the end of the caller's speech (clock "speech_end"), so the agent started
        # `pause` in; older ones from the start of the agent's turn.
        agent_at = (tm.get("pause_ms") or 0) if turn.get("clock") == "speech_end" else 0
        reply = tm["first_audio_ms"] - agent_at   # agent start -> first audio
    else:
        agent_at = tm.get("stt_ms") or 0         # the agent starts after STT on the request path (upload at turn end)
        stt_after = (tm.get("stt_wait_ms") or 0) if tm.get("stt_early_ms") is not None else agent_at
        reply = tm["first_audio_ms"] - agent_at
    agent = max(0, (tts[0].get("start_ms") or 0) - agent_at) if tts else (tm.get("agent_first_ms") or 0)
    tts_first = tts[0].get("dur_ms") or 0 if tts else 0
    agent = min(agent, reply)
    tts_first = min(tts_first, reply - agent)
    steps = {
        "end_of_turn": (tm.get("pause_ms") or 0) if voice else 0,
        "stt_after_turn": stt_after if voice else 0,
        "agent": agent,
        "tts": tts_first,
        "handoff": max(0, reply - agent - tts_first),
    }
    by_kind: dict[str, list[dict]] = {}
    for sp in spans:
        by_kind.setdefault(sp.get("kind"), []).append(sp)
    llm = by_kind.get("llm", [])
    tools = by_kind.get("tool", [])
    stt_dur = tm.get("stt_early_ms") if tm.get("stt_early_ms") is not None else tm.get("stt_ms")
    stats = {   # supporting work, partly in parallel with the critical path
        "stt": stt_dur if voice and stt_dur else None,
        "llm_first_words": tm.get("agent_first_ms"),
        "llm_first_token": llm[0].get("ttft_ms") if llm and llm[0].get("ttft_ms") is not None else None,
        "llm_calls": len(llm) or None,
        "tools": sum(sp.get("dur_ms") or 0 for sp in tools) if tools else None,
        "guardrail": by_kind["guardrail"][0].get("dur_ms") if by_kind.get("guardrail") else None,
        "tts_clip": round(sum(sp.get("dur_ms") or 0 for sp in tts) / len(tts)) if tts else None,
        "whole_reply": tm.get("total_ms"),
    }
    return {"transport": transport, "input": "voice" if voice else "typed", "lookup": bool(tools),
            "steps": steps, "total": sum(steps.values()), "stats": stats,
            # Newer turns time the first token from the request going out; older ones from OpenAI's first event.
            "ttft_from_request": bool(llm and llm[0].get("wait_ms") is not None),
            **usage(turn)}


def usage(turn: dict) -> dict:
    """Token totals and cost of a turn's sales-agent LLM calls. cost_usd is None if any call's model is unpriced.
    The safety check isn't counted: it stops at its one-word verdict, so OpenAI reports no usage for it
    (~250 input tokens a turn, a fraction of a cent per thousand turns)."""
    tok = {"input": 0, "cached": 0, "output": 0}
    cost: float | None = 0.0
    for sp in turn.get("spans") or []:
        if sp.get("kind") != "llm" or not sp.get("usage"):
            continue
        u = sp["usage"]
        for k in tok:
            tok[k] += u.get(k) or 0
        c = models.llm_cost(sp.get("name"), u.get("input") or 0, u.get("cached") or 0, u.get("output") or 0)
        cost = None if c is None or cost is None else cost + c
    return {"tokens": tok, "cost_usd": cost}


async def latency_rows(limit: int = 200) -> list[dict]:
    """The latency breakdown of every turn in the most recent `limit` calls, newest call first."""
    ids = await _recent_ids(limit)
    turn_lists = await asyncio.gather(*(_load_turns(i) for i in ids))
    rows = []
    for cid, turns in zip(ids, turn_lists):
        for t in turns:
            lat = latency(t)
            if lat:
                rows.append({"call_id": cid, "ts": t.get("ts"), **lat})
    return rows


# ----------------------------------------------------------------------------- public API
_OUTCOME_RANK = {"application": 3, "callback": 2, "blocked": 1, None: 0}


async def start_call(call_id: str, **meta) -> None:
    try:
        now = time.time()
        await _save_call({"id": call_id, "started_at": now, "updated_at": now, "ended_at": None, "turns": 0,
                          "user_turns": 0, "outcome": None, "leads": [], "first_audio_ms": [], "models_used": [],
                          "eval_status": "none", "eval": None, **meta})
    except Exception:
        log.exception("trace start_call failed")


async def add_turn(call_id: str, turn: dict) -> None:
    """Store one turn and roll its facts (outcome, leads, latency, models) into the call summary."""
    try:
        turn = {"ts": time.time(), **turn}
        await _append_turn(call_id, turn)
        call = await _load_call(call_id) or {"id": call_id, "started_at": turn["ts"], "turns": 0, "user_turns": 0,
                                             "outcome": None, "leads": [], "first_audio_ms": [], "models_used": [],
                                             "eval_status": "none", "eval": None, "ended_at": None}
        call["turns"] += 1
        call["user_turns"] += 1 if turn.get("user_text") else 0
        call["updated_at"] = turn["ts"]
        if turn.get("language"):
            call["language"] = turn["language"]
        fa = (turn.get("timings") or {}).get("first_audio_ms")
        if fa is not None:
            call["first_audio_ms"] = (call.get("first_audio_ms") or [])[-200:] + [fa]
        models = turn.get("models") or {}
        sig = "|".join(models.get(k, "") for k in ("stt", "llm", "tts"))
        if sig and sig not in call.get("models_used", []):
            call.setdefault("models_used", []).append(sig)
        call["models"] = models or call.get("models")
        outcome = call.get("outcome")
        for span in turn.get("spans", []):
            if span.get("kind") == "tool" and span.get("name") in ("start_application", "schedule_callback"):
                try:
                    res = json.loads(span.get("output") or "{}")
                except ValueError:
                    res = {}
                if res.get("reference"):
                    kind = "application" if span["name"] == "start_application" else "callback"
                    call.setdefault("leads", []).append({"type": kind, "reference": res["reference"]})
                    outcome = kind if _OUTCOME_RANK[kind] > _OUTCOME_RANK.get(outcome, 0) else outcome
        if turn.get("blocked") and not outcome:
            outcome = "blocked"
        call["outcome"] = outcome
        await _save_call(call)
    except Exception:
        log.exception("trace add_turn failed")


async def update_call(call_id: str, **fields) -> dict | None:
    call = await _load_call(call_id)
    if call is None:
        return None
    call.update(fields)
    await _save_call(call)
    return call


async def get_call(call_id: str) -> dict | None:
    call = await _load_call(call_id)
    if call is None:
        return None
    turns = await _load_turns(call_id)
    for t in turns:
        t["latency"] = latency(t)
    return {**call, "turn_list": turns}


async def list_calls(limit: int = 200) -> list[dict]:
    ids = await _recent_ids(limit)
    calls = await asyncio.gather(*(_load_call(i) for i in ids))
    out = []
    for c in calls:
        if not c:
            continue
        ev = c.get("eval") or {}
        out.append({k: c.get(k) for k in ("id", "started_at", "updated_at", "ended_at", "turns", "user_turns",
                                          "outcome", "leads", "agent_name", "voice", "language", "models",
                                          "eval_status", "first_audio_ms")}
                   | {"score": ev.get("overall_score"), "eval_outcome": ev.get("outcome"),
                      "lead_temperature": ev.get("lead_temperature"),
                      "conversion_likelihood": ev.get("conversion_likelihood"), "summary": ev.get("summary")})
    return out
