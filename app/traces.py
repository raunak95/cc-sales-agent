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

from . import storage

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
    return {**call, "turn_list": await _load_turns(call_id)}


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
