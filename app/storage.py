"""Where conversation memory and leads live.

- REDIS_URL (or KV_URL) set  -> Redis. Required for serverless/multi-instance hosting (Vercel, autoscaled containers):
                                every request may hit a different instance, so memory must be shared.
- otherwise                  -> SQLite files in DATA_DIR. Fine for a single long-running server (local, Render, Docker
                                with a volume). On Vercel the code bundle is read-only, so DATA_DIR defaults to /tmp
                                (per-instance and wiped on cold start: use Redis there for anything beyond a quick demo).
"""
from __future__ import annotations

import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from agents import Session, SQLiteSession

ROOT = Path(__file__).resolve().parent.parent
ON_VERCEL = bool(os.getenv("VERCEL"))
REDIS_URL = os.getenv("REDIS_URL") or os.getenv("KV_URL")
SESSION_TTL = int(os.getenv("SESSION_TTL_SECONDS", str(7 * 24 * 3600)))


def data_dir() -> Path:
    default = "/tmp/cc-sales-agent" if ON_VERCEL else str(ROOT / "data")
    path = Path(os.getenv("DATA_DIR") or default)
    path.mkdir(parents=True, exist_ok=True)
    return path


def backend() -> str:
    return "redis" if REDIS_URL else ("sqlite:/tmp (ephemeral)" if ON_VERCEL and not os.getenv("DATA_DIR") else "sqlite")


@asynccontextmanager
async def conversation(session_id: str) -> AsyncIterator[Session]:
    """Open the memory for one call. A fresh connection per request keeps it safe on serverless runtimes."""
    if REDIS_URL:
        from agents.extensions.memory import RedisSession

        session = RedisSession.from_url(session_id, url=REDIS_URL, key_prefix="cardagent:session", ttl=SESSION_TTL)
        try:
            yield session
        finally:
            await session.close()
    else:
        yield SQLiteSession(session_id, str(data_dir() / "sessions.db"))
