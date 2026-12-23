"""Where conversation memory and leads live.

- REDIS_URL (or KV_URL) set  -> Redis. Required for serverless/multi-instance hosting (Vercel, autoscaled containers):
                                every request may hit a different instance, so memory must be shared.
- otherwise                  -> SQLite files in DATA_DIR. Fine for a single long-running server (local, Render, Docker
                                with a volume). On Vercel the code bundle is read-only, so DATA_DIR defaults to /tmp
                                (per-instance and wiped on cold start: use Redis there for anything beyond a quick demo).
"""
from __future__ import annotations

import asyncio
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


# One pooled Redis client per event loop, shared by every turn. A new connection per turn cost a TCP + TLS handshake
# and AUTH (several round trips, ~1 s when Redis is on another continent) before the agent could read its memory.
_redis_clients: dict[int, object] = {}


def redis_client():
    """The shared async Redis client for the running event loop (redis clients can't cross loops)."""
    import redis.asyncio as aioredis

    loop = asyncio.get_running_loop()
    client = _redis_clients.get(id(loop))
    if client is None:
        for key in [k for k in _redis_clients if k != id(loop)]:
            _redis_clients.pop(key, None)            # a finished loop (e.g. a test run); its sockets died with it
        client = _redis_clients[id(loop)] = aioredis.from_url(
            REDIS_URL, socket_keepalive=True, health_check_interval=30, retry_on_timeout=True)
    return client


@asynccontextmanager
async def conversation(session_id: str) -> AsyncIterator[Session]:
    """Open the memory for one call, on the shared Redis connection pool (or the SQLite file)."""
    if REDIS_URL:
        from agents.extensions.memory import RedisSession

        # The client is injected, so session.close() would leave it open anyway: the pool outlives the turn.
        yield RedisSession(session_id, redis_client=redis_client(), key_prefix="cardagent:session", ttl=SESSION_TTL)
    else:
        yield SQLiteSession(session_id, str(data_dir() / "sessions.db"))
