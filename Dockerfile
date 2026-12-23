# One image, two uses:
#   - default command: the LiveKit voice worker (what LiveKit Cloud's `lk agent deploy` runs; also Render/Fly workers)
#   - the web app, with the command overridden (render.yaml does this); on Vercel the web app doesn't use this image.
FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    # Models downloaded at build time live here, readable by the unprivileged user below.
    HF_HOME=/app/.models

COPY requirements.txt requirements-worker.txt ./
RUN pip install -r requirements-worker.txt

COPY app ./app
COPY static ./static
COPY data/catalog.json data/faq.json ./data/
COPY data/cards ./data/cards

# The turn-detector and VAD model files, fetched once here instead of on every cold start.
RUN python -m livekit.agents download-files

# LiveKit Cloud requires an unprivileged user. It owns /app so SQLite (used only without REDIS_URL) can write data/.
RUN useradd --uid 10001 --create-home appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000
# LIVEKIT_URL / LIVEKIT_API_KEY / LIVEKIT_API_SECRET are injected by LiveKit Cloud at runtime; never bake them in.
CMD ["python", "-m", "livekit.agents", "start", "app/voice_worker.py"]
