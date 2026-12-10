FROM python:3.12-slim
WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
COPY requirements.txt requirements-worker.txt ./
# One image for both services: the web app (default command) and the LiveKit voice worker (see render.yaml).
RUN pip install -r requirements-worker.txt && python -m livekit.agents download-files
COPY app ./app
COPY static ./static
COPY data/catalog.json data/faq.json ./data/
COPY data/cards ./data/cards
EXPOSE 8000
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000} --proxy-headers --forwarded-allow-ips='*'"]
