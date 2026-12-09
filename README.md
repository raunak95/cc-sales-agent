# Credit Card Sales Agent for HDFC Bank (voice)

A real-time voice agent that sells HDFC Bank credit cards. Open the web page, tap the big mic, and talk:
the agent discovers your needs, pitches the best-fit card, explains fees, rewards and eligibility, handles
objections, answers FAQs, and starts an application or books a callback with a card specialist.

```
Browser mic (MediaRecorder + silence detection)
      │  audio/webm
      ▼
FastAPI /api/turn ──► Sarvam STT (saaras:v4, auto language detect)
                          │ transcript + language
                          ▼
                 OpenAI Agents SDK agent loop  (per-session memory in SQLite)
                   ├─ input guardrail: misuse / illegal-intent classifier
                   ├─ tool read_hdfc_card_details  → live hdfc.bank.in page (snapshot fallback)
                   ├─ tool search_faq              → FAQ knowledge base (BM25)
                   ├─ tool start_application       → lead saved, reference number
                   └─ tool schedule_callback       → lead saved + .ics invite emailed to SALES_TEAM_EMAIL
                          │ reply text
                          ▼
                 Sarvam TTS (bulbul:v3, voice "priya", language matched to reply)
      ▲  audio/mpeg (base64)
      └── played back with a live visualizer; hands-free mode re-opens the mic
```

## Run locally

```bash
uv venv --python 3.12 .venv && uv pip install -r requirements.txt
cp .env.example .env    # add OPENAI_API_KEY and SARVAM_API_KEY (and SMTP for invites)
.venv/bin/uvicorn app.main:app --reload --port 8000
```

Open http://localhost:8000. The mic needs `localhost` or HTTPS.

## Project layout

| Path | What it is |
|---|---|
| `app/agent.py` | System prompt, tools, guardrail, `respond()` agent turn |
| `app/sarvam.py` | Sarvam speech-to-text and text-to-speech clients |
| `app/kb.py` | Card catalog, live/snapshot card pages, FAQ search |
| `app/hdfc_scraper.py` | Fetches and cleans hdfc.bank.in card pages |
| `app/leads.py` | Lead storage (SQLite), callback invite (.ics over SMTP) |
| `app/main.py` | FastAPI routes and static UI |
| `static/` | Voice UI (mic button, radial visualizer, transcript, typed fallback) |
| `data/catalog.json` | Curated summary of the 20 consumer cards (fees, waivers, benefits, eligibility) |
| `data/cards/*.txt` | Snapshot of each card page from hdfc.bank.in |
| `data/faq.json` | Sample FAQ knowledge base |
| `scripts/build_kb.py` | Re-scrape every card page into `data/cards/` |

Refresh the card snapshots with `.venv/bin/python scripts/build_kb.py`. `data/catalog.json` is curated by hand
from those snapshots and goes into the system prompt, so review it after a refresh.

## Callback scheduling

`schedule_callback` stores the lead and emails a calendar invite (`callback.ics`, 30 minutes) to
`SALES_TEAM_EMAIL`. Set `SMTP_HOST/PORT/USER/PASSWORD` (for Gmail use an App Password). Without SMTP the
callback is still saved, and the agent still confirms it to the customer. See all leads at
`GET /api/leads?token=$ADMIN_TOKEN`.

## Deploy (Render, Docker)

1. Push this folder to a GitHub repo.
2. On Render: New → Blueprint → pick the repo (`render.yaml` is included), or New → Web Service → Docker.
3. Set `OPENAI_API_KEY`, `SARVAM_API_KEY`, `SMTP_USER`, `SMTP_PASSWORD`.
4. Open the `https://…onrender.com` URL. HTTPS is required for the mic.

The Dockerfile works on any container host (Railway, Fly.io, Cloud Run, Azure Container Apps). SQLite lives
in the container; mount a volume and set `DATA_DIR` to keep leads across deploys.

## Notes

- Card data comes from public pages on hdfc.bank.in, scraped December 2026. Some generic FAQ figures (late fee slabs,
  cash-withdrawal fee, point validity) are illustrative sample data.
- This is a demo, not an official HDFC Bank service. The agent never collects card numbers, CVV, OTP or PAN.
